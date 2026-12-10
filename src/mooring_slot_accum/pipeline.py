"""End-to-end mooring slot allocation pipeline with cross-module rule propagation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import threading
import time
from typing import Any, Iterable, Mapping

from mooring_slot_accum.bathymetry_scaler import BathymetryScalerService
from mooring_slot_accum.buoy_station_intake import (
    BuoyStationIntakeService,
    IntakePolicy,
    StationSlotCandidate,
    parse_candidate_dict,
)
from mooring_slot_accum.cruise_slot_sum import CruiseSlotAccumulator
from mooring_slot_accum.swell_window_fence import SwellWindowFenceService
from mooring_slot_accum.vessel_rank_accum import VesselRankAccumulator
from mooring_slot_accum.voyage_ver_db import (
    OptimisticLockError,
    SlotCheckpoint,
    VoyageRuleVersion,
    VoyageVersionStore,
)


@dataclass(frozen=True)
class AllocationBatchResponse:
    """Structured response returned after submitting a mooring allocation batch."""

    batch_key: str
    rule_version: int
    idempotent_replay: bool
    watermark_ts: int
    active_count: int
    masked_count: int
    future_blocked_count: int
    quarantined_count: int
    retracted_ids: tuple[str, ...]
    checkpoint_digest: str
    mean_composite: float
    variance_composite: float
    grad_norm: float
    was_clipped: bool
    weights: dict[str, float]
    allocations: tuple[dict[str, Any], ...]

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["retracted_ids"] = list(self.retracted_ids)
        data["allocations"] = list(self.allocations)
        return data


class MooringAllocationPipeline:
    """Coordinates intake, scaling, fixed-point sum, ranking gradients, fence, and WAL DB."""

    def __init__(
        self, db_path: str = ":memory:", initial_watermark_ts: int = 1_760_000_000
    ) -> None:
        self._lock = threading.RLock()
        self._store = VoyageVersionStore(db_path=db_path)
        rule = self._store.get_active_rule()
        self._intake = BuoyStationIntakeService(IntakePolicy(watermark_ts=initial_watermark_ts))
        self._scaler = BathymetryScalerService(active_rule=rule)
        self._accumulator = CruiseSlotAccumulator(active_rule=rule)
        self._ranker = VesselRankAccumulator(active_rule=rule)
        self._fence = SwellWindowFenceService(active_rule=rule)
        self._propagate_rule(rule, self._store.get_checkpoint(rule.version), reset_window=False)

    def close(self) -> None:
        with self._lock:
            self._store.close()

    def _propagate_rule(
        self, rule: VoyageRuleVersion, ckpt: SlotCheckpoint | None, reset_window: bool = True
    ) -> int:
        self._scaler.apply_rule(rule)
        self._fence.apply_rule(rule, reset_window=reset_window)
        self._accumulator.reset_for_rule(
            rule, checkpoint_json=ckpt.aggregate_json if ckpt else None
        )
        if ckpt and ckpt.watermark_ts > self._intake.policy.watermark_ts:
            self._intake.advance_watermark(ckpt.watermark_ts)
        return self._ranker.switch_rule(
            rule,
            checkpoint_weights_json=ckpt.weights_json if ckpt else None,
            checkpoint_step_count=ckpt.step_count if ckpt else 0,
        )

    def register_rule_version(
        self, rule: VoyageRuleVersion, expected_version: int, activate: bool = True
    ) -> VoyageRuleVersion:
        with self._lock:
            saved = self._store.register_rule(rule, expected_version, activate=activate)
            if activate:
                self._propagate_rule(saved, self._store.get_checkpoint(saved.version))
            return saved

    def submit_batch(
        self,
        batch_key: str,
        candidates: Iterable[StationSlotCandidate | Mapping[str, Any]],
        watermark_ts: int | None = None,
        retract_ids: Iterable[str] = (),
        expected_version: int | None = None,
    ) -> AllocationBatchResponse:
        """Process a candidate batch with idempotency, fixed-point sum, and WAL checkpoint."""
        with self._lock:
            active_rule = self._store.get_active_rule()
            target_ver = active_rule.version if expected_version is None else expected_version
            if target_ver != active_rule.version:
                raise OptimisticLockError(
                    f"expected rule v{target_ver}, active is v{active_rule.version}"
                )
            if self._store.has_batch_key(batch_key):
                snap = self._accumulator.snapshot()
                return AllocationBatchResponse(
                    batch_key, active_rule.version, True, self._intake.policy.watermark_ts,
                    snap.active_count, 0, 0, 0, (), snap.digest, snap.mean_composite,
                    snap.variance_composite, 0.0, False, self._ranker.weights.as_dict(), (),
                )

            parsed = tuple(
                c if isinstance(c, StationSlotCandidate) else parse_candidate_dict(c)
                for c in candidates
            )
            if watermark_ts is not None and watermark_ts > self._intake.policy.watermark_ts:
                self._intake.advance_watermark(watermark_ts)
            eff_wm = self._intake.policy.watermark_ts if watermark_ts is None else watermark_ts
            ingested = self._intake.ingest(parsed, watermark_override=eff_wm)
            if not self._scaler.sector_profiles or any(
                c.sector_id not in self._scaler.sector_profiles for c in ingested.candidates
            ):
                self._scaler.fit_sector_profiles(
                    ingested.candidates, declared_sectors=self._scaler.sector_profiles.keys()
                )

            scaled = self._scaler.transform_candidates(ingested.candidates)
            retracted = self._accumulator.retract(retract_ids)
            agg = self._accumulator.accumulate(scaled.features)
            self._ranker.accumulate_microbatch(scaled.features)
            step = self._ranker.apply_accumulated_step()
            cards = self._ranker.score_candidates(scaled.features, aggregate_hint=agg)
            fence_report = self._fence.evaluate_score_cards(cards, scaled.features)

            ckpt = SlotCheckpoint(
                active_rule.version, step.step_count, eff_wm, agg.active_count,
                self._ranker.to_weights_json(), self._accumulator.to_checkpoint_json(),
                agg.digest, int(time.time() * 1000),
            )
            outcome = self._store.record_commit_and_checkpoint(
                batch_key, active_rule.version, eff_wm, ingested.active_count,
                ingested.masked_count, fence_report.quarantined_count, retracted, ckpt,
            )
            alloc_rows = tuple(
                {
                    "commit_id": w.commit_id, "station_id": w.station_id,
                    "vessel_id": w.vessel_id, "slot_id": w.slot_id, "sector_id": w.sector_id,
                    "normalized_weight": round(w.normalized_weight, 9),
                    "status": w.status.value, "reason": w.reason,
                }
                for w in fence_report.weights
            )
            return AllocationBatchResponse(
                outcome.batch_key, outcome.rule_version, outcome.idempotent_replay, eff_wm,
                ingested.active_count, ingested.masked_count, ingested.future_blocked_count,
                fence_report.quarantined_count, outcome.retracted_ids, outcome.checkpoint_digest,
                agg.mean_composite, agg.variance_composite, step.clipped_grad_norm,
                step.was_clipped, step.weights.as_dict(), alloc_rows,
            )

    def rollback_version(self, target_version: int, expected_version: int) -> dict[str, Any]:
        """Switch or roll back active voyage rule and isolate stale accumulators."""
        with self._lock:
            rb = self._store.rollback_to_version(target_version, expected_version)
            discarded = self._propagate_rule(rb.active_rule, rb.restored_checkpoint)
            return {
                "previous_version": rb.previous_version,
                "active_version": rb.active_rule.version,
                "active_rule_name": rb.active_rule.rule_name,
                "invalidated_stale_batches": rb.invalidated_stale_batches,
                "discarded_stale_samples": discarded,
                "restored_checkpoint_digest": self._accumulator.snapshot().digest,
                "weights": self._ranker.weights.as_dict(),
            }

    def get_state(self) -> dict[str, Any]:
        """Return active rule version, weights, fixed-point aggregate, and watermark."""
        with self._lock:
            rule = self._store.get_active_rule()
            snap = self._accumulator.snapshot()
            tel = self._fence.current_telemetry()
            return {
                "active_rule_version": rule.version, "rule_name": rule.rule_name,
                "watermark_ts": self._intake.policy.watermark_ts,
                "step_count": self._ranker.step_count, "weights": self._ranker.weights.as_dict(),
                "aggregate": {
                    "active_count": snap.active_count,
                    "masked_ignored_count": snap.masked_ignored_count,
                    "mean_depth": snap.mean_depth, "mean_drag": snap.mean_drag,
                    "mean_composite": snap.mean_composite,
                    "variance_composite": snap.variance_composite, "digest": snap.digest,
                },
                "swell_telemetry": {
                    "window_size": tel.window_size, "rolling_mean_swell_m": tel.rolling_mean_swell_m,
                    "drift_score": tel.drift_score, "drift_alert": tel.drift_alert,
                },
            }

    def get_audit(self, limit: int = 20) -> dict[str, Any]:
        """Return recent commit ledger, registered rules, and quarantined slot IDs."""
        with self._lock:
            return {
                "active_rule_version": self._store.get_active_rule().version,
                "rules": [
                    {
                        "version": r.version, "rule_name": r.rule_name, "is_active": r.is_active,
                        "max_swell_m": r.max_swell_m, "max_grad_norm": r.max_grad_norm,
                    }
                    for r in self._store.list_rules()
                ],
                "recent_commits": [asdict(c) for c in self._store.list_recent_commits(limit=limit)],
                "recent_quarantined_ids": list(self._fence.recent_quarantines),
            }
