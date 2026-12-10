"""End-to-end mooring slot allocation pipeline with cross-module rule propagation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import threading
import time
from typing import Any, Iterable, Mapping

from mooring_slot_accum.batch_coordinator import (
    BatchInterruptedError,
    InMemoryShardLedger,
    SplitBatchCoordinator,
    StoreShardLedger,
)
from mooring_slot_accum.bathymetry_scaler import BathymetryScalerService
from mooring_slot_accum.buoy_station_intake import (
    BuoyStationIntakeService,
    IntakePolicy,
    StationSlotCandidate,
    parse_candidate_dict,
)
from mooring_slot_accum.cross_sector_mix import CrossSectorMixPolicy, CrossSectorMixPlanner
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
    cross_sector_mix: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["retracted_ids"] = list(self.retracted_ids)
        data["allocations"] = list(self.allocations)
        # Compatibility alias for callers using the shorter field name.
        data["mix_decision"] = data.get("cross_sector_mix")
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
        mix_policy: CrossSectorMixPolicy | Mapping[str, Any] | None = None,
        include_mix_decision: bool = True,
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
            # New sea areas must not wipe the old sector's calibrated profile:
            # the first snapshot fits fresh; later batches merge cumulative
            # per-sector moments and only add/refresh sectors present.
            if not self._scaler.sector_profiles:
                self._scaler.fit_sector_profiles(
                    ingested.candidates, declared_sectors=self._scaler.sector_profiles.keys()
                )
            else:
                self._scaler.update_sector_profiles(
                    ingested.candidates, declared_sectors=self._scaler.sector_profiles.keys()
                )

            scaled = self._scaler.transform_candidates(ingested.candidates)
            retracted = self._accumulator.retract(retract_ids)
            agg = self._accumulator.accumulate(scaled.features)
            self._ranker.accumulate_microbatch(scaled.features)
            step = self._ranker.apply_accumulated_step()
            cards = self._ranker.score_candidates(scaled.features, aggregate_hint=agg)
            fence_report = self._fence.evaluate_score_cards(cards, scaled.features)

            mix_dict: dict[str, Any] | None = None
            if include_mix_decision:
                policy = self._coerce_mix_policy(mix_policy)
                mix_decision = CrossSectorMixPlanner(policy).evaluate(
                    parsed, now_ts=eff_wm, max_swell_m=active_rule.max_swell_m
                )
                mix_dict = mix_decision.as_dict()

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
                step.was_clipped, step.weights.as_dict(), alloc_rows, mix_dict,
            )

    @staticmethod
    def _coerce_mix_policy(
        mix_policy: CrossSectorMixPolicy | Mapping[str, Any] | None,
    ) -> CrossSectorMixPolicy:
        if isinstance(mix_policy, CrossSectorMixPolicy):
            return mix_policy
        if isinstance(mix_policy, Mapping):
            allowed = set(CrossSectorMixPolicy.__dataclass_fields__)
            return CrossSectorMixPolicy(
                **{k: v for k, v in mix_policy.items() if k in allowed}
            )
        return CrossSectorMixPolicy()

    def submit_split_batch(
        self,
        batch_key: str,
        candidates: Iterable[StationSlotCandidate | Mapping[str, Any]],
        *,
        num_shards: int = 4,
        concurrency: int = 1,
        pack_alignment_width: int = 0,
        watermark_ts: int | None = None,
        expected_version: int | None = None,
        resume: bool = False,
        interrupt_after: int | None = None,
        use_persistent_ledger: bool = True,
        mix_policy: CrossSectorMixPolicy | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Submit one logical batch via the split/concurrent/resumable coordinator.

        The coordinator guarantees split ranking == whole-batch ranking; shard
        artifacts are ledgered in the WAL store so an interrupted run can be
        resumed against the same ``batch_key``.  On finalization the merged
        exact aggregate and pooled gradient step are folded into the pipeline's
        stateful accumulator/ranker and a commit + checkpoint is recorded.
        """
        with self._lock:
            active_rule = self._store.get_active_rule()
            target_ver = active_rule.version if expected_version is None else expected_version
            if target_ver != active_rule.version:
                raise OptimisticLockError(
                    f"expected rule v{target_ver}, active is v{active_rule.version}"
                )
            if self._store.has_batch_key(batch_key):
                return {
                    "status": "IDEMPOTENT_REPLAY",
                    "batch_key": batch_key,
                    "idempotent_replay": True,
                    "active_rule_version": active_rule.version,
                    "checkpoint_digest": self._store.get_checkpoint(
                        active_rule.version
                    ).checkpoint_digest
                    if self._store.get_checkpoint(active_rule.version)
                    else self._accumulator.snapshot().digest,
                }

            parsed = tuple(
                c if isinstance(c, StationSlotCandidate) else parse_candidate_dict(c)
                for c in candidates
            )
            if watermark_ts is not None and watermark_ts > self._intake.policy.watermark_ts:
                self._intake.advance_watermark(watermark_ts)
            eff_wm = (
                self._intake.policy.watermark_ts if watermark_ts is None else watermark_ts
            )

            ledger = (
                StoreShardLedger(self._store)
                if use_persistent_ledger
                else InMemoryShardLedger()
            )
            coordinator = SplitBatchCoordinator(
                rule=active_rule,
                watermark_ts=eff_wm,
                ledger=ledger,
                initial_weights=self._ranker.weights,
                initial_step_count=self._ranker.step_count,
                mix_policy=self._coerce_mix_policy(mix_policy),
                evaluate_mix=True,
            )
            try:
                result = coordinator.run_split(
                    batch_key,
                    parsed,
                    num_shards=max(1, int(num_shards)),
                    concurrency=max(1, int(concurrency)),
                    pack_alignment_width=int(pack_alignment_width or 0),
                    resume=resume,
                    interrupt_after=interrupt_after,
                )
            except BatchInterruptedError as exc:
                return {
                    "status": "INTERRUPTED",
                    "batch_key": batch_key,
                    "active_rule_version": active_rule.version,
                    "completed_shard_ids": list(exc.completed_shard_ids),
                    "processed_in_call": exc.processed_in_call,
                    "resume_request": {
                        "batch_key": batch_key,
                        "resume": True,
                        "num_shards": max(1, int(num_shards)),
                        "concurrency": max(1, int(concurrency)),
                        "pack_alignment_width": int(pack_alignment_width or 0),
                    },
                    "ledger": self._store.get_batch_run(batch_key),
                }

            # Keep the pipeline's long-lived sector calibration aligned with the
            # profiles/merge buckets shared by every shard, so later batches
            # keep using the old sea area's calibrated depth moments.
            self._scaler.adopt_calibration_from(coordinator.profile_scaler)

            # Fold the reconciled logical batch into the pipeline's cumulative
            # exact accumulator and apply the single pooled step at the same
            # decay index the coordinator used for scoring -> identical weights.
            self._accumulator.accumulate(result.all_features)
            pipe_agg = self._accumulator.snapshot()
            self._ranker.import_buffer(result.merged_gradient)
            step = self._ranker.apply_accumulated_step()

            ckpt = SlotCheckpoint(
                active_rule.version,
                step.step_count,
                eff_wm,
                pipe_agg.active_count,
                self._ranker.to_weights_json(),
                self._accumulator.to_checkpoint_json(),
                pipe_agg.digest,
                int(time.time() * 1000),
            )
            outcome = self._store.record_commit_and_checkpoint(
                batch_key,
                active_rule.version,
                eff_wm,
                pipe_agg.active_count,
                result.reconciliation.total_masked_count,
                result.fence_report.quarantined_count,
                (),
                ckpt,
            )
            payload = result.as_dict()
            payload.update(
                {
                    "status": "COMMITTED",
                    "idempotent_replay": outcome.idempotent_replay,
                    "committed_batch_key": outcome.batch_key,
                    "logical_batch_digest": result.aggregate.digest,
                    "checkpoint_digest": pipe_agg.digest,
                    "pipeline_grad_norm": step.clipped_grad_norm,
                    "pipeline_was_clipped": step.was_clipped,
                    "pipeline_weights": step.weights.as_dict(),
                    "weights": step.weights.as_dict(),
                }
            )
            return payload

    def evaluate_mix_decision(
        self,
        candidates: Iterable[StationSlotCandidate | Mapping[str, Any]],
        mix_policy: CrossSectorMixPolicy | Mapping[str, Any] | None = None,
        *,
        watermark_ts: int | None = None,
    ) -> dict[str, Any]:
        """Pure cross-sector mix decision used by the scheduling interface."""
        with self._lock:
            active_rule = self._store.get_active_rule()
            parsed = tuple(
                c if isinstance(c, StationSlotCandidate) else parse_candidate_dict(c)
                for c in candidates
            )
            eff_wm = (
                self._intake.policy.watermark_ts if watermark_ts is None else watermark_ts
            )
            decision = CrossSectorMixPlanner(self._coerce_mix_policy(mix_policy)).evaluate(
                parsed, now_ts=eff_wm, max_swell_m=active_rule.max_swell_m
            )
            return decision.as_dict()

    def rank_candidates(
        self,
        candidates: Iterable[StationSlotCandidate | Mapping[str, Any]],
        *,
        watermark_ts: int | None = None,
        mix_policy: CrossSectorMixPolicy | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Rank candidates with the current model weights without mutating state.

        Uses fixed per-snapshot sector calibration and a single joint fence pass;
        this is the interface entry point for the multi-sector ranking
        invariance checks (new sectors / extra no-fly slots / global depth shift
        must not reorder the old sea area).
        """
        with self._lock:
            active_rule = self._store.get_active_rule()
            parsed = tuple(
                c if isinstance(c, StationSlotCandidate) else parse_candidate_dict(c)
                for c in candidates
            )
            eff_wm = (
                self._intake.policy.watermark_ts if watermark_ts is None else watermark_ts
            )
            coordinator = SplitBatchCoordinator(
                rule=active_rule,
                watermark_ts=eff_wm,
                initial_weights=self._ranker.weights,
                evaluate_mix=False,
            )
            snapshot = coordinator.rank_only(parsed, weights=self._ranker.weights)
            payload = snapshot.as_dict()
            payload["active_rule_version"] = active_rule.version
            payload["watermark_ts"] = eff_wm
            payload["cross_sector_mix"] = CrossSectorMixPlanner(
                self._coerce_mix_policy(mix_policy)
            ).evaluate(
                parsed, now_ts=eff_wm, max_swell_m=active_rule.max_swell_m
            ).as_dict()
            return payload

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
                "sector_calibrations": {
                    sid: {
                        "active_count": prof.active_count,
                        "status": prof.status.value,
                        "depth_mean": prof.depth_mean,
                        "depth_std": prof.depth_std,
                        "drag_std": prof.drag_std,
                    }
                    for sid, prof in sorted(self._scaler.sector_profiles.items())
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
