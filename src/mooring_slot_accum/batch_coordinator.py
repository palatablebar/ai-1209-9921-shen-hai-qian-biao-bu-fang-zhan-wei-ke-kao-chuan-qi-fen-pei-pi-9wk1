"""Logical batch split coordinator with concurrent shards and resume reconciliation.

A *logical allocation batch* may arrive as one whole batch, as several
micro-batches, as concurrent hash/range shards, or as an interrupted stream
that is resumed later.  This coordinator guarantees that every topology
produces the same effective ranking as the whole batch:

* sector calibration profiles are fitted once on the canonicalized union and
  shared by every shard (new sectors never replace old sector calibration);
* alignment ``PADDING_SLOT`` fillers are masked and contribute exactly zero;
* per-shard fixed-point aggregates and gradient buffers are merged with the
  associative exact integer reducers; exactly one pooled gradient step is
  applied (same pooled sample count and learning-rate index as the whole run);
* all score cards are normalized by a single joint swell-fence pass, so the
  softmax denominator is identical to the whole-batch denominator.

Completed shard artifacts can be persisted through a :class:`ShardLedger`; a
resumed run reloads them and only processes missing shards, then reconciles
shard accounts against the merged digest.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import json
import threading
import time
from typing import Any, Iterable, Mapping, Protocol, Sequence

from mooring_slot_accum.bathymetry_scaler import BathymetryScalerService
from mooring_slot_accum.bathymetry_scaler.contracts import (
    ScaledStationFeature,
    SectorScaleStatus,
)
from mooring_slot_accum.buoy_station_intake import (
    BuoyStationIntakeService,
    IntakePolicy,
    StationSlotCandidate,
    canonical_sort_key,
    pack_normalized_to_alignment,
)
from mooring_slot_accum.cruise_slot_sum import (
    CruiseSlotAccumulator,
    merge_shard_aggregates,
)
from mooring_slot_accum.cruise_slot_sum.contracts import SlotShardAggregate
from mooring_slot_accum.cross_sector_mix import (
    CrossSectorMixDecision,
    CrossSectorMixPlanner,
    CrossSectorMixPolicy,
    rank_order_from_weights,
)
from mooring_slot_accum.swell_window_fence import SwellWindowFenceService
from mooring_slot_accum.vessel_rank_accum import (
    VesselRankAccumulator,
    merge_gradient_buffers,
)
from mooring_slot_accum.vessel_rank_accum.contracts import (
    GradientShardBuffer,
    RankWeights,
    RankStepSummary,
)
from mooring_slot_accum.voyage_ver_db.contracts import VoyageRuleVersion


class BatchCoordinationError(RuntimeError):
    """Base class for split-batch coordination failures."""


class BatchInterruptedError(BatchCoordinationError):
    """Raised when a split run is intentionally stopped after some shards.

    Completed shard artifacts are already durably recorded in the ledger; call
    :meth:`SplitBatchCoordinator.resume_split` with the same batch key to finish
    and reconcile.
    """

    def __init__(
        self,
        batch_key: str,
        completed_shard_ids: Sequence[str],
        *,
        processed_in_call: int = 0,
    ) -> None:
        self.batch_key = batch_key
        self.completed_shard_ids = tuple(completed_shard_ids)
        self.processed_in_call = processed_in_call
        super().__init__(
            f"batch {batch_key} interrupted after "
            f"{len(self.completed_shard_ids)} shard(s); resume to reconcile"
        )


def feature_to_dict(feature: ScaledStationFeature) -> dict[str, Any]:
    return {
        "commit_id": feature.commit_id,
        "station_id": feature.station_id,
        "vessel_id": feature.vessel_id,
        "slot_id": feature.slot_id,
        "sector_id": feature.sector_id,
        "event_ts": feature.event_ts,
        "seq_no": feature.seq_no,
        "rule_version": feature.rule_version,
        "depth_z": feature.depth_z,
        "drag_z": feature.drag_z,
        "transit_z": feature.transit_z,
        "swell_height_m": feature.swell_height_m,
        "priority_label": feature.priority_label,
        "mask_active": feature.mask_active,
        "mask_reason": feature.mask_reason,
        "sector_status": feature.sector_status.value,
    }


def feature_from_dict(data: Mapping[str, Any]) -> ScaledStationFeature:
    return ScaledStationFeature(
        commit_id=str(data["commit_id"]),
        station_id=str(data["station_id"]),
        vessel_id=str(data["vessel_id"]),
        slot_id=str(data["slot_id"]),
        sector_id=str(data["sector_id"]),
        event_ts=int(data["event_ts"]),
        seq_no=int(data["seq_no"]),
        rule_version=int(data["rule_version"]),
        depth_z=float(data["depth_z"]),
        drag_z=float(data["drag_z"]),
        transit_z=float(data["transit_z"]),
        swell_height_m=float(data["swell_height_m"]),
        priority_label=float(data["priority_label"]),
        mask_active=bool(data["mask_active"]),
        mask_reason=str(data["mask_reason"]),
        sector_status=SectorScaleStatus(str(data["sector_status"])),
    )


@dataclass
class ShardPlan:
    """Deterministic description of one partition shard."""

    shard_id: str
    index: int
    total_shards: int
    records: tuple[Any, ...]  # NormalizedCandidate slice (optionally aligned)

    def as_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "index": self.index,
            "total_shards": self.total_shards,
            "record_count": len(self.records),
        }


@dataclass
class ShardArtifact:
    """Complete reducible output of one processed shard."""

    shard_id: str
    index: int
    status: str
    active_count: int
    masked_count: int
    digest: str
    aggregate: SlotShardAggregate
    gradient: GradientShardBuffer
    features: tuple[ScaledStationFeature, ...]
    recovered: bool = False

    def to_json(self) -> str:
        return json.dumps(
            {
                "shard_id": self.shard_id,
                "index": self.index,
                "status": self.status,
                "active_count": self.active_count,
                "masked_count": self.masked_count,
                "digest": self.digest,
                "recovered": self.recovered,
                "aggregate": {
                    "rule_version": self.aggregate.rule_version,
                    "shard_id": self.aggregate.shard_id,
                    "active_count": self.aggregate.active_count,
                    "masked_ignored_count": self.aggregate.masked_ignored_count,
                    "sum_depth_q": self.aggregate.sum_depth_q,
                    "sum_drag_q": self.aggregate.sum_drag_q,
                    "sum_transit_q": self.aggregate.sum_transit_q,
                    "sum_priority_q": self.aggregate.sum_priority_q,
                    "sum_composite_q": self.aggregate.sum_composite_q,
                    "sum_composite_sq_q2": self.aggregate.sum_composite_sq_q2,
                    "drift_attenuation_q": self.aggregate.drift_attenuation_q,
                },
                "gradient": {
                    "rule_version": self.gradient.rule_version,
                    "active_samples": self.gradient.active_samples,
                    "masked_skipped": self.gradient.masked_skipped,
                    "grad_depth_q": self.gradient.grad_depth_q,
                    "grad_drag_q": self.gradient.grad_drag_q,
                    "grad_transit_q": self.gradient.grad_transit_q,
                    "grad_bias_q": self.gradient.grad_bias_q,
                },
                "features": [feature_to_dict(f) for f in self.features],
            },
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, raw: str, *, recovered: bool = True) -> "ShardArtifact":
        data = json.loads(raw)
        agg_data = data["aggregate"]
        grad_data = data["gradient"]
        return cls(
            shard_id=str(data["shard_id"]),
            index=int(data["index"]),
            status=str(data["status"]),
            active_count=int(data["active_count"]),
            masked_count=int(data["masked_count"]),
            digest=str(data["digest"]),
            aggregate=SlotShardAggregate(
                rule_version=int(agg_data["rule_version"]),
                shard_id=str(agg_data["shard_id"]),
                active_count=int(agg_data["active_count"]),
                masked_ignored_count=int(agg_data["masked_ignored_count"]),
                sum_depth_q=int(agg_data["sum_depth_q"]),
                sum_drag_q=int(agg_data["sum_drag_q"]),
                sum_transit_q=int(agg_data["sum_transit_q"]),
                sum_priority_q=int(agg_data["sum_priority_q"]),
                sum_composite_q=int(agg_data["sum_composite_q"]),
                sum_composite_sq_q2=int(agg_data["sum_composite_sq_q2"]),
                drift_attenuation_q=int(agg_data.get("drift_attenuation_q", 10**9)),
            ),
            gradient=GradientShardBuffer(
                rule_version=int(grad_data["rule_version"]),
                active_samples=int(grad_data["active_samples"]),
                masked_skipped=int(grad_data["masked_skipped"]),
                grad_depth_q=int(grad_data["grad_depth_q"]),
                grad_drag_q=int(grad_data["grad_drag_q"]),
                grad_transit_q=int(grad_data["grad_transit_q"]),
                grad_bias_q=int(grad_data["grad_bias_q"]),
            ),
            features=tuple(feature_from_dict(f) for f in data["features"]),
            recovered=recovered,
        )


class ShardLedger(Protocol):
    """Persistence boundary for resumable shard artifacts."""

    def save_artifact(self, batch_key: str, artifact: ShardArtifact) -> None: ...

    def load_artifacts(self, batch_key: str) -> list[ShardArtifact]: ...

    def completed_shard_ids(self, batch_key: str) -> tuple[str, ...]: ...

    def mark_finalized(self, batch_key: str, merged_digest: str) -> None: ...

    def clear_batch(self, batch_key: str) -> None: ...


class InMemoryShardLedger:
    """Thread-safe in-process shard ledger (default for tests and CLI runs)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._rows: dict[str, dict[str, ShardArtifact]] = {}
        self._finalized: dict[str, str] = {}

    def save_artifact(self, batch_key: str, artifact: ShardArtifact) -> None:
        with self._lock:
            self._rows.setdefault(batch_key, {})[artifact.shard_id] = artifact

    def load_artifacts(self, batch_key: str) -> list[ShardArtifact]:
        with self._lock:
            rows = self._rows.get(batch_key, {})
            return [rows[sid] for sid in sorted(rows, key=lambda s: rows[s].index)]

    def completed_shard_ids(self, batch_key: str) -> tuple[str, ...]:
        with self._lock:
            return tuple(
                sid
                for sid in sorted(
                    self._rows.get(batch_key, {}),
                    key=lambda s: self._rows[batch_key][s].index,
                )
            )

    def mark_finalized(self, batch_key: str, merged_digest: str) -> None:
        with self._lock:
            self._finalized[batch_key] = merged_digest

    def is_finalized(self, batch_key: str) -> bool:
        with self._lock:
            return batch_key in self._finalized

    def clear_batch(self, batch_key: str) -> None:
        with self._lock:
            self._rows.pop(batch_key, None)
            self._finalized.pop(batch_key, None)


class StoreShardLedger:
    """SQLite-backed shard ledger adapter over :class:`VoyageVersionStore`."""

    def __init__(self, store: Any) -> None:
        self._store = store

    def save_artifact(self, batch_key: str, artifact: ShardArtifact) -> None:
        self._store.save_shard_progress(
            batch_key=batch_key,
            shard_id=artifact.shard_id,
            rule_version=artifact.aggregate.rule_version,
            status=artifact.status,
            active_count=artifact.active_count,
            digest=artifact.digest,
            artifact_json=artifact.to_json(),
        )

    def load_artifacts(self, batch_key: str) -> list[ShardArtifact]:
        rows = self._store.list_shard_progress(batch_key)
        artifacts = [ShardArtifact.from_json(str(r["artifact_json"])) for r in rows]
        artifacts.sort(key=lambda a: a.index)
        return artifacts

    def completed_shard_ids(self, batch_key: str) -> tuple[str, ...]:
        return tuple(str(r["shard_id"]) for r in self._store.list_shard_progress(batch_key))

    def mark_finalized(self, batch_key: str, merged_digest: str) -> None:
        self._store.upsert_batch_run(
            batch_key=batch_key,
            mode="split",
            shard_count=len(self.completed_shard_ids(batch_key)),
            merged_digest=merged_digest,
            status="FINALIZED",
        )

    def clear_batch(self, batch_key: str) -> None:
        self._store.clear_batch_shards(batch_key)
        self._store.upsert_batch_run(
            batch_key=batch_key, mode="split", shard_count=0,
            merged_digest="", status="CLEARED",
        )


@dataclass(frozen=True)
class ShardAccount:
    shard_id: str
    index: int
    status: str
    active_count: int
    masked_count: int
    digest: str
    recovered: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "index": self.index,
            "status": self.status,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "digest": self.digest,
            "recovered": self.recovered,
        }


@dataclass(frozen=True)
class ReconciliationReport:
    batch_key: str
    shard_count: int
    completed_shard_ids: tuple[str, ...]
    recovered_shard_ids: tuple[str, ...]
    accounts: tuple[ShardAccount, ...]
    total_active_count: int
    total_masked_count: int
    merged_digest: str
    accounts_match: bool
    ledger_finalized: bool
    resumed: bool
    notes: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key,
            "shard_count": self.shard_count,
            "completed_shard_ids": list(self.completed_shard_ids),
            "recovered_shard_ids": list(self.recovered_shard_ids),
            "accounts": [a.as_dict() for a in self.accounts],
            "total_active_count": self.total_active_count,
            "total_masked_count": self.total_masked_count,
            "merged_digest": self.merged_digest,
            "accounts_match": self.accounts_match,
            "ledger_finalized": self.ledger_finalized,
            "resumed": self.resumed,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class SplitBatchResult:
    """Final aligned ranking output of a whole or split logical batch."""

    batch_key: str
    mode: str
    rule_version: int
    shard_count: int
    concurrency: int
    pack_alignment_width: int
    aggregate: SlotShardAggregate
    merged_gradient: GradientShardBuffer
    step: RankStepSummary
    fence_report: Any
    allocations: tuple[dict[str, Any], ...]
    all_features: tuple[ScaledStationFeature, ...]
    ranked_commit_ids: tuple[str, ...]
    ranked_station_ids: tuple[str, ...]
    sector_rankings: dict[str, tuple[str, ...]]
    reconciliation: ReconciliationReport
    mix_decision: CrossSectorMixDecision | None
    elapsed_ms: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key,
            "mode": self.mode,
            "rule_version": self.rule_version,
            "shard_count": self.shard_count,
            "concurrency": self.concurrency,
            "pack_alignment_width": self.pack_alignment_width,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "active_count": self.aggregate.active_count,
            "masked_count": self.aggregate.masked_ignored_count,
            "checkpoint_digest": self.aggregate.digest,
            "mean_composite": self.aggregate.mean_composite,
            "variance_composite": self.aggregate.variance_composite,
            "grad_norm": self.step.clipped_grad_norm,
            "was_clipped": self.step.was_clipped,
            "weights": self.step.weights.as_dict(),
            "eligible_count": self.fence_report.eligible_count,
            "quarantined_count": self.fence_report.quarantined_count,
            "ranked_commit_ids": list(self.ranked_commit_ids),
            "ranked_station_ids": list(self.ranked_station_ids),
            "sector_rankings": {k: list(v) for k, v in self.sector_rankings.items()},
            "allocations": list(self.allocations),
            "reconciliation": self.reconciliation.as_dict(),
            "cross_sector_mix": self.mix_decision.as_dict() if self.mix_decision else None,
            "mix_decision": self.mix_decision.as_dict() if self.mix_decision else None,
        }


@dataclass(frozen=True)
class RankingSnapshot:
    """Read-only ranking output under fixed model weights (no gradient step)."""

    rule_version: int
    weights: RankWeights
    fence_report: Any
    allocations: tuple[dict[str, Any], ...]
    ranked_commit_ids: tuple[str, ...]
    ranked_station_ids: tuple[str, ...]
    sector_rankings: dict[str, tuple[str, ...]]

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "weights": self.weights.as_dict(),
            "eligible_count": self.fence_report.eligible_count,
            "quarantined_count": self.fence_report.quarantined_count,
            "ranked_commit_ids": list(self.ranked_commit_ids),
            "ranked_station_ids": list(self.ranked_station_ids),
            "sector_rankings": {k: list(v) for k, v in self.sector_rankings.items()},
            "allocations": list(self.allocations),
        }


@dataclass(frozen=True)
class SplitEquivalenceReport:
    """Whole-vs-split/concurrent/resume equivalence verdict."""

    passed: bool
    ranking_identical: bool
    digest_identical: bool
    weights_identical: bool
    max_weight_delta: float
    whole: SplitBatchResult
    split: SplitBatchResult
    resumed: SplitBatchResult | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "ranking_identical": self.ranking_identical,
            "digest_identical": self.digest_identical,
            "weights_identical": self.weights_identical,
            "max_weight_delta": self.max_weight_delta,
            "whole_digest": self.whole.aggregate.digest,
            "split_digest": self.split.aggregate.digest,
            "whole_ranking": list(self.whole.ranked_station_ids),
            "split_ranking": list(self.split.ranked_station_ids),
            "resume_matches": (
                self.resumed is not None
                and self.resumed.ranked_station_ids == self.whole.ranked_station_ids
                and self.resumed.aggregate.digest == self.whole.aggregate.digest
            ),
        }


class SplitBatchCoordinator:
    """Run one logical allocation batch in whole, split, concurrent, or resumable form."""

    def __init__(
        self,
        rule: VoyageRuleVersion,
        *,
        watermark_ts: int = 1_760_000_000,
        ledger: ShardLedger | None = None,
        initial_weights: RankWeights | None = None,
        initial_step_count: int = 0,
        mix_policy: CrossSectorMixPolicy | None = None,
        evaluate_mix: bool = True,
    ) -> None:
        self._rule = rule
        self._watermark_ts = int(watermark_ts)
        self._ledger: ShardLedger = ledger or InMemoryShardLedger()
        self._initial_weights = initial_weights
        self._initial_step_count = max(0, int(initial_step_count))
        self._mix_planner = CrossSectorMixPlanner(mix_policy) if evaluate_mix else None
        self._profile_scaler = BathymetryScalerService(active_rule=rule)
        self._last_profiles: dict[str, Any] = {}

    @property
    def rule(self) -> VoyageRuleVersion:
        return self._rule

    @property
    def ledger(self) -> ShardLedger:
        return self._ledger

    @property
    def profile_scaler(self) -> BathymetryScalerService:
        """Scaler that owns the profiles fitted for the most recent run."""
        return self._profile_scaler

    @property
    def last_sector_profiles(self) -> dict[str, Any]:
        """Profiles fitted during the most recent plan/rank/whole run."""
        return dict(self._last_profiles)

    # ------------------------------------------------------------------ planning
    def _canonical_records(self, candidates: Sequence[StationSlotCandidate]) -> tuple[Any, ...]:
        intake = BuoyStationIntakeService(IntakePolicy(watermark_ts=self._watermark_ts))
        return intake.ingest(candidates).candidates

    def build_plan(
        self,
        batch_key: str,
        candidates: Sequence[StationSlotCandidate],
        *,
        num_shards: int = 4,
        pack_alignment_width: int = 0,
    ) -> tuple[tuple[ShardPlan, ...], dict[str, Any]]:
        """Partition canonicalized records into deterministic range shards.

        Profiles are fitted once on the canonical union (masked slots excluded)
        and returned for shared use by every shard.
        """
        records = self._canonical_records(candidates)
        profiles = self._profile_scaler.fit_sector_profiles(records)
        self._last_profiles = profiles
        shard_count = max(1, int(num_shards))
        total = len(records)
        plans: list[ShardPlan] = []
        for index in range(shard_count):
            start = index * total // shard_count
            end = (index + 1) * total // shard_count
            slice_records = records[start:end]
            if pack_alignment_width and pack_alignment_width > 1:
                slice_records = pack_normalized_to_alignment(
                    slice_records,
                    pack_alignment_width,
                    namespace=f"sh{index:02d}",
                )
            shard_id = f"{batch_key}|shards-{shard_count}|idx-{index:02d}"
            plans.append(
                ShardPlan(
                    shard_id=shard_id,
                    index=index,
                    total_shards=shard_count,
                    records=slice_records,
                )
            )
        return tuple(plans), profiles

    # ------------------------------------------------------------------ shard work
    def _process_plan_shard(
        self, plan: ShardPlan, profiles: Mapping[str, Any]
    ) -> ShardArtifact:
        scaler = BathymetryScalerService(active_rule=self._rule)
        scaled = scaler.transform_candidates(plan.records, profiles_override=profiles)
        features = tuple(scaled.features)
        accumulator = CruiseSlotAccumulator(self._rule, shard_id=f"shard-{plan.index:02d}")
        aggregate = accumulator.accumulate(features)
        ranker = VesselRankAccumulator(self._rule, initial_weights=self._initial_weights)
        gradient = ranker.accumulate_microbatch(features)
        return ShardArtifact(
            shard_id=plan.shard_id,
            index=plan.index,
            status="COMPLETED",
            active_count=aggregate.active_count,
            masked_count=aggregate.masked_ignored_count,
            digest=aggregate.digest,
            aggregate=aggregate,
            gradient=gradient,
            features=features,
        )

    def _finalize(
        self,
        batch_key: str,
        mode: str,
        shard_count: int,
        concurrency: int,
        pack_alignment_width: int,
        artifacts: Sequence[ShardArtifact],
        candidates: Sequence[StationSlotCandidate],
        *,
        resumed: bool,
        started_at: float,
    ) -> SplitBatchResult:
        ordered = tuple(sorted(artifacts, key=lambda a: a.index))
        aggregates = [a.aggregate for a in ordered]
        gradients = [a.gradient for a in ordered]
        merged_agg = (
            merge_shard_aggregates(aggregates, merged_shard_id=f"{batch_key}-merged")
            if len(ordered) > 1
            else ordered[0].aggregate
        )
        merged_gradient = (
            merge_gradient_buffers(gradients)
            if len(ordered) > 1
            else ordered[0].gradient
        )

        all_features: list[ScaledStationFeature] = []
        for artifact in ordered:
            all_features.extend(artifact.features)
        all_features.sort(
            key=lambda f: (
                f.station_id,
                f.vessel_id,
                f.slot_id,
                f.event_ts,
                f.seq_no,
                f.commit_id,
            )
        )
        feature_tuple = tuple(all_features)

        # Exactly one pooled gradient step, seeded from the same starting weights
        # and step index in every topology -> identical updated weights as whole.
        final_ranker = VesselRankAccumulator(
            self._rule,
            initial_weights=self._initial_weights,
            initial_step_count=self._initial_step_count,
        )
        final_ranker.import_buffer(merged_gradient)
        step = final_ranker.apply_accumulated_step()

        cards = final_ranker.score_candidates(feature_tuple, aggregate_hint=merged_agg)
        fence = SwellWindowFenceService(self._rule).evaluate_score_cards(cards, feature_tuple)

        alloc_rows = tuple(
            {
                "commit_id": w.commit_id,
                "station_id": w.station_id,
                "vessel_id": w.vessel_id,
                "slot_id": w.slot_id,
                "sector_id": w.sector_id,
                "raw_logit": w.raw_logit,
                "normalized_weight": w.normalized_weight,
                "status": w.status.value,
                "reason": w.reason,
            }
            for w in fence.weights
        )
        ranked_commits = rank_order_from_weights(fence.weights, id_field="commit_id")
        ranked_stations = rank_order_from_weights(fence.weights, id_field="station_id")
        sector_rankings: dict[str, tuple[str, ...]] = {}
        for sector_id in sorted({w.sector_id for w in fence.weights}):
            sector_rankings[sector_id] = rank_order_from_weights(
                fence.weights, sector_id=sector_id
            )

        accounts = tuple(
            ShardAccount(
                shard_id=a.shard_id,
                index=a.index,
                status=a.status,
                active_count=a.active_count,
                masked_count=a.masked_count,
                digest=a.digest,
                recovered=a.recovered,
            )
            for a in ordered
        )
        recovered_ids = tuple(a.shard_id for a in ordered if a.recovered)
        total_active = sum(a.active_count for a in ordered)
        total_masked = sum(a.masked_count for a in ordered)
        accounts_match = (
            all(a.status == "COMPLETED" for a in ordered)
            and total_active == merged_agg.active_count
            and total_masked == merged_agg.masked_ignored_count
            and len(ordered) == shard_count
        )
        self._ledger.mark_finalized(batch_key, merged_agg.digest)
        reconciliation = ReconciliationReport(
            batch_key=batch_key,
            shard_count=shard_count,
            completed_shard_ids=tuple(a.shard_id for a in ordered),
            recovered_shard_ids=recovered_ids,
            accounts=accounts,
            total_active_count=total_active,
            total_masked_count=total_masked,
            merged_digest=merged_agg.digest,
            accounts_match=bool(accounts_match),
            ledger_finalized=True,
            resumed=resumed and bool(recovered_ids),
            notes=(
                "shard integer sums merged associatively; single pooled step; joint fence normalization",
            ),
        )

        mix_decision = None
        if self._mix_planner is not None:
            mix_decision = self._mix_planner.evaluate(
                candidates,
                now_ts=self._watermark_ts,
                max_swell_m=self._rule.max_swell_m,
            )

        return SplitBatchResult(
            batch_key=batch_key,
            mode=mode,
            rule_version=self._rule.version,
            shard_count=shard_count,
            concurrency=concurrency,
            pack_alignment_width=pack_alignment_width,
            aggregate=merged_agg,
            merged_gradient=merged_gradient,
            step=step,
            fence_report=fence,
            allocations=alloc_rows,
            all_features=feature_tuple,
            ranked_commit_ids=ranked_commits,
            ranked_station_ids=ranked_stations,
            sector_rankings=sector_rankings,
            reconciliation=reconciliation,
            mix_decision=mix_decision,
            elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
        )

    # ------------------------------------------------------------------ public modes
    def rank_only(
        self,
        candidates: Iterable[StationSlotCandidate],
        *,
        weights: RankWeights | None = None,
    ) -> RankingSnapshot:
        """Rank candidates under fixed weights without applying a gradient step.

        This is the deterministic invariance entry point: per-sector calibration
        is fitted on the supplied canonical snapshot (masked slots excluded),
        scores use the same weight vector for every perturbation, and a single
        joint fence pass normalizes eligible scores.  Adding new sectors, extra
        no-fly slots, or a global depth offset therefore cannot reorder the
        old-sector effective ranking.
        """
        raw = tuple(candidates)
        records = self._canonical_records(raw)
        profiles = self._profile_scaler.fit_sector_profiles(records)
        self._last_profiles = profiles
        scaler = BathymetryScalerService(active_rule=self._rule)
        scaled = scaler.transform_candidates(records, profiles_override=profiles)
        features = tuple(scaled.features)
        ranker = VesselRankAccumulator(
            self._rule, initial_weights=weights or self._initial_weights
        )
        cards = ranker.score_candidates(features)
        fence = SwellWindowFenceService(self._rule).evaluate_score_cards(cards, features)
        alloc_rows = tuple(
            {
                "commit_id": w.commit_id,
                "station_id": w.station_id,
                "vessel_id": w.vessel_id,
                "slot_id": w.slot_id,
                "sector_id": w.sector_id,
                "raw_logit": w.raw_logit,
                "normalized_weight": w.normalized_weight,
                "status": w.status.value,
                "reason": w.reason,
            }
            for w in fence.weights
        )
        ranked_commits = rank_order_from_weights(fence.weights, id_field="commit_id")
        ranked_stations = rank_order_from_weights(fence.weights, id_field="station_id")
        sector_rankings: dict[str, tuple[str, ...]] = {}
        for sector_id in sorted({w.sector_id for w in fence.weights}):
            sector_rankings[sector_id] = rank_order_from_weights(
                fence.weights, sector_id=sector_id
            )
        return RankingSnapshot(
            rule_version=self._rule.version,
            weights=ranker.weights,
            fence_report=fence,
            allocations=alloc_rows,
            ranked_commit_ids=ranked_commits,
            ranked_station_ids=ranked_stations,
            sector_rankings=sector_rankings,
        )

    def run_whole(
        self,
        batch_key: str,
        candidates: Iterable[StationSlotCandidate],
        *,
        pack_alignment_width: int = 0,
    ) -> SplitBatchResult:
        """Process the entire logical batch as one shard (the reference topology)."""
        started = time.perf_counter()
        raw = tuple(candidates)
        records = self._canonical_records(raw)
        profiles = self._profile_scaler.fit_sector_profiles(records)
        self._last_profiles = profiles
        aligned = (
            pack_normalized_to_alignment(
                records, pack_alignment_width, namespace="whole"
            )
            if pack_alignment_width and pack_alignment_width > 1
            else records
        )
        plan = ShardPlan(
            shard_id=f"{batch_key}|whole", index=0, total_shards=1, records=aligned
        )
        artifact = self._process_plan_shard(plan, profiles)
        self._ledger.save_artifact(batch_key, artifact)
        return self._finalize(
            batch_key, "whole", 1, 1, pack_alignment_width, [artifact], raw,
            resumed=False, started_at=started,
        )

    def run_split(
        self,
        batch_key: str,
        candidates: Iterable[StationSlotCandidate],
        *,
        num_shards: int = 4,
        concurrency: int = 1,
        pack_alignment_width: int = 0,
        resume: bool = False,
        interrupt_after: int | None = None,
    ) -> SplitBatchResult:
        """Run shards concurrently (or sequentially), resuming ledger state.

        When ``interrupt_after`` is set, exactly that many previously-unprocessed
        shards are executed and persisted before :class:`BatchInterruptedError`
        is raised; call :meth:`resume_split` afterwards.
        """
        started = time.perf_counter()
        raw = tuple(candidates)
        plans, profiles = self.build_plan(
            batch_key,
            raw,
            num_shards=num_shards,
            pack_alignment_width=pack_alignment_width,
        )

        stored = {a.shard_id: a for a in self._ledger.load_artifacts(batch_key)}
        artifacts_by_id: dict[str, ShardArtifact] = {}
        recovered_ids: set[str] = set()
        for plan in plans:
            existing = stored.get(plan.shard_id)
            if existing is not None:
                existing.recovered = True
                artifacts_by_id[plan.shard_id] = existing
                recovered_ids.add(plan.shard_id)

        pending = [p for p in plans if p.shard_id not in artifacts_by_id]
        workers = max(1, int(concurrency))

        if interrupt_after is not None:
            budget = max(0, int(interrupt_after))
            executed = 0
            for plan in pending:
                if executed >= budget:
                    break
                artifact = self._process_plan_shard(plan, profiles)
                self._ledger.save_artifact(batch_key, artifact)
                artifacts_by_id[plan.shard_id] = artifact
                executed += 1
            completed_ids = self._ledger.completed_shard_ids(batch_key)
            if executed < len(pending):
                raise BatchInterruptedError(
                    batch_key, completed_ids, processed_in_call=executed
                )
            # All pending shards were processed within the budget -> fall through
            # to finalization.

        elif workers > 1 and len(pending) > 1:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="split-shard") as pool:
                futures = {
                    pool.submit(self._process_plan_shard, plan, profiles): plan
                    for plan in pending
                }
                for future in as_completed(futures):
                    plan = futures[future]
                    artifact = future.result()
                    self._ledger.save_artifact(batch_key, artifact)
                    artifacts_by_id[plan.shard_id] = artifact
        else:
            for plan in pending:
                artifact = self._process_plan_shard(plan, profiles)
                self._ledger.save_artifact(batch_key, artifact)
                artifacts_by_id[plan.shard_id] = artifact

        artifacts = [artifacts_by_id[p.shard_id] for p in plans]
        mode = "concurrent" if workers > 1 else "split"
        if resume or recovered_ids:
            mode = "resumed" if recovered_ids else mode
        return self._finalize(
            batch_key,
            mode,
            len(plans),
            workers,
            pack_alignment_width,
            artifacts,
            raw,
            resumed=bool(resume or recovered_ids),
            started_at=started,
        )

    def resume_split(
        self,
        batch_key: str,
        candidates: Iterable[StationSlotCandidate],
        *,
        num_shards: int = 4,
        concurrency: int = 1,
        pack_alignment_width: int = 0,
    ) -> SplitBatchResult:
        """Reload completed shards from the ledger and finish the logical batch."""
        return self.run_split(
            batch_key,
            candidates,
            num_shards=num_shards,
            concurrency=concurrency,
            pack_alignment_width=pack_alignment_width,
            resume=True,
        )

    def verify_equivalence(
        self,
        candidates: Iterable[StationSlotCandidate],
        *,
        num_shards: int = 4,
        concurrency: int = 4,
        pack_alignment_width: int = 0,
        resume_check: bool = True,
    ) -> SplitEquivalenceReport:
        """Run whole, concurrent split, and interrupt/resume and compare rankings."""
        raw = tuple(candidates)
        whole = self.run_whole(
            "verify-whole", raw, pack_alignment_width=pack_alignment_width
        )
        split = self.run_split(
            "verify-split",
            raw,
            num_shards=num_shards,
            concurrency=concurrency,
            pack_alignment_width=pack_alignment_width,
        )

        resumed: SplitBatchResult | None = None
        if resume_check and num_shards >= 2:
            resume_ledger = InMemoryShardLedger()
            resume_coordinator = SplitBatchCoordinator(
                self._rule,
                watermark_ts=self._watermark_ts,
                ledger=resume_ledger,
                initial_weights=self._initial_weights,
                mix_policy=self._mix_planner.policy if self._mix_planner else None,
                evaluate_mix=False,
            )
            try:
                resume_coordinator.run_split(
                    "verify-resume",
                    raw,
                    num_shards=num_shards,
                    concurrency=1,
                    pack_alignment_width=pack_alignment_width,
                    interrupt_after=max(1, num_shards // 2),
                )
            except BatchInterruptedError:
                pass
            resumed = resume_coordinator.resume_split(
                "verify-resume",
                raw,
                num_shards=num_shards,
                concurrency=1,
                pack_alignment_width=pack_alignment_width,
            )

        w_whole = whole.step.weights.as_dict()
        w_split = split.step.weights.as_dict()
        weights_identical = w_whole == w_split
        weight_delta = max(abs(w_whole[k] - w_split[k]) for k in w_whole)
        ranking_identical = whole.ranked_station_ids == split.ranked_station_ids
        digest_identical = whole.aggregate.digest == split.aggregate.digest
        passed = (
            ranking_identical
            and digest_identical
            and weights_identical
            and weight_delta <= 1e-12
            and split.reconciliation.accounts_match
        )
        if resumed is not None:
            passed = (
                passed
                and resumed.ranked_station_ids == whole.ranked_station_ids
                and resumed.aggregate.digest == whole.aggregate.digest
                and resumed.reconciliation.accounts_match
            )
        return SplitEquivalenceReport(
            passed=passed,
            ranking_identical=ranking_identical,
            digest_identical=digest_identical,
            weights_identical=weights_identical,
            max_weight_delta=weight_delta,
            whole=whole,
            split=split,
            resumed=resumed,
        )


# Descriptive alias used by callers that think of the coordinator as a runner.
BatchSplitRunner = SplitBatchCoordinator
ConcurrentSplitRunner = SplitBatchCoordinator


def run_split_batch(
    batch_key: str,
    candidates: Iterable[StationSlotCandidate],
    rule: VoyageRuleVersion,
    *,
    watermark_ts: int = 1_760_000_000,
    num_shards: int = 4,
    concurrency: int = 1,
    pack_alignment_width: int = 0,
    ledger: ShardLedger | None = None,
    resume: bool = False,
    interrupt_after: int | None = None,
    mix_policy: CrossSectorMixPolicy | None = None,
) -> SplitBatchResult:
    """Functional entry point: run one logical batch through the split coordinator."""
    coordinator = SplitBatchCoordinator(
        rule,
        watermark_ts=watermark_ts,
        ledger=ledger,
        mix_policy=mix_policy,
    )
    return coordinator.run_split(
        batch_key,
        candidates,
        num_shards=num_shards,
        concurrency=concurrency,
        pack_alignment_width=pack_alignment_width,
        resume=resume,
        interrupt_after=interrupt_after,
    )


def rank_candidates_fixed(
    candidates: Iterable[StationSlotCandidate],
    rule: VoyageRuleVersion,
    *,
    watermark_ts: int = 1_760_000_000,
    weights: RankWeights | None = None,
) -> RankingSnapshot:
    """Functional entry point for the fixed-weight multi-sector ranking."""
    coordinator = SplitBatchCoordinator(rule, watermark_ts=watermark_ts, evaluate_mix=False)
    return coordinator.rank_only(candidates, weights=weights)
