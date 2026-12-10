"""Deterministic exact scaled-integer cruise slot accumulator and shard reducer."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from typing import Iterable, Sequence

from mooring_slot_accum.bathymetry_scaler.contracts import ScaledStationFeature
from mooring_slot_accum.cruise_slot_sum.contracts import (
    FIXED_SCALE,
    ShardVersionMismatchError,
    SlotContribution,
    SlotShardAggregate,
    quantize_fixed,
)
from mooring_slot_accum.voyage_ver_db.contracts import VoyageRuleVersion


def _build_contribution(feature: ScaledStationFeature) -> SlotContribution:
    depth_q = quantize_fixed(feature.depth_z)
    drag_q = quantize_fixed(feature.drag_z)
    transit_q = quantize_fixed(feature.transit_z)
    priority_q = quantize_fixed(feature.priority_label)
    # Deterministic linear composite feature in exact integer domain:
    # 0.40 * priority - 0.25 * depth_z - 0.20 * drag_z - 0.15 * transit_z
    composite_num = 40 * priority_q - 25 * depth_q - 20 * drag_q - 15 * transit_q
    composite_q = (composite_num + (50 if composite_num >= 0 else -50)) // 100
    return SlotContribution(
        commit_id=feature.commit_id,
        depth_q=depth_q,
        drag_q=drag_q,
        transit_q=transit_q,
        priority_q=priority_q,
        composite_q=composite_q,
        composite_sq_q2=composite_q * composite_q,
    )


def merge_shard_aggregates(
    aggregates: Sequence[SlotShardAggregate],
    merged_shard_id: str = "merged",
) -> SlotShardAggregate:
    """Associatively and commutatively merge shard aggregates of the same rule version."""
    if not aggregates:
        raise ValueError("cannot merge empty sequence of shard aggregates")
    version = aggregates[0].rule_version
    for agg in aggregates[1:]:
        if agg.rule_version != version:
            raise ShardVersionMismatchError(
                f"cannot merge shard v{agg.rule_version} into v{version}"
            )
    return SlotShardAggregate(
        rule_version=version,
        shard_id=merged_shard_id,
        active_count=sum(a.active_count for a in aggregates),
        masked_ignored_count=sum(a.masked_ignored_count for a in aggregates),
        sum_depth_q=sum(a.sum_depth_q for a in aggregates),
        sum_drag_q=sum(a.sum_drag_q for a in aggregates),
        sum_transit_q=sum(a.sum_transit_q for a in aggregates),
        sum_priority_q=sum(a.sum_priority_q for a in aggregates),
        sum_composite_q=sum(a.sum_composite_q for a in aggregates),
        sum_composite_sq_q2=sum(a.sum_composite_sq_q2 for a in aggregates),
        drift_attenuation_q=FIXED_SCALE,
    )


class CruiseSlotAccumulator:
    """Exact 10**9 scaled-integer accumulator with reversible late-station retraction."""

    def __init__(
        self,
        active_rule: VoyageRuleVersion,
        shard_id: str = "primary",
        max_retract_ledger: int = 4096,
    ) -> None:
        self._rule = active_rule
        self._shard_id = shard_id
        self._max_retract_ledger = max(16, max_retract_ledger)
        self._active_count = 0
        self._masked_ignored_count = 0
        self._sum_depth_q = 0
        self._sum_drag_q = 0
        self._sum_transit_q = 0
        self._sum_priority_q = 0
        self._sum_composite_q = 0
        self._sum_composite_sq_q2 = 0
        self._ledger: OrderedDict[str, SlotContribution] = OrderedDict()

    @property
    def rule_version(self) -> int:
        return self._rule.version

    def reset_for_rule(
        self,
        rule: VoyageRuleVersion,
        checkpoint_json: str | None = None,
    ) -> None:
        """Isolate stale sums when rule version changes or restore a saved checkpoint."""
        self._rule = rule
        self._ledger.clear()
        if checkpoint_json:
            data = json.loads(checkpoint_json)
            if int(data["rule_version"]) != rule.version:
                raise ShardVersionMismatchError(
                    f"checkpoint rule_version {data['rule_version']} != {rule.version}"
                )
            self._active_count = int(data["active_count"])
            self._masked_ignored_count = int(data.get("masked_ignored_count", 0))
            self._sum_depth_q = int(data["sum_depth_q"])
            self._sum_drag_q = int(data["sum_drag_q"])
            self._sum_transit_q = int(data["sum_transit_q"])
            self._sum_priority_q = int(data["sum_priority_q"])
            self._sum_composite_q = int(data["sum_composite_q"])
            self._sum_composite_sq_q2 = int(data["sum_composite_sq_q2"])
            return

        self._active_count = 0
        self._masked_ignored_count = 0
        self._sum_depth_q = 0
        self._sum_drag_q = 0
        self._sum_transit_q = 0
        self._sum_priority_q = 0
        self._sum_composite_q = 0
        self._sum_composite_sq_q2 = 0

    def accumulate(self, features: Iterable[ScaledStationFeature]) -> SlotShardAggregate:
        """Accumulate scaled features in exact integer domain with zero mask contribution."""
        for feat in features:
            if feat.rule_version != self._rule.version:
                raise ShardVersionMismatchError(
                    f"feature rule_version {feat.rule_version} != active v{self._rule.version}"
                )
            if not feat.mask_active:
                self._masked_ignored_count += 1
                continue
            if feat.commit_id in self._ledger:
                continue
            contrib = _build_contribution(feat)
            self._active_count += 1
            self._sum_depth_q += contrib.depth_q
            self._sum_drag_q += contrib.drag_q
            self._sum_transit_q += contrib.transit_q
            self._sum_priority_q += contrib.priority_q
            self._sum_composite_q += contrib.composite_q
            self._sum_composite_sq_q2 += contrib.composite_sq_q2
            self._ledger[feat.commit_id] = contrib
            if len(self._ledger) > self._max_retract_ledger:
                self._ledger.popitem(last=False)
        return self.snapshot()

    def retract(self, commit_ids: Iterable[str]) -> tuple[str, ...]:
        """Reversibly subtract previously committed stations without float residual drift."""
        retracted: list[str] = []
        for cid in commit_ids:
            contrib = self._ledger.pop(cid, None)
            if contrib is None:
                continue
            self._active_count = max(0, self._active_count - 1)
            self._sum_depth_q -= contrib.depth_q
            self._sum_drag_q -= contrib.drag_q
            self._sum_transit_q -= contrib.transit_q
            self._sum_priority_q -= contrib.priority_q
            self._sum_composite_q -= contrib.composite_q
            self._sum_composite_sq_q2 -= contrib.composite_sq_q2
            retracted.append(cid)
        return tuple(retracted)

    def snapshot(self) -> SlotShardAggregate:
        return SlotShardAggregate(
            rule_version=self._rule.version,
            shard_id=self._shard_id,
            active_count=self._active_count,
            masked_ignored_count=self._masked_ignored_count,
            sum_depth_q=self._sum_depth_q,
            sum_drag_q=self._sum_drag_q,
            sum_transit_q=self._sum_transit_q,
            sum_priority_q=self._sum_priority_q,
            sum_composite_q=self._sum_composite_q,
            sum_composite_sq_q2=self._sum_composite_sq_q2,
            drift_attenuation_q=FIXED_SCALE,
        )

    def to_checkpoint_json(self) -> str:
        snap = self.snapshot()
        return json.dumps(
            {
                "rule_version": snap.rule_version,
                "active_count": snap.active_count,
                "masked_ignored_count": snap.masked_ignored_count,
                "sum_depth_q": str(snap.sum_depth_q),
                "sum_drag_q": str(snap.sum_drag_q),
                "sum_transit_q": str(snap.sum_transit_q),
                "sum_priority_q": str(snap.sum_priority_q),
                "sum_composite_q": str(snap.sum_composite_q),
                "sum_composite_sq_q2": str(snap.sum_composite_sq_q2),
            },
            sort_keys=True,
        )


def reduce_features_sharded(
    features: Iterable[ScaledStationFeature],
    active_rule: VoyageRuleVersion,
    num_shards: int = 4,
) -> SlotShardAggregate:
    """Partition features across deterministic hash shards, reduce independently, and merge."""
    shard_count = max(1, num_shards)
    buckets: list[list[ScaledStationFeature]] = [[] for _ in range(shard_count)]
    for feat in features:
        h = int(hashlib.sha256(feat.commit_id.encode("utf-8")).hexdigest()[:8], 16)
        buckets[h % shard_count].append(feat)

    shard_aggs: list[SlotShardAggregate] = []
    for idx, bucket in enumerate(buckets):
        acc = CruiseSlotAccumulator(active_rule=active_rule, shard_id=f"shard-{idx}")
        shard_aggs.append(acc.accumulate(bucket))
    return merge_shard_aggregates(shard_aggs, merged_shard_id="sharded-merged")
