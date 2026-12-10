"""Exact 10**9 scaled-integer cruise slot shard reduction and retraction facade."""

from mooring_slot_accum.cruise_slot_sum.contracts import (
    FIXED_SCALE,
    ShardVersionMismatchError,
    SlotContribution,
    SlotShardAggregate,
    dequantize_fixed,
    quantize_fixed,
)
from mooring_slot_accum.cruise_slot_sum.service import (
    CruiseSlotAccumulator,
    merge_shard_aggregates,
    reduce_features_sharded,
)

__all__ = [
    "CruiseSlotAccumulator",
    "FIXED_SCALE",
    "ShardVersionMismatchError",
    "SlotContribution",
    "SlotShardAggregate",
    "dequantize_fixed",
    "merge_shard_aggregates",
    "quantize_fixed",
    "reduce_features_sharded",
]
