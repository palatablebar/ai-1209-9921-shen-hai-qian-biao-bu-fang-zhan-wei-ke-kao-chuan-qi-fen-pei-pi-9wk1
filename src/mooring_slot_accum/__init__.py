"""Deep-sea mooring station and research vessel slot allocation alignment package."""

from mooring_slot_accum.batch_coordinator import (
    BatchInterruptedError,
    BatchSplitRunner,
    ConcurrentSplitRunner,
    InMemoryShardLedger,
    ShardAccount,
    ShardArtifact,
    ShardPlan,
    SplitBatchCoordinator,
    SplitBatchResult,
    SplitEquivalenceReport,
    StoreShardLedger,
    rank_candidates_fixed,
    run_split_batch,
)
from mooring_slot_accum.buoy_station_intake import (
    BuoyStationIntakeService,
    IntakePolicy,
    StationSlotCandidate,
    ZoneStatus,
    alignment_padding_candidates,
    canonical_sort_key,
    pack_microbatches,
    pack_normalized_to_alignment,
    pack_to_alignment,
    parse_candidate_dict,
)
from mooring_slot_accum.cross_sector_mix import (
    CrossSectorMixDecision,
    CrossSectorMixPlanner,
    CrossSectorMixPolicy,
    CrossSectorMixService,
    VesselMixPlan,
    decide_cross_sector_mix,
    evaluate_cross_sector_mix,
    plan_cross_sector_mix,
    rank_order_from_weights,
)
from mooring_slot_accum.pipeline import (
    AllocationBatchResponse,
    MooringAllocationPipeline,
)

__version__ = "0.2.0"

__all__ = [
    "AllocationBatchResponse",
    "MooringAllocationPipeline",
    # intake / pack alignment
    "BuoyStationIntakeService",
    "IntakePolicy",
    "StationSlotCandidate",
    "ZoneStatus",
    "parse_candidate_dict",
    "canonical_sort_key",
    "pack_to_alignment",
    "pack_microbatches",
    "pack_normalized_to_alignment",
    "alignment_padding_candidates",
    # split / concurrent / resume coordination
    "SplitBatchCoordinator",
    "BatchSplitRunner",
    "ConcurrentSplitRunner",
    "BatchInterruptedError",
    "InMemoryShardLedger",
    "StoreShardLedger",
    "ShardArtifact",
    "ShardPlan",
    "ShardAccount",
    "SplitBatchResult",
    "SplitEquivalenceReport",
    "run_split_batch",
    "rank_candidates_fixed",
    # cross-sector mix decision
    "CrossSectorMixPlanner",
    "CrossSectorMixPolicy",
    "CrossSectorMixDecision",
    "CrossSectorMixService",
    "VesselMixPlan",
    "evaluate_cross_sector_mix",
    "decide_cross_sector_mix",
    "plan_cross_sector_mix",
    "rank_order_from_weights",
    "__version__",
]
