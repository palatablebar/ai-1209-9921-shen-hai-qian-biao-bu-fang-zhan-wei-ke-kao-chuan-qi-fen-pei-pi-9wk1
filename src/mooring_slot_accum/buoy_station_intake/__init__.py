"""Deep-sea mooring station and vessel slot candidate intake facade."""

from mooring_slot_accum.buoy_station_intake.contracts import (
    IntakeBatchResult,
    IntakePolicy,
    IntakeValidationError,
    NormalizedCandidate,
    StationSlotCandidate,
    ZoneStatus,
)
from mooring_slot_accum.buoy_station_intake.service import (
    ALIGN_PADDING_SECTOR_ID,
    ALIGN_PADDING_STATION_PREFIX,
    ALIGN_PADDING_VESSEL_ID,
    BuoyStationIntakeService,
    alignment_padding_candidates,
    canonical_sort_key,
    pack_microbatches,
    pack_normalized_to_alignment,
    pack_to_alignment,
    parse_candidate_dict,
)

__all__ = [
    "ALIGN_PADDING_SECTOR_ID",
    "ALIGN_PADDING_STATION_PREFIX",
    "ALIGN_PADDING_VESSEL_ID",
    "BuoyStationIntakeService",
    "IntakeBatchResult",
    "IntakePolicy",
    "IntakeValidationError",
    "NormalizedCandidate",
    "StationSlotCandidate",
    "ZoneStatus",
    "alignment_padding_candidates",
    "canonical_sort_key",
    "pack_microbatches",
    "pack_normalized_to_alignment",
    "pack_to_alignment",
    "parse_candidate_dict",
]
