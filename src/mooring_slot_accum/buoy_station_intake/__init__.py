"""Deep-sea mooring station and research vessel slot candidate intake facade."""

from mooring_slot_accum.buoy_station_intake.contracts import (
    IntakeBatchResult,
    IntakePolicy,
    IntakeValidationError,
    NormalizedCandidate,
    StationSlotCandidate,
    ZoneStatus,
)
from mooring_slot_accum.buoy_station_intake.service import (
    BuoyStationIntakeService,
    canonical_sort_key,
    parse_candidate_dict,
)

__all__ = [
    "BuoyStationIntakeService",
    "IntakeBatchResult",
    "IntakePolicy",
    "IntakeValidationError",
    "NormalizedCandidate",
    "StationSlotCandidate",
    "ZoneStatus",
    "canonical_sort_key",
    "parse_candidate_dict",
]
