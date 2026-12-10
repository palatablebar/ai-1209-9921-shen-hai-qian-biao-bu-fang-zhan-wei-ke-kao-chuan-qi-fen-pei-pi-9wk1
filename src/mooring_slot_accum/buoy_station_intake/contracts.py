"""Data contracts for mooring station and vessel slot intake."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math


class ZoneStatus(str, Enum):
    """Operational availability status for a candidate mooring slot."""

    OPEN = "OPEN"
    NO_GO_ZONE = "NO_GO_ZONE"
    MAINTENANCE_IDLE = "MAINTENANCE_IDLE"
    PADDING_SLOT = "PADDING_SLOT"


class IntakeValidationError(ValueError):
    """Raised when an incoming station slot record violates required schema constraints."""


@dataclass(frozen=True)
class IntakePolicy:
    """Policy governing causal watermark enforcement and masking rules."""

    watermark_ts: int
    allow_negative_bathymetry: bool = False
    max_transit_hours: float = 2400.0
    pack_alignment_width: int = 0  # Phase-2 hook: dynamic micro-batch padding width

    def validate(self) -> None:
        if self.watermark_ts < 0:
            raise IntakeValidationError("watermark_ts must be non-negative")
        if self.max_transit_hours <= 0.0 or not math.isfinite(self.max_transit_hours):
            raise IntakeValidationError("max_transit_hours must be positive and finite")
        if self.pack_alignment_width < 0:
            raise IntakeValidationError("pack_alignment_width must be non-negative")


@dataclass(frozen=True)
class StationSlotCandidate:
    """Raw candidate pairing a deep-sea mooring station with a research vessel slot."""

    station_id: str
    vessel_id: str
    slot_id: str
    sector_id: str
    event_ts: int
    seq_no: int
    bathymetry_m: float
    current_drag: float
    transit_hours: float
    swell_height_m: float
    priority_label: float
    zone_status: str = ZoneStatus.OPEN.value

    def commit_id(self) -> str:
        """Stable deterministic identifier for commit tracking and retraction."""
        return f"{self.station_id}|{self.vessel_id}|{self.slot_id}|{self.event_ts}|{self.seq_no}"


@dataclass(frozen=True)
class NormalizedCandidate:
    """Canonicalized and mask-annotated station slot ready for downstream scaling."""

    commit_id: str
    station_id: str
    vessel_id: str
    slot_id: str
    sector_id: str
    event_ts: int
    seq_no: int
    bathymetry_m: float
    current_drag: float
    transit_hours: float
    swell_height_m: float
    priority_label: float
    zone_status: ZoneStatus
    mask_active: bool
    mask_reason: str


@dataclass(frozen=True)
class IntakeBatchResult:
    """Output of causal watermark filtering, masking, and canonical ordering."""

    watermark_ts: int
    candidates: tuple[NormalizedCandidate, ...]
    active_count: int
    masked_count: int
    future_blocked_count: int
    duplicate_dropped_count: int
    future_blocked_ids: tuple[str, ...]
    batch_digest: str
