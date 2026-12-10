"""Data contracts for swell window fencing and overflow-safe normalized ranking weights."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class FenceSlotStatus(str, Enum):
    """Decision state assigned to each candidate mooring window by the swell fence."""

    ELIGIBLE = "ELIGIBLE"
    QUARANTINED_SWELL = "QUARANTINED_SWELL"
    QUARANTINED_NON_FINITE = "QUARANTINED_NON_FINITE"
    MASKED_EXCLUDED = "MASKED_EXCLUDED"


@dataclass(frozen=True)
class NormalizedSlotWeight:
    """Overflow-safe normalized allocation weight for a single candidate slot."""

    commit_id: str
    station_id: str
    vessel_id: str
    slot_id: str
    sector_id: str
    raw_logit: float
    normalized_weight: float
    swell_height_m: float
    status: FenceSlotStatus
    reason: str


@dataclass(frozen=True)
class SwellTelemetrySnapshot:
    """Bounded rolling sea-state telemetry for O(1) memory drift monitoring."""

    rule_version: int
    window_size: int
    window_capacity: int
    rolling_mean_swell_m: float
    baseline_swell_m: float
    drift_score: float
    drift_alert: bool


@dataclass(frozen=True)
class FenceReport:
    """Full output of swell window fencing and shifted-max weight normalization."""

    rule_version: int
    weights: tuple[NormalizedSlotWeight, ...]
    eligible_count: int
    quarantined_count: int
    masked_count: int
    weight_sum: float
    max_eligible_logit: float | None
    quarantined_ids: tuple[str, ...]
    telemetry: SwellTelemetrySnapshot
    recommended_attenuation: float = 1.0  # Phase-2 hook: adaptive shard downweighting
