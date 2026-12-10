"""Data contracts for shifted-anchor bathymetry and drag feature scaling."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class SectorScaleStatus(str, Enum):
    """Numerical health status for a sea-sector feature bucket."""

    NORMAL = "NORMAL"
    ZERO_VARIANCE = "ZERO_VARIANCE"
    EMPTY_SECTOR = "EMPTY_SECTOR"


@dataclass(frozen=True)
class SectorProfile:
    """Order-invariant shifted-anchor statistics for one ocean sector."""

    sector_id: str
    active_count: int
    depth_anchor: float
    depth_mean: float
    depth_std: float
    drag_anchor: float
    drag_mean: float
    drag_std: float
    transit_mean: float
    transit_std: float
    status: SectorScaleStatus


@dataclass(frozen=True)
class ScaledStationFeature:
    """Standardized mooring candidate feature vector aligned with rule clipping bounds."""

    commit_id: str
    station_id: str
    vessel_id: str
    slot_id: str
    sector_id: str
    event_ts: int
    seq_no: int
    rule_version: int
    depth_z: float
    drag_z: float
    transit_z: float
    swell_height_m: float
    priority_label: float
    mask_active: bool
    mask_reason: str
    sector_status: SectorScaleStatus


@dataclass(frozen=True)
class ScaledBatchResult:
    """Output of bathymetry scaling with per-sector diagnostics."""

    rule_version: int
    features: tuple[ScaledStationFeature, ...]
    sector_profiles: dict[str, SectorProfile]
    active_count: int
    masked_count: int
    zero_variance_sectors: tuple[str, ...]
    empty_sectors: tuple[str, ...]
