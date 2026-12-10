"""Shifted-anchor feature scaling with zero-variance and empty-sector protection."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
import math
from typing import Iterable, Mapping

from mooring_slot_accum.bathymetry_scaler.contracts import (
    ScaledBatchResult,
    ScaledStationFeature,
    SectorProfile,
    SectorScaleStatus,
)
from mooring_slot_accum.buoy_station_intake.contracts import NormalizedCandidate
from mooring_slot_accum.voyage_ver_db.contracts import VoyageRuleVersion

_VARIANCE_EPS = 1e-12


def _shifted_moments(values: list[float]) -> tuple[float, float, float]:
    """Compute (anchor, mean, std) using order-invariant shifted exact decimal differences."""
    if not values:
        return 0.0, 0.0, 0.0
    anchor = min(values)
    anchor_dec = Decimal(repr(anchor))
    count = len(values)
    shifted = [Decimal(repr(v)) - anchor_dec for v in values]
    mean_shift = sum(shifted, Decimal(0)) / Decimal(count)
    mean_dec = anchor_dec + mean_shift
    sq_sum = sum((d - mean_shift) * (d - mean_shift) for d in shifted)
    variance = float(sq_sum / Decimal(count))
    if variance <= _VARIANCE_EPS or not math.isfinite(variance):
        return anchor, float(mean_dec), 0.0
    return anchor, float(mean_dec), math.sqrt(variance)


def _clip_zscore(value: float, mean: float, std: float, clip_sigma: float) -> float:
    if std <= _VARIANCE_EPS:
        return 0.0
    z = (value - mean) / std
    if not math.isfinite(z):
        return 0.0
    if z > clip_sigma:
        return clip_sigma
    if z < -clip_sigma:
        return -clip_sigma
    return z


class BathymetryScalerService:
    """Computes shifted-anchor sector profiles and deterministic scaled features."""

    def __init__(self, active_rule: VoyageRuleVersion) -> None:
        self._rule = active_rule
        self._profiles: dict[str, SectorProfile] = {}

    @property
    def active_rule(self) -> VoyageRuleVersion:
        return self._rule

    @property
    def sector_profiles(self) -> dict[str, SectorProfile]:
        return dict(self._profiles)

    def apply_rule(self, rule: VoyageRuleVersion) -> None:
        """Propagate an updated voyage rule version to the scaler."""
        rule.validate()
        self._rule = rule

    def fit_sector_profiles(
        self,
        candidates: Iterable[NormalizedCandidate],
        declared_sectors: Iterable[str] = (),
    ) -> dict[str, SectorProfile]:
        """Calibrate per-sector shifted-anchor profiles while excluding masked slots."""
        grouped: dict[str, list[NormalizedCandidate]] = defaultdict(list)
        all_sectors: set[str] = set(declared_sectors)

        for cand in candidates:
            all_sectors.add(cand.sector_id)
            if cand.mask_active:
                grouped[cand.sector_id].append(cand)

        profiles: dict[str, SectorProfile] = {}
        for sector_id in sorted(all_sectors):
            active_items = grouped.get(sector_id, [])
            if not active_items:
                profiles[sector_id] = SectorProfile(
                    sector_id=sector_id,
                    active_count=0,
                    depth_anchor=0.0,
                    depth_mean=0.0,
                    depth_std=0.0,
                    drag_anchor=0.0,
                    drag_mean=0.0,
                    drag_std=0.0,
                    transit_mean=0.0,
                    transit_std=0.0,
                    status=SectorScaleStatus.EMPTY_SECTOR,
                )
                continue

            depth_anchor, depth_mean, depth_std = _shifted_moments(
                [item.bathymetry_m for item in active_items]
            )
            drag_anchor, drag_mean, drag_std = _shifted_moments(
                [item.current_drag for item in active_items]
            )
            _, transit_mean, transit_std = _shifted_moments(
                [item.transit_hours for item in active_items]
            )
            status = (
                SectorScaleStatus.ZERO_VARIANCE
                if (depth_std <= _VARIANCE_EPS or drag_std <= _VARIANCE_EPS)
                else SectorScaleStatus.NORMAL
            )
            profiles[sector_id] = SectorProfile(
                sector_id=sector_id,
                active_count=len(active_items),
                depth_anchor=depth_anchor,
                depth_mean=depth_mean,
                depth_std=depth_std,
                drag_anchor=drag_anchor,
                drag_mean=drag_mean,
                drag_std=drag_std,
                transit_mean=transit_mean,
                transit_std=transit_std,
                status=status,
            )

        self._profiles = profiles
        return dict(profiles)

    def transform_candidates(
        self,
        candidates: Iterable[NormalizedCandidate],
        profiles_override: Mapping[str, SectorProfile] | None = None,
    ) -> ScaledBatchResult:
        """Transform candidates deterministically using fitted sector profiles."""
        active_profiles = (
            dict(profiles_override) if profiles_override is not None else dict(self._profiles)
        )
        clip_sigma = self._rule.depth_clip_sigma
        scaled_list: list[ScaledStationFeature] = []
        active_count = 0
        masked_count = 0

        for cand in candidates:
            profile = active_profiles.get(cand.sector_id)
            if profile is None:
                profile = SectorProfile(
                    sector_id=cand.sector_id,
                    active_count=0,
                    depth_anchor=0.0,
                    depth_mean=0.0,
                    depth_std=0.0,
                    drag_anchor=0.0,
                    drag_mean=0.0,
                    drag_std=0.0,
                    transit_mean=0.0,
                    transit_std=0.0,
                    status=SectorScaleStatus.EMPTY_SECTOR,
                )
                active_profiles[cand.sector_id] = profile

            if not cand.mask_active:
                masked_count += 1
                scaled_list.append(
                    ScaledStationFeature(
                        commit_id=cand.commit_id,
                        station_id=cand.station_id,
                        vessel_id=cand.vessel_id,
                        slot_id=cand.slot_id,
                        sector_id=cand.sector_id,
                        event_ts=cand.event_ts,
                        seq_no=cand.seq_no,
                        rule_version=self._rule.version,
                        depth_z=0.0,
                        drag_z=0.0,
                        transit_z=0.0,
                        swell_height_m=0.0,
                        priority_label=0.0,
                        mask_active=False,
                        mask_reason=cand.mask_reason,
                        sector_status=profile.status,
                    )
                )
                continue

            active_count += 1
            depth_z = _clip_zscore(
                cand.bathymetry_m, profile.depth_mean, profile.depth_std, clip_sigma
            )
            drag_z = _clip_zscore(
                cand.current_drag, profile.drag_mean, profile.drag_std, clip_sigma
            )
            transit_z = _clip_zscore(
                cand.transit_hours, profile.transit_mean, profile.transit_std, clip_sigma
            )
            scaled_list.append(
                ScaledStationFeature(
                    commit_id=cand.commit_id,
                    station_id=cand.station_id,
                    vessel_id=cand.vessel_id,
                    slot_id=cand.slot_id,
                    sector_id=cand.sector_id,
                    event_ts=cand.event_ts,
                    seq_no=cand.seq_no,
                    rule_version=self._rule.version,
                    depth_z=depth_z,
                    drag_z=drag_z,
                    transit_z=transit_z,
                    swell_height_m=cand.swell_height_m,
                    priority_label=cand.priority_label,
                    mask_active=True,
                    mask_reason=cand.mask_reason,
                    sector_status=profile.status,
                )
            )

        zero_var = tuple(
            sorted(
                sid
                for sid, prof in active_profiles.items()
                if prof.status == SectorScaleStatus.ZERO_VARIANCE
            )
        )
        empty_sec = tuple(
            sorted(
                sid
                for sid, prof in active_profiles.items()
                if prof.status == SectorScaleStatus.EMPTY_SECTOR
            )
        )
        return ScaledBatchResult(
            rule_version=self._rule.version,
            features=tuple(scaled_list),
            sector_profiles=active_profiles,
            active_count=active_count,
            masked_count=masked_count,
            zero_variance_sectors=zero_var,
            empty_sectors=empty_sec,
        )

    def fit_and_transform(
        self,
        candidates: Iterable[NormalizedCandidate],
        declared_sectors: Iterable[str] = (),
    ) -> ScaledBatchResult:
        """Fit profiles on a candidate snapshot and transform the same snapshot."""
        materialized = tuple(candidates)
        profiles = self.fit_sector_profiles(materialized, declared_sectors=declared_sectors)
        return self.transform_candidates(materialized, profiles_override=profiles)
