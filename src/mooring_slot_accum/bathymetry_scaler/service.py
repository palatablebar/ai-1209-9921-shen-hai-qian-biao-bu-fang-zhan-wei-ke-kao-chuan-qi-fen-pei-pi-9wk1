"""Shifted-anchor feature scaling with zero-variance and empty-sector protection."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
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


@dataclass(frozen=True)
class _FeatureMoments:
    """Mergeable shifted sufficient statistics in arbitrary-precision Decimal.

    Stores ``n`` and, relative to ``anchor`` (the smallest observed raw value),
    ``s1 = sum(x - anchor)`` and ``s2 = sum((x - anchor)^2)``.  Merging two
    buckets with different anchors is exact via the standard shift identity, so
    cumulative per-sector calibration never loses the high-baseline anchor and
    stays invariant to a global additive depth offset.
    """

    count: int
    anchor: Decimal
    sum_shift: Decimal
    sum_sq_shift: Decimal

    @classmethod
    def from_values(cls, values: list[float]) -> "_FeatureMoments | None":
        if not values:
            return None
        anchor = min(values)
        anchor_dec = Decimal(repr(anchor))
        shifted = [Decimal(repr(v)) - anchor_dec for v in values]
        return cls(
            count=len(values),
            anchor=anchor_dec,
            sum_shift=sum(shifted, Decimal(0)),
            sum_sq_shift=sum((d * d for d in shifted), Decimal(0)),
        )

    def merge(self, other: "_FeatureMoments") -> "_FeatureMoments":
        anchor = min(self.anchor, other.anchor)
        merged_s1 = Decimal(0)
        merged_s2 = Decimal(0)
        for bucket in (self, other):
            delta = bucket.anchor - anchor  # shift bucket values onto `anchor`
            n = Decimal(bucket.count)
            merged_s1 += bucket.sum_shift + n * delta
            merged_s2 += (
                bucket.sum_sq_shift
                + Decimal(2) * delta * bucket.sum_shift
                + n * delta * delta
            )
        return _FeatureMoments(
            count=self.count + other.count,
            anchor=anchor,
            sum_shift=merged_s1,
            sum_sq_shift=merged_s2,
        )

    def to_float_moments(self) -> tuple[float, float, float]:
        """Return ``(anchor_float, mean_float, std_float)`` with eps guarding."""
        if self.count <= 0:
            return 0.0, 0.0, 0.0
        n = Decimal(self.count)
        mean_shift = self.sum_shift / n
        mean_dec = self.anchor + mean_shift
        variance_dec = self.sum_sq_shift / n - mean_shift * mean_shift
        variance = float(variance_dec)
        anchor_f = float(self.anchor)
        mean_f = float(mean_dec)
        if variance <= _VARIANCE_EPS or not math.isfinite(variance):
            return anchor_f, mean_f, 0.0
        return anchor_f, mean_f, math.sqrt(variance)


@dataclass
class _SectorCalibration:
    """Cumulative depth/drag/transit moments for one ocean sector bucket."""

    depth: _FeatureMoments | None = None
    drag: _FeatureMoments | None = None
    transit: _FeatureMoments | None = None
    active_count: int = 0

    @classmethod
    def from_candidates(cls, items: list[NormalizedCandidate]) -> "_SectorCalibration":
        return cls(
            depth=_FeatureMoments.from_values([i.bathymetry_m for i in items]),
            drag=_FeatureMoments.from_values([i.current_drag for i in items]),
            transit=_FeatureMoments.from_values([i.transit_hours for i in items]),
            active_count=len(items),
        )

    def merge_candidates(self, items: list[NormalizedCandidate]) -> "_SectorCalibration":
        other = _SectorCalibration.from_candidates(items)
        return _SectorCalibration(
            depth=self._merge_feature(self.depth, other.depth),
            drag=self._merge_feature(self.drag, other.drag),
            transit=self._merge_feature(self.transit, other.transit),
            active_count=self.active_count + other.active_count,
        )

    @staticmethod
    def _merge_feature(
        left: _FeatureMoments | None, right: _FeatureMoments | None
    ) -> _FeatureMoments | None:
        if left is None:
            return right
        if right is None:
            return left
        return left.merge(right)

    def to_profile(self, sector_id: str) -> SectorProfile:
        if self.active_count <= 0 or self.depth is None or self.drag is None:
            return SectorProfile(
                sector_id=sector_id, active_count=0, depth_anchor=0.0, depth_mean=0.0,
                depth_std=0.0, drag_anchor=0.0, drag_mean=0.0, drag_std=0.0,
                transit_mean=0.0, transit_std=0.0, status=SectorScaleStatus.EMPTY_SECTOR,
            )
        d_anchor, d_mean, d_std = self.depth.to_float_moments()
        g_anchor, g_mean, g_std = self.drag.to_float_moments()
        if self.transit is not None:
            _, t_mean, t_std = self.transit.to_float_moments()
        else:
            t_mean = t_std = 0.0
        status = (
            SectorScaleStatus.ZERO_VARIANCE
            if d_std <= _VARIANCE_EPS or g_std <= _VARIANCE_EPS
            else SectorScaleStatus.NORMAL
        )
        return SectorProfile(
            sector_id=sector_id,
            active_count=self.active_count,
            depth_anchor=d_anchor,
            depth_mean=d_mean,
            depth_std=d_std,
            drag_anchor=g_anchor,
            drag_mean=g_mean,
            drag_std=g_std,
            transit_mean=t_mean,
            transit_std=t_std,
            status=status,
        )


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
        #: Cumulative mergeable calibration buckets keyed by sector.  Once an
        #: old sea area has been calibrated, later onboarding of new sectors only
        #: adds buckets and never wipes the old sector's calibration.
        self._calibration: dict[str, _SectorCalibration] = {}
        #: Commit ids already absorbed into cumulative calibration, matching the
        #: accumulator's idempotent dedup so overlapping/resumed batches cannot
        #: double-weight a station's depth moments.
        self._seen_commits: set[str] = set()

    @property
    def active_rule(self) -> VoyageRuleVersion:
        return self._rule

    @property
    def sector_profiles(self) -> dict[str, SectorProfile]:
        return dict(self._profiles)

    @property
    def calibration_sectors(self) -> tuple[str, ...]:
        return tuple(sorted(self._calibration.keys()))

    def get_sector_profile(self, sector_id: str) -> SectorProfile | None:
        return self._profiles.get(sector_id)

    def load_sector_profiles(
        self, profiles: Mapping[str, SectorProfile]
    ) -> dict[str, SectorProfile]:
        """Adopt profiles fitted by another component (e.g. the split coordinator).

        Existing cumulative merge buckets and commit dedup state are dropped;
        subsequent :meth:`update_sector_profiles` calls rebuild merge state from
        new batches while preserving any sector profile not refreshed.
        """
        self._profiles = dict(profiles)
        self._calibration = {}
        self._seen_commits = set()
        return dict(self._profiles)

    def adopt_calibration_from(self, other: "BathymetryScalerService") -> None:
        """Adopt another scaler's profiles, merge buckets, and commit dedup set.

        Used by the pipeline after a split-batch run so the long-lived scaler
        keeps exactly the per-sector calibration shared by all shards.
        """
        self._profiles = dict(other.sector_profiles)
        self._calibration = dict(getattr(other, "_calibration", {}))
        self._seen_commits = set(getattr(other, "_seen_commits", set()))

    def apply_rule(self, rule: VoyageRuleVersion) -> None:
        """Propagate an updated voyage rule version to the scaler."""
        rule.validate()
        self._rule = rule

    def fit_sector_profiles(
        self,
        candidates: Iterable[NormalizedCandidate],
        declared_sectors: Iterable[str] = (),
    ) -> dict[str, SectorProfile]:
        """Calibrate per-sector shifted-anchor profiles while excluding masked slots.

        This is a full (re)fit of the supplied snapshot: existing profiles and
        cumulative buckets are replaced.  Streaming onboarding should use
        :meth:`update_sector_profiles` to preserve prior calibration.
        """
        grouped: dict[str, list[NormalizedCandidate]] = defaultdict(list)
        all_sectors: set[str] = set(declared_sectors)
        seen_commits: set[str] = set()

        for cand in candidates:
            all_sectors.add(cand.sector_id)
            if cand.mask_active:
                grouped[cand.sector_id].append(cand)
                seen_commits.add(cand.commit_id)

        profiles: dict[str, SectorProfile] = {}
        calibration: dict[str, _SectorCalibration] = {}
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
            calibration[sector_id] = _SectorCalibration.from_candidates(active_items)

        self._profiles = profiles
        self._calibration = calibration
        self._seen_commits = seen_commits
        return dict(profiles)

    def update_sector_profiles(
        self,
        candidates: Iterable[NormalizedCandidate],
        declared_sectors: Iterable[str] = (),
    ) -> dict[str, SectorProfile]:
        """Merge a new batch into cumulative per-sector calibration.

        Sectors absent from this batch keep their previously fitted
        :class:`SectorProfile` object byte-for-byte, so adding a brand-new sea
        area (or extra masked no-fly slots) cannot perturb the old sea area's
        effective ranking.  Active samples for known sectors are merged with
        exact shifted sufficient statistics.
        """
        grouped: dict[str, list[NormalizedCandidate]] = defaultdict(list)
        all_sectors: set[str] = set(declared_sectors)
        for cand in candidates:
            all_sectors.add(cand.sector_id)
            if cand.mask_active and cand.commit_id not in self._seen_commits:
                grouped[cand.sector_id].append(cand)
                self._seen_commits.add(cand.commit_id)

        profiles = dict(self._profiles)
        for sector_id in sorted(all_sectors):
            active_items = grouped.get(sector_id, [])
            existing = profiles.get(sector_id)
            if not active_items:
                if existing is None:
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

            calibration = self._calibration.get(sector_id)
            if calibration is None:
                calibration = _SectorCalibration.from_candidates(active_items)
            else:
                calibration = calibration.merge_candidates(active_items)
            self._calibration[sector_id] = calibration
            profiles[sector_id] = calibration.to_profile(sector_id)

        self._profiles = profiles
        return dict(profiles)

    # Backward-friendly alias for callers that think in terms of merging.
    merge_sector_profiles = update_sector_profiles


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
