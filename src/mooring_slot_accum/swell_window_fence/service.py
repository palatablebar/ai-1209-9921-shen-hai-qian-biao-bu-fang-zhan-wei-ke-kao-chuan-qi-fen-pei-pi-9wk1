"""Overflow-safe shifted-max ranking normalization and bounded swell drift fence."""

from __future__ import annotations

from collections import deque
import math
from typing import Iterable, Sequence

from mooring_slot_accum.bathymetry_scaler.contracts import ScaledStationFeature
from mooring_slot_accum.swell_window_fence.contracts import (
    FenceReport,
    FenceSlotStatus,
    NormalizedSlotWeight,
    SwellTelemetrySnapshot,
)
from mooring_slot_accum.vessel_rank_accum.contracts import RankScoreCard
from mooring_slot_accum.voyage_ver_db.contracts import VoyageRuleVersion


def normalize_shifted_scores(scores: Sequence[float]) -> tuple[float, ...]:
    """Compute overflow/underflow-safe normalized exponential weights via max shifting."""
    if not scores:
        return ()
    for score in scores:
        if not math.isfinite(score):
            raise ValueError(f"non-finite score in normalize_shifted_scores: {score}")
    max_score = max(scores)
    shifted_exps = [math.exp(max(score - max_score, -745.0)) for score in scores]
    denom = math.fsum(shifted_exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(scores)
        return tuple(uniform for _ in scores)
    return tuple(val / denom for val in shifted_exps)


class SwellWindowFenceService:
    """Enforces swell safety bounds, overflow-safe weights, and bounded rolling drift checks."""

    def __init__(
        self,
        active_rule: VoyageRuleVersion,
        baseline_swell_m: float = 2.0,
        baseline_swell_std: float = 0.8,
        window_capacity: int = 64,
    ) -> None:
        self._rule = active_rule
        self._baseline_swell_m = baseline_swell_m
        self._baseline_swell_std = max(0.25, baseline_swell_std)
        self._window_capacity = max(8, window_capacity)
        self._swell_window: deque[float] = deque(maxlen=self._window_capacity)
        self._recent_quarantines: deque[str] = deque(maxlen=self._window_capacity)

    @property
    def rule_version(self) -> int:
        return self._rule.version

    @property
    def recent_quarantines(self) -> tuple[str, ...]:
        return tuple(self._recent_quarantines)

    def apply_rule(self, new_rule: VoyageRuleVersion, reset_window: bool = False) -> None:
        """Propagate updated voyage rule thresholds to the swell window fence."""
        new_rule.validate()
        self._rule = new_rule
        if reset_window:
            self._swell_window.clear()
            self._recent_quarantines.clear()

    def current_telemetry(self) -> SwellTelemetrySnapshot:
        count = len(self._swell_window)
        if count == 0:
            mean_swell = self._baseline_swell_m
            drift_score = 0.0
        else:
            mean_swell = math.fsum(self._swell_window) / count
            drift_score = abs(mean_swell - self._baseline_swell_m) / self._baseline_swell_std
        return SwellTelemetrySnapshot(
            rule_version=self._rule.version,
            window_size=count,
            window_capacity=self._window_capacity,
            rolling_mean_swell_m=mean_swell,
            baseline_swell_m=self._baseline_swell_m,
            drift_score=drift_score,
            drift_alert=drift_score > self._rule.drift_alert_threshold,
        )

    def evaluate_score_cards(
        self,
        cards: Iterable[RankScoreCard],
        feature_context: Iterable[ScaledStationFeature] = (),
    ) -> FenceReport:
        """Quarantine unsafe swell slots and compute order-invariant normalized weights."""
        _ = tuple(feature_context)
        ordered_cards = sorted(cards, key=lambda c: c.commit_id)
        eligible_cards: list[RankScoreCard] = []
        status_by_id: dict[str, tuple[FenceSlotStatus, str]] = {}
        quarantined_ids: list[str] = []
        masked_count = 0

        for card in ordered_cards:
            if not card.mask_active:
                masked_count += 1
                status_by_id[card.commit_id] = (
                    FenceSlotStatus.MASKED_EXCLUDED,
                    card.mask_reason,
                )
                continue
            if not math.isfinite(card.raw_logit) or not math.isfinite(card.swell_height_m):
                quarantined_ids.append(card.commit_id)
                self._recent_quarantines.append(card.commit_id)
                status_by_id[card.commit_id] = (
                    FenceSlotStatus.QUARANTINED_NON_FINITE,
                    "NON_FINITE_SCORE",
                )
                continue
            self._swell_window.append(card.swell_height_m)
            if card.swell_height_m > self._rule.max_swell_m:
                quarantined_ids.append(card.commit_id)
                self._recent_quarantines.append(card.commit_id)
                status_by_id[card.commit_id] = (
                    FenceSlotStatus.QUARANTINED_SWELL,
                    f"SWELL_EXCEEDS_{self._rule.max_swell_m:.2f}M",
                )
                continue
            eligible_cards.append(card)
            status_by_id[card.commit_id] = (FenceSlotStatus.ELIGIBLE, "PASS")

        eligible_logits = [c.raw_logit for c in eligible_cards]
        norm_values = normalize_shifted_scores(eligible_logits)
        weight_map = {
            card.commit_id: norm_w for card, norm_w in zip(eligible_cards, norm_values)
        }

        results: list[NormalizedSlotWeight] = []
        for card in ordered_cards:
            slot_status, reason = status_by_id[card.commit_id]
            weight = weight_map.get(card.commit_id, 0.0)
            results.append(
                NormalizedSlotWeight(
                    commit_id=card.commit_id,
                    station_id=card.station_id,
                    vessel_id=card.vessel_id,
                    slot_id=card.slot_id,
                    sector_id=card.sector_id,
                    raw_logit=card.raw_logit if math.isfinite(card.raw_logit) else 0.0,
                    normalized_weight=weight,
                    swell_height_m=card.swell_height_m if math.isfinite(card.swell_height_m) else 0.0,
                    status=slot_status,
                    reason=reason,
                )
            )

        telemetry = self.current_telemetry()
        attenuation = (
            max(0.25, 1.0 / (1.0 + telemetry.drift_score))
            if telemetry.drift_alert
            else 1.0
        )
        return FenceReport(
            rule_version=self._rule.version,
            weights=tuple(results),
            eligible_count=len(eligible_cards),
            quarantined_count=len(quarantined_ids),
            masked_count=masked_count,
            weight_sum=math.fsum(norm_values),
            max_eligible_logit=max(eligible_logits) if eligible_logits else None,
            quarantined_ids=tuple(quarantined_ids),
            telemetry=telemetry,
            recommended_attenuation=attenuation,
        )
