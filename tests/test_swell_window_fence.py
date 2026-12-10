"""Unit tests for swell_window_fence overflow-safe weights and bounded drift fence."""

from __future__ import annotations

import math
import unittest

from mooring_slot_accum.swell_window_fence import (
    FenceSlotStatus,
    SwellWindowFenceService,
    normalize_shifted_scores,
)
from mooring_slot_accum.vessel_rank_accum import RankScoreCard
from mooring_slot_accum.voyage_ver_db import VoyageRuleVersion


def _card(
    idx: int, raw_logit: float, swell_m: float = 2.0,
    mask_active: bool = True, mask_reason: str = "ACTIVE",
) -> RankScoreCard:
    return RankScoreCard(
        f"STA-{idx:03d}|VES-01|SLOT-01|1000|{idx}", f"STA-{idx:03d}", "VES-01", "SLOT-01",
        "SEC-KUROSHIO", 1, raw_logit, 0.5, swell_m, mask_active, mask_reason,
    )


class TestSwellWindowFence(unittest.TestCase):
    def test_extreme_positive_and_negative_scores_avoid_overflow_and_nan(self) -> None:
        pos_weights = normalize_shifted_scores([1200.0, 1200.0, 1199.0])
        neg_weights = normalize_shifted_scores([-1200.0, -1200.0, -1201.0])
        self.assertAlmostEqual(sum(pos_weights), 1.0, places=12)
        self.assertAlmostEqual(sum(neg_weights), 1.0, places=12)
        for w_p, w_n in zip(pos_weights, neg_weights):
            self.assertTrue(math.isfinite(w_p) and w_p > 0.0)
            self.assertAlmostEqual(w_p, w_n, places=12)

    def test_swell_exceedance_quarantines_slot_with_zero_weight(self) -> None:
        rule = VoyageRuleVersion(version=1, rule_name="v1", max_swell_m=4.0)
        fence = SwellWindowFenceService(active_rule=rule)
        cards = [
            _card(1, 2.0, swell_m=2.2),
            _card(2, 10.0, swell_m=5.8),
            _card(3, 2.0, swell_m=3.1),
        ]
        report = fence.evaluate_score_cards(cards)
        self.assertEqual(report.eligible_count, 2)
        self.assertEqual(report.quarantined_count, 1)
        by_station = {w.station_id: w for w in report.weights}
        self.assertEqual(by_station["STA-002"].status, FenceSlotStatus.QUARANTINED_SWELL)
        self.assertEqual(by_station["STA-002"].normalized_weight, 0.0)
        self.assertAlmostEqual(by_station["STA-001"].normalized_weight, 0.5, places=12)
        self.assertAlmostEqual(by_station["STA-003"].normalized_weight, 0.5, places=12)

    def test_masked_slots_excluded_from_max_and_denominator(self) -> None:
        rule = VoyageRuleVersion(version=1, rule_name="v1")
        fence = SwellWindowFenceService(active_rule=rule)
        cards = [
            _card(1, 1.0, swell_m=2.0),
            _card(2, 1.0, swell_m=2.0),
            _card(3, 5000.0, swell_m=1.0, mask_active=False, mask_reason="NO_GO_ZONE"),
        ]
        report = fence.evaluate_score_cards(cards)
        by_station = {w.station_id: w for w in report.weights}
        self.assertEqual(by_station["STA-003"].status, FenceSlotStatus.MASKED_EXCLUDED)
        self.assertEqual(by_station["STA-003"].normalized_weight, 0.0)
        self.assertAlmostEqual(by_station["STA-001"].normalized_weight, 0.5, places=12)
        self.assertAlmostEqual(report.weight_sum, 1.0, places=12)

    def test_all_quarantined_or_masked_batch_returns_zero_weights_safely(self) -> None:
        rule = VoyageRuleVersion(version=1, rule_name="v1", max_swell_m=3.0)
        fence = SwellWindowFenceService(active_rule=rule)
        report = fence.evaluate_score_cards(
            [_card(1, 1.0, swell_m=6.0), _card(2, 2.0, mask_active=False)]
        )
        self.assertEqual(report.eligible_count, 0)
        self.assertEqual(report.weight_sum, 0.0)
        self.assertIsNone(report.max_eligible_logit)
        for item in report.weights:
            self.assertEqual(item.normalized_weight, 0.0)

    def test_non_finite_score_is_quarantined_without_polluting_eligible_weights(self) -> None:
        rule = VoyageRuleVersion(version=1, rule_name="v1")
        fence = SwellWindowFenceService(active_rule=rule)
        report = fence.evaluate_score_cards(
            [_card(1, math.inf, swell_m=1.5), _card(2, 3.0, swell_m=1.5)]
        )
        self.assertEqual(report.eligible_count, 1)
        self.assertEqual(report.quarantined_count, 1)
        by_station = {w.station_id: w for w in report.weights}
        self.assertEqual(by_station["STA-001"].status, FenceSlotStatus.QUARANTINED_NON_FINITE)
        self.assertAlmostEqual(by_station["STA-002"].normalized_weight, 1.0, places=12)

    def test_rolling_swell_window_stays_bounded_and_triggers_drift_alert(self) -> None:
        rule = VoyageRuleVersion(
            version=1, rule_name="v1", max_swell_m=8.0, drift_alert_threshold=1.5
        )
        fence = SwellWindowFenceService(
            active_rule=rule, baseline_swell_m=2.0, baseline_swell_std=0.5, window_capacity=10
        )
        for batch_i in range(25):
            fence.evaluate_score_cards([_card(batch_i, 1.0, swell_m=4.5)])
        telemetry = fence.current_telemetry()
        self.assertEqual(telemetry.window_size, 10)
        self.assertTrue(telemetry.drift_alert)
        self.assertGreater(telemetry.drift_score, 1.5)

    def test_rule_propagation_updates_swell_threshold_immediately(self) -> None:
        r1 = VoyageRuleVersion(version=1, rule_name="v1", max_swell_m=5.0)
        r2 = VoyageRuleVersion(version=2, rule_name="v2", max_swell_m=2.5)
        fence = SwellWindowFenceService(active_rule=r1)
        rep1 = fence.evaluate_score_cards([_card(1, 1.0, swell_m=3.5)])
        fence.apply_rule(r2, reset_window=True)
        rep2 = fence.evaluate_score_cards([_card(1, 1.0, swell_m=3.5)])
        self.assertEqual(rep1.quarantined_count, 0)
        self.assertEqual(rep2.quarantined_count, 1)
        self.assertEqual(rep2.rule_version, 2)


if __name__ == "__main__":
    unittest.main()
