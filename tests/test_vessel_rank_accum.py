"""Unit tests for vessel_rank_accum micro-batch gradients, clipping, and version isolation."""

from __future__ import annotations

import math
import random
import unittest

from mooring_slot_accum.bathymetry_scaler import ScaledStationFeature, SectorScaleStatus
from mooring_slot_accum.vessel_rank_accum import (
    GradientVersionMismatchError,
    VesselRankAccumulator,
    merge_gradient_buffers,
)
from mooring_slot_accum.voyage_ver_db import VoyageRuleVersion


def _scaled_feat(
    idx: int, depth_z: float, drag_z: float, transit_z: float, priority: float,
    rule_version: int = 1, mask_active: bool = True,
) -> ScaledStationFeature:
    return ScaledStationFeature(
        f"STA-{idx:03d}|VES-01|SLOT-01|1000|{idx}", f"STA-{idx:03d}", "VES-01", "SLOT-01",
        "SEC-PHILIPPINE", 1000, idx, rule_version, depth_z, drag_z, transit_z, 2.0, priority,
        mask_active, "ACTIVE" if mask_active else "NO_GO_ZONE", SectorScaleStatus.NORMAL,
    )


class TestVesselRankAccum(unittest.TestCase):
    def test_single_micro_full_shuffled_sharded_gradient_step_equivalence(self) -> None:
        rule = VoyageRuleVersion(version=1, rule_name="v1", max_grad_norm=2.0)
        feats = [
            _scaled_feat(i, 0.25 * (i - 4), -0.18 * (i % 5), 0.14 * (i % 3), 0.15 + 0.08 * (i % 10))
            for i in range(12)
        ]

        r_full = VesselRankAccumulator(rule)
        r_full.accumulate_microbatch(feats)
        s_full = r_full.apply_accumulated_step()

        r_single = VesselRankAccumulator(rule)
        for item in feats:
            r_single.accumulate_microbatch([item])
        s_single = r_single.apply_accumulated_step()

        r_micro = VesselRankAccumulator(rule)
        for pos in range(0, len(feats), 3):
            r_micro.accumulate_microbatch(feats[pos : pos + 3])
        s_micro = r_micro.apply_accumulated_step()

        shuffled = list(feats)
        random.Random(7).shuffle(shuffled)
        r_shuf = VesselRankAccumulator(rule)
        r_shuf.accumulate_microbatch(shuffled)
        s_shuf = r_shuf.apply_accumulated_step()

        b1 = VesselRankAccumulator(rule).accumulate_microbatch(feats[:5])
        b2 = VesselRankAccumulator(rule).accumulate_microbatch(feats[5:])
        r_shard = VesselRankAccumulator(rule)
        r_shard.import_buffer(merge_gradient_buffers([b1, b2]))
        s_shard = r_shard.apply_accumulated_step()

        for step in (s_single, s_micro, s_shuf, s_shard):
            self.assertEqual(step.weights, s_full.weights)
            self.assertAlmostEqual(step.raw_grad_norm, s_full.raw_grad_norm, places=12)

    def test_global_l2_norm_clipping_bounds_extreme_gradients(self) -> None:
        rule = VoyageRuleVersion(version=1, rule_name="tight-clip", max_grad_norm=0.25)
        ranker = VesselRankAccumulator(rule)
        feats = [_scaled_feat(1, 5.0, 5.0, 5.0, 1.0)]
        ranker.accumulate_microbatch(feats)
        step = ranker.apply_accumulated_step()
        self.assertTrue(step.was_clipped)
        self.assertGreater(step.raw_grad_norm, 0.25)
        self.assertAlmostEqual(step.clipped_grad_norm, 0.25, places=9)

    def test_masked_slots_do_not_alter_gradients_or_sample_count(self) -> None:
        rule = VoyageRuleVersion(version=1, rule_name="v1")
        active = [_scaled_feat(1, 0.8, -0.5, 0.4, 0.9)]
        with_masked = active + [_scaled_feat(2, 99.0, 99.0, 99.0, 0.0, mask_active=False)]
        r1 = VesselRankAccumulator(rule)
        r1.accumulate_microbatch(active)
        s1 = r1.apply_accumulated_step()

        r2 = VesselRankAccumulator(rule)
        r2.accumulate_microbatch(with_masked)
        s2 = r2.apply_accumulated_step()
        self.assertEqual(s1.weights, s2.weights)
        self.assertEqual(s2.samples_applied, 1)
        self.assertEqual(s2.masked_skipped, 1)

    def test_step_indexed_learning_rate_decay_schedule(self) -> None:
        rule = VoyageRuleVersion(
            version=1, rule_name="decay", base_learning_rate=0.1, lr_decay=0.5
        )
        ranker = VesselRankAccumulator(rule)
        sample = [_scaled_feat(1, 1.0, 0.5, -0.5, 0.9)]
        ranker.accumulate_microbatch(sample)
        step1 = ranker.apply_accumulated_step()
        ranker.accumulate_microbatch(sample)
        step2 = ranker.apply_accumulated_step()
        self.assertAlmostEqual(step1.effective_lr, 0.1, places=12)
        self.assertAlmostEqual(step2.effective_lr, 0.1 / 1.5, places=12)

    def test_rule_switch_flushes_stale_pending_microbatch_gradients(self) -> None:
        r1 = VoyageRuleVersion(version=1, rule_name="v1")
        r2 = VoyageRuleVersion(version=2, rule_name="v2")
        ranker = VesselRankAccumulator(r1)
        ranker.accumulate_microbatch(
            [_scaled_feat(1, 1.0, 1.0, 1.0, 0.9, rule_version=1)]
        )
        self.assertEqual(ranker.pending_samples, 1)
        discarded = ranker.switch_rule(r2)
        self.assertEqual(discarded, 1)
        self.assertEqual(ranker.pending_samples, 0)
        self.assertEqual(ranker.rule_version, 2)

    def test_mismatched_version_feature_and_buffer_raise_error(self) -> None:
        r1 = VoyageRuleVersion(version=1, rule_name="v1")
        r2 = VoyageRuleVersion(version=2, rule_name="v2")
        ranker = VesselRankAccumulator(r1)
        with self.assertRaises(GradientVersionMismatchError):
            ranker.accumulate_microbatch([_scaled_feat(1, 0.5, 0.5, 0.5, 0.5, rule_version=2)])
        b2 = VesselRankAccumulator(r2).accumulate_microbatch(
            [_scaled_feat(2, 0.5, 0.5, 0.5, 0.5, rule_version=2)]
        )
        with self.assertRaises(GradientVersionMismatchError):
            ranker.import_buffer(b2)

    def test_score_candidates_handles_extreme_features_without_overflow(self) -> None:
        rule = VoyageRuleVersion(version=1, rule_name="v1", score_temperature=0.01)
        ranker = VesselRankAccumulator(rule)
        cards = ranker.score_candidates(
            [
                _scaled_feat(1, -20.0, -20.0, -20.0, 1.0),
                _scaled_feat(2, 20.0, 20.0, 20.0, 0.0),
            ]
        )
        for card in cards:
            self.assertTrue(math.isfinite(card.raw_logit))
            self.assertTrue(0.0 <= card.match_prob <= 1.0)


if __name__ == "__main__":
    unittest.main()
