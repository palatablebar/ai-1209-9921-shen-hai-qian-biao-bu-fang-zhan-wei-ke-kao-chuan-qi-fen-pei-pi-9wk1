"""Unit tests for cruise_slot_sum exact 10**9 scaled-integer reduction and retraction."""

from __future__ import annotations

import random
import unittest

from mooring_slot_accum.bathymetry_scaler import ScaledStationFeature, SectorScaleStatus
from mooring_slot_accum.cruise_slot_sum import (
    CruiseSlotAccumulator,
    ShardVersionMismatchError,
    dequantize_fixed,
    merge_shard_aggregates,
    quantize_fixed,
    reduce_features_sharded,
)
from mooring_slot_accum.voyage_ver_db import VoyageRuleVersion


def _feat(
    idx: int, depth_z: float, drag_z: float, transit_z: float, priority: float,
    rule_version: int = 1, mask_active: bool = True,
) -> ScaledStationFeature:
    return ScaledStationFeature(
        f"STA-{idx:03d}|VES-01|SLOT-01|1000|{idx}", f"STA-{idx:03d}", "VES-01", "SLOT-01",
        "SEC-MARIANA", 1000, idx, rule_version, depth_z, drag_z, transit_z, 1.8, priority,
        mask_active, "ACTIVE" if mask_active else "PADDING_SLOT", SectorScaleStatus.NORMAL,
    )


class TestCruiseSlotSum(unittest.TestCase):
    def test_five_mode_exact_equivalence_single_micro_full_shuffled_sharded(self) -> None:
        rule = VoyageRuleVersion(version=1, rule_name="v1")
        feats = [
            _feat(i, 0.137 * (i - 5), -0.211 * (i % 4), 0.091 * i, 0.1 + 0.07 * (i % 9))
            for i in range(15)
        ]

        full_agg = CruiseSlotAccumulator(rule).accumulate(feats)

        single_acc = CruiseSlotAccumulator(rule)
        for item in feats:
            single_acc.accumulate([item])
        single_agg = single_acc.snapshot()

        micro_acc = CruiseSlotAccumulator(rule)
        for start in range(0, len(feats), 4):
            micro_acc.accumulate(feats[start : start + 4])
        micro_agg = micro_acc.snapshot()

        shuffled = list(feats)
        random.Random(99).shuffle(shuffled)
        shuffled_agg = CruiseSlotAccumulator(rule).accumulate(shuffled)

        sharded_agg = reduce_features_sharded(feats, active_rule=rule, num_shards=5)

        for other in (single_agg, micro_agg, shuffled_agg, sharded_agg):
            self.assertEqual(other.digest, full_agg.digest)
            self.assertEqual(other.sum_composite_q, full_agg.sum_composite_q)
            self.assertEqual(other.sum_composite_sq_q2, full_agg.sum_composite_sq_q2)
            self.assertEqual(other.mean_composite, full_agg.mean_composite)
            self.assertEqual(other.variance_composite, full_agg.variance_composite)

    def test_masked_padding_features_contribute_exact_zero(self) -> None:
        rule = VoyageRuleVersion(version=1, rule_name="v1")
        active = [_feat(1, 0.5, -0.3, 0.2, 0.8), _feat(2, -0.2, 0.4, -0.1, 0.6)]
        padded = active + [
            _feat(99, 999.0, 999.0, 999.0, 1.0, mask_active=False),
            _feat(100, -999.0, -999.0, -999.0, 0.0, mask_active=False),
        ]
        agg_clean = CruiseSlotAccumulator(rule).accumulate(active)
        agg_padded = CruiseSlotAccumulator(rule).accumulate(padded)
        self.assertEqual(agg_clean.digest, agg_padded.digest)
        self.assertEqual(agg_padded.active_count, 2)
        self.assertEqual(agg_padded.masked_ignored_count, 2)

    def test_late_station_retraction_is_exact_and_idempotent(self) -> None:
        rule = VoyageRuleVersion(version=1, rule_name="v1")
        f1 = _feat(1, 1.123456789, -0.4, 0.25, 0.9)
        f2 = _feat(2, -0.987654321, 0.8, -0.5, 0.3)
        f3 = _feat(3, 0.555555555, 0.1, 0.1, 0.7)

        baseline = CruiseSlotAccumulator(rule).accumulate([f1, f3])
        acc = CruiseSlotAccumulator(rule)
        acc.accumulate([f1, f2, f3])
        retracted_first = acc.retract([f2.commit_id])
        retracted_second = acc.retract([f2.commit_id, "UNKNOWN-ID"])

        self.assertEqual(retracted_first, (f2.commit_id,))
        self.assertEqual(retracted_second, ())
        self.assertEqual(acc.snapshot().digest, baseline.digest)
        self.assertEqual(acc.snapshot().variance_composite, baseline.variance_composite)

    def test_shard_merge_rejects_mismatched_rule_version(self) -> None:
        r1 = VoyageRuleVersion(version=1, rule_name="v1")
        r2 = VoyageRuleVersion(version=2, rule_name="v2")
        a1 = CruiseSlotAccumulator(r1).accumulate([_feat(1, 0.2, 0.1, 0.1, 0.8, rule_version=1)])
        a2 = CruiseSlotAccumulator(r2).accumulate([_feat(2, 0.3, 0.2, 0.2, 0.7, rule_version=2)])
        with self.assertRaises(ShardVersionMismatchError):
            merge_shard_aggregates([a1, a2])

    def test_checkpoint_json_roundtrip_preserves_arbitrary_precision(self) -> None:
        rule = VoyageRuleVersion(version=1, rule_name="v1")
        acc = CruiseSlotAccumulator(rule)
        acc.accumulate([_feat(1, 4.999999999, -4.123456789, 2.5, 0.95)])
        ckpt_json = acc.to_checkpoint_json()
        restored = CruiseSlotAccumulator(rule)
        restored.reset_for_rule(rule, checkpoint_json=ckpt_json)
        self.assertEqual(restored.snapshot().digest, acc.snapshot().digest)
        self.assertEqual(restored.snapshot().sum_composite_sq_q2, acc.snapshot().sum_composite_sq_q2)

    def test_rule_switch_without_checkpoint_clears_stale_accumulators(self) -> None:
        r1 = VoyageRuleVersion(version=1, rule_name="v1")
        r2 = VoyageRuleVersion(version=2, rule_name="v2")
        acc = CruiseSlotAccumulator(r1)
        acc.accumulate([_feat(1, 0.5, 0.5, 0.5, 0.5, rule_version=1)])
        acc.reset_for_rule(r2)
        self.assertEqual(acc.snapshot().active_count, 0)
        self.assertEqual(acc.snapshot().sum_composite_q, 0)
        with self.assertRaises(ShardVersionMismatchError):
            acc.accumulate([_feat(2, 0.5, 0.5, 0.5, 0.5, rule_version=1)])

    def test_quantize_dequantize_roundtrip_precision(self) -> None:
        val = 1234.567891234
        q = quantize_fixed(val)
        self.assertEqual(q, 1_234_567_891_234)
        self.assertAlmostEqual(dequantize_fixed(q), val, places=9)


if __name__ == "__main__":
    unittest.main()
