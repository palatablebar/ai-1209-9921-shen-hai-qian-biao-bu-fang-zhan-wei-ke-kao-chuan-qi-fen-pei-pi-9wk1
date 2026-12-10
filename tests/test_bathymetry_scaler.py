"""Unit tests for bathymetry_scaler shifted-anchor moments and zero-variance guards."""

from __future__ import annotations

import math
import unittest

from mooring_slot_accum.bathymetry_scaler import (
    BathymetryScalerService,
    SectorScaleStatus,
)
from mooring_slot_accum.buoy_station_intake import NormalizedCandidate, ZoneStatus
from mooring_slot_accum.voyage_ver_db import VoyageRuleVersion


def _norm_cand(
    station_id: str, sector_id: str, bathymetry_m: float, current_drag: float = 1.0,
    transit_hours: float = 20.0, mask_active: bool = True, mask_reason: str = "ACTIVE",
) -> NormalizedCandidate:
    return NormalizedCandidate(
        f"{station_id}|VES-01|SLOT-01|1000|1", station_id, "VES-01", "SLOT-01", sector_id,
        1000, 1, bathymetry_m, current_drag, transit_hours, 1.5, 0.7,
        ZoneStatus.OPEN if mask_active else ZoneStatus.PADDING_SLOT, mask_active, mask_reason,
    )


class TestBathymetryScaler(unittest.TestCase):
    def test_high_baseline_offset_avoids_catastrophic_cancellation(self) -> None:
        rule = VoyageRuleVersion(version=1, rule_name="v1", depth_clip_sigma=5.0)
        scaler = BathymetryScalerService(active_rule=rule)
        base = 10_000_000.0
        cands = [
            _norm_cand("STA-01", "SEC-A", base + 0.001, current_drag=1.0),
            _norm_cand("STA-02", "SEC-A", base + 0.002, current_drag=2.0),
            _norm_cand("STA-03", "SEC-A", base + 0.003, current_drag=3.0),
        ]
        result = scaler.fit_and_transform(cands)
        prof = result.sector_profiles["SEC-A"]
        expected_std = math.sqrt(2.0 / 3.0) * 0.001
        self.assertAlmostEqual(prof.depth_std, expected_std, places=12)
        self.assertAlmostEqual(result.features[0].depth_z, -1.22474487139, places=6)
        self.assertAlmostEqual(result.features[1].depth_z, 0.0, places=9)
        self.assertAlmostEqual(result.features[2].depth_z, 1.22474487139, places=6)

    def test_zero_variance_sector_emits_bounded_zero_without_nan(self) -> None:
        rule = VoyageRuleVersion(version=1, rule_name="v1")
        scaler = BathymetryScalerService(active_rule=rule)
        cands = [
            _norm_cand("STA-01", "SEC-CALM", 5000.0, current_drag=1.2, transit_hours=10.0),
            _norm_cand("STA-02", "SEC-CALM", 5000.0, current_drag=1.2, transit_hours=10.0),
        ]
        result = scaler.fit_and_transform(cands)
        self.assertIn("SEC-CALM", result.zero_variance_sectors)
        self.assertEqual(result.sector_profiles["SEC-CALM"].status, SectorScaleStatus.ZERO_VARIANCE)
        for feat in result.features:
            self.assertEqual(feat.depth_z, 0.0)
            self.assertEqual(feat.drag_z, 0.0)
            self.assertTrue(math.isfinite(feat.depth_z))

    def test_empty_sector_and_all_masked_sector_are_protected(self) -> None:
        rule = VoyageRuleVersion(version=1, rule_name="v1")
        scaler = BathymetryScalerService(active_rule=rule)
        cands = [
            _norm_cand("STA-01", "SEC-MASKED", 5000.0, mask_active=False, mask_reason="NO_GO_ZONE"),
        ]
        result = scaler.fit_and_transform(cands, declared_sectors=("SEC-EMPTY",))
        self.assertIn("SEC-EMPTY", result.empty_sectors)
        self.assertIn("SEC-MASKED", result.empty_sectors)
        self.assertEqual(result.active_count, 0)
        self.assertEqual(result.masked_count, 1)
        self.assertEqual(result.features[0].depth_z, 0.0)

    def test_masked_extreme_values_have_zero_effect_on_sector_stats(self) -> None:
        rule = VoyageRuleVersion(version=1, rule_name="v1")
        scaler = BathymetryScalerService(active_rule=rule)
        active = [
            _norm_cand("STA-01", "SEC-A", 4000.0, current_drag=1.0),
            _norm_cand("STA-02", "SEC-A", 4010.0, current_drag=2.0),
        ]
        with_masked = active + [
            _norm_cand(
                "STA-PAD",
                "SEC-A",
                99_999_999.0,
                current_drag=999.0,
                mask_active=False,
                mask_reason="PADDING_SLOT",
            )
        ]
        prof_clean = scaler.fit_sector_profiles(active)["SEC-A"]
        prof_padded = scaler.fit_sector_profiles(with_masked)["SEC-A"]
        self.assertEqual(prof_clean, prof_padded)

    def test_profile_fitting_is_order_invariant(self) -> None:
        rule = VoyageRuleVersion(version=1, rule_name="v1")
        scaler = BathymetryScalerService(active_rule=rule)
        cands = [
            _norm_cand("STA-01", "SEC-A", 10_000_001.25, current_drag=0.9),
            _norm_cand("STA-02", "SEC-A", 10_000_005.75, current_drag=1.7),
            _norm_cand("STA-03", "SEC-A", 10_000_003.10, current_drag=1.3),
        ]
        p_forward = scaler.fit_sector_profiles(cands)["SEC-A"]
        p_reverse = scaler.fit_sector_profiles(list(reversed(cands)))["SEC-A"]
        self.assertEqual(p_forward, p_reverse)

    def test_rule_propagation_updates_depth_clip_sigma(self) -> None:
        rule_v1 = VoyageRuleVersion(version=1, rule_name="v1", depth_clip_sigma=5.0)
        rule_v2 = VoyageRuleVersion(version=2, rule_name="v2", depth_clip_sigma=0.5)
        scaler = BathymetryScalerService(active_rule=rule_v1)
        cands = [
            _norm_cand("STA-01", "SEC-A", 1000.0, current_drag=1.0),
            _norm_cand("STA-02", "SEC-A", 1000.0, current_drag=1.0),
            _norm_cand("STA-03", "SEC-A", 2000.0, current_drag=5.0),
        ]
        scaler.fit_sector_profiles(cands)
        res_v1 = scaler.transform_candidates(cands)
        scaler.apply_rule(rule_v2)
        res_v2 = scaler.transform_candidates(cands)
        self.assertGreater(abs(res_v1.features[2].depth_z), 0.5)
        self.assertEqual(res_v2.features[2].depth_z, 0.5)
        self.assertEqual(res_v2.rule_version, 2)

    def test_unseen_sector_in_transform_falls_back_safely(self) -> None:
        rule = VoyageRuleVersion(version=1, rule_name="v1")
        scaler = BathymetryScalerService(active_rule=rule)
        res = scaler.transform_candidates([_norm_cand("STA-NEW", "SEC-UNKNOWN", 4500.0)])
        self.assertEqual(res.features[0].depth_z, 0.0)
        self.assertEqual(res.features[0].sector_status, SectorScaleStatus.EMPTY_SECTOR)


if __name__ == "__main__":
    unittest.main()
