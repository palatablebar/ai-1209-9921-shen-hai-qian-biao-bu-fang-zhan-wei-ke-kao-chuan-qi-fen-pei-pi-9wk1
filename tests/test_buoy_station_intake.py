"""Unit tests for buoy_station_intake causal watermark, masking, and canonical ordering."""

from __future__ import annotations

import math
import unittest

from mooring_slot_accum.buoy_station_intake import (
    BuoyStationIntakeService,
    IntakePolicy,
    IntakeValidationError,
    StationSlotCandidate,
    ZoneStatus,
    parse_candidate_dict,
)


def _make_candidate(
    station_id: str = "STA-001", vessel_id: str = "VES-TANSO-01", slot_id: str = "SLOT-01",
    sector_id: str = "SEC-MARIANA", event_ts: int = 1500, seq_no: int = 1,
    bathymetry_m: float = 10_004_200.5, current_drag: float = 1.4, transit_hours: float = 18.0,
    swell_height_m: float = 2.1, priority_label: float = 0.75,
    zone_status: str = ZoneStatus.OPEN.value,
) -> StationSlotCandidate:
    return StationSlotCandidate(
        station_id, vessel_id, slot_id, sector_id, event_ts, seq_no,
        bathymetry_m, current_drag, transit_hours, swell_height_m, priority_label, zone_status,
    )


class TestBuoyStationIntake(unittest.TestCase):
    def test_causal_watermark_blocks_future_window_leakage(self) -> None:
        svc = BuoyStationIntakeService(IntakePolicy(watermark_ts=1000))
        batch = [
            _make_candidate(station_id="STA-01", event_ts=950),
            _make_candidate(station_id="STA-02", event_ts=1000),
            _make_candidate(station_id="STA-03", event_ts=1001),
        ]
        res = svc.ingest(batch)
        self.assertEqual(res.active_count, 2)
        self.assertEqual(res.future_blocked_count, 1)
        self.assertEqual(len(res.future_blocked_ids), 1)
        self.assertTrue(res.future_blocked_ids[0].startswith("STA-03|"))

    def test_canonical_ordering_is_permutation_invariant(self) -> None:
        svc = BuoyStationIntakeService(IntakePolicy(watermark_ts=2000))
        c1 = _make_candidate(station_id="STA-B", event_ts=1500, seq_no=2)
        c2 = _make_candidate(station_id="STA-A", event_ts=1600, seq_no=1)
        c3 = _make_candidate(station_id="STA-A", event_ts=1500, seq_no=3)
        res_a = svc.ingest([c1, c2, c3])
        res_b = svc.ingest([c3, c1, c2])
        self.assertEqual(
            [c.commit_id for c in res_a.candidates],
            [c.commit_id for c in res_b.candidates],
        )
        self.assertEqual(res_a.batch_digest, res_b.batch_digest)

    def test_no_go_zone_idle_and_padding_slots_are_masked(self) -> None:
        svc = BuoyStationIntakeService(IntakePolicy(watermark_ts=2000))
        batch = [
            _make_candidate(station_id="STA-01", zone_status="OPEN"),
            _make_candidate(station_id="STA-02", zone_status="NO_GO_ZONE"),
            _make_candidate(station_id="STA-03", zone_status="MAINTENANCE_IDLE"),
            _make_candidate(station_id="STA-04", zone_status="PADDING_SLOT"),
        ]
        res = svc.ingest(batch)
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.masked_count, 3)
        reasons = {c.station_id: c.mask_reason for c in res.candidates}
        self.assertEqual(reasons["STA-01"], "ACTIVE")
        self.assertEqual(reasons["STA-02"], "NO_GO_ZONE")
        self.assertEqual(reasons["STA-03"], "MAINTENANCE_IDLE")
        self.assertEqual(reasons["STA-04"], "PADDING_SLOT")

    def test_non_finite_or_out_of_range_sentinels_are_masked_cleanly(self) -> None:
        svc = BuoyStationIntakeService(IntakePolicy(watermark_ts=2000))
        batch = [
            _make_candidate(station_id="STA-NAN", bathymetry_m=math.nan),
            _make_candidate(station_id="STA-NEG", transit_hours=-5.0),
            _make_candidate(station_id="STA-OK", bathymetry_m=4800.0),
        ]
        res = svc.ingest(batch)
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.masked_count, 2)
        for cand in res.candidates:
            self.assertTrue(math.isfinite(cand.bathymetry_m))

    def test_duplicate_commit_ids_are_deduplicated(self) -> None:
        svc = BuoyStationIntakeService(IntakePolicy(watermark_ts=2000))
        dup = _make_candidate(station_id="STA-DUP", event_ts=1500, seq_no=7)
        res = svc.ingest([dup, dup])
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.duplicate_dropped_count, 1)

    def test_watermark_cannot_regress_backwards(self) -> None:
        svc = BuoyStationIntakeService(IntakePolicy(watermark_ts=5000))
        svc.advance_watermark(5500)
        self.assertEqual(svc.policy.watermark_ts, 5500)
        with self.assertRaises(IntakeValidationError):
            svc.advance_watermark(5499)

    def test_parse_candidate_dict_validates_required_fields(self) -> None:
        parsed = parse_candidate_dict(
            {
                "station_id": "STA-99",
                "vessel_id": "VES-01",
                "slot_id": "SLOT-09",
                "sector_id": "SEC-KUROSHIO",
                "event_ts": 100,
                "bathymetry_m": 5000.0,
                "current_drag": 1.2,
                "transit_hours": 12.0,
                "swell_height_m": 1.8,
            }
        )
        self.assertEqual(parsed.station_id, "STA-99")
        with self.assertRaises(IntakeValidationError):
            parse_candidate_dict({"station_id": "", "vessel_id": "VES-01"})


if __name__ == "__main__":
    unittest.main()
