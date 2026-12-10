"""End-to-end Phase-2 campaign diagnostic: new-sector onboarding invariants,
packed split/concurrent/resume parity, cross-sector mix basis, and bench guard.

Used by the ``mooring_slot_accum run`` CLI probe and by the Phase-2 test suite.
Everything here is deterministic and uses only the standard library.
"""

from __future__ import annotations

from typing import Any, Sequence

from mooring_slot_accum.batch_coordinator import SplitBatchCoordinator
from mooring_slot_accum.cross_sector_mix import CrossSectorMixPlanner, CrossSectorMixPolicy
from mooring_slot_accum.mooring_replay_bench import MooringReplayBenchService
from mooring_slot_accum.buoy_station_intake import StationSlotCandidate, ZoneStatus
from mooring_slot_accum.voyage_ver_db import VoyageRuleVersion

CAMPAIGN_WM = 1_760_000_000
OLD_SECTOR = "SEC-WEST-PAC"
NEW_SECTOR = "SEC-NEW-ATL"
SHARED_VESSEL = "VES-SHARED-01"
TIGHT_VESSEL = "VES-TIGHT-02"
DEPTH_SHIFT_M = 2_500_000.0

#: Loose regression budgets for the campaign probe (the unit bench test keeps
#: the stricter structural memory-linearity check).
CAMPAIGN_P95_BUDGET_MS = 250.0
CAMPAIGN_PEAK_BUDGET_KIB = 8192.0


def build_old_sector_candidates(*, depth_shift: float = 0.0) -> tuple[StationSlotCandidate, ...]:
    """Deterministic old-sea-area calibration set with mixed long/short transits."""
    items: list[StationSlotCandidate] = []
    transits = (6.0, 12.5, 18.0, 27.5, 34.0, 41.5, 48.0, 55.5, 63.0, 72.0)
    for idx in range(10):
        items.append(
            StationSlotCandidate(
                station_id=f"STA-OLD-{idx + 1:02d}",
                vessel_id=f"VES-OLD-{idx % 4 + 1:02d}",
                slot_id=f"SLOT-OLD-{idx % 5 + 1:02d}",
                sector_id=OLD_SECTOR,
                event_ts=CAMPAIGN_WM - 3600 * (idx + 2),
                seq_no=idx,
                bathymetry_m=10_000_000.0 + (idx % 7) * 17.25 + (idx % 3) * 0.37 + depth_shift,
                current_drag=0.8 + (idx % 5) * 0.32 + 0.01 * idx,
                transit_hours=transits[idx],
                swell_height_m=1.2 + (idx % 4) * 0.55,
                priority_label=round(0.25 + 0.07 * (idx % 10), 4),
                zone_status=ZoneStatus.OPEN.value,
            )
        )
    return tuple(items)


def build_extra_no_go_slots() -> tuple[StationSlotCandidate, ...]:
    """Extra prohibited-aviation/no-fly slots with extreme feature values."""
    return tuple(
        StationSlotCandidate(
            station_id=f"STA-NOGO-{i + 1:02d}",
            vessel_id="VES-NOGO-00",
            slot_id=f"SLOT-NOGO-{i + 1:02d}",
            sector_id=OLD_SECTOR,
            event_ts=CAMPAIGN_WM - 600 * (i + 1),
            seq_no=800 + i,
            bathymetry_m=99_999_999.0 + i,
            current_drag=99.0,
            transit_hours=400.0,
            swell_height_m=9.9,
            priority_label=1.0,
            zone_status=ZoneStatus.NO_GO_ZONE.value,
        )
        for i in range(4)
    )


def build_new_sector_candidates() -> tuple[StationSlotCandidate, ...]:
    """New sea area onboarding set, including same-vessel cross-sector links."""
    items: list[StationSlotCandidate] = [
        # Shared vessel: old-sector early window, new-sector late window with a
        # wide gap -> chaining saves deadhead and meets the window.
        StationSlotCandidate(
            station_id="STA-NEW-ATL-01", vessel_id=SHARED_VESSEL,
            slot_id="SLOT-ATL-01", sector_id=NEW_SECTOR,
            event_ts=CAMPAIGN_WM + 30 * 3600, seq_no=101,
            bathymetry_m=8_400_000.0 + 120.5, current_drag=1.15,
            transit_hours=22.0, swell_height_m=2.0, priority_label=0.82,
        ),
        StationSlotCandidate(
            station_id="STA-NEW-ATL-02", vessel_id=f"VES-NEW-{1:02d}",
            slot_id="SLOT-ATL-02", sector_id=NEW_SECTOR,
            event_ts=CAMPAIGN_WM - 5 * 3600, seq_no=102,
            bathymetry_m=8_400_140.0, current_drag=1.4,
            transit_hours=16.0, swell_height_m=2.6, priority_label=0.66,
        ),
        StationSlotCandidate(
            station_id="STA-NEW-ATL-03", vessel_id=f"VES-NEW-{2:02d}",
            slot_id="SLOT-ATL-03", sector_id=NEW_SECTOR,
            event_ts=CAMPAIGN_WM - 9 * 3600, seq_no=103,
            bathymetry_m=8_400_260.0, current_drag=1.05,
            transit_hours=29.0, swell_height_m=3.1, priority_label=0.71,
        ),
        # Tight-window vessel: its old-sector slot and new-sector slot are only
        # 6h apart while the cross-sector reposition needs ~12h + service/slack.
        StationSlotCandidate(
            station_id="STA-NEW-ATL-04", vessel_id=TIGHT_VESSEL,
            slot_id="SLOT-ATL-04", sector_id=NEW_SECTOR,
            event_ts=CAMPAIGN_WM + 6 * 3600, seq_no=104,
            bathymetry_m=8_400_380.0, current_drag=1.6,
            transit_hours=14.0, swell_height_m=1.8, priority_label=0.9,
        ),
        StationSlotCandidate(
            station_id="STA-NEW-ATL-05", vessel_id=f"VES-NEW-{3:02d}",
            slot_id="SLOT-ATL-05", sector_id=NEW_SECTOR,
            event_ts=CAMPAIGN_WM - 13 * 3600, seq_no=105,
            bathymetry_m=8_400_520.0, current_drag=1.25,
            transit_hours=21.0, swell_height_m=2.2, priority_label=0.58,
        ),
        StationSlotCandidate(
            station_id="STA-NEW-ATL-06", vessel_id=f"VES-NEW-{4:02d}",
            slot_id="SLOT-ATL-06", sector_id=NEW_SECTOR,
            event_ts=CAMPAIGN_WM - 17 * 3600, seq_no=106,
            bathymetry_m=8_400_610.0, current_drag=1.35,
            transit_hours=25.0, swell_height_m=2.9, priority_label=0.74,
        ),
    ]
    return tuple(items)


def build_tight_old_link() -> StationSlotCandidate:
    """Old-sector counterpart of the tight cross-sector vessel."""
    return StationSlotCandidate(
        station_id="STA-OLD-TIGHT", vessel_id=TIGHT_VESSEL,
        slot_id="SLOT-OLD-TIGHT", sector_id=OLD_SECTOR,
        event_ts=CAMPAIGN_WM, seq_no=777,
        bathymetry_m=10_000_300.0, current_drag=1.5,
        transit_hours=15.0, swell_height_m=2.0, priority_label=0.88,
    )


def build_wide_old_link() -> StationSlotCandidate:
    """Old-sector counterpart of the feasible shared cross-sector vessel."""
    return StationSlotCandidate(
        station_id="STA-OLD-WIDE", vessel_id=SHARED_VESSEL,
        slot_id="SLOT-OLD-WIDE", sector_id=OLD_SECTOR,
        event_ts=CAMPAIGN_WM - 20 * 3600, seq_no=778,
        bathymetry_m=10_000_420.0, current_drag=1.2,
        transit_hours=18.0, swell_height_m=1.9, priority_label=0.8,
    )


def _weight_map(result: Any, sector: str) -> dict[str, float]:
    return {
        row["station_id"]: float(row["normalized_weight"])
        for row in result.allocations
        if row["sector_id"] == sector and row["status"] == "ELIGIBLE"
    }


def run_split_replay_diagnostic(
    *, num_shards: int = 6, concurrency: int = 4, pack_alignment_width: int = 4
) -> dict[str, Any]:
    """Focused whole-vs-concurrent-split plus interrupt/resume reconciliation probe."""
    rule = VoyageRuleVersion(version=1, rule_name="split-replay-v1")
    cands = (
        build_old_sector_candidates()
        + build_new_sector_candidates()
        + (build_wide_old_link(), build_tight_old_link())
        + build_extra_no_go_slots()
    )
    report = SplitBatchCoordinator(
        rule, watermark_ts=CAMPAIGN_WM, evaluate_mix=False
    ).verify_equivalence(
        cands,
        num_shards=num_shards,
        concurrency=concurrency,
        pack_alignment_width=pack_alignment_width,
        resume_check=True,
    )
    payload = report.as_dict()
    payload["command"] = "split-replay"
    return payload


def run_phase2_campaign(*, include_bench: bool = True, seed: int = 20261210) -> dict[str, Any]:
    """Execute the full narrative acceptance campaign and return a JSON-safe report."""
    rule = VoyageRuleVersion(version=1, rule_name="multi-sector-phase2-v1")
    old_only = build_old_sector_candidates()
    new_only = build_new_sector_candidates()
    nogo = build_extra_no_go_slots()
    wide_link = build_wide_old_link()
    tight_link = build_tight_old_link()

    checks: dict[str, Any] = {}
    notes: list[str] = []

    coordinator = SplitBatchCoordinator(rule, watermark_ts=CAMPAIGN_WM)

    def projected_order(full_order: Sequence[str], subset: Sequence[str]) -> list[str]:
        subset_set = set(subset)
        return [station for station in full_order if station in subset_set]

    # Fixed-weight effective ranking: the invariance contract is about the
    # old-sector ranking under data perturbations, independent of learning.
    baseline_rank = coordinator.rank_only(old_only)
    baseline_old_order = baseline_rank.sector_rankings.get(OLD_SECTOR, ())
    baseline_weight = _weight_map(baseline_rank, OLD_SECTOR)

    # New-sector onboarding adds only NEW_SECTOR records: per-sector calibration
    # isolation must leave the old sector's fitted moments and ranking untouched.
    mixed_rank = coordinator.rank_only(old_only + new_only)
    new_old_order = mixed_rank.sector_rankings.get(OLD_SECTOR, ())
    checks["old_ranking_stable_after_new_sector"] = {
        "pass": list(baseline_old_order) == list(new_old_order),
        "baseline_order": list(baseline_old_order),
        "after_new_sector_order": list(new_old_order),
        "new_sector_order": list(mixed_rank.sector_rankings.get(NEW_SECTOR, ())),
    }

    nogo_rank = coordinator.rank_only(old_only + nogo)
    nogo_old_order = nogo_rank.sector_rankings.get(OLD_SECTOR, ())
    checks["old_ranking_stable_after_extra_no_go"] = {
        "pass": list(baseline_old_order) == list(nogo_old_order),
        "extra_masked_records": len(nogo),
    }

    raised_old = build_old_sector_candidates(depth_shift=DEPTH_SHIFT_M)
    raised_rank = coordinator.rank_only(raised_old)
    raised_old_order = raised_rank.sector_rankings.get(OLD_SECTOR, ())
    raised_weight = _weight_map(raised_rank, OLD_SECTOR)
    common = set(baseline_weight) & set(raised_weight)
    max_weight_delta = max(
        abs(baseline_weight[s] - raised_weight[s]) for s in common
    ) if common else 0.0
    checks["old_ranking_stable_after_global_depth_raise"] = {
        "pass": list(baseline_old_order) == list(raised_old_order),
        "depth_shift_m": DEPTH_SHIFT_M,
        "max_normalized_weight_delta": max_weight_delta,
    }

    # Stateful whole-batch reference still exercises the learning step path.
    baseline = coordinator.run_whole("campaign-old-baseline", old_only)

    # Mixed long/short segments + packed alignment + concurrent split + resume.
    mixed_segments = old_only + new_only + (wide_link, tight_link) + nogo
    parity = SplitBatchCoordinator(
        rule, watermark_ts=CAMPAIGN_WM,
        mix_policy=CrossSectorMixPolicy(), evaluate_mix=False,
    ).verify_equivalence(
        mixed_segments,
        num_shards=5,
        concurrency=4,
        pack_alignment_width=4,
        resume_check=True,
    )
    checks["packed_concurrent_split_matches_whole_and_resume"] = parity.as_dict()
    checks["packed_concurrent_split_matches_whole_and_resume"]["pass"] = parity.passed

    # Cross-sector mix decision with basis.
    mix_candidates = old_only + new_only + (wide_link, tight_link)
    decision = CrossSectorMixPlanner(CrossSectorMixPolicy()).evaluate(
        mix_candidates, now_ts=CAMPAIGN_WM, max_swell_m=rule.max_swell_m
    )
    plan_by_vessel = {p.vessel_id: p for p in decision.vessel_plans}
    wide_plan = plan_by_vessel.get(SHARED_VESSEL)
    tight_plan = plan_by_vessel.get(TIGHT_VESSEL)
    mix_check = {
        "decision": decision.decision,
        "should_mix": decision.should_mix,
        "mixable_vessel_ids": list(decision.mixable_vessel_ids),
        "blocked_vessel_ids": list(decision.blocked_vessel_ids),
        "total_saved_deadhead_hours": decision.total_saved_deadhead_hours,
        "wide_link_recommends_mix": bool(wide_plan and wide_plan.should_mix),
        "tight_link_blocks_for_window": bool(
            tight_plan and not tight_plan.should_mix
            and any("WINDOW_MISS_RISK" in c.reason_codes for c in tight_plan.connections)
        ),
        "reasons": list(decision.reasons),
    }
    checks["cross_sector_mix_decision_with_basis"] = mix_check
    mix_pass = (
        mix_check["wide_link_recommends_mix"]
        and mix_check["tight_link_blocks_for_window"]
        and SHARED_VESSEL in decision.mixable_vessel_ids
        and TIGHT_VESSEL in decision.blocked_vessel_ids
        and bool(decision.reasons)
    )
    checks["cross_sector_mix_decision_with_basis"]["pass"] = mix_pass

    bench_info: dict[str, Any] | None = None
    if include_bench:
        report = MooringReplayBenchService().run_stream_benchmark(
            total_items=400, num_batches=8, seed=seed
        )
        bench_dict = report.as_dict()
        bench_pass = (
            report.p95_batch_latency_ms <= CAMPAIGN_P95_BUDGET_MS
            and report.peak_memory_kib <= CAMPAIGN_PEAK_BUDGET_KIB
            and report.throughput_items_per_sec > 0
        )
        bench_info = {"pass": bench_pass, "budget_p95_ms": CAMPAIGN_P95_BUDGET_MS,
                      "budget_peak_kib": CAMPAIGN_PEAK_BUDGET_KIB, **bench_dict}
        checks["latency_memory_bench_guard"] = bench_info

    invariant_pass = (
        checks["old_ranking_stable_after_new_sector"]["pass"]
        and checks["old_ranking_stable_after_extra_no_go"]["pass"]
        and checks["old_ranking_stable_after_global_depth_raise"]["pass"]
        and parity.passed
        and mix_pass
        and (bench_info is None or bench_info["pass"])
    )
    return {
        "command": "run",
        "ok": invariant_pass,
        "seed": seed,
        "watermark_ts": CAMPAIGN_WM,
        "old_sector": OLD_SECTOR,
        "new_sector": NEW_SECTOR,
        "checks": checks,
        "notes": notes,
    }
