"""Phase-2 acceptance tests.

Covers the six narrative requirements:
1. New-sector onboarding must not disturb old-sector ranking; cumulative old
   bathymetry calibration keeps being used; extra no-fly slots and a global
   depth raise leave the effective old-sector ranking unchanged.
2. Mixed long/short transit segments with dynamic pack alignment are invariant
   between split and whole execution.
3. Concurrent split shards rank exactly like the whole batch.
4. Interrupted runs resume from the shard ledger and reconcile accounts.
5. Latency/peak-memory stay within the original streaming benchmark budget.
6. The scheduling interface decides cross-sector same-vessel mixing and
   returns quantitative basis (window gap vs reposition, saved deadhead).
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import pathlib
import tempfile
import unittest

from mooring_slot_accum import (
    BatchInterruptedError,
    CrossSectorMixPlanner,
    CrossSectorMixPolicy,
    InMemoryShardLedger,
    MooringAllocationPipeline,
    SplitBatchCoordinator,
    StoreShardLedger,
    evaluate_cross_sector_mix,
    pack_microbatches,
    pack_to_alignment,
)
from mooring_slot_accum.batch_coordinator import rank_candidates_fixed
from mooring_slot_accum.buoy_station_intake import (
    BuoyStationIntakeService,
    IntakePolicy,
    StationSlotCandidate,
    ZoneStatus,
)
from mooring_slot_accum.campaign import (
    CAMPAIGN_WM,
    NEW_SECTOR,
    OLD_SECTOR,
    TIGHT_VESSEL,
    build_extra_no_go_slots,
    build_new_sector_candidates,
    build_old_sector_candidates,
    build_tight_old_link,
    build_wide_old_link,
    run_phase2_campaign,
)
from mooring_slot_accum.http_api import MooringHTTPApp
from mooring_slot_accum.cli import main as cli_main
from mooring_slot_accum.mooring_replay_bench import MooringReplayBenchService
from mooring_slot_accum.voyage_ver_db import VoyageRuleVersion, VoyageVersionStore

RULE = VoyageRuleVersion(version=1, rule_name="phase2-test-v1")
WM = 1_760_000_000


def cand(
    station_id: str,
    *,
    sector: str = "SEC-OLD",
    vessel: str = "VES-01",
    slot: str = "SLOT-01",
    event_ts: int = WM - 1000,
    seq: int = 1,
    depth: float = 10_000_000.0 + 10.0,
    drag: float = 1.2,
    transit: float = 20.0,
    swell: float = 2.0,
    priority: float = 0.7,
    status: str = ZoneStatus.OPEN.value,
) -> StationSlotCandidate:
    return StationSlotCandidate(
        station_id, vessel, slot, sector, event_ts, seq, depth, drag,
        transit, swell, priority, status,
    )


def old_sector_set(n: int = 8, *, depth_shift: float = 0.0) -> tuple[StationSlotCandidate, ...]:
    transits = (7.0, 14.0, 22.0, 31.0, 44.0, 52.0, 61.0, 73.0)
    return tuple(
        cand(
            f"STA-OLD-{i + 1:02d}",
            seq=i,
            depth=10_000_000.0 + (i % 5) * 19.5 + (i % 2) * 0.25 + depth_shift,
            drag=0.9 + (i % 4) * 0.3,
            transit=transits[i % len(transits)],
            priority=round(0.3 + 0.08 * (i % 8), 4),
        )
        for i in range(n)
    )


def new_sector_set() -> tuple[StationSlotCandidate, ...]:
    return (
        cand("STA-NEW-01", sector="SEC-NEW", vessel="VES-NEW-01", slot="SLOT-N1",
             event_ts=WM - 4000, seq=101, depth=8_200_000.0 + 100.0, drag=1.1, transit=18.0),
        cand("STA-NEW-02", sector="SEC-NEW", vessel="VES-NEW-02", slot="SLOT-N2",
             event_ts=WM - 3000, seq=102, depth=8_200_180.0, drag=1.5, transit=26.0),
        cand("STA-NEW-03", sector="SEC-NEW", vessel="VES-NEW-03", slot="SLOT-N3",
             event_ts=WM - 2000, seq=103, depth=8_200_320.0, drag=1.25, transit=12.0),
    )


class TestPackAlignment(unittest.TestCase):
    def test_pack_to_alignment_appends_deterministic_zero_contribution_padding(self) -> None:
        items = old_sector_set(5)
        packed = pack_to_alignment(items, 4)
        self.assertEqual(len(packed), 8)
        pads = packed[len(items):]
        self.assertEqual(len(pads), 3)
        self.assertTrue(all(p.zone_status == ZoneStatus.PADDING_SLOT.value for p in pads))
        self.assertEqual(len({p.commit_id() for p in pads}), 3)
        # width <= 1 is a no-op
        self.assertEqual(pack_to_alignment(items, 1), items)
        self.assertEqual(pack_to_alignment(items, 0), items)

    def test_intake_policy_width_auto_pads_and_masks(self) -> None:
        svc = BuoyStationIntakeService(IntakePolicy(watermark_ts=WM, pack_alignment_width=4))
        result = svc.ingest(old_sector_set(5))
        self.assertEqual(len(result.candidates), 8)
        self.assertEqual(result.active_count, 5)
        self.assertEqual(result.masked_count, 3)
        self.assertTrue(all(not c.mask_active for c in result.candidates if c.station_id.startswith("PAD-ALIGN")))

    def test_pack_microbatches_slices_and_aligns(self) -> None:
        packs = pack_microbatches(old_sector_set(10), micro_batch_size=4, alignment_width=4)
        self.assertEqual([len(p) for p in packs], [4, 4, 4])  # 10 -> 4+4+2 padded to 4


class TestSectorCalibrationContinuity(unittest.TestCase):
    def test_new_sector_onboarding_preserves_old_profile_object(self) -> None:
        scaler = SplitBatchCoordinator(RULE)._profile_scaler  # reuse a configured scaler
        old = old_sector_set(8)
        intake = BuoyStationIntakeService(IntakePolicy(watermark_ts=WM))
        old_norm = intake.ingest(old).candidates
        profiles = scaler.fit_sector_profiles(old_norm)
        old_profile = profiles["SEC-OLD"]

        new_norm = intake.ingest(new_sector_set()).candidates
        merged = scaler.update_sector_profiles(new_norm, declared_sectors=("SEC-OLD",))
        # Old sector calibration object is preserved byte-for-byte.
        self.assertIs(scaler.get_sector_profile("SEC-OLD"), old_profile)
        self.assertEqual(merged["SEC-OLD"], old_profile)
        self.assertIn("SEC-NEW", merged)
        self.assertEqual(merged["SEC-NEW"].active_count, 3)

    def test_extra_no_go_slots_do_not_change_old_calibration(self) -> None:
        scaler = SplitBatchCoordinator(RULE)._profile_scaler
        intake = BuoyStationIntakeService(IntakePolicy(watermark_ts=WM))
        old_norm = intake.ingest(old_sector_set(6)).candidates
        clean = scaler.fit_sector_profiles(old_norm)["SEC-OLD"]
        # A later onboarding batch containing only extra prohibited slots
        # (all masked, extreme values) must leave the old profile untouched.
        nogo_norm = intake.ingest(build_extra_no_go_slots()).candidates
        padded = scaler.update_sector_profiles(nogo_norm)["SEC-OLD"]
        self.assertEqual(padded, clean)
        self.assertIs(scaler.get_sector_profile("SEC-OLD"), clean)

        # And a fresh full snapshot that mixes active + masked records fits to
        # the identical profile as the active-only snapshot.
        mixed_norm = intake.ingest(old_sector_set(6) + build_extra_no_go_slots()).candidates
        refit = scaler.fit_sector_profiles(mixed_norm)["SEC-OLD"]
        self.assertEqual(refit, clean)

    def test_pipeline_sequence_keeps_old_depth_std_after_new_sector_batch(self) -> None:
        pipeline = MooringAllocationPipeline(db_path=":memory:", initial_watermark_ts=WM)
        try:
            pipeline.submit_batch("seq-old-1", [dataclasses.asdict(c) for c in old_sector_set(8)],
                                 watermark_ts=WM)
            std_after_old = pipeline.get_state()["sector_calibrations"]["SEC-OLD"]["depth_std"]
            pipeline.submit_batch("seq-new-1", [dataclasses.asdict(c) for c in new_sector_set()],
                                 watermark_ts=WM)
            state = pipeline.get_state()
            self.assertIn("SEC-OLD", state["sector_calibrations"])
            self.assertIn("SEC-NEW", state["sector_calibrations"])
            self.assertAlmostEqual(
                state["sector_calibrations"]["SEC-OLD"]["depth_std"], std_after_old, places=12
            )
        finally:
            pipeline.close()


class TestRankingInvariance(unittest.TestCase):
    def _old_order(self, candidates):
        snap = rank_candidates_fixed(candidates, RULE, watermark_ts=WM)
        return snap.sector_rankings["SEC-OLD"], snap

    def test_new_sector_extra_nogo_and_depth_raise_preserve_old_order(self) -> None:
        old = old_sector_set(10)
        base_order, base_snap = self._old_order(old)
        self.assertEqual(len(base_order), 10)

        # 1) integrate a brand-new sea area
        new_order, _ = self._old_order(old + new_sector_set())
        self.assertEqual(list(new_order), list(base_order))

        # 2) add extra prohibited no-fly slots (extreme values, masked)
        nogo_order, _ = self._old_order(old + build_extra_no_go_slots())
        self.assertEqual(list(nogo_order), list(base_order))

        # 3) globally raise every old-sector depth by a large constant
        raised = old_sector_set(10, depth_shift=3_000_000.0)
        raised_order, raised_snap = self._old_order(raised)
        self.assertEqual(list(raised_order), list(base_order))
        base_w = {a["station_id"]: a["normalized_weight"] for a in base_snap.allocations
                  if a["status"] == "ELIGIBLE"}
        raised_w = {a["station_id"]: a["normalized_weight"] for a in raised_snap.allocations
                    if a["status"] == "ELIGIBLE"}
        max_delta = max(abs(base_w[s] - raised_w[s]) for s in base_w)
        self.assertLess(max_delta, 1e-9)

    def test_http_rank_endpoint_reports_stable_old_sector_order(self) -> None:
        pipeline = MooringAllocationPipeline(db_path=":memory:", initial_watermark_ts=WM)
        try:
            app = MooringHTTPApp(pipeline)
            payload = {"watermark_ts": WM, "candidates": [dataclasses.asdict(c) for c in old_sector_set(8)]}
            code, base = app.dispatch("POST", "/api/v1/mooring/rank", json.dumps(payload).encode())
            self.assertEqual(code, 200)
            base_order = base["sector_rankings"]["SEC-OLD"]

            payload["candidates"] = [
                dataclasses.asdict(c) for c in old_sector_set(8) + new_sector_set() + build_extra_no_go_slots()
            ]
            code, perturbed = app.dispatch("POST", "/api/v1/mooring/rank", json.dumps(payload).encode())
            self.assertEqual(code, 200)
            self.assertEqual(perturbed["sector_rankings"]["SEC-OLD"], base_order)
            self.assertIn("cross_sector_mix", perturbed)
        finally:
            pipeline.close()


class TestSplitConcurrentParity(unittest.TestCase):
    def test_concurrent_packed_split_matches_whole_exactly(self) -> None:
        cands = (
            build_old_sector_candidates()
            + build_new_sector_candidates()
            + (build_wide_old_link(), build_tight_old_link())
            + build_extra_no_go_slots()
        )
        coordinator = SplitBatchCoordinator(RULE, watermark_ts=CAMPAIGN_WM, evaluate_mix=False)
        whole = coordinator.run_whole("unit-whole", cands, pack_alignment_width=4)
        split = coordinator.run_split(
            "unit-split-concurrent", cands, num_shards=6, concurrency=8, pack_alignment_width=4
        )
        self.assertEqual(split.ranked_station_ids, whole.ranked_station_ids)
        self.assertEqual(split.aggregate.digest, whole.aggregate.digest)
        self.assertEqual(split.step.weights, whole.step.weights)
        # Compare effective (eligible) per-slot weights; alignment filler cards
        # are masked zero rows whose identities legitimately differ by topology.
        w_map_w = {
            w.commit_id: w.normalized_weight
            for w in whole.fence_report.weights if w.status.value == "ELIGIBLE"
        }
        w_map_s = {
            w.commit_id: w.normalized_weight
            for w in split.fence_report.weights if w.status.value == "ELIGIBLE"
        }
        self.assertEqual(set(w_map_w), set(w_map_s))
        self.assertEqual(max(abs(w_map_w[k] - w_map_s[k]) for k in w_map_w), 0.0)
        # Every alignment filler is a masked zero-weight row.
        pad_rows = [w for w in split.fence_report.weights if w.commit_id.startswith("PAD-ALIGN")]
        self.assertTrue(pad_rows)
        self.assertTrue(all(w.normalized_weight == 0.0 for w in pad_rows))
        self.assertTrue(split.reconciliation.accounts_match)
        self.assertEqual(split.mode, "concurrent")

    def test_verify_equivalence_report_passes_including_resume(self) -> None:
        cands = old_sector_set(14) + new_sector_set()
        report = SplitBatchCoordinator(RULE, watermark_ts=WM).verify_equivalence(
            cands, num_shards=5, concurrency=4, pack_alignment_width=3, resume_check=True
        )
        self.assertTrue(report.passed, msg=report.as_dict())
        self.assertTrue(report.ranking_identical)
        self.assertTrue(report.digest_identical)
        self.assertTrue(report.weights_identical)
        self.assertIsNotNone(report.resumed)


class TestInterruptResumeReconciliation(unittest.TestCase):
    def test_in_memory_ledger_interrupt_then_resume_reconciles(self) -> None:
        cands = old_sector_set(12)
        ledger = InMemoryShardLedger()
        coord = SplitBatchCoordinator(RULE, watermark_ts=WM, ledger=ledger, evaluate_mix=False)
        with self.assertRaises(BatchInterruptedError) as ctx:
            coord.run_split("resume-mem", cands, num_shards=4, concurrency=1,
                            pack_alignment_width=2, interrupt_after=2)
        self.assertEqual(len(ctx.exception.completed_shard_ids), 2)
        self.assertEqual(len(ledger.completed_shard_ids("resume-mem")), 2)

        resumed = coord.resume_split("resume-mem", cands, num_shards=4, pack_alignment_width=2)
        whole = SplitBatchCoordinator(RULE, watermark_ts=WM, evaluate_mix=False).run_whole(
            "resume-mem-whole", cands, pack_alignment_width=2
        )
        self.assertEqual(resumed.ranked_station_ids, whole.ranked_station_ids)
        self.assertEqual(resumed.aggregate.digest, whole.aggregate.digest)
        self.assertTrue(resumed.reconciliation.accounts_match)
        self.assertEqual(len(resumed.reconciliation.recovered_shard_ids), 2)
        self.assertTrue(resumed.reconciliation.resumed)

    def test_sqlite_ledger_survives_coordinator_restart(self) -> None:
        cands = old_sector_set(15) + new_sector_set()
        with tempfile.TemporaryDirectory() as tmp:
            db = str(pathlib.Path(tmp) / "split.db")
            store = VoyageVersionStore(db)
            coord = SplitBatchCoordinator(
                store.get_active_rule(), watermark_ts=WM, ledger=StoreShardLedger(store),
                evaluate_mix=False,
            )
            with self.assertRaises(BatchInterruptedError):
                coord.run_split("resume-sqlite", cands, num_shards=6,
                                pack_alignment_width=3, interrupt_after=3)
            store.close()

            # Simulate process restart: fresh connection + fresh coordinator.
            store2 = VoyageVersionStore(db)
            try:
                rows = store2.list_shard_progress("resume-sqlite")
                self.assertEqual(len(rows), 3)
                coord2 = SplitBatchCoordinator(
                    store2.get_active_rule(), watermark_ts=WM,
                    ledger=StoreShardLedger(store2), evaluate_mix=False,
                )
                resumed = coord2.resume_split(
                    "resume-sqlite", cands, num_shards=6, pack_alignment_width=3
                )
                whole = SplitBatchCoordinator(
                    VoyageRuleVersion(1, "bench-baseline-v1"), watermark_ts=WM,
                    evaluate_mix=False,
                ).run_whole("sqlite-whole", cands, pack_alignment_width=3)
                self.assertEqual(resumed.ranked_station_ids, whole.ranked_station_ids)
                self.assertEqual(resumed.aggregate.digest, whole.aggregate.digest)
                run_row = store2.get_batch_run("resume-sqlite")
                self.assertEqual(run_row["status"], "FINALIZED")
                self.assertTrue(resumed.reconciliation.accounts_match)
            finally:
                store2.close()

    def test_pipeline_http_split_interrupt_and_resume_flow(self) -> None:
        pipeline = MooringAllocationPipeline(db_path=":memory:", initial_watermark_ts=WM)
        try:
            app = MooringHTTPApp(pipeline)
            payload = {
                "batch_key": "http-split-1", "watermark_ts": WM,
                "candidates": [dataclasses.asdict(c) for c in old_sector_set(12)],
                "num_shards": 4, "concurrency": 2, "pack_alignment_width": 2,
                "interrupt_after": 1,
            }
            code, partial = app.dispatch(
                "POST", "/api/v1/mooring/split-allocations",
                json.dumps(payload).encode(),
            )
            self.assertEqual(code, 202)
            self.assertEqual(partial["status"], "INTERRUPTED")
            self.assertEqual(len(partial["completed_shard_ids"]), 1)

            resume_payload = dict(payload)
            resume_payload["resume"] = True
            resume_payload.pop("interrupt_after")
            code, done = app.dispatch(
                "POST", "/api/v1/mooring/split-allocations",
                json.dumps(resume_payload).encode(),
            )
            self.assertEqual(code, 200)
            self.assertEqual(done["status"], "COMMITTED")
            self.assertTrue(done["reconciliation"]["accounts_match"])
            self.assertEqual(len(done["reconciliation"]["recovered_shard_ids"]), 1)

            # Same logical key after commit is an idempotent replay.
            code, replay = app.dispatch(
                "POST", "/api/v1/mooring/split-allocations",
                json.dumps({k: v for k, v in resume_payload.items() if k != "resume"}).encode(),
            )
            self.assertEqual(code, 200)
            self.assertTrue(replay["idempotent_replay"])
        finally:
            pipeline.close()


class TestCrossSectorMixDecision(unittest.TestCase):
    def test_feasible_wide_gap_recommends_mix_with_basis(self) -> None:
        cands = [build_wide_old_link(), build_new_sector_candidates()[0]]  # SHARED vessel pair
        decision = CrossSectorMixPlanner(CrossSectorMixPolicy()).evaluate(
            cands, now_ts=CAMPAIGN_WM, max_swell_m=4.5
        )
        plan = next(p for p in decision.vessel_plans if p.vessel_id == "VES-SHARED-01")
        self.assertTrue(plan.should_mix)
        self.assertEqual(plan.decision_code, "MIX_RECOMMENDED")
        conn = plan.connections[0]
        self.assertTrue(conn.feasible)
        self.assertGreater(conn.window_gap_hours, conn.required_gap_hours)
        self.assertGreater(plan.saved_deadhead_hours, 2.0)
        self.assertTrue(plan.reasons)
        self.assertIn("WINDOW_FEASIBLE", plan.reason_codes)
        data = decision.as_dict()
        self.assertIn("basis", data)
        self.assertIn("cross_sector_hours", data["basis"])

    def test_tight_window_blocks_mix_with_explicit_risk(self) -> None:
        cands = [build_tight_old_link(), build_new_sector_candidates()[3]]  # TIGHT vessel pair
        decision = evaluate_cross_sector_mix(cands)
        plan = next(p for p in decision.vessel_plans if p.vessel_id == TIGHT_VESSEL)
        self.assertFalse(plan.should_mix)
        self.assertEqual(plan.decision_code, "KEEP_SEPARATE_WINDOW_RISK")
        self.assertIn("WINDOW_MISS_RISK", plan.reason_codes)
        self.assertIn(TIGHT_VESSEL, decision.blocked_vessel_ids)
        self.assertFalse(decision.should_mix)
        self.assertTrue(any("窗口" in r for r in plan.reasons))

    def test_single_sector_and_disabled_policy(self) -> None:
        decision = CrossSectorMixPlanner().evaluate(old_sector_set(5))
        self.assertEqual(decision.decision, "NO_CROSS_SECTOR")
        self.assertFalse(decision.should_mix)
        disabled = evaluate_cross_sector_mix(old_sector_set(5), policy={"enabled": False})
        self.assertEqual(disabled.decision, "DISABLED")

    def test_low_saving_keeps_separate_even_when_window_feasible(self) -> None:
        cands = [build_wide_old_link(), build_new_sector_candidates()[0]]
        policy = CrossSectorMixPolicy(
            default_home_leg_hours=1.0,
            default_cross_sector_hours=12.0,
            min_saved_deadhead_hours=5.0,
        )
        decision = CrossSectorMixPlanner(policy).evaluate(cands)
        plan = decision.vessel_plans[0]
        self.assertFalse(plan.should_mix)
        self.assertEqual(plan.decision_code, "KEEP_SEPARATE_LOW_SAVING")

    def test_http_mix_decision_and_allocations_embed_basis(self) -> None:
        pipeline = MooringAllocationPipeline(db_path=":memory:", initial_watermark_ts=CAMPAIGN_WM)
        try:
            app = MooringHTTPApp(pipeline)
            cands = build_old_sector_candidates() + build_new_sector_candidates() + (
                build_wide_old_link(), build_tight_old_link()
            )
            body = json.dumps({"watermark_ts": CAMPAIGN_WM,
                               "candidates": [dataclasses.asdict(c) for c in cands]}).encode()
            code, decision = app.dispatch("POST", "/api/v1/mooring/mix-decision", body)
            self.assertEqual(code, 200)
            self.assertIn("VES-SHARED-01", decision["mixable_vessel_ids"])
            self.assertIn("VES-TIGHT-02", decision["blocked_vessel_ids"])

            code, alloc = app.dispatch(
                "POST", "/api/v1/mooring/allocations",
                json.dumps({"batch_key": "mix-http-1", "watermark_ts": CAMPAIGN_WM,
                            "candidates": [dataclasses.asdict(c) for c in cands]}).encode(),
            )
            self.assertEqual(code, 200)
            self.assertIn("cross_sector_mix", alloc)
            self.assertEqual(alloc["cross_sector_mix"]["cross_sector_vessel_count"], 2)
        finally:
            pipeline.close()

    def test_cli_mix_decide_demo_and_input_file(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["mix-decide"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "mix-decide")
        self.assertIn("vessel_plans", data)

        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "mix.json"
            pair = [build_wide_old_link(), build_new_sector_candidates()[0]]
            path.write_text(
                json.dumps({"watermark_ts": CAMPAIGN_WM,
                            "candidates": [dataclasses.asdict(c) for c in pair]}),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = cli_main(["mix-decide", "--input", str(path)])
            self.assertEqual(code, 0)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["decision"], "MIX")


class TestCampaignAndBenchBudget(unittest.TestCase):
    def test_full_phase2_campaign_reports_all_checks_pass(self) -> None:
        report = run_phase2_campaign(include_bench=False)
        self.assertTrue(report["ok"], msg=json.dumps(report["checks"], ensure_ascii=False, indent=2))
        for key in (
            "old_ranking_stable_after_new_sector",
            "old_ranking_stable_after_extra_no_go",
            "old_ranking_stable_after_global_depth_raise",
            "packed_concurrent_split_matches_whole_and_resume",
            "cross_sector_mix_decision_with_basis",
        ):
            self.assertTrue(report["checks"][key]["pass"], key)

    def test_cli_run_command_exits_zero(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["run", "--skip-bench"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["ok"])

    def test_stream_benchmark_holds_latency_and_memory_budget(self) -> None:
        report = MooringReplayBenchService().run_stream_benchmark(
            total_items=240, num_batches=6, seed=31
        )
        self.assertGreater(report.throughput_items_per_sec, 0.0)
        # Generous environment-safe guardrails relative to the recorded baseline
        # (~9 ms P95, ~245 KiB peak at 400 items); the structural linearity
        # check lives in test_mooring_replay_bench.
        self.assertLess(report.p95_batch_latency_ms, 250.0)
        self.assertLess(report.peak_memory_kib, 8192.0)


class TestAliasSurface(unittest.TestCase):
    def test_http_path_aliases_and_response_key_alias(self) -> None:
        pipeline = MooringAllocationPipeline(db_path=":memory:", initial_watermark_ts=CAMPAIGN_WM)
        try:
            app = MooringHTTPApp(pipeline)
            pair = [build_wide_old_link(), build_new_sector_candidates()[0]]
            body = json.dumps(
                {"watermark_ts": CAMPAIGN_WM,
                 "candidates": [dataclasses.asdict(c) for c in pair]}
            ).encode()
            for path in (
                "/api/v1/mooring/mix",
                "/api/v1/mooring/mix-plan",
                "/api/v1/mooring/cross-sector-mix",
            ):
                code, res = app.dispatch("POST", path, body)
                self.assertEqual(code, 200, path)
                self.assertEqual(res["decision"], "MIX", path)

            alloc_body = json.dumps(
                {"batch_key": "alias-alloc-1", "watermark_ts": CAMPAIGN_WM,
                 "candidates": [dataclasses.asdict(c) for c in pair]}
            ).encode()
            code, alloc = app.dispatch("POST", "/api/v1/mooring/allocations", alloc_body)
            self.assertEqual(code, 200)
            self.assertIsNotNone(alloc.get("cross_sector_mix"))
            self.assertEqual(alloc["mix_decision"], alloc["cross_sector_mix"])

            code, split = app.dispatch(
                "POST", "/api/v1/mooring/split",
                json.dumps({"batch_key": "alias-split-1", "watermark_ts": CAMPAIGN_WM,
                             "candidates": [dataclasses.asdict(c) for c in old_sector_set(8)],
                             "num_shards": 2}).encode(),
            )
            self.assertEqual(code, 200)
            self.assertEqual(split["status"], "COMMITTED")
        finally:
            pipeline.close()

    def test_cli_split_replay_alias_passes(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["split-fuzz", "--shards", "4", "--concurrency", "2", "--pack-width", "3"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["passed"])


if __name__ == "__main__":
    unittest.main()
