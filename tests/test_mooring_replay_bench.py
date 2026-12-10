"""Unit tests for mooring_replay_bench five-mode parity, fault replay, and benchmarks."""

from __future__ import annotations

import unittest

from mooring_slot_accum.mooring_replay_bench import (
    MooringReplayBenchService,
    generate_synthetic_candidates,
)
from mooring_slot_accum.voyage_ver_db import VoyageRuleVersion


class TestMooringReplayBench(unittest.TestCase):
    def test_synthetic_generator_emits_high_baseline_and_fault_records(self) -> None:
        cands = generate_synthetic_candidates(count=16, watermark_ts=10_000, seed=11)
        self.assertEqual(len(cands), 16)
        self.assertTrue(any(c.bathymetry_m >= 10_000_000.0 for c in cands))
        self.assertTrue(any(c.event_ts > 10_000 for c in cands))
        self.assertTrue(any(c.zone_status == "NO_GO_ZONE" for c in cands))
        self.assertTrue(any(c.swell_height_m > 4.5 for c in cands))

    def test_five_mode_and_padding_parity_holds_within_1e12(self) -> None:
        bench = MooringReplayBenchService()
        cands = generate_synthetic_candidates(count=20, watermark_ts=1_760_000_000, seed=42)
        rule = VoyageRuleVersion(version=1, rule_name="parity-v1")
        report = bench.run_five_mode_parity(
            candidates=cands, rule=rule, watermark_ts=1_760_000_000, micro_batch_size=3
        )
        self.assertTrue(report.passed)
        self.assertTrue(report.digests_identical)
        self.assertTrue(report.padding_invariant)
        self.assertLessEqual(report.max_delta, 1e-12)
        self.assertEqual(len(report.mode_snapshots), 6)

    def test_fault_replay_suite_passes_all_state_and_numerical_checks(self) -> None:
        bench = MooringReplayBenchService()
        report = bench.run_fault_replay_suite(seed=77)
        self.assertTrue(report.all_passed)
        self.assertTrue(report.parity.passed)
        self.assertTrue(report.optimistic_lock_conflict_caught)
        self.assertEqual(report.late_retraction_drift, 0.0)
        self.assertGreater(report.rollback_discarded_stale_samples, 0)
        self.assertEqual(report.rollback_restored_version, 1)

    def test_stream_benchmark_reports_throughput_latency_and_bounded_memory(self) -> None:
        bench = MooringReplayBenchService()
        small = bench.run_stream_benchmark(total_items=120, num_batches=4, seed=5)
        larger = bench.run_stream_benchmark(total_items=360, num_batches=12, seed=5)
        self.assertGreater(small.throughput_items_per_sec, 0.0)
        self.assertGreater(small.p95_batch_latency_ms, 0.0)
        self.assertGreater(larger.active_processed, small.active_processed)
        # Streaming peak memory should stay bounded and well below quadratic blowup
        self.assertLess(larger.peak_memory_kib, max(512.0, small.peak_memory_kib * 4.0))

    def test_parity_report_as_dict_contains_all_six_mode_digests(self) -> None:
        bench = MooringReplayBenchService()
        cands = generate_synthetic_candidates(count=12, watermark_ts=5000, seed=3)
        rule = VoyageRuleVersion(version=1, rule_name="v1")
        data = bench.run_five_mode_parity(cands, rule, watermark_ts=5000).as_dict()
        self.assertEqual(
            set(data["mode_digests"].keys()),
            {"full", "single", "micro", "shuffled", "sharded", "padded"},
        )

    def test_parity_remains_exact_under_alternative_microbatch_and_shard_counts(self) -> None:
        bench = MooringReplayBenchService()
        cands = generate_synthetic_candidates(count=18, watermark_ts=9000, seed=19)
        rule = VoyageRuleVersion(version=1, rule_name="v1")
        report = bench.run_five_mode_parity(
            candidates=cands, rule=rule, watermark_ts=9000, micro_batch_size=5, num_shards=7
        )
        self.assertTrue(report.passed)
        self.assertLessEqual(report.max_delta, 1e-12)


if __name__ == "__main__":
    unittest.main()
