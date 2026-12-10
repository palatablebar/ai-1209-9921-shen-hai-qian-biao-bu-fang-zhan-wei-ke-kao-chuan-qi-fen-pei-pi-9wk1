"""Five-mode alignment verifier, fault-replay suite, and tracemalloc stream benchmark."""

from __future__ import annotations

import hashlib
import math
import random
import time
import tracemalloc
from typing import Sequence

from mooring_slot_accum.bathymetry_scaler import BathymetryScalerService
from mooring_slot_accum.buoy_station_intake import (
    BuoyStationIntakeService,
    IntakePolicy,
    StationSlotCandidate,
    ZoneStatus,
)
from mooring_slot_accum.cruise_slot_sum import CruiseSlotAccumulator, merge_shard_aggregates
from mooring_slot_accum.mooring_replay_bench.contracts import (
    BenchmarkReport,
    FaultReplayReport,
    ModeSnapshot,
    ParityCheckReport,
)
from mooring_slot_accum.swell_window_fence import SwellWindowFenceService
from mooring_slot_accum.vessel_rank_accum import VesselRankAccumulator, merge_gradient_buffers
from mooring_slot_accum.voyage_ver_db import (
    OptimisticLockError,
    SlotCheckpoint,
    VoyageRuleVersion,
    VoyageVersionStore,
)

_SECTORS = ("SEC-MARIANA", "SEC-PHILIPPINE", "SEC-KUROSHIO", "SEC-CALM-BASIN")
_VESSELS = ("VES-TANSO-01", "VES-KEXUE-03", "VES-DAYANG-06", "VES-XIANGYANG-09")


def generate_synthetic_candidates(
    count: int = 24, watermark_ts: int = 1_760_000_000, seed: int = 42, include_faults: bool = True
) -> tuple[StationSlotCandidate, ...]:
    """Generate realistic deep-sea mooring candidates with high-baseline depth and faults."""
    rng = random.Random(seed)
    items: list[StationSlotCandidate] = []
    for idx in range(max(1, count)):
        sector = _SECTORS[idx % len(_SECTORS)]
        ts = watermark_ts - rng.randint(60, 7200)
        depth, drag = (
            (10_004_200.0, 1.25)
            if sector == "SEC-CALM-BASIN"
            else (10_000_000.0 + (idx % 7) * 18.75 + rng.uniform(-0.5, 0.5),
                  0.8 + (idx % 5) * 0.35 + rng.uniform(-0.05, 0.05))
        )
        swell = 1.4 + (idx % 5) * 0.65
        status = ZoneStatus.OPEN.value
        if include_faults and count >= 8:
            if idx == count - 1:
                ts = watermark_ts + 3600
            elif idx == count - 2:
                status = ZoneStatus.NO_GO_ZONE.value
            elif idx == count - 3:
                swell = 6.8
        items.append(
            StationSlotCandidate(
                f"STA-{idx + 1:03d}", _VESSELS[idx % len(_VESSELS)],
                f"SLOT-2026Q3-{(idx % 6) + 1:02d}", sector, ts, idx, depth, drag,
                14.0 + (idx % 9) * 3.5, swell, round(0.2 + 0.75 * ((idx % 10) / 9.0), 4), status,
            )
        )
    return tuple(items)


def _snapshot(mode: str, agg, ranker: VesselRankAccumulator, scaled_all, rule: VoyageRuleVersion) -> ModeSnapshot:
    step = ranker.apply_accumulated_step()
    cards = ranker.score_candidates(scaled_all, aggregate_hint=agg)
    fence = SwellWindowFenceService(rule).evaluate_score_cards(cards, scaled_all)
    w = step.weights
    return ModeSnapshot(
        mode, agg.digest, agg.active_count, agg.mean_composite, agg.variance_composite,
        (w.depth_w, w.drag_w, w.transit_w, w.bias_w), fence.weight_sum,
    )


def _run_chunked(mode: str, chunks, intake, scaler, rule, profs) -> ModeSnapshot:
    acc, ranker, all_scaled = CruiseSlotAccumulator(rule, mode), VesselRankAccumulator(rule), []
    for chunk in chunks:
        feats = scaler.transform_candidates(intake.ingest(chunk).candidates, profiles_override=profs).features
        acc.accumulate(feats)
        ranker.accumulate_microbatch(feats)
        all_scaled.extend(feats)
    return _snapshot(mode, acc.snapshot(), ranker, all_scaled, rule)


def _run_sharded(candidates, intake, scaler, rule, profs, num_shards: int) -> ModeSnapshot:
    feats = scaler.transform_candidates(intake.ingest(candidates).candidates, profiles_override=profs).features
    buckets: list[list] = [[] for _ in range(max(1, num_shards))]
    for f in feats:
        buckets[int(hashlib.sha256(f.commit_id.encode("utf-8")).hexdigest()[:8], 16) % len(buckets)].append(f)
    aggs = [CruiseSlotAccumulator(rule, f"s-{i}").accumulate(b) for i, b in enumerate(buckets)]
    grads = [VesselRankAccumulator(rule).accumulate_microbatch(b) for b in buckets]
    ranker = VesselRankAccumulator(rule)
    ranker.import_buffer(merge_gradient_buffers(grads))
    return _snapshot("sharded", merge_shard_aggregates(aggs, "sharded"), ranker, feats, rule)


class MooringReplayBenchService:
    """Executes parity checks, fault-replay verification, and streaming benchmarks."""

    def run_five_mode_parity(
        self, candidates: Sequence[StationSlotCandidate], rule: VoyageRuleVersion,
        watermark_ts: int, micro_batch_size: int = 3, num_shards: int = 4,
        seed: int = 42, tolerance: float = 1e-12,
    ) -> ParityCheckReport:
        """Compare single, micro, full, shuffled, sharded, and padded execution modes."""
        intake = BuoyStationIntakeService(IntakePolicy(watermark_ts=watermark_ts))
        scaler = BathymetryScalerService(active_rule=rule)
        profs = scaler.fit_sector_profiles(intake.ingest(candidates).candidates)
        step_sz = max(1, micro_batch_size)
        shuffled = list(candidates)
        random.Random(seed).shuffle(shuffled)
        padded = list(candidates) + [
            StationSlotCandidate(
                f"PAD-STA-{p}", "VES-PAD-00", f"SLOT-PAD-{p}", "SEC-MARIANA",
                watermark_ts - 10, 9000 + p, 99_999_999.0, 99.0, 500.0, 9.9, 1.0,
                ZoneStatus.PADDING_SLOT.value,
            )
            for p in range(4)
        ]
        full = _run_chunked("full", [candidates], intake, scaler, rule, profs)
        snaps = (
            full,
            _run_chunked("single", [[c] for c in candidates], intake, scaler, rule, profs),
            _run_chunked("micro", [candidates[i : i + step_sz] for i in range(0, len(candidates), step_sz)], intake, scaler, rule, profs),
            _run_chunked("shuffled", [shuffled], intake, scaler, rule, profs),
            _run_sharded(candidates, intake, scaler, rule, profs, num_shards),
            _run_chunked("padded", [padded], intake, scaler, rule, profs),
        )
        max_delta = max(
            max(
                abs(s.mean_composite - full.mean_composite),
                abs(s.variance_composite - full.variance_composite),
                abs(s.fence_weight_sum - full.fence_weight_sum),
                *(abs(a - b) for a, b in zip(s.weights_tuple, full.weights_tuple)),
            )
            for s in snaps[1:]
        )
        digests_ok = len({s.aggregate_digest for s in snaps}) == 1
        pad_ok = snaps[-1].aggregate_digest == full.aggregate_digest
        return ParityCheckReport(digests_ok and pad_ok and max_delta <= tolerance, tolerance, max_delta, pad_ok, digests_ok, snaps)

    def run_fault_replay_suite(self, seed: int = 42) -> FaultReplayReport:
        """Verify parity, optimistic lock conflict, late retraction, and rollback isolation."""
        wm, store = 1_760_000_000, VoyageVersionStore(":memory:")
        try:
            r1 = store.get_active_rule()
            cands = generate_synthetic_candidates(24, wm, seed, True)
            parity = self.run_five_mode_parity(cands, r1, wm, seed=seed)
            ing = BuoyStationIntakeService(IntakePolicy(watermark_ts=wm)).ingest(cands)
            scaler = BathymetryScalerService(r1)
            active_f = [f for f in scaler.fit_and_transform(ing.candidates).features if f.mask_active]
            base_snap = CruiseSlotAccumulator(r1).accumulate(active_f[:-2])
            full_acc = CruiseSlotAccumulator(r1)
            full_acc.accumulate(active_f)
            full_acc.retract([f.commit_id for f in active_f[-2:]])
            ret_snap = full_acc.snapshot()
            drift = abs(ret_snap.mean_composite - base_snap.mean_composite) + abs(ret_snap.variance_composite - base_snap.variance_composite)

            ranker = VesselRankAccumulator(r1)
            ranker.accumulate_microbatch(active_f)
            ranker.apply_accumulated_step()
            ckpt = SlotCheckpoint(1, ranker.step_count, wm, ret_snap.active_count, ranker.to_weights_json(), full_acc.to_checkpoint_json(), ret_snap.digest, 0)
            store.record_commit_and_checkpoint("replay-v1-b1", 1, wm, ret_snap.active_count, ing.masked_count, 0, (), ckpt)
            r2 = VoyageRuleVersion(2, "typhoon-strict-v2", 4.0, 1.0, 0.03, 0.05, 3.2, 1.4, 1.2, True, 1)
            store.register_rule(r2, expected_version=1, activate=True)

            lock_caught = False
            try:
                store.rollback_to_version(1, expected_version=1)
            except OptimisticLockError:
                lock_caught = True

            scaler.apply_rule(r2)
            ranker.switch_rule(r2)
            ranker.accumulate_microbatch(scaler.transform_candidates(ing.candidates).features[:5])
            rb = store.rollback_to_version(1, expected_version=2)
            rc = rb.restored_checkpoint
            discarded = ranker.switch_rule(rb.active_rule, rc.weights_json if rc else None, rc.step_count if rc else 0)
            ok = parity.passed and lock_caught and drift == 0.0 and discarded > 0 and rb.active_rule.version == 1
            return FaultReplayReport(ok, parity, lock_caught, drift, discarded, rb.active_rule.version)
        finally:
            store.close()

    def run_stream_benchmark(self, total_items: int = 400, num_batches: int = 8, seed: int = 42) -> BenchmarkReport:
        """Measure streaming throughput, P95 batch latency, and tracemalloc peak memory."""
        n_items = max(8, total_items)
        batch_sz = max(1, math.ceil(n_items / max(1, min(num_batches, n_items))))
        wm, rule = 1_760_000_000, VoyageRuleVersion(1, "bench-baseline-v1")
        intake, scaler = BuoyStationIntakeService(IntakePolicy(wm)), BathymetryScalerService(rule)
        acc, ranker = CruiseSlotAccumulator(rule, max_retract_ledger=256), VesselRankAccumulator(rule)
        fence = SwellWindowFenceService(rule, window_capacity=64)
        scaler.fit_sector_profiles(intake.ingest(generate_synthetic_candidates(16, wm, seed, False)).candidates)

        latencies: list[float] = []
        active_tot = quar_tot = done = b_idx = 0
        was_tracing = tracemalloc.is_tracing()
        tracemalloc.reset_peak() if was_tracing else tracemalloc.start()
        t0 = time.perf_counter()
        while done < n_items:
            cur_sz, bt0 = min(batch_sz, n_items - done), time.perf_counter()
            raw = generate_synthetic_candidates(cur_sz, wm, seed + b_idx + 1, True)
            shifted = tuple(
                StationSlotCandidate(f"B{b_idx:03d}-{c.station_id}", c.vessel_id, c.slot_id, c.sector_id,
                                     c.event_ts, done + i, c.bathymetry_m, c.current_drag, c.transit_hours,
                                     c.swell_height_m, c.priority_label, c.zone_status)
                for i, c in enumerate(raw)
            )
            ing = intake.ingest(shifted)
            feats = scaler.transform_candidates(ing.candidates).features
            agg = acc.accumulate(feats)
            ranker.accumulate_microbatch(feats)
            ranker.apply_accumulated_step()
            rep = fence.evaluate_score_cards(ranker.score_candidates(feats, aggregate_hint=agg), feats)
            active_tot += ing.active_count
            quar_tot += rep.quarantined_count
            latencies.append((time.perf_counter() - bt0) * 1000.0)
            done += cur_sz
            b_idx += 1

        elapsed_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)
        _, peak_b = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        latencies.sort()
        p95 = latencies[min(len(latencies) - 1, max(0, math.ceil(0.95 * len(latencies)) - 1))]
        return BenchmarkReport(
            n_items, len(latencies), elapsed_ms, n_items / (elapsed_ms / 1000.0),
            p95, peak_b / 1024.0, peak_b / float(n_items), active_tot, quar_tot,
        )
