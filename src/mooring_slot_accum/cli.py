"""Command-line interface for demo, benchmark, fault replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from mooring_slot_accum.campaign import run_phase2_campaign, run_split_replay_diagnostic
from mooring_slot_accum.cross_sector_mix import evaluate_cross_sector_mix
from mooring_slot_accum.http_api import create_http_server
from mooring_slot_accum.mooring_replay_bench import (
    MooringReplayBenchService,
    generate_synthetic_candidates,
)
from mooring_slot_accum.pipeline import MooringAllocationPipeline
from mooring_slot_accum.voyage_ver_db import VoyageRuleVersion


def run_demo(seed: int = 42, count: int = 24) -> dict[str, Any]:
    """Execute end-to-end mooring pipeline demo and five-mode parity verification."""
    watermark_ts = 1_760_000_000
    candidates = generate_synthetic_candidates(
        count=count, watermark_ts=watermark_ts, seed=seed, include_faults=True
    )
    pipeline = MooringAllocationPipeline(
        db_path=":memory:", initial_watermark_ts=watermark_ts
    )
    try:
        batch_res = pipeline.submit_batch(
            batch_key=f"demo-batch-seed-{seed}",
            candidates=candidates,
            watermark_ts=watermark_ts,
        )
        state = pipeline.get_state()
        bench = MooringReplayBenchService()
        parity = bench.run_five_mode_parity(
            candidates=candidates,
            rule=VoyageRuleVersion(version=1, rule_name="west-pacific-baseline-v1"),
            watermark_ts=watermark_ts,
            seed=seed,
        )
        return {
            "command": "demo",
            "active_rule_version": state["active_rule_version"],
            "watermark_ts": batch_res.watermark_ts,
            "active_count": batch_res.active_count,
            "masked_count": batch_res.masked_count,
            "future_blocked_count": batch_res.future_blocked_count,
            "quarantined_count": batch_res.quarantined_count,
            "checkpoint_digest": batch_res.checkpoint_digest,
            "grad_norm": round(batch_res.grad_norm, 9),
            "weights": batch_res.weights,
            "parity_passed": parity.passed,
            "parity_max_delta": parity.max_delta,
            "padding_invariant": parity.padding_invariant,
        }
    finally:
        pipeline.close()


def run_bench(items: int = 400, batches: int = 8, seed: int = 42) -> dict[str, Any]:
    """Run streaming throughput, P95 latency, and tracemalloc peak memory benchmark."""
    bench = MooringReplayBenchService()
    report = bench.run_stream_benchmark(
        total_items=items, num_batches=batches, seed=seed
    )
    payload = report.as_dict()
    payload["command"] = "bench"
    return payload


def run_fault_replay(seed: int = 42) -> dict[str, Any]:
    """Run five-mode parity, optimistic lock conflict, retraction, and rollback replay."""
    bench = MooringReplayBenchService()
    report = bench.run_fault_replay_suite(seed=seed)
    payload = report.as_dict()
    payload["command"] = "fault-replay"
    return payload


def run_phase2(seed: int = 20261210, include_bench: bool = True) -> dict[str, Any]:
    """Run the Phase-2 multi-sector invariance, split/resume parity, and mix campaign."""
    return run_phase2_campaign(include_bench=include_bench, seed=seed)


def run_mix_decide(input_path: str | None = None) -> dict[str, Any]:
    """Decide cross-sector same-vessel mixing from a JSON candidate file or demo set."""
    if input_path:
        with open(input_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        candidates = payload.get("candidates", payload if isinstance(payload, list) else [])
        policy = payload.get("policy") or payload.get("mix_policy")
        now_ts = payload.get("watermark_ts")
    else:
        from mooring_slot_accum.campaign import (
            build_new_sector_candidates,
            build_old_sector_candidates,
            build_tight_old_link,
            build_wide_old_link,
            CAMPAIGN_WM,
        )

        candidates = (
            build_old_sector_candidates()
            + build_new_sector_candidates()
            + (build_wide_old_link(), build_tight_old_link())
        )
        policy = None
        now_ts = CAMPAIGN_WM
    decision = evaluate_cross_sector_mix(candidates, policy=policy, now_ts=now_ts)
    payload = decision.as_dict()
    payload["command"] = "mix-decide"
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mooring_slot_accum",
        description="Deep-sea mooring station & research vessel slot allocation alignment CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    demo_p = sub.add_parser("demo", help="Run full synthetic deep-sea mooring demo")
    demo_p.add_argument("--seed", type=int, default=42)
    demo_p.add_argument("--count", type=int, default=24)

    bench_p = sub.add_parser("bench", help="Run streaming throughput and memory benchmark")
    bench_p.add_argument("--items", type=int, default=400)
    bench_p.add_argument("--batches", type=int, default=8)
    bench_p.add_argument("--seed", type=int, default=42)

    replay_p = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Verify five-mode parity, retraction invertibility, and rollback isolation",
    )
    replay_p.add_argument("--seed", type=int, default=42)

    run_p = sub.add_parser(
        "run",
        aliases=["phase2", "campaign"],
        help="Run Phase-2 campaign: multi-sector invariance, split/resume parity, mix basis, bench guard",
    )
    run_p.add_argument("--seed", type=int, default=20261210)
    run_p.add_argument("--skip-bench", action="store_true", help="Skip the latency/memory bench guard")

    mix_p = sub.add_parser(
        "mix-decide",
        aliases=["mix", "mix-plan"],
        help="Decide whether same-vessel cross-sector slots should be mixed and explain basis",
    )
    mix_p.add_argument("--input", type=str, default=None, help="JSON file with {candidates: [...]}")

    split_p = sub.add_parser(
        "split-replay",
        aliases=["split-fuzz"],
        help="Verify concurrent packed split parity with whole batch and interrupt/resume reconciliation",
    )
    split_p.add_argument("--shards", type=int, default=6)
    split_p.add_argument("--concurrency", type=int, default=4)
    split_p.add_argument("--pack-width", type=int, default=4)

    serve_p = sub.add_parser("serve", help="Run standard-library ThreadingHTTPServer")
    serve_p.add_argument("--host", type=str, default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.add_argument("--db", type=str, default=":memory:")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "demo":
        output = run_demo(seed=args.seed, count=args.count)
        print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if output["parity_passed"] else 1

    if args.subcommand == "bench":
        output = run_bench(items=args.items, batches=args.batches, seed=args.seed)
        print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    if args.subcommand in ("fault-replay", "fuzz"):
        output = run_fault_replay(seed=args.seed)
        print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if output["all_passed"] else 1

    if args.subcommand in ("run", "phase2", "campaign"):
        output = run_phase2(seed=args.seed, include_bench=not args.skip_bench)
        print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if output["ok"] else 1

    if args.subcommand in ("mix-decide", "mix", "mix-plan"):
        output = run_mix_decide(input_path=args.input)
        print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if output["decision"] in ("MIX", "SEPARATE", "NO_CROSS_SECTOR", "DISABLED") else 1

    if args.subcommand in ("split-replay", "split-fuzz"):
        output = run_split_replay_diagnostic(
            num_shards=args.shards,
            concurrency=args.concurrency,
            pack_alignment_width=args.pack_width,
        )
        print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if output["passed"] else 1

    if args.subcommand == "serve":
        pipeline = MooringAllocationPipeline(db_path=args.db)
        server = create_http_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0

    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
