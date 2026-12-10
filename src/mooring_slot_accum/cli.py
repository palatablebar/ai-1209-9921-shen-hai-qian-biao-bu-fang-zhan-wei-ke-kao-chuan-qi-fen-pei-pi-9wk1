"""Command-line interface for demo, benchmark, fault replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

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
