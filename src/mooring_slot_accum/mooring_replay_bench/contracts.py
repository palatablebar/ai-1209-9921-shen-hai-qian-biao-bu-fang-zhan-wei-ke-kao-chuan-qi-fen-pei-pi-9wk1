"""Data contracts for parity verification, fault replay, and streaming benchmarks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModeSnapshot:
    """Numerical output signature captured for one execution topology mode."""

    mode_name: str
    aggregate_digest: str
    active_count: int
    mean_composite: float
    variance_composite: float
    weights_tuple: tuple[float, float, float, float]
    fence_weight_sum: float


@dataclass(frozen=True)
class ParityCheckReport:
    """Result comparing single, micro, full, shuffled, sharded, and padded runs."""

    passed: bool
    tolerance: float
    max_delta: float
    padding_invariant: bool
    digests_identical: bool
    mode_snapshots: tuple[ModeSnapshot, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "tolerance": self.tolerance,
            "max_delta": self.max_delta,
            "padding_invariant": self.padding_invariant,
            "digests_identical": self.digests_identical,
            "mode_digests": {s.mode_name: s.aggregate_digest for s in self.mode_snapshots},
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Comprehensive verification across numerical parity and state-fault scenarios."""

    all_passed: bool
    parity: ParityCheckReport
    optimistic_lock_conflict_caught: bool
    late_retraction_drift: float
    rollback_discarded_stale_samples: int
    rollback_restored_version: int

    def as_dict(self) -> dict[str, object]:
        return {
            "all_passed": self.all_passed,
            "parity": self.parity.as_dict(),
            "optimistic_lock_conflict_caught": self.optimistic_lock_conflict_caught,
            "late_retraction_drift": self.late_retraction_drift,
            "rollback_discarded_stale_samples": self.rollback_discarded_stale_samples,
            "rollback_restored_version": self.rollback_restored_version,
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput, latency, and tracemalloc peak-memory benchmark output."""

    total_items: int
    num_batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_latency_ms: float
    peak_memory_kib: float
    bytes_per_item: float
    active_processed: int
    quarantined_processed: int

    def as_dict(self) -> dict[str, object]:
        return {
            "total_items": self.total_items,
            "num_batches": self.num_batches,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_latency_ms": round(self.p95_batch_latency_ms, 3),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "bytes_per_item": round(self.bytes_per_item, 2),
            "active_processed": self.active_processed,
            "quarantined_processed": self.quarantined_processed,
        }
