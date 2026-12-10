"""Five-mode parity verifier, fault replay harness, and streaming memory benchmark."""

from mooring_slot_accum.mooring_replay_bench.contracts import (
    BenchmarkReport,
    FaultReplayReport,
    ModeSnapshot,
    ParityCheckReport,
)
from mooring_slot_accum.mooring_replay_bench.service import (
    MooringReplayBenchService,
    generate_synthetic_candidates,
)

__all__ = [
    "BenchmarkReport",
    "FaultReplayReport",
    "ModeSnapshot",
    "MooringReplayBenchService",
    "ParityCheckReport",
    "generate_synthetic_candidates",
]
