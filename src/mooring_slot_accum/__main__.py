"""Executable module entrypoint for `python3 -m mooring_slot_accum`."""

from __future__ import annotations

import sys
from typing import Sequence

from mooring_slot_accum.cli import main as cli_main

MIN_PYTHON_VERSION: tuple[int, int] = (3, 11)


def verify_runtime() -> tuple[bool, str]:
    """Verify Python runtime meets minimum version constraints."""
    current = (sys.version_info.major, sys.version_info.minor)
    if current < MIN_PYTHON_VERSION:
        expected = f"{MIN_PYTHON_VERSION[0]}.{MIN_PYTHON_VERSION[1]}"
        actual = f"{current[0]}.{current[1]}"
        return False, f"Python >= {expected} required, detected {actual}"
    return True, f"{current[0]}.{current[1]}"


def run_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Validate runtime environment and dispatch CLI commands cleanly."""
    ok, detail = verify_runtime()
    if not ok:
        sys.stderr.write(f"runtime check failed: {detail}\n")
        return 2
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    if not effective_argv:
        effective_argv = ["demo"]
    return cli_main(effective_argv)


if __name__ == "__main__":
    raise SystemExit(run_entrypoint())
