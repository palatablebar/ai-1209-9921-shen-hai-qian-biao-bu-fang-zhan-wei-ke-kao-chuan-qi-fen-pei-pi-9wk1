"""SQLite WAL voyage rule version, idempotent commit, and checkpoint store facade."""

from mooring_slot_accum.voyage_ver_db.contracts import (
    CommitOutcome,
    OptimisticLockError,
    RollbackResult,
    RuleNotFoundError,
    SlotCheckpoint,
    StationCommitRecord,
    VoyageRuleVersion,
    VoyageStoreError,
)
from mooring_slot_accum.voyage_ver_db.service import VoyageVersionStore

__all__ = [
    "CommitOutcome",
    "OptimisticLockError",
    "RollbackResult",
    "RuleNotFoundError",
    "SlotCheckpoint",
    "StationCommitRecord",
    "VoyageRuleVersion",
    "VoyageStoreError",
    "VoyageVersionStore",
]
