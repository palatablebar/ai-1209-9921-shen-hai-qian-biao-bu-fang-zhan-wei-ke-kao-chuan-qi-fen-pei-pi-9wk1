"""SQLite WAL persistence for voyage rules, idempotent commits, and checkpoints."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import threading
import time
from typing import Any, Iterator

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

_SCHEMA_SQL: tuple[str, ...] = (
    "CREATE TABLE IF NOT EXISTS voyage_rules (version INTEGER PRIMARY KEY, rule_name TEXT NOT NULL, depth_clip_sigma REAL NOT NULL, max_grad_norm REAL NOT NULL, base_learning_rate REAL NOT NULL, lr_decay REAL NOT NULL, max_swell_m REAL NOT NULL, drift_alert_threshold REAL NOT NULL, score_temperature REAL NOT NULL, is_active INTEGER NOT NULL DEFAULT 0, shadow_parent_version INTEGER)",
    "CREATE TABLE IF NOT EXISTS station_commits (batch_key TEXT PRIMARY KEY, rule_version INTEGER NOT NULL, watermark_ts INTEGER NOT NULL, active_count INTEGER NOT NULL, masked_count INTEGER NOT NULL, quarantined_count INTEGER NOT NULL, retracted_count INTEGER NOT NULL, status TEXT NOT NULL, checkpoint_digest TEXT NOT NULL, retracted_ids_json TEXT NOT NULL DEFAULT '[]', created_at_ms INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS slot_checkpoints (rule_version INTEGER PRIMARY KEY, step_count INTEGER NOT NULL, watermark_ts INTEGER NOT NULL, active_count INTEGER NOT NULL, weights_json TEXT NOT NULL, aggregate_json TEXT NOT NULL, checkpoint_digest TEXT NOT NULL, updated_at_ms INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS batch_shard_progress (batch_key TEXT NOT NULL, shard_id TEXT NOT NULL, rule_version INTEGER NOT NULL, status TEXT NOT NULL, active_count INTEGER NOT NULL, digest TEXT NOT NULL, artifact_json TEXT NOT NULL, updated_at_ms INTEGER NOT NULL, PRIMARY KEY (batch_key, shard_id))",
    "CREATE TABLE IF NOT EXISTS batch_run_ledger (batch_key TEXT PRIMARY KEY, mode TEXT NOT NULL, shard_count INTEGER NOT NULL, merged_digest TEXT NOT NULL, status TEXT NOT NULL, updated_at_ms INTEGER NOT NULL)",
)


class VoyageVersionStore:
    """Thread-safe SQLite WAL store with BEGIN IMMEDIATE optimistic locking."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, timeout=5.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout = 5000")
            self._conn.execute("PRAGMA foreign_keys = ON")
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
        with self._immediate_tx() as conn:
            for ddl in _SCHEMA_SQL:
                conn.execute(ddl)
            if conn.execute("SELECT COUNT(*) AS cnt FROM voyage_rules").fetchone()["cnt"] == 0:
                self._insert_rule(conn, VoyageRuleVersion(version=1, rule_name="west-pacific-baseline-v1"))

    @property
    def db_path(self) -> str:
        return self._db_path

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _immediate_tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                if self._conn.in_transaction:
                    self._conn.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _insert_rule(conn: sqlite3.Connection, r: VoyageRuleVersion) -> None:
        conn.execute(
            "INSERT INTO voyage_rules VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (r.version, r.rule_name, r.depth_clip_sigma, r.max_grad_norm, r.base_learning_rate,
             r.lr_decay, r.max_swell_m, r.drift_alert_threshold, r.score_temperature,
             1 if r.is_active else 0, r.shadow_parent_version),
        )

    @staticmethod
    def _row_to_rule(r: sqlite3.Row) -> VoyageRuleVersion:
        sp = r["shadow_parent_version"]
        return VoyageRuleVersion(
            int(r["version"]), str(r["rule_name"]), float(r["depth_clip_sigma"]),
            float(r["max_grad_norm"]), float(r["base_learning_rate"]), float(r["lr_decay"]),
            float(r["max_swell_m"]), float(r["drift_alert_threshold"]),
            float(r["score_temperature"]), bool(r["is_active"]), None if sp is None else int(sp),
        )

    @staticmethod
    def _row_to_checkpoint(r: sqlite3.Row | None) -> SlotCheckpoint | None:
        if r is None:
            return None
        return SlotCheckpoint(
            int(r["rule_version"]), int(r["step_count"]), int(r["watermark_ts"]),
            int(r["active_count"]), str(r["weights_json"]), str(r["aggregate_json"]),
            str(r["checkpoint_digest"]), int(r["updated_at_ms"]),
        )

    @staticmethod
    def _assert_active_version(conn: sqlite3.Connection, expected_version: int, ctx: str) -> int:
        row = conn.execute("SELECT version FROM voyage_rules WHERE is_active = 1 LIMIT 1").fetchone()
        if row is None:
            raise RuleNotFoundError("no active voyage rule found")
        current = int(row["version"])
        if current != expected_version:
            raise OptimisticLockError(f"{ctx}: expected v{expected_version}, active v{current}")
        return current

    def get_active_rule(self) -> VoyageRuleVersion:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM voyage_rules WHERE is_active = 1 ORDER BY version DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise RuleNotFoundError("no active voyage rule found")
            return self._row_to_rule(row)

    def list_rules(self) -> tuple[VoyageRuleVersion, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM voyage_rules ORDER BY version ASC").fetchall()
            return tuple(self._row_to_rule(row) for row in rows)

    def register_rule(
        self, rule: VoyageRuleVersion, expected_version: int, activate: bool = True
    ) -> VoyageRuleVersion:
        """Register a new voyage rule version under BEGIN IMMEDIATE optimistic lock."""
        rule.validate()
        with self._immediate_tx() as conn:
            self._assert_active_version(conn, expected_version, "register conflict")
            if conn.execute("SELECT 1 FROM voyage_rules WHERE version = ?", (rule.version,)).fetchone():
                raise VoyageStoreError(f"rule version {rule.version} already exists")
            if activate:
                conn.execute("UPDATE voyage_rules SET is_active = 0 WHERE is_active = 1")
            stored = VoyageRuleVersion(
                rule.version, rule.rule_name, rule.depth_clip_sigma, rule.max_grad_norm,
                rule.base_learning_rate, rule.lr_decay, rule.max_swell_m,
                rule.drift_alert_threshold, rule.score_temperature, activate, rule.shadow_parent_version,
            )
            self._insert_rule(conn, stored)
            return stored

    def record_commit_and_checkpoint(
        self, batch_key: str, expected_version: int, watermark_ts: int,
        active_count: int, masked_count: int, quarantined_count: int,
        retracted_ids: tuple[str, ...], checkpoint: SlotCheckpoint,
    ) -> CommitOutcome:
        """Atomically persist batch commit + checkpoint with idempotency and optimistic lock."""
        if not batch_key.strip():
            raise VoyageStoreError("batch_key must be non-empty")
        now_ms = int(time.time() * 1000)
        with self._immediate_tx() as conn:
            existing = conn.execute("SELECT * FROM station_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            if existing is not None:
                return CommitOutcome(
                    batch_key, int(existing["rule_version"]), True,
                    str(existing["checkpoint_digest"]), tuple(json.loads(existing["retracted_ids_json"])),
                )
            current = self._assert_active_version(conn, expected_version, "commit conflict")
            conn.execute(
                "INSERT INTO station_commits VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (batch_key, current, watermark_ts, active_count, masked_count, quarantined_count,
                 len(retracted_ids), "COMMITTED", checkpoint.checkpoint_digest,
                 json.dumps(list(retracted_ids), sort_keys=True), now_ms),
            )
            conn.execute(
                "INSERT INTO slot_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(rule_version) DO UPDATE SET step_count=excluded.step_count, "
                "watermark_ts=excluded.watermark_ts, active_count=excluded.active_count, "
                "weights_json=excluded.weights_json, aggregate_json=excluded.aggregate_json, "
                "checkpoint_digest=excluded.checkpoint_digest, updated_at_ms=excluded.updated_at_ms",
                (checkpoint.rule_version, checkpoint.step_count, checkpoint.watermark_ts,
                 checkpoint.active_count, checkpoint.weights_json, checkpoint.aggregate_json,
                 checkpoint.checkpoint_digest, now_ms),
            )
            return CommitOutcome(batch_key, current, False, checkpoint.checkpoint_digest, retracted_ids)

    def has_batch_key(self, batch_key: str) -> bool:
        with self._lock:
            return self._conn.execute("SELECT 1 FROM station_commits WHERE batch_key = ?", (batch_key,)).fetchone() is not None

    def get_checkpoint(self, rule_version: int) -> SlotCheckpoint | None:
        with self._lock:
            return self._row_to_checkpoint(
                self._conn.execute("SELECT * FROM slot_checkpoints WHERE rule_version = ?", (rule_version,)).fetchone()
            )

    def rollback_to_version(self, target_version: int, expected_version: int) -> RollbackResult:
        """Switch or roll back active voyage rule under BEGIN IMMEDIATE optimistic lock."""
        with self._immediate_tx() as conn:
            current = self._assert_active_version(conn, expected_version, "rollback conflict")
            if not conn.execute("SELECT 1 FROM voyage_rules WHERE version = ?", (target_version,)).fetchone():
                raise RuleNotFoundError(f"target rule version {target_version} not found")
            conn.execute("UPDATE voyage_rules SET is_active = 0 WHERE is_active = 1")
            conn.execute("UPDATE voyage_rules SET is_active = 1 WHERE version = ?", (target_version,))
            cur = conn.execute(
                "UPDATE station_commits SET status = 'SUPERSEDED_BY_ROLLBACK' "
                "WHERE rule_version = ? AND status = 'COMMITTED' AND ? != ?",
                (current, current, target_version),
            )
            refreshed = conn.execute("SELECT * FROM voyage_rules WHERE version = ?", (target_version,)).fetchone()
            ckpt = self._row_to_checkpoint(
                conn.execute("SELECT * FROM slot_checkpoints WHERE rule_version = ?", (target_version,)).fetchone()
            )
            return RollbackResult(current, self._row_to_rule(refreshed), ckpt, max(0, cur.rowcount))

    def list_recent_commits(self, limit: int = 20) -> tuple[StationCommitRecord, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM station_commits ORDER BY created_at_ms DESC, batch_key ASC LIMIT ?",
                (max(1, min(limit, 200)),),
            ).fetchall()
            return tuple(
                StationCommitRecord(
                    str(r["batch_key"]), int(r["rule_version"]), int(r["watermark_ts"]),
                    int(r["active_count"]), int(r["masked_count"]), int(r["quarantined_count"]),
                    int(r["retracted_count"]), str(r["status"]), str(r["checkpoint_digest"]),
                    int(r["created_at_ms"]),
                )
                for r in rows
            )

    # ------------------------------------------------- split-batch resume ledger
    def save_shard_progress(
        self,
        batch_key: str,
        shard_id: str,
        rule_version: int,
        status: str,
        active_count: int,
        digest: str,
        artifact_json: str,
    ) -> None:
        """Upsert one completed split shard artifact for interrupt/resume accounting."""
        now_ms = int(time.time() * 1000)
        with self._immediate_tx() as conn:
            conn.execute(
                "INSERT INTO batch_shard_progress VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(batch_key, shard_id) DO UPDATE SET "
                "rule_version=excluded.rule_version, status=excluded.status, "
                "active_count=excluded.active_count, digest=excluded.digest, "
                "artifact_json=excluded.artifact_json, updated_at_ms=excluded.updated_at_ms",
                (batch_key, shard_id, rule_version, status, active_count, digest,
                 artifact_json, now_ms),
            )

    def list_shard_progress(self, batch_key: str) -> tuple[sqlite3.Row, ...]:
        """Return persisted shard rows for a logical batch ordered by shard id."""
        with self._lock:
            return tuple(
                self._conn.execute(
                    "SELECT * FROM batch_shard_progress WHERE batch_key = ? ORDER BY shard_id ASC",
                    (batch_key,),
                ).fetchall()
            )

    def clear_batch_shards(self, batch_key: str) -> None:
        with self._immediate_tx() as conn:
            conn.execute("DELETE FROM batch_shard_progress WHERE batch_key = ?", (batch_key,))

    def upsert_batch_run(
        self,
        batch_key: str,
        mode: str,
        shard_count: int,
        merged_digest: str,
        status: str,
    ) -> None:
        """Record the final reconciliation status of a split logical batch."""
        now_ms = int(time.time() * 1000)
        with self._immediate_tx() as conn:
            conn.execute(
                "INSERT INTO batch_run_ledger VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(batch_key) DO UPDATE SET mode=excluded.mode, "
                "shard_count=excluded.shard_count, merged_digest=excluded.merged_digest, "
                "status=excluded.status, updated_at_ms=excluded.updated_at_ms",
                (batch_key, mode, shard_count, merged_digest, status, now_ms),
            )

    def get_batch_run(self, batch_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM batch_run_ledger WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            if row is None:
                return None
            return {
                "batch_key": str(row["batch_key"]),
                "mode": str(row["mode"]),
                "shard_count": int(row["shard_count"]),
                "merged_digest": str(row["merged_digest"]),
                "status": str(row["status"]),
                "updated_at_ms": int(row["updated_at_ms"]),
            }
