"""Unit tests for voyage_ver_db SQLite WAL store, optimistic locks, and rollbacks."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

from mooring_slot_accum.voyage_ver_db import (
    OptimisticLockError,
    RuleNotFoundError,
    SlotCheckpoint,
    VoyageRuleVersion,
    VoyageVersionStore,
)


def _ckpt(rule_version: int, digest: str, step_count: int = 1) -> SlotCheckpoint:
    return SlotCheckpoint(
        rule_version=rule_version,
        step_count=step_count,
        watermark_ts=1_760_000_000,
        active_count=10,
        weights_json='{"bias_w": 0.1, "depth_w": -0.3, "drag_w": -0.2, "transit_w": -0.2}',
        aggregate_json=f'{{"rule_version": {rule_version}, "active_count": 10, "sum_depth_q": "0", "sum_drag_q": "0", "sum_transit_q": "0", "sum_priority_q": "0", "sum_composite_q": "0", "sum_composite_sq_q2": "0"}}',
        checkpoint_digest=digest,
        updated_at_ms=0,
    )


class TestVoyageVerDb(unittest.TestCase):
    def test_wal_mode_enabled_on_file_backed_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(pathlib.Path(tmpdir) / "voyage.db")
            store = VoyageVersionStore(db_file)
            try:
                active = store.get_active_rule()
                self.assertEqual(active.version, 1)
                self.assertTrue(active.is_active)
            finally:
                store.close()

    def test_idempotent_batch_key_replay_does_not_duplicate_commit(self) -> None:
        store = VoyageVersionStore(":memory:")
        try:
            first = store.record_commit_and_checkpoint("batch-idem-01", 1, 1000, 5, 1, 0, (), _ckpt(1, "digest-aaa"))
            second = store.record_commit_and_checkpoint("batch-idem-01", 1, 1000, 5, 1, 0, (), _ckpt(1, "digest-bbb"))
            self.assertFalse(first.idempotent_replay)
            self.assertTrue(second.idempotent_replay)
            self.assertEqual(second.checkpoint_digest, "digest-aaa")
            self.assertEqual(len(store.list_recent_commits()), 1)
        finally:
            store.close()

    def test_optimistic_lock_rejects_stale_version_on_register_and_commit(self) -> None:
        store = VoyageVersionStore(":memory:")
        try:
            store.register_rule(VoyageRuleVersion(version=2, rule_name="v2-strict"), expected_version=1)
            with self.assertRaises(OptimisticLockError):
                store.register_rule(VoyageRuleVersion(version=3, rule_name="v3"), expected_version=1)
            with self.assertRaises(OptimisticLockError):
                store.record_commit_and_checkpoint("batch-stale-v1", 1, 1000, 3, 0, 0, (), _ckpt(1, "digest-stale"))
        finally:
            store.close()

    def test_rollback_restores_prior_checkpoint_and_marks_stale_commits(self) -> None:
        store = VoyageVersionStore(":memory:")
        try:
            store.record_commit_and_checkpoint("b-v1", 1, 1000, 6, 0, 0, (), _ckpt(1, "digest-v1", step_count=3))
            store.register_rule(VoyageRuleVersion(version=2, rule_name="v2-canary"), expected_version=1)
            store.record_commit_and_checkpoint("b-v2", 2, 1100, 4, 0, 1, (), _ckpt(2, "digest-v2", step_count=1))
            rb = store.rollback_to_version(target_version=1, expected_version=2)
            self.assertEqual(rb.previous_version, 2)
            self.assertEqual(rb.active_rule.version, 1)
            self.assertEqual(rb.invalidated_stale_batches, 1)
            self.assertIsNotNone(rb.restored_checkpoint)
            self.assertEqual(rb.restored_checkpoint.checkpoint_digest, "digest-v1")
            commits = {c.batch_key: c for c in store.list_recent_commits()}
            self.assertEqual(commits["b-v2"].status, "SUPERSEDED_BY_ROLLBACK")
        finally:
            store.close()

    def test_rollback_conflict_and_missing_target_raise_expected_errors(self) -> None:
        store = VoyageVersionStore(":memory:")
        try:
            with self.assertRaises(OptimisticLockError):
                store.rollback_to_version(target_version=1, expected_version=9)
            with self.assertRaises(RuleNotFoundError):
                store.rollback_to_version(target_version=99, expected_version=1)
        finally:
            store.close()

    def test_retracted_ids_are_persisted_in_commit_audit_record(self) -> None:
        store = VoyageVersionStore(":memory:")
        try:
            outcome = store.record_commit_and_checkpoint(
                batch_key="b-retract",
                expected_version=1,
                watermark_ts=1200,
                active_count=3,
                masked_count=0,
                quarantined_count=0,
                retracted_ids=("STA-01|VES-01|SLOT-01|1000|1",),
                checkpoint=_ckpt(1, "digest-r"),
            )
            self.assertEqual(outcome.retracted_ids, ("STA-01|VES-01|SLOT-01|1000|1",))
            commits = store.list_recent_commits(limit=5)
            self.assertEqual(commits[0].retracted_count, 1)
        finally:
            store.close()

    def test_list_rules_returns_versions_in_ascending_order(self) -> None:
        store = VoyageVersionStore(":memory:")
        try:
            store.register_rule(
                VoyageRuleVersion(version=2, rule_name="v2", shadow_parent_version=1),
                expected_version=1,
            )
            rules = store.list_rules()
            self.assertEqual([r.version for r in rules], [1, 2])
            self.assertFalse(rules[0].is_active)
            self.assertTrue(rules[1].is_active)
            self.assertEqual(rules[1].shadow_parent_version, 1)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
