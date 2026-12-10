"""Data contracts for SQLite WAL voyage rule versions and checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
import math


class VoyageStoreError(RuntimeError):
    """Base error raised by the voyage version persistence layer."""


class OptimisticLockError(VoyageStoreError):
    """Raised when expected_version does not match the currently active rule version."""


class RuleNotFoundError(VoyageStoreError):
    """Raised when a requested rule version does not exist in voyage_rules."""


@dataclass(frozen=True)
class VoyageRuleVersion:
    """Versioned allocation policy propagated across downstream numerical modules."""

    version: int
    rule_name: str
    depth_clip_sigma: float = 5.0
    max_grad_norm: float = 1.5
    base_learning_rate: float = 0.05
    lr_decay: float = 0.02
    max_swell_m: float = 4.5
    drift_alert_threshold: float = 1.8
    score_temperature: float = 1.0
    is_active: bool = True
    shadow_parent_version: int | None = None  # Phase-2 hook: canary shadow baseline

    def validate(self) -> None:
        if self.version < 1:
            raise VoyageStoreError("rule version must be >= 1")
        if not self.rule_name.strip():
            raise VoyageStoreError("rule_name must be non-empty")
        checks = (
            ("depth_clip_sigma", self.depth_clip_sigma),
            ("max_grad_norm", self.max_grad_norm),
            ("base_learning_rate", self.base_learning_rate),
            ("max_swell_m", self.max_swell_m),
            ("drift_alert_threshold", self.drift_alert_threshold),
            ("score_temperature", self.score_temperature),
        )
        for name, val in checks:
            if val <= 0.0 or not math.isfinite(val):
                raise VoyageStoreError(f"{name} must be positive and finite")
        if self.lr_decay < 0.0 or not math.isfinite(self.lr_decay):
            raise VoyageStoreError("lr_decay must be non-negative and finite")


@dataclass(frozen=True)
class StationCommitRecord:
    """Idempotent audit entry for a committed or retracted allocation batch."""

    batch_key: str
    rule_version: int
    watermark_ts: int
    active_count: int
    masked_count: int
    quarantined_count: int
    retracted_count: int
    status: str
    checkpoint_digest: str
    created_at_ms: int


@dataclass(frozen=True)
class SlotCheckpoint:
    """Version-scoped checkpoint preserving fixed-point aggregate and ranker weights."""

    rule_version: int
    step_count: int
    watermark_ts: int
    active_count: int
    weights_json: str
    aggregate_json: str
    checkpoint_digest: str
    updated_at_ms: int


@dataclass(frozen=True)
class CommitOutcome:
    """Result returned when attempting an idempotent batch commit."""

    batch_key: str
    rule_version: int
    idempotent_replay: bool
    checkpoint_digest: str
    retracted_ids: tuple[str, ...]


@dataclass(frozen=True)
class RollbackResult:
    """Outcome of a version switch or rollback transaction."""

    previous_version: int
    active_rule: VoyageRuleVersion
    restored_checkpoint: SlotCheckpoint | None
    invalidated_stale_batches: int
