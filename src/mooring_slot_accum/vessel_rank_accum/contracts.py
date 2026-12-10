"""Data contracts for vessel-station ranking weights and micro-batch gradients."""

from __future__ import annotations

from dataclasses import dataclass


class GradientVersionMismatchError(ValueError):
    """Raised when micro-batch gradients or features violate active rule-version isolation."""


@dataclass(frozen=True)
class RankWeights:
    """Linear ranking parameter vector for vessel-to-station assignment."""

    depth_w: float = -0.35
    drag_w: float = -0.30
    transit_w: float = -0.25
    bias_w: float = 0.15

    def as_dict(self) -> dict[str, float]:
        return {
            "depth_w": self.depth_w,
            "drag_w": self.drag_w,
            "transit_w": self.transit_w,
            "bias_w": self.bias_w,
        }


@dataclass(frozen=True)
class GradientShardBuffer:
    """Exact 10**9 scaled-integer gradient buffer safe for multi-shard merge."""

    rule_version: int
    active_samples: int
    masked_skipped: int
    grad_depth_q: int
    grad_drag_q: int
    grad_transit_q: int
    grad_bias_q: int


@dataclass(frozen=True)
class RankScoreCard:
    """Per-candidate raw ranking logit and bounded probability estimate."""

    commit_id: str
    station_id: str
    vessel_id: str
    slot_id: str
    sector_id: str
    rule_version: int
    raw_logit: float
    match_prob: float
    swell_height_m: float
    mask_active: bool
    mask_reason: str


@dataclass(frozen=True)
class RankStepSummary:
    """Diagnostics emitted when an accumulated micro-batch gradient step is applied."""

    rule_version: int
    step_count: int
    samples_applied: int
    masked_skipped: int
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    effective_lr: float
    weights: RankWeights
    discarded_stale_samples: int = 0
