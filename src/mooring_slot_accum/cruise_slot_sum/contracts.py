"""Contracts and exact 10**9 fixed-point utilities for cruise slot reduction."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import math

FIXED_SCALE: int = 10**9
_SCALE_DEC: Decimal = Decimal(FIXED_SCALE)
_SCALE_SQ_DEC: Decimal = Decimal(FIXED_SCALE * FIXED_SCALE)


class ShardVersionMismatchError(ValueError):
    """Raised when attempting to merge or apply features from a mismatched rule version."""


def quantize_fixed(value: float) -> int:
    """Convert a finite float to an exact 10**9 scaled integer."""
    if not math.isfinite(value):
        raise ValueError(f"cannot quantize non-finite value: {value}")
    scaled = Decimal(repr(value)) * _SCALE_DEC
    return int(scaled.to_integral_value(rounding=ROUND_HALF_EVEN))


def dequantize_fixed(scaled_int: int) -> float:
    """Convert a 10**9 scaled integer back to a Python float."""
    return float(Decimal(scaled_int) / _SCALE_DEC)


@dataclass(frozen=True)
class SlotContribution:
    """Exact integer contribution of one active candidate for reversible retraction."""

    commit_id: str
    depth_q: int
    drag_q: int
    transit_q: int
    priority_q: int
    composite_q: int
    composite_sq_q2: int


@dataclass(frozen=True)
class SlotShardAggregate:
    """Order-invariant exact scaled-integer aggregate for a shard or full stream."""

    rule_version: int
    shard_id: str
    active_count: int
    masked_ignored_count: int
    sum_depth_q: int
    sum_drag_q: int
    sum_transit_q: int
    sum_priority_q: int
    sum_composite_q: int
    sum_composite_sq_q2: int
    drift_attenuation_q: int = FIXED_SCALE  # Phase-2 hook: adaptive shard downweighting

    @property
    def mean_depth(self) -> float:
        if self.active_count <= 0:
            return 0.0
        return float(Decimal(self.sum_depth_q) / (Decimal(self.active_count) * _SCALE_DEC))

    @property
    def mean_drag(self) -> float:
        if self.active_count <= 0:
            return 0.0
        return float(Decimal(self.sum_drag_q) / (Decimal(self.active_count) * _SCALE_DEC))

    @property
    def mean_transit(self) -> float:
        if self.active_count <= 0:
            return 0.0
        return float(Decimal(self.sum_transit_q) / (Decimal(self.active_count) * _SCALE_DEC))

    @property
    def mean_composite(self) -> float:
        if self.active_count <= 0:
            return 0.0
        return float(Decimal(self.sum_composite_q) / (Decimal(self.active_count) * _SCALE_DEC))

    @property
    def variance_composite(self) -> float:
        """Exact cancellation-free population variance from arbitrary-precision integers."""
        if self.active_count <= 0:
            return 0.0
        n = self.active_count
        numerator = n * self.sum_composite_sq_q2 - self.sum_composite_q * self.sum_composite_q
        if numerator <= 0:
            return 0.0
        denom = Decimal(n * n) * _SCALE_SQ_DEC
        return float(Decimal(numerator) / denom)

    @property
    def digest(self) -> str:
        """Content-addressed digest of exact active integer accumulators (mask-invariant)."""
        payload = (
            f"v{self.rule_version}|n={self.active_count}|"
            f"d={self.sum_depth_q}|g={self.sum_drag_q}|t={self.sum_transit_q}|"
            f"p={self.sum_priority_q}|c={self.sum_composite_q}|c2={self.sum_composite_sq_q2}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
