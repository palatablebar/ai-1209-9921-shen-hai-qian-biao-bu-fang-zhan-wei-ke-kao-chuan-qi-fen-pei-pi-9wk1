"""Exact scaled-integer gradient accumulator with norm clipping and version isolation."""

from __future__ import annotations

from decimal import Decimal
import json
import math
from typing import Iterable, Sequence

from mooring_slot_accum.bathymetry_scaler.contracts import ScaledStationFeature
from mooring_slot_accum.cruise_slot_sum.contracts import (
    FIXED_SCALE,
    SlotShardAggregate,
    quantize_fixed,
)
from mooring_slot_accum.vessel_rank_accum.contracts import (
    GradientShardBuffer,
    GradientVersionMismatchError,
    RankScoreCard,
    RankStepSummary,
    RankWeights,
)
from mooring_slot_accum.voyage_ver_db.contracts import VoyageRuleVersion

_SCALE_DEC = Decimal(FIXED_SCALE)


def _stable_sigmoid(logit: float) -> float:
    """Overflow-safe logistic function for extreme positive or negative logits."""
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(logit, 700.0)))
    z = math.exp(max(logit, -700.0))
    return z / (1.0 + z)


def merge_gradient_buffers(buffers: Sequence[GradientShardBuffer]) -> GradientShardBuffer:
    """Associatively merge scaled-integer gradient buffers across shards."""
    if not buffers:
        raise ValueError("cannot merge empty gradient buffer sequence")
    version = buffers[0].rule_version
    for buf in buffers[1:]:
        if buf.rule_version != version:
            raise GradientVersionMismatchError(
                f"cannot merge gradient shard v{buf.rule_version} into v{version}"
            )
    return GradientShardBuffer(
        rule_version=version,
        active_samples=sum(b.active_samples for b in buffers),
        masked_skipped=sum(b.masked_skipped for b in buffers),
        grad_depth_q=sum(b.grad_depth_q for b in buffers),
        grad_drag_q=sum(b.grad_drag_q for b in buffers),
        grad_transit_q=sum(b.grad_transit_q for b in buffers),
        grad_bias_q=sum(b.grad_bias_q for b in buffers),
    )


class VesselRankAccumulator:
    """Micro-batch ranking gradient accumulator with L2 clipping and rule-version isolation."""

    def __init__(
        self,
        active_rule: VoyageRuleVersion,
        initial_weights: RankWeights | None = None,
        initial_step_count: int = 0,
    ) -> None:
        self._rule = active_rule
        self._weights = initial_weights or RankWeights()
        self._step_count = max(0, int(initial_step_count))
        self._last_discarded_stale = 0
        self._clear_pending()

    @property
    def rule_version(self) -> int:
        return self._rule.version

    @property
    def weights(self) -> RankWeights:
        return self._weights

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def pending_samples(self) -> int:
        return self._pending_samples

    def _clear_pending(self) -> None:
        self._pending_samples = self._pending_masked = 0
        self._grad_depth_q = self._grad_drag_q = self._grad_transit_q = self._grad_bias_q = 0

    def _raw_logit(self, feat: ScaledStationFeature) -> float:
        linear = (
            self._weights.depth_w * feat.depth_z
            + self._weights.drag_w * feat.drag_z
            + self._weights.transit_w * feat.transit_z
            + self._weights.bias_w
            + 0.5 * feat.priority_label
        )
        return linear / self._rule.score_temperature

    def score_candidates(
        self,
        features: Iterable[ScaledStationFeature],
        aggregate_hint: SlotShardAggregate | None = None,
    ) -> tuple[RankScoreCard, ...]:
        """Compute deterministic ranking logits aligned with active rule version."""
        if aggregate_hint is not None and aggregate_hint.rule_version != self._rule.version:
            raise GradientVersionMismatchError(
                f"aggregate rule v{aggregate_hint.rule_version} != active v{self._rule.version}"
            )
        cards: list[RankScoreCard] = []
        for feat in features:
            if feat.rule_version != self._rule.version:
                raise GradientVersionMismatchError(
                    f"feature rule v{feat.rule_version} != active v{self._rule.version}"
                )
            if not feat.mask_active:
                cards.append(
                    RankScoreCard(
                        feat.commit_id, feat.station_id, feat.vessel_id, feat.slot_id,
                        feat.sector_id, self._rule.version, 0.0, 0.0, 0.0, False, feat.mask_reason,
                    )
                )
                continue
            logit = self._raw_logit(feat)
            cards.append(
                RankScoreCard(
                    feat.commit_id, feat.station_id, feat.vessel_id, feat.slot_id,
                    feat.sector_id, self._rule.version, logit, _stable_sigmoid(logit),
                    feat.swell_height_m, True, feat.mask_reason,
                )
            )
        return tuple(cards)

    def accumulate_microbatch(
        self, features: Iterable[ScaledStationFeature]
    ) -> GradientShardBuffer:
        """Accumulate per-item gradients in exact 10**9 integers without mutating weights."""
        for feat in features:
            if feat.rule_version != self._rule.version:
                raise GradientVersionMismatchError(
                    f"feature rule v{feat.rule_version} != active v{self._rule.version}"
                )
            if not feat.mask_active:
                self._pending_masked += 1
                continue
            err = (_stable_sigmoid(self._raw_logit(feat)) - feat.priority_label) / self._rule.score_temperature
            self._grad_depth_q += quantize_fixed(err * feat.depth_z)
            self._grad_drag_q += quantize_fixed(err * feat.drag_z)
            self._grad_transit_q += quantize_fixed(err * feat.transit_z)
            self._grad_bias_q += quantize_fixed(err)
            self._pending_samples += 1
        return self.export_buffer()

    def export_buffer(self) -> GradientShardBuffer:
        return GradientShardBuffer(
            self._rule.version, self._pending_samples, self._pending_masked,
            self._grad_depth_q, self._grad_drag_q, self._grad_transit_q, self._grad_bias_q,
        )

    def import_buffer(self, buffer: GradientShardBuffer) -> None:
        """Merge an external shard gradient buffer with strict rule-version check."""
        if buffer.rule_version != self._rule.version:
            raise GradientVersionMismatchError(
                f"buffer rule v{buffer.rule_version} != active v{self._rule.version}"
            )
        self._pending_samples += buffer.active_samples
        self._pending_masked += buffer.masked_skipped
        self._grad_depth_q += buffer.grad_depth_q
        self._grad_drag_q += buffer.grad_drag_q
        self._grad_transit_q += buffer.grad_transit_q
        self._grad_bias_q += buffer.grad_bias_q

    def apply_accumulated_step(self) -> RankStepSummary:
        """Apply clipped average gradient using step-indexed learning rate decay."""
        lr = self._rule.base_learning_rate / (1.0 + self._rule.lr_decay * self._step_count)
        if self._pending_samples <= 0:
            summary = RankStepSummary(
                self._rule.version, self._step_count, 0, self._pending_masked,
                0.0, 0.0, False, lr, self._weights, self._last_discarded_stale,
            )
            self._pending_masked = self._last_discarded_stale = 0
            return summary

        denom = Decimal(self._pending_samples) * _SCALE_DEC
        grads = [
            float(Decimal(q) / denom)
            for q in (self._grad_depth_q, self._grad_drag_q, self._grad_transit_q, self._grad_bias_q)
        ]
        raw_norm = math.sqrt(sum(g * g for g in grads))
        was_clipped = raw_norm > self._rule.max_grad_norm and raw_norm > 0.0
        scale = (self._rule.max_grad_norm / raw_norm) if was_clipped else 1.0
        clipped = [g * scale for g in grads]
        self._weights = RankWeights(
            depth_w=self._weights.depth_w - lr * clipped[0],
            drag_w=self._weights.drag_w - lr * clipped[1],
            transit_w=self._weights.transit_w - lr * clipped[2],
            bias_w=self._weights.bias_w - lr * clipped[3],
        )
        self._step_count += 1
        applied, masked, discarded = self._pending_samples, self._pending_masked, self._last_discarded_stale
        self._clear_pending()
        self._last_discarded_stale = 0
        return RankStepSummary(
            self._rule.version, self._step_count, applied, masked,
            raw_norm, raw_norm * scale, was_clipped, lr, self._weights, discarded,
        )

    def switch_rule(
        self,
        new_rule: VoyageRuleVersion,
        checkpoint_weights_json: str | None = None,
        checkpoint_step_count: int = 0,
    ) -> int:
        """Isolate and flush any stale unapplied micro-batch gradients on rule switch."""
        new_rule.validate()
        discarded = self._pending_samples
        self._clear_pending()
        self._rule = new_rule
        self._last_discarded_stale = discarded
        if checkpoint_weights_json:
            p = json.loads(checkpoint_weights_json)
            self._weights = RankWeights(
                float(p["depth_w"]), float(p["drag_w"]), float(p["transit_w"]), float(p["bias_w"])
            )
            self._step_count = max(0, int(checkpoint_step_count))
        else:
            self._weights = RankWeights()
            self._step_count = 0
        return discarded

    def to_weights_json(self) -> str:
        return json.dumps(self._weights.as_dict(), sort_keys=True)
