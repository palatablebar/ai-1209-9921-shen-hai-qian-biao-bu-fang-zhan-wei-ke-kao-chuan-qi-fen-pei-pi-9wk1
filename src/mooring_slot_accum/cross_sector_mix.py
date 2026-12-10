"""Cross-sector same-vessel mixed scheduling decision with auditable rationale.

When one research vessel holds slots in several ocean sectors, chaining the
cross-sector legs into a single tour can absorb the empty positioning
(``空驶``) that two independent sector voyages would otherwise require.  The
same chain, however, may not leave enough time to reach the next deployment
window.  This module makes that trade-off deterministic and returns both the
decision and the quantitative basis used to reach it.

The planner is a pure, standard-library component: it never mutates candidates
and has no dependency on the numerical pipeline, so it can be invoked from the
allocation HTTP interface, the CLI, or the split-batch coordinator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable, Mapping, Sequence

from mooring_slot_accum.buoy_station_intake.contracts import (
    NormalizedCandidate,
    StationSlotCandidate,
    ZoneStatus,
)

MIX_DECISION_MIX = "MIX"
MIX_DECISION_SEPARATE = "SEPARATE"
MIX_DECISION_NO_CROSS_SECTOR = "NO_CROSS_SECTOR"
MIX_DECISION_DISABLED = "DISABLED"

PLAN_MIX = "MIX_RECOMMENDED"
PLAN_SEPARATE_WINDOW = "KEEP_SEPARATE_WINDOW_RISK"
PLAN_SEPARATE_LOW_SAVING = "KEEP_SEPARATE_LOW_SAVING"
PLAN_SINGLE_SECTOR = "SINGLE_SECTOR"
PLAN_DISABLED = "MIX_DISABLED"


@dataclass(frozen=True)
class CrossSectorMixPolicy:
    """Thresholds and transit estimates for the cross-sector mix decision."""

    enabled: bool = True
    #: Minimum total saved empty-sailing hours required to recommend mixing.
    min_saved_deadhead_hours: float = 2.0
    #: Safety slack required before each chained deployment window.
    min_window_slack_hours: float = 1.0
    #: Fixed on-station deployment service duration between chained windows.
    deployment_service_hours: float = 2.0
    #: Default direct reposition hours between two different sectors.
    default_cross_sector_hours: float = 12.0
    #: Default one-way home-port <-> sector positioning hours.
    default_home_leg_hours: float = 16.0
    #: Optional pair overrides keyed as ``"SECTOR_A|SECTOR_B"`` (order independent).
    cross_sector_hours: Mapping[str, float] = field(default_factory=dict)
    #: Optional per-sector home-leg overrides.
    home_sector_hours: Mapping[str, float] = field(default_factory=dict)
    #: When True, slots exceeding the active rule swell limit veto the mix plan.
    block_on_swell: bool = False

    def validate(self) -> None:
        for name, value in (
            ("min_saved_deadhead_hours", self.min_saved_deadhead_hours),
            ("min_window_slack_hours", self.min_window_slack_hours),
            ("deployment_service_hours", self.deployment_service_hours),
            ("default_cross_sector_hours", self.default_cross_sector_hours),
            ("default_home_leg_hours", self.default_home_leg_hours),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"mix policy {name} must be finite and non-negative")
        for key, value in (*self.cross_sector_hours.items(), *self.home_sector_hours.items()):
            if not isinstance(key, str) or not key or not math.isfinite(value) or value < 0.0:
                raise ValueError("mix policy transit matrix entries must be non-negative numbers")

    def cross_hours(self, sector_a: str, sector_b: str) -> float:
        if sector_a == sector_b:
            return 0.0
        for key in (f"{sector_a}|{sector_b}", f"{sector_b}|{sector_a}"):
            if key in self.cross_sector_hours:
                return float(self.cross_sector_hours[key])
        return float(self.default_cross_sector_hours)

    def home_leg_hours(self, sector: str) -> float:
        if sector in self.home_sector_hours:
            return float(self.home_sector_hours[sector])
        return float(self.default_home_leg_hours)


@dataclass(frozen=True)
class MixConnection:
    """One ordered cross-sector chain connection between two slots."""

    from_slot_id: str
    to_slot_id: str
    from_sector: str
    to_sector: str
    window_gap_hours: float
    reposition_hours: float
    required_gap_hours: float
    min_slack_hours: float
    feasible: bool
    saved_deadhead_hours: float
    reason_codes: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "from_slot_id": self.from_slot_id,
            "to_slot_id": self.to_slot_id,
            "from_sector": self.from_sector,
            "to_sector": self.to_sector,
            "window_gap_hours": round(self.window_gap_hours, 6),
            "reposition_hours": round(self.reposition_hours, 6),
            "required_gap_hours": round(self.required_gap_hours, 6),
            "min_slack_hours": round(self.min_slack_hours, 6),
            "feasible": self.feasible,
            "saved_deadhead_hours": round(self.saved_deadhead_hours, 6),
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class VesselMixPlan:
    """Mix decision and quantitative basis for one vessel's cross-sector slots."""

    vessel_id: str
    sectors: tuple[str, ...]
    slot_ids: tuple[str, ...]
    ordered_slot_ids: tuple[str, ...]
    connections: tuple[MixConnection, ...]
    saved_deadhead_hours: float
    min_window_slack_hours: float
    window_feasible: bool
    swell_blocked_slot_ids: tuple[str, ...]
    excluded_slot_ids: tuple[str, ...]
    should_mix: bool
    decision_code: str
    reasons: tuple[str, ...]
    reason_codes: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "vessel_id": self.vessel_id,
            "sectors": list(self.sectors),
            "slot_ids": list(self.slot_ids),
            "ordered_slot_ids": list(self.ordered_slot_ids),
            "connections": [c.as_dict() for c in self.connections],
            "saved_deadhead_hours": round(self.saved_deadhead_hours, 6),
            "min_window_slack_hours": round(self.min_window_slack_hours, 6),
            "window_feasible": self.window_feasible,
            "swell_blocked_slot_ids": list(self.swell_blocked_slot_ids),
            "excluded_slot_ids": list(self.excluded_slot_ids),
            "should_mix": self.should_mix,
            "decision_code": self.decision_code,
            "reasons": list(self.reasons),
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class CrossSectorMixDecision:
    """Batch-level cross-sector mix verdict with per-vessel evidence."""

    decision: str
    should_mix: bool
    enabled: bool
    vessel_plans: tuple[VesselMixPlan, ...]
    mixable_vessel_ids: tuple[str, ...]
    blocked_vessel_ids: tuple[str, ...]
    total_saved_deadhead_hours: float
    cross_sector_vessel_count: int
    reasons: tuple[str, ...]
    reason_codes: tuple[str, ...]
    policy: CrossSectorMixPolicy

    def as_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "should_mix": self.should_mix,
            "enabled": self.enabled,
            "cross_sector_vessel_count": self.cross_sector_vessel_count,
            "mixable_vessel_ids": list(self.mixable_vessel_ids),
            "blocked_vessel_ids": list(self.blocked_vessel_ids),
            "total_saved_deadhead_hours": round(self.total_saved_deadhead_hours, 6),
            "vessel_plans": [p.as_dict() for p in self.vessel_plans],
            "reasons": list(self.reasons),
            "reason_codes": list(self.reason_codes),
            "basis": {
                "min_saved_deadhead_hours": self.policy.min_saved_deadhead_hours,
                "min_window_slack_hours": self.policy.min_window_slack_hours,
                "deployment_service_hours": self.policy.deployment_service_hours,
                "default_cross_sector_hours": self.policy.default_cross_sector_hours,
                "default_home_leg_hours": self.policy.default_home_leg_hours,
                "cross_sector_hours": dict(self.policy.cross_sector_hours),
                "home_sector_hours": dict(self.policy.home_sector_hours),
            },
        }


def _slot_field(slot: Any, name: str, default: Any = None) -> Any:
    if isinstance(slot, Mapping):
        return slot.get(name, default)
    return getattr(slot, name, default)


def _coerce_slot(slot: Any) -> dict[str, Any] | None:
    """Normalize a candidate/normalized/mapping record into planner fields."""
    if isinstance(slot, (StationSlotCandidate, NormalizedCandidate)):
        zone = getattr(slot, "zone_status", ZoneStatus.OPEN.value)
        zone_value = zone.value if isinstance(zone, ZoneStatus) else str(zone)
        mask_active = getattr(slot, "mask_active", True)
        return {
            "station_id": str(slot.station_id),
            "vessel_id": str(slot.vessel_id),
            "slot_id": str(slot.slot_id),
            "sector_id": str(slot.sector_id),
            "event_ts": int(slot.event_ts),
            "seq_no": int(getattr(slot, "seq_no", 0) or 0),
            "transit_hours": float(slot.transit_hours),
            "swell_height_m": float(getattr(slot, "swell_height_m", 0.0) or 0.0),
            "zone_status": zone_value.strip().upper(),
            "mask_active": bool(mask_active),
        }
    if isinstance(slot, Mapping):
        vessel = slot.get("vessel_id")
        sector = slot.get("sector_id")
        slot_id = slot.get("slot_id")
        if not vessel or not sector or not slot_id:
            return None
        return {
            "station_id": str(slot.get("station_id", slot_id)),
            "vessel_id": str(vessel),
            "slot_id": str(slot_id),
            "sector_id": str(sector),
            "event_ts": int(slot.get("event_ts", 0)),
            "seq_no": int(slot.get("seq_no", 0) or 0),
            "transit_hours": float(slot.get("transit_hours", 0.0)),
            "swell_height_m": float(slot.get("swell_height_m", 0.0) or 0.0),
            "zone_status": str(slot.get("zone_status", ZoneStatus.OPEN.value)).strip().upper(),
            "mask_active": bool(slot.get("mask_active", True)),
        }
    return None


class CrossSectorMixPlanner:
    """Decide whether same-vessel cross-sector slots should be chained."""

    def __init__(self, policy: CrossSectorMixPolicy | None = None) -> None:
        self._policy = policy or CrossSectorMixPolicy()
        self._policy.validate()

    @property
    def policy(self) -> CrossSectorMixPolicy:
        return self._policy

    def evaluate(
        self,
        candidates: Iterable[Any],
        *,
        now_ts: int | None = None,
        max_swell_m: float | None = None,
    ) -> CrossSectorMixDecision:
        """Evaluate all candidate slots and return the batch mix verdict."""
        _ = now_ts  # window gaps are derived from slot event timestamps
        policy = self._policy
        if not policy.enabled:
            return CrossSectorMixDecision(
                decision=MIX_DECISION_DISABLED,
                should_mix=False,
                enabled=False,
                vessel_plans=(),
                mixable_vessel_ids=(),
                blocked_vessel_ids=(),
                total_saved_deadhead_hours=0.0,
                cross_sector_vessel_count=0,
                reasons=("跨区混排策略未启用（enabled=false），保持原排期。",),
                reason_codes=("MIX_DISABLED",),
                policy=policy,
            )

        groups: dict[str, list[dict[str, Any]]] = {}
        for raw in candidates:
            slot = _coerce_slot(raw)
            if slot is None:
                continue
            groups.setdefault(slot["vessel_id"], []).append(slot)

        plans: list[VesselMixPlan] = []
        for vessel_id in sorted(groups):
            plans.append(self._plan_vessel(vessel_id, groups[vessel_id], max_swell_m))

        cross_plans = [p for p in plans if p.decision_code != PLAN_SINGLE_SECTOR]
        mixable = tuple(p.vessel_id for p in cross_plans if p.should_mix)
        blocked = tuple(p.vessel_id for p in cross_plans if not p.should_mix)
        total_saved = sum(p.saved_deadhead_hours for p in cross_plans if p.should_mix)

        reasons: list[str] = []
        codes: list[str] = []
        for plan in cross_plans:
            reasons.extend(plan.reasons)
            codes.extend(plan.reason_codes)

        if not cross_plans:
            decision = MIX_DECISION_NO_CROSS_SECTOR
            should_mix = False
            reasons.append("所有候选槽位均属于同一海域，不存在跨区混排机会。")
            codes.append("NO_CROSS_SECTOR")
        elif mixable and not blocked:
            decision = MIX_DECISION_MIX
            should_mix = True
            reasons.append(
                f"全部 {len(cross_plans)} 艘跨区船舶的串联窗口与空驶节省均满足阈值，"
                f"建议跨区混排，预计合计节省空驶 {total_saved:.1f} 小时。"
            )
            codes.append("BATCH_MIX_ALL_FEASIBLE")
        elif mixable:
            decision = MIX_DECISION_SEPARATE
            should_mix = False
            reasons.append(
                f"{len(mixable)} 艘船舶可安全混排（{', '.join(mixable)}），"
                f"{len(blocked)} 艘存在窗口/收益风险（{', '.join(blocked)}）；"
                "整批接口保守判定为不混排，可按 vessel_plans 对安全子集单独混排。"
            )
            codes.append("BATCH_MIX_PARTIAL_RISK")
        else:
            decision = MIX_DECISION_SEPARATE
            should_mix = False
            reasons.append(
                f"{len(cross_plans)} 艘跨区船舶均不满足混排条件，维持分区分批排期。"
            )
            codes.append("BATCH_SEPARATE")

        return CrossSectorMixDecision(
            decision=decision,
            should_mix=should_mix,
            enabled=True,
            vessel_plans=tuple(plans),
            mixable_vessel_ids=mixable,
            blocked_vessel_ids=blocked,
            total_saved_deadhead_hours=total_saved,
            cross_sector_vessel_count=len(cross_plans),
            reasons=tuple(reasons),
            reason_codes=tuple(dict.fromkeys(codes)),
            policy=policy,
        )

    def _plan_vessel(
        self,
        vessel_id: str,
        slots: list[dict[str, Any]],
        max_swell_m: float | None,
    ) -> VesselMixPlan:
        policy = self._policy
        excluded: list[str] = []
        operational: list[dict[str, Any]] = []
        swell_blocked: list[str] = []
        for slot in slots:
            if slot["zone_status"] != ZoneStatus.OPEN.value or not slot["mask_active"]:
                excluded.append(slot["slot_id"])
                continue
            if not math.isfinite(slot["transit_hours"]) or slot["transit_hours"] < 0:
                excluded.append(slot["slot_id"])
                continue
            if max_swell_m is not None and slot["swell_height_m"] > float(max_swell_m):
                swell_blocked.append(slot["slot_id"])
                if policy.block_on_swell:
                    excluded.append(slot["slot_id"])
                    continue
            operational.append(slot)

        operational.sort(key=lambda s: (s["event_ts"], s["seq_no"], s["slot_id"]))
        sectors = tuple(dict.fromkeys(s["sector_id"] for s in operational))
        all_slot_ids = tuple(s["slot_id"] for s in slots)
        ordered_ids = tuple(s["slot_id"] for s in operational)

        if len(sectors) < 2:
            return VesselMixPlan(
                vessel_id=vessel_id,
                sectors=sectors or tuple(sorted({s["sector_id"] for s in slots})),
                slot_ids=all_slot_ids,
                ordered_slot_ids=ordered_ids,
                connections=(),
                saved_deadhead_hours=0.0,
                min_window_slack_hours=policy.min_window_slack_hours,
                window_feasible=True,
                swell_blocked_slot_ids=tuple(swell_blocked),
                excluded_slot_ids=tuple(dict.fromkeys(excluded)),
                should_mix=False,
                decision_code=PLAN_SINGLE_SECTOR,
                reasons=(f"船舶 {vessel_id} 的有效槽位均位于 {sectors or '单一海域'}，无需跨区混排。",),
                reason_codes=("SINGLE_SECTOR",),
            )

        connections: list[MixConnection] = []
        total_saving = 0.0
        worst_slack = math.inf
        window_feasible = True
        reason_texts: list[str] = []
        reason_codes: list[str] = []

        for prev, nxt in zip(operational, operational[1:]):
            if prev["sector_id"] == nxt["sector_id"]:
                continue
            gap_h = max(0.0, (nxt["event_ts"] - prev["event_ts"]) / 3600.0)
            reposition_h = policy.cross_hours(prev["sector_id"], nxt["sector_id"])
            required_gap = (
                policy.deployment_service_hours
                + reposition_h
                + policy.min_window_slack_hours
            )
            slack = gap_h - policy.deployment_service_hours - reposition_h
            worst_slack = min(worst_slack, slack)
            feasible = gap_h + 1e-9 >= required_gap
            home_pair = policy.home_leg_hours(prev["sector_id"]) + policy.home_leg_hours(
                nxt["sector_id"]
            )
            saving = home_pair - reposition_h
            total_saving += saving
            codes = ["CROSS_SECTOR_CONNECTION"]
            if feasible:
                codes.append("WINDOW_FEASIBLE")
                reason_texts.append(
                    f"{vessel_id} 串联 {prev['sector_id']}→{nxt['sector_id']}（{prev['slot_id']}→{nxt['slot_id']}）："
                    f"窗口间隔 {gap_h:.1f}h ≥ 所需 {required_gap:.1f}h"
                    f"（作业 {policy.deployment_service_hours:.1f}h+转场 {reposition_h:.1f}h+余量 {policy.min_window_slack_hours:.1f}h），"
                    f"该连接可吸收空驶约 {saving:.1f}h。"
                )
            else:
                window_feasible = False
                codes.append("WINDOW_MISS_RISK")
                reason_texts.append(
                    f"{vessel_id} 跨区串联 {prev['sector_id']}→{nxt['sector_id']} 将错过布放窗口"
                    f"（{nxt['slot_id']}）：间隔 {gap_h:.1f}h < 所需 {required_gap:.1f}h，"
                    f"缺口 {required_gap - gap_h:.1f}h；转场 {reposition_h:.1f}h。"
                )
            if saving >= policy.min_saved_deadhead_hours:
                codes.append("SAVING_MEETS_THRESHOLD")
            else:
                codes.append("SAVING_BELOW_THRESHOLD")
            reason_codes.extend(codes)
            connections.append(
                MixConnection(
                    from_slot_id=prev["slot_id"],
                    to_slot_id=nxt["slot_id"],
                    from_sector=prev["sector_id"],
                    to_sector=nxt["sector_id"],
                    window_gap_hours=gap_h,
                    reposition_hours=reposition_h,
                    required_gap_hours=required_gap,
                    min_slack_hours=slack,
                    feasible=feasible,
                    saved_deadhead_hours=saving,
                    reason_codes=tuple(codes),
                )
            )

        saving_ok = total_saving >= policy.min_saved_deadhead_hours
        swell_ok = not swell_blocked or not policy.block_on_swell
        should_mix = window_feasible and saving_ok and swell_ok
        if should_mix:
            code = PLAN_MIX
            reason_texts.append(
                f"{vessel_id} 跨区混排成立：预计节省空驶 {total_saving:.1f}h "
                f"≥ 阈值 {policy.min_saved_deadhead_hours:.1f}h，最小窗口余量 "
                f"{worst_slack:.1f}h ≥ {policy.min_window_slack_hours:.1f}h。"
            )
            reason_codes.append("PLAN_MIX_RECOMMENDED")
        elif not window_feasible:
            code = PLAN_SEPARATE_WINDOW
            reason_texts.append(
                f"{vessel_id} 因布放窗口风险否决跨区混排，保持分区独立排期以保证窗口。"
            )
            reason_codes.append("PLAN_KEEP_SEPARATE_WINDOW_RISK")
        elif not saving_ok:
            code = PLAN_SEPARATE_LOW_SAVING
            reason_texts.append(
                f"{vessel_id} 窗口可行但预计节省空驶 {total_saving:.1f}h 低于阈值 "
                f"{policy.min_saved_deadhead_hours:.1f}h，混排收益不足，保持分排。"
            )
            reason_codes.append("PLAN_KEEP_SEPARATE_LOW_SAVING")
        else:
            code = PLAN_SEPARATE_WINDOW
            reason_texts.append(f"{vessel_id} 受海况门槛限制，不执行跨区混排。")
            reason_codes.append("PLAN_KEEP_SEPARATE_SWELL_RISK")

        if swell_blocked:
            reason_texts.append(
                f"{vessel_id} 存在超涌浪警戒线槽位 {', '.join(swell_blocked)}，"
                "由涌浪围栏隔离，混排决策不改变其零权重状态。"
            )
            reason_codes.append("SWELL_SLOT_PRESENT")

        return VesselMixPlan(
            vessel_id=vessel_id,
            sectors=sectors,
            slot_ids=all_slot_ids,
            ordered_slot_ids=ordered_ids,
            connections=tuple(connections),
            saved_deadhead_hours=total_saving,
            min_window_slack_hours=worst_slack if math.isfinite(worst_slack) else 0.0,
            window_feasible=window_feasible,
            swell_blocked_slot_ids=tuple(swell_blocked),
            excluded_slot_ids=tuple(dict.fromkeys(excluded)),
            should_mix=should_mix,
            decision_code=code,
            reasons=tuple(reason_texts),
            reason_codes=tuple(dict.fromkeys(reason_codes)),
        )


def evaluate_cross_sector_mix(
    candidates: Iterable[Any],
    policy: CrossSectorMixPolicy | Mapping[str, Any] | None = None,
    *,
    now_ts: int | None = None,
    max_swell_m: float | None = None,
) -> CrossSectorMixDecision:
    """Convenience functional entry point for the cross-sector mix planner."""
    if isinstance(policy, Mapping):
        allowed = {f for f in CrossSectorMixPolicy.__dataclass_fields__}
        policy_obj = CrossSectorMixPolicy(
            **{k: v for k, v in policy.items() if k in allowed}
        )
    else:
        policy_obj = policy
    return CrossSectorMixPlanner(policy_obj).evaluate(
        candidates, now_ts=now_ts, max_swell_m=max_swell_m
    )


def rank_order_from_weights(
    weights: Sequence[Any],
    *,
    sector_id: str | None = None,
    id_field: str = "station_id",
) -> tuple[str, ...]:
    """Return slot ids ordered by effective normalized weight (descending).

    Masked/quarantined slots carry zero weight and are excluded from the
    effective ranking; ties break by commit id for determinism.  ``id_field``
    selects ``"station_id"`` (default) or ``"commit_id"``.
    """
    if id_field not in ("station_id", "commit_id", "slot_id", "vessel_id"):
        raise ValueError(f"unsupported id_field: {id_field}")
    rows = [
        w
        for w in weights
        if getattr(w, "status", None) is not None
        and getattr(w.status, "value", w.status) == "ELIGIBLE"
        and (sector_id is None or getattr(w, "sector_id", None) == sector_id)
    ]
    rows.sort(key=lambda w: (-float(w.normalized_weight), str(w.commit_id)))
    return tuple(str(getattr(w, id_field)) for w in rows)


# Descriptive aliases for callers/tests that name the decision service differently.
CrossSectorMixService = CrossSectorMixPlanner
decide_cross_sector_mix = evaluate_cross_sector_mix
plan_cross_sector_mix = evaluate_cross_sector_mix
