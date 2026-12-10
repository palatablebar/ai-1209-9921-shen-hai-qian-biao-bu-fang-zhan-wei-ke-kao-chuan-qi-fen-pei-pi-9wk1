"""Causal watermark filtering, zone masking, and canonical ordering service."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Iterable, Mapping

from mooring_slot_accum.buoy_station_intake.contracts import (
    IntakeBatchResult,
    IntakePolicy,
    IntakeValidationError,
    NormalizedCandidate,
    StationSlotCandidate,
    ZoneStatus,
)

_REQUIRED_TEXT_FIELDS = ("station_id", "vessel_id", "slot_id", "sector_id")


def canonical_sort_key(
    candidate: StationSlotCandidate | NormalizedCandidate,
) -> tuple[str, str, str, int, int]:
    """Deterministic ordering key independent of upstream arrival or shard order."""
    return (
        candidate.station_id,
        candidate.vessel_id,
        candidate.slot_id,
        candidate.event_ts,
        candidate.seq_no,
    )


def parse_candidate_dict(payload: Mapping[str, Any]) -> StationSlotCandidate:
    """Validate and deserialize a JSON-compatible mapping into StationSlotCandidate."""
    for field_name in _REQUIRED_TEXT_FIELDS:
        raw_val = payload.get(field_name)
        if not isinstance(raw_val, str) or not raw_val.strip():
            raise IntakeValidationError(f"missing or empty required string field: {field_name}")

    try:
        event_ts = int(payload["event_ts"])
        seq_no = int(payload.get("seq_no", 0))
        bathymetry_m = float(payload["bathymetry_m"])
        current_drag = float(payload["current_drag"])
        transit_hours = float(payload["transit_hours"])
        swell_height_m = float(payload["swell_height_m"])
        priority_label = float(payload.get("priority_label", 0.5))
    except (KeyError, TypeError, ValueError) as exc:
        raise IntakeValidationError(f"invalid numeric field in candidate payload: {exc}") from exc

    zone_status = str(payload.get("zone_status", ZoneStatus.OPEN.value)).strip().upper()
    return StationSlotCandidate(
        station_id=payload["station_id"].strip(),
        vessel_id=payload["vessel_id"].strip(),
        slot_id=payload["slot_id"].strip(),
        sector_id=payload["sector_id"].strip(),
        event_ts=event_ts,
        seq_no=seq_no,
        bathymetry_m=bathymetry_m,
        current_drag=current_drag,
        transit_hours=transit_hours,
        swell_height_m=swell_height_m,
        priority_label=priority_label,
        zone_status=zone_status,
    )


def _resolve_zone_status(raw_status: str) -> ZoneStatus:
    normalized = raw_status.strip().upper()
    try:
        return ZoneStatus(normalized)
    except ValueError as exc:
        raise IntakeValidationError(f"unsupported zone_status: {raw_status}") from exc


def _evaluate_mask(
    candidate: StationSlotCandidate,
    zone_status: ZoneStatus,
    policy: IntakePolicy,
) -> tuple[bool, str]:
    """Determine whether a candidate is active or masked out with zero contribution."""
    if zone_status == ZoneStatus.PADDING_SLOT:
        return False, "PADDING_SLOT"
    if zone_status == ZoneStatus.NO_GO_ZONE:
        return False, "NO_GO_ZONE"
    if zone_status == ZoneStatus.MAINTENANCE_IDLE:
        return False, "MAINTENANCE_IDLE"

    numeric_fields = (
        ("bathymetry_m", candidate.bathymetry_m),
        ("current_drag", candidate.current_drag),
        ("transit_hours", candidate.transit_hours),
        ("swell_height_m", candidate.swell_height_m),
        ("priority_label", candidate.priority_label),
    )
    for name, val in numeric_fields:
        if not math.isfinite(val):
            return False, f"NON_FINITE_{name.upper()}"

    if not policy.allow_negative_bathymetry and candidate.bathymetry_m < 0.0:
        return False, "INVALID_BATHYMETRY"
    if candidate.transit_hours < 0.0 or candidate.transit_hours > policy.max_transit_hours:
        return False, "INVALID_TRANSIT_HOURS"
    if candidate.swell_height_m < 0.0:
        return False, "INVALID_SWELL_HEIGHT"
    return True, "ACTIVE"


def _sanitize_numeric(value: float) -> float:
    return value if math.isfinite(value) else 0.0


def _compute_batch_digest(
    watermark_ts: int,
    records: Iterable[NormalizedCandidate],
) -> str:
    hasher = hashlib.sha256()
    hasher.update(f"wm:{watermark_ts};".encode("utf-8"))
    for rec in records:
        if not rec.mask_active:
            continue
        row = (
            f"{rec.commit_id}:{rec.sector_id}:{rec.bathymetry_m:.9f}:"
            f"{rec.current_drag:.9f}:{rec.transit_hours:.9f}:"
            f"{rec.swell_height_m:.9f}:{rec.priority_label:.9f};"
        )
        hasher.update(row.encode("utf-8"))
    return hasher.hexdigest()[:16]


class BuoyStationIntakeService:
    """Ingests mooring slot candidates with causal watermark fencing and canonical ordering."""

    def __init__(self, policy: IntakePolicy) -> None:
        policy.validate()
        self._policy = policy

    @property
    def policy(self) -> IntakePolicy:
        return self._policy

    def advance_watermark(self, new_watermark_ts: int) -> None:
        """Advance the causal watermark monotonically."""
        if new_watermark_ts < self._policy.watermark_ts:
            raise IntakeValidationError(
                f"watermark cannot move backwards: {new_watermark_ts} < {self._policy.watermark_ts}"
            )
        self._policy = IntakePolicy(
            watermark_ts=new_watermark_ts,
            allow_negative_bathymetry=self._policy.allow_negative_bathymetry,
            max_transit_hours=self._policy.max_transit_hours,
            pack_alignment_width=self._policy.pack_alignment_width,
        )

    def ingest(
        self,
        candidates: Iterable[StationSlotCandidate],
        watermark_override: int | None = None,
    ) -> IntakeBatchResult:
        """Filter future-timestamp leakage, assign masks, deduplicate, and sort canonically."""
        watermark_ts = (
            self._policy.watermark_ts if watermark_override is None else watermark_override
        )
        if watermark_ts < 0:
            raise IntakeValidationError("watermark_ts must be non-negative")

        ordered_raw = sorted(candidates, key=canonical_sort_key)
        seen_ids: set[str] = set()
        normalized: list[NormalizedCandidate] = []
        future_blocked: list[str] = []
        active_count = 0
        masked_count = 0
        duplicate_dropped = 0

        for raw in ordered_raw:
            if not raw.station_id or not raw.vessel_id or not raw.slot_id or not raw.sector_id:
                raise IntakeValidationError("candidate identifiers must be non-empty")

            cid = raw.commit_id()
            if cid in seen_ids:
                duplicate_dropped += 1
                continue
            seen_ids.add(cid)

            zone_status = _resolve_zone_status(raw.zone_status)
            if raw.event_ts > watermark_ts:
                future_blocked.append(cid)
                continue

            mask_active, mask_reason = _evaluate_mask(raw, zone_status, self._policy)
            if mask_active:
                active_count += 1
            else:
                masked_count += 1

            clamped_priority = max(0.0, min(1.0, _sanitize_numeric(raw.priority_label)))
            normalized.append(
                NormalizedCandidate(
                    commit_id=cid,
                    station_id=raw.station_id,
                    vessel_id=raw.vessel_id,
                    slot_id=raw.slot_id,
                    sector_id=raw.sector_id,
                    event_ts=raw.event_ts,
                    seq_no=raw.seq_no,
                    bathymetry_m=_sanitize_numeric(raw.bathymetry_m),
                    current_drag=_sanitize_numeric(raw.current_drag),
                    transit_hours=_sanitize_numeric(raw.transit_hours),
                    swell_height_m=_sanitize_numeric(raw.swell_height_m),
                    priority_label=clamped_priority,
                    zone_status=zone_status,
                    mask_active=mask_active,
                    mask_reason=mask_reason,
                )
            )

        digest = _compute_batch_digest(watermark_ts, normalized)
        return IntakeBatchResult(
            watermark_ts=watermark_ts,
            candidates=tuple(normalized),
            active_count=active_count,
            masked_count=masked_count,
            future_blocked_count=len(future_blocked),
            duplicate_dropped_count=duplicate_dropped,
            future_blocked_ids=tuple(future_blocked),
            batch_digest=digest,
        )
