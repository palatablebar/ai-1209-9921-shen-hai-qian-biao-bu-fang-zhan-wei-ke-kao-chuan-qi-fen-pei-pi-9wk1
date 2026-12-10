"""Standard-library HTTP API router and ThreadingHTTPServer for mooring allocation."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from mooring_slot_accum.buoy_station_intake import IntakeValidationError
from mooring_slot_accum.pipeline import MooringAllocationPipeline
from mooring_slot_accum.voyage_ver_db import (
    OptimisticLockError,
    RuleNotFoundError,
    VoyageRuleVersion,
    VoyageStoreError,
)

ROUTE_TABLE: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service health and active rule version"},
    {"method": "GET", "path": "/routes", "summary": "List registered API routes"},
    {
        "method": "POST",
        "path": "/api/v1/mooring/allocations",
        "summary": "Submit station-vessel allocation batch with idempotency, retractions, and cross-sector mix basis",
    },
    {
        "method": "POST",
        "path": "/api/v1/mooring/split-allocations",
        "summary": "Submit a logical batch via concurrent/resumable split shards with whole-batch parity reconciliation",
    },
    {
        "method": "POST",
        "path": "/api/v1/mooring/mix-decision",
        "summary": "Decide whether same-vessel cross-sector slots should be mixed with quantified window/saving basis",
    },
    {
        "method": "POST",
        "path": "/api/v1/mooring/rank",
        "summary": "Read-only deterministic ranking under current weights for multi-sector invariance checks",
    },
    {
        "method": "GET",
        "path": "/api/v1/mooring/state",
        "summary": "Query active rule version, weights, fixed-point aggregate, and watermark",
    },
    {
        "method": "GET",
        "path": "/api/v1/mooring/audit",
        "summary": "Query commit ledger, rule history, and swell quarantine audit",
    },
    {
        "method": "POST",
        "path": "/api/v1/mooring/rollback",
        "summary": "Switch or roll back rule version with optimistic locking",
    },
    # Compatibility aliases for the Phase-2 scheduling decision surface.
    {"method": "POST", "path": "/api/v1/mooring/mix", "summary": "Alias of /mix-decision"},
    {"method": "POST", "path": "/api/v1/mooring/mix-plan", "summary": "Alias of /mix-decision"},
    {"method": "POST", "path": "/api/v1/mooring/cross-sector-mix", "summary": "Alias of /mix-decision"},
    {"method": "POST", "path": "/api/v1/mooring/split", "summary": "Alias of /split-allocations"},
    {"method": "POST", "path": "/api/v1/mooring/batch-split", "summary": "Alias of /split-allocations"},
)

#: Alternative path spellings accepted by the dispatcher.
PATH_ALIASES: dict[str, str] = {
    "/api/v1/mooring/mix": "/api/v1/mooring/mix-decision",
    "/api/v1/mooring/mix-plan": "/api/v1/mooring/mix-decision",
    "/api/v1/mooring/cross-sector-mix": "/api/v1/mooring/mix-decision",
    "/api/v1/mooring/mixing-decision": "/api/v1/mooring/mix-decision",
    "/api/v1/mooring/split": "/api/v1/mooring/split-allocations",
    "/api/v1/mooring/batch-split": "/api/v1/mooring/split-allocations",
    "/api/v1/mooring/split-batch": "/api/v1/mooring/split-allocations",
}


class MooringHTTPApp:
    """Testable, socket-free HTTP request dispatcher for the mooring allocation pipeline."""

    def __init__(self, pipeline: MooringAllocationPipeline) -> None:
        self._pipeline = pipeline

    @property
    def pipeline(self) -> MooringAllocationPipeline:
        return self._pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP method/path/body tuple and return (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        path = PATH_ALIASES.get(path, path)
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        try:
            if upper_method == "GET" and path == "/healthz":
                state = self._pipeline.get_state()
                return HTTPStatus.OK, {
                    "status": "ok",
                    "service": "mooring_slot_accum",
                    "active_rule_version": state["active_rule_version"],
                    "checkpoint_digest": state["aggregate"]["digest"],
                }

            if upper_method == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(ROUTE_TABLE)}

            if upper_method == "GET" and path == "/api/v1/mooring/state":
                return HTTPStatus.OK, self._pipeline.get_state()

            if upper_method == "GET" and path == "/api/v1/mooring/audit":
                limit_raw = query.get("limit", ["20"])[0]
                limit = int(limit_raw)
                return HTTPStatus.OK, self._pipeline.get_audit(limit=limit)

            if upper_method == "POST" and path == "/api/v1/mooring/allocations":
                payload = self._decode_json_object(body)
                return self._handle_allocations(payload)

            if upper_method == "POST" and path == "/api/v1/mooring/split-allocations":
                payload = self._decode_json_object(body)
                return self._handle_split_allocations(payload)

            if upper_method == "POST" and path == "/api/v1/mooring/mix-decision":
                payload = self._decode_json_object(body)
                return self._handle_mix_decision(payload)

            if upper_method == "POST" and path == "/api/v1/mooring/rank":
                payload = self._decode_json_object(body)
                return self._handle_rank(payload)

            if upper_method == "POST" and path == "/api/v1/mooring/rollback":
                payload = self._decode_json_object(body)
                return self._handle_rollback(payload)

            return HTTPStatus.NOT_FOUND, {
                "error": "not_found",
                "message": f"unknown route: {upper_method} {path}",
            }
        except (IntakeValidationError, ValueError, TypeError, KeyError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "message": str(exc)}
        except OptimisticLockError as exc:
            return HTTPStatus.CONFLICT, {"error": "version_conflict", "message": str(exc)}
        except RuleNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": "rule_not_found", "message": str(exc)}
        except VoyageStoreError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "store_error", "message": str(exc)}

    @staticmethod
    def _decode_json_object(body: bytes) -> dict[str, Any]:
        if not body:
            raise ValueError("request body must be a JSON object")
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON payload: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON root must be an object")
        return parsed

    def _handle_allocations(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_key = str(payload.get("batch_key", "")).strip()
        if not batch_key:
            raise ValueError("batch_key is required")
        candidates = payload.get("candidates")
        if not isinstance(candidates, list):
            raise ValueError("candidates must be a JSON array")
        watermark_raw = payload.get("watermark_ts")
        watermark_ts = None if watermark_raw is None else int(watermark_raw)
        expected_raw = payload.get("expected_version")
        expected_version = None if expected_raw is None else int(expected_raw)
        retract_raw = payload.get("retract_ids", [])
        if not isinstance(retract_raw, list):
            raise ValueError("retract_ids must be a JSON array")
        retract_ids = [str(item) for item in retract_raw]
        mix_policy = payload.get("mix_policy") or payload.get("cross_sector_mix")

        split_spec = payload.get("split")
        if isinstance(split_spec, dict) and split_spec.get("enabled", True):
            return self._handle_split_allocations(
                {
                    "batch_key": batch_key,
                    "candidates": candidates,
                    "watermark_ts": watermark_ts,
                    "expected_version": expected_version,
                    "mix_policy": mix_policy,
                    **split_spec,
                }
            )

        result = self._pipeline.submit_batch(
            batch_key=batch_key,
            candidates=candidates,
            watermark_ts=watermark_ts,
            retract_ids=retract_ids,
            expected_version=expected_version,
            mix_policy=mix_policy,
            include_mix_decision=bool(payload.get("include_mix_decision", True)),
        )
        return HTTPStatus.OK, result.as_dict()

    def _handle_split_allocations(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_key = str(payload.get("batch_key", "")).strip()
        if not batch_key:
            raise ValueError("batch_key is required")
        candidates = payload.get("candidates")
        if not isinstance(candidates, list):
            raise ValueError("candidates must be a JSON array")
        watermark_raw = payload.get("watermark_ts")
        watermark_ts = None if watermark_raw is None else int(watermark_raw)
        expected_raw = payload.get("expected_version")
        expected_version = None if expected_raw is None else int(expected_raw)
        interrupt_raw = payload.get("interrupt_after")
        result = self._pipeline.submit_split_batch(
            batch_key=batch_key,
            candidates=candidates,
            num_shards=int(payload.get("num_shards", 4)),
            concurrency=int(payload.get("concurrency", 1)),
            pack_alignment_width=int(payload.get("pack_alignment_width", 0) or 0),
            watermark_ts=watermark_ts,
            expected_version=expected_version,
            resume=bool(payload.get("resume", False)),
            interrupt_after=None if interrupt_raw is None else int(interrupt_raw),
            use_persistent_ledger=bool(payload.get("use_persistent_ledger", True)),
            mix_policy=payload.get("mix_policy"),
        )
        status_code = HTTPStatus.OK
        if result.get("status") == "INTERRUPTED":
            status_code = HTTPStatus.ACCEPTED
        return status_code, result

    def _handle_mix_decision(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        candidates = payload.get("candidates")
        if not isinstance(candidates, list):
            raise ValueError("candidates must be a JSON array")
        watermark_raw = payload.get("watermark_ts")
        watermark_ts = None if watermark_raw is None else int(watermark_raw)
        policy = payload.get("policy") or payload.get("mix_policy")
        decision = self._pipeline.evaluate_mix_decision(
            candidates, mix_policy=policy, watermark_ts=watermark_ts
        )
        return HTTPStatus.OK, decision

    def _handle_rank(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        candidates = payload.get("candidates")
        if not isinstance(candidates, list):
            raise ValueError("candidates must be a JSON array")
        watermark_raw = payload.get("watermark_ts")
        watermark_ts = None if watermark_raw is None else int(watermark_raw)
        policy = payload.get("policy") or payload.get("mix_policy")
        return HTTPStatus.OK, self._pipeline.rank_candidates(
            candidates, watermark_ts=watermark_ts, mix_policy=policy
        )

    def _handle_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        expected_version = int(payload["expected_version"])
        if "register_rule" in payload and isinstance(payload["register_rule"], dict):
            spec = payload["register_rule"]
            new_rule = VoyageRuleVersion(
                version=int(spec["version"]),
                rule_name=str(spec["rule_name"]),
                depth_clip_sigma=float(spec.get("depth_clip_sigma", 5.0)),
                max_grad_norm=float(spec.get("max_grad_norm", 1.5)),
                base_learning_rate=float(spec.get("base_learning_rate", 0.05)),
                lr_decay=float(spec.get("lr_decay", 0.02)),
                max_swell_m=float(spec.get("max_swell_m", 4.5)),
                drift_alert_threshold=float(spec.get("drift_alert_threshold", 1.8)),
                score_temperature=float(spec.get("score_temperature", 1.0)),
                is_active=True,
                shadow_parent_version=(
                    None
                    if spec.get("shadow_parent_version") is None
                    else int(spec["shadow_parent_version"])
                ),
            )
            saved = self._pipeline.register_rule_version(
                rule=new_rule, expected_version=expected_version, activate=True
            )
            return HTTPStatus.OK, {
                "action": "registered_and_activated",
                "active_version": saved.version,
                "active_rule_name": saved.rule_name,
            }

        target_version = int(payload["target_version"])
        result = self._pipeline.rollback_version(
            target_version=target_version,
            expected_version=expected_version,
        )
        return HTTPStatus.OK, result


def create_http_server(
    host: str,
    port: int,
    pipeline: MooringAllocationPipeline,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given MooringAllocationPipeline."""
    app = MooringHTTPApp(pipeline=pipeline)

    class _MooringRequestHandler(BaseHTTPRequestHandler):
        def _handle(self, method: str) -> None:
            content_len = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(content_len) if content_len > 0 else b""
            status, payload = app.dispatch(method, self.path, body)
            raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def log_message(self, fmt: str, *args: Any) -> None:
            _ = (fmt, args)

    return ThreadingHTTPServer((host, port), _MooringRequestHandler)
