"""Integration tests for CLI subcommands and HTTP API endpoints."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
from urllib.request import urlopen

from mooring_slot_accum import MooringAllocationPipeline
from mooring_slot_accum.cli import main as cli_main
from mooring_slot_accum.http_api import MooringHTTPApp, create_http_server


def _sample_payload(batch_key: str = "http-b1") -> dict:
    return {
        "batch_key": batch_key,
        "watermark_ts": 1_760_000_000,
        "candidates": [
            {"station_id": "STA-H01", "vessel_id": "VES-TANSO-01", "slot_id": "SLOT-01", "sector_id": "SEC-MARIANA",
             "event_ts": 1_759_999_500, "seq_no": 1, "bathymetry_m": 10_004_100.25, "current_drag": 1.1,
             "transit_hours": 16.0, "swell_height_m": 2.0, "priority_label": 0.85, "zone_status": "OPEN"},
            {"station_id": "STA-H02", "vessel_id": "VES-KEXUE-03", "slot_id": "SLOT-02", "sector_id": "SEC-MARIANA",
             "event_ts": 1_759_999_600, "seq_no": 2, "bathymetry_m": 10_004_150.75, "current_drag": 1.5,
             "transit_hours": 22.0, "swell_height_m": 6.2, "priority_label": 0.65, "zone_status": "OPEN"},
            {"station_id": "STA-H03", "vessel_id": "VES-DAYANG-06", "slot_id": "SLOT-03", "sector_id": "SEC-MARIANA",
             "event_ts": 1_759_999_700, "seq_no": 3, "bathymetry_m": 10_004_200.0, "current_drag": 1.3,
             "transit_hours": 19.0, "swell_height_m": 2.4, "priority_label": 0.70, "zone_status": "NO_GO_ZONE"},
        ],
    }


class TestCliAndHttpApi(unittest.TestCase):
    def test_cli_demo_outputs_valid_json_and_passes_parity(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["demo", "--count", "16", "--seed", "7"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "demo")
        self.assertTrue(data["parity_passed"])
        self.assertLessEqual(data["parity_max_delta"], 1e-12)

    def test_cli_bench_outputs_throughput_and_peak_memory(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["bench", "--items", "100", "--batches", "4"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "bench")
        self.assertEqual(data["total_items"], 100)
        self.assertGreater(data["peak_memory_kib"], 0.0)

    def test_cli_fault_replay_and_fuzz_alias_pass(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["fault-replay", "--seed", "13"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["all_passed"])
        self.assertTrue(data["optimistic_lock_conflict_caught"])

    def test_http_healthz_routes_and_404_dispatch(self) -> None:
        pipeline = MooringAllocationPipeline(db_path=":memory:")
        try:
            app = MooringHTTPApp(pipeline)
            code, health = app.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code, routes = app.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/v1/mooring/allocations", paths)
            self.assertIn("/api/v1/mooring/rollback", paths)

            code, not_found = app.dispatch("GET", "/api/v1/mooring/nonexistent")
            self.assertEqual(code, 404)
            self.assertEqual(not_found["error"], "not_found")
        finally:
            pipeline.close()

    def test_http_allocations_idempotency_state_and_audit_flow(self) -> None:
        pipeline = MooringAllocationPipeline(db_path=":memory:")
        try:
            app = MooringHTTPApp(pipeline)
            body = json.dumps(_sample_payload("http-batch-01")).encode("utf-8")
            code1, res1 = app.dispatch("POST", "/api/v1/mooring/allocations", body)
            self.assertEqual(code1, 200)
            self.assertFalse(res1["idempotent_replay"])
            self.assertEqual(res1["active_count"], 2)
            self.assertEqual(res1["masked_count"], 1)
            self.assertEqual(res1["quarantined_count"], 1)

            code2, res2 = app.dispatch("POST", "/api/v1/mooring/allocations", body)
            self.assertEqual(code2, 200)
            self.assertTrue(res2["idempotent_replay"])

            s_code, state = app.dispatch("GET", "/api/v1/mooring/state")
            self.assertEqual(s_code, 200)
            self.assertEqual(state["aggregate"]["active_count"], 2)

            a_code, audit = app.dispatch("GET", "/api/v1/mooring/audit?limit=5")
            self.assertEqual(a_code, 200)
            self.assertEqual(len(audit["recent_commits"]), 1)
        finally:
            pipeline.close()

    def test_http_rollback_propagates_rule_and_returns_409_on_conflict(self) -> None:
        pipeline = MooringAllocationPipeline(db_path=":memory:")
        try:
            app = MooringHTTPApp(pipeline)
            reg_body = json.dumps(
                {
                    "expected_version": 1,
                    "register_rule": {
                        "version": 2,
                        "rule_name": "storm-v2",
                        "max_swell_m": 3.0,
                    },
                }
            ).encode("utf-8")
            code, reg = app.dispatch("POST", "/api/v1/mooring/rollback", reg_body)
            self.assertEqual(code, 200)
            self.assertEqual(reg["active_version"], 2)

            conflict_body = json.dumps({"expected_version": 1, "target_version": 1}).encode("utf-8")
            c_code, c_err = app.dispatch("POST", "/api/v1/mooring/rollback", conflict_body)
            self.assertEqual(c_code, 409)
            self.assertEqual(c_err["error"], "version_conflict")

            rb_body = json.dumps({"expected_version": 2, "target_version": 1}).encode("utf-8")
            rb_code, rb_res = app.dispatch("POST", "/api/v1/mooring/rollback", rb_body)
            self.assertEqual(rb_code, 200)
            self.assertEqual(rb_res["active_version"], 1)
        finally:
            pipeline.close()

    def test_ephemeral_localhost_http_server_smoke(self) -> None:
        pipeline = MooringAllocationPipeline(db_path=":memory:")
        server = create_http_server("127.0.0.1", 0, pipeline)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            pipeline.close()


if __name__ == "__main__":
    unittest.main()
