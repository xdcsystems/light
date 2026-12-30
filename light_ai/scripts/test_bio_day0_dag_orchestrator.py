#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for bio_day0_dag_orchestrator.py (K-60 Task 2)."""

from __future__ import annotations

import copy
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT_DIR = str(Path(__file__).resolve().parent)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import bio_day0_dag_orchestrator as orch

HA, HB, HC, HD = "a" * 64, "b" * 64, "c" * 64, "d" * 64


def _clean_dag() -> dict:
    def _st(h0: int, h1: int, rt: bool = False, bld: bool = False, extra: dict | None = None) -> dict:
        r = {
            "status": "PASS", "host": "coolpi", "uses_rt_channel": rt, "is_build_job": bld,
            "start_ts_utc": f"2026-12-29T{h0:02d}:00:00Z", "end_ts_utc": f"2026-12-29T{h1:02d}:00:00Z",
            "report_json_sha256": HA, "input_artifacts_sha256": [HB], "prereg_spec_sha256": HC,
        }
        if extra:
            r.update(extra)
        return r

    return {
        "schema_version": "day0_dag_v1", "host": "coolpi",
        "stages": {
            "T1": _st(0, 1), "T2": _st(1, 2), "T3": _st(2, 3, rt=True), "T4": _st(3, 9, rt=True),
            "T5": _st(9, 11), "T6": _st(11, 12, extra={"is_test_snapshot": True}),
            "T7": _st(12, 14, extra={"t7_checks": {
                "quiet_window_verified": True, "validator_status": "PASS",
                "manifest_sha256": HD, "neon_consent": True,
            }}),
            "T8": _st(14, 15),
        },
    }


class TestBioDay0DagOrchestrator(unittest.TestCase):
    def test_full_clean_dag_day0_go(self) -> None:
        res = orch.evaluate_day0_dag(_clean_dag(), clock_fn=lambda: "2026-12-29T16:00:00Z")
        self.assertEqual(res["verdict"], "DAY0_GO")
        self.assertTrue(res["plasticity_on_allowed"])
        self.assertEqual(res["concurrency_violations"], [])
        self.assertEqual(res["generated_at_utc"], "2026-12-29T16:00:00Z")
        for sid in orch.STAGE_IDS:
            self.assertEqual(res["stages"][sid]["effective_status"], "PASS")

    def test_stop_on_t1_blocks_t2_through_t8(self) -> None:
        dag = _clean_dag()
        dag["stages"]["T1"]["status"] = "FAIL"
        res = orch.evaluate_day0_dag(dag)
        self.assertEqual(res["verdict"], "NO_GO")
        self.assertFalse(res["plasticity_on_allowed"])
        for sid in ("T2", "T3", "T4", "T5", "T6", "T7", "T8"):
            self.assertEqual(res["stages"][sid]["effective_status"], "BLOCKED")

    def test_t2_fail_blocks_plasticity_and_downstream_not_t6(self) -> None:
        dag = _clean_dag()
        dag["stages"]["T2"]["status"] = "FAIL"
        res = orch.evaluate_day0_dag(dag)
        self.assertEqual(res["verdict"], "NO_GO")
        self.assertFalse(res["plasticity_on_allowed"])
        self.assertEqual(res["stages"]["T6"]["effective_status"], "PASS")
        for sid in ("T3", "T4", "T5", "T7", "T8"):
            self.assertEqual(res["stages"][sid]["effective_status"], "BLOCKED")

    def test_t7_without_neon_consent_is_no_go(self) -> None:
        dag = _clean_dag()
        dag["stages"]["T7"]["t7_checks"]["neon_consent"] = False
        res = orch.evaluate_day0_dag(dag)
        self.assertEqual(res["verdict"], "NO_GO")
        self.assertIn("T7_MISSING_NEON_CONSENT", res["stages"]["T7"]["errors"])
        self.assertEqual(res["stages"]["T8"]["effective_status"], "BLOCKED")

    def test_t7_missing_quiet_window_or_bad_manifest_sha(self) -> None:
        dag = _clean_dag()
        dag["stages"]["T7"]["t7_checks"]["quiet_window_verified"] = False
        dag["stages"]["T7"]["t7_checks"]["manifest_sha256"] = "bad"
        res = orch.evaluate_day0_dag(dag)
        self.assertEqual(res["verdict"], "NO_GO")
        self.assertIn("T7_QUIET_WINDOW_NOT_VERIFIED", res["stages"]["T7"]["errors"])
        self.assertIn("T7_INVALID_MANIFEST_SHA256", res["stages"]["T7"]["errors"])

    def test_rt_plus_build_overlap_concurrency_violation(self) -> None:
        dag = _clean_dag()
        dag["stages"]["T6"].update({"is_build_job": True, "start_ts_utc": "2026-12-29T02:30:00Z", "end_ts_utc": "2026-12-29T03:30:00Z"})
        res = orch.evaluate_day0_dag(dag)
        self.assertEqual(res["verdict"], "CONCURRENCY_VIOLATION")
        self.assertEqual(res["concurrency_violations"][0]["kind"], "RT_CONFLICT")

    def test_missing_or_invalid_artifact_sha256_is_no_go(self) -> None:
        dag = _clean_dag()
        dag["stages"]["T5"]["report_json_sha256"] = "A" * 64
        dag["stages"]["T5"]["input_artifacts_sha256"] = []
        res = orch.evaluate_day0_dag(dag)
        self.assertEqual(res["verdict"], "NO_GO")
        self.assertIn("INVALID_OR_MISSING_REPORT_SHA256", res["stages"]["T5"]["errors"])
        self.assertIn("INVALID_OR_MISSING_INPUT_ARTIFACTS_SHA256", res["stages"]["T5"]["errors"])

    def test_worst_case_subcriteria_no_averaging(self) -> None:
        dag = _clean_dag()
        dag["stages"]["T3"]["subcriteria"] = [
            {"name": "npu", "status": "PASS", "value": 12.0, "limit": 20.0},
            {"name": "thermal", "status": "FAIL", "value": 86.0, "limit": 80.0},
        ]
        res = orch.evaluate_day0_dag(dag)
        self.assertEqual(res["verdict"], "NO_GO")
        self.assertEqual(res["stages"]["T3"]["effective_status"], "FAIL")
        self.assertEqual(res["stages"]["T4"]["effective_status"], "BLOCKED")

    def test_rejects_nan_inf_duplicate_key_and_bool_as_number(self) -> None:
        for bad in ('{"stages": {}, "x": NaN}', '{"stages": {}, "x": Infinity}', '{"a": 1, "a": 2}'):
            with self.assertRaises(orch.DagValidationError):
                orch.loads_strict_json(bad)
        dag = _clean_dag()
        dag["stages"]["T1"]["subcriteria"] = [{"name": "rss", "status": "PASS", "value": True}]
        with self.assertRaises(orch.DagValidationError):
            orch.evaluate_day0_dag(dag)

    def test_dry_run_skips_writes_and_atomic_write_0644(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            in_p, out_p = Path(td) / "dag.json", Path(td) / "rep.json"
            in_p.write_text(json.dumps(_clean_dag()), encoding="utf-8")
            calls = []
            with patch("sys.stdout", new=io.StringIO()) as out:
                rc = orch.run_cli(["--input", str(in_p), "--out", str(out_p), "--dry-run"],
                                  clock_fn=lambda: "2026-12-29T17:00:00Z", write_fn=lambda p, t: calls.append(p))
            self.assertEqual(rc, orch.EXIT_OK)
            self.assertEqual(calls, [])
            self.assertFalse(out_p.exists())
            self.assertTrue(json.loads(out.getvalue())["dry_run"])
            with patch("sys.stdout", new=io.StringIO()):
                rc_live = orch.run_cli(["--input", str(in_p), "--out", str(out_p)])
            self.assertEqual(rc_live, orch.EXIT_OK)
            self.assertEqual(stat.S_IMODE(os.lstat(out_p).st_mode), 0o644)

    def test_symlink_rejection_input_and_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rin, sin = Path(td) / "r.json", Path(td) / "s.json"
            rin.write_text(json.dumps(_clean_dag()), encoding="utf-8")
            os.symlink(rin, sin)
            with patch("sys.stderr", new=io.StringIO()):
                self.assertEqual(orch.run_cli(["--input", str(sin), "--dry-run"]), orch.EXIT_USAGE_ERROR)
            rout, sout = Path(td) / "ro.json", Path(td) / "so.json"
            rout.write_text("{}", encoding="utf-8")
            os.symlink(rout, sout)
            with patch("sys.stderr", new=io.StringIO()):
                self.assertEqual(orch.run_cli(["--input", str(rin), "--out", str(sout)]), orch.EXIT_USAGE_ERROR)

    def test_invalid_timestamp_and_inverted_interval_fail_closed(self) -> None:
        dag = _clean_dag()
        dag["stages"]["T1"]["start_ts_utc"] = "2026-12-29T01:00:00+02:00"
        with self.assertRaises(orch.DagValidationError):
            orch.evaluate_day0_dag(dag)
        dag2 = copy.deepcopy(_clean_dag())
        dag2["stages"]["T2"]["end_ts_utc"] = dag2["stages"]["T2"]["start_ts_utc"]
        res2 = orch.evaluate_day0_dag(dag2)
        self.assertEqual(res2["verdict"], "NO_GO")
        self.assertIn("INVALID_INTERVAL_END_LE_START", res2["stages"]["T2"]["errors"])

    def test_blocked_status_in_effective_statuses_not_input_statuses(self) -> None:
        self.assertIn("BLOCKED", orch.VALID_EFFECTIVE_STATUSES)
        self.assertIn("BLOCKED", orch.VALID_STATUSES)
        self.assertNotIn("BLOCKED", orch.VALID_INPUT_STATUSES)
        dag = _clean_dag()
        dag["stages"]["T1"]["status"] = "FAIL"
        res = orch.evaluate_day0_dag(dag)
        for sid in orch.STAGE_IDS:
            self.assertIn(res["stages"][sid]["effective_status"], orch.VALID_EFFECTIVE_STATUSES)
        bad = _clean_dag()
        bad["stages"]["T2"]["status"] = "BLOCKED"
        with self.assertRaises(orch.DagValidationError):
            orch.evaluate_day0_dag(bad)

if __name__ == "__main__":
    unittest.main()
