#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for bio_operator_firedrill.py."""

from __future__ import annotations

import copy
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bio_operator_firedrill as fd


def _session(sid: str, order: List[str], rec_s: float = 20.0) -> Dict[str, Any]:
    actions = {
        "bg_stuck": "freeze",
        "excitability_anomaly": "escalate",
        "silent_consolidation_fail": "escalate",
        "novelty_saturation": "wait",
    }
    return {
        "session_id": sid,
        "items": [
            {"pattern": p, "recognition_time_s": rec_s, "expected_action": actions[p], "chosen_action": actions[p]}
            for p in order
        ],
    }


def _base_payload() -> Dict[str, Any]:
    p1 = ["bg_stuck", "excitability_anomaly", "silent_consolidation_fail", "novelty_saturation"]
    p2 = ["novelty_saturation", "bg_stuck", "silent_consolidation_fail", "excitability_anomaly"]
    p3 = ["excitability_anomaly", "novelty_saturation", "bg_stuck", "silent_consolidation_fail"]
    return {
        "is_test_snapshot": True,
        "preregistered_spec": {
            "max_stop_cord_s": 60.0,
            "required_stop_cord_runs": 2,
            "max_rollback_s": 600.0,
            "required_rollback_runs": 2,
            "max_digest_pattern_s": 60.0,
            "required_digest_sessions": 3,
            "required_digest_patterns": p1,
            "required_power_cut_phases": ["idle", "episode_write", "night_phase"],
        },
        "drills": {
            "drill_1_stop_cord": {
                "runs": [
                    {
                        "run_id": "sc1", "trigger_to_freeze_s": 14.0, "da_stdp_gate": 0,
                        "bion_crc_unchanged": True, "recorded_in_digest": True,
                    },
                    {
                        "run_id": "sc2", "trigger_to_freeze_s": 22.5, "da_stdp_gate": 0,
                        "bion_crc_unchanged": True, "recorded_in_digest": True,
                    },
                ]
            },
            "drill_2_upgrade_rollback": {
                "runs": [
                    {
                        "run_id": "rb1", "rollback_time_s": 90.0, "pair_manifest_valid": True,
                        "retention_probe_passed": True, "pair_matched": True, "trust_q16": 65536,
                    },
                    {
                        "run_id": "rb2", "rollback_time_s": 110.0, "pair_manifest_valid": True,
                        "retention_probe_passed": True, "pair_matched": False, "trust_q16": 0,
                    },
                ]
            },
            "drill_3_digest_60s": {"sessions": [_session("s1", p1), _session("s2", p2), _session("s3", p3)]},
            "drill_4_power_cut_snapshot": {
                "phases": [
                    {
                        "phase": ph, "snapshot_isolated": True, "crc32c_valid": True,
                        "paired_bion_gen_id_valid": True, "manual_repair_used": False,
                        "amnesia_beyond_last_commit": False,
                    }
                    for ph in ("idle", "episode_write", "night_phase")
                ]
            },
        },
    }


class TestBioOperatorFiredrill(unittest.TestCase):
    def test_all_pass_gen0_ready(self) -> None:
        rep = fd.evaluate_firedrills(_base_payload(), clock_fn=lambda: "2026-12-29T19:00:00Z")
        self.assertTrue(rep["gen0_operator_ready"])
        self.assertEqual(rep["passed_drills"], 4)

    def test_reject_live_mode_is_test_snapshot_false(self) -> None:
        for bad in (False, "true", 1, None):
            p = _base_payload()
            p["is_test_snapshot"] = bad
            with self.assertRaises(fd.FiredrillValidationError):
                fd.evaluate_firedrills(p)

    def test_drill1_fail_on_nonzero_da_stdp_gate(self) -> None:
        p = _base_payload()
        p["drills"]["drill_1_stop_cord"]["runs"][0]["da_stdp_gate"] = 1
        rep = fd.evaluate_firedrills(p)
        self.assertEqual(rep["drills"]["drill_1_stop_cord"]["status"], "FAIL")
        self.assertFalse(rep["gen0_operator_ready"])

    def test_drill2_trust_q16_fail_closed_semantics(self) -> None:
        p_m = _base_payload()
        p_m["drills"]["drill_2_upgrade_rollback"]["runs"][0]["trust_q16"] = 0
        self.assertEqual(fd.evaluate_firedrills(p_m)["drills"]["drill_2_upgrade_rollback"]["status"], "FAIL")

        p_mm = _base_payload()
        p_mm["drills"]["drill_2_upgrade_rollback"]["runs"][1]["trust_q16"] = 123
        self.assertEqual(fd.evaluate_firedrills(p_mm)["drills"]["drill_2_upgrade_rollback"]["status"], "FAIL")

        p_cov = _base_payload()
        p_cov["drills"]["drill_2_upgrade_rollback"]["runs"][1]["pair_matched"] = True
        p_cov["drills"]["drill_2_upgrade_rollback"]["runs"][1]["trust_q16"] = 65536
        self.assertEqual(fd.evaluate_firedrills(p_cov)["drills"]["drill_2_upgrade_rollback"]["status"], "FAIL")

    def test_drill3_fail_on_timeout_and_unshuffled(self) -> None:
        p_t = _base_payload()
        p_t["drills"]["drill_3_digest_60s"]["sessions"][0]["items"][0]["recognition_time_s"] = 61.0
        self.assertEqual(fd.evaluate_firedrills(p_t)["drills"]["drill_3_digest_60s"]["status"], "FAIL")

        p_u = _base_payload()
        same_order = p_u["preregistered_spec"]["required_digest_patterns"]
        p_u["drills"]["drill_3_digest_60s"]["sessions"] = [
            _session("s1", same_order),
            _session("s2", same_order),
            _session("s3", same_order),
        ]
        self.assertEqual(fd.evaluate_firedrills(p_u)["drills"]["drill_3_digest_60s"]["status"], "FAIL")

    def test_drill4_fail_on_manual_repair(self) -> None:
        p = _base_payload()
        p["drills"]["drill_4_power_cut_snapshot"]["phases"][1]["manual_repair_used"] = True
        rep = fd.evaluate_firedrills(p)
        self.assertEqual(rep["drills"]["drill_4_power_cut_snapshot"]["status"], "FAIL")
        self.assertFalse(rep["gen0_operator_ready"])

    def test_missing_spec_key_and_strict_json(self) -> None:
        p = _base_payload()
        del p["preregistered_spec"]["max_stop_cord_s"]
        with self.assertRaises(fd.FiredrillValidationError):
            fd.evaluate_firedrills(p)
        with self.assertRaises(fd.FiredrillValidationError):
            fd.loads_strict_json('{"a": NaN}')
        with self.assertRaises(fd.FiredrillValidationError):
            fd.loads_strict_json('{"a": 1, "a": 2}')

    def test_cli_dry_run_atomic_write_and_symlinks(self) -> None:
        p = _base_payload()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "in.json"
            out = root / "out.json"
            inp.write_text(json.dumps(p), encoding="utf-8")

            so = io.StringIO()
            rc = fd.main(["--input", str(inp), "--output", str(out), "--dry-run"], stdout=so, stderr=io.StringIO())
            self.assertEqual(rc, 0)
            self.assertFalse(out.exists())
            self.assertTrue(json.loads(so.getvalue())["gen0_operator_ready"])

            rc_w = fd.main(["--input", str(inp), "--output", str(out)], stdout=io.StringIO(), stderr=io.StringIO())
            self.assertEqual(rc_w, 0)
            self.assertEqual(stat.S_IMODE(os.lstat(out).st_mode), 0o644)

            sym_in = root / "sym_in.json"
            sym_in.symlink_to(inp)
            self.assertEqual(fd.main(["--input", str(sym_in), "--dry-run"], stdout=io.StringIO(), stderr=io.StringIO()), 2)

            sym_out = root / "sym_out.json"
            sym_out.symlink_to(out)
            rc_so = fd.main(["--input", str(inp), "--output", str(sym_out)], stdout=io.StringIO(), stderr=io.StringIO())
            self.assertEqual(rc_so, 2)


if __name__ == "__main__":
    unittest.main()
