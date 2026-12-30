#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for c2_encoder_decision_gate.py."""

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
from typing import Any, Dict

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import c2_encoder_decision_gate as gate


def _base_payload() -> Dict[str, Any]:
    return {
        "preregistered_spec": {
            "bio_cgroup_limit_mib": 1000.0,
            "system_ram_limit_mib": 2867.0,
            "base_brain_rss_mib": 974.69,
            "other_proc_rss_mib": 250.0,
            "max_actor_p95_ms": 25.0,
            "min_speakers": 8,
            "null_quantile_key": "null_p95",
            "noise_vs_tone_min": 0.15,
            "min_fc_margin_over_shuffled": 0.25,
            "min_speaker_wilson_lb": 0.65,
            "eps_tie_break": 0.02,
            "weights": {
                "minpair_fc_acc": 0.4,
                "speaker_min_wilson_lb": 0.3,
                "noise_vs_tone_gap": 0.2,
                "gap_same_diff": 0.1,
            },
        },
        "candidates": [
            {
                "name": "distilhubert_l2",
                "burnin_measured": True,
                "actor_p95_ms": 11.2,
                "vm_hwm_mib": 18.5,
                "vocos_vm_hwm_mib": 101.0,
                "gap_minpair": 0.1308,
                "null_p95": 0.0559,
                "noise_vs_tone_gap": 0.30,
                "minpair_fc_acc": 1.0,
                "shuffled_fc_acc": 0.50,
                "speaker_min_wilson_lb": 0.80,
                "gap_same_diff": 0.24,
                "n_speakers": 12,
                "n_heldout_speakers": 4,
                "geometry": "5x256/24",
                "split_hash": "a" * 64,
            },
            {
                "name": "hubert_base_l6",
                "burnin_measured": True,
                "actor_p95_ms": 19.8,
                "vm_hwm_mib": 24.0,
                "vocos_vm_hwm_mib": 101.0,
                "gap_minpair": 0.1657,
                "null_p95": 0.0660,
                "noise_vs_tone_gap": 0.31,
                "minpair_fc_acc": 1.0,
                "shuffled_fc_acc": 0.48,
                "speaker_min_wilson_lb": 0.81,
                "gap_same_diff": 0.26,
                "n_speakers": 12,
                "n_heldout_speakers": 4,
                "geometry": "5x256/24",
                "split_hash": "a" * 64,
            },
        ],
    }


class TestC2EncoderDecisionGate(unittest.TestCase):
    def test_select_distilhubert_by_tie_break(self) -> None:
        res = gate.evaluate_decision_gate(_base_payload())
        self.assertEqual(res["verdict"], "distilhubert_l2")
        self.assertEqual(res["selection_reason"], "tie_break_latency")

        p2 = _base_payload()
        p2["candidates"][1]["actor_p95_ms"] = p2["candidates"][0]["actor_p95_ms"]
        res2 = gate.evaluate_decision_gate(p2)
        self.assertEqual(res2["verdict"], "distilhubert_l2")
        self.assertEqual(res2["selection_reason"], "tie_break_vm_hwm")

    def test_select_hubert_base_by_score_margin(self) -> None:
        p = _base_payload()
        p["candidates"][1]["speaker_min_wilson_lb"] = 0.95
        p["candidates"][1]["noise_vs_tone_gap"] = 0.55
        p["candidates"][1]["gap_same_diff"] = 0.45
        res = gate.evaluate_decision_gate(p)
        self.assertEqual(res["verdict"], "hubert_base_l6")
        self.assertEqual(res["selection_reason"], "score_margin")

    def test_kill_both_on_null_failure(self) -> None:
        p = _base_payload()
        p["candidates"][0]["gap_minpair"] = p["candidates"][0]["null_p95"]
        p["candidates"][1]["gap_minpair"] = 0.01
        res = gate.evaluate_decision_gate(p)
        self.assertEqual(res["verdict"], "KILL_BOTH")
        self.assertIsNone(res["winner"])

    def test_reject_burnin_not_measured(self) -> None:
        p = _base_payload()
        p["candidates"][0]["burnin_measured"] = False
        res = gate.evaluate_decision_gate(p)
        self.assertEqual(res["verdict"], "hubert_base_l6")
        self.assertIn("burnin_not_measured", res["candidates"][0]["step0_reasons"])

        p_bad = _base_payload()
        p_bad["candidates"][0]["burnin_measured"] = 1
        with self.assertRaises(gate.GateValidationError):
            gate.evaluate_decision_gate(p_bad)

    def test_fail_closed_on_split_hash_mismatch(self) -> None:
        p = _base_payload()
        p["candidates"][1]["split_hash"] = "b" * 64
        with self.assertRaises(gate.GateValidationError):
            gate.evaluate_decision_gate(p)

    def test_reject_cgroup_and_system_ram_over_limit(self) -> None:
        p = _base_payload()
        p["candidates"][1]["vm_hwm_mib"] = 30.0
        res = gate.evaluate_decision_gate(p)
        self.assertEqual(res["verdict"], "distilhubert_l2")
        self.assertIn("bio_cgroup_exceeds_limit", res["candidates"][1]["step0_reasons"])

        p2 = _base_payload()
        p2["candidates"][0]["vocos_vm_hwm_mib"] = 2000.0
        res2 = gate.evaluate_decision_gate(p2)
        self.assertIn("system_ram_exceeds_limit", res2["candidates"][0]["step0_reasons"])

    def test_strict_spec_validation_no_hardcoded_defaults(self) -> None:
        p = _base_payload()
        del p["preregistered_spec"]["bio_cgroup_limit_mib"]
        with self.assertRaises(gate.GateValidationError):
            gate.evaluate_decision_gate(p)

        p_w = _base_payload()
        p_w["preregistered_spec"]["weights"]["gap_same_diff"] = 0.2
        with self.assertRaises(gate.GateValidationError):
            gate.evaluate_decision_gate(p_w)

        with self.assertRaises(gate.GateValidationError):
            gate.loads_strict_json('{"a": 1, "a": 2}')
        with self.assertRaises(gate.GateValidationError):
            gate.loads_strict_json('{"x": NaN}')

    def test_cli_dry_run_atomic_write_symlinks_and_di(self) -> None:
        p = _base_payload()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "in.json"
            out = root / "out.json"
            inp.write_text(json.dumps(p), encoding="utf-8")

            so = io.StringIO()
            rc = gate.main(["--input", str(inp), "--output", str(out), "--dry-run"], stdout=so, stderr=io.StringIO())
            self.assertEqual(rc, 0)
            self.assertFalse(out.exists())
            self.assertEqual(json.loads(so.getvalue())["verdict"], "distilhubert_l2")

            rc_w = gate.main(["--input", str(inp), "--output", str(out)], stdout=io.StringIO(), stderr=io.StringIO())
            self.assertEqual(rc_w, 0)
            self.assertEqual(stat.S_IMODE(os.lstat(out).st_mode), 0o644)

            sym_in = root / "sym_in.json"
            sym_in.symlink_to(inp)
            self.assertEqual(gate.main(["--input", str(sym_in), "--dry-run"], stdout=io.StringIO(), stderr=io.StringIO()), 1)

            sym_out = root / "sym_out.json"
            sym_out.symlink_to(out)
            rc_so = gate.main(["--input", str(inp), "--output", str(sym_out)], stdout=io.StringIO(), stderr=io.StringIO())
            self.assertEqual(rc_so, 1)

        captured = {}
        rc_di = gate.main(
            ["--input", "virtual.json", "--output", "out.json"],
            loader=lambda _: copy.deepcopy(p),
            writer=lambda path, payload, _: captured.update({"path": str(path), "verdict": payload["verdict"]}),
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        self.assertEqual(rc_di, 0)
        self.assertEqual(captured["verdict"], "distilhubert_l2")

    def test_three_way_tie_break_compares_against_runner_up(self) -> None:
        p = _base_payload()
        c_a = copy.deepcopy(p["candidates"][0])
        c_b = copy.deepcopy(p["candidates"][0])
        c_c = copy.deepcopy(p["candidates"][0])
        c_a["name"], c_a["actor_p95_ms"], c_a["vm_hwm_mib"] = "cand_a", 10.0, 18.0
        c_b["name"], c_b["actor_p95_ms"], c_b["vm_hwm_mib"] = "cand_b", 10.0, 22.0
        c_c["name"], c_c["actor_p95_ms"], c_c["vm_hwm_mib"] = "cand_c", 15.0, 12.0
        p["candidates"] = [c_c, c_b, c_a]
        res = gate.evaluate_decision_gate(p)
        self.assertEqual(res["winner"], "cand_a")
        self.assertEqual(res["selection_reason"], "tie_break_vm_hwm")

        c_a["actor_p95_ms"] = 9.0
        res2 = gate.evaluate_decision_gate(p)
        self.assertEqual(res2["winner"], "cand_a")
        self.assertEqual(res2["selection_reason"], "tie_break_latency")

if __name__ == "__main__":
    unittest.main()
