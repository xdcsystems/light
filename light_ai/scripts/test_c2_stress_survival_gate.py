#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for c2_stress_survival_gate.py (K-60 Task 3)."""

from __future__ import annotations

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

import c2_stress_survival_gate as gate


def _make_clean_payload() -> dict:
    return {
        "preregistered_spec": {
            "min_words": 20,
            "min_minimal_pairs": 10,
            "min_speakers": 4,
            "max_speaker_below_null_frac": 0.25,
            "min_fc_acc_at_snr10_rir": 0.80,
            "max_tempo_drop_5x_vs_3x": 0.05,
            "max_logrms_lsd_under_rir_db": 3.0,
            "required_snr_levels": [20.0, 10.0],
            "required_tempo_factors": [0.8, 1.0, 1.2],
            "require_license_verified": True,
        },
        "run_results": {
            "license_manifest_verified": True,
            "words": 24,
            "minimal_pairs": 12,
            "speakers": ["spk1", "spk2", "spk3", "spk4"],
            "snr_db": [20.0, 10.0],
            "rir_ids": ["rir_room_a", "rir_room_b"],
            "tempo_factors": [0.8, 1.0, 1.2],
            "per_speaker_gaps": {"spk1": 0.14, "spk2": 0.12, "spk3": 0.11, "spk4": 0.09},
            "null_p95": 0.06,
            "logrms_rir_lsd_db": {"rir_room_a": 2.41, "rir_room_b": 2.65},
            "fc_acc_matrix": [
                {"config": "5x256/24", "snr_db": 20.0, "rir_id": "clean", "tempo_factor": 1.0, "n_trials": 50, "k_correct": 49},
                {"config": "3x256/24", "snr_db": 20.0, "rir_id": "clean", "tempo_factor": 1.0, "n_trials": 50, "k_correct": 48},
                {"config": "5x256/24", "snr_db": 10.0, "rir_id": "rir_room_a", "tempo_factor": 1.0, "n_trials": 50, "k_correct": 44},
                {"config": "3x256/24", "snr_db": 10.0, "rir_id": "rir_room_a", "tempo_factor": 1.0, "n_trials": 50, "k_correct": 43},
                {"config": "5x256/24", "snr_db": 10.0, "rir_id": "rir_room_b", "tempo_factor": 0.8, "n_trials": 50, "k_correct": 43},
                {"config": "3x256/24", "snr_db": 10.0, "rir_id": "rir_room_b", "tempo_factor": 0.8, "n_trials": 50, "k_correct": 44},
                {"config": "5x256/24", "snr_db": 10.0, "rir_id": "rir_room_b", "tempo_factor": 1.2, "n_trials": 50, "k_correct": 42},
                {"config": "3x256/24", "snr_db": 10.0, "rir_id": "rir_room_b", "tempo_factor": 1.2, "n_trials": 50, "k_correct": 43},
            ],
        },
    }


class TestC2StressSurvivalGate(unittest.TestCase):
    def test_robust_pass_all_six_axes(self) -> None:
        res = gate.evaluate_c2_gate(_make_clean_payload())
        self.assertEqual(res["verdict"], "ROBUST_PASS")
        self.assertEqual(res["failed_axes"], [])
        self.assertEqual(len(res["cells"]), 8)
        for cell in res["cells"]:
            self.assertGreater(cell["wilson_width"], 0.0)
            self.assertLessEqual(cell["wilson_lo"], cell["fc_acc"])
            self.assertGreaterEqual(cell["wilson_hi"], cell["fc_acc"])

    def test_brittle_rejected_on_rir_snr10(self) -> None:
        p = _make_clean_payload()
        p["run_results"]["fc_acc_matrix"][2]["k_correct"] = 30  # 0.60 < 0.80
        res = gate.evaluate_c2_gate(p)
        self.assertEqual(res["verdict"], "BRITTLE_CONFIG_REJECTED")
        self.assertIn("snr10_rir_gate", res["failed_axes"])

    def test_brittle_rejected_on_tempo_5x_drop_vs_3x(self) -> None:
        p = _make_clean_payload()
        p["run_results"]["fc_acc_matrix"][6]["k_correct"] = 40  # 5x = 0.80
        p["run_results"]["fc_acc_matrix"][7]["k_correct"] = 46  # 3x = 0.92 -> drop 0.12 > 0.05
        res = gate.evaluate_c2_gate(p)
        self.assertEqual(res["verdict"], "BRITTLE_CONFIG_REJECTED")
        self.assertIn("tempo_5x_vs_3x_gate", res["failed_axes"])

    def test_brittle_rejected_on_speaker_below_null_frac(self) -> None:
        p = _make_clean_payload()
        p["run_results"]["per_speaker_gaps"]["spk1"] = 0.05
        p["run_results"]["per_speaker_gaps"]["spk2"] = 0.06  # <= null_p95 -> 2/4 = 0.50 > 0.25
        res = gate.evaluate_c2_gate(p)
        self.assertEqual(res["verdict"], "BRITTLE_CONFIG_REJECTED")
        self.assertIn("speaker_null_gate", res["failed_axes"])

    def test_brittle_rejected_on_license_unverified(self) -> None:
        p = _make_clean_payload()
        p["run_results"]["license_manifest_verified"] = False
        res = gate.evaluate_c2_gate(p)
        self.assertEqual(res["verdict"], "BRITTLE_CONFIG_REJECTED")
        self.assertIn("license_gate", res["failed_axes"])

    def test_brittle_rejected_on_logrms_lsd_under_rir(self) -> None:
        p = _make_clean_payload()
        p["run_results"]["logrms_rir_lsd_db"]["rir_room_b"] = 3.45
        res = gate.evaluate_c2_gate(p)
        self.assertEqual(res["verdict"], "BRITTLE_CONFIG_REJECTED")
        self.assertIn("logrms_rir_lsd_gate", res["failed_axes"])

    def test_wilson_ci95_accuracy_and_width(self) -> None:
        ci_small = gate.wilson_ci95(8, 10)
        ci_large = gate.wilson_ci95(80, 100)
        self.assertAlmostEqual(ci_small["lo"], 0.490162, places=4)
        self.assertAlmostEqual(ci_small["hi"], 0.943318, places=4)
        self.assertAlmostEqual(ci_small["width"], ci_small["hi"] - ci_small["lo"], places=12)
        self.assertAlmostEqual(ci_large["lo"], 0.711157, places=4)
        self.assertAlmostEqual(ci_large["hi"], 0.866642, places=4)
        self.assertGreater(ci_small["width"], ci_large["width"])
        ci_zero = gate.wilson_ci95(0, 10)
        self.assertAlmostEqual(ci_zero["lo"], 0.0, places=9)
        self.assertGreater(ci_zero["hi"], 0.2)

    def test_reject_nan_inf_bool_and_duplicate_keys(self) -> None:
        with self.assertRaises(gate.GateValidationError):
            gate.loads_strict_json('{"preregistered_spec": {}, "x": NaN}')
        with self.assertRaises(gate.GateValidationError):
            gate.loads_strict_json('{"preregistered_spec": {}, "x": -Infinity}')
        with self.assertRaises(gate.GateValidationError):
            gate.loads_strict_json('{"a": 1, "a": 2}')
        p = _make_clean_payload()
        p["run_results"]["null_p95"] = True
        with self.assertRaises(gate.GateValidationError):
            gate.evaluate_c2_gate(p)
        p2 = _make_clean_payload()
        p2["run_results"]["words"] = False
        with self.assertRaises(gate.GateValidationError):
            gate.evaluate_c2_gate(p2)

    def test_dry_run_skips_writes_and_atomic_write_0644(self) -> None:
        p = _make_clean_payload()
        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / "in.json"
            out_p = Path(td) / "out.json"
            in_p.write_text(json.dumps(p), encoding="utf-8")
            calls = []
            with patch("sys.stdout", new=io.StringIO()) as fake_out:
                rc = gate.run_cli(
                    ["--input", str(in_p), "--out", str(out_p), "--dry-run"],
                    write_fn=lambda path, text: calls.append((path, text)),
                )
            self.assertEqual(rc, gate.EXIT_OK)
            self.assertEqual(calls, [])
            self.assertFalse(out_p.exists())
            parsed = json.loads(fake_out.getvalue())
            self.assertTrue(parsed["dry_run"])
            self.assertEqual(parsed["verdict"], "ROBUST_PASS")

            with patch("sys.stdout", new=io.StringIO()):
                rc_live = gate.run_cli(["--input", str(in_p), "--out", str(out_p)])
            self.assertEqual(rc_live, gate.EXIT_OK)
            self.assertEqual(stat.S_IMODE(os.lstat(out_p).st_mode), 0o644)

    def test_symlink_rejection_input_and_output(self) -> None:
        p = _make_clean_payload()
        with tempfile.TemporaryDirectory() as td:
            real_in = Path(td) / "real.json"
            real_in.write_text(json.dumps(p), encoding="utf-8")
            sym_in = Path(td) / "sym_in.json"
            os.symlink(real_in, sym_in)
            with patch("sys.stderr", new=io.StringIO()):
                rc_in = gate.run_cli(["--input", str(sym_in), "--dry-run"])
            self.assertEqual(rc_in, gate.EXIT_USAGE_ERROR)

            real_out = Path(td) / "real_out.json"
            real_out.write_text("{}", encoding="utf-8")
            sym_out = Path(td) / "sym_out.json"
            os.symlink(real_out, sym_out)
            with patch("sys.stderr", new=io.StringIO()):
                rc_out = gate.run_cli(["--input", str(real_in), "--out", str(sym_out)])
            self.assertEqual(rc_out, gate.EXIT_USAGE_ERROR)


if __name__ == "__main__":
    unittest.main()
