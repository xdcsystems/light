#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for bio_consolidation_3cycle_runner.py."""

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

import bio_consolidation_3cycle_runner as runner


def _branch(
    *,
    a1: float = 0.90,
    a2: float = 0.88,
    a3: float = 0.87,
    b2: float = 0.82,
    b3: float = 0.80,
    c3: float = 0.79,
    nz: float = 0.25,
) -> Dict[str, Any]:
    return {
        "rng_seed": 42,
        "episodes_sha256": "a" * 64,
        "probes_sha256": "b" * 64,
        "probes_per_lesson": 32,
        "acc_a_after_n1": a1,
        "acc_a_after_n2": a2,
        "acc_a_after_n3": a3,
        "acc_b_after_n2": b2,
        "acc_b_after_n3": b3,
        "acc_c_after_n3": c3,
        "ewc_protected_nonzero_delta_frac": nz,
        "conflict_probe_margin_b_vs_a": 0.14,
        "weight_norm_drift": 0.04,
        "fa_sprt_rate": 0.01,
        "prune_count": 3,
    }


def _base_payload() -> Dict[str, Any]:
    return {
        "preregistered_spec": {
            "min_probes_per_lesson": 20,
            "retention_band_drop_max": 0.05,
            "acquisition_min_acc": 0.75,
            "min_nonzero_ewc_delta_frac": 0.05,
            "ewc_lambda_label": "lambda_default",
        },
        "ewc_on": _branch(a1=0.90, a3=0.87, b3=0.81, c3=0.79, nz=0.25),
        "ewc_off": _branch(a1=0.90, a3=0.65, b3=0.82, c3=0.80, nz=0.0),
    }


class TestBioConsolidation3CycleRunner(unittest.TestCase):
    def test_target_success(self) -> None:
        rep = runner.evaluate_3cycle(_base_payload(), clock_fn=lambda: "2026-12-29T19:00:00Z")
        self.assertEqual(rep["diagnosis"], "TARGET_SUCCESS")
        self.assertIsNone(rep["placebo_delta_vs_sleep"])
        self.assertEqual(rep["diagnostics"]["ewc_on"]["prune_count"], 3)

    def test_catastrophic_forgetting(self) -> None:
        p = _base_payload()
        p["ewc_on"]["acc_a_after_n3"] = 0.70
        rep = runner.evaluate_3cycle(p)
        self.assertEqual(rep["diagnosis"], "CATASTROPHIC_FORGETTING")

    def test_stone_rigidity(self) -> None:
        p_b = _base_payload()
        p_b["ewc_on"]["acc_b_after_n3"] = 0.60
        self.assertEqual(runner.evaluate_3cycle(p_b)["diagnosis"], "STONE_RIGIDITY")

        p_c = _base_payload()
        p_c["ewc_on"]["acc_c_after_n3"] = 0.60
        self.assertEqual(runner.evaluate_3cycle(p_c)["diagnosis"], "STONE_RIGIDITY")

    def test_decorative_vs_underpowered(self) -> None:
        p_dec = _base_payload()
        p_dec["ewc_off"]["acc_a_after_n3"] = 0.88
        p_dec["ewc_off"]["acc_b_after_n3"] = 0.80
        self.assertEqual(runner.evaluate_3cycle(p_dec)["diagnosis"], "DECORATIVE_LEARNING")

        p_und = _base_payload()
        p_und["ewc_off"]["acc_a_after_n3"] = 0.88
        p_und["ewc_off"]["acc_b_after_n3"] = 0.55
        self.assertEqual(runner.evaluate_3cycle(p_und)["diagnosis"], "UNDERPOWERED_CONFLICT_OR_NO_LEARNING")

    def test_zero_quantum_suspect_priority(self) -> None:
        p = _base_payload()
        p["ewc_on"]["ewc_protected_nonzero_delta_frac"] = 0.01
        self.assertEqual(runner.evaluate_3cycle(p)["diagnosis"], "ZERO_QUANTUM_SUSPECT")

    def test_fairness_and_validation_rejections(self) -> None:
        for field, bad_val in (("rng_seed", 99), ("episodes_sha256", "c" * 64), ("probes_sha256", "d" * 64)):
            p = _base_payload()
            p["ewc_off"][field] = bad_val
            with self.assertRaises(runner.ConsolidationValidationError):
                runner.evaluate_3cycle(p)

        p_pr = _base_payload()
        p_pr["ewc_on"]["probes_per_lesson"] = 10
        with self.assertRaises(runner.ConsolidationValidationError):
            runner.evaluate_3cycle(p_pr)

        p_missing = _base_payload()
        del p_missing["preregistered_spec"]["acquisition_min_acc"]
        with self.assertRaises(runner.ConsolidationValidationError):
            runner.evaluate_3cycle(p_missing)

        p_bool = _base_payload()
        p_bool["ewc_on"]["prune_count"] = True
        with self.assertRaises(runner.ConsolidationValidationError):
            runner.evaluate_3cycle(p_bool)

    def test_placebo_delta_vs_sleep_computed(self) -> None:
        p = _base_payload()
        p["placebo_night"] = _branch(a1=0.90, a3=0.80, b3=0.79, c3=0.76, nz=0.10)
        rep = runner.evaluate_3cycle(p)
        self.assertEqual(rep["diagnosis"], "TARGET_SUCCESS")
        self.assertIsNotNone(rep["placebo_delta_vs_sleep"])
        self.assertAlmostEqual(rep["placebo_delta_vs_sleep"]["drop_a_placebo"], 0.10, places=6)
        self.assertAlmostEqual(rep["placebo_delta_vs_sleep"]["acc_a_after_n3_delta_on_minus_placebo"], 0.07, places=6)

    def test_cli_dry_run_atomic_write_and_symlinks(self) -> None:
        p = _base_payload()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "in.json"
            out = root / "out.json"
            inp.write_text(json.dumps(p), encoding="utf-8")

            so = io.StringIO()
            rc = runner.main(["--input", str(inp), "--output", str(out), "--dry-run"], stdout=so, stderr=io.StringIO())
            self.assertEqual(rc, 0)
            self.assertFalse(out.exists())
            self.assertEqual(json.loads(so.getvalue())["diagnosis"], "TARGET_SUCCESS")

            rc_w = runner.main(["--input", str(inp), "--output", str(out)], stdout=io.StringIO(), stderr=io.StringIO())
            self.assertEqual(rc_w, 0)
            self.assertEqual(stat.S_IMODE(os.lstat(out).st_mode), 0o644)

            sym_in = root / "sym_in.json"
            sym_in.symlink_to(inp)
            self.assertEqual(runner.main(["--input", str(sym_in), "--dry-run"], stdout=io.StringIO(), stderr=io.StringIO()), 1)

            sym_out = root / "sym_out.json"
            sym_out.symlink_to(out)
            rc_so = runner.main(["--input", str(inp), "--output", str(sym_out)], stdout=io.StringIO(), stderr=io.StringIO())
            self.assertEqual(rc_so, 1)


if __name__ == "__main__":
    unittest.main()
