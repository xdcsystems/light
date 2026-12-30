#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for c2_minpair_null_gate.py."""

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

import c2_minpair_null_gate as gate


def _make_dataset(slot_count: int = 3, separable: bool = True, flat: bool = False) -> Dict[str, Any]:
    items: List[Dict[str, Any]] = []
    word_offsets = {"bat": 0, "pat": 64, "bit": 128, "pit": 192}
    for split, count in (("train", 4), ("test", 3)):
        for word, base in word_offsets.items():
            for rep in range(count):
                if separable:
                    slots = [[(base + s * 4 + rep + k) % 256 for k in range(24)] for s in range(slot_count)]
                else:
                    slots = [[(rep * 3 + k) % 256 for k in range(24)] for _ in range(slot_count)]
                sdr: Any = [s * 256 + b for s, sl in enumerate(slots) for b in sl] if flat else slots
                items.append({"item_id": f"{split}_{word}_{rep}", "split": split, "word": word, "sdr": sdr})
    return {
        "schema_version": gate.SCHEMA_VERSION,
        "slot_count": slot_count,
        "slot_dim": 256,
        "minimal_pairs": [["bat", "pat"], ["bit", "pit"]],
        "items": items,
    }


class TestC2MinpairNullGate(unittest.TestCase):
    def test_go_3x_unweighted_and_weighted(self) -> None:
        ds = _make_dataset(slot_count=3, separable=True)
        rep_u = gate.evaluate_c2_gate(ds, seed=7, n_permutations=80, control_reps=6)
        self.assertEqual(rep_u["verdict"], "GO")
        self.assertGreater(rep_u["metrics"]["gap_same_minpair"], rep_u["metrics"]["null_p95"])
        self.assertEqual(rep_u["metrics"]["minpair_fc_acc"], 1.0)
        self.assertEqual(rep_u["config"]["slot_weights"], [1.0 / 3.0] * 3)

        ds_w = copy.deepcopy(ds)
        ds_w["slot_weights"] = [0.5, 0.25, 0.25]
        rep_w = gate.evaluate_c2_gate(ds_w, seed=7, n_permutations=80, control_reps=6)
        self.assertEqual(rep_w["verdict"], "GO")
        self.assertEqual(rep_w["config"]["slot_weights"], [0.5, 0.25, 0.25])

    def test_slot_geometries_1x_and_5x_flat(self) -> None:
        for sc, is_flat in ((1, False), (5, True)):
            ds = _make_dataset(slot_count=sc, separable=True, flat=is_flat)
            rep = gate.evaluate_c2_gate(ds, seed=11, n_permutations=50, control_reps=5)
            self.assertEqual(rep["verdict"], "GO")
            self.assertEqual(rep["config"]["slot_count"], sc)
        self.assertEqual(gate.slot_jaccard(frozenset(), frozenset()), 0.0)

    def test_determinism_and_zero_test_leakage(self) -> None:
        ds1 = _make_dataset(slot_count=3, separable=True)
        r1 = gate.evaluate_c2_gate(ds1, seed=99, n_permutations=60, control_reps=6)
        r2 = gate.evaluate_c2_gate(ds1, seed=99, n_permutations=60, control_reps=6)
        self.assertEqual(r1["metrics"], r2["metrics"])

        ds2 = copy.deepcopy(ds1)
        for it in ds2["items"]:
            if it["split"] == "test":
                it["sdr"] = [[k for k in range(24)] for _ in range(3)]
        r3 = gate.evaluate_c2_gate(ds2, seed=99, n_permutations=60, control_reps=6)
        self.assertEqual(r1["metrics"]["null_p95"], r3["metrics"]["null_p95"])
        self.assertEqual(r1["metrics"]["null_mean"], r3["metrics"]["null_mean"])
        self.assertNotEqual(r1["metrics"]["gap_same_minpair"], r3["metrics"]["gap_same_minpair"])

    def test_nogo_thresholds(self) -> None:
        ds = _make_dataset(slot_count=3, separable=False)
        rep = gate.evaluate_c2_gate(ds, seed=13, n_permutations=50, control_reps=5)
        self.assertEqual(rep["verdict"], "NO_GO")
        self.assertIn("gap_below_null_p95", rep["reasons"])
        self.assertIn("minpair_fc_acc_below_min", rep["reasons"])

        ds_go = _make_dataset(slot_count=3, separable=True)
        rep_shuf = gate.evaluate_c2_gate(ds_go, seed=13, n_permutations=50, control_reps=5, max_shuffled_acc=0.0)
        self.assertEqual(rep_shuf["verdict"], "NO_GO")
        self.assertIn("shuffled_fc_acc_above_max", rep_shuf["reasons"])

    def test_fail_closed_validation(self) -> None:
        ds = _make_dataset(slot_count=3, separable=True)
        bad_leak = copy.deepcopy(ds)
        bad_leak["items"][-1]["item_id"] = bad_leak["items"][0]["item_id"]
        with self.assertRaises(gate.GateValidationError):
            gate.evaluate_c2_gate(bad_leak)

        bad_w = copy.deepcopy(ds)
        bad_w["slot_weights"] = [0.5, 0.5, 0.5]
        with self.assertRaises(gate.GateValidationError):
            gate.evaluate_c2_gate(bad_w)

        bad_bool = copy.deepcopy(ds)
        bad_bool["slot_count"] = True
        with self.assertRaises(gate.GateValidationError):
            gate.evaluate_c2_gate(bad_bool)

        with self.assertRaises(gate.GateValidationError):
            gate.evaluate_c2_gate(ds, min_fc_acc=float("nan"))

        with self.assertRaises(gate.GateValidationError):
            gate.loads_strict_json('{"a": 1, "a": 2}')

        with self.assertRaises(gate.GateValidationError):
            gate.loads_strict_json('{"x": NaN}')

    def test_cli_dry_run_atomic_write_and_symlinks(self) -> None:
        ds = _make_dataset(slot_count=3, separable=True)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "in.json"
            out = root / "out.json"
            inp.write_text(json.dumps(ds), encoding="utf-8")

            so, se = io.StringIO(), io.StringIO()
            rc = gate.main(["--input", str(inp), "--dry-run", "--n-permutations", "40", "--control-reps", "4"], stdout=so, stderr=se)
            self.assertEqual(rc, 0)
            self.assertFalse(out.exists())
            self.assertEqual(json.loads(so.getvalue())["verdict"], "GO")

            rc2 = gate.main(
                ["--input", str(inp), "--output", str(out), "--n-permutations", "40", "--control-reps", "4"],
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )
            self.assertEqual(rc2, 0)
            self.assertEqual(stat.S_IMODE(os.lstat(out).st_mode), 0o644)
            self.assertEqual([p for p in root.iterdir() if ".tmp" in p.name], [])

            sym_in = root / "sym_in.json"
            sym_in.symlink_to(inp)
            self.assertEqual(
                gate.main(["--input", str(sym_in), "--dry-run"], stdout=io.StringIO(), stderr=io.StringIO()),
                2,
            )

            sym_out = root / "sym_out.json"
            sym_out.symlink_to(out)
            self.assertEqual(
                gate.main(
                    ["--input", str(inp), "--output", str(sym_out), "--n-permutations", "20"],
                    stdout=io.StringIO(),
                    stderr=io.StringIO(),
                ),
                2,
            )


if __name__ == "__main__":
    unittest.main()
