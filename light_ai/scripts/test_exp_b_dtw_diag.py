#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for exp_b_dtw_diag.py."""

from __future__ import annotations

import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import exp_b_dtw_diag as dtw


class TestExpBDtwDiag(unittest.TestCase):
    def test_identical_1d_and_2d_zero_warp(self) -> None:
        rep_1d = dtw.run_dtw_diagnostic([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0], band_frames=2)
        self.assertTrue(rep_1d["diagnostic_only"])
        self.assertFalse(rep_1d["acceptance_gate_eligible"])
        self.assertEqual(rep_1d["max_abs_warp_frames"], 0)
        self.assertEqual(rep_1d["mean_abs_warp_frames"], 0.0)
        self.assertEqual(rep_1d["dtw_cost_per_frame"], 0.0)
        self.assertFalse(rep_1d["seam_drift_warning"])

        seq_2d = [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]]
        rep_2d = dtw.run_dtw_diagnostic(seq_2d, seq_2d, band_frames=1)
        self.assertEqual(rep_2d["feature_dim"], 2)
        self.assertEqual(rep_2d["max_abs_warp_frames"], 0)
        self.assertEqual(rep_2d["dtw_cost_per_frame"], 0.0)

    def test_one_frame_shift_and_seam_warning(self) -> None:
        ref = [0.0, 1.0, 2.0, 3.0, 4.0]
        cand = [0.0, 0.0, 1.0, 2.0, 3.0]
        r1 = dtw.run_dtw_diagnostic(ref, cand, band_frames=1)
        self.assertEqual(r1["max_abs_warp_frames"], 1)
        self.assertTrue(r1["seam_drift_warning"])

        r2 = dtw.run_dtw_diagnostic(ref, cand, band_frames=2)
        self.assertEqual(r2["max_abs_warp_frames"], 1)
        self.assertFalse(r2["seam_drift_warning"])

    def test_reject_invalid_band_and_acceptance_gate(self) -> None:
        for bad_band in (0, 3, -1, True, False, 1.5):
            with self.assertRaises(ValueError):
                dtw.run_dtw_diagnostic([1.0, 2.0], [1.0, 2.0], band_frames=bad_band)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            dtw.run_dtw_diagnostic([1.0, 2.0], [1.0, 2.0], use_as_acceptance_gate=True)

    def test_reject_tract_lag_and_bad_sequences(self) -> None:
        ok = dtw.run_dtw_diagnostic([1.0, 2.0], [1.0, 2.0], global_lag_ms=-20.0, max_tract_lag_ms=20.0)
        self.assertTrue(ok["diagnostic_only"])

        with self.assertRaises(ValueError):
            dtw.run_dtw_diagnostic([1.0, 2.0], [1.0, 2.0], global_lag_ms=20.5, max_tract_lag_ms=20.0)
        with self.assertRaises(ValueError):
            dtw.run_dtw_diagnostic([1.0, float("nan")], [1.0, 2.0])
        with self.assertRaises(ValueError):
            dtw.run_dtw_diagnostic([1.0, True], [1.0, 2.0])
        with self.assertRaises(ValueError):
            dtw.run_dtw_diagnostic([1.0, 2.0, 3.0, 4.0], [1.0], band_frames=2)
        with self.assertRaises(ValueError):
            dtw.run_dtw_diagnostic([[1.0, 2.0]], [1.0])

    def test_cli_dry_run_atomic_write_and_symlinks(self) -> None:
        payload = {"ref": [0.0, 1.0, 2.0], "cand": [0.0, 1.0, 2.0], "band_frames": 2}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "in.json"
            out = root / "out.json"
            inp.write_text(json.dumps(payload), encoding="utf-8")

            so, se = io.StringIO(), io.StringIO()
            rc = dtw.main(["--input", str(inp), "--dry-run"], stdout=so, stderr=se)
            self.assertEqual(rc, 0)
            self.assertFalse(out.exists())
            parsed = json.loads(so.getvalue())
            self.assertTrue(parsed["diagnostic_only"])
            self.assertFalse(parsed["acceptance_gate_eligible"])

            rc_gate = dtw.main(
                ["--input", str(inp), "--json-out", str(out), "--use-as-acceptance-gate"],
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )
            self.assertEqual(rc_gate, 1)
            self.assertFalse(out.exists())

            rc_w = dtw.main(["--input", str(inp), "--json-out", str(out)], stdout=io.StringIO(), stderr=io.StringIO())
            self.assertEqual(rc_w, 0)
            self.assertEqual(stat.S_IMODE(os.lstat(out).st_mode), 0o644)

            sym_in = root / "sym_in.json"
            sym_in.symlink_to(inp)
            self.assertEqual(dtw.main(["--input", str(sym_in), "--dry-run"], stdout=io.StringIO(), stderr=io.StringIO()), 1)

            sym_out = root / "sym_out.json"
            sym_out.symlink_to(out)
            rc_so = dtw.main(["--input", str(inp), "--json-out", str(sym_out)], stdout=io.StringIO(), stderr=io.StringIO())
            self.assertEqual(rc_so, 1)

            with self.assertRaises(ValueError):
                dtw.loads_strict_json('{"a": 1, "a": 2}')
            with self.assertRaises(ValueError):
                dtw.loads_strict_json('{"a": NaN}')


if __name__ == "__main__":
    unittest.main()
