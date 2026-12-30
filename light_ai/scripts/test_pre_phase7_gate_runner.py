#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for pre_phase7_gate_runner.py."""

from __future__ import annotations

import math
import os
import stat
import tempfile
import shutil
import sys
import unittest
from pathlib import Path
from typing import Sequence

import pre_phase7_gate_runner as runner


class PrePhase7GateRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        repo_build = Path(__file__).resolve().parent.parent / "build"
        repo_build.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(prefix="ut_", dir=str(repo_build))
        self.build_root = Path(self._tmp.name) / "build"
        self.build_root.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_dry_run_all_4_gates_pass_and_write_0644_sha256(self) -> None:
        out_dir = runner.validate_out_dir_jail("pre_p7_dry", build_root=self.build_root)
        code, report = runner.run_all_gates(out_dir=out_dir, dry_run=True)
        self.assertEqual(code, runner.EXIT_OK)
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(len(report["gates"]), 4)

        for name in ("pre_phase7_report.json", "pre_phase7_report.md", "SHA256SUMS.txt"):
            fpath = out_dir / name
            self.assertTrue(fpath.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(fpath).st_mode), 0o644)

        lines = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 2)
        for line in lines:
            digest, fname = line.split("  ", 1)
            self.assertEqual(digest, runner.sha256_regular_file(out_dir / fname))

    def test_injected_run_fn_all_pass(self) -> None:
        out_dir = runner.validate_out_dir_jail("pre_p7_live_ok", build_root=self.build_root)

        def _ok_run(gate_id: str, _cmd: Sequence[str]) -> runner.GateExecResult:
            metrics = (
                {"da_stdp_gate": 0} if gate_id == "frozen_core_gate"
                else ({"verdict": "GO", "score": 0.95} if gate_id == "pr_ps_01" else {"score": 0.95})
            )
            return runner.GateExecResult(returncode=0, stdout="PASS", stderr="", duration_s=0.01, metrics=metrics)

        code, report = runner.run_all_gates(out_dir=out_dir, dry_run=False, run_fn=_ok_run)
        self.assertEqual(code, runner.EXIT_OK)
        self.assertEqual(report["verdict"], "PASS")

    def test_fail_closed_on_each_gate_nonzero(self) -> None:
        for failing_gate, _, _ in runner.GATE_SPECS:
            with self.subTest(failing_gate=failing_gate):
                out_dir = runner.validate_out_dir_jail(f"fail_{failing_gate}", build_root=self.build_root)

                def _run_fail(gate_id: str, _cmd: Sequence[str], target: str = failing_gate) -> runner.GateExecResult:
                    rc = 1 if gate_id == target else 0
                    metrics = (
                        {"da_stdp_gate": 0} if gate_id == "frozen_core_gate"
                        else ({"verdict": "GO", "score": 0.9} if gate_id == "pr_ps_01" else {"score": 0.9})
                    )
                    return runner.GateExecResult(returncode=rc, stdout="", stderr="err", duration_s=0.01, metrics=metrics)

                code, report = runner.run_all_gates(out_dir=out_dir, dry_run=False, run_fn=_run_fail)
                self.assertEqual(code, runner.EXIT_GATE_FAIL)
                self.assertEqual(report["verdict"], "FAIL")
                self.assertEqual(report["gates"][failing_gate]["status"], "FAIL")

    def test_fail_closed_on_nan_inf_and_nonzero_da_stdp_gate(self) -> None:
        out_dir = runner.validate_out_dir_jail("fail_nan", build_root=self.build_root)

        def _bad_metrics(gate_id: str, _cmd: Sequence[str]) -> runner.GateExecResult:
            if gate_id == "pr_ps_01":
                return runner.GateExecResult(0, "", "", 0.01, metrics={"delta_sep": math.nan})
            if gate_id == "col8_ec_mem":
                return runner.GateExecResult(0, "", "", 0.01, metrics={"ratio": math.inf})
            if gate_id == "frozen_core_gate":
                return runner.GateExecResult(0, "", "", 0.01, metrics={"da_stdp_gate": 1})
            return runner.GateExecResult(0, "", "", 0.01, metrics={"acc": 1.0})

        code, report = runner.run_all_gates(out_dir=out_dir, dry_run=False, run_fn=_bad_metrics)
        self.assertEqual(code, runner.EXIT_GATE_FAIL)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertEqual(report["gates"]["pr_ps_01"]["status"], "FAIL")
        self.assertEqual(report["gates"]["col8_ec_mem"]["status"], "FAIL")
        self.assertEqual(report["gates"]["frozen_core_gate"]["status"], "FAIL")
        self.assertEqual(report["gates"]["layer_decode_and_ablation"]["status"], "PASS")

    def test_out_dir_jail_rejects_escapes(self) -> None:
        with self.assertRaises(ValueError):
            runner.validate_out_dir_jail("/tmp/p7_bad", build_root=self.build_root)
        with self.assertRaises(ValueError):
            runner.validate_out_dir_jail(str(Path.home()), build_root=self.build_root)
        with self.assertRaises(ValueError):
            runner.validate_out_dir_jail("../p7_bad", build_root=self.build_root)
        sym = self.build_root / "p7_sym"
        sym.symlink_to(self.build_root.parent)
        with self.assertRaises(ValueError):
            runner.validate_out_dir_jail(str(sym), build_root=self.build_root)


    def test_fail_closed_on_missing_da_stdp_gate_metric(self) -> None:
        out_dir = runner.validate_out_dir_jail("fail_missing_da", build_root=self.build_root)

        def _missing_da(gate_id: str, _cmd: Sequence[str]) -> runner.GateExecResult:
            metrics = {} if gate_id == "frozen_core_gate" else {"score": 0.9}
            return runner.GateExecResult(0, "", "", 0.01, metrics=metrics)

        code, report = runner.run_all_gates(out_dir=out_dir, dry_run=False, run_fn=_missing_da)
        self.assertEqual(code, runner.EXIT_GATE_FAIL)
        self.assertEqual(report["gates"]["frozen_core_gate"]["status"], "FAIL")


    def test_frozen_core_and_ps01_fail_closed_on_none_metrics_and_bool(self) -> None:
        errs_fc = runner.validate_gate_specific(
            "frozen_core_gate", runner.GateExecResult(0, "", "", 0.01, metrics=None)
        )
        self.assertTrue(any("missing required metrics" in e for e in errs_fc))
        errs_ps = runner.validate_gate_specific(
            "pr_ps_01", runner.GateExecResult(0, "", "", 0.01, metrics=None)
        )
        self.assertTrue(any("missing required metrics" in e for e in errs_ps))
        errs_bool = runner.validate_gate_specific(
            "frozen_core_gate", runner.GateExecResult(0, "", "", 0.01, metrics={"da_stdp_gate": False})
        )
        self.assertTrue(any("da_stdp_gate" in e for e in errs_bool))
        errs_nested = runner.validate_finite_metrics({"a": [1.0, {"b": float("-inf")}, float("nan")]})
        self.assertEqual(len(errs_nested), 2)

    def test_default_run_fn_parses_json_and_da_gate_and_handles_missing_binary(self) -> None:
        res_ok = runner._default_run_fn("pr_ps_01", [sys.executable, "-c", 'print(\'{"verdict":"GO","psi":0.42}\')'])
        self.assertEqual(res_ok.returncode, 0)
        self.assertEqual(runner.validate_gate_specific("pr_ps_01", res_ok), [])

        res_nan = runner._default_run_fn("pr_ps_01", [sys.executable, "-c", 'print(\'{"verdict":"GO","psi":NaN}\')'])
        self.assertNotEqual(res_nan.returncode, 0)

        res_fc = runner._default_run_fn("frozen_core_gate", [sys.executable, "-c", 'print("ok da_stdp_gate=0")'])
        self.assertEqual(res_fc.returncode, 0)
        self.assertEqual(runner.validate_gate_specific("frozen_core_gate", res_fc), [])

        res_missing = runner._default_run_fn("pr_ps_01", ["/nonexistent_aurora_bin_xyz"])
        self.assertEqual(res_missing.returncode, 126)

        for _, _, cmd in runner.GATE_SPECS:
            self.assertTrue(Path(cmd[0]).is_absolute())

    def test_sha256_rejects_symlink_and_dir_and_main_exit_codes(self) -> None:
        sym = self.build_root / "bad_link.txt"
        sym.symlink_to(self.build_root / "missing.txt")
        with self.assertRaises(OSError):
            runner.sha256_regular_file(sym)
        sub = self.build_root / "adir"
        sub.mkdir()
        with self.assertRaises(ValueError):
            runner.sha256_regular_file(sub)
        self.assertEqual(runner.main(["--out-dir", "/tmp/bad_p7", "--dry-run"]), runner.EXIT_USAGE_ERROR)
        sub_out = str(runner._default_build_root() / ".test_p7_cli_dry")
        try:
            self.assertEqual(runner.main(["--out-dir", sub_out, "--dry-run"]), runner.EXIT_OK)
        finally:
            shutil.rmtree(sub_out, ignore_errors=True)


    def test_pr_ps_01_fail_closed_on_missing_verdict_and_real_cli_parsing(self) -> None:
        ps01_spec = dict((gid, cmd) for gid, _, cmd in runner.GATE_SPECS)["pr_ps_01"]
        self.assertNotIn("--json", ps01_spec)
        self.assertIn("--pairs", ps01_spec)
        self.assertIn("--scale-divisor", ps01_spec)

        for bad_metrics in ({}, {"score": 0.95}, {"verdict": None}, {"verdict": "NO_GO"}, {"verdict": ""}):
            res = runner.GateExecResult(returncode=0, stdout="", stderr="", duration_s=0.01, metrics=bad_metrics)
            errs = runner.validate_gate_specific("pr_ps_01", res)
            self.assertTrue(any("verdict" in e for e in errs), f"expected fail-closed for {bad_metrics}")

        ok_stdout = (
            "ArmA: pairs=64 r_in=0.7900 r_out=0.1200 delta=0.6700 sep_rate=1.0000 min_ca3=10 max_ca3_frac=0.1000 nan_inf=0 pass=1\n"
            "ArmC: pairs=64 r_in=0.7900 r_out=0.1500 delta=0.6400 sep_rate=1.0000 min_ca3=9 max_ca3_frac=0.1100 nan_inf=0 pass=1\n"
            "ArmB: pairs=64 r_in=0.7900 r_out=0.1800 delta=0.6100 sep_rate=1.0000 min_ca3=8 max_ca3_frac=0.1200 nan_inf=0 pass=1\n"
        )
        parsed, err = runner._parse_gate_metrics("pr_ps_01", ok_stdout)
        self.assertIsNone(err)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["verdict"], "GO")
        res_ok = runner.GateExecResult(returncode=0, stdout=ok_stdout, stderr="", duration_s=0.01, metrics=parsed)
        self.assertEqual(runner.validate_gate_specific("pr_ps_01", res_ok), [])

        fail_stdout = ok_stdout.replace(
            "ArmB: pairs=64 r_in=0.7900 r_out=0.1800 delta=0.6100 sep_rate=1.0000 min_ca3=8 max_ca3_frac=0.1200 nan_inf=0 pass=1",
            "ArmB: pairs=64 r_in=0.7900 r_out=0.1800 delta=0.6100 sep_rate=1.0000 min_ca3=8 max_ca3_frac=0.1200 nan_inf=0 pass=0",
            1,
        )
        parsed_fail, err_fail = runner._parse_gate_metrics("pr_ps_01", fail_stdout)
        self.assertIsNone(err_fail)
        self.assertEqual(parsed_fail["verdict"], "NO_GO")

        partial_stdout = "\n".join(ok_stdout.splitlines()[:2]) + "\n"
        parsed_part, err_part = runner._parse_gate_metrics("pr_ps_01", partial_stdout)
        self.assertIsNone(parsed_part)
        self.assertIsNotNone(err_part)

        nan_stdout = ok_stdout.replace("r_in=0.7900", "r_in=NaN", 1)
        parsed_nan, err_nan = runner._parse_gate_metrics("pr_ps_01", nan_stdout)
        self.assertIsNone(parsed_nan)
        self.assertIsNotNone(err_nan)

        nan_inf_stdout = ok_stdout.replace("nan_inf=0 pass=1", "nan_inf=1 pass=1", 1)
        parsed_ni, err_ni = runner._parse_gate_metrics("pr_ps_01", nan_inf_stdout)
        self.assertIsNone(err_ni)
        self.assertEqual(parsed_ni["verdict"], "NO_GO")

        zero_pairs_stdout = ok_stdout.replace("pairs=64", "pairs=0", 1)
        parsed_zp, err_zp = runner._parse_gate_metrics("pr_ps_01", zero_pairs_stdout)
        self.assertIsNone(err_zp)
        self.assertEqual(parsed_zp["verdict"], "NO_GO")

        dup_stdout = ok_stdout + ok_stdout.splitlines()[0] + "\n"
        parsed_dup, err_dup = runner._parse_gate_metrics("pr_ps_01", dup_stdout)
        self.assertIsNone(parsed_dup)
        self.assertIsNotNone(err_dup)

if __name__ == "__main__":
    unittest.main()
