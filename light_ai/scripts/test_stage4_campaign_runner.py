#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for PR-STAGE4-05 stage4_campaign_runner.py."""

from __future__ import annotations

import json
import shutil
import sys
import math
import os
import stat
import tempfile
import unittest
from pathlib import Path
from typing import List, Sequence

import stage4_campaign_runner as runner


def _healthy_probe(_stage: str) -> runner.TelemetrySample:
    return runner.TelemetrySample(
        vm_rss_kib=780000,
        mem_available_kib=900000,
        cma_free_kib=200000,
        swap_used_kib=0,
        thermal_c=55.0,
        bg_starvation_ms=20.0,
        weight_norm=128.0,
    )


def _ok_run(_cmd: Sequence[str]) -> runner.CommandResult:
    return runner.CommandResult(returncode=0, stdout="ok", stderr="", duration_s=0.01)


class Stage4CampaignRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        repo_build = Path(__file__).resolve().parent.parent / "build"
        repo_build.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(prefix="ut_", dir=str(repo_build))
        self.build_root = Path(self._tmp.name) / "build"
        self.build_root.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_dry_run_full_pipeline_and_artifacts(self) -> None:
        out_dir = runner.validate_out_dir_jail("stage4_dry", build_root=self.build_root)
        code, report = runner.run_campaign(
            out_dir=out_dir,
            campaign_id="camp_dry",
            dry_run=True,
            resume=False,
        )
        self.assertEqual(code, runner.EXIT_OK)
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(len(report["stages"]), len(runner.PIPELINE_STAGES))

        for name in ("campaign_state.json", "campaign_report.json", "campaign_report.md", "SHA256SUMS.txt"):
            fpath = out_dir / name
            self.assertTrue(fpath.is_file())
            mode = stat.S_IMODE(os.stat(fpath).st_mode)
            self.assertEqual(mode, 0o644)

        sums_lines = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(sums_lines), 3)
        for line in sums_lines:
            digest, fname = line.split("  ", 1)
            self.assertEqual(digest, runner.sha256_regular_file(out_dir / fname))

    def test_resume_skips_completed_stages_and_finishes(self) -> None:
        out_dir = runner.validate_out_dir_jail("stage4_resume", build_root=self.build_root)
        calls_run1: List[str] = []

        def _fail_on_phase4(cmd: Sequence[str]) -> runner.CommandResult:
            calls_run1.append(" ".join(cmd))
            if "phase4" in cmd:
                return runner.CommandResult(returncode=4, stdout="", stderr="boom", duration_s=0.02)
            return _ok_run(cmd)

        code1, rep1 = runner.run_campaign(
            out_dir=out_dir,
            campaign_id="camp_res",
            dry_run=False,
            resume=False,
            run_fn=_fail_on_phase4,
            probe_fn=_healthy_probe,
        )
        self.assertEqual(code1, runner.EXIT_GATE_FAIL)
        self.assertEqual(rep1["verdict"], "FAIL")
        self.assertEqual(rep1["stages"]["phase4"]["status"], "FAIL")
        self.assertNotIn("phase5", rep1["stages"])

        calls_run2: List[str] = []

        def _pass_all(cmd: Sequence[str]) -> runner.CommandResult:
            calls_run2.append(" ".join(cmd))
            return _ok_run(cmd)

        code2, rep2 = runner.run_campaign(
            out_dir=out_dir,
            campaign_id="camp_res",
            dry_run=False,
            resume=True,
            run_fn=_pass_all,
            probe_fn=_healthy_probe,
        )
        self.assertEqual(code2, runner.EXIT_OK)
        self.assertEqual(rep2["verdict"], "PASS")
        self.assertTrue(rep2["stages"]["preflight"]["resumed"])
        self.assertTrue(rep2["stages"]["phase3b"]["resumed"])
        self.assertFalse(rep2["stages"]["phase4"]["resumed"])
        self.assertEqual(len(calls_run2), len(runner.PIPELINE_STAGES) - 3)

    def test_fail_closed_telemetry_gates(self) -> None:
        cases = [
            ("thermal_75c", runner.TelemetrySample(780000, 900000, 200000, 0, 75.0, 10.0, 100.0)),
            ("thermal_nan", runner.TelemetrySample(780000, 900000, 200000, 0, math.nan, 10.0, 100.0)),
            ("swap_nonzero", runner.TelemetrySample(780000, 900000, 200000, 4, 50.0, 10.0, 100.0)),
            ("rss_over_cap", runner.TelemetrySample(1024001, 900000, 200000, 0, 50.0, 10.0, 100.0)),
            ("low_mem_avail", runner.TelemetrySample(780000, 614399, 200000, 0, 50.0, 10.0, 100.0)),
            ("low_cma_free", runner.TelemetrySample(780000, 900000, 153599, 0, 50.0, 10.0, 100.0)),
            ("bg_starvation", runner.TelemetrySample(780000, 900000, 200000, 0, 50.0, 5000.1, 100.0)),
            ("weight_norm_inf", runner.TelemetrySample(780000, 900000, 200000, 0, 50.0, 10.0, math.inf)),
        ]
        for label, bad_sample in cases:
            with self.subTest(case=label):
                errs = runner.evaluate_telemetry_invariants(bad_sample)
                self.assertTrue(len(errs) >= 1)

    def test_out_dir_jail_rejects_escapes(self) -> None:
        with self.assertRaises(ValueError):
            runner.validate_out_dir_jail("/tmp/evil", build_root=self.build_root)
        with self.assertRaises(ValueError):
            runner.validate_out_dir_jail(str(Path.home()), build_root=self.build_root)
        with self.assertRaises(ValueError):
            runner.validate_out_dir_jail("../escape", build_root=self.build_root)
        link_path = self.build_root / "sym_out"
        link_path.symlink_to(self.build_root.parent)
        with self.assertRaises(ValueError):
            runner.validate_out_dir_jail(str(link_path), build_root=self.build_root)

    def test_resume_rejects_mismatched_campaign_id(self) -> None:
        out_dir = runner.validate_out_dir_jail("stage4_mismatch", build_root=self.build_root)
        runner.run_campaign(out_dir=out_dir, campaign_id="camp_a", dry_run=True, resume=False)
        with self.assertRaises(ValueError):
            runner.run_campaign(out_dir=out_dir, campaign_id="camp_b", dry_run=True, resume=True)

    def test_corrupt_nan_state_rejected(self) -> None:
        out_dir = runner.validate_out_dir_jail("stage4_nan", build_root=self.build_root)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "campaign_state.json").write_text('{"x": NaN}', encoding="utf-8")
        with self.assertRaises(ValueError):
            runner.run_campaign(out_dir=out_dir, campaign_id="camp_nan", dry_run=True, resume=True)


    def test_live_mode_without_probe_fails_closed(self) -> None:
        out_dir = runner.validate_out_dir_jail("stage4_no_probe", build_root=self.build_root)
        with self.assertRaises(ValueError):
            runner.run_campaign(
                out_dir=out_dir,
                campaign_id="camp_live",
                dry_run=False,
                resume=False,
                run_fn=_ok_run,
                probe_fn=None,
            )


    def test_cross_mode_resume_from_dry_run_to_live_rejected(self) -> None:
        out_dir = self.build_root / "cross_mode"
        code, _ = runner.run_campaign(out_dir=out_dir, campaign_id="c_cross", dry_run=True, resume=False)
        self.assertEqual(code, runner.EXIT_OK)
        with self.assertRaises(ValueError):
            runner.run_campaign(
                out_dir=out_dir,
                campaign_id="c_cross",
                dry_run=False,
                resume=True,
                run_fn=lambda _cmd: runner.CommandResult(0, "", "", 0.01),
                probe_fn=runner._dry_run_probe,
            )

    def test_non_finite_telemetry_persists_fail_and_returns_gate_fail(self) -> None:
        out_dir = self.build_root / "nan_telem"

        def bad_probe(_stage: str) -> runner.TelemetrySample:
            return runner.TelemetrySample(
                vm_rss_kib=781610,
                mem_available_kib=1200000,
                cma_free_kib=256000,
                swap_used_kib=0,
                thermal_c=float("nan"),
                bg_starvation_ms=10.0,
                weight_norm=float("inf"),
            )

        code, rep = runner.run_campaign(
            out_dir=out_dir,
            campaign_id="c_nan",
            dry_run=True,
            resume=False,
            probe_fn=bad_probe,
        )
        self.assertEqual(code, runner.EXIT_GATE_FAIL)
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertEqual(rep["stages"]["preflight"]["telemetry"]["thermal_c"], "NaN")
        self.assertEqual(rep["stages"]["preflight"]["telemetry"]["weight_norm"], "Infinity")
        self.assertTrue((out_dir / "SHA256SUMS.txt").is_file())

    def test_resume_rejects_dangling_symlink_and_non_contiguous_pass(self) -> None:
        out_dir = self.build_root / "sym_resume"
        out_dir.mkdir(parents=True, exist_ok=True)
        dangling = out_dir / "campaign_state.json"
        dangling.symlink_to(out_dir / "missing_target.json")
        with self.assertRaises(OSError):
            runner.run_campaign(out_dir=out_dir, campaign_id="c_sym", dry_run=True, resume=True)

        dangling.unlink()
        bad_doc = {
            "schema_version": runner.SCHEMA_VERSION,
            "campaign_id": "c_noncontig",
            "dry_run": True,
            "resume": False,
            "verdict": "FAIL",
            "stages": {
                "preflight": {"status": "FAIL", "returncode": 1, "errors": ["x"], "cmd": [], "telemetry": {}},
                "phase3a": {
                    "status": "PASS",
                    "returncode": 0,
                    "errors": [],
                    "cmd": list(runner.PIPELINE_STAGES[1][1]),
                    "telemetry": runner._sanitize_telemetry(runner._dry_run_probe("phase3a")),
                },
            },
        }
        runner.write_text_atomic_0644(dangling, json.dumps(bad_doc))
        with self.assertRaises(ValueError):
            runner.run_campaign(out_dir=out_dir, campaign_id="c_noncontig", dry_run=True, resume=True)

    def test_pipeline_paths_anchored_and_bool_rejected_and_main_exit_codes(self) -> None:
        for _, cmd in runner.PIPELINE_STAGES:
            self.assertTrue(Path(cmd[0]).is_absolute() or cmd[0] == sys.executable)
        bool_sample = runner.TelemetrySample(
            vm_rss_kib=True,  # type: ignore[arg-type]
            mem_available_kib=runner.MIN_MEM_AVAILABLE_KIB,
            cma_free_kib=runner.MIN_CMA_FREE_KIB,
            swap_used_kib=0,
            thermal_c=74.99,
            bg_starvation_ms=5000.0,
            weight_norm=1.0e6,
        )
        self.assertTrue(any("vm_rss_kib" in e for e in runner.evaluate_telemetry_invariants(bool_sample)))
        exact_ok = runner.TelemetrySample(
            vm_rss_kib=runner.MAX_RSS_KIB,
            mem_available_kib=runner.MIN_MEM_AVAILABLE_KIB,
            cma_free_kib=runner.MIN_CMA_FREE_KIB,
            swap_used_kib=0,
            thermal_c=74.999,
            bg_starvation_ms=runner.MAX_BG_STARVATION_MS,
            weight_norm=runner.MAX_WEIGHT_NORM,
        )
        self.assertEqual(runner.evaluate_telemetry_invariants(exact_ok), [])
        self.assertEqual(runner.main(["--out-dir", "/tmp/bad_stage4_out", "--dry-run"]), runner.EXIT_USAGE_ERROR)
        sub_out = str(runner._default_build_root() / ".test_stage4_cli_dry")
        try:
            self.assertEqual(runner.main(["--out-dir", sub_out, "--dry-run"]), runner.EXIT_OK)
            self.assertEqual(runner.main(["--out-dir", sub_out]), runner.EXIT_INTERNAL_ERROR)
        finally:
            shutil.rmtree(sub_out, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
