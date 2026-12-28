#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for light_ai/scripts/soak_24h_guard.py (Python 3.9+ / python3 -I)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import signal
import sys
import unittest
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
LIGHT_AI_ROOT = SCRIPT_DIR.parent
SOAK_SCRIPT = SCRIPT_DIR / "soak_24h_guard.py"


def _load_soak_module() -> Any:
    spec = importlib.util.spec_from_file_location("soak_24h_guard", str(SOAK_SCRIPT))
    if spec is None or spec.loader is None:
        raise RuntimeError("failed to load soak_24h_guard module")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


SOAK = _load_soak_module()


class TestSoak24hGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.build_root = LIGHT_AI_ROOT / "build" / f"ut_soak24h_{os.getpid()}_{self._testMethodName}"
        self.build_root.mkdir(parents=True, exist_ok=True)
        self.work_dir = self.build_root / "run_01"

    def tearDown(self) -> None:
        shutil.rmtree(self.build_root, ignore_errors=True)

    def test_work_dir_jail_rejects_forbidden_paths(self) -> None:
        for bad in (
            "/tmp/soak_bad",
            "/var/lib/aurora/soak_bad",
            "/var/lib/light_ai/soak_bad",
            str(self.build_root / ".." / "escape"),
            str(self.build_root),
            "",
        ):
            with self.assertRaises(ValueError, msg=f"expected rejection for {bad!r}"):
                SOAK.validate_work_dir(bad, build_root=self.build_root)

    def test_work_dir_jail_rejects_symlink_escape(self) -> None:
        link_path = self.build_root / "sym_escape"
        link_path.symlink_to("/etc")
        with self.assertRaises(ValueError):
            SOAK.validate_work_dir(str(link_path), build_root=self.build_root)

    def test_cli_returns_rc2_on_forbidden_work_dir(self) -> None:
        for bad in ("/tmp/soak_cli_bad", "/var/lib/aurora/bad", "../outside"):
            rc = SOAK.main(["--work-dir", bad, "--build-root", str(self.build_root)])
            self.assertEqual(rc, SOAK.EXIT_USAGE_ERROR)

    def test_immutable_thresholds_match_master_plan(self) -> None:
        th = SOAK.SoakThresholds()
        self.assertEqual(th.max_rss_kib, 1024000)
        self.assertEqual(th.max_hwm_kib, 1024000)
        self.assertEqual(th.min_mem_available_kib, 614400)
        self.assertEqual(th.min_cma_free_kib, 153600)
        self.assertEqual(th.max_temp_c, 80.0)
        self.assertEqual(th.max_rt_p99_jitter_ms, 2.0)
        self.assertEqual(th.max_hb_age_ms, 5000.0)
        self.assertEqual(th.max_incidents, 0)

    def test_evaluate_sample_pass_and_every_threshold_breach(self) -> None:
        th = SOAK.SoakThresholds()
        base = SOAK.SoakSample(
            ts_wall_ns=1,
            ts_mono_ns=1,
            vm_rss_kib=800000,
            vm_hwm_kib=850000,
            mem_available_kib=700000,
            cma_free_kib=200000,
            max_temp_c=62.5,
            rt_p99_jitter_ms=1.1,
            incident_count=0,
            hb_age_ms=1000.0,
            hb_seq=10,
        )
        self.assertEqual(SOAK.evaluate_sample(base, th, cma_required=True), [])

        cases = [
            ("vm_rss_kib", SOAK.SoakSample(**{**base.__dict__, "vm_rss_kib": 1024001})),
            ("vm_hwm_kib", SOAK.SoakSample(**{**base.__dict__, "vm_hwm_kib": 1024001})),
            ("mem_available_kib", SOAK.SoakSample(**{**base.__dict__, "mem_available_kib": 614399})),
            ("cma_free_kib", SOAK.SoakSample(**{**base.__dict__, "cma_free_kib": 153599})),
            ("cma_free_kib=missing", SOAK.SoakSample(**{**base.__dict__, "cma_free_kib": None})),
            ("max_temp_c", SOAK.SoakSample(**{**base.__dict__, "max_temp_c": 80.0})),
            ("rt_p99_jitter_ms", SOAK.SoakSample(**{**base.__dict__, "rt_p99_jitter_ms": 2.01})),
            ("incident_count", SOAK.SoakSample(**{**base.__dict__, "incident_count": 1})),
            ("hb_age_ms", SOAK.SoakSample(**{**base.__dict__, "hb_age_ms": 5000.1})),
        ]
        for expected_prefix, sample in cases:
            fails = SOAK.evaluate_sample(sample, th, cma_required=True)
            self.assertTrue(
                any(f.startswith(expected_prefix) for f in fails),
                f"expected failure starting with {expected_prefix}, got {fails}",
            )

    def test_host_sandbox_preflight_pass_and_overlap_refusal(self) -> None:
        guard_script = LIGHT_AI_ROOT / "scripts" / "board_test_guard.sh"
        rc_ok, msg_ok = SOAK.run_preflight_guard(
            work_dir=self.work_dir,
            board_test_guard_script=guard_script,
            protected_dirs=["/etc"],
            host_sandbox_preflight=True,
        )
        self.assertEqual(rc_ok, 0, msg_ok)

        rc_refuse, _ = SOAK.run_preflight_guard(
            work_dir=self.work_dir,
            board_test_guard_script=guard_script,
            protected_dirs=[str(self.build_root)],
            host_sandbox_preflight=True,
        )
        self.assertEqual(rc_refuse, 3)

    def test_end_to_end_cli_pass_verdict_and_sha256(self) -> None:
        mock_proc = self.build_root / "mock_proc"
        (mock_proc / "12345").mkdir(parents=True)
        (mock_proc / "12345" / "status").write_text(
            "Name:\taurora-train\nVmHWM:\t 880000 kB\nVmRSS:\t 820000 kB\n",
            encoding="ascii",
        )
        meminfo = self.build_root / "meminfo"
        meminfo.write_text(
            "MemTotal:        3984384 kB\nMemAvailable:    1200000 kB\nCmaFree:          220000 kB\n",
            encoding="ascii",
        )
        thermal = self.build_root / "temp0"
        thermal.write_text("58500\n", encoding="ascii")
        telem = self.build_root / "telem.json"
        telem.write_text(
            json.dumps({"rt_p99_jitter_ms": 0.9, "hb_age_ms": 500.0, "hb_seq": 7}),
            encoding="ascii",
        )

        rc = SOAK.main([
            "--work-dir", str(self.work_dir),
            "--build-root", str(self.build_root),
            "--host-sandbox-preflight",
            "--duration-s", "2.0",
            "--sample-interval-s", "0.01",
            "--max-samples", "3",
            "--proc-root", str(mock_proc),
            "--target-pid", "12345",
            "--meminfo-path", str(meminfo),
            "--thermal-temp-path", str(thermal),
            "--telemetry-json", str(telem),
        ])
        self.assertEqual(rc, SOAK.EXIT_OK)

        samples_path = self.work_dir / "samples.jsonl"
        verdict_path = self.work_dir / "verdict.json"
        verdict_sha_path = self.work_dir / "verdict.json.sha256"
        self.assertTrue(samples_path.is_file())
        self.assertTrue(verdict_path.is_file())
        self.assertTrue(verdict_sha_path.is_file())

        verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
        self.assertEqual(verdict["schema"], SOAK.SCHEMA_VERSION)
        self.assertEqual(verdict["verdict"], "PASS")
        self.assertEqual(verdict["samples_count"], 3)
        self.assertEqual(verdict["failures"], [])
        self.assertEqual(verdict["samples_jsonl_sha256"], SOAK.sha256_file(samples_path))

        recorded_sha = verdict_sha_path.read_text(encoding="ascii").split()[0]
        self.assertEqual(recorded_sha, hashlib.sha256(verdict_path.read_bytes()).hexdigest())

    def test_supervisor_signal_and_cleanup_reaps_children(self) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        sup = SOAK.ProcessSupervisor(grace_timeout_s=1.0)
        proc = sup.spawn([sys.executable, "-c", "import time; time.sleep(30)"], self.work_dir / "child.log")
        self.assertIsNone(proc.poll())
        sup.request_stop(signal.SIGTERM, None)
        self.assertTrue(sup.stop_requested)
        sup.cleanup()
        self.assertIsNotNone(proc.poll())
        # Idempotent second call must not raise.
        sup.cleanup()


if __name__ == "__main__":
    unittest.main()
