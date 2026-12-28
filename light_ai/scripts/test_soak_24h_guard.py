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
import time
import unittest
from pathlib import Path
from typing import Any, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
LIGHT_AI_ROOT = SCRIPT_DIR.parent
SPEC = importlib.util.spec_from_file_location("soak_24h_guard", SCRIPT_DIR / "soak_24h_guard.py")
assert SPEC is not None and SPEC.loader is not None
SOAK = importlib.util.module_from_spec(SPEC)
sys.modules["soak_24h_guard"] = SOAK
SPEC.loader.exec_module(SOAK)


class TestSoak24hGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.test_root = LIGHT_AI_ROOT / "build" / f"test_soak_24h_guard_{os.getpid()}_{id(self)}"
        if self.test_root.exists():
            shutil.rmtree(self.test_root)
        self.build_root = self.test_root / "build_sub"
        self.work_dir = self.build_root / "soak_case"
        self.build_root.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self.test_root.exists():
            shutil.rmtree(self.test_root)

    def _make_mock_inputs(
        self,
        *,
        rss_kib: int = 820000,
        hwm_kib: int = 880000,
        mem_avail_kib: int = 1200000,
        cma_free_kib: int = 220000,
        temp_text: str = "58500\n",
        telem_obj: Any = None,
    ) -> Tuple[Path, Path, Path, Path]:
        mock_proc = self.build_root / "mock_proc"
        (mock_proc / "12345").mkdir(parents=True, exist_ok=True)
        (mock_proc / "12345" / "status").write_text(
            f"Name:\taurora-train\nVmHWM:\t {hwm_kib} kB\nVmRSS:\t {rss_kib} kB\n",
            encoding="ascii",
        )
        meminfo = self.build_root / "meminfo"
        meminfo.write_text(
            f"MemTotal:        3984384 kB\nMemAvailable:    {mem_avail_kib} kB\nCmaFree:          {cma_free_kib} kB\n",
            encoding="ascii",
        )
        thermal = self.build_root / "temp0"
        thermal.write_text(temp_text, encoding="ascii")
        telem = self.build_root / "telem.json"
        if telem_obj is None:
            telem_obj = {"rt_p99_jitter_ms": 0.9, "hb_age_ms": 500.0, "hb_seq": 7}
        telem.write_text(json.dumps(telem_obj), encoding="ascii")
        return mock_proc, meminfo, thermal, telem

    def test_work_dir_and_build_root_confinement(self) -> None:
        valid = SOAK.validate_work_dir(str(self.work_dir), build_root=self.build_root)
        self.assertEqual(valid, self.work_dir.resolve())

        for bad in ("/tmp/soak_bad", "/var/lib/aurora/soak_bad", str(self.build_root), str(self.build_root / "../escape")):
            with self.assertRaises(ValueError):
                SOAK.validate_work_dir(bad, build_root=self.build_root)

        with self.assertRaises(ValueError):
            SOAK.validate_build_root(str(LIGHT_AI_ROOT))
        with self.assertRaises(ValueError):
            SOAK.validate_build_root("/tmp")

        real_dir = self.build_root / "real_target"
        real_dir.mkdir(parents=True, exist_ok=True)
        sym_dir = self.build_root / "sym_link"
        sym_dir.symlink_to(real_dir)
        with self.assertRaises(ValueError):
            SOAK.validate_work_dir(str(sym_dir / "nested"), build_root=self.build_root)

    def test_parsers_and_fail_closed_thermal_telemetry(self) -> None:
        rss, hwm = SOAK.parse_proc_status_kib("Name:\ttest\nVmHWM:\t 900000 kB\nVmRSS:\t 850000 kB\n")
        self.assertEqual((rss, hwm), (850000, 900000))
        with self.assertRaises(ValueError):
            SOAK.parse_proc_status_kib("Name:\ttest\nVmRSS:\t -5 kB\nVmHWM:\t 100 kB\n")

        avail, cma = SOAK.parse_meminfo_kib("MemAvailable: 1200000 kB\nCmaFree: 200000 kB\n")
        self.assertEqual((avail, cma), (1200000, 200000))

        t1 = self.build_root / "t_milli"
        t1.write_text("64500\n", encoding="ascii")
        self.assertAlmostEqual(SOAK.read_max_temp_c([t1]), 64.5, places=3)

        t2 = self.build_root / "t_high_c"
        t2.write_text("250.0\n", encoding="ascii")
        self.assertAlmostEqual(SOAK.read_max_temp_c([t2]), 250.0, places=3)

        with self.assertRaises(ValueError):
            SOAK.read_telemetry_metrics(None)
        with self.assertRaises(ValueError):
            SOAK.read_telemetry_metrics(self.build_root / "missing.json")

        bad_missing = self.build_root / "bad_missing.json"
        bad_missing.write_text(json.dumps({"rt_p99_jitter_ms": 0.5}), encoding="ascii")
        with self.assertRaises(ValueError):
            SOAK.read_telemetry_metrics(bad_missing)

        bad_neg = self.build_root / "bad_neg.json"
        bad_neg.write_text(json.dumps({"rt_p99_jitter_ms": -0.1, "hb_age_ms": 100.0, "hb_seq": 1}), encoding="ascii")
        with self.assertRaises(ValueError):
            SOAK.read_telemetry_metrics(bad_neg)

        stale = self.build_root / "stale.json"
        stale.write_text(json.dumps({"rt_p99_jitter_ms": 0.5, "hb_age_ms": 100.0, "hb_seq": 1}), encoding="ascii")
        old_t = time.time() - 20.0
        os.utime(stale, (old_t, old_t))
        with self.assertRaises(ValueError):
            SOAK.read_telemetry_metrics(stale)

    def test_evaluate_sample_immutable_thresholds_and_cma_enforcement(self) -> None:
        th = SOAK.SoakThresholds()
        base = SOAK.SoakSample(
            ts_wall_ns=1, ts_mono_ns=1,
            vm_rss_kib=800000, vm_hwm_kib=850000,
            mem_available_kib=900000, cma_free_kib=200000,
            max_temp_c=60.0, rt_p99_jitter_ms=0.8,
            incident_count=0, hb_age_ms=1000.0, hb_seq=1,
        )
        self.assertEqual(SOAK.evaluate_sample(base, th, cma_required=True), [])

        low_cma = SOAK.SoakSample(**{**base.__dict__, "cma_free_kib": 153599})
        self.assertTrue(any(f.startswith("cma_free_kib") for f in SOAK.evaluate_sample(low_cma, th, cma_required=False)))

        cases = [
            ("vm_rss_kib", SOAK.SoakSample(**{**base.__dict__, "vm_rss_kib": 1024001})),
            ("vm_hwm_kib", SOAK.SoakSample(**{**base.__dict__, "vm_hwm_kib": 1024001})),
            ("mem_available_kib", SOAK.SoakSample(**{**base.__dict__, "mem_available_kib": 614399})),
            ("cma_free_kib", SOAK.SoakSample(**{**base.__dict__, "cma_free_kib": None})),
            ("max_temp_c", SOAK.SoakSample(**{**base.__dict__, "max_temp_c": 80.0})),
            ("rt_p99_jitter_ms", SOAK.SoakSample(**{**base.__dict__, "rt_p99_jitter_ms": 2.01})),
            ("rt_p99_jitter_ms", SOAK.SoakSample(**{**base.__dict__, "rt_p99_jitter_ms": -0.5})),
            ("incident_count", SOAK.SoakSample(**{**base.__dict__, "incident_count": 1})),
            ("hb_age_ms", SOAK.SoakSample(**{**base.__dict__, "hb_age_ms": 5000.1})),
            ("hb_age_ms", SOAK.SoakSample(**{**base.__dict__, "hb_age_ms": -10.0})),
        ]
        for expected_prefix, sample in cases:
            fails = SOAK.evaluate_sample(sample, th, cma_required=True)
            self.assertTrue(
                any(f.startswith(expected_prefix) for f in fails),
                f"expected failure starting with {expected_prefix}, got {fails}",
            )

    def test_hb_seq_stall_and_regression_detection(self) -> None:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        sup = SOAK.ProcessSupervisor()
        clock = [0.0]

        def mono() -> float:
            return clock[0]

        def sleep(dt: float) -> None:
            clock[0] += dt

        def sampler() -> Any:
            return SOAK.SoakSample(
                ts_wall_ns=1, ts_mono_ns=int(clock[0] * 1e9),
                vm_rss_kib=500000, vm_hwm_kib=500000,
                mem_available_kib=900000, cma_free_kib=200000,
                max_temp_c=55.0, rt_p99_jitter_ms=0.5,
                incident_count=0, hb_age_ms=200.0, hb_seq=42,
            )

        rc, payload = SOAK.run_soak_loop(
            work_dir=self.work_dir,
            duration_s=10.0,
            sample_interval_s=3.0,
            max_samples=4,
            cma_required=True,
            sampler=sampler,
            supervisor=sup,
            sleep_fn=sleep,
            mono_fn=mono,
        )
        self.assertEqual(rc, SOAK.EXIT_SOAK_OR_PREFLIGHT_FAIL)
        self.assertEqual(payload["verdict"], "FAIL")
        self.assertTrue(any(str(f).startswith("hb_seq_stalled") for f in payload["failures"]))

    def test_end_to_end_cli_pass_with_incident_dir_and_provenance(self) -> None:
        mock_proc, meminfo, thermal, telem = self._make_mock_inputs()
        inc_dir = self.build_root / "custom_incidents"
        prev_sigint = signal.getsignal(signal.SIGINT)

        rc = SOAK.main([
            "--work-dir", str(self.work_dir),
            "--build-root", str(self.build_root),
            "--incident-dir", str(inc_dir),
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
        self.assertIs(signal.getsignal(signal.SIGINT), prev_sigint)

        verdict_path = self.work_dir / "verdict.json"
        verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
        self.assertEqual(verdict["verdict"], "PASS")
        self.assertFalse(verdict["board_soak_qualified"])
        self.assertTrue(verdict["host_sandbox_preflight"])
        self.assertEqual(verdict["monitored_pids"], [12345])
        self.assertEqual(verdict["samples_count"], 3)

        recorded_sha = (self.work_dir / "verdict.json.sha256").read_text(encoding="ascii").split()[0]
        self.assertEqual(recorded_sha, hashlib.sha256(verdict_path.read_bytes()).hexdigest())

    def test_cli_rejects_bad_incident_dir_and_fails_on_incidents_or_missing_telemetry(self) -> None:
        mock_proc, meminfo, thermal, telem = self._make_mock_inputs()

        rc_bad_inc = SOAK.main([
            "--work-dir", str(self.work_dir),
            "--build-root", str(self.build_root),
            "--incident-dir", "/tmp/bad_inc",
            "--host-sandbox-preflight",
            "--max-samples", "1",
            "--telemetry-json", str(telem),
        ])
        self.assertEqual(rc_bad_inc, SOAK.EXIT_USAGE_ERROR)

        inc_dir = self.build_root / "inc_nonempty"
        (inc_dir / "bundle_01").mkdir(parents=True, exist_ok=True)
        rc_inc = SOAK.main([
            "--work-dir", str(self.work_dir),
            "--build-root", str(self.build_root),
            "--incident-dir", str(inc_dir),
            "--host-sandbox-preflight",
            "--duration-s", "1.0",
            "--sample-interval-s", "0.01",
            "--max-samples", "1",
            "--proc-root", str(mock_proc),
            "--target-pid", "12345",
            "--meminfo-path", str(meminfo),
            "--thermal-temp-path", str(thermal),
            "--telemetry-json", str(telem),
        ])
        self.assertEqual(rc_inc, SOAK.EXIT_SOAK_OR_PREFLIGHT_FAIL)

        rc_no_telem = SOAK.main([
            "--work-dir", str(self.work_dir),
            "--build-root", str(self.build_root),
            "--host-sandbox-preflight",
            "--duration-s", "1.0",
            "--sample-interval-s", "0.01",
            "--max-samples", "1",
            "--proc-root", str(mock_proc),
            "--target-pid", "12345",
            "--meminfo-path", str(meminfo),
            "--thermal-temp-path", str(thermal),
        ])
        self.assertEqual(rc_no_telem, SOAK.EXIT_SOAK_OR_PREFLIGHT_FAIL)

    def test_cli_fails_on_unexpected_child_exit_and_supervisor_reaps(self) -> None:
        _mock_proc, meminfo, thermal, telem = self._make_mock_inputs()
        exit_script = self.build_root / "exit_42.py"
        exit_script.write_text("import sys, time\ntime.sleep(0.08)\nsys.exit(42)\n", encoding="ascii")
        rc_child = SOAK.main([
            "--work-dir", str(self.work_dir),
            "--build-root", str(self.build_root),
            "--host-sandbox-preflight",
            "--duration-s", "2.0",
            "--sample-interval-s", "0.12",
            "--max-samples", "5",
            "--meminfo-path", str(meminfo),
            "--thermal-temp-path", str(thermal),
            "--telemetry-json", str(telem),
            "--guard-cmd", sys.executable, str(exit_script),
        ])
        self.assertEqual(rc_child, SOAK.EXIT_SOAK_OR_PREFLIGHT_FAIL)
        verdict = json.loads((self.work_dir / "verdict.json").read_text(encoding="utf-8"))
        self.assertTrue(any(str(f).startswith("child_exited_unexpectedly") for f in verdict["failures"]))

        sup = SOAK.ProcessSupervisor(grace_timeout_s=1.0)
        proc = sup.spawn([sys.executable, "-c", "import time; time.sleep(30)"], self.work_dir / "child.log")
        self.assertIsNone(proc.poll())
        sup.request_stop(signal.SIGTERM, None)
        self.assertTrue(sup.stop_requested)
        self.assertTrue(sup.wait_interruptible(5.0))
        sup.cleanup()
        self.assertIsNotNone(proc.poll())
        sup.cleanup()


if __name__ == "__main__":
    unittest.main()
