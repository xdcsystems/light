#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for PR-W5-03 (scripts/soak_72h_ac300k.py)."""

from __future__ import annotations

import json
import math
import os
import signal
import stat
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import asdict
from typing import List
from unittest import mock

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import soak_72h_ac300k as soak  # noqa: E402


def _clean_sample(pids: List[int], **overrides: object) -> soak.SoakSample:
    base = {
        "ts_mono_sec": 1.0,
        "observed_pids": list(pids),
        "alive_pids": list(pids),
        "ram_used_mib": 1800.0,
        "temp_c": 68.5,
        "nvme_written_gib_day": 1.2,
        "bion_crc32c_errors": 0,
        "rt_p99_ms": 0.75,
        "incident_count": 0,
    }
    base.update(overrides)
    return soak.SoakSample(**base)  # type: ignore[arg-type]


class TestSoak72hAc300k(unittest.TestCase):
    def test_preflight_pass_and_fail_closed(self) -> None:
        cfg = soak.PreflightConfig(min_nvme_free_gib=20.0)
        ok_res = soak.run_preflight(
            cfg,
            unit_state_fn=lambda _u: "inactive",
            voice_curiosity_fn=lambda _t: False,
            nvme_free_gib_fn=lambda _p: 45.5,
            now_epoch_fn=lambda: float(soak.MIN_VALID_RTC_EPOCH_SEC + 3600),
        )
        self.assertTrue(ok_res.ok)
        self.assertEqual(ok_res.reasons, [])

        bad_bridge = soak.run_preflight(
            cfg,
            unit_state_fn=lambda u: "active" if "bridge" in u else "inactive",
            voice_curiosity_fn=lambda _t: False,
            nvme_free_gib_fn=lambda _p: 45.5,
            now_epoch_fn=lambda: float(soak.MIN_VALID_RTC_EPOCH_SEC + 3600),
        )
        self.assertFalse(bad_bridge.ok)
        self.assertTrue(any("aurora-bridge" in r for r in bad_bridge.reasons))

        bad_curiosity = soak.run_preflight(
            cfg,
            unit_state_fn=lambda _u: "inactive",
            voice_curiosity_fn=lambda _t: True,
            nvme_free_gib_fn=lambda _p: 10.0,
            now_epoch_fn=lambda: float(soak.MIN_VALID_RTC_EPOCH_SEC - 10),
        )
        self.assertFalse(bad_curiosity.ok)
        self.assertEqual(len(bad_curiosity.reasons), 3)

    def test_preflight_invalid_nvme_threshold_and_negative_reading(self) -> None:
        for bad_thresh in (math.nan, math.inf, -5.0):
            cfg = soak.PreflightConfig(min_nvme_free_gib=bad_thresh)
            res = soak.run_preflight(
                cfg,
                unit_state_fn=lambda _u: "inactive",
                voice_curiosity_fn=lambda _t: False,
                nvme_free_gib_fn=lambda _p: -1.0,
                now_epoch_fn=lambda: float(soak.MIN_VALID_RTC_EPOCH_SEC + 10),
            )
            self.assertFalse(res.ok)
            self.assertTrue(any("min_nvme_free_gib" in r for r in res.reasons))
            self.assertTrue(any("invalid NVMe free space" in r for r in res.reasons))

    def test_default_voice_has_curiosity_fail_closed_proc(self) -> None:
        self.assertTrue(
            soak.default_voice_has_curiosity("curiosity", proc_root="/nonexistent_proc_k25")
        )
        with tempfile.TemporaryDirectory() as fake_proc:
            pid_ok = os.path.join(fake_proc, "101")
            os.makedirs(pid_ok)
            with open(os.path.join(pid_ok, "cmdline"), "wb") as fh:
                fh.write(b"light-ai-voice\x00--normal\x00")
            # Directory without cmdline simulates vanished PID -> ignored
            os.makedirs(os.path.join(fake_proc, "102"))
            self.assertFalse(soak.default_voice_has_curiosity("curiosity", proc_root=fake_proc))

            # PermissionError on a live PID cmdline must fail-closed (True)
            real_open = open

            def deny_open(path: object, *args: object, **kwargs: object) -> object:
                if isinstance(path, str) and path.endswith(os.path.join("101", "cmdline")):
                    raise PermissionError("denied")
                return real_open(path, *args, **kwargs)  # type: ignore[call-overload]

            with mock.patch("builtins.open", side_effect=deny_open):
                self.assertTrue(
                    soak.default_voice_has_curiosity("curiosity", proc_root=fake_proc)
                )

    def test_validate_observed_pids_rejects_empty_and_self(self) -> None:
        with self.assertRaises(ValueError):
            soak.validate_observed_pids([])
        with self.assertRaises(ValueError):
            soak.validate_observed_pids([os.getpid()])
        with self.assertRaises(ValueError):
            soak.validate_observed_pids([0, -5])
        with self.assertRaises(ValueError):
            soak.validate_observed_pids([True])  # type: ignore[list-item]
        self.assertEqual(soak.validate_observed_pids([101, 202, 101]), [101, 202])

    def test_evaluate_sample_boundaries_negative_sentinels_and_types(self) -> None:
        inv = soak.SoakInvariants()
        self.assertEqual(soak.evaluate_sample(_clean_sample([101, 202]), inv), [])

        # Exact passing boundaries
        at_limit = _clean_sample(
            [101],
            ram_used_mib=2867.0,
            temp_c=74.99,
            nvme_written_gib_day=5.0,
            rt_p99_ms=1.0,
        )
        self.assertEqual(soak.evaluate_sample(at_limit, inv), [])

        # Exact failing boundaries
        self.assertTrue(
            any("RAM_used" in b for b in soak.evaluate_sample(
                _clean_sample([101], ram_used_mib=2867.01), inv
            ))
        )
        self.assertTrue(
            any("SoC temp" in b for b in soak.evaluate_sample(
                _clean_sample([101], temp_c=75.0), inv
            ))
        )
        self.assertTrue(
            any("NVMe write rate" in b for b in soak.evaluate_sample(
                _clean_sample([101], nvme_written_gib_day=5.01), inv
            ))
        )
        self.assertTrue(
            any("RT p99" in b for b in soak.evaluate_sample(
                _clean_sample([101], rt_p99_ms=1.001), inv
            ))
        )

        # Negative sentinels fail-closed
        for field_name, bad_val in (
            ("ram_used_mib", -1.0),
            ("nvme_written_gib_day", -0.1),
            ("rt_p99_ms", -0.01),
            ("bion_crc32c_errors", -1),
            ("incident_count", -1),
        ):
            breaches = soak.evaluate_sample(_clean_sample([101], **{field_name: bad_val}), inv)
            self.assertTrue(
                any("negative sentinel" in b and field_name in b for b in breaches),
                msg=f"expected negative sentinel breach for {field_name}, got {breaches}",
            )

        # +/-Inf, NaN, bool, and non-finite ts_mono_sec fail-closed
        for bad_f in (math.nan, math.inf, -math.inf, True):
            b_ts = soak.evaluate_sample(_clean_sample([101], ts_mono_sec=bad_f), inv)
            self.assertTrue(any("ts_mono_sec" in b for b in b_ts))
            b_ram = soak.evaluate_sample(_clean_sample([101], ram_used_mib=bad_f), inv)
            self.assertTrue(any("ram_used_mib" in b for b in b_ram))
        for int_field in ("bion_crc32c_errors", "incident_count"):
            b_bool = soak.evaluate_sample(_clean_sample([101], **{int_field: False}), inv)
            self.assertTrue(any("invalid integer counter" in b for b in b_bool))

        # Combined multi-breach sample
        dead_pid = _clean_sample(
            [101, 202],
            alive_pids=[101],
            ram_used_mib=2900.0,
            temp_c=75.0,
            nvme_written_gib_day=5.5,
            bion_crc32c_errors=1,
            rt_p99_ms=1.25,
            incident_count=1,
            extra_floats={"drift": math.nan},
            incident_scan_error="permission denied",
        )
        breaches = soak.evaluate_sample(dead_pid, inv)
        self.assertTrue(any("202" in b for b in breaches))
        self.assertTrue(any("NaN/Inf" in b for b in breaches))
        self.assertTrue(any("CRC32C" in b for b in breaches))
        self.assertTrue(any("RT p99" in b for b in breaches))
        self.assertTrue(any("fail-closed" in b for b in breaches))

    def test_count_incidents_recursive_symlink_and_fifo_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sub = os.path.join(tmp, "nested")
            os.makedirs(sub)
            with open(os.path.join(tmp, "inc1.json"), "w", encoding="ascii") as fh:
                fh.write("{}")
            with open(os.path.join(sub, "inc2.json"), "w", encoding="ascii") as fh:
                fh.write("{}")
            cnt, err = soak.count_incidents_recursive(tmp)
            self.assertEqual(cnt, 2)
            self.assertIsNone(err)

            # FIFO inside incident directory must fail-closed
            fifo_path = os.path.join(sub, "bad_fifo")
            os.mkfifo(fifo_path)
            _cnt_f, err_f = soak.count_incidents_recursive(tmp)
            self.assertIsNotNone(err_f)
            self.assertIn("non-regular", err_f or "")
            os.unlink(fifo_path)

            # Symlink inside incident directory must fail-closed
            os.symlink(os.path.join(tmp, "inc1.json"), os.path.join(sub, "bad_link"))
            _cnt2, err2 = soak.count_incidents_recursive(tmp)
            self.assertIsNotNone(err2)
            self.assertIn("symlink", err2 or "")

        _cnt3, err3 = soak.count_incidents_recursive("/nonexistent_soak_72h_dir_12345")
        self.assertIsNotNone(err3)

    def test_run_soak_loop_pass_fail_preflight_and_dropped_pids(self) -> None:
        inv = soak.SoakInvariants()
        stop_event = threading.Event()

        # PREFLIGHT_FAIL
        pf_fail = soak.PreflightResult(ok=False, reasons=["bridge active"])
        rep_pf = soak.run_soak_loop(
            observed_pids=[1001, 1002],
            sample_fn=lambda p: _clean_sample(p),
            invariants=inv,
            preflight=pf_fail,
            stop_event=stop_event,
            duration_sec=1.0,
            poll_interval_sec=0.01,
            dry_run=False,
        )
        self.assertEqual(rep_pf.verdict, "PREFLIGHT_FAIL")
        self.assertEqual(rep_pf.samples_collected, 0)

        # PASS with deadline completion and peak tracking
        pf_ok = soak.PreflightResult(ok=True)
        clock = [100.0]

        def mono_pass() -> float:
            val = clock[0]
            clock[0] += 0.6
            return val

        samples_seq = [
            _clean_sample([1001, 1002], ram_used_mib=1200.0, temp_c=60.0, rt_p99_ms=0.3),
            _clean_sample([1001, 1002], ram_used_mib=1500.0, temp_c=65.0, rt_p99_ms=0.5),
        ]
        idx = [0]

        def sample_pass(pids: List[int]) -> soak.SoakSample:
            pids.clear()  # caller mutation must not corrupt validated_pids
            s = samples_seq[min(idx[0], len(samples_seq) - 1)]
            idx[0] += 1
            return s

        rep_pass = soak.run_soak_loop(
            observed_pids=[1001, 1002],
            sample_fn=sample_pass,
            invariants=inv,
            preflight=pf_ok,
            stop_event=stop_event,
            duration_sec=1.0,
            poll_interval_sec=0.005,
            dry_run=False,
            mono_fn=mono_pass,
        )
        self.assertEqual(rep_pass.verdict, "PASS")
        self.assertEqual(rep_pass.stop_reason, "completed")
        self.assertEqual(rep_pass.samples_collected, 2)
        self.assertEqual(rep_pass.observed_pids, [1001, 1002])
        self.assertAlmostEqual(rep_pass.peak_ram_used_mib, 1500.0)
        self.assertAlmostEqual(rep_pass.peak_temp_c, 65.0)
        self.assertAlmostEqual(rep_pass.peak_rt_p99_ms, 0.5)

        # FAIL with peak tracking across ticks
        fail_seq = [
            _clean_sample([1001, 1002], ram_used_mib=1700.0, temp_c=62.0),
            _clean_sample([1001, 1002], ram_used_mib=2950.0, temp_c=71.0),
        ]
        f_idx = [0]

        def sample_fail(_pids: List[int]) -> soak.SoakSample:
            s = fail_seq[f_idx[0]]
            f_idx[0] += 1
            return s

        rep_fail = soak.run_soak_loop(
            observed_pids=[1001, 1002],
            sample_fn=sample_fail,
            invariants=inv,
            preflight=pf_ok,
            stop_event=stop_event,
            duration_sec=10.0,
            poll_interval_sec=0.005,
            dry_run=False,
        )
        self.assertEqual(rep_fail.verdict, "FAIL")
        self.assertEqual(rep_fail.stop_reason, "invariant_breach")
        self.assertEqual(rep_fail.samples_collected, 2)
        self.assertAlmostEqual(rep_fail.peak_ram_used_mib, 2950.0)
        self.assertAlmostEqual(rep_fail.peak_temp_c, 71.0)

        # Dropped PID in sample.observed_pids must fail-closed
        rep_drop = soak.run_soak_loop(
            observed_pids=[1001, 1002],
            sample_fn=lambda _p: _clean_sample([1001]),
            invariants=inv,
            preflight=pf_ok,
            stop_event=stop_event,
            duration_sec=1.0,
            poll_interval_sec=0.005,
            dry_run=False,
        )
        self.assertEqual(rep_drop.verdict, "FAIL")
        self.assertTrue(any("1002" in b for b in rep_drop.breaches))

    def test_signal_wake_via_event_wait_fast_exit(self) -> None:
        stop_event = threading.Event()
        preflight = soak.PreflightResult(ok=True)
        inv = soak.SoakInvariants()

        def trigger_stop() -> None:
            threading.Event().wait(0.05)
            stop_event.set()

        t = threading.Thread(target=trigger_stop)
        t.start()
        t0 = time.monotonic()
        report = soak.run_soak_loop(
            observed_pids=[1001, 1002],
            sample_fn=lambda p: _clean_sample(p, ts_mono_sec=time.monotonic()),
            invariants=inv,
            preflight=preflight,
            stop_event=stop_event,
            duration_sec=3600.0,
            poll_interval_sec=60.0,
            dry_run=False,
        )
        elapsed = time.monotonic() - t0
        t.join(timeout=2.0)

        self.assertEqual(report.verdict, "INTERRUPTED")
        self.assertEqual(report.stop_reason, "signal_interrupted")
        self.assertLess(elapsed, 1.0)
        self.assertEqual(report.samples_collected, 1)

    def test_managed_process_group_killpg_cleanup(self) -> None:
        # Leader spawns a grandchild that ignores SIGTERM in the same process group,
        # then leader exits promptly on SIGTERM; terminate_group must SIGKILL grandchild.
        with tempfile.TemporaryDirectory() as tmp:
            gc_pid_file = os.path.join(tmp, "grandchild.pid")
            grandchild_code = (
                "import signal, threading; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "threading.Event().wait(60)"
            )
            leader_code = (
                "import subprocess, sys, threading; "
                f"p = subprocess.Popen([sys.executable, '-c', {grandchild_code!r}]); "
                f"open({gc_pid_file!r}, 'w').write(str(p.pid)); "
                "threading.Event().wait(60)"
            )
            pg = soak.ManagedProcessGroup([sys.executable, "-c", leader_code])
            child_pid = pg.start()
            self.assertGreater(child_pid, 0)
            # Reject double start while active
            with self.assertRaises(RuntimeError):
                pg.start()

            waiter = threading.Event()
            grandchild_pid = -1
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if os.path.exists(gc_pid_file):
                    with open(gc_pid_file, "r", encoding="ascii") as fh:
                        raw = fh.read().strip()
                    if raw.isdigit():
                        grandchild_pid = int(raw)
                        break
                waiter.wait(0.02)
            self.assertGreater(grandchild_pid, 0)

            pg.terminate_group(grace_sec=0.15)
            # Repeat call must be an idempotent no-op (no PID-reuse signal)
            pg.terminate_group(grace_sec=0.15)

            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)
            # Grandchild must be dead (gone, or zombie if container PID 1 does not reap)
            gc_dead = False
            try:
                os.kill(grandchild_pid, 0)
            except ProcessLookupError:
                gc_dead = True
            if not gc_dead and os.path.exists(f"/proc/{grandchild_pid}/status"):
                with open(f"/proc/{grandchild_pid}/status", "r", encoding="ascii", errors="ignore") as fh:
                    gc_dead = any(line.startswith("State:") and "	Z" in line for line in fh)
            self.assertTrue(gc_dead, f"grandchild PID {grandchild_pid} is still alive")

    def test_atomic_report_write_mode_0644_nan_sanitization_and_tmp_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "soak_report.json")
            soak.write_report_atomic(
                out_path,
                {
                    "verdict": "DRY_RUN_PASS",
                    "ok": True,
                    "bad_nan": math.nan,
                    "bad_inf": math.inf,
                    "nested": [-math.inf, 1.5],
                },
            )
            st = os.stat(out_path)
            self.assertEqual(stat.S_IMODE(st.st_mode), 0o644)
            with open(out_path, "r", encoding="ascii") as fh:
                raw_text = fh.read()
            self.assertNotIn("NaN", raw_text)
            self.assertNotIn("Infinity", raw_text)
            loaded = json.loads(
                raw_text,
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
            )
            self.assertIsNone(loaded["bad_nan"])
            self.assertIsNone(loaded["bad_inf"])
            self.assertEqual(loaded["nested"], [None, 1.5])

            # Inject KeyboardInterrupt after os.open() during os.write()
            with mock.patch("soak_72h_ac300k.os.write", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    soak.write_report_atomic(out_path, {"verdict": "CORRUPTED"})
            self.assertEqual([f for f in os.listdir(tmp) if ".tmp." in f], [])

            # Inject OSError after os.open() during os.replace()
            with mock.patch("soak_72h_ac300k.os.replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    soak.write_report_atomic(out_path, {"verdict": "CORRUPTED"})
            self.assertEqual([f for f in os.listdir(tmp) if ".tmp." in f], [])

            # Existing report must remain uncorrupted
            with open(out_path, "r", encoding="ascii") as fh:
                intact = json.load(fh)
            self.assertEqual(intact["verdict"], "DRY_RUN_PASS")

    def test_main_cli_paths_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rep_path = os.path.join(tmp, "cli_report.json")
            # Invalid --pids -> exit 2
            self.assertEqual(soak.main(["--pids", str(os.getpid()), "--report", rep_path]), 2)
            # Invalid --duration-sec / --poll-sec -> exit 2
            self.assertEqual(
                soak.main(["--pids", "4242", "--dry-run", "--duration-sec", "0", "--report", rep_path]),
                2,
            )
            self.assertEqual(
                soak.main(["--pids", "4242", "--dry-run", "--poll-sec", "nan", "--report", rep_path]),
                2,
            )
            # Non-dry-run exits 2 BEFORE calling run_preflight
            with mock.patch("soak_72h_ac300k.run_preflight") as mock_pf:
                rc = soak.main(["--pids", "4242", "--report", rep_path])
                self.assertEqual(rc, 2)
                mock_pf.assert_not_called()

            # --dry-run PASS writes report and exits 0
            with mock.patch(
                "soak_72h_ac300k.run_preflight",
                return_value=soak.PreflightResult(ok=True, nvme_free_gib=50.0),
            ):
                rc_ok = soak.main(["--pids", "4242,4243", "--dry-run", "--report", rep_path])
                self.assertEqual(rc_ok, 0)
            with open(rep_path, "r", encoding="ascii") as fh:
                rep_data = json.load(fh)
            self.assertEqual(rep_data["verdict"], "DRY_RUN_PASS")
            self.assertEqual(rep_data["observed_pids"], [4242, 4243])

            # --dry-run PREFLIGHT_FAIL writes report (even with NaN) and exits 1
            with mock.patch(
                "soak_72h_ac300k.run_preflight",
                return_value=soak.PreflightResult(
                    ok=False, reasons=["rtc invalid"], nvme_free_gib=math.nan
                ),
            ):
                rc_fail = soak.main(["--pids", "4242", "--dry-run", "--report", rep_path])
                self.assertEqual(rc_fail, 1)
            with open(rep_path, "r", encoding="ascii") as fh:
                rep_fail = json.load(fh)
            self.assertEqual(rep_fail["verdict"], "PREFLIGHT_FAIL")
            self.assertIsNone(rep_fail["preflight"]["nvme_free_gib"])

    def test_dry_run_report_and_signal_handler_install_restore(self) -> None:
        stop_event = threading.Event()
        prev = soak.install_signal_handlers(stop_event)
        try:
            self.assertIn(int(signal.SIGINT), prev)
            self.assertIn(int(signal.SIGTERM), prev)
            # None handler in map must be skipped cleanly
            soak.restore_signal_handlers({int(signal.SIGINT): None})
        finally:
            soak.restore_signal_handlers(prev)

        preflight = soak.PreflightResult(ok=True)
        rep = soak.run_soak_loop(
            observed_pids=[5001],
            sample_fn=lambda p: _clean_sample(p),
            invariants=soak.SoakInvariants(),
            preflight=preflight,
            stop_event=stop_event,
            duration_sec=10.0,
            poll_interval_sec=1.0,
            dry_run=True,
        )
        self.assertEqual(rep.verdict, "DRY_RUN_PASS")
        self.assertEqual(asdict(rep)["observed_pids"], [5001])


    def test_linux_readers_valid_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = os.path.join(tmp, "proc")
            sys_root = os.path.join(tmp, "sys")
            os.makedirs(os.path.join(proc_root, "4242"), exist_ok=True)
            tdir = os.path.join(sys_root, "class", "thermal")
            os.makedirs(os.path.join(tdir, "thermal_zone0"), exist_ok=True)
            os.makedirs(os.path.join(tdir, "thermal_zone1"), exist_ok=True)
            with open(os.path.join(proc_root, "meminfo"), "w", encoding="ascii") as fh:
                fh.write("MemTotal:        4096000 kB\nMemAvailable:    1024000 kB\n")
            used, avail = soak.read_meminfo_mib(proc_root)
            self.assertAlmostEqual(used, 3000.0, places=4)
            self.assertAlmostEqual(avail, 1000.0, places=4)

            with open(os.path.join(proc_root, "meminfo"), "w", encoding="ascii") as fh:
                fh.write("MemTotal:        1024 kB\nMemAvailable:    2048 kB\n")
            with self.assertRaises(ValueError):
                soak.read_meminfo_mib(proc_root)

            with open(os.path.join(tdir, "thermal_zone0", "temp"), "w", encoding="ascii") as fh:
                fh.write("42500\n")
            with open(os.path.join(tdir, "thermal_zone1", "temp"), "w", encoding="ascii") as fh:
                fh.write("68200\n")
            self.assertAlmostEqual(soak.read_max_thermal_temp_c(sys_root), 68.2, places=3)

            with open(os.path.join(tdir, "thermal_zone1", "temp"), "w", encoding="ascii") as fh:
                fh.write("nan\n")
            with self.assertRaises(ValueError):
                soak.read_max_thermal_temp_c(sys_root)

            with open(os.path.join(proc_root, "4242", "io"), "w", encoding="ascii") as fh:
                fh.write("read_bytes: 100\nwrite_bytes: 1048576\n")
            self.assertEqual(soak.read_pid_write_bytes(4242, proc_root), 1048576)
            with self.assertRaises(ValueError):
                soak.read_pid_write_bytes(0, proc_root)

            tjson = os.path.join(tmp, "telemetry.json")
            with open(tjson, "w", encoding="ascii") as fh:
                json.dump({"bion_crc32c_errors": 0, "rt_p99_ms": 0.45}, fh)
            self.assertEqual(soak.read_telemetry_file(tjson), (0, 0.45))
            with open(tjson, "w", encoding="ascii") as fh:
                fh.write('{"bion_crc32c_errors": false, "rt_p99_ms": 0.5}')
            with self.assertRaises(ValueError):
                soak.read_telemetry_file(tjson)
            with open(tjson, "w", encoding="ascii") as fh:
                fh.write('{"bion_crc32c_errors": 0, "rt_p99_ms": NaN}')
            with self.assertRaises(ValueError):
                soak.read_telemetry_file(tjson)

    def test_linux_telemetry_sampler_nvme_projection_and_regression(self) -> None:
        now = [100.0]
        written = [1024]
        sampler = soak.LinuxTelemetrySampler(
            meminfo_fn=lambda: (1500.0, 2000.0),
            temp_fn=lambda: 55.0,
            io_bytes_fn=lambda _p: written[0],
            crc_fn=lambda: 0,
            rt_p99_fn=lambda: 0.4,
            pid_alive_fn=lambda _p: True,
            incident_fn=lambda: (0, None),
            mono_fn=lambda: now[0],
        )
        s1 = sampler([999991])
        self.assertEqual(s1.nvme_written_gib_day, 0.0)
        self.assertEqual(s1.mem_available_mib, 2000.0)

        # +1 GiB over 1 day (86400s) -> 1.0 GiB/day
        now[0] += 86400.0
        written[0] += 1024 ** 3
        s2 = sampler([999991])
        self.assertAlmostEqual(s2.nvme_written_gib_day, 1.0, places=6)

        # Non-increasing clock -> NaN (fail-closed)
        s3 = sampler([999991])
        self.assertTrue(math.isnan(s3.nvme_written_gib_day))
        self.assertTrue(soak.evaluate_sample(s3, soak.SoakInvariants()))

        # Counter regression -> ValueError
        now[0] += 10.0
        written[0] -= 1
        with self.assertRaises(ValueError):
            sampler([999991])

    def test_rehearsal_hours_validation_conflicts_and_eligibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rep = os.path.join(tmp, "rep.json")
            for bad_h in ("0", "-1", "6.01", "nan", "inf"):
                rc = soak.main([
                    "--pids", "999991", "--rehearsal-hours", bad_h,
                    "--telemetry-json", os.path.join(tmp, "t.json"),
                    "--incident-dir", tmp, "--report", rep,
                ])
                self.assertEqual(rc, 2)
            # Conflicting flags -> rc=2
            self.assertEqual(
                soak.main(["--pids", "999991", "--dry-run", "--rehearsal-hours", "1", "--report", rep]),
                2,
            )
            self.assertEqual(
                soak.main(["--pids", "999991", "--live", "--rehearsal-hours", "1", "--report", rep]),
                2,
            )
            self.assertEqual(
                soak.main([
                    "--pids", "999991", "--rehearsal-hours", "1", "--duration-sec", "60",
                    "--telemetry-json", os.path.join(tmp, "t.json"), "--incident-dir", tmp, "--report", rep,
                ]),
                2,
            )
            # Missing telemetry/incident in rehearsal -> rc=2
            self.assertEqual(
                soak.main(["--pids", "999991", "--rehearsal-hours", "2", "--report", rep]),
                2,
            )

        pf_ok = soak.PreflightResult(ok=True)
        stop = threading.Event()
        sample_ok = soak.SoakSample(1.0, [999991], [999991], 1200.0, 50.0, 1.0, 0, 0.3, 0, mem_available_mib=2100.0)
        # Rehearsal mode: rehearsal_only=True, official_72h_pass_eligible=False, thresholds unchanged
        rep_reh = soak.run_soak_loop(
            [999991], lambda _p: sample_ok, soak.SoakInvariants(), pf_ok, stop,
            duration_sec=0.0, poll_interval_sec=0.01, dry_run=False, rehearsal_hours=6.0,
        )
        self.assertEqual(rep_reh.verdict, "PASS")
        self.assertEqual(rep_reh.mode, "rehearsal")
        self.assertTrue(rep_reh.rehearsal_only)
        self.assertEqual(rep_reh.rehearsal_hours, 6.0)
        self.assertFalse(rep_reh.official_72h_pass_eligible)
        self.assertEqual(rep_reh.min_mem_available_mib, 2100.0)

        # Rehearsal mode must NOT relax thresholds (Temp >= 75.0 C fails)
        sample_hot = soak.SoakSample(1.0, [999991], [999991], 1200.0, 75.0, 1.0, 0, 0.3, 0)
        rep_hot = soak.run_soak_loop(
            [999991], lambda _p: sample_hot, soak.SoakInvariants(), pf_ok, stop,
            duration_sec=0.0, poll_interval_sec=0.01, dry_run=False, rehearsal_hours=1.0,
        )
        self.assertEqual(rep_hot.verdict, "FAIL")
        self.assertTrue(rep_hot.rehearsal_only)
        self.assertFalse(rep_hot.official_72h_pass_eligible)

        # Live 72h mode: official_72h_pass_eligible=True only when duration_sec >= 72h
        now = [0.0]

        def adv_mono() -> float:
            now[0] += 300000.0
            return now[0]

        rep_72 = soak.run_soak_loop(
            [999991], lambda _p: sample_ok, soak.SoakInvariants(), pf_ok, stop,
            duration_sec=float(soak.DEFAULT_DURATION_SEC), poll_interval_sec=0.01,
            dry_run=False, mono_fn=adv_mono,
        )
        self.assertEqual(rep_72.verdict, "PASS")
        self.assertEqual(rep_72.mode, "live_72h")
        self.assertFalse(rep_72.rehearsal_only)
        self.assertTrue(rep_72.official_72h_pass_eligible)

        # Telemetry read exception fails closed
        def boom(_p: list) -> soak.SoakSample:
            raise OSError("proc unreadable")

        rep_err = soak.run_soak_loop(
            [999991], boom, soak.SoakInvariants(), pf_ok, stop,
            duration_sec=10.0, poll_interval_sec=0.01, dry_run=False, rehearsal_hours=1.0,
        )
        self.assertEqual(rep_err.verdict, "FAIL")
        self.assertEqual(rep_err.stop_reason, "telemetry_error")
        self.assertTrue(any("telemetry_read_failed" in b for b in rep_err.breaches))



class TestSoakRehearsalFix1(unittest.TestCase):
    def test_live_72h_interrupted_or_failed_not_official_eligible(self) -> None:
        ev = threading.Event()
        ev.set()
        preflight = soak.PreflightResult(ok=True, reasons=[], nvme_free_gib=100.0)
        rep_int = soak.run_soak_loop(
            observed_pids=[1234],
            invariants=soak.SoakInvariants(),
            preflight=preflight,
            sample_fn=lambda pids: soak.SoakSample(
                ts_mono_sec=1.0,
                observed_pids=pids,
                alive_pids=pids,
                ram_used_mib=900.0,
                temp_c=50.0,
                nvme_written_gib_day=1.0,
                bion_crc32c_errors=0,
                rt_p99_ms=0.3,
                incident_count=0,
                incident_scan_error=None,
                mem_available_mib=2500.0,
            ),
            dry_run=False,
            duration_sec=float(soak.DEFAULT_DURATION_SEC),
            poll_interval_sec=1.0,
            stop_event=ev,
            mono_fn=lambda: 100.0,
            epoch_fn=lambda: 1000.0,
        )
        self.assertEqual(rep_int.verdict, "INTERRUPTED")
        self.assertFalse(rep_int.official_72h_pass_eligible)

        ev2 = threading.Event()
        rep_fail = soak.run_soak_loop(
            observed_pids=[1234],
            invariants=soak.SoakInvariants(),
            preflight=preflight,
            sample_fn=lambda _pids: (_ for _ in ()).throw(OSError("io gone")),
            dry_run=False,
            duration_sec=float(soak.DEFAULT_DURATION_SEC),
            poll_interval_sec=1.0,
            stop_event=ev2,
            mono_fn=lambda: 100.0,
            epoch_fn=lambda: 1000.0,
        )
        self.assertEqual(rep_fail.verdict, "FAIL")
        self.assertFalse(rep_fail.official_72h_pass_eligible)

    def test_dead_pid_triggers_invariant_breach_not_telemetry_error(self) -> None:
        calls = {"n": 0}

        def alive_fn(pid: int) -> bool:
            return calls["n"] == 0

        def io_fn(pid: int) -> int:
            if not alive_fn(pid):
                raise FileNotFoundError(f"/proc/{pid}/io missing")
            return 4096

        t_vals = iter([10.0, 20.0])
        sampler = soak.LinuxTelemetrySampler(
            telemetry_path="",
            incident_dir="",
            meminfo_fn=lambda: (950.0, 2400.0),
            temp_fn=lambda: 52.0,
            io_bytes_fn=io_fn,
            pid_alive_fn=alive_fn,
            crc_fn=lambda: 0,
            rt_p99_fn=lambda: 0.4,
            incident_fn=lambda: (0, None),
            mono_fn=lambda: next(t_vals),
        )
        s0 = sampler([777])
        self.assertEqual(s0.alive_pids, [777])
        calls["n"] = 1
        s1 = sampler([777])
        self.assertEqual(s1.alive_pids, [])
        self.assertEqual(s1.ram_used_mib, 950.0)
        self.assertEqual(s1.temp_c, 52.0)

    def test_telemetry_file_rejects_symlink_dir_and_oversize(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises((OSError, ValueError)):
                soak.read_telemetry_file(td)
            real_f = os.path.join(td, "t.json")
            with open(real_f, "w", encoding="utf-8") as fh:
                fh.write('{"bion_crc32c_errors": 0, "rt_p99_ms": 0.2}')
            sym = os.path.join(td, "sym.json")
            os.symlink(real_f, sym)
            with self.assertRaises((OSError, ValueError)):
                soak.read_telemetry_file(sym)
            big_f = os.path.join(td, "big.json")
            with open(big_f, "w", encoding="utf-8") as fh:
                fh.write(" " * (1048576 + 16))
            with self.assertRaises(ValueError):
                soak.read_telemetry_file(big_f)



    def test_block_stat_fallback_when_proc_io_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proc_root = os.path.join(td, "proc")
            sys_root = os.path.join(td, "sys")
            os.makedirs(os.path.join(proc_root, "self"), exist_ok=True)
            # Omit proc/self/io to simulate Linux 5.10 kernel without CONFIG_TASK_IO_ACCOUNTING
            block_dir = os.path.join(sys_root, "block", "nvme0n1")
            os.makedirs(block_dir, exist_ok=True)
            stat_path = os.path.join(block_dir, "stat")
            with open(stat_path, "w", encoding="ascii") as fh:
                fh.write("10 0 100 1 20 0 1000 2 0 3 4\n")

            clock = [100.0]
            sampler = soak.LinuxTelemetrySampler(
                proc_root=proc_root,
                sys_root=sys_root,
                nvme_block_dev="nvme0n1",
                meminfo_fn=lambda: (500.0, 3300.0),
                temp_fn=lambda: 48.0,
                crc_fn=lambda: 0,
                rt_p99_fn=lambda: 0.05,
                pid_alive_fn=lambda pid: pid in (101, 102),
                incident_fn=lambda: (0, None),
                mono_fn=lambda: clock[0],
            )
            s1 = sampler([101, 102])
            self.assertEqual(s1.alive_pids, [101, 102])
            self.assertEqual(s1.nvme_written_gib_day, 0.0)

            # Advance 86400s and add 2 GiB (4194304 sectors of 512B)
            clock[0] = 100.0 + 86400.0
            with open(stat_path, "w", encoding="ascii") as fh:
                fh.write("10 0 100 1 20 0 4195304 2 0 3 4\n")
            s2 = sampler([101, 102])
            self.assertEqual(s2.alive_pids, [101, 102])
            self.assertAlmostEqual(s2.nvme_written_gib_day, 2.0, places=6)

            # Regression in block stat must fail closed
            clock[0] = 100.0 + 2.0 * 86400.0
            with open(stat_path, "w", encoding="ascii") as fh:
                fh.write("10 0 100 1 20 0 100 2 0 3 4\n")
            with self.assertRaises(ValueError):
                sampler([101, 102])

    def test_proc_self_io_present_preserves_toctou_dead_pid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proc_root = os.path.join(td, "proc")
            os.makedirs(os.path.join(proc_root, "self"), exist_ok=True)
            with open(os.path.join(proc_root, "self", "io"), "w", encoding="ascii") as fh:
                fh.write("write_bytes: 0\n")
            # PID 101 has /proc/101/io; PID 102 vanished (TOCTOU) -> must be dropped from alive_pids
            os.makedirs(os.path.join(proc_root, "101"), exist_ok=True)
            with open(os.path.join(proc_root, "101", "io"), "w", encoding="ascii") as fh:
                fh.write("write_bytes: 4096\n")

            sampler = soak.LinuxTelemetrySampler(
                proc_root=proc_root,
                meminfo_fn=lambda: (500.0, 3300.0),
                temp_fn=lambda: 48.0,
                crc_fn=lambda: 0,
                rt_p99_fn=lambda: 0.05,
                pid_alive_fn=lambda pid: pid in (101, 102),
                incident_fn=lambda: (0, None),
                mono_fn=lambda: 100.0,
            )
            s1 = sampler([101, 102])
            self.assertEqual(s1.alive_pids, [101])

    def test_read_block_write_bytes_and_cli_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for bad_dev in ("", ".", "..", "../sda", "/dev/nvme0n1", "nvme0n1\n", "nvme0n1\x00", "nvme 0"):
                with self.assertRaises(ValueError):
                    soak.read_block_write_bytes(bad_dev, sys_root=td)
            # CLI --nvme-block-dev validation must exit 2
            rc = soak.main([
                "--pids", "99999",
                "--dry-run",
                "--nvme-block-dev", "../sda",
                "--report", os.path.join(td, "rep.json"),
            ])
            self.assertEqual(rc, 2)

            # Missing stat file fails closed
            with self.assertRaises(FileNotFoundError):
                soak.read_block_write_bytes("nvme0n1", sys_root=td)

            block_dir = os.path.join(td, "block", "nvme0n1")
            os.makedirs(block_dir, exist_ok=True)
            stat_path = os.path.join(block_dir, "stat")
            for bad_line in ("1 2 3\n", "0 0 0 0 0 0 -5 0\n", "0 0 0 0 0 0 abc 0\n", "0 0 0 0 0 0 +10 0\n"):
                with open(stat_path, "w", encoding="ascii") as fh:
                    fh.write(bad_line)
                with self.assertRaises(ValueError):
                    soak.read_block_write_bytes("nvme0n1", sys_root=td)

            # Symlink leaf stat must fail closed via O_NOFOLLOW
            real_stat = os.path.join(td, "real_stat")
            with open(real_stat, "w", encoding="ascii") as fh:
                fh.write("10 0 100 1 20 0 1000 2 0 3 4\n")
            os.unlink(stat_path)
            os.symlink(real_stat, stat_path)
            with self.assertRaises(OSError):
                soak.read_block_write_bytes("nvme0n1", sys_root=td)


if __name__ == "__main__":
    unittest.main()
