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


if __name__ == "__main__":
    unittest.main()
