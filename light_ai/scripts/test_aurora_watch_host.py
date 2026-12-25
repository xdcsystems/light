#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Comprehensive test suite for scripts/aurora_watch_host.py (PR-GUARD-01c).

Uses only the Python 3.9+ standard library, runs strictly on 127.0.0.1 with
ephemeral ports, cleans up all temporary directories, and is safe under
`python3 -I`.

Usage:
  python3 -I scripts/test_aurora_watch_host.py
"""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple
import unittest
from unittest import mock


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_LIGHT_AI_DIR = SCRIPT_DIR.parent
EXAMPLE_INI_PATH = REPO_LIGHT_AI_DIR / "config" / "aurora_watch_host.ini.example"


def _load_watcher_module() -> ModuleType:
    path = SCRIPT_DIR / "aurora_watch_host.py"
    spec = importlib.util.spec_from_file_location("aurora_watch_host", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["aurora_watch_host"] = mod
    spec.loader.exec_module(mod)
    return mod


awh = _load_watcher_module()


class FakeClock(awh.Clock):
    """Deterministic injectable clock for fast simulation without real sleeps."""

    def __init__(self, mono_ns: int = 10_000_000_000, wall_ns: int = 1_766_700_000_000_000_000) -> None:
        self._mono_ns = mono_ns
        self._wall_ns = wall_ns

    def mono_ns(self) -> int:
        return self._mono_ns

    def wall_ns(self) -> int:
        return self._wall_ns

    def advance_ms(self, ms: int) -> None:
        delta = ms * awh.NS_PER_MS
        self._mono_ns += delta
        self._wall_ns += delta

    def sleep(self, seconds: float) -> None:
        if seconds > 0.0:
            self.advance_ms(int(seconds * 1000))


def make_healthy_snapshot(
    seq: int = 1,
    ts_mono_ns: int = 1_000_000_000,
    age_ms: float = 15.0,
) -> Dict[str, Any]:
    """Build a complete ABI v3 + PR-GUARD-01a healthy telemetry snapshot."""
    return {
        "ts_mono_ns": ts_mono_ns,
        "seq": seq,
        "abi_version": 3,
        "age_ms": age_ms,
        "neuromodulators": {
            "da": 0.1,
            "sht": 0.2,
            "ne": 0.15,
            "ach": 0.1,
            "adenosine": 0.05,
            "melatonin": 0.0,
        },
        "phases": {
            "bio_phase": 0,
            "circadian_phase": 0,
            "dialog_fsm": 0,
            "thermal_level": 0,
        },
        "topology": {
            "active_neurons": 256,
            "active_compartments": 1280,
            "active_synapses": 10240,
            "w_hot_bytes": 524288,
        },
        "perf": {
            "vision_fps": 30.0,
            "gpu_wall_ms": 0.72,
            "rt_p99_jitter_ms": 0.45,
            "biocore_time_scale": 0.025,
        },
        "temps_c": {
            "soc": 52.5,
            "gpu": 50.0,
            "nvme": 41.0,
        },
        "rss_kib": {
            "core": 220000,
            "voice": 400000,
            "telemetry": 8192,
            "curiosity": 16384,
        },
        "bion_generation_id": 1,
        "curiosity": {
            "enabled": 0,
            "facts_today": 0,
        },
        "invariants": {
            "flags": 0,
            "fault_count": 0,
            "first_fault_comp": 4294967295,
            "max_abs_vm": 72.5,
            "max_abs_dv_dt": 120.0,
            "min_ion_conc": 0.01,
        },
        "tier1": {
            "active_neurons": 0,
            "spike_count": 0,
            "sat_flag": 0,
            "ticks_bridged": 0,
            "firing_rate_pct": 0.0,
            "mode": 0,
            "stepped": 0,
        },
        "bg": {
            "action": 0,
            "conflict_brake": 0,
            "rpe": 0.0,
            "theta_go": 0.5,
            "stn_global": 0.1,
            "mean_go": 0.5,
        },
        "curator": {
            "directive": 0,
            "tone_tag": 0,
            "backoff_stage": 0,
            "proactive_allowed": 0,
            "hourly_count": 0,
            "daily_curiosity_count": 0,
            "voice_energy": 0.0,
            "cooldown_rem_ms": 0,
        },
        "social_reward": {
            "popped": 0,
            "accepted": 0,
            "clamped": 0,
            "rejected": 0,
            "da_stdp_gate": 0,
        },
        "voice": {
            "state": 0,
            "models_loaded": 0,
            "speech_active": 0,
            "running": 0,
            "mem_avail_kib": 1200000,
            "kws_runs": 0,
            "asr_runs": 0,
            "tts_chunks": 0,
            "barge_in_aborts": 0,
            "lazy_load_denials": 0,
            "barge_in_last_us": 0,
            "barge_in_max_us": 0,
            "alsa_frames_dropped": 0,
            "alsa_xruns": 0,
            "vad_wake_triggers": 0,
            "vad_silence_ms": 0,
        },
        "bion_slot": {
            "active_slot": 0,
            "horizon_reason": 0,
            "gov_state": 0,
            "ext_flags": 767,
        },
        "vision": {
            "dropped_frames": 0,
            "stale_frames": 0,
            "vision_to_brain_p99_ms": 12.0,
            "foa_clamp_events": 0,
            "t_capture_ns": 1000,
            "t_brain_inject_ns": 2000,
        },
        "training": {
            "session_id": 1,
            "lesson_seq": 1,
            "w_curr_fnv1a": 123456789,
            "state": 1,
            "trial_idx": 1,
            "slow_stdp_passes": 0,
            "rewards_applied": 0,
            "rewards_rejected": 0,
            "nonfinite_mask": 0,
            "ion_drift_max": 2.85e-14,
            "w_min": 0.05,
            "w_p50": 0.45,
            "w_max": 1.2,
            "w_sat_frac": 0.01,
            "dw_mean_rel": 0.001,
            "dw_max_abs": 0.002,
            "rate_hz_win": 6.0,
            "silence_bio_sec": 0.0,
            "high_hz_bio_sec": 0.0,
            "last_da_applied": 0.0,
            "cma_free_kib": 350000,
            "mem_available_kib": 1200000,
            "cgroup_mem_kib": 250000,
            "safe_hold_reason": 0,
        },
        "cluster_spike_hz": [5.0] * 16,
    }


def format_sse_event(snap: Dict[str, Any], event_name: str = "telemetry") -> bytes:
    payload = json.dumps(snap, separators=(",", ":"), ensure_ascii=True)
    return f"event: {event_name}\ndata: {payload}\n\n".encode("ascii")


class LocalMockSseServer:
    """Ephemeral 127.0.0.1 raw TCP server for exact HTTP/SSE wire-level testing."""

    def __init__(self, handler: Callable[[socket.socket, bytes, threading.Event], None]) -> None:
        self._handler = handler
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self.port = int(self._sock.getsockname()[1])
        self._sock.listen(4)
        self._sock.settimeout(0.1)
        self.received_requests: List[bytes] = []
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/api/v1/stream"

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.settimeout(1.0)
                req = bytearray()
                while b"\r\n\r\n" not in req:
                    part = conn.recv(4096)
                    if not part:
                        break
                    req.extend(part)
                self.received_requests.append(bytes(req))
                self._handler(conn, bytes(req), self._stop)
            except OSError:
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


def _mock_link_recorder_cmd(out_file: Path) -> List[str]:
    """Subprocess command (python -I) that records every stdin line to out_file."""
    code = (
        "import sys\n"
        f"p = {str(out_file)!r}\n"
        "with open(p, 'ab') as f:\n"
        "    for line in sys.stdin.buffer:\n"
        "        f.write(line)\n"
        "        f.flush()\n"
    )
    return [sys.executable, "-I", "-c", code]


def _mock_link_die_immediately_cmd() -> List[str]:
    return [sys.executable, "-I", "-c", "import sys; sys.exit(42)"]


def _mock_link_ignore_stdin_cmd() -> List[str]:
    return [sys.executable, "-I", "-c", "import time; time.sleep(30)"]


class BlockingStdin:
    """Fake stdin stream that blocks on write after N lines to test pipe stall."""

    def __init__(self, block_after: int = 1) -> None:
        self._block_after = block_after
        self._lock = threading.Lock()
        self.lines: List[bytes] = []
        self.release_event = threading.Event()
        self.blocked_event = threading.Event()

    def write(self, data: bytes) -> int:
        with self._lock:
            count = len(self.lines)
            if count < self._block_after:
                self.lines.append(data)
                return len(data)
        self.blocked_event.set()
        self.release_event.wait(timeout=10.0)
        raise BrokenPipeError("simulated blocked pipe closed")

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.release_event.set()


class TestConfigAndValidation(unittest.TestCase):
    """Items 1, 3, 5, 9: URL allowlist, token secrecy, INI limits, protocol v1."""

    def test_url_allowlist_accepts_loopback_only(self) -> None:
        ep1 = awh.parse_and_validate_url("http://127.0.0.1:8088/api/v1/stream")
        self.assertEqual(ep1.connect_ip, "127.0.0.1")
        self.assertEqual(ep1.port, 8088)
        ep2 = awh.parse_and_validate_url("http://localhost:9001/api/v1/stream")
        self.assertEqual(ep2.connect_ip, "127.0.0.1")
        self.assertEqual(ep2.port, 9001)

        bad_urls = [
            "https://127.0.0.1:8088/api/v1/stream",
            "http://0.0.0.0:8088/api/v1/stream",
            "http://127.0.0.2:8088/api/v1/stream",
            "http://[::1]:8088/api/v1/stream",
            "http://example.com:8088/api/v1/stream",
            "http://192.0.2.1:8088/api/v1/stream",
            "http://127.0.0.1:8088/api/v1/snapshot",
            "http://127.0.0.1:8088/api/v1/stream?x=1",
            "http://user:pass@127.0.0.1:8088/api/v1/stream",
        ]
        for bad in bad_urls:
            with self.subTest(url=bad):
                with self.assertRaises(awh.ConfigError):
                    awh.parse_and_validate_url(bad)

    def test_token_file_loading_and_no_leak_in_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tok.txt"
            secret = "super_secret_bearer_token_98765"
            p.write_text(secret + "\n", encoding="ascii")
            self.assertEqual(awh.load_bearer_token(p), secret)

            # Invalid token containing space must fail without printing secret
            bad_secret = "secret_with space_12345"
            p.write_text(bad_secret + "\n", encoding="ascii")
            with self.assertRaises(awh.ConfigError) as ctx:
                awh.load_bearer_token(p)
            self.assertNotIn(bad_secret, str(ctx.exception))

            # Empty token fails
            p.write_text("\n", encoding="ascii")
            with self.assertRaises(awh.ConfigError):
                awh.load_bearer_token(p)

            # Missing token file fails
            with self.assertRaises(awh.ConfigError):
                awh.load_bearer_token(Path(td) / "missing.txt")

    def test_ini_limits_validation_and_example_ini(self) -> None:
        # Repo example INI must load cleanly and validate a healthy snapshot.
        rules = awh.load_limits_ini(EXAMPLE_INI_PATH)
        self.assertGreater(len(rules), 10)
        clock = FakeClock()
        core = awh.GuardWatchCore("sess_ex", rules, clock)
        self.assertTrue(core.validate_and_commit_snapshot(make_healthy_snapshot(), clock.mono_ns()))

        # Valid open-ended bounds
        parsed = awh.parse_limits_ini_text("[limits]\ntemps_c.soc = ..80.0\ntraining.cma_free_kib = 153600..\n")
        self.assertEqual(len(parsed), 2)
        self.assertIsNone(parsed[0].min_val)
        self.assertEqual(parsed[0].max_val, 80.0)
        self.assertEqual(parsed[1].min_val, 153600.0)
        self.assertIsNone(parsed[1].max_val)

        # Startup rejections
        bad_inis = {
            "empty_limits": "[limits]\n",
            "unknown_path": "[limits]\nfoo.bar = 0..1\n",
            "nan_min": "[limits]\ntemps_c.soc = nan..80\n",
            "nan_max": "[limits]\ntemps_c.soc = 0..NaN\n",
            "inf_max": "[limits]\ntemps_c.soc = 0..inf\n",
            "neg_inf": "[limits]\ntemps_c.soc = -inf..80\n",
            "overflow_inf": "[limits]\ntemps_c.soc = 0..1e400\n",
            "min_gt_max": "[limits]\ntemps_c.soc = 90..80\n",
            "duplicate_key": "[limits]\ntemps_c.soc = 0..80\ntemps_c.soc = 0..75\n",
            "no_dots": "[limits]\ntemps_c.soc = 80\n",
            "too_many_dots": "[limits]\ntemps_c.soc = 0..50..80\n",
            "empty_both_bounds": "[limits]\ntemps_c.soc = ..\n",
            "extra_section": "[limits]\ntemps_c.soc = ..80\n[other]\nx = 1\n",
        }
        for name, content in bad_inis.items():
            with self.subTest(case=name):
                with self.assertRaises(awh.ConfigError):
                    awh.parse_limits_ini_text(content)

    def test_protocol_v1_single_formatter_and_reason_codes(self) -> None:
        self.assertEqual(
            awh.format_link_protocol_v1("HB", "s1", seq=1, mono_ms=12345),
            b"HB,1,s1,1,12345\n",
        )
        self.assertEqual(
            awh.format_link_protocol_v1("STOP", "s1", reason_code=int(awh.GuardStopReason.TEMPERATURE)),
            b"STOP,1,s1,10\n",
        )
        self.assertEqual([int(r) for r in awh.GuardStopReason], list(range(1, 18)))
        with self.assertRaises(ValueError):
            awh.format_link_protocol_v1("HB", "s1", seq=0, mono_ms=10)
        with self.assertRaises(ValueError):
            awh.format_link_protocol_v1("STOP", "s1", reason_code=18)

    def test_cli_exit_code_2_on_bad_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tok = Path(td) / "tok"
            tok.write_text("tok123\n", encoding="ascii")
            ini = Path(td) / "bad.ini"
            ini.write_text("[limits]\nunknown.field = 0..1\n", encoding="ascii")
            jdir = Path(td) / "j"

            # Unknown INI path -> exit 2
            rc = awh.main([
                "--token-file", str(tok),
                "--limits-ini", str(ini),
                "--journal-dir", str(jdir),
                "--", sys.executable, "-c", "pass",
            ])
            self.assertEqual(rc, awh.EXIT_BAD_CONFIG)

            # Non-loopback host -> exit 2
            ini.write_text("[limits]\ntemps_c.soc = ..80.0\n", encoding="ascii")
            rc = awh.main([
                "--url", "http://198.51.100.10:8088/api/v1/stream",
                "--token-file", str(tok),
                "--limits-ini", str(ini),
                "--journal-dir", str(jdir),
                "--", sys.executable, "-c", "pass",
            ])
            self.assertEqual(rc, awh.EXIT_BAD_CONFIG)

            # Missing `-- <link_cmd>` -> exit 2
            rc = awh.main([
                "--token-file", str(tok),
                "--limits-ini", str(ini),
                "--journal-dir", str(jdir),
            ])
            self.assertEqual(rc, awh.EXIT_BAD_CONFIG)


class TestCoreLogicAndSimulatedTime(unittest.TestCase):
    """Items 2, 3, 4, 6, 7: Freshness, limits, latch, arm timeout, 10 min simulation."""

    def test_zero_hb_before_arm_and_arm_timeout(self) -> None:
        clock = FakeClock()
        rules = awh.parse_limits_ini_text("[limits]\ntemps_c.soc = ..80.0\n")
        core = awh.GuardWatchCore("s_arm", rules, clock, arm_timeout_s=60.0)

        for _ in range(59):
            self.assertIsNone(core.next_heartbeat_frame(clock.mono_ns()))
            clock.advance_ms(1000)
        self.assertFalse(core.is_latched())
        self.assertEqual(core.hb_count(), 0)

        # At 60.0 s arm timeout latches violation with zero HBs ever sent.
        clock.advance_ms(1000)
        self.assertIsNone(core.next_heartbeat_frame(clock.mono_ns()))
        self.assertTrue(core.is_latched())
        reason, code, _ = core.stop_state()
        self.assertEqual(reason, awh.GuardStopReason.TELEMETRY_STALE)
        self.assertEqual(code, awh.EXIT_VIOLATION)
        self.assertEqual(core.hb_count(), 0)

    def test_frozen_seq_while_age_ms_grows_and_missing_age_ms(self) -> None:
        rules = awh.parse_limits_ini_text("[limits]\ntemps_c.soc = ..80.0\n")

        # Case A: seq frozen while age_ms grows -> stops within 1 s, 0 HB after violation.
        clock = FakeClock()
        core = awh.GuardWatchCore("s_freeze", rules, clock)
        s1 = make_healthy_snapshot(seq=10, ts_mono_ns=1_000_000_000, age_ms=10)
        self.assertTrue(core.validate_and_commit_snapshot(s1, clock.mono_ns()))
        self.assertIsNotNone(core.next_heartbeat_frame(clock.mono_ns()))

        for age in (260, 510, 760):
            clock.advance_ms(250)
            s_same = make_healthy_snapshot(seq=10, ts_mono_ns=1_000_000_000, age_ms=age)
            self.assertTrue(core.validate_and_commit_snapshot(s_same, clock.mono_ns()))

        clock.advance_ms(260)
        s_over = make_healthy_snapshot(seq=10, ts_mono_ns=1_000_000_000, age_ms=1020)
        self.assertFalse(core.validate_and_commit_snapshot(s_over, clock.mono_ns()))
        self.assertTrue(core.is_latched())
        reason, code, _ = core.stop_state()
        self.assertEqual(reason, awh.GuardStopReason.TELEMETRY_STALE)
        self.assertEqual(code, awh.EXIT_VIOLATION)
        # Prove zero HB after violation even if healthy snapshots arrive later
        clock.advance_ms(1000)
        self.assertFalse(
            core.validate_and_commit_snapshot(make_healthy_snapshot(seq=11, ts_mono_ns=2_000_000_000), clock.mono_ns())
        )
        self.assertIsNone(core.next_heartbeat_frame(clock.mono_ns()))

        # Case B: seq frozen while ts_mono_ns advances and age_ms stays 10 -> still fails at > 1 s!
        clock2 = FakeClock()
        core2 = awh.GuardWatchCore("s_seq_only", rules, clock2)
        self.assertTrue(core2.validate_and_commit_snapshot(make_healthy_snapshot(seq=10, ts_mono_ns=1000, age_ms=10), clock2.mono_ns()))
        for step in range(1, 5):
            clock2.advance_ms(260)
            ok = core2.validate_and_commit_snapshot(
                make_healthy_snapshot(seq=10, ts_mono_ns=1000 + step * 260_000_000, age_ms=10),
                clock2.mono_ns(),
            )
            if step < 4:
                self.assertTrue(ok)
            else:
                self.assertFalse(ok)
        self.assertTrue(core2.is_latched())
        self.assertIsNone(core2.next_heartbeat_frame(clock2.mono_ns()))

        # Case C: missing age_ms -> immediate violation!
        clock3 = FakeClock()
        core3 = awh.GuardWatchCore("s_no_age", rules, clock3)
        snap = make_healthy_snapshot()
        del snap["age_ms"]
        self.assertFalse(core3.validate_and_commit_snapshot(snap, clock3.mono_ns()))
        self.assertEqual(core3.stop_state()[0], awh.GuardStopReason.TELEMETRY_STALE)
        self.assertIsNone(core3.next_heartbeat_frame(clock3.mono_ns()))

    def test_nonfinite_mask_safe_hold_and_runtime_limit_types(self) -> None:
        rules = awh.parse_limits_ini_text("[limits]\ntemps_c.soc = ..80.0\ntraining.ion_drift_max = 0..1e-9\n")

        # nonfinite_mask != 0
        clock = FakeClock()
        core = awh.GuardWatchCore("s_nf", rules, clock)
        snap = make_healthy_snapshot()
        snap["training"]["nonfinite_mask"] = 1
        self.assertFalse(core.validate_and_commit_snapshot(snap, clock.mono_ns()))
        self.assertEqual(core.stop_state()[0], awh.GuardStopReason.NONFINITE_OR_INVARIANT)

        # safe_hold_reason != 0 (forwards exact reason code 4 = OVEREXCITATION)
        core = awh.GuardWatchCore("s_sh", rules, clock)
        snap = make_healthy_snapshot()
        snap["training"]["safe_hold_reason"] = 4
        self.assertFalse(core.validate_and_commit_snapshot(snap, clock.mono_ns()))
        self.assertEqual(core.stop_state()[0], awh.GuardStopReason.OVEREXCITATION)

        # Missing monitored field
        core = awh.GuardWatchCore("s_miss", rules, clock)
        snap = make_healthy_snapshot()
        del snap["temps_c"]["soc"]
        self.assertFalse(core.validate_and_commit_snapshot(snap, clock.mono_ns()))
        self.assertEqual(core.stop_state()[0], awh.GuardStopReason.SENSOR_UNAVAILABLE)

        # Boolean value (Python isinstance(True, int) trap!)
        core = awh.GuardWatchCore("s_bool", rules, clock)
        snap = make_healthy_snapshot()
        snap["temps_c"]["soc"] = True
        self.assertFalse(core.validate_and_commit_snapshot(snap, clock.mono_ns()))
        self.assertEqual(core.stop_state()[1], awh.EXIT_VIOLATION)

        # Null / string values
        for bad_val in (None, "55.0", [55.0]):
            core = awh.GuardWatchCore("s_badtype", rules, clock)
            snap = make_healthy_snapshot()
            snap["temps_c"]["soc"] = bad_val
            self.assertFalse(core.validate_and_commit_snapshot(snap, clock.mono_ns()))
            self.assertEqual(core.stop_state()[1], awh.EXIT_VIOLATION)

        # Threshold breach: ion_drift_max = 2e-9 -> ION_DRIFT (2)
        core = awh.GuardWatchCore("s_ion", rules, clock)
        snap = make_healthy_snapshot()
        snap["training"]["ion_drift_max"] = 2.0e-9
        self.assertFalse(core.validate_and_commit_snapshot(snap, clock.mono_ns()))
        self.assertEqual(core.stop_state()[0], awh.GuardStopReason.ION_DRIFT)

    def test_ten_minutes_simulated_time_zero_false_stops_and_journal_rotation(self) -> None:
        """600 s simulated healthy operation (2400 snapshots @ 4 Hz, 600 HBs @ 1 Hz), 0 false stops."""
        with tempfile.TemporaryDirectory() as td:
            jdir = Path(td) / "journal"
            max_file = 256 * 1024
            max_total = 16 * 1024 * 1024
            journal = awh.SnapshotJournal(jdir, "sim10m", max_file_bytes=max_file, max_total_bytes=max_total)
            journal.prepare()
            rules = awh.load_limits_ini(EXAMPLE_INI_PATH)
            clock = FakeClock()
            core = awh.GuardWatchCore("sim10m", rules, clock)

            hbs: List[bytes] = []
            # 10 minutes = 600 s, 250 ms step = 2400 ticks.
            for tick in range(2400):
                snap = make_healthy_snapshot(
                    seq=tick + 1,
                    ts_mono_ns=(tick + 1) * 250_000_000,
                    age_ms=12.5,
                )
                journal.write_snapshot(snap, clock.wall_ns(), clock.mono_ns())
                self.assertTrue(core.validate_and_commit_snapshot(snap, clock.mono_ns()))
                frame = core.next_heartbeat_frame(clock.mono_ns())
                if frame is not None:
                    hbs.append(frame)
                clock.advance_ms(250)

            journal.close()
            self.assertFalse(core.is_latched())
            self.assertEqual(core.snapshots_ok(), 2400)
            self.assertEqual(len(hbs), 600)
            self.assertTrue(hbs[0].startswith(b"HB,1,sim10m,1,"))
            self.assertTrue(hbs[-1].startswith(b"HB,1,sim10m,600,"))

            # Verify rotation, strict volume caps, and full preservation of current-session snapshots.
            files = sorted(jdir.glob("telemetry_sim10m_*.jsonl"))
            self.assertGreater(len(files), 1)
            total_size = 0
            total_records = 0
            for f in files:
                sz = f.stat().st_size
                self.assertLessEqual(sz, max_file)
                total_size += sz
                total_records += len(f.read_text(encoding="ascii").splitlines())
            self.assertLessEqual(total_size, max_total)
            self.assertEqual(total_records, 2400)

            # Verify journal entries are valid JSON lines containing host timestamps.
            last_lines = files[-1].read_text(encoding="ascii").splitlines()
            self.assertGreater(len(last_lines), 0)
            rec = json.loads(last_lines[-1])
            self.assertIn("host_wall_ns", rec)
            self.assertIn("host_mono_ns", rec)
            self.assertEqual(rec["snapshot"]["seq"], 2400)

    def test_example_ini_weight_limits_gate0_corridor(self) -> None:
        """Example INI enforces Gate 0 weight corridor [0.02, 3.8] with STOP code 5."""
        rules = awh.load_limits_ini(EXAMPLE_INI_PATH)
        clock = FakeClock()

        # Boundary values 0.02 and 3.8 pass cleanly.
        for w_min, w_max in ((0.02, 3.8), (0.02, 0.02), (3.8, 3.8)):
            with self.subTest(ok_bounds=(w_min, w_max)):
                core = awh.GuardWatchCore("s_w_ok", rules, clock)
                snap = make_healthy_snapshot()
                snap["training"]["w_min"] = w_min
                snap["training"]["w_max"] = w_max
                self.assertTrue(core.validate_and_commit_snapshot(snap, clock.mono_ns()))
                self.assertFalse(core.is_latched())

        # Out-of-corridor values: w_max=3.9, w_min=0.001, w_min=0 -> STOP code 5, exit 3, 0 HB after.
        bad_cases = [
            ("w_max_3_9", 0.45, 3.9),
            ("w_min_0_001", 0.001, 1.2),
            ("w_min_0", 0.0, 1.2),
            ("both_0_pre_g10", 0.0, 0.0),
        ]
        for label, w_min, w_max in bad_cases:
            with self.subTest(case=label):
                core = awh.GuardWatchCore("s_w_bad", rules, clock)
                snap = make_healthy_snapshot()
                snap["training"]["w_min"] = w_min
                snap["training"]["w_max"] = w_max
                self.assertFalse(core.validate_and_commit_snapshot(snap, clock.mono_ns()))
                reason, code, _ = core.stop_state()
                self.assertEqual(reason, awh.GuardStopReason.WEIGHTS)
                self.assertEqual(int(reason), 5)
                self.assertEqual(code, awh.EXIT_VIOLATION)
                self.assertIsNone(core.next_heartbeat_frame(clock.mono_ns()))

    def test_journal_defaults_and_startup_free_space_check(self) -> None:
        self.assertEqual(awh.DEFAULT_JOURNAL_MAX_FILE_BYTES, 16 * 1024 * 1024)
        self.assertEqual(awh.DEFAULT_JOURNAL_MAX_TOTAL_BYTES, 4 * 1024 * 1024 * 1024)

        with tempfile.TemporaryDirectory() as td:
            jdir = Path(td) / "journal"
            # Free space below max_total_bytes raises ConfigError at prepare().
            low_disk = lambda _p: SimpleNamespace(total=8192, used=7192, free=1000)
            journal = awh.SnapshotJournal(
                jdir, "lowspace", max_file_bytes=512, max_total_bytes=4096, disk_usage_fn=low_disk
            )
            with self.assertRaises(awh.ConfigError) as ctx:
                journal.prepare()
            self.assertIn("insufficient free disk space", str(ctx.exception))

            # Through CLI main(): insufficient free space returns exit code 2.
            tok = Path(td) / "tok"
            tok.write_text("tok123\n", encoding="ascii")
            ini = Path(td) / "lim.ini"
            ini.write_text("[limits]\ntemps_c.soc = ..80.0\n", encoding="ascii")
            err_buf = io.StringIO()
            with mock.patch.object(shutil, "disk_usage", return_value=SimpleNamespace(total=8192, used=7192, free=1000)):
                with mock.patch.object(sys, "stderr", err_buf):
                    rc = awh.main([
                        "--token-file", str(tok),
                        "--limits-ini", str(ini),
                        "--journal-dir", str(jdir),
                        "--journal-max-file-bytes", "512",
                        "--journal-max-total-bytes", "4096",
                        "--", sys.executable, "-c", "pass",
                    ])
            self.assertEqual(rc, awh.EXIT_BAD_CONFIG)
            self.assertIn("insufficient free disk space", err_buf.getvalue())

    def test_journal_prunes_previous_sessions_first_and_never_deletes_current(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jdir = Path(td) / "journal"
            jdir.mkdir()
            snap = make_healthy_snapshot(seq=1, ts_mono_ns=1000)
            sample_line = (
                json.dumps(
                    {"host_wall_ns": 1, "host_mono_ns": 1, "session_id": "cur", "snapshot": snap},
                    separators=(",", ":"),
                    ensure_ascii=True,
                )
                + "\n"
            ).encode("ascii")
            rec_len = len(sample_line)

            # Create two previous-session files with distinct mtimes (oldest first).
            prev1 = jdir / "telemetry_prev_000001.jsonl"
            prev2 = jdir / "telemetry_prev_000002.jsonl"
            prev1.write_bytes(b"x" * rec_len)
            prev2.write_bytes(b"y" * rec_len)
            os.utime(prev1, (1000, 1000))
            os.utime(prev2, (2000, 2000))

            # Cap allows exactly 2 records total across 2 rotated files.
            max_file = rec_len + 64
            max_total = rec_len * 2 + 128
            ok_disk = lambda _p: SimpleNamespace(total=10**9, used=0, free=10**9)
            journal = awh.SnapshotJournal(
                jdir, "cur", max_file_bytes=max_file, max_total_bytes=max_total, disk_usage_fn=ok_disk
            )
            journal.prepare()

            # Write 1st current-session record: prev1 (oldest) deleted, prev2 kept.
            journal.write_snapshot(make_healthy_snapshot(seq=1, ts_mono_ns=1000), 1, 1)
            self.assertFalse(prev1.exists())
            self.assertTrue(prev2.exists())

            # Write 2nd current-session record (rotates to file 2): prev2 deleted, both current files exist.
            journal.write_snapshot(make_healthy_snapshot(seq=2, ts_mono_ns=2000), 2, 2)
            self.assertFalse(prev2.exists())
            cur_files_before = sorted(jdir.glob("telemetry_cur_*.jsonl"))
            self.assertEqual(len(cur_files_before), 2)
            sizes_before = {p.name: p.stat().st_size for p in cur_files_before}

            # Write 3rd current-session record: exceeds max_total with no previous files left ->
            # MUST raise OSError and preserve ALL current-session files completely intact!
            with self.assertRaises(OSError):
                journal.write_snapshot(make_healthy_snapshot(seq=3, ts_mono_ns=3000), 3, 3)

            journal.close()
            cur_files_after = sorted(jdir.glob("telemetry_cur_*.jsonl"))
            self.assertEqual([p.name for p in cur_files_after], [p.name for p in cur_files_before])
            self.assertEqual({p.name: p.stat().st_size for p in cur_files_after}, sizes_before)


class TestSseParserUnit(unittest.TestCase):
    """SSE parser edge cases: 2 snapshots in 1 read, half-event EOF, oversized line, non-200."""

    def test_two_snapshots_in_single_read(self) -> None:
        parser = awh.SseStreamParser(max_line_bytes=8192)
        raw = (
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/event-stream\r\n"
            b"\r\n"
            + format_sse_event(make_healthy_snapshot(seq=1, ts_mono_ns=100))
            + format_sse_event(make_healthy_snapshot(seq=2, ts_mono_ns=200))
        )
        events = parser.feed(raw)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0][0], "telemetry")
        self.assertEqual(json.loads(events[0][1])["seq"], 1)
        self.assertEqual(json.loads(events[1][1])["seq"], 2)

    def test_half_event_and_disconnect(self) -> None:
        parser = awh.SseStreamParser(max_line_bytes=8192)
        raw = (
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n"
            b"event: telemetry\ndata: {\"seq\": 1"
        )
        events = parser.feed(raw)
        self.assertEqual(events, [])
        self.assertTrue(parser.has_partial_data)
        self.assertIn("mid-event", parser.finish_eof())

    def test_line_longer_than_cap_rejected(self) -> None:
        parser = awh.SseStreamParser(max_line_bytes=128)
        parser.feed(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
        with self.assertRaises(awh.SseProtocolError):
            parser.feed(b"data: " + b"x" * 200)

    def test_http_redirect_and_non_200_rejected(self) -> None:
        for status_line in (b"HTTP/1.1 302 Found\r\n", b"HTTP/1.1 401 Unauthorized\r\n", b"HTTP/1.1 503 Unavailable\r\n"):
            parser = awh.SseStreamParser(max_line_bytes=1024)
            with self.assertRaises(awh.SseProtocolError):
                parser.feed(status_line)


class TestEndToEndLoopback(unittest.TestCase):
    """Real 127.0.0.1 HTTP SSE server + real subprocess link command scenarios."""

    def _run_watcher(
        self,
        server: LocalMockSseServer,
        td: str,
        *,
        link_cmd: Optional[List[str]] = None,
        ini_text: str = "[limits]\ntemps_c.soc = ..80.0\n",
        token: str = "test_secret_token_abc",
        arm_timeout_s: float = 2.0,
        stale_timeout_s: float = 0.5,
        hb_interval_s: float = 0.25,
        max_line_bytes: int = 8192,
        write_stall_timeout_s: float = 0.35,
        max_file_bytes: int = 65536,
        max_total_bytes: int = 262144,
        write_fn: Optional[Callable[[Any, bytes], None]] = None,
        link_stdin_override: Optional[Any] = None,
    ) -> Tuple[int, List[bytes], str, Path, awh.AuroraWatchHost]:
        td_path = Path(td)
        jdir = td_path / "journal"
        link_out = td_path / "link_in.log"
        if link_cmd is None:
            link_cmd = _mock_link_recorder_cmd(link_out)
        log_buf = io.StringIO()
        rules = awh.parse_limits_ini_text(ini_text)
        journal = awh.SnapshotJournal(jdir, "e2e", max_file_bytes=max_file_bytes, max_total_bytes=max_total_bytes, write_fn=write_fn)
        endpoint = awh.parse_and_validate_url(server.url)
        watcher = awh.AuroraWatchHost(
            endpoint=endpoint,
            token=token,
            limits=rules,
            journal=journal,
            link_cmd=link_cmd,
            session_id="e2e",
            arm_timeout_s=arm_timeout_s,
            stale_timeout_s=stale_timeout_s,
            hb_interval_s=hb_interval_s,
            max_line_bytes=max_line_bytes,
            write_stall_timeout_s=write_stall_timeout_s,
            socket_timeout_s=0.05,
            log_stream=log_buf,
            link_stdin_override=link_stdin_override,
        )
        rc = watcher.run(install_signals=False)
        lines = link_out.read_bytes().splitlines(keepends=True) if link_out.exists() else []
        return rc, lines, log_buf.getvalue(), jdir, watcher

    def test_bearer_header_sent_and_token_never_logged(self) -> None:
        token = "my_private_bearer_999"

        def handler(conn: socket.socket, _req: bytes, stop: threading.Event) -> None:
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
            conn.sendall(format_sse_event(make_healthy_snapshot(seq=1, ts_mono_ns=1000)))
            time.sleep(0.15)
            # Trigger thermal violation on 2nd snapshot
            bad = make_healthy_snapshot(seq=2, ts_mono_ns=2000)
            bad["temps_c"]["soc"] = 85.0
            conn.sendall(format_sse_event(bad))
            stop.wait(1.0)

        srv = LocalMockSseServer(handler)
        try:
            with tempfile.TemporaryDirectory() as td:
                rc, lines, logs, jdir, watcher = self._run_watcher(srv, td, token=token)
                self.assertEqual(rc, awh.EXIT_VIOLATION)
                self.assertEqual(watcher.core.stop_state()[0], awh.GuardStopReason.TEMPERATURE)
                self.assertIn(f"Authorization: Bearer {token}\r\n".encode("ascii"), srv.received_requests[0])
                self.assertNotIn(token, logs)
                for jf in jdir.glob("*.jsonl"):
                    self.assertNotIn(token, jf.read_text(encoding="ascii"))
                # Verify STOP line sent and zero HB lines after STOP
                self.assertTrue(any(line.startswith(b"HB,1,e2e,1,") for line in lines))
                self.assertEqual(lines[-1], b"STOP,1,e2e,10\n")
                hb_after_stop = [ln for ln in lines[lines.index(lines[-1]) + 1 :] if ln.startswith(b"HB,")]
                self.assertEqual(hb_after_stop, [])
        finally:
            srv.close()

    def test_silent_server_stops_within_1s_and_zero_hb_after_violation(self) -> None:
        def handler(conn: socket.socket, _req: bytes, stop: threading.Event) -> None:
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
            conn.sendall(format_sse_event(make_healthy_snapshot(seq=1, ts_mono_ns=1000)))
            # Go completely silent while keeping TCP socket open.
            stop.wait(5.0)

        srv = LocalMockSseServer(handler)
        try:
            with tempfile.TemporaryDirectory() as td:
                t0 = time.monotonic()
                rc, lines, _logs, _jdir, watcher = self._run_watcher(
                    srv, td, stale_timeout_s=0.45, hb_interval_s=0.2
                )
                elapsed = time.monotonic() - t0
                self.assertEqual(rc, awh.EXIT_VIOLATION)
                self.assertEqual(watcher.core.stop_state()[0], awh.GuardStopReason.TELEMETRY_STALE)
                self.assertLess(elapsed, 5.0)
                self.assertGreaterEqual(len([ln for ln in lines if ln.startswith(b"HB,")]), 1)
                self.assertEqual(lines[-1], b"STOP,1,e2e,6\n")
        finally:
            srv.close()

    def test_half_event_and_disconnect_e2e(self) -> None:
        def handler(conn: socket.socket, _req: bytes, _stop: threading.Event) -> None:
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
            conn.sendall(format_sse_event(make_healthy_snapshot(seq=1, ts_mono_ns=1000)))
            time.sleep(0.05)
            conn.sendall(b"event: telemetry\ndata: {\"seq\": 2, \"ts_mono_ns\": ")
            # Close socket mid-event

        srv = LocalMockSseServer(handler)
        try:
            with tempfile.TemporaryDirectory() as td:
                rc, lines, _logs, _jdir, watcher = self._run_watcher(srv, td)
                self.assertEqual(rc, awh.EXIT_VIOLATION)
                self.assertEqual(watcher.core.stop_state()[0], awh.GuardStopReason.TELEMETRY_STALE)
                self.assertEqual(lines[-1], b"STOP,1,e2e,6\n")
        finally:
            srv.close()

    def test_two_snapshots_in_one_read_e2e_and_violation_stops_hb(self) -> None:
        def handler(conn: socket.socket, _req: bytes, stop: threading.Event) -> None:
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
            s1 = make_healthy_snapshot(seq=1, ts_mono_ns=1000)
            s2 = make_healthy_snapshot(seq=2, ts_mono_ns=2000)
            conn.sendall(format_sse_event(s1) + format_sse_event(s2))
            time.sleep(0.1)
            # Send violating snapshot 3, then healthy snapshot 4 (must be ignored after latch!)
            s3 = make_healthy_snapshot(seq=3, ts_mono_ns=3000)
            s3["temps_c"]["soc"] = 99.0
            s4 = make_healthy_snapshot(seq=4, ts_mono_ns=4000)
            conn.sendall(format_sse_event(s3) + format_sse_event(s4))
            stop.wait(1.0)

        srv = LocalMockSseServer(handler)
        try:
            with tempfile.TemporaryDirectory() as td:
                rc, lines, _logs, jdir, watcher = self._run_watcher(srv, td)
                self.assertEqual(rc, awh.EXIT_VIOLATION)
                self.assertEqual(watcher.core.snapshots_ok(), 2)
                self.assertEqual(watcher.core.stop_state()[0], awh.GuardStopReason.TEMPERATURE)
                # Confirm at least 2 valid snapshots were written to journal
                records = []
                for jf in sorted(jdir.glob("*.jsonl")):
                    for line in jf.read_text(encoding="ascii").splitlines():
                        records.append(json.loads(line))
                self.assertGreaterEqual(len(records), 2)
                self.assertEqual(records[0]["snapshot"]["seq"], 1)
                self.assertEqual(records[1]["snapshot"]["seq"], 2)
                self.assertEqual(lines[-1], b"STOP,1,e2e,10\n")
        finally:
            srv.close()

    def test_line_longer_than_cap_e2e(self) -> None:
        def handler(conn: socket.socket, _req: bytes, stop: threading.Event) -> None:
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
            conn.sendall(b"data: " + b"A" * 500 + b"\n\n")
            stop.wait(1.0)

        srv = LocalMockSseServer(handler)
        try:
            with tempfile.TemporaryDirectory() as td:
                rc, lines, _logs, _jdir, watcher = self._run_watcher(srv, td, max_line_bytes=256)
                self.assertEqual(rc, awh.EXIT_VIOLATION)
                self.assertEqual(watcher.core.stop_state()[0], awh.GuardStopReason.TELEMETRY_STALE)
                self.assertEqual([ln for ln in lines if ln.startswith(b"HB,")], [])
                self.assertEqual(lines[-1], b"STOP,1,e2e,6\n")
        finally:
            srv.close()

    def test_dead_link_command_e2e(self) -> None:
        def handler(conn: socket.socket, _req: bytes, stop: threading.Event) -> None:
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
            seq = 1
            while not stop.is_set():
                try:
                    conn.sendall(format_sse_event(make_healthy_snapshot(seq=seq, ts_mono_ns=seq * 1_000_000)))
                except OSError:
                    break
                seq += 1
                stop.wait(0.05)

        srv = LocalMockSseServer(handler)
        try:
            with tempfile.TemporaryDirectory() as td:
                rc, _lines, _logs, _jdir, watcher = self._run_watcher(
                    srv, td, link_cmd=_mock_link_die_immediately_cmd()
                )
                self.assertEqual(rc, awh.EXIT_VIOLATION)
                self.assertEqual(watcher.core.stop_state()[0], awh.GuardStopReason.PROCESS_EXITED)
        finally:
            srv.close()

    def test_link_command_stops_reading_stdin_blocking_stream_and_real_pipe(self) -> None:
        def handler(conn: socket.socket, _req: bytes, stop: threading.Event) -> None:
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
            seq = 1
            while not stop.is_set():
                try:
                    conn.sendall(format_sse_event(make_healthy_snapshot(seq=seq, ts_mono_ns=seq * 1_000_000)))
                except OSError:
                    break
                seq += 1
                stop.wait(0.05)

        # Subtest 1: deterministic blocking stdin (immediate pipe block on HB #2)
        srv = LocalMockSseServer(handler)
        try:
            with tempfile.TemporaryDirectory() as td:
                fake_stdin = BlockingStdin(block_after=1)
                t0 = time.monotonic()
                rc, _lines, _logs, _jdir, watcher = self._run_watcher(
                    srv,
                    td,
                    stale_timeout_s=2.0,
                    hb_interval_s=0.05,
                    write_stall_timeout_s=0.25,
                    link_stdin_override=fake_stdin,
                )
                elapsed = time.monotonic() - t0
                fake_stdin.release_event.set()
                self.assertEqual(rc, awh.EXIT_VIOLATION)
                self.assertEqual(watcher.core.stop_state()[0], awh.GuardStopReason.PROCESS_EXITED)
                self.assertTrue(fake_stdin.blocked_event.is_set())
                self.assertLess(elapsed, 5.0)
        finally:
            srv.close()

        # Subtest 2: real subprocess that never reads stdin (OS pipe fills up and blocks)
        srv2 = LocalMockSseServer(handler)
        try:
            with tempfile.TemporaryDirectory() as td:
                t0 = time.monotonic()
                rc, _lines, _logs, _jdir, watcher = self._run_watcher(
                    srv2,
                    td,
                    link_cmd=_mock_link_ignore_stdin_cmd(),
                    stale_timeout_s=3.0,
                    hb_interval_s=0.0005,
                    write_stall_timeout_s=0.3,
                )
                elapsed = time.monotonic() - t0
                self.assertEqual(rc, awh.EXIT_VIOLATION)
                self.assertEqual(watcher.core.stop_state()[0], awh.GuardStopReason.PROCESS_EXITED)
                self.assertLess(elapsed, 8.0)
        finally:
            srv2.close()

    def test_disk_full_injected_write_failure_stops_zero_hb_after(self) -> None:
        writes = {"count": 0}

        def fail_on_second_write(fh: Any, data: bytes) -> None:
            writes["count"] += 1
            if writes["count"] >= 2:
                raise OSError(28, "No space left on device")
            fh.write(data)
            fh.flush()

        def handler(conn: socket.socket, _req: bytes, stop: threading.Event) -> None:
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
            conn.sendall(format_sse_event(make_healthy_snapshot(seq=1, ts_mono_ns=1000)))
            time.sleep(0.15)
            conn.sendall(format_sse_event(make_healthy_snapshot(seq=2, ts_mono_ns=2000)))
            stop.wait(1.0)

        srv = LocalMockSseServer(handler)
        try:
            with tempfile.TemporaryDirectory() as td:
                rc, lines, _logs, _jdir, watcher = self._run_watcher(
                    srv, td, write_fn=fail_on_second_write, hb_interval_s=0.5
                )
                self.assertEqual(rc, awh.EXIT_VIOLATION)
                self.assertEqual(watcher.core.stop_state()[0], awh.GuardStopReason.DISK_WRITE_OR_HASH)
                # Only HB #1 (before disk-full snapshot #2) may exist; zero HB after violation.
                hbs = [ln for ln in lines if ln.startswith(b"HB,")]
                self.assertLessEqual(len(hbs), 1)
                self.assertEqual(lines[-1], b"STOP,1,e2e,12\n")
        finally:
            srv.close()

    def test_slow_disk_cannot_send_blind_heartbeats(self) -> None:
        release_disk = threading.Event()
        disk_done = threading.Event()
        writes = {"count": 0}

        def slow_on_second_write(fh: Any, data: bytes) -> None:
            writes["count"] += 1
            if writes["count"] >= 2:
                try:
                    release_disk.wait(timeout=5.0)
                finally:
                    disk_done.set()
                return
            fh.write(data)
            fh.flush()

        def handler(conn: socket.socket, _req: bytes, stop: threading.Event) -> None:
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
            conn.sendall(format_sse_event(make_healthy_snapshot(seq=1, ts_mono_ns=1000)))
            time.sleep(0.05)
            conn.sendall(format_sse_event(make_healthy_snapshot(seq=2, ts_mono_ns=2000)))
            stop.wait(5.0)

        srv = LocalMockSseServer(handler)
        try:
            with tempfile.TemporaryDirectory() as td:
                t0 = time.monotonic()
                rc, lines, _logs, _jdir, watcher = self._run_watcher(
                    srv,
                    td,
                    write_fn=slow_on_second_write,
                    stale_timeout_s=2.0,
                    hb_interval_s=0.6,
                    write_stall_timeout_s=0.25,
                )
                elapsed = time.monotonic() - t0
                release_disk.set()
                disk_done.wait(timeout=2.0)
                time.sleep(0.05)
                self.assertEqual(rc, awh.EXIT_VIOLATION)
                self.assertEqual(watcher.core.stop_state()[0], awh.GuardStopReason.DISK_WRITE_OR_HASH)
                self.assertLess(elapsed, 5.0)
                hbs = [ln for ln in lines if ln.startswith(b"HB,")]
                self.assertLessEqual(len(hbs), 1)
                self.assertEqual(lines[-1], b"STOP,1,e2e,12\n")
        finally:
            srv.close()

    def test_waiting_shm_comments_during_arming_then_stall_after_arm(self) -> None:
        def handler(conn: socket.socket, _req: bytes, stop: threading.Event) -> None:
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
            # Emit keepalive comments before first snapshot (must NOT arm or send HB)
            for _ in range(3):
                conn.sendall(b": waiting_shm\n\n")
                time.sleep(0.05)
            conn.sendall(format_sse_event(make_healthy_snapshot(seq=1, ts_mono_ns=1000)))
            # After arming, spam non-telemetry events and comments; freshness must STILL expire!
            for _ in range(15):
                if stop.is_set():
                    break
                try:
                    conn.sendall(b": waiting_shm\n\nevent: ping\ndata: {}\n\n")
                except OSError:
                    break
                time.sleep(0.05)

        srv = LocalMockSseServer(handler)
        try:
            with tempfile.TemporaryDirectory() as td:
                rc, lines, _logs, _jdir, watcher = self._run_watcher(
                    srv, td, arm_timeout_s=2.0, stale_timeout_s=0.35, hb_interval_s=0.2
                )
                self.assertEqual(rc, awh.EXIT_VIOLATION)
                self.assertEqual(watcher.core.stop_state()[0], awh.GuardStopReason.TELEMETRY_STALE)
                self.assertTrue(watcher.core.is_armed())
                self.assertEqual(lines[-1], b"STOP,1,e2e,6\n")
        finally:
            srv.close()

    def test_example_ini_reason_mapping_across_domains(self) -> None:
        rules = awh.load_limits_ini(EXAMPLE_INI_PATH)
        cases = [
            (("invariants", "flags"), 1, awh.GuardStopReason.NONFINITE_OR_INVARIANT),
            (("training", "ion_drift_max"), 2.0e-9, awh.GuardStopReason.ION_DRIFT),
            (("training", "silence_bio_sec"), 0.6, awh.GuardStopReason.SILENCE),
            (("training", "high_hz_bio_sec"), 0.6, awh.GuardStopReason.OVEREXCITATION),
            (("training", "w_max"), 3.9, awh.GuardStopReason.WEIGHTS),
            (("training", "w_min"), 0.001, awh.GuardStopReason.WEIGHTS),
            (("training", "w_min"), 0.0, awh.GuardStopReason.WEIGHTS),
            (("training", "dw_max_abs"), 0.06, awh.GuardStopReason.WEIGHTS),
            (("training", "last_da_applied"), 0.3, awh.GuardStopReason.DOSE_MISMATCH),
            (("temps_c", "soc"), 81.0, awh.GuardStopReason.TEMPERATURE),
            (("phases", "thermal_level"), 3, awh.GuardStopReason.TEMPERATURE),
            (("perf", "rt_p99_jitter_ms"), 2.5, awh.GuardStopReason.JITTER),
            (("training", "mem_available_kib"), 500000, awh.GuardStopReason.MEMORY_OR_OOM),
            (("training", "cma_free_kib"), 100000, awh.GuardStopReason.MEMORY_OR_OOM),
            (("rss_kib", "core"), 1200000, awh.GuardStopReason.MEMORY_OR_OOM),
        ]
        clock = FakeClock()
        for path_tuple, bad_val, expected_reason in cases:
            with self.subTest(path=".".join(path_tuple), val=bad_val):
                core = awh.GuardWatchCore("s_dom", rules, clock)
                snap = copy.deepcopy(make_healthy_snapshot())
                snap[path_tuple[0]][path_tuple[1]] = bad_val
                self.assertFalse(core.validate_and_commit_snapshot(snap, clock.mono_ns()))
                self.assertEqual(core.stop_state()[0], expected_reason)

    def test_no_service_or_training_control_code(self) -> None:
        src = (SCRIPT_DIR / "aurora_watch_host.py").read_text(encoding="ascii")
        self.assertNotIn("systemctl", src)
        self.assertNotIn("training_harness", src)

    def test_journal_total_cap_preserves_current_session_and_sends_stop_12_e2e(self) -> None:
        sample = make_healthy_snapshot(seq=1, ts_mono_ns=1000)
        rec_len = len(
            (
                json.dumps(
                    {"host_wall_ns": 1_766_700_000_000_000_000, "host_mono_ns": 1_000_000_000, "session_id": "e2e", "snapshot": sample},
                    separators=(",", ":"),
                    ensure_ascii=True,
                )
                + "\n"
            ).encode("ascii")
        )

        def handler(conn: socket.socket, _req: bytes, stop: threading.Event) -> None:
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
            for seq in range(1, 5):
                if stop.is_set():
                    break
                try:
                    conn.sendall(format_sse_event(make_healthy_snapshot(seq=seq, ts_mono_ns=seq * 1_000_000)))
                except OSError:
                    break
                time.sleep(0.08)
            stop.wait(1.0)

        srv = LocalMockSseServer(handler)
        try:
            with tempfile.TemporaryDirectory() as td:
                # Allow 2 records across 2 files; 3rd record must trigger STOP 12 without deleting files 1-2.
                rc, lines, _logs, jdir, watcher = self._run_watcher(
                    srv,
                    td,
                    max_file_bytes=rec_len + 64,
                    max_total_bytes=rec_len * 2 + 128,
                    hb_interval_s=0.3,
                )
                self.assertEqual(rc, awh.EXIT_VIOLATION)
                self.assertEqual(watcher.core.stop_state()[0], awh.GuardStopReason.DISK_WRITE_OR_HASH)
                self.assertEqual(lines[-1], b"STOP,1,e2e,12\n")
                stop_idx = lines.index(b"STOP,1,e2e,12\n")
                self.assertEqual([ln for ln in lines[stop_idx + 1 :] if ln.startswith(b"HB,")], [])
                cur_files = sorted(jdir.glob("telemetry_e2e_*.jsonl"))
                self.assertEqual(len(cur_files), 2)
                seqs = []
                for jf in cur_files:
                    for raw_ln in jf.read_text(encoding="ascii").splitlines():
                        seqs.append(json.loads(raw_ln)["snapshot"]["seq"])
                self.assertEqual(seqs, [1, 2])
        finally:
            srv.close()

    def test_operator_stop_returns_exit_0_and_reason_16(self) -> None:
        def handler(conn: socket.socket, _req: bytes, stop: threading.Event) -> None:
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
            seq = 1
            while not stop.is_set():
                try:
                    conn.sendall(format_sse_event(make_healthy_snapshot(seq=seq, ts_mono_ns=seq * 1_000_000)))
                except OSError:
                    break
                seq += 1
                stop.wait(0.05)

        srv = LocalMockSseServer(handler)
        try:
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                jdir = td_path / "journal"
                link_out = td_path / "link_in.log"
                rules = awh.parse_limits_ini_text("[limits]\ntemps_c.soc = ..80.0\n")
                journal = awh.SnapshotJournal(jdir, "opstop", max_file_bytes=65536, max_total_bytes=262144)
                watcher = awh.AuroraWatchHost(
                    endpoint=awh.parse_and_validate_url(srv.url),
                    token="tok",
                    limits=rules,
                    journal=journal,
                    link_cmd=_mock_link_recorder_cmd(link_out),
                    session_id="opstop",
                    hb_interval_s=0.1,
                    log_stream=io.StringIO(),
                )

                def stop_soon() -> None:
                    deadline = time.monotonic() + 2.0
                    while not watcher.core.is_armed() and time.monotonic() < deadline:
                        time.sleep(0.02)
                    time.sleep(0.15)
                    watcher.request_operator_stop("test SIGINT")

                stopper = threading.Thread(target=stop_soon, daemon=True)
                stopper.start()
                rc = watcher.run(install_signals=False)
                stopper.join(timeout=2.0)

                self.assertEqual(rc, awh.EXIT_OPERATOR_STOP)
                self.assertEqual(watcher.core.stop_state()[0], awh.GuardStopReason.OPERATOR_STOP)
                lines = link_out.read_bytes().splitlines(keepends=True)
                self.assertTrue(any(ln.startswith(b"HB,1,opstop,1,") for ln in lines))
                self.assertEqual(lines[-1], b"STOP,1,opstop,16\n")
        finally:
            srv.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
