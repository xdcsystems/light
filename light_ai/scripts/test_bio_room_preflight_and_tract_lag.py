#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for bio_room_preflight_and_tract_lag.py (K-61 Task 1)."""

from __future__ import annotations

import copy
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT_DIR = str(Path(__file__).resolve().parent)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import bio_room_preflight_and_tract_lag as mod  # noqa: E402


def _base_preflight_payload() -> dict:
    return {
        "preregistered_spec": {
            "min_snr_db_05m": 30.0,
            "min_snr_db_30m": 18.0,
            "max_duration_s": 600.0,
            "max_dc_offset": 0.005,
            "max_rt60_s": 0.55,
        },
        "mic_device_id": "usb_mic_card2_dev0",
        "room_id": "living_room_a",
        "previous_session": {
            "mic_device_id": "usb_mic_card2_dev0",
            "room_id": "living_room_a",
        },
        "duration_s": 420.0,
        "alsa_agc_enabled": False,
        "alsa_denoise_enabled": False,
        "xrun_count": 0,
        "dc_offset": -0.0012,
        "clipping_samples": 0,
        "voiced_tail_rt60_s": 0.42,
        "noise_floor_rms": 0.0015,
        "measurements_m": {
            "0.5": {"speech_rms_db": -16.0, "noise_floor_db": -48.5},
            "3.0": {"speech_rms_db": -28.0, "noise_floor_db": -48.5},
        },
    }


def _base_tract_lag_payload() -> dict:
    return {
        "preregistered_spec": {
            "sample_rate_hz": 24000,
            "max_drift_ppm": 100.0,
            "max_recal_interval_s": 1800.0,
            "dead_zone_margin_db": 1.5,
        },
        "calibration_points": [
            {"mono_ns": 60_000_000_000, "measured_lag_samples": 1144.0},
            {"mono_ns": 0, "measured_lag_samples": 1000.0},
        ],
        "alsa_drift_guard_resync_required": False,
        "current_mono_ns": 120_000_000_000,
        "query_mono_ns": 30_000_000_000,
        "per_word_logrms_delta_db": 0.4,
    }


class TestBioRoomPreflightAndTractLag(unittest.TestCase):
    def test_room_preflight_pass_and_sha256_verification(self) -> None:
        report = mod.evaluate_room_preflight(
            _base_preflight_payload(), clock_fn=lambda: "2026-12-29T00:00:00Z"
        )
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["failed_checks"], [])
        self.assertAlmostEqual(report["snr_05m_db"], 32.5)
        self.assertAlmostEqual(report["snr_30m_db"], 20.5)
        self.assertAlmostEqual(report["session_noise_floor_rms"], 0.0015)
        sha = report["room_preflight_sha256"]
        self.assertEqual(len(sha), 64)
        body = {k: v for k, v in report.items() if k != "room_preflight_sha256"}
        self.assertEqual(sha, mod.canonical_sha256(body))

    def test_room_preflight_missing_3m_measurement_fails_closed(self) -> None:
        payload = _base_preflight_payload()
        del payload["measurements_m"]["3.0"]
        with self.assertRaises(ValueError):
            mod.evaluate_room_preflight(payload)

    def test_room_preflight_snr_formula_below_threshold(self) -> None:
        payload = _base_preflight_payload()
        payload["measurements_m"]["0.5"]["speech_rms_db"] = -20.0
        report = mod.evaluate_room_preflight(payload)
        self.assertEqual(report["verdict"], "ROOM_FIX_NEEDED")
        self.assertIn("snr_05m_ok", report["failed_checks"])

    def test_room_preflight_agc_or_denoise_enabled(self) -> None:
        for field in ("alsa_agc_enabled", "alsa_denoise_enabled"):
            payload = _base_preflight_payload()
            payload[field] = True
            report = mod.evaluate_room_preflight(payload)
            self.assertEqual(report["verdict"], "ROOM_FIX_NEEDED")

    def test_room_preflight_xrun_dc_clip_rt60_gates(self) -> None:
        mutations = [
            ("xrun_count", 1, "xrun_ok"),
            ("dc_offset", -0.01, "dc_offset_ok"),
            ("clipping_samples", 3, "clipping_ok"),
            ("voiced_tail_rt60_s", 0.72, "rt60_ok"),
        ]
        for field, bad_val, check_key in mutations:
            payload = _base_preflight_payload()
            payload[field] = bad_val
            report = mod.evaluate_room_preflight(payload)
            self.assertEqual(report["verdict"], "ROOM_FIX_NEEDED")
            self.assertIn(check_key, report["failed_checks"])

    def test_room_preflight_device_or_room_change_invalidates_session(self) -> None:
        payload = _base_preflight_payload()
        payload["mic_device_id"] = "usb_mic_card3_dev0"
        payload["xrun_count"] = 2
        report = mod.evaluate_room_preflight(payload)
        self.assertEqual(report["verdict"], "SESSION_INVALIDATED")
        self.assertIn("session_identity_ok", report["failed_checks"])

    def test_tract_lag_interpolation_extrapolation_and_drift_pass(self) -> None:
        report = mod.evaluate_tract_lag(
            _base_tract_lag_payload(), clock_fn=lambda: "2026-12-29T00:00:00Z"
        )
        self.assertEqual(report["verdict"], "PASS")
        self.assertAlmostEqual(report["drift_ppm"], 100.0, places=6)
        self.assertAlmostEqual(report["drift_samples_per_min"], 144.0, places=6)
        self.assertAlmostEqual(report["predicted_lag_samples"], 1072.0, places=6)
        pts = [(0, 1000.0), (60_000_000_000, 1144.0)]
        self.assertAlmostEqual(mod.predict_lag_samples(pts, 120_000_000_000), 1288.0, places=6)

    def test_tract_lag_rejects_fewer_than_two_or_non_monotonic_points(self) -> None:
        p1 = _base_tract_lag_payload()
        p1["calibration_points"] = [{"mono_ns": 0, "measured_lag_samples": 1000.0}]
        with self.assertRaises(ValueError):
            mod.evaluate_tract_lag(p1)

        p2 = _base_tract_lag_payload()
        p2["calibration_points"] = [
            {"mono_ns": 100, "measured_lag_samples": 1000.0},
            {"mono_ns": 100, "measured_lag_samples": 1002.0},
        ]
        with self.assertRaises(ValueError):
            mod.evaluate_tract_lag(p2)

    def test_tract_lag_recalibration_required_on_interval_resync_or_drift(self) -> None:
        p_int = _base_tract_lag_payload()
        p_int["current_mono_ns"] = 2_000_000_000_000
        self.assertEqual(mod.evaluate_tract_lag(p_int)["verdict"], "RECALIBRATION_REQUIRED")

        p_resync = _base_tract_lag_payload()
        p_resync["alsa_drift_guard_resync_required"] = True
        self.assertEqual(mod.evaluate_tract_lag(p_resync)["verdict"], "RECALIBRATION_REQUIRED")

        p_drift = _base_tract_lag_payload()
        p_drift["calibration_points"][0]["measured_lag_samples"] = 1200.0
        self.assertEqual(mod.evaluate_tract_lag(p_drift)["verdict"], "RECALIBRATION_REQUIRED")

    def test_tract_lag_diagnostic_flags_never_affect_verdict(self) -> None:
        payload = _base_tract_lag_payload()
        payload["per_word_logrms_delta_db"] = 99.0
        report = mod.evaluate_tract_lag(payload)
        self.assertEqual(report["verdict"], "PASS")
        self.assertTrue(report["file_level_zero_shift_ground_truth"])
        self.assertTrue(report["per_word_logrms_diagnostic_only"])
        self.assertFalse(report["logrms_dead_zone_diagnostic_flag"])

    def test_strict_json_rejects_nan_inf_duplicate_keys_and_bool_numbers(self) -> None:
        with self.assertRaises(ValueError):
            mod.load_strict_json(b'{"a": NaN}')
        with self.assertRaises(ValueError):
            mod.load_strict_json(b'{"a": Infinity}')
        with self.assertRaises(ValueError):
            mod.load_strict_json(b'{"a": 1, "a": 2}')
        bad_bool = copy.deepcopy(_base_preflight_payload())
        bad_bool["xrun_count"] = False
        with self.assertRaises(ValueError):
            mod.evaluate_room_preflight(bad_bool)

    def test_dry_run_atomic_0644_and_symlink_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "in.json"
            out = root / "out.json"
            inp.write_text(json.dumps(_base_preflight_payload()), encoding="ascii")

            writes = []
            buf = io.StringIO()
            with patch.object(sys, "stdout", buf):
                rc = mod.main(
                    ["--mode", "room-preflight", "--input", str(inp), "--dry-run"],
                    write_fn=lambda p, d: writes.append((p, d)),
                )
            self.assertEqual(rc, 0)
            self.assertEqual(writes, [])
            self.assertFalse(out.exists())

            buf2 = io.StringIO()
            with patch.object(sys, "stdout", buf2):
                rc2 = mod.main(["--mode", "room-preflight", "--input", str(inp), "--output", str(out)])
            self.assertEqual(rc2, 0)
            self.assertEqual(stat.S_IMODE(os.stat(out).st_mode), 0o644)

            sym_in = root / "sym_in.json"
            sym_in.symlink_to(inp)
            err = io.StringIO()
            with patch.object(sys, "stderr", err):
                rc3 = mod.main(["--mode", "room-preflight", "--input", str(sym_in), "--dry-run"])
            self.assertEqual(rc3, 2)

            sym_out = root / "sym_out.json"
            sym_out.symlink_to(out)
            err2 = io.StringIO()
            with patch.object(sys, "stderr", err2):
                rc4 = mod.main(["--mode", "room-preflight", "--input", str(inp), "--output", str(sym_out)])
            self.assertEqual(rc4, 2)

    def test_io_open_flags_include_cloexec_nonblock_and_directory_fsync(self) -> None:
        calls = []
        real_open = os.open

        def spy_open(path, flags, *args, **kwargs):
            calls.append((str(path), flags))
            return real_open(path, flags, *args, **kwargs)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "out.json"
            with patch("os.open", side_effect=spy_open):
                mod.atomic_write_0644(p, b'{"ok":true}\n')
                raw = mod.read_regular_file_bytes(p)
            self.assertEqual(raw, b'{"ok":true}\n')
            self.assertEqual(len(calls), 3)
            tmp_f, dir_f, rd_f = calls[0][1], calls[1][1], calls[2][1]
            self.assertTrue(tmp_f & getattr(os, "O_CLOEXEC", 0))
            self.assertTrue(tmp_f & getattr(os, "O_NOFOLLOW", 0))
            self.assertTrue(dir_f & getattr(os, "O_DIRECTORY", 0))
            self.assertTrue(dir_f & getattr(os, "O_NOFOLLOW", 0))
            self.assertTrue(dir_f & getattr(os, "O_CLOEXEC", 0))
            self.assertTrue(rd_f & getattr(os, "O_CLOEXEC", 0))
            self.assertTrue(rd_f & getattr(os, "O_NONBLOCK", 0))
            self.assertTrue(rd_f & getattr(os, "O_NOFOLLOW", 0))

if __name__ == "__main__":
    unittest.main()
