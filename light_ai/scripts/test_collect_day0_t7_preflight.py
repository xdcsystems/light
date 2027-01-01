#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for collect_day0_t7_preflight.py (Day-0 T7 live collector)."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Optional
import unittest

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bio_room_preflight_and_tract_lag as t7_eval  # noqa: E402
import collect_day0_t7_preflight as mod  # noqa: E402


class TestCollectDay0T7Preflight(unittest.TestCase):
    def setUp(self) -> None:
        self.base_dir = SCRIPT_DIR.parent / "build" / f"test_t7_preflight_{os.getpid()}_{id(self)}"
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.base_dir, ignore_errors=True)

    def _make_clean_room_wavs(self, prefix: str = "clean") -> tuple[Path, Path, Path]:
        sr = mod.SAMPLE_RATE_HZ
        sil = [int(round(20.0 * math.sin(2.0 * math.pi * 60.0 * i / sr))) for i in range(sr)]
        sp05 = []
        for i in range(sr):
            env = 1.0 if i < sr // 2 else math.exp(-30.0 * (i - sr // 2) / float(sr))
            sp05.append(int(round(12000.0 * env * math.sin(2.0 * math.pi * 440.0 * i / sr))))
        sp30 = [int(round(v * 0.5)) for v in sp05]
        p_sil = mod.write_wav_pcm16_int_24k(self.base_dir / f"{prefix}_sil.wav", sil)
        p_05 = mod.write_wav_pcm16_int_24k(self.base_dir / f"{prefix}_05m.wav", sp05)
        p_30 = mod.write_wav_pcm16_int_24k(self.base_dir / f"{prefix}_30m.wav", sp30)
        return p_sil, p_05, p_30

    def test_self_check_passes(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = mod.main(["--self-check"])
        self.assertEqual(rc, mod.EXIT_OK)
        summary = json.loads(buf.getvalue())
        self.assertEqual(summary["self_check"], "PASS")
        self.assertGreaterEqual(summary["room_snr_05m_db"], 30.0)
        self.assertEqual(summary["tract_lag_samples"], 1234.0)
        self.assertEqual(summary["camera_exposure_ms"], 20.0)

    def test_room_preflight_offline_wavs_pass_and_eval_roundtrip(self) -> None:
        p_sil, p_05, p_30 = self._make_clean_room_wavs()
        out_json = self.base_dir / "room_input.json"
        eval_json = self.base_dir / "room_eval.json"
        rc = mod.main(
            [
                "--mode",
                "room-preflight",
                "--dry-run",
                "--silence-wav",
                str(p_sil),
                "--speech-05m-wav",
                str(p_05),
                "--speech-30m-wav",
                str(p_30),
                "--confirm-agc-off",
                "--confirm-denoise-off",
                "--mic-device-id",
                "usb_mic_test",
                "--room-id",
                "room_a",
                "--output",
                str(out_json),
                "--eval-out",
                str(eval_json),
            ]
        )
        self.assertEqual(rc, mod.EXIT_OK)
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        rep = t7_eval.evaluate_room_preflight(payload)
        self.assertEqual(rep["verdict"], "PASS")
        self.assertGreaterEqual(rep["snr_05m_db"], 30.0)
        self.assertGreaterEqual(rep["snr_30m_db"], 30.0)
        self.assertEqual(payload["clipping_samples"], 0)
        self.assertTrue(eval_json.exists())

    def test_room_preflight_rejects_digital_zero_silence(self) -> None:
        sr = mod.SAMPLE_RATE_HZ
        sil_zero = [0] * sr
        sp = [int(round(10000.0 * math.sin(2.0 * math.pi * 440.0 * i / sr))) for i in range(sr)]
        p_sil = mod.write_wav_pcm16_int_24k(self.base_dir / "zero_sil.wav", sil_zero)
        p_05 = mod.write_wav_pcm16_int_24k(self.base_dir / "zero_05.wav", sp)
        p_30 = mod.write_wav_pcm16_int_24k(self.base_dir / "zero_30.wav", sp)
        out_json = self.base_dir / "zero_out.json"
        rc = mod.main(
            [
                "--mode",
                "room-preflight",
                "--dry-run",
                "--silence-wav",
                str(p_sil),
                "--speech-05m-wav",
                str(p_05),
                "--speech-30m-wav",
                str(p_30),
                "--confirm-agc-off",
                "--confirm-denoise-off",
                "--output",
                str(out_json),
            ]
        )
        self.assertEqual(rc, mod.EXIT_USAGE_ERROR)
        self.assertFalse(out_json.exists())

    def test_rt60_fails_closed_when_speech_runs_to_end_of_buffer(self) -> None:
        sr = mod.SAMPLE_RATE_HZ
        continuous = [0.5 * math.sin(2.0 * math.pi * 440.0 * i / sr) for i in range(sr)]
        rt60 = mod.estimate_voiced_tail_rt60_s(continuous, noise_floor_rms=0.001, sample_rate_hz=sr)
        self.assertEqual(rt60, 5.0)

    def test_room_preflight_fail_closed_without_agc_confirmation(self) -> None:
        p_sil, p_05, p_30 = self._make_clean_room_wavs("no_agc")
        out_json = self.base_dir / "room_no_agc.json"
        rc = mod.main(
            [
                "--mode",
                "room-preflight",
                "--dry-run",
                "--silence-wav",
                str(p_sil),
                "--speech-05m-wav",
                str(p_05),
                "--speech-30m-wav",
                str(p_30),
                "--output",
                str(out_json),
            ]
        )
        self.assertEqual(rc, mod.EXIT_GATE_FAIL)
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertTrue(payload["alsa_agc_enabled"])
        self.assertTrue(payload["alsa_denoise_enabled"])

    def test_room_preflight_detects_clipping_and_xruns(self) -> None:
        p_sil, p_05, p_30 = self._make_clean_room_wavs("clip")
        samples, _ = mod.read_wav_pcm16_int_24k(p_05)
        samples[10] = 32767
        samples[11] = -32768
        p_05_clip = mod.write_wav_pcm16_int_24k(self.base_dir / "clip_05m.wav", samples)
        out_json = self.base_dir / "room_clip.json"
        rc = mod.main(
            [
                "--mode",
                "room-preflight",
                "--dry-run",
                "--silence-wav",
                str(p_sil),
                "--speech-05m-wav",
                str(p_05_clip),
                "--speech-30m-wav",
                str(p_30),
                "--confirm-agc-off",
                "--confirm-denoise-off",
                "--xrun-count",
                "2",
                "--output",
                str(out_json),
            ]
        )
        self.assertEqual(rc, mod.EXIT_GATE_FAIL)
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(payload["clipping_samples"], 2)
        self.assertEqual(payload["xrun_count"], 2)

    def test_alsa_xrun_parser_and_agc_probe_fail_closed(self) -> None:
        xruns, fatal = mod.parse_alsa_xruns("overrun!!! (at least 12.3 ms long)\nunderrun!!!")
        self.assertEqual(xruns, 2)
        self.assertFalse(fatal)
        _, fatal2 = mod.parse_alsa_xruns("arecord: pcm_read:2178: read error: Input/output error")
        self.assertTrue(fatal2)

        def fake_amixer_on(argv: list[str], *, timeout_s: float) -> tuple[int, str, str]:
            if argv[0] == "amixer":
                return (
                    0,
                    "numid=4,iface=MIXER,name='Auto Gain Control'\n  ; type=BOOLEAN\n  : values=on\n",
                    "",
                )
            return (1, "", "")

        info = mod.inspect_alsa_agc_denoise(
            card=2,
            confirm_agc_off=True,
            confirm_denoise_off=True,
            runner_fn=fake_amixer_on,
        )
        self.assertTrue(info["alsa_agc_enabled"])
        self.assertEqual(info["agc_source"], "detected_enabled")
        self.assertFalse(info["alsa_denoise_enabled"])
        self.assertEqual(info["denoise_source"], "operator_confirmed")

    def test_tract_lag_coarse_to_fine_positive_and_inverted_polarity(self) -> None:
        sr = mod.SAMPLE_RATE_HZ
        probe = mod.synthesize_tract_lag_probe(sr)
        for true_lag, sign in ((842, 1), (3175, -1)):
            cand = [0] * true_lag + [sign * v for v in probe] + [0] * 1200
            est = mod.estimate_tract_lag_coarse_to_fine(probe, cand, sample_rate_hz=sr)
            self.assertLessEqual(abs(est["measured_lag_samples"] - true_lag), 1.0)
            self.assertGreaterEqual(est["peak_corr"], 0.95)
            self.assertEqual(est["polarity_inverted"], sign < 0)

    def test_tract_lag_offline_wavs_pass_and_resync_fail_closed(self) -> None:
        sr = mod.SAMPLE_RATE_HZ
        probe = mod.synthesize_tract_lag_probe(sr)
        p_probe = mod.write_wav_pcm16_int_24k(self.base_dir / "probe.wav", probe)
        c1 = [0] * 1500 + probe + [0] * 1000
        c2 = [0] * 1500 + probe + [0] * 1000
        p_c1 = mod.write_wav_pcm16_int_24k(self.base_dir / "cal1.wav", c1)
        p_c2 = mod.write_wav_pcm16_int_24k(self.base_dir / "cal2.wav", c2)
        out_json = self.base_dir / "tract_lag.json"
        rc = mod.main(
            [
                "--mode",
                "tract-lag",
                "--dry-run",
                "--probe-wav",
                str(p_probe),
                "--cal-wav",
                str(p_c1),
                "--cal-wav",
                str(p_c2),
                "--cal-mono-ns",
                "1000000000",
                "--cal-mono-ns",
                "11000000000",
                "--output",
                str(out_json),
            ]
        )
        self.assertEqual(rc, mod.EXIT_OK)
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        rep = t7_eval.evaluate_tract_lag(payload)
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual(rep["session_tract_lag_samples"], 1500.0)

        out_fail = self.base_dir / "tract_lag_xrun.json"
        rc2 = mod.main(
            [
                "--mode",
                "tract-lag",
                "--dry-run",
                "--probe-wav",
                str(p_probe),
                "--cal-wav",
                str(p_c1),
                "--cal-wav",
                str(p_c2),
                "--xrun-count",
                "1",
                "--output",
                str(out_fail),
            ]
        )
        self.assertEqual(rc2, mod.EXIT_GATE_FAIL)
        payload2 = json.loads(out_fail.read_text(encoding="utf-8"))
        self.assertTrue(payload2["alsa_drift_guard_resync_required"])

    def test_tract_lag_cleans_up_arecord_when_aplay_raises(self) -> None:
        terminated = {"killed": False, "closed_out": False, "closed_err": False}

        class FakeStream:
            def __init__(self, key: str) -> None:
                self._key = key

            def close(self) -> None:
                terminated[self._key] = True

        class FakeProc:
            def __init__(self) -> None:
                self.pid = 999999
                self.returncode = None
                self.stdout = FakeStream("closed_out")
                self.stderr = FakeStream("closed_err")

            def poll(self) -> Optional[int]:
                return self.returncode

            def terminate(self) -> None:
                terminated["killed"] = True
                self.returncode = -15

            def wait(self, timeout: float = 1.0) -> int:
                return -15

        def fake_popen(*_a: object, **_kw: object) -> FakeProc:
            return FakeProc()

        def failing_aplay(*_a: object, **_kw: object) -> tuple[int, str, str]:
            raise OSError("aplay not found")

        parser = mod.build_arg_parser()
        work_sub = self.base_dir / "nonexistent_nested" / "work"
        args = parser.parse_args(
            [
                "--mode",
                "tract-lag",
                "--work-dir",
                str(work_sub),
                "--output",
                str(self.base_dir / "lag_err.json"),
            ]
        )
        with self.assertRaises(OSError):
            mod._run_tract_lag_mode(
                args,
                unit_state_fn=lambda _u: "inactive",
                emmc_major_fn=lambda _d: 99999,
                runner_fn=failing_aplay,
                popen_fn=fake_popen,
            )
        self.assertTrue(terminated["killed"])
        self.assertTrue(terminated["closed_out"])
        self.assertTrue(terminated["closed_err"])
        self.assertTrue(work_sub.is_dir())

    def test_camera_preflight_aliases_and_flicker(self) -> None:
        dump_ok = self.base_dir / "v4l2_ok.txt"
        dump_ok.write_text(
            "auto_exposure 0x009a0901 (menu) : min=0 max=3 default=3 value=1\n"
            "exposure_time_absolute 0x009a0902 (int) : min=1 max=5000 step=1 value=250\n"
            "white_balance_automatic 0x0098090c (bool) : default=1 value=0\n",
            encoding="utf-8",
        )
        luma_ok = self.base_dir / "luma_ok.json"
        luma_ok.write_text(
            json.dumps({"fps": 30.0, "luma_values": [120.0 + 0.5 * math.sin(i) for i in range(60)]}),
            encoding="utf-8",
        )
        out_cam = self.base_dir / "cam_ok.json"
        rc = mod.main(
            [
                "--mode",
                "camera-preflight",
                "--dry-run",
                "--from-v4l2-dump",
                str(dump_ok),
                "--from-luma-json",
                str(luma_ok),
                "--output",
                str(out_cam),
            ]
        )
        self.assertEqual(rc, mod.EXIT_OK)
        rep = json.loads(out_cam.read_text(encoding="utf-8"))
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual(rep["manual_exposure_ms"], 25.0)
        self.assertTrue(rep["focus_ctrl_absent"])
        self.assertIsNone(rep["flicker"]["alias_120hz_db"])

        dump_bad = self.base_dir / "v4l2_bad.txt"
        dump_bad.write_text(
            "exposure_auto 0x009a0901 (menu) : min=0 max=3 default=3 value=3\n"
            "exposure_absolute 0x009a0902 (int) : min=1 max=5000 step=1 value=450\n"
            "white_balance_temperature_auto 0x0098090c (bool) : default=1 value=1\n",
            encoding="utf-8",
        )
        luma_bad = self.base_dir / "luma_bad.json"
        luma_bad.write_text(
            json.dumps({"fps": 30.0, "luma_values": [100.0 + 20.0 * ((-1) ** i) for i in range(60)]}),
            encoding="utf-8",
        )
        out_bad = self.base_dir / "cam_bad.json"
        rc_bad = mod.main(
            [
                "--mode",
                "camera-preflight",
                "--dry-run",
                "--from-v4l2-dump",
                str(dump_bad),
                "--from-luma-json",
                str(luma_bad),
                "--output",
                str(out_bad),
            ]
        )
        self.assertEqual(rc_bad, mod.EXIT_GATE_FAIL)
        rep_bad = json.loads(out_bad.read_text(encoding="utf-8"))
        self.assertIn("auto_exposure_disabled", rep_bad["failed_checks"])
        self.assertIn("exposure_le_limit", rep_bad["failed_checks"])
        self.assertIn("awb_locked", rep_bad["failed_checks"])
        self.assertIn("flicker_ok", rep_bad["failed_checks"])

    def test_camera_lock_controls_checks_set_ctrl_rc_and_device_validation(self) -> None:
        v4l2_list = (
            "exposure_auto 0x009a0901 (menu) : min=0 max=3 default=3 value=3\n"
            "exposure_absolute 0x009a0902 (int) : min=1 max=5000 step=1 value=500\n"
            "white_balance_temperature_auto 0x0098090c (bool) : default=1 value=1\n"
        )

        def fail_set_ctrl(argv: list[str], *, timeout_s: float) -> tuple[int, str, str]:
            if "--list-ctrls" in argv:
                return (0, v4l2_list, "")
            return (1, "", "VIDIOC_S_CTRL: failed: Permission denied")

        parser = mod.build_arg_parser()
        args = parser.parse_args(
            [
                "--mode",
                "camera-preflight",
                "--device",
                "/dev/video20",
                "--lock-controls",
                "--output",
                str(self.base_dir / "cam_lock_fail.json"),
            ]
        )
        with self.assertRaises(mod.CollectorError):
            mod._run_camera_preflight_mode(
                args,
                unit_state_fn=lambda _u: "inactive",
                emmc_major_fn=lambda _d: 99999,
                runner_fn=fail_set_ctrl,
            )

        for bad_dev in ("", "-d", "/tmp/video0", "video20"):
            bad_args = parser.parse_args(
                [
                    "--mode",
                    "camera-preflight",
                    f"--device={bad_dev}",
                    "--output",
                    str(self.base_dir / "cam_bad_dev.json"),
                ]
            )
            with self.assertRaises(mod.CollectorError):
                mod._run_camera_preflight_mode(
                    bad_args,
                    unit_state_fn=lambda _u: "inactive",
                    emmc_major_fn=lambda _d: 99999,
                    runner_fn=fail_set_ctrl,
                )

    def test_rejects_dry_run_in_live_mode_and_output_eval_collision(self) -> None:
        # --dry-run must be rejected in live mode across all 3 modes
        for mode_name in ("room-preflight", "tract-lag", "camera-preflight"):
            rc = mod.main(
                [
                    "--mode",
                    mode_name,
                    "--dry-run",
                    "--output",
                    str(self.base_dir / f"{mode_name}_live_dry.json"),
                ]
            )
            self.assertEqual(rc, mod.EXIT_USAGE_ERROR)

        # --output == --eval-out collision must be rejected
        p_sil, p_05, p_30 = self._make_clean_room_wavs("collide")
        same_path = self.base_dir / "same.json"
        rc_col = mod.main(
            [
                "--mode",
                "room-preflight",
                "--dry-run",
                "--silence-wav",
                str(p_sil),
                "--speech-05m-wav",
                str(p_05),
                "--speech-30m-wav",
                str(p_30),
                "--output",
                str(same_path),
                "--eval-out",
                str(same_path),
            ]
        )
        self.assertEqual(rc_col, mod.EXIT_USAGE_ERROR)

    def test_rejects_invalid_numeric_cli_flags_and_symlink_wav_write(self) -> None:
        p_sil, p_05, p_30 = self._make_clean_room_wavs("num")
        bad_invocations = [
            ["--mode", "room-preflight", "--dry-run", "--silence-wav", str(p_sil),
             "--speech-05m-wav", str(p_05), "--speech-30m-wav", str(p_30),
             "--xrun-count", "-1", "--output", str(self.base_dir / "bad1.json")],
            ["--mode", "room-preflight", "--dry-run", "--silence-wav", str(p_sil),
             "--speech-05m-wav", str(p_05), "--speech-30m-wav", str(p_30),
             "--silence-dur-s", "nan", "--output", str(self.base_dir / "bad2.json")],
            ["--mode", "room-preflight", "--dry-run", "--silence-wav", str(p_sil),
             "--speech-05m-wav", str(p_05), "--speech-30m-wav", str(p_30),
             "--speech-dur-s", "inf", "--output", str(self.base_dir / "bad3.json")],
            ["--mode", "camera-preflight", "--dry-run", "--from-v4l2-dump", str(p_sil),
             "--manual-exposure", "-5", "--output", str(self.base_dir / "bad4.json")],
            ["--mode", "tract-lag", "--dry-run", "--probe-wav", str(p_sil),
             "--cal-wav", str(p_05), "--cal-wav", str(p_30),
             "--max-lag-ms", "inf", "--output", str(self.base_dir / "bad5.json")],
            ["--mode", "tract-lag", "--dry-run", "--probe-wav", str(p_sil),
             "--cal-wav", str(p_05), "--cal-wav", str(p_30),
             "--recal-gap-s", "-1", "--output", str(self.base_dir / "bad6.json")],
        ]
        for argv in bad_invocations:
            self.assertEqual(mod.main(argv), mod.EXIT_USAGE_ERROR, msg=f"failed for {argv}")

        # Symlink WAV destination must be rejected
        real_f = self.base_dir / "real.wav"
        real_f.write_bytes(b"")
        sym_f = self.base_dir / "sym.wav"
        sym_f.symlink_to(real_f)
        with self.assertRaises((ValueError, OSError)):
            mod.write_wav_pcm16_int_24k(sym_f, [0] * 100)

    def test_rejects_tmp_output_and_active_bridge(self) -> None:
        p_sil, p_05, p_30 = self._make_clean_room_wavs("tmpguard")
        rc = mod.main(
            [
                "--mode",
                "room-preflight",
                "--dry-run",
                "--silence-wav",
                str(p_sil),
                "--speech-05m-wav",
                str(p_05),
                "--speech-30m-wav",
                str(p_30),
                "--output",
                "/tmp/forbidden_t7_room.json",
            ]
        )
        self.assertEqual(rc, mod.EXIT_USAGE_ERROR)

        parser = mod.build_arg_parser()
        args = parser.parse_args(
            [
                "--mode",
                "camera-preflight",
                "--device",
                "/dev/video20",
                "--output",
                str(self.base_dir / "cam_live.json"),
            ]
        )
        with self.assertRaises(RuntimeError):
            mod._run_camera_preflight_mode(
                args,
                unit_state_fn=lambda _u: "active",
                runner_fn=lambda *_a, **_kw: (0, "", ""),
            )


    def test_validate_work_dir_default_emmc_major_fn_resolves_dag_wrap(self) -> None:
        # Verify default emmc_major_fn=None resolves dag_wrap.read_emmc_major (no AttributeError)
        orig_read = mod.dag_wrap.read_emmc_major
        called = {"dev": None}

        def fake_read(dev: str) -> int:
            called["dev"] = dev
            return 99999

        mod.dag_wrap.read_emmc_major = fake_read
        try:
            nested = self.base_dir / "default_emmc_test" / "sub"
            res = mod._validate_work_dir(nested, emmc_dev="/dev/mmcblk0", check_emmc=True)
            self.assertEqual(called["dev"], "/dev/mmcblk0")
            self.assertTrue(res.is_dir())
        finally:
            mod.dag_wrap.read_emmc_major = orig_read

    def test_camera_lock_controls_checks_exposure_set_ctrl_rc(self) -> None:
        v4l2_list = (
            "exposure_auto 0x009a0901 (menu) : min=0 max=3 default=3 value=3\n"
            "exposure_absolute 0x009a0902 (int) : min=1 max=5000 step=1 value=500\n"
            "white_balance_temperature_auto 0x0098090c (bool) : default=1 value=1\n"
        )

        def fail_on_exposure_set(argv: list[str], *, timeout_s: float) -> tuple[int, str, str]:
            if "--list-ctrls" in argv:
                return (0, v4l2_list, "")
            if any("exposure_absolute=" in a for a in argv):
                return (1, "", "VIDIOC_S_CTRL: Device or resource busy")
            return (0, "", "")

        parser = mod.build_arg_parser()
        for stream_cnt in ("15", "0"):
            args = parser.parse_args(
                [
                    "--mode",
                    "camera-preflight",
                    "--device",
                    "/dev/video20",
                    "--lock-controls",
                    "--stream-count",
                    stream_cnt,
                    "--output",
                    str(self.base_dir / f"cam_exp_fail_{stream_cnt}.json"),
                ]
            )
            with self.assertRaises(mod.CollectorError):
                mod._run_camera_preflight_mode(
                    args,
                    unit_state_fn=lambda _u: "inactive",
                    emmc_major_fn=lambda _d: 99999,
                    runner_fn=fail_on_exposure_set,
                )



    def test_tract_lag_rejects_noise_and_50hz_hum(self) -> None:
        sr = mod.SAMPLE_RATE_HZ
        probe = mod.synthesize_tract_lag_probe(sr)
        # Pure 50 Hz mains hum (no chirp) must stay far below min_peak_corr=0.25
        hum = [int(round(3200.0 * math.sin(2.0 * math.pi * 50.0 * i / sr))) for i in range(sr * 2)]
        est_hum = mod.estimate_tract_lag_coarse_to_fine(probe, hum, sample_rate_hz=sr)
        self.assertLess(est_hum["peak_corr"], 0.25)

        # Deterministic pseudo-random white noise must also stay far below 0.25
        state = 123456789
        noise = []
        for _ in range(sr * 2):
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            noise.append(int((state / 2147483648.0 - 0.5) * 4000.0))
        est_noise = mod.estimate_tract_lag_coarse_to_fine(probe, noise, sample_rate_hz=sr)
        self.assertLess(est_noise["peak_corr"], 0.25)

    def test_tract_lag_live_single_capture_multi_probe_drift(self) -> None:
        sr = mod.SAMPLE_RATE_HZ
        probe = mod.synthesize_tract_lag_probe(sr)
        calls = {"popen": 0, "aplay": 0}
        lag0 = 1424
        lag1 = 1428  # +4 samples over 10.0 s = +16.67 ppm (well within 100 ppm)

        class DummyProc:
            def __init__(self, cap_path: Path, dur_s: int) -> None:
                self._cap_path = cap_path
                self._dur_s = dur_s
                self.returncode = 0
                self.stdout = None
                self.stderr = None

            def poll(self) -> int:
                return 0

            def communicate(self, timeout: float = 10.0) -> tuple[str, str]:
                n_frames = self._dur_s * sr
                buf = [0] * n_frames
                off0 = int(round(0.25 * sr))
                off1 = off0 + int(round(10.0 * sr))
                for off, lag in ((off0, lag0), (off1, lag1)):
                    start = off + lag
                    buf[start : start + len(probe)] = probe
                mod.write_wav_pcm16_int_24k(self._cap_path, buf)
                return ("", "")

        def fake_popen(argv: list[str], **_kw: object) -> DummyProc:
            calls["popen"] += 1
            dur_s = int(argv[argv.index("-d") + 1])
            cap_path = Path(argv[-1])
            return DummyProc(cap_path, dur_s)

        def fake_aplay(argv: list[str], *, timeout_s: float) -> tuple[int, str, str]:
            calls["aplay"] += 1
            self.assertEqual(argv[0], "aplay")
            self.assertGreater(timeout_s, 10.0)
            return (0, "", "")

        parser = mod.build_arg_parser()
        out_in = self.base_dir / "single_stream_in.json"
        out_eval = self.base_dir / "single_stream_eval.json"
        args = parser.parse_args(
            [
                "--mode",
                "tract-lag",
                "--capture-device",
                "plughw:3,0",
                "--playback-device",
                "plughw:2,0",
                "--points",
                "2",
                "--recal-gap-s",
                "10.0",
                "--work-dir",
                str(self.base_dir / "single_work"),
                "--output",
                str(out_in),
                "--eval-out",
                str(out_eval),
            ]
        )
        rc, res = mod._run_tract_lag_mode(
            args,
            unit_state_fn=lambda _u: "inactive",
            emmc_major_fn=lambda _d: 99999,
            runner_fn=fake_aplay,
            popen_fn=fake_popen,
        )
        self.assertEqual(calls["popen"], 1)
        self.assertEqual(calls["aplay"], 1)
        self.assertEqual(rc, mod.EXIT_OK)
        self.assertEqual(res["eval_report"]["verdict"], "PASS")
        pts = res["input_payload"]["calibration_points"]
        self.assertEqual(len(pts), 2)
        self.assertAlmostEqual((pts[1]["mono_ns"] - pts[0]["mono_ns"]) / 1e9, 10.0, places=3)
        self.assertEqual(pts[0]["measured_lag_samples"], 0.0)
        self.assertLessEqual(abs(pts[1]["measured_lag_samples"] - (lag1 - lag0)), 1.0)
        self.assertLessEqual(abs(res["eval_report"]["drift_ppm"] - 16.6667), 5.0)
        self.assertEqual(res["input_payload"]["lag_measurement_mode"], "relative_drift_only")
        self.assertFalse(res["input_payload"]["absolute_lag_valid"])

    def test_tract_lag_rejects_capture_exceeding_max_wav_frames(self) -> None:
        called = {"popen": False}

        def fail_if_called(*_a: object, **_kw: object) -> object:
            called["popen"] = True
            raise AssertionError("popen should not be called when exceeding MAX_WAV_FRAMES")

        parser = mod.build_arg_parser()
        args = parser.parse_args(
            [
                "--mode",
                "tract-lag",
                "--points",
                "100",
                "--recal-gap-s",
                "10.0",
                "--work-dir",
                str(self.base_dir / "over_limit_work"),
                "--output",
                str(self.base_dir / "over_limit.json"),
            ]
        )
        with self.assertRaises(mod.CollectorError):
            mod._run_tract_lag_mode(
                args,
                unit_state_fn=lambda _u: "inactive",
                emmc_major_fn=lambda _d: 99999,
                popen_fn=fail_if_called,
            )
        self.assertFalse(called["popen"])


    def test_room_preflight_dc_drift_hpf_preserves_rt60_and_raw_dc(self) -> None:
        sr = mod.SAMPLE_RATE_HZ

        def lcg_noise(n_samples: int, amp: float, seed: int) -> list[float]:
            st = seed
            out: list[float] = []
            for _ in range(n_samples):
                st = (1103515245 * st + 12345) & 0x7FFFFFFF
                out.append((st / 1073741824.0 - 1.0) * amp)
            return out

        def make_speech(amp: float, seed: int) -> list[int]:
            n_total = sr * 3
            noise = lcg_noise(n_total, 38.0, seed)
            out: list[int] = []
            for i in range(n_total):
                if i < sr:
                    env = 1.0
                else:
                    env = math.exp(-30.0 * (i - sr) / float(sr))
                sig = amp * env * (
                    0.7 * math.sin(2.0 * math.pi * 440.0 * i / sr)
                    + 0.3 * math.sin(2.0 * math.pi * 880.0 * i / sr)
                )
                dc_drift = 100.0 + 160.0 * (i / float(n_total - 1))
                out.append(max(-32767, min(32767, int(round(sig + noise[i] + dc_drift)))))
            return out

        sil_n = sr * 2
        sil_noise = lcg_noise(sil_n, 38.0, 11)
        sil_dc = [
            max(-32767, min(32767, int(round(sil_noise[i] + 100.0 + 30.0 * (i / float(sil_n - 1))))))
            for i in range(sil_n)
        ]
        sp05_dc = make_speech(3200.0, 21)
        sp30_dc = make_speech(2000.0, 31)

        agc_ok = {
            "alsa_agc_enabled": False,
            "alsa_denoise_enabled": False,
            "agc_source": "operator_confirmed",
            "denoise_source": "operator_confirmed",
            "probes_run": [],
        }
        spec_relaxed = {
            "min_snr_db_05m": 30.0,
            "min_snr_db_30m": 30.0,
            "max_duration_s": 600.0,
            "max_dc_offset": 0.01,
            "max_rt60_s": 0.55,
        }
        payload, diag = mod.compute_room_preflight_payload(
            silence_pcm=sil_dc,
            speech_05m_pcm=sp05_dc,
            speech_30m_pcm=sp30_dc,
            mic_device_id="canyon_cwc5_usb",
            room_id="room_main",
            duration_s=8.0,
            xrun_count=0,
            agc_info=agc_ok,
            preregistered_spec=spec_relaxed,
        )
        self.assertGreater(abs(payload["dc_offset"]), 0.005)
        self.assertLess(abs(payload["dc_offset"]), 0.009)
        self.assertLess(diag["rt60_05m_s"], 0.55)
        self.assertLess(diag["rt60_30m_s"], 0.55)
        rep_ok = t7_eval.evaluate_room_preflight(payload)
        self.assertEqual(rep_ok["verdict"], "PASS")
        self.assertGreaterEqual(rep_ok["snr_05m_db"], 30.0)
        self.assertGreaterEqual(rep_ok["snr_30m_db"], 30.0)

        # Strict 0.005 DC gate must still fail honestly on raw DC bias
        payload_strict = dict(payload)
        payload_strict["preregistered_spec"] = dict(spec_relaxed, max_dc_offset=0.005)
        rep_strict = t7_eval.evaluate_room_preflight(payload_strict)
        self.assertEqual(rep_strict["verdict"], "ROOM_FIX_NEEDED")
        self.assertFalse(rep_strict["checks"]["dc_offset_ok"])

    def test_b1_derive_alsa_card_and_strict_amixer_fail_closed(self) -> None:
        self.assertEqual(mod._derive_alsa_card("hw:3,0"), "3")
        self.assertEqual(mod._derive_alsa_card("plughw:3,0"), "3")
        self.assertEqual(mod._derive_alsa_card("plughw:CARD=CWC5,DEV=0"), "CWC5")
        self.assertEqual(mod._derive_alsa_card("hw:CARD=2,DEV=0"), "2")
        self.assertEqual(mod._derive_alsa_card("hw:USB,0"), "USB")
        self.assertIsNone(mod._derive_alsa_card("default"))
        self.assertIsNone(mod._derive_alsa_card("-bad"))

        seen_cmds = []

        def fake_no_agc_controls(argv, **_kw):
            seen_cmds.append(list(argv))
            if argv[0] == "amixer":
                return (0, "numid=1,iface=MIXER,name='Master Playback Volume'\n  : values=40\n", "")
            return (1, "", "")

        info_missing = mod.inspect_alsa_agc_denoise(
            card=None,
            alsa_device="plughw:3,0",
            confirm_agc_off=False,
            confirm_denoise_off=False,
            runner_fn=fake_no_agc_controls,
        )
        self.assertEqual(seen_cmds[0], ["amixer", "-c", "3", "contents"])
        self.assertEqual(info_missing["effective_card"], "3")
        self.assertTrue(info_missing["alsa_agc_enabled"])
        self.assertTrue(info_missing["alsa_denoise_enabled"])
        self.assertEqual(info_missing["agc_source"], "fail_closed_unknown")
        self.assertEqual(info_missing["denoise_source"], "fail_closed_unknown")

        def fake_verified_off(argv, **_kw):
            if argv[0] == "amixer":
                out = (
                    "numid=4,iface=MIXER,name='Auto Gain Control'\n  : values=off\n"
                    "numid=5,iface=MIXER,name='Noise Suppression'\n  : values=off,off\n"
                )
                return (0, out, "")
            return (1, "", "")

        info_ok = mod.inspect_alsa_agc_denoise(
            card=None,
            alsa_device="hw:3,0",
            confirm_agc_off=False,
            confirm_denoise_off=False,
            runner_fn=fake_verified_off,
        )
        self.assertFalse(info_ok["alsa_agc_enabled"])
        self.assertFalse(info_ok["alsa_denoise_enabled"])
        self.assertEqual(info_ok["agc_source"], "amixer_verified")
        self.assertEqual(info_ok["denoise_source"], "amixer_verified")

        def fake_ambiguous_val(argv, **_kw):
            if argv[0] == "amixer":
                return (0, "numid=4,iface=MIXER,name='Auto Gain Control'\n  : values=50\n", "")
            return (1, "", "")

        info_amb = mod.inspect_alsa_agc_denoise(
            card=3,
            confirm_agc_off=False,
            confirm_denoise_off=False,
            runner_fn=fake_ambiguous_val,
        )
        self.assertTrue(info_amb["alsa_agc_enabled"])
        self.assertEqual(info_amb["agc_source"], "fail_closed_unknown")

    def test_b2_rt60_synthetic_accuracy_and_fail_closed(self) -> None:
        sr = mod.SAMPLE_RATE_HZ
        noise_rms = 0.003
        # Deterministic pseudo-noise floor at SNR ~30 dB relative to 0.10 speech peak
        rng_state = 1234567

        def _next_noise() -> float:
            nonlocal rng_state
            rng_state = (1103515245 * rng_state + 12345) & 0x7FFFFFFF
            return ((rng_state / 0x7FFFFFFF) * 2.0 - 1.0) * noise_rms * math.sqrt(3.0)

        for true_rt60 in (0.30, 0.50, 0.70):
            tau = true_rt60 / math.log(1000.0)
            xs = []
            # 0.25 s voiced burst + 1.5 s exponential decay
            for n in range(int(0.25 * sr)):
                xs.append(0.10 * math.sqrt(2.0) * math.sin(2.0 * math.pi * 440.0 * n / sr) + _next_noise())
            for n in range(int(1.50 * sr)):
                env = 0.10 * math.sqrt(2.0) * math.exp(-(n / float(sr)) / tau)
                xs.append(env * math.sin(2.0 * math.pi * 440.0 * n / sr) + _next_noise())
            est = mod.estimate_voiced_tail_rt60_s(xs, noise_floor_rms=noise_rms, sample_rate_hz=sr)
            self.assertLessEqual(abs(est - true_rt60) / true_rt60, 0.10, f"true={true_rt60}, est={est}")
            if true_rt60 > 0.55:
                self.assertGreater(est, 0.55)

        # Fail-closed unmeasurable cases must return 5.0 (never false PASS <= 0.55)
        self.assertEqual(mod.estimate_voiced_tail_rt60_s([0.0] * sr, noise_floor_rms=noise_rms, sample_rate_hz=sr), 5.0)
        self.assertEqual(mod.estimate_voiced_tail_rt60_s([0.1] * 100, noise_floor_rms=noise_rms, sample_rate_hz=sr), 5.0)
        abrupt = [0.1 * math.sin(2.0 * math.pi * 440.0 * n / sr) for n in range(int(0.3 * sr))] + [0.0] * int(0.5 * sr)
        self.assertEqual(mod.estimate_voiced_tail_rt60_s(abrupt, noise_floor_rms=noise_rms, sample_rate_hz=sr), 5.0)
        continuous = [0.1 * math.sin(2.0 * math.pi * 440.0 * n / sr) for n in range(int(0.6 * sr))]
        self.assertEqual(mod.estimate_voiced_tail_rt60_s(continuous, noise_floor_rms=noise_rms, sample_rate_hz=sr), 5.0)

    def test_b3_live_tract_lag_invariant_to_process_start_delay(self) -> None:
        sr = mod.SAMPLE_RATE_HZ
        probe = mod.synthesize_tract_lag_probe(sr)
        results = []
        for base_delay in (1424, 6000):
            lag0, lag1 = base_delay, base_delay + 4
            out_p = self.base_dir / f"b3_tract_{base_delay}.json"
            work_d = self.base_dir / f"b3_work_{base_delay}"
            work_d.mkdir(parents=True, exist_ok=True)
            def _make_popen(l0: int, l1: int):
                def _popen(argv, **_kw):
                    cap_path = Path(argv[-1])
                    dur_s = int(argv[argv.index("-d") + 1])
                    off0 = int(round(0.25 * sr))
                    off1 = off0 + int(round(10.0 * sr))
                    buf = [0] * (dur_s * sr)
                    for i, v in enumerate(probe):
                        buf[off0 + l0 + i] = v
                        buf[off1 + l1 + i] = v
                    mod.write_wav_pcm16_int_24k(cap_path, buf)

                    class _FakeProc:
                        returncode = 0
                        stdout = None
                        stderr = None

                        def poll(self):
                            return 0

                        def communicate(self, timeout=None):
                            return ("", "")

                    return _FakeProc()
                return _popen

            parser = mod.build_arg_parser()
            args = parser.parse_args(
                [
                    "--mode",
                    "tract-lag",
                    "--points",
                    "2",
                    "--recal-gap-s",
                    "10.0",
                    "--max-lag-ms",
                    "350.0",
                    "--work-dir",
                    str(work_d),
                    "--output",
                    str(out_p),
                ]
            )
            rc, res = mod._run_tract_lag_mode(
                args,
                unit_state_fn=lambda _u: "inactive",
                emmc_major_fn=lambda _d: 99999,
                runner_fn=lambda _argv, **_kw: (0, "", ""),
                popen_fn=_make_popen(lag0, lag1),
            )
            self.assertEqual(rc, mod.EXIT_OK)
            results.append(res)

        pts_a = results[0]["input_payload"]["calibration_points"]
        pts_b = results[1]["input_payload"]["calibration_points"]
        self.assertEqual(pts_a[0]["measured_lag_samples"], 0.0)
        self.assertEqual(pts_b[0]["measured_lag_samples"], 0.0)
        self.assertAlmostEqual(pts_a[1]["measured_lag_samples"], pts_b[1]["measured_lag_samples"], places=3)
        self.assertAlmostEqual(results[0]["eval_report"]["drift_ppm"], results[1]["eval_report"]["drift_ppm"], places=3)

    def test_b1_unresolvable_device_cannot_be_amixer_verified(self) -> None:
        all_off = (
            "numid=1,iface=MIXER,name='Auto Gain Control'\n"
            "  : values=off\n"
            "numid=2,iface=MIXER,name='Noise Suppression'\n"
            "  : values=off\n"
        )

        def fake_runner(argv, timeout_s=5.0):
            if argv and argv[0] == "amixer":
                return (0, all_off, "")
            return (1, "", "")

        for dev in ("default", "pulse"):
            res = mod.inspect_alsa_agc_denoise(
                card=None,
                confirm_agc_off=False,
                confirm_denoise_off=False,
                alsa_device=dev,
                runner_fn=fake_runner,
            )
            self.assertIsNone(res["effective_card"])
            self.assertTrue(res["alsa_agc_enabled"])
            self.assertTrue(res["alsa_denoise_enabled"])
            self.assertEqual(res["agc_source"], "fail_closed_unknown")
            self.assertEqual(res["denoise_source"], "fail_closed_unknown")

    def test_b1_conflicting_card_and_device_rejected(self) -> None:
        all_off = (
            "numid=1,iface=MIXER,name='Auto Gain Control'\n"
            "  : values=off\n"
            "numid=2,iface=MIXER,name='Noise Suppression'\n"
            "  : values=off\n"
        )

        def fake_runner(argv, timeout_s=5.0):
            return (0, all_off, "")

        with self.assertRaises(mod.CollectorError):
            mod.inspect_alsa_agc_denoise(
                card=0,
                confirm_agc_off=False,
                confirm_denoise_off=False,
                alsa_device="hw:3,0",
                runner_fn=fake_runner,
            )


if __name__ == "__main__":
    unittest.main()
