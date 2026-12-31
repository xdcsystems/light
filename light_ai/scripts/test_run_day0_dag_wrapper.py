#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for run_day0_dag_wrapper.py."""

from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import io
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import unittest

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bio_day0_dag_orchestrator as dag_eval  # noqa: E402
import run_day0_dag_wrapper as wrapper  # noqa: E402

_HEX_A = "a" * 64
_HEX_B = "b" * 64
_HEX_C = "c" * 64
_FIXED_DT = datetime(2026, 12, 31, 8, 0, 0, tzinfo=timezone.utc)


def _write_json(path: Path, obj: object) -> Path:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _make_t5_payload(*, target_success: bool = True) -> dict[str, object]:
    ewc_on_acc_a3 = 0.86 if target_success else 0.40
    return {
        "preregistered_spec": {
            "min_probes_per_lesson": 20,
            "retention_band_drop_max": 0.15,
            "acquisition_min_acc": 0.80,
            "min_nonzero_ewc_delta_frac": 0.10,
            "ewc_lambda_label": "lambda_0.5",
        },
        "ewc_on": {
            "rng_seed": 42,
            "episodes_sha256": _HEX_A,
            "probes_sha256": _HEX_B,
            "probes_per_lesson": 24,
            "acc_a_after_n1": 0.90,
            "acc_a_after_n2": 0.88,
            "acc_a_after_n3": ewc_on_acc_a3,
            "acc_b_after_n2": 0.86,
            "acc_b_after_n3": 0.84,
            "acc_c_after_n3": 0.85,
            "ewc_protected_nonzero_delta_frac": 0.35,
            "conflict_probe_margin_b_vs_a": 0.20,
            "weight_norm_drift": 0.05,
            "fa_sprt_rate": 0.01,
            "prune_count": 3,
        },
        "ewc_off": {
            "rng_seed": 42,
            "episodes_sha256": _HEX_A,
            "probes_sha256": _HEX_B,
            "probes_per_lesson": 24,
            "acc_a_after_n1": 0.90,
            "acc_a_after_n2": 0.65,
            "acc_a_after_n3": 0.50,
            "acc_b_after_n2": 0.86,
            "acc_b_after_n3": 0.85,
            "acc_c_after_n3": 0.85,
            "ewc_protected_nonzero_delta_frac": 0.35,
            "conflict_probe_margin_b_vs_a": 0.20,
            "weight_norm_drift": 0.08,
            "fa_sprt_rate": 0.02,
            "prune_count": 4,
        },
    }


def _make_room_preflight_payload(*, agc_enabled: bool = False) -> dict[str, object]:
    return {
        "preregistered_spec": {
            "min_snr_db_05m": 30.0,
            "min_snr_db_30m": 20.0,
            "max_duration_s": 600.0,
            "max_dc_offset": 0.02,
            "max_rt60_s": 0.6,
        },
        "mic_device_id": "hw:1,0",
        "room_id": "room_main",
        "duration_s": 120.0,
        "alsa_agc_enabled": agc_enabled,
        "alsa_denoise_enabled": False,
        "xrun_count": 0,
        "dc_offset": 0.001,
        "clipping_samples": 0,
        "voiced_tail_rt60_s": 0.35,
        "noise_floor_rms": 0.002,
        "measurements_m": {
            "0.5": {"speech_rms_db": -18.0, "noise_floor_db": -52.0},
            "3.0": {"speech_rms_db": -26.0, "noise_floor_db": -52.0},
        },
    }


def _make_tract_lag_payload(*, resync_required: bool = False) -> dict[str, object]:
    return {
        "preregistered_spec": {
            "sample_rate_hz": 24000,
            "max_drift_ppm": 50.0,
            "max_recal_interval_s": 3600.0,
            "dead_zone_margin_db": 1.0,
        },
        "calibration_points": [
            {"mono_ns": 1_000_000_000, "measured_lag_samples": 48.0},
            {"mono_ns": 61_000_000_000, "measured_lag_samples": 48.02},
        ],
        "alsa_drift_guard_resync_required": resync_required,
        "current_mono_ns": 120_000_000_000,
    }


def _make_lrr_payload(*, thermal_ok: bool = True, kill9_ok: bool = True) -> dict[str, object]:
    return {
        "plasticity_requested": True,
        "degradation_hierarchy_recorded": True,
        "kill9_pair_atomicity_verified": kill9_ok,
        "nightly_fsm_and_kws_drill_passed": True,
        "hil_audio_passed": True,
        "memory_worst_case_post_fix1_passed": True,
        "exp_c2_b_d_signed_off": True,
        "stop_cock_and_offline_digest_ready": True,
        "mali_twin_and_repeat_det_passed": True,
        "learning_ablation_passed": True,
        "rt_p99_mixed_passed": True,
        "thermal_burnin_passed": thermal_ok,
    }


class Day0DagWrapperTest(unittest.TestCase):
    def setUp(self) -> None:
        # Keep test sandbox outside /tmp so validate_no_tmp_and_no_symlink is exercised for real.
        base_parent = SCRIPT_DIR.parent / ".test_w1_1_sandbox"
        base_parent.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(dir=str(base_parent))
        self.root = Path(self._tmp.name)
        self._base_parent = base_parent

    def tearDown(self) -> None:
        self._tmp.cleanup()
        try:
            self._base_parent.rmdir()
        except OSError:
            pass

    def test_bridge_active_refused_fail_closed(self) -> None:
        metrics_p = _write_json(self.root / "t5_in.json", _make_t5_payload())
        out_p = self.root / "t5_out.json"
        code = wrapper.main(
            ["--mode", "t5", "--metrics-json", str(metrics_p), "--output", str(out_p)],
            unit_state_fn=lambda _u: "active",
            emmc_major_fn=lambda _d: 999999,
            clock_fn=lambda: _FIXED_DT,
        )
        self.assertEqual(code, dag_eval.EXIT_INTERNAL_ERROR)
        self.assertFalse(out_p.exists())

    def test_emmc_output_refused_fail_closed(self) -> None:
        metrics_p = _write_json(self.root / "t5_in.json", _make_t5_payload())
        out_p = self.root / "t5_out.json"
        actual_major = os.major(os.stat(self.root).st_dev)
        code = wrapper.main(
            ["--mode", "t5", "--metrics-json", str(metrics_p), "--output", str(out_p)],
            unit_state_fn=lambda _u: "inactive",
            emmc_major_fn=lambda _d: actual_major,
            clock_fn=lambda: _FIXED_DT,
        )
        self.assertEqual(code, dag_eval.EXIT_INTERNAL_ERROR)
        self.assertFalse(out_p.exists())

    def test_tmp_and_symlink_refused(self) -> None:
        metrics_p = _write_json(self.root / "t5_in.json", _make_t5_payload())
        code_tmp = wrapper.main(
            ["--mode", "t5", "--dry-run", "--metrics-json", str(metrics_p), "--output", "/tmp/x.json"],
            clock_fn=lambda: _FIXED_DT,
        )
        self.assertEqual(code_tmp, dag_eval.EXIT_USAGE_ERROR)

        sym_in = self.root / "sym_in.json"
        sym_in.symlink_to(metrics_p)
        code_sym = wrapper.main(
            ["--mode", "t5", "--dry-run", "--metrics-json", str(sym_in)],
            clock_fn=lambda: _FIXED_DT,
        )
        self.assertEqual(code_sym, dag_eval.EXIT_USAGE_ERROR)

    def test_t5_target_success_vs_catastrophic_forgetting_and_k58(self) -> None:
        ok_in = _write_json(self.root / "t5_ok.json", _make_t5_payload(target_success=True))
        k58_ok = _write_json(self.root / "k58_ok.json", {"passed": True, "limiters_verified": 3})
        out_ok = self.root / "t5_ok_out.json"
        rec_ok = self.root / "T5.json"

        code_ok = wrapper.main(
            [
                "--mode",
                "t5",
                "--metrics-json",
                str(ok_in),
                "--k58-json",
                str(k58_ok),
                "--require-k58",
                "--output",
                str(out_ok),
                "--stage-record-out",
                str(rec_ok),
                "--prereg-spec-sha256",
                _HEX_C,
                "--start-ts-utc",
                "2026-12-31T07:00:00Z",
                "--end-ts-utc",
                "2026-12-31T07:30:00Z",
            ],
            unit_state_fn=lambda _u: "inactive",
            emmc_major_fn=lambda _d: 999999,
            clock_fn=lambda: _FIXED_DT,
        )
        self.assertEqual(code_ok, dag_eval.EXIT_OK)
        self.assertEqual(stat.S_IMODE(os.stat(out_ok).st_mode), 0o644)
        rec = json.loads(rec_ok.read_text(encoding="utf-8"))
        self.assertEqual(rec["status"], "PASS")
        self.assertEqual(
            rec["report_json_sha256"],
            hashlib.sha256(out_ok.read_bytes()).hexdigest().lower(),
        )

        # Evaluator exits 0 on CATASTROPHIC_FORGETTING, wrapper must fail closed (EXIT_GATE_FAIL=3).
        bad_in = _write_json(self.root / "t5_bad.json", _make_t5_payload(target_success=False))
        code_bad = wrapper.main(
            ["--mode", "t5", "--dry-run", "--metrics-json", str(bad_in)],
            clock_fn=lambda: _FIXED_DT,
        )
        self.assertEqual(code_bad, dag_eval.EXIT_GATE_FAIL)

        # Missing K-58 when --require-k58 is set must fail closed.
        code_no_k58 = wrapper.main(
            ["--mode", "t5", "--dry-run", "--metrics-json", str(ok_in), "--require-k58"],
            clock_fn=lambda: _FIXED_DT,
        )
        self.assertEqual(code_no_k58, dag_eval.EXIT_GATE_FAIL)

    def test_t7_preflight_pass_and_agc_fail(self) -> None:
        room_ok = _write_json(self.root / "room_ok.json", _make_room_preflight_payload(agc_enabled=False))
        lag_ok = _write_json(self.root / "lag_ok.json", _make_tract_lag_payload(resync_required=False))
        manifest_f = _write_json(self.root / "t7_manifest.json", {"items": []})
        out_p = self.root / "t7_out.json"
        rec_p = self.root / "T7.json"

        code_ok = wrapper.main(
            [
                "--mode",
                "t7-preflight",
                "--dry-run",
                "--room-preflight-json",
                str(room_ok),
                "--tract-lag-json",
                str(lag_ok),
                "--output",
                str(out_p),
                "--stage-record-out",
                str(rec_p),
                "--t7-manifest-file",
                str(manifest_f),
                "--t7-quiet-window-verified",
                "--t7-validator-status",
                "PASS",
                "--t7-neon-consent",
                "--prereg-spec-sha256",
                _HEX_C,
                "--start-ts-utc",
                "2026-12-31T08:00:00Z",
                "--end-ts-utc",
                "2026-12-31T09:00:00Z",
            ],
            clock_fn=lambda: _FIXED_DT,
        )
        self.assertEqual(code_ok, dag_eval.EXIT_OK)
        rec = json.loads(rec_p.read_text(encoding="utf-8"))
        self.assertEqual(rec["status"], "PASS")
        self.assertEqual(
            rec["t7_checks"]["manifest_sha256"],
            hashlib.sha256(manifest_f.read_bytes()).hexdigest().lower(),
        )

        room_bad = _write_json(self.root / "room_bad.json", _make_room_preflight_payload(agc_enabled=True))
        code_bad = wrapper.main(
            ["--mode", "t7-preflight", "--dry-run", "--room-preflight-json", str(room_bad)],
            clock_fn=lambda: _FIXED_DT,
        )
        self.assertEqual(code_bad, dag_eval.EXIT_GATE_FAIL)

    def test_t8_lrr_launch_full_guarded_and_nogo(self) -> None:
        guarded_in = _write_json(self.root / "lrr_guarded.json", _make_lrr_payload(thermal_ok=False))
        code_guarded = wrapper.main(
            ["--mode", "t8-lrr", "--dry-run", "--lrr-input-json", str(guarded_in)],
            clock_fn=lambda: _FIXED_DT,
        )
        self.assertEqual(code_guarded, dag_eval.EXIT_OK)

        code_strict = wrapper.main(
            [
                "--mode",
                "t8-lrr",
                "--dry-run",
                "--lrr-input-json",
                str(guarded_in),
                "--require-launch-full",
            ],
            clock_fn=lambda: _FIXED_DT,
        )
        self.assertEqual(code_strict, dag_eval.EXIT_GATE_FAIL)

        nogo_in = _write_json(self.root / "lrr_nogo.json", _make_lrr_payload(kill9_ok=False))
        code_nogo = wrapper.main(
            ["--mode", "t8-lrr", "--dry-run", "--lrr-input-json", str(nogo_in)],
            clock_fn=lambda: _FIXED_DT,
        )
        self.assertEqual(code_nogo, dag_eval.EXIT_GATE_FAIL)

    def test_assemble_dag_end_to_end_day0_go_with_sha256_hydration(self) -> None:
        stage_dir = self.root / "stages"
        stage_dir.mkdir()
        prereg = _write_json(self.root / "prereg.json", {"version": 1})
        artifact = _write_json(self.root / "artifact.json", {"ok": True})
        t7_manifest = _write_json(self.root / "t7_manifest.json", {"dataset": "c2"})

        schedule = [
            ("T1", "2026-12-30T20:00:00Z", "2026-12-30T20:05:00Z", True),
            ("T2", "2026-12-30T20:10:00Z", "2026-12-30T20:15:00Z", False),
            ("T6", "2026-12-30T20:20:00Z", "2026-12-30T20:25:00Z", False),
            ("T3", "2026-12-30T21:00:00Z", "2026-12-30T22:00:00Z", True),
            ("T4", "2026-12-31T00:00:00Z", "2026-12-31T06:00:00Z", True),
            ("T5", "2026-12-31T07:00:00Z", "2026-12-31T07:30:00Z", False),
            ("T7", "2026-12-31T08:00:00Z", "2026-12-31T09:00:00Z", False),
            ("T8", "2026-12-31T09:10:00Z", "2026-12-31T09:15:00Z", False),
        ]
        for sid, t0, t1, rt in schedule:
            rep = _write_json(self.root / f"rep_{sid}.json", {"stage": sid, "pass": True})
            entry: dict[str, object] = {
                "status": "PASS",
                "host": "coolpi",
                "uses_rt_channel": rt,
                "is_build_job": False,
                "start_ts_utc": t0,
                "end_ts_utc": t1,
                "report_json_path": str(rep),
                "prereg_spec_path": str(prereg),
                "input_artifact_paths": {"art": str(artifact)},
            }
            if sid == "T6":
                entry["is_test_snapshot"] = True
            if sid == "T7":
                entry["t7_checks"] = {
                    "quiet_window_verified": True,
                    "validator_status": "PASS",
                    "manifest_path": str(t7_manifest),
                    "neon_consent": True,
                }
            _write_json(stage_dir / f"{sid}.json", entry)

        out_manifest = self.root / "dag_manifest.json"
        out_verdict = self.root / "dag_verdict.json"
        code = wrapper.main(
            [
                "--mode",
                "assemble-dag",
                "--dry-run",
                "--stage-dir",
                str(stage_dir),
                "--output",
                str(out_manifest),
                "--verdict-output",
                str(out_verdict),
            ],
            clock_fn=lambda: _FIXED_DT,
        )
        self.assertEqual(code, dag_eval.EXIT_OK)
        verdict_obj = json.loads(out_verdict.read_text(encoding="utf-8"))
        self.assertEqual(verdict_obj["verdict"], "DAY0_GO")
        self.assertTrue(verdict_obj["plasticity_on_allowed"])
        self.assertEqual(verdict_obj["concurrency_violations"], [])

    def test_run_command_guarded_success_and_nonzero_fail(self) -> None:
        meta = wrapper.run_command_guarded(
            [sys.executable, "-c", "print('ok')"],
            timeout_s=5.0,
            clock_fn=lambda: _FIXED_DT,
        )
        self.assertEqual(meta["returncode"], 0)
        self.assertNotEqual(meta["start_ts_utc"], meta["end_ts_utc"])

        with self.assertRaises(RuntimeError):
            wrapper.run_command_guarded(
                [sys.executable, "-c", "import sys; sys.exit(2)"],
                timeout_s=5.0,
                clock_fn=lambda: _FIXED_DT,
            )


    def test_assemble_dag_manifest_and_stage_record_override(self) -> None:
        base_manifest = _write_json(
            self.root / "base.json",
            {
                "host": "coolpi",
                "stages": {
                    "T1": {
                        "status": "PASS",
                        "host": "coolpi",
                        "uses_rt_channel": True,
                        "is_build_job": False,
                        "start_ts_utc": "2026-12-30T20:00:00Z",
                        "end_ts_utc": "2026-12-30T20:05:00Z",
                        "report_json_sha256": _HEX_A.upper(),
                        "input_artifacts_sha256": _HEX_B.upper(),
                        "prereg_spec_sha256": _HEX_C.upper(),
                    }
                },
            },
        )
        t2_rec = _write_json(
            self.root / "t2_rec.json",
            {
                "status": "PASS",
                "host": "coolpi",
                "uses_rt_channel": False,
                "is_build_job": False,
                "start_ts_utc": "2026-12-30T20:10:00Z",
                "end_ts_utc": "2026-12-30T20:15:00Z",
                "report_json_sha256": _HEX_A,
                "input_artifacts_sha256": _HEX_B,
                "prereg_spec_sha256": _HEX_C,
            },
        )
        out_m = self.root / "assembled.json"
        out_v = self.root / "verdict.json"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = wrapper.main(
                [
                    "--mode",
                    "assemble-dag",
                    "--dry-run",
                    "--manifest",
                    str(base_manifest),
                    "--stage-record",
                    f"T2={t2_rec}",
                    "--output",
                    str(out_m),
                    "--verdict-output",
                    str(out_v),
                ],
                clock_fn=lambda: _FIXED_DT,
            )
        # Missing T3..T8 => NO_GO (EXIT_GATE_FAIL), but T1 and T2 must both be accepted and normalized.
        self.assertEqual(code, dag_eval.EXIT_GATE_FAIL)
        assembled = json.loads(out_m.read_text(encoding="utf-8"))
        self.assertEqual(assembled["stages"]["T1"]["report_json_sha256"], _HEX_A)
        self.assertIn("T2", assembled["stages"])
        verdict = json.loads(out_v.read_text(encoding="utf-8"))
        self.assertEqual(verdict["stages"]["T1"]["effective_status"], "PASS")
        self.assertEqual(verdict["stages"]["T2"]["effective_status"], "PASS")

        # Unknown stage ID must fail closed with EXIT_USAGE_ERROR.
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            bad_code = wrapper.main(
                ["--mode", "assemble-dag", "--dry-run", "--stage-record", f"T99={t2_rec}"],
                clock_fn=lambda: _FIXED_DT,
            )
        self.assertEqual(bad_code, dag_eval.EXIT_USAGE_ERROR)

    def test_t7_checks_incomplete_sets_output_and_record_fail(self) -> None:
        room_ok = _write_json(self.root / "room_ok.json", _make_room_preflight_payload(agc_enabled=False))
        manifest_f = _write_json(self.root / "t7_manifest.json", {"items": []})
        out_p = self.root / "t7_out.json"
        rec_p = self.root / "T7.json"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = wrapper.main(
                [
                    "--mode",
                    "t7-preflight",
                    "--dry-run",
                    "--room-preflight-json",
                    str(room_ok),
                    "--output",
                    str(out_p),
                    "--stage-record-out",
                    str(rec_p),
                    "--t7-manifest-file",
                    str(manifest_f),
                    "--prereg-spec-sha256",
                    _HEX_C,
                    "--start-ts-utc",
                    "2026-12-31T08:00:00Z",
                    "--end-ts-utc",
                    "2026-12-31T09:00:00Z",
                ],
                clock_fn=lambda: _FIXED_DT,
            )
        self.assertEqual(code, dag_eval.EXIT_GATE_FAIL)
        self.assertEqual(json.loads(out_p.read_text(encoding="utf-8"))["status"], "FAIL")
        self.assertEqual(json.loads(rec_p.read_text(encoding="utf-8"))["status"], "FAIL")

    def test_asymmetric_and_inverted_timestamps_rejected(self) -> None:
        ok_in = _write_json(self.root / "t5_ok.json", _make_t5_payload(target_success=True))
        out_p = self.root / "t5_out.json"
        rec_p = self.root / "T5.json"
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            c1 = wrapper.main(
                [
                    "--mode",
                    "t5",
                    "--dry-run",
                    "--metrics-json",
                    str(ok_in),
                    "--output",
                    str(out_p),
                    "--stage-record-out",
                    str(rec_p),
                    "--start-ts-utc",
                    "2026-12-31T08:00:00Z",
                ],
                clock_fn=lambda: _FIXED_DT,
            )
        self.assertEqual(c1, dag_eval.EXIT_USAGE_ERROR)

        with contextlib.redirect_stderr(err_buf):
            c2 = wrapper.main(
                [
                    "--mode",
                    "t5",
                    "--dry-run",
                    "--metrics-json",
                    str(ok_in),
                    "--output",
                    str(out_p),
                    "--stage-record-out",
                    str(rec_p),
                    "--start-ts-utc",
                    "2026-12-31T09:00:00Z",
                    "--end-ts-utc",
                    "2026-12-31T08:00:00Z",
                ],
                clock_fn=lambda: _FIXED_DT,
            )
        self.assertEqual(c2, dag_eval.EXIT_USAGE_ERROR)

    def test_review_fix1_prereg_timestamps_t7_unconditional_and_t8_guards(self) -> None:
        ok_in = _write_json(self.root / "t5_fix1.json", _make_t5_payload(target_success=True))
        out_p = self.root / "t5_fix1_out.json"
        rec_p = self.root / "T5_fix1.json"

        # Missing prereg_spec must fail closed (never self-substitute metrics_json).
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            rc_no_prereg = wrapper.main(
                [
                    "--mode", "t5", "--dry-run", "--metrics-json", str(ok_in),
                    "--output", str(out_p), "--stage-record-out", str(rec_p),
                    "--start-ts-utc", "2026-12-31T07:00:00Z",
                    "--end-ts-utc", "2026-12-31T07:10:00Z",
                ],
                clock_fn=lambda: _FIXED_DT,
            )
        self.assertEqual(rc_no_prereg, dag_eval.EXIT_USAGE_ERROR)
        self.assertFalse(rec_p.exists())

        # Missing --cmd and missing explicit timestamps must fail closed (no fabricated now+1s).
        err_buf2 = io.StringIO()
        with contextlib.redirect_stderr(err_buf2):
            rc_no_ts = wrapper.main(
                [
                    "--mode", "t5", "--dry-run", "--metrics-json", str(ok_in),
                    "--output", str(out_p), "--stage-record-out", str(rec_p),
                    "--prereg-spec-sha256", _HEX_C,
                ],
                clock_fn=lambda: _FIXED_DT,
            )
        self.assertEqual(rc_no_ts, dag_eval.EXIT_USAGE_ERROR)
        self.assertFalse(rec_p.exists())

        # T7 without --stage-record-out must still enforce t7_checks unconditionally.
        room_ok = _write_json(self.root / "room_fix1.json", _make_room_preflight_payload(agc_enabled=False))
        out_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf):
            rc_t7 = wrapper.main(
                ["--mode", "t7-preflight", "--dry-run", "--room-preflight-json", str(room_ok)],
                clock_fn=lambda: _FIXED_DT,
            )
        self.assertEqual(rc_t7, dag_eval.EXIT_GATE_FAIL)

        # T8 active_guard_* subcriteria must reflect FAIL when overall_pass is False.
        guarded_in = _write_json(self.root / "lrr_fix1.json", _make_lrr_payload(thermal_ok=False))
        t8_out = self.root / "t8_fix1_out.json"
        t8_rec = self.root / "T8_fix1.json"
        out_buf2 = io.StringIO()
        with contextlib.redirect_stdout(out_buf2):
            rc_t8 = wrapper.main(
                [
                    "--mode", "t8-lrr", "--dry-run", "--lrr-input-json", str(guarded_in),
                    "--require-launch-full", "--output", str(t8_out),
                    "--stage-record-out", str(t8_rec), "--prereg-spec-sha256", _HEX_C,
                    "--start-ts-utc", "2026-12-31T09:00:00Z",
                    "--end-ts-utc", "2026-12-31T09:05:00Z",
                ],
                clock_fn=lambda: _FIXED_DT,
            )
        self.assertEqual(rc_t8, dag_eval.EXIT_GATE_FAIL)
        rec_t8 = json.loads(t8_rec.read_text(encoding="utf-8"))
        guard_subs = [s for s in rec_t8["subcriteria"] if s["name"].startswith("active_guard_")]
        self.assertTrue(guard_subs)
        self.assertTrue(all(s["status"] == "FAIL" for s in guard_subs))

        # Non-finite timeout_s and traversal emmc_dev must raise ValueError.
        with self.assertRaises(ValueError):
            wrapper.run_command_guarded([sys.executable, "-c", "pass"], timeout_s=float("nan"))
        with self.assertRaises(ValueError):
            wrapper.run_command_guarded([sys.executable, "-c", "pass"], timeout_s=float("inf"))
        with self.assertRaises(ValueError):
            wrapper.read_emmc_major("..")

    def test_review_fix2_worker_thread_and_disallowed_mode_flags(self) -> None:
        # run_command_guarded must work cleanly on a non-main thread without ValueError.
        result_box: list[object] = []

        def _worker() -> None:
            try:
                result_box.append(
                    wrapper.run_command_guarded(
                        [sys.executable, "-c", "print('thread_ok')"],
                        timeout_s=5.0,
                        clock_fn=lambda: _FIXED_DT,
                    )
                )
            except BaseException as exc:  # pragma: no cover
                result_box.append(exc)

        th = threading.Thread(target=_worker)
        th.start()
        th.join(timeout=10.0)
        self.assertEqual(len(result_box), 1)
        self.assertIsInstance(result_box[0], dict)
        self.assertEqual(result_box[0]["returncode"], 0)

        # --cmd in t8-lrr and --verdict-output outside assemble-dag must fail closed (EXIT_USAGE_ERROR).
        lrr_in = _write_json(self.root / "lrr_fix2.json", _make_lrr_payload())
        err1 = io.StringIO()
        with contextlib.redirect_stderr(err1):
            rc_cmd = wrapper.main(
                ["--mode", "t8-lrr", "--dry-run", "--lrr-input-json", str(lrr_in), "--cmd", "true"],
                clock_fn=lambda: _FIXED_DT,
            )
        self.assertEqual(rc_cmd, dag_eval.EXIT_USAGE_ERROR)

        err2 = io.StringIO()
        with contextlib.redirect_stderr(err2):
            rc_vo = wrapper.main(
                [
                    "--mode", "t8-lrr", "--dry-run", "--lrr-input-json", str(lrr_in),
                    "--verdict-output", str(self.root / "v.json"),
                ],
                clock_fn=lambda: _FIXED_DT,
            )
        self.assertEqual(rc_vo, dag_eval.EXIT_USAGE_ERROR)

if __name__ == "__main__":
    unittest.main()
