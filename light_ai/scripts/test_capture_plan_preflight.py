#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for capture_plan_preflight.py (K-54 Task 3)."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

_MOD_PATH = Path(__file__).resolve().parent / "capture_plan_preflight.py"
_SPEC = importlib.util.spec_from_file_location("capture_plan_preflight", _MOD_PATH)
assert _SPEC is not None and _SPEC.loader is not None
preflight = importlib.util.module_from_spec(_SPEC)
sys.modules["capture_plan_preflight"] = preflight
_SPEC.loader.exec_module(preflight)


class TestCapturePlanPreflight(unittest.TestCase):
    def test_dry_run_all_three_experiments(self) -> None:
        for exp in ("exp_b", "exp_c2", "exp_d"):
            with self.subTest(exp=exp):
                buf = io.StringIO()
                rc = preflight.main(["--experiment", exp, "--dry-run", "--check-final-accept"], stdout=buf)
                self.assertEqual(rc, preflight.EXIT_OK)
                data = json.loads(buf.getvalue())
                self.assertEqual(data["status"], "PASS")
                self.assertTrue(data["dry_run"])

    def test_exp_b_pass_48k_and_rejects(self) -> None:
        ok48 = preflight.make_dry_run_fixture("exp_b")
        ok48["sample_rate_hz"] = 48000
        ok48["resampler_id"] = "soxr_vhq"
        errs, _ = preflight.validate_exp_b(ok48)
        self.assertEqual(errs, [])

        rejects = [
            ({"speaker_count": 2}, "exp_b_speaker_count"),
            ({"word_count": 59}, "exp_b_word_count"),
            ({"minimal_pair_count": 9}, "exp_b_minimal_pair_count"),
            ({"sample_rate_hz": 16000}, "exp_b_sample_rate"),
            ({"sample_rate_hz": 48000, "resampler_id": "boxcar_2x"}, "exp_b_resampler_id"),
            ({"agc_enabled": True}, "exp_b_agc_enabled"),
            ({"lossy_codec": True}, "exp_b_lossy_codec"),
            ({"max_peak_abs": 0.99}, "exp_b_max_peak_abs"),
            ({"active_mask_policy": ""}, "exp_b_active_mask_policy"),
            ({"phase_align_enabled": False}, "exp_b_phase_align"),
            ({"xfade_frames": [0, 1, 4]}, "exp_b_xfade_frames"),
            ({"xfade_profile": "xfade_4"}, "exp_b_xfade4_forbidden"),
        ]
        for patch, code in rejects:
            with self.subTest(code=code):
                m = preflight.make_dry_run_fixture("exp_b")
                m.update(patch)
                e, _ = preflight.validate_exp_b(m)
                self.assertIn(code, [x["code"] for x in e])

    def test_exp_c2_rejects_forbidden_models_and_strata(self) -> None:
        rejects = [
            ({"new_speaker_count": 23}, "exp_c2_new_speaker_count"),
            ({"duration_strata_quotas": {"<0.35s": 10, "0.35..0.55s": 0, ">0.55s": 10}}, "exp_c2_stratum_0.35..0.55s"),
            ({"controls": ["silence", "white_noise"]}, "exp_c2_control_pure_tone"),
            ({"encoders": [{"name": "whisper-small", "license": "MIT"}]}, "exp_c2_forbidden_encoder"),
            ({"encoders": [{"name": "WavLM-base", "license": "Apache-2.0"}]}, "exp_c2_forbidden_encoder"),
            # mHuBERT-147 (CC-BY-NC-SA 4.0) requires explicit reference_only=True for R&D.
            ({"encoders": [{"name": "mHuBERT-147", "license": "CC-BY-NC-SA-4.0"}]}, "exp_c2_forbidden_license"),
            ({"encoders": [{"name": "custom-enc", "license": "CC-BY-SA-3.0"}]}, "exp_c2_forbidden_license"),
        ]
        for patch, code in rejects:
            with self.subTest(code=code):
                m = preflight.make_dry_run_fixture("exp_c2")
                m.update(patch)
                e, _ = preflight.validate_exp_c2(m)
                self.assertIn(code, [x["code"] for x in e])
        m_ok = preflight.make_dry_run_fixture("exp_c2")
        m_ok["encoders"] = [{"name": "mHuBERT-147", "license": "CC-BY-NC-SA-4.0", "reference_only": True}]
        e_ok, _ = preflight.validate_exp_c2(m_ok)
        self.assertEqual(e_ok, [])

    def test_exp_d_rejects_exposure_sha_and_neon_signoff(self) -> None:
        # Pending signoff allowed without --check-final-accept, rejected WITH --check-final-accept
        pend = preflight.make_dry_run_fixture("exp_d")
        pend["neon_signoff_status"] = "PENDING"
        pend["manifest_sha256"] = preflight.compute_canonical_manifest_sha256(pend)
        e_soft, w_soft = preflight.validate_exp_d(pend, check_final_accept=False)
        self.assertEqual(e_soft, [])
        self.assertTrue(len(w_soft) == 1)
        e_hard, _ = preflight.validate_exp_d(pend, check_final_accept=True)
        self.assertIn("exp_d_neon_signoff_status", [x["code"] for x in e_hard])

        rejects = [
            ({"object_count": 19}, "exp_d_object_count"),
            ({"clips_per_object": 7}, "exp_d_clips_per_object"),
            ({"sessions_per_similar_object": 14}, "exp_d_similar_sessions"),
            ({"background_change_count": 1}, "exp_d_background_changes"),
            ({"auto_exposure_disabled": False}, "exp_d_auto_exposure"),
            ({"exposure_ms": 30.1}, "exp_d_exposure_ms"),
            ({"neon_signoff_required": False}, "exp_d_neon_signoff_required"),
        ]
        for patch, code in rejects:
            with self.subTest(code=code):
                m = copy.deepcopy(preflight.make_dry_run_fixture("exp_d"))
                m.update(patch)
                m["manifest_sha256"] = preflight.compute_canonical_manifest_sha256(m)
                e, _ = preflight.validate_exp_d(m, check_final_accept=True)
                self.assertIn(code, [x["code"] for x in e])

        # Corrupted manifest_sha256
        bad_sha = preflight.make_dry_run_fixture("exp_d")
        bad_sha["manifest_sha256"] = "0" * 64
        e_sha, _ = preflight.validate_exp_d(bad_sha, check_final_accept=True)
        self.assertIn("exp_d_manifest_sha256", [x["code"] for x in e_sha])

    def test_atomic_write_0644_symlink_refusal_and_di(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            in_file = base / "exp_b.json"
            out_file = base / "report.json"
            in_file.write_text(json.dumps(preflight.make_dry_run_fixture("exp_b")), encoding="utf-8")

            rc = preflight.main(["--experiment", "exp_b", "--input", str(in_file), "--output", str(out_file)], stdout=io.StringIO())
            self.assertEqual(rc, preflight.EXIT_OK)
            self.assertEqual(stat.S_IMODE(out_file.stat().st_mode), 0o644)

            sym_in = base / "sym_in.json"
            sym_out = base / "sym_out.json"
            os.symlink(in_file, sym_in)
            os.symlink(out_file, sym_out)
            self.assertEqual(
                preflight.main(["--experiment", "exp_b", "--input", str(sym_in)], stdout=io.StringIO()),
                preflight.EXIT_USAGE_ERROR,
            )
            self.assertEqual(
                preflight.main(["--experiment", "exp_b", "--dry-run", "--output", str(sym_out)], stdout=io.StringIO()),
                preflight.EXIT_USAGE_ERROR,
            )

        # DI test with zero disk access
        raw_ok = json.dumps(preflight.make_dry_run_fixture("exp_c2")).encode("utf-8")
        captured: list[str] = []
        rc_di = preflight.main(
            ["--experiment", "exp_c2", "--input", "mem.json", "--output", "mem_out.json"],
            read_bytes_fn=lambda _p: raw_ok,
            write_json_fn=lambda _p, c: captured.append(c),
            now_fn=lambda: "2026-12-29T00:00:00Z",
            stdout=io.StringIO(),
        )
        self.assertEqual(rc_di, preflight.EXIT_OK)
        self.assertEqual(len(captured), 1)
        self.assertEqual(json.loads(captured[0])["timestamp_utc"], "2026-12-29T00:00:00Z")


    def test_exp_d_signoff_fail_closed_without_final_accept(self) -> None:
        for bad_val in (None, "REJECTED", "", 123, "approved"):
            with self.subTest(bad_val=bad_val):
                m = copy.deepcopy(preflight.make_dry_run_fixture("exp_d"))
                if bad_val is None:
                    m.pop("neon_signoff_status", None)
                else:
                    m["neon_signoff_status"] = bad_val
                m["manifest_sha256"] = preflight.compute_canonical_manifest_sha256(m)
                e, w = preflight.validate_exp_d(m, check_final_accept=False)
                self.assertIn("exp_d_neon_signoff_status", [x["code"] for x in e])
                self.assertEqual(w, [])

    def test_hardening_edge_cases_and_cli_exit_codes(self) -> None:
        # Unsupported experiment raises ValueError
        with self.assertRaises(ValueError):
            preflight.make_dry_run_fixture("exp_z")
        with self.assertRaises(ValueError):
            preflight.run_preflight("exp_z", None, None, True, False)

        # Optional manifest_sha256 validated in exp_b and exp_c2 when present
        mb = preflight.make_dry_run_fixture("exp_b")
        mb["manifest_sha256"] = "0" * 64
        eb, _ = preflight.validate_exp_b(mb)
        self.assertIn("exp_b_manifest_sha256", [x["code"] for x in eb])

        mc = preflight.make_dry_run_fixture("exp_c2")
        mc["manifest_sha256"] = "f" * 64
        ec, _ = preflight.validate_exp_c2(mc)
        self.assertIn("exp_c2_manifest_sha256", [x["code"] for x in ec])

        # Auxiliary encoder fields & xfade-4 regex & boxcar at 24kHz & exposure_ms <= 0
        mb2 = preflight.make_dry_run_fixture("exp_b")
        mb2["resampler_id"] = "boxcar_2x"
        mb2["xfade_profile"] = "xfade-4"
        eb2, _ = preflight.validate_exp_b(mb2)
        codes_b2 = [x["code"] for x in eb2]
        self.assertIn("exp_b_boxcar_forbidden", codes_b2)
        self.assertIn("exp_b_xfade4_forbidden", codes_b2)

        mc2 = preflight.make_dry_run_fixture("exp_c2")
        mc2["encoders"] = [{"name": "clean-name", "model_id": "openai/whisper-base", "license": "MIT"}]
        ec2, _ = preflight.validate_exp_c2(mc2)
        self.assertIn("exp_c2_forbidden_encoder", [x["code"] for x in ec2])

        md0 = preflight.make_dry_run_fixture("exp_d")
        md0["exposure_ms"] = 0.0
        md0["manifest_sha256"] = preflight.compute_canonical_manifest_sha256(md0)
        ed0, _ = preflight.validate_exp_d(md0, check_final_accept=True)
        self.assertIn("exp_d_exposure_ms", [x["code"] for x in ed0])

        # CLI EXIT_GATE_FAIL (3), missing --input without --dry-run (2), duplicate keys (2), NaN (2)
        bad_b = preflight.make_dry_run_fixture("exp_b")
        bad_b["speaker_count"] = 2
        rc_fail = preflight.main(
            ["--experiment", "exp_b", "--input", "mem.json"],
            read_bytes_fn=lambda _p: json.dumps(bad_b).encode("utf-8"),
            stdout=io.StringIO(),
        )
        self.assertEqual(rc_fail, preflight.EXIT_GATE_FAIL)

        self.assertEqual(
            preflight.main(["--experiment", "exp_b"], stdout=io.StringIO()),
            preflight.EXIT_USAGE_ERROR,
        )
        self.assertEqual(
            preflight.main(
                ["--experiment", "exp_b", "--input", "dup.json"],
                read_bytes_fn=lambda _p: b'{"speaker_count": 1, "speaker_count": 1}',
                stdout=io.StringIO(),
            ),
            preflight.EXIT_USAGE_ERROR,
        )
        self.assertEqual(
            preflight.main(
                ["--experiment", "exp_b", "--input", "nan.json"],
                read_bytes_fn=lambda _p: b'{"max_peak_abs": NaN}',
                stdout=io.StringIO(),
            ),
            preflight.EXIT_USAGE_ERROR,
        )


    def test_exp_d_internet_clips_mode_and_fail_closed(self) -> None:
        m = preflight.make_dry_run_fixture("exp_d")
        m.pop("auto_exposure_disabled", None)
        m.pop("exposure_ms", None)
        m["capture_source"] = "internet_clips"
        m["camera_preflight_passed"] = True
        m["manifest_sha256"] = preflight.compute_canonical_manifest_sha256(m)
        errs, _ = preflight.validate_exp_d(m, check_final_accept=False)
        self.assertEqual(errs, [], errs)

        m_fail = dict(m, camera_preflight_passed=False)
        errs_fail, _ = preflight.validate_exp_d(m_fail, check_final_accept=False)
        self.assertTrue(any(e["code"] == "exp_d_camera_preflight" for e in errs_fail), errs_fail)

        m_fab = dict(m, exposure_ms=25.0)
        errs_fab, _ = preflight.validate_exp_d(m_fab, check_final_accept=False)
        self.assertTrue(any(e["code"] == "exp_d_fabricated_exposure" for e in errs_fab), errs_fab)

        m_bad_src = dict(m, capture_source="webcam")
        errs_bad, _ = preflight.validate_exp_d(m_bad_src, check_final_accept=False)
        self.assertTrue(any(e["code"] == "exp_d_capture_source" for e in errs_bad), errs_bad)

    def test_exp_c2_rejects_bare_noise_alias(self) -> None:
        m = preflight.make_dry_run_fixture("exp_c2")
        m["controls"] = ["silence", "noise", "pure_tone"]
        errs, _ = preflight.validate_exp_c2(m)
        self.assertTrue(any(e["code"] == "exp_c2_control_white_noise" for e in errs), errs)

if __name__ == "__main__":
    unittest.main()
