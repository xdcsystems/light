#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for bio_hil_and_curriculum_gate.py (K-54 Task 2)."""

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

_MOD_PATH = Path(__file__).resolve().parent / "bio_hil_and_curriculum_gate.py"
_SPEC = importlib.util.spec_from_file_location("bio_hil_and_curriculum_gate", _MOD_PATH)
assert _SPEC is not None and _SPEC.loader is not None
gate = importlib.util.module_from_spec(_SPEC)
sys.modules["bio_hil_and_curriculum_gate"] = gate
_SPEC.loader.exec_module(gate)


class TestHilAndCurriculumGate(unittest.TestCase):
    def test_hil_audio_pass_and_dry_run_0644(self) -> None:
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp) / "hil_report.json"
            rc = gate.main(["--mode", "hil-audio", "--dry-run", "--output", str(out_p)], stdout=buf)
            self.assertEqual(rc, gate.EXIT_OK)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["verdict"], "GO")
            self.assertFalse(data["learning_blocked"])
            self.assertEqual(stat.S_IMODE(out_p.stat().st_mode), 0o644)

    def test_hil_audio_no_go_each_trigger(self) -> None:
        cases = [
            ("utterance_count", 99, "utterance_count"),
            ("volume_levels", ["low", "high"], "volume_levels"),
            ("room_configs", 1, "room_configs"),
            ("blanking_window_ms", 113.9, "blanking_precalib"),
            ("self_voice_stdp_leak_frames", 1, "self_voice_stdp_leak_frames"),
            ("barge_in_p95_ms", 200.1, "barge_in_p95_ms"),
            ("false_mute_rate", 0.0101, "false_mute_rate"),
            ("stale_queued_playback_count", 1, "stale_queued_playback_count"),
            ("larsen_kill_switch_ms", 100.1, "larsen_kill_switch_ms"),
            ("larsen_manual_recovery_required", False, "larsen_manual_recovery_required"),
            ("larsen_pre_saturation_cut", False, "larsen_pre_saturation_cut"),
        ]
        for key, bad_val, expect_id in cases:
            with self.subTest(key=key):
                fx = gate.make_dry_run_fixture("hil-audio")
                fx[key] = bad_val
                res = gate.evaluate_hil_audio(fx)
                self.assertEqual(res["verdict"], "NO_GO")
                self.assertIn(expect_id, res["failed_checks"])
                if key == "self_voice_stdp_leak_frames":
                    self.assertTrue(res["learning_blocked"])

    def test_curriculum_gate_pass_and_bio_time(self) -> None:
        buf = io.StringIO()
        rc = gate.main(["--mode", "curriculum-gate", "--dry-run"], stdout=buf)
        self.assertEqual(rc, gate.EXIT_OK)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["verdict"], "GO")
        self.assertAlmostEqual(data["bio_time"]["bio_minutes"], 3.0, places=6)
        self.assertEqual(data["recommendations"], [])

    def test_curriculum_bio_time_fail_closed(self) -> None:
        for bad_scale in (None, 0.0, -0.025, True):
            with self.subTest(scale=bad_scale):
                fx = gate.make_dry_run_fixture("curriculum-gate")
                if bad_scale is None:
                    del fx["biocore_time_scale"]
                else:
                    fx["biocore_time_scale"] = bad_scale
                res = gate.evaluate_curriculum_gate(fx)
                self.assertEqual(res["verdict"], "NO_GO")
                self.assertIn("biocore_time_scale", res["failed_checks"])
                self.assertIsNone(res["bio_time"]["bio_minutes"])

    def test_curriculum_no_go_transitions_and_recalibrate_rec(self) -> None:
        muts = [
            (("transitions", "3a->4", "forced_choice_top1"), 0.79, "t3a4_forced_choice_top1"),
            (("transitions", "3a->4", "shuffled_label_top1"), 0.31, "t3a4_shuffled_control"),
            (("transitions", "3a->4", "novelty_surprise_ratio"), 1.15, "t3a4_anti_parroting"),
            (("transitions", "4->5", "daily_episodes"), 129, "t45_daily_episodes"),
            (("transitions", "4->5", "morning_retention"), 0.69, "t45_morning_retention"),
            (("transitions", "4->5", "retention_drift"), -0.021, "t45_retention_drift"),
            (("transitions", "5->6", "pos_rpe_share"), 0.29, "t56_pos_rpe_share"),
            (("transitions", "5->6", "pos_rpe_share"), 0.61, "t56_pos_rpe_share"),
            (("transitions", "5->6", "teacher_feedback_var"), 0.12, "t56_teacher_variance"),
            (("required_optin_ablation_passed",), False, "required_optin_ablation_passed"),
        ]
        for path_keys, bad_val, expect_id in muts:
            with self.subTest(expect_id=expect_id, val=bad_val):
                fx = copy.deepcopy(gate.make_dry_run_fixture("curriculum-gate"))
                cur = fx
                for k in path_keys[:-1]:
                    cur = cur[k]
                cur[path_keys[-1]] = bad_val
                res = gate.evaluate_curriculum_gate(fx)
                self.assertEqual(res["verdict"], "NO_GO")
                self.assertIn(expect_id, res["failed_checks"])
                if expect_id == "t56_teacher_variance":
                    self.assertIn("RECALIBRATE_TASK_DIFFICULTY", res["recommendations"])

    def test_symlink_refusal_and_di_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            real = base / "real.json"
            real.write_text(json.dumps(gate.make_dry_run_fixture("hil-audio")), encoding="utf-8")
            sym_in = base / "sym_in.json"
            sym_out = base / "sym_out.json"
            os.symlink(real, sym_in)
            os.symlink(real, sym_out)

            buf = io.StringIO()
            self.assertEqual(gate.main(["--mode", "hil-audio", "--input", str(sym_in)], stdout=buf), gate.EXIT_USAGE_ERROR)
            self.assertEqual(
                gate.main(["--mode", "hil-audio", "--dry-run", "--output", str(sym_out)], stdout=buf),
                gate.EXIT_USAGE_ERROR,
            )

        # DI test: gate fail -> EXIT_GATE_FAIL (3); write OSError -> EXIT_INTERNAL_ERROR (1)
        bad_hil = gate.make_dry_run_fixture("hil-audio")
        bad_hil["self_voice_stdp_leak_frames"] = 2
        buf2 = io.StringIO()
        rc3 = gate.main(
            ["--mode", "hil-audio", "--input", "virtual.json"],
            read_json_fn=lambda _p: bad_hil,
            now_fn=lambda: "2026-12-29T00:00:00Z",
            stdout=buf2,
        )
        self.assertEqual(rc3, gate.EXIT_GATE_FAIL)

        def _boom(_p: Path, _c: str) -> None:
            raise OSError("disk full")

        rc1 = gate.main(["--mode", "hil-audio", "--dry-run", "--output", "out.json"], write_text_fn=_boom, stdout=io.StringIO())
        self.assertEqual(rc1, gate.EXIT_INTERNAL_ERROR)


if __name__ == "__main__":
    unittest.main()
