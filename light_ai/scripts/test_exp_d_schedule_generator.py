#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for exp_d_schedule_generator.py (K-55 Task 3)."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest

_MOD_PATH = Path(__file__).resolve().parent / "exp_d_schedule_generator.py"
_SPEC = importlib.util.spec_from_file_location("exp_d_schedule_generator", _MOD_PATH)
assert _SPEC is not None and _SPEC.loader is not None
mod = importlib.util.module_from_spec(_SPEC)
sys.modules["exp_d_schedule_generator"] = mod
_SPEC.loader.exec_module(mod)


class TestExpDScheduleGenerator(unittest.TestCase):
    def test_determinism_by_seed(self) -> None:
        cfg1 = mod.ScheduleConfig(objects=20, clips_per_object=8, similar_pairs=2, sessions_per_similar=15, seed=42)
        s1 = mod.generate_schedule(cfg1)
        s2 = mod.generate_schedule(cfg1)
        self.assertEqual(s1["schedule_sha256"], s2["schedule_sha256"])
        self.assertEqual(json.dumps(s1, sort_keys=True), json.dumps(s2, sort_keys=True))

        cfg_other = mod.ScheduleConfig(objects=20, clips_per_object=8, similar_pairs=2, sessions_per_similar=15, seed=99)
        s3 = mod.generate_schedule(cfg_other)
        self.assertNotEqual(s1["schedule_sha256"], s3["schedule_sha256"])

    def test_default_odd_pairs_and_all_similar_boundary(self) -> None:
        for cfg in (
            mod.ScheduleConfig(objects=20, clips_per_object=8, similar_pairs=2, sessions_per_similar=15, seed=7),
            mod.ScheduleConfig(objects=24, clips_per_object=10, similar_pairs=3, sessions_per_similar=15, seed=11),
            mod.ScheduleConfig(objects=20, clips_per_object=8, similar_pairs=10, sessions_per_similar=15, seed=13),
        ):
            sched = mod.generate_schedule(cfg)
            summary = mod.verify_schedule(sched)
            self.assertEqual(summary["sha256"], sched["schedule_sha256"])
            self.assertTrue(sched["neon_signoff_required"])

    def test_fail_closed_invalid_cli_limits(self) -> None:
        bad_cfgs = (
            mod.ScheduleConfig(objects=19, clips_per_object=8, similar_pairs=2, sessions_per_similar=15),
            mod.ScheduleConfig(objects=20, clips_per_object=7, similar_pairs=2, sessions_per_similar=15),
            mod.ScheduleConfig(objects=20, clips_per_object=8, similar_pairs=1, sessions_per_similar=15),
            mod.ScheduleConfig(objects=20, clips_per_object=8, similar_pairs=2, sessions_per_similar=14),
            mod.ScheduleConfig(objects=20, clips_per_object=8, similar_pairs=11, sessions_per_similar=15),
        )
        for cfg in bad_cfgs:
            with self.assertRaises(mod.ScheduleError):
                mod.generate_schedule(cfg)

    def test_self_verifier_rejects_mutated_invariants(self) -> None:
        base = mod.generate_schedule(mod.ScheduleConfig(seed=5))

        # Exposure > 30 ms must fail.
        bad_exp = copy.deepcopy(base)
        bad_exp["sessions"][0]["manual_exposure_ms"] = 35.0
        bad_exp["schedule_sha256"] = mod.compute_canonical_sha256(bad_exp)
        with self.assertRaises(mod.ScheduleError):
            mod.verify_schedule(bad_exp)

        # Unlocked AWB must fail.
        bad_awb = copy.deepcopy(base)
        bad_awb["sessions"][0]["awb_locked"] = False
        bad_awb["schedule_sha256"] = mod.compute_canonical_sha256(bad_awb)
        with self.assertRaises(mod.ScheduleError):
            mod.verify_schedule(bad_awb)

        # Unbalanced similar pair axes must fail.
        bad_axis = copy.deepcopy(base)
        bad_axis["similar_pairs"][1]["axis"] = bad_axis["similar_pairs"][0]["axis"]
        bad_axis["schedule_sha256"] = mod.compute_canonical_sha256(bad_axis)
        with self.assertRaises(mod.ScheduleError):
            mod.verify_schedule(bad_axis)

    def test_dry_run_atomic_0644_and_symlink_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_path = root / "schedule.json"
            cfg = mod.ScheduleConfig(seed=1)

            # Dry run writes nothing.
            buf = io.StringIO()
            rc_dry, _ = mod.run_generator(cfg, root / "no_write.json", dry_run=True, stdout=buf)
            self.assertEqual(rc_dry, mod.EXIT_OK)
            self.assertIn("EXP_D_SCHEDULE verdict=PASS", buf.getvalue())
            self.assertFalse((root / "no_write.json").exists())

            # Real write produces 0644 regular file.
            rc, sched = mod.run_generator(cfg, out_path, dry_run=False, stdout=io.StringIO())
            self.assertEqual(rc, mod.EXIT_OK)
            self.assertEqual(stat.S_IMODE(os.lstat(out_path).st_mode), 0o644)
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["schedule_sha256"], sched["schedule_sha256"])

            # Symlink target and ancestor symlink dir refused.
            sym_target = root / "sym_sched.json"
            sym_target.symlink_to(out_path)
            with self.assertRaises(mod.ScheduleError):
                mod.write_text_atomic_0644(sym_target, "{}\n")

            sym_dir = root / "sym_dir"
            sym_dir.symlink_to(root)
            with self.assertRaises(mod.ScheduleError):
                mod.write_text_atomic_0644(sym_dir / "x.json", "{}\n")


    def test_latin_square_orthogonality_and_full_8cell_coverage(self) -> None:
        sched = mod.generate_schedule(mod.ScheduleConfig(objects=20, clips_per_object=8, similar_pairs=2, sessions_per_similar=15, seed=17))
        cell_rots = {}
        obj_cells = {}
        for sess in sched["sessions"]:
            self.assertTrue(sess["auto_exposure_disabled"])
            for clip in sess["clips"]:
                self.assertTrue(clip["auto_exposure_disabled"])
                cell = (clip["background"], clip["lighting"])
                cell_rots.setdefault(cell, set()).add(clip["rotation"])
                obj_cells.setdefault(clip["object_id"], set()).add((clip["background"], clip["lighting"], clip["distance"]))
        self.assertEqual(len(cell_rots), 4)
        for cell, rots in cell_rots.items():
            self.assertEqual(len(rots), 4, f"Confounded cell {cell}: {rots}")
        for oid, cells8 in obj_cells.items():
            self.assertEqual(len(cells8), 8, f"{oid} did not cover all 8 (bg, light, distance) cells")

    def test_verifier_rejects_clip_tampering_cooldown_adjacency_and_cli_usage(self) -> None:
        base = mod.generate_schedule(mod.ScheduleConfig(seed=9))

        def resign(s):
            s["schedule_sha256"] = mod.compute_canonical_sha256(s)
            return s

        t1 = copy.deepcopy(base)
        t1["sessions"][0]["clips"][0]["manual_exposure_ms"] = 31.0
        with self.assertRaises(mod.ScheduleError):
            mod.verify_schedule(resign(t1))

        t2 = copy.deepcopy(base)
        t2["sessions"][0]["clips"][0]["awb_locked"] = False
        with self.assertRaises(mod.ScheduleError):
            mod.verify_schedule(resign(t2))

        t3 = copy.deepcopy(base)
        t3["sessions"][0]["clips"][0]["session_idx"] = 99
        with self.assertRaises(mod.ScheduleError):
            mod.verify_schedule(resign(t3))

        t4 = copy.deepcopy(base)
        t4["sessions"][0]["cooldown_after_sec"] = True
        with self.assertRaises(mod.ScheduleError):
            mod.verify_schedule(resign(t4))

        t5 = copy.deepcopy(base)
        t5["sessions"][1]["cooldown_before_sec"] = 0
        with self.assertRaises(mod.ScheduleError):
            mod.verify_schedule(resign(t5))

        t6 = copy.deepcopy(base)
        t6["neon_signoff_required"] = False
        with self.assertRaises(mod.ScheduleError):
            mod.verify_schedule(resign(t6))

        t7 = copy.deepcopy(base)
        t7["schedule_sha256"] = "0" * 64
        with self.assertRaises(mod.ScheduleError):
            mod.verify_schedule(t7)

        t8 = copy.deepcopy(base)
        a_id, b_id = t8["similar_pairs"][0]["members"]
        moved = False
        for sess in t8["sessions"]:
            for c in sess["clips"]:
                if c["object_id"] == b_id:
                    c["object_id"] = a_id
                    moved = True
                    break
            if moved:
                break
        with self.assertRaises(mod.ScheduleError):
            mod.verify_schedule(resign(t8))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sym = root / "sym_out.json"
            sym.symlink_to(root / "real.json")
            with self.assertRaises(mod.ScheduleError):
                mod.run_generator(mod.ScheduleConfig(seed=1), sym, dry_run=True, stdout=io.StringIO())

        self.assertEqual(mod.main(["--seed", "1"]), mod.EXIT_ERROR)


if __name__ == "__main__":
    unittest.main()
