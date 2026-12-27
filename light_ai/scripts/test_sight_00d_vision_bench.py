#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for PR-SIGHT-00d (sight_00d_vision_bench.py). Run: python3 -I test_sight_00d_vision_bench.py"""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import random
import sys
import tempfile
from typing import Any, Dict, List
import unittest


def _load_bench() -> Any:
    # python3 -I does not put the script directory on sys.path.
    path = Path(__file__).resolve().parent / "sight_00d_vision_bench.py"
    spec = importlib.util.spec_from_file_location("sight_00d_vision_bench", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = _load_bench()
SAMPLES, META = bench.build_synthetic_self_check_dataset("positive")


def fresh() -> Any:
    return copy.deepcopy(SAMPLES), copy.deepcopy(META)


def p4_row(samples: Any, meta: Any) -> Dict[str, Any]:
    """The decisive row alone: the other rows of run_benchmark() only cost time here."""
    bench.validate_samples(samples)
    return bench.evaluate_encoder_row(samples, meta, "ventral_roi_p4", 72, 16, bench.DEFAULT_SEEDS)


def manifest_dict(samples: Any, meta: Any) -> Dict[str, Any]:
    def box(b: Any) -> Any:
        return [b.x, b.y, b.w, b.h] if b is not None else None

    items: List[Dict[str, Any]] = []
    for s in samples:
        item = dict(vars(s))
        for name in ("foa_bbox", "manual_bbox", "bg_random_bbox"):
            item[name] = box(item[name])
        items.append(item)
    head = {k: v for k, v in vars(meta).items() if k != "manifest_sha256"}
    head["foa_source"] = bench.FOA_SOURCE_CPP
    return {"_meta": head, "samples": items}


class TestSight00dVisionBench(unittest.TestCase):
    def assert_reason(self, row: Dict[str, Any], verdict: str, text: str) -> None:
        self.assertEqual(row["verdict"], verdict, row)
        self.assertTrue(any(text in r for r in row["invalid_reasons"] + row["incomplete_reasons"]), row)

    def test_self_check_real_path_controls(self) -> None:
        res = bench.run_self_check()
        self.assertTrue(res["passed"], f"self-check failed: {res}")
        self.assertEqual(res["positive"]["verdict"], "PASS")
        self.assertEqual(res["negative"]["verdict"], "KILL")
        self.assertEqual(res["invalid_photo"]["verdict"], "INVALID")

    def test_scene_vec_v0_collides_and_v1_separates_coco80(self) -> None:
        # person (0) vs mouse (64) collide in v0 (cls % 64) and separate in v1.
        def vec(cls_id: int, legacy: bool) -> List[float]:
            return bench.build_scene_feature_vector([{"cls": cls_id, "conf": 1.0, "cx": 0.5, "cy": 0.5}], [], legacy)

        self.assertEqual(vec(0, True), vec(64, True))
        self.assertNotEqual(vec(0, False), vec(64, False))
        self.assertGreater(vec(0, False)[0], 0.0)
        self.assertEqual(vec(0, False)[64], 0.0)
        self.assertGreater(vec(64, False)[64], 0.0)

    def test_scene_track_fields_match_the_cpp_header(self) -> None:
        # scene_feature_vector.hpp: speed is limited to +-2, field 6 is always 1, field 7 is n_pts * 0.05.
        track = {"cx": 0.5, "cy": 0.5, "bw": 0.5, "bh": 0.5, "vx": 1.5, "vy": -3.0, "n_pts": 10}
        vec = bench.build_scene_feature_vector([], [track])
        base = bench.SCENE_V1_CLASS_BINS + bench.SCENE_GRID_BINS
        got = [v / vec[base + 6] for v in vec[base:base + 8]]
        for a, b in zip(got, [0.5, 0.5, 0.5, 0.5, 1.5, -2.0, 1.0, 0.5]):
            self.assertAlmostEqual(a, b)

    def test_vision_foa_loop_requires_video_and_tracks_motion(self) -> None:
        with self.assertRaises(ValueError):
            bench.run_vision_foa_loop_on_frames([[[0.5] * 8 for _ in range(8)]])
        static = [[[0.5] * 16 for _ in range(16)] for _ in range(4)]
        self.assertTrue(bench.run_vision_foa_loop_on_frames(static).fallback_full)
        vid = bench._make_synthetic_video(24, 24, 6, start_rc=(4, 4), vel_rc=(1, 1), patch_r=2)
        res = bench.run_vision_foa_loop_on_frames(vid)
        self.assertFalse(res.fallback_full)
        self.assertGreaterEqual(res.saccade_count, 1)
        self.assertLess(res.bbox.cx, 0.55)
        self.assertLess(res.bbox.cy, 0.55)

    def test_n_is_not_inflated_by_seeds(self) -> None:
        row = p4_row(*fresh())
        self.assertEqual(row["verdict"], "PASS", row)
        # 12 COCO * 4 + 8 intra * 20 + 4 non-COCO * 4 = 224 probes, not 3 * 224.
        self.assertEqual(row["n_eval_independent"], 224)
        self.assertEqual(row["intra_class_n_independent"], 160)
        for pair_id, stats in row["per_pair_ci"].items():
            self.assertEqual(stats["n_eval"], 40, pair_id)
            self.assertGreater(stats["wilson_95_low"], 0.50)

    def test_reference_rows_are_not_decisive(self) -> None:
        rows = {r["row_id"]: r for r in bench.run_benchmark(*fresh())["rows"]}
        for row_id in ("ventral_roi_p4_foa_256x24", "ventral_roi_p4_manual_72x16"):
            self.assertFalse(rows[row_id]["decisive_row"])
            self.assertTrue(rows[row_id]["reference_only"])
            self.assertNotEqual(rows[row_id]["verdict"], "PASS")

    def test_leakage_forces_invalid(self) -> None:
        for name in ("clip_id", "session_id"):
            samples, meta = fresh()
            train = next(s for s in samples if s.split == "train")
            other = next(s for s in samples if s.split == "eval" and s.object_id == train.object_id)
            setattr(other, name, getattr(train, name))
            self.assert_reason(p4_row(samples, meta), "INVALID", f"{name} leakage")

    def test_provenance_is_required(self) -> None:
        for name, value in (("weights_sha256", ""), ("weights_sha256", "a" * 40), ("quantization", ""),
                            ("foa_source", ""), ("foa_source", "manual")):
            samples, meta = fresh()
            setattr(meta, name, value)
            self.assert_reason(p4_row(samples, meta), "INCOMPLETE", name)

    def test_fp32_quantization_adds_coolpi_int8_note(self) -> None:
        samples, meta = fresh()
        meta.quantization = "fp32"
        self.assertIn("INT8", p4_row(samples, meta)["quantization_note"])

    def test_thresholds_of_entry_104(self) -> None:
        self.assertEqual((bench.DECISIVE_SDR_DIM, bench.DECISIVE_SDR_K), (72, 16))
        self.assertEqual(
            (bench.PASS_JACCARD_DIFF_MAX, bench.PASS_JACCARD_SAME_MIN, bench.PASS_SDR_GAP_MIN), (0.22, 0.54, 0.34)
        )

    def test_missing_parts_are_incomplete_not_pass(self) -> None:
        def no_non_coco_eval(s: Any) -> bool:
            return not (s.group == "non_coco" and s.split == "eval")

        cases = (
            ("without eval center", no_non_coco_eval),
            ("without eval corner", lambda s: s.view_tag != "corner"),
            ("without train", lambda s: not (s.object_id == "cup_b" and s.split == "train")),
            ("has 1 objects, not 2", lambda s: s.object_id != "cup_b"),
            ("intra-class pairs 0", lambda s: s.group != "intra_pair"),
            ("collide modulo 64", lambda s: s.object_id not in ("coco_mouse", "coco_toothbrush", "coco_keyboard")),
        )
        for text, keep in cases:
            samples, meta = fresh()
            self.assert_reason(p4_row([s for s in samples if keep(s)], meta), "INCOMPLETE", text)

    def test_foa_and_background_are_required(self) -> None:
        for name, text in (("foa_bbox", "foa_bbox"), ("foa_fallback_full", "foa_fallback_full"),
                           ("p4_vec_bg", "p4_vec_bg")):
            samples, meta = fresh()
            setattr(next(s for s in samples if s.group == "non_coco" and s.split == "eval"), name, None)
            self.assert_reason(p4_row(samples, meta), "INCOMPLETE", text)

    def test_foa_fallback_is_a_miss(self) -> None:
        samples, meta = fresh()
        for s in samples:
            if s.group == "non_coco" and s.split == "eval":
                s.foa_fallback_full = True
        row = p4_row(samples, meta)
        self.assertEqual(row["non_coco_foa_acc"], 0.0)
        self.assertEqual(row["non_coco_foa_fallback_eval"], 16)
        self.assertEqual(row["verdict"], "PARTIAL")

    def test_one_weak_pair_blocks_pass(self) -> None:
        # Twins: both cups give the vectors of the first one. The other three pairs keep the pooled mean above 0.70.
        samples, meta = fresh()
        for split in ("train", "eval"):
            first = [s for s in samples if s.object_id == "cup_a" and s.split == split]
            second = [s for s in samples if s.object_id == "cup_b" and s.split == split]
            for a, b in zip(first, second):
                b.p4_vec_foa = list(a.p4_vec_foa)
        row = p4_row(samples, meta)
        self.assertGreaterEqual(row["intra_class_acc"], bench.PASS_INTRA_PAIR_MIN)
        self.assertEqual(row["pairs_below_pass"], ["pair_cup_1"])
        self.assertEqual(row["verdict"], "PARTIAL")

    def test_background_that_gives_the_object_away_blocks_pass(self) -> None:
        samples, meta = fresh()
        for s in samples:
            s.p4_vec_bg = list(s.p4_vec_foa)
        row = p4_row(samples, meta)
        self.assertGreater(row["bg_random_top1_mean"], 0.9)
        self.assertEqual(row["verdict"], "PARTIAL")

    def test_shuffled_labels_stay_near_chance(self) -> None:
        # A renaming of whole objects with a few fixed points used to give a false INVALID.
        for r_seed in range(3):
            row = bench.evaluate_encoder_row(SAMPLES, META, "ventral_roi_p4", 72, 16, (1000 + r_seed,))
            self.assertLess(row["shuffled_top1_mean"], bench.MAX_SHUFFLED_LABEL_TOP1)

    def test_almost_constant_channels_do_not_break_the_code(self) -> None:
        rng = random.Random(7)
        samples, meta = fresh()
        for s in samples:
            spread = 1e-5 if s.split == "train" else 2e-3
            s.p4_vec_foa = list(s.p4_vec_foa) + [rng.gauss(0.0, spread) for _ in range(2)]
            s.p4_vec_manual = None
            s.p4_vec_bg = list(s.p4_vec_bg) + [rng.gauss(0.0, spread) for _ in range(2)]
        self.assertEqual(p4_row(samples, meta)["verdict"], "PASS")
        saved = bench.REL_STD_FLOOR
        try:
            bench.REL_STD_FLOOR = 0.0
            self.assertNotEqual(p4_row(samples, meta)["verdict"], "PASS")  # the floor is what saves it
        finally:
            bench.REL_STD_FLOOR = saved

    def test_bad_manifests_are_rejected(self) -> None:
        cases = (
            ("sample_id", lambda s: setattr(s[1], "sample_id", s[0].sample_id)),
            ("split", lambda s: setattr(s[0], "split", "test")),
            ("group", lambda s: setattr(s[0], "group", "coko")),
            ("view_tag", lambda s: setattr(s[0], "view_tag", "centre")),
            ("not finite", lambda s: s[0].p4_vec_foa.__setitem__(0, float("nan"))),
            ("all zero", lambda s: setattr(s[0], "p4_vec_foa", [0.0] * 64)),
            ("values, others have", lambda s: s[0].p4_vec_foa.append(1.0)),
            ("pair_id", lambda s: setattr(s[0], "pair_id", "p")),
        )
        for text, spoil in cases:
            samples, meta = fresh()
            spoil(samples)
            with self.assertRaisesRegex(bench.ManifestError, text):
                bench.run_benchmark(samples, meta)

    def test_manifest_roundtrip_cli(self) -> None:
        payload = manifest_dict(*fresh())
        with tempfile.TemporaryDirectory() as tmpdir:
            mpath = Path(tmpdir) / "manifest.json"
            opath = Path(tmpdir) / "report.json"
            mpath.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(bench.main(["--manifest", str(mpath), "--out-json", str(opath)]), 0)
            rep = json.loads(opath.read_text(encoding="utf-8"))
            row = next(r for r in rep["rows"] if r["row_id"] == "ventral_roi_p4_foa_72x16")
            self.assertEqual(row["verdict"], "PASS")
            self.assertEqual(len(rep["provenance"]["manifest_sha256"]), 64)

            payload["_meta"]["foa_source"] = bench.FOA_SOURCE_SELF_CHECK
            mpath.write_text(json.dumps(payload), encoding="utf-8")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(bench.main(["--manifest", str(mpath)]), 2)
            self.assertIn("self-check", err.getvalue())


if __name__ == "__main__":
    unittest.main()
