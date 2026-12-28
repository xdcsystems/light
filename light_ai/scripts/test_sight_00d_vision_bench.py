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
        rows = {r["row_id"]: r for r in bench.run_benchmark(*fresh(), allow_self_check_foa=True)["rows"]}
        for row_id in ("ventral_roi_p4_foa_256x24", "ventral_roi_p4_manual_72x16"):
            self.assertFalse(rows[row_id]["decisive_row"])
            self.assertTrue(rows[row_id]["reference_only"])
            self.assertNotEqual(rows[row_id]["verdict"], "PASS")

    def test_run_benchmark_rejects_self_check_foa_by_default(self) -> None:
        samples, meta = fresh()
        with self.assertRaisesRegex(bench.ManifestError, "self-check"):
            bench.run_benchmark(samples, meta)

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

    def test_foa_fields_are_required(self) -> None:
        for name, text in (("foa_bbox", "foa_bbox"), ("foa_fallback_full", "foa_fallback_full")):
            samples, meta = fresh()
            setattr(next(s for s in samples if s.group == "non_coco" and s.split == "eval"), name, None)
            self.assert_reason(p4_row(samples, meta), "INCOMPLETE", text)

    def test_bg_null_threshold_0_10_and_over_10_percent(self) -> None:
        # 0% null -> PASS (not INCOMPLETE)
        samples0, meta0 = fresh()
        row0 = p4_row(samples0, meta0)
        self.assertEqual(row0["verdict"], "PASS")

        # <= 10% of eval samples null (22/224 = 9.82%) -> allowed (not INCOMPLETE)
        samples10, meta10 = fresh()
        eval10 = [s for s in samples10 if s.split == "eval"]
        max_allowed = int(len(eval10) * bench.MAX_BG_NULL_FRACTION)
        for s in eval10[:max_allowed]:
            s.p4_vec_bg = None
        row10 = p4_row(samples10, meta10)
        self.assertNotEqual(row10["verdict"], "INCOMPLETE")
        self.assertEqual(row10["verdict"], "PASS")

        # Exact 10.0% boundary (22/220 = 0.1000) via validate_dataset -> no p4_vec_bg error
        samples_exact, meta_exact = fresh()
        eval_exact = [s for s in samples_exact if s.split == "eval"]
        # Drop 4 eval samples from a non-pair coco object to make total_eval = 220 (exact 10% = 22)
        drop_ids = {s.sample_id for s in eval_exact if s.group == "coco"}
        drop_ids = set(sorted(drop_ids)[:4])
        trimmed = [s for s in samples_exact if s.sample_id not in drop_ids]
        trimmed_eval = [s for s in trimmed if s.split == "eval"]
        self.assertEqual(len(trimmed_eval), 220)
        for s in trimmed_eval[:22]:
            s.p4_vec_bg = None
        _, inc_exact = bench.verify_dataset_and_validity(trimmed, meta_exact, True, True)
        self.assertFalse(any("p4_vec_bg" in msg for msg in inc_exact))
        # 23/220 = 10.45% > 10% -> INCOMPLETE with p4_vec_bg reason
        trimmed_eval[22].p4_vec_bg = None
        _, inc_over = bench.verify_dataset_and_validity(trimmed, meta_exact, True, True)
        self.assertTrue(any("p4_vec_bg" in msg for msg in inc_over))

        # Strictly > 10% of eval samples null (23/224 = 10.27%) -> INCOMPLETE in full row
        samples11, meta11 = fresh()
        eval11 = [s for s in samples11 if s.split == "eval"]
        for s in eval11[:max_allowed + 1]:
            s.p4_vec_bg = None
        self.assert_reason(p4_row(samples11, meta11), "INCOMPLETE", "p4_vec_bg")

    def test_foa_fallback_with_null_bg_within_10pct_does_not_block_verdict(self) -> None:
        # Single non_coco fallback with null bg (1/96 < 10%) counts as miss, not INCOMPLETE/INVALID.
        samples, meta = fresh()
        target = next(s for s in samples if s.group == "non_coco" and s.split == "eval")
        target.foa_fallback_full = True
        target.p4_vec_bg = None
        row = p4_row(samples, meta)
        self.assertNotIn(row["verdict"], ("INCOMPLETE", "INVALID"))
        self.assertEqual(row["verdict"], "PASS")
        self.assertEqual(row["non_coco_foa_fallback_eval"], 1)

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

    def test_p4p5_is_reference_only_not_decisive(self) -> None:
        # ventral_roi_p4p5 lacks a same-network P4+P5 background control, so it stays reference-only
        # and can never emit a decisive PASS (even when p4p5_vec_foa is perfectly separable).
        samples, meta = fresh()
        for s in samples:
            s.p4p5_vec_foa = list(s.p4_vec_foa)
        rep = bench.run_benchmark(samples, meta, allow_self_check_foa=True)
        rows = {r["row_id"]: r for r in rep["rows"]}
        p4p5 = rows["ventral_roi_p4p5_foa_72x16"]
        self.assertFalse(p4p5["decisive_row"])
        self.assertTrue(p4p5["reference_only"])
        self.assertNotEqual(p4p5["verdict"], "PASS")
        self.assertEqual(p4p5["verdict"], "REFERENCE_PASS")
        # ventral_roi_p4 72/16 remains the decisive row.
        self.assertTrue(rows["ventral_roi_p4_foa_72x16"]["decisive_row"])
        self.assertEqual(rows["ventral_roi_p4_foa_72x16"]["verdict"], "PASS")

    def test_shuffled_labels_per_recording_and_invalid_path(self) -> None:
        # 1) On positive dataset, per-recording shuffling stays below MAX_SHUFFLED_LABEL_TOP1.
        for r_seed in range(3):
            row = bench.evaluate_encoder_row(SAMPLES, META, "ventral_roi_p4", 72, 16, (1000 + r_seed,))
            self.assertLess(row["shuffled_top1_mean"], bench.MAX_SHUFFLED_LABEL_TOP1)

        # 2) Deterministically distinguish per-recording shuffling from whole-object renaming:
        #    12 well-separated objects, each with 20 train & 20 eval probes (identical prototype + tiny noise).
        #    Under whole-object renaming with 1 repeat, every object hits either 0/20 or 20/20, so
        #    shuffled_hits is ALWAYS a multiple of 20 across every seed. Under per-recording shuffling,
        #    mixed centroids break object blocks and produce non-multiples of 20.
        rng = random.Random(42)
        n_obj, n_tr, n_ev, dim = 12, 20, 20, 48
        tr_samples: List[Any] = []
        ev_samples: List[Any] = []
        tr_vecs: List[List[float]] = []
        ev_vecs: List[List[float]] = []
        for oid_i in range(n_obj):
            proto = [0.0] * dim
            for k in range(4):
                proto[(oid_i * 4) + k] = 1.0
            oid = f"obj_{oid_i:02d}"
            for j in range(n_tr):
                tr_samples.append(bench.SampleRecord(f"tr_{oid}_{j}", oid, "coco", "train", f"c_tr_{oid}_{j}", f"s_tr_{oid}_{j}", 6, 15.0))
                tr_vecs.append(bench.l2_normalize([v + rng.gauss(0.0, 0.05) for v in proto]))
            for j in range(n_ev):
                ev_samples.append(bench.SampleRecord(f"ev_{oid}_{j}", oid, "coco", "eval", f"c_ev_{oid}_{j}", f"s_ev_{oid}_{j}", 6, 15.0))
                ev_vecs.append(bench.l2_normalize([v + rng.gauss(0.0, 0.05) for v in proto]))
        saved_rep = bench.SHUFFLED_LABEL_REPEATS
        try:
            bench.SHUFFLED_LABEL_REPEATS = 1
            hits_list = [
                bench._score_single_seed(tr_samples, ev_samples, tr_vecs, ev_vecs, [None] * len(ev_samples), 72, 16, 2000 + s, False)["shuffled_hits"]
                for s in range(8)
            ]
        finally:
            bench.SHUFFLED_LABEL_REPEATS = saved_rep
        self.assertTrue(any(h % n_ev != 0 for h in hits_list), f"whole-object renaming pattern detected: {hits_list}")
        self.assertTrue(any(h > 0 for h in hits_list), f"degenerate zero shuffled hits: {hits_list}")

        # 3) Direct test of shuffled_top1 > MAX_SHUFFLED_LABEL_TOP1 -> INVALID verdict path.
        samples, meta = fresh()
        common_vec = [1.0] + [0.1] * 63
        for s in samples:
            s.p4_vec_foa = list(common_vec)
            s.p4_vec_bg = list(common_vec)
        # Concentrate majority of train+eval probes on one object so random shuffling still predicts it > 10%.
        for idx in range(60):
            samples.append(
                bench.SampleRecord(
                    sample_id=f"dom_tr_{idx}", object_id="coco_apple", group="coco", split="train",
                    clip_id=f"dom_c_tr_{idx}", session_id=f"dom_s_tr_{idx}", num_frames=6, fps=15.0,
                    view_tag="center", coco_cls=47, foa_bbox=bench.BBox(0.2, 0.2, 0.3, 0.3),
                    p4_vec_foa=list(common_vec), p4_vec_bg=list(common_vec), foa_fallback_full=False,
                )
            )
            samples.append(
                bench.SampleRecord(
                    sample_id=f"dom_ev_{idx}", object_id="coco_apple", group="coco", split="eval",
                    clip_id=f"dom_c_ev_{idx}", session_id=f"dom_s_ev_{idx}", num_frames=6, fps=15.0,
                    view_tag="center", coco_cls=47, foa_bbox=bench.BBox(0.2, 0.2, 0.3, 0.3),
                    p4_vec_foa=list(common_vec), p4_vec_bg=list(common_vec), foa_fallback_full=False,
                )
            )
        inv_row = p4_row(samples, meta)
        self.assertGreater(inv_row["shuffled_top1_mean"], bench.MAX_SHUFFLED_LABEL_TOP1)
        self.assert_reason(inv_row, "INVALID", "shuffled-label Top-1 exceeded")

    def test_zscore_floor_survives_majority_constant_channels(self) -> None:
        # 80% zero/constant channels must not collapse REL_STD_FLOOR to MIN_STD.
        vecs = [[0.0] * 10 for _ in range(10)]
        for i in range(10):
            vecs[i][0] = float(i)
            vecs[i][1] = float(i) * 2.0
        _, stds = bench.fit_train_zscore(vecs)
        self.assertGreater(stds[2], 0.1)

    def test_intra_pair_eval_requires_distinct_sessions_and_member_balance(self) -> None:
        # Duplicate sessions inside eval cannot inflate a pair to 40 independent probes.
        samples, meta = fresh()
        for s in samples:
            if s.pair_id == "pair_cup_1" and s.split == "eval":
                s.session_id = "shared_eval_sess"
        self.assert_reason(p4_row(samples, meta), "INCOMPLETE", "independent eval probes")

        # Heavily skewed pair (e.g. only 2 eval sessions for cup_b) is INCOMPLETE.
        samples2, meta2 = fresh()
        kept_b = 0
        filtered: List[Any] = []
        for s in samples2:
            if s.object_id == "cup_b" and s.split == "eval":
                if kept_b < 2:
                    filtered.append(s)
                    kept_b += 1
                continue
            filtered.append(s)
        self.assert_reason(p4_row(filtered, meta2), "INCOMPLETE", "eval sessions")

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
            ("not finite", lambda s: s[0].p4_vec_foa.__setitem__(0, True)),
            ("foa_fallback_full", lambda s: setattr(s[0], "foa_fallback_full", 1)),
        )
        for text, spoil in cases:
            samples, meta = fresh()
            spoil(samples)
            with self.assertRaisesRegex(bench.ManifestError, text):
                bench.run_benchmark(samples, meta, allow_self_check_foa=True)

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

            # Non-object top-level JSON and null session_id must exit 2 cleanly (no unhandled AttributeError).
            mpath.write_text("[]", encoding="utf-8")
            err2 = io.StringIO()
            with contextlib.redirect_stderr(err2):
                self.assertEqual(bench.main(["--manifest", str(mpath)]), 2)
            self.assertIn("JSON object", err2.getvalue())

            bad_sess = manifest_dict(*fresh())
            bad_sess["samples"][0]["session_id"] = None
            mpath.write_text(json.dumps(bad_sess), encoding="utf-8")
            err3 = io.StringIO()
            with contextlib.redirect_stderr(err3):
                self.assertEqual(bench.main(["--manifest", str(mpath)]), 2)
            self.assertIn("session_id", err3.getvalue())


if __name__ == "__main__":
    unittest.main()
