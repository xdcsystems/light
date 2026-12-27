#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for PR-SIGHT-00d (sight_00d_vision_bench.py)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import sight_00d_vision_bench as bench


class TestSight00dVisionBench(unittest.TestCase):
    def test_self_check_real_path_controls(self) -> None:
        res = bench.run_self_check()
        self.assertTrue(res["passed"], f"self-check failed: {res}")
        self.assertEqual(res["positive"]["verdict"], "PASS")
        self.assertEqual(res["negative"]["verdict"], "KILL")
        self.assertEqual(res["invalid_photo"]["verdict"], "INVALID")

    def test_scene_vec_v0_collides_and_v1_separates_coco80(self) -> None:
        # person (0) vs mouse (64) collide in v0 (cls % 64) and separate in v1.
        v0_person = bench.build_scene_feature_vector([{"cls": 0, "conf": 1.0, "cx": 0.5, "cy": 0.5}], [], True)
        v0_mouse = bench.build_scene_feature_vector([{"cls": 64, "conf": 1.0, "cx": 0.5, "cy": 0.5}], [], True)
        self.assertEqual(v0_person, v0_mouse)

        v1_person = bench.build_scene_feature_vector([{"cls": 0, "conf": 1.0, "cx": 0.5, "cy": 0.5}], [], False)
        v1_mouse = bench.build_scene_feature_vector([{"cls": 64, "conf": 1.0, "cx": 0.5, "cy": 0.5}], [], False)
        self.assertNotEqual(v1_person, v1_mouse)
        self.assertGreater(v1_person[0], 0.0)
        self.assertEqual(v1_person[64], 0.0)
        self.assertGreater(v1_mouse[64], 0.0)
        self.assertEqual(v1_mouse[0], 0.0)

    def test_vision_foa_loop_requires_video_and_tracks_motion(self) -> None:
        single = [[[0.5] * 8 for _ in range(8)]]
        with self.assertRaises(ValueError):
            bench.run_vision_foa_loop_on_frames(single)

        # Static video triggers full-frame fallback.
        static = [[[0.5] * 16 for _ in range(16)] for _ in range(4)]
        res_static = bench.run_vision_foa_loop_on_frames(static)
        self.assertTrue(res_static.fallback_full)

        # Moving object triggers saccade and tight FOA bbox near upper-left corner.
        vid = bench._make_synthetic_video(24, 24, 6, start_rc=(4, 4), vel_rc=(1, 1), patch_r=2)
        res_move = bench.run_vision_foa_loop_on_frames(vid)
        self.assertFalse(res_move.fallback_full)
        self.assertGreaterEqual(res_move.saccade_count, 1)
        self.assertLess(res_move.bbox.cx, 0.55)
        self.assertLess(res_move.bbox.cy, 0.55)

    def test_wilson_ci_never_inflated_by_seeds(self) -> None:
        samples, meta = bench.build_synthetic_self_check_dataset("positive")
        rep = bench.run_benchmark(samples, meta, seeds=bench.DEFAULT_SEEDS)
        row = next(r for r in rep["rows"] if r["row_id"] == "ventral_roi_p4_foa_72x16")
        # 12 COCO * 4 + 8 intra * 20 + 4 non-COCO * 4 = 224 independent eval probes (NOT 3*224=672).
        self.assertEqual(row["n_eval_independent"], 224)
        self.assertEqual(row["intra_class_n_independent"], 160)
        for pair_id, stats in row["per_pair_ci"].items():
            self.assertEqual(stats["n_eval"], 40, f"pair {pair_id} must report N=40, not 3*40")
            self.assertGreater(stats["wilson_95_low"], 0.50)

    def test_reference_rows_are_not_decisive(self) -> None:
        samples, meta = bench.build_synthetic_self_check_dataset("positive")
        rep = bench.run_benchmark(samples, meta, seeds=bench.DEFAULT_SEEDS)
        ref_256 = next(r for r in rep["rows"] if r["row_id"] == "ventral_roi_p4_foa_256x24")
        ref_man = next(r for r in rep["rows"] if r["row_id"] == "ventral_roi_p4_manual_72x16")
        self.assertFalse(ref_256["decisive_row"])
        self.assertTrue(ref_256["reference_only"])
        self.assertEqual(ref_256["verdict"], "REFERENCE_PASS")
        self.assertFalse(ref_man["decisive_row"])
        self.assertTrue(ref_man["reference_only"])

    def test_clip_leakage_forces_invalid(self) -> None:
        samples, meta = bench.build_synthetic_self_check_dataset("positive")
        # Leak a train clip_id into an eval sample.
        train_clip = next(s.clip_id for s in samples if s.split == "train")
        eval_sample = next(s for s in samples if s.split == "eval")
        eval_sample.clip_id = train_clip
        rep = bench.run_benchmark(samples, meta, seeds=bench.DEFAULT_SEEDS)
        row = next(r for r in rep["rows"] if r["row_id"] == "ventral_roi_p4_foa_72x16")
        self.assertEqual(row["verdict"], "INVALID")
        self.assertTrue(any("leakage" in r for r in row["invalid_reasons"]))

    def test_missing_p4_provenance_forces_incomplete(self) -> None:
        samples, meta = bench.build_synthetic_self_check_dataset("positive")
        meta.weights_sha256 = ""
        rep = bench.run_benchmark(samples, meta, seeds=bench.DEFAULT_SEEDS)
        row = next(r for r in rep["rows"] if r["row_id"] == "ventral_roi_p4_foa_72x16")
        self.assertEqual(row["verdict"], "INCOMPLETE")
        self.assertTrue(any("weights_sha256" in r for r in row["incomplete_reasons"]))

    def test_fp32_quantization_adds_coolpi_int8_note(self) -> None:
        samples, meta = bench.build_synthetic_self_check_dataset("positive")
        meta.quantization = "fp32"
        rep = bench.run_benchmark(samples, meta, seeds=bench.DEFAULT_SEEDS)
        row = next(r for r in rep["rows"] if r["row_id"] == "ventral_roi_p4_foa_72x16")
        self.assertEqual(row["quantization"], "fp32")
        self.assertIn("INT8", row["quantization_note"])

    def test_recalculated_72_16_thresholds_enforced(self) -> None:
        self.assertEqual(bench.PASS_JACCARD_DIFF_MAX, 0.22)
        self.assertEqual(bench.PASS_JACCARD_SAME_MIN, 0.54)
        self.assertEqual(bench.PASS_SDR_GAP_MIN, 0.34)
        self.assertEqual(bench.DECISIVE_SDR_DIM, 72)
        self.assertEqual(bench.DECISIVE_SDR_K, 16)

    def test_manifest_roundtrip_cli(self) -> None:
        samples, meta = bench.build_synthetic_self_check_dataset("positive")
        payload = {
            "_meta": {
                "weights_path": meta.weights_path,
                "weights_sha256": meta.weights_sha256,
                "quantization": meta.quantization,
                "feature_layer": meta.feature_layer,
                "foa_source": meta.foa_source,
            },
            "samples": [
                {
                    "sample_id": s.sample_id,
                    "object_id": s.object_id,
                    "group": s.group,
                    "split": s.split,
                    "clip_id": s.clip_id,
                    "session_id": s.session_id,
                    "num_frames": s.num_frames,
                    "fps": s.fps,
                    "pair_id": s.pair_id,
                    "view_tag": s.view_tag,
                    "coco_cls": s.coco_cls,
                    "detections": s.detections,
                    "tracks": s.tracks,
                    "foa_bbox": [s.foa_bbox.x, s.foa_bbox.y, s.foa_bbox.w, s.foa_bbox.h] if s.foa_bbox else None,
                    "p4_vec_foa": s.p4_vec_foa,
                    "p4_vec_bg": s.p4_vec_bg,
                }
                for s in samples
            ],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            mpath = Path(tmpdir) / "manifest.json"
            opath = Path(tmpdir) / "report.json"
            mpath.write_text(json.dumps(payload), encoding="utf-8")
            rc = bench.main(["--manifest", str(mpath), "--out-json", str(opath)])
            self.assertEqual(rc, 0)
            rep = json.loads(opath.read_text(encoding="utf-8"))
            row = next(r for r in rep["rows"] if r["row_id"] == "ventral_roi_p4_foa_72x16")
            self.assertEqual(row["verdict"], "PASS")
            self.assertEqual(len(rep["provenance"]["manifest_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
