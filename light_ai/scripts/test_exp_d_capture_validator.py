#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for exp_d_capture_validator.py (Python 3.9+, stdlib only)."""

from __future__ import annotations

import copy
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import sys
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import exp_d_capture_validator as validator


def _make_valid_manifest() -> Dict[str, Any]:
    """Build a minimal compliant Experiment D manifest (24 objects, 60/40 split)."""
    samples: List[Dict[str, Any]] = []
    sample_idx = 0

    def add_object_samples(
        oid: str,
        group: str,
        coco_cls: Any = None,
        pair_id: Any = None,
        n_train: int = 12,
        n_eval: int = 8,
    ) -> None:
        nonlocal sample_idx
        train_views = ["center", "corner", "scale_05", "scale_15"]
        eval_views = ["center", "corner", "scale_05", "scale_15"]
        for i in range(n_train):
            sample_idx += 1
            rec: Dict[str, Any] = {
                "sample_id": f"s_{sample_idx:05d}",
                "object_id": oid,
                "group": group,
                "split": "train",
                "clip_id": f"{oid}_tr_c{i:02d}",
                "session_id": f"tr_sess_{i:02d}",
                "num_frames": 30,
                "fps": 25.0,
                "view_tag": train_views[i % len(train_views)],
                "manual_bbox": [0.20, 0.20, 0.40, 0.40],
                "foa_bbox": [0.0, 0.0, 1.0, 1.0],
                "foa_fallback_full": False,
            }
            if coco_cls is not None:
                rec["coco_cls"] = coco_cls
            if pair_id is not None:
                rec["pair_id"] = pair_id
            samples.append(rec)

        for i in range(n_eval):
            sample_idx += 1
            rec = {
                "sample_id": f"s_{sample_idx:05d}",
                "object_id": oid,
                "group": group,
                "split": "eval",
                "clip_id": f"{oid}_ev_c{i:02d}",
                "session_id": f"ev_sess_{i:02d}",
                "num_frames": 30,
                "fps": 25.0,
                "view_tag": eval_views[i % len(eval_views)],
                "manual_bbox": [0.25, 0.25, 0.40, 0.40],
                "foa_bbox": [0.0, 0.0, 1.0, 1.0],
                "foa_fallback_full": (group == "non_coco" and i == 0),
            }
            if coco_cls is not None:
                rec["coco_cls"] = coco_cls
            if pair_id is not None:
                rec["pair_id"] = pair_id
            samples.append(rec)

    coco_classes = [
        "person",
        "mouse",
        "cat",
        "toothbrush",
        "car",
        "keyboard",
        "cup",
        "bottle",
        "book",
        "cell phone",
        "scissors",
        "remote",
    ]
    for idx, cls_name in enumerate(coco_classes):
        add_object_samples(f"coco_{idx:02d}", "coco", coco_cls=cls_name, n_train=9, n_eval=6)

    for p_idx in range(4):
        pid = f"pair_{p_idx:02d}"
        cls_name = ["cup", "bottle", "book", "person"][p_idx]
        add_object_samples(
            f"ip_{p_idx}_a", "intra_pair", coco_cls=cls_name, pair_id=pid, n_train=30, n_eval=20
        )
        add_object_samples(
            f"ip_{p_idx}_b", "intra_pair", coco_cls=cls_name, pair_id=pid, n_train=30, n_eval=20
        )

    for idx in range(4):
        add_object_samples(f"non_coco_{idx:02d}", "non_coco", n_train=9, n_eval=6)

    return {"_meta": {"foa_source": "cpp_vision_foa_loop"}, "samples": samples}


class TestExpDCaptureValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.base_dir = Path(tempfile.mkdtemp(prefix="exp_d_val_test_", dir=os.getcwd()))
        self.out_dir = self.base_dir / "build" / "exp_d_out"

    def tearDown(self) -> None:
        shutil.rmtree(self.base_dir, ignore_errors=True)

    def test_valid_manifest_and_cli_emits_report_manifest_and_sha256sums(self) -> None:
        manifest = _make_valid_manifest()
        manifest_path = self.base_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        reject_path = self.base_dir / "corpus_d_reject_log.jsonl"
        reject_line = {
            "clip_id": "rejected_c_001",
            "object_id": "non_coco_00",
            "session_id": "s_rej_01",
            "stage": "pre_extractor",
            "reason": "manual_bbox_margin_lt_015",
            "reshoot_count": 1,
            "ts_utc": "2026-12-29T00:00:00Z",
        }
        reject_path.write_text(json.dumps(reject_line) + "\n", encoding="utf-8")

        rc = validator.main(
            [
                "--manifest",
                str(manifest_path),
                "--reject-log",
                str(reject_path),
                "--out-dir",
                str(self.out_dir),
                "--emit-manifest",
            ]
        )
        self.assertEqual(rc, 0)
        self.assertTrue((self.out_dir / "exp_d_validation_report.json").is_file())
        self.assertTrue((self.out_dir / "exp_d_manifest_checked.json").is_file())
        self.assertTrue((self.out_dir / "SHA256SUMS.txt").is_file())
        report = json.loads((self.out_dir / "exp_d_validation_report.json").read_text("utf-8"))
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["summary"]["foa_fallback_full_eval_non_coco_count"], 4)

    def test_manual_bbox_margin_rule_ignores_foa_bbox(self) -> None:
        manifest = _make_valid_manifest()
        # foa_bbox is [0,0,1,1] on all valid samples and must NOT fail;
        # shrinking manual_bbox free margin below 0.15 MUST fail.
        bad = copy.deepcopy(manifest)
        bad["samples"][0]["manual_bbox"] = [0.05, 0.05, 0.85, 0.85]
        rep = validator.validate_manifest_data(bad)
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertTrue(any("manual_bbox free bg margin" in e for e in rep["errors"]))

    def test_clip_and_session_leakage_fails_closed(self) -> None:
        bad = _make_valid_manifest()
        first_train = next(s for s in bad["samples"] if s["split"] == "train")
        first_eval = next(
            s for s in bad["samples"]
            if s["split"] == "eval" and s["object_id"] == first_train["object_id"]
        )
        first_eval["clip_id"] = first_train["clip_id"]
        first_eval["session_id"] = first_train["session_id"]
        rep = validator.validate_manifest_data(bad)
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertTrue(any("clip_id leakage" in e for e in rep["errors"]))
        self.assertTrue(any("session_id) leakage" in e for e in rep["errors"]))

    def test_missing_legacy_collision_pair_and_short_clip_fail(self) -> None:
        bad = _make_valid_manifest()
        for s in bad["samples"]:
            if s.get("coco_cls") == "toothbrush":
                s["coco_cls"] = "umbrella"
        bad["samples"][0]["num_frames"] = 1
        rep = validator.validate_manifest_data(bad)
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertTrue(any("collision pair (cat, toothbrush)" in e for e in rep["errors"]))
        self.assertTrue(any("num_frames must be integer >= 2" in e for e in rep["errors"]))

    def test_posthoc_foa_fallback_filtering_forbidden(self) -> None:
        bad = _make_valid_manifest()
        nc_eval = next(
            s for s in bad["samples"]
            if s["group"] == "non_coco" and s["foa_fallback_full"]
        )
        nc_eval["excluded"] = True
        rep = validator.validate_manifest_data(bad)
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertEqual(rep["summary"]["posthoc_filter_violations"], 1)

    def test_reject_log_fails_on_reshoot_gt_1_or_bad_stage(self) -> None:
        manifest = _make_valid_manifest()
        rej = self.base_dir / "bad_reject.jsonl"
        lines = [
            {
                "clip_id": "c_bad_1",
                "object_id": "non_coco_00",
                "session_id": "s_1",
                "stage": "post_extractor",
                "reason": "blur",
                "reshoot_count": 2,
                "ts_utc": "2026-12-29T00:00:00Z",
            }
        ]
        rej.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
        rep = validator.validate_manifest_data(manifest, rej)
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertTrue(any("invalid stage" in e for e in rep["errors"]))
        self.assertTrue(any("reshoot_count" in e for e in rep["errors"]))

    def test_validate_out_dir_rejects_tmp_and_outside_build(self) -> None:
        with self.assertRaises(ValueError):
            validator.validate_out_dir(Path("/tmp/exp_d_bad"))
        with self.assertRaises(ValueError):
            validator.validate_out_dir(self.base_dir / "not_in_b_dir")
        home_env = os.environ.get("HOME", "")
        if home_env:
            with self.assertRaises(ValueError):
                validator.validate_out_dir(Path(home_env))


    def test_b1_out_of_bounds_normalized_bbox_rejected_with_frame_dims(self) -> None:
        ok, err, _ = validator.check_manual_bbox_margin([0.2, 0.2, 0.9, 0.9], frame_w=640, frame_h=480)
        self.assertFalse(ok)
        self.assertIn("normalized bounds", err)
        ok_px, err_px, _ = validator.check_manual_bbox_margin([120, 100, 300, 200], frame_w=640, frame_h=480)
        self.assertTrue(ok_px, err_px)

    def test_b2_intra_pair_reused_object_and_mixed_none_rejected(self) -> None:
        m = _make_valid_manifest()
        s0 = next(s for s in m["samples"] if s["group"] == "intra_pair")
        dup = dict(s0)
        dup["sample_id"] = "s_b2_dup"
        dup["pair_id"] = "pair_extra_conflict"
        m["samples"].append(dup)
        rep = validator.validate_manifest_data(m)
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertTrue(any("multiple pair_ids" in e for e in rep["errors"]))

        m2 = _make_valid_manifest()
        p_id = next(s["pair_id"] for s in m2["samples"] if s["group"] == "intra_pair")
        pair_objs = sorted({s["object_id"] for s in m2["samples"] if s.get("pair_id") == p_id})
        for s in m2["samples"]:
            if s["object_id"] == pair_objs[0]:
                s["coco_cls"] = "cup"
            elif s["object_id"] == pair_objs[1]:
                s.pop("coco_cls", None)
        rep2 = validator.validate_manifest_data(m2)
        self.assertEqual(rep2["verdict"], "FAIL")
        self.assertTrue(any("labeled and unlabeled" in e for e in rep2["errors"]))

    def test_b3_whitespace_id_and_n1_stale_manifest_removed(self) -> None:
        m = _make_valid_manifest()
        m["samples"][0]["clip_id"] = m["samples"][0]["clip_id"] + " "
        rep = validator.validate_manifest_data(m)
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertTrue(any("leading/trailing whitespace" in e for e in rep["errors"]))

        out_dir = Path(self.base_dir) / "build" / "stale_check"
        validator.write_outputs(out_dir, {"verdict": "PASS", "errors": []}, m, emit_manifest=True)
        self.assertTrue((out_dir / "exp_d_manifest_checked.json").is_file())
        validator.write_outputs(out_dir, {"verdict": "FAIL", "errors": ["bad"]}, m, emit_manifest=True)
        self.assertFalse((out_dir / "exp_d_manifest_checked.json").exists())

    def test_n2_n3_n4_invalid_utf8_reject_log_and_nonbool_excluded(self) -> None:
        bad_rej = Path(self.base_dir) / "bad_utf8.jsonl"
        bad_rej.write_bytes(bytes([0xFF, 0xFE, 0x00, 0x62]))
        _, errs, _ = validator.validate_reject_log(bad_rej)
        self.assertTrue(any("failed to read reject log" in e for e in errs))

        m = _make_valid_manifest()
        m["samples"][0]["excluded"] = "false"
        rep = validator.validate_manifest_data(m)
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertTrue(any("excluded must be bool" in e for e in rep["errors"]))

if __name__ == "__main__":
    unittest.main()
