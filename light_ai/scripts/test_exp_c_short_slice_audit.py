#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for exp_c_short_slice_audit.py (Experiment C)."""

from __future__ import annotations

import csv
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

import exp_c_short_slice_audit as slice_audit


def _write_synthetic_manifest(path: Path, n_short: int = 11, n_long: int = 20) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    # Add train rows (must be ignored by heldout slice audit).
    rows.append(
        {
            "utt_id": "train_000",
            "word_id": "baza",
            "speaker_id": "spk_0",
            "split": "train",
            "source_mode": "real",
            "wav_path": "wav/train_000.wav",
            "start_ms": "10.0",
            "end_ms": "120.0",
        }
    )
    for i in range(n_short):
        rows.append(
            {
                "utt_id": f"held_short_{i:02d}",
                "word_id": f"w{i % 4}",
                "speaker_id": f"spk_{i % 3}",
                "split": "heldout",
                "source_mode": "real",
                "wav_path": f"wav/s_{i:02d}.wav",
                "start_ms": "50.0",
                "end_ms": f"{150.0 + (i - 15):.1f}",  # 85..95 ms < 150 ms
            }
        )
    for i in range(n_long):
        rows.append(
            {
                "utt_id": f"held_long_{i:02d}",
                "word_id": f"w{i % 4}",
                "speaker_id": f"spk_{i % 3}",
                "split": "heldout",
                "source_mode": "real",
                "wav_path": f"wav/l_{i:02d}.wav",
                "start_ms": "50.0",
                "end_ms": f"{250.0 + i * 5:.1f}",  # 200..295 ms >= 150 ms
            }
        )
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["utt_id", "word_id", "speaker_id", "split", "source_mode", "wav_path", "start_ms", "end_ms"],
        )
        writer.writeheader()
        writer.writerows(rows)
    return [r for r in rows if r["split"] == "heldout"]


class TestExpCShortSliceAudit(unittest.TestCase):
    def test_exact_11_short_and_separate_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mpath = base / "manifest.csv"
            held = _write_synthetic_manifest(mpath, n_short=11, n_long=20)
            # 8/11 short correct, 18/20 long correct (using predicted_word_id in JSONL).
            lines = []
            short_i = 0
            long_i = 0
            for r in held:
                is_short = r["utt_id"].startswith("held_short_")
                if is_short:
                    pred = r["word_id"] if short_i < 8 else "wrong_word"
                    short_i += 1
                else:
                    pred = r["word_id"] if long_i < 18 else "wrong_word"
                    long_i += 1
                lines.append(json.dumps({"utt_id": r["utt_id"], "predicted_word_id": pred}))
            ppath = base / "preds.jsonl"
            ppath.write_text("\n".join(lines) + "\n", encoding="utf-8")

            jout = base / "report.json"
            mout = base / "report.md"
            rc = slice_audit.main(
                [
                    "--manifest",
                    str(mpath),
                    "--predictions",
                    str(ppath),
                    "--json-out",
                    str(jout),
                    "--md-out",
                    str(mout),
                ]
            )
            self.assertEqual(rc, 0)
            rep = json.loads(jout.read_text(encoding="utf-8"))
            self.assertEqual(rep["status"], "OK")
            self.assertEqual(rep["short_heldout_count"], 11)
            self.assertEqual(rep["long_heldout_count"], 20)
            self.assertEqual(rep["slices"]["short_lt_threshold_ms"]["correct"], 8)
            self.assertEqual(rep["slices"]["short_lt_threshold_ms"]["total"], 11)
            self.assertEqual(rep["slices"]["long_ge_threshold_ms"]["correct"], 18)
            self.assertEqual(rep["slices"]["long_ge_threshold_ms"]["total"], 20)
            self.assertEqual(rep["slices"]["overall"]["correct"], 26)
            self.assertEqual(rep["slices"]["overall"]["total"], 31)
            self.assertEqual(stat.S_IMODE(os.lstat(jout).st_mode), 0o644)
            md_txt = mout.read_text(encoding="utf-8")
            self.assertIn("`< 150.0 ms`", md_txt)
            self.assertIn("`>= 150.0 ms`", md_txt)

    def test_fail_closed_if_any_short_segment_dropped_or_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # Case 1: Only 10 short segments in manifest (1 dropped).
            mpath = base / "manifest_10.csv"
            held = _write_synthetic_manifest(mpath, n_short=10, n_long=20)
            ppath = base / "preds.json"
            ppath.write_text(
                json.dumps([{"utt_id": r["utt_id"], "correct": True} for r in held]),
                encoding="utf-8",
            )
            rep = slice_audit.evaluate_short_slice(mpath, ppath)
            self.assertEqual(rep["status"], "FAIL_INCOMPLETE_SHORT_SLICE")
            self.assertTrue(any("count=10 != expected 11" in f for f in rep["failures"]))

            # Case 2: All 11 in manifest, but 1 short prediction missing from log.
            mpath11 = base / "manifest_11.csv"
            held11 = _write_synthetic_manifest(mpath11, n_short=11, n_long=20)
            ppath_miss = base / "preds_miss.json"
            ppath_miss.write_text(
                json.dumps([{"utt_id": r["utt_id"], "correct": True} for r in held11 if r["utt_id"] != "held_short_00"]),
                encoding="utf-8",
            )
            rep2 = slice_audit.evaluate_short_slice(mpath11, ppath_miss)
            self.assertEqual(rep2["status"], "FAIL_INCOMPLETE_SHORT_SLICE")
            self.assertEqual(rep2["missing_short_count"], 1)

    def test_reject_symlink_inputs_and_empty_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mpath = base / "manifest.csv"
            held = _write_synthetic_manifest(mpath, n_short=11, n_long=5)
            ppath = base / "preds.json"
            ppath.write_text(json.dumps([{"utt_id": r["utt_id"], "correct": True} for r in held]), encoding="utf-8")
            mlink = base / "manifest_link.csv"
            os.symlink(mpath, mlink)
            with self.assertRaises(slice_audit.SliceAuditError):
                slice_audit.evaluate_short_slice(mlink, ppath)
            rc = slice_audit.main(
                ["--manifest", "", "--predictions", str(ppath), "--json-out", str(base / "a.json"), "--md-out", str(base / "a.md")]
            )
            self.assertEqual(rc, 2)


    def test_single_line_object_duplicate_keys_and_malformed_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mpath = base / "manifest.csv"
            held = _write_synthetic_manifest(mpath, n_short=11, n_long=5)

            # 1. Valid single-line JSON object {"predictions": [...]}.
            p_single = base / "single.json"
            p_single.write_text(
                json.dumps({"predictions": [{"utt_id": r["utt_id"], "correct": True} for r in held]}),
                encoding="utf-8",
            )
            rep = slice_audit.evaluate_short_slice(mpath, p_single)
            self.assertEqual(rep["status"], "OK")

            # 2. Duplicate JSON key rejected fail-closed.
            p_dup = base / "dup.jsonl"
            p_dup.write_text('{"utt_id": "held_short_00", "correct": false, "correct": true}\n', encoding="utf-8")
            with self.assertRaises(slice_audit.SliceAuditError):
                slice_audit.evaluate_short_slice(mpath, p_dup)

            # 3. Malformed JSON returns clean rc=1 (no unhandled JSONDecodeError).
            p_bad = base / "bad.jsonl"
            p_bad.write_text('{"utt_id": "held_short_00", bad}\n', encoding="utf-8")
            rc = slice_audit.main(
                [
                    "--manifest", str(mpath),
                    "--predictions", str(p_bad),
                    "--json-out", str(base / "out.json"),
                    "--md-out", str(base / "out.md"),
                ]
            )
            self.assertEqual(rc, 1)


    def test_prevalidates_both_outputs_distinct_and_catches_oserror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.csv"
            preds = root / "preds.jsonl"
            rows = _write_synthetic_manifest(manifest, n_short=11, n_long=10)
            heldout = [r for r in rows if r["split"] == "heldout"]
            with open(preds, "w", encoding="utf-8") as fh:
                for r in heldout:
                    fh.write(json.dumps({"utt_id": r["utt_id"], "correct": True}) + "\n")

            # 1. Identical json_out and md_out must fail before writing either file
            same_out = root / "same.out"
            rc_same = slice_audit.main([
                "--manifest", str(manifest),
                "--predictions", str(preds),
                "--json-out", str(same_out),
                "--md-out", str(same_out),
            ])
            self.assertEqual(rc_same, 1)
            self.assertFalse(same_out.exists())

            # 2. Invalid md_out (symlink) must fail BEFORE json_out is written
            json_out = root / "report.json"
            md_target = root / "md_target.md"
            md_target.write_text("target\n", encoding="utf-8")
            md_sym = root / "report.md"
            md_sym.symlink_to(md_target)
            rc_sym = slice_audit.main([
                "--manifest", str(manifest),
                "--predictions", str(preds),
                "--json-out", str(json_out),
                "--md-out", str(md_sym),
            ])
            self.assertEqual(rc_sym, 1)
            self.assertFalse(json_out.exists())

            # 3. Symlinked manifest rejected by O_NOFOLLOW
            man_sym = root / "man_sym.csv"
            man_sym.symlink_to(manifest)
            with self.assertRaises(slice_audit.SliceAuditError):
                slice_audit.load_heldout_durations(man_sym)

            # 4. OSError during write is caught cleanly by main() -> rc=1
            ro_dir = root / "ro_out"
            ro_dir.mkdir(mode=0o555)
            try:
                if os.geteuid() != 0:
                    rc_ro = slice_audit.main([
                        "--manifest", str(manifest),
                        "--predictions", str(preds),
                        "--json-out", str(ro_dir / "r.json"),
                        "--md-out", str(ro_dir / "r.md"),
                    ])
                    self.assertEqual(rc_ro, 1)
            finally:
                os.chmod(str(ro_dir), 0o755)

if __name__ == "__main__":
    unittest.main()
