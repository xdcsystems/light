#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for standalone PR-SPEECH-00c2 manifest packer (K-51)."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import stat
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import pack_speech_00c2_manifest as PACKER  # noqa: E402
import speech_00c2_hearing_bench as BENCH_C2  # noqa: E402


def _write_clean_wav(
    path: Path,
    *,
    duration_sec: float,
    freq_hz: float = 220.0,
    amp: float = 0.40,
    sr: int = 16000,
    n_ch: int = 1,
    sw: int = 2,
    clip: bool = False,
    noisy: bool = False,
) -> str:
    n = int(round(duration_sec * sr))
    samples: list[int] = []
    # Keep first/last 25% quiet so active-vs-noise-floor SNR is high unless noisy=True.
    q = n // 4
    for i in range(n):
        t = i / float(sr)
        if noisy:
            val = 0.30 * math.sin(2.0 * math.pi * (freq_hz + (i % 7) * 53.0) * t)
        elif i < q or i >= n - q:
            val = 0.002 * math.sin(2.0 * math.pi * 110.0 * t)
        else:
            val = amp * math.sin(2.0 * math.pi * freq_hz * t)
            if clip:
                val = 1.0 if val >= 0 else -1.0
        s = int(max(-32768, min(32767, round(val * 32767.0))))
        samples.append(s)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = struct.pack(f"<{len(samples)}h", *samples)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_ch)
        wf.setsampwidth(sw)
        wf.setframerate(sr)
        wf.writeframes(raw if n_ch == 1 else raw * n_ch)
    return hashlib.sha256(raw).hexdigest()


def _build_fixture(
    root: Path,
    *,
    n_speakers_per_gender: int = 10,
    license_spdx: str = "CC-BY-4.0",
    genders: tuple[str, ...] = ("female", "male"),
) -> tuple[Path, dict[str, str]]:
    durations = (0.28, 0.44, 0.68)
    words = ("w_baza", "w_vaza", "w_dom")
    rows: list[dict[str, str]] = []
    shas: dict[str, str] = {}
    idx = 0
    for g_idx, g in enumerate(genders):
        for s_idx in range(n_speakers_per_gender):
            spk = f"spk_{g}_{s_idx:02d}"
            ses = f"ses_{g}_{s_idx:02d}"
            for d_idx, dur in enumerate(durations):
                utt = f"utt_{idx:04d}"
                wpath = root / "wavs" / f"{utt}.wav"
                freq = 140.0 + 3.0 * idx + 40.0 * g_idx
                sha = _write_clean_wav(wpath, duration_sec=dur, freq_hz=freq)
                shas[utt] = sha
                rows.append({
                    "utt_id": utt,
                    "word_id": words[d_idx],
                    "speaker_id": spk,
                    "session_id": ses,
                    "gender_timbre": g,
                    "wav_path": str(wpath.relative_to(root)),
                    "license_spdx": license_spdx,
                })
                idx += 1
    cand_csv = root / "candidates.csv"
    with cand_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return cand_csv, shas


class TestPackSpeech00c2Manifest(unittest.TestCase):
    def test_happy_path_disjoint_balanced_stratified_atomic_and_negatives(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand_csv, _ = _build_fixture(root, n_speakers_per_gender=10)
            out_csv = root / "out" / "speech_00c2_manifest.csv"
            rep = PACKER.pack_c2_manifest(cand_csv, out_csv, min_heldout_speakers=6)

            self.assertEqual(rep["n_clips_total"], 60)
            self.assertGreaterEqual(rep["n_speakers_by_split"]["heldout"], 6)
            self.assertGreaterEqual(rep["n_speakers_by_split"]["train_fit"], 1)
            self.assertGreaterEqual(rep["n_speakers_by_split"]["train_cal"], 1)

            # Gender balance INSIDE train and INSIDE heldout separately.
            self.assertEqual(rep["gender_balance"]["heldout"]["female"], rep["gender_balance"]["heldout"]["male"])
            self.assertEqual(rep["gender_balance"]["train"]["female"], rep["gender_balance"]["train"]["male"])

            # All 3 duration strata populated in both train and heldout.
            for grp in ("train", "heldout"):
                for b in PACKER.DURATION_BINS:
                    self.assertGreater(rep["duration_stratification"][grp][b], 0)

            # Atomic file mode 0644 and valid .sha256 sidecar.
            mode = stat.S_IMODE(out_csv.stat().st_mode)
            self.assertEqual(mode, 0o644)
            sidecar = Path(rep["manifest_sha256_file"])
            self.assertTrue(sidecar.is_file())
            self.assertIn(rep["manifest_sha256"], sidecar.read_text(encoding="utf-8"))
            self.assertNotEqual(rep["manifest_sha256"], PACKER.EXHAUSTED_EXP_C_MANIFEST_SHA256)

            # Main manifest schema strictly matches speech_00c2_hearing_bench.py.
            with out_csv.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(tuple(reader.fieldnames or ()), PACKER.MANIFEST_COLUMNS)
                rows = list(reader)
            self.assertEqual(len(rows), 60)
            self.assertTrue(all(r["split"] in PACKER.VALID_SPLITS for r in rows))

            # Negative controls CSV + WAVs + .sha256 generated deterministically.
            neg_csv = Path(rep["negative_controls_csv"])
            self.assertTrue(neg_csv.is_file())
            self.assertTrue(Path(f"{neg_csv}.sha256").is_file())
            with neg_csv.open("r", encoding="utf-8", newline="") as fh:
                neg_rows = list(csv.DictReader(fh))
            self.assertEqual(len(neg_rows), PACKER.DEFAULT_NEG_SILENCE_COUNT + PACKER.DEFAULT_NEG_NOISE_COUNT)
            types = {r["control_type"] for r in neg_rows}
            self.assertEqual(types, {"silence", "white_noise"})
            self.assertTrue(all(Path(r["wav_path"]).is_file() for r in neg_rows))

    def test_exhausted_exp_c_disjointness_speaker_session_and_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand_csv, shas = _build_fixture(root, n_speakers_per_gender=6)
            for key, val in (
                ("speakers", ["spk_female_00"]),
                ("sessions", ["ses_male_01"]),
                ("pcm_sha256", [shas["utt_0000"]]),
            ):
                ex_path = root / f"ex_{key}.json"
                ex_path.write_text(json.dumps({key: val}), encoding="utf-8")
                with self.assertRaises(PACKER.PackerError):
                    PACKER.pack_c2_manifest(
                        cand_csv, root / f"out_{key}.csv", exclusions_json=ex_path, min_heldout_speakers=4,
                    )

    def test_license_allowlist_fail_closed(self) -> None:
        for ok_lic in ("MIT", "Apache-2.0", "BSD-3-Clause", "CC0-1.0", "CC-BY-4.0", "CC-BY"):
            self.assertEqual(PACKER.validate_license_spdx(ok_lic), ok_lic)
        for bad_lic in ("CC-BY-NC-4.0", "CC-BY-SA-4.0", "CC-BY-NC-SA-4.0", "GPL-3.0", "AGPL-3.0", "", "unknown"):
            with self.assertRaises(PACKER.PackerError):
                PACKER.validate_license_spdx(bad_lic)

    def test_gender_skew_and_min_heldout_speakers_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand_csv, _ = _build_fixture(root, n_speakers_per_gender=4)
            # Default production min_heldout_speakers=24 must reject small 8-speaker pool.
            with self.assertRaises(PACKER.PackerError):
                PACKER.pack_c2_manifest(cand_csv, root / "out_small.csv")
            # Single-gender pool must fail closed.
            cand_one, _ = _build_fixture(root / "one_g", n_speakers_per_gender=6, genders=("female",))
            with self.assertRaises(PACKER.PackerError):
                PACKER.pack_c2_manifest(cand_one, root / "out_one.csv", min_heldout_speakers=2)

    def test_wav_validation_codec_snr_clipping_and_symlink_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad_sr = root / "bad_sr.wav"
            _write_clean_wav(bad_sr, duration_sec=0.40, sr=24000)
            with self.assertRaises(PACKER.PackerError):
                PACKER.inspect_wav_pcm16_16k(bad_sr)

            bad_clip = root / "bad_clip.wav"
            _write_clean_wav(bad_clip, duration_sec=0.40, clip=True)
            with self.assertRaises(PACKER.PackerError):
                PACKER.inspect_wav_pcm16_16k(bad_clip)

            bad_snr = root / "bad_snr.wav"
            _write_clean_wav(bad_snr, duration_sec=0.40, noisy=True)
            with self.assertRaises(PACKER.PackerError):
                PACKER.inspect_wav_pcm16_16k(bad_snr)

            good = root / "good.wav"
            _write_clean_wav(good, duration_sec=0.40)
            sym = root / "sym.wav"
            sym.symlink_to(good)
            with self.assertRaises(PACKER.PackerError):
                PACKER.inspect_wav_pcm16_16k(sym)

    def test_cli_end_to_end_and_error_code(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand_csv, _ = _build_fixture(root, n_speakers_per_gender=6)
            out_csv = root / "cli_out" / "manifest.csv"
            buf = io.StringIO()
            with mock.patch.object(sys, "stdout", buf):
                rc = PACKER.main([
                    str(cand_csv), "--out-manifest", str(out_csv), "--min-heldout-speakers", "4",
                ])
            self.assertEqual(rc, 0)
            rep = json.loads(buf.getvalue())
            self.assertEqual(rep["n_clips_total"], 36)

            err_buf = io.StringIO()
            with mock.patch.object(sys, "stderr", err_buf):
                rc_err = PACKER.main([str(root / "missing.csv"), "--out-manifest", str(out_csv)])
            self.assertEqual(rc_err, 2)
            self.assertIn("PR-SPEECH-00c2 packer error", err_buf.getvalue())


    def test_roundtrip_loads_in_speech_00c2_hearing_bench_and_rejects_dangling_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand_csv, _ = _build_fixture(root, n_speakers_per_gender=6)
            out_csv = root / "out" / "c2_manifest.csv"
            PACKER.pack_c2_manifest(cand_csv, out_csv, min_heldout_speakers=4, seed=20261229)

            # Must load and validate cleanly in speech_00c2_hearing_bench.py (relative wav_path).
            rows, manifest_sha = BENCH_C2.load_c2_manifest_csv(out_csv)
            self.assertEqual(len(rows), 36)
            for row in rows:
                self.assertFalse(Path(row.wav_path).is_absolute())
                self.assertNotIn("..", Path(row.wav_path).parts)
            cfg = BENCH_C2.C2GateConfig(min_heldout_speakers=4, min_heldout_utts=1, min_words=1)
            summary = BENCH_C2.validate_c2_manifest(rows, manifest_sha, cfg)
            self.assertEqual(summary["contract_incomplete_reasons"], [])

            # Dangling symlink at target_path must be rejected by atomic_write_bytes.
            dangling = root / "out" / "dangling.csv"
            dangling.symlink_to(root / "nonexistent_target.csv")
            with self.assertRaises(PACKER.PackerError):
                PACKER.atomic_write_bytes(dangling, b"test")


if __name__ == "__main__":
    unittest.main(verbosity=2)
