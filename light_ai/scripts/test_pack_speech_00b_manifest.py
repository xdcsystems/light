#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for pack_speech_00b_manifest.py v3 (Entry 123-5 B)."""

from __future__ import annotations

import csv
import json
import math
import os
import stat
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import wave

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import pack_speech_00b_manifest as packer_00b  # noqa: E402
import speech_00b_vocos_concat_bench as bench_00b  # noqa: E402


def _write_wav(path: Path, samples_i16: np.ndarray, sr: int = 24000, ch: int = 1, sw: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(sw)
        wf.setframerate(sr)
        wf.writeframes(samples_i16.astype("<i2").tobytes())


def _make_voiced_word(
    f0_hz: float,
    duration_sec: float = 0.25,
    lead_silence_sec: float = 0.0,
    trail_silence_sec: float = 0.0,
    phase: float = 0.0,
    sr: int = 24000,
) -> np.ndarray:
    """Synthesize a voiced harmonic signal with smooth amplitude modulation and optional edge silence."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    env = 0.35 + 0.20 * np.sin(2.0 * math.pi * 5.0 * t + phase)
    sig = (
        0.55 * np.sin(2.0 * math.pi * f0_hz * t + phase)
        + 0.30 * np.sin(2.0 * math.pi * 2.0 * f0_hz * t + 0.5 * phase)
        + 0.15 * np.sin(2.0 * math.pi * 3.0 * f0_hz * t + 0.25 * phase)
    )
    pcm = np.clip(env * sig * 24000.0, -32767.0, 32767.0).astype("<i2")
    lead = np.zeros(int(round(lead_silence_sec * sr)), dtype="<i2")
    trail = np.zeros(int(round(trail_silence_sec * sr)), dtype="<i2")
    return np.concatenate([lead, pcm, trail])


def _write_phonemes_csv(csv_path: Path, rows: list[tuple[str, str, int, int]]) -> None:
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["wav_path", "phoneme_label", "start_frame", "end_frame"])
        for r in rows:
            w.writerow(r)


class TestPackSpeech00bManifestV3(unittest.TestCase):
    """Verify same-phoneme donor matching, phoneme_label validation, and direct-splice pre-check."""

    def test_same_phoneme_donor_packing_and_bench_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav_dir = root / "wavs"
            ph_rows: list[tuple[str, str, int, int]] = []
            for idx in range(10):
                fname = f"spk01_w{idx:02d}.wav"
                f0 = 140.0 + (idx % 2) * 5.0 + 0.3 * idx
                _write_wav(wav_dir / fname, _make_voiced_word(f0, duration_sec=0.30, phase=0.1 * idx))
                lbl = "a" if (idx % 2 == 0) else "o"
                ph_rows.append((fname, lbl, 8, 16))
            ph_csv = root / "phonemes.csv"
            _write_phonemes_csv(ph_csv, ph_rows)

            out_manifest = root / "manifest.json"
            summary = packer_00b.pack_manifest(
                wav_dir,
                out_manifest,
                phonemes_csv=ph_csv,
                min_words=10,
                halo_frames=2,
                speaker_id="spk_ru_01",
            )
            self.assertTrue(summary["valid"])
            self.assertEqual(summary["word_count"], 10)
            self.assertEqual(summary["unique_phonemes"], ["a", "o"])
            self.assertEqual(summary["voiced_seam_fraction"], 1.0)

            data = json.loads(out_manifest.read_text(encoding="utf-8"))
            for idx, w in enumerate(data["words"]):
                expected_lbl = "a" if (idx % 2 == 0) else "o"
                self.assertEqual(w["phoneme_label"], expected_lbl)
                self.assertEqual(len(w["units"]), 3)
                donor_u = w["units"][1]
                self.assertEqual(donor_u["phoneme_label"], expected_lbl)
                self.assertNotEqual(donor_u["source_wav"], w["ref_wav"])
                # Verify donor comes from same parity group (same phoneme).
                donor_idx = int(Path(donor_u["source_wav"]).stem.split("w")[-1])
                self.assertEqual(donor_idx % 2, idx % 2)

            parsed = bench_00b.parse_manifest(out_manifest, min_words=10)
            self.assertEqual(len(parsed), 10)
            bench_00b._require_distinct_measurements(parsed)

    def test_rejects_cross_phoneme_when_no_same_phoneme_donor_exists(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav_dir = root / "wavs"
            ph_rows: list[tuple[str, str, int, int]] = []
            for idx in range(10):
                fname = f"w{idx:02d}.wav"
                _write_wav(wav_dir / fname, _make_voiced_word(150.0 + idx, duration_sec=0.30, phase=0.2 * idx))
                # Give word 0 a unique phoneme label with no donor match.
                lbl = "unique_ph" if idx == 0 else "a"
                ph_rows.append((fname, lbl, 8, 16))
            ph_csv = root / "phonemes.csv"
            _write_phonemes_csv(ph_csv, ph_rows)

            out_manifest = root / "manifest.json"
            with self.assertRaises(ValueError) as ctx:
                packer_00b.pack_manifest(wav_dir, out_manifest, phonemes_csv=ph_csv, min_words=10)
            self.assertIn("No same-phoneme cross-file donor", str(ctx.exception))
            self.assertFalse(out_manifest.exists())

    def test_validate_rejects_missing_or_mismatched_phoneme_label(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav_dir = root / "wavs"
            ph_rows: list[tuple[str, str, int, int]] = []
            for idx in range(10):
                fname = f"w{idx:02d}.wav"
                _write_wav(wav_dir / fname, _make_voiced_word(150.0 + 0.5 * idx, duration_sec=0.30, phase=0.1 * idx))
                ph_rows.append((fname, "a", 8, 16))
            ph_csv = root / "phonemes.csv"
            _write_phonemes_csv(ph_csv, ph_rows)
            out_manifest = root / "manifest.json"
            packer_00b.pack_manifest(wav_dir, out_manifest, phonemes_csv=ph_csv, min_words=10)

            data = json.loads(out_manifest.read_text(encoding="utf-8"))
            data["words"][0]["units"][1]["phoneme_label"] = "o"
            out_manifest.write_text(json.dumps(data, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                packer_00b.validate_manifest_file(out_manifest, min_words=10)
            self.assertIn("donor phoneme_label", str(ctx.exception))

    def test_direct_splice_precheck_pass_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav_dir = root / "wavs"
            ph_rows: list[tuple[str, str, int, int]] = []
            for idx in range(10):
                fname = f"w{idx:02d}.wav"
                # Same phoneme 'a' at same speaker pitch (150 Hz) with slight amplitude/envelope difference
                wav = _make_voiced_word(150.0, duration_sec=0.30, phase=0.0)
                wav = np.clip(wav.astype(np.float64) * (0.990 + 0.002 * idx), -32767.0, 32767.0).astype("<i2")
                _write_wav(wav_dir / fname, wav)
                ph_rows.append((fname, "a", 8, 14))
            ph_csv = root / "phonemes.csv"
            _write_phonemes_csv(ph_csv, ph_rows)
            out_manifest = root / "manifest.json"
            packer_00b.pack_manifest(wav_dir, out_manifest, phonemes_csv=ph_csv, min_words=10)

            # High PESQ mock + closely matched harmonics -> PASS
            res_pass = packer_00b.direct_splice_precheck(
                out_manifest, min_words=10, require_pesq=True, pesq_fn=lambda _r, _c: 3.25
            )
            self.assertTrue(res_pass["direct_splice_pass"])
            self.assertEqual(res_pass["status"], "PASS")
            self.assertLessEqual(res_pass["median_lsd_db"], bench_00b.PASS_LSD_DB_MAX)
            self.assertGreaterEqual(res_pass["mean_pesq_wb"], bench_00b.PASS_PESQ_WB_MIN)

            # Low PESQ mock (1.40 like Entry 123-5 B) -> FAIL closed
            res_fail = packer_00b.direct_splice_precheck(
                out_manifest, min_words=10, require_pesq=True, pesq_fn=lambda _r, _c: 1.40
            )
            self.assertFalse(res_fail["direct_splice_pass"])
            self.assertEqual(res_fail["status"], "FAIL_DIRECT_SPLICE_BELOW_PASS")
            self.assertTrue(res_fail["pesq_kill"])

            # Missing PESQ package with require_pesq=True -> FAIL closed
            res_nopesq = packer_00b.direct_splice_precheck(
                out_manifest, min_words=10, require_pesq=True, pesq_fn=lambda _r, _c: None
            )
            self.assertFalse(res_nopesq["direct_splice_pass"])
            self.assertEqual(res_nopesq["status"], "FAIL_PESQ_UNAVAILABLE")

    def test_edge_silence_trim_and_cli_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_dir = root / "raw_wavs"
            ph_rows: list[tuple[str, str, int, int]] = []
            for idx in range(10):
                fname = f"spkA_w{idx:02d}.wav"
                wav = _make_voiced_word(
                    150.0,
                    duration_sec=0.28,
                    lead_silence_sec=0.30,
                    trail_silence_sec=0.30,
                    phase=0.0,
                )
                wav = np.clip(wav.astype(np.float64) * (0.990 + 0.002 * idx), -32767.0, 32767.0).astype("<i2")
                _write_wav(raw_dir / fname, wav)
                # Pre-trim coordinates: 0.30 s lead silence (~28 hops, guard=2 -> first_h=26) -> post-trim [6, 12)
                ph_rows.append((fname, "i", 32, 38))
            ph_csv = root / "phonemes.csv"
            _write_phonemes_csv(ph_csv, ph_rows)

            self.assertEqual(packer_00b.main(["--whole-ref-precheck", str(raw_dir)]), 1)
            out_manifest = root / "manifest.json"
            rc_pack = packer_00b.main(
                [
                    "--wav-dir",
                    str(raw_dir),
                    "--output",
                    str(out_manifest),
                    "--phonemes-csv",
                    str(ph_csv),
                    "--trim-silence",
                    "--min-words",
                    "10",
                ]
            )
            self.assertEqual(rc_pack, 0)
            packed = json.loads(out_manifest.read_text(encoding="utf-8"))
            first_units = packed["words"][0]["units"]
            self.assertEqual(len(first_units), 3)
            self.assertEqual(first_units[0]["end_frame"], 6)
            self.assertEqual(first_units[2]["start_frame"], 12)

            self.assertEqual(packer_00b.main(["--verify-only", str(out_manifest), "--min-words", "10"]), 0)
            with mock.patch.object(
                bench_00b,
                "evaluate_pesq_wb_guarded",
                return_value={"pesq_wb": None, "pesq_status": "pesq_unavailable"},
            ):
                rc_diag = packer_00b.main(
                    ["--direct-splice-precheck", str(out_manifest), "--min-words", "10", "--allow-no-pesq"]
                )
            self.assertEqual(rc_diag, 0)

    def test_rejects_duplicate_pcm_sha256_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav_dir = root / "wavs"
            w0 = _make_voiced_word(150.0, duration_sec=0.25, phase=0.1)
            _write_wav(wav_dir / "a.wav", w0)
            _write_wav(wav_dir / "b.wav", w0)
            with self.assertRaises(ValueError) as ctx:
                packer_00b.scan_wav_directory(wav_dir, root)
            self.assertIn("Duplicate PCM SHA-256", str(ctx.exception))

            sym = wav_dir / "sym.wav"
            sym.symlink_to(wav_dir / "a.wav")
            with self.assertRaises(ValueError) as ctx2:
                packer_00b.validate_wav_24k_mono_pcm16(sym, root)
            self.assertIn("Symlink not allowed", str(ctx2.exception))


    def test_relative_paths_whole_ref_and_pack_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav_dir = root / "wavs"
            ph_rows: list[tuple[str, str, int, int]] = []
            for idx in range(10):
                fname = f"spkR_w{idx:02d}.wav"
                wav = _make_voiced_word(160.0, duration_sec=0.28, phase=0.05 * idx)
                wav = np.clip(wav.astype(np.float64) * (0.95 + 0.004 * idx), -32767.0, 32767.0).astype("<i2")
                _write_wav(wav_dir / fname, wav)
                ph_rows.append((fname, "o", 8, 14))
            ph_json = root / "phonemes.json"
            ph_json.write_text(
                json.dumps(
                    {
                        fn: [{"phoneme_label": lbl, "start_sec": sf * 256 / 24000.0, "end_sec": ef * 256 / 24000.0}]
                        for fn, lbl, sf, ef in ph_rows
                    }
                ),
                encoding="utf-8",
            )
            spk_csv = root / "speakers.csv"
            with spk_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["wav_path", "speaker_id"])
                for fn, _, _, _ in ph_rows:
                    w.writerow([fn, "spk_custom"])

            prev_cwd = os.getcwd()
            try:
                os.chdir(str(root))
                pre = packer_00b.whole_ref_precheck(Path("wavs"))
                self.assertTrue(pre["whole_ref_valid"])
                self.assertEqual(pre["valid_wavs"], 10)
                summary = packer_00b.pack_manifest(
                    Path("wavs"),
                    Path("manifest_rel.json"),
                    phonemes_json=Path("phonemes.json"),
                    speakers_csv=Path("speakers.csv"),
                    min_words=10,
                )
                self.assertTrue(summary["valid"])
                self.assertEqual(summary["speaker_id_coverage"], 10)
            finally:
                os.chdir(prev_cwd)

    def test_three_unit_right_seam_collision_tracked_and_partial_pesq_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav_dir = root / "wavs"
            for idx in range(10):
                fname = f"spkS_w{idx:02d}.wav"
                wav = _make_voiced_word(140.0 + 3.0 * idx, duration_sec=0.28, phase=0.1 * idx)
                _write_wav(wav_dir / fname, wav)
            wavs = packer_00b.scan_wav_directory(wav_dir, root)
            ph_map = {w.rel_posix: [packer_00b.PhonemeInterval("e", 8, 14)] for w in wavs}
            wav_ph = [ph_map[w.rel_posix] for w in wavs]
            used: set[tuple[str, int, str, int]] = set()
            _, units, _, chosen_seams = packer_00b._choose_same_phoneme_donor(0, wavs, wav_ph, 2, used)
            self.assertEqual(len(units), 3)
            self.assertEqual(len(chosen_seams), 2)
            self.assertTrue(all(sk in used for sk in chosen_seams))

            bad_json = root / "bad_bool.json"
            bad_json.write_text(
                json.dumps({"a.wav": [{"phoneme_label": "a", "start_sec": True, "end_sec": 0.2}]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                packer_00b.load_phonemes_json(bad_json)

            out_m = root / "m.json"
            ph_csv = root / "ph.csv"
            _write_phonemes_csv(ph_csv, [(Path(w.rel_posix).name, "e", 8, 14) for w in wavs])
            packer_00b.pack_manifest(wav_dir, out_m, phonemes_csv=ph_csv, min_words=10)
            calls = {"n": 0}

            def partial_pesq(_r: np.ndarray, _c: np.ndarray):
                calls["n"] += 1
                return None if calls["n"] == 1 else 1.5

            res_part = packer_00b.direct_splice_precheck(out_m, min_words=10, require_pesq=False, pesq_fn=partial_pesq)
            self.assertFalse(res_part["direct_splice_pass"])
            self.assertEqual(res_part["status"], "FAIL_PESQ_PARTIAL_ERROR")


    def test_atomic_manifest_and_trimmed_wav_permissions_are_0644(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_dir = root / "raw_wavs"
            trim_dir = root / "trim_wavs"
            ph_rows = []
            for idx in range(10):
                fname = f"spkP_w{idx:02d}.wav"
                voiced = _make_voiced_word(150.0 + 3.0 * idx, duration_sec=0.32, phase=0.1 * idx)
                padded = np.concatenate([np.zeros(2400, dtype=np.int16), voiced, np.zeros(2400, dtype=np.int16)])
                _write_wav(raw_dir / fname, padded)
                ph_rows.append((fname, "a", 15, 25))
            ph_csv = root / "ph.csv"
            _write_phonemes_csv(ph_csv, ph_rows)
            out_manifest = root / "manifest_0644.json"
            old_umask = os.umask(0o077)
            try:
                summary = packer_00b.pack_manifest(
                    raw_dir,
                    out_manifest,
                    phonemes_csv=ph_csv,
                    min_words=10,
                    trim_silence=True,
                    trimmed_dir=trim_dir,
                )
            finally:
                os.umask(old_umask)
            self.assertTrue(summary["valid"])
            self.assertEqual(stat.S_IMODE(out_manifest.stat().st_mode), 0o644)
            trimmed_wavs = sorted(trim_dir.glob("*.wav"))
            self.assertEqual(len(trimmed_wavs), 10)
            for tw in trimmed_wavs:
                self.assertEqual(stat.S_IMODE(tw.stat().st_mode), 0o644)

    def test_default_60_words_and_cyrillic_word_ru_baza_vs_baza000(self) -> None:
        self.assertEqual(packer_00b.DEFAULT_MIN_WORDS, 60)
        ru_baza, ru_voda = "\u0411\u0430\u0437\u0430", "\u0412\u043e\u0434\u0430"
        with tempfile.TemporaryDirectory() as tmp:
            root, wdir, rows = Path(tmp), Path(tmp) / "w60", []
            wdir.mkdir()
            for i in range(60):
                wp = wdir / f"spkA_w{i:02d}_{i:03d}.wav"
                _write_wav(wp, _make_voiced_word(150.0 + (i % 12) * 14.0, 0.34, phase=0.17 * i))
                rows.append((wp.name, "a", 5, 18))
            csv_p, out_j = root / "p60.csv", root / "m60.json"
            _write_phonemes_csv(csv_p, rows)
            self.assertEqual(packer_00b.main(["--wav-dir", str(wdir), "--output", str(out_j), "--phonemes-csv", str(csv_p)]), 0)
            self.assertEqual(packer_00b.validate_manifest_file(out_j)["word_count"], 60)
            w59 = root / "w59"
            w59.mkdir()
            for i in range(59):
                nm = f"spkA_w{i:02d}_{i:03d}.wav"
                (w59 / nm).write_bytes((wdir / nm).read_bytes())
            with self.assertRaises(ValueError):
                packer_00b.pack_manifest(w59, root / "m59.json", phonemes_csv=csv_p)
            with self.assertRaises(SystemExit) as cm:
                packer_00b.main(["--wav-dir", str(wdir), "--output", str(root / "bad.json"),
                                 "--phonemes-csv", str(csv_p), "--min-words", "0"])
            self.assertEqual(cm.exception.code, 2)
            wd2 = root / "w2"
            wd2.mkdir()
            _write_wav(wd2 / "baza.wav", _make_voiced_word(170.0, 0.34, phase=0.1))
            _write_wav(wd2 / "voda.wav", _make_voiced_word(220.0, 0.34, phase=0.5))
            ph2, wc2, m2 = root / "p2.csv", root / "w2.csv", root / "m2.json"
            _write_phonemes_csv(ph2, [("baza.wav", "a", 5, 18), ("voda.wav", "a", 5, 18)])
            wc2.write_text(f"wav_path,word_ru\nbaza.wav,{ru_baza}\nvoda.wav,{ru_voda}\n", encoding="utf-8")
            self.assertEqual(packer_00b.main(["--wav-dir", str(wd2), "--output", str(m2),
                "--phonemes-csv", str(ph2), "--words-csv", str(wc2), "--min-words", "2"]), 0)
            by_id = {w["word_id"]: w["word_ru"] for w in json.loads(m2.read_text(encoding="utf-8"))["words"]}
            self.assertEqual((by_id["baza_000"], by_id["voda_001"]), (ru_baza, ru_voda))


if __name__ == "__main__":
    unittest.main(verbosity=2)
