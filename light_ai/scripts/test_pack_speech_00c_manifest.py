#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for pack_speech_00c_manifest.py using synthetic 16 kHz WAVs."""

from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import pack_speech_00c_manifest as packer_00c  # noqa: E402
import speech_00c_hearing_bench as bench_00c  # noqa: E402


def _write_unique_wav_16k(
    path: Path,
    seed_id: int,
    sample_rate: int = 16000,
    channels: int = 1,
    sampwidth: int = 2,
    n_samples: int = 640,
) -> None:
    """Write a fast deterministic unique synthetic PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        if sampwidth == 2:
            # First two samples encode seed_id uniquely so every PCM SHA-256 is distinct.
            vals = [((seed_id * 37 + i * 13) % 20000) - 10000 for i in range(n_samples * channels)]
            if len(vals) >= 2:
                vals[0] = (seed_id & 0x7FFF) - 16384
                vals[1] = ((seed_id >> 15) & 0x7FFF) - 16384
            wf.writeframes(struct.pack(f"<{len(vals)}h", *vals))
        else:
            wf.writeframes(bytes([128] * (n_samples * channels * sampwidth)))


def _build_valid_full_corpus(corpus_dir: Path) -> None:
    """Create a full contract-complete synthetic corpus: 20 words, 8 heldout speakers, 400 heldout utts."""
    words = list(bench_00c.DEFAULT_RUSSIAN_20_WORDS)
    seed = 1
    # Train split: 2 speakers x 20 words x 1 utterance = 40 train utterances.
    for spk_idx in range(2):
        for w in words:
            _write_unique_wav_16k(corpus_dir / "train" / f"trn_spk_{spk_idx:02d}" / w / "u0.wav", seed)
            seed += 1
    # Heldout split: 8 speakers x 20 words x 3 utterances = 480 heldout utterances
    # (>= 8 speakers, >= 400 utterances, 60/speaker >= 20, 24/word >= 8, 0 overlap).
    for spk_idx in range(8):
        for w in words:
            for rep in range(3):
                _write_unique_wav_16k(
                    corpus_dir / "heldout" / f"hld_spk_{spk_idx:02d}" / w / f"u{rep}.wav", seed
                )
                seed += 1


class TestPackSpeech00cManifest(unittest.TestCase):
    """Tests for Experiment C WAV validation, speaker disjointness, slice bounds, and atomic writes."""

    def test_pack_valid_full_contract_passes_bench_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_dir = root / "corpus"
            _build_valid_full_corpus(corpus_dir)
            out_csv = root / "manifest.csv"

            summary = packer_00c.pack_manifest(corpus_dir, out_csv)
            self.assertTrue(summary["valid"])
            self.assertTrue(summary["contract_complete"])
            self.assertEqual(summary["heldout_speakers"], 8)
            self.assertEqual(summary["heldout_utterances"], 480)
            self.assertEqual(summary["num_words"], 20)
            self.assertEqual(list(root.glob(".*tmp*")), [])

            items = bench_00c.load_manifest_csv(out_csv)
            contract = bench_00c.validate_manifest_contract(items, bench_00c.BenchConfig())
            self.assertEqual(contract["speaker_leakage_count"], 0)
            self.assertEqual(contract["heldout_speakers"], 8)
            self.assertEqual(contract["heldout_utterances"], 480)

            # Verify CLI --verify-only also passes.
            self.assertEqual(packer_00c.main(["--verify-only", str(out_csv)]), 0)

    def test_rejects_speaker_overlap_between_train_and_heldout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_dir = root / "corpus"
            _build_valid_full_corpus(corpus_dir)
            _write_unique_wav_16k(corpus_dir / "heldout" / "trn_spk_00" / "da" / "leak.wav", 99999)
            out_csv = root / "manifest.csv"
            with self.assertRaises(ValueError):
                packer_00c.pack_manifest(corpus_dir, out_csv)
            self.assertFalse(out_csv.exists())
            self.assertEqual(list(root.glob(".*tmp*")), [])

    def test_rejects_duplicate_pcm_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_dir = root / "corpus"
            _write_unique_wav_16k(corpus_dir / "train" / "s1" / "da" / "u0.wav", 42)
            _write_unique_wav_16k(corpus_dir / "heldout" / "s2" / "da" / "u0.wav", 42)
            with self.assertRaises(ValueError):
                packer_00c.scan_corpus_directory(corpus_dir, root)

    def test_rejects_wrong_wav_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_sr = root / "corpus" / "sr24k.wav"
            _write_unique_wav_16k(bad_sr, 1, sample_rate=24000)
            with self.assertRaises(ValueError):
                packer_00c.validate_wav_16k_mono_pcm16(bad_sr, root)

            bad_ch = root / "corpus" / "stereo.wav"
            _write_unique_wav_16k(bad_ch, 2, channels=2)
            with self.assertRaises(ValueError):
                packer_00c.validate_wav_16k_mono_pcm16(bad_ch, root)

            bad_sw = root / "corpus" / "pcm8.wav"
            _write_unique_wav_16k(bad_sw, 3, sampwidth=1)
            with self.assertRaises(ValueError):
                packer_00c.validate_wav_16k_mono_pcm16(bad_sw, root)

    def test_atomic_write_preserves_existing_and_cleans_tmp_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_csv = root / "manifest.csv"
            sentinel = "utt_id,word_id,speaker_id,split,source_mode,wav_path,start_ms,end_ms\n"
            out_csv.write_text(sentinel, encoding="utf-8")

            fake_records = [
                packer_00c.UtteranceRecord("u1", "da", "s_trn", "train", "isolated_word", "missing1.wav", "a" * 64),
                packer_00c.UtteranceRecord("u2", "da", "s_hld", "heldout", "isolated_word", "missing2.wav", "b" * 64),
            ]
            with self.assertRaises(Exception):
                packer_00c.write_manifest_csv_atomic_verified(
                    fake_records,
                    out_csv,
                    min_heldout_speakers=1,
                    min_heldout_utterances=1,
                    min_per_speaker=1,
                    min_per_word=1,
                    min_words=1,
                )
            self.assertEqual(out_csv.read_text(encoding="utf-8"), sentinel)
            self.assertEqual(list(root.glob(".*tmp*")), [])

    def test_forced_aligned_slice_populates_bounds_and_passes_bench_loader(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            corpus = root / "corpus"
            _build_valid_full_corpus(corpus)
            out_csv = root / "manifest_mswc.csv"
            rc = packer_00c.main([
                "--input-dir", str(corpus),
                "--output", str(out_csv),
                "--source-kind", "forced_aligned_slice",
                "--min-heldout-speakers", "2",
                "--min-heldout-utterances", "4",
                "--min-per-speaker", "2",
                "--min-per-word", "2",
                "--min-words", "2",
            ])
            self.assertEqual(rc, 0)
            items = bench_00c.load_manifest_csv(out_csv)
            self.assertGreater(len(items), 0)
            for it in items:
                self.assertEqual(it.source_mode, "forced_aligned_slice")
                self.assertIsNotNone(it.start_ms)
                self.assertIsNotNone(it.end_ms)
                self.assertGreaterEqual(it.start_ms, 0.0)
                self.assertGreater(it.end_ms, it.start_ms)
                wav_samples = bench_00c.read_wav_pcm16_mono(root / it.wav_path, start_ms=it.start_ms, end_ms=it.end_ms)
                self.assertGreater(len(wav_samples), 0)

    def test_forced_aligned_slice_with_custom_slices_csv_and_oob_reject(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            corpus = root / "corpus"
            _build_valid_full_corpus(corpus)
            first_wav = sorted(corpus.rglob("*.wav"))[0]
            rel_wav = first_wav.relative_to(root).as_posix()
            slices_ok = root / "slices_ok.csv"
            slices_ok.write_text(f"wav_path,start_ms,end_ms\n{rel_wav},10.0,35.0\n", encoding="utf-8")
            out_csv = root / "manifest_slices.csv"
            summary = packer_00c.pack_manifest(
                corpus,
                out_csv,
                min_heldout_speakers=2,
                min_heldout_utterances=4,
                min_per_speaker=2,
                min_per_word=2,
                min_words=2,
                source_kind="forced_aligned_slice",
                slices_csv=slices_ok,
            )
            self.assertGreater(summary["total_utterances"], 0)
            items = {it.wav_path: it for it in bench_00c.load_manifest_csv(out_csv)}
            self.assertAlmostEqual(items[rel_wav].start_ms, 10.0, places=3)
            self.assertAlmostEqual(items[rel_wav].end_ms, 35.0, places=3)

            slices_oob = root / "slices_oob.csv"
            slices_oob.write_text(f"wav_path,start_ms,end_ms\n{rel_wav},10.0,99999.0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                packer_00c.pack_manifest(
                    corpus,
                    root / "manifest_bad.csv",
                    min_heldout_speakers=2,
                    min_heldout_utterances=4,
                    min_per_speaker=2,
                    min_per_word=2,
                    min_words=2,
                    source_kind="forced_aligned_slice",
                    slices_csv=slices_oob,
                )

    def test_rejects_zero_sample_slice_and_verify_only_oob_slice(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            corpus = root / "corpus"
            _build_valid_full_corpus(corpus)
            first_wav = sorted(corpus.rglob("*.wav"))[0]
            rel_wav = first_wav.relative_to(root).as_posix()

            # Zero-sample slice (10.000 to 10.005 ms at 16 kHz -> both round to frame 160).
            slices_empty = root / "slices_empty.csv"
            slices_empty.write_text(f"wav_path,start_ms,end_ms\n{rel_wav},10.000,10.005\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                packer_00c.pack_manifest(
                    corpus,
                    root / "manifest_empty_slice.csv",
                    min_heldout_speakers=2,
                    min_heldout_utterances=4,
                    min_per_speaker=2,
                    min_per_word=2,
                    min_words=2,
                    source_kind="forced_aligned_slice",
                    slices_csv=slices_empty,
                )

            # Valid manifest, then tamper one row with OOB end_ms and confirm --verify-only rejects it.
            out_csv = root / "manifest_valid.csv"
            packer_00c.pack_manifest(corpus, out_csv, source_kind="forced_aligned_slice")
            lines = out_csv.read_text(encoding="utf-8").splitlines()
            parts = lines[1].split(",")
            parts[-1] = "9999.000"
            lines[1] = ",".join(parts)
            tampered_csv = root / "manifest_tampered.csv"
            tampered_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                packer_00c.validate_manifest_csv_file(tampered_csv)

    def test_mixed_relative_and_absolute_paths_in_pack_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            corpus = root / "corpus"
            _build_valid_full_corpus(corpus)
            out_csv = root / "manifest_mixed.csv"
            prev_cwd = os.getcwd()
            try:
                os.chdir(str(root))
                summary = packer_00c.pack_manifest(Path("corpus"), out_csv.resolve())
                self.assertTrue(summary["valid"])
                self.assertEqual(summary["heldout_utterances"], 480)
            finally:
                os.chdir(prev_cwd)

    def test_rejects_slices_csv_with_isolated_word_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            corpus = root / "corpus"
            _build_valid_full_corpus(corpus)
            first_wav = sorted(corpus.rglob("*.wav"))[0]
            rel_wav = first_wav.relative_to(root).as_posix()
            slices_csv = root / "slices.csv"
            slices_csv.write_text(f"wav_path,start_ms,end_ms\n{rel_wav},5.0,30.0\n", encoding="utf-8")

            with self.assertRaises(ValueError):
                packer_00c.pack_manifest(
                    corpus,
                    root / "manifest_iso.csv",
                    source_kind="isolated_word",
                    slices_csv=slices_csv,
                )
            with self.assertRaises(SystemExit) as cm:
                packer_00c.main([
                    "--input-dir", str(corpus),
                    "--output", str(root / "manifest_iso2.csv"),
                    "--source-kind", "isolated_word",
                    "--slices-csv", str(slices_csv),
                ])
            self.assertNotEqual(cm.exception.code, 0)

    def test_rejects_duplicate_and_unmatched_keys_in_slices_csv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            corpus = root / "corpus"
            _build_valid_full_corpus(corpus)
            first_wav = sorted(corpus.rglob("*.wav"))[0]
            rel_wav = first_wav.relative_to(root).as_posix()

            slices_dup = root / "slices_dup.csv"
            slices_dup.write_text(
                f"wav_path,start_ms,end_ms\n{rel_wav},5.0,20.0\n{rel_wav},10.0,30.0\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                packer_00c.pack_manifest(
                    corpus,
                    root / "manifest_dup.csv",
                    source_kind="forced_aligned_slice",
                    slices_csv=slices_dup,
                )

            slices_unmatched = root / "slices_unmatched.csv"
            slices_unmatched.write_text(
                f"wav_path,start_ms,end_ms\n{rel_wav},5.0,20.0\ncorpus/train/ghost/da/missing.wav,5.0,20.0\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                packer_00c.pack_manifest(
                    corpus,
                    root / "manifest_unmatched.csv",
                    source_kind="forced_aligned_slice",
                    slices_csv=slices_unmatched,
                )

    def test_rejects_symlink_subdirectory_in_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            corpus = root / "corpus"
            _build_valid_full_corpus(corpus)
            ext_dir = root / "external_dir"
            ext_dir.mkdir()
            _write_unique_wav_16k(ext_dir / "u9.wav", 88888)
            os.symlink(str(ext_dir), str(corpus / "train" / "trn_spk_00" / "symlink_word"))
            with self.assertRaises(ValueError):
                packer_00c.pack_manifest(corpus, root / "manifest_sym.csv")

    def test_verify_only_enforces_min_heldout_speakers_and_min_words(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            corpus = root / "corpus"
            _build_valid_full_corpus(corpus)
            out_csv = root / "manifest.csv"
            packer_00c.pack_manifest(corpus, out_csv)
            with self.assertRaises(ValueError):
                packer_00c.validate_manifest_csv_file(out_csv, min_heldout_speakers=99)
            with self.assertRaises(ValueError):
                packer_00c.validate_manifest_csv_file(out_csv, min_words=99)


if __name__ == "__main__":
    unittest.main()
