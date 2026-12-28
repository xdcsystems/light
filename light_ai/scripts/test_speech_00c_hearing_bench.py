#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for the PR-SPEECH-00c Experiment C hearing benchmark."""

from __future__ import annotations

import io
import json
import os
import math
import random
import stat
import struct
import sys
import tempfile
import tracemalloc
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Sequence
from unittest.mock import MagicMock, patch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import speech_00c_hearing_bench as bench  # noqa: E402


def _write_pcm16_wav(path: Path, sample_rate: int, freq_hz: float, duration_sec: float = 0.25) -> None:
    """Writes a deterministic 16-bit mono PCM WAV file."""
    n_samples = max(1, int(sample_rate * duration_sec))
    frames = bytearray()
    for i in range(n_samples):
        val = int(12000.0 * math.sin(2.0 * math.pi * freq_hz * float(i) / float(sample_rate)))
        frames.extend(struct.pack("<h", val))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))


def _make_manifest_items(
    n_words: int = 20,
    n_train_speakers: int = 2,
    n_heldout_speakers: int = 8,
    heldout_repeats: int = 3,
) -> List[bench.UtteranceItem]:
    """Creates a synthetic manifest meeting (or violating) Entry 104 contract minimums."""
    words = [bench.DEFAULT_RUSSIAN_20_WORDS[i] for i in range(n_words)]
    items: List[bench.UtteranceItem] = []
    for spk_i in range(n_train_speakers):
        for w_i, word in enumerate(words):
            uid = f"tr_{spk_i}_{w_i}"
            items.append(bench.UtteranceItem(uid, word, f"spk_tr_{spk_i}", "train", "isolated_word", f"{uid}.wav"))
    for spk_i in range(n_heldout_speakers):
        for rep in range(heldout_repeats):
            for w_i, word in enumerate(words):
                uid = f"ho_{spk_i}_{rep}_{w_i}"
                items.append(
                    bench.UtteranceItem(uid, word, f"spk_ho_{spk_i}", "heldout", "isolated_word", f"{uid}.wav")
                )
    return items


def _make_disjoint_sdr_by_seed(
    items: Sequence[bench.UtteranceItem],
    seeds: Sequence[int],
    accuracy_mode: str = "perfect",
    bad_speaker: str = "",
) -> Dict[int, Dict[str, List[List[float]]]]:
    """Builds 256-bit k=24 binary SDR frame sequences for controlled threshold tests."""
    words = sorted({it.word_id for it in items})
    word_to_idx = {w: i for i, w in enumerate(words)}
    out: Dict[int, Dict[str, List[List[float]]]] = {}
    for seed in seeds:
        per_utt: Dict[str, List[List[float]]] = {}
        for idx, it in enumerate(items):
            w_idx = word_to_idx[it.word_id]
            target_idx = w_idx
            if it.split == "heldout":
                if accuracy_mode == "kill":
                    target_idx = (w_idx + 1 + (idx % max(1, len(words) - 1))) % len(words)
                elif accuracy_mode == "borderline_top1":
                    # ~60% correct (12/20 words correct -> between 0.40 and 0.75)
                    if (w_idx % 5) in (0, 1):
                        target_idx = (w_idx + 1) % len(words)
                elif accuracy_mode == "bad_speaker" and it.speaker_id == bad_speaker:
                    target_idx = (w_idx + 1) % len(words)
            # 20 disjoint 12-bit blocks + 12-bit second block so k=24 and same-word Jaccard=1.0, diff<=0.10.
            vec = [0.0] * bench.DEFAULT_SDR_DIM
            base = (target_idx * 12) % bench.DEFAULT_SDR_DIM
            for offset in range(12):
                vec[(base + offset) % bench.DEFAULT_SDR_DIM] = 1.0
            if accuracy_mode == "low_gap":
                # Shared 18 bits across all words -> high jaccard_diff, low sdr_gap
                vec = [0.0] * bench.DEFAULT_SDR_DIM
                for bit in range(18):
                    vec[bit] = 1.0
                for offset in range(6):
                    vec[18 + ((target_idx * 6 + offset) % (bench.DEFAULT_SDR_DIM - 18))] = 1.0
            else:
                # 12 unique bits + 12 word-specific hashed bits disjoint from base
                used = {i for i, v in enumerate(vec) if v > 0.5}
                cand = (target_idx * 37 + 120) % bench.DEFAULT_SDR_DIM
                added = 0
                while added < 12:
                    if cand not in used:
                        vec[cand] = 1.0
                        used.add(cand)
                        added += 1
                    cand = (cand + 7) % bench.DEFAULT_SDR_DIM
            per_utt[it.utt_id] = [vec, list(vec), list(vec)]
        out[seed] = per_utt
    return out


class Speech00cHearingBenchTests(unittest.TestCase):
    """Covers Entry 104 Section V requirements for Experiment C."""

    def test_entry096_threshold_constants_and_registry(self) -> None:
        self.assertAlmostEqual(bench.PASS_TOP1_MIN, 0.75)
        self.assertAlmostEqual(bench.PASS_SDR_GAP_MIN, 0.40)
        self.assertAlmostEqual(bench.PASS_JACCARD_SAME_MIN, 0.50)
        self.assertAlmostEqual(bench.PASS_JACCARD_DIFF_MAX, 0.15)
        self.assertAlmostEqual(bench.KILL_TOP1_MAX, 0.40)
        self.assertAlmostEqual(bench.PASS_MIN_SPEAKER_ACC, 0.40)
        self.assertAlmostEqual(bench.MAX_SHUFFLED_LABEL_TOP1, 0.10)
        self.assertEqual(len(bench.BenchConfig().seeds), 3)
        self.assertEqual(bench.DEFAULT_MIN_HELDOUT_UTTERANCES, 400)
        self.assertEqual(bench.DEFAULT_SAMPLE_RATE, 16000)

        # Renamed sdr_current -> sdr_mel_baseline; SSL decisive 256/24 rows vs float reference rows.
        self.assertNotIn("sdr_current", bench.ENCODER_REGISTRY)
        self.assertIn("sdr_mel_baseline", bench.ENCODER_REGISTRY)
        self.assertIn("NOT the C++", bench.ENCODER_REGISTRY["sdr_mel_baseline"].license_note)
        self.assertTrue(bench.ENCODER_REGISTRY["distilhubert_sdr256"].decisive_row)
        self.assertTrue(bench.ENCODER_REGISTRY["distilhubert_sdr256"].is_binary_sdr)
        self.assertFalse(bench.ENCODER_REGISTRY["mhubert_147_sdr256"].decisive_row)
        self.assertTrue(bench.ENCODER_REGISTRY["mhubert_147_sdr256"].reference_only)
        self.assertTrue(bench.ENCODER_REGISTRY["mhubert_147_sdr256"].is_binary_sdr)
        self.assertFalse(bench.ENCODER_REGISTRY["distilhubert_float"].decisive_row)
        self.assertTrue(bench.ENCODER_REGISTRY["distilhubert_float"].reference_only)
        self.assertFalse(bench.ENCODER_REGISTRY["mhubert_147_float"].decisive_row)
        self.assertTrue(bench.ENCODER_REGISTRY["mhubert_147_float"].reference_only)

    def test_verdict_pass_borderline_kill_and_speaker_min(self) -> None:
        cfg = bench.BenchConfig()
        items = _make_manifest_items(n_words=20, n_train_speakers=2, n_heldout_speakers=8, heldout_repeats=3)
        stats = bench.validate_manifest_contract(items, cfg)

        # 1. PASS
        sdr_pass = _make_disjoint_sdr_by_seed(items, cfg.seeds, accuracy_mode="perfect")
        res_pass = bench.evaluate_encoder_multiseed("sdr_improved", items, sdr_pass, cfg, stats)
        self.assertEqual(res_pass["verdict"], "PASS")
        self.assertGreaterEqual(res_pass["top1_accuracy_mean"], 0.75)
        self.assertGreaterEqual(res_pass["sdr_gap_mean"], 0.40)
        self.assertGreaterEqual(res_pass["jaccard_same_mean"], 0.50)
        self.assertLessEqual(res_pass["jaccard_diff_mean"], 0.15)
        self.assertLessEqual(res_pass["shuffled_labels_top1_max"], 0.10)
        self.assertIn("shuffled_frames_top1_mean", res_pass)
        self.assertEqual(len(res_pass["per_seed"]), 3)

        # 2. BORDERLINE (top1 = 0.60, between 0.40 and 0.75)
        sdr_mid = _make_disjoint_sdr_by_seed(items, cfg.seeds, accuracy_mode="borderline_top1")
        res_mid = bench.evaluate_encoder_multiseed("sdr_improved", items, sdr_mid, cfg, stats)
        self.assertEqual(res_mid["verdict"], "FAIL")

        # 3. BORDERLINE (low SDR gap / high jaccard_diff despite high top1)
        sdr_low_gap = _make_disjoint_sdr_by_seed(items, cfg.seeds, accuracy_mode="low_gap")
        res_low_gap = bench.evaluate_encoder_multiseed("sdr_improved", items, sdr_low_gap, cfg, stats)
        self.assertEqual(res_low_gap["verdict"], "FAIL")

        # 4. BORDERLINE (one held-out speaker below 0.40 speaker_min)
        sdr_bad_spk = _make_disjoint_sdr_by_seed(
            items, cfg.seeds, accuracy_mode="bad_speaker", bad_speaker="spk_ho_0"
        )
        res_bad_spk = bench.evaluate_encoder_multiseed("sdr_improved", items, sdr_bad_spk, cfg, stats)
        self.assertEqual(res_bad_spk["verdict"], "FAIL")
        self.assertLess(res_bad_spk["speaker_accuracy_min"], 0.40)

        # 5. KILL (< 0.40)
        sdr_kill = _make_disjoint_sdr_by_seed(items, cfg.seeds, accuracy_mode="kill")
        res_kill = bench.evaluate_encoder_multiseed("sdr_improved", items, sdr_kill, cfg, stats)
        self.assertEqual(res_kill["verdict"], "KILL")
        self.assertLess(res_kill["top1_accuracy_mean"], 0.40)

    def test_shuffled_labels_above_10pct_forces_invalid(self) -> None:
        # With only 2 words, random shuffled-label accuracy is ~50% (> 10%) -> MUST trigger INVALID.
        cfg = bench.BenchConfig(
            min_words=2,
            min_heldout_speakers=2,
            min_heldout_utterances=20,
            min_utterances_per_speaker=10,
            seeds=(11, 23, 37),
        )
        items = _make_manifest_items(n_words=2, n_train_speakers=1, n_heldout_speakers=2, heldout_repeats=5)
        stats = bench.validate_manifest_contract(items, cfg)
        sdr = _make_disjoint_sdr_by_seed(items, cfg.seeds, accuracy_mode="perfect")
        res = bench.evaluate_encoder_multiseed("sdr_improved", items, sdr, cfg, stats)
        self.assertEqual(res["verdict"], "INVALID")
        self.assertGreater(res["shuffled_labels_top1_max"], 0.10)

    def test_contract_incomplete_when_under_400_heldout_utterances(self) -> None:
        cfg = bench.BenchConfig()
        # 8 speakers x 20 words x 1 repeat = 160 held-out utterances (< 400)
        items = _make_manifest_items(n_words=20, n_train_speakers=2, n_heldout_speakers=8, heldout_repeats=1)
        stats = bench.validate_manifest_contract(items, cfg)
        sdr = _make_disjoint_sdr_by_seed(items, cfg.seeds, accuracy_mode="perfect")
        res = bench.evaluate_encoder_multiseed("sdr_improved", items, sdr, cfg, stats)
        self.assertEqual(res["verdict"], "INCOMPLETE")
        self.assertTrue(any("heldout_utterances" in r for r in res["incomplete_reasons"]))

    def test_ssl_sdr256_projection_and_provenance_in_run_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = bench.BenchConfig(
                min_words=20,
                min_heldout_speakers=8,
                min_heldout_utterances=400,
                min_utterances_per_speaker=10,
                seeds=(11, 23, 37),
            )
            items = _make_manifest_items(n_words=20, n_train_speakers=2, n_heldout_speakers=8, heldout_repeats=3)
            manifest_path = root / "manifest.csv"
            lines = ["utt_id,word_id,speaker_id,split,source_mode,wav_path"]
            ssl_payload: Dict[str, object] = {
                "_meta": {
                    "model_rev": "rev-abc123",
                    "layer_idx": 6,
                    "sample_rate_hz": 16000,
                }
            }
            words = sorted({it.word_id for it in items})
            word_to_idx = {w: i for i, w in enumerate(words)}
            for it in items:
                lines.append(f"{it.utt_id},{it.word_id},{it.speaker_id},{it.split},{it.source_mode},{it.wav_path}")
                # 32-dim clean float SSL frames (1-hot-like per word so both sdr256 and float pass cleanly)
                w_idx = word_to_idx[it.word_id]
                frame = [0.0] * 32
                frame[w_idx % 32] = 5.0
                frame[(w_idx + 11) % 32] = 3.0
                ssl_payload[it.utt_id] = [frame, list(frame), list(frame)]
            manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            ssl_dir = root / "ssl"
            ssl_dir.mkdir()
            ssl_file = ssl_dir / "distilhubert.json"
            ssl_file.write_text(json.dumps(ssl_payload), encoding="utf-8")

            # Verify direct projection produces exact 256-bit k=24 binary SDR
            sample_frames = ssl_payload["tr_0_0"]
            assert isinstance(sample_frames, list)
            projected = bench.project_frames_to_sdr256(sample_frames, seed=11)
            self.assertEqual(len(projected), 3)
            self.assertEqual(len(projected[0]), 256)
            self.assertEqual(sum(1 for v in projected[0] if v > 0.5), 24)

            report = bench.run_benchmark(
                manifest_path=manifest_path,
                encoders=["distilhubert_sdr256", "distilhubert_float"],
                cfg=cfg,
                ssl_features_dir=ssl_dir,
            )
            self.assertEqual(report["manifest_sha256"], bench.sha256_file(manifest_path))
            self.assertEqual(report["sample_rate_hz"], 16000)
            self.assertEqual(
                report["ssl_feature_files"]["distilhubert.json"]["sha256"],
                bench.sha256_file(ssl_file),
            )
            self.assertEqual(report["ssl_feature_files"]["distilhubert.json"]["model_rev"], "rev-abc123")
            self.assertEqual(report["ssl_feature_files"]["distilhubert.json"]["layer_idx"], 6)

            by_enc = {r["encoder"]: r for r in report["results"]}
            self.assertEqual(by_enc["distilhubert_float"]["decisive_row"], False)
            self.assertEqual(by_enc["distilhubert_sdr256"]["decisive_row"], True)
            self.assertEqual(by_enc["distilhubert_sdr256"]["verdict"], "PASS")
            # Partial encoder subset must fail-closed to INCOMPLETE at experiment level.
            self.assertEqual(report["experiment_verdict"], "INCOMPLETE")
            self.assertIn("sdr_mel_baseline", report["missing_encoders"])

    def test_sample_rate_and_security_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_wav = root / "bad_48k.wav"
            _write_pcm16_wav(bad_wav, sample_rate=48000, freq_hz=440.0)
            with self.assertRaises(ValueError):
                bench.read_wav_pcm16_mono(bad_wav, required_sample_rate_hz=16000)

            good_wav = root / "ok_16k.wav"
            _write_pcm16_wav(good_wav, sample_rate=16000, freq_hz=440.0)
            samples, sr = bench.read_wav_pcm16_mono(good_wav, required_sample_rate_hz=16000)
            self.assertEqual(sr, 16000)
            self.assertGreater(len(samples), 1000)

            # SSL _meta with sample_rate_hz != 16000 must fail
            bad_ssl = root / "bad_sr.json"
            bad_ssl.write_text(
                json.dumps({"_meta": {"sample_rate_hz": 48000}, "u1": [[1.0, 2.0]]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                bench.load_precomputed_ssl_features(bad_ssl)

            # Duplicate JSON keys must fail
            dup_ssl = root / "dup.json"
            dup_ssl.write_text('{"u1": [[1.0]], "u1": [[2.0]]}', encoding="utf-8")
            with self.assertRaises(ValueError):
                bench.load_precomputed_ssl_features(dup_ssl)

            # Path traversal in wav_path must fail
            with self.assertRaises(ValueError):
                bench._validate_relative_wav_path_syntax("../escape.wav")

    def test_verify_dataset_coverage_helper(self) -> None:
        full_items = _make_manifest_items(n_words=20, n_train_speakers=2, n_heldout_speakers=8, heldout_repeats=3)
        cov_ok = bench.verify_dataset_coverage(full_items)
        self.assertTrue(cov_ok["meets_entry104_minimums"])
        self.assertEqual(cov_ok["missing_target_words"], [])

        partial_items = _make_manifest_items(n_words=5, n_train_speakers=1, n_heldout_speakers=2, heldout_repeats=1)
        cov_bad = bench.verify_dataset_coverage(partial_items)
        self.assertFalse(cov_bad["meets_entry104_minimums"])
        self.assertEqual(len(cov_bad["missing_target_words"]), 15)

    def test_cli_real_path_self_check_passes(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = bench.main(["--self-check"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["passed"])
        self.assertEqual(payload["positive_verdict"], "PASS")
        self.assertEqual(payload["negative_verdict"], "KILL")
        self.assertEqual(payload["mel_baseline_positive_verdict"], "PASS")
        self.assertEqual(payload["mel_baseline_negative_verdict"], "KILL")
        self.assertEqual(payload["ssl_positive_verdict"], "PASS")
        self.assertEqual(payload["ssl_negative_verdict"], "KILL")
        self.assertGreaterEqual(payload["ssl_channel_offset_sigma"], 20.0)

    def test_c1_binary_sdr_top1_and_c2_ssl_train_centering_and_c5_missing_meta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = bench.BenchConfig(
                min_words=20,
                min_heldout_speakers=8,
                min_heldout_utterances=400,
                min_utterances_per_speaker=20,
                min_heldout_utterances_per_word=8,
                seeds=(11, 23, 37),
            )
            items = _make_manifest_items(n_words=20, n_train_speakers=2, n_heldout_speakers=8, heldout_repeats=3)
            manifest_path = root / "manifest.csv"
            lines = ["utt_id,word_id,speaker_id,split,source_mode,wav_path"]
            # Build SSL frames with large sigma=20 constant channel offset.
            rng = random.Random(12345)
            offset = [rng.gauss(0.0, 20.0) for _ in range(32)]
            words = sorted({it.word_id for it in items})
            word_to_idx = {w: i for i, w in enumerate(words)}
            ssl_with_meta: Dict[str, object] = {
                "_meta": {"model_rev": "rev-c2", "layer_idx": 6, "sample_rate_hz": 16000}
            }
            ssl_no_meta: Dict[str, object] = {}
            for idx, it in enumerate(items):
                lines.append(f"{it.utt_id},{it.word_id},{it.speaker_id},{it.split},{it.source_mode},{it.wav_path}")
                frames = bench._synth_ssl_frames(word_to_idx[it.word_id], 5000 + idx, offset, noise_only=False, dim=32)
                ssl_with_meta[it.utt_id] = frames
                ssl_no_meta[it.utt_id] = frames
            manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            ssl_dir = root / "ssl"
            ssl_dir.mkdir()
            (ssl_dir / "distilhubert.json").write_text(json.dumps(ssl_with_meta), encoding="utf-8")

            # C2: with train-only centering, sigma=20 offset still yields PASS on binary 256/24 SDR.
            report = bench.run_benchmark(
                manifest_path=manifest_path,
                encoders=["distilhubert_sdr256"],
                cfg=cfg,
                ssl_features_dir=ssl_dir,
            )
            self.assertEqual(report["channel_standardization"], "train_only_zscore")
            self.assertAlmostEqual(report["rel_std_floor"], bench.DEFAULT_REL_STD_FLOOR)
            self.assertAlmostEqual(report["min_std"], bench.DEFAULT_MIN_STD)
            # C4: dataset_coverage populated by run_benchmark
            self.assertIn("dataset_coverage", report)
            self.assertTrue(report["dataset_coverage"]["meets_entry104_minimums"])
            self.assertEqual(report["dataset_coverage"]["min_heldout_utterances_per_word"], 24)
            # C6: mhubert_147_sdr256 is NOT in missing_encoders
            self.assertNotIn("mhubert_147_sdr256", report["missing_encoders"])

            row = report["results"][0]
            self.assertEqual(row["verdict"], "PASS")
            self.assertGreaterEqual(row["top1_accuracy_mean"], 0.90)
            self.assertLessEqual(row["jaccard_diff_mean"], 0.15)
            self.assertIn("float_pool_ref_top1_mean", row)

            # C5: missing _meta on decisive SSL row forces INCOMPLETE
            (ssl_dir / "distilhubert.json").write_text(json.dumps(ssl_no_meta), encoding="utf-8")
            report_no_meta = bench.run_benchmark(
                manifest_path=manifest_path,
                encoders=["distilhubert_sdr256"],
                cfg=cfg,
                ssl_features_dir=ssl_dir,
            )
            self.assertEqual(report_no_meta["results"][0]["verdict"], "INCOMPLETE")
            self.assertEqual(report_no_meta["experiment_verdict"], "INCOMPLETE")



    def test_entry106_c1_near_constant_train_channel_std_floor(self) -> None:
        """Entry 106 C1: near-constant train channels must not blow up held-out z-scores."""
        items = [
            bench.UtteranceItem("u0", "w0", "s0", "train", "real", "u0.wav"),
            bench.UtteranceItem("u1", "w1", "s1", "train", "real", "u1.wav"),
        ]
        # Channels 0..2 have std ~ 1.0, channel 3 is nearly constant on train (1e-5 jitter)
        train_utts = {
            "u0": [[0.0, 1.0, -1.0, 5.0], [2.0, -1.0, 1.0, 5.00001]],
            "u1": [[0.0, 1.0, -1.0, 5.0], [2.0, -1.0, 1.0, 4.99999]],
        }
        mean, std = bench.fit_train_channel_stats(items, train_utts)
        self.assertEqual(len(mean), 4)
        self.assertEqual(len(std), 4)
        # With rel_std_floor=0.05 and median_std ~ 1.0, std[3] >= 0.05 (not 1e-5!)
        self.assertGreaterEqual(std[3], 0.045)
        # Held-out utterance with 0.02 shift on channel 3 stays bounded after standardization
        standardized = bench.apply_channel_standardization([[1.0, 0.0, 0.0, 5.02]], mean, std)
        self.assertLess(abs(standardized[0][3]), 1.0)

    def test_entry106_c2_thirds_sdr_shuffled_frames_and_whole_na(self) -> None:
        """Entry 106 C2: decisive whole-utterance SDR marks shuffled_frames N/A; thirds SDR runs shuffled_frames."""
        cfg = bench.BenchConfig(
            seeds=(101, 102, 103),
            min_heldout_speakers=2,
            min_heldout_utterances=4,
            min_utterances_per_speaker=2,
            min_heldout_utterances_per_word=2,
            min_words=2,
        )
        items = _make_manifest_items(n_words=2, n_train_speakers=2, n_heldout_speakers=2, heldout_repeats=2)
        seg0 = [2.0 if j < 24 else 0.0 for j in range(256)]
        seg1 = [2.0 if 80 <= j < 104 else 0.0 for j in range(256)]
        seg2 = [2.0 if 160 <= j < 184 else 0.0 for j in range(256)]
        first_word = sorted({it.word_id for it in items})[0]
        utts: Dict[str, List[List[float]]] = {}
        for it in items:
            if it.word_id == first_word:
                utts[it.utt_id] = [seg0] * 4 + [seg1] * 4 + [seg2] * 4
            else:
                utts[it.utt_id] = [seg2] * 4 + [seg1] * 4 + [seg0] * 4
        stats = bench.validate_manifest_contract(items, cfg)
        row = bench.evaluate_encoder_multiseed(
            encoder_name="distilhubert_sdr256",
            items=items,
            frames_by_seed={sd: utts for sd in cfg.seeds},
            cfg=cfg,
            manifest_stats=stats,
        )
        # Whole-utterance decisive SDR is order-invariant -> shuffled_frames is N/A (None)
        self.assertIsNone(row["shuffled_frames_top1_mean"])
        self.assertIn("N/A", str(row.get("shuffled_frames_note", "")))
        # Thirds SDR reference row is populated and sensitive to frame shuffling
        self.assertIsNotNone(row["sdr_thirds_ref_top1_mean"])
        self.assertIsNotNone(row["sdr_thirds_ref_shuffled_frames_top1_mean"])
        self.assertAlmostEqual(row["sdr_thirds_ref_top1_mean"], 1.0, places=6)
        self.assertLess(row["sdr_thirds_ref_shuffled_frames_top1_mean"], 0.90)

    def test_entry106_c3_self_check_negative_controls_strict_kill(self) -> None:
        """Entry 106 C3, Entry 109 NB-1: every positive control must be PASS and every negative one exactly KILL."""
        real_eval = bench.evaluate_encoder_multiseed
        real_results: List[Dict[str, Any]] = []

        def _record(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            real_results.append(real_eval(*args, **kwargs))
            return real_results[-1]

        with patch.object(bench, "evaluate_encoder_multiseed", side_effect=_record):
            res = bench.run_positive_negative_self_check(bench.BenchConfig())
        self.assertTrue(res["passed"])
        self.assertEqual(res["negative_verdict"], "KILL")
        self.assertEqual(res["mel_baseline_negative_verdict"], "KILL")
        self.assertEqual(res["ssl_negative_verdict"], "KILL")
        self.assertEqual([r["verdict"] for r in real_results], ["PASS", "KILL"] * 3)

        def _passed_with(results: List[Dict[str, Any]]) -> bool:
            # Nothing is synthesized, encoded or scored again: the recorded results are judged.
            with patch.object(bench, "evaluate_encoder_multiseed", side_effect=results), patch.multiple(
                bench,
                _synth_formant_frames=lambda *_a, **_k: [],
                _synth_ssl_frames=lambda *_a, **_k: [],
                fit_train_channel_stats=lambda *_a, **_k: ([], []),
                project_frames_to_sdr256=lambda *_a, **_k: [],
                BuiltinSdrImprovedEncoder=MagicMock(),
                BuiltinSdrMelBaselineEncoder=MagicMock(),
            ):
                return bool(bench.run_positive_negative_self_check(bench.BenchConfig())["passed"])

        self.assertTrue(_passed_with(real_results))
        for idx, res_i in enumerate(real_results):
            for bad_verdict in {"PASS", "KILL", "FAIL", "INVALID", "INCOMPLETE"} - {res_i["verdict"]}:
                with self.subTest(idx=idx, bad_verdict=bad_verdict):
                    changed = list(real_results)
                    changed[idx] = {**res_i, "verdict": bad_verdict}
                    self.assertFalse(_passed_with(changed))

    def test_entry106_c4_default_run_skips_missing_optional_mhubert(self) -> None:
        """Entry 106 C4: default encoder list skips missing optional mhubert_147.json without failing."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = bench.BenchConfig(seeds=(55, 56, 57))
            items = _make_manifest_items(n_words=20, n_train_speakers=2, n_heldout_speakers=8, heldout_repeats=3)
            manifest_path = root / "manifest.csv"
            lines = ["utt_id,word_id,speaker_id,split,source_mode,wav_path"]
            ssl_meta: Dict[str, object] = {
                "_meta": {"model_rev": "rev-c4", "layer_idx": 6, "sample_rate_hz": 16000}
            }
            words = sorted({it.word_id for it in items})
            w2i = {w: i for i, w in enumerate(words)}
            for idx, it in enumerate(items):
                lines.append(f"{it.utt_id},{it.word_id},{it.speaker_id},{it.split},{it.source_mode},{it.wav_path}")
                ssl_meta[it.utt_id] = bench._synth_ssl_frames(w2i[it.word_id], 7000 + idx, [0.0] * 16, False, 16)
            manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            ssl_dir = root / "ssl"
            ssl_dir.mkdir()
            (ssl_dir / "distilhubert.json").write_text(json.dumps(ssl_meta), encoding="utf-8")
            # Intentionally do NOT create mhubert_147.json
            report = bench.run_benchmark(
                manifest_path=manifest_path,
                encoders=["distilhubert_sdr256", "mhubert_147_sdr256"],
                cfg=cfg,
                ssl_features_dir=ssl_dir,
            )
            by_enc = {r["encoder"]: r for r in report["results"]}
            self.assertEqual(by_enc["distilhubert_sdr256"]["verdict"], "PASS")
            self.assertEqual(by_enc["mhubert_147_sdr256"]["verdict"], "SKIPPED")
            self.assertTrue(by_enc["mhubert_147_sdr256"]["skipped"])
            self.assertIn("mhubert_147.json", by_enc["mhubert_147_sdr256"]["skip_reason"])

    def test_entry109_nb2_default_encoder_order_and_cli_skip_missing_mhubert(self) -> None:
        """Entry 109 NB-2: default ENCODER_ORDER and CLI skip missing mhubert_147_sdr256/float."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = bench.BenchConfig(
                seeds=(55,),
                min_heldout_speakers=2,
                min_heldout_utterances=4,
                min_utterances_per_speaker=2,
                min_heldout_utterances_per_word=2,
                min_words=2,
            )
            items = _make_manifest_items(n_words=2, n_train_speakers=1, n_heldout_speakers=2, heldout_repeats=2)
            manifest_path = root / "manifest.csv"
            lines = ["utt_id,word_id,speaker_id,split,source_mode,wav_path"]
            ssl_meta: Dict[str, object] = {
                "_meta": {"model_rev": "rev-nb2", "layer_idx": 6, "sample_rate_hz": 16000}
            }
            words = sorted({it.word_id for it in items})
            w2i = {w: i for i, w in enumerate(words)}
            for idx, it in enumerate(items):
                _write_pcm16_wav(root / it.wav_path, 16000, 300.0 + 180.0 * w2i[it.word_id], duration_sec=0.12)
                lines.append(f"{it.utt_id},{it.word_id},{it.speaker_id},{it.split},{it.source_mode},{it.wav_path}")
                ssl_meta[it.utt_id] = bench._synth_ssl_frames(w2i[it.word_id], 8000 + idx, [0.0] * 16, False, 16)
            manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            ssl_dir = root / "ssl"
            ssl_dir.mkdir()
            (ssl_dir / "distilhubert.json").write_text(json.dumps(ssl_meta), encoding="utf-8")

            report = bench.run_benchmark(
                manifest_path=manifest_path,
                encoders=list(bench.ENCODER_ORDER),
                cfg=cfg,
                ssl_features_dir=ssl_dir,
            )
            by_enc = {r["encoder"]: r for r in report["results"]}
            self.assertEqual(set(by_enc.keys()), set(bench.ENCODER_ORDER))
            for opt_name in ("mhubert_147_sdr256", "mhubert_147_float"):
                row = by_enc[opt_name]
                self.assertEqual(row["verdict"], "SKIPPED")
                self.assertTrue(row["skipped"])
                self.assertIn("top1_accuracy_mean", row)
                self.assertIsNone(row["top1_accuracy_mean"])
                self.assertTrue(row["incomplete_reasons"])

            # Verify CLI default invocation succeeds with missing optional mHuBERT.
            out_json = root / "cli_report.json"
            buf = io.StringIO()
            with patch.object(bench, "BenchConfig", return_value=cfg), redirect_stdout(buf):
                rc = bench.main([
                    "--manifest", str(manifest_path),
                    "--ssl-features-dir", str(ssl_dir),
                    "--output-json", str(out_json),
                ])
            self.assertEqual(rc, 0)
            cli_rep = json.loads(out_json.read_text(encoding="utf-8"))
            cli_by_enc = {r["encoder"]: r for r in cli_rep["results"]}
            self.assertEqual(cli_by_enc["mhubert_147_sdr256"]["verdict"], "SKIPPED")
            self.assertEqual(cli_by_enc["mhubert_147_float"]["verdict"], "SKIPPED")

    def test_entry109_nb3_corrupted_optional_mhubert_is_skipped(self) -> None:
        """Entry 109 NB-3: corrupted or invalid optional mhubert_147.json emits SKIPPED, never aborts."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = bench.BenchConfig(seeds=(55, 56, 57))
            items = _make_manifest_items(n_words=20, n_train_speakers=2, n_heldout_speakers=8, heldout_repeats=3)
            manifest_path = root / "manifest.csv"
            lines = ["utt_id,word_id,speaker_id,split,source_mode,wav_path"]
            ssl_meta: Dict[str, object] = {
                "_meta": {"model_rev": "rev-nb3", "layer_idx": 6, "sample_rate_hz": 16000}
            }
            words = sorted({it.word_id for it in items})
            w2i = {w: i for i, w in enumerate(words)}
            for idx, it in enumerate(items):
                lines.append(f"{it.utt_id},{it.word_id},{it.speaker_id},{it.split},{it.source_mode},{it.wav_path}")
                ssl_meta[it.utt_id] = bench._synth_ssl_frames(w2i[it.word_id], 9000 + idx, [0.0] * 16, False, 16)
            manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            ssl_dir = root / "ssl"
            ssl_dir.mkdir()
            (ssl_dir / "distilhubert.json").write_text(json.dumps(ssl_meta), encoding="utf-8")

            for label, bad_text in [
                ("invalid_json", "{not valid json"),
                ("bad_sample_rate", json.dumps({"_meta": {"model_rev": "r", "layer_idx": 6, "sample_rate_hz": 48000}})),
            ]:
                with self.subTest(label=label):
                    (ssl_dir / "mhubert_147.json").write_text(bad_text, encoding="utf-8")
                    rep = bench.run_benchmark(
                        manifest_path=manifest_path,
                        encoders=["distilhubert_sdr256", "mhubert_147_sdr256", "mhubert_147_float"],
                        cfg=cfg,
                        ssl_features_dir=ssl_dir,
                    )
                    by_enc = {r["encoder"]: r for r in rep["results"]}
                    self.assertEqual(by_enc["distilhubert_sdr256"]["verdict"], "PASS")
                    for opt_name in ("mhubert_147_sdr256", "mhubert_147_float"):
                        self.assertEqual(by_enc[opt_name]["verdict"], "SKIPPED")
                        self.assertTrue(by_enc[opt_name]["skipped"])
                        self.assertIn("mhubert_147.json", by_enc[opt_name]["skip_reason"])
                        self.assertTrue(by_enc[opt_name]["incomplete_reasons"])

    def test_entry109_nb5_near_zero_median_std_emits_warning(self) -> None:
        """Entry 109 NB-5: all-constant train features warn on stderr and fall back to min_std."""
        items = [
            bench.UtteranceItem("u0", "w0", "s0", "train", "real", "u0.wav"),
            bench.UtteranceItem("u1", "w1", "s1", "train", "real", "u1.wav"),
        ]
        const_utts = {
            "u0": [[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]],
            "u1": [[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]],
        }
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            _, stds = bench.fit_train_channel_stats(items, const_utts)
        self.assertIn("median train channel std is near zero", err_buf.getvalue())
        for sd in stds:
            self.assertAlmostEqual(sd, bench.DEFAULT_MIN_STD)

    def test_entry110_json_pieces_of_any_size_give_the_same_items(self) -> None:
        data = {"_meta": {"layer_idx": 6, "note": 'a, b} \\ " c'}, "u0": [[1.5, -2e-3], [3, 4]], "u1": [[0.25]]}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "f.json"
            for text in (json.dumps(data), json.dumps(data, indent=2) + "\n"):
                path.write_text(text, encoding="utf-8")
                for chunk_chars in range(1, 40):
                    self.assertEqual(dict(bench._iter_top_level_json_items(path, chunk_chars)), data)

    def test_entry110_ssl_loader_keeps_exact_values_in_compact_arrays(self) -> None:
        """The loader returns the same numbers as json.loads() but keeps about 8 bytes per number, not 32."""
        rng = random.Random(110)
        n_utts, n_frames, dim = 6, 40, 256
        src = {f"u{i}": [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(n_frames)] for i in range(n_utts)}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "distilhubert.json"
            meta = {"model_rev": "rev-110", "layer_idx": 6, "sample_rate_hz": 16000}
            path.write_text(json.dumps({**src, "_meta": meta}, indent=1), encoding="utf-8")
            tracemalloc.start()
            try:
                bundle = bench.load_precomputed_ssl_features(path)
                kept_bytes, _ = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
        self.assertTrue(bundle.has_valid_meta)
        self.assertEqual(bundle.model_rev, "rev-110")
        self.assertEqual({u: [list(f) for f in seq] for u, seq in bundle.frames_by_utt.items()}, src)
        self.assertLess(kept_bytes, 12 * n_utts * n_frames * dim)

    def test_entry110_ssl_loader_rejects_malformed_files(self) -> None:
        bad_files = {
            "empty file": "",
            "not an object": "[[1.0]]",
            "no utterances": "{}",
            "cut off": '{"u0": [[1.0, 2.0]], "u1": [[1.0',
            "no closing brace": '{"u0": [[1.0]]',
            "trailing comma": '{"u0": [[1.0]],}',
            "extra data": '{"u0": [[1.0]]} {}',
            "duplicate key": '{"u0": [[1.0]], "u0": [[2.0]]}',
            "NaN": '{"u0": [[NaN]]}',
            "overflow to infinity": '{"u0": [[1e999]]}',
            "huge integer": '{"u0": [[1' + "0" * 400 + "]]}",
            "boolean": '{"u0": [[true]]}',
            "string": '{"u0": [["1.0"]]}',
            "empty frame": '{"u0": [[]]}',
            "empty utterance": '{"u0": []}',
            "frames of different width": '{"u0": [[1.0, 2.0]], "u1": [[1.0]]}',
            "nested too deeply": '{"u0": ' + "[" * 200000 + "}",
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "mhubert_147.json"
            for label, text in bad_files.items():
                with self.subTest(label=label):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        bench.load_precomputed_ssl_features(path)

    def test_entry110_json_pieces_agree_with_the_json_module(self) -> None:
        """For any piece size the items, or the refusal, are those of json.loads() with the same strict hooks."""
        texts = [
            '{"_meta": 123456, "u0": [[1]]}',
            '{"a": -12.5e-3, "b": true, "c": null, "d": "x\\u0416\\ud83d\\ude00\\n"}',
            ' {"a" : 0 , "b":[ ] , "c":{"d":1}}\r\n',
            '{"a": 1e-5, "b": 1E+05, "c": 1.25}',
            '{"a": 12 34}',
            '{"a": 01}',
            '{"a": 1.}',
            '{"a": 1e}',
            '{"a": -}',
            '{"a": tru}',
            '{"a": NaN}',
            '{"a": -Infinity}',
            '{"a": "\\x"}',
            '{"a": "open}',
            '{"a": {"b": 1, "b": 2}}',
            '{"a": 1, "\\u0061": 2}',
            '{"a": 1,}',
            '{,"a": 1}',
            '{"a": 1,, "b": 2}',
            '{"a" 1}',
            '{1: 2}',
            '{"a": [1, 2}',
            '{"a": 1',
            '{"a": 1} x',
            '{"a": ' + " " * 200 + "7" + " " * 200 + "}",
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "x.json"
            for text in texts:
                path.write_bytes(text.encode("utf-8"))
                try:
                    want: Any = json.loads(
                        text,
                        parse_constant=bench._reject_json_constant,
                        object_pairs_hook=bench._reject_duplicate_json_keys,
                    )
                except ValueError:
                    want = ValueError
                for chunk_chars in range(1, len(text) + 2):
                    with self.subTest(text=text[:40], chunk_chars=chunk_chars):
                        if want is ValueError:
                            with self.assertRaises(ValueError):
                                list(bench._iter_top_level_json_items(path, chunk_chars))
                        else:
                            self.assertEqual(dict(bench._iter_top_level_json_items(path, chunk_chars)), want)

    def test_entry110_broken_value_does_not_pull_in_the_whole_file(self) -> None:
        tail = "[1.0, 2.0], " * 20000
        window = bench._JsonWindow(io.StringIO("[[1.0, oops], " + tail), 256)
        with self.assertRaises(ValueError):
            window.value()
        self.assertLess(window._stream.tell(), 2048)
        window = bench._JsonWindow(io.StringIO('["never closed ' + tail), 256)
        with patch.object(bench._JsonWindow, "MAX_VALUE_CHARS", 4096):
            with self.assertRaisesRegex(ValueError, "longer than"):
                window.value()
        self.assertLess(window._stream.tell(), 20000)
        with self.assertRaises(ValueError):
            bench._JsonWindow(io.StringIO("{}"), 0)

    def test_entry110_broken_feature_files_in_run_benchmark(self) -> None:
        """A decisive encoder with a broken file ends the run; an optional file without an utterance is SKIPPED."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = bench.BenchConfig(
                seeds=(55,),
                min_heldout_speakers=2,
                min_heldout_utterances=4,
                min_utterances_per_speaker=2,
                min_heldout_utterances_per_word=2,
                min_words=2,
            )
            items = _make_manifest_items(n_words=2, n_train_speakers=1, n_heldout_speakers=2, heldout_repeats=2)
            words = sorted({it.word_id for it in items})
            lines = ["utt_id,word_id,speaker_id,split,source_mode,wav_path"]
            feats: Dict[str, object] = {"_meta": {"model_rev": "rev-110", "layer_idx": 6, "sample_rate_hz": 16000}}
            for idx, it in enumerate(items):
                lines.append(f"{it.utt_id},{it.word_id},{it.speaker_id},{it.split},{it.source_mode},{it.wav_path}")
                feats[it.utt_id] = bench._synth_ssl_frames(words.index(it.word_id), 100 + idx, [0.0] * 16, False, 16)
            manifest_path = root / "manifest.csv"
            manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            good = root / "distilhubert.json"
            optional = root / "mhubert_147.json"
            optional.write_text(json.dumps({k: v for k, v in feats.items() if k != items[-1].utt_id}), encoding="utf-8")

            def _run(encoders: List[str]) -> Dict[str, Any]:
                return bench.run_benchmark(manifest_path, encoders, cfg, ssl_features_dir=root)

            for bad_text in ("{not valid json", json.dumps({"u0": [[1.0]]})):
                good.write_text(bad_text, encoding="utf-8")
                for encoders in (["distilhubert_sdr256"], ["distilhubert_float", "distilhubert_sdr256"]):
                    with self.subTest(bad_text=bad_text, encoders=encoders):
                        with self.assertRaises((ValueError, KeyError)):
                            _run(encoders)

            good.write_text(json.dumps(feats), encoding="utf-8")
            alone = _run(["distilhubert_sdr256"])
            report = _run(["distilhubert_sdr256", "mhubert_147_sdr256", "mhubert_147_float"])
            by_enc = {r["encoder"]: r for r in report["results"]}
            for name in ("mhubert_147_sdr256", "mhubert_147_float"):
                self.assertEqual(by_enc[name]["verdict"], "SKIPPED")
                self.assertIn(items[-1].utt_id, by_enc[name]["skip_reason"])
            # A skipped optional row changes nothing at the experiment level.
            self.assertEqual(report["incomplete_reasons"], alone["incomplete_reasons"])
            self.assertEqual(report["experiment_verdict"], alone["experiment_verdict"])


    def test_k19_dump_predictions_optional_default_identical_and_short_slice_compat(self) -> None:
        """K-19 Task 2: --dump-predictions is opt-in, atomic 0644 JSONL, and exp_c_short_slice_audit compatible."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = bench.BenchConfig(
                seeds=(101, 202),
                min_heldout_speakers=2,
                min_heldout_utterances=4,
                min_utterances_per_speaker=2,
                min_heldout_utterances_per_word=2,
                min_words=2,
            )
            items = _make_manifest_items(n_words=2, n_train_speakers=1, n_heldout_speakers=2, heldout_repeats=2)
            words = sorted({it.word_id for it in items})
            lines = ["utt_id,word_id,speaker_id,split,source_mode,wav_path,start_ms,end_ms"]
            feats: Dict[str, object] = {"_meta": {"model_rev": "rev-k19", "layer_idx": 6, "sample_rate_hz": 16000}}
            heldout_idx = 0
            for idx, it in enumerate(items):
                if it.split == "heldout":
                    dur = 120.0 if heldout_idx < 2 else 300.0
                    heldout_idx += 1
                else:
                    dur = 250.0
                lines.append(
                    f"{it.utt_id},{it.word_id},{it.speaker_id},{it.split},forced_aligned_slice,{it.wav_path},0.000,{dur:.3f}"
                )
                feats[it.utt_id] = bench._synth_ssl_frames(words.index(it.word_id), 500 + idx, [0.0] * 16, False, 16)
            manifest_path = root / "manifest_fa.csv"
            manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            (root / "distilhubert.json").write_text(json.dumps(feats), encoding="utf-8")

            rep_default = bench.run_benchmark(manifest_path, ["distilhubert_sdr256"], cfg, ssl_features_dir=root)
            dump_path = root / "preds.jsonl"
            rep_dumped = bench.run_benchmark(
                manifest_path,
                ["distilhubert_sdr256"],
                cfg,
                ssl_features_dir=root,
                dump_predictions_path=dump_path,
            )
            # Default report must remain 100% byte-identical when --dump-predictions is used.
            self.assertEqual(json.dumps(rep_default, sort_keys=True), json.dumps(rep_dumped, sort_keys=True))
            self.assertTrue(dump_path.is_file())
            self.assertEqual(stat.S_IMODE(dump_path.stat().st_mode), 0o644)
            self.assertEqual(list(root.glob(".*tmp*")), [])

            records = [json.loads(ln) for ln in dump_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            heldout_items = [it for it in items if it.split == "heldout"]
            self.assertEqual(len(records), len(heldout_items))
            seen_utts = set()
            short_hits = 0
            short_tot = 0
            for rec in records:
                for key in (
                    "utt_id", "wav_path", "expected_word", "predicted_word",
                    "predicted_word_id", "correct", "duration_ms", "split", "encoder", "seed",
                ):
                    self.assertIn(key, rec)
                self.assertEqual(rec["split"], "heldout")
                self.assertIsInstance(rec["correct"], bool)
                self.assertEqual(rec["predicted_word"], rec["predicted_word_id"])
                self.assertEqual(rec["correct"], rec["predicted_word_id"] == rec["expected_word"])
                self.assertEqual(rec["encoder"], "distilhubert_sdr256")
                self.assertNotIn(rec["utt_id"], seen_utts)
                seen_utts.add(rec["utt_id"])
                if rec["duration_ms"] < 150.0:
                    short_tot += 1
                    short_hits += 1 if rec["correct"] else 0
            self.assertEqual(short_tot, 2)
            self.assertGreaterEqual(short_hits, 0)
            seed0_acc = rep_dumped["results"][0]["per_seed"][0]["top1_accuracy"]
            dumped_acc = round(sum(1 for r in records if r["correct"]) / float(len(records)), 6)
            self.assertAlmostEqual(dumped_acc, seed0_acc, places=6)

            # CLI flag wiring check.
            out_json = root / "bench_out.json"
            cli_dump = root / "cli_preds.jsonl"
            with patch.object(bench, "BenchConfig", return_value=cfg):
                rc = bench.main([
                    "--manifest", str(manifest_path),
                    "--encoders", "distilhubert_sdr256",
                    "--ssl-features-dir", str(root),
                    "--output-json", str(out_json),
                    "--dump-predictions", str(cli_dump),
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(cli_dump.is_file())

    def test_k19_dump_predictions_rejects_symlink_target_and_parent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = bench.BenchConfig(
                seeds=(77,),
                min_heldout_speakers=2,
                min_heldout_utterances=4,
                min_utterances_per_speaker=2,
                min_heldout_utterances_per_word=2,
                min_words=2,
            )
            items = _make_manifest_items(n_words=2, n_train_speakers=1, n_heldout_speakers=2, heldout_repeats=2)
            words = sorted({it.word_id for it in items})
            lines = ["utt_id,word_id,speaker_id,split,source_mode,wav_path"]
            feats: Dict[str, object] = {"_meta": {"model_rev": "rev-k19", "layer_idx": 6, "sample_rate_hz": 16000}}
            for idx, it in enumerate(items):
                lines.append(f"{it.utt_id},{it.word_id},{it.speaker_id},{it.split},{it.source_mode},{it.wav_path}")
                feats[it.utt_id] = bench._synth_ssl_frames(words.index(it.word_id), 700 + idx, [0.0] * 16, False, 16)
            manifest_path = root / "manifest.csv"
            manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            (root / "distilhubert.json").write_text(json.dumps(feats), encoding="utf-8")

            real_file = root / "real.jsonl"
            real_file.write_text("sentinel\n", encoding="utf-8")
            sym_file = root / "sym.jsonl"
            os.symlink(str(real_file), str(sym_file))
            with self.assertRaises(ValueError):
                bench.run_benchmark(
                    manifest_path, ["distilhubert_sdr256"], cfg, ssl_features_dir=root, dump_predictions_path=sym_file
                )
            self.assertEqual(real_file.read_text(encoding="utf-8"), "sentinel\n")

            real_dir = root / "real_dir"
            real_dir.mkdir()
            sym_dir = root / "sym_dir"
            os.symlink(str(real_dir), str(sym_dir))
            with self.assertRaises(ValueError):
                bench.run_benchmark(
                    manifest_path,
                    ["distilhubert_sdr256"],
                    cfg,
                    ssl_features_dir=root,
                    dump_predictions_path=sym_dir / "preds.jsonl",
                )

if __name__ == "__main__":
    unittest.main()
