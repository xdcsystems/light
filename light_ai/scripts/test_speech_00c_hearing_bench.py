#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for PR-SPEECH-00c (fix2) Experiment C hearing benchmark."""

from __future__ import annotations

import io
import json
import math
import struct
import sys
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from typing import Dict, List, Sequence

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
            base2 = (target_idx * 12 + 12) % bench.DEFAULT_SDR_DIM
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
            import random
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
        """Entry 106 C3: self-check requires all negative controls to be strictly KILL."""
        res = bench.run_positive_negative_self_check(bench.BenchConfig())
        self.assertTrue(res["passed"])
        self.assertEqual(res["negative_verdict"], "KILL")
        self.assertEqual(res["mel_baseline_negative_verdict"], "KILL")
        self.assertEqual(res["ssl_negative_verdict"], "KILL")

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


if __name__ == "__main__":
    unittest.main()
