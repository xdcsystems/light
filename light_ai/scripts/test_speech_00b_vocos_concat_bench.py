#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Self-contained unit test suite for PR-SPEECH-00b Experiment B harness.

Safe to run under `python3 -I scripts/test_speech_00b_vocos_concat_bench.py`.
Uses deterministic 24 kHz harmonic signals and mock vocoders (zero external weights).
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest import mock
import wave

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent


def _load_bench() -> ModuleType:
    path = SCRIPT_DIR / "speech_00b_vocos_concat_bench.py"
    spec = importlib.util.spec_from_file_location("speech_00b_bench", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["speech_00b_bench"] = mod
    spec.loader.exec_module(mod)
    return mod


BENCH = _load_bench()


def _synth_harmonic_24k(f0_hz: float, duration_sec: float, amp: float = 0.25, take: int = 0) -> np.ndarray:
    n = int(round(duration_sec * BENCH.SAMPLE_RATE_HZ))
    t = np.arange(n, dtype=np.float64) / float(BENCH.SAMPLE_RATE_HZ)
    rng = np.random.default_rng(int(round(f0_hz * 100.0)) + take)
    breath = 0.003 * rng.standard_normal(n)
    sig = (
        0.65 * np.sin(2.0 * math.pi * f0_hz * t)
        + 0.25 * np.sin(2.0 * math.pi * 2.0 * f0_hz * t)
        + 0.10 * np.sin(2.0 * math.pi * 3.0 * f0_hz * t)
        + breath
    )
    return amp * sig


class TestSpeech00bVocosConcatBench(unittest.TestCase):
    def test_concatenate_hard_and_xfade_preserves_length_and_reduces_jump(self) -> None:
        slope = np.linspace(0.0, 0.22, 12, dtype=np.float64)[:, None]
        u1 = np.full((12, BENCH.MEL_BINS), -5.0, dtype=np.float64) + slope
        u2 = np.full((12, BENCH.MEL_BINS), -1.0, dtype=np.float64) + slope
        h1_right = np.full((2, BENCH.MEL_BINS), -4.78, dtype=np.float64)
        h2_left = np.full((2, BENCH.MEL_BINS), -1.0, dtype=np.float64)
        halos = [(None, h1_right), (h2_left, None)]

        mel_hard, seams_hard = BENCH.concatenate_mel_units([u1, u2], overlap_frames=0)
        mel_xf2, seams_xf2 = BENCH.concatenate_mel_units([u1, u2], overlap_frames=2, halos=halos)
        mel_xf4, seams_xf4 = BENCH.concatenate_mel_units([u1, u2], overlap_frames=4, halos=halos)

        # B2: exact total frame count preserved across hard_concat and xfade_2 (xfade_4 banned).
        self.assertEqual(mel_hard.shape, (24, BENCH.MEL_BINS))
        self.assertEqual(mel_xf2.shape, (24, BENCH.MEL_BINS))
        self.assertEqual(mel_xf4.shape, (24, BENCH.MEL_BINS))
        self.assertEqual(seams_hard, [12])
        self.assertEqual(seams_xf2, [12])
        self.assertEqual(seams_xf4, [12])

        r_hard = BENCH.compute_r_mel(mel_hard, seams_hard)
        r_xf2 = BENCH.compute_r_mel(mel_xf2, seams_xf2)
        r_xf4 = BENCH.compute_r_mel(mel_xf4, seams_xf4)
        self.assertGreater(r_hard, r_xf2)
        self.assertGreater(r_xf2, r_xf4)

    def test_concatenate_and_r_mel_fail_closed(self) -> None:
        ok_u = np.zeros((10, BENCH.MEL_BINS), dtype=np.float64)
        halo2 = np.zeros((2, BENCH.MEL_BINS), dtype=np.float64)

        # Missing halos for overlap > 0 must fail closed (B2).
        with self.assertRaises(BENCH.BenchError):
            BENCH.concatenate_mel_units([ok_u, ok_u], overlap_frames=4, halos=None)

        # Insufficient halo frames must fail closed.
        short_halo = np.zeros((1, BENCH.MEL_BINS), dtype=np.float64)
        with self.assertRaises(BENCH.BenchError):
            BENCH.concatenate_mel_units(
                [ok_u, ok_u], overlap_frames=4, halos=[(None, short_halo), (halo2, None)]
            )

        # Interior unit shorter than overlap_frames fails closed.
        mid_short = np.zeros((3, BENCH.MEL_BINS), dtype=np.float64)
        with self.assertRaises(BENCH.BenchError):
            BENCH.concatenate_mel_units(
                [ok_u, mid_short, ok_u],
                overlap_frames=4,
                halos=[(None, halo2), (halo2, halo2), (halo2, None)],
            )

        bad_u = ok_u.copy()
        bad_u[2, 5] = float("nan")
        with self.assertRaises(BENCH.BenchError):
            BENCH.concatenate_mel_units([bad_u, ok_u], overlap_frames=0)

        const_mel = np.zeros((6, BENCH.MEL_BINS), dtype=np.float64)
        with self.assertRaises(BENCH.BenchError):
            BENCH.compute_r_mel(const_mel, [3])
        with self.assertRaises(BENCH.BenchError):
            BENCH.compute_r_mel(const_mel, [99])

    def test_vocos_windows_pr_vocos_01_layout_and_edge_padding(self) -> None:
        t_frames = 20
        mel = np.arange(t_frames * BENCH.MEL_BINS, dtype=np.float64).reshape(t_frames, BENCH.MEL_BINS)
        windows = BENCH.extract_vocos_windows(mel)
        self.assertEqual(len(windows), 2)
        win0, valid0 = windows[0]
        win1, valid1 = windows[1]
        self.assertEqual(valid0, 16)
        self.assertEqual(valid1, 4)
        self.assertEqual(win0.shape, (1, BENCH.MEL_BINS, 54 + 16))
        self.assertEqual(win1.shape, (1, BENCH.MEL_BINS, 54 + 16))
        np.testing.assert_allclose(win0[0, :, 0], mel[0].astype(np.float32))
        np.testing.assert_allclose(win0[0, :, 27], mel[0].astype(np.float32))
        np.testing.assert_allclose(win0[0, :, 28], mel[1].astype(np.float32))
        np.testing.assert_allclose(win1[0, :, -1], mel[-1].astype(np.float32))

    def test_f0_seam_jump_voiced_and_unvoiced(self) -> None:
        part_a = _synth_harmonic_24k(200.0, 0.25)
        part_b = _synth_harmonic_24k(400.0, 0.25)
        joined = np.concatenate([part_a, part_b])
        seam_frame = part_a.size // BENCH.HOP_LENGTH
        res = BENCH.compute_seam_f0_jump_semitones(joined, [seam_frame])
        self.assertEqual(res["voiced_seams"], 1)
        self.assertEqual(res["unvoiced_seams"], 0)
        self.assertAlmostEqual(res["median_st"], 12.0, delta=0.35)

        cont = _synth_harmonic_24k(220.0, 0.50)
        res_cont = BENCH.compute_seam_f0_jump_semitones(cont, [seam_frame])
        self.assertEqual(res_cont["voiced_seams"], 1)
        self.assertLess(res_cont["median_st"], 0.25)

        silent = np.zeros(part_a.size * 2, dtype=np.float64)
        res_sil = BENCH.compute_seam_f0_jump_semitones(silent, [seam_frame])
        self.assertEqual(res_sil["voiced_seams"], 0)
        self.assertEqual(res_sil["unvoiced_seams"], 1)
        self.assertIsNone(res_sil["median_st"])
        self.assertIsNone(res_sil["p95_st"])

    def test_entry_096_pesq_guard_alignment_and_fail_closed(self) -> None:
        ref = _synth_harmonic_24k(200.0, 0.30)
        cand_same = ref.copy()
        cand_short = _synth_harmonic_24k(200.0, 0.24)
        called_lengths: list[tuple[int, int]] = []

        def mock_pesq(a: np.ndarray, b: np.ndarray) -> float:
            called_lengths.append((a.size, b.size))
            return 3.45

        r_eq = BENCH.evaluate_pesq_wb_guarded(ref, cand_same, align_mode="equal_only", pesq_fn=mock_pesq)
        self.assertEqual(r_eq["pesq_status"], "ok_equal")
        self.assertAlmostEqual(r_eq["pesq_wb"], 3.45)
        self.assertFalse(r_eq["pesq_aligned"])

        r_skip = BENCH.evaluate_pesq_wb_guarded(ref, cand_short, align_mode="equal_only", pesq_fn=mock_pesq)
        self.assertIsNone(r_skip["pesq_wb"])
        self.assertEqual(r_skip["pesq_status"], "skipped_duration_mismatch")
        self.assertEqual(len(called_lengths), 1)

        r_warp = BENCH.evaluate_pesq_wb_guarded(
            ref, cand_short, align_mode="linear_time_warp", pesq_fn=mock_pesq
        )
        self.assertEqual(r_warp["pesq_status"], "ok_aligned")
        self.assertTrue(r_warp["pesq_aligned"])
        self.assertEqual(called_lengths[-1], (ref.size, ref.size))

        r_unavail = BENCH.evaluate_pesq_wb_guarded(
            ref, cand_same, align_mode="equal_only", pesq_fn=lambda a, b: None
        )
        self.assertEqual(r_unavail["pesq_status"], "pesq_unavailable")
        self.assertIsNone(r_unavail["pesq_wb"])

        with self.assertRaises(BENCH.BenchError):
            BENCH.evaluate_pesq_wb_guarded(ref, cand_same, align_mode="bogus")
        bad_pcm = ref.copy()
        bad_pcm[10] = float("nan")
        with self.assertRaises(BENCH.BenchError):
            BENCH.evaluate_pesq_wb_guarded(bad_pcm, cand_same)
        with self.assertRaises(BENCH.BenchError):
            BENCH.evaluate_pesq_wb_guarded(ref, cand_same, pesq_fn=lambda a, b: float("nan"))

    def test_b1_manifest_requires_real_donor_seam_by_source_wav(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            wav_a = tmp / "a.wav"
            wav_b = tmp / "b.wav"
            BENCH.write_pcm16_wav_24k(wav_a, _synth_harmonic_24k(200.0, 0.30))
            BENCH.write_pcm16_wav_24k(wav_b, _synth_harmonic_24k(200.0, 0.30))

            # Fake is_donor=True with same source_wav MUST fail closed.
            fake_mp = tmp / "fake_donor.json"
            fake_mp.write_text(
                json.dumps(
                    {
                        "words": [
                            {
                                "word_id": "w0",
                                "ref_wav": "a.wav",
                                "units": [
                                    {"source_wav": "a.wav", "start_frame": 0, "end_frame": 10, "is_donor": False},
                                    {"source_wav": "a.wav", "start_frame": 10, "end_frame": 20, "is_donor": True},
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(BENCH.BenchError):
                BENCH.parse_manifest(fake_mp, min_words=1)

            # Real cross-file source_wav with is_donor=False MUST be accepted and marked donor.
            real_mp = tmp / "real_donor.json"
            real_mp.write_text(
                json.dumps(
                    {
                        "words": [
                            {
                                "word_id": "w0",
                                "ref_wav": "a.wav",
                                "units": [
                                    {"source_wav": "a.wav", "start_frame": 0, "end_frame": 10, "is_donor": False},
                                    {"source_wav": "b.wav", "start_frame": 10, "end_frame": 20, "is_donor": False},
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            parsed = BENCH.parse_manifest(real_mp, min_words=1)
            self.assertEqual(len(parsed), 1)
            self.assertFalse(parsed[0].units[0].is_donor)
            self.assertTrue(parsed[0].units[1].is_donor)

    def test_b1_verdict_uses_donor_seams_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            n = 36 * BENCH.HOP_LENGTH
            t = np.arange(n, dtype=np.float64) / float(BENCH.SAMPLE_RATE_HZ)
            env = 0.72 + 0.28 * np.sin(2.0 * math.pi * 6.0 * t)
            pcm_a = _synth_harmonic_24k(180.0, float(n) / float(BENCH.SAMPLE_RATE_HZ)) * env
            pcm_b = _synth_harmonic_24k(360.0, float(n) / float(BENCH.SAMPLE_RATE_HZ), amp=0.55) * env
            wav_a = tmp / "a.wav"
            wav_b = tmp / "b.wav"
            BENCH.write_pcm16_wav_24k(wav_a, pcm_a)
            BENCH.write_pcm16_wav_24k(wav_b, pcm_b)
            mel_a = BENCH.compute_mel100(pcm_a)
            t_len = mel_a.shape[0]

            # 3 units: [a: 0..12] -> [a: 12..24] (clean self seam) -> [b: 24..t_len] (bad donor seam).
            mp = tmp / "mixed_seams.json"
            mp.write_text(
                json.dumps(
                    {
                        "words": [
                            {
                                "word_id": "w_mix",
                                "ref_wav": "a.wav",
                                "units": [
                                    {"source_wav": "a.wav", "start_frame": 0, "end_frame": 12},
                                    {"source_wav": "a.wav", "start_frame": 12, "end_frame": 24},
                                    {"source_wav": "b.wav", "start_frame": 24, "end_frame": t_len},
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            def voc(mel_in: np.ndarray) -> np.ndarray:
                n_out = mel_in.shape[0] * BENCH.HOP_LENGTH
                t_o = np.arange(n_out, dtype=np.float64) / float(BENCH.SAMPLE_RATE_HZ)
                return _synth_harmonic_24k(180.0, float(n_out) / float(BENCH.SAMPLE_RATE_HZ)) * (
                    0.72 + 0.28 * np.sin(2.0 * math.pi * 6.0 * t_o)
                )

            rep = BENCH.run_benchmark(mp, vocoder_fn=voc, pesq_fn=lambda a, b: 3.5, min_words=1)
            hc = rep["modes"]["hard_concat"]
            self.assertEqual(hc["donor_seam_count"], 1)
            self.assertEqual(hc["self_seam_count"], 1)
            self.assertGreater(hc["r_mel_donor_median"], BENCH.KILL_R_MEL_MIN)
            self.assertLess(hc["r_mel_self_median"], BENCH.PASS_R_MEL_MAX)
            self.assertEqual(hc["verdict"], "KILL")

    def test_b2_reference_length_aligned_and_xfade_full_pesq_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Non-multiple of HOP_LENGTH (off by 73 samples, within 1 hop) to verify STFT alignment.
            n_ref = 30 * BENCH.HOP_LENGTH + 73
            t = np.arange(n_ref, dtype=np.float64) / float(BENCH.SAMPLE_RATE_HZ)
            env = 0.72 + 0.28 * np.sin(2.0 * math.pi * 6.0 * t)
            pcm_a = _synth_harmonic_24k(200.0, float(n_ref) / float(BENCH.SAMPLE_RATE_HZ)) * env
            pcm_b = _synth_harmonic_24k(200.0, float(n_ref) / float(BENCH.SAMPLE_RATE_HZ), take=1) * env
            wav_a = tmp / "a.wav"
            wav_b = tmp / "b.wav"
            BENCH.write_pcm16_wav_24k(wav_a, pcm_a)
            BENCH.write_pcm16_wav_24k(wav_b, pcm_b)
            mel_a = BENCH.compute_mel100(pcm_a)
            mid = mel_a.shape[0] // 2

            mp = tmp / "align.json"
            mp.write_text(
                json.dumps(
                    {
                        "words": [
                            {
                                "word_id": "w_align", "word_ru": "\u0411\u0430\u0437\u0430",
                                "ref_wav": "a.wav",
                                "units": [
                                    {"source_wav": "a.wav", "start_frame": 0, "end_frame": mid},
                                    {"source_wav": "b.wav", "start_frame": mid, "end_frame": mel_a.shape[0]},
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # Vocoder returns exact T * HOP_LENGTH samples (within 1 hop of ref_pcm).
            def voc(mel_in: np.ndarray) -> np.ndarray:
                n_out = mel_in.shape[0] * BENCH.HOP_LENGTH
                t_o = np.arange(n_out, dtype=np.float64) / float(BENCH.SAMPLE_RATE_HZ)
                return _synth_harmonic_24k(200.0, float(n_out) / float(BENCH.SAMPLE_RATE_HZ)) * (
                    0.72 + 0.28 * np.sin(2.0 * math.pi * 6.0 * t_o)
                )

            rep = BENCH.run_benchmark(
                mp, vocoder_fn=voc, pesq_align_mode="equal_only", pesq_fn=lambda a, b: 3.4, min_words=1,
                intelligibility_scores=_asr_ok(["w_align"]),
            )
            for mode in ("whole_ref", "hard_concat", "xfade_2"):
                self.assertEqual(rep["modes"][mode]["pesq_skipped_duration_mismatch"], 0, msg=mode)
                self.assertEqual(rep["modes"][mode]["pesq_evaluated_words"], 1, msg=mode)
                self.assertEqual(rep["modes"][mode]["verdict"], "PASS", msg=mode)

    def test_b3_whole_ref_failure_forces_invalid_never_kill(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            n = 30 * BENCH.HOP_LENGTH
            t = np.arange(n, dtype=np.float64) / float(BENCH.SAMPLE_RATE_HZ)
            env = 0.72 + 0.28 * np.sin(2.0 * math.pi * 6.0 * t)
            pcm_a = _synth_harmonic_24k(200.0, float(n) / float(BENCH.SAMPLE_RATE_HZ)) * env
            pcm_b = _synth_harmonic_24k(200.0, float(n) / float(BENCH.SAMPLE_RATE_HZ), take=1) * env
            BENCH.write_pcm16_wav_24k(tmp / "a.wav", pcm_a)
            BENCH.write_pcm16_wav_24k(tmp / "b.wav", pcm_b)
            mel_a = BENCH.compute_mel100(pcm_a)
            mid = mel_a.shape[0] // 2
            mp = tmp / "inv.json"
            mp.write_text(
                json.dumps(
                    {
                        "words": [
                            {
                                "word_id": "w_inv",
                                "ref_wav": "a.wav",
                                "units": [
                                    {"source_wav": "a.wav", "start_frame": 0, "end_frame": mid},
                                    {"source_wav": "b.wav", "start_frame": mid, "end_frame": mel_a.shape[0]},
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            def bad_voc(mel_in: np.ndarray) -> np.ndarray:
                return _synth_harmonic_24k(
                    200.0, float(mel_in.shape[0] * BENCH.HOP_LENGTH) / float(BENCH.SAMPLE_RATE_HZ)
                )

            # Low PESQ (1.5 < KILL_PESQ_WB_MAX) fails whole_ref -> concat modes MUST be INVALID.
            rep = BENCH.run_benchmark(
                mp, vocoder_fn=bad_voc, pesq_align_mode="equal_only", pesq_fn=lambda a, b: 1.5, min_words=1
            )
            self.assertFalse(rep["whole_ref_valid"])
            self.assertEqual(rep["modes"]["whole_ref"]["verdict"], "KILL")
            for mode in ("hard_concat", "xfade_2"):
                self.assertEqual(rep["modes"][mode]["verdict"], "INVALID", msg=mode)
                self.assertEqual(rep["modes"][mode]["invalid_reason"], "whole_ref_failed:KILL", msg=mode)

    def test_verdict_fail_closed_and_partial_pesq_coverage(self) -> None:
        self.assertEqual(BENCH.classify_experiment_b(1.2, 0.5, 1.5, 3.2), "PASS")
        self.assertEqual(BENCH.classify_experiment_b(2.6, 0.5, 1.5, 3.2), "KILL")
        self.assertEqual(BENCH.classify_experiment_b(1.2, 3.2, 1.5, 3.2), "KILL")
        self.assertEqual(BENCH.classify_experiment_b(1.2, 0.5, 1.5, 2.1), "KILL")
        self.assertEqual(BENCH.classify_experiment_b(1.2, 0.5, 1.5, None), "INCOMPLETE")
        self.assertEqual(BENCH.classify_experiment_b(1.2, None, 1.5, 3.2), "INCOMPLETE")
        self.assertEqual(BENCH.classify_experiment_b(1.5, 1.0, 2.0, 2.5), "PARTIAL")

        for args in [
            (float("nan"), 0.5, 1.5, 3.2),
            (1.2, float("inf"), 1.5, 3.2),
            (1.2, 0.5, float("nan"), 3.2),
            (1.2, 0.5, 1.5, float("nan")),
        ]:
            with self.subTest(args=args), self.assertRaises(BENCH.BenchError):
                BENCH.classify_experiment_b(*args)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            t_mod = np.arange(int(round(0.35 * BENCH.SAMPLE_RATE_HZ)), dtype=np.float64) / float(
                BENCH.SAMPLE_RATE_HZ
            )
            env = 0.70 + 0.30 * np.sin(2.0 * math.pi * 6.0 * t_mod)
            pcm_a = _synth_harmonic_24k(220.0, 0.35) * env
            pcm_b = _synth_harmonic_24k(220.0, 0.35, take=1) * env
            wav_a = tmp / "word_a.wav"
            wav_b = tmp / "donor_b.wav"
            BENCH.write_pcm16_wav_24k(wav_a, pcm_a)
            BENCH.write_pcm16_wav_24k(wav_b, pcm_b)
            mel_a = BENCH.compute_mel100(pcm_a)
            mel_b = BENCH.compute_mel100(pcm_b)
            mid = mel_a.shape[0] // 2

            manifest = {
                "words": [
                    {
                        "word_id": "w_same_len",
                        "ref_wav": wav_a.name,
                        "units": [
                            {"source_wav": wav_a.name, "start_frame": 0, "end_frame": mid},
                            {"source_wav": wav_b.name, "start_frame": mid, "end_frame": mel_b.shape[0]},
                        ],
                    },
                    {
                        "word_id": "w_short_concat",
                        "ref_wav": wav_b.name,
                        "units": [
                            {"source_wav": wav_b.name, "start_frame": 0, "end_frame": 8},
                            {"source_wav": wav_a.name, "start_frame": 8, "end_frame": 16},
                        ],
                    },
                ]
            }
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            wav_out = tmp / "out_wavs"

            def mel_driven_vocoder(mel_in: np.ndarray) -> np.ndarray:
                n_samp = pcm_a.size if mel_in.shape[0] == mel_a.shape[0] else mel_in.shape[0] * BENCH.HOP_LENGTH
                t_o = np.arange(n_samp, dtype=np.float64) / float(BENCH.SAMPLE_RATE_HZ)
                return _synth_harmonic_24k(220.0, float(n_samp) / float(BENCH.SAMPLE_RATE_HZ)) * (
                    0.70 + 0.30 * np.sin(2.0 * math.pi * 6.0 * t_o)
                )

            report = BENCH.run_benchmark(
                manifest_path=manifest_path,
                vocoder_fn=mel_driven_vocoder,
                pesq_align_mode="equal_only",
                pesq_fn=lambda a, b: 3.40,
                wav_out_dir=wav_out,
                min_words=2,
            )
            hc = report["modes"]["hard_concat"]
            self.assertEqual(hc["pesq_evaluated_words"], 1)
            self.assertEqual(hc["pesq_skipped_duration_mismatch"], 1)
            self.assertIsNone(hc["pesq_wb_mean"])
            self.assertAlmostEqual(hc["pesq_wb_mean_partial"], 3.40)
            self.assertEqual(hc["verdict"], "INCOMPLETE")
            self.assertLessEqual(hc["r_mel_median"], BENCH.PASS_R_MEL_MAX)
            self.assertTrue((wav_out / "w_same_len_orig_ref.wav").is_file())

            report_warp = BENCH.run_benchmark(
                manifest_path=manifest_path,
                vocoder_fn=mel_driven_vocoder,
                pesq_align_mode="linear_time_warp",
                pesq_fn=lambda a, b: 3.40,
                wav_out_dir=None,
                min_words=2,
            )
            self.assertEqual(report_warp["modes"]["hard_concat"]["pesq_evaluated_words"], 2)
            self.assertAlmostEqual(report_warp["modes"]["hard_concat"]["pesq_wb_mean"], 3.40)

    def test_cross_fade_of_a_continuous_recording_changes_nothing(self) -> None:
        """Both sides of the fade must show the same moments: cutting one mel and joining it again is the identity."""
        src = np.random.default_rng(3).standard_normal((40, BENCH.MEL_BINS))
        cuts = [(4, 14), (14, 22), (22, 36)]
        for overlap in (2, 4):
            halos = [(src[a - 3 : a], src[b : b + 3]) for a, b in cuts]  # one row more than needed on purpose
            out, seams = BENCH.concatenate_mel_units([src[a:b] for a, b in cuts], overlap, halos=halos)
            np.testing.assert_allclose(out, src[4:36], rtol=0.0, atol=1e-12)
            self.assertEqual(seams, [10, 18])

    def test_two_words_cannot_share_one_reference_recording(self) -> None:
        with self.assertRaisesRegex(BENCH.BenchError, "same reference recording"):
            self._run_mixed_words(voiced_words=2, same_reference=True)

    def test_two_words_cannot_share_one_donor_seam(self) -> None:
        """A copied entry with only the word and the reference edited repeats one measurement."""
        with self.assertRaisesRegex(BENCH.BenchError, "words 'w0' and 'w3' use the same donor seam"):
            self._run_mixed_words(voiced_words=2, copied_units=True)

    def test_one_word_cannot_repeat_its_own_donor_seam(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for i in range(2):
                BENCH.write_pcm16_wav_24k(tmp / f"r{i}.wav", _synth_harmonic_24k(180.0, 0.3, take=i))
            cuts = [("r0.wav", 0, 8), ("r1.wav", 8, 12), ("r0.wav", 4, 8), ("r1.wav", 8, 16)]
            units = [{"source_wav": n, "start_frame": a, "end_frame": b} for n, a, b in cuts]
            manifest = tmp / "m.json"
            words = [{"word_id": "w0", "ref_wav": "r0.wav", "units": units}]
            manifest.write_text(json.dumps({"words": words}), encoding="utf-8")
            with self.assertRaisesRegex(BENCH.BenchError, "word 'w0' repeats one donor seam"):
                BENCH.run_benchmark(manifest, vocoder_fn=lambda m: _synth_harmonic_24k(180.0, 0.3), min_words=1)

    def test_repeated_measurement_is_reported_before_the_model_is_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            words = []
            for i in range(BENCH.MIN_WORDS):
                BENCH.write_pcm16_wav_24k(tmp / f"r{i}.wav", _synth_harmonic_24k(180.0, 0.3, take=i))
                units = [
                    {"source_wav": "r0.wav", "start_frame": 0, "end_frame": 8},
                    {"source_wav": "r1.wav", "start_frame": 8, "end_frame": 16},
                ]
                words.append({"word_id": f"w{i}", "word_ru": "\u0411\u0430\u0437\u0430", "ref_wav": f"r{i}.wav", "units": units})
            manifest = tmp / "m.json"
            manifest.write_text(json.dumps({"words": words}), encoding="utf-8")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = BENCH.main([str(manifest), "--out-json", str(tmp / "o.json"), "--vocos-onnx", str(tmp / "none.onnx")])
            self.assertEqual(rc, 2)
            self.assertIn("same donor seam", stderr.getvalue())

    def test_missing_mel_frame_is_a_duration_mismatch(self) -> None:
        report = self._run_mixed_words(voiced_words=2, dropped_frames=1)
        self.assertTrue(report["whole_ref_valid"])
        hard = report["modes"]["hard_concat"]
        self.assertEqual(hard["pesq_skipped_duration_mismatch"], 4)
        self.assertIsNone(hard["pesq_wb_mean"])
        self.assertEqual(hard["oracle_delta_summary"]["to_oracle_pesq_evaluated_words"], 4)
        self.assertEqual(hard["verdict"], "PASS")

    def test_v2_vocos_vs_direct_splice_duration_mismatch_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp, n = Path(td), 30 * BENCH.HOP_LENGTH
            dur = float(n) / float(BENCH.SAMPLE_RATE_HZ)
            pa, pb = _synth_harmonic_24k(200.0, dur), _synth_harmonic_24k(200.0, dur, take=1)
            BENCH.write_pcm16_wav_24k(tmp / "a.wav", pa)
            BENCH.write_pcm16_wav_24k(tmp / "b.wav", pb)
            nf = BENCH.compute_mel100(pa).shape[0]
            mp = tmp / "m.json"
            mp.write_text(json.dumps({"words": [{"word_id": "w_mis", "word_ru": "\u0411\u0430\u0437\u0430", "ref_wav": "a.wav",
                "units": [{"source_wav": "a.wav", "start_frame": 0, "end_frame": nf // 2},
                          {"source_wav": "b.wav", "start_frame": nf // 2, "end_frame": nf}]}]}), encoding="utf-8")
            c = {"n": 0}
            def voc(m: np.ndarray) -> np.ndarray:
                c["n"] += 1
                no = (m.shape[0] if c["n"] == 1 else m.shape[0] - 3) * BENCH.HOP_LENGTH
                return _synth_harmonic_24k(200.0, float(no) / float(BENCH.SAMPLE_RATE_HZ))
            rep = BENCH.run_benchmark(mp, vocoder_fn=voc, pesq_align_mode="equal_only", pesq_fn=lambda a, b: 3.5,
                                      min_words=1, intelligibility_scores=_asr_ok(["w_mis"]))
            hc = rep["modes"]["hard_concat"]
            self.assertTrue(rep["whole_ref_valid"])
            self.assertEqual(hc["oracle_delta_summary"]["to_oracle_pesq_skipped_duration_mismatch"], 1)
            self.assertIsNone(hc["oracle_delta_summary"]["pesq_wb_to_oracle_mean"])
            self.assertEqual(hc["verdict"], "INCOMPLETE")

    def _run_mixed_words(
        self,
        voiced_words: int,
        donor_take: int = 1,
        same_reference: bool = False,
        dropped_frames: int = 0,
        copied_units: bool = False,
    ) -> dict:
        """Four words with a perfect vocoder; the first `voiced_words` are voiced, the rest are noise."""
        n = 32 * BENCH.HOP_LENGTH
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            words = []
            by_len: dict[int, np.ndarray] = {}
            for i in range(4):
                # The length tells the mock vocoder which word it gets.
                size = n + (0 if same_reference else 2 * i * BENCH.HOP_LENGTH)
                if i < voiced_words:
                    ref = _synth_harmonic_24k(180.0, size / BENCH.SAMPLE_RATE_HZ)
                    donor = _synth_harmonic_24k(180.0, size / BENCH.SAMPLE_RATE_HZ, take=donor_take)
                else:
                    ref = 0.1 * rng.standard_normal(size)
                    donor = 0.1 * rng.standard_normal(size)
                BENCH.write_pcm16_wav_24k(tmp / f"r{i}.wav", ref)
                BENCH.write_pcm16_wav_24k(tmp / f"d{i}.wav", donor)
                frames = BENCH.compute_mel100(ref).shape[0]
                by_len[frames] = BENCH.read_wav_24k_mono(tmp / f"r{i}.wav")
                by_len[frames - 1] = by_len[frames][: -BENCH.HOP_LENGTH]
                units = [
                    {"source_wav": f"r{i}.wav", "start_frame": 0, "end_frame": frames // 2},
                    {"source_wav": f"d{i}.wav", "start_frame": frames // 2, "end_frame": frames - dropped_frames},
                ]
                words.append({"word_id": f"w{i}", "word_ru": "\u0411\u0430\u0437\u0430", "ref_wav": f"r{i}.wav", "units": units})
            if copied_units:
                words[3]["units"] = words[0]["units"]
            manifest = tmp / "m.json"
            manifest.write_text(json.dumps({"words": words}), encoding="utf-8")
            return BENCH.run_benchmark(
                manifest, vocoder_fn=lambda m: by_len[m.shape[0]], pesq_fn=lambda a, b: 4.0, min_words=4,
                intelligibility_scores=_asr_ok([f"w{i}" for i in range(4)]),
            )

    def test_f0_verdict_needs_voiced_seams_in_half_of_the_words(self) -> None:
        few = self._run_mixed_words(voiced_words=1)["modes"]["hard_concat"]
        self.assertEqual(few["df0_voiced_words"], 1)
        self.assertIsNone(few["df0_seam_donor_median_st"])
        self.assertIsNone(few["df0_seam_p95_max_st"])
        self.assertEqual(few["verdict"], "INCOMPLETE")
        half = self._run_mixed_words(voiced_words=2)["modes"]["hard_concat"]
        self.assertEqual(half["df0_voiced_words"], 2)
        self.assertEqual(half["verdict"], "PASS")

    def test_copy_of_the_same_recording_is_not_a_donor(self) -> None:
        with self.assertRaisesRegex(BENCH.BenchError, "is a copy of"):
            self._run_mixed_words(voiced_words=2, donor_take=0)

    def test_self_check_positive_negative_and_invalid_controls(self) -> None:
        sc = BENCH.run_self_check()
        self.assertTrue(sc["passed"])
        self.assertTrue(sc["positive"]["ok"])
        self.assertTrue(sc["negative"]["ok"])
        self.assertTrue(sc["invalid"]["ok"])
        self.assertEqual(sc["positive"]["xfade_2_verdict"], "PASS")
        self.assertEqual(sc["negative"]["hard_concat_verdict"], "KILL")
        self.assertEqual(sc["invalid"]["xfade_2_verdict"], "INVALID")

        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "sc.json"
            self.assertEqual(BENCH.main(["--self-check", "--out-json", str(out_path)]), 0)
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(loaded["passed"])

    def test_wav_manifest_path_security_and_vocoder_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bad_sr = tmp / "sr16k.wav"
            with wave.open(str(bad_sr), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * 100)
            with self.assertRaises(BENCH.BenchError):
                BENCH.read_wav_24k_mono(bad_sr)

            corrupt = tmp / "corrupt.wav"
            corrupt.write_bytes(b"NOT_A_WAV")
            with self.assertRaises(BENCH.BenchError):
                BENCH.read_wav_24k_mono(corrupt)

            good_wav = tmp / "good.wav"
            donor_wav = tmp / "donor.wav"
            BENCH.write_pcm16_wav_24k(good_wav, _synth_harmonic_24k(200.0, 0.30))
            BENCH.write_pcm16_wav_24k(donor_wav, _synth_harmonic_24k(200.0, 0.30, take=1))
            for label, payload in [
                (
                    "traversal_ref",
                    {
                        "words": [
                            {
                                "word_id": "w0",
                                "ref_wav": "../escape.wav",
                                "units": [
                                    {"source_wav": "good.wav", "start_frame": 0, "end_frame": 4},
                                    {"source_wav": "donor.wav", "start_frame": 4, "end_frame": 8},
                                ],
                            }
                        ]
                    },
                ),
                (
                    "bad_word_id",
                    {
                        "words": [
                            {
                                "word_id": "../evil",
                                "ref_wav": "good.wav",
                                "units": [
                                    {"source_wav": "good.wav", "start_frame": 0, "end_frame": 4},
                                    {"source_wav": "donor.wav", "start_frame": 4, "end_frame": 8},
                                ],
                            }
                        ]
                    },
                ),
                (
                    "bool_frame",
                    {
                        "words": [
                            {
                                "word_id": "w0",
                                "ref_wav": "good.wav",
                                "units": [
                                    {"source_wav": "good.wav", "start_frame": False, "end_frame": 4},
                                    {"source_wav": "donor.wav", "start_frame": 4, "end_frame": 8},
                                ],
                            }
                        ]
                    },
                ),
            ]:
                mp = tmp / f"{label}.json"
                mp.write_text(json.dumps(payload), encoding="utf-8")
                with self.subTest(label=label), self.assertRaises(BENCH.BenchError):
                    BENCH.parse_manifest(mp, min_words=1)

            oob_mp = tmp / "oob.json"
            oob_mp.write_text(
                json.dumps(
                    {
                        "words": [
                            {
                                "word_id": "w0",
                                "ref_wav": "good.wav",
                                "units": [
                                    {"source_wav": "good.wav", "start_frame": 0, "end_frame": 5},
                                    {"source_wav": "donor.wav", "start_frame": 5, "end_frame": 9999},
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(BENCH.BenchError, "exceeds mel length"):
                BENCH.run_benchmark(
                    oob_mp,
                    vocoder_fn=lambda m: _synth_harmonic_24k(200.0, 0.30),
                    min_words=1,
                )

            ok_mp = tmp / "ok.json"
            ok_mp.write_text(
                json.dumps(
                    {
                        "words": [
                            {
                                "word_id": "w0",
                                "ref_wav": "good.wav",
                                "units": [
                                    {"source_wav": "good.wav", "start_frame": 0, "end_frame": 6},
                                    {"source_wav": "donor.wav", "start_frame": 6, "end_frame": 12},
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(BENCH.BenchError, "vocoder returned invalid PCM"):
                BENCH.run_benchmark(
                    ok_mp,
                    vocoder_fn=lambda m: np.array([0.0, float("nan"), 0.1]),
                    min_words=1,
                )

            empty_mp = tmp / "empty.json"
            empty_mp.write_text('{"words": []}', encoding="utf-8")
            self.assertEqual(
                BENCH.main([str(empty_mp), "--out-json", str(tmp / "o.json"), "--vocos-onnx", str(tmp / "m.onnx")]),
                2,
            )
            with mock.patch.object(BENCH, "parse_manifest", return_value=[]):
                self.assertEqual(
                    BENCH.main(
                        [str(ok_mp), "--out-json", str(tmp / "o2.json"), "--vocos-onnx", str(tmp / "m.onnx")]
                    ),
                    2,
                )


class TestXfade4Diagnostic(unittest.TestCase):
    """xfade_4 is an informational number: it is no mode, no gate, and no reason to stop a run."""

    T_LEN = 31

    def _run(self, seam: int, donor_start: int, vocoder_fn=None) -> dict:
        n = 30 * BENCH.HOP_LENGTH
        dur = n / float(BENCH.SAMPLE_RATE_HZ)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for take, name in enumerate(("a.wav", "b.wav")):
                BENCH.write_pcm16_wav_24k(tmp / name, _synth_harmonic_24k(200.0, dur, take=take))
            (tmp / "m.json").write_text(json.dumps({"words": [{
                "word_id": "w0", "word_ru": "\u0411\u0430\u0437\u0430", "ref_wav": "a.wav",
                "units": [
                    {"source_wav": "a.wav", "start_frame": 0, "end_frame": seam},
                    {"source_wav": "b.wav", "start_frame": donor_start, "end_frame": donor_start + self.T_LEN - seam},
                ],
            }]}), encoding="utf-8")
            return BENCH.run_benchmark(
                tmp / "m.json", vocoder_fn=vocoder_fn or self._vocoder, pesq_fn=lambda a, b: 3.4, min_words=1,
                intelligibility_scores=_asr_ok(["w0"]),
            )

    @staticmethod
    def _vocoder(mel: np.ndarray) -> np.ndarray:
        return _synth_harmonic_24k(200.0, mel.shape[0] * BENCH.HOP_LENGTH / float(BENCH.SAMPLE_RATE_HZ))

    def test_modes_and_gates_do_not_know_xfade_4(self) -> None:
        self.assertEqual(BENCH.CONCAT_MODES, ("whole_ref", "hard_concat", "xfade_2"))
        self.assertNotIn("xfade_4", BENCH.ASR_RESPONSE_MODES)
        rep = self._run(seam=15, donor_start=15)
        self.assertEqual(set(rep["modes"]), set(BENCH.CONCAT_MODES))
        diag = rep["diagnostics"]["xfade_4"]
        self.assertIs(diag["informational_only"], True)
        self.assertEqual((diag["status"], diag["evaluated_words"]), ("OK", 1))
        self.assertTrue(math.isfinite(diag["lsd_db"]))
        self.assertNotIn("verdict", diag)
        self.assertNotIn("xfade_4", json.dumps({k: v for k, v in rep.items() if k not in ("diagnostics", "criteria")}))

    def test_halo_of_one_frame_skips_xfade_4_and_keeps_xfade_2(self) -> None:
        for seam, donor_start in ((15, 1), (30, 15), (1, 1)):
            with self.subTest(seam=seam, donor_start=donor_start):
                rep = self._run(seam, donor_start)
                diag = rep["diagnostics"]["xfade_4"]
                self.assertEqual(diag["status"], "SKIPPED_INSUFFICIENT_HALO")
                self.assertIsNone(diag["lsd_db"])
                self.assertIs(diag["informational_only"], True)
                self.assertEqual(diag["skipped_insufficient_halo_words"], ["w0"])
                self.assertEqual(rep["modes"]["xfade_2"]["n_words"], 1)

    def test_diagnostic_failure_changes_no_verdict(self) -> None:
        calls = []

        def _fails_after_the_modes(mel: np.ndarray) -> np.ndarray:
            calls.append(mel.shape[0])
            if len(calls) > len(BENCH.CONCAT_MODES):
                raise RuntimeError("vocoder failed")
            return self._vocoder(mel)

        good, bad = self._run(15, 15), self._run(15, 15, _fails_after_the_modes)
        self.assertEqual(len(calls), len(BENCH.CONCAT_MODES) + 1)
        self.assertEqual(bad["diagnostics"]["xfade_4"]["status"], "FAILED")
        self.assertEqual(bad["modes"], good["modes"])
        self.assertEqual(bad["whole_ref_valid"], good["whole_ref_valid"])


def _asr_ok(wids: list[str], text: str = "\u0411\u0430\u0437\u0430") -> dict[str, object]:
    return {"asr_measurer_model": "asr_ru", "asr_measurer_sha256": "a" * 64,
            "asr_responses": {m: {w: text for w in wids} for m in BENCH.ASR_RESPONSE_MODES}}


class TestExperimentBCriterionV2(unittest.TestCase):
    def test_v2_thresholds_and_strict_gates(self) -> None:
        exp = {"MIN_WORDS": 60, "PASS_WHOLE_REF_PESQ_WB_MIN": 3.00, "PASS_WHOLE_REF_LSD_DB_MAX": 2.00,
               "PASS_PESQ_WB_MIN": 3.00, "PASS_LSD_DB_MAX": 2.50, "KILL_PESQ_WB_MAX": 2.20,
               "PASS_R_MEL_MAX": 1.80, "PASS_DF0_SEMITONES_MAX": 1.50, "KILL_R_MEL_MIN": 2.50,
               "KILL_DF0_SEMITONES_MIN": 3.00, "PASS_INTELLIGIBILITY_MIN": 0.80,
               "PASS_INTELLIGIBILITY_MAX_DROP_PP": 10.0, "KILL_DIRECT_SPLICE_INTELLIGIBILITY_MIN": 0.80,
               "MIN_ASR_MEASURER_WHOLE_REF_INTELLIGIBILITY": 0.90}
        for k, v in exp.items():
            self.assertEqual(getattr(BENCH, k), v)
        for args, kw, want in [((1.2, 0.5, 2.50, 3.00), {}, "PASS"), ((1.2, 0.5, 2.51, 3.80), {}, "PARTIAL"),
            ((1.2, 0.5, 1.00, 2.99), {}, "PARTIAL"), ((1.0, 0.0, 2.00, 3.00), {"is_whole_ref": True}, "PASS"),
            ((1.0, 0.0, 2.01, 3.50), {"is_whole_ref": True}, "PARTIAL"),
            ((1.0, 0.0, 1.50, 2.99), {"is_whole_ref": True}, "PARTIAL"),
            ((1.0, 0.0, 1.50, 2.19), {"is_whole_ref": True}, "KILL")]:
            self.assertEqual(BENCH.classify_experiment_b(*args, **kw), want)
        d = BENCH.classify_experiment_b_detail(1.2, 0.5, 1.00, 2.19)
        self.assertEqual((d["verdict"], d["kill_attribution"]), ("KILL", "vocos"))

    def test_rec126_asr_90pct_invalid_never_kill_and_splice_gates(self) -> None:
        inv = BENCH.classify_experiment_b_detail(3.0, 4.0, 5.0, 1.5, whole_ref_intelligibility=0.89,
            direct_splice_intelligibility=0.50, vocos_splice_intelligibility=0.40, require_intelligibility=True)
        self.assertEqual((inv["verdict"], inv["kill_attribution"], inv["kill_reason"]),
                         ("INVALID", None, "asr_measurer_whole_ref_below_90pct"))
        for (lsd, pesq, wr, ds, vs), want in [
            ((2.0, 3.2, 0.90, 0.85, 0.80), ("PASS", None, None)),
            ((2.0, 3.2, 0.95, 0.90, 0.84), ("PARTIAL", None, None)),
            ((1.5, 3.6, 0.95, 0.79, 0.85), ("KILL", "splice_method", "direct_splice_intelligibility_below_80pct"))]:
            d = BENCH.classify_experiment_b_detail(1.2, 0.5, lsd, pesq, whole_ref_intelligibility=wr,
                direct_splice_intelligibility=ds, vocos_splice_intelligibility=vs, require_intelligibility=True)
            self.assertEqual((d["verdict"], d["kill_attribution"], d["kill_reason"]), want)
        self.assertEqual(BENCH.classify_experiment_b_detail(1.2, 0.5, 1.5, 3.6, require_intelligibility=True)["verdict"], "INCOMPLETE")

    def test_rec126_per_word_asr_baza_vs_baza000_and_no_precomputed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p, t = Path(td), np.arange(40 * BENCH.HOP_LENGTH, dtype=np.float64) / float(BENCH.SAMPLE_RATE_HZ)
            BENCH.write_pcm16_wav_24k(p / "w1.wav", 0.25 * np.sin(2.0 * np.pi * 180.0 * t))
            BENCH.write_pcm16_wav_24k(p / "w2.wav", 0.25 * np.sin(2.0 * np.pi * 240.0 * t))
            mp = p / "m.json"
            mp.write_text(json.dumps({"words": [{"word_id": "baza_000", "word_ru": "\u0411\u0430\u0437\u0430", "ref_wav": "w1.wav",
                "units": [{"source_wav": "w1.wav", "start_frame": 0, "end_frame": 16},
                          {"source_wav": "w2.wav", "start_frame": 16, "end_frame": 24},
                          {"source_wav": "w1.wav", "start_frame": 24, "end_frame": 40}]}]}), encoding="utf-8")
            w1 = BENCH.read_wav_24k_mono(p / "w1.wav")
            voc = lambda m: w1.copy()
            with self.assertRaisesRegex(BENCH.BenchError, "pre-computed"):
                BENCH.run_benchmark(mp, vocoder_fn=voc, pesq_fn=lambda a, b: 3.5, min_words=1,
                    intelligibility_scores={"asr_measurer_model": "asr_ru", "asr_measurer_sha256": "b" * 64, "whole_ref": 0.95})
            rep = BENCH.run_benchmark(mp, vocoder_fn=voc, pesq_fn=lambda a, b: 3.5, min_words=1,
                intelligibility_scores=_asr_ok(["baza_000"], "\u0431\u0430\u0437\u0430!"),
                dnsmos_nisqa_scores={"xfade_2": {"nisqa_mos_mean": 1.0}})
            self.assertTrue(rep["whole_ref_valid"])
            self.assertEqual((rep["modes"]["xfade_2"]["intelligibility"]["whole_ref"],
                              rep["modes"]["xfade_2"]["dnsmos_nisqa"]["nisqa_mos_mean"]), (1.0, 1.0))
            inv = BENCH.run_benchmark(mp, vocoder_fn=voc, pesq_fn=lambda a, b: 3.5, min_words=1,
                intelligibility_scores=_asr_ok(["baza_000"], "baza_000"))
            self.assertFalse(inv["whole_ref_valid"])
            self.assertEqual((inv["modes"]["whole_ref"]["verdict"], inv["modes"]["xfade_2"]["verdict"],
                              inv["modes"]["xfade_2"]["kill_attribution"]), ("INVALID", "INVALID", None))

    def test_rec126_centered_active_mask_512_and_active_lsd_gate(self) -> None:
        hop = BENCH.HOP_LENGTH
        t = np.arange(40 * hop, dtype=np.float64) / float(BENCH.SAMPLE_RATE_HZ)
        ref = np.zeros(40 * hop, dtype=np.float64)
        ref[12 * hop : 28 * hop] = sum(0.03 * np.sin(2.0 * math.pi * f * t[12 * hop : 28 * hop]) for f in range(300, 6000, 300))
        cand = ref.copy()
        cand[: 6 * hop] = 0.02 * np.sin(2.0 * math.pi * 9800.0 * t[: 6 * hop])
        diag = BENCH.compute_lsd_band_diagnostics(ref, cand)
        self.assertLess(float(diag["lsd_active_db"]), 0.20)
        self.assertGreater(float(diag["lsd_full_db"]), float(diag["lsd_active_db"]) + 1.0)
        # Centered 512-sample mask: narrow burst at sample 0 activates frames {0,1,2} (3), vs 1 if unpadded.
        burst = np.zeros(20 * hop, dtype=np.float64)
        burst[:32] = 0.5
        self.assertEqual(int(BENCH.compute_lsd_band_diagnostics(burst, burst)["active_frames"]), 3)
        self.assertIs(BENCH.require_distinct_measurements, BENCH._require_distinct_measurements)



class TestCtcForcedChoice(unittest.TestCase):
    VOCAB = ["<pad>", "\u0430", "\u0431", "\u0432", "\u0434", "\u0437", "\u043c", "\u043e", "\u0442", "\u043d", "\u0441"]
    BAZA, VAZA = "\u0431\u0430\u0437\u0430", "\u0432\u0430\u0437\u0430"
    DOM, TOM, ANNA = "\u0434\u043e\u043c", "\u0442\u043e\u043c", "\u0430\u043d\u043d\u0430"

    def _sharp_logits(self, seq_tokens: list[str], high: float = 8.0) -> np.ndarray:
        idx = {tok: i for i, tok in enumerate(self.VOCAB)}
        arr = np.full((len(seq_tokens), len(self.VOCAB)), -2.0, dtype=np.float64)
        for t, tok in enumerate(seq_tokens):
            arr[t, idx[tok]] = high
        return arr

    def test_minimal_pairs_baza_vaza_and_dom_tom(self) -> None:
        tm = BENCH._build_ctc_vocab_map(self.VOCAB, 0, len(self.VOCAB))
        cands = [self.BAZA, self.VAZA, self.DOM, self.TOM]
        samples = [
            (self.BAZA, ["<pad>", "\u0431", "\u0430", "\u0437", "\u0430", "<pad>"]),
            (self.VAZA, ["\u0432", "<pad>", "\u0430", "\u0437", "\u0430"]),
            (self.DOM, ["\u0434", "\u0434", "\u043e", "<pad>", "\u043c"]),
            (self.TOM, ["\u0442", "\u043e", "\u043c", "<pad>"]),
        ]
        preds = []
        for exp_w, seq in samples:
            r_raw = BENCH.ctc_forced_choice_utterance(self._sharp_logits(seq), cands, tm, 0, "raw")
            r_norm = BENCH.ctc_forced_choice_utterance(self._sharp_logits(seq), cands, tm, 0, "length_norm")
            self.assertEqual((r_raw["predicted"], r_norm["predicted"]), (exp_w, exp_w))
            self.assertGreater(r_raw["margin"], 5.0)
            preds.append(r_raw["predicted"])
        st = BENCH.compute_ctc_confusion_and_pairs([s[0] for s in samples], preds, [(self.BAZA, self.VAZA), (self.DOM, self.TOM)])
        self.assertEqual((st["accuracy"], len(st["minimal_pairs"]), st["minimal_pairs"][0]["confusions"]), (1.0, 2, 0))

    def test_repeated_chars_ctc_exact_probability(self) -> None:
        import itertools
        lp = BENCH.ctc_log_softmax(np.random.default_rng(12604).normal(size=(4, 3)))
        target = (1, 1)
        exact_ll = BENCH.ctc_forward_log_likelihood(lp, target, blank_id=0)
        tot = 0.0
        for path in itertools.product(range(3), repeat=4):
            out, prev = [], None
            for p in path:
                if p != prev:
                    if p != 0:
                        out.append(p)
                    prev = p
            if tuple(out) == target:
                tot += math.exp(sum(lp[t, path[t]] for t in range(4)))
        self.assertAlmostEqual(exact_ll, math.log(tot), places=10)
        self.assertEqual(BENCH.ctc_forward_log_likelihood(lp[:2], target, blank_id=0), -math.inf)
        tm = BENCH._build_ctc_vocab_map(self.VOCAB, 0, len(self.VOCAB))
        t_anna = BENCH._tokenize_ctc_word(self.ANNA, tm)
        lp_no = BENCH.ctc_log_softmax(self._sharp_logits(["\u0430", "\u043d", "\u043d", "\u0430"]))
        lp_yes = BENCH.ctc_log_softmax(self._sharp_logits(["\u0430", "\u043d", "<pad>", "\u043d", "\u0430"]))
        ll_no = BENCH.ctc_forward_log_likelihood(lp_no, t_anna, 0)
        ll_yes = BENCH.ctc_forward_log_likelihood(lp_yes, t_anna, 0)
        self.assertGreater(ll_yes, ll_no + 5.0)

    def test_fail_closed_invalid_inputs(self) -> None:
        tm = BENCH._build_ctc_vocab_map(self.VOCAB, 0, len(self.VOCAB))
        good = self._sharp_logits(["\u0434", "\u043e", "\u043c"])
        bad_nan = good.copy()
        bad_nan[0, 0] = float("nan")
        for fn in (
            lambda: BENCH._build_ctc_vocab_map([], 0, 0),
            lambda: BENCH._build_ctc_vocab_map(["<pad>", "\u0430", "\u0430"], 0, 3),
            lambda: BENCH._build_ctc_vocab_map(self.VOCAB, 99, len(self.VOCAB)),
            lambda: BENCH._build_ctc_vocab_map(self.VOCAB, True, len(self.VOCAB)),
            lambda: BENCH.ctc_forced_choice_utterance(good, [], tm, 0),
            lambda: BENCH.ctc_forced_choice_utterance(good, [self.DOM, self.DOM], tm, 0),
            lambda: BENCH.ctc_forced_choice_utterance(bad_nan, [self.DOM, self.TOM], tm, 0),
            lambda: BENCH._tokenize_ctc_word("\u044f", tm),
            lambda: BENCH.ctc_forced_choice_utterance(self._sharp_logits(["\u0430"]), [self.BAZA, self.VAZA], tm, 0),
        ):
            with self.assertRaises(BENCH.BenchError):
                fn()

    def test_dual_model_and_whole_ref_90pct_invalid_gate(self) -> None:
        pool = [self.BAZA, self.VAZA, self.DOM, self.TOM]
        seq_m = {
            self.BAZA: ["\u0431", "\u0430", "\u0437", "\u0430"], self.VAZA: ["\u0432", "\u0430", "\u0437", "\u0430"],
            self.DOM: ["\u0434", "\u043e", "\u043c"], self.TOM: ["\u0442", "\u043e", "\u043c"],
        }
        du = BENCH.UnitSpec(Path("a.wav"), 0, 12, False)
        specs = [BENCH.WordSpec(f"w{i:02d}", Path(f"r{i}.wav"), (du,), word_ru=pool[i % 4]) for i in range(10)]

        def _mk(mid: str, wrong_wr: int) -> dict:
            lm = {
                m: {w.word_id: self._sharp_logits(seq_m[pool[(i + 1) % 4] if (m == "whole_ref" and i < wrong_wr) else w.word_ru]).tolist()
                    for i, w in enumerate(specs)}
                for m in BENCH.ASR_RESPONSE_MODES
            }
            return {
                "model_id": mid, "license": "apache-2.0", "model_sha256": "a" * 64,
                "blank_id": 0, "vocab": self.VOCAB, "dictionary": pool, "logits": lm,
            }

        r_bad = BENCH._evaluate_ctc_forced_choice_payload({
            "score_mode": "raw", "minimal_pairs": [[self.BAZA, self.VAZA], [self.DOM, self.TOM]],
            "models": [_mk("bond005/wav2vec2-large-ru-golos", 2), _mk("jonatasgrosman/wav2vec2-large-xlsr-53-russian", 0)],
        }, specs)
        self.assertFalse(r_bad["measurer_valid"])
        self.assertEqual((r_bad["models"][0]["verdict"], r_bad["models"][1]["verdict"]), ("INVALID", "VALID"))
        r_ok = BENCH._evaluate_ctc_forced_choice_payload({
            "score_mode": "raw",
            "models": [_mk("bond005/wav2vec2-large-ru-golos", 1), _mk("jonatasgrosman/wav2vec2-large-xlsr-53-russian", 0)],
        }, specs)
        self.assertTrue(r_ok["measurer_valid"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pcm = BENCH._synth_voiced_24k(150.0, 24 * BENCH.HOP_LENGTH, take=0)
            BENCH.write_pcm16_wav_24k(root / "ref0.wav", pcm)
            BENCH.write_pcm16_wav_24k(root / "donor0.wav", BENCH._synth_voiced_24k(150.0, 24 * BENCH.HOP_LENGTH, take=1))
            mf = root / "m.json"
            units = [
                {"source_wav": "ref0.wav", "start_frame": 0, "end_frame": 12},
                {"source_wav": "donor0.wav", "start_frame": 12, "end_frame": 24},
            ]
            mf.write_text(json.dumps({"words": [
                {"word_id": "w00", "word_ru": self.BAZA, "ref_wav": "ref0.wav", "units": units}
            ]}), encoding="utf-8")
            rep = BENCH.run_benchmark(
                mf, vocoder_fn=lambda mel: pcm[:mel.shape[1] * BENCH.HOP_LENGTH],
                pesq_fn=lambda _r, _d: 3.5, min_words=1, ctc_forced_choice={"models": [{}]},
                ctc_evaluator_fn=lambda _p, _w: {"measurer_valid": False, "models": []},
            )
            self.assertFalse(rep["whole_ref_valid"])
            for mode in BENCH.CONCAT_MODES:
                m = rep["modes"][mode]
                self.assertEqual((m["verdict"], m["invalid_reason"], m["kill_attribution"]),
                                 ("INVALID", "ctc_measurer_whole_ref_below_90pct", None))

    def test_cli_ctc_forced_choice_json_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pcm = BENCH._synth_voiced_24k(150.0, 24 * BENCH.HOP_LENGTH, take=0)
            BENCH.write_pcm16_wav_24k(root / "r.wav", pcm)
            BENCH.write_pcm16_wav_24k(root / "d.wav", BENCH._synth_voiced_24k(150.0, 24 * BENCH.HOP_LENGTH, take=1))
            mf = root / "ok.json"
            units = [
                {"source_wav": "r.wav", "start_frame": 0, "end_frame": 12},
                {"source_wav": "d.wav", "start_frame": 12, "end_frame": 24},
            ]
            mf.write_text(json.dumps({"words": [
                {"word_id": "w0", "word_ru": self.BAZA, "ref_wav": "r.wav", "units": units}
            ]}), encoding="utf-8")
            bad_ctc = root / "bad_ctc.json"
            bad_ctc.write_text(json.dumps({"models": []}), encoding="utf-8")
            buf = io.StringIO()
            parsed = BENCH.parse_manifest(mf, min_words=1)
            with mock.patch.object(BENCH, "parse_manifest", return_value=parsed), mock.patch.object(sys, "stderr", buf):
                rc = BENCH.main([
                    str(mf), "--out-json", str(root / "out.json"),
                    "--vocos-onnx", str(root / "missing.onnx"), "--ctc-forced-choice-json", str(bad_ctc),
                ])
            self.assertEqual(rc, 2)
            self.assertIn("ctc_forced_choice", buf.getvalue())


class TestCtcForcedChoiceFix1(unittest.TestCase):
    def test_vocab_with_both_e_and_yo_and_v_mismatch_and_strict_json_margin(self) -> None:
        import speech_00b_vocos_concat_bench as bench
        vocab = ["<pad>", "\u0435", "\u0451", "\u0434", "\u043e", "\u043c", "\u043b", "\u0441"]
        tmap = bench._build_ctc_vocab_map(vocab, 0, len(vocab))
        self.assertIn("\u0435", tmap)
        self.assertIn("\u0451", tmap)

        # Short T=3 frames: word "dom" (len 3) fits, word "domdom" (len 6) is -inf -> margin must be JSON-safe None
        logits = np.full((3, len(vocab)), -5.0, dtype=np.float64)
        logits[0, tmap["\u0434"]] = 5.0
        logits[1, tmap["\u043e"]] = 5.0
        logits[2, tmap["\u043c"]] = 5.0
        res = bench.ctc_forced_choice_utterance(
            logits, ["\u0434\u043e\u043c", "\u0434\u043e\u043c\u0434\u043e\u043c"], tmap, 0, expected_num_classes=len(vocab)
        )
        self.assertIsNone(res["margin"])
        self.assertTrue(res["second_best_infeasible"])
        dumped = json.dumps({"margin": res["margin"], "second_best_infeasible": res["second_best_infeasible"]}, allow_nan=False)
        self.assertIn('"margin": null', dumped)

        # V != len(vocab) must fail closed
        bad_v = np.zeros((4, len(vocab) + 1), dtype=np.float64)
        with self.assertRaises(bench.BenchError):
            bench.ctc_forced_choice_utterance(
                bad_v, ["\u0434\u043e\u043c", "\u043b\u0435\u0441"], tmap, 0, expected_num_classes=len(vocab)
            )

    def test_license_whisper_malformed_logits_and_minimal_pairs_fail_closed(self) -> None:
        import types
        import speech_00b_vocos_concat_bench as bench
        vocab = ["<pad>", "\u0434", "\u043e", "\u043c", "\u0442"]
        words = [
            types.SimpleNamespace(word_id="w0", word_ru="\u0434\u043e\u043c"),
            types.SimpleNamespace(word_id="w1", word_ru="\u0442\u043e\u043c"),
        ]
        good_mat = np.zeros((5, len(vocab)), dtype=np.float64).tolist()
        good_logits = {m: {"w0": good_mat, "w1": good_mat} for m in bench.ASR_RESPONSE_MODES}
        base_spec = {
            "model_id": "bond005/wav2vec2-large-ru-golos",
            "license": "apache-2.0",
            "vocab": vocab,
            "blank_id": 0,
            "dictionary": ["\u0434\u043e\u043c", "\u0442\u043e\u043c"],
            "logits": good_logits,
        }
        # Strict JSON serialization on model output must succeed with allow_nan=False
        short_mat = np.zeros((3, len(vocab)), dtype=np.float64).tolist()
        short_logits = {m: {"w0": short_mat, "w1": short_mat} for m in bench.ASR_RESPONSE_MODES}
        rep_short = bench.evaluate_ctc_forced_choice_model(
            dict(base_spec, dictionary=["\u0434\u043e\u043c", "\u0442\u043e\u043c", "\u0434\u043e\u043c\u0434\u043e\u043c"], logits=short_logits),
            words,
        )
        json.dumps(rep_short, allow_nan=False)
        # Whisper forbidden
        sp_w = dict(base_spec, model_id="openai/whisper-small")
        with self.assertRaises(bench.BenchError):
            bench.evaluate_ctc_forced_choice_model(sp_w, words)
        # Non-apache license forbidden
        sp_l = dict(base_spec, license="cc-by-sa-3.0")
        with self.assertRaises(bench.BenchError):
            bench.evaluate_ctc_forced_choice_model(sp_l, words)
        # Ragged/bool logits raise BenchError (not ValueError/TypeError)
        bad_logits = {m: {"w0": [[1.0, 2.0], [1.0]], "w1": good_mat} for m in bench.ASR_RESPONSE_MODES}
        with self.assertRaises(bench.BenchError):
            bench.evaluate_ctc_forced_choice_model(dict(base_spec, logits=bad_logits), words)
        bool_logits = {m: {"w0": [[True, False, True, False, True]] * 4, "w1": good_mat} for m in bench.ASR_RESPONSE_MODES}
        with self.assertRaises(bench.BenchError):
            bench.evaluate_ctc_forced_choice_model(dict(base_spec, logits=bool_logits), words)
        # Invalid minimal_pairs raises BenchError
        with self.assertRaises(bench.BenchError):
            bench.compute_ctc_confusion_and_pairs(["\u0434\u043e\u043c"], ["\u0434\u043e\u043c"], minimal_pairs=123)  # type: ignore[arg-type]
        with self.assertRaises(bench.BenchError):
            bench.compute_ctc_confusion_and_pairs(["\u0434\u043e\u043c"], ["\u0434\u043e\u043c"], minimal_pairs=[(1, 2)])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main(verbosity=2)
