#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for exp_b_audio_qc.py (K-56 Task 3)."""

from __future__ import annotations

import importlib.util
import io
import json
import math
import os
from pathlib import Path
import random
import stat
import struct
import sys
import tempfile
import unittest
import wave

_MOD_PATH = Path(__file__).resolve().parent / "exp_b_audio_qc.py"
_SPEC = importlib.util.spec_from_file_location("exp_b_audio_qc", _MOD_PATH)
assert _SPEC is not None and _SPEC.loader is not None
mod = importlib.util.module_from_spec(_SPEC)
sys.modules["exp_b_audio_qc"] = mod
_SPEC.loader.exec_module(mod)


def _write_pcm16_wav(path: Path, samples: list, sr: int = 24000, ch: int = 1, sw: int = 2) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(sw)
        wf.setframerate(sr)
        if sw == 2:
            ints = [max(-32768, min(32767, int(round(x * 32768.0)))) for x in samples]
            wf.writeframes(struct.pack(f"<{len(ints)}h", *ints))
        else:
            wf.writeframes(bytes([128] * len(samples)))


class TestExpBAudioQc(unittest.TestCase):
    def test_native_24k_broadband_pass_and_bandlimited_16k_fail(self) -> None:
        sr = 24000
        n = 12000
        rng = random.Random(42)
        native = [
            0.14 * math.sin(2.0 * math.pi * 1800.0 * i / sr)
            + 0.05 * math.sin(2.0 * math.pi * 9800.0 * i / sr)
            + 0.01 * rng.uniform(-1.0, 1.0)
            for i in range(n)
        ]
        bandlimited = [
            0.18 * math.sin(2.0 * math.pi * 1500.0 * i / sr)
            + 0.12 * math.sin(2.0 * math.pi * 3000.0 * i / sr)
            for i in range(n)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p_ok = Path(tmp) / "native24k.wav"
            p_bl = Path(tmp) / "upsampled16k.wav"
            _write_pcm16_wav(p_ok, native, sr=sr)
            _write_pcm16_wav(p_bl, bandlimited, sr=sr)

            rc_ok, rep_ok = mod.run_qc(p_ok, stdout=io.StringIO())
            self.assertEqual(rc_ok, 0)
            self.assertEqual(rep_ok["status"], "PASS")
            self.assertEqual(rep_ok["flags"], [])
            self.assertFalse(rep_ok["upsample"]["suspected"])

            rc_bl, rep_bl = mod.run_qc(p_bl, stdout=io.StringIO())
            self.assertEqual(rc_bl, 1)
            self.assertEqual(rep_bl["status"], "FAIL")
            self.assertIn("BANDLIMITED_16K_UPSAMPLE_SUSPECTED", rep_bl["flags"])

    def test_clipping_and_wrong_sample_rate_fail(self) -> None:
        sr = 24000
        clipped = [0.999 * math.sin(2.0 * math.pi * 2000.0 * i / sr) for i in range(12000)]
        with tempfile.TemporaryDirectory() as tmp:
            p_clip = Path(tmp) / "clip.wav"
            p_16k = Path(tmp) / "sr16k.wav"
            _write_pcm16_wav(p_clip, clipped, sr=sr)
            _write_pcm16_wav(p_16k, [0.1] * 8000, sr=16000)

            rc, rep = mod.run_qc(p_clip, stdout=io.StringIO())
            self.assertEqual(rc, 1)
            self.assertIn("CLIPPING_DETECTED", rep["flags"])

            with self.assertRaises(mod.AudioQcError):
                mod.read_wav_pcm16_mono_24k(p_16k)

    def test_estimate_sample_lag_plus17_and_minus23(self) -> None:
        rng = random.Random(7)
        ref = [rng.uniform(-0.5, 0.5) for _ in range(5000)]
        cand_p17 = [0.0] * 17 + ref[:-17]
        cand_m23 = ref[23:] + [0.0] * 23

        lag_p, corr_p = mod.estimate_sample_lag(ref, cand_p17, max_lag_samples=60)
        self.assertEqual(lag_p, 17)
        self.assertGreater(corr_p, 0.999)

        lag_m, corr_m = mod.estimate_sample_lag(ref, cand_m23, max_lag_samples=60)
        self.assertEqual(lag_m, -23)
        self.assertGreater(corr_m, 0.999)

    def test_symlink_refusal_atomic_0644_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_p = root / "ok.wav"
            samples, _ = mod._make_dry_run_signal()
            _write_pcm16_wav(wav_p, samples)

            sym_wav = root / "sym.wav"
            sym_wav.symlink_to(wav_p)
            with self.assertRaises(mod.AudioQcError):
                mod.read_wav_pcm16_mono_24k(sym_wav)

            out_p = root / "qc.json"
            rc, rep = mod.run_qc(wav_p, out_path=out_p, stdout=io.StringIO())
            self.assertEqual(rc, 0)
            self.assertEqual(rep["status"], "PASS")
            self.assertEqual(stat.S_IMODE(os.lstat(out_p).st_mode), 0o644)

            sym_out = root / "sym_out.json"
            sym_out.symlink_to(out_p)
            with self.assertRaises(mod.AudioQcError):
                mod.write_text_atomic_0644(sym_out, "{}\n")

            buf = io.StringIO()
            rc_dry, _ = mod.run_qc(None, out_path=root / "no_write.json", dry_run=True, stdout=buf)
            self.assertEqual(rc_dry, 0)
            self.assertFalse((root / "no_write.json").exists())
            self.assertEqual(json.loads(buf.getvalue())["status"], "PASS")


    def test_empty_truncated_stereo_8bit_wav_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_empty = root / "empty.wav"
            p_empty.write_bytes(b"")
            with self.assertRaises(mod.AudioQcError):
                mod.read_wav_pcm16_mono_24k(p_empty)

            p_trunc = root / "trunc.wav"
            p_trunc.write_bytes(b"RIFF\x10\x00\x00\x00WAVEfmt ")
            with self.assertRaises(mod.AudioQcError):
                mod.read_wav_pcm16_mono_24k(p_trunc)

            p_stereo = root / "stereo.wav"
            _write_pcm16_wav(p_stereo, [0.1] * 24000, sr=24000, ch=2, sw=2)
            with self.assertRaises(mod.AudioQcError):
                mod.read_wav_pcm16_mono_24k(p_stereo)

            p_8bit = root / "pcm8.wav"
            _write_pcm16_wav(p_8bit, [0.1] * 12000, sr=24000, ch=1, sw=1)
            with self.assertRaises(mod.AudioQcError):
                mod.read_wav_pcm16_mono_24k(p_8bit)

            # main() returns 1 cleanly (no uncaught traceback) on 0-byte WAV
            self.assertEqual(mod.main(["--wav", str(p_empty)]), 1)

    def test_non_finite_samples_emit_valid_fail_json_and_di_hooks(self) -> None:
        _, meta = mod._make_dry_run_signal()
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_val=bad_val):
                bad_sig = [0.1] * 6000 + [bad_val] + [0.1] * 5999
                written: list = []
                rc, rep = mod.run_qc(
                    Path("mem.wav"),
                    ref_wav_path=Path("ref.wav"),
                    out_path=Path("out.json"),
                    read_wav_fn=lambda _p: (bad_sig, meta),
                    write_text_fn=lambda _p, c: written.append(c),
                    stdout=io.StringIO(),
                )
                self.assertEqual(rc, 1)
                self.assertEqual(rep["status"], "FAIL")
                self.assertIn("NON_FINITE_SAMPLE", rep["flags"])
                self.assertEqual(len(written), 1)
                parsed = json.loads(written[0])
                self.assertEqual(parsed["status"], "FAIL")

    def test_ref_wav_cli_thresholds_param_guards_and_symlinks(self) -> None:
        samples, meta = mod._make_dry_run_signal()
        # DURATION_TOO_SHORT, RMS_BELOW_MIN, RMS_ABOVE_MAX
        rep_short = mod.evaluate_audio_qc(samples[:2000], meta)
        self.assertIn("DURATION_TOO_SHORT", rep_short["flags"])
        rep_quiet = mod.evaluate_audio_qc([1.0e-5] * 12000, meta)
        self.assertIn("RMS_BELOW_MIN", rep_quiet["flags"])
        rep_loud = mod.evaluate_audio_qc([0.75] * 12000, meta)
        self.assertIn("RMS_ABOVE_MAX", rep_loud["flags"])

        # Parameter guards
        with self.assertRaises(mod.AudioQcError):
            mod.detect_bandlimited_upsample(samples, frame_size=1)
        with self.assertRaises(mod.AudioQcError):
            mod.detect_bandlimited_upsample(samples, hop_size=0)
        with self.assertRaises(mod.AudioQcError):
            mod.detect_bandlimited_upsample(samples, active_rms_floor=-0.1)
        with self.assertRaises(mod.AudioQcError):
            mod.estimate_sample_lag(samples, samples, max_window_samples=0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_ref = root / "ref.wav"
            p_cand = root / "cand.wav"
            _write_pcm16_wav(p_ref, samples)
            _write_pcm16_wav(p_cand, [0.0] * 10 + samples[:-10])
            rc, rep = mod.run_qc(p_cand, ref_wav_path=p_ref, stdout=io.StringIO())
            self.assertEqual(rc, 0)
            self.assertEqual(rep["lag"]["lag_samples"], 10)

            # Dry-run rejects symlink leaf & symlink ancestor dir
            sym_leaf = root / "sym_leaf.json"
            sym_leaf.symlink_to(p_ref)
            with self.assertRaises(mod.AudioQcError):
                mod.run_qc(None, out_path=sym_leaf, dry_run=True, stdout=io.StringIO())
            sym_dir = root / "sym_dir"
            sym_dir.symlink_to(root)
            with self.assertRaises(mod.AudioQcError):
                mod.write_text_atomic_0644(sym_dir / "x.json", "{}\n")

        # main() dry-run passes and missing args fails cleanly
        self.assertEqual(mod.main(["--dry-run"]), 0)
        self.assertEqual(mod.main([]), 1)


if __name__ == "__main__":
    unittest.main()
