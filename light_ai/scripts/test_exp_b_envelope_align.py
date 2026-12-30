#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for exp_b_envelope_align.py."""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_b_envelope_align as align  # noqa: E402


def _make_am(n: int, sr: int = 24000, use_cos: bool = False) -> list:
    bursts = ((0.06, 0.014, 0.9), (0.11, 0.010, 0.65), (0.17, 0.018, 1.0), (0.24, 0.012, 0.75), (0.30, 0.015, 0.85))
    out = []
    for i in range(n):
        t = float(i) / float(sr)
        env = 0.05 + sum(a * math.exp(-0.5 * ((t - c) / w) ** 2) for c, w, a in bursts)
        p1, p2 = 2.0 * math.pi * 620.0 * t, 2.0 * math.pi * 1380.0 * t
        car = (0.7 * math.cos(p1) + 0.3 * math.cos(p2)) if use_cos else (0.7 * math.sin(p1) + 0.3 * math.sin(p2))
        out.append(0.5 * env * car)
    return out


def _shift(sig: list, lag: int) -> list:
    n = len(sig)
    return ([0.0] * lag + sig[: n - lag]) if lag >= 0 else (sig[-lag:] + [0.0] * (-lag))


def _write_wav(path: Path, samples: list, sr: int = 24000) -> None:
    ints = [int(round(max(-1.0, min(0.999969, s)) * 32767.0)) for s in samples]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<" + "h" * len(ints), *ints))


class TestExpBEnvelopeAlign(unittest.TestCase):
    def test_phase_inversion_and_quadrature_invariance(self) -> None:
        sr, n = 24000, 9600
        ref = _make_am(n, sr=sr, use_cos=False)
        quad = _make_am(n, sr=sr, use_cos=True)
        inv = [-1.0 * x for x in ref]
        self.assertLess(sum(a * b for a, b in zip(ref, inv)), 0.0)
        for true_lag in (0, 72, -120):
            for mode, base in (("inv180", inv), ("quad_cos_inv", [-1.0 * x for x in quad])):
                with self.subTest(mode=mode, true_lag=true_lag):
                    res = align.estimate_envelope_lag_samples(ref, _shift(base, true_lag), sample_rate=sr)
                    self.assertLessEqual(abs(res["lag_samples"] - true_lag), 24)
                    self.assertGreater(res["peak_corr"], 0.95)
                    self.assertLessEqual(res["peak_corr"], 1.0)
                    self.assertEqual(len(res["aligned_ref_slice"]), len(res["aligned_cand_slice"]))

    def test_sign_slices_and_log_compress(self) -> None:
        sr, n = 24000, 9600
        ref = _make_am(n, sr=sr, use_cos=False)
        rp = align.estimate_envelope_lag_samples(ref, _shift(ref, 72), sample_rate=sr, log_compress=True)
        self.assertEqual(rp["lag_samples"], 72)
        self.assertAlmostEqual(rp["lag_ms"], 3.0, places=6)
        self.assertEqual(rp["aligned_ref_slice"], rp["aligned_cand_slice"])
        rn = align.estimate_envelope_lag_samples(ref, _shift(ref, -120), sample_rate=sr)
        self.assertEqual(rn["lag_samples"], -120)
        self.assertAlmostEqual(rn["lag_ms"], -5.0, places=6)
        self.assertEqual(rn["aligned_ref_slice"], rn["aligned_cand_slice"])
        sig = [0.5] * 48 + [0.0] * 48
        el = align.compute_rms_envelope(sig, 48, 48, False)
        eg = align.compute_rms_envelope(sig, 48, 48, True)
        self.assertAlmostEqual(el[0], 0.5, places=9)
        self.assertEqual(el[1], 0.0)
        self.assertAlmostEqual(eg[0], math.log(0.5 + 1.0e-6), places=9)
        self.assertAlmostEqual(eg[1], math.log(1.0e-6), places=9)

    def test_fail_closed_invalid_inputs(self) -> None:
        good = _make_am(2400)
        for fn in (
            lambda: align.compute_rms_envelope([]),
            lambda: align.compute_rms_envelope([0.1] * 20, 48),
            lambda: align.compute_rms_envelope([0.1] * 48 + [float("nan")], 48, 24),
            lambda: align.estimate_envelope_lag_samples(good, [float("inf")] * len(good)),
            lambda: align.estimate_envelope_lag_samples([0.0] * 2400, good),
            lambda: align.estimate_envelope_lag_samples([0.5] * 2400, [0.5] * 2400),
            lambda: align.estimate_envelope_lag_samples([0.1] * 60, [0.1] * 60),
        ):
            with self.assertRaises(ValueError):
                fn()

    def test_cli_wav_dry_run_atomic_0644_and_symlinks(self) -> None:
        sr = 24000
        ref = _make_am(7200, sr=sr, use_cos=False)
        cand = _shift([-1.0 * x for x in ref], 72)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rw, cw, oj = root / "ref.wav", root / "cand.wav", root / "out.json"
            _write_wav(rw, ref, sr)
            _write_wav(cw, cand, sr)
            buf = io.StringIO()
            deps = align.AlignDeps(stdout=buf, stderr=io.StringIO())
            self.assertEqual(align.main(["--ref", str(rw), "--cand", str(cw), "--json-out", str(oj), "--dry-run"], deps), 0)
            self.assertFalse(oj.exists())
            self.assertLessEqual(abs(json.loads(buf.getvalue())["lag_samples"] - 72), 24)

            deps2 = align.AlignDeps(stdout=io.StringIO(), stderr=io.StringIO())
            self.assertEqual(align.main(["--ref", str(rw), "--cand", str(cw), "--json-out", str(oj)], deps2), 0)
            self.assertEqual(stat.S_IMODE(os.lstat(str(oj)).st_mode), 0o644)
            self.assertEqual([p.name for p in root.iterdir() if p.name.endswith(".tmp")], [])

            rl, ol = root / "rl.wav", root / "ol.json"
            os.symlink(str(rw), str(rl))
            os.symlink(str(oj), str(ol))
            self.assertEqual(align.main(["--ref", str(rl), "--cand", str(cw), "--dry-run"], deps2), 1)
            self.assertEqual(align.main(["--ref", str(rw), "--cand", str(cw), "--json-out", str(ol)], deps2), 1)
            bw = root / "bad_sr.wav"
            _write_wav(bw, cand, 16000)
            self.assertEqual(align.main(["--ref", str(rw), "--cand", str(bw), "--dry-run"], deps2), 1)
            self.assertEqual(align.main(["--ref", str(rw), "--cand", str(cw)], deps2), 2)


if __name__ == "__main__":
    unittest.main()
