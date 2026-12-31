#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Synthetic 30-word x 24-heldout-speaker test of the MSWC-ru C2 pilot runner (W2-1)."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import shutil
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from typing import Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_mswc_ru_30w_pilot as PILOT  # noqa: E402

WORDS = tuple(f"{stem}_{i:03d}" for i, stem in enumerate((
    "baza", "vaza", "dom", "tom", "kot", "kod", "luk", "lug", "mak", "rak", "syr", "shar", "zhar", "sad", "sud",
    "nos", "noch", "den", "pen", "gora", "kora", "luna", "lupa", "reka", "ruka", "sok", "som", "zub", "sup", "zima")))
SPEAKERS = 36  # the packer holds out 24, the other 12 train
TAKES_PER_SPEAKER = 32  # 24 * 32 = 768 heldout utterances, the C2 floor
FRAMES, DIM = 20, 16


def _write_wav(path: Path, duration_sec: float, freq_hz: float) -> None:
    n = int(round(duration_sec * 16000))
    quiet = n // 4
    samples = [
        int(round((40.0 if i < quiet or i >= n - quiet else 9000.0) * math.sin(2.0 * math.pi * freq_hz * i / 16000.0)))
        for i in range(n)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack(f"<{n}h", *samples))


def _build_fixture(root: Path) -> None:
    rng = random.Random(0x3024)
    protos = [[[rng.gauss(0.0, 1.0) for _ in range(DIM)] for _ in range(5)] for _ in WORDS]
    silence = [rng.gauss(0.0, 1.0) for _ in range(DIM)]
    feats: Dict[str, List[List[float]]] = {}
    for s in range(SPEAKERS):
        gender = "female" if s % 2 == 0 else "male"
        spk = f"spk{s:02d}"
        for take in range(TAKES_PER_SPEAKER):
            w = take % len(WORDS)
            utt = f"{spk}_{WORDS[w]}_t{take:02d}"
            freq = 200.0 + 41.0 * s + 3.7 * take
            _write_wav(root / "wavs" / gender / spk / f"ses_{spk}" / WORDS[w] / f"{utt}.wav", (0.30, 0.45, 0.70)[take % 3], freq)
            feats[utt] = [
                [v + rng.gauss(0.0, 0.02) for v in (silence if t < 5 or t >= 15 else protos[w][(t - 5) // 2])]
                for t in range(FRAMES)
            ]
    (root / "feats").mkdir()
    for name, layer in (("distilhubert", 2), ("hubert_base", 6)):
        doc: Dict[str, object] = {"_meta": {"model_rev": "pinned", "layer_idx": layer, "sample_rate_hz": 16000}}
        doc.update(feats)
        (root / "feats" / f"{name}.json").write_text(json.dumps(doc), encoding="ascii")


class TestMswcRu30wPilot(unittest.TestCase):
    root: Path

    @classmethod
    def setUpClass(cls) -> None:
        base = Path.cwd() / "artifacts"  # the output guard rejects /tmp
        base.mkdir(exist_ok=True)
        cls.root = Path(tempfile.mkdtemp(prefix="test_mswc_pilot_", dir=str(base)))
        _build_fixture(cls.root)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(str(cls.root))

    def _run(self, out: Path, *extra: str) -> int:
        return PILOT.main([
            "--wav-dir", str(self.root / "wavs"), "--ssl-features-dir", str(self.root / "feats"),
            "--output-dir", str(out), "--seeds", "1", "--allow-missing-emmc-dev", *extra,
        ])

    def test_end_to_end_pass_with_missing_reference_and_deterministic_summary(self) -> None:
        out = self.root / "out"
        encoders = ("--encoders", "distilhubert,hubert_base,mhubert_147")
        self.assertEqual(self._run(out, *encoders), 0)
        first = (out / "pilot_summary.json").read_bytes()
        summary = json.loads(first)
        self.assertEqual((summary["verdict"], summary["primary_geometry"], summary["vad_source"]), ("PASS", "5x256/24", "wav_energy"))
        self.assertEqual((summary["heldout_speakers"], summary["heldout_utts"]), (24, 768))
        manifest = (out / "speech_00c2_manifest.csv").read_bytes()
        self.assertEqual(summary["manifest_sha256"], hashlib.sha256(manifest).hexdigest())
        for name in ("distilhubert", "hubert_base"):
            row = summary["encoders"][name]
            self.assertEqual((row["status"], row["reference_only"], row["top1"]), ("OK", False, 1.0))
            self.assertGreaterEqual(row["sdr_gap"], 0.40)
            self.assertLessEqual(row["shuffled_top1_max"], 0.10)
        self.assertEqual(
            summary["encoders"]["mhubert_147"],
            {"reference_only": True, "status": "SKIPPED", "status_reason": "features_file_missing"},
        )
        self.assertEqual(self._run(out, *encoders), 0)
        self.assertEqual((out / "pilot_summary.json").read_bytes(), first)

    def test_banned_missing_encoder_tmp_output_and_29_words_fail_closed(self) -> None:
        out = self.root / "rejected"
        for encoders in ("distilhubert,hubert_base,whisper", "distilhubert,hubert_base,wavlm", "distilhubert"):
            self.assertEqual(self._run(out, "--encoders", encoders), 2)
        self.assertEqual(self._run(Path("/tmp/mswc_pilot_forbidden")), 2)
        cand = out / "candidates29.csv"
        out.mkdir(exist_ok=True)
        rows = []
        for wav in sorted((self.root / "wavs").rglob("*.wav")):
            gender, spk, ses, word, _ = wav.relative_to(self.root / "wavs").parts
            rows.append((wav.stem, WORDS[0] if word == WORDS[1] else word, spk, ses, gender,
                         wav.relative_to(self.root / "wavs").as_posix(), "CC-BY-4.0"))
        with cand.open("w", encoding="ascii", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(PILOT.PACKER.CANDIDATE_COLUMNS)
            writer.writerows(rows)
        self.assertEqual(self._run(out, "--candidates-csv", str(cand)), 2)
        self.assertFalse((out / "pilot_summary.json").exists())


if __name__ == "__main__":
    unittest.main()
