#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Synthetic tests of the Experiment B same-word bundle builder (no corpus, no model weights)."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unittest

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_exp_b_ruslan_bundle as B  # noqa: E402

BAZA = "\u0431\u0430\u0437\u0430"
VAZA = "\u0432\u0430\u0437\u0430"
TORT = "\u0442\u043e\u0440\u0442"
CONSONANTS = "\u0431\u0432\u0433\u0434\u043c\u043d"
VOWELS = "\u0430\u043e\u0443\u0438"
CHAR_S = 0.1
GAP_S = 0.1


def make_words(n: int) -> List[str]:
    """CVCV words; consecutive ones differ in a single vowel, so minimal pairs are plentiful."""
    return [a + "\u0430" + b + v for a in CONSONANTS for b in CONSONANTS for v in VOWELS][:n]


def pairless_words(n: int) -> List[str]:
    """Words that differ from each other in two or more letters."""
    letters = CONSONANTS + "\u043a\u043b\u043f\u0440"
    return [letters[i] + "\u0430" + letters[j] + "\u043e" + letters[(i + j) % 10] + "\u0443" for i in range(10) for j in range(10)][:n]


def voice(duration_s: float, rate: int, seed: int) -> np.ndarray:
    """Harmonic voice with breath noise over the whole band."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(round(duration_s * rate))) / float(rate)
    f0 = 110.0 + 3.0 * (seed % 5)
    sig = sum(np.sin(2.0 * math.pi * f0 * k * t + k * seed) / k for k in range(1, 20))
    return 0.08 * sig * (1.0 + 0.3 * np.sin(2.0 * math.pi * 5.0 * t)) + 0.01 * rng.standard_normal(t.size)


def wav_bytes(pcm: np.ndarray, rate: int, *, tag: int = 1, bits: int = 16, channels: int = 1) -> bytes:
    data = pcm.astype("<f4").tobytes() if tag == 3 else np.round(pcm * 32767.0).astype("<i2").tobytes()
    block = channels * bits // 8
    fmt = struct.pack("<HHIIHH", tag, channels, rate, rate * block, block, bits)
    body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def make_spans(tokens: Sequence[str], char_s: float = CHAR_S) -> List[B.WordSpan]:
    out: List[B.WordSpan] = []
    t = GAP_S
    for word in tokens:
        chars = tuple((t + i * char_s, t + (i + 1) * char_s) for i in range(len(word)))
        out.append(B.WordSpan(word, chars, -0.1))
        t = chars[-1][1] + GAP_S
    return out


class Corpus:
    """Synthetic corpus: every word is spoken in `takes` utterances of three words."""

    def __init__(self, words: Sequence[str], *, takes: int = 2, rate: int = 24000, char_s: float = CHAR_S, speakers: int = 1) -> None:
        self.spans: Dict[str, List[B.WordSpan]] = {}
        self.utts: List[B.Utterance] = []
        self.pcm: Dict[str, np.ndarray] = {}
        self.rate = rate
        for take in range(takes):
            for i in range(0, len(words), 3):
                tokens = list(words[i:i + 3])
                uid = f"utt_{take}_{i:03d}"
                spans = make_spans(tokens, char_s)
                self.spans[uid] = spans
                self.pcm[uid] = voice(spans[-1].char_s[-1][1] + GAP_S, rate, 1000 * take + i)
                self.utts.append(B.Utterance(
                    uid, f"spk_{take % speakers}", " ".join(tokens), lambda u=uid: (self.pcm[u], self.rate),
                ))

    def align(self, utt: B.Utterance, tokens: Sequence[str]) -> Optional[List[B.WordSpan]]:
        return self.spans[utt.utt_id]

    def build(self, out_dir: Path, **kw: Any) -> Dict[str, Any]:
        return B.build_bundle(
            self.utts, self.align, out_dir, license_spdx="CC0-1.0", dataset_source="synthetic", aligner_id="synthetic", **kw,
        )


class TestWholeWords(unittest.TestCase):
    def test_part_of_a_longer_word_is_not_a_word(self) -> None:
        longer = "\u0432\u044b" + TORT + "\u043e\u0432\u0430\u0442\u044c"
        self.assertIn(TORT, longer)
        self.assertEqual(B.whole_words(longer), [longer])
        self.assertEqual(B.whole_words(TORT + ", " + longer + "!"), [TORT, longer])
        # Longer than the limit: dropped whole, never cut to 15 letters.
        self.assertEqual(B.whole_words(TORT * 4), [])

    def test_stress_marks_do_not_split_a_word(self) -> None:
        word = "\u0442\u0440\u0435\u0432\u043e\u0436\u043d\u044b\u043c"
        for mark in ("+", "\u0301"):
            at = 4 if mark == "+" else 5
            self.assertEqual(B.whole_words(word[:at] + mark + word[at:]), [word])
        self.assertEqual(B.whole_words("+" + BAZA), [BAZA])

    def test_neighbours_digits_latin_and_hyphens(self) -> None:
        self.assertEqual(B.whole_words(BAZA + "7"), [])
        self.assertEqual(B.whole_words("x" + BAZA), [])
        self.assertEqual(B.whole_words(BAZA + "-" + VAZA), [])
        self.assertEqual(B.whole_words(BAZA.upper() + " - " + VAZA), [BAZA, VAZA])
        self.assertEqual(B.whole_words("\u0451\u043b\u043a\u0430"), ["\u0435\u043b\u043a\u0430"])
        self.assertIsNone(B.alignment_tokens(BAZA + " 7"))
        self.assertEqual(B.alignment_tokens("\u0438 " + BAZA), ["\u0438", BAZA])

    def test_minimal_pairs_are_disjoint_and_differ_in_one_letter(self) -> None:
        pairs = B.find_minimal_pairs({w: 2 for w in make_words(40)}, 100)
        members = [w for p in pairs for w in p]
        self.assertEqual(len(members), len(set(members)))
        self.assertGreaterEqual(len(pairs), 10)
        self.assertTrue(all(B.is_minimal_pair(a, b) for a, b in pairs))
        self.assertFalse(B.is_minimal_pair(BAZA, BAZA))
        self.assertFalse(B.is_minimal_pair(BAZA, BAZA + "\u0430"))


class TestAudio(unittest.TestCase):
    def test_source_rate_gate(self) -> None:
        for rate in (24000, 48000):
            B.check_source_rate(rate, False, "u")
        B.check_source_rate(44100, True, "u")
        for rate, allow in ((44100, False), (16000, True), (22050, True), (32000, True)):
            with self.assertRaises(B.BundleError):
                B.check_source_rate(rate, allow, "u")

    def test_wav_decoder_accepts_pcm16_and_float32_only(self) -> None:
        pcm = voice(0.1, 24000, 1)
        for tag, bits in ((1, 16), (3, 32)):
            got, rate = B.decode_wav_bytes(wav_bytes(pcm, 24000, tag=tag, bits=bits), "u")
            self.assertEqual(rate, 24000)
            np.testing.assert_allclose(got, pcm, atol=1e-4)
        good = wav_bytes(pcm, 24000)
        for bad in (wav_bytes(pcm, 24000, channels=2), wav_bytes(pcm, 24000, tag=85), good[:-10], b"ID3" + good, good[:20]):
            with self.assertRaises(B.BundleError):
                B.decode_wav_bytes(bad, "u")

    def test_resampler_keeps_the_band_and_removes_aliases(self) -> None:
        for rate in (44100, 48000):
            t = np.arange(rate) / float(rate)
            out_t = np.arange(24000) / 24000.0
            keep = B.resample_sinc(0.5 * np.sin(2 * math.pi * 1000.0 * t), rate, 24000)
            np.testing.assert_allclose(keep[500:-500], 0.5 * np.sin(2 * math.pi * 1000.0 * out_t)[500:-500], atol=1e-3)
            alias = B.resample_sinc(0.5 * np.sin(2 * math.pi * 15000.0 * t), rate, 24000)
            self.assertLess(float(np.max(np.abs(alias[500:-500]))), 1e-3)
            whole = B.resample_sinc(t, rate, 24000)
            np.testing.assert_array_equal(B.resample_sinc(t, rate, 24000, 100, 50), whole[100:150])

    def test_upsampling_is_refused_and_detected(self) -> None:
        with self.assertRaises(B.BundleError):
            B.resample_sinc(np.zeros(100), 16000, 24000)
        native = voice(1.0, 24000, 3)
        self.assertLess(B.cliff_drop_db(native, 24000), B.MAX_CLIFF_DROP_DB)
        spec = np.fft.rfft(native)
        spec[np.fft.rfftfreq(native.size, 1.0 / 24000) > 8000.0] = 0.0
        upsampled = np.round(np.fft.irfft(spec, native.size) * 32768.0) / 32768.0
        self.assertGreater(B.cliff_drop_db(upsampled, 24000), B.MAX_CLIFF_DROP_DB)
        corpus = Corpus(make_words(66))
        corpus.pcm = {k: self._low_band(v) for k, v in corpus.pcm.items()}
        with tempfile.TemporaryDirectory() as td, self.assertRaisesRegex(B.BundleError, "upsampled from 16 kHz"):
            corpus.build(Path(td))

    @staticmethod
    def _low_band(pcm: np.ndarray) -> np.ndarray:
        spec = np.fft.rfft(pcm)
        spec[np.fft.rfftfreq(pcm.size, 1.0 / 24000) > 8000.0] = 0.0
        return np.fft.irfft(spec, pcm.size)


class TestAlignment(unittest.TestCase):
    VOCAB = {"|": 1, "\u0430": 2, "\u0431": 3, "\u0437": 4}

    def _log_probs(self, frames: Sequence[int]) -> np.ndarray:
        probs = np.full((len(frames), 5), 0.01)
        probs[np.arange(len(frames)), frames] = 0.96
        return np.log(probs)

    def test_viterbi_recovers_character_times(self) -> None:
        #         _  b  b  a  _  z  a  |  _  a  _  a  _
        frames = [0, 3, 3, 2, 0, 4, 2, 1, 0, 2, 0, 2, 0]
        tokens = [BAZA, "\u0430\u0430"]
        spans = B.ctc_forced_align(self._log_probs(frames), tokens, self.VOCAB, 0, 1, 1.3)
        assert spans is not None
        B.check_spans("u", spans, tokens)
        np.testing.assert_allclose(spans[0].char_s, [(0.1, 0.3), (0.3, 0.4), (0.5, 0.6), (0.6, 0.7)], atol=1e-9)
        np.testing.assert_allclose(spans[1].char_s, [(0.9, 1.0), (1.1, 1.2)], atol=1e-9)
        self.assertAlmostEqual(spans[0].score, math.log(0.96), places=4)
        # Saving loses nothing: a rebuild from saved alignments sees the same numbers.
        odd = B.ctc_forced_align(self._log_probs(frames), tokens, self.VOCAB, 0, 1, 1.0 / 7.0)
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "a.jsonl").write_text(B.dump_alignments("m", {"u": odd}), encoding="utf-8")
            self.assertEqual(B.load_alignments(Path(td) / "a.jsonl")[1]["u"], odd)

    def test_unknown_letter_or_too_few_frames_is_not_aligned(self) -> None:
        lp = self._log_probs([0, 3, 2])
        self.assertIsNone(B.ctc_forced_align(lp, [VAZA], self.VOCAB, 0, 1, 1.0))
        self.assertIsNone(B.ctc_forced_align(lp, [BAZA], self.VOCAB, 0, 1, 1.0))

    def test_saved_alignments_round_trip_and_mismatch_is_fatal(self) -> None:
        spans = make_spans([BAZA, VAZA])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "a.jsonl"
            path.write_text(B.dump_alignments("m", {"u1": spans, "u2": None}), encoding="utf-8")
            aligner_id, got = B.load_alignments(path)
            self.assertEqual(aligner_id, "m")
            self.assertIsNone(got["u2"])
            B.check_spans("u1", got["u1"] or [], [BAZA, VAZA])
            path.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(B.BundleError):
                B.load_alignments(path)
        with self.assertRaises(B.BundleError):
            B.check_spans("u1", spans, [BAZA, BAZA])
        with self.assertRaises(B.BundleError):
            B.check_spans("u1", spans[::-1], [VAZA, BAZA])


class TestTakes(unittest.TestCase):
    def _cut(self, char_s: float) -> Tuple[Optional[B.Take], str]:
        spans = make_spans([BAZA, VAZA], char_s)
        pcm = voice(spans[-1].char_s[-1][1] + GAP_S, 24000, 5)
        utt = B.Utterance("u", "s", "", lambda: (pcm, 24000))
        return B.cut_take(utt, pcm, 24000, spans, 0)

    def test_300_ms_floor_counts_the_word_without_its_padding(self) -> None:
        take, reason = self._cut(0.0749)
        self.assertIsNone(take)
        self.assertEqual(reason, "shorter_than_300ms")
        take, _ = self._cut(0.075)
        assert take is not None
        self.assertAlmostEqual(take.duration_ms, 300.0, places=6)
        self.assertGreater(take.pcm.size / 24.0, 300.0)

    def test_native_24k_audio_is_copied_without_resampling(self) -> None:
        spans = make_spans([BAZA])
        pcm = np.round(voice(0.6, 24000, 6) * 32768.0) / 32768.0
        take, _ = B.cut_take(B.Utterance("u", "s", "", lambda: (pcm, 24000)), pcm, 24000, spans, 0)
        assert take is not None
        first = int(round((GAP_S - B.CUT_PAD_S) * 24000))
        np.testing.assert_array_equal(take.pcm, np.round(pcm[first:first + take.pcm.size] * 32768.0))

    def test_clipped_and_badly_aligned_takes_are_rejected(self) -> None:
        spans = make_spans([BAZA])
        pcm = voice(0.6, 24000, 7)
        utt = B.Utterance("u", "s", "", lambda: (pcm, 24000))
        loud = pcm / np.max(np.abs(pcm))
        self.assertEqual(B.cut_take(utt, loud, 24000, spans, 0)[1], "peak_out_of_range")
        low = [B.WordSpan(spans[0].word, spans[0].char_s, B.MIN_ALIGN_SCORE - 0.1)]
        self.assertEqual(B.cut_take(utt, pcm, 24000, low, 0)[1], "low_alignment_score")

    def test_seam_joins_two_utterances_with_halo_for_every_cross_fade(self) -> None:
        takes = []
        for seed in (1, 2):
            pcm = voice(0.6, 24000, seed)
            take, _ = B.cut_take(B.Utterance(f"u{seed}", "s", "", lambda: (pcm, 24000)), pcm, 24000, make_spans([BAZA]), 0)
            assert take is not None
            takes.append(take)
        seam = B.choose_seam(takes)
        assert seam is not None
        self.assertNotEqual(seam.ref.utt_id, seam.donor.utt_id)
        n_ref = B.bench.compute_mel100(seam.ref.pcm / 32768.0).shape[0]
        self.assertGreaterEqual(min(seam.ref_frame, seam.donor_start, n_ref - seam.ref_frame), 2)
        self.assertEqual(seam.ref_frame + seam.donor_end - seam.donor_start, n_ref)
        self.assertIsNone(B.choose_seam([takes[0], takes[0]]))


class TestGates(unittest.TestCase):
    @staticmethod
    def _segments(words: Sequence[str], takes: int = 2) -> List[Dict[str, str]]:
        return [
            {"filename": f"{i}_{t}.wav", "word_ru": w, "utterance_id": f"u{i}_{t}", "speaker_id": "s",
             "duration_ms": "400.0", "pcm_sha256": f"{i}_{t}"}
            for i, w in enumerate(words) for t in range(takes)
        ]

    def test_corpus_gates(self) -> None:
        words = make_words(60)
        pairs = B.find_minimal_pairs({w: 2 for w in words}, 10)
        segs = self._segments(words)
        B.assert_corpus_gates(segs, words, pairs)
        two_speakers = [dict(segs[0], speaker_id="other")] + segs[1:]
        short = [dict(segs[0], duration_ms="299.9")] + segs[1:]
        same_utt = [dict(s, utterance_id="same") if s["word_ru"] == words[0] else s for s in segs]
        broken = pairs[:-1] + [(pairs[-1][0], "\u0433\u043e\u0434\u044b")]
        cases = (
            ("speaker_count", two_speakers, words, pairs), ("shorter than 300", short, words, pairs),
            ("distinct utterances", same_utt, words, pairs), ("minimal_pair_count 9", segs, words, pairs[:-1]),
            ("minimal pair is broken", segs, words, broken), ("two minimal pairs", segs, words, pairs + [pairs[0]]),
            ("word_count 59", self._segments(words[:59]), words[:59], pairs),
        )
        for message, s, w, p in cases:
            with self.subTest(message), self.assertRaisesRegex(B.BundleError, message):
                B.assert_corpus_gates(s, w, p)

    def test_donor_must_be_another_utterance_of_the_same_word(self) -> None:
        segs = {s["filename"]: s for s in self._segments([BAZA, VAZA])}

        def _word(*sources: str) -> List[Dict[str, Any]]:
            return [{"word_id": "w", "word_ru": BAZA, "ref_wav": "0_0.wav", "units": [{"source_wav": s} for s in sources]}]

        B.assert_same_word_donors(_word("0_0.wav", "0_1.wav"), segs)
        upper = [dict(_word("0_0.wav", "0_1.wav")[0], word_ru=BAZA.upper())]
        B.assert_same_word_donors(upper, segs)
        for message, sources in (
            ("cross-word", ("0_0.wav", "1_0.wav")), ("cross-word", ("0_0.wav", "0_1.wav", "1_1.wav")),
            ("no donor", ("0_0.wav", "0_0.wav")), ("unknown source", ("0_0.wav", "x.wav")),
        ):
            with self.subTest(sources), self.assertRaisesRegex(B.BundleError, message):
                B.assert_same_word_donors(_word(*sources), segs)
        for field, value in (("utterance_id", "u0_0"), ("pcm_sha256", "0_0")):
            same = dict(segs, **{"0_1.wav": dict(segs["0_1.wav"], **{field: value})})
            with self.subTest(field), self.assertRaisesRegex(B.BundleError, "reference utterance itself"):
                B.assert_same_word_donors(_word("0_0.wav", "0_1.wav"), same)


class TestBuild(unittest.TestCase):
    def _fails(self, corpus: Corpus, message: str, **kw: Any) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(B.BundleError, message):
                corpus.build(Path(td), **kw)
            self.assertEqual(list(Path(td).iterdir()), [], "a failed build must publish nothing")

    def test_corpus_that_misses_a_gate_publishes_nothing(self) -> None:
        self._fails(Corpus(make_words(57)), "word_count 57")
        self._fails(Corpus(make_words(66), speakers=2), "speaker_count")
        self._fails(Corpus(make_words(66), takes=1), "two or more utterances")
        self._fails(Corpus(make_words(66), char_s=0.06), "shorter_than_300ms")
        self._fails(Corpus(pairless_words(66)), "minimal_pair_count 0")
        self._fails(Corpus(make_words(66), rate=44100), "--allow-44100-downsample")

    def test_44100_hz_needs_the_flag_and_is_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rep = Corpus(make_words(60), rate=44100).build(Path(td), allow_44100=True)
        self.assertEqual(rep["source_sample_rate_hz"], 44100)
        self.assertEqual(rep["resampler_id"], "kaiser_windowed_sinc_80_147")

    def test_cli_build_verify_and_report_check(self) -> None:
        corpus = Corpus(make_words(66))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = []
            for u in corpus.utts:
                (root / f"{u.utt_id}.wav").write_bytes(wav_bytes(corpus.pcm[u.utt_id], 24000))
                rows.append({"utt_id": u.utt_id, "speaker_id": u.speaker_id, "wav_path": f"{u.utt_id}.wav", "text": u.text})
            with (root / "corpus.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            (root / "align.jsonl").write_text(B.dump_alignments("synthetic", dict(corpus.spans)), encoding="utf-8")
            base = ["build", "--corpus-csv", str(root / "corpus.csv"), "--alignments", str(root / "align.jsonl"),
                    "--license-spdx", "CC-BY-NC-SA-4.0", "--dataset-source", "synthetic"]
            rc, rep = self._run(base + ["--out-dir", str(root / "a")])
            self.assertEqual(rc, 0)
            self.assertEqual((rep["word_count"], rep["speaker_count"], rep["take_count"]), (66, 1, 132))
            self.assertGreaterEqual(rep["minimal_pair_count"], 10)
            bundle = root / "a" / B.BUNDLE_NAME
            self.assertEqual(B.BUNDLE_NAME, "exp_b_t7_bundle_v2.tar.gz")
            self._run(base + ["--out-dir", str(root / "b")])
            self.assertEqual(bundle.read_bytes(), (root / "b" / B.BUNDLE_NAME).read_bytes(), "the bundle must be deterministic")
            self.assertEqual(self._run(["verify", str(bundle)])[0], 0)

            stage = root / "stage"
            B.unpack_bundle(bundle, stage)
            manifest = json.loads((stage / B.PREFLIGHT_MANIFEST).read_text(encoding="utf-8"))
            self.assertTrue(manifest["non_commercial_only"])
            self.assertEqual(manifest["xfade_frames"], [0, 1, 2])
            self.assertNotIn("xfade_4", (stage / B.PREFLIGHT_MANIFEST).read_text(encoding="utf-8"))
            self._check_report(root, bundle, rep["bench_manifest_sha256"])
            self._check_tampering(root, stage)

    def _check_report(self, root: Path, bundle: Path, sha: str) -> None:
        def _rc(lsd: float, acc: Sequence[float], manifest: str = sha) -> int:
            path = root / "report.json"
            path.write_text(json.dumps({
                "manifest_sha256": manifest, "modes": {"whole_ref": {"lsd_db_median": lsd}},
                "ctc_forced_choice": {"models": [{"model_id": f"m{i}", "whole_ref_accuracy": a} for i, a in enumerate(acc)]},
            }), encoding="utf-8")
            return self._run(["check-report", str(bundle), str(path)])[0]

        self.assertEqual(_rc(2.00, [0.90, 0.95]), 0)
        self.assertEqual(_rc(2.0127, [0.95]), 3)
        self.assertEqual(_rc(1.5, [0.95, 0.89]), 3)
        self.assertEqual(_rc(1.5, []), 2)
        self.assertEqual(_rc(1.5, [0.95], "0" * 64), 2)

    def _check_tampering(self, root: Path, stage: Path) -> None:
        path = stage / B.BENCH_MANIFEST
        original = path.read_bytes()
        doc = json.loads(original)
        doc["words"][0]["units"][1]["source_wav"] = doc["words"][1]["units"][1]["source_wav"]
        path.write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaisesRegex(B.BundleError, "cross-word"):
            B.verify_stage(stage)
        bad = root / "bad.tar.gz"
        bad.write_bytes(B.pack_stage(stage))
        self.assertEqual(self._run(["verify", str(bad)])[0], 2)
        path.write_bytes(original)
        B.verify_stage(stage)
        wav = next(iter(sorted(stage.rglob("*.wav"))))
        raw = bytearray(wav.read_bytes())
        raw[-1] ^= 1
        wav.write_bytes(bytes(raw))
        with self.assertRaisesRegex(B.BundleError, "SHA-256"):
            B.verify_stage(stage)

    @staticmethod
    def _run(argv: Sequence[str]) -> Tuple[int, Dict[str, Any]]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = B.main(argv)
        return rc, json.loads(out.getvalue()) if out.getvalue() else {}


if __name__ == "__main__":
    unittest.main()
