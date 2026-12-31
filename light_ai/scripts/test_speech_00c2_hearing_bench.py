#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for Experiment C2 standalone hearing benchmark harness."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
import random
import stat
import sys
import tempfile
import unittest
from pathlib import Path


def _load_c2_module():
    path = Path(__file__).resolve().parent / "speech_00c2_hearing_bench.py"
    spec = importlib.util.spec_from_file_location("speech_00c2_hearing_bench", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


C2 = _load_c2_module()


class TestSpeech00C2HearingBench(unittest.TestCase):
    def test_allowlist_accepts_apache2_and_rejects_disallowed(self) -> None:
        specs = C2.resolve_encoders(["distilhubert", "hubert_base"])
        self.assertEqual([(s.name, s.layer_idx) for s in specs], [("distilhubert", 2), ("hubert_base", 6)])
        with self.assertRaises(ValueError):
            C2.resolve_encoders(["xls_r_300m"], allow_reference=False)
        for spec in (
            C2.C2EncoderSpec("nc", "org/nc", 2, "CC-BY-NC-SA-4.0", False, False, True),
            C2.C2EncoderSpec("sa", "org/sa", 2, "CC-BY-SA-3.0", True, False, True),
            C2.C2EncoderSpec("txt", "org/txt", 2, "Apache-2.0", True, True, True),
            C2.C2EncoderSpec("gpl", "org/gpl", 2, "GPL-3.0", True, False, True),
        ):
            with self.assertRaises(ValueError):
                C2.validate_encoder_spec(spec, require_decisive=True)
        C2.validate_encoder_spec(C2.C2EncoderSpec("mit", "org/mit", 2, "MIT", True, False, True), require_decisive=True)
        ref_specs = C2.resolve_encoders(["distilhubert", "mhubert_147"], allow_reference=True)
        self.assertEqual([s.name for s in ref_specs], ["distilhubert", "mhubert_147"])
        self.assertTrue(ref_specs[1].reference_only and not ref_specs[1].decisive_allowed)
        with self.assertRaises(ValueError):
            C2.resolve_encoders(["distilhubert", "mhubert_147"], allow_reference=False)
        with self.assertRaises(ValueError):
            C2.resolve_encoders(["mhubert_147"], allow_reference=True)

    def test_exhausted_manifest_sha256_and_overlap_rejected(self) -> None:
        items, _ = C2._build_synthetic_self_check_data()
        cfg = C2.C2GateConfig(min_heldout_speakers=24, min_heldout_utts=480, min_words=20)
        with self.assertRaises(ValueError):
            C2.validate_c2_manifest(items, C2.EXHAUSTED_EXP_C_MANIFEST_SHA256, cfg)
        hi = next(i for i, x in enumerate(items) if x.split == "heldout")
        h0 = items[hi]
        bad_spk = list(items)
        bad_spk[hi] = C2.C2UtteranceItem(h0.utt_id, h0.word_id, items[0].speaker_id, "heldout", h0.wav_path, h0.pcm_sha256)
        with self.assertRaises(ValueError):
            C2.validate_c2_manifest(bad_spk, "a" * 64, cfg)
        cal = next(x for x in items if x.split == "train_cal")
        bad_pcm = list(items)
        bad_pcm[hi] = C2.C2UtteranceItem(h0.utt_id, h0.word_id, h0.speaker_id, "heldout", h0.wav_path, cal.pcm_sha256)
        with self.assertRaises(ValueError):
            C2.validate_c2_manifest(bad_pcm, "b" * 64, cfg)

    def test_three_sdr_geometries_and_order_sensitivity(self) -> None:
        frames = [
            [1.0, 0.0, 0.0, 0.0, 0.2, -0.3, 0.5, 0.1],
            [0.0, 1.0, 0.0, 0.0, -0.4, 0.6, 0.1, -0.2],
            [0.0, 0.0, 1.0, 0.0, 0.3, 0.2, -0.7, 0.4],
        ]
        rev, cache, seed = list(reversed(frames)), {}, C2.DEFAULT_SEEDS[0]
        v256, a256 = C2.encode_utterance_geometry(frames, "256/24", cache, seed)
        self.assertEqual((len(v256), len(a256)), (256, 24))
        self.assertEqual(a256, C2.encode_utterance_geometry(rev, "256/24", cache, seed)[1])
        v768, a768 = C2.encode_utterance_geometry(frames, "768/72", cache, seed)
        self.assertEqual((len(v768), len(a768)), (768, 72))
        self.assertEqual(a768, C2.encode_utterance_geometry(rev, "768/72", cache, seed)[1])
        v3x, a3x = C2.encode_utterance_geometry(frames, "3x256/24", cache, seed)
        self.assertEqual((len(v3x), len(a3x)), (768, 72))
        self.assertNotEqual(a3x, C2.encode_utterance_geometry(rev, "3x256/24", cache, seed)[1])
        self.assertEqual(len(C2.encode_utterance_geometry(frames[:1], "3x256/24", cache, seed)[1]), 72)
        self.assertEqual(len(C2.encode_utterance_geometry(frames[:2], "3x256/24", cache, seed)[1]), 72)
        frames5 = frames + [
            [0.2, 0.4, -0.1, 0.8, 0.1, -0.5, 0.2, 0.3],
            [-0.3, 0.1, 0.6, -0.2, 0.7, 0.2, -0.1, 0.5],
        ]
        v5x, a5x = C2.encode_utterance_geometry(frames5, "5x256/24", cache, seed)
        self.assertEqual((len(v5x), len(a5x)), (1280, 120))
        self.assertNotEqual(a5x, C2.encode_utterance_geometry(list(reversed(frames5)), "5x256/24", cache, seed)[1])
        self.assertEqual(len(C2.encode_utterance_geometry(frames5[:1], "5x256/24", cache, seed)[1]), 120)
        self.assertEqual(len(C2.encode_utterance_geometry(frames5[:3], "5x256/24", cache, seed)[1]), 120)

    def test_jaccard_math(self) -> None:
        self.assertEqual(C2.jaccard_index(frozenset({1, 2}), frozenset({1, 2})), 1.0)
        self.assertEqual(C2.jaccard_index(frozenset({1, 2}), frozenset({3, 4})), 0.0)
        self.assertAlmostEqual(C2.jaccard_index(frozenset({1, 2}), frozenset({2, 3})), 1.0 / 3.0)

    def test_atomic_jsonl_dump_permissions_no_symlink_and_completeness(self) -> None:
        items, synth = C2._build_synthetic_self_check_data()
        encs = C2.resolve_encoders(["distilhubert"])
        cfg = C2.C2GateConfig(min_heldout_speakers=24, min_heldout_utts=480, min_words=20)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            rep = C2.run_c2_benchmark(items, "c" * 64, encs, C2.DECISIVE_SDR_GEOMETRIES, C2.DEFAULT_SEEDS, lambda _e, _i: synth, out, cfg)
            self.assertEqual((rep["verdict"], rep["completeness_ok"], rep["predictions_row_count"]), ("PASS", True, 11520))
            jp, sp = out / "exp_c2_predictions.jsonl", out / "exp_c2_predictions.sha256"
            self.assertEqual(stat.S_IMODE(os.stat(jp).st_mode), 0o644)
            lines = jp.read_text(encoding="utf-8").splitlines()
            jp.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
            sp.write_text(f"{hashlib.sha256(jp.read_bytes()).hexdigest()}  {jp.name}\n", encoding="ascii")
            keys = {
                (e.name, g, s, sh, it.utt_id)
                for e in encs for g in C2.DECISIVE_SDR_GEOMETRIES for s in C2.DEFAULT_SEEDS
                for sh in (False, True) for it in items if it.split == "heldout"
            }
            ok, err = C2.verify_predictions_completeness(jp, sp, keys)
            self.assertFalse(ok)
            self.assertIn("missing=1", err or "")
            sym = Path(tmp) / "sym.jsonl"
            sym.symlink_to(jp)
            with self.assertRaises(ValueError):
                C2._atomic_write_no_symlink(sym, b"{}\n")

    def test_verdict_matrix_pass_partial_kill_invalid(self) -> None:
        cfg = C2.C2GateConfig()
        base = {
            "encoder": "distilhubert", "decisive_allowed": True, "sdr_geometry": "5x256/24", "seed": 1,
            "shuffled_labels": False, "overall_top1": 0.88, "worst_speaker_acc": 0.65, "jaccard_same_mean": 0.60, "sdr_gap": 0.45,
        }
        shuf = dict(base, shuffled_labels=True, overall_top1=0.05)
        self.assertEqual(C2.compute_c2_verdict([base, shuf], cfg, [], True)[0], "PASS")
        self.assertEqual(C2.compute_c2_verdict([dict(base, jaccard_same_mean=0.30, sdr_gap=0.20), shuf], cfg, [], True)[0], "PARTIAL")
        self.assertEqual(C2.compute_c2_verdict([dict(base, overall_top1=0.60, worst_speaker_acc=0.30), shuf], cfg, [], True)[0], "KILL")
        self.assertEqual(C2.compute_c2_verdict([base, dict(base, shuffled_labels=True, overall_top1=0.15)], cfg, [], True)[0], "INVALID")
        self.assertEqual(C2.compute_c2_verdict([base, shuf], cfg, [], False)[0], "INVALID")

    @staticmethod
    def _write_cli_fixture(root: Path, meta: dict, name: str = "distilhubert") -> None:
        """Manifest of 6 train + 24 heldout speakers x 32 takes, plus one genuine SSL feature JSON."""
        rng = random.Random(0xC21)
        protos = [[[rng.gauss(0.0, 1.0) for _ in range(16)] for _ in range(5)] for _ in range(32)]
        rows, doc = [], {"_meta": meta}
        for split, n_spk in (("train_fit", 6), ("heldout", 24)):
            for s in range(n_spk):
                for w in range(32):
                    uid = f"{split}_s{s:02d}_w{w:02d}"
                    sha = hashlib.sha256(uid.encode("ascii")).hexdigest()
                    rows.append(f"{uid},w{w:02d},{split}_s{s:02d},{split},{uid}.wav,{sha}")
                    doc[uid] = [[v + rng.gauss(0.0, 0.02) for v in protos[w][t]] for t in range(5)]
        (root / "manifest.csv").write_text(
            "utt_id,word_id,speaker_id,split,wav_path,pcm_sha256\n" + "\n".join(rows) + "\n", encoding="ascii")
        (root / f"{name}.json").write_text(json.dumps(doc), encoding="ascii")

    def _cli(self, root: Path, *extra: str) -> int:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return C2.main([
                "--manifest", str(root / "manifest.csv"), "--ssl-features-dir", str(root), "--output-dir", str(root / "out"),
                "--seeds", "1", *extra,
            ])

    def test_cli_manifest_loads_bundles_and_isolates_reference(self) -> None:
        meta = {"model_rev": "pinned", "layer_idx": 2, "sample_rate_hz": 16000}
        args = ("--encoders", "distilhubert,mhubert_147", "--allow-reference")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_cli_fixture(root, meta)
            for payload, status in ((None, "SKIPPED"), ("{broken", "INVALID"), (json.dumps({"_meta": meta}), "INVALID")):
                if payload is not None:
                    (root / "mhubert_147.json").write_text(payload, encoding="ascii")
                self.assertEqual(self._cli(root, *args), 0)
                rep = json.loads((root / "out" / "exp_c2_summary.json").read_text(encoding="ascii"))
                self.assertEqual((rep["verdict"], rep["completeness_ok"]), ("PASS", True))
                self.assertEqual(rep["reference_status"]["mhubert_147"]["status"], status)
                self.assertEqual({c["encoder"] for c in rep["cells"]}, {"distilhubert"})

    def test_reference_shuffled_leakage_does_not_flip_the_verdict(self) -> None:
        cell = {
            "encoder": "distilhubert", "decisive_allowed": True, "sdr_geometry": "5x256/24", "shuffled_labels": False,
            "overall_top1": 0.9, "worst_speaker_acc": 0.8, "jaccard_same_mean": 0.7, "sdr_gap": 0.6,
        }
        leak = dict(cell, encoder="mhubert_147", decisive_allowed=False, shuffled_labels=True, overall_top1=0.9)
        self.assertEqual(C2.compute_c2_verdict([cell, leak], C2.C2GateConfig(), [], True)[0], "PASS")

    def test_cli_rejects_wrong_feature_provenance(self) -> None:
        good = {"model_rev": "pinned", "layer_idx": 2, "sample_rate_hz": 16000}
        for bad in (dict(good, layer_idx=6), dict(good, model_rev="other"), {"sample_rate_hz": 16000}):
            with tempfile.TemporaryDirectory() as tmp:
                self._write_cli_fixture(Path(tmp), bad)
                self.assertEqual(self._cli(Path(tmp), "--encoders", "distilhubert"), 2)
                self.assertFalse((Path(tmp) / "out").exists())

    def test_primary_geometry_gates_the_verdict(self) -> None:
        cell = {
            "encoder": "distilhubert", "decisive_allowed": True, "sdr_geometry": "3x256/24", "shuffled_labels": False,
            "overall_top1": 0.9, "worst_speaker_acc": 0.8, "jaccard_same_mean": 0.7, "sdr_gap": 0.6,
        }
        weak = dict(cell, sdr_geometry="5x256/24", overall_top1=0.5)
        cfg = C2.C2GateConfig()
        self.assertEqual(C2.compute_c2_verdict([cell, weak], cfg, [], True), (
            "KILL", ["no_permissive_decisive_encoder_reached_accuracy_gate"]))
        self.assertEqual(C2.compute_c2_verdict([cell, weak], cfg, [], True, "3x256/24")[0], "PASS")
        self.assertEqual(C2.compute_c2_verdict([cell], cfg, [], True)[0], "INVALID")

    def test_23_heldout_speakers_is_invalid_under_default_floor(self) -> None:
        def _items(n_held: int) -> list:
            return [
                C2.C2UtteranceItem(f"{sp}{s}_{w}", f"w{w}", f"{sp}{s}", sp, "a.wav",
                                   hashlib.sha256(f"{sp}{s}_{w}".encode("ascii")).hexdigest())
                for sp, n in (("train_fit", 1), ("heldout", n_held)) for s in range(n) for w in range(34)
            ]

        self.assertEqual(C2.validate_c2_manifest(_items(24), "e" * 64, C2.C2GateConfig())["contract_incomplete_reasons"], [])
        items = _items(23)
        feats = {it.utt_id: [[float(int(it.word_id[1:]) + 1), 1.0]] for it in items}
        encs = C2.resolve_encoders(["distilhubert"])
        with tempfile.TemporaryDirectory() as tmp:
            rep = C2.run_c2_benchmark(items, "e" * 64, encs, ("5x256/24",), (1,), lambda _e, _i: feats, Path(tmp))
        self.assertEqual(rep["verdict"], "INVALID")
        self.assertEqual(rep["verdict_reasons"], ["heldout_speakers=23<24"])

    def test_onset_vad_trims_weights_and_falls_back(self) -> None:
        rng = random.Random(7)
        speech = [[rng.gauss(0.0, 1.0) for _ in range(8)] for _ in range(10)]
        quiet = [[0.001] * 8 for _ in range(5)]
        self.assertEqual(C2._onset_vad_region(quiet + speech + quiet, None), speech)
        self.assertEqual(C2._onset_vad_region(quiet + speech + quiet, (0.25, 0.75)), speech)
        for frames, span in ((speech, None), (speech[:4], None), ([[0.0] * 8] * 9, None), (speech, (0.0, 0.3))):
            self.assertEqual(C2._onset_vad_region(frames, span), frames)

        cache: dict = {}
        vec, active = C2.encode_utterance_geometry(quiet + speech + quiet, "5x256/24", cache, 1)
        peaks = [max(vec[i * 256:(i + 1) * 256]) for i in range(5)]
        for got, weight in zip(peaks, (0.35, 0.25, 0.15, 0.15, 0.10)):
            self.assertAlmostEqual(got / peaks[0], weight / 0.35)
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in vec)), 1.0)
        # The trimmed utterance codes like the bare speech; a uniform split over the silence would not.
        self.assertEqual(active, C2.encode_utterance_geometry(speech, "5x256/24", cache, 1)[1])
        self.assertNotEqual(active, C2.encode_utterance_geometry(quiet + speech + quiet, "5x256/24", cache, 1, (0.0, 1.0))[1])

        samples = [0.0] * 1600 + [0.5] * 3200 + [0.01] * 1600
        self.assertEqual(C2.onset_vad_span(samples, 16000), ((1600 - 160) / 6400, (4800 + 160) / 6400))
        self.assertIsNone(C2.onset_vad_span([0.0] * 800, 16000))

    def test_determinism_and_cli_self_check(self) -> None:
        self.assertEqual(C2.main(["--self-check"]), 0)
        items, synth = C2._build_synthetic_self_check_data()
        encs = C2.resolve_encoders(["distilhubert"])
        cfg = C2.C2GateConfig(min_heldout_speakers=24, min_heldout_utts=480, min_words=20)
        with tempfile.TemporaryDirectory() as tmp:
            loader = lambda _e, _i: synth
            r1 = C2.run_c2_benchmark(items, "d" * 64, encs, ("256/24",), (C2.DEFAULT_SEEDS[0],), loader, Path(tmp) / "r1", cfg)
            r2 = C2.run_c2_benchmark(items, "d" * 64, encs, ("256/24",), (C2.DEFAULT_SEEDS[0],), loader, Path(tmp) / "r2", cfg)
            self.assertEqual(r1["predictions_sha256"], r2["predictions_sha256"])


if __name__ == "__main__":
    unittest.main()
