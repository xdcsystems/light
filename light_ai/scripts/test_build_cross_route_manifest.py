#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for scripts/build_cross_route_manifest.py."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import os
import re
import struct
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_cross_route_manifest as CR  # noqa: E402

CODES = ("v2_it", "a1_aud", "par_att")
GENOME = CR.BION_MAGIC + struct.pack("<H", 15) + bytes(range(256)) * 2
GOOD_INI = b"[readout_fc]\nmin_confidence = 0.5\nmin_margin = 0.5\nmax_consecutive_same = 0\nreject_on_self_voice = 1\n"


def sdr_hex(bits: Iterable[int]) -> str:
    words = [0, 0, 0, 0]
    for bit in bits:
        words[bit // 64] |= 1 << (bit % 64)
    return "".join(f"{word:016x}" for word in words)


def make_clip(clip_id: int, class_id: int, bits: Iterable[int], kind: str = "positive") -> Dict[str, Any]:
    code = sdr_hex(bits)
    return {"clip_id": clip_id, "class_id": class_id, "kind": kind, "sdr": {name: code for name in CODES}}


def make_dataset() -> Dict[str, Any]:
    """Three classes on the bits 5c .. 5c + 4, two clips each, and bit 200 + i of clip i alone."""
    clips = [make_clip(100 + i, i % 3, [*range(5 * (i % 3), 5 * (i % 3) + 5), 200 + i]) for i in range(6)]
    clips[-1]["kind"] = "contrastive"
    return {
        "schema": "cross_route_dataset_v1",
        "lesson": {
            "lesson_seq": 1,
            "phase": 2,
            "base_generation": 7,
            "seed": 1,
            "da_abs_q16": 16384,
            "margin_spikes": 1,
            "stim_ticks": 40,
            "resp_begin": 40,
            "resp_end": 120,
            "trial_ticks": 300,
        },
        "currents_na": {"v2_it": 14, "a1_aud": 12.5, "par_att": 0.000000001},
        "readout_groups": [[150, 151], [152, 153], [154, 155]],
        "biases": [{"neuron": 200, "bias_na": 7.999999999}],
        "readout_fc": {"min_confidence": 0.5, "min_margin": 0.5, "max_consecutive_same": 0, "reject_on_self_voice": True},
        "clips": clips,
    }


def clips_of(bit_sets: Sequence[Tuple[int, Iterable[int]]]) -> List[CR.Clip]:
    """Clips given as (class_id, bits), the same code in every modality."""
    clips = []
    for index, (class_id, bits) in enumerate(bit_sets):
        code = CR.parse_sdr(sdr_hex(bits), "sdr")
        clips.append(CR.Clip(index, class_id, "positive", {name: code for name in CODES}))
    return clips


class CrossRouteCase(unittest.TestCase):
    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory(prefix="cross_route_")
        self.addCleanup(holder.cleanup)
        self.root = os.path.realpath(holder.name)
        self.out = self.path("out")
        os.mkdir(self.out)
        self.write("genome.bion", GENOME)
        self.write_dataset(make_dataset())

    def path(self, *names: str) -> str:
        return os.path.join(self.root, *names)

    def write(self, name: str, data: bytes) -> str:
        with open(self.path(name), "wb") as handle:
            handle.write(data)
        return self.path(name)

    def read(self, name: str) -> bytes:
        with open(self.path(name), "rb") as handle:
            return handle.read()

    def write_dataset(self, dataset: Any) -> None:
        self.write("dataset.json", json.dumps(dataset).encode("ascii"))

    def snapshot(self) -> Dict[str, Tuple[bytes, int, int]]:
        found = {}
        for folder, _, names in os.walk(self.root):
            for name in names:
                full = os.path.join(folder, name)
                info = os.lstat(full)
                with open(full, "rb") as handle:
                    found[os.path.relpath(full, self.root)] = (handle.read(), info.st_ino, info.st_mtime_ns)
        return found

    def cli(self, *argv: str) -> Tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = CR.main(list(argv))
            except SystemExit as exc:  # argparse
                code = int(exc.code or 0)
        return code, out.getvalue(), err.getvalue()

    def build(self, *extra: str) -> Tuple[int, str, str]:
        slots = extra or ("--build-slot-map",)
        return self.cli(
            "build", "--dataset", self.path("dataset.json"), "--genome", self.path("genome.bion"), "--out-dir", self.out, *slots
        )

    def validate(self, manifest: str = "out/cross_route_manifest.txt", ini: str = "out/readout_fc.ini") -> Tuple[int, str, str]:
        return self.cli("validate", "--manifest", self.path(manifest), "--readout-fc-config", self.path(ini))

    def built(self) -> Dict[str, Any]:
        code, out, err = self.build()
        self.assertEqual(code, 0, err)
        return json.loads(out)

    def records(self) -> List[str]:
        """The records of the built manifest without E."""
        return self.read("out/cross_route_manifest.txt").decode("ascii").split("\n")[:-2]

    def refuse_records(self, lines: Sequence[str], reason: str) -> None:
        self.refuse_manifest(CR.seal(lines), reason)

    def refuse_manifest(self, raw: bytes, reason: str) -> None:
        self.write("out/changed.txt", raw)
        code, out, err = self.validate("out/changed.txt")
        self.assertEqual((code, out), (1, ""), err)
        self.assertIn(reason, err)

    def replaced(self, old: str, new: str) -> List[str]:
        lines = self.records()
        self.assertIn(old, lines)
        return [new if line == old else line for line in lines]


class TestHeaderConstants(unittest.TestCase):
    """The limits are copies: they must follow the C++ headers."""

    def constant(self, header: str, name: str) -> int:
        text = (SCRIPT_DIR.parent / header).read_text(encoding="utf-8")
        found = re.search(r"\b" + name + r" = ([0-9a-zA-Z.* ]+);", text)
        self.assertIsNotNone(found, name)
        value = 1
        for factor in (found.group(1) if found else "").split("*"):
            value *= int(float(factor.strip().rstrip("uL")))
        return value

    def test_limits(self) -> None:
        ranges = {key: (low, high) for key, low, high in CR.HEADER_FIELDS}
        lesson, bion = "include/training/lesson_format.hpp", "include/core/bion_format.hpp"
        for header, name, mine in (
            (lesson, "kMaxLessonBytes", CR.MAX_TEXT_BYTES),
            (lesson, "kMaxTrials", CR.MAX_TRIALS),
            (lesson, "kMinClasses", CR.MIN_CLASSES),
            (lesson, "kMaxClasses", CR.MAX_CLASSES),
            (lesson, "kLessonFormatVersion", ranges["format"][1]),
            (lesson, "kMaxDaAbsQ16", ranges["da_abs_q16"][1]),
            (lesson, "kMaxMarginSpikes", ranges["margin_spikes"][1]),
            (lesson, "kMaxTrialTicks", CR.MAX_TRIAL_TICKS),
            (lesson, "kMaxCurrentNa", CR.MAX_CURRENT_NA),
            (lesson, "kMaxBiasNaExclusive", CR.MAX_BIAS_NA_EXCLUSIVE),
            (lesson, "kFusedK", CR.FUSED_K),
            (lesson, "kValidNeuronLimit", CR.NEURON_LIMIT),
            ("include/core/bio_freeze_guards.hpp", "kMaxSpeechTags", CR.SLOT_LIMIT),
            ("include/audio/voice_sdr_encoder.hpp", "kSdrDim", CR.SDR_BITS),
            (bion, "kFormatVersion", CR.BION_VERSION),
            (bion, "kHeaderBytes", CR.BION_HEADER_BYTES),
            (bion, "kMaxBionFileBytes", CR.MAX_BION_BYTES),
            ("tools/training_harness_lib.hpp", "kMaxIniFileBytes", CR.MAX_INI_BYTES),
        ):
            with self.subTest(name=name):
                self.assertEqual(self.constant(header, name), mine)

    def test_keys_and_slices(self) -> None:
        text = (SCRIPT_DIR.parent / "include/training/lesson_format.hpp").read_text(encoding="utf-8")
        keys = text.split("kHeaderKeys = {")[1].split("}")[0]
        self.assertEqual(re.findall(r'"(\w+)"', keys), [key for key, _, _ in CR.HEADER_FIELDS])
        text = (SCRIPT_DIR.parent / "include/training/lesson_v2_map.hpp").read_text(encoding="utf-8")
        slices = text.split("kLessonModalitySlices = { {")[1].split("} };")[0]
        codes = text.split("kLessonModalityCodes = {")[1].split("}")[0]
        bounds = [(int(begin), int(end)) for begin, end in re.findall(r"\{ (\d+)u, (\d+)u \}", slices)]
        self.assertEqual(dict(zip(re.findall(r'"(\w+)"', codes), bounds)), CR.SLICES)


class TestScalars(unittest.TestCase):
    def test_crc32c_vectors(self) -> None:
        self.assertEqual(CR.crc32c(b"123456789"), 0xE3069283)
        self.assertEqual(CR.crc32c(b""), 0)

    def test_sdr_word_order(self) -> None:
        # bits[0] comes first, and every word is written from its high digit.
        text = "0000000000000001" + "8000000000000000" + "00000000000000f0" + "0123456789abcdef"
        code = CR.parse_sdr(text, "sdr")
        last = [192 + bit for bit in range(64) if (0x0123456789ABCDEF >> bit) & 1]
        self.assertEqual(CR.active_bits(code), [0, 127, 132, 133, 134, 135] + last)
        self.assertEqual(CR.format_sdr(code), text)
        for bad in ("0" * 64, "F" * 64, "f" * 63, "f" * 65, "0x" + "f" * 62, "f" * 63 + "\n"):
            with self.subTest(bad=bad), self.assertRaises(CR.ManifestError):
                CR.parse_sdr(bad, "sdr")

    def test_unsigned_grammar(self) -> None:
        self.assertEqual(CR.parse_uint("18446744073709551615", 0, CR.MAX_U64, "n"), CR.MAX_U64)
        for bad in ("", "01", "+1", "-1", "1 ", "1\n", "1_0", "1.0", "\u0661", "18446744073709551616", "1" * 5000):
            with self.subTest(bad=bad[:30]), self.assertRaises(CR.ManifestError):
                CR.parse_uint(bad, 0, CR.MAX_U64, "n")

    def test_decimal_grammar_and_format(self) -> None:
        cases = (("14", "14"), ("14.000000000", "14"), ("0.000000001", "0.000000001"), ("10.50", "10.5"), ("100", "100"), ("0.0", "0"))
        for text, want in cases:
            self.assertEqual(CR.format_decimal(CR.parse_decimal(text, "d")), want)
        for bad in ("", ".5", "5.", "1e3", "1E-3", "-1", "+1", "01", "0.0000000001", "nan", "inf", "1,0", "0x1", "18446744073709551616"):
            with self.subTest(bad=bad), self.assertRaises(CR.ManifestError):
                CR.parse_decimal(bad, "d")

    def test_dataset_numbers_are_rounded_to_the_nano_step(self) -> None:
        high = Decimal(14)
        self.assertEqual(CR.format_decimal(CR.take_decimal(Decimal("1.2345678905"), high, "d")), "1.234567891")
        self.assertEqual(CR.format_decimal(CR.take_decimal(Decimal("1e-3"), high, "d")), "0.001")
        self.assertEqual(CR.take_decimal(Decimal("1e-999999"), high, "d"), 0)
        for bad in (Decimal("14.0000000001"), Decimal("-1e-12"), Decimal("1e999999"), True, "1", None, 15):
            with self.subTest(bad=bad), self.assertRaises(CR.ManifestError):
                CR.take_decimal(bad, high, "d")


class TestSlotSelection(unittest.TestCase):
    def test_ranking_prefers_class_information_then_frequency_then_index(self) -> None:
        clips = clips_of([(0, [9, 5, 3, 7]), (0, [9, 5, 3, 8]), (1, [9, 4, 2]), (1, [9, 4, 2, 6])])
        # 2, 3, 4, 5 separate the classes; 6, 7, 8 occur once; 9 is always on and tells nothing.
        self.assertEqual(CR.rank_bits(clips, "v2_it"), [2, 3, 4, 5, 6, 7, 8, 9])
        # Equal information (none): the more frequent bit goes first although its index is higher.
        self.assertEqual(CR.rank_bits(clips_of([(0, [1, 9]), (0, [9]), (1, [1, 9]), (1, [9])]), "v2_it"), [9, 1])

    def test_score_is_exact_for_unequal_classes(self) -> None:
        # One clip of class 0 and three of class 1. Bit 10: rates 1 and 1/3, bit 2: rates 0 and 2/3. The variances are equal
        # and so are the counts, so the lower index must win; rounded rates could say otherwise.
        clips = clips_of([(0, [10]), (1, [2, 10]), (1, [2, 30]), (1, [30])])
        ranked = CR.rank_bits(clips, "a1_aud")
        self.assertLess(ranked.index(2), ranked.index(10))

    def test_top_slots_are_taken_in_order_of_equal_scores(self) -> None:
        clips = clips_of([(0, range(0, 30)), (1, range(100, 130))])
        slots, forced = CR.select_slots(clips, "a1_aud")
        self.assertEqual((slots[:2], len(slots)), ([0, 1], 16))
        self.assertGreater(forced, 0)  # bits 0 .. 15 alone would leave the clip of class 1 without a slot
        self.assertIn(100, slots)
        self.assertEqual(slots, [*range(0, 15), 100])

    def test_every_clip_keeps_a_slot_or_the_build_fails(self) -> None:
        # The lonely clip has a bit that no ranking would pick.
        common = [(c, [*range(20 * c, 20 * c + 20)]) for c in (0, 1) for _ in range(5)]
        slots, forced = CR.select_slots(clips_of(common + [(1, [250])]), "par_att")
        self.assertIn(250, slots)
        self.assertEqual((len(slots), forced > 0), (16, True))
        self.assertEqual(CR.select_slots(clips_of([(i % 2, [i]) for i in range(16)]), "par_att"), (list(range(16)), 0))
        crowded = [(0, range(100, 120))] + [(1, [i]) for i in range(15)]  # the cover takes all 16 slots
        self.assertEqual(CR.select_slots(clips_of(crowded), "par_att"), ([*range(15), 100], 15))
        with self.assertRaisesRegex(CR.ManifestError, "par_att: no choice of 16 slots"):
            CR.select_slots(clips_of([(i % 2, [i]) for i in range(17)]), "par_att")

    def test_map_is_canonical_and_deterministic(self) -> None:
        clips = clips_of([(0, [3, 1]), (1, [255, 64])])
        slot_map, forced = CR.build_slot_map(clips)
        self.assertEqual(slot_map["v2_it"], {1: 24, 3: 25, 64: 26, 255: 27})
        self.assertEqual(slot_map["par_att"], {1: 92, 3: 93, 64: 94, 255: 95})
        self.assertEqual(set(forced.values()), {0})
        raw = CR.format_slot_map(slot_map, 0)
        self.assertTrue(raw.startswith(b"H,version,2\nH,seed,0\nM,v2_it,1,24\n"))
        self.assertIn(b"\nE,14,", raw)
        self.assertEqual(CR.parse_slot_map(raw), slot_map)
        self.assertEqual(CR.format_slot_map(CR.build_slot_map(list(reversed(clips)))[0], 0), raw)


class TestBuild(CrossRouteCase):
    def test_round_trip(self) -> None:
        summary = self.built()
        self.assertEqual(sorted(os.listdir(self.out)), ["cross_route_manifest.txt", "lesson_v2_slot_map.txt", "readout_fc.ini"])
        self.assertEqual((summary["clips"], summary["contrastive_clips"], summary["num_classes"]), (6, 1, 3))
        self.assertEqual(summary["warnings"], [])
        lines = self.records()
        self.assertEqual(lines[:3], [
            "X,version,1",
            "X,genome,../genome.bion",
            "X,slot_map,lesson_v2_slot_map.txt," + hashlib.sha256(self.read("out/lesson_v2_slot_map.txt")).hexdigest(),
        ])
        self.assertEqual(lines[3:6], ["I,v2_it,14", "I,a1_aud,12.5", "I,par_att,0.000000001"])
        self.assertEqual([line.split(",")[1] for line in lines[6:19]], [key for key, _, _ in CR.HEADER_FIELDS])
        self.assertIn("H,base_sha256," + hashlib.sha256(GENOME).hexdigest(), lines)
        self.assertIn(f"H,base_crc32c,{CR.crc32c(GENOME):08x}", lines)
        self.assertIn("B,200,7.999999999", lines)
        self.assertEqual([line.split(",")[1] for line in lines[-3:]], list(CODES))
        self.assertEqual(self.read("out/readout_fc.ini"), GOOD_INI)

        code, out, err = self.validate()
        self.assertEqual((code, err), (0, ""))
        checked = json.loads(out)
        for key in ("manifest_sha256", "genome_sha256", "slot_map_sha256", "clips", "warnings"):
            self.assertEqual(checked[key], summary[key])

    def test_builds_are_identical_byte_for_byte(self) -> None:
        self.built()
        first = {name: self.read("out/" + name) for name in os.listdir(self.out)}
        self.built()
        self.assertEqual({name: self.read("out/" + name) for name in os.listdir(self.out)}, first)

    def test_slot_capacity_and_unbound_bits(self) -> None:
        # 15 class bits and 6 single ones: v2_it (20 slots) leaves one single bit out, the others (16 slots) five.
        modalities = self.built()["modalities"]
        self.assertEqual(modalities["v2_it"], {
            "selected_slots": 20,
            "unused_slot_capacity": 0,
            "active_bit_coverage": round(35 / 36, 6),
            "unbound_active_bit_skips": 1,
            "coverage_forced_slots": 0,
        })
        self.assertEqual(modalities["a1_aud"]["unbound_active_bit_skips"], 5)
        dataset = make_dataset()
        for clip in dataset["clips"]:
            clip["sdr"]["par_att"] = sdr_hex([clip["class_id"]])
        self.write_dataset(dataset)
        par_att = self.built()["modalities"]["par_att"]
        self.assertEqual((par_att["selected_slots"], par_att["unused_slot_capacity"]), (3, 13))
        self.assertEqual((par_att["active_bit_coverage"], par_att["unbound_active_bit_skips"]), (1.0, 0))

    def test_existing_slot_map_is_checked_and_referenced(self) -> None:
        self.built()
        slot_map = self.write("map.txt", self.read("out/lesson_v2_slot_map.txt"))
        os.unlink(self.path("out/lesson_v2_slot_map.txt"))
        code, out, err = self.build("--slot-map", slot_map)
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["slot_map"], "../map.txt")
        self.assertNotIn("lesson_v2_slot_map.txt", os.listdir(self.out))
        self.assertEqual(self.validate()[0], 0)
        self.write("map.txt", self.read("map.txt").replace(b"M,v2_it,0,24", b"M,v2_it,0,25"))
        self.assertEqual(self.build("--slot-map", slot_map)[0], 1)

    def test_min_confidence_is_compared_as_float32(self) -> None:
        dataset = make_dataset()
        for value, want in ((0.333333333, 0), (0.333333329, 0), (0.333333328, 1), (1.0, 0), (1.000000001, 1)):
            with self.subTest(value=value):
                dataset["readout_fc"]["min_confidence"] = value
                self.write_dataset(dataset)
                self.assertEqual(self.build()[0], want)
        self.assertLess(0.333333333, 1.0 / 3.0)  # in double the accepted value is below chance

    def test_clip_rules(self) -> None:
        cases: Tuple[Tuple[str, Callable[[List[Dict[str, Any]]], None]], ...] = (
            ("duplicate clip_id 100", lambda clips: clips[1].update(clip_id=100)),
            ("at least one clip", lambda clips: clips.clear()),
            ("no clip for class 1, 2", lambda clips: clips.__delitem__(slice(1, None))),
            ("has no readout", lambda clips: clips[0].update(class_id=3)),
            ("unknown key 'extra'", lambda clips: clips[0].update(extra=1)),
            ("must be one of", lambda clips: clips[0].update(kind="negative")),
            ("missing key a1_aud", lambda clips: clips[0]["sdr"].pop("a1_aud")),
            ("no active bit", lambda clips: clips[0]["sdr"].update(a1_aud="0" * 64)),
            ("must be a string", lambda clips: clips[0]["sdr"].update(a1_aud=5)),
            ("must be an integer", lambda clips: clips[0].update(clip_id=True)),
            ("at most 1000", lambda clips: clips.extend(make_clip(1000 + i, 0, [1]) for i in range(995))),
        )
        for reason, change in cases:
            with self.subTest(reason=reason):
                dataset = make_dataset()
                change(dataset["clips"])
                self.write_dataset(dataset)
                code, out, err = self.build()
                self.assertEqual((code, out), (1, ""))
                self.assertIn(reason, err)
                self.assertEqual(os.listdir(self.out), [])

    def test_field_ranges(self) -> None:
        cases: Tuple[Tuple[str, str, Any], ...] = (
            ("lesson", "stim_ticks", 45),
            ("lesson", "stim_ticks", 0),
            ("lesson", "resp_begin", 30),
            ("lesson", "resp_end", 40),
            ("lesson", "resp_end", 300),
            ("lesson", "trial_ticks", 1000010),
            ("lesson", "lesson_seq", 0),
            ("lesson", "lesson_seq", 2**32),
            ("lesson", "phase", 3),
            ("lesson", "seed", 2**64),
            ("lesson", "da_abs_q16", 16385),
            ("lesson", "margin_spikes", 10001),
            ("lesson", "margin_spikes", 1.0),
            ("currents_na", "v2_it", 0),
            ("currents_na", "v2_it", 14.000000001),
            ("currents_na", "v2_it", 1e-10),
            ("readout_fc", "min_margin", -1),
            ("readout_fc", "max_consecutive_same", 2**32),
            ("readout_fc", "reject_on_self_voice", 1),
        )
        for section, key, value in cases:
            with self.subTest(key=key, value=value):
                dataset = make_dataset()
                dataset[section][key] = value
                self.write_dataset(dataset)
                self.assertEqual(self.build()[0], 1)
        self.write_dataset({**make_dataset(), "biases": [{"neuron": 207, "bias_na": 0}, {"neuron": 0, "bias_na": 0.5}]})
        self.assertEqual(self.build()[0], 0)
        for biases in ([{"neuron": 208, "bias_na": 1}], [{"neuron": 1, "bias_na": 8}], [{"neuron": 1, "bias_na": 1}] * 2):
            with self.subTest(biases=biases):
                self.write_dataset({**make_dataset(), "biases": biases})
                self.assertEqual(self.build()[0], 1)

    def test_readout_stays_out_of_the_sensory_slices(self) -> None:
        groups = make_dataset()["readout_groups"]
        free, taken = (23, 60, 91, 108, 207), (24, 43, 44, 59, 92, 107, 208, 152)
        for neuron, want in [(neuron, 0) for neuron in free] + [(neuron, 1) for neuron in taken]:
            with self.subTest(neuron=neuron):
                self.write_dataset({**make_dataset(), "readout_groups": [[neuron, 151], *groups[1:]]})
                code, _, err = self.build()
                self.assertEqual(code, want)
                self.assertEqual(" slice [" in err, want == 1 and neuron < 150)
        for bad in ([[150]], [[150], []], [[i] for i in range(9)], {}):
            with self.subTest(bad=bad):
                self.write_dataset({**make_dataset(), "readout_groups": bad})
                self.assertEqual(self.build()[0], 1)

    def test_dataset_json_is_strict(self) -> None:
        good = json.dumps(make_dataset())
        cases = (
            good.replace('"phase": 2', '"phase": 2, "phase": 2'),
            good.replace('"v2_it": 14', '"v2_it": NaN'),
            good.replace('"v2_it": 14', '"v2_it": Infinity'),
            good.replace('"v2_it": 14', '"v2_it": -Infinity'),
            good.replace('"schema"', '"scheme"'),
            good.replace("dataset_v1", "dataset_v2"),
            good[:-1],
            "[" * 100000,
            "[]",
            "",
        )
        for text in cases:
            with self.subTest(text=text[:60]):
                self.assertNotEqual(text, good)
                self.write("dataset.json", text.encode("ascii"))
                self.assertEqual(self.build()[0], 1)
        self.write("dataset.json", b"\xff" + good.encode("ascii"))
        self.assertEqual(self.build()[0], 1)

    def test_sections_of_the_wrong_type(self) -> None:
        for key in ("lesson", "currents_na", "readout_groups", "biases", "readout_fc", "clips"):
            for value in (sorted(make_dataset()["lesson"]), {"neuron": 1}, "text", 1, None, [[None]], [1]):
                with self.subTest(key=key, value=value):
                    self.write_dataset({**make_dataset(), key: value})
                    self.assertEqual(self.build()[0], 1)

    def test_class_counts(self) -> None:
        for count, want in ((1, 1), (2, 0), (8, 0), (9, 1)):
            with self.subTest(count=count):
                dataset = make_dataset()
                dataset["readout_groups"] = [[150 + i] for i in range(count)]
                dataset["clips"] = [make_clip(i, i % 8, [i]) for i in range(count)]
                self.write_dataset(dataset)
                code, _, err = self.build()
                self.assertEqual((code, f"{count} classes, [2, 8] allowed" in err), (want, want == 1))

    def test_lesson_text_size_is_exact(self) -> None:
        manifest = CR.Manifest(currents={code: Decimal("1.50") for code in CODES}, readout=[(0, 150), (1, 151)], biases=[(7, Decimal(2))])
        manifest.header = {key: 1 for key, _, _ in CR.HEADER_FIELDS}
        manifest.clips = clips_of([(0, [0, 5, 9]), (1, [5])])
        slot_map = {"v2_it": {0: 24, 5: 25}, "a1_aud": {5: 44}, "par_att": {5: 92, 7: 93}}
        lesson = "".join(f"H,{key},1\n" for key, _, _ in CR.HEADER_FIELDS) + (
            "R,0,150\nR,1,151\nB,7,2\n"
            "P,0,24,1.5\nP,0,25,1.5\nP,0,44,1.5\nP,0,92,1.5\nT,0,0,0\n"
            "P,1,25,1.5\nP,1,44,1.5\nP,1,92,1.5\nT,1,1,1\n"
            "E,25,00000000\n"
        )
        with mock.patch.object(CR, "MAX_TEXT_BYTES", len(lesson)):
            CR.check_full_lesson_size(manifest, slot_map)
        with mock.patch.object(CR, "MAX_TEXT_BYTES", len(lesson) - 1), self.assertRaisesRegex(CR.ManifestError, f"takes {len(lesson)} "):
            CR.check_full_lesson_size(manifest, slot_map)

    def test_lesson_text_limit(self) -> None:
        # The manifest stays below 256 KiB, but the lesson that the runner would render from it does not.
        dataset = make_dataset()
        dataset["clips"] = [make_clip(i, i % 3, range(16)) for i in range(600)]
        self.write_dataset(dataset)
        code, _, err = self.build()
        self.assertEqual(code, 1)
        self.assertIn("full_av lesson takes", err)

    def test_narrow_window_warns_without_failing(self) -> None:
        for begin, end, warned in ((40, 60, True), (40, 70, False), (50, 60, True), (50, 70, False)):
            with self.subTest(begin=begin, end=end):
                dataset = make_dataset()
                dataset["lesson"].update(resp_begin=begin, resp_end=end)
                self.write_dataset(dataset)
                for code, out, err in (self.build(), self.validate()):
                    self.assertEqual(code, 0)
                    codes = [warning["code"] for warning in json.loads(out)["warnings"]]
                    self.assertEqual(codes, ["narrow_response_window"] if warned else [])
                    self.assertEqual("warning: narrow_response_window" in err, warned)


class TestBuildFiles(CrossRouteCase):
    def test_outputs_never_replace_inputs(self) -> None:
        self.built()
        before = self.snapshot()
        slot_map = self.path("out/lesson_v2_slot_map.txt")
        clashes = (
            ("--dataset", self.path("dataset.json"), "--genome", self.path("out/readout_fc.ini"), "--build-slot-map"),
            ("--dataset", self.path("out/../out/cross_route_manifest.txt"), "--genome", self.path("genome.bion"), "--build-slot-map"),
            ("--dataset", slot_map, "--genome", self.path("genome.bion"), "--build-slot-map"),
        )
        for argv in clashes:
            with self.subTest(argv=argv):
                code, _, err = self.cli("build", "--out-dir", self.out, *argv)
                self.assertEqual(code, 2)
                self.assertIn("would overwrite the input", err)
        os.link(self.path("genome.bion"), self.path("out/extra"))
        os.replace(self.path("out/extra"), self.path("out/readout_fc.ini"))  # a hard link to the genome
        self.assertEqual(self.build()[0], 2)
        self.assertEqual(self.read("genome.bion"), GENOME)
        self.write("out/readout_fc.ini", b"")
        self.assertEqual({**self.snapshot(), "out/readout_fc.ini": None, "genome.bion": None},
                         {**before, "out/readout_fc.ini": None, "genome.bion": None})

    def test_slot_map_in_the_output_directory_can_be_reused(self) -> None:
        self.built()
        self.assertEqual(self.build("--slot-map", self.path("out/lesson_v2_slot_map.txt"))[0], 0)

    def test_symlinks_are_refused_in_every_component(self) -> None:
        os.symlink(self.out, self.path("out_link"))
        os.symlink(self.root, self.path("root_link"))
        os.symlink("genome.bion", self.path("genome_link"))
        base = {"--dataset": self.path("dataset.json"), "--genome": self.path("genome.bion"), "--out-dir": self.out}
        changes = (
            ("--out-dir", self.path("out_link")),
            ("--out-dir", self.path("root_link", "out")),
            ("--out-dir", self.path("root_link", "..", "out")),
            ("--genome", self.path("genome_link")),
            ("--genome", self.path("root_link", "genome.bion")),
            ("--dataset", self.path("root_link", "dataset.json")),
        )
        for key, value in changes:
            with self.subTest(value=value):
                argv = [part for pair in {**base, key: value}.items() for part in pair]
                code, _, err = self.cli("build", "--build-slot-map", *argv)
                self.assertEqual(code, 1)
                self.assertIn("is a symlink", err)
                self.assertEqual(os.listdir(self.out), [])
        os.symlink(self.path("elsewhere"), self.path("out/readout_fc.ini"))
        self.assertEqual(self.build()[0], 2)
        self.assertFalse(os.path.exists(self.path("elsewhere")))

    def test_failed_write_leaves_nothing_behind(self) -> None:
        for name in ("os.fsync", "os.fchmod"):
            with self.subTest(name=name), mock.patch(name, side_effect=OSError(28, "No space left on device")):
                self.assertEqual(self.build()[0], 2)
            self.assertEqual(os.listdir(self.out), [])
        self.built()
        before = self.snapshot()
        with mock.patch("os.replace", side_effect=OSError(5, "I/O error")):
            self.assertEqual(self.build()[0], 2)
        with mock.patch("os.fsync", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.build()
        self.assertEqual(self.snapshot(), before)

    def test_outputs_are_removed_when_the_second_check_fails(self) -> None:
        with mock.patch.object(CR, "write_outputs", wraps=CR.write_outputs) as writer:
            writer.side_effect = lambda *args: (writer._mock_wraps(*args), self.write("genome.bion", GENOME + b"x"))
            code, _, err = self.build()
        self.assertEqual(code, 1)
        self.assertIn("CRC32C differs", err)
        self.assertEqual(os.listdir(self.out), [])

    def test_temporary_files_stay_in_the_output_directory(self) -> None:
        with mock.patch("tempfile.mkstemp", wraps=tempfile.mkstemp) as maker:
            self.built()
        self.assertEqual([call.kwargs["dir"] for call in maker.call_args_list], [self.out] * 3)
        self.assertEqual({os.stat(self.path("out", name)).st_mode & 0o777 for name in os.listdir(self.out)}, {0o644})

    def test_command_line_and_io_errors(self) -> None:
        dataset, genome = self.path("dataset.json"), self.path("genome.bion")
        for argv in (
            (),
            ("build",),
            ("build", "--dataset", dataset, "--genome", genome, "--build-slot-map"),
            ("build", "--dataset", dataset, "--genome", genome, "--out-dir", self.out),
            ("build", "--dataset", dataset, "--genome", genome, "--out-dir", self.out, "--build-slot-map", "--slot-map", "x"),
            ("build", "--dataset", dataset, "--genome", genome, "--out-dir", self.path("absent"), "--build-slot-map"),
            ("build", "--dataset", dataset, "--genome", genome, "--out-dir", dataset, "--build-slot-map"),
            ("build", "--dataset", dataset, "--genome", self.path("absent"), "--out-dir", self.out, "--build-slot-map"),
            ("validate", "--manifest", self.path("absent"), "--readout-fc-config", self.path("absent")),
        ):
            with self.subTest(argv=argv):
                self.assertEqual(self.cli(*argv)[0], 2)
        self.assertEqual(os.listdir(self.out), [])

    def test_path_that_the_manifest_cannot_hold(self) -> None:
        for name in ("with space.bion", "a,b.bion", "a#b.bion", "\u00e9.bion"):
            with self.subTest(name=ascii(name)):
                self.write(name, GENOME)
                code, _, err = self.cli(
                    "build", "--dataset", self.path("dataset.json"), "--genome", self.path(name), "--build-slot-map", "--out-dir", self.out
                )
                self.assertEqual(code, 1)
                self.assertIn("cannot hold a path", err)


class TestValidateManifest(CrossRouteCase):
    def setUp(self) -> None:
        super().setUp()
        self.built()

    def test_text_hygiene(self) -> None:
        raw = self.read("out/cross_route_manifest.txt")
        cases = (
            (raw.replace(b"\n", b"\r\n"), "only printable ASCII"),
            (raw.replace(b"X,genome,", b"X,genome, "), "only printable ASCII"),
            (raw.replace(b"X,genome,", b"X,genome,#"), "only printable ASCII"),
            (raw.replace(b"X,genome,", b"X,genome,\xc3\xa9"), "only printable ASCII"),
            (raw[:-1], "no trailing LF"),
            (raw + b"\n", "empty line"),
            (b"\n" + raw, "empty line"),
            (b"", "size 0"),
            (raw + b"C,999,0,positive\n", "data after the E record"),
            (raw + raw.split(b"\n")[-2] + b"\n", "data after the E record"),
            (raw[: raw.rindex(b"E,")], "no E record"),
            (raw.replace(b"H,seed,1\n", b"H,seed,2\n"), "crc32c mismatch"),
            (raw.replace(b"\nE,", b"\nE,1"), "record_count mismatch"),
            (raw[:-9] + raw[-9:].upper().replace(b"0", b"A"), "crc32c"),
        )
        for changed, reason in cases:
            with self.subTest(reason=reason):
                self.assertNotEqual(changed, raw)
                self.refuse_manifest(changed, reason)
        self.refuse_manifest(CR.seal(["X" * 1023] * 256), "larger than 262144 bytes")

    def test_size_limit_is_exact(self) -> None:
        limit = CR.MAX_TEXT_BYTES
        self.assertEqual(len(CR.split_records(b"x" * (limit - 1) + b"\n", "text")), 1)
        with self.assertRaisesRegex(CR.ManifestError, "size 262145"):
            CR.split_records(b"x" * limit + b"\n", "text")

    def test_limits_are_inclusive(self) -> None:
        for changes in (
            {"H,lesson_seq,1": "H,lesson_seq,4294967295", "H,phase,2": "H,phase,1", "H,da_abs_q16,16384": "H,da_abs_q16,0"},
            {"H,base_generation,7": "H,base_generation,0", "H,seed,1": "H,seed,0", "H,margin_spikes,1": "H,margin_spikes,10000"},
            {"H,base_generation,7": "H,base_generation,18446744073709551615", "H,seed,1": "H,seed,18446744073709551615"},
            {"H,resp_end,120": "H,resp_end,999990", "H,trial_ticks,300": "H,trial_ticks,1000000"},
            {"H,stim_ticks,40": "H,stim_ticks,10", "H,resp_begin,40": "H,resp_begin,10", "H,resp_end,120": "H,resp_end,20",
             "H,trial_ticks,300": "H,trial_ticks,30"},
            {"B,200,7.999999999": "B,207,0"},
            {"B,200,7.999999999": "B,0,0.000000000"},
            {"C,100,0,positive": "C,4294967295,0,contrastive", "C,101,1,positive": "C,0,1,positive"},
        ):
            with self.subTest(changes=changes):
                lines = self.records()
                self.assertTrue(set(changes) <= set(lines))
                self.write("out/changed.txt", CR.seal([changes.get(line, line) for line in lines]))
                code, _, err = self.validate("out/changed.txt")
                self.assertEqual(code, 0, err)
        self.refuse_records(self.replaced("B,200,7.999999999", "B,208,1"), "B neuron")
        self.refuse_records(self.replaced("B,200,7.999999999", "B,200,8"), "out of [0, 8) nA")
        self.refuse_records(self.replaced("I,v2_it,14", "I,v2_it,14.000000001"), "out of (0, 14] nA")
        self.refuse_records(self.replaced("I,v2_it,14", "I,v2_it,0.0"), "out of (0, 14] nA")

    def test_clip_count_limit(self) -> None:
        clips = [CR.Clip(i, i % 2, "positive", {code: 1 for code in CODES}) for i in range(1001)]
        CR.check_clips(clips[:1000], 2)
        with self.assertRaisesRegex(CR.ManifestError, "at most 1000"):
            CR.check_clips(clips, 2)

    def test_preamble_and_header_records(self) -> None:
        lines = self.records()
        slot_map = lines[2]
        sha = slot_map.rsplit(",", 1)[1]
        genome_sha, genome_crc = lines[10], lines[11]
        for old, new, reason in (
            ("X,version,1", "X,version,2", "must start with X,version,1"),
            (lines[1], "X,genome,", "needs X,genome,<path>"),
            (lines[1], "X,genom,../genome.bion", "needs X,genome,<path>"),
            (slot_map, "X,slot_map,," + sha, "needs X,slot_map,<path>,<sha256>"),
            (slot_map, "X,slot_mat,lesson_v2_slot_map.txt," + sha, "needs X,slot_map,<path>,<sha256>"),
            (slot_map, "X,slot_map,lesson_v2_slot_map.txt," + sha[:-1] + "G", "SHA-256 is not 64 lower hex"),
            ("I,v2_it,14", "I,a1_aud,14", "in this order"),
            ("H,format,1", "H,format,2", "H,format"),
            (genome_sha, genome_sha[:-1], "H,base_sha256: not lower hex"),
            (genome_crc, genome_crc[:-1] + "A", "H,base_crc32c: not lower hex"),
        ):
            with self.subTest(new=new):
                self.refuse_records(self.replaced(old, new), reason)
        self.refuse_records(lines[:5], "incomplete X and I records")
        self.refuse_records(lines[:18], "incomplete H records")

    def test_record_order(self) -> None:
        lines = self.records()
        for index in range(len(lines)):
            if lines[index].startswith(("X,", "I,", "H,")):
                with self.subTest(line=lines[index][:30]):
                    self.refuse_records(lines[:index] + lines[index + 1 :], "manifest")
                    swapped = list(lines)
                    swapped[index], swapped[index + 1] = swapped[index + 1], swapped[index]
                    self.refuse_records(swapped, "manifest")
        self.refuse_records([*lines, "B,201,1"], "expected record D")
        self.refuse_records([*lines, "R,0,160"], "expected record D")
        self.refuse_records([*lines, "Q,1"], "expected record D")
        self.refuse_records([line for line in lines if not line.startswith("C,")], "before the first C record")

    def test_clip_records(self) -> None:
        lines = self.records()
        self.refuse_records(self.replaced("C,101,1,positive", "C,100,1,positive"), "duplicate clip_id 100")
        self.refuse_records([line for line in lines if line[:2] not in ("C,", "D,")], "at least one clip")
        self.refuse_records(self.replaced("C,101,1,positive", "C,101,3,positive"), "class 3 has no readout")
        self.refuse_records(self.replaced("C,101,1,positive", "C,101,1,Positive"), "unknown clip kind")
        self.refuse_records(self.replaced("C,101,1,positive", "C,4294967296,1,positive"), "C clip_id")
        self.refuse_records(lines[:-1], "no D record for par_att")
        self.refuse_records([*lines, lines[-1]], "repeated D,par_att")
        self.refuse_records([*lines[:-1], "D,par_att," + "0" * 64], "no active bit")
        self.refuse_records([*lines[:-1], "D,vlpfc," + "1" * 64], "unknown D modality")

    def test_modalities_of_a_clip_come_in_any_order(self) -> None:
        lines = self.records()
        want = CR.parse_manifest(CR.seal(lines)).clips
        for order in ((0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            with self.subTest(order=order):
                changed = CR.seal(lines[:-3] + [lines[-3:][index] for index in order])
                self.assertEqual(CR.parse_manifest(changed).clips, want)
                self.write("out/changed.txt", changed)
                self.assertEqual(self.validate("out/changed.txt")[0], 0)

    def test_header_timing(self) -> None:
        for old, new in (
            ("H,stim_ticks,40", "H,stim_ticks,45"),
            ("H,resp_begin,40", "H,resp_begin,41"),
            ("H,resp_end,120", "H,resp_end,125"),
            ("H,trial_ticks,300", "H,trial_ticks,301"),
            ("H,resp_begin,40", "H,resp_begin,30"),
            ("H,resp_end,120", "H,resp_end,40"),
            ("H,trial_ticks,300", "H,trial_ticks,120"),
        ):
            with self.subTest(new=new):
                self.refuse_records(self.replaced(old, new), "timing")
        self.write("out/changed.txt", CR.seal(self.replaced("H,trial_ticks,300", "H,trial_ticks,130")))
        self.assertEqual(self.validate("out/changed.txt")[0], 0)

    def test_readout_against_slices_and_slot_map(self) -> None:
        # Neuron 108 - 1 is in the PAR_ATT slice, whether the slot map binds it or not.
        self.refuse_records(self.replaced("R,0,150", "R,0,107"), "par_att slice")
        self.refuse_records(self.replaced("R,0,150", "R,0,151"), "repeated neuron")
        self.refuse_records(self.replaced("R,0,150", "R,4,150"), "contiguous from 0")
        slot_map = CR.parse_slot_map(self.read("out/lesson_v2_slot_map.txt"))
        bound = next(iter(slot_map["v2_it"].values()))
        manifest = CR.parse_manifest(self.read("out/cross_route_manifest.txt"))
        manifest.readout[0] = (0, bound)
        with self.assertRaisesRegex(CR.ManifestError, "bound by the slot map"):
            CR.check_set(manifest, self.read("out/lesson_v2_slot_map.txt"), GENOME, GOOD_INI)

    def test_genome_checks(self) -> None:
        for data, reason in (
            (GENOME + b"x", "CRC32C differs"),
            (b"BIONV16\0" + GENOME[8:], "not a .bion v15 file"),
            (GENOME[:8] + b"\x10" + GENOME[9:], "not a .bion v15 file"),
            (GENOME[:100], "shorter than"),
        ):
            with self.subTest(reason=reason):
                self.write("genome.bion", data)
                code, _, err = self.validate()
                self.assertEqual(code, 1)
                self.assertIn(reason, err)
        self.write("genome.bion", GENOME)
        sha = "H,base_sha256," + hashlib.sha256(GENOME).hexdigest()
        self.refuse_records(self.replaced(sha, "H,base_sha256," + "0" * 64), "genome: SHA-256")
        os.unlink(self.path("genome.bion"))
        code, _, err = self.validate()
        self.assertEqual(code, 1)
        self.assertIn("cannot be read", err)

    def test_paths_start_at_the_manifest(self) -> None:
        self.write("out/absolute.txt", CR.seal(self.replaced("X,genome,../genome.bion", "X,genome," + self.path("genome.bion"))))
        self.assertEqual(self.validate("out/absolute.txt")[0], 0)
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(self.out)
        self.assertEqual(self.cli("validate", "--manifest", CR.MANIFEST_NAME, "--readout-fc-config", CR.READOUT_INI_NAME)[0], 0)
        os.chdir(cwd)
        os.symlink(self.root, self.path("out/up"))
        os.symlink(self.out, self.path("out/here"))
        for path in ("up/genome.bion", "here/../genome.bion", "here/../../genome.bion"):
            with self.subTest(path=path):
                self.refuse_records(self.replaced("X,genome,../genome.bion", "X,genome," + path), "is a symlink")
        self.refuse_records(self.replaced("X,genome,../genome.bion", "X,genome,../genome.bion/"), "does not name a file")
        self.refuse_records(self.replaced("X,genome,../genome.bion", "X,genome,../out"), "not a regular file")

    def test_file_limits(self) -> None:
        path = self.write("blob", b"x" * 100)
        self.assertEqual(CR.read_regular(path, 100), b"x" * 100)
        with self.assertRaisesRegex(CR.ManifestError, "larger than 99 bytes"):
            CR.read_regular(path, 99)
        with self.assertRaisesRegex(CR.ManifestError, "empty or too long"):
            CR.read_regular("./" * 2046 + "blob", 100)
        with self.assertRaisesRegex(CR.ManifestError, "does not name a file"):
            CR.read_regular("", 100)
        smallest = GENOME[:256]
        header = {"base_sha256": hashlib.sha256(smallest).hexdigest(), "base_crc32c": f"{CR.crc32c(smallest):08x}"}
        CR.check_genome(smallest, header)
        os.mkfifo(self.path("fifo"))  # must neither block nor be read
        with self.assertRaisesRegex(CR.ManifestError, "not a regular file"):
            CR.read_regular(self.path("fifo"), 100)

    def test_every_printable_character_in_a_path(self) -> None:
        name = "".join(chr(code) for code in range(0x21, 0x7F) if chr(code) not in "#,/")
        self.write(name, GENOME)
        self.write("out/changed.txt", CR.seal(self.replaced("X,genome,../genome.bion", "X,genome,../" + name)))
        self.assertEqual(self.validate("out/changed.txt")[0], 0)

    def test_validate_writes_nothing(self) -> None:
        before = self.snapshot()
        with mock.patch("tempfile.mkstemp", side_effect=AssertionError), mock.patch("os.replace", side_effect=AssertionError):
            self.assertEqual(self.validate()[0], 0)
            self.write("bad.ini", b"x\n")
            self.assertEqual(self.validate(ini="bad.ini")[0], 1)
        os.unlink(self.path("bad.ini"))
        self.assertEqual(self.snapshot(), before)


class TestSlotMapText(CrossRouteCase):
    def test_refusals(self) -> None:
        good = ["H,version,2", "H,seed,18446744073709551615", "M,a1_aud,4095,44", "M,v2_it,0,43", "M,v2_it,4095,24", "M,par_att,0,107"]
        self.assertEqual(CR.parse_slot_map(CR.seal(good))["v2_it"], {0: 43, 4095: 24})
        self.assertEqual(CR.parse_slot_map(CR.seal(good[:3]))["a1_aud"], {4095: 44})
        cases = (
            (good[:2], "at least one M record"),
            (["H,version,1", *good[1:]], "H,version,2"),
            ([good[1], good[0], *good[2:]], "H,version,2"),
            ([good[0], "H,salt,1", *good[2:]], "H,seed"),
            ([good[0], "H,seed,01", *good[2:]], "seed"),
            ([*good, "M,v2_it,1,23"], "neuron_id"),
            ([*good, "M,v2_it,1,44"], "neuron_id"),
            ([*good, "M,a1_aud,1,60"], "neuron_id"),
            ([*good, "M,par_att,1,91"], "neuron_id"),
            ([*good, "M,par_att,1,108"], "neuron_id"),
            ([*good, "M,v2_it,4096,30"], "slot_id"),
            ([*good, "M,v2_it,0,30"], "repeated slot"),
            ([*good, "M,v2_it,1,43"], "repeated slot or neuron"),
            ([*good, "M,vlpfc,1,30"], "unknown modality"),
            ([*good, "H,seed,1"], "expected record M"),
        )
        for lines, reason in cases:
            with self.subTest(reason=reason, last=lines[-1]), self.assertRaisesRegex(CR.ManifestError, reason):
                CR.parse_slot_map(CR.seal(lines))

    def test_hash_and_clip_coverage(self) -> None:
        self.built()
        self.write("out/lesson_v2_slot_map.txt", CR.seal(["H,version,2", "H,seed,0", "M,v2_it,0,24"]))
        code, _, err = self.validate()
        self.assertEqual(code, 1)
        self.assertIn("SHA-256 differs from the manifest", err)
        # A map that leaves a clip without stimulus on one probe route is refused, as by the runner.
        slot_map = self.write("map.txt", CR.seal(["H,version,2", "H,seed,0", *(f"M,{code},{bit},{CR.SLICES[code][0] + i}"
                                                  for code in CODES for i, bit in enumerate((0, 5)))]))
        code, _, err = self.build("--slot-map", slot_map)
        self.assertEqual(code, 1)
        self.assertIn("clip 102: no active v2_it bit has a slot", err)


class TestReadoutIni(unittest.TestCase):
    def test_accepted(self) -> None:
        gates = CR.parse_readout_ini(GOOD_INI)
        self.assertEqual([gates[key] for key in CR.GATE_KEYS], [Decimal("0.5"), Decimal("0.5"), 0, 1])
        self.assertEqual(CR.format_readout_ini(gates), GOOD_INI)
        other = b"[readout_fc]\n\nreject_on_self_voice=0\nmax_consecutive_same = 4294967295\nmin_margin = 0\nmin_confidence = 1.0\n"
        self.assertEqual(CR.parse_readout_ini(other)["max_consecutive_same"], 4294967295)
        self.assertEqual(CR.parse_readout_ini(GOOD_INI.ljust(65536, b"\n")), gates)

    def test_refused(self) -> None:
        cases = (
            (GOOD_INI + b"[readout_fc]\n", "second section"),
            (b"[readout_fc]\n" + GOOD_INI, "second section"),
            (GOOD_INI + b"[other]\n", "second section"),
            (GOOD_INI.replace(b"[readout_fc]", b"[other]"), "must start with"),
            (GOOD_INI.replace(b"[readout_fc]\n", b""), "must start with"),
            (GOOD_INI + b"extra = 1\n", "unknown key"),
            (GOOD_INI + b"min_margin = 0.5\n", "repeated key"),
            (GOOD_INI.replace(b"min_margin = 0.5\n", b""), "missing key min_margin"),
            (b"; note\n" + GOOD_INI, "must start with"),
            (GOOD_INI + b"# note\n", "key = value"),
            (GOOD_INI.replace(b"0.5\n", b"0.5 ; note\n"), "key = value"),
            (GOOD_INI.replace(b"\n", b"\r\n"), "only printable ASCII"),
            (GOOD_INI.replace(b" = ", b"\t=\t"), "only printable ASCII"),
            (GOOD_INI.replace(b"min_margin", b" min_margin"), "key = value"),
            (GOOD_INI.replace(b" = ", b": "), "key = value"),
            (GOOD_INI[:-1], "no trailing LF"),
            (b"", "size 0"),
            (b"\n" * 65537, "size 65537"),
            (GOOD_INI.replace(b"voice = 1", b"voice = 2"), "reject_on_self_voice"),
            (GOOD_INI.replace(b"voice = 1", b"voice = true"), "key = value"),
            (GOOD_INI.replace(b"same = 0", b"same = 4294967296"), "max_consecutive_same"),
            (GOOD_INI.replace(b"margin = 0.5", b"margin = 0.0000000001"), "min_margin"),
            (GOOD_INI.replace(b"margin = 0.5", b"margin = 5e-1"), "key = value"),
        )
        for raw, reason in cases:
            with self.subTest(reason=reason, raw=raw[:80]), self.assertRaisesRegex(CR.ManifestError, reason):
                CR.parse_readout_ini(raw)

    def test_chance_level_is_a_float32_comparison(self) -> None:
        gates = CR.parse_readout_ini(GOOD_INI)
        for num_classes, text, accepted in (
            (2, "0.5", True),
            # The accepted value rounds up to the float nearest to 1 / num_classes, the next step of 1e-9 down does not.
            (2, "0.499999986", True),
            (2, "0.499999985", False),
            (3, "0.333333333", True),
            (3, "0.333333329", True),
            (3, "0.333333328", False),
            (7, "0.142857142", True),
            (7, "0.142857141", False),
            (8, "0.125", True),
            (8, "1.0", True),
            (8, "1.000000001", False),
        ):
            with self.subTest(num_classes=num_classes, text=text):
                changed = {**copy.copy(gates), "min_confidence": Decimal(text)}
                if accepted:
                    CR.check_gates(changed, num_classes)
                else:
                    with self.assertRaises(CR.ManifestError):
                        CR.check_gates(changed, num_classes)


if __name__ == "__main__":
    unittest.main()
