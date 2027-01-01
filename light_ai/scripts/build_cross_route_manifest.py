#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build and validate the inputs of training_harness --eval-cross-route (docs/cross_route_manifest_v1.md).

build     JSON dataset + .bion v15 genome -> cross_route_manifest.txt, readout_fc.ini and, with --build-slot-map, an
          explicit lesson_v2_slot_map.txt chosen from the SDR codes of the clips.
validate  read-only check of a manifest, of the slot map and the genome it names, and of the readout INI.

Whatever is accepted here passes the input checks of the C++ runner (tools/training_cross_route_runner.hpp). A few
rules are stricter on purpose; the document lists them.
Exit codes: 0 success, 1 invalid input, 2 bad command line or file I/O error.
"""

from __future__ import annotations

import argparse
import dataclasses
import decimal
import hashlib
import json
import os
import re
import stat
import struct
import sys
import tempfile
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
sys.dont_write_bytecode = True  # validate writes nothing at all, not even a __pycache__ for the import below

from verify_300k_bion_streaming_proof import _reject_dup_keys, _reject_json_const, crc32c  # noqa: E402

EXIT_OK, EXIT_INVALID, EXIT_USAGE = 0, 1, 2
SUMMARY_SCHEMA = "cross_route_manifest_summary_v1"
DATASET_SCHEMA = "cross_route_dataset_v1"
MANIFEST_NAME, SLOT_MAP_NAME, READOUT_INI_NAME = "cross_route_manifest.txt", "lesson_v2_slot_map.txt", "readout_fc.ini"

# include/training/lesson_format.hpp
MAX_TEXT_BYTES = 262144
MAX_TRIALS = 1000
MIN_CLASSES, MAX_CLASSES = 2, 8
NEURON_LIMIT = 208
FUSED_K = 10
MAX_TRIAL_TICKS = 1000000
MAX_CURRENT_NA, MAX_BIAS_NA_EXCLUSIVE = Decimal(14), Decimal(8)
MAX_U32, MAX_U64 = 2**32 - 1, 2**64 - 1
# Key and inclusive range of every numeric H record, in file order around base_sha256 and base_crc32c.
HEADER_FIELDS: Tuple[Tuple[str, int, int], ...] = (
    ("format", 1, 1),
    ("lesson_seq", 1, MAX_U32),
    ("phase", 1, 2),
    ("base_generation", 0, MAX_U64),
    ("base_sha256", 0, 0),
    ("base_crc32c", 0, 0),
    ("seed", 0, MAX_U64),
    ("da_abs_q16", 0, 16384),
    ("margin_spikes", 1, 10000),
    ("stim_ticks", FUSED_K, MAX_TRIAL_TICKS),
    ("resp_begin", 0, MAX_TRIAL_TICKS),
    ("resp_end", FUSED_K, MAX_TRIAL_TICKS),
    ("trial_ticks", 2 * FUSED_K, MAX_TRIAL_TICKS),
)
GENOME_KEYS = ("base_sha256", "base_crc32c")

# include/training/lesson_v2_map.hpp: modality codes in file order and their half-open slices of Tier-0 neurons.
SLICES: Dict[str, Tuple[int, int]] = {"v2_it": (24, 44), "a1_aud": (44, 60), "par_att": (92, 108)}
SLOT_LIMIT = 4096
SDR_WORDS, SDR_BITS = 4, 256

# include/core/bion_format.hpp
BION_MAGIC, BION_VERSION, BION_HEADER_BYTES, MAX_BION_BYTES = b"BIONV15\0", 15, 256, 64 * 1024 * 1024
MAX_INI_BYTES = 65536  # kMaxIniFileBytes of tools/training_harness_lib.hpp
MAX_DATASET_BYTES = 4 * 1024 * 1024
PATH_MAX = 4096

GATE_KEYS = ("min_confidence", "min_margin", "max_consecutive_same", "reject_on_self_voice")
CLIP_KINDS = ("positive", "contrastive")
NANO = Decimal("1e-9")
MIN_WINDOW_TICKS, MIN_WINDOW_TICKS_AT_STIM_END = 20, 30

UINT_RE = re.compile(r"(?:0|[1-9][0-9]*)")
DECIMAL_RE = re.compile(r"(0|[1-9][0-9]*)(?:\.([0-9]{1,9}))?")
HEX64_RE = re.compile(r"[0-9a-f]{64}")
HEX8_RE = re.compile(r"[0-9a-f]{8}")
PATH_RE = re.compile(r"[!-~]+")  # without '#' and ',', which are checked apart
INI_LINE_RE = re.compile(r"([a-z_]+) ?= ?([0-9.]+)")


class ManifestError(ValueError):
    """The input breaks a rule of the format: exit code 1."""


class UsageError(Exception):
    """The command line cannot be carried out: exit code 2."""


@dataclasses.dataclass
class Clip:
    clip_id: int
    class_id: int
    kind: str
    sdr: Dict[str, int] = dataclasses.field(default_factory=dict)  # modality -> 256-bit code, bit i is slot i


@dataclasses.dataclass
class Manifest:
    genome_path: str = ""
    slot_map_path: str = ""
    slot_map_sha256: str = ""
    currents: Dict[str, Decimal] = dataclasses.field(default_factory=dict)
    header: Dict[str, Any] = dataclasses.field(default_factory=dict)
    readout: List[Tuple[int, int]] = dataclasses.field(default_factory=list)  # (class_id, neuron)
    biases: List[Tuple[int, Decimal]] = dataclasses.field(default_factory=list)
    clips: List[Clip] = dataclasses.field(default_factory=list)

    @property
    def num_classes(self) -> int:
        return len({class_id for class_id, _ in self.readout})


SlotMap = Dict[str, Dict[int, int]]  # modality -> slot_id -> neuron_id


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ManifestError(message)


# ---------------------------------------------------------------------------------------------------------------------
# Strict scalars


def parse_uint(text: str, low: int, high: int, what: str) -> int:
    require(UINT_RE.fullmatch(text) is not None and len(text) <= 20, f"{what}: not a canonical unsigned integer: {text[:40]!r}")
    value = int(text)
    require(low <= value <= high, f"{what}: {value} out of [{low}, {high}]")
    return value


def parse_decimal(text: str, what: str) -> Decimal:
    """The grammar of parse_strict_decimal_nonneg(): a u64, then at most 9 fraction digits."""
    match = DECIMAL_RE.fullmatch(text)
    require(match is not None and len(text) <= 30, f"{what}: not a plain decimal with at most 9 fraction digits: {text[:40]!r}")
    value = Decimal(text)
    require(value < MAX_U64 + 1, f"{what}: too large")
    return value


def format_decimal(value: Decimal) -> str:
    """Canonical text, as append_na() of av_sdr_bridge.hpp: no exponent and no trailing zeros."""
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def check_current(value: Decimal, what: str) -> None:
    require(0 < value <= MAX_CURRENT_NA, f"{what}: {value} out of (0, 14] nA")


def check_bias(value: Decimal, what: str) -> None:
    require(0 <= value < MAX_BIAS_NA_EXCLUSIVE, f"{what}: {value} out of [0, 8) nA")


def to_float32(value: Decimal) -> float:
    """The float that the C++ parser stores: whole + fraction / 10^n in double, then static_cast<float>."""
    whole, _, fraction = format(value, "f").partition(".")
    wide = float(int(whole)) + (float(int(fraction)) / float(10 ** len(fraction)) if fraction else 0.0)
    return float(struct.unpack("<f", struct.pack("<f", wide))[0])


def parse_sdr(text: str, what: str) -> int:
    """Four words of 16 hex digits, word 0 (bits 0-63) first, the digits of a word from its high end."""
    require(HEX64_RE.fullmatch(text) is not None, f"{what}: not 64 lower hex digits")
    code = sum(int(text[16 * word : 16 * (word + 1)], 16) << (64 * word) for word in range(SDR_WORDS))
    require(code != 0, f"{what}: the SDR has no active bit")
    return code


def format_sdr(code: int) -> str:
    return "".join(f"{(code >> (64 * word)) & MAX_U64:016x}" for word in range(SDR_WORDS))


def active_bits(code: int) -> List[int]:
    return [bit for bit in range(SDR_BITS) if (code >> bit) & 1]


# ---------------------------------------------------------------------------------------------------------------------
# Record texts shared by the manifest and the slot map


def split_records(raw: bytes, what: str) -> List[str]:
    """Hygiene of check_input_hygiene(): returns the lines without their LF."""
    require(0 < len(raw) <= MAX_TEXT_BYTES, f"{what}: size {len(raw)} out of [1, {MAX_TEXT_BYTES}] bytes")
    require(raw.endswith(b"\n"), f"{what}: no trailing LF")
    require(
        all(byte == 0x0A or (0x21 <= byte <= 0x7E and byte != 0x23) for byte in raw),
        f"{what}: only printable ASCII without spaces and '#', and LF, is allowed",
    )
    lines = raw[:-1].decode("ascii").split("\n")
    require(all(lines), f"{what}: empty line")
    return lines


def fields_of(line: str, tag: str, count: int, what: str) -> List[str]:
    fields = line.split(",")
    require(len(fields) == count and fields[0] == tag, f"{what}: expected record {tag} with {count} fields, got {line[:80]!r}")
    return fields[1:]


def seal(lines: Sequence[str]) -> bytes:
    """Appends E,<record_count>,<crc32c of every byte before E>."""
    body = "".join(line + "\n" for line in lines).encode("ascii")
    return body + f"E,{len(lines)},{crc32c(body):08x}\n".encode("ascii")


def unseal(raw: bytes, what: str) -> List[str]:
    """Checks the hygiene and the E record, and returns the records before it."""
    lines = split_records(raw, what)
    ends = [index for index, line in enumerate(lines) if line.startswith("E,")]
    require(bool(ends), f"{what}: no E record")
    require(ends[0] == len(lines) - 1, f"{what}: data after the E record")
    count, crc = fields_of(lines[-1], "E", 3, what)
    require(parse_uint(count, 0, MAX_U32, f"{what}: E record_count") == len(lines) - 1, f"{what}: E record_count mismatch")
    require(HEX8_RE.fullmatch(crc) is not None, f"{what}: E crc32c is not 8 lower hex digits")
    body = raw[: len(raw) - len(lines[-1]) - 1]
    require(crc32c(body) == int(crc, 16), f"{what}: E crc32c mismatch")
    return lines[:-1]


# ---------------------------------------------------------------------------------------------------------------------
# Lesson v2 slot map


def format_slot_map(slot_map: SlotMap, seed: int) -> bytes:
    lines = ["H,version,2", f"H,seed,{seed}"]
    lines += [f"M,{code},{slot},{neuron}" for code in SLICES for slot, neuron in sorted(slot_map[code].items())]
    return seal(lines)


def parse_slot_map(raw: bytes) -> SlotMap:
    what = "slot map"
    lines = unseal(raw, what)
    require(len(lines) >= 3, f"{what}: needs H,version, H,seed and at least one M record")
    require(lines[0] == "H,version,2", f"{what}: must start with H,version,2")
    key, seed = fields_of(lines[1], "H", 3, what)
    require(key == "seed", f"{what}: needs H,seed after H,version")
    parse_uint(seed, 0, MAX_U64, f"{what}: seed")
    slot_map: SlotMap = {code: {} for code in SLICES}
    neurons: Set[int] = set()
    for line in lines[2:]:
        code, slot_text, neuron_text = fields_of(line, "M", 4, what)
        require(code in SLICES, f"{what}: unknown modality {code!r}")
        begin, end = SLICES[code]
        slot = parse_uint(slot_text, 0, SLOT_LIMIT - 1, f"{what}: {code} slot_id")
        neuron = parse_uint(neuron_text, begin, end - 1, f"{what}: {code} neuron_id")
        require(slot not in slot_map[code] and neuron not in neurons, f"{what}: repeated slot or neuron in {line!r}")
        slot_map[code][slot] = neuron
        neurons.add(neuron)
    return slot_map


def rank_bits(clips: Sequence[Clip], code: str) -> List[int]:
    """Active bits of a modality, the most informative first.

    The score is the variance over the classes of P(bit active | class), in exact fractions. Equal scores rank by the
    number of clips with the bit, then by the lower bit index.
    """
    class_sizes: Dict[int, int] = {}
    hits: Dict[int, Dict[int, int]] = {}  # bit -> class_id -> clips
    for clip in clips:
        class_sizes[clip.class_id] = class_sizes.get(clip.class_id, 0) + 1
        for bit in active_bits(clip.sdr[code]):
            per_class = hits.setdefault(bit, {})
            per_class[clip.class_id] = per_class.get(clip.class_id, 0) + 1

    def key(bit: int) -> Tuple[Fraction, int, int]:
        rates = [Fraction(hits[bit].get(class_id, 0), size) for class_id, size in class_sizes.items()]
        mean = sum(rates, Fraction(0)) / len(rates)
        variance = sum((rate * rate for rate in rates), Fraction(0)) / len(rates) - mean * mean
        return -variance, -sum(hits[bit].values()), bit

    return sorted(hits, key=key)


def cover_clips(clips: Sequence[Clip], code: str, ranked: Sequence[int]) -> List[int]:
    """Greedy cover: every clip keeps an active bit. Each step takes the bit of most uncovered clips, ties by rank."""
    waiting = [clip.sdr[code] for clip in clips]
    chosen: List[int] = []
    while waiting:
        best = max(ranked, key=lambda bit: sum((sdr >> bit) & 1 for sdr in waiting))  # max() keeps the first of equals
        chosen.append(best)
        waiting = [sdr for sdr in waiting if not (sdr >> best) & 1]
    return chosen


def select_slots(clips: Sequence[Clip], code: str) -> Tuple[List[int], int]:
    """The slots of a modality in ascending order, and how many of them only the coverage rule put there.

    The runner refuses a clip that activates no bound neuron of a probe route. When the best bits leave such a clip, the
    bits of a greedy cover go first and the ranking fills what is left.
    """
    begin, end = SLICES[code]
    capacity = end - begin
    ranked = rank_bits(clips, code)
    top = ranked[:capacity]
    mask = sum(1 << bit for bit in top)
    if all(clip.sdr[code] & mask for clip in clips):
        return sorted(top), 0
    cover = cover_clips(clips, code, ranked)
    require(len(cover) <= capacity, f"{code}: no choice of {capacity} slots found that leaves every clip an active bit")
    covered = set(cover)
    chosen = cover + [bit for bit in ranked if bit not in covered][: capacity - len(cover)]
    return sorted(chosen), len(set(chosen) - set(top))


def build_slot_map(clips: Sequence[Clip]) -> Tuple[SlotMap, Dict[str, int]]:
    """Slots in ascending order on the neurons of the slice in ascending order."""
    slot_map: SlotMap = {}
    forced: Dict[str, int] = {}
    for code, (begin, _) in SLICES.items():
        slots, forced[code] = select_slots(clips, code)
        slot_map[code] = {slot: begin + index for index, slot in enumerate(slots)}
    return slot_map, forced


# ---------------------------------------------------------------------------------------------------------------------
# Manifest


def header_lines(header: Dict[str, Any]) -> List[str]:
    return [f"H,{key},{header[key]}" for key, _, _ in HEADER_FIELDS]


def format_manifest(manifest: Manifest) -> bytes:
    lines = [
        "X,version,1",
        f"X,genome,{manifest.genome_path}",
        f"X,slot_map,{manifest.slot_map_path},{manifest.slot_map_sha256}",
    ]
    lines += [f"I,{code},{format_decimal(manifest.currents[code])}" for code in SLICES]
    lines += header_lines(manifest.header)
    lines += [f"R,{class_id},{neuron}" for class_id, neuron in manifest.readout]
    lines += [f"B,{neuron},{format_decimal(bias)}" for neuron, bias in manifest.biases]
    for clip in manifest.clips:
        lines.append(f"C,{clip.clip_id},{clip.class_id},{clip.kind}")
        lines += [f"D,{code},{format_sdr(clip.sdr[code])}" for code in SLICES]
    return seal(lines)


def check_timing(header: Dict[str, Any]) -> None:
    stim, begin, end, trial = (header[key] for key in ("stim_ticks", "resp_begin", "resp_end", "trial_ticks"))
    require(all(ticks % FUSED_K == 0 for ticks in (stim, begin, end, trial)), f"timing: every tick count must be a multiple of {FUSED_K}")
    require(begin >= stim, "timing: the response window opens before the stimulus ends")
    require(end > begin, "timing: resp_end must be above resp_begin")
    require(trial - end >= FUSED_K, f"timing: trial_ticks must exceed resp_end by at least {FUSED_K}")


def parse_preamble(lines: Sequence[str], manifest: Manifest) -> None:
    what = "manifest"
    require(len(lines) == 3 + len(SLICES), f"{what}: incomplete X and I records")
    require(lines[0] == "X,version,1", f"{what}: must start with X,version,1")
    key, manifest.genome_path = fields_of(lines[1], "X", 3, what)
    require(key == "genome" and manifest.genome_path != "", f"{what}: needs X,genome,<path> after the version")
    key, manifest.slot_map_path, manifest.slot_map_sha256 = fields_of(lines[2], "X", 4, what)
    require(key == "slot_map" and manifest.slot_map_path != "", f"{what}: needs X,slot_map,<path>,<sha256> after the genome")
    require(HEX64_RE.fullmatch(manifest.slot_map_sha256) is not None, f"{what}: slot map SHA-256 is not 64 lower hex digits")
    for code, line in zip(SLICES, lines[3:]):
        key, text = fields_of(line, "I", 3, what)
        require(key == code, f"{what}: I records must be v2_it, a1_aud, par_att in this order")
        manifest.currents[code] = parse_decimal(text, f"I,{code}")
        check_current(manifest.currents[code], f"I,{code}")


def parse_header(lines: Sequence[str], manifest: Manifest) -> None:
    require(len(lines) == len(HEADER_FIELDS), "manifest: incomplete H records")
    for (key, low, high), line in zip(HEADER_FIELDS, lines):
        found, text = fields_of(line, "H", 3, "manifest")
        require(found == key, f"manifest: expected H,{key}, got H,{found}")
        if key in GENOME_KEYS:
            pattern = HEX64_RE if key == "base_sha256" else HEX8_RE
            require(pattern.fullmatch(text) is not None, f"H,{key}: not lower hex digits of the right length")
            manifest.header[key] = text
        else:
            manifest.header[key] = parse_uint(text, low, high, f"H,{key}")
    check_timing(manifest.header)


def check_readout(readout: Sequence[Tuple[int, int]]) -> None:
    """Uniqueness, classes 0 .. n - 1, and no neuron of a sensory slice, bound by the slot map or not."""
    neurons = [neuron for _, neuron in readout]
    classes = {class_id for class_id, _ in readout}
    require(MIN_CLASSES <= len(classes) <= MAX_CLASSES, f"readout: {len(classes)} classes, [{MIN_CLASSES}, {MAX_CLASSES}] allowed")
    require(classes == set(range(len(classes))), "readout: classes must be contiguous from 0")
    require(len(set(neurons)) == len(neurons), "readout: repeated neuron")
    for neuron in neurons:
        for code, (begin, end) in SLICES.items():
            require(not begin <= neuron < end, f"readout: neuron {neuron} lies in the {code} slice [{begin}, {end})")


def check_biases(biases: Sequence[Tuple[int, Decimal]]) -> None:
    require(len({neuron for neuron, _ in biases}) == len(biases), "bias: repeated neuron")
    for neuron, bias in biases:
        check_bias(bias, f"bias of neuron {neuron}")


def check_clips(clips: Sequence[Clip], num_classes: int) -> None:
    require(len(clips) >= 1, "clips: at least one clip is required")
    require(len(clips) <= MAX_TRIALS, f"clips: {len(clips)} clips, at most {MAX_TRIALS} allowed")
    seen: Set[int] = set()
    for clip in clips:
        require(clip.clip_id not in seen, f"clips: duplicate clip_id {clip.clip_id}")
        seen.add(clip.clip_id)
        require(clip.class_id < num_classes, f"clip {clip.clip_id}: class {clip.class_id} has no readout")
        missing = [code for code in SLICES if code not in clip.sdr]
        require(not missing, f"clip {clip.clip_id}: no D record for {', '.join(missing)}")
    unused = set(range(num_classes)) - {clip.class_id for clip in clips}
    require(not unused, f"clips: no clip for class {', '.join(map(str, sorted(unused)))}")


def take_while(lines: Sequence[str], start: int, tag: str) -> int:
    """Index after the run of records with this tag that begins at start."""
    while start < len(lines) and lines[start].startswith(tag + ","):
        start += 1
    return start


def parse_clip_records(lines: Sequence[str]) -> List[Clip]:
    clips: List[Clip] = []
    for line in lines:
        if line.startswith("C,"):
            clip_id, class_id, kind = fields_of(line, "C", 4, "manifest")
            require(kind in CLIP_KINDS, f"manifest: unknown clip kind {kind!r}")
            clips.append(Clip(parse_uint(clip_id, 0, MAX_U32, "C clip_id"), parse_uint(class_id, 0, MAX_U32, "C class_id"), kind))
            continue
        code, text = fields_of(line, "D", 3, "manifest")
        require(bool(clips), "manifest: D record before the first C record")
        require(code in SLICES, f"manifest: unknown D modality {code!r}")
        require(code not in clips[-1].sdr, f"clip {clips[-1].clip_id}: repeated D,{code}")
        clips[-1].sdr[code] = parse_sdr(text, f"clip {clips[-1].clip_id}: D,{code}")
    return clips


def parse_manifest(raw: bytes) -> Manifest:
    lines = unseal(raw, "manifest")
    manifest = Manifest()
    header_at = 3 + len(SLICES)
    readout_at = header_at + len(HEADER_FIELDS)
    parse_preamble(lines[:header_at], manifest)
    parse_header(lines[header_at:readout_at], manifest)
    bias_at = take_while(lines, readout_at, "R")
    clips_at = take_while(lines, bias_at, "B")
    for line in lines[readout_at:bias_at]:
        class_id, neuron = fields_of(line, "R", 3, "manifest")
        record = parse_uint(class_id, 0, MAX_CLASSES - 1, "R class_id"), parse_uint(neuron, 0, NEURON_LIMIT - 1, "R neuron")
        manifest.readout.append(record)
    for line in lines[bias_at:clips_at]:
        neuron, bias = fields_of(line, "B", 3, "manifest")
        manifest.biases.append((parse_uint(neuron, 0, NEURON_LIMIT - 1, "B neuron"), parse_decimal(bias, "B bias_na")))
    manifest.clips = parse_clip_records(lines[clips_at:])
    check_readout(manifest.readout)
    check_biases(manifest.biases)
    check_clips(manifest.clips, manifest.num_classes)
    return manifest


# ---------------------------------------------------------------------------------------------------------------------
# Readout gates


def format_readout_ini(gates: Dict[str, Any]) -> bytes:
    lines = ["[readout_fc]"] + [f"{key} = {format_decimal(Decimal(gates[key]))}" for key in GATE_KEYS]
    return "".join(line + "\n" for line in lines).encode("ascii")


def parse_readout_ini(raw: bytes) -> Dict[str, Any]:
    what = "readout INI"
    require(0 < len(raw) <= MAX_INI_BYTES, f"{what}: size {len(raw)} out of [1, {MAX_INI_BYTES}] bytes")
    require(all(byte == 0x0A or 0x20 <= byte <= 0x7E for byte in raw), f"{what}: only printable ASCII and LF is allowed")
    require(raw.endswith(b"\n"), f"{what}: no trailing LF")
    lines = [line for line in raw.decode("ascii").split("\n") if line]
    require(bool(lines) and lines[0] == "[readout_fc]", f"{what}: must start with [readout_fc]")
    gates: Dict[str, Any] = {}
    for line in lines[1:]:
        require(not line.startswith("["), f"{what}: a second section header: {line[:80]!r}")
        match = INI_LINE_RE.fullmatch(line)
        require(match is not None, f"{what}: not a 'key = value' line: {line[:80]!r}")
        key, text = match.groups() if match is not None else ("", "")
        require(key in GATE_KEYS, f"{what}: unknown key {key!r}")
        require(key not in gates, f"{what}: repeated key {key!r}")
        if key in ("min_confidence", "min_margin"):
            gates[key] = parse_decimal(text, key)
        else:
            gates[key] = parse_uint(text, 0, MAX_U32 if key == "max_consecutive_same" else 1, key)
    missing = [key for key in GATE_KEYS if key not in gates]
    require(not missing, f"{what}: missing key {', '.join(missing)}")
    return gates


def check_gates(gates: Dict[str, Any], num_classes: int) -> None:
    require(gates["min_confidence"] <= 1, "min_confidence: above 1")
    # The runner compares the float it stores: 0.333333333 is not below 1 / 3, although the double would be.
    require(to_float32(gates["min_confidence"]) >= 1.0 / num_classes, f"min_confidence: below chance, 1 / {num_classes}")


# ---------------------------------------------------------------------------------------------------------------------
# The set as a whole


def check_genome(raw: bytes, header: Dict[str, Any]) -> None:
    require(len(raw) >= BION_HEADER_BYTES, "genome: shorter than a .bion header")
    version = struct.unpack_from("<H", raw, 8)[0]
    require(raw[:8] == BION_MAGIC and version == BION_VERSION, "genome: not a .bion v15 file")
    require(f"{crc32c(raw):08x}" == header["base_crc32c"], "genome: CRC32C differs from H,base_crc32c")
    require(hashlib.sha256(raw).hexdigest() == header["base_sha256"], "genome: SHA-256 differs from H,base_sha256")


def check_full_lesson_size(manifest: Manifest, slot_map: SlotMap) -> None:
    """The runner renders every route as a Lesson v1 text with the same size limit; the full route is the longest."""
    lines = header_lines(manifest.header)
    lines += [f"R,{class_id},{neuron}" for class_id, neuron in manifest.readout]
    lines += [f"B,{neuron},{format_decimal(bias)}" for neuron, bias in manifest.biases]
    currents = {code: format_decimal(current) for code, current in manifest.currents.items()}
    for index, clip in enumerate(manifest.clips):
        for code, slots in slot_map.items():
            lines += [f"P,{index},{neuron},{currents[code]}" for slot, neuron in slots.items() if (clip.sdr[code] >> slot) & 1]
        lines.append(f"T,{index},{index},{clip.class_id}")
    size = sum(len(line) + 1 for line in lines) + len(f"E,{len(lines)},00000000\n")
    require(size <= MAX_TEXT_BYTES, f"clips: their full_av lesson takes {size} bytes, at most {MAX_TEXT_BYTES} allowed: use fewer clips")


def modality_stats(clips: Sequence[Clip], slot_map: SlotMap) -> Dict[str, Dict[str, Any]]:
    """Also refuses a clip without a bound active bit: its probe route would have no stimulus."""
    stats: Dict[str, Dict[str, Any]] = {}
    for code, (begin, end) in SLICES.items():
        mask = sum(1 << slot for slot in slot_map[code])
        total = bound = 0
        for clip in clips:
            hits = bin(clip.sdr[code] & mask).count("1")
            require(hits > 0, f"clip {clip.clip_id}: no active {code} bit has a slot, the runner would refuse the probe route")
            total += bin(clip.sdr[code]).count("1")
            bound += hits
        selected = len(slot_map[code])
        stats[code] = {
            "selected_slots": selected,
            "unused_slot_capacity": end - begin - selected,
            "active_bit_coverage": round(bound / total, 6),
            "unbound_active_bit_skips": total - bound,
        }
    return stats


def window_warnings(header: Dict[str, Any]) -> List[Dict[str, str]]:
    width = header["resp_end"] - header["resp_begin"]
    at_stimulus_end = header["resp_begin"] == header["stim_ticks"]
    if width >= (MIN_WINDOW_TICKS_AT_STIM_END if at_stimulus_end else MIN_WINDOW_TICKS):
        return []
    message = (
        f"response window [{header['resp_begin']}, {header['resp_end']}) is only {width} ticks wide"
        f"{' and opens as the stimulus ends' if at_stimulus_end else ''}: all four routes share it, and the single-modality "
        "probes answer later than full_av, so their recall may be 0 for timing alone"
    )
    return [{"code": "narrow_response_window", "message": message}]


def check_set(manifest: Manifest, slot_map_raw: bytes, genome_raw: bytes, ini_raw: bytes) -> Dict[str, Any]:
    """Every rule that needs more than one file. Returns the part of the summary that follows from the contents."""
    require(hashlib.sha256(slot_map_raw).hexdigest() == manifest.slot_map_sha256, "slot map: SHA-256 differs from the manifest")
    slot_map = parse_slot_map(slot_map_raw)
    bound = {neuron for slots in slot_map.values() for neuron in slots.values()}
    require(bound.isdisjoint(neuron for _, neuron in manifest.readout), "readout: a neuron is bound by the slot map")
    check_genome(genome_raw, manifest.header)
    check_gates(parse_readout_ini(ini_raw), manifest.num_classes)
    modalities = modality_stats(manifest.clips, slot_map)
    check_full_lesson_size(manifest, slot_map)
    return {
        "num_classes": manifest.num_classes,
        "clips": len(manifest.clips),
        "contrastive_clips": sum(clip.kind == "contrastive" for clip in manifest.clips),
        "genome_sha256": manifest.header["base_sha256"],
        "genome_crc32c": manifest.header["base_crc32c"],
        "slot_map_sha256": manifest.slot_map_sha256,
        "modalities": modalities,
        "warnings": window_warnings(manifest.header),
    }


# ---------------------------------------------------------------------------------------------------------------------
# Files


def open_without_symlinks(path: str, flags: int) -> int:
    """Opens path component by component from a directory descriptor, so no component can be a symlink, '..' included."""
    require(0 < len(os.fsencode(path)) < PATH_MAX, "path: empty or too long")
    fd = os.open("/" if path.startswith("/") else ".", os.O_PATH | os.O_DIRECTORY | os.O_CLOEXEC)
    names = [name for name in path.split("/") if name not in ("", ".")]
    try:
        for index, name in enumerate(names):
            if stat.S_ISLNK(os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode):
                raise ManifestError(f"{path}: {name!r} is a symlink")
            step = flags if index + 1 == len(names) else os.O_PATH | os.O_DIRECTORY
            following = os.open(name, step | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd)
            os.close(fd)
            fd = following
    except BaseException:
        os.close(fd)
        raise
    return fd


def read_regular(path: str, max_bytes: int) -> bytes:
    require(path.rsplit("/", 1)[-1] not in ("", ".", ".."), f"{path!r}: does not name a file")
    fd = open_without_symlinks(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        require(stat.S_ISREG(os.fstat(fd).st_mode), f"{path}: not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            raw = handle.read(max_bytes + 1)
    finally:
        os.close(fd)
    require(len(raw) <= max_bytes, f"{path}: larger than {max_bytes} bytes")
    return raw


def read_named(manifest_path: str, path: str, max_bytes: int) -> bytes:
    """A file named in the manifest. That it cannot be read is a fault of the manifest, not of the command line."""
    full = os.path.join(os.path.dirname(manifest_path), path)  # as resolve_path(): an absolute path stays as it is
    try:
        return read_regular(full, max_bytes)
    except OSError as exc:
        raise ManifestError(f"the manifest names a file that cannot be read: {exc}") from exc


def validate_files(command: str, manifest_path: str, ini_path: str) -> Dict[str, Any]:
    manifest_raw = read_regular(manifest_path, MAX_TEXT_BYTES)
    manifest = parse_manifest(manifest_raw)
    slot_map_raw = read_named(manifest_path, manifest.slot_map_path, MAX_TEXT_BYTES)
    ini_raw = read_regular(ini_path, MAX_INI_BYTES)
    genome_raw = read_named(manifest_path, manifest.genome_path, MAX_BION_BYTES)
    return {
        "schema": SUMMARY_SCHEMA,
        "command": command,
        "manifest": manifest_path,
        "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "readout_fc_config": ini_path,
        "genome": manifest.genome_path,
        "slot_map": manifest.slot_map_path,
        **check_set(manifest, slot_map_raw, genome_raw, ini_raw),
    }


def check_outputs(out_dir: str, names: Sequence[str], inputs: Sequence[str]) -> None:
    """The directory must exist without symlinks on the way, and no output may replace an input or a special file."""
    try:
        os.close(open_without_symlinks(out_dir, os.O_RDONLY | os.O_DIRECTORY))
    except OSError as exc:
        raise UsageError(f"--out-dir must be an existing directory: {exc}") from exc
    for name in names:
        target = os.path.join(out_dir, name)
        for source in inputs:
            same = os.path.exists(target) and os.path.exists(source) and os.path.samefile(target, source)
            if same or os.path.realpath(target) == os.path.realpath(source):
                raise UsageError(f"output {target} would overwrite the input {source}")
        if os.path.lexists(target) and not stat.S_ISREG(os.lstat(target).st_mode):
            raise UsageError(f"output {target} exists and is not a regular file")


def sync_dir(path: str) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_outputs(out_dir: str, files: Dict[str, bytes]) -> None:
    """Writes and syncs every temporary file before the first replace. The manifest comes last: until then an older
    manifest in the directory no longer matches its slot map and is refused."""
    waiting: Dict[str, str] = {}  # name -> temporary path
    try:
        for name, data in files.items():
            fd, waiting[name] = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=out_dir)
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fchmod(fd, 0o644)
                os.fsync(fd)
        for name in files:
            os.replace(waiting[name], os.path.join(out_dir, name))
            del waiting[name]
        sync_dir(out_dir)
    finally:
        for temporary in waiting.values():
            os.unlink(temporary)


# ---------------------------------------------------------------------------------------------------------------------
# Dataset JSON


def load_dataset(raw: bytes) -> Dict[str, Any]:
    try:
        data = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_reject_dup_keys, parse_constant=_reject_json_const, parse_float=Decimal
        )
    except (ValueError, RecursionError, decimal.DecimalException) as exc:
        raise ManifestError(f"dataset: {exc}") from exc
    return data


def take_object(value: Any, what: str, keys: Sequence[str], optional: Sequence[str] = ()) -> Dict[str, Any]:
    require(isinstance(value, dict), f"{what}: must be an object")
    unknown = sorted(set(value) - set(keys) - set(optional))
    missing = sorted(set(keys) - set(value))
    require(not unknown, f"{what}: unknown key {', '.join(map(ascii, unknown))}")
    require(not missing, f"{what}: missing key {', '.join(missing)}")
    return value


def take_list(value: Any, what: str) -> List[Any]:
    require(isinstance(value, list), f"{what}: must be an array")
    return value


def take_int(value: Any, low: int, high: int, what: str) -> int:
    require(type(value) is int, f"{what}: must be an integer")  # bool is a subclass of int
    require(low <= value <= high, f"{what}: out of [{low}, {high}]")
    return value


def take_decimal(value: Any, high: Decimal, what: str) -> Decimal:
    """A JSON number in [0, high], rounded to the step of 1e-9 as llround() does. The caller checks the result again."""
    require(type(value) in (int, Decimal), f"{what}: must be a number")
    number = Decimal(value)
    require(0 <= number <= high, f"{what}: out of [0, {high}]")
    with decimal.localcontext() as ctx:
        ctx.prec = 50
        return number.quantize(NANO, rounding=decimal.ROUND_HALF_UP)


def take_clip(value: Any, what: str) -> Clip:
    data = take_object(value, what, ("clip_id", "class_id", "kind", "sdr"))
    clip_id = take_int(data["clip_id"], 0, MAX_U32, f"{what}.clip_id")
    require(data["kind"] in CLIP_KINDS, f"{what}.kind: must be one of {', '.join(CLIP_KINDS)}")
    codes = take_object(data["sdr"], f"{what}.sdr", tuple(SLICES))
    require(all(isinstance(text, str) for text in codes.values()), f"{what}.sdr: every code must be a string")
    sdr = {code: parse_sdr(codes[code], f"{what}.sdr.{code}") for code in SLICES}
    return Clip(clip_id, take_int(data["class_id"], 0, MAX_CLASSES - 1, f"{what}.class_id"), data["kind"], sdr)


def take_biases(value: Any) -> Iterator[Tuple[int, Decimal]]:
    for index, item in enumerate(take_list(value, "biases")):
        what = f"biases[{index}]"
        data = take_object(item, what, ("neuron", "bias_na"))
        bias = take_decimal(data["bias_na"], MAX_BIAS_NA_EXCLUSIVE, f"{what}.bias_na")
        yield take_int(data["neuron"], 0, NEURON_LIMIT - 1, f"{what}.neuron"), bias


def read_dataset(raw: bytes) -> Tuple[Manifest, Dict[str, Any]]:
    """The manifest without its files, and the readout gates."""
    data = take_object(
        load_dataset(raw), "dataset", ("schema", "lesson", "currents_na", "readout_groups", "readout_fc", "clips"), ("biases",)
    )
    require(data["schema"] == DATASET_SCHEMA, f"dataset.schema: must be {DATASET_SCHEMA!r}")
    manifest = Manifest()

    fields = [field for field in HEADER_FIELDS if field[0] not in GENOME_KEYS and field[0] != "format"]
    lesson = take_object(data["lesson"], "lesson", [key for key, _, _ in fields])
    manifest.header = {key: take_int(lesson[key], low, high, f"lesson.{key}") for key, low, high in fields}
    manifest.header["format"] = 1
    check_timing(manifest.header)

    currents = take_object(data["currents_na"], "currents_na", tuple(SLICES))
    manifest.currents = {code: take_decimal(currents[code], MAX_CURRENT_NA, f"currents_na.{code}") for code in SLICES}
    for code, current in manifest.currents.items():
        check_current(current, f"currents_na.{code}")

    for class_id, group in enumerate(take_list(data["readout_groups"], "readout_groups")):
        what = f"readout_groups[{class_id}]"
        manifest.readout += [(class_id, take_int(neuron, 0, NEURON_LIMIT - 1, what)) for neuron in take_list(group, what)]
    check_readout(manifest.readout)
    manifest.biases = list(take_biases(data.get("biases", [])))
    check_biases(manifest.biases)
    manifest.clips = [take_clip(clip, f"clips[{index}]") for index, clip in enumerate(take_list(data["clips"], "clips"))]
    check_clips(manifest.clips, manifest.num_classes)

    source = take_object(data["readout_fc"], "readout_fc", GATE_KEYS)
    gates: Dict[str, Any] = {
        "min_confidence": take_decimal(source["min_confidence"], Decimal(1), "min_confidence"),
        "min_margin": take_decimal(source["min_margin"], Decimal(MAX_U64), "min_margin"),
    }
    gates["max_consecutive_same"] = take_int(source["max_consecutive_same"], 0, MAX_U32, "max_consecutive_same")
    require(type(source["reject_on_self_voice"]) is bool, "reject_on_self_voice: must be true or false")
    gates["reject_on_self_voice"] = int(source["reject_on_self_voice"])
    check_gates(gates, manifest.num_classes)
    return manifest, gates


# ---------------------------------------------------------------------------------------------------------------------
# Commands


def path_from(out_dir: str, path: str) -> str:
    """The path as the manifest in out_dir names it. Neither path has a symlink, so the text form is the real one."""
    relative = os.path.relpath(path, out_dir)
    allowed = PATH_RE.fullmatch(relative) is not None and "#" not in relative and "," not in relative
    require(allowed, f"{relative!r}: the manifest cannot hold a path with spaces, commas, '#' or non-ASCII characters")
    return relative


def run_build(args: argparse.Namespace) -> Dict[str, Any]:
    names = [READOUT_INI_NAME, MANIFEST_NAME]
    inputs = [args.dataset, args.genome]
    if args.build_slot_map:
        names.insert(0, SLOT_MAP_NAME)
    else:
        inputs.append(args.slot_map)
    check_outputs(args.out_dir, names, inputs)

    manifest, gates = read_dataset(read_regular(args.dataset, MAX_DATASET_BYTES))
    genome_raw = read_regular(args.genome, MAX_BION_BYTES)
    manifest.genome_path = path_from(args.out_dir, args.genome)
    manifest.header["base_sha256"] = hashlib.sha256(genome_raw).hexdigest()
    manifest.header["base_crc32c"] = f"{crc32c(genome_raw):08x}"
    forced: Dict[str, int] = {}
    if args.build_slot_map:
        slot_map, forced = build_slot_map(manifest.clips)
        slot_map_raw = format_slot_map(slot_map, 0)
        manifest.slot_map_path = SLOT_MAP_NAME
    else:
        slot_map_raw = read_regular(args.slot_map, MAX_TEXT_BYTES)
        manifest.slot_map_path = path_from(args.out_dir, args.slot_map)
    manifest.slot_map_sha256 = hashlib.sha256(slot_map_raw).hexdigest()

    contents = {SLOT_MAP_NAME: slot_map_raw, READOUT_INI_NAME: format_readout_ini(gates), MANIFEST_NAME: format_manifest(manifest)}
    check_set(parse_manifest(contents[MANIFEST_NAME]), slot_map_raw, genome_raw, contents[READOUT_INI_NAME])
    write_outputs(args.out_dir, {name: contents[name] for name in names})
    try:
        summary = validate_files("build", os.path.join(args.out_dir, MANIFEST_NAME), os.path.join(args.out_dir, READOUT_INI_NAME))
    except (ManifestError, OSError):  # an input or an output changed after the check in memory: leave nothing to trust
        for name in names:
            os.unlink(os.path.join(args.out_dir, name))
        raise
    summary["slot_map_mode"] = "built" if args.build_slot_map else "existing"
    for code, count in forced.items():
        summary["modalities"][code]["coverage_forced_slots"] = count
    return summary


def run_validate(args: argparse.Namespace) -> Dict[str, Any]:
    return validate_files("validate", args.manifest, args.readout_fc_config)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inputs of training_harness --eval-cross-route.", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="write the manifest, the INI and, if asked, the slot map", allow_abbrev=False)
    build.add_argument("--dataset", required=True, help="JSON dataset, schema " + DATASET_SCHEMA)
    build.add_argument("--genome", required=True, help=".bion v15 genome")
    slots = build.add_mutually_exclusive_group(required=True)
    slots.add_argument("--slot-map", help="existing lesson_v2_map text to validate and reference")
    slots.add_argument("--build-slot-map", action="store_true", help="choose the slots from the SDR codes of the clips")
    build.add_argument("--out-dir", required=True, help="existing directory for the outputs")
    build.set_defaults(run=run_build)
    validate = commands.add_parser("validate", help="read-only check", allow_abbrev=False)
    validate.add_argument("--manifest", required=True)
    validate.add_argument("--readout-fc-config", required=True)
    validate.set_defaults(run=run_validate)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = args.run(args)
    except (ManifestError, UsageError, OSError) as exc:
        print("error: " + str(exc).encode("ascii", "backslashreplace").decode("ascii"), file=sys.stderr)
        return EXIT_INVALID if isinstance(exc, ManifestError) else EXIT_USAGE
    for warning in summary["warnings"]:
        print(f"warning: {warning['code']}: {warning['message']}", file=sys.stderr)
    print(json.dumps(summary, indent=2))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
