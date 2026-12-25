#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Validate and inspect a VLB1 voice latent bank file.

Performs every structural, range, CRC-32C, FP16 finiteness, and optional plasticity
validation enforced by VoiceLatentBank::load_from_memory in src/audio/voice_latent_bank.cpp.
Uses Python 3.9+ standard library only so it works cleanly under `python3 -I`.

Usage:
  python3 scripts/voice_bank/inspect_vlb1.py bank.vlb1 [--json] [--strict-coverage]
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any

VLB1_MAGIC = 0x564C4231  # "VLB1"
VLB1_VERSION = 1
VLB1_ENDIAN_MARKER = 0x1234
MIN_SLOTS = 16
MAX_SLOTS = 64
MEL_BINS = 100
MAX_FRAMES_PER_SLOT = 512
MAX_TONE_TAG = 4
SCENE_ANY = 0xFF

FLAG_HAS_PLASTICITY = 1 << 0
SLOT_FLAG_ACTIVE = 1 << 0
SLOT_FLAG_QUARANTINED = 1 << 1
DIRECTIVE_SPEAK_RESPOND = 1 << 1
DIRECTIVE_SPEAK_INITIATE = 1 << 2

MIN_WEIGHT_Q16 = -65536
MAX_WEIGHT_Q16 = 65536
BACKOFF_STAGE_COUNT = 4
MIN_SLOTS_PER_TONE = 3

HEADER_STRUCT = struct.Struct("<IIHHIIIIIQQII8s")
SLOT_META_STRUCT = struct.Struct("<QIIffHHBBBB32s")
PLASTICITY_STRUCT = struct.Struct("<QQiIIIBBHI")

HEADER_SIZE = HEADER_STRUCT.size  # 64
HEADER_CRC_OFFSET = 52
SLOT_META_SIZE = SLOT_META_STRUCT.size  # 64
PLASTICITY_SIZE = PLASTICITY_STRUCT.size  # 40
MAX_FILE_BYTES = (
    HEADER_SIZE
    + (MAX_SLOTS * SLOT_META_SIZE)
    + (MAX_SLOTS * MAX_FRAMES_PER_SLOT * MEL_BINS * 2)
    + (MAX_SLOTS * PLASTICITY_SIZE)
)

TONE_NAMES = ("calm", "warm", "curious", "cautious", "sleepy")
CRC32C_POLY_REVERSED = 0x82F63B78


class InspectError(ValueError):
    """Raised when a VLB1 file fails any loader validation check."""


def _make_crc32c_table() -> tuple[int, ...]:
    table: list[int] = []
    for i in range(256):
        crc = i
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ CRC32C_POLY_REVERSED
            else:
                crc >>= 1
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE = _make_crc32c_table()


def crc32c(data: bytes | bytearray | memoryview, prev_crc: int = 0) -> int:
    """Compute Castagnoli CRC-32C matching src/core/crc32c.cpp."""
    crc = (prev_crc ^ 0xFFFFFFFF) & 0xFFFFFFFF
    table = _CRC32C_TABLE
    for byte in data:
        crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return (crc ^ 0xFFFFFFFF) & 0xFFFFFFFF


def _check_all_zero(buf: bytes) -> bool:
    return all(b == 0 for b in buf)


def _fp16_bits_to_float(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def validate_bank_bytes(raw: bytes, strict_coverage: bool = False) -> dict[str, Any]:
    """Validate raw VLB1 bytes with full parity against VoiceLatentBank::load_from_memory."""
    total_bytes = len(raw)
    if total_bytes < HEADER_SIZE or total_bytes > MAX_FILE_BYTES:
        raise InspectError(
            f"voice latent bank byte size {total_bytes} out of range ({HEADER_SIZE}..{MAX_FILE_BYTES})"
        )

    (
        magic,
        version,
        endian_marker,
        reserved_hdr,
        slot_count,
        mel_bins,
        max_frames,
        flags,
        reserved_pad,
        total_mel_frames,
        created_epoch_s,
        crc32c_payload,
        crc32c_header,
        hdr_reserved,
    ) = HEADER_STRUCT.unpack_from(raw, 0)

    if magic != VLB1_MAGIC:
        raise InspectError(f"voice latent bank magic mismatch: 0x{magic:08x} != 0x{VLB1_MAGIC:08x}")
    if version != VLB1_VERSION:
        raise InspectError(f"voice latent bank version unsupported: {version} != {VLB1_VERSION}")
    if endian_marker != VLB1_ENDIAN_MARKER or reserved_hdr != 0 or reserved_pad != 0:
        raise InspectError(
            f"voice latent bank endian or header padding invalid "
            f"(endian=0x{endian_marker:04x}, reserved_hdr={reserved_hdr}, reserved_pad={reserved_pad})"
        )
    if not _check_all_zero(hdr_reserved):
        raise InspectError("voice latent bank reserved header bytes non-zero")
    if (flags & ~FLAG_HAS_PLASTICITY) != 0:
        raise InspectError(f"voice latent bank unknown header flags: 0x{flags:08x}")
    if slot_count < MIN_SLOTS or slot_count > MAX_SLOTS:
        raise InspectError(f"voice latent bank slot_count out of range: {slot_count} ({MIN_SLOTS}..{MAX_SLOTS})")
    if mel_bins != MEL_BINS or max_frames != MAX_FRAMES_PER_SLOT:
        raise InspectError(
            f"voice latent bank mel geometry mismatch: mel_bins={mel_bins}, max_frames={max_frames}"
        )
    max_total_frames = slot_count * MAX_FRAMES_PER_SLOT
    if total_mel_frames < slot_count or total_mel_frames > max_total_frames:
        raise InspectError(
            f"voice latent bank total_mel_frames out of range: {total_mel_frames} ({slot_count}..{max_total_frames})"
        )

    expected_hdr_crc = crc32c(memoryview(raw)[:HEADER_CRC_OFFSET])
    if crc32c_header != expected_hdr_crc:
        raise InspectError(
            f"voice latent bank header crc32c mismatch: stored=0x{crc32c_header:08x}, "
            f"expected=0x{expected_hdr_crc:08x}"
        )

    has_plasticity = (flags & FLAG_HAS_PLASTICITY) != 0
    meta_bytes = slot_count * SLOT_META_SIZE
    mel_elems = total_mel_frames * MEL_BINS
    mel_bytes = mel_elems * 2
    plast_bytes = (slot_count * PLASTICITY_SIZE) if has_plasticity else 0
    expected_bytes = HEADER_SIZE + meta_bytes + mel_bytes + plast_bytes
    if total_bytes != expected_bytes:
        raise InspectError(
            f"voice latent bank byte length mismatch: actual={total_bytes}, expected={expected_bytes}"
        )

    actual_payload_crc = crc32c(memoryview(raw)[HEADER_SIZE:])
    if crc32c_payload != actual_payload_crc:
        raise InspectError(
            f"voice latent bank payload crc32c mismatch: stored=0x{crc32c_payload:08x}, "
            f"expected=0x{actual_payload_crc:08x}"
        )

    slots: list[dict[str, Any]] = []
    expected_offset = 0
    cursor = HEADER_SIZE
    for i in range(slot_count):
        (
            topic_hash,
            slot_id,
            mel_offset_frames,
            base_score,
            energy_norm,
            frame_count,
            base_gain_q15,
            tone_tag,
            scene_tag,
            directive_mask,
            slot_flags,
            slot_reserved,
        ) = SLOT_META_STRUCT.unpack_from(raw, cursor)
        cursor += SLOT_META_SIZE

        if slot_id != i:
            raise InspectError(f"voice latent bank slot_id sequence invalid at {i}: got {slot_id}")
        if frame_count == 0 or frame_count > MAX_FRAMES_PER_SLOT:
            raise InspectError(f"voice latent bank slot {i} frame_count out of range: {frame_count}")
        if mel_offset_frames != expected_offset:
            raise InspectError(
                f"voice latent bank slot {i} mel_offset_frames non-contiguous: "
                f"got {mel_offset_frames}, expected {expected_offset}"
            )
        if tone_tag > MAX_TONE_TAG:
            raise InspectError(f"voice latent bank slot {i} tone_tag out of range: {tone_tag}")
        if base_gain_q15 > 32767:
            raise InspectError(f"voice latent bank slot {i} base_gain_q15 out of range: {base_gain_q15}")
        if (directive_mask & ~(DIRECTIVE_SPEAK_RESPOND | DIRECTIVE_SPEAK_INITIATE)) != 0:
            raise InspectError(f"voice latent bank slot {i} directive_mask invalid: 0x{directive_mask:02x}")
        if (slot_flags & ~(SLOT_FLAG_ACTIVE | SLOT_FLAG_QUARANTINED)) != 0:
            raise InspectError(f"voice latent bank slot {i} flags invalid: 0x{slot_flags:02x}")
        if not math.isfinite(base_score) or base_score < -1.0 or base_score > 1.0:
            raise InspectError(f"voice latent bank slot {i} base_score out of range: {base_score}")
        if not math.isfinite(energy_norm) or energy_norm < 0.0 or energy_norm > 1.0:
            raise InspectError(f"voice latent bank slot {i} energy_norm out of range: {energy_norm}")
        if not _check_all_zero(slot_reserved):
            raise InspectError(f"voice latent bank slot {i} reserved bytes non-zero")

        expected_offset += frame_count
        slots.append(
            {
                "slot_id": slot_id,
                "topic_hash": topic_hash,
                "mel_offset_frames": mel_offset_frames,
                "frame_count": frame_count,
                "tone_tag": tone_tag,
                "tone": TONE_NAMES[tone_tag],
                "scene_tag": scene_tag,
                "scene": "any" if scene_tag == SCENE_ANY else scene_tag,
                "directive_mask": directive_mask,
                "directives": [
                    name
                    for name, bit in (
                        ("respond", DIRECTIVE_SPEAK_RESPOND),
                        ("initiate", DIRECTIVE_SPEAK_INITIATE),
                    )
                    if (directive_mask & bit) != 0
                ],
                "flags": slot_flags,
                "active": (slot_flags & SLOT_FLAG_ACTIVE) != 0,
                "quarantined": (slot_flags & SLOT_FLAG_QUARANTINED) != 0,
                "base_gain_q15": base_gain_q15,
                "gain": base_gain_q15 / 32767.0,
                "base_score": base_score,
                "energy_norm": energy_norm,
            }
        )

    if expected_offset != total_mel_frames:
        raise InspectError(
            f"voice latent bank frame sum mismatch: sum={expected_offset}, header={total_mel_frames}"
        )

    # Validate every IEEE-754 binary16 element in the Mel pool is finite (exp != 31).
    mel_u16 = array.array("H")
    mel_u16.frombytes(memoryview(raw)[cursor : cursor + mel_bytes])
    if sys.byteorder != "little":
        mel_u16.byteswap()
    cursor += mel_bytes

    for idx, bits in enumerate(mel_u16):
        if (bits & 0x7C00) == 0x7C00:
            frame_idx = idx // MEL_BINS
            bin_idx = idx % MEL_BINS
            raise InspectError(
                f"voice latent bank contains non-finite fp16 mel value 0x{bits:04x} "
                f"at frame {frame_idx}, bin {bin_idx}"
            )

    # Compute per-slot Mel min/max for inspection visibility.
    for slot in slots:
        start = slot["mel_offset_frames"] * MEL_BINS
        end = start + (slot["frame_count"] * MEL_BINS)
        slot_vals = [_fp16_bits_to_float(bits) for bits in mel_u16[start:end]]
        slot["mel_min"] = min(slot_vals)
        slot["mel_max"] = max(slot_vals)

    plasticity: list[dict[str, Any]] = []
    if has_plasticity:
        for i in range(slot_count):
            (
                cooldown_until_ns,
                last_episode_id,
                weight_q16,
                play_count,
                pos_reward_count,
                neg_reward_count,
                backoff_stage,
                suppressed,
                p_reserved,
                p_reserved_pad,
            ) = PLASTICITY_STRUCT.unpack_from(raw, cursor)
            cursor += PLASTICITY_SIZE

            if weight_q16 < MIN_WEIGHT_Q16 or weight_q16 > MAX_WEIGHT_Q16:
                raise InspectError(f"voice latent bank slot {i} plasticity weight_q16 out of range: {weight_q16}")
            if (
                backoff_stage >= BACKOFF_STAGE_COUNT
                or suppressed > 1
                or p_reserved != 0
                or p_reserved_pad != 0
            ):
                raise InspectError(f"voice latent bank slot {i} plasticity fields invalid")

            plasticity.append(
                {
                    "slot_id": i,
                    "cooldown_until_ns": cooldown_until_ns,
                    "last_episode_id": last_episode_id,
                    "weight_q16": weight_q16,
                    "play_count": play_count,
                    "pos_reward_count": pos_reward_count,
                    "neg_reward_count": neg_reward_count,
                    "backoff_stage": backoff_stage,
                    "suppressed": suppressed,
                }
            )

    slots_by_tone = {name: 0 for name in TONE_NAMES}
    directives_by_tone = {name: {"respond": 0, "initiate": 0} for name in TONE_NAMES}
    for slot in slots:
        tone = slot["tone"]
        slots_by_tone[tone] += 1
        if slot["directive_mask"] & DIRECTIVE_SPEAK_RESPOND:
            directives_by_tone[tone]["respond"] += 1
        if slot["directive_mask"] & DIRECTIVE_SPEAK_INITIATE:
            directives_by_tone[tone]["initiate"] += 1

    if strict_coverage:
        for tone in TONE_NAMES:
            if slots_by_tone[tone] < MIN_SLOTS_PER_TONE:
                raise InspectError(
                    f"strict coverage failed: tone {tone!r} has {slots_by_tone[tone]} < {MIN_SLOTS_PER_TONE} slots"
                )
            if directives_by_tone[tone]["initiate"] < 1:
                raise InspectError(f"strict coverage failed: tone {tone!r} has no 'initiate' slot")
            if directives_by_tone[tone]["respond"] < 1:
                raise InspectError(f"strict coverage failed: tone {tone!r} has no 'respond' slot")

    return {
        "valid": True,
        "file_bytes": total_bytes,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "header": {
            "magic": f"0x{magic:08x}",
            "version": version,
            "endian_marker": f"0x{endian_marker:04x}",
            "slot_count": slot_count,
            "mel_bins": mel_bins,
            "max_frames": max_frames,
            "flags": f"0x{flags:08x}",
            "has_plasticity": has_plasticity,
            "total_mel_frames": total_mel_frames,
            "created_epoch_s": created_epoch_s,
            "crc32c_payload": f"0x{crc32c_payload:08x}",
            "crc32c_header": f"0x{crc32c_header:08x}",
        },
        "slots_by_tone": slots_by_tone,
        "directives_by_tone": directives_by_tone,
        "slots": slots,
        "plasticity": plasticity,
    }


def format_report(info: dict[str, Any]) -> str:
    """Format a human-readable ASCII summary and slot table."""
    hdr = info["header"]
    lines: list[str] = [
        "VLB1 Bank Inspection: VALID",
        f"  bytes            : {info['file_bytes']}",
        f"  sha256           : {info['sha256']}",
        f"  magic / version  : {hdr['magic']} / v{hdr['version']} (endian={hdr['endian_marker']})",
        f"  slots / frames   : {hdr['slot_count']} slots, {hdr['total_mel_frames']} total mel frames "
        f"({hdr['mel_bins']} bins, max {hdr['max_frames']}/slot)",
        f"  flags            : {hdr['flags']} (has_plasticity={hdr['has_plasticity']})",
        f"  created_epoch_s  : {hdr['created_epoch_s']}",
        f"  crc32c header    : {hdr['crc32c_header']}",
        f"  crc32c payload   : {hdr['crc32c_payload']}",
        "  tone coverage    : "
        + ", ".join(
            f"{t}={info['slots_by_tone'][t]}(R:{info['directives_by_tone'][t]['respond']},"
            f"I:{info['directives_by_tone'][t]['initiate']})"
            for t in TONE_NAMES
        ),
        "",
        "Slot Table:",
        "  ID  Tone      Scene  Dirs  Frames  Offset  Gain    Score   Energy  Flags  Mel[min,max]",
        "  --  --------  -----  ----  ------  ------  ------  ------  ------  -----  ----------------",
    ]
    for s in info["slots"]:
        dirs = ("R" if (s["directive_mask"] & DIRECTIVE_SPEAK_RESPOND) else "-") + (
            "I" if (s["directive_mask"] & DIRECTIVE_SPEAK_INITIATE) else "-"
        )
        fl = ("A" if s["active"] else "-") + ("Q" if s["quarantined"] else "-")
        scene_str = str(s["scene"])
        lines.append(
            f"  {s['slot_id']:2d}  {s['tone']:<8s}  {scene_str:>5s}  {dirs:<4s}  "
            f"{s['frame_count']:6d}  {s['mel_offset_frames']:6d}  "
            f"{s['gain']:6.3f}  {s['base_score']:+6.3f}  {s['energy_norm']:6.4f}  "
            f"{fl:<5s}  [{s['mel_min']:+6.2f}, {s['mel_max']:+6.2f}]"
        )
    return "\n".join(lines)


def inspect_file(path: Path, strict_coverage: bool = False) -> dict[str, Any]:
    raw = path.read_bytes()
    return validate_bank_bytes(raw, strict_coverage=strict_coverage)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate and inspect a VLB1 voice latent bank file.")
    parser.add_argument("bank", type=Path, help="Path to .vlb1 file")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit validation report as JSON")
    parser.add_argument(
        "--strict-coverage",
        action="store_true",
        help="Also require >=3 slots and >=1 respond + >=1 initiate per tone",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        info = inspect_file(args.bank, strict_coverage=args.strict_coverage)
    except OSError as exc:
        print(f"error: failed to read {args.bank}: {exc}", file=sys.stderr)
        return 2
    except InspectError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(info, indent=2, ensure_ascii=True))
    else:
        print(format_report(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
