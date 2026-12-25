#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build a VLB1 textless voice latent bank from a strict JSON manifest and 24 kHz mono PCM WAV files.

Matches the binary ABI and validation rules in:
  - include/audio/voice_latent_bank.hpp
  - src/audio/voice_latent_bank.cpp
  - src/core/crc32c.cpp

Usage:
  python3 scripts/voice_bank/build_vlb1.py manifest.json -o bank.vlb1 [--created-epoch 0] [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import stat
import struct
import sys
import tempfile
from typing import Any
import wave

import numpy as np

# Binary format constants (include/audio/voice_latent_bank.hpp)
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

# Vocos 24 kHz Mel transform constants
SAMPLE_RATE_HZ = 24000
N_FFT = 1024
HOP_LENGTH = 256
PAD_SAMPLES = N_FFT // 2  # 512
F_MIN_HZ = 0.0
F_MAX_HZ = 12000.0
LOG_FLOOR = 1e-7

# Audio admission thresholds
MIN_DURATION_S = 0.1
MAX_DURATION_S = 2.0
MIN_SAMPLES = int(round(MIN_DURATION_S * SAMPLE_RATE_HZ))  # 2400
MAX_SAMPLES = int(round(MAX_DURATION_S * SAMPLE_RATE_HZ))  # 48000
MIN_RMS = 0.003
MAX_DC_OFFSET = 0.01
MAX_CONSECUTIVE_CLIP = 3
MIN_SLOTS_PER_TONE = 3

TONE_NAMES = ("calm", "warm", "curious", "cautious", "sleepy")
TONE_TO_TAG = {name: idx for idx, name in enumerate(TONE_NAMES)}
DIRECTIVE_TO_BIT = {
    "respond": DIRECTIVE_SPEAK_RESPOND,
    "initiate": DIRECTIVE_SPEAK_INITIATE,
}
REQUIRED_SLOT_KEYS = frozenset({"wav", "tone", "scene", "directives", "gain", "base_score"})
FORBIDDEN_TEXT_KEYS = frozenset({"text", "transcript", "phrase"})

CRC32C_POLY_REVERSED = 0x82F63B78


class BuildError(ValueError):
    """Raised when manifest, WAV input, or output constraints fail."""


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


def make_periodic_hann_window(n_fft: int = N_FFT) -> np.ndarray:
    """Periodic Hann window matching torch.hann_window(n_fft, periodic=True)."""
    n = np.arange(n_fft, dtype=np.float64)
    return 0.5 * (1.0 - np.cos((2.0 * np.pi * n) / float(n_fft)))


def make_htk_mel_filterbank(
    n_fft: int = N_FFT,
    sample_rate: int = SAMPLE_RATE_HZ,
    n_mels: int = MEL_BINS,
    f_min: float = F_MIN_HZ,
    f_max: float = F_MAX_HZ,
) -> np.ndarray:
    """Unnormalized HTK triangular Mel filterbank of shape (n_fft // 2 + 1, n_mels)."""
    n_freqs = (n_fft // 2) + 1
    all_freqs = np.linspace(0.0, float(sample_rate) / 2.0, n_freqs, dtype=np.float64)

    m_min = 2595.0 * np.log10(1.0 + (f_min / 700.0))
    m_max = 2595.0 * np.log10(1.0 + (f_max / 700.0))
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = 700.0 * (np.power(10.0, m_pts / 2595.0) - 1.0)

    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[np.newaxis, :] - all_freqs[:, np.newaxis]

    down_slopes = (-slopes[:, :-2]) / f_diff[:-1][np.newaxis, :]
    up_slopes = slopes[:, 2:] / f_diff[1:][np.newaxis, :]
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes))
    return fb


_HANN_WINDOW = make_periodic_hann_window()
_MEL_FILTERBANK = make_htk_mel_filterbank()


def compute_vocos_log_mel(samples: np.ndarray) -> np.ndarray:
    """Compute Vocos 24 kHz log-mel spectrogram (float64, shape [n_frames, 100]).

    samples must be 1-D finite floating point audio scaled to [-1, 1] with length >= PAD_SAMPLES + 1.
    """
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 1:
        raise BuildError("audio samples must be 1-D")
    n_samples = int(arr.shape[0])
    if n_samples <= PAD_SAMPLES:
        raise BuildError(f"audio too short for reflect padding ({n_samples} <= {PAD_SAMPLES})")
    if not np.all(np.isfinite(arr)):
        raise BuildError("audio samples contain non-finite values")

    padded = np.pad(arr, (PAD_SAMPLES, PAD_SAMPLES), mode="reflect")
    n_frames = (n_samples // HOP_LENGTH) + 1
    if n_frames < 1 or n_frames > MAX_FRAMES_PER_SLOT:
        raise BuildError(f"mel frame count out of range: {n_frames} (expected 1..{MAX_FRAMES_PER_SLOT})")

    starts = np.arange(n_frames, dtype=np.int64) * HOP_LENGTH
    indices = starts[:, np.newaxis] + np.arange(N_FFT, dtype=np.int64)[np.newaxis, :]
    frames = padded[indices] * _HANN_WINDOW[np.newaxis, :]

    spec_mag = np.abs(np.fft.rfft(frames, n=N_FFT, axis=-1))
    mel = spec_mag @ _MEL_FILTERBANK
    log_mel = np.log(np.maximum(mel, LOG_FLOOR))
    if not np.all(np.isfinite(log_mel)):
        raise BuildError("computed log-mel contains non-finite values")
    return log_mel


def log_mel_to_fp16_le(log_mel: np.ndarray) -> np.ndarray:
    """Convert log-mel float array [n_frames, 100] to little-endian IEEE-754 fp16."""
    mel_fp16 = np.asarray(log_mel, dtype="<f2")
    if mel_fp16.ndim != 2 or mel_fp16.shape[1] != MEL_BINS:
        raise BuildError(f"unexpected mel shape: {mel_fp16.shape}")
    if not np.all(np.isfinite(mel_fp16)):
        raise BuildError("fp16 mel conversion produced non-finite value")
    return mel_fp16


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise BuildError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _reject_json_constant(token: str) -> Any:
    raise BuildError(f"non-standard JSON numeric constant rejected: {token!r}")


def load_strict_json(path: Path) -> Any:
    """Load JSON rejecting duplicate object keys and NaN/Infinity constants."""
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BuildError(f"failed to read manifest {path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise BuildError(f"manifest {path} is not valid UTF-8: {exc}") from exc

    try:
        return json.loads(
            raw_text,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_json_constant,
        )
    except BuildError:
        raise
    except json.JSONDecodeError as exc:
        raise BuildError(f"invalid JSON in manifest: {exc}") from exc


def resolve_safe_wav_path(manifest_dir: Path, wav_rel: Any, slot_id: int) -> Path:
    """Resolve a manifest-relative WAV path, rejecting traversal, absolute paths, and symlinks."""
    if not isinstance(wav_rel, str) or not wav_rel:
        raise BuildError(f"slot {slot_id}: 'wav' must be a non-empty string")
    if "\x00" in wav_rel:
        raise BuildError(f"slot {slot_id}: 'wav' contains NUL byte")
    if "\\" in wav_rel:
        raise BuildError(f"slot {slot_id}: 'wav' must use '/' separators (got backslash)")
    if wav_rel.startswith("/") or PureWindowsPath(wav_rel).is_absolute() or PureWindowsPath(wav_rel).drive:
        raise BuildError(f"slot {slot_id}: 'wav' must be a relative path inside manifest dir: {wav_rel!r}")

    raw_segments = wav_rel.split("/")
    if any(seg in ("", ".", "..") for seg in raw_segments):
        raise BuildError(f"slot {slot_id}: 'wav' path must not contain empty, '.', or '..' segments: {wav_rel!r}")

    posix_parts = PurePosixPath(wav_rel).parts
    if any(part == ".." for part in posix_parts):
        raise BuildError(f"slot {slot_id}: 'wav' path traversal '..' is forbidden: {wav_rel!r}")

    base_resolved = manifest_dir.resolve(strict=True)
    cur = base_resolved
    for seg in raw_segments:
        cur = cur / seg
        try:
            st = os.lstat(cur)
        except OSError as exc:
            raise BuildError(f"slot {slot_id}: wav path does not exist: {wav_rel!r}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise BuildError(f"slot {slot_id}: symlink forbidden in wav path: {wav_rel!r}")

    if not stat.S_ISREG(st.st_mode):
        raise BuildError(f"slot {slot_id}: wav path is not a regular file: {wav_rel!r}")

    resolved = cur.resolve(strict=True)
    if not resolved.is_relative_to(base_resolved):
        raise BuildError(f"slot {slot_id}: wav path escapes manifest directory: {wav_rel!r}")
    return resolved


def _is_finite_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def parse_and_validate_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    """Parse and strictly validate manifest entries before audio decoding."""
    data = load_strict_json(manifest_path)
    if not isinstance(data, list):
        raise BuildError("manifest root must be a JSON array of slot objects")

    slot_count = len(data)
    if slot_count < MIN_SLOTS or slot_count > MAX_SLOTS:
        raise BuildError(f"slot count {slot_count} out of range ({MIN_SLOTS}..{MAX_SLOTS})")

    manifest_dir = manifest_path.parent
    tone_counts = {name: 0 for name in TONE_NAMES}
    tone_respond = {name: 0 for name in TONE_NAMES}
    tone_initiate = {name: 0 for name in TONE_NAMES}
    parsed_slots: list[dict[str, Any]] = []

    for slot_id, entry in enumerate(data):
        if not isinstance(entry, dict):
            raise BuildError(f"slot {slot_id}: entry must be a JSON object")

        keys = set(entry.keys())
        unknown = sorted(keys - REQUIRED_SLOT_KEYS)
        if unknown:
            forbidden_hit = sorted(keys & FORBIDDEN_TEXT_KEYS)
            if forbidden_hit:
                raise BuildError(
                    f"slot {slot_id}: forbidden text field(s) {forbidden_hit}; unknown field(s) {unknown}"
                )
            raise BuildError(f"slot {slot_id}: unknown field(s) {unknown}")

        missing = sorted(REQUIRED_SLOT_KEYS - keys)
        if missing:
            raise BuildError(f"slot {slot_id}: missing required field(s) {missing}")

        wav_path = resolve_safe_wav_path(manifest_dir, entry["wav"], slot_id)

        tone = entry["tone"]
        if not isinstance(tone, str) or tone not in TONE_TO_TAG:
            raise BuildError(f"slot {slot_id}: invalid tone {tone!r} (expected one of {TONE_NAMES})")
        tone_tag = TONE_TO_TAG[tone]

        scene_val = entry["scene"]
        if scene_val == "any":
            scene_tag = SCENE_ANY
            scene_label: str | int = "any"
        elif isinstance(scene_val, int) and not isinstance(scene_val, bool) and 0 <= scene_val <= 254:
            scene_tag = scene_val
            scene_label = scene_val
        else:
            raise BuildError(f"slot {slot_id}: invalid scene {scene_val!r} (expected 'any' or integer 0..254)")

        directives = entry["directives"]
        if not isinstance(directives, list) or len(directives) == 0:
            raise BuildError(f"slot {slot_id}: 'directives' must be a non-empty list")
        directive_mask = 0
        seen_dirs: set[str] = set()
        for item in directives:
            if not isinstance(item, str) or item not in DIRECTIVE_TO_BIT:
                raise BuildError(
                    f"slot {slot_id}: invalid directive {item!r} (expected 'respond' or 'initiate')"
                )
            if item in seen_dirs:
                raise BuildError(f"slot {slot_id}: duplicate directive {item!r}")
            seen_dirs.add(item)
            directive_mask |= DIRECTIVE_TO_BIT[item]

        gain = entry["gain"]
        if not _is_finite_real_number(gain):
            raise BuildError(f"slot {slot_id}: 'gain' must be a finite number")
        gain_f = float(gain)
        if gain_f < 0.0 or gain_f > 1.0:
            raise BuildError(f"slot {slot_id}: 'gain' {gain_f} out of range [0.0, 1.0]")
        base_gain_q15 = int(round(gain_f * 32767.0))
        if base_gain_q15 < 0 or base_gain_q15 > 32767:
            raise BuildError(f"slot {slot_id}: base_gain_q15 {base_gain_q15} out of range 0..32767")

        base_score = entry["base_score"]
        if not _is_finite_real_number(base_score):
            raise BuildError(f"slot {slot_id}: 'base_score' must be a finite number")
        base_score_f = float(base_score)
        if base_score_f < -1.0 or base_score_f > 1.0:
            raise BuildError(f"slot {slot_id}: 'base_score' {base_score_f} out of range [-1.0, 1.0]")
        base_score_f32 = struct.unpack("<f", struct.pack("<f", base_score_f))[0]
        if not math.isfinite(base_score_f32) or base_score_f32 < -1.0 or base_score_f32 > 1.0:
            raise BuildError(f"slot {slot_id}: 'base_score' out of float32 range [-1.0, 1.0]")

        tone_counts[tone] += 1
        if directive_mask & DIRECTIVE_SPEAK_RESPOND:
            tone_respond[tone] += 1
        if directive_mask & DIRECTIVE_SPEAK_INITIATE:
            tone_initiate[tone] += 1

        parsed_slots.append(
            {
                "slot_id": slot_id,
                "wav_path": wav_path,
                "tone": tone,
                "tone_tag": tone_tag,
                "scene_tag": scene_tag,
                "scene_label": scene_label,
                "directives": [d for d in ("respond", "initiate") if d in seen_dirs],
                "directive_mask": directive_mask,
                "base_gain_q15": base_gain_q15,
                "base_score": base_score_f32,
            }
        )

    for tone in TONE_NAMES:
        if tone_counts[tone] < MIN_SLOTS_PER_TONE:
            raise BuildError(
                f"tone {tone!r} has {tone_counts[tone]} slot(s), minimum is {MIN_SLOTS_PER_TONE}"
            )
        if tone_initiate[tone] < 1:
            raise BuildError(f"tone {tone!r} requires at least 1 'initiate' slot")
        if tone_respond[tone] < 1:
            raise BuildError(f"tone {tone!r} requires at least 1 'respond' slot")

    return parsed_slots


def has_consecutive_clipping(pcm_i16: np.ndarray, min_run: int = MAX_CONSECUTIVE_CLIP) -> bool:
    """Return True if pcm_i16 has at least min_run consecutive samples at int16 limits."""
    at_limit = (pcm_i16 <= -32768) | (pcm_i16 >= 32767)
    if not np.any(at_limit):
        return False
    padded = np.concatenate(([False], at_limit, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return bool(np.any((ends - starts) >= min_run))


def load_and_validate_wav(wav_path: Path, slot_id: int) -> tuple[np.ndarray, float, str]:
    """Read and validate a 24 kHz mono 16-bit PCM WAV file; return (samples_f64, rms, sha256_hex)."""
    try:
        raw_file = wav_path.read_bytes()
    except OSError as exc:
        raise BuildError(f"slot {slot_id}: failed to read wav file: {exc}") from exc
    wav_sha256 = hashlib.sha256(raw_file).hexdigest()

    try:
        with wave.open(str(wav_path), "rb") as wf:
            comp_type = wf.getcomptype()
            n_channels = wf.getnchannels()
            samp_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw_pcm = wf.readframes(n_frames)
    except (wave.Error, EOFError, OSError) as exc:
        raise BuildError(f"slot {slot_id}: invalid or unsupported WAV format: {exc}") from exc

    if comp_type != "NONE":
        raise BuildError(f"slot {slot_id}: WAV compression {comp_type!r} unsupported (PCM only)")
    if sample_rate != SAMPLE_RATE_HZ:
        raise BuildError(
            f"slot {slot_id}: WAV sample rate {sample_rate} Hz != {SAMPLE_RATE_HZ} Hz (resampling forbidden)"
        )
    if n_channels != 1:
        raise BuildError(f"slot {slot_id}: WAV channels {n_channels} != 1 (mono required)")
    if samp_width != 2:
        raise BuildError(f"slot {slot_id}: WAV sample width {samp_width * 8}-bit != 16-bit PCM")
    if len(raw_pcm) != n_frames * 2:
        raise BuildError(
            f"slot {slot_id}: WAV data truncated (expected {n_frames * 2} PCM bytes, got {len(raw_pcm)})"
        )
    if n_frames < MIN_SAMPLES or n_frames > MAX_SAMPLES:
        dur_s = n_frames / float(SAMPLE_RATE_HZ)
        raise BuildError(
            f"slot {slot_id}: WAV duration {dur_s:.4f}s ({n_frames} samples) out of range "
            f"[{MIN_DURATION_S:.1f}s, {MAX_DURATION_S:.1f}s]"
        )

    pcm_i16 = np.frombuffer(raw_pcm, dtype="<i2")
    if has_consecutive_clipping(pcm_i16, MAX_CONSECUTIVE_CLIP):
        raise BuildError(
            f"slot {slot_id}: signal clipping detected (>={MAX_CONSECUTIVE_CLIP} consecutive samples at limit)"
        )

    samples_f64 = pcm_i16.astype(np.float64) / 32768.0
    dc_offset = float(abs(np.mean(samples_f64)))
    if not math.isfinite(dc_offset) or dc_offset > MAX_DC_OFFSET:
        raise BuildError(f"slot {slot_id}: DC offset {dc_offset:.6f} exceeds limit {MAX_DC_OFFSET}")

    rms = float(np.sqrt(np.mean(samples_f64 * samples_f64)))
    if not math.isfinite(rms) or rms < MIN_RMS:
        raise BuildError(f"slot {slot_id}: RMS {rms:.6f} is below minimum {MIN_RMS}")
    if rms > 1.0:
        raise BuildError(f"slot {slot_id}: RMS {rms:.6f} exceeds 1.0")

    return samples_f64, rms, wav_sha256


def build_bank_bytes(manifest_path: Path, created_epoch_s: int = 0) -> tuple[bytes, dict[str, Any]]:
    """Build deterministic VLB1 bank bytes and companion metadata card dictionary."""
    if not isinstance(created_epoch_s, int) or isinstance(created_epoch_s, bool):
        raise BuildError("created_epoch_s must be an integer")
    if created_epoch_s < 0 or created_epoch_s > 0xFFFFFFFFFFFFFFFF:
        raise BuildError("created_epoch_s out of uint64 range")

    slots = parse_and_validate_manifest(manifest_path)

    meta_chunks: list[bytes] = []
    mel_chunks: list[bytes] = []
    card_slots: list[dict[str, Any]] = []
    slots_by_tone = {name: 0 for name in TONE_NAMES}
    directives_by_tone = {name: {"respond": 0, "initiate": 0} for name in TONE_NAMES}

    frame_offset = 0
    for slot in slots:
        slot_id = slot["slot_id"]
        samples_f64, rms, wav_sha256 = load_and_validate_wav(slot["wav_path"], slot_id)
        energy_norm_f32 = struct.unpack("<f", struct.pack("<f", rms))[0]
        if not math.isfinite(energy_norm_f32) or energy_norm_f32 < 0.0 or energy_norm_f32 > 1.0:
            raise BuildError(f"slot {slot_id}: energy_norm out of float32 [0.0, 1.0]")

        log_mel = compute_vocos_log_mel(samples_f64)
        mel_fp16 = log_mel_to_fp16_le(log_mel)
        frame_count = int(mel_fp16.shape[0])
        if frame_count < 1 or frame_count > MAX_FRAMES_PER_SLOT:
            raise BuildError(f"slot {slot_id}: frame_count {frame_count} out of range 1..{MAX_FRAMES_PER_SLOT}")

        meta_bytes = SLOT_META_STRUCT.pack(
            0,  # topic_hash (always 0)
            slot_id,
            frame_offset,
            slot["base_score"],
            energy_norm_f32,
            frame_count,
            slot["base_gain_q15"],
            slot["tone_tag"],
            slot["scene_tag"],
            slot["directive_mask"],
            SLOT_FLAG_ACTIVE,
            b"\x00" * 32,
        )
        meta_chunks.append(meta_bytes)
        mel_chunks.append(mel_fp16.tobytes())
        frame_offset += frame_count

        tone = slot["tone"]
        slots_by_tone[tone] += 1
        if slot["directive_mask"] & DIRECTIVE_SPEAK_RESPOND:
            directives_by_tone[tone]["respond"] += 1
        if slot["directive_mask"] & DIRECTIVE_SPEAK_INITIATE:
            directives_by_tone[tone]["initiate"] += 1

        card_slots.append(
            {
                "slot_id": slot_id,
                "wav_sha256": wav_sha256,
                "tone": tone,
                "scene": slot["scene_label"],
                "directives": slot["directives"],
                "frame_count": frame_count,
                "duration_s": round(float(samples_f64.shape[0]) / float(SAMPLE_RATE_HZ), 6),
                "energy_norm": round(float(energy_norm_f32), 6),
                "base_gain_q15": slot["base_gain_q15"],
                "base_score": round(float(slot["base_score"]), 6),
            }
        )

    slot_count = len(slots)
    total_mel_frames = frame_offset
    if total_mel_frames < slot_count or total_mel_frames > (slot_count * MAX_FRAMES_PER_SLOT):
        raise BuildError(f"total_mel_frames {total_mel_frames} out of range")

    payload = b"".join(meta_chunks) + b"".join(mel_chunks)
    total_bytes = HEADER_SIZE + len(payload)
    if total_bytes > MAX_FILE_BYTES:
        raise BuildError(f"bank size {total_bytes} exceeds MAX_FILE_BYTES ({MAX_FILE_BYTES})")

    crc_payload = crc32c(payload)
    header_prefix = struct.pack(
        "<IIHHIIIIIQQI",
        VLB1_MAGIC,
        VLB1_VERSION,
        VLB1_ENDIAN_MARKER,
        0,  # reserved_hdr
        slot_count,
        MEL_BINS,
        MAX_FRAMES_PER_SLOT,
        0,  # flags (plasticity flag unset)
        0,  # reserved_pad
        total_mel_frames,
        created_epoch_s,
        crc_payload,
    )
    if len(header_prefix) != HEADER_CRC_OFFSET:
        raise AssertionError(f"header prefix length {len(header_prefix)} != {HEADER_CRC_OFFSET}")
    crc_header = crc32c(header_prefix)

    header = HEADER_STRUCT.pack(
        VLB1_MAGIC,
        VLB1_VERSION,
        VLB1_ENDIAN_MARKER,
        0,
        slot_count,
        MEL_BINS,
        MAX_FRAMES_PER_SLOT,
        0,
        0,
        total_mel_frames,
        created_epoch_s,
        crc_payload,
        crc_header,
        b"\x00" * 8,
    )
    bank_bytes = header + payload
    bank_sha256 = hashlib.sha256(bank_bytes).hexdigest()

    card = {
        "format": "VLB1",
        "version": VLB1_VERSION,
        "bank_sha256": bank_sha256,
        "bank_bytes": len(bank_bytes),
        "created_epoch_s": created_epoch_s,
        "slot_count": slot_count,
        "total_mel_frames": total_mel_frames,
        "crc32c_header": f"0x{crc_header:08x}",
        "crc32c_payload": f"0x{crc_payload:08x}",
        "parameters": {
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "n_fft": N_FFT,
            "hop_length": HOP_LENGTH,
            "pad_mode": "reflect",
            "pad_samples": PAD_SAMPLES,
            "window": "hann_periodic",
            "power": 1,
            "mel_bins": MEL_BINS,
            "mel_scale": "htk",
            "mel_norm": None,
            "f_min_hz": F_MIN_HZ,
            "f_max_hz": F_MAX_HZ,
            "log_floor": LOG_FLOOR,
            "mel_dtype": "float16_le",
            "plasticity_included": False,
        },
        "slots_by_tone": slots_by_tone,
        "directives_by_tone": directives_by_tone,
        "slots": card_slots,
    }
    return bank_bytes, card


def _fsync_parent_dir(parent_dir: Path) -> None:
    if not hasattr(os, "O_DIRECTORY"):
        return
    flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0)
    dir_fd = os.open(str(parent_dir), flags)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def atomic_write_file(dest: Path, data: bytes, force: bool) -> None:
    """Atomically write data to dest via temp file + fsync + rename; refuse overwrite without force."""
    if dest.exists() and not force:
        raise BuildError(f"destination already exists (use --force to overwrite): {dest}")
    parent = dest.parent
    if not parent.exists() or not parent.is_dir():
        raise BuildError(f"destination parent directory does not exist: {parent}")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(parent),
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(data)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        if not force:
            if dest.exists():
                raise BuildError(f"destination already exists (use --force to overwrite): {dest}")
            if hasattr(os, "link") and os.name == "posix":
                try:
                    os.link(str(tmp_path), str(dest))
                except FileExistsError as exc:
                    raise BuildError(f"destination already exists (use --force to overwrite): {dest}") from exc
                os.unlink(str(tmp_path))
                tmp_path = None
            else:
                os.replace(str(tmp_path), str(dest))
                tmp_path = None
        else:
            os.replace(str(tmp_path), str(dest))
            tmp_path = None

        _fsync_parent_dir(parent)
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def default_card_path(output_path: Path) -> Path:
    """Return default companion JSON card path next to output_path."""
    if output_path.suffix == ".vlb1":
        return output_path.with_suffix(".card.json")
    return output_path.with_name(output_path.name + ".card.json")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a VLB1 textless voice latent bank from a strict JSON manifest and WAV files."
    )
    parser.add_argument("manifest", type=Path, help="Path to JSON slot manifest")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output .vlb1 file path")
    parser.add_argument(
        "--card",
        type=Path,
        default=None,
        help="Optional companion JSON card path (default: <output>.card.json)",
    )
    parser.add_argument(
        "--created-epoch",
        type=int,
        default=0,
        help="Unix epoch seconds written to header.created_epoch_s (default: 0 for deterministic builds)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting existing output and card files",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_path: Path = args.output
    card_path: Path = args.card if args.card is not None else default_card_path(output_path)

    if output_path.resolve(strict=False) == card_path.resolve(strict=False):
        print(f"error: output path and card path must differ: {output_path}", file=sys.stderr)
        return 1

    for label, path in (("output", output_path), ("card", card_path)):
        if not path.parent.exists() or not path.parent.is_dir():
            print(f"error: {label} parent directory does not exist: {path.parent}", file=sys.stderr)
            return 1
        if not args.force and path.exists():
            print(f"error: {label} file already exists (pass --force to overwrite): {path}", file=sys.stderr)
            return 1

    try:
        bank_bytes, card = build_bank_bytes(args.manifest, created_epoch_s=args.created_epoch)
        card_bytes = (json.dumps(card, indent=2, ensure_ascii=True) + "\n").encode("ascii")
        atomic_write_file(output_path, bank_bytes, force=args.force)
        atomic_write_file(card_path, card_bytes, force=args.force)
    except BuildError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: I/O failure: {exc}", file=sys.stderr)
        return 1

    print(
        f"ok: wrote {len(bank_bytes)} bytes ({card['slot_count']} slots, "
        f"{card['total_mel_frames']} frames, sha256={card['bank_sha256']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
