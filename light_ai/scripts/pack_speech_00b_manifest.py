#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pack and strictly validate Experiment B (Vocos cross-file donor concat) manifests.

Implements K-11 / Entry 122 section 2.3 and Entry 123-5 B requirements:
  1. Deterministic edge silence trimming (--trim-silence) plus strict fail-closed
     check that median(inter-frame Mel-100 L2 jump) > 1e-12 for 100% of WAV files.
  2. Strict phoneme-aligned same-phoneme donor selection (--phonemes-csv / --phonemes-json):
     replaces a phoneme span in ref_wav with a donor span carrying the EXACT same
     phoneme_label from a different WAV file (zero cross-phoneme fallback), writes
     explicit phoneme_label in manifest JSON, and prefers voiced stationary seams
     with minimal Mel-100 + F0 distance and halo >= 1 (for xfade_2; xfade_4 banned).
  3. speaker_id metadata for all words (--speaker-id / --speakers-csv / inferred).
  4. --whole-ref-precheck mode verifying all candidate ref WAVs before packing.
  5. Mandatory --direct-splice-precheck mode (Entry 123-5 B): directly splices raw
     24 kHz PCM without Vocos and computes LSD (dB) and PESQ-WB before Experiment B.
     Fails closed if direct splice does not meet PASS thresholds (median LSD <= 2.50 dB,
     mean PESQ-WB >= 2.80).
  6. Atomic write (.tmp + verify-before-replace + .tmp cleanup on failure) and
     direct compatibility verification via speech_00b_vocos_concat_bench.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import wave

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import speech_00b_vocos_concat_bench as bench_00b  # noqa: E402

SAMPLE_RATE_HZ = 24000
CHANNELS = 1
SAMPWIDTH_BYTES = 2
PAD_SAMPLES = 512
HOP_LENGTH = 256
F0_WIN_LEN = 1024
MAX_FRAMES_PER_SLOT = 512
DEFAULT_MIN_WORDS = bench_00b.MIN_WORDS
DEFAULT_HALO_FRAMES = 2
MIN_MEDIAN_INTRA_MEL_JUMP = 1e-12
MIN_VOICED_WORD_FRACTION = bench_00b.MIN_VOICED_WORD_FRACTION
DEFAULT_TRIM_RMS_THRESH = 2.0e-3
DEFAULT_TRIM_GUARD_FRAMES = 2
F0_SEMITONE_WEIGHT = 1.5
DURATION_DIFF_WEIGHT = 0.05
WORD_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
SPEAKER_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
MAX_PHONEME_LABEL_LEN = 32


@dataclass(frozen=True)
class PhonemeInterval:
    """Validated phoneme boundary in Mel-100 frame coordinates [start_frame, end_frame)."""

    phoneme_label: str
    start_frame: int
    end_frame: int


@dataclass(frozen=True)
class WavInfo:
    """Validated 24 kHz mono 16-bit PCM WAV metadata + acoustic features."""

    rel_posix: str
    abs_path: Path
    n_samples: int
    mel_frames: int
    pcm_sha256: str
    speaker_id: str
    median_intra_mel_jump: float
    mel: np.ndarray
    f0_hz: Tuple[Optional[float], ...]
    frame_rms: Tuple[float, ...]
    frame_dmel: Tuple[float, ...]
    wav_rel_posix: str = ""


def _validate_phoneme_label(label: Any) -> str:
    """Validate non-empty phoneme label without whitespace or control characters."""
    if not isinstance(label, str):
        raise ValueError(f"phoneme_label must be a string (got {type(label).__name__})")
    cleaned = label.strip()
    if not cleaned or len(cleaned) > MAX_PHONEME_LABEL_LEN:
        raise ValueError(f"Invalid phoneme_label length: {label!r}")
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise ValueError(f"phoneme_label cannot contain whitespace or control chars: {label!r}")
    return cleaned


def _ensure_no_symlink_inside(root_dir: Path, target_path: Path) -> Path:
    """Ensure target_path stays inside root_dir and traverses zero symlinks."""
    root_resolved = root_dir.resolve(strict=True)
    try:
        rel, base = target_path.relative_to(root_dir), root_dir
    except ValueError:
        abs_root = Path(os.path.abspath(str(root_dir)))
        abs_target = Path(os.path.abspath(str(target_path)))
        try:
            rel, base = abs_target.relative_to(abs_root), abs_root
        except ValueError:
            rel, base = abs_target.relative_to(root_resolved), root_resolved
    cur = base
    for part in rel.parts:
        if part in ("", ".."):
            raise ValueError(f"Unsafe path segment in dataset path: {target_path}")
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Symlink not allowed in dataset path: {cur}")
    resolved = target_path.resolve(strict=True)
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"Path escapes manifest root: {target_path}")
    if not resolved.is_file():
        raise ValueError(f"Path is not a regular file: {target_path}")
    return resolved


def _read_pcm16_24k_mono(resolved: Path, wav_path: Path) -> Tuple[bytes, np.ndarray]:
    """Read and strictly validate 24 kHz mono 16-bit PCM WAV, returning (raw_pcm, float64_samples)."""
    try:
        with wave.open(str(resolved), "rb") as wf:
            comptype = wf.getcomptype()
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            raw_pcm = wf.readframes(nframes)
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError(f"Invalid WAV file {wav_path}: {exc}") from exc

    if comptype != "NONE":
        raise ValueError(f"WAV must be uncompressed PCM (got {comptype}): {wav_path}")
    if framerate != SAMPLE_RATE_HZ:
        raise ValueError(f"WAV sample rate must be {SAMPLE_RATE_HZ} Hz (got {framerate}): {wav_path}")
    if nchannels != CHANNELS:
        raise ValueError(f"WAV must be mono (got {nchannels} ch): {wav_path}")
    if sampwidth != SAMPWIDTH_BYTES:
        raise ValueError(f"WAV must be 16-bit PCM (got {sampwidth * 8}-bit): {wav_path}")
    if nframes <= 0:
        raise ValueError(f"WAV has zero frames: {wav_path}")
    expected_bytes = nframes * SAMPWIDTH_BYTES * CHANNELS
    if len(raw_pcm) != expected_bytes:
        raise ValueError(f"WAV PCM byte length mismatch ({len(raw_pcm)} != {expected_bytes}): {wav_path}")

    samples_i16 = np.frombuffer(raw_pcm, dtype="<i2")
    if samples_i16.size != nframes:
        raise ValueError(f"WAV int16 unpack mismatch: {wav_path}")
    samples_f64 = samples_i16.astype(np.float64) / 32768.0
    return raw_pcm, samples_f64


def trim_edge_silence_pcm16_with_offset(
    samples_i16: np.ndarray,
    rms_threshold: float = DEFAULT_TRIM_RMS_THRESH,
    guard_frames: int = DEFAULT_TRIM_GUARD_FRAMES,
) -> Tuple[np.ndarray, int]:
    """Trim edge silence and return (trimmed_pcm16, leading_hops_trimmed)."""
    n = int(samples_i16.size)
    if n <= (PAD_SAMPLES + HOP_LENGTH):
        return samples_i16.copy(), 0
    samples_f64 = samples_i16.astype(np.float64) / 32768.0
    n_hops = max(1, n // HOP_LENGTH)
    active: List[int] = []
    for h in range(n_hops):
        s0 = h * HOP_LENGTH
        s1 = min(n, s0 + HOP_LENGTH)
        seg = samples_f64[s0:s1]
        rms = float(np.sqrt(np.mean(seg * seg))) if seg.size > 0 else 0.0
        if rms >= rms_threshold:
            active.append(h)
    if not active:
        raise ValueError("WAV contains only silence below trim threshold")
    first_h = max(0, active[0] - guard_frames)
    last_h = min(n_hops - 1, active[-1] + guard_frames)
    start_samp = first_h * HOP_LENGTH
    end_samp = min(n, (last_h + 1) * HOP_LENGTH)
    if (end_samp - start_samp) <= PAD_SAMPLES:
        raise ValueError(
            f"Trimmed WAV too short for Vocos mel ({end_samp - start_samp} <= {PAD_SAMPLES} samples)"
        )
    return samples_i16[start_samp:end_samp].copy(), first_h


def trim_edge_silence_pcm16(
    samples_i16: np.ndarray,
    rms_threshold: float = DEFAULT_TRIM_RMS_THRESH,
    guard_frames: int = DEFAULT_TRIM_GUARD_FRAMES,
) -> np.ndarray:
    """Deterministically trim leading and trailing silent frames from 24 kHz PCM16 audio."""
    trimmed, _ = trim_edge_silence_pcm16_with_offset(samples_i16, rms_threshold, guard_frames)
    return trimmed


def _write_pcm16_wav_atomic(out_path: Path, samples_i16: np.ndarray) -> None:
    """Write 24 kHz mono PCM16 WAV atomically."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(out_path.parent),
            prefix=f".{out_path.name}.tmp.",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            with wave.open(fh, "wb") as wf:
                wf.setnchannels(CHANNELS)
                wf.setsampwidth(SAMPWIDTH_BYTES)
                wf.setframerate(SAMPLE_RATE_HZ)
                wf.writeframes(samples_i16.astype("<i2").tobytes())
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(str(tmp_path), 0o644)
        os.replace(str(tmp_path), str(out_path))
        _fsync_parent_dir(out_path)
    except Exception:
        if tmp_path is not None and (tmp_path.exists() or tmp_path.is_symlink()):
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _compute_acoustic_features(
    samples_f64: np.ndarray,
) -> Tuple[np.ndarray, float, Tuple[Optional[float], ...], Tuple[float, ...], Tuple[float, ...]]:
    """Compute Vocos Mel-100, median intra-frame Mel jump, per-frame F0, RMS, and spectral derivative."""
    mel = bench_00b._VLB1.compute_vocos_log_mel(samples_f64)
    n_frames = int(mel.shape[0])
    if n_frames < 2:
        return mel, 0.0, (None,) * n_frames, (0.0,) * n_frames, (0.0,) * n_frames
    diffs = np.linalg.norm(mel[1:] - mel[:-1], axis=1)
    median_jump = float(np.median(diffs))

    f0_list: List[Optional[float]] = []
    rms_list: List[float] = []
    dmel_list: List[float] = []
    half_win = F0_WIN_LEN // 2
    n_samp = int(samples_f64.size)
    for t in range(n_frames):
        center = t * HOP_LENGTH
        s0 = max(0, center - half_win)
        s1 = min(n_samp, s0 + F0_WIN_LEN)
        s0 = max(0, s1 - F0_WIN_LEN)
        win = samples_f64[s0:s1]
        rms = float(np.sqrt(np.mean(win * win))) if win.size > 0 else 0.0
        rms_list.append(rms)
        f0 = bench_00b.estimate_f0_hz(win, sr=SAMPLE_RATE_HZ) if win.size >= 512 else None
        f0_list.append(f0)
        left_d = float(diffs[t - 1]) if t > 0 else float(diffs[0])
        right_d = float(diffs[t]) if t < (n_frames - 1) else float(diffs[-1])
        dmel_list.append(0.5 * (left_d + right_d))

    return mel, median_jump, tuple(f0_list), tuple(rms_list), tuple(dmel_list)


def _infer_speaker_id(
    rel_posix: str,
    explicit_speaker: Optional[str],
    speaker_map: Optional[Dict[str, str]],
    wav_rel_posix: str = "",
    allow_basename_fallback: bool = True,
) -> str:
    """Resolve a deterministic, valid speaker_id for a WAV file."""
    if speaker_map is not None:
        if rel_posix in speaker_map:
            cand = speaker_map[rel_posix]
        elif wav_rel_posix and wav_rel_posix in speaker_map:
            cand = speaker_map[wav_rel_posix]
        elif allow_basename_fallback and Path(rel_posix).name in speaker_map:
            cand = speaker_map[Path(rel_posix).name]
        else:
            cand = explicit_speaker or ""
    elif explicit_speaker:
        cand = explicit_speaker
    else:
        parts = Path(rel_posix).parts
        if len(parts) >= 2 and parts[-2] not in ("wavs", "trimmed_wavs", "audio"):
            cand = parts[-2]
        else:
            stem = Path(rel_posix).stem
            m = re.match(r"^([A-Za-z0-9]+)[_-]", stem)
            cand = m.group(1) if m else "spk_00"
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", cand).strip("._-")
    if not cleaned or not SPEAKER_ID_RE.match(cleaned):
        cleaned = "spk_00"
    return cleaned


def load_words_csv(csv_path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        r = csv.DictReader(fh)
        if not r.fieldnames or "wav_path" not in r.fieldnames or "word_ru" not in r.fieldnames:
            raise ValueError("words CSV must contain 'wav_path' and 'word_ru' columns")
        for row in r:
            wp, wru = (row.get("wav_path") or "").strip(), (row.get("word_ru") or "").strip()
            if not wp or not wru:
                raise ValueError(f"Empty wav_path or word_ru in words CSV: {row}")
            out[wp] = wru
    return out


def load_speakers_csv(csv_path: Path) -> Dict[str, str]:
    """Load optional wav_path,speaker_id CSV mapping."""
    mapping: Dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or "wav_path" not in reader.fieldnames or "speaker_id" not in reader.fieldnames:
            raise ValueError("speakers CSV must contain 'wav_path' and 'speaker_id' columns")
        for row in reader:
            wp = (row.get("wav_path") or "").strip()
            spk = (row.get("speaker_id") or "").strip()
            if not wp or not spk:
                raise ValueError(f"Empty wav_path or speaker_id in speakers CSV: {row}")
            mapping[wp] = spk
    return mapping


def _sec_to_frame(sec_val: float) -> int:
    """Convert non-negative timestamp in seconds to nearest 24 kHz / hop-256 frame index."""
    if not math.isfinite(sec_val) or sec_val < 0.0:
        raise ValueError(f"Invalid phoneme timestamp in seconds: {sec_val}")
    return int(round(sec_val * float(SAMPLE_RATE_HZ) / float(HOP_LENGTH)))


def load_phonemes_csv(csv_path: Path) -> Dict[str, List[PhonemeInterval]]:
    """Load phoneme boundary CSV (wav_path, phoneme_label, start_frame/end_frame or start_sec/end_sec)."""
    mapping: Dict[str, List[PhonemeInterval]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = set(reader.fieldnames or ())
        if "wav_path" not in cols or "phoneme_label" not in cols:
            raise ValueError("phonemes CSV must contain 'wav_path' and 'phoneme_label' columns")
        has_frames = ("start_frame" in cols) and ("end_frame" in cols)
        has_secs = ("start_sec" in cols) and ("end_sec" in cols)
        if not (has_frames or has_secs):
            raise ValueError("phonemes CSV must contain ('start_frame','end_frame') or ('start_sec','end_sec')")
        for row in reader:
            wp = (row.get("wav_path") or "").strip()
            if not wp:
                raise ValueError(f"Empty wav_path in phonemes CSV: {row}")
            lbl = _validate_phoneme_label(row.get("phoneme_label"))
            if has_frames:
                sf = int((row.get("start_frame") or "").strip())
                ef = int((row.get("end_frame") or "").strip())
            else:
                sf = _sec_to_frame(float((row.get("start_sec") or "").strip()))
                ef = _sec_to_frame(float((row.get("end_sec") or "").strip()))
            if sf < 0 or ef <= sf:
                raise ValueError(f"Invalid phoneme bounds [{sf}, {ef}) for {wp} ({lbl})")
            mapping.setdefault(wp, []).append(PhonemeInterval(phoneme_label=lbl, start_frame=sf, end_frame=ef))
    for wp, ivs in mapping.items():
        ivs.sort(key=lambda iv: (iv.start_frame, iv.end_frame))
    return mapping


def load_phonemes_json(json_path: Path) -> Dict[str, List[PhonemeInterval]]:
    """Load phoneme boundary JSON mapping wav_path -> list of {phoneme_label, start_frame/end_frame or sec}."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("phonemes JSON root must be an object mapping wav_path -> list of intervals")
    mapping: Dict[str, List[PhonemeInterval]] = {}
    for wp, items in raw.items():
        if not isinstance(wp, str) or not wp.strip() or not isinstance(items, list):
            raise ValueError(f"Invalid phoneme entry in JSON for key {wp!r}")
        ivs: List[PhonemeInterval] = []
        for it in items:
            if not isinstance(it, dict):
                raise ValueError(f"Phoneme interval must be an object for {wp}")
            lbl = _validate_phoneme_label(it.get("phoneme_label", it.get("phoneme")))
            if "start_frame" in it and "end_frame" in it:
                sf = it["start_frame"]
                ef = it["end_frame"]
                if isinstance(sf, bool) or isinstance(ef, bool) or not isinstance(sf, int) or not isinstance(ef, int):
                    raise ValueError(f"Frame bounds must be int for {wp} ({lbl})")
            elif "start_sec" in it and "end_sec" in it:
                ss, es = it["start_sec"], it["end_sec"]
                if isinstance(ss, bool) or isinstance(es, bool) or not isinstance(ss, (int, float)) or not isinstance(es, (int, float)):
                    raise ValueError(f"Second bounds must be numeric (non-bool) for {wp} ({lbl})")
                sf = _sec_to_frame(float(ss))
                ef = _sec_to_frame(float(es))
            else:
                raise ValueError(f"Phoneme interval missing start/end bounds for {wp} ({lbl})")
            if sf < 0 or ef <= sf:
                raise ValueError(f"Invalid phoneme bounds [{sf}, {ef}) for {wp} ({lbl})")
            ivs.append(PhonemeInterval(phoneme_label=lbl, start_frame=sf, end_frame=ef))
        ivs.sort(key=lambda iv: (iv.start_frame, iv.end_frame))
        mapping[wp.strip()] = ivs
    return mapping


def _resolve_wav_phonemes(
    info: WavInfo,
    phoneme_map: Dict[str, List[PhonemeInterval]],
    allow_basename_fallback: bool = True,
) -> List[PhonemeInterval]:
    """Resolve and bounds-check phoneme intervals for a validated WavInfo."""
    if info.rel_posix in phoneme_map:
        ivs = phoneme_map[info.rel_posix]
    elif info.wav_rel_posix and info.wav_rel_posix in phoneme_map:
        ivs = phoneme_map[info.wav_rel_posix]
    elif allow_basename_fallback and Path(info.rel_posix).name in phoneme_map:
        ivs = phoneme_map[Path(info.rel_posix).name]
    else:
        raise ValueError(f"Missing phoneme boundaries for WAV: {info.rel_posix}")
    if not ivs:
        raise ValueError(f"Empty phoneme boundaries for WAV: {info.rel_posix}")
    for iv in ivs:
        if iv.end_frame > info.mel_frames:
            raise ValueError(
                f"Phoneme interval {iv.phoneme_label} [{iv.start_frame}, {iv.end_frame}) "
                f"exceeds WAV frames ({info.mel_frames}) for {info.rel_posix}"
            )
    return ivs


def validate_wav_24k_mono_pcm16(
    wav_path: Path,
    root_dir: Path,
    explicit_speaker: Optional[str] = None,
    speaker_map: Optional[Dict[str, str]] = None,
    require_nonzero_intra_mel: bool = True,
    wav_rel_posix: str = "",
    allow_basename_fallback: bool = True,
) -> WavInfo:
    """Strictly validate a 24 kHz mono 16-bit PCM WAV, compute Mel-100 & F0, and check silence."""
    resolved = _ensure_no_symlink_inside(root_dir, wav_path)
    raw_pcm, samples_f64 = _read_pcm16_24k_mono(resolved, wav_path)
    nframes = int(samples_f64.size)
    if nframes <= PAD_SAMPLES:
        raise ValueError(f"WAV too short for Vocos mel ({nframes} <= {PAD_SAMPLES} samples): {wav_path}")

    mel_frames = (nframes // HOP_LENGTH) + 1
    if mel_frames > MAX_FRAMES_PER_SLOT:
        raise ValueError(f"WAV exceeds Vocos frame limit ({mel_frames} > {MAX_FRAMES_PER_SLOT}): {wav_path}")

    mel, median_jump, f0_hz, frame_rms, frame_dmel = _compute_acoustic_features(samples_f64)
    if int(mel.shape[0]) != mel_frames:
        mel_frames = int(mel.shape[0])
    if mel_frames > MAX_FRAMES_PER_SLOT:
        raise ValueError(f"WAV exceeds Vocos frame limit ({mel_frames} > {MAX_FRAMES_PER_SLOT}): {wav_path}")
    if require_nonzero_intra_mel and not (median_jump > MIN_MEDIAN_INTRA_MEL_JUMP):
        raise ValueError(
            f"WAV has zero/flat median inter-frame Mel-100 jump ({median_jump:.3e} <= {MIN_MEDIAN_INTRA_MEL_JUMP:.1e}); "
            f"trim leading/trailing silence first (--trim-silence): {wav_path}"
        )

    pcm_sha256 = hashlib.sha256(raw_pcm).hexdigest()
    root_resolved = root_dir.resolve(strict=True)
    rel_posix = resolved.relative_to(root_resolved).as_posix()
    speaker_id = _infer_speaker_id(
        rel_posix,
        explicit_speaker,
        speaker_map,
        wav_rel_posix=wav_rel_posix,
        allow_basename_fallback=allow_basename_fallback,
    )
    return WavInfo(
        rel_posix=rel_posix,
        abs_path=resolved,
        n_samples=nframes,
        mel_frames=mel_frames,
        pcm_sha256=pcm_sha256,
        speaker_id=speaker_id,
        median_intra_mel_jump=median_jump,
        mel=mel,
        f0_hz=f0_hz,
        frame_rms=frame_rms,
        frame_dmel=frame_dmel,
        wav_rel_posix=wav_rel_posix,
    )


def prepare_trimmed_wav_directory(
    raw_wav_dir: Path,
    trimmed_dir: Path,
    rms_threshold: float = DEFAULT_TRIM_RMS_THRESH,
    guard_frames: int = DEFAULT_TRIM_GUARD_FRAMES,
) -> Dict[str, int]:
    """Trim edge silence from raw_wav_dir into trimmed_dir and return rel_posix -> leading_hops_trimmed."""
    if not raw_wav_dir.is_dir():
        raise ValueError(f"WAV directory does not exist: {raw_wav_dir}")
    raw_resolved = raw_wav_dir.resolve(strict=True)
    trim_abs = Path(os.path.abspath(str(trimmed_dir)))
    if trim_abs == raw_resolved or trim_abs == Path(os.path.abspath(str(raw_wav_dir))):
        raise ValueError("trimmed_dir must differ from raw_wav_dir to avoid mutating originals")
    trim_resolved = trimmed_dir.resolve() if trimmed_dir.exists() else trim_abs

    wav_paths: List[Path] = []
    for cand in sorted(raw_wav_dir.rglob("*.wav")):
        if not (cand.is_file() or cand.is_symlink()):
            continue
        cand_abs = Path(os.path.abspath(str(cand)))
        if cand_abs.is_relative_to(trim_abs) or cand_abs.is_relative_to(trim_resolved):
            continue
        wav_paths.append(cand)
    if not wav_paths:
        raise ValueError(f"No .wav files found in {raw_wav_dir}")

    trim_offsets: Dict[str, int] = {}
    for wp in wav_paths:
        resolved = _ensure_no_symlink_inside(raw_wav_dir, wp)
        raw_pcm, _ = _read_pcm16_24k_mono(resolved, wp)
        samples_i16 = np.frombuffer(raw_pcm, dtype="<i2")
        trimmed, first_h = trim_edge_silence_pcm16_with_offset(
            samples_i16, rms_threshold=rms_threshold, guard_frames=guard_frames
        )
        rel = wp.relative_to(raw_wav_dir)
        _write_pcm16_wav_atomic(trimmed_dir / rel, trimmed)
        trim_offsets[rel.as_posix()] = first_h
    return trim_offsets


def _shift_phoneme_map_for_trim(
    phoneme_map: Dict[str, List[PhonemeInterval]],
    trim_offsets: Dict[str, int],
    raw_wav_dir: Path,
    root_dir: Path,
    trimmed_dir: Path,
) -> Dict[str, List[PhonemeInterval]]:
    """Shift pre-trim phoneme boundaries by each WAV's trimmed leading hop offset."""
    raw_root_resolved = root_dir.resolve(strict=True)
    raw_dir_resolved = raw_wav_dir.resolve(strict=True)
    trim_dir_resolved = trimmed_dir.resolve(strict=True)
    bn_counts: Dict[str, int] = {}
    for rel_str in trim_offsets:
        bn = Path(rel_str).name
        bn_counts[bn] = bn_counts.get(bn, 0) + 1

    shifted: Dict[str, List[PhonemeInterval]] = {}
    for rel_str, first_h in trim_offsets.items():
        orig_resolved = raw_dir_resolved / rel_str
        orig_mrel = (
            orig_resolved.relative_to(raw_root_resolved).as_posix()
            if orig_resolved.is_relative_to(raw_root_resolved)
            else ""
        )
        trim_mrel = (trim_dir_resolved / rel_str).relative_to(raw_root_resolved).as_posix()
        bn = Path(rel_str).name
        if orig_mrel and orig_mrel in phoneme_map:
            ivs = phoneme_map[orig_mrel]
        elif rel_str in phoneme_map:
            ivs = phoneme_map[rel_str]
        elif bn_counts.get(bn, 0) == 1 and bn in phoneme_map:
            ivs = phoneme_map[bn]
        else:
            raise ValueError(f"Missing phoneme boundaries for trimmed WAV: {rel_str}")

        adj: List[PhonemeInterval] = []
        for iv in ivs:
            sf, ef = iv.start_frame - first_h, iv.end_frame - first_h
            if sf < 0 or ef <= sf:
                raise ValueError(
                    f"Pre-trim phoneme {iv.phoneme_label} [{iv.start_frame}, {iv.end_frame}) falls "
                    f"before trimmed start (first_h={first_h}) for {rel_str}"
                )
            adj.append(PhonemeInterval(phoneme_label=iv.phoneme_label, start_frame=sf, end_frame=ef))
        shifted[trim_mrel] = adj
        shifted[rel_str] = adj
    return shifted


def scan_wav_directory(
    wav_dir: Path,
    root_dir: Path,
    explicit_speaker: Optional[str] = None,
    speaker_map: Optional[Dict[str, str]] = None,
    allowed_rel_paths: Optional[Sequence[str]] = None,
) -> List[WavInfo]:
    """Scan wav_dir for .wav files, validate each strictly, and reject duplicate PCM SHA-256."""
    if not wav_dir.is_dir():
        raise ValueError(f"WAV directory does not exist: {wav_dir}")
    if allowed_rel_paths is not None:
        wav_paths = [wav_dir / rel for rel in sorted(allowed_rel_paths)]
    else:
        wav_paths = sorted(p for p in wav_dir.rglob("*.wav") if p.is_file() or p.is_symlink())
    if not wav_paths:
        raise ValueError(f"No .wav files found in {wav_dir}")

    bn_counts: Dict[str, int] = {}
    for wp in wav_paths:
        bn_counts[wp.name] = bn_counts.get(wp.name, 0) + 1

    infos: List[WavInfo] = []
    seen_sha: Dict[str, str] = {}
    for wp in wav_paths:
        wav_rel = wp.relative_to(wav_dir).as_posix()
        info = validate_wav_24k_mono_pcm16(
            wp,
            root_dir,
            explicit_speaker=explicit_speaker,
            speaker_map=speaker_map,
            wav_rel_posix=wav_rel,
            allow_basename_fallback=(bn_counts[wp.name] == 1),
        )
        if info.pcm_sha256 in seen_sha:
            raise ValueError(
                f"Duplicate PCM SHA-256 detected: {info.rel_posix} matches {seen_sha[info.pcm_sha256]}"
            )
        seen_sha[info.pcm_sha256] = info.rel_posix
        infos.append(info)
    return infos


def _sanitize_word_id(stem: str, index: int) -> str:
    """Create a deterministic, spec-compliant word_id."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", stem).strip("._-")
    if not cleaned or cleaned in (".", ".."):
        cleaned = f"word_{index:03d}"
    candidate = f"{cleaned}_{index:03d}"
    if not WORD_ID_RE.match(candidate):
        raise ValueError(f"Cannot build valid word_id from stem: {stem!r}")
    return candidate


def _stationary_threshold(info: WavInfo) -> float:
    """Return 60th-percentile spectral derivative over voiced frames (or all frames if unvoiced)."""
    voiced_d = [
        info.frame_dmel[t]
        for t in range(info.mel_frames)
        if info.f0_hz[t] is not None and info.frame_rms[t] >= bench_00b.F0_MIN_RMS
    ]
    vals = voiced_d if voiced_d else list(info.frame_dmel)
    return float(np.percentile(vals, 60.0)) if vals else 0.0


def _seam_quality(
    left_info: WavInfo,
    left_frame: int,
    left_thresh: float,
    right_info: WavInfo,
    right_frame: int,
    right_thresh: float,
) -> Tuple[int, float, bool]:
    """Score one cross-file seam: returns (tier, mel_f0_score, voiced_both)."""
    f0_l = left_info.f0_hz[left_frame]
    rms_l = left_info.frame_rms[left_frame]
    voiced_l = (f0_l is not None) and (rms_l >= bench_00b.F0_MIN_RMS)
    stat_l = voiced_l and (left_info.frame_dmel[left_frame] <= left_thresh + 1e-12)

    f0_r = right_info.f0_hz[right_frame]
    rms_r = right_info.frame_rms[right_frame]
    voiced_r = (f0_r is not None) and (rms_r >= bench_00b.F0_MIN_RMS)
    stat_r = voiced_r and (right_info.frame_dmel[right_frame] <= right_thresh + 1e-12)

    voiced_both = voiced_l and voiced_r
    if voiced_both and stat_l and stat_r:
        tier = 0
    elif voiced_both:
        tier = 1
    else:
        tier = 2

    mel_dist = float(np.linalg.norm(left_info.mel[left_frame] - right_info.mel[right_frame]))
    f0_pen = 0.0
    if voiced_both and f0_l is not None and f0_r is not None:
        f0_pen = F0_SEMITONE_WEIGHT * abs(12.0 * math.log2(f0_r / f0_l))
    return tier, mel_dist + f0_pen, voiced_both


def _choose_same_phoneme_donor(
    ref_idx: int,
    wavs: Sequence[WavInfo],
    wav_phonemes: Sequence[List[PhonemeInterval]],
    halo_frames: int,
    used_seams: set[Tuple[str, int, str, int]],
) -> Tuple[str, List[Dict[str, Any]], bool, Tuple[Tuple[str, int, str, int], ...]]:
    """Select a strictly same-phoneme cross-file donor splice for wavs[ref_idx].

    Zero cross-phoneme fallback: only donor intervals with identical phoneme_label
    are eligible. Supports 3-unit interior phoneme replacement (preferred) as well
    as 2-unit prefix/suffix phoneme replacement while enforcing halo >= halo_frames
    and sum(end - start) == ref.mel_frames.
    """
    ref = wavs[ref_idx]
    ref_thresh = _stationary_threshold(ref)
    donor_thresh = [_stationary_threshold(w) for w in wavs]

    best_key: Optional[Tuple[int, int, int, int, float, int, int, int]] = None
    best_result: Optional[Tuple[str, List[Dict[str, Any]], bool, Tuple[Tuple[str, int, str, int], ...]]] = None

    for ref_iv in wav_phonemes[ref_idx]:
        p_label = ref_iv.phoneme_label
        p_start = ref_iv.start_frame
        p_end = ref_iv.end_frame
        need = p_end - p_start
        has_prefix = p_start > 0
        has_suffix = p_end < ref.mel_frames
        if not (has_prefix or has_suffix):
            continue
        if has_prefix and ((p_start < halo_frames) or ((p_start + halo_frames) > ref.mel_frames)):
            continue
        if has_suffix and ((p_end < halo_frames) or ((ref.mel_frames - p_end) < halo_frames)):
            continue
        min_donor_len = (2 * halo_frames) if (has_prefix and has_suffix) else halo_frames
        if need < min_donor_len:
            continue

        for donor_idx, donor in enumerate(wavs):
            if donor_idx == ref_idx:
                continue
            d_thresh = donor_thresh[donor_idx]
            for d_iv in wav_phonemes[donor_idx]:
                if d_iv.phoneme_label != p_label:
                    continue
                d_avail = d_iv.end_frame - d_iv.start_frame
                if d_avail < need:
                    continue
                # Valid donor sub-window [d_start, d_start + need) inside d_iv with halo checks.
                lo_d = d_iv.start_frame
                hi_d = d_iv.end_frame - need
                if has_prefix:
                    lo_d = max(lo_d, halo_frames)
                if has_suffix:
                    hi_d = min(hi_d, donor.mel_frames - need - halo_frames)
                if lo_d > hi_d:
                    continue

                dur_pen = DURATION_DIFF_WEIGHT * float(abs(d_avail - need))
                for d_start in range(lo_d, hi_d + 1):
                    d_end = d_start + need
                    seams_l: List[Tuple[str, int, str, int]] = []
                    if has_prefix:
                        seams_l.append((ref.pcm_sha256, p_start, donor.pcm_sha256, d_start))
                    if has_suffix:
                        seams_l.append((donor.pcm_sha256, d_end, ref.pcm_sha256, p_end))
                    cand_seams = tuple(seams_l)
                    if len(set(cand_seams)) != len(cand_seams) or any(sk in used_seams for sk in cand_seams):
                        continue

                    tiers: List[int] = []
                    scores: List[float] = []
                    voiced_any = False
                    if has_prefix:
                        t_l, s_l, v_l = _seam_quality(ref, p_start - 1, ref_thresh, donor, d_start, d_thresh)
                        tiers.append(t_l)
                        scores.append(s_l)
                        voiced_any = voiced_any or v_l
                    if has_suffix:
                        t_r, s_r, v_r = _seam_quality(donor, d_end - 1, d_thresh, ref, p_end, ref_thresh)
                        tiers.append(t_r)
                        scores.append(s_r)
                        voiced_any = voiced_any or v_r

                    score = (sum(scores) / float(len(scores))) + dur_pen
                    cand_key = (
                        0 if (has_prefix and has_suffix) else 1,
                        0 if voiced_any else 1,
                        max(tiers),
                        sum(tiers),
                        score,
                        donor_idx,
                        p_start,
                        d_start,
                    )
                    if best_key is None or cand_key < best_key:
                        units: List[Dict[str, Any]] = []
                        if has_prefix:
                            units.append(
                                {"source_wav": ref.rel_posix, "start_frame": 0, "end_frame": p_start}
                            )
                        units.append(
                            {
                                "source_wav": donor.rel_posix,
                                "start_frame": d_start,
                                "end_frame": d_end,
                                "phoneme_label": p_label,
                            }
                        )
                        if has_suffix:
                            units.append(
                                {"source_wav": ref.rel_posix, "start_frame": p_end, "end_frame": ref.mel_frames}
                            )
                        best_key = cand_key
                        best_result = (p_label, units, voiced_any, cand_seams)

    if best_result is None:
        raise ValueError(
            f"No same-phoneme cross-file donor seam with halo>={halo_frames} found for {ref.rel_posix}"
        )
    p_label, units, voiced_any, cand_seams = best_result
    used_seams.update(cand_seams)
    return p_label, units, voiced_any, cand_seams


def build_auto_manifest(
    wavs: Sequence[WavInfo],
    phoneme_map: Dict[str, List[PhonemeInterval]],
    min_words: int = DEFAULT_MIN_WORDS,
    halo_frames: int = DEFAULT_HALO_FRAMES,
    words_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Build a valid Experiment B manifest dict with strictly same-phoneme donors and phoneme_label."""
    if halo_frames < 2:
        raise ValueError(f"halo_frames must be >= 2 (got {halo_frames})")
    if len(wavs) < min_words:
        raise ValueError(f"Need at least {min_words} distinct WAV files (got {len(wavs)})")
    if len(wavs) < 2:
        raise ValueError("Need at least 2 distinct WAV files for cross-file donor seams")

    bn_counts: Dict[str, int] = {}
    for w in wavs:
        bn = Path(w.rel_posix).name
        bn_counts[bn] = bn_counts.get(bn, 0) + 1
    wav_phonemes = [
        _resolve_wav_phonemes(w, phoneme_map, allow_basename_fallback=(bn_counts[Path(w.rel_posix).name] == 1))
        for w in wavs
    ]
    used_seams: set[Tuple[str, int, str, int]] = set()
    words: List[Dict[str, Any]] = []
    voiced_words = 0
    for idx, ref in enumerate(wavs):
        p_label, units, voiced_any, _ = _choose_same_phoneme_donor(
            idx, wavs, wav_phonemes, halo_frames, used_seams
        )
        if voiced_any:
            voiced_words += 1
        donor_frames = sum(
            (u["end_frame"] - u["start_frame"]) for u in units if u["source_wav"] != ref.rel_posix
        )
        word_id = _sanitize_word_id(Path(ref.rel_posix).stem, idx)
        words.append(
            {
                "word_id": word_id,
                "speaker_id": ref.speaker_id,
                "phoneme_label": p_label,
                "donor_fraction": round(donor_frames / float(ref.mel_frames), 4),
                "ref_wav": ref.rel_posix,
                "units": units,
            }
        )
        if words_map is not None:
            wru = words_map.get(ref.rel_posix) or words_map.get(Path(ref.rel_posix).name)
            if not wru:
                raise ValueError(f"Missing word_ru mapping for WAV '{ref.rel_posix}'")
            words[-1]["word_ru"] = wru
    voiced_frac = voiced_words / float(len(words))
    if voiced_frac < MIN_VOICED_WORD_FRACTION:
        raise ValueError(
            f"Voiced-seam word share {voiced_frac:.3f} ({voiced_words}/{len(words)}) < "
            f"{MIN_VOICED_WORD_FRACTION:.2f}; dataset lacks sufficient voiced stationary frames"
        )
    return {"schema_version": "exp_b_v3_same_phoneme", "words": words}


def _check_raw_manifest_no_symlinks(manifest_path: Path, root_dir: Path) -> Dict[str, Any]:
    """Reject symlinks and unsafe relative paths in raw manifest JSON before dereferencing."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("words"), list):
        raise ValueError("Manifest root must be an object containing a 'words' list")
    for w in raw["words"]:
        if not isinstance(w, dict):
            raise ValueError("Each word entry must be a JSON object")
        rel_paths: List[str] = []
        ref_rel = w.get("ref_wav")
        if isinstance(ref_rel, str):
            rel_paths.append(ref_rel)
        units = w.get("units")
        if isinstance(units, list):
            for u in units:
                if isinstance(u, dict) and isinstance(u.get("source_wav"), str):
                    rel_paths.append(u["source_wav"])
        for rel in rel_paths:
            if not rel or rel.startswith("/") or "\\" in rel or "\x00" in rel:
                raise ValueError(f"Invalid relative WAV path in manifest: {rel!r}")
            parts = Path(rel).parts
            if any(pt in ("", ".", "..") for pt in parts):
                raise ValueError(f"Unsafe path segment in manifest: {rel!r}")
            _ensure_no_symlink_inside(root_dir, root_dir / rel)
    return raw


def _fsync_parent_dir(path: Path) -> None:
    """Best-effort POSIX directory fsync after atomic os.replace."""
    if os.name != "posix":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    dir_fd = os.open(str(path.parent), flags)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def validate_manifest_file(
    manifest_path: Path,
    min_words: int = DEFAULT_MIN_WORDS,
    halo_frames: int = DEFAULT_HALO_FRAMES,
) -> Dict[str, Any]:
    """Verify manifest via bench loader plus strict phoneme_label, silence, voiced-seam, and halo checks."""
    if halo_frames < 2:
        raise ValueError(f"halo_frames must be >= 2 (got {halo_frames})")
    root_dir = manifest_path.parent.resolve(strict=True)
    raw = _check_raw_manifest_no_symlinks(manifest_path, root_dir)
    words = bench_00b.parse_manifest(manifest_path, min_words=min_words)
    bench_00b.require_distinct_measurements(words)

    raw_by_id: Dict[str, Dict[str, Any]] = {}
    raw_speakers: Dict[str, str] = {}
    for item in raw["words"]:
        wid = item.get("word_id")
        if isinstance(wid, str):
            raw_by_id[wid] = item
            spk = item.get("speaker_id")
            if isinstance(spk, str) and spk.strip():
                raw_speakers[wid] = spk.strip()

    wav_cache: Dict[Path, WavInfo] = {}
    seen_sha: Dict[str, Path] = {}

    def get_info(p: Path) -> WavInfo:
        if p not in wav_cache:
            info = validate_wav_24k_mono_pcm16(p, root_dir, require_nonzero_intra_mel=True)
            if info.pcm_sha256 in seen_sha and seen_sha[info.pcm_sha256] != p:
                raise ValueError(f"Duplicate PCM SHA-256 across manifest WAVs: {p} and {seen_sha[info.pcm_sha256]}")
            seen_sha[info.pcm_sha256] = p
            wav_cache[p] = info
        return wav_cache[p]

    donor_seams = 0
    voiced_seam_words = 0
    seen_seam_keys: set[Tuple[str, int, str, int]] = set()
    min_median_jump = float("inf")
    unique_phonemes: set[str] = set()

    for w in words:
        raw_w = raw_by_id.get(w.word_id, {})
        word_phoneme = _validate_phoneme_label(raw_w.get("phoneme_label"))
        unique_phonemes.add(word_phoneme)
        raw_units = raw_w.get("units", [])
        ref_info = get_info(w.ref_wav)
        min_median_jump = min(min_median_jump, ref_info.median_intra_mel_jump)
        total_unit_frames = 0
        has_cross_seam = False
        word_has_voiced_seam = False
        for idx, u in enumerate(w.units):
            src_info = get_info(u.source_wav)
            min_median_jump = min(min_median_jump, src_info.median_intra_mel_jump)
            ulen = u.end_frame - u.start_frame
            total_unit_frames += ulen
            if u.is_donor:
                raw_u = raw_units[idx] if idx < len(raw_units) else {}
                u_phoneme = _validate_phoneme_label(raw_u.get("phoneme_label"))
                if u_phoneme != word_phoneme:
                    raise ValueError(
                        f"Word {w.word_id} unit {idx} donor phoneme_label {u_phoneme!r} != word phoneme_label {word_phoneme!r}"
                    )
            if u.end_frame > src_info.mel_frames:
                raise ValueError(
                    f"Word {w.word_id} unit {idx} end_frame {u.end_frame} > {src_info.mel_frames}"
                )
            if idx == 0:
                if (u.end_frame + halo_frames) > src_info.mel_frames or ulen < halo_frames:
                    raise ValueError(f"Word {w.word_id} first unit lacks right halo >= {halo_frames}")
            elif idx == (len(w.units) - 1):
                if u.start_frame < halo_frames or ulen < halo_frames:
                    raise ValueError(f"Word {w.word_id} last unit lacks left halo >= {halo_frames}")
            else:
                if (
                    u.start_frame < halo_frames
                    or (u.end_frame + halo_frames) > src_info.mel_frames
                    or ulen < (2 * halo_frames)
                ):
                    raise ValueError(f"Word {w.word_id} interior unit {idx} lacks halo >= {halo_frames}")
            if idx > 0 and w.units[idx - 1].source_wav.resolve() != u.source_wav.resolve():
                prev_info = get_info(w.units[idx - 1].source_wav)
                seam_key = (prev_info.pcm_sha256, w.units[idx - 1].end_frame, src_info.pcm_sha256, u.start_frame)
                if seam_key in seen_seam_keys:
                    raise ValueError(f"Duplicate donor seam detected for word {w.word_id}")
                seen_seam_keys.add(seam_key)
                has_cross_seam = True
                donor_seams += 1
                f0_l = prev_info.f0_hz[w.units[idx - 1].end_frame - 1]
                f0_r = src_info.f0_hz[u.start_frame]
                rms_l = prev_info.frame_rms[w.units[idx - 1].end_frame - 1]
                rms_r = src_info.frame_rms[u.start_frame]
                if (
                    f0_l is not None
                    and f0_r is not None
                    and rms_l >= bench_00b.F0_MIN_RMS
                    and rms_r >= bench_00b.F0_MIN_RMS
                ):
                    word_has_voiced_seam = True
        if not has_cross_seam:
            raise ValueError(f"Word {w.word_id} has no cross-file donor seam")
        if total_unit_frames != ref_info.mel_frames:
            raise ValueError(
                f"Word {w.word_id} unit frames ({total_unit_frames}) != ref frames ({ref_info.mel_frames})"
            )
        if word_has_voiced_seam:
            voiced_seam_words += 1

    voiced_frac = voiced_seam_words / float(len(words))
    if voiced_frac < MIN_VOICED_WORD_FRACTION:
        raise ValueError(
            f"Voiced-seam word share {voiced_frac:.3f} ({voiced_seam_words}/{len(words)}) < "
            f"{MIN_VOICED_WORD_FRACTION:.2f}"
        )

    return {
        "valid": True,
        "whole_ref_valid": True,
        "word_count": len(words),
        "donor_seam_count": donor_seams,
        "unique_wavs": len(wav_cache),
        "unique_phonemes": sorted(unique_phonemes),
        "voiced_seam_words": voiced_seam_words,
        "voiced_seam_fraction": round(voiced_frac, 4),
        "min_median_intra_mel_jump": round(min_median_jump, 6),
        "speaker_id_coverage": len(raw_speakers),
    }


def _direct_splice_word_pcm(
    ref_pcm: np.ndarray,
    units: Sequence[bench_00b.UnitSpec],
    pcm_cache: Dict[Path, np.ndarray],
) -> np.ndarray:
    """Concatenate raw 24 kHz PCM segments directly without any vocoder (Entry 123-5 B pre-check)."""
    parts: List[np.ndarray] = []
    n_ref = int(ref_pcm.size)
    accum = 0
    for idx, u in enumerate(units):
        src = pcm_cache[u.source_wav]
        s0 = min(int(src.size), u.start_frame * HOP_LENGTH)
        if idx == (len(units) - 1):
            need_samps = max(0, n_ref - accum)
            s1 = min(int(src.size), s0 + need_samps)
        else:
            s1 = min(int(src.size), u.end_frame * HOP_LENGTH)
        seg = src[s0:s1]
        parts.append(seg)
        accum += int(seg.size)
    spliced = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)
    if spliced.size < n_ref:
        pad = np.zeros(n_ref - spliced.size, dtype=np.float64)
        spliced = np.concatenate([spliced, pad])
    elif spliced.size > n_ref:
        spliced = spliced[:n_ref]
    return spliced


def direct_splice_precheck(
    manifest_path: Path,
    min_words: int = DEFAULT_MIN_WORDS,
    halo_frames: int = DEFAULT_HALO_FRAMES,
    require_pesq: bool = True,
    pesq_fn: Optional[Callable[[np.ndarray, np.ndarray], Optional[float]]] = None,
) -> Dict[str, Any]:
    """Entry 123-5 B mandatory pre-check: direct PCM splice without Vocos (PESQ-WB + LSD dB).

    Fails closed (direct_splice_pass=False) if median LSD > PASS_LSD_DB_MAX (2.50 dB),
    or mean PESQ-WB < PASS_PESQ_WB_MIN (2.80), or PESQ is unavailable when require_pesq=True.
    """
    val_summary = validate_manifest_file(manifest_path, min_words=min_words, halo_frames=halo_frames)
    root_dir = manifest_path.parent.resolve(strict=True)
    words = bench_00b.parse_manifest(manifest_path, min_words=min_words)

    pcm_cache: Dict[Path, np.ndarray] = {}

    def get_pcm(p: Path) -> np.ndarray:
        if p not in pcm_cache:
            resolved = _ensure_no_symlink_inside(root_dir, p)
            _, samples_f64 = _read_pcm16_24k_mono(resolved, p)
            pcm_cache[p] = samples_f64
        return pcm_cache[p]

    lsd_vals: List[float] = []
    pesq_vals: List[float] = []
    per_word: List[Dict[str, Any]] = []
    for w in words:
        ref_pcm = get_pcm(w.ref_wav)
        for u in w.units:
            get_pcm(u.source_wav)
        spliced_pcm = _direct_splice_word_pcm(ref_pcm, w.units, pcm_cache)
        lsd_db = bench_00b.compute_lsd_db(ref_pcm, spliced_pcm)
        pesq_res = bench_00b.evaluate_pesq_wb_guarded(
            ref_pcm, spliced_pcm, align_mode="equal_only", pesq_fn=pesq_fn
        )
        lsd_vals.append(lsd_db)
        p_score = pesq_res["pesq_wb"]
        if p_score is not None:
            pesq_vals.append(float(p_score))
        per_word.append(
            {
                "word_id": w.word_id,
                "lsd_db": round(lsd_db, 4),
                "pesq_wb": round(float(p_score), 4) if p_score is not None else None,
                "pesq_status": pesq_res["pesq_status"],
            }
        )

    median_lsd = float(np.median(lsd_vals))
    mean_lsd = float(np.mean(lsd_vals))
    max_lsd = float(np.max(lsd_vals))
    lsd_passes = median_lsd <= bench_00b.PASS_LSD_DB_MAX

    all_pesq_unavail = bool(per_word) and all(pw["pesq_status"] == "pesq_unavailable" for pw in per_word)
    pesq_available = len(pesq_vals) == len(words)
    pesq_partial_err = (not pesq_available) and (not all_pesq_unavail)
    mean_pesq = float(np.mean(pesq_vals)) if pesq_vals else None
    min_pesq = float(np.min(pesq_vals)) if pesq_vals else None
    pesq_passes = (mean_pesq >= bench_00b.PASS_PESQ_WB_MIN) if (pesq_available and mean_pesq is not None) else None
    pesq_kill = (mean_pesq < bench_00b.KILL_PESQ_WB_MAX) if (mean_pesq is not None) else None

    if pesq_available:
        direct_pass = bool(lsd_passes and pesq_passes)
        status = "PASS" if direct_pass else "FAIL_DIRECT_SPLICE_BELOW_PASS"
    elif pesq_partial_err:
        direct_pass = False
        status = "FAIL_PESQ_PARTIAL_ERROR"
    elif require_pesq:
        direct_pass = False
        status = "FAIL_PESQ_UNAVAILABLE"
    else:
        direct_pass = bool(lsd_passes)
        status = "LSD_ONLY_PASS" if direct_pass else "FAIL_DIRECT_SPLICE_LSD"

    return {
        "status": status,
        "direct_splice_pass": direct_pass,
        "word_count": len(words),
        "unique_phonemes": val_summary["unique_phonemes"],
        "median_lsd_db": round(median_lsd, 4),
        "mean_lsd_db": round(mean_lsd, 4),
        "max_lsd_db": round(max_lsd, 4),
        "pass_lsd_db_max": bench_00b.PASS_LSD_DB_MAX,
        "lsd_passes": lsd_passes,
        "pesq_available": pesq_available,
        "mean_pesq_wb": round(mean_pesq, 4) if mean_pesq is not None else None,
        "min_pesq_wb": round(min_pesq, 4) if min_pesq is not None else None,
        "pass_pesq_wb_min": bench_00b.PASS_PESQ_WB_MIN,
        "kill_pesq_wb_max": bench_00b.KILL_PESQ_WB_MAX,
        "pesq_passes": pesq_passes,
        "pesq_kill": pesq_kill,
        "per_word": per_word,
    }


def whole_ref_precheck(wav_dir: Path) -> Dict[str, Any]:
    """Pre-check all candidate reference WAVs for whole_ref_valid (24k PCM16, non-zero intra Mel jump)."""
    if not wav_dir.is_dir():
        raise ValueError(f"WAV directory does not exist: {wav_dir}")
    wav_paths = sorted(p for p in wav_dir.rglob("*.wav") if p.is_file() or p.is_symlink())
    if not wav_paths:
        raise ValueError(f"No .wav files found in {wav_dir}")
    ok_count = 0
    failed: List[Dict[str, str]] = []
    min_jump = float("inf")
    for wp in wav_paths:
        try:
            info = validate_wav_24k_mono_pcm16(wp, wav_dir, require_nonzero_intra_mel=True)
            ok_count += 1
            min_jump = min(min_jump, info.median_intra_mel_jump)
        except ValueError as exc:
            failed.append({"wav": wp.relative_to(wav_dir).as_posix(), "error": str(exc)})
    return {
        "whole_ref_valid": (len(failed) == 0),
        "total_wavs": len(wav_paths),
        "valid_wavs": ok_count,
        "failed_wavs": failed,
        "min_median_intra_mel_jump": round(min_jump, 6) if ok_count > 0 else 0.0,
    }


def write_manifest_atomic_verified(
    manifest_obj: Dict[str, Any],
    output_path: Path,
    min_words: int = DEFAULT_MIN_WORDS,
    halo_frames: int = DEFAULT_HALO_FRAMES,
) -> Dict[str, Any]:
    """Write JSON to .tmp, verify with bench loader before replace, and clean .tmp on failure."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest_obj, indent=2, allow_nan=False) + "\n"
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=str(output_path.parent),
            prefix=f".{output_path.name}.tmp.",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(str(tmp_path), 0o644)
        summary = validate_manifest_file(tmp_path, min_words=min_words, halo_frames=halo_frames)
        os.replace(str(tmp_path), str(output_path))
        _fsync_parent_dir(output_path)
        return summary
    except Exception:
        if tmp_path is not None and (tmp_path.exists() or tmp_path.is_symlink()):
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def pack_manifest(
    wav_dir: Path,
    output_path: Path,
    phonemes_csv: Optional[Path] = None,
    phonemes_json: Optional[Path] = None,
    min_words: int = DEFAULT_MIN_WORDS,
    halo_frames: int = DEFAULT_HALO_FRAMES,
    trim_silence: bool = False,
    trimmed_dir: Optional[Path] = None,
    trim_rms_threshold: float = DEFAULT_TRIM_RMS_THRESH,
    speaker_id: Optional[str] = None,
    speakers_csv: Optional[Path] = None,
    words_csv: Optional[Path] = None,
) -> Dict[str, Any]:
    """End-to-end optional silence trim, scan, validate, same-phoneme donor pack, and atomic write."""
    if (phonemes_csv is None) == (phonemes_json is None):
        raise ValueError("Provide exactly one of phonemes_csv or phonemes_json (Entry 123-5 B)")
    phoneme_map = (
        load_phonemes_csv(phonemes_csv) if phonemes_csv is not None else load_phonemes_json(phonemes_json)  # type: ignore[arg-type]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    root_dir = output_path.parent.resolve(strict=True)
    speaker_map = load_speakers_csv(speakers_csv) if speakers_csv is not None else None
    active_wav_dir = wav_dir
    allowed_rel: Optional[List[str]] = None
    active_pmap = phoneme_map
    if trim_silence:
        dest_trim = trimmed_dir if trimmed_dir is not None else (root_dir / "trimmed_wavs")
        trim_offsets = prepare_trimmed_wav_directory(wav_dir, dest_trim, rms_threshold=trim_rms_threshold)
        active_wav_dir = dest_trim
        allowed_rel = sorted(trim_offsets.keys())
        if not active_wav_dir.resolve(strict=True).is_relative_to(root_dir):
            raise ValueError("WAV directory must reside inside output manifest parent directory")
        active_pmap = _shift_phoneme_map_for_trim(phoneme_map, trim_offsets, wav_dir, root_dir, dest_trim)
    elif not active_wav_dir.resolve(strict=True).is_relative_to(root_dir):
        raise ValueError("WAV directory must reside inside output manifest parent directory")
    wavs = scan_wav_directory(
        active_wav_dir,
        root_dir,
        explicit_speaker=speaker_id,
        speaker_map=speaker_map,
        allowed_rel_paths=allowed_rel,
    )
    words_map = load_words_csv(words_csv) if words_csv is not None else None
    manifest_obj = build_auto_manifest(
        wavs, phoneme_map=active_pmap, min_words=min_words, halo_frames=halo_frames, words_map=words_map
    )
    return write_manifest_atomic_verified(
        manifest_obj, output_path, min_words=min_words, halo_frames=halo_frames
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Pack, validate, and direct-splice pre-check Experiment B manifests (Entry 123-5 B)."
    )
    parser.add_argument("--wav-dir", type=Path, help="Directory with 24 kHz mono 16-bit PCM WAV files.")
    parser.add_argument("--output", type=Path, help="Destination manifest JSON path.")
    parser.add_argument("--phonemes-csv", type=Path, default=None, help="Phoneme boundaries CSV (required for pack).")
    parser.add_argument("--phonemes-json", type=Path, default=None, help="Phoneme boundaries JSON (required for pack).")
    parser.add_argument("--verify-only", type=Path, help="Validate an existing manifest JSON without writing.")
    parser.add_argument("--whole-ref-precheck", type=Path, help="Pre-check all WAVs in directory for whole_ref_valid.")
    parser.add_argument(
        "--direct-splice-precheck",
        type=Path,
        help="Run mandatory direct PCM splice pre-check (no vocoder: PESQ-WB + LSD dB) on manifest JSON.",
    )
    parser.add_argument(
        "--allow-no-pesq",
        action="store_true",
        help="Allow LSD-only diagnostic exit=0 in --direct-splice-precheck when pesq package is absent.",
    )
    parser.add_argument("--trim-silence", action="store_true", help="Trim leading/trailing silence into --trimmed-dir.")
    parser.add_argument("--trimmed-dir", type=Path, default=None, help="Destination directory for trimmed WAVs.")
    parser.add_argument("--trim-rms-threshold", type=float, default=DEFAULT_TRIM_RMS_THRESH, help="RMS threshold for trim.")
    parser.add_argument("--speaker-id", type=str, default=None, help="Explicit speaker_id for all words.")
    parser.add_argument("--speakers-csv", type=Path, default=None, help="Optional CSV (wav_path,speaker_id).")
    parser.add_argument("--words-csv", type=Path, default=None, help="Optional UTF-8 CSV (wav_path,word_ru).")
    parser.add_argument("--min-words", type=int, default=DEFAULT_MIN_WORDS, help=f"Minimum words (default {DEFAULT_MIN_WORDS}).",)
    parser.add_argument("--halo-frames", type=int, default=DEFAULT_HALO_FRAMES, help="Minimum halo frames (>= 2).")
    args = parser.parse_args(argv)
    if args.min_words < 1:
        parser.error(f"--min-words must be >= 1 (got {args.min_words})")

    if args.whole_ref_precheck is not None:
        summary = whole_ref_precheck(args.whole_ref_precheck)
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0 if summary["whole_ref_valid"] else 1

    if args.direct_splice_precheck is not None:
        summary = direct_splice_precheck(
            args.direct_splice_precheck,
            min_words=args.min_words,
            halo_frames=args.halo_frames,
            require_pesq=(not args.allow_no_pesq),
        )
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0 if summary["direct_splice_pass"] else 1

    if args.verify_only is not None:
        summary = validate_manifest_file(
            args.verify_only, min_words=args.min_words, halo_frames=args.halo_frames
        )
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0

    if args.wav_dir is None or args.output is None:
        parser.error("Provide --wav-dir and --output, --verify-only, --whole-ref-precheck, or --direct-splice-precheck")
    summary = pack_manifest(
        args.wav_dir,
        args.output,
        phonemes_csv=args.phonemes_csv,
        phonemes_json=args.phonemes_json,
        min_words=args.min_words,
        halo_frames=args.halo_frames,
        trim_silence=args.trim_silence,
        trimmed_dir=args.trimmed_dir,
        trim_rms_threshold=args.trim_rms_threshold,
        speaker_id=args.speaker_id,
        speakers_csv=args.speakers_csv,
        words_csv=args.words_csv,
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
