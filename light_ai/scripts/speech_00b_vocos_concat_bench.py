#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""PR-SPEECH-00b: Experiment B offline Vocos Mel-100 concatenation benchmark.

Evaluates whether concatenating short Mel-100 acoustic units (including cross-file donor
units from other words) and synthesizing through Vocos 24 kHz is clean enough for VLB2,
or whether a dedicated NPU unit->Mel-100 decoder is required.

Key invariants (Entry 096 + Entry 104 B1-B4):
  - B1 (Donor seams): Every word must contain at least one cross-file seam verified by
    resolved `source_wav` path (never trusting the `is_donor` boolean). Donor and self
    seams are tracked separately; concatenation verdicts use donor seams strictly.
  - B2 (Duration-preserving cross-fade + ref alignment): Cross-fade modes (`xfade_2`,
    `xfade_2`) blend across halo frames beyond unit boundaries so total Mel-100 frame
    count is identical across `hard_concat` and `xfade_2` (`xfade_4` banned). Reference PCM is
    aligned to Vocos output length only within 1 hop (STFT framing tolerance), and only
    when the mel frame counts are equal; other mismatches fail closed under `equal_only`.
  - B3 (`whole_ref` validity control): `whole_ref` is evaluated first. If Vocos fails
    thresholds on unmodified `whole_ref` (`verdict != "PASS"`), all concatenation modes
    emit `INVALID` (never `KILL`).
  - `xfade_4` is never a mode: it appears only in `diagnostics.xfade_4` (`informational_only`),
    after every verdict is fixed, and is skipped for words whose units lack 2 halo frames.
  - B4 (Manifest spec & real-path self-check): See `docs/speech_00b_manifest_spec.md`
    for manifest schema, audio source, and unit-slicing rules. `--self-check` executes
    real-path positive (`PASS`), negative (`KILL`), and invalid (`INVALID`) controls.

Usage:
  python3 scripts/speech_00b_vocos_concat_bench.py manifest.json --out-json report.json \
      [--wav-out-dir out_wavs] [--pesq-align equal_only|linear_time_warp] --vocos-onnx model.onnx
  python3 scripts/speech_00b_vocos_concat_bench.py --self-check [--out-json self_check.json]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from types import ModuleType
from typing import Any, Callable
import wave

import numpy as np

SEED_EXPERIMENT_B = 0x3333333333333333
VOCOS_CONTEXT_FRAMES = 27
VOCOS_CHUNK_N = 16
MIN_WORDS = 60
# The F0 jump is judged only when it was measurable (voiced donor seam) in at least this share of the words.
MIN_VOICED_WORD_FRACTION = 0.5

PASS_WHOLE_REF_PESQ_WB_MIN = 3.00
PASS_WHOLE_REF_LSD_DB_MAX = 2.00

PASS_PESQ_WB_MIN = 3.00
PASS_R_MEL_MAX = 1.80
PASS_DF0_SEMITONES_MAX = 1.50
PASS_LSD_DB_MAX = 2.50

KILL_PESQ_WB_MAX = 2.20
KILL_R_MEL_MIN = 2.50
KILL_DF0_SEMITONES_MIN = 3.00

PASS_INTELLIGIBILITY_MIN = 0.80
PASS_INTELLIGIBILITY_MAX_DROP_PP = 10.0
KILL_DIRECT_SPLICE_INTELLIGIBILITY_MIN = 0.80
MIN_ASR_MEASURER_WHOLE_REF_INTELLIGIBILITY = 0.90
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
ASR_RESPONSE_MODES = ("whole_ref", "direct_splice", "hard_concat", "xfade_2")
CTC_SCORE_MODES = ("raw", "length_norm")
CTC_DEFAULT_MODELS = (
    "bond005/wav2vec2-large-ru-golos",
    "jonatasgrosman/wav2vec2-large-xlsr-53-russian",
)

F0_MIN_HZ = 75.0
F0_MAX_HZ = 450.0
F0_VOICED_CORR_MIN = 0.35
F0_MIN_RMS = 1e-3

CONCAT_MODES = ("whole_ref", "hard_concat", "xfade_2")
# Informational cross-fade outside CONCAT_MODES: it never reaches a verdict, a manifest, or the ASR payloads.
XFADE4_OVERLAP_FRAMES = 4
XFADE4_MIN_HALO_FRAMES = XFADE4_OVERLAP_FRAMES // 2
PESQ_ALIGN_MODES = ("equal_only", "linear_time_warp")
WORD_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class BenchError(ValueError):
    """Fail-closed validation or runtime error for Experiment B."""


def _load_build_vlb1() -> ModuleType:
    vlb1_path = Path(__file__).resolve().parent / "voice_bank" / "build_vlb1.py"
    spec = importlib.util.spec_from_file_location("aurora_build_vlb1", str(vlb1_path))
    if spec is None or spec.loader is None:
        raise BenchError(f"failed to load {vlb1_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["aurora_build_vlb1"] = mod
    spec.loader.exec_module(mod)
    return mod


_VLB1 = _load_build_vlb1()
SAMPLE_RATE_HZ: int = int(_VLB1.SAMPLE_RATE_HZ)
HOP_LENGTH: int = int(_VLB1.HOP_LENGTH)
MEL_BINS: int = int(_VLB1.MEL_BINS)


@dataclass(frozen=True)
class UnitSpec:
    """One Mel-100 acoustic unit sliced from a reference or donor 24 kHz WAV."""

    source_wav: Path
    start_frame: int
    end_frame: int
    is_donor: bool


@dataclass(frozen=True)
class WordSpec:
    """One Russian word entry in the Experiment B manifest."""

    word_id: str
    ref_wav: Path
    units: tuple[UnitSpec, ...]
    word_ru: str | None = None


def read_wav_24k_mono(wav_path: Path) -> np.ndarray:
    """Read and validate a 24 kHz mono 16-bit uncompressed PCM WAV file into float64 [-1, 1]."""
    if not wav_path.is_file():
        raise BenchError(f"WAV file not found: {wav_path}")
    try:
        with wave.open(str(wav_path), "rb") as wf:
            if wf.getcomptype() != "NONE":
                raise BenchError(f"WAV {wav_path} must be uncompressed PCM, got {wf.getcomptype()}")
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            if n_ch != 1 or sw != 2 or sr != SAMPLE_RATE_HZ:
                raise BenchError(
                    f"WAV {wav_path} must be 24 kHz mono 16-bit PCM, got ch={n_ch} sw={sw} sr={sr}"
                )
            if n_frames <= 0:
                raise BenchError(f"WAV {wav_path} is empty")
            raw = wf.readframes(n_frames)
    except (wave.Error, EOFError, OSError) as exc:
        raise BenchError(f"invalid WAV {wav_path}: {exc}") from exc
    if len(raw) != n_frames * 2:
        raise BenchError(f"truncated WAV data in {wav_path}")
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if not np.all(np.isfinite(pcm)):
        raise BenchError(f"non-finite samples in {wav_path}")
    return pcm


def write_pcm16_wav_24k(out_path: Path, samples: np.ndarray, root_dir: Path | None = None) -> str:
    """Write float64 PCM in [-1, 1] as 24 kHz mono 16-bit PCM WAV; return SHA-256 hex."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise BenchError("write_pcm16_wav_24k requires non-empty finite 1D array")
    resolved_out = out_path.resolve()
    if root_dir is not None and not resolved_out.is_relative_to(root_dir.resolve()):
        raise BenchError(f"output WAV path escapes wav_out_dir: {out_path}")
    clipped = np.clip(arr, -1.0, 1.0)
    pcm_i16 = np.round(clipped * 32767.0).astype("<i2")
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(resolved_out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE_HZ)
        wf.writeframes(pcm_i16.tobytes())
    return hashlib.sha256(resolved_out.read_bytes()).hexdigest()


def compute_mel100(samples: np.ndarray) -> np.ndarray:
    """Compute Vocos-compatible [T, 100] float64 log-mel via build_vlb1.py."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise BenchError("compute_mel100 requires non-empty finite 1D audio")
    try:
        mel = _VLB1.compute_vocos_log_mel(arr)
    except _VLB1.BuildError as exc:
        raise BenchError(str(exc)) from exc
    if mel.ndim != 2 or mel.shape[1] != MEL_BINS or not np.all(np.isfinite(mel)):
        raise BenchError(f"invalid mel shape or values: {mel.shape}")
    return mel


def _validate_halo_frame_block(block: np.ndarray, expected_rows: int, label: str) -> None:
    if block.ndim != 2 or block.shape[1] != MEL_BINS or block.shape[0] < expected_rows:
        raise BenchError(
            f"{label} halo shape {block.shape} does not provide >= {expected_rows} frames"
        )
    if not np.all(np.isfinite(block)):
        raise BenchError(f"{label} halo contains non-finite mel values")


def concatenate_mel_units(
    units: list[np.ndarray],
    overlap_frames: int,
    halos: list[tuple[np.ndarray | None, np.ndarray | None]] | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Concatenate Mel-100 units preserving exact total frame count across all modes (B2).

    When `overlap_frames > 0` and `len(units) > 1`, `halos` MUST supply `(left_halo, right_halo)`
    sliced beyond each unit's boundaries in its source mel (`left_half = overlap // 2`,
    `right_half = overlap - left_half`). The cross-fade blends:
      [core_prev[-left_half:], right_halo_prev[:right_half]]
    with:
      [left_halo_next[-left_half:], core_next[:right_half]]
    replacing `core_prev[-left_half:]` and `core_next[:right_half]` so the output length is
    strictly `sum(u.shape[0] for u in units)` with zero duration shrinkage.
    """
    if not units:
        raise BenchError("concatenate_mel_units requires at least one unit")
    if overlap_frames < 0:
        raise BenchError("overlap_frames must be >= 0")

    left_half = overlap_frames // 2
    right_half = overlap_frames - left_half

    for idx, u in enumerate(units):
        if u.ndim != 2 or u.shape[1] != MEL_BINS or u.shape[0] <= 0:
            raise BenchError(f"unit {idx} has invalid mel shape {u.shape}")
        if not np.all(np.isfinite(u)):
            raise BenchError(f"unit {idx} contains non-finite mel values")
        if overlap_frames > 0 and len(units) > 1:
            is_first = idx == 0
            is_last = idx == (len(units) - 1)
            min_len = left_half if is_first else (right_half if is_last else overlap_frames)
            if u.shape[0] < min_len:
                raise BenchError(
                    f"unit {idx} length {u.shape[0]} < required {min_len} for overlap={overlap_frames}"
                )

    if len(units) == 1:
        return units[0].copy(), []

    if overlap_frames == 0:
        seams: list[int] = []
        cursor = 0
        for idx, u in enumerate(units):
            if idx > 0:
                seams.append(cursor)
            cursor += u.shape[0]
        return np.concatenate(units, axis=0), seams

    if halos is None or len(halos) != len(units):
        raise BenchError(
            "duration-preserving cross-fade requires per-unit (left_halo, right_halo) frames"
        )

    t = np.linspace(0.0, 1.0, overlap_frames + 2, dtype=np.float64)[1:-1]
    w_in = 0.5 * (1.0 - np.cos(math.pi * t))[:, None]
    w_out = 1.0 - w_in

    out = units[0].copy()
    seams = []
    for idx in range(1, len(units)):
        prev_right_halo = halos[idx - 1][1]
        curr_left_halo = halos[idx][0]
        if prev_right_halo is None:
            raise BenchError(f"unit {idx - 1} missing right halo for overlap={overlap_frames}")
        if curr_left_halo is None:
            raise BenchError(f"unit {idx} missing left halo for overlap={overlap_frames}")
        _validate_halo_frame_block(prev_right_halo, right_half, f"unit {idx - 1} right")
        _validate_halo_frame_block(curr_left_halo, left_half, f"unit {idx} left")

        u_curr = units[idx]
        seam_pos = out.shape[0]
        seams.append(seam_pos)

        prev_tail = out[-left_half:] if left_half > 0 else out[:0]
        prev_ext = np.concatenate([prev_tail, prev_right_halo[:right_half]], axis=0)
        curr_pre = curr_left_halo[-left_half:] if left_half > 0 else u_curr[:0]
        curr_ext = np.concatenate([curr_pre, u_curr[:right_half]], axis=0)
        blended = prev_ext * w_out + curr_ext * w_in

        kept_prev = out[:-left_half] if left_half > 0 else out
        kept_curr = u_curr[right_half:]
        out = np.concatenate([kept_prev, blended, kept_curr], axis=0)
    return out, seams


def extract_vocos_windows(
    mel_frames: np.ndarray,
    context_frames: int = VOCOS_CONTEXT_FRAMES,
    chunk_n: int = VOCOS_CHUNK_N,
) -> list[tuple[np.ndarray, int]]:
    """Build PR-VOCOS-01 band-major windows [1, 100, 2*context + N] with edge-frame padding.

    Returns list of (window_array, valid_frames_in_chunk).
    """
    if mel_frames.ndim != 2 or mel_frames.shape[1] != MEL_BINS or mel_frames.shape[0] <= 0:
        raise BenchError(f"invalid mel_frames shape {mel_frames.shape}")
    if not np.all(np.isfinite(mel_frames)):
        raise BenchError("mel_frames contains non-finite values")
    if context_frames < 0 or chunk_n <= 0:
        raise BenchError("invalid Vocos window parameters")

    t_total = mel_frames.shape[0]
    windows: list[tuple[np.ndarray, int]] = []
    win_len = 2 * context_frames + chunk_n
    for start in range(0, t_total, chunk_n):
        valid = min(chunk_n, t_total - start)
        idx = np.clip(
            np.arange(start - context_frames, start - context_frames + win_len),
            0,
            t_total - 1,
        )
        chunk = mel_frames[idx].T[None, :, :].astype(np.float32)
        windows.append((chunk, valid))
    return windows


def compute_r_mel(
    mel: np.ndarray,
    seam_indices: list[int],
    all_seam_indices: list[int] | None = None,
) -> float:
    """Compute seam jump ratio R_mel = median(L2_seam) / median(L2_intra).

    When `all_seam_indices` is provided (e.g., evaluating donor seams only), all seams in
    `all_seam_indices` are excluded from the intra-unit denominator.
    """
    if mel.ndim != 2 or mel.shape[0] < 3 or mel.shape[1] != MEL_BINS:
        raise BenchError(f"compute_r_mel requires [T>=3, {MEL_BINS}], got {mel.shape}")
    if not np.all(np.isfinite(mel)):
        raise BenchError("non-finite mel in compute_r_mel")
    if not seam_indices:
        return 1.0

    diffs = np.linalg.norm(mel[1:] - mel[:-1], axis=1)
    seam_set = {s for s in seam_indices if 1 <= s < mel.shape[0]}
    if not seam_set:
        raise BenchError("no valid in-range seam indices for compute_r_mel")
    excl_set = (
        {s for s in all_seam_indices if 1 <= s < mel.shape[0]}
        if all_seam_indices is not None
        else seam_set
    )
    seam_vals = [float(diffs[s - 1]) for s in sorted(seam_set)]
    intra_vals = [float(diffs[i]) for i in range(diffs.size) if (i + 1) not in excl_set]
    if not intra_vals:
        raise BenchError("no intra-unit transitions available for compute_r_mel")
    med_intra = float(np.median(intra_vals))
    if med_intra <= 1e-12:
        raise BenchError("degenerate zero intra-unit mel transition energy")
    return float(np.median(seam_vals)) / med_intra


def estimate_f0_hz(frame_pcm: np.ndarray, sr: int = SAMPLE_RATE_HZ) -> float | None:
    """Deterministic autocorrelation F0 estimator for a 24 kHz window; None if unvoiced."""
    x = np.asarray(frame_pcm, dtype=np.float64)
    if x.ndim != 1 or x.size < 64 or not np.all(np.isfinite(x)):
        return None
    x = x - float(np.mean(x))
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < F0_MIN_RMS:
        return None
    lag_min = max(1, int(sr / F0_MAX_HZ))
    lag_max = min(x.size // 2, int(sr / F0_MIN_HZ))
    if lag_max <= lag_min:
        return None

    corrs = np.full(lag_max - lag_min + 1, -1.0, dtype=np.float64)
    for idx, lag in enumerate(range(lag_min, lag_max + 1)):
        a = x[:-lag]
        b = x[lag:]
        denom = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
        if denom > 1e-12:
            corrs[idx] = float(np.dot(a, b)) / denom
    best_corr = float(np.max(corrs))
    if best_corr < F0_VOICED_CORR_MIN:
        return None
    # Prefer the first strong local peak (>= 0.92 * best_corr) to avoid octave halving.
    peak_thr = max(F0_VOICED_CORR_MIN, 0.92 * best_corr)
    chosen_idx = int(np.argmax(corrs))
    for i in range(1, corrs.size - 1):
        if corrs[i] >= peak_thr and corrs[i] >= corrs[i - 1] and corrs[i] >= corrs[i + 1]:
            chosen_idx = i
            break
    best_lag = float(lag_min + chosen_idx)
    if 0 < chosen_idx < corrs.size - 1:
        y0 = float(corrs[chosen_idx - 1])
        y1 = float(corrs[chosen_idx])
        y2 = float(corrs[chosen_idx + 1])
        denom_p = y0 - 2.0 * y1 + y2
        if abs(denom_p) > 1e-12:
            best_lag += max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom_p))
    return float(sr) / best_lag


def compute_seam_f0_jump_semitones(
    pcm_24k: np.ndarray, seam_frames: list[int], hop_length: int = HOP_LENGTH
) -> dict[str, Any]:
    """Compute |delta F0| in semitones across voiced seams (median, p95, counts)."""
    if pcm_24k.ndim != 1 or pcm_24k.size == 0 or not np.all(np.isfinite(pcm_24k)):
        raise BenchError("invalid PCM for F0 seam calculation")
    win_len = 1024
    jumps: list[float] = []
    unvoiced = 0
    for s in seam_frames:
        center = s * hop_length
        pre_start = max(0, center - win_len)
        pre_end = min(pcm_24k.size, center)
        post_start = max(0, center)
        post_end = min(pcm_24k.size, center + win_len)
        f0_pre = estimate_f0_hz(pcm_24k[pre_start:pre_end]) if (pre_end - pre_start) >= 512 else None
        f0_post = (
            estimate_f0_hz(pcm_24k[post_start:post_end]) if (post_end - post_start) >= 512 else None
        )
        if f0_pre is None or f0_post is None:
            unvoiced += 1
            continue
        semitones = abs(12.0 * math.log2(f0_post / f0_pre))
        jumps.append(float(semitones))

    if not jumps:
        return {
            "median_st": None,
            "p95_st": None,
            "voiced_seams": 0,
            "unvoiced_seams": unvoiced,
        }
    arr = np.asarray(jumps, dtype=np.float64)
    return {
        "median_st": float(np.median(arr)),
        "p95_st": float(np.percentile(arr, 95.0)),
        "voiced_seams": int(arr.size),
        "unvoiced_seams": unvoiced,
    }


def linear_time_warp_pcm(pcm: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly time-warp finite 1D PCM array to exact target_len samples."""
    arr = np.asarray(pcm, dtype=np.float64)
    if target_len <= 0 or arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise BenchError("linear_time_warp_pcm requires finite 1D PCM and positive target_len")
    if arr.size == target_len:
        return arr.copy()
    src_x = np.linspace(0.0, 1.0, arr.size, dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, target_len, dtype=np.float64)
    return np.interp(dst_x, src_x, arr)


def align_ref_to_vocos_len(
    ref_pcm: np.ndarray, cand_pcm: np.ndarray, max_hop_tolerance: int = HOP_LENGTH
) -> tuple[np.ndarray, np.ndarray, int]:
    """Align reference and Vocos PCM lengths within 1 hop STFT boundary tolerance (B2).

    Trims the longer signal to `min(ref_len, cand_len)` without injecting zero padding
    when `abs(cand_len - ref_len) <= max_hop_tolerance`. Larger differences are left
    untouched so true duration mismatches fail closed in `equal_only` mode.
    """
    ref_arr = np.asarray(ref_pcm, dtype=np.float64)
    cand_arr = np.asarray(cand_pcm, dtype=np.float64)
    delta = int(cand_arr.size - ref_arr.size)
    if delta == 0 or abs(delta) > max_hop_tolerance:
        return ref_arr, cand_arr, 0
    n = min(ref_arr.size, cand_arr.size)
    return ref_arr[:n].copy(), cand_arr[:n].copy(), delta


def downsample_24k_to_16k_bandlimited(pcm_24k: np.ndarray) -> np.ndarray:
    """Anti-aliased FFT band-limited resampling from 24 kHz to 16 kHz (ratio 2/3)."""
    arr = np.asarray(pcm_24k, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise BenchError("downsample_24k_to_16k_bandlimited requires finite 1D PCM")
    n_out = max(1, int(round(arr.size * 16000.0 / float(SAMPLE_RATE_HZ))))
    spec = np.fft.rfft(arr)
    n_keep = n_out // 2 + 1
    out_spec = np.zeros(n_keep, dtype=np.complex128)
    copy_bins = min(spec.size, n_keep)
    out_spec[:copy_bins] = spec[:copy_bins]
    if n_out % 2 == 0 and n_keep - 1 < spec.size:
        out_spec[-1] = out_spec[-1].real
    out = np.fft.irfft(out_spec, n=n_out) * (float(n_out) / float(arr.size))
    return out


def compute_lsd_db(ref_pcm: np.ndarray, cand_pcm: np.ndarray) -> float:
    """Compute Log-Spectral Distance (dB) between two 24 kHz signals."""
    if ref_pcm.ndim != 1 or cand_pcm.ndim != 1 or ref_pcm.size == 0 or cand_pcm.size == 0:
        raise BenchError("compute_lsd_db requires non-empty 1D signals")
    if not np.all(np.isfinite(ref_pcm)) or not np.all(np.isfinite(cand_pcm)):
        raise BenchError("compute_lsd_db requires finite signals")
    cand_aligned = (
        linear_time_warp_pcm(cand_pcm, ref_pcm.size)
        if ref_pcm.size != cand_pcm.size
        else cand_pcm
    )
    ref_mel = compute_mel100(ref_pcm)
    cand_mel = compute_mel100(cand_aligned)
    n = min(ref_mel.shape[0], cand_mel.shape[0])
    scale_db = 20.0 / math.log(10.0)
    diff_db = (ref_mel[:n] - cand_mel[:n]) * scale_db
    frame_rms_db = np.sqrt(np.mean(diff_db * diff_db, axis=1))
    return float(np.mean(frame_rms_db))


_MEL_HZ = 700.0 * (10.0 ** (np.linspace(0.0, 2595.0 * np.log10(1.0 + SAMPLE_RATE_HZ / 1400.0), MEL_BINS + 2)[1:-1] / 2595.0) - 1.0)
_MEL_0_8K, _MEL_8_12K = _MEL_HZ < 8000.0, _MEL_HZ >= 8000.0


def compute_lsd_band_diagnostics(ref_pcm: np.ndarray, cand_pcm: np.ndarray, active_rms_floor: float = 1e-3) -> dict[str, float | int]:
    """Per-band (0-8 vs 8-12 kHz) and centered-mask active-frame LSD telemetry."""
    if ref_pcm.ndim != 1 or cand_pcm.ndim != 1 or not ref_pcm.size or not cand_pcm.size:
        raise BenchError("compute_lsd_band_diagnostics requires non-empty 1D signals")
    if not (np.all(np.isfinite(ref_pcm)) and np.all(np.isfinite(cand_pcm))):
        raise BenchError("compute_lsd_band_diagnostics requires finite signals")
    cand = linear_time_warp_pcm(cand_pcm, ref_pcm.size) if ref_pcm.size != cand_pcm.size else cand_pcm
    rm, cm = compute_mel100(ref_pcm), compute_mel100(cand)
    n = min(rm.shape[0], cm.shape[0])
    d2 = ((rm[:n] - cm[:n]) * (20.0 / math.log(10.0))) ** 2
    full = np.sqrt(np.mean(d2, axis=1))
    nfft = int(_VLB1.N_FFT)
    rp = np.pad(ref_pcm, (nfft // 2, nfft // 2), mode="reflect")
    am = np.array([
        (s := rp[i * HOP_LENGTH : i * HOP_LENGTH + nfft]).size > 0 and float(np.sqrt(np.mean(s * s))) >= active_rms_floor
        for i in range(n)], dtype=bool)
    return {"lsd_full_db": float(np.mean(full)), "lsd_0_8k_db": float(np.mean(np.sqrt(np.mean(d2[:, _MEL_0_8K], axis=1)))),
        "lsd_8_12k_db": float(np.mean(np.sqrt(np.mean(d2[:, _MEL_8_12K], axis=1)))),
        "lsd_active_db": float(np.mean(full[am])) if np.any(am) else float(np.mean(full)),
        "active_frames": int(np.sum(am)), "total_frames": int(n)}


def _default_pesq_wb(ref_24k: np.ndarray, cand_24k: np.ndarray) -> float | None:
    """Optional PESQ-WB (16 kHz) via external pesq package; returns None if unavailable."""
    try:
        import pesq as pesq_mod  # type: ignore[import-not-found]
    except ImportError:
        return None
    ref_16k = downsample_24k_to_16k_bandlimited(ref_24k).astype(np.float32)
    cand_16k = downsample_24k_to_16k_bandlimited(cand_24k).astype(np.float32)
    try:
        return float(pesq_mod.pesq(16000, ref_16k, cand_16k, "wb"))
    except Exception as exc:
        raise BenchError(f"PESQ-WB failed: {exc}") from exc


def evaluate_pesq_wb_guarded(
    ref_pcm: np.ndarray,
    cand_pcm: np.ndarray,
    align_mode: str = "equal_only",
    pesq_fn: Callable[[np.ndarray, np.ndarray], float | None] | None = None,
) -> dict[str, Any]:
    """Entry 096 guarded PESQ-WB evaluation enforcing equal-length signals."""
    if align_mode not in PESQ_ALIGN_MODES:
        raise BenchError(f"unsupported pesq_align mode: {align_mode}")
    ref_arr = np.asarray(ref_pcm, dtype=np.float64)
    cand_arr = np.asarray(cand_pcm, dtype=np.float64)
    if (
        ref_arr.ndim != 1
        or cand_arr.ndim != 1
        or ref_arr.size == 0
        or cand_arr.size == 0
        or not np.all(np.isfinite(ref_arr))
        or not np.all(np.isfinite(cand_arr))
    ):
        raise BenchError("evaluate_pesq_wb_guarded requires non-empty finite 1D PCM")

    dur_diff_ms = abs(cand_arr.size - ref_arr.size) * 1000.0 / float(SAMPLE_RATE_HZ)
    dur_ratio = float(cand_arr.size) / float(ref_arr.size)
    equal_len = ref_arr.size == cand_arr.size

    if not equal_len and align_mode == "equal_only":
        return {
            "pesq_wb": None,
            "pesq_status": "skipped_duration_mismatch",
            "pesq_aligned": False,
            "duration_ratio": dur_ratio,
            "duration_diff_ms": dur_diff_ms,
        }

    eval_cand = cand_arr if equal_len else linear_time_warp_pcm(cand_arr, ref_arr.size)
    fn = pesq_fn if pesq_fn is not None else _default_pesq_wb
    score = fn(ref_arr, eval_cand)
    if score is None:
        return {
            "pesq_wb": None,
            "pesq_status": "pesq_unavailable",
            "pesq_aligned": not equal_len,
            "duration_ratio": dur_ratio,
            "duration_diff_ms": dur_diff_ms,
        }
    if not math.isfinite(score):
        raise BenchError("non-finite PESQ-WB score returned")
    return {
        "pesq_wb": float(score),
        "pesq_status": "ok_aligned" if not equal_len else "ok_equal",
        "pesq_aligned": not equal_len,
        "duration_ratio": dur_ratio,
        "duration_diff_ms": dur_diff_ms,
    }


def _chk01(name: str, v: float | None) -> None:
    if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not (0.0 <= float(v) <= 1.0)):
        raise BenchError(f"invalid {name}={v} in classify_experiment_b")


def classify_experiment_b_detail(
    r_mel: float, df0_median_st: float | None, lsd_db: float, pesq_wb: float | None, *, is_whole_ref: bool = False,
    whole_ref_intelligibility: float | None = None, direct_splice_intelligibility: float | None = None,
    vocos_splice_intelligibility: float | None = None, require_intelligibility: bool = False,
) -> dict[str, Any]:
    """Classify Experiment B v2 with explicit kill attribution (fail-closed on NaN/Inf)."""
    res = lambda v, a=None, r=None: {"verdict": v, "kill_attribution": a, "kill_reason": r}
    if not (math.isfinite(r_mel) and math.isfinite(lsd_db)) or any(
        x is not None and not math.isfinite(x) for x in (df0_median_st, pesq_wb)
    ):
        raise BenchError("non-finite metric in classify_experiment_b")
    for k, v in (("whole_ref", whole_ref_intelligibility), ("direct_splice", direct_splice_intelligibility),
                 ("vocos_splice", vocos_splice_intelligibility)):
        _chk01(k + "_intelligibility", v)
    if whole_ref_intelligibility is not None and float(whole_ref_intelligibility) < MIN_ASR_MEASURER_WHOLE_REF_INTELLIGIBILITY:
        return res("INVALID", None, "asr_measurer_whole_ref_below_90pct")
    vk = (["r_mel_exceeded"] if r_mel > KILL_R_MEL_MIN else []) + (
        ["df0_seam_exceeded"] if df0_median_st is not None and df0_median_st > KILL_DF0_SEMITONES_MIN else []) + (
        ["pesq_wb_below_kill"] if pesq_wb is not None and pesq_wb < KILL_PESQ_WB_MAX else [])
    if (not is_whole_ref and direct_splice_intelligibility is not None
            and float(direct_splice_intelligibility) < KILL_DIRECT_SPLICE_INTELLIGIBILITY_MIN):
        t = "direct_splice_intelligibility_below_80pct"
        return res("KILL", "splice_method_and_vocos", t + "+" + "+".join(vk)) if vk else res("KILL", "splice_method", t)
    if vk:
        return res("KILL", "vocos", "+".join(vk))
    if pesq_wb is None or df0_median_st is None:
        return res("INCOMPLETE")
    pmin, lmax = (PASS_WHOLE_REF_PESQ_WB_MIN, PASS_WHOLE_REF_LSD_DB_MAX) if is_whole_ref else (PASS_PESQ_WB_MIN, PASS_LSD_DB_MAX)
    iv = (whole_ref_intelligibility, direct_splice_intelligibility, vocos_splice_intelligibility)
    if not is_whole_ref and (require_intelligibility or any(v is not None for v in iv)) and not all(v is not None for v in iv):
        return res("INCOMPLETE")
    if not (pesq_wb >= pmin and lsd_db <= lmax and r_mel <= PASS_R_MEL_MAX and df0_median_st <= PASS_DF0_SEMITONES_MAX):
        return res("PARTIAL")
    if not is_whole_ref and all(v is not None for v in iv):
        wr, vs = float(whole_ref_intelligibility), float(vocos_splice_intelligibility)  # type: ignore[arg-type]
        ok = vs >= PASS_INTELLIGIBILITY_MIN and (wr - vs) * 100.0 <= PASS_INTELLIGIBILITY_MAX_DROP_PP + 1e-9
        return res("PASS" if ok else "PARTIAL")
    return res("PASS")


def classify_experiment_b(*args: Any, **kwargs: Any) -> str:
    """Classify Experiment B v2 result strictly by pre-registered criteria."""
    return str(classify_experiment_b_detail(*args, **kwargs)["verdict"])


def _resolve_manifest_wav(base_dir: Path, wav_rel: Any, slot_id: int) -> Path:
    try:
        return Path(_VLB1.resolve_safe_wav_path(base_dir, wav_rel, slot_id))
    except _VLB1.BuildError as exc:
        raise BenchError(str(exc)) from exc


def parse_manifest(manifest_path: Path, min_words: int = MIN_WORDS) -> list[WordSpec]:
    """Parse and strictly validate Experiment B JSON manifest (including B1 donor-seam check)."""
    try:
        data = _VLB1.load_strict_json(manifest_path)
    except (_VLB1.BuildError, OSError, ValueError) as exc:
        raise BenchError(f"failed to load manifest {manifest_path}: {exc}") from exc

    if not isinstance(data, dict) or "words" not in data or not isinstance(data["words"], list):
        raise BenchError("manifest must be a JSON object with a 'words' list")
    words_raw = data["words"]
    if len(words_raw) < min_words:
        raise BenchError(f"manifest has {len(words_raw)} words, requires >= {min_words}")

    base_dir = manifest_path.resolve().parent
    seen_ids: set[str] = set()
    specs: list[WordSpec] = []
    for idx, item in enumerate(words_raw):
        if not isinstance(item, dict):
            raise BenchError(f"words[{idx}] must be an object")
        wid = item.get("word_id")
        ref_rel = item.get("ref_wav")
        units_raw = item.get("units")
        if (
            not isinstance(wid, str)
            or wid in (".", "..")
            or WORD_ID_RE.fullmatch(wid) is None
            or wid in seen_ids
        ):
            raise BenchError(f"invalid or duplicate word_id at words[{idx}]")
        if not isinstance(ref_rel, str) or not ref_rel.strip():
            raise BenchError(f"missing ref_wav for word '{wid}'")
        if not isinstance(units_raw, list) or len(units_raw) < 2:
            raise BenchError(f"word '{wid}' must define >= 2 mel units for concatenation")
        seen_ids.add(wid)

        ref_wav = _resolve_manifest_wav(base_dir, ref_rel, idx)
        units: list[UnitSpec] = []
        for uidx, u in enumerate(units_raw):
            if not isinstance(u, dict):
                raise BenchError(f"word '{wid}' unit[{uidx}] must be an object")
            src_rel = u.get("source_wav", ref_rel)
            s_f = u.get("start_frame")
            e_f = u.get("end_frame")
            if (
                not isinstance(src_rel, str)
                or isinstance(s_f, bool)
                or isinstance(e_f, bool)
                or not isinstance(s_f, int)
                or not isinstance(e_f, int)
                or s_f < 0
                or e_f <= s_f
            ):
                raise BenchError(f"invalid unit bounds at word '{wid}' unit[{uidx}]")
            resolved_src = _resolve_manifest_wav(base_dir, src_rel, idx)
            # B1: derive donor flag strictly from resolved path, never trusting JSON boolean.
            units.append(
                UnitSpec(
                    source_wav=resolved_src,
                    start_frame=s_f,
                    end_frame=e_f,
                    is_donor=(resolved_src.resolve() != ref_wav.resolve()),
                )
            )

        # B1: require >= 1 cross-file seam per word verified by resolved source_wav path.
        cross_file_seams = sum(
            1
            for i in range(1, len(units))
            if units[i - 1].source_wav.resolve() != units[i].source_wav.resolve()
        )
        if cross_file_seams == 0:
            raise BenchError(
                f"word '{wid}' has no cross-file donor seam (verified by resolved source_wav)"
            )
        raw_ru = item.get("word_ru")
        if raw_ru is not None and (not isinstance(raw_ru, str) or not raw_ru.strip()):
            raise BenchError(f"invalid word_ru for word '{wid}'")
        specs.append(WordSpec(word_id=wid, ref_wav=ref_wav, units=tuple(units),
                              word_ru=raw_ru.strip() if isinstance(raw_ru, str) else None))
    return specs


def _require_distinct_measurements(words: list[WordSpec]) -> None:
    """Compare recordings by their PCM so that no measurement counts twice.

    Every word needs its own reference and its own donor seams, and a copy of a recording is not a donor.
    """
    pcm_sha: dict[Path, str] = {}

    def _sha(path: Path) -> str:
        if path not in pcm_sha:
            pcm_sha[path] = hashlib.sha256(read_wav_24k_mono(path).tobytes()).hexdigest()
        return pcm_sha[path]

    ref_owner: dict[str, str] = {}
    seam_owner: dict[tuple[str, int, str, int], str] = {}
    for w in words:
        owner = ref_owner.setdefault(_sha(w.ref_wav), w.word_id)
        if owner != w.word_id:
            raise BenchError(f"words '{owner}' and '{w.word_id}' use the same reference recording")
        for prev, curr in zip(w.units, w.units[1:]):
            if prev.source_wav.resolve() == curr.source_wav.resolve():
                continue
            if _sha(prev.source_wav) == _sha(curr.source_wav):
                raise BenchError(
                    f"word '{w.word_id}': {curr.source_wav.name} is a copy of {prev.source_wav.name}, not a donor"
                )
            seam = (_sha(prev.source_wav), prev.end_frame, _sha(curr.source_wav), curr.start_frame)
            if seam_owner.get(seam) == w.word_id:
                raise BenchError(f"word '{w.word_id}' repeats one donor seam")
            if seam in seam_owner:
                raise BenchError(f"words '{seam_owner[seam]}' and '{w.word_id}' use the same donor seam")
            seam_owner[seam] = w.word_id


require_distinct_measurements = _require_distinct_measurements

def _extract_unit_mels_and_halos(
    w: WordSpec,
    overlap_frames: int,
    get_wav_and_mel: Callable[[Path], tuple[np.ndarray, np.ndarray]],
) -> tuple[list[np.ndarray], list[tuple[np.ndarray | None, np.ndarray | None]]]:
    """Slice core unit mels and exact boundary halo frames for duration-preserving xfade."""
    left_half = overlap_frames // 2
    right_half = overlap_frames - left_half
    unit_mels: list[np.ndarray] = []
    unit_halos: list[tuple[np.ndarray | None, np.ndarray | None]] = []
    n_units = len(w.units)
    for idx, u in enumerate(w.units):
        _, src_mel = get_wav_and_mel(u.source_wav)
        if u.end_frame > src_mel.shape[0]:
            raise BenchError(
                f"unit end_frame {u.end_frame} exceeds mel length {src_mel.shape[0]} "
                f"for {u.source_wav}"
            )
        unit_mels.append(src_mel[u.start_frame : u.end_frame])
        if overlap_frames == 0:
            unit_halos.append((None, None))
            continue

        left_halo: np.ndarray | None = None
        right_halo: np.ndarray | None = None
        if idx > 0 and left_half > 0:
            if u.start_frame < left_half:
                raise BenchError(
                    f"word '{w.word_id}' unit[{idx}] start_frame={u.start_frame} lacks "
                    f"{left_half} left halo frames for overlap={overlap_frames}"
                )
            left_halo = src_mel[u.start_frame - left_half : u.start_frame]
        if idx < (n_units - 1) and right_half > 0:
            if (u.end_frame + right_half) > src_mel.shape[0]:
                raise BenchError(
                    f"word '{w.word_id}' unit[{idx}] end_frame={u.end_frame} lacks "
                    f"{right_half} right halo frames (mel len {src_mel.shape[0]}) "
                    f"for overlap={overlap_frames}"
                )
            right_halo = src_mel[u.end_frame : u.end_frame + right_half]
        unit_halos.append((left_halo, right_halo))
    return unit_mels, unit_halos


def _word_supports_xfade4(word: WordSpec, get_wav_and_mel: Callable[[Path], tuple[np.ndarray, np.ndarray]]) -> bool:
    """True when every seam of the word has 2 halo frames and every unit is long enough for a 4-frame cross-fade."""
    half, last = XFADE4_MIN_HALO_FRAMES, len(word.units) - 1
    for idx, u in enumerate(word.units):
        sides = (1 if idx > 0 else 0) + (1 if idx < last else 0)
        if u.end_frame - u.start_frame < half * sides:
            return False
        if idx > 0 and u.start_frame < half:
            return False
        if idx < last and u.end_frame + half > get_wav_and_mel(u.source_wav)[1].shape[0]:
            return False
    return True


def evaluate_xfade4_diagnostic(
    words: Sequence[WordSpec],
    vocoder_fn: Callable[[np.ndarray], np.ndarray],
    get_wav_and_mel: Callable[[Path], tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Informational xfade_4 numbers; no verdict reads them and no failure here stops the benchmark."""
    lsds: list[float] = []
    r_mels: list[float] = []
    skipped: list[str] = []
    failed: dict[str, str] = {}
    for w in words:
        if not _word_supports_xfade4(w, get_wav_and_mel):
            skipped.append(w.word_id)
            continue
        ref_pcm, ref_mel = get_wav_and_mel(w.ref_wav)
        try:
            unit_mels, halos = _extract_unit_mels_and_halos(w, XFADE4_OVERLAP_FRAMES, get_wav_and_mel)
            mel_in, seams = concatenate_mel_units(unit_mels, overlap_frames=XFADE4_OVERLAP_FRAMES, halos=halos)
            donor_seams = [
                s for s, a, b in zip(seams, w.units, w.units[1:]) if a.source_wav.resolve() != b.source_wav.resolve()
            ]
            r_mel = compute_r_mel(mel_in, donor_seams, all_seam_indices=seams)
            cand_pcm = np.asarray(vocoder_fn(mel_in), dtype=np.float64)
            tolerance = HOP_LENGTH if mel_in.shape[0] == ref_mel.shape[0] else 0
            ref_eval, cand_eval, _ = align_ref_to_vocos_len(ref_pcm, cand_pcm, tolerance)
            lsd = float(compute_lsd_band_diagnostics(ref_eval, cand_eval)["lsd_active_db"])
        except (ValueError, RuntimeError) as exc:
            failed[w.word_id] = str(exc)
            continue
        lsds.append(lsd)
        r_mels.append(r_mel)
    if lsds:
        status = "OK" if len(lsds) == len(words) else "PARTIAL"
    else:
        status = "FAILED" if failed else "SKIPPED_INSUFFICIENT_HALO"
    return {
        "informational_only": True,
        "status": status,
        "lsd_db": float(np.median(lsds)) if lsds else None,
        "r_mel_donor_median": float(np.median(r_mels)) if r_mels else None,
        "evaluated_words": len(lsds),
        "skipped_insufficient_halo_words": skipped,
        "failed_words": failed,
    }


def build_direct_splice_oracle_pcm(word: WordSpec, get_wav_and_mel: Callable[[Path], tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Raw 24 kHz PCM direct-splice oracle without vocoder."""
    slices: list[np.ndarray] = []
    for idx, u in enumerate(word.units):
        pcm, mel = get_wav_and_mel(u.source_wav)
        if u.start_frame < 0 or u.end_frame <= u.start_frame or u.end_frame > mel.shape[0]:
            raise BenchError(f"word '{word.word_id}' unit #{idx} end_frame {u.end_frame} exceeds mel length {mel.shape[0]}")
        s0, s1 = min(int(u.start_frame) * HOP_LENGTH, pcm.size), min(int(u.end_frame) * HOP_LENGTH, pcm.size)
        if s1 <= s0:
            raise BenchError(f"word '{word.word_id}' unit #{idx} empty PCM slice [{s0}, {s1})")
        slices.append(pcm[s0:s1])
    if not slices:
        raise BenchError(f"word '{word.word_id}' has no units for direct_splice oracle")
    return np.concatenate(slices).astype(np.float64, copy=False)


def _compute_oracle_delta_for_word(ref_pcm: np.ndarray, oracle_pcm: np.ndarray, cand_pcm: np.ndarray, lsd_db: float,
    pesq_info: dict[str, Any], oracle_lsd_db: float, oracle_pesq_info: dict[str, Any], pesq_align_mode: str,
    pesq_fn: Callable[[np.ndarray, np.ndarray], float | None] | None) -> dict[str, Any]:
    tol = HOP_LENGTH if abs(cand_pcm.size - oracle_pcm.size) <= HOP_LENGTH else 0
    oe, ce, od = align_ref_to_vocos_len(oracle_pcm, cand_pcm, tol)
    cp, op = pesq_info.get("pesq_wb"), oracle_pesq_info.get("pesq_wb")
    return {"oracle_len_samples": int(oracle_pcm.size), "oracle_vs_cand_len_delta_samples": int(od),
        "oracle_lsd_db": float(oracle_lsd_db), "oracle_pesq": oracle_pesq_info,
        "delta_lsd_db_vs_oracle": float(lsd_db) - float(oracle_lsd_db),
        "delta_pesq_wb_vs_oracle": (float(cp) - float(op)) if (cp is not None and op is not None) else None,
        "lsd_db_to_oracle": float(compute_lsd_band_diagnostics(oe, ce)["lsd_active_db"]),
        "pesq_to_oracle": evaluate_pesq_wb_guarded(oe, ce, align_mode=pesq_align_mode, pesq_fn=pesq_fn),
        "ref_len_orig": int(ref_pcm.size)}


def _summarize_oracle_deltas(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ods, n = [r["oracle_delta"] for r in rows], len(rows)
    op = [float(o["oracle_pesq"]["pesq_wb"]) for o in ods if o["oracle_pesq"]["pesq_wb"] is not None]
    dp = [float(o["delta_pesq_wb_vs_oracle"]) for o in ods if o["delta_pesq_wb_vs_oracle"] is not None]
    tp = [float(o["pesq_to_oracle"]["pesq_wb"]) for o in ods if o["pesq_to_oracle"]["pesq_wb"] is not None]
    sk = sum(o["pesq_to_oracle"]["pesq_status"] == "skipped_duration_mismatch" for o in ods)
    ua = sum(o["pesq_to_oracle"]["pesq_status"] == "pesq_unavailable" for o in ods)
    m = lambda xs: float(np.mean(xs)) if xs else None
    return {"oracle_lsd_db_median": float(np.median([o["oracle_lsd_db"] for o in ods])),
        "oracle_pesq_wb_mean": m(op) if len(op) == n else None, "oracle_pesq_wb_mean_partial": m(op),
        "oracle_pesq_evaluated_words": len(op), "delta_lsd_db_median": float(np.median([o["delta_lsd_db_vs_oracle"] for o in ods])),
        "delta_pesq_wb_mean": m(dp) if len(dp) == n else None, "delta_pesq_wb_mean_partial": m(dp),
        "delta_pesq_evaluated_words": len(dp), "lsd_db_to_oracle_median": float(np.median([o["lsd_db_to_oracle"] for o in ods])),
        "pesq_wb_to_oracle_mean": m(tp) if (len(tp) == n and not sk and not ua) else None,
        "pesq_wb_to_oracle_mean_partial": m(tp), "to_oracle_pesq_evaluated_words": len(tp),
        "to_oracle_pesq_skipped_duration_mismatch": sk, "to_oracle_pesq_unavailable_words": ua}


def _normalize_ru_word(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", "", text.strip().casefold().replace("\u0451", "\u0435")).split())


def _validate_intelligibility_payload(
    payload: dict[str, Any] | None, words: Sequence[WordSpec] | None = None,
) -> tuple[str | None, str | None, float | None, float | None, dict[str, float | None]]:
    empty: dict[str, float | None] = {m: None for m in ("hard_concat", "xfade_2")}
    if payload is None:
        return None, None, None, None, empty
    if not isinstance(payload, dict):
        raise BenchError("intelligibility_scores must be a JSON object")
    if any(k in payload for k in ("whole_ref", "direct_splice", "vocos_splice")):
        raise BenchError("pre-computed intelligibility scores are forbidden; supply per-word 'asr_responses'")
    model, sha, resps = payload.get("asr_measurer_model"), payload.get("asr_measurer_sha256"), payload.get("asr_responses")
    if not isinstance(model, str) or not model.strip():
        raise BenchError("intelligibility_scores requires non-empty 'asr_measurer_model'")
    if not isinstance(sha, str) or SHA256_HEX_RE.fullmatch(sha) is None:
        raise BenchError("intelligibility_scores requires 64-hex lowercase 'asr_measurer_sha256'")
    if not isinstance(resps, dict) or not words:
        raise BenchError("intelligibility_scores requires per-word 'asr_responses' and manifest words")
    exp = {w.word_id: _normalize_ru_word(w.word_ru or "") for w in words}
    if any(not v for v in exp.values()):
        raise BenchError("every manifest word requires non-empty Cyrillic 'word_ru' for ASR intelligibility")
    wids, sc = set(exp), {}
    for m in ASR_RESPONSE_MODES:
        mr = resps.get(m)
        if not isinstance(mr, dict) or set(mr) != wids or any(not isinstance(mr[k], str) for k in wids):
            raise BenchError(f"asr_responses['{m}'] must map exact manifest word_id set to string transcripts")
        sc[m] = sum(_normalize_ru_word(mr[k]) == v for k, v in exp.items()) / float(len(wids))
    return model.strip(), sha, sc["whole_ref"], sc["direct_splice"], {m: sc[m] for m in empty}


def _validate_dnsmos_nisqa_payload(payload: dict[str, Any] | None) -> dict[str, dict[str, float | None]]:
    keys = ("dnsmos_ovrl_mean", "dnsmos_sig_mean", "dnsmos_bak_mean", "nisqa_mos_mean")
    out: dict[str, dict[str, float | None]] = {m: {k: None for k in keys} for m in CONCAT_MODES}
    if payload is None:
        return out
    if not isinstance(payload, dict):
        raise BenchError("dnsmos_nisqa_scores must be a JSON object")
    for m in CONCAT_MODES:
        e = payload.get(m)
        if e is None:
            continue
        if not isinstance(e, dict):
            raise BenchError(f"dnsmos_nisqa_scores['{m}'] must be an object")
        for k in keys:
            v = e.get(k)
            if v is not None:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    raise BenchError(f"non-finite dnsmos_nisqa_scores['{m}']['{k}']")
                out[m][k] = float(v)
    return out


def _coerce_ctc_logits_2d(raw: Any) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
            raise BenchError(f"CTC logits ndarray must be numeric (non-bool), got dtype={raw.dtype}")
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (ValueError, TypeError) as exc:
            raise BenchError(f"CTC logits conversion failed: {exc}") from exc
    elif isinstance(raw, (list, tuple)):
        if not raw:
            raise BenchError("CTC logits must be non-empty 2D sequence")
        row_len: int | None = None
        rows: list[list[float]] = []
        for row in raw:
            if not isinstance(row, (list, tuple)) or not row:
                raise BenchError("CTC logits rows must be non-empty numeric lists")
            if row_len is None:
                row_len = len(row)
            elif len(row) != row_len:
                raise BenchError("CTC logits matrix is ragged")
            parsed_row: list[float] = []
            for v in row:
                if isinstance(v, bool) or not isinstance(v, (int, float, np.number)):
                    raise BenchError("CTC logits entries must be finite non-bool numbers")
                parsed_row.append(float(v))
            rows.append(parsed_row)
        arr = np.asarray(rows, dtype=np.float64)
    else:
        raise BenchError(f"CTC logits must be 2D array/list, got {type(raw).__name__}")
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 2:
        raise BenchError(f"CTC logits must be 2D with T>=1, V>=2, got shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise BenchError("CTC logits contain non-finite values")
    return arr


def ctc_log_softmax(logits: np.ndarray) -> np.ndarray:
    arr = _coerce_ctc_logits_2d(logits)
    row_max = np.max(arr, axis=1, keepdims=True)
    shifted = arr - row_max
    lse = row_max + np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    lp = arr - lse
    if not np.all(np.isfinite(lp)):
        raise BenchError("CTC log-softmax produced non-finite values")
    return lp


def _build_ctc_vocab_map(vocab: Sequence[str], blank_id: int, num_classes: int) -> dict[str, int]:
    if not isinstance(vocab, (list, tuple)) or len(vocab) == 0:
        raise BenchError("CTC vocab must be a non-empty list of strings")
    if len(vocab) != num_classes:
        raise BenchError(f"CTC vocab size {len(vocab)} != logits V={num_classes}")
    if isinstance(blank_id, bool) or not isinstance(blank_id, int) or not (0 <= blank_id < num_classes):
        raise BenchError(f"invalid CTC blank_id={blank_id!r} for V={num_classes}")
    token_to_id: dict[str, int] = {}
    for idx, tok in enumerate(vocab):
        if not isinstance(tok, str):
            raise BenchError(f"CTC vocab[{idx}] must be a string")
        if idx == blank_id:
            continue
        key = tok.strip().lower()
        if not key:
            continue
        if key in token_to_id:
            raise BenchError(f"duplicate normalized CTC vocab token: {key!r}")
        token_to_id[key] = idx
    if not token_to_id:
        raise BenchError("CTC vocab has no non-blank tokens")
    return token_to_id


def _tokenize_ctc_word(word: str, token_to_id: dict[str, int]) -> tuple[int, ...]:
    norm = _normalize_ru_word(word)
    if not norm:
        raise BenchError(f"empty normalized CTC word from {word!r}")
    ids: list[int] = []
    for ch in norm:
        if ch not in token_to_id:
            raise BenchError(f"CTC OOV character U+{ord(ch):04X} in word")
        ids.append(token_to_id[ch])
    return tuple(ids)


def ctc_forward_log_likelihood(log_probs: np.ndarray, target_ids: Sequence[int], blank_id: int) -> float:
    """Exact CTC forward algorithm in log-space with blank and repeated-symbol handling."""
    lp = _coerce_ctc_logits_2d(log_probs)
    n_frames, n_classes = lp.shape
    if isinstance(blank_id, bool) or not isinstance(blank_id, int) or not (0 <= blank_id < n_classes):
        raise BenchError(f"invalid CTC blank_id={blank_id!r}")
    if len(target_ids) == 0:
        raise BenchError("CTC target_ids must be non-empty")
    if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in target_ids):
        raise BenchError("CTC target_ids must contain integers")
    t_ids = tuple(int(x) for x in target_ids)
    for tid in t_ids:
        if tid == blank_id or not (0 <= tid < n_classes):
            raise BenchError(f"invalid CTC target token id={tid}")
    repeats = sum(1 for i in range(1, len(t_ids)) if t_ids[i] == t_ids[i - 1])
    if n_frames < len(t_ids) + repeats:
        return -math.inf
    ext = np.full(2 * len(t_ids) + 1, blank_id, dtype=np.int64)
    ext[1::2] = t_ids
    s_len = int(ext.size)
    skip_mask = np.zeros(s_len, dtype=bool)
    skip_mask[2:] = (ext[2:] != blank_id) & (ext[2:] != ext[:-2])
    alpha = np.full(s_len, -np.inf, dtype=np.float64)
    alpha[0] = lp[0, ext[0]]
    alpha[1] = lp[0, ext[1]]
    for t in range(1, n_frames):
        stay = alpha
        step1 = np.full(s_len, -np.inf, dtype=np.float64)
        step1[1:] = alpha[:-1]
        step2 = np.full(s_len, -np.inf, dtype=np.float64)
        step2[skip_mask] = alpha[:-2][skip_mask[2:]]
        alpha = np.logaddexp(np.logaddexp(stay, step1), step2) + lp[t, ext]
    return float(np.logaddexp(alpha[s_len - 1], alpha[s_len - 2]))


def ctc_forced_choice_utterance(
    logits: np.ndarray,
    candidates: Sequence[str],
    token_to_id: dict[str, int],
    blank_id: int,
    score_mode: str = "raw",
    expected_num_classes: int | None = None,
) -> dict[str, Any]:
    if score_mode not in CTC_SCORE_MODES:
        raise BenchError(f"unsupported CTC score_mode={score_mode!r}")
    if not isinstance(candidates, (list, tuple)) or len(candidates) < 2:
        raise BenchError("CTC candidate dictionary must contain >=2 entries")
    norm_cands: list[str] = []
    seen: set[str] = set()
    for raw in candidates:
        if not isinstance(raw, str):
            raise BenchError("CTC candidate dictionary entries must be strings")
        nw = _normalize_ru_word(raw)
        if not nw or nw in seen:
            raise BenchError("CTC candidate dictionary has empty or duplicate normalized word")
        seen.add(nw)
        norm_cands.append(nw)
    lp = ctc_log_softmax(logits)
    if expected_num_classes is not None and lp.shape[1] != expected_num_classes:
        raise BenchError(f"CTC logits V={lp.shape[1]} != vocab size {expected_num_classes}")
    if "\u0435" in token_to_id and "\u0451" in token_to_id:
        id_e = token_to_id["\u0435"]
        id_yo = token_to_id["\u0451"]
        if 0 <= id_e < lp.shape[1] and 0 <= id_yo < lp.shape[1]:
            lp = lp.copy()
            lp[:, id_e] = np.logaddexp(lp[:, id_e], lp[:, id_yo])
    scores_raw: dict[str, float] = {}
    scores_norm: dict[str, float] = {}
    for w in norm_cands:
        t_ids = _tokenize_ctc_word(w, token_to_id)
        raw_ll = ctc_forward_log_likelihood(lp, t_ids, blank_id)
        scores_raw[w] = raw_ll
        scores_norm[w] = raw_ll / float(len(t_ids)) if math.isfinite(raw_ll) else -math.inf
    active = scores_raw if score_mode == "raw" else scores_norm
    ranked = sorted(active.items(), key=lambda kv: (-kv[1], kv[0]))
    if not math.isfinite(ranked[0][1]):
        raise BenchError("all CTC candidate scores are -inf")
    best_w, best_s = ranked[0]
    sec_s = ranked[1][1]
    second_infeasible = not math.isfinite(sec_s)
    margin: float | None = None if second_infeasible else float(best_s - sec_s)
    return {
        "predicted": best_w,
        "score_mode": score_mode,
        "scores_raw": scores_raw,
        "scores_norm": scores_norm,
        "margin": margin,
        "second_best_infeasible": second_infeasible,
    }


def compute_ctc_confusion_and_pairs(
    expected: Sequence[str],
    predicted: Sequence[str],
    minimal_pairs: Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    if not expected or len(expected) != len(predicted):
        raise BenchError("expected and predicted must be non-empty and equal length")
    if minimal_pairs is not None and not isinstance(minimal_pairs, (list, tuple)):
        raise BenchError("minimal_pairs must be a list or tuple of 2-string pairs")
    conf: dict[str, dict[str, int]] = {}
    n_ok = 0
    norm_exp = [_normalize_ru_word(x) for x in expected]
    norm_pred = [_normalize_ru_word(x) for x in predicted]
    for e_w, p_w in zip(norm_exp, norm_pred):
        if e_w == p_w:
            n_ok += 1
        row = conf.setdefault(e_w, {})
        row[p_w] = row.get(p_w, 0) + 1
    pair_rows: list[dict[str, Any]] = []
    for pair in (minimal_pairs or ()):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise BenchError("minimal_pairs entries must be 2-word pairs")
        if not isinstance(pair[0], str) or not isinstance(pair[1], str):
            raise BenchError("minimal_pairs items must be strings")
        a_w, b_w = _normalize_ru_word(pair[0]), _normalize_ru_word(pair[1])
        if not a_w or not b_w or a_w == b_w:
            raise BenchError("minimal pair must contain two distinct non-empty words")
        a_tot = sum(1 for e in norm_exp if e == a_w)
        b_tot = sum(1 for e in norm_exp if e == b_w)
        a_ok = sum(1 for e, p in zip(norm_exp, norm_pred) if e == a_w and p == a_w)
        a_as_b = sum(1 for e, p in zip(norm_exp, norm_pred) if e == a_w and p == b_w)
        b_ok = sum(1 for e, p in zip(norm_exp, norm_pred) if e == b_w and p == b_w)
        b_as_a = sum(1 for e, p in zip(norm_exp, norm_pred) if e == b_w and p == a_w)
        tot = a_tot + b_tot
        pair_rows.append({
            "pair": [a_w, b_w],
            "a_total": a_tot, "a_as_a": a_ok, "a_as_b": a_as_b,
            "b_total": b_tot, "b_as_b": b_ok, "b_as_a": b_as_a,
            "confusions": a_as_b + b_as_a,
            "pair_accuracy": float((a_ok + b_ok) / tot) if tot > 0 else None,
        })
    return {
        "n_correct": n_ok, "n_total": len(norm_exp), "accuracy": float(n_ok / len(norm_exp)),
        "confusion_matrix": conf, "minimal_pairs": pair_rows,
    }


def evaluate_ctc_forced_choice_model(
    model_spec: dict[str, Any],
    words: Sequence[WordSpec],
    min_whole_ref_acc: float = MIN_ASR_MEASURER_WHOLE_REF_INTELLIGIBILITY,
    default_score_mode: str = "raw",
    default_minimal_pairs: Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    if not isinstance(model_spec, dict):
        raise BenchError("CTC model spec must be a JSON object")
    model_id = model_spec.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise BenchError("CTC model_id must be a non-empty string")
    if "whisper" in model_id.lower():
        raise BenchError(f"forbidden whisper model_id in CTC forced-choice: {model_id!r}")
    lic = model_spec.get("license")
    if not isinstance(lic, str) or lic.strip().lower() != "apache-2.0":
        raise BenchError(f"CTC model license must be 'apache-2.0', got {lic!r} for {model_id}")
    sha = model_spec.get("model_sha256")
    if sha is not None and (not isinstance(sha, str) or not SHA256_HEX_RE.match(sha)):
        raise BenchError(f"CTC model_sha256 must be 64 lowercase hex chars for {model_id}")
    rev = model_spec.get("revision_sha")
    if rev is not None and (not isinstance(rev, str) or not rev.strip()):
        raise BenchError(f"CTC revision_sha must be a non-empty string for {model_id}")
    rev_clean = rev.strip() if isinstance(rev, str) else None
    score_mode = model_spec.get("score_mode", default_score_mode)
    if score_mode not in CTC_SCORE_MODES:
        raise BenchError(f"unsupported CTC score_mode={score_mode!r}")
    vocab = model_spec.get("vocab")
    blank_id = model_spec.get("blank_id")
    dictionary = model_spec.get("dictionary")
    logits_by_mode = model_spec.get("logits")
    if not isinstance(logits_by_mode, dict):
        raise BenchError(f"CTC logits must be an object for {model_id}")
    if not isinstance(vocab, (list, tuple)) or len(vocab) < 2:
        raise BenchError(f"CTC vocab must have >=2 entries for {model_id}")
    token_to_id = _build_ctc_vocab_map(vocab, blank_id, len(vocab))
    if not isinstance(dictionary, (list, tuple)) or len(dictionary) < 2:
        raise BenchError(f"CTC dictionary must have >=2 entries for {model_id}")
    dict_norm = set()
    for d in dictionary:
        if not isinstance(d, str):
            raise BenchError("CTC dictionary entries must be strings")
        nw = _normalize_ru_word(d)
        if not nw or nw in dict_norm:
            raise BenchError("CTC dictionary has empty or duplicate normalized word")
        _tokenize_ctc_word(nw, token_to_id)
        dict_norm.add(nw)
    exp_ids = {w.word_id for w in words}
    for w in words:
        if not w.word_ru:
            raise BenchError(f"manifest word_id={w.word_id} missing word_ru for CTC forced-choice")
        nw = _normalize_ru_word(w.word_ru)
        if nw not in dict_norm:
            raise BenchError(f"manifest word_id={w.word_id} missing from CTC dictionary")
    pairs = model_spec.get("minimal_pairs", default_minimal_pairs)
    modes_out: dict[str, Any] = {}
    for mode in ASR_RESPONSE_MODES:
        if mode not in logits_by_mode or not isinstance(logits_by_mode[mode], dict):
            raise BenchError(f"CTC logits missing mode '{mode}' for {model_id}")
        m_logits = logits_by_mode[mode]
        if set(m_logits.keys()) != exp_ids:
            raise BenchError(f"CTC logits['{mode}'] word_id mismatch for {model_id}")
        exp_words: list[str] = []
        pred_words: list[str] = []
        per_word: list[dict[str, Any]] = []
        for w in words:
            arr = _coerce_ctc_logits_2d(m_logits[w.word_id])
            res = ctc_forced_choice_utterance(
                arr,
                dictionary,
                token_to_id,
                blank_id,
                score_mode=score_mode,
                expected_num_classes=len(vocab),
            )
            ew = _normalize_ru_word(w.word_ru)
            exp_words.append(ew)
            pred_words.append(res["predicted"])
            per_word.append({
                "word_id": w.word_id, "expected": ew, "predicted": res["predicted"],
                "correct": res["predicted"] == ew, "margin": res["margin"],
                "second_best_infeasible": res["second_best_infeasible"],
            })
        stats = compute_ctc_confusion_and_pairs(exp_words, pred_words, pairs)
        stats["words"] = per_word
        modes_out[mode] = stats
    whole_ref_acc = modes_out["whole_ref"]["accuracy"]
    whole_ref_valid = whole_ref_acc >= min_whole_ref_acc
    return {
        "model_id": model_id.strip(), "license": "apache-2.0", "revision_sha": rev_clean,
        "model_sha256": sha, "score_mode": score_mode, "whole_ref_accuracy": whole_ref_acc,
        "whole_ref_valid": whole_ref_valid, "verdict": "VALID" if whole_ref_valid else "INVALID",
        "invalid_reason": None if whole_ref_valid else "ctc_measurer_whole_ref_below_90pct", "modes": modes_out,
    }


def _evaluate_ctc_forced_choice_payload(
    payload: dict[str, Any] | None,
    words: Sequence[WordSpec],
) -> dict[str, Any] | None:
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise BenchError("ctc_forced_choice payload must be a JSON object")
    models_raw = payload.get("models")
    if not isinstance(models_raw, list) or not models_raw:
        raise BenchError("ctc_forced_choice['models'] must be a non-empty list")
    default_mode = payload.get("score_mode", "raw")
    if default_mode not in CTC_SCORE_MODES:
        raise BenchError(f"unsupported top-level CTC score_mode={default_mode!r}")
    default_pairs = payload.get("minimal_pairs")
    evals = [
        evaluate_ctc_forced_choice_model(
            spec, words, default_score_mode=default_mode, default_minimal_pairs=default_pairs
        )
        for spec in models_raw
    ]
    seen_ids: set[str] = set()
    for m in evals:
        mid = m["model_id"]
        if mid in seen_ids:
            raise BenchError(f"duplicate CTC model_id: {mid!r}")
        seen_ids.add(mid)
    all_valid = all(m["whole_ref_valid"] for m in evals)
    return {
        "score_mode": default_mode, "min_whole_ref_accuracy": MIN_ASR_MEASURER_WHOLE_REF_INTELLIGIBILITY,
        "measurer_valid": all_valid, "any_model_invalid": not all_valid, "models": evals,
    }

def run_benchmark(
    manifest_path: Path,
    vocoder_fn: Callable[[np.ndarray], np.ndarray],
    pesq_align_mode: str = "equal_only",
    pesq_fn: Callable[[np.ndarray, np.ndarray], float | None] | None = None,
    wav_out_dir: Path | None = None,
    min_words: int = MIN_WORDS,
    intelligibility_scores: dict[str, Any] | None = None,
    dnsmos_nisqa_scores: dict[str, Any] | None = None,
    ctc_forced_choice: dict[str, Any] | None = None,
    ctc_evaluator_fn: Callable[[dict[str, Any], Sequence[WordSpec]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run all 3 modes (whole_ref, hard_concat, xfade_2) across manifest words."""
    words = parse_manifest(manifest_path, min_words=min_words)
    _require_distinct_measurements(words)
    (asr_measurer_model, asr_measurer_sha256, intel_whole_ref, intel_direct_splice, intel_vocos_modes,
        ) = _validate_intelligibility_payload(intelligibility_scores, words)
    dnsmos_nisqa_by_mode = _validate_dnsmos_nisqa_payload(dnsmos_nisqa_scores)
    ctc_eval = ctc_evaluator_fn if ctc_evaluator_fn is not None else _evaluate_ctc_forced_choice_payload
    ctc_report = ctc_eval(ctc_forced_choice, words) if ctc_forced_choice is not None else None
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    wav_cache: dict[Path, tuple[np.ndarray, np.ndarray]] = {}

    def _get_wav_and_mel(path: Path) -> tuple[np.ndarray, np.ndarray]:
        if path not in wav_cache:
            pcm = read_wav_24k_mono(path)
            wav_cache[path] = (pcm, compute_mel100(pcm))
        return wav_cache[path]

    mode_overlap = {"whole_ref": -1, "hard_concat": 0, "xfade_2": 2}
    per_mode_rows: dict[str, list[dict[str, Any]]] = {m: [] for m in CONCAT_MODES}

    for w in words:
        ref_pcm, ref_mel = _get_wav_and_mel(w.ref_wav)
        seam_is_donor = [
            w.units[i - 1].source_wav.resolve() != w.units[i].source_wav.resolve()
            for i in range(1, len(w.units))
        ]
        oracle_pcm = build_direct_splice_oracle_pcm(w, _get_wav_and_mel)
        oracle_tol = HOP_LENGTH if abs(ref_pcm.size - oracle_pcm.size) <= HOP_LENGTH else 0
        ref_o_eval, oracle_eval, _ = align_ref_to_vocos_len(ref_pcm, oracle_pcm, oracle_tol)
        oracle_lsd_db = float(compute_lsd_band_diagnostics(ref_o_eval, oracle_eval)["lsd_active_db"])
        oracle_pesq_info = evaluate_pesq_wb_guarded(ref_o_eval, oracle_eval, align_mode=pesq_align_mode, pesq_fn=pesq_fn)

        for mode in CONCAT_MODES:
            ov = mode_overlap[mode]
            if ov < 0:
                mel_in = ref_mel.copy()
                seams: list[int] = []
                donor_seams: list[int] = []
                self_seams: list[int] = []
            else:
                unit_mels, unit_halos = _extract_unit_mels_and_halos(w, ov, _get_wav_and_mel)
                mel_in, seams = concatenate_mel_units(
                    unit_mels,
                    overlap_frames=ov,
                    halos=unit_halos if ov > 0 else None,
                )
                donor_seams = [s for s, is_d in zip(seams, seam_is_donor) if is_d]
                self_seams = [s for s, is_d in zip(seams, seam_is_donor) if not is_d]
                if not donor_seams:
                    raise BenchError(f"word '{w.word_id}' mode '{mode}' has zero donor seams")

            # Validate PR-VOCOS-01 framing metadata (27+27 context, N=16 chunks).
            vocos_chunk_count = len(extract_vocos_windows(mel_in))
            cand_pcm = np.asarray(vocoder_fn(mel_in), dtype=np.float64)
            if cand_pcm.ndim != 1 or cand_pcm.size == 0 or not np.all(np.isfinite(cand_pcm)):
                raise BenchError(f"vocoder returned invalid PCM for word '{w.word_id}' mode '{mode}'")

            # B2: align reference and Vocos PCM lengths within 1 hop STFT tolerance.
            # It covers STFT framing only: a concatenation with another number of frames stays a duration mismatch.
            tolerance = HOP_LENGTH if mel_in.shape[0] == ref_mel.shape[0] else 0
            ref_eval, cand_eval, ref_len_delta = align_ref_to_vocos_len(ref_pcm, cand_pcm, tolerance)

            if ov < 0:
                r_mel_donor = 1.0
                r_mel_self: float | None = None
                f0_donor = {"median_st": 0.0, "p95_st": 0.0, "voiced_seams": 0, "unvoiced_seams": 0}
                f0_self: dict[str, Any] | None = None
            else:
                r_mel_donor = compute_r_mel(mel_in, donor_seams, all_seam_indices=seams)
                r_mel_self = (
                    compute_r_mel(mel_in, self_seams, all_seam_indices=seams)
                    if self_seams
                    else None
                )
                f0_donor = compute_seam_f0_jump_semitones(cand_eval, donor_seams)
                f0_self = (
                    compute_seam_f0_jump_semitones(cand_eval, self_seams) if self_seams else None
                )

            lsd_band_diag = compute_lsd_band_diagnostics(ref_eval, cand_eval)
            lsd_db = float(lsd_band_diag["lsd_active_db"])
            lsd_aligned = bool(ref_eval.size != cand_eval.size)
            pesq_info = evaluate_pesq_wb_guarded(
                ref_eval, cand_eval, align_mode=pesq_align_mode, pesq_fn=pesq_fn
            )

            wav_sha: str | None = None
            if wav_out_dir is not None:
                wav_file = wav_out_dir / f"{w.word_id}_{mode}.wav"
                wav_sha = write_pcm16_wav_24k(wav_file, cand_pcm, root_dir=wav_out_dir)
                if mode == "whole_ref":
                    write_pcm16_wav_24k(
                        wav_out_dir / f"{w.word_id}_orig_ref.wav", ref_pcm, root_dir=wav_out_dir
                    )

            per_mode_rows[mode].append(
                {
                    "word_id": w.word_id,
                    "mel_frames": int(mel_in.shape[0]),
                    "vocos_chunks": vocos_chunk_count,
                    "ref_len_orig": int(ref_pcm.size),
                    "cand_len": int(cand_pcm.size),
                    "ref_len_delta_samples": int(ref_len_delta),
                    "donor_seam_count": len(donor_seams),
                    "self_seam_count": len(self_seams),
                    "r_mel": r_mel_donor,
                    "r_mel_donor": r_mel_donor,
                    "r_mel_self": r_mel_self,
                    "f0_seam": f0_donor,
                    "f0_seam_donor": f0_donor,
                    "f0_seam_self": f0_self,
                    "lsd_db": lsd_db,
                    "lsd_band_diagnostics": lsd_band_diag,
                    "lsd_aligned": lsd_aligned,
                    "pesq": pesq_info,
                    "oracle_delta": _compute_oracle_delta_for_word(ref_pcm=ref_pcm, oracle_pcm=oracle_pcm,
                        cand_pcm=cand_pcm, lsd_db=lsd_db, pesq_info=pesq_info, oracle_lsd_db=oracle_lsd_db,
                        oracle_pesq_info=oracle_pesq_info, pesq_align_mode=pesq_align_mode, pesq_fn=pesq_fn,),
                    "wav_sha256": wav_sha,
                }
            )

    summary_modes: dict[str, Any] = {}
    for mode in CONCAT_MODES:
        rows = per_mode_rows[mode]
        donor_seam_total = sum(int(r["donor_seam_count"]) for r in rows)
        self_seam_total = sum(int(r["self_seam_count"]) for r in rows)
        if mode != "whole_ref" and donor_seam_total == 0:
            raise BenchError(f"mode '{mode}' has zero donor seams across manifest")

        # B1: verdict uses donor-seam metrics strictly.
        r_mels_donor = [r["r_mel_donor"] for r in rows]
        r_mels_self = [r["r_mel_self"] for r in rows if r["r_mel_self"] is not None]
        lsds = [r["lsd_db"] for r in rows]
        lsds_0_8k = [float(r["lsd_band_diagnostics"]["lsd_0_8k_db"]) for r in rows]
        lsds_8_12k = [float(r["lsd_band_diagnostics"]["lsd_8_12k_db"]) for r in rows]
        lsds_active = [float(r["lsd_band_diagnostics"]["lsd_active_db"]) for r in rows]
        f0_meds_donor = [
            r["f0_seam_donor"]["median_st"]
            for r in rows
            if r["f0_seam_donor"]["median_st"] is not None
        ]
        f0_p95s_donor = [
            r["f0_seam_donor"]["p95_st"]
            for r in rows
            if r["f0_seam_donor"]["p95_st"] is not None
        ]
        f0_meds_self = [
            r["f0_seam_self"]["median_st"]
            for r in rows
            if r["f0_seam_self"] is not None and r["f0_seam_self"]["median_st"] is not None
        ]
        pesqs = [r["pesq"]["pesq_wb"] for r in rows if r["pesq"]["pesq_wb"] is not None]
        skipped_dur = sum(
            1 for r in rows if r["pesq"]["pesq_status"] == "skipped_duration_mismatch"
        )
        pesq_unavail = sum(1 for r in rows if r["pesq"]["pesq_status"] == "pesq_unavailable")

        med_r_mel = float(np.median(r_mels_donor))
        med_r_mel_self = float(np.median(r_mels_self)) if r_mels_self else None
        med_lsd = float(np.median(lsds))
        # Too few voiced words: no F0 result (INCOMPLETE), never a verdict from one or two words.
        f0_covered = bool(f0_meds_donor) and len(f0_meds_donor) >= MIN_VOICED_WORD_FRACTION * len(rows)
        med_f0 = float(np.median(f0_meds_donor)) if f0_covered else None
        p95_f0 = float(np.max(f0_p95s_donor)) if f0_covered and f0_p95s_donor else None
        med_f0_self = float(np.median(f0_meds_self)) if f0_meds_self else None

        full_pesq_coverage = len(pesqs) == len(rows) and skipped_dur == 0 and pesq_unavail == 0
        mean_pesq_full = float(np.mean(pesqs)) if full_pesq_coverage else None
        mean_pesq_partial = float(np.mean(pesqs)) if pesqs else None
        oracle_summary = _summarize_oracle_deltas(rows)

        if mode == "whole_ref":
            cls_detail = classify_experiment_b_detail(
                med_r_mel, med_f0, med_lsd, mean_pesq_full, is_whole_ref=True, whole_ref_intelligibility=intel_whole_ref
            )
            intel_block: dict[str, Any] = {"whole_ref": intel_whole_ref, "direct_splice": intel_direct_splice,
                "vocos_splice": None, "drop_from_whole_ref_pp": None,}
        else:
            vocos_intel = intel_vocos_modes[mode]
            drop_pp = ((intel_whole_ref - vocos_intel) * 100.0 if (intel_whole_ref is not None and vocos_intel is not None) else None)
            cls_detail = classify_experiment_b_detail(med_r_mel, med_f0, oracle_summary["lsd_db_to_oracle_median"],
                oracle_summary["pesq_wb_to_oracle_mean"], is_whole_ref=False, whole_ref_intelligibility=intel_whole_ref,
                direct_splice_intelligibility=intel_direct_splice, vocos_splice_intelligibility=vocos_intel,
                require_intelligibility=True,)
            intel_block = {"whole_ref": intel_whole_ref, "direct_splice": intel_direct_splice, "vocos_splice": vocos_intel,
                "drop_from_whole_ref_pp": drop_pp,}

        raw_verdict = str(cls_detail["verdict"])
        summary_modes[mode] = {
            "n_words": len(rows),
            "donor_seam_count": donor_seam_total,
            "self_seam_count": self_seam_total,
            "r_mel_median": med_r_mel,
            "r_mel_donor_median": med_r_mel,
            "r_mel_self_median": med_r_mel_self,
            "df0_seam_median_st": med_f0,
            "df0_seam_donor_median_st": med_f0,
            "df0_seam_self_median_st": med_f0_self,
            "df0_seam_p95_max_st": p95_f0,
            "df0_voiced_words": len(f0_meds_donor) if mode != "whole_ref" else None,
            "lsd_db_median": med_lsd,
            "lsd_0_8k_db_median": float(np.median(lsds_0_8k)),
            "lsd_8_12k_db_median": float(np.median(lsds_8_12k)),
            "lsd_active_db_median": float(np.median(lsds_active)),
            "vocos_mel_padding": "center",
            "pesq_wb_mean": mean_pesq_full,
            "pesq_wb_mean_partial": mean_pesq_partial,
            "pesq_evaluated_words": len(pesqs),
            "pesq_skipped_duration_mismatch": skipped_dur,
            "pesq_unavailable_words": pesq_unavail,
            "oracle_delta_summary": oracle_summary,
            "intelligibility": intel_block,
            "dnsmos_nisqa": dnsmos_nisqa_by_mode[mode],
            "raw_verdict": raw_verdict,
            "verdict": raw_verdict,
            "kill_attribution": cls_detail["kill_attribution"],
            "kill_reason": cls_detail["kill_reason"],
            "invalid_reason": None,
            "words": rows,
        }

    # B3: whole_ref is a mandatory prerequisite validity control.
    whole_ref_verdict = summary_modes["whole_ref"]["verdict"]
    asr_measurer_invalid = (
        intel_whole_ref is not None and intel_whole_ref < MIN_ASR_MEASURER_WHOLE_REF_INTELLIGIBILITY
    )
    ctc_measurer_invalid = ctc_report is not None and (not bool(ctc_report.get("measurer_valid", False)))
    measurer_invalid = asr_measurer_invalid or ctc_measurer_invalid
    whole_ref_valid = (whole_ref_verdict == "PASS") and (not measurer_invalid)
    if not whole_ref_valid:
        if ctc_measurer_invalid:
            reason = "ctc_measurer_whole_ref_below_90pct"
        elif asr_measurer_invalid:
            reason = "asr_measurer_whole_ref_below_90pct"
        else:
            reason = f"whole_ref_failed:{whole_ref_verdict}"
        for mode in (CONCAT_MODES if measurer_invalid else ("hard_concat", "xfade_2")):
            summary_modes[mode]["verdict"] = "INVALID"
            summary_modes[mode]["invalid_reason"] = reason
            if measurer_invalid:
                summary_modes[mode]["kill_attribution"] = None
                summary_modes[mode]["kill_reason"] = None

    # Runs after every verdict is fixed, so it cannot change one.
    diagnostics = {"xfade_4": evaluate_xfade4_diagnostic(words, vocoder_fn, _get_wav_and_mel)}

    return {
        "experiment": "PR-SPEECH-00b",
        "criterion_version": "v2",
        "seed": f"0x{SEED_EXPERIMENT_B:016x}",
        "manifest_sha256": manifest_sha256,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "vocos_context_frames": VOCOS_CONTEXT_FRAMES,
        "vocos_chunk_n": VOCOS_CHUNK_N,
        "pesq_align_mode": pesq_align_mode,
        "whole_ref_valid": whole_ref_valid,
        "asr_measurer_model": asr_measurer_model,
        "asr_measurer_sha256": asr_measurer_sha256,
        "criteria": {
            "min_words": MIN_WORDS,
            "min_voiced_word_fraction": MIN_VOICED_WORD_FRACTION,
            "pass_whole_ref_pesq_wb_min": PASS_WHOLE_REF_PESQ_WB_MIN,
            "pass_whole_ref_lsd_db_max": PASS_WHOLE_REF_LSD_DB_MAX,
            "pass_pesq_wb_min": PASS_PESQ_WB_MIN,
            "pass_r_mel_max": PASS_R_MEL_MAX,
            "pass_df0_semitones_max": PASS_DF0_SEMITONES_MAX,
            "pass_lsd_db_max": PASS_LSD_DB_MAX,
            "kill_pesq_wb_max": KILL_PESQ_WB_MAX,
            "kill_r_mel_min": KILL_R_MEL_MIN,
            "kill_df0_semitones_min": KILL_DF0_SEMITONES_MIN,
            "pass_intelligibility_min": PASS_INTELLIGIBILITY_MIN,
            "pass_intelligibility_max_drop_pp": PASS_INTELLIGIBILITY_MAX_DROP_PP,
            "kill_direct_splice_intelligibility_min": KILL_DIRECT_SPLICE_INTELLIGIBILITY_MIN,
            "min_asr_measurer_whole_ref_intelligibility": MIN_ASR_MEASURER_WHOLE_REF_INTELLIGIBILITY,
            "informational_only_fields": [
                "delta_pesq_wb_mean", "delta_lsd_db_median", "dnsmos_nisqa", "lsd_0_8k_db_median", "lsd_8_12k_db_median",
                "diagnostics.xfade_4",
            ],
        },
        "ctc_forced_choice": ctc_report,
        "modes": summary_modes,
        "diagnostics": diagnostics,
    }


def _synth_voiced_24k(f0_hz: float, n_samples: int, amp: float = 0.25, take: int = 0) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float64) / float(SAMPLE_RATE_HZ)
    env = 0.72 + 0.28 * np.sin(2.0 * math.pi * 5.0 * t)
    rng = np.random.default_rng(int(round(f0_hz * 100.0)) + take)
    breath = 0.003 * rng.standard_normal(n_samples)
    sig = (
        0.65 * np.sin(2.0 * math.pi * f0_hz * t)
        + 0.25 * np.sin(2.0 * math.pi * 2.0 * f0_hz * t)
        + 0.10 * np.sin(2.0 * math.pi * 3.0 * f0_hz * t)
        + breath
    )
    return amp * sig * env


def run_self_check() -> dict[str, Any]:
    """Execute Entry 104 real-path positive, negative, and invalid self-check controls."""
    n_samples = 32 * HOP_LENGTH
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        pcm_ref = _synth_voiced_24k(180.0, n_samples)
        pcm_ref_2 = _synth_voiced_24k(180.0, n_samples, take=2)
        pcm_good_donor = _synth_voiced_24k(180.0, n_samples, take=1)
        pcm_bad_donor = _synth_voiced_24k(360.0, n_samples, amp=0.45)

        ref_wav = tmp / "ref_180.wav"
        good_wav = tmp / "donor_180.wav"
        bad_wav = tmp / "donor_360.wav"
        write_pcm16_wav_24k(ref_wav, pcm_ref)
        write_pcm16_wav_24k(tmp / "ref_180_2.wav", pcm_ref_2)
        ref_names = (ref_wav.name, "ref_180_2.wav")
        write_pcm16_wav_24k(good_wav, pcm_good_donor)
        write_pcm16_wav_24k(bad_wav, pcm_bad_donor)

        mel_ref = compute_mel100(pcm_ref)
        t_len = mel_ref.shape[0]
        mid = t_len // 2

        def _write_manifest(name: str, donor_name: str) -> Path:
            mp = tmp / name
            mp.write_text(
                json.dumps(
                    {
                        "words": [
                            {
                                "word_id": f"sc_w{i}",
                                "word_ru": ("\u0411\u0430\u0437\u0430", "\u0412\u043e\u0434\u0430")[i],
                                "ref_wav": ref_names[i],
                                "units": [
                                    {"source_wav": ref_names[i], "start_frame": 0, "end_frame": mid},
                                    {"source_wav": donor_name, "start_frame": mid, "end_frame": t_len},
                                ],
                            }
                            for i in range(2)
                        ]
                    }
                ),
                encoding="utf-8",
            )
            return mp

        pos_mp = _write_manifest("pos_manifest.json", good_wav.name)
        neg_mp = _write_manifest("neg_manifest.json", bad_wav.name)

        def _good_vocoder(mel_in: np.ndarray) -> np.ndarray:
            n_out = mel_in.shape[0] * HOP_LENGTH
            return _synth_voiced_24k(180.0, n_out)

        def _neg_vocoder(mel_in: np.ndarray) -> np.ndarray:
            # Synthesize low F0 before seam and octave-shifted F0 after seam when mel jumps.
            n_out = mel_in.shape[0] * HOP_LENGTH
            interior = mel_in[3:-2]
            diffs = np.linalg.norm(interior[1:] - interior[:-1], axis=1)
            max_jump = float(np.max(diffs)) if diffs.size else 0.0
            med_jump = float(np.median(diffs)) if diffs.size else 1.0
            if med_jump > 1e-12 and (max_jump / med_jump) > 3.5:
                split = (int(np.argmax(diffs)) + 4) * HOP_LENGTH
                return np.concatenate(
                    [
                        _synth_voiced_24k(180.0, split),
                        _synth_voiced_24k(360.0, max(1, n_out - split), amp=0.45),
                    ]
                )
            return _synth_voiced_24k(180.0, n_out)

        def _bad_vocoder(mel_in: np.ndarray) -> np.ndarray:
            rng = np.random.default_rng(12345)
            return rng.uniform(-0.8, 0.8, size=mel_in.shape[0] * HOP_LENGTH)

        def _proxy_pesq(a: np.ndarray, b: np.ndarray) -> float:
            lsd = compute_lsd_db(a, b)
            return max(1.0, min(4.5, 4.2 - 0.5 * lsd))

        sc_ok = {"sc_w0": "\u0411\u0430\u0437\u0430", "sc_w1": "\u0412\u043e\u0434\u0430"}
        sc_bad = {"sc_w0": "\u0448\u0443\u043c", "sc_w1": "\u0448\u0443\u043c"}
        sc_intel_pass = {"asr_measurer_model": "self_check_synthetic_measurer", "asr_measurer_sha256": "0" * 64,
            "asr_responses": {m: sc_ok for m in ASR_RESPONSE_MODES}}
        sc_intel_splice_kill = {"asr_measurer_model": "self_check_synthetic_measurer", "asr_measurer_sha256": "0" * 64,
            "asr_responses": {"whole_ref": sc_ok, "direct_splice": sc_bad,
                "hard_concat": sc_bad, "xfade_2": sc_bad}}
        pos_rep = run_benchmark(pos_mp, vocoder_fn=_good_vocoder, pesq_fn=_proxy_pesq, min_words=2, intelligibility_scores=sc_intel_pass)
        neg_rep = run_benchmark(neg_mp, vocoder_fn=_neg_vocoder, pesq_fn=_proxy_pesq, min_words=2, intelligibility_scores=sc_intel_pass)
        inv_rep = run_benchmark(pos_mp, vocoder_fn=_bad_vocoder, pesq_fn=_proxy_pesq, min_words=2, intelligibility_scores=sc_intel_pass)
        splice_kill_rep = run_benchmark(
            pos_mp, vocoder_fn=_good_vocoder, pesq_fn=_proxy_pesq, min_words=2, intelligibility_scores=sc_intel_splice_kill
        )

    pos_ok = (
        pos_rep["whole_ref_valid"]
        and pos_rep["modes"]["whole_ref"]["verdict"] == "PASS"
        and pos_rep["modes"]["xfade_2"]["verdict"] == "PASS"
        and pos_rep["modes"]["xfade_2"]["pesq_skipped_duration_mismatch"] == 0
    )
    neg_ok = (
        neg_rep["whole_ref_valid"]
        and neg_rep["modes"]["hard_concat"]["verdict"] == "KILL"
    )
    inv_ok = (
        (not inv_rep["whole_ref_valid"])
        and inv_rep["modes"]["hard_concat"]["verdict"] == "INVALID"
        and inv_rep["modes"]["xfade_2"]["verdict"] == "INVALID"
        and inv_rep["modes"]["xfade_2"]["verdict"] == "INVALID"
    )
    splice_kill_ok = (splice_kill_rep["whole_ref_valid"] and splice_kill_rep["modes"]["xfade_2"]["verdict"] == "KILL"
        and splice_kill_rep["modes"]["xfade_2"]["kill_attribution"] == "splice_method")
    return {
        "experiment": "PR-SPEECH-00b-self-check",
        "passed": bool(pos_ok and neg_ok and inv_ok and splice_kill_ok),
        "splice_method_kill": {"whole_ref_verdict": splice_kill_rep["modes"]["whole_ref"]["verdict"],
            "xfade_2_verdict": splice_kill_rep["modes"]["xfade_2"]["verdict"],
            "kill_attribution": splice_kill_rep["modes"]["xfade_2"]["kill_attribution"], "ok": splice_kill_ok,},
        "positive": {
            "whole_ref_verdict": pos_rep["modes"]["whole_ref"]["verdict"],
            "xfade_2_verdict": pos_rep["modes"]["xfade_2"]["verdict"],
            "xfade_2_r_mel": pos_rep["modes"]["xfade_2"]["r_mel_donor_median"],
            "xfade_2_skipped_dur": pos_rep["modes"]["xfade_2"]["pesq_skipped_duration_mismatch"],
            "ok": pos_ok,
        },
        "negative": {
            "whole_ref_verdict": neg_rep["modes"]["whole_ref"]["verdict"],
            "hard_concat_verdict": neg_rep["modes"]["hard_concat"]["verdict"],
            "hard_concat_r_mel": neg_rep["modes"]["hard_concat"]["r_mel_donor_median"],
            "hard_concat_df0": neg_rep["modes"]["hard_concat"]["df0_seam_donor_median_st"],
            "ok": neg_ok,
        },
        "invalid": {
            "whole_ref_verdict": inv_rep["modes"]["whole_ref"]["verdict"],
            "hard_concat_verdict": inv_rep["modes"]["hard_concat"]["verdict"],
            "xfade_2_verdict": inv_rep["modes"]["xfade_2"]["verdict"],
            "invalid_reason": inv_rep["modes"]["xfade_2"]["invalid_reason"],
            "ok": inv_ok,
        },
    }


def _make_onnx_vocoder(onnx_path: Path) -> Callable[[np.ndarray], np.ndarray]:
    """Load an optional dynamic-axis full-sequence [1, 100, T] Vocos ONNX model."""
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ImportError as exc:
        raise BenchError("onnxruntime is required for --vocos-onnx") from exc
    if not onnx_path.is_file():
        raise BenchError(f"Vocos ONNX model not found: {onnx_path}")
    try:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
    except Exception as exc:
        raise BenchError(f"ONNX vocoder load failed: {exc}") from exc

    def _run(mel_frames: np.ndarray) -> np.ndarray:
        mel_bct = mel_frames.T[None, :, :].astype(np.float32)
        try:
            out = sess.run(None, {in_name: mel_bct})[0]
        except Exception as exc:
            raise BenchError(f"ONNX vocoder inference failed: {exc}") from exc
        return np.asarray(out, dtype=np.float64).reshape(-1)

    return _run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="PR-SPEECH-00b Experiment B Vocos concatenation bench."
    )
    parser.add_argument("manifest", nargs="?", type=Path, help="Path to Experiment B JSON manifest")
    parser.add_argument("--out-json", type=Path, default=None, help="Output JSON report path")
    parser.add_argument("--wav-out-dir", type=Path, default=None, help="Optional dir for 24 kHz WAVs")
    parser.add_argument(
        "--pesq-align",
        choices=PESQ_ALIGN_MODES,
        default="equal_only",
        help="Entry 096 PESQ-WB equal-length guard mode",
    )
    parser.add_argument("--vocos-onnx", type=Path, default=None, help="Path to Vocos 24 kHz ONNX model")
    parser.add_argument("--intelligibility-json", type=Path, default=None,
        help="Optional offline ASR intelligibility JSON (measurer only, external to Aurora)",)
    parser.add_argument("--dnsmos-nisqa-json", type=Path, default=None,
        help="Optional informational DNSMOS/NISQA report JSON (non-gating)",)
    parser.add_argument("--ctc-forced-choice-json", type=Path, default=None,
        help="Optional CTC logits JSON for exact forward forced-choice evaluation",)
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Run real-path positive, negative, and invalid self-check controls",
    )
    args = parser.parse_args(argv)

    try:
        if args.self_check:
            sc = run_self_check()
            payload = json.dumps(sc, indent=2, sort_keys=True, allow_nan=False) + "\n"
            if args.out_json is not None:
                args.out_json.parent.mkdir(parents=True, exist_ok=True)
                args.out_json.write_text(payload, encoding="utf-8")
            else:
                sys.stdout.write(payload)
            return 0 if sc["passed"] else 2

        if args.manifest is None or args.out_json is None or args.vocos_onnx is None:
            raise BenchError("manifest, --out-json, and --vocos-onnx are required unless --self-check")

        manifest_words = parse_manifest(args.manifest)
        _require_distinct_measurements(manifest_words)
        intel_payload = _VLB1.load_strict_json(args.intelligibility_json) if args.intelligibility_json is not None else None
        dnsmos_payload = _VLB1.load_strict_json(args.dnsmos_nisqa_json) if args.dnsmos_nisqa_json is not None else None
        ctc_payload = (
            _VLB1.load_strict_json(args.ctc_forced_choice_json)
            if args.ctc_forced_choice_json is not None
            else None
        )
        _validate_intelligibility_payload(intel_payload, manifest_words)
        _validate_dnsmos_nisqa_payload(dnsmos_payload)
        _evaluate_ctc_forced_choice_payload(ctc_payload, manifest_words)
        vocoder = _make_onnx_vocoder(args.vocos_onnx)
        report = run_benchmark(
            manifest_path=args.manifest,
            vocoder_fn=vocoder,
            pesq_align_mode=args.pesq_align,
            wav_out_dir=args.wav_out_dir,
            intelligibility_scores=intel_payload,
            dnsmos_nisqa_scores=dnsmos_payload,
            ctc_forced_choice=ctc_payload,
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    except (BenchError, OSError, ValueError) as exc:
        sys.stderr.write(f"PR-SPEECH-00b error: {exc}\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
