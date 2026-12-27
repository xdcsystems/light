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
    `xfade_4`) blend across halo frames beyond unit boundaries so total Mel-100 frame
    count is identical across `hard_concat`, `xfade_2`, and `xfade_4`. Reference PCM is
    aligned to Vocos output length only within 1 hop (STFT framing tolerance), and only
    when the mel frame counts are equal; other mismatches fail closed under `equal_only`.
  - B3 (`whole_ref` validity control): `whole_ref` is evaluated first. If Vocos fails
    thresholds on unmodified `whole_ref` (`verdict != "PASS"`), all concatenation modes
    emit `INVALID` (never `KILL`).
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
MIN_WORDS = 10
# The F0 jump is judged only when it was measurable (voiced donor seam) in at least this share of the words.
MIN_VOICED_WORD_FRACTION = 0.5

# Pre-registered Experiment B criteria (speech_opyty_neona.md + Entry 096 + Entry 104).
PASS_PESQ_WB_MIN = 2.80
PASS_R_MEL_MAX = 1.80
PASS_DF0_SEMITONES_MAX = 1.50
PASS_LSD_DB_MAX = 2.50

KILL_PESQ_WB_MAX = 2.20
KILL_R_MEL_MIN = 2.50
KILL_DF0_SEMITONES_MIN = 3.00

F0_MIN_HZ = 75.0
F0_MAX_HZ = 450.0
F0_VOICED_CORR_MIN = 0.35
F0_MIN_RMS = 1e-3

CONCAT_MODES = ("whole_ref", "hard_concat", "xfade_2", "xfade_4")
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


def classify_experiment_b(
    r_mel: float,
    df0_median_st: float | None,
    lsd_db: float,
    pesq_wb: float | None,
) -> str:
    """Classify Experiment B result strictly by pre-registered criteria (fail-closed on NaN/Inf)."""
    if not math.isfinite(r_mel) or not math.isfinite(lsd_db):
        raise BenchError("non-finite r_mel or lsd_db in classify_experiment_b")
    if df0_median_st is not None and not math.isfinite(df0_median_st):
        raise BenchError("non-finite df0_median_st in classify_experiment_b")
    if pesq_wb is not None and not math.isfinite(pesq_wb):
        raise BenchError("non-finite pesq_wb in classify_experiment_b")

    if r_mel > KILL_R_MEL_MIN:
        return "KILL"
    if df0_median_st is not None and df0_median_st > KILL_DF0_SEMITONES_MIN:
        return "KILL"
    if pesq_wb is not None and pesq_wb < KILL_PESQ_WB_MAX:
        return "KILL"

    if pesq_wb is None or df0_median_st is None:
        return "INCOMPLETE"

    if (
        pesq_wb >= PASS_PESQ_WB_MIN
        and r_mel <= PASS_R_MEL_MAX
        and df0_median_st <= PASS_DF0_SEMITONES_MAX
        and lsd_db <= PASS_LSD_DB_MAX
    ):
        return "PASS"
    return "PARTIAL"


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
        specs.append(WordSpec(word_id=wid, ref_wav=ref_wav, units=tuple(units)))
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


def run_benchmark(
    manifest_path: Path,
    vocoder_fn: Callable[[np.ndarray], np.ndarray],
    pesq_align_mode: str = "equal_only",
    pesq_fn: Callable[[np.ndarray, np.ndarray], float | None] | None = None,
    wav_out_dir: Path | None = None,
    min_words: int = MIN_WORDS,
) -> dict[str, Any]:
    """Run all 4 modes (whole_ref, hard_concat, xfade_2, xfade_4) across manifest words."""
    words = parse_manifest(manifest_path, min_words=min_words)
    _require_distinct_measurements(words)
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    wav_cache: dict[Path, tuple[np.ndarray, np.ndarray]] = {}

    def _get_wav_and_mel(path: Path) -> tuple[np.ndarray, np.ndarray]:
        if path not in wav_cache:
            pcm = read_wav_24k_mono(path)
            wav_cache[path] = (pcm, compute_mel100(pcm))
        return wav_cache[path]

    mode_overlap = {"whole_ref": -1, "hard_concat": 0, "xfade_2": 2, "xfade_4": 4}
    per_mode_rows: dict[str, list[dict[str, Any]]] = {m: [] for m in CONCAT_MODES}

    for w in words:
        ref_pcm, ref_mel = _get_wav_and_mel(w.ref_wav)
        seam_is_donor = [
            w.units[i - 1].source_wav.resolve() != w.units[i].source_wav.resolve()
            for i in range(1, len(w.units))
        ]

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

            lsd_db = compute_lsd_db(ref_eval, cand_eval)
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
                    "lsd_aligned": lsd_aligned,
                    "pesq": pesq_info,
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

        # Entry 096 fail-closed: only full 100% word PESQ coverage can earn PASS.
        full_pesq_coverage = len(pesqs) == len(rows) and skipped_dur == 0 and pesq_unavail == 0
        mean_pesq_full = float(np.mean(pesqs)) if full_pesq_coverage else None
        mean_pesq_partial = float(np.mean(pesqs)) if pesqs else None
        raw_verdict = classify_experiment_b(med_r_mel, med_f0, med_lsd, mean_pesq_full)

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
            "pesq_wb_mean": mean_pesq_full,
            "pesq_wb_mean_partial": mean_pesq_partial,
            "pesq_evaluated_words": len(pesqs),
            "pesq_skipped_duration_mismatch": skipped_dur,
            "pesq_unavailable_words": pesq_unavail,
            "raw_verdict": raw_verdict,
            "verdict": raw_verdict,
            "invalid_reason": None,
            "words": rows,
        }

    # B3: whole_ref is a mandatory prerequisite validity control.
    whole_ref_verdict = summary_modes["whole_ref"]["verdict"]
    whole_ref_valid = whole_ref_verdict == "PASS"
    if not whole_ref_valid:
        reason = f"whole_ref_failed:{whole_ref_verdict}"
        for mode in ("hard_concat", "xfade_2", "xfade_4"):
            summary_modes[mode]["verdict"] = "INVALID"
            summary_modes[mode]["invalid_reason"] = reason

    return {
        "experiment": "PR-SPEECH-00b",
        "seed": f"0x{SEED_EXPERIMENT_B:016x}",
        "manifest_sha256": manifest_sha256,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "vocos_context_frames": VOCOS_CONTEXT_FRAMES,
        "vocos_chunk_n": VOCOS_CHUNK_N,
        "pesq_align_mode": pesq_align_mode,
        "whole_ref_valid": whole_ref_valid,
        "criteria": {
            "min_voiced_word_fraction": MIN_VOICED_WORD_FRACTION,
            "pass_pesq_wb_min": PASS_PESQ_WB_MIN,
            "pass_r_mel_max": PASS_R_MEL_MAX,
            "pass_df0_semitones_max": PASS_DF0_SEMITONES_MAX,
            "pass_lsd_db_max": PASS_LSD_DB_MAX,
            "kill_pesq_wb_max": KILL_PESQ_WB_MAX,
            "kill_r_mel_min": KILL_R_MEL_MIN,
            "kill_df0_semitones_min": KILL_DF0_SEMITONES_MIN,
        },
        "modes": summary_modes,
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

        pos_rep = run_benchmark(
            pos_mp, vocoder_fn=_good_vocoder, pesq_fn=_proxy_pesq, min_words=2
        )
        neg_rep = run_benchmark(
            neg_mp, vocoder_fn=_neg_vocoder, pesq_fn=_proxy_pesq, min_words=2
        )
        inv_rep = run_benchmark(
            pos_mp, vocoder_fn=_bad_vocoder, pesq_fn=_proxy_pesq, min_words=2
        )

    pos_ok = (
        pos_rep["whole_ref_valid"]
        and pos_rep["modes"]["whole_ref"]["verdict"] == "PASS"
        and pos_rep["modes"]["xfade_4"]["verdict"] == "PASS"
        and pos_rep["modes"]["xfade_4"]["pesq_skipped_duration_mismatch"] == 0
    )
    neg_ok = (
        neg_rep["whole_ref_valid"]
        and neg_rep["modes"]["hard_concat"]["verdict"] == "KILL"
    )
    inv_ok = (
        (not inv_rep["whole_ref_valid"])
        and inv_rep["modes"]["hard_concat"]["verdict"] == "INVALID"
        and inv_rep["modes"]["xfade_2"]["verdict"] == "INVALID"
        and inv_rep["modes"]["xfade_4"]["verdict"] == "INVALID"
    )
    return {
        "experiment": "PR-SPEECH-00b-self-check",
        "passed": bool(pos_ok and neg_ok and inv_ok),
        "positive": {
            "whole_ref_verdict": pos_rep["modes"]["whole_ref"]["verdict"],
            "xfade_4_verdict": pos_rep["modes"]["xfade_4"]["verdict"],
            "xfade_4_r_mel": pos_rep["modes"]["xfade_4"]["r_mel_donor_median"],
            "xfade_4_skipped_dur": pos_rep["modes"]["xfade_4"]["pesq_skipped_duration_mismatch"],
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
            "xfade_4_verdict": inv_rep["modes"]["xfade_4"]["verdict"],
            "invalid_reason": inv_rep["modes"]["xfade_4"]["invalid_reason"],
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
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Run real-path positive, negative, and invalid self-check controls",
    )
    args = parser.parse_args(argv)

    try:
        if args.self_check:
            sc = run_self_check()
            payload = json.dumps(sc, indent=2, sort_keys=True) + "\n"
            if args.out_json is not None:
                args.out_json.parent.mkdir(parents=True, exist_ok=True)
                args.out_json.write_text(payload, encoding="utf-8")
            else:
                sys.stdout.write(payload)
            return 0 if sc["passed"] else 2

        if args.manifest is None or args.out_json is None or args.vocos_onnx is None:
            raise BenchError("manifest, --out-json, and --vocos-onnx are required unless --self-check")

        # Validate manifest before loading ONNX so manifest errors are reported cleanly.
        _require_distinct_measurements(parse_manifest(args.manifest))
        vocoder = _make_onnx_vocoder(args.vocos_onnx)
        report = run_benchmark(
            manifest_path=args.manifest,
            vocoder_fn=vocoder,
            pesq_align_mode=args.pesq_align,
            wav_out_dir=args.wav_out_dir,
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (BenchError, OSError, ValueError) as exc:
        sys.stderr.write(f"PR-SPEECH-00b error: {exc}\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
