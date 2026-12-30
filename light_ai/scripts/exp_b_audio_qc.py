#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Stdlib-only Exp B WAV QC: clipping, RMS, 16->24 kHz upsample detector, and lag (K-56 Task 3)."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import operator
import os
from pathlib import Path
import secrets
import stat
import struct
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import wave

SCHEMA_VERSION = "exp_b_audio_qc_v1"
EXPECTED_SR_HZ = 24000
MID_PROBES_HZ = (1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 3500.0, 4000.0)
HI_PROBES_HZ = (8500.0, 9000.0, 9500.0, 10000.0, 10500.0, 11000.0, 11500.0)


class AudioQcError(ValueError):
    """Fail-closed WAV format, argument, or I/O error."""


def _check_finite_num(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise AudioQcError(f"Parameter '{name}' must be a finite number")
    try:
        fv = float(val)
    except OverflowError as exc:
        raise AudioQcError(f"Parameter '{name}' overflows float") from exc
    if not math.isfinite(fv):
        raise AudioQcError(f"Parameter '{name}' must be a finite number")
    return fv


def _assert_no_symlink_ancestors(path: Path, label: str) -> None:
    raw = str(path)
    if not raw or "\x00" in raw:
        raise AudioQcError(f"Invalid path for {label}")
    cur = Path(path.anchor) if path.is_absolute() else Path(".")
    parts = path.parts[1:] if path.is_absolute() else path.parts
    for part in parts:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            break
        if stat.S_ISLNK(st.st_mode):
            raise AudioQcError(f"Symlink refused in {label}: {cur}")


def read_wav_pcm16_mono_24k(path: Path) -> Tuple[List[float], Dict[str, Any]]:
    _assert_no_symlink_ancestors(path, "wav")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise AudioQcError(f"Cannot open WAV {path}: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise AudioQcError(f"WAV path is not a regular file: {path}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw_bytes = fh.read()
    finally:
        if fd >= 0:
            os.close(fd)

    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            comp = wf.getcomptype()
            n_frames = wf.getnframes()
            pcm = wf.readframes(n_frames)
    except (wave.Error, EOFError, struct.error) as exc:
        raise AudioQcError(f"Invalid WAV container: {exc}") from exc

    if comp != "NONE":
        raise AudioQcError(f"Compressed WAV rejected: {comp}")
    if ch != 1:
        raise AudioQcError(f"Expected mono WAV (1 ch), got {ch}")
    if sw != 2:
        raise AudioQcError(f"Expected PCM16 WAV (2 bytes), got {sw}")
    if sr != EXPECTED_SR_HZ:
        raise AudioQcError(f"Expected {EXPECTED_SR_HZ} Hz WAV, got {sr} Hz")
    if n_frames <= 0 or len(pcm) != n_frames * 2:
        raise AudioQcError("Empty or truncated PCM16 WAV payload")

    ints = struct.unpack(f"<{n_frames}h", pcm)
    inv = 1.0 / 32768.0
    samples = [v * inv for v in ints]
    meta = {
        "sample_rate_hz": sr,
        "channels": ch,
        "sample_width_bytes": sw,
        "n_frames": n_frames,
        "sha256": file_sha,
    }
    return samples, meta


def write_text_atomic_0644(dest: Path, content: str) -> None:
    _assert_no_symlink_ancestors(dest, "output target")
    _assert_no_symlink_ancestors(dest.parent, "output parent")
    if os.path.lexists(dest):
        st = os.lstat(dest)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise AudioQcError(f"Output target is symlink or non-regular: {dest}")
    if not dest.parent.exists():
        raise AudioQcError(f"Output parent directory does not exist: {dest.parent}")

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    tmp_path: Optional[Path] = None
    fd = -1
    for _ in range(8):
        cand = dest.parent / f".{dest.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
        try:
            fd = os.open(cand, flags, 0o644)
            tmp_path = cand
            break
        except FileExistsError:
            continue
    if fd < 0 or tmp_path is None:
        raise AudioQcError(f"Failed to create unique temp file in {dest.parent}")

    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fd = -1
            fh.write(content)
            fh.flush()
            os.fchmod(fh.fileno(), 0o644)
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
        tmp_path = None
        dir_fd = os.open(
            dest.parent,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
        )
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if fd >= 0:
            os.close(fd)
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _goertzel_power(windowed: Sequence[float], coeff: float, inv_n2: float) -> float:
    s1 = 0.0
    s2 = 0.0
    for x in windowed:
        s0 = x + coeff * s1 - s2
        s2 = s1
        s1 = s0
    p = s2 * s2 + s1 * s1 - coeff * s1 * s2
    return (p * inv_n2) if p > 0.0 else 0.0


def detect_bandlimited_upsample(
    samples: Sequence[float],
    sample_rate_hz: int = EXPECTED_SR_HZ,
    *,
    frame_size: int = 480,
    hop_size: int = 240,
    active_rms_floor: float = 1.0e-3,
    threshold_db: float = -55.0,
) -> Dict[str, Any]:
    thr_db = _check_finite_num(threshold_db, "threshold_db")
    floor_rms = _check_finite_num(active_rms_floor, "active_rms_floor")
    if floor_rms < 0.0:
        raise AudioQcError("active_rms_floor must be >= 0.0")
    if isinstance(frame_size, bool) or not isinstance(frame_size, int) or frame_size <= 1:
        raise AudioQcError("frame_size must be int > 1")
    if isinstance(hop_size, bool) or not isinstance(hop_size, int) or hop_size <= 0:
        raise AudioQcError("hop_size must be int > 0")
    if sample_rate_hz != EXPECTED_SR_HZ:
        raise AudioQcError(f"Expected {EXPECTED_SR_HZ} Hz, got {sample_rate_hz}")

    n = frame_size
    hann = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / float(n - 1))) for i in range(n)]
    mid_coeffs = [2.0 * math.cos(2.0 * math.pi * f / float(sample_rate_hz)) for f in MID_PROBES_HZ]
    hi_coeffs = [2.0 * math.cos(2.0 * math.pi * f / float(sample_rate_hz)) for f in HI_PROBES_HZ]
    inv_n2 = 1.0 / float(n * n)
    inv_n = 1.0 / float(n)
    floor_sq = floor_rms * floor_rms

    active_frames = 0
    mid_acc = 0.0
    hi_acc = 0.0
    limit = len(samples) - n + 1
    for start in range(0, max(0, limit), hop_size):
        raw = samples[start : start + n]
        mean_sq = sum(map(operator.mul, raw, raw)) * inv_n
        if mean_sq < floor_sq:
            continue
        active_frames += 1
        win = list(map(operator.mul, raw, hann))
        mid_acc += sum(_goertzel_power(win, c, inv_n2) for c in mid_coeffs) / len(mid_coeffs)
        hi_acc += sum(_goertzel_power(win, c, inv_n2) for c in hi_coeffs) / len(hi_coeffs)

    if active_frames == 0 or mid_acc <= 1.0e-30:
        return {
            "active_frames": active_frames,
            "mid_power_mean": 0.0,
            "hi_power_mean": 0.0,
            "hi_to_mid_db": -120.0,
            "threshold_db": thr_db,
            "suspected": True,
            "flag": "BANDLIMITED_16K_UPSAMPLE_SUSPECTED",
        }

    mid_mean = mid_acc / active_frames
    hi_mean = hi_acc / active_frames
    hi_to_mid_db = 10.0 * math.log10(max(hi_mean, 1.0e-30) / max(mid_mean, 1.0e-30))
    suspected = hi_to_mid_db < thr_db
    return {
        "active_frames": active_frames,
        "mid_power_mean": mid_mean,
        "hi_power_mean": hi_mean,
        "hi_to_mid_db": round(hi_to_mid_db, 4),
        "threshold_db": thr_db,
        "suspected": suspected,
        "flag": "BANDLIMITED_16K_UPSAMPLE_SUSPECTED" if suspected else None,
    }


def estimate_sample_lag(
    ref_samples: Sequence[float],
    cand_samples: Sequence[float],
    *,
    max_lag_samples: int = 120,
    max_window_samples: int = 4096,
) -> Tuple[int, float]:
    """Return (lag_samples, peak_corr) where cand[i] ~ ref[i - lag_samples]."""
    if isinstance(max_lag_samples, bool) or not isinstance(max_lag_samples, int) or max_lag_samples < 0:
        raise AudioQcError("max_lag_samples must be int >= 0")
    if isinstance(max_window_samples, bool) or not isinstance(max_window_samples, int) or max_window_samples <= 0:
        raise AudioQcError("max_window_samples must be int > 0")
    if any(not math.isfinite(x) for x in ref_samples) or any(not math.isfinite(x) for x in cand_samples):
        raise AudioQcError("Non-finite sample in lag estimation")
    n = min(len(ref_samples), len(cand_samples), max_window_samples)
    if n <= 2 * max_lag_samples:
        raise AudioQcError("Signals too short for requested max_lag_samples")

    ref_s = list(ref_samples[:n])
    cand_s = list(cand_samples[:n])
    best_lag = 0
    best_corr = -2.0
    for lag in range(-max_lag_samples, max_lag_samples + 1):
        if lag >= 0:
            r_sl = ref_s[0 : n - lag]
            c_sl = cand_s[lag:n]
        else:
            k = -lag
            r_sl = ref_s[k:n]
            c_sl = cand_s[0 : n - k]
        num = sum(map(operator.mul, r_sl, c_sl))
        rr = sum(map(operator.mul, r_sl, r_sl))
        cc = sum(map(operator.mul, c_sl, c_sl))
        denom = math.sqrt(rr * cc)
        corr = (num / denom) if denom > 1.0e-24 else 0.0
        if corr > best_corr or (corr == best_corr and abs(lag) < abs(best_lag)):
            best_corr = corr
            best_lag = lag
    return best_lag, round(best_corr, 6)


def evaluate_audio_qc(
    samples: Sequence[float],
    meta: Dict[str, Any],
    *,
    ref_samples: Optional[Sequence[float]] = None,
    peak_limit: float = 0.99,
    rms_min_dbfs: float = -35.0,
    rms_max_dbfs: float = -6.0,
    min_dur_s: float = 0.25,
    upsample_threshold_db: float = -55.0,
    max_lag_samples: int = 120,
) -> Dict[str, Any]:
    p_lim = _check_finite_num(peak_limit, "peak_limit")
    r_min = _check_finite_num(rms_min_dbfs, "rms_min_dbfs")
    r_max = _check_finite_num(rms_max_dbfs, "rms_max_dbfs")
    d_min = _check_finite_num(min_dur_s, "min_dur_s")

    sr = int(meta["sample_rate_hz"])
    n = len(samples)
    dur_s = n / float(sr) if sr > 0 else 0.0
    flags: List[str] = []

    has_non_finite = any(not math.isfinite(x) for x in samples)
    if has_non_finite:
        flags.append("NON_FINITE_SAMPLE")
    if dur_s < d_min:
        flags.append("DURATION_TOO_SHORT")

    if has_non_finite:
        peak_abs = 0.0
        rms_dbfs = -120.0
        up = {
            "active_frames": 0,
            "mid_power_mean": 0.0,
            "hi_power_mean": 0.0,
            "hi_to_mid_db": -120.0,
            "threshold_db": _check_finite_num(upsample_threshold_db, "upsample_threshold_db"),
            "suspected": False,
            "flag": None,
        }
    else:
        peak_abs = max((abs(x) for x in samples), default=0.0)
        rms = math.sqrt(sum(map(operator.mul, samples, samples)) / float(n)) if n > 0 else 0.0
        rms_dbfs = 20.0 * math.log10(max(rms, 1.0e-12)) if rms > 0.0 else -120.0
        if peak_abs >= p_lim:
            flags.append("CLIPPING_DETECTED")
        if rms_dbfs < r_min:
            flags.append("RMS_BELOW_MIN")
        if rms_dbfs > r_max:
            flags.append("RMS_ABOVE_MAX")
        up = detect_bandlimited_upsample(samples, sr, threshold_db=upsample_threshold_db)
        if up["suspected"]:
            flags.append("BANDLIMITED_16K_UPSAMPLE_SUSPECTED")

    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS" if not flags else "FAIL",
        "flags": sorted(set(flags)),
        "metrics": {
            **meta,
            "duration_s": round(dur_s, 6),
            "peak_abs": round(peak_abs, 6),
            "rms_dbfs": round(rms_dbfs, 4),
        },
        "upsample": up,
    }
    if ref_samples is not None:
        ref_non_finite = any(not math.isfinite(x) for x in ref_samples)
        if has_non_finite or ref_non_finite:
            if ref_non_finite:
                report["flags"] = sorted(set(report["flags"] + ["NON_FINITE_SAMPLE"]))
                report["status"] = "FAIL"
            report["lag"] = {"lag_samples": 0, "peak_corr": 0.0, "max_lag_samples": max_lag_samples}
        else:
            lag, corr = estimate_sample_lag(ref_samples, samples, max_lag_samples=max_lag_samples)
            report["lag"] = {"lag_samples": lag, "peak_corr": corr, "max_lag_samples": max_lag_samples}
    return report


def _make_dry_run_signal() -> Tuple[List[float], Dict[str, Any]]:
    n = 12000
    samples = [
        0.15 * math.sin(2.0 * math.pi * 2000.0 * i / EXPECTED_SR_HZ)
        + 0.04 * math.sin(2.0 * math.pi * 10000.0 * i / EXPECTED_SR_HZ)
        for i in range(n)
    ]
    meta = {"sample_rate_hz": EXPECTED_SR_HZ, "channels": 1, "sample_width_bytes": 2, "n_frames": n, "sha256": "dry_run"}
    return samples, meta


def run_qc(
    wav_path: Optional[Path] = None,
    ref_wav_path: Optional[Path] = None,
    out_path: Optional[Path] = None,
    *,
    dry_run: bool = False,
    read_wav_fn: Optional[Callable[[Path], Tuple[List[float], Dict[str, Any]]]] = None,
    write_text_fn: Optional[Callable[[Path, str], None]] = None,
    stdout: Optional[io.TextIOBase] = None,
) -> Tuple[int, Dict[str, Any]]:
    reader = read_wav_fn or read_wav_pcm16_mono_24k
    writer = write_text_fn or write_text_atomic_0644
    out_stream = stdout if stdout is not None else sys.stdout

    if wav_path is not None:
        samples, meta = reader(wav_path)
    elif dry_run:
        samples, meta = _make_dry_run_signal()
    else:
        raise AudioQcError("Either --wav or --dry-run must be provided")

    ref_samples = reader(ref_wav_path)[0] if ref_wav_path is not None else None
    report = evaluate_audio_qc(samples, meta, ref_samples=ref_samples)
    text = json.dumps(report, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"

    if out_path is not None and not dry_run:
        writer(out_path, text)
    else:
        if out_path is not None and dry_run:
            _assert_no_symlink_ancestors(out_path, "output target")
            _assert_no_symlink_ancestors(out_path.parent, "output parent")
        out_stream.write(text)

    return (0 if report["status"] == "PASS" else 1), report


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp B 24 kHz mono PCM16 WAV QC guard")
    parser.add_argument("--wav", type=Path, default=None)
    parser.add_argument("--ref-wav", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = _parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2
    try:
        rc, _ = run_qc(args.wav, args.ref_wav, args.out, dry_run=bool(args.dry_run))
        return rc
    except (AudioQcError, OSError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
