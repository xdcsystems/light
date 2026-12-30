#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Phase-invariant RMS-envelope lag aligner for phase-free neural vocoders (Exp B)."""

from __future__ import annotations

import argparse
from array import array
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import secrets
import stat
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, TextIO, Tuple
import wave

MIN_OVERLAP_FRAMES = 4
LOG_COMPRESS_EPS = 1.0e-6
ZERO_ENERGY_EPS = 1.0e-18


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _finite(v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError("Numeric value must be a finite real number")
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError("Non-finite value (NaN/Inf) rejected")
    return fv


def _validate_samples(samples: Sequence[float], name: str) -> List[float]:
    out = [_finite(x) for x in samples]
    if not out:
        raise ValueError(f"{name} must be non-empty")
    return out


def compute_rms_envelope(
    samples: Sequence[float],
    win_samples: int = 48,
    hop_samples: int = 24,
    log_compress: bool = False,
) -> List[float]:
    """Compute per-frame RMS envelope (2 ms window / 1 ms hop at 24 kHz by default)."""
    if not _is_int(win_samples) or win_samples <= 0 or not _is_int(hop_samples) or hop_samples <= 0:
        raise ValueError("win_samples and hop_samples must be positive ints")
    if not isinstance(log_compress, bool):
        raise ValueError("log_compress must be bool")
    vals = _validate_samples(samples, "samples")
    n = len(vals)
    if n < win_samples:
        raise ValueError(f"Signal too short ({n} < {win_samples})")
    inv_w = 1.0 / float(win_samples)
    env: List[float] = []
    for start in range(0, n - win_samples + 1, hop_samples):
        acc = 0.0
        for idx in range(start, start + win_samples):
            v = vals[idx]
            acc += v * v
        rms = math.sqrt(acc * inv_w)
        env.append(math.log(rms + LOG_COMPRESS_EPS) if log_compress else rms)
    return env


def _pearson(a: Sequence[float], a0: int, b: Sequence[float], b0: int, length: int) -> Optional[float]:
    inv_n = 1.0 / float(length)
    ma = sum(a[a0 + i] for i in range(length)) * inv_n
    mb = sum(b[b0 + i] for i in range(length)) * inv_n
    num = va = vb = 0.0
    for i in range(length):
        da = a[a0 + i] - ma
        db = b[b0 + i] - mb
        num += da * db
        va += da * da
        vb += db * db
    den = math.sqrt(va * vb)
    if not math.isfinite(den) or den <= ZERO_ENERGY_EPS:
        return None
    return num / den


def estimate_envelope_lag_samples(
    ref_samples: Sequence[float],
    cand_samples: Sequence[float],
    sample_rate: int = 24000,
    max_lag_ms: float = 25.0,
    win_samples: int = 48,
    hop_samples: int = 24,
    log_compress: bool = False,
) -> Dict[str, Any]:
    """Estimate phase-invariant lag via RMS-envelope Pearson xcorr (+L means cand delayed by L)."""
    if not _is_int(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive int")
    max_lag_val = _finite(max_lag_ms)
    if max_lag_val < 0.0:
        raise ValueError("max_lag_ms must be non-negative")
    ref = _validate_samples(ref_samples, "ref_samples")
    cand = _validate_samples(cand_samples, "cand_samples")
    if sum(x * x for x in ref) <= ZERO_ENERGY_EPS or sum(x * x for x in cand) <= ZERO_ENERGY_EPS:
        raise ValueError("Zero-energy signal rejected")
    env_r = compute_rms_envelope(ref, win_samples, hop_samples, log_compress)
    env_c = compute_rms_envelope(cand, win_samples, hop_samples, log_compress)
    if len(env_r) < MIN_OVERLAP_FRAMES or len(env_c) < MIN_OVERLAP_FRAMES:
        raise ValueError("Envelope too short for lag estimation")

    max_f = int(math.floor((max_lag_val * float(sample_rate)) / 1000.0)) // hop_samples
    best_r: Optional[float] = None
    best_f = 0
    for fl in range(-max_f, max_f + 1):
        rs, cs = (0, fl) if fl >= 0 else (-fl, 0)
        ov = min(len(env_r) - rs, len(env_c) - cs)
        if ov < MIN_OVERLAP_FRAMES:
            continue
        r = _pearson(env_r, rs, env_c, cs, ov)
        if r is None:
            continue
        if best_r is None or r > best_r + 1.0e-12:
            best_r, best_f = r, fl
        elif abs(r - best_r) <= 1.0e-12 and (abs(fl) < abs(best_f) or (abs(fl) == abs(best_f) and fl < best_f)):
            best_r, best_f = r, fl
    if best_r is None:
        raise ValueError("Constant or degenerate envelope; correlation undefined")

    lag_s = best_f * hop_samples
    r0, c0 = (0, lag_s) if lag_s >= 0 else (-lag_s, 0)
    ov_s = min(len(ref) - r0, len(cand) - c0)
    if ov_s <= 0:
        raise ValueError("No overlapping sample slice after alignment")
    return {
        "lag_samples": lag_s,
        "lag_ms": (float(lag_s) * 1000.0) / float(sample_rate),
        "peak_corr": max(0.0, min(1.0, best_r)),
        "sample_rate": sample_rate,
        "win_samples": win_samples,
        "hop_samples": hop_samples,
        "log_compress": log_compress,
        "max_lag_ms": max_lag_val,
        "overlap_samples": ov_s,
        "aligned_ref_slice": ref[r0 : r0 + ov_s],
        "aligned_cand_slice": cand[c0 : c0 + ov_s],
    }


def load_wav_mono_float(path: Path) -> Tuple[List[float], int]:
    try:
        lst = os.lstat(str(path))
    except OSError as exc:
        raise ValueError(f"Cannot lstat WAV: {path}") from exc
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
        raise ValueError(f"WAV must be regular non-symlink file: {path}")
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Opened WAV fd is not regular file: {path}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            with wave.open(fh, "rb") as wf:
                if wf.getcomptype() != "NONE" or wf.getnchannels() != 1 or wf.getnframes() <= 0:
                    raise ValueError("WAV must be uncompressed mono with >0 frames")
                sr, sw, raw = wf.getframerate(), wf.getsampwidth(), wf.readframes(wf.getnframes())
        if sw == 2:
            pcm = array("h")
            pcm.frombytes(raw)
            if sys.byteorder == "big":
                pcm.byteswap()
            return [float(s) / 32768.0 for s in pcm], sr
        if sw == 1:
            return [(float(b) - 128.0) / 128.0 for b in raw], sr
        if sw == 4:
            pcm32 = array("i")
            pcm32.frombytes(raw)
            if sys.byteorder == "big":
                pcm32.byteswap()
            return [float(s) / 2147483648.0 for s in pcm32], sr
        raise ValueError(f"Unsupported PCM width: {sw}")
    finally:
        if fd >= 0:
            os.close(fd)


def assert_output_target_safe(out_path: Path) -> None:
    parent = out_path.parent
    try:
        pst = os.lstat(str(parent))
    except OSError as exc:
        raise ValueError(f"Output parent missing: {parent}") from exc
    if stat.S_ISLNK(pst.st_mode) or not stat.S_ISDIR(pst.st_mode):
        raise ValueError(f"Output parent must be real directory: {parent}")
    try:
        ost = os.lstat(str(out_path))
    except FileNotFoundError:
        return
    except OSError as exc:
        raise ValueError(f"Cannot lstat output: {out_path}") from exc
    if stat.S_ISLNK(ost.st_mode) or not stat.S_ISREG(ost.st_mode):
        raise ValueError(f"Output target must not be symlink/special: {out_path}")


def atomic_write_json_0644(out_path: Path, payload: Dict[str, Any]) -> None:
    assert_output_target_safe(out_path)
    data = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    tmp_path: Optional[Path] = None
    fd = -1
    for _ in range(16):
        cand = out_path.parent / f".{out_path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
        try:
            fd = os.open(str(cand), flags, 0o644)
            tmp_path = cand
            break
        except FileExistsError:
            continue
    if fd < 0 or tmp_path is None:
        raise OSError(f"Cannot allocate unique temp file in {out_path.parent}")
    try:
        os.fchmod(fd, 0o644)
        view = memoryview(data)
        pos = 0
        while pos < len(data):
            n = os.write(fd, view[pos:])
            if n <= 0:
                raise OSError("Short write on temp JSON")
            pos += n
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(str(tmp_path), str(out_path))
        tmp_path = None
        dfd = os.open(str(out_path.parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        if fd >= 0:
            os.close(fd)
        if tmp_path is not None:
            try:
                os.unlink(str(tmp_path))
            except OSError:
                pass


@dataclass(frozen=True)
class AlignDeps:
    load_wav_fn: Callable[[Path], Tuple[List[float], int]] = load_wav_mono_float
    write_json_fn: Callable[[Path, Dict[str, Any]], None] = atomic_write_json_0644
    check_output_fn: Callable[[Path], None] = assert_output_target_safe
    stdout: TextIO = sys.stdout
    stderr: TextIO = sys.stderr


def run_cli_align(
    ref_path: Path,
    cand_path: Path,
    json_out: Optional[Path],
    max_lag_ms: float = 25.0,
    win_samples: int = 48,
    hop_samples: int = 24,
    log_compress: bool = False,
    dry_run: bool = False,
    deps: Optional[AlignDeps] = None,
) -> Tuple[int, Optional[Dict[str, Any]]]:
    active = deps if deps is not None else AlignDeps()
    if json_out is None and not dry_run:
        active.stderr.write("error: --json-out required unless --dry-run\n")
        return 2, None
    try:
        if json_out is not None:
            active.check_output_fn(json_out)
        ref_s, ref_sr = active.load_wav_fn(ref_path)
        cand_s, cand_sr = active.load_wav_fn(cand_path)
        if ref_sr != cand_sr:
            raise ValueError(f"Sample rate mismatch: {ref_sr} vs {cand_sr}")
        res = estimate_envelope_lag_samples(ref_s, cand_s, ref_sr, max_lag_ms, win_samples, hop_samples, log_compress)
        summary = {k: v for k, v in res.items() if not k.startswith("aligned_")}
        summary["dry_run"] = dry_run
        if not dry_run and json_out is not None:
            active.write_json_fn(json_out, summary)
        active.stdout.write(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return 0, summary
    except (ValueError, OSError, wave.Error) as exc:
        active.stderr.write(f"error: {exc}\n")
        return 1, None


def main(argv: Optional[Sequence[str]] = None, deps: Optional[AlignDeps] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase-invariant RMS-envelope lag aligner (Exp B).")
    parser.add_argument("--ref", required=True)
    parser.add_argument("--cand", required=True)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--max-lag-ms", type=float, default=25.0)
    parser.add_argument("--win-samples", type=int, default=48)
    parser.add_argument("--hop-samples", type=int, default=24)
    parser.add_argument("--log-compress", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    err = deps.stderr if deps is not None else sys.stderr
    if not str(args.ref).strip() or not str(args.cand).strip() or (args.json_out is not None and not str(args.json_out).strip()):
        err.write("error: empty path argument\n")
        return 2
    out_p = Path(args.json_out) if args.json_out is not None else None
    code, _ = run_cli_align(
        Path(args.ref), Path(args.cand), out_p, args.max_lag_ms,
        args.win_samples, args.hop_samples, bool(args.log_compress), bool(args.dry_run), deps=deps,
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
