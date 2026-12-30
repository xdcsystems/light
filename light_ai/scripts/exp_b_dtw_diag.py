#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Diagnostic-only narrow-band Sakoe-Chiba DTW for Experiment B seam drift analysis."""

from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import stat
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, TextIO, Tuple

SCHEMA_VERSION = 1
ALLOWED_BAND_FRAMES: Tuple[int, ...] = (1, 2)
DEFAULT_BAND_FRAMES = 2
DEFAULT_MAX_TRACT_LAG_MS = 20.0


class DtwDiagError(ValueError):
    """Fail-closed validation or safety contract error for DTW diagnostics."""


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _require_finite_float(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise DtwDiagError(f"{label} must be a finite number")
    out = float(val)
    if not math.isfinite(out):
        raise DtwDiagError(f"{label} must be finite")
    return out


def _reject_json_constant(token: str) -> Any:
    raise DtwDiagError(f"Non-standard JSON constant rejected: {token}")


def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    obj: Dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise DtwDiagError(f"Duplicate JSON key rejected: {key}")
        obj[key] = value
    return obj


def loads_strict_json(text: str, label: str = "input") -> Any:
    try:
        return json.loads(
            text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except DtwDiagError:
        raise
    except Exception as exc:
        raise DtwDiagError(f"Invalid JSON in {label}: {exc}") from exc


def read_regular_file_bytes(path: Path, label: str) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise DtwDiagError(f"Cannot open {label} (symlink or inaccessible): {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise DtwDiagError(f"{label} must be a regular file")
        chunks: List[bytes] = []
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def assert_path_no_symlink(out_path: Path, label: str = "json_out") -> None:
    parent = out_path.parent
    try:
        pst = os.lstat(str(parent))
    except OSError as exc:
        raise DtwDiagError(f"{label} parent directory missing or inaccessible: {exc}") from exc
    if stat.S_ISLNK(pst.st_mode) or not stat.S_ISDIR(pst.st_mode):
        raise DtwDiagError(f"{label} parent must be a real non-symlink directory")
    try:
        ost = os.lstat(str(out_path))
    except FileNotFoundError:
        return
    except OSError as exc:
        raise DtwDiagError(f"Cannot stat {label}: {exc}") from exc
    if stat.S_ISLNK(ost.st_mode) or not stat.S_ISREG(ost.st_mode):
        raise DtwDiagError(f"{label} must not be a symlink or non-regular file")


def atomic_write_json_0644(out_path: Path, payload: Mapping[str, Any], label: str = "json_out") -> None:
    assert_path_no_symlink(out_path, label)
    data = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    tmp_name = f".{out_path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    tmp_path = out_path.parent / tmp_name
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(str(tmp_path), flags, 0o644)
    moved = False
    try:
        view = memoryview(data)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("Short write")
            written += n
        os.fchmod(fd, 0o644)
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(str(tmp_path), str(out_path))
        moved = True
        dflags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        dfd = os.open(str(out_path.parent), dflags)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        if fd >= 0:
            os.close(fd)
        if not moved:
            try:
                os.unlink(str(tmp_path))
            except OSError:
                pass


def validate_sequence(seq: Any, label: str) -> Tuple[bool, int, List[Tuple[float, ...]]]:
    if not isinstance(seq, (list, tuple)) or len(seq) == 0:
        raise DtwDiagError(f"{label} must be a non-empty list of frames")
    first = seq[0]
    if isinstance(first, (list, tuple)):
        dim = len(first)
        if dim < 1:
            raise DtwDiagError(f"{label}[0] feature vector must be non-empty")
        frames: List[Tuple[float, ...]] = []
        for i, row in enumerate(seq):
            if not isinstance(row, (list, tuple)) or len(row) != dim:
                raise DtwDiagError(f"{label}[{i}] must be a feature vector of length {dim}")
            frames.append(tuple(_require_finite_float(v, f"{label}[{i}][{k}]") for k, v in enumerate(row)))
        return True, dim, frames
    frames_1d: List[Tuple[float, ...]] = [(_require_finite_float(v, f"{label}[{i}]"),) for i, v in enumerate(seq)]
    return False, 1, frames_1d


def sakoe_chiba_dtw(
    ref: Sequence[Any],
    cand: Sequence[Any],
    band_frames: int = DEFAULT_BAND_FRAMES,
) -> Dict[str, Any]:
    if not _is_strict_int(band_frames) or band_frames not in ALLOWED_BAND_FRAMES:
        raise DtwDiagError(f"band_frames must be strictly in {ALLOWED_BAND_FRAMES} (got {band_frames!r})")
    is_2d_r, dim_r, r_frames = validate_sequence(ref, "ref")
    is_2d_c, dim_c, c_frames = validate_sequence(cand, "cand")
    if is_2d_r != is_2d_c or dim_r != dim_c:
        raise DtwDiagError("ref and cand must share the same dimensionality and 1D/2D structure")
    n = len(r_frames)
    m = len(c_frames)
    if abs(n - m) > band_frames:
        raise DtwDiagError(f"|len(ref) - len(cand)| ({abs(n - m)}) exceeds band_frames ({band_frames})")

    dp: List[List[float]] = [[math.inf] * m for _ in range(n)]
    back: List[List[Optional[Tuple[int, int]]]] = [[None] * m for _ in range(n)]
    for i in range(n):
        j_lo = max(0, i - band_frames)
        j_hi = min(m, i + band_frames + 1)
        ri = r_frames[i]
        for j in range(j_lo, j_hi):
            dist = math.dist(ri, c_frames[j]) if is_2d_r else abs(ri[0] - c_frames[j][0])
            if i == 0 and j == 0:
                dp[0][0] = dist
                back[0][0] = None
                continue
            best_cost = math.inf
            best_pred: Optional[Tuple[int, int]] = None
            if i > 0 and j > 0 and dp[i - 1][j - 1] < best_cost:
                best_cost = dp[i - 1][j - 1]
                best_pred = (i - 1, j - 1)
            if i > 0 and abs((i - 1) - j) <= band_frames and dp[i - 1][j] < best_cost:
                best_cost = dp[i - 1][j]
                best_pred = (i - 1, j)
            if j > 0 and abs(i - (j - 1)) <= band_frames and dp[i][j - 1] < best_cost:
                best_cost = dp[i][j - 1]
                best_pred = (i, j - 1)
            dp[i][j] = dist + best_cost
            back[i][j] = best_pred

    total_cost = dp[n - 1][m - 1]
    if not math.isfinite(total_cost):
        raise DtwDiagError("No feasible Sakoe-Chiba alignment path")

    path: List[Tuple[int, int]] = []
    cur: Optional[Tuple[int, int]] = (n - 1, m - 1)
    while cur is not None:
        path.append(cur)
        cur = back[cur[0]][cur[1]]
    path.reverse()

    warps = [abs(i - j) for i, j in path]
    max_warp = max(warps)
    path_len = len(path)
    return {
        "band_frames": band_frames,
        "ref_frames": n,
        "cand_frames": m,
        "feature_dim": dim_r,
        "path_length": path_len,
        "max_abs_warp_frames": max_warp,
        "mean_abs_warp_frames": round(sum(warps) / float(path_len), 8),
        "dtw_total_cost": round(total_cost, 8),
        "dtw_cost_per_frame": round(total_cost / float(path_len), 8),
        "seam_drift_warning": bool(max_warp >= band_frames),
    }


def run_dtw_diagnostic(
    ref: Sequence[Any],
    cand: Sequence[Any],
    *,
    band_frames: int = DEFAULT_BAND_FRAMES,
    global_lag_ms: float = 0.0,
    max_tract_lag_ms: float = DEFAULT_MAX_TRACT_LAG_MS,
    use_as_acceptance_gate: bool = False,
) -> Dict[str, Any]:
    if not isinstance(use_as_acceptance_gate, bool):
        raise DtwDiagError("use_as_acceptance_gate must be a bool")
    if use_as_acceptance_gate:
        raise DtwDiagError("DTW is strictly diagnostic-only and cannot be used as an acceptance gate")
    lag_ms = _require_finite_float(global_lag_ms, "global_lag_ms")
    max_lag_ms = _require_finite_float(max_tract_lag_ms, "max_tract_lag_ms")
    if max_lag_ms < 0.0:
        raise DtwDiagError("max_tract_lag_ms must be >= 0.0")
    if abs(lag_ms) > max_lag_ms:
        raise DtwDiagError(f"|global_lag_ms| ({abs(lag_ms):.3f}) exceeds max_tract_lag_ms ({max_lag_ms:.3f})")

    metrics = sakoe_chiba_dtw(ref, cand, band_frames=band_frames)
    metrics.update(
        {
            "schema_version": SCHEMA_VERSION,
            "status": "DIAGNOSTIC_ONLY",
            "diagnostic_only": True,
            "acceptance_gate_eligible": False,
            "global_lag_ms": lag_ms,
            "max_tract_lag_ms": max_lag_ms,
        }
    )
    return metrics


def load_input_payload(path: Path) -> Dict[str, Any]:
    raw = read_regular_file_bytes(path, "input")
    obj = loads_strict_json(raw.decode("utf-8"), label=str(path))
    if not isinstance(obj, dict):
        raise DtwDiagError("Input JSON root must be an object")
    return obj


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnostic-only narrow-band Sakoe-Chiba DTW.")
    parser.add_argument("--input", required=True, help="Input JSON path containing ref and cand sequences.")
    parser.add_argument("--json-out", default="", help="Output JSON path (required unless --dry-run).")
    parser.add_argument("--band-frames", type=int, default=None, help="Sakoe-Chiba band width (1 or 2 only).")
    parser.add_argument("--global-lag-ms", type=float, default=None, help="Global envelope lag in ms.")
    parser.add_argument("--max-tract-lag-ms", type=float, default=None, help="Max allowed |global_lag_ms|.")
    parser.add_argument("--use-as-acceptance-gate", action="store_true", help="Forbidden flag; always fails closed.")
    parser.add_argument("--dry-run", action="store_true", help="Print diagnostic JSON to stdout without writing.")
    return parser.parse_args(argv)


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    loader: Callable[[Path], Dict[str, Any]] = load_input_payload,
    writer: Callable[[Path, Mapping[str, Any], str], None] = atomic_write_json_0644,
    runner: Callable[..., Dict[str, Any]] = run_dtw_diagnostic,
    stdout: Optional[TextIO] = None,
    stderr: Optional[TextIO] = None,
) -> int:
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr
    try:
        args = parse_args(argv)
        if args.use_as_acceptance_gate:
            raise DtwDiagError("DTW is strictly diagnostic-only and cannot be used as an acceptance gate")
        if not args.dry_run and not args.json_out:
            raise DtwDiagError("--json-out is required unless --dry-run is set")
        payload = loader(Path(args.input))
        if "ref" not in payload or "cand" not in payload:
            raise DtwDiagError("Input JSON must contain 'ref' and 'cand'")
        band = args.band_frames if args.band_frames is not None else payload.get("band_frames", DEFAULT_BAND_FRAMES)
        lag = args.global_lag_ms if args.global_lag_ms is not None else payload.get("global_lag_ms", 0.0)
        max_lag = (
            args.max_tract_lag_ms
            if args.max_tract_lag_ms is not None
            else payload.get("max_tract_lag_ms", DEFAULT_MAX_TRACT_LAG_MS)
        )
        use_gate = payload.get("use_as_acceptance_gate", False)
        report = runner(
            payload["ref"],
            payload["cand"],
            band_frames=band,
            global_lag_ms=lag,
            max_tract_lag_ms=max_lag,
            use_as_acceptance_gate=use_gate,
        )
        if args.dry_run:
            out_stream.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        else:
            writer(Path(args.json_out), report, "json_out")
        return 0
    except (DtwDiagError, OSError, UnicodeDecodeError) as exc:
        err_stream.write(f"ERROR: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
