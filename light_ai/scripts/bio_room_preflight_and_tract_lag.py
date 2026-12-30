#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Aurora Bio-AI K-61: room acoustic pre-flight and tract-lag calibration gate."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import stat
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

MAX_PREFLIGHT_DURATION_S = 600.0
SCHEMA_VERSION = 1


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {token}")


def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = val
    return out


def load_strict_json(raw: bytes) -> Dict[str, Any]:
    text = raw.decode("utf-8", errors="strict")
    obj = json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )
    if not isinstance(obj, dict):
        raise ValueError("JSON root must be an object")
    return obj


def canonical_sha256(payload: Dict[str, Any]) -> str:
    blob = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(blob).hexdigest()


def dump_strict_json(payload: Dict[str, Any]) -> bytes:
    text = json.dumps(
        payload,
        indent=2,
        sort_keys=True,
        allow_nan=False,
        ensure_ascii=True,
    )
    return (text + "\n").encode("ascii")


def _req_dict(obj: Dict[str, Any], key: str) -> Dict[str, Any]:
    if key not in obj or not isinstance(obj[key], dict):
        raise ValueError(f"missing or invalid object field: {key}")
    return obj[key]


def _req_str(obj: Dict[str, Any], key: str) -> str:
    if key not in obj or not isinstance(obj[key], str) or not obj[key].strip():
        raise ValueError(f"missing or empty string field: {key}")
    return obj[key].strip()


def _req_bool(obj: Dict[str, Any], key: str) -> bool:
    if key not in obj or not isinstance(obj[key], bool):
        raise ValueError(f"missing or non-bool field: {key}")
    return obj[key]


def _req_int(obj: Dict[str, Any], key: str, min_val: Optional[int] = None) -> int:
    if key not in obj:
        raise ValueError(f"missing int field: {key}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"non-int field: {key}")
    if min_val is not None and val < min_val:
        raise ValueError(f"field {key} below minimum {min_val}")
    return val


def _req_float(
    obj: Dict[str, Any],
    key: str,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    strict_min: bool = False,
) -> float:
    if key not in obj:
        raise ValueError(f"missing float field: {key}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"non-numeric field: {key}")
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"non-finite float field: {key}")
    if min_val is not None:
        if strict_min and num <= min_val:
            raise ValueError(f"field {key} must be > {min_val}")
        if not strict_min and num < min_val:
            raise ValueError(f"field {key} must be >= {min_val}")
    if max_val is not None and num > max_val:
        raise ValueError(f"field {key} must be <= {max_val}")
    return num


def _reject_symlink_ancestors(path: Path) -> None:
    if os.path.islink(path):
        raise ValueError(f"symlink refused: {path}")
    parent = path.parent
    if os.path.islink(parent):
        raise ValueError(f"symlink parent refused: {parent}")


def read_regular_file_bytes(path: Path, max_bytes: int = 4_194_304) -> bytes:
    _reject_symlink_ancestors(path)
    flags = (
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    )
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"not a regular file: {path}")
        if st.st_size > max_bytes:
            raise ValueError(f"input file exceeds max size: {st.st_size}")
        chunks: List[bytes] = []
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def atomic_write_0644(target: Path, data: bytes) -> None:
    _reject_symlink_ancestors(target)
    parent = target.parent
    if not parent.is_dir():
        raise ValueError(f"output parent is not a directory: {parent}")
    if os.path.lexists(target):
        st = os.lstat(target)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise ValueError(f"unsafe output target: {target}")
    flags = (
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    )
    fd = -1
    tmp_path: Optional[Path] = None
    last_exc: Optional[FileExistsError] = None
    for _ in range(16):
        cand = parent / f".{target.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
        try:
            fd = os.open(str(cand), flags, 0o600)
            tmp_path = cand
            break
        except FileExistsError as exc:
            last_exc = exc
            continue
    if fd < 0 or tmp_path is None:
        raise OSError(errno.EEXIST, f"failed to create temp file in {parent}") from last_exc
    try:
        view = memoryview(data)
        written = 0
        while written < len(data):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write during atomic_write_0644")
            written += n
        os.fchmod(fd, 0o644)
        os.fsync(fd)
    except Exception:
        os.close(fd)
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    os.close(fd)
    if os.path.lexists(target) and stat.S_ISLNK(os.lstat(target).st_mode):
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise ValueError(f"symlink appeared at output target: {target}")
    os.replace(tmp_path, target)
    dir_fd = os.open(
        str(parent),
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
    )
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def evaluate_room_preflight(
    payload: Dict[str, Any],
    *,
    clock_fn: Callable[[], str] = _utc_now_iso,
) -> Dict[str, Any]:
    spec = _req_dict(payload, "preregistered_spec")
    min_snr_05m = _req_float(spec, "min_snr_db_05m")
    min_snr_30m = _req_float(spec, "min_snr_db_30m")
    max_duration_s = _req_float(
        spec, "max_duration_s", min_val=0.0, max_val=MAX_PREFLIGHT_DURATION_S, strict_min=True
    )
    max_dc_offset = _req_float(spec, "max_dc_offset", min_val=0.0)
    max_rt60_s = _req_float(spec, "max_rt60_s", min_val=0.0, strict_min=True)

    mic_device_id = _req_str(payload, "mic_device_id")
    room_id = _req_str(payload, "room_id")
    session_invalidated = False
    if "previous_session" in payload and payload["previous_session"] is not None:
        prev = _req_dict(payload, "previous_session")
        prev_mic = _req_str(prev, "mic_device_id")
        prev_room = _req_str(prev, "room_id")
        if prev_mic != mic_device_id or prev_room != room_id:
            session_invalidated = True

    duration_s = _req_float(payload, "duration_s", min_val=0.0)
    alsa_agc_enabled = _req_bool(payload, "alsa_agc_enabled")
    alsa_denoise_enabled = _req_bool(payload, "alsa_denoise_enabled")
    xrun_count = _req_int(payload, "xrun_count", min_val=0)
    dc_offset = _req_float(payload, "dc_offset")
    clipping_samples = _req_int(payload, "clipping_samples", min_val=0)
    voiced_tail_rt60_s = _req_float(payload, "voiced_tail_rt60_s", min_val=0.0)
    noise_floor_rms = _req_float(payload, "noise_floor_rms", min_val=0.0, strict_min=True)

    meas = _req_dict(payload, "measurements_m")
    if "0.5" not in meas or "3.0" not in meas:
        raise ValueError("measurements_m must include both '0.5' and '3.0' entries")
    m05 = _req_dict(meas, "0.5")
    m30 = _req_dict(meas, "3.0")
    snr_05m_db = _req_float(m05, "speech_rms_db") - _req_float(m05, "noise_floor_db")
    snr_30m_db = _req_float(m30, "speech_rms_db") - _req_float(m30, "noise_floor_db")
    if not (math.isfinite(snr_05m_db) and math.isfinite(snr_30m_db)):
        raise ValueError("computed SNR is non-finite")

    checks: Dict[str, bool] = {
        "session_identity_ok": not session_invalidated,
        "duration_ok": duration_s <= max_duration_s,
        "snr_05m_ok": snr_05m_db >= min_snr_05m,
        "snr_30m_ok": snr_30m_db >= min_snr_30m,
        "alsa_agc_off": alsa_agc_enabled is False,
        "alsa_denoise_off": alsa_denoise_enabled is False,
        "xrun_ok": xrun_count == 0,
        "dc_offset_ok": abs(dc_offset) <= max_dc_offset,
        "clipping_ok": clipping_samples == 0,
        "rt60_ok": voiced_tail_rt60_s <= max_rt60_s,
    }
    failed_checks = sorted(name for name, ok in checks.items() if not ok)

    if session_invalidated:
        verdict = "SESSION_INVALIDATED"
    elif failed_checks:
        verdict = "ROOM_FIX_NEEDED"
    else:
        verdict = "PASS"

    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mode": "room-preflight",
        "timestamp_utc": clock_fn(),
        "verdict": verdict,
        "mic_device_id": mic_device_id,
        "room_id": room_id,
        "duration_s": duration_s,
        "snr_05m_db": snr_05m_db,
        "snr_30m_db": snr_30m_db,
        "alsa_agc_enabled": alsa_agc_enabled,
        "alsa_denoise_enabled": alsa_denoise_enabled,
        "xrun_count": xrun_count,
        "dc_offset": dc_offset,
        "clipping_samples": clipping_samples,
        "voiced_tail_rt60_s": voiced_tail_rt60_s,
        "session_noise_floor_rms": noise_floor_rms,
        "checks": checks,
        "failed_checks": failed_checks,
    }
    report["room_preflight_sha256"] = canonical_sha256(report)
    return report


def predict_lag_samples(points: Sequence[Tuple[int, float]], mono_ns: int) -> float:
    if isinstance(mono_ns, bool) or not isinstance(mono_ns, int):
        raise ValueError("mono_ns must be an int")
    if len(points) < 2:
        raise ValueError("at least 2 calibration points are required")
    if mono_ns <= points[0][0]:
        t0, y0 = points[0]
        t1, y1 = points[1]
    elif mono_ns >= points[-1][0]:
        t0, y0 = points[-2]
        t1, y1 = points[-1]
    else:
        t0, y0 = points[0]
        t1, y1 = points[1]
        for idx in range(len(points) - 1):
            a_t, a_y = points[idx]
            b_t, b_y = points[idx + 1]
            if a_t <= mono_ns <= b_t:
                t0, y0, t1, y1 = a_t, a_y, b_t, b_y
                break
    span = t1 - t0
    if span <= 0:
        raise ValueError("calibration points must have strictly increasing mono_ns")
    pred = y0 + (y1 - y0) * ((mono_ns - t0) / float(span))
    if not math.isfinite(pred):
        raise ValueError("predicted lag is non-finite")
    return pred


def evaluate_tract_lag(
    payload: Dict[str, Any],
    *,
    clock_fn: Callable[[], str] = _utc_now_iso,
) -> Dict[str, Any]:
    spec = _req_dict(payload, "preregistered_spec")
    sample_rate_hz = _req_int(spec, "sample_rate_hz", min_val=1)
    max_drift_ppm = _req_float(spec, "max_drift_ppm", min_val=0.0)
    max_recal_interval_s = _req_float(spec, "max_recal_interval_s", min_val=0.0, strict_min=True)
    dead_zone_margin_db = _req_float(spec, "dead_zone_margin_db", min_val=0.0)

    raw_pts = payload.get("calibration_points")
    if not isinstance(raw_pts, list) or len(raw_pts) < 2:
        raise ValueError("calibration_points must be a list with at least 2 entries")
    parsed_pts: List[Tuple[int, float]] = []
    for item in raw_pts:
        if not isinstance(item, dict):
            raise ValueError("each calibration point must be an object")
        t_ns = _req_int(item, "mono_ns", min_val=0)
        lag_s = _req_float(item, "measured_lag_samples")
        parsed_pts.append((t_ns, lag_s))

    parsed_pts.sort(key=lambda pair: pair[0])
    for idx in range(1, len(parsed_pts)):
        if parsed_pts[idx][0] <= parsed_pts[idx - 1][0]:
            raise ValueError("calibration_points must have strictly increasing unique mono_ns")

    resync_required = _req_bool(payload, "alsa_drift_guard_resync_required")
    t_start, lag_start = parsed_pts[0]
    t_end, lag_end = parsed_pts[-1]
    dt_s = (t_end - t_start) / 1e9
    if dt_s <= 0.0 or not math.isfinite(dt_s):
        raise ValueError("invalid calibration time span")

    if "current_mono_ns" in payload and payload["current_mono_ns"] is not None:
        current_mono_ns = _req_int(payload, "current_mono_ns", min_val=0)
        if current_mono_ns < t_end:
            raise ValueError("current_mono_ns cannot precede last calibration point")
        elapsed_s = (current_mono_ns - t_end) / 1e9
    else:
        elapsed_s = dt_s

    drift_samples_per_s = (lag_end - lag_start) / dt_s
    drift_ppm = (drift_samples_per_s / float(sample_rate_hz)) * 1e6
    drift_samples_per_min = drift_samples_per_s * 60.0
    if not (math.isfinite(drift_ppm) and math.isfinite(drift_samples_per_min)):
        raise ValueError("computed drift is non-finite")

    predicted_lag: Optional[float] = None
    if "query_mono_ns" in payload and payload["query_mono_ns"] is not None:
        q_ns = _req_int(payload, "query_mono_ns", min_val=0)
        predicted_lag = predict_lag_samples(parsed_pts, q_ns)

    diag_flag: Optional[bool] = None
    if "per_word_logrms_delta_db" in payload and payload["per_word_logrms_delta_db"] is not None:
        delta_db = _req_float(payload, "per_word_logrms_delta_db")
        diag_flag = abs(delta_db) <= dead_zone_margin_db

    checks: Dict[str, bool] = {
        "drift_ppm_ok": abs(drift_ppm) <= max_drift_ppm,
        "recal_interval_ok": elapsed_s <= max_recal_interval_s,
        "resync_clear": resync_required is False,
    }
    failed_checks = sorted(name for name, ok in checks.items() if not ok)
    verdict = "PASS" if not failed_checks else "RECALIBRATION_REQUIRED"

    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mode": "tract-lag",
        "timestamp_utc": clock_fn(),
        "verdict": verdict,
        "sample_rate_hz": sample_rate_hz,
        "calibration_point_count": len(parsed_pts),
        "session_tract_lag_samples": lag_end,
        "drift_ppm": drift_ppm,
        "drift_samples_per_min": drift_samples_per_min,
        "elapsed_since_last_cal_s": elapsed_s,
        "alsa_drift_guard_resync_required": resync_required,
        "predicted_lag_samples": predicted_lag,
        "file_level_zero_shift_ground_truth": True,
        "per_word_logrms_diagnostic_only": True,
        "logrms_dead_zone_diagnostic_flag": diag_flag,
        "checks": checks,
        "failed_checks": failed_checks,
    }
    report["tract_lag_sha256"] = canonical_sha256(report)
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aurora Bio-AI K-61 room preflight and tract-lag gate.")
    parser.add_argument("--mode", required=True, choices=("room-preflight", "tract-lag"))
    parser.add_argument("--input", required=True, help="Path to input JSON payload.")
    parser.add_argument("--output", help="Path to output JSON report (required unless --dry-run).")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate without writing --output.")
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    clock_fn: Callable[[], str] = _utc_now_iso,
    read_bytes_fn: Callable[[Path], bytes] = read_regular_file_bytes,
    write_fn: Callable[[Path, bytes], None] = atomic_write_0644,
) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    if not args.dry_run and not args.output:
        sys.stderr.write("error: --output is required unless --dry-run is set\n")
        return 2

    try:
        raw = read_bytes_fn(Path(args.input))
        payload = load_strict_json(raw)
        if args.mode == "room-preflight":
            report = evaluate_room_preflight(payload, clock_fn=clock_fn)
        else:
            report = evaluate_tract_lag(payload, clock_fn=clock_fn)
        encoded = dump_strict_json(report)
        if not args.dry_run and args.output:
            write_fn(Path(args.output), encoded)
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    sys.stdout.write(encoded.decode("ascii"))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
