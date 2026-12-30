#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Day-0 10-item Launch Readiness Review (LRR) and 72h morning digest (K-56 Task 2)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import secrets
import stat
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "bio_day0_lrr_and_72h_digest_v1"

EXIT_OK = 0
EXIT_BLOCKED = 1
EXIT_ERROR = 2

ALWAYS_HARD_BLOCKERS = (
    "kill9_pair_atomicity_verified",
    "nightly_fsm_and_kws_drill_passed",
    "hil_audio_passed",
    "memory_worst_case_post_fix1_passed",
    "exp_c2_b_d_signed_off",
    "stop_cock_and_offline_digest_ready",
)
CONDITIONAL_PLASTICITY_BLOCKERS = (
    "mali_twin_and_repeat_det_passed",
    "learning_ablation_passed",
)
DEFAULT_DIGEST_THRESHOLDS = {
    "max_share": 0.85,
    "max_rail_hours": 6.0,
    "max_rpe_rail_frac": 0.30,
    "min_speech_event_share": 0.05,
    "max_false_kws": 1.0,
}


class GateError(ValueError):
    """Fail-closed validation or I/O error."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _reject_json_constant(token: str) -> Any:
    raise GateError(f"Non-finite JSON constant rejected: {token}")


def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise GateError(f"Duplicate JSON key rejected: {key}")
        out[key] = val
    return out


def loads_strict_json(text: str, label: str = "input") -> Dict[str, Any]:
    try:
        obj = json.loads(text, parse_constant=_reject_json_constant, object_pairs_hook=_reject_duplicate_keys)
    except GateError:
        raise
    except (json.JSONDecodeError, TypeError) as exc:
        raise GateError(f"Invalid JSON in {label}: {exc}") from exc
    if not isinstance(obj, dict):
        raise GateError(f"JSON root in {label} must be an object")
    return obj


def _assert_no_symlink_ancestors(path: Path, label: str) -> None:
    raw = str(path)
    if not raw or "\x00" in raw:
        raise GateError(f"Invalid path for {label}")
    cur = Path(path.anchor) if path.is_absolute() else Path(".")
    parts = path.parts[1:] if path.is_absolute() else path.parts
    for part in parts:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            break
        if stat.S_ISLNK(st.st_mode):
            raise GateError(f"Symlink refused in {label}: {cur}")


def read_json_file(path: Path) -> Dict[str, Any]:
    _assert_no_symlink_ancestors(path, "input")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise GateError(f"Cannot open input {path}: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise GateError(f"Input is not a regular file: {path}")
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = -1
            text = fh.read()
    finally:
        if fd >= 0:
            os.close(fd)
    return loads_strict_json(text, str(path))


def write_text_atomic_0644(dest: Path, content: str) -> None:
    _assert_no_symlink_ancestors(dest.parent, "output parent")
    if os.path.lexists(dest):
        st = os.lstat(dest)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise GateError(f"Output target is symlink or non-regular: {dest}")
    if not dest.parent.exists():
        raise GateError(f"Output parent directory does not exist: {dest.parent}")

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
        raise GateError(f"Failed to create unique temp file in {dest.parent}")

    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fd = -1
            fh.write(content)
            fh.flush()
            os.fchmod(fh.fileno(), 0o644)
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
        tmp_path = None
        dir_fd = os.open(dest.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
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


def _req_bool(obj: Dict[str, Any], key: str) -> bool:
    if key not in obj or not isinstance(obj[key], bool):
        raise GateError(f"Field '{key}' must be bool")
    return obj[key]


def _req_int(obj: Dict[str, Any], key: str, min_val: int = 0) -> int:
    if key not in obj:
        raise GateError(f"Missing int field: {key}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise GateError(f"Field '{key}' must be int >= {min_val}")
    return val


def _req_float(
    obj: Dict[str, Any],
    key: str,
    min_val: Optional[float] = 0.0,
    max_val: Optional[float] = None,
) -> float:
    if key not in obj:
        raise GateError(f"Missing numeric field: {key}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise GateError(f"Field '{key}' must be finite number")
    num = float(val)
    if not math.isfinite(num):
        raise GateError(f"Field '{key}' must be finite")
    if min_val is not None and num < min_val:
        raise GateError(f"Field '{key}' must be >= {min_val}")
    if max_val is not None and num > max_val:
        raise GateError(f"Field '{key}' must be <= {max_val}")
    return num


def evaluate_day0_lrr(data: Dict[str, Any], generated_at_utc: Optional[str] = None) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise GateError("LRR payload must be an object")
    plasticity = _req_bool(data, "plasticity_requested")
    hierarchy_rec = _req_bool(data, "degradation_hierarchy_recorded")

    hard_failed: List[str] = []
    active_guards: List[str] = []
    checks: Dict[str, str] = {}

    for item in ALWAYS_HARD_BLOCKERS:
        ok = _req_bool(data, item)
        checks[item] = "PASS" if ok else "FAIL_HARD"
        if not ok:
            hard_failed.append(item)

    for item in CONDITIONAL_PLASTICITY_BLOCKERS:
        ok = _req_bool(data, item)
        if ok:
            checks[item] = "PASS"
        elif plasticity:
            checks[item] = "FAIL_HARD"
            hard_failed.append(item)
        else:
            checks[item] = "WAIVED_GUARD"
            active_guards.append(f"da_stdp_gate_off:{item}")

    rt_ok = _req_bool(data, "rt_p99_mixed_passed")
    if rt_ok:
        checks["rt_p99_mixed_passed"] = "PASS"
    else:
        checks["rt_p99_mixed_passed"] = "WAIVED_GUARD"
        active_guards.append("DegradedSlowTime")

    therm_ok = _req_bool(data, "thermal_burnin_passed")
    if therm_ok:
        checks["thermal_burnin_passed"] = "PASS"
    elif hierarchy_rec:
        checks["thermal_burnin_passed"] = "WAIVED_GUARD"
        active_guards.append("ThermalDegradationHierarchy")
    else:
        checks["thermal_burnin_passed"] = "FAIL_HARD"
        hard_failed.append("thermal_burnin_passed")

    if hard_failed:
        verdict = "NO_GO"
    elif active_guards:
        verdict = "LAUNCH_GUARDED"
    else:
        verdict = "LAUNCH_FULL"

    da_stdp_allowed = bool(plasticity and not hard_failed)
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "day0-lrr",
        "generated_at_utc": generated_at_utc or _utc_now_iso(),
        "verdict": verdict,
        "plasticity_requested": plasticity,
        "degradation_hierarchy_recorded": hierarchy_rec,
        "da_stdp_gate": 1 if da_stdp_allowed else 0,
        "da_stdp_gate_allowed": da_stdp_allowed,
        "hard_blockers_failed": hard_failed,
        "active_guards": active_guards,
        "checks": checks,
    }


def _parse_digest_thresholds(data: Dict[str, Any]) -> Dict[str, float]:
    thr = dict(DEFAULT_DIGEST_THRESHOLDS)
    if "thresholds" not in data:
        return thr
    raw = data["thresholds"]
    if not isinstance(raw, dict):
        raise GateError("thresholds must be an object")
    for k, (lo, hi) in (
        ("max_share", (0.0, 1.0)),
        ("max_rail_hours", (0.0, None)),
        ("max_rpe_rail_frac", (0.0, 1.0)),
        ("min_speech_event_share", (0.0, 1.0)),
        ("max_false_kws", (0.0, None)),
    ):
        if k in raw:
            thr[k] = _req_float(raw, k, min_val=lo, max_val=hi)
    return thr


def evaluate_digest_72h(data: Dict[str, Any], generated_at_utc: Optional[str] = None) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise GateError("Digest payload must be an object")
    thr = _parse_digest_thresholds(data)

    win_share = _req_float(data, "max_channel_win_share", 0.0, 1.0)
    starv_ticks = _req_int(data, "max_starvation_ticks", 0)
    rail_hours = _req_float(data, "homeo_bus_rail_hours", 0.0)
    seizure_cnt = _req_int(data, "seizure_guard_count", 0)
    silence_cnt = _req_int(data, "silence_guard_count", 0)
    replayed = _req_int(data, "replayed_episodes", 0)
    ret_nights = _req_int(data, "retention_below_band_consecutive_nights", 0)
    rpe_rail = _req_float(data, "rpe_rail_clamped_fraction", 0.0, 1.0)
    speech_share = _req_float(data, "speech_event_share", 0.0, 1.0)
    false_kws = _req_float(data, "false_kws_wakes_per_hour", 0.0)

    flags: List[str] = []
    reasons: List[str] = []

    if win_share > thr["max_share"] or starv_ticks > 4:
        flags.append("bg_arbiter_stickiness")
        reasons.append("bg_channel_share_or_starvation_exceeded")

    if rail_hours >= thr["max_rail_hours"] or seizure_cnt > 0 or silence_cnt > 0:
        flags.append("cortex_excitability_anomaly")
        reasons.append("homeo_rail_or_seizure_silence_guard_triggered")

    if replayed == 0 or ret_nights >= 2:
        flags.append("silent_consolidation_failure")
        reasons.append("zero_replayed_episodes_or_retention_drop_2_nights")

    if (rpe_rail > thr["max_rpe_rail_frac"] and speech_share < thr["min_speech_event_share"]) or (
        false_kws > thr["max_false_kws"]
    ):
        flags.append("room_novelty_saturation")
        reasons.append("rpe_rail_on_low_speech_or_false_kws_exceeded")

    critical = seizure_cnt > 0 or silence_cnt > 0 or ("silent_consolidation_failure" in flags) or (len(flags) >= 2)
    if not flags:
        status = "HEALTHY"
        rec = "continue_nominal_monitoring"
    elif critical:
        status = "INTERVENE_FREEZE"
        rec = "freeze_plasticity_and_escalate"
    else:
        status = "WATCH"
        rec = "inspect_flagged_pattern_keep_running"

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "digest-72h",
        "generated_at_utc": generated_at_utc or _utc_now_iso(),
        "status": status,
        "flags": flags,
        "reasons": reasons,
        "recommended_action": rec,
        "thresholds_used": thr,
    }


def make_dry_run_payload(mode: str) -> Dict[str, Any]:
    if mode == "day0-lrr":
        out: Dict[str, Any] = {
            "plasticity_requested": True,
            "degradation_hierarchy_recorded": True,
            "rt_p99_mixed_passed": True,
            "thermal_burnin_passed": True,
        }
        for k in ALWAYS_HARD_BLOCKERS + CONDITIONAL_PLASTICITY_BLOCKERS:
            out[k] = True
        return out
    return {
        "max_channel_win_share": 0.42,
        "max_starvation_ticks": 2,
        "homeo_bus_rail_hours": 0.5,
        "seizure_guard_count": 0,
        "silence_guard_count": 0,
        "replayed_episodes": 24,
        "retention_below_band_consecutive_nights": 0,
        "rpe_rail_clamped_fraction": 0.05,
        "speech_event_share": 0.25,
        "false_kws_wakes_per_hour": 0.2,
    }


def run_tool(
    mode: str,
    input_path: Optional[Path] = None,
    out_path: Optional[Path] = None,
    *,
    dry_run: bool = False,
    read_json_fn: Optional[Callable[[Path], Dict[str, Any]]] = None,
    write_text_fn: Optional[Callable[[Path, str], None]] = None,
    now_fn: Optional[Callable[[], str]] = None,
    stdout: Optional[io.TextIOBase] = None,
) -> Tuple[int, Dict[str, Any]]:
    if mode not in ("day0-lrr", "digest-72h"):
        raise GateError(f"Unsupported mode: {mode}")
    reader = read_json_fn or read_json_file
    writer = write_text_fn or write_text_atomic_0644
    clock = now_fn or _utc_now_iso
    out_stream = stdout if stdout is not None else sys.stdout

    if input_path is not None:
        payload = reader(input_path)
    elif dry_run:
        payload = make_dry_run_payload(mode)
    else:
        raise GateError("Either --input or --dry-run must be provided")

    report = evaluate_day0_lrr(payload, clock()) if mode == "day0-lrr" else evaluate_digest_72h(payload, clock())
    text = json.dumps(report, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"

    if out_path is not None and not dry_run:
        writer(out_path, text)
    else:
        if out_path is not None and dry_run:
            _assert_no_symlink_ancestors(out_path.parent, "output parent")
        out_stream.write(text)

    if mode == "day0-lrr":
        return (EXIT_BLOCKED if report["verdict"] == "NO_GO" else EXIT_OK), report
    return (EXIT_BLOCKED if report["status"] == "INTERVENE_FREEZE" else EXIT_OK), report


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day-0 LRR and 72h morning digest validator")
    parser.add_argument("--mode", choices=("day0-lrr", "digest-72h"), required=True)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = _parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_ERROR
    try:
        rc, _ = run_tool(args.mode, args.input, args.out, dry_run=bool(args.dry_run))
        return rc
    except (GateError, OSError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
