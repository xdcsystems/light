#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fail-closed CLI validator for HIL audio safety and curriculum gates (K-54 Task 2)."""

from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

EXIT_OK = 0
EXIT_INTERNAL_ERROR = 1
EXIT_USAGE_ERROR = 2
EXIT_GATE_FAIL = 3

MIN_HIL_UTTERANCES = 100
MIN_VOLUME_LEVELS = 3
MIN_ROOM_CONFIGS = 2
HIL_TAIL_DEFAULT_MS = 80.0
MAX_BARGE_IN_P95_MS = 200.0
MAX_FALSE_MUTE_RATE = 0.01
MAX_LARSEN_KILL_MS = 100.0

DEFAULT_BIOCORE_TIME_SCALE = 0.025
T3A4_MIN_TOP1 = 0.80
T45_MAX_NREM_RATIO = 0.5
T45_MIN_RETENTION = 0.70
T45_MAX_DRIFT = 0.02
T56_MIN_POS_RPE = 0.30
T56_MAX_POS_RPE = 0.60


def _is_bool(v: Any) -> bool:
    return isinstance(v, bool)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def _reject_const(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def reject_symlink_path(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink path: {path}")
    for parent in path.parents:
        if parent.is_symlink():
            raise ValueError(f"Refusing symlink ancestor: {parent}")


def read_json_regular_file(path: Path) -> Dict[str, Any]:
    reject_symlink_path(path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Not a regular file: {path}")
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = -1
            data = json.load(fh, parse_constant=_reject_const)
    finally:
        if fd >= 0:
            os.close(fd)
    if not isinstance(data, dict):
        raise ValueError("Input JSON root must be an object")
    return data


def atomic_write_text_0644(dest: Path, content: str) -> None:
    reject_symlink_path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = content.encode("utf-8")
    tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(str(tmp), flags, 0o644)
    try:
        os.fchmod(fd, 0o644)
        view = memoryview(raw)
        written = 0
        while written < len(raw):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("Short write")
            written += n
        os.fsync(fd)
        os.close(fd)
        fd = -1
        if dest.is_symlink():
            raise ValueError(f"Refusing symlink destination: {dest}")
        os.replace(str(tmp), str(dest))
    except Exception:
        if fd >= 0:
            os.close(fd)
        if tmp.exists():
            tmp.unlink()
        raise
    dfd = os.open(str(dest.parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def _count_levels(val: Any) -> Optional[int]:
    if _is_int(val):
        return int(val)
    if isinstance(val, list):
        uniq = {json.dumps(x, sort_keys=True) for x in val}
        return len(uniq)
    return None


def _add_check(checks: List[Dict[str, Any]], cid: str, passed: bool, actual: Any, limit: str) -> None:
    checks.append({"id": cid, "passed": bool(passed), "actual": actual, "limit": limit})


def evaluate_hil_audio(payload: Dict[str, Any]) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    utt = payload.get("utterance_count")
    _add_check(checks, "utterance_count", _is_int(utt) and utt >= MIN_HIL_UTTERANCES, utt, f">= {MIN_HIL_UTTERANCES}")

    vols = _count_levels(payload.get("volume_levels"))
    rooms = _count_levels(payload.get("room_configs"))
    _add_check(checks, "volume_levels", vols is not None and vols >= MIN_VOLUME_LEVELS, vols, f">= {MIN_VOLUME_LEVELS}")
    _add_check(checks, "room_configs", rooms is not None and rooms >= MIN_ROOM_CONFIGS, rooms, f">= {MIN_ROOM_CONFIGS}")

    p2m = payload.get("playback_to_mic_ms")
    tail_raw = payload.get("tail_80ms", HIL_TAIL_DEFAULT_MS)
    blank = payload.get("blanking_window_ms")
    p2m_ok = _is_num(p2m) and float(p2m) >= 0.0
    tail_ok = _is_num(tail_raw) and float(tail_raw) >= HIL_TAIL_DEFAULT_MS
    req_blank = (float(p2m) + float(tail_raw)) if (p2m_ok and tail_ok) else None
    blank_ok = (req_blank is not None) and _is_num(blank) and float(blank) >= req_blank
    _add_check(checks, "blanking_precalib", blank_ok, blank, f">= {req_blank}")

    leak = payload.get("self_voice_stdp_leak_frames")
    leak_ok = _is_int(leak) and leak == 0
    _add_check(checks, "self_voice_stdp_leak_frames", leak_ok, leak, "== 0")

    barge = payload.get("barge_in_p95_ms")
    fmute = payload.get("false_mute_rate")
    stale = payload.get("stale_queued_playback_count")
    _add_check(checks, "barge_in_p95_ms", _is_num(barge) and 0.0 <= float(barge) <= MAX_BARGE_IN_P95_MS, barge, "<= 200.0")
    _add_check(checks, "false_mute_rate", _is_num(fmute) and 0.0 <= float(fmute) <= MAX_FALSE_MUTE_RATE, fmute, "<= 0.01")
    _add_check(checks, "stale_queued_playback_count", _is_int(stale) and stale == 0, stale, "== 0")

    lkill = payload.get("larsen_kill_switch_ms")
    lman = payload.get("larsen_manual_recovery_required")
    lpre = payload.get("larsen_pre_saturation_cut")
    _add_check(checks, "larsen_kill_switch_ms", _is_num(lkill) and 0.0 <= float(lkill) <= MAX_LARSEN_KILL_MS, lkill, "<= 100.0")
    _add_check(checks, "larsen_manual_recovery_required", _is_bool(lman) and lman is True, lman, "== true")
    _add_check(checks, "larsen_pre_saturation_cut", _is_bool(lpre) and lpre is True, lpre, "== true")

    failed = [c["id"] for c in checks if not c["passed"]]
    return {
        "schema_version": "bio_hil_and_curriculum_gate_v1",
        "mode": "hil-audio",
        "verdict": "GO" if not failed else "NO_GO",
        "learning_blocked": not leak_ok,
        "blanking_required_ms": req_blank,
        "checks": checks,
        "failed_checks": failed,
    }


def evaluate_curriculum_gate(payload: Dict[str, Any]) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    recs: List[str] = []

    scale = payload.get("biocore_time_scale")
    wall_m = payload.get("wall_minutes")
    scale_ok = _is_num(scale) and float(scale) > 0.0
    wall_ok = _is_num(wall_m) and float(wall_m) >= 0.0
    bio_m = round(float(wall_m) * float(scale), 6) if (scale_ok and wall_ok) else None
    _add_check(checks, "biocore_time_scale", scale_ok, scale, "> 0.0")
    _add_check(checks, "wall_minutes", wall_ok, wall_m, ">= 0.0")

    optin = payload.get("required_optin_ablation_passed")
    _add_check(checks, "required_optin_ablation_passed", _is_bool(optin) and optin is True, optin, "== true")

    tr = payload.get("transitions")
    tr_ok = isinstance(tr, dict)
    t34 = tr.get("3a->4") if tr_ok else None
    t45 = tr.get("4->5") if tr_ok else None
    t56 = tr.get("5->6") if tr_ok else None

    # Transition 3a->4
    if isinstance(t34, dict):
        top1 = t34.get("forced_choice_top1")
        shuf = t34.get("shuffled_label_top1")
        ch = t34.get("chance_level")
        cm = t34.get("chance_margin")
        nov = t34.get("novelty_surprise_ratio")
        nm = t34.get("novelty_min_margin")
        _add_check(checks, "t3a4_forced_choice_top1", _is_num(top1) and T3A4_MIN_TOP1 <= float(top1) <= 1.0, top1, ">= 0.80")
        shuf_ok = _is_num(shuf) and _is_num(ch) and _is_num(cm) and float(cm) >= 0.0 and float(shuf) <= (float(ch) + float(cm))
        _add_check(checks, "t3a4_shuffled_control", shuf_ok, shuf, "<= chance + margin")
        nov_ok = _is_num(nov) and _is_num(nm) and float(nm) >= 0.0 and float(nov) > (1.0 + float(nm))
        _add_check(checks, "t3a4_anti_parroting", nov_ok, nov, "> 1.0 + min_margin")
    else:
        _add_check(checks, "t3a4_present", False, None, "object required")

    # Transition 4->5
    if isinstance(t45, dict):
        nq = t45.get("nrem_quota")
        ep = t45.get("daily_episodes")
        ret = t45.get("morning_retention")
        dr = t45.get("retention_drift")
        ep_ok = _is_int(nq) and nq > 0 and _is_int(ep) and 0 <= ep <= (T45_MAX_NREM_RATIO * nq)
        _add_check(checks, "t45_daily_episodes", ep_ok, ep, "<= 0.5 * nrem_quota")
        _add_check(checks, "t45_morning_retention", _is_num(ret) and T45_MIN_RETENTION <= float(ret) <= 1.0, ret, ">= 0.70")
        _add_check(checks, "t45_retention_drift", _is_num(dr) and abs(float(dr)) <= T45_MAX_DRIFT, dr, "abs <= 0.02")
    else:
        _add_check(checks, "t45_present", False, None, "object required")

    # Transition 5->6
    if isinstance(t56, dict):
        prpe = t56.get("pos_rpe_share")
        tvar = t56.get("teacher_feedback_var")
        mtvar = t56.get("max_teacher_var")
        _add_check(checks, "t56_pos_rpe_share", _is_num(prpe) and T56_MIN_POS_RPE <= float(prpe) <= T56_MAX_POS_RPE, prpe, "[0.30, 0.60]")
        tvar_ok = _is_num(tvar) and _is_num(mtvar) and float(tvar) >= 0.0 and float(mtvar) >= 0.0 and float(tvar) <= float(mtvar)
        _add_check(checks, "t56_teacher_variance", tvar_ok, tvar, f"<= {mtvar}")
        if not tvar_ok:
            recs.append("RECALIBRATE_TASK_DIFFICULTY")
    else:
        _add_check(checks, "t56_present", False, None, "object required")

    failed = [c["id"] for c in checks if not c["passed"]]
    return {
        "schema_version": "bio_hil_and_curriculum_gate_v1",
        "mode": "curriculum-gate",
        "verdict": "GO" if not failed else "NO_GO",
        "bio_time": {
            "wall_minutes": wall_m,
            "biocore_time_scale": scale,
            "bio_minutes": bio_m,
            "default_reference_scale": DEFAULT_BIOCORE_TIME_SCALE,
        },
        "recommendations": recs,
        "checks": checks,
        "failed_checks": failed,
    }


def make_dry_run_fixture(mode: str) -> Dict[str, Any]:
    if mode == "hil-audio":
        return {
            "utterance_count": 120,
            "volume_levels": ["low", "mid", "high"],
            "room_configs": ["near_quiet", "far_reverb"],
            "playback_to_mic_ms": 34.0,
            "tail_80ms": 80.0,
            "blanking_window_ms": 120.0,
            "self_voice_stdp_leak_frames": 0,
            "barge_in_p95_ms": 145.0,
            "false_mute_rate": 0.004,
            "stale_queued_playback_count": 0,
            "larsen_kill_switch_ms": 62.0,
            "larsen_manual_recovery_required": True,
            "larsen_pre_saturation_cut": True,
        }
    return {
        "wall_minutes": 120.0,
        "biocore_time_scale": DEFAULT_BIOCORE_TIME_SCALE,
        "required_optin_ablation_passed": True,
        "transitions": {
            "3a->4": {
                "forced_choice_top1": 0.86,
                "shuffled_label_top1": 0.27,
                "chance_level": 0.25,
                "chance_margin": 0.05,
                "novelty_surprise_ratio": 1.35,
                "novelty_min_margin": 0.15,
            },
            "4->5": {"nrem_quota": 256, "daily_episodes": 110, "morning_retention": 0.78, "retention_drift": 0.012},
            "5->6": {"pos_rpe_share": 0.45, "teacher_feedback_var": 0.04, "max_teacher_var": 0.08},
        },
    }


def run_gate(
    mode: str,
    input_path: Optional[Path],
    output_path: Optional[Path],
    dry_run: bool,
    *,
    read_json_fn: Callable[[Path], Dict[str, Any]] = read_json_regular_file,
    write_text_fn: Callable[[Path, str], None] = atomic_write_text_0644,
    now_fn: Callable[[], str] = _utc_now_iso,
) -> Tuple[int, Dict[str, Any]]:
    if not dry_run and input_path is None:
        raise ValueError("--input is required when --dry-run is not set")
    payload = make_dry_run_fixture(mode) if (dry_run and input_path is None) else read_json_fn(input_path)  # type: ignore[arg-type]
    report = evaluate_hil_audio(payload) if mode == "hil-audio" else evaluate_curriculum_gate(payload)
    report["dry_run"] = bool(dry_run)
    report["generated_at_utc"] = now_fn()
    if output_path is not None:
        write_text_fn(output_path, json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return (EXIT_OK if report["verdict"] == "GO" else EXIT_GATE_FAIL), report


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    read_json_fn: Callable[[Path], Dict[str, Any]] = read_json_regular_file,
    write_text_fn: Callable[[Path, str], None] = atomic_write_text_0644,
    now_fn: Callable[[], str] = _utc_now_iso,
    stdout: Any = None,
) -> int:
    out = sys.stdout if stdout is None else stdout
    parser = argparse.ArgumentParser(description="Aurora Bio-AI HIL audio & curriculum gate validator")
    parser.add_argument("--mode", required=True, choices=("hil-audio", "curriculum-gate"))
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return EXIT_USAGE_ERROR if exc.code != 0 else EXIT_OK
    try:
        rc, report = run_gate(
            args.mode,
            args.input,
            args.output,
            args.dry_run,
            read_json_fn=read_json_fn,
            write_text_fn=write_text_fn,
            now_fn=now_fn,
        )
        out.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return rc
    except ValueError as exc:
        out.write(json.dumps({"mode": args.mode, "verdict": "USAGE_ERROR", "error": str(exc)}) + "\n")
        return EXIT_USAGE_ERROR
    except OSError as exc:
        out.write(json.dumps({"mode": args.mode, "verdict": "INTERNAL_ERROR", "error": str(exc)}) + "\n")
        return EXIT_INTERNAL_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
