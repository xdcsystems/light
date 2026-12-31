#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Thin CoolPi wrappers for Day-0 T5/T7/T8 and SHA-256 DAG manifest assembly."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import stat
import subprocess
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bio_consolidation_3cycle_runner as t5_eval  # noqa: E402
import bio_day0_dag_orchestrator as dag_eval  # noqa: E402
import bio_day0_lrr_and_72h_digest as t8_eval  # noqa: E402
import bio_room_preflight_and_tract_lag as t7_eval  # noqa: E402
import run_day0_t3_burnin as t3_runner  # noqa: E402

SCHEMA_VERSION = "day0_dag_wrapper_v1"
DEFAULT_EMMC_DEV = "mmcblk0"
DEFAULT_CMD_TIMEOUT_S = 1800.0
_DEV_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_HASH_CHUNK_BYTES = 65536


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _dump_canonical_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=True) + "\n"


def _normalize_sha256(val: Any, label: str) -> str:
    if not isinstance(val, str):
        raise ValueError(f"{label} must be a 64-hex string")
    low = val.strip().lower()
    if not dag_eval.SHA256_RE.match(low):
        raise ValueError(f"{label} is not a valid 64-hex sha256: {val!r}")
    return low


def sha256_regular_file(path: Path, label: str = "file") -> str:
    """Compute lowercase SHA-256 of a regular non-symlink file outside /tmp."""
    checked = t3_runner.validate_no_tmp_and_no_symlink(path, label)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(str(checked), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} is not a regular file: {checked}")
        hasher = hashlib.sha256()
        while True:
            chunk = os.read(fd, _HASH_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
        return hasher.hexdigest().lower()
    finally:
        os.close(fd)


def read_strict_json_file(path: Path, label: str) -> Dict[str, Any]:
    """Read a regular non-symlink JSON object outside /tmp with strict parsing."""
    checked = t3_runner.validate_no_tmp_and_no_symlink(path, label)
    raw = t3_runner.read_text_nofollow(checked)
    obj = dag_eval.loads_strict_json(raw)
    if not isinstance(obj, dict):
        raise ValueError(f"{label} must contain a top-level JSON object: {checked}")
    return obj


def read_emmc_major(emmc_dev: str) -> int:
    """Read Linux block device major number from /sys/block/<dev>/dev (fail-closed)."""
    if not _DEV_NAME_RE.match(emmc_dev) or emmc_dev in (".", "..") or ".." in emmc_dev:
        raise ValueError(f"Invalid block device name: {emmc_dev!r}")
    dev_file = Path("/sys/block") / emmc_dev / "dev"
    raw = t3_runner.read_text_nofollow(dev_file).strip()
    parts = raw.split(":")
    if len(parts) != 2:
        raise RuntimeError(f"Malformed dev major:minor in {dev_file}: {raw!r}")
    major = int(parts[0])
    if major < 0:
        raise RuntimeError(f"Negative device major in {dev_file}: {major}")
    return major


def ensure_bridge_inactive(
    unit_state_fn: Callable[[str], str] = t3_runner.default_unit_active_state,
    unit: str = t3_runner.BRIDGE_UNIT,
) -> str:
    """Fail-closed unless aurora-bridge.service is strictly inactive."""
    state = unit_state_fn(unit)
    if state != "inactive":
        raise RuntimeError(
            f"{unit} must be strictly inactive before live Day-0 execution (got {state!r})"
        )
    return state


def ensure_output_safe(
    out_path: Path,
    label: str,
    *,
    emmc_dev: str = DEFAULT_EMMC_DEV,
    check_emmc: bool = True,
    emmc_major_fn: Optional[Callable[[str], int]] = None,
) -> Path:
    """Validate path is outside /tmp, has no symlinks, and parent is not on eMMC."""
    checked = t3_runner.validate_no_tmp_and_no_symlink(out_path, label)
    parent = checked.parent
    if not parent.exists() or not parent.is_dir():
        raise ValueError(f"{label} parent directory does not exist: {parent}")
    if check_emmc:
        major_fn = emmc_major_fn if emmc_major_fn is not None else read_emmc_major
        emmc_major = major_fn(emmc_dev)
        t3_runner.verify_paths_not_on_device_major(
            (parent,), emmc_major, required_paths=(parent,)
        )
    return checked


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        try:
            proc.terminate()
        except OSError:
            return
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass


def run_command_guarded(
    argv: Sequence[str],
    *,
    timeout_s: float = DEFAULT_CMD_TIMEOUT_S,
    clock_fn: Callable[[], datetime] = _utc_now,
) -> Dict[str, Any]:
    """Run an argv command without shell=True, with timeout and SIGINT/SIGTERM cleanup."""
    if not argv or any(not isinstance(a, str) or not a for a in argv):
        raise ValueError("argv must be a non-empty sequence of non-empty strings")
    if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0.0:
        raise ValueError(f"timeout_s must be a finite positive number: {timeout_s!r}")

    start_dt = clock_fn()
    proc = subprocess.Popen(
        list(argv),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    interrupted_sig: List[int] = []

    def _handle_sig(signum: int, _frame: Any) -> None:
        interrupted_sig.append(signum)
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                pass

    is_main_thread = threading.current_thread() is threading.main_thread()
    prev_int = signal.getsignal(signal.SIGINT) if is_main_thread else None
    prev_term = signal.getsignal(signal.SIGTERM) if is_main_thread else None
    try:
        if is_main_thread:
            signal.signal(signal.SIGINT, _handle_sig)
            signal.signal(signal.SIGTERM, _handle_sig)
        try:
            stdout_txt, stderr_txt = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            _terminate_process_group(proc)
            raise RuntimeError(
                f"Command timed out after {timeout_s:.1f}s: {argv[0]}"
            ) from exc
    finally:
        try:
            if proc.poll() is None:
                _terminate_process_group(proc)
        finally:
            if is_main_thread:
                signal.signal(signal.SIGINT, prev_int)
                signal.signal(signal.SIGTERM, prev_term)

    end_dt = clock_fn()
    if end_dt <= start_dt:
        end_dt = start_dt + timedelta(seconds=1)

    if interrupted_sig:
        raise RuntimeError(f"Command interrupted by signal {interrupted_sig[0]}: {argv[0]}")
    if proc.returncode != 0:
        tail = (stderr_txt or stdout_txt or "").strip()[-400:]
        raise RuntimeError(
            f"Command exited with code {proc.returncode}: {argv[0]} ({tail})"
        )
    return {
        "argv": list(argv),
        "returncode": int(proc.returncode),
        "start_ts_utc": _format_utc(start_dt),
        "end_ts_utc": _format_utc(end_dt),
    }


def _parse_kv_paths(specs: Sequence[str], label: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in specs:
        if "=" in item:
            key, raw_path = item.split("=", 1)
            key = key.strip()
            raw_path = raw_path.strip()
        else:
            raw_path = item.strip()
            key = Path(raw_path).name
        if not key or not raw_path:
            raise ValueError(f"Invalid {label} specification: {item!r}")
        if key in out:
            raise ValueError(f"Duplicate {label} key: {key!r}")
        out[key] = sha256_regular_file(Path(raw_path), f"{label}:{key}")
    return out


def _parse_utc_iso(ts: str, label: str) -> datetime:
    if not isinstance(ts, str) or not ts.strip():
        raise ValueError(f"{label} must be a non-empty UTC ISO-8601 string")
    raw = ts.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"Malformed UTC ISO-8601 {label}: {ts!r}") from exc
    if dt.tzinfo is None or dt.utcoffset() != timedelta(0):
        raise ValueError(f"{label} must be UTC (Z or +00:00): {ts!r}")
    return dt


def _resolve_timestamps(
    start_ts: Optional[str],
    end_ts: Optional[str],
    cmd_meta: Optional[Dict[str, Any]],
    clock_fn: Callable[[], datetime],
) -> Tuple[str, str]:
    if cmd_meta is not None:
        return str(cmd_meta["start_ts_utc"]), str(cmd_meta["end_ts_utc"])
    if bool(start_ts) != bool(end_ts):
        raise ValueError("--start-ts-utc and --end-ts-utc must both be provided together")
    if start_ts and end_ts:
        start_dt = _parse_utc_iso(start_ts, "start_ts_utc")
        end_dt = _parse_utc_iso(end_ts, "end_ts_utc")
        if end_dt <= start_dt:
            raise ValueError(f"end_ts_utc ({end_ts!r}) must be strictly after start_ts_utc ({start_ts!r})")
        return start_ts.strip(), end_ts.strip()
    raise ValueError(
        "Either --cmd or explicit --start-ts-utc and --end-ts-utc is required for stage record"
    )


def _resolve_prereg_sha(
    prereg_sha: Optional[str],
    prereg_file: Optional[Path],
) -> str:
    if prereg_sha is not None:
        return _normalize_sha256(prereg_sha, "prereg_spec_sha256")
    if prereg_file is not None:
        return sha256_regular_file(prereg_file, "prereg_spec_file")
    raise ValueError("--prereg-spec-sha256 or --prereg-spec-file is required for stage record")


def _evaluate_k58_evidence(k58_path: Path) -> Tuple[bool, List[Dict[str, Any]]]:
    payload = read_strict_json_file(k58_path, "k58_json")
    passed = payload.get("passed")
    limiters = payload.get("limiters_verified")
    if not isinstance(passed, bool):
        raise ValueError("k58_json.passed must be a strict bool")
    if isinstance(limiters, bool) or not isinstance(limiters, int) or limiters < 0:
        raise ValueError("k58_json.limiters_verified must be a non-negative int")
    ok = bool(passed and limiters >= 3)
    sub = [
        {
            "name": "k58_bg_autonomy_guard_limiters",
            "status": "PASS" if ok else "FAIL",
            "value": float(limiters),
            "limit": 3.0,
        }
    ]
    return ok, sub


def run_t5_mode(
    args: argparse.Namespace,
    *,
    unit_state_fn: Callable[[str], str] = t3_runner.default_unit_active_state,
    emmc_major_fn: Optional[Callable[[str], int]] = None,
    clock_fn: Callable[[], datetime] = _utc_now,
    cmd_runner_fn: Callable[..., Dict[str, Any]] = run_command_guarded,
) -> Tuple[int, Dict[str, Any]]:
    """Run T5 3-cycle consolidation wrapper with strict TARGET_SUCCESS and optional K-58 check."""
    if not args.dry_run:
        ensure_bridge_inactive(unit_state_fn)
    out_path = (
        ensure_output_safe(
            args.output,
            "output",
            emmc_dev=args.emmc_dev,
            check_emmc=not args.dry_run,
            emmc_major_fn=emmc_major_fn,
        )
        if args.output is not None
        else None
    )
    stage_rec_path = (
        ensure_output_safe(
            args.stage_record_out,
            "stage_record_out",
            emmc_dev=args.emmc_dev,
            check_emmc=not args.dry_run,
            emmc_major_fn=emmc_major_fn,
        )
        if args.stage_record_out is not None
        else None
    )

    cmd_meta: Optional[Dict[str, Any]] = None
    if args.cmd:
        if args.dry_run:
            raise ValueError("--cmd cannot be used with --dry-run")
        argv = shlex.split(args.cmd)
        cmd_meta = cmd_runner_fn(argv, timeout_s=args.timeout_s, clock_fn=clock_fn)

    metrics_payload = read_strict_json_file(args.metrics_json, "metrics_json")
    t5_report = t5_eval.evaluate_3cycle(metrics_payload, clock_fn=lambda: _format_utc(clock_fn()))
    diag = t5_report.get("diagnosis")
    diag_ok = diag == "TARGET_SUCCESS"

    subcriteria: List[Dict[str, Any]] = [
        {"name": "t5_3cycle_diagnosis", "status": "PASS" if diag_ok else "FAIL"}
    ]
    k58_ok = True
    if args.k58_json is not None:
        k58_ok, k58_subs = _evaluate_k58_evidence(args.k58_json)
        subcriteria.extend(k58_subs)
    elif args.require_k58:
        k58_ok = False
        subcriteria.append({"name": "k58_bg_autonomy_guard_limiters", "status": "FAIL"})

    overall_pass = bool(diag_ok and k58_ok)
    result: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mode": "t5",
        "dry_run": bool(args.dry_run),
        "status": "PASS" if overall_pass else "FAIL",
        "diagnosis": diag,
        "k58_verified": bool(k58_ok and args.k58_json is not None),
        "t5_report": t5_report,
    }
    if cmd_meta is not None:
        result["command"] = cmd_meta

    report_sha: Optional[str] = None
    if out_path is not None:
        dag_eval.atomic_write_text_0644(out_path, _dump_canonical_json(result))
        report_sha = sha256_regular_file(out_path, "output")
        result["report_json_sha256"] = report_sha

    if stage_rec_path is not None:
        if report_sha is None:
            raise ValueError("--output is required when --stage-record-out is specified")
        start_ts, end_ts = _resolve_timestamps(
            args.start_ts_utc, args.end_ts_utc, cmd_meta, clock_fn
        )
        inputs_sha = _parse_kv_paths(args.input_artifact or [], "input_artifact")
        if not inputs_sha:
            inputs_sha = {"metrics_json": sha256_regular_file(args.metrics_json, "metrics_json")}
        if args.k58_json is not None:
            inputs_sha["k58_json"] = sha256_regular_file(args.k58_json, "k58_json")
        prereg_sha = _resolve_prereg_sha(
            args.prereg_spec_sha256, args.prereg_spec_file
        )
        stage_record = {
            "status": "PASS" if overall_pass else "FAIL",
            "host": args.host,
            "uses_rt_channel": False,
            "is_build_job": False,
            "start_ts_utc": start_ts,
            "end_ts_utc": end_ts,
            "report_json_sha256": report_sha,
            "input_artifacts_sha256": inputs_sha,
            "prereg_spec_sha256": prereg_sha,
            "subcriteria": subcriteria,
        }
        dag_eval.atomic_write_text_0644(stage_rec_path, _dump_canonical_json(stage_record))

    return (dag_eval.EXIT_OK if overall_pass else dag_eval.EXIT_GATE_FAIL), result


def run_t7_preflight_mode(
    args: argparse.Namespace,
    *,
    unit_state_fn: Callable[[str], str] = t3_runner.default_unit_active_state,
    emmc_major_fn: Optional[Callable[[str], int]] = None,
    clock_fn: Callable[[], datetime] = _utc_now,
    cmd_runner_fn: Callable[..., Dict[str, Any]] = run_command_guarded,
) -> Tuple[int, Dict[str, Any]]:
    """Run T7 room-preflight + optional tract-lag wrapper with fail-closed t7_checks."""
    if not args.dry_run:
        ensure_bridge_inactive(unit_state_fn)
    out_path = (
        ensure_output_safe(
            args.output,
            "output",
            emmc_dev=args.emmc_dev,
            check_emmc=not args.dry_run,
            emmc_major_fn=emmc_major_fn,
        )
        if args.output is not None
        else None
    )
    stage_rec_path = (
        ensure_output_safe(
            args.stage_record_out,
            "stage_record_out",
            emmc_dev=args.emmc_dev,
            check_emmc=not args.dry_run,
            emmc_major_fn=emmc_major_fn,
        )
        if args.stage_record_out is not None
        else None
    )

    cmd_meta: Optional[Dict[str, Any]] = None
    if args.cmd:
        if args.dry_run:
            raise ValueError("--cmd cannot be used with --dry-run")
        cmd_meta = cmd_runner_fn(shlex.split(args.cmd), timeout_s=args.timeout_s, clock_fn=clock_fn)

    room_payload = read_strict_json_file(args.room_preflight_json, "room_preflight_json")
    room_report = t7_eval.evaluate_room_preflight(
        room_payload, clock_fn=lambda: _format_utc(clock_fn())
    )
    room_ok = room_report.get("verdict") == "PASS"

    subcriteria: List[Dict[str, Any]] = [
        {"name": "t7_room_preflight", "status": "PASS" if room_ok else "FAIL"}
    ]
    lag_report: Optional[Dict[str, Any]] = None
    lag_ok = True
    if args.tract_lag_json is not None:
        lag_payload = read_strict_json_file(args.tract_lag_json, "tract_lag_json")
        lag_report = t7_eval.evaluate_tract_lag(
            lag_payload, clock_fn=lambda: _format_utc(clock_fn())
        )
        lag_ok = lag_report.get("verdict") == "PASS"
        subcriteria.append({"name": "t7_tract_lag", "status": "PASS" if lag_ok else "FAIL"})

    if stage_rec_path is not None and out_path is None:
        raise ValueError("--output is required when --stage-record-out is specified")
    manifest_sha = (
        _normalize_sha256(args.t7_manifest_sha256, "t7_manifest_sha256")
        if args.t7_manifest_sha256 is not None
        else (
            sha256_regular_file(args.t7_manifest_file, "t7_manifest_file")
            if args.t7_manifest_file is not None
            else None
        )
    )
    if stage_rec_path is not None and manifest_sha is None:
        raise ValueError(
            "--t7-manifest-sha256 or --t7-manifest-file is required for T7 stage record"
        )
    t7_checks: Dict[str, Any] = {
        "quiet_window_verified": bool(args.t7_quiet_window_verified),
        "validator_status": str(args.t7_validator_status),
        "manifest_sha256": manifest_sha,
        "neon_consent": bool(args.t7_neon_consent),
    }
    checks_ok = bool(
        t7_checks["quiet_window_verified"] is True
        and t7_checks["validator_status"] == "PASS"
        and t7_checks["neon_consent"] is True
        and manifest_sha is not None
    )

    overall_pass = bool(room_ok and lag_ok and checks_ok)
    result: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mode": "t7-preflight",
        "dry_run": bool(args.dry_run),
        "status": "PASS" if overall_pass else "FAIL",
        "room_preflight": room_report,
        "tract_lag": lag_report,
    }
    if t7_checks is not None:
        result["t7_checks"] = t7_checks
    if cmd_meta is not None:
        result["command"] = cmd_meta

    report_sha: Optional[str] = None
    if out_path is not None:
        dag_eval.atomic_write_text_0644(out_path, _dump_canonical_json(result))
        report_sha = sha256_regular_file(out_path, "output")
        result["report_json_sha256"] = report_sha

    if stage_rec_path is not None and t7_checks is not None and report_sha is not None:
        start_ts, end_ts = _resolve_timestamps(
            args.start_ts_utc, args.end_ts_utc, cmd_meta, clock_fn
        )
        inputs_sha = _parse_kv_paths(args.input_artifact or [], "input_artifact")
        if not inputs_sha:
            inputs_sha = {
                "room_preflight_json": sha256_regular_file(
                    args.room_preflight_json, "room_preflight_json"
                )
            }
        if args.tract_lag_json is not None:
            inputs_sha["tract_lag_json"] = sha256_regular_file(
                args.tract_lag_json, "tract_lag_json"
            )
        prereg_sha = _resolve_prereg_sha(
            args.prereg_spec_sha256, args.prereg_spec_file
        )
        stage_record = {
            "status": "PASS" if overall_pass else "FAIL",
            "host": args.host,
            "uses_rt_channel": False,
            "is_build_job": False,
            "start_ts_utc": start_ts,
            "end_ts_utc": end_ts,
            "report_json_sha256": report_sha,
            "input_artifacts_sha256": inputs_sha,
            "prereg_spec_sha256": prereg_sha,
            "t7_checks": t7_checks,
            "subcriteria": subcriteria,
        }
        dag_eval.atomic_write_text_0644(stage_rec_path, _dump_canonical_json(stage_record))

    return (dag_eval.EXIT_OK if overall_pass else dag_eval.EXIT_GATE_FAIL), result


def run_t8_lrr_mode(
    args: argparse.Namespace,
    *,
    unit_state_fn: Callable[[str], str] = t3_runner.default_unit_active_state,
    emmc_major_fn: Optional[Callable[[str], int]] = None,
    clock_fn: Callable[[], datetime] = _utc_now,
) -> Tuple[int, Dict[str, Any]]:
    """Run T8 Day-0 LRR wrapper preserving LAUNCH_FULL vs LAUNCH_GUARDED vs NO_GO."""
    if not args.dry_run:
        ensure_bridge_inactive(unit_state_fn)
    out_path = (
        ensure_output_safe(
            args.output,
            "output",
            emmc_dev=args.emmc_dev,
            check_emmc=not args.dry_run,
            emmc_major_fn=emmc_major_fn,
        )
        if args.output is not None
        else None
    )
    stage_rec_path = (
        ensure_output_safe(
            args.stage_record_out,
            "stage_record_out",
            emmc_dev=args.emmc_dev,
            check_emmc=not args.dry_run,
            emmc_major_fn=emmc_major_fn,
        )
        if args.stage_record_out is not None
        else None
    )

    lrr_payload = read_strict_json_file(args.lrr_input_json, "lrr_input_json")
    lrr_report = t8_eval.evaluate_day0_lrr(
        lrr_payload, generated_at_utc=_format_utc(clock_fn())
    )
    verdict = str(lrr_report.get("verdict", "NO_GO"))
    if args.require_launch_full:
        overall_pass = verdict == "LAUNCH_FULL"
    else:
        overall_pass = verdict in ("LAUNCH_FULL", "LAUNCH_GUARDED")

    subcriteria: List[Dict[str, Any]] = [
        {"name": f"day0_lrr_{verdict.lower()}", "status": "PASS" if overall_pass else "FAIL"}
    ]
    for guard_name in lrr_report.get("active_guards", []):
        subcriteria.append(
            {"name": f"active_guard_{guard_name}", "status": "PASS" if overall_pass else "FAIL"}
        )

    result: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mode": "t8-lrr",
        "dry_run": bool(args.dry_run),
        "status": "PASS" if overall_pass else "FAIL",
        "lrr_verdict": verdict,
        "da_stdp_gate": lrr_report.get("da_stdp_gate"),
        "active_guards": list(lrr_report.get("active_guards", [])),
        "lrr_report": lrr_report,
    }

    report_sha: Optional[str] = None
    if out_path is not None:
        dag_eval.atomic_write_text_0644(out_path, _dump_canonical_json(result))
        report_sha = sha256_regular_file(out_path, "output")
        result["report_json_sha256"] = report_sha

    if stage_rec_path is not None:
        if report_sha is None:
            raise ValueError("--output is required when --stage-record-out is specified")
        start_ts, end_ts = _resolve_timestamps(
            args.start_ts_utc, args.end_ts_utc, None, clock_fn
        )
        inputs_sha = _parse_kv_paths(args.input_artifact or [], "input_artifact")
        if not inputs_sha:
            inputs_sha = {
                "lrr_input_json": sha256_regular_file(args.lrr_input_json, "lrr_input_json")
            }
        prereg_sha = _resolve_prereg_sha(
            args.prereg_spec_sha256, args.prereg_spec_file
        )
        stage_record = {
            "status": "PASS" if overall_pass else "FAIL",
            "host": args.host,
            "uses_rt_channel": False,
            "is_build_job": False,
            "start_ts_utc": start_ts,
            "end_ts_utc": end_ts,
            "report_json_sha256": report_sha,
            "input_artifacts_sha256": inputs_sha,
            "prereg_spec_sha256": prereg_sha,
            "subcriteria": subcriteria,
        }
        dag_eval.atomic_write_text_0644(stage_rec_path, _dump_canonical_json(stage_record))

    return (dag_eval.EXIT_OK if overall_pass else dag_eval.EXIT_GATE_FAIL), result


def _hydrate_stage_hashes(sid: str, raw_entry: Dict[str, Any]) -> Dict[str, Any]:
    """Compute lowercase SHA-256 from *_path helper fields and normalize existing digests."""
    entry = dict(raw_entry)
    if "report_json_path" in entry:
        p = Path(str(entry.pop("report_json_path")))
        entry["report_json_sha256"] = sha256_regular_file(p, f"{sid}.report_json_path")
    elif "report_json_sha256" in entry and entry["report_json_sha256"] is not None:
        entry["report_json_sha256"] = _normalize_sha256(
            entry["report_json_sha256"], f"{sid}.report_json_sha256"
        )

    if "prereg_spec_path" in entry:
        p = Path(str(entry.pop("prereg_spec_path")))
        entry["prereg_spec_sha256"] = sha256_regular_file(p, f"{sid}.prereg_spec_path")
    elif "prereg_spec_sha256" in entry and entry["prereg_spec_sha256"] is not None:
        entry["prereg_spec_sha256"] = _normalize_sha256(
            entry["prereg_spec_sha256"], f"{sid}.prereg_spec_sha256"
        )

    if "input_artifact_paths" in entry:
        raw_paths = entry.pop("input_artifact_paths")
        if isinstance(raw_paths, list):
            if not raw_paths:
                raise ValueError(f"{sid}.input_artifact_paths must be non-empty")
            entry["input_artifacts_sha256"] = [
                sha256_regular_file(Path(str(x)), f"{sid}.input_artifact_paths[{i}]")
                for i, x in enumerate(raw_paths)
            ]
        elif isinstance(raw_paths, dict):
            if not raw_paths:
                raise ValueError(f"{sid}.input_artifact_paths must be non-empty")
            entry["input_artifacts_sha256"] = {
                str(k): sha256_regular_file(Path(str(v)), f"{sid}.input_artifact_paths[{k}]")
                for k, v in raw_paths.items()
            }
        else:
            raise ValueError(f"{sid}.input_artifact_paths must be a list or dict")
    elif "input_artifacts_sha256" in entry and entry["input_artifacts_sha256"] is not None:
        raw_art = entry["input_artifacts_sha256"]
        if isinstance(raw_art, str):
            entry["input_artifacts_sha256"] = _normalize_sha256(
                raw_art, f"{sid}.input_artifacts_sha256"
            )
        elif isinstance(raw_art, list):
            entry["input_artifacts_sha256"] = [
                _normalize_sha256(v, f"{sid}.input_artifacts_sha256[{i}]")
                for i, v in enumerate(raw_art)
            ]
        elif isinstance(raw_art, dict):
            entry["input_artifacts_sha256"] = {
                str(k): _normalize_sha256(v, f"{sid}.input_artifacts_sha256[{k}]")
                for k, v in raw_art.items()
            }

    if sid == "T7" and isinstance(entry.get("t7_checks"), dict):
        t7c = dict(entry["t7_checks"])
        if "manifest_path" in t7c:
            p = Path(str(t7c.pop("manifest_path")))
            t7c["manifest_sha256"] = sha256_regular_file(p, "T7.t7_checks.manifest_path")
        elif "manifest_sha256" in t7c and t7c["manifest_sha256"] is not None:
            t7c["manifest_sha256"] = _normalize_sha256(
                t7c["manifest_sha256"], "T7.t7_checks.manifest_sha256"
            )
        entry["t7_checks"] = t7c

    return entry


def _discover_stage_dir(stage_dir: Path) -> Dict[str, Dict[str, Any]]:
    checked = t3_runner.validate_no_tmp_and_no_symlink(stage_dir, "stage_dir")
    if not checked.is_dir():
        raise ValueError(f"stage_dir is not a directory: {checked}")
    discovered: Dict[str, Dict[str, Any]] = {}
    for sid in dag_eval.STAGE_IDS:
        candidates = (
            checked / f"{sid}.json",
            checked / f"stage_{sid.lower()}.json",
        )
        found = [c for c in candidates if c.exists()]
        if len(found) > 1:
            raise ValueError(f"Ambiguous stage files for {sid} in {checked}: {found}")
        if len(found) == 1:
            discovered[sid] = read_strict_json_file(found[0], f"stage_dir:{sid}")
    return discovered


def run_assemble_dag_mode(
    args: argparse.Namespace,
    *,
    emmc_major_fn: Optional[Callable[[str], int]] = None,
    clock_fn: Callable[[], datetime] = _utc_now,
) -> Tuple[int, Dict[str, Any]]:
    """Assemble Day-0 DAG manifest with verified SHA-256 digests and run bio_day0_dag_orchestrator."""
    stages: Dict[str, Dict[str, Any]] = {}
    host = args.host

    if args.manifest is not None:
        base = read_strict_json_file(args.manifest, "manifest")
        if isinstance(base.get("host"), str) and base["host"].strip():
            host = base["host"].strip()
        raw_stages = base.get("stages")
        if not isinstance(raw_stages, dict):
            raise ValueError("manifest.stages must be an object")
        for sid, entry in raw_stages.items():
            if sid not in dag_eval.STAGE_IDS:
                raise ValueError(f"Unknown stage ID in manifest: {sid!r}")
            if not isinstance(entry, dict):
                raise ValueError(f"manifest.stages[{sid}] must be an object")
            stages[sid] = entry

    if args.stage_dir is not None:
        for sid, entry in _discover_stage_dir(args.stage_dir).items():
            stages[sid] = entry

    for spec in args.stage_record or []:
        if "=" not in spec:
            raise ValueError(f"--stage-record must be SID=PATH, got {spec!r}")
        sid, raw_p = spec.split("=", 1)
        sid = sid.strip().upper()
        if sid not in dag_eval.STAGE_IDS:
            raise ValueError(f"Unknown stage ID in --stage-record: {sid!r}")
        stages[sid] = read_strict_json_file(Path(raw_p.strip()), f"stage_record:{sid}")

    hydrated_stages = {sid: _hydrate_stage_hashes(sid, entry) for sid, entry in stages.items()}
    assembled: Dict[str, Any] = {"host": host, "stages": hydrated_stages}

    out_path = (
        ensure_output_safe(
            args.output,
            "output",
            emmc_dev=args.emmc_dev,
            check_emmc=not args.dry_run,
            emmc_major_fn=emmc_major_fn,
        )
        if args.output is not None
        else None
    )
    verdict_path = (
        ensure_output_safe(
            args.verdict_output,
            "verdict_output",
            emmc_dev=args.emmc_dev,
            check_emmc=not args.dry_run,
            emmc_major_fn=emmc_major_fn,
        )
        if args.verdict_output is not None
        else None
    )

    manifest_sha: Optional[str] = None
    if out_path is not None:
        dag_eval.atomic_write_text_0644(out_path, _dump_canonical_json(assembled))
        manifest_sha = sha256_regular_file(out_path, "output")

    dag_report = dag_eval.evaluate_day0_dag(assembled, clock_fn=lambda: _format_utc(clock_fn()))
    dag_report["wrapper_schema_version"] = SCHEMA_VERSION
    dag_report["dry_run"] = bool(args.dry_run)
    if manifest_sha is not None:
        dag_report["assembled_manifest_sha256"] = manifest_sha

    if verdict_path is not None:
        dag_eval.atomic_write_text_0644(verdict_path, _dump_canonical_json(dag_report))

    exit_code = (
        dag_eval.EXIT_OK if dag_report.get("verdict") == "DAY0_GO" else dag_eval.EXIT_GATE_FAIL
    )
    return exit_code, dag_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CoolPi Day-0 T5/T7/T8 thin wrappers and SHA-256 DAG manifest collector."
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=("t5", "t7-preflight", "t8-lrr", "assemble-dag"),
        help="Wrapper execution mode.",
    )
    parser.add_argument("--host", default="coolpi", help="Host identifier for DAG records.")
    parser.add_argument(
        "--emmc-dev", default=DEFAULT_EMMC_DEV, help="eMMC block device name for write guard."
    )
    parser.add_argument("--output", type=Path, default=None, help="Atomic 0644 output JSON path.")
    parser.add_argument(
        "--verdict-output",
        type=Path,
        default=None,
        help="Atomic 0644 DAG verdict JSON path (assemble-dag mode).",
    )
    parser.add_argument(
        "--stage-record-out",
        type=Path,
        default=None,
        help="Atomic 0644 stage record JSON path (t5/t7-preflight/t8-lrr).",
    )
    parser.add_argument("--cmd", default=None, help="Optional command executed without shell=True.")
    parser.add_argument(
        "--timeout-s", type=float, default=DEFAULT_CMD_TIMEOUT_S, help="Command timeout in seconds."
    )
    parser.add_argument("--start-ts-utc", default=None, help="Explicit UTC ISO-8601 start time.")
    parser.add_argument("--end-ts-utc", default=None, help="Explicit UTC ISO-8601 end time.")
    parser.add_argument("--prereg-spec-sha256", default=None, help="Prereg spec 64-hex SHA-256.")
    parser.add_argument("--prereg-spec-file", type=Path, default=None, help="Prereg spec file.")
    parser.add_argument(
        "--input-artifact",
        action="append",
        default=[],
        help="Repeatable key=path or path hashed into input_artifacts_sha256.",
    )
    parser.add_argument("--metrics-json", type=Path, default=None, help="T5 3-cycle input JSON.")
    parser.add_argument("--k58-json", type=Path, default=None, help="Optional T5 K-58 evidence JSON.")
    parser.add_argument(
        "--require-k58",
        action="store_true",
        help="Fail T5 unless --k58-json passes with >= 3 limiters verified.",
    )
    parser.add_argument(
        "--room-preflight-json", type=Path, default=None, help="T7 room preflight input JSON."
    )
    parser.add_argument(
        "--tract-lag-json", type=Path, default=None, help="Optional T7 tract-lag input JSON."
    )
    parser.add_argument("--t7-manifest-sha256", default=None, help="T7 manifest 64-hex SHA-256.")
    parser.add_argument("--t7-manifest-file", type=Path, default=None, help="T7 manifest file.")
    parser.add_argument(
        "--t7-quiet-window-verified",
        action="store_true",
        help="Set T7 t7_checks.quiet_window_verified=true.",
    )
    parser.add_argument(
        "--t7-validator-status",
        default="PENDING",
        choices=("PASS", "FAIL", "PENDING"),
        help="Set T7 t7_checks.validator_status.",
    )
    parser.add_argument(
        "--t7-neon-consent", action="store_true", help="Set T7 t7_checks.neon_consent=true."
    )
    parser.add_argument("--lrr-input-json", type=Path, default=None, help="T8 Day-0 LRR input JSON.")
    parser.add_argument(
        "--require-launch-full",
        action="store_true",
        help="Fail T8 unless LRR verdict is strictly LAUNCH_FULL.",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Base DAG manifest JSON.")
    parser.add_argument("--stage-dir", type=Path, default=None, help="Directory of T1..T8 JSONs.")
    parser.add_argument(
        "--stage-record",
        action="append",
        default=[],
        help="Repeatable SID=PATH stage record for assemble-dag.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip live systemd/eMMC checks (still enforces no-/tmp and no-symlink).",
    )
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    unit_state_fn: Callable[[str], str] = t3_runner.default_unit_active_state,
    emmc_major_fn: Optional[Callable[[str], int]] = None,
    clock_fn: Callable[[], datetime] = _utc_now,
    cmd_runner_fn: Callable[..., Dict[str, Any]] = run_command_guarded,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.verdict_output is not None and args.mode != "assemble-dag":
            raise ValueError("--verdict-output is only valid in assemble-dag mode")
        if args.cmd is not None and args.mode == "t8-lrr":
            raise ValueError("--cmd is not supported in t8-lrr mode")
        if args.mode == "t5":
            if args.metrics_json is None:
                raise ValueError("--metrics-json is required in t5 mode")
            code, payload = run_t5_mode(
                args,
                unit_state_fn=unit_state_fn,
                emmc_major_fn=emmc_major_fn,
                clock_fn=clock_fn,
                cmd_runner_fn=cmd_runner_fn,
            )
        elif args.mode == "t7-preflight":
            if args.room_preflight_json is None:
                raise ValueError("--room-preflight-json is required in t7-preflight mode")
            code, payload = run_t7_preflight_mode(
                args,
                unit_state_fn=unit_state_fn,
                emmc_major_fn=emmc_major_fn,
                clock_fn=clock_fn,
                cmd_runner_fn=cmd_runner_fn,
            )
        elif args.mode == "t8-lrr":
            if args.lrr_input_json is None:
                raise ValueError("--lrr-input-json is required in t8-lrr mode")
            code, payload = run_t8_lrr_mode(
                args,
                unit_state_fn=unit_state_fn,
                emmc_major_fn=emmc_major_fn,
                clock_fn=clock_fn,
            )
        else:
            if args.manifest is None and args.stage_dir is None and not args.stage_record:
                raise ValueError(
                    "assemble-dag requires at least one of --manifest, --stage-dir, --stage-record"
                )
            code, payload = run_assemble_dag_mode(
                args,
                emmc_major_fn=emmc_major_fn,
                clock_fn=clock_fn,
            )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return dag_eval.EXIT_USAGE_ERROR
    except (OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return dag_eval.EXIT_INTERNAL_ERROR

    print(_dump_canonical_json(payload), end="")
    return code


if __name__ == "__main__":
    sys.exit(main())
