#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Daily 7-30 day long-horizon degradation self-check watchdog (K-55 Task 2).

Evaluates four slow-degradation mechanisms from a JSON telemetry snapshot:
  1) SQLite WAL / VACUUM window & NVMe daily write budget (<= 5.0 GiB/day)
  2) ALSA capture/playback ppm drift & 100% self-voice blanking probe
  3) Tier-1 rail-clamped synapses, dead neurons (24h bio), and GRN68 probe
  4) Weekly cold eMMC backup capacity (<= 75%), age (<= 7d), and CRC32C

consecutive_breach_days represents the total consecutive days currently in
breach (including today): <= 1 triggers day-1 remediation, >= 2 escalates
to DEGRADED_FREEZE with da_stdp_gate_allowed = false.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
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

SCHEMA_VERSION = "bio_long_horizon_selfcheck_v1"

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_NON_OK_ACTION = 3

ACTION_OK = "OK"
ACTION_SLEEP_MAINTENANCE = "SLEEP_MAINTENANCE"
ACTION_RESYNC_BLANKING = "RESYNC_BLANKING"
ACTION_DEGRADED_FREEZE = "DEGRADED_FREEZE"

ACTION_RANK = {
    ACTION_OK: 0,
    ACTION_SLEEP_MAINTENANCE: 1,
    ACTION_RESYNC_BLANKING: 2,
    ACTION_DEGRADED_FREEZE: 3,
}


class SelfCheckError(ValueError):
    """Fail-closed validation or I/O error."""


@dataclass(frozen=True)
class Thresholds:
    max_wal_bytes: int = 256 * 1024 * 1024
    max_ckpt_p95_ms: float = 250.0
    max_daily_nvme_gib: float = 5.0
    max_ppm: float = 150.0
    max_rail_ratio: float = 0.05
    max_dead_ratio: float = 0.05
    max_emmc_used_pct: float = 75.0
    max_backup_age_days: float = 7.0
    freeze_strike_days: int = 2


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _escalate(current: str, candidate: str) -> str:
    if ACTION_RANK[candidate] > ACTION_RANK[current]:
        return candidate
    return current


def _reject_json_constant(token: str) -> Any:
    raise SelfCheckError(f"Non-finite JSON constant rejected: {token}")


def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise SelfCheckError(f"Duplicate JSON key rejected: {key}")
        out[key] = value
    return out


def loads_strict_json(text: str, label: str = "input") -> Any:
    try:
        return json.loads(
            text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except SelfCheckError:
        raise
    except (json.JSONDecodeError, TypeError) as exc:
        raise SelfCheckError(f"Invalid JSON in {label}: {exc}") from exc


def _assert_no_symlink_ancestors(path: Path, label: str) -> None:
    raw = str(path)
    if not raw or "\x00" in raw:
        raise SelfCheckError(f"Invalid path for {label}")
    cur = Path(path.anchor) if path.is_absolute() else Path(".")
    parts = path.parts[1:] if path.is_absolute() else path.parts
    for part in parts:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            break
        if stat.S_ISLNK(st.st_mode):
            raise SelfCheckError(f"Symlink refused in {label}: {cur}")


def read_json_file(path: Path) -> Any:
    _assert_no_symlink_ancestors(path, "input")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise SelfCheckError(f"Cannot open input {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SelfCheckError(f"Input is not a regular file: {path}")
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
            raise SelfCheckError(f"Output target is symlink or non-regular: {dest}")
    if not dest.parent.exists():
        raise SelfCheckError(f"Output parent directory does not exist: {dest.parent}")

    open_flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    tmp_path: Optional[Path] = None
    fd = -1
    for _ in range(8):
        cand = dest.parent / f".{dest.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
        try:
            fd = os.open(cand, open_flags, 0o644)
            tmp_path = cand
            break
        except FileExistsError:
            continue
    if fd < 0 or tmp_path is None:
        raise SelfCheckError(f"Failed to create unique temp file in {dest.parent}")

    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fd = -1
            fh.write(content)
            fh.flush()
            os.fchmod(fh.fileno(), 0o644)
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
        tmp_path = None
        dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        dir_fd = os.open(dest.parent, dir_flags)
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


def _require_dict(obj: Any, key: str) -> Dict[str, Any]:
    if not isinstance(obj, dict) or key not in obj or not isinstance(obj[key], dict):
        raise SelfCheckError(f"Missing or non-object section: {key}")
    return obj[key]


def _require_bool(obj: Dict[str, Any], key: str) -> bool:
    if key not in obj or not isinstance(obj[key], bool):
        raise SelfCheckError(f"Field '{key}' must be bool")
    return obj[key]


def _require_int(obj: Dict[str, Any], key: str, min_val: int = 0) -> int:
    if key not in obj:
        raise SelfCheckError(f"Missing integer field: {key}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise SelfCheckError(f"Field '{key}' must be int >= {min_val}")
    return val


def _optional_int(obj: Dict[str, Any], key: str, default: int = 0, min_val: int = 0) -> int:
    if key not in obj:
        return default
    return _require_int(obj, key, min_val=min_val)


def _require_float(
    obj: Dict[str, Any],
    key: str,
    min_val: Optional[float] = 0.0,
    max_val: Optional[float] = None,
) -> float:
    if key not in obj:
        raise SelfCheckError(f"Missing numeric field: {key}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SelfCheckError(f"Field '{key}' must be finite number")
    num = float(val)
    if not math.isfinite(num):
        raise SelfCheckError(f"Field '{key}' must be finite")
    if min_val is not None and num < min_val:
        raise SelfCheckError(f"Field '{key}' must be >= {min_val}")
    if max_val is not None and num > max_val:
        raise SelfCheckError(f"Field '{key}' must be <= {max_val}")
    return num


def _parse_thresholds(payload: Dict[str, Any]) -> Thresholds:
    if "thresholds" not in payload:
        return Thresholds()
    raw = _require_dict(payload, "thresholds")
    d = Thresholds()
    return Thresholds(
        max_wal_bytes=_optional_int(raw, "max_wal_bytes", d.max_wal_bytes, min_val=1),
        max_ckpt_p95_ms=_require_float(raw, "max_ckpt_p95_ms", 0.0) if "max_ckpt_p95_ms" in raw else d.max_ckpt_p95_ms,
        max_daily_nvme_gib=_require_float(raw, "max_daily_nvme_gib", 0.0) if "max_daily_nvme_gib" in raw else d.max_daily_nvme_gib,
        max_ppm=_require_float(raw, "max_ppm", 0.0) if "max_ppm" in raw else d.max_ppm,
        max_rail_ratio=_require_float(raw, "max_rail_ratio", 0.0, 1.0) if "max_rail_ratio" in raw else d.max_rail_ratio,
        max_dead_ratio=_require_float(raw, "max_dead_ratio", 0.0, 1.0) if "max_dead_ratio" in raw else d.max_dead_ratio,
        max_emmc_used_pct=_require_float(raw, "max_emmc_used_pct", 0.0, 100.0) if "max_emmc_used_pct" in raw else d.max_emmc_used_pct,
        max_backup_age_days=_require_float(raw, "max_backup_age_days", 0.0) if "max_backup_age_days" in raw else d.max_backup_age_days,
        freeze_strike_days=_optional_int(raw, "freeze_strike_days", d.freeze_strike_days, min_val=1),
    )


def _eval_wal_nvme(sec: Dict[str, Any], thr: Thresholds) -> Tuple[str, List[str], Dict[str, Any], bool]:
    wal_bytes = _require_int(sec, "wal_bytes", min_val=0)
    ckpt_ms = _require_float(sec, "checkpoint_p95_ms", min_val=0.0)
    nvme_gib = _require_float(sec, "daily_nvme_gib", min_val=0.0)
    vac_sleep_only = _require_bool(sec, "vacuum_in_sleep_window_only")
    days = _optional_int(sec, "consecutive_breach_days", default=0, min_val=0)

    breaches: List[str] = []
    if not vac_sleep_only:
        breaches.append("vacuum_on_rt_path")
    if wal_bytes > thr.max_wal_bytes:
        breaches.append("wal_bytes_exceeded")
    if ckpt_ms > thr.max_ckpt_p95_ms:
        breaches.append("checkpoint_p95_ms_exceeded")
    if nvme_gib > thr.max_daily_nvme_gib:
        breaches.append("daily_nvme_gib_exceeded")

    if not vac_sleep_only:
        chk = {"ok": False, "action": ACTION_DEGRADED_FREEZE, "breaches": breaches, "consecutive_breach_days": days}
        return ACTION_DEGRADED_FREEZE, ["WAL_VACUUM_ON_RT_PATH"], chk, False
    if not breaches:
        chk = {"ok": True, "action": ACTION_OK, "breaches": [], "consecutive_breach_days": days}
        return ACTION_OK, [], chk, False
    if days >= thr.freeze_strike_days:
        chk = {"ok": False, "action": ACTION_DEGRADED_FREEZE, "breaches": breaches, "consecutive_breach_days": days}
        return ACTION_DEGRADED_FREEZE, ["WAL_NVME_PERSISTENT_BREACH"], chk, False
    chk = {"ok": False, "action": ACTION_SLEEP_MAINTENANCE, "breaches": breaches, "consecutive_breach_days": days}
    return ACTION_SLEEP_MAINTENANCE, ["WAL_NVME_BREACH_SCHEDULE_SLEEP"], chk, True


def _eval_alsa_self_voice(sec: Dict[str, Any], thr: Thresholds) -> Tuple[str, List[str], Dict[str, Any]]:
    cap_ppm = _require_float(sec, "capture_ppm", min_val=None)
    pb_ppm = _require_float(sec, "playback_ppm", min_val=None)
    unflagged = _require_int(sec, "self_voice_probe_unflagged", min_val=0)
    days = _optional_int(sec, "consecutive_breach_days", default=0, min_val=0)

    breaches: List[str] = []
    if abs(cap_ppm) > thr.max_ppm:
        breaches.append("capture_ppm_exceeded")
    if abs(pb_ppm) > thr.max_ppm:
        breaches.append("playback_ppm_exceeded")
    if unflagged > 0:
        breaches.append("self_voice_probe_unflagged")

    if not breaches:
        chk = {"ok": True, "action": ACTION_OK, "breaches": [], "consecutive_breach_days": days}
        return ACTION_OK, [], chk
    if days >= thr.freeze_strike_days:
        chk = {"ok": False, "action": ACTION_DEGRADED_FREEZE, "breaches": breaches, "consecutive_breach_days": days}
        return ACTION_DEGRADED_FREEZE, ["ALSA_SELF_VOICE_PERSISTENT_BREACH"], chk
    chk = {"ok": False, "action": ACTION_RESYNC_BLANKING, "breaches": breaches, "consecutive_breach_days": days}
    return ACTION_RESYNC_BLANKING, ["ALSA_SELF_VOICE_BREACH_RESYNC"], chk


def _eval_tier1_homeostasis(sec: Dict[str, Any], thr: Thresholds) -> Tuple[str, List[str], Dict[str, Any]]:
    rail_ratio = _require_float(sec, "rail_clamped_synapse_ratio", min_val=0.0, max_val=1.0)
    dead_ratio = _require_float(sec, "dead_neuron_24h_bio_ratio", min_val=0.0, max_val=1.0)
    probe_ok = _require_bool(sec, "probe_spike_response_ok")
    days = _optional_int(sec, "consecutive_breach_days", default=0, min_val=0)

    breaches: List[str] = []
    if rail_ratio > thr.max_rail_ratio:
        breaches.append("rail_clamped_synapse_ratio_exceeded")
    if dead_ratio > thr.max_dead_ratio:
        breaches.append("dead_neuron_24h_bio_ratio_exceeded")
    if not probe_ok:
        breaches.append("probe_spike_response_failed")

    if not breaches:
        chk = {"ok": True, "action": ACTION_OK, "breaches": [], "consecutive_breach_days": days}
        return ACTION_OK, [], chk
    if days >= thr.freeze_strike_days:
        chk = {"ok": False, "action": ACTION_DEGRADED_FREEZE, "breaches": breaches, "consecutive_breach_days": days}
        return ACTION_DEGRADED_FREEZE, ["TIER1_HOMEO_PERSISTENT_BREACH"], chk
    chk = {"ok": False, "action": ACTION_SLEEP_MAINTENANCE, "breaches": breaches, "consecutive_breach_days": days}
    return ACTION_SLEEP_MAINTENANCE, ["SLEEP_HOMEO_RECALIBRATE"], chk


def _eval_emmc_backup(sec: Dict[str, Any], thr: Thresholds) -> Tuple[bool, List[str], Dict[str, Any]]:
    used_pct = _require_float(sec, "emmc_used_pct", min_val=0.0, max_val=100.0)
    age_days = _require_float(sec, "backup_age_days", min_val=0.0)
    crc_ok = _require_bool(sec, "backup_crc32c_match")

    breaches: List[str] = []
    if used_pct > thr.max_emmc_used_pct:
        breaches.append("emmc_used_pct_exceeded")
    if age_days > thr.max_backup_age_days:
        breaches.append("backup_age_days_exceeded")
    if not crc_ok:
        breaches.append("backup_crc32c_mismatch")

    if not breaches:
        return False, [], {"ok": True, "action": ACTION_OK, "breaches": []}
    return True, ["BACKUP_VERIFY_FAIL"], {"ok": False, "action": "BACKUP_VERIFY_FAIL", "breaches": breaches}


def evaluate_telemetry(payload: Any, generated_at_utc: Optional[str] = None) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise SelfCheckError("Telemetry root must be a JSON object")
    thr = _parse_thresholds(payload)

    wal_act, wal_reasons, wal_chk, vac_sleep = _eval_wal_nvme(_require_dict(payload, "wal_nvme"), thr)
    alsa_act, alsa_reasons, alsa_chk = _eval_alsa_self_voice(_require_dict(payload, "alsa_self_voice"), thr)
    t1_act, t1_reasons, t1_chk = _eval_tier1_homeostasis(_require_dict(payload, "tier1_homeostasis"), thr)
    backup_fail, backup_reasons, backup_chk = _eval_emmc_backup(_require_dict(payload, "emmc_backup"), thr)

    overall = ACTION_OK
    overall = _escalate(overall, wal_act)
    overall = _escalate(overall, alsa_act)
    overall = _escalate(overall, t1_act)

    reasons = wal_reasons + alsa_reasons + t1_reasons + backup_reasons
    da_stdp_allowed = overall != ACTION_DEGRADED_FREEZE

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": generated_at_utc or _utc_now_iso(),
        "action": overall,
        "reasons": reasons,
        "da_stdp_gate_allowed": da_stdp_allowed,
        "vacuum_scheduled_in_sleep": vac_sleep,
        "backup_attention_required": backup_fail,
        "checks": {
            "wal_nvme": wal_chk,
            "alsa_self_voice": alsa_chk,
            "tier1_homeostasis": t1_chk,
            "emmc_backup": backup_chk,
        },
    }


def make_dry_run_telemetry() -> Dict[str, Any]:
    return {
        "wal_nvme": {
            "wal_bytes": 4194304,
            "checkpoint_p95_ms": 18.0,
            "daily_nvme_gib": 1.4,
            "vacuum_in_sleep_window_only": True,
            "consecutive_breach_days": 0,
        },
        "alsa_self_voice": {
            "capture_ppm": 12.0,
            "playback_ppm": -8.0,
            "self_voice_probe_unflagged": 0,
            "consecutive_breach_days": 0,
        },
        "tier1_homeostasis": {
            "rail_clamped_synapse_ratio": 0.01,
            "dead_neuron_24h_bio_ratio": 0.005,
            "probe_spike_response_ok": True,
            "consecutive_breach_days": 0,
        },
        "emmc_backup": {
            "emmc_used_pct": 44.0,
            "backup_age_days": 2.0,
            "backup_crc32c_match": True,
        },
    }


def run_selfcheck(
    input_path: Optional[Path] = None,
    out_path: Optional[Path] = None,
    *,
    dry_run: bool = False,
    read_json_fn: Optional[Callable[[Path], Any]] = None,
    write_text_fn: Optional[Callable[[Path, str], None]] = None,
    now_fn: Optional[Callable[[], str]] = None,
    stdout: Optional[io.TextIOBase] = None,
) -> Tuple[int, Dict[str, Any]]:
    reader = read_json_fn or read_json_file
    writer = write_text_fn or write_text_atomic_0644
    clock = now_fn or _utc_now_iso
    out_stream = stdout if stdout is not None else sys.stdout

    if input_path is not None:
        payload = reader(input_path)
    elif dry_run:
        payload = make_dry_run_telemetry()
    else:
        raise SelfCheckError("Either --input or --dry-run must be provided")

    report = evaluate_telemetry(payload, generated_at_utc=clock())
    text = json.dumps(report, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"

    if out_path is not None and not dry_run:
        writer(out_path, text)
    else:
        if out_path is not None and dry_run:
            _assert_no_symlink_ancestors(out_path.parent, "output parent")
        out_stream.write(text)

    if report["action"] == ACTION_OK and not report["backup_attention_required"]:
        return EXIT_OK, report
    return EXIT_NON_OK_ACTION, report


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Daily 7-30 day long-horizon self-check watchdog")
    parser.add_argument("--input", type=Path, default=None, help="Path to telemetry JSON file")
    parser.add_argument("--out", type=Path, default=None, help="Path to atomic JSON report output")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate without writing output file")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = _parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE
    try:
        rc, _ = run_selfcheck(args.input, args.out, dry_run=bool(args.dry_run))
        return rc
    except (SelfCheckError, OSError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
