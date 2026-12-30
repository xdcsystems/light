#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Day-0 T3 1-hour burn-in telemetry collector and evaluator wrapper (K-53).

Collects real Linux cgroup v2 (including Linux 5.10 memory.current fallback and
multi-unit cgroup aggregation), thermal, block I/O (NVMe vs eMMC), Aurora-only
eMMC writable-FD/path audit, dmesg, telemetry HTTP snapshot, and/or standalone
probe metrics across the 5 required K-53 burn-in phases, writes strict atomic
JSON (0644, O_NOFOLLOW, zero /tmp), and evaluates directly via
bio_burnin_and_ablation_runner.evaluate_burnin_1h().
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bio_burnin_and_ablation_runner as burnin_eval  # noqa: E402

EXIT_OK = burnin_eval.EXIT_OK
EXIT_INTERNAL_ERROR = burnin_eval.EXIT_INTERNAL_ERROR
EXIT_USAGE_ERROR = burnin_eval.EXIT_USAGE_ERROR
EXIT_GATE_FAIL = burnin_eval.EXIT_GATE_FAIL

DEFAULT_PHASE_DURATIONS_S = (300.0, 1200.0, 900.0, 600.0, 600.0)
SECTOR_BYTES = 512
BYTES_PER_MIB = 1024.0 * 1024.0
BYTES_PER_GIB = 1024.0 * 1024.0 * 1024.0
DEFAULT_TELEMETRY_URL = "http://127.0.0.1:8088/api/v1/snapshot"
DEFAULT_UNITS = ("light_ai.service", "light-ai-voice.service", "light-ai-telemetry.service")
# Live NVMe state paths only; /var/backups/light_ai/bion is intentionally on eMMC
# for cold-reinit paired backups (config/tmpfiles.d/light-ai-bion.conf, emmc_backup.cpp)
# and is still guarded at runtime by scan_cgroup_writable_fds_on_major().
DEFAULT_PERSISTENT_PATHS = (
    Path("/var/lib/light_ai"),
    Path("/var/lib/light_ai/clips"),
    Path("/var/lib/light_ai/incidents"),
)
BRIDGE_UNIT = "aurora-bridge.service"
VOICE_UNIT = "light-ai-voice.service"
_BUSY_UNIT_STATES = ("active", "activating", "reloading")

_OOPS_RE = re.compile(r"Oops|BUG:|Kernel panic|Call Trace|GPU_FAULT|Unable to handle", re.IGNORECASE)
_OOM_RE = re.compile(r"Out of memory|Killed process|oom-kill", re.IGNORECASE)


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token}")


def loads_strict_json(raw: str) -> Any:
    return json.loads(raw, parse_constant=_reject_nonfinite)


def _require_finite_number(val: Any, label: str, *, allow_negative: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{label} must be finite, got {val}")
    if not allow_negative and fval < 0.0:
        raise ValueError(f"{label} must be >= 0, got {val}")
    return fval


def _require_strict_int(val: Any, label: str, *, allow_negative: bool = False) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{label} must be an integer, got {type(val).__name__}")
    if not allow_negative and val < 0:
        raise ValueError(f"{label} must be >= 0, got {val}")
    return val


def validate_no_tmp_and_no_symlink(path: Path, label: str) -> Path:
    raw = str(path)
    if raw == "/tmp" or raw.startswith("/tmp/"):
        raise ValueError(f"{label} must not be under /tmp: {raw}")
    resolved = path.resolve(strict=False)
    if str(resolved) == "/tmp" or str(resolved).startswith("/tmp/"):
        raise ValueError(f"{label} resolves under /tmp: {resolved}")
    cur = path
    while True:
        if cur.is_symlink():
            raise ValueError(f"Symlink refused for {label}: {cur}")
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return path


def read_text_nofollow(path: Path) -> str:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags)
    with os.fdopen(fd, "r", encoding="utf-8") as fh:
        return fh.read()


def parse_phase_durations(spec: str) -> tuple[float, ...]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if len(parts) != len(burnin_eval.REQUIRED_PHASES):
        raise ValueError(
            f"--phase-durations requires {len(burnin_eval.REQUIRED_PHASES)} comma-separated values, got {len(parts)}"
        )
    out: list[float] = []
    for p in parts:
        val = float(p)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Phase duration must be finite and > 0: {p}")
        out.append(val)
    return tuple(out)


def read_int_file(path: Path) -> int | None:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not text or text == "max":
        return None
    try:
        return int(text)
    except ValueError:
        return None


def read_required_int_file(path: Path) -> int:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise RuntimeError(f"Failed to read required integer file {path}: {exc}") from exc
    if not text or text == "max":
        raise RuntimeError(f"Invalid integer value '{text}' in {path}")
    try:
        val = int(text)
    except ValueError as exc:
        raise RuntimeError(f"Malformed integer in {path}: {text}") from exc
    if val < 0:
        raise RuntimeError(f"Negative integer in {path}: {val}")
    return val


def _validate_block_dev_name(dev_name: str) -> str:
    if not dev_name or dev_name in (".", "..") or not re.fullmatch(r"[A-Za-z0-9._-]+", dev_name):
        raise ValueError(f"Invalid block device name: {dev_name!r}")
    return dev_name


def read_block_major(sys_block_root: Path, dev_name: str) -> int:
    dev_name = _validate_block_dev_name(dev_name)
    dev_p = sys_block_root / dev_name / "dev"
    try:
        raw = dev_p.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise RuntimeError(f"Failed to read block device major:minor from {dev_p}: {exc}") from exc
    parts = raw.split(":")
    if len(parts) != 2:
        raise RuntimeError(f"Malformed major:minor in {dev_p}: {raw}")
    try:
        major = int(parts[0])
        _minor = int(parts[1])
    except ValueError as exc:
        raise RuntimeError(f"Non-integer major:minor in {dev_p}: {raw}") from exc
    if major <= 0 or _minor < 0:
        raise RuntimeError(f"Invalid major:minor in {dev_p}: {raw}")
    return major


def default_resolve_unit_cgroup(unit: str, cgroup_root: Path = Path("/sys/fs/cgroup")) -> Path:
    try:
        res = subprocess.run(
            ["systemctl", "show", "-p", "ControlGroup", "--value", "--", unit],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Failed to resolve ControlGroup for {unit}: {exc}") from exc
    if res.returncode != 0:
        raise RuntimeError(f"systemctl ControlGroup query failed for {unit} (rc={res.returncode})")
    rel = res.stdout.strip()
    if not rel or rel == "/" or not rel.startswith("/") or ".." in Path(rel).parts:
        raise RuntimeError(f"Invalid ControlGroup '{rel}' for {unit}")
    cg_path = cgroup_root / rel.lstrip("/")
    if cg_path == cgroup_root:
        raise RuntimeError(f"Resolved ControlGroup cannot be cgroup root for {unit}")
    validate_no_tmp_and_no_symlink(cg_path, f"cgroup({unit})")
    if not cg_path.is_dir():
        raise RuntimeError(f"Resolved cgroup directory does not exist for {unit}: {cg_path}")
    return cg_path


def read_cgroup_mem(cg_dir: Path | None, *, require_swap: bool = False) -> dict[str, Any]:
    """Read cgroup v2 memory stats with Linux 5.10 memory.peak fallback."""
    if cg_dir is None or not cg_dir.is_dir():
        if require_swap:
            raise RuntimeError(f"Required cgroup directory missing: {cg_dir}")
        return {
            "peak_mib": None,
            "current_mib": None,
            "swap_mib": None,
            "oom_kill": 0,
            "source": "unavailable",
        }
    peak_b = read_int_file(cg_dir / "memory.peak")
    curr_b = read_int_file(cg_dir / "memory.current")
    if require_swap:
        swap_b: int | None = read_required_int_file(cg_dir / "memory.swap.current")
    else:
        swap_b = read_int_file(cg_dir / "memory.swap.current")
    oom_kill = 0
    events_p = cg_dir / "memory.events"
    if events_p.is_file():
        try:
            for line in events_p.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[0] == "oom_kill":
                    oom_kill = int(parts[1])
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Failed to read cgroup memory.events at {events_p}: {exc}") from exc
    swap_mib = (swap_b / BYTES_PER_MIB) if swap_b is not None else None
    if peak_b is not None:
        return {
            "peak_mib": peak_b / BYTES_PER_MIB,
            "current_mib": (curr_b / BYTES_PER_MIB) if curr_b is not None else (peak_b / BYTES_PER_MIB),
            "swap_mib": swap_mib,
            "oom_kill": oom_kill,
            "source": "memory.peak",
        }
    if curr_b is not None:
        return {
            "peak_mib": curr_b / BYTES_PER_MIB,
            "current_mib": curr_b / BYTES_PER_MIB,
            "swap_mib": swap_mib,
            "oom_kill": oom_kill,
            "source": "memory.current_fallback",
        }
    if require_swap:
        raise RuntimeError(f"Cgroup missing memory.peak and memory.current: {cg_dir}")
    return {
        "peak_mib": None,
        "current_mib": None,
        "swap_mib": swap_mib,
        "oom_kill": oom_kill,
        "source": "unavailable",
    }


def aggregate_cgroups_mem(
    cg_dirs: tuple[Path, ...],
    read_cg_fn: Callable[[Path | None], dict[str, Any]],
    *,
    require_swap: bool = True,
) -> dict[str, Any]:
    """Sum cgroup v2 memory, swap, and oom_kill across deduplicated unit cgroups."""
    unique_dirs = tuple(dict.fromkeys(cg_dirs))
    if not unique_dirs:
        raise RuntimeError("No cgroup directories provided for aggregation")
    total_peak = 0.0
    total_curr = 0.0
    total_swap = 0.0
    any_swap_missing = False
    total_oom = 0
    all_peak = True
    for cg_dir in unique_dirs:
        st = read_cg_fn(cg_dir)
        if st.get("peak_mib") is None:
            raise RuntimeError(f"Cgroup memory unreadable for {cg_dir} (source={st.get('source')})")
        raw_swap = st.get("swap_mib")
        if raw_swap is None:
            if require_swap:
                raise RuntimeError(f"Cgroup memory.swap.current unreadable for {cg_dir}")
            any_swap_missing = True
        else:
            f_swap = float(raw_swap)
            if not math.isfinite(f_swap) or f_swap < 0.0:
                raise RuntimeError(f"Invalid cgroup swap_mib={raw_swap} for {cg_dir}")
            total_swap += f_swap
        total_peak += float(st["peak_mib"])
        total_curr += float(st["current_mib"] if st.get("current_mib") is not None else st["peak_mib"])
        total_oom += int(st.get("oom_kill", 0))
        if st.get("source") != "memory.peak":
            all_peak = False
    return {
        "peak_mib": total_peak,
        "current_mib": total_curr,
        "swap_mib": None if any_swap_missing else total_swap,
        "oom_kill": total_oom,
        "source": "memory.peak" if all_peak else "memory.current_fallback",
    }


def read_cgroup_pgmajfault(cg_dir: Path) -> int:
    """Read cgroup v2 pgmajfault counter from memory.stat (fail-closed)."""
    stat_p = cg_dir / "memory.stat"
    try:
        lines = stat_p.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise RuntimeError(f"Failed to read cgroup memory.stat at {stat_p}: {exc}") from exc
    for line in lines:
        parts = line.split()
        if len(parts) == 2 and parts[0] == "pgmajfault":
            try:
                val = int(parts[1])
            except ValueError as exc:
                raise RuntimeError(f"Malformed pgmajfault in {stat_p}: {line}") from exc
            if val < 0:
                raise RuntimeError(f"Negative pgmajfault in {stat_p}: {val}")
            return val
    raise RuntimeError(f"Missing pgmajfault counter in {stat_p}")


def aggregate_cgroups_pgmajfault(
    cg_dirs: tuple[Path, ...],
    read_cg_pgmajfault_fn: Callable[[Path], int],
) -> int:
    """Sum cgroup v2 pgmajfault across deduplicated unit cgroups (fail-closed)."""
    unique_dirs = tuple(dict.fromkeys(cg_dirs))
    if not unique_dirs:
        raise RuntimeError("No cgroup directories provided for pgmajfault aggregation")
    total = 0
    for cg_dir in unique_dirs:
        val = read_cg_pgmajfault_fn(cg_dir)
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise RuntimeError(f"Invalid cgroup pgmajfault={val!r} for {cg_dir}")
        total += val
    return total


def verify_paths_not_on_device_major(
    paths: tuple[Path, ...],
    forbidden_major: int,
    *,
    required_paths: tuple[Path, ...] = (Path("/var/lib/light_ai"),),
) -> list[dict[str, Any]]:
    """Fail-closed if any required path is missing or any existing path is on forbidden_major."""
    req_set = set(required_paths)
    violations: list[dict[str, Any]] = []
    for p in paths:
        try:
            st = os.stat(p)
        except FileNotFoundError as exc:
            if p.is_symlink():
                raise RuntimeError(f"Dangling symlink for persistent path: {p}") from exc
            if p in req_set:
                raise RuntimeError(f"Required persistent path missing: {p}") from exc
            continue
        except OSError as exc:
            raise RuntimeError(f"Failed to stat persistent path {p}: {exc}") from exc
        maj = os.major(st.st_dev)
        minor = os.minor(st.st_dev)
        if maj == forbidden_major:
            violations.append({"path": str(p), "dev_major": maj, "dev_minor": minor})
    if violations:
        raise RuntimeError(f"Persistent Aurora path(s) reside on forbidden eMMC major {forbidden_major}: {violations}")
    return violations


def scan_cgroup_writable_fds_on_major(
    cg_dirs: tuple[Path, ...],
    forbidden_major: int,
    proc_root: Path = Path("/proc"),
) -> list[dict[str, Any]]:
    """Inspect open writable FDs of all PIDs in cg_dirs; fail closed on EACCES."""
    violations: list[dict[str, Any]] = []
    seen_pids: set[int] = set()
    for cg_dir in tuple(dict.fromkeys(cg_dirs)):
        procs_files = sorted(cg_dir.rglob("cgroup.procs"))
        if not procs_files:
            procs_files = [cg_dir / "cgroup.procs"]
        for procs_p in procs_files:
            try:
                raw_pids = procs_p.read_text(encoding="utf-8").splitlines()
            except OSError as exc:
                raise RuntimeError(f"Failed to read {procs_p}: {exc}") from exc
            for line in raw_pids:
                tok = line.strip()
                if not tok:
                    continue
                try:
                    pid = int(tok)
                except ValueError as exc:
                    raise RuntimeError(f"Malformed PID '{tok}' in {procs_p}") from exc
                if pid in seen_pids:
                    continue
                seen_pids.add(pid)
                pid_dir = proc_root / str(pid)
                fd_dir = pid_dir / "fd"
                fdinfo_dir = pid_dir / "fdinfo"
                try:
                    entries = list(fd_dir.iterdir())
                except PermissionError as exc:
                    raise RuntimeError(
                        f"Permission denied inspecting {fd_dir} (run with sudo or CAP_SYS_PTRACE for cgroup-fd audit)"
                    ) from exc
                except (FileNotFoundError, ProcessLookupError):
                    continue
                if not fdinfo_dir.is_dir():
                    if not pid_dir.exists():
                        continue
                    raise RuntimeError(f"Missing fdinfo directory for PID {pid}: {fdinfo_dir}")
                for fd_entry in entries:
                    fd_name = fd_entry.name
                    fdinfo_p = fdinfo_dir / fd_name
                    try:
                        info_text = fdinfo_p.read_text(encoding="utf-8")
                    except PermissionError as exc:
                        raise RuntimeError(f"Permission denied reading {fdinfo_p}") from exc
                    except (FileNotFoundError, ProcessLookupError):
                        if fd_entry.exists():
                            raise RuntimeError(f"Missing fdinfo file for open FD {fd_entry}: {fdinfo_p}")
                        continue
                    flags_val: int | None = None
                    for info_line in info_text.splitlines():
                        if info_line.startswith("flags:"):
                            try:
                                flags_val = int(info_line.split(":", 1)[1].strip(), 8)
                            except ValueError:
                                flags_val = None
                            break
                    if flags_val is None:
                        raise RuntimeError(f"Missing or malformed flags in {fdinfo_p}")
                    if (flags_val & os.O_ACCMODE) not in (os.O_WRONLY, os.O_RDWR):
                        continue
                    try:
                        st = os.stat(fd_entry)
                        target = os.readlink(fd_entry)
                    except PermissionError as exc:
                        raise RuntimeError(f"Permission denied statting {fd_entry}") from exc
                    except (FileNotFoundError, ProcessLookupError):
                        continue
                    maj = os.major(st.st_dev)
                    if maj == forbidden_major:
                        violations.append(
                            {
                                "pid": pid,
                                "fd": fd_name,
                                "target": target,
                                "dev_major": maj,
                                "dev_minor": os.minor(st.st_dev),
                                "flags_octal": oct(flags_val),
                            }
                        )
    return violations


def read_meminfo_used_and_swap_mib(proc_root: Path = Path("/proc")) -> tuple[float, float]:
    meminfo_p = proc_root / "meminfo"
    try:
        lines = meminfo_p.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise RuntimeError(f"Failed to read {meminfo_p}: {exc}") from exc

    mem_total_kb = -1
    mem_avail_kb = -1
    swap_total_kb = 0
    swap_free_kb = 0
    for line in lines:
        parts = line.split()
        if len(parts) < 2:
            continue
        key = parts[0].rstrip(":")
        try:
            val = int(parts[1])
        except ValueError:
            continue
        if key == "MemTotal":
            mem_total_kb = val
        elif key == "MemAvailable":
            mem_avail_kb = val
        elif key == "SwapTotal":
            swap_total_kb = val
        elif key == "SwapFree":
            swap_free_kb = val

    if mem_total_kb <= 0 or mem_avail_kb < 0:
        raise RuntimeError(f"Invalid or incomplete {meminfo_p}: MemTotal={mem_total_kb} MemAvailable={mem_avail_kb}")
    used_mib = max(0, mem_total_kb - mem_avail_kb) / 1024.0
    swap_mib = max(0, swap_total_kb - swap_free_kb) / 1024.0
    return used_mib, swap_mib


def read_pgmajfault(proc_root: Path = Path("/proc")) -> int:
    vmstat_p = proc_root / "vmstat"
    try:
        lines = vmstat_p.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise RuntimeError(f"Failed to read {vmstat_p}: {exc}") from exc
    for line in lines:
        parts = line.split()
        if len(parts) == 2 and parts[0] == "pgmajfault":
            try:
                return int(parts[1])
            except ValueError as exc:
                raise RuntimeError(f"Malformed pgmajfault in {vmstat_p}: {line}") from exc
    raise RuntimeError(f"Missing pgmajfault counter in {vmstat_p}")


def read_block_sectors_written(sys_block_root: Path, dev_name: str) -> int:
    dev_name = _validate_block_dev_name(dev_name)
    stat_p = sys_block_root / dev_name / "stat"
    try:
        fields = stat_p.read_text(encoding="utf-8").split()
    except OSError as exc:
        raise RuntimeError(f"Failed to read block stats at {stat_p}: {exc}") from exc
    if len(fields) < 7:
        raise RuntimeError(f"Malformed block stats at {stat_p}: expected >= 7 fields, got {len(fields)}")
    try:
        return int(fields[6])
    except ValueError as exc:
        raise RuntimeError(f"Non-integer sector count in {stat_p}: {fields[6]}") from exc


def read_thermal_and_throttle(sys_thermal_root: Path = Path("/sys/class/thermal")) -> tuple[float, int]:
    if not sys_thermal_root.is_dir():
        raise RuntimeError(f"Thermal sysfs directory missing: {sys_thermal_root}")
    max_temp_c = 0.0
    found_temp = False
    throttle_active = 0
    for entry in sorted(sys_thermal_root.iterdir()):
        name = entry.name
        if name.startswith("thermal_zone"):
            mc = read_int_file(entry / "temp")
            if mc is not None and mc > 0:
                found_temp = True
                max_temp_c = max(max_temp_c, mc / 1000.0)
        elif name.startswith("cooling_device"):
            cur = read_int_file(entry / "cur_state")
            if cur is not None and cur > 0:
                throttle_active += 1
    if not found_temp or max_temp_c <= 0.0:
        raise RuntimeError(f"No valid positive thermal_zone temperature found under {sys_thermal_root}")
    return max_temp_c, throttle_active


def scan_dmesg_counts(dmesg_text: str) -> tuple[int, int]:
    oops = 0
    oom = 0
    for line in dmesg_text.splitlines():
        if _OOPS_RE.search(line):
            oops += 1
        if _OOM_RE.search(line):
            oom += 1
    return oops, oom


def default_read_dmesg() -> str:
    for cmd in (["dmesg"], ["sudo", "-n", "dmesg"]):
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=10.0)
            if res.returncode == 0:
                return res.stdout
        except (OSError, subprocess.SubprocessError):
            continue
    raise RuntimeError("Failed to read kernel dmesg via dmesg and sudo -n dmesg")


def default_unit_active_state(unit: str) -> str:
    try:
        res = subprocess.run(
            ["systemctl", "show", "-p", "ActiveState", "--value", unit],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if res.returncode == 0:
            return res.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def fetch_telemetry_snapshot(url: str, token: str = "", timeout_s: float = 2.0) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Telemetry HTTP status {resp.status}")
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Telemetry HTTP error {exc.code}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Telemetry connection failed: {exc.reason}") from exc
    data = loads_strict_json(raw)
    if not isinstance(data, dict):
        raise ValueError("Telemetry snapshot must be a JSON object")
    if "error" in data:
        raise RuntimeError(f"Telemetry snapshot error: {data['error']}")
    return data


def parse_vocos_smoke_report(report_path: Path) -> dict[str, Any]:
    data = burnin_eval.load_json_nofollow(report_path)
    lat = data.get("latency_ms")
    if not isinstance(lat, dict):
        raise ValueError("vocos_npu_smoke report missing latency_ms object")
    istft = lat.get("npu_istft")
    per_frame = lat.get("npu_per_frame")
    raw_p95: Any = None
    if isinstance(istft, dict) and "p95_ms" in istft:
        raw_p95 = istft["p95_ms"]
    elif isinstance(per_frame, dict) and "p95_ms" in per_frame:
        raw_p95 = per_frame["p95_ms"]
    p95 = _require_finite_number(raw_p95, "vocos_npu_smoke p95_ms")
    err_cnt = _require_strict_int(data.get("error_count", 0), "vocos_npu_smoke error_count")
    non_fin = _require_strict_int(data.get("non_finite_samples", 0), "vocos_npu_smoke non_finite_samples")
    return {
        "verdict": str(data.get("verdict", "UNKNOWN")),
        "p95_ms": p95,
        "error_count": err_cnt,
        "non_finite_samples": non_fin,
    }


def parse_core2_bench_json(path: Path) -> tuple[float | None, float | None]:
    """Optional helper to read pre-measured CORE_2 DistilHuBERT/Vocos latency JSON."""
    data = burnin_eval.load_json_nofollow(path)
    distil_p95: float | None = None
    vocos_p95: float | None = None
    for key in ("distilhubert_l2", "distilhubert", "distil"):
        entry = data.get(key)
        if isinstance(entry, dict):
            val = entry.get("p95_ms", entry.get("p99_ms"))
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val >= 0.0:
                distil_p95 = float(val)
                break
    for key in ("vocos_t1_cpp", "vocos_cpp", "vocos_t1", "vocos"):
        entry = data.get(key)
        if isinstance(entry, dict):
            val = entry.get("npu_istft_p95_ms", entry.get("p95_ms", entry.get("npu_istft_p99_ms")))
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val >= 0.0:
                vocos_p95 = float(val)
                break
    return distil_p95, vocos_p95


def default_run_bion_inspect(bin_path: str, bion_path: Path, schema_hash: str = "") -> int:
    cmd = [bin_path, str(bion_path), "--verify-only"]
    if schema_hash:
        cmd.extend(["--schema-hash", schema_hash])
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30.0)
    return int(res.returncode)


def default_run_vocos_smoke(
    bin_path: str,
    model_path: Path,
    report_path: Path,
    frames: int,
    cycles: int,
) -> dict[str, Any]:
    report_path.unlink(missing_ok=True)
    cmd = [
        bin_path,
        "--model",
        str(model_path),
        "--report",
        str(report_path),
        "--frames",
        str(frames),
        "--cycles",
        str(cycles),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180.0)
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()[:200]
        raise RuntimeError(f"vocos_npu_smoke failed (rc={res.returncode}): {detail}")
    parsed = parse_vocos_smoke_report(report_path)
    if parsed["verdict"] != "PASS":
        raise RuntimeError(f"vocos_npu_smoke verdict={parsed['verdict']} (expected PASS)")
    parsed["returncode"] = 0
    return parsed


@dataclass
class SysSensors:
    """Dependency-injectable hardware sensor interface for offline testability."""

    read_cgroup: Callable[[Path | None], dict[str, Any]] = read_cgroup_mem
    resolve_unit_cgroup: Callable[[str], Path] = default_resolve_unit_cgroup
    read_meminfo: Callable[[], tuple[float, float]] = read_meminfo_used_and_swap_mib
    read_pgmajfault: Callable[[], int] = read_pgmajfault
    read_cgroup_pgmajfault: Callable[[Path], int] = read_cgroup_pgmajfault
    read_sectors_written: Callable[[str], int] = lambda dev: read_block_sectors_written(Path("/sys/block"), dev)
    read_emmc_major: Callable[[str], int] = lambda dev: read_block_major(Path("/sys/block"), dev)
    scan_emmc_fds: Callable[[tuple[Path, ...], int], list[dict[str, Any]]] = scan_cgroup_writable_fds_on_major
    verify_nvme_paths: Callable[[tuple[Path, ...], int], list[dict[str, Any]]] = verify_paths_not_on_device_major
    read_thermal: Callable[[], tuple[float, int]] = read_thermal_and_throttle
    read_dmesg: Callable[[], str] = default_read_dmesg
    unit_state: Callable[[str], str] = default_unit_active_state
    fetch_snapshot: Callable[[str, str, float], dict[str, Any]] = fetch_telemetry_snapshot
    run_bion_inspect: Callable[[str, Path, str], int] = default_run_bion_inspect
    run_vocos_smoke: Callable[[str, Path, Path, int, int], dict[str, Any]] = default_run_vocos_smoke
    sleep_fn: Callable[[float], None] = time.sleep
    monotonic_fn: Callable[[], float] = time.monotonic


def _extract_snapshot_metrics(snap: dict[str, Any]) -> dict[str, Any]:
    perf = snap.get("perf")
    training = snap.get("training")
    temps = snap.get("temps_c")
    rss = snap.get("rss_kib")
    if not isinstance(perf, dict) or not isinstance(training, dict) or not isinstance(temps, dict):
        raise ValueError("Telemetry snapshot missing required perf/training/temps_c sections")

    rt_p99 = _require_finite_number(perf.get("rt_p99_jitter_ms"), "perf.rt_p99_jitter_ms")
    ion_drift = _require_finite_number(training.get("ion_drift_max"), "training.ion_drift_max")
    nonfinite = _require_strict_int(training.get("nonfinite_mask"), "training.nonfinite_mask")
    soc_temp = _require_finite_number(temps.get("soc"), "temps_c.soc")

    rss_sum_kib = 0.0
    if isinstance(rss, dict):
        for v in rss.values():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0:
                rss_sum_kib += float(v)
    cg_kib = training.get("cgroup_mem_kib")
    if isinstance(cg_kib, (int, float)) and not isinstance(cg_kib, bool) and math.isfinite(cg_kib) and cg_kib > 0:
        mem_mib = float(cg_kib) / 1024.0
    else:
        mem_mib = rss_sum_kib / 1024.0
    return {
        "rt_p99_ms": rt_p99,
        "ion_drift_max": ion_drift,
        "nonfinite_mask": nonfinite,
        "soc_temp_c": soc_temp,
        "mem_mib": mem_mib,
    }


def collect_t3_burnin(
    *,
    mode: str,
    phase_durations_s: tuple[float, ...],
    poll_interval_s: float,
    cgroup_dir: Path | None,
    telemetry_url: str,
    telemetry_token: str,
    units: tuple[str, ...],
    nvme_dev: str,
    emmc_dev: str,
    emmc_audit_mode: str = "auto",
    persistent_paths: tuple[Path, ...] = DEFAULT_PERSISTENT_PATHS,
    vocos_bin: str,
    vocos_model: Path | None,
    vocos_frames: int,
    vocos_cycles: int,
    bion_inspect_bin: str,
    bion_path: Path | None,
    schema_hash: str,
    distil_p95_ms: float | None,
    vocos_p95_ms: float | None,
    work_dir: Path,
    sensors: SysSensors,
) -> dict[str, Any]:
    """Run all 5 K-53 burn-in phases and return strict burnin-1h input JSON."""
    if vocos_frames <= 0 or vocos_cycles <= 0:
        raise ValueError(f"--vocos-frames ({vocos_frames}) and --vocos-cycles ({vocos_cycles}) must be > 0")
    if distil_p95_ms is not None:
        _require_finite_number(distil_p95_ms, "distil_p95_ms")
    if vocos_p95_ms is not None:
        _require_finite_number(vocos_p95_ms, "vocos_p95_ms")
    if emmc_audit_mode not in ("auto", "cgroup-fd", "whole-disk"):
        raise ValueError(f"Unsupported --emmc-audit-mode: {emmc_audit_mode}")

    bridge_state = sensors.unit_state(BRIDGE_UNIT)
    if bridge_state in _BUSY_UNIT_STATES:
        raise RuntimeError(f"Refusing T3 burn-in while {BRIDGE_UNIT} is {bridge_state}")

    resolved_emmc_mode = (
        ("cgroup-fd" if mode == "live-systemd" else "whole-disk")
        if emmc_audit_mode == "auto"
        else emmc_audit_mode
    )

    cg_dirs: tuple[Path, ...] = ()
    if mode == "live-systemd":
        if not units and cgroup_dir is None:
            raise ValueError("live-systemd requires at least one unit or --cgroup-dir")
        for unit in units:
            st = sensors.unit_state(unit)
            if st != "active":
                raise RuntimeError(f"Required unit {unit} is not active (ActiveState={st})")
        if distil_p95_ms is None or vocos_p95_ms is None:
            raise ValueError(
                "live-systemd requires --distil-p95-ms and --vocos-p95-ms (or --core2-bench-json) "
                "because /api/v1/snapshot does not expose NPU per-model p95"
            )
        cg_dirs = (cgroup_dir,) if cgroup_dir is not None else tuple(sensors.resolve_unit_cgroup(u) for u in units)
    elif mode == "standalone-probes":
        voice_state = sensors.unit_state(VOICE_UNIT)
        if voice_state in _BUSY_UNIT_STATES:
            raise RuntimeError(
                f"Refusing standalone CORE_2 probe while {VOICE_UNIT} is {voice_state} (rknpu Oops #329 guard)"
            )
        if vocos_model is None and vocos_p95_ms is None:
            raise ValueError("standalone-probes requires --vocos-model or --vocos-p95-ms")
        if distil_p95_ms is None:
            raise ValueError("standalone-probes requires --distil-p95-ms or --core2-bench-json")
        if cgroup_dir is not None:
            cg_dirs = (cgroup_dir,)
        if resolved_emmc_mode == "cgroup-fd" and not cg_dirs:
            raise ValueError("--emmc-audit-mode cgroup-fd in standalone-probes requires --cgroup-dir")
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    emmc_major: int | None = None
    if resolved_emmc_mode == "cgroup-fd":
        emmc_major = sensors.read_emmc_major(emmc_dev)
        sensors.verify_nvme_paths(persistent_paths, emmc_major)

    dmesg_oops_before, dmesg_oom_before = scan_dmesg_counts(sensors.read_dmesg())
    nvme_sec_before = sensors.read_sectors_written(nvme_dev)
    emmc_sec_before = sensors.read_sectors_written(emmc_dev)

    if cg_dirs:
        cg_before = aggregate_cgroups_mem(cg_dirs, sensors.read_cgroup, require_swap=(mode == "live-systemd"))
    else:
        cg_before = sensors.read_cgroup(None)
    oom_cg_before = int(cg_before.get("oom_kill", 0))
    host_pgmajfault_before = sensors.read_pgmajfault()
    pgmajfault_source = "cgroup_memory_stat" if cg_dirs else "proc_vmstat"
    t_start = sensors.monotonic_fn()

    phases_out: dict[str, dict[str, Any]] = {}
    total_nan_inf = 0
    total_ion_drift = 0.0
    total_crc_errors = 0
    total_wal_rt_violations = 0
    host_swap_max_diag = 0.0
    cg_mem_source = str(cg_before.get("source", "unavailable"))
    emmc_fd_violations: dict[tuple[int, str, str], dict[str, Any]] = {}

    for phase_name, dur_s in zip(burnin_eval.REQUIRED_PHASES, phase_durations_s):
        majflt_start = (
            aggregate_cgroups_pgmajfault(cg_dirs, sensors.read_cgroup_pgmajfault)
            if cg_dirs
            else sensors.read_pgmajfault()
        )
        p_mem_peak = 0.0
        p_swap_max = 0.0
        p_temp_max = 0.0
        p_throttle = 0
        p_rt_p99 = 0.0
        p_vocos_p95 = vocos_p95_ms if vocos_p95_ms is not None else 0.0
        p_distil_p95 = float(distil_p95_ms)

        deadline = sensors.monotonic_fn() + dur_s
        polls = 0
        while True:
            used_mib, sys_swap_mib = sensors.read_meminfo()
            host_swap_max_diag = max(host_swap_max_diag, sys_swap_mib)
            if cg_dirs:
                cg = aggregate_cgroups_mem(cg_dirs, sensors.read_cgroup, require_swap=(mode == "live-systemd"))
                cg_mem_source = str(cg.get("source", cg_mem_source))
                mem_sample = float(cg["peak_mib"])
                swap_sample = float(cg["swap_mib"]) if cg.get("swap_mib") is not None else sys_swap_mib
            else:
                cg = sensors.read_cgroup(None)
                cg_mem_source = str(cg.get("source", cg_mem_source))
                mem_sample = float(cg["peak_mib"]) if cg.get("peak_mib") is not None else used_mib
                swap_sample = float(cg["swap_mib"]) if cg.get("swap_mib") is not None else sys_swap_mib

            temp_c, throt = sensors.read_thermal()
            p_mem_peak = max(p_mem_peak, mem_sample)
            p_swap_max = max(p_swap_max, swap_sample)
            p_temp_max = max(p_temp_max, temp_c)
            p_throttle += throt

            if resolved_emmc_mode == "cgroup-fd" and emmc_major is not None:
                for v in sensors.scan_emmc_fds(cg_dirs, emmc_major):
                    key = (int(v["pid"]), str(v["fd"]), str(v["target"]))
                    emmc_fd_violations[key] = v

            if mode == "live-systemd":
                snap = sensors.fetch_snapshot(telemetry_url, telemetry_token, 2.0)
                sm = _extract_snapshot_metrics(snap)
                p_rt_p99 = max(p_rt_p99, sm["rt_p99_ms"])
                p_temp_max = max(p_temp_max, sm["soc_temp_c"])
                total_ion_drift = max(total_ion_drift, sm["ion_drift_max"])
                if sm["nonfinite_mask"] != 0:
                    total_nan_inf += 1
                if phase_name == "fault_injections" and sm["rt_p99_ms"] > burnin_eval.RT_P99_MAX_MS:
                    total_wal_rt_violations += 1
            elif polls == 0 and vocos_model is not None:
                rep_p = work_dir / f"vocos_{phase_name}.json"
                vres = sensors.run_vocos_smoke(vocos_bin, vocos_model, rep_p, vocos_frames, vocos_cycles)
                if int(vres.get("returncode", 0)) != 0:
                    raise RuntimeError(f"vocos_npu_smoke failed in {phase_name} (rc={vres.get('returncode')})")
                if str(vres.get("verdict", "")) != "PASS":
                    raise RuntimeError(f"vocos_npu_smoke verdict={vres.get('verdict')} in {phase_name}")
                p_vocos_p95 = max(p_vocos_p95, _require_finite_number(vres.get("p95_ms"), "vocos p95_ms"))
                total_nan_inf += _require_strict_int(vres.get("non_finite_samples", 0), "vocos non_finite_samples")
                if _require_strict_int(vres.get("error_count", 0), "vocos error_count") > 0:
                    raise RuntimeError(f"vocos_npu_smoke reported error_count={vres.get('error_count')} in {phase_name}")

            polls += 1
            remaining = deadline - sensors.monotonic_fn()
            if remaining <= 0.0:
                break
            sensors.sleep_fn(min(poll_interval_s, remaining))

        if bion_path is not None:
            rc = sensors.run_bion_inspect(bion_inspect_bin, bion_path, schema_hash)
            if rc != 0:
                total_crc_errors += 1

        majflt_end = (
            aggregate_cgroups_pgmajfault(cg_dirs, sensors.read_cgroup_pgmajfault)
            if cg_dirs
            else sensors.read_pgmajfault()
        )
        majflt_delta = max(0, majflt_end - majflt_start)
        phases_out[phase_name] = {
            "cgroup_memory_peak_mib": round(p_mem_peak, 3),
            "swap_mib": round(p_swap_max, 3),
            "major_page_fault_delta": int(majflt_delta),
            "max_soc_temp_c": round(p_temp_max, 2),
            "throttle_events": int(p_throttle),
            "rt_p99_ms": round(p_rt_p99, 4),
            "npu_distil_p95_ms": round(p_distil_p95, 4),
            "npu_vocos_p95_ms": round(p_vocos_p95, 4),
        }

    elapsed_s = max(1.0, sensors.monotonic_fn() - t_start)
    host_pgmajfault_after = sensors.read_pgmajfault()
    host_pgmajfault_delta_diag = max(0, host_pgmajfault_after - host_pgmajfault_before)
    nvme_sec_after = sensors.read_sectors_written(nvme_dev)
    emmc_sec_after = sensors.read_sectors_written(emmc_dev)
    nvme_bytes = max(0, nvme_sec_after - nvme_sec_before) * SECTOR_BYTES
    host_emmc_bytes = max(0, emmc_sec_after - emmc_sec_before) * SECTOR_BYTES
    nvme_1h_gib = (nvme_bytes / BYTES_PER_GIB) * (3600.0 / elapsed_s if elapsed_s < 3600.0 else 1.0)

    emmc_gate_value = len(emmc_fd_violations) if resolved_emmc_mode == "cgroup-fd" else host_emmc_bytes

    dmesg_oops_after, dmesg_oom_after = scan_dmesg_counts(sensors.read_dmesg())
    if cg_dirs:
        cg_after = aggregate_cgroups_mem(cg_dirs, sensors.read_cgroup, require_swap=(mode == "live-systemd"))
    else:
        cg_after = sensors.read_cgroup(None)
    oom_cg_delta = max(0, int(cg_after.get("oom_kill", 0)) - oom_cg_before)
    oom_total = max(0, dmesg_oom_after - dmesg_oom_before) + oom_cg_delta

    return {
        "schema_version": 1,
        "collected_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance": {
            "mode": mode,
            "elapsed_s": round(elapsed_s, 3),
            "phase_durations_s": list(phase_durations_s),
            "cgroup_memory_source": cg_mem_source,
            "cgroup_dirs": [str(d) for d in cg_dirs],
            "emmc_audit_mode": resolved_emmc_mode,
            "host_swap_mib_diag": round(host_swap_max_diag, 3),
            "pgmajfault_source": pgmajfault_source,
            "host_pgmajfault_delta_diag": int(host_pgmajfault_delta_diag),
            "host_emmc_writes_bytes_diag": int(host_emmc_bytes),
            "emmc_fd_violations": list(emmc_fd_violations.values())[:32],
        },
        "phases": phases_out,
        "totals": {
            "nvme_1h_gib": round(nvme_1h_gib, 6),
            "emmc_writes_bytes": int(emmc_gate_value),
            "wal_burst_rt_violations": int(total_wal_rt_violations),
            "dmesg_oops_count": int(max(0, dmesg_oops_after - dmesg_oops_before)),
            "nan_inf_count": int(total_nan_inf),
            "ion_drift_max": float(total_ion_drift),
            "crc32c_errors": int(total_crc_errors),
            "oom_kills": int(oom_total),
        },
    }


def make_dry_run_sensors() -> SysSensors:
    clock = [0.0]

    def _mono() -> float:
        return clock[0]

    def _sleep(dt: float) -> None:
        clock[0] += max(0.0, dt)

    return SysSensors(
        read_cgroup=lambda _d: {
            "peak_mib": 639.0,
            "current_mib": 600.0,
            "swap_mib": 0.0,
            "oom_kill": 0,
            "source": "dry_run_synthetic",
        },
        resolve_unit_cgroup=lambda u: Path(f"/sys/fs/cgroup/dry_run/{u}"),
        read_meminfo=lambda: (1820.0, 3.8),
        read_pgmajfault=lambda: 100,
        read_cgroup_pgmajfault=lambda _d: 0,
        read_sectors_written=lambda dev: 1024 if dev.startswith("nvme") else 0,
        read_emmc_major=lambda _dev: 179,
        scan_emmc_fds=lambda _cgs, _maj: [],
        verify_nvme_paths=lambda _paths, _maj: [],
        read_thermal=lambda: (44.5, 0),
        read_dmesg=lambda: "",
        unit_state=lambda u: "inactive" if u == BRIDGE_UNIT else "active",
        fetch_snapshot=lambda _u, _t, _to: {
            "perf": {"rt_p99_jitter_ms": 0.72},
            "training": {"ion_drift_max": 2.85e-14, "nonfinite_mask": 0, "cgroup_mem_kib": 1964032},
            "temps_c": {"soc": 44.5},
            "rss_kib": {"core": 1100000, "voice": 500000},
        },
        run_bion_inspect=lambda _b, _p, _s: 0,
        run_vocos_smoke=lambda _b, _m, _r, _f, _c: {
            "verdict": "PASS",
            "p95_ms": 2.95,
            "error_count": 0,
            "non_finite_samples": 0,
            "returncode": 0,
        },
        sleep_fn=_sleep,
        monotonic_fn=_mono,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Day-0 T3 1h burn-in collector + bio_burnin_and_ablation_runner evaluator")
    p.add_argument("--mode", choices=("live-systemd", "standalone-probes"), required=True)
    p.add_argument("--output", type=Path, required=True, help="Path to write collected burnin-1h input JSON")
    p.add_argument("--verdict-output", type=Path, default=None, help="Optional path to write burnin-1h verdict JSON")
    p.add_argument("--phase-durations", default="300,1200,900,600,600", help="5 comma-separated phase durations (s)")
    p.add_argument("--poll-interval-sec", type=float, default=5.0)
    p.add_argument("--telemetry-url", default=DEFAULT_TELEMETRY_URL)
    p.add_argument("--bearer-token-file", type=Path, default=None)
    p.add_argument("--cgroup-dir", type=Path, default=None)
    p.add_argument("--units", nargs="+", default=list(DEFAULT_UNITS))
    p.add_argument("--nvme-dev", default="nvme0n1")
    p.add_argument("--emmc-dev", default="mmcblk0")
    p.add_argument("--emmc-audit-mode", choices=("auto", "cgroup-fd", "whole-disk"), default="auto")
    p.add_argument("--vocos-bin", default="/opt/light_ai/bin/vocos_npu_smoke")
    p.add_argument("--vocos-model", type=Path, default=None)
    p.add_argument("--vocos-frames", type=int, default=200)
    p.add_argument("--vocos-cycles", type=int, default=2)
    p.add_argument("--bion-inspect-bin", default="/opt/light_ai/bin/bion_inspect")
    p.add_argument("--bion-path", type=Path, default=None)
    p.add_argument("--schema-hash", default="")
    p.add_argument("--core2-bench-json", type=Path, default=None)
    p.add_argument("--distil-p95-ms", type=float, default=None)
    p.add_argument("--vocos-p95-ms", type=float, default=None)
    p.add_argument("--dry-run", action="store_true", help="Synthetic DI run without live CoolPi hardware access")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return EXIT_OK if exc.code == 0 else EXIT_USAGE_ERROR

    try:
        out_path = validate_no_tmp_and_no_symlink(args.output, "--output")
        verdict_path = (
            validate_no_tmp_and_no_symlink(args.verdict_output, "--verdict-output")
            if args.verdict_output is not None
            else None
        )
        for p_val, p_lbl in (
            (args.bearer_token_file, "--bearer-token-file"),
            (args.core2_bench_json, "--core2-bench-json"),
            (args.cgroup_dir, "--cgroup-dir"),
            (args.vocos_model, "--vocos-model"),
            (args.bion_path, "--bion-path"),
        ):
            if p_val is not None:
                validate_no_tmp_and_no_symlink(p_val, p_lbl)

        durations = parse_phase_durations(args.phase_durations)
        if not math.isfinite(args.poll_interval_sec) or args.poll_interval_sec <= 0.0:
            raise ValueError("--poll-interval-sec must be finite and > 0")
        if args.vocos_frames <= 0:
            raise ValueError("--vocos-frames must be > 0")
        if args.vocos_cycles <= 0:
            raise ValueError("--vocos-cycles must be > 0")

        distil_p95 = args.distil_p95_ms
        vocos_p95 = args.vocos_p95_ms
        if distil_p95 is not None:
            distil_p95 = _require_finite_number(distil_p95, "--distil-p95-ms")
        if vocos_p95 is not None:
            vocos_p95 = _require_finite_number(vocos_p95, "--vocos-p95-ms")

        if args.core2_bench_json is not None:
            b_distil, b_vocos = parse_core2_bench_json(args.core2_bench_json)
            if distil_p95 is None:
                distil_p95 = b_distil
            if vocos_p95 is None:
                vocos_p95 = b_vocos

        token = ""
        if args.bearer_token_file is not None:
            token = read_text_nofollow(args.bearer_token_file).strip()

        sensors = make_dry_run_sensors() if args.dry_run else SysSensors()
        if args.dry_run:
            if distil_p95 is None:
                distil_p95 = 35.10
            if vocos_p95 is None:
                vocos_p95 = 3.01
            if args.mode == "standalone-probes":
                sensors.unit_state = lambda _u: "inactive"

        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = collect_t3_burnin(
            mode=args.mode,
            phase_durations_s=durations,
            poll_interval_s=args.poll_interval_sec,
            cgroup_dir=args.cgroup_dir,
            telemetry_url=args.telemetry_url,
            telemetry_token=token,
            units=tuple(args.units),
            nvme_dev=args.nvme_dev,
            emmc_dev=args.emmc_dev,
            emmc_audit_mode=args.emmc_audit_mode,
            vocos_bin=args.vocos_bin,
            vocos_model=args.vocos_model,
            vocos_frames=args.vocos_frames,
            vocos_cycles=args.vocos_cycles,
            bion_inspect_bin=args.bion_inspect_bin,
            bion_path=args.bion_path,
            schema_hash=args.schema_hash,
            distil_p95_ms=distil_p95,
            vocos_p95_ms=vocos_p95,
            work_dir=out_path.parent,
            sensors=sensors,
        )
        burnin_eval.write_json_atomic(out_path, payload)
        verdict = burnin_eval.evaluate_burnin_1h(payload)
        verdict["dry_run"] = bool(args.dry_run)
        if verdict_path is not None:
            verdict_path.parent.mkdir(parents=True, exist_ok=True)
            burnin_eval.write_json_atomic(verdict_path, verdict)
        print(json.dumps(verdict, indent=2, sort_keys=True, allow_nan=False))
        return EXIT_OK if verdict.get("gate_pass") else EXIT_GATE_FAIL
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        err = {"verdict": "ERROR", "gate_pass": False, "error": str(exc)}
        print(json.dumps(err, indent=2, sort_keys=True, allow_nan=False))
        return EXIT_INTERNAL_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
