#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""PR-W5-03: 72-hour AC-SOAK-300K preparation harness and invariant monitor.

Preparation-only script (never auto-executes on board). Performs fail-closed
preflight checks, monitors all observed target PIDs (never defaults to
os.getpid()), enforces RAM/thermal/NVMe/NaN/CRC32C/RT-p99/incident invariants,
handles SIGINT/SIGTERM via threading.Event().wait(), cleans up child process
groups via killpg, and writes JSON reports atomically with mode 0644.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import stat
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

MIN_VALID_RTC_EPOCH_SEC = 1767225600  # 2026-01-01T00:00:00Z
MAX_RAM_USED_MIB = 2867.0
MAX_TEMP_C = 75.0
MAX_NVME_GIB_PER_DAY = 5.0
MAX_RT_P99_MS = 1.0
DEFAULT_MIN_NVME_FREE_GIB = 20.0
DEFAULT_DURATION_SEC = 72 * 3600
DEFAULT_POLL_INTERVAL_SEC = 10.0
REPORT_FILE_MODE = 0o644


@dataclass
class PreflightConfig:
    """Inputs for fail-closed preflight checks."""

    min_nvme_free_gib: float = DEFAULT_MIN_NVME_FREE_GIB
    min_rtc_epoch_sec: int = MIN_VALID_RTC_EPOCH_SEC
    nvme_path: str = "."
    bridge_unit: str = "aurora-bridge.service"
    curiosity_unit: str = "light-ai-curiosity.service"
    voice_cmdline_forbidden_token: str = "curiosity"


@dataclass
class PreflightResult:
    """Structured result of fail-closed preflight verification."""

    ok: bool
    reasons: List[str] = field(default_factory=list)
    bridge_state: str = ""
    curiosity_state: str = ""
    voice_has_curiosity: bool = False
    nvme_free_gib: float = 0.0
    rtc_epoch_sec: float = 0.0


@dataclass
class SoakSample:
    """Single observation tick across all monitored PIDs and host sensors."""

    ts_mono_sec: float
    observed_pids: List[int]
    alive_pids: List[int]
    ram_used_mib: float
    temp_c: float
    nvme_written_gib_day: float
    bion_crc32c_errors: int
    rt_p99_ms: float
    incident_count: int
    extra_floats: Dict[str, float] = field(default_factory=dict)
    incident_scan_error: Optional[str] = None


@dataclass
class SoakInvariants:
    """Hard AC-SOAK-300K invariant thresholds."""

    max_ram_used_mib: float = MAX_RAM_USED_MIB
    max_temp_c: float = MAX_TEMP_C
    max_nvme_gib_per_day: float = MAX_NVME_GIB_PER_DAY
    max_bion_crc32c_errors: int = 0
    max_rt_p99_ms: float = MAX_RT_P99_MS
    max_incidents: int = 0


@dataclass
class SoakReport:
    """Final machine-readable soak report."""

    schema_version: str
    dry_run: bool
    verdict: str
    stop_reason: str
    started_epoch_sec: float
    finished_epoch_sec: float
    samples_collected: int
    observed_pids: List[int]
    preflight: Dict[str, object]
    breaches: List[str]
    peak_ram_used_mib: float
    peak_temp_c: float
    peak_nvme_gib_day: float
    peak_rt_p99_ms: float
    total_bion_crc32c_errors: int
    max_incident_count: int


def is_finite_number(val: object) -> bool:
    """Return True iff val is a finite float/int (rejects bool, NaN, +/-Inf)."""
    if isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return False


def is_strict_int(val: object) -> bool:
    """Return True iff val is an int and not a bool."""
    return isinstance(val, int) and not isinstance(val, bool)


def sanitize_json_value(obj: object) -> object:
    """Recursively replace non-finite floats with None for RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(v) for v in obj]
    return obj


def count_incidents_recursive(root_dir: str) -> Tuple[int, Optional[str]]:
    """Recursively count regular incident files using lstat (no symlink traversal).

    Fail-closed: any OSError, symlink, or non-regular/non-dir entry (FIFO,
    socket, device node) returns (count, error_message) so the caller
    immediately treats the scan as an invariant breach.
    """
    if not root_dir:
        return 0, "incident directory path is empty"
    try:
        root_st = os.lstat(root_dir)
    except OSError as exc:
        return 0, f"lstat failed on root {root_dir}: {exc}"
    if stat.S_ISLNK(root_st.st_mode):
        return 0, f"incident root is a symlink (forbidden): {root_dir}"
    if not stat.S_ISDIR(root_st.st_mode):
        return 0, f"incident root is not a directory: {root_dir}"

    count = 0
    stack: List[str] = [root_dir]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                entries = list(it)
        except OSError as exc:
            return count, f"scandir failed on {cur}: {exc}"
        for entry in entries:
            full_path = entry.path
            try:
                st = os.lstat(full_path)
            except OSError as exc:
                return count, f"lstat failed on {full_path}: {exc}"
            if stat.S_ISLNK(st.st_mode):
                return count, f"symlink encountered in incident dir: {full_path}"
            if stat.S_ISDIR(st.st_mode):
                stack.append(full_path)
            elif stat.S_ISREG(st.st_mode):
                count += 1
            else:
                return count, f"unexpected non-regular entry in incident dir: {full_path}"
    return count, None


def default_systemd_unit_state(unit_name: str) -> str:
    """Query systemd unit active state via systemctl is-active (fail-closed)."""
    try:
        proc = subprocess.run(
            ["systemctl", "is-active", "--", unit_name],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        out = proc.stdout.strip()
        return out if out else f"rc={proc.returncode}"
    except (OSError, subprocess.SubprocessError) as exc:
        return f"error:{exc}"


def default_voice_has_curiosity(
    forbidden_token: str,
    proc_root: str = "/proc",
) -> bool:
    """Check /proc for any light-ai-voice process carrying the curiosity flag.

    Fail-closed: returns True if proc_root is unavailable, unreadable, or if
    reading a live process cmdline fails with PermissionError or other OSError
    (only vanished PIDs raising FileNotFoundError/ProcessLookupError are skipped).
    """
    if not os.path.isdir(proc_root):
        return True
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return True
    for name in entries:
        if not name.isdigit():
            continue
        cmd_path = os.path.join(proc_root, name, "cmdline")
        try:
            with open(cmd_path, "rb") as fh:
                raw = fh.read()
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError:
            return True
        if not raw:
            continue
        cmdline = raw.replace(b"\x00", b" ").decode("ascii", errors="ignore")
        if "light-ai-voice" in cmdline and forbidden_token in cmdline:
            return True
    return False


def default_nvme_free_gib(path: str) -> float:
    """Return available filesystem space in GiB (fail-closed -> -1.0 on error)."""
    try:
        st = os.statvfs(path)
        return float(st.f_bavail * st.f_frsize) / float(1024 ** 3)
    except OSError:
        return -1.0


def run_preflight(
    cfg: PreflightConfig,
    unit_state_fn: Callable[[str], str] = default_systemd_unit_state,
    voice_curiosity_fn: Callable[[str], bool] = default_voice_has_curiosity,
    nvme_free_gib_fn: Callable[[str], float] = default_nvme_free_gib,
    now_epoch_fn: Callable[[], float] = time.time,
) -> PreflightResult:
    """Run all fail-closed AC-SOAK-300K preflight checks."""
    reasons: List[str] = []
    bridge_state = unit_state_fn(cfg.bridge_unit)
    if bridge_state not in ("inactive", "dead", "masked", "not-found"):
        reasons.append(f"{cfg.bridge_unit} must be paused/inactive, got '{bridge_state}'")

    curiosity_state = unit_state_fn(cfg.curiosity_unit)
    if curiosity_state not in ("inactive", "dead", "masked", "not-found"):
        reasons.append(f"{cfg.curiosity_unit} must be inactive, got '{curiosity_state}'")

    voice_has_curio = voice_curiosity_fn(cfg.voice_cmdline_forbidden_token)
    if voice_has_curio:
        reasons.append("light-ai-voice is running with forbidden curiosity flag")

    nvme_free = nvme_free_gib_fn(cfg.nvme_path)
    min_nvme_ok = is_finite_number(cfg.min_nvme_free_gib) and cfg.min_nvme_free_gib >= 0.0
    if not min_nvme_ok:
        reasons.append(
            f"invalid min_nvme_free_gib threshold: {cfg.min_nvme_free_gib!r}"
        )
    if not is_finite_number(nvme_free) or nvme_free < 0.0:
        reasons.append(f"invalid NVMe free space reading: {nvme_free!r}")
    elif min_nvme_ok and nvme_free < cfg.min_nvme_free_gib:
        reasons.append(
            f"NVMe free space {nvme_free:.2f} GiB < required {cfg.min_nvme_free_gib:.2f} GiB"
        )

    rtc_now = now_epoch_fn()
    if not is_finite_number(rtc_now) or rtc_now < float(cfg.min_rtc_epoch_sec):
        reasons.append(f"RTC epoch {rtc_now!r} < 2026 floor {cfg.min_rtc_epoch_sec}")

    return PreflightResult(
        ok=(len(reasons) == 0),
        reasons=reasons,
        bridge_state=bridge_state,
        curiosity_state=curiosity_state,
        voice_has_curiosity=voice_has_curio,
        nvme_free_gib=nvme_free,
        rtc_epoch_sec=rtc_now,
    )


def validate_observed_pids(pids: Sequence[int]) -> List[int]:
    """Validate explicit observed PIDs. Never falls back to os.getpid()."""
    if not pids:
        raise ValueError("observed_pids must be non-empty (never defaults to os.getpid())")
    self_pid = os.getpid()
    cleaned: List[int] = []
    seen = set()
    for pid in pids:
        if not is_strict_int(pid) or pid <= 0:
            raise ValueError(f"invalid PID: {pid!r}")
        if pid == self_pid:
            raise ValueError(f"self PID {self_pid} is forbidden as a monitored soak target")
        if pid not in seen:
            seen.add(pid)
            cleaned.append(pid)
    return cleaned


def evaluate_sample(sample: SoakSample, inv: SoakInvariants) -> List[str]:
    """Evaluate all AC-SOAK-300K invariants on a single sample (fail-closed)."""
    breaches: List[str] = []
    if not sample.observed_pids:
        breaches.append("observed_pids is empty")
    else:
        alive_set = set(sample.alive_pids)
        dead = [p for p in sample.observed_pids if p not in alive_set]
        if dead:
            breaches.append(f"monitored PIDs exited: {dead}")

    numeric_checks: List[Tuple[str, object]] = [
        ("ts_mono_sec", sample.ts_mono_sec),
        ("ram_used_mib", sample.ram_used_mib),
        ("temp_c", sample.temp_c),
        ("nvme_written_gib_day", sample.nvme_written_gib_day),
        ("rt_p99_ms", sample.rt_p99_ms),
    ]
    for key, val in sample.extra_floats.items():
        numeric_checks.append((f"extra.{key}", val))
    for name, val in numeric_checks:
        if not is_finite_number(val):
            breaches.append(f"non-finite value (NaN/Inf) in {name}: {val!r}")

    if is_finite_number(sample.ram_used_mib):
        if sample.ram_used_mib < 0.0:
            breaches.append(f"negative sentinel in ram_used_mib: {sample.ram_used_mib:.2f}")
        elif sample.ram_used_mib > inv.max_ram_used_mib:
            breaches.append(
                f"RAM_used {sample.ram_used_mib:.2f} MiB > {inv.max_ram_used_mib:.2f} MiB"
            )
    if is_finite_number(sample.temp_c) and sample.temp_c >= inv.max_temp_c:
        breaches.append(f"SoC temp {sample.temp_c:.2f} C >= {inv.max_temp_c:.2f} C")
    if is_finite_number(sample.nvme_written_gib_day):
        if sample.nvme_written_gib_day < 0.0:
            breaches.append(
                f"negative sentinel in nvme_written_gib_day: {sample.nvme_written_gib_day:.2f}"
            )
        elif sample.nvme_written_gib_day > inv.max_nvme_gib_per_day:
            breaches.append(
                f"NVMe write rate {sample.nvme_written_gib_day:.2f} GiB/day > "
                f"{inv.max_nvme_gib_per_day:.2f} GiB/day"
            )
    if not is_strict_int(sample.bion_crc32c_errors):
        breaches.append(
            f"invalid integer counter in bion_crc32c_errors: {sample.bion_crc32c_errors!r}"
        )
    elif sample.bion_crc32c_errors < 0:
        breaches.append(
            f"negative sentinel in bion_crc32c_errors: {sample.bion_crc32c_errors}"
        )
    elif sample.bion_crc32c_errors > inv.max_bion_crc32c_errors:
        breaches.append(
            f".bion CRC32C errors {sample.bion_crc32c_errors} > {inv.max_bion_crc32c_errors}"
        )
    if is_finite_number(sample.rt_p99_ms):
        if sample.rt_p99_ms < 0.0:
            breaches.append(f"negative sentinel in rt_p99_ms: {sample.rt_p99_ms:.3f}")
        elif sample.rt_p99_ms > inv.max_rt_p99_ms:
            breaches.append(f"RT p99 {sample.rt_p99_ms:.3f} ms > {inv.max_rt_p99_ms:.3f} ms")
    if sample.incident_scan_error is not None:
        breaches.append(f"incident scan fail-closed: {sample.incident_scan_error}")
    if not is_strict_int(sample.incident_count):
        breaches.append(
            f"invalid integer counter in incident_count: {sample.incident_count!r}"
        )
    elif sample.incident_count < 0:
        breaches.append(f"negative sentinel in incident_count: {sample.incident_count}")
    elif sample.incident_count > inv.max_incidents:
        breaches.append(
            f"incident count {sample.incident_count} > {inv.max_incidents}"
        )
    return breaches


class ManagedProcessGroup:
    """Spawn a child command in its own process group and clean up via killpg."""

    def __init__(self, argv: Sequence[str]) -> None:
        self._argv = list(argv)
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._pgid: Optional[int] = None
        self._terminated: bool = False

    @property
    def pid(self) -> Optional[int]:
        return self._proc.pid if self._proc is not None else None

    @property
    def pgid(self) -> Optional[int]:
        return self._pgid

    def start(self) -> int:
        if not self._argv:
            raise ValueError("argv must be non-empty")
        if self._proc is not None and not self._terminated:
            raise RuntimeError("process group is already active; call terminate_group() first")
        self._proc = subprocess.Popen(
            self._argv,
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._pgid = self._proc.pid
        self._terminated = False
        return self._proc.pid

    @staticmethod
    def _group_exists(pgid: int) -> bool:
        try:
            os.killpg(pgid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def _reap_once(self, timeout_sec: float) -> None:
        if self._proc is None or self._proc.returncode is not None:
            return
        try:
            self._proc.wait(timeout=max(0.05, timeout_sec))
        except subprocess.TimeoutExpired:
            pass

    def terminate_group(self, grace_sec: float = 2.0) -> None:
        if self._proc is None or self._pgid is None or self._terminated:
            return
        pgid = self._pgid
        waiter = threading.Event()
        try:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                self._reap_once(2.0)
                return

            deadline = time.monotonic() + max(0.05, grace_sec)
            while True:
                if self._proc.returncode is None:
                    self._proc.poll()
                leader_done = self._proc.returncode is not None
                group_alive = self._group_exists(pgid)
                if leader_done and not group_alive:
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                waiter.wait(timeout=min(0.02, remaining))

            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass

            kill_deadline = time.monotonic() + 2.0
            while True:
                if self._proc.returncode is None:
                    self._proc.poll()
                if self._proc.returncode is not None and not self._group_exists(pgid):
                    break
                remaining = kill_deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                waiter.wait(timeout=min(0.02, remaining))
            self._reap_once(0.2)
        finally:
            self._terminated = True


def write_report_atomic(path: str, payload: Dict[str, object]) -> None:
    """Atomically write RFC-8259 JSON report with mode 0644 and BaseException cleanup."""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    base = os.path.basename(abs_path)
    os.makedirs(parent, exist_ok=True)
    sanitized = sanitize_json_value(payload)
    encoded = (
        json.dumps(sanitized, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("ascii")

    tmp_path: Optional[str] = None
    fd: Optional[int] = None
    try:
        for attempt in range(16):
            cand = os.path.join(
                parent,
                f".{base}.tmp.{os.getpid()}.{time.monotonic_ns()}.{attempt}",
            )
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            if hasattr(os, "O_CLOEXEC"):
                flags |= os.O_CLOEXEC
            try:
                fd = os.open(cand, flags, REPORT_FILE_MODE)
                tmp_path = cand
                break
            except FileExistsError:
                continue
        if fd is None or tmp_path is None:
            raise OSError("failed to allocate unique temp file for atomic report write")

        view = memoryview(encoded)
        total = 0
        while total < len(encoded):
            written = os.write(fd, view[total:])
            if written <= 0:
                raise OSError("short write while writing soak report")
            total += written
        os.fchmod(fd, REPORT_FILE_MODE)
        os.fsync(fd)
        close_fd = fd
        fd = None
        os.close(close_fd)

        os.replace(tmp_path, abs_path)
        tmp_path = None
        try:
            dir_flags = os.O_RDONLY
            if hasattr(os, "O_DIRECTORY"):
                dir_flags |= os.O_DIRECTORY
            if hasattr(os, "O_CLOEXEC"):
                dir_flags |= os.O_CLOEXEC
            dir_fd = os.open(parent, dir_flags)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except BaseException:
        if fd is not None:
            close_fd = fd
            fd = None
            try:
                os.close(close_fd)
            except OSError:
                pass
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def run_soak_loop(
    observed_pids: Sequence[int],
    sample_fn: Callable[[List[int]], SoakSample],
    invariants: SoakInvariants,
    preflight: PreflightResult,
    stop_event: threading.Event,
    duration_sec: float,
    poll_interval_sec: float,
    dry_run: bool = False,
    mono_fn: Callable[[], float] = time.monotonic,
    epoch_fn: Callable[[], float] = time.time,
) -> SoakReport:
    """Execute the event-driven soak monitoring loop (zero time.sleep calls)."""
    started_epoch = epoch_fn()
    validated_pids = validate_observed_pids(observed_pids)
    if not preflight.ok:
        return SoakReport(
            schema_version="ac_soak_300k_72h_v1",
            dry_run=dry_run,
            verdict="PREFLIGHT_FAIL",
            stop_reason="preflight_failed",
            started_epoch_sec=started_epoch,
            finished_epoch_sec=epoch_fn(),
            samples_collected=0,
            observed_pids=validated_pids,
            preflight=asdict(preflight),
            breaches=list(preflight.reasons),
            peak_ram_used_mib=0.0,
            peak_temp_c=0.0,
            peak_nvme_gib_day=0.0,
            peak_rt_p99_ms=0.0,
            total_bion_crc32c_errors=0,
            max_incident_count=0,
        )

    if dry_run:
        return SoakReport(
            schema_version="ac_soak_300k_72h_v1",
            dry_run=True,
            verdict="DRY_RUN_PASS",
            stop_reason="dry_run_preflight_only",
            started_epoch_sec=started_epoch,
            finished_epoch_sec=epoch_fn(),
            samples_collected=0,
            observed_pids=validated_pids,
            preflight=asdict(preflight),
            breaches=[],
            peak_ram_used_mib=0.0,
            peak_temp_c=0.0,
            peak_nvme_gib_day=0.0,
            peak_rt_p99_ms=0.0,
            total_bion_crc32c_errors=0,
            max_incident_count=0,
        )

    start_mono = mono_fn()
    deadline_mono = start_mono + max(0.0, duration_sec)
    samples_collected = 0
    all_breaches: List[str] = []
    peak_ram = 0.0
    peak_temp = 0.0
    peak_nvme = 0.0
    peak_rt = 0.0
    total_crc = 0
    max_incidents = 0
    stop_reason = "completed"

    while True:
        if stop_event.is_set():
            stop_reason = "signal_interrupted"
            break

        sample = sample_fn(list(validated_pids))
        samples_collected += 1
        if is_finite_number(sample.ram_used_mib) and sample.ram_used_mib >= 0.0:
            peak_ram = max(peak_ram, float(sample.ram_used_mib))
        if is_finite_number(sample.temp_c):
            peak_temp = max(peak_temp, float(sample.temp_c))
        if is_finite_number(sample.nvme_written_gib_day) and sample.nvme_written_gib_day >= 0.0:
            peak_nvme = max(peak_nvme, float(sample.nvme_written_gib_day))
        if is_finite_number(sample.rt_p99_ms) and sample.rt_p99_ms >= 0.0:
            peak_rt = max(peak_rt, float(sample.rt_p99_ms))
        if is_strict_int(sample.bion_crc32c_errors) and sample.bion_crc32c_errors >= 0:
            total_crc = max(total_crc, sample.bion_crc32c_errors)
        if is_strict_int(sample.incident_count) and sample.incident_count >= 0:
            max_incidents = max(max_incidents, sample.incident_count)

        breaches = evaluate_sample(sample, invariants)
        observed_set = set(sample.observed_pids)
        alive_set = set(sample.alive_pids)
        missing_obs = [p for p in validated_pids if p not in observed_set]
        if missing_obs:
            breaches.append(f"validated PIDs missing from sample.observed_pids: {missing_obs}")
        missing_alive = [p for p in validated_pids if p not in alive_set]
        if missing_alive:
            breaches.append(f"validated PIDs missing from sample.alive_pids: {missing_alive}")
        if breaches:
            all_breaches.extend(breaches)
            stop_reason = "invariant_breach"
            break

        now_mono = mono_fn()
        remaining = deadline_mono - now_mono
        if remaining <= 0.0:
            stop_reason = "completed"
            break

        wait_sec = min(max(0.001, poll_interval_sec), remaining)
        if stop_event.wait(timeout=wait_sec):
            stop_reason = "signal_interrupted"
            break

    verdict = "PASS"
    if all_breaches:
        verdict = "FAIL"
    elif stop_reason == "signal_interrupted":
        verdict = "INTERRUPTED"

    return SoakReport(
        schema_version="ac_soak_300k_72h_v1",
        dry_run=False,
        verdict=verdict,
        stop_reason=stop_reason,
        started_epoch_sec=started_epoch,
        finished_epoch_sec=epoch_fn(),
        samples_collected=samples_collected,
        observed_pids=validated_pids,
        preflight=asdict(preflight),
        breaches=all_breaches,
        peak_ram_used_mib=peak_ram,
        peak_temp_c=peak_temp,
        peak_nvme_gib_day=peak_nvme,
        peak_rt_p99_ms=peak_rt,
        total_bion_crc32c_errors=total_crc,
        max_incident_count=max_incidents,
    )


def install_signal_handlers(stop_event: threading.Event) -> Dict[int, object]:
    """Install SIGINT/SIGTERM handlers that wake stop_event immediately."""
    previous: Dict[int, object] = {}

    def _handle(_signum: int, _frame: object) -> None:
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        previous[int(sig)] = signal.getsignal(sig)
        signal.signal(sig, _handle)
    return previous


def restore_signal_handlers(previous: Dict[int, object]) -> None:
    """Restore previously installed signal handlers."""
    for sig_num, handler in previous.items():
        if handler is None:
            continue
        signal.signal(signal.Signals(sig_num), handler)


def parse_pid_list(raw_values: Iterable[str]) -> List[int]:
    """Parse comma-separated or repeated PID strings."""
    result: List[int] = []
    for item in raw_values:
        for part in item.split(","):
            tok = part.strip()
            if not tok:
                continue
            result.append(int(tok))
    return validate_observed_pids(result)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PR-W5-03 AC-SOAK-300K 72h preparation and invariant monitor"
    )
    parser.add_argument(
        "--pids",
        action="append",
        default=[],
        help="Required comma-separated or repeated target PIDs to monitor",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run preflight only")
    parser.add_argument(
        "--report",
        required=True,
        help="Destination JSON report path (atomic 0644 write)",
    )
    parser.add_argument(
        "--nvme-path",
        default=".",
        help="Filesystem path on NVMe volume for free-space preflight",
    )
    parser.add_argument(
        "--min-nvme-free-gib",
        type=float,
        default=DEFAULT_MIN_NVME_FREE_GIB,
        help="Minimum free NVMe space in GiB required by preflight",
    )
    parser.add_argument(
        "--duration-sec",
        type=float,
        default=float(DEFAULT_DURATION_SEC),
        help="Target soak duration in seconds (default: 72h)",
    )
    parser.add_argument(
        "--poll-sec",
        type=float,
        default=DEFAULT_POLL_INTERVAL_SEC,
        help="Polling interval in seconds",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        pids = parse_pid_list(args.pids)
    except ValueError as exc:
        print(f"soak_72h_ac300k: invalid --pids: {exc}", file=sys.stderr)
        return 2

    if not is_finite_number(args.duration_sec) or args.duration_sec <= 0.0:
        print(
            f"soak_72h_ac300k: --duration-sec must be finite and > 0, got {args.duration_sec!r}",
            file=sys.stderr,
        )
        return 2
    if not is_finite_number(args.poll_sec) or args.poll_sec <= 0.0:
        print(
            f"soak_72h_ac300k: --poll-sec must be finite and > 0, got {args.poll_sec!r}",
            file=sys.stderr,
        )
        return 2
    if not is_finite_number(args.min_nvme_free_gib) or args.min_nvme_free_gib < 0.0:
        print(
            f"soak_72h_ac300k: --min-nvme-free-gib must be finite and >= 0, "
            f"got {args.min_nvme_free_gib!r}",
            file=sys.stderr,
        )
        return 2

    if not args.dry_run:
        print(
            "soak_72h_ac300k: live 72h soak execution requires explicit board runner wiring; "
            "use --dry-run for preflight verification.",
            file=sys.stderr,
        )
        return 2

    cfg = PreflightConfig(
        min_nvme_free_gib=args.min_nvme_free_gib,
        nvme_path=args.nvme_path,
    )
    preflight = run_preflight(cfg)
    stop_event = threading.Event()
    prev = install_signal_handlers(stop_event)
    try:
        report = run_soak_loop(
            observed_pids=pids,
            sample_fn=lambda p: SoakSample(0.0, list(p), list(p), 0.0, 0.0, 0.0, 0, 0.0, 0),
            invariants=SoakInvariants(),
            preflight=preflight,
            stop_event=stop_event,
            duration_sec=args.duration_sec,
            poll_interval_sec=args.poll_sec,
            dry_run=True,
        )
        write_report_atomic(args.report, asdict(report))
        return 0 if report.verdict == "DRY_RUN_PASS" else 1
    finally:
        restore_signal_handlers(prev)


if __name__ == "__main__":
    sys.exit(main())
