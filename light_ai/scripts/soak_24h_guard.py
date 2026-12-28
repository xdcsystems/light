#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""24-hour soak orchestrator for aurora-guard, aurora_watch_host, and training_harness.

Python 3.9+ stdlib-only. Enforces immutable Master Plan thresholds, fail-closed thermal/telemetry
checks, provenance-tagged verdicts, and strict work-dir confinement under light_ai/build/.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import math
import os
import signal
import stat
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "soak_24h_guard_verdict_v1"

# Exit codes (match aurora_watch_host.py / board_test_guard.sh).
EXIT_OK = 0
EXIT_INTERNAL_ERROR = 1
EXIT_USAGE_ERROR = 2
EXIT_SOAK_OR_PREFLIGHT_FAIL = 3

# Immutable Master Plan / guard_limits.ini.example thresholds.
DEFAULT_DURATION_S = 86400.0
DEFAULT_SAMPLE_INTERVAL_S = 5.0
PREFLIGHT_TIMEOUT_S = 30.0
MAX_RSS_KIB = 1024000           # 1000 MiB (kDefaultRssLimitBytes)
MAX_HWM_KIB = 1024000           # 1000 MiB
MIN_MEM_AVAILABLE_KIB = 614400  # 600 MiB
MIN_CMA_FREE_KIB = 153600       # 150 MiB
MAX_TEMP_C = 80.0               # strict < 80.0 C
MIN_VALID_TEMP_C = -50.0
MAX_RT_P99_JITTER_MS = 2.0      # <= 2.0 ms
MAX_HB_AGE_MS = 5000.0          # <= 5000.0 ms
MAX_INCIDENTS = 0

FORBIDDEN_ROOTS = (
    Path("/tmp"),
    Path("/var/lib/aurora"),
    Path("/var/lib/light_ai"),
    Path("/etc"),
    Path("/run"),
    Path("/dev"),
    Path("/proc"),
    Path("/sys"),
)


@dataclass(frozen=True)
class SoakThresholds:
    max_rss_kib: int = MAX_RSS_KIB
    max_hwm_kib: int = MAX_HWM_KIB
    min_mem_available_kib: int = MIN_MEM_AVAILABLE_KIB
    min_cma_free_kib: int = MIN_CMA_FREE_KIB
    max_temp_c: float = MAX_TEMP_C
    max_rt_p99_jitter_ms: float = MAX_RT_P99_JITTER_MS
    max_hb_age_ms: float = MAX_HB_AGE_MS
    max_incidents: int = MAX_INCIDENTS


@dataclass(frozen=True)
class SoakSample:
    ts_wall_ns: int
    ts_mono_ns: int
    vm_rss_kib: int
    vm_hwm_kib: int
    mem_available_kib: int
    cma_free_kib: Optional[int]
    max_temp_c: float
    rt_p99_jitter_ms: float
    incident_count: int
    hb_age_ms: float
    hb_seq: int


def default_repo_light_ai_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def default_build_root() -> Path:
    return (default_repo_light_ai_dir() / "build").resolve()


def _has_forbidden_raw_components(raw_path: str) -> bool:
    if not raw_path or "\x00" in raw_path:
        return True
    parts = Path(raw_path).parts
    return ".." in parts


def _has_symlink_ancestor(path: Path, stop_at: Path) -> bool:
    cur = path
    while True:
        if cur.is_symlink():
            return True
        if cur == stop_at or cur == cur.parent:
            break
        cur = cur.parent
    return False


def validate_build_root(raw_build_root: Optional[str]) -> Path:
    """Validate that optional --build-root stays strictly within default light_ai/build/."""
    def_root = default_build_root()
    if raw_build_root is None:
        return def_root
    if _has_forbidden_raw_components(raw_build_root):
        raise ValueError("build-root must be non-empty without '..' or NUL")
    raw = Path(raw_build_root)
    if raw.is_symlink():
        raise ValueError("build-root must not be a symlink")
    candidate = raw if raw.is_absolute() else (Path.cwd() / raw)
    resolved = candidate.resolve(strict=False)
    if resolved != def_root and not resolved.is_relative_to(def_root):
        raise ValueError(f"build-root must stay inside {def_root}")
    if _has_symlink_ancestor(candidate, def_root):
        raise ValueError("build-root must not traverse symlinks under default build root")
    return resolved


def validate_work_dir(raw_work_dir: str, build_root: Optional[Path] = None) -> Path:
    """Validate that work_dir is strictly contained inside light_ai/build/."""
    if _has_forbidden_raw_components(raw_work_dir):
        raise ValueError("work-dir must be non-empty without '..' or NUL")

    raw = Path(raw_work_dir)
    if raw.is_symlink():
        raise ValueError("work-dir must not be a symlink")

    def_root = default_build_root()
    root = (build_root if build_root is not None else def_root).resolve()
    if root != def_root and not root.is_relative_to(def_root):
        raise ValueError(f"build_root escapes default build root {def_root}")

    candidate = raw if raw.is_absolute() else (Path.cwd() / raw)
    for forbidden in FORBIDDEN_ROOTS:
        if candidate == forbidden or candidate.is_relative_to(forbidden):
            raise ValueError(f"work-dir points to forbidden location: {forbidden}")

    resolved = candidate.resolve(strict=False)
    for forbidden in FORBIDDEN_ROOTS:
        if resolved == forbidden or resolved.is_relative_to(forbidden):
            raise ValueError(f"resolved work-dir escapes into forbidden root: {forbidden}")

    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(f"work-dir must be a subdirectory strictly under {root}")

    if _has_symlink_ancestor(candidate, def_root):
        raise ValueError("work-dir must not traverse symlinks under build root")

    return resolved


def run_preflight_guard(
    work_dir: Path,
    board_test_guard_script: Path,
    protected_dirs: Sequence[str],
    host_sandbox_preflight: bool,
) -> Tuple[int, str]:
    """Run scripts/board_test_guard.sh fail-closed with a hard timeout."""
    if not board_test_guard_script.is_file():
        return EXIT_INTERNAL_ERROR, f"missing preflight script: {board_test_guard_script}"

    work_dir.mkdir(parents=True, exist_ok=True)
    effective_protected: List[str] = list(protected_dirs) if protected_dirs else ["/var/lib/aurora"]
    cmd: List[str] = ["bash", str(board_test_guard_script), "--state-dir", str(work_dir)]
    env = dict(os.environ)

    if host_sandbox_preflight:
        preflight_bin = work_dir / ".preflight_bin"
        preflight_bin.mkdir(parents=True, exist_ok=True)
        mock_systemctl = preflight_bin / "systemctl"
        mock_systemctl.write_text("#!/bin/sh\necho inactive\nexit 0\n", encoding="ascii")
        mock_systemctl.chmod(0o700)
        env["BOARD_TEST_GUARD_TESTING"] = "1"
        cmd.extend(["--systemctl-bin", str(mock_systemctl)])
        existing_protected = [p for p in effective_protected if os.path.exists(p)]
        if not existing_protected:
            existing_protected = ["/etc"]
        effective_protected = existing_protected

    for pdir in effective_protected:
        cmd.extend(["--protected-dir", pdir])

    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            timeout=PREFLIGHT_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return EXIT_SOAK_OR_PREFLIGHT_FAIL, f"preflight timed out after {PREFLIGHT_TIMEOUT_S}s"

    msg = (proc.stderr or proc.stdout or "").strip()
    return proc.returncode, msg


def parse_proc_status_kib(status_text: str) -> Tuple[int, int]:
    """Parse VmRSS and VmHWM (KiB) from Linux /proc/<pid>/status text."""
    vm_rss: Optional[int] = None
    vm_hwm: Optional[int] = None
    for line in status_text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2:
                vm_rss = int(parts[1])
        elif line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2:
                vm_hwm = int(parts[1])
    if vm_rss is None or vm_hwm is None:
        raise ValueError("missing VmRSS or VmHWM in proc status")
    if vm_rss < 0 or vm_hwm < 0:
        raise ValueError("negative VmRSS or VmHWM in proc status")
    return vm_rss, vm_hwm


def parse_meminfo_kib(meminfo_text: str) -> Tuple[int, Optional[int]]:
    """Parse MemAvailable and optional CmaFree (KiB) from /proc/meminfo text."""
    mem_avail: Optional[int] = None
    cma_free: Optional[int] = None
    for line in meminfo_text.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                mem_avail = int(parts[1])
        elif line.startswith("CmaFree:"):
            parts = line.split()
            if len(parts) >= 2:
                cma_free = int(parts[1])
    if mem_avail is None:
        raise ValueError("missing MemAvailable in meminfo")
    if mem_avail < 0:
        raise ValueError("negative MemAvailable in meminfo")
    if cma_free is not None and cma_free < 0:
        raise ValueError("negative CmaFree in meminfo")
    return mem_avail, cma_free


def discover_default_thermal_paths(thermal_sys_root: Path = Path("/sys/class/thermal")) -> List[Path]:
    """Discover readable Linux thermal_zone*/temp sensor files."""
    if not thermal_sys_root.is_dir():
        return []
    found: List[Path] = []
    for zone in sorted(thermal_sys_root.glob("thermal_zone*")):
        tfile = zone / "temp"
        if tfile.is_file():
            found.append(tfile)
    return found


def _parse_thermal_value_c(raw: str, source: Path) -> float:
    """Parse sysfs millidegree integer (>=1000) or explicit Celsius float fail-closed."""
    stripped = raw.strip()
    if not stripped:
        raise ValueError(f"empty temperature reading in {source}")
    val = float(stripped)
    if not math.isfinite(val):
        raise ValueError(f"non-finite temperature in {source}")
    is_int_literal = stripped.lstrip("+-").isdigit()
    temp_c = (val / 1000.0) if (is_int_literal and abs(val) >= 1000.0) else val
    if temp_c < MIN_VALID_TEMP_C:
        raise ValueError(f"implausible temperature {temp_c} C in {source}")
    return temp_c


def read_max_temp_c(thermal_paths: Sequence[Path]) -> float:
    """Read maximum temperature in Celsius fail-closed from thermal sensor files."""
    paths = list(thermal_paths) if thermal_paths else discover_default_thermal_paths()
    if not paths:
        raise ValueError("no thermal sensor paths provided or discovered")
    max_temp: Optional[float] = None
    for tpath in paths:
        raw = tpath.read_text(encoding="ascii")
        temp_c = _parse_thermal_value_c(raw, tpath)
        if max_temp is None or temp_c > max_temp:
            max_temp = temp_c
    if max_temp is None:
        raise ValueError("failed to read any thermal sensor")
    return max_temp


def count_incident_files(incident_dir: Optional[Path]) -> int:
    """Count incident files and subdirectories inside incident_dir fail-closed."""
    if incident_dir is None or not incident_dir.exists():
        return 0
    if not incident_dir.is_dir():
        raise ValueError(f"incident_dir is not a directory: {incident_dir}")
    count = 0
    for entry in incident_dir.iterdir():
        st = entry.lstat()
        if stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
            count += 1
    return count


def read_telemetry_metrics(
    telemetry_path: Optional[Path],
    max_stale_ms: Optional[float] = MAX_HB_AGE_MS,
    now_wall_s: Optional[float] = None,
) -> Tuple[float, float, int]:
    """Read (rt_p99_jitter_ms, hb_age_ms, hb_seq) fail-closed from JSON snapshot."""
    if telemetry_path is None:
        raise ValueError("telemetry_json path is required (fail-closed)")
    if not telemetry_path.is_file():
        raise ValueError(f"telemetry snapshot missing: {telemetry_path}")

    st = telemetry_path.stat()
    if max_stale_ms is not None:
        now_s = time.time() if now_wall_s is None else now_wall_s
        file_age_ms = (now_s - st.st_mtime) * 1000.0
        if file_age_ms > max_stale_ms:
            raise ValueError(f"telemetry snapshot stale: file_age_ms={file_age_ms:.1f}>{max_stale_ms:.1f}")

    data = json.loads(telemetry_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("telemetry snapshot must be a JSON object")

    for req_key in ("rt_p99_jitter_ms", "hb_age_ms", "hb_seq"):
        if req_key not in data or data[req_key] is None or isinstance(data[req_key], bool):
            raise ValueError(f"missing or invalid telemetry key: {req_key}")

    jitter = float(data["rt_p99_jitter_ms"])
    hb_age = float(data["hb_age_ms"])
    hb_seq_raw = data["hb_seq"]
    if not isinstance(hb_seq_raw, int):
        raise ValueError("telemetry key hb_seq must be an integer")
    hb_seq = int(hb_seq_raw)

    if not math.isfinite(jitter) or not math.isfinite(hb_age):
        raise ValueError("non-finite telemetry metric")
    if jitter < 0.0 or hb_age < 0.0 or hb_seq < 0:
        raise ValueError("negative telemetry metric")
    return jitter, hb_age, hb_seq


def evaluate_sample(
    sample: SoakSample,
    thresholds: SoakThresholds,
    cma_required: bool,
) -> List[str]:
    """Evaluate a single sample against immutable Master Plan thresholds."""
    failures: List[str] = []
    if sample.vm_rss_kib < 0 or sample.vm_rss_kib > thresholds.max_rss_kib:
        failures.append(f"vm_rss_kib={sample.vm_rss_kib}>{thresholds.max_rss_kib}")
    if sample.vm_hwm_kib < 0 or sample.vm_hwm_kib > thresholds.max_hwm_kib:
        failures.append(f"vm_hwm_kib={sample.vm_hwm_kib}>{thresholds.max_hwm_kib}")
    if sample.mem_available_kib < thresholds.min_mem_available_kib:
        failures.append(
            f"mem_available_kib={sample.mem_available_kib}<{thresholds.min_mem_available_kib}"
        )
    if sample.cma_free_kib is None:
        if cma_required:
            failures.append("cma_free_kib=missing")
    elif sample.cma_free_kib < thresholds.min_cma_free_kib:
        failures.append(
            f"cma_free_kib={sample.cma_free_kib}<{thresholds.min_cma_free_kib}"
        )
    if (
        not math.isfinite(sample.max_temp_c)
        or sample.max_temp_c < MIN_VALID_TEMP_C
        or sample.max_temp_c >= thresholds.max_temp_c
    ):
        failures.append(f"max_temp_c={sample.max_temp_c:.2f}>={thresholds.max_temp_c:.2f}")
    if (
        not math.isfinite(sample.rt_p99_jitter_ms)
        or sample.rt_p99_jitter_ms < 0.0
        or sample.rt_p99_jitter_ms > thresholds.max_rt_p99_jitter_ms
    ):
        failures.append(
            f"rt_p99_jitter_ms={sample.rt_p99_jitter_ms:.3f}>{thresholds.max_rt_p99_jitter_ms:.3f}"
        )
    if sample.incident_count < 0 or sample.incident_count > thresholds.max_incidents:
        failures.append(f"incident_count={sample.incident_count}>{thresholds.max_incidents}")
    if (
        not math.isfinite(sample.hb_age_ms)
        or sample.hb_age_ms < 0.0
        or sample.hb_age_ms > thresholds.max_hb_age_ms
    ):
        failures.append(f"hb_age_ms={sample.hb_age_ms:.1f}>{thresholds.max_hb_age_ms:.1f}")
    if sample.hb_seq < 0:
        failures.append(f"hb_seq={sample.hb_seq}<0")
    return failures


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(dest: Path, content: str) -> None:
    tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o640)
    try:
        data = content.encode("utf-8")
        view = memoryview(data)
        written = 0
        while written < len(data):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write")
            written += n
        os.fsync(fd)
    except Exception:
        os.close(fd)
        try:
            os.unlink(str(tmp))
        except OSError:
            pass
        raise
    os.close(fd)
    os.replace(str(tmp), str(dest))
    dir_fd = os.open(str(dest.parent), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


class ProcessSupervisor:
    """Tracks child processes and terminates entire process groups cleanly on exit/signal."""

    def __init__(self, grace_timeout_s: float = 3.0) -> None:
        self._children: List[Tuple[subprocess.Popen, int]] = []  # type: ignore[type-arg]
        self._grace_timeout_s = grace_timeout_s
        self._cleaned = False
        self.stop_requested = False
        self.stop_event = threading.Event()

    def spawn(self, cmd: Sequence[str], log_path: Path) -> subprocess.Popen:  # type: ignore[type-arg]
        log_file = log_path.open("wb")
        try:
            proc = subprocess.Popen(
                list(cmd),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log_file.close()
        self._children.append((proc, proc.pid))
        return proc

    def child_pids(self) -> List[int]:
        return [proc.pid for proc, _pgid in self._children]

    def any_exited_unexpectedly(self) -> Optional[Tuple[int, int]]:
        for proc, _pgid in self._children:
            rc = proc.poll()
            if rc is not None:
                return proc.pid, rc
        return None

    def request_stop(self, _signum: int, _frame: object) -> None:
        self.stop_requested = True
        self.stop_event.set()

    def wait_interruptible(self, timeout_s: float) -> bool:
        if timeout_s <= 0.0:
            return self.stop_requested
        return self.stop_event.wait(timeout=timeout_s)

    @staticmethod
    def _signal_pgid(pgid: int, proc: subprocess.Popen, sig: int) -> None:  # type: ignore[type-arg]
        try:
            os.killpg(pgid, sig)
        except OSError:
            if proc.poll() is None:
                try:
                    if sig == signal.SIGKILL:
                        proc.kill()
                    else:
                        proc.terminate()
                except OSError:
                    pass

    def cleanup(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        for proc, pgid in self._children:
            self._signal_pgid(pgid, proc, signal.SIGTERM)
        deadline = time.monotonic() + self._grace_timeout_s
        for proc, pgid in self._children:
            if proc.poll() is None:
                rem = max(0.0, deadline - time.monotonic())
                try:
                    proc.wait(timeout=rem)
                except subprocess.TimeoutExpired:
                    self._signal_pgid(pgid, proc, signal.SIGKILL)
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass
            else:
                self._signal_pgid(pgid, proc, signal.SIGKILL)


def build_verdict_payload(
    samples: Sequence[SoakSample],
    failures: Sequence[str],
    samples_jsonl_sha256: str,
    thresholds: SoakThresholds,
    cma_required: bool,
    host_sandbox_preflight: bool = False,
    duration_s: float = DEFAULT_DURATION_S,
    elapsed_s: float = 0.0,
    max_samples: Optional[int] = None,
    monitored_pids: Sequence[int] = (),
    supervised_commands: Sequence[str] = (),
) -> Dict[str, object]:
    unique_failures: List[str] = []
    seen = set()
    for f in failures:
        if f not in seen:
            seen.add(f)
            unique_failures.append(f)

    if not samples:
        if "zero_samples_collected" not in seen:
            unique_failures.append("zero_samples_collected")

    verdict = "PASS" if not unique_failures else "FAIL"
    board_soak_qualified = (
        verdict == "PASS"
        and not host_sandbox_preflight
        and cma_required
        and max_samples is None
        and duration_s >= DEFAULT_DURATION_S
        and elapsed_s >= DEFAULT_DURATION_S
    )
    cma_vals = [s.cma_free_kib for s in samples if s.cma_free_kib is not None]
    summary: Dict[str, object] = {
        "max_vm_rss_kib": max((s.vm_rss_kib for s in samples), default=0),
        "max_vm_hwm_kib": max((s.vm_hwm_kib for s in samples), default=0),
        "min_mem_available_kib": min((s.mem_available_kib for s in samples), default=0),
        "min_cma_free_kib": min(cma_vals) if cma_vals else None,
        "max_temp_c": round(max((s.max_temp_c for s in samples), default=0.0), 3),
        "max_rt_p99_jitter_ms": round(max((s.rt_p99_jitter_ms for s in samples), default=0.0), 4),
        "max_incident_count": max((s.incident_count for s in samples), default=0),
        "max_hb_age_ms": round(max((s.hb_age_ms for s in samples), default=0.0), 3),
    }

    payload: Dict[str, object] = {
        "schema": SCHEMA_VERSION,
        "verdict": verdict,
        "board_soak_qualified": board_soak_qualified,
        "host_sandbox_preflight": host_sandbox_preflight,
        "cma_required": cma_required,
        "duration_s": round(float(duration_s), 3),
        "elapsed_s": round(float(elapsed_s), 3),
        "max_samples": max_samples,
        "monitored_pids": [int(p) for p in monitored_pids],
        "supervised_commands": list(supervised_commands),
        "samples_count": len(samples),
        "failures": unique_failures,
        "thresholds": asdict(thresholds),
        "summary": summary,
        "samples_jsonl_sha256": samples_jsonl_sha256,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["verdict_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def run_soak_loop(
    work_dir: Path,
    duration_s: float,
    sample_interval_s: float,
    max_samples: Optional[int],
    cma_required: bool,
    sampler: Callable[[], SoakSample],
    supervisor: ProcessSupervisor,
    sleep_fn: Optional[Callable[[float], None]] = None,
    mono_fn: Callable[[], float] = time.monotonic,
    host_sandbox_preflight: bool = False,
    monitored_pids: Sequence[int] = (),
    supervised_commands: Sequence[str] = (),
) -> Tuple[int, Dict[str, object]]:
    thresholds = SoakThresholds()
    samples_path = work_dir / "samples.jsonl"
    verdict_path = work_dir / "verdict.json"
    verdict_sha_path = work_dir / "verdict.json.sha256"

    samples: List[SoakSample] = []
    failures: List[str] = []
    start_mono = mono_fn()
    last_hb_seq: Optional[int] = None
    last_hb_change_mono: float = start_mono
    hb_stall_window_s = thresholds.max_hb_age_ms / 1000.0

    jf_fd = os.open(
        str(samples_path),
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW,
        0o640,
    )
    with os.fdopen(jf_fd, "w", encoding="utf-8") as jf:
        while not supervisor.stop_requested:
            exited = supervisor.any_exited_unexpectedly()
            if exited is not None:
                failures.append(f"child_exited_unexpectedly:pid={exited[0]}:rc={exited[1]}")
                break

            try:
                sample = sampler()
            except Exception as exc:  # noqa: BLE001
                failures.append(f"sample_error:{exc}")
                break

            now_mono = mono_fn()
            samples.append(sample)
            jf.write(json.dumps(asdict(sample), sort_keys=True) + "\n")
            jf.flush()
            os.fsync(jf.fileno())

            sample_fails = evaluate_sample(sample, thresholds, cma_required=cma_required)
            if sample_fails:
                failures.extend(sample_fails)

            if last_hb_seq is None:
                last_hb_seq = sample.hb_seq
                last_hb_change_mono = now_mono
            elif sample.hb_seq < last_hb_seq:
                failures.append(f"hb_seq_regressed:{sample.hb_seq}<{last_hb_seq}")
            elif sample.hb_seq > last_hb_seq:
                last_hb_seq = sample.hb_seq
                last_hb_change_mono = now_mono
            elif (now_mono - last_hb_change_mono) > hb_stall_window_s:
                failures.append(
                    f"hb_seq_stalled:seq={sample.hb_seq}:stalled_s={now_mono - last_hb_change_mono:.2f}"
                )

            if max_samples is not None and len(samples) >= max_samples:
                break
            elapsed = now_mono - start_mono
            if elapsed >= duration_s:
                break
            rem = duration_s - elapsed
            step_s = min(sample_interval_s, max(0.0, rem))
            if sleep_fn is not None:
                sleep_fn(step_s)
            else:
                supervisor.wait_interruptible(step_s)

    elapsed_total = max(0.0, mono_fn() - start_mono)
    if supervisor.stop_requested:
        failures.append("interrupted_by_signal")

    samples_sha = sha256_file(samples_path)
    verdict_payload = build_verdict_payload(
        samples=samples,
        failures=failures,
        samples_jsonl_sha256=samples_sha,
        thresholds=thresholds,
        cma_required=cma_required,
        host_sandbox_preflight=host_sandbox_preflight,
        duration_s=duration_s,
        elapsed_s=elapsed_total,
        max_samples=max_samples,
        monitored_pids=monitored_pids,
        supervised_commands=supervised_commands,
    )
    verdict_text = json.dumps(verdict_payload, indent=2, sort_keys=True) + "\n"
    atomic_write_text(verdict_path, verdict_text)
    file_sha = sha256_file(verdict_path)
    atomic_write_text(verdict_sha_path, f"{file_sha}  verdict.json\n")

    rc = EXIT_OK if verdict_payload["verdict"] == "PASS" else EXIT_SOAK_OR_PREFLIGHT_FAIL
    return rc, verdict_payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="24-hour soak orchestrator for aurora-guard, watch_host, and training_harness."
    )
    p.add_argument("--work-dir", required=True, help="Strictly under light_ai/build/...")
    p.add_argument("--build-root", default=None, help="Subdirectory under light_ai/build/ (testing).")
    p.add_argument("--duration-s", type=float, default=DEFAULT_DURATION_S)
    p.add_argument("--sample-interval-s", type=float, default=DEFAULT_SAMPLE_INTERVAL_S)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--protected-dir", action="append", default=[])
    p.add_argument("--host-sandbox-preflight", action="store_true")
    p.add_argument("--no-cma-required", action="store_true")
    p.add_argument("--proc-root", default="/proc")
    p.add_argument("--meminfo-path", default="/proc/meminfo")
    p.add_argument("--target-pid", type=int, default=None)
    p.add_argument("--thermal-temp-path", action="append", default=[])
    p.add_argument("--incident-dir", default=None)
    p.add_argument("--telemetry-json", default=None)
    p.add_argument("--guard-cmd", nargs="+", default=None)
    p.add_argument("--watch-cmd", nargs="+", default=None)
    p.add_argument("--harness-cmd", nargs="+", default=None)
    return p


def _sample_max_proc_rss_hwm(proc_root: Path, pids: Sequence[int]) -> Tuple[int, int]:
    if not pids:
        raise ValueError("no monitored PIDs configured")
    max_rss = 0
    max_hwm = 0
    for pid in pids:
        status_text = (proc_root / str(pid) / "status").read_text(encoding="ascii")
        rss_kib, hwm_kib = parse_proc_status_kib(status_text)
        if rss_kib > max_rss:
            max_rss = rss_kib
        if hwm_kib > max_hwm:
            max_hwm = hwm_kib
    return max_rss, max_hwm


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE_ERROR

    if not math.isfinite(args.duration_s) or args.duration_s <= 0.0:
        sys.stderr.write("soak_24h_guard: --duration-s must be > 0\n")
        return EXIT_USAGE_ERROR
    if not math.isfinite(args.sample_interval_s) or args.sample_interval_s <= 0.0:
        sys.stderr.write("soak_24h_guard: --sample-interval-s must be > 0\n")
        return EXIT_USAGE_ERROR
    if args.max_samples is not None and args.max_samples <= 0:
        sys.stderr.write("soak_24h_guard: --max-samples must be > 0\n")
        return EXIT_USAGE_ERROR

    try:
        build_root = validate_build_root(args.build_root)
    except ValueError as exc:
        sys.stderr.write(f"soak_24h_guard: invalid --build-root: {exc}\n")
        return EXIT_USAGE_ERROR

    try:
        work_dir = validate_work_dir(args.work_dir, build_root=build_root)
    except ValueError as exc:
        sys.stderr.write(f"soak_24h_guard: invalid --work-dir: {exc}\n")
        return EXIT_USAGE_ERROR

    if args.incident_dir:
        try:
            incident_dir = validate_work_dir(args.incident_dir, build_root=build_root)
        except ValueError as exc:
            sys.stderr.write(f"soak_24h_guard: invalid --incident-dir: {exc}\n")
            return EXIT_USAGE_ERROR
    else:
        incident_dir = work_dir / "incidents"

    guard_script = default_repo_light_ai_dir() / "scripts" / "board_test_guard.sh"
    pf_rc, pf_msg = run_preflight_guard(
        work_dir=work_dir,
        board_test_guard_script=guard_script,
        protected_dirs=args.protected_dir,
        host_sandbox_preflight=args.host_sandbox_preflight,
    )
    if pf_rc != 0:
        sys.stderr.write(f"soak_24h_guard: preflight refused (rc={pf_rc}): {pf_msg}\n")
        return EXIT_SOAK_OR_PREFLIGHT_FAIL if pf_rc == 3 else pf_rc

    incident_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = Path(args.telemetry_json) if args.telemetry_json else None
    thermal_paths = [Path(p) for p in args.thermal_temp_path]
    proc_root = Path(args.proc_root)
    meminfo_path = Path(args.meminfo_path)

    supervisor = ProcessSupervisor()
    atexit.register(supervisor.cleanup)
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sighup = signal.getsignal(signal.SIGHUP) if hasattr(signal, "SIGHUP") else None
    signal.signal(signal.SIGINT, supervisor.request_stop)
    signal.signal(signal.SIGTERM, supervisor.request_stop)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, supervisor.request_stop)

    supervised_cmds: List[str] = []
    try:
        if args.guard_cmd:
            supervisor.spawn(args.guard_cmd, work_dir / "aurora_guard.log")
            supervised_cmds.append("guard")
        if args.watch_cmd:
            supervisor.spawn(args.watch_cmd, work_dir / "aurora_watch_host.log")
            supervised_cmds.append("watch")
        if args.harness_cmd:
            supervisor.spawn(args.harness_cmd, work_dir / "training_harness.log")
            supervised_cmds.append("harness")

        monitored_pids: List[int] = []
        if args.target_pid is not None:
            monitored_pids.append(args.target_pid)
        for cpid in supervisor.child_pids():
            if cpid not in monitored_pids:
                monitored_pids.append(cpid)
        if not monitored_pids:
            monitored_pids.append(os.getpid())

        def _collect_sample() -> SoakSample:
            vm_rss_kib, vm_hwm_kib = _sample_max_proc_rss_hwm(proc_root, monitored_pids)
            mem_avail_kib, cma_free_kib = parse_meminfo_kib(meminfo_path.read_text(encoding="ascii"))
            max_temp_c = read_max_temp_c(thermal_paths)
            inc_count = count_incident_files(incident_dir)
            jitter_ms, hb_age_ms, hb_seq = read_telemetry_metrics(telemetry_path)
            return SoakSample(
                ts_wall_ns=time.time_ns(),
                ts_mono_ns=time.monotonic_ns(),
                vm_rss_kib=vm_rss_kib,
                vm_hwm_kib=vm_hwm_kib,
                mem_available_kib=mem_avail_kib,
                cma_free_kib=cma_free_kib,
                max_temp_c=max_temp_c,
                rt_p99_jitter_ms=jitter_ms,
                incident_count=inc_count,
                hb_age_ms=hb_age_ms,
                hb_seq=hb_seq,
            )

        rc, _payload = run_soak_loop(
            work_dir=work_dir,
            duration_s=args.duration_s,
            sample_interval_s=args.sample_interval_s,
            max_samples=args.max_samples,
            cma_required=not args.no_cma_required,
            sampler=_collect_sample,
            supervisor=supervisor,
            host_sandbox_preflight=args.host_sandbox_preflight,
            monitored_pids=monitored_pids,
            supervised_commands=supervised_cmds,
        )
        return rc
    finally:
        supervisor.cleanup()
        atexit.unregister(supervisor.cleanup)
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        if hasattr(signal, "SIGHUP") and prev_sighup is not None:
            signal.signal(signal.SIGHUP, prev_sighup)


if __name__ == "__main__":
    sys.exit(main())
