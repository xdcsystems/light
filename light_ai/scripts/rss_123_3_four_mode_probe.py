#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# scripts/rss_123_3_four_mode_probe.py
# Autonomous 4-mode RSS measurement runner for Profile A1 300K training_harness:
#   1) none       (--measure-rss-a1 --trace-format none)
#   2) int16_21m  (--measure-rss-a1 --trace-format int16 --trainable-synapses 21000000)
#   3) fp32_21m   (--measure-rss-a1 --trace-format fp32 --trainable-synapses 21000000)
#   4) fp32_15m   (--measure-rss-a1 --trace-format fp32 --trainable-synapses 15000000)
# Produces summary.json, report_123_3.md, per-mode logs, and SHA256SUMS.txt.

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import shlex
import shutil
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

BYTES_PER_MIB_INT = 1024 * 1024
BYTES_PER_MIB = float(BYTES_PER_MIB_INT)
WARN_BUDGET_MIB = 890.0
DEFAULT_MEMORY_MAX_MIB = 1000

PROC_KIB_RE = re.compile(r"^\s*(VmHWM|VmRSS|VmPeak|SwapTotal):\s+(\d+)\s+kB\s*$")
JSON_NON_FINITE_RE = re.compile(
    r"[:,\[]\s*([+-]?(?:NaN|Infinity|Inf))(?=\s*[,}\]])",
    re.IGNORECASE,
)


@dataclasses.dataclass(frozen=True)
class ProbeModeSpec:
    name: str
    trace_format: str
    trainable_synapses: int
    extra_args: Tuple[str, ...]


PROBE_MODES: Tuple[ProbeModeSpec, ...] = (
    ProbeModeSpec(
        name="none",
        trace_format="none",
        trainable_synapses=0,
        extra_args=("--measure-rss-a1", "--trace-format", "none"),
    ),
    ProbeModeSpec(
        name="int16_21m",
        trace_format="int16",
        trainable_synapses=21000000,
        extra_args=("--measure-rss-a1", "--trace-format", "int16", "--trainable-synapses", "21000000"),
    ),
    ProbeModeSpec(
        name="fp32_21m",
        trace_format="fp32",
        trainable_synapses=21000000,
        extra_args=("--measure-rss-a1", "--trace-format", "fp32", "--trainable-synapses", "21000000"),
    ),
    ProbeModeSpec(
        name="fp32_15m",
        trace_format="fp32",
        trainable_synapses=15000000,
        extra_args=("--measure-rss-a1", "--trace-format", "fp32", "--trainable-synapses", "15000000"),
    ),
)


@dataclasses.dataclass
class CgroupConfig:
    requested_mode: str
    active_mode: str
    confirmed: bool
    memory_max_mib: int
    memory_swap_max_bytes: int
    wrapper_cmd: List[str]
    swap_total_kib: Optional[int]
    detail: str


@dataclasses.dataclass
class ModeRunResult:
    name: str
    trace_format: str
    trainable_synapses: int
    command: List[str]
    rc: int
    has_non_finite: bool
    rss_bytes: Optional[int]
    hwm_bytes: Optional[int]
    rss_mib: Optional[float]
    hwm_mib: Optional[float]
    delta_vs_none_mib: Optional[float]
    delta_rss_vs_none_mib: Optional[float]
    warning_over_890_mib: bool
    within_1000_mib: bool
    log_file: str
    error: str = ""


RunFn = Callable[[Sequence[str], int], Tuple[int, str, str]]
WhichFn = Callable[[str], Optional[str]]


def default_run_cmd(cmd: Sequence[str], timeout_sec: int) -> Tuple[int, str, str]:
    proc = subprocess.run(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    return int(proc.returncode), proc.stdout, proc.stderr


def _build_cgroup_verify_cmd(memory_max_mib: int, swap_total_kib: Optional[int]) -> List[str]:
    expected_mem = memory_max_mib * BYTES_PER_MIB_INT
    swap_zero = "1" if swap_total_kib == 0 else "0"
    script = (
        "import pathlib, sys\n"
        "lines = pathlib.Path('/proc/self/cgroup').read_text().splitlines()\n"
        "cg = next((line.split(':', 2)[2] for line in lines if line.startswith('0::')), '')\n"
        "if not cg:\n"
        "    print('cgroup_v2_missing')\n"
        "    sys.exit(1)\n"
        "base = pathlib.Path('/sys/fs/cgroup') / cg.lstrip('/')\n"
        "mm = (base / 'memory.max').read_text().strip() if (base / 'memory.max').is_file() else ''\n"
        "sm = (base / 'memory.swap.max').read_text().strip() if (base / 'memory.swap.max').is_file() else ''\n"
        f"ok_m = (mm == '{expected_mem}')\n"
        f"ok_s = (sm == '0') if sm != '' else ({swap_zero} == 1)\n"
        "print(f'memory.max={mm} memory.swap.max={sm}')\n"
        "sys.exit(0 if (ok_m and ok_s) else 1)\n"
    )
    return [sys.executable, "-c", script]


def validate_out_dir(out_dir: pathlib.Path) -> pathlib.Path:
    resolved = out_dir.resolve()
    parts = resolved.parts
    if len(parts) >= 2 and parts[0] == "/" and parts[1] == "tmp":
        raise ValueError("out-dir must not be inside /tmp; use a directory under NVMe build/")
    if len(parts) >= 3 and parts[0] == "/" and parts[1] == "var" and parts[2] == "tmp":
        raise ValueError("out-dir must not be inside /var/tmp; use a directory under NVMe build/")
    home_env = os.environ.get("HOME", "")
    if home_env:
        home_path = pathlib.Path(home_env).resolve()
        if resolved == home_path:
            raise ValueError("out-dir must not be $HOME root; use a directory under NVMe build/")
    return resolved


def parse_proc_kib_fields(text: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for line in text.splitlines():
        m = PROC_KIB_RE.match(line)
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


def read_swap_total_kib(meminfo_path: pathlib.Path = pathlib.Path("/proc/meminfo")) -> Optional[int]:
    try:
        fields = parse_proc_kib_fields(meminfo_path.read_text(encoding="utf-8", errors="replace"))
        return fields.get("SwapTotal")
    except OSError:
        return None


def _probe_wrapper_cgroup(
    wrapper: Sequence[str],
    memory_max_mib: int,
    swap_total_kib: Optional[int],
    run_fn: RunFn,
) -> Tuple[bool, str]:
    verify_cmd = list(wrapper) + _build_cgroup_verify_cmd(memory_max_mib, swap_total_kib)
    try:
        rc, out, err = run_fn(verify_cmd, 15)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return False, f"probe exception: {exc}"
    if rc == 0:
        return True, out.strip() or "verified"
    msg = err.strip() or out.strip() or f"rc={rc}"
    return False, f"rc={rc} ({msg})"


def detect_cgroup_config(
    mode: str,
    memory_max_mib: int,
    which_fn: WhichFn = shutil.which,
    run_fn: RunFn = default_run_cmd,
    swap_total_kib: Optional[int] = None,
) -> CgroupConfig:
    if memory_max_mib <= 0 or memory_max_mib > DEFAULT_MEMORY_MAX_MIB:
        raise ValueError("memory-max-mib must be in [1, 1000]")

    if mode == "none":
        return CgroupConfig(
            requested_mode=mode,
            active_mode="none",
            confirmed=False,
            memory_max_mib=memory_max_mib,
            memory_swap_max_bytes=0,
            wrapper_cmd=[],
            swap_total_kib=swap_total_kib,
            detail="cgroup wrapper disabled by --cgroup-mode none",
        )

    systemd_run = which_fn("systemd-run")
    if systemd_run:
        mem_prop = f"MemoryMax={memory_max_mib}M"
        user_wrapper = [systemd_run, "--user", "--scope", "-p", mem_prop, "-p", "MemorySwapMax=0", "--"]
        ok_u, msg_u = _probe_wrapper_cgroup(user_wrapper, memory_max_mib, swap_total_kib, run_fn)
        if ok_u:
            return CgroupConfig(
                requested_mode=mode,
                active_mode="systemd-run-user",
                confirmed=True,
                memory_max_mib=memory_max_mib,
                memory_swap_max_bytes=0,
                wrapper_cmd=user_wrapper,
                swap_total_kib=swap_total_kib,
                detail=f"confirmed via systemd-run --user --scope ({msg_u})",
            )

        sudo_bin = which_fn("sudo")
        if sudo_bin:
            sudo_wrapper = [sudo_bin, "-n", systemd_run, "--scope", "-p", mem_prop, "-p", "MemorySwapMax=0", "--"]
            ok_s, msg_s = _probe_wrapper_cgroup(sudo_wrapper, memory_max_mib, swap_total_kib, run_fn)
            if ok_s:
                return CgroupConfig(
                    requested_mode=mode,
                    active_mode="sudo-systemd-run",
                    confirmed=True,
                    memory_max_mib=memory_max_mib,
                    memory_swap_max_bytes=0,
                    wrapper_cmd=sudo_wrapper,
                    swap_total_kib=swap_total_kib,
                    detail=f"confirmed via sudo -n systemd-run --scope ({msg_s})",
                )
            reason = f"user scope failed: {msg_u}; sudo scope failed: {msg_s}"
        else:
            reason = f"user scope failed: {msg_u}; sudo unavailable"
    else:
        reason = "systemd-run not found in PATH"

    return CgroupConfig(
        requested_mode=mode,
        active_mode="none",
        confirmed=False,
        memory_max_mib=memory_max_mib,
        memory_swap_max_bytes=0,
        wrapper_cmd=[],
        swap_total_kib=swap_total_kib,
        detail=reason,
    )


def json_has_non_finite(obj: Any) -> bool:
    if isinstance(obj, bool):
        return False
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        return any(json_has_non_finite(v) for v in obj.values())
    if isinstance(obj, list):
        return any(json_has_non_finite(v) for v in obj)
    return False


def _parse_positive_int_bytes(val: Any) -> Optional[int]:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if val > 0 else None
    if isinstance(val, float):
        if not math.isfinite(val) or val < 1.0:
            return None
        return int(val)
    return None


def _extract_json_candidates(stdout: str) -> List[Dict[str, Any]]:
    text = stdout.strip()
    if not text:
        return []
    found: List[Dict[str, Any]] = []
    decoder = json.JSONDecoder()
    idx = 0
    length = len(text)
    while idx < length:
        brace = text.find("{", idx)
        if brace < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
            if isinstance(obj, dict):
                found.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = brace + 1
    return found


def parse_memory_from_output(stdout: str, stderr: str) -> Tuple[Optional[int], Optional[int], bool, str]:
    _ = stderr
    raw_non_finite = bool(JSON_NON_FINITE_RE.search(stdout))

    cands = _extract_json_candidates(stdout)
    if any(json_has_non_finite(payload) for payload in cands):
        raw_non_finite = True
    for payload in reversed(cands):
        rss_b = _parse_positive_int_bytes(payload.get("VmRSS"))
        hwm_b = _parse_positive_int_bytes(payload.get("VmHWM"))
        nested = payload.get("after_deltas_traces_touch")
        if isinstance(nested, dict):
            if rss_b is None:
                rss_b = _parse_positive_int_bytes(nested.get("vm_rss_bytes"))
            if hwm_b is None:
                hwm_b = _parse_positive_int_bytes(nested.get("vm_hwm_bytes"))
        if rss_b is not None and hwm_b is not None:
            return rss_b, hwm_b, raw_non_finite, ""

    fields = parse_proc_kib_fields(stdout)
    if "VmRSS" in fields and "VmHWM" in fields and fields["VmRSS"] > 0 and fields["VmHWM"] > 0:
        return fields["VmRSS"] * 1024, fields["VmHWM"] * 1024, raw_non_finite, ""

    if cands:
        return None, None, raw_non_finite, "JSON payload missing valid positive VmRSS or VmHWM"
    return None, None, raw_non_finite, "could not parse VmRSS/VmHWM from harness output"


def get_git_metadata(run_fn: RunFn = default_run_cmd) -> Dict[str, str]:
    meta = {"commit": "unknown", "tree": "unknown"}
    try:
        rc_c, out_c, _ = run_fn(["git", "rev-parse", "HEAD"], 5)
        if rc_c == 0 and out_c.strip():
            meta["commit"] = out_c.strip()
        rc_t, out_t, _ = run_fn(["git", "rev-parse", "HEAD^{tree}"], 5)
        if rc_t == 0 and out_t.strip():
            meta["tree"] = out_t.strip()
    except (subprocess.TimeoutExpired, OSError):
        pass
    return meta


def render_report_md(
    results: Sequence[ModeRunResult],
    cgroup: CgroupConfig,
    git_meta: Dict[str, str],
    dry_run: bool,
) -> str:
    cap_label = f"<={cgroup.memory_max_mib} MiB"
    lines: List[str] = [
        "# Four-Mode 300K Profile A1 RSS Probe Report",
        "",
        f"- **Commit:** `{git_meta.get('commit', 'unknown')}` | **Tree:** `{git_meta.get('tree', 'unknown')}`",
        f"- **Cgroup Mode:** `{cgroup.active_mode}` (confirmed=`{cgroup.confirmed}`, "
        f"MemoryMax=`{cgroup.memory_max_mib} MiB`, MemorySwapMax=`{cgroup.memory_swap_max_bytes}`)",
        f"- **Host SwapTotal (kB):** `{cgroup.swap_total_kib}` | **Dry-run:** `{dry_run}`",
        "",
        f"| Mode | Trace | Trainable | RC | VmRSS (MiB) | VmHWM (MiB) | Delta HWM vs none (MiB) | <=890 MiB | {cap_label} | NaN/Inf |",
        "|---|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in results:
        if dry_run:
            lines.append(
                f"| `{r.name}` | `{r.trace_format}` | {r.trainable_synapses} | n/a | "
                "n/a | n/a | n/a | DRY_RUN | DRY_RUN | n/a |"
            )
            continue
        rss_s = f"{r.rss_mib:.2f}" if r.rss_mib is not None else "n/a"
        hwm_s = f"{r.hwm_mib:.2f}" if r.hwm_mib is not None else "n/a"
        delta_s = f"{r.delta_vs_none_mib:+.2f}" if r.delta_vs_none_mib is not None else "n/a"
        warn_s = "WARN" if r.warning_over_890_mib else ("OK" if not r.error else "FAIL")
        cap_s = "PASS" if r.within_1000_mib else "FAIL"
        nan_s = "FAIL" if r.has_non_finite else "0"
        lines.append(
            f"| `{r.name}` | `{r.trace_format}` | {r.trainable_synapses} | {r.rc} | "
            f"{rss_s} | {hwm_s} | {delta_s} | {warn_s} | {cap_s} | {nan_s} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_sha256sums(out_dir: pathlib.Path, filenames: Sequence[str]) -> pathlib.Path:
    sums_path = out_dir / "SHA256SUMS.txt"
    entries: List[str] = []
    for name in sorted(filenames):
        fpath = out_dir / name
        digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
        entries.append(f"{digest}  {name}")
    sums_path.write_text("\n".join(entries) + "\n", encoding="utf-8")
    return sums_path


def run_four_mode_probe(
    binary: str,
    out_dir: pathlib.Path,
    cgroup_mode: str = "auto",
    require_cgroup: bool = False,
    dry_run: bool = False,
    memory_max_mib: int = DEFAULT_MEMORY_MAX_MIB,
    timeout_sec: int = 300,
    run_fn: RunFn = default_run_cmd,
    which_fn: WhichFn = shutil.which,
    swap_total_kib: Optional[int] = None,
) -> Tuple[int, Dict[str, Any]]:
    if timeout_sec <= 0:
        raise ValueError("timeout-sec must be > 0")
    if memory_max_mib <= 0 or memory_max_mib > DEFAULT_MEMORY_MAX_MIB:
        raise ValueError("memory-max-mib must be in [1, 1000]")
    safe_out = validate_out_dir(out_dir)

    swap_kib = read_swap_total_kib() if swap_total_kib is None else swap_total_kib
    if dry_run and cgroup_mode != "none" and not require_cgroup:
        cgroup = CgroupConfig(
            requested_mode=cgroup_mode,
            active_mode="dry-run-unprobed",
            confirmed=False,
            memory_max_mib=memory_max_mib,
            memory_swap_max_bytes=0,
            wrapper_cmd=[],
            swap_total_kib=swap_kib,
            detail="dry-run skipped cgroup scope probe",
        )
    else:
        cgroup = detect_cgroup_config(
            mode=cgroup_mode,
            memory_max_mib=memory_max_mib,
            which_fn=which_fn,
            run_fn=run_fn,
            swap_total_kib=swap_kib,
        )
        must_confirm = require_cgroup or (cgroup_mode != "none")
        if must_confirm and not cgroup.confirmed:
            raise RuntimeError(f"fail-closed: cgroup limit could not be confirmed ({cgroup.detail})")

    safe_out.mkdir(parents=True, exist_ok=True)

    hard_cap_bytes = memory_max_mib * BYTES_PER_MIB_INT
    warn_bytes = int(WARN_BUDGET_MIB * BYTES_PER_MIB)
    results: List[ModeRunResult] = []
    produced_files: List[str] = []

    for spec in PROBE_MODES:
        cmd = list(cgroup.wrapper_cmd) + [binary] + list(spec.extra_args)
        cmd_str = shlex.join(cmd)
        log_name = f"mode_{spec.name}.log"
        log_path = safe_out / log_name
        if dry_run:
            log_path.write_text(f"DRY_RUN: {cmd_str}\n", encoding="utf-8")
            produced_files.append(log_name)
            results.append(
                ModeRunResult(
                    name=spec.name,
                    trace_format=spec.trace_format,
                    trainable_synapses=spec.trainable_synapses,
                    command=cmd,
                    rc=0,
                    has_non_finite=False,
                    rss_bytes=None,
                    hwm_bytes=None,
                    rss_mib=None,
                    hwm_mib=None,
                    delta_vs_none_mib=None,
                    delta_rss_vs_none_mib=None,
                    warning_over_890_mib=False,
                    within_1000_mib=False,
                    log_file=log_name,
                )
            )
            continue

        exec_err = ""
        try:
            rc, stdout, stderr = run_fn(cmd, timeout_sec)
        except subprocess.TimeoutExpired as exc:
            rc = 124
            if isinstance(exc.stdout, bytes):
                stdout = exc.stdout.decode("utf-8", errors="replace")
            else:
                stdout = exc.stdout if isinstance(exc.stdout, str) else ""
            if isinstance(exc.stderr, bytes):
                stderr = exc.stderr.decode("utf-8", errors="replace")
            else:
                stderr = exc.stderr if isinstance(exc.stderr, str) else ""
            exec_err = f"timeout after {timeout_sec}s"
        except OSError as exc:
            rc = 126
            stdout = ""
            stderr = str(exc)
            exec_err = f"os error: {exc}"

        log_path.write_text(
            f"CMD: {cmd_str}\nRC: {rc}\n--- STDOUT ---\n{stdout}\n--- STDERR ---\n{stderr}\n",
            encoding="utf-8",
        )
        produced_files.append(log_name)

        rss_b, hwm_b, has_nan, parse_err = parse_memory_from_output(stdout, stderr)
        combined_err = exec_err or parse_err
        rss_mib = round(rss_b / BYTES_PER_MIB, 3) if rss_b is not None else None
        hwm_mib = round(hwm_b / BYTES_PER_MIB, 3) if hwm_b is not None else None
        peak_bytes = max(rss_b, hwm_b) if (rss_b is not None and hwm_b is not None) else None
        warn_890 = bool(peak_bytes is not None and peak_bytes > warn_bytes)
        within_cap = bool(
            (rc == 0)
            and (not combined_err)
            and (not has_nan)
            and (peak_bytes is not None)
            and (peak_bytes <= hard_cap_bytes)
        )
        results.append(
            ModeRunResult(
                name=spec.name,
                trace_format=spec.trace_format,
                trainable_synapses=spec.trainable_synapses,
                command=cmd,
                rc=rc,
                has_non_finite=has_nan,
                rss_bytes=rss_b,
                hwm_bytes=hwm_b,
                rss_mib=rss_mib,
                hwm_mib=hwm_mib,
                delta_vs_none_mib=None,
                delta_rss_vs_none_mib=None,
                warning_over_890_mib=warn_890,
                within_1000_mib=within_cap,
                log_file=log_name,
                error=combined_err,
            )
        )

    none_res = next((r for r in results if r.name == "none"), None)
    if none_res is not None and none_res.hwm_bytes is not None and none_res.rss_bytes is not None:
        for r in results:
            if r.hwm_bytes is not None:
                r.delta_vs_none_mib = round((r.hwm_bytes - none_res.hwm_bytes) / BYTES_PER_MIB, 3)
            if r.rss_bytes is not None:
                r.delta_rss_vs_none_mib = round((r.rss_bytes - none_res.rss_bytes) / BYTES_PER_MIB, 3)

    all_ok = (not dry_run) and all(
        (r.rc == 0) and (not r.has_non_finite) and r.within_1000_mib and (not r.error)
        for r in results
    )
    git_meta = get_git_metadata(run_fn=run_fn)
    summary: Dict[str, Any] = {
        "schema": "aurora.rss_123_3.v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dry_run": dry_run,
        "all_passed": all_ok,
        "budgets_mib": {"warning": WARN_BUDGET_MIB, "hard_cap": float(memory_max_mib)},
        "host": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "git": git_meta,
        "cgroup": dataclasses.asdict(cgroup),
        "modes": [dataclasses.asdict(r) for r in results],
    }

    summary_path = safe_out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    produced_files.append("summary.json")

    report_path = safe_out / "report_123_3.md"
    report_path.write_text(render_report_md(results, cgroup, git_meta, dry_run), encoding="utf-8")
    produced_files.append("report_123_3.md")

    write_sha256sums(safe_out, produced_files)
    exit_code = 0 if (dry_run or all_ok) else 1
    return exit_code, summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Four-mode 300K Profile A1 RSS probe runner")
    p.add_argument("--binary", default="build/tools/training_harness", help="Path to training_harness binary")
    p.add_argument(
        "--out-dir",
        default="build/rss_123_3_probe",
        help="Output directory (under NVMe build/, never /tmp, /var/tmp, or $HOME root)",
    )
    p.add_argument("--dry-run", action="store_true", help="Record planned commands without executing binary")
    p.add_argument(
        "--cgroup-mode",
        choices=("auto", "systemd-run", "none"),
        default="auto",
        help="Cgroup enforcement mode (auto/systemd-run fail closed if unconfirmed; none disables wrapper)",
    )
    p.add_argument(
        "--require-cgroup",
        action="store_true",
        help="Fail closed if MemoryMax and MemorySwapMax=0 cgroup limits cannot be confirmed",
    )
    p.add_argument("--memory-max-mib", type=int, default=DEFAULT_MEMORY_MAX_MIB, help="Hard RSS cap (<= 1000 MiB)")
    p.add_argument("--timeout-sec", type=int, default=300, help="Per-mode timeout in seconds (> 0)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        rc, _ = run_four_mode_probe(
            binary=args.binary,
            out_dir=pathlib.Path(args.out_dir),
            cgroup_mode=args.cgroup_mode,
            require_cgroup=args.require_cgroup,
            dry_run=args.dry_run,
            memory_max_mib=args.memory_max_mib,
            timeout_sec=args.timeout_sec,
        )
        return rc
    except (ValueError, RuntimeError) as exc:
        sys.stderr.write(f"rss_123_3_four_mode_probe: ERROR: {exc}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
