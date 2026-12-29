#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""PR-STAGE4-05: Fail-closed resumable Stage 4 (Phase 3a..7) training campaign orchestrator.

Python 3.9+ stdlib-only. Enforces immutable Master Plan telemetry/thermal/memory gates,
strict light_ai/build/ output jail, atomic 0644+fsync artifacts, and SHA256SUMS.txt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "stage4_campaign_runner_v1"

EXIT_OK = 0
EXIT_INTERNAL_ERROR = 1
EXIT_USAGE_ERROR = 2
EXIT_GATE_FAIL = 3

# Immutable Master Plan / Stage 4 campaign thresholds.
MAX_RSS_KIB = 1024000           # 1000 MiB
MIN_MEM_AVAILABLE_KIB = 614400  # 600 MiB
MIN_CMA_FREE_KIB = 153600       # 150 MiB
MAX_SWAP_USED_KIB = 0           # swap=0
MAX_THERMAL_C = 75.0            # strict < 75.0 C
MIN_VALID_THERMAL_C = -50.0
MAX_BG_STARVATION_MS = 5000.0
MAX_WEIGHT_NORM = 1.0e6
MIN_WEIGHT_NORM = 1.0e-9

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

LIGHT_AI_ROOT = Path(__file__).resolve().parent.parent

PIPELINE_STAGES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("preflight", (sys.executable, str(LIGHT_AI_ROOT / "scripts" / "stage4_e2e_preflight.py"))),
    ("phase3a", (str(LIGHT_AI_ROOT / "build" / "training_harness"), "--phase", "phase3a")),
    ("phase3b", (str(LIGHT_AI_ROOT / "build" / "training_harness"), "--phase", "phase3b")),
    ("phase4", (str(LIGHT_AI_ROOT / "build" / "training_harness"), "--phase", "phase4")),
    ("phase5", (str(LIGHT_AI_ROOT / "build" / "training_harness"), "--phase", "phase5")),
    ("phase6", (str(LIGHT_AI_ROOT / "build" / "training_harness"), "--phase", "phase6")),
    ("phase7", (str(LIGHT_AI_ROOT / "build" / "training_harness"), "--phase", "phase7")),
    ("microdose_gate", (str(LIGHT_AI_ROOT / "build" / "training_harness"), "--microdose-gate")),
    ("teacher_exam", (str(LIGHT_AI_ROOT / "build" / "training_harness"), "--teacher-exam")),
    ("sleep_retention_gate", (str(LIGHT_AI_ROOT / "build" / "sleep_retention_gate"), "--check")),
)


@dataclass(frozen=True)
class TelemetrySample:
    vm_rss_kib: int
    mem_available_kib: int
    cma_free_kib: int
    swap_used_kib: int
    thermal_c: float
    bg_starvation_ms: float
    weight_norm: float


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str
    duration_s: float


RunFn = Callable[[Sequence[str]], CommandResult]
ProbeFn = Callable[[str], TelemetrySample]


def _default_build_root() -> Path:
    return Path(__file__).resolve().parent.parent / "build"


def validate_out_dir_jail(out_dir_raw: str, build_root: Optional[Path] = None) -> Path:
    """Enforce strict confinement under light_ai/build/ with zero symlinks or '..'."""
    if not out_dir_raw or not out_dir_raw.strip():
        raise ValueError("out_dir must be non-empty")
    raw_path = Path(out_dir_raw)
    if ".." in raw_path.parts:
        raise ValueError("out_dir must not contain '..' path traversal")

    raw_root = build_root if build_root is not None else _default_build_root()
    if raw_root.is_symlink():
        raise ValueError(f"build_root must not be a symlink: {raw_root}")
    root = raw_root.resolve()
    home_dir = Path.home().resolve()

    if raw_path.is_absolute():
        candidate = raw_path
    else:
        candidate = root / raw_path

    # Reject symlinks anywhere along existing path prefix.
    cur = Path(candidate.anchor) if candidate.anchor else Path("/")
    for part in candidate.parts[1:] if candidate.anchor else candidate.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"out_dir contains symlink component: {cur}")

    resolved = candidate.resolve(strict=False)
    for forbidden in FORBIDDEN_ROOTS:
        f_res = forbidden.resolve(strict=False)
        if resolved == f_res or f_res in resolved.parents:
            raise ValueError(f"out_dir under forbidden root: {forbidden}")

    if resolved == home_dir:
        raise ValueError("out_dir must not be $HOME")
    if root not in resolved.parents:
        raise ValueError(f"out_dir must be a subdirectory strictly under build root {root}")

    return resolved


def write_text_atomic_0644(dest: Path, content: str) -> None:
    """Atomically write UTF-8 text with 0644 permissions and file+dir fsync."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fchmod(fh.fileno(), 0o644)
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(dest))
        dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        dir_fd = os.open(str(dest.parent), dir_flags)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def sha256_regular_file(path: Path) -> str:
    """Compute SHA-256 of a regular non-symlink file using O_NOFOLLOW + fstat."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"refusing to hash non-regular file: {path}")
        h = hashlib.sha256()
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            h.update(chunk)
        return h.hexdigest()
    finally:
        os.close(fd)


def write_sha256sums(out_dir: Path, filenames: Sequence[str]) -> Path:
    lines: List[str] = []
    for name in filenames:
        digest = sha256_regular_file(out_dir / name)
        lines.append(f"{digest}  {name}\n")
    sums_path = out_dir / "SHA256SUMS.txt"
    write_text_atomic_0644(sums_path, "".join(lines))
    return sums_path


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _sanitize_json_value(val: Any) -> Any:
    if isinstance(val, float):
        if math.isnan(val):
            return "NaN"
        if math.isinf(val):
            return "Infinity" if val > 0 else "-Infinity"
    return val


def _sanitize_telemetry(sample: TelemetrySample) -> Dict[str, Any]:
    return {k: _sanitize_json_value(v) for k, v in asdict(sample).items()}


def evaluate_telemetry_invariants(sample: TelemetrySample) -> List[str]:
    """Return list of failed invariant reasons (empty means PASS)."""
    errors: List[str] = []
    if not _is_strict_int(sample.vm_rss_kib) or sample.vm_rss_kib <= 0 or sample.vm_rss_kib > MAX_RSS_KIB:
        errors.append(f"vm_rss_kib={sample.vm_rss_kib} out of (0, {MAX_RSS_KIB}]")
    if not _is_strict_int(sample.mem_available_kib) or sample.mem_available_kib < MIN_MEM_AVAILABLE_KIB:
        errors.append(f"mem_available_kib={sample.mem_available_kib} < {MIN_MEM_AVAILABLE_KIB}")
    if not _is_strict_int(sample.cma_free_kib) or sample.cma_free_kib < MIN_CMA_FREE_KIB:
        errors.append(f"cma_free_kib={sample.cma_free_kib} < {MIN_CMA_FREE_KIB}")
    if not _is_strict_int(sample.swap_used_kib) or sample.swap_used_kib != MAX_SWAP_USED_KIB:
        errors.append(f"swap_used_kib={sample.swap_used_kib} != 0")
    if (
        not _is_finite_number(sample.thermal_c)
        or sample.thermal_c <= MIN_VALID_THERMAL_C
        or sample.thermal_c >= MAX_THERMAL_C
    ):
        errors.append(f"thermal_c={sample.thermal_c} violates ({MIN_VALID_THERMAL_C}, {MAX_THERMAL_C})")
    if (
        not _is_finite_number(sample.bg_starvation_ms)
        or sample.bg_starvation_ms < 0.0
        or sample.bg_starvation_ms > MAX_BG_STARVATION_MS
    ):
        errors.append(f"bg_starvation_ms={sample.bg_starvation_ms} out of [0, {MAX_BG_STARVATION_MS}]")
    if (
        not _is_finite_number(sample.weight_norm)
        or sample.weight_norm < MIN_WEIGHT_NORM
        or sample.weight_norm > MAX_WEIGHT_NORM
    ):
        errors.append(f"weight_norm={sample.weight_norm} out of [{MIN_WEIGHT_NORM}, {MAX_WEIGHT_NORM}]")
    return errors


def _default_run_fn(cmd: Sequence[str]) -> CommandResult:
    t0 = time.monotonic()
    proc = subprocess.run(list(cmd), cwd=str(LIGHT_AI_ROOT), capture_output=True, text=True, check=False)
    return CommandResult(
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        duration_s=time.monotonic() - t0,
    )


def _dry_run_probe(_stage_name: str) -> TelemetrySample:
    return TelemetrySample(
        vm_rss_kib=781610,
        mem_available_kib=1200000,
        cma_free_kib=256000,
        swap_used_kib=0,
        thermal_c=52.5,
        bg_starvation_ms=12.0,
        weight_norm=142.5,
    )


def _read_regular_text(path: Path) -> str:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"refusing to read non-regular file: {path}")
        chunks: List[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks).decode("utf-8")
    finally:
        os.close(fd)


def _strict_json_load(path: Path) -> Dict[str, Any]:
    def _reject_const(val: str) -> Any:
        raise ValueError(f"non-finite JSON constant rejected: {val}")

    raw = _read_regular_text(path)
    obj = json.loads(raw, parse_constant=_reject_const)
    if not isinstance(obj, dict):
        raise ValueError("campaign_state.json root must be a JSON object")
    return obj


def _validate_resumed_pass_entry(stage_name: str, expected_cmd: Tuple[str, ...], entry: Dict[str, Any]) -> None:
    if entry.get("returncode") != 0 or isinstance(entry.get("returncode"), bool):
        raise ValueError(f"resumed PASS stage {stage_name} has non-zero returncode")
    if entry.get("errors") != []:
        raise ValueError(f"resumed PASS stage {stage_name} has non-empty errors")
    if entry.get("cmd") != list(expected_cmd):
        raise ValueError(f"resumed PASS stage {stage_name} cmd mismatch")
    telem = entry.get("telemetry")
    if not isinstance(telem, dict):
        raise ValueError(f"resumed PASS stage {stage_name} missing telemetry dict")
    req_keys = (
        "vm_rss_kib",
        "mem_available_kib",
        "cma_free_kib",
        "swap_used_kib",
        "thermal_c",
        "bg_starvation_ms",
        "weight_norm",
    )
    for k in req_keys:
        if k not in telem:
            raise ValueError(f"resumed PASS stage {stage_name} missing telemetry key {k}")
    sample = TelemetrySample(
        vm_rss_kib=telem["vm_rss_kib"],
        mem_available_kib=telem["mem_available_kib"],
        cma_free_kib=telem["cma_free_kib"],
        swap_used_kib=telem["swap_used_kib"],
        thermal_c=telem["thermal_c"],
        bg_starvation_ms=telem["bg_starvation_ms"],
        weight_norm=telem["weight_norm"],
    )
    inv_err = evaluate_telemetry_invariants(sample)
    if inv_err:
        raise ValueError(f"resumed PASS stage {stage_name} violates invariants: {inv_err}")


def _load_resumed_completed(state_path: Path, campaign_id: str, dry_run: bool) -> Dict[str, Dict[str, Any]]:
    try:
        data = _strict_json_load(state_path)
    except FileNotFoundError:
        return {}
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("campaign_state.json schema_version mismatch")
    if data.get("campaign_id") != campaign_id:
        raise ValueError("campaign_state.json campaign_id mismatch")
    if not isinstance(data.get("dry_run"), bool):
        raise ValueError("campaign_state.json missing boolean dry_run field")
    if data["dry_run"] != dry_run:
        raise ValueError(f"cross-mode resume forbidden: state dry_run={data['dry_run']} != requested dry_run={dry_run}")
    stages = data.get("stages")
    if not isinstance(stages, dict):
        raise ValueError("campaign_state.json stages must be an object")

    known_names = {name for name, _ in PIPELINE_STAGES}
    for name, entry in stages.items():
        if name not in known_names:
            raise ValueError(f"campaign_state.json contains unknown stage: {name}")
        if not isinstance(entry, dict) or entry.get("status") not in ("PASS", "FAIL"):
            raise ValueError(f"campaign_state.json has malformed stage entry: {name}")

    completed: Dict[str, Dict[str, Any]] = {}
    saw_non_pass = False
    for stage_name, expected_cmd in PIPELINE_STAGES:
        entry = stages.get(stage_name)
        if entry is None:
            saw_non_pass = True
            continue
        if entry["status"] == "PASS":
            if saw_non_pass:
                raise ValueError(f"non-contiguous PASS stage {stage_name} after missing/failed upstream stage")
            _validate_resumed_pass_entry(stage_name, expected_cmd, entry)
            completed[stage_name] = entry
        else:
            saw_non_pass = True
    return completed


def _render_markdown_report(report: Dict[str, Any]) -> str:
    lines = [
        f"# Stage 4 Campaign Report ({report['campaign_id']})",
        "",
        f"- **Schema:** `{report['schema_version']}`",
        f"- **Mode:** `{'dry-run' if report['dry_run'] else 'live'}`",
        f"- **Verdict:** `{report['verdict']}`",
        "",
        "| Stage | Status | Skipped (Resume) | Return Code | Errors |",
        "|---|---|---|---:|---|",
    ]
    for stage_name, _ in PIPELINE_STAGES:
        entry = report["stages"].get(stage_name, {"status": "NOT_RUN", "resumed": False, "returncode": -1, "errors": []})
        err_str = "; ".join(entry.get("errors", [])) or "-"
        lines.append(
            f"| `{stage_name}` | `{entry['status']}` | `{entry.get('resumed', False)}` | "
            f"`{entry.get('returncode', -1)}` | {err_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_campaign(
    out_dir: Path,
    campaign_id: str,
    dry_run: bool,
    resume: bool,
    run_fn: Optional[RunFn] = None,
    probe_fn: Optional[ProbeFn] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Run or resume the Stage 4 campaign fail-closed, persisting state after every stage."""
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "campaign_state.json"
    completed = _load_resumed_completed(state_path, campaign_id, dry_run=dry_run) if resume else {}

    eff_run = run_fn if run_fn is not None else _default_run_fn
    if probe_fn is not None:
        eff_probe = probe_fn
    elif dry_run:
        eff_probe = _dry_run_probe
    else:
        raise ValueError("live telemetry probe_fn is required when dry_run=False")

    stages_state: Dict[str, Dict[str, Any]] = {}
    overall_pass = True

    for stage_name, cmd in PIPELINE_STAGES:
        if stage_name in completed:
            prev = dict(completed[stage_name])
            prev["resumed"] = True
            stages_state[stage_name] = prev
            continue

        exec_error: Optional[str] = None
        if dry_run:
            cmd_res = CommandResult(returncode=0, stdout="dry-run", stderr="", duration_s=0.0)
        else:
            try:
                cmd_res = eff_run(cmd)
            except OSError as exc:
                cmd_res = CommandResult(returncode=126, stdout="", stderr=str(exc), duration_s=0.0)
                exec_error = f"command execution error: {exc}"

        sample = eff_probe(stage_name)
        inv_errors = evaluate_telemetry_invariants(sample)
        errors: List[str] = list(inv_errors)
        if exec_error is not None:
            errors.insert(0, exec_error)
        elif cmd_res.returncode != 0:
            errors.insert(0, f"command exited with code {cmd_res.returncode}")

        stage_ok = len(errors) == 0
        dur_val = _sanitize_json_value(round(cmd_res.duration_s, 6)) if _is_finite_number(cmd_res.duration_s) else 0.0
        stages_state[stage_name] = {
            "status": "PASS" if stage_ok else "FAIL",
            "resumed": False,
            "cmd": list(cmd),
            "returncode": cmd_res.returncode,
            "duration_s": dur_val,
            "stdout_tail": cmd_res.stdout[-512:],
            "stderr_tail": cmd_res.stderr[-512:],
            "telemetry": _sanitize_telemetry(sample),
            "errors": errors,
        }

        state_doc = {
            "schema_version": SCHEMA_VERSION,
            "campaign_id": campaign_id,
            "dry_run": dry_run,
            "resume": resume,
            "verdict": "PASS" if (overall_pass and stage_ok) else "FAIL",
            "stages": stages_state,
        }
        write_text_atomic_0644(state_path, json.dumps(state_doc, indent=2, sort_keys=True, allow_nan=False) + "\n")

        if not stage_ok:
            overall_pass = False
            break

    report = {
        "schema_version": SCHEMA_VERSION,
        "campaign_id": campaign_id,
        "dry_run": dry_run,
        "resume": resume,
        "verdict": "PASS" if overall_pass else "FAIL",
        "stages": stages_state,
    }
    report_json = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    write_text_atomic_0644(state_path, report_json)
    write_text_atomic_0644(out_dir / "campaign_report.json", report_json)
    write_text_atomic_0644(out_dir / "campaign_report.md", _render_markdown_report(report))
    write_sha256sums(out_dir, ("campaign_state.json", "campaign_report.json", "campaign_report.md"))
    return (EXIT_OK if overall_pass else EXIT_GATE_FAIL), report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PR-STAGE4-05 fail-closed Stage 4 campaign orchestrator")
    parser.add_argument("--out-dir", required=True, help="Output directory strictly inside light_ai/build/")
    parser.add_argument("--campaign-id", default="stage4_default", help="Unique campaign identifier")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan and verify gates without running training (live CLI requires injected probe_fn via Python API)",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from existing campaign_state.json")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = parse_args(argv)
        out_dir = validate_out_dir_jail(args.out_dir)
    except (ValueError, OSError) as exc:
        sys.stderr.write(f"stage4_campaign_runner: usage/jail error: {exc}\n")
        return EXIT_USAGE_ERROR
    try:
        code, _ = run_campaign(
            out_dir=out_dir,
            campaign_id=args.campaign_id,
            dry_run=args.dry_run,
            resume=args.resume,
        )
        return code
    except (ValueError, OSError) as exc:
        sys.stderr.write(f"stage4_campaign_runner: internal error: {exc}\n")
        return EXIT_INTERNAL_ERROR


if __name__ == "__main__":
    sys.exit(main())
