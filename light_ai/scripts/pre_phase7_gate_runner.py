#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pre-Phase-7 Verification Gate Runner (unified fail-closed orchestrator for all 4 gates).

Python 3.9+ stdlib-only. Orchestrates:
  1. PR-PS-01 (ps01_calib_bench DG/CA3 & E/I calibration)
  2. Col 8 EC_MEM Split-Stream Check (V2_IT/ATL_SEM -> LEC, PAR_ATT -> MEC)
  3. Frozen-Core Feedback Gate (da_stdp_gate == 0 pre-check)
  4. Layer Linear Decodability & Contour Ablations (cognitive_kpi_bench --run-ablations)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "pre_phase7_gate_runner_v1"

EXIT_OK = 0
EXIT_INTERNAL_ERROR = 1
EXIT_USAGE_ERROR = 2
EXIT_GATE_FAIL = 3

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
DEFAULT_TIMEOUT_S = 600.0
_DA_GATE_RE = re.compile(r"\bda_stdp_gate\s*[=:]\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
_NON_FINITE_RE = re.compile(r"[:,\[=]\s*([+-]?(?:NaN|Infinity|Inf))(?=\s*[,}\]\n]|$)", re.IGNORECASE)
_PS01_ARM_RE = re.compile(
    r"^(Arm[ABC]):\s+pairs=(\d+)\s+r_in=([+-]?\d+(?:\.\d+)?)\s+r_out=([+-]?\d+(?:\.\d+)?)"
    r"\s+delta=([+-]?\d+(?:\.\d+)?)\s+sep_rate=([+-]?\d+(?:\.\d+)?)"
    r"\s+min_ca3=(\d+)\s+max_ca3_frac=([+-]?\d+(?:\.\d+)?)"
    r"\s+nan_inf=(\d+)\s+pass=([01])$"
)
_PS01_REQUIRED_ARMS = frozenset(("ArmA", "ArmC", "ArmB"))

GATE_SPECS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("pr_ps_01", "PR-PS-01 DG/CA3 & E/I Calibration",
     (str(LIGHT_AI_ROOT / "build" / "ps01_calib_bench"), "--pairs", "64", "--scale-divisor", "16")),
    ("col8_ec_mem", "Col 8 EC_MEM Split-Stream Check", (str(LIGHT_AI_ROOT / "build" / "light_ai_tests"), "ec_split_and_frozen_core")),
    (
        "frozen_core_gate",
        "Frozen-Core Feedback Gate (da_stdp_gate == 0)",
        (str(LIGHT_AI_ROOT / "build" / "light_ai_tests"), "fast_predictor_w8_05"),
    ),
    (
        "layer_decode_and_ablation",
        "Layer Linear Decodability & Contour Ablations",
        (str(LIGHT_AI_ROOT / "build" / "cognitive_kpi_bench"), "--run-ablations"),
    ),
)


@dataclass(frozen=True)
class GateExecResult:
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    metrics: Optional[Dict[str, Any]] = None


RunFn = Callable[[str, Sequence[str]], GateExecResult]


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
    candidate = raw_path if raw_path.is_absolute() else (root / raw_path)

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
    lines = [f"{sha256_regular_file(out_dir / name)}  {name}\n" for name in filenames]
    sums_path = out_dir / "SHA256SUMS.txt"
    write_text_atomic_0644(sums_path, "".join(lines))
    return sums_path


def validate_finite_metrics(obj: Any, path_prefix: str = "metrics") -> List[str]:
    """Recursively reject NaN/Inf in any numeric metric payload."""
    errors: List[str] = []
    if isinstance(obj, bool):
        return errors
    if isinstance(obj, float):
        if not math.isfinite(obj):
            errors.append(f"{path_prefix} is non-finite ({obj})")
        return errors
    if isinstance(obj, dict):
        for k, v in obj.items():
            errors.extend(validate_finite_metrics(v, f"{path_prefix}.{k}"))
        return errors
    if isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            errors.extend(validate_finite_metrics(v, f"{path_prefix}[{idx}]"))
        return errors
    return errors


def _parse_gate_metrics(gate_id: str, stdout: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Extract structured metrics from gate stdout, failing closed on NaN/Inf tokens."""
    if _NON_FINITE_RE.search(stdout):
        return None, f"{gate_id}: non-finite token detected in stdout"

    def _reject_const(val: str) -> Any:
        raise ValueError(f"non-finite JSON constant rejected: {val}")

    decoder = json.JSONDecoder(parse_constant=_reject_const)
    idx = 0
    last_obj: Optional[Dict[str, Any]] = None
    while idx < len(stdout):
        brace = stdout.find("{", idx)
        if brace < 0:
            break
        try:
            obj, end = decoder.raw_decode(stdout, brace)
            if isinstance(obj, dict):
                last_obj = obj
            idx = end
        except ValueError as exc:
            if "non-finite JSON constant" in str(exc):
                return None, f"{gate_id}: {exc}"
            idx = brace + 1

    if last_obj is not None:
        return last_obj, None

    if gate_id == "frozen_core_gate":
        m = _DA_GATE_RE.search(stdout)
        if m:
            raw_v = m.group(1)
            val: Any = int(raw_v) if raw_v.lstrip("+-").isdigit() else float(raw_v)
            return {"da_stdp_gate": val}, None
        return None, "frozen_core_gate: missing da_stdp_gate metric in stdout"

    if gate_id == "pr_ps_01":
        arms: Dict[str, Dict[str, Any]] = {}
        for line in stdout.splitlines():
            m = _PS01_ARM_RE.match(line.strip())
            if not m:
                continue
            arm_name = m.group(1)
            if arm_name in arms:
                return None, f"pr_ps_01: duplicate arm line {arm_name} in stdout"
            arm_data = {
                "pairs": int(m.group(2)),
                "r_in": float(m.group(3)),
                "r_out": float(m.group(4)),
                "delta": float(m.group(5)),
                "sep_rate": float(m.group(6)),
                "min_ca3": int(m.group(7)),
                "max_ca3_frac": float(m.group(8)),
                "nan_inf": int(m.group(9)),
                "pass": int(m.group(10)),
            }
            if validate_finite_metrics(arm_data, f"pr_ps_01.{arm_name}"):
                return None, f"pr_ps_01: non-finite metric in {arm_name}"
            arms[arm_name] = arm_data
        if set(arms.keys()) == _PS01_REQUIRED_ARMS:
            all_ok = all(a["pairs"] > 0 and a["pass"] == 1 and a["nan_inf"] == 0 for a in arms.values())
            return {"arms": arms, "verdict": "GO" if all_ok else "NO_GO"}, None
        return None, "pr_ps_01: missing JSON or complete ArmA/ArmC/ArmB lines in stdout"

    return {}, None


def validate_gate_specific(gate_id: str, res: GateExecResult) -> List[str]:
    """Validate gate return code, finite metrics, and gate-specific fail-closed invariants."""
    errors: List[str] = []
    if res.returncode != 0:
        errors.append(f"non-zero exit code: {res.returncode}")

    if gate_id in ("frozen_core_gate", "pr_ps_01"):
        if not isinstance(res.metrics, dict):
            errors.append(f"{gate_id} violated: missing required metrics payload")
            return errors

    if res.metrics is not None:
        if not isinstance(res.metrics, dict):
            errors.append(f"{gate_id} violated: metrics must be a dict")
            return errors
        errors.extend(validate_finite_metrics(res.metrics, gate_id))
        if gate_id == "frozen_core_gate":
            if "da_stdp_gate" not in res.metrics:
                errors.append("frozen_core_gate violated: missing required da_stdp_gate metric")
            else:
                da_gate = res.metrics["da_stdp_gate"]
                if isinstance(da_gate, bool) or not isinstance(da_gate, (int, float)) or da_gate != 0:
                    errors.append(f"frozen_core_gate violated: da_stdp_gate={da_gate} != 0")
        elif gate_id == "pr_ps_01":
            verdict = res.metrics.get("verdict")
            if verdict != "GO":
                errors.append(f"pr_ps_01 violated: verdict={verdict!r} != 'GO'")
    return errors


def _default_run_fn(gate_id: str, cmd: Sequence[str], timeout_s: float = DEFAULT_TIMEOUT_S) -> GateExecResult:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(LIGHT_AI_ROOT),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return GateExecResult(
            returncode=124,
            stdout=out_s,
            stderr=f"timeout after {timeout_s}s: {err_s}".strip(),
            duration_s=time.monotonic() - t0,
            metrics=None,
        )
    except OSError as exc:
        return GateExecResult(
            returncode=126,
            stdout="",
            stderr=f"os error: {exc}",
            duration_s=time.monotonic() - t0,
            metrics=None,
        )

    metrics, parse_err = _parse_gate_metrics(gate_id, proc.stdout)
    rc = proc.returncode
    stderr_out = proc.stderr
    if parse_err is not None:
        stderr_out = f"{stderr_out}\n{parse_err}".strip() if stderr_out else parse_err
        if rc == 0:
            rc = 1
    return GateExecResult(
        returncode=rc,
        stdout=proc.stdout,
        stderr=stderr_out,
        duration_s=time.monotonic() - t0,
        metrics=metrics,
    )


def _dry_run_metrics(gate_id: str) -> Dict[str, Any]:
    if gate_id == "pr_ps_01":
        return {"ei_ratio_ok": True, "seizures_pre_kwta": 0, "verdict": "GO"}
    if gate_id == "col8_ec_mem":
        return {"lec_what_ok": True, "mec_where_ok": True}
    if gate_id == "frozen_core_gate":
        return {"da_stdp_gate": 0, "blocks_verified": True}
    return {"decode_layers_ok": True, "ablations_ok": True}


def _render_markdown_report(report: Dict[str, Any]) -> str:
    lines = [
        "# Pre-Phase-7 Verification Gate Report",
        "",
        f"- **Schema:** `{report['schema_version']}`",
        f"- **Mode:** `{'dry-run' if report['dry_run'] else 'live'}`",
        f"- **Verdict:** `{report['verdict']}`",
        "",
        "| Gate | Description | Status | Exit | Errors |",
        "|---|---|---|---:|---|",
    ]
    for gate_id, desc, _ in GATE_SPECS:
        entry = report["gates"][gate_id]
        err_str = ("; ".join(entry["errors"]) or "-").replace("|", "\\|").replace("\r", " ").replace("\n", " ")
        lines.append(f"| `{gate_id}` | {desc} | `{entry['status']}` | `{entry['returncode']}` | {err_str} |")
    lines.append("")
    return "\n".join(lines)


def run_all_gates(
    out_dir: Path,
    dry_run: bool,
    run_fn: Optional[RunFn] = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> Tuple[int, Dict[str, Any]]:
    """Run all 4 Pre-Phase-7 gates fail-closed and write JSON, MD, and SHA256SUMS.txt."""
    if not math.isfinite(timeout_s) or timeout_s <= 0.0:
        raise ValueError("timeout_s must be finite and > 0")
    out_dir.mkdir(parents=True, exist_ok=True)
    eff_run: RunFn = run_fn if run_fn is not None else (lambda gid, c: _default_run_fn(gid, c, timeout_s=timeout_s))

    gates_out: Dict[str, Dict[str, Any]] = {}
    all_pass = True

    for gate_id, desc, cmd in GATE_SPECS:
        if dry_run:
            res = GateExecResult(
                returncode=0,
                stdout="dry-run",
                stderr="",
                duration_s=0.0,
                metrics=_dry_run_metrics(gate_id),
            )
        else:
            try:
                res = eff_run(gate_id, cmd)
            except OSError as exc:
                res = GateExecResult(returncode=126, stdout="", stderr=str(exc), duration_s=0.0, metrics=None)

        errors = validate_gate_specific(gate_id, res)
        passed = len(errors) == 0
        all_pass = all_pass and passed
        safe_metrics = res.metrics if (res.metrics is not None and len(validate_finite_metrics(res.metrics)) == 0) else {}
        gates_out[gate_id] = {
            "description": desc,
            "cmd": list(cmd),
            "status": "PASS" if passed else "FAIL",
            "returncode": res.returncode,
            "duration_s": round(res.duration_s, 6),
            "metrics": safe_metrics,
            "errors": errors,
        }

    report = {
        "schema_version": SCHEMA_VERSION,
        "dry_run": dry_run,
        "verdict": "PASS" if all_pass else "FAIL",
        "gates": gates_out,
    }
    report_json = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    write_text_atomic_0644(out_dir / "pre_phase7_report.json", report_json)
    write_text_atomic_0644(out_dir / "pre_phase7_report.md", _render_markdown_report(report))
    write_sha256sums(out_dir, ("pre_phase7_report.json", "pre_phase7_report.md"))
    return (EXIT_OK if all_pass else EXIT_GATE_FAIL), report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-Phase-7 4-gate fail-closed verification runner")
    parser.add_argument("--out-dir", required=True, help="Output directory strictly inside light_ai/build/")
    parser.add_argument("--dry-run", action="store_true", help="Run dry-run gate verification without binaries")
    parser.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S, help="Per-gate timeout in seconds (> 0)")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = parse_args(argv)
        out_dir = validate_out_dir_jail(args.out_dir)
    except (ValueError, OSError) as exc:
        sys.stderr.write(f"pre_phase7_gate_runner: usage/jail error: {exc}\n")
        return EXIT_USAGE_ERROR
    try:
        if not math.isfinite(args.timeout_s) or args.timeout_s <= 0.0:
            raise ValueError("timeout-s must be finite and > 0")
        code, _ = run_all_gates(out_dir=out_dir, dry_run=args.dry_run, timeout_s=args.timeout_s)
        return code
    except (ValueError, OSError) as exc:
        sys.stderr.write(f"pre_phase7_gate_runner: internal error: {exc}\n")
        return EXIT_INTERNAL_ERROR


if __name__ == "__main__":
    sys.exit(main())
