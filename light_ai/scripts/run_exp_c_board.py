#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""One-step fail-closed CoolPi board runner for Experiment C.

Orchestrates the frozen Experiment C verification and evaluation chain without
modifying any speech_00c_hearing_bench.py thresholds:
  1. pack_speech_00c_manifest.py --verify-only <manifest>
  2. speech_00c_hearing_bench.py --manifest <manifest> --encoders <encoders> --output-json <bench_json>
  3. exp_c_short_slice_audit.py --manifest <manifest> --predictions <predictions> --json-out ... --md-out ...
     (requires explicit --predictions per-utterance JSON/JSONL unless --skip-short-slice-audit is set)

Supports --dry-run (preflight + command plan + atomic summary report without executing
the benchmark) and fail-closed storage/bridge guards (forbids /tmp and build/ outputs,
rejects symlinks on output and input paths, optional bridge IDLE check, optional
manifest SHA-256 verification, and bounded per-step subprocess timeout).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_ENCODERS = "mel_sdr"
DEFAULT_SHORT_THRESHOLD_MS = 150.0
DEFAULT_EXPECTED_SHORT_COUNT = 11
DEFAULT_STEP_TIMEOUT_SEC = 1800
CORE_STEP_SCRIPTS = (
    "pack_speech_00c_manifest.py",
    "speech_00c_hearing_bench.py",
)
SHORT_SLICE_SCRIPT = "exp_c_short_slice_audit.py"
REQUIRED_STEP_SCRIPTS = CORE_STEP_SCRIPTS + (SHORT_SLICE_SCRIPT,)


def _open_regular_nofollow(path: Path, label: str) -> Any:
    """Open regular file with O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK and verify fstat(S_ISREG)."""
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise ValueError(f"{label} open failed (symlink or inaccessible): {path} ({exc})") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} is not a regular file: {path}")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def sha256_file(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a regular file via O_NOFOLLOW + fstat."""
    h = hashlib.sha256()
    with _open_regular_nofollow(path, "file") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _reject_symlinks_in_path(abs_path: Path, label: str) -> None:
    """Fail closed if abs_path or any of its ancestor components is a symlink."""
    cur = Path(abs_path.anchor) if abs_path.anchor else Path(".")
    parts = abs_path.parts[1:] if abs_path.anchor else abs_path.parts
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Symlink component not allowed in {label}: {cur}")


def _non_empty_path(raw: str) -> Path:
    if not raw or not raw.strip():
        raise argparse.ArgumentTypeError("path argument must not be empty")
    return Path(raw)


def _validate_safe_out_dir(out_dir: Path) -> Path:
    """Fail closed if out_dir is inside /tmp, contains a build/ segment, or uses symlinks."""
    if not str(out_dir).strip():
        raise ValueError("--out-dir must not be empty")
    abs_out = Path(os.path.abspath(str(out_dir)))
    if abs_out == Path("/tmp") or abs_out.is_relative_to(Path("/tmp")):
        raise ValueError(f"Output directory inside /tmp is forbidden: {abs_out}")
    if "build" in abs_out.parts:
        raise ValueError(f"Output directory inside disposable build/ tree is forbidden: {abs_out}")
    _reject_symlinks_in_path(abs_out, "--out-dir")
    if abs_out.exists() and not abs_out.is_dir():
        raise ValueError(f"--out-dir exists and is not a directory: {abs_out}")
    return abs_out


def _validate_regular_file_no_symlink(path: Path, label: str) -> Path:
    """Ensure a required input file exists, is a regular file, and traverses zero symlinks."""
    abs_path = Path(os.path.abspath(str(path)))
    _reject_symlinks_in_path(abs_path, label)
    if not abs_path.is_file():
        raise ValueError(f"{label} not found or not a regular file: {abs_path}")
    return abs_path


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def _check_bridge_idle(status_file: Optional[Path]) -> Dict[str, Any]:
    """Verify optional CoolPi bridge status file reports IDLE (plain text or JSON)."""
    if status_file is None:
        return {"checked": False, "status": "SKIPPED"}
    abs_status = _validate_regular_file_no_symlink(status_file, "--bridge-status-file")
    with _open_regular_nofollow(abs_status, "--bridge-status-file") as fh:
        raw_bytes = fh.read(1048577)
    if len(raw_bytes) > 1048576:
        raise ValueError(f"Bridge status file exceeds 1 MiB limit: {abs_status}")
    try:
        raw = raw_bytes.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise ValueError(f"Bridge status file is not valid UTF-8: {abs_status}") from exc
    state = raw
    if raw.startswith("{"):
        try:
            payload = json.loads(raw, parse_constant=_reject_json_constant)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in bridge status file {abs_status}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"Bridge status JSON must be an object: {abs_status}")
        state = str(payload.get("status", payload.get("state", ""))).strip()
    if state.upper() != "IDLE":
        raise ValueError(f"Bridge status must be IDLE before running Experiment C (got {state!r})")
    return {"checked": True, "status": "IDLE", "path": str(abs_status)}


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text with 0644 permissions and .tmp cleanup on BaseException."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.tmp.",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(str(tmp_path), 0o644)
        os.replace(str(tmp_path), str(path))
        if os.name == "posix":
            dir_fd = os.open(str(path.parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    except BaseException:
        if tmp_path is not None and (tmp_path.exists() or tmp_path.is_symlink()):
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def build_step_plan(
    *,
    python_bin: str,
    scripts_dir: Path,
    manifest_path: Path,
    out_dir: Path,
    encoders: str,
    ssl_features_dir: Optional[Path],
    predictions_path: Optional[Path],
    skip_short_slice_audit: bool,
    short_threshold_ms: float,
    expected_short_count: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Path]]:
    """Construct the exact 2- or 3-step command plan and expected output artifact paths."""
    bench_json = out_dir / "exp_c_hearing_bench.json"
    short_json = out_dir / "exp_c_short_slice_audit.json"
    short_md = out_dir / "exp_c_short_slice_audit.md"

    step1_cmd = [
        python_bin,
        str(scripts_dir / "pack_speech_00c_manifest.py"),
        "--verify-only",
        str(manifest_path),
    ]
    step2_cmd = [
        python_bin,
        str(scripts_dir / "speech_00c_hearing_bench.py"),
        "--manifest",
        str(manifest_path),
        "--encoders",
        encoders,
        "--output-json",
        str(bench_json),
    ]
    if ssl_features_dir is not None:
        step2_cmd.extend(["--ssl-features-dir", str(ssl_features_dir)])

    steps: List[Dict[str, Any]] = [
        {"name": "verify_manifest", "cmd": step1_cmd},
        {"name": "hearing_bench", "cmd": step2_cmd},
    ]
    outputs: Dict[str, Path] = {"bench_json": bench_json}

    if not skip_short_slice_audit:
        if predictions_path is None:
            raise ValueError(
                "--predictions (per-utterance JSON/JSONL) is required for exp_c_short_slice_audit.py "
                "(speech_00c_hearing_bench.py emits aggregate metrics only); pass --predictions or "
                "--skip-short-slice-audit"
            )
        step3_cmd = [
            python_bin,
            str(scripts_dir / SHORT_SLICE_SCRIPT),
            "--manifest",
            str(manifest_path),
            "--predictions",
            str(predictions_path),
            "--json-out",
            str(short_json),
            "--md-out",
            str(short_md),
            "--threshold-ms",
            f"{short_threshold_ms:.3f}",
            "--expected-short-count",
            str(expected_short_count),
        ]
        steps.append({"name": "short_slice_audit", "cmd": step3_cmd})
        outputs["short_slice_json"] = short_json
        outputs["short_slice_md"] = short_md
    return steps, outputs


def render_summary_markdown(summary: Dict[str, Any]) -> str:
    """Render concise Markdown summary report for the Experiment C board run."""
    lines = [
        "# Experiment C One-Step Board Runner Summary",
        "",
        f"- Mode: `{summary['mode']}`",
        f"- Status: `{summary['status']}`",
        f"- Manifest: `{summary['manifest_path']}`",
        f"- Manifest SHA-256: `{summary['manifest_sha256']}`",
        f"- Bridge preflight: `{summary['bridge_preflight']['status']}`",
        "",
        "## Pipeline Steps",
        "",
        "| Step | Status | Return Code |",
        "|---|---|---:|",
    ]
    for st in summary["steps"]:
        rc_str = "-" if st["returncode"] is None else str(st["returncode"])
        lines.append(f"| `{st['name']}` | `{st['status']}` | {rc_str} |")
    lines.extend(["", "## Artifact SHA-256", "", "| Artifact | SHA-256 |", "|---|---|"])
    for name, digest in sorted(summary["artifact_sha256"].items()):
        lines.append(f"| `{name}` | `{digest}` |")
    lines.append("")
    return "\n".join(lines)


def run_pipeline(args: argparse.Namespace) -> Tuple[int, Dict[str, Any]]:
    """Execute fail-closed preflight and either dry-run plan or full pipeline."""
    out_dir = _validate_safe_out_dir(args.out_dir)
    manifest_path = _validate_regular_file_no_symlink(args.manifest, "--manifest")
    manifest_sha = sha256_file(manifest_path)

    if args.expected_manifest_sha256 is not None:
        exp = args.expected_manifest_sha256.strip().lower()
        if len(exp) != 64 or any(c not in "0123456789abcdef" for c in exp):
            raise ValueError("--expected-manifest-sha256 must be a 64-character hex digest")
        if manifest_sha != exp:
            raise ValueError(f"Manifest SHA-256 mismatch: expected {exp}, got {manifest_sha}")

    bridge_info = _check_bridge_idle(args.bridge_status_file)
    scripts_dir = Path(os.path.abspath(str(args.scripts_dir)))
    needed_scripts = CORE_STEP_SCRIPTS if args.skip_short_slice_audit else REQUIRED_STEP_SCRIPTS
    for sname in needed_scripts:
        _validate_regular_file_no_symlink(scripts_dir / sname, f"step script {sname}")

    if not args.encoders.strip():
        raise ValueError("--encoders must not be empty")
    if not math.isfinite(args.short_threshold_ms) or args.short_threshold_ms <= 0.0:
        raise ValueError("--short-threshold-ms must be finite and > 0")
    if args.expected_short_count < 0:
        raise ValueError("--expected-short-count must be >= 0")
    if args.step_timeout_sec <= 0:
        raise ValueError("--step-timeout-sec must be > 0")

    ssl_dir: Optional[Path] = None
    if args.ssl_features_dir is not None:
        ssl_dir = Path(os.path.abspath(str(args.ssl_features_dir)))
        _reject_symlinks_in_path(ssl_dir, "--ssl-features-dir")
        if not ssl_dir.is_dir():
            raise ValueError(f"--ssl-features-dir must be an existing directory: {ssl_dir}")

    preds_path: Optional[Path] = None
    if args.predictions is not None:
        preds_path = _validate_regular_file_no_symlink(args.predictions, "--predictions")

    plan, outputs = build_step_plan(
        python_bin=args.python_bin,
        scripts_dir=scripts_dir,
        manifest_path=manifest_path,
        out_dir=out_dir,
        encoders=args.encoders.strip(),
        ssl_features_dir=ssl_dir,
        predictions_path=preds_path,
        skip_short_slice_audit=args.skip_short_slice_audit,
        short_threshold_ms=args.short_threshold_ms,
        expected_short_count=args.expected_short_count,
    )

    summary_json = out_dir / "exp_c_board_summary.json"
    summary_md = out_dir / "exp_c_board_summary.md"
    for pchk in list(outputs.values()) + [summary_json, summary_md]:
        if pchk.is_symlink():
            raise ValueError(f"Output file target is a symlink (forbidden): {pchk}")
        if pchk.exists() and pchk.is_dir():
            raise ValueError(f"Output file target is a directory (forbidden): {pchk}")

    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.dry_run:
        for fpath in outputs.values():
            if fpath.exists():
                fpath.unlink()

    step_expected_keys: Dict[str, List[str]] = {
        "hearing_bench": [k for k in ("bench_json",) if k in outputs],
        "short_slice_audit": [k for k in ("short_slice_json", "short_slice_md") if k in outputs],
    }
    step_results: List[Dict[str, Any]] = []
    produced_keys: List[str] = []
    overall_ok = True
    exit_code = 0

    for step in plan:
        if args.dry_run:
            step_results.append({"name": step["name"], "cmd": step["cmd"], "status": "DRY_RUN", "returncode": None})
            continue
        try:
            proc = subprocess.run(
                step["cmd"],
                capture_output=True,
                text=True,
                check=False,
                timeout=args.step_timeout_sec,
            )
        except subprocess.TimeoutExpired as exc:
            out_t = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_t = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            step_results.append(
                {
                    "name": step["name"],
                    "cmd": step["cmd"],
                    "status": "TIMEOUT",
                    "returncode": 124,
                    "stdout_tail": out_t[-500:],
                    "stderr_tail": (err_t[-400:] + f" [timed out after {args.step_timeout_sec}s]").strip(),
                }
            )
            overall_ok = False
            exit_code = 124
            break
        ok = proc.returncode == 0
        norm_rc = (128 + abs(proc.returncode)) if proc.returncode < 0 else proc.returncode
        missing_art: List[str] = []
        if ok:
            for okey in step_expected_keys.get(step["name"], []):
                fpath = outputs[okey]
                if fpath.is_symlink() or not fpath.is_file():
                    missing_art.append(f"{okey}:{fpath.name}")
                else:
                    produced_keys.append(okey)
            if missing_art:
                ok = False
                norm_rc = 1
        stderr_tail = proc.stderr[-500:]
        if missing_art:
            stderr_tail = (stderr_tail + f" [missing or symlinked output: {', '.join(missing_art)}]").strip()
        step_results.append(
            {
                "name": step["name"],
                "cmd": step["cmd"],
                "status": "PASS" if ok else "FAIL",
                "returncode": norm_rc,
                "stdout_tail": proc.stdout[-500:],
                "stderr_tail": stderr_tail,
            }
        )
        if not ok:
            overall_ok = False
            exit_code = norm_rc if norm_rc != 0 else 1
            break

    artifact_sha: Dict[str, str] = {"manifest": manifest_sha}
    if not args.dry_run:
        for key in produced_keys:
            fpath = outputs[key]
            if fpath.is_symlink() or not fpath.is_file():
                raise ValueError(f"Output artifact invalid or symlink: {fpath}")
            artifact_sha[key] = sha256_file(fpath)

    summary: Dict[str, Any] = {
        "mode": "dry_run" if args.dry_run else "execute",
        "status": "DRY_RUN_OK" if args.dry_run else ("PASS" if overall_ok else "FAIL"),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "out_dir": str(out_dir),
        "bridge_preflight": bridge_info,
        "steps": step_results,
        "artifact_sha256": artifact_sha,
    }

    _atomic_write_text(summary_json, json.dumps(summary, indent=2, allow_nan=False) + "\n")
    _atomic_write_text(summary_md, render_summary_markdown(summary))
    return exit_code, summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="One-step fail-closed CoolPi board runner for Experiment C (verify -> bench -> short-slice audit)."
    )
    parser.add_argument("--manifest", type=Path, required=True, help="Frozen Experiment C CSV manifest path.")
    parser.add_argument("--out-dir", type=_non_empty_path, required=True, help="Output directory (never /tmp or build/).")
    parser.add_argument("--expected-manifest-sha256", type=str, default=None, help="Optional expected manifest SHA-256.")
    parser.add_argument("--bridge-status-file", type=Path, default=None, help="Optional bridge status file (must be IDLE).")
    parser.add_argument("--encoders", type=str, default=DEFAULT_ENCODERS, help="Encoders list for speech_00c_hearing_bench.py.")
    parser.add_argument("--ssl-features-dir", type=Path, default=None, help="Optional SSL features directory.")
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="Per-utterance predictions JSON/JSONL required for Step 3 (exp_c_short_slice_audit.py).",
    )
    parser.add_argument(
        "--skip-short-slice-audit",
        action="store_true",
        help="Run only Steps 1-2 (verify + hearing bench) when per-utterance predictions JSON/JSONL is not yet available.",
    )
    parser.add_argument("--short-threshold-ms", type=float, default=DEFAULT_SHORT_THRESHOLD_MS)
    parser.add_argument("--expected-short-count", type=int, default=DEFAULT_EXPECTED_SHORT_COUNT)
    parser.add_argument("--step-timeout-sec", type=int, default=DEFAULT_STEP_TIMEOUT_SEC)
    parser.add_argument("--python-bin", type=str, default=sys.executable)
    parser.add_argument("--scripts-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--dry-run", action="store_true", help="Run preflight and write plan without executing Experiment C.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    try:
        rc, summary = run_pipeline(args)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2, allow_nan=False))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
