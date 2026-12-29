#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""PR-W5-04: Fail-closed 300K Stage 2/3 release acceptance audit generator and verifier.

Python 3.9+ standard library only. Zero network calls, zero subprocess spawns.
Reads a JSON manifest of release evidence artifacts (path + expected sha256),
verifies no symlinks (lstat), exact SHA-256 integrity, and every mandatory
numerical acceptance threshold, then atomically writes GO / NO-GO reports
in JSON and Markdown (0644, BaseException cleanup of .tmp).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = 1

# Immutable acceptance thresholds (never weakened).
MAX_300K_RSS_MIB = 1000.0
MAX_300K_SWAP_MIB = 0.0
REQUIRED_RSS_MODES = ("none", "int16", "int16_q213_sr", "fp32")

# Strict Mali long-parity thresholds (Record 123-4 / 126-9; never weakened).
MAX_MALI_DELTA_W_ABS_FLOOR = 3.0e-5
MAX_MALI_DELTA_W_REL_TOL = 2.0e-2
MAX_MALI_ARGMAX_REL_ERR = 2.0e-2
MAX_MALI_VM_ERR_MV = 1.0e-3
MAX_MALI_ION_DRIFT = 1.0e-9
MAX_MALI_NAN_INF = 0

REQUIRED_GRID_118G_CELLS = 24
MAX_GRID_118G_SEIZURES = 0
MAX_GRID_118G_ION_DRIFT = 0.0

MIN_SOAK_HOURS = 72.0
MAX_SOAK_RAM_MIB = 2867.0
MAX_SOAK_TEMP_C_STRICT = 75.0
MAX_SOAK_NVME_GIB_PER_DAY = 5.0
MAX_SOAK_RT_P99_MS = 1.0
MAX_SOAK_NAN_INF = 0
MAX_SOAK_CRC32C_ERRORS = 0

REQUIRED_ARTIFACTS = (
    "exp_a",
    "exp_b",
    "exp_c",
    "exp_d",
    "rss_300k",
    "mali_long_parity",
    "grid_118g",
    "soak_72h",
    "rules_lint",
    "audit_licenses",
)


class AuditError(ValueError):
    """Fail-closed validation error."""


def _reject_json_constant(token: str) -> Any:
    raise AuditError(f"non-finite JSON constant rejected: {token}")


def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise AuditError(f"duplicate JSON key rejected: {k}")
        out[k] = v
    return out


def _assert_not_symlink(path: Path, label: str) -> os.stat_result:
    try:
        st = os.lstat(path)
    except FileNotFoundError as exc:
        raise AuditError(f"{label} missing: {path}") from exc
    except OSError as exc:
        raise AuditError(f"{label} lstat failed: {path} ({exc})") from exc
    if stat.S_ISLNK(st.st_mode):
        raise AuditError(f"{label} is a symlink (forbidden): {path}")
    if not stat.S_ISREG(st.st_mode):
        raise AuditError(f"{label} is not a regular file: {path}")
    return st


def _assert_no_symlink_components(path: Path, root: Path, label: str) -> None:
    """Verify root and every path component from root down to path is not a symlink."""
    try:
        rst = os.lstat(root)
    except OSError as exc:
        raise AuditError(f"{label} root lstat failed: {root} ({exc})") from exc
    if stat.S_ISLNK(rst.st_mode) or not stat.S_ISDIR(rst.st_mode):
        raise AuditError(f"{label} root is invalid or symlink (forbidden): {root}")
    try:
        rel = path.relative_to(root)
    except ValueError as exc:
        raise AuditError(f"{label} escapes root {root}: {path}") from exc
    cur = root
    for part in rel.parts:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError as exc:
            raise AuditError(f"{label} missing component: {cur}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise AuditError(f"{label} traverses symlink (forbidden): {cur}")


def _assert_output_target_safe(out_path: Path, label: str) -> None:
    if out_path.exists() or out_path.is_symlink():
        st = os.lstat(out_path)
        if stat.S_ISLNK(st.st_mode):
            raise AuditError(f"{label} output target is a symlink (forbidden): {out_path}")
        if not stat.S_ISREG(st.st_mode):
            raise AuditError(f"{label} output target is not a regular file: {out_path}")
    parent = out_path.parent
    if not parent.exists():
        raise AuditError(f"{label} parent directory does not exist: {parent}")
    pst = os.lstat(parent)
    if stat.S_ISLNK(pst.st_mode) or not stat.S_ISDIR(pst.st_mode):
        raise AuditError(f"{label} parent directory is invalid or symlink: {parent}")


def _read_regular_file_and_sha256(path: Path, label: str) -> Tuple[bytes, str]:
    """Open once with O_NOFOLLOW, verify regular file via fstat, read bytes and SHA-256."""
    _assert_not_symlink(path, label)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise AuditError(f"{label} open failed (symlink or missing): {path} ({exc})") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise AuditError(f"{label} is not a regular file: {path}")
        chunks: List[bytes] = []
        h = hashlib.sha256()
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                h.update(chunk)
                chunks.append(chunk)
        return b"".join(chunks), h.hexdigest()
    except AuditError:
        raise
    except OSError as exc:
        raise AuditError(f"{label} read failed: {path} ({exc})") from exc
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def _parse_strict_json_bytes(raw_bytes: bytes, label: str) -> Dict[str, Any]:
    try:
        raw = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AuditError(f"{label} invalid UTF-8: {exc}") from exc
    try:
        obj = json.loads(
            raw,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except AuditError:
        raise
    except json.JSONDecodeError as exc:
        raise AuditError(f"{label} invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise AuditError(f"{label} root must be a JSON object")
    return obj


def _require_hex_sha256(val: Any, label: str) -> str:
    if not isinstance(val, str) or len(val) != 64:
        raise AuditError(f"{label} expected_sha256 must be 64-char hex string")
    low = val.lower()
    if any(ch not in "0123456789abcdef" for ch in low):
        raise AuditError(f"{label} expected_sha256 contains non-hex characters")
    return low


def _require_finite_float(obj: Dict[str, Any], key: str, label: str) -> float:
    if key not in obj:
        raise AuditError(f"{label} missing required numeric field '{key}'")
    v = obj[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise AuditError(f"{label}.{key} must be a finite number")
    fv = float(v)
    if not math.isfinite(fv):
        raise AuditError(f"{label}.{key} is not finite")
    return fv


def _require_int(obj: Dict[str, Any], key: str, label: str) -> int:
    if key not in obj:
        raise AuditError(f"{label} missing required integer field '{key}'")
    v = obj[key]
    if isinstance(v, bool) or not isinstance(v, int):
        raise AuditError(f"{label}.{key} must be an integer")
    return v


def _require_bool(obj: Dict[str, Any], key: str, label: str) -> bool:
    if key not in obj:
        raise AuditError(f"{label} missing required bool field '{key}'")
    v = obj[key]
    if not isinstance(v, bool):
        raise AuditError(f"{label}.{key} must be a boolean")
    return v


def _check_experiment_pass(name: str, data: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    verdict = data.get("verdict")
    if verdict != "PASS":
        failures.append(f"{name}: verdict is {verdict!r}, required 'PASS'")
    return failures


def _check_rss_300k(data: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    modes = data.get("modes")
    if not isinstance(modes, dict):
        return ["rss_300k: missing 'modes' object"]
    for mode in REQUIRED_RSS_MODES:
        entry = modes.get(mode)
        if not isinstance(entry, dict):
            failures.append(f"rss_300k: missing required mode '{mode}'")
            continue
        lbl = f"rss_300k.modes.{mode}"
        try:
            hwm = _require_finite_float(entry, "vm_hwm_mib", lbl)
            rss = _require_finite_float(entry, "vm_rss_mib", lbl)
            swap = _require_finite_float(entry, "swap_mib", lbl)
        except AuditError as exc:
            failures.append(str(exc))
            continue
        if hwm <= 0.0 or hwm > MAX_300K_RSS_MIB:
            failures.append(f"{lbl}.vm_hwm_mib={hwm:.2f} out of (0, {MAX_300K_RSS_MIB:.2f}]")
        if rss <= 0.0 or rss > MAX_300K_RSS_MIB:
            failures.append(f"{lbl}.vm_rss_mib={rss:.2f} out of (0, {MAX_300K_RSS_MIB:.2f}]")
        if hwm < rss:
            failures.append(f"{lbl}.vm_hwm_mib={hwm:.2f} < vm_rss_mib={rss:.2f}")
        if swap > MAX_300K_SWAP_MIB or swap < 0.0:
            failures.append(f"{lbl}.swap_mib={swap:.2f} != 0.0")
    return failures


def _check_mali_long_parity(data: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    try:
        passed = _require_bool(data, "passed", "mali_long_parity")
        nan_inf = _require_int(data, "nan_inf_count", "mali_long_parity")
        vm_err_mv = _require_finite_float(data, "max_abs_vm_err_mv", "mali_long_parity")
        ion_drift = _require_finite_float(data, "ion_drift", "mali_long_parity")
        argmax_err = _require_finite_float(data, "argmax_rel_err", "mali_long_parity")
        dw_ref = _require_finite_float(data, "delta_w_ref", "mali_long_parity")
        dw_err = _require_finite_float(data, "max_delta_w_err", "mali_long_parity")
    except AuditError as exc:
        return [str(exc)]
    if not passed:
        failures.append("mali_long_parity: passed is False")
    if nan_inf != MAX_MALI_NAN_INF:
        failures.append(f"mali_long_parity: nan_inf_count={nan_inf} != {MAX_MALI_NAN_INF}")
    if vm_err_mv < 0.0 or vm_err_mv > MAX_MALI_VM_ERR_MV:
        failures.append(
            f"mali_long_parity: max_abs_vm_err_mv={vm_err_mv:.3e} out of [0, {MAX_MALI_VM_ERR_MV:.1e}]"
        )
    if ion_drift < 0.0 or ion_drift > MAX_MALI_ION_DRIFT:
        failures.append(
            f"mali_long_parity: ion_drift={ion_drift:.3e} out of [0, {MAX_MALI_ION_DRIFT:.1e}]"
        )
    if argmax_err < 0.0 or argmax_err > MAX_MALI_ARGMAX_REL_ERR:
        failures.append(
            f"mali_long_parity: argmax_rel_err={argmax_err:.3e} out of [0, {MAX_MALI_ARGMAX_REL_ERR:.1e}]"
        )
    if dw_ref < 0.0:
        failures.append(f"mali_long_parity: delta_w_ref={dw_ref:.3e} < 0")
    else:
        allowed_dw = max(MAX_MALI_DELTA_W_ABS_FLOOR, MAX_MALI_DELTA_W_REL_TOL * dw_ref)
        if dw_err < 0.0 or dw_err > allowed_dw:
            failures.append(
                f"mali_long_parity: max_delta_w_err={dw_err:.3e} out of [0, {allowed_dw:.3e}]"
            )
    return failures


def _check_grid_118g(data: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    try:
        cells_passed = _require_int(data, "cells_passed", "grid_118g")
        cells_total = _require_int(data, "cells_total", "grid_118g")
        seizures = _require_int(data, "seizures", "grid_118g")
        ion_drift = _require_finite_float(data, "ion_drift", "grid_118g")
    except AuditError as exc:
        return [str(exc)]
    if cells_total != REQUIRED_GRID_118G_CELLS or cells_passed != REQUIRED_GRID_118G_CELLS:
        failures.append(
            f"grid_118g: cells {cells_passed}/{cells_total}, required "
            f"{REQUIRED_GRID_118G_CELLS}/{REQUIRED_GRID_118G_CELLS}"
        )
    if seizures > MAX_GRID_118G_SEIZURES or seizures < 0:
        failures.append(f"grid_118g: seizures={seizures} != 0")
    if abs(ion_drift) > MAX_GRID_118G_ION_DRIFT:
        failures.append(f"grid_118g: ion_drift={ion_drift} != 0.0")
    return failures


def _check_soak_72h(data: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    try:
        hours = _require_finite_float(data, "duration_hours", "soak_72h")
        ram = _require_finite_float(data, "max_ram_mib", "soak_72h")
        temp = _require_finite_float(data, "max_temp_c", "soak_72h")
        nvme = _require_finite_float(data, "nvme_gib_per_day", "soak_72h")
        rt_p99 = _require_finite_float(data, "rt_p99_ms", "soak_72h")
        nan_inf = _require_int(data, "nan_inf_count", "soak_72h")
        crc_err = _require_int(data, "crc32c_errors", "soak_72h")
    except AuditError as exc:
        return [str(exc)]
    if hours < MIN_SOAK_HOURS:
        failures.append(f"soak_72h: duration_hours={hours:.2f} < {MIN_SOAK_HOURS:.2f}")
    if ram > MAX_SOAK_RAM_MIB or ram <= 0.0:
        failures.append(f"soak_72h: max_ram_mib={ram:.2f} > {MAX_SOAK_RAM_MIB:.2f}")
    if temp >= MAX_SOAK_TEMP_C_STRICT or temp < -50.0:
        failures.append(f"soak_72h: max_temp_c={temp:.2f} >= {MAX_SOAK_TEMP_C_STRICT:.2f}")
    if nvme > MAX_SOAK_NVME_GIB_PER_DAY or nvme < 0.0:
        failures.append(f"soak_72h: nvme_gib_per_day={nvme:.2f} > {MAX_SOAK_NVME_GIB_PER_DAY:.2f}")
    if rt_p99 > MAX_SOAK_RT_P99_MS or rt_p99 < 0.0:
        failures.append(f"soak_72h: rt_p99_ms={rt_p99:.4f} > {MAX_SOAK_RT_P99_MS:.4f}")
    if nan_inf != MAX_SOAK_NAN_INF:
        failures.append(f"soak_72h: nan_inf_count={nan_inf} != 0")
    if crc_err != MAX_SOAK_CRC32C_ERRORS:
        failures.append(f"soak_72h: crc32c_errors={crc_err} != 0")
    return failures


def _check_rules_lint(data: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    try:
        passed = _require_bool(data, "passed", "rules_lint")
        findings = _require_int(data, "findings", "rules_lint")
    except AuditError as exc:
        return [str(exc)]
    if not passed:
        failures.append("rules_lint: passed is False")
    if findings != 0:
        failures.append(f"rules_lint: findings={findings} != 0")
    return failures


def _check_audit_licenses(data: Dict[str, Any]) -> List[str]:
    failures: List[str] = []
    try:
        passed = _require_bool(data, "passed", "audit_licenses")
        violations = _require_int(data, "violations", "audit_licenses")
    except AuditError as exc:
        return [str(exc)]
    if not passed:
        failures.append("audit_licenses: passed is False")
    if violations != 0:
        failures.append(f"audit_licenses: violations={violations} != 0")
    return failures


def _evaluate_artifact_payload(key: str, data: Dict[str, Any]) -> List[str]:
    if key in ("exp_a", "exp_b", "exp_c", "exp_d"):
        return _check_experiment_pass(key, data)
    if key == "rss_300k":
        return _check_rss_300k(data)
    if key == "mali_long_parity":
        return _check_mali_long_parity(data)
    if key == "grid_118g":
        return _check_grid_118g(data)
    if key == "soak_72h":
        return _check_soak_72h(data)
    if key == "rules_lint":
        return _check_rules_lint(data)
    if key == "audit_licenses":
        return _check_audit_licenses(data)
    return [f"unknown artifact key: {key}"]


def run_acceptance_audit(manifest_path: Path) -> Dict[str, Any]:
    """Run full fail-closed acceptance audit over a release evidence manifest."""
    manifest_bytes, manifest_sha = _read_regular_file_and_sha256(manifest_path, "manifest")
    manifest = _parse_strict_json_bytes(manifest_bytes, "manifest")
    base_dir = manifest_path.parent
    artifacts_cfg = manifest.get("artifacts")
    if not isinstance(artifacts_cfg, dict):
        raise AuditError("manifest missing 'artifacts' object")

    release_id = str(manifest.get("release_id", "unknown")).strip() or "unknown"
    results: Dict[str, Dict[str, Any]] = {}
    all_failures: List[str] = []

    for key in REQUIRED_ARTIFACTS:
        entry = artifacts_cfg.get(key)
        if not isinstance(entry, dict):
            msg = f"{key}: missing manifest entry"
            all_failures.append(msg)
            results[key] = {"status": "FAIL", "failures": [msg]}
            continue

        rel_raw = entry.get("path")
        if not isinstance(rel_raw, str) or not rel_raw.strip():
            msg = f"{key}: missing or empty path"
            all_failures.append(msg)
            results[key] = {"status": "FAIL", "failures": [msg]}
            continue
        if "\x00" in rel_raw or os.path.isabs(rel_raw) or ".." in Path(rel_raw).parts:
            msg = f"{key}: unsafe relative path rejected: {rel_raw!r}"
            all_failures.append(msg)
            results[key] = {"status": "FAIL", "failures": [msg]}
            continue

        try:
            expected_sha = _require_hex_sha256(entry.get("sha256"), key)
        except AuditError as exc:
            msg = str(exc)
            all_failures.append(msg)
            results[key] = {"status": "FAIL", "failures": [msg]}
            continue

        art_path = base_dir / rel_raw
        art_failures: List[str] = []
        actual_sha: Optional[str] = None
        try:
            _assert_no_symlink_components(art_path, base_dir, key)
            art_bytes, actual_sha = _read_regular_file_and_sha256(art_path, key)
            if actual_sha != expected_sha:
                art_failures.append(
                    f"{key}: sha256 mismatch (expected {expected_sha}, got {actual_sha})"
                )
            else:
                payload = _parse_strict_json_bytes(art_bytes, key)
                art_failures.extend(_evaluate_artifact_payload(key, payload))
        except AuditError as exc:
            art_failures.append(str(exc))

        status = "PASS" if not art_failures else "FAIL"
        all_failures.extend(art_failures)
        results[key] = {
            "path": rel_raw,
            "expected_sha256": expected_sha,
            "actual_sha256": actual_sha,
            "status": status,
            "failures": art_failures,
        }

    verdict = "GO" if not all_failures else "NO-GO"
    return {
        "schema_version": SCHEMA_VERSION,
        "release_id": release_id,
        "manifest_sha256": manifest_sha,
        "verdict": verdict,
        "passed_count": sum(1 for r in results.values() if r["status"] == "PASS"),
        "total_count": len(REQUIRED_ARTIFACTS),
        "failures": all_failures,
        "artifacts": results,
    }


def _md_ascii_cell(text: str) -> str:
    cleaned = text.replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    return cleaned.encode("ascii", errors="replace").decode("ascii")


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Render deterministic ASCII Markdown acceptance report."""
    rel_id = _md_ascii_cell(str(report["release_id"]))
    lines = [
        f"# 300K Stage 2/3 Release Acceptance Audit ({rel_id})",
        "",
        f"- **Verdict:** `{report['verdict']}`",
        f"- **Checks Passed:** `{report['passed_count']}/{report['total_count']}`",
        f"- **Manifest SHA-256:** `{report['manifest_sha256']}`",
        "",
        "## Artifact Verification Table",
        "",
        "| Artifact | Status | Path | SHA-256 (prefix) | Notes |",
        "|---|---|---|---|---|",
    ]
    for key in REQUIRED_ARTIFACTS:
        item = report["artifacts"][key]
        path_s = _md_ascii_cell(str(item.get("path", "-")))
        sha_s = _md_ascii_cell(str(item.get("actual_sha256") or "-")[:16])
        notes = _md_ascii_cell("; ".join(item.get("failures", [])) if item.get("failures") else "OK")
        lines.append(f"| `{key}` | `{item['status']}` | `{path_s}` | `{sha_s}` | {notes} |")
    if report["failures"]:
        lines.extend(["", "## Blocking Failures", ""])
        for f in report["failures"]:
            lines.append(f"- {_md_ascii_cell(str(f))}")
    lines.append("")
    return "\n".join(lines)


def atomic_write_text_0644(out_path: Path, text: str, label: str) -> None:
    """Atomically write UTF-8 text with mode 0644 and BaseException cleanup of .tmp."""
    _assert_output_target_safe(out_path, label)
    tmp_path: Optional[Path] = None
    try:
        fd, raw_tmp = tempfile.mkstemp(
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            dir=str(out_path.parent),
        )
        tmp_path = Path(raw_tmp)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, out_path)
        tmp_path = None
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PR-W5-04: Fail-closed 300K Stage 2/3 release acceptance audit."
    )
    parser.add_argument("--manifest", required=True, help="Path to evidence manifest JSON.")
    parser.add_argument("--json-out", required=True, help="Output path for JSON GO/NO-GO report.")
    parser.add_argument("--md-out", required=True, help="Output path for Markdown GO/NO-GO report.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.manifest.strip() or not args.json_out.strip() or not args.md_out.strip():
        sys.stderr.write("error: empty CLI path argument rejected\n")
        return 2
    try:
        json_out = Path(args.json_out)
        md_out = Path(args.md_out)
        _assert_output_target_safe(json_out, "json_out")
        _assert_output_target_safe(md_out, "md_out")
        if os.path.abspath(str(json_out)) == os.path.abspath(str(md_out)) or (
            json_out.parent.resolve(strict=True) / json_out.name
            == md_out.parent.resolve(strict=True) / md_out.name
        ):
            raise AuditError("json_out and md_out must be distinct paths")
        report = run_acceptance_audit(Path(args.manifest))
        json_text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        md_text = render_markdown_report(report)
        atomic_write_text_0644(json_out, json_text, "json_out")
        atomic_write_text_0644(md_out, md_text, "md_out")
    except (AuditError, OSError) as exc:
        sys.stderr.write(f"NO-GO (audit error): {exc}\n")
        return 1
    return 0 if report["verdict"] == "GO" else 1


if __name__ == "__main__":
    sys.exit(main())
