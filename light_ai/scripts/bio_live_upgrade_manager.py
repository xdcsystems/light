#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Safe live-organism software upgrade manager without amnesia (Rules 1-4)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import secrets
import stat
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, TextIO, Tuple

SCHEMA_VERSION = 1
ALLOWED_PHASES = frozenset({"S0_PRE_NIGHT", "S6_POST_COMMIT", "S7_SELF_CHECK"})
REQUIRED_BUNDLE_ARTIFACTS = (
    "bion_a", "bion_b", "fpred_a", "fpred_b",
    "pair_manifest", "episodic_db", "knowledge_db", "config", "binary",
)
HEX_CHARS = frozenset("0123456789abcdefABCDEF")

MAX_EMMC_USED_PCT = 75.0
MAX_RT_P99_MS = 1.0
MAX_NAN_INF_COUNT = 0
MAX_ION_DRIFT_MAX = 1.0e-9
MAX_RAM_PEAK_MIB = 2867.0
REQUIRED_DA_STDP_GATE = 0
MAX_CRC32C_ERRORS = 0


def _is_bool(v: Any) -> bool:
    return isinstance(v, bool)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _finite(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    fv = float(v)
    return fv if math.isfinite(fv) else None


def _norm_sha256(v: Any) -> Optional[str]:
    if not isinstance(v, str) or len(v) != 64 or not all(c in HEX_CHARS for c in v):
        return None
    return v.lower()


def _reject_const(tok: str) -> Any:
    raise ValueError(f"Non-standard JSON constant: {tok}")


def _reject_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k}")
        out[k] = v
    return out


def parse_strict_json(raw: bytes) -> Dict[str, Any]:
    obj = json.loads(raw.decode("utf-8"), parse_constant=_reject_const, object_pairs_hook=_reject_dups)
    if not isinstance(obj, dict):
        raise ValueError("Top-level JSON must be an object")
    return obj


def read_regular_file_no_symlink(path: Path) -> bytes:
    try:
        lst = os.lstat(str(path))
    except OSError as exc:
        raise ValueError(f"Cannot lstat input: {path}") from exc
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
        raise ValueError(f"Input must be a regular non-symlink file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(str(path), flags)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Opened input fd is not a regular file: {path}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return fh.read()
    finally:
        if fd >= 0:
            os.close(fd)


def assert_output_target_safe(out_path: Path) -> None:
    parent = out_path.parent
    try:
        pst = os.lstat(str(parent))
    except OSError as exc:
        raise ValueError(f"Output parent missing: {parent}") from exc
    if stat.S_ISLNK(pst.st_mode) or not stat.S_ISDIR(pst.st_mode):
        raise ValueError(f"Output parent must be a real directory: {parent}")
    try:
        ost = os.lstat(str(out_path))
    except FileNotFoundError:
        return
    except OSError as exc:
        raise ValueError(f"Cannot lstat output: {out_path}") from exc
    if stat.S_ISLNK(ost.st_mode) or not stat.S_ISREG(ost.st_mode):
        raise ValueError(f"Output target must not be a symlink or special file: {out_path}")


def atomic_write_json_0644(out_path: Path, payload: Dict[str, Any]) -> None:
    assert_output_target_safe(out_path)
    data = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    tmp_path: Optional[Path] = None
    fd = -1
    for _ in range(16):
        cand = out_path.parent / f".{out_path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
        try:
            fd = os.open(str(cand), flags, 0o644)
            tmp_path = cand
            break
        except FileExistsError:
            continue
    if fd < 0 or tmp_path is None:
        raise OSError(f"Cannot create unique temp file in {out_path.parent}")
    try:
        os.fchmod(fd, 0o644)
        view = memoryview(data)
        pos = 0
        while pos < len(data):
            n = os.write(fd, view[pos:])
            if n <= 0:
                raise OSError("Short write on temp JSON")
            pos += n
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(str(tmp_path), str(out_path))
        tmp_path = None
        dfd = os.open(str(out_path.parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        if fd >= 0:
            os.close(fd)
        if tmp_path is not None:
            try:
                os.unlink(str(tmp_path))
            except OSError:
                pass


def _parse_id(obj: Any, lbl: str, codes: List[str], errs: List[str]) -> Optional[Dict[str, Any]]:
    if not isinstance(obj, dict):
        codes.append("INVALID_IDENTITY_SCHEMA")
        errs.append(f"rule1.{lbl}: object required")
        return None
    bg, fg = obj.get("bion_gen_id"), obj.get("fpred_gen_id")
    bsha, csha = _norm_sha256(obj.get("binary_sha256")), _norm_sha256(obj.get("config_sha256"))
    ok = True
    if not _is_int(bg) or bg < 0:
        ok = False
        codes.append("INVALID_IDENTITY_SCHEMA")
        errs.append(f"rule1.{lbl}.bion_gen_id: non-negative int required")
    if not _is_int(fg) or fg < 0:
        ok = False
        codes.append("INVALID_IDENTITY_SCHEMA")
        errs.append(f"rule1.{lbl}.fpred_gen_id: non-negative int required")
    if bsha is None:
        ok = False
        codes.append("INVALID_SHA256")
        errs.append(f"rule1.{lbl}.binary_sha256: invalid SHA-256")
    if csha is None:
        ok = False
        codes.append("INVALID_SHA256")
        errs.append(f"rule1.{lbl}.config_sha256: invalid SHA-256")
    if not ok:
        return None
    return {"bion_gen_id": bg, "fpred_gen_id": fg, "binary_sha256": bsha, "config_sha256": csha}


def _eval_rule1(r1: Any) -> Tuple[bool, List[str], List[str], Dict[str, Any]]:
    codes: List[str] = []
    errs: List[str] = []
    if not isinstance(r1, dict):
        return False, ["INVALID_RULE1_SCHEMA"], ["rule1: object required"], {}
    phase = r1.get("phase")
    if not isinstance(phase, str) or phase not in ALLOWED_PHASES:
        codes.append("INVALID_MUTATION_PHASE")
        errs.append(f"rule1.phase: {phase!r} disallowed")
    cur = _parse_id(r1.get("current"), "current", codes, errs)
    tgt = _parse_id(r1.get("target"), "target", codes, errs)
    ch_bin = ch_cfg = False
    if cur is not None and tgt is not None:
        ch_bin = tgt["binary_sha256"] != cur["binary_sha256"]
        ch_cfg = tgt["config_sha256"] != cur["config_sha256"]
        if ch_bin and ch_cfg:
            codes.append("ONE_CHANGE_PER_NIGHT_VIOLATION")
            errs.append("rule1: binary_sha256 and config_sha256 changed simultaneously")
        if not ch_bin and not ch_cfg:
            codes.append("NO_CHANGE_REQUESTED")
            errs.append("rule1: neither binary_sha256 nor config_sha256 changed")
    info = {
        "phase": phase if isinstance(phase, str) else None,
        "current": cur, "target": tgt, "changed_binary": ch_bin, "changed_config": ch_cfg,
    }
    return len(errs) == 0, codes, errs, info


def _eval_rule2(r2: Any) -> Tuple[bool, List[str], List[str], Dict[str, Any]]:
    codes: List[str] = []
    errs: List[str] = []
    if not isinstance(r2, dict):
        return False, ["INVALID_RULE2_SCHEMA"], ["rule2: object required"], {}
    arts = r2.get("artifacts")
    ok_arts = 0
    if not isinstance(arts, dict):
        codes.append("INVALID_BUNDLE_ARTIFACTS")
        errs.append("rule2.artifacts: object required")
    else:
        for name in REQUIRED_BUNDLE_ARTIFACTS:
            if _norm_sha256(arts.get(name)) is None:
                codes.append("INVALID_BUNDLE_SHA256")
                errs.append(f"rule2.artifacts.{name}: missing/invalid SHA-256")
            else:
                ok_arts += 1
    ver = r2.get("backup_restore_shadow_verified")
    if not _is_bool(ver) or ver is not True:
        codes.append("BACKUP_RESTORE_UNVERIFIED")
        errs.append("rule2.backup_restore_shadow_verified: strict bool True required")
    emmc = _finite(r2.get("emmc_used_pct"))
    if emmc is None or emmc < 0.0 or emmc > MAX_EMMC_USED_PCT:
        codes.append("EMMC_SPACE_EXCEEDED")
        errs.append(f"rule2.emmc_used_pct: must be finite in [0.0, {MAX_EMMC_USED_PCT}]")
    info = {
        "artifacts_verified": ok_arts,
        "artifacts_required": len(REQUIRED_BUNDLE_ARTIFACTS),
        "backup_restore_shadow_verified": ver is True if _is_bool(ver) else False,
        "emmc_used_pct": emmc,
    }
    return len(errs) == 0, codes, errs, info


def _eval_rule3(r3: Any) -> Tuple[bool, List[str], List[str], Dict[str, Any]]:
    codes: List[str] = []
    errs: List[str] = []
    if not isinstance(r3, dict):
        return False, ["INVALID_RULE3_SCHEMA"], ["rule3: object required"], {}
    da = r3.get("da_stdp_gate")
    if not _is_int(da) or da != REQUIRED_DA_STDP_GATE:
        codes.append("DA_STDP_GATE_NONZERO")
        errs.append("rule3.da_stdp_gate: strict int 0 required")
    wm = r3.get("weight_sha256_match")
    if not _is_bool(wm) or wm is not True:
        codes.append("WEIGHT_SHA256_MISMATCH")
        errs.append("rule3.weight_sha256_match: strict bool True required")
    rt = _finite(r3.get("rt_p99_ms"))
    if rt is None or rt < 0.0 or rt > MAX_RT_P99_MS:
        codes.append("RT_P99_EXCEEDED")
        errs.append(f"rule3.rt_p99_ms: finite in [0.0, {MAX_RT_P99_MS}] required")
    ni = r3.get("nan_inf_count")
    if not _is_int(ni) or ni != MAX_NAN_INF_COUNT:
        codes.append("NAN_INF_DETECTED")
        errs.append("rule3.nan_inf_count: strict int 0 required")
    ion = _finite(r3.get("ion_drift_max"))
    if ion is None or ion < 0.0 or ion > MAX_ION_DRIFT_MAX:
        codes.append("ION_DRIFT_EXCEEDED")
        errs.append(f"rule3.ion_drift_max: finite in [0.0, {MAX_ION_DRIFT_MAX}] required")
    ram = _finite(r3.get("ram_peak_mib"))
    if ram is None or ram <= 0.0 or ram > MAX_RAM_PEAK_MIB:
        codes.append("RAM_BUDGET_EXCEEDED")
        errs.append(f"rule3.ram_peak_mib: finite in (0.0, {MAX_RAM_PEAK_MIB}] required")
    bp = r3.get("behavioral_probes_passed")
    if not _is_bool(bp) or bp is not True:
        codes.append("BEHAVIORAL_PROBES_FAILED")
        errs.append("rule3.behavioral_probes_passed: strict bool True required")
    info = {
        "da_stdp_gate": da if _is_int(da) else None,
        "weight_sha256_match": wm is True if _is_bool(wm) else False,
        "rt_p99_ms": rt,
        "nan_inf_count": ni if _is_int(ni) else None,
        "ion_drift_max": ion,
        "ram_peak_mib": ram,
        "behavioral_probes_passed": bp is True if _is_bool(bp) else False,
    }
    return len(errs) == 0, codes, errs, info


def evaluate_pre_upgrade(payload: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
    codes: List[str] = []
    errs: List[str] = []
    sv = payload.get("schema_version", SCHEMA_VERSION)
    if not _is_int(sv) or sv != SCHEMA_VERSION:
        codes.append("INVALID_SCHEMA_VERSION")
        errs.append(f"schema_version: strict int {SCHEMA_VERSION} required")
    ok1, c1, e1, i1 = _eval_rule1(payload.get("rule1"))
    ok2, c2, e2, i2 = _eval_rule2(payload.get("rule2"))
    ok3, c3, e3, i3 = _eval_rule3(payload.get("rule3"))
    codes.extend(c1 + c2 + c3)
    errs.extend(e1 + e2 + e3)
    passed = (len(errs) == 0) and ok1 and ok2 and ok3
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "pre-upgrade",
        "dry_run": dry_run,
        "verdict": "GO" if passed else "NO_GO",
        "reason_codes": sorted(set(codes)),
        "failures": errs,
        "identity": i1,
        "checks": {
            "rule1": {"passed": ok1, **i1},
            "rule2": {"passed": ok2, **i2},
            "rule3": {"passed": ok3, **i3},
        },
    }


def evaluate_post_upgrade_watchdog(payload: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
    codes: List[str] = []
    errs: List[str] = []
    sv = payload.get("schema_version", SCHEMA_VERSION)
    if not _is_int(sv) or sv != SCHEMA_VERSION:
        codes.append("INVALID_SCHEMA_VERSION")
        errs.append(f"schema_version: strict int {SCHEMA_VERSION} required")
    max_drop = _finite(payload.get("max_retention_drop_pp"))
    if max_drop is None or max_drop < 0.0 or max_drop > 100.0:
        codes.append("INVALID_MAX_RETENTION_DROP")
        errs.append("max_retention_drop_pp: finite in [0.0, 100.0] required")
    ret_drop = _finite(payload.get("retention_drop_pp"))
    if ret_drop is None or ret_drop < -100.0 or ret_drop > 100.0:
        codes.append("INVALID_RETENTION_DROP")
        errs.append("retention_drop_pp: finite in [-100.0, 100.0] required")
    elif max_drop is not None and ret_drop > max_drop:
        codes.append("RETENTION_DROP_EXCEEDED")
        errs.append(f"retention_drop_pp ({ret_drop}) > max ({max_drop})")
    crc = payload.get("crc32c_errors")
    if not _is_int(crc) or crc != MAX_CRC32C_ERRORS:
        codes.append("CRC32C_ERROR_DETECTED")
        errs.append("crc32c_errors: strict int 0 required")
    wn = payload.get("weight_norm_jump_ok")
    if not _is_bool(wn) or wn is not True:
        codes.append("WEIGHT_NORM_JUMP")
        errs.append("weight_norm_jump_ok: strict bool True required")
    pr = payload.get("probe_regress")
    if not _is_bool(pr) or pr is not False:
        codes.append("PROBE_REGRESSION")
        errs.append("probe_regress: strict bool False required")
    passed = len(errs) == 0
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "post-upgrade-watchdog",
        "dry_run": dry_run,
        "verdict": "PROMOTE_KEEP" if passed else "AUTO_ROLLBACK_TO_BUNDLE",
        "reason_codes": sorted(set(codes)),
        "failures": errs,
        "checks": {
            "rule4": {
                "passed": passed,
                "retention_drop_pp": ret_drop,
                "max_retention_drop_pp": max_drop,
                "crc32c_errors": crc if _is_int(crc) else None,
                "weight_norm_jump_ok": wn is True if _is_bool(wn) else False,
                "probe_regress": pr if _is_bool(pr) else None,
            }
        },
    }


@dataclass(frozen=True)
class ManagerDeps:
    read_bytes_fn: Callable[[Path], bytes] = read_regular_file_no_symlink
    write_json_fn: Callable[[Path, Dict[str, Any]], None] = atomic_write_json_0644
    check_output_fn: Callable[[Path], None] = assert_output_target_safe
    stdout: TextIO = sys.stdout
    stderr: TextIO = sys.stderr


def run_upgrade_manager(
    mode: str,
    input_path: Path,
    output_path: Optional[Path],
    dry_run: bool = False,
    deps: Optional[ManagerDeps] = None,
) -> Tuple[int, Optional[Dict[str, Any]]]:
    active = deps if deps is not None else ManagerDeps()
    if output_path is None and not dry_run:
        active.stderr.write("error: --output required unless --dry-run\n")
        return 2, None
    try:
        if output_path is not None:
            active.check_output_fn(output_path)
        payload = parse_strict_json(active.read_bytes_fn(input_path))
        if mode == "pre-upgrade":
            report = evaluate_pre_upgrade(payload, dry_run=dry_run)
            ok = report["verdict"] == "GO"
        elif mode == "post-upgrade-watchdog":
            report = evaluate_post_upgrade_watchdog(payload, dry_run=dry_run)
            ok = report["verdict"] == "PROMOTE_KEEP"
        else:
            active.stderr.write(f"error: unsupported mode {mode!r}\n")
            return 2, None
        if not dry_run and output_path is not None:
            active.write_json_fn(output_path, report)
        active.stdout.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return (0 if ok else 1), report
    except (ValueError, OSError, UnicodeDecodeError) as exc:
        active.stderr.write(f"error: {exc}\n")
        return 1, None


def main(argv: Optional[Sequence[str]] = None, deps: Optional[ManagerDeps] = None) -> int:
    parser = argparse.ArgumentParser(description="Live-organism zero-amnesia upgrade manager (Rules 1-4).")
    parser.add_argument("--mode", required=True, choices=("pre-upgrade", "post-upgrade-watchdog"))
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    err = deps.stderr if deps is not None else sys.stderr
    if not str(args.input).strip() or (args.output is not None and not str(args.output).strip()):
        err.write("error: empty path argument\n")
        return 2
    out_path = Path(args.output) if args.output is not None else None
    code, _ = run_upgrade_manager(args.mode, Path(args.input), out_path, bool(args.dry_run), deps=deps)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
