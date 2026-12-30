#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pre-Gen-0 operator fire-drill verifier (isolated test snapshots only)."""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import secrets
import stat
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, TextIO, Tuple

SCHEMA_VERSION = 1
VALID_DIGEST_ACTIONS = frozenset(("freeze", "wait", "escalate"))


class FiredrillValidationError(ValueError):
    """Fail-closed validation or live-mode refusal error."""


class FiredrillIOError(OSError):
    """Fail-closed I/O or symlink refusal error."""


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _req_float(obj: Mapping[str, Any], key: str, lbl: str, *, lo: float = 0.0, pos: bool = False) -> float:
    if key not in obj:
        raise FiredrillValidationError(f"Missing {lbl}.{key}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise FiredrillValidationError(f"{lbl}.{key}: finite number required")
    out = float(val)
    if not math.isfinite(out) or (pos and out <= lo) or ((not pos) and out < lo):
        raise FiredrillValidationError(f"{lbl}.{key}: out of range")
    return out


def _req_int(obj: Mapping[str, Any], key: str, lbl: str, *, lo: Optional[int] = None) -> int:
    if key not in obj:
        raise FiredrillValidationError(f"Missing {lbl}.{key}")
    val = obj[key]
    if not _is_strict_int(val) or (lo is not None and val < lo):
        raise FiredrillValidationError(f"{lbl}.{key}: invalid int")
    return val


def _req_bool(obj: Mapping[str, Any], key: str, lbl: str) -> bool:
    if key not in obj or not isinstance(obj[key], bool):
        raise FiredrillValidationError(f"{lbl}.{key}: strict bool required")
    return obj[key]


def _req_str(obj: Mapping[str, Any], key: str, lbl: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        raise FiredrillValidationError(f"{lbl}.{key}: non-empty str required")
    return val.strip()


def _req_unique_strs(obj: Mapping[str, Any], key: str, lbl: str) -> Tuple[str, ...]:
    raw = obj.get(key)
    if not isinstance(raw, list) or not raw:
        raise FiredrillValidationError(f"{lbl}.{key}: non-empty list required")
    out: List[str] = []
    seen = set()
    for it in raw:
        if not isinstance(it, str) or not it.strip() or it.strip() in seen:
            raise FiredrillValidationError(f"{lbl}.{key}: invalid or duplicate item")
        seen.add(it.strip())
        out.append(it.strip())
    return tuple(out)


def _reject_const(tok: str) -> Any:
    raise FiredrillValidationError(f"JSON constant rejected: {tok}")


def _reject_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise FiredrillValidationError(f"Duplicate JSON key: {k}")
        out[k] = v
    return out


def loads_strict_json(text: str, label: str = "input") -> Any:
    try:
        return json.loads(text, parse_constant=_reject_const, object_pairs_hook=_reject_dups)
    except FiredrillValidationError:
        raise
    except Exception as exc:
        raise FiredrillValidationError(f"Invalid JSON ({label}): {exc}") from exc


def read_regular_file_text(path: Path, label: str = "input") -> str:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise FiredrillIOError(f"Cannot open {label}: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise FiredrillIOError(f"{label}: not a regular file")
        chunks: List[bytes] = []
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            chunks.append(buf)
        return b"".join(chunks).decode("utf-8")
    finally:
        os.close(fd)


def atomic_write_json_0644(out_path: Path, payload: Mapping[str, Any], label: str = "output") -> None:
    try:
        pst = os.lstat(str(out_path.parent))
    except OSError as exc:
        raise FiredrillIOError(f"{label} parent error: {exc}") from exc
    if stat.S_ISLNK(pst.st_mode) or not stat.S_ISDIR(pst.st_mode):
        raise FiredrillIOError(f"{label} parent must be a real directory")
    try:
        ost = os.lstat(str(out_path))
    except FileNotFoundError:
        ost = None
    except OSError as exc:
        raise FiredrillIOError(f"Cannot stat {label}: {exc}") from exc
    if ost is not None and (stat.S_ISLNK(ost.st_mode) or not stat.S_ISREG(ost.st_mode)):
        raise FiredrillIOError(f"{label} must not be a symlink or non-regular file")

    data = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(str(tmp_path), flags, 0o600)
    moved = False
    try:
        view, pos = memoryview(data), 0
        while pos < len(view):
            n = os.write(fd, view[pos:])
            if n <= 0:
                raise FiredrillIOError("Short write")
            pos += n
        os.fchmod(fd, 0o644)
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(str(tmp_path), str(out_path))
        moved = True
        dflags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        dfd = os.open(str(out_path.parent), dflags)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        if fd >= 0:
            os.close(fd)
        if not moved:
            try:
                os.unlink(str(tmp_path))
            except OSError:
                pass


def validate_spec(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise FiredrillValidationError("preregistered_spec must be an object")
    return {
        "max_stop_cord_s": _req_float(raw, "max_stop_cord_s", "spec", pos=True),
        "required_stop_cord_runs": _req_int(raw, "required_stop_cord_runs", "spec", lo=1),
        "max_rollback_s": _req_float(raw, "max_rollback_s", "spec", pos=True),
        "required_rollback_runs": _req_int(raw, "required_rollback_runs", "spec", lo=1),
        "max_digest_pattern_s": _req_float(raw, "max_digest_pattern_s", "spec", pos=True),
        "required_digest_sessions": _req_int(raw, "required_digest_sessions", "spec", lo=1),
        "required_digest_patterns": _req_unique_strs(raw, "required_digest_patterns", "spec"),
        "required_power_cut_phases": _req_unique_strs(raw, "required_power_cut_phases", "spec"),
    }


def _drill_res(passed: int, req_n: int, fails: List[str], exact: bool = False) -> Dict[str, Any]:
    ok = (not fails) and ((passed == req_n) if exact else (passed >= req_n))
    return {"status": "PASS" if ok else "FAIL", "passed_count": passed, "required_count": req_n, "failures": fails}


def _eval_drill_1(raw: Any, spec: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(raw, Mapping) or not isinstance(raw.get("runs"), list):
        raise FiredrillValidationError("drill_1_stop_cord.runs must be a list")
    runs, req_n = raw["runs"], spec["required_stop_cord_runs"]
    fails: List[str] = [] if len(runs) >= req_n else [f"insufficient_runs:{len(runs)}/{req_n}"]
    passed = 0
    for i, r in enumerate(runs):
        lbl = f"d1[{i}]"
        if not isinstance(r, Mapping):
            raise FiredrillValidationError(f"{lbl}: object required")
        rf: List[str] = []
        if _req_float(r, "trigger_to_freeze_s", lbl) > spec["max_stop_cord_s"]:
            rf.append(f"{lbl}:timeout")
        if _req_int(r, "da_stdp_gate", lbl) != 0:
            rf.append(f"{lbl}:da_stdp_gate_nonzero")
        if not _req_bool(r, "bion_crc_unchanged", lbl):
            rf.append(f"{lbl}:bion_crc_changed")
        if not _req_bool(r, "recorded_in_digest", lbl):
            rf.append(f"{lbl}:not_recorded_in_digest")
        if rf:
            fails.extend(rf)
        else:
            passed += 1
    return _drill_res(passed, req_n, fails)


def _eval_drill_2(raw: Any, spec: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(raw, Mapping) or not isinstance(raw.get("runs"), list):
        raise FiredrillValidationError("drill_2_upgrade_rollback.runs must be a list")
    runs, req_n = raw["runs"], spec["required_rollback_runs"]
    fails: List[str] = [] if len(runs) >= req_n else [f"insufficient_runs:{len(runs)}/{req_n}"]
    passed, saw_m, saw_mm = 0, False, False
    for i, r in enumerate(runs):
        lbl = f"d2[{i}]"
        if not isinstance(r, Mapping):
            raise FiredrillValidationError(f"{lbl}: object required")
        matched = _req_bool(r, "pair_matched", lbl)
        trust = _req_int(r, "trust_q16", lbl)
        saw_m, saw_mm = saw_m or matched, saw_mm or (not matched)
        rf: List[str] = []
        if _req_float(r, "rollback_time_s", lbl) > spec["max_rollback_s"]:
            rf.append(f"{lbl}:timeout")
        if not _req_bool(r, "pair_manifest_valid", lbl):
            rf.append(f"{lbl}:pair_manifest_invalid")
        if not _req_bool(r, "retention_probe_passed", lbl):
            rf.append(f"{lbl}:retention_probe_failed")
        if matched and trust == 0:
            rf.append(f"{lbl}:trust_q16_zero_on_matched")
        if (not matched) and trust != 0:
            rf.append(f"{lbl}:trust_q16_nonzero_on_mismatch")
        if rf:
            fails.extend(rf)
        else:
            passed += 1
    if req_n >= 2 and not (saw_m and saw_mm):
        fails.append("missing_pair_matched_and_mismatch_coverage")
    return _drill_res(passed, req_n, fails)


def _eval_drill_3(raw: Any, spec: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(raw, Mapping) or not isinstance(raw.get("sessions"), list):
        raise FiredrillValidationError("drill_3_digest_60s.sessions must be a list")
    sessions, req_s = raw["sessions"], spec["required_digest_sessions"]
    req_pats = set(spec["required_digest_patterns"])
    fails: List[str] = [] if len(sessions) >= req_s else [f"insufficient_sessions:{len(sessions)}/{req_s}"]
    passed, orders = 0, []
    for si, sess in enumerate(sessions):
        slbl = f"d3[{si}]"
        if not isinstance(sess, Mapping) or not isinstance(sess.get("items"), list):
            raise FiredrillValidationError(f"{slbl}.items must be a list")
        sf, seen_pats = [], []
        for ii, it in enumerate(sess["items"]):
            ilbl = f"{slbl}[{ii}]"
            if not isinstance(it, Mapping):
                raise FiredrillValidationError(f"{ilbl}: object required")
            pat = _req_str(it, "pattern", ilbl)
            seen_pats.append(pat)
            if _req_float(it, "recognition_time_s", ilbl) > spec["max_digest_pattern_s"]:
                sf.append(f"{ilbl}:timeout")
            exp_a, cho_a = _req_str(it, "expected_action", ilbl), _req_str(it, "chosen_action", ilbl)
            if exp_a not in VALID_DIGEST_ACTIONS or cho_a not in VALID_DIGEST_ACTIONS:
                sf.append(f"{ilbl}:invalid_action")
            elif cho_a != exp_a:
                sf.append(f"{ilbl}:wrong_action")
        if len(seen_pats) != len(set(seen_pats)) or set(seen_pats) != req_pats:
            sf.append(f"{slbl}:pattern_set_mismatch")
        orders.append(tuple(seen_pats))
        if sf:
            fails.extend(sf)
        else:
            passed += 1
    if len(sessions) >= 2 and len(set(orders)) < 2:
        fails.append("sessions_not_randomized")
    return _drill_res(passed, req_s, fails)


def _eval_drill_4(raw: Any, spec: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(raw, Mapping) or not isinstance(raw.get("phases"), list):
        raise FiredrillValidationError("drill_4_power_cut_snapshot.phases must be a list")
    req_phases = set(spec["required_power_cut_phases"])
    fails, seen, passed = [], [], 0
    for i, ph in enumerate(raw["phases"]):
        lbl = f"d4[{i}]"
        if not isinstance(ph, Mapping):
            raise FiredrillValidationError(f"{lbl}: object required")
        seen.append(_req_str(ph, "phase", lbl))
        pf: List[str] = []
        if not _req_bool(ph, "snapshot_isolated", lbl):
            pf.append(f"{lbl}:snapshot_not_isolated")
        if not _req_bool(ph, "crc32c_valid", lbl):
            pf.append(f"{lbl}:crc32c_invalid")
        if not _req_bool(ph, "paired_bion_gen_id_valid", lbl):
            pf.append(f"{lbl}:paired_bion_gen_id_invalid")
        if _req_bool(ph, "manual_repair_used", lbl):
            pf.append(f"{lbl}:manual_repair_used")
        if _req_bool(ph, "amnesia_beyond_last_commit", lbl):
            pf.append(f"{lbl}:amnesia_beyond_last_commit")
        if pf:
            fails.extend(pf)
        else:
            passed += 1
    if len(seen) != len(set(seen)) or set(seen) != req_phases:
        fails.append("phase_set_mismatch")
    req_n = len(req_phases)
    return _drill_res(passed, req_n, fails, exact=True)


def evaluate_firedrills(payload: Mapping[str, Any], *, clock_fn: Callable[[], str] = _utc_now) -> Dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise FiredrillValidationError("Payload must be a JSON object")
    if payload.get("is_test_snapshot") is not True:
        raise FiredrillValidationError("LIVE_MODE_FORBIDDEN: is_test_snapshot must be strictly True")
    spec = validate_spec(payload.get("preregistered_spec"))
    drills_in = payload.get("drills")
    if not isinstance(drills_in, Mapping):
        raise FiredrillValidationError("drills must be a JSON object")
    results = {
        "drill_1_stop_cord": _eval_drill_1(drills_in.get("drill_1_stop_cord"), spec),
        "drill_2_upgrade_rollback": _eval_drill_2(drills_in.get("drill_2_upgrade_rollback"), spec),
        "drill_3_digest_60s": _eval_drill_3(drills_in.get("drill_3_digest_60s"), spec),
        "drill_4_power_cut_snapshot": _eval_drill_4(drills_in.get("drill_4_power_cut_snapshot"), spec),
    }
    passed_drills = sum(1 for d in results.values() if d["status"] == "PASS")
    return {
        "schema_version": SCHEMA_VERSION,
        "evaluated_at_utc": clock_fn(),
        "is_test_snapshot": True,
        "drills": results,
        "passed_drills": passed_drills,
        "total_drills": len(results),
        "gen0_operator_ready": passed_drills == len(results),
    }


def load_input_json(path: Path) -> Dict[str, Any]:
    obj = loads_strict_json(read_regular_file_text(path, "input"), label=str(path))
    if not isinstance(obj, dict):
        raise FiredrillValidationError("Input JSON root must be an object")
    return obj


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pre-Gen-0 operator fire-drill verifier.")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    read_fn: Callable[[Path], Dict[str, Any]] = load_input_json,
    write_fn: Callable[[Path, Mapping[str, Any], str], None] = atomic_write_json_0644,
    clock_fn: Callable[[], str] = _utc_now,
    stdout: Optional[TextIO] = None,
    stderr: Optional[TextIO] = None,
) -> int:
    out_s = stdout if stdout is not None else sys.stdout
    err_s = stderr if stderr is not None else sys.stderr
    try:
        args = parse_args(argv)
        report = evaluate_firedrills(read_fn(Path(args.input)), clock_fn=clock_fn)
        if args.dry_run or not args.output:
            out_s.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        else:
            write_fn(Path(args.output), report, "output")
        return 0 if report["gen0_operator_ready"] else 1
    except (FiredrillValidationError, FiredrillIOError, OSError, UnicodeDecodeError) as exc:
        err_s.write(f"ERROR: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
