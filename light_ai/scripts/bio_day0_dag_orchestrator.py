#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Day-0 8-stage acceptance DAG validator and orchestrator (T1..T8) for CoolPi."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

EXIT_OK, EXIT_INTERNAL_ERROR, EXIT_USAGE_ERROR, EXIT_GATE_FAIL = 0, 1, 2, 3
SCHEMA_VERSION = "day0_dag_orchestrator_v1"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
VALID_INPUT_STATUSES = frozenset({"PASS", "FAIL", "PENDING"})
VALID_EFFECTIVE_STATUSES = VALID_INPUT_STATUSES | frozenset({"BLOCKED"})
VALID_STATUSES = VALID_EFFECTIVE_STATUSES


class DagValidationError(ValueError):
    """Malformed input, non-finite JSON, symlink refusal, or schema error."""


@dataclass(frozen=True)
class StageSpec:
    stage_id: str
    title: str
    deps: Tuple[str, ...]
    stop_blocks: Tuple[str, ...]


STAGE_SPECS: Tuple[StageSpec, ...] = (
    StageSpec("T1", "300K .bion streaming + cgroup <= 1000 MiB (397/413)", (), ("T2", "T3", "T4", "T5", "T6", "T7", "T8")),
    StageSpec("T2", "Mali --diag-mali-repeat-det (K-52, ~2-5 min)", ("T1",), ("PLASTICITY_ON", "T3", "T4", "T5", "T7", "T8")),
    StageSpec("T3", "1h burn-in (NPU CORE_2 + Vocos + Mali 300K + RT + thermal, K-53)", ("T1", "T2"), ("T4", "T5", "T7", "T8")),
    StageSpec("T4", "6h rehearsal (394/405)", ("T3",), ("T5", "T8")),
    StageSpec("T5", "3-cycle consolidation A->N1->B->N2->C->N3 (K-59)", ("T4",), ("T8",)),
    StageSpec("T6", "4 operator fire-drills (K-59, is_test_snapshot=True, non-RT)", ("T1",), ("T8",)),
    StageSpec("T7", "live captures C2/B/D (quiet window, validator + manifest SHA-256 + Neon consent)", ("T3",), ("T8",)),
    StageSpec("T8", "Day-0 LRR (K-56)", ("T1", "T2", "T3", "T4", "T5", "T6", "T7"), ("DAY0_GO",)),
)
STAGE_IDS: Tuple[str, ...] = tuple(s.stage_id for s in STAGE_SPECS)


def _reject_const(tok: str) -> Any:
    raise DagValidationError(f"non-finite JSON constant: {tok}")


def _reject_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise DagValidationError(f"duplicate JSON key: {k}")
        out[k] = v
    return out


def _assert_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite(v, f"{path}[{i}]")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise DagValidationError(f"non-finite float at {path}")


def loads_strict_json(text: str) -> Dict[str, Any]:
    try:
        data = json.loads(text, parse_constant=_reject_const, object_pairs_hook=_reject_dups)
    except DagValidationError:
        raise
    except Exception as exc:
        raise DagValidationError(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise DagValidationError("top-level JSON must be an object")
    _assert_finite(data)
    return data


def _req_bool(val: Any, path: str) -> bool:
    if not isinstance(val, bool):
        raise DagValidationError(f"{path} must be strict bool")
    return val


def _req_num(val: Any, path: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise DagValidationError(f"{path} must be finite number (not bool)")
    return float(val)


def _is_sha256(val: Any) -> bool:
    return isinstance(val, str) and bool(SHA256_RE.match(val))


def _valid_input_shas(val: Any) -> bool:
    if isinstance(val, str):
        return _is_sha256(val)
    if isinstance(val, list):
        return bool(val) and all(_is_sha256(x) for x in val)
    if isinstance(val, dict):
        return bool(val) and all(isinstance(k, str) and k and _is_sha256(v) for k, v in val.items())
    return False


def _parse_utc(val: Any, path: str) -> datetime:
    if not isinstance(val, str) or not val:
        raise DagValidationError(f"{path} must be UTC ISO-8601 string")
    raw = val[:-1] + "+00:00" if val.endswith("Z") else val
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise DagValidationError(f"{path} invalid ISO-8601: {val}") from exc
    if dt.tzinfo is None or dt.utcoffset() != timedelta(0):
        raise DagValidationError(f"{path} must be UTC (Z or +00:00): {val}")
    return dt.astimezone(timezone.utc)


def _read_regular_bytes(path: Path) -> bytes:
    if path.is_symlink() or path.parent.is_symlink():
        raise DagValidationError(f"symlink refused: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise DagValidationError(f"cannot open {path}: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise DagValidationError(f"not a regular file: {path}")
        chunks: List[bytes] = []
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                return b"".join(chunks)
            chunks.append(buf)
    finally:
        os.close(fd)


def atomic_write_text_0644(dest: Path, text: str) -> None:
    parent = dest.parent
    try:
        pst = os.lstat(parent)
    except OSError as exc:
        raise DagValidationError(f"output parent unavailable {parent}: {exc}") from exc
    if stat.S_ISLNK(pst.st_mode) or not stat.S_ISDIR(pst.st_mode):
        raise DagValidationError(f"output parent must be real dir: {parent}")
    try:
        dst_st = os.lstat(dest)
        if stat.S_ISLNK(dst_st.st_mode) or not stat.S_ISREG(dst_st.st_mode):
            raise DagValidationError(f"output must not be symlink/non-regular: {dest}")
    except FileNotFoundError:
        pass
    data = text.encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd, tmp = -1, None
    for _ in range(16):
        cand = parent / f".{dest.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
        try:
            fd, tmp = os.open(str(cand), flags, 0o600), cand
            break
        except FileExistsError:
            continue
    if fd < 0 or tmp is None:
        raise OSError(f"failed to create temp file in {parent}")
    try:
        mv, off = memoryview(data), 0
        while off < len(data):
            off += os.write(fd, mv[off:])
        os.fchmod(fd, 0o644)
        os.fsync(fd)
    except Exception:
        os.close(fd)
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.close(fd)
    try:
        os.replace(str(tmp), str(dest))
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    dfd = os.open(
        str(parent),
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
    )
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def _eval_subcriteria(sid: str, raw_sub: Any, errors: List[str]) -> Optional[str]:
    if raw_sub is None:
        return None
    if not isinstance(raw_sub, list):
        raise DagValidationError(f"stages.{sid}.subcriteria must be list")
    if not raw_sub:
        return None
    worst = "PASS"
    for i, item in enumerate(raw_sub):
        if not isinstance(item, dict):
            raise DagValidationError(f"stages.{sid}.subcriteria[{i}] must be object")
        name, st = item.get("name"), item.get("status")
        if not isinstance(name, str) or not name.strip():
            raise DagValidationError(f"stages.{sid}.subcriteria[{i}].name invalid")
        if not isinstance(st, str) or st not in VALID_INPUT_STATUSES:
            raise DagValidationError(f"stages.{sid}.subcriteria[{i}].status invalid: {st}")
        for nf in ("value", "limit"):
            if nf in item and item[nf] is not None:
                _req_num(item[nf], f"stages.{sid}.subcriteria[{i}].{nf}")
        if st == "FAIL":
            worst = "FAIL"
            errors.append(f"SUBCRITERION_FAIL:{name}")
        elif st == "PENDING" and worst != "FAIL":
            worst = "PENDING"
            errors.append(f"SUBCRITERION_PENDING:{name}")
    return worst


def evaluate_day0_dag(payload: Dict[str, Any], *, clock_fn: Optional[Callable[[], str]] = None) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise DagValidationError("payload must be dict")
    _assert_finite(payload)
    default_host = payload.get("host", "coolpi")
    if not isinstance(default_host, str) or not default_host.strip():
        raise DagValidationError("top-level host must be non-empty string")
    stages_raw = payload.get("stages")
    if not isinstance(stages_raw, dict):
        raise DagValidationError("top-level 'stages' must be object")
    unknown = sorted(set(stages_raw.keys()) - set(STAGE_IDS))
    if unknown:
        raise DagValidationError(f"unknown stage IDs: {unknown}")

    results: Dict[str, Dict[str, Any]] = {}
    intervals: Dict[str, Tuple[datetime, datetime, str, bool, bool]] = {}
    durations_s: List[float] = []

    for spec in STAGE_SPECS:
        sid, errors = spec.stage_id, []
        rec = stages_raw.get(sid)
        if rec is None:
            results[sid] = {"title": spec.title, "deps": list(spec.deps), "raw_status": "FAIL",
                            "effective_status": "FAIL", "errors": ["MISSING_STAGE"]}
            continue
        if not isinstance(rec, dict):
            raise DagValidationError(f"stages.{sid} must be object")
        raw_st = rec.get("status")
        if not isinstance(raw_st, str) or raw_st not in VALID_INPUT_STATUSES:
            raise DagValidationError(f"stages.{sid}.status invalid: {raw_st}")
        host = rec.get("host", default_host)
        if not isinstance(host, str) or not host.strip():
            raise DagValidationError(f"stages.{sid}.host must be non-empty string")
        uses_rt = _req_bool(rec.get("uses_rt_channel"), f"stages.{sid}.uses_rt_channel")
        is_build = _req_bool(rec.get("is_build_job"), f"stages.{sid}.is_build_job")

        if rec.get("start_ts_utc") is not None or rec.get("end_ts_utc") is not None or raw_st == "PASS":
            if rec.get("start_ts_utc") is None or rec.get("end_ts_utc") is None:
                errors.append("MISSING_TIMESTAMPS")
            else:
                s_dt = _parse_utc(rec["start_ts_utc"], f"stages.{sid}.start_ts_utc")
                e_dt = _parse_utc(rec["end_ts_utc"], f"stages.{sid}.end_ts_utc")
                if e_dt <= s_dt:
                    errors.append("INVALID_INTERVAL_END_LE_START")
                else:
                    dur = (e_dt - s_dt).total_seconds()
                    if not math.isfinite(dur):
                        raise DagValidationError(f"stages.{sid} duration non-finite")
                    durations_s.append(dur)
                    intervals[sid] = (s_dt, e_dt, host.strip().lower(), uses_rt, is_build)

        if raw_st == "PASS":
            if not _is_sha256(rec.get("report_json_sha256")):
                errors.append("INVALID_OR_MISSING_REPORT_SHA256")
            if not _valid_input_shas(rec.get("input_artifacts_sha256")):
                errors.append("INVALID_OR_MISSING_INPUT_ARTIFACTS_SHA256")
            if not _is_sha256(rec.get("prereg_spec_sha256")):
                errors.append("INVALID_OR_MISSING_PREREG_SHA256")
        else:
            if rec.get("report_json_sha256") is not None and not _is_sha256(rec["report_json_sha256"]):
                errors.append("INVALID_REPORT_SHA256")
            if rec.get("prereg_spec_sha256") is not None and not _is_sha256(rec["prereg_spec_sha256"]):
                errors.append("INVALID_PREREG_SHA256")
            if rec.get("input_artifacts_sha256") is not None and not _valid_input_shas(rec["input_artifacts_sha256"]):
                errors.append("INVALID_INPUT_ARTIFACTS_SHA256")

        sub_w = _eval_subcriteria(sid, rec.get("subcriteria"), errors)
        comp_st = "FAIL" if sub_w == "FAIL" else ("PENDING" if sub_w == "PENDING" and raw_st == "PASS" else raw_st)

        if sid == "T6" and comp_st == "PASS":
            if rec.get("is_test_snapshot") is not True:
                errors.append("T6_REQUIRES_IS_TEST_SNAPSHOT_TRUE")
            if uses_rt:
                errors.append("T6_MUST_BE_NON_RT")

        if sid == "T7" and comp_st == "PASS":
            t7c = rec.get("t7_checks")
            if not isinstance(t7c, dict):
                errors.append("T7_MISSING_CHECKS")
            else:
                if t7c.get("quiet_window_verified") is not True:
                    errors.append("T7_QUIET_WINDOW_NOT_VERIFIED")
                if t7c.get("validator_status") != "PASS":
                    errors.append("T7_VALIDATOR_NOT_PASS")
                if not _is_sha256(t7c.get("manifest_sha256")):
                    errors.append("T7_INVALID_MANIFEST_SHA256")
                if t7c.get("neon_consent") is not True:
                    errors.append("T7_MISSING_NEON_CONSENT")

        if errors and comp_st == "PASS":
            comp_st = "FAIL"
        results[sid] = {
            "title": spec.title, "deps": list(spec.deps), "host": host.strip().lower(),
            "uses_rt_channel": uses_rt, "is_build_job": is_build,
            "raw_status": raw_st, "computed_status": comp_st, "effective_status": comp_st, "errors": errors,
        }

    violations: List[Dict[str, Any]] = []
    coolpi = sorted([(s, iv[0], iv[1], iv[3], iv[4]) for s, iv in intervals.items() if iv[2] == "coolpi"],
                    key=lambda x: (x[1], x[2], x[0]))
    for i, (sa, s_a, e_a, rt_a, bl_a) in enumerate(coolpi):
        for sb, s_b, e_b, rt_b, bl_b in coolpi[i + 1:]:
            if s_b >= e_a:
                break
            kind = "RT_CONFLICT" if ((rt_a and (bl_b or rt_b)) or (rt_b and (bl_a or rt_a))) else "HOST_OVERLAP"
            violations.append({
                "host": "coolpi", "stages": [sa, sb], "kind": kind,
                "overlap_start_utc": max(s_a, s_b).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "overlap_end_utc": min(e_a, e_b).strftime("%Y-%m-%dT%H:%M:%SZ"),
            })
            results[sa]["errors"].append(f"CONCURRENCY_VIOLATION:{sb}:{kind}")
            results[sb]["errors"].append(f"CONCURRENCY_VIOLATION:{sa}:{kind}")

    if "T7" in intervals:
        s7, e7 = intervals["T7"][0], intervals["T7"][1]
        for rts in ("T3", "T4"):
            if rts in intervals and s7 < intervals[rts][1] and intervals[rts][0] < e7:
                results["T7"]["errors"].append(f"T7_OVERLAPS_{rts}")
                if results["T7"]["effective_status"] == "PASS":
                    results["T7"]["effective_status"] = "FAIL"

    for spec in STAGE_SPECS:
        sid = spec.stage_id
        blk = [d for d in spec.deps if results[d]["effective_status"] != "PASS"]
        results[sid]["blocked_by"] = blk
        if blk:
            results[sid]["effective_status"] = "BLOCKED"

    plast_ok = (results["T1"]["effective_status"] == "PASS" and results["T2"]["effective_status"] == "PASS"
                and not violations)
    all_pass = all(results[s]["effective_status"] == "PASS" for s in STAGE_IDS)
    verdict = "CONCURRENCY_VIOLATION" if violations else ("DAY0_GO" if all_pass else "NO_GO")
    now_utc = clock_fn() if clock_fn is not None else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "schema_version": SCHEMA_VERSION, "generated_at_utc": now_utc, "verdict": verdict,
        "plasticity_on_allowed": plast_ok, "concurrency_violations": violations,
        "total_stage_duration_s": round(sum(durations_s), 3) if durations_s else 0.0,
        "max_stage_duration_s": round(max(durations_s), 3) if durations_s else 0.0,
        "stages": results,
    }


def run_cli(
    argv: Optional[Sequence[str]] = None,
    *,
    clock_fn: Optional[Callable[[], str]] = None,
    read_bytes_fn: Optional[Callable[[Path], bytes]] = None,
    write_fn: Optional[Callable[[Path, str], None]] = None,
) -> int:
    parser = argparse.ArgumentParser(description="Day-0 8-stage acceptance DAG orchestrator (T1..T8).")
    parser.add_argument("--input", required=True, help="Path to Day-0 DAG JSON manifest.")
    parser.add_argument("--out", default=None, help="Optional path for atomic 0644 JSON report.")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate DAG without writing files.")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE_ERROR
    reader = read_bytes_fn if read_bytes_fn is not None else _read_regular_bytes
    writer = write_fn if write_fn is not None else atomic_write_text_0644
    try:
        raw = reader(Path(args.input))
        rep = evaluate_day0_dag(loads_strict_json(raw.decode("utf-8")), clock_fn=clock_fn)
        rep["input_sha256"] = hashlib.sha256(raw).hexdigest()
        rep["dry_run"] = bool(args.dry_run)
        rendered = json.dumps(rep, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.out and not args.dry_run:
            writer(Path(args.out), rendered)
        sys.stdout.write(rendered)
    except DagValidationError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return EXIT_USAGE_ERROR
    except Exception as exc:
        sys.stderr.write(f"INTERNAL_ERROR: {exc}\n")
        return EXIT_INTERNAL_ERROR
    return EXIT_OK if rep["verdict"] == "DAY0_GO" else EXIT_GATE_FAIL


if __name__ == "__main__":
    raise SystemExit(run_cli())
