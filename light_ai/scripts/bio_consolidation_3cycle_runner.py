#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""3-cycle consolidation and interference evaluator (A -> N1 -> B -> N2 -> C -> N3)."""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import secrets
import stat
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, TextIO, Tuple

SCHEMA_VERSION = 1
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class ConsolidationValidationError(ValueError):
    """Fail-closed schema, threshold, or fairness validation error."""


class ConsolidationIOError(OSError):
    """Fail-closed I/O or symlink refusal error."""


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _req_float(obj: Mapping[str, Any], key: str, label: str, *, lo: Optional[float] = None, hi: Optional[float] = None) -> float:
    if key not in obj:
        raise ConsolidationValidationError(f"Missing required key: {label}.{key}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ConsolidationValidationError(f"{label}.{key} must be a finite number")
    out = float(val)
    if not math.isfinite(out):
        raise ConsolidationValidationError(f"{label}.{key} must be finite")
    if lo is not None and out < lo:
        raise ConsolidationValidationError(f"{label}.{key} must be >= {lo}")
    if hi is not None and out > hi:
        raise ConsolidationValidationError(f"{label}.{key} must be <= {hi}")
    return out


def _req_int(obj: Mapping[str, Any], key: str, label: str, *, lo: Optional[int] = None) -> int:
    if key not in obj:
        raise ConsolidationValidationError(f"Missing required key: {label}.{key}")
    val = obj[key]
    if not _is_strict_int(val):
        raise ConsolidationValidationError(f"{label}.{key} must be a strict int")
    if lo is not None and val < lo:
        raise ConsolidationValidationError(f"{label}.{key} must be >= {lo}")
    return val


def _req_str(obj: Mapping[str, Any], key: str, label: str) -> str:
    if key not in obj:
        raise ConsolidationValidationError(f"Missing required key: {label}.{key}")
    val = obj[key]
    if not isinstance(val, str) or not val.strip():
        raise ConsolidationValidationError(f"{label}.{key} must be a non-empty string")
    return val.strip()


def _req_sha256(obj: Mapping[str, Any], key: str, label: str) -> str:
    val = _req_str(obj, key, label)
    if not SHA256_RE.match(val):
        raise ConsolidationValidationError(f"{label}.{key} must be 64-char hex SHA-256")
    return val.lower()


def _reject_const(tok: str) -> Any:
    raise ConsolidationValidationError(f"Non-standard JSON constant rejected: {tok}")


def _reject_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ConsolidationValidationError(f"Duplicate JSON key rejected: {k}")
        out[k] = v
    return out


def loads_strict_json(text: str, label: str = "input") -> Any:
    try:
        return json.loads(text, parse_constant=_reject_const, object_pairs_hook=_reject_dups)
    except ConsolidationValidationError:
        raise
    except Exception as exc:
        raise ConsolidationValidationError(f"Invalid JSON in {label}: {exc}") from exc


def read_regular_file_text(path: Path, label: str = "input") -> str:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise ConsolidationIOError(f"Cannot open {label}: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ConsolidationIOError(f"{label} must be a regular file")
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
        raise ConsolidationIOError(f"{label} parent directory error: {exc}") from exc
    if stat.S_ISLNK(pst.st_mode) or not stat.S_ISDIR(pst.st_mode):
        raise ConsolidationIOError(f"{label} parent must be a real directory")
    try:
        ost = os.lstat(str(out_path))
    except FileNotFoundError:
        ost = None
    except OSError as exc:
        raise ConsolidationIOError(f"Cannot stat {label}: {exc}") from exc
    if ost is not None and (stat.S_ISLNK(ost.st_mode) or not stat.S_ISREG(ost.st_mode)):
        raise ConsolidationIOError(f"{label} must not be a symlink or non-regular file")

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
                raise ConsolidationIOError("Short write")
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
        raise ConsolidationValidationError("preregistered_spec must be a JSON object")
    return {
        "min_probes_per_lesson": _req_int(raw, "min_probes_per_lesson", "preregistered_spec", lo=1),
        "retention_band_drop_max": _req_float(raw, "retention_band_drop_max", "preregistered_spec", lo=0.0, hi=1.0),
        "acquisition_min_acc": _req_float(raw, "acquisition_min_acc", "preregistered_spec", lo=0.0, hi=1.0),
        "min_nonzero_ewc_delta_frac": _req_float(raw, "min_nonzero_ewc_delta_frac", "preregistered_spec", lo=0.0, hi=1.0),
        "ewc_lambda_label": _req_str(raw, "ewc_lambda_label", "preregistered_spec"),
    }


def validate_branch(raw: Any, label: str, min_probes: int) -> Dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ConsolidationValidationError(f"{label} must be a JSON object")
    probes = _req_int(raw, "probes_per_lesson", label, lo=1)
    if probes < min_probes:
        raise ConsolidationValidationError(f"{label}.probes_per_lesson ({probes}) < min_probes_per_lesson ({min_probes})")
    return {
        "rng_seed": _req_int(raw, "rng_seed", label),
        "episodes_sha256": _req_sha256(raw, "episodes_sha256", label),
        "probes_sha256": _req_sha256(raw, "probes_sha256", label),
        "probes_per_lesson": probes,
        "acc_a_after_n1": _req_float(raw, "acc_a_after_n1", label, lo=0.0, hi=1.0),
        "acc_a_after_n2": _req_float(raw, "acc_a_after_n2", label, lo=0.0, hi=1.0),
        "acc_a_after_n3": _req_float(raw, "acc_a_after_n3", label, lo=0.0, hi=1.0),
        "acc_b_after_n2": _req_float(raw, "acc_b_after_n2", label, lo=0.0, hi=1.0),
        "acc_b_after_n3": _req_float(raw, "acc_b_after_n3", label, lo=0.0, hi=1.0),
        "acc_c_after_n3": _req_float(raw, "acc_c_after_n3", label, lo=0.0, hi=1.0),
        "ewc_protected_nonzero_delta_frac": _req_float(raw, "ewc_protected_nonzero_delta_frac", label, lo=0.0, hi=1.0),
        "conflict_probe_margin_b_vs_a": _req_float(raw, "conflict_probe_margin_b_vs_a", label),
        "weight_norm_drift": _req_float(raw, "weight_norm_drift", label, lo=0.0),
        "fa_sprt_rate": _req_float(raw, "fa_sprt_rate", label, lo=0.0, hi=1.0),
        "prune_count": _req_int(raw, "prune_count", label, lo=0),
    }


def _branch_diag(br: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "ewc_protected_nonzero_delta_frac": br["ewc_protected_nonzero_delta_frac"],
        "conflict_probe_margin_b_vs_a": br["conflict_probe_margin_b_vs_a"],
        "weight_norm_drift": br["weight_norm_drift"],
        "fa_sprt_rate": br["fa_sprt_rate"],
        "prune_count": br["prune_count"],
        "acc_b_after_n2": br["acc_b_after_n2"],
    }


def evaluate_3cycle(payload: Mapping[str, Any], *, clock_fn: Callable[[], str] = _utc_now) -> Dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ConsolidationValidationError("Payload must be a JSON object")
    spec = validate_spec(payload.get("preregistered_spec"))
    on = validate_branch(payload.get("ewc_on"), "ewc_on", spec["min_probes_per_lesson"])
    off = validate_branch(payload.get("ewc_off"), "ewc_off", spec["min_probes_per_lesson"])

    raw_placebo = payload.get("placebo_night")
    placebo = validate_branch(raw_placebo, "placebo_night", spec["min_probes_per_lesson"]) if raw_placebo is not None else None

    for key in ("rng_seed", "episodes_sha256", "probes_sha256"):
        if on[key] != off[key]:
            raise ConsolidationValidationError(f"Fairness mismatch between ewc_on and ewc_off on {key}")
        if placebo is not None and on[key] != placebo[key]:
            raise ConsolidationValidationError(f"Fairness mismatch between ewc_on and placebo_night on {key}")

    drop_a_on = on["acc_a_after_n1"] - on["acc_a_after_n3"]
    drop_a_off = off["acc_a_after_n1"] - off["acc_a_after_n3"]
    acc_b_on, acc_c_on, acc_b_off = on["acc_b_after_n3"], on["acc_c_after_n3"], off["acc_b_after_n3"]

    zero_quantum = on["ewc_protected_nonzero_delta_frac"] < spec["min_nonzero_ewc_delta_frac"]
    on_retains_a = drop_a_on <= spec["retention_band_drop_max"]
    on_acquires_b = acc_b_on >= spec["acquisition_min_acc"]
    on_acquires_c = acc_c_on >= spec["acquisition_min_acc"]
    off_retains_a = drop_a_off <= spec["retention_band_drop_max"]
    off_acquires_b = acc_b_off >= spec["acquisition_min_acc"]

    if zero_quantum:
        diagnosis = "ZERO_QUANTUM_SUSPECT"
    elif not on_retains_a:
        diagnosis = "CATASTROPHIC_FORGETTING"
    elif not (on_acquires_b and on_acquires_c):
        diagnosis = "STONE_RIGIDITY"
    elif (not off_retains_a) and off_acquires_b:
        diagnosis = "TARGET_SUCCESS"
    elif off_retains_a and off_acquires_b:
        diagnosis = "DECORATIVE_LEARNING"
    else:
        diagnosis = "UNDERPOWERED_CONFLICT_OR_NO_LEARNING"

    diagnostics: Dict[str, Any] = {"ewc_on": _branch_diag(on), "ewc_off": _branch_diag(off)}
    placebo_delta: Optional[Dict[str, float]] = None
    if placebo is not None:
        drop_a_pl = placebo["acc_a_after_n1"] - placebo["acc_a_after_n3"]
        diagnostics["placebo_night"] = _branch_diag(placebo)
        placebo_delta = {
            "drop_a_placebo": round(drop_a_pl, 8),
            "drop_a_delta_on_minus_placebo": round(drop_a_on - drop_a_pl, 8),
            "acc_a_after_n3_delta_on_minus_placebo": round(on["acc_a_after_n3"] - placebo["acc_a_after_n3"], 8),
            "acc_b_after_n3_delta_on_minus_placebo": round(on["acc_b_after_n3"] - placebo["acc_b_after_n3"], 8),
            "acc_c_after_n3_delta_on_minus_placebo": round(on["acc_c_after_n3"] - placebo["acc_c_after_n3"], 8),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": clock_fn(),
        "ewc_lambda_label": spec["ewc_lambda_label"],
        "diagnosis": diagnosis,
        "fairness_ok": True,
        "checks": {
            "zero_quantum_suspect": zero_quantum,
            "on_retains_a": on_retains_a,
            "on_acquires_b": on_acquires_b,
            "on_acquires_c": on_acquires_c,
            "off_retains_a": off_retains_a,
            "off_acquires_b": off_acquires_b,
        },
        "derived": {
            "drop_a_on": round(drop_a_on, 8),
            "drop_a_off": round(drop_a_off, 8),
            "acc_b_on": round(acc_b_on, 8),
            "acc_c_on": round(acc_c_on, 8),
            "acc_b_off": round(acc_b_off, 8),
        },
        "diagnostics": diagnostics,
        "placebo_delta_vs_sleep": placebo_delta,
        "preregistered_spec": spec,
    }


def load_input_json(path: Path) -> Dict[str, Any]:
    obj = loads_strict_json(read_regular_file_text(path, "input"), label=str(path))
    if not isinstance(obj, dict):
        raise ConsolidationValidationError("Input JSON root must be an object")
    return obj


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="3-cycle consolidation and interference evaluator.")
    p.add_argument("--input", required=True, help="Input JSON path.")
    p.add_argument("--output", default="", help="Optional output JSON path (atomic 0644).")
    p.add_argument("--dry-run", action="store_true", help="Evaluate and print JSON without writing.")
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
        payload = read_fn(Path(args.input))
        report = evaluate_3cycle(payload, clock_fn=clock_fn)
        if args.dry_run or not args.output:
            out_s.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        else:
            write_fn(Path(args.output), report, "output")
        return 0
    except ConsolidationValidationError as exc:
        err_s.write(f"VALIDATION_ERROR: {exc}\n")
        return 2
    except (ConsolidationIOError, OSError, UnicodeDecodeError) as exc:
        err_s.write(f"IO_ERROR: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
