#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Lexicographic C2 encoder decision gate (DistilHuBERT L2 vs HuBERT-base L6 vs KILL_BOTH)."""

from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import stat
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, TextIO, Tuple

SCHEMA_VERSION = 1
WEIGHT_KEYS: Tuple[str, ...] = (
    "minpair_fc_acc",
    "speaker_min_wilson_lb",
    "noise_vs_tone_gap",
    "gap_same_diff",
)
WEIGHT_SUM_TOL = 1e-9


class GateValidationError(ValueError):
    """Fail-closed validation error for schema, spec, or split mismatches."""


class GateIOError(OSError):
    """Fail-closed I/O or symlink refusal error."""


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _req_float(obj: Mapping[str, Any], key: str, label: str, *, lo: Optional[float] = None, hi: Optional[float] = None) -> float:
    if key not in obj:
        raise GateValidationError(f"Missing required key: {label}.{key}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise GateValidationError(f"{label}.{key} must be a finite number")
    out = float(val)
    if not math.isfinite(out):
        raise GateValidationError(f"{label}.{key} must be finite")
    if lo is not None and out < lo:
        raise GateValidationError(f"{label}.{key} must be >= {lo}")
    if hi is not None and out > hi:
        raise GateValidationError(f"{label}.{key} must be <= {hi}")
    return out


def _req_pos_float(obj: Mapping[str, Any], key: str, label: str) -> float:
    out = _req_float(obj, key, label)
    if out <= 0.0:
        raise GateValidationError(f"{label}.{key} must be > 0")
    return out


def _req_int(obj: Mapping[str, Any], key: str, label: str, *, lo: int = 0) -> int:
    if key not in obj:
        raise GateValidationError(f"Missing required key: {label}.{key}")
    val = obj[key]
    if not _is_strict_int(val) or val < lo:
        raise GateValidationError(f"{label}.{key} must be int >= {lo}")
    return val


def _req_str(obj: Mapping[str, Any], key: str, label: str) -> str:
    if key not in obj:
        raise GateValidationError(f"Missing required key: {label}.{key}")
    val = obj[key]
    if not isinstance(val, str) or not val.strip():
        raise GateValidationError(f"{label}.{key} must be a non-empty string")
    return val.strip()


def _req_bool(obj: Mapping[str, Any], key: str, label: str) -> bool:
    if key not in obj:
        raise GateValidationError(f"Missing required key: {label}.{key}")
    val = obj[key]
    if not isinstance(val, bool):
        raise GateValidationError(f"{label}.{key} must be a strict bool")
    return val


def _reject_const(tok: str) -> Any:
    raise GateValidationError(f"Non-standard JSON constant rejected: {tok}")


def _reject_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise GateValidationError(f"Duplicate JSON key rejected: {k}")
        out[k] = v
    return out


def loads_strict_json(text: str, label: str = "input") -> Any:
    try:
        return json.loads(text, parse_constant=_reject_const, object_pairs_hook=_reject_dups)
    except GateValidationError:
        raise
    except Exception as exc:
        raise GateValidationError(f"Invalid JSON in {label}: {exc}") from exc


def read_regular_file_text(path: Path, label: str = "input") -> str:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise GateIOError(f"Cannot open {label} (symlink or inaccessible): {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise GateIOError(f"{label} must be a regular file")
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
        raise GateIOError(f"{label} parent directory error: {exc}") from exc
    if stat.S_ISLNK(pst.st_mode) or not stat.S_ISDIR(pst.st_mode):
        raise GateIOError(f"{label} parent must be a real directory")
    try:
        ost = os.lstat(str(out_path))
    except FileNotFoundError:
        ost = None
    except OSError as exc:
        raise GateIOError(f"Cannot stat {label}: {exc}") from exc
    if ost is not None and (stat.S_ISLNK(ost.st_mode) or not stat.S_ISREG(ost.st_mode)):
        raise GateIOError(f"{label} must not be a symlink or non-regular file")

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
                raise GateIOError("Short write")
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
        raise GateValidationError("preregistered_spec must be a JSON object")
    spec: Dict[str, Any] = {
        "bio_cgroup_limit_mib": _req_pos_float(raw, "bio_cgroup_limit_mib", "preregistered_spec"),
        "system_ram_limit_mib": _req_pos_float(raw, "system_ram_limit_mib", "preregistered_spec"),
        "base_brain_rss_mib": _req_float(raw, "base_brain_rss_mib", "preregistered_spec", lo=0.0),
        "other_proc_rss_mib": _req_float(raw, "other_proc_rss_mib", "preregistered_spec", lo=0.0),
        "max_actor_p95_ms": _req_pos_float(raw, "max_actor_p95_ms", "preregistered_spec"),
        "min_speakers": _req_int(raw, "min_speakers", "preregistered_spec", lo=1),
        "null_quantile_key": _req_str(raw, "null_quantile_key", "preregistered_spec"),
        "noise_vs_tone_min": _req_float(raw, "noise_vs_tone_min", "preregistered_spec"),
        "min_fc_margin_over_shuffled": _req_float(raw, "min_fc_margin_over_shuffled", "preregistered_spec", lo=0.0),
        "min_speaker_wilson_lb": _req_float(raw, "min_speaker_wilson_lb", "preregistered_spec", lo=0.0, hi=1.0),
        "eps_tie_break": _req_float(raw, "eps_tie_break", "preregistered_spec", lo=0.0),
    }
    raw_w = raw.get("weights")
    if not isinstance(raw_w, Mapping) or set(raw_w.keys()) != set(WEIGHT_KEYS):
        raise GateValidationError(f"preregistered_spec.weights must have exact keys {WEIGHT_KEYS}")
    weights = {k: _req_float(raw_w, k, "preregistered_spec.weights", lo=0.0) for k in WEIGHT_KEYS}
    if abs(sum(weights.values()) - 1.0) > WEIGHT_SUM_TOL:
        raise GateValidationError("preregistered_spec.weights must sum to 1.0 +- 1e-9")
    spec["weights"] = weights
    return spec


def evaluate_decision_gate(payload: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise GateValidationError("Payload must be a JSON object")
    spec = validate_spec(payload.get("preregistered_spec"))
    raw_cands = payload.get("candidates")
    if not isinstance(raw_cands, list) or not raw_cands:
        raise GateValidationError("candidates must be a non-empty list")

    null_key = spec["null_quantile_key"]
    seen_names = set()
    split_hashes = set()
    evaluated: List[Dict[str, Any]] = []

    for idx, raw_c in enumerate(raw_cands):
        lbl = f"candidates[{idx}]"
        if not isinstance(raw_c, Mapping):
            raise GateValidationError(f"{lbl} must be an object")
        name = _req_str(raw_c, "name", lbl)
        if name in seen_names:
            raise GateValidationError(f"Duplicate candidate name: {name}")
        seen_names.add(name)

        burnin = _req_bool(raw_c, "burnin_measured", lbl)
        actor_p95 = _req_float(raw_c, "actor_p95_ms", lbl, lo=0.0)
        vm_hwm = _req_float(raw_c, "vm_hwm_mib", lbl, lo=0.0)
        vocos_hwm = _req_float(raw_c, "vocos_vm_hwm_mib", lbl, lo=0.0)
        gap_mp = _req_float(raw_c, "gap_minpair", lbl)
        null_val = _req_float(raw_c, null_key, lbl)
        nvt_gap = _req_float(raw_c, "noise_vs_tone_gap", lbl)
        fc_acc = _req_float(raw_c, "minpair_fc_acc", lbl, lo=0.0, hi=1.0)
        shuf_acc = _req_float(raw_c, "shuffled_fc_acc", lbl, lo=0.0, hi=1.0)
        spk_lb = _req_float(raw_c, "speaker_min_wilson_lb", lbl, lo=0.0, hi=1.0)
        gap_sd = _req_float(raw_c, "gap_same_diff", lbl)
        n_spk = _req_int(raw_c, "n_speakers", lbl, lo=0)
        n_ho = _req_int(raw_c, "n_heldout_speakers", lbl, lo=0)
        if n_ho > n_spk:
            raise GateValidationError(f"{lbl}.n_heldout_speakers cannot exceed n_speakers")
        geom = _req_str(raw_c, "geometry", lbl)
        s_hash = _req_str(raw_c, "split_hash", lbl)
        split_hashes.add(s_hash)

        bio_est = spec["base_brain_rss_mib"] + vm_hwm
        sys_est = bio_est + vocos_hwm + spec["other_proc_rss_mib"]
        fc_margin = fc_acc - shuf_acc

        s0_reasons: List[str] = []
        if not burnin:
            s0_reasons.append("burnin_not_measured")
        if actor_p95 > spec["max_actor_p95_ms"]:
            s0_reasons.append("actor_p95_exceeds_limit")
        if bio_est > spec["bio_cgroup_limit_mib"]:
            s0_reasons.append("bio_cgroup_exceeds_limit")
        if sys_est > spec["system_ram_limit_mib"]:
            s0_reasons.append("system_ram_exceeds_limit")

        s1_reasons: List[str] = []
        if n_spk < spec["min_speakers"]:
            s1_reasons.append("insufficient_speakers")
        if not (gap_mp > null_val):
            s1_reasons.append("gap_minpair_not_above_null")
        if nvt_gap < spec["noise_vs_tone_min"]:
            s1_reasons.append("noise_vs_tone_below_min")
        if fc_margin < spec["min_fc_margin_over_shuffled"]:
            s1_reasons.append("fc_margin_below_min")
        if spk_lb < spec["min_speaker_wilson_lb"]:
            s1_reasons.append("speaker_wilson_lb_below_min")

        w = spec["weights"]
        score = (
            w["minpair_fc_acc"] * fc_acc
            + w["speaker_min_wilson_lb"] * spk_lb
            + w["noise_vs_tone_gap"] * nvt_gap
            + w["gap_same_diff"] * gap_sd
        )
        eligible = (not s0_reasons) and (not s1_reasons)
        evaluated.append(
            {
                "name": name,
                "geometry": geom,
                "split_hash": s_hash,
                "actor_p95_ms": actor_p95,
                "vm_hwm_mib": vm_hwm,
                "bio_cgroup_est_mib": round(bio_est, 6),
                "system_ram_est_mib": round(sys_est, 6),
                "fc_margin_over_shuffled": round(fc_margin, 8),
                "null_val": null_val,
                "step0_pass": not s0_reasons,
                "step0_reasons": s0_reasons,
                "step1_pass": not s1_reasons,
                "step1_reasons": s1_reasons,
                "eligible": eligible,
                "score": round(score, 8),
                "_raw_score": score,
            }
        )

    if len(split_hashes) != 1:
        raise GateValidationError("split_hash_mismatch across candidates")
    shared_hash = next(iter(split_hashes))

    eligible_list = [c for c in evaluated if c["eligible"]]
    if not eligible_list:
        verdict, winner, sel_reason = "KILL_BOTH", None, "no_eligible_candidates"
    elif len(eligible_list) == 1:
        winner = eligible_list[0]["name"]
        verdict, sel_reason = winner, "only_eligible_candidate"
    else:
        top_score = max(c["_raw_score"] for c in eligible_list)
        tied = [c for c in eligible_list if abs(top_score - c["_raw_score"]) <= spec["eps_tie_break"]]
        if len(tied) == 1:
            selected, sel_reason = tied[0], "score_margin"
        else:
            selected = min(tied, key=lambda c: (c["actor_p95_ms"], c["vm_hwm_mib"], c["name"]))
            other_p95 = [c["actor_p95_ms"] for c in tied if c["name"] != selected["name"]]
            other_hwm = [c["vm_hwm_mib"] for c in tied if c["name"] != selected["name"]]
            if all(selected["actor_p95_ms"] < p for p in other_p95):
                sel_reason = "tie_break_latency"
            elif all(selected["vm_hwm_mib"] < h for h in other_hwm):
                sel_reason = "tie_break_vm_hwm"
            else:
                sel_reason = "tie_break_name"
        verdict = winner = selected["name"]

    for c in evaluated:
        del c["_raw_score"]

    return {
        "schema_version": SCHEMA_VERSION,
        "verdict": verdict,
        "winner": winner,
        "selection_reason": sel_reason,
        "split_hash": shared_hash,
        "null_quantile_key": null_key,
        "eps_tie_break": spec["eps_tie_break"],
        "candidates": evaluated,
    }


def load_input_json(path: Path) -> Dict[str, Any]:
    obj = loads_strict_json(read_regular_file_text(path, "input"), label=str(path))
    if not isinstance(obj, dict):
        raise GateValidationError("Input JSON root must be an object")
    return obj


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Lexicographic C2 encoder decision gate.")
    p.add_argument("--input", required=True, help="Input JSON path.")
    p.add_argument("--output", default="", help="Optional output JSON path (atomic 0644).")
    p.add_argument("--dry-run", action="store_true", help="Evaluate and print JSON without writing.")
    return p.parse_args(argv)


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    loader: Callable[[Path], Dict[str, Any]] = load_input_json,
    writer: Callable[[Path, Mapping[str, Any], str], None] = atomic_write_json_0644,
    stdout: Optional[TextIO] = None,
    stderr: Optional[TextIO] = None,
) -> int:
    out_s = stdout if stdout is not None else sys.stdout
    err_s = stderr if stderr is not None else sys.stderr
    try:
        args = parse_args(argv)
        payload = loader(Path(args.input))
        report = evaluate_decision_gate(payload)
        if args.dry_run or not args.output:
            out_s.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        else:
            writer(Path(args.output), report, "output")
        return 0
    except GateValidationError as exc:
        err_s.write(f"VALIDATION_ERROR: {exc}\n")
        return 2
    except (GateIOError, OSError, UnicodeDecodeError) as exc:
        err_s.write(f"IO_ERROR: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
