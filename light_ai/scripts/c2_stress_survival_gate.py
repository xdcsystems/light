#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Multi-axis external validity survival gate (Stage 19/20) for C2 hearing & log-RMS."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import stat
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

EXIT_OK, EXIT_INTERNAL_ERROR, EXIT_USAGE_ERROR, EXIT_GATE_FAIL = 0, 1, 2, 3
SCHEMA_VERSION = "c2_stress_survival_gate_v1"
WILSON_Z_95 = 1.959963984540054


class GateValidationError(ValueError):
    """Malformed input, non-finite values, bool-as-number, or symlink refusal."""


def _reject_const(tok: str) -> Any:
    raise GateValidationError(f"non-finite JSON constant: {tok}")


def _reject_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise GateValidationError(f"duplicate JSON key: {k}")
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
        raise GateValidationError(f"non-finite float at {path}")


def loads_strict_json(text: str) -> Dict[str, Any]:
    try:
        data = json.loads(text, parse_constant=_reject_const, object_pairs_hook=_reject_dups)
    except GateValidationError:
        raise
    except Exception as exc:
        raise GateValidationError(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise GateValidationError("top-level JSON must be an object")
    _assert_finite(data)
    return data


def _req_bool(val: Any, path: str) -> bool:
    if not isinstance(val, bool):
        raise GateValidationError(f"{path} must be strict bool")
    return val


def _req_int(val: Any, path: str, *, min_val: Optional[int] = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise GateValidationError(f"{path} must be strict int")
    if min_val is not None and val < min_val:
        raise GateValidationError(f"{path} must be >= {min_val}")
    return val


def _req_num(val: Any, path: str, *, lo: Optional[float] = None, hi: Optional[float] = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise GateValidationError(f"{path} must be finite number (not bool)")
    f = float(val)
    if (lo is not None and f < lo) or (hi is not None and f > hi):
        raise GateValidationError(f"{path} out of range [{lo}, {hi}]: {f}")
    return f


def _req_str_list(val: Any, path: str) -> List[str]:
    if not isinstance(val, list) or not val:
        raise GateValidationError(f"{path} must be non-empty list[str]")
    seen, out = set(), []
    for i, item in enumerate(val):
        if not isinstance(item, str) or not item.strip():
            raise GateValidationError(f"{path}[{i}] must be non-empty str")
        s = item.strip()
        if s in seen:
            raise GateValidationError(f"{path} duplicate: {s}")
        seen.add(s)
        out.append(s)
    return out


def _req_num_list(val: Any, path: str, *, positive: bool = False) -> List[float]:
    if not isinstance(val, list) or not val:
        raise GateValidationError(f"{path} must be non-empty list[float]")
    out: List[float] = []
    for i, item in enumerate(val):
        num = _req_num(item, f"{path}[{i}]")
        if positive and num <= 0.0:
            raise GateValidationError(f"{path}[{i}] must be > 0")
        if any(math.isclose(num, prev, abs_tol=1e-9) for prev in out):
            raise GateValidationError(f"{path} duplicate: {num}")
        out.append(num)
    return out


def wilson_ci95(k_correct: int, n_trials: int) -> Dict[str, float]:
    k = _req_int(k_correct, "k_correct", min_val=0)
    n = _req_int(n_trials, "n_trials", min_val=0)
    if k > n:
        raise GateValidationError(f"k_correct ({k}) > n_trials ({n})")
    if n == 0:
        return {"lo": 0.0, "hi": 0.0, "width": 0.0}
    nf, p, z2 = float(n), float(k) / float(n), WILSON_Z_95 * WILSON_Z_95
    denom = 1.0 + (z2 / nf)
    center = (p + (z2 / (2.0 * nf))) / denom
    half = (WILSON_Z_95 / denom) * math.sqrt((p * (1.0 - p) / nf) + (z2 / (4.0 * nf * nf)))
    lo, hi = max(0.0, center - half), min(1.0, center + half)
    return {"lo": lo, "hi": hi, "width": hi - lo}


def _read_regular_bytes(path: Path) -> bytes:
    if path.is_symlink() or path.parent.is_symlink():
        raise GateValidationError(f"symlink refused: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise GateValidationError(f"cannot open {path}: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise GateValidationError(f"not a regular file: {path}")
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
        raise GateValidationError(f"output parent unavailable {parent}: {exc}") from exc
    if stat.S_ISLNK(pst.st_mode) or not stat.S_ISDIR(pst.st_mode):
        raise GateValidationError(f"output parent must be real dir: {parent}")
    try:
        dst_st = os.lstat(dest)
        if stat.S_ISLNK(dst_st.st_mode) or not stat.S_ISREG(dst_st.st_mode):
            raise GateValidationError(f"output must not be symlink/non-regular: {dest}")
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
    dfd = os.open(str(parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def _has_float(vals: List[float], target: float) -> bool:
    return any(math.isclose(v, target, abs_tol=1e-9) for v in vals)


def evaluate_c2_gate(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise GateValidationError("payload must be dict")
    _assert_finite(payload)
    spec, run = payload.get("preregistered_spec"), payload.get("run_results")
    if not isinstance(spec, dict) or not isinstance(run, dict):
        raise GateValidationError("payload requires 'preregistered_spec' and 'run_results' objects")

    min_words = _req_int(spec.get("min_words"), "spec.min_words", min_val=1)
    min_pairs = _req_int(spec.get("min_minimal_pairs"), "spec.min_minimal_pairs", min_val=1)
    min_speakers = _req_int(spec.get("min_speakers"), "spec.min_speakers", min_val=1)
    max_below_frac = _req_num(spec.get("max_speaker_below_null_frac"), "spec.max_speaker_below_null_frac", lo=0.0, hi=1.0)
    min_fc_snr10 = _req_num(spec.get("min_fc_acc_at_snr10_rir"), "spec.min_fc_acc_at_snr10_rir", lo=0.0, hi=1.0)
    max_tempo_drop = _req_num(spec.get("max_tempo_drop_5x_vs_3x"), "spec.max_tempo_drop_5x_vs_3x", lo=0.0, hi=1.0)
    max_lsd_db = _req_num(spec.get("max_logrms_lsd_under_rir_db"), "spec.max_logrms_lsd_under_rir_db", lo=0.0)
    req_snrs = _req_num_list(spec.get("required_snr_levels"), "spec.required_snr_levels")
    req_tempos = _req_num_list(spec.get("required_tempo_factors"), "spec.required_tempo_factors", positive=True)
    req_license = _req_bool(spec.get("require_license_verified"), "spec.require_license_verified")

    lic_ok = _req_bool(run.get("license_manifest_verified"), "run.license_manifest_verified")
    words = _req_int(run.get("words"), "run.words", min_val=0)
    pairs_obs = _req_int(run.get("minimal_pairs"), "run.minimal_pairs", min_val=0)
    speakers = _req_str_list(run.get("speakers"), "run.speakers")
    snr_db = _req_num_list(run.get("snr_db"), "run.snr_db")
    rir_ids = _req_str_list(run.get("rir_ids"), "run.rir_ids")
    tempos = _req_num_list(run.get("tempo_factors"), "run.tempo_factors", positive=True)
    null_p95 = _req_num(run.get("null_p95"), "run.null_p95")

    gaps_raw = run.get("per_speaker_gaps")
    if not isinstance(gaps_raw, dict):
        raise GateValidationError("run.per_speaker_gaps must be object")
    gaps = {k.strip(): _req_num(v, f"run.per_speaker_gaps.{k}")
            for k, v in gaps_raw.items() if isinstance(k, str) and k.strip()}
    if len(gaps) != len(gaps_raw):
        raise GateValidationError("per_speaker_gaps keys must be non-empty unique strings")

    lsd_raw = run.get("logrms_rir_lsd_db")
    if isinstance(lsd_raw, dict):
        if not lsd_raw:
            raise GateValidationError("run.logrms_rir_lsd_db dict must be non-empty")
        lsd_vals = [_req_num(v, f"run.logrms_rir_lsd_db.{k}", lo=0.0) for k, v in lsd_raw.items()]
    else:
        lsd_vals = [_req_num(lsd_raw, "run.logrms_rir_lsd_db", lo=0.0)]

    mat_raw = run.get("fc_acc_matrix")
    if not isinstance(mat_raw, list) or not mat_raw:
        raise GateValidationError("run.fc_acc_matrix must be non-empty list")
    cells: List[Dict[str, Any]] = []
    for i, c in enumerate(mat_raw):
        if not isinstance(c, dict):
            raise GateValidationError(f"fc_acc_matrix[{i}] must be object")
        cfg, rir = c.get("config"), c.get("rir_id")
        if not isinstance(cfg, str) or not cfg.strip() or not isinstance(rir, str) or not rir.strip():
            raise GateValidationError(f"fc_acc_matrix[{i}] config/rir_id invalid")
        c_snr = _req_num(c.get("snr_db"), f"fc_acc_matrix[{i}].snr_db")
        c_tf = _req_num(c.get("tempo_factor"), f"fc_acc_matrix[{i}].tempo_factor")
        if c_tf <= 0.0:
            raise GateValidationError(f"fc_acc_matrix[{i}].tempo_factor must be > 0")
        n_tr = _req_int(c.get("n_trials"), f"fc_acc_matrix[{i}].n_trials", min_val=1)
        k_ok = _req_int(c.get("k_correct"), f"fc_acc_matrix[{i}].k_correct", min_val=0)
        if k_ok > n_tr:
            raise GateValidationError(f"fc_acc_matrix[{i}].k_correct > n_trials")
        acc = float(k_ok) / float(n_tr)
        if "fc_acc" in c and c["fc_acc"] is not None:
            decl = _req_num(c["fc_acc"], f"fc_acc_matrix[{i}].fc_acc", lo=0.0, hi=1.0)
            if not math.isclose(decl, acc, abs_tol=1e-6):
                raise GateValidationError(f"fc_acc_matrix[{i}].fc_acc mismatch")
        ci = wilson_ci95(k_ok, n_tr)
        cells.append({
            "config": cfg.strip(), "snr_db": c_snr, "rir_id": rir.strip(), "tempo_factor": c_tf,
            "n_trials": n_tr, "k_correct": k_ok, "fc_acc": acc,
            "wilson_lo": ci["lo"], "wilson_hi": ci["hi"], "wilson_width": ci["width"],
        })

    axes: Dict[str, Dict[str, Any]] = {}
    ax1 = (not req_license) or lic_ok
    axes["license_gate"] = {"status": "PASS" if ax1 else "FAIL", "observed": lic_ok, "threshold": req_license,
                            "reason": "OK" if ax1 else "LICENSE_MANIFEST_UNVERIFIED"}

    ax2_err = []
    if words < min_words:
        ax2_err.append(f"WORDS:{words}<{min_words}")
    if pairs_obs < min_pairs:
        ax2_err.append(f"MINPAIRS:{pairs_obs}<{min_pairs}")
    if len(speakers) < min_speakers:
        ax2_err.append(f"SPEAKERS:{len(speakers)}<{min_speakers}")
    miss_snr = [s for s in req_snrs if not _has_float(snr_db, s)]
    miss_tf = [t for t in req_tempos if not _has_float(tempos, t)]
    if miss_snr:
        ax2_err.append(f"MISSING_SNR:{miss_snr}")
    if miss_tf:
        ax2_err.append(f"MISSING_TEMPO:{miss_tf}")
    axes["coverage_gate"] = {"status": "PASS" if not ax2_err else "FAIL",
                             "observed": {"words": words, "minimal_pairs": pairs_obs, "speakers": len(speakers)},
                             "threshold": {"min_words": min_words, "min_minimal_pairs": min_pairs, "min_speakers": min_speakers},
                             "reason": "OK" if not ax2_err else ";".join(ax2_err)}

    miss_spk = [s for s in speakers if s not in gaps]
    if miss_spk:
        axes["speaker_null_gate"] = {"status": "FAIL", "observed": None, "threshold": max_below_frac,
                                     "reason": f"MISSING_SPEAKER_GAPS:{miss_spk}"}
    else:
        below_cnt = sum(1 for s in speakers if gaps[s] <= null_p95)
        below_frac = float(below_cnt) / float(len(speakers))
        ax3 = below_frac <= max_below_frac
        axes["speaker_null_gate"] = {"status": "PASS" if ax3 else "FAIL",
                                     "observed": {"below_null_count": below_cnt, "total_speakers": len(speakers),
                                                  "below_null_frac": below_frac},
                                     "threshold": max_below_frac,
                                     "reason": "OK" if ax3 else f"SPEAKER_BELOW_NULL:{below_frac:.4f}>{max_below_frac:.4f}"}

    rir_set = set(rir_ids)
    s10 = [c for c in cells if math.isclose(c["snr_db"], 10.0, abs_tol=1e-9) and c["rir_id"] in rir_set]
    if not s10:
        axes["snr10_rir_gate"] = {"status": "FAIL", "observed": None, "threshold": min_fc_snr10, "reason": "NO_SNR10_RIR_CELLS"}
    else:
        worst_s10 = min(c["fc_acc"] for c in s10)
        ax4 = worst_s10 >= min_fc_snr10
        axes["snr10_rir_gate"] = {"status": "PASS" if ax4 else "FAIL", "observed": worst_s10, "threshold": min_fc_snr10,
                                  "reason": "OK" if ax4 else f"WORST_SNR10_RIR:{worst_s10:.4f}<{min_fc_snr10:.4f}"}

    drops, t_err = [], []
    for tf in req_tempos:
        c5, c3 = {}, {}
        for c in cells:
            if not math.isclose(c["tempo_factor"], tf, abs_tol=1e-9):
                continue
            key = (round(c["snr_db"], 6), c["rir_id"])
            if c["config"] == "5x256/24":
                c5[key] = min(c5[key], c["fc_acc"]) if key in c5 else c["fc_acc"]
            elif c["config"] == "3x256/24":
                c3[key] = min(c3[key], c["fc_acc"]) if key in c3 else c["fc_acc"]
        shared = sorted(set(c5.keys()) & set(c3.keys()))
        if not shared:
            t_err.append(f"MISSING_5X_3X_AT_TEMPO:{tf}")
            continue
        for key in shared:
            drop = c3[key] - c5[key]
            drops.append(drop)
            if drop > max_tempo_drop:
                t_err.append(f"TEMPO_DROP:{tf}@{key}:{drop:.4f}>{max_tempo_drop:.4f}")
    worst_drop = max(drops) if drops else None
    axes["tempo_5x_vs_3x_gate"] = {"status": "PASS" if (not t_err and worst_drop is not None) else "FAIL",
                                   "observed": worst_drop, "threshold": max_tempo_drop,
                                   "reason": "OK" if not t_err else ";".join(t_err)}

    worst_lsd = max(lsd_vals)
    ax6 = worst_lsd <= max_lsd_db
    axes["logrms_rir_lsd_gate"] = {"status": "PASS" if ax6 else "FAIL", "observed": worst_lsd, "threshold": max_lsd_db,
                                   "reason": "OK" if ax6 else f"LOGRMS_RIR_LSD:{worst_lsd:.4f}>{max_lsd_db:.4f}"}

    failed = [name for name, res in axes.items() if res["status"] != "PASS"]
    return {
        "schema_version": SCHEMA_VERSION,
        "verdict": "ROBUST_PASS" if not failed else "BRITTLE_CONFIG_REJECTED",
        "failed_axes": failed, "axes": axes, "cells": cells,
    }


def run_cli(
    argv: Optional[Sequence[str]] = None,
    *,
    read_bytes_fn: Optional[Callable[[Path], bytes]] = None,
    write_fn: Optional[Callable[[Path, str], None]] = None,
) -> int:
    parser = argparse.ArgumentParser(description="Stage 19/20 multi-axis C2 stress survival gate.")
    parser.add_argument("--input", required=True, help="Path to Stage 19/20 JSON input.")
    parser.add_argument("--out", default=None, help="Optional path for atomic 0644 JSON output.")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate gate without writing files.")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE_ERROR
    reader = read_bytes_fn if read_bytes_fn is not None else _read_regular_bytes
    writer = write_fn if write_fn is not None else atomic_write_text_0644
    try:
        raw = reader(Path(args.input))
        rep = evaluate_c2_gate(loads_strict_json(raw.decode("utf-8")))
        rep["input_sha256"] = hashlib.sha256(raw).hexdigest()
        rep["dry_run"] = bool(args.dry_run)
        rendered = json.dumps(rep, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.out and not args.dry_run:
            writer(Path(args.out), rendered)
        sys.stdout.write(rendered)
    except GateValidationError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return EXIT_USAGE_ERROR
    except Exception as exc:
        sys.stderr.write(f"INTERNAL_ERROR: {exc}\n")
        return EXIT_INTERNAL_ERROR
    return EXIT_OK if rep["verdict"] == "ROBUST_PASS" else EXIT_GATE_FAIL


if __name__ == "__main__":
    raise SystemExit(run_cli())
