#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Aurora Bio-AI K-61: Batch 3 Feature Freeze contract and telemetry registry gate."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import errno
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

SCHEMA_VERSION = 1
FROZEN_TELEMETRY_SCHEMA_VERSION = 1
K_MAX_SPEECH_TAGS = 4096
HEX_RE = re.compile(r"^[0-9a-fA-F]+$")
REQUIRED_FLUX_COMPONENTS = ("vad_snr_adaptive", "exp_b_envelope_align")
WAVE_RANK = {"A": 0, "B": 1, "C": 2}
ALLOWED_ROLES_BY_WAVE = {"A": "base_contracts", "B": "consumers_gates", "C": "integration_tests_docs"}


@dataclass(frozen=True)
class TelemetryCounterSpec:
    name: str
    section: str
    value_type: str
    unit: str
    day0_baseline_required: bool = False
    denominator: Optional[int] = None


CANONICAL_TELEMETRY_REGISTRY: Tuple[TelemetryCounterSpec, ...] = (
    TelemetryCounterSpec("digest_window_hours", "72h_digest", "float", "hours"),
    TelemetryCounterSpec("utterance_dropped_rate_limited", "72h_digest", "int", "count"),
    TelemetryCounterSpec("degraded_freeze_entries", "72h_digest", "int", "count"),
    TelemetryCounterSpec("xrun_count_total", "72h_digest", "int", "count"),
    TelemetryCounterSpec("rss_mib_peak", "bg_autonomy_guard", "float", "mib"),
    TelemetryCounterSpec("mem_available_mib_min", "bg_autonomy_guard", "float", "mib"),
    TelemetryCounterSpec("upgrade_freeze_blocks", "bg_autonomy_guard", "int", "count"),
    TelemetryCounterSpec("active_tx_count_max", "bg_autonomy_guard", "int", "count"),
    TelemetryCounterSpec("day0_baseline_sha256", "long_horizon_selfcheck", "string", "sha256"),
    TelemetryCounterSpec("speech_tag_occupancy_ratio", "long_horizon_selfcheck", "float", "ratio", True, K_MAX_SPEECH_TAGS),
    TelemetryCounterSpec("vad_novelty_ks_vs_day0", "long_horizon_selfcheck", "float", "ks_stat", True),
    TelemetryCounterSpec("net_prune_ewc_sqlite_fts_health", "long_horizon_selfcheck", "float", "score", True),
    TelemetryCounterSpec("cortex_fpred_weekly_median_abs_rpe_vs_day0", "long_horizon_selfcheck", "float", "abs_rpe", True),
)


def _reject_const(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {token}")


def _reject_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = val
    return out


def _assert_finite(obj: Any) -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError("non-finite float in JSON")
    if isinstance(obj, list):
        for item in obj:
            _assert_finite(item)
    elif isinstance(obj, dict):
        for val in obj.values():
            _assert_finite(val)


def load_strict_json(raw: bytes) -> Dict[str, Any]:
    obj = json.loads(raw.decode("utf-8", errors="strict"), parse_constant=_reject_const, object_pairs_hook=_reject_dups)
    _assert_finite(obj)
    if not isinstance(obj, dict):
        raise ValueError("JSON root must be an object")
    return obj


def canonical_sha256(payload: Dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True).encode("ascii")
    return hashlib.sha256(blob).hexdigest()


def dump_strict_json(payload: Dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=True) + "\n").encode("ascii")


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def _is_hex(val: Any, lengths: Tuple[int, ...] = (64,)) -> bool:
    return isinstance(val, str) and len(val) in lengths and bool(HEX_RE.fullmatch(val))


def _check_no_symlink(path: Path) -> None:
    if os.path.islink(path) or os.path.islink(path.parent):
        raise ValueError(f"symlink refused: {path}")


def read_regular_file_bytes(path: Path, max_bytes: int = 4_194_304) -> bytes:
    _check_no_symlink(path)
    fd = os.open(
        str(path),
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0),
    )
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > max_bytes:
            raise ValueError(f"invalid regular file: {path}")
        chunks: List[bytes] = []
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def atomic_write_0644(target: Path, data: bytes) -> None:
    _check_no_symlink(target)
    parent = target.parent
    if not parent.is_dir():
        raise ValueError(f"missing parent dir: {parent}")
    if os.path.lexists(target):
        st = os.lstat(target)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise ValueError(f"unsafe output target: {target}")
    open_flags = (
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    )
    fd = -1
    tmp_path: Optional[Path] = None
    last_exc: Optional[FileExistsError] = None
    for _ in range(16):
        cand = parent / f".{target.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
        try:
            fd = os.open(str(cand), open_flags, 0o600)
            tmp_path = cand
            break
        except FileExistsError as exc:
            last_exc = exc
            continue
    if fd < 0 or tmp_path is None:
        raise OSError(errno.EEXIST, f"failed to create temp file in {parent}") from last_exc
    try:
        view = memoryview(data)
        pos = 0
        while pos < len(data):
            n = os.write(fd, view[pos:])
            if n <= 0:
                raise OSError("short write")
            pos += n
        os.fchmod(fd, 0o644)
        os.fsync(fd)
    except Exception:
        os.close(fd)
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    os.close(fd)
    if os.path.lexists(target) and stat.S_ISLNK(os.lstat(target).st_mode):
        os.unlink(tmp_path)
        raise ValueError(f"symlink appeared at target: {target}")
    os.replace(tmp_path, target)
    dir_fd = os.open(
        str(parent),
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
    )
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _v(out: List[Dict[str, str]], code: str, sec: str, detail: str) -> None:
    out.append({"code": code, "section": sec, "detail": detail})


def _check_telemetry(manifest: Dict[str, Any], out: List[Dict[str, str]]) -> int:
    sec = "telemetry_registry"
    reg = manifest.get(sec)
    if not isinstance(reg, dict):
        _v(out, "FREEZE_VIOLATION", sec, "missing telemetry_registry")
        return 0
    ver = reg.get("schema_version")
    if not _is_int(ver) or ver < 1:
        _v(out, "FREEZE_VIOLATION", sec, "invalid schema_version")
        return 0
    if ver > FROZEN_TELEMETRY_SCHEMA_VERSION:
        if not _is_str(reg.get("schema_bump_justification")) or not _is_hex(reg.get("approved_by_freeze_sha256"), (64,)):
            _v(out, "FREEZE_VIOLATION", sec, "schema bump requires justification and approved_by_freeze_sha256")
    counters = reg.get("counters")
    if not isinstance(counters, list):
        _v(out, "FREEZE_VIOLATION", sec, "counters must be a list")
        return ver
    by_name: Dict[str, Dict[str, Any]] = {}
    for entry in counters:
        if not isinstance(entry, dict) or not _is_str(entry.get("name")):
            _v(out, "FREEZE_VIOLATION", sec, "malformed counter entry")
            continue
        name = entry["name"]
        if name in by_name:
            _v(out, "FREEZE_VIOLATION", sec, f"duplicate counter: {name}")
            continue
        by_name[name] = entry
    canonical = {s.name for s in CANONICAL_TELEMETRY_REGISTRY}
    if ver == FROZEN_TELEMETRY_SCHEMA_VERSION:
        for extra in sorted(set(by_name) - canonical):
            _v(out, "FREEZE_VIOLATION", sec, f"unexpected v1 counter: {extra}")
    for spec in CANONICAL_TELEMETRY_REGISTRY:
        entry = by_name.get(spec.name)
        if entry is None:
            _v(out, "FREEZE_VIOLATION", sec, f"missing or renamed counter: {spec.name}")
            continue
        if entry.get("section") != spec.section or entry.get("type") != spec.value_type or entry.get("unit") != spec.unit:
            _v(out, "FREEZE_VIOLATION", sec, f"contract mismatch: {spec.name}")
        if spec.day0_baseline_required and entry.get("day0_baseline_present") is not True:
            _v(out, "FREEZE_VIOLATION", sec, f"missing Day-0 baseline: {spec.name}")
        if spec.denominator is not None:
            denom = entry.get("denominator")
            if not _is_int(denom) or denom != spec.denominator:
                _v(out, "FREEZE_VIOLATION", sec, f"invalid denominator for {spec.name}")
    return ver


def _check_flux(manifest: Dict[str, Any], out: List[Dict[str, str]]) -> None:
    sec, code = "flux_status", "EXPERIMENTAL_IN_GATE_FORBIDDEN"
    items = manifest.get("flux_components")
    if not isinstance(items, list) or not items:
        _v(out, code, sec, "missing flux_components")
        return
    seen: Dict[str, Dict[str, Any]] = {}
    for comp in items:
        if not isinstance(comp, dict) or not _is_str(comp.get("name")):
            _v(out, code, sec, "malformed flux component")
            continue
        name = comp["name"]
        if name in seen:
            _v(out, code, sec, f"duplicate flux: {name}")
            continue
        seen[name] = comp
        st = comp.get("status")
        if st == "frozen":
            if not _is_hex(comp.get("config_sha256"), (64,)):
                _v(out, code, sec, f"frozen {name} missing 64-hex config_sha256")
        elif st == "experimental":
            if comp.get("connected_to_acceptance_gate") is not False:
                _v(out, code, sec, f"experimental {name} connected to acceptance gate")
        else:
            _v(out, code, sec, f"invalid status for {name}: {st}")
    for req in REQUIRED_FLUX_COMPONENTS:
        if req not in seen:
            _v(out, code, sec, f"missing required flux component: {req}")


def _check_waves(manifest: Dict[str, Any], out: List[Dict[str, str]], exp_core: Optional[Dict[str, str]]) -> None:
    sec, code = "merge_waves", "MERGE_WAVE_ORDER_VIOLATION"
    mw = manifest.get(sec)
    if not isinstance(mw, dict):
        _v(out, code, sec, "missing merge_waves")
        return
    prs = mw.get("prs")
    if not isinstance(prs, list) or not prs:
        _v(out, code, sec, "prs must be a non-empty list")
        return
    pr_index: Dict[str, Tuple[int, int]] = {}
    parsed: List[Dict[str, Any]] = []
    for pr in prs:
        if not isinstance(pr, dict) or not _is_str(pr.get("pr_id")):
            _v(out, code, sec, "malformed PR entry")
            continue
        pid, wave, idx = pr["pr_id"], pr.get("wave"), pr.get("order_index")
        if pid in pr_index or wave not in WAVE_RANK or not _is_int(idx) or idx < 0:
            _v(out, code, sec, f"invalid PR metadata: {pid}")
            continue
        role = pr.get("role")
        if role is not None and role != ALLOWED_ROLES_BY_WAVE[wave]:
            _v(out, code, sec, f"PR {pid} role violates Wave {wave}")
        if pr.get("modular_golden_changed") is True and not _is_str(pr.get("golden_update_justification")):
            _v(out, code, sec, f"PR {pid} missing golden_update_justification")
        pr_index[pid] = (WAVE_RANK[wave], idx)
        parsed.append(pr)
    max_rank = -1
    for pr in sorted(parsed, key=lambda x: x["order_index"]):
        rank = WAVE_RANK[pr["wave"]]
        if rank < max_rank:
            _v(out, code, sec, f"PR {pr['pr_id']} wave out of order")
        max_rank = max(max_rank, rank)
        deps = pr.get("depends_on", [])
        if not isinstance(deps, list):
            _v(out, code, sec, f"invalid depends_on: {pr['pr_id']}")
            continue
        for dep in deps:
            if not isinstance(dep, str) or dep not in pr_index:
                _v(out, code, sec, f"unknown dependency {dep}")
                continue
            dr, di = pr_index[dep]
            if dr > rank or (dr == rank and di >= pr["order_index"]):
                _v(out, code, sec, f"PR {pr['pr_id']} depends on later PR {dep}")
    bnds = mw.get("wave_boundaries")
    if not isinstance(bnds, dict):
        _v(out, code, sec, "missing wave_boundaries")
    else:
        for w in ("A", "B", "C"):
            b = bnds.get(w)
            if not isinstance(b, dict):
                _v(out, code, sec, f"missing boundary for Wave {w}")
                continue
            if b.get("tsan_passed") is not True:
                _v(out, code, sec, f"Wave {w} tsan_passed not true")
            if not _is_hex(b.get("tree_sha256"), (40, 64)):
                _v(out, code, sec, f"Wave {w} invalid tree_sha256")
    if mw.get("core_golden_mutated") is True:
        _v(out, "CORE_GOLDEN_MUTATION_FORBIDDEN", sec, "core golden marked mutated")
    exp_g = exp_core if exp_core is not None else mw.get("expected_core_goldens")
    cur_g = mw.get("core_goldens")
    if not isinstance(exp_g, dict) or not isinstance(cur_g, dict) or not exp_g:
        _v(out, "CORE_GOLDEN_MUTATION_FORBIDDEN", sec, "missing core_goldens map")
    else:
        for k, esha in exp_g.items():
            csha = cur_g.get(k)
            if not _is_hex(esha, (64,)) or not _is_hex(csha, (64,)) or csha.lower() != esha.lower():
                _v(out, "CORE_GOLDEN_MUTATION_FORBIDDEN", sec, f"core golden mismatch: {k}")


def _check_interlocks(manifest: Dict[str, Any], out: List[Dict[str, str]]) -> None:
    sec = "interlocks"
    il = manifest.get(sec)
    if not isinstance(il, dict):
        _v(out, "INTERLOCK_VIOLATION", sec, "missing interlocks")
        return
    fa, ua = il.get("degraded_freeze_active"), il.get("upgrade_allowed")
    if not isinstance(fa, bool) or not isinstance(ua, bool):
        _v(out, "INTERLOCK_VIOLATION", sec, "interlock fields must be bool")
    elif fa and ua:
        _v(out, "INTERLOCK_VIOLATION", sec, "upgrade allowed during DegradedFreeze")
    if il.get("utterance_rate_limiter_present") is not True:
        _v(out, "RATE_LIMITER_MISSING", sec, "utterance_rate_limiter_present must be true")


def run_freeze_gate(
    manifest: Dict[str, Any],
    *,
    dry_run: bool = False,
    expected_core_goldens: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    violations: List[Dict[str, str]] = []
    reg_ver = _check_telemetry(manifest, violations)
    _check_flux(manifest, violations)
    _check_waves(manifest, violations, expected_core_goldens)
    _check_interlocks(manifest, violations)
    failed = {v["section"] for v in violations}
    checks = {s: ("FAIL" if s in failed else "PASS") for s in ("telemetry_registry", "flux_status", "merge_waves", "interlocks")}
    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "verdict": "PASS" if not violations else "FAIL",
        "telemetry_registry_schema_version": reg_ver,
        "k_max_speech_tags": K_MAX_SPEECH_TAGS,
        "dry_run": dry_run,
        "checks": checks,
        "violations": violations,
        "input_sha256": canonical_sha256(manifest),
    }
    report["report_sha256"] = canonical_sha256(report)
    return report


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    read_bytes_fn: Callable[[Path], bytes] = read_regular_file_bytes,
    write_fn: Callable[[Path, bytes], None] = atomic_write_0644,
) -> int:
    parser = argparse.ArgumentParser(description="Aurora Bio-AI K-61 Batch 3 Feature Freeze gate.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output")
    parser.add_argument("--dry-run", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2
    try:
        manifest = load_strict_json(read_bytes_fn(Path(args.input)))
        report = run_freeze_gate(manifest, dry_run=bool(args.dry_run))
        encoded = dump_strict_json(report)
        if args.output and not args.dry_run:
            write_fn(Path(args.output), encoded)
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    sys.stdout.write(encoded.decode("ascii"))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
