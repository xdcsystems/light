#!/usr/bin/env python3
"""Batch 3 Golden Smoke Suite (<= 15 min pre-soak fail-closed gate).

Seven fail-closed checks after Batch 3 closure before 6h Soak rehearsal:
  1. config_opt_in_defaults: ewc, schema, fast_predictor_feedback, modular_* strictly false
  2. voice_sdr_identity_and_hygiene: voice_sdr_encoder SHA-256 identity (pre/post 346)
     + zero active zipformer/shadow_asr tails + rules_lint PASS
  3. rt_budget: rt_p99_ms <= 1.0, hot_path_allocs == 0, page_faults == 0
  4. npu_smoke: distilhubert_ms <= 45.0, vocos_ms <= 10.0, nan_inf == 0, npu_core_mask == "CORE_2"
  5. mini_sleep: SLEEP_CONSOLIDATION atomic .bion commit, bion_crc32c_errors == 0, emmc_writes == 0
  6. bg_arbiter: Ch 0..4 present, max_starvation_ticks <= 4, nan_fail_safe == True
  7. aurora_guard_e2e: 14/14 PASS, duration_ms < 200.0
"""

from __future__ import annotations

import argparse
import configparser
import dataclasses
import errno
import json
import math
import os
import re
import secrets
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

SCHEMA_VERSION = "batch3_golden_smoke.v1"
MAX_BUDGET_MINUTES = 15.0

RT_P99_MAX_MS = 1.0
DISTILHUBERT_MAX_MS = 45.0
VOCOS_MAX_MS = 10.0
BG_REQUIRED_CHANNELS = (0, 1, 2, 3, 4)
BG_MAX_STARVATION_TICKS = 4
AURORA_GUARD_REQUIRED_TESTS = 14
AURORA_GUARD_MAX_MS = 200.0

OPT_IN_EXACT_KEYS = frozenset({
    "ewc",
    "ewc_enabled",
    "ewc_sleep_guard",
    "ewc_sleep_guard_enabled",
    "schema",
    "schema_enabled",
    "schema_consolidation",
    "schema_consolidation_enabled",
    "fast_predictor_feedback",
    "fast_predictor_feedback_enabled",
    "bio_modular_cortex",
    "bio_modular_use_opencl",
})
OPT_IN_SECTIONS = frozenset({
    "ewc",
    "ewc_sleep_guard",
    "schema",
    "schema_consolidation",
    "fast_predictor_feedback",
})
FORBIDDEN_VOICE_TAIL_RE = re.compile(r"(zipformer|shadow_asr)", re.IGNORECASE)
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclasses.dataclass(frozen=True)
class CheckResult:
    """Single fail-closed smoke check outcome."""

    name: str
    passed: bool
    reason: str
    metrics: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class SmokeDependencies:
    """Injectable providers for all 7 checks (full DI, zero hidden I/O)."""

    config_dir: Path
    repo_root: Path
    probe_voice_sdr: Callable[[], Mapping[str, Any]]
    probe_rt_budget: Callable[[], Mapping[str, Any]]
    probe_npu_smoke: Callable[[], Mapping[str, Any]]
    probe_mini_sleep: Callable[[], Mapping[str, Any]]
    probe_bg_arbiter: Callable[[], Mapping[str, Any]]
    probe_aurora_guard: Callable[[], Mapping[str, Any]]
    run_rules_lint: Callable[[Path], tuple[bool, str]]
    clock_utc_iso: Callable[[], str]
    voice_tail_scan_roots: tuple[Path, ...] | None = None


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_opt_in_key(section: str, key: str) -> bool:
    k = key.strip().lower().replace("-", "_")
    s = section.strip().lower().replace("-", "_")
    if k in OPT_IN_EXACT_KEYS:
        return True
    if k.startswith("modular_"):
        return True
    if s in OPT_IN_SECTIONS and k == "enabled":
        return True
    if s.startswith("modular") and k == "enabled":
        return True
    return False


def check_config_opt_in_defaults(config_dir: Path) -> CheckResult:
    """Check 1: verify all opt-in flags in config/*.ini are strictly false by default."""
    if not config_dir.is_dir():
        return CheckResult(
            name="config_opt_in_defaults",
            passed=False,
            reason=f"config_dir missing: {config_dir}",
            metrics={"files_scanned": 0, "violations": []},
        )
    ini_files = sorted(config_dir.rglob("*.ini"))
    if not ini_files:
        return CheckResult(
            name="config_opt_in_defaults",
            passed=False,
            reason="no .ini config profiles found",
            metrics={"files_scanned": 0, "violations": []},
        )
    violations: list[str] = []
    checked_keys = 0
    for ini_path in ini_files:
        parser = configparser.ConfigParser(interpolation=None)
        try:
            text = ini_path.read_text(encoding="utf-8-sig")
            try:
                parser.read_string(text)
            except configparser.MissingSectionHeaderError:
                parser = configparser.ConfigParser(interpolation=None)
                parser.read_string("[__root__]\n" + text)
        except (OSError, UnicodeDecodeError, configparser.Error) as exc:
            violations.append(f"{ini_path.name}: parse_error={exc}")
            continue
        for section in parser.sections():
            for key, raw_val in parser.items(section):
                if not _is_opt_in_key(section, key):
                    continue
                checked_keys += 1
                val = raw_val.strip().lower()
                if val != "false":
                    rel = ini_path.relative_to(config_dir).as_posix()
                    violations.append(f"{rel}:[{section}].{key}={raw_val.strip()!r}")
    passed = len(violations) == 0
    reason = "all opt-in flags strictly false" if passed else f"opt-in violations: {len(violations)}"
    return CheckResult(
        name="config_opt_in_defaults",
        passed=passed,
        reason=reason,
        metrics={
            "files_scanned": len(ini_files),
            "opt_in_keys_checked": checked_keys,
            "violations": violations,
        },
    )


def _scan_forbidden_voice_tails(scan_roots: Sequence[Path]) -> list[str]:
    hits: list[str] = []
    if not scan_roots:
        return ["missing_scan_roots"]
    for root in scan_roots:
        if not root.exists():
            hits.append(f"missing_scan_root:{root}")
            continue
        paths = [root] if root.is_file() else sorted(root.rglob("*"))
        for path in paths:
            if not path.is_file() or path.suffix.lower() not in {".ini", ".hpp", ".cpp", ".h", ".c", ".py"}:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                hits.append(f"{path.name}: unreadable")
                continue
            for idx, line in enumerate(text.splitlines(), start=1):
                if FORBIDDEN_VOICE_TAIL_RE.search(line):
                    hits.append(f"{path.name}:{idx}")
                    if len(hits) >= 20:
                        return hits
    return hits


def check_voice_sdr_identity_and_hygiene(
    repo_root: Path,
    probe: Mapping[str, Any],
    run_rules_lint: Callable[[Path], tuple[bool, str]],
    scan_roots: Sequence[Path] | None = None,
    config_dir: Path | None = None,
) -> CheckResult:
    """Check 2: voice_sdr_encoder SHA-256 identity (pre/post 346) + zero zipformer/shadow_asr tails."""
    pre_hash = str(probe.get("pre_346_sha256", "")).strip().lower()
    post_hash = str(probe.get("post_346_sha256", "")).strip().lower()
    if scan_roots is not None:
        effective_roots: list[Path] = list(scan_roots)
    else:
        cfg_root = config_dir if config_dir is not None else (repo_root / "light_ai" / "config")
        effective_roots = [cfg_root]
    tail_hits = _scan_forbidden_voice_tails(effective_roots)
    lint_ok, lint_detail = run_rules_lint(repo_root)

    valid_hashes = bool(SHA256_HEX_RE.match(pre_hash)) and bool(SHA256_HEX_RE.match(post_hash))
    hash_match = valid_hashes and (pre_hash == post_hash)
    passed = hash_match and (len(tail_hits) == 0) and bool(lint_ok)

    reasons: list[str] = []
    if not valid_hashes:
        reasons.append("missing_or_invalid_voice_sdr_sha256")
    elif not hash_match:
        reasons.append("voice_sdr_encoder_hash_mismatch")
    if tail_hits:
        reasons.append(f"forbidden_tails={len(tail_hits)}")
    if not lint_ok:
        reasons.append(f"rules_lint_failed:{lint_detail}")

    return CheckResult(
        name="voice_sdr_identity_and_hygiene",
        passed=passed,
        reason="ok" if passed else "; ".join(reasons),
        metrics={
            "pre_346_sha256": pre_hash,
            "post_346_sha256": post_hash,
            "hash_match": hash_match,
            "forbidden_tail_hits": tail_hits,
            "rules_lint_ok": bool(lint_ok),
        },
    )


def check_rt_budget(probe: Mapping[str, Any]) -> CheckResult:
    """Check 3: RT budget (rt_p99_ms <= 1.0, hot_path_allocs == 0, page_faults == 0)."""
    p99 = probe.get("rt_p99_ms")
    allocs = probe.get("hot_path_allocs")
    faults = probe.get("page_faults")

    valid = _is_finite_number(p99) and _is_strict_int(allocs) and _is_strict_int(faults)
    passed = (
        valid
        and (0.0 <= float(p99) <= RT_P99_MAX_MS)
        and (int(allocs) == 0)
        and (int(faults) == 0)
    )
    reason = "ok" if passed else (
        f"rt_p99_ms={p99}, hot_path_allocs={allocs}, page_faults={faults}"
    )
    return CheckResult(
        name="rt_budget",
        passed=passed,
        reason=reason,
        metrics={"rt_p99_ms": p99, "hot_path_allocs": allocs, "page_faults": faults},
    )


def check_npu_smoke(probe: Mapping[str, Any]) -> CheckResult:
    """Check 4: NPU smoke (DistilHuBERT <= 45ms, Vocos <= 10ms, nan_inf == 0, CORE_2 only)."""
    hubert = probe.get("distilhubert_ms")
    vocos = probe.get("vocos_ms")
    nan_inf = probe.get("nan_inf")
    mask = str(probe.get("npu_core_mask", "")).strip().lower()

    valid = _is_finite_number(hubert) and _is_finite_number(vocos) and _is_strict_int(nan_inf)
    mask_ok = mask == "core_2"
    passed = (
        valid
        and (0.0 <= float(hubert) <= DISTILHUBERT_MAX_MS)
        and (0.0 <= float(vocos) <= VOCOS_MAX_MS)
        and (int(nan_inf) == 0)
        and mask_ok
    )
    reason = "ok" if passed else (
        f"distilhubert_ms={hubert}, vocos_ms={vocos}, nan_inf={nan_inf}, npu_core_mask={mask!r}"
    )
    return CheckResult(
        name="npu_smoke",
        passed=passed,
        reason=reason,
        metrics={
            "distilhubert_ms": hubert,
            "vocos_ms": vocos,
            "nan_inf": nan_inf,
            "npu_core_mask": mask,
        },
    )


def check_mini_sleep(probe: Mapping[str, Any]) -> CheckResult:
    """Check 5: mini-sleep (SLEEP_CONSOLIDATION, atomic .bion, CRC32C == 0, eMMC writes == 0)."""
    phase = str(probe.get("phase", "")).strip()
    atomic = probe.get("atomic_bion_commit")
    crc_err = probe.get("bion_crc32c_errors")
    emmc = probe.get("emmc_writes")

    valid = isinstance(atomic, bool) and _is_strict_int(crc_err) and _is_strict_int(emmc)
    passed = (
        valid
        and (phase == "SLEEP_CONSOLIDATION")
        and (atomic is True)
        and (int(crc_err) == 0)
        and (int(emmc) == 0)
    )
    reason = "ok" if passed else (
        f"phase={phase!r}, atomic={atomic}, crc32c_errors={crc_err}, emmc_writes={emmc}"
    )
    return CheckResult(
        name="mini_sleep",
        passed=passed,
        reason=reason,
        metrics={
            "phase": phase,
            "atomic_bion_commit": atomic,
            "bion_crc32c_errors": crc_err,
            "emmc_writes": emmc,
        },
    )


def check_bg_arbiter(probe: Mapping[str, Any]) -> CheckResult:
    """Check 6: BG arbiter (Ch 0..4, anti-starvation <= 4 ticks, NaN fail-safe)."""
    channels = probe.get("channels_present")
    starve = probe.get("max_starvation_ticks")
    nan_safe = probe.get("nan_fail_safe")

    ch_ok = (
        isinstance(channels, (list, tuple))
        and all(_is_strict_int(c) for c in channels)
        and tuple(sorted(set(channels))) == BG_REQUIRED_CHANNELS
    )
    valid = ch_ok and _is_strict_int(starve) and isinstance(nan_safe, bool)
    passed = valid and (0 <= int(starve) <= BG_MAX_STARVATION_TICKS) and (nan_safe is True)
    reason = "ok" if passed else (
        f"channels={channels}, max_starvation_ticks={starve}, nan_fail_safe={nan_safe}"
    )
    return CheckResult(
        name="bg_arbiter",
        passed=passed,
        reason=reason,
        metrics={
            "channels_present": list(channels) if isinstance(channels, (list, tuple)) else channels,
            "max_starvation_ticks": starve,
            "nan_fail_safe": nan_safe,
        },
    )


def check_aurora_guard_e2e(probe: Mapping[str, Any]) -> CheckResult:
    """Check 7: aurora-guard E2E (14/14 PASS, duration_ms < 200.0)."""
    passed_cnt = probe.get("passed")
    total_cnt = probe.get("total")
    dur_ms = probe.get("duration_ms")

    valid = _is_strict_int(passed_cnt) and _is_strict_int(total_cnt) and _is_finite_number(dur_ms)
    passed = (
        valid
        and (int(total_cnt) == AURORA_GUARD_REQUIRED_TESTS)
        and (int(passed_cnt) == AURORA_GUARD_REQUIRED_TESTS)
        and (0.0 <= float(dur_ms) < AURORA_GUARD_MAX_MS)
    )
    reason = "ok" if passed else (
        f"passed={passed_cnt}/{total_cnt}, duration_ms={dur_ms}"
    )
    return CheckResult(
        name="aurora_guard_e2e",
        passed=passed,
        reason=reason,
        metrics={"passed": passed_cnt, "total": total_cnt, "duration_ms": dur_ms},
    )


def write_json_atomic(target: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write JSON artifact with O_NOFOLLOW, 0644 mode, and fsync."""
    if target.is_symlink():
        raise ValueError(f"refusing to overwrite symlink: {target}")
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    def _sanitize_json(obj: Any) -> Any:
        if isinstance(obj, float) and not math.isfinite(obj):
            return None
        if isinstance(obj, Mapping):
            return {str(k): _sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_sanitize_json(v) for v in obj]
        return obj

    data = (json.dumps(_sanitize_json(payload), indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")

    open_flags = (
        os.O_WRONLY | os.O_CREAT | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    fd = -1
    tmp_path: Path | None = None
    last_exc: FileExistsError | None = None
    for _ in range(16):
        cand = parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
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
        try:
            view = memoryview(data)
            written = 0
            while written < len(data):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("short write during write_json_atomic")
                written += n
            os.fchmod(fd, 0o644)
            os.fsync(fd)
        finally:
            os.close(fd)
        if target.is_symlink():
            raise ValueError(f"refusing to replace symlink: {target}")
        os.replace(str(tmp_path), str(target))
        dir_flags = (
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        dir_fd = os.open(str(parent), dir_flags)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _default_rules_lint(repo_root: Path) -> tuple[bool, str]:
    script = repo_root / "light_ai" / "scripts" / "rules_lint.sh"
    if not script.is_file():
        return False, f"missing:{script}"
    try:
        proc = subprocess.run(
            ["bash", str(script)],
            cwd=str(repo_root / "light_ai"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"rules_lint_exec_error:{exc}"
    combined = (proc.stderr if proc.returncode != 0 and proc.stderr.strip() else (proc.stdout or proc.stderr)).strip()
    detail = combined.splitlines()[-1] if combined else ""
    return proc.returncode == 0, detail



def _unconfigured_probe(name: str) -> Callable[[], Mapping[str, Any]]:
    def _fail() -> Mapping[str, Any]:
        return {"error": f"live probe not supplied for {name}; pass --probe-json or --dry-run"}

    return _fail


def build_dry_run_dependencies(repo_root: Path, config_dir: Path | None = None) -> SmokeDependencies:
    """Deterministic passing dependencies for --dry-run without touching hardware."""
    dummy_hash = "a" * 64
    cfg = config_dir if config_dir is not None else (repo_root / "light_ai" / "config")
    return SmokeDependencies(
        config_dir=cfg,
        repo_root=repo_root,
        probe_voice_sdr=lambda: {
            "pre_346_sha256": dummy_hash,
            "post_346_sha256": dummy_hash,
        },
        probe_rt_budget=lambda: {
            "rt_p99_ms": 0.42,
            "hot_path_allocs": 0,
            "page_faults": 0,
        },
        probe_npu_smoke=lambda: {
            "distilhubert_ms": 41.8,
            "vocos_ms": 6.4,
            "nan_inf": 0,
            "npu_core_mask": "CORE_2",
        },
        probe_mini_sleep=lambda: {
            "phase": "SLEEP_CONSOLIDATION",
            "atomic_bion_commit": True,
            "bion_crc32c_errors": 0,
            "emmc_writes": 0,
        },
        probe_bg_arbiter=lambda: {
            "channels_present": [0, 1, 2, 3, 4],
            "max_starvation_ticks": 2,
            "nan_fail_safe": True,
        },
        probe_aurora_guard=lambda: {
            "passed": 14,
            "total": 14,
            "duration_ms": 84.5,
        },
        run_rules_lint=lambda _root: (True, "dry-run"),
        clock_utc_iso=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )


def build_probe_json_dependencies(
    repo_root: Path,
    probe_data: Mapping[str, Any],
    config_dir: Path | None = None,
) -> SmokeDependencies:
    """Build dependencies from a pre-collected JSON probe bundle (fail-closed on missing sections)."""
    if config_dir is not None:
        cfg_dir = config_dir
    else:
        cfg_override = probe_data.get("config_dir")
        cfg_dir = Path(cfg_override) if isinstance(cfg_override, str) and cfg_override else (repo_root / "light_ai" / "config")

    def _section(key: str) -> Callable[[], Mapping[str, Any]]:
        def _get() -> Mapping[str, Any]:
            sec = probe_data.get(key)
            return sec if isinstance(sec, Mapping) else {}

        return _get

    return SmokeDependencies(
        config_dir=cfg_dir,
        repo_root=repo_root,
        probe_voice_sdr=_section("voice_sdr"),
        probe_rt_budget=_section("rt_budget"),
        probe_npu_smoke=_section("npu_smoke"),
        probe_mini_sleep=_section("mini_sleep"),
        probe_bg_arbiter=_section("bg_arbiter"),
        probe_aurora_guard=_section("aurora_guard"),
        run_rules_lint=_default_rules_lint,
        clock_utc_iso=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )


def run_golden_smoke(deps: SmokeDependencies, dry_run: bool = False) -> dict[str, Any]:
    """Execute all 7 fail-closed Batch 3 smoke checks and return machine-readable report."""
    checks = [
        check_config_opt_in_defaults(deps.config_dir),
        check_voice_sdr_identity_and_hygiene(
            deps.repo_root,
            deps.probe_voice_sdr(),
            deps.run_rules_lint,
            scan_roots=deps.voice_tail_scan_roots,
            config_dir=deps.config_dir,
        ),
        check_rt_budget(deps.probe_rt_budget()),
        check_npu_smoke(deps.probe_npu_smoke()),
        check_mini_sleep(deps.probe_mini_sleep()),
        check_bg_arbiter(deps.probe_bg_arbiter()),
        check_aurora_guard_e2e(deps.probe_aurora_guard()),
    ]
    failed = [c.name for c in checks if not c.passed]
    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": deps.clock_utc_iso(),
        "dry_run": bool(dry_run),
        "budget_minutes_max": MAX_BUDGET_MINUTES,
        "verdict": "PASS" if not failed else "FAIL",
        "passed_count": len(checks) - len(failed),
        "total_count": len(checks),
        "failed_checks": failed,
        "checks": [dataclasses.asdict(c) for c in checks],
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch 3 Golden Smoke Suite (fail-closed pre-soak gate)")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config-dir", type=Path, default=None)
    parser.add_argument("--probe-json", type=Path, default=None, help="JSON file with collected probe metrics")
    parser.add_argument("--dry-run", action="store_true", help="Run with deterministic synthetic passing probes")
    parser.add_argument("--out-json", type=Path, default=None, help="Atomic JSON artifact output path")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        deps = build_dry_run_dependencies(args.repo_root, args.config_dir)
    elif args.probe_json is not None:
        try:
            raw = json.loads(args.probe_json.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            sys.stderr.write(f"batch3_golden_smoke: failed to read --probe-json: {exc}\n")
            return 2
        if not isinstance(raw, Mapping):
            sys.stderr.write("batch3_golden_smoke: --probe-json root must be a JSON object\n")
            return 2
        deps = build_probe_json_dependencies(args.repo_root, raw, args.config_dir)
    else:
        cfg_dir = args.config_dir if args.config_dir is not None else (args.repo_root / "light_ai" / "config")
        deps = SmokeDependencies(
            config_dir=cfg_dir,
            repo_root=args.repo_root,
            probe_voice_sdr=_unconfigured_probe("voice_sdr"),
            probe_rt_budget=_unconfigured_probe("rt_budget"),
            probe_npu_smoke=_unconfigured_probe("npu_smoke"),
            probe_mini_sleep=_unconfigured_probe("mini_sleep"),
            probe_bg_arbiter=_unconfigured_probe("bg_arbiter"),
            probe_aurora_guard=_unconfigured_probe("aurora_guard"),
            run_rules_lint=_default_rules_lint,
            clock_utc_iso=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    report = run_golden_smoke(deps, dry_run=args.dry_run)
    if args.out_json is not None:
        write_json_atomic(args.out_json, report)
    sys.stdout.write(
        f"RESULT: {report['verdict']} batch3_golden_smoke "
        f"passed={report['passed_count']}/{report['total_count']}\n"
    )
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
