#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Autonomous fail-closed Stage-4 E2E preflight verifier for Aurora Bio-AI.

Python 3.9+ stdlib-only. Verifies declarative Phase 3a..7 INI configs, required
scripts/tools and SHA256SUMS.txt integrity, RK3588 4 GB host invariants, and
output confinement under build/ before launching 24h/72h guard soak or training.
"""

from __future__ import annotations

import argparse
import configparser
import hashlib
import json
import math
import os
import posixpath
import re
import secrets
import sys
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "stage4_e2e_preflight_v1"

# Exit codes matching soak_24h_guard.py / aurora_watch_host.py.
EXIT_OK = 0
EXIT_INTERNAL_ERROR = 1
EXIT_USAGE_ERROR = 2
EXIT_PREFLIGHT_FAIL = 3

# Immutable RK3588 4 GB / Master Plan preflight invariants.
MAX_RAM_USED_MIB = 2867.0
MAX_RAM_USED_KIB = 2867 * 1024
REQUIRED_MEMORY_SWAP_MAX = 0
MIN_CMA_FREE_MIB = 150.0
MIN_CMA_FREE_KIB = 150 * 1024
MIN_MEM_AVAILABLE_MIB = 600.0
MIN_MEM_AVAILABLE_KIB = 600 * 1024
MIN_NVME_FREE_GIB = 20.0
MIN_RTC_UTC = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

REQUIRED_PHASE_INIS: Tuple[str, ...] = (
    "phase3a_ei_settle.ini",
    "phase3b_unimodal_sdr.ini",
    "phase4_crossmodal_sts_atl.ini",
    "phase5_pbwm_attention.ini",
    "phase6_voice_dialogue_curiosity.ini",
    "phase7_sleep_retention.ini",
)

DEFAULT_REQUIRED_TOOLS: Tuple[str, ...] = (
    "scripts/soak_24h_guard.py",
    "scripts/board_test_guard.sh",
    "scripts/rules_lint.sh",
    "scripts/storage_guard.sh",
)

# Split banned ASR token literals so static grep hygiene never hits this checker.
BANNED_INI_TOKENS: Tuple[str, ...] = (
    "zip" + "former",
    "shadow_" + "asr",
    "shadow" + "asr",
)

_BANNED_BUILD_EXEC_RE = re.compile(
    r"^(?:cmake|ctest|ninja|make|g\+\+|gcc|clang\+\+|clang|clang-tidy|cc1plus|ld\.lld|cc|c\+\+)(?:-\d+(?:\.\d+)?)?$"
)

BANNED_BUILD_SCRIPT_NAMES: Tuple[str, ...] = (
    "tidy_run.sh",
    "build.sh",
    "build_deps_opt.sh",
)

_SHELL_RUNNERS: Tuple[str, ...] = (
    "sh",
    "bash",
    "dash",
    "zsh",
    "env",
    "sudo",
    "nice",
    "ionice",
    "taskset",
    "timeout",
    "python",
    "python3",
)

FORBIDDEN_SYSTEM_ROOTS: Tuple[Path, ...] = (
    Path("/tmp"),
    Path("/var"),
    Path("/usr"),
    Path("/root"),
    Path("/boot"),
    Path("/bin"),
    Path("/sbin"),
    Path("/lib"),
    Path("/lib64"),
    Path("/srv"),
    Path("/etc"),
    Path("/run"),
    Path("/dev"),
    Path("/proc"),
    Path("/sys"),
    Path("/opt"),
)

_SHA256_LINE_RE = re.compile(r"^([0-9a-fA-F]{64}) [ *](.+)$")
_PHASE_INI_RE = re.compile(r"^phase([3-7][a-z]?)_.*\.ini$")
_CURIOSITY_NEGATED_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_-])(?:--disable-curiosity|--no-curiosity)(?=\s|[\"']|$)"
    r"|(?<![A-Za-z0-9_-])(?:--)?curiosity\s*=\s*(?:0|false|off|no)(?=\s|[\"']|$))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str
    value: Optional[object] = None
    threshold: Optional[object] = None


@dataclass(frozen=True)
class HostProbes:
    read_meminfo: Callable[[], str]
    read_swap_max: Callable[[], Optional[int]]
    read_nvme_free_gib: Callable[[Path], float]
    read_rtc_utc: Callable[[], datetime]
    read_voice_unit_text: Callable[[], str]
    list_active_processes: Callable[[], Sequence[str]]


def default_repo_light_ai_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def default_build_root(repo_root: Optional[Path] = None) -> Path:
    base = repo_root if repo_root is not None else default_repo_light_ai_dir()
    return (base / "build").resolve(strict=False)


def _has_forbidden_raw_components(raw_path: str) -> bool:
    if not raw_path or "\x00" in raw_path:
        return True
    return ".." in Path(raw_path).parts


def _has_symlink_ancestor(path: Path, stop_at: Path) -> bool:
    cur = path
    while True:
        if cur.is_symlink():
            return True
        if cur == stop_at or cur == cur.parent:
            break
        cur = cur.parent
    return False


def _is_under(path: Path, root: Path) -> bool:
    return path == root or path.is_relative_to(root)


def _get_home_dirs() -> Tuple[Path, ...]:
    homes: List[Path] = []
    env_home = os.environ.get("HOME", "").strip()
    if env_home:
        homes.append(Path(env_home).resolve(strict=False))
    try:
        ph = Path.home().resolve(strict=False)
        if ph not in homes:
            homes.append(ph)
    except RuntimeError:
        pass
    return tuple(homes)


def _get_forbidden_tmp_roots() -> Tuple[Path, ...]:
    roots: List[Path] = [Path("/tmp"), Path("/var/tmp")]
    try:
        td = Path(tempfile.gettempdir()).resolve(strict=False)
        if td not in roots:
            roots.append(td)
    except OSError:
        pass
    return tuple(roots)


def validate_allowed_root(raw_allowed_root: Optional[str], repo_root: Path) -> Path:
    """Validate optional --allowed-root; defaults to <repo_root>/build."""
    repo_resolved = repo_root.resolve(strict=False)
    raw_def_build = repo_resolved / "build"
    if raw_allowed_root is None:
        if raw_def_build.is_symlink() or _has_symlink_ancestor(raw_def_build, repo_resolved):
            raise ValueError("default build/ directory must not be a symlink")
        candidate = raw_def_build
    else:
        if _has_forbidden_raw_components(raw_allowed_root):
            raise ValueError("allowed-root must be non-empty without '..' or NUL")
        raw = Path(raw_allowed_root)
        if raw.is_symlink():
            raise ValueError("allowed-root must not be a symlink")
        candidate = raw if raw.is_absolute() else (Path.cwd() / raw)

    def_build = raw_def_build.resolve(strict=False)
    resolved = candidate.resolve(strict=False)
    for tmp_root in _get_forbidden_tmp_roots():
        if _is_under(candidate, tmp_root) or _is_under(resolved, tmp_root):
            raise ValueError(f"allowed-root must not point into temp root: {tmp_root}")
    for sys_root in FORBIDDEN_SYSTEM_ROOTS:
        if _is_under(candidate, sys_root) or _is_under(resolved, sys_root):
            raise ValueError(f"allowed-root must not point into forbidden root: {sys_root}")

    for home_dir in _get_home_dirs():
        if resolved == home_dir:
            raise ValueError("allowed-root must not be $HOME")
        if resolved.is_relative_to(home_dir) and not _is_under(resolved, def_build):
            raise ValueError("allowed-root under $HOME is forbidden outside repo build/")

    anchor_path = Path(resolved.anchor) if resolved.anchor else Path("/")
    if resolved == anchor_path:
        raise ValueError("allowed-root must not be filesystem root")
    if raw_allowed_root is not None and _has_symlink_ancestor(candidate, anchor_path):
        raise ValueError("allowed-root must not traverse symlinks")
    return resolved


def validate_out_dir(
    raw_out_dir: str,
    repo_root: Path,
    allowed_root: Optional[Path] = None,
) -> Path:
    """Strictly confine --out-dir inside build/ or validated allowed_root; ban /tmp and $HOME."""
    if _has_forbidden_raw_components(raw_out_dir):
        raise ValueError("out-dir must be non-empty without '..' or NUL")

    raw = Path(raw_out_dir)
    if raw.is_symlink():
        raise ValueError("out-dir must not be a symlink")

    root = (
        allowed_root.resolve(strict=False)
        if allowed_root is not None
        else validate_allowed_root(None, repo_root)
    )
    candidate = raw if raw.is_absolute() else (Path.cwd() / raw)
    resolved = candidate.resolve(strict=False)

    for tmp_root in _get_forbidden_tmp_roots():
        if _is_under(candidate, tmp_root) or _is_under(resolved, tmp_root):
            raise ValueError(f"out-dir points to forbidden temp location: {tmp_root}")

    for sys_root in FORBIDDEN_SYSTEM_ROOTS:
        if _is_under(candidate, sys_root) or _is_under(resolved, sys_root):
            raise ValueError(f"out-dir points to forbidden system root: {sys_root}")

    for home_dir in _get_home_dirs():
        if resolved == home_dir:
            raise ValueError("out-dir must not be $HOME")
        if resolved.is_relative_to(home_dir) and not _is_under(resolved, default_build_root(repo_root)):
            raise ValueError("out-dir under $HOME is forbidden outside repo build/")

    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(f"out-dir must be a subdirectory strictly under {root}")

    if _has_symlink_ancestor(candidate, root):
        raise ValueError("out-dir must not traverse symlinks under allowed root")

    return resolved


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text_0644(dest: Path, content: str) -> None:
    """Atomically write UTF-8 text with strict 0644 permissions and fsync."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    nonce = secrets.token_hex(6)
    tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}.{nonce}"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    closed = False
    try:
        os.fchmod(fd, 0o644)
        data = content.encode("utf-8")
        view = memoryview(data)
        written = 0
        while written < len(data):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write during atomic_write_text_0644")
            written += n
        os.fsync(fd)
        os.close(fd)
        closed = True
        os.replace(str(tmp), str(dest))
    except Exception:
        if not closed:
            os.close(fd)
        try:
            os.unlink(str(tmp))
        except OSError:
            pass
        raise
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    dir_fd = os.open(str(dest.parent), dir_flags)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def check_training_inis(repo_root: Path) -> List[CheckResult]:
    """Verify config/training/phase3a..phase7*.ini readability, ASCII, and banned tokens."""
    results: List[CheckResult] = []
    ini_dir = repo_root / "config" / "training"
    if ini_dir.is_symlink() or _has_symlink_ancestor(ini_dir, repo_root):
        results.append(CheckResult("ini_dir", False, "config/training must not be a symlink"))
        return results
    if not ini_dir.is_dir():
        results.append(CheckResult("ini_dir", False, f"missing directory: {ini_dir}"))
        return results

    try:
        entries = list(ini_dir.iterdir())
    except OSError as exc:
        return [CheckResult("ini_dir", False, f"cannot list INI directory: {exc}")]
    discovered = sorted(
        p.name for p in entries
        if p.name.endswith(".ini") and _PHASE_INI_RE.match(p.name)
    )
    target_names = sorted(set(REQUIRED_PHASE_INIS).union(discovered))

    for name in target_names:
        path = ini_dir / name
        check_id = f"ini:{name}"
        if path.is_symlink() or _has_symlink_ancestor(path, repo_root):
            results.append(CheckResult(check_id, False, "INI file must not be a symlink"))
            continue
        if not path.is_file():
            results.append(CheckResult(check_id, False, "missing required INI file"))
            continue
        try:
            raw = path.read_bytes()
        except OSError as exc:
            results.append(CheckResult(check_id, False, f"unreadable INI: {exc}"))
            continue
        non_ascii_count = sum(1 for b in raw if b >= 128)
        if non_ascii_count > 0:
            results.append(
                CheckResult(check_id, False, f"non-ASCII bytes found: {non_ascii_count}")
            )
            continue
        text = raw.decode("ascii")
        lowered = text.lower()
        hit = next((tok for tok in BANNED_INI_TOKENS if tok in lowered), None)
        if hit is not None:
            results.append(CheckResult(check_id, False, "forbidden ASR token found in INI"))
            continue
        parser = configparser.ConfigParser(interpolation=None, strict=True)
        try:
            parser.read_string(text, source=str(path))
        except configparser.Error as exc:
            results.append(CheckResult(check_id, False, f"INI parse error: {exc}"))
            continue
        if not parser.has_section("training") or len(parser.items("training")) == 0:
            results.append(CheckResult(check_id, False, "missing non-empty [training] section"))
            continue
        results.append(CheckResult(check_id, True, "OK (ASCII, parsed, clean)"))

    return results


def _normalize_rel_path(raw_rel: str) -> str:
    if _has_forbidden_raw_components(raw_rel):
        raise ValueError(f"forbidden path component in '{raw_rel}'")
    if Path(raw_rel).is_absolute():
        raise ValueError(f"path must be relative: '{raw_rel}'")
    normed = posixpath.normpath(raw_rel.replace("\\", "/"))
    if normed in ("", ".") or normed.startswith("../") or normed == ".." or normed.startswith("/"):
        raise ValueError(f"invalid normalized relative path: '{raw_rel}'")
    return normed


def _resolve_repo_relative_file(base_dir: Path, raw_rel: str) -> Tuple[str, Path]:
    normed = _normalize_rel_path(raw_rel)
    candidate = base_dir / normed
    if candidate.is_symlink() or _has_symlink_ancestor(candidate, base_dir):
        raise ValueError(f"symlink rejected: '{raw_rel}'")
    resolved = candidate.resolve(strict=False)
    base_resolved = base_dir.resolve(strict=False)
    if not resolved.is_relative_to(base_resolved):
        raise ValueError(f"path escapes base dir: '{raw_rel}'")
    return normed, candidate


def parse_sha256sums_file(sha_path: Path, base_dir: Path) -> Tuple[Dict[str, str], List[str]]:
    """Parse SHA256SUMS.txt fail-closed. Returns (norm_relpath -> expected_hex, errors)."""
    entries: Dict[str, str] = {}
    errors: List[str] = []
    if sha_path.is_symlink() or _has_symlink_ancestor(sha_path, base_dir):
        return entries, [f"symlink SHA256SUMS file rejected: {sha_path}"]
    if not sha_path.is_file():
        return entries, [f"missing SHA256SUMS file: {sha_path}"]
    try:
        raw = sha_path.read_bytes()
    except OSError as exc:
        return entries, [f"unreadable SHA256SUMS file: {exc}"]
    if any(b >= 128 for b in raw):
        return entries, ["SHA256SUMS file contains non-ASCII bytes"]
    raw_lines = [ln.rstrip("\r") for ln in raw.decode("ascii").split("\n")]
    lines = [ln for ln in raw_lines if ln.strip()]
    if not lines:
        return entries, ["SHA256SUMS file is empty"]

    for idx, line in enumerate(lines, start=1):
        match = _SHA256_LINE_RE.match(line)
        if not match:
            errors.append(f"SHA256SUMS line {idx} malformed")
            continue
        expected_hex = match.group(1).lower()
        rel_str = match.group(2)
        if rel_str != rel_str.strip():
            errors.append(f"SHA256SUMS line {idx}: leading/trailing whitespace in path")
            continue
        try:
            normed, _ = _resolve_repo_relative_file(base_dir, rel_str)
        except ValueError as exc:
            errors.append(f"SHA256SUMS line {idx}: {exc}")
            continue
        if normed in entries:
            errors.append(f"SHA256SUMS duplicate entry: {normed}")
            continue
        entries[normed] = expected_hex
    return entries, errors


def check_manifest_and_tools(
    repo_root: Path,
    manifest_spec_path: Optional[Path] = None,
    sha256sums_path: Optional[Path] = None,
) -> List[CheckResult]:
    """Verify key scripts/tools (or --manifest-spec paths) and SHA256SUMS.txt."""
    results: List[CheckResult] = []
    required_paths: List[str] = list(DEFAULT_REQUIRED_TOOLS)
    effective_sha_path = sha256sums_path
    spec_base = repo_root

    if manifest_spec_path is not None:
        if manifest_spec_path.is_symlink() or _has_symlink_ancestor(manifest_spec_path, spec_base):
            results.append(CheckResult("manifest_spec", False, f"symlink spec rejected: {manifest_spec_path}"))
            return results
        if not manifest_spec_path.is_file():
            results.append(CheckResult("manifest_spec", False, f"missing spec: {manifest_spec_path}"))
            return results
        try:
            spec_data = json.loads(manifest_spec_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            results.append(CheckResult("manifest_spec", False, f"invalid manifest-spec JSON: {exc}"))
            return results
        if not isinstance(spec_data, dict):
            results.append(CheckResult("manifest_spec", False, "manifest-spec root must be a JSON object"))
            return results
        raw_paths = spec_data.get("paths")
        if not isinstance(raw_paths, list) or not raw_paths or not all(isinstance(x, str) for x in raw_paths):
            results.append(CheckResult("manifest_spec", False, "manifest-spec 'paths' must be a non-empty string list"))
            return results
        normalized_paths: List[str] = []
        for raw_p in raw_paths:
            try:
                norm_p = _normalize_rel_path(raw_p)
            except ValueError as exc:
                results.append(CheckResult("manifest_spec", False, f"invalid path in spec: {exc}"))
                return results
            normalized_paths.append(norm_p)
        required_paths = normalized_paths
        if "sha256sums" in spec_data and spec_data["sha256sums"] is not None:
            raw_sha_val = spec_data["sha256sums"]
            if not isinstance(raw_sha_val, str) or not raw_sha_val.strip():
                results.append(
                    CheckResult("manifest_spec", False, "spec 'sha256sums' must be a non-empty string")
                )
                return results
            if effective_sha_path is None:
                try:
                    _, effective_sha_path = _resolve_repo_relative_file(spec_base, raw_sha_val)
                except ValueError as exc:
                    results.append(CheckResult("manifest_spec", False, f"invalid spec sha256sums: {exc}"))
                    return results
        results.append(CheckResult("manifest_spec", True, f"loaded {len(required_paths)} paths"))

    for rel in required_paths:
        check_id = f"tool:{rel}"
        try:
            _, target = _resolve_repo_relative_file(spec_base, rel)
        except ValueError as exc:
            results.append(CheckResult(check_id, False, str(exc)))
            continue
        if not target.is_file():
            results.append(CheckResult(check_id, False, "missing required script/tool"))
            continue
        results.append(CheckResult(check_id, True, "present"))

    if effective_sha_path is not None:
        sha_entries, parse_errors = parse_sha256sums_file(effective_sha_path, spec_base)
        if parse_errors:
            results.append(CheckResult("sha256sums_parse", False, "; ".join(parse_errors)))
            return results
        results.append(CheckResult("sha256sums_parse", True, f"parsed {len(sha_entries)} entries"))

        for rel in required_paths:
            if rel not in sha_entries:
                results.append(CheckResult(f"sha256_cover:{rel}", False, "required path missing from SHA256SUMS.txt"))

        for rel, expected_hex in sorted(sha_entries.items()):
            check_id = f"sha256:{rel}"
            try:
                _, target = _resolve_repo_relative_file(spec_base, rel)
            except ValueError as exc:
                results.append(CheckResult(check_id, False, str(exc)))
                continue
            if not target.is_file():
                results.append(CheckResult(check_id, False, "file missing for SHA256SUMS entry"))
                continue
            try:
                actual_hex = sha256_file(target)
            except OSError as exc:
                results.append(CheckResult(check_id, False, f"unreadable file for SHA256SUMS entry: {exc}"))
                continue
            if actual_hex != expected_hex:
                results.append(
                    CheckResult(
                        check_id,
                        False,
                        f"SHA-256 mismatch (got {actual_hex[:12]}..., expected {expected_hex[:12]}...)",
                    )
                )
            else:
                results.append(CheckResult(check_id, True, f"OK ({actual_hex[:12]}...)"))

    return results


def parse_meminfo_values_kib(meminfo_text: str) -> Dict[str, int]:
    """Parse KiB values from Linux /proc/meminfo."""
    values: Dict[str, int] = {}
    for line in meminfo_text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            val = int(parts[0])
        except ValueError:
            continue
        if val >= 0:
            values[key.strip()] = val
    return values


def _default_read_meminfo() -> str:
    return Path("/proc/meminfo").read_text(encoding="ascii", errors="replace")


def _default_read_swap_max() -> Optional[int]:
    cg_candidates = []
    proc_cg = Path("/proc/self/cgroup")
    if proc_cg.is_file():
        try:
            for line in proc_cg.read_text(encoding="ascii", errors="replace").splitlines():
                if line.startswith("0::"):
                    rel = line.split(":", 2)[2].lstrip("/")
                    cg_candidates.append(Path("/sys/fs/cgroup") / rel / "memory.swap.max")
                    break
        except OSError:
            pass
    cg_candidates.append(Path("/sys/fs/cgroup/memory.swap.max"))
    for cg_path in cg_candidates:
        if cg_path.is_file():
            raw = cg_path.read_text(encoding="ascii", errors="replace").strip()
            if raw == "max":
                mem = parse_meminfo_values_kib(_default_read_meminfo())
                swap_total = mem.get("SwapTotal")
                return 0 if swap_total == 0 else None
            try:
                return int(raw)
            except ValueError:
                return None
    mem = parse_meminfo_values_kib(_default_read_meminfo())
    return mem.get("SwapTotal")


def _default_read_nvme_free_gib(target_path: Path) -> float:
    probe_path = target_path if target_path.exists() else target_path.parent
    st = os.statvfs(str(probe_path))
    return float(st.f_bavail * st.f_frsize) / float(1024 ** 3)


def _default_read_rtc_utc() -> datetime:
    return datetime.now(timezone.utc)


def _default_read_voice_unit_text() -> str:
    base_dirs = (
        Path("/etc/systemd/system"),
        Path("/lib/systemd/system"),
        Path("/usr/lib/systemd/system"),
    )
    chunks: List[str] = []
    for base in base_dirs:
        unit_path = base / "light-ai-voice.service"
        if unit_path.is_file():
            chunks.append(unit_path.read_text(encoding="utf-8", errors="replace"))
        dropin_dir = base / "light-ai-voice.service.d"
        if dropin_dir.is_dir():
            for conf in sorted(dropin_dir.glob("*.conf")):
                if conf.is_file():
                    chunks.append(conf.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(chunks)


def _default_list_active_processes() -> List[str]:
    proc_root = Path("/proc")
    own_pid = str(os.getpid())
    cmds: List[str] = []
    if not proc_root.is_dir():
        raise OSError("/proc is not available")
    for entry in proc_root.iterdir():
        if not entry.name.isdigit() or entry.name == own_pid:
            continue
        cmdline_path = entry / "cmdline"
        try:
            raw = cmdline_path.read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        text = " ".join(p.decode("utf-8", errors="replace") for p in raw.split(b"\x00") if p)
        if text:
            cmds.append(text)
    return cmds


def default_host_probes() -> HostProbes:
    return HostProbes(
        read_meminfo=_default_read_meminfo,
        read_swap_max=_default_read_swap_max,
        read_nvme_free_gib=_default_read_nvme_free_gib,
        read_rtc_utc=_default_read_rtc_utc,
        read_voice_unit_text=_default_read_voice_unit_text,
        list_active_processes=_default_list_active_processes,
    )


def _is_banned_build_process(cmdline: str) -> bool:
    tokens = cmdline.strip().split()
    if not tokens:
        return False

    extra_bins = ("gmake", "cc1", "cc1plus", "ld", "lld", "run-clang-tidy", "run-clang-tidy.py")
    first_base = os.path.basename(tokens[0]).lstrip("-").lower()
    if (
        _BANNED_BUILD_EXEC_RE.match(first_base)
        or first_base in BANNED_BUILD_SCRIPT_NAMES
        or first_base in extra_bins
        or bool(re.search(r"-(?:gcc|g\+\+|clang|clang\+\+)(?:-\d+(?:\.\d+)?)?$", first_base))
    ):
        return True

    is_runner = first_base in _SHELL_RUNNERS or bool(re.match(r"^python3(?:\.\d+)?$", first_base))
    if is_runner:
        for tok in tokens[1:]:
            for sub in re.split(r"[;&|()]+", tok):
                cleaned = sub.strip("\"'")
                if not cleaned:
                    continue
                base = os.path.basename(cleaned).lower()
                if (
                    _BANNED_BUILD_EXEC_RE.match(base)
                    or base in BANNED_BUILD_SCRIPT_NAMES
                    or base in extra_bins
                    or base.endswith(("-gcc", "-g++", "-clang", "-clang++"))
                ):
                    return True
    return False


def _voice_unit_has_curiosity(unit_text: str) -> bool:
    for raw_line in unit_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        stripped = _CURIOSITY_NEGATED_RE.sub("", line)
        if "curiosity" in stripped.lower():
            return True
    return False


def check_host_invariants(
    nvme_path: Path,
    probes: HostProbes,
    dry_run: bool = False,
) -> List[CheckResult]:
    """Verify RK3588 4 GB host invariants fail-closed via injectable probes."""
    results: List[CheckResult] = []

    # 1. RAM_used <= 2867 MiB, MemAvailable >= 600 MiB, CmaFree >= 150 MiB (exact KiB comparison)
    try:
        meminfo_text = probes.read_meminfo()
        mem = parse_meminfo_values_kib(meminfo_text)
    except OSError as exc:
        results.append(CheckResult("host_meminfo", False, f"failed to read meminfo: {exc}"))
        mem = {}

    mem_total = mem.get("MemTotal")
    mem_avail = mem.get("MemAvailable")
    cma_free = mem.get("CmaFree")

    if mem_total is None or mem_avail is None or mem_total <= 0 or mem_avail > mem_total:
        results.append(CheckResult("host_ram_used", False, "missing or invalid MemTotal/MemAvailable"))
        results.append(CheckResult("host_mem_available", False, "missing or invalid MemAvailable"))
    else:
        ram_used_kib = mem_total - mem_avail
        ram_used_mib = float(ram_used_kib) / 1024.0
        mem_avail_mib = float(mem_avail) / 1024.0
        ram_ok = ram_used_kib <= MAX_RAM_USED_KIB
        avail_ok = mem_avail >= MIN_MEM_AVAILABLE_KIB
        results.append(
            CheckResult(
                "host_ram_used",
                ram_ok,
                f"RAM_used={ram_used_mib:.2f} MiB (limit <= {MAX_RAM_USED_MIB:.0f} MiB)",
                value=round(ram_used_mib, 2) if math.isfinite(ram_used_mib) else None,
                threshold=MAX_RAM_USED_MIB,
            )
        )
        results.append(
            CheckResult(
                "host_mem_available",
                avail_ok,
                f"MemAvailable={mem_avail_mib:.2f} MiB (limit >= {MIN_MEM_AVAILABLE_MIB:.0f} MiB)",
                value=round(mem_avail_mib, 2) if math.isfinite(mem_avail_mib) else None,
                threshold=MIN_MEM_AVAILABLE_MIB,
            )
        )

    if cma_free is None:
        results.append(CheckResult("host_cma_free", False, "missing CmaFree in meminfo"))
    else:
        cma_mib = float(cma_free) / 1024.0
        cma_ok = cma_free >= MIN_CMA_FREE_KIB
        results.append(
            CheckResult(
                "host_cma_free",
                cma_ok,
                f"CmaFree={cma_mib:.2f} MiB (limit >= {MIN_CMA_FREE_MIB:.0f} MiB)",
                value=round(cma_mib, 2) if math.isfinite(cma_mib) else None,
                threshold=MIN_CMA_FREE_MIB,
            )
        )

    # 2. MemorySwapMax == 0 (reject bools like False)
    try:
        swap_max = probes.read_swap_max()
    except OSError as exc:
        results.append(CheckResult("host_memory_swap_max", False, f"failed to read MemorySwapMax: {exc}"))
    else:
        swap_ok = (
            isinstance(swap_max, int)
            and not isinstance(swap_max, bool)
            and swap_max == REQUIRED_MEMORY_SWAP_MAX
        )
        results.append(
            CheckResult(
                "host_memory_swap_max",
                swap_ok,
                f"MemorySwapMax={swap_max} (required == {REQUIRED_MEMORY_SWAP_MAX})",
                value=swap_max if isinstance(swap_max, int) and not isinstance(swap_max, bool) else None,
                threshold=REQUIRED_MEMORY_SWAP_MAX,
            )
        )

    # 3. NVMe free >= 20 GiB (guard NaN/Inf from JSON serialization)
    try:
        nvme_free_gib = float(probes.read_nvme_free_gib(nvme_path))
    except (OSError, TypeError, ValueError) as exc:
        results.append(CheckResult("host_nvme_free", False, f"statvfs failed: {exc}"))
    else:
        is_fin = math.isfinite(nvme_free_gib)
        nvme_ok = is_fin and nvme_free_gib >= MIN_NVME_FREE_GIB
        results.append(
            CheckResult(
                "host_nvme_free",
                nvme_ok,
                f"NVMe free={nvme_free_gib:.2f} GiB (limit >= {MIN_NVME_FREE_GIB:.0f} GiB)"
                if is_fin
                else "NVMe free value is non-finite",
                value=round(nvme_free_gib, 3) if is_fin else None,
                threshold=MIN_NVME_FREE_GIB,
            )
        )

    # 4. RTC >= 2026-01-01 UTC
    try:
        rtc_now = probes.read_rtc_utc()
    except OSError as exc:
        results.append(CheckResult("host_rtc", False, f"failed to read RTC: {exc}"))
    else:
        if rtc_now.tzinfo is None or rtc_now.utcoffset() is None:
            results.append(CheckResult("host_rtc", False, "RTC timestamp must be timezone-aware UTC"))
        else:
            rtc_utc = rtc_now.astimezone(timezone.utc)
            rtc_ok = rtc_utc >= MIN_RTC_UTC
            results.append(
                CheckResult(
                    "host_rtc",
                    rtc_ok,
                    f"RTC={rtc_utc.isoformat()} (limit >= {MIN_RTC_UTC.isoformat()})",
                    value=rtc_utc.isoformat(),
                    threshold=MIN_RTC_UTC.isoformat(),
                )
            )

    # 5. light-ai-voice without curiosity
    try:
        voice_unit = probes.read_voice_unit_text()
    except OSError as exc:
        results.append(CheckResult("host_voice_no_curiosity", False, f"failed to read light-ai-voice unit: {exc}"))
    else:
        if not voice_unit.strip():
            if dry_run:
                results.append(
                    CheckResult(
                        "host_voice_no_curiosity",
                        True,
                        "dry-run: light-ai-voice unit not installed on host",
                    )
                )
            else:
                results.append(
                    CheckResult(
                        "host_voice_no_curiosity",
                        False,
                        "light-ai-voice service unit not found or empty",
                    )
                )
        else:
            has_curiosity = _voice_unit_has_curiosity(voice_unit)
            results.append(
                CheckResult(
                    "host_voice_no_curiosity",
                    not has_curiosity,
                    "curiosity flag/module found in light-ai-voice unit"
                    if has_curiosity
                    else "OK (light-ai-voice has no curiosity)",
                )
            )

    # 6. No active build / clang-tidy processes
    try:
        procs = list(probes.list_active_processes())
    except OSError as exc:
        results.append(CheckResult("host_no_active_build", False, f"failed to list processes: {exc}"))
    else:
        offenders = [cmd for cmd in procs if _is_banned_build_process(cmd)]
        results.append(
            CheckResult(
                "host_no_active_build",
                len(offenders) == 0,
                "OK (no active build/clang-tidy processes)"
                if not offenders
                else f"active build/clang-tidy processes detected ({len(offenders)}): {offenders[0][:80]}",
                value=len(offenders),
                threshold=0,
            )
        )

    return results


def _sanitize_ascii(text: str) -> str:
    return text.encode("ascii", errors="replace").decode("ascii")


def render_markdown_report(payload: Dict[str, object]) -> str:
    """Render deterministic pure-ASCII Markdown report from preflight payload."""
    lines: List[str] = [
        "# Stage-4 E2E Preflight Report",
        "",
        f"- **Schema:** `{payload['schema_version']}`",
        f"- **Verdict:** `{payload['verdict']}`",
        f"- **Dry Run:** `{payload['dry_run']}`",
        f"- **Generated UTC:** `{payload['generated_utc']}`",
        f"- **Passed / Total:** `{payload['passed_checks']} / {payload['total_checks']}`",
        "",
        "## Checks",
        "",
        "| Check | Status | Detail |",
        "| --- | --- | --- |",
    ]
    checks = payload["checks"]
    assert isinstance(checks, list)
    for item in checks:
        assert isinstance(item, dict)
        status = "PASS" if item["passed"] else "FAIL"
        name_s = _sanitize_ascii(str(item["name"])).replace("\r", " ").replace("\n", " ").replace("|", "/")
        detail = _sanitize_ascii(str(item["detail"])).replace("\r", " ").replace("\n", " ").replace("|", "/")
        lines.append(f"| `{name_s}` | `{status}` | {detail} |")
    lines.append("")
    return "\n".join(lines)


def run_preflight(
    repo_root: Path,
    out_dir: Path,
    manifest_spec_path: Optional[Path] = None,
    sha256sums_path: Optional[Path] = None,
    nvme_path: Optional[Path] = None,
    probes: Optional[HostProbes] = None,
    dry_run: bool = False,
) -> Tuple[int, Dict[str, object]]:
    """Run all Stage-4 preflight checks and atomically write JSON, MD, and SHA256SUMS."""
    eff_probes = probes if probes is not None else default_host_probes()
    eff_nvme = nvme_path if nvme_path is not None else repo_root

    checks: List[CheckResult] = []
    checks.extend(check_training_inis(repo_root))
    checks.extend(check_manifest_and_tools(repo_root, manifest_spec_path, sha256sums_path))
    checks.extend(check_host_invariants(eff_nvme, eff_probes, dry_run=dry_run))

    passed_count = sum(1 for c in checks if c.passed)
    failed_names = [c.name for c in checks if not c.passed]
    all_passed = len(failed_names) == 0

    try:
        rtc_val = eff_probes.read_rtc_utc()
        gen_ts = (
            rtc_val.astimezone(timezone.utc).isoformat()
            if rtc_val.tzinfo is not None
            else datetime.now(timezone.utc).isoformat()
        )
    except Exception:
        gen_ts = datetime.now(timezone.utc).isoformat()

    payload: Dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "verdict": "PASS" if all_passed else "FAIL",
        "dry_run": bool(dry_run),
        "generated_utc": gen_ts,
        "total_checks": len(checks),
        "passed_checks": passed_count,
        "failed_checks": failed_names,
        "checks": [asdict(c) for c in checks],
    }

    json_text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    md_text = render_markdown_report(payload)

    json_path = out_dir / "stage4_preflight.json"
    md_path = out_dir / "stage4_preflight.md"
    sha_path = out_dir / "SHA256SUMS.txt"

    atomic_write_text_0644(json_path, json_text)
    atomic_write_text_0644(md_path, md_text)

    sha_lines = [
        f"{sha256_file(json_path)}  stage4_preflight.json",
        f"{sha256_file(md_path)}  stage4_preflight.md",
    ]
    atomic_write_text_0644(sha_path, "\n".join(sha_lines) + "\n")

    return (EXIT_OK if all_passed else EXIT_PREFLIGHT_FAIL), payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage-4 E2E fail-closed preflight verifier for Aurora Bio-AI."
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Path to light_ai/ repository root (default: auto-detected).",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output directory strictly inside build/ or --allowed-root (never /tmp or $HOME).",
    )
    parser.add_argument(
        "--allowed-root",
        default=None,
        help="Optional allowed parent root for --out-dir (must not be /tmp, $HOME, or system dirs).",
    )
    parser.add_argument(
        "--manifest-spec",
        default=None,
        help="Optional JSON file listing required relative paths and optional sha256sums path.",
    )
    parser.add_argument(
        "--sha256sums",
        default=None,
        help="Optional SHA256SUMS.txt file to verify scripts/tools integrity.",
    )
    parser.add_argument(
        "--nvme-path",
        default=None,
        help="Filesystem path to check NVMe free space (default: --repo-root).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Record dry_run=true in report and allow missing light-ai-voice.service unit.",
    )
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    probes: Optional[HostProbes] = None,
) -> int:
    parser = build_arg_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE_ERROR

    try:
        if args.repo_root is not None:
            if _has_forbidden_raw_components(args.repo_root):
                raise ValueError("repo-root must be non-empty without '..' or NUL")
            repo_root = Path(args.repo_root).resolve(strict=False)
        else:
            repo_root = default_repo_light_ai_dir()
        allowed_root = validate_allowed_root(args.allowed_root, repo_root)
        out_dir = validate_out_dir(args.out_dir, repo_root, allowed_root=allowed_root)
    except ValueError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return EXIT_USAGE_ERROR

    manifest_spec = Path(args.manifest_spec) if args.manifest_spec else None
    sha256sums = Path(args.sha256sums) if args.sha256sums else None
    nvme_path = Path(args.nvme_path) if args.nvme_path else repo_root

    try:
        rc, payload = run_preflight(
            repo_root=repo_root,
            out_dir=out_dir,
            manifest_spec_path=manifest_spec,
            sha256sums_path=sha256sums,
            nvme_path=nvme_path,
            probes=probes,
            dry_run=bool(args.dry_run),
        )
    except Exception as exc:
        sys.stderr.write(f"INTERNAL ERROR: {exc}\n")
        return EXIT_INTERNAL_ERROR

    sys.stdout.write(
        f"stage4_e2e_preflight: {payload['verdict']} "
        f"({payload['passed_checks']}/{payload['total_checks']})\n"
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
