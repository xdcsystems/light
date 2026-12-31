#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pre-batch .bion snapshot and rollback wrapper (W1-3a).

Reuses scripts/approve_genome.sh --restore for A/B slot quarantine and
promotion, bio_live_upgrade_manager.py watchdog verdicts, and
run_day0_t3_burnin.py NVMe / no-/tmp / no-symlink / no-eMMC guards.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import re
import stat
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_day0_t3_burnin import (  # noqa: E402
    default_run_bion_inspect,
    read_block_major,
    validate_no_tmp_and_no_symlink,
    verify_paths_not_on_device_major,
)

EXIT_OK = 0
EXIT_INTERNAL_ERROR = 1
EXIT_USAGE_ERROR = 2
EXIT_GATE_FAIL = 3

SCHEMA_VERSION = 1
DEFAULT_EMMC_DEV = "mmcblk0"
DEFAULT_SYS_BLOCK_ROOT = Path("/sys/block")
DEFAULT_APPROVE_SCRIPT = SCRIPT_DIR / "approve_genome.sh"
HASH_CHUNK_BYTES = 1024 * 1024
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SAFE_PKG_ID_RE = re.compile(r"^[A-Za-z0-9._:@/-]+$")


class RollbackError(RuntimeError):
    """Fail-closed operational or validation error."""

    def __init__(self, message: str, exit_code: int = EXIT_GATE_FAIL) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _reject_dup_keys(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise RollbackError(f"duplicate JSON key: {k!r}", EXIT_GATE_FAIL)
        out[k] = v
    return out


def _reject_non_finite(token: str) -> Any:
    raise RollbackError(f"non-finite JSON constant rejected: {token!r}", EXIT_GATE_FAIL)


def _loads_strict_json_no_dups(raw: str) -> Any:
    try:
        return json.loads(
            raw,
            object_pairs_hook=_reject_dup_keys,
            parse_constant=_reject_non_finite,
        )
    except RollbackError:
        raise
    except ValueError as exc:
        raise RollbackError(f"invalid JSON: {exc}", EXIT_GATE_FAIL) from exc


def _verify_sha256_hex(val: Any, label: str) -> str:
    if not isinstance(val, str) or not SHA256_RE.fullmatch(val):
        raise RollbackError(f"{label} must be 64 lowercase hex chars, got {val!r}", EXIT_GATE_FAIL)
    return val


def _verify_pkg_id(val: Any, label: str = "curator_package_id") -> str:
    if not isinstance(val, str):
        raise RollbackError(f"{label} must be a non-empty string", EXIT_USAGE_ERROR)
    cleaned = val.strip()
    if not cleaned or ".." in cleaned or not SAFE_PKG_ID_RE.fullmatch(cleaned):
        raise RollbackError(f"invalid {label}: {val!r}", EXIT_USAGE_ERROR)
    return cleaned


def _validate_path_safe(path: Path, label: str) -> Path:
    try:
        return validate_no_tmp_and_no_symlink(path, label)
    except ValueError as exc:
        raise RollbackError(str(exc), EXIT_GATE_FAIL) from exc


def _deepest_existing_ancestor(path: Path) -> Path:
    cur = path if path.is_absolute() else (Path.cwd() / path)
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return cur


def _is_strictly_outside(a: Path, b: Path) -> bool:
    ra = os.path.realpath(str(a))
    rb = os.path.realpath(str(b))
    try:
        common = os.path.commonpath([ra, rb])
    except ValueError:
        return True
    return common != ra and common != rb


def _ensure_not_on_emmc(
    path: Path,
    label: str,
    *,
    sys_block_root: Path = DEFAULT_SYS_BLOCK_ROOT,
    emmc_dev: str = DEFAULT_EMMC_DEV,
    allow_missing_emmc_dev: bool = False,
) -> None:
    if not emmc_dev or "/" in emmc_dev or "\\" in emmc_dev or emmc_dev in (".", ".."):
        raise RollbackError(f"invalid --emmc-dev device name: {emmc_dev!r}", EXIT_USAGE_ERROR)
    dev_file = sys_block_root / emmc_dev / "dev"
    if not dev_file.exists():
        if allow_missing_emmc_dev:
            return
        raise RollbackError(
            f"eMMC device descriptor missing under {sys_block_root}: {emmc_dev}",
            EXIT_GATE_FAIL,
        )
    try:
        emmc_major = read_block_major(sys_block_root, emmc_dev)
        probe = _deepest_existing_ancestor(path)
        verify_paths_not_on_device_major((probe,), emmc_major, required_paths=())
    except (RuntimeError, ValueError, OSError) as exc:
        raise RollbackError(f"eMMC write guard rejected {label} ({path}): {exc}", EXIT_GATE_FAIL) from exc


def _check_nvme_output_dir(
    out_dir: Path,
    label: str,
    *,
    slot_dir: Optional[Path] = None,
    sys_block_root: Path = DEFAULT_SYS_BLOCK_ROOT,
    emmc_dev: str = DEFAULT_EMMC_DEV,
    allow_missing_emmc_dev: bool = False,
) -> Path:
    checked = _validate_path_safe(out_dir, label)
    if slot_dir is not None:
        _validate_path_safe(slot_dir, "slot_dir")
        if not _is_strictly_outside(checked, slot_dir):
            raise RollbackError(
                f"{label} ({checked}) must be strictly outside slot_dir ({slot_dir})",
                EXIT_GATE_FAIL,
            )
    _ensure_not_on_emmc(
        checked,
        label,
        sys_block_root=sys_block_root,
        emmc_dev=emmc_dev,
        allow_missing_emmc_dev=allow_missing_emmc_dev,
    )
    return checked


def _read_regular_text_nofollow(path: Path, label: str) -> str:
    checked = _validate_path_safe(path, label)
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(str(checked), flags)
    except OSError as exc:
        raise RollbackError(f"failed to open {label} ({checked}): {exc}", EXIT_GATE_FAIL) from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RollbackError(f"{label} must be a regular non-symlink file: {checked}", EXIT_GATE_FAIL)
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = -1
            return fh.read()
    except (OSError, UnicodeDecodeError) as exc:
        raise RollbackError(f"failed to read {label} ({checked}): {exc}", EXIT_GATE_FAIL) from exc
    finally:
        if fd >= 0:
            os.close(fd)


def _sha256_file_nofollow(path: Path, label: str, *, require_nonempty: bool = False) -> str:
    checked = _validate_path_safe(path, label)
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(str(checked), flags)
    except OSError as exc:
        raise RollbackError(f"failed to open {label} ({checked}): {exc}", EXIT_GATE_FAIL) from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RollbackError(f"{label} is not a regular file: {checked}", EXIT_GATE_FAIL)
        if require_nonempty and st.st_size == 0:
            raise RollbackError(f"{label} must not be empty (0 bytes): {checked}", EXIT_GATE_FAIL)
        hasher = hashlib.sha256()
        while True:
            chunk = os.read(fd, HASH_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
        return hasher.hexdigest().lower()
    finally:
        os.close(fd)


def _fsync_dir(dir_path: Path) -> None:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    dfd = os.open(str(dir_path), flags)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def _atomic_write_bytes(path: Path, data: bytes, mode: int = 0o644) -> str:
    _validate_path_safe(path, "output_file")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{secrets.token_hex(8)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(str(tmp), flags, mode)
    try:
        os.fchmod(fd, mode)
        view = memoryview(data)
        pos = 0
        while pos < len(data):
            n = os.write(fd, view[pos:])
            if n <= 0:
                raise OSError("short write")
            pos += n
        os.fsync(fd)
    except Exception:
        os.close(fd)
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    os.close(fd)
    os.replace(str(tmp), str(path))
    _fsync_dir(path.parent)
    return hashlib.sha256(data).hexdigest().lower()


def _atomic_copy_readonly_verified(src: Path, dst: Path, expected_sha: str) -> None:
    _validate_path_safe(dst, "snapshot_bion")
    if dst.exists() or dst.is_symlink():
        existing_sha = _sha256_file_nofollow(dst, "existing_snapshot_bion")
        if existing_sha == expected_sha:
            return
        raise RollbackError(
            f"existing snapshot {dst} has SHA-256 {existing_sha} != expected {expected_sha}",
            EXIT_GATE_FAIL,
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}.{secrets.token_hex(8)}"
    rflags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    wflags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    rfd = os.open(str(src), rflags)
    try:
        if not stat.S_ISREG(os.fstat(rfd).st_mode):
            raise RollbackError(f"source_bion is not a regular file: {src}", EXIT_GATE_FAIL)
        wfd = os.open(str(tmp), wflags, 0o444)
        try:
            hasher = hashlib.sha256()
            while True:
                chunk = os.read(rfd, HASH_CHUNK_BYTES)
                if not chunk:
                    break
                hasher.update(chunk)
                view = memoryview(chunk)
                pos = 0
                while pos < len(chunk):
                    n = os.write(wfd, view[pos:])
                    if n <= 0:
                        raise OSError("short write")
                    pos += n
            actual_sha = hasher.hexdigest().lower()
            if actual_sha != expected_sha:
                raise RollbackError(
                    f"source_bion changed during copy ({actual_sha} != {expected_sha})",
                    EXIT_GATE_FAIL,
                )
            os.fchmod(wfd, 0o444)
            os.fsync(wfd)
        except Exception:
            os.close(wfd)
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
        os.close(wfd)
    finally:
        os.close(rfd)
    os.replace(str(tmp), str(dst))
    _fsync_dir(dst.parent)
    post_sha = _sha256_file_nofollow(dst, "snapshot_bion", require_nonempty=True)
    if post_sha != expected_sha:
        raise RollbackError(
            f"post-copy snapshot SHA-256 mismatch: {post_sha} != {expected_sha}",
            EXIT_GATE_FAIL,
        )


def _write_json_with_sha256_sidecar(path: Path, payload: Dict[str, Any]) -> Tuple[str, Path]:
    raw = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=True) + "\n").encode("utf-8")
    digest = _atomic_write_bytes(path, raw, mode=0o644)
    sidecar = Path(f"{path}.sha256")
    _atomic_write_bytes(sidecar, f"{digest}  {path.name}\n".encode("utf-8"), mode=0o644)
    return digest, sidecar


def _validate_exec_bin(raw: str, label: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise RollbackError(f"{label} must be a non-empty path", EXIT_USAGE_ERROR)
    p = Path(raw)
    if not p.is_absolute():
        raise RollbackError(f"{label} must be an absolute path: {raw}", EXIT_USAGE_ERROR)
    checked = _validate_path_safe(p, label)
    try:
        st = os.lstat(str(checked))
    except OSError as exc:
        raise RollbackError(f"{label} not found ({checked}): {exc}", EXIT_GATE_FAIL) from exc
    if not stat.S_ISREG(st.st_mode):
        raise RollbackError(f"{label} must be a regular non-symlink file: {checked}", EXIT_GATE_FAIL)
    if not os.access(str(checked), os.X_OK):
        raise RollbackError(f"{label} is not executable: {checked}", EXIT_GATE_FAIL)
    return str(checked)


def run_snapshot(
    *,
    source_bion: Path,
    snapshot_dir: Path,
    curator_package_id: str,
    slot_dir: Path,
    bion_inspect_bin: Optional[str] = None,
    schema_hash: str = "",
    sys_block_root: Path = DEFAULT_SYS_BLOCK_ROOT,
    emmc_dev: str = DEFAULT_EMMC_DEV,
    allow_missing_emmc_dev: bool = False,
) -> Dict[str, Any]:
    pkg_id = _verify_pkg_id(curator_package_id)
    src_checked = _validate_path_safe(source_bion, "source_bion")
    snap_dir = _check_nvme_output_dir(
        snapshot_dir,
        "snapshot_dir",
        slot_dir=slot_dir,
        sys_block_root=sys_block_root,
        emmc_dev=emmc_dev,
        allow_missing_emmc_dev=allow_missing_emmc_dev,
    )
    src_sha = _sha256_file_nofollow(src_checked, "source_bion", require_nonempty=True)
    if bion_inspect_bin:
        inspect_bin_checked = _validate_exec_bin(bion_inspect_bin, "bion_inspect_bin")
        try:
            rc = default_run_bion_inspect(inspect_bin_checked, src_checked, schema_hash=schema_hash)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RollbackError(f"bion_inspect execution error: {exc}", EXIT_GATE_FAIL) from exc
        if rc != 0:
            raise RollbackError(f"bion_inspect failed with rc={rc} on {src_checked}", EXIT_GATE_FAIL)

    snap_dir.mkdir(parents=True, exist_ok=True)
    _ensure_not_on_emmc(snap_dir, "snapshot_dir", sys_block_root=sys_block_root, emmc_dev=emmc_dev, allow_missing_emmc_dev=allow_missing_emmc_dev)
    manifest_path = snap_dir / "snapshot_manifest.json"
    if manifest_path.exists() or manifest_path.is_symlink():
        existing_doc = _load_snapshot_manifest(manifest_path)
        if (
            existing_doc["curator_package_id"] != pkg_id
            or existing_doc["snapshot_sha256"] != src_sha
        ):
            raise RollbackError(
                f"refusing to clobber existing snapshot_manifest.json for "
                f"pkg={existing_doc['curator_package_id']!r} sha={existing_doc['snapshot_sha256'][:16]} "
                f"with pkg={pkg_id!r} sha={src_sha[:16]}",
                EXIT_GATE_FAIL,
            )

    snap_bion = snap_dir / f"prebatch_{src_sha[:16]}.bion"
    _atomic_copy_readonly_verified(src_checked, snap_bion, src_sha)

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "curator_package_id": pkg_id,
        "snapshot_bion_path": str(snap_bion.resolve()),
        "snapshot_sha256": src_sha,
        "source_bion_path": str(src_checked.resolve()),
        "created_ts_utc": _utc_now_iso(),
    }
    m_sha, m_sidecar = _write_json_with_sha256_sidecar(manifest_path, manifest)
    return {
        "manifest": manifest,
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": m_sha,
        "manifest_sha256_file": str(m_sidecar.resolve()),
    }


def _verify_json_sha256_sidecar(manifest_path: Path) -> None:
    sidecar_path = Path(f"{manifest_path}.sha256")
    raw_sidecar = _read_regular_text_nofollow(sidecar_path, "snapshot_manifest_sidecar").strip()
    parts = raw_sidecar.split()
    if len(parts) != 2 or parts[1] != manifest_path.name:
        raise RollbackError(
            f"malformed snapshot_manifest sidecar ({sidecar_path}): expected '<64hex>  {manifest_path.name}'",
            EXIT_GATE_FAIL,
        )
    expected_m_sha = _verify_sha256_hex(parts[0], "snapshot_manifest_sidecar.sha256")
    actual_m_sha = _sha256_file_nofollow(manifest_path, "snapshot_manifest", require_nonempty=True)
    if actual_m_sha != expected_m_sha:
        raise RollbackError(
            f"snapshot_manifest SHA-256 mismatch against sidecar: actual={actual_m_sha} expected={expected_m_sha}",
            EXIT_GATE_FAIL,
        )


def _load_snapshot_manifest(manifest_path: Path) -> Dict[str, Any]:
    _verify_json_sha256_sidecar(manifest_path)
    raw = _read_regular_text_nofollow(manifest_path, "snapshot_manifest")
    doc = _loads_strict_json_no_dups(raw)
    if not isinstance(doc, dict):
        raise RollbackError("snapshot_manifest must be a JSON object", EXIT_GATE_FAIL)
    sv = doc.get("schema_version")
    if isinstance(sv, bool) or sv != SCHEMA_VERSION:
        raise RollbackError(
            f"snapshot_manifest invalid schema_version: {sv!r} (expected {SCHEMA_VERSION})",
            EXIT_GATE_FAIL,
        )
    req = ("curator_package_id", "snapshot_bion_path", "snapshot_sha256", "source_bion_path", "created_ts_utc")
    for k in req:
        if k not in doc:
            raise RollbackError(f"snapshot_manifest missing required key: {k}", EXIT_GATE_FAIL)
    _verify_pkg_id(doc["curator_package_id"], "manifest.curator_package_id")
    _verify_sha256_hex(doc["snapshot_sha256"], "manifest.snapshot_sha256")
    for sk in ("snapshot_bion_path", "source_bion_path", "created_ts_utc"):
        if not isinstance(doc[sk], str) or not doc[sk].strip():
            raise RollbackError(f"manifest.{sk} must be a non-empty string", EXIT_GATE_FAIL)
    return doc


def _read_watchdog_verdict(
    watchdog_json: Path,
    *,
    expected_pkg_id: Optional[str] = None,
    expected_snapshot_sha: Optional[str] = None,
) -> str:
    raw = _read_regular_text_nofollow(watchdog_json, "watchdog_json")
    doc = _loads_strict_json_no_dups(raw)
    if not isinstance(doc, dict):
        raise RollbackError("watchdog_json must be a JSON object", EXIT_GATE_FAIL)
    verdict = doc.get("verdict")
    if not isinstance(verdict, str) or verdict not in ("PROMOTE_KEEP", "AUTO_ROLLBACK_TO_BUNDLE"):
        raise RollbackError(f"invalid watchdog verdict: {verdict!r}", EXIT_GATE_FAIL)
    if "curator_package_id" in doc and doc["curator_package_id"] is not None:
        wd_pkg = _verify_pkg_id(doc["curator_package_id"], "watchdog.curator_package_id")
        if expected_pkg_id is not None and wd_pkg != expected_pkg_id:
            raise RollbackError(
                f"watchdog curator_package_id mismatch: watchdog={wd_pkg!r} manifest={expected_pkg_id!r}",
                EXIT_GATE_FAIL,
            )
    if "snapshot_sha256" in doc and doc["snapshot_sha256"] is not None:
        wd_sha = _verify_sha256_hex(doc["snapshot_sha256"], "watchdog.snapshot_sha256")
        if expected_snapshot_sha is not None and wd_sha != expected_snapshot_sha.lower():
            raise RollbackError(
                f"watchdog snapshot_sha256 mismatch: watchdog={wd_sha} manifest={expected_snapshot_sha}",
                EXIT_GATE_FAIL,
            )
    return verdict


def run_rollback(
    *,
    manifest_path: Path,
    slot_dir: Path,
    approve_manifest: Path,
    quarantine_slots: Path,
    approve_script: Path = DEFAULT_APPROVE_SCRIPT,
    harness_bin: Optional[str] = None,
    allow_fresh_slots: bool = False,
    audit_log: Optional[Path] = None,
    watchdog_json: Optional[Path] = None,
    force_rollback: bool = False,
    receipt_out: Optional[Path] = None,
    expect_curator_package_id: Optional[str] = None,
    sys_block_root: Path = DEFAULT_SYS_BLOCK_ROOT,
    emmc_dev: str = DEFAULT_EMMC_DEV,
    allow_missing_emmc_dev: bool = False,
) -> Dict[str, Any]:
    m_path = _validate_path_safe(manifest_path, "manifest")
    s_dir = _validate_path_safe(slot_dir, "slot_dir")
    _ensure_not_on_emmc(s_dir, "slot_dir", sys_block_root=sys_block_root, emmc_dev=emmc_dev, allow_missing_emmc_dev=allow_missing_emmc_dev)
    a_manifest = _validate_path_safe(approve_manifest, "approve_manifest")
    q_dir = _check_nvme_output_dir(
        quarantine_slots, "quarantine_slots", slot_dir=s_dir, sys_block_root=sys_block_root, emmc_dev=emmc_dev, allow_missing_emmc_dev=allow_missing_emmc_dev,
    )
    r_path = receipt_out if receipt_out is not None else (m_path.parent / "rollback_receipt.json")
    _validate_path_safe(r_path, "receipt_out")
    _check_nvme_output_dir(
        r_path.parent, "receipt_out_dir", slot_dir=s_dir, sys_block_root=sys_block_root, emmc_dev=emmc_dev, allow_missing_emmc_dev=allow_missing_emmc_dev,
    )
    _ensure_not_on_emmc(a_manifest, "approve_manifest", sys_block_root=sys_block_root, emmc_dev=emmc_dev, allow_missing_emmc_dev=allow_missing_emmc_dev)

    doc = _load_snapshot_manifest(m_path)
    if expect_curator_package_id is not None:
        exp_pkg = _verify_pkg_id(expect_curator_package_id, "expect_curator_package_id")
        if doc["curator_package_id"] != exp_pkg:
            raise RollbackError(
                f"curator_package_id mismatch: manifest={doc['curator_package_id']!r} expected={exp_pkg!r}",
                EXIT_GATE_FAIL,
            )
    snap_path = Path(doc["snapshot_bion_path"])
    if not snap_path.is_absolute() or ".." in snap_path.parts:
        raise RollbackError(
            f"manifest.snapshot_bion_path must be an absolute path without '..': {snap_path}",
            EXIT_GATE_FAIL,
        )
    _validate_path_safe(snap_path, "snapshot_bion")
    if not _is_strictly_outside(snap_path, s_dir):
        raise RollbackError(
            f"manifest.snapshot_bion_path ({snap_path}) must be strictly outside slot_dir ({s_dir})",
            EXIT_GATE_FAIL,
        )
    m_parent_real = os.path.realpath(str(m_path.parent))
    snap_real = os.path.realpath(str(snap_path))
    if os.path.commonpath([snap_real, m_parent_real]) != m_parent_real:
        raise RollbackError(
            f"manifest.snapshot_bion_path ({snap_path}) must reside inside snapshot_manifest dir ({m_path.parent})",
            EXIT_GATE_FAIL,
        )
    expected_sha = doc["snapshot_sha256"]
    actual_sha = _sha256_file_nofollow(snap_path, "snapshot_bion", require_nonempty=True)
    if actual_sha != expected_sha:
        raise RollbackError(
            f"snapshot_bion SHA-256 mismatch (tampered): actual={actual_sha} expected={expected_sha}",
            EXIT_GATE_FAIL,
        )

    watchdog_verdict: Optional[str] = None
    if watchdog_json is not None:
        watchdog_verdict = _read_watchdog_verdict(
            watchdog_json,
            expected_pkg_id=doc["curator_package_id"],
            expected_snapshot_sha=expected_sha,
        )
        if watchdog_verdict == "PROMOTE_KEEP" and not force_rollback:
            receipt: Dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "action": "NOOP_WATCHDOG_KEEP",
                "curator_package_id": doc["curator_package_id"],
                "snapshot_manifest_path": str(m_path.resolve()),
                "snapshot_bion_path": str(snap_path.resolve()),
                "snapshot_sha256": expected_sha,
                "slot_dir": str(s_dir.resolve()),
                "approve_manifest": str(a_manifest),
                "quarantine_slots": str(q_dir),
                "watchdog_verdict": watchdog_verdict,
                "forced": False,
                "restore_stdout": "",
                "completed_ts_utc": _utc_now_iso(),
            }
            r_sha, r_sidecar = _write_json_with_sha256_sidecar(r_path, receipt)
            return {
                "receipt": receipt,
                "receipt_path": str(r_path.resolve()),
                "receipt_sha256": r_sha,
                "receipt_sha256_file": str(r_sidecar.resolve()),
            }

    if not approve_script.is_file() or approve_script.is_symlink():
        raise RollbackError(f"approve_genome.sh not found or symlink: {approve_script}", EXIT_GATE_FAIL)

    cmd: List[str] = [
        "bash",
        str(approve_script),
        "--restore",
        "--reference",
        str(snap_path),
        "--expected-sha256",
        expected_sha,
        "--slot-dir",
        str(s_dir),
        "--manifest",
        str(a_manifest),
        "--quarantine-slots",
        str(q_dir),
    ]
    if harness_bin:
        cmd.extend(["--harness-bin", _validate_exec_bin(harness_bin, "harness_bin")])
    if allow_fresh_slots:
        cmd.append("--allow-fresh-slots")
    if audit_log is not None:
        _validate_path_safe(audit_log, "audit_log")
        _ensure_not_on_emmc(audit_log, "audit_log", sys_block_root=sys_block_root, emmc_dev=emmc_dev, allow_missing_emmc_dev=allow_missing_emmc_dev)
        cmd.extend(["--audit-log", str(audit_log)])

    try:
        proc = subprocess.run(cmd, shell=False, capture_output=True, text=True, timeout=120.0)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RollbackError(f"approve_genome.sh execution error: {exc}", EXIT_GATE_FAIL) from exc

    stdout_clean = proc.stdout.strip()
    tokens = stdout_clean.split()
    if (
        proc.returncode != 0
        or not stdout_clean.startswith("RESTORE_OK ")
        or f"sha256={expected_sha}" not in tokens
    ):
        raise RollbackError(
            f"approve_genome.sh --restore failed (rc={proc.returncode}): "
            f"stdout={stdout_clean!r} stderr={proc.stderr.strip()!r}",
            EXIT_GATE_FAIL,
        )

    slot_tokens = [tok[len("slot="):] for tok in tokens if tok.startswith("slot=")]
    if len(slot_tokens) != 1 or not slot_tokens[0]:
        raise RollbackError(
            f"approve_genome.sh --restore missing slot=<path> token in stdout={stdout_clean!r}",
            EXIT_GATE_FAIL,
        )
    restored_slot = _validate_path_safe(Path(slot_tokens[0]), "restored_slot")
    s_dir_real = os.path.realpath(str(s_dir))
    restored_real = os.path.realpath(str(restored_slot))
    if os.path.commonpath([restored_real, s_dir_real]) != s_dir_real or restored_real == s_dir_real:
        raise RollbackError(
            f"restored_slot ({restored_slot}) must reside inside slot_dir ({s_dir})",
            EXIT_GATE_FAIL,
        )
    restored_sha = _sha256_file_nofollow(restored_slot, "restored_slot", require_nonempty=True)
    if restored_sha != expected_sha:
        raise RollbackError(
            f"restored_slot on-disk SHA-256 mismatch: actual={restored_sha} expected={expected_sha}",
            EXIT_GATE_FAIL,
        )

    receipt = {
        "schema_version": SCHEMA_VERSION,
        "action": "ROLLBACK_RESTORED",
        "curator_package_id": doc["curator_package_id"],
        "snapshot_manifest_path": str(m_path.resolve()),
        "snapshot_bion_path": str(snap_path.resolve()),
        "snapshot_sha256": expected_sha,
        "restored_slot_path": str(restored_slot.resolve()),
        "restored_slot_sha256": restored_sha,
        "slot_dir": str(s_dir.resolve()),
        "approve_manifest": str(a_manifest.resolve()),
        "quarantine_slots": str(q_dir.resolve()),
        "watchdog_verdict": watchdog_verdict,
        "forced": force_rollback,
        "restore_stdout": stdout_clean,
        "completed_ts_utc": _utc_now_iso(),
    }
    r_sha, r_sidecar = _write_json_with_sha256_sidecar(r_path, receipt)
    return {
        "receipt": receipt,
        "receipt_path": str(r_path.resolve()),
        "receipt_sha256": r_sha,
        "receipt_sha256_file": str(r_sidecar.resolve()),
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pre-batch .bion snapshot and rollback wrapper (W1-3a).")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("snapshot", help="Capture a verified 0444 pre-batch .bion snapshot on NVMe.")
    sp.add_argument("--source-bion", required=True, type=Path)
    sp.add_argument("--snapshot-dir", required=True, type=Path)
    sp.add_argument("--curator-package-id", required=True, type=str)
    sp.add_argument("--slot-dir", required=True, type=Path)
    sp.add_argument("--bion-inspect-bin", type=str, default=None)
    sp.add_argument("--schema-hash", type=str, default="")
    sp.add_argument("--emmc-dev", type=str, default=DEFAULT_EMMC_DEV)
    sp.add_argument("--sys-block-root", type=Path, default=DEFAULT_SYS_BLOCK_ROOT)
    sp.add_argument("--allow-missing-emmc-dev", action="store_true")

    rp = sub.add_parser("rollback", help="Restore a pre-batch .bion snapshot via approve_genome.sh --restore.")
    rp.add_argument("--manifest", required=True, type=Path)
    rp.add_argument("--slot-dir", required=True, type=Path)
    rp.add_argument("--approve-manifest", required=True, type=Path)
    rp.add_argument("--quarantine-slots", required=True, type=Path)
    rp.add_argument("--approve-script", type=Path, default=DEFAULT_APPROVE_SCRIPT)
    rp.add_argument("--harness-bin", type=str, default=None)
    rp.add_argument("--allow-fresh-slots", action="store_true")
    rp.add_argument("--audit-log", type=Path, default=None)
    rp.add_argument("--watchdog-json", type=Path, default=None)
    rp.add_argument("--force-rollback", action="store_true")
    rp.add_argument("--receipt-out", type=Path, default=None)
    rp.add_argument("--emmc-dev", type=str, default=DEFAULT_EMMC_DEV)
    rp.add_argument("--expect-curator-package-id", type=str, default=None)
    rp.add_argument("--sys-block-root", type=Path, default=DEFAULT_SYS_BLOCK_ROOT)
    rp.add_argument("--allow-missing-emmc-dev", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "snapshot":
            res = run_snapshot(
                source_bion=args.source_bion,
                snapshot_dir=args.snapshot_dir,
                curator_package_id=args.curator_package_id,
                slot_dir=args.slot_dir,
                bion_inspect_bin=args.bion_inspect_bin,
                schema_hash=args.schema_hash,
                sys_block_root=args.sys_block_root,
                emmc_dev=args.emmc_dev,
                allow_missing_emmc_dev=args.allow_missing_emmc_dev,
            )
            m = res["manifest"]
            sys.stdout.write(
                f"SNAPSHOT_OK curator_package_id={m['curator_package_id']} "
                f"sha256={m['snapshot_sha256']} manifest={res['manifest_path']}\n"
            )
            return EXIT_OK
        if args.command == "rollback":
            res = run_rollback(
                manifest_path=args.manifest,
                slot_dir=args.slot_dir,
                approve_manifest=args.approve_manifest,
                quarantine_slots=args.quarantine_slots,
                approve_script=args.approve_script,
                harness_bin=args.harness_bin,
                allow_fresh_slots=args.allow_fresh_slots,
                audit_log=args.audit_log,
                watchdog_json=args.watchdog_json,
                force_rollback=args.force_rollback,
                receipt_out=args.receipt_out,
                expect_curator_package_id=args.expect_curator_package_id,
                sys_block_root=args.sys_block_root,
                emmc_dev=args.emmc_dev,
                allow_missing_emmc_dev=args.allow_missing_emmc_dev,
            )
            r = res["receipt"]
            if r["action"] == "NOOP_WATCHDOG_KEEP":
                sys.stdout.write(
                    f"ROLLBACK_SKIPPED verdict={r['watchdog_verdict']} receipt={res['receipt_path']}\n"
                )
            else:
                sys.stdout.write(
                    f"ROLLBACK_OK curator_package_id={r['curator_package_id']} "
                    f"sha256={r['snapshot_sha256']} receipt={res['receipt_path']}\n"
                )
            return EXIT_OK
        raise RollbackError(f"unknown command: {args.command}", EXIT_USAGE_ERROR)
    except RollbackError as exc:
        sys.stderr.write(f"bion_prebatch_rollback error: {exc}\n")
        return exc.exit_code
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"bion_prebatch_rollback error: {exc}\n")
        return EXIT_INTERNAL_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
