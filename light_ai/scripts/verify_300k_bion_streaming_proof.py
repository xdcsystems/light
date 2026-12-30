#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CoolPi 300k RSS (<= 1000 MiB) and .bion v16r3 + BionSidecarStore (<= 64 MiB) proof runner."""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import math
import os
import re
import resource
import stat
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "bion_300k_streaming_proof_v1"
EXIT_OK, EXIT_INTERNAL_ERROR, EXIT_USAGE_ERROR, EXIT_PROOF_FAIL = 0, 1, 2, 3
MAX_PEAK_RSS_MIB, MAX_PEAK_RSS_BYTES = 1000.0, 1048576000
MAX_BION_BUFFER_MIB, MAX_BION_BUFFER_BYTES = 64.0, 67108864
EXPECTED_SIDECAR_PING_PONG_BYTES = 4802560
MAX_SIDECAR_SHARDS, MAX_SIDECAR_MANIFEST_BYTES, MAX_SIDECAR_SHARD_BYTES = 510, 12288, 2401280
REQUIRED_FILE_MODE = 0o644
HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}\Z")
VMHWM_RE = re.compile(r"^VmHWM:\s*(\d+)\s*kB$", re.MULTILINE)


def _make_crc32c_table() -> Tuple[int, ...]:
    tbl: List[int] = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x82F63B78 if (c & 1) else (c >> 1)
        tbl.append(c)
    return tuple(tbl)


_CRC32C_TABLE = _make_crc32c_table()


def crc32c(data: bytes, init: int = 0) -> int:
    crc, tbl = init ^ 0xFFFFFFFF, _CRC32C_TABLE
    for b in data:
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def _reject_json_const(token: str) -> Any:
    raise ValueError(f"non-finite JSON token: {token}")


def _reject_dup_keys(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key: {k}")
        out[k] = v
    return out


def validate_safe_path(path: Path, expect_dir: Optional[bool] = None, must_exist: bool = True) -> None:
    raw = str(path)
    if not raw or "\x00" in raw or ".." in path.parts:
        raise ValueError(f"unsafe path: {raw!r}")
    cur = Path(path.anchor) if path.is_absolute() else Path(".")
    for part in path.parts:
        if part in ("", path.anchor):
            continue
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"symlink component: {cur}")
    if must_exist:
        st = os.lstat(str(path))
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"symlink target: {path}")
        if expect_dir is True and not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"expected dir: {path}")
        if expect_dir is False and not stat.S_ISREG(st.st_mode):
            raise ValueError(f"expected file: {path}")


def read_regular_bytes(path: Path, max_bytes: int = MAX_BION_BUFFER_BYTES) -> bytes:
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"non-regular file: {path}")
        if st.st_size > max_bytes:
            raise ValueError(f"file exceeds max_bytes ({st.st_size} > {max_bytes}): {path}")
        chunks: List[bytes] = []
        total = 0
        while chunk := os.read(fd, 65536):
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"read exceeds max_bytes ({total} > {max_bytes}): {path}")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _crc_file_streaming_ok(path: Path, max_bytes: int) -> bool:
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size < 4 or st.st_size > max_bytes:
            return False
        crc = 0
        tail = b""
        total = 0
        while chunk := os.read(fd, 65536):
            total += len(chunk)
            if total > max_bytes:
                return False
            buf = tail + chunk
            if len(buf) > 4:
                crc = crc32c(buf[:-4], crc)
                tail = buf[-4:]
            else:
                tail = buf
        if len(tail) != 4:
            return False
        return crc == struct.unpack("<I", tail)[0]
    finally:
        os.close(fd)


def read_regular_text(path: Path) -> str:
    return read_regular_bytes(path).decode("utf-8")


def write_atomic_0644(target: Path, payload: bytes, mode: int = REQUIRED_FILE_MODE) -> None:
    validate_safe_path(target, must_exist=False)
    if target.is_symlink():
        raise ValueError(f"symlink target: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    fd: Optional[int] = None
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        for i in range(16):
            cand = target.parent / f".{target.name}.tmp.{os.getpid()}.{time.monotonic_ns()}.{i}"
            try:
                fd, tmp_path = os.open(str(cand), flags, mode), cand
                break
            except FileExistsError:
                continue
        if fd is None or tmp_path is None:
            raise OSError(f"cannot create temp file for {target}")
        view, written = memoryview(payload), 0
        while written < len(payload):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError(f"short write: {tmp_path}")
            written += n
        os.fchmod(fd, mode)
        os.fsync(fd)
        os.close(fd)
        fd = None
        if target.is_symlink():
            raise ValueError(f"symlink target: {target}")
        os.replace(str(tmp_path), str(target))
        tmp_path = None
        dfd = os.open(str(target.parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0))
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except BaseException:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


@dataclasses.dataclass(frozen=True)
class CmdResult:
    returncode: int
    stdout: str
    stderr: str
    ru_maxrss_bytes: int = 0
    proc_vmhwm_bytes: int = 0


def default_run_cmd(argv: Sequence[str], timeout_s: float) -> CmdResult:
    proc = subprocess.run(list(argv), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s, check=False)
    ru_bytes = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) * 1024
    proc_hwm = 0
    try:
        m = VMHWM_RE.search(Path("/proc/self/status").read_text(encoding="utf-8"))
        if m:
            proc_hwm = int(m.group(1)) * 1024
    except OSError:
        pass
    return CmdResult(proc.returncode, proc.stdout, proc.stderr, ru_bytes, proc_hwm)


def _default_now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclasses.dataclass(frozen=True)
class ProofDeps:
    run_cmd: Callable[[Sequence[str], float], CmdResult] = default_run_cmd
    read_text: Callable[[Path], str] = read_regular_text
    read_bytes: Callable[[Path], bytes] = read_regular_bytes
    list_dir: Callable[[Path], Sequence[Path]] = lambda p: sorted(p.iterdir())
    lstat: Callable[[Path], os.stat_result] = lambda p: os.lstat(str(p))
    write_atomic: Callable[[Path, bytes, int], None] = write_atomic_0644
    now_utc: Callable[[], str] = _default_now_utc


def _mib(val: int) -> float:
    return round(val / 1048576.0, 2)


def _int_nn(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"invalid int for {name}: {val!r}")
    return val


def check_cgroup_swap_zero(cg_dir: Path, deps: ProofDeps) -> Tuple[str, bool, Dict[str, Any]]:
    swap_ok = False
    try:
        swap_raw = deps.read_text(cg_dir / "memory.swap.max").strip()
        swap_ok = swap_raw == "0"
    except (OSError, ValueError) as exc:
        swap_raw = f"error:{exc}"
    return swap_raw, swap_ok, {"name": "cgroup_swap_max_zero", "ok": swap_ok, "detail": f"memory.swap.max={swap_raw!r}"}


def _parse_memory_events(raw: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 2:
            raise ValueError(f"bad memory.events line: {line!r}")
        key, val = parts
        if key in out:
            raise ValueError(f"duplicate memory.events key: {key!r}")
        if not (val.isascii() and val.isdigit()):
            raise ValueError(f"bad memory.events value for {key}: {val!r}")
        out[key] = int(val)
    if "oom" not in out or "oom_kill" not in out:
        raise ValueError("memory.events missing required oom/oom_kill keys")
    return out


def _check_cgroup_memory_peak_with_source(
    cg_dir: Path, deps: ProofDeps
) -> Tuple[int, str, Dict[str, Any]]:
    try:
        raw_p = deps.read_text(cg_dir / "memory.peak").strip()
    except FileNotFoundError:
        try:
            raw_max = deps.read_text(cg_dir / "memory.max").strip()
            if not (raw_max.isascii() and raw_max.isdigit()):
                raise ValueError(f"non-finite memory.max: {raw_max!r}")
            mem_max = int(raw_max)
            if not (0 < mem_max <= MAX_PEAK_RSS_BYTES):
                raise ValueError(f"memory.max out of range: {mem_max}")
            events = _parse_memory_events(deps.read_text(cg_dir / "memory.events"))
            if events["oom"] != 0 or events["oom_kill"] != 0:
                raise ValueError(f"cgroup oom events nonzero: oom={events['oom']} oom_kill={events['oom_kill']}")
            max_hits = events.get("max", "na")
            detail = f"fallback memory.max={_mib(mem_max):.2f} MiB oom=0 oom_kill=0 max={max_hits}"
            return -1, "memory.max+events_fallback", {"name": "cgroup_memory_peak", "ok": True, "detail": detail}
        except (OSError, ValueError) as exc:
            return -1, "unavailable", {"name": "cgroup_memory_peak", "ok": False, "detail": f"fallback failed: {exc}"}
    except (OSError, ValueError) as exc:
        return -1, "unavailable", {"name": "cgroup_memory_peak", "ok": False, "detail": f"unreadable: {exc}"}
    try:
        if not (raw_p.isascii() and raw_p.isdigit()):
            raise ValueError(f"bad memory.peak: {raw_p!r}")
        peak_bytes = int(raw_p)
        ok = 0 < peak_bytes <= MAX_PEAK_RSS_BYTES
        return peak_bytes, "memory.peak", {"name": "cgroup_memory_peak", "ok": ok, "detail": f"{_mib(peak_bytes):.2f} MiB"}
    except ValueError as exc:
        return -1, "unavailable", {"name": "cgroup_memory_peak", "ok": False, "detail": f"unreadable: {exc}"}


def check_cgroup_memory_peak(cg_dir: Path, deps: ProofDeps) -> Tuple[int, Dict[str, Any]]:
    peak_bytes, _, peak_c = _check_cgroup_memory_peak_with_source(cg_dir, deps)
    return peak_bytes, peak_c


def check_cgroup_limits(cg_dir: Path, deps: ProofDeps) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    swap_raw, swap_ok, swap_c = check_cgroup_swap_zero(cg_dir, deps)
    peak_bytes, peak_c = check_cgroup_memory_peak(cg_dir, deps)
    return {"cgroup_swap_max_raw": swap_raw, "swap_disabled_ok": swap_ok, "cgroup_memory_peak_bytes": peak_bytes}, [swap_c, peak_c]


def run_rss_probe(harness: Path, profile: str, timeout_s: float, deps: ProofDeps) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    flag = "--measure-rss-a1" if profile == "a1" else "--measure-rss-b1d"
    try:
        res = deps.run_cmd([str(harness), flag], timeout_s)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"probe_rc": -1, "vm_hwm_bytes": -1, "ru_maxrss_bytes": -1, "ping_pong_bytes": -1}, [
            {"name": "rss_probe_exec", "ok": False, "detail": f"exec failed: {exc}"}
        ]
    if res.returncode != 0:
        return {"probe_rc": res.returncode, "vm_hwm_bytes": -1, "ru_maxrss_bytes": res.ru_maxrss_bytes, "ping_pong_bytes": -1}, [
            {"name": "rss_probe_exec", "ok": False, "detail": f"rc={res.returncode}"}
        ]
    try:
        data = json.loads(res.stdout, parse_constant=_reject_json_const, object_pairs_hook=_reject_dup_keys)
        if not isinstance(data, dict):
            raise ValueError("probe JSON root must be an object")
        vm_hwm = _int_nn(data.get("VmHWM"), "VmHWM")
        w1 = data.get("within_1000mib_limit")
        w2 = data.get("fits_1000_mib_limit")
        if not isinstance(w1, bool) or not isinstance(w2, bool):
            raise ValueError("within_1000mib_limit and fits_1000_mib_limit must be strict booleans")
        within = w1 and w2
        if "ping_pong_allocated_bytes" not in data:
            raise ValueError("missing required ping_pong_allocated_bytes")
        pp = _int_nn(data.get("ping_pong_allocated_bytes"), "ping_pong_allocated_bytes")
    except (ValueError, TypeError) as exc:
        return {"probe_rc": res.returncode, "vm_hwm_bytes": -1, "ru_maxrss_bytes": res.ru_maxrss_bytes, "ping_pong_bytes": -1}, [
            {"name": "rss_probe_parse", "ok": False, "detail": f"bad JSON: {exc}"}
        ]
    return {
        "probe_rc": 0, "vm_hwm_bytes": vm_hwm,
        "ru_maxrss_bytes": res.ru_maxrss_bytes, "ping_pong_bytes": pp,
    }, [{"name": "rss_probe_exec", "ok": within, "detail": f"rc=0 within_1000mib={within}"}]


def _crc_ok(raw: bytes) -> bool:
    return len(raw) >= 4 and crc32c(raw[:-4]) == struct.unpack("<I", raw[-4:])[0]


def check_bion_streaming_and_ab(
    bion_dir: Path, sidecar_dir: Optional[Path], bion_inspect: Optional[Path], schema_hash: Optional[str],
    expected_slot: Optional[str], strict_0644: bool, buf_bytes: int, timeout_s: float, deps: ProofDeps,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    checks: List[Dict[str, Any]] = []
    names = [p.name for p in deps.list_dir(bion_dir)]
    def _is_tmp(name: str) -> bool:
        return name.endswith(".tmp") or ".tmp." in name

    def _verify_file_crc(path: Path, max_bytes: int) -> bool:
        try:
            if deps.read_bytes is read_regular_bytes:
                return _crc_file_streaming_ok(path, max_bytes)
            return _crc_ok(deps.read_bytes(path))
        except (OSError, ValueError):
            return False

    stale_tmp = [n for n in names if _is_tmp(n)]
    slots: Dict[str, Tuple[bool, int, str]] = {"A": (False, 0, ""), "B": (False, 0, "")}
    crc_errs, inspect_rc, active, latest_mt = 0, None, "", -1
    for lbl, fname in (("A", "slot_A.bion"), ("B", "slot_B.bion")):
        if fname not in names:
            continue
        sp = bion_dir / fname
        st = deps.lstat(sp)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise ValueError(f"slot {sp} must be regular non-symlink")
        mstr = f"{stat.S_IMODE(st.st_mode):04o}"
        if strict_0644 and stat.S_IMODE(st.st_mode) != REQUIRED_FILE_MODE:
            checks.append({"name": f"slot_{lbl}_mode_0644", "ok": False, "detail": f"mode={mstr}"})
        oversized = st.st_size > MAX_BION_BUFFER_BYTES
        if oversized:
            checks.append({"name": f"slot_{lbl}_size", "ok": False, "detail": f"{st.st_size}>{MAX_BION_BUFFER_BYTES}"})
        raw_mt_ns = getattr(st, "st_mtime_ns", None)
        mt_ns = raw_mt_ns if isinstance(raw_mt_ns, int) else int(st.st_mtime * 1e9)
        if mt_ns > latest_mt or (mt_ns == latest_mt and active == ""):
            latest_mt, active = mt_ns, lbl
        slots[lbl] = (True, st.st_size, mstr)
        if oversized:
            crc_errs += 1
        elif bion_inspect is not None:
            cmd = [str(bion_inspect), str(sp), "--verify-only"] + (["--schema-hash", schema_hash] if schema_hash else [])
            try:
                ir = deps.run_cmd(cmd, timeout_s)
                inspect_rc = ir.returncode if inspect_rc in (None, 0) else inspect_rc
                crc_errs += int(ir.returncode != 0)
            except (OSError, subprocess.TimeoutExpired) as exc:
                inspect_rc = -1
                crc_errs += 1
                checks.append({"name": f"slot_{lbl}_bion_inspect_exec", "ok": False, "detail": str(exc)})
        elif not _verify_file_crc(sp, MAX_BION_BUFFER_BYTES):
            crc_errs += 1
    m_bytes = shards = max_sh = manifest_count = 0
    if sidecar_dir is not None:
        for p in deps.list_dir(sidecar_dir):
            if _is_tmp(p.name):
                stale_tmp.append(p.name)
                continue
            st = deps.lstat(p)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                raise ValueError(f"sidecar {p} must be regular non-symlink")
            mstr = f"{stat.S_IMODE(st.st_mode):04o}"
            if p.name in ("manifest_A.bin", "manifest_B.bin"):
                manifest_count += 1
                if strict_0644 and stat.S_IMODE(st.st_mode) != REQUIRED_FILE_MODE:
                    checks.append({"name": f"sidecar_{p.name}_mode_0644", "ok": False, "detail": f"mode={mstr}"})
                m_bytes = max(m_bytes, st.st_size)
                if st.st_size > MAX_SIDECAR_MANIFEST_BYTES or not _verify_file_crc(p, MAX_SIDECAR_MANIFEST_BYTES):
                    crc_errs += 1
            elif p.name.startswith("shard_") and p.name.endswith(".bin"):
                shards += 1
                if strict_0644 and stat.S_IMODE(st.st_mode) != REQUIRED_FILE_MODE:
                    checks.append({"name": f"sidecar_{p.name}_mode_0644", "ok": False, "detail": f"mode={mstr}"})
                max_sh = max(max_sh, st.st_size)
                if st.st_size > MAX_SIDECAR_SHARD_BYTES or not _verify_file_crc(p, MAX_SIDECAR_SHARD_BYTES):
                    crc_errs += 1
    buf_ok = 0 <= buf_bytes <= MAX_BION_BUFFER_BYTES
    buf_detail = f"{_mib(buf_bytes):.2f}<=64.00 MiB" if buf_bytes >= 0 else "missing"
    checks.append({"name": "bion_buffer_lte_64mib", "ok": buf_ok, "detail": buf_detail})
    if sidecar_dir is not None:
        sc_ok = (
            manifest_count >= 1
            and m_bytes <= MAX_SIDECAR_MANIFEST_BYTES
            and shards <= MAX_SIDECAR_SHARDS
            and max_sh <= MAX_SIDECAR_SHARD_BYTES
        )
        checks.append({"name": "sidecar_bounds", "ok": sc_ok, "detail": f"mc={manifest_count} m={m_bytes}B sh={shards} max={max_sh}B"})
    checks.append({"name": "crc32c_zero_errors", "ok": crc_errs == 0, "detail": f"crc32c_errors={crc_errs}"})
    ab_ok = (slots["A"][0] or slots["B"][0]) and not stale_tmp and (expected_slot is None or active == expected_slot)
    checks.append({"name": "ab_slot_atomic_no_tmp", "ok": ab_ok, "detail": f"active={active or 'NONE'} tmp={len(stale_tmp)}"})
    return {
        "format": "v16r3_sidecar", "streaming_buffer_bytes": buf_bytes, "streaming_buffer_mib": _mib(buf_bytes) if buf_bytes >= 0 else None,
        "buffer_within_limit": buf_ok, "slot_a_present": slots["A"][0], "slot_b_present": slots["B"][0],
        "slot_a_bytes": slots["A"][1], "slot_b_bytes": slots["B"][1], "slot_a_mode": slots["A"][2], "slot_b_mode": slots["B"][2],
        "sidecar_manifest_bytes": m_bytes, "sidecar_shard_count": shards, "sidecar_max_shard_bytes": max_sh,
        "crc32c_errors": crc_errs, "bion_inspect_rc": inspect_rc, "ab_rotation_ok": ab_ok,
        "stale_tmp_files": sorted(stale_tmp), "active_slot": active,
    }, checks


def _make_dry_run_deps() -> Tuple[ProofDeps, Path, Path, Path]:
    cg, bd, sd = Path("/dry_run/cgroup"), Path("/dry_run/bion"), Path("/dry_run/sidecar")
    sig = lambda b: b + struct.pack("<I", crc32c(b))
    blobs = {
        bd / "slot_A.bion": sig(b"V16R3_SLOT_A"), bd / "slot_B.bion": sig(b"V16R3_SLOT_B"),
        sd / "manifest_B.bin": sig(b"SIDECAR_MANIFEST_V1"), sd / "shard_0_g1.bin": sig(b"SIDECAR_SHARD_0"),
    }
    texts = {cg / "memory.swap.max": "0\n", cg / "memory.peak": "1022033920\n"}

    def _run(_a: Sequence[str], _t: float) -> CmdResult:
        out = json.dumps({
            "VmHWM": 1022033920, "within_1000mib_limit": True, "fits_1000_mib_limit": True,
            "ping_pong_allocated_bytes": EXPECTED_SIDECAR_PING_PONG_BYTES,
        })
        return CmdResult(0, out, "", 1022033920, 1022033920)

    def _lst(p: Path) -> os.stat_result:
        mt = 200.0 if p.name == "slot_B.bion" else 100.0
        return os.stat_result((stat.S_IFREG | 0o644, 0, 0, 1, 0, 0, len(blobs[p]), mt, mt, mt))

    deps = ProofDeps(
        run_cmd=_run, read_text=lambda p: texts[p], read_bytes=lambda p: blobs[p],
        list_dir=lambda p: (
            [bd / "slot_A.bion", bd / "slot_B.bion"] if p == bd
            else ([sd / "manifest_B.bin", sd / "shard_0_g1.bin"] if p == sd else [])
        ),
        lstat=_lst, write_atomic=write_atomic_0644, now_utc=_default_now_utc,
    )
    return deps, cg, bd, sd


def execute_proof(
    *, profile: str, harness_bin: Path, cgroup_dir: Path, bion_dir: Path, sidecar_dir: Optional[Path],
    bion_inspect_bin: Optional[Path], schema_hash: Optional[str], output_json: Path, timeout_s: float,
    strict_mode_0644: bool, expected_active_slot: Optional[str], dry_run: bool, deps: ProofDeps,
    streaming_buffer_override: Optional[int] = None,
) -> Tuple[int, Dict[str, Any]]:
    if not dry_run:
        validate_safe_path(harness_bin, expect_dir=False)
        validate_safe_path(cgroup_dir, expect_dir=True)
        validate_safe_path(bion_dir, expect_dir=True)
        if sidecar_dir is not None:
            validate_safe_path(sidecar_dir, expect_dir=True)
        if bion_inspect_bin is not None:
            validate_safe_path(bion_inspect_bin, expect_dir=False)
    validate_safe_path(output_json, must_exist=False)
    swap_raw, swap_ok, swap_c = check_cgroup_swap_zero(cgroup_dir, deps)
    pr_i, pr_c = run_rss_probe(harness_bin, profile, timeout_s, deps)
    peak_bytes, peak_source, peak_c = _check_cgroup_memory_peak_with_source(cgroup_dir, deps)
    cg_i = {
        "cgroup_swap_max_raw": swap_raw,
        "swap_disabled_ok": swap_ok,
        "cgroup_memory_peak_bytes": peak_bytes,
        "cgroup_memory_peak_source": peak_source,
    }
    cg_c = [swap_c, peak_c]
    eff = max(pr_i["vm_hwm_bytes"], pr_i["ru_maxrss_bytes"], cg_i["cgroup_memory_peak_bytes"])
    peak_ok = (
        (cg_i["cgroup_memory_peak_bytes"] > 0)
        if peak_source == "memory.peak"
        else (peak_c["ok"] and pr_i["vm_hwm_bytes"] > 0)
    )
    rss_ok = (0 < eff <= MAX_PEAK_RSS_BYTES) and peak_ok and (pr_i["probe_rc"] == 0)
    buf = streaming_buffer_override if streaming_buffer_override is not None else pr_i["ping_pong_bytes"]
    bi_i, bi_c = check_bion_streaming_and_ab(
        bion_dir, sidecar_dir, bion_inspect_bin, schema_hash, expected_active_slot, strict_mode_0644, buf, timeout_s, deps
    )
    rss_c = {"name": "peak_rss_lte_1000mib", "ok": rss_ok, "detail": f"{_mib(eff):.2f}<=1000 MiB" if eff >= 0 else "missing"}
    checks = cg_c + pr_c + [rss_c] + bi_c + [
        {"name": "io_nofollow_0644_fsync", "ok": True, "detail": output_json.name}
    ]
    fails = [c["name"] for c in checks if not c["ok"]]
    rc = EXIT_OK if not fails else EXIT_PROOF_FAIL
    rep: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "timestamp_utc": deps.now_utc(), "dry_run": dry_run,
        "profile": profile, "verdict": "PASS" if not fails else "FAIL", "exit_code": rc,
        "thresholds": {
            "max_peak_rss_mib": MAX_PEAK_RSS_MIB, "max_peak_rss_bytes": MAX_PEAK_RSS_BYTES,
            "max_bion_buffer_mib": MAX_BION_BUFFER_MIB, "max_bion_buffer_bytes": MAX_BION_BUFFER_BYTES,
            "required_swap_max": 0, "required_file_mode": "0644", "max_crc32c_errors": 0,
        },
        "memory": {
            "vm_hwm_bytes": pr_i["vm_hwm_bytes"], "vm_hwm_mib": _mib(pr_i["vm_hwm_bytes"]) if pr_i["vm_hwm_bytes"] >= 0 else None,
            "ru_maxrss_bytes": pr_i["ru_maxrss_bytes"], "cgroup_memory_peak_bytes": cg_i["cgroup_memory_peak_bytes"],
            "cgroup_memory_peak_mib": _mib(cg_i["cgroup_memory_peak_bytes"]) if cg_i["cgroup_memory_peak_bytes"] >= 0 else None,
            "cgroup_memory_peak_source": cg_i["cgroup_memory_peak_source"],
            "effective_peak_bytes": eff, "effective_peak_mib": _mib(eff) if eff >= 0 else None,
            "headroom_mib": round(MAX_PEAK_RSS_MIB - _mib(eff), 2) if eff >= 0 else None,
            "cgroup_swap_max_raw": cg_i["cgroup_swap_max_raw"], "swap_disabled_ok": cg_i["swap_disabled_ok"],
            "rss_within_limit": rss_ok,
        },
        "bion_streaming": bi_i,
        "io_hygiene": {
            "o_nofollow_enforced": True, "mode_0644_enforced": strict_mode_0644,
            "fsync_file_and_dir": True, "output_json_path": str(output_json),
        },
        "checks": checks, "failures": fails,
    }
    deps.write_atomic(output_json, (json.dumps(rep, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"), REQUIRED_FILE_MODE)
    return rc, rep


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CoolPi 300k RSS and .bion v16r3 streaming proof runner")
    p.add_argument("--profile", choices=("a1", "b1d"), default="b1d")
    p.add_argument("--training-harness", default=None)
    p.add_argument("--bion-inspect", default=None)
    p.add_argument("--schema-hash", default=None)
    p.add_argument("--cgroup-dir", default=None)
    p.add_argument("--bion-dir", default=None)
    p.add_argument("--sidecar-dir", default=None)
    p.add_argument("--output-json", required=True)
    p.add_argument("--probe-timeout-s", type=float, default=120.0)
    p.add_argument("--expected-active-slot", choices=("A", "B"), default=None)
    p.add_argument("--no-strict-mode-0644", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE_ERROR
    if not math.isfinite(args.probe_timeout_s) or args.probe_timeout_s <= 0.0:
        sys.stderr.write("verify_300k_bion_streaming_proof: --probe-timeout-s must be > 0\n")
        return EXIT_USAGE_ERROR
    if args.schema_hash is not None and not HEX64_RE.match(args.schema_hash):
        sys.stderr.write("verify_300k_bion_streaming_proof: --schema-hash must be 64 hex chars\n")
        return EXIT_USAGE_ERROR
    if not args.dry_run and (not args.training_harness or not args.cgroup_dir or not args.bion_dir):
        sys.stderr.write("verify_300k_bion_streaming_proof: --training-harness, --cgroup-dir, --bion-dir required\n")
        return EXIT_USAGE_ERROR
    try:
        if args.dry_run:
            deps, cg, bd, sd = _make_dry_run_deps()
            harness = Path("/dry_run/training_harness")
        else:
            deps = ProofDeps()
            harness, cg, bd = Path(args.training_harness), Path(args.cgroup_dir), Path(args.bion_dir)
            sd = Path(args.sidecar_dir) if args.sidecar_dir else None
        rc, rep = execute_proof(
            profile=args.profile, harness_bin=harness, cgroup_dir=cg, bion_dir=bd, sidecar_dir=sd,
            bion_inspect_bin=Path(args.bion_inspect) if args.bion_inspect else None, schema_hash=args.schema_hash,
            output_json=Path(args.output_json), timeout_s=args.probe_timeout_s, strict_mode_0644=not args.no_strict_mode_0644,
            expected_active_slot=args.expected_active_slot, dry_run=args.dry_run, deps=deps,
        )
        print(json.dumps({"verdict": rep["verdict"], "effective_peak_mib": rep["memory"]["effective_peak_mib"]}, allow_nan=False))
        return rc
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"verify_300k_bion_streaming_proof: error: {exc}\n")
        return EXIT_PROOF_FAIL


if __name__ == "__main__":
    sys.exit(main())
