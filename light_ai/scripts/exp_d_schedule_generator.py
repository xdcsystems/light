#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Deterministic seeded Latin-square schedule generator for Exp D (K-55 Task 3)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import secrets
import stat
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

SCHEMA_VERSION = "exp_d_schedule_v1"
EXIT_OK = 0
EXIT_ERROR = 2
AXES = ("same_color_diff_shape", "same_shape_diff_color")
CELLS_2X2 = (
    ("bg_neutral_light", "daylight_cool"),
    ("bg_neutral_light", "warm_indoor"),
    ("bg_textured_dark", "daylight_cool"),
    ("bg_textured_dark", "warm_indoor"),
)
DISTANCES = ("near", "far")
ROTATIONS = ("rot_0", "rot_90", "rot_180", "rot_270")
COOLDOWN_SEC = 600


class ScheduleError(ValueError):
    """Fail-closed validation, invariant, or I/O error."""


@dataclass(frozen=True)
class ScheduleConfig:
    objects: int = 20
    clips_per_object: int = 8
    similar_pairs: int = 2
    sessions_per_similar: int = 15
    seed: int = 0


def _validate_config(cfg: ScheduleConfig) -> None:
    for name, val in (
        ("objects", cfg.objects), ("clips_per_object", cfg.clips_per_object),
        ("similar_pairs", cfg.similar_pairs), ("sessions_per_similar", cfg.sessions_per_similar),
        ("seed", cfg.seed),
    ):
        if isinstance(val, bool) or not isinstance(val, int):
            raise ScheduleError(f"{name} must be int")
    if cfg.objects < 20:
        raise ScheduleError(f"objects must be >= 20, got {cfg.objects}")
    if cfg.clips_per_object < 8:
        raise ScheduleError(f"clips_per_object must be >= 8, got {cfg.clips_per_object}")
    if cfg.similar_pairs < 2:
        raise ScheduleError(f"similar_pairs must be >= 2, got {cfg.similar_pairs}")
    if 2 * cfg.similar_pairs > cfg.objects:
        raise ScheduleError("2 * similar_pairs cannot exceed objects")
    if cfg.sessions_per_similar < 15:
        raise ScheduleError(f"sessions_per_similar must be >= 15, got {cfg.sessions_per_similar}")


def _assert_no_symlink_ancestors(path: Path, label: str) -> None:
    raw = str(path)
    if not raw or "\x00" in raw:
        raise ScheduleError(f"Invalid path for {label}")
    cur = Path(path.anchor) if path.is_absolute() else Path(".")
    parts = path.parts[1:] if path.is_absolute() else path.parts
    for part in parts:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            break
        if stat.S_ISLNK(st.st_mode):
            raise ScheduleError(f"Symlink refused in {label}: {cur}")


def write_text_atomic_0644(dest: Path, content: str) -> None:
    _assert_no_symlink_ancestors(dest, "output target")
    _assert_no_symlink_ancestors(dest.parent, "output parent")
    if os.path.lexists(dest):
        st = os.lstat(dest)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise ScheduleError(f"Output target is symlink or non-regular: {dest}")
    if not dest.parent.exists():
        raise ScheduleError(f"Output parent directory does not exist: {dest.parent}")

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    tmp_path: Optional[Path] = None
    fd = -1
    for _ in range(8):
        cand = dest.parent / f".{dest.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
        try:
            fd = os.open(cand, flags, 0o644)
            tmp_path = cand
            break
        except FileExistsError:
            continue
    if fd < 0 or tmp_path is None:
        raise ScheduleError(f"Failed to create unique temp file in {dest.parent}")

    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fd = -1
            fh.write(content)
            fh.flush()
            os.fchmod(fh.fileno(), 0o644)
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest)
        tmp_path = None
        dir_fd = os.open(dest.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if fd >= 0:
            os.close(fd)
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def compute_canonical_sha256(schedule: Dict[str, Any]) -> str:
    body = {k: v for k, v in schedule.items() if k != "schedule_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def _pick_regular_sessions(total_sessions: int, count: int, offset: int) -> List[int]:
    chosen: List[int] = []
    used: Set[int] = set()
    base = offset % max(1, total_sessions - 3)
    for mod_slot in range(4):
        idx = (base + mod_slot) % total_sessions
        while idx in used:
            idx = (idx + 1) % total_sessions
        used.add(idx)
        chosen.append(idx)
    step = total_sessions / float(count)
    for k in range(count):
        if len(chosen) >= count:
            break
        idx = (int(k * step) + offset) % total_sessions
        while idx in used:
            idx = (idx + 1) % total_sessions
        used.add(idx)
        chosen.append(idx)
    chosen.sort()
    return chosen


def generate_schedule(cfg: ScheduleConfig) -> Dict[str, Any]:
    _validate_config(cfg)
    rng = random.Random(cfg.seed)
    k_sim = max(cfg.clips_per_object, cfg.sessions_per_similar)
    regular_count = cfg.objects - 2 * cfg.similar_pairs

    similar_pairs_meta: List[Dict[str, Any]] = []
    obj_sessions: Dict[str, List[int]] = {}
    all_objects: List[str] = []

    if regular_count >= 1:
        total_sessions = 2 * k_sim + 1
        buf_session = k_sim
        for p in range(cfg.similar_pairs):
            a_id, b_id = f"sim_p{p:02d}_a", f"sim_p{p:02d}_b"
            similar_pairs_meta.append({"pair_id": f"pair_{p:02d}", "axis": AXES[p % 2], "members": [a_id, b_id]})
            obj_sessions[a_id] = list(range(0, k_sim))
            obj_sessions[b_id] = list(range(k_sim + 1, 2 * k_sim + 1))
            all_objects.extend([a_id, b_id])
        for r in range(regular_count):
            r_id = f"obj_{r:02d}"
            sess = _pick_regular_sessions(total_sessions, cfg.clips_per_object, offset=r)
            if r == 0 and buf_session not in sess:
                sess[-1] = buf_session
                sess.sort()
            obj_sessions[r_id] = sess
            all_objects.append(r_id)
    else:
        total_sessions = 4 * k_sim
        for p in range(cfg.similar_pairs):
            a_id, b_id = f"sim_p{p:02d}_a", f"sim_p{p:02d}_b"
            similar_pairs_meta.append({"pair_id": f"pair_{p:02d}", "axis": AXES[p % 2], "members": [a_id, b_id]})
            base_a = 0 if (p % 2 == 0) else k_sim
            obj_sessions[a_id] = list(range(base_a, base_a + k_sim))
            obj_sessions[b_id] = list(range(base_a + 2 * k_sim, base_a + 3 * k_sim))
            all_objects.extend([a_id, b_id])

    cell_perm = list(CELLS_2X2)
    rng.shuffle(cell_perm)
    session_buckets: List[List[Dict[str, Any]]] = [[] for _ in range(total_sessions)]
    for obj_idx, obj_id in enumerate(all_objects):
        for k, s_idx in enumerate(obj_sessions[obj_id]):
            bg, light = cell_perm[(k + obj_idx) % 4]
            session_buckets[s_idx].append({
                "object_id": obj_id, "background": bg, "lighting": light,
                "distance": DISTANCES[(k // 4 + obj_idx) % 2],
                "rotation": ROTATIONS[(k + (k // 4) + 2 * obj_idx) % 4],
                "partial_occlusion": (k % 4 == 3),
            })

    sessions_out: List[Dict[str, Any]] = []
    global_clip_idx = 0
    for s_idx in range(total_sessions):
        day = (s_idx // 2) + 1
        tod = "morning" if (s_idx % 2 == 0) else "evening"
        room = "room_a" if (day % 2 == 1) else "room_b"
        exposure_ms = 12.0 if tod == "morning" else 20.0
        bucket = session_buckets[s_idx]
        rng.shuffle(bucket)
        clips_out: List[Dict[str, Any]] = []
        for item in bucket:
            clips_out.append({
                "clip_id": f"clip_{global_clip_idx:04d}", "global_clip_idx": global_clip_idx,
                "session_idx": s_idx, "day": day, "time_of_day": tod, "room": room,
                "auto_exposure_disabled": True, "manual_exposure_ms": exposure_ms, "awb_locked": True, **item,
            })
            global_clip_idx += 1
        sessions_out.append({
            "session_idx": s_idx, "day": day, "time_of_day": tod, "room": room,
            "cooldown_before_sec": 0 if s_idx == 0 else COOLDOWN_SEC,
            "cooldown_after_sec": COOLDOWN_SEC if (s_idx + 1 < total_sessions) else 0,
            "auto_exposure_disabled": True, "manual_exposure_ms": exposure_ms, "awb_locked": True, "clips": clips_out,
        })

    schedule: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "seed": cfg.seed,
        "config": {
            "objects": cfg.objects, "clips_per_object": cfg.clips_per_object,
            "similar_pairs": cfg.similar_pairs, "sessions_per_similar": cfg.sessions_per_similar,
        },
        "neon_signoff_required": True,
        "similar_pairs": similar_pairs_meta,
        "sessions": sessions_out,
    }
    schedule["schedule_sha256"] = compute_canonical_sha256(schedule)
    verify_schedule(schedule)
    return schedule


def _is_valid_pos_int(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, int) and val > 0


def _is_valid_exposure_ms(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    try:
        fv = float(val)
    except OverflowError:
        return False
    return math.isfinite(fv) and 0.0 < fv <= 30.0


def verify_schedule(schedule: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(schedule, dict):
        raise ScheduleError("Schedule must be a dict")
    if schedule.get("schema_version") != SCHEMA_VERSION:
        raise ScheduleError(f"Unsupported schema_version: {schedule.get('schema_version')}")
    if schedule.get("neon_signoff_required") is not True:
        raise ScheduleError("neon_signoff_required must be true")
    expected_sha = compute_canonical_sha256(schedule)
    if schedule.get("schedule_sha256") != expected_sha:
        raise ScheduleError("schedule_sha256 mismatch")

    cfg_raw = schedule.get("config")
    if not isinstance(cfg_raw, dict):
        raise ScheduleError("Missing config")
    cfg = ScheduleConfig(
        objects=cfg_raw.get("objects"), clips_per_object=cfg_raw.get("clips_per_object"),
        similar_pairs=cfg_raw.get("similar_pairs"), sessions_per_similar=cfg_raw.get("sessions_per_similar"),
        seed=schedule.get("seed"),
    )
    _validate_config(cfg)

    sessions = schedule.get("sessions")
    if not isinstance(sessions, list) or not sessions:
        raise ScheduleError("sessions must be non-empty list")

    obj_clips: Dict[str, List[Dict[str, Any]]] = {}
    cell_rotations: Dict[Tuple[str, str], Set[str]] = {}
    prev_global = -1
    for i, sess in enumerate(sessions):
        if not isinstance(sess, dict):
            raise ScheduleError(f"Session {i}: must be a dict")
        if sess.get("session_idx") != i:
            raise ScheduleError(f"Session {i}: session_idx mismatch")
        if sess.get("auto_exposure_disabled") is not True:
            raise ScheduleError(f"Session {i}: auto_exposure_disabled must be true")
        exp_ms = sess.get("manual_exposure_ms")
        if not _is_valid_exposure_ms(exp_ms):
            raise ScheduleError(f"Session {i}: invalid manual_exposure_ms")
        if sess.get("awb_locked") is not True:
            raise ScheduleError(f"Session {i}: awb_locked must be true")
        if i > 0 and not _is_valid_pos_int(sess.get("cooldown_before_sec")):
            raise ScheduleError(f"Session {i}: missing or invalid cooldown_before_sec")
        if i + 1 < len(sessions) and not _is_valid_pos_int(sess.get("cooldown_after_sec")):
            raise ScheduleError(f"Session {i}: missing or invalid cooldown_after_sec")
        clips_list = sess.get("clips")
        if not isinstance(clips_list, list):
            raise ScheduleError(f"Session {i}: clips must be a list")
        for clip in clips_list:
            if not isinstance(clip, dict):
                raise ScheduleError(f"Session {i}: clip must be a dict")
            g_idx = clip.get("global_clip_idx")
            if isinstance(g_idx, bool) or g_idx != prev_global + 1:
                raise ScheduleError("Non-contiguous global_clip_idx")
            prev_global = g_idx
            if clip.get("session_idx") != i:
                raise ScheduleError(f"Clip {g_idx}: session_idx mismatch")
            for fld in ("day", "time_of_day", "room"):
                if clip.get(fld) != sess.get(fld):
                    raise ScheduleError(f"Clip {g_idx}: {fld} mismatch with session {i}")
            if clip.get("auto_exposure_disabled") is not True:
                raise ScheduleError(f"Clip {g_idx}: auto_exposure_disabled must be true")
            c_exp = clip.get("manual_exposure_ms")
            if not _is_valid_exposure_ms(c_exp) or float(c_exp) != float(exp_ms):
                raise ScheduleError(f"Clip {g_idx}: manual_exposure_ms mismatch or invalid")
            if clip.get("awb_locked") is not True:
                raise ScheduleError(f"Clip {g_idx}: awb_locked must be true")
            oid = clip.get("object_id")
            bg = clip.get("background")
            light = clip.get("lighting")
            rot = clip.get("rotation")
            if not isinstance(oid, str) or not isinstance(bg, str) or not isinstance(light, str) or not isinstance(rot, str):
                raise ScheduleError(f"Clip {g_idx}: missing required string fields")
            cell_rotations.setdefault((bg, light), set()).add(rot)
            obj_clips.setdefault(oid, []).append(clip)

    if len(obj_clips) != cfg.objects:
        raise ScheduleError(f"Expected {cfg.objects} objects, found {len(obj_clips)}")

    for obj_id, clips in obj_clips.items():
        if len(clips) < cfg.clips_per_object:
            raise ScheduleError(f"{obj_id}: clips < {cfg.clips_per_object}")
        if len({c.get("background") for c in clips}) < 2 or len({c.get("lighting") for c in clips}) < 2:
            raise ScheduleError(f"{obj_id}: must cover >= 2 backgrounds and >= 2 lighting conditions")
        if len({(c.get("background"), c.get("lighting")) for c in clips}) < 4:
            raise ScheduleError(f"{obj_id}: must cover >= 4 (background, lighting) cells")
        if len({(c.get("background"), c.get("lighting"), c.get("distance")) for c in clips}) < 8:
            raise ScheduleError(f"{obj_id}: must cover all 8 (background, lighting, distance) cells")
        if len({c.get("distance") for c in clips}) < 2 or len({c.get("rotation") for c in clips}) < 2:
            raise ScheduleError(f"{obj_id}: must cover >= 2 distances and >= 2 rotations")
        if not any(c.get("partial_occlusion") is True for c in clips):
            raise ScheduleError(f"{obj_id}: must include >= 1 partial occlusion")
        if {c.get("time_of_day") for c in clips} != {"morning", "evening"} or {c.get("room") for c in clips} != {"room_a", "room_b"}:
            raise ScheduleError(f"{obj_id}: must cover morning/evening and room_a/room_b")

    for cell, rots in cell_rotations.items():
        if len(rots) < 4:
            raise ScheduleError(f"Confounded (background, lighting) cell {cell}: rotations={sorted(rots)}")

    pairs = schedule.get("similar_pairs")
    if not isinstance(pairs, list) or len(pairs) != cfg.similar_pairs:
        raise ScheduleError("similar_pairs count mismatch")
    axis_counts = {AXES[0]: 0, AXES[1]: 0}
    for pair in pairs:
        if not isinstance(pair, dict):
            raise ScheduleError("similar_pairs entry must be a dict")
        axis = pair.get("axis")
        if axis not in axis_counts:
            raise ScheduleError(f"Invalid similar pair axis: {axis}")
        axis_counts[axis] += 1
        members = pair.get("members")
        if not isinstance(members, list) or len(members) != 2:
            raise ScheduleError("similar_pairs members must be 2-element list")
        a_id, b_id = members[0], members[1]
        if a_id not in obj_clips or b_id not in obj_clips:
            raise ScheduleError(f"Unknown member in pair {pair.get('pair_id')}")
        a_clips, b_clips = obj_clips[a_id], obj_clips[b_id]
        if len({c["session_idx"] for c in a_clips}) < cfg.sessions_per_similar:
            raise ScheduleError(f"{a_id}: sessions < {cfg.sessions_per_similar}")
        if len({c["session_idx"] for c in b_clips}) < cfg.sessions_per_similar:
            raise ScheduleError(f"{b_id}: sessions < {cfg.sessions_per_similar}")
        for ca in a_clips:
            for cb in b_clips:
                if abs(ca["session_idx"] - cb["session_idx"]) < 2 or abs(ca["global_clip_idx"] - cb["global_clip_idx"]) < 2:
                    raise ScheduleError(f"Pair {pair.get('pair_id')} adjacent session or clip")
        pair_days = {c["day"] for c in a_clips} | {c["day"] for c in b_clips}
        pair_rooms = {c["room"] for c in a_clips} | {c["room"] for c in b_clips}
        if len(pair_days) < 3 or pair_rooms != {"room_a", "room_b"}:
            raise ScheduleError(f"Pair {pair.get('pair_id')} lacks >= 3 days or both rooms")

    if axis_counts[AXES[0]] < 1 or axis_counts[AXES[1]] < 1 or abs(axis_counts[AXES[0]] - axis_counts[AXES[1]]) > 1:
        raise ScheduleError(f"Similar pair axes unbalanced: {axis_counts}")
    return {"sessions": len(sessions), "clips": prev_global + 1, "sha256": expected_sha}
def run_generator(
    cfg: ScheduleConfig,
    out_path: Optional[Path] = None,
    *,
    dry_run: bool = False,
    write_text_fn: Optional[Callable[[Path, str], None]] = None,
    stdout: Optional[io.TextIOBase] = None,
) -> Tuple[int, Dict[str, Any]]:
    writer = write_text_fn or write_text_atomic_0644
    out_stream = stdout if stdout is not None else sys.stdout
    if out_path is None and not dry_run:
        raise ScheduleError("Either --out or --dry-run must be provided")
    schedule = generate_schedule(cfg)
    summary = verify_schedule(schedule)
    text = json.dumps(schedule, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    if out_path is not None and not dry_run:
        writer(out_path, text)
    elif out_path is not None and dry_run:
        _assert_no_symlink_ancestors(out_path, "output target")
        _assert_no_symlink_ancestors(out_path.parent, "output parent")
    out_stream.write(
        f"EXP_D_SCHEDULE verdict=PASS sha256={summary['sha256']} "
        f"sessions={summary['sessions']} clips={summary['clips']}\n"
    )
    return EXIT_OK, schedule


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deterministic Exp D Latin-square schedule generator")
    parser.add_argument("--objects", type=int, default=20)
    parser.add_argument("--clips-per-object", type=int, default=8)
    parser.add_argument("--similar-pairs", type=int, default=2)
    parser.add_argument("--sessions-per-similar", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = _parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_ERROR
    try:
        cfg = ScheduleConfig(
            objects=args.objects, clips_per_object=args.clips_per_object,
            similar_pairs=args.similar_pairs, sessions_per_similar=args.sessions_per_similar,
            seed=args.seed,
        )
        rc, _ = run_generator(cfg, args.out, dry_run=bool(args.dry_run))
        return rc
    except (ScheduleError, OSError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
