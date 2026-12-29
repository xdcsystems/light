#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pre-extractor validator and manifest checker for Experiment D (PR-SIGHT-00d).

Enforces project specification/sight_00d_manifest_spec.md strictly before
feature extraction or train/eval scoring:
  1. Object composition (>= 20 total, >= 12 COCO with 3 legacy cls%64 collision
     pairs, >= 4 intra-class pairs of exact size 2 with >= 40 eval probes/pair
     and >= 15 distinct eval sessions/object, >= 4 non_coco objects).
  2. Multi-frame clip & manual_bbox framing rules (num_frames >= 2, fps > 0,
     >= 8 distinct clips/object covering center/corner/scale_05/scale_15,
     free background strip >= 0.15 of frame width and height strictly from
     manual_bbox -- never foa_bbox).
  3. Leak-free 60% train / 40% eval split (zero clip_id and (object_id,
     session_id) overlap; every object has center and corner in eval; explicit
     ban on post-hoc filtering of foa_fallback_full=true clips).
  4. Reject log schema validation (corpus_d_reject_log.jsonl: stage must be
     "pre_extractor", reshoot_count <= 1, no post-hoc foa_fallback rejections).
  5. Deterministic outputs strictly inside build/ (forbids /tmp and $HOME root):
     exp_d_validation_report.json, optional exp_d_manifest_checked.json,
     and SHA256SUMS.txt.

Python 3.9+ stdlib only. Pure ASCII.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

MIN_TOTAL_OBJECTS = 20
MIN_COCO_OBJECTS = 12
MIN_INTRA_PAIRS = 4
MIN_NON_COCO_OBJECTS = 4
MIN_CLIPS_PER_OBJECT = 8
MIN_EVAL_PROBES_PER_PAIR = 40
MIN_EVAL_SESSIONS_PER_PAIR_OBJ = 15
MIN_BG_MARGIN_FRAC = 0.15
EVAL_RATIO_MIN = 0.35
EVAL_RATIO_MAX = 0.45

VALID_GROUPS = frozenset({"coco", "intra_pair", "non_coco"})
VALID_SPLITS = frozenset({"train", "eval"})
VALID_VIEW_TAGS = frozenset({"center", "corner", "scale_05", "scale_15"})
REQUIRED_EVAL_VIEWS = frozenset({"center", "corner"})

LEGACY_COLLISION_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("person", "mouse"),
    ("cat", "toothbrush"),
    ("car", "keyboard"),
)

COCO_ID_TO_NAME: Dict[int, str] = {
    0: "person",
    2: "car",
    15: "cat",
    64: "mouse",
    66: "keyboard",
    79: "toothbrush",
}

TS_UTC_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|\+00:00)$"
)
FORBIDDEN_REJECT_REASON_RE = re.compile(
    r"foa[_\s-]*fallback|fallback[_\s-]*full", re.IGNORECASE
)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _normalize_coco_class(raw: Any) -> Optional[str]:
    if _is_strict_int(raw):
        return COCO_ID_TO_NAME.get(int(raw), str(int(raw)))
    if isinstance(raw, str):
        cleaned = raw.strip().lower()
        return cleaned if cleaned else None
    return None


def validate_out_dir(out_dir: Path) -> Path:
    """Enforce output directory strictly inside a build/ subtree (no /tmp or $HOME root)."""
    resolved = out_dir.expanduser().resolve()
    tmp_root = Path("/tmp").resolve()
    if resolved == tmp_root or tmp_root in resolved.parents:
        raise ValueError(f"out_dir must not be under /tmp: {resolved}")
    home_env = os.environ.get("HOME", "").strip()
    if home_env:
        home_root = Path(home_env).resolve()
        if resolved == home_root:
            raise ValueError(f"out_dir must not be $HOME root: {resolved}")
    if "build" not in resolved.parts:
        raise ValueError(f"out_dir must reside inside a build/ directory: {resolved}")
    return resolved


def check_manual_bbox_margin(
    bbox: Any,
    frame_w: Optional[Any] = None,
    frame_h: Optional[Any] = None,
) -> Tuple[bool, str, Tuple[float, float]]:
    """Verify >= 0.15 free background strip in width & height strictly via manual_bbox."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return False, "manual_bbox must be a 4-element [x, y, w, h] list", (0.0, 0.0)
    if not all(_is_finite_number(v) for v in bbox):
        return False, "manual_bbox contains non-finite or non-numeric values", (0.0, 0.0)
    x, y, w, h = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    if w <= 0.0 or h <= 0.0 or x < 0.0 or y < 0.0:
        return False, "manual_bbox has non-positive size or negative origin", (0.0, 0.0)

    if max(x + w, y + h) > 1.0 + 1e-6:
        if w <= 1.0 + 1e-6 or h <= 1.0 + 1e-6 or max(x, y, w, h) <= 2.0:
            return False, "manual_bbox exceeds [0,1] normalized bounds (refusing silent pixel rescaling)", (0.0, 0.0)
        if _is_finite_number(frame_w) and _is_finite_number(frame_h):
            fw = float(frame_w)
            fh = float(frame_h)
            if fw <= 0.0 or fh <= 0.0:
                return False, "invalid frame_w/frame_h for pixel manual_bbox", (0.0, 0.0)
            x, y, w, h = x / fw, y / fh, w / fw, h / fh
        else:
            return False, "manual_bbox exceeds [0,1] without frame_w/frame_h", (0.0, 0.0)

    if x + w > 1.0 + 1e-6 or y + h > 1.0 + 1e-6:
        return False, "manual_bbox extends outside frame bounds", (0.0, 0.0)

    margin_x = max(x, max(0.0, 1.0 - (x + w)))
    margin_y = max(y, max(0.0, 1.0 - (y + h)))
    eps = 1e-9
    if margin_x + eps < MIN_BG_MARGIN_FRAC or margin_y + eps < MIN_BG_MARGIN_FRAC:
        return (
            False,
            f"manual_bbox free bg margin ({margin_x:.3f}, {margin_y:.3f}) < {MIN_BG_MARGIN_FRAC}",
            (margin_x, margin_y),
        )
    return True, "", (margin_x, margin_y)


def validate_reject_log(
    reject_log_path: Path,
) -> Tuple[List[Dict[str, Any]], List[str], Set[str]]:
    """Validate corpus_d_reject_log.jsonl strictly (stage == pre_extractor, reshoot <= 1)."""
    errors: List[str] = []
    entries: List[Dict[str, Any]] = []
    rejected_clips: Set[str] = set()
    if not reject_log_path.is_file():
        return entries, [f"reject log not found: {reject_log_path}"], rejected_clips

    try:
        raw_text = reject_log_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return entries, [f"failed to read reject log {reject_log_path}: {exc}"], rejected_clips
    seen_obj_sess_reshoots: Dict[Tuple[str, str], int] = defaultdict(int)
    for lineno, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
        except json.JSONDecodeError as exc:
            errors.append(f"reject_log:{lineno}: invalid JSON: {exc}")
            continue
        if not isinstance(rec, dict):
            errors.append(f"reject_log:{lineno}: entry must be a JSON object")
            continue

        for req_str in ("clip_id", "object_id", "session_id", "reason", "ts_utc"):
            val = rec.get(req_str)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"reject_log:{lineno}: missing or empty '{req_str}'")

        stage = rec.get("stage")
        if stage != "pre_extractor":
            errors.append(
                f"reject_log:{lineno}: invalid stage {stage!r} (must be 'pre_extractor')"
            )

        reshoot = rec.get("reshoot_count")
        if not _is_strict_int(reshoot) or int(reshoot) < 0 or int(reshoot) > 1:
            errors.append(
                f"reject_log:{lineno}: reshoot_count must be integer in [0, 1], got {reshoot!r}"
            )

        ts_utc = rec.get("ts_utc")
        if isinstance(ts_utc, str):
            ts_clean = ts_utc.strip()
            if not TS_UTC_RE.match(ts_clean):
                errors.append(f"reject_log:{lineno}: invalid UTC timestamp '{ts_utc}'")
            else:
                try:
                    datetime.fromisoformat(ts_clean.replace("Z", "+00:00"))
                except ValueError:
                    errors.append(f"reject_log:{lineno}: invalid calendar UTC timestamp '{ts_utc}'")

        reason = rec.get("reason")
        if isinstance(reason, str) and FORBIDDEN_REJECT_REASON_RE.search(reason):
            errors.append(
                f"reject_log:{lineno}: forbidden post-hoc foa_fallback_full rejection: '{reason}'"
            )

        clip_id = rec.get("clip_id")
        if isinstance(clip_id, str) and clip_id.strip():
            c_norm = clip_id.strip()
            if c_norm in rejected_clips:
                errors.append(f"reject_log:{lineno}: duplicate rejected clip_id '{c_norm}'")
            rejected_clips.add(c_norm)
        r_oid = rec.get("object_id")
        r_sess = rec.get("session_id")
        if (
            isinstance(r_oid, str) and r_oid.strip()
            and isinstance(r_sess, str) and r_sess.strip()
            and _is_strict_int(reshoot) and int(reshoot) >= 0
        ):
            key = (r_oid.strip(), r_sess.strip())
            seen_obj_sess_reshoots[key] += int(reshoot)
            if seen_obj_sess_reshoots[key] > 1:
                errors.append(f"reject_log:{lineno}: cumulative reshoot_count > 1 for {key}")
        entries.append(rec)

    return entries, errors, rejected_clips


def _validate_sample_records(
    samples: List[Any],
    rejected_clips: Set[str],
) -> Tuple[List[str], Dict[str, Any]]:
    """Validate per-sample fields, framing, and build aggregation indexes."""
    errors: List[str] = []
    seen_sample_ids: Set[str] = set()
    obj_groups: Dict[str, str] = {}
    obj_coco_cls: Dict[str, Optional[str]] = {}
    obj_pair_id: Dict[str, str] = {}
    obj_clips: Dict[str, Set[str]] = defaultdict(set)
    obj_views: Dict[str, Set[str]] = defaultdict(set)
    obj_eval_views: Dict[str, Set[str]] = defaultdict(set)
    obj_splits: Dict[str, Set[str]] = defaultdict(set)
    pair_objects: Dict[str, Set[str]] = defaultdict(set)
    pair_eval_probes: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
    pair_obj_eval_sessions: Dict[str, Dict[str, Set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    train_clips: Set[str] = set()
    eval_clips: Set[str] = set()
    train_obj_sessions: Set[Tuple[str, str]] = set()
    eval_obj_sessions: Set[Tuple[str, str]] = set()
    train_count = 0
    eval_count = 0
    fallback_eval_total = 0
    fallback_eval_non_coco = 0
    posthoc_filter_violations = 0

    for idx, item in enumerate(samples):
        tag = f"sample[{idx}]"
        if not isinstance(item, dict):
            errors.append(f"{tag}: entry must be a JSON object")
            continue

        sid_raw = item.get("sample_id")
        if not isinstance(sid_raw, str) or not sid_raw.strip():
            errors.append(f"{tag}: missing or empty sample_id")
            sid = ""
        elif sid_raw != sid_raw.strip():
            errors.append(f"{tag}: sample_id has leading/trailing whitespace: {sid_raw!r}")
            sid = sid_raw.strip()
        else:
            sid = sid_raw
            if sid in seen_sample_ids:
                errors.append(f"{tag}: duplicate sample_id '{sid}'")
            else:
                seen_sample_ids.add(sid)

        oid_raw = item.get("object_id")
        grp = item.get("group")
        spl = item.get("split")
        cid_raw = item.get("clip_id")
        sess_raw = item.get("session_id")
        vtag = item.get("view_tag")

        if not isinstance(oid_raw, str) or not oid_raw.strip():
            errors.append(f"{tag}: missing or empty object_id")
            continue
        if oid_raw != oid_raw.strip():
            errors.append(f"{tag}: object_id has leading/trailing whitespace: {oid_raw!r}")
        oid = oid_raw.strip()
        if grp not in VALID_GROUPS:
            errors.append(f"{tag}: invalid group {grp!r}")
            continue
        if spl not in VALID_SPLITS:
            errors.append(f"{tag}: invalid split {spl!r}")
            continue
        if not isinstance(cid_raw, str) or not cid_raw.strip():
            errors.append(f"{tag}: missing or empty clip_id")
            continue
        if cid_raw != cid_raw.strip():
            errors.append(f"{tag}: clip_id has leading/trailing whitespace: {cid_raw!r}")
        cid = cid_raw.strip()
        if not isinstance(sess_raw, str) or not sess_raw.strip():
            errors.append(f"{tag}: missing or empty session_id")
            continue
        if sess_raw != sess_raw.strip():
            errors.append(f"{tag}: session_id has leading/trailing whitespace: {sess_raw!r}")
        sess = sess_raw.strip()
        if vtag not in VALID_VIEW_TAGS:
            errors.append(f"{tag}: invalid view_tag {vtag!r}")

        if cid in rejected_clips:
            errors.append(f"{tag}: clip_id '{cid}' was rejected in reject log")

        if oid in obj_groups and obj_groups[oid] != grp:
            errors.append(
                f"{tag}: object_id '{oid}' appears in multiple groups "
                f"('{obj_groups[oid]}' vs '{grp}')"
            )
        obj_groups[oid] = grp

        nframes = item.get("num_frames")
        fps = item.get("fps")
        if not _is_strict_int(nframes) or int(nframes) < 2:
            errors.append(f"{tag}: num_frames must be integer >= 2, got {nframes!r}")
        if not _is_finite_number(fps) or float(fps) <= 0.0:
            errors.append(f"{tag}: fps must be finite > 0, got {fps!r}")

        ok_bbox, bbox_err, _ = check_manual_bbox_margin(
            item.get("manual_bbox"), item.get("frame_w"), item.get("frame_h")
        )
        if not ok_bbox:
            errors.append(f"{tag} ({sid}): {bbox_err}")

        fb_full = item.get("foa_fallback_full", False)
        if not isinstance(fb_full, bool):
            errors.append(f"{tag}: foa_fallback_full must be bool, got {fb_full!r}")
            fb_full = False
        excl_raw = item.get("excluded", False)
        drop_raw = item.get("dropped", False)
        if not isinstance(excl_raw, bool):
            errors.append(f"{tag}: excluded must be bool, got {excl_raw!r}")
            excl_raw = False
        if not isinstance(drop_raw, bool):
            errors.append(f"{tag}: dropped must be bool, got {drop_raw!r}")
            drop_raw = False
        excluded_flag = excl_raw or drop_raw
        if fb_full and excluded_flag:
            posthoc_filter_violations += 1
            errors.append(
                f"{tag} ({sid}): forbidden post-hoc exclusion of foa_fallback_full=true clip"
            )
        elif excluded_flag:
            errors.append(f"{tag} ({sid}): excluded/dropped sample must not appear in active manifest")

        coco_name = _normalize_coco_class(item.get("coco_cls"))
        if grp == "coco" and coco_name is None:
            errors.append(f"{tag} ({sid}): coco object '{oid}' missing coco_cls")
        if coco_name is not None:
            if oid in obj_coco_cls and obj_coco_cls[oid] not in (None, coco_name):
                errors.append(f"{tag}: object '{oid}' has conflicting coco_cls")
            obj_coco_cls[oid] = coco_name

        obj_clips[oid].add(cid)
        if vtag in VALID_VIEW_TAGS:
            obj_views[oid].add(vtag)
        obj_splits[oid].add(spl)

        if spl == "train":
            train_count += 1
            train_clips.add(cid)
            train_obj_sessions.add((oid, sess))
        else:
            eval_count += 1
            eval_clips.add(cid)
            eval_obj_sessions.add((oid, sess))
            if vtag in VALID_VIEW_TAGS:
                obj_eval_views[oid].add(vtag)
            if fb_full:
                fallback_eval_total += 1
                if grp == "non_coco":
                    fallback_eval_non_coco += 1

        if grp == "intra_pair":
            pid_raw = item.get("pair_id")
            if not isinstance(pid_raw, str) or not pid_raw.strip():
                errors.append(f"{tag} ({sid}): intra_pair object '{oid}' missing pair_id")
            else:
                if pid_raw != pid_raw.strip():
                    errors.append(f"{tag} ({sid}): pair_id has leading/trailing whitespace: {pid_raw!r}")
                pid = pid_raw.strip()
                if oid in obj_pair_id and obj_pair_id[oid] != pid:
                    errors.append(
                        f"{tag}: intra_pair object '{oid}' belongs to multiple pair_ids "
                        f"('{obj_pair_id[oid]}' vs '{pid}')"
                    )
                obj_pair_id[oid] = pid
                pair_objects[pid].add(oid)
                if spl == "eval":
                    pair_eval_probes[pid].add((cid, sess))
                    pair_obj_eval_sessions[pid][oid].add(sess)

    agg: Dict[str, Any] = {
        "obj_groups": obj_groups,
        "obj_coco_cls": obj_coco_cls,
        "obj_clips": obj_clips,
        "obj_views": obj_views,
        "obj_eval_views": obj_eval_views,
        "obj_splits": obj_splits,
        "pair_objects": pair_objects,
        "pair_eval_probes": pair_eval_probes,
        "pair_obj_eval_sessions": pair_obj_eval_sessions,
        "train_clips": train_clips,
        "eval_clips": eval_clips,
        "train_obj_sessions": train_obj_sessions,
        "eval_obj_sessions": eval_obj_sessions,
        "train_count": train_count,
        "eval_count": eval_count,
        "fallback_eval_total": fallback_eval_total,
        "fallback_eval_non_coco": fallback_eval_non_coco,
        "posthoc_filter_violations": posthoc_filter_violations,
    }
    return errors, agg


def _validate_aggregates(agg: Dict[str, Any], meta: Dict[str, Any]) -> List[str]:
    """Check corpus-level composition, leakage, split ratio, and pair thresholds."""
    errors: List[str] = []
    if meta.get("filtered_foa_fallback_full") is True or meta.get("drop_foa_fallback_full") is True:
        errors.append("_meta indicates forbidden post-hoc filtering of foa_fallback_full clips")

    obj_groups: Dict[str, str] = agg["obj_groups"]
    total_objs = len(obj_groups)
    coco_objs = [o for o, g in obj_groups.items() if g == "coco"]
    non_coco_objs = [o for o, g in obj_groups.items() if g == "non_coco"]
    pair_objects: Dict[str, Set[str]] = agg["pair_objects"]

    if total_objs < MIN_TOTAL_OBJECTS:
        errors.append(f"total objects {total_objs} < {MIN_TOTAL_OBJECTS}")
    if len(coco_objs) < MIN_COCO_OBJECTS:
        errors.append(f"coco objects {len(coco_objs)} < {MIN_COCO_OBJECTS}")
    if len(non_coco_objs) < MIN_NON_COCO_OBJECTS:
        errors.append(f"non_coco objects {len(non_coco_objs)} < {MIN_NON_COCO_OBJECTS}")
    if len(pair_objects) < MIN_INTRA_PAIRS:
        errors.append(f"intra_pair count {len(pair_objects)} < {MIN_INTRA_PAIRS}")

    present_coco = {
        agg["obj_coco_cls"].get(o) for o in coco_objs if agg["obj_coco_cls"].get(o)
    }
    for cls_a, cls_b in LEGACY_COLLISION_PAIRS:
        if cls_a not in present_coco or cls_b not in present_coco:
            errors.append(
                f"missing required legacy cls%64 collision pair ({cls_a}, {cls_b})"
            )

    for pid, members in sorted(pair_objects.items()):
        if len(members) != 2:
            errors.append(f"intra_pair '{pid}' must have exact 2 objects, got {len(members)}")
        member_classes = {agg["obj_coco_cls"].get(o) for o in members}
        if None in member_classes and len(member_classes) > 1:
            errors.append(f"intra_pair '{pid}' mixes labeled and unlabeled coco_cls members")
        elif len(member_classes) > 1:
            errors.append(
                f"intra_pair '{pid}' mixes different classes: {sorted(str(c) for c in member_classes)}"
            )
        eval_probes = len(agg["pair_eval_probes"][pid])
        if eval_probes < MIN_EVAL_PROBES_PER_PAIR:
            errors.append(
                f"intra_pair '{pid}' eval probes {eval_probes} < {MIN_EVAL_PROBES_PER_PAIR}"
            )
        for member in sorted(members):
            n_sess = len(agg["pair_obj_eval_sessions"][pid][member])
            if n_sess < MIN_EVAL_SESSIONS_PER_PAIR_OBJ:
                errors.append(
                    f"intra_pair '{pid}' object '{member}' eval sessions "
                    f"{n_sess} < {MIN_EVAL_SESSIONS_PER_PAIR_OBJ}"
                )

    for oid in sorted(obj_groups):
        n_clips = len(agg["obj_clips"][oid])
        if n_clips < MIN_CLIPS_PER_OBJECT:
            errors.append(f"object '{oid}' clips {n_clips} < {MIN_CLIPS_PER_OBJECT}")
        missing_views = sorted(VALID_VIEW_TAGS - agg["obj_views"][oid])
        if missing_views:
            errors.append(f"object '{oid}' missing view_tags {missing_views}")
        if "train" not in agg["obj_splits"][oid] or "eval" not in agg["obj_splits"][oid]:
            errors.append(f"object '{oid}' missing train or eval split samples")
        missing_eval_v = sorted(REQUIRED_EVAL_VIEWS - agg["obj_eval_views"][oid])
        if missing_eval_v:
            errors.append(f"object '{oid}' missing eval view_tags {missing_eval_v}")

    clip_leak = sorted(agg["train_clips"] & agg["eval_clips"])
    if clip_leak:
        errors.append(f"train/eval clip_id leakage detected ({len(clip_leak)} clips): {clip_leak[:5]}")
    sess_leak = sorted(agg["train_obj_sessions"] & agg["eval_obj_sessions"])
    if sess_leak:
        errors.append(
            f"train/eval (object_id, session_id) leakage detected ({len(sess_leak)} pairs)"
        )

    total_samples = agg["train_count"] + agg["eval_count"]
    if total_samples == 0:
        errors.append("manifest contains 0 valid samples")
    else:
        eval_ratio = agg["eval_count"] / float(total_samples)
        if eval_ratio < EVAL_RATIO_MIN or eval_ratio > EVAL_RATIO_MAX:
            errors.append(
                f"eval split ratio {eval_ratio:.3f} outside allowed 60/40 band "
                f"[{EVAL_RATIO_MIN:.2f}, {EVAL_RATIO_MAX:.2f}]"
            )
    return errors


def validate_manifest_data(
    manifest: Dict[str, Any],
    reject_log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run complete fail-closed pre-extractor validation on a manifest dict."""
    errors: List[str] = []
    meta = manifest.get("_meta", {})
    if not isinstance(meta, dict):
        errors.append("_meta must be a JSON object when present")
        meta = {}

    samples = manifest.get("samples")
    if not isinstance(samples, list) or not samples:
        errors.append("manifest must contain a non-empty 'samples' list")
        samples = []

    reject_entries: List[Dict[str, Any]] = []
    rejected_clips: Set[str] = set()
    if reject_log_path is not None:
        reject_entries, rej_errs, rejected_clips = validate_reject_log(reject_log_path)
        errors.extend(rej_errs)

    rec_errs, agg = _validate_sample_records(samples, rejected_clips)
    errors.extend(rec_errs)
    errors.extend(_validate_aggregates(agg, meta))

    obj_groups: Dict[str, str] = agg["obj_groups"]
    total_samples = agg["train_count"] + agg["eval_count"]
    eval_ratio = (agg["eval_count"] / float(total_samples)) if total_samples > 0 else 0.0

    return {
        "verdict": "PASS" if not errors else "FAIL",
        "error_count": len(errors),
        "errors": errors,
        "summary": {
            "total_samples": total_samples,
            "train_samples": agg["train_count"],
            "eval_samples": agg["eval_count"],
            "eval_ratio": round(eval_ratio, 4),
            "total_objects": len(obj_groups),
            "coco_objects": sum(1 for g in obj_groups.values() if g == "coco"),
            "intra_pair_count": len(agg["pair_objects"]),
            "non_coco_objects": sum(1 for g in obj_groups.values() if g == "non_coco"),
            "foa_fallback_full_eval_count": agg["fallback_eval_total"],
            "foa_fallback_full_eval_non_coco_count": agg["fallback_eval_non_coco"],
            "posthoc_filter_violations": agg["posthoc_filter_violations"],
            "reject_log_entries": len(reject_entries),
        },
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_outputs(
    out_dir: Path,
    report: Dict[str, Any],
    manifest: Optional[Dict[str, Any]],
    emit_manifest: bool,
) -> List[Path]:
    """Write deterministic JSON report, optional checked manifest, and SHA256SUMS.txt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    report_path = out_dir / "exp_d_validation_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    written.append(report_path)

    manifest_path = out_dir / "exp_d_manifest_checked.json"
    if emit_manifest and report["verdict"] == "PASS" and manifest is not None:
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        written.append(manifest_path)
    elif manifest_path.exists():
        manifest_path.unlink()

    sums_lines = [f"{_sha256_file(p)}  {p.name}" for p in sorted(written, key=lambda x: x.name)]
    sums_path = out_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    written.append(sums_path)
    return written


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pre-extractor validator for Experiment D capture manifest and reject log."
    )
    parser.add_argument("--manifest", required=True, help="Input Experiment D manifest JSON path")
    parser.add_argument(
        "--reject-log",
        default=None,
        help="Optional corpus_d_reject_log.jsonl path",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output directory (must be inside build/; /tmp and $HOME root forbidden)",
    )
    parser.add_argument(
        "--emit-manifest",
        action="store_true",
        help="Write exp_d_manifest_checked.json when validation passes",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        out_dir = validate_out_dir(Path(args.out_dir))
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        print(f"ERROR: manifest not found: {manifest_path}", file=sys.stderr)
        return 2
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"ERROR: failed to read manifest JSON: {exc}", file=sys.stderr)
        return 2
    if not isinstance(manifest, dict):
        print("ERROR: manifest root must be a JSON object", file=sys.stderr)
        return 2

    reject_path = Path(args.reject_log) if args.reject_log else None
    report = validate_manifest_data(manifest, reject_path)
    write_outputs(out_dir, report, manifest, args.emit_manifest)
    print(
        f"EXP_D_VALIDATOR verdict={report['verdict']} "
        f"errors={report['error_count']} "
        f"objects={report['summary']['total_objects']} "
        f"samples={report['summary']['total_samples']}"
    )
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
