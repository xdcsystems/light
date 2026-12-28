#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""PR-SIGHT-00d: Experiment D vision SDR separability benchmark harness.

Implements sight_plan_neona_v2.md (Z22) + Entry 102 (V1-V3) + Entry 104 Section G:
  - Decisive SDR mode: 72 neurons, k=16 (ventral "what" bank [104, 176)).
  - Reference-only upper bound: 256 bits, k=24 (decisive_row=False).
  - Recalculated Entry 104 G.1 thresholds for 72/16 (random Jaccard=0.128, cos=0.222):
      PASS: Top-1 >= 0.75 (95% Wilson CI low > shuffled-label CI high),
            sdr_gap >= 0.34, jaccard_same >= 0.54, jaccard_diff <= 0.22,
            center->corner shift drop <= 0.10,
            intra-class pairs >= 0.70 with 95% Wilson CI low > 0.50 on N >= 40
            independent held-out probes, for EVERY pair (3 seeds NEVER inflate N),
            non-COCO with VisionFoaLoop motion bbox >= 0.65 (a full-frame fallback of
            the loop is a miss), Top-1 CI low > random-background-bbox CI high.
      KILL: Top-1 < 0.40 OR sdr_gap < 0.20 OR intra-class pairs < 0.55.
      INVALID: clip/session leakage, single-frame photo (num_frames < 2) on
               VisionFoaLoop non-COCO clip, or shuffled-label Top-1 > 0.10 (labels are
            shuffled between recordings, SHUFFLED_LABEL_REPEATS times per seed).
      INCOMPLETE: dataset coverage below minimum or missing P4 provenance
                  (weights_sha256, quantization, foa_source).
  - Entry 104 G.2: Video-based dataset (num_frames >= 2) with RetinaTemporalDiff +
    VisionFoaLoop motion bbox for non-COCO; manual bbox reported as reference-only.
  - Entry 104 G.3: Explicit P4 weight SHA-256 and quantization ("int8" / "fp32")
    provenance (noting CoolPi runs INT8).
  - This script does not extract features. The P4 vectors and the FOA boxes of a real
    manifest come from the board path: C++ VisionFoaLoop and the INT8 network. The
    Python FOA model and INT8 rounding below serve the self-check only.
  - Entry 104 G.4: Records that DLPFC_W 1-2 s retention is a separate hypothesis
    out of scope of Experiment D.
  - Built-in --self-check runs real compute path for positive (PASS), negative
    (KILL), and invalid/incomplete (INVALID/INCOMPLETE) controls.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_SEEDS: Tuple[int, ...] = (
    0x7777777777777777,
    0x8888888888888888,
    0x9999999999999999,
)

# Decisive 72/16 and reference-only 256/24 SDR geometries.
DECISIVE_SDR_DIM = 72
DECISIVE_SDR_K = 16
REF_SDR_DIM = 256
REF_SDR_K = 24

# Analytical random-overlap baselines (Entry 104 Section G.1).
RANDOM_JACCARD_72_16 = 0.128
RANDOM_COSINE_72_16 = 0.222
RANDOM_JACCARD_256_24 = 0.050
RANDOM_COSINE_256_24 = 0.094

# Pre-registered thresholds for decisive 72/16 mode (Entry 104 G.1 + Z22).
PASS_TOP1_MIN = 0.75
PASS_SDR_GAP_MIN = 0.34
PASS_JACCARD_SAME_MIN = 0.54
PASS_JACCARD_DIFF_MAX = 0.22
PASS_SHIFT_DROP_MAX = 0.10
PASS_INTRA_PAIR_MIN = 0.70
PASS_INTRA_PAIR_CI_LOW_MIN = 0.50
PASS_NON_COCO_FOA_MIN = 0.65

KILL_TOP1_MAX = 0.40
KILL_SDR_GAP_MAX = 0.20
KILL_INTRA_PAIR_MAX = 0.55

MAX_SHUFFLED_LABEL_TOP1 = 0.10
MAX_BG_NULL_FRACTION = 0.10

# Dataset coverage minimums (Z22 + V2).
MIN_TOTAL_OBJECTS = 20
MIN_COCO_OBJECTS = 12
MIN_INTRA_PAIRS = 4
MIN_NON_COCO_OBJECTS = 4
MIN_CLIPS_PER_OBJECT = 8
MIN_INTRA_PAIR_EVAL_PROBES = 40
MIN_INTRA_PAIR_EVAL_PER_MEMBER = 15

# Scene feature vector constants matching include/vision/scene_feature_vector.hpp.
SCENE_DIM = 256
SCENE_V0_CLASS_BINS = 64
SCENE_V1_CLASS_BINS = 80
SCENE_GRID_AXIS = 8
SCENE_GRID_BINS = 64
SCENE_TRACK_FEATURES = 8

WILSON_Z_95 = 1.959963984540054

# A channel that hardly changes on the train split must not dominate the code after z-scoring.
REL_STD_FLOOR = 0.05
MIN_STD = 1e-6

SHUFFLED_LABEL_REPEATS = 10

# Background of the synthetic P4 map. The box of the FOA loop is wider than the object, so clutter gets into the pool.
SYNTHETIC_CLUTTER_STD = 0.15

FOA_SOURCE_CPP = "cpp_vision_foa_loop"
FOA_SOURCE_SELF_CHECK = "self_check_python_model"
KNOWN_GROUPS = ("coco", "intra_pair", "non_coco")
KNOWN_SPLITS = ("train", "eval")
KNOWN_VIEWS = ("center", "corner", "scale_05", "scale_15")
VECTOR_FIELDS = ("p4_vec_foa", "p4_vec_manual", "p4_vec_bg", "p4p5_vec_foa", "osnet_vec")


class ManifestError(ValueError):
    """The manifest cannot be scored at all."""


def popcount(mask: int) -> int:
    """Number of set bits (int.bit_count() needs Python 3.10, the board has 3.9)."""
    return bin(mask).count("1")


class SplitMix64:
    """Deterministic 64-bit PRNG matching C++ SplitMix64."""

    def __init__(self, seed: int) -> None:
        self._state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return z ^ (z >> 31)

    def next_unit_signed(self) -> float:
        # Uniform in [-1.0, 1.0].
        u = (self.next_u64() >> 11) * (1.0 / float(1 << 53))
        return (2.0 * u) - 1.0


@dataclass(frozen=True)
class BBox:
    """Normalized [0, 1] bounding box (x_min, y_min, width, height)."""

    x: float
    y: float
    w: float
    h: float

    def clamp(self) -> "BBox":
        x = min(max(self.x, 0.0), 1.0)
        y = min(max(self.y, 0.0), 1.0)
        w = min(max(self.w, 1e-4), 1.0 - x)
        h = min(max(self.h, 1e-4), 1.0 - y)
        return BBox(x=x, y=y, w=w, h=h)

    @property
    def cx(self) -> float:
        return self.x + (0.5 * self.w)

    @property
    def cy(self) -> float:
        return self.y + (0.5 * self.h)


@dataclass
class FoaLoopResult:
    """Output of motion-driven VisionFoaLoop tracking over a video clip."""

    bbox: BBox
    fallback_full: bool
    saccade_count: int
    mean_luma: float
    peak_motion: float


def run_vision_foa_loop_on_frames(
    frames: Sequence[Sequence[Sequence[float]]],
    min_scale: float = 0.25,
    max_scale: float = 1.0,
    dark_luma_min: float = 0.05,
    hysteresis_enter: float = 0.06,
    max_slew_per_step: float = 0.35,
) -> FoaLoopResult:
    """Simplified model of a motion-driven FOA loop, for the self-check only.

    It is NOT a port of light_ai/src/vision/vision_foa_loop.cpp: a real manifest must
    carry boxes of the C++ loop (foa_source = "cpp_vision_foa_loop"). The model:
      - Requires >= 2 frames (motion-driven, Entry 104 G.2).
      - Falls back to full frame on dark frames or zero motion.
      - Applies hysteresis and slew-rate clamping to active FOA pose.
    """
    if len(frames) < 2:
        raise ValueError("VisionFoaLoop requires video clip with num_frames >= 2")
    height = len(frames[0])
    width = len(frames[0][0]) if height > 0 else 0
    if height <= 0 or width <= 0:
        raise ValueError("Empty video frame geometry")

    active_cx = 0.5
    active_cy = 0.5
    active_scale = max_scale
    saccades = 0
    peak_motion = 0.0
    luma_sum = 0.0
    luma_count = 0
    last_valid_bbox: Optional[BBox] = None

    for idx in range(1, len(frames)):
        prev_f = frames[idx - 1]
        curr_f = frames[idx]
        frame_luma = 0.0
        motion_sum = 0.0
        wx_sum = 0.0
        wy_sum = 0.0
        active_xs: List[int] = []
        active_ys: List[int] = []
        frame_peak = 0.0

        for r in range(height):
            row_prev = prev_f[r]
            row_curr = curr_f[r]
            for c in range(width):
                val = float(row_curr[c])
                frame_luma += val
                diff = abs(val - float(row_prev[c]))
                if diff > frame_peak:
                    frame_peak = diff
                if diff >= 0.08:
                    motion_sum += diff
                    wx_sum += diff * ((c + 0.5) / float(width))
                    wy_sum += diff * ((r + 0.5) / float(height))
                    active_xs.append(c)
                    active_ys.append(r)

        mean_f_luma = frame_luma / float(height * width)
        luma_sum += mean_f_luma
        luma_count += 1
        if frame_peak > peak_motion:
            peak_motion = frame_peak

        if mean_f_luma < dark_luma_min or motion_sum <= 1e-6 or not active_xs:
            continue

        tgt_cx = wx_sum / motion_sum
        tgt_cy = wy_sum / motion_sum
        bx0 = min(active_xs) / float(width)
        bx1 = (max(active_xs) + 1) / float(width)
        by0 = min(active_ys) / float(height)
        by1 = (max(active_ys) + 1) / float(height)
        tgt_scale = min(max(max(bx1 - bx0, by1 - by0) * 1.2, min_scale), max_scale)

        dist = math.hypot(tgt_cx - active_cx, tgt_cy - active_cy)
        if dist >= hysteresis_enter:
            saccades += 1
            step_ratio = min(1.0, max_slew_per_step / max(dist, 1e-6))
            active_cx += (tgt_cx - active_cx) * step_ratio
            active_cy += (tgt_cy - active_cy) * step_ratio
            active_scale += (tgt_scale - active_scale) * 0.6

        half = 0.5 * active_scale
        last_valid_bbox = BBox(
            x=active_cx - half,
            y=active_cy - half,
            w=active_scale,
            h=active_scale,
        ).clamp()

    mean_luma = luma_sum / float(max(luma_count, 1))
    if last_valid_bbox is None:
        return FoaLoopResult(
            bbox=BBox(0.0, 0.0, 1.0, 1.0),
            fallback_full=True,
            saccade_count=saccades,
            mean_luma=mean_luma,
            peak_motion=peak_motion,
        )
    return FoaLoopResult(
        bbox=last_valid_bbox,
        fallback_full=False,
        saccade_count=saccades,
        mean_luma=mean_luma,
        peak_motion=peak_motion,
    )


def l2_normalize(vec: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(float(v) * float(v) for v in vec))
    if norm <= 1e-12:
        return [0.0] * len(vec)
    inv = 1.0 / norm
    return [float(v) * inv for v in vec]


def quantize_int8_symmetric(vec: Sequence[float]) -> List[float]:
    """Symmetric INT8 rounding of a pooled vector (the board quantizes the whole P4 map before pooling)."""
    if not vec:
        return []
    max_abs = max(abs(float(v)) for v in vec)
    if max_abs <= 1e-12:
        return [0.0] * len(vec)
    scale = max_abs / 127.0
    inv_scale = 127.0 / max_abs
    return [max(-127, min(127, int(round(float(v) * inv_scale)))) * scale for v in vec]


def roi_avg_pool_l2(
    feature_map: Sequence[Sequence[Sequence[float]]],
    bbox: BBox,
    quantization: str = "int8",
) -> List[float]:
    """Zero-coord RoI-AvgPool + L2 norm over a [C][H][W] spatial feature map."""
    channels = len(feature_map)
    if channels == 0:
        raise ValueError("Empty feature map")
    hf = len(feature_map[0])
    wf = len(feature_map[0][0]) if hf > 0 else 0
    if hf <= 0 or wf <= 0:
        raise ValueError("Invalid spatial feature map dimensions")

    b = bbox.clamp()
    r0 = min(hf - 1, max(0, int(math.floor(b.y * hf))))
    r1 = min(hf, max(r0 + 1, int(math.ceil((b.y + b.h) * hf))))
    c0 = min(wf - 1, max(0, int(math.floor(b.x * wf))))
    c1 = min(wf, max(c0 + 1, int(math.ceil((b.x + b.w) * wf))))
    area = float((r1 - r0) * (c1 - c0))

    pooled = [0.0] * channels
    for ch in range(channels):
        acc = 0.0
        plane = feature_map[ch]
        for r in range(r0, r1):
            row = plane[r]
            for c in range(c0, c1):
                acc += float(row[c])
        pooled[ch] = acc / area

    if quantization == "int8":
        pooled = quantize_int8_symmetric(pooled)
    return l2_normalize(pooled)


def build_scene_feature_vector(
    detections: Sequence[Dict[str, Any]],
    tracks: Sequence[Dict[str, Any]],
    v0_collision_mode: bool = False,
) -> List[float]:
    """Build 256-dim scene vector matching scene_feature_vector.hpp (v1) or legacy cls%64 (v0).

    Tracks are the confirmed ones only, in frame units: cx, cy, bw, bh, vx, vy, and n_pts (trajectory points).
    """
    out = [0.0] * SCENE_DIM
    cls_bins = SCENE_V0_CLASS_BINS if v0_collision_mode else SCENE_V1_CLASS_BINS
    grid_offset = cls_bins
    track_offset = grid_offset + SCENE_GRID_BINS
    track_slots = (SCENE_DIM - track_offset) // SCENE_TRACK_FEATURES

    for det in detections:
        conf = min(max(float(det.get("conf", 0.0)), 0.0), 1.0)
        if conf <= 0.0:
            continue
        cls_id = int(det.get("cls", -1))
        if cls_id >= 0:
            if v0_collision_mode:
                out[cls_id % SCENE_V0_CLASS_BINS] += conf
            elif cls_id < SCENE_V1_CLASS_BINS:
                out[cls_id] += conf
        cx = min(max(float(det.get("cx", 0.5)), 0.0), 1.0)
        cy = min(max(float(det.get("cy", 0.5)), 0.0), 1.0)
        gx = min(SCENE_GRID_AXIS - 1, int(cx * SCENE_GRID_AXIS))
        gy = min(SCENE_GRID_AXIS - 1, int(cy * SCENE_GRID_AXIS))
        out[grid_offset + (gy * SCENE_GRID_AXIS) + gx] += conf

    for slot_idx, tr in enumerate(tracks[:track_slots]):
        base = track_offset + (slot_idx * SCENE_TRACK_FEATURES)
        out[base + 0] = min(max(float(tr.get("cx", 0.0)), 0.0), 1.0)
        out[base + 1] = min(max(float(tr.get("cy", 0.0)), 0.0), 1.0)
        out[base + 2] = min(max(float(tr.get("bw", 0.0)), 0.0), 1.0)
        out[base + 3] = min(max(float(tr.get("bh", 0.0)), 0.0), 1.0)
        out[base + 4] = max(-2.0, min(2.0, float(tr.get("vx", 0.0))))
        out[base + 5] = max(-2.0, min(2.0, float(tr.get("vy", 0.0))))
        out[base + 6] = 1.0
        out[base + 7] = min(max(float(tr.get("n_pts", 0)) * 0.05, 0.0), 1.0)

    return l2_normalize(out)


def fit_train_zscore(vectors: Sequence[Sequence[float]]) -> Tuple[List[float], List[float]]:
    """Fit per-channel mean/std strictly on train split (zero eval leakage)."""
    if not vectors:
        return [], []
    dim = len(vectors[0])
    n = float(len(vectors))
    means = [0.0] * dim
    for v in vectors:
        for j in range(dim):
            means[j] += float(v[j])
    means = [m / n for m in means]

    stds = [0.0] * dim
    for v in vectors:
        for j in range(dim):
            d = float(v[j]) - means[j]
            stds[j] += d * d
    raw = [math.sqrt(s / n) for s in stds]
    active_stds = [s for s in raw if s > MIN_STD]
    median_std = statistics.median(active_stds) if active_stds else 0.0
    floor = max(MIN_STD, REL_STD_FLOOR * median_std)
    return means, [max(s, floor) for s in raw]


def apply_zscore(vec: Sequence[float], means: Sequence[float], stds: Sequence[float]) -> List[float]:
    return [(float(vec[j]) - means[j]) / stds[j] for j in range(len(vec))]


def build_projection_matrix(in_dim: int, sdr_dim: int, seed: int) -> List[List[float]]:
    rng = SplitMix64(seed)
    scale = 1.0 / math.sqrt(float(max(in_dim, 1)))
    mat: List[List[float]] = []
    for _ in range(sdr_dim):
        row = [rng.next_unit_signed() * scale for _ in range(in_dim)]
        mat.append(row)
    return mat


def encode_binary_sdr(vec: Sequence[float], proj_w: Sequence[Sequence[float]], k_active: int) -> int:
    """Project vector into binary SDR bitmask with exact popcount == k_active."""
    scores: List[Tuple[float, int]] = []
    for idx, row in enumerate(proj_w):
        dot = sum(row[j] * vec[j] for j in range(len(vec)))
        scores.append((dot, idx))
    # Deterministic tie-break by smaller index.
    scores.sort(key=lambda item: (-item[0], item[1]))
    mask = 0
    for _, idx in scores[:k_active]:
        mask |= 1 << idx
    return mask


def jaccard_bitmask(a: int, b: int) -> float:
    union = popcount(a | b)
    if union == 0:
        return 0.0
    return float(popcount(a & b)) / float(union)


def bitmask_to_unit_vec(mask: int, dim: int) -> List[float]:
    pop = popcount(mask)
    if pop == 0:
        return [0.0] * dim
    inv = 1.0 / math.sqrt(float(pop))
    return [inv if ((mask >> i) & 1) else 0.0 for i in range(dim)]


def wilson_ci_95(successes: int, total: int) -> Tuple[float, float]:
    """95% Wilson score interval strictly over actual independent probe count N."""
    if total <= 0:
        return 0.0, 0.0
    p = float(successes) / float(total)
    z = WILSON_Z_95
    z2 = z * z
    denom = 1.0 + (z2 / float(total))
    center = (p + (z2 / (2.0 * float(total)))) / denom
    half = (z / denom) * math.sqrt(((p * (1.0 - p)) / float(total)) + (z2 / (4.0 * float(total) * float(total))))
    return max(0.0, center - half), min(1.0, center + half)


@dataclass
class SampleRecord:
    """Single video-clip sample in Experiment D manifest."""

    sample_id: str
    object_id: str
    group: str  # "coco", "intra_pair", "non_coco"
    split: str  # "train", "eval"
    clip_id: str
    session_id: str
    num_frames: int
    fps: float
    pair_id: Optional[str] = None
    view_tag: str = "center"  # "center", "corner", "scale_05", "scale_15"
    coco_cls: int = -1
    detections: List[Dict[str, Any]] = field(default_factory=list)
    tracks: List[Dict[str, Any]] = field(default_factory=list)
    foa_bbox: Optional[BBox] = None
    manual_bbox: Optional[BBox] = None
    bg_random_bbox: Optional[BBox] = None
    p4_vec_foa: Optional[List[float]] = None
    p4_vec_manual: Optional[List[float]] = None
    p4_vec_bg: Optional[List[float]] = None
    p4p5_vec_foa: Optional[List[float]] = None
    osnet_vec: Optional[List[float]] = None
    foa_fallback_full: Optional[bool] = None  # None: the manifest does not say


@dataclass
class ProvenanceMeta:
    """Entry 104 G.3 provenance metadata for P4/P4+P5 weights and quantization."""

    weights_path: str = ""
    weights_sha256: str = ""
    quantization: str = ""  # "int8" or "fp32"
    feature_layer: str = "P4"
    foa_source: str = ""  # FOA_SOURCE_CPP in a real manifest
    manifest_sha256: str = ""


def _parse_bbox(raw: Any) -> Optional[BBox]:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return BBox(float(raw["x"]), float(raw["y"]), float(raw["w"]), float(raw["h"])).clamp()
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        return BBox(float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])).clamp()
    raise ValueError(f"Unsupported bbox format: {raw!r}")


def _require_str(mapping: Dict[str, Any], key: str, default: Optional[str] = None) -> str:
    if key not in mapping:
        if default is not None:
            return default
        raise ManifestError(f"missing required string field {key!r}")
    val = mapping[key]
    if not isinstance(val, str):
        raise ManifestError(f"field {key!r} must be a string, got {type(val).__name__}")
    return val


def load_manifest(path: Path) -> Tuple[List[SampleRecord], ProvenanceMeta]:
    raw_bytes = path.read_bytes()
    manifest_sha = hashlib.sha256(raw_bytes).hexdigest()
    payload = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ManifestError(f"manifest root must be a JSON object, got {type(payload).__name__}")
    meta_raw = payload.get("_meta", {})
    if not isinstance(meta_raw, dict):
        raise ManifestError(f"_meta must be a JSON object, got {type(meta_raw).__name__}")
    samples_raw = payload.get("samples", [])
    if not isinstance(samples_raw, list):
        raise ManifestError(f"samples must be a JSON array, got {type(samples_raw).__name__}")
    meta = ProvenanceMeta(
        weights_path=_require_str(meta_raw, "weights_path", ""),
        weights_sha256=_require_str(meta_raw, "weights_sha256", ""),
        quantization=_require_str(meta_raw, "quantization", ""),
        feature_layer=_require_str(meta_raw, "feature_layer", "P4"),
        foa_source=_require_str(meta_raw, "foa_source", ""),
        manifest_sha256=manifest_sha,
    )
    records: List[SampleRecord] = []
    for idx, item in enumerate(samples_raw):
        if not isinstance(item, dict):
            raise ManifestError(f"samples[{idx}] must be a JSON object, got {type(item).__name__}")
        clip_id = _require_str(item, "clip_id")
        pair_raw = item.get("pair_id")
        if pair_raw is not None and not isinstance(pair_raw, str):
            raise ManifestError(f"samples[{idx}].pair_id must be a string or null")
        num_frames_raw = item.get("num_frames", 0)
        if isinstance(num_frames_raw, bool):
            raise ManifestError(f"samples[{idx}].num_frames must be an integer")
        fps_raw = item.get("fps", 0.0)
        if isinstance(fps_raw, bool):
            raise ManifestError(f"samples[{idx}].fps must be a number")
        coco_cls_raw = item.get("coco_cls", -1)
        if isinstance(coco_cls_raw, bool):
            raise ManifestError(f"samples[{idx}].coco_cls must be an integer")
        records.append(
            SampleRecord(
                sample_id=_require_str(item, "sample_id"),
                object_id=_require_str(item, "object_id"),
                group=_require_str(item, "group"),
                split=_require_str(item, "split"),
                clip_id=clip_id,
                session_id=_require_str(item, "session_id", clip_id),
                num_frames=int(num_frames_raw),
                fps=float(fps_raw),
                pair_id=pair_raw,
                view_tag=_require_str(item, "view_tag", "center"),
                coco_cls=int(coco_cls_raw),
                detections=list(item.get("detections", [])),
                tracks=list(item.get("tracks", [])),
                foa_bbox=_parse_bbox(item.get("foa_bbox")),
                manual_bbox=_parse_bbox(item.get("manual_bbox")),
                bg_random_bbox=_parse_bbox(item.get("bg_random_bbox")),
                p4_vec_foa=item.get("p4_vec_foa"),
                p4_vec_manual=item.get("p4_vec_manual"),
                p4_vec_bg=item.get("p4_vec_bg"),
                p4p5_vec_foa=item.get("p4p5_vec_foa"),
                osnet_vec=item.get("osnet_vec"),
                foa_fallback_full=item.get("foa_fallback_full"),
            )
        )
    return records, meta


def validate_samples(samples: Sequence[SampleRecord]) -> None:
    """Reject a manifest whose numbers would mean nothing: raise ManifestError."""
    seen_ids: set = set()
    object_role: Dict[str, Tuple[str, Optional[str]]] = {}
    dims: Dict[str, int] = {}
    for s in samples:
        if s.sample_id in seen_ids:
            raise ManifestError(f"repeated sample_id {s.sample_id!r}")
        seen_ids.add(s.sample_id)
        for name, value, known in (
            ("group", s.group, KNOWN_GROUPS),
            ("split", s.split, KNOWN_SPLITS),
            ("view_tag", s.view_tag, KNOWN_VIEWS),
        ):
            if value not in known:
                raise ManifestError(f"{s.sample_id}: unknown {name} {value!r}")
        if (s.group == "intra_pair") != bool(s.pair_id):
            raise ManifestError(f"{s.sample_id}: pair_id belongs to group intra_pair, and only to it")
        role = (s.group, s.pair_id)
        if object_role.setdefault(s.object_id, role) != role:
            raise ManifestError(f"object {s.object_id!r} has more than one group or pair")
        if s.foa_fallback_full is not None and not isinstance(s.foa_fallback_full, bool):
            raise ManifestError(f"{s.sample_id}: foa_fallback_full must be true or false")
        for name in VECTOR_FIELDS:
            vec = getattr(s, name)
            if vec is None:
                continue
            if not isinstance(vec, (list, tuple)) or not vec or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vec
            ):
                raise ManifestError(f"{s.sample_id}: {name} is empty or not finite")
            if not any(vec):
                raise ManifestError(f"{s.sample_id}: {name} is all zero")
            # One extractor, one size: p4_vec_* must agree with each other too.
            key = "p4_vec" if name.startswith("p4_vec") else name
            if dims.setdefault(key, len(vec)) != len(vec):
                raise ManifestError(f"{s.sample_id}: {name} has {len(vec)} values, others have {dims[key]}")


def verify_dataset_and_validity(
    samples: Sequence[SampleRecord],
    meta: ProvenanceMeta,
    require_p4_provenance: bool,
    require_cpp_foa: bool,
) -> Tuple[List[str], List[str]]:
    """Return (invalid_reasons, incomplete_reasons)."""
    invalid: List[str] = []
    incomplete: List[str] = []

    train_clips = {s.clip_id for s in samples if s.split == "train"}
    eval_clips = {s.clip_id for s in samples if s.split == "eval"}
    overlap_clips = sorted(train_clips & eval_clips)
    if overlap_clips:
        invalid.append(f"train/eval clip_id leakage: {overlap_clips[:5]}")

    train_sessions = {(s.object_id, s.session_id) for s in samples if s.split == "train"}
    eval_sessions = {(s.object_id, s.session_id) for s in samples if s.split == "eval"}
    overlap_sessions = sorted(train_sessions & eval_sessions)
    if overlap_sessions:
        invalid.append(f"train/eval session_id leakage: {overlap_sessions[:5]}")

    # Entry 104 G.2: VisionFoaLoop requires video clips (num_frames >= 2).
    bad_video = [s.sample_id for s in samples if s.group == "non_coco" and (s.num_frames < 2 or s.fps <= 0.0)]
    if bad_video:
        invalid.append(f"non-COCO samples must be multi-frame video (num_frames>=2, fps>0): {bad_video[:5]}")

    # Entry 104 G.3: P4 provenance check.
    if require_p4_provenance:
        if re.fullmatch(r"[0-9a-fA-F]{64}", meta.weights_sha256) is None:
            incomplete.append("missing or malformed _meta.weights_sha256 (64 hex digits) for P4/P4+P5 weights")
        if meta.quantization not in ("int8", "fp32"):
            incomplete.append(f"invalid or missing _meta.quantization ({meta.quantization!r}; expected 'int8' or 'fp32')")

    # Entry 102 V3: the decisive box of a non-COCO object is the one of the real VisionFoaLoop.
    if require_cpp_foa:
        if meta.foa_source not in (FOA_SOURCE_CPP, FOA_SOURCE_SELF_CHECK):
            incomplete.append(f"_meta.foa_source must be {FOA_SOURCE_CPP!r}, got {meta.foa_source!r}")
        no_foa = [
            s.sample_id for s in samples
            if s.group == "non_coco" and (s.foa_bbox is None or s.foa_fallback_full is None)
        ]
        if no_foa:
            incomplete.append(f"non-COCO samples without foa_bbox or foa_fallback_full: {no_foa[:5]}")
        eval_samples = [s for s in samples if s.split == "eval"]
        no_bg = [s.sample_id for s in eval_samples if s.p4_vec_bg is None]
        total_eval = len(eval_samples)
        if total_eval > 0 and (len(no_bg) / float(total_eval)) > MAX_BG_NULL_FRACTION:
            pct = (len(no_bg) * 100.0) / float(total_eval)
            incomplete.append(
                f"eval samples without p4_vec_bg exceed {MAX_BG_NULL_FRACTION * 100.0:.0f}% "
                f"({len(no_bg)}/{total_eval} = {pct:.1f}%): {no_bg[:5]}"
            )

    objects_by_group: Dict[str, set] = {"coco": set(), "intra_pair": set(), "non_coco": set()}
    clips_per_obj: Dict[str, set] = {}
    intra_pair_eval_clips: Dict[str, set] = {}
    intra_pair_eval_sessions: Dict[str, set] = {}
    intra_pair_member_eval_sessions: Dict[str, Dict[str, set]] = {}

    for s in samples:
        if s.group in objects_by_group:
            objects_by_group[s.group].add(s.object_id)
        clips_per_obj.setdefault(s.object_id, set()).add(s.clip_id)
        if s.group == "intra_pair" and s.pair_id and s.split == "eval":
            intra_pair_eval_clips.setdefault(s.pair_id, set()).add(s.clip_id)
            intra_pair_eval_sessions.setdefault(s.pair_id, set()).add((s.object_id, s.session_id))
            intra_pair_member_eval_sessions.setdefault(s.pair_id, {}).setdefault(s.object_id, set()).add(s.session_id)

    total_objs = sum(len(v) for v in objects_by_group.values())
    if total_objs < MIN_TOTAL_OBJECTS:
        incomplete.append(f"total objects {total_objs} < {MIN_TOTAL_OBJECTS}")
    if len(objects_by_group["coco"]) < MIN_COCO_OBJECTS:
        incomplete.append(f"COCO objects {len(objects_by_group['coco'])} < {MIN_COCO_OBJECTS}")
    if len(objects_by_group["non_coco"]) < MIN_NON_COCO_OBJECTS:
        incomplete.append(f"non-COCO objects {len(objects_by_group['non_coco'])} < {MIN_NON_COCO_OBJECTS}")
    if len(intra_pair_eval_sessions) < MIN_INTRA_PAIRS:
        incomplete.append(f"intra-class pairs {len(intra_pair_eval_sessions)} < {MIN_INTRA_PAIRS}")
    for pair_id in sorted(intra_pair_eval_sessions):
        n_indep = min(len(intra_pair_eval_clips[pair_id]), len(intra_pair_eval_sessions[pair_id]))
        if n_indep < MIN_INTRA_PAIR_EVAL_PROBES:
            incomplete.append(
                f"intra-class pair {pair_id!r} independent eval probes {n_indep} < {MIN_INTRA_PAIR_EVAL_PROBES}"
            )
        for oid, sess_set in sorted(intra_pair_member_eval_sessions[pair_id].items()):
            if len(sess_set) < MIN_INTRA_PAIR_EVAL_PER_MEMBER:
                incomplete.append(
                    f"intra-class pair {pair_id!r} member {oid!r} eval sessions "
                    f"{len(sess_set)} < {MIN_INTRA_PAIR_EVAL_PER_MEMBER}"
                )
    pair_members: Dict[str, set] = {}
    seen_parts: Dict[str, set] = {}
    coco_classes = {s.coco_cls for s in samples if s.group == "coco"}
    for s in samples:
        if s.pair_id:
            pair_members.setdefault(s.pair_id, set()).add(s.object_id)
        parts = seen_parts.setdefault(s.object_id, set())
        parts.add("train" if s.split == "train" else f"eval {s.view_tag}")
    for pair_id, members in sorted(pair_members.items()):
        if len(members) != 2:
            incomplete.append(f"intra-class pair {pair_id!r} has {len(members)} objects, not 2")
    for need in ("train", "eval center", "eval corner"):
        lacking = [oid for oid, parts in sorted(seen_parts.items()) if need not in parts]
        if lacking:
            incomplete.append(f"objects without {need} samples: {lacking[:5]}")
    if any(c < 0 or c >= SCENE_V1_CLASS_BINS for c in coco_classes):
        incomplete.append("COCO samples without a valid coco_cls")
    if len({c % SCENE_V0_CLASS_BINS for c in coco_classes}) == len(coco_classes):
        incomplete.append("no COCO objects whose classes collide modulo 64")
    low_clip_objs = [oid for oid, cset in sorted(clips_per_obj.items()) if len(cset) < MIN_CLIPS_PER_OBJECT]
    if low_clip_objs:
        incomplete.append(f"objects with < {MIN_CLIPS_PER_OBJECT} independent clips: {low_clip_objs[:5]}")

    return invalid, incomplete


def _extract_feature(sample: SampleRecord, encoder_name: str, bbox_mode: str = "foa") -> Optional[List[float]]:
    if encoder_name == "scene_vec_v0":
        return build_scene_feature_vector(sample.detections, sample.tracks, v0_collision_mode=True)
    if encoder_name == "scene_vec_v1":
        return build_scene_feature_vector(sample.detections, sample.tracks, v0_collision_mode=False)
    if encoder_name == "ventral_roi_p4":
        if bbox_mode == "manual":
            return l2_normalize(sample.p4_vec_manual) if sample.p4_vec_manual is not None else None
        if bbox_mode == "bg":
            return l2_normalize(sample.p4_vec_bg) if sample.p4_vec_bg is not None else None
        return l2_normalize(sample.p4_vec_foa) if sample.p4_vec_foa is not None else None
    if encoder_name == "ventral_roi_p4p5":
        return l2_normalize(sample.p4p5_vec_foa) if sample.p4p5_vec_foa is not None else None
    if encoder_name == "osnet_x1_0":
        return l2_normalize(sample.osnet_vec) if sample.osnet_vec is not None else None
    raise ValueError(f"Unknown encoder: {encoder_name}")


def _score_single_seed(
    train_samples: Sequence[SampleRecord],
    eval_samples: Sequence[SampleRecord],
    train_vecs: Sequence[Sequence[float]],
    eval_vecs: Sequence[Sequence[float]],
    bg_eval_vecs: Sequence[Optional[Sequence[float]]],
    sdr_dim: int,
    sdr_k: int,
    seed: int,
    use_foa: bool,
) -> Dict[str, Any]:
    means, stds = fit_train_zscore(train_vecs)
    in_dim = len(train_vecs[0])
    proj_w = build_projection_matrix(in_dim, sdr_dim, seed)

    train_sdrs = [encode_binary_sdr(apply_zscore(v, means, stds), proj_w, sdr_k) for v in train_vecs]
    eval_sdrs = [encode_binary_sdr(apply_zscore(v, means, stds), proj_w, sdr_k) for v in eval_vecs]

    # Build unified L2-cosine centroids over binary SDR vectors (same space as Jaccard).
    def build_centroids(labels: Sequence[str]) -> Dict[str, List[float]]:
        sums: Dict[str, List[float]] = {}
        for sdr_mask, label in zip(train_sdrs, labels):
            uvec = bitmask_to_unit_vec(sdr_mask, sdr_dim)
            if label not in sums:
                sums[label] = list(uvec)
            else:
                acc = sums[label]
                for i in range(sdr_dim):
                    acc[i] += uvec[i]
        return {k: l2_normalize(v) for k, v in sums.items()}

    unit = 1.0 / math.sqrt(float(sdr_k))

    def predict_label(sdr_mask: int, centroids: Dict[str, List[float]], allowed: Optional[Sequence[str]] = None) -> str:
        bits = [i for i in range(sdr_dim) if (sdr_mask >> i) & 1]
        best_label = ""
        best_score = -2.0
        for label in allowed if allowed is not None else sorted(centroids):
            cvec = centroids[label]
            score = unit * sum(cvec[i] for i in bits)
            if score > best_score:
                best_score = score
                best_label = label
        return best_label

    true_train_labels = [s.object_id for s in train_samples]
    centroids = build_centroids(true_train_labels)

    # Shuffled-label control: labels are shuffled between recordings. Renaming whole objects would leave the clusters
    # intact and test nothing, and two objects that keep their names would already look like a leak.
    shuf_rng = random.Random(seed ^ 0xA5A5A5A5)
    shuf_total = 0
    for _ in range(SHUFFLED_LABEL_REPEATS):
        shuffled_labels = list(true_train_labels)
        shuf_rng.shuffle(shuffled_labels)
        shuf_centroids = build_centroids(shuffled_labels)
        shuf_total += sum(
            1 for sample, mask in zip(eval_samples, eval_sdrs) if predict_label(mask, shuf_centroids) == sample.object_id
        )
    shuf_hits = int(math.ceil(shuf_total / float(SHUFFLED_LABEL_REPEATS)))

    top1_hits = 0
    center_hits = 0
    center_total = 0
    corner_hits = 0
    corner_total = 0
    non_coco_hits = 0
    non_coco_total = 0

    # Pairwise intra-class binary choice (restricted to the 2 members of pair_id).
    pair_members: Dict[str, List[str]] = {}
    for s in train_samples:
        if s.group == "intra_pair" and s.pair_id:
            pair_members.setdefault(s.pair_id, [])
            if s.object_id not in pair_members[s.pair_id]:
                pair_members[s.pair_id].append(s.object_id)

    intra_hits = 0
    intra_total = 0
    per_pair_stats: Dict[str, Tuple[int, int]] = {}

    for sample, sdr_mask in zip(eval_samples, eval_sdrs):
        pred = predict_label(sdr_mask, centroids)
        ok = 1 if pred == sample.object_id else 0
        top1_hits += ok

        if sample.view_tag == "center":
            center_total += 1
            center_hits += ok
        elif sample.view_tag == "corner":
            corner_total += 1
            corner_hits += ok

        if sample.group == "non_coco":
            non_coco_total += 1
            # No motion found, the box is the whole frame: the loop did not find the object.
            non_coco_hits += 0 if (use_foa and sample.foa_fallback_full) else ok

        if sample.group == "intra_pair" and sample.pair_id and len(pair_members.get(sample.pair_id, [])) >= 2:
            members = sorted(pair_members[sample.pair_id])
            pair_pred = predict_label(sdr_mask, centroids, allowed=members)
            p_ok = 1 if pair_pred == sample.object_id else 0
            intra_hits += p_ok
            intra_total += 1
            prev_h, prev_n = per_pair_stats.get(sample.pair_id, (0, 0))
            per_pair_stats[sample.pair_id] = (prev_h + p_ok, prev_n + 1)

    # Background random-bbox control.
    bg_hits = 0
    bg_total = 0
    for sample, bg_vec in zip(eval_samples, bg_eval_vecs):
        if bg_vec is None:
            continue
        bg_sdr = encode_binary_sdr(apply_zscore(bg_vec, means, stds), proj_w, sdr_k)
        bg_total += 1
        if predict_label(bg_sdr, centroids) == sample.object_id:
            bg_hits += 1

    # Jaccard same/diff strictly on held-out eval SDRs.
    same_vals: List[float] = []
    diff_vals: List[float] = []
    n_eval = len(eval_sdrs)
    for i in range(n_eval):
        mi = eval_sdrs[i]
        li = eval_samples[i].object_id
        for j in range(i + 1, n_eval):
            jac = jaccard_bitmask(mi, eval_sdrs[j])
            if li == eval_samples[j].object_id:
                same_vals.append(jac)
            else:
                diff_vals.append(jac)

    j_same = statistics.mean(same_vals) if same_vals else 0.0
    j_diff = statistics.mean(diff_vals) if diff_vals else 0.0
    sdr_gap = j_same - j_diff

    center_acc = (center_hits / float(center_total)) if center_total > 0 else 0.0
    corner_acc = (corner_hits / float(corner_total)) if corner_total > 0 else 0.0
    shift_drop = max(0.0, center_acc - corner_acc)

    return {
        "seed": f"0x{seed:016x}",
        "top1_hits": top1_hits,
        "eval_total": n_eval,
        "top1": top1_hits / float(max(n_eval, 1)),
        "shuffled_hits": shuf_hits,
        "shuffled_top1": shuf_total / float(max(n_eval * SHUFFLED_LABEL_REPEATS, 1)),
        "bg_hits": bg_hits,
        "bg_total": bg_total,
        "bg_top1": (bg_hits / float(bg_total)) if bg_total > 0 else None,
        "jaccard_same": j_same,
        "jaccard_diff": j_diff,
        "sdr_gap": sdr_gap,
        "center_acc": center_acc,
        "corner_acc": corner_acc,
        "shift_drop": shift_drop,
        "intra_hits": intra_hits,
        "intra_total": intra_total,
        "intra_acc": (intra_hits / float(intra_total)) if intra_total > 0 else 0.0,
        "per_pair_stats": per_pair_stats,
        "non_coco_hits": non_coco_hits,
        "non_coco_total": non_coco_total,
        "non_coco_acc": (non_coco_hits / float(non_coco_total)) if non_coco_total > 0 else 0.0,
    }


def evaluate_encoder_row(
    samples: Sequence[SampleRecord],
    meta: ProvenanceMeta,
    encoder_name: str,
    sdr_dim: int,
    sdr_k: int,
    seeds: Sequence[int],
    bbox_mode: str = "foa",
    decisive_row: bool = True,
) -> Dict[str, Any]:
    require_p4 = encoder_name in ("ventral_roi_p4", "ventral_roi_p4p5")
    use_foa = require_p4 and bbox_mode == "foa"
    invalid_reasons, incomplete_reasons = verify_dataset_and_validity(
        samples,
        meta,
        require_p4_provenance=require_p4,
        require_cpp_foa=use_foa,
    )

    train_samples = [s for s in samples if s.split == "train"]
    eval_samples = [s for s in samples if s.split == "eval"]

    train_vecs_opt = [_extract_feature(s, encoder_name, bbox_mode=bbox_mode) for s in train_samples]
    eval_vecs_opt = [_extract_feature(s, encoder_name, bbox_mode=bbox_mode) for s in eval_samples]
    bg_eval_vecs = [
        _extract_feature(s, encoder_name, bbox_mode="bg") if encoder_name == "ventral_roi_p4" and s.p4_vec_bg else None
        for s in eval_samples
    ]

    if not train_samples or not eval_samples or any(v is None for v in train_vecs_opt) or any(v is None for v in eval_vecs_opt):
        incomplete_reasons.append(f"missing features for encoder={encoder_name} bbox_mode={bbox_mode}")
        return {
            "row_id": f"{encoder_name}_{bbox_mode}_{sdr_dim}x{sdr_k}",
            "encoder": encoder_name,
            "bbox_mode": bbox_mode,
            "sdr_dim": sdr_dim,
            "sdr_k": sdr_k,
            "decisive_row": decisive_row,
            "reference_only": not decisive_row,
            "verdict": "INVALID" if invalid_reasons else "INCOMPLETE",
            "invalid_reasons": invalid_reasons,
            "incomplete_reasons": incomplete_reasons,
        }

    train_vecs: List[List[float]] = [v for v in train_vecs_opt if v is not None]
    eval_vecs: List[List[float]] = [v for v in eval_vecs_opt if v is not None]

    seed_results = [
        _score_single_seed(train_samples, eval_samples, train_vecs, eval_vecs, bg_eval_vecs, sdr_dim, sdr_k, seed, use_foa)
        for seed in seeds
    ]

    mean_top1 = statistics.mean(r["top1"] for r in seed_results)
    mean_shuf = statistics.mean(r["shuffled_top1"] for r in seed_results)
    mean_j_same = statistics.mean(r["jaccard_same"] for r in seed_results)
    mean_j_diff = statistics.mean(r["jaccard_diff"] for r in seed_results)
    mean_gap = statistics.mean(r["sdr_gap"] for r in seed_results)
    mean_shift_drop = statistics.mean(r["shift_drop"] for r in seed_results)
    mean_intra = statistics.mean(r["intra_acc"] for r in seed_results)
    mean_non_coco = statistics.mean(r["non_coco_acc"] for r in seed_results)

    # Wilson 95% CI strictly on actual independent held-out N (worst-seed hits, NEVER 3*N).
    n_eval = seed_results[0]["eval_total"]
    n_intra = seed_results[0]["intra_total"]
    worst_top1_hits = min(r["top1_hits"] for r in seed_results)
    worst_shuf_hits = max(r["shuffled_hits"] for r in seed_results)
    worst_intra_hits = min(r["intra_hits"] for r in seed_results)

    top1_ci_low, top1_ci_high = wilson_ci_95(worst_top1_hits, n_eval)
    shuf_ci_low, shuf_ci_high = wilson_ci_95(worst_shuf_hits, n_eval)
    intra_ci_low, intra_ci_high = wilson_ci_95(worst_intra_hits, n_intra)

    # Per-pair worst-seed Wilson CI on actual per-pair N.
    per_pair_ci: Dict[str, Dict[str, Any]] = {}
    weak_pairs: List[str] = []
    for pair_id in sorted(seed_results[0]["per_pair_stats"].keys()):
        pair_n = seed_results[0]["per_pair_stats"][pair_id][1]
        pair_worst_hits = min(r["per_pair_stats"][pair_id][0] for r in seed_results)
        pair_mean = statistics.mean(r["per_pair_stats"][pair_id][0] for r in seed_results) / float(max(pair_n, 1))
        p_lo, p_hi = wilson_ci_95(pair_worst_hits, pair_n)
        if pair_mean < PASS_INTRA_PAIR_MIN or p_lo <= PASS_INTRA_PAIR_CI_LOW_MIN:
            weak_pairs.append(pair_id)
        per_pair_ci[pair_id] = {
            "n_eval": pair_n,
            "mean_acc": round(pair_mean, 4),
            "worst_seed_acc": pair_worst_hits / float(max(pair_n, 1)),
            "wilson_95_low": round(p_lo, 4),
            "wilson_95_high": round(p_hi, 4),
        }

    # Background control: decisive ventral_roi_p4 must beat the same network looking at a random background box.
    bg_n = seed_results[0]["bg_total"]
    bg_ci_low, bg_ci_high = wilson_ci_95(max(r["bg_hits"] for r in seed_results), bg_n)
    beats_background = encoder_name != "ventral_roi_p4" or (bg_n > 0 and top1_ci_low > bg_ci_high)

    if max(r["shuffled_top1"] for r in seed_results) > MAX_SHUFFLED_LABEL_TOP1:
        invalid_reasons.append(f"shuffled-label Top-1 exceeded {MAX_SHUFFLED_LABEL_TOP1:.2f}")

    # Determine verdict (only decisive 72/16 rows can grant PASS; reference rows stay diagnostic).
    if invalid_reasons:
        verdict = "INVALID"
    elif incomplete_reasons:
        verdict = "INCOMPLETE"
    elif mean_top1 < KILL_TOP1_MAX or mean_gap < KILL_SDR_GAP_MAX or mean_intra < KILL_INTRA_PAIR_MAX:
        verdict = "KILL"
    elif (
        mean_top1 >= PASS_TOP1_MIN
        and top1_ci_low > shuf_ci_high
        and mean_gap >= PASS_SDR_GAP_MIN
        and mean_j_same >= PASS_JACCARD_SAME_MIN
        and mean_j_diff <= PASS_JACCARD_DIFF_MAX
        and mean_shift_drop <= PASS_SHIFT_DROP_MAX
        and n_intra > 0
        and not weak_pairs
        and mean_non_coco >= PASS_NON_COCO_FOA_MIN
        and beats_background
    ):
        verdict = "PASS" if decisive_row else "REFERENCE_PASS"
    else:
        verdict = "PARTIAL"

    quant_note = ""
    if require_p4 and meta.quantization == "fp32":
        quant_note = "x86 FP32 weights used; CoolPi runs INT8 -- verify INT8 parity before PR-SIGHT-03."

    return {
        "row_id": f"{encoder_name}_{bbox_mode}_{sdr_dim}x{sdr_k}",
        "encoder": encoder_name,
        "bbox_mode": bbox_mode,
        "sdr_dim": sdr_dim,
        "sdr_k": sdr_k,
        "decisive_row": decisive_row,
        "reference_only": not decisive_row,
        "verdict": verdict,
        "top1_mean": round(mean_top1, 4),
        "top1_wilson_95": [round(top1_ci_low, 4), round(top1_ci_high, 4)],
        "n_eval_independent": n_eval,
        "shuffled_top1_mean": round(mean_shuf, 4),
        "shuffled_wilson_95": [round(shuf_ci_low, 4), round(shuf_ci_high, 4)],
        "bg_random_top1_mean": (
            round(statistics.mean(r["bg_top1"] for r in seed_results if r["bg_top1"] is not None), 4)
            if seed_results[0]["bg_top1"] is not None
            else None
        ),
        "bg_random_wilson_95": [round(bg_ci_low, 4), round(bg_ci_high, 4)] if bg_n > 0 else None,
        "jaccard_same": round(mean_j_same, 4),
        "jaccard_diff": round(mean_j_diff, 4),
        "sdr_gap": round(mean_gap, 4),
        "shift_drop_center_to_corner": round(mean_shift_drop, 4),
        "intra_class_acc": round(mean_intra, 4),
        "intra_class_wilson_95": [round(intra_ci_low, 4), round(intra_ci_high, 4)],
        "intra_class_n_independent": n_intra,
        "per_pair_ci": per_pair_ci,
        "pairs_below_pass": weak_pairs,
        "non_coco_foa_acc": round(mean_non_coco, 4),
        "non_coco_foa_fallback_eval": (
            sum(1 for s in eval_samples if s.group == "non_coco" and s.foa_fallback_full) if use_foa else None
        ),
        "quantization": meta.quantization if require_p4 else "n/a",
        "quantization_note": quant_note,
        "invalid_reasons": invalid_reasons,
        "incomplete_reasons": incomplete_reasons,
        "seeds": [r["seed"] for r in seed_results],
    }


def run_benchmark(
    samples: Sequence[SampleRecord],
    meta: ProvenanceMeta,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    allow_self_check_foa: bool = False,
) -> Dict[str, Any]:
    if not allow_self_check_foa and meta.foa_source == FOA_SOURCE_SELF_CHECK:
        raise ManifestError("foa_source of the self-check is not allowed in a manifest")
    validate_samples(samples)
    rows: List[Dict[str, Any]] = []
    # Decisive 72/16 rows.
    for enc in ("scene_vec_v0", "scene_vec_v1", "ventral_roi_p4"):
        rows.append(
            evaluate_encoder_row(
                samples,
                meta,
                encoder_name=enc,
                sdr_dim=DECISIVE_SDR_DIM,
                sdr_k=DECISIVE_SDR_K,
                seeds=seeds,
                bbox_mode="foa",
                decisive_row=True,
            )
        )
    # Optional P4+P5 reference-only row if present (no same-network P4+P5 background control -> cannot grant PASS).
    if any(s.p4p5_vec_foa is not None for s in samples):
        rows.append(
            evaluate_encoder_row(
                samples,
                meta,
                encoder_name="ventral_roi_p4p5",
                sdr_dim=DECISIVE_SDR_DIM,
                sdr_k=DECISIVE_SDR_K,
                seeds=seeds,
                bbox_mode="foa",
                decisive_row=False,
            )
        )
    # Reference-only rows: manual bbox (Entry 102 V3) & 256/24 upper bound (Entry 102 V1).
    if any(s.p4_vec_manual is not None for s in samples):
        rows.append(
            evaluate_encoder_row(
                samples,
                meta,
                encoder_name="ventral_roi_p4",
                sdr_dim=DECISIVE_SDR_DIM,
                sdr_k=DECISIVE_SDR_K,
                seeds=seeds,
                bbox_mode="manual",
                decisive_row=False,
            )
        )
    rows.append(
        evaluate_encoder_row(
            samples,
            meta,
            encoder_name="ventral_roi_p4",
            sdr_dim=REF_SDR_DIM,
            sdr_k=REF_SDR_K,
            seeds=seeds,
            bbox_mode="foa",
            decisive_row=False,
        )
    )
    if any(s.osnet_vec is not None for s in samples):
        rows.append(
            evaluate_encoder_row(
                samples,
                meta,
                encoder_name="osnet_x1_0",
                sdr_dim=DECISIVE_SDR_DIM,
                sdr_k=DECISIVE_SDR_K,
                seeds=seeds,
                bbox_mode="foa",
                decisive_row=False,
            )
        )

    return {
        "experiment": "PR-SIGHT-00d",
        "decisive_sdr": {"dim": DECISIVE_SDR_DIM, "k": DECISIVE_SDR_K},
        "reference_sdr": {"dim": REF_SDR_DIM, "k": REF_SDR_K},
        "random_baselines": {
            "72_16": {"jaccard": RANDOM_JACCARD_72_16, "cosine": RANDOM_COSINE_72_16},
            "256_24": {"jaccard": RANDOM_JACCARD_256_24, "cosine": RANDOM_COSINE_256_24},
        },
        "thresholds_72_16": {
            "pass_top1_min": PASS_TOP1_MIN,
            "pass_sdr_gap_min": PASS_SDR_GAP_MIN,
            "pass_jaccard_same_min": PASS_JACCARD_SAME_MIN,
            "pass_jaccard_diff_max": PASS_JACCARD_DIFF_MAX,
            "pass_shift_drop_max": PASS_SHIFT_DROP_MAX,
            "pass_intra_pair_min": PASS_INTRA_PAIR_MIN,
            "pass_intra_pair_ci_low_min": PASS_INTRA_PAIR_CI_LOW_MIN,
            "pass_non_coco_foa_min": PASS_NON_COCO_FOA_MIN,
            "kill_top1_max": KILL_TOP1_MAX,
            "kill_sdr_gap_max": KILL_SDR_GAP_MAX,
            "kill_intra_pair_max": KILL_INTRA_PAIR_MAX,
            "max_shuffled_label_top1": MAX_SHUFFLED_LABEL_TOP1,
            "shuffled_label_repeats": SHUFFLED_LABEL_REPEATS,
            "rel_std_floor": REL_STD_FLOOR,
            "min_std": MIN_STD,
        },
        "provenance": {
            "manifest_sha256": meta.manifest_sha256,
            "weights_path": meta.weights_path,
            "weights_sha256": meta.weights_sha256,
            "quantization": meta.quantization,
            "feature_layer": meta.feature_layer,
            "foa_source": meta.foa_source,
        },
        "dlpfc_retention_note": (
            "DLPFC_W 1-2 s working-memory retention (Entry 104 G.4) is an open hypothesis "
            "requiring a separate small experiment before PR-SIGHT-05; out of scope of Experiment D."
        ),
        "rows": rows,
    }


def _make_synthetic_video(
    height: int,
    width: int,
    num_frames: int,
    start_rc: Tuple[int, int],
    vel_rc: Tuple[int, int],
    patch_r: int = 3,
) -> List[List[List[float]]]:
    frames: List[List[List[float]]] = []
    for t in range(num_frames):
        grid = [[0.15 for _ in range(width)] for _ in range(height)]
        cr = max(patch_r, min(height - 1 - patch_r, start_rc[0] + (t * vel_rc[0])))
        cc = max(patch_r, min(width - 1 - patch_r, start_rc[1] + (t * vel_rc[1])))
        for r in range(cr - patch_r, cr + patch_r + 1):
            for c in range(cc - patch_r, cc + patch_r + 1):
                grid[r][c] = 0.90
        frames.append(grid)
    return frames


def _make_synthetic_p4_map(
    proto: Sequence[float],
    bbox: BBox,
    rng: random.Random,
    noise_std: float,
    hf: int = 8,
    wf: int = 8,
) -> List[List[List[float]]]:
    ch_dim = len(proto)
    r0 = min(hf - 1, max(0, int(math.floor(bbox.y * hf))))
    r1 = min(hf, max(r0 + 1, int(math.ceil((bbox.y + bbox.h) * hf))))
    c0 = min(wf - 1, max(0, int(math.floor(bbox.x * wf))))
    c1 = min(wf, max(c0 + 1, int(math.ceil((bbox.x + bbox.w) * wf))))
    fmap: List[List[List[float]]] = []
    for ch in range(ch_dim):
        plane = [[rng.gauss(0.0, SYNTHETIC_CLUTTER_STD) for _ in range(wf)] for _ in range(hf)]
        val = float(proto[ch])
        for r in range(r0, r1):
            for c in range(c0, c1):
                plane[r][c] = val + rng.gauss(0.0, noise_std)
        fmap.append(plane)
    return fmap


def build_synthetic_self_check_dataset(
    mode: str,
    seed: int = 0x5164700D,
) -> Tuple[List[SampleRecord], ProvenanceMeta]:
    """Build real-path multi-frame synthetic dataset for --self-check.

    mode:
      - "positive": 20 objects (12 COCO incl. collision pairs, 4 intra-class pairs
        with 40 eval probes/pair, 4 non-COCO tracked by VisionFoaLoop) -> PASS.
      - "negative": pure noise P4 features -> KILL.
      - "invalid_photo": single-frame non-COCO photo -> INVALID.
    """
    rng = random.Random(seed)
    p4_dim = 64

    coco_specs: List[Tuple[str, int]] = [
        ("coco_person", 0),
        ("coco_mouse", 64),  # collides with 0 mod 64
        ("coco_cat", 15),
        ("coco_toothbrush", 79),  # collides with 15 mod 64
        ("coco_car", 2),
        ("coco_keyboard", 66),  # collides with 2 mod 64
        ("coco_dog", 16),
        ("coco_chair", 56),
        ("coco_bottle", 39),
        ("coco_book", 73),
        ("coco_clock", 74),
        ("coco_apple", 47),
    ]
    intra_specs: List[Tuple[str, str, int]] = [
        ("person_a", "pair_person_1", 0),
        ("person_b", "pair_person_1", 0),
        ("cup_a", "pair_cup_1", 41),
        ("cup_b", "pair_cup_1", 41),
        ("mug_a", "pair_mug_2", 41),
        ("mug_b", "pair_mug_2", 41),
        ("person_c", "pair_person_2", 0),
        ("person_d", "pair_person_2", 0),
    ]
    non_coco_specs: List[str] = ["keys", "rubik_cube", "soldering_iron", "notebook"]

    all_objs = (
        [(oid, "coco", None, cls_id) for oid, cls_id in coco_specs]
        + [(oid, "intra_pair", pid, cls_id) for oid, pid, cls_id in intra_specs]
        + [(oid, "non_coco", None, -1) for oid in non_coco_specs]
    )

    protos: Dict[str, List[float]] = {}
    for idx, (oid, _, _, _) in enumerate(all_objs):
        if mode == "negative":
            protos[oid] = [0.0] * p4_dim
        else:
            vec = [0.0] * p4_dim
            # Distinct orthogonal-ish block signature per object.
            for k in range(4):
                pos = ((idx * 3) + k) % p4_dim
                vec[pos] = 2.5 if (k % 2 == 0) else -2.5
            protos[oid] = l2_normalize(vec)

    samples: List[SampleRecord] = []
    bg_bbox = BBox(0.02, 0.02, 0.18, 0.18)

    for obj_idx, (oid, group, pair_id, cls_id) in enumerate(all_objs):
        n_train = 5
        n_eval = 20 if group == "intra_pair" else 4  # 2 objects/pair * 20 = 40 eval probes/pair
        for clip_num in range(n_train + n_eval):
            split = "train" if clip_num < n_train else "eval"
            view_tag = "corner" if (split == "eval" and (clip_num % 2 == 1)) else "center"
            if view_tag == "center":
                start_rc = (10, 10)
                vel_rc = (1, 1)
                det_cx, det_cy = 0.5, 0.5
            else:
                start_rc = (4, 18)
                vel_rc = (1, 1)
                det_cx, det_cy = 0.82, 0.22

            n_frames = 1 if (mode == "invalid_photo" and group == "non_coco") else 6
            # The object is where the last frame shows it; the features go there, not where the loop looks.
            half, side = 3, 28
            steps = max(0, n_frames - 1)
            end_r, end_c = start_rc[0] + (steps * vel_rc[0]), start_rc[1] + (steps * vel_rc[1])
            true_bbox = BBox(
                (end_c - half) / side, (end_r - half) / side, (2 * half + 1) / side, (2 * half + 1) / side
            ).clamp()
            if n_frames >= 2:
                vid = _make_synthetic_video(28, 28, n_frames, start_rc, vel_rc, patch_r=3)
                foa_res = run_vision_foa_loop_on_frames(vid)
                foa_bbox = foa_res.bbox
                fallback_full = foa_res.fallback_full
            else:
                foa_bbox = BBox(0.3, 0.3, 0.3, 0.3)
                fallback_full = True

            noise = 1.5 if mode == "negative" else 0.04
            fmap = _make_synthetic_p4_map(protos[oid], true_bbox, rng, noise_std=noise)
            p4_foa = roi_avg_pool_l2(fmap, foa_bbox, quantization="int8")
            p4_manual = roi_avg_pool_l2(fmap, true_bbox, quantization="int8")
            p4_bg = roi_avg_pool_l2(fmap, bg_bbox, quantization="int8")

            dets = [{"cls": cls_id, "conf": 0.92, "cx": det_cx, "cy": det_cy}] if cls_id >= 0 else []
            tracks = [{"cx": det_cx, "cy": det_cy, "bw": 0.2, "bh": 0.2, "vx": 0.05, "vy": 0.05, "n_pts": 10}]
            samples.append(
                SampleRecord(
                    sample_id=f"{oid}_{split}_{clip_num:02d}",
                    object_id=oid,
                    group=group,
                    split=split,
                    clip_id=f"clip_{oid}_{clip_num:02d}",
                    session_id=f"sess_{oid}_{clip_num:02d}",
                    num_frames=n_frames,
                    fps=15.0,
                    pair_id=pair_id,
                    view_tag=view_tag,
                    coco_cls=cls_id,
                    detections=dets,
                    tracks=tracks,
                    foa_bbox=foa_bbox,
                    manual_bbox=true_bbox,
                    bg_random_bbox=bg_bbox,
                    p4_vec_foa=p4_foa,
                    p4_vec_manual=p4_manual,
                    p4_vec_bg=p4_bg,
                    foa_fallback_full=fallback_full,
                )
            )

    meta = ProvenanceMeta(
        weights_path="synthetic://yolov5s_p4_int8",
        weights_sha256="a" * 64,
        quantization="int8",
        feature_layer="P4",
        foa_source=FOA_SOURCE_SELF_CHECK,
        manifest_sha256="b" * 64,
    )
    return samples, meta


def run_self_check() -> Dict[str, Any]:
    pos_samples, pos_meta = build_synthetic_self_check_dataset("positive")
    pos_rep = run_benchmark(pos_samples, pos_meta, seeds=DEFAULT_SEEDS, allow_self_check_foa=True)
    pos_row = next(r for r in pos_rep["rows"] if r["row_id"] == "ventral_roi_p4_foa_72x16")

    neg_samples, neg_meta = build_synthetic_self_check_dataset("negative")
    neg_rep = run_benchmark(neg_samples, neg_meta, seeds=DEFAULT_SEEDS, allow_self_check_foa=True)
    neg_row = next(r for r in neg_rep["rows"] if r["row_id"] == "ventral_roi_p4_foa_72x16")

    inv_samples, inv_meta = build_synthetic_self_check_dataset("invalid_photo")
    inv_rep = run_benchmark(inv_samples, inv_meta, seeds=DEFAULT_SEEDS, allow_self_check_foa=True)
    inv_row = next(r for r in inv_rep["rows"] if r["row_id"] == "ventral_roi_p4_foa_72x16")

    passed = (
        pos_row["verdict"] == "PASS"
        and neg_row["verdict"] == "KILL"
        and inv_row["verdict"] == "INVALID"
    )
    return {
        "passed": passed,
        "positive": {"verdict": pos_row["verdict"], "top1": pos_row["top1_mean"], "sdr_gap": pos_row["sdr_gap"]},
        "negative": {"verdict": neg_row["verdict"], "top1": neg_row["top1_mean"], "sdr_gap": neg_row["sdr_gap"]},
        "invalid_photo": {"verdict": inv_row["verdict"], "reasons": inv_row["invalid_reasons"]},
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="PR-SIGHT-00d Experiment D vision SDR benchmark")
    parser.add_argument("--manifest", type=Path, default=None, help="Path to Experiment D JSON manifest")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output JSON report path")
    parser.add_argument("--self-check", action="store_true", help="Run positive/negative/invalid real-path self-check")
    args = parser.parse_args(argv)

    if args.self_check:
        res = run_self_check()
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    if args.manifest is None:
        parser.error("Provide --manifest <path> or --self-check")

    try:
        samples, meta = load_manifest(args.manifest)
        report = run_benchmark(samples, meta, seeds=DEFAULT_SEEDS, allow_self_check_foa=False)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"sight_00d: bad manifest: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    out_text = json.dumps(report, indent=2)
    if args.out_json is not None:
        args.out_json.write_text(out_text + "\n", encoding="utf-8")
    else:
        print(out_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
