<!-- SPDX-License-Identifier: MIT -->
# PR-SIGHT-00d: Experiment D Manifest Specification

This document defines the dataset, manifest schema, provenance requirements, and
evaluation rules for **Experiment D** (`light_ai/scripts/sight_00d_vision_bench.py`),
following `sight_plan_neona_v2.md` (Z22), Entry 102 (V1-V3), and Entry 104 (Section G).

## 1. Video Dataset Requirements (Entry 104 G.2 + V2)

- **Multi-frame videos only:** Every non-COCO sample MUST come from a multi-frame
  video clip (`num_frames >= 2`, `fps > 0`) so `VisionFoaLoop` (`RetinaTemporalDiff` +
  damped FOA controller) produces a real motion-driven bounding box. Single-frame
  photos (`num_frames < 2`) force `INVALID`.
- **20 Objects minimum:**
  - `>= 12` COCO objects, including legacy `cls % 64` collision pairs (`person`/`mouse`,
    `cat`/`toothbrush`, `car`/`keyboard`).
  - `>= 4` intra-class pairs (e.g., 2 people, 2 cups, 2 mugs, 2 more people), each with
    `>= 40` independent held-out evaluation probes from distinct recording sessions.
  - `>= 4` non-COCO objects (e.g., keys, Rubik's cube, soldering iron, notebook).
- **Zero leakage:** `clip_id` and `(object_id, session_id)` sets MUST be strictly
  disjoint between `train` (60%) and `eval` (40%) splits; any overlap forces `INVALID`.
  Each object requires `>= 8` independent clips/scenes, including center->corner shift
  and `0.5x`/`1.5x` scale views.

## 2. Provenance & Quantization (Entry 104 G.3)

The top-level `_meta` object MUST include:

- `weights_path`: identifier/path of the YOLOv5s weights used to extract P4 (or P4+P5).
- `weights_sha256`: 64-hex SHA-256 of the exact weights file (same weights as CoolPi
  `yolov5s_relu_int8_mmse_v5.rknn` / source ONNX).
- `quantization`: `"int8"` (CoolPi RKNN or simulated INT8 PTQ) or `"fp32"` (x86 float;
  triggers an explicit CoolPi INT8 parity warning in the report).
- `feature_layer`: `"P4"` or `"P4+P5"`.
- `foa_source`: `"vision_foa_loop"` (or `"cpp_vision_foa_loop"`).

Missing `weights_sha256` or invalid `quantization` forces `INCOMPLETE` on decisive
`ventral_roi_p4` / `ventral_roi_p4p5` rows.

## 3. Decisive 72/16 Thresholds vs 256/24 Reference (Entry 104 G.1 + V1)

- **Decisive SDR:** `72` neurons, `k=16` (ventral "what" bank `[104, 176)`).
  Random overlap baseline: Jaccard `0.128`, cosine `0.222`.
  - **PASS:** `Top-1 >= 0.75` (95% Wilson CI low > shuffled-label 95% CI high),
    `sdr_gap >= 0.34`, `jaccard_same >= 0.54`, `jaccard_diff <= 0.22`,
    center->corner shift drop `<= 0.10`, intra-class pairs `>= 0.70` with
    95% Wilson CI low `> 0.50` on actual independent `N >= 40` per pair
    (3 seeds `0x7777...`, `0x8888...`, `0x9999...` NEVER inflate `N`),
    and non-COCO with `VisionFoaLoop` bbox `>= 0.65`.
  - **KILL:** `Top-1 < 0.40` OR `sdr_gap < 0.20` OR intra-class pairs `< 0.55`.
  - **INVALID:** shuffled-label Top-1 `> 0.10`, clip/session leakage, or `num_frames < 2`.
- **Reference-only rows** (`decisive_row=false`): `256/24` SDR upper bound
  (random Jaccard `0.050`, cosine `0.094`), manual-bbox non-COCO row, and optional
  `osnet_x1_0` (MIT) person-pair row.

## 4. Scope Boundary: DLPFC_W Retention (Entry 104 G.4)

Working-memory retention in `DLPFC_W` over `1-2 s` for word-object binding (Stage P4)
is an unverified hypothesis requiring a separate small experiment before `PR-SIGHT-05`.
It is intentionally excluded from Experiment D.
