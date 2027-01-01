<!-- SPDX-License-Identifier: MIT -->
# PR-SIGHT-00d: Experiment D Manifest Specification

This document defines the dataset, manifest schema, provenance requirements, and
evaluation rules for **Experiment D** (`light_ai/scripts/sight_00d_vision_bench.py`),
following `sight_plan_neona_v2.md` (Z22), Entry 102 (V1-V3), and Entry 104 (Section G).

## 1. Video Dataset Requirements (Entry 104 G.2 + V2)

- **Source clips (Owner Directive 2027-01-01):** Multi-frame short internet video clips
  (`num_frames >= 2`, `fps > 0`) processed through CoolPi C++ `VisionFoaLoop` + INT8
  detector (superseding physical 2-room tabletop Latin-square filming and `600 s` camera
  cooldowns; hardware `/dev/video20` is validated separately by `camera-preflight`).
  Single-frame photos (`num_frames < 2`) force `INVALID`.
- **20 Objects minimum:**
  - `>= 12` COCO objects, including legacy `cls % 64` collision pairs (`person`/`mouse`,
    `cat`/`toothbrush`, `car`/`keyboard`).
  - `>= 4` intra-class pairs (e.g., 2 people, 2 cups, 2 mugs, 2 more people), each with
    `>= 40` independent held-out evaluation probes from distinct clips and source video
    sessions (`session_id` = distinct source video/channel/upload), and `>= 15` distinct
    eval sessions per member object. A pair is exactly 2 objects, and every pair is judged
    on its own.
  - `>= 4` non-COCO objects (e.g., keys, Rubik's cube, soldering iron, notebook).
- **Zero leakage:** `clip_id` and `(object_id, session_id)` sets MUST be strictly
  disjoint between `train` (60%) and `eval` (40%) splits; any overlap forces `INVALID`.
  Each object requires `>= 8` independent clips/scenes, including center->corner shift
  and `0.5x`/`1.5x` scale views. Every object needs `train` samples and both `center`
  and `corner` probes in `eval`; otherwise the row is `INCOMPLETE`.
- **Sample fields:** `sample_id` (unique), `object_id`, `group` (`coco`, `intra_pair`,
  `non_coco`), `split` (`train`, `eval`), `clip_id`, `session_id`, `num_frames`, `fps`,
  `pair_id` (group `intra_pair` only), `view_tag` (`center`, `corner`, `scale_05`,
  `scale_15`), `coco_cls`, `detections`, `tracks`, the boxes `foa_bbox`, `manual_bbox`,
  `bg_random_bbox` as `[x, y, w, h]` in frame units, `foa_fallback_full`, and the vectors
  `p4_vec_foa`, `p4_vec_manual`, `p4_vec_bg`, `p4p5_vec_foa`, `osnet_vec`.
- **Tracks** hold confirmed trajectories only, in frame units: `cx`, `cy`, `bw`, `bh`,
  `vx`, `vy`, `n_pts`, as in `include/vision/scene_feature_vector.hpp`.
- **Bad input stops the run** (exit code 2): repeated `sample_id`, unknown `group`,
  `split` or `view_tag`, an object in two groups, a vector that is empty, all zero, not
  finite or of another length.
- **The benchmark does not extract features.** `p4_vec_*` and `foa_bbox` must come from
  the board path: the C++ `VisionFoaLoop` and the network named in section 2. The Python
  FOA model and INT8 rounding in the script are for `--self-check` only.

## 2. Provenance & Quantization (Entry 104 G.3)

The top-level `_meta` object MUST include:

- `weights_path`: identifier/path of the YOLOv5s weights used to extract P4 (or P4+P5).
- `weights_sha256`: 64-hex SHA-256 of the exact weights file (same weights as CoolPi
  `yolov5s_relu_int8_mmse_v5.rknn` / source ONNX).
- `quantization`: `"int8"` (CoolPi RKNN or simulated INT8 PTQ) or `"fp32"` (x86 float;
  triggers an explicit CoolPi INT8 parity warning in the report).
- `feature_layer`: `"P4"` or `"P4+P5"`.
- `foa_source`: `"cpp_vision_foa_loop"`, the only accepted value.

A missing or malformed `weights_sha256`, an invalid `quantization` or another
`foa_source` forces `INCOMPLETE` on `ventral_roi_p4` / `ventral_roi_p4p5` rows.
So does a non-COCO sample without `foa_bbox` or `foa_fallback_full`, and an `eval` sample
without `p4_vec_bg`.

## 3. Decisive 72/16 Thresholds vs 256/24 Reference (Entry 104 G.1 + V1)

- **Decisive SDR:** `72` neurons, `k=16` (ventral "what" bank `[104, 176)`).
  Random overlap baseline: Jaccard `0.128`, cosine `0.222`.
  - **PASS:** `Top-1 >= 0.75` (95% Wilson CI low > shuffled-label 95% CI high),
    `sdr_gap >= 0.34`, `jaccard_same >= 0.54`, `jaccard_diff <= 0.22`,
    center->corner shift drop `<= 0.10`, intra-class pairs `>= 0.70` with
    95% Wilson CI low `> 0.50` on actual independent `N >= 40` per pair
    (3 seeds `0x7777...`, `0x8888...`, `0x9999...` NEVER inflate `N`),
    and non-COCO with `VisionFoaLoop` bbox `>= 0.65`. The pair rule holds for EVERY pair.
    A non-COCO probe with `foa_fallback_full = true` (no motion found) counts as a miss.
    For decisive `ventral_roi_p4` (72/16), Top-1 CI low must also exceed the CI high of
    the same network reading a random background box (`p4_vec_bg`, scored against
    foreground-trained centroids): the scene must not give the object away. (Note: this
    eval-only background probe catches foreground classifiers relying on background
    spillover; if `bg` vectors are also collected on `train`, an auxiliary `bg`-on-`bg`
    audit can be run offline for orthogonal scene confounders.)
  - **KILL:** `Top-1 < 0.40` OR `sdr_gap < 0.20` OR intra-class pairs `< 0.55`.
  - **INVALID:** shuffled-label Top-1 `> 0.10`, clip/session leakage, or `num_frames < 2`.
    Labels are shuffled between recordings, 10 times per seed, and the mean is used.
- **Z-score floor:** a channel's std on `train` is never below `0.05` of the median std
  over active (`> 1e-6`) train channels (`rel_std_floor`) or `1e-6` (`min_std`), so an
  almost constant channel cannot dominate even when `>= 50%` of channels are sparse/zero.
- **Reference-only rows** (`decisive_row=false`): `256/24` SDR upper bound
  (random Jaccard `0.050`, cosine `0.094`), manual-bbox non-COCO row, optional
  `ventral_roi_p4p5` (reference-only because it has no same-network P4+P5 background
  control; `ventral_roi_p4` 72/16 remains the decisive row), and optional `osnet_x1_0`
  (MIT) person-pair row.

## 4. Scope Boundary: DLPFC_W Retention (Entry 104 G.4)

Working-memory retention in `DLPFC_W` over `1-2 s` for word-object binding (Stage P4)
is an unverified hypothesis requiring a separate small experiment before `PR-SIGHT-05`.
It is intentionally excluded from Experiment D.

## 5. Extractor Scope Boundary & Frozen Motion-Target Constants (Entry 115)

- **Tool-only motion target (not yet in production `pipeline.cpp`):** In `tools/vision_foa_feature_dump_lib.hpp`,
  the FOA target for unlabeled/non-COCO clips is computed by `compute_retina_motion_target()` from
  `RetinaTemporalDiff` currents, and then fed into the real `vision::FoaController`. In the production
  runtime (`src/app/pipeline.cpp`), `select_foa_target()` currently selects targets from YOLO detections
  only, so an unknown non-COCO object does not become an FOA target in production yet. Experiment D
  validates this motion-target path offline first; moving `compute_retina_motion_target()` into `src/`
  and wiring it into `pipeline.cpp` is a separate follow-up PR if Experiment D passes.
- **Frozen motion-target constants (locked prior to Experiment D):**
  - `kDumpMotionActiveFloorNa = 0.12f`
  - `kDumpMotionScaleMult = 1.4f`, clamped to `[0.25f, 1.0f]`
  - `confidence = clamp(0.35f + 0.65f * salience, 0.0f, 1.0f)` where `salience = clamp(peak_na / kRetinaMaxCurrentNa, 0.0f, 1.0f)`
- **Causal keyframe rule (unified for video and Y8):** `keyframe_idx = decoded_frames / 2` (after flushing
  the video decoder at EOF). `VisionFoaLoop` processes frames `0..keyframe_idx` only (never future frames),
  and both `foa_bbox`/`foa_fallback_full` and the P4/P5 features are taken from that exact `keyframe_idx`.
- **Box area transparency:** Because `bg_random_bbox` width/height are clamped to `[0.15, 0.40]` while
  `foa_bbox` can reach `[0.0, 1.0]`, every record exports both `foa_bbox_area` and `bg_bbox_area`.
