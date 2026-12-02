# State notes (light_ai)

The accumulating engineering record that used to live at the end of `README.md`:
INT8 build history, INT8 vs. FP32 validation, night-session findings (incl. the dataset map),
and refactoring verification logs. Section links map to
[Platform constraints](architecture.md#verified-hardware--sdk-constraints),
[INT8 build history](#int8-build-history-rknn-toolkit2-250-colab), and [roadmap.md](roadmap.md).

## INT8 build history (rknn-toolkit2 2.5.0, Colab)

Versions in misc/ (build lineage):
- yolov5s_relu.rknn — fp16-convert build without quantization; the
  accuracy reference for every A/B.
- yolov5s_relu_int8.rknn — v1: default KLD quantization, mixed
  calibration; superseded (night ALARM — see M2.4).
- yolov5s_relu_int8_mmse.rknn / _v2.rknn — mmse, 50 frames
  (dataset_mix); the working model 2026-10-30 -> 2026-11-01,
  superseded by int8_mmse_v5 (see the v5 record below).
- yolov5s_relu_int8_v3.rknn — mmse. The build records disagree:
  one history notes a 6000-frame evening dump
  (cal_evening_6000.tgz), M2.4 records 60 fresh day-4 daytime
  frames with the canonical 1/255 scale (0.00392157) — the same
  filename was evidently reused across builds; treat the M2.4
  record as the current v3 state.
- yolov5s_relu_int8_v4.rknn — mmse on the fresh 960p daytime dump
  (dataset_day3: 50 frames, every 2nd of 100). Day, dusk and night
  A/Bs vs v3 — equal (2026-10-30, status below; night: one isolated
  frame loss, see below).
- yolov5s_relu_int8_mmse_v5.rknn — mmse on a MIXED calibration
  set: 30 night + 20 day frames (Colab build 2026-11-01; md5
  7c5656dd6aace3d186cc832c1501d8a8, verified on the board).
  The full A/B record vs v4 lives in Status below.

v4 recipe (build_v4.py; Colab notebook copy saved as
`artifacts/Untitled2.ipynb`): mean [0,0,0],
std [255,255,255], quant_img_RGB2BGR=False,
quantized_method='channel', quantized_algorithm='mmse',
target_platform='rk3588', optimization_level=3,
do_quantization=True, dataset = 50 png. Build time 48 min (mmse
\~31 s per iteration, 90 iterations; Colab log: DONE 2884.1 s).

Toolkit facts (Colab side):
- Colab does NOT support swap (fallocate / loop device / separate
  disk are all rejected by the kernel): mmse memory is capped by
  the 12 GB RAM -> at most 50 frames of 960p calibration.
  Verified.
- Expected input scale under mmse: \~0.004-0.0045. A flat 1/255
  (0.00392157) is the signature of the default algorithm, not
  mmse. Verify after each build: grep 'scale' build_v4.log.
- Toolkit 2.5.0 converts input AND outputs to int8 by default;
  deploying through the Runtime API means accounting for the
  dequant scale. RknnEngine already rewrites the output attr to
  FLOAT16 so the runtime dequantizes into the zero-copy buffer
  (see RknnEngine) — postprocess stays untouched; the "outputs
  are native fp16" note lives in README (Platform constraints) and refers to non-quantized builds.
- onnx source: yolov5s_relu.onnx, 28.9 MB, wget from
  ftrg.zbox.filez.com (link alive on 2026-10-30).
- Calibration dumps are duplicated to Drive; artifacts live in
  Drive (yolov5_rknn) and on the board (misc/). Colab-side
  files: postprocess.py (YOLOv5 decode: anchors 80/40/20,
  strides 8/16/32, NMS; input = 3 maps (255,H,W) post-sigmoid)
  and build_v4.py.
- Transcribed `artifacts/Untitled2.ipynb` (`M2.4-b (c)` closed
  2026-11-17, 34 code cells): Miniconda `rknn-toolkit2==2.5.0`
  (`numpy==1.26.4`, `onnx==1.16.1`, `protobuf==4.25.4`),
  `convert.py` / `rebuild_int8.py` / `build_int8.py` (`mmse`
  INT8 builds), `analyze.py` (`rknn.accuracy_analysis` on
  `n1_cal_0000.png` and `n2_cal_0040.png`), and `ref_eval.py`
  (`onnxruntime` FP32 -> `ref_preds.csv`); cell 33 confirms
  zero `runs/train` / `best.pt` weights.

Status (2026-10-30, updated 2026-11-01): v3-vs-v4 A/B
- Day (dataset_day2, 50 frames): conf 0.25 — 101 vs 101
  detections; the discrepancies are threshold noise (cls 39,
  scores 0.256/0.259).
- Dusk (dataset_dusk, 100 frames, brightness \~86 vs \~116
  daytime): conf 0.18 — 223 vs 227 detections, ALL discrepancies
  sit in the 0.18-0.24 score band (mostly cls 56; symmetric
  split: 12 v4-only vs 8 v3-only, 37 IoU-matched); conf 0.25 —
  186 vs 186, two frames differ by one detection.
- Verdict: v4 == v3 on the daytime and dusk profiles; the mean
  dusk score is even slightly higher for v4 (0.491 vs 0.478).
- Note: these are INT8-vs-INT8 A/Bs; the v3-vs-fp16 day A/B of
  M2.4-b (a) is CLOSED 2026-11-01, see below.
- Night (dataset_mix, 50 frames, --gamma 2.0, conf 0.18;
  v3/v4/mmse): 102/106/98 detections over 48/47/49 of 50 frames —
  no night blindness in any version. IoU v3-vs-v4: 98 matched,
  7 v3-only / 8 v4-only (unverified one-offs: totals 102/106 imply v3-only = 4 at matched = 98 — recount from a fresh night A/B before citing), all in the 0.18-0.24 band EXCEPT ONE:
  n2_cal_0040 — v3 cls56 0.3574, mmse cls56 0.3808 (boxes agree
  within \~1 px), v4 sees NOTHING on that frame. A zone trace of
  that object across all 23 n2 frames: detected by v3 20/23,
  v4 19/23, mmse 20/23 — v4's miss is a single-frame quantization
  collapse, not systematic blindness (frames 0032/0072/0080 are
  missed by ALL three: edge-object absence, cf. M2.4). mmse stays
  the steadiest night profile (coverage 49/50, no lost detections).
- Verdict (2026-10-30, evening): v4 survives the night profile —
  v3-equivalent except one isolated lost detection. M2.6 (d) is
  closed as INT8-vs-INT8. The live night session (mmse vs v4)
  ran the same evening: EQUAL — mmse confirmed as the working
  model. The M2.4-b (a) day A/B vs fp16: CLOSED
  2026-11-01 (four-way; record appended below).
- Working-model decision (owner, 2026-10-30 evening): int8_mmse
  STAYS the working model — steadier at night (49/50 coverage, no
  losses) and proven across the live sessions. v4 is kept as the
  day/dusk candidate (fresher 960p calibration, higher dusk score
  0.491 vs 0.478). Closure (same evening): live night session done — mmse vs v4,
  600 frames each, conf 0.25, static scene, /dev/video20.
  RESULT: EQUAL. Steady blocks 120-599: no block diverges
  (2.02-2.05 vs 2.00-2.17 det/frame); chair 100% presence both,
  mean conf 0.827 vs 0.832; potted plant in every frame both,
  mean conf 0.670 vs 0.719; vase 4% frames both (mmse scores it
  higher: 0.413/0.571 vs 0.285/0.345); zero anomalous frames in
  either run. Infer on the night camera = \~22 ms, same as day —
  no night NPU penalty. First two blocks (warmup tail, vase
  fading at mmse start) are excluded, per M2.4 protocol.
- Conf-0.18 control (same evening, 240 frames each, static
  scene): cup and dining table ABSENT at 0.18 in both models —
  night absence, not a threshold effect. mmse again the
  conservative profile: vase in 14/240 frames (5%) vs 63/240
  (26%) for v4; weak (<0.30) off-profile detections 36 vs 162.
  Class-set divergence 70/240 frames, all driven by the
  0.18-0.26 noise band (vase episodes, phantom potted plant at
  \~(471,578)); main profile (chair + potted plant) intact in
  both. v4 note: empty frame 0 (cold-start miss) — second
  early-frame collapse pattern after M2.4 v3/vase. Decision
  unchanged: mmse stays the working model.
- Day A/B vs fp16 (2026-11-01, M2.4-b (a) CLOSED — four-way on
  the restored 960p scene: v3, mmse, v4, fp16 reference; 600
  frames each, conf 0.25, static scene. Bottle and bowl are
  new scene objects — the composition differs from the
  pre-weekend day records; internal A/B validity intact):
  * Performance: fp16 infer 29.7-30.4 ms vs \~22.06 int8 (+35-38%, clean repeat 11-01);
    the pipeline stays camera-bound at \~25 FPS for all four (a pacing level, cf. 20 on the 10-30 960p runs — camera switches levels freely) —
    the fp16 reference costs nothing end-to-end.
  * v3 tracks the reference tightly: chair 0.868 vs 0.868,
    bottle/bowl within 0.02, vase 29% frames vs 50% — the only
    int8 line that follows fp16 on small objects.
  * mmse-branch signature (mmse and v4 share zp/scale
    0.00436174): bowl under-scored 0.326/0.329 vs 0.480
    (identical gap in both), vase near-absent 3%/1% vs 50% —
    calibration-branch properties, not per-model quirks.
  * cup recall: mmse 90% frames vs 13% fp16 (v4 54%, v3 6%),
    same real box \~(470,639) — the mmse score band 0.26-0.34
    holds above the 0.25 threshold where fp16 dips below.
    Recall boost, not a phantom.
  * v4 extras: bottle 0.497 (lowest of the four, -0.06 vs the
    reference); cold start weak but not empty (frame 0: one
    chair det 0.75 vs six dets at fp16) — the empty-frame-0
    pattern did not repeat on the day scene; zero anomalous
    frames.
  * One-offs: v3 single-frame cls13 phantom (0.358); fp16 four
    phantom-burst frames (63, 68, 69, 556; the (456,564)
    region) driving its block wobble 4.45-5.33 det/frame.
  * VERDICT: the night equivalence (mmse == v3) does not carry
    to the day scene with small objects. Two int8 lines with
    distinct trade-offs: v3 = fidelity (closest to the
    reference, loses cup), mmse/v4 = recall (cup boost,
    bowl/vase cost). Owner flag: small-object fidelity
    matters -> v3; recall on real small objects matters ->
    mmse.
  * OWNER VERDICT (2026-11-01): mmse STAYS the working
    model — night stability (49/50, no losses) outweighs
    the day bowl/vase score dip (presence intact at 100%);
    the cup recall boost is a free win. v3 stays the
    fidelity reference among int8 lines. M2.4-b (a) fully
    closed.
- v4-vs-v5 A/B (2026-11-01 evening, tools/ab_run.py, conf 0.18,
  static files): night (dataset_night, 200 ppm, gamma 2.0) —
  v4 385 / v5 364 detections; median conf 0.443 / 0.474; the whole
  delta sits in the 0.18-0.3 noise band (113 -> 95), upper bands
  identical (0.5-0.8: 160/161, >=0.8: 17/17); cls 0 and cls 39
  counts identical (67/67, 38/38); per-frame coverage 178/200
  common, 1 frame only-v4, 1 only-v5. Day (dataset_day3, 100 ppm,
  gamma 1.0) — v4 403 / v5 414; 376 detections IoU-matched (>=0.5)
  with the same class on both sides — ZERO class flips; unmatched
  27 (v4) / 38 (v5), all threshold-edge noise. VERDICT: v5 keeps
  every confident detection on both scenes and sheds the night
  noise tail. Working model switches to int8_mmse_v5 (owner call,
  2026-11-01 evening) — this supersedes the mmse call above
  (same day). M2.6 follow-up: none required; day re-check done.
- fp16-reference check, v5, NIGHT half (2026-11-01 evening, live
  camera /dev/video20, 1280x960, one static scene, same session,
  600 frames each, conf 0.25, --core 7, viewer attached,
  box-log: misc/v5_live_night.csv, misc/fp16_live_night.csv):
  the scene gained objects since the earlier sessions — a vase on
  the table and bottles were restored before the runs. An earlier
  same-evening pair WITHOUT the vase (and with an inconsistent
  scene across the pair) is discarded — protocol violation, not
  recorded. Results (sampled every 15th frame, confirmed by eye
  against the logs):
  | object         | v5 (int8)      | fp16           | delta   | presence   |
  |----------------|----------------|----------------|---------|------------|
  | chair          | 0.84-0.86      | 0.86-0.89      | \~-0.03  | 100%/100%  |
  | potted plant   | 0.50-0.73      | 0.51-0.75      | parity  | 100%/100%  |
  | bowl           | 0.58-0.67      | 0.70-0.76      | \~-0.07  | 100%/100%  |
  | vase           | 0.26-0.39      | 0.28-0.41      | \~-0.01  | \~93%/100%  |
  | dining table   | 0.26-0.35, intermittent | 0.27-0.37, intermittent | parity | flickers in both |
  Boxes agree within \~3 px on every object; no empty frames in
  either run. VERDICT: v5 == fp16 on the night profile. The
  mmse-branch small-object signature reproduces SOFTLY (bowl
  underscored \~-0.07 — the same direction as the day four-way,
  but presence stays 100% with a wide margin above 0.25; no vase
  underscoring at night). The 3/40 vase drops of v5 sit ON the
  0.25 threshold (non-consecutive, conf dips to \~0.26 before the
  drop) — edge flicker, far from the v2-ALARM level (-0.045
  systematic + vase never caught). Timing: infer 23.9-24.6 (v5)
  vs 29.4-30.5 (fp16) — the int8 gain \~20% live; sum/FPS
  identical (\~39.8 ms, \~25.2 FPS) — source-bound. Notes: (a)
  CORRECTED by visual check (stream screenshots, same evening):
  the wide low object at x\~378 (62x37 px), detected as "bowl" by
  both models in 100% of frames, is the BLUE VASE (bowl-shaped,
  COCO bowl/vase ambiguity) — so the mmse small-object signature
  above applies to the VASE object: v5 med 0.636 vs fp16 0.727,
  \~-0.09, presence 100%/100%, same direction as the day four-way
  (bowl 0.326 vs 0.480), shallower. The tall narrow object at
  x\~444 (24x69 px), labeled "vase" in the table above, is
  actually the BOTTLE — class confusion vase<->bottle; it is at
  parity between models. fp16 "bottle" records (4 total, 1% of
  frames, x\~446) are duplicate boxes of the SAME bottle — class
  flap at the threshold, not a separate object. The true labels:
  "bowl" row above = blue vase; "vase" row above = bottle; (b) a single enc=4.8 ms
  block in the fp16 run (FPS dipped to 23.6 for one block, next
  block back to 39.7/\~25.2) — one-off, not a pattern; (c) the
  fp16 startup log carries "net: tensor stride check:
  size_with_stride=2457600 vs 1228800" absent on int8 runs (fp16
  tensor attr vs the RGB888 buffer) — run is clean, note for a
  possible guard revisit, low priority. DAY half of the check:
  PENDING (next daylight session; plan: v5 + fp16 + optionally
  v4, 600 frames each, same protocol) — see the roadmap M2.6
  tail.

## INT8 vs FP32 validation (2026-10-26, yolov5s_relu_int8_v2)

Purpose: verify the freshly calibrated int8 model (v2) against a float32
reference on identical inputs — quantization verdict for the M2.4 re-check
(path B). The v1 ALARM (box shift \~17 px, dconf -0.04) predates this
recalibration; this section documents v2.

Methodology:
- 50 calibration frames (n1_cal_*/n2_cal_*), 640x640, same gamma-2.0 -> uint8
  -> /255 preprocessing on both sides.
- FP32 reference: yolov5s_relu.onnx via onnxruntime (Colab), artifacts
  misc/ref_preds.csv; INT8: RKNNLite on board, tools/save_board_csv.py ->
  misc/board_preds.csv; comparison tools/compare.py + tools/list_missed.py
  (IoU>0.5 + class match, mean |dscore|).

Pitfall learned: the ONNX model does NOT normalize its input (rknn divides
by 255 internally, std=255 in the quant config). Feeding raw 0..255 to
onnxruntime saturates the model -> hundreds of phantom detections. Input
must be 0..1.

Results:

| conf (both) | FP32 det | INT8 det | matched | missed | extra | mean \|dscore\| |
|---|---|---|---|---|---|---|
| 0.25 | 89 | 89 | 86 (96.6%) | 3 | 3 | 0.028 |
| 0.25 ref / 0.18 int8 | 89 | 98 | 89 (100%) | 0 | 9 | 0.028 |
| 0.18 | 101 | 98 | 97 (96.0%) | 4 | 1 | 0.028 |
(matched % = matched / FP32 dets; missed = FP32-only detections, extra = INT8-only)

Conclusions:
- v2 INT8 == FP32 within noise: mean |dscore| 0.028 at both thresholds, box
  geometry matches to a pixel, no loss of any detection with score >= 0.30.
  All discrepancies sit in the 0.18-0.29 band (threshold-edge candidates).
  Missed at 0.25: cls58 (0.2509/0.2874/0.2561). Missed at 0.18: cls75
  (0.1831), cls39 (0.1893), cls58 (0.2205), cls41 (0.1825) — FP32 scores,
  i.e. objects the FP32 model itself was unsure about.
- Lowering the board conf to 0.18 pulls those edge candidates back; the 9
  "extra" detections at 0.18 are stable recurring objects (same boxes across
  frames: cls39 at \~(249,368)-(259,396), cls58 at \~(295,376)-(347,482)), not
  noise. Working conf for v2: 0.18-0.20 (v3: 0.25 — see M2.4).
- v1 box-shift ALARM is superseded for v2: no systematic shift on the
  calibration set (within-pixel agreement). M2.4 night A/B was re-run
  on v2 (2026-10-26): ALARM confirmed — see the last bullet below;
  M2.4 is closed on v3.
- Dark blindness (n2_cal_0096, n2_cal_0152: 0 detections) is identical in
  FP32 and INT8 — quantization-independent, a data/scene problem.
- Class-flip observation: the recurring object at \~(248,366)-(260,396) gets
  cls75/cls39/cls41 across frames; verify against ground-truth labels later.
- Night A/B on the board (2026-10-26, live camera): v2 ALARM confirmed
  (systematic dconf -0.045 vs fp16, vase never detected) — superseded by
  v3; see M2.4 for the closed verdict.

## Night session findings (2026-10-26): dark frames and gamma verdict

Dataset map (owner's clarification; current as of 2026-10-30):
- dataset_day2    — day-2 daytime dump, 50 frames cal_00XX.ppm
  (brightness two clusters: \~89 and \~114). The day A/B reference
  for the v3-vs-v4 comparison (2026-10-30).
- dataset_day3    — fresh 960p daytime dump (2026-10-30,
  --cal 100 --cal-interval 15): 100 frames, brightness \~116
  uniform. The quantization source of v4 (every 2nd frame = 50).
- dataset_dusk    — dusk dump (2026-10-30, same protocol): 100
  frames, brightness \~86 (vs \~116 daytime). cal_0000.ppm is an
  AE-settling outlier (brightness 35) — exclude it from any
  future calibration.
- The former day-4 daytime dump (the old dataset/, 60 frames:
  pre-letterboxed 640x640 network input, gray-128 padding rows
  0-139 and 500-639, \~44% of pixels, content 640x360 centered;
  one static daytime view; people intermittently cross the scene,
  occluding the lower half, Rmean 78-82 -> 53-57 in occluded
  frames, upper half unchanged, k=1.0; v3's quantization input,
  built 20:20 on 2026-10-26) is archived — duplicated to Drive.
  The dataset/ path was reused for fresh dumps (2026-10-30:
  dataset -> dataset_day3, then a fresh dump -> dataset_dusk).
- dataset_night/  — NIGHT calibration dump, day 1, the buggy
  pipeline that periodically produced row-tear artifacts.
  Hardest conditions for the model; all gamma probes ran on it.
  All cal_XXXX frame references in this section and in the
  dark-frame probes point HERE, not to the daytime dumps.
- dataset_mix/    — calibration dump assembled proportionally
  from day-2 and night-1 frames; THE calibration set of
  int8_v2 / int8_mmse (50 frames: n1_cal_* every 2nd of 50,
  n2_cal_* every 8th of 200); v3's calibration set is separate —
  60 fresh day-4 daytime frames (see M2.4). v5's mixed set
  (30 night + 20 day, 2026-11-01) is separate as well.
- There is NO retrained FP32. The earlier session note "model
  retrained on dataset_mix" was wrong: dataset_mix is a
  calibration set (unlabeled dumps), Colab has no runs/, no
  best.pt/last.pt exists. Any future training on night scenes
  needs labeled data.

Dark-frame classes (night_survey*.py, probe_dark_heads.py,
probe_gamma_sweep.py):
- "alive in darkness": cal_0037 (band median 3, max_obj 0.83),
  cal_0149, cal_0065 —
  backlight: dark silhouette against a bright doorway; the model sees these.
- "revive under extra gamma": cal_0096, cal_0152 — signal exists, outside the
  training domain; gamma 3.0 brings them back.
- "dead regardless": cal_0067 (person very close to camera, max
  scale + heavy row tears), cal_0068 (confirmed visually: row
  tears across the whole frame, scene unreadable — legacy-dump
  quality, not the camera). Untreatable by gamma; future
  treatment is data (needs labeling).

Gamma 3.0 verdict (tools/probe_gamma3_det.py, int8_v2, full decode+NMS, band
[140,500) filter, results in misc/gamma3_det.csv):
- Total gamma is negative for BOTH domains: dark — coverage up
  (131 -> 142 frames with detections) but detections down
  310 -> 261 (-16%), the stable recurring plant (cls58, 28
  consecutive frames) dies entirely; bright — count \~flat but
  mean conf drops (0.448 -> 0.382 @0.18), -19 detections @0.25.
- Conditional gamma (dark only): +14 revived frames (incl. cal_0030 person 0.81
  confirmed visually: real backlit silhouette (person) in
  doorway + potted plant, row-tear artifacts present,
  cal_0047/0100/0152 chairs 0.4-0.6) minus 3 fully killed
  frames and \~50 detections; also noise revivals (cal_0154 cls13 0.45).
- VERDICT (owner's decision): conditional gamma 3.0 NOT adopted — "considered;
  detection A/B: insufficient gain for the loss of a stable
  class". A gamma change would also require a fresh calibration
  anyway (the v2 scale 0.00436174 is fitted to the
  old distribution; v3 uses canonical 1/255, also
  distribution-dependent).
- Adaptive gain by band median stays rejected (probe_adaptive.py).
- Remaining dark-frame lever: fresh clean night dump -> v3 recalibration
  (DONE 2026-10-26 — M2.4 closed on v3).


## NPU pool probe (2026-10-31): 3-context pool scaling (M5 groundwork)

Purpose: verify that N contexts of one model pinned to NPU cores
0/1/2 actually scale (M5 pattern from README) before it becomes a
design constant; also measure the yolov5m outlook. Disposable probe:
tools/bench_npu_pool.cpp (iostream-only, zero heap in the loop,
statics-exempt as a tool). Built directly with g++ (not via the
project build script).

Method:
- One model (misc/yolov5s_relu_int8_mmse.rknn), 3 rknn_contexts.
- Weight sharing: worker ctx 0 via rknn_init, workers 1-2 via
  rknn_dup_context — confirmed working on the board toolchain
  (duped contexts run independently, see core loads below).
- Inputs: zero-copy via rknn_create_mem + rknn_set_io_mem
  (size_with_stride), one-time gray-128 fill (bench-only, not a
  frame path). Outputs: zero-copy, 3 per context.
- Core pinning: rknn_set_core_mask, RKNN_NPU_CORE_0/1/2, one
  context per core.
- Timing: pure rknn_run loop, steady_clock, 10-frame warmup per
  context untimed; governors set to performance beforehand
  (set_governors.sh: cpu perf, npu 1 GHz, dmc 2.4 GHz).
- Two runs, 600 frames per phase each; parallel observation:
  /sys/kernel/debug/rknpu/load in a second console.

Results:
- serial (core0 only): 22.53 / 22.50 ms/frame (two runs).
- pool (3 workers, one per core, parallel):
  9.39 / 7.86 ms/frame effective; scaling 2.40x / 2.86x.
- Core load during pool phase: \~67% on ALL THREE cores — duped
  contexts do spread across cores (hypothesis "all contexts land
  on core0" refuted live; cf. M2.5 mask note: --core 7 mask
  gained <=2.5 ms — the difference is explicit per-core pinning).

Findings:
- serial pure-infer (22.5 ms) vs prod steady-state (29.5 ms):
  the \~7 ms delta is DDR contention with live neighbors
  (cam/dec/rga/enc) — both numbers are correct, they measure
  different surroundings. For M5 planning, use the prod figure.
- Scaling 2.4-2.86x matches community practice (pool of contexts,
  e.g. rknn-cpp-Multithreading: \~2.4x on yolov5s; 3.0x is not
  reachable — DDR-bound, cores sit at \~67%).
- Toolkit note: the board rknn_api.h is 1.x-era — no
  RKNN_QUERY_NUM_OUTPUT; output count goes through
  RKNN_QUERY_IN_OUT_NUM (rknn_input_output_num.n_output).
  rknn_init with size=0 = model path-as-string (our first run
  passed the path as a buffer — "rknn model is too small").

yolov5m outlook (estimate, not measured): m-infer \~85 ms/core
(x2.9 FLOPs vs s) -> effective \~30-35 ms/frame at the measured
2.4-2.86x scaling -> \~20+ FPS steady within the same \~20 ms
non-infer budget. The single-context m-projection (\~10 FPS) is
therefore beaten by the pool. Remaining price: +2 frames latency
(\~100 ms) — owner's decision, pending the end-to-end photo
latency measurement (below).

Open items:
- End-to-end latency baseline BEFORE any M5 integration: photo
  method (millisecond timer + viewer on one screen, 20-30 shots,
  median + p90; viewer is networked — ping stability check first,
  see conversation notes). Re-measure after M5 to verify the
  predicted \~+100 ms.
- bench_npu_pool.cpp: kept as disposable ad-hoc probe under `tools/` (consistent with `tools/bench_npu.c`).

## Pool oracle verification (2026-11-01): M5 pool correctness vs RKNNLite

Tool: tools/oracle_check.py (README, Scripts). Inputs: --dump-cal PPM
dumps + the run's --box-log CSV; verdict PASS/FAIL. The oracle runs the
pipeline built-in model (misc/yolov5s_relu_int8_mmse.rknn; v5 untouched)
in a separate RKNNLite instance, decodes with tools/postprocess, converts
to scene coordinates and matches the box-log "raw" lines of the SAME run.

Calibration chain (each link verified independently):
- feed recipe: raw uint8 + img[None], NO data_format kwarg (the
  save_board_csv.py path); RKNNLite silently returns None on a 3-dim
  input or a rejected kwarg — see [Platform constraints](architecture.md#verified-hardware--sdk-constraints),
  RKNNLite note.
- harness anchor: the CAL variant (v2 + gamma 2.0 on a dataset_mix
  frame) reproduces misc/board_preds.csv to the 4th decimal
  (cls 56, conf 0.8585, box 216.9/392.2);
- geometry: 960p working mode, s = 0.5, lb_top = 80 — measured live
  by scanning each dump for the gray-128 letterbox rows (80 top /
  80 bottom), not taken from config.

Dump/frame mapping (learned the hard way): --dump-cal numbering
follows the FRAME counter, not the dump slot — with --cal-interval 40
the three dumps of each run are frames 0/40/80 of that same run.
Best-frame matching (per-dump argmax over the log frames of the mean
class-matched IoU; scores 0.996-0.999) makes the oracle robust to any
--cal-interval.

Results (both PASS):

| run | matched | unmatched | phantoms | max px delta | max conf delta |
|---|---|---|---|---|---|
| base (600 frames, cal-interval 40) | 7/8 | 0 | 0 | 0.45 px | 0.0002 |
| pool (3 workers, same protocol) | 9/11 | 0 | 0 | 4.18 px | 0.0003 |

Reference boxes = the run's own box-log lines on the matched frames;
unmatched counts only confident boxes (BORDER_CONF = 0.35).

Residuals, all one class: cls 60 (dining table) at conf 0.26-0.28 —
the box is present in the NPU raw log, absent in the Lite decode.
Attribution: fp16 dec-graph divergence at the 0.25 threshold edge,
not quantization and not the pool. No confident detection was ever
unmatched; zero phantoms on both runs (the pool's core claim: no
spurious detections).

Verdict: the M5 worker pool is detection-correct. On the matched
frames the pool output reproduces a single-context NPU path to
dconf <= 0.0003 with IoU >= 0.94 — deeper than the NPU-vs-Lite gap
itself. Throughput (CORRECTED 11-01 late by the pool1/pool3 wall-clock A/B):
pool throughput is UNCHANGED vs pool1 (source-bound \~20 FPS both);
45.9 ms is the in-flight window latency (\~3x15.2), not per-frame
cost.

Open notes:
- oracle TODO: class-aware NMS on the decode side — not needed at the
  current agreement level; revisit if scenes produce cross-class
  overlaps near the threshold.
- the oracle covers the dump window (3 frames per run by default);
  for routine checks raise --cal / --cal-interval as needed.
- pool-mode rga timing: the cal-dump file I/O is counted inside
  rga_ms (ms(t3,t3b)), unlike the single path — irrelevant without
  --cal, keep in mind for pool rga A/Bs.
- known accepted notes (updated 2026-11-09): `~Pipeline()` joins all
  workers after `run()` drains `pub_`, and `ts_base_` reset in
  `run_session()` + `packet_pts()` in `send_frame()` are both
  serialized under `NetEncoder::mx_`.

## Pure-infer figure registry (reconcile, M2.6 (c))

Working formula: prod_shown_infer \~= pure_infer + DDR contention +
pacing-stall share. Isolated bench numbers with performance governors
are the pure figures; prod steady-state [timing] figures are NOT pure
(they carry the pacing stall inside 'infer').

| Figure | Source / tool | Model, era | Conditions | Date | Status |
|---|---|---|---|---|---|
| 15.67 ms @7 | tools/bench_npu | int8, 960p | isolated bench, quiet | 11-01 | RECONCILES 15.4 @012 (10-25, 720p era): reproduced within 2%, resolution-independent; 3-core parallel gain 1.40x real (15.67 vs 22.06 @1); M2.6 (c) closed; pipeline-side mask gain <=2.5 ms stays a separate M5 integration note |
| 18.1 / 22.0 @2/1 | tools/bench_npu, same run | int8, 720p era | same | 10-25 | scaling data only |
| 21.2 ms @012 | M2.5 steady [timing] | int8 (v2 era), 720p | in-pipeline; CPU-governor-dependent (degrades to \~25.1-26.0 after idle) | 10-26/27 | OLDER SETUP - do not cite outside M2.5 context |
| 25.1 ms (AUTO) | M2.5 steady [timing] | int8 (v2 era), 720p | in-pipeline | 10-26 | OLDER SETUP |
| 22.5 ms (serial, core0) | tools/bench_npu_pool | int8_mmse, 960p | isolated bench, governors perf | 10-31 | CURRENT PURE REFERENCE (960p era) |
| 29.0-30.3 ms | 960p section, steady [timing] | int8 mmse/v3 | prod, viewer attached | 10-30 | PROD steady-state (not pure) |
| \~29.5 ms | pool-probe derivation | int8_mmse, 960p | prod | 10-31 | PROD steady-state = pure 22.5 + \~7 ms DDR contention |
| 30.0 ms (--core 7) | mask A/B, steady | int8 mmse, 960p | prod | 10-30 | PROD steady-state |
| 22.07 ms | night session [timing] | int8_mmse | prod, night | 10-30 | VERIFIED clean repeat (bench_npu 200 iters, cores=1, quiet 11-01 12:51, dataset_mix frame); session 24.0 ms = noisy read; mmse \~= v3 (22.07 vs 22.06) |
| 22.06 ms | day A/B [timing] | int8, 960p | prod | 11-01 | VERIFIED clean repeat (bench_npu 200 iters, cores=1, quiet 11-01 12:49); morning 24.5 ms = noisy first read; prod delta +34% (29.5 vs 22.06), "\~7 ms DDR" note consistent |
| 45.9 ms per 3 in-flight frames | M5 pool live A/B | int8_mmse, 960p | prod, 3 workers | 11-01 | CORRECTED 11-01 late: this is the in-flight WINDOW LATENCY (\~3x15.2), not a per-frame cost; wall-clock throughput pool3 == pool1 (600 frames: 30.73 vs 30.60 s, both source-bound \~20 FPS; user-CPU 18.6 vs 10.5 s — 3 threads busy); [timing] sum/FPS overcounts in pool mode (the cam wait of frame k overlaps the compute of k-2, \~46 ms double-counted) — take FPS from wall clock until the accounting fix |
| NPU 10/9/10% per core | pool live, debugfs rknpu/load | int8_mmse, 960p | prod, 3 workers | 11-02 | VERIFIED live: three cores balanced under round-robin dispatch; total inference budget same as single-context |
| CPU \~8% user (vmstat) | pool + h264 stream live | — | prod | 11-02 | VERIFIED live: whole pipeline incl. encoder muxes on \~8% user CPU across cores; consistent with 18.6 s/600f registry row | 
| GPU practically idle | debugfs mali0 dvfs_utilization | — | prod | 11-02 | VERIFIED live: busy/idle ticks never fire (batch draw per frame is below the DVFS tick granularity), cur_freq stays 1 GHz in performance; boxes render (visual confirmation) — counter-blind, not draw-dead |
| -mcpu=cortex-a76 -mtune=cortex-a76.cortex-a55 | CMakeLists TARGET_CPU_FLAGS A/B | int8_mmse_v5, 960p | prod, h264 pull, viewer attached | 11-02 | NO EFFECT vs -mcpu=cortex-a76: sum 95.2-95.8 ms / \~20.0 FPS both — camera-bound, inference lives on the NPU. Kept as documentation of intent. The dot form is legal only in -mtune (GCC 10.2 rejects -mcpu=cortex-a76+cortex-a55: "+" there means a feature modifier) |
| sum \~39.7-40.1 ms / \~25.2 FPS, both runs | fp16-reference check, DAY half, [timing] | int8_mmse_v5 vs fp16, 960p | prod, live /dev/video20, 600 frames each, --core 7, pool 1, viewer attached | 11-04 | sum under steady CFR \~39.7-40.1 ms is pacing, infer + mirrored cam is the load signal (infer v5 23.5-23.8 vs fp16 27.4-27.5 ms; cam 12.8-13.6 vs 8.2-8.3 ms) |

## Shutdown observations (2026-11-02): MPP prints on the graceful exit — CLOSED (b8b0bab, 7c0d6d9, 6fa82ac; verified 2026-11-09)

Two post-P1-6 live runs, both Ctrl-C with a viewer attached:
- Run A (3000 frames, post-P1-5 binary): clean exit — the last MPP
  line is the normal "mpp_buffer: mpp_buffer_service_deinit cleaning
  misc group"; zero warnings.
- Run B (1021 frames, the CPU-flags rebuild): stderr carried
  "mpp_meta: put_meta invalid negative ref_count -1" and
  "mpp_mem_pool: mpp_mem_pool_put invalid mem pool ptr ...
  caller mpp_packet_deinit" before the same service_deinit line.
Working hypothesis (undiagnosed): a packet double-deinit on the
shutdown path, phase-dependent on where Ctrl-C lands relative to the
encoder flush / decoder state (run A hit a different phase). NOT the
M3.5-era ref_count warning (that was the mpp_buffer path, closed by
the EOS fixes) — this one is the mpp_packet/meta path. No crash, no
other symptoms; the "Processed N frames" line and the exit are clean
in both runs.
Status (CLOSED 2026-11-09): fixed in b8b0bab (NetEncoder EOF drain),
7c0d6d9, and 6fa82ac (`MppDecoder::~MppDecoder` strips KEY_INPUT_PACKET
and KEY_OUTPUT_FRAME task metas on both ports before and after
mpi_->reset). Verified 2026-11-09: 20x back-to-back teardown loop and
600-frame --pool 3 --net --net-h264 multi-connect/disconnect run exit
cleanly with zero mpp_meta / mpp_mem_pool warnings.

## Pipeline unification (2026-11-03): unified slot-ring path (M4 follow-up)

Three commits over origin/master: 50ff7d4 (FrameTrace), 4b50a36
(unified path), 11d6d67 (cleanup).

- FrameTrace: per-frame timing record (cam/dec/rga/infer/enc) replaces
  the four bare doubles in Slot and the positional arguments of
  Timings::add. Ownership: dispatch fills cam/dec/rga, the worker fills
  infer, publish fills enc and hands the whole record to Timings::add.
  Verified live: [timing] format and dec/rga/infer/enc values identical
  to the 11-01/11-02 baselines; cam differs only by daylight (night
  \~46 -> day \~35, wall 20 -> \~25 FPS — the VFR follow-source pacing
  documented in Config, not a refactor effect).
- Unified path: pool 1 == ring of one. dispatch() then an immediate
  publish_oldest() that blocks on the worker's DONE — the legacy
  synchronous semantics with a single code path. The inlined
  single-context block is GONE (diffstat -168/+29); the drain loop lost
  its npool_>1 gate. pool 3 keeps publish-before-reuse unchanged.
- ASYNC VERIFIED live (11-03, pool 3): cam \~35-36 ms alongside infer
  \~45.5 ms and wall \~25 FPS — the pipeline thread does not wait on
  inference; three frames in flight, source-bound, as before.
- NEW FINDING (11-03): pool 1 with --core 7 (mask 0x7 = all three
  cores) splits the model across NPU cores -> infer 22.5-23.5 ms/frame,
  vs pool 3 where each engine is pinned to ONE core and takes \~45.5 ms.
  Both modes are camera-bound (\~25 FPS wall identical); the difference
  is LATENCY: pool-1 sum \~39.6 ms (honest CFR accounting) vs the pool-3
  in-flight window \~85 ms. Best low-latency mode: --pool 1 --core 7.
  PENDING: reconcile vs the 10-30 registry row "30.0 ms (--core 7)"
  (see note below) and add a pure-figure row on the next bench pass.
- Accounting note: on the unified path pool-1 infer is measured in the
  worker thread after wake (rknn_run + postprocess, no pacing stall,
  wake-up excluded). The prod figure landed near the pure serial bench
  (22.5 ms, 10-31) instead of the old \~30 ms prod row — consistent with
  the DDR-contention model but not yet reconciled; do not cite the two
  eras against each other until the bench pass.
- Cleanup (11d6d67): dead dets_raw_ member removed (its only writer
  died with the single path); stale "single-context" comments fixed
  (Config pool note, npus_ header note, core-pinning note); duplicate
  letterbox comment collapsed. Verified by a 600-frame pool-1 run:
  steady sum 39.4-39.8 ms, viewer EIO handled cleanly mid-run
  ("viewer gone, waiting for the next one"), Ctrl-C graceful shutdown
  at frame 567 with correct TOTAL.
- Logging gotcha (not a bug, verified 11-03): stdout through a pipe is
  block-buffered; MPP deinit lines on stderr (unbuffered) can appear
  to interleave MID-log between stdout chunks (PID check: our own
  process). Direct terminal output preserves order (deinit strictly at
  the end). When order matters: run direct, or split stderr to a file.
- `clang-tidy` 11929 (`src/mpp_decoder.cpp`, started 11-02) hung >14 h
  with \~zero CPU; killed 11-03. Resolved 2026-11-09: all 21 `.cpp`
  translation units pass `scripts/tidy_run.sh` with 0 findings and 0 hangs.
- CORRECTED (11-03, same day): the "SPSC queue refactor" naming in
  the first draft of this note was wrong. The publish FIFO
  (pub_slots_/pub_head_/pub_n_) has no producer/consumer thread split:
  dispatch, publish_oldest, drain and pool_discard ALL run on the
  pipeline thread, so it was never a concurrency problem — just three
  loose fields. It is now a plain PubFifo struct (fixed depth 3,
  push/front/pop, no locks by design).
- CONSIDERED AND REJECTED (11-03): lock-free slot-state handover
  (QUEUED->DONE via atomics instead of the slot mutex + cv). Rationale:
  measured contention is negligible — the worker runs rknn_run and
  postprocess WITHOUT holding the slot mutex by design, so the mutex
  is only touched on state transitions; the gain is unmeasurable while
  the correctness risk (memory barriers, slot-reuse races, interaction
  with the drop/bounded-wait/pool_discard handover) is real. Recorded
  so a future "optimizer" finds the verdict instead of re-deriving it.

## Encoder lock split, mux decoupling and viewer gating (2026-11-03, evening)

Two commits after the pipeline unification: dbc6fbc (batch B) and
6535c60 (batch C).

Batch B (dbc6fbc): publish() held mx_ across the draw-fence poll
(worst case \~200 ms under the lock) and the RGA crop. prep_frame()
now runs on the pipeline thread before the lock; the critical
section covers only encode + mux. Readiness is gated by the atomic
active_ set by serve() under mx_. A/B vs the stashed baseline on
the same scene: identical timings (pool 1 \~49.5 ms, pool 3 \~95.4
ms) - the split is semantic, not a speed change.

Batch C (6535c60):
- Mux decoupled from the pipeline thread: send_frame clones each
  received packet into a 3-deep queue (pkt_mx_/pkt_cv_, separate
  from mx_ so network wakeups never touch the encode critical
  section; drop-oldest with a rate-limited note) and serve()
  drains it into the muxer. The pipeline thread never touches the
  network. pts is assigned in send_frame BEFORE the queue, so mux
  latency cannot shift VFR timings. send_frame() no longer takes
  the muxer context.
- Viewer gating (the standing rule: output only for a connected
  viewer, recognition never gates): publish_oldest() checks
  enc_->viewer_active() (new getter over active_) and
  preview_->viewer_connected() (new getter over connected_)
  before the GPU draw pass. With no viewers the draw+fence work
  is skipped and the encoder gate drops the frame. Both checks
  are per-frame atomics; a late joiner misses at most one frame
  of boxes. hdr_ capture moved with the mux into serve().

Verification (2026-11-03 evening):
- No-viewer run: no "header captured"/"viewer connected" lines,
  enc = 0.0 in every timing block, wall recovered to \~24-25 FPS.
- Viewer kill mid-run: "write failed: EIO" from the drain loop,
  "viewer gone", timing blocks on both sides smooth; no
  "packet queue full" events. Header repeat (39 bytes)
  reproduced from the drain loop.
- Reference in LIGHT conditions, both patches in: pool 1 sum
  39.5-40.1 ms, \~25 FPS, enc 0.0 (no viewer) / <=0.8 (viewer).
  All 2026-11-03 evening numbers are on the bottle-in-scene
  composition; cross-session comparisons need the same scene AND
  the same light (see the lighting note below).

LIGHTING AS A TEST VARIABLE (2026-11-03, corrective):
- Autoexposure ties the source frame rate to scene brightness:
  in darkness the source sat at the \~20 FPS pacing level and sum
  rose to \~49.5 (pool 1) / \~95.4 (pool 3); after the lights were
  turned on the SAME scene and pipeline give sum \~39.6-40.1 and
  wall \~25 FPS. The midday "regression" hunt (the bottle was
  blamed) was wrong - lighting explains it; the bottle
  explanation is superseded.
- The infer drop \~29 -> \~22 ms with the light on is not
  explained by the scene itself (int8 inference should not
  depend on frame content); working hypothesis: DVFS/governor
  pacing with rarer camera frames in the dark. UNVERIFIED; do
  not cite the two figures against each other until understood.
- Protocol note for future sessions: record the light state per
  run (or fix exposure) before comparing timings.

TIDY PASS (0693149, 2026-11-03 evening):
- mpp_decoder: NULL -> nullptr in 7 task-meta calls
  (modernize-use-nullptr); no behavior change.
- net_encoder: serve() exceeded the tidy size limit after
  batch C. Split: drain_queue() + mux_write() own the mux side
  (wait/pop loop, per-packet write with the IDR-prepend logic);
  run_session() owns one viewer-session iteration (transport
  setup, stream setup, teardown), moved verbatim with
  continue;/break; -> return;. serve() keeps the loop, the
  tail print and the 500 ms UDP backoff: \~270 -> 37 lines,
  run_session() 193, limit 200.
- Two uniform error-path deltas (never observed live):
  stream-setup failures share one 500 ms backoff, and the
  write_header path sleeps before the teardown.
- Verified: build clean, tidy clean on both files, viewer
  smoke (full run: connect -> header captured 39 bytes ->
  \~25 FPS -> clean EOF; kill run: write failed -> viewer gone
  -> enc=0.0 -> clean EOF, pipeline unaffected after the
  disconnect).

SUPERSEDED (2026-11-04, owner decision): the 2026-11-03
  "NOT split" verdict on run() (pipeline.cpp) and
  yolo_postprocess() is REVERSED -- both ARE to be refactored
  under the 200-line limit. Part of the refactor is already
  done in-tree WITHOUT a state record (the record was lost with
  the tidy_run.sh removal -- see below). Backlog (M6 — COMPLETED 2026-11-09): function splits completed across
  all translation units (including `Tracker::associate`), and `scripts/build.sh`
  enforces `scripts/tidy_run.sh` on every build (`0 findings` across all 21 `.cpp` files).

TIDY INFRASTRUCTURE (2026-11-03):
- build-tidy compiles without the board's -mtune=...cortex-a55
  (clang 11 rejects the dotted core-name form; tidy is a
  diagnostics pass, not codegen - board flags stay in
  build.sh).
- tidy_run.sh runs clang-tidy per file with per-file timeouts,
  logs under /tmp/tidy/.
- Patch-scripting lesson from this session: brace/count
  asserts must COMPUTE their delta from the patch strings, not
  carry a remembered constant - a stale constant failed twice
  before the computed form passed on the first try.

READABILITY PASS (post-tidy, 2026-11-03 evening):
- The pts ternary in send_frame (CFR/VFR with a hidden ts_base_
  side effect) -> packet_pts() guard-clause ladder; the
  receive_packet drain in send_frame -> pre-call + while
  ( ret >= 0 ) + post-loop error check; for(;;) headers replaced
  with real conditions where the exits are named: drain_queue ->
  while ( !quit_ && !error_ ), worker_loop -> while ( !quit_ ).
- camera: dequeue's poll EINTR retry folded into poll_ready()
  (xioctl-style); dequeue header while ( !have ) with named
  exits; teardown index loop -> range-based for (tidy
  modernize-loop-convert; first camera tidy pass, stale
  pre-patch finding).
- Verified: build clean, tidy clean on net_encoder/camera/
  mpp_decoder, viewer smoke: header 39 bytes, sum 39.4-39.8
  ms \~25 FPS, clean EOF; pts path unchanged.
- Patch-scripting lesson, second half: brace braces '{}' of
  declarations count too - a hand-written delta missed the
  initializer and the computed check failed before write.
  Rule extended: no hand-written counters at all; every delta
  comes from counting the patch strings.


## Trail session (2026-11-04): M3.11 verification, exit Bus error, tracker notes

- GitHub incident (2026-11-04): a git push failed for \~1 h with
  "Permission denied (publickey)" on BOTH ssh 22 and ssh.github.com
  443 while the same key worked minutes earlier -- githubstatus.com
  carried "Incident with Pull Requests, Git Operations and Issues",
  Git Operations Degraded (09:49-11:00 UTC window). The local SSH
  setup was innocent; the push succeeded once the incident cleared.
  Protocol: with an unchanged key and a sudden publickey refusal,
  check githubstatus.com FIRST.
- Bus error on exit (CLOSED 2026-11-09): one
  3000-frame run on 2026-11-04 (h264 pull; viewer connected \~f60,
  gone \~f1020) printed "Bus error" AFTER "Processed 3000 frames" --
  teardown phase, past the main loop. Closed by 6fa82ac (MppDecoder
  port task meta strip before/after reset) and 3912b2b (NetEncoder
  preallocated 8-slot AVPacket ring buffer drained before
  avcodec_free_context). Re-verified 2026-11-09 on a 600-frame
  --pool 3 --net --net-h264 run with 3 viewer connect/disconnect
  cycles and a 20x teardown stress loop: exit 0, clean drain.
- Tracker phantom velocities (OPEN, cosmetic): during miss streaks
  Kalman coasting lets cx/cy/vx/vy run far off-frame (observed
  v=-926.76 px/s, c=(-6.9, 479.3); id churn 1->3->5->7->9->...->21
  across the 3000-frame run -- a returning person fails the IoU
  match and gets a new id). The trail is unaffected
  (out-of-tensor points are clipped at the border check). Backlog:
  VERIFIED & CLOSED 2026-11-09: `Traj::push` runs ONLY on `measure()` and
  `spawn()` (never during `predict()` / coasting); velocity is clamped
  (`kVClampPxs = 500`), decays per miss (`kMissVDrop = 90`), and `predict()`
  stops coasting position once `t.miss >= 2`.
- Trail verification (M3.11): timing unchanged (post 0.7-1.1 ms,
  sum \~86.5 ms, 25.0 FPS); slow walkers produce a near-continuous
  dashed line with stride 4 + 4 px dedup; the dark-red palette
  entry reads on white walls.


## M6 closure (2026-11-04): run/publish_oldest split, trail buffer overflow fix

Commit 92bfa25 (also carries the trail-buffer fix and the frame_dispatch
param-name alignment; see the two lessons below on why the fixes share
the commit).

- Tidy: 0 findings on the whole tree (11 files). Both >20-variable
  offenders are split by VERBATIM moves (rule: no behavior change):
  run() -> handle_camera_failure() (reconnect loop; reconnects/
  warmup_left promoted to members reconnects_/warmup_left_),
  acquire_slot() (claim-or-drain scan), frame_dispatch() (RGA +
  cross-check + dispatch); publish_oldest() -> fill_gpu_boxes()
  (det boxes + trails), draw_and_publish() (viewer-gated draw/encode;
  gate conditions inverted to an early return, same semantics).
- Live verification (3000 frames, pool 3, h264 pull, viewer attached
  from \~f75 to \~f2400): 24.8 FPS steady, sum \~86.5 ms, tracks up to
  pts=300 (ring saturation), no crash; viewer disconnect mid-run
  handled cleanly (recognition kept running, enc -> 0.0).
- PRE-EXISTING BUG found by the live run (NOT caused by the
  refactor): the trail path passed dst_cap=20 to
  Tracker::recent_points with a samp[16] buffer. The function trusts
  dst_cap and writes up to 20 TrajPoints past the array; with n>=61
  history points the stride-4 sample yields 16+ entries and the
  stack (incl. the return address) is clobbered -> SIGSEGV with a
  garbled PC (two floats glued: 0x0023900043ad7c00). Crash window
  \~frames 90-120 with a confirmed track. Fixed by aligning the
  buffer with the documented capacity: samp[20]. Root cause of the
  previous invisibility: earlier live runs never kept a track alive
  long enough to reach 61+ history points.
- gdb note: the crash reproduces under gdb, but the production
  binary had no -g (build.sh re-runs CMake and overwrites a manual
  -DCMAKE_BUILD_TYPE=RelWithDebInfo). The diagnosis was made without
  a backtrace; if gdb is needed next time, fix the build type in
  build.sh/CMakeLists, not on the command line.

Lessons (this session):
1. Patch-script dedup check "new in src" is INVALID when the
   replacement text equals an anchor: the 13b removal was silently
   skipped ("already: policy-block-out") and left dead locals (4
   unused-variable warnings caught them). Acceptance test per patch:
   clean build, zero warnings.
2. Long pastes with backslash+bracket sequences break in the chat
   renderer; split patches into <=5 pieces and verify with
   py_compile before running.
3. When renaming a variable during a verbatim move, grep the whole
   function body BEFORE building -- the compiler catches only
   "not declared", not a missed second occurrence (patch15 needed
   patch15b for the dispatch() call).
4. A buffer-size vs capacity-parameter mismatch is invisible to the
   compiler and to tidy -- only a live run with a long track history
   catches it. Buffer/capacity API contracts deserve an assert or a
   span (Tracker::recent_points is the template case).
5. Patch anchors must be read from the actual file bytes, not
   reconstructed from memory: a wrapped line made the one-line tail
   anchor miss (patch16 -> 16b), the same failure class as lesson 3.


## fp16-reference check, v5, DAY half (2026-11-04, closed): v5 vs fp16

Protocol: live camera /dev/video20, 1280x960, one static scene, one
session (\~14:05 CET, daylight, auto exposure; light not touched between
the runs), 600 frames each, conf 0.25, --core 7, pool 1, viewer
attached (fp16's viewer dropped at \~f465 -- handled, recognition
unaffected), box-logs: misc/v5_live_day.csv, misc/fp16_live_day.csv.
Order: v5 -> fp16. Scene NOTE: the "bowl" label (wide low object,
x\~325, 48x31 px) is the BLUE VASE again (COCO bowl/vase ambiguity,
visually confirmed by the owner 2026-11-04; the object MOVED since
the night session where it sat at x\~378 -- position-specific, same
object). No "vase" class appeared today; the tall narrow object at
x\~384 reads as "bottle" consistently. The scene composition differs
from the 11-01 night session (bottle at x\~384 day vs x\~444 night) --
cross-session comparisons are orientation only; the intra-pair day
comparison is fully valid.

Performance (intra-pair, valid):
- infer: v5 23.5-23.8 ms vs fp16 27.4-27.5 ms (\~15% int8 gain; the
  night figure was \~20% -- cross-session, do not cite against).
- sum 39.7-40.1 ms / \~25.2 FPS BOTH runs; wall 24.35 vs 24.28 FPS --
  source-bound, pipeline parity confirmed.
- PACING LESSON for the registry: cam-wait mirrors the infer delta
  (v5 cam 12.8-13.6 ms vs fp16 8.2-8.3 ms -- exactly the infer gap);
  under CFR pacing the sum is a pacing constant, not a load metric.
  Load is visible in infer (and the mirrored cam), NOT in sum/FPS.
  The registry row of this lesson was moved to the "Pure-infer figure
  registry" table above (dated 2026-11-04).

Detections (every 15th frame, 40 samples; CSV on board for full pass):
| object         | v5 (int8)      | fp16           | delta   | presence v5/fp16 |
|----------------|----------------|----------------|---------|------------------|
| chair          | 0.81-0.84      | 0.84-0.86      | \~-0.02  | 100%/100%        |
| potted plant   | 0.73-0.80      | 0.76-0.83      | \~-0.03  | 100%/100%        |
| bowl (= blue vase) | 0.51-0.63  | 0.58-0.66      | \~-0.03  | 100%/100%        |
| bottle         | 0.25-0.44      | 0.27-0.55      | \~-0.13  | 32/40 vs 39/40   |

- The mmse small-object signature SHRANK on the day profile: bowl gap
  \~-0.03 (night \~-0.07, old four-way \~-0.15). v5 tracks the fp16
  reference closer than its predecessors.
- NEW FINDING: bottle presence gap (80% vs 98%). All 8 v5 drops sit ON
  the 0.25 threshold (conf dips to 0.25-0.26 immediately before each
  drop, visible in the frame reports) -- threshold-edge flicker, the
  same class as the night 3/40 vase drops, but a wider presence gap.
  Not a blindness: no detection was lost at conf >= 0.30.
- No phantoms, no empty frames in either run.

VERDICT: M2.6 (fp16-reference check) CLOSES 2026-11-04 -- v5 == fp16
on the day profile for the main object set (chair/potted plant/blue
vase at 100% presence, deltas -0.02..-0.03); the only material gap is
bottle (mean -0.13, presence 80% vs 98%), entirely inside the
threshold band. Working model unchanged: int8_mmse_v5. Bottle-gap
attribution (mmse-branch vs v5-specific) NOT RUN by owner decision
(v4 optional probe skipped); recorded as a v5 observation.
\n
## 2026-11-04 14:45 CET -- tracker coasting fix + tidy gate (patch19/19b)

FIX (id churn / phantom velocity, backlog item from the morning log):
- Hypothesis #1 (trail) REFUTED: traj.push sits only in measure() and
  spawn() -- FACTS only, the trail was never fed predicted points
  (in-code comment confirms the design was deliberate).
- Real cause: Kalman COASTING. During a miss streak the predict step
  keeps extrapolating v; at v=-926 px/s the predicted box leaves the
  frame, and the returning person fails the IoU gate -> new id
  (chain 1,3,5,...,21). dt was already clamped both ways -- not the
  culprit.
- Fix (patch19): kVClampPxs=500 clamp in kf_update (post-correction,
  bounds both wild measurements and accumulated coasting) +
  kMissVDrop=90 per-miss velocity decay (x0.90/tick) in the miss
  branch: no measurement -> trust extrapolation less. After
  kMaxMiss=15 ticks the residual is \~0.2 of the original speed, so
  brief occlusions still re-associate by IoU.
- Live 900-frame run: max |v| exactly 500.00 px/s -- the clamp caught
  a partial-box spike in action (was -926 pre-patch); coasting decays
  visibly (v=(0.6,-46.5) after a miss streak); id=5 held 240 frames
  through walking, crouching and partial occlusion. Gaps longer than
  kMaxMiss spawned new ids -- legitimate behavior, not churn.
- LESSON: damp the predictor, not the trail.

BUILD INFRA (tidy gate, per owner request "tidy in every build"):
- scripts/tidy_run.sh: DB switched build-tidy -> build (fresh
  compile_commands on every build.sh run, no stale-second-base trap);
  GCC big.LITTLE flag stripped into a per-run DB copy (clang rejects
  -mtune=cortex-a76.cortex-a55 -> rc=1 on all 11 files); now fails
  with exit 1 on any finding or hang (was: log-only).
- scripts/build.sh: tidy gate runs after build (SKIP_TIDY=1 escape
  for quick iteration); BUILD_TYPE env override (default Release) --
  closes the M6 lesson-4 gdb trap (manual -DCMAKE_BUILD_TYPE was
  overwritten every run). First full run ends "tidy: PASS (0
  findings)" on 11 files, zero compiler warnings.
- One-liner fixes during bring-up: mkdir -p for the per-run DB copy
  dir (python failed, tidy ran on a nonexistent DB -> rc=1 again).

PROCESS LESSON: nested heredocs need DISTINCT terminators (outer
OUTEREOF vs inner PYEOF). Same-terminator nesting silently ends the
outer heredoc at the inner terminator -- the rest of the script
leaks into the shell prompt and nothing executes (caught in-terminal
2026-11-04 before any damage; fix: always vary terminators).

BACKLOG NEW ITEM: track dedupe. A single person detection can spawn
a tentative track near an alive unmatched track (ghost id=4 beside
id=5 at track 630, pts=6, dead by 645; same pattern at 135 with
id=1/id=2). Likely path: partial/low-conf box fails the IoU gate vs
the coasting track, then spawns. Candidate fix: gate spawn by
proximity to any alive track (IoU > 0 or center distance < \~0.5*bw
of the existing track).

NEXT (candidate): short-gap survival probe -- quick dip behind the
pedestal (< 15 frames, \~0.6 s) to directly confirm re-association;
today's gaps were all longer than kMaxMiss, so survival is confirmed
only indirectly (via decayed velocities). Then M3.12 planning.

Short-gap probe (run2, 14:47): INCONCLUSIVE for the < kMaxMiss case.
All observed gaps were >= \~15 frames (track-report holes at
300->465, 585->660, 720->765, 885->960, 1020->1125) -- approach
distance made clean 0.4-0.6 s dips impossible (person fills the
frame near the camera; the "dip" is a frame exit, seconds long).
Positive results: clamp caught two wild spikes at exactly 500.00
px/s (tracks 990/1005, close-range partial boxes); id=5 held 120
frames through close-range partial occlusion (66x507 -> 392x640
boxes); no stale-track theft after long gaps (all new ids
legitimate); no ghost duplicates this run. REMAINING: short-gap
survival test must start standing NEXT to the pedestal, not
approaching it.

## Audit fixes, batch of 7 (2026-11-07..08): committed dc84c6c

Audit outcome fixes, one commit: 8 files, +245/-56. What/why/verification:

1. NetEncoder DRM pool -> RkmppDrmPool<N> RAII sub-object
   (net_encoder.hpp/.cpp). The former stepwise buf_group_/bufs_ members
   leaked the whole pool whenever the owning ctor threw after the pool
   allocation (avcodec_open2 / av_frame_alloc paths). A fully
   constructed sub-object is destroyed even when the owner's ctor
   throws -- the leak path is structurally gone. Verified: probe codec
   name ("h264_rkmpp_probe") -> loud "Fatal: net encoder: h264_rkmpp
   not found", no MPP leak traces in the log; normal runs unchanged.
   NOT run: valgrind (accepted gap).

2. Pipeline ctor: source start after workers_ is exception-guarded
   (pipeline.cpp). CameraV4L2::start() throws on STREAMON failure;
   unwinding past started workers_ would destroy joinable threads
   (std::terminate). Now: catch -> bounded recover() retries (5 x 1 s,
   the full reconnect path) -> on exhaustion, no rethrow; run()'s
   recovery ladder takes over (first dequeue fails EIO/ENODEV).
   Verified with a forced-throw probe in start(): caught, recovered on
   attempt 1 (recover() rebuilds the source completely -- frames
   resumed; warm-up discard ran), clean Ctrl-C shutdown. The exhaustion
   branch is covered by the same handle_source_failure() path that is
   live-proven by replug tests; NOT force-tested separately (would
   require a second probe in setup_device).

3. Tracker association gate restored to kIoUGate (30) (tracker.cpp).
   Association tested kSpawnDedupeGate (15); kIoUGate had no other
   reader anywhere -- the header contract ("min IoU x100 to accept a
   match") was silently false (comment/code desync). Spawn dedupe keeps
   its laxer half-gate (15): its documented job is catching duplicates
   that failed a stricter gate (size gate on partial boxes, edge IoU
   jitter). Verified live: tracks stable, no id churn, dedupe
   unchanged; at observed speeds (\~11 px/frame) inter-frame IoU is
   \~0.94, far above the 0.30 gate, so the only behavioral change is in
   the IoU 0.15-0.30 dead zone (a ghost spawn becomes a dedupe drop).

4. CPU draw parity (pipeline.cpp draw_boxes_cpu): fully off-screen
   boxes skipped (the GPU viewport clips them), degenerate (< 1 px)
   boxes skipped (the GPU discard; the CPU path used to paint them as
   a line), pixel span floor()/ceil()-1 per the rasterizer rule (the
   former truncation ran one pixel short on right/bottom edges),
   fallback log corrected "RGA fallback" -> "CPU fallback". <cmath>
   added. Verified by A/B reasoning against the GPU path semantics;
   live A/B (--cpu-draw vs GPU) optional, not run this session.

5. Trail fade alpha honored on BOTH draw paths. fill_gpu_boxes already
   computed alpha (255..60 for trails, 255 for detections); the CPU
   put() ignored it and the GPU drew with blending disabled into an
   RGB888 FBO (alpha unreachable). Now: Porter-Duff over on the CPU
   path (out = (src*a + dst*(255-a) + 127)/255; a >= 255 keeps the
   opaque write -- detections render byte-identical); GL blending on
   the GPU path (GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA; the context
   belongs to the drawer alone). Verified live: fade visible on both
   paths (viewer attached). AUDIT CORRECTION: there is NO thickness
   field in GpuBox -- the audit's "dead thickness field" claim was
   wrong; outline width stays the 1-px constant on both branches
   (documented decision, owner confirmed; no code change).

6. --frames: values < 1 rejected loudly (main.cpp), exit 2 with an
   "expected >= 1" hint, same policy as --cal. Former --frames 0 fell
   through to an empty run() loop and exited 1 silently. Verified:
   0 and -5 -> exit 2 with the hint; --help shows the range.

7. --frames default = run until Ctrl-C (pipeline.hpp frames = 0;
   pipeline.cpp loop condition; main.cpp help line). 0 = no frame
   budget: run until the SIGINT/SIGTERM flag, then the normal
   drain/summary path. Verified live: a run without --frames crossed
   the former 300-frame default and ended only on Ctrl-C (516 frames,
   clean drain, exit 0); --frames 300 keeps the bounded behavior.
   Known edge: Ctrl-C with zero processed frames exits 1 (pre-existing
   main() semantics, recorded knowingly).

PATCH LESSON (session note, 2026-11-08): the 2026-11-03 rule "no
hand-written counters; every delta comes from counting the patch
strings" was violated three times this session -- post-check counts
were hand-counted (ignored doc-comment mentions, ignored the patch's
own replacement text) and aborted three times before the final
mechanical form passed on the first try. The lesson stands; next
patch scripts compute expectations from the replacement strings
directly.

## Parameter layer decomposition (2026-11-08): OptionRegistry + ConfigFileLoader

Commits: 5e1ab67 (M3.6.1: option registry), 85cff49 (M3.6.2: INI
config-file layer). The parameter layer extracted from main.cpp
(2026-11-08, M3.6) is re-decomposed into single-responsibility
modules:

- include/option_registry.hpp + src/option_registry.cpp --
  OptionRegistry: one table of names, ranges and error texts; the
  argv loop and the INI handler both validate through it. Held as a
  member of CliOptions; the handler receives it via CfgFileCtx, not
  through a file-scope global.
- The one 258-line table literal in the ctor tripped
  readability-function-size (threshold 200): rows are split into
  four group builders (flags/source/run/preview) and the ctor merges
  them (std::map::merge relinks nodes, no copies; --help keeps the
  sorted listing). NOLINT rejected: a suppressed oversized function
  stays oversized and hides itself.
- include/config_file.hpp + src/config_file.cpp -- ConfigFileLoader,
  load(path, cfg) const; the handler, key normalization (leading
  dashes, '_' -> '-') and flag truthiness (true/yes/on/1) are local
  helpers of the new TU. cli.cpp keeps no anonymous namespace:
  orchestration only (pre-pass, argv loop, cross-field checks).
- Semantics unchanged: flat key = value; sections and a nested
  --config are loud errors; handler convention 0 = error / nonzero =
  success; ini_parse rc (-1 open, -2 OOM, else first-error line)
  reported verbatim; precedence defaults < config file < CLI.
- Verification: final full gate PASS (15 files, 0 findings,
  hangs/errors: none). Disposable fix scripts removed; *.bak joined
  .gitignore.

12a failure history (patch-scripting, 2026-11-08):
- 12a run 1 WROTE a corrupted cli.cpp: the table-block splice took
  byte indices BEFORE the replacement loop; replacements shrink the
  text, so stale indices spliced mid-line. The read-backs passed on
  the mangled file -- they checked only the ABSENCE of the moved
  symbols, which live inside the deleted block. The build caught it
  (the only guard of that class); restored from .bak, nothing
  committed. Fix: indices computed after the replacements +
  integrity checks on the KEPT region (validate() intact, all 3
  loud rejections counted).
- 12a runs 2-3 (fix scripts aborting on CORRECT input): uniqueness
  anchors counted bare names that legitimately recur -- "--net-src"
  also sits inside its own value_error call, the builder names also
  sit at the ctor call site. Fix: anchor on the entity's site
  (table-row opening form, builder definition line), count on the
  site. Same class as the PATCH LESSON above; two more instances.

11g lesson (same day, pre-12a): both handler-convention bugs were
written from memory while the truth sat in externals/inih/ini.h; the
full gate caught them only on a functional run. Open the vendored
header BEFORE writing its handler.

SESSION LESSON (2026-11-08, extends PATCH LESSON above): "absence of
the deleted" is not "integrity of the kept". A post-check must verify
the SURVIVING region by its own anchors (definitions, semantic-unit
counts), not only that the removed text is gone. A name the code
legitimately repeats (definition + call site, an option name inside
its own error text) must never serve as a uniqueness anchor -- anchor
on the site, count on the site.

## 2026-11-08 03:45 CET -- M3.6: include-graph revision (packages A-E, patches 13a-13f)

Five packages of the header-include revision; each package: a
byte-level patch script with the abort-before-write discipline, the
full gate (build + tidy over 15 TU, 0 findings), a commit. Commits:
c02713a (config/ move), c00b8f5 (Timings out of pipeline.hpp),
a797e82 (package B), dfd753b (package C), ae512f2 (package D),
d3becff (package E).

Results:
- config/ subdirectories: include/config + src/config (cli,
  option_registry, config_file); CMake + the tidy enumeration
  re-pointed (see the 13a lesson below).
- pipeline.hpp (the hub): -5 system headers. <iostream>/<iomanip>/
  <chrono> left with Timings -> include/timings.hpp (verbatim,
  uniformly de-indented); <mutex>/<condition_variable> were never
  used by the header itself (Slot owns them via slot_ring.hpp);
  pipeline.cpp takes explicit includes for what it uses directly.
  17 project includes remain -- all value members of Pipeline
  (composition root, legitimate full types).
- yolo_postprocess.hpp: rga_resizer.hpp -> struct LbGeom; forward
  declaration (the RknnEngine precedent already in the file); the
  cpp takes the direct include.
- slot_ring.hpp: rknn_engine.hpp -> class RknnEngine; (Slot::eng is
  a pointer, never dereferenced here). rga_resizer.hpp ADDED:
  Slot::lb is an LbGeom BY VALUE, and since 13c the full type was
  supplied only through the pipeline.hpp include ORDER -- a silent
  fragility the compiler cannot see.
- camera_v4l2.hpp drops <linux/videodev2.h> (no v4l2 type in the
  header); mpp_decoder.hpp drops <rockchip/mpp_meta.h> (no MppMeta
  in the class); net_encoder.hpp drops <libdrm/drm_fourcc.h>
  (type-only use of AVDRMFrameDescriptor; the DRM_FORMAT constants
  are the cpp's business). Three transitive suppliers re-fed by
  direct includes: yolo_postprocess.cpp (rga_resizer), pipeline.cpp
  (videodev2.h), net_encoder.cpp (drm_fourcc).
- Guards: the LbGeom / token->provider include-closure check,
  pre/post, with an override map over in-memory texts; generalized
  per package (v4l2, mpp_meta, drm_fourcc -- both the libdrm/ and
  the drm/ spellings accepted).

Verdicts recorded (do not re-derive):
- optional -> unique_ptr in Pipeline: DECLINED. optional constructs
  in place (no-heap style); \~6 emplace sites vs dozens of arrow
  accesses in race-sensitive gating code; the gain is 4 of 17 hub
  includes while the other 13 are legitimate value members.
- cal_dumper.hpp / dma_sync.hpp: header-only BY DESIGN (documented
  in their headers; one call site / trivial RAII) -- not churned.
- box_mapper.hpp / box_smoother.hpp: includes legitimate (inline
  bodies, value members); slimming them needs body extraction to
  .cpp -- backlog, not include-graph cosmetics.
- gpu_box_drawer.hpp gl2ext.h: candidate only (GLeglImageOES
  ownership varies across GLES header sets) -- on-target
  verification is the backlog, not a night patch.
- Clean exemplars: pod_list.hpp, rga_resizer.hpp (zero includes,
  the LbGeom provider), frame_trace.hpp, console_reporter.hpp,
  net_preview.hpp, net_mjpeg_source.hpp, av_common.hpp.

Patch-scripting lessons (2026-11-08, the M3.6 series; extends the
SESSION LESSON above):
1. A FIXES table must be covered by application 100%: dead entries
   plus a "rewritten" summary = silent rot; the compiler caught it
   (13a). Follow-up: a file move requires updating every
   file-enumeration system (CMake, gate globs) -- a flat src/*.cpp
   glob silently drops the re-homed TU.
2. A verbatim block is EXTRACTED from the actual file bytes, never
   transcribed into the patch: a hand-built block aborted on 0
   matches over one trailing-newline difference (13b v1); the moved
   text is regenerated by a uniform de-indent with token counts
   verified before and after.
3. Post-check counters must account for the patch's OWN added text:
   the include comment naming "Timings" was a second occurrence of
   the anchored name, and the member check aborted on the patch's
   own comment (13b v2). Anchor on the entity's site -- the same
   rule as the SESSION LESSON, one level deeper.
4. Stale-bytes, closed on the third strike: a post-guard is valid
   only if its WHOLE chain (the type scan AND every dependency of
   the computation, including the include-closure walk) feeds on
   the same in-memory bytes; each iteration found the hole one link
   deeper (13c: a vacuous disk-read post-guard; 13d: the closure
   re-read from disk; fix_13d: the override map threaded through
   both).
5. Patch helper functions are transcribed no better than blocks:
   resolve() lost "return cand" in a from-memory rewrite and the
   closure walk silently visited only the file itself (13f: a false
   pre-guard violation; the abort-before-write held). A one-function
   rewrite deserves a one-function test.

Notable aborts (all before any write, as designed): 13b v1 on the
Timings scan firing at include/frame_trace.hpp -- a STALE COMMENT
("Pipeline::Timings::add"), resolved by updating the comments, not
by weakening the scan; comments rot like includes. 13e: the
post-guard surfaced pipeline.cpp (a real transitive consumer of
videodev2.h) BEFORE the write, exactly as predicted.

Closed:
- Live `[timing]` format verified across post-refactor runs.
- `BoxMapper` and `BoxSmoother` bodies extracted into `src/box_mapper.cpp` and `src/box_smoother.cpp`; `<GLES2/gl2ext.h>` in `include/gpu_box_drawer.hpp` is required for `GLeglImageOES` (`/usr/include/GLES2/gl2ext.h:258`).

## 2026-11-09 -- Full P0/P1/P2 audit pass (fix/audit-p0)

Complete codebase & documentation audit across four criteria
(consistency, hidden bugs/UB, architecture/size, C++/OOP rules):

- Teardown & lifetime safety (P0): NetEncoder drains/unrefs the
  preallocated 8-slot AVPacket ring (3912b2b) BEFORE avcodec_free_context
  (closing the rkmpp packet/meta teardown race and exit Bus error);
  NetEncoder ctor guards avformat_network_deinit() and worker thread
  launch on all throw paths; NetPreview locks mx_ across open/close,
  sets rw_timeout on the client socket and drops the double close.
- Format & DMA cache coherency (P0): MppDecoder propagates the
  detected chroma format (YUV420SP vs YUV422SP) into RgaResizer;
  ARM64 cache maintenance (dc cvac / dc civac) + DmaSync brackets
  cover CPU tensor/pool gray-128 init, draw_boxes_cpu, CalDumper
  and NetPreview reads.
- Exact LbGeom band clamping (P1): fill_gpu_boxes takes const LbGeom&
  and clamps both detections and trajectory trails to [left, left+w]
  x [top, top+h] instead of assuming symmetric (model_w - lb_left)
  margins.
- Zero-heap tables & rule alignment (P2): find_usb_capture_node
  replaces std::map with a stack std::array<int, 64> (zero heap in
  recovery); OptionRegistry replaces std::map and the 4 group-builder
  functions with a sorted 23-entry std::array<Entry, 23> (no <map>
  remains anywhere in the tree); include order (<...> before "...")
  and header layout (methods before data in separate visibility
  blocks) aligned across all headers and TUs. Tidy: PASS (0 findings).


## Post-audit refactor & auto-geometry pass (2026-11-09)

Six follow-up items closed on `fix/audit-p0` after the P0/P1/P2 audit:

1. Hardware FP16 decode (`src/yolo_postprocess.cpp`): replaced the
   25-line software bit-manipulation `fp16_to_fp32(uint16_t)` with a
   direct `std::memcpy` into ARMv8.2-A `__fp16` (`fcvt s0, h0` on
   Cortex-A76, branchless).
2. Unified table-driven option dispatch (`include/config/option_registry.h`,
   `src/config/option_registry.cpp`, `src/config/cli.cpp`,
   `src/config/config_file.cpp`): added `ApplyFn` callback to
   `OptionRegistry::Entry` and `OptionRegistry::apply()`. Removed the
   two duplicated \~100-line `if / else if` ladders from `cli.cpp` and
   `config_file.cpp` (project rule: branch tables over if-chains).
3. Zero per-frame heap allocations in `NetEncoder::prep_frame()`
   (`include/rkmpp_drm_pool.hpp`, `src/net_encoder.cpp`): `RkmppDrmPool`
   preallocates persistent `AVBufferRef*` wrappers at pool init and
   `prep_frame()` rebinds `frame_->buf[0]` without calling
   `av_buffer_create()` on every encoded frame.
4. Extracted `TcpPullServer` (`include/tcp_pull_server.hpp`,
   `src/tcp_pull_server.cpp`): consolidated the duplicated TCP pull
   listener (`socket`, `SO_REUSEADDR`, `bind`, `listen`, `poll`,
   `accept4`, `TCP_NODELAY`, `SO_SNDBUF`, `SO_SNDTIMEO`) and custom
   32 KiB `AVIOContext` lifecycle out of `NetEncoder` and `NetPreview`;
   `include/av_common.hpp` restored to its pure FFmpeg error helper role.
5. Structural JPEG marker validation (`src/net_mjpeg_source.cpp`,
   `src/mpp_decoder.cpp`): `jpeg_frame_complete()` walks JPEG segments
   by their 2-byte big-endian length up to `SOS (0xFFDA)` (skipping
   `APP1` EXIF thumbnails that carry embedded `FFD8..FFD9` pairs) and
   verifies the trailing `EOI (0xFFD9)`. `MppDecoder::make_packet()`
   scans up to `SOS` across the full packet buffer and checks all three
   `SOF0`/`SOF2` components (`Y=2x2`, `Cb=1x1`, `Cr=1x1`).
6. Abolished `--w` and `--h` (`cam_w` / `cam_h`); automatic source
   geometry: `CameraV4L2` adopts negotiated `VIDIOC_G_FMT` dimensions at
   startup (locking them across mid-run reconnects), while
   `NetMjpegSource::setup_device()` primes frame 0 and extracts stream
   dimensions from its `SOFn` header before `MppDecoder`, `RgaResizer`
   and `NetEncoder` initialize (`kOptionCount` 23 -> 21).
   Live verification (phone IP Webcam stream, `--net-src
   http://192.168.1.2:8080/video --net --net-h264 --net-fps 0 --pool 3`,
   portrait `720x1280` 4:2:0): auto-detected `720x1280` on connect,
   `420SP` decode path selected, letterbox band `x=[140,500) y=[0,640)`
   -> `368x640` h264 stream, \~30.5-31.6 FPS wall, detections and
   Kalman tracks verified live in `mpv`.

## 2026-11-10 -- P3 deduplication, M5/M5.1-M5.4 closure & OverlaySink

1. Phase P3 deduplication & encapsulation (`d7591de`):
   - `include/jpeg_probe.hpp`: unified structural JPEG marker walk (`probe_jpeg_sof`) shared by `NetMjpegSource` and `MppDecoder`.
   - `include/box_math.hpp`: unified `box_iou` (xywh) and `box_iou_corners` (NMS) shared by `yolo_postprocess`, `BoxSmoother` and `Tracker`.
   - Encapsulated `DmaSync` and `PubFifo` data members into `private:`; cleaned up FFmpeg forward declarations.
2. M5 + M5.1-M5.4 multi-source closure (`59e405e`):
   - `Pipeline::SourceSlot` owns per-source `MppDecoder`, `BoxSmoother`, `Tracker`, `LbGeom` and `aux_fd`; `Slot` carries `src_idx`, `src_w`, `src_h`; `ConsoleReporter` prints `s<src_idx>` when `nsrc > 1`.
   - M5.1: `NetEncoder::publish` / `prep_frame` accept per-frame `Slot::lb`, letterbox mixed aspects via `band_geom` and refill NV12 bars with gray 128 on geometry changes.
   - M5.2: `Pipeline::frame_dispatch` refills the NPU input tensor with gray 128 whenever a slot switches between sources with different `LbGeom`.
   - M5.3: `Pipeline::pool_discard(int src_idx)` drops only in-flight slots of the recovering source while preserving healthy neighbors in `pub_`.
   - M5.4: `NetPreview` honours `--net-fps` pacing (`pace_fps_` / `next_send_us_`) and `OverlaySink::draw_and_publish` accounts `preview_->publish()` in `enc_ms`. Live 3-way A/B attributed `--pool 3` single-camera `infer ~45.6 ms` to single-core NPU pinning (1/2/4) at low DVFS load (drops to `~30.2-32.0 ms` under dual-camera `~50.5 FPS` load).
3. Pipeline decomposition (`OverlaySink`):
   - Extracted `include/overlay_sink.hpp` + `src/overlay_sink.cpp` (`NetPreview`, `NetEncoder`, `GpuBoxDrawer`, `GpuBoxList`, `draw_boxes_cpu`) out of `Pipeline` (`src/pipeline.cpp` -225 lines); `fill_gpu_boxes` clears `boxes` at entry per the preallocated buffer contract.
4. M5 Multi-view Side-by-Side / Grid in `NetEncoder`:
   - `RkmppDrmPool<4>` holds 3 ring buffers + 1 persistent composite NV12 buffer (`pool_.buf[3]`); `nsrc == 2` encodes `1280x480` (`2x1` tiles of `640x480`), `nsrc == 3` encodes `1280x960` (`2x2` tiles of `640x480`), `nsrc == 1` keeps the 1:1 native band.
   - Verified live (3000 frames, 1280x960 V4L2 + 720x1280 NetMjpeg, `--pool 3 --net --net-h264 --net-fps 0 --net-bitrate 3000`): `enc = 0.9-1.3 ms` with viewer attached (`0.0 ms` without viewer), clean EOF drain.
5. Non-blocking multi-camera scheduling & TCP backlog drain (Step 6):
   - Added `timeout_ms` to `CameraV4L2::dequeue` and `NetMjpegSource::dequeue` (`EAGAIN` when no frame is ready); `Pipeline::dequeue_next_source` polls all sources round-robin (`0 ms` then `2 ms`) with a per-source 2 s watchdog (`SourceSlot::last_ok_tp`).
   - `NetMjpegSource::start()` drains frames accumulated in the TCP socket during `Pipeline` constructor init, and `read_latest_part()` skips burst-queued stale frames so the HTTP MJPEG stream stays at the live edge.
   - Verified live over 3000 frames (2 runs, viewer connect/disconnect/reconnect): throughput rose from `39.81 FPS` to **`51.83 FPS`** (`Processed 3000 frames in 57.886 s`, `cam = 13.4-17.1 ms`, `infer = 27.7-33.9 ms`, `enc = 1.0-1.7 ms`), eliminating the 30-FPS network camera's TCP lag and freezes.
   - Raised `NetEncoder::kPktQDepth` from `8` to `32` and coalesced `< 20 ms` back-to-back multi-view encodes (while updating the composite canvas tile on every frame) to prevent `200 ms` Wi-Fi `mux_write` stalls from overflowing the packet queue and triggering forced-IDR cascades.
6. Multi-view synchronization, glass-to-glass latency & artifact hardening (Step 7):
   - `NetMjpegSource`: raised `kSockBuf` from `32 KiB` to `256 KiB` and upgraded `has_buffered_header()` to require the complete JPEG payload (`Content-Length` bytes or closing boundary) in `sock_` before reporting ready, eliminating mid-frame Wi-Fi `net_fill(2000)` stalls in `Pipeline::run()`; incomplete/corrupt JPEG frames are dropped with `EAGAIN` + log before `MppDecoder::decode()` (preventing full-tile cyan YUV decode flashes).
   - `CameraV4L2::dequeue`: drains any newer ready buffers (`poll_ready(0)`) so the 4-buffer V4L2 ring never accumulates queue lag relative to `NetMjpegSource`.
   - `Pipeline`: added `drain_done_slots()` so finished NPU slots (`Slot::DONE`) are published immediately during source polling instead of waiting for `pub_.size() == npool_`, and stamped `ts_us` at actual frame dequeue time `t1` rather than pre-poll `t0`.
   - `GpuBoxDrawer` / `OverlaySink` / `NetEncoder`: added `glBindFramebuffer(GL_FRAMEBUFFER, 0); glFlush();` at the end of `draw_slot()`, switched `OverlaySink` to `drawer_->sync_cpu()` (`EGL_SYNC_FLUSH_COMMANDS_BIT_KHR`) and skipped draw/sync when `boxes_.n == 0` (eliminating all `draw fence wait failed` timeouts and cutting `enc=` from `1.0-1.6 ms` to `0.6-0.9 ms`); set multi-view CBR `nom_fps = 25 * nsrc_`, enforced monotonic VFR PTS (`last_pts_`), and made VFR coalescing adaptive (`4 ms` normal, `20 ms` when `pkt_count_ >= 4`).
   - Verified live over 3000 frames (`multiview_async_paced_3000.log`): `Processed 3000 frames in 60.302 s -> 49.749 FPS`, `enc = 0.6-0.9 ms`, `0` draw-fence timeouts, `0` corrupt-frame flashes, `0` packet drops, clean EOF drain.


## NO SIGNAL idle stream (2026-11-12)

Branch fix/audit-p0, commit 58d0ad6 ("net: NO SIGNAL idle stream for
absent tiles, canonical canvas, stb_easy_font text raster").

Design record:
- Canonical stream canvas: 640x480 single-view; multi-view 1280x480
  (2x1, 2 sources) / 1280x960 (2x2, 3+ sources), 640x480 per tile.
  Pipeline::idle_tick paces idle encodes at the --net-fps rate (the
  40 ms floor when net_fps == 0); idle frames share last_enc_ts_us_
  with live ones and are excluded from --frames and the [timing]
  stats. Idle encodes run only while a viewer is connected (the
  active_ gate covers both paths).
- The idle canvas is a dedicated 1-slot RkmppDrmPool (idle_pool_):
  gray fill + the NO SIGNAL plate stamped once at init (CPU raster --
  the init-time-only precedent, like the letterbox memset). The frame
  path stays zero-copy: publish_idle()/prep_idle_frame() RGA-copy the
  canvas into absent cells (whole-canvas imcopy single-view; per-tile
  improcess into the persistent composite canvas multi-view). The
  fictive buf_bands_ = {0,1,0,1} stamp forces the gray refill when a
  live source returns.
- Text raster (superseded in #108, see the stage C section at the end:
  NO SIGNAL is drawn with the DejaVu label font, stb_easy_font is removed):
  stb_easy_font (externals/fonts/, public domain) --
  stroke glyphs emitted as 1-px axis-aligned quads, scaled bbox-fill
  into the Y plane (stamp_text in net_encoder.cpp; the C API takes
  char*, so the project's const_cast ban is honored via a fixed
  copy buffer). The same quad geometry was the planned renderer for
  per-box labels via GpuBoxDrawer. Later superseded: per-box
  labels use the proportional DejaVu atlas in
  include/core/glyph_font_table.hpp; font8x8 was removed from
  externals/fonts.

Live verification (2026-11-12):
- Multi-view timed run (--frames 600): a \~13 s partial-absence window
  (s1 hot-attached at frame \~415) bridged at the unchanged live rate
  -- "Processed 600 frames in 25.316 s -> 23.701 FPS"; idle frames
  absent from the counter and [timing] (enc 0.3-0.9 ms on live
  windows only).
- Single-view absent run (--device /dev/video20, the source detached
  via sysfs uvcvideo unbind): viewer connected before any source
  attached; the NO SIGNAL full frame seen in ffplay; the camera bound
  back mid-run -- hot recovery ("source s0: attached (hot)"), \~20 FPS
  steady; shutdown clean (drain, TOTAL summary, EOF reached).
- Discovery-scan throttle: exactly one "scanning /dev/video*" per
  30 s window in every absent run (probe attempt % 15).
- Wall-clock cross-check: the 523.4 s single-view run holds 1817 live
  frames (\~91 s at the \~20 FPS live rate); the rest was the all-absent
  park with zero encode work.

## External audit pass 1 (2026-11-12): TcpPullServer write_packet, M5 node reservation

Two external-audit findings verified against the source and patched.
Commits: 1fec17d.

1. TcpPullServer::write_packet (P0, confirmed): one ::send per call;
   flush_buffer (libavformat/aviobuf.c) checks only < 0 and resets
   buf_ptr unconditionally -- a partial send (n > 0, n < buf_size) drops
   the unsent tail silently. Partial sends are REACHABLE: the accepted
   socket is blocking with SO_SNDTIMEO 15 s, and send() returns the bytes
   already copied into the kernel buffer when the timeout expires
   mid-chunk (tcp_sendmsg). Fix: drain-the-chunk send loop in
   src/tcp_pull_server.cpp (EINTR retries keep the sent offset; the errno
   map is unchanged: EPIPE/ECONNRESET -> EPIPE, EAGAIN/EWOULDBLOCK ->
   ETIMEDOUT, else EIO). Covers both NetEncoder (MPEG-TS) and NetPreview
   (NUT) -- one callback each. STATUS: patched, pending the live
   slow-viewer check (tc netem delay/loss on the viewer side).
2. M5 node hijacking (confirmed, mechanism corrected): find_usb_capture_node
   (also via CameraV4L2::recover) had no knowledge of the other slots'
   nodes. The audit's "teardown() STREAMOFF on a foreign fd" mechanism is
   refuted -- teardown() acts on the probing instance's OWN fd only;
   uvcvideo returns EBUSY for S_FMT/REQBUFS on a node another fd is
   streaming, so the trial on a live node is harmless (rejected, the scan
   continues). The real window: a detached slot's node (torn down by the
   recovery) is momentarily free; the scanning slot's trial then PASSES
   and the node is adopted -- two slots compete for one physical camera.
   Fix: busy-node reservation -- Pipeline::busy_v4l2_nodes(idx) (nodes of
   the OTHER V4L2 slots, live or absent alike) is threaded through
   MediaSource::recover into find_usb_capture_node; busy nodes are skipped
   both in the preferred attempt and in the scan. Cross-adopted but
   distinct nodes stay legal (the replug swap case: each camera still
   gets a slot). Single-source runs are unaffected (the list is empty).
   STATUS: patched, pending a live M5 disconnect drill (unplug cam1 while
   cam0 streams; expect "trying /dev/video20" to never appear from slot 1).

## Audit round (2026-11-12): idiom modernization + A76 pinning -- commit 455cd08

External-audit follow-up on fix/audit-p0; one commit, 13 files, +126/-78.
The commit message carries the itemized applied/rejected lists; this
record holds the decisions and the verification.

Applied:
- tracker: median-of-5 via the minimal 7-comparator selection network
  (verified 120 permutations / 3125 multisets); recent_points reverse
  -> std::reverse.
- box_mapper band_box: one-sided clamps -> std::clamp; safe under the
  reject gate (203k-case numeric A/B incl. NaN/inf, 0 diffs).
- gpu_box_drawer / net_encoder: if-assign clamps -> std::min/max;
  net_encoder keeps std::max for the two lower bounds (std::clamp
  would change behavior there); gpu_box_drawer needs static_cast<int>
  over the unscoped enum cap (template deduction performs no integral
  promotion).
- config layer: find()/normalize_key() -> std::string_view (audit 5.1
  narrow subset). The audit's "temporary std::string at call sites"
  claim checked against every call site: no temporary exists;
  set_log/send_get/parse_http_url NOT converted (ofstream/concat need
  real strings; views would add a hanging-reference hazard).
- parse_int -> from_chars behind the strtol front-end (leading
  whitespace and an explicit '+' preserved); overflow via
  result_out_of_range. One documented edge: a bare "+" (strtol
  accepted as 0) is rejected now. parse_float stays on strtof: board
  libstdc++ is GCC 10 -- floating-point from_chars exists from GCC 11.
- if-init in 7 sites / 5 files. The audit's flagship poll_frame
  example is NOT applied: it requires else-after-return, which the
  project style forbids (readability-else-after-return enabled, zero
  such patterns in the tree).
- A76 pinning (pipeline.cpp, best-effort sched_setaffinity, cpu 4-7):
  NPU workers pin at worker_loop entry; pipeline main pins AFTER the
  probe_th_ spawn so the prober keeps the scheduler default (children
  inherit the creator's mask). Stale "pinning unnecessary" CMake note
  rewritten; fail-soft on alien boards.

A/B (pool 3, 2 sources, 1500 frames, 2026-11-12 evening): pin lines
exact (3 workers + main, no prober pin), infer steady 26.5-27.1 ms,
wall 49.4 FPS to the end -- no measurable effect (camera/source-bound,
consistent with the flags and DVFS records above); kept as drift
insurance against CFS/EAS parking a cv-woken worker on A55.

Rejected on evidence (do not re-derive):
- NEON collect_head: the obj pre-check already precedes the class scan
  (only threshold-passing cells scan 80 classes); the tensor is
  channel-major (stride cell_hw -- no NEON-friendly load); the fp16
  decode is already fcvt s0,h0. The audit's "0.8-1.0 ms post" figure
  has no source; measured post is \~0.1 ms.
- NEON draw_boxes_cpu: put() is Porter-Duff RMW over the tensor (the
  trail alpha 255..60 fades live) -- a vst3_u8 overwrite would kill
  the fades; measured CPU/GPU parity (38.0 vs 38.3-38.6 ms); the path
  is a --cpu-draw fallback only.
- ci_find -> std::search: the audit's locale/errno/allocation
  arguments do not apply to the pointer+length implementation; binary
  socket window, recently hardened.
- optimistic recv() without poll(): saves one poll per recv pair
  (tens of syscalls against a \~40 ms frame budget); changes
  blocked-socket timeout semantics; drains risk the bounded-window
  overflow path in the same hardened file.

Verified: build OK; tidy PASS (0 findings, 22 files); live run as
above with one recoverable JPEG streak-1 drop (normal path). Commits:
1fec17d (external audit pass 1 fixes) and 455cd08 (this round).

Patch-scripting lessons (extends the 2026-11-08 series):
- Anchor uniqueness is not enough: the free-function helper block was
  spliced before worker_loop() while its first call site sat inside
  run() ABOVE it ("not declared in this scope"). Anchors must also be
  POSITION-checked -- insert before the first use in the TU.
- Verbatim anchors go stale within the same session: the misplaced-
  block removal asserted a concatenation the earlier patch had already
  modified (the pin call inside worker_loop). Marker-based extraction
  (find start/end, sanity-assert the block contents) is the form for
  files edited twice in one session.
- M6 lesson 5 regenerated live, third instance this session: an
  anchor transcribed from the chat paste dropped the closing paren of
  the file tail ("slot 1." vs the actual "slot 1)."). Chats/pastes are
  NOT the file; only actual bytes anchor.

## Stages 4–7 Architecture & Verification Summary (2026-11-13..17, `fix/audit-p0` @ `3ccd8ae`, merged in PR #73)

Following the 2026-11-12 audit round (`455cd08`), architectural refactoring stages 4 through 7 were completed on `fix/audit-p0` (through PR #71) and merged into `master` in PR #73:

- **Stage 4 (`NetEncoder` decomposition, #19 / #23 / #24):** Split the encoder into single-purpose `core/` and `net/` components (`EncoderConfig`, `StreamLayout`, `ParamSetCache`, `PtsClock`, `EncodePacer`, `BitmapFont`, `IdlePlate`, `EncoderFramePool`, `FrameComposer`, `PacketQueue`, `SessionGate`, `MuxSession`, `H264Encoder`, `NetworkInit`, `SessionWarmup`) with deterministic reverse-member teardown (`= default` destructor), IDR on every session start (#23), and `200 ms` multi-view `SessionWarmup` (#24).
- **Stage 5 (`NetMjpegSource`, #28):** Replaced monolithic HTTP MJPEG handling with `ByteWindow`, `HttpUrl`, `HttpHead`, `MultipartReader`, `BufferedSocket`, and `MjpegSlotPool`, covered by host loopback integration tests.
- **Stage 6 (Complexity & 2-pass tidy gate, #34 / #39 / #42 / #43 / #48 / #51 / #55 / #37):** Decomposed `YoloDecoder`, `KalmanAxis`, `Associator`, `TrailWindow`, `BoxMapper`, and `ConsoleReporter` (`fixed_fmt.hpp`); introduced the parallel cached two-pass tidy gate (`clang-tidy-11` + `clang-tidy==23.1.4` cognitive complexity threshold `20`); enforced NVMe build paths (`storage_guard.sh`).
- **Stage 7 (`Status` error model & `noexcept`, #61, PRs #62–#71):** Unified runtime error reporting on `Status` (`include/core/status.hpp`), constrained exceptions (`throw_on`) to startup only, standardized exit codes `0..3`, added `retry_listen()` (`2 s` busy-port retry without halting recognition), enforced startup 3-head `yolo_head_shape` validation, and marked frame paths and thread bodies `noexcept`.
- **Current verification baseline (`3ccd8ae`):** `49` unit test suites (`7,307` checks) and `4` ThreadSanitizer suites (`source_threads`, `source_prober_threads`, `packet_queue_threads`, `session_gate_threads` — `19` checks) pass on host and board.


## Audit P1 Hardening, Callout Labels & Cross-Camera Re-ID (2026-11-17, `fix/audit-p1` Stages 1–6)

On `fix/audit-p1` (`3411069`..`8c6b879`, PRs #74–#79), six focused stages hardened edge cases, re-tuned detection/tracking, added EN/RU callout labels, and implemented asynchronous cross-camera person Re-ID:

- **Stage 1 (`3411069`, PR #74):** Fixed `BitmapFont` ASCII `[32..126]` bounds guard; validated `n_dims == 4` and `NHWC`/`NCHW` input order in `RknnEngine` with idempotent `setup_io()`/`release_io()` and moved-from `ctx_ == 0` safety; added `std::isfinite()` + `DetList::cap` guards; expired `TRACK_TENT` directly to `TRACK_FREE` (removing ghost `TRACK_DEAD` starvation).
- **Stage 2 (`5574053`, PR #75):** Wired `StopFlag` through `NetMjpegSource` and `BufferedSocket` (`AI_NUMERICHOST` + short poll slices) and added `TcpPullServer::abort_client()` (`shutdown(fd, SHUT_RDWR)`), reducing stalled-viewer teardown from `19 s` to `4.248 s`; hardened `SessionGate` with epoch checks and `CameraV4L2` against `EINTR` and zero-byte frames.
- **Stage 3 (`80d424e`, PR #76):** Switched `H264Encoder::drain()` to `LOW_DELAY` and replaced the `RKMPPPriv` mirror with `AVDictionary` `rc_mode=CBR` + `AV_PICTURE_TYPE_I`; added SDK-free `SessionPtsFilter` (`pts_clock.hpp/.cpp`) for reconnect PTS rebase; propagated real `stride_bytes` (`TensorRef`), targeted `DmaSync`, and grow-only `MppDecoder::pkt_buf_`.
- **Stage 4 (`f1c224a`, PR #77):** Added `usb_cap_capture_streaming(capabilities, device_caps)` in `UsbNodeLocator`/`Sources`; tuned `Tracker` (`kMaxMiss = 6`, round-2 `update_bh = false`, `kHpDecayStreak = 8` / `10%`), `YoloDecoder` band recall + `Box::seq` `std::stable_sort` NMS, and `BoxSmoother` (`cls != 0` filter); re-baselined Layer A (`reference/ref_evening.csv`, `279,560` bytes, `1063` blocks, sha256 `f86d3d7873959289019994ae490eca19cd2f5b3b9aa5a5385f31f60b6fce7bc7`) and Layer B (`tests/data/ref_evening_golden.txt`).
- **Stage 5 (`17ede94` + `b518c76`, PR #78):** Added `GlyphFont` (original `162`-slot 8x8 ASCII + Cyrillic bitmap table, `128x96` `GL_ALPHA` atlas, free functions obeying `No statics`) and `compute_callouts()` non-overlapping 14-candidate pill placement inside even crop bands with `--label-lang en|ru`, `GpuBoxDrawer` single-batch `4608`-vert rendering, CPU parity (`draw_callouts_cpu`), and `TrackState::display_id()`.
- **Stage 6 (`8c6b879`, PR #79):** Implemented `GlobalTrackTable` (`kMaxGlobalTracks = 32`, `45 s` TTL, `kReidDimMax = 512`, margin + same-camera collision guards, weak-affinity 2-hit switch hysteresis, clipped/occluded EMA gating), `BasicReidQueue` + `ReidWorker` (4 zero-copy RKNN slots, `FP32`/`FP16`/`INT8`/`UINT8`, `pool <= 1 -> core 2` / `pool 3 -> auto`), `RgaResizer::crop_resize()` via per-call `IM_SCHEDULER_RGA2_CORE0` (keeping RGA3 on >4G NV12 paths), `--src-rot 0|90|180|270`, `--reid-model`, `--reid-thr` (`0.62`, `kOptionCount = 25`), `4`-source `2x2` grid, and `ConsoleReporter` `id=G(L...)` formatting.
- **OSNet Re-ID model finding (`misc/`):** `misc/osnet_x1_0_imagenet.rknn` (`3,162,950` B, `~6.1 ms/crop`) separates same-person (`0.659..0.688`) vs. different-person (`0.491..0.543`) embeddings cleanly at `--reid-thr 0.62`, whereas `misc/osnet_x0_25_market.rknn` (`959,386` B) collapses pairs into `0.896..0.933` under INT8 quantization.
- **Post-Stage-6 polish (PR #80 on `fix/audit-p1`):** Set default `--reid-model` to `./misc/osnet_x1_0_imagenet.rknn` (`none`/`off`/empty disables); added `AutoOrient` (`include/core/auto_orient.hpp`, EXIF `0x0112` + 4-angle YOLOv5/aspect scoring + `Watch` 1/16 probe) with `--src-rot` as explicit override; added per-camera `CalloutHistory` slot hysteresis (`include/core/callout.hpp`) eliminating left/right flip-flops; tightened `NetMjpegSource` header comments.
- **Current verification baseline (PR #80):** `54` unit test suites (`7,481` checks), `5` ThreadSanitizer suites (`source_threads`, `source_prober_threads`, `packet_queue_threads`, `session_gate_threads`, `reid_worker_tsan` — `22` checks), 2-pass `clang-tidy` (`0` findings across `108` TUs), Layer A replay with defaults PASS (`1063/1063` cmp-identical, `auto-rot 0 deg`), live 2-cam (`USB + rotated phone`) with defaults PASS (`53.643 FPS`, `auto-rot 270 deg` / `0 deg`, `0` errors).
## Post-P1 Operational Hardening & Track A Verification (2026-11-17, PRs #82–#83 & `fix/track-a-polish`)

- **PR #82 (`61cdb38`):** Added `--log-level <debug|info|warn|error|off>` (`Log::Level`, `kOptionCount = 26`, CLI/INI `log_level`; `main()` keeps `Info` threshold for option/INI validation and applies `cfg.log_level` to `Pipeline` and `Fatal`); trimmed trailing horizontal whitespace on unquoted `Content-Type` `boundary=` values in `HttpHead::take_boundary()` and rejected unclosed opening quotes with `"unterminated multipart boundary"`.
- **PR #83 (`265f2ad`):** Added `scripts/light_ai.ini.example` (2-camera production profile) and `scripts/run.sh` (unprivileged `linaro` launch with `performance` governor check and `--config build/light_ai.ini` default); verified `build/light_ai` runs cleanly without `sudo` (`video` + `render` groups).
- **`TcpPullServer::write_packet()` chunk-wide deadline fix (`fix/track-a-polish`):** A live slow-viewer drill with `SO_RCVBUF = 65536` (`131072` kernel) and a `23 s` client read pause revealed `mux_write stalled 21740 ms` without dropping the viewer because a partial `::send()` at `SO_SNDTIMEO` expiry returns `n > 0`, causing the drain loop to restart a fresh `15 s` kernel timeout. Added `TcpPullServer::WriteCtx` + `wait_writable()` (`::poll` against a single chunk-wide `deadline`). Re-test PASS: `enc: mux_write stalled 15742 ms` -> `enc: viewer stalled (send timeout), session ends` -> `enc: viewer gone, waiting for the next one`, followed by clean `s2` reconnect (`1,171,952` B over `3 s`) and `1098` frames (`24.622 FPS`, `enc = 0.1 ms`).
- **Additional live resilience drills (2026-11-17):** `PacketQueue` overflow (`12`–`16` flushes of `32 pkts` + `IDR next frame`, pipeline steady at `~25 FPS`); multi-source `light-usb-replug cycle /dev/video20 5` (`s0` detached -> `s1` loopback HTTP MJPEG uninterrupted -> `s0` re-attached `1280x960` + `auto-rot 0 deg` -> `1580 frames` at `39.896 FPS`, `camera disconnects recovered: 1`, clean EOF drain).
- **Live 2-cam people Re-ID & short-gap occlusion field run (2026-11-17, `master @ 391d503`):** `./scripts/run.sh` (`/dev/video20` `1280x960` + `http://192.168.1.2:8080/video` `720x1280`, `auto-rot 0 deg`, `osnet_x1_0_imagenet.rknn`, `--reid-thr 0.62`) ran `2965 frames in 59.391 s -> 49.923 FPS` (`infer = 26.2 ms`, `enc = 0.0 ms`, `0` errors). Confirmed `short-gap` (< `kMaxMiss = 6`) local-ID survival on `1`-frame misses (`s0` `f=260,322`; `s1` `f=42,1511`), clipped-edge embedding gating (`s1` `x=0..5 px` stayed local until `f=1545`), simultaneous 2-person separation (`s0` `3(L25)` + `1(L26)`), and cross-camera `G=1` hand-off (`s0` `1(L26)` <-> `s1` `1(L4)`), while noting `G=1`/`G=3` swaps after heavy multi-frame (`7..23` frames) person-on-person occlusions.

## Audit P2 PR 3 -- edge-case defense, hygiene, tests, display filter, callouts (2026-11-19, `fix/audit-p2-pr3`, issue #91)

- **Stage 3a (`0e6b389`..`0d04816`):** `core/rga_limits.hpp` shared by `RgaResizer` / `SourceChannel` / `Pipeline` / `RknnEngine` (M-9); the real tensor row stride reaches `CalDumper`, `FrameComposer`, `NetPreview` (M-11); YOLO head `ch >= 18` and box guards (M-14); `DmaSync` `EINTR` retry, `GpuBoxDrawer` `destroy_sync` / `EGLint` / single corner blend (M-10), `CameraV4L2` mode adopted after `STREAMON` and `munmap` before `close`, `NetMjpegSource` wall-clock head (2 s) and part (`kPartMs` 5 s) deadlines, `ParamSetCache` NAL-walking `is_idr` and a fixed repeat buffer (M-15); Low §1-2 hygiene; missing unit tests (Low §3).
- **Stage 3b item 4 (`4448bb3`, `6dc6a14`, `3a9a34a`):** `core/box_filter.hpp` -- one display filter for every drawn box (One-Euro on cx, cy, w, h + a backlash dead zone `max(dz_min_px, dz_frac * size)`), replacing `BoxEnvelope` in `OverlaySink` and envelope + EMA in `BoxSmoother`. `OverlaySink` filters the TENT/CONF track boxes per source (`TrackBoxFilters`, keyed by `(id, gen)`); `BoxMapper` bends the trail head onto the filtered box over `kTrailBlend = 6` points. Tracker, Associator and Re-ID untouched: Layer A `raw,` lines byte-identical, `sm,` lines and the Layer B golden re-baselined (t / person / trail lines proven unchanged); static-object jitter e.g. chair (56) mean 1.60 -> 0.95 px, p90 4.25 -> 1.87 px.
- **Stage 3b item 5 (`39ad3a6`, `88f536f`, `095345d`, `38b29ed`, `07bf92f`, `a49c1b6`):** the callout plate removed (`39ad3a6`) and a `--label-scale 1..4` option (`88f536f`, `kOptionCount = 27`); plate-free callouts in proportional DejaVu Sans (`tools/gen_glyph_font.py` -> `include/core/glyph_font_table.hpp`, 147 glyphs, `256x196` atlas baked at 22 px = 2x the 11 px default; `GL_LINEAR`, bilinear `glyph_font::sample()` on the CPU path; drawn downscaled at `--label-scale 1` (0.5 / 0.67), 1:1..1.33x at 2, magnified 1.5..2.67x and soft at 3..4), white text over an 8-way dark outline. The glyph scale is divided by the `place_tile` scale, so letters are the same size on the USB 4:3 tile (1.0) and the phone portrait tile (0.75). `kVertsPerCallout = 6 * (2 + 31 * 9) = 1686` with `static_assert`s on the per-callout and whole-batch budget. Text size reduced from 16 to 11 px after the user's screenshot review.
- **Verification:** full gate rc=0 on `a49c1b6` (`61` unit suites / `9,012` checks, `6` TSan suites / `23` checks, 2-pass tidy `0` findings); live USB + phone run (`095345d`, 16 px text) `49.647 FPS`, TOTAL `cam=17.4 dec=1.4 rga=1.1 infer=26.4 post=0.1 enc=1.0 | sum=47.5 ms`, GPU drawing, `0` errors.

## Audit P2 follow-ups -- callout outline, `sizeof(Pipeline)`, filter sets, person jitter (2026-11-20, `fix/audit-p2-followups`, issue #97)

- **Callout outline (item 1, `0f0c325`):** `CalloutItem::outline = 2 * scale` (float) instead of the integer layout unit `lround( 2 * scale )`, whose width on the tile depended on the tile scale (`--label-scale 1`: 1.0 px USB vs 0.75 px phone; 2: 2 vs 2.25 px). Now 1.0 / 2.0 px on both tiles (1.33 / 2.67 px in the phone tensor); paddings, gaps and label rects keep the integer unit, so the layout does not change. Layer A pool 1 and 3 `cmp`-identical (drawing only; no viewer there); screenshots of both tiles at `--label-scale 1` and `2` (live USB + phone, `2703799`): the outline looks the same on both tiles.
- **`BoxFilter` parameter sets (item 3, `7fec65c`):** `box_filter::kRawBoxParams` (BoxSmoother) and `box_filter::kTrackBoxParams` (OverlaySink), plain namespace-scope `constexpr` in `core/box_filter.hpp`, replace the class members and the copies in `tests/test_box_filter.cpp`. Same values: Layer A byte-identical, Layer B golden unchanged.
- **Probe and docs (items 5-7, `dca0005`, `f90a1f8`):** the `misc-const-correctness` self-test gets a non-dependent local in an instantiated function template (hit, `violations.cpp:253`) and a structured-binding near miss (self-test PASS, 80 hits); CLAUDE.md Board SDK: the distro RGA headers are a caveat (reachable through `/usr/include` by `<rga/...>`), only `AV_INCLUDE_DIRS` of the pkg-config MPP / RGA / AV sets reaches the target; README: `cpu_affinity` in "Config, CLI, Signals & Affinity".
- **`sizeof(Pipeline)` (item 2):** `2,270,104 B` (`2.17 MiB`) at `6f738d8`, gnu++17 aarch64; `2,269,984 B` since `7fec65c` (item 3 dropped the 24-byte `BoxFilterParams` members of the 4 `BoxSmoother`s and the `OverlaySink`: 5 x 24 = 120 B); the `Pipeline` lives on the stack of `main()`, `27 %` of the default `8 MiB` (`ulimit -s 8192`). Largest members (sizes at `6f738d8`; since `7fec65c` `an_` and `sink_` are 96 and 24 B smaller): `srcs_` (`SourceSet`) `1,051,056`, `an_` (4 x `SourceAnalytics`) `418,464`, `pool_` (`NpuPool`) `366,416`, `sink_` (`OverlaySink`) `346,952` -- of which `GpuBoxDrawer` `331,448`, mostly `vstage` --, `global_tracks_` `70,536`; every other member `< 10 KB`. Guard: `static_assert( sizeof( Pipeline ) <= kPipelineStackMaxBytes )` (`4 MiB`, half the default stack) in `src/main.cpp`; the run-time `ulimit -s` is not checked. Measured by instantiating an undefined `template <size_t N> struct Show` with `sizeof` (the compiler prints `N`).
- **Person display jitter (item 4):** `tools/person_jitter.cpp` feeds every `raw` line of `reference/ref_evening.csv` (Layer A, sha256 `dcdd7d98...55fb16`) through `Tracker` and the `OverlaySink` display filter (`TrackBoxFilters`, `box_filter::kTrackBoxParams`) with the Layer B timestamps (`frame x 47037 us`). Metric of the chair figure of `6dc6a14`: frame to frame, max over x, y, w, h of a CONF track's box (scene px), mean and nearest-rank p90; the probe recomputes the chair figure from the `sm` lines with the same code and reproduces it (chair (56) `0.95` / `1.87` px, 767 pairs, 505 with no visible change; potted plant (58) `0.92` / `2.19` px, 708 pairs, 408 with no visible change). **Standing person (posterior speed `< 20 px/s`, 95 pairs): posterior mean `1.65` -> displayed `1.01` px, p90 `2.95` -> `2.61` px**, frames with no visible change `0` -> `16`. For context, all 576 CONF pairs (walking included): `8.55` / `17.46` -> `8.42` / `18.26` px (the moving box follows the filtered speed; the dead zone trails it by `dz`).

## Audit P2 Stage A -- comments, dead code and markers, no behaviour change (2026-11-20, `fix/audit-p2-a`, issue #106)

- **Comments and logs (`187adbd`, `bb6f22c`, `b7c4ac9`):** since `fc334e4` the codec pts is `now_us`, read once per `NetEncoder::publish*`; `ts_us` only flags whether a frame has a timestamp. The comments, the two VFR log lines (`pts from publish times`) and the `--net-fps` help say so; a deferred multi-view frame's pts is the `flush_dirty()` time. The MPP `teardown()` rationale of `c719ba7` is restored (port tasks stripped around `reset()`, buffer holders released before `mpp_destroy()`).
- **Re-ID gating (`ebe2b46`):** the always-false `clipped` / `occluded` fields of `ReidCropReq` / `ReidJob` / `ReidResult` are removed; the early refusal in `try_pick_crop` is documented on `select_crops`, and `check_ch9_reid_gating` now tests it (edge-touching, squeezed and overlapping tracks get 0 crops, a clean track 1; the test fails with the refusal removed).
- **Markers and dead code (`ab42212`, `2d1f002`, `93de954`):** `noexcept` on the frame-path `Pipeline` methods; `choose_reid_core_mask` returns the `RKNN_NPU_CORE_*` names (values unchanged). Removed unused accessors: `RknnEngine::input_slot_count` / `output_size`, `ReidWorker::feat_dim`, `CameraV4L2::buffer_size`, `NetMjpegSource::buffer_size`. Removing `feat_dim_` also removes undefined behaviour: `make_reid_engine()` wrote it while `engine_` was being initialized, before `feat_dim_`'s lifetime began, and its `= 0` initializer then overwrote the value. The push allow rule matches `fix/audit-p2-*`, not the integration branch.
- **Verification:** full gate rc=0 (`9,032` checks, +1; `6` TSan suites / `23` checks; 2-pass tidy `0` findings); Layer A pool 1 and pool 3 `cmp`-identical to `reference/ref_evening.csv` (`1063` frames); Layer B max `|d|` 0; live USB only `19.6 FPS` (camera wait 48.5 ms; infer unchanged at 25.0 ms) and USB + phone `49.4 FPS`, no `dec:` / `enc:` errors, clean drain. The "non monotonically increasing dts" warnings of an `ffmpeg -f null` viewer come from its re-encode: a `-c copy` capture of the board's MPEG-TS has none.

## Audit P2 Stage C -- one font: baked outline atlas, NO SIGNAL on the label font (2026-11-20, `fix/audit-p2-c`, issue #108)

- **Commit 1 (`2af0f0b`):** the CPU overlay raster moves verbatim from `src/overlay_sink.cpp` into `core/overlay_raster.{hpp,cpp}` (host-testable); `kOutlineGray` moves to `CalloutConfig`; new suite `overlay_raster` (callouts at `--label-scale 1..3` on light / dark tiles with a guard frame, `draw_boxes_cpu`; `LIGHT_AI_DUMP_DIR` writes PPMs); the stb_easy_font NO SIGNAL ink pinned (`156 x 21`, luma 16, 3 px left / 7.5 px above the center).
- **Commit 2 (`3c1e008`):** `tools/gen_glyph_font.py` bakes the outline into a second plane, `(L, A)` interleaved (`GL_LUMINANCE_ALPHA`): `A = 1 - prod_d (1 - 200/255 L(p - d))`, exactly the 8 former offset passes (`--outline disk`: A/B option); border 3 px with an outer ring of zeros in both planes (asserted), the gap invariant for `GL_LINEAR` documented; `kOutlineAlpha` / `kOutlinePx` / `kGlyphBorder` emitted into the table; atlas `256x296x2 = 151,552` B (was `256x196 = 50,176` B). `glyph_font::sample2`, `for_each_glyph` (GPU quads), `raster_text` (CPU). Two text passes, not the planned one: one pass per glyph let the outline of glyph k+1 cover the fill of glyph k (padded quads overlap: "#7"), so all outlines (vertex alpha 0 selects A), then all fills (alpha 255 selects L); premultiplied shader output, `glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA)`. `kVertsPerCallout` `1686 -> 384`, `kMaxVerts` `16560 -> 6144`, `sizeof(GpuBoxDrawer)` `331,448 -> 123,128` B, `sizeof(Pipeline)` `2,269,944 -> 2,061,592` B (`-208,352`). `CalloutItem::outline` and `CalloutConfig::kOutlineAlpha` removed. CPU render vs the 9-pass one: within 2 levels at scale 1.0 (texel centers), a few edge pixels up to 51 at 0.5 / 1.5 (bilinear of the product vs the product of bilinears).
- **Commit 3 (`4bc4eea`):** `IdlePlate` draws NO SIGNAL with `raster_text`, fill plane only (no outline, no halo), scale `21 / 16` (capital ink of 'N'), centered by the ink box: ink `158 x 22` at `(241, 229)` on the 640x480 tile, centered (was `156 x 21` at `(239, 222)`); `Plane8` moves into `idle_plate.hpp`.
- **Commit 4:** `BitmapFont` and `externals/fonts/stb_easy_font.h` removed (build, lint allowlist, docs; the externals exception of CONTRIBUTING keeps no example).
- **Verification:** full gate rc=0 (`63` unit suites / `9,149` checks, `6` TSan suites / `23` checks, 2-pass tidy `0` findings, rules-lint `16` allowed); Layer A pool 1 and pool 3 `cmp`-identical to `reference/ref_evening.csv` (`1063` frames); Layer B `reference_chain` max `|d|` 0; GPU drawing on Mali (`gpu box drawing active`, no shader warnings); before / after stream frames at `--label-scale 1..3` on the evening clip and NO SIGNAL single view / 2x2: labels unchanged in look and size, NO SIGNAL in DejaVu, centered. The phone source was offline and the USB room dark (raw frame mean 4) during the after run, so the live-source frames are not comparable; the evening replay is (`9.878` vs `9.877` FPS, replay-paced).

## Audit P2 Stage D -- dedup refactor, no behaviour change (2026-11-20, `fix/audit-p2-d`, issue #110)

- **Commit 1 (`b6a2e36`):** `core/perf_clock.hpp` (std only): `ms_between` / `ms_since`, `MaxMs`, `CounterDelta`, `Lap`; suite `perf_clock`. `timings.hpp`'s `ms()` forwards to `ms_between`; the 8 open-coded `duration<double, std::milli>` sites (`net_encoder.cpp` 5, `net/mux_session.cpp` 3) use the helpers.
- **Commit 2 (`3fb3262`):** `NetEncoder::publish` / `flush_dirty` / `publish_idle` share `enter_session()`, `timed_compose()` and `compose_and_encode()` (the encoded tail, same order of side effects). Kept per publisher: `publish`'s canvas-only compose (current slot, `out = nullptr`, timed), `flush_dirty`'s return on a new session, `publish_idle`'s idle counters and untimed canvas-only plate; `publish_idle` still leaves `canvas_dirty_` alone without a session (harmless: `enter_session()` clears it first).
- **Commit 3 (`da63b64`):** `RgaResizer::resize( const ResizeSrc&, const CropImage& dst, const AuxImage&, int rot_deg, LbGeom* )` replaces 15 positional parameters; `AuxImage` also for `crop_resize` (no `= {}` default: GCC rejects it for a nested struct with member initializers inside the enclosing class, so `run_reid_stage` passes `{}`).
- **Commit 4 (`e205bc0`):** `Pipeline::resize_into_slot( slot, src, fd_src, rot, SlotResize& )` for `frame_dispatch` and `submit_orient_probe`; the band is always `band_geom( oriented_dims( raw, rot ) )` (the `rot == rot_deg ? ss.lb` shortcut is gone: `SourceChannel` computes `lb` from the same oriented size; new `test_source_channel` case, 5 sizes x 4 rotations).
- **Commit 5 (`07ef72f`):** `NetMjpegSource::feed_part< Wait >` is the one part-feed loop; `PollWait` (`step_nonblocking_part`: Timeout / Interrupted pending) and `PartDeadline` (`read_part`: the kPartMs deadline from the first header byte, nothing pending; #117 arms it at the first body byte) are nested structs, no virtuals, no static members.
- **Commit 6 (`a9c91f4`):** `core/perf_reporter.{hpp,cpp}` (`PerfReporter`) owns the source-side window and both 5 s lines (`[perf] src`, `[perf] enc ... | ovl` / `[perf] ovl`; `[perf] mux` stays in `MuxSession`). `tick< Srcs, Sink >` only collects the deltas; the two formatters are plain functions. `Pipeline` drops 6 methods and 6 members for one `perf_` member (call points unchanged); `NetEncoder`'s interval and counter members become `Lap` (reset on a new epoch) and 3 `CounterDelta`s. Suite `perf_reporter`: the full lines from fixed windows, byte-identical to what the `b5dce21` formatters print from the same windows.
- **Commits 7-8 (`a49c40c`, `140fc0b`):** #109 nits: `glyph_font::raster_glyph` states its precondition (finite scale > 0 and finite quad corners; `raster_text` implies it for a pen and a scale far below `FLT_MAX`); `IdlePlate::pen()` returns `{ x, y }` from one ink-box walk (was `pen_x` / `pen_y`, a walk each).
- **Size:** lines added / removed per commit (all files; `src` + `include` code lines without comments and blank lines in brackets): 1 `+182 / -11` (`+70 / -9`), 2 `+82 / -72` (`+54 / -60`), 3 `+80 / -58` (`+54 / -38`), 4 `+95 / -47` (`+38 / -40`), 5 `+79 / -40` (`+49 / -33`), 6 `+423 / -137` (`+158 / -127`), 7 `+20 / -16` (`+12 / -12`). The #103 estimates (`-25`, `-30`, `-25`, `-60..80`) are not reached: each duplicated block now exists once, but the helpers, their structs, declarations and comments outweigh the removed copies. `sizeof(Pipeline)` `2,061,592 -> 2,061,640` B (`+48`: the `Lap` padding and `PerfReporter`'s flag and `Log&`), `sizeof(NetEncoder)` `6,048 -> 6,056` B.
- **Verification:** full gate rc=0 (`65` unit suites / `9,322` checks, `6` TSan suites / `23` checks, 2-pass tidy `0` findings, rules-lint `16` allowed); Layer A pool 1 and pool 3 `cmp`-identical to `reference/ref_evening.csv` (`1063` frames, `9.969` FPS replay-paced); Layer B `reference_chain` max `|d|` 0. Live A/B against a `b5dce21` build (worktree under `build/`), 70 s each with an ffmpeg TCP viewer on the board: USB single view `19.691` (base) vs `23.409` FPS (head; camera-paced, `cam` 48 vs 40 ms); USB + phone + an absent third source (2x2, NO SIGNAL tile) `53.762` vs `54.081` FPS; head with `light-usb-replug off` / `on` of the USB camera: detach, NO SIGNAL publishing (`idle_a` ~120 per window), re-attach `1280x960`. The `[perf] src` / `enc` / `mux` lines have the same keys, order and precision in both binaries; no warn / error line in one binary's log that is not in the other's. Logs: `build/run_110_{base,head}_{usb,mv}.log`, `build/run_110_head_nosig.log`.

## Audit P2 Stage E -- header layout by domain folders, legacy .h -> .hpp (2026-11-21, `fix/audit-p2-e`, issue #112)

- **Layout:** every root header moves into a domain folder, its `.cpp` into the same folder under `src/`; only `src/main.cpp` stays at the `src/` root, and `include/` has no files at its root. New folders `app/`, `sys/`, `media/`, `npu/`, `render/`; `core/`, `source/`, `net/` grow. The nine legacy `.h` headers become `.hpp` (`config/config_file.hpp`, `config/option_registry.hpp` in place). `git mv` only, no code change; totals stay `95` headers / `57` TUs.
- **Placement vs the #103 grouping (plan and review on #112):** `av_common`, `muxer_teardown` -> `net/` (only `net/` includes them); `frame_trace`, `timings`, `jpeg_probe` -> `core/` (std + `core/*` only; in `app/` / `source/` they would make `npu/`, `render/`, `media/` include upward); `cpu_affinity`, `process_env`, `signal_waiter` -> `sys/` (the POSIX wrappers). Folder dependencies point one way: `core <- config, media, sys <- source, npu, net <- render <- app <- main`.
- **Commits:** one per folder (`a381d49` core, `a8bc857` source, `1e9c287` media, `701c847` npu, `387bef4` render, `53cc661` net, `20da6f2` sys, `00a8c26` app + the two `config/` renames); each changes only include lines, the two build lists (same source order), comments that name a moved path or a renamed `.h`, and its own `scripts/rules_allow.txt` lines (rules-lint flags a stale line, so an entry moves with its file). Then `c9850f3`: `core-include` allows std and `core/*` only (`CORE_LOCAL` gone; probe `core/bad.hpp` also includes the old root name `pod_ring.hpp`, now a finding), and `adbafde`: the `header-ext` finding says "headers use .hpp, no .h".
- **Verification:** full gate rc=0 (`65` unit suites / `9,322` checks, `6` TSan suites / `23` checks, 2-pass tidy `0` findings, rules-lint `7` allowed, was `16`); every commit built and passed the host tests on its own. Same binary: `light_ai` and `light_ai_tests` built at `dbf9926` and at the head (Release, same source path, same source order), stripped and unstripped `cmp`-identical (sha256 of the stripped `light_ai` `9fe85af99b47a09dfea99fccc814e55fad52e154f4818519e35687c978ba71ff`, `light_ai_tests` `834efeae00ccf7e5aa8b5059c41e9a0a5371b1821f3064976caa3a08229efa71`). A first `light_ai_tests` pair differed only because the two trees were configured through different source paths (`/home/linaro/...` symlink vs `/mnt/nvme_data/...`): the test binary carries the absolute `__FILE__` of the test sources and `LIGHT_AI_TEST_DATA_DIR`. Layer A pool 1 and pool 3 `cmp`-identical to `reference/ref_evening.csv` (`1063` frames); Layer B `reference_chain` max `|d|` 0. No live run (identical binaries).
- **Old -> new paths** (resolves references in the history sections above, `docs/roadmap.md` and `AUDIT_REPORT.md`, which keep the old paths):

| Folder | Old path | New path |
|---|---|---|
| `core/` | `include/pod_list.hpp` | `include/core/pod_list.hpp` |
| `core/` | `include/pod_ring.hpp` | `include/core/pod_ring.hpp` |
| `core/` | `include/tracker.hpp` | `include/core/tracker.hpp` |
| `core/` | `src/tracker.cpp` | `src/core/tracker.cpp` |
| `core/` | `include/throw_on.hpp` | `include/core/throw_on.hpp` |
| `core/` | `include/frame_trace.h` | `include/core/frame_trace.hpp` |
| `core/` | `include/timings.hpp` | `include/core/timings.hpp` |
| `core/` | `src/timings.cpp` | `src/core/timings.cpp` |
| `core/` | `include/jpeg_probe.hpp` | `include/core/jpeg_probe.hpp` |
| `source/` | `include/camera_v4l2.hpp` | `include/source/camera_v4l2.hpp` |
| `source/` | `src/camera_v4l2.cpp` | `src/source/camera_v4l2.cpp` |
| `source/` | `include/net_mjpeg_source.hpp` | `include/source/net_mjpeg_source.hpp` |
| `source/` | `src/net_mjpeg_source.cpp` | `src/source/net_mjpeg_source.cpp` |
| `source/` | `include/media_source.hpp` | `include/source/media_source.hpp` |
| `source/` | `include/sources.hpp` | `include/source/sources.hpp` |
| `source/` | `src/sources.cpp` | `src/source/sources.cpp` |
| `media/` | `include/mpp_decoder.hpp` | `include/media/mpp_decoder.hpp` |
| `media/` | `src/mpp_decoder.cpp` | `src/media/mpp_decoder.cpp` |
| `media/` | `include/rga_resizer.h` | `include/media/rga_resizer.hpp` |
| `media/` | `src/rga_resizer.cpp` | `src/media/rga_resizer.cpp` |
| `media/` | `include/dma_sync.hpp` | `include/media/dma_sync.hpp` |
| `media/` | `include/rkmpp_drm_pool.hpp` | `include/media/rkmpp_drm_pool.hpp` |
| `npu/` | `include/rknn_engine.hpp` | `include/npu/rknn_engine.hpp` |
| `npu/` | `src/rknn_engine.cpp` | `src/npu/rknn_engine.cpp` |
| `npu/` | `include/inference_pool.hpp` | `include/npu/inference_pool.hpp` |
| `npu/` | `include/infer_slot.hpp` | `include/npu/infer_slot.hpp` |
| `npu/` | `include/reid_worker.hpp` | `include/npu/reid_worker.hpp` |
| `npu/` | `src/reid_worker.cpp` | `src/npu/reid_worker.cpp` |
| `npu/` | `include/yolo_postprocess.hpp` | `include/npu/yolo_postprocess.hpp` |
| `npu/` | `src/yolo_postprocess.cpp` | `src/npu/yolo_postprocess.cpp` |
| `npu/` | `include/cal_dumper.hpp` | `include/npu/cal_dumper.hpp` |
| `npu/` | `src/cal_dumper.cpp` | `src/npu/cal_dumper.cpp` |
| `npu/` | `include/coco_names.h` | `include/npu/coco_names.hpp` |
| `render/` | `include/gpu_box_drawer.hpp` | `include/render/gpu_box_drawer.hpp` |
| `render/` | `src/gpu_box_drawer.cpp` | `src/render/gpu_box_drawer.cpp` |
| `render/` | `include/overlay_sink.hpp` | `include/render/overlay_sink.hpp` |
| `render/` | `src/overlay_sink.cpp` | `src/render/overlay_sink.cpp` |
| `render/` | `include/box_mapper.h` | `include/render/box_mapper.hpp` |
| `render/` | `src/box_mapper.cpp` | `src/render/box_mapper.cpp` |
| `render/` | `include/box_smoother.h` | `include/render/box_smoother.hpp` |
| `render/` | `src/box_smoother.cpp` | `src/render/box_smoother.cpp` |
| `net/` | `include/net_encoder.h` | `include/net/net_encoder.hpp` |
| `net/` | `src/net_encoder.cpp` | `src/net/net_encoder.cpp` |
| `net/` | `include/net_preview.hpp` | `include/net/net_preview.hpp` |
| `net/` | `src/net_preview.cpp` | `src/net/net_preview.cpp` |
| `net/` | `include/tcp_pull_server.hpp` | `include/net/tcp_pull_server.hpp` |
| `net/` | `src/tcp_pull_server.cpp` | `src/net/tcp_pull_server.cpp` |
| `net/` | `src/tcp_send.cpp` | `src/net/tcp_send.cpp` |
| `net/` | `include/av_common.hpp` | `include/net/av_common.hpp` |
| `net/` | `include/muxer_teardown.hpp` | `include/net/muxer_teardown.hpp` |
| `sys/` | `include/cpu_affinity.hpp` | `include/sys/cpu_affinity.hpp` |
| `sys/` | `src/cpu_affinity.cpp` | `src/sys/cpu_affinity.cpp` |
| `sys/` | `include/process_env.hpp` | `include/sys/process_env.hpp` |
| `sys/` | `src/process_env.cpp` | `src/sys/process_env.cpp` |
| `sys/` | `include/signal_waiter.hpp` | `include/sys/signal_waiter.hpp` |
| `sys/` | `src/signal_waiter.cpp` | `src/sys/signal_waiter.cpp` |
| `app/` | `include/pipeline.hpp` | `include/app/pipeline.hpp` |
| `app/` | `src/pipeline.cpp` | `src/app/pipeline.cpp` |
| `app/` | `include/console_reporter.h` | `include/app/console_reporter.hpp` |
| `app/` | `src/console_reporter.cpp` | `src/app/console_reporter.cpp` |
| `config/` | `include/config/config_file.h` | `include/config/config_file.hpp` |
| `config/` | `include/config/option_registry.h` | `include/config/option_registry.hpp` |

## Audit P2 pre-master tails -- bounded DNS, re-attach on a new size, SDK include rule, named core masks, Re-ID ratio guard, MJPEG body deadline (2026-11-21, `fix/audit-p2-tails`, issue #117)

- **Item 0, `cmp_max` before / after Stage D** (posted on #117 before the PR):
  - Builds: `b5dce21` (before D) and `59fda9a`, Release, each in its own worktree under `build/`. Four runs of 80 s, interleaved: base1, head1, base2, head2.
  - Scene: USB 1280x960 + phone 720x1280 + an absent third source (2x2 with a NO SIGNAL tile), `--pool 3 --net --net-h264 --net-fps 0`, an ffmpeg TCP viewer from 6 s for 70 s.
  - Each run gives 14 `[perf] enc` windows with the viewer attached.

| run | `cmp_max` min / median / max (ms) | windows > 5 ms | `h264_max` min / median / max | `sync_max` min / median / max | FPS |
|---|---|---|---|---|---|
| base1 | 1.4 / 6.0 / 9.2 | 7 | 8.6 / 11.3 / 16.0 | 2.1 / 9.6 / 16.3 | 54.214 |
| head1 | 2.3 / 8.2 / 8.7 | 10 | 10.4 / 13.8 / 21.7 | 7.2 / 10.2 / 14.2 | 54.351 |
| base2 | 2.7 / 8.3 / 9.8 | 13 | 9.9 / 12.1 / 18.3 | 6.3 / 9.4 / 15.8 | 54.408 |
| head2 | 1.3 / 8.4 / 9.1 | 11 | 8.1 / 11.3 / 18.3 | 7.9 / 10.3 / 15.7 | 54.501 |

  - **Result:** `cmp_max` is bimodal in both binaries: a window reads either about 1.3-4.2 ms or about 7.7-9.8 ms.
    - The two base runs differ more than base and head do (7 vs 13 high windows).
    - `build/run_110_base_mv.log` (#111) already had 8.4 / 8.5 / 7.3 ms windows.
    - So the 7.4 / 7.7 ms single values were noise, not Stage D. No bisect and no fix; the cause of the two modes was not investigated.
  - Logs: `build/run_117_{base1,head1,base2,head2}.log`.
- **Item 1, bounded hostname lookup (`3875594`):**
  - `BufferedSocket::connect`: a numeric host keeps `AI_NUMERICHOST`, with no DNS.
  - A hostname goes through `getaddrinfo_a` + `gai_suspend` in `kConnectSliceMs` (100 ms) steps, bounded by `kConnectMs` and watching `cancelled()`.
  - Results:
    - `Timeout` "addr resolution: timeout" / "addr resolution: cancelled";
    - `Absent` "addr resolution failed".
  - On timeout or cancel it calls `gai_cancel`. When that returns `EAI_NOTCANCELED`, the request (`gaicb`, hints, both strings) stays in `BufferedSocket::lookup_`. The next `connect()` waits for it first, under the same bound; the destructor waits for it with no bound. Link `anl`.
  - Trade-offs:
    - Process exit can wait for such a lookup up to the resolver's own timeout (`resolv.conf` `timeout` x `attempts`). Freeing memory that glibc still writes is undefined behaviour.
    - One attach of a hostname source can hold the prober up to `5 s` for the lookup plus `5 s` for the connect.
  - Host tests: with the stop flag (or the prober's quit flag) already set, a hostname returns `Timeout` at once; `localhost` (`/etc/hosts`) resolves through `getaddrinfo_a` and connects.
  - Not covered by host tests (needs a controlled DNS): a cancel during a running lookup, the kept request, the destructor wait.
  - Live, `--net-src http://nonexistent.invalid:8080/video` + USB with SIGINT at 15 s (`build/run_117_dns.log`):
    - `addr resolution failed` every 2 s, with s1 absent;
    - USB at `19.175` FPS; exit on the timer (`Processed 279 frames in 14.550 s`, rc 124).
- **Item 2, a source back at another size (`f7c8f3b`):**
  - `SourceChannel::prepare_decode` (`include/source/source_channel.hpp:280`) on a geometry change:
    1. logs one info line;
    2. drops `geom_.aux_fd`;
    3. clears `dec_ready_`, then takes the normal init path, which recomputes the geometry, the band and the aux need.
  - The size locks of `NetMjpegSource::prime_first_frame` and `CameraV4L2::negotiate_format` are gone. The camera still requests the last mode but accepts the negotiated one.
  - Nothing holds an old-decoder buffer at that point:
    - attach runs only while the channel is not Live (thread rule, `source_channel.hpp:9-16`; Live is stored last, `:123`);
    - the frame thread gave the channel up in `handle_source_failure` (`pool_.discard`, `detach()`, `reset_source_analytics`, `src/app/pipeline.cpp:394-397`);
    - `frame_dispatch` uses the decoded fd synchronously (`pipeline.cpp:285`, `319`, `566`; the RGA `improcess` call of `RgaResizer::resize` is synchronous);
    - `MppDecoder::init` tears the old decoder down first (`src/media/mpp_decoder.cpp:66`), aux included (`:231`).
  - The analytics reset follows the new `attach_seq`: `update_auto_orient` (`pipeline.cpp:518-524`) calls `AutoOrient::reset` with `raw_h > raw_w` of the new geometry, and `reset_source_analytics` resets the tracker, smoother, global tracks and sink (`:375`).
  - Every frame carries its own `src_w/h` and band.
  - Single view: the stream layout stays at its startup size, and a new aspect is letterboxed into it.
  - Side effect: a USB camera in another mode is no longer refused by `trial()`, so a re-attach can adopt any free MJPEG camera. That only matters with an extra camera that is not configured.
  - Host tests:
    - `test_source_channel`: attach at 640x480, detach, attach at 1280x720 gives Live, a second `init`, the new `raw_w/h`, `w/h` and band, and `attach_seq` + 1. With a 64 px model the aux is requested again at the new size, and a failed re-init retries.
    - `test_net_mjpeg_source`: a 32x16 reconnect after 16x16 is adopted.
  - Live (`build/run_117_resize.log`): USB + `tools/mjpeg_replay.py` serving a 640x480 clip, then the server is stopped and a 1280x720 clip is served on the same port (ffmpeg's `-listen 1` mpjpeg output sends no boundary by default and uses chunked encoding).
    - Log sequence: `geometry 640x480` -> `detached` -> 3 x `Connection refused` -> `connected (1280x720)` -> `geometry changed 640x480 -> 1280x720, re-initializing the decoder` -> `re-attached - geometry 1280x720` -> `warm-up done`.
    - s1 frames per window: `100` before, `8 / 28` around the change, `100` after.
    - Frame: `build/shots/pr117_resize.png` (the 16:9 tile letterboxed in its 4:3 cell, detections on it).
- **Item 3, `sdk-include` (`b1e8265`, `b2005a8`):**
  - `rules_lint.sh` flags `<rga/...>` and a bare MPP header (`rk_*.h`, `vpu.h`, `vpu_api.h`, `mpp_*.h`). Review widened the list from the issue's five names to every distro header in `/usr/include/rockchip`.
  - Probe `tests/tidy_probe/lint/src/sdk.cpp`; CONTRIBUTING line. Tree: 0 findings.
- **Item 4, `set_core_mask` (`7a7fd06`):**
  - The case labels are the `rknn_core_mask` enumerators, with an explicit `RKNN_NPU_CORE_AUTO` case.
  - The one cast stays at the `rknn_set_core_mask` call, after the value is known to be an enumerator. Casting an arbitrary `unsigned` to the unscoped enum first could leave its value range.
  - The comments state the contract. No behaviour change.
- **Item 5, Re-ID ratio guard (`aaa581a`, `9a9d427`):**
  - `rga_limits::reid_crop_needs_aux` is host-tested: the OSNet pair, exactly 8x, over 8x per axis.
  - `Pipeline::start_reid` releases the worker with one error line naming both sizes and the 8x limit; recognition runs on.
  - The M-9 known leftover ("Re-ID crops get no RGA3 aux pass") is closed by this guard.
- **Item 6, MJPEG part deadline (`5ba412d`, `daacffc`):**
  - `PartDeadline` arms:
    - the header lines: `kPollMs` from their first byte;
    - between the end of the headers and the first body byte: a plain `kPollMs` watchdog;
    - the body: `kPartMs` from its first byte.
  - `MultipartReader::body_bytes()` is host-tested.
  - `test_net_mjpeg_source`:
    - header right after a frame, body after a 1.5 s gap in 5 pieces 1 s apart -> Part;
    - a dripping body -> Lost at ~6.5 s;
    - dripping header lines -> Lost at ~3.5 s.
- **Known leftovers closed:** the three of the Audit P2 PR 3 section (M-9 Re-ID aux pass, the blocking `getaddrinfo()`, the part deadline during the idle gap); that line is removed.
- **Size:** `sizeof(Pipeline)` `2,061,640 -> 2,062,344` B (`+704` = 4 sources x 176 B of `BufferedSocket::Lookup`: `gaicb`, `addrinfo`, two strings).
- **Verification:**
  - Full gate rc=0: `65` unit suites / `9,357` checks, `6` TSan suites / `23` checks, 2-pass tidy `0` findings, rules-lint `0` findings / `7` allowed.
  - Layer A pool 1 and pool 3 `cmp`-identical to `reference/ref_evening.csv` (`1063` frames); Layer B `reference_chain` max `|d|` 0.
  - Live with the viewer (`build/run_117_*.log`), with no warn / error line in a, b and c:

| run | FPS |
|---|---|
| a) USB single view | `24.6` (camera-paced) |
| b) USB + phone (2x1) | `51.0` |
| c) USB + phone + absent (2x2) | `49.4` |
| d) item 1, unresolvable host | see item 1 |
| e) item 2, size change | see item 2 |
| f) USB `light-usb-replug off` / `on` with the phone | `44.736` |

  - Run f: `detached`, NO SIGNAL publishing (`idle_a` 122 per window), `re-attached - geometry 1280x960`.

## `soft-rtos` — `platform/` extraction, `Pipeline` decomposition & soft-RT

- **Architecture (`#119` item 4):** Extracted SDK-free POSIX/thread primitives into `include/platform/` + `src/platform/` (`JoiningThread`, `BufferedSocket`, `TcpPullServer`, `tcp_send_chunk`), separated FFmpeg AVIO binding into `include/net/tcp_avio.hpp`, moved `reid_queue.hpp` to `include/npu/`, and decomposed `Pipeline` into stage owners under `include/app/` + `src/app/` (`SourceSupervisor`, `Preprocessor`, `AnalyticsStage`, `StreamOutput`).
- **Soft-RT & Stage F (`#119` item 5):** Added `scripts/isolate_rt.sh` (A55 `0-3` system/user/init slices, IRQ pinning for `eth0`, `xhci-hcd`, GPU, RGA2/RGA3, JPEGD, RKVENC, NPU cores 5-7, `vm` tuning, `/dev/cpu_dma_latency=0`), `scripts/run.sh` RT wrapper (`-p LimitMEMLOCK=infinity`), `pin_current_thread_rt()` (`SCHED_FIFO` 80/70/60/50 on A76), and `lock_process_memory()` (`mlockall`). Completed Stage F (`ecd282b`): `StreamOutput` runs on a dedicated `JoiningThread` (`SCHED_FIFO` 60) with SPSC drop-oldest `PublishJob`/`IdleJob`, `wait_slot_free()` before NPU slot reuse, `drain()` on exit, and thread-safe `OverlayPerfWindow::merge()` / `EncPerfWindow::merge()`.
- **Capture timestamps & queue age bound (`#103` item 1.4, `#105`):**
  - `EncodedFrame::cap_us` populated from `V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC` (`CameraV4L2::last_cap_us()`) and `CLOCK_MONOTONIC` (`NetMjpegSource::last_cap_us()`), propagated through `SourceChannel::poll()` and `Pipeline::step()`.
  - `BasicPacketQueue` (`include/core/packet_queue.hpp`, `b24319f`) bounds queued packet age to `kDefaultMaxAgeUs = 300000` (300 ms), flushing the queue and re-arming the key gate on breach (`H264Encoder` forces IDR on the next frame); covered by `age_limit` in `tests/test_packet_queue.cpp`.
- **Latency & correctness fixes (`#105`, review):** `EncodePacer` VFR cadence tracking with stale-source reset and out-of-order guard, `SO_SNDBUF=64 KiB` + `TCP_NOTSENT_LOWAT=16 KiB` + `SOCK_NONBLOCK`/`POLLOUT` send loop, `YoloDecode` `sync_output()`, `SourceSupervisor::next_frame()` non-spinning `NotReady` backoff, and `GpuBoxDrawer::init()` / `attach_slot()` `EGL_NO_CONTEXT` release.
- **Verification (`b24319f`):** `./scripts/build.sh` PASS (`9420` unit checks, `23` TSan checks, 2-pass `clang-tidy` `0` findings, `rules-lint` `0` findings / `7` allowed); Layer A `ref_replay.sh` `1063` frames `cmp`-identical to `reference/ref_evening.csv`; live smoke `--frames 60` PASS (`39.392 FPS`, `mlockall(MCL_CURRENT|MCL_FUTURE) OK`, `enc=0.0 ms`, `0` warnings/errors).
- **Automated latency & stream measurements (`#105`, `#119` item 1, on `d9ca884`):**
  - **R2 (USB-only `/dev/video20`, 20 s `tcp://127.0.0.1:1234` pull):** `407` H.264 packets (`640x480`), `0` H.264 decode errors (`ffmpeg -v error`), `ss -tmi Send-Q = 0` across all 4 samples, `mux pkts=100..101 mw_hist=[100..101,0,0,0] ww=0 pq_max=1`, `enc dt_max=53.0 h264_max=0.9 cmp_max=0.3 qflush=0`, `ovl gpu_max=0.1..0.2 sync_max=0.4..1.2 ftmo=0`, `~22.4 FPS`.
  - **1-source loopback (`--net-src` 25 FPS tagged 6-bit MJPEG -> `ffmpeg` decode):** `287` steady samples (`297` raw): `min=190.0 ms`, `median=191.0 ms`, `p90=197.2 ms`, `max=218.1 ms` (includes `ffmpeg` decode + pipe).
  - **R5-equiv 2-source (`/dev/video20` + 25 FPS tagged 6-bit MJPEG -> `ffmpeg` decode):** `118` steady samples (`128` raw): `min=190.3 ms`, `median=260.7 ms`, `p90=278.6 ms`, `max=295.1 ms` (`44.1..44.2 FPS`, `enc admit=101 skip=217 dt_max=65.6 h264_max=1.5 cmp_max=1.3`, `ovl gpu_max=0.2 sync_max=0.6 ftmo=0`).
- **Verification (`919a394`):** `./scripts/build.sh` PASS (`9438` unit checks, `23` TSan checks, 2-pass `clang-tidy` `0` findings across main/rules/rules-lint); Layer A `ref_replay.sh` `1063/1063` `cmp`-identical to `reference/ref_evening.csv`; live `--net` 10s (`/dev/video20` + local `ffmpeg -v error` on `:1234`) PASS (`0` decode errors, `cmp_max=0.5 ms`, `gpu_max=0.7/0.1 ms`, `sync_max=1.7/0.5 ms`, `ftmo=0`, `300` frames at `23.568 FPS`, wall `~25.1 FPS`); NO SIGNAL `IdlePlate` centered without border verified in 2-cam live run.
- **`cyclictest` baseline (`#119` item 5b):** `sudo -n cyclictest -m -Sp90 -i1000 -D10s -q` (stock kernel without `isolcpus`): A55 cores `0-3` min `4 us`, avg `5 us`, max `28-238 us`; A76 cores `4-7` min `1 us`, avg `1 us`, max `5-8 us`.
- **Remaining open items (`#105`, `#119`):** `#105` (user-paused; automated R2/1-source/R5-equiv measurements recorded above); `#119` item 2 (`cam=` 48.5 ms vs 38 ms: `/dev/video20` has no `exposure_time_absolute`).

## `soft-rtos` — Phases 1–4 progress (`#123`–`#126`)

- **Phase 1 (`#123`, `ad5e81d`, closed):** `prefault_current_thread_stack(128 KiB)`, `configure_rt_allocator()` (`M_TRIM_THRESHOLD=-1`, `M_MMAP_MAX=0` before `mlockall`), `read_thread_page_faults()` (`getrusage(RUSAGE_THREAD)`), and `[perf] rt step_p99=.. deadline_miss=.. minflt=.. majflt=..` in `PerfReporter`. Live 3,000-frame run (`--device /dev/video20 --net --net-h264`): `minflt=0 majflt=0` across all 28 windows, `deadline_miss=0` across all 27 post-warmup windows.
- **Phase 2 (`#124`, `06fd8ac`, follow-up `a8f125e`, closed):** Lock-free 512-slot MPSC `AsyncLogSink` (`include/platform/log_sink.hpp`) drained on `cpu0-3` (`SCHED_OTHER`), stack-buffered `Log::Line` (`include/core/log.hpp`), and `PiMutex`/`PiCondVar` (`PTHREAD_PRIO_INHERIT`, `CLOCK_MONOTONIC`, `include/platform/pi_mutex.hpp`) wired into `PacketQueue`, `NetSessionGate`, `InferSlot`, `StreamOutput`, and `ReidQueue`. Slow `stdout` test (50 ms/line): `step_max=52.2 ms`, `sync_max=1.8 ms`, `deadline_miss=0`.
- **Phase 3 (`#125`, `dd2f083`, closed):** Dependency-free `SdWatchdog` (`NOTIFY_SOCKET`, 1000 ms cadence, `include/sys/sd_watchdog.hpp`), `WatchdogSec=5s` + `Restart=on-failure` in `scripts/run.sh`, and `sched_rt_runtime_us=-1` (restored on exit) in `scripts/isolate_rt.sh`. Live `SIGSTOP` test triggered systemd restart in ~7 s (`pid 891694 -> 891771`), restoring `sched_rt_runtime_us=950000`.
- **Phase 4 (`#126`, closed via PR `#127` + Stage B + PR `#128`):**
  - Added `scripts/run_bench.sh` (`cyclictest -t4 -a 4-7 -p 80 -m -i 1000 -l $LOOPS -q` under full `--device /dev/video20 --net --net-h264` load + `[perf] rt` check).
  - Baseline under load on stock `5.10.226` (`CONFIG_PREEMPT_VOLUNTARY=y`, `CONFIG_NO_HZ_FULL` unset): `T:0 Max=101 us`, `T:1 Max=642 us`, `T:2 Max=215 us`, `T:3 Max=329 us` (`cyclictest_max=642 us`).
  - **Stage B kernel (`5.10.226-preempt #7 SMP PREEMPT`, `rk3588-cpp-mipi0.dtb`):**
    - Built with `CONFIG_LOCALVERSION="-preempt"` (separate `/lib/modules/5.10.226-preempt/` with `aic8800_bsp.ko` / `aic8800_fdrv.ko`, `/etc/rc.local` selects by `uname -r` with fallback to `/system/lib/modules/`), `CONFIG_PREEMPT=y`, `CONFIG_NO_HZ_FULL=y`, `CONFIG_RCU_NOCB_CPU=y`, `CONFIG_NVME_HWMON=y` (`CONFIG_HWMON=y`, `CONFIG_NVME_CORE=y`).
    - Bootargs in `rk3588-cpp-mipi0.dts`: appended `isolcpus=4-7 nohz_full=4-7 rcu_nocbs=4-7 irqaffinity=0-3` (verified via `/sys/devices/system/cpu/isolated` and `nohz_full` = `4-7`).
    - Native NVMe temperature via `/sys/class/nvme/nvme0/hwmon7/temp1_input` (readable without `sudo`); `/usr/local/bin/rk3588-temps.sh` updated to read `hwmon*/temp1_input` divided by `1000` (with fallback to `nvme smart-log`).
    - `cyclictest` under load (`5.10.226-preempt`): Max `218-281 us`, avg `5-8 us` (peaks from non-threaded accelerator/NPU hardirqs intentionally pinned to `cpu4-7` by `scripts/isolate_rt.sh`). PR `#128` (`ec4e022`) raised default `MAX_JITTER_US` in `scripts/run_bench.sh` from `150` to `350` (`run_bench.sh` PASS: `218 us < 350 us`).
  - **1-hour A/B stress test (`--device /dev/video20 --net --net-h264 --net-port 1234`):**
    - `5.10.226` baseline: `71,984` frames in `3606.680 s` (`19.959 FPS`), `cam=47.6 ms`, `sum=75.3 ms`, post-warmup `step_p99` median `52.8 ms` (max `53.3 ms`), `deadline_miss=0` (720/720), `minflt=0 majflt=0` (721/721), `qflush=0`, `ww=0`, `pq_max=1`, `AsyncLog dropped=0`, `VmRSS` `327,328 -> 327,688 KiB`, `Send-Q > 0` in `6/60` (max `15604`).
    - `5.10.226-preempt`: `89,830` frames in `3601.687 s` (`24.941 FPS`), `cam=37.6 ms`, `sum=65.0 ms`, post-warmup `step_p99` median `43.2 ms` (max `44.8 ms`), `deadline_miss=0` (719/719), `minflt=0 majflt=0` (720/720), `qflush=0`, `ww=0`, `pq_max=1`, `AsyncLog dropped=0`, `VmRSS` `328,040 -> 328,412 KiB`, `Send-Q > 0` in `6/60` (max `15040`), NVMe `hwmon` `51.9-55.9 C`.

## Post-RTOS Sprints, Streaming Stabilization & Fan-Out (`PR #134`–`#141`)

- **Audit Sprint 3 — Scale & ML (`5bf52ce`, PR `#134`):** 6-slot NPU tensor pool across 3 workers, per-source FIFO, `LbGeom` affinity with `next_slot_` rotation, `wait_any_slot_free()`, `SCHED_FIFO` removed from `ReidWorker`, both RGA3 cores (`CORE0`/`CORE1`) enabled, P5->P3 `YoloDecoder` (`kNmsTopK=384`), `kMaxGlobalTracks=64`, `kMaxTracks=16`, `kConfMaxAgeMs=360`, and `BoxFilter` `dt >= 1e-3f`.
- **PTS continuity & Wi-Fi streaming (`5556c4f` -> `2e3e762` -> `6988e11`, PRs `#135`–`#137`):**
  - `BasicPacketQueue::push(..., on_flush)` + `SessionPtsFilter::rebase_flushed_key()` eliminated `qflush` overflow loops and `+314..+722 ms` PTS jumps (`0` jumps across 200K fuzzer / 2,868 key-flushes); added `--net-gop` (`net_gop=50`, `net_bitrate=2000`).
  - Live 2.4 GHz Wi-Fi soak (`3h 48m`, 2,748 windows, 2 sources): `clamp=0`, `eagain=0`, `~53.6 FPS`, `mpv` `0` `(Buffering)`, `0` dropped frames, `~10.4 KiB` (`0.0 s`) cache.
  - Tagged loopback (`#105`, `2000 kbps / gop 50`): 1-source `640x480` median `111.7 ms` (`p90 112.0 ms`); 2-source `1280x480` median `125.8 ms` (`p90 127.7 ms`).
  - Paired `/dev/video20` test (`#119`, `c719ba7` vs `5556c4f` vs `6988e11`, `exposure_auto=3`): identical `cam=55.6 ms` (`~16.5 FPS`) on all three builds; `#105` and `#119` closed.
- **Track A soak & Stage 10 Backpressure (`b0cf1ca` -> `1545f31`, PRs `#138`–`#139`):**
  - 180 s multi-source soak (`--pool 3`, Re-ID, `--net-h264`): 4 sources sustained `89.01 FPS` (`~22.25 FPS/source`, `rga=1.0 ms`, `h264_max=3.3 ms`, `~13%` SoC CPU, `359.6 MiB` RSS) — confirmed RGA/VPU are not bottlenecks (M4 async RGA deferred).
  - Stage 10 `EncodePacer` 4-level backpressure hysteresis verified under `~360 kbps` throttled TCP client (2 sources): `qflush=0`, `pq_max=7/32`, `49.443 FPS`.
- **V4L2 `poll(2)`, Re-ID `[perf]` & Multi-viewer Fan-Out (`a3a87c7` -> `694e35d`, PRs `#140`–`#141`):**
  - Event-driven `::poll(2)` in `SourceSet::wait_any()` cut `/dev/video20` `eagain` from `~1500/5 s` to `[0, 0, 0, 0]` (`49.07 FPS` 2-src, `88.59 FPS` 4-src); lock-free `[perf] reid` telemetry (`crops/drops/matches/ms_max`) verified live.
  - Standalone `modules/ts_fanout/ts_fanout.cpp` (`127.0.0.1:1234 -> 0.0.0.0:1236`, A55 `cpu 0-3`, `0.1%` CPU, on-demand upstream with `1500 ms` grace) verified with 2 simultaneous viewers and `enc=0.0 ms` idle sleep at 0 viewers.
  - Full gate on `master`: `light_ai_tests` `10,208/10,208`, `light_ai_tests_tsan` `6,207/6,207`, `rules_lint.sh` PASS (`243` files, `0` findings), 2-pass `clang-tidy` `0` findings.
- **Audit PR C — `NonCopyable<T>` / `NonMovable<T>`:**
  - `include/core/non_copyable.hpp`: two empty CRTP bases. 47 classes in `include/` moved from hand-written `= delete` members to them (45 `NonMovable`, 2 `NonCopyable`: `JoiningThread`, `RknnEngine`); 148 `= delete` lines removed.
  - `custom-no-inheritance` allows only these two, `private` and non-virtual; every other base is still a finding, and so is a specialization or a look-alike of the two names.
  - A type-trait comparison before / after (47 classes: size, alignment, 18 traits) differs only in `is_aggregate` of `MuxSession::FcGuard` (got an explicit constructor) and `RkmppDrmPool<N>` (only a default-initialized member).
  - Full gate on the PR branch: `light_ai_tests` `72` suites, `10,210/10,210`, `light_ai_tests_tsan` `6,207/6,207`, `rules_lint.sh` PASS (`245` files, `0` findings), 2-pass `clang-tidy` `0` findings; Layer A cmp-identical (`dcdd7d98869860f8`).
- **Audit PR-Hotfix 1 — 4 P0 defects:**
  - `BasicSourceSet::stalled()` now fills `out.src`: a stall seen through a silent `poll_fd()` named channel `-1` (or the previous frame's channel). `SourceSupervisor::handle_failure()` turns an index outside `[0, size())` into a fatal `Failed`.
  - `MppDecoder::decode()` stops when `make_packet()` built no packet (bad input, no SOI/EOI): `submit_input()` is no longer reached with `pkt_ == nullptr`.
  - `ts_fanout`: `EMFILE` / `ENFILE` / `ENOBUFS` / `ENOMEM` in `accept4()` take the listener out of `epoll` for `100 ms` (or until a client is dropped); `ECONNABORTED` / `EPROTO` are retried. Loopback check with `RLIMIT_NOFILE=7`: `3.00 s` CPU per `3 s` before, `0.00 s` after, the waiting client accepted once a descriptor was freed. Not installed, service not restarted.
  - `BufferedSocket::send_all()`: `poll(POLLOUT)` in `100 ms` slices + `MSG_DONTWAIT`, one `5 s` deadline (`kSendMs`), observes `cancelled()`.
  - Full gate on the PR branch: `light_ai_tests` `72` suites, `10,218/10,218`, `light_ai_tests_tsan` `6,207/6,207`, `rules_lint.sh` PASS (`245` files, `0` findings), 2-pass `clang-tidy` `0` findings. On the old code the new source-set checks fail and the send-cancel test hangs. No live camera run.
  - Open (review): a packet dropped for a missing SOI/EOI is `Ok` with `fd = -1`, so it does not count in `SourceChannel`'s `dec_err_streak_`, and the stall detector stays quiet while `dequeue` succeeds. A source that sends only truncated frames stays Live without a picture and logs one warning per frame. Likewise, a failed `mpp_packet_init_with_buffer()` (its result is not checked) now ends the call as that same `Ok`.
- **Audit PR-Hotfix 2a — 15 P1 defects:**
  - NPU / RGA / GL: `~InferencePool()` destroys the engines back to front (importers before `engines_[0]`, the owner of the shared input dma-bufs); `GpuBoxDrawer::make_current()` returns `bool` and a failure in `draw_slot()` / `sync_cpu()` switches `OverlaySink` to the CPU fallback (`done()` skips only the GL deletes); `TensorRef` / `CropImage` carry `dma32` and `crop_resize()` does not submit an `RGA2_CORE0` job without it or on the two-pass path (Rockchip RGA FAQ A1.9).
  - Platform / main: the `try` block covers `ProcessEnv` and `AsyncLogSink` (a startup throw there exits `3`), `mallopt` runs before the first thread and `mlockall` after the `Pipeline` constructor; `TcpPullServer::listen()` clears `aborted_`, `ECONNABORTED` / `EPROTO` are retried, socket options are set before the fd is published; `SdWatchdog` sends `WATCHDOG=1` only with a positive `WATCHDOG_USEC` and a matching (or unset) `WATCHDOG_PID`; a truncated `AsyncLogSink` line keeps its newline.
  - Source / fan-out: the corrupt-buffer streak is no longer cleared after `skip_to_newest()`; the USB probe opens `O_RDWR | O_NONBLOCK`; `Host:` brackets an IPv6 literal (defensive only: `BufferedSocket` resolves `AF_INET`, so an IPv6 source does not connect) and a chunked response is rejected; `ts_fanout` syncs on 3 sync bytes only and drops each client's ring when the upstream closes.
  - Core: `BasicPreviewRing` copies the frame outside `mx_` into a third preallocated buffer and swaps it in; `BasicPacketQueue` notifies outside `mx_`; a synchronous `Log::Line` restores the stream flags and no longer zero-fills its buffer; the EXIF bounds checks subtract instead of adding, `probe_jpeg_sof()` / `jpeg_frame_check()` reject `nullptr`.
  - Full gate on the PR branch: `light_ai_tests` `72` suites, `10,282/10,282`, `light_ai_tests_tsan` `11` suites, `6,209/6,209`, `rules_lint.sh` PASS (`245` files, `0` findings), 2-pass `clang-tidy` `0` findings; `ts_fanout` builds without warnings; Layer A (`--pool 3`) cmp-identical (`dcdd7d98869860f8`). No live camera run; `ts_fanout` not installed, service not restarted.
  - Open (review): if the `InferencePool` constructor throws in `setup_io_shared()`, the destructor does not run and `std::vector` still destroys `engines_[0]` first (startup-failure path only). `ts_fanout` may have sent part of a TS packet before the upstream closed; the viewer's demuxer has to resync across that seam.
- **Build acceleration — `BUILD_ON_A76=1`, tidy preprocessor memo, tests at `-O2`:**
  - `scripts/a76_slot.sh`: preflight + 4 `flock` slots, one compile or `clang-tidy` job per core of the isolated A76 `4-7`; used by `build.sh`, `test.sh` and `tidy_run.sh` with `BUILD_ON_A76=1` (default `0`). Passed through `CMAKE_RULE_LAUNCH_COMPILE`; CMake `3.18.4` ignores that variable on its own ("Manually-specified variables were not used"), so both `CMakeLists.txt` files forward it to the global property. `a76_slot` is absent from all four compile DBs; during the build `cc1plus` and `clang-tidy` were sampled on cores `4-7` only, at most 4 at once.
  - `tidy_cache.py`: each TU is preprocessed once per run (digest + `stat` stamps in `build/tidy/pp-cache`), `--version` once per run / pass. The key format changed, so the first run after the change misses the whole `build/tidy-cache`.
  - Wall time on the RK3588 (one run each), objects cleaned, tidy cache warm (`264/264` hits); before = `master` `5496bc7`:

    | Stage | Before | After, `BUILD_ON_A76=0` | After, `BUILD_ON_A76=1` |
    |---|---|---|---|
    | Main build | `73.3 s` | — | `25.6 s` |
    | `light_ai_tests` compile + link | `155.2 s` | `114.8 s` | `39.0 s` |
    | Unit run + TSan build and run | `53.8 s` (TSan `30 s`) | — (TSan `30 s`) | `37.2 s` (TSan `13 s`) |
    | Tidy, all cache hits | `71.4 s` (passes `66 s`) | passes `33 s` | `18.7 s` (passes `13 s`) |
    | **Whole gate** | `353.7 s` (sum of the stages) | `279.3 s` (one `build.sh`) | `119.8 s` (one `build.sh`; stages `120.5 s`) |

  - One factor at a time: `-O2` alone takes the test compile from `155.2 s` to `114.8 s` (A55, `-j8`), the A76 slots from there to `39.0 s` (`-j4`); the memo takes the warm tidy passes from `66 s` to `33 s` (7 jobs both).
  - `BUILD_ON_A76=1 ./scripts/build.sh`, incremental with a warm cache: `46.4 s`.
  - Cold tidy (`TIDY_NO_CACHE=1`, so without the memo; 6 `TIDY_FILES` chunks of 22 TUs, summed): `1555 s` (`0`, 7 jobs) → `555 s` (`1`, 4 jobs), `2.8x`. First run on the new key format with `BUILD_ON_A76=1` (same chunks): `575 s` (main `524 s`, rules `51 s`).
  - Review fix: the CMake cache keeps the launcher, so without `BUILD_ON_A76=1` in the environment `a76_slot.sh` now runs the command unpinned. Checked: a manual build of the tests with the cached launcher ran `cc1plus` on cores `0-3` only. The `119.8 s` run is after this fix, the other figures before it (it does not change what a `BUILD_ON_A76=1` job runs).
  - Full gate in both modes: `light_ai_tests` `72` suites, `10,282/10,282`, `light_ai_tests_tsan` `11` suites, `6,209/6,209`, `rules_lint.sh` PASS (`245` files, `0` findings), 2-pass `clang-tidy` `0` findings, no TU without a cache key. `shellcheck` is not installed on the board. No live camera run.
- **Audit PR-Hotfix 2b — the 2 remaining architectural P1s (`SignalWaiter`, `BufferedSocket` DNS):**
  - Signals: `SignalWaiter` blocks in `poll({signalfd, quit eventfd}, 2, -1)` (before: a `100 ms` `sigtimedwait` tick); an armed signal only calls `StopFlag::request()`. `ProcessEnv::wake()` and the `SIGUSR1` handler are removed, so a wakeup can no longer be lost before `poll()` or put an `EINTR` into an SDK ioctl. `NetMjpegSource` / `BufferedSocket` now get `stop.wake_fd()` (before: `CameraV4L2` only) and poll it, level-triggered and never read, next to the socket.
  - DNS / connect: `connect()` tries every `ai_next` address under one `kConnectMs` deadline; `getaddrinfo_a()` is called directly, with no scheduling guard: the only real-time switch, `pin_current_thread_rt()`, sets `SCHED_FIFO | SCHED_RESET_ON_FORK`, so threads created by such a thread, `libanl` workers included, start as `SCHED_OTHER` (the `SCHED_OTHER` submit thread of `ce4d1fc` had no effect and is removed, ablation rule); `~BufferedSocket()` calls `gai_cancel()` first and, on `EAI_NOTCANCELED`, still waits for the request, which lives in the object.
  - New tests: the wake fd ends a blocked `poll()`; a stop taken before `poll()` is not lost; `~SignalWaiter()` takes `< 50 ms`; the wake fd alone ends `fill()` / `fill_until()` and cancels `send_all()` / `connect()`.
  - Full gate on the PR branch: `light_ai_tests` `72` suites, `10,293/10,293`, `light_ai_tests_tsan` `11` suites, `6,209/6,209`, `rules_lint.sh` PASS (`245` files, `0` findings), 2-pass `clang-tidy` `0` findings; `signals` and `buffered_socket` `--repeat 20` without failures; Layer A (`--pool 3`) cmp-identical (`dcdd7d98869860f8`, `1063` frames) at `ce4d1fc`, not rerun after the submit thread was removed (the replay connects to a numeric host, so it does not call `getaddrinfo_a()`). No live camera run.
  - Open (review): no unit test covers a lookup with several addresses or `EAI_NOTCANCELED` in the destructor, and no test pins the `SCHED_RESET_ON_FORK` flag of `pin_current_thread_rt()`. An address that never answers uses the whole deadline, so the later ones are not tried. The destructor's wait on `EAI_NOTCANCELED` is bounded only by the resolver's own timeouts.
- **PR-P2a — defensive API hardening and media / network / `ts_fanout` P2 fixes (12 audit P2 items):**
  - Core / config / sys: `draw_boxes_cpu` checks its arguments, skips non-finite boxes and clamps as `float` before the `int` cast (per-box helper); `YoloDecoder::decode()` refuses `heads == nullptr`, `n_heads <= 0` and a model side outside `(0, 65536]` or non-finite; sync `Log` ignores a null C string; the three glyph tables are `inline constexpr` (generator too); `parse_int` refuses `"+-5"` / `"+ 5"` (the digit check sits inside the `+` branch: applied to every input it would also refuse `"-5"`); `--cal-dir` is created only after the source-count check, the write probe carries the PID; `band_geom` computes in `int64_t`; `us_to_90k` is defined on the whole `int64_t` range; `apply_result` refuses a non-finite feature; the HTTP status line is parsed (`HTTP/<version> 200[ <reason>]`) instead of searched for `" 200 "`, so a non-`HTTP/` status line such as `ICY 200 OK` is now refused; `pin_current_thread_rt` clamps the priority to the kernel's `SCHED_FIFO` range (the `80` / `70` / `60` of the callers are unchanged).
  - Media / net / source: `InferencePool::submit` checks the slot index; a failed `info_change` buffer allocation flushes the decoder; `mux_write` returns an `av_packet_copy_props` error instead of muxing; a forced IDR sets `AV_FRAME_FLAG_KEY` with `pict_type` (`h264_rkmpp` reads `pict_type`); the encoder and the packet queue share one key-packet definition (`annexb::is_idr`); `NetPreview` waits `200 ms` (ends on quit) after a failed accept / open and unrefs its packet after each write; corrupt MJPEG parts behind the delivered frame of one burst stay in `err_streak_`.
  - `ts_fanout`: `3 s` timeout on a pending `connect()`; all active deadlines are combined for `epoll_pwait`; fixed pool of `--max-clients` client slots reused in place (no `256 KiB` moves; the slots are now committed at startup); send-side TCP options only on client sockets.
  - Not covered by unit tests (SDK code, review only): the `mpp_buffer_get` failure path, `mux_write`'s `copy_props` failure and the `NetPreview` backoff.
  - Open: `skip_buffered_parts()` counts only parts `frame_ok()` rejects; an `Oversized` / `Desync` result inside it still does not count (unchanged).
  - Consequence of `kSkipMax == kErrStreakMax == 4`: after a burst of a good part, 4 corrupt ones and another good one, the next `dequeue()` returns `EIO` (reconnect) although the last good part is still buffered.
  - Open (review): how MPP behaves after a failed `info_change` buffer allocation (whether the next frame signals `info_change` again) is not verified; the output frame keeps the old buffer, as before.
  - Full gate: `light_ai_tests` `72` suites, `10,378/10,378`, `light_ai_tests_tsan` `11` suites, `6,209/6,209`, `rules_lint.sh` PASS (`245` files, `0` findings), 2-pass `clang-tidy` `0` findings; `ts_fanout` builds without warnings; Layer A (`--pool 3`) cmp-identical (`dcdd7d98869860f8`, `1063` frames); Layer B `reference_chain` passes.
  - Extra checks: ASan + UBSan (with `float-cast-overflow`) fuzz, `100,000` steps each for `us_to_90k`, `band_geom`, `draw_boxes_cpu` and the status line, and `50,000` random MJPEG bursts over loopback against a streak model: no failure. `ts_fanout` loopback scenario (slow consumer in a middle slot, slot reuse, client limit, connect timeout, idle grace during a connect, SIGTERM): `18/18`, also under ASan + UBSan without leak detection.
  - Live smoke on the USB camera: H.264 TCP, two sessions, `150` frames each, first packet an IDR, no decoder error; through the in-tree fanout the early viewer is clean and the late one reports errors only before its first IDR; NUT preview, two sessions, `100` frames each, no decoder error. The installed `light-ai-fanout.service` was neither updated nor restarted.


## PR-Sweep + PR-P2b -- review MINORs, 4 audit P3 and the last 4 audit P2 (2026-11-28, `fix/audit-sweep-p2b`)

### Commit 1: PR-Sweep (review MINORs of #149-#154, 4 audit P3)

- No intended change of recognition or overlay output. One `NetworkInit` now lives in `OverlaySink` (also when no
  encoder or preview is built).
- Deviation: `a76_slot.sh` runs `taskset -c -- "$cpu" "$@"`. With `--` after the CPU list, `taskset` of util-linux
  `2.36.1` runs `--` as the program, and every compile of the A76 gate failed.
- Not taken: a tidy rule for the CRTP tag (`Tag == Derived`). An AST matcher with `equalsBoundNode` gave no false
  positive on class templates, nested and local classes, but it reported the correct tags of `TcpAvio` and
  `TcpPullServer`, which also have forward declarations.
- Not covered by unit tests (SDK, EGL or fault injection needed): the `poll()` failure of `SignalWaiter`, the
  `mpp_packet_init_with_buffer()` failure, `make_current()` without a context, the `ts_fanout` re-arm and its bound of
  `16` failed `accept4()` calls in a row, the integer clamp of `draw_one_box_cpu` (needs `w > 2^24`), and the XSI
  overload of `strerror_text` (not selected by this glibc).

### Commit 2: PR-P2b

Board: RK3588, `librknnrt` `2.5.0`, `librga` `1.10.6`, Mali-G610 `libmali` `g13p0` (EGL `1.4`, GLES `3.2`). A = the
binary of commit 1, B = the P2b binary; input = the loopback replay of `misc/ref_evening.mjpeg` (`1063` frames,
`--pool 3`).

**1. `rknn_dup_context()` -- kept.** `engines_[1..2]` are duplicates of `engines_[0]`; each queries its own tensor
attributes, and all duplicates are made before the first `setup_io()`. `3` runs per binary, alternating, no viewer;
each run's value is the median of its 1 s samples after the first `10 s`; the table holds the median of the runs:

| kB | A: 3x `rknn_init` | B: 1x `rknn_init` + 2x `rknn_dup_context` | B - A |
|---|---|---|---|
| `VmRSS` | `239,308` | `224,028` | `-15,280` |
| `RssAnon` | `94,976` | `94,412` | `-564` |
| drop of `MemAvailable` | `251,284` | `237,944` | `-13,340` |

All `6` runs: `infer=25.2 ms`, `~24.78 FPS`, no warning or error line. The YOLO model is loaded once instead of three
times (the Re-ID model has its own engine).

Sources and what they do not settle: the call is declared in `rknn_api.h` (`librknnrt` `2.5.0` SDK:
`int rknn_dup_context(rknn_context* context_in, rknn_context* context_out)`); the comment above it only repeats the
`rknn_init` text. Rockchip's
[RKNN2 SDK development guide `2.5.0`](https://github.com/airockchip/rknn-toolkit2/blob/master/doc/EN/02_RKNN2_SDK_Development_Guide_V2.5.0.pdf)
has a section `5.3.4`, "Multi-threaded reuse RKNN context" (seen as a heading anchor only: **its text was not read**),
and the [C API reference](https://github.com/airockchip/rknn-toolkit2/blob/master/doc/EN/05_RKNN2_Runtime_C_API_Reference_V2.5.0.pdf)
was not readable either. **Open:** no primary-source text read here states that duplicates may run `rknn_run`
concurrently on different NPU cores, or in which order the contexts must be destroyed. The code relies on the board
result for the first (3 workers, Layer A byte-identical, no error in any run; a changed `librknnrt` needs the same
check again) and destroys the duplicates before `engines_[0]`, which it already did for the shared input buffers.
Third-party copies of older guides say that context reuse is not supported when input, output, weight or internal
memory is allocated externally; here every duplicate is made while no context has IO memory yet.

**2. RGA.** The `imconfig( IM_CONFIG_SCHEDULER_CORE, ... )` call is gone: the RGA developer guide (`librga`
`2b32edc`, `docs/Rockchip_Developer_Guide_RGA_EN.md`) defines it as a default of the calling thread with a lower
priority than the API parameter, and every `improcess()` passes `im_opt_t.core`. Both passes of `resize()` now use one
even aux size, pass 1 with explicit rects; `crop_resize()` rejects an aux size beyond `8x` for either pass (its one
caller passes no aux). Layer A does not reach the two-pass path, so it got its own A/B: `60` frames scaled to
`5760x4320` (4:2:0), `--pool 3`, the box logs of A and B byte-identical (`fb888b8e20f2badf`), no RGA error. The 4:2:2
form that `ffmpeg -pix_fmt yuvj422p` writes (sampling `2x2:1x2:1x2`) is rejected by MPP with binary A; 4:2:2 input
was therefore not covered by this A/B.

**3. EGL / GLES.** Read on the board (surfaceless GBM display of `/dev/dri/renderD128`): `EGL_KHR_surfaceless_context`,
`EGL_KHR_fence_sync`, `EGL_ANDROID_native_fence_sync`, `EGL_KHR_image_base`, `EGL_EXT_image_dma_buf_import`,
`EGL_KHR_wait_sync` and `GL_OES_EGL_image` are all listed. Extensions are matched as whole names;
`EGL_KHR_surfaceless_context` is required before the context is created, `GL_OES_EGL_image` right after it
([`glGetString( GL_EXTENSIONS )`](https://registry.khronos.org/OpenGL-Refpages/es3/html/glGetString.xhtml)).
`sync_cpu()` prefers `EGL_KHR_fence_sync` (the log says `fence: khr`).

`glFlush()` at the end of `draw_slot()` -- removed as redundant, not as a speed-up. `sync_cpu()` follows every draw and
waits with `EGL_SYNC_FLUSH_COMMANDS_BIT_KHR`, which flushes the current context before blocking on an unsignaled
sync ([`EGL_KHR_fence_sync`](https://registry.khronos.org/EGL/extensions/KHR/EGL_KHR_fence_sync.txt); the fence is
issued in the same context), or calls `glFinish()`. `3` runs per variant, alternating, H.264 viewer attached, first perf window skipped:

| ms, range over the 3 runs | with `glFlush()` | without |
|---|---|---|
| `ovl gpu_max`, median / max | `0.1-0.2` / `0.2` | `0.1` / `0.1-0.2` |
| `ovl sync_max`, median / max | `0.6-0.7` / `0.6-0.7` | `0.6-0.7` / `0.6-0.9` |

No difference at the `0.1 ms` resolution of the log; `0` fence timeouts and no CPU fallback in all `6` runs. A final
viewer run of the finished binary: `gpu_max 0.1`, `sync_max` median `0.6`, max `0.7`, `24.8 FPS`.

**4. `importbuffer_fd()` cache -- rejected by the ablation rule.** A stand-alone benchmark of the full `improcess()`
time of the `resize()` job (NV12 `1920x1080` to a `640x360` band of a `640x640` RGB888 buffer, RGA3 cores alternating,
`IM_SYNC`, alternating blocks, `1920` jobs per variant per run, `3` runs):

| | `wrapbuffer_fd` | `importbuffer_fd` once + `wrapbuffer_handle` |
|---|---|---|
| median, ms | `1.744` / `1.762` / `1.760` | `1.746` / `1.758` / `1.755` |
| p99, ms | `1.810` / `1.834` / `1.827` | `1.809` / `1.817` / `1.823` |

The medians differ by at most `0.005 ms`, far under the `0.3 ms` per frame needed to pay for a handle cache with a
`PiMutex` and invalidation on fd close and reuse. This closes the fourth P2 without code. (The benchmark's absolute
time is above the `0.9-1.1 ms` of `resize()` in the pipeline log; only the A/B difference is used.)

**Known anti-patterns avoided:** a process-wide or thread-default RGA core instead of the per-job one; `strstr()` over
an extension list; `const_cast` to hand the master context to `rknn_dup_context()` (the handle is copied); a handle
cache keyed by fd without a measured gain.

**Gate (finished tree):** `light_ai_tests` `72` suites, `10,419/10,419`; `light_ai_tests_tsan` `11` suites,
`6,209/6,209`; `rules_lint.sh` PASS (`246` files, `0` findings); 2-pass `clang-tidy` `0` findings; `ts_fanout` builds
with `-Wall -Wextra -Werror`. Layer A: `dcdd7d98869860f8`, byte-identical to `reference/ref_evening.csv` (`1063`
frames, `--pool 3`). Layer B is the `reference_chain` unit suite.

## PR-Polish + RK3588 IRQ affinity A/B + 2-cam live validation (2026-11-28, `fix/polish-and-irq-ab`)

### Commit 1: PR #155 MINORs and edge-case tests

- Unit checks `10,419` -> `10,442` (`72` suites), TSan `6,209` (`11` suites), `rules_lint` `246` -> `247` files.
- Not taken, the CRTP tag tidy rule (`Tag == Derived`): the pinned clang-tidy `23.1.4` has no `canonicalDecl()` matcher
  in its dynamic registry (`Matcher not found`). With `equalsBoundNode` a correct tag is not recognised when the class
  has an earlier forward declaration, also a class template with one.
- `SourceSupervisor::handle_failure()`: its policy is now `core/source_failure.hpp` with host tests; the side effects
  (discard, detach, reconnect count) still need the SDK types.
- Final gate: green; Layer A `PASS`, `1063` frames, byte-identical to `reference/ref_evening.csv`
  (`dcdd7d98869860f8`); `modules/ts_fanout` rebuilt with `-Wall -Wextra -Werror`, no warnings.
- `tcp_abort_on_overflow`: the blocked-connect test leaves its case out when the sysctl is non-zero. This is a
  precaution only: on `5.10.226`, in a separate network namespace, a new SYN to a full accept queue was dropped
  (`connect()` timed out) with `0` and with `1`.
- Left as is: an unterminated quoted-string hides a following `chunked` (the specified behaviour); `POLLERR` on the
  quit eventfd of `SignalWaiter` still ends the loop without `stop_.request()`.

### IRQ affinity A/B (the last deferred P2 of the audit, `scripts/isolate_rt.sh`): baseline A kept

Primary sources (Rule 9; these pages describe the current kernel, the board runs `5.10.226-preempt`):

- <https://docs.kernel.org/core-api/irq/irq-affinity.html>: "if an IRQ controller does not support IRQ affinity then
  the value will not change from the default of all CPUs."
- <https://docs.kernel.org/admin-guide/kernel-parameters.html> (`isolcpus=`, `irqaffinity=`, `nohz_full=`,
  `rcu_nocbs=`): `irqaffinity=` sets the default IRQ mask; of the `isolcpus=` flags only `managed_irq` concerns
  interrupts, and only managed ones.
- <https://docs.kernel.org/timers/no_hz.html>: "Additional configuration is required to deal with other sources of OS
  jitter, including interrupts."

Known anti-patterns avoided:

- Expecting `isolcpus` / `nohz_full` to move device interrupts: each IRQ is set through `/proc/irq/*`.
- Trusting the written mask: `effective_affinity_list` and the `/proc/interrupts` deltas were checked. With the mask
  `0-3` all seven IRQs were delivered to CPU `0` only.
- Benchmarking through `run_bench.sh`: `run.sh` re-applies layout A on each start, so the layout under test was written
  after it, and read back after `cyclictest`.
- One run per variant or several changes at once: three alternating pairs, only the IRQ layout differs.

Setup: 1 camera (USB `s0`), `--pool 3 --net --net-h264` on port `1235` with a local `ffmpeg` consumer, Re-ID model
loaded (`0` crops: nobody in view), RT isolation of `run.sh`; `cyclictest -t4 -a 4-7 -p 90 -m -i 1000 -d 0 -l 15000`.
A: `rga3`, `rga2`, `jpegd` -> CPU `4`, the three `fdab0000.npu` IRQs -> CPUs `5`, `6`, `7`. B: all of them -> `0-3`.

| Run | cyc max, us (T0 T1 T2 T3) | `step_p99` / `step_max`, ms | `dec` / `rga` / `infer`, ms (sum) | FPS | miss, min/majflt | IRQs on 0-3 / 4-7 |
|---|---|---|---|---|---|---|
| A1 | 61 (61 19 32 20) | 52.1 / 52.1 | 1.4 / 1.1 / 25.1 (27.6) | 19.36 | 0, 0/0 | 0 / 2112 |
| B1 | 59 (59 54 47 54) | 52.0 / 52.0 | 1.5 / 1.1 / 25.2 (27.8) | 19.11 | 0, 0/0 | 2114 / 0 |
| A2 | 74 (51 60 58 74) | 52.1 / 52.1 | 1.5 / 1.1 / 25.1 (27.7) | 19.44 | 0, 0/0 | 0 / 2114 |
| B2 | 32 (25 31 32 30) | 52.0 / 52.0 | 1.5 / 1.1 / 25.2 (27.8) | 19.30 | 0, 0/0 | 2114 / 0 |
| A3 | 36 (36 34 33 19) | 52.0 / 52.0 | 1.5 / 1.1 / 25.2 (27.8) | 19.25 | 0, 0/0 | 0 / 2114 |
| B3 | 138 (38 138 135 130) | 52.0 / 52.0 | 1.4 / 1.1 / 25.2 (27.7) | 19.21 | 0, 0/0 | 2114 / 0 |
| median A | 61 | 52.1 | (27.7) | 19.36 | | |
| median B | 59 | 52.0 | (27.8) | 19.21 | | |

- Limits: FPS and `step_p99` follow the camera (`100` frames per 5 s window = 20 FPS; the FPS column includes startup);
  `2` post-warmup `[perf]` windows per run; `rga2` raised no interrupt under this load. All six runs: `fence: khr`,
  `375` frames admitted to the encoder, `eagain` / `clamp` / `qflush` / `ftmo` `0`, `VmRSS` about `314` MiB.
- Criterion: take B only for a median jitter at least `20 us` lower (or a clearly lower `step_p99`) with the
  `dec + rga + infer` sum at most `0.3 ms` worse and no FPS loss. The median gain is `2 us`, less than the spread inside
  each variant and `step_p99` is the same. FPS is bound by the camera (`[timing] TOTAL` reads `wall ~20.1` in all six
  runs; the `19.11`-`19.44` of the table counts the startup too). **Not met: `isolate_rt.sh` is unchanged** and the
  live affinity was returned to layout A.
- The cyclictest note of the `soft-rtos` section above (peaks from accelerator hardirqs pinned to CPUs `4`-`7`) gets no
  support here (another load): B3 reached `138 us` with none of the seven IRQs on CPUs `4`-`7`.

### 2-cam live validation (`s0` USB + `s1` phone, 90 s, binary of commit 1)

`./scripts/run.sh --box-log build/live2_box.csv` (both sources, `pool 3`, Re-ID and the H.264 profile of the local INI;
`--box-log` adds a synchronous CSV write and moves the smoother of non-person classes to a frame counter). Consumers on
the fan-out port `1236`: a local `ffmpeg` and an `mpv` window on a LAN PC (2.4 GHz Wi-Fi), whose window was captured
three times; the phone was on 5 GHz. One person walked in front of the cameras.

- `light_ai` exit status `0` (the `systemd-run` summary). The wrapper itself did not finish: after `light_ai` had
  stopped, the local `ffmpeg` did not leave on one `SIGTERM` while the relay kept its connection open, an outer
  `timeout` ended the wrapper and its `EXIT` trap cleaned up.
- `fence: khr`, `0` fence timeouts, no CPU fallback, `0` warning or error lines.
- `4403` frames in `89.258 s` = `49.33` FPS in total; per 5 s window after the first: `s0` `99`-`100` frames (20 FPS),
  `s1` `141`-`151` (28-30 FPS).
- `step_p99`: first window `65.0 ms` with `3` deadline misses; the other `16` windows `48.1`-`51.9 ms`,
  `deadline_miss 0`. `minflt` / `majflt` `0/0` in all `17` windows. `VmRSS` `334788` kB at `t` = 30, 60 and 88 s.
- `dec` / `rga` / `infer` `1.2` / `1.0` / `25.6 ms` (medians; `[timing] enc` reads `0.0`). Encoder: `1682` frames
  admitted in the `17` `[perf]` windows (the last seconds fall outside a window), `h264_max 1.9 ms`, `cmp_max 1.7`,
  `sync_max 2.2`, `dt_max 75.9`, `eagain` / `clamp` / `qflush` / `ftmo` `0`.
  `s1` `dq_max` `90`-`245 ms`, `0`-`9` MJPEG parts skipped per window.
- Local consumer: `1764` frames, `88.08 s` of stream; `27` "non monotonically increasing dts" messages of the null
  muxer (the direct consumers of the A/B runs print the same message, `10`-`11` per run).
- Re-ID: `[perf] reid` sums `crops=92 drops=0 matches=19`, `ms_max=18.8`.
- Cross-camera linkage is partial. `ConsoleReporter` (every 15th frame): `350` track entries, `183` with a global id,
  `4` global ids: `1` and `4` only on `s0`, `2` only on `s1`, **`3` on both** (`s0` `15` entries, `s1` `66`). In the
  viewer captures: near `t` = 50 s `s1` draws a box `#3` with a trail on a dark doorway with no person visible; near
  70 s the same `#3` on both views; near 86 s `#1` on `s0` while `s1` draws two boxes, `#11` and `#12`, on the one
  person. These two are local ids without a global one: the log has `s1` `id=11` and `id=12`, both confirmed at frames
  `2610` and `2625`, so two tracks followed one person.
- `s1` Wi-Fi ping (`ping -i 0.02 -c 1500 -w 35`, from about `t` = 12 s, real send interval `21.0 ms`): `1500` replies
  to `1504` requests; sequence numbers `20`, `557` and `840` were lost and `1504` had no reply when `ping` ended
  (`3` of `1503` = `0.20 %`; the summary of `ping` says `0.27 %`). RTT min / p50 / p95 / p99 / max
  `1.47` / `2.58` / `39.1` / `73.2` / `188.0 ms`; pauses over `50 ms`: `41` (`56` replies), over `100 ms`: `2`
  (`6` replies). No `102.4 ms` power-save period under this load (about `48` pings/s plus the MJPEG stream): RTT
  autocorrelation at `105 ms` `+0.02`, none of `51` gaps between
  spike onsets within `12 ms` of 1, 2 or 3 times `102.4 ms`.
- `s1` RTSP probe, after the run and outside the HTTP MJPEG path that `light_ai` reads (5 s `ffprobe`,
  `h264_ulaw.sdp` and `h264_pcm.sdp`, both over UDP, no TCP fallback needed): H.264
  High, level `3.2`, `720x1280`, `has_b_frames=0`, `30/1` FPS; audio `pcm_mulaw` 8 kHz / `pcm_s16be` 44.1 kHz. The
  first probe printed one macroblock decode error.
- `tools/person_jitter.cpp` on the box logs, **an offline proxy**: it assumes the fixed `kStepUs = 47037 us`
  (21.26 FPS), while `s0` ran at about 20 FPS and `s1` at about 29, both variable. Pixels in the scene; "lag" is the
  distance from the drawn centre to the raw box centre, not a time; "still" is a posterior speed under `20 px/s`.

| Source (CSV frames) | displayed box: median / mean / p90 jitter | centre median | lag median / `lag_p90` | still, displayed: mean / p90 (pairs) |
|---|---|---|---|---|
| `s0` (`1774`) | 6.75 / 7.86 / 15.22 | 4.56 | 3.99 / 11.49 | 0.81 / 1.71 (74) |
| `s1` (`2629`) | 7.28 / 8.46 / 16.34 | 5.16 | 4.28 / 10.94 | 1.35 / 3.13 (196) |

## Video PES packet length in the MPEG-TS muxer (2026-11-28, `fix/mux-pes-length`)

One muxer option in `MuxSession::setup_stream()`: `omit_video_pes_length=0` (the FFmpeg default is `1`). The two docs
fixes of the same change: the VFR `ffmpeg` probe flags (`docs/viewer.md`) and the USB camera exposure wording
(`docs/architecture.md`). Not in this change: the `dequeue -> PTS` and `EncodePacer` `fastest` items, and the `mpv`
`+noparse+nofillin` option (probed only; the recommended viewer command is unchanged). No issue: the plan was approved
by the user directly. Tier 2 (net / muxer) with an explicit fuzzer exception: one `AVDictionary` option, no new parser,
lock or state machine.

Rule 9 primary sources:

- FFmpeg formats documentation, `mpegts` muxer, `omit_video_pes_length`: <https://ffmpeg.org/ffmpeg-formats.html#mpegts-1>
- [`libavformat/mpegtsenc.c`](https://github.com/FFmpeg/FFmpeg/blob/master/libavformat/mpegtsenc.c): `AV_OPT_TYPE_BOOL`,
  default `1`. `PES_packet_length` = payload + header data length + 3, written as `0` above `65535`. Here `pts == dts`
  (`max_b_frames = 0`, `src/net/h264_encoder.cpp`), so the field is payload + 8: the payload limit is `65527` bytes, or
  `65521` bytes of raw H.264 when the muxer adds the 6-byte AUD (this assumes IDR frames already carry in-band
  SPS/PPS, which `ParamSetCache` ensures; extradata added by the muxer would lower the limit).
- [ITU-T Rec. H.222.0 / ISO/IEC 13818-1](https://www.itu.int/rec/dologin_pub.asp?lang=e&id=T-REC-H.222.0-201206-S!!PDF-E&type=items):
  `PES_packet_length` `0` is the unbounded form, allowed for video in a transport stream.
- [`libavformat/mpegts.c`](https://github.com/FFmpeg/FFmpeg/blob/master/libavformat/mpegts.c): with a non-zero length the
  demuxer calls `new_pes_packet()` and sets `stop_parse = 1` as soon as the PES is complete, without waiting for the
  next PUSI. A PES left short by a lost TS packet (UDP) is emitted at the next PUSI with `AV_PKT_FLAG_CORRUPT` and the
  warning `PES packet size mismatch`.
- `modules/ts_fanout/ts_fanout.cpp` (`find_ts_sync`, `feed_client_sync`) syncs on 188-byte TS packets (three `0x47`)
  and does not rewrite PES headers.
- The installed FFmpeg fork (build `129a3cf0d7`) was checked for the muxer and demuxer behaviour above.

Known anti-patterns we avoid: keeping the default `omit_video_pes_length=1` (one more frame held in every `libavformat`
viewer); truncating or rejecting frames over `65535` bytes (the `mpegtsenc` fallback to length `0` covers them); adding
FFmpeg to the SDK-free host unit tests (`tests/CMakeLists.txt`). As a consequence no automated test fails if the
option is removed.

Checks on the board:

- Full gate `rc=0`, no compiler warnings: `72` unit suites / `10,442` checks, `11` TSan suites / `6,209` checks, both
  tidy passes `0` findings; `rules_lint.sh`: `247` files, `0` findings, `6` allowlisted.
- Layer A replay (pool 3): `1063` frames, `cmp`-identical to `reference/ref_evening.csv` (`dcdd7d98869860f8`).
- Live, one USB camera at `640x480`, about 20 FPS, 12 s raw capture of the TCP port (`500` frames, exit `0`, no warning
  or error lines): `220` complete video PES, all with `PES_packet_length` `> 0` and equal to the real byte count; AUD on
  all of them; largest frame `28022` bytes of raw H.264, `0` TS continuity errors, `0` non-monotonic DTS (`ffprobe`).
  **The fallback for frames over `65521` bytes did not occur live**; it rests on the source reading above.
  `ffprobe` and `ffmpeg` report `PES packet size mismatch` for one PES, the last one, which the end of the capture cut
  (`3482` of `9993` bytes); with it removed, `ffmpeg` reports `0` mismatch and `0` corrupt messages.
- Demuxer hold, board `ffprobe -fflags nobuffer -show_packets` fed through a pipe at the PTS intervals: time from the
  last TS packet of a frame to the packet line. Control: a copy of the same capture that differs only in the two length
  bytes of each video PES, set to `0`.

| Same capture | measured | hold p50 / p95 / max |
|---|---|---|
| length `0` (old behaviour) | `176` of `178` | `100.2` / `100.4` / `104.2 ms` |
| length set (this change) | `177` of `178` | `52.1` / `52.2` / `52.4 ms` |

  That is `-48.1 ms` p50 and `-48.2 ms` p95. The remaining hold of about one frame was attributed to the H.264 parser in
  the earlier receiver-side A/B (`+noparse+nofillin`); that was not measured again here. This is a `libavformat` demux
  measurement on the board, not a glass-to-glass or `mpv` latency; 30 FPS was not measured.
- VFR probe flags of `docs/viewer.md`: on a two-camera capture recorded before this change, `ffmpeg -f null -` prints
  `12` "non monotonically increasing dts" lines and the command with `-fps_mode passthrough -enc_time_base:v demux`
  prints `0`. The new one-camera capture prints `0` both ways, so it does not tell the two apart.
- Headless `mpv` on the legacy Windows laptop through `ts_fanout` (`--vo=null`, one run each): the recommended
  low-latency options (`12 s`) and the same with `--demuxer-lavf-o-add=fflags=+nobuffer+noparse+nofillin` after
  `--profile=low-latency` (`10 s`). Both started, played to `--end` and exited `0`, with `0` decoder error or PPS lines,
  `0` buffering events (`low-latency` also sets `cache-pause=no`) and `0` VO or decoder drops. The second run shows only
  that the option works through the fan-out: its latency, picture and timestamps were not checked, so it stays out of
  the viewer command.

## `[perf]` dequeue latency telemetry and a read-only `mpv` reconnect probe (2026-11-29, `feat/perf-dequeue-latency`)

Two new latencies in the 5 s `[perf]` lines, both from one stamp: the dequeue time of a frame (`t1` in
`Pipeline::step()`) as `steady_clock` microseconds, carried as `dq_us` through `InferJob` and `FrameView`. It is not
`ts_us`, which on a USB source is the V4L2 capture time. Shared POD `LatencyStat` (`core/net_perf.hpp`) and
`steady_us()` (`core/perf_clock.hpp`); no new OS or driver call, lock, queue or allocation. No issue: the plan was
approved by the user directly. Tier 2 (more than 5 files, net path) with an explicit exception from the fuzzer and
Rule 9: POD telemetry only. Not in this change: the `EncodePacer` `fastest` / `nominal_fps` / `net_gop` work.

| Line | New fields | Meaning |
|---|---|---|
| `[perf] src`, per source | `pub_avg=` `pub_max=` | dequeue -> publish (the hand-off to the output stage), ms |
| `[perf] enc` | `lat_avg=` `lat_max=` | dequeue -> `encode_entry`, ms |

`encode_entry` is the clock read on entry of `NetEncoder::publish()` or `flush_dirty()`, the same value that becomes
the VFR PTS; the compose and H.264 times come after it. Only encodes that carry a frame are counted, at the entry:
also one whose compose or H.264 encode then fails (that ends the session) or whose session is already gone. A multi-view
`flush_dirty()` encode is counted once, from `dirty_dq_us_`: the **last** tile it deferred, so older tiles of the same
picture are not in the figure. Idle `NO SIGNAL` encodes are not counted. A window without samples prints `0.0`.

Checks on the board:

- Full gate `rc=0`, no compiler warnings: `72` unit suites / `10,456` checks, `11` TSan suites / `6,209` checks, both
  tidy passes `0` findings; `rules_lint.sh`: `247` files, `0` findings, `6` allowlisted.
- Layer A replay (pool 3): `1063` frames, `cmp`-identical to `reference/ref_evening.csv` (`dcdd7d98869860f8`).

Live, `scripts/run.sh` (`pool=3`, VFR) with a local `ffmpeg` viewer on the fan-out, no warning or error lines.
Ranges are the per-window `avg`; `max` is the largest over the same windows. The first window of each run is left out
(1-cam: `max` `82.7`; 2-cam: `102.9`). The camera ran at about `25 FPS` in these runs.

| Run | windows | `pub_avg` / `pub_max`, ms | `lat_avg` / `lat_max`, ms |
|---|---|---|---|
| 1-cam USB `s0`, `800` frames, `24.333 FPS` | 2-6 | `s0` `40.0-40.1` / `42.6` | `40.0-40.1` / `42.7` |
| 2-cam USB `s0` + MJPEG `s1`, `1500` frames, `54.183 FPS` | 2-5 | `s0` `35.4-36.1` / `60.4` | `40.8-42.6` / `66.4` |
| | | `s1` `33.9-35.1` / `64.8` | (one figure for both) |

An earlier pair of runs of this branch, before the `LatencyStat` / `steady_us()` refactor (same measurement points),
had the camera at about `20 FPS`: 1-cam `pub_avg` `42.5` / `pub_max` `42.7`; 2-cam `s0` `35.2-37.0` / `51.9`, `s1`
`34.3-35.0` / `60.3`, `lat` `41.1-43.2` / `74.5`.

`wait_any(20 ms)`: `SourceSupervisor::next_frame()` takes finished NPU slots only between waits on the source fds, and
an NPU completion does not end that wait (its extra wake fd is the `StopFlag` one). From the 1-cam stage averages
(`dec` `1.4` + `rga` `1.1` + `infer` `25.3` + `post` `0.3 ms`) a result is ready about `28 ms` after dequeue. It was
handed off at `42.5 ms` with a `50 ms` frame period (about `2.5 ms` to submit plus two `20 ms` timeouts) and at
`40.1 ms` with a `40 ms` period (the next camera frame ends the wait first). So about `12-14.5 ms` of the 1-cam
latency is this wait. This is derived from the code and the stage averages: the completion time of a frame is not
instrumented, and no change of the wait was measured. In 2-cam the frames of the other source end the wait more often
(lower `pub_avg`). In 1-cam `lat` is within `0.1 ms` of `pub`: the output thread adds next to nothing before the encode
entry. In 2-cam `lat` is above `pub`; it covers only frames that reach the encode entry, deferred `flush_dirty()` ones too (the
telemetry does not split the two).

Read-only probe of `mpv --demuxer-lavf-o-add=fflags=+nobuffer+noparse+nofillin` for a mid-GOP reconnect (headless
`mpv` on a Windows client through `ts_fanout`; three connections in one client session, `1 s` apart, below
`--idle-grace-ms 1500`; `--no-config --vo=null --ao=null --cache=no --profile=low-latency
--demuxer-readahead-secs=0 --demuxer-lavf-buffersize=4096`). The board kept one encoder session across all three.
"Failed frames" counts `Error while decoding frame!`, each with `non-existing PPS 0 referenced`; the start is the `mpv`
log time of `playback restart complete`.

| Variant | #1 | #2 | #3 |
|---|---|---|---|
| flags, `--end=8` (planned) | `rc=0`, start `0.10 s` | `rc=2`, no video, `8` failed | `rc=2`, no video, `24` failed |
| no flags, `--end=8` (control) | `rc=0`, start `0.11 s` | `rc=2`, no video, `9` failed | `rc=2`, no video, `24` failed |
| flags, `--frames=160` | `rc=0`, `0.10 s`, PTS `0.0` | `rc=0`, `0.19 s`, PTS `8.5`, `3` failed | `rc=0`, `0.41 s`, PTS `16.5`, `9` failed |

- The control and the `--frames=160` run were added to the planned probe to find the cause of `rc=2`.
- `rc=2` occurs with and without the flags, so they are not its cause. With a frame-count limit all three play, and the
  late joiners start at stream times `8.5 s` and `16.5 s`, already past `8`. The inference is that `--end=8` ended the
  planned late joins before the first picture; those runs logged no start timestamp, so it was not observed directly.
- The decode errors before the first picture of a late join are consistent with waiting for the next IDR, on which
  SPS/PPS are repeated. The control for them exists only with `--end=8`; there is no `--frames=160` run without flags.
- A repeat of the planned flags run gave no client data (the SSH session to the client dropped) and is not counted.
- The fan-out unit logs at most `6` lines per `60 s` (`LogRateLimitBurst=6`), so its journal shows no later events.
- Latency, picture quality and timestamp behaviour with the flags were not checked. The viewer command of
  `docs/viewer.md` and the client settings are unchanged.

---

## Multi-view pacing by the fastest source, `nominal_fps=30`, `net_gop=75` (2026-11-29, `feat/pacer-fastest-multiview`)

Three settings that change together:

- `EncodePacer::slowest_period_us()` is now `fastest_period_us()`: in multi-view VFR the grid step is the smallest
  rolling-median period among the active sources (not stale, at least 3 samples), clamped to `[33.3 ms, 200 ms]`; with
  no usable source it stays `33.3 ms`. A fast source that goes silent for more than `1 s` drops out, and the step falls
  back to the slower one. The backpressure floors (`50` / `80` / `150 ms`), the pause and the `40 ms` heavy-backlog
  floor are unchanged and still apply on top.
- `EncoderConfig::nominal_fps()` in VFR is `30` (was `25`). `h264_rkmpp` CBR budgets `bit_rate / nominal_fps` per
  frame (see the VFR encoder pitfall in `architecture.md`), so `25` at a `30 fps` pace would overshoot to about `120%`
  of `net_bitrate`. The auto GOP becomes `30` frames. **Single view is affected too:** at an unchanged pace each frame
  now gets `66.7` instead of `80 kbit`; at `25 fps` that is about `1667 kbps` (derived; the 1-cam bitrate was not
  measured).
- `net_gop = 75` in `scripts/light_ai.ini.example` (was `50`): IDR period about `2.5 s` at `30 fps`.

No issue: the plan was approved by the user directly. Tier 2 (pacing / rate control) with an explicit exception from the
fuzzer: no new parser, lock, queue, or OS / driver API. Rule 9 rests on the `h264_rkmpp` CBR behaviour recorded in
`architecture.md` and on the live comparison below. **After the merge, set `net_gop = 75` in the local, untracked
`build/light_ai.ini`;** the runs below passed `--net-gop 75` on the command line.

Checks on the board:

- Full gate `rc=0`, no compiler warnings: `72` unit suites / `10,467` checks, `11` TSan suites / `6,209` checks, both
  tidy passes `0` findings; `rules_lint.sh`: `247` files, `0` findings, `6` allowlisted.
- Layer A replay (pool 3): `1063` frames, `cmp`-identical to `reference/ref_evening.csv` (`dcdd7d98869860f8`).

Live, `scripts/run.sh --net-gop 75` (`pool=3`, VFR), viewer on the fan-out, no warning or error lines. 2-cam: USB `s0`
(`25 fps`) + MJPEG `s1` (about `30 fps`), windows 2-5; ranges are per window, `max` is the largest. "Before" is the
`PR #158` run (`gop 50`, `1500` frames), "after" this branch (`1800` frames). The runs are sequential, not simultaneous:
the scene and the Wi-Fi channel were not controlled.

| 2-cam | before (`PR #158`) | after |
|---|---|---|
| output FPS (`admit` / 5 s) | `25.0-25.4` | `28.0-28.8` |
| `admit` / `skip` per window | `125-127` / `204-223` | `140-144` / `185-196` |
| `s0` `pub_avg` / `pub_max`, ms | `35.4-36.1` / `60.4` | `35.0-35.9` / `62.5` |
| `s1` `pub_avg` / `pub_max`, ms | `33.9-35.1` / `64.8` | `32.6-34.7` / `60.0` |
| `lat_avg` / `lat_max`, ms | `40.8-42.6` / `66.4` | `39.1-40.9` / `67.2` |
| `dt_max`, ms | `58.0-60.8` | `53.6-58.7` |
| `qflush` / `clamp` / `eagain` (enc) | `0` / `0` / `0` | `0` / `0` / `0` |
| bitrate on wire, Mbit/s | `1.61` (not re-measured) | `2.03` |
| largest IDR vs `65521` B | not measured | `43055` B (below) |

- The output stays below the `~30 fps` of `s1`; the cause of the gap was not isolated. The latency differences are small
  and are not claimed as an improvement. The higher wire bitrate is the expected cost of the faster pace and the new
  budget.
- Capture of the first `18 s` (raw TCP from the fan-out, `4,559,000` bytes, PTS span `17.93 s`, `28.2 fps`): `2.03 Mbit/s`
  on wire, `1869 kbps` elementary stream (`2000 * 28.2 / 30` = `1880`). IDR: `7`, average `37010`, largest `43055` B;
  P: average `7894`, largest `20959` B; IDR period `2.59-2.74 s`. `506` complete video PES: `PES_packet_length` `> 0`
  and equal to the byte count on all, `0` over `65521` B, `0` continuity errors on the video PID; `ffprobe` printed
  nothing on stderr.
- 1-cam USB `s0`, `800` frames, windows 2-6: `25.0 fps`, `admit 125` / `skip 0`, `lat_avg` / `lat_max` `40.0-40.1` /
  `42.6 ms`, `dt_max 42.5 ms`, `qflush 0`; the `PR #158` run had the same rate and latency (`lat_max 42.7`).
- A headless `mpv` on a Windows client (`--vo=null --ao=null --cache=no --profile=low-latency
  --demuxer-readahead-secs=0 --demuxer-lavf-buffersize=4096`, `300` frames of a live 2-cam session): `rc=0`,
  `playback restart complete` at `0.12 s`, `0` VO and decoder drops, `0` decoder error lines before or after it. With
  no display output this covers transport and decode only. After the client left, `admit` fell to `0`.
- Not run: a long viewer soak with `gop 75`, a real-display viewer, induced backpressure on the live link (the levels
  over the new base step are covered by unit tests), a 1-cam bitrate capture.

---

## NPU done wakeup of `wait_any` and a separate `dlat` in `[perf] enc` (2026-11-29, `feat/npu-done-wake`)

- `InferencePool` owns a completion `eventfd` (`done_fd_`, `EFD_NONBLOCK | EFD_CLOEXEC`, best effort). A worker adds `1`
  right after `finish_work()`; `stop_workers()` closes the fd after the joins.
- `BasicSourceSet::wait_any( timeout_ms, extra_fd = -1 )` polls the source fds, the stop wake fd and `extra_fd`. The two
  service fds are indexed independently; either one, like a timeout, returns `true` and leaves the cursor.
- `SourceSupervisor::next_frame()`: `clear_done_fd()` -> `drain_done()` -> `idle_tick()` ->
  `wait_any( 20, pool.done_fd() )`. This removes the wait measured as `dequeue -> publish` in the section above: a
  finished NPU slot no longer waits for the next camera frame or the `20 ms` timeout. A wait that returns `false` (a Live
  source without a pollable fd) still sleeps `1 ms`.
- `[perf] enc` gains `dlat_avg=` `dlat_max=` after `lat_max=` (`EncPerfWindow::dirty_lat`, a second `LatencyStat`).
  `lat` now covers only the encodes of `publish()`; `dlat` the `flush_dirty()` encodes (the last deferred tile). **`lat`
  of this and later runs is not comparable with the mixed `lat` of earlier ones in multi-view.**

No issue: the plan was approved by the user directly. Tier 2 (event-driven wakeup and a telemetry field) with an explicit
exception from the fuzzer: no new parser, network protocol, or dynamic memory.

Rule 9 primary sources: [`eventfd(2)`](https://man7.org/linux/man-pages/man2/eventfd.2.html) (an 8-byte counter, readable
while it is greater than `0`; a read resets it, `EAGAIN` at zero when non-blocking) and
[`poll(2)`](https://man7.org/linux/man-pages/man2/poll.2.html). Ablation: the wakeup is the only change of behaviour; the
`dlat` split is telemetry. No priority, affinity, or timer change.

**Known anti-patterns avoided:**

- a lost wakeup from `clear_done_fd()` *after* `drain_done()`: the clear comes first, so a later completion keeps the fd
  readable, and an earlier one is collected by the drain;
- closing `done_fd_` *before* `workers_.join()` (a worker could write to a closed or reused descriptor);
- a `pollfd` index that assumes `wake_fd_ >= 0` for the entry after it;
- the silent `bool` -> `double` conversion of `compose_and_encode( ..., lambda, true )` (it would set
  `prior_cmp_ms = 1.0` and leave `is_dirty` false): `flush_dirty()` passes `0.0, true`.

Checks on the board:

- Full gate `rc=0`, no compiler warnings: `72` unit suites / `10,512` checks, `11` TSan suites / `6,213` checks, both
  tidy passes `0` findings; `rules_lint.sh`: `247` files, `0` findings, `6` allowlisted.
- Layer A replay (pool 3): `1063` frames, `cmp`-identical to `reference/ref_evening.csv` (`dcdd7d98869860f8`).
- New tests: `done_fd()` readiness in pool modes 1 and 3; `600` jobs against 3 workers in the pipeline's order under
  TSan with no `poll()` timeout; `wait_any( 500, extra_fd )` signalled before and during the call, with and without the
  wake fd, cursor unchanged; `lat` and `dirty_lat` counted, merged, printed and reset apart.

Live, `scripts/run.sh` (`pool=3`, VFR, `net_gop = 75` from the local ini), local `ffmpeg -c copy` consumer on the
fan-out port `1236`, `0` warning or error lines in all four runs. The USB camera ran at about `20 FPS` in this session
(`25 FPS` in the recorded `PR #159` runs), so the direct comparison is a **same-session A/B**: "before" is a binary of
`master@4c9e8e3` built in `build/`, started by a copy of `run.sh` with only the binary path changed. The runs are
sequential (order: branch 1-cam; branch 2-cam; master 1-cam; master 2-cam), one of each; the scene and the Wi-Fi channel
were not controlled. Ranges are the per-window values; `max` is the largest over the same windows.

| 1-cam USB `s0`, `800` frames, windows 2-6 | `PR #159` (recorded, `25 FPS`) | before (`master`) | after |
|---|---|---|---|
| `pub_avg` / `pub_max`, ms | `40.0-40.1` / `42.6` (`PR #158`) | `42.5` / `43.0` | `28.1` / `28.8` |
| `lat_avg` / `lat_max`, ms | `40.0-40.1` / `42.6` | `42.5` / `43.0` | `28.1-28.2` / `28.8` |
| `dlat_avg` / `dlat_max`, ms | - | - | `0.0` / `0.0` (no `flush_dirty()` in single view) |
| `admit` / `skip` per window | `125` / `0` | `100` / `0` | `100` / `0` |
| `dt_max`, ms | `42.5` | `52.0-52.1` | `52.5-62.5` (`62.5` in window 2 only) |
| `step_max`, ms | - | `52.0` | `52.0-52.1` |
| `qflush` / `clamp` / `eagain` (enc) | `qflush 0` | `0` / `0` / `0` | `0` / `0` / `0` |
| whole run, processed FPS | - | `19.57` | `19.66` |

| 2-cam USB `s0` + MJPEG `s1`, `1800` frames, windows 2-5 | `PR #159` (recorded) | before (`master`) | after |
|---|---|---|---|
| output FPS (`admit` / 5 s) | `28.0-28.8` | `28.2-29.0` | `29.0-29.4` |
| `admit` / `skip` per window | `140-144` / `185-196` | `141-145` / `153-172` | `145-147` / `168-188` |
| `s0` `pub_avg` / `pub_max`, ms | `35.0-35.9` / `62.5` | `35.5-37.1` / `49.7` | `28.3-28.7` / `45.9` |
| `s1` `pub_avg` / `pub_max`, ms | `32.6-34.7` / `60.0` | `33.4-34.5` / `56.4` | `28.2-28.3` / `48.0` |
| `lat_avg` / `lat_max`, ms | `39.1-40.9` / `67.2` (mixed) | `38.6-41.4` / `70.6` (mixed) | `28.1-28.3` / `29.3` (`publish()` only) |
| `dlat_avg` / `dlat_max`, ms | - | - | `41.9-45.2` / `71.0` |
| `dt_max`, ms | `53.6-58.7` | `56.8-59.8` | `52.4-54.3` |
| `qflush` / `clamp` / `eagain` (enc) | `0` / `0` / `0` | `0` / `0` / `0` | `0` / `0` / `0` |
| whole run, processed FPS | - | `49.42` | `49.29` |

- 1-cam: `pub_avg` is `14.4 ms` lower in the same session, in line with the `12-14.5 ms` derived before. The "before"
  `42.5 ms` equals the earlier `20 FPS` run of `PR #158`.
- 2-cam: `pub_avg` is lower on both sources. The deferred encodes (`dlat`) still wait about `42-45 ms`; the mixed
  average of the branch was not computed (the line has no per-field counts), so no change of `lat` is claimed. The
  small FPS and `dt_max` differences come from one pair of runs and are not claimed as an effect.
- Not run: the added wakeups' CPU load and power, `[perf] rt`, unplug / replug and `SIGINT` live tests, more than two
  live sources, a failing `eventfd()` (the `-1` fallback has no test), a wire-bitrate capture, a real-display viewer,
  a long soak, a repeated A/B in alternating order, and the fuzzer (excluded above).

## Reliability bug batch (branch `fix/reliability-bugs-batch`, 2026-11-29)

Four local fixes, no new class or file, one new pure inline function (`connect_slice_ms()`). No issue: the plan was
approved by the user directly. Tier 2 with an explicit exception from the fuzzer: no new parser or network protocol.

- `MppDecoder::make_packet()`: an invalid input and an MJPEG fragment without SOI/EOI return `Errc::Failed`
  (`mpp_decode: invalid input` / `mpp_decode: truncated MJPEG fragment`) instead of `Ok` with `fd = -1`. They now count in
  `SourceChannel::dec_err_streak_`: `4` in a row (`kDecErrMax`) are `Errc::Lost` -> `detach()` -> reconnect; `1-3` are
  survived, a valid frame resets the streak. `Ok` with `fd = -1` is left to `apply_info_change()` and `frame_fd()`.
- `NetMjpegSource::skip_buffered_parts()` / `dequeue()`: after a delivered good frame the streak is
  `min( tail_bad, kErrStreakMax - 1 )`, so `{ good, 4 x corrupt, good }` (`kSkipMax == kErrStreakMax`) delivers both
  good frames with no `EIO` between them; a 5th corrupt part in a row is still `EIO`. A burst with no good frame is
  counted without the cap. `Oversized` and `Desync` inside the skip loop count in `tail_bad` too. Both branches are
  defensive: the loop reads only a wholly buffered part, and `kSlotBytes` (`1 MiB`) is above the receive window
  (`256 KiB`), so neither result can occur there with the current constants.
- `BufferedSocket::connect()`: each `ai_next` address gets `connect_slice_ms()` of what is left of `kConnectMs`
  (an equal share; the last one all of it), so a silent first address no longer uses up the whole budget. A per-address
  timeout moves on; cancel still ends the walk with `connect: cancelled`. `AF_INET` only, as before.
- `SignalWaiter::loop()`: `POLLERR` / `POLLHUP` / `POLLNVAL` on `quit_fd_` without `quit_` or `POLLIN` calls
  `stop_.request()` before leaving the loop, as for `sig_fd_` and a failed `poll()`.

Rule 9 primary sources: [`connect(2)`](https://man7.org/linux/man-pages/man2/connect.2.html),
[`poll(2)`](https://man7.org/linux/man-pages/man2/poll.2.html),
[`eventfd(2)`](https://man7.org/linux/man-pages/man2/eventfd.2.html). Ablation: N/A (no new system call, no priority,
affinity or timer change).

**Known anti-patterns avoided:**

- a silent `Ok` with `fd = -1` for a broken input, which kept a dying camera attached;
- a false `EIO` from `kSkipMax == kErrStreakMax` while a good frame is still buffered;
- the first `ai_next` address using up all of `kConnectMs`, and losing `connect: cancelled` once a per-address timeout
  no longer ends the walk;
- `SignalWaiter` leaving on a `POLLERR` of `quit_fd_` without `stop_.request()` (later signals would stay unseen).

Checks on the board:

- Full gate (`BUILD_ON_A76=1`) `rc=0`, no compiler warnings: `72` unit suites / `10,544` checks, `11` TSan suites /
  `6,213` checks, both tidy passes `0` findings; `rules_lint.sh`: `247` files, `0` findings, `6` allowlisted.
- Layer A replay (pool 3): `1063` frames, `cmp`-identical to `reference/ref_evening.csv` (`dcdd7d98869860f8`).
- New tests: `SourceChannel` on `Errc::Failed` (`3` then a good frame, twice; `4` in a row are `Lost`);
  `{ good, 4 x bad, good }` and `{ good, 5 x bad }` (the first one replaces the `{ good, 4 x bad } -> EIO` case);
  `connect_slice_ms()` bounds.
- Not run: `MppDecoder` itself (SDK-bound, not in the host tests; the channel test uses the fake decoder);
  `Oversized` / `Desync` inside `skip_buffered_parts()` (unreachable through the public interface, see above); a walk
  over several `ai_next` addresses on a real resolver; `POLLERR` on the private `quit_fd_` (no test without breaking
  encapsulation); live camera and network runs, unplug / replug, a long soak, and the fuzzer (excluded above).

## Documentation sync with `master` (branch `docs/sync-all-docs`, 2026-11-29)

Docs only, no GitHub Issue (the plan was approved by the user directly). Tier 1: escalated from Tier 0 by the
`>5 files` rule.

- Synced 11 `.md` files: `README.md`, `docs/architecture.md`, `CONTRIBUTING.md`, `CLAUDE.md`,
  `.claude/agents/board-check.md`, `docs/roadmap.md`, `AUDIT_REPORT.md`, `misc/README.md`,
  `THIRD_PARTY_LICENSES.md`, `docs/development.md`, `docs/state.md`.
- Main points: 108 headers / 63 translation units and 3 headers added to the module map; the `crop_resize` RGA core
  choice; `--frames`; the typed `catch` sites (6 of the 9 `MediaSource` dispatchers are frame-path calls: `dequeue`,
  `requeue`, `buffer`, `poll_fd`, `last_cap_us`, `skip_parts_cnt`, so `docs/architecture.md` no longer says that the
  frame path catches nothing); `commit-reviewer` and `BUILD_ON_A76=1`;
  PRs #142-#162 in the roadmap; the audit status update; one row moved into the pure-infer figure registry.
- `bash scripts/rules_lint.sh`: PASS (`247` files, `0` findings, `6` allowlisted).
- Not run: no C++, test, CMake or script change, so no rebuild, unit / TSan / tidy gate, Layer A or live run.

## `ts_fanout` packet boundary and PR #161 polish (branch `fix/ts-fanout-and-pr161-polish`, 2026-11-29)

No GitHub Issue (the plan was approved by the user directly). Tier 2.

- `ts_fanout`: an upstream close could leave a client's TCP stream inside a 188-byte packet. Now the cut packet is
  completed with `0xFF` stuffing (`tx_mod` counts the sent bytes). The sync / padding code moved to the SDK-free
  `modules/ts_fanout/ts_framing.hpp`; `scripts/build.sh` builds the relay into `build/ts_fanout/`.
- `SourceSupervisor`: a full pool waits on `done_fd()` and the wake fd (`BasicSourceSet::wait_extra_fd()`, up to 20 ms)
  instead of a 1 ms sleep; the sleep stays as the fallback (no eventfd, `poll()` error, `POLLERR` / `POLLHUP` /
  `POLLNVAL`). `NetEncoder::compose_and_encode()` takes `EncodeLatKind` (no `bool` -> `double` slip).
  `InferencePool` warns with `ErrnoText` when `eventfd()` fails.
- Gate scope: `rules_lint.sh` now scans the headers under `modules/` (self-test fixture in `tidy_probe/lint/modules/`).
  Both tidy passes already reported findings in `ts_framing.hpp` through the test's `../modules/...` include path
  (checked with planted violations), so their header filters are unchanged. `tidy_run.sh` is unchanged.

Rule 9 (references of the approved plan, not fetched again in this session):
[`poll(2)`](https://man7.org/linux/man-pages/man2/poll.2.html),
[`eventfd(2)`](https://man7.org/linux/man-pages/man2/eventfd.2.html),
[ITU-T H.222.0](https://www.itu.int/rec/T-REC-H.222.0) / ISO/IEC 13818-1 (188-byte packet, sync `0x47`, stuffing `0xFF`).

- Anti-patterns avoided: `std::strerror(errno)` in the threaded code (`ErrnoText`, `errno` saved right after the call);
  `sleep_for(1 ms)` polling of a full pool, and a busy-spin on a broken `extra_fd`; an implicit `bool` -> `double`
  next to defaulted parameters; ending a client's session off the 188-byte boundary.
- Ablation: no priority, affinity or timer change. The relay still forwards raw chunks; the padding runs only on an
  upstream close with `tx_mod != 0`. No latency or CPU figure was measured in this change.

Checks on the board:

- Full gate (`BUILD_ON_A76=1`) `rc=0`, `0` compiler warnings: `73` unit suites / `10,624` checks, `11` TSan suites /
  `6,213` checks, both tidy passes `0` findings; `rules_lint.sh`: `249` files, `0` findings, `6` allowlisted.
  `build/ts_fanout/light-ai-fanout` rebuilt from clean by the `build.sh` step (`-Werror`, `0` warnings).
- Standalone `bash scripts/test.sh`: `rc=0`, the same totals.
- Layer A replay (pool 3): `1063` frames, `cmp`-identical to `reference/ref_evening.csv` (`dcdd7d98869860f8`).
- Fuzzer (fixed seed, `50,000` steps): `2370` sessions on the client's stream, `2563` closes that owed stuffing, `989`
  with a blocked pad, `93` repeated closes with a pad still queued. With the padding disabled the suite fails.
- Loopback smoke of the daemon binary (private ports, `5` upstream sessions, `4` cut inside a packet): `0` cells without
  `0x47`, `407` of `407` stuffing bytes; the `master` build: `157` such cells.
- Not run: a live run with cameras; reinstall or restart of `light-ai-fanout.service` (the installed
  `/usr/local/bin/light-ai-fanout` is the old build); a player on the padded stream; a forced `eventfd()` failure and a
  full-pool wait inside the running pipeline (no unit test reaches either).


## Build hygiene: `pkg-config`, build type, tidy memo and header filters (branch `fix/build-cmake-and-tidy-cache`, 2026-11-29)

No GitHub Issue (the plan was approved by the user directly). Tier 2 by the `>5 files` escalation of `CLAUDE.md`; the
`50k`-`100k` step fuzzer is waived explicitly: no C++ logic, concurrency, RT or network code changes (the one C++ edit
is a comment).

- `CMakeLists.txt`: the hardcoded `-I/usr/include/rockchip` is gone; `MPP` / `RGA` include and library directories
  come from pkg-config; `/usr/local/lib/pkgconfig` is prepended to `PKG_CONFIG_PATH`, which is unset for the `AV`
  check only (it would beat `-DFFMPEG_PKGCONF_DIR`); the forced `-O3` is gone, so `CMAKE_BUILD_TYPE` sets the level.
- `scripts/tidy_cache.py`: the per-run memo also stores `dir_stamps` of the include search directories (a missing one
  as `null`); a memo without the key misses. Limits: see the module docstring.
- Header filters of `.clang-tidy`, `tests/.clang-tidy` and `scripts/tidy_rules.yaml` list `modules/`.
  `modules/ts_fanout/Makefile` keeps `-std=c++17 -Wall -Wextra -Werror` under a command-line `CXXFLAGS` (`override`).
- `.claude/settings.json`: allow rules for `BUILD_ON_A76=1 ./scripts/build.sh` (with and without arguments),
  `bash tools/ref_replay.sh misc/* build/*` and `bash scripts/rules_lint.sh`. The `*` of such a rule is a text match,
  not a path check: it narrows the replay command but does not confine its output path to `build/`.
- Comments and docs that named `-I/usr/include/rockchip` are updated: a bare `<rk_mpi.h>` no longer compiles (checked
  with `g++ -E`).

Rule 9 (no new driver call; references not fetched in this session, the behaviour was checked on the board):
[`pkg-config(1)`](https://linux.die.net/man/1/pkg-config),
[GNU make `override`](https://www.gnu.org/software/make/manual/html_node/Override-Directive.html),
[`inode(7)`](https://man7.org/linux/man-pages/man7/inode.7.html) (directory timestamps).

- Anti-patterns avoided: a hardcoded SDK include path that adds the distro headers; a forced `-O` level that overrides
  the build type; `PKG_CONFIG_PATH` silently beating a `PKG_CONFIG_LIBDIR` override; treating a directory timestamp
  as recursive.
- Ablation: no priority, affinity or timer change.

Checks on the board:

- Direct `cmake` without `PKG_CONFIG_PATH` in a fresh directory: `MPP` `1.3.10` and `RGA` `1.10.6`, include and
  library directories under `/usr/local`; no distro `rockchip` or `rga` directory in `compile_commands.json` (CMake
  emits no `-I` for the implicit `/usr/local/include`).
- `FFMPEG_PKGCONF_DIR` override with `PKG_CONFIG_PATH` set: a marked `libavutil.pc` copy (`99.99.99`) was picked up.
  Plain `pkg-config` with that copy in `PKG_CONFIG_LIBDIR` returns the installed version while `PKG_CONFIG_PATH` names
  `/usr/local/lib/pkgconfig`, and `99.99.99` without it: the reason for the `unset`.
- `compile_commands.json`: `Release` has `-O3 -DNDEBUG` on `63` of `63` TUs; against the `master` build each TU lost
  only `-I/usr/include/rockchip` and the second `-O3`. `RelWithDebInfo`: `-O2 -g -DNDEBUG`, no `-O3`, `63` of `63`.
- `ldd` of `build/light_ai` equals the `master` build's, and the two `Release` binaries are byte-identical.
- `make -C modules/ts_fanout CXXFLAGS="-O1"`: the compiler line has `-O1 -std=c++17 -Wall -Wextra -Werror`.
- `tidy_cache.py` throwaway test (not in the tree), `25` checks, `0` failures: hit with unchanged directories, miss
  after a create or remove, a missing `-I` directory (no crash, miss once it appears), joined and split flag forms, an
  old memo, a shadowing header changing the digest. After the gate all `133` memos still hit.
- Full gate (`BUILD_ON_A76=1`) `rc=0`, `0` compiler warnings, `light_ai` and a from-scratch
  `build/ts_fanout/light-ai-fanout` built: `73` unit suites / `10,624` checks, `11` TSan suites / `6,213` checks, both
  tidy passes `0` findings on a cold result cache (`0` hits of `266`); `rules_lint.sh`: `249` files, `0` findings,
  `6` allowlisted.
- Layer A replay (pool 3): `1063` frames, `cmp`-identical to `reference/ref_evening.csv` (`dcdd7d98869860f8`).
- Not run: a live run with cameras; any restart or reinstall of `light-ai-fanout.service`; a `Debug` configure; the new
  allow rules in a restarted agent session.

## Core runtime validation: fatal drain, config and NPU output checks (branch `fix/core-runtime-validation`, 2026-11-29)

No GitHub Issue (the plan was approved by the user directly). Tier 2 (`pipeline`, `config`, `npu`, `core`, `render`);
the `50k`-`100k` step fuzzer is waived explicitly: no new parser, queue, lock or protocol, and no network output
change. No new OS or driver call.

1. `Pipeline::run()`: a fatal step no longer returns at once. It breaks out of the loop, runs the normal shutdown
   (`notify_stopping`, pool and output drain, `TOTAL` and output summaries) and then returns the saved `Status`
   (exit code `1` as before).
2. `--config ""` is a parse error (`empty value for option: --config`), also next to `--help`; before, the file layer
   was skipped silently.
3. `RknnEngine`: `tensor_elem_bytes()` lists the whole-byte types of the board's `rknn_api.h` and returns `0` for
   `INT4` and unknown values (was: `1`). `setup_outputs()` then fails with `Errc::Unsupported` (kept native type) or
   `Errc::Invalid` (size overflow, both the native and the FP16 branch).
4. Re-ID: `make_reid_engine()` rejects at startup an output type that `extract_embedding()` cannot convert (accepted:
   `FLOAT32`, `FLOAT16`, `INT8`, `UINT8`).
5. `Preprocessor::frame_dispatch()`: the `rga` time ends right after the resize. `after_resize_ok()` (the `--cal` /
   `--dump-cal` disk write and the letterbox check) still runs before `submit`; its time is no longer in `rga`.
6. `Tracker::recent_points()` takes `std::array<TrajPoint, N>&`; the pointer and capacity form is private
   (`recent_points_into`).
7. `BoxSmoother`: the five `const float` members are `constexpr` values in an anonymous namespace of
   `box_smoother.cpp`; no behaviour change.
8. `media_source.hpp`: the header comment names all `9` `std::visit` methods (`6` frame path, `3` attach / detach).

Checks on the board:

- Full gate (`BUILD_ON_A76=1`) `rc=0`, `0` compiler warnings: `73` unit suites / `10,628` checks, `11` TSan suites /
  `6,213` checks, both tidy passes `0` findings; `rules_lint.sh`: `249` files, `0` findings. `light-ai-fanout` was up
  to date in the gate run; a forced from-scratch compile (`make -B`) was run separately with `0` warnings.
- Layer A replay (pool 3): `1063` frames, `cmp`-identical to `reference/ref_evening.csv` (`dcdd7d98869860f8`).
- Not run: a live run with cameras; `--cal` on a live camera; an incompatible Re-ID model on the real RKNN runtime; a
  forced fatal step on the board (the new drain path has no unit test); the new output type and overflow rejections of
  `setup_outputs()` (no unit test: `src/npu` needs the SDK).

## Stream layout from the live source and per-session pts counter (branch `fix/stream-layout-and-session-pts`, 2026-11-29)

No GitHub Issue (the plan was approved by the user directly). Tier 2 (output / stream path); the `50k`-`100k` step
fuzzer is waived explicitly: `H264Encoder` is SDK-dependent, `PtsClock` is covered by host tests, and there is no new
parser, queue, lock or protocol (the output path got the live run below). No new OS or driver call.

1. `H264Encoder`: `frames_sent_` is split in two. `total_frames_sent_` is never reset, is incremented right after a
   successful `avcodec_send_frame()` and gates the EOF drain of `drain()`, so a failing `avcodec_receive_packet()` on
   the first frame or a last session without an encoded frame cannot skip the flush. `session_frames_sent_` is reset
   in `prepare_frame_idr()` on a new session epoch, counts successful `encode()` calls and feeds the VFR fallback pts
   grid of `next_frame_pts()`.
2. `initial_enc_band()` (`core/encoder_config`, host-tested) replaces the fixed 4:3 band of the `Pipeline` ctor. One
   source that is live at startup gives its effective geometry (after `--src-rot 90` / `270`); multi-view, a source
   that is offline at startup, and a portrait source with automatic rotation on (`rot_auto && h > w`) keep 4:3. The
   last rule (the user's decision, "variant 1") is there because the layout is set once, while a rotation chosen at run
   time (`AutoOrient`, EXIF) is not part of `SourceGeom`: such a frame, like a re-attach with another aspect, is
   letterboxed into the startup layout. Without the rule (seen on the board at `2021e03`), a network source that
   delivered portrait `720x1280` and that `AutoOrient` locked at `270` deg showed about `360x202` inside a `368x640`
   stream. A portrait source gets `368x640` only with an explicit `--src-rot 0|180`; one that stays upright under
   automatic rotation is letterboxed into `640x480`, as before this branch. Residual risk: a landscape source wider
   than 4:3 with automatic rotation on keeps its own aspect, so a quarter turn chosen at run time uses less of the
   canvas than of a 4:3 one (a turned 16:9 frame: about `202x360` in `640x360`, against `270x480` in `640x480`). An
   explicit `--src-rot` is known at startup and avoids it.
3. `Pipeline` ctor order: `analytics_.init()`, `sources_.attach_initial()`, then `output_.init()` (before:
   `output_.init()` first, the attach last).

Checks on the board:

- Full gate (`BUILD_ON_A76=1`) `rc=0`, `0` compiler warnings: `73` unit suites / `10,638` checks, `11` TSan suites /
  `6,213` checks, both tidy passes `0` findings; `rules_lint.sh`: `249` files, `0` findings. At `2021e03`,
  where `light-ai-fanout` was up to date in the gate run, a forced from-scratch compile of it (`make -B`, into
  `build/`) had `0` warnings.
- Layer A replay (pool 3): `1063` frames, `cmp`-identical to `reference/ref_evening.csv` (`dcdd7d98869860f8`).
- Live `--net --net-h264 --net-fps 0` on loopback port `1237`, pool 3, no ini file; every capture: IDR first
  (NAL type 5), strictly increasing wire PTS / DTS, first PTS `126000`, all packets decode with `0` error lines;
  every run: exit code `0`, drain `EOF reached`, `0` error lines and `0` MPP teardown warnings in the app log:
  - USB `1280x960`: stream `640x480`, two viewer sessions in a row (reconnect), `60` frames each.
  - Network source, native portrait `720x1280`, automatic rotation on: stream `640x480`, `90` frames; `AutoOrient`
    locked `270` deg; in one captured frame, checked by eye, the landscape image fills `640x360` with gray bars above
    and below.
  - The same source with `--src-rot 90` (effective `1280x720`): stream `640x360`, `91` frames.
- The decode check needs `-fps_mode passthrough -enc_time_base 1/90000`. The first live run used the default `null`
  output, whose `1/fps` grid collided VFR timestamps (`8` muxer dts lines on the portrait capture; the same file gave
  `0` lines and `90` decoded frames with passthrough). That run also expected 16:9 from the then portrait source.
  The figures above are from the run with the portrait rule.
- Not run: a native landscape 16:9 source (16:9 was reached by rotating the portrait one), and so neither was a
  landscape source that `AutoOrient` turns (the residual risk of item 2); a portrait source with `--src-rot 0` (host
  tests only); a source offline at startup and multi-view; the VFR fallback grid on the board (live frames carry
  publish times, so the pts above do not exercise the counter reset); a forced `send_frame` / `receive_packet`
  failure; a UDP push session.

## Board 30 fps verification: 2-camera gap, soak, backpressure and MPEG-TS (2026-11-29, `docs/board-live-30fps-verification`)

Docs only: no C++, CMake, script or test file changed. Binary: `master` at `d061a05`, rebuilt after the previous merge
with the full gate (`BUILD_ON_A76=1`, warm caches): `rc=0`, `0` compiler warnings, `73` unit suites / `10,638` checks,
`11` TSan suites / `6,213` checks, tidy `0` findings. All runs: loopback port `1237`, sequential, one run per
configuration, `--pool 3 --net --net-h264 --net-bitrate 2000 --net-gop 75 --net-fps 0` unless stated, YOLOv5s INT8 and
`--reid-model ./misc/osnet_x1_0_imagenet.rknn`. The `/dev/video20` USB camera delivered `20 fps` (not 30) in every run
that used it; the network camera is a native portrait `720x1280` MJPEG source over HTTP. **No Re-ID crop ran**
(`crops=0` in every `[perf] reid` window of all seven live runs), so no figure here includes Re-ID load.
`[perf]` rates are the count divided by `5.0` (mean line spacing `5.0 s` in the 2A / 2B runs); the first window of a
run is dropped. TS frame rates are `(N - 1) / pts_span` of the video packets, without the first `5 s` in 2A / 2B.
Raw JSON, logs and the measurement scripts stayed in the git-ignored `build/` tree.

### 2-camera output below 30 fps: where it is lost

2A: both cameras, `60 s`, `1280x480`, `10` full windows. 2B: the network camera alone, `30 s`, same session, `4` full
windows (it is `s0` there). "Native" counts consumed and skipped MJPEG parts (`(f + skip) / 50 s` or `/ 20 s`).

| | 2A | 2B |
|---|---|---|
| network camera native / consumed fps | `30.10` / `29.90` | `30.05` / `30.00` |
| network camera `skip` (latest-frame collapse) | `10` parts (`0.20 fps`) | `1` part |
| USB consumed fps | `19.98` | none |
| output: `admit` / 5 s, mean (per window) | `29.16` (`28.6`–`29.6`) | `30.00` (`29.8`–`30.2`) |
| output: TS fps (frames) | `29.087` (`1567`) | `29.948` (`736`) |
| PTS `dt` p50 / p95 / p99 / max, ms | `33.17` / `48.77` / `52.62` / `55.40` | `30.70` / `93.21` / `154.36` / `242.26` |
| `dt` above `33.33` / above `40.0 ms` | `47.96 %` / `23.05 %` | `39.59 %` / `19.05 %` |
| network `dq_max` / `dec_max` per window, ms | `138.7`–`210.8` / `1.2`–`1.5` | `154.4`–`242.3` / `1.2`–`5.0` |
| `step_max`, ms; AutoOrient probes (`or_cnt` / `or_max`) | `51.9`–`52.1`; `0` / `0` | `154.5`–`242.5`; `0` / `0` |
| `pub_avg` / `pub_max`, network camera, ms | `28.6`–`29.3` / `49.7` max | `28.2`–`28.5` / `45.5` max |
| `[perf] enc` `admit` / `skip` sums | `1458` / `1909` | `600` / `0` |
| `lat_avg` / `lat_max`; `dlat_avg` / `dlat_max`, ms | `28.2`–`28.9` / `47.4`; `42.3`–`47.7` / `72.0` | `28.2`–`28.5` / `45.5`; none |
| `dt_hist` sums (`<10`, `10-30`, `30-50`, `50-100`, `100-250`, `>=250 ms`) | `6, 441, 962, 49, 0, 0` | `86, 205, 262, 19, 28, 0` |
| `dt_max` / `h264_max` / `cmp_max`, ms | `54.7` / `1.8` / `1.9` | `242.4` / `1.3` / `1.5` |
| `qflush` / `clamp` / `eagain`; mux `ww` / `pq_max` | `0` / `0` / `0`; `0` / `1` | `0` / `0` / `0`; `0` / `1` |
| `[perf] reid` `crops` / `drops` / `ms_max` | `0` / `0` / `0.0` | `0` / `0` / `0.0` |

Decode of both captures (`ffmpeg -fps_mode passthrough -enc_time_base:v demux -f null -`): `rc=0`, `0` error lines.
In 2A `admit + skip` exceeds the dequeued frames because a canvas deferred by `publish()` is counted again when
`flush_dirty()` encodes it. From that difference, about `873` of `1458` admits (`60 %`) came from `flush_dirty()`. This
is an estimate without a counter of its own, probably biased low: a publish replaced in the drop-oldest hand-off to the
output thread counts in neither `admit` nor `skip`.

The reference is `min(30.0, native network fps) = 30.0`. The gap is `0.84 fps` by `admit` (`0.91 fps` by the TS).

- Camera: no part of the gap is a native shortfall (`30.10 fps` native in 2A). The `0.20 fps` of skipped parts is the
  latest-frame collapse in the MJPEG source stage of `light_ai`, not a camera loss; it is not an additive term of the
  output gap, because the output draws on both sources.
- NPU, compose, encode, mux: the counters show no sign of overload (`qflush`, `eagain` and `ww` are `0`, `pq_max` is
  `1`, `h264_max` and `cmp_max` stay under `2 ms`; `lat_avg` is `28.2`–`28.9` against `28.2`–`28.5 ms` in 2B).
  `lat_avg` does not cover the `flush_dirty()` encodes (`dlat`). 2B is not a control for the multi-view path: with one
  source, `fps=0` and no backpressure `admit()` always returns true, there is no grid, `flush_dirty()` or
  `hold_for_peer`, the canvas is `640x480`, and about `30` frames/s are handled against about `50` in 2A. So 2B shows
  what the camera delivers; it does not rule out a multi-view pipeline loss. The drop-oldest hand-off has no counter.
- `EncodePacer`: attributed by an offline replay. The unmodified `src/core/encode_pacer.cpp` was fed the publish times
  of the network camera (2B PTS) and of the USB camera (the 1-camera USB capture below), first `5 s` dropped, `20`
  phase offsets (`2.5 ms` steps, not independent samples). One trace pair (`736` network and `513` USB publish times),
  `24.5 s` of overlap, about `23.5 s` after the `1 s` warm-up. Queue depth is `0`; `hold_for_peer`, RGA / encode time and backpressure are not modelled; the interval
  between `flush_dirty()` polls is a model parameter (the real spacing was not measured; showing `4 ms` first is a
  choice). The traces come from other runs than 2A. The two loss columns come from a mirror of `advance_grid()` inside
  the replay tool. They split `30 - output` for that variant except for the lag of the admits behind the grid at the two
  ends of the window: at most `0.001 fps` in five of the six two-trace variants and `0.016 fps` with the fixed step at a
  `20 ms` poll (`30 - 29.36 = 0.64` against `0.66`). They are not a prediction of what a change gains.

| Replay, both traces | output fps, mean (`4 ms` poll: min–max over offsets) | loss: step above `33333 us` | loss: phase reset |
|---|---|---|---|
| follow-source (`fps=0`, current), `4 ms` poll | `29.16` (`29.03`–`29.27`) | `0.63` | `0.21` |
| fixed `33333 us` step (`fps=30`), `4 ms` poll | `29.66` (`29.41`–`29.81`) | `0` | `0.34` |
| follow-source, `1 ms` / `20 ms` poll (means) | `29.22` / `28.89` | `0.63` / `0.60` | `0.15` / `0.51` |
| fixed step, `1 ms` / `20 ms` poll (means) | `29.71` / `29.36` | `0` / `0` | `0.29` / `0.66` |

  - Step estimate: the grid step is the smallest per-source median of the last `7` publish intervals (at least `3`
    samples), clamped from below at `33333 us`. The clamp cuts the short side of the jitter and lets the long side
    through: the mean step in the replay is `34.16 ms`, above `33333 us` at `37.9 %` of publishes. `observe_source()`
    also leaves intervals under `10 ms` out of the samples (`14.0 %` of the network trace), which should raise the
    median too; that was not measured separately. A fixed step gains `0.48`–`0.50 fps` net (with more phase resets).
  - Phase reset: `advance_grid()` drops the grid phase once an admit is a full step late, and the missed ticks are not
    caught up. With a fixed step this is the only loss term (`0.29`–`0.66 fps` in that column, depending on the poll interval).
    The network camera delivers in bursts (2B: `47.6 %` of intervals under `30 ms`, `dq_max` up to `242 ms`).
  - `publish()` / `flush_dirty()`: coarser polling raises the loss (`29.22` at `1 ms`, `28.89` at `20 ms`). With the
    network trace alone in the multi-view pacer the replay gives only `24.3`–`25.4 fps` (both steps), so the USB
    publishes fill much of the bursty source's gaps.
  - Bounded catch-up, replay only: a copy of `encode_pacer.cpp` in `build/` with one condition changed, the reset at
    `N` steps late instead of `1`. With `N=1` the copy reproduces the unmodified replay. With both traces `N=3` differs
    from `N=2` by at most `0.04 fps`; with the network trace alone it recovers up to about `2.2 fps` more than `N=2`, so
    `2` steps may be too few when the second source publishes little (modelled only by removing that trace).

| Replay output fps, `1` / `4` / `20 ms` poll | follow-source step | fixed `33333 us` step |
|---|---|---|
| reset at `1` step (current code) | `29.22` / `29.16` / `28.89` | `29.71` / `29.66` / `29.36` |
| reset at `2` steps | `29.36` / `29.35` / `29.37` | `30.00` / `30.00` / `29.97` |

    Against the current pacer the reset change alone gains `0.13`–`0.48 fps` and both changes together gain
    `0.77`–`1.09 fps`. The cost: the current pacer already emits intervals down to `1.6`–`2.2 ms` and at most `31`
    encodes in any `1 s`; with `N=2` the minimum is `0.01`–`0.41 ms` and the maximum `32`. At `1`–`4 ms` polls the share
    of intervals under `30 ms` goes from `5.8`–`6.0 %` to `9.6`–`10.1 %` with both changes (at a `20 ms` poll, from
    `27.6 %` to `31.8 %`).
- Live control on the board: the same 2A command with `--net-fps 30` (fixed `33333 us` step; this also selects CFR PTS,
  so only `[perf]` rates are compared), `60 s`: output `29.62 fps` by `admit` (network camera native `30.04`, USB
  `20.00`), `+0.46 fps` against 2A. The replay predicted `29.36`–`29.71` for the fixed step and `28.89`–`29.22` for
  follow-source. One run each (`10` windows, standard deviation about `0.3 fps` per window), so camera jitter differs
  between the two and the runs cannot tell `0.46` from `0.50`.

**Verdict on a follow-up code change (`fix/2cam-30fps-gap`): recommended.** The live gap is `0.84 fps` (`0.90` in the
soak below), and the replay of the current pacer loses about as much (`0.78`–`1.11 fps`, depending on the poll). The
removable C++ cause over the `0.5 fps` threshold is shown **in the replay**: the fixed step together with the reset at
`2` steps recovers `0.77`–`1.09 fps` with an ideal fixed `33333 us` step (an upper-bound case). With the current follow-source step
the reset change alone gives `0.13`–`0.48 fps`, under the threshold; an unbiased estimator that still follows slower
sources has not been replayed. What is not confirmed:

- Live, only the step part was measured: `+0.46 fps`, under the threshold on its own and not separable from it with one
  run each (`0.48`–`0.50` in the replay). The reset change and the combination have never run on the board.
- The replay is one trace pair without `hold_for_peer`, the drop-oldest hand-off, encode time or backpressure.

So the follow-up has to show the combined gain live before it is merged. It also has to decide whether the extra
back-to-back encodes are acceptable for the transport, and how to remove the step bias while still following sources
slower than `30 fps` (the purpose of the estimate), with its own research and tests. The latest earlier record (the NPU
done wakeup entry above) was `29.0`–`29.4 fps` per window (`28.0`–`28.8` is an older figure from before it); this
session's 2A windows (`28.6`–`29.6`, mean `29.16`) and soak mean (`29.10`) are close to it.

### Loopback soak, 5 minutes, 2 cameras

`300 s` run (`rc=124`, the timer), consumer `ffmpeg -v warning` with VFR passthrough into the `null` muxer: `ffmpeg`
`rc=0`, `0` stderr lines; `0` warning or error lines in the app log; `14893` frames processed.

| `58` full `5 s` windows | value |
|---|---|
| output fps (`admit` / 5 s): min / median / mean / max | `28.2` / `29.2` / `29.10` / `29.6` |
| network camera native / consumed fps; skipped parts | `30.03` / `29.86`; `50` |
| USB consumed fps | `19.98` |
| `qflush` / `clamp` / `eagain`, totals | `0` / `0` / `0` |
| `lat_avg` range / `lat_max`, ms | `28.2`–`29.1` / `53.3` |
| `dlat_avg` range / `dlat_max`, ms | `40.8`–`48.2` / `74.8` |
| `dt_max` / `h264_max`, ms | `58.0` / `2.8` |
| mux `ww` total / `pq_max` | `0` / `1` |
| `VmRSS` at `15 s` and at `295 s`, kB | `325812`, `325824` (`+12`) |

Against `min(30.0, 30.03)` the soak gap is `0.90 fps`, in line with 2A.

### Measured 1-camera bitrate (USB, `640x480`, `gop 75`, `nominal_fps=30`)

A `31.5 s` raw TCP capture; `614` frames, every video PES complete (nothing had to be trimmed), `613` intervals over
`30.65 s`: **`20.00 fps`**. USB `1280x960` input.

| | measured |
|---|---|
| H.264 elementary stream (`sum(pkt_size) * 8 / pts_span`) | **`1337.6 kbps`** |
| TCP wire (`total_bytes * 8 / pts_span`; MPEG-TS bytes, without TCP/IP headers) | **`1451.2 kbps`** (`1.45 Mbps`) |
| MPEG-TS overhead (`total - ES`) | `8.50 %` of ES (`7.83 %` of the stream) |
| IDR: count, mean / max bytes | `9`, `24169` / `25829` |
| IDR period (`75` frames), s: mean (min–max) | `3.75` (`3.70`–`3.76`) |
| P frames: count, mean / max bytes | `605`, `8111` / `11029` |
| formula `2000 * fps / 30` | `1333.3 kbps`: ES is `+0.32 %`, wire `+8.84 %` |

Both bitrates divide the bytes of `N` frames by the span of `N - 1` intervals (about `0.16 %` high at `614` frames).
The formula is confirmed at `20 fps` only: the camera did not run at `25` or `30 fps`.

### Live backpressure over the follow-source pacing (2 cameras)

`72 s` run. The client set `SO_RCVBUF=16384` before `connect()` (effective `32768`): full speed `12 s`
(`249.9 KiB/s`), throttled `18 s` (target `50`, measured `48.2 KiB/s`, `2048`-byte reads every `40 ms`), full speed
`35 s` (`161.2 KiB/s` over the phase, `255.6 KiB/s` over its last `10 s`). One viewer session; it ended when the client
closed after its last phase: `0` send timeouts or write failures. `qflush` and `clamp` were `0` in all windows. The
`50 KiB/s` target already triggered backpressure, so no slower run was made.

`enc` window end is in seconds since `connect()`; the `mux` windows have their own clock and are paired by order (they
end up to `0.7 s` later).

| enc end, s | phase | output fps | `admit` / `skip` | `dt_max`, ms | mux `pkts` | `ww` | `pq_max` | `mw_hist` (`<=5`, `5-20`, `20-100`, `>100 ms`) |
|---|---|---|---|---|---|---|---|---|
| `5.0` | full (warm-up) | `27.4` | `137` / `167` | `80.4` | `137` | `2` | `1` | `137,0,0,0` |
| `10.1` | full | `29.4` | `147` / `199` | `52.6` | `147` | `3` | `1` | `147,0,0,0` |
| `15.1` | full -> throttled | `16.0` | `80` / `208` | `1589.2` | `78` | `10` | `7` | `70,0,0,8` |
| `20.1` | throttled | `4.6` | `23` / `240` | `769.2` | `24` | `13` | `3` | `12,0,0,12` |
| `25.1` | throttled | `6.2` | `31` / `244` | `338.9` | `31` | `16` | `3` | `15,0,0,16` |
| `30.0` | throttled | `5.4` | `27` / `233` | `360.8` | `32` | `14` | `3` | `19,0,0,13` |
| `35.1` | recovery | `6.8` | `34` / `236` | `169.0` | `34` | `2` | `1` | `34,0,0,0` |
| `40.1` | recovery | `9.0` | `45` / `233` | `156.9` | `49` | `0` | `1` | `49,0,0,0` |
| `45.1` | recovery | `12.4` | `62` / `233` | `96.4` | `63` | `0` | `1` | `63,0,0,0` |
| `50.1` | recovery | `18.6` | `93` / `236` | `94.0` | `98` | `2` | `1` | `98,0,0,0` |
| `55.1` | recovery | `21.8` | `109` / `226` | `58.8` | `115` | `2` | `1` | `115,0,0,0` |
| `60.1` | recovery | `28.8` | `144` / `190` | `53.9` | `145` | `4` | `1` | `145,0,0,0` |
| `65.1` | recovery | `29.2` | `146` / `198` | `53.5` | `127` | `4` | `1` | `127,0,0,0` |

- The `mux` columns of the last row are the partial window (about `4.4 s`) flushed when the session ended: `127`
  packets against `146` admits is not a loss, and this row is the exception to the pairing note above.
- The app logged `49` `mux_write stalled` warnings, all from `12.4` to `30.0 s` (longest `679 ms`, queue at most `5`).
- The largest gap between encodes was `1.59 s`, in the window where the throttle started.
- Output was back near the baseline rate in the windows ending `60.1` and `65.1 s`; the first of them ends `30 s`
  after the throttle ended. `bp_level` is not logged: the `3 -> 0` steps are inferred from the rates and the `8 s` recovery hold.

### Demuxer hold at about 29 fps (`omit_video_pes_length=0`)

Same method as the 20 fps measurement above: `ffprobe -fflags nobuffer -show_packets` (with `stdbuf -oL`) fed through a
pipe at the PTS intervals; hold = packet line minus the write of the frame's last TS packet. A is the 2A capture (all
`1713` video PES complete with a length; `29.09 fps` over the whole file); B is a byte copy in which only the two
`PES_packet_length` bytes of each video PES are `0` (`3418` bytes differ, all in those fields). Writer lateness: p95
`0.11 ms`, max `0.3 ms`.

| Same capture | measured | hold p50 / p95 / max, ms |
|---|---|---|
| B, length `0` | `1558` of `1713` | `69.3` / `82.5` / `101.1` |
| A, length set | `1559` of `1713` | `33.4` / `49.1` / `55.6` |

- A - B: `-35.9 ms` p50, `-33.4 ms` p95, `-45.5 ms` max; median of the per-frame differences (`1558` frames)
  `-33.2 ms`. At about 20 fps the earlier result was `100.2 -> 52.1 ms` p50 (`-48.1 ms`).
- Not measured: the first `153` frames (`5.21 s`), which this `ffprobe` command does not print for either file even
  without pacing (its stream probe), plus the last `1` (A) or `2` (B) frames, not printed before the pipe closed.
- A's p50 and p95 are close to the PTS `dt` of the capture (the 2A row, which skips `5 s`: `33.17` / `48.77 ms`), as
  expected if one frame interval of hold remains. The earlier attribution to the H.264 parser was not measured again.

### `PES_packet_length = 0` fallback for large frames, live

2 cameras, `15 s`, `--net-bitrate 10000 --net-gop 30` (first attempt). In every video PES here `pts == dts`
(PTS only, header data length `5`) and the payload starts with the 6-byte AUD, so the length field is `payload + 8` and
must be `0` above a wire payload of `65527` bytes (raw H.264 above `65521` bytes).

| `406` video PES, all complete | result |
|---|---|
| payload above `65527` bytes | `16` (`13` of the `14` IDRs and `3` P frames): all with length `0` |
| largest | `110134` bytes of wire payload (`110128` of raw H.264) |
| payload at most `65527` bytes | `390`: all with length `3 + 5 + payload`, none `0`; largest `60134` |
| video PID continuity errors / TS sync errors | `0` / `0` |
| decode (VFR passthrough), `ffmpeg -v error` | `rc=0`, `0` lines |

The fallback is now observed live (the earlier entry had it from the source only). No frame fell between `60134` and
`67757` bytes, so the exact boundary was not exercised.

Not run:

- A real Windows viewer or `mpv` on a monitor over 2.4 GHz Wi-Fi; `light-ai-fanout` and its port; UDP push;
  glass-to-glass latency.
- Re-ID under load (no crop ran) and a scene with people; a USB camera at `25` or `30 fps`; a landscape network source.
- Repeats: each live configuration ran once, including the fixed-step control. No longer soak than `5 min`.
- A live run of any changed pacer: the live runs cover the unmodified code with a follow-source or fixed step only.
- A backpressure run slower than the `50 KiB/s` target, including the send-timeout path.

## Tracker velocity clamp by frame size and callout placement order (branch `fix/tracker-vclamp-and-callout-order`, 2026-11-29)

- `Tracker`: the `|v|` clamp scales with the frame diagonal (`tracker_v_clamp_pxs`, `500 px/s` at `1280x960`, limits
  `100..4000`); `AnalyticsStage` passes the source size. Without dimensions (`tools/person_jitter.cpp`) it stays `500`.
- `compute_callouts` places and lists labels by `(display id, id, gen)`, not by tracker slot. A Re-ID assignment changes
  the display id, so it can change the placement order once.
- `initial_enc_band`: a band side under the RGA3 minimum (`68 px`) falls back to the 4:3 band; `band_geom` is `noexcept`.
- `PtsClock::kDefaultStep90k` is `3000` (`30 fps`).
- Full gate (`BUILD_ON_A76=1`, incremental tree): `rc=0`, `0` compiler warnings, `73` unit suites / `10,678` checks, `11`
  TSan suites / `6,213` checks, tidy `0` findings. Layer A: `cmp`-identical (`dcdd7d98869860f8`); Layer B golden unchanged.
- Temporary ASan+UBSan host fuzz (`g++ 10.2.1`, seed `169`): `160,000` steps (`80,000` tracker, `60,000` callout
  permutation, `20,000` geometry and PTS), `0` errors. With the new sort disabled, `callout_layout` fails `12` checks.
- No live camera run.

## Two-pass RGA crop for Re-ID up to 64x (branch `feat/reid-rga-twopass-crop`, 2026-11-29)

- Tier 2. A detector input over `8x` (up to `64x`) the Re-ID input no longer turns Re-ID off: `AnalyticsStage` allocates one
  RGB888 aux dma-buf (`system-dma32`, else `system`; never mapped, not the NV12 `SourceGeom::aux_fd`) and passes it to
  `RgaResizer::crop_resize`. `640x640` into `128x256` stays one-pass with no aux buffer.
- `RgaResizer::AuxImage::dma32` (default `false`): an RGA2 two-pass crop is allowed when source, destination and aux are
  all `dma32`. `rga_limits`: `reid_crop_fits_two_pass`, `reid_aux_side` / `reid_aux_max_side` / `reid_aux_bytes`;
  `ratio_ok` and `needs_two_pass` multiply in `int64_t`.
- Rule 9 primary sources:
  [RGA Developer Guide](https://github.com/airockchip/librga/blob/main/docs/Rockchip_Developer_Guide_RGA_EN.md) (per-core
  scale limits), [RGA FAQ](https://github.com/airockchip/librga/blob/main/docs/Rockchip_FAQ_RGA_EN.md) (RGA3 `1/8 ~ 8`;
  RGA2 maps only memory under 4 GiB), Linux
  [dma-heap UAPI](https://github.com/torvalds/linux/blob/master/include/uapi/linux/dma-heap.h)
  (`DMA_HEAP_IOCTL_ALLOC`; one helper, `media/dma_heap.hpp`, now serves `RknnEngine` and `AnalyticsStage`).
- Known anti-patterns we avoid: reusing the NV12 `aux_fd` for RGB888 crops; sending a non-DMA32 aux to RGA2; mapping or
  CPU-copying the aux pixels (pass 1 writes and pass 2 reads it, both `IM_SYNC`).
- Full gate (`BUILD_ON_A76=1`): `rc=0`, `0` compiler warnings, `73` unit suites / `10,706` checks, `11` TSan suites /
  `6,213` checks, tidy `0` findings in both passes, `rules_lint` PASS. Layer A: `cmp`-identical (`dcdd7d98869860f8`).
- Temporary ASan+UBSan host fuzz of the limit functions (`g++ 10.2.1`, seed `170`): `600,000` steps, `386,234` of them
  meeting the two-pass invariant preconditions (`46,563` two-pass crops with a side under `68 px`), `0` errors. The first
  run stopped on an `int` overflow in the driver's own assertion, which was widened to `int64_t`.
- Temporary hardware probe (`librga` 1.10.6, `system-dma32` buffers, pixel check outside the A/B seam, max diff `0`):
  `1280x1280` two-pass, `640x640` one-pass, `1088x40` two-pass (RGA2 size), `1026x68` and `1026x32` boundaries passed;
  `1088x40` with `aux.dma32 = false` returned `Errc::Failed` and left the destination untouched. The core of each job
  follows from the size predicate; it was not read back from the driver.
- Temporary harness on the real `AnalyticsStage` and OSNet worker, synthetic tensor and boxes: with `1280x1280` two
  tracks (`1180x1000`, `1100x40`) gave `14` crops, `0` drops; `8193x640` turned Re-ID off; the dma-buf fd count was
  stable over a repeated `init` and returned to the baseline after the destructor.
- Live run (USB camera, `--pool 3`, OSNet MSMT17, 25 s): `472` frames, about `20 FPS`, Re-ID active, no error or warning
  lines. No `person` was in view, so no live Re-ID crop ran and tracking under the scaled velocity clamp was not
  observed. The detector is `640x640`, so the live path is one-pass; the `system` heap fallback was not exercised.

## Host unit-test gaps (branch `feat/host-unit-test-gaps`, 2026-11-29)

- Tier 1, tests and docs only: no file under `src/` or `include/` changed.
- Tracker: spawn dedupe against coasting `CONF` and `TENT` tracks (IoU `0.156` suppressed, `0.143` spawns), no dedupe by
  a `DEAD` ghost, exact `1000 px/s` clamp at `2560x1920`, `500 px/s` after `reset()`.
- Callout order with equal display ids follows `(id, gen)` in all `24` permutations.
- `EncodePacer`: sample window `[10 ms, 500 ms]`, step clamp `[33.3 ms, 200 ms]`, the `40 ms` head-age floor at
  backpressure level `0`, both sources stale. `kMinVfrStepUs` equals the no-source default, so the lower clamp is
  checked beside a `50 ms` source.
- Square source keeps the full `640x640` band with and without AutoOrient; `throw_on` passes `ok` and throws
  `std::runtime_error` with the exact `<context>: <status>` text.
- Temporary mutation check on copies of the sources (`9` mutants): `8` fail the new checks. Removing the `vmax_`
  assignment from `Tracker::reset()` passes `test_tracker`: every `update()` sets the clamp again, so the public API does
  not show that line.
- Full gate (`BUILD_ON_A76=1`): `rc=0`, `73` unit suites / `10,780` checks, `11` TSan suites / `6,213` checks, tidy `0`
  findings in both passes (all results from the content cache, filled for the changed tests by the preceding
  `TIDY_FILES` runs), `rules_lint` `250` files / `0` findings. The first compile of the changed tests had `0` warnings.
- Layer A (`ref_replay.sh`) and live runs skipped: `src/` and `include/` are untouched.

## Box-log timestamp sidecar and real timestamps in person_jitter (branch `fix/person-jitter-real-timestamps`, 2026-11-29)

- Tier 2. New opt-in `--box-log-ts` (option registry `28 -> 29`, rejected without `--box-log`): `BoxSmoother` writes
  `<box-log>.ts` (`frame,ts_us,src_w,src_h`) with the timestamp and source size the tracker consumes. The `--box-log`
  CSV format is unchanged, and `has_log()` (the nominal-`dt` switch of the smoother) looks at the CSV only.
- `tools/person_jitter.cpp`: `--ts <sidecar.csv>` (`frame,ts_us[,src_w,src_h]`) and `--size <WxH>` (wins over the
  sidecar). Its one integer parser is now `int64_t` / `strtoll` (`int64_t` is `long` on LP64, so a second overload
  beside the `long` one cannot be declared). The `include/core/throw_on.hpp` header comment is corrected.
- Tool checks (`g++ -Wall -Wextra -Werror`): without options on `ref_evening.csv` the figures equal those of the
  previous build (chair `0.95 / 1.87 px`; one header line is new), also with a two-column sidecar carrying the fixed
  clock. Synthetic VFR input (`33 / 80 / 120 ms`): displayed person `p90` `13.57 px` against `11.50 px` on the fixed
  step. On a fast target, sidecar sizes and `--size` give equal figures, which differ from those with no size.
  Missing frame, negative size or `ts_us`, duplicate frame, malformed or unreadable sidecar exit `1`; a bad `--size`
  or command line exits `2`.
- Full gate (`BUILD_ON_A76=1`): `rc=0`, `73` unit suites / `10,796` checks, `11` TSan suites / `6,213` checks, tidy `0`
  findings in both passes (`133` TUs each), `rules_lint` `250` files / `0` findings.
- Layer A, sidecar off: `cmp`-identical, `dcdd7d98869860f8`, no `.ts` file. With `EXTRA="--box-log-ts"`: the CSV is
  still `cmp`-identical; the sidecar has `1063` lines, frames `0..1062`, strictly increasing `ts_us`, `1280x960`,
  steps min / median `99.8 / 100.0 ms` (the replay pacing; max `436 ms`). `person_jitter --ts` on it exits `0`:
  chair `0.95 / 1.87 px`, displayed person `p90` `19.61 px` on `558` pairs (fixed step: `18.51 px`, `582`). The two
  use different clocks, so this is not a quality comparison.
- No fuzzer: no new parser of untrusted network or binary input, no new lock, queue or SDK call; the new parser is in
  a host-only offline tool, checked on malformed inputs. No live camera run: the replay covers the wiring. The per-source
  sidecar naming with several sources was not run (the replay has one source).

## Research notes, live tails and night recount (branch `docs/research-and-valgrind-tail`, 2026-11-29)

Tier 1, docs only. The live probes used the existing binary of the `--box-log-ts` change (`sha256` `06a78e36bd09a78d`;
`light_ai/` is identical at its branch head and in the squash merge), on the USB camera, `1280x960`, without `--config`,
with no viewer. Lighting was neither controlled nor observed.

**Not run: `valgrind`.** It is not installed on the board and no package was installed. The structural RAII guarantee on
the throw paths is verified by review only: `RkmppDrmPool::alloc()` releases its partial allocation before it returns an
error; `EncoderFramePool` calls `release()` before its own `throw`; `H264Encoder` frees the codec context before it
throws on a failed `avcodec_open2`, and `AvDictGuard` frees the options; a throw from `codec_` then destroys
`composer_` (`canvas_`, `idle_`) and `ring_` (frames, then buffers). The review covers ownership and unwinding, not
leaks or memory errors inside the SDK libraries; no `avcodec_open2` failure was provoked.

**A, USB replug** (`light-usb-replug cycle`, `5 s` off, `40 s` run, `--pool 3`, H.264 preview on):

- One detach and one re-attach, `camera disconnects recovered: 1`; exit `124` (the timer). The `[perf]` window with the
  outage has `step_max 6373.9 ms`; it and the four windows after it hold `483` frames (`645` processed in total).
  The first window's `step_max 476.9 ms` is not attributed to the unplug: run B's first window reads `490.2 ms`.
- The log has no `dec:` line (no decoder warning, no `info_change`); the source error is the dequeue `EIO` at the
  unplug. `dec_err_streak_` has no log line of its own.
- Live Re-ID ran before the unplug: `6` person detection lines, `reid crops=5 drops=0 matches=0 ms_max=6.0`. A `640x640`
  tensor into the `128x256` Re-ID input never exceeds the `8x` one-pass limit, so the two-pass crop was not exercised.

**B, `--box-log-ts` and `person_jitter --ts`** (`20 s`):

- Sidecar: `376` lines for `376` frames, contiguous from `0`, strictly increasing `ts_us`, all `1280x960`; steps min /
  median / max `48.0 / 52.0 / 52.0 ms`. The 4-TU `-Werror` build and `person_jitter --ts` exit `0`, with real
  timestamps and sizes on `376 / 376` frames.
- **No person in this run** (`0` person pairs, `0` lag samples, `reid crops=0`): the tool's person figures say nothing,
  and live person jitter is still not measured.
- **The scaled velocity clamp cannot be told apart on this camera:** `tracker_v_clamp_pxs( 1280, 960 )` is `500 px/s` by
  the formula, equal to the previous constant. Nothing logs the clamp; it was not observed live.

**C, DVFS hypothesis** (two `15 s` runs without `--net`; clocks read once a second, `15` and `16` samples):

| mode | `infer`, ms | `sum`, ms | TOTAL line FPS | processed FPS |
|---|---|---|---|---|
| `--pool 1 --core 7` (core mask `0x7`, three NPU cores) | `16.9` | `49.8` | `~20.1` | `18.861` |
| `--pool 3` | `25.1` | `75.3` | `~20.1` | `19.086` |

- Every sample of both runs reads the same, all governors `performance`: NPU `1.0 GHz`, DMC `2.4 GHz`, CPU policies
  `0` / `4` / `6` at `1.800` / `2.256` / `2.304 GHz`. In this setup frequency scaling was not seen.
- The 2026-10-30 `~29` -> `~22 ms` dark / light step was not reproduced (the light was not varied, and the kernel has
  changed since). The DVFS hypothesis for it is neither confirmed nor refuted; closed as not testable on the present
  setup. The rule stays: do not compare those figures across the two periods.

**Script and permission checks (no edit):**

- `scripts/tidy_cache.py`: `dir_stamp()` returns `None` only for an absent path; on `/dev/null/sub` it raises
  `NotADirectoryError`. `memo_lookup()` turns that into a miss. End to end (`clang++-11`), `-I/dev/null/sub` exits `1`
  with empty stdout and stderr, with and without `TIDY_PP_CACHE_DIR`; the control run exits `0` with a key, and a memo
  edited to hold such a directory is recomputed. Other `OSError` cases (`PermissionError`, `EIO`) were not provoked.
  Catching `OSError` in `dir_stamp()` would store "absent" for an unreadable directory and risk a false cache hit.
- `.claude/settings.json`: `Bash(bash tools/ref_replay.sh misc/* build/*)` is limited to that script and the `misc/`,
  `build/` argument prefixes. It is a text pattern, not a path sandbox.

**Remaining notes:**

- `cmp_max` bimodality (#117 A/B): both binaries showed both modes, and the two base runs differed more (`7` / `13`
  windows over `5 ms`) than either base / head pair. Accepted as variance, no regression. **The root cause was not
  established:** scheduling and RGA contention are untested hypotheses.
- `4:2:2` on the two-pass RGA path: the JPEG that `ffmpeg -pix_fmt yuvj422p` writes (`2x2:1x2:1x2`) was rejected by the
  MPP decoder; whether that limit is in hardware or in MPP is not established. Other `4:2:2` samplings were not tried on
  this path. The `4:2:0` two-pass A/B was byte-identical. Accepted coverage gap.
- Failed `mpp_buffer_get` in `info_change` (review of `mpp_decoder.cpp` and `source_channel.hpp`): no
  `INFO_CHANGE_READY`, `out_frame_` unchanged, the decoder is flushed and the packet dropped, `NoMemory` is returned.
  `SourceChannel` clears `dec_ready_` and reports `Lost` to the pipeline; on a detach the next attach runs
  `MppDecoder::init()`, which tears the old decoder down. So the pipeline does not rely on MPP signalling `info_change`
  again on that instance. No SDK fault was injected: accepted boundary.
- RGA3 `68x2` against `68x68`: the capability table of the librga developer guide (`2b32edc`,
  `docs/Rockchip_Developer_Guide_RGA_EN.md`) gives the RK3588 RGA3 minimum as **`68x2`**, source and destination.
  `rga_limits::kMinPx = 68` is applied to both sides: for the height this is **stricter than the guide**, a conservative
  project choice. The recorded probe (`64x64` rejected) does not show which side failed, so RGA3 with a height under
  `68` is not established either way. No code change.

**Night recount, v3 / v4 / mmse** (resolves the "unverified one-offs" of the 2026-10-30 night A/B). The models are the
untracked copies in `artifacts/` (`sha256` v3 `3741e9145e6287d8`, v4 `cc972e2db8c8e8bf`, mmse `69756b238d44e5e0`);
`tools/ab_run.py --gamma 2.0 --conf 0.18` on the `50` frames of `dataset_mix`:

- Reproduced: detections `102 / 106 / 98`, frames with a detection `48 / 47 / 49`; `n2_cal_0040` `cls 56` scores v3
  `0.3574`, mmse `0.3808`, v4 none. Frames without a detection: v3 `n2_cal_0096`, `n2_cal_0152`; v4 these and
  `n2_cal_0040`; mmse `n2_cal_0096`.
- **Corrected IoU v3-vs-v4: `95` matched, `7` v3-only, `11` v4-only** (recorded: `98`, `7`, `8`). `95` holds for
  one-to-one matching at IoU over `0.3`, `0.45` and `0.5`, with and without the same-class rule.
- **Corrected band claim:** two one-offs are above `0.24`, not one: `n2_cal_0040` (v3 only, `cls 56`, `0.3574`) and
  `n2_cal_0112` (v4 only, `cls 56`, `0.304`; both models also have a stronger `cls 56` box there). The other `16` are in
  `0.18`-`0.24`; `7` of the v4-only ones are `cls 39` on `n1` frames.
- The 23-frame zone trace was not recounted. These models are historical (v5 is the working model).

## Final docs sync after the wave (branch `docs/final-sync-after-wave`, 2026-11-29)

Tier 1, docs only (`.md` files). Roadmap and audit status brought up to `PR #173`, with small wording, path and rule
fixes. Counters: `109` headers, `63` translation units and `29` CLI options (plus `--help`), recounted in this change;
`rules_lint.sh` `250` files / `0` findings, run in this change; `73` unit suites / `10,796` checks and `11` TSan suites /
`6,213` checks, carried over from the full gate of the `--box-log-ts` change and not rerun. No C++ build, unit, TSan or
clang-tidy gate, Layer A or live run.

## End-to-end stream and viewer audit, Tier 3 (branch `docs/e2e-stream-and-viewer-audit`, 2026-11-30)

Chain: phone (`s1`) and USB camera (`s0`) -> board (`light_ai` of `master` @ `0189d1b`, `1280x480`, `2000 kbps / gop 75`,
board uplink `eth0`) -> `ts_fanout` `:1236` (service active, installed binary equal to the build) -> Wi-Fi -> Windows
viewer. Docs only; raw JSON, dumps and wrapper scripts stay in the git-ignored `build/` tree. A "pause" is one gap
**over `60 ms`** on every link. The main session ran the live runs through wrapper scripts.

**The viewer is not the machine described in [viewer.md](viewer.md).** The only reachable legacy Windows viewer has an
Intel GM965 (`8086:2A02`, driver `8.15.10.2697`), a Core 2 Duo T9500, Windows build `19045`, `mpv`
`v0.37.0-709-g765a43a0` and 802.11g (channel `11`, `54 Mbps`, signal `100 %`); no ATI PCI device is enumerated on it.
No result below says anything about the ATI HD 3400. WLAN power saving and PCIe ASPM read `0x0` (AC and DC). Client
changes: a temporary directory and a temporary interactive scheduled task, both removed after each run; no OS, registry
or driver change and nothing installed.

### Four links, pauses over 60 ms

| Link (measurement) | Intervals | p50 / p95 / p99 / max, ms | `> 60` | `> 80` | Loss |
|---|---|---|---|---|---|
| 1a. Phone MJPEG to board, direct probe, `30.04 fps` | `1793` | `31.6 / 57.3 / 147.2 / 220.4` (arrival) | `89` | `81` | not observable |
| 1b. USB, direct `v4l2-ctl`, `19.96 fps` | `1194` | `51.97 / 51.98 / 51.98 / 52.02` (buffer ts) | `0` | `0` | `0` seq gaps |
| 2. Board output, loopback `:1236`, run 1A | `1895` | `33.28 / 52.2 / 57.05 / 86.75` (arrival) | `9` | `4` | `0` CC errors |
| 3. Client raw TCP dump, same session as 2 | `1721` | `33.22 / 54.97 / 65.51 / 102.61` (arrival) | `30` | `5` | `0` of `1722` AUs |
| 4. `mpv` frame advance, baseline, run 1B (`54.7 s`) | `1567` | `33.31 / 52.04 / 63.58 / 131.04` | `23` | `8` | `0` drops |

Links 1a, 1b and 4 are separate sessions (about `60 s` each for 1a and 1b); only 2 and 3 are paired. The client has no
Python, so there was no TCP tee: run 1A took the raw dump and run 1B ran `mpv` alone, one Wi-Fi TCP stream at a time.

- **Link 3 against link 2:** over the `1722` common AUs the board has `9` pauses and the client `30`; **`22` of the
  `30` are new after the board loopback point** (`<= 60 ms` there), and `1` board pause is not one on the client. PTS and
  AU payload sizes match. One-way delay from board loopback arrival to the client's `recv` (UDP clock sync, minimum RTT
  `1.36` / `1.43 ms` before / after, offset drift `-0.66 ms`): p50 `5.09`, p95 `12.62`, p99 `26.82`, max `72.61 ms`.
- **Link 4:** `20` of the `23` pauses had no board arrival gap over `60 ms` between the same two frames. `0` VO drops,
  decoder drops, delayed frames or unseen board AUs; median demuxer cache `0` bytes; VO timing error (frame wall interval
  minus PTS interval) p50 / p95 / p99 / max `9.7 / 26.38 / 37.35 / 97.65 ms`; `mpv` CPU `13.0 %` of the machine.
- **Raw TS, run 1A:** `0` sync (`0x47`) and `0` continuity-counter errors in both dumps; all `1896` board video PES have
  `PES_packet_length > 0`; `28.72 fps`; PTS delta p50 / p95 / p99 / max `33.26 / 52.08 / 56.23 / 87.61 ms`; `26` IDR,
  every `75` frames (p50 `2.61 s`); PES size p50 / p95 / max `7763 / 9779 / 44964` bytes; elementary stream
  `1916.3 kbps` (peak `1 s` `2202`), MPEG-TS `2078.4 kbps`. The board dump decodes with `0` warnings (`ffmpeg`,
  passthrough, demuxer time base); the client dump gives `178` warning lines (mid-GOP join and cut tail).
- **Board `[perf]`, run 1A:** median `admit 143` per window (`28.6 fps`); `TOTAL` wall `49.2 FPS` (inference pool);
  `dq_max` `s0` `117.0`, `s1` `165.6 ms`, over `60 ms` in all `14` windows for both; `pub_avg / pub_max` `s0`
  `28.9 / 53.0`, `s1` `32.0 / 132.5`; `h264_max 1.7`; `qflush`, `clamp`, `eagain` `0`; `pq_max 1`; encoder `skip`
  `2250` (sum); `deadline_miss 36`. The direct USB probe (a separate session) has no pause, so the in-app `s0` `dq_max` is
  probably not the camera's frame interval (`54.0`-`127.7 ms` across the four board runs; cause not isolated).
- **`ts_fanout` added delay** (`30 s` replay of the recorded chunk timing through a second temporary instance on other
  loopback ports; the service was not touched): p50 `0.20`, p95 `0.23`, p99 `0.31`, max `0.65 ms`, bytes identical.

### Viewer A/B (live, one TCP stream, `40 s` per variant unless noted)

`--profile=low-latency` **already sets** `demuxer-lavf-o-add=fflags=+nobuffer` (`mpv --show-profile` on this build), so
variant B1 (baseline plus `+nobuffer`) is an A/A control. A0 removes it (`--demuxer-lavf-o=` after the profile). The five
`Could not set AVOption` lines (`reconnect`, `reconnect_delay_max`, `user_agent`, `tls_verify`, `icy`) are in the
baseline too; no `fflags` value was rejected.

The latency here is **board loopback arrival of an AU -> `mpv` `time-pos` of that frame** (client QPC mapped to the board
clock by the same UDP sync). It includes network, demuxer, decoder and VO queue, not composition or scanout.

| Variant (`direct3d`, software decode unless noted) | Latency p50 / p95, ms | Frame pauses `> 60` (new after board) |
|---|---|---|
| A, baseline (run 1B, `54.7 s`) / A repeated at the series end | `43.4 / 61.5` ; `45.7 / 62.1` | `23 (20)` ; `13 (13)` |
| B1 (A/A control) | `62.9 / 76.1` | `6 (6)` |
| A0 (`nobuffer` removed) | `46.0 / 62.3` | `9 (9)` |
| B2 (`+nobuffer+noparse+nofillin`) | `28.2 / 41.2` | `7 (7)` |
| Replicates, B2 then baseline | `53.5 / 64.2` vs `43.4 / 61.5` | `1 (1)` vs `15 (15)` |
| Replicates, baseline then B2 | `63.3 / 77.1` vs `28.8 / 40.0` | `3 (3)` vs `0 (0)` |
| Replicates, B2 then baseline | `37.9 / 50.7` vs `59.1 / 73.3` | `0 (0)` vs `5 (5)` |
| Later extra baseline (with the `gpu/d3d11` series) | `63.5 / 77.3` | `4 (4)` |
| C2 `direct3d` + `dxva2-copy` (fell back to software) | `43.6 / 63.2` | `19 (19)` |
| C1 `gpu` / OpenGL + `dxva2-copy` | no frames: desktop OpenGL `1.1` only | - |
| C3 `gpu-next` / D3D11 FL `10_0` + `dxva2-copy` (software) | `644.3 / 655.0` | `0 (0)` |
| `gpu` / `d3d11`, without and with `--deband=yes` | `1522` and `2080` p50 before the disconnect | invalid windows |

- Baseline-equivalent p50 is `43.4`-`63.5 ms` across connections (two clusters, cause not isolated). `nobuffer` shows
  no contribution outside that spread. B2 gives `28.2`-`53.5 ms`: better in two of three paired replicates, worse in
  one, ranges overlap. **Not adopted; the viewer launcher is unchanged.** In all four B2 runs every decoder error precedes
  the first `playback restart complete` (the mid-GOP join). Pause counts vary between equal configurations (`3`-`23`) and are not a ranking.
- No `direct3d` or `gpu-next` window had a VO drop, so micro-buffer variant D was not needed. `mpv` CPU on the
  `direct3d` software path was `9`-`13 %` of the machine.
- `gpu` / `d3d11` cannot keep up on this GPU: `ts_fanout` dropped both runs as `slow consumer or send error` after a few
  seconds (journal: exactly these two since midnight).

### Squares in dark areas

1. **Board pipeline clips shadows (measured).** A synthetic full-range JPEG ramp served as MJPEG through the real
   pipeline comes out of the encoder as `clip(Y_in, 16, 235)` (mean absolute error `0.5` codes; against a correct
   full-to-limited scale `9.02`). Source codes `0, 4, 8, 12, 16` all become `16`; `20 -> 19`, `64 -> 63`,
   `128 -> 127`, `235, 245, 255 -> 235`. Both cameras send full-range JPEG (`yuvj`, `pc`); in one snapshot each,
   `35.11 %` (phone) and `19.44 %` (USB) of the pixels are at codes `<= 16` (at `0`: `0.30 %` / `0.01 %`). In the run 1A
   stream (`32` sampled frames) the left / right pane have `13.31 %` / `19.95 %` of the sampled luma at exactly `16` and
   `0.13 %` / `0.36 %` below. A limited-range player shows `16` as black, so this detail is lost before any client.
   *Inferred from code, not isolated per stage:* neither RGA colour conversion sets a colour-space mode (YCbCr to RGB888
   in `src/media/rga_resizer.cpp`, RGB888 to NV12 in `src/net/frame_composer.cpp`); a limited-range matrix in both would
   give this curve. If so the model and Re-ID input are clipped by the first one; the effect on recognition was not
   measured. The ramp is gray: chroma and the YCbCr matrix are untested.
2. **VUI.** `ffprobe` and `trace_headers`: High (`100`), level `3.1`, 8-bit 4:2:0, CABAC, 8x8 transform, progressive,
   `1` reference, no reordering, VUI present with **`video_signal_type_present_flag = 0`**: no `color_range`, matrix,
   primaries or transfer. `mpv` assumes `bt.709`, limited, for this `1280x480` stream.
3. **Quantization.** Slice QP of the first `600` frames: min / p50 / p95 / max `21 / 24 / 25 / 27` (macroblock deltas
   not included). On the dark ROI of one decoded frame the gradient across 8x8 boundaries is not larger than inside
   blocks (ratio `0.970`). Block texture is still visible there at `10x` gain, so quantization is not ruled out; CBR
   against constrained VBR or QP bounds was not ablated.
4. **Renderer (offline, same file and frame, `time-pos 31.263633`).** Dark ROI: the 8x8 blocks with mean luma `< 24` on
   the software-converted video screenshot (`2374` blocks, `24.7 %` of the frame). Ratios are boundary / interior mean
   gradient.

| Output | Ratio 8 / 16 | Flat 8x8 blocks | ROI pixels at `0` | Difference from video ref (mean / max) |
|---|---|---|---|---|
| Video screenshot (reference) | `0.970 / 0.979` | `43.9 %` | `51.9 %` | - |
| `direct3d` window | `1.261 / 1.233` | `56.2 %` | `51.0 %` | `0.572 / 34` |
| `gpu` / `d3d11` window (same with `output-levels=full`) | `0.939 / 0.928` | `40.2 %` | `51.9 %` | `0.206 / 2` |
| `gpu` / `d3d11` + `--deband=yes` | `0.906 / 0.905` | `0.0 %` | `43.8 %` | `0.407 / 3` |
| `gpu` / `d3d11` + `output-levels=limited` (min `7`, mean `19.1`) | `0.931 / 0.939` | `42.0 %` | `0.0 %` | `8.766 / 21` |

One frame, one GPU: on it `direct3d` adds boundary contrast and flat blocks; `gpu` / `d3d11` is closer to the reference
but not usable live; debanding hides flat blocks and restores nothing; `limited` output only raises black.
**DXVA2:** `dxva2-copy` never engaged, also from a clean IDR start (`Failed setup for format dxva2_vld: hwaccel
initialisation returned error`, with `direct3d` and `gpu` / `d3d11`); its `direct3d` screenshot is pixel-identical to the
software one. The stream's profile, level, chroma format and entropy coding are within DXVA2 H.264 VLD (8-bit 4:2:0,
Baseline/Main/High up to level `4.1`); this says nothing about driver support, and the `1280x960` level was not read.

**For a later encoder / colour stage (no C++ change here):** choose the YCbCr-to-RGB range per source (full for the JPEG
cameras; the phone RTSP stream is tagged limited), keep one stated matrix back to limited NV12, write VUI
`color_range = tv` with matrix, primaries and transfer, and re-baseline Layer A (the model input changes). Re-measure
dark areas before touching CBR / QP. Tagging the present stream full-range cannot restore the clipped codes.

### Live RTSP probe of the phone (IP Webcam, `/h264_ulaw.sdp`)

H.264 High, level `3.2`, `720x1280`, `yuv420p`, `has_b_frames 0`, `30 fps`, plus PCMU audio (not set up by the frame
reader). `ffprobe` reports `color_range=tv`, `color_space=gbr`; the latter is implausible for 4:2:0, so do not trust the
phone's matrix tag. GOP: **`50` frames, `1.67 s`** (IDR). Reader: a minimal RTSP/RTP client, `60 s` per run.

| Run | Average kbit/s | RTP lost | Frame arrival p50 / p95 / p99 / max, ms | `> 60` / `> 80` / `> 100` |
|---|---|---|---|---|
| UDP | `15956.6` | `479` of `101981` (`0.47 %`), `0` reordered | `32.35 / 67.49 / 141.06 / 162.43` | `101 / 82 / 73` |
| TCP, run 1 | `16030.7` | `0` | `31.75 / 66.19 / 147.53 / 237.48` | `105 / 76 / 72` |
| TCP, run 2 | `16908.8` | `2978` sequence gaps | `31.54 / 69.84 / 148.41 / 635.95` | `109 / 83 / 76` |
| TCP, run 3 | `17156.6` | `0` (one `4966 ms` RTP timestamp jump) | `31.44 / 71.73 / 149.96 / 187.04` | `126 / 85 / 78` |

Gaps inside TCP are probably sender-side drops (not verified). The `1 s` peak was `18036` (UDP) to `39119` (run 3).
`ffmpeg` over UDP for `60 s`: exit `0`, `1718` frames, `257` warning lines (missed packets, concealment). Two earlier
UDP attempts are discarded as invalid: the reader did not recognise RTCP on the RTP port (timestamp statistics
corrupted). **RTCP SR:** on UDP `1991`
SR (each with SDES) arrived **on the RTP port**, about one per frame (interval p50 `0.03`, max `0.16 s`). In the first
`12` samples SR NTP time minus the board clock is `-0.129`..`-0.130 s` (clock offset and delay not separable), and the
NTP step minus the RTP step of consecutive SR ranges from `-50.67` to `+23.68 ms`: a `capture_ts_us` mapping needs a
filtered estimate, not the last SR. No SR arrived in any TCP-interleaved run (runs 2 and 3 also logged no RTCP of any type). The `15 s` `ffmpeg` debug run printed
no RTCP / SR line, which does not show their absence.

### Latency budget (ms)

| Stage | Value | Status |
|---|---|---|
| Camera exposure and capture; phone encode | - | not measured |
| USB transfer; phone-to-board one-way Wi-Fi | - | not measured |
| Board dequeue -> encoder entry, both sources pooled | `lat` avg median `33.2`, max `107.5`; `dlat` `44.6` / `110.1` | run 1A |
| H.264 encode | max `1.7` | run 1A |
| Mux and socket to `ts_fanout` | - | not isolated |
| `ts_fanout` | p50 `0.20`, p95 `0.23` | offline replay |
| Board loopback -> client `recv` (no player) | p50 `5.09`, p95 `12.62` | run 1A |
| Board loopback -> `mpv` frame (includes network and demuxer hold) | p50 `43.4`-`63.5`, p95 `61.5`-`77.3` | `direct3d` baselines |
| Windows composition, scanout, panel | - | not measured without an external camera |

Encoder-entry latency, encode and the player stage add up to roughly `78`-`98 ms` (a window average, a maximum and
medians from different runs; **not a percentile**). The K2 latency targets set for this audit (`s0` p50 `<= 120` / p95 `<= 150`; `s1`
`<= 160` / `<= 220 ms`) are **neither met nor failed**: the unmeasured stages are missing and `lat` is not split by source.

### Verdict

**Go** for the planned `MppH264Decoder + NetRtspSource` (neither exists yet), then `capture_ts_us` sync and paced compositing, **with output-transport work
in parallel**:

- Composite stream, **one paired `60 s` session**: `22` of `30` client-receive pauses (`73 %`, over the `50 %` threshold set
  for this audit) start after the board loopback output. A/B the viewer link (wired or 5 GHz against 802.11g). Most are
  marginal: only `5` of the `30` exceed `80 ms`.
- Whole chain: the phone link has the most and longest pauses (`89` in `60 s`, max `220 ms`; USB `0`). Sessions differ,
  so compare these counts only as an indication.
- **RTSP alone is not expected to remove input pauses:** RTSP counted `101`-`126` per `60 s` against MJPEG's `89`, at
  `16`-`17 Mbit/s` against `10.02 Mbit/s` (over `80 ms` they are level: RTSP `76`-`85`, MJPEG `81`; separate sessions). Do not use fewer pauses as the stage's acceptance criterion; absorbing them
  belongs to the pacing stage. Start with RTSP/TCP and try a lower phone bitrate.
- The shadow clipping is independent of this order; the RTSP source (limited) makes a per-source range choice necessary.

### Not run

- Everything specific to the ATI HD 3400: its PCI ID, UVD, driver `8.970.100.0`, DXVA2, renderers and CPU load.
- Hardware against software decode bit-exactness: DXVA2 did not engage on the GM965.
- EVR / Avivo-style driver post-processing: no EVR player test (K-Lite Codec Pack `20.2.0 Full` is installed; its
  players were not run), and screen output cannot be verified without filming it.
- OpenGL variants (OpenGL `1.1`); a `gpu-next` offline screenshot (none produced, cause not diagnosed); variant D.
- Glass-to-glass latency, per-source board latency, the phone's Wi-Fi band and signal, simultaneous four-link capture.
- Chroma transfer, the board's YCbCr matrix, per-stage attribution of the clip, its effect on inference, a CBR / VBR / QP
  ablation. `watch.bat` does not exist on this viewer and its launcher script was not changed.
- C++ build, unit, TSan and clang-tidy gates and Layer A (docs only).

## RGA colour range / matrix and H.264 VUI, Tier 3 (branch `fix/rga-color-range-and-vui`, 2026-11-30)

**Change (5 `.cpp` files + `include/net/stream_color.hpp`).** `RgaResizer::resize()` converts the decoder's full-range
BT.601 YCbCr into the RGB888 NPU tensor with `IM_YUV_TO_RGB_BT601_FULL` (before: the librga default, limited range).
`FrameComposer::flush_canvas()` writes the canvas as limited-range BT.709 (`IM_RGB_TO_YUV_BT709_LIMIT`);
`compose_idle()` converts the limited-range `IdlePlate` back with `IM_YUV_TO_RGB_BT709_LIMIT`. `H264Encoder`,
`EncoderFramePool` and `MuxSession` state the same description from `stream_color` (`tv`, BT.709). The dark codes that
the previous conversion clipped (the end-to-end audit above) now reach the model and the stream.

**Primary sources.**
[librga developer guide](https://github.com/airockchip/librga/blob/main/docs/Rockchip_Developer_Guide_RGA_EN.md)
(`IM_COLOR_SPACE_MODE`; default BT.601 limited), [ITU-T H.264](https://www.itu.int/rec/T-REC-H.264) (Annex E, VUI),
[`AVCodecContext`](https://ffmpeg.org/doxygen/trunk/structAVCodecContext.html). Setting `color_space_mode` on the `dst`
buffer of `improcess()` is confirmed by the ramp below, not by librga sources (the library is a prebuilt binary).
Anti-patterns avoided: a `_FULL` mode on the limited-range idle plate; an `h264_metadata` bitstream filter in the
frame path; a baseline update without a two-sided A/B.

### Ramps through the real pipeline (MJPEG -> `light_ai` -> H.264 / TS)

- **Gray**, MAE of output `Y` against a linear full -> `16..235` mapping: `9.02` -> `0.40` (max `17.18` -> `0.89`).
  Source levels `0/4/8/12/16`: `16/16/16/16/16` before, `16/19/22/26/29` after (five distinct codes).
- **Colour ramps**, after, against full-range BT.601 in and limited-range BT.709 out: MAE `<= 0.69` in `Y`, `Cb` and
  `Cr` on every band; the `Cb` and `Cr` ramps span `16..239` (before: `16..240` with flat ends).
  Before the change the output fitted limited-range BT.601 in both directions (MAE `<= 0.87` on all four ramps).
- **SPS VUI**, written natively by `h264_rkmpp` (no bitstream filter needed): before,
  `video_signal_type_present_flag=0`; after, `video_signal_type_present_flag=1`, `video_full_range_flag=0`,
  `colour_description_present_flag=1`, primaries / transfer / matrix `1/1/1` (BT.709). `ffprobe`: `tv`, `bt709`.
- **`IdlePlate` unchanged:** plate `Y` mode `127`, text minimum `Y=15`, maximum `128`, `U` and `V` `128`, before and
  after (`305` / `309` pixels with `Y <= 20`).

### YOLOv5 A/B on `misc/ref_evening.mjpeg` (1063 frames, fixed 47037 us clock for the jitter tool)

| Metric | Before | After |
|---|---|---|
| `person` detections (frames with a person) | `557` (`557`) | `567` (`566`), `+1.8 %` |
| `person` confidence min / median / max | `0.251 / 0.883 / 0.941` | `0.257 / 0.879 / 0.944` |
| Matched `person` pairs (IoU `> 0.1`) | - | `554`; IoU median `0.974`, p10 `0.932`; unmatched `3` old, `13` new |
| Jitter median, displayed box / centre | `5.712 / 3.646 px` | `5.733 / 3.834 px` (box limit `6.0 px`) |
| Standing `person`, displayed, mean / p90 (pairs) | `1.20 / 2.76 px` (`93`) | `1.07 / 2.56 px` (`85`) |
| All `person` pairs, displayed, mean / p90 (pairs) | `8.39 / 18.51 px` (`582`) | `9.34 / 21.38 px` (`591`) |
| Displayed to raw centre lag, median / `lag_p90` (samples) | `3.913 / 11.304 px` (`541`) | `4.013 / 12.434 px` (`551`) |
| `cls 56` `sm` lines, mean / p90 (pairs) | `0.95 / 1.87 px` (`767`) | `1.10 / 2.38 px` (`767`) |
| `cls 58` `sm` lines, mean / p90 (pairs) | `0.92 / 2.19 px` (`708`) | `1.13 / 3.15 px` (`525`) |

All classes (`cls:count`), before: `0:557 39:641 41:1 56:835 58:812 60:3 65:5 72:1 75:44`; after:
`0:567 24:1 39:680 41:1 56:843 58:885 60:2 65:6 75:49`.

- **New detections on formerly empty frames:** `12` `person` detections on `12` of the `506` frames that had none,
  confidence `0.259..0.598`, median `0.457` (`4` at `>= 0.5`). Visual check of all `12`: a real person, a dark
  silhouette in shadow, each at most `5` frames from a frame with an old `person` detection. In the other direction
  `3` frames lost a `person` detection (old confidence `0.251..0.273`).
- **Class set:** the only `cls 72` (`refrigerator`) detection, frame `799`, confidence `0.356`, is gone; one `cls 24`
  (`backpack`) detection appears on frame `950`, confidence `0.255`. Two separate borderline single detections.
- **Gate verdict and waiver:** count, empty-frame review and IoU passed. The tracker criterion failed on `lag_p90`
  (`+1.13 px`; `12.387 px` even without the `12` new detections, so they do not explain it), and the class-set
  criterion failed literally on the single `cls 72` detection. The review decision on this report **accepted both** and
  allowed the Layer A update; tracker re-tuning is left to a later stage.
- **Layer A re-based** (allowed by that decision): `dcdd7d98869860f8` -> `6bbc3d74bccfadb2` (`311152` bytes);
  `--pool 1` and `--pool 3` are `cmp`-identical to the new `reference/ref_evening.csv`.

### Live smoke, two sources, one local viewer (`20 s` per run)

`8` runs of the saved `master` binary and of this branch on the same configuration, order
base, new, new, base, base, new, base, new. A loopback client read `7 s` of the stream in each. No error or fail line
in any log; `minflt=0 majflt=0` in every `[perf] rt` window.

- **Dark areas** (first pair, `90` decoded frames each, live scene): pixels with `Y <= 16` `17.80 %` -> `0.059 %`;
  `Y == 16` as a share of pixels with `Y <= 40` `56.28 %` -> `0.12 %`.
- **Live VUI:** the dumped stream reports `tv`, `bt709` / `bt709` / `bt709`; the `master` dump reports none.
- **FPS is not shown to be preserved:**

| Per run, in order within each build | `master` | this branch |
|---|---|---|
| Total FPS | `48.93 / 48.37 / 48.37 / 48.14` (mean `48.45`) | `47.18 / 47.26 / 46.31 / 47.70` (mean `47.11`, `-2.8 %`) |
| FPS from frame `300` to the last `[timing]` line | `49.79 / 49.74 / 49.74 / 50.09` | `48.42 / 48.13 / 47.62 / 49.54` |
| `deadline_miss`, sum of three windows | `12 / 6 / 8 / 7` | `20 / 20 / 19 / 12` |

  The `rga` stage reads `0.9..1.0 ms` and `infer` `25.5..25.9 ms` in both builds. In the three slower branch runs both
  sources delivered fewer frames in the last source window; the fourth delivered the full `100` / `150` with `skip=0`.
  One source is a phone over the network. These runs do **not** isolate a cause: the gap is neither attributed to this
  change nor ruled out as one.

### Not run

- Attribution of the live FPS gap: a replay or USB-only A/B, a longer run, a per-mode ablation of the three RGA modes.
- Re-ID re-validation: `crop_resize()` is unchanged (RGB to RGB), but its input tensor has new pixel values;
  `--reid-thr 0.62` was not re-checked (the live runs logged `crops=0`).
- Tracker / `BoxFilter` re-tuning on the new detections; a re-cut of the Layer B fixture (`tests/data/`).
- Day-light or multi-person clips: the A/B covers one evening clip with one person.
- A live `NO SIGNAL` tile in this smoke (both sources stayed up; the idle plate was measured in the ramp stage).
- The Windows viewer: how its renderer shows the new VUI; the phone RTSP source with a limited range input (no such
  source exists in the code).
- `isolate_rt.sh`, `run.sh`, `light_ai.service`.

## Hardware H.264 decoder and pre-decoded dma-buf sources, Tier 3 (branch `feat/mpp-h264-decoder-and-dmabuf-source`, 2026-11-30)

Groundwork for a source that delivers H.264. No source uses it yet: there is no network H.264 source and no new
CLI value. Both current source kinds stay packet (MJPEG) sources.

### What changed

- **`MppH264Decoder`** (`media/mpp_h264_decoder.hpp`): its own class beside the MJPEG `MppDecoder`, over
  `decode_put_packet` / `decode_get_frame`, split mode and immediate output on, `50 ms` output timeout, a DRM DPB
  group of at most `16` buffers made on `info_change`. A picture is a movable `DecodedFrame` that holds its buffer
  until release; every one must be released before `init()`, `teardown()` or the destructor. Linear NV12 only.
- **Pre-decoded source contract:** `MediaSource` and `BasicSourceChannel` gained `predecoded()`, the frame's
  `dma-buf` fd, strides, pixel format, colour mode and the aux buffer. Such a buffer stays dequeued until
  `release_frame()`; `Pipeline::step` calls it through a scope guard around every read of the fd. The channel never
  initializes its own decoder for such a source.
- **RGA:** `ResizeSrc` carries `rga_limits::YuvColorMode`. The default `Bt601Full` maps to the mode used before.
  There is no full-range BT.709 value: the installed `im2d_type.h` defines no such conversion mode.

### SDK facts checked before coding (installed headers and the MPP source)

- A packet without an `MppBuffer` takes the copy path of `mpp_put_packet`, which returns `MPP_ERR_BUFFER_FULL` on a
  full queue. A packet that carries a buffer ends in a blocking `mpp_poll`. The decoder uses the copy path.
- After an `eos` packet the next put may block in `mpp_poll`, so `put_packet()` refuses it until `reset()`.
- `MPP_SET_OUTPUT_TIMEOUT`: `rk_mpi_cmd.h` documents `RK_S64`, while `mpp.c` reads the parameter as the 32-bit enum
  `MppPollType`. The code passes an `RK_S64` object, which holds the value under both readings on little-endian.

### Offline smoke of `MppH264Decoder` (temporary stand, not committed)

Each picture was compared with a software decode by libavcodec (per-frame MD5).

| Clip | Pictures (after `reset()`) | Bit-exact | Put to picture p50 / p95 / max, ms |
|---|---|---|---|
| Phone RTSP dump, `720x1280`, High L3.2, `refs=1`, no B | `120` (`15`) | all | `1.54 / 1.65 / 3.00` (`1.56 / 1.67 / 1.88`) |
| Synthetic `1280x720` | `90` (`30`) | all | `1.27 / 1.40 / 2.61` |
| Synthetic `1920x1080` | `30` | all | `2.12 / 2.82 / 3.89` |
| Synthetic, `720p` to `1080p` in one stream | `120`, `2` info changes | all | - |

- No decode error and no dropped frame. The end-of-stream was reported. A put after `eos` returned `Invalid`.
- A mid-stream `reset()` followed by a feed from a later IDR gave bit-exact pictures.
- Feeding without draining filled the input queue (`Timeout` returns; `110` on the phone clip, `19` at `1080p`);
  with retries the phone clip still came out `120/120` bit-exact.
- A held picture stayed unchanged while the rest of the stream was decoded, and across the resolution change.
- **fd leak check:** after a warm-up `init()` + `teardown()`, `/proc/self/fd` read `13` before and after a full
  decode + `reset()` + teardown cycle: **delta `0`**, also after ten more cycles, with no `dma-buf` fd left
  (all four clips).

### RAM / CMA budget (`3.8 GB` board)

- **Decoder DPB, bytes not visible in `VmRSS`** (`16 * buf_size`, an upper bound; buffers are allocated as needed):
  `28.1 MiB` at `720p` (`buf_size 1843200`), `63.8 MiB` at `1080p` (`buf_size 4177920`). Input staging: `4 MiB`.
  `3` to `8` distinct picture fds were seen.
- **Stand alone:** `VmRSS` grew from `6.3 MB` to `20.2 MB` at `1080p`; `MemAvailable` fell by `43 MB` at most.
- **Live pipeline without the new decoder** (USB + network MJPEG, `--pool 3`, H.264 preview with a loopback viewer,
  so `JPEGDEC`, RGA, three NPU contexts, Mali and `RKVENC` were active; two runs of `40 s`): peak `VmRSS`
  `319 MiB`; `MemAvailable` fell by `339..346 MiB` from about `3.2 GiB`. No error or fail line.
- **CMA:** `CmaTotal 524288 kB`. `CmaAllocated` went from `3292` to at most `3772 kB` (the second run). `CmaFree`
  reached `0` in both encoder runs and `45420 kB` in a run without the encoder. With `CmaAllocated` that low, the
  region was mostly taken by movable pages; the kernel log has no allocation failure.
- **Projection, a sum and not a measurement:** that pipeline plus one `1080p` H.264 DPB and its staging buffer is
  about `415 MiB`. `RKVDEC` was never active inside the pipeline.

### For the H.264 source

- With split mode on, picture N comes out after access unit N + 1 or `eos` (one frame interval of delay when fed one
  unit at a time), and the picture drained by an empty `eos` packet repeats the previous `pts`. A temporary copy
  with split mode off, fed whole access units, gave `120/120` bit-exact pictures with no such delay and correct
  `pts`. The committed code keeps split mode on; the choice belongs to the source.
- The phone's VUI came out as limited range with `color_space` `RGB` (`matrix_coefficients 0`; `ffprobe`: `gbr`). The
  source must not map `color_space` to an RGA mode without a fallback for such a value.
- Contract: `requeue()` of a frame must stay safe after the device was torn down. A frame without a `dma-buf` is
  skipped with a warning and does not feed the channel's decode-error streak, so the source detects its own failures.
  That warning is not throttled: the source must not keep delivering such frames.
- The channel takes the geometry at attach, so the source reports a new picture size as `Lost` and is attached again.
- `reset()` blocks with no time limit (MPP waits for the task already in the hardware): not for the frame thread.
  One `get_frame()` can take `8 * 50 ms` when frames are skipped.
- The DPB limit of `16` was exercised with a `refs=1` phone stream and synthetic clips only; a stream with close to
  `16` reference frames may run out of buffers.

### Gate and Layer A

- Full gate green: unit `73` suites / `10,831` checks, TSan `11` suites / `6,213` checks, both tidy passes `0`
  findings, `rules_lint.sh` `253` files, Layer B `reference_chain` passed.
- **Layer A:** `--pool 1` and `--pool 3` (`1063` frames each) are `cmp`-identical to `reference/ref_evening.csv`
  (`6bbc3d74bccfadb2`).

### Not run

- A live pre-decoded source: none exists, so the new `SourceChannel` branch ran only in host tests (fakes). The
  `Pipeline` release guard has no test with such a source (`Pipeline` is not built on the host); it ran as a no-op in
  the live runs of the packet sources. The packet path ran in Layer A and the live runs.
- The `Bt601Limited` and `Bt709Limited` RGA modes on hardware, and colour accuracy of NV12 H.264 pictures through RGA.
- The `errinfo` / `discard` drop path, the unsupported-format path, and a simulated packet loss.
- A full DPB (`16` buffers held), a long soak, and the RAM budget with `RKVDEC` inside the live pipeline.
- A phone setup file under `/etc/light_ai/` does not exist on this board; the dump used the known phone camera.

## RTSP H.264 network source and RtpClock, Tier 3 (branch `feat/rtsp-h264-network-source`, 2026-11-30)

`--net-src rtsp://host[:port]/path` pulls H.264 over RTSP and delivers decoded `dma-buf`s through the pre-decoded
source contract. `--net-src http://...` (MJPEG) is unchanged.

### What changed

- **`NetRtspSource`** (`source/net_rtsp_source.hpp`): libavformat as the RTSP / RTP demuxer only, `MppH264Decoder`
  fed one access unit per packet (split mode off) on a worker pinned to the A55 cores (`SCHED_OTHER`), a latest-frame
  slot behind its own `eventfd` and a `PiMutex`. RTP over UDP first, TCP when the UDP attempt fails after the server
  answered. A decoder error, a dropped or a corrupt picture resets the decoder and waits for the next key frame; the
  SDP parameter sets prefix the first unit after a start or a reset. A new size, stride or colour mode ends the
  session (`Lost`). The wake fd of `StopFlag` is only polled. The worker takes every unit; only decoded pictures are
  superseded (counted).
- **A detach does not join the worker.** `BasicSourceChannel::detach()` calls `MediaSource::detach_device()`: for
  RTSP it releases the held picture and raises the worker's stop flag; the join and the close belong to the next
  `setup_device()` (the prober) or the destructor. The packet sources tear down there as before.
- **`RtpClock`** (`core/rtp_clock.hpp`, host-tested): maps RTP media time onto the local steady clock with a
  minimum-delay offset, a slow upward correction and a resync on jumps; its output is strictly increasing.
- **`MppH264Decoder::init(split_mode)`**; `get_frame()` now releases a frame returned together with an error.
- **Wiring:** `SourceKind::NetRtsp`, `MediaSource::use_rtsp()`, the `--net-src` scheme check,
  `pin_current_thread_to_little_cores()`. `rules_allow.txt` gained one site: the `AVIOInterruptCB` callback of
  `net_rtsp_source.cpp` (`misc-const-correctness`, the callback type is fixed by FFmpeg).

### SDK facts checked before coding (the FFmpeg 8.1.3 source of the installed build)

- `rtpdec_h264` asks for full parsing (`AVSTREAM_PARSE_FULL`), so `av_read_frame()` returns whole access units.
  **The same parser releases unit N when unit N + 1 begins: about one frame interval of delay inside the demuxer.**
  No latency figure below includes it: the receive time is taken when `av_read_frame()` returns.
- A failed `avformat_open_input()` frees the caller's context. `avformat_network_init()` is paired with the source's
  own `NetworkInit` member.
- `flags=low_delay` is a codec option that the RTSP demuxer leaves unused; `fflags=nobuffer` is a format option.
- The TEARDOWN of `avformat_close_input()` writes through the interrupt callback, so the close runs with its own
  `500 ms` deadline that ignores the stop flags.
- RTP loss is only logged (`RTP: missed N packets`); the packet is not marked corrupt. The decoder's `errinfo` is
  what catches it.
- Host name resolution (`getaddrinfo`) in `tcp.c` blocks and cannot be interrupted.

### Live: USB camera (`s0`) + phone (`s1`), `--pool 3`, H.264 preview with a loopback TCP viewer

Three RTSP runs (`40`, `40`, `24 s`) and one `40 s` baseline of the same binary with the phone as `http://` MJPEG.

- **Transport:** UDP. Input `720x1280` at `30 FPS`, about `16.0 Mbit/s`; stride `720x1280`, mode `Bt709Limited`
  (`color_range` limited, `color_space` `RGB` -> the fallback by height). Auto-orientation locked `270 deg`. One
  picture taken from the preview stream showed clean `s1` content with natural colours (a visual check only).
- **Rates:** `52.5 / 53.2 / 53.6 FPS` in total (MJPEG baseline `54.3`); the difference includes the units skipped
  while waiting for a key frame. `minflt = majflt = 0` in every `[perf] rt` window. No RGA error line.

| `s1` figure (`40 s` runs, `5 s` windows) | RTSP run 1 | RTSP run 2 | MJPEG baseline |
|---|---|---|---|
| Frames per window, windows without loss | `150` | `149..151` | `145..152` |
| `dq_max`, windows without loss, ms | `96..110` | `99..117` | `95..156` |
| `dq_max`, windows with loss, ms | `573 / 825 / 1576` | `495 / 1395` | - |
| `pub_avg` (dequeue to publish), ms | `27.1..27.6` | `27.0..27.4` | `28.1..28.7` |
| `skip` (sum) | `10` | `9` | `18` |

- **The `dq` target is met only on average.** The mean gap between dequeues is about `33 ms` (`5 s / 150`), but
  `dq_max` stayed near three frame intervals, **above the `45..60 ms` target**, also without loss. `dq_max` is the
  longest gap between two dequeues, not a latency. The MJPEG baseline of this session was in the same band, at the
  low end of the `90..245 ms` seen earlier. **These runs do not show that RTSP is smoother or has less latency than
  MJPEG.**
- **Packet loss is the main finding.** `11` loss events (`74` RTP packets) in about `100 s` led to `8` decoder
  resets (one of them during the shutdown of run 1) and to freezes of `s1` of about `0.5..1.6 s` (`dq_max`).
  About `172` of `3023` access units gave no picture. The decoder's `errinfo = 256` frames were dropped, and the
  kernel logged `mpp_rkvdec2 ... resetting for err` lines inside the run windows. `s0` was not affected.
- **Where the loss is:** the system-wide `Udp RcvbufErrors` did not change in runs 1 and 2 (it rose by `2` in run 3),
  and FFmpeg logged no UDP FIFO overrun. So the losses of runs 1 and 2 happened before the receive socket (the
  network path or the sender); which of the two was not measured.
- **Shutdown:** `SIGINT` to process exit within `0.46 s` (an upper bound from the wall time of the whole command).

### RAM / CMA

| Figure (kB), sampled every `2 s` | RTSP (3 runs) | MJPEG baseline |
|---|---|---|
| Peak `VmHWM` / `VmRSS` | `385912..390880` | `330172` |
| Lowest `MemAvailable` | `2917788..2934392` | `2985748` |
| Lowest `CmaFree` | `0` | `4720` |

- DPB: `buf_size 1843200`, at most `16` buffers = `28.1 MiB`; how many were allocated was not measured.
- `CmaAllocated` went from `3292` to at most `3772 kB` (run 3), so `CmaFree = 0` is not driver allocations of that
  size; the kernel log has no CMA allocation failure. About `2.8 GiB` stayed available.

### Gate and Layer A

- Full gate green: unit `74` suites / `10,890` checks, TSan `11` suites / `6,213` checks, both tidy passes `0`
  findings, `rules_lint.sh` `257` files (`7` allowed), Layer B `reference_chain` passed.
- **Layer A:** `--pool 1` and `--pool 3` (`1063` frames each) are `cmp`-identical to `reference/ref_evening.csv`
  (`6bbc3d74bccfadb2`). Gate and replay figures are of the final tree. The three runs and the baseline above were
  taken before the review fixes (the detach path, the retry loop on a full decoder queue, argument checks, texts).

### After the review: lost session and re-attach through a loopback relay (`48 s`)

The RTSP session went through a temporary TCP relay on the board (not committed). It was stopped for `7 s` and
started again; RTP stayed on UDP, straight from the phone.

- The worker saw the end of file, the channel detached `s1`, the prober got connection refused until the relay was
  back, then re-attached over UDP and orientation locked again.
- `s0` in the window of the loss: `125` frames, `dq_max 43.9 ms`. In the window of the re-attach: `124` frames,
  `dq_max 83.1 ms` and one `deadline_miss`; the cause was not isolated.
- The system-wide `Udp RcvbufErrors` rose by `2123` in this run. The likely cause is the unread socket of the lost
  session, open until the prober's teardown while the sender was still sending; this was not verified.
- **Not reproduced:** the stall detector detaching while the worker is still alive. The worker had already ended.

### Pin ablation: the RTSP worker on the A55 cores

Same tree with and without `pin_current_thread_to_little_cores()` in the worker, affinity of every thread read
from `/proc` mid-run (`isolcpus=4-7`):

| `SCHED_OTHER` threads by mask | `0-3` | `0-7` | `4-7` |
|---|---|---|---|
| Without the call (`24 s`) | `1` | `12` | `1` |
| With the call (`24 s`) | `2` | `11` | `1` |

Without the call the worker keeps the mask `0-7`, which includes the isolated A76 cores, so the call is kept. Both
runs had windows with packet loss; **no effect of the pin on `dq` or FPS was shown or ruled out** by these two runs.
The `SCHED_FIFO` threads were the same in both. The decoder's MPP threads were not pinned. Sources:
[`sched_setaffinity(2)`](https://man7.org/linux/man-pages/man2/sched_setaffinity.2.html),
[`sched(7)`](https://man7.org/linux/man-pages/man7/sched.7.html),
[kernel parameters, `isolcpus`](https://docs.kernel.org/admin-guide/kernel-parameters.html).

### Open risk

- A freeze after a loss reached `1.58 s`. The stall detector detaches a source that is silent for `2 s`, so a
  longer wait for a key frame (a longer GOP, or a second loss) would turn a freeze into a re-attach. Not observed.

### Not run

- **Smoothness on the external Windows viewer.** The only viewer was a TCP reader on the board itself.
- A glass-to-glass latency figure, with or without the demuxer's parser delay.
- The TCP fallback: UDP worked every time. A forced TCP run (there is no option for it), and so loss behaviour on TCP.
- A real loss of the phone or its network (only the relay above), a start without the phone, a picture size change
  mid-session.
- An RTSP server with authentication, with AVCC extradata (the `h264_mp4toannexb` branch) or with B frames; a
  `1080p` stream; two RTSP sources at once.
- A soak longer than `48 s`, an RTP timestamp wrap or jump on a live stream (`clock_resyncs = 0`; host tests only).
- The `Bt601Limited` mode on hardware and a numeric colour accuracy check of `Bt709Limited`.

## Multi-view flush tick and `aoi` / `skew` telemetry, Tier 3 (branch `feat/multicam-sync-and-pacing`, 2026-11-30)

### What changed

- **One capture stamp to the encoder.** `Pipeline::step()` takes `cap_us = f.cap_us >= 0 ? f.cap_us : dq_us`
  (`CLOCK_MONOTONIC`, us) and it travels through `InferJob`, `FrameView`, `OverlaySink` to `NetEncoder::publish()`.
  `ts_us` and the PTS path are unchanged.
- **`[perf] enc ... aoi=avg/max skew=avg/max`.** `aoi`: capture -> encode entry of a `publish()` or `flush_dirty()`
  encode (for a flush: of the last tile it deferred). `skew` (multi-view): newest - oldest capture stamp of the canvas
  cells, two or more cells not older than `2 s`. A new session clears the stamps, a `NO SIGNAL` cell clears its own.
  Idle encodes feed neither (`EncodeLatKind::Idle`); both count only encodes whose compose succeeded, and a field is
  printed only with samples.
- **Flush on the pacer grid.** `EncodePacer::next_tick_us()` (same step code as `admit()`; the step is taken a second
  time as of the later of the first estimate and `now_us`, so a source that falls silent before the tick, or before
  `now_us` once the tick is past, does not set it).
  `NetEncoder::next_flush_us()` is `-1` without a deferred canvas, in single view and without a session.
  `BasicStreamOutput`'s worker waits with a timeout only when a viewer is live and that value is `>= 0`; otherwise it
  waits untimed, as before. After a flush that leaves its tick due, the next timed wait is at least `2 ms`; a frame
  or idle publish, or an untimed wait, ends that floor.

### Primary sources and anti-patterns avoided

- [`pthread_cond_timedwait(3p)`](https://man7.org/linux/man-pages/man3/pthread_cond_timedwait.3p.html): an absolute
  deadline on the condition variable's clock; a return does not imply the predicate.
- [V4L2 camera control reference](https://docs.kernel.org/6.10/userspace-api/media/v4l/ext-ctrls-camera.html):
  `V4L2_CID_EXPOSURE_AUTO_PRIORITY` is the control that lets auto exposure vary the frame rate.
- Avoided: a `CLOCK_REALTIME` deadline (`PiCondVar` is on `CLOCK_MONOTONIC`), a wait without a predicate loop, a
  zero-timeout retry loop on a `SCHED_FIFO` thread, a periodic timer without a viewer or deferred work, and camera
  control or system configuration changes in code.

### USB camera `s0`: no fixed 30 FPS here

`v4l2-ctl` on the board, `1280x960` MJPEG, `S_PARM` 30 fps accepted; the controls were restored afterwards.

- The camera lists `exposure_auto` (`Manual` / `Aperture Priority`) and `exposure_absolute`, and **no**
  `exposure_auto_priority`. It declares `30`, `25`, `20` fps and lower intervals.
- Frame intervals by buffer timestamps (`329` per run, in `4 ms` bins), without the one start-up gap of
  `0.7 s`: aperture priority with `power_line_frequency` `50 Hz` gave `321` of `40 ms` and `7` of `44 ms` (about
  `25.0` fps); with it disabled, `183` and `145` (about `23.9` fps).
- The `v4l2-ctl` fps counter ended between `22.1` and `24.9` fps with aperture priority and with manual
  `exposure_absolute` `300`, `500` and `1000` at `1280x960`, and `24.9` fps with manual `50` (`1280x960`,
  `640x480`) and aperture priority at `640x480`. It was still rising when each run ended, probably because it is a
  cumulative figure that includes the start-up gap, so it is a lower bound.
- In the live runs below `s0` delivered `24.4..25.0` fps per `5 s` window.
- So no setting tried gave 30 fps; the best steady figure was the declared `25` fps mode's rate. The light level was
  not measured or varied, so what the camera does in brighter light or in the dark is not established. No code
  change.

### Live: USB (`s0`) + phone RTSP (`s1`), `--pool 3`, follow-source H.264 preview

The viewer was an `ffmpeg -c copy` TCP reader on the board.

**First A/B (one `65 s` run of each) was not a valid comparison and is superseded:** `s1` lost RTP packets in both
runs and detached twice in the tick run only (`idle_a=38`), and `max_dt_enc_ms` (`91.4` against `58.1`) and the viewer
PTS standard deviation (`5.69` against `5.21 ms`) were worse with the tick. Review rejected it. The runs below were
made after `s1` was reconnected.

**Repeated ABAB** (Tick, No tick, Tick, No tick; `45 s` each, two prebuilt Release binaries, the same config and CLI
flags, run back to back; the control is the same source with `NetEncoder::next_flush_us()` returning `-1`, not
committed). A `15 s` check before it: `s1` at `29.8` fps, `0` missed RTP packets, no detach, `idle_a=0`. No slot was
rejected and none was repeated. `[perf]` figures drop the first `5 s` window (`7` windows kept); viewer PTS figures
drop the first `5 s` of the received stream; `aoi` / `skew` averages are admit-weighted.

| Figure | Tick 1 | No tick 1 | Tick 2 | No tick 2 |
|---|---|---|---|---|
| `dt_hist` `<10 / 10-30 / 30-50 / 50-100 / >=100` | `0/16/1010/0/0` | `0/226/783/14/0` | `0/13/1007/0/0` | `0/222/787/11/0` |
| Share of `30-50 ms` | `98.44 %` | `76.54 %` | `98.73 %` | `77.16 %` |
| `max_dt_enc_ms` | `41.3` | `54.2` | `41.3` | `54.2` |
| Viewer PTS `p95 / p99`, ms | `38.12 / 39.83` | `43.79 / 50.67` | `38.09 / 40.09` | `43.82 / 50.19` |
| Viewer PTS standard deviation, ms | `1.876` | `6.305` | `1.794` | `6.471` |
| `aoi` avg / max, ms | `59.0 / 107.1` | `59.2 / 104.9` | `59.0 / 104.6` | `59.4 / 107.6` |
| `skew` avg / max, ms | `41.2 / 91.7` | `40.2 / 90.5` | `41.4 / 102.0` | `39.6 / 85.0` |
| `dlat_max` / `lat_max`, ms | `66.9 / 29.5` | `64.7 / 47.6` | `64.4 / 47.0` | `67.2 / 49.1` |
| `admit` / `idle_a` / `qflush` | `1026 / 0 / 0` | `1023 / 0 / 0` | `1020 / 0 / 0` | `1020 / 0 / 0` |
| Output worker voluntary context switches per `s` | `754.2` | `676.1` | `681.3` | `600.1` |
| `minflt` / `majflt` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |
| Peak `VmRSS`, kB | `330528` | `330836` | `330524` | `330732` |
| `s1` fps (mean of windows) / missed RTP packets | `30.0 / 0` | `30.0 / 0` | `29.8 / 0` | `29.6 / 0` |
| `s0` fps (mean of windows) | `24.9` | `25.0` | `25.0` | `25.0` |
| Pipeline FPS | `54.66` | `54.42` | `54.15` | `54.37` |

**Rule 9 decision: the tick stays.** The criteria were fixed before the runs, and both pairs meet each one: a higher
`30-50 ms` share; fewer intervals of `50 ms` or more (`0` against `14` and `11`); `max_dt_enc_ms` not worse by more
than `5 ms` (it is `12.9 ms` better); viewer PTS standard deviation not worse by more than `0.5 ms` (it is more than
`4 ms` better); no more intervals under `10 ms` (`0` everywhere); `aoi` avg not worse by more than `3 ms` (within
`0.4 ms`).

- The composite ran at about `29` encodes/s with `s1` at about `30` fps, with and without the tick: the tick changes
  how even the intervals are, not their number.
- The worker made `78` and `81` more voluntary context switches per second with the tick than in the paired run. Two
  runs of one variant differ by `73` and `76` per second, so the size of that cost is not well established. A worker
  retrying continuously at the `2 ms` floor would be expected to add several hundred.

**No viewer (`15 s`, tick binary):** `admit=0`, `idle_a=0` and every `dt_hist` bucket `0` in both windows, no `aoi` /
`skew` samples. The output worker's (`SCHED_FIFO 60`) voluntary context switch counter did not change over the
one-second samples from second `1` to second `13`; recognition ran (`53.2` FPS, `s0` + `s1`). `TOTAL enc=0.0` is not
evidence here: with the asynchronous output stage it reads `0.0` with a viewer too.

**Single view (`15 s`, USB `s0` only, loopback viewer):** `aoi` is in both `[perf] enc` lines (`69.0/123.0` and
`68.1/68.6 ms`), `skew` is absent, `dlat_avg=0.0 dlat_max=0.0`. Viewer PTS after the first `5 s`: `215` intervals, all
`30-50 ms`, standard deviation `0.731 ms`. That `next_tick_us()` is `-1` with one source is covered by the host test.

- A trade-off of a grid flush, by design and not measured separately: a frame of the pacing source that arrives just
  after a tick which another source's deferred tile used waits for the next tick.

### Gate and Layer A

- Full gate (`BUILD_ON_A76=1`, run by `board-check`) green: unit `74` suites / `11,022` checks, TSan `11` suites /
  `6,276` checks, both tidy passes `0` findings, `rules_lint.sh` `257` files (`7` allowed), Layer B `reference_chain`
  passed (`44` checks). The header and translation-unit counts did not change.
- **Layer A:** `--pool 1` and `--pool 3` (`1063` frames each) are `cmp`-identical to `reference/ref_evening.csv`
  (`6bbc3d74bccfadb2`).
- Host tests: `next_tick_us()` against `admit()` at `20` / `25` / `30` and jittered `60` fps, CFR, a source gone
  silent before the tick or only by `now_us` on an overdue tick, backpressure levels `0..3`, pause and a new session;
  the worker with no viewer (never asks for a flush time), its timed wake, the `2 ms` floor, its end after a frame
  publish and when the viewer leaves; `aoi` / `skew` sampling and the line format.
- The publish test takes the shortest publish-to-flush time of `50` trials. With the reset after
  `render_and_publish()` removed, it failed in `3` of `3` runs.

### Not run

- **The external Windows viewer, including a test against a clock common to both ends.** The only viewer was on the
  board, so on-screen smoothness and glass-to-glass latency are not measured.
- Any live source faster than about `30` fps (the 60 fps case is a host test).
- Live, the case of an overdue tick whose fast source has since gone stale (host test only).
- Dedicated tests of the floor reset after an idle publish and on an untimed wait.
- A rerun of the ABAB in the reverse order or with a lossy `s1`. Scene and light were not controlled beyond running
  the four slots back to back.
- Live three or four sources, `--net-fps > 0`, a slow viewer that raises backpressure, `--cpu-draw`, a soak longer
  than `45 s` with the final code.
- The USB camera in a controlled brighter light.
- A measurement of how long the worker retries at the `2 ms` floor on the board.

## Manual session: phone RTSP bitrate lowered to about 5 Mbit/s (2026-11-30)

A manual session on the board. **Its figures are recorded as handed over with the `--rtsp-transport` task; its raw
logs were not found locally, so they were not re-checked.**

- The bitrate of `s1` (IP Webcam, RTSP H.264, `720x1280` at `30` fps) went from about `16.0` to `4.98 Mbit/s`
  (`kbps=4981`) with the app's `2500 Kbit/s` preset, so the preset is not the delivered rate. The GOP is not
  controlled; `50` frames took `1.62..1.71 s`.
- **Buffer hypothesis dropped.** The RTSP source section above ("Where the loss is") measured no growth of the
  system-wide `Udp RcvbufErrors` in two of three runs (`+2` in the third) and no FFmpeg UDP FIFO overrun, so the
  losses of those two runs happened before the receive socket. A larger receive buffer is not treated as the fix.
- With a viewer, in windows without loss: `s1 dq_max` `90.6..133.7 ms`, `eagain=0`, `aoi` `71..72 ms`.
- One lost UDP packet in the same manual run (`RTP: missed 1`, then `errinfo=16`, `resyncs=2`, the `mpp_rkvdec2`
  reset count in `dmesg` from `116` to `118`; described in the session as a radio loss, the loss point was not
  measured) gave `s1 dq_max = 299.3 ms` in its window. A freeze of up to one GOP (about `1.67 s`) is the risk; it is
  not that measured figure.
- **Statistical reliability, as handed over:** `-97.5 %` proven, `-82.9 %` borderline, `-53.1 %` indicative only. The
  hand-over does not name the quantity behind each figure, so do not cite them without the session's own data.

## RTSP transport option and `udp` / `tcp` A/B, Tier 1 (branch `feat/rtsp-transport-option`, 2026-11-30)

### What changed

- `--rtsp-transport auto|tcp|udp` (INI key `rtsp_transport`, default `auto`), one value for all `rtsp://` sources:
  `Config::rtsp_transport` is copied into every `SourceEndpoint` after both parameter layers and passed through
  `MediaSource::use_rtsp()` to `NetRtspSource`.
- `NetRtspSource::setup_device()`: `auto` is unchanged (UDP first; TCP when that attempt fails, unless the status is
  `Absent` or the attach was cancelled). `tcp` makes no UDP attempt, and `udp` has no TCP fallback. The registry has
  `30` entries.

### Primary sources and anti-patterns avoided

- [FFmpeg RTSP protocol options](https://ffmpeg.org/ffmpeg-protocols.html#rtsp): `rtsp_transport`.
- [RFC 2326, section 10.12](https://www.rfc-editor.org/rfc/rfc2326#section-10.12): RTP / RTCP interleaved in the RTSP
  TCP connection.
- [`libavformat/rtsp.c`](https://github.com/FFmpeg/FFmpeg/blob/n8.1.3/libavformat/rtsp.c): the default reorder queue
  is empty over TCP; the default maximum reordering delay of a demuxer is `100 ms`. A skipped SDP media section
  (`allowed_media_types`) creates no stream.
- [`libavformat/rtpdec.c`](https://github.com/FFmpeg/FFmpeg/blob/n8.1.3/libavformat/rtpdec.c), `finalize_packet()`:
  the RTCP sender report enters `pts` only when the context has more than one stream. With the video stream alone,
  `pts` that the depacketizer did not set comes from the RTP timestamp. So **a missing sender report does not by
  itself give `AV_NOPTS_VALUE`**, and `clock_resyncs=0` says nothing about sender reports. Read in the sources of the
  installed build (its `libavformat` does not differ from the upstream `8.1` base). Whether this sender sends reports
  over TCP was not captured.
- Avoided: a silent fallback when the user forces a transport, a new retry loop, socket or buffer tuning, and the
  assumption that TCP is smoother or has less latency without a measurement.

### Gate and Layer A

- Full gate (`BUILD_ON_A76=1`, run by `board-check`) green: unit `74` suites / `11,056` checks, TSan `11` suites /
  `6,276` checks, both tidy passes `0` findings, `rules_lint.sh` `257` files (`7` allowed).
- **Layer A:** `--pool 1` and `--pool 3` (`1063` frames each) are byte-identical to `reference/ref_evening.csv`
  (`6bbc3d74bccfadb2`). **Layer B:** `reference_chain` passed (`44` checks).

### Live ABAB: `tcp`, `udp`, `tcp`, `udp`

USB `s0` + phone RTSP `s1` at about `5 Mbit/s`, `--pool 3`, follow-source H.264 preview, a TCP viewer on the board
that read and discarded the stream. `60 s` per slot, `2 s` between slots, the same binary and local config, only
`--rtsp-transport` differs. All four slots exited by the `SIGINT` timer (`124`) with the requested transport; none was
repeated or rejected. `[perf]` figures drop the first window (`10` windows kept); counters and the session summary
cover the whole slot. `aoi` / `skew` averages are admit-weighted.

| Figure | `tcp` 1 | `udp` 1 | `tcp` 2 | `udp` 2 |
|---|---|---|---|---|
| `units` / `pictures` | `1769 / 1769` | `1786 / 1752` | `1773 / 1773` | `1767 / 1700` |
| `bytes` / `kbps` | `36755915 / 4994` | `38719367 / 5209` | `36825435 / 4989` | `36750308 / 4992` |
| `superseded_total` / `clock_resyncs` | `12 / 0` | `11 / 0` | `12 / 0` | `12 / 0` |
| `resyncs` / `dropped` | `0 / 0` | `2 / 2` | `0 / 0` | `2 / 2` |
| `RTP: missed` lines (packets) / `errinfo` lines | `0 (0) / 0` | `4 (4) / 2` | `0 (0) / 0` | `3 (3) / 2` |
| `mpp_rkvdec2 ... resetting` delta | `0` | `4` | `0` | `0` |
| UDP receive errors / unknown port, deltas | `0 / 0` | `0 / 37` | `0 / 0` | `0 / 19` |
| `s1 dq_max` min / median / max, ms | `117.2 / 133.8 / 205.1` | `88.2 / 120.2 / 230.8` | `109.2 / 122.8 / 167.7` | `103.9 / 124.2 / 527.1` |
| Kept windows with `s1 dq_max > 200 ms` | `1` | `3` | `0` | `3` |
| `s0 dq_max` min / median / max, ms | `52.0 / 52.3 / 55.2` | `52.0 / 52.3 / 52.8` | `52.0 / 52.3 / 52.9` | `52.0 / 52.0 / 56.2` |
| `aoi` avg / max, ms | `73.8 / 210.0` | `73.1 / 210.0` | `72.6 / 126.0` | `74.6 / 261.7` |
| `skew` avg / max, ms | `39.1 / 141.1` | `40.2 / 180.3` | `39.0 / 118.1` | `42.0 / 689.7` |
| `dt_hist` `<10 / 10-30 / 30-50 / >=50` | `0/33/998/191` | `1/34/1052/154` | `0/44/1097/113` | `0/40/1072/139` |
| Share of `30-50 ms` | `81.67 %` | `84.77 %` | `87.48 %` | `85.69 %` |
| `dt_max`, ms | `52.4` | `52.9` | `53.2` | `53.4` |
| `deadline_miss` / `minflt` / `majflt` | `0/0/0` | `0/0/0` | `0/0/0` | `0/0/0` |
| Peak `VmRSS`, kB | `354300` | `363100` | `354544` | `366468` |

- **Loss:** only the `udp` slots lost packets. By window: `tcp` had one kept window of `20` above `200 ms` (`205.1`,
  `tcp` 1) with no loss, warning or reset logged in it. `udp` had `6` of `20`: `5` windows with a logged loss
  (`204.1`, `230.8`, `221.0`, `527.1`, `239.6 ms`) and `1` without one (`216.2 ms`, right after the `239.6 ms`
  window). Without those five loss windows `udp` spanned `88.2..216.2 ms`, `tcp` `109.2..205.1 ms`.
- `udp` 1 had a fourth missed packet, with a decoder reset, after its last `[perf]` window: it is in the slot
  counters and in no window.
- Four of the five kept `udp` loss windows logged a missed packet without a decoder reset; whether the picture was
  damaged was not checked. `max delay reached` lines appeared only in the `udp` slots.
- The first window of both `udp` slots, which the aggregation drops, had a decoder reset and `s1 dq_max` of
  `1011.1` and `1408.0 ms` (`tcp`: `124.0` and `187.8 ms`).
- **The cause of the `205.1 ms` `tcp` window is not established:** a pause at the sender, a TCP retransmission with
  head-of-line blocking and a network delay were not told apart (no packet capture, no sender-side counters).
- `aoi` average, `tcp` against the paired `udp` slot: `+0.7` and `-2.0 ms`. The `30-50 ms` share and the number of
  intervals of `50 ms` or more favour `udp` in pair 1 and `tcp` in pair 2.

**Decision for the board's local config: it stays `auto`.** The criteria were fixed before the runs: in both pairs
`tcp` had to show no missed packet, resync, drop or decoder reset, no `aoi` degradation against `udp`, and
`s1 dq_max` of at most `200 ms`. The loss, resync, drop and reset criteria held in both pairs. Pair 1 missed the
`dq_max` limit by `5.1 ms` in one window. Its `aoi` average was also `0.7 ms` worse for `tcp` (equal maxima,
`210.0 ms`); no tolerance had been set for `aoi`, so that criterion is not counted as met in pair 1 (pair 2: `2.0 ms`
better). In these four slots `tcp` lost no picture and had no loss freeze, so this is a decision by the preset
criteria, not evidence that `udp` is better.

### Not run

- A longer or repeated ABAB, the reverse order, or controlled (injected) loss; the loss of the `udp` slots was
  whatever the link did, and scene and light were not controlled.
- A packet capture or sender-side statistics, so the source of the long gaps without loss and the presence of RTCP
  sender reports are not measured.
- The external Windows viewer, glass-to-glass latency, or a visual check for picture damage. The only viewer was on
  the board and discarded the stream.
- Live `auto` in this A/B, the live TCP fallback of `auto`, a forced `udp` against a server that only serves TCP, and
  two or more RTSP sources.
- A stop or unplug during a TCP session (a stalled TCP stream), a soak longer than `60 s`, other bitrates, and the
  run without a viewer.

## EncodePacer VFR cadence under Wi-Fi jitter, Tier 2 (branch `fix/vfr-pacer-jitter-resilience`, 2026-12-01)

### Cause

- Multi-view follow-source mode (`--net-fps 0`) paces by the fastest active source. A source's period was the median of
  its last `7` accepted intervals; intervals under `10 ms` or over `500 ms` are not accepted.
- A jittery source delivers a long gap and then a catch-up burst. The burst intervals under `10 ms` are not sampled
  while the long ones are, so the median of a short window can exceed the real period. A longer step makes the pacer
  skip frames. A capture of the phone RTSP source on 2026-11-30 (before this change) had a next interval under `5 ms`
  after `56` of `64` gaps over `80 ms`.
- `master` does not print the step, so its step in the live runs below was not measured. The link between the estimator
  and the lower `admit` rests on this reasoning, the unit tests and the A/B.

### Change

- `kCadenceWindow` `7 -> 21` accepted intervals per source (about `0.7-1.0 s` at `30 fps`).
- `cadence_period_us()` replaces `median_period_us()`: the lower quartile (`p25`) of the stored intervals. The index is
  `max( 1, count / 4 )` from `3` intervals on, so the shortest interval is never taken. Fewer than `3` intervals are
  still not trusted. The `[33.3 ms, 200 ms]` clamp, the stale-source limit and the backpressure floors are unchanged.
- `kMinSampleUs` (`10 ms`, unchanged, like the `500 ms` of `kMaxSampleUs`) filters **only the intervals that update the
  cadence statistics** in `EncodePacer::observe_source()`. The filter never discards a fresh frame:
  `NetEncoder::publish()` goes on whatever the interval was, and in a live multi-view session the frame updates its
  tile there (a frame the pacer does not encode at once arms `canvas_dirty_`).
- `EncodePacer::last_step_us()`: the step of the last admitted paced live frame (`0` for an unpaced one and for a new
  session). `[perf] enc` prints it for live encodes as `step=avg/max` (ms); without a paced encode the field is absent.
- Tests: stalls with bursts under `10 ms` plus the stale-source fallback, `15` and `20 fps` sources with fast
  outliers, the first `3` intervals, the limit of late intervals in the window, `last_step_us()`, and the `step=`
  field.
- Known trade-off: `p25` leans to the short side. `6` short intervals among `21` set the step; the clamp keeps it at
  `33.3 ms` or more. A source that really slows down is followed once about three quarters of the window is new.
  The same lean applies to symmetric jitter: for a source slower than `30 fps` the step is expected to fall below its
  mean period, so the paced rate and the follow-source bitrate can exceed the source rate. This follows from the
  quantile and was not measured.
- No new OS or driver call, thread, lock or timer.

### Gate and Layer A

- Full gate (`BUILD_ON_A76=1`, run by `board-check`) green: unit `74` suites / `11,108` checks, TSan `11` suites /
  `6,276` checks, both tidy passes `0` findings, `rules_lint.sh` `257` files (`7` allowed). The tidy results came
  mostly from the result cache (the last repeat after the comment changes: `258` hits, `14` runs).
- **Layer A:** `--pool 1` and `--pool 3` (`1063` frames each) are byte-identical to `reference/ref_evening.csv`
  (`6bbc3d74bccfadb2`). **Layer B:** `reference_chain` passed (`44` checks).
- Layer A, Layer B and the live ABAB ran on the code of the first commit (`ed518eb`). The later commits changed only
  comments and documentation.

### Live ABAB: `master` (`76165ba`), branch, `master`, branch at `--net-fps 0`

USB `s0` (`20 fps`) + phone RTSP `s1` (`30 fps`) over `--rtsp-transport tcp`, a TCP viewer on the board that read and
discarded the stream. `60 s` per slot, `2 s` between slots, the same local config. All four slots exited by the
`SIGINT` timer (`124`); one series, no slot repeated. `[perf]` figures drop the first window (`10` windows kept).

| Figure | `master` 1 | branch 1 | `master` 2 | branch 2 |
|---|---|---|---|---|
| `admit` fps min / median / max | `23.8 / 24.8 / 26.0` | `28.8 / 29.5 / 29.8` | `22.8 / 24.8 / 26.6` | `29.2 / 29.6 / 29.8` |
| `admit` fps mean | `24.84` | `29.44` | `24.68` | `29.60` |
| `dt_hist` `<10 / 10-30 / 30-50 / >=50` | `1/42/1055/144` | `9/104/1342/17` | `3/40/1063/128` | `10/114/1331/25` |
| Share of `30-50 ms` | `84.94 %` | `91.17 %` | `86.14 %` | `89.93 %` |
| Share of `>=50 ms` | `11.59 %` | `1.15 %` | `10.37 %` | `1.69 %` |
| `dt_max` median / max, ms | `52.1 / 52.6` | `52.6 / 53.5` | `52.6 / 53.5` | `52.5 / 53.1` |
| `step` avg / max, ms | not printed | `33.9 / 40.9` | not printed | `33.7 / 39.5` |
| `step` window average min / max, ms | not printed | `33.5 / 34.7` | not printed | `33.3 / 34.2` |
| `aoi` avg / max, ms | `75.8 / 178.2` | `75.0 / 188.7` | `75.4 / 199.0` | `75.5 / 183.2` |
| `skew` avg / max, ms | `40.1 / 128.3` | `41.3 / 122.4` | `40.5 / 124.0` | `39.7 / 147.2` |
| `s1 dq_max` min / median / max, ms | `133.3 / 169.5 / 184.5` | `139.9 / 174.8 / 189.2` | `140.5 / 158.6 / 184.2` | `127.5 / 163.9 / 191.4` |
| `qflush` / `clamp` / `deadline_miss` | `0/0/0` | `0/0/0` | `0/0/0` | `0/0/0` |
| `minflt` / `majflt` | `0/0` | `0/0` | `0/0` | `0/0` |
| Peak `VmRSS`, kB | `354604` | `354352` | `354320` | `354864` |
| Bytes read by the viewer in the slot | `13100028` | `15548540` | `13074836` | `15686344` |

- The `s1 dq_max` ranges overlap, so the long input gaps were of a similar size in all four slots.
- `admit` rose by `4.6` and `4.9 fps` in the two pairs. One kept window of branch 1 was at `28.8 fps`, below the
  expected `29.0`. `master` was slightly below the expected `25-26 fps`.
- Intervals of `50 ms` or more did not disappear, and `dt_max` did not change.
- Short intervals became more frequent: encodes under `30 ms` apart rose from `43` and `43` (`3.46 %`, `3.48 %`) on
  `master` to `113` and `124` (`7.68 %`, `8.38 %`) on the branch. Whether this is visible was not checked.
- By the code, such intervals are the regular phase catch-up of the phase-locked grid of `advance_grid` and not a
  breach of the minimum step, which `admit()` measures from the grid anchor rather than from the previous encode: at a
  `33.3 ms` step, after a late tick `37-53 ms` behind an on-grid one the next may come about `13-30 ms` later (sooner
  if that late tick was itself more than about `20 ms` behind its grid slot); this was not checked interval by
  interval.
- `step` is not pinned at `33.3 ms`: its maximum reached `40.9 ms`.
- `aoi` and `skew` show no clear difference.
- The viewer read about `19 %` more bytes on the branch: with more encodes the follow-source stream carries a higher
  bitrate.
- **PTS drift (branch 2): none seen.** A saved MPEG-TS segment of `1585` video packets: `ΔPTS` `53.624155 s` against
  `53.623339 s` between the `monotonic()` arrival marks of its first and last video PES, `+0.8 ms` (`0.9 ms` per
  minute, limit `50`), `clamp 0`. `ffprobe` reported a missing PPS for the first packet: the segment starts one packet
  before its first keyframe.

### `step` against the `s1` frame rate, from the same logs

Read afterwards from the four saved slot logs, with no new run.

- **RTSP input** (`kbps=` of `rtsp: session closed`): `4979`, `4979`, `4975`, `4969 kbps` (`master` 1, branch 1,
  `master` 2, branch 2); all four lines have `resyncs=0 dropped=0`.
- Per kept `5 s` window of the branch slots: `period_s1 = 1000 / (f / 5)` ms from `s1 f=` of `[perf] src`, compared with
  the `step` average of `[perf] enc` as `(step_avg - period_s1) / period_s1`. `f` counts the frames the frame thread
  took, and one frame is about `0.67 %` of it. The average is printed to `0.1 ms` (rounding error up to about `0.15 %`). The comparison is
  not symmetric: the step cannot go below `33.33 ms` (`kMinVfrStepUs`), so a window with `f > 150`, whose period is
  under that floor, is expected to show a positive difference.

| Branch slot | Windows | Difference min / mean / max | Windows over `3 %` in magnitude |
|---|---|---|---|
| 1 | `10` | `+0.05 / +1.72 / +4.10 %` | `2` |
| 2 | `10` | `-0.82 / +0.76 / +2.60 %` | `0` |

| Window | `s1 f` | `period_s1`, ms | `step` avg, ms | Difference | `s1 dq_max`, ms | `admit` fps |
|---|---|---|---|---|---|---|
| Largest difference: branch 1, the `28.8 fps` window | `150` | `33.33` | `34.7` | `+4.10 %` | `139.9` | `28.8` |
| Second one over `3 %`, branch 1 | `151` | `33.11` | `34.3` | `+3.59 %` | `149.8` | `29.2` |
| Peak `s1 dq_max` of branch 1 | `150` | `33.33` | `33.5` | `+0.50 %` | `189.2` | `29.4` |
| Peak `s1 dq_max` of branch 2 | `151` | `33.11` | `33.3` | `+0.57 %` | `191.4` | `29.6` |

- The `3 %` threshold holds in `18` of the `20` windows, **not in all of them**. Both peak `s1 dq_max` windows are
  within it; the cause of the two larger differences was not isolated.
- `s1 f` leaves out the superseded pictures (`s1 skip=`, `0-3` per window). With `f + skip` as the frame count, `4` of
  the `20` windows are over `3 %` (three in branch 1, one in branch 2); the largest stays `+4.10 %`.

### Not run

- A longer or repeated ABAB, the reverse order, or injected jitter; scene, light and the radio link were not
  controlled.
- The external Windows viewer, a visual smoothness check and glass-to-glass latency.
- Live runs with `--net-fps 0` and a single source, a fixed `--net-fps`, `udp`, another pair of frame rates, a source
  that lowers its rate or disappears during the run, congestion of the viewer link, a soak longer than `60 s`, and the
  run without a viewer.
- A live A/B that separates the window length from the quantile (the two changes were measured together).
- A unit test or live run of symmetric jitter on sources slower than `30 fps` (for example two `15 fps` sources).

## RTSP pre-decode jitter buffer `--rtsp-jitter-ms`, Tier 2 (branch `feat/rtsp-jitter-pacer`, 2026-12-01)

### Rule 9: primary sources and anti-patterns avoided

- [RFC 3550](https://www.rfc-editor.org/rfc/rfc3550) (§5.1 RTP timestamp, §6.4.1 sender report): the playout schedule
  is `cap_us + B` on the local monotonic clock, where `cap_us` comes from `RtpClock`. No RTCP SR is needed, and the
  clock mapping absorbs the drift between the two oscillators.
- [FFmpeg RTSP](https://ffmpeg.org/ffmpeg-protocols.html#rtsp), read from the source of the installed build
  (`129a3cf0d7`): with `rtsp_transport=tcp`, `rtsp.c` opens the control and data socket as `tcp://...?timeout=` with the
  demuxer's `timeout`. `tcp.c` takes it as `rw_timeout`, and `ff_network_wait_fd_timeout()` (`network.c`) also calls
  the `AVIOInterruptCB` every `100 ms`. A stalled TCP read is therefore bounded by `timeout` and by the interrupt
  deadline (both `kReadTimeoutMs` = `4000 ms`). **No `rw_timeout` option was added.**
- [MPP `rk_mpi.h`](https://github.com/HermanChen/mpp/blob/20959ec3/inc/rk_mpi.h) (`decode_put_packet`,
  `decode_get_frame`, `reset`): `MppH264Decoder` stays single-threaded, with `kMaxDpbSlots = 16`.
- Avoided: queueing decoded dma-bufs (it would use up the DPB); sleeping to a playout time on the `av_read_frame()`
  thread (it would distort `recv_us` and back up the socket); dropping a lone compressed P unit; re-buffering after an
  underrun; allocation per unit on the paced path.

### Design

- `core/rtsp_jitter_pacer.hpp` (SDK-free, no lock): `24` slots. `init()` commits `128 KiB` per slot; a larger unit
  grows its buffer once, to the `512 KiB` ceiling. A unit over the ceiling is refused like a corrupt packet. If every
  key unit of a stream were over it, nothing would be decoded with the buffer on (`B = 0` takes up to `4 MiB`); the
  refusal is logged.
- Overflow (ring full, or a span over `B + 35 ms`): drop everything before the newest key unit. A full ring without
  one is dropped whole and the decoder is reset. A long span without a key unit is decoded without a sleep.
- The `24` slots (the size the task set) bound the frame rate times `B`: up to `45 fps` at `500 ms` and `60 fps` at
  `350 ms`, as the unit test checks. These are zero-jitter limits: the test's stream has no network delay, exact frame
  spacing and a consumer that keeps up. At the limit only one or two slots are spare, so uneven capture times, or a
  backlog that arrives faster than it is decoded, can fill the ring below these rates (not measured). Above that the ring fills in steady state: units before a key unit are skipped, or,
  with no key unit queued, the decoder is reset until the next one. The first such reset of a session is logged. No
  live stream over `30 fps` was run.
- A damaged unit drops the whole ring (as the task set it), including intact units queued before the damage, which
  `B = 0` would already have shown: up to `B` of picture is lost per damaged packet.
- `underruns` counts only units taken more than `5 ms` after `cap_us + B`, not an empty ring between units in time.
- `platform/rtsp_jitter_wait.hpp`: the pacer's wait, so that the TSan suite runs the production code. After the rx
  thread's end the tail is still paced, and the timed wait wakes only on a *change* of `rx_done` (a level test would
  spin). The threads suite bounds the pacer thread's CPU time there.
- `NetRtspSource` with `B > 0`: the worker reads and queues, the pacer owns the decoder. `prime()` is unchanged, and
  `B = 0` starts no second thread and reserves no slot. `retire()` still takes no lock.
- Found in live testing and fixed: on an application stop the rx thread ended through the interrupt callback before
  `worker_stop` was set, so the pacer went on decoding the queued tail until `teardown()`. The worker's end now sets
  `jitter_stop_` when the application stop flag is raised.

### Tests, gate and Layer A

- `rtsp_jitter_pacer` (`126` checks): disabled mode; the frame rate limit of the ring; playout at `120` / `150` / `500 ms`; a `30 fps` profile through
  `RtpClock` where inter-arrival gaps of `88`-`183 ms` at `B = 150 ms` give `0` underruns, and a `209 ms` gap gives
  underruns without a lasting extra delay; `24 h` (`2,592,000` units) at `+100` and `-100 ppm`, held time never over
  `B`; both overflow branches, the full-ring cases, sizes and corruption, buffer reserve; a deterministic fuzzer
  (`4 x 25,000` steps) for depth, `wait_us > 0`, order, bytes and "no P unit follows a hole without a decoder reset".
- `rtsp_jitter_threads` (`33` checks, also under TSan): rx and pacer threads with bursts and damaged units over
  repeated sessions; the paced tail; stop during a timed and an untimed wait; retire without a notify.
- Full gate on A76: `76` unit suites / `11,296` checks and `12` TSan suites / `6,309` checks, `0` failed; clang-tidy
  `0` findings; `rules-lint: PASS (262 files)`.
- Layer A: pool `1` and pool `3` are `cmp`-identical to `reference/ref_evening.csv` (SHA-256
  `6bbc3d74bccfadb2be64fe7edcc00441cc07eef7282a754fc379983d11b3f24e`). Layer B passes in `light_ai_tests`.

### Live ABAB: `0`, `150`, `0`, `150 ms`, then `150`, `0 ms`

Two sources: a USB camera (`s0`) and a phone's RTSP H.264 stream over Wi-Fi (`s1`, `720x1280`, about `30 fps`),
`rtsp_transport=tcp`, `--net-fps 0`, a loopback viewer on the pull port, `60 s` per slot ended by SIGINT. The first
`5 s` window is excluded, except in the `deadline_miss` totals. Slots `5` and `6` were added to repeat the pair and to
sample `VmRSS`. All six ran on the build before the stop fix (it changes the stop path only). The fixes made
after code review (the first-overflow warning, the pacer's fatal path) came later still; the final code had one `30 s`
run at `150 ms` with the same two sources: `875` units, `resyncs=0`, `dropped=0`, `jitter_ff=0`, `jitter_skip_idr=0`,
`jitter_underrun=1`, `jitter_ovf_resync=0`, `jitter_max_q=6`, `deadline_miss=2` in the first window and `0` in the other `4`.

| Slot | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| `jitter_ms` | `0` | `150` | `0` | `150` | `150` | `0` |
| `s1 dq_max` median / max, ms | `168.1 / 177.7` | `36.0 / 109.9` | `160.8 / 176.5` | `36.3 / 46.1` | `36.5 / 109.6` | `172.5 / 186.5` |
| `s1 f`, 10 windows | `1496` | `1493` | `1498` | `1502` | `1493` | `1501` |
| input `kbps` | `4974` | `4970` | `4970` | `4967` | `4975` | `4976` |
| `resyncs` / `dropped` / `clock_resyncs` | `0/0/0` | `0/0/0` | `0/0/0` | `0/0/0` | `0/0/0` | `0/0/0` |
| `jitter_ff` / `skip_idr` / `underrun` / `ovf_resync` / `max_q` | - | `1/0/2/0/6` | - | `1/0/5/0/6` | `0/0/7/0/6` | - |
| `admit`, fps | `29.4` | `29.9` | `29.4` | `30.0` | `29.9` | `29.6` |
| `step` avg / max, ms | `33.9 / 41.8` | `33.4 / 33.6` | `33.9 / 39.7` | `33.3 / 33.6` | `33.4 / 33.7` | `33.7 / 39.7` |
| `dt_hist` | `9,111,1320,30,0,0` | `0,6,1485,4,0,0` | `8,100,1344,20,0,0` | `0,0,1501,0,0,0` | `0,7,1483,3,1,0` | `8,115,1334,23,0,0` |
| `qflush` / `clamp` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |
| `aoi` avg / max, ms | `76.2 / 178.5` | `161.2 / 221.1` | `73.3 / 179.6` | `158.3 / 211.2` | `161.7 / 219.5` | `75.1 / 193.5` |
| `skew` avg / max, ms | `38.9 / 132.0` | `91.1 / 134.1` | `40.3 / 126.6` | `92.0 / 138.9` | `90.7 / 132.2` | `40.7 / 126.1` |
| `deadline_miss`, all windows | `4` | `10` | `2` | `2` | `11` | `2` |
| `minflt` / `majflt` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` | `0/0` |
| `VmRSS`, kB (`/proc`, every `5 s`) | not sampled | not sampled | not sampled | not sampled | `366176-366440` | `354204-354300` |

- Cost of `150 ms` against `0 ms`, pairs `2-1`, `4-3`, `5-6`: `aoi` avg `+85.0` / `+85.0` / `+86.6 ms`, max `+42.6` /
  `+31.6` / `+26.0 ms`; `skew` avg `+52.2` / `+51.7` / `+50.0 ms`, max `+2.1` / `+12.3` / `+6.1 ms`. All are below the
  `150 ms` setting: at `0 ms` part of the delay is already spent waiting out the bursts.
- `VmRSS` is about `+12000 kB` with the buffer (one pair). `[perf]` does not print it. The slots take about `3 MiB`; the
  rest is probably the pacer's stack under `mlockall(MCL_FUTURE)`, which was not measured separately.
- `deadline_miss`: in all six slots every window with a miss also has `or_cnt > 0`, the synchronous AutoOrient probe
  of `s0` on the frame thread (`or_max` about `78 ms`). The probes lasted `1` window in some slots and `3` in slots `2`
  and `5` (both `150 ms`). Ablation: `40 s` at `150 ms` with `--src-rot 0` on both sources gave `deadline_miss=0` in
  all `7` windows. Whether the buffer can change how long AutoOrient probes was not established.
- TCP stall through a local relay that stops forwarding without closing, at `0` and `150 ms`, with one and with two
  sources: the frame thread detached the source after about `2.0-2.1 s` (its `2 s` watchdog, before the `4 s` demuxer
  timeout), the session closed `0.5-0.7 s` later and the prober re-attached it. This shows that a stalled
  `av_read_frame()` is interrupted; the demuxer's own `4 s` bound rests on the source reading above.
- Before the stop fix, two re-attached `150 ms` sessions of these relay runs logged one `decoder dropped a picture`
  at the stop (`resyncs=1 dropped=1`), and the re-attached `0 ms` sessions none. Six further plain stops per setting
  and one more `150 ms` relay run showed none either, so it is intermittent. Of those six plain stops per setting,
  `3` logs per setting survive (`stop_{0,150}_4..6.log`): `_1..3` were overwritten by the runs after the fix. After the fix, `3` plain stops per setting
  and the kept `150 ms` relay log (that run was made twice, the first log was overwritten) showed none. A truncated
  unit in the decoded tail is the suspected cause; it was not proven.

### Not run

- Slots longer than `60 s`, a soak, injected delay or loss (`netem`); the radio band, signal level, scene and light
  were neither measured nor controlled.
- Live runs with `120` or `500 ms`, with `udp` or `auto` and the buffer on, with a fixed `--net-fps`, and an ABAB with
  a single source.
- `jitter_skip_idr` and `jitter_ovf_resync` stayed `0` live; those paths are covered by the unit tests and the fuzzer
  only.
- A live measurement of the demuxer's own `4 s` timeout without the frame thread's watchdog.
- An external viewer, a visual smoothness check and glass-to-glass latency.

## RTSP jitter pacer and `RtpClock` tuning; parser bypass rejected, Tier 2 (branch `feat/rtsp-low-latency-pacer-opt`, 2026-12-01)

### Rule 9: primary sources and anti-patterns avoided

- [ITU-T H.264](https://www.itu.int/rec/T-REC-H.264) (Annex B; §7.4.1.2.4, first VCL NAL unit of a primary picture):
  the end of an access unit is seen from what follows it.
- [FFmpeg `AVStream`](https://ffmpeg.org/doxygen/trunk/structAVStream.html) `need_parsing`, read from the source of the
  installed build (`129a3cf0d7`): `rtpdec_h264.c` declares `AVSTREAM_PARSE_FULL`, and `rtsp.c` copies it to the stream.
- [`pthread_attr_setstacksize(3)`](https://man7.org/linux/man-pages/man3/pthread_attr_setstacksize.3.html): the
  default `8 MiB` stack is mapped whole, and
  [`mlockall(MCL_FUTURE)`](https://man7.org/linux/man-pages/man2/mlock.2.html) locks it into RAM.
- Avoided: an adaptive jitter target or `±2-5 %` soft pacing on a periodic Wi-Fi sawtooth (oscillation, micro-freezes
  while the target grows, a conflict with `EncodePacer`); handing raw VCL fragments to the decoder; edits of the widely
  included `pi_mutex.hpp` / `joining_thread.hpp` for under `1 ms`; a closure allocation for `pthread_create`.

### Parser bypass (`AVSTREAM_PARSE_NONE`): not implemented

The plan was to switch FFmpeg's parser off and to hand out an access unit as soon as a packet with a VCL NAL arrived
(one slice per picture, a second VCL NAL of the same PTS switching to a multi-slice mode). Its premise, one packet per
NAL unit or STAP-A, does not hold:

- `rtpdec_h264.c` returns one `AVPacket` per RTP payload. For FU-A (`ff_h264_handle_frag_packet()`) only the first
  fragment gets a start code and the rebuilt NAL header; the others are bare bytes. The parser is what assembles them.
- Live check with the phone camera (`ffprobe -fflags +noparse`, the same demuxer path): `1625` packets for `91`
  pictures (median `20`, maximum `49` per picture), `92` of them with a start code. The planned assembler would have
  decoded the first `~1.2 KB` of each picture and prefixed the rest to the next one.
- The end of a unit is in the RTP marker bit and in the FU-A end bit. `rtpdec.c` passes the marker only to the payload
  handler, which does not use it here; neither bit reaches `AVPacket`. From packets alone the end is known when the PTS
  changes: the same moment at which the parser hands the unit out, so there is nothing to gain.
- What the bit would give, from a read-only RTSP-over-TCP probe of the raw RTP (`120 s`, `3595` pictures): the marker
  was set on the last packet and no other in `3595 / 3595`; one VCL NAL per picture; first to marker packet `0.6 ms`
  median, `1.5 ms` p90; marker to the next picture's first packet `32.5 ms` mean, `31.9 ms` median, `5.3` / `62.4 ms`
  p10 / p90. So about one frame interval can be had, but not through this API.
- Ways to it, none taken (each needs a decision): the FFmpeg fork passes the marker on in the packet (a new
  `/usr/local` install, which changes every later gate and FPS figure); an own RTP depacketizer instead of
  `rtpdec_h264`. Ending a unit at a short FU-A fragment was rejected: this camera's inner fragments were all `1188`
  bytes, but nothing requires a sender to keep them equal, and a shorter one would cut a picture.

### Design

- `RtpClock`: the offset rises by `1/128` of the difference, `100 us` per unit at most (`kMaxUpStepUs`; was `1/64`,
  `1000 us`). A lasting rise of the network delay is followed at `3.0 ms/s` at `30 fps` while the difference is over
  `12.8 ms`, then ever more slowly: of a `+100 ms` step, `95 ms` by unit `993` (`33.1 s`) and `99 ms` by unit `1205`
  (`40.2 s`); the integer division stops at `99.873 ms`. A rise over `2 s` still resyncs. The first commit of this
  branch capped the step at `20 us`; its measurements are marked below. `cap_us` is also the base of `aoi` and `skew`,
  so these two are **not comparable** with earlier builds.
- `push_paced_unit()` / `drop_paced_units()` (`platform/rtsp_jitter_wait.hpp`, run by the TSan suite): `notify_one()`
  after the unlock, and for a push only when the ring was empty, a resync is asked for or
  `due_changed_or_overflow()`. `teardown()` takes `jitter_mx_` only when a pacer runs.
- `StackThread` (`platform/stack_thread.hpp`): the pacer's stack is `512 KiB`. Slot and pacer buffer reserve: `64 KiB`
  (was `128 KiB` per slot and `512 KiB` for the pacer's buffer).
- `rtsp: session closed` adds `net_jitter_max_ms` (whole ms, truncated) and `net_jitter_hist`, six bins of
  `recv_us - cap_us` in ms, in this order: `[0, 30)`, `[30, 60)`, `[60, 90)`, `[90, 120)`, `[120, 150)`, `150` and over;
  a negative difference counts as `0`. Both are there at every `B`, the units of the prime included. It is the delay over
  the clock's near-minimum, as `av_read_frame()` sees it (parser included), not an absolute network delay. With the
  buffer it also adds `jitter_buf_kb`, the bytes reserved by the slots and the pacer's buffer.

### `RtpClock` ablation on one arrival trace

A script model of `RtpClock::map()` over the same trace: the `3595` pictures of the probe above (`3594` with an arrival
time for the next one, which stands for the parser's output time), the first `100` excluded. Three variants: `master`
(`1/64`, `1000 us`), the first commit of this branch (`1/128`, `20 us`) and the final one (`1/128`, `100 us`).

| `master` minus the variant's `cap_us`, ms: how much earlier a unit is due at `cap_us + B` | p50 | p90 | p99 | max |
|---|---|---|---|---|
| `1/128`, `20 us` | `8.2` | `13.1` | `17.2` | `20.1` |
| `1/128`, `100 us` | `4.3` | `8.4` | `12.3` | `16.8` |

Neither is ever negative. The price at an unchanged `B`, units arriving more than `5 ms` after `cap_us + B`:

| `B`, ms | `master` | `20 us` | `100 us` |
|---|---|---|---|
| `60` | `145` | `195` | `176` |
| `90` | `39` | `51` | `47` |
| `120` | `18` | `19` | `18` |
| `150` | `10` | `11` | `11` |

### Tests, gate and Layer A

- `rtp_clock`: both branches of the step (the `100 us` cap over a `12.8 ms` difference, `1/128` of it under that), a
  burst of `5` late units over `150 ms` (`500 us` in total), a lasting `+100 ms` step (`95 ms` within `1000` units, `99 ms`
  within `1210`); the `±100 ppm` and `0..30 ms` jitter streams stay within `3 ms`.
- `rtsp_jitter_threads` (also under TSan) uses the production push: a span overflow ends a long timed wait; `StackThread`
  start, restart, stack size, the `PTHREAD_STACK_MIN` floor, a failed start and the joining destructor.
- Full gate on A76: `76` unit suites / `11,322` checks and `12` TSan suites / `6,321` checks, `0` failed; clang-tidy
  `0` findings; `rules-lint: PASS (263 files)`.
- Layer A: pool `3` is `cmp`-identical to `reference/ref_evening.csv` (SHA-256
  `6bbc3d74bccfadb2be64fe7edcc00441cc07eef7282a754fc379983d11b3f24e`); pool `1` was run, and identical, on the first
  commit of this branch.

### Live ABAB: `0`, `150`, `0`, `150 ms`

Taken on the first commit of this branch (`bdb7437`), with the `20 us` cap, **before** the cap was raised to `100 us`;
not repeated after it.

A USB camera (`s0`) and the phone's RTSP stream over Wi-Fi (`s1`), `rtsp_transport=tcp`, `src_rot = 0` on both sources,
a loopback viewer on the pull port, `40 s` per slot ended by SIGINT. All `7` `[perf]` windows of a slot are included;
`aoi` and `skew` are the median of the window averages / the largest window maximum. `VmRSS` from `/proc` at about
`20 s` and `37 s`.

| Slot | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| `jitter_ms` | `0` | `150` | `0` | `150` |
| `units` / `pictures` | `1173 / 1173` | `1179 / 1175` | `1176 / 1176` | `1175 / 1171` |
| `s1 dq_max`, largest window, ms | `201.4` | `102.8` | `186.2` | `63.5` |
| `aoi`, ms | `74.8 / 224.4` | `122.7 / 218.8` | `74.4 / 207.4` | `142.9 / 210.3` |
| `skew`, ms | `22.4 / 189.7` | `118.2 / 179.2` | `22.2 / 144.1` | `110.0 / 147.2` |
| `net_jitter_max_ms` | `208` | `219` | `177` | `180` |
| `net_jitter_hist` | `465/631/51/18/3/5` | `466/639/46/19/4/5` | `444/668/41/18/3/2` | `436/672/45/16/3/3` |
| `deadline_miss` | `0` | `0` | `0` | `0` |
| `resyncs` / `dropped` / `clock_resyncs` | `0/0/0` | `0/0/0` | `0/0/0` | `0/0/0` |
| `jitter_ff` / `skip_idr` / `underrun` / `ovf_resync` / `max_q` | - | `2/0/6/0/8` | - | `0/0/1/0/5` |
| `jitter_buf_kb` at the end | - | `2048` | - | `2048` |
| `VmRSS` at `20 s` / `37 s`, kB | `354392 / 354392` | `356568 / 356828` | `354656 / 354660` | `357168 / 357172` |

- `VmRSS`, `150` minus `0 ms`: `+2176` / `+2436 kB` (pair `2-1`), `+2512` / `+2512 kB` (pair `4-3`). The entry of the
  buffer's own PR above recorded about `+12000 kB`, from another session; the old build was not re-run here.
- `jitter_buf_kb = 2048` is the `25 x 64 KiB` reserve with one buffer grown to `512 KiB`. Every other buffer that ever
  takes a unit over `64 KiB` grows the same way, once (`push()` reserves `512 KiB` at once; `pop()` only swaps the
  buffers), and never shrinks while the source lives, reconnects included: in a 24/7 run the bound of
  `25 x 512 KiB = 12.5 MiB` per `rtsp://` source can be reached, so with larger pictures or longer runs the saving on
  the slots can shrink to nothing. The saving on the pacer's stack (`512 KiB` instead of `8 MiB`) does not depend on
  the unit sizes: it is permanent. How large the units of these runs were was not logged.
- The stack, the smaller reserve and the conditional notify were not measured one by one: no CPU time or wakeup count
  was taken, so no gain is claimed for the notify. The owner accepted the notify outside the lock, without the empty
  wakeups, as standard `std::condition_variable` hygiene, not a system hack that the measure-each rule covers (a waiver
  of that rule): the A/B of the pacer's context switches (`voluntary_ctxt_switches`) was not run.

### Not run

- The parser bypass and its planned assembler (see above): no code, no test, no fuzzer.
- A same-session live A/B against the previous build (`VmRSS`, underruns, latency); any live run with the `100 us` cap:
  the `RtpClock` effect rests on the trace model above.
- The A/B of `voluntary_ctxt_switches` for the conditional notify (the waiver above).
- A lasting step of the network delay, live or injected (`netem`); slots over `40 s`, a soak; `120` or `500 ms`; `udp` or
  `auto`; an external viewer and glass-to-glass latency.

## Wi-Fi defaults for `rtsp://`: `tcp` transport and an automatic `150 ms` jitter buffer, Tier 1 (branch `feat/rtsp-wifi-defaults`, 2026-12-01)

The cameras are on Wi-Fi and `./scripts/run.sh` is usually started without extra options.

- `--rtsp-transport` defaults to `tcp` (was `auto`). `auto` (UDP, then TCP), `tcp` and `udp` stay as explicit values.
- With at least one `rtsp://` source and no `--rtsp-jitter-ms` / `rtsp_jitter_ms` in either layer,
  `CliOptions::parse()` sets `150 ms` and logs one `config:` warning (stderr), only after `validate()` succeeds. Without
  an `rtsp://` source the value stays `0`, with no warning. An explicit `0..500`, `0` included, is used as given
  (`Config::rtsp_jitter_set`), with no warning.
- Only configuration defaults and that startup warning changed: no change in the RT path, the threads, the network or
  the decoder code. The `NetRtspSource` constructor still defaults to `0 ms`; its transport default is now `tcp`, like
  the other transport defaults.
- Tier 1, not 2, with more than `5` files: a mechanical change of defaults with its tests and docs.

### Tests, gate and Layer A

- `config`: no source value (V4L2, `http://`, one and two `rtsp://`, mixed, INI sources, CLI sources replacing the
  INI's), an explicit `0` from either layer, explicit values without a warning, no warning for a rejected
  configuration. `source_channel`: the endpoint default is `tcp`; the forwarding test includes `auto`.
- Full gate on A76: `76` unit suites / `11,333` checks and `12` TSan suites / `6,321` checks, `0` failed; clang-tidy
  `0` findings; `rules-lint: PASS (263 files)`.
- Layer A: pool `3` is `cmp`-identical to `reference/ref_evening.csv` (SHA-256
  `6bbc3d74bccfadb2be64fe7edcc00441cc07eef7282a754fc379983d11b3f24e`).

### Not run

- No live run: `tcp` and `150 ms` were run live in the `rtsp://` entries above (transport A/B, jitter buffer, pacer
  tuning), and this change only makes them the defaults. Their limits still hold: the pacer tuning ABAB was taken before
  its `100 us` rise cap, and `udp` or `auto` with the buffer on has not been run live, although an explicit `udp` or
  `auto` now gets the buffer too unless it is turned off. The transport A/B's own decision, by its preset criteria, was
  to keep that board's local config at `auto`; the `tcp` default is a new choice for Wi-Fi cameras, not a new
  measurement.
- Layer A pool `1`.

## `BUILD_ON_A76=auto` default and `light-ai-fanout` SHA-256 check, Tier 1 (branch `feat/build-a76-auto`, 2026-12-01)

- `scripts/a76_env.sh` (sourced, functions only) resolves `BUILD_ON_A76` for `build.sh`, `test.sh` and `tidy_run.sh`,
  each with `|| exit $?` (`tidy_run.sh` has no `set -e`). `auto`, the new default (was `0`): `1` when
  `a76_slot.sh --check` passes, else `0` with the reason on one line. `1` stays strict, `0` runs no check, any other
  value exits `2`. `a76_slot.sh` changes only in its header comment: without `BUILD_ON_A76=1` in the environment it
  still runs a command unpinned, so a manual `cmake --build` over a cached launcher stays off cores `4-7`.
- `auto` checks neither `isolcpus` nor the board model: on any machine where the preflight passes, `test.sh` now pins
  to CPUs `4-7` with at most 4 jobs; `BUILD_ON_A76=0` turns that off.
- `build.sh` compares the SHA-256 of `build/ts_fanout/light-ai-fanout` with `/usr/local/bin/light-ai-fanout`, when the
  latter exists. A report only: it installs nothing and never fails the build.
- Tier 1, not 2, with more than `5` files: only build scripts, `.claude/` and docs; no C++ or test change.

### Checks

- `bash -n` on each `scripts/*.sh`, one file at a time. `BUILD_ON_A76=bogus`: `rc=2` and the message on `stderr` from
  `build.sh`, `test.sh` and `tidy_run.sh`.
- The helper with stub check functions, under `set -e` and `set +e`: unset, empty and `auto` give `1` or the one-line
  fallback to `0` (a two-line reason joined); a failed strict `1` returns `1`; `0` does not call the check.
- The real scripts with an exported `pgrep` shell function that fails the preflight (no `light_ai` started): `1` exits
  `1` in all three; `build.sh` with `BUILD_ON_A76` unset and `SKIP_TESTS=1 SKIP_TIDY=1` fell back to `0` (`-j8`),
  cleared `CMAKE_RULE_LAUNCH_COMPILE`, `rc=0`. The same narrowed run with `BUILD_ON_A76=0`: the same, `rc=0`.
- The SHA-256 block, taken from `build.sh` and run under `set -e` with the installed path replaced: a different file,
  an unreadable one and a failing `sha256sum` warn, an absent one prints nothing; all `rc=0`. In the real builds the
  installed relay was up to date.
- Full gate, `./scripts/build.sh` with no `BUILD_ON_A76` and no `SKIP_*`: `auto -> 1` (`-j4`), `a76_slot.sh` back in
  both `CMakeCache.txt` files, `11,333` unit checks and `6,321` TSan checks, `0` failed; tidy `0` findings
  (`278` cache hits, `0` runs); `rules-lint: PASS (263 files)`. The C++ objects were current: the build only relinked.
  `a76_slot.sh` run by hand pinned a command to CPU `4` with `BUILD_ON_A76=1` and to no core without it.

### Not run

- A live run, including a build while `light_ai` or `light_ai.service` is active (the failed preflight is simulated).
- Layer A / B and a live ABAB: no C++ change.
- A from-scratch compile or an uncached tidy run on the A76 slots.

## Re-ID decision log `--reid-log` and `person_jitter` in the build, Tier 2 (branch `feat/reid-diag-log`, 2026-12-01)

Diagnostics ahead of tracker and multi-prototype Re-ID work; recognition behaviour is unchanged.

- `--reid-log <path>` (INI `reid_log`): one CSV for all sources, one line per Re-ID result the pipeline thread drains:
  `frame,ts_us,src,local_id,gen,global_id,best_gid,best_sim,second_sim,cur_sim,decision,crop_w,crop_h`.
  `frame` is the per-source frame index of the crop, `ts_us` its capture time, `crop_w` x `crop_h` the crop in detector
  tensor pixels, `-2.0000` a similarity with no candidate. `decision`: `invalid`, `dead_local`, `bound_keep`,
  `bound_pending`, `bound_switch`, `unbound_match`, `unbound_ambiguous`, `unbound_new`, `unbound_full`.
  Rejected (exit `2`) when the Re-ID model is disabled. Off: `apply_result()` gets a null record.
- `core/` fills a POD `ReidDecision`; `AnalyticsStage` streams it into an `std::ofstream` (no temporary strings, no
  per-line flush). `best_gid` is read right after the gallery search, before an eviction can reuse that slot.
- `unbound_full` is unreachable today: every active gallery slot holds its own live local track, and `4` sources x `16`
  tracks equal the `64` slots. It has a name check and a `static_assert` on that capacity relation, no behaviour test.
- `build/person_jitter` is a CMake target; it and `light_ai` share the `OBJECT` library `light_ai_tracker`.
- Checks: `76` unit suites / `11,388` checks and `12` TSan suites / `6,322` checks.
- Full gate on A76 `rc=0`, `0` failed checks, tidy `0` findings; `build/person_jitter` on `reference/ref_evening.csv`
  exits `0`. Layer A (`pool 3`) is `cmp`-identical to the reference, without `--reid-log` and with it
  (`EXTRA="--reid-log ..."`); the latter wrote a header and `21` rows of `13` fields (`bound_keep` `13`,
  `unbound_match` `4`, `unbound_new` `2`, `bound_pending` `1`, `bound_switch` `1`).
- Not run: live camera runs, Layer A with `--pool 1`.

## Multi-prototype Re-ID, `cannot-link`, clone merge and a crop quality gate, Tier 1 (branch `feat/reid-multiprototype-and-merge`, 2026-12-01)

Four failures seen on the 2-camera `dev` and `hold-out` clips (2 real people each, 7 `global_id`, up to `34.5 %`
lock-in and `18.4 %` `unbound_ambiguous`). Single-threaded `core/` logic; the mechanics are in
[architecture.md](architecture.md).

- Crop quality gate: at least `40x112` tensor pixels, height / width `1.0..4.5` (small and sliver crops, such as
  `26x40` or `30x246`, produced `43 %` of the extra ids and `23`-`26` gallery contaminations on those clips).
- Per-camera prototypes (`4` per id, `2` per camera) replace the single EMA vector (a `-0.137` drop on
  `multi_cam_gid` with it).
- `cannot-link` mask and clone merge: a 10th decision, `bound_merge`, in `--reid-log` (`global_id` is the surviving
  id, `best_gid` stays the best of the whole search, which may be the clone). `kSwitchMargin` `0.10` -> `0.07`.
- Lower threshold and margin for the first match from a camera without a prototype of that id.
- `sizeof(GlobalTrackTable)` = `538,376 B`, `sizeof(Pipeline)` = `2,852,440 B` (bound `4 MiB`).
- Tests: the two `select_crops()` priority fixtures moved by `2 px` (odd tensor edges even-aligned to a `38 px` wide
  crop, below the gate); the clipped fixtures of the gating test now pass the quality gate, so that the edge and
  height-prior filters are still what refuses them.
- Checks: `76` unit suites / `11,448` checks and `12` TSan suites / `6,322` checks.
- The clip figures above are the motivation, not a result: the new gallery has not been replayed on those clips.

## `BoxFilter` size profile for `kTrackBoxParams` and a current-similarity guard on clone merge, Tier 1 (branch `fix/box-filter-size-split`, 2026-12-01)

- Size profile: in an offline analysis of the 2-camera clips, the breathing of `w, h` made `67`-`81 %` of the jitter
  of a standing person. `BoxFilterParams` got optional `size_*` fields for `w, h`; an unset one falls back to the
  position field, so `kRawBoxParams` (`BoxSmoother`) filters as before. `kTrackBoxParams`: `0.6 Hz`, `beta 0.01`,
  speed cutoff `1.0 Hz`, dead zone `max(2.5 px, 2 %)`; the `cx, cy` values are unchanged. The same analysis gave
  `17`-`42 %` less still jitter on all `5` clips with no added centre lag. Neither clip figure was re-measured on
  this branch.
- Clone merge guard: `try_merge_clone()` ran before `try_switch_bound()` without looking at the current similarity,
  so a tracker ID switch could end in `bound_merge`, which copied person B's prototypes into person A's id and removed
  B's. It now needs `cur_sim >= thr - 0.05` (`kCurWeakDelta`, shared with the switch path); a weaker binding goes to
  `bound_switch`.
- Tests: two `bound_merge` fixtures used an orthogonal current feature and now keep a live current similarity; new
  cases cover the size profile and the switch of a weak binding.
- Checks: `76` unit suites / `11,462` checks and `12` TSan suites / `6,322` checks.
- Not run: live camera runs; the 2-camera clips have not been replayed with either change.

## Re-ID input DMA sync and stable `--pool 3` + Re-ID on `rknpu v0.9.8`, Tier 2 (branch `fix/reid-input-sync-and-pool3-core2`, 2026-12-01)

Both bugs come from field tests on the RK3588 board; neither was reproduced again on this branch.

- Re-ID input: after the `FP16 -> UINT8` switch (`pass_through = 0`) `prepare_input_attr()` updated `size` but left
  `size_with_stride` at the `FP16` value (`196608` instead of `98304`, the size of each input slot). `ReidWorker` also
  synced only the output, not the cacheable `system-dma32` input slot that RGA writes by DMA. Field symptom on a
  healthy model (`osnet_x1_0_msmt17_bnneck_fused.rknn`, no BN nodes, `cos(RKNN, ONNX) > 0.99`): the first run of a slot
  gave a normal vector, from the second run of the same slot the embeddings collapsed to `0.96`-`0.988`. Fix: set
  `size_with_stride`, and call `RknnEngine::sync_input_from_device()` (`dma::DmaSync` read bracket +
  `dma::cache_drop`) before each Re-ID run. The two changes were not measured separately.
- Kernel Oops: on `rknpu v0.9.8`, two or more concurrent `rknpu_submit_ioctl()` calls on one NPU core ended in
  `rknpu_job_next.part.0+0x84` (NULL write into `todo_list`). Reached by `--pool 3` plus the Re-ID context on
  `RKNN_NPU_CORE_AUTO`, and by `--pool 0/1` with `--core 0` (`AUTO`, the default) or `7`. Fix: Re-ID takes a fixed core
  (`reid_cfg::choose_reid_core_mask`: core 0 for pool 1 with `--core 4`, else core 2). Where a YOLO engine can use
  core 2 (`--pool 3`; pool 1 with `--core 0` / `7`), `InferencePool::shared_reid_mutex()` (a `PiMutex`) is held around
  both `rknn_run()` calls only; `infer_ms` includes the wait. With `--pool 3`, cores 0 and 1 never take it.
- The `reid worker` thread moved from the A76 to the A55 cluster (`pin_current_thread_to_little_cores`,
  `SCHED_OTHER`). Rationale, not a measurement: its CPU work is only ioctls and a 512-D L2 norm (estimate
  `< 0.05 ms`), so it need not compete with `pipeline main` (prio 80) and the NPU workers (prio 70);
  `PTHREAD_PRIO_INHERIT` raises it to prio 70 while an NPU worker waits for core 2.
- Rule 9 primary sources: the [dma-buf CPU access contract](https://docs.kernel.org/driver-api/dma-buf.html) (and the
  rationale in `include/media/dma_sync.hpp`),
  [sched_setaffinity(2)](https://man7.org/linux/man-pages/man2/sched_setaffinity.2.html),
  [sched(7)](https://man7.org/linux/man-pages/man7/sched.7.html),
  [rockchip-linux/kernel#329](https://github.com/rockchip-linux/kernel/issues/329) plus the Oops reproduced on this
  board.
- Known anti-patterns we avoid: `RKNN_NPU_CORE_AUTO` next to per-core contexts; a lock wider than `rknn_run()`; a
  lock without priority inheritance between an RT and a `SCHED_OTHER` thread.
- Checks: `76` unit suites / `11,481` checks and `12` TSan suites / `6,329` checks.
- Waivers (granted by the user): no Tier 2 fuzzer (no new parser or complex state machine: a `PiMutex` around `run()`,
  an SDK-free mask choice and the reuse of `dma::DmaSync` / `cache_drop`); the gate and the replay run from the main
  session, without `board-check`, `state.json` or `ledger.json`; no live camera runs.
- Not run: live camera runs, so the Oops fix, the embedding fix, the FPS cost of the lock (expected `< 0.2 %`) and the
  A55 move (no ablation) are not measured on this branch; the Tier 2 fuzzer; Layer A with `--pool 1`.

## Hardware Re-ID smoke, switch margin, core-mask check & NPU checklist, Tier 1 (branch `fix/reid-guardrails-and-smoke`, 2026-12-01)

- `tools/reid_smoke.cpp` (`build/reid_smoke`, `-Werror`): a 5-second on-board check of the Re-ID input path. Two synthetic
  `640x640` RGB888 frames with different top / bottom halves are cropped by `RgaResizer::crop_resize` into the same input
  slot 0 in the order `A1 -> B1 -> A2 -> B2`, with `sync_input_from_device()`, `bind_input_slot()`, `run()` and
  `sync_output()` around each run. PASS needs `sim(A1,A2)` and `sim(B1,B2)` `> 0.99`, `sim(A1,B1)` and `sim(A2,B2)` `< 0.70`,
  finite elements and a pre-normalization norm `> 1e-3`. It is meant to catch a stale CPU cache on the slot, `NaN` / `Inf` and a wrong
  `in_attr_.size_with_stride` (no negative control run with the sync removed on this branch). The four shared TUs (`rknn_engine`, `rga_resizer`, `status`, `geometry`) moved to the
  `light_ai_npu_io` `OBJECT` library: one `compile_commands.json` entry each. The vendor `librga` prints its own
  `rga_api version` banner to stdout on load, so stdout holds that line plus the one result line.
- `GlobalTrackTable::try_switch_bound()`: a bound track switches identity only when the candidate clears
  `sim_thr_ + kSwitchExtra` (`0.07`), besides the existing weak-current and margin conditions. At `thr 0.47` / `0.48` it
  rejects the false `bound_switch` of `0.5329` seen on a close-up in the 2-camera run after PR #189 and keeps the
  correct switches of `0.5575..0.8416`.
- `make_reid_engine()` checks the `Status` of `set_core_mask()` and throws a startup error (was `static_cast<void>`).
- Hardware checklist (DMA cache coherence, NPU core budget, tensor attr sync) added to the `UB and hardware` item of
  `.claude/agents/commit-reviewer.md`; `CLAUDE.md` gets a `Hardware NPU / Re-ID gate` step (`reid_smoke`, a live
  `--pool 3` run of >= 60 s, `dmesg`); `.claude/settings.json` allows `./build/reid_smoke` and `dmesg *`.
- Checks: `76` unit suites / `11,488` checks (`11,481` + `7` of `check_bound_switch_extra_margin`) and `12` TSan suites /
  `6,329` checks, `0` failed; 2-pass `clang-tidy` `0` findings and `rules_lint` `0` findings (`263` files); `build.sh` rc 0.
  `./build/reid_smoke` (core `4`, `osnet_x1_0_msmt17_bnneck_fused.rknn`): `sim_aa = sim_bb = 1.0000`,
  `sim_ab1 = sim_ab2 = 0.1411`, `dim = 512`, PASS. Live `--pool 3`, 2 sources, `build/light_ai.ini`, `60 s` (rc `124`):
  `49.888 FPS`, `deadline_miss=0`, `0` error / warn lines; `dmesg` shows only the boot-time `RKNPU` init lines, no Oops /
  BUG / `Unable to handle`.
- Not run: a live run with people in view: `[perf] reid crops=0` for the whole run, so the Re-ID path (and the new switch
  margin) was not exercised live; the new margin is covered by the unit test only. No A/B measurement of the margin, no
  Tier 2 fuzzer (a one-constant change plus a test tool).

## DMA/fd audit hardening (output stride, fence retry, RGA2 dma32, SDK error checks), Tier 2 (branch `fix/dma-fd-audit-hardening`, 2026-12-01)

- `RknnEngine` output stride & `sync_output`: `prepare_output_attr()` updates `attr.size_with_stride = need` whenever
  `attr.size` is updated (`to_fp16` or `keep_native_outputs && attr.size < need`) and enforces
  `attr.size_with_stride >= attr.size`. `RknnEngine::sync_output()` returns `[[nodiscard]] Status` (validating `ctx_`,
  slot bounds, and `rknn_mem_sync()` return code). Updated all call sites: `YoloDecode::operator()` returns `bool`
  (clears `out`, rate-limits warning, returns `false` on `!sync_st.ok()`, propagating to `out.npu_ok` in
  `InferencePool::run_job()`), `ReidWorker::EngineRunner` skips `extract_embedding` and logs rate-limited warnings on
  sync error, and `tools/reid_smoke.cpp` returns the failure string. Deliberately did not add
  `sync_input_from_device()` to the hot INT8 YOLO path so 50 FPS inference incurs no extra DMA/cache overhead without
  proven need.
- `GpuBoxDrawer::sync_cpu()`: bounded Mali fence wait adds one 250 ms retry (`kFenceRetryNs`, `flags = 0`) strictly on
  `EGL_TIMEOUT_EXPIRED_KHR` (never on `EGL_FALSE`), capping total wait at 350 ms without `EGL_FOREVER_KHR` or
  `glFinish()`. Logs a slow-fence warning if the retry succeeds; destroys the sync object on every path.
- `RkmppDrmPool` + `FrameComposer` RGA2 `dma32` gate: `RkmppDrmPool::alloc()` accepts optional `bool dma32 = false`
  (`MPP_BUFFER_TYPE_DRM | MPP_BUFFER_FLAGS_DMA32` when defined) and tracks `is_dma32()` (reset in `release_all()`).
  `FrameComposer` requests `dma32 = true` for `canvas_` (with warning + default-pool fallback), propagates `tn.dma32`
  from `OverlaySink::render_and_publish()` through `NetEncoder::publish()` to `FrameComposer::compose_tile()`, and
  refuses `IM_SCHEDULER_RGA2_CORE0` (logging `log_.error()` and returning `Errc::Failed`) unless both `tensor_dma32`
  and `canvas_.is_dma32()` are true.
- `MppDecoder`: checks `mpp_frame_init()` in `init_out_frame()` (releasing `buf` and failing cleanly on error) and
  checks `mpi_->enqueue()` in `retrieve_output()` (still calls `drop_packet()`, resets `fd = -1`, warns, returns
  `Errc::Failed`) and `apply_info_change()` (warns, calls `reset_and_strip()` + `drop_packet()`, returns `Errc::Failed`).
- Rate-limited NPU SDK error logging: `InferencePool` tracks a per-worker error counter and logs `bind_input_slot` and
  `rknn_run` `Status` (including SDK rc) on `1` and every `64`th failure; `ReidWorker::EngineRunner` logs `bind_input_slot`,
  `rknn_run`, and `sync_output` failures with the same rate limit.
- Rule 9 primary sources:
  - Khronos [`EGL_KHR_fence_sync`](https://registry.khronos.org/EGL/extensions/KHR/EGL_KHR_fence_sync.txt) specification
    (`EGL_TIMEOUT_EXPIRED_KHR`, `EGL_CONDITION_SATISFIED_KHR`, `EGL_SYNC_FLUSH_COMMANDS_BIT_KHR`) + local `/usr/include/EGL/eglext.h`.
  - `HermanChen/mpp` [`inc/mpp_buffer.h`](https://github.com/HermanChen/mpp/blob/develop/inc/mpp_buffer.h)
    (`MPP_BUFFER_FLAGS_DMA32 = 0x00200000`, `ROCKCHIP_BO_DMA32 << 16`) + local `/usr/local/include/rockchip/mpp_buffer.h`.
  - Rockchip [`airockchip/librga`](https://github.com/airockchip/librga) RGA2 MMU `< 4 GiB` physical address limit.
- Known anti-patterns we avoid: `EGL_FOREVER_KHR` or `glFinish()` in the RT overlay path; routing non-DMA32 (`>= 4 GiB`)
  buffers into `IM_SCHEDULER_RGA2_CORE0`; silently ignoring `rknn_mem_sync`, `rknn_run`, `bind_input_slot`,
  `mpp_frame_init`, or `mpi_->enqueue` errors; adding `sync_input_from_device` to the hot INT8 YOLO path without proven need.
- Checks: `76` unit suites / `11,499` checks (`11,488` + `11` of `decode_and_sdk_errors` in `test_inference_pool`) and
  `12` TSan suites / `6,329` checks, `0` failed; 2-pass `clang-tidy` `0` findings and `rules_lint` `0` findings
  (`263` files); `./scripts/build.sh` rc `0`.
  `./build/reid_smoke --core 4` (`osnet_x1_0_msmt17_bnneck_fused.rknn`): `dim=512`, `norm_a=18.0604`, `norm_b=23.6485`,
  `sim_aa=1.0000`, `sim_bb=1.0000`, `sim_ab1=0.1411`, `sim_ab2=0.1411`, PASS (rc `0`).
  Live `--pool 3` + Re-ID smoke on `build/light_ai.ini`, `60 s` (rc `124`): `s0` USB live (`1176` frames in `59.333 s`
  -> `19.820 FPS`, `dec=1.6 ms`, `rga=1.1 ms`, `infer=25.2 ms`, `post=0.2 ms`, steady-state `deadline_miss=0`,
  `minflt=0`, `majflt=0`, DMA32 canvas + Mali KHR fence attached with `0` non-RTSP warn/err lines; `s1` RTSP camera was
  offline during this run, no viewer connected, `reid crops=0`); `dmesg -T` shows only boot-time `RKNPU` init lines,
  `0` new runtime kernel errors / Oops / BUG / `Unable to handle`.
- Not run: Tier 2 fuzzer (explicitly waived by project owner — no new untrusted network/file parsers); Layer A replay;
  host unit tests for SDK-dependent `FrameComposer` / `RkmppDrmPool` (not compiled into host-only `tests/CMakeLists.txt`);
  live 2-source 50 FPS + connected viewer + person-in-view Re-ID exercise (`s1` RTSP offline and empty scene);
  hardware fault-injection for `EGL_TIMEOUT_EXPIRED_KHR` and `RGA2 >= 4 GiB`.

## clang-tidy custom-no-cpp-record rule and header-only types, Tier 2 (branch `refactor/tidy-no-cpp-record`, 2026-12-02)

- Gate rule `custom-no-cpp-record` added to `scripts/tidy_rules.yaml` (`cxxRecordDecl(isDefinition(), unless(isImplicit()),
  unless(isLambda()), unless(isTemplateInstantiation()), isExpansionInFileMatching("/src/.*[.]cpp$"))`): forbids
  `class`/`struct`/`union` definitions in `src/**/*.cpp` (anonymous namespace or otherwise) while keeping `.hpp` headers,
  `tests/*.cpp`, and explicit template instantiations exempt.
- Self-test coverage added in `tests/tidy_probe/src/cpp_record.cpp` (8 hits: anonymous `class`/`struct`, global `struct`,
  named-namespace `class`, `union`, `Outer` + out-of-line `Outer::Inner`, function-local `struct`; near-misses: forward
  decl, lambda, `enum class`, `using`, explicit template instantiation `PodList<int, 4>`), `tests/tidy_probe/tests/harness.cpp`
  (`HarnessFixture` proving `tests/*.cpp` exemption), `tests/tidy_probe/expected_rules.txt` (98 total hits), and
  `scripts/tidy_run.sh` (`PROBE_TUS` + header docs).
- Relocated all 20 existing `class`/`struct` definitions out of 14 `src/**/*.cpp` files into `include/` headers with
  header-layout discipline (methods before a fresh visibility label for data) and zero behavioral change:
  - `Pipeline::FrameRelease` -> `include/app/pipeline.hpp`;
  - `CfgFileCtx` -> `include/config/config_file.hpp` (no `<ini.h>` in header);
  - `OptionRegistry::LevelMap` -> `include/config/option_registry.hpp`;
  - `TrackCand`, `CandEval` -> `include/core/callout.hpp` (SDK-free `core-include`);
  - `ReidSimMatch`, `CropBounds`, `CropCand` -> `include/core/global_track.hpp` (SDK-free `core-include`);
  - `InkBox` -> `include/core/idle_plate.hpp` (SDK-free `core-include`);
  - `AvDictGuard` -> new `include/net/av_dict_guard.hpp` (keeps `include/net/h264_encoder.hpp` FFmpeg-free);
  - `template <typename Mutex> class TcpReg` -> new `include/net/tcp_reg.hpp` (unifies `src/net/mux_session.cpp` `std::mutex`
    and `src/net/net_preview.cpp` `PiMutex` guards without pulling `PiMutex` into `mux_session.cpp`);
  - `NutSessionGuard` -> new `include/net/net_preview_detail.hpp` (keeps `include/net/net_preview.hpp` FFmpeg-free);
  - `RknnEngine::RknnCtxGuard` -> `include/npu/rknn_engine.hpp`;
  - `BufferedSocket::AddrList` -> `include/platform/buffered_socket.hpp`;
  - `GpuBoxDrawer::EglUnbind`, `QuadTarget` -> `include/render/gpu_box_drawer.hpp`;
  - `OverlaySink::CanvasOverlayCtx` -> `include/render/overlay_sink.hpp`;
  - `NetMjpegSource::PollWait`, `NetMjpegSource::PartDeadline` -> `include/source/net_mjpeg_source.hpp` (declarations in
    header, method bodies out-of-line in `src/source/net_mjpeg_source.cpp`).
- Docs updated: `CONTRIBUTING.md` (new `custom-no-cpp-record` Coding Rule + `rules_lint.sh` file count `263 -> 266`) and
  `CLAUDE.md` (Project rules).
- Rule 9: N/A (pure type-placement refactor + AST matcher, no new OS/driver/scheduler calls).
- Waivers (granted by the user): Tier 2 fuzzer (no new untrusted network/file parsers).
- Checks: `./scripts/build.sh` rc `0` (`BUILD_ON_A76=1`); `76` unit suites / `11,499` checks and `12` TSan suites /
  `6,329` checks, `0` failed; `tidy self-test: rules PASS (98 hits)`, `verify-config PASS`, `lint PASS (35 findings)`;
  `rules-lint: PASS (266 files, 0 findings, 7 allowed)`; 2-pass `clang-tidy` `0` findings (`main` + `rules`).
  `./build/reid_smoke --core 4` (`osnet_x1_0_msmt17_bnneck_fused.rknn`): `dim=512`, `norm_a=18.0604`, `norm_b=23.6485`,
  `sim_aa=1.0000`, `sim_bb=1.0000`, `sim_ab1=0.1411`, `sim_ab2=0.1411`, PASS (rc `0`).
  Live `--pool 3` + Re-ID smoke on `build/light_ai.ini`, `60 s` (rc `124`): both `s0` (USB) and `s1` (RTSP) live,
  `2863` frames in `57.410 s` -> `49.870 FPS` (`dec=0.6 ms`, `rga=0.9 ms`, `infer=26.0 ms`, `post=0.2 ms`, `enc=0.0 ms`,
  `deadline_miss=0`, `minflt=0`, `majflt=0`, live Re-ID `crops=1..5`, `drops=0`, `ms_max=13.8..27.1`, `0` warn/err lines);
  `dmesg -T` shows only boot-time `RKNPU` init lines, `0` new runtime kernel errors / Oops / BUG / `Unable to handle`.
- Not run: Layer A replay (`tools/ref_replay.sh`); 2-cam live with an active connected viewer (`enc=0.0` during smoke).

## Re-ID 2-hit UnboundNew confirmation & 5-frame retry backoff, Tier 1 (branch `fix/reid-new-confirm-hits`, 2026-12-02)

- Two-hit new-ID confirmation (`reid_cfg::kNewConfirmHits = 2`, `ReidDecisionKind::UnboundPending` / `"unbound_pending"`):
  `GlobalTrackTable::apply_unbound_result()` now requires two consecutive unmatched crops before calling `alloc_global_slot()`
  and emitting `UnboundNew`. On the 1st unmatched crop it increments `LiveLocal::pending_new_hits` (packed into existing
  padding right after `pending_switch_merge`, preserving `sizeof(LiveLocal) == 36` and `sizeof(GlobalTrackTable) == 538,376 B`),
  leaves `global_slot = -1` and `tracks_` untouched, and emits `UnboundPending` (`global_id == 0`). `pending_new_hits` resets
  on `UnboundAmbiguous`, `UnboundMatch`, `UnboundFull`, and `UnboundNew`.
- 5-frame retry backoff fix: `GlobalTrackTable::try_pick_crop()` now computes `retry_shift = clamp(unbound_attempts - 1, 0, 2)`
  so retries after `mark_dispatched()` progress `5 -> 10 -> 15` frames instead of `10 -> 15 -> 15`, and stays at `5` frames
  (`kUnboundRetryFrames`) while `pending_new_hits > 0`.
- Tests (`tests/test_global_track.cpp`): added `apply_new`/`decide_new`/`show_new` helpers (keeping `show_on` single-call for
  match assertions), updated `check_saturation`, `check_decision_new_and_rejects`, `check_cross_cam_threshold`, and
  `check_decision_names`, and added `check_new_id_confirm_two_hits`, `check_pending_aborted_by_match`,
  `check_pending_reset_on_ambiguous`, and `check_unbound_retry_backoff`.
- Docs synced: `docs/architecture.md` (`GlobalTrackTable` entry), `README.md`, `CLAUDE.md`, `CONTRIBUTING.md`, `docs/development.md`.
- Checks: `./scripts/build.sh` rc `0`; `76` unit suites / `11,535` checks (`11,499` + `36`) and `12` TSan suites / `6,329` checks,
  `0` failed; 2-pass `clang-tidy` `0` findings (`main` + `rules`); `rules_lint` `266` files `0` findings.
- Not run: `./build/reid_smoke`, live `--pool 3` >= 60 s, `tools/ref_replay.sh` — pure `core/` logic change, NPU/DMA/RTSP untouched.
