# `misc/` — Untracked Local Artifacts

This directory holds local binary artifacts (RKNN models, Python wheels, reference clips) that [`.gitignore`](../.gitignore) excludes from Git. Tracked here: this `README.md` and 11 historical measurement CSV logs (`git ls-files misc/`).

For model conversion/licensing details, see [`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md).

## Contents

- `rknn_toolkit_lite2-2.5.0-cp39-cp39-manylinux_2_17_aarch64.manylinux2014_aarch64.whl`  
  Offline Python wheel for `rknn-toolkit-lite2==2.5.0` (`aarch64`, `cp39`), downloaded and SHA-256 verified by [`scripts/install_rknn.sh`](../scripts/install_rknn.sh).
- `ref_evening.mjpeg`  
  Reference 1,063-frame MJPEG test clip used by Layer A regression checks ([`tests/data/README`](../tests/data/README)).

## Models (Located in `misc/`)

All `.rknn` model files live in `misc/` (never in the `light_ai/` root):

- `yolov5s_relu.rknn` — FP16 baseline model (M2.1 accuracy reference for A/B checks).
- `yolov5s_relu_int8.rknn` — Initial KLD INT8 build (2026-10-24; superseded by `v2`).
- `yolov5s_relu_int8_v2.rknn` — Validated INT8 build (2026-10-26, `dataset_mix`).
- `yolov5s_relu_int8_mmse.rknn` — Early MMSE INT8 build (`dataset_mix`; superseded by `v5`).
- `yolov5s_relu_int8_v3.rknn` — MMSE INT8 calibrated on 60 daytime frames (`1/255` canonical input scale, M2.4).
- `yolov5s_relu_int8_v4.rknn` — MMSE INT8 calibrated on 960p daytime frames (`dataset_day3`).
- `yolov5s_relu_int8_mmse_v5.rknn` — **Active default detector model** since 2026-11-01 (MMSE INT8 calibrated on 30 night + 20 day frames). Configured as the default `--model` value in [`include/config/config.hpp`](../include/config/config.hpp); see [Run & CLI Reference](../README.md#run--cli-reference).
- `osnet_x1_0_imagenet.rknn` — **Recommended cross-camera Re-ID model** (`3,162,950` B, `128×256` RGB888 input, `~6.1 ms/crop` NPU). Validated with `--reid-model ./misc/osnet_x1_0_imagenet.rknn --reid-thr 0.62` (same-person cosine `0.659..0.688` vs. cross-person `0.491..0.543`).
- `vocos_mel24k_t1_fp16_rk3588.rknn` — Vocos FP16 vocoder (`27,681,523` B, one mel frame per call, MIT) for the NPU load and speed check only, not for speech. See [`docs/vocos_model.md`](../docs/vocos_model.md).
- `osnet_x0_25_market.rknn` — Experimental INT8 OSNet (`959,386` B); quantization compresses cosine similarity to `0.896..0.933` across distinct people (comparison/debug only).
- `kws_aurora_avi_v3_mel80_t120_fp16_rk3588.rknn` — Wake word "Avrora" / "Avi", version 3 (`402,215` B, input `[1, 120, 80]` log-mel from `MelFrontend`, output `[1, 1]` probability). Run with `--kws-threshold 0.9`. SHA-256 `e3e46c6d882f05b61fa7c1d2d5d9d28f19e3576dca311d404fbafda81601bfe7`. NPU run on `CORE_2` PASS (2026-12-25, `p99` 0.66 ms). [Model](https://drive.google.com/file/d/1qZOSGmFTfglZTw51kz_uSKIwRXyp7pSk), [report](https://drive.google.com/file/d/15dgtrbLcj0TBTFWUz6SiZHmvuqVRWeRV) (owner access).
