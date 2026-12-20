# `light_ai` -- Zero-Copy Video Analytics & Aurora Bio-AI on RK3588

> Part of **[`light`](../README.md)** -- 3-tier autonomous local-first Smart Home system (*"Butler"*): [`light_sensor`](../light_sensor/README.md) (Tier 1 MCU) -> [`light_control`](../light_control/README.md) (Tier 2 OpenWrt Router Hub) <-> **Tier 3 (RK3588 Edge AI Coordinator)**.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: RK3588](https://img.shields.io/badge/Platform-RK3588%20(aarch64)-green.svg)](docs/development.md#prerequisites)
[![Standard: C++17](https://img.shields.io/badge/C%2B%2B-17-orange.svg)](CMakeLists.txt)
[![Status: docs/state.md](https://img.shields.io/badge/Status-docs%2Fstate.md-brightgreen.svg)](docs/state.md)

Zero-copy hardware-accelerated object detection, Kalman tracking, multi-camera H.264 streaming, and the **Aurora Bio-AI** biophysically grounded nervous-system runtime (`BioCore` CPU NEON FP64 + Mali G610 OpenCL 3.0, `.bion` genome format, and `light-ai-telemetry` HTTP/SSE service) for Rockchip RK3588 (`V4L2` / HTTP MJPEG / RTSP H.264 -> `MPP` decode -> `RGA3` letterbox & rotation -> `RKNN` NPU -> `Mali G610` EGL/GLES box, EN/RU callout & trail overlay -> `MPP` H.264 / MPEG-TS). Built in C++17 with no GStreamer, no OpenCV, no CPU pixel copies, and no virtual dispatch on the frame path.

[Live Captures](#live-captures) | [Quickstart](#quickstart) | [Aurora Bio-AI & Targets](#aurora-bio-ai--targets) | [Architecture](#architecture) | [Performance](#measured-performance) | [CLI](#run--cli-reference) | [Docs](#documentation--licenses)

## Live Captures

Sample output frames captured directly from the encoded H.264 preview stream on the RK3588 board (`yolov5s_relu_int8_mmse_v5.rknn`, `GpuBoxDrawer` + Kalman `Tracker` + `TrailWindow`):

| Single Camera: Seated Person & Multi-Class (`640x480`) | Single Camera: Walking Detection & Trail (`640x480`) |
|---|---|
| ![Single camera person seated at desk facing away with red detection box, chair, and plant](docs/images/demo-single-walk.png) | ![Single camera person walking away with smooth green trail and chair box](docs/images/demo-single-trail.png) |
| **Multi-View `2x2`: `NO SIGNAL` Failover (`1280x960`)** | **Multi-View `2x2`: 3 Active Mixed-Aspect Streams (`1280x960`)** |
| ![Four-tile 2x2 grid showing NO SIGNAL failover on slot 0 and two active portrait person detections](docs/images/demo-grid-nosignal.png) | ![Four-tile 2x2 grid with three live cameras detecting people simultaneously](docs/images/demo-grid-multi.png) |

<details>
<summary><kbd>Expand</kbd> <strong>More captures: Dual Source 2x1 (1280x480)</strong></summary>

| Dual Source `2x1`: Live Tracking + `NO SIGNAL` (`1280x480`) | Dual Source `2x1`: V4L2 + Portrait HTTP MJPEG (`1280x480`) |
|---|---|
| ![Dual source showing NO SIGNAL idle plate on left slot and portrait live person tracking on right slot](docs/images/demo-dual-track.png) | ![Dual source side-by-side landscape USB camera and portrait HTTP MJPEG stream](docs/images/demo-dual-mixed.png) |

</details>

## Quickstart

**Target environment:** Rockchip RK3588 / RK3588S (`aarch64`, Debian 11 / `5.10.226-preempt`, `>= 4 GB` RAM; keep repo and builds on external NVMe / USB SSD to avoid internal eMMC wear). For full hardware, kernel `bootargs`, isolated LGPL-3.0 `ffmpeg-rockchip` (`/opt/light_ai/deps`), RKNPU2 `2.5.0`, Mali OpenCL 3.0, and `clang-tidy` venv setup, see [`docs/development.md#prerequisites`](docs/development.md#prerequisites).

**Models (not tracked in Git):** place `.rknn` weights in `misc/` (or pass `--model`):
- `misc/yolov5s_relu_int8_mmse_v5.rknn` *(required)*

Run from `light_ai/`:

```bash
# 1. Release build + host unit/TSan tests + 2-pass clang-tidy gate
./scripts/build.sh

# 2. Host unit + TSan tests standalone (no Rockchip/FFmpeg/EGL SDKs needed)
./scripts/test.sh

# 3. License, LGPL-3.0 FFmpeg, strict DT_RPATH & hygiene audit
./scripts/audit_licenses.sh

# 4. Live inference + H.264/MPEG-TS TCP pull preview on port 1234
sudo -n ./build/light_ai --device /dev/video20 --pool 3 --net --net-h264 --net-fps 0
```

Connect a viewer on the LAN:

```bash
ffplay -fflags nobuffer tcp://<board-ip>:1234
```

*(For simultaneous multi-viewer streaming on port `1236` via the on-demand A55 fan-out relay, see [`modules/ts_fanout/README.md`](modules/ts_fanout/README.md). For Windows `mpv` configuration and latency tuning, see [`docs/viewer.md`](docs/viewer.md).)*

## Aurora Bio-AI & Targets

`light_ai` combines the real-time RK3588 video pipeline with the **Aurora Bio-AI** stack: first-party MIT `BioCore` (`biocore_cpu` NEON FP64 + `biocore` Mali G610 OpenCL 3.0 with double-double ion-conservation arithmetic), versioned `.bion` genome containers, lock-free shared-memory IPC, and an RFC 9112-hardened HTTP/SSE telemetry daemon. Current milestone progress and live verification numbers live in [`docs/state.md`](docs/state.md) and [`docs/roadmap.md`](docs/roadmap.md).

| Target | Build Path | Role |
|---|---|---|
| `light_ai` | `build/light_ai` | Main RK3588 zero-copy video analytics, RKNN inference, tracking & H.264/MPEG-TS pipeline |
| `light-ai-telemetry` | `build/light-ai-telemetry` | Standalone HTTP/SSE telemetry daemon reading lock-free shared-memory snapshots |
| `light-ai-fanout` | `build/ts_fanout/light-ai-fanout` | On-demand A55 MPEG-TS multi-viewer TCP fan-out relay (`:1234 -> :1236`) |
| `bion_inspect` | `build/bion_inspect` | `.bion` BioCore genome/checkpoint binary container inspector and validator |
| `ocl_precompile` | `build/ocl_precompile` | Atomic Mali G610 OpenCL 3.0 kernel precompiler for the on-disk program cache |
| `biocore_mali_bench` | `build/biocore_mali_bench` | Mali G610 OpenCL vs CPU NEON FP64 parity, ion-conservation & latency benchmark |
| `rga2_smoke` | `build/rga2_smoke` | On-board RGA2 DMA-BUF hardware smoke verifier |
| `person_jitter` | `build/person_jitter` | Offline person display-jitter and lag analyzer over `--box-log` CSV captures |

## Architecture

![light_ai architecture: main composes Pipeline (app/), which owns four stages -- Capture (source/, media/), Inference (npu/), Analytics (core/, render/) and the viewer-gated Output (render/, net/) -- over the platform folders (media/, sys/, config/) and the SDK-free core/](docs/images/architecture.svg)

One frame's path: V4L2, HTTP MJPEG, or RTSP H.264 -> `MppDecoder` (dma-buf YUV) -> `RgaResizer` letterbox into a pool tensor -> `InferencePool` (`RknnEngine` + `YoloDecode`) -> `BoxSmoother` + `Tracker` -> *(when a viewer is attached)* `OverlaySink` -> `FrameComposer` -> `H264Encoder` -> `PacketQueue` -> `MuxSession` (MPEG-TS over TCP pull or UDP).

### Output vs. Recognition State Machine

| Sources | No viewer attached | Viewer attached |
|---|---|---|
| **`>= 1` source live** | **Recognition runs** (capture, MPP decode, RKNN inference, Kalman tracking); **output sleeps completely** -- no GPU/CPU draw, no RGA compose, no `NO SIGNAL` tiles, no H.264 encode (`enc` = `0.0 ms`). | **Full pipeline:** live sources run draw/compose/encode; disconnected slots show the pre-rendered gray `NO SIGNAL` tile (`IdlePlate`: DejaVu label font, 21 px capitals, no outline). |
| **All sources absent** | **Recognition sleeps** (NPU workers parked on condition variables); **output sleeps** (`enc` = `0.0 ms`). | **Recognition sleeps** (workers parked); output serves the pre-rendered gray `NO SIGNAL` tile (`IdlePlate`). |

### Key Invariants

- **Zero-copy `dma-buf` pipeline:** Decoded YUV frames, RGA-letterboxed RGB888 NPU tensors, Mali G610 overlays, and H.264 NV12 encoder inputs stay in `dma-buf` memory. CPU reads occur only when `--dump-cal` or `--cal` dumps a calibration PPM (`DmaSync`).
- **Canonical stream canvases (`NetEncoder`):** `1` source -> the letterbox band of its startup geometry (`--src-rot` applied, automatic rotation not), cropped 1:1 from the NPU tensor, width 16-aligned (4:3 -> `640x480`, 16:9 -> `640x360`, 9:16 -> `368x640` only with an explicit `--src-rot`, e.g. `0`; a portrait source under automatic rotation -> `640x480`; offline at startup -> `640x480`); `2` sources -> `1280x480` (`2x1`); `3-4` sources -> `1280x960` (`2x2`, unused 4th cell stays gray). Multi-view sessions start on a gray canvas and hold frame `0` (IDR) until all configured tiles refresh or `200 ms` elapses (`SessionWarmup`).
- **Thread & CPU affinity (`Pipeline`):** `AsyncLogSink` runs on Cortex-A55 (`cpu 0-3`), `SourceProber` runs on a dedicated background thread spawned before `Pipeline::run()` pins RT threads to Cortex-A76 (`cpu 4-7`, `cpu_affinity.hpp`): `pipeline main` (`cpu 4`, `SCHED_FIFO 80`), NPU pool workers (`--pool 3`, `cpu 5-7`, `SCHED_FIFO 70`), and `StreamOutput` (`A76`, `SCHED_FIFO 60`), with `mlockall`/`mallopt` and automatic `SCHED_OTHER` fallback when unprivileged.

For the full module & header map, error model & exit codes, and verified RK3588 hardware/SDK constraints, see [`docs/architecture.md`](docs/architecture.md).

## Measured Performance

| Configuration | Resolution / Model | Steady Timing Breakdown (`ms`) | Throughput |
|---|---|---|---|
| Camera-bound baseline (M1) | `1920x1080` MJPEG, `mobilenet_v1` (`224x224`) | `cam 35.0-43.4`, `dec 2.4`, `rga 2.3`, `infer 2.0` | `~20-24 FPS` (evening); `30.0 FPS` @ `640x480` day |
| NPU-bound FP32/FP16 (M2.1) | `1280x720` MJPEG, `yolov5s_relu` (`640x640`) | `cam ~10`, `infer 46.9-47.7` | `~16.8 FPS` |
| Steady INT8 (`720p`) | `1280x720` MJPEG, `yolov5s_relu_int8` + viewer | `sum ~38` (CPU/GPU draw parity; GPU subpixel quality) | `~26 FPS` |
| **Current default (`960p` INT8)** | `1280x960` MJPEG, `yolov5s_relu_int8_mmse_v5` + H.264 viewer | `cam 14.4-18.2`, `dec 1.3-1.4`, `rga 1.1`, `infer 29.0-30.3`, `enc 1.0-1.4` (`DRM_PRIME`), `sum 49.5-50.2` | `~20.0 FPS` *(source-bound)* |
| Multi-view `2x1` (`--pool 3`) | `2` mixed sources, `1280x480` H.264 compose | `enc 0.9-1.3` | `~49.4-50 FPS` combined |
| Pure NPU (`tools/bench_npu`) | `yolov5s_relu_int8`, `performance` governors | `15.4 ms` (`3` cores), `18.1 ms` (`2` cores), `22.0 ms` (`1` core) | `~65 FPS` pure NPU ceiling |

For BioCore Mali G610 OpenCL vs CPU NEON FP64 benchmark results and latest test status, see [`docs/state.md`](docs/state.md).

## Run & CLI Reference

```bash
# Multi-camera (up to 4 sources) with RGA rotation and Russian callouts
sudo -n ./build/light_ai \
    --device /dev/video20 \
    --net-src http://<cam1-host>:8080/video \
    --net-src http://<phone-host>:8080/video --src-rot 270 \
    --label-lang ru --pool 3 --net --net-h264 --net-fps 0 --net-bitrate 3000 --frames 3000

# Production profile via INI config (copy template once; CLI flags override INI):
cp config/light_ai.ini.example config/light_ai.ini   # git-ignored local profile
./scripts/run.sh --log-level warn --frames 600

# Legacy UDP push viewer (explicit IPv4 bind required on Windows):
ffplay -fflags nobuffer -flags low_delay -framedrop -probesize 32 -analyzeduration 0 -vf setpts=0 -f mpegts udp://0.0.0.0:1234
```

**Runtime notes:**
- **Busy port resilience:** If `--net-port` is in use, `retry_listen()` logs one warning and retries every `2 s` while recognition continues uninterrupted.
- **Source size change:** If a source reconnects at another resolution, `SourceChannel` re-initializes its decoder (`source sN: geometry changed A -> B, re-initializing the decoder`) and resets that source's tracks and orientation.
- **Graceful shutdown:** `ProcessEnv` + `SignalWaiter` handle `SIGINT`/`SIGTERM` without globals during `Pipeline::run()`, draining the pool, printing `TOTAL` timings, flushing `h264_rkmpp`, and calling `STREAMOFF`.
- **File ownership after `sudo`:** Restore ownership of the logs in `build/` and of a `dataset/` or `dataset_<name>/` capture (`--cal`, `--cal-dir`) created under `sudo` with `sudo -n chown -R "$(id -un):" build dataset` (plus the `dataset_<name>` directory). Captures never go to `build/`, which stays disposable.

<details>
<summary><kbd>Expand</kbd> <strong>Full CLI &amp; INI option reference (registered in <code>src/config/option_registry.cpp</code>)</strong></summary>

All CLI options (plus `--help` / `-h`) are shared between the CLI parser and `--config` INI files (up to **4** video sources across `1x1`, `2x1`, or `2x2` grid). INI files (`key = value`) are applied **before** CLI flags so CLI flags always override. Missing camera nodes fall back via `UsbNodeLocator`; busy nodes stay `Detached` and are retried every `2 s` by `SourceProber`.

| Flag&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Description & Default |
|---|---|
| `--help`,&nbsp;`-h` | Print generated option list and exit `0`. |
| `--config` | `<path>` -- Load flat `key = value` INI config before CLI flags *(default: none)*. |
| `--device` | `<path>` -- V4L2 camera device, repeatable up to 4 total sources into `Config::sources` *(default: `/dev/video20`)*. |
| `--net-src` | `<url>` -- network pull source: HTTP MJPEG (`http://host:port/path`) or RTSP H.264 (`rtsp://host[:port]/path`), repeatable up to 4 total sources *(default: none; see the RTSP and DNS notes below)*. |
| `--rtsp-jitter-ms` | `0..500` -- pre-decode jitter buffer of all `rtsp://` sources, in ms (INI `rtsp_jitter_ms`); adds up to that much latency; `120`-`150` for a bursty Wi-Fi link; `0` turns it off *(default: auto `150` when an `rtsp://` source is configured, with a warning on stderr; else `0`)*. |
| `--rtsp-transport` | `auto\|tcp\|udp` -- RTP transport of all `rtsp://` sources (INI `rtsp_transport`): `auto` tries UDP, then TCP; `tcp` / `udp` use that transport only *(default: `tcp`)*. |
| `--src-rot` | `0\|90\|180\|270` -- Override automatic source orientation detection via RGA *(default: `auto`)*. |
| `--model` | `<path>` -- RKNN detector model path *(default: `./misc/yolov5s_relu_int8_mmse_v5.rknn`)*. |
| `--label-lang` | `en\|ru` -- Callout label language: `Person #N` vs. localized Russian label *(default: `en`)*. |
| `--label-scale` | `1..4` -- Callout text size: `11 px` font (~`8 px` capitals) per step on output tile; `place_tile` scale compensated; `3..4` magnify the 22 px atlas *(default: `1`)*. |
| `--log-level` | `debug\|info\|warn\|error\|off` -- Diagnostic log threshold: `debug`/`info` on `stdout`, `warn`/`error` on `stderr` *(default: `info`)*. |
| `--conf` | `0.0..1.0` -- Detection confidence threshold *(default: `0.25`)*. |
| `--iou` | `0.0..1.0` -- NMS IoU threshold *(default: `0.45`)*. |
| `--core` | `1\|2\|3\|4\|7` -- NPU core mask (`1/2/4` = core 0/1/2, `3` = 0+1, `7` = 0+1+2; `0`/AUTO fails closed; ignored when `--pool > 1`) *(default: `1`)*. |
| `--pool` | `0\|1\|2\|3` -- NPU context pool (`0\|1` = single context, `2` = 2 parallel engines on cores 0-1 leaving core 2 free for voice, `3` = 3 parallel engines across cores 0-2) *(default: `0`)*. |
| `--frames` | `>= 1` -- Stop cleanly after `N` frames. Omit the flag to run until `SIGINT`/`SIGTERM`; an explicit `--frames 0` is rejected *(default: `0`, no limit)*. |
| `--net` | Enable network preview server (raw RGB24 NUT unless `--net-h264`) *(default: `false`)*. |
| `--net-h264` | Encode preview with `h264_rkmpp` inside MPEG-TS *(default: `false`)*. |
| `--net-port` | `1..65535` -- Preview TCP listen port or UDP destination port *(default: `1234`)*. |
| `--net-host` | `<ip/host>` -- Optional UDP push destination (H.264 push); unset = TCP pull server *(default: `""`)*. |
| `--net-fps` | `0..120` -- Preview stream FPS; `0` = VFR follow-source timestamps *(default: `25`)*. |
| `--net-gop` | `0..300` -- H.264 GOP size in frames; `0` = auto 1 s (`--net-fps` in CFR mode, or `30` frames in VFR `--net-fps 0` mode at `nominal_fps=30`) *(default: `0`)*. |
| `--net-bitrate` | `1000..100000` -- H.264 encoder CBR bitrate in kbps (`1500-3000` is plenty for `640x480`) *(default: `12000`)*. |
| `--cpu-draw` | Force CPU box/trail/callout drawing (`A/B` baseline vs. Mali GPU drawer) *(default: `false`)*. |
| `--cal` | `1..10000` -- Save up to `N` model-input frames (`cal_%04d.ppm`) for INT8 calibration *(default: `0`, off)*. |
| `--cal-interval` | `1..10000` -- Calibration sampling stride (saves frames `0, K, 2K, ...`) *(default: `15`)*. |
| `--cal-dir` | `<path>` -- Redirect directory for `--cal` series and `--dump-cal` (requires `--cal` or `--dump-cal`) *(default: `dataset/` & `build/`)*. |
| `--dump-cal` | Dump first eligible model-input frame to `build/cal.ppm` (or `<cal-dir>/cal.ppm`) *(default: `false`)*. |
| `--box-log` | `<path>` -- Write per-frame raw vs. smoothed bounding-box CSV (`A/B` / Layer A) *(default: `""`, off)*. |
| `--box-log-ts` | Also write the `<box-log>.ts` sidecar (`frame,ts_us,src_w,src_h` per frame) for `tools/person_jitter.cpp --ts`; requires `--box-log` *(default: `false`)*. |

- **`--net-src rtsp://`:** H.264 only, decoded by RKVDEC. The defaults suit Wi-Fi cameras: RTP over TCP and, when neither the command line nor the INI file sets `--rtsp-jitter-ms`, a `150 ms` jitter buffer, announced by a `config:` warning on stderr; `--rtsp-jitter-ms 0` (INI `rtsp_jitter_ms = 0`) turns the buffer off. `--rtsp-transport auto` takes RTP over UDP first, TCP when the UDP session or its first picture fails; `tcp` (the default) and `udp` force one transport, with no fallback. FFmpeg's H.264 parser holds each access unit until the next one starts (one frame interval inside `av_read_frame()`, not visible in the pipeline's own latency figures). The parser cannot be switched off: without it FFmpeg returns every RTP payload (an FU-A fragment) as a packet of its own and does not pass on the RTP marker bit that ends a unit. Credentials in the URL are masked in the program's own log lines; FFmpeg's log lines are not filtered. With `--rtsp-jitter-ms B` (`B > 0`) each compressed access unit is held until its RTP capture time + `B` on a second A55 thread before it is decoded (a fixed ring of `24` units, at most `512 KiB` each, no decoded picture queued). Late units are decoded without a sleep, so the delay returns to `B` after a longer gap; a lagging queue skips only to a key frame, and a full queue without one resets the decoder. A unit over `512 KiB` is refused and also resets the decoder. The ring bounds the frame rate: up to `45 fps` at `500 ms`, `60 fps` up to `350 ms` (for a stream without jitter; uneven timing leaves less room); above that it fills in steady state, units are skipped or the decoder is reset on every key interval, and the first such reset is logged. The capture clock follows a lasting rise of the network delay by `1/128` of the difference per unit, `100 us` at most (`3.0 ms/s` at `30 fps`; slower under `12.8 ms` of difference). The `rtsp: session closed` line always shows how far the units arrived behind that clock (`net_jitter_max_ms`, and `net_jitter_hist`: six bins of `recv_us - cap_us` in ms, in this order: `[0, 30)`, `[30, 60)`, `[60, 90)`, `[90, 120)`, `[120, 150)`, `150` and over; a negative difference counts as `0`) and, with the buffer, adds the `jitter_*` counters. Memory with `B > 0`: each source keeps `25` unit buffers (`24` slots and the pacer's own) with `64 KiB` reserved each; a buffer that receives a unit over `64 KiB` grows to `512 KiB` once and never shrinks while the source lives (reconnects included), so a long 24/7 run can reach the bound of `25 x 512 KiB = 12.5 MiB` per source. The pacer thread's `512 KiB` stack (instead of the default `8 MiB`) does not depend on the unit sizes: that saving is permanent.
- **`--net-src` DNS resolution (`http://`; for `rtsp://` FFmpeg resolves a host name with a blocking lookup that a stop does not cut short, so prefer a numeric address):** A numeric IPv4 host needs no DNS; a hostname is resolved on every (re)connect without blocking the prober for long -- lookup is bounded to `5 s` (plus up to `5 s` for TCP connect) and abandoned within `100 ms` on stop. A lookup glibc cannot cancel is waited for at exit, at most the resolver's own timeout (`/etc/resolv.conf` `timeout` x `attempts` per nameserver).

</details>

## Documentation & Licenses

| Document | Scope |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | Module map, `core/` pure-logic inventory, error model & exit codes, and verified RK3588 hardware/SDK constraints. |
| [`docs/development.md`](docs/development.md) | Hardware/kernel/SDK prerequisites, isolated LGPL-3.0 `ffmpeg-rockchip` build, CMake flags, `clang-tidy` / `clangd` operations, test suites, and `scripts/` + `tools/` index. |
| [`modules/ts_fanout/README.md`](modules/ts_fanout/README.md) | Standalone A55 MPEG-TS multi-viewer TCP fan-out relay (`:1234 -> :1236`). |
| [`docs/viewer.md`](docs/viewer.md) | Legacy Windows laptop `mpv` viewer guide and latency notes. |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Coding rules (`gate` vs `review`), error/exception policy, comment style, and PR verification gate. |
| [`CLAUDE.md`](CLAUDE.md) | On-board developer workflow, hardware gates, and USB replug commands. |
| [`docs/roadmap.md`](docs/roadmap.md) & [`docs/state.md`](docs/state.md) | Single source of truth for current milestone status, Bio-AI progress, test/benchmark numbers, and A/B validation logs. |
| [`tests/data/README`](tests/data/README), [`misc/README.md`](misc/README.md) | Layer A / Layer B reference detection contracts and local model inventory. |

**Licensing:** `light_ai` first-party source code is licensed under the **[MIT License](LICENSE)**. Third-party dependencies -- including isolated **LGPL-3.0** `ffmpeg-rockchip` in `/opt/light_ai/deps` (strict `DT_RPATH`, audited by `./scripts/audit_licenses.sh`), **Apache-2.0** OpenCL headers (`externals/opencl_headers`) and `rockchip_mpp`/`librga`/`libOpenCL.so.1`, **BSD-3-Clause** `inih`, DejaVu Sans bitmap data, proprietary `librknnrt` and `libmali` system libraries, and untracked `.rknn` weights -- are detailed in **[`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)**.
