# State Notes (`light_ai` / Aurora Bio-AI)

Single Source of Truth (SSOT) for `feat/bio-ai`. Keep this file strictly under **350 lines**; prune or archive superseded entries on every PR.

- **Pre-Bio-AI CV history (`#01-#85`, M1-M6):** archived untouched at [`archive/state_master_m1_m6.md`](archive/state_master_m1_m6.md).
- **Roadmap & active PR queue:** see [`roadmap.md`](roadmap.md).

## Current Snapshot (`feat/bio-ai`, HEAD `42b6c1c`)

### Hardware Platform

- **Board:** CoolPi RK3588 (4 GB / 3.8 GiB usable RAM, 4x Cortex-A76 + 4x Cortex-A55).
- **OS & Toolchain:** Debian 11 Bullseye `aarch64`, GCC 10.2 / glibc 2.31, C++17.
- **Kernel & RT isolation:** `5.10.226-preempt`, `isolcpus=4-7 nohz_full=4-7 rcu_nocbs=4-7 irqaffinity=0-3`.
- **GPU / OpenCL:** Mali-G610 MC4 r0p0, OpenCL 3.0 (`libmali g13p0-01eac0`).
- **Media / NPU SDK:** `rknpu v0.9.8`, `librknnrt 2.5.0`, `librga 1.10.6`, `HermanChen/mpp`, `ffmpeg-rockchip 8.1.3`.

### Active Binaries & Targets

| Target | Location / Role |
|---|---|
| `light_ai` | Main CV + Bio-AI runtime pipeline |
| `light-ai-telemetry` | HTTP/SSE telemetry daemon (`modules/telemetry/`) |
| `bion_inspect` | `.bion` v15 binary state inspector and validator |
| `ocl_precompile` | Atomic offline OpenCL kernel binary precompiler |
| `biocore_mali_bench` | Mali-G610 OpenCL 3.0 Stage 1 + Stage 2 DMA-BUF benchmark & soak harness |
| `rga2_smoke` | RGA2/RGA3 hardware smoke test |
| `light-ai-fanout` | MPEG-TS TCP fan-out proxy (`modules/ts_fanout/`) |
| `person_jitter` | Tracker anti-jitter evaluation tool |

### Verified Test & Lint Counts (SSOT)

- **Test suites:** `93` declared suites in `tests/suites.hpp` across `89` `test_*.cpp` files (`test_main.cpp` excluded).
  - `light_ai_tests`: runs `92` suites.
  - `light_ai_tests_tsan`: runs `13` threaded suites (`12` shared with `light_ai_tests` + `test_bio_engine_threads` TSan-only).
- **Rules lint gate (`scripts/rules_lint.sh`):** `PASS (0 findings)`, with `8` active allowlist entries in `scripts/rules_allow.txt`.

### Verified RK3588 Hardware Benchmarks (`PR-3A.4` + `PR-HARDEN-1`)

Run configuration: `biocore_mali_bench --cache-dir /tmp/biocore_ocl_cache`, pinned with `taskset -c 4`, GPU locked at `1.0 GHz`, CPU4 at `2.256 GHz`:

| Stage | Workload | Latency (`p50` / `p99`) | Page Faults (min/maj) | Numerics & Parity | Soak Stability |
|---|---|---|---|---|---|
| Stage 1 | 256N / 1280C / 10240S, `k=10`, `dt=0.05 ms` | `0.699 ms` / `0.717 ms` | `0 / 0` | `ion_drift_max=2.850e-14`, `vm max_abs_diff=2.222e-05 mV` | Zero drift vs CPU NEON FP64 |
| Stage 2 | 640x480 Y8 DMA-BUF retina, 10k soak, slow STDP `/40` | `0.755 ms` / `0.776 ms` | `0 / 0` | `ion_drift_max=2.850e-14` | RSS `76428 -> 76428 KiB` (`0` growth), FDs `13 -> 13` (`0` growth) |

### Core Architectural Invariants

- **L2 hot working-set budget:** `W_hot <= 768 KiB` for the BioCore step hot state.
- **Ion conservation:** `M_total_ref[4]` conservation error strictly `<= 1e-9` (target `< 1e-12`; measured `2.850e-14`).
- **ODR flavour isolation:** `BIOCORE_OCL_MODE` / `flavour.hpp` isolates `biocore_cpu` vs `biocore` symbols and namespaces so CPU and Mali OpenCL targets never collide.
- **License & RPATH hygiene:** Strict LGPL-3.0 FFmpeg in `/opt/light_ai/deps` bound via `DT_RPATH`, enforced fail-closed by `scripts/audit_licenses.sh`.
- **Zero-stub / fail-closed policy:** No placeholder stubs, no silent fallbacks, no error-path state mutation, and no post-init heap allocation on RT paths.

## Verified Hardware & SDK Traps (RK3588)

### Mali-G610 OpenCL 3.0 (`libmali g13p0-01eac0`)

- **Double-double (`float2` DD) precision:** Mali-G610 lacks fast FP64; BioCore kernels use `float2` DD arithmetic with `#pragma OPENCL FP_CONTRACT OFF` to prevent FMA contraction from breaking TwoSum/TwoProd error-free transforms and ion conservation.
- **Coherent DMA-BUF import (fail-closed):** `clImportMemoryARM` must import coherent DMA-BUF backing directly without silent host-copy fallback. Verify fence readiness via `SYNC_IOC_FILE_INFO` before GPU consumption.
- **Queue synchronization & stack lifetime:** Always complete `clFinish` before releasing stack-allocated host transfer buffers or tearing down mapped views.
- **Atomic kernel cache:** `ocl_precompile` writes `.bin` artifacts atomically (`write temp -> fsync -> rename`) to avoid corrupting cached binaries on crash or concurrent launch.
- **Mali EGL (`GpuBoxDrawer`):** Load extension entry points via `eglGetProcAddress` with null checks and whole-token extension matching (never `strstr`). `sync_cpu()` uses `EGL_KHR_fence_sync` capped at `350 ms` (`100 ms` + at most 1 retry of `250 ms` on timeout; never `EGL_FOREVER_KHR` or `glFinish()`). Text renders in 2 passes (all outlines, then all fills) from a `GL_LUMINANCE_ALPHA` atlas. `debugfs mali0 dvfs_utilization` reads idle on single batched draws (below tick granularity).

### RKNN & `rknpu v0.9.8`

- **Concurrent core-2 Kernel Oops:** Two concurrent `rknpu_submit_ioctl()` calls on the same core trigger a kernel Oops in `rknpu_job_next`. `reid_cfg::choose_reid_core_mask()` pins Re-ID to a fixed core (`core 0` for pool 1 + `--core 4`, else `core 2`); whenever YOLO can hit core 2, both sides serialize `rknn_run()` with `InferencePool::shared_reid_mutex()` (`PiMutex`, `PTHREAD_PRIO_INHERIT`).
- **`rknn_dup_context()` lifecycle:** Duplicate `engines_[1..2]` strictly before `setup_io()`, query per-context tensor attrs, and destroy back-to-front strictly before `engines_[0]`.
- **DMA cache sync & tensor stride:** After changing tensor dtype, update `attr.size_with_stride` alongside `attr.size`. `ReidWorker` calls `sync_input_from_device()` before `rknn_run()` (without it, OSNet embeddings collapse from run 2 onward); INT8 YOLO intentionally omits it for 50 FPS headroom. Always check `sync_output()` `Status` and `set_core_mask()` return codes.
- **Header & init quirks:** Board `rknn_api.h` lacks `RKNN_QUERY_NUM_OUTPUT` (use `RKNN_QUERY_IN_OUT_NUM`). `rknn_init(..., size = 0)` treats the pointer as a file path string.

### RGA (`RGA2` / `RGA3`, `librga 1.10.6`)

- **Explicit color space mode:** `librga 1.10.6` defaults to BT.601 limited range if unset, clipping full-range JPEG shadows (`Y <= 16`). Set explicit `IM_YUV_TO_RGB_BT601_FULL` (JPEG), `Bt601Limited`/`Bt709Limited` (H.264), `IM_RGB_TO_YUV_BT709_LIMIT` (`flush_canvas()`), and `IM_YUV_TO_RGB_BT709_LIMIT` (`compose_idle()`). Header lacks `BT.709 full`.
- **DMA32 & `< 68 px` limits:** RGA2 MMU only addresses `< 4 GiB` physical memory. `FrameComposer` refuses `IM_SCHEDULER_RGA2_CORE0` unless both source tensor and canvas are `dma32`. Two-pass Re-ID `crop_resize()` uses a dedicated RGB888 `system-dma32` aux buffer (never reuse NV12 `aux_fd`) for crops `< 68 px`.
- **Scheduling & fences:** Pass `im_opt_t.core` per `improcess()` call. Board RGA ignores acquire fences; draw-to-RGA/CPU ordering uses `GpuBoxDrawer::sync_cpu()` only.

### MPP (JPEG & H.264) & `h264_rkmpp` / MPEG-TS

- **JPEG teardown & probing:** Strip `KEY_INPUT_PACKET` and `KEY_OUTPUT_FRAME` task metas on both ports before and after `mpi_->reset()`, and release buffer holders before `mpp_destroy()` to prevent `put_meta invalid negative ref_count -1` / `Bus error`. Walk JPEG segments structurally to `SOS (0xFFDA)` so EXIF thumbnails never spoof SOI/EOI.
- **`MppH264Decoder` traps:** Use copy-path `mpp_put_packet` (attaching `MppBuffer` blocks in `mpp_poll`). `MPP_SET_OUTPUT_TIMEOUT` passes an `RK_S64` object to satisfy both header (`RK_S64`) and `mpp.c` (`MppPollType`) on little-endian. `reset()` blocks unboundedly -- never call on the RT frame thread. Keep split mode off (`NetRtspSource` feeds whole AUs) and release every `DecodedFrame` before `init()`/`teardown()`.
- **Encoder & muxer:** `h264_rkmpp` VFR CBR uses `nominal_fps=30`, `LOW_DELAY` drain, and native SPS VUI (BT.709 limited); unref the `AVPacket` ring before `avcodec_free_context()`. `MuxSession` sets `omit_video_pes_length=0` (cuts 1-frame demuxer hold; `mpegtsenc` auto-falls back above `65,527` B).

### RT-Linux, Networking & Toolchain

- **RT memory & thread pinning:** Call `configure_rt_allocator()` before first thread, `mlockall(MCL_CURRENT|MCL_FUTURE)` after `Pipeline` ctor, and `prefault_current_thread_stack(128 KiB)` per RT thread. `pin_current_thread_rt()` uses `SCHED_FIFO | SCHED_RESET_ON_FORK` on A76 (`4-7`) so child threads (`libanl`) stay `SCHED_OTHER`. Pin `AsyncLogSink`, `ReidWorker`, and `NetRtspSource` to A55 (`0-3`). Keep `scripts/isolate_rt.sh` on layout A (`350 us` `cyclictest` gate).
- **RTSP jitter pacer:** With `B > 0`, any AU `> 512 KiB` is rejected as corrupt and resets the decoder; `StackThread` caps pacer stack at `512 KiB`. Timed wait in `rtsp_jitter_wait.hpp` wakes strictly on `rx_done` change. `TcpPullServer::write_packet()` uses a chunk-wide deadline + `POLLOUT` drain loop.
- **Compiler & lint quirks:** GCC 10.2 has no FP `std::from_chars` (use `strtof`), uses `-mtune=cortex-a76.cortex-a55` (stripped for `clang-tidy-11`), and rejects `= {}` defaults for nested structs with member initializers. `util-linux 2.36.1` `taskset -c` must omit `--`. Pass `a76_slot.sh` via `CMAKE_RULE_LAUNCH_COMPILE` (never `CMAKE_CXX_COMPILER_LAUNCHER`).

## Open Risks & Follow-ups

1. **`PR-NOEXCEPT-1` (2 non-blocking items from `PR-HARDEN-1` review + telemetry `noexcept`):**
   - `externals/biocore/src/bion_ab_writer.cpp`: update `is_fatal_slot_error()` to treat `Errc::NoMemory` as fatal.
   - `externals/biocore/src/cpu_neon_fp64_backend.cpp`: make `init()` preserve `curator_` consistently with `import_state()`.
   - `modules/telemetry/http_server.hpp:52`: remove remaining `noexcept` per project error-model rules.
2. **`PR-VERIFY-1` (host-path hygiene & license audit expansion):**
   - Execute 2-phase `.claude/settings.local.json` host-path migration so no machine-specific paths remain in tracked config.
   - Expand `strict_prefixes` in `scripts/audit_licenses.sh` to cover all newly added Bio-AI and telemetry binaries.

## Recent PR Log (Last 5 PRs on `feat/bio-ai`)

| Date | Commit | PR / Milestone | Summary |
|---|---|---|---|
| 2026-12-18 | `42b6c1c` | `PR-HARDEN-1` | 9 P0 + 26 P1 fixes across BioCore numerics/A-B persistence, telemetry RFC9112/Slowloris/SHM/token scrubbing, IPC ring wraparound, RPATH lock safety, and atomic `ocl_precompile` |
| 2026-12-18 | `d655483` | `PR-3A.4` | Mali-G610 OpenCL 3.0 Stage 1 (`float2` DD) + Stage 2 640x480 Y8 DMA-BUF `retina_y8_inject` with `sync_fd`, verified on RK3588 (10k soak, zero leaks, `2.850e-14` ion drift) |
| 2026-12-17 | `8a5b947` | `PR-2B` | CPU `BioEngine` runtime, DA-STDP plasticity, basal ganglia, GRN68, and TSan threaded suite (`test_bio_engine_threads`) |
| 2026-12-17 | `21e205a` | `PR #215` (`bio-s2-telemetry`) | `light-ai-telemetry` HTTP/SSE daemon and shared-memory telemetry transport |
| 2026-12-17 | `b5e33d5` | `PR #214` (`bio-s1-hw-tools-d1`) | Bio-AI S1 hardware tools (`rga2_smoke`, `bion_inspect`, OpenCL/RK3588 tooling) following S1 foundation (`PR #211` `4633e87`, `PR #212` `19ecadb`, `PR #213` `b64427a`: gates/deps, core contracts, BioCore CPU NEON FP64 + `.bion` v15) |
