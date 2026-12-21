# State Notes (`light_ai` / Aurora Bio-AI)

Single Source of Truth (SSOT) for `feat/bio-ai`. Keep this file strictly under **350 lines**; prune or archive superseded entries on every PR.

- **Pre-Bio-AI CV history (`#01-#85`, M1-M6):** archived untouched at [`archive/state_master_m1_m6.md`](archive/state_master_m1_m6.md).
- **Roadmap & active PR queue:** see [`roadmap.md`](roadmap.md).

## Current Snapshot (`feat/bio-ai`, post-`PR-W0-03` `a6b10bd`)

### Hardware Platform

- **Board:** CoolPi RK3588 (4 GB / 3.8 GiB usable RAM, 0 disk swap, `zram0` 2 GiB, `CmaTotal=512 MiB`, 4x Cortex-A76 + 4x Cortex-A55).
- **OS & Toolchain:** Debian 11 Bullseye `aarch64`, GCC 10.2 / glibc 2.31, C++17.
- **Kernel & RT isolation:** `5.10.226-preempt`, `isolcpus=4-7 nohz_full=4-7 rcu_nocbs=4-7 irqaffinity=0-3`.
- **GPU / OpenCL:** Mali-G610 MC4 r0p0 @ 1.0 GHz, OpenCL 3.0 (`libmali g13p0-01eac0`).
- **Media / NPU SDK:** `rknpu v0.9.8` (3x NPU cores, 6 TOPS), `librknnrt 2.5.0`, `librga 1.10.6`, `HermanChen/mpp`, `ffmpeg-rockchip 8.1.3`.

### Canonical Process Matrix & Active Targets

| Target | Status / Pinning | Role & Isolation Contract |
|---|---|---|
| `light_ai` | Active RT daemon (A76 `4-7` + A55 `0-3` I/O) | Current CV pipeline: V4L2/RTSP -> MPP -> RGA -> RKNN (`--pool 0\|1\|2\|3`, default `0`; `--pool 2` pins 2 engines to `CORE_0/1` leaving `CORE_2` untouched; `--core 1\|2\|3\|4\|7`, default `1`, `0`/AUTO fails closed; local profile uses `3`). Planned W5: `BioEngine` + `.bion` A/B + telemetry SHM (`PR-W5-01`). Strictly `0 libsqlite3`; no separate `light-ai-core` daemon. |
| `light-ai-voice` | Active Wave 2 daemon (A55 `0-3`, `MemoryMax=1600M`) | Sole owner of `NPU CORE_2` (KWS/ASR + planned textless `Vocos` FP16 sink in `PR-W3-05` via `VoiceNpuStage` + `VoiceRknnBackend` `GenericTensor`, `MemAvailable >= 1000 MiB` lazy-load gate, `EventFd` barge-in `< 200 ms`), ALSA/VAD capture + zero-heap 80-bin `MelFrontend`; `SqliteWalStore` (`dlopen` `libsqlite3.so.0`, WAL, `sqlite3_wal_hook` auto-checkpoint + UTC daily budget, `episodic.db`/`knowledge.db`) implemented & unit-tested in `PR-W4-01` (daemon wiring planned in Wave 5). |
| `light-ai-telemetry` | Active daemon (A55 `0-3`) | Read-only HTTP/SSE telemetry server (`modules/telemetry/`), zero AI/media/DB/OpenSSL deps. |
| `light-ai-curiosity` | Planned Wave 4 (A55 `0-3`, `systemd` sandbox) | Isolated web-foraging service (`modules/curiosity/`, allowlist + SSRF guard + `lexbor`), writes to `untrusted_web` quarantine, emits `EventCuriosityNovelty` (`DA <= 0.25 * DA_social`, no direct STDP). |
| `tools/*` | Active + Wave 1/2 offline tools | `bion_inspect`, `gen0_seed_writer`, `ocl_precompile`, `biocore_mali_bench`, `adex_tier1_bench`, `rga2_smoke`, plus planned `training_harness`. |
| `light-ai-fanout`, `person_jitter` | Active utilities | MPEG-TS TCP fan-out proxy (`modules/ts_fanout/`) and tracker anti-jitter evaluation tool. |

### Verified Test & Lint Counts (SSOT, `a6b10bd`)

- **`light_ai_tests`:** `24,322 checks, 0 failed` (+ `biocore_soak_16n` `7/0`, `biocore_ion_soak_2h` `11/0`).
- **`light_ai_tests_tsan`:** `~6.4k checks, 0 failed` (`13` threaded suites).
- **`scripts/tidy_run.sh`:** `PASS (0 findings: main + rules, self-test and rules-lint clean)`.
- **`scripts/audit_licenses.sh`:** `PASS` (LGPLv3 FFmpeg, strict `DT_RPATH`, zero `orchestrator_evolution` leakage, `public-hygiene: PASS (0 hits)`).

### Verified RK3588 Hardware Benchmarks (`PR-W0-02` / `PR-W0-03`)

Run configuration: `biocore_mali_bench --cache-dir "${TMPDIR:-./build}/biocore_ocl_cache"`, pinned with `taskset -c 4`, GPU locked at `1.0 GHz`, CPU4 at `2.256 GHz`:

| Stage | Workload | Latency (`p50` / `p99`) | Page Faults (min/maj) | Numerics & Parity | Soak Stability |
|---|---|---|---|---|---|
| Stage 1 | 256N / 1280C / 10240S, `k=10`, `dt=0.05 ms` | `0.675 ms` / `0.687 ms` | `0 / 0` | `ion_drift_max=2.850e-14`, `vm max_abs_diff=1.891e-05 mV`, `e_ij=0.0` | Zero drift vs CPU NEON FP64 |
| Stage 2 | 640x480 Y8 DMA-BUF retina (G4 BG mask), 10k soak, slow STDP `/40`, GRN `homeo_scale` | `0.726 ms` / `0.749 ms` | `0 / 0` | `ion_drift_max=2.850e-14`, `vm max_abs_diff=1.079e-05 mV` | RSS `71580 -> 71580 KiB` (`0` growth), FDs `13 -> 13` (`0` growth) |

### Core Architectural & Domain Invariants

- **Zero physical body & zero cerebellum (locked 2026-12-19):** Aurora has no actuators and no cerebellum. The 48N basal ganglia slice `[208, 256)` (`5` channels; legacy symbol names `kBgMotorSliceBegin`/`kBgMotorSliceEnd` retained for ABI stability) is strictly cognitive, attentional, and communicative gating (`CuratorVoice`, `kQuietWatch`) and is masked out from retina current injection on CPU and Mali.
- **L2 hot working-set budget:** `W_hot <= 768 KiB` for the BioCore Tier 0 step hot state (including `buf_homeo_scale` `1 KiB`).
- **Ion conservation:** `M_total_ref[4]` conservation error strictly `<= 1e-9` (target `< 1e-12`; measured `2.850e-14`).
- **DA-STDP & GRN68 parity:** `da_delta` clamped to `[-0.25, +0.25]`, `e_ij` consumed to `0.0` only when `da_stdp_gate != 0`, and per-neuron `homeo_scale` in `[0.5, 1.5]` derived identically from `GRN68` genes `[0..33]` on CPU and Mali.
- **ODR flavour isolation:** `BIOCORE_OCL_MODE` / `flavour.hpp` isolates `biocore_cpu` vs `biocore` symbols and namespaces.
- **Direct Thought-to-Voice (Textless, locked 2026-12-20):** Zero text-string TTS middleman in `light-ai-voice`; `BgState` `[208, 256)` + `CuratorVoice` + negative training gate internal thoughts; Producer A keeps `16-64` `100-bin fp16 Mel` latents in-process inside `light-ai-voice` (distinct from `80-bin 16 kHz` `MelFrontend`) so `core_to_voice` (`32` slots) carries low-rate directives only; `PR-W3-05` locks `libspeexdsp-dev` (BSD-3-Clause, Debian 11) + `5-10 ms` fade-out before `snd_pcm_drop()`.
- **Zero-stub / fail-closed policy:** No placeholder stubs, no silent fallbacks, no error-path state mutation, and no post-init heap allocation on RT paths.

## Verified Hardware & SDK Traps (RK3588)

### Mali-G610 OpenCL 3.0 (`libmali g13p0-01eac0`)

- **Double-double (`float2` DD) precision:** Mali-G610 lacks fast FP64; BioCore kernels use `float2` DD arithmetic with `#pragma OPENCL FP_CONTRACT OFF` to prevent FMA contraction from breaking TwoSum/TwoProd and ion conservation.
- **Coherent DMA-BUF import (fail-closed):** `clImportMemoryARM` imports coherent DMA-BUF backing directly without host-copy fallback; verify fence readiness via `SYNC_IOC_FILE_INFO` before GPU consumption.
- **Queue synchronization & ABI cache:** Complete `clFinish` before releasing stack transfer buffers. `ocl_precompile` writes `.bin` artifacts atomically (`temp -> fsync -> rename`); `create_verified_kernel()` fails closed on ABI arg-count mismatch (`kOclTickNeuronKernelArgs = 38u`).
- **Mali EGL (`GpuBoxDrawer`):** Load extensions via `eglGetProcAddress` with whole-token matching (never `strstr`); `sync_cpu()` caps `EGL_KHR_fence_sync` at `350 ms` (`100 ms` + at most 1 retry of `250 ms`).

### RKNN & `rknpu v0.9.8`

- **Cross-process / same-core Kernel Oops (`#329`):** Concurrent `rknpu_submit_ioctl()` on the same core triggers an Oops in `rknpu_job_next`. Production split reserves `CORE_0/1` for `light_ai --pool 2` and `CORE_2` exclusively for `light-ai-voice`; within `light_ai`, `InferencePool::shared_reid_mutex()` (`PiMutex`) guards core 2 sharing when `--pool 3` or `--core 7` is active.
- **`rknn_dup_context()` & DMA sync:** Duplicate `engines_[1..2]` before `setup_io()`, destroy back-to-front before `engines_[0]`, update `attr.size_with_stride` on dtype change, and call `sync_input_from_device()` (or `sync_input_to_device()` for CPU-written `GenericTensor`) before `rknn_run()`.

### RGA, MPP & RT-Linux

- **RGA (`librga 1.10.6`):** Set explicit color space (`IM_YUV_TO_RGB_BT601_FULL` for JPEG, `Bt601Limited`/`Bt709Limited` for H.264); enforce `dma32` for `RGA2` and dedicated RGB888 aux buffer for crops `< 68 px`; order draw-to-RGA via `GpuBoxDrawer::sync_cpu()`.
- **MPP (`MppDecoder` / `MppH264Decoder`):** Strip task metas on both ports before/after `mpi_->reset()` and release buffer holders before `mpp_destroy()`; use copy-path `mpp_put_packet`, `RK_S64` for `MPP_SET_OUTPUT_TIMEOUT`, and never call blocking `reset()` on the RT frame thread.
- **RT-Linux & toolchain:** `configure_rt_allocator()` before first thread, `mlockall`, `prefault_current_thread_stack(128 KiB)` per RT thread, `SCHED_FIFO | SCHED_RESET_ON_FORK` on A76 (`4-7`), A55 (`0-3`) for I/O/log/ReID/RTSP. GCC 10.2 has no FP `std::from_chars`, `taskset -c` omits `--`, and `a76_slot.sh` runs via `CMAKE_RULE_LAUNCH_COMPILE`.

### Audio Capture & USB Webcam Mic (`ALSA` + Software VAD)

- **Verified CoolPi USB combo webcam/mic:** `card 3: Webcam [Canyon CNS CWC5 Webcam]` (`1bcf:2283` Sunplus UVC + `snd-usb-audio`, USB2 `480M`), alongside onboard `card 2: rockchipes8389`. Runtime packages: `libasound2 1.2.4-1.1+deb11u1`, `libasound2-dev 1.2.4-1.1+deb11u1`, `alsa-utils 1.2.4-1`.
- **HW-VAD absent in DTS:** `/proc/device-tree` has no RK3588 HW-VAD node; software integer VAD (`VadTrigger`) runs on A55 (`0-3`) inside `AlsaCapture` (`plughw:CARD=Webcam,DEV=0` auto-detected from `/proc/asound/cards`, `16 kHz` `S16_LE` `10 ms` period, `4-8` periods `<= 64 KiB` DMA, `dlopen("libasound.so.2")`, `EventFd` wake `< 200 ms`).

## Open Risks & Follow-ups

1. **Runtime `H.265` MPP encode/decode check:** `PR-W1-01` recorded ALSA/DTS (`HW-VAD: NO`, `es8389` + USB mic), CMA, and RGA2-only `RK_FORMAT_YCbCr_400` in `docs/board_sdk_and_ops.md`; runtime `H.265` MPP encode/decode remains unexercised until PR-W3-02 (Wave 3).
2. **Russian S2S companion smoke test (`PR-W6-01`):** Producer B remains gated until a Russian-capable streaming S2S model passes live native-decoder verification on companion PC/GPU; dual-card clock drift (`card 3` USB capture vs `card 2` `es8389` playback) tracked in `PR-W3-05`.
3. **Legacy `.bion` `homeo_scale_` sync & Mali G3/G5 bench coverage (deferred to `PR-W3-01b`):** Recompute `homeo_scale_` from `grn_matrix_` on legacy `.bion v15` import and add non-neutral GRN (`homeo_scale != 1.0`) + oversized `da_delta` clamp parity checks to `biocore_mali_bench`.

## Recent PR Log (Last 5 PRs on `feat/bio-ai`)

| Date | Commit | PR / Milestone | Summary |
|---|---|---|---|
| 2026-12-20 | `pending` | `PR-W2-04` (`PR-TELEMETRY-EXT-1`) | Extended `TelemetrySnapshotShm` ABI v3 (+172 B: invariants, Tier 1 AdEx/Hybrid, BG, CuratorVoice, social reward/DA-STDP, Voice CORE_2/ALSA/VAD/barge-in, `.bion` slot/`ext_flags`), zero-alloc `telemetry_json` groups, worst-case headroom & v2-reject tests, `docs/viewer.md`, and 30-PR textless voice roadmap SSOT |
| 2026-12-20 | `a56cf0a` | `PR-W2-03` (`PR-C3-TRAINING-P0-P1`) | Offline Phase 0 homeostasis and Phase 1 retina training harness, `RetinaTemporalDiff` 3-frame 50 Hz flicker filter, `BioEngine::step_fused` 5-arg fence/DMA-BUF overload, FiringRateGovernor, Hard Abort + A/B rollback, and `training_p0_p1` test suite |
| 2026-12-19 | `a6b10bd` | `PR-W0-03` (`PR-T0-INIT-CURATOR-GUARD`) | Preserve `CuratorVoice` config and anti-spam backoff timers across `CpuNeonFp64Backend::init()` while keeping `reset()` full-clear |
| 2026-12-19 | `7d60ad8` | `PR-W0-02` (`PR-FIX-G4-G5-G3`) | G4 retina BG `[208, 256)` mask, G5 DA-STDP `+/-0.25` clamp & gated `e_ij` consume, G3 GRN68 per-neuron `homeo_scale` on CPU + Mali (`38u` ABI) |
| 2026-12-19 | `b0d65e4` / `81e5f59` | `adex_tier1_bench` / `PR-PERF-HH-1` | Tier 1 AdEx OpenCL bench, `grn68 -expm1`, OpenCL ABI checks |
| 2026-12-19 | `40e73f5` / `8d3679e` | `PR-PERF-MALI-1` / `PR-HORIZON-1` | Mali kernel perf tuning and Gronwall horizon contract |
| 2026-12-19 | `b305953` | `PR-RULES-1` | Expanded rules/lint gate following `PR-VERIFY-1`, `PR-ISA-1`, `PR-NOEXCEPT-1`, `PR-STL-1`, `PR-DOCS-1`, `PR-HARDEN-1` (`42b6c1c`) |
