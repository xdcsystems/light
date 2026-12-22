# State Notes (`light_ai` / Aurora Bio-AI)

Single Source of Truth (SSOT) for `feat/bio-ai`. Keep this file strictly under **350 lines**; prune or archive superseded entries on every PR.

- **Pre-Bio-AI CV history (`#01-#85`, M1-M6):** archived untouched at [`archive/state_master_m1_m6.md`](archive/state_master_m1_m6.md).
- **Roadmap & active PR queue:** see [`roadmap.md`](roadmap.md).

## Current Snapshot (`feat/bio-ai`, post-Wave 6 & Control Audit `PR-AUDIT-01..05`)

### Hardware Platform (Locked: CoolPi RK3588 4 GB LPDDR4X ONLY)

- **Board:** CoolPi Model Plus RK3588 **4 GB LPDDR4X ONLY** (`usable_RAM = 3,891.00 MiB`, `app_RSS <= 2.8 GiB` / `2,867 MiB`, `MemAvailable >= 600 MiB`, conservative cortex cap `1,597.65 MiB`, 0 disk swap, `MemorySwapMax=0`, `CmaTotal = 512 MiB`, `CmaFree >= 150 MiB`, 4x Cortex-A76 + 4x Cortex-A55). Gen-2 16-32 GB / ROCK 5B+ is **not planned**.
- **OS & Toolchain:** Debian 11 Bullseye `aarch64`, GCC 10.2 / glibc 2.31, C++17.
- **Kernel & RT isolation:** `5.10.226-preempt`, `isolcpus=4-7 nohz_full=4-7 rcu_nocbs=4-7 irqaffinity=0-3`.
- **GPU / OpenCL:** Mali-G610 MC4 r0p0 @ 1.0 GHz, OpenCL 3.0 (`libmali g13p0-01eac0`).
- **Media / NPU SDK:** `rknpu v0.9.8` (3x NPU cores, 6 TOPS), `librknnrt 2.5.0`, `librga 1.10.6`, `HermanChen/mpp`, `ffmpeg-rockchip 8.1.3`.

### Canonical Process Matrix & Active Targets

| Target | Status / Pinning & RAM Cap | Role & Isolation Contract |
|---|---|---|
| `light_ai` | Active RT daemon (A76 `4-7` + A55 `0-3` I/O, `MemoryMax=1150M`, `MemorySwapMax=0`) | CV + `BioEngine` + `.bion` A/B + telemetry SHM (`PR-W5-01`, `PR-DEBT-01`): V4L2/RTSP -> MPP -> RGA -> RKNN (`--pool 2` pins `CORE_0/1` leaving `CORE_2` for voice; `--pool 3` standalone only). Strictly `0 libsqlite3` (`strict_core=1`); no separate `light-ai-core` daemon. |
| `light-ai-voice` | Active daemon (A55 `0-3`, `MemoryMax=1600M`, `MemorySwapMax=0`) | Sole owner of `NPU CORE_2` (KWS/ASR + textless `Vocos` FP16 + NEON iSTFT OLA + `16-64` Mel latent bank Producer A + Companion S2S Producer B arbiter/jitter/UDP in `PR-W6-01` / `PR-AUDIT-03`), ALSA/VAD capture + `EventFd` barge-in `< 200 ms`, `SqliteWalStore` (`dlopen` `libsqlite3.so.0`, WAL `episodic.db`/`knowledge.db`, paired eMMC backup). |
| `light-ai-telemetry` | Active daemon (A55 `0-3`, `MemoryMax=24M`, `MemorySwapMax=0`) | Read-only HTTP/SSE telemetry server (`modules/telemetry/`, ABI v3), zero AI/media/DB/OpenSSL deps. |
| `light-ai-curiosity` | Active daemon (A55 `0-3`, `MemoryMax=64M`, `MemorySwapMax=0`, `SO_PEERCRED`) | Isolated web-foraging service (`modules/curiosity/`, allowlist + SSRF guard + dynamic OpenSSL 3.x pinned-IP HTTPS in `PR-AUDIT-04` + `lexbor`), writes to `untrusted_web` quarantine, emits `EventCuriosityNovelty` (`DA <= 0.25 * DA_social`, no direct STDP). |
| `tools/*` | Active offline & bench tools | `bion_inspect`, `gen0_seed_writer`, `ocl_precompile`, `biocore_mali_bench`, `adex_tier1_bench`, `rga2_smoke`, `training_harness`, `adex_bottleneck_parity`, `ec_calib_bench`, `vision_closed_loop_bench`, `sdr_gate`. |
| `light-ai-fanout`, `person_jitter` | Active utilities | MPEG-TS TCP fan-out proxy (`modules/ts_fanout/`, stopped during 24h soak) and tracker anti-jitter evaluation tool. |

### Verified RK3588 Hardware Benchmarks (`PR-W0-02` / `PR-W0-03`)

Run configuration: `biocore_mali_bench --cache-dir "${TMPDIR:-./build}/biocore_ocl_cache"`, pinned with `taskset -c 4`, GPU locked at `1.0 GHz`, CPU4 at `2.256 GHz`:

| Stage | Workload | Latency (`p50` / `p99`) | Page Faults (min/maj) | Numerics & Parity | Soak Stability |
|---|---|---|---|---|---|
| Stage 1 | 256N / 1280C / 10240S, `k=10`, `dt=0.05 ms` | `0.675 ms` / `0.687 ms` | `0 / 0` | `ion_drift_max=2.850e-14`, `vm max_abs_diff=1.891e-05 mV`, `e_ij=0.0` | Zero drift vs CPU NEON FP64 |
| Stage 2 | 640x480 Y8 DMA-BUF retina (G4 BG mask), 10k soak, slow STDP `/40`, GRN `homeo_scale` | `0.726 ms` / `0.749 ms` | `0 / 0` | `ion_drift_max=2.850e-14`, `vm max_abs_diff=1.079e-05 mV` | RSS `71580 -> 71580 KiB` (`0` growth), FDs `13 -> 13` (`0` growth) |

### Core Architectural & Domain Invariants

- **Zero physical body & zero cerebellum (locked 2026-12-19):** Aurora has no actuators and no cerebellum. The 48N basal ganglia slice `[208, 256)` (`5` channels; legacy symbol names `kBgMotorSliceBegin`/`kBgMotorSliceEnd` retained for ABI stability) is strictly cognitive, attentional, and communicative gating (`CuratorVoice`, `kQuietWatch`) and is masked out from retina current injection on CPU and Mali.
- **L2 hot working-set & 4 GB RAM budget:** `W_hot <= 768 KiB` per active column; sum of active systemd `MemoryMax` caps (`light_ai` `1150M` + `voice` `1600M` + `curiosity` `64M` + `telemetry` `24M` + collector `24M` = `2,862 MiB <= 2,867 MiB`). Modular cortex scaling (`PR-W6-02`) targets 300K neurons (`5 x 60,000`) strictly within the 4 GB CoolPi budget (`Bin1bU16Col` / `Int4U16Col`, zero Gen-2 profile).
- **Ion conservation:** `M_total_ref[4]` conservation error strictly `<= 1e-9` (target `< 1e-12`; measured `2.850e-14`).
- **DA-STDP & GRN68 parity:** `da_delta` clamped to `[-0.25, +0.25]`, `e_ij` consumed to `0.0` only when `da_stdp_gate != 0`, and per-neuron `homeo_scale` in `[0.5, 1.5]` derived identically from `GRN68` genes `[0..33]` on CPU and Mali.
- **ODR flavour isolation:** `BIOCORE_OCL_MODE` / `flavour.hpp` isolates `biocore_cpu` vs `biocore` symbols and namespaces.
- **Direct Thought-to-Voice (Textless, locked 2026-12-20):** Zero text-string TTS middleman in `light-ai-voice`; Producer A (`Vocos` FP16 on `CORE_2` + NEON iSTFT OLA + `16-64` `100-bin fp16 Mel` bank) and optional Producer B (Companion S2S over UDP with `VoiceProducerArbiter`, `SpeexDSP` AEC, and `< 200 ms` barge-in).
- **Zero-stub / fail-closed policy:** No placeholder stubs, no silent fallbacks, no error-path state mutation, and no post-init heap allocation on RT paths.

## Verified Hardware & SDK Traps (RK3588)

### Mali-G610 OpenCL 3.0 (`libmali g13p0-01eac0`)

- **Double-double (`float2` DD) precision:** Mali-G610 lacks fast FP64; BioCore kernels use `float2` DD arithmetic with `#pragma OPENCL FP_CONTRACT OFF` to prevent FMA contraction from breaking TwoSum/TwoProd and ion conservation.
- **Coherent DMA-BUF import (fail-closed):** `clImportMemoryARM` imports coherent DMA-BUF backing directly without host-copy fallback; verify fence readiness via `SYNC_IOC_FILE_INFO` before GPU consumption.
- **Queue synchronization & ABI cache:** Complete `clFinish` before releasing stack transfer buffers. `ocl_precompile` writes `.bin` artifacts atomically (`temp -> fsync -> rename`); `create_verified_kernel()` fails closed on ABI arg-count mismatch (`kOclTickNeuronKernelArgs = 38u`).
- **Mali EGL (`GpuBoxDrawer`):** Load extensions via `eglGetProcAddress` with whole-token matching (never `strstr`); `sync_cpu()` caps `EGL_KHR_fence_sync` at `350 ms` (`100 ms` + at most 1 retry of `250 ms`).

### RKNN & `rknpu v0.9.8`

- **Cross-process / same-core Kernel Oops (`#329`):** Concurrent `rknpu_submit_ioctl()` on the same core triggers an Oops in `rknpu_job_next`. Production split reserves `CORE_0/1` for `light_ai --pool 2` and `CORE_2` exclusively for `light-ai-voice`; within `light_ai`, `InferencePool::shared_reid_mutex()` (`PiMutex`) guards core 2 sharing only when `--pool 3` or `--core 7` is used standalone.
- **`rknn_dup_context()` & DMA sync:** Duplicate `engines_[1..2]` before `setup_io()`, destroy back-to-front before `engines_[0]`, update `attr.size_with_stride` on dtype change, and call `sync_input_from_device()` (or `sync_input_to_device()` for CPU-written `GenericTensor`) before `rknn_run()`.

### RGA, MPP & RT-Linux

- **RGA (`librga 1.10.6`):** Set explicit color space (`IM_YUV_TO_RGB_BT601_FULL` for JPEG, `Bt601Limited`/`Bt709Limited` for H.264); enforce `dma32` for `RGA2` and dedicated RGB888 aux buffer for crops `< 68 px`; order draw-to-RGA via `GpuBoxDrawer::sync_cpu()`.
- **MPP (`MppDecoder` / `MppH264Decoder`):** Strip task metas on both ports before/after `mpi_->reset()` and release buffer holders before `mpp_destroy()`; use copy-path `mpp_put_packet`, `RK_S64` for `MPP_SET_OUTPUT_TIMEOUT`, and never call blocking `reset()` on the RT frame thread.
- **RT-Linux & toolchain:** `configure_rt_allocator()` before first thread, `mlockall`, `prefault_current_thread_stack(128 KiB)` per RT thread, `SCHED_FIFO | SCHED_RESET_ON_FORK` on A76 (`4-7`), A55 (`0-3`) for I/O/log/ReID/RTSP. GCC 10.2 has no FP `std::from_chars`, `taskset -c` omits `--`, and `a76_slot.sh` runs via `CMAKE_RULE_LAUNCH_COMPILE`.

### Audio Capture & USB Webcam Mic (`ALSA` + Software VAD)

- **Verified CoolPi USB combo webcam/mic:** `card 3: Webcam [Canyon CNS CWC5 Webcam]` (`1bcf:2283` Sunplus UVC + `snd-usb-audio`, USB2 `480M`), alongside onboard `card 2: rockchipes8389`. Runtime packages: `libasound2 1.2.4-1.1+deb11u1`, `libasound2-dev 1.2.4-1.1+deb11u1`, `alsa-utils 1.2.4-1`.
- **HW-VAD absent in DTS:** `/proc/device-tree` has no RK3588 HW-VAD node; software integer VAD (`VadTrigger`) runs on A55 (`0-3`) inside `AlsaCapture` (`plughw:CARD=Webcam,DEV=0` auto-detected from `/proc/asound/cards`, `16 kHz` `S16_LE` `10 ms` period, `4-8` periods `<= 64 KiB` DMA, `dlopen("libasound.so.2")`, `EventFd` wake `< 200 ms`).

## Active Pre-Soak Queue & Next Steps

1. **`PR-AUDIT-05` (Current):** License audit hardening (`strict_core=1` for `light_ai`, 6 Bio-AI tools, `light-ai-fanout`) and SSOT docs sync (`state.md`, `roadmap.md`, `CLAUDE.md`, `board_sdk_and_ops.md`, `THIRD_PARTY_LICENSES.md`).
2. **`PR-STAGE1-FIX` (Next):** Fix Stage-1 training INI caps (`rss_limit_bytes = 2736783360`, calibrated `bias_current_na < 8.0`), Phase 1 `validate_phase_gates()`, `w_curr` `[0.02, 3.8]` saturation check, and post-sleep `ion_drift_max` export guard.
3. **`PR-W5-03` (Final):** Host-PC SSH isolated Dry-Run Gate -> Clean-Genesis Gate -> Stage-1 training (`gen0..gen3`) -> 24h CoolPi RK3588 soak with board quiesced (`aurora-bridge.service` paused/masked).

## Recent PR Log (Control Audit & Wave 6 on `feat/bio-ai`)

| Date | PR / Milestone | Summary |
|---|---|---|
| 2026-12-22 | `PR-AUDIT-05` | `audit_licenses.sh` (`strict_core=1` for `light_ai`, 6 Bio-AI tools, `light-ai-fanout`), `--pool 2` docs sync, `THIRD_PARTY_LICENSES.md`, `state.md`/`roadmap.md` SSOT |
| 2026-12-22 | `PR-AUDIT-04` | `light-ai-curiosity` real pinned-IP HTTPS transport via dynamic OpenSSL 3.x `dlopen`, SNI/X.509 verify, RFC 9112 smuggling guards (`C-01`) |
| 2026-12-22 | `PR-AUDIT-03` | `light-ai-voice` real KWS wake trigger (`C-05`) and Companion S2S playback/arbiter/barge-in wiring (`C-03`) |
| 2026-12-22 | `PR-AUDIT-02` | CoolPi 4 GB `systemd` `MemoryMax`/`MemorySwapMax=0`, `SO_PEERCRED`, SHM `ftruncate` guard, `STORAGE_GUARD_STRICT=1` (`C-02/04/06/07`) |
| 2026-12-22 | `PR-AUDIT-01` | BioCore `AdexTier1` saturation, `ModularCortexEngine` EC clamp/fault-latch, `.bion` v15 strict flags/reserved, Gen-2 profile removal (`B-02..05`, `A-01`) |
| 2026-12-22 | `PR-W6-01` / `PR-W6-02` | Companion S2S wire/jitter/arbiter (`eb22ee3`, `73936df`) and 300K modular cortex scaling engine for CoolPi 4 GB (`ab5ce0c`, `d0f26e2`) |
| 2026-12-22 | `PR-DEBT-01` / `PR-DEBT-02` | Runtime wiring cleanup, test hygiene, and systemd hardening (`075ca21`, `94c8320`) |
| 2026-12-22 | `PR-W5-01` / `PR-W5-02` | End-to-end `BioEngine` runtime daemon wiring (`db4ae2b`) and ops hardening (`5eb867d`, `cc87123`) |
