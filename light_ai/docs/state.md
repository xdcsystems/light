# State Notes (`light_ai` / Aurora Bio-AI)

Single Source of Truth (SSOT) for `feat/bio-ai`. Keep this file strictly under **350 lines**; prune or archive superseded entries on
every PR.

- **Pre-Bio-AI CV history (`#01-#85`, M1-M6):** archived untouched at [`archive/state_master_m1_m6.md`](archive/state_master_m1_m6.md).
- **Roadmap & active PR queue:** see [`roadmap.md`](roadmap.md).
- **Learnability probe measurements (`PR-PROBE-01..06d`):** see [`learnability.md`](learnability.md).

## Current Snapshot (`feat/bio-ai`, post-Gate 0 & Wave 7 `PR-W7-01a..06c`, `PR-OPS-01`, `PR-SEC-01`)

### Hardware Platform (Locked: CoolPi RK3588 4 GB LPDDR4X ONLY)

- **Board:** CoolPi Model Plus RK3588 **4 GB LPDDR4X ONLY** (`usable_RAM = 3,891.00 MiB`, 5-daemon cap `2,862 MiB <= 2,867.20 MiB`,
  `MemAvailable >= 600 MiB`, `CmaTotal = 512 MiB`, `CmaFree >= 150 MiB`, 0 disk swap, `MemorySwapMax=0`, 4x Cortex-A76 + 4x Cortex-A55).
  Gen-2 16-32 GB / ROCK 5B+ is **not planned**.
- **Profile A1 (LOCKED):** `16` columns, `300,000` neurons (`E=241,434`, `I=58,566`), `F=1000`, `6 x CompactInt4Csr` +
  `10 x CompactBin1bCsr` (`649.72 MiB`), `EC=91.55 MiB`, fixed `40.34 MiB`, True Stripped RSS `781.61 MiB`,
  `kCoolPiConservativeCortexCapBytes <= 890 MiB`, `W_hot <= 748.5 KiB < 768 KiB`.
- **OS & Toolchain (Risk #21):** Debian 11 Bullseye `aarch64`, GCC 10.2 / glibc 2.31, C++17. Debian 11 LTS reached EOL on
  `2026-08-31`; CoolPi stays LAN-only (no inbound internet) pending separate OS migration.
- **Kernel & RT isolation:** `5.10.226-preempt-memcg`, `isolcpus=4-7 nohz_full=4-7 rcu_nocbs=4-7 irqaffinity=0-3`. RT services must
  set `Slice=light-ai-rt.slice` under cgroup v2 when `isolate_rt.sh on` restricts `system.slice` to `0-3`.
- **Memory caps enforced (Phase 1):** `PR-OPS-KERNEL` Phase 1 kernel `5.10.226-preempt-memcg` (`CONFIG_MEMCG=y`, `CONFIG_MEMCG_SWAP=y`)
  enforces systemd `MemoryMax` (`1150M/1600M/64M/24M/24M`) and `MemorySwapMax=0` (`oom=0`); Phase 2 BPF (`CONFIG_BPF_SYSCALL`) is DEFERRED.
- **Active runtime memory guards today:** `preflight_meminfo` (`include/sys/meminfo_preflight.hpp`) runs only in `light_ai`
  (`src/main.cpp:77`); `check_lazy_load_budget()` (`src/audio/voice_npu_stage.cpp:148,281`) runs in `light-ai-voice` only for lazy
  ASR/TTS load; `light-ai-curiosity` and `light-ai-telemetry` currently have no memory preflight checks.
- **GPU / OpenCL:** Mali-G610 MC4 r0p0 @ 1.0 GHz, OpenCL 3.0 (`libmali g13p0-01eac0` / `libmali.so.1.9.0`).
- **Media / NPU SDK:** `rknpu v0.9.8` (3x NPU cores, 6 TOPS), `librknnrt 2.5.0`, `librga 1.10.6`, `HermanChen/mpp`,
  `ffmpeg-rockchip 8.1.3`.

### Canonical Process Matrix & Active Targets

| Target | Pinning & RAM Cap | Role & Isolation Contract |
|---|---|---|
| `light_ai` | A76 `4-7`, `1150M` | CV + `BioEngine` + `.bion` A/B + SHM (`Slice=light-ai-rt.slice`, `0 libsqlite3`, `--pool 2`). |
| `light-ai-voice` | A55 `0-3`, `1600M` | Sole `NPU CORE_2` owner (KWS/ASR, textless Vocos, S2S), ALSA/VAD `< 200 ms`, SQLite WAL. |
| `light-ai-telemetry` | A55 `0-3`, `24M` | Read-only HTTP/SSE server (`modules/telemetry/`, ABI v3), zero AI/media/DB/OpenSSL. |
| `light-ai-curiosity` | A55 `0-3`, `64M` | Web foraging (`SO_PEERCRED`, OpenSSL 3.x + `lexbor`), emits `EventCuriosityNovelty`. |
| `tools/*` (Core) | Offline / bench | `bion_inspect`, `gen0_seed_writer`, `ocl_precompile`, `biocore_mali_bench`, `training_harness`. |
| `tools/*` (Tier1) | Offline / bench | `adex_tier1_bench`, `adex_bottleneck_parity`, `ec_calib_bench`, `vision_closed_loop_bench`. |
| `tools/*` (Wave7) | Offline / gate | `sdr_gate`, `cognitive_kpi_bench` (`PR-W7-06a`), `sleep_retention_gate` (`PR-W7-06b`). |
| Runtime ops | Systemd / util | `scripts/nvme_retention_cleanup.sh` (`PR-SEC-01`), `light-ai-fanout`, `person_jitter`. |

### Verified RK3588 Hardware Benchmarks (`PR-W0-02` / `PR-W0-03`)

Run: `biocore_mali_bench --cache-dir "${TMPDIR:-./build}/biocore_ocl_cache"`, `taskset -c 4`, GPU `1.0 GHz`, CPU4 `2.256 GHz`:

| Stage | Workload | Latency (`p50` / `p99`) | Page Faults | Numerics & Soak Stability |
|---|---|---|---|---|
| Stage 1 | 256N/1280C/10240S, `k=10`, `dt=0.05 ms` | `0.675`/`0.687 ms` | `0/0` | `ion_drift=2.850e-14`, `vm diff=1.891e-05 mV` |
| Stage 2 | 640x480 Y8 DMA-BUF, 10k soak, STDP `/40` | `0.726`/`0.749 ms` | `0/0` | `ion_drift=2.850e-14`, RSS `71580 KiB` (0 grow) |

Rerun on 2026-12-25, commit `f8cb938` (same tree as merge `edb7899`), 3 runs with settled temperature (about 40 C), bridge stopped, all
`RESULT: PASS failures=0`, `0/0` page faults, `ion_drift=2.850e-14`, 0 RSS growth, `dmesg` clean:

| Run | Stage 1 `p50`/`p99` | Stage 1 + STDP `/40` `p50`/`p99` | CPU `p50`/`p99` | Stage 2 10k soak `p50`/`p99`/max |
|---|---|---|---|---|
| 1 | `0.657`/`0.674 ms` | `0.649`/`0.673 ms` | `2.917`/`2.928 ms` | `0.718`/`0.738`/`1.190 ms` |
| 2 | `0.654`/`0.672 ms` | `0.652`/`0.676 ms` | `2.913`/`2.927 ms` | `0.720`/`0.741`/`1.011 ms` |
| 3 | `0.656`/`0.673 ms` | `0.650`/`0.673 ms` | `2.913`/`2.927 ms` | `0.718`/`0.738`/`1.017 ms` |

Second rerun on 2026-12-25 before the probe branch was merged, commit `d230b81` (same tree as merge `4145ec6`), same procedure (39-40 C),
all `RESULT: PASS failures=0`, `0/0` page faults on the stepping thread, `ion_drift=2.850e-14`, `dmesg` clean:

| Run | Stage 1 `p50`/`p99` | Stage 1 + STDP `/40` `p50`/`p99` | CPU `p50`/`p99` | Stage 2 10k soak `p50`/`p99`/max |
|---|---|---|---|---|
| 1 | `0.662`/`0.676 ms` | `0.640`/`0.673 ms` | `2.911`/`2.921 ms` | `0.707`/`0.740`/`2.383 ms` |
| 2 | `0.662`/`0.677 ms` | `0.650`/`0.676 ms` | `2.907`/`2.920 ms` | `0.709`/`0.738`/`2.389 ms` |
| 3 | `0.658`/`0.666 ms` | `0.652`/`0.671 ms` | `2.910`/`2.922 ms` | `0.708`/`0.735`/`2.299 ms` |

The Stage 2 maximum is about twice that of the first rerun in all three runs. The gate limits `p99` only; the cause was not investigated.

On `f8cb938`: `rga2_smoke` PASS (250 iterations). Live run with the camera, `--pool 2 --bio`, 10 s checkpoints: 1846 frames in 74.4 s
(24.8 FPS), 8 `.bion` checkpoints, no warnings, no new `dmesg` lines. The first attempt did not start (`SHM owner UID mismatch`): a root
run cannot open `/dev/shm/light_ai_core_ipc_v1` left by the `light-ai-core` service; the rerun used a private `/dev/shm`.

### Core Architectural & Domain Invariants

- **Zero physical body & zero cerebellum (locked 2026-12-19):** Aurora has no actuators and no cerebellum. The 48N basal ganglia slice
  `[208, 256)` (`5` channels; legacy symbol names `kBgMotorSliceBegin`/`kBgMotorSliceEnd`) governs cognitive, attentional, and
  communicative gating only and is masked out from retina current injection on CPU and Mali.
- **Profile A1 4 GB budget:** `16` columns, `300,000` neurons (`E=241,434`, `I=58,566`), `F=1000`, `6 x CompactInt4Csr` +
  `10 x CompactBin1bCsr` (`649.72 MiB`), `EC=91.55 MiB`, fixed `40.34 MiB`, True Stripped RSS `781.61 MiB`,
  `kCoolPiConservativeCortexCapBytes <= 890 MiB`, `W_hot <= 748.5 KiB < 768 KiB`. Sum of 5 systemd `MemoryMax` caps:
  `1150M + 1600M + 64M + 24M + 24M = 2,862 MiB <= 2,867.20 MiB`; `MemAvailable >= 600 MiB`; `CmaFree >= 150 MiB`.
- **Ion conservation & DA-STDP parity:** `M_total_ref[4]` error `<= 1e-9` (measured `2.850e-14`). `da_delta` clamped to `[-0.25, +0.25]`;
  `e_ij` consumed to `0.0` only when `da_stdp_gate != 0` (CPU since `PR-FIX-06c`: only at non-zero RPE; Mali
  kernel unchanged); `homeo_scale` in `[0.5, 1.5]` identical on CPU and Mali (`GRN68` `[0..33]`).
- **ODR flavour isolation:** `BIOCORE_OCL_MODE` / `flavour.hpp` isolates `biocore_cpu` vs `biocore` symbols and namespaces.
- **Direct Thought-to-Voice (Textless):** Zero text-string TTS middleman in `light-ai-voice`; Producer A (`Vocos` FP16 on `CORE_2` +
  NEON iSTFT OLA + `16-64` Mel bank) and optional Producer B (Companion S2S over loopback/UDP with `VoiceProducerArbiter`, `SpeexDSP`
  AEC, and `< 200 ms` barge-in).
- **Wave 7 verification & ops gates:** `cognitive_kpi_bench` (`PR-W7-06a`, AX-12 / DMS / Monsell gates), `sleep_retention_gate`
  (`PR-W7-06b`, `abs_recall_floor >= 0.70`, `n >= 200` held-out episodes, `0`-ULP KWS abort), and `scripts/nvme_retention_cleanup.sh`
  (`PR-SEC-01`, runtime NVMe TTL/quota timer separate from build-time `storage_guard.sh`).
- **Zero-stub / fail-closed policy:** No placeholder stubs, no silent fallbacks, no error-path state mutation, and zero post-init heap
  allocations on RT paths.

## Verified Hardware & SDK Traps (RK3588)

### Mali-G610 OpenCL 3.0 (`libmali g13p0-01eac0` / `libmali.so.1.9.0`)

- **Command-buffer ban (LOCKED):** Explicit ban on `cl_khr_command_buffer 0.9.0`; use plain in-order `cl_command_queue` only.
- **Zero-copy buffer ownership:** Mandatory zero-copy `CL_MEM_ALLOC_HOST_PTR` + `clEnqueueMapBuffer` (or explicit host-vector drop via
  `.clear(); .shrink_to_fit()` after upload) to stay within the `890 MiB` cortex cap.
- **RT lock & warm-up ordering:** Under `libmali.so.1.9.0`, call `mlockall(MCL_CURRENT)` **before** `>= 1200` warm-up steps
  (`kStage2WarmupSteps * 3`) with balanced RPE `+-0.25` to prevent post-warmup page faults and STDP drift.
- **Double-double (`float2` DD) precision:** Mali-G610 lacks fast FP64; BioCore kernels use `float2` DD with `#pragma OPENCL FP_CONTRACT
  OFF` so FMA contraction never breaks TwoSum/TwoProd or ion conservation.
- **Coherent DMA-BUF & ABI cache:** `clImportMemoryARM` imports coherent DMA-BUF directly (fail-closed, check `SYNC_IOC_FILE_INFO`).
  Complete `clFinish` before releasing stack transfer buffers; `ocl_precompile` writes `.bin` atomically; `create_verified_kernel()`
  fails closed on arg-count mismatch (`kOclTickNeuronKernelArgs = 38u`).
- **Mali EGL (`GpuBoxDrawer`):** Whole-token extension matching via `eglGetProcAddress`; `sync_cpu()` caps `EGL_KHR_fence_sync` at
  `350 ms` (`100 ms` + at most 1 retry of `250 ms`).

### RKNN & `rknpu v0.9.8`

- **Cross-process / same-core Kernel Oops (`#329`):** Concurrent `rknpu_submit_ioctl()` on the same core triggers an Oops in
  `rknpu_job_next`. Production split reserves `CORE_0/1` for `light_ai --pool 2` and `CORE_2` exclusively for `light-ai-voice`.
- **`rknn_dup_context()` & DMA sync:** Duplicate `engines_[1..2]` before `setup_io()`, destroy back-to-front before `engines_[0]`,
  update `attr.size_with_stride` on dtype change, and call `sync_input_from_device()` (or `sync_input_to_device()` for CPU-written
  `GenericTensor`) before `rknn_run()`.

### RGA, MPP, RT-Linux & Audio (`ALSA` + Software VAD)

- **RGA (`librga 1.10.6`):** Explicit color space (`IM_YUV_TO_RGB_BT601_FULL` for JPEG, `Bt601Limited`/`Bt709Limited` for H.264);
  `dma32` for `RGA2` and dedicated RGB888 aux buffer for crops `< 68 px`; order draw-to-RGA via `GpuBoxDrawer::sync_cpu()`.
- **FOA (`FoaController` in `pipeline.cpp`):** Telemetry-only post-inference (`step_foa_from_frame` runs in `publish_oldest` using
  current-frame detections/tracks and real 8x8 sparse BT.601 `frame_luma` over `view.lb` with read-only `DmaSync`+`cache_drop`);
  pre-inference RGA foveated cropping (`resize_to_y8` -> `RetinaTemporalDiff` + `crop_resize`) is deferred to `PR-INT-*`.
- **MPP (`MppDecoder` / `MppH264Decoder`):** Strip task metas before/after `mpi_->reset()`, release holders before `mpp_destroy()`, use
  copy-path `mpp_put_packet`, `RK_S64` for `MPP_SET_OUTPUT_TIMEOUT`, and never call blocking `reset()` on the RT frame thread.
- **RT-Linux & cgroup v2:** `configure_rt_allocator()` before first thread, `mlockall`, `prefault_current_thread_stack(128 KiB)` per RT
  thread, `SCHED_FIFO | SCHED_RESET_ON_FORK` on A76 (`4-7`), `Slice=light-ai-rt.slice` (required when `isolate_rt.sh on` pins
  `system.slice` to `0-3`). GCC 10.2 has no FP `std::from_chars`; `a76_slot.sh` runs via `CMAKE_RULE_LAUNCH_COMPILE`.
- **USB Webcam Mic (`ALSA`):** `card 3: Webcam [Canyon CNS CWC5 Webcam]` (`1bcf:2283`, USB2 `480M`) + onboard `card 2: rockchipes8389`.
  HW-VAD is absent in DTS; software integer `VadTrigger` runs on A55 (`0-3`) inside `AlsaCapture` (`16 kHz` `S16_LE` `10 ms` period,
  `dlopen("libasound.so.2")`, `EventFd` wake `< 200 ms`).

## Active Queue & Next Steps

1. **`PR-INT-05..N` (Next, `01-04` done) -> `PR-W8-01..05` (Wave 8):** Wave 7 binary wiring (incl. `MppClipEncoder`, Y8 retina / FOA)
   and Wave 8 hybrid fast predictor (`CORE_2` + C++17 online head) strictly before 72h soak.
2. **`PR-W5-03` & `PR-W5-04` (Soak & Release):** 72h CoolPi soak (`AC-SOAK-300K`, `aurora-bridge.service` paused, includes `light-ai-voice`
   restart smoke check without `curiosity`), then signed Stage-2/3 300K release.

## Recent PR Log (Gate 0 & Wave 7 on `feat/bio-ai`)

| Date | PR / Milestone | Summary |
|---|---|---|
| 2026-12-25 | `PR-FIX-06d` | Core replaces its own unused shared-memory segment of another size (lifetime `flock`, inode check) and refuses to start when the configured seed genome is missing (merge `a2e86c3`) |
| 2026-12-25 | Smoke Gate, part 1 | PASS on the board with the installed `4145ec6` services and a temporary state: start of all four units, sleep after 60 s of rest, slot write, paired eMMC backup, restore from the backup after slot loss, clean stops, 0 restarts, 24.9 FPS, `dmesg` clean. First attempt stopped on a stale 32 KiB `CoreIpcShm` segment (now 40 KiB), fix in `PR-FIX-06d`. Part 2 (sound, S2S, AEC, barge-in) is open |
| 2026-12-25 | `PR-VOCOS-01` | Vocos fed with 27 + 16 + 27 mel frames, one `CORE_2` call per 16 hops; NPU `p99` 5.33 ms of 10.67 ms (merge `161333c`) |
| 2026-12-25 | `PR-PROBE-02..06d` merge | Probe tools, opt-in probe settings in the CPU backend, probe and Vocos tools added to the lint and tidy lists (merge `4145ec6`) |
| 2026-12-25 | `PR-SMOKE-01` | Voice daemon and stress gate without a KWS model; `tools/vocos_npu_smoke` (merge `edb7899`) |
| 2026-12-25 | `PR-FIX-06c` | Single-use social reward, `e_ij` kept at zero RPE on CPU, eMMC backup directories and templates |
| 2026-12-25 | `PR-FIX-06b` | Async `.bion` checkpoint worker, thermal/sleep decoupling, motion-based sleep inactivity |
| 2026-12-24 | `PR-PROBE-01..06d` | Learnability probe (merged 2026-12-25, `4145ec6`): P1-P3 pass with Variant V, P4 with context; learning probe passes on two seeds, random-dopamine control shows no effect (2026-12-25) |
| 2026-12-24 | `PR-INT-03` | Wire `VoiceLatentBank` Producer A (`--latent-bank`, `CuratorDirective` IPC, arbiter & barge-in) |
| 2026-12-24 | `PR-INT-02` | Wire `MemoryIndexBridge` into `BioRuntimeStage` (`light_ai`, 0 `libsqlite3`, 2-phase remap IPC) |
| 2026-12-24 | `PR-INT-01` | Wire `bg_cognitive_arbiter_step` + `SbfTimingState` into `BioRuntimeStage` (STN/ACC brake, 0 ABI) |
| 2026-12-24 | `PR-FIX-05b` | Real sparse BT.601 `frame_luma` in `pipeline.cpp` + explicit telemetry-only FOA status |
| 2026-12-24 | `PR-FIX-05a` | Curiosity HTML sanitizer suppressed-tag fix + RFC 3986 relative/protocol-relative redirects |
| 2026-12-25 | `PR-OPS-02`, `PR-OPS-03` (board deploy) | Retention script, 24M unit and timer installed (first run `Result=success`); state directory on NVMe; OpenSSL 3.5.10 in `/opt/light_ai/deps`, `audit_licenses.sh` PASS, `curiosity` suite 371 checks / 0 failed. Service binaries and units updated to `4145ec6` the same day, previous files kept for rollback, voice runs without `--kws-model` through a local drop-in; services not started yet |
| 2026-12-24 | `PR-OPS-03` | Isolated OpenSSL 3.5 LTS (`--only openssl3`, `--openssldir=/etc/ssl`), `audit_licenses.sh` & tests |
| 2026-12-24 | `PR-OPS-02` | Soak drop-in `10-local-soak.conf.example`, NVMe retention deploy runbook & `MemoryMax=24M` |
| 2026-12-24 | `PR-FIX-04b` | Real `biocore_time_scale` (`bio_dt_ms / wall_step_ms`, `0.025f` at 50 Hz) + unit test |
| 2026-12-24 | `PR-FIX-04a` | Real `da_delta`/`run_slow_stdp` + `da_stdp_gate`, sleep `prune_streak`/scheduler & eMMC backup IPC |
| 2026-12-23 | `PR-FIX-03b` | Full-duplex `SpeexAec` wiring (`aec_ref_ring` <- `AlsaPlaybackSink`), `compute_erle_db` & post-AEC barge-in |
| 2026-12-23 | `PR-FIX-03a` | KWS tensor contract fail-closed guard (`dims`/`type`/`size`), FP16/FP32 decode & Mel-80 ring |
| 2026-12-23 | `PR-FIX-02b` | Fixed-grid 20 ms S2S playout (`+= 20 ms`, resync `> 60 ms`) & fail-closed `--s2s-key-file` |
| 2026-12-23 | `PR-OPS-KERNEL` | Phase 1 `5.10.226-preempt-memcg` (`CONFIG_MEMCG=y`, GPU 10k PASS) accepted; Phase 2 BPF DEFERRED |
| 2026-12-23 | `PR-FIX-02a` | Voice ALSA capture drain budget & poll cadence fix in `main_voice.cpp` |
| 2026-12-23 | `PR-FIX-01` | systemd `ProtectClock=no` (core/voice), `RuntimeDirectoryPreserve=yes` (curiosity), MEMCG/BPF kernel facts |
| 2026-12-23 | `PR-W7-02c` | Clean Gini EC allocator (`[0.22, 0.38]`, 6 Rich-Club hubs) + `ec_calib_bench` |
| 2026-12-23 | `PR-W7-06c` | Stage-2/3 training INIs (`phase3a..phase7`), Risk #22 cleanup, Profile A1 & Wave 7 SSOT sync |
| 2026-12-23 | `PR-W7-06a/06b` | `cognitive_kpi_bench` (AX-12/DMS/Monsell) & `sleep_retention_gate` (`>= 0.70`, `n >= 200`) |
| 2026-12-23 | `PR-SEC-01` | `scripts/nvme_retention_cleanup.sh` runtime NVMe TTL/quota timer (separate from `storage_guard.sh`) |
| 2026-12-23 | `PR-OPS-01` | `Slice=light-ai-rt.slice` cgroup v2 RT isolation & Mali `mlockall`/warmup ordering |
| 2026-12-23 | `PR-W7-03..05` | Stage-2/3 runtime wiring, `MemoryIndexBridge`, cross-modal STS/ATL, PBWM & voice/curiosity gates |
| 2026-12-23 | `PR-W7-01a..02a` | Profile A1 (`16x300K`, `F=1000`, `<= 890 MiB`), v16r3 sidecar (`02b` quarantined -> `02c`) |
| 2026-12-22 | `PR-STAGE1-FIX` | Stage-1 training INI caps (`rss_limit_bytes = 2736783360`), Phase 1 gates & post-sleep export guard |
| 2026-12-22 | `PR-AUDIT-01..05` | Gate 0 control audit: BioCore numerics, systemd/SHM/storage, voice KWS/S2S, curiosity HTTPS, licenses |
