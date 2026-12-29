# State Notes (`light_ai` / Aurora Bio-AI)

Single Source of Truth (SSOT) for `feat/bio-ai`. Keep this file strictly under **350 lines**; prune or archive superseded entries on
every PR.

- **Pre-Bio-AI CV history (`#01-#85`, M1-M6):** archived untouched at [`archive/state_master_m1_m6.md`](archive/state_master_m1_m6.md).
- **Roadmap & active PR queue:** see [`roadmap.md`](roadmap.md).

## Current Snapshot (`feat/bio-ai`, merged `325`/`333`/`341`/`336`/`k27` + 12 Rec-124 PRs incl. `359`/`360`/`348`)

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
- **Active runtime memory guards today:** `preflight_meminfo` (`include/sys/meminfo_preflight.hpp`) runs in `light_ai`
  (`src/main.cpp:77`); `check_lazy_load_budget()` (`src/audio/voice_npu_stage.cpp:148,281`) runs in `light-ai-voice` for lazy
  ASR/TTS load; `aurora-guard` supervises Stage-3/4 runtime memory and telemetry invariants.
- **GPU / OpenCL:** Mali-G610 MC4 r0p0 @ 1.0 GHz, OpenCL 3.0 (`libmali g13p0-01eac0` / `libmali.so.1.9.0`).
- **Media / NPU SDK:** `rknpu v0.9.8` (3x NPU cores, 6 TOPS), `librknnrt 2.5.0`, `librga 1.10.6`, `HermanChen/mpp`,
  `ffmpeg-rockchip 8.1.3`.

### Canonical Process Matrix & Active Targets

| Target | Pinning & RAM Cap | Role & Isolation Contract |
|---|---|---|
| `light_ai` | A76 `4-7`, `1150M` | CV + `BioEngine` + `.bion` A/B + SHM (`Slice=light-ai-rt.slice`, `0 libsqlite3`, `--pool 2`). |
| `light-ai-voice` | A55 `0-3`, `1600M` | Sole `NPU CORE_2` (KWS, Vocos, S2S; `Zipformer` removal pending `346`), WAL. |
| `light-ai-telemetry` | A55 `0-3`, `24M` | Read-only HTTP/SSE server (`modules/telemetry/`, ABI v3), zero AI/media/DB/OpenSSL. |
| `light-ai-curiosity` | A55 `0-3`, `64M` | Web foraging (`SO_PEERCRED`, OpenSSL 3.x + `lexbor`), emits `EventCuriosityNovelty`. |
| `aurora-guard` | A55 `0-3`, `24M` | Stage-3/4 fail-closed supervisor (`PR-GUARD-01a..d`), SHM telemetry & memory/thermal watch. |
| `tools/*` (Core) | Offline / bench | `bion_inspect`, `gen0_seed_writer`, `ocl_precompile`, `biocore_mali_bench`, `training_harness`. |
| `tools/*` (Tier1) | Offline / bench | `adex_tier1_bench`, `adex_bottleneck_parity`, `ec_calib_bench`, `vision_closed_loop_bench`. |
| `tools/*` (Gates) | Offline | `sdr_gate`, `cognitive_kpi_bench` (`06a`), `sleep_retention_gate` (`06b`), `ps01_calib_bench` (gated). |
| Runtime ops | Systemd / util | `scripts/nvme_retention_cleanup.sh` (`PR-SEC-01`), `light-ai-fanout`, `person_jitter`. |

### Verified RK3588 Hardware Benchmarks (`PR-W0-02` / `PR-W0-03`)

Run: `biocore_mali_bench --cache-dir "${TMPDIR:-./build}/biocore_ocl_cache"`, `taskset -c 4`, GPU `1.0 GHz`, CPU4 `2.256 GHz`:

| Stage | Workload | Latency (`p50` / `p99`) | Page Faults | Numerics & Soak Stability |
|---|---|---|---|---|
| Stage 1 | 256N/1280C/10240S, `k=10`, `dt=0.05 ms` | `0.675`/`0.687 ms` | `0/0` | `ion_drift=2.850e-14`, `vm diff=1.891e-05 mV` |
| Stage 2 | 640x480 Y8 DMA-BUF, 10k soak, STDP `/40` | `0.726`/`0.749 ms` | `0/0` | `ion_drift=2.850e-14`, RSS `71580 KiB` (0 grow) |

### Core Architectural & Domain Invariants

- **Zero physical body & zero cerebellum (locked 2026-12-19):** Aurora has no actuators and no cerebellum. The 48N basal ganglia slice
  `[208, 256)` (`5` channels; legacy symbol names `kBgMotorSliceBegin`/`kBgMotorSliceEnd`) governs cognitive, attentional, and
  communicative gating only and is masked out from retina current injection on CPU and Mali.
- **Profile A1 4 GB budget & `int16 Q2.13 SR` trace precision:** `16` columns, `300,000` neurons (`E=241,434`, `I=58,566`), `F=1000`,
  `6 x CompactInt4Csr` + `10 x CompactBin1bCsr` (`649.72 MiB`), `EC=91.55 MiB`, fixed `40.34 MiB`, True Stripped RSS `781.61 MiB`,
  `kCoolPiConservativeCortexCapBytes <= 890 MiB`, `W_hot <= 748.5 KiB < 768 KiB`. 8-seed `int16 Q2.13 SR` ablation passed (`+0.78 pp`
  vs `fp32`, `int16 21M` headroom `+89.73 MiB`). Sum of 5 systemd `MemoryMax` caps: `2,862 MiB <= 2,867.20 MiB`;
  `MemAvailable >= 600 MiB`; `CmaFree >= 150 MiB`.
- **Ion conservation & DA-STDP parity:** `M_total_ref[4]` error `<= 1e-9` (measured `2.850e-14`). `da_delta` clamped to `[-0.25, +0.25]`;
  `e_ij` consumed to `0.0` only when `da_stdp_gate != 0`; `homeo_scale` in `[0.5, 1.5]` identical on CPU and Mali (`GRN68` `[0..33]`).
- **ODR flavour isolation:** `BIOCORE_OCL_MODE` / `flavour.hpp` isolates `biocore_cpu` vs `biocore` symbols and namespaces.
- **Direct Thought-to-Voice (Textless) & No Zipformer/ShadowAsr (locked 2026-12-26):** Zero text-string TTS middleman and zero
  `Zipformer`/`ShadowAsr` (`PR-INT-08` permanently banned; `PR-CLEANUP-NO-ZIPFORMER` `346` approved). Producer A (`Vocos` FP16 on
  `CORE_2` + NEON iSTFT OLA + `16-64` Mel bank) and optional Producer B (Companion S2S over loopback/UDP with `VoiceProducerArbiter`,
  `SpeexDSP` AEC, and `< 200 ms` barge-in).
- **Speech & Vision Experiment Gates (Exps A-D):** Experiment A (`PR-SPEECH-00a`, `333`) accepted and merged; Experiment B packer v4
  (`336` + `366`/`k27` `0644+fsync` merged); Experiment C `INCOMPLETE` pending DistilHuBERT (`340`/`345`/`357`/`358` merged);
  Experiment D capture validator (`363`) merged.
- **Pre-Phase-7 calibration & feedback gates (`359`):** `PR-PS-01` runs a 3-arm (`A: 5120/8192/4096/3072`, `C: 8192/5120/4096/3072`,
  `B: 10240/4096/4096/2048`) DG/CA3 pattern-separation & mossy-gate calibration inside locked `20,480 N` `Col 9 CA3_CA1`
  (`CompactInt4Csr`, `0` RAM growth, paired Phase 1 static `n=1000` -> Phase 2 plastic `n=500`, `M1-M7`, `GO/C/KILL`, Dual-Key gated
  after `PR-SYN-01` and Exps A-D). Macro-connectome calibration verifies `Col 8 EC_MEM` split-stream routing (`V2_IT/ATL_SEM -> LEC`
  "what", `PAR_ATT -> MEC` "where"). Feedback loops (Wave 8 Phase 2 `FastPredictorFeedback`, speech P2 self-voice babble) require a
  mandatory `da_stdp_gate = 0` frozen-core pre-check before enabling plasticity.
- **Extended telemetry & conditional backlog:** `training_harness` / `aurora-guard` / 72h soak track global weight norm `||W||` and BG
  `Ch 0..4` max starvation time (`360` merged); `Phase 3b` checks layer linear decodability (`V2_IT`/`A1_AUD`/`STS_BIND`);
  `cognitive_kpi_bench` adds contour ablations (`STS_BIND`/`FOA`/`FastPredictorFeedback`). EWC-like sleep protection on
  `CompactInt4Csr`/EC and schema-consistent fast consolidation (Tse et al., 2007) stay in conditional Phase 4-7 research backlog.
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
  pre-inference RGA foveated cropping (`resize_to_y8` -> `RetinaTemporalDiff` + `crop_resize`) is deferred to `PR-INT-07/07b`.
- **MPP (`MppDecoder` / `MppH264Decoder`):** Strip task metas before/after `mpi_->reset()`, release holders before `mpp_destroy()`, use
  copy-path `mpp_put_packet`, `RK_S64` for `MPP_SET_OUTPUT_TIMEOUT`, and never call blocking `reset()` on the RT frame thread.
- **RT-Linux & cgroup v2:** `configure_rt_allocator()` before first thread, `mlockall`, `prefault_current_thread_stack(128 KiB)` per RT
  thread, `SCHED_FIFO | SCHED_RESET_ON_FORK` on A76 (`4-7`), `Slice=light-ai-rt.slice` (required when `isolate_rt.sh on` pins
  `system.slice` to `0-3`). GCC 10.2 has no FP `std::from_chars`; `a76_slot.sh` runs via `CMAKE_RULE_LAUNCH_COMPILE`.
- **USB Webcam Mic (`ALSA`):** `card 3: Webcam [Canyon CNS CWC5 Webcam]` (`1bcf:2283`, USB2 `480M`) + onboard `card 2: rockchipes8389`.
  HW-VAD is absent in DTS; software integer `VadTrigger` runs on A55 (`0-3`) inside `AlsaCapture` (`16 kHz` `S16_LE` `10 ms` period,
  `dlopen("libasound.so.2")`, `EventFd` wake `< 200 ms`).

## Active Queue & Next Steps

1. **Merge Remaining Wave 8, Cleanup & Gates Queue:** Merge `374` (`W8-02` Bridge-OK), `W8-03..05`, `346` (no-Zipformer cleanup),
   `370` (`PR-PS-01` bench Bridge-OK), `373` (`PR-INT-09` Bridge-OK), and `376`/`377` (`PR-INT-07`, `Col 8 EC_MEM` + frozen-core gate).
2. **`344` 300K RSS Probe Split & Live Gates:** Complete remaining split `344` parts (`372` `344_0+0b` Bridge-OK; `344a`/`344b` next),
   clean Mali 2000-step run after `ocl_precompile`, Exp B live run, and Exp C SSL/DistilHuBERT supplement pass.
3. **`PR-W5-03` & `PR-W5-04` (Soak & Release):** 72h CoolPi soak (`AC-SOAK-300K`, `aurora-bridge.service` paused, includes `light-ai-voice`
   restart smoke check without `curiosity`), then signed Stage-2/3 300K release.

## Recent PR Log (Wave 7/8 & Gate 0 on `feat/bio-ai`)

| Date | PR / Milestone | Summary |
|---|---|---|
| 2026-12-29 | `370`/`372`/`373`/`374` | Bridge `OK / APPROVE`: `PR-PS-01` bench, `344_0+0b`, `PR-INT-09` fix3, `PR-W8-02` |
| 2026-12-29 | Rec-124 Batch (12 PRs) | Merged: `340`/`345`/`353`/`357`/`358`/`359`/`360`/`363`/`367`/`368`/`369`/`348` |
| 2026-12-29 | `325`/`333`/`341`/`336`/`366` | Merged (Rec-125): `PR-INT-05ab`, Exp A, Mali parity, Exp B v4 + `k27` `0644+fsync` |
| 2026-12-29 | `346`/`349`/`352` (Bridge) | Bridge `OK / APPROVE`: `Zipformer` removal, microdose rollback, 72h soak prep |
| 2026-12-28 | `PR-STAGE4-01..02` | Merged (`d080334a`): 24h soak harness & Teacher Exam (`PR-STAGE4-02` review fixes B1-B3, NB1-NB5) |
| 2026-12-27 | `PR-GUARD-01a..d` / `08ab` | Merged: `aurora-guard` (`24M`), SHM telemetry, Stage-3 E2E supervision & `PR-FIX-08ab` |
| 2026-12-24 | `PR-INT-01..04` | Merged: BG arbiter, `MemoryIndexBridge` (0 `libsqlite3`), `VoiceLatentBank`, `VocosRknnBackend` |
| 2026-12-23 | `PR-W7-01a..06c` / `OPS` | Merged: Profile A1 (`16x300K`), Gini EC (`02c`), KPI/sleep gates, `PREEMPT+MEMCG` |
| 2026-12-22 | `PR-AUDIT-01..05` | Merged: Gate 0 audit (BioCore numerics, systemd/SHM/storage, voice KWS/S2S, HTTPS, licenses) |
