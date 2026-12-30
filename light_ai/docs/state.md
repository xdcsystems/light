# State Notes (`light_ai` / Aurora Bio-AI)

Single Source of Truth (SSOT) for `feat/bio-ai`. Keep this file strictly under **350 lines**; prune or archive superseded entries on
every PR.

- **Pre-Bio-AI CV history (`#01-#85`, M1-M6):** archived untouched at [`archive/state_master_m1_m6.md`](archive/state_master_m1_m6.md).
- **Roadmap, Wave A/B/C merge & Day-0 DAG:** see [`roadmap.md`](roadmap.md).

## Current Snapshot (`feat/bio-ai` @ `36119bba`, Batch 3 Feature Freeze `393..440`)

### Hardware Platform (Locked: CoolPi RK3588 4 GB LPDDR4X ONLY)

- **Board:** CoolPi Model Plus RK3588 **4 GB LPDDR4X ONLY** (`usable_RAM = 3,891.00 MiB`, 5-daemon cap `2,862 MiB <= 2,867.20 MiB`,
  `MemAvailable >= 600 MiB`, `CmaTotal = 512 MiB`, `CmaFree >= 150 MiB`, `MemorySwapMax=0`, 4x Cortex-A76 + 4x Cortex-A55). Gen-2
  16-32 GB / ROCK 5B+ is **not planned**.
- **Profile A1 (LOCKED):** `16` columns, `300,000` neurons (`E=241,434`, `I=58,566`), `F=1000`, `6 x CompactInt4Csr` +
  `10 x CompactBin1bCsr` (`649.72 MiB`), `EC=91.55 MiB`, fixed `40.34 MiB`, True Stripped RSS `781.61 MiB`,
  `kCoolPiConservativeCortexCapBytes <= 890 MiB`, `W_hot <= 748.5 KiB < 768 KiB`.
- **OS & Kernel:** Debian 11 Bullseye `aarch64` (GCC 10.2 / glibc 2.31, C++17; LAN-only after `2026-08-31` EOL), kernel
  `5.10.226-preempt-memcg` (`CONFIG_MEMCG=y`, `CONFIG_MEMCG_SWAP=y`, `oom=0`, `isolcpus=4-7 nohz_full=4-7 rcu_nocbs=4-7
  irqaffinity=0-3`). RT services require `Slice=light-ai-rt.slice`. Phase 2 BPF (`CONFIG_BPF_SYSCALL`) is DEFERRED.
- **GPU / NPU / Media SDK:** Mali-G610 MC4 r0p0 @ 1.0 GHz (`libmali g13p0-01eac0` / `libmali.so.1.9.0`, OpenCL 3.0), `rknpu v0.9.8`
  (3x NPU cores, 6 TOPS), `librknnrt 2.5.0`, `librga 1.10.6`, `HermanChen/mpp`, `ffmpeg-rockchip 8.1.3`.
- **Verified Base (`36119bba`, GitHub Verified):** 14 Batch 2+ PRs merged, `./scripts/build.sh rc=0` (`668,252` Release + `154,821`
  TSan checks, `0` fail).

### Canonical Process Matrix & Active Targets

| Target | Pinning & RAM Cap | Role & Isolation Contract |
|---|---|---|
| `light_ai` | A76 `4-7`, `1150M` | CV + `BioEngine` + `.bion` A/B + SHM (`Slice=light-ai-rt.slice`, `0 libsqlite3`, `--pool 2`). |
| `light-ai-voice` | A55 `0-3`, `1600M` | Sole `NPU CORE_2` (KWS, DistilHuBERT/Vocos, S2S; zero Zipformer/ShadowAsr), SQLite WAL. |
| `light-ai-telemetry` | A55 `0-3`, `24M` | Read-only HTTP/SSE server (`modules/telemetry/`, ABI v3), zero AI/media/DB/OpenSSL. |
| `light-ai-curiosity` | A55 `0-3`, `64M` | Web foraging (`SO_PEERCRED`, OpenSSL 3.x + `lexbor`), emits `EventCuriosityNovelty`. |
| `aurora-guard` | A55 `0-3`, `24M` | Stage-3/4 fail-closed supervisor (`PR-GUARD-01a..d`), SHM telemetry & memory/thermal watch. |

### Verified RK3588 Hardware Benchmarks (BioCore Mali + Speech RKNN NPU FP16)

| Component | Hardware & Config | Latency | Peak RAM / Faults | Stability & Numerics |
|---|---|---|---|---|
| BioCore Stage 1 | Mali 1.0G + A76 `c4`, `256N/10kS` | `0.675/0.687 ms` | `0/0` faults | `ion_drift=2.85e-14`, `vm=1.89e-5 mV` |
| BioCore Stage 2 | Mali + `640x480` Y8, 10k soak | `0.726/0.749 ms` | `71.6 MiB` (`0` grow) | `ion_drift=2.85e-14`, Mali `0/2496` |
| `DistilHuBERT L2` | NPU `core0` FP16 (`rknn 2.5`) | `35.06 ms` / 1s | `120.2 MiB VmHWM` | `0 NaN/Inf`, 1-thread, `core1+2` free |
| `HuBERT-base L6` | NPU `core0` FP16 (`rknn 2.5`) | `46.14 ms` / 1s | `230.6 MiB VmHWM` | `0 NaN/Inf`, control (`30-50%` spks) |
| `Vocos 24 kHz` | NPU `core0` FP16 (`rknn 2.5`) | `5.29 ms` / clip | `60.7 MiB VmHWM` | `0 NaN/Inf`, `raw_lsd=1.8375 dB` |

### Core Architectural & Biological Invariants

- **Zero physical body & zero cerebellum (locked 2026-12-19):** 48N BG slice `[208, 256)` (`5` channels) governs cognitive,
  attentional, and communicative gating only; masked out from retina current injection on CPU and Mali.
- **Ion conservation & DA-STDP parity:** `M_total_ref[4]` error `<= 1e-9` (`2.850e-14` measured), `#pragma OPENCL FP_CONTRACT OFF`
  (`float2` DD on Mali), `int16 Q2.13 SR` trace ablation passed (`+0.78 pp` vs `fp32`), Mali plasticity kernel verified bug-free
  (`0/2496` open-loop, CPU FP32-twin `5/5`).
- **5 Unconditional Gen-0 Red Lines (Day-0 LRR):** (1) HW/RAM (`cgroup <= 1000 MiB`, `sys <= 2867 MiB`, `swap=0`, `majflt=0`,
  `Oops=0`), (2) Biophysics/Mali (`0 NaN/Inf`, `ion_drift <= 1e-9`, bitwise `repeat-det`, 5-seed `twin-band`), (3) Sensorics
  (`kAudioFlagSelfVoice == 100%`, AEC floor PASS), (4) Consolidation/Autonomy (no 2-night retention drop with `Acquisition PASS`,
  `Seizure Guard == 0`, `GronwallStatus` intact), (5) Operator Readiness (`4/4` fire-drills `2/2` passed).
- **4 Long-Horizon 24/7 Degradation Counters (immutable Day-0 baseline, `telemetry_registry schema_version = 1`):**
  (1) `speech_tag_occupancy_ratio` (relative to `kMaxSpeechTags = 4096`), (2) `vad_novelty_ks_vs_day0` (recalibration never overwrites
  Day-0 baseline), (3) `net_prune` / EWC saturation / SQLite FTS health (`VACUUM` strictly in sleep window), and
  (4) `cortex_fpred_weekly_median_abs_rpe_vs_day0` (slow seasonal/room OOD drift between cortex and `FastPredictor`).
- **Feature Freeze Guards (`K-61`):** `UpgradeFreezeInterlock` blocks/aborts upgrades under active `DegradedFreeze`;
  `UtteranceRateLimiter` enforces monotonic `mono_ns` burst/sustained caps; flux components (`vad_snr_adaptive`, `exp_b_envelope_align`)
  stay `experimental` and mechanically disconnected from acceptance gates until frozen by SHA-256.

## Closed Dead-Ends (DO NOT REPEAT)

1. **Experiment C (legacy MFCC/spectral path):** `FAIL` -- superseded by Experiment C2 (`DistilHuBERT L2` primary).
2. **Banned speech encoders:** `Whisper`, `WavLM`, `mHuBERT-147` (license/scope ban; only Apache-2.0 / MIT allowed).
3. **Exp B dead-ends:** cross-speaker splicing, `xfade_4` (only `xfade_frames in {0, 1, 2}`), `16 -> 24 kHz` upsampling, `boxcar`
   resampling, and raw waveform `np.dot` cross-correlation.
4. **Per-word `log-RMS` alignment inside acceptance gates (`Stage 23/24b/25`):** shifts `lag0` by `56-68` samples (`+0.66 dB`,
   pushing LSD `1.84 -> 2.51-2.62 dB`) and leaves `96-100` samp residual on `lag+-120` even with dead-zone. Diagnostic-only.
5. **Side-chain `300-3400 Hz` bandpass + `medfilt-3` VAD on plosives (`Stage 24`):** strips `<300 Hz` voice-bar (`d/b/g/z`) and
   `>3400 Hz` burst (`t/p/k/s`) and erases 10 ms bursts -> collapses `clean` accuracy `95.8% -> 54-62%`.
6. **Multi-thread `rknpu` / same-core overlap (`Oops #329`) & Mali `cl_khr_command_buffer 0.9.0`:** permanently banned.
7. **Re-debugging Mali plasticity kernel:** proved bug-free (`0/2496` open-loop, CPU FP32-twin `5/5`).

## Verified Methodology & Empirical Findings (`Colab Stages 10-28` & `Alice 001-021`)

- **C2 Speech Encoder & Pooling (`Stages 19-22`):** `DistilHuBERT L2` (`5x256/24` with `5x_onset_vad` weights `[0.35, 0.25, 0.15,
  0.15, 0.10]`) passed `null_p95` on **7/7** stress axes (`clean 90.0%*`, `tempo_1.2x 92.5%*` `+30.0 pp`, `rir_snr10 82.5%` `+17.5 pp`
  over `3x`, `carrier 80.0%`, `snr5 70.0% PASS`), whereas `HuBERT-base L6` failed `null_p95` on `rir_snr10` and `snr5`. Honest
  `Stage 22` duration-control wording: *no evidence of duration leakage consistently across 3 axes (`n=40` per axis, Wilson CI ~+-8
  pp)*; shuffled-slot collapsed `-27.5..-40.0 pp` to `47.5%` chance. Combined `tempo_1.2x + rir_snr10` failed `5/5` on both models
  (honest environment boundary). Priority: `DistilHuBERT L2` full C2 (`>= 24` speakers), `HuBERT-base L6` control (`30-50%`).
- **Session-Noise-Floor VAD (`Stages 24b-27`, `experimental` until live mic validation):** Fullband dual-threshold hysteresis-backtrack
  `session_nf_k18_12_pre20` using fixed `session_noise_floor_rms` from `room_preflight.json` + `lead_quiet >= 50 ms` +
  `min_quiet_frac in [0.15, 0.25]` matches `oracle_exact_crop` ceiling on initial-plosive minimal pairs (`rir_snr10 58.3%` vs `54.2%`
  oracle), yields **`0.0%` word merge (`0/12`)** at `150/350 ms` gaps under `RT60=0.30 s`, holds **`79.2%`** on non-stationary TV
  (`SNR 12 dB`) and whisper (`-15 dB`), and achieves **`100.0%` (`24/24`) fail-closed** on 0-silence clips with **`0.0%` false
  rejects** on `clean`/`snr10`. Role boundary: VAD owns word boundaries only; owner-vs-TV belongs to `teacher_attention_gate`.
- **Exp B Alignment (`Stages 23/24b/25`):** File-level gates use strictly `zero-shift` ground truth (`raw = 1.8375 dB <= 2.00 dB`).
  Live Exp B uses calibration-impulse `session_tract_lag_samples` (`Vocos -> speaker -> room -> mic`) + piecewise-linear
  `lag(mono_ns)` (because `100 ppm` @ `24 kHz` = `144 samp/min`) + `alsa_drift_guard` (`kResyncRequired` -> recalibrate, plus
  active pulse `<= 10 min`). `Stage 25` signed `lag0` histogram (`n=80`): `71.2%` exact `0`, `median = 0.0`, `p95_corr_gain = 0.0355`
  -> diagnostic dead-zone `margin = 0.05`.
- **Live Capture Anti-Confounder Rules (`T5/T6` Speech & `T7` Vision):**
  - **Speech (`T5/T6`):** `room_preflight.json` (`<= 10 min`, `speech_rms - noise_floor >= 30 dB` at `0.5 m` + `3.0 m`, ALSA
    AGC/denoise strictly `OFF` -> `ROOM_FIX_NEEDED`, `xrun==0`, `DC-offset`, voiced-tail `RT60`) before **every** session;
    counterbalanced randomized pair order (`50% A->B / 50% B->A`, seed recorded); pause by measured `RT60` decay to floor (`>= 2-3 s`);
    3-4 anchor words (`|dF0| <= 8-10%`, `|dRMS| <= 3 dB`, `|ddur| <= 20%`, fail -> reject entire session); zero post-filtering on WAVs;
    lexical uniqueness of carrier phrases.
  - **Vision (`T7` Exp D, `/dev/video20`, `exposure <= 30 ms`):** 7 anti-shortcut blocks: `>= 2` hand-entry protocols + object-resting
    clips, `>= 2` backgrounds & `>= 2` scene positions + background cluster check, 30 s empty-scene LED `50/60 Hz` flicker check,
    manual WB + train/test CCT overlap, manual focus/exposure + exposure-vs-class correlation check, balanced distance/angle inside
    BOTH train & test, and operator shadow probe (artificial light only, no window/sun).
- **Operator `"One-Touch"` Audit Log (`telemetry_registry v1` extension):** Append-only 7-field JSONL/WAL with periodic SHA-256:
  `{ts_mono_ns, operator_id, action_code in {STOP_FREEZE, ROLLBACK, RESUME, THAW_STDP, DIGEST_READ}, target, reason_text <= 256B,
  result_code}`.

## Verified Hardware & SDK Traps (RK3588)

### Mali-G610 OpenCL 3.0 (`libmali g13p0-01eac0` / `libmali.so.1.9.0`)

- **Command-buffer ban (LOCKED):** Explicit ban on `cl_khr_command_buffer 0.9.0`; use plain in-order `cl_command_queue` only.
- **Zero-copy buffer ownership:** Mandatory `CL_MEM_ALLOC_HOST_PTR` + `clEnqueueMapBuffer` (or `.clear(); .shrink_to_fit()` after
  upload) to stay within `890 MiB` cortex cap; call `mlockall(MCL_CURRENT)` **before** `>= 1200` warm-up steps with balanced RPE
  `+-0.25`.
- **Coherent DMA-BUF & ABI cache:** `clImportMemoryARM` (fail-closed, `SYNC_IOC_FILE_INFO`); `clFinish` before releasing stack
  transfer buffers; atomic `ocl_precompile`; `create_verified_kernel()` checks `kOclTickNeuronKernelArgs = 38u`; Mali EGL
  `sync_cpu()` caps `EGL_KHR_fence_sync` at `350 ms`.

### RKNN, RGA, MPP, RT-Linux, Boot Seqlock & Audio (`ALSA`)

- **RKNN (`rknpu v0.9.8`):** Concurrent same-core `rknpu_submit_ioctl()` causes Kernel Oops `#329`; split `CORE_0/1` (`light_ai
  --pool 2`) vs `CORE_2` (`light-ai-voice`). Duplicate `engines_[1..2]` before `setup_io()`, destroy back-to-front, and call
  `sync_input_*` before `rknn_run()`.
- **Boot-time Guard Seqlock Race (`402` -> `K-60` `432`):** `ipc::seqlock_read` tight spin (`max_retries = 5u`, ~10 ns) vs single
  `poll_guard_control()` in `BioRuntimeStage::init()` when `has_last_valid_ == false` caused transient `GuardHeartbeatLost = 9` under
  TSan. Fixed in `432` via bounded non-RT startup prime (`<= 50 ms`) with `0` RT sleep/yield and intact `kGuardHeartbeatTimeoutNs =
  500 ms`.
- **RGA (`librga 1.10.6`):** Explicit BT.601/BT.709 color space; `dma32` for `RGA2` and RGB888 aux buffer for crops `< 68 px`; order
  draw-to-RGA via `GpuBoxDrawer::sync_cpu()`.
- **MPP & RT-Linux:** Strip task metas before/after `mpi_->reset()`, release holders before `mpp_destroy()`, `RK_S64` for
  `MPP_SET_OUTPUT_TIMEOUT`, never blocking `reset()` on RT thread. `configure_rt_allocator()`, `mlockall`,
  `prefault_current_thread_stack(128 KiB)`, `SCHED_FIFO | SCHED_RESET_ON_FORK` on A76 `4-7`, `Slice=light-ai-rt.slice`.
- **USB Webcam (`/dev/video20`) & ALSA:** Manual exposure works only while streaming (`<= 30 ms` -> `30 FPS`, `50 ms` -> `20 FPS`).
  HW-VAD absent in DTS; integer `VadTrigger` runs on A55 `0-3` (`16 kHz` `S16_LE` `10 ms` period, `EventFd` wake `< 200 ms`).

## Recent PR Log (`feat/bio-ai`)

| Date | PR / Milestone | Summary |
|---|---|---|
| 2026-12-29 | **Batch 3 Freeze (`393..440`)** | `K-52..K-61` Feature Freeze; `4/4` K-60+K-61 x86 PASS; CoolPi bridge -> Wave A/B/C |
| 2026-12-29 | **Batch 2+ (`36119bba`)** | 14 PRs (`352`, `372..374`, `376..378`, `382..385`, `388..390`); `build.sh` PASS |
| 2026-12-29 | Rec-124/125 Batches | Merged 17 PRs (`325`/`333`/`336`/`340`/`341`/`345`/`348`/`353`/`357..360`/`363`/`366..369`) |
| 2026-12-28 | `PR-STAGE4-01..02` | Merged (`d080334a`): 24h soak harness & Teacher Exam |
| 2026-12-27 | `PR-GUARD-01a..d` / `08ab` | Merged: `aurora-guard` (`24M`), SHM telemetry, Stage-3 E2E supervision & `08ab` |
| 2026-12-22..24 | Gate 0, W7, `PR-INT-01..04` | Profile A1 (`16x300K`), Gini EC, `PREEMPT+MEMCG`, BG arbiter, `VocosRknnBackend` |
