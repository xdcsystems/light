# State Notes (`light_ai` / Aurora Bio-AI)

Single Source of Truth (SSOT) for `feat/bio-ai`. Keep this file strictly under **350 lines**; prune or archive superseded entries on
every PR.

- **Pre-Bio-AI CV history (`#01-#85`, M1-M6):** archived untouched at [`archive/state_master_m1_m6.md`](archive/state_master_m1_m6.md).
- **Roadmap, Wave A/B/C merge & Day-0 DAG:** see [`roadmap.md`](roadmap.md).

## Current Snapshot (`feat/bio-ai` @ `241f9719`, `/opt` Live + P2b + `NPU CORE_2` Verified)

### Hardware Platform (Locked: CoolPi RK3588 4 GB LPDDR4X ONLY)

- **Board:** CoolPi Model Plus RK3588 **4 GB LPDDR4X ONLY** (`usable_RAM = 3,891.00 MiB`, 6-unit cap `1,918 MiB <= 2,867.20 MiB`
  after P0 `light-ai-voice` `1600M -> 640M`, `MemAvailable >= 600 MiB`, `CmaTotal = 512 MiB`, `CmaFree >= 150 MiB`,
  `MemorySwapMax=0`, 4x Cortex-A76 + 4x Cortex-A55). Gen-2 16-32 GB / ROCK 5B+ is **not planned**.
- **Profile A1 (LOCKED):** `16` columns, `300,000` neurons (`E=241,434`, `I=58,566`), `F=1000`, `6 x CompactInt4Csr` +
  `10 x CompactBin1bCsr` (`649.72 MiB`), `EC=91.55 MiB`, fixed `40.34 MiB`, True Stripped RSS `781.61 MiB`,
  `kCoolPiConservativeCortexCapBytes <= 890 MiB`, `W_hot <= 748.5 KiB < 768 KiB`.
- **OS & Kernel:** Debian 11 Bullseye `aarch64` (`systemd 247`, GCC 10.2 / glibc 2.31, C++17; LAN-only after `2026-08-31` EOL),
  kernel `5.10.226-preempt-memcg` (`CONFIG_PAGE_COUNTER=y`, `CONFIG_MEMCG=y`, `CONFIG_MEMCG_SWAP=y`, `CONFIG_MEMCG_KMEM=y`,
  `oom=0`, `isolcpus=4-7 nohz_full=4-7 rcu_nocbs=4-7 irqaffinity=0-3`). RT services require `Slice=light-ai-rt.slice`.
  **Phase 2 BPF (`CONFIG_BPF_SYSCALL=y`, `CONFIG_CGROUP_BPF=y`) is DEFERRED** -- `RestrictAddressFamilies=`, `DeviceAllow=`, and
  `IPAddressDeny=` do not have cgroup-BPF enforcement until Phase 2; **all memory controls work on Phase 1**.
- **GPU / NPU / Media SDK:** Mali-G610 MC4 r0p0 @ 1.0 GHz (`libmali g13p0-01eac0` / `libmali.so.1.9.0`, OpenCL 3.0), `rknpu v0.9.8`
  (3x NPU cores, 6 TOPS), `librknnrt 2.5.0`, `librga 1.10.6`, `HermanChen/mpp`, `ffmpeg-rockchip 8.1.3`.
- **Verified Base (`241f9719`, CoolPi `/opt` Deployed):** Batch 3 + P0..P2a + PR 456 (`e0b4ed15`) + `/opt` deploy (`8584e00d`,
  `e6a64584`, `52/52` tests) + P2b (`241f9719`, `25/25` tests) merged cleanly (`rules-lint 596/0`). `/opt/light_ai/bin` runs 11
  Release binaries (`e6a64584`, `DT_RPATH=/opt/light_ai/deps/lib`, `0 RUNPATH`) + `/opt/light_ai/models/kws_mel80_slovo_t96_fp16.rknn`.
- **Single 72h Soak Policy (Owner Directive 2026-12-30):** Day-0 runs the 6h rehearsal `T4` (`394/405`), then proceeds directly to
  `Phase 0-7` training (`gen-0 -> gen-8`), followed by a single final 72h release soak (`PR-W5-03 / AC-SOAK-300K`) after `Phase 7`.

### Canonical Process Matrix & Active Targets (6-Unit Sum `1,918 MiB <= 2,867.20 MiB`)

| Target | Pinning & RAM Cap | Role & Isolation Contract |
|---|---|---|
| `light_ai` | A76 `4-7`, `1150M` | CV + `BioEngine` + `.bion` A/B (`light-ai-rt.slice`, `0 sqlite`, `pool=2`). |
| `light-ai-voice` | A55 `0-3`, `640M` | Sole `NPU CORE_2` (KWS `slovo_t96`, DistilHuBERT/Vocos, S2S), WAL. |
| `light-ai-curiosity` | A55 `0-3`, `64M` (`H=52M`) | Web foraging (`SO_PEERCRED`, OpenSSL 3.5 + `lexbor`). |
| `light-ai-telemetry` | A55 `0-3`, `24M` (`H=20M`) | Read-only HTTP/SSE (`modules/telemetry/`, ABI v3), no AI/DB/SSL. |
| `light-ai-nvme-retention` | A55 `0-3`, `24M` (`H=20M`) | NVMe cleanup timer (replaces `light-ai-collector`), `OOMPolicy=stop`. |
| `aurora-guard` | A55 `0-3`, `16M` | Fail-closed supervisor (`PR-GUARD-01a..d`), SHM/memory/thermal watch. |
| `aurora-train` | `0-7`, `1150M` (`H=1050M`) | Offline training (conflicts w/ core+voice; guard cap `1000 MiB`). |

### Verified RK3588 Hardware Benchmarks (BioCore Mali + Speech RKNN NPU FP16)

| Component | Hardware & Config | Latency | Peak RAM / Faults | Stability & Numerics |
|---|---|---|---|---|
| BioCore Stage 1 | Mali 1.0G + A76 `c4`, `256N/10kS` | `0.675/0.687 ms` | `0/0` faults | `ion_drift=2.85e-14`, `vm=1.89e-5 mV` |
| BioCore Stage 2 | Mali + `640x480` Y8, 10k soak | `0.726/0.749 ms` | `71.6 MiB` (`0` grow) | `ion_drift=2.85e-14`, Mali `0/2496` |
| `DistilHuBERT L2` | NPU `CORE_2` FP16 (`rknn 2.5`, A55) | `37.33/37.73 ms` | `156.4 MiB` (`+129.9`) | `0 NaN/Inf`, `dmesg=0`, `40.7 C` |
| `Vocos 24 kHz t43` | NPU `CORE_2` FP16 (`rknn 2.5`, A55) | `6.21/6.60 ms` | `97.1 MiB` (`+70.6`) | `0 NaN/Inf`, `dmesg=0`, `<= 10 ms` |
| `Vocos t1` C++ | `vocos_npu_smoke` `CORE_2` (`e6a64584`) | `2.86/3.01 ms` | `34.7 MiB`, `CMA 450M` | `PASS`, `0` err/NaN, `<= 10.67 ms` |
| `KWS slovo_t96` | NPU `CORE_2` FP16 (`tk 2.5.0`, A55) | `1.29/1.63 ms` | `43.7 MiB` (`+17.0`) | `0 NaN/Inf`, live in `/opt/models` |
| `HuBERT-base L6` | NPU `core0` FP16 (`rknn 2.5`) | `46.14 ms` / 1s | `230.6 MiB VmHWM` | `0 NaN/Inf`, control (`30-50%` spks) |

*Note:* `CORE_2` Python runs include `26.5 MiB` Python/NumPy base RSS; `p50/p99` shown (`vocos_npu_smoke` shows `npu/npu+istft p99`).

### Known Open Gaps (Tracked Post-`241f9719`)

- **C++ Batch 3 guards (P1c):** `BgAutonomyGuard` + `NightlySleepFsm` are wired into `BioRuntimeStage` (`b36cf3e0`, P1a DONE);
  only `TeacherAttentionGate` remains open pending AV-sync/SNR fields in `CuratorInput`.
- **Residual Zipformer/ShadowAsr symbols (P1b):** `voice_sdr_zipformer.*`, `SprtCadenceMode::ZipformerChunk160Ms`, and comments in
  `vision_latent_sdr.hpp` / `vision_microbench.cpp` remain for P1b cleanup (`phase6_voice_dialogue_curiosity.ini` fixed in P0).
- **Auxiliary memory preflight:** `preflight_meminfo()` remains open in `light-ai-curiosity` and `light-ai-telemetry`.

### Core Architectural & Biological Invariants

- **Zero physical body & zero cerebellum (locked 2026-12-19):** 48N BG slice `[208, 256)` (`5` channels) governs cognitive,
  attentional, and communicative gating only; masked out from retina current injection on CPU and Mali.
- **Ion conservation & DA-STDP parity:** `M_total_ref[4]` error `<= 1e-9` (`2.850e-14` measured), `#pragma OPENCL FP_CONTRACT OFF`
  (`float2` DD on Mali), `int16 Q2.13 SR` trace ablation passed (`+0.78 pp` vs `fp32`), Mali plasticity kernel verified bug-free
  (`0/2496` open-loop, CPU FP32-twin `5/5`).
- **5 Unconditional Gen-0 Red Lines (Day-0 LRR `T8`):** (1) HW/RAM (`cgroup <= 1000 MiB`, `sys <= 2867 MiB`, `swap=0`, `majflt=0`,
  `Oops=0`), (2) Biophysics/Mali (`0 NaN/Inf`, `ion_drift <= 1e-9`, bitwise `repeat-det`, 5-seed `twin-band`), (3) Sensorics
  (`kAudioFlagSelfVoice == 100%`, AEC floor PASS), (4) Consolidation/Autonomy (no 2-night retention drop with `Acquisition PASS`,
  `Seizure Guard == 0`, `GronwallStatus` intact), (5) Operator Readiness (`4/4` fire-drills `2/2` passed on `T6`).
- **4 Long-Horizon 24/7 Degradation Counters (immutable Day-0 baseline, `telemetry_registry schema_version = 1`):**
  (1) `speech_tag_occupancy_ratio` (relative to `kMaxSpeechTags = 4096`), (2) `vad_novelty_ks_vs_day0`,
  (3) `net_prune` / EWC saturation / SQLite FTS health (`VACUUM` strictly in sleep window), and
  (4) `cortex_fpred_weekly_median_abs_rpe_vs_day0`.
- **Feature Freeze Guards (`K-61`):** `UpgradeFreezeInterlock` blocks/aborts upgrades under active `DegradedFreeze`;
  `UtteranceRateLimiter` enforces monotonic `mono_ns` burst/sustained caps; flux components (`vad_snr_adaptive`, `exp_b_envelope_align`)
  stay `experimental` and mechanically disconnected from acceptance gates until frozen by SHA-256.

## Closed Dead-Ends (DO NOT REPEAT)

1. **Experiment C (legacy MFCC/spectral path):** `FAIL` -- superseded by Experiment C2 (`DistilHuBERT L2` primary).
2. **Banned speech encoders:** `Whisper`, `WavLM`. Note: `mHuBERT-147` (`CC-BY-NC-SA 4.0`) is **explicitly PERMITTED for non-commercial
   R&D** by owner directive (2026-12-30; out-of-tree weights, attributed in `THIRD_PARTY_LICENSES.md`).
3. **Exp B dead-ends:** cross-speaker splicing, `xfade_4` (only `xfade_frames in {0, 1, 2}`), `16 -> 24 kHz` upsampling, `boxcar`
   resampling, and raw waveform `np.dot` cross-correlation.
4. **Per-word `log-RMS` alignment inside acceptance gates (`Stage 23/24b/25`):** shifts `lag0` by `56-68` samples (`+0.66 dB`,
   pushing LSD `1.84 -> 2.51-2.62 dB`) and leaves `96-100` samp residual on `lag+-120` even with dead-zone. **Diagnostic-only.**
5. **Side-chain `300-3400 Hz` bandpass + `medfilt-3` VAD on plosives (`Stage 24`):** collapses `clean` accuracy `95.8% -> 54-62%`.
6. **Multi-thread `rknpu` / same-core overlap (`Oops #329`) & Mali `cl_khr_command_buffer 0.9.0`:** permanently banned.
7. **Re-debugging Mali plasticity kernel:** proved bug-free (`0/2496` open-loop, CPU FP32-twin `5/5`).

## Verified Methodology & Empirical Findings (`Colab Stages 10-28` & `Alice 001-021`)

- **C2 Speech Encoder & Pooling (`Stages 19-22`):** `DistilHuBERT L2` (`5x256/24`, `5x_onset_vad` `[0.35, 0.25, 0.15, 0.15, 0.10]`)
  passed `null_p95` on **7/7** stress axes (`clean 90.0%*`, `tempo_1.2x 92.5%*`, `rir_snr10 82.5%`, `carrier 80.0%`, `snr5 70.0%`),
  whereas `HuBERT-base L6` failed `null_p95` on `rir_snr10` and `snr5`. Honest `Stage 22` duration wording: *no evidence of duration
  leakage consistently across 3 axes (`n=40` per axis, Wilson CI ~+-8 pp)*; shuffled-slot collapsed `-27.5..-40.0 pp` to `47.5%`.
- **Session-Noise-Floor VAD (`Stages 24b-27`, `experimental`):** Fullband `session_nf_k18_12_pre20` (`lead_quiet >= 50 ms`,
  `min_quiet_frac in [0.15, 0.25]`) yields **`0.0%` word merge (`0/12`)** at `150/350 ms` gaps (`RT60=0.30 s`), **`79.2%`** on TV
  (`SNR 12 dB`) and whisper (`-15 dB`), and **`100.0%` (`24/24`) fail-closed** on 0-silence clips (`0.0%` false rejects).
- **Exp B Alignment (`Stages 23/24b/25`):** File-level gates use strictly `zero-shift` ground truth (`raw = 1.8375 dB <= 2.00 dB`).
  Live Exp B uses calibration-impulse `session_tract_lag_samples` + piecewise-linear `lag(mono_ns)` + `alsa_drift_guard`.
- **Live Capture Rules (`T7` C2/B/D):** `room_preflight.json` (`<= 10 min`, `SNR >= 30 dB`, AGC/denoise `OFF`), counterbalanced pair
  order, 3-4 anchor words, zero post-filtering; Exp D `/dev/video20`, `exposure <= 30 ms`, 7 anti-shortcut blocks.
- **Operator `"One-Touch"` Audit Log (`telemetry_registry v1`):** Append-only 7-field JSONL/WAL with periodic SHA-256.

## Verified Hardware & SDK Traps (RK3588)

### Mali-G610 OpenCL 3.0 (`libmali g13p0-01eac0` / `libmali.so.1.9.0`)

- **Command-buffer ban (LOCKED):** Plain in-order `cl_command_queue` only (`cl_khr_command_buffer 0.9.0` banned).
- **Zero-copy ownership:** `CL_MEM_ALLOC_HOST_PTR` + `clEnqueueMapBuffer`; `mlockall(MCL_CURRENT)` before `>= 1200` warm-up steps.
- **Coherent DMA-BUF & ABI cache:** `clImportMemoryARM` (fail-closed, `SYNC_IOC_FILE_INFO`); `kOclTickNeuronKernelArgs = 38u`; EGL
  fence cap `350 ms`.

### RKNN, RGA, MPP, RT-Linux, Boot Seqlock & Audio (`ALSA`)

- **RKNN (`rknpu v0.9.8`):** Same-core concurrent `rknpu_submit_ioctl()` triggers Oops `#329`; split `CORE_0/1` (`pool = 2`) vs
  `CORE_2` (`light-ai-voice`). Duplicate `engines_[1..2]` before `setup_io()`, destroy back-to-front, `sync_input_*` before run.
- **Boot-time Guard Seqlock Race (`402` -> `K-60` `447`):** Fixed in `447` (`guard_boot_seqlock` non-RT startup prime `<= 50 ms`)
  with `0` RT sleep/yield and intact `kGuardHeartbeatTimeoutNs = 500 ms`.
- **RGA (`librga 1.10.6`):** Explicit BT.601/BT.709; `dma32` for `RGA2` and RGB888 aux buffer for crops `< 68 px`.
- **MPP, RT-Linux & ALSA:** Strip task metas on `reset()`, `SCHED_FIFO | SCHED_RESET_ON_FORK` on A76 `4-7`, `Slice=light-ai-rt.slice`,
  integer `VadTrigger` on A55 `0-3` (`16 kHz` `S16_LE` `10 ms`, `EventFd` wake `< 200 ms`).

## Recent PR Log (`feat/bio-ai`)

| Date | PR / Milestone | Summary |
|---|---|---|
| 2026-12-30 | **CORE_2 Sync** | Migrate Day-0 smoke/burn-in scripts to `CORE_2` + sync `state.md`/`roadmap.md` |
| 2026-12-30 | **P2b (`241f9719`)** | Calibrate Phase 1-2 `target_ticks` (`4M`) + add Phase 3a-7 INIs (`25/25` tests) |
| 2026-12-30 | **/opt Deploy (`e6a64584`)** | CMake `install()`, `deploy_voice_opt.sh`, `convert_rknn_host.sh` (`52/52`); live `/opt` |
| 2026-12-30 | **PR 456 (`e0b4ed15`)** | Linux 5.10 cgroup v2 fallback; CoolPi control build PASS (`TSan 154,903/0`) |
| 2026-12-30 | **P2a (`9c5ff657`)** | Unlock `training_harness` & session card phases 3..7 with fail-closed guards |
| 2026-12-30 | **P1a (`b36cf3e0`)** | Wire `BgAutonomyGuard` & `NightlySleepFsm` into `BioRuntimeStage` |
| 2026-12-30 | **P0 (`62b78bb0`)** | 6-unit RAM cap, RT `MemoryHigh=` fix, `pool=2`, KWS, `mHuBERT-147` R&D, PR 455 |
| 2026-12-30 | **Batch 3 Fix (`84fa8b64`)** | Python hardening (`422`, `427`, `433`, `436/437`) |
| 2026-12-30 | **Batch 3 Wave C (`07f4643`)** | 2 PRs (`441` capture protocols + Exp D generator, `451` docs sync) |
| 2026-12-30 | **Batch 3 Wave B (`1346b55`)** | 27 PRs merged (`396..450` incl. `419`, `442`, `443`, `445`, `446`, `450`) |
| 2026-12-30 | **Batch 3 Wave A (`2d2e8f2`)** | 10 PRs merged (`393`, `399`, `403`, `431`, `438`, `439`, `444`, `447`, `448`, `453`) |
| 2026-12-29 | **Batch 2+ (`36119bb`)** | 14 PRs (`352`, `372..374`, `376..378`, `382..385`, `388..390`); `build.sh` PASS |
| 2026-12-27 | `PR-GUARD-01a..d` / `08ab` | Merged: `aurora-guard` (`16M`), SHM telemetry, Stage-3 E2E supervision & `08ab` |
| 2026-12-22..24 | Gate 0, W7, `PR-INT-01..04` | Profile A1 (`16x300K`), Gini EC, `PREEMPT+MEMCG` Ph.1, BG arbiter, `VocosRknnBackend` |
