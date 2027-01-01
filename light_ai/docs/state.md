# State Notes (`light_ai` / Aurora Bio-AI)

Single Source of Truth (SSOT) for `feat/bio-ai`. Keep this file strictly under **350 lines**; prune or archive superseded entries on
every PR.

- **Pre-Bio-AI CV history (`#01-#85`, M1-M6):** archived untouched at [`archive/state_master_m1_m6.md`](archive/state_master_m1_m6.md).
- **Roadmap, Wave A/B/C merge & Day-0 DAG:** see [`roadmap.md`](roadmap.md).

## Current Snapshot (`feat/bio-ai` @ `f7abc441`, `PR #1..#8` Merged, Day-0 `T1/T2/T3/T4/T6 PASS`, `2026-12-31 17:05 CET`)

### Hardware Platform (Locked: CoolPi RK3588 4 GB LPDDR4X ONLY)

- **Board:** CoolPi Model Plus RK3588 **4 GB LPDDR4X ONLY** (`usable_RAM = 3,891.00 MiB`, 6-unit cap `1,918 MiB <= 2,867.20 MiB`
  after P0 `light-ai-voice` `1600M -> 640M`, `MemAvailable >= 600 MiB`, `CmaTotal = 512 MiB`, `CmaFree >= 150 MiB`,
  `MemorySwapMax=0`, `OOMPolicy=stop`, 4x Cortex-A76 + 4x Cortex-A55). Gen-2 16-32 GB / ROCK 5B+ is **not planned**.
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
- **Verified Base (`f7abc441`, CoolPi `/opt` Frozen @ `e6a64584`):** Batch 3 + P0..P2b + `PR #1..#8` merged cleanly
  (`rules-lint 596/0`). `/opt/light_ai/bin` runs 11 Release binaries (`DT_RPATH=/opt/light_ai/deps/lib`, `0 RUNPATH`) +
  `/opt/light_ai/models/kws_mel80_slovo_t96_fp16.rknn` (`--kws-threshold 0.90`). Live `aurora-guard` active (`704 KiB <= 16 MiB`).
  `/opt` stays frozen at `e6a64584` through `T5` and `T7` (no `/opt` rebuild before post-`T8`).
- **Day-0 Live Status (`2026-12-31 17:05 CET`):** `T1` **PASS 8/8** (`929.66 MiB <= 1000 MiB`, streaming `4.58 MiB`), `T2` **PASS**
  (`2000` steps, `memcmp == 0`, `dmesg_delta=0`), `T3 (1h)` **PASS / `CONDITIONAL_GO`** (`cgroup_peak=160.355 MiB`,
  `rt_p99=0.0538 ms`, `max_soc_temp=48.08 C`, `nvme_1h=0.0017 GiB`, `emmc_writes=0 B`, soft flag `npu_distil_p95_drift_5_10pct` from
  comparing `CORE_2` `37.729 ms` to `core0` `35.08 ms`), `T4 (6h)` **PASS** (`day0_t4_rehearsal_6h_20261230T235921Z`,
  `2026-12-30T23:59:23Z -> 2026-12-31T05:59:23Z`, `361` samples, `0` breaches, `peak_ram_used_mib=503.42 <= 2867.0 MiB`,
  `min_mem_available_mib=3403.38 MiB`, `peak_temp_c=47.153 C < 75.0 C`, `peak_nvme_gib_day=0.297 <= 5.0 GiB/day`,
  `peak_rt_p99_ms=0.0538 <= 1.0 ms`, `crc32c=0`, `incidents=0`), `T6` **PASS 4/4** (`D1/D2: 2/2`, `D3: 3/3`, `D4: 3/3`,
  `gen0_operator_ready=true`). Next gate: **`T5 -> T7 -> T8`**.
- **Single 72h Soak Policy (Owner Directive 2026-12-30):** Day-0 uses the 6h rehearsal `T4` (`394/405`), then proceeds directly to
  `Phase 0-7` training (`gen-0 -> gen-8`), followed by a single final 72h release soak (`PR-W5-03 / AC-SOAK-300K`) after `Phase 7`.
- **Review, Quota & Core-Pinning Governance:** `AGY` is frozen (`tidy_autofix.enabled = false`); mandatory on-board PR review runs
  strictly on **Claude Opus (`backend: "claude"`)** from the weekly Claude pool (post-reset `2026-12-31 17:05 CET`). Pin CoolPi
  builds/tests/benchmarks to big cores (`taskset -c 4-7`) when `light_ai`/`light-ai-voice` are stopped (`0-3` when live).

### Canonical Process Matrix & Active Targets (6-Unit Sum `1,918 MiB <= 2,867.20 MiB`)

| Target | Pinning & RAM Cap | Role & Isolation Contract |
|---|---|---|
| `light_ai` | A76 `4-7`, `1150M` | CV + `BioEngine` + `.bion` A/B (`light-ai-rt.slice`, `0 sqlite`, `pool=2`). |
| `light-ai-voice` | A55 `0-3`, `640M` | Sole `NPU CORE_2` (KWS `slovo_t96`, DistilHuBERT/Vocos, S2S), WAL. |
| `light-ai-curiosity` | A55 `0-3`, `64M` (`H=52M`) | Web foraging (`SO_PEERCRED`, OpenSSL 3.5 + `lexbor`). |
| `light-ai-telemetry` | A55 `0-3`, `24M` (`H=20M`) | Read-only HTTP/SSE (`modules/telemetry/`, ABI v3), no AI/DB/SSL. |
| `light-ai-nvme-retention` | A55 `0-3`, `24M` (`H=20M`) | NVMe cleanup timer (replaces `light-ai-collector`), `OOMPolicy=stop`. |
| `aurora-guard` | A55 `0-3`, `16M` | Fail-closed supervisor (`PR-GUARD-01a..d`, live `704 KiB`), SHM/thermal. |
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

### Active Wave-1 / Wave-2 Queue & Known Open Gaps (`2026-12-31 17:05 CET`)

- **Wave-1 Script PRs (5/5 `OK / VERDICT: APPROVE` on Bridge):** `490` (W1-1 Day-0 DAG wrapper), `492` (W1-2b C2 packer, Opus),
  `493` (W1-3a `.bion` pre-batch rollback, Opus), `496` (W1-2 C2 bench/docs, Opus; pre-T7 `N1-N9` delegated to `W2-1`), `498`
  (W1-3b fix2 Q7 grader, Opus `ef763dc0`; run `python3 -B light_ai/scripts/test_bio_q7_mechanical_grader.py -v` on board before merge).
- **Residual Zipformer/ShadowAsr symbols (P1b / Bridge `499` + `500`):** `zipformer_chunk_ms` was dropped in `PR #4` (`8a322de`);
  `W1-4a/b/c` (removing `voice_sdr_zipformer.*` & `ZipformerChunk160Ms`) + 1-file `clang-tidy` nesting fix in
  `tools/biocore_mali_bench.cpp:2410` (root cause of `495`/`497` `build_sh` rc=1) passed `4/4` Critic `APPROVE` and are queued on
  Bridge as `499` + stacked `500`.
- **`W2-1` (Cloud Sonnet, IN PROGRESS):** MSWC-ru 30-word pilot + C2 pre-T7 `N1-N9` fixes.
- **C++ Batch 3 guards (P1c / Wave 2):** `BgAutonomyGuard` + `NightlySleepFsm` are wired into `BioRuntimeStage` (`b36cf3e0`, P1a
  DONE). P1c wires `TeacherAttentionGate`: `note_teacher_episode()` -> `CuratorInputs` (AV-sync, direct-to-reverberant ratio, SNR)
  -> `evaluate()` / `try_admit_episode()` on the RT tick. `kBackgroundMode`: zero online plasticity, `32/256` slots, passive NREM
  replay (contract in `teacher_attention_gate.hpp`). Open: no live producer calls `note_teacher_episode()` yet, and no NREM replay
  consumes the admitted slots (Lesson v2 / SDR-replay).
- **Auxiliary memory preflight & non-P1b observation:** `preflight_meminfo()` remains open in `light-ai-curiosity` and
  `light-ai-telemetry`. Observed outside P1b: `fast_predictor_w8_01` reports variable check counts (`219, 221, 141`) with `0` fails.

### Core Architectural & Biological Invariants

- **Zero physical body & zero cerebellum (locked 2026-12-19):** 48N BG slice `[208, 256)` (`5` channels) governs cognitive,
  attentional, and communicative gating only; masked out from retina current injection on CPU and Mali.
- **Ion conservation & DA-STDP parity:** `M_total_ref[4]` error `<= 1e-9` (`2.850e-14` measured), `#pragma OPENCL FP_CONTRACT OFF`
  (`float2` DD on Mali), `int16 Q2.13 SR` trace ablation passed (`+0.78 pp` vs `fp32`), Mali plasticity kernel verified bug-free
  (`0/2496` open-loop, CPU FP32-twin `5/5`).
- **Pre-Phase-7 Calibration (`PR-PS-01`, Triggered Only):** `ps01_calib_bench` + `test_ps01_dg_ca3` + `pre_phase7_gate_runner.py`
  (`pr_ps_01`, `col8_ec_mem`, `frozen_core_gate`, `layer_decode_and_ablation`) merged; **Arm A (85/15)** (`5120/8192/4096/3072`) is
  active in `Col 9 CA3_CA1` (`154K` mossy edges = `375.98 KiB <= 376 KiB`, `0 B` RAM growth), recalibration runs only by trigger.
- **5 Unconditional Gen-0 Red Lines (Day-0 LRR `T8`):** (1) HW/RAM (`cgroup <= 1000 MiB`, `sys <= 2867 MiB`, `swap=0`, `majflt=0`,
  `Oops=0`), (2) Biophysics/Mali (`0 NaN/Inf`, `ion_drift <= 1e-9`, bitwise `repeat-det`, 5-seed `twin-band`), (3) Sensorics
  (`kAudioFlagSelfVoice == 100%`, AEC floor PASS), (4) Consolidation/Autonomy (no 2-night retention drop with `Acquisition PASS`,
  `Seizure Guard == 0`, `GronwallStatus` intact), (5) Operator Readiness (`4/4` fire-drills PASS on `T6`: D1/D2 `2/2`, D3 `3/3`, D4 `3/3`).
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
   R&D** by owner directive (2026-12-30; `reference_only=True`, out-of-tree weights, attributed in `THIRD_PARTY_LICENSES.md`).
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
- **T7 Data-Source Rules (Owner Directive `2027-01-01`):** Hardware preflight 3/3 PASS (`camera-preflight`, `tract-lag`,
  `room-preflight`, `SNR >= 30 dB`, AGC/denoise `OFF`). **C2:** offline public `MSWC-RU`/`Common Voice` (0 live people, `>= 24`
  held-out / `>= 26` total spks, `>= 768` held-out utts, `SNR >= 10.0 dB`, `clip_ratio <= 0.01`). **B:** public/studio 1-speaker
  `24 kHz` corpus + passed HW acoustic loop preflight. **D:** short multi-frame internet video clips via CoolPi `VisionFoaLoop` +
  INT8 (superseding tabletop Latin square & `600 s` cooldown; all statistical/anti-shortcut gates intact; raw files local NVMe).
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
| 2026-12-31 | **W2-1 (in progress)** | Cloud Sonnet: MSWC-ru 30-word pilot + C2 pre-T7 `N1-N9` fixes |
| 2026-12-31 | **Bridge `499` + `500`** | `W1-4a/b/c` (P1b) + `biocore_mali_bench.cpp:2410` tidy fix (`495`/`497` rc=1); `4/4` `APPROVE` |
| 2026-12-31 | **Wave-1 APPROVE** | `490` (W1-1), `492` (W1-2b), `493` (W1-3a), `496` (W1-2), `498` (W1-3b fix2; board test) |
| 2026-12-31 | **Day-0 `T4` (6h) PASS** | `day0_t4_rehearsal_6h_20261230T235921Z`: `361` samples, `0` breaches, `503.42 MiB`, `47.153 C` |
| 2026-12-30 | **PR #8 (`f7abc441`)** | Fallback to `/sys/block/<dev>/stat` when `/proc/self/io` is unavailable (`T4`) |
| 2026-12-30 | **PR #7 (`1f6de620`)** | `K-51` standalone C2 manifest packer (`pack_speech_00c2_manifest.py`, `>= 24` held-out) |
| 2026-12-30 | **PR #6..#6d (`56165111`)** | `T3` 1h burn-in collector, Linux 5.10 cgroup swap/pgmajfault & eMMC FD/path audit |
| 2026-12-30 | **PR #5 (`853ef519`)** | `biocore_mali_bench --diag-mali-repeat-det` bit-exact check (Day-0 `T2` PASS) |
| 2026-12-30 | **PR #4 (`477`)** | `P1b` hygiene (`zipformer_chunk_ms` dropped), flat INIs in smoke, `slot_{A,B}` doc |
| 2026-12-30 | **PR #3 (`9a1959f7`)** | Migrate Day-0 smoke/burn-in scripts to `CORE_2` + sync `state.md`/`roadmap.md` |
| 2026-12-30 | **PR #2 / P2b (`241f9719`)** | Calibrate Phase 1-2 `target_ticks` (`4M`) + add Phase 3a-7 INIs (`25/25` tests) |
| 2026-12-30 | **PR #1 / `/opt` (`e6a64584`)** | CMake `install()`, `deploy_voice_opt.sh`, `convert_rknn_host.sh` (`52/52`); live `/opt` |
| 2026-12-30 | **PR 456 (`e0b4ed15`)** | Linux 5.10 cgroup v2 fallback; CoolPi control build PASS (`TSan 154,903/0`) |
| 2026-12-30 | **P2a (`9c5ff657`)** | Unlock `training_harness` & session card phases 3..7 (`kMaxTrainingPhase=7u`) |
| 2026-12-30 | **P1a (`b36cf3e0`)** | Wire `BgAutonomyGuard` & `NightlySleepFsm` into `BioRuntimeStage` |
| 2026-12-30 | **P0 (`62b78bb0`)** | 6-unit RAM cap, RT `MemoryHigh=` fix, `pool=2`, KWS, `mHuBERT-147` R&D, PR 455 |
| 2026-12-30 | **Batch 3 (`84fa8b64`)** | Waves A-C (39 PRs) + Python hardening (`422`, `427`, `433`, `436/437`) |
| 2026-12-29 | **Batch 2+ (`36119bb`)** | 14 PRs (`352`, `372..374`, `376..378`, `382..385`, `388..390`, incl. `PR-PS-01`) |
| 2026-12-27 | `PR-GUARD-01a..d` / `08ab` | Merged: `aurora-guard` (`16M`), SHM telemetry, Stage-3 E2E & `08ab` (`abb70cf`/`3b5fa9b`) |
| 2026-12-22..24 | Gate 0, W7, `PR-INT-01..04` | Profile A1 (`16x300K`), Gini EC, `PREEMPT+MEMCG` Ph.1, BG arbiter, `VocosRknnBackend` |
