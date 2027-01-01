# Roadmap (`light_ai` / Aurora Bio-AI)

Canonical engineering roadmap for `feat/bio-ai` strictly targeting **CoolPi RK3588 4 GB LPDDR4X ONLY** (Waves 0-8, Gate 0, Batch 3
+ P0..P2b + `/opt` deploy + `PR #1..#8` @ `f7abc441`, Day-0 `T1..T4, T6 PASS` as of `2026-12-31 17:05 CET`). Keep under **150 lines**.

- **Pre-Bio-AI 2026 CV milestones (`M1..M6`, `PR #103..#184`):** archived untouched at
  [`archive/roadmap_master_m1_m6.md`](archive/roadmap_master_m1_m6.md).
- **Live system snapshot, verified benchmarks, closed dead-ends & methodology:** see [`state.md`](state.md).

## Locked Architectural Constraints (CoolPi RK3588 4 GB ONLY)

- **Hardware Lock:** CoolPi RK3588 **4 GB LPDDR4X ONLY** (`usable_RAM = 3,891.00 MiB`, 6-unit cap `1,918 MiB <= 2,867.20 MiB`
  after P0 `light-ai-voice` `1600M -> 640M`, `MemAvailable >= 600 MiB`, `CmaFree >= 150 MiB`, `MemorySwapMax=0`, `OOMPolicy=stop`,
  NVMe only). Gen-2 16-32 GB / ROCK 5B+ is **not planned**.
- **Profile A1 (LOCKED):** `16 x 300K` neurons (`E=241,434`, `I=58,566`), `F=1000`, `6 x CompactInt4Csr` + `10 x CompactBin1bCsr`
  (`649.72 MiB`), `EC=91.55 MiB`, fixed `40.34 MiB`, True Stripped RSS `781.61 MiB`, cortex cap `<= 890 MiB`, `W_hot <= 748.5 KiB`.
- **Zero physical body & zero cerebellum:** Permanently excluded. The 48N basal ganglia slice `[208, 256)` governs cognitive,
  attentional, and communicative gating only (`CuratorVoice`, `kQuietWatch`).
- **2-Tier Direct Thought-to-Voice (Textless) & No Zipformer/ShadowAsr (locked 2026-12-26):** Zero text-string TTS middleman and zero
  `Zipformer`/`ShadowAsr` (`PR-INT-08` banned; `zipformer_chunk_ms` dropped in PR #4; P1b `W1-4a/b/c` + `biocore_mali_bench.cpp:2410`
  tidy fix passed `4/4` Critic Gate `APPROVE` and are queued as Bridge `499` + stacked `500`). Universal PCM/AEC/barge-in sink
  (`SpeexDSP` AEC, `< 200 ms` barge-in) serves Producer A (`Vocos 24 kHz` FP16 on `CORE_2` + NEON iSTFT OLA) and Producer B.
- **Full RK3588 SoC split (6-unit sum `1,918 MiB <= 2,867.20 MiB`):** `light_ai` (A76 `4-7` + A55 `0-3`, `Slice=light-ai-rt.slice`,
  `1150M`, `0 libsqlite3`, `NPU CORE_0/1` via `pool = 2`, Mali-G610 plain in-order queue); `light-ai-voice` (A55, `640M`, sole owner
  of `NPU CORE_2` + ALSA/VAD + SQLite WAL); `light-ai-curiosity` (A55, `64M`, `SO_PEERCRED`, OpenSSL 3.5); `light-ai-telemetry`
  (A55, `24M`); `light-ai-nvme-retention` (A55, `24M`); `aurora-guard` (A55, `16M`, fail-closed supervisor). `aurora-train` (`1150M`,
  conflicts with `light_ai`/`light-ai-voice`). `MemoryHigh=` is removed from RT/watchdog units and kept only on batch units.
- **Review, Quota & Core-Pinning Governance:** `AGY` is frozen (`tidy_autofix.enabled = false`); mandatory on-board PR review runs
  strictly on **Claude Opus (`backend: "claude"`)** from the weekly Claude pool (post-reset `2026-12-31 17:05 CET`). Pin CoolPi
  builds/tests/benchmarks to big cores (`taskset -c 4-7`) when `light_ai`/`light-ai-voice` are stopped (`0-3` when live).

## Completed Waves (Waves 0-8, Gate 0, Batch 2+, Batch 3, P0..P2b & `PR #1..#8` @ `f7abc441`)

| Wave / Milestone | Status | Completed PRs & Summary |
|---|---|---|
| Foundation & W0 | Done | BioCore CPU NEON FP64, `.bion` v15 A/B, Mali OpenCL `float2` DD, `PR-HARDEN-1`, `PR-W0-01..04` |
| Wave 1 (Tier 1) | Done | `PR-W1-01..06`: HW audit, Tier 1 AdEx OpenCL, Hybrid Bridge, `RknnEngine`, RGA `Y8`, `gen0_seed_writer` |
| Wave 2 (Voice) | Done | `PR-W2-01..04`: ALSA/VAD `< 200 ms`, `light-ai-voice` on `CORE_2`, `training_harness` P0-P1, SSE ABI v3 |
| Wave 3 (BG/v16) | Done | `PR-W3-01a..05`: BG per-ch, `.bion` v15/v16, P2 curator, MPP H.265 clips, CMA/bus gate, Vocos/AEC sink |
| Wave 4 (CLS) | Done | `PR-W4-01..11`: SQLite WAL, SWS/REM sleep + eMMC backup, `light-ai-curiosity`, Vision/Voice SDR, `sdr_gate` |
| Wave 5 (Ops) | Done | `PR-W5-01` (`db4ae2b`, live `BioEngine`), `PR-W5-02` (`5eb867d`/`cc87123`, systemd, thermal, watchdog) |
| Debt & Wave 6 | Done | `PR-DEBT-01/02`, `PR-W6-01` (Companion S2S arbiter), `PR-W6-02` (300K modular cortex base) |
| Gate 0 (Audit) | Done | `PR-AUDIT-01..05` (numerics, systemd/SHM/storage, voice KWS/S2S, curiosity HTTPS, licenses), `PR-STAGE1-FIX` |
| Wave 7 (Stg2/3) | Done | `PR-W7-01a..06c`, `PR-OPS-01..03`, `PR-SEC-01`, `PR-FIX-01..08ab` (`abb70cf`/`3b5fa9b`), `PR-GUARD-01a..d` |
| Wave 8 & Batch 2+ | Done | `36119bb`: 14 PRs merged (`352`, `372..374`, `376..378`, `382..385`, `388..390`, incl. `PR-PS-01` bench) |
| Batch 3 Waves A-C | Done | `2d2e8f2`/`1346b55`/`07f4643`/`84fa8b6`: 39 PRs + Python hardening (`422`, `427`, `433`, `436/437`) |
| P0..P2a & PR 456 | Done | `P0` (`62b78bb0`), `P1a` (`b36cf3e0`), `P2a` (`9c5ff657`, `kMaxTrainingPhase=7u`), `PR 456` (`e0b4ed15`) |
| PR #1..#4 (Deploy) | Done | `/opt` (`e6a64584`, `52/52`), `P2b` (`241f9719`, `25/25`), `CORE_2` (`9a1959f7`), `P1b` INI (`477`) |
| PR #5..#8 (Day-0) | Done | `T2` (`853ef519`), `T3` (`56165111`), `K-51` (`1f6de620`), `T4` stat (`f7abc441`); `/opt` frozen @ `e6a64584` |

## Active Queue & Priority Closure Order (Post-`f7abc441`, `2026-12-31 17:05 CET`)

- **Day-0 Live Execution (Active Now):** `T1`, `T2`, `T3 (1h)`, `T4 (6h)`, `T6 (4/4)` **PASS** (`T4`: `361` samples, `0` breaches,
  `peak_ram=503.42 MiB`, `peak_temp=47.153 C`, `NVMe=0.297 GiB/day`, `rt_p99=0.0538 ms`, `crc32c=0`, `incidents=0`). Next gate:
  **`T5 -> T7 -> T8`**. `/opt` stays frozen at `e6a64584` through `T5` and `T7` (no `/opt` rebuild before post-`T8`).
- **Wave 1 (Bridge Verified & Queued):**
  1. **Script PRs (5/5 `OK / VERDICT: APPROVE`):** `490` (W1-1 Day-0 DAG wrapper), `492` (W1-2b C2 packer, Opus), `493` (W1-3a `.bion`
     rollback, Opus), `496` (W1-2 C2 bench/docs, Opus; pre-T7 `N1-N9` delegated to `W2-1`), `498` (W1-3b fix2 Q7 grader, Opus; run
     `python3 -B light_ai/scripts/test_bio_q7_mechanical_grader.py -v` on board before merge).
  2. **C++ P1b Chain (Queued `499` + `500`):** `W1-4a/b/c` (remove `voice_sdr_zipformer.*` & `ZipformerChunk160Ms`) + 1-file
     `clang-tidy` nesting fix in `tools/biocore_mali_bench.cpp:2410` (root cause of `495`/`497` `build_sh` rc=1); `4/4` Critic
     `APPROVE`, queued on Bridge as `499` + stacked `500`.
  3. Keep `THIRD_PARTY_LICENSES.md` attributions (`DistilHuBERT`, `HuBERT-base`, `mHuBERT-147` R&D permitted per owner 2026-12-30).
- **Wave 2 (In Progress & Post-`T7`):**
  1. **`W2-1` (IN PROGRESS, Cloud Sonnet):** MSWC-ru 30-word pilot + C2 pre-T7 `N1-N9` fixes before `T7` Exp C2.
  2. **P1c:** `TeacherAttentionGate` wired to `CuratorInputs` in `BioRuntimeStage` (weights and the `32/256` quota stay frozen until
     `T7` data / Phase 1). **Post-`T7`:** signal producer for `note_teacher_episode()`; Lesson v2 / AV-clip ->
     SDR-replay, H24/Col 14 `VLPFC_E`, `STS_BIND`/`ATL_SEM`, Mali OpenCL training.
- **Pre-Phase-7 Calibration Gate (`PR-PS-01`, Triggered Only):** Code/tests/orchestrator (`ps01_calib_bench`, `test_ps01_dg_ca3`,
  `scripts/pre_phase7_gate_runner.py`: `pr_ps_01`, `col8_ec_mem`, `frozen_core_gate`, `layer_decode_and_ablation`) are merged;
  **Arm A (85/15)** (`5120/8192/4096/3072`) is active by default, recalibration runs only if triggered before `Phase 7`.
- **Optional Kernel Phase 2:** Rebuild (`CONFIG_BPF_SYSCALL=y`, `CONFIG_CGROUP_BPF=y`) only if strict `DeviceAllow=`/`IPAddressDeny=`
  cgroup-BPF sandboxing is required; **not needed** for Phase 1 `memcg` memory enforcement.

## Day-0 Hardware Execution Plan (`T1..T8` -> `Phase 0-7` -> `72h AC-SOAK-300K`)

1. **8-Stage Day-0 Hardware DAG (`T1..T8`, exact match to `scripts/bio_day0_dag_orchestrator.py`):**
   - `T1` (**PASS 8/8**): 300K `.bion` streaming + `cgroup <= 1000 MiB` (`effective peak = 929.66 MiB`, streaming `4.58 MiB`, `Oops=0`).
   - `T2` (**PASS**, dep `T1`): Mali `--diag-mali-repeat-det` (`K-52`, `steps=2000`, `memcmp == 0`, `0 NaN/Inf`, `dmesg_delta=0`).
   - `T3` (**PASS 1h / `CONDITIONAL_GO`**, dep `T1, T2`): 1h burn-in (`cgroup_peak=160.355 MiB`, `rt_p99=0.0538 ms <= 1.0 ms`,
     `max_soc_temp=48.08 C`, `nvme_1h=0.0017 GiB`, `emmc_writes=0 B`; soft flag `npu_distil_p95_drift_5_10pct: 37.73 ms`).
   - `T4` (**PASS 6h**, dep `T3`): `day0_t4_rehearsal_6h_20261230T235921Z` (`2026-12-30T23:59:23Z -> 2026-12-31T05:59:23Z`, `361`
     samples, `0` breaches, `peak_ram_used_mib=503.42 <= 2867.0 MiB`, `min_mem_available_mib=3403.38 MiB`, `peak_temp_c=47.153 C`,
     `peak_nvme_gib_day=0.297 <= 5.0 GiB/day`, `peak_rt_p99_ms=0.0538 <= 1.0 ms`, `crc32c=0`, `incidents=0`).
   - `T5` (**NEXT**, dep `T4` satisfied): 3-cycle consolidation `A->N1->B->N2->C->N3` (`K-59`, EWC ON/OFF, retention `>= 0.70`,
     `K-58` BG guard).
   - `T6` (**PASS 4/4**, dep `T1`): 4 operator fire-drills (`K-59`, `is_test_snapshot=True`, non-RT: D1/D2 `2/2`, D3 `3/3` sessions,
     D4 `3/3` phases, `gen0_operator_ready=true`).
   - `T7` (**PREFLIGHT 3/3 PASS**, dep `T3`, Owner Directive `2027-01-01`): Hardware preflight 3/3 PASS (`camera-preflight`,
     `tract-lag`, `room-preflight`); corpus/clip gates **C2** (public `MSWC-RU`/`Common Voice`, 0 live people, `>= 24` held-out /
     `>= 26` total spks, `>= 768` held-out utts, `DistilHuBERT L2` `5x256/24` + `HuBERT-base L6`), **B** (public/studio 1-speaker
     `24 kHz` Vocos + passed HW loop preflight, `LSD <= 2.00 dB`, `self_voice == 100%`), **D** (short multi-frame internet video
     clips via CoolPi `VisionFoaLoop` + INT8; no tabletop Latin square / `600 s` cooldown; all statistical & anti-shortcut gates).
   - `T8` (**PENDING**, dep `T1..T7`): Day-0 LRR (`K-56`) -- 5 unconditional Gen-0 red lines (`HW/RAM`, `Biophysics/Mali`,
     `Sensorics/AEC`, `Consolidation/Autonomy`, `4/4` operator fire-drills).
2. **Single 72h Soak Policy (Owner Directive 2026-12-30):** Day-0 uses the 6h rehearsal `T4` (`394/405`) for stability and hardware
   sign-off, then proceeds directly to `Phase 0-7` training (`gen-0 -> gen-8`). A single final 72h release soak (`PR-W5-03` /
   `AC-SOAK-300K`) runs once after `Phase 7` (5 checkpoints, append-only operator log, 2 consecutive STOP = abort & RCA).
3. **Honest `NO-GO` Forks (`T7` C2/B):** C2 `NO-GO` blocks speech plasticity only (`da_stdp_gate=0` for speech); B `NO-GO` blocks live
   24/7 speaker output only (`self-voice` risk = 0); double `NO-GO` permits short-term `"observer"` mode only when all 5 red lines
   pass + retake dates + non-speech curriculum + written owner sign-off.
