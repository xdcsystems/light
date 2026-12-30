# Roadmap (`light_ai` / Aurora Bio-AI)

Canonical engineering roadmap for `feat/bio-ai` strictly targeting **CoolPi RK3588 4 GB LPDDR4X ONLY** (Waves 0-8, Gate 0, Batch 3
+ P0/P1a/P2a/456 merged @ `e0b4ed15`, Day-0 DAG). Keep this file strictly under **150 lines**.

- **Pre-Bio-AI 2026 CV milestones (`M1..M6`, `PR #103..#184`):** archived untouched at
  [`archive/roadmap_master_m1_m6.md`](archive/roadmap_master_m1_m6.md).
- **Live system snapshot, verified benchmarks, closed dead-ends & methodology:** see [`state.md`](state.md).

## Locked Architectural Constraints (CoolPi RK3588 4 GB ONLY)

- **Hardware Lock:** CoolPi RK3588 **4 GB LPDDR4X ONLY** (`usable_RAM = 3,891.00 MiB`, 6-unit cap `1,918 MiB <= 2,867.20 MiB`
  after P0 `light-ai-voice` `1600M -> 640M`, `MemAvailable >= 600 MiB`, `CmaFree >= 150 MiB`, `MemorySwapMax=0`, NVMe only).
  Gen-2 16-32 GB / ROCK 5B+ is **not planned**.
- **Profile A1 (LOCKED):** `16 x 300K` neurons (`E=241,434`, `I=58,566`), `F=1000`, `6 x CompactInt4Csr` + `10 x CompactBin1bCsr`
  (`649.72 MiB`), `EC=91.55 MiB`, fixed `40.34 MiB`, True Stripped RSS `781.61 MiB`, cortex cap `<= 890 MiB`, `W_hot <= 748.5 KiB`.
- **Zero physical body & zero cerebellum:** Permanently excluded. The 48N basal ganglia slice `[208, 256)` governs cognitive,
  attentional, and communicative gating only (`CuratorVoice`, `kQuietWatch`).
- **2-Tier Direct Thought-to-Voice (Textless) & No Zipformer/ShadowAsr (locked 2026-12-26):** Zero text-string TTS middleman and zero
  `Zipformer`/`ShadowAsr` (`PR-INT-08` banned; residual `voice_sdr_zipformer.*` slated for P1b cleanup). Universal PCM/AEC/barge-in
  sink (`SpeexDSP` AEC, `< 200 ms` barge-in) serves Producer A (`Vocos 24 kHz` FP16 on `CORE_2` + NEON iSTFT OLA) and Producer B.
- **Full RK3588 SoC split (6-unit sum `1,918 MiB <= 2,867.20 MiB`):** `light_ai` (A76 `4-7` + A55 `0-3`, `Slice=light-ai-rt.slice`,
  `1150M`, `0 libsqlite3`, `NPU CORE_0/1` via `pool = 2`, Mali-G610 plain in-order queue); `light-ai-voice` (A55, `640M`, sole owner
  of `NPU CORE_2` + ALSA/VAD + SQLite WAL); `light-ai-curiosity` (A55, `64M`, `SO_PEERCRED`, OpenSSL 3.5); `light-ai-telemetry`
  (A55, `24M`); `light-ai-nvme-retention` (A55, `24M`); `aurora-guard` (A55, `16M`, fail-closed supervisor). `aurora-train` (`1150M`,
  conflicts with `light_ai`/`light-ai-voice`).

## Completed Waves (Waves 0-8, Gate 0, Batch 2+, Batch 3 & P0/P1a/P2a/456 @ `e0b4ed15`)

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
| Wave 7 (Stg2/3) | Done | `PR-W7-01a..06c`, `PR-OPS-01..03`, `PR-SEC-01`, `PR-FIX-01..08ab`, `PR-GUARD-01a..d`, `PR-STAGE4-01..04` |
| Wave 8 & Batch 2+ | Done | `36119bb`: 14 PRs merged (`352`, `372..374`, `376..378`, `382..385`, `388..390`), live KPI re-check post-Ph6 |
| Batch 3 Waves A-C | Done | `2d2e8f2`/`1346b55`/`07f4643`/`84fa8b6`: 39 PRs + Python hardening (`422`, `427`, `433`, `436/437`) |
| P0 (`62b78bb0`) | Done | 6-unit RAM cap (`1,918 MiB`), RT `MemoryHigh=` fix, `pool = 2`, KWS `slovo_t96`, `mHuBERT-147` R&D, PR 455 |
| P1a (`b36cf3e0`) | Done | Wire `BgAutonomyGuard` + `NightlySleepFsm` into `BioRuntimeStage` |
| P2a (`9c5ff657`) | Done | `PR-TRAIN-01`: lift `kMaxTrainingPhase = 7u` + fail-closed Phase 3..7 guards |
| PR 456 (`e0b4ed15`) | Done | Linux 5.10 cgroup v2 fallback (`verify_300k_bion_streaming_proof.py`); CoolPi build PASS (`154,903/0` TSan) |

## Active Queue & Priority Closure Order (Post-`e0b4ed15`)

- **Pre-Deploy & HW Verification (Before Day-0):**
  1. Deploy verified `e0b4ed15` build to `/opt` (replacing legacy `94691ee2`; add CMake `install()` + `deploy_voice_opt.sh` /
     `convert_rknn_host.sh`).
  2. Benchmark `DistilHuBERT L2` / `Vocos` on `NPU CORE_2` (current verified baselines are `core0`).
- **P1 Open Tails (Runtime Integrity & Hygiene):**
  1. **P1b:** Remove residual `Zipformer`/`ShadowAsr` symbols (`voice_sdr_zipformer.*`, `SprtCadenceMode::ZipformerChunk160Ms`).
  2. **P1c:** Wire `TeacherAttentionGate` once AV-sync/SNR inputs are added to `CuratorInput`.
  3. Keep `THIRD_PARTY_LICENSES.md` attributions (`DistilHuBERT`, `HuBERT-base`, `mHuBERT-147` R&D permitted per owner 2026-12-30).
- **P2 Open Tails (Pre-Phase 3..7 & Optional Kernel Phase 2):**
  1. **P2b:** Revise `target_ticks = 60000` in `phase1_retina.ini` / `phase2_curator.ini` and add Phase 3..7 INIs.
  2. Optional kernel Phase 2 rebuild (`CONFIG_BPF_SYSCALL=y`, `CONFIG_CGROUP_BPF=y`) if strict `DeviceAllow=`/`IPAddressDeny=`
     cgroup-BPF sandboxing is required; **not needed** for Phase 1 `memcg` memory enforcement.

## Day-0 Hardware Execution Plan (`Dress Rehearsal` -> `T1..T8` -> `Phase 0-7` -> `72h AC-SOAK-300K`)

1. **Pre-Day-0 Dress Rehearsal (`<= 30 min`, read-only over `feat/bio-ai`, NVMe staging only):** Static path/permission/registry audit
   in production dir, full `room_preflight` + `session_tract_lag`, shortened DAG `T1..T8` with real ALSA mic+playback (`60-120 s`) +
   corrupt JSON STOP check, mini-night `S0..S7` + `kill -9` + upgrade-in-`S6` check, one-touch audit + digest dry-run, SHA-256
   verdict (`rehearsal_go` / `rehearsal_stop`).
2. **8-Stage Day-0 Hardware DAG (`T1..T8`, exact match to `scripts/bio_day0_dag_orchestrator.py`):**
   - `T1`: 300K `.bion` streaming + `cgroup <= 1000 MiB` (`397/413`; `sys <= 2867 MiB`, `swap=0`, `majflt=0`, `Oops=0`).
   - `T2` (dep `T1`): Mali `--diag-mali-repeat-det` (`K-52`, ~2-5 min).
   - `T3` (dep `T1, T2`): 1h burn-in (NPU + Vocos + Mali 300K + RT jitter `p99 <= 1.0 ms` + thermal, `K-53`).
   - `T4` (dep `T3`): 6h soak rehearsal (`394/405`) -- Day-0 stability and hardware sign-off gate.
   - `T5` (dep `T4`): 3-cycle consolidation `A->N1->B->N2->C->N3` (`K-59`, retention `>= 0.70`).
   - `T6` (dep `T1`): 4 operator fire-drills (`K-59`, `is_test_snapshot=True`, non-RT, `2/2` each).
   - `T7` (dep `T3`): Live captures **C2** (`DistilHuBERT L2` `5x256/24`, `>= 24` spks + `HuBERT-base L6` control), **B** (24 kHz
     Vocos, `LSD <= 2.00 dB`, `session_tract_lag_samples`, `self_voice == 100%`), **D** (20 objects x 8 clips x 15 sessions,
     `exposure <= 30 ms`, 7 anti-shortcut blocks; quiet window + validator + manifest SHA-256 + Neon consent).
   - `T8` (dep `T1..T7`): Day-0 LRR (`K-56`) -- 5 unconditional Gen-0 red lines (`HW/RAM`, `Biophysics/Mali`, `Sensorics/AEC`,
     `Consolidation/Autonomy`, `4/4 operator fire-drills`).
3. **Single 72h Soak Policy (Owner Directive 2026-12-30):** Day-0 uses the 6h rehearsal `T4` (`394/405`) for stability and hardware
   sign-off, then proceeds directly to `Phase 0-7` training (`gen-0 -> gen-8`). A single final 72h release soak (`PR-W5-03` /
   `AC-SOAK-300K`) runs once after `Phase 7` (5 checkpoints, append-only operator log, 2 consecutive STOP = abort & RCA).
4. **Honest `NO-GO` Forks (`T7` C2/B):** C2 `NO-GO` blocks speech plasticity only (`da_stdp_gate=0` for speech); B `NO-GO` blocks live
   24/7 speaker output only (`self-voice` risk = 0); double `NO-GO` permits short-term `"observer"` mode only when all 5 red lines
   pass + retake dates + non-speech curriculum + written owner sign-off.
