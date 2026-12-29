# Roadmap (`light_ai` / Aurora Bio-AI)

Canonical engineering roadmap for `feat/bio-ai` strictly targeting **CoolPi RK3588 4 GB LPDDR4X ONLY** (Waves 0-8 + Gate 0). Keep this
file strictly under **150 lines**.

- **Pre-Bio-AI 2026 CV milestones (`M1..M6`, `PR #103..#184`):** archived untouched at
  [`archive/roadmap_master_m1_m6.md`](archive/roadmap_master_m1_m6.md).
- **Live system snapshot, benchmarks & traps:** see [`state.md`](state.md).

## Locked Architectural Constraints (CoolPi RK3588 4 GB ONLY)

- **Hardware Lock:** CoolPi RK3588 **4 GB LPDDR4X ONLY** (`usable_RAM = 3,891.00 MiB`, 5-daemon cap `2,862 MiB <= 2,867.20 MiB`,
  `MemAvailable >= 600 MiB`, `CmaFree >= 150 MiB`, `MemorySwapMax=0`, NVMe only). Gen-2 16-32 GB / ROCK 5B+ is **not planned**.
- **Profile A1 (LOCKED):** `16 x 300K` neurons (`E=241,434`, `I=58,566`), `F=1000`, `6 x CompactInt4Csr` + `10 x CompactBin1bCsr`
  (`649.72 MiB`), `EC=91.55 MiB`, fixed `40.34 MiB`, True Stripped RSS `781.61 MiB`, cortex cap `<= 890 MiB`, `W_hot <= 748.5 KiB`.
- **Zero physical body & zero cerebellum:** Permanently excluded. The 48N basal ganglia slice `[208, 256)` governs cognitive,
  attentional, and communicative gating only (`CuratorVoice`, `kQuietWatch`).
- **2-Tier Direct Thought-to-Voice (Textless) & No Zipformer/ShadowAsr (locked 2026-12-26):** Zero text-string TTS middleman and zero
  `Zipformer`/`ShadowAsr` (`PR-INT-08` cancelled; `PR-CLEANUP-NO-ZIPFORMER` approved, pending merge). Universal PCM/AEC/barge-in
  sink (`SpeexDSP` AEC, `< 200 ms` barge-in) serves Producer A (`Vocos` FP16 on `CORE_2` + NEON iSTFT OLA) and Producer B (Companion S2S).
- **Full RK3588 SoC split:** `light_ai` (A76 `4-7` + A55 `0-3`, `Slice=light-ai-rt.slice`, `1150M`, `0 libsqlite3`, `NPU CORE_0/1` via
  `--pool 2`, Mali-G610 plain in-order queue); `light-ai-voice` (A55, `1600M`, sole owner of `NPU CORE_2` + ALSA/VAD + SQLite WAL);
  `light-ai-telemetry` (A55, `24M`); `light-ai-curiosity` (A55, `64M`, `SO_PEERCRED`, dynamic OpenSSL 3.x); `aurora-guard` (A55, `24M`).

## Completed Waves (Waves 0-7 & Gate 0)

| Wave / Milestone | Status | Completed PRs & Summary |
|---|---|---|
| Foundation & W0 | Done | BioCore CPU NEON FP64, `.bion` v15 A/B, Mali OpenCL `float2` DD, `PR-HARDEN-1`, `PR-W0-01..04` |
| Wave 1 (Tier 1) | Done | `PR-W1-01..06`: HW audit, Tier 1 AdEx OpenCL, Hybrid Bridge, `RknnEngine`, RGA `Y8`, `gen0_seed_writer` |
| Wave 2 (Voice) | Done | `PR-W2-01..04`: ALSA/VAD `< 200 ms`, `light-ai-voice` on `CORE_2`, `training_harness` P0-P1, SSE ABI v3 |
| Wave 3 (BG/v16) | Done | `PR-W3-01a..05`: BG per-ch, `.bion` v15/v16, P2 curator, MPP H.265 clips, CMA/bus gate, Vocos/AEC sink |
| Wave 4 (CLS) | Done | `PR-W4-01..11`: SQLite WAL, SWS/REM sleep + eMMC backup, `light-ai-curiosity`, Vision/Voice SDR, `sdr_gate` |
| Wave 5 (Ops) | Done | `PR-W5-01` (`db4ae2b`, live `BioEngine` wiring), `PR-W5-02` (`5eb867d`/`cc87123`, systemd, thermal, watchdog) |
| Debt & Wave 6 | Done | `PR-DEBT-01/02` (wiring/tests), `PR-W6-01` (Companion S2S arbiter), `PR-W6-02` (300K modular cortex base) |
| Gate 0 (Audit) | Done | `PR-AUDIT-01..05` (numerics, systemd/SHM/storage, voice KWS/S2S, curiosity HTTPS, licenses), `PR-STAGE1-FIX` |
| Wave 7 (Stg2/3) | Done | `PR-W7-01a..06c` (`02b` -> `02c`), `PR-OPS-01..03`, `PR-SEC-01`, `PR-FIX-01..08ab`, `PR-GUARD-01a..d` |

## Wave 7/8 Delivered Scope & Active Queue

| PR | Status | Scope |
|---|---|---|
| `PR-W7-01a..06c` | Done | Profile A1 (`16x300K`, `<=890 MiB`), Gini EC (`02c`), `BioRuntimeStage`, KPI & sleep gates |
| `PR-OPS-01..03` | Done | `light-ai-rt.slice`, `5.10.226-preempt-memcg` (`oom=0`), soak drop-in, OpenSSL 3.5 LTS |
| `PR-SEC-01` | Done | `scripts/nvme_retention_cleanup.sh` runtime NVMe TTL/quota cleanup timer (separate from `storage_guard.sh`) |
| `PR-FIX-01..05b` | Done | Systemd hardening, ALSA drain, S2S 20 ms, KWS contract, `SpeexAec`, `da_stdp_gate`, `frame_luma` |
| `PR-GUARD-01a..d` | Done | `aurora-guard` (`24M`), SHM telemetry, fail-closed Stage-3 E2E supervision & `PR-FIX-08ab` hardening |
| `PR-STAGE4-01..04` | Done | 24h soak & Teacher Exam (`d080334a`); microdose rollback (`349` approved) & E2E preflight (`368` merged) |
| `PR-INT-01..05ab` | Done | `bg_cognitive_arbiter_step`, `MemoryIndexBridge`, `VoiceLatentBank`, `VocosRknnBackend`, `325` |
| `PR-SPEECH-00a` | Done | Experiment A (`333` merged, accepted); Mali 2000-step Variant C long parity (`341` merged) |
| `PR-EXP-B/C/D` | Active | Exp B (`336`, `366`/`k27` merged); Exp C `INCOMPLETE` (`340`/`345`/`357`/`358` merged); Exp D (`363` merged) |
| `PR-CLEANUP-NO-ZIP` | Bridge-OK | `346` (`OK/APPROVE`, pending merge): remove `Zipformer`/`ShadowAsr` (`PR-INT-08` banned) + lint gate |
| `PR-INT-06/07/09` | Bridge-OK | `MppClipEncoder` (`327`), `RetinaTemporalDiff` (`376` queued), `PR-INT-09` Q2.13 SR (`373` approved) |
| `PR-W8-01..05` | Active | Wave 8 fast predictor (`348` W8-01 & `360` BG/norm merged; `374` W8-02 Bridge-OK; W8-03..05 staged) |
| `PR-PS-01` | Gated | Isolated DG/CA3 & mossy-gate bench in `Col 9` (`359` merged, `370` Bridge-OK; Dual-Key gated) |
| `PR-W5-03` | Queued | 72h CoolPi soak (`AC-SOAK-300K`, bridge paused; pre-soak `light-ai-voice` restart w/o `curiosity`) |
| `PR-W5-04` | Queued | Signed Stage-2/3 300K release after 72h soak (prep merged: `353` release audit & `367` 300K RSS runner) |

## Pre-Phase-7 Verification Gates & Conditional Backlog

- **`PR-PS-01` (DG/CA3 Pattern Separation, Pre-Phase-7 Gate):** 3-arm (`A: 5120/8192/4096/3072`, `C: 8192/5120/4096/3072`,
  `B: 10240/4096/4096/2048`) DG/CA3 & mossy-gate calibration inside the locked `20,480 N` `Col 9 CA3_CA1` (`CompactInt4Csr`, `0` RAM
  growth, paired design, static Phase 1 `n=1000` -> plastic Phase 2 `n=500`, `M1-M7`, `GO/C/KILL`, gated by Dual-Key after `PR-SYN-01`
  and Exps A-D).
- **`Col 8 EC_MEM` Split-Stream Check:** Verify separate `V2_IT/ATL_SEM -> LEC` ("what") and `PAR_ATT -> MEC` ("where") routing during
  macro-connectome calibration.
- **Frozen-Core Feedback Gate:** Mandatory `da_stdp_gate = 0` pre-check before enabling plasticity on feedback loops (Wave 8 Phase 2
  `FastPredictorFeedback` and speech P2 self-voice babble).
- **Verification & Telemetry Additions:** Track global weight norm `||W||` and BG `Ch 0..4` max starvation time in `training_harness` /
  `aurora-guard` / 72h soak (`360`); check layer linear decodability (`V2_IT`/`A1_AUD`/`STS_BIND`) on `Phase 3b`; run contour ablation
  checks (`STS_BIND`/`FOA`/`FastPredictorFeedback`) in `cognitive_kpi_bench`.
- **Conditional Phase 4-7 Research Backlog (Gate-Triggered Only):** EWC-like synaptic protection on `CompactInt4Csr`/EC during sleep
  and schema-consistent fast consolidation (Tse et al., 2007).
