# Roadmap (`light_ai` / Aurora Bio-AI)

Canonical engineering roadmap for `feat/bio-ai` strictly targeting **CoolPi RK3588 4 GB LPDDR4X ONLY** (Waves 0-7 + Gate 0). Keep this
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
- **2-Tier Direct Thought-to-Voice (Textless):** Zero text-string TTS middleman in `light-ai-voice`. Universal PCM/AEC/barge-in sink
  (`SpeexDSP` AEC, `< 200 ms` barge-in) serves Producer A (`Vocos` FP16 on `CORE_2` + NEON iSTFT OLA) and Producer B (Companion S2S).
- **Full RK3588 SoC split:** `light_ai` (A76 `4-7` + A55 `0-3`, `Slice=light-ai-rt.slice`, `1150M`, `0 libsqlite3`, `NPU CORE_0/1` via
  `--pool 2`, Mali-G610 plain in-order queue); `light-ai-voice` (A55, `1600M`, sole owner of `NPU CORE_2` + ALSA/VAD + SQLite WAL);
  `light-ai-telemetry` (A55, `24M`); `light-ai-curiosity` (A55, `64M`, `SO_PEERCRED`, dynamic OpenSSL 3.x).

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
| Wave 7 (Stg2/3) | Done* | `PR-W7-01a..06c`, `PR-OPS-01`, `PR-SEC-01` (`PR-W7-02b` quarantined -> reopened cleanly as `PR-W7-02c`) |

## Wave 7 Delivered Scope & Active Queue

| PR | Status | Scope |
|---|---|---|
| `PR-W7-01a..02a` | Done | Profile A1 (`16 x 300K`, `F=1000`, `781.61 MiB` RSS, `<= 890 MiB` cap) & `.bion` v16r3 sidecar |
| `PR-W7-02b` | Quarantined | Superseded; cleanly reopened as `PR-W7-02c` |
| `PR-W7-03..05` | Done | Stage-2/3 `BioRuntimeStage`, `MemoryIndexBridge`, STS/ATL cross-modal, PBWM & dialogue/curiosity wiring |
| `PR-OPS-01` | Done | `Slice=light-ai-rt.slice` cgroup v2 RT isolation, Mali command-buffer ban & `mlockall`/warmup order |
| `PR-SEC-01` | Done | `scripts/nvme_retention_cleanup.sh` runtime NVMe TTL/quota cleanup timer (separate from `storage_guard.sh`) |
| `PR-W7-06a` | Done | `cognitive_kpi_bench` (AX-12, DMS 10s/30s, Monsell switch-cost KPI verification) |
| `PR-W7-06b` | Done | `sleep_retention_gate` (`abs_recall_floor >= 0.70`, `n >= 200` held-out episodes, `0`-ULP KWS abort) |
| `PR-W7-06c` | Done | Stage-2/3 declarative training INIs (`phase3a..phase7`), Risk #22 cleanup & SSOT docs/diagram sync |
| `PR-W7-02c` | Done | Clean Gini EC allocator (`[0.22, 0.38]`, 6 Rich-Club hubs) + `ec_calib_bench` calibration |
| `PR-FIX-01` | Done | systemd `ProtectClock=no` (core/voice), `-/run/light_ai_curiosity`, `RuntimeDirectoryPreserve=yes` |
| `PR-FIX-02a` | Done | Voice ALSA capture drain budget & poll cadence fix in `main_voice.cpp` (~20% audio loss fix) |
| `PR-OPS-KERNEL` | Done | Phase 1 kernel `5.10.226-preempt-memcg` (`CONFIG_MEMCG=y`, `oom=0`) accepted; Phase 2 BPF DEFERRED |
| `PR-FIX-02b` | Done | Fixed-grid 20 ms S2S playout (`+= 20 ms`, resync `> 60 ms`) & fail-closed `--s2s-key-file` |
| `PR-FIX-03a` | Done | KWS tensor contract fail-closed guard (`dims`/`type`/`size`), FP16/FP32 decode & Mel-80 ring |
| `PR-FIX-03b` | Done | Full-duplex `SpeexAec` wiring (`aec_ref_ring` from `AlsaPlaybackSink`) & ERLE/barge-in |
| `PR-FIX-04a` | Done | Real `da_delta`/`run_slow_stdp` + honest `da_stdp_gate`, sleep `prune_streak`/scheduler & eMMC backup IPC |
| `PR-FIX-04b` | Done | Real `biocore_time_scale` (`bio_dt_ms / wall_step_ms`, `0.025f` at 50 Hz) + unit test |
| `PR-OPS-02` | Done | Drop-in `10-local-soak.conf` docs, `nvme_retention_cleanup.sh` + `clips` deploy, `MemoryMax=24M` |
| `PR-OPS-03` | Done | Isolated OpenSSL 3.5 LTS (`--only openssl3`, `--openssldir=/etc/ssl`), `audit_licenses.sh` & tests |
| `PR-FIX-05a` | Done | Curiosity HTML sanitizer suppressed-tag fix + RFC 3986 relative/protocol-relative redirects |
| `PR-FIX-05b` | Done | Real sparse BT.601 `frame_luma` in `pipeline.cpp` + explicit telemetry-only FOA status |
| `PR-INT-01` | Done | Wire `bg_cognitive_arbiter_step` + `SbfTimingState` into `BioRuntimeStage` (`light_ai`, 0 ABI) |
| `PR-INT-02` | Done | Wire `MemoryIndexBridge` (0 `libsqlite3`, 2-phase post-sleep Tier 1 remap + IPC) into `light_ai` |
| `PR-INT-03` | Done | Wire `VoiceLatentBank` Producer A (`--latent-bank`, `CuratorDirective` IPC, arbiter/barge-in) |
| `PR-INT-04` | Done | Wire `VocosRknnBackend` (`--vocos-model`, `CORE_2` serialized, fixed-grid hop pacing, barge-in dedup) |
| `PR-INT-05..N` | **Next** | Remaining Wave 7 binary wiring (`MppClipEncoder`, Y8 retina/Tier 1) |
| `PR-W8-01..05` | Queued | Wave 8 hybrid fast predictor (`CORE_2` + C++17 online head + nightly swap, before 72h soak) |
| `PR-PS-01` | Gated | Pre-Phase-7 DG/CA3 & mossy-gate calibration in `Col 9 CA3_CA1` (Dual-Key after `PR-SYN-01`, Exps A-D) |
| `PR-W5-03` | Queued | 72h CoolPi soak (`AC-SOAK-300K`, bridge paused; pre-soak `light-ai-voice` restart w/o `curiosity`) |
| `PR-W5-04` | Queued | Signed Stage-2/3 300K release & final acceptance metrics sign-off |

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
  `aurora-guard` / 72h soak; check layer linear decodability (`V2_IT`/`A1_AUD`/`STS_BIND`) on `Phase 3b`; run contour ablation checks
  (`STS_BIND`/`FOA`/`FastPredictorFeedback`) in `cognitive_kpi_bench`.
- **Conditional Phase 4-7 Research Backlog (Gate-Triggered Only):** EWC-like synaptic protection on `CompactInt4Csr`/EC during sleep
  and schema-consistent fast consolidation (Tse et al., 2007).
