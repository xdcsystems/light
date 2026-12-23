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
| `PR-W7-02c` | **Next** | Clean reopen of Gini EC allocator + `ec_calib_bench` calibration under Profile A1 |
| `PR-W5-03` | Queued | 72h CoolPi RK3588 soak (`AC-SOAK-300K`) with board quiesced (`aurora-bridge.service` paused/masked) |
| `PR-W5-04` | Queued | Signed Stage-2/3 300K release & final acceptance metrics sign-off |
