# Roadmap (`light_ai` / Aurora Bio-AI)

Canonical engineering roadmap for `feat/bio-ai` strictly targeting **CoolPi RK3588 4 GB LPDDR4X ONLY** (Waves 0-6 + Control Audit). Keep this file strictly under **150 lines**.

- **Pre-Bio-AI 2026 CV milestones (`M1..M6`, `PR #103..#184`):** completed and archived untouched at [`archive/roadmap_master_m1_m6.md`](archive/roadmap_master_m1_m6.md).
- **Live system snapshot, benchmarks & traps:** see [`state.md`](state.md).

## Locked Architectural Constraints (CoolPi RK3588 4 GB ONLY)

- **Hardware Lock:** CoolPi RK3588 **4 GB LPDDR4X ONLY** (`usable_RAM = 3,891.00 MiB`, `app_RSS <= 2.8 GiB` / `2,867 MiB`, `MemAvailable >= 600 MiB`, conservative cortex cap `1,597.65 MiB`, `W_hot <= 768 KiB`, `MemorySwapMax=0`, NVMe only). Gen-2 16-32 GB / ROCK 5B+ is **not planned**.
- **Zero physical body & zero cerebellum:** Permanently excluded. The 48N basal ganglia slice `[208, 256)` governs cognitive, attentional, and communicative gating only (`CuratorVoice`, `kQuietWatch`).
- **2-Tier Direct Thought-to-Voice (Textless):** Zero text-string TTS middleman in `light-ai-voice`. Universal PCM/AEC/barge-in sink (`plughw:2,0`, `SpeexDSP` AEC, `5-10 ms` fade-out) serves Producer A (`Vocos` FP16 on `CORE_2` + NEON iSTFT OLA + `16-64` `100-bin fp16 Mel` bank) and optional Producer B (Companion S2S over UDP/LAN).
- **Full RK3588 SoC split:** `light_ai` (A76 `4-7` + A55 `0-3`, `MemoryMax=1150M`, `0 libsqlite3`, `NPU CORE_0/1` via `--pool 2`, Mali-G610 Tier 0 + Tier 1); `light-ai-voice` (A55, `MemoryMax=1600M`, sole owner of `NPU CORE_2` + ALSA/VAD + `dlopen` `libsqlite3` WAL); `light-ai-telemetry` (A55, `MemoryMax=24M`); `light-ai-curiosity` (A55, `MemoryMax=64M`, `SO_PEERCRED`, dynamic OpenSSL 3.x pinned-IP HTTPS).

## Completed Waves (Waves 0-6 & Technical Debt)

| Wave / Milestone | Status | Completed PRs & Summary |
|---|---|---|
| Foundation & Wave 0 | Done | BioCore CPU NEON FP64, `.bion` v15 A/B, Mali OpenCL 3.0 `float2` DD, `PR-HARDEN-1`, `PR-RULES-1`, `PR-W0-01..04` |
| Wave 1 (SoC & Tier 1) | Done | `PR-W1-01..06`: HW audit probe, Tier 1 AdEx OpenCL kernel, Hybrid Bridge, `RknnEngine` generic tensors, RGA `Y8`, `gen0_seed_writer` |
| Wave 2 (Voice & P0-P1) | Done | `PR-W2-01..04`: ALSA/VAD `< 200 ms`, `light-ai-voice` on `CORE_2`, `training_harness` P0-P1, SHM/SSE telemetry ABI v3 |
| Wave 3 (BG, v16, Stress) | Done | `PR-W3-01a/b/c`, `PR-W3-02..05`: BG per-channel, `.bion` v15 BG/Mali export, P2 curator, MPP H.265 clips, CMA/bus stress gate, `.bion` v16, Vocos/AEC sink |
| Wave 4 & 4b (CLS, Sleep, Vision/Voice) | Done | `PR-W4-01..11`: SQLite WAL CLS memory, SWS/REM sleep + eMMC backup, `light-ai-curiosity`, Producer A Mel latent bank, Vision FoA/SDR, Voice SDR Zipformer, EC calib SPRT, `sdr_gate` |
| Wave 5 (Runtime & Ops) | Done | `PR-W5-01` (`db4ae2b`, live `BioEngine` daemon wiring), `PR-W5-02` (`5eb867d`/`cc87123`, systemd sandboxes, thermal governor, watchdog) |
| Debt & Wave 6 (4 GB Scale) | Done | `PR-DEBT-01/02` (runtime wiring & test hygiene), `PR-W6-01` (Companion S2S wire/jitter/arbiter), `PR-W6-02` (300K modular cortex `Bin1bU16Col`/`Int4U16Col` within 4 GB CoolPi cap) |

## Control Audit, Pre-Training Hardening & Final Release Queue

| PR | Branch | Status | Scope |
|---|---|---|---|
| `PR-AUDIT-01` | `feat/audit-biocore-numerics-bion` | Done | `AdexTier1` saturation (`B-02`), `ModularCortexEngine` EC clamp/fault-latch (`B-03/04`), `.bion` v15 strict flags/reserved (`B-05`), remove `Gen2FullPlasticity` (`A-01`) |
| `PR-AUDIT-02` | `feat/audit-systemd-shm-storage` | Done | `light_ai.service` `MemoryMax=1150M`/`MemorySwapMax=0` (`C-02`), `SO_PEERCRED` (`C-04`), SHM `ftruncate` guard (`C-06`), `STORAGE_GUARD_STRICT=1` (`C-07`) |
| `PR-AUDIT-03` | `feat/audit-voice-kws-s2s-wiring` | Done | Real KWS wake trigger (`C-05`) and Companion S2S playback/arbiter/barge-in wiring in `light-ai-voice` (`C-03`) |
| `PR-AUDIT-04` | `feat/audit-curiosity-fetch` | In Flight | Real pinned-IP HTTPS transport via dynamic OpenSSL 3.x `dlopen`, SNI/X.509 verify, RFC 9112 smuggling guards (`C-01`) |
| `PR-AUDIT-05` | `feat/audit-licenses-and-docs` | Current | `audit_licenses.sh` (`strict_core=1` for `light_ai`, 6 Bio-AI tools, `light-ai-fanout`), `--pool 2` ops sync, `THIRD_PARTY_LICENSES.md`, `state.md`/`roadmap.md` SSOT |
| `PR-STAGE1-FIX` | `feat/stage1-training-gates-fix` | Next | Stage-1 training safety: `rss_limit_bytes = 2736783360`, calibrated `bias_current_na < 8.0`, Phase 1 `validate_phase_gates()`, `w_curr` `[0.02, 3.8]` saturation check, post-sleep `ion_drift_max` export guard |
| `PR-W5-03` | Host-PC SSH Ops | Final Gate | Isolated Dry-Run Gate -> Clean-Genesis Gate -> Stage-1 training (`gen0..gen3`) -> 24h CoolPi RK3588 soak (board quiesced, `aurora-bridge.service` paused/masked) |
| `PR-W5-04` | `docs/final-ssot-signoff` | Post-Soak | Record verified 24h soak & Stage-1 acceptance metrics and release sign-off |
