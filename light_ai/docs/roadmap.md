# Roadmap (`light_ai` / Aurora Bio-AI)

Canonical 30-PR engineering roadmap for `feat/bio-ai` on CoolPi RK3588 (Waves 0-6). Keep this file strictly under **150 lines**.

- **Pre-Bio-AI 2026 CV milestones (`M1..M6`, `PR #103..#184`):** completed and archived untouched at [`archive/roadmap_master_m1_m6.md`](archive/roadmap_master_m1_m6.md).
- **Live system snapshot, benchmarks & traps:** see [`state.md`](state.md).

## Locked Architectural Constraints (2026-12-19)

- **Zero physical body & zero cerebellum:** Permanently excluded. The 48N basal ganglia slice `[208, 256)` (`kBgMotorSliceBegin/End` legacy symbol names) governs cognitive, attentional, and communicative gating only (`CuratorVoice`, `kQuietWatch`).
- **2-Tier Direct Thought-to-Voice (Textless, locked 2026-12-20):** Zero text-string TTS middleman in `light-ai-voice`. `BgState` `[208, 256)` + `CuratorVoice` + negative training gate internal thoughts; universal PCM/AEC/barge-in sink (`plughw:2,0`, `libspeexdsp-dev` BSD-3-Clause, `5-10 ms` fade-out before `snd_pcm_drop()`) serves Producer A (on-board `Vocos` FP16 on `CORE_2` + NEON iSTFT OLA + in-process `16-64` `100-bin fp16 Mel` bank, `< 260 MiB` RSS, MIT) and optional Producer B (companion Russian S2S over LAN).
- **Full RK3588 SoC split:** `light_ai` (single RT daemon, `0 libsqlite3`, A76 `4-7` + A55 `0-3`, `NPU CORE_0/1` via `--pool 2`, Mali-G610 Tier 0 + Tier 1, MPP/RGA/V4L2); `light-ai-voice` (A55, `MemoryMax=1600M`, sole owner of `NPU CORE_2` KWS/ASR/Vocos + ALSA/VAD + `libsqlite3` WAL on NVMe); `light-ai-telemetry` (A55 HTTP/SSE); `light-ai-curiosity` (A55 `systemd` sandbox, allowlist + SSRF guard, `untrusted_web` quarantine).

## Completed `feat/bio-ai` Foundation

| Milestone | Status | Summary |
|---|---|---|
| S1-S2 BioCore CPU + `.bion` v15 + Telemetry (`PR #211..#215`, `PR-2B`) | Done | C++17 gates, deterministic CPU NEON FP64 BioCore, `.bion` v15 A/B writer, `bion_inspect`, `BioEngine`, `light-ai-telemetry`, TSan |
| `PR-3A.4` Mali-G610 OpenCL 3.0 + `PR-HARDEN-1` | Done | `float2` DD kernels (`FP_CONTRACT OFF`), coherent DMA-BUF retina + `sync_fd`, `ocl_precompile`, `biocore_mali_bench`, 9 P0 + 26 P1 hardening |
| Hygiene & Perf Stack (`PR-DOCS-1`, `PR-STL-1`, `PR-NOEXCEPT-1`, `PR-ISA-1`, `PR-VERIFY-1`, `PR-HORIZON-1`, `PR-PERF-MALI-1`, `PR-PERF-HH-1 v2`) | Done | RT STL hygiene, error-model cleanup, Gronwall horizon, OpenCL ABI checks, `adex_tier1_bench`, license/RPATH/public-hygiene audit |

## Canonical 30-PR Roadmap (Waves 0-6)

### Wave 0 -- Base Sync, Tier 0 Parity Blockers & SSOT

| PR | Name | Status | Scope |
|---|---|---|---|
| `PR-W0-01` | `PR-SYNC-REFS` | Done | Align local and remote `feat/bio-ai` refs and push accumulated stack |
| `PR-W0-02` | `PR-FIX-G4-G5-G3` | Done (`7d60ad8`) | G4 retina BG `[208, 256)` mask, G5 DA-STDP `+/-0.25` clamp & gated `e_ij` consume, G3 GRN68 per-neuron `homeo_scale` (`38u` ABI) |
| `PR-W0-03` | `PR-T0-INIT-CURATOR-GUARD` | Done (`a6b10bd`) | Preserve `CuratorVoice` config and anti-spam backoff timers across `CpuNeonFp64Backend::init()` |
| `PR-W0-04` | `PR-DOCS-SSOT-2` | Current | Refresh `docs/state.md` and `docs/roadmap.md` to 27-PR SSOT; make `adex_tier1_bench` fail-closed in `scripts/audit_licenses.sh` |

### Wave 1 -- SoC Audit, Trainable Tier 1 AdEx, Hybrid Bridge & `gen-0` Harness

| PR | Name | Type | Scope |
|---|---|---|---|
| `PR-W1-01` | `PR-HW-AUDIT-PROBE` | `[PAR]` | Read-only CoolPi RK3588 hardware probe (ALSA/I2S/PDM/VAD DTS, RGA Y8, MPP H.265) |
| `PR-W1-02` | `PR-TIER1-ADEX-KERNEL` | `[CP]` | Trainable Tier 1 AdEx OpenCL kernel (`4K-15K N`, fast k-WTA, 3-factor DA gate) |
| `PR-W1-03` | `PR-HYBRID-TIER-1` | `[CP]` | Shared `cl_context` Tier 0 <-> Tier 1 spike bridge (device-resident, zero host copy) |
| `PR-W1-04` | `PR-B1-NPU-TENSOR-GEN` | `[PAR]` | Generalize `RknnEngine` for audio/EC tensors and Vision `--pool 2` (`CORE_0/1`) |
| `PR-W1-05` | `PR-B2-RGA-RETINA-Y8` | `[PAR]` | Hardware `Y8` (`retina_y8`) output path in `RgaResizer` |
| `PR-W1-06` | `PR-C2-GEN0-HARNESS` | `[PAR]` | `tools/gen0_seed_writer`, `EventSocialReward` bridge, core audit log |

### Wave 2 -- Voice Pipeline (`light-ai-voice` on `CORE_2`), Training P0-P1 & Telemetry

| PR | Name | Type | Scope |
|---|---|---|---|
| `PR-W2-01` | `PR-B3-AUDIO-ALSA-VAD` | `[PAR]` | ALSA capture (`16 kHz` S16_LE) + VAD sleep wake `< 200 ms` on A55 |
| `PR-W2-02` | `PR-B4-NPU-VOICE-PIPELINE` | `[PAR]` | New `light-ai-voice` target: KWS + ASR + TTS exclusively on `NPU CORE_2` |
| `PR-W2-03` | `PR-C3-TRAINING-P0-P1` | `[CP]` | `tools/training_harness`: Phase 0 (`gen-0 -> gen-1`) and Phase 1 (`gen-1 -> gen-2`) |
| `PR-W2-04` | `PR-TELEMETRY-EXT-1` | `[PAR]` | Extended live Bio-AI SHM/SSE telemetry and Viewer observability |

### Wave 3 -- BG Per-Channel, `.bion v15 -> v16`, MPP H.265 Clips & Full SoC Stress Gate

| PR | Name | Type | Scope |
|---|---|---|---|
| `PR-W3-01a` | `PR-BG-PER-CHANNEL` | `[CP]` | Per-channel credit assignment in basal ganglia (eliminates BG lock-in) |
| `PR-W3-01b` | `PR-BION-V15-BG-MALI-PERSIST` | `[CP]` | Serialize `BgState` (`208 B`) in `.bion v15`, `export_bion_v15()` on Mali, legacy `homeo_scale_` import sync |
| `PR-W3-01c` | `PR-TRAINING-P2-CURATOR` | `[CP]` | Phase 2 training (`gen-2 -> gen-3_curator.bion`), `CuratorVoice` reboot/abort verification |
| `PR-W3-02` | `PR-B5-MPP-ENC-H265-NVME` | `[PAR]` | Native `MPP_CTX_ENC` episode clips to NVMe + H.265 decode |
| `PR-W3-03` | `PR-B6-STRESS-CMA-BUS` | `[CP]` | Full RK3588 LPDDR4X bus, CMA, and Mali `p99` simultaneous stress gate |
| `PR-W3-04` | `PR-PERSIST-V16` | `[CP]` | `.bion v16` format extension for Tier 1 AdEx state and clean migration |
| `PR-W3-05` | `PR-VOICE-SINK-VOCOS-AEC` | `[PAR]` | Textless universal sink in `light-ai-voice` (`ipc_contracts.hpp` + voice only): `24->48 kHz` PCM ring (`plughw:2,0`), `libspeexdsp-dev` AEC + `5-10 ms` fade-out barge-in, `Vocos` FP16 (`CORE_2`) + NEON iSTFT OLA (`768`-sample tail); gated on `PR-W3-03` CMA/bus delta |

### Wave 4 -- CLS Long-Term Memory, Non-Motor Sleep SWS/REM & Autonomous Curiosity

| PR | Name | Type | Scope |
|---|---|---|---|
| `PR-W4-01` | `PR-C5-CLS-MEMORY-TIER2` | `[CP]` | Tier 1 attractor <-> SQLite WAL (`episodic.db`/`knowledge.db` in `light-ai-voice`, `untrusted_web` quarantine) |
| `PR-W4-02` | `PR-C6-SLEEP-SWS-REM` | `[CP]` | Non-motor SWS/REM sleep consolidation (zero cerebellum) + paired eMMC backup |
| `PR-W4-03` | `PR-CURIOSITY-WEB-1` | `[PAR]` | Isolated `light-ai-curiosity` A55 sandbox: boredom/hunger trigger, allowlist + SSRF guard + `lexbor`, `untrusted_web` quarantine, `EventCuriosityNovelty` (`DA <= 0.25 * DA_social`, no STDP) |
| `PR-W4-04` | `PR-VOICE-LATENT-BANK` | `[PAR]` | Producer A (depends on `PR-W3-01c`, `PR-W3-05`; `< 260 MiB` RSS, MIT): in-process `16-64` `100-bin fp16 Mel` bank in `light-ai-voice` steered by low-rate `BgState`/`CuratorVoice` directives + `EventSocialReward`; negative training vs inner-thought leakage |

### Wave 5 -- End-to-End Runtime, Ops Hardening, 24/7 Soak & Final SSOT

| PR | Name | Type | Scope |
|---|---|---|---|
| `PR-W5-01` | `PR-RUNTIME-DAEMON-1` | `[CP]` | Wire `BioEngine` end-to-end inside `light_ai` RT daemon with live CV + voice IPC |
| `PR-W5-02` | `PR-OPS-HARDEN-1` | `[CP]` | `systemd` sandboxes, thermal governor IPC pause (`voice`/`curiosity`), watchdog & recovery |
| `PR-W5-03` | `PR-E2E-SOAK-24X7` | `[CP]` | Continuous 24/7 CoolPi RK3588 end-to-end soak (RAM/CMA/FD/ion-drift/thermal gates) |
| `PR-W5-04` | `PR-DOCS-2` | `[CP]` | Final release SSOT documentation sync and acceptance sign-off |

### Wave 6 -- Optional Companion Russian S2S Producer (Post-Release)

| PR | Name | Type | Scope |
|---|---|---|---|
| `PR-W6-01` | `PR-VOICE-COMPANION-S2S` | `[OPT]` | Producer B (excluded from `PR-W5-03/04` gates; gated on Russian smoke test): companion PC/GPU streaming Russian S2S native decoder over LAN (runtime config/env endpoint, PCM/Opus) into CoolPi's PCM/AEC/barge-in sink, steered by on-board `BgState + CuratorVoice` |
