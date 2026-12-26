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
| `PR-PROBE-01..06d` | Measured | Learnability probe, CPU only, merged (`4145ec6`); results in [`learnability.md`](learnability.md) |
| `PR-PROBE-06` | Measured | Learning probe: CPU only, network copy, Variant V; parts 6a-6d pass on two seeds; next step is an owner decision |
| `PR-INT-04` | Done | Wire `VocosRknnBackend` (`--vocos-model`, `CORE_2` serialized, fixed-grid hop pacing, barge-in dedup) |
| `PR-KWS-01` | NPU run PASS, live check open | Wake word "Avrora" / "Avi" v3, threshold 0.9: live board recordings 29/29 and 28/30 (voice 1), 30/30 and 24/29 (voice 2, unseen); 5 false wakes in 4 h of speech, 1 in 0.54 h of noise and music. NPU run 2026-12-25 through the real `VoiceNpuStage`: PASS, `p99` 0.66 ms, largest difference from the reference 0.0011. Do not retrain: [report](https://drive.google.com/file/d/15dgtrbLcj0TBTFWUz6SiZHmvuqVRWeRV), [code and weights](https://drive.google.com/file/d/11vvx84XYpu6aMeTplvOjpi6kG1CB_FPi) (owner access) |
| `PR-SYN-01` | Approved by the owner (2026-12-25) | Move the probed synapse dynamics into the working code. Required before training phases 1-2, limit calibration and `PR-INT-09`; variant B approved by the owner (2026-12-26): 5 ms synaptic current decay, `g_axial` 1.0 instead of 0.25, non-uniform input, 6 nA (range 4-7.5 nA). Working values change only inside this PR; CPU/Mali parity, soak, stability with non-uniform input and rate calibration are required. Do not re-evaluate variants |
| `PR-INT-05..N` | **Next** | Remaining Wave 7 binary wiring (`MppClipEncoder`, Y8 retina/Tier 1) |
| `PR-FIX-06b` | Done | `.bion` checkpoints written outside the RT thread; thermal/sleep decoupling; sleep blocked by motion, not static detections |
| `PR-FIX-06c` | Done | Single-use social reward, `e_ij` kept at zero RPE (CPU), eMMC backup directories and config templates |
| `PR-SMOKE-01` | Done | `light-ai-voice` and `soc_stress_gate.sh` run without a KWS model; `tools/vocos_npu_smoke` (NPU run PASS 2026-12-25, `p99` 3.01 ms of 10.67 ms) |
| `PR-FIX-06d` | Done (`a2e86c3`) | Core replaces a stale shared-memory segment of another size and refuses to start without the configured seed genome (found by the Smoke Gate) |
| `PR-VOCOS-01` | Done | Vocos with neighbour frames (27 + 16 + 27), before `PR-INT-05`. Merged (`161333c`), NPU run PASS 2026-12-25, `p99` 5.33 ms of 10.67 ms. Quality study and converted models are ready, do not repeat: [`vocos_model.md`](vocos_model.md), [models and full report](https://drive.google.com/drive/folders/1-eCPlkOrRhfju9bXXla926b6dN-EaQL1) (owner access) |
| `PR-FIX-07` | Merged (`4f209ce`), live check FAILED 2026-12-26, reopened | Voice must not interrupt itself (found by Smoke Gate part 2). Job 212 on board recordings, reference shifts 40/80/100/120 ms: echo-only false triggers 0 of 3, "stop" 15/15/14/14 of 17, speech files with a false trigger 0/0/1/1 of 6. Known limit: after a 2x volume jump between phrases 13 of 17 and 1-2 of 6. Earlier jobs 207, 209 and 211 failed (peak-ratio gain estimate, then an instantaneous-ERLE rule); do not repeat. Live check 2026-12-26 with the fix installed: FAIL, 1 of 3 phrases played to the end, self-interruption 0.31-0.43 s after the start; the gain estimate was about 0.06 while the same echo in the recordings gives about 0.45, ERLE stayed near 0 dB; the replay does not reproduce this, so its result is not acceptance. Root cause still open. Rule from now on: a sound fix is Done only after an unattended check of the installed service on the board (own phrases only, back-to-back and after an interruption, no self-interruption); only then the owner is invited. Instructions to the person must not go through the audio path under test |
| `VLB1` sound bank v1 | Approved by the owner (2026-12-25) | 20 wordless female sounds, 4 per tone, for `PR-INT-05`. Passes the bank inspector; listened to after Vocos on x86, not run on the board. SHA-256 `f979aa7860c992247fec2b4c0dbfb736d56b67b7e71cd76d2d58907ea3d4524e`. Do not repeat: [bank, clips and scripts](https://drive.google.com/file/d/16JuFu50DYb8ctcTexIxw-UX26doUnGCm) (owner access) |
| `PR-DOC-01` (part 1) | Done (`5b71d9e`) | Piper leftovers removed (job 210, board gates and review passed) |
| `PR-TEACH-01` (part A) | Accepted, merge in plan order | Teacher scripts and `lesson_gate.sh`. Version 3 on Linux: gateway tests 86/86, checker time limit fixed, exam checked by an independent solver (40 seeds x 200 tasks, 0 mismatches). The lesson parser stays in `PR-TRAIN-00` |
| `VLB1` bank builder | Done (`815b689`) | `scripts/voice_bank/` for `PR-INT-05`. The real loader accepts the sample bank, mel matches the reference; not run on the board, no sound check. [Acceptance](https://drive.google.com/file/d/130ey0C5LqyKceFjmHT1UXYOEX6frVZbz) (owner access) |
| `PR-GUARD-01` | In progress | Training guard and safe stop; part 01a (core) is split into telemetry/contracts first (job 214: merged, `36ba2c9`), then hold and slot protection (job 215: gates failed only because new tests opened the live `/light_ai_core_ipc_v1` segment; test-only fix requested, cause reproduced on x86, do not re-investigate; job 216: board tests pass, only clang-tidy complexity findings remained, fixed in job 217: gates OK, review asked to remove two false-hold races, reproduced on x86; job 219: gates OK, review APPROVE, merged, `bdcc85e`, do not redo). Part 2b (rate and weight monitoring, job 223): gates OK, review APPROVE, merged 2026-12-26, `c758e97`, do not redo. Since this merge the core closes the plasticity gate, and reopens it after 5 clean windows, when the network is silent under stimulus or fires above 80 Hz, also with `guard_required = 0`; the process keeps running. Part 01b rules (job 228: gates OK, review APPROVE) merged 2026-12-26 with a test-only `Busy` retry fix, `fe81f5a` and `049de66`, do not redo. Part 01b sensors, guard daemon, systemd units and `board_test_guard.sh` (job 230: gates OK, review APPROVE, 144 x86 suites clean on the merged tree) merged 2026-12-26, `69d461a`..`b8c7fba`, do not redo. Not checked yet: the guard as a live systemd service on the board. Review notes to handle before training: `*_confirm_samples` above 1 counts ticks, not new samples (fix accepted, `PR-GUARD-01d`); the harness lingers 50 ms after `train_state=3` (part 4 of `PR-TRAIN-00`, check on the board). The lint/tidy script change that covers `modules/guard` cannot go through the bridge (job 229 rejected: protected paths); merged 2026-12-26 by direct owner decision without a bridge review, `ac6d88c`, do not redo. `PR-TRAIN-00`: parts 1-3 (jobs 222, 226, 227, joint job 231: gates OK, review APPROVE) merged 2026-12-26, `b860c5a`..`8b76fe8`, do not redo; part 4 (guard, telemetry, limits) accepted, bridge job 232 next; part 5 (promotion, session cards, training unit) and the guard `confirm_samples` fix (`PR-GUARD-01d`) accepted, 148 x86 suites clean on the whole chain, bridge job 233 after that; minor review notes of job 231 are in work. A joint eval run with `aurora-guard` on x86 finished cleanly 3 of 3 (not run on the board). Part 01c (host watcher) is accepted: 30/30 tests, checked against real part 01a telemetry JSON, merged (`94691ee`). `board_test_guard.sh` (507 checks) and the guard systemd units (34 checks) from part 01b are accepted, merge together with 01b. Board baseline 2026-12-26 (gen-0 core, camera on, voice off, 10 min; do not repeat before 300K): RT jitter p99 at most 0.078 ms, telemetry gap at most 20.31 ms, core memory 176 MiB, SoC at most 46.2 C, network silent as expected before `PR-SYN-01`. Board facts checked 2026-12-25: a `BindsTo` service stops 20 ms after the guard is killed and stays down |
| `PR-W8-01..05` | Queued | Wave 8 hybrid fast predictor (`CORE_2` + C++17 online head + nightly swap, before 72h soak) |
| `PR-W5-03` | Queued | 72h CoolPi soak (`AC-SOAK-300K`, bridge paused; pre-soak `light-ai-voice` restart w/o `curiosity`) |
| `PR-W5-04` | Queued | Signed Stage-2/3 300K release & final acceptance metrics sign-off |

Order of the remaining work (approved 2026-12-25): board update and one live session with the owner (sound, "stop", wake word), `PR-GUARD-01`, `PR-TRAIN-00`, `PR-TEACH-01`, `PR-INT-05`, `PR-SYN-01`, training phases 0-2, `PR-INT-06..08`, `PR-INT-09`, `PR-SLEEP-01`, `PR-TRAIN-01`, training phases 3a-7, `PR-W8-01..05` (code may run in parallel with phases 3a-7), `PR-W5-03`, `PR-W5-04`. Wake-word acceptance runs in parallel and is due before phase 6 or `PR-W8-02`. Board update done 2026-12-26: `94691ee` and wake-word model v3 installed, services left stopped. The live-session task is ready, started only by the owner. Waking the core from sleep by the word is not part of that session: a gen-0 sleep pass lasts under one second; check it live once sleep is longer.
