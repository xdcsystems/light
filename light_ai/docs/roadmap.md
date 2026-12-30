# Roadmap (`light_ai` / Aurora Bio-AI)

Canonical engineering roadmap for `feat/bio-ai` strictly targeting **CoolPi RK3588 4 GB LPDDR4X ONLY** (Waves 0-8, Gate 0, Batch 3
Feature Freeze, Day-0 DAG). Keep this file strictly under **150 lines**.

- **Pre-Bio-AI 2026 CV milestones (`M1..M6`, `PR #103..#184`):** archived untouched at
  [`archive/roadmap_master_m1_m6.md`](archive/roadmap_master_m1_m6.md).
- **Live system snapshot, verified benchmarks, closed dead-ends & methodology:** see [`state.md`](state.md).

## Locked Architectural Constraints (CoolPi RK3588 4 GB ONLY)

- **Hardware Lock:** CoolPi RK3588 **4 GB LPDDR4X ONLY** (`usable_RAM = 3,891.00 MiB`, 5-daemon cap `2,862 MiB <= 2,867.20 MiB`,
  `MemAvailable >= 600 MiB`, `CmaFree >= 150 MiB`, `MemorySwapMax=0`, NVMe only). Gen-2 16-32 GB / ROCK 5B+ is **not planned**.
- **Profile A1 (LOCKED):** `16 x 300K` neurons (`E=241,434`, `I=58,566`), `F=1000`, `6 x CompactInt4Csr` + `10 x CompactBin1bCsr`
  (`649.72 MiB`), `EC=91.55 MiB`, fixed `40.34 MiB`, True Stripped RSS `781.61 MiB`, cortex cap `<= 890 MiB`, `W_hot <= 748.5 KiB`.
- **Zero physical body & zero cerebellum:** Permanently excluded. The 48N basal ganglia slice `[208, 256)` governs cognitive,
  attentional, and communicative gating only (`CuratorVoice`, `kQuietWatch`).
- **2-Tier Direct Thought-to-Voice (Textless) & No Zipformer/ShadowAsr (locked 2026-12-26):** Zero text-string TTS middleman and zero
  `Zipformer`/`ShadowAsr` (`PR-INT-08` banned; `346` merged). Universal PCM/AEC/barge-in sink (`SpeexDSP` AEC, `< 200 ms` barge-in)
  serves Producer A (`Vocos 24 kHz` FP16 on `CORE_2` + NEON iSTFT OLA) and Producer B (Companion S2S).
- **Full RK3588 SoC split:** `light_ai` (A76 `4-7` + A55 `0-3`, `Slice=light-ai-rt.slice`, `1150M`, `0 libsqlite3`, `NPU CORE_0/1` via
  `--pool 2`, Mali-G610 plain in-order queue); `light-ai-voice` (A55, `1600M`, sole owner of `NPU CORE_2` + ALSA/VAD + SQLite WAL);
  `light-ai-telemetry` (A55, `24M`); `light-ai-curiosity` (A55, `64M`, `SO_PEERCRED`, OpenSSL 3.x); `aurora-guard` (A55, `24M`).

## Completed Waves (Waves 0-8, Gate 0 & Batch 2+ @ `36119bba`)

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
| Wave 8 & Batch 2+ | Done | `36119bba`: 14 PRs merged (`352`, `372..374`, `376..378`, `382..385`, `388..390`), `668k/154k` checks PASS |

## Batch 3 Feature Freeze (`K-52..K-61`, Bridge Queue `393..440`)

Hard **Feature Freeze Batch 3** declared `2026-12-29` after `K-61`. Zero new feature PRs until 3-wave merge completes.

- **Wave A (Core C++/IPC contracts, 8 PRs):** `393`, `399`, `403` (`PairManifest`/`Fpred v2`/`rpe_timescale`), `418`, `431`
  (`speech_tag_capture`), `432` (`guard_boot_seqlock` `<=50 ms` non-RT prime), `438` (`UpgradeFreezeInterlock` +
  `UtteranceRateLimiter`), `439` (`alsa_drift_guard`). Gate: full `./scripts/build.sh` (Release + unit + TSan + 2-pass tidy) + Tree
  SHA-256 lock + SSH-signed push to `feat/bio-ai` (`verified=True`).
- **Wave B (C++ consumers & Python gates/runners, 26 PRs):** `415` (`nightly_sleep_fsm`), `419` (`live_upgrade_manager` + interlock),
  `420` (`teacher_attention_gate`), `423` (`bg_autonomy_guard`), plus all K-52..K-61 Python gates (`396`, `405`, `407`, `409`, `411`,
  `413`, `414`, `416`, `417`, `421`, `422`, `424`, `425`, `427..430`, `433..437`). Gate: full `./scripts/build.sh` + TSan +
  `bio_batch3_freeze_gate.py` (`telemetry_registry v1`, `flux-status`, `golden-update justification`) + Tree SHA-256 + signed push.
- **Wave C (Docs & capture protocols, 2 PRs):** `441` (`capture_protocols_b_c2_d.md` + `exp_d_schedule_generator.py`), `440`
  (`docs/roadmap.md` + `docs/state.md` sync, supersedes `426`). Gate: full `./scripts/build.sh` + TSan (even for docs-only wave) +
  Tree SHA-256 + signed push (`verified=True`).

- **Mandatory Post-Merge Board Hygiene (Immediately After Wave C Push):**
  1. Delete all merged/superseded local `feat/pr-*` branches on CoolPi (retain only `master` and clean `feat/bio-ai`).
  2. Archive processed `bridge/inbox/*` (`< 393` + Batch 3) to `bridge/inbox_archive/` and old `bridge/outbox/*` (`< 393`) to
     `bridge/outbox_archive/`.
  3. Archive historical `neon_k7..k51` under `artifacts/agent_state/archive/` (Drive backups preserved); verify `eMMC <= 75%` and
     `git worktree list == 1`.

## Day-0 Hardware Execution Plan (`Dress Rehearsal` -> `T1..T8` -> `72h Gen-0`)

1. **Pre-Day-0 Dress Rehearsal (`<= 30 min`, read-only over `feat/bio-ai`, NVMe staging only):** Static path/permission/registry audit
   in production dir (read-only), full `room_preflight` + `session_tract_lag`, shortened DAG `T1..T8` with real ALSA mic+playback
   (`60-120 s`) + injected corrupt JSON STOP check, mini-night `S0..S7` + `kill -9` + upgrade-in-`S6` check, one-touch audit + 72h
   digest dry-run, SHA-256 verdict (`rehearsal_go` / `rehearsal_stop`).
2. **8-Stage Day-0 Hardware DAG (`T1..T8`, `bio_day0_dag_orchestrator.py`, zero overlap on CoolPi):**
   - `T1..T2`: Core C++/TSan/Mali parity & 300K RSS proof (`cgroup <= 1000 MiB`, `sys <= 2867 MiB`, `swap=0`, `majflt=0`, `Oops=0`).
   - `T3..T4`: Burn-in, RT jitter (`p99 <= 1.0 ms`), 6h soak rehearsal, `S0..S7` sleep FSM & 3-cycle consolidation retention (`>= 0.70`).
   - `T5` (Exp C2 live): `DistilHuBERT L2` (`5x256/24`) primary (`>= 24` speakers), `HuBERT-base L6` control (`30-50%` speakers).
   - `T6` (Exp B live): Native 24 kHz single-speaker Vocos (`LSD <= 2.00 dB`, `session_tract_lag_samples`, HIL `self_voice == 100%`).
   - `T7` (Exp D live, date limit lifted 2026-12-27): 20 objects x 8 clips x 15 sessions, `exposure <= 30 ms`, validator + SHA-256 +
     Neon sign-off + 7 anti-shortcut blocks.
   - `T8` (Day-0 LRR): 5 unconditional Gen-0 red lines (`HW/RAM`, `Biophysics/Mali`, `Sensorics/AEC`, `Consolidation/Autonomy`,
     `4/4 operator fire-drills 2/2`).
3. **Day-0 -> Day-3 72h Gen-0 Live Launch (`T0` evening start preferred):** 5 checkpoints (`T0+0`, `T0+6h`, `Morning 1`,
   `T0+24h/Morning 2` with `M=3` windows & `0.025x` bio-time, `Morning 3`); one-touch append-only operator log; 2 consecutive STOP
   events = abort & RCA.
4. **Honest `NO-GO` Forks (`T5` / `T6`):** `T5 NO-GO` blocks speech plasticity only (`da_stdp_gate=0` for speech); `T6 NO-GO` blocks
   live 24/7 speaker output only (`self-voice` risk = 0); double `NO-GO` permits short-term `"observer"` 24/7 mode only when all 5 red
   lines pass + retake dates + non-speech curriculum + written owner sign-off. Partial noisy-axis failure = applicability boundary.
