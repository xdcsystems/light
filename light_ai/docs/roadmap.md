# Roadmap (`light_ai` / Aurora Bio-AI)

Active engineering roadmap for `feat/bio-ai` on CoolPi RK3588.

- **Pre-Bio-AI 2026 CV milestones (`M1..M6`, `PR #103..#184`):** completed and archived untouched at [`archive/roadmap_master_m1_m6.md`](archive/roadmap_master_m1_m6.md).
- **Live system snapshot, benchmarks & traps:** see [`state.md`](state.md).

## Completed `feat/bio-ai` Milestones

| Milestone | Commits / PRs | Status | Key Deliverables |
|---|---|---|---|
| BioCore CPU NEON FP64 + `.bion` v15 | `4633e87`, `19ecadb`, `b64427a`, `b5e33d5`, `8a5b947` (`PR #211..#214`, `PR-2B`) | Done | C++17 gates/deps, core contracts, deterministic CPU NEON FP64 BioCore, `.bion` v15 persistence + `bion_inspect`, CPU `BioEngine` (DA-STDP, BG, GRN68), TSan suite |
| Telemetry HTTP/SSE daemon | `21e205a` (`PR #215`) | Done | `light-ai-telemetry` HTTP/SSE server, SHM snapshot ring, real-time Bio-AI state streaming |
| `PR-3A.4` Mali-G610 OpenCL 3.0 Stage 1 + Stage 2 | `d655483` | Done | `float2` DD OpenCL 3.0 kernels (`FP_CONTRACT OFF`), coherent DMA-BUF `retina_y8_inject` + `sync_fd`, `ocl_precompile`, `biocore_mali_bench` RK3588 10k soak (`p99=0.776 ms`, `ion_drift=2.850e-14`) |
| `PR-HARDEN-1` (9 P0 + 26 P1) | `42b6c1c` | Done | BioCore numerics/fail-closed backends/A-B writer hardening, telemetry RFC9112 smuggling + Slowloris + SHM + token scrubbing, IPC ring wraparound, RPATH lock safety, atomic `ocl_precompile` |

## Active PR Queue

Execution order: `PR-DOCS-1` -> `PR-STL-1` -> `PR-NOEXCEPT-1` -> `PR-ISA-1` -> `PR-VERIFY-1` -> `PR-HORIZON-1`.

### 1. `PR-DOCS-1` (Current) -- Docs Archive, Bio-AI SSOT Reset & Hygiene

- **Scope:** Archive `master` `state.md` and `roadmap.md` untouched under `docs/archive/`; replace with concise, 100% ASCII Bio-AI SSOT `docs/state.md` (`<= 350` lines) and `docs/roadmap.md` (`<= 150` lines); refresh `architecture.md`, `development.md`, `board_sdk_and_ops.md`, and `README.md` to match `feat/bio-ai`.
- **Exit criteria:** Zero stale CV-only claims or hardcoded host/LAN paths, zero non-ASCII bytes, `scripts/rules_lint.sh` `PASS (0 findings)`, clean rename-aware git history.

### 2. `PR-STL-1` -- RT & Core STL Container / Allocation Hygiene

- **Scope:** Audit and tighten STL usage across BioCore, telemetry, and pipeline hot paths to enforce zero post-init dynamic allocation, fixed-capacity POD containers, and explicit `<charconv>` / bounded formatting rules.
- **Exit criteria:** Zero dynamic allocations on step/frame hot paths (`0/0` page faults maintained on RK3588), `light_ai_tests` + `light_ai_tests_tsan` + `tidy_run.sh` green.

### 3. `PR-NOEXCEPT-1` -- Error-Model & `noexcept` Cleanup

- **Scope:** Remove remaining `noexcept` in `modules/telemetry/http_server.hpp:52`; close the 2 non-blocking `PR-HARDEN-1` follow-ups (`bion_ab_writer.cpp` `is_fatal_slot_error()` treating `Errc::NoMemory` as fatal; `cpu_neon_fp64_backend.cpp` `init()` preserving `curator_` like `import_state()`).
- **Exit criteria:** Consistent `Status`/`Errc` error handling across all first-party modules, unit tests covering `Errc::NoMemory` fatality and `curator_` preservation, `rules_lint.sh` and TSan green.

### 4. `PR-ISA-1` -- ISA / NEON & OpenCL Kernel Alignment

- **Scope:** Align ARMv8.2-A / NEON FP64 and Mali-G610 OpenCL 3.0 kernel math, memory layout, and compiler flags (`-mtune=cortex-a76.cortex-a55`, `FP_CONTRACT OFF`) for tighter CPU/GPU parity and sustained L2 `W_hot <= 768 KiB` compliance.
- **Exit criteria:** Verified RK3588 CPU vs Mali parity (`ion_drift_max <= 1e-12`, no `p99` regression on `biocore_mali_bench` Stage 1 & Stage 2), full unit + TSan pass.

### 5. `PR-VERIFY-1` -- End-to-End Verification, License Audit & Config Migration

- **Scope:** Expand `strict_prefixes` in `scripts/audit_licenses.sh` to cover all Bio-AI and telemetry binaries; complete 2-phase `.claude/settings.local.json` host-path migration; run full RK3588 verification sweep (unit, TSan, `tidy_run.sh`, `rules_lint.sh`, `audit_licenses.sh`, `biocore_mali_bench` soak).
- **Exit criteria:** All CI/board gates green with zero allowlist regressions, zero hardcoded host paths in tracked config, verified LGPL-3.0 `DT_RPATH` compliance across every shipped binary.

### 6. `PR-HORIZON-1` -- Next-Horizon Bio-AI Integration & Scaling

- **Scope:** Integrate live CV + retina DMA-BUF + BioEngine + telemetry end-to-end on RK3588 and prepare multi-region scaling within the 4 GB RAM and `W_hot <= 768 KiB` envelope.
- **Exit criteria:** Sustained real-time end-to-end RK3588 soak with bounded latency, zero RSS/FD growth, `M_total_ref[4]` conservation `<= 1e-9`, and live telemetry streaming.
