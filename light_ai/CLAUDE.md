# light_ai -- working notes for Claude Code

Claude Code runs ON the CoolPi RK3588 dev board (Debian 11, aarch64, 3.8 GiB RAM, GCC 10.2 / glibc 2.31).
Full architecture/rules: [README.md](README.md), [CONTRIBUTING.md](CONTRIBUTING.md), [docs/state.md](docs/state.md), [docs/roadmap.md](docs/roadmap.md).
On-demand board SDK details, `BUILD_ON_A76` / `isolcpus`, `clangd`, and live-run/hardware-gate/USB-replug commands: [docs/board_sdk_and_ops.md](docs/board_sdk_and_ops.md).

## Mandatory Direct Opus Execution & Free Google AI Studio Policy
Never burn paid Claude quota on Claude subagents or raw log dumps:
1. **Zero Claude Subagents:** Do NOT spawn paid Claude subagents (`@commit-reviewer`, `@board-check`, `@gate-fixer`, `Explore`). Execute implementation, hardware gates, and final pre-merge code reviews **directly in the main Opus session**.
2. **Free Google AI Studio Worker (`~/.local/bin/ai_worker.sh fast`, ~15 MB RAM):** Mandatory first stop for any log/output `> 20` lines, `cmake`/`ctest`/`clang-tidy`/compiler error grouping, long diff summaries, and external doc/report proofreading (`cmd 2>&1 | ~/.local/bin/ai_worker.sh fast "<task>"`). Only `fast` mode exists on CoolPi (never invoke `pro`). Never send `.env`, keys, or secrets.
3. **Mandatory Direct Opus Final Review:** Every PR before merging into `feat/bio-ai` (or `master`) -- including patches authored externally -- MUST receive a direct line-by-line review in the main Opus session (checking zero stubs, reuse-first, fail-closed safety, numerical invariants, and zero linter gaming).
4. **No `sudo` Installs / No Source Toolchain Builds:** Never run `sudo` for package installs or system changes (only scoped `sudo -n` ops in [docs/board_sdk_and_ops.md](docs/board_sdk_and_ops.md)) and never attempt source builds of LLVM/Clang/GenMC/Gappa on CoolPi (Debian 11, 3.8 GiB RAM).

## Paths & Hard Storage Rules
- Workdir (physical NVMe path; `~/Projects/light` is an eMMC symlink): `/mnt/nvme_data/linaro/Projects/light/light_ai`.
- Git root: `/mnt/nvme_data/linaro/Projects/light`. `light_control/` and `light_sensor/` are strictly out of scope (never read, edit, stage, or commit).
- Owner files (never modify, delete, or `git add`): `TASK.md`, `task.txt`, `../view_aget.sh`, `../watcher.md`, `.claude/**`.
- Secret hygiene: never read, print, or echo `~/.config/light_ai/aistudio.env` or `GEMINI_API_KEY` into LLM context, chat, or logs (`~/.local/bin/ai_worker.sh` reads it internally).
- User-owned dirs (never delete/rewrite): `dataset*/`, `venv/`, `artifacts/`, `build-tidy/`. Agents only add new files to `dataset*/` and `artifacts/`.
- **HARD RULE -- `build/` is disposable.** `rm -rf build` must lose only regenerable outputs (CMake tree, binaries, test builds, tidy cache/logs, repeatable run logs/CSVs). Never write reports, audits, specs, diffs, `state.json`/`ledger.json`/`handoff*.md`, scripts, INIs, recordings, models, or kept baselines into `build/` (enforced by `PreToolUse` hook `scripts/guard_build_writes.py`). Homes:
  - INI profiles -> `config/` (`config/<name>.ini`; never overwrite/delete profiles you did not create; report edits to `config/light_ai.ini`).
  - Recordings/datasets -> `dataset_<name>/`; models -> `misc/` or `artifacts/archive_models/`; kept baselines -> `artifacts/baselines/`; ad-hoc scripts -> `artifacts/scripts/` (reusable -> `scripts/` or `tools/` via PR); reports/audits/reviews -> `gdrive:light_ai_docs/` via `rclone copy <file> gdrive:light_ai_docs/` (project docs -> `docs/` via PR); handoff/state -> `artifacts/agent_state/`; session scratch -> `$TMPDIR` (`/mnt/nvme_data/claude/tmp`, NVMe).
- Never write project/temp outputs to `/tmp` or home (eMMC wear).
- **Scripts:** check `scripts/`, `tools/`, `artifacts/scripts/` first (`grep -rlI`). Reuse before creating; never rewrite existing `artifacts/scripts/*`.

## Git, Branches & Gates
- Run `git status` before any checkout/merge. Uncommitted changes in `light_ai/` -> stop and ask; outside `light_ai/` -> leave untouched. Never `git add -A`, `git add .` from git root, `git commit -a`, `stash`, `reset --hard`, or force-push. Always stage explicit paths inside `light_ai/`.
- Branches: `fix/*`, `feat/*`, `refactor/*`, `docs/*`. Never push directly to `master` (or active integration branch). Default PR base: `feat/bio-ai` (active integration branch; `master` for mainline releases).
- Full gate (run directly in bash before PR/push): `./scripts/build.sh > build/gate.log 2>&1; echo rc=$?; tail -n 40 build/gate.log` (CMake + unit tests + TSan + 2-pass `clang-tidy-11`/`23` + `rules_lint.sh`). Narrow with `SKIP_TESTS=1` / `SKIP_TSAN=1` / `SKIP_TIDY=1`; strict A76 pinning: `BUILD_ON_A76=1`. Never override `isolcpus`/RT cpuset (`isolate_rt.sh on`) or run `taskset -c 0-7 ./scripts/build.sh`.
- License & hardware gates: ALWAYS run `bash scripts/audit_licenses.sh`; PRs touching `externals/biocore/`, `kernels/`, `tools/ocl_precompile.cpp`, or `tools/biocore_mali_bench.cpp` must also run `./build/ocl_precompile --cache-dir "${TMPDIR:-./build}/biocore_ocl_cache"` and `BUILD_ON_A76=1 bash scripts/a76_slot.sh ./build/biocore_mali_bench --cache-dir "${TMPDIR:-./build}/biocore_ocl_cache"`; PRs touching `src/npu/`, `include/npu/`, `src/media/rga*`, or `src/app/pipeline.cpp` must also run `./build/rga2_smoke` + 60s `--pool 2` (when `light-ai-voice` owns `CORE_2`; `--pool 3` standalone only) + `dmesg` (see `docs/board_sdk_and_ops.md`).
- Quick tidy on 1-3 changed `.cpp` TUs:
      TIDY_JOBS=2 TIDY_FILES="src/a.cpp tests/b.cpp" bash scripts/tidy_run.sh > build/tidy-files.log 2>&1; echo rc=$?
      grep -E ': error: |^tidy: (PASS|FAIL|bad)' build/tidy-files.log
- Only one heavy job at a time (3.8 GiB RAM). Read logs via `tail`/`grep` or pipe through `~/.local/bin/ai_worker.sh fast`, never whole files.
- Board SDK sources in `/mnt/nvme_data/work` are read-only (never build/install/rebase without user OK).

## Context Hygiene & Review Discipline
- Run `/clear` between stages/PRs using a concise `artifacts/agent_state/handoff_*.md` (`<= 120` lines); keep stdout to LLM `<= 80` lines; `state.json <= 40` lines; `docs/state.md <= 350` lines (archive older milestones to `docs/archive/`). Max 2 fix iterations per stage before escalating.
- **Verification before review:** Deterministic gates (`build.sh`, `audit_licenses.sh`, hardware bench) run first; only after they pass does the direct Opus pre-merge review inspect the full diff line by line. For concurrency/RT/net/drivers/OpenCL/DD changes, include primary-source verification, anti-pattern check, and soak/parity testing.

## Project Rules Summary (full text: [CONTRIBUTING.md](CONTRIBUTING.md))
`(gate)` = enforced by `scripts/tidy_run.sh` + `scripts/rules_lint.sh` (do not re-check by hand; `NOLINT` on `custom-*` / `misc-const-correctness` requires `: <reason>` + `scripts/rules_allow.txt`, never `NOLINTBEGIN/END`). `(review)` = checked during direct Opus review.
- **Reuse-First & No Premature Deletion (review):** Search the entire `light_ai` codebase (`src/`, `include/`, `externals/biocore/`, `modules/`, `tools/`) BEFORE creating any new class, struct, method, function, or helper. Reuse or cleanly extend existing entities first. Never delete or disable existing `light_ai` modules, subsystems, or tests without explicit architectural approval.
- **Zero Stubs & Fail-Closed (review):** Zero `.cpp` stubs, `Errc::Unsupported` placeholders, unreachable state fields, fail-open skips, or linter-gaming hacks. Never mutate caller outputs or canonical state on error paths.
- **STL-First & Checked Parsing (gate: `cert-err34-c`, `custom-no-c-parse`; algorithms/containers: review):** Prefer C++17 STL (`<algorithm>`, `<charconv>`, `<string_view>`, `<optional>`, `<array>`, `<variant>`). Unchecked `ato*`/`*scanf` are forbidden across all gated TUs (`cert-err34-c`); `strtol*`/`strtoul*`/`strtoimax`/`strtoumax` are forbidden in `externals/biocore/` and `modules/{telemetry,curiosity,seed_evolve}/` (`custom-no-c-parse`; use `std::from_chars`; `std::strtof`/`strtod` remain allowed on GCC 10.2).
- **C++17 (gate/review):** no virtuals/inheritance (gate; only private non-virtual `NonCopyable`/`NonMovable`); templates for static polymorphism.
- **Memory & state (gate/review):** no `new`/`delete`/`malloc`/smart pointers, no `static`s of any kind, no globals, no `const_cast` (gate). Frame/hot path: zero heap allocation, preallocated outputs cleared by callee (review). Pixels exist only as `dma-buf` (no CPU pixel copies, review).
- **Const & DI:** `const` by default (gate: `misc-const-correctness`; member/ctor/lambda params & `const` methods: review). Inject dependencies by reference (`StopFlag&`, `const Log&`, review).
- **Files & includes (gate):** headers `.hpp` only; no `class`/`struct`/`union` in `src/**/*.cpp` (`tests/*.cpp` exempt); `core/` includes only C++17 stdlib + `core/*`; system/SDK headers above project headers; no GStreamer/OpenCV; max 140 cols; zero Cyrillic (U7). Header-only `externals/` libs may keep file statics only if included from `.cpp` (review).
- **Control flow (gate):** no `else if` ladders (`if constexpr` too), no empty-body loops, no `for (;;)`/`while (true)`.
- **Errors & logging:** `Status` (`include/core/status.hpp`) for recoverable errors; exceptions startup-only; `throw` / `throw_on` / `std::sto*` forbidden in `externals/biocore/` and `modules/{telemetry,curiosity,seed_evolve}/` (gate: `custom-no-throw-biocore`); hot path & threads `noexcept` (review; no `catch (...)` outside allowlist, gate). Diagnostics via `Log`; only entry-point `main` files and `tools/*.cpp` use `std::cout`/`cerr`; no C stdio (gate). Exit codes: `0` ok, `1` fatal, `2` bad CLI/config, `3` startup fail (review).
- **Layout & behavior (review):** functions before data per visibility section; comments match code/docs; no viewer -> output sleeps (`enc=0.0`), recognition viewer-independent.
