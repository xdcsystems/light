# light_ai -- working notes for Claude Code

Claude Code runs ON the CoolPi RK3588 dev board (Debian 11, aarch64, 3.8 GiB RAM).
Full architecture/rules: [README.md](README.md), [CONTRIBUTING.md](CONTRIBUTING.md), [docs/state.md](docs/state.md), [docs/roadmap.md](docs/roadmap.md).
On-demand board SDK details, `BUILD_ON_A76` / `isolcpus`, `clangd`, and live-run/hardware-gate/USB-replug commands: [docs/board_sdk_and_ops.md](docs/board_sdk_and_ops.md).

## Mandatory 4-Tier Cost & Free Google AI Studio Policy
Never burn paid Claude quota on routine work. Route every task to the lowest valid tier:
1. **Tier 0 -- FREE (`~/.local/bin/ai_worker.sh`, Google AI Studio free pool, ~15 MB RAM):** MANDATORY first stop for ANY log/output `> 20` lines, `cmake`/`ctest`/`clang-tidy`/compiler error grouping, boilerplate test/CLI drafting, `git diff`/multi-file summarization, RU/EN report drafts, and first-pass static checklist review. Pipe via stdin (`cmd 2>&1 | ~/.local/bin/ai_worker.sh "<task>"`); never send `.env`, keys, or secrets.
2. **Tier 1 -- Cheap (`haiku`: `board-check`, `Explore`):** local Bash/Grep/Glob only; MUST pipe stdout/stderr `> 20` lines through `~/.local/bin/ai_worker.sh` and return `<= 15` distilled lines.
3. **Tier 2 -- Mid (`sonnet`: `gate-fixer`, Tier-1 `commit-reviewer`):** mechanical gate fixes and non-critical diff review AFTER `ai_worker.sh` first-pass triage/checklist.
4. **Tier 3 -- Critical (`opus`):** ONLY OpenCL kernels, `MaliOpenCl3Backend`, DD math, ion conservation (`M_total_ref[4]`), DMA-BUF/`sync_fd`, concurrency/RT, fail-closed safety invariants, commits/PRs, and Tier-2 `commit-reviewer` (`model: "opus"` override). Never feed raw logs `> 20` lines to Opus.

## Paths & Hard Storage Rules
- Workdir (physical NVMe path; `~/Projects/light` is an eMMC symlink): `/mnt/nvme_data/linaro/Projects/light/light_ai`.
- Git root: `/mnt/nvme_data/linaro/Projects/light`. `light_control/` and `light_sensor/` are strictly out of scope (never read, edit, stage, or commit).
- Owner files (never modify, delete, or `git add`): `TASK.md`, `task.txt`, `../view_aget.sh`, `../watcher.md`.
- Secret hygiene: never read, print, or echo `~/.config/light_ai/aistudio.env` or `GEMINI_API_KEY` into LLM context, chat, or logs (`~/.local/bin/ai_worker.sh` reads it internally).
- User-owned dirs (never delete/rewrite): `dataset*/`, `venv/`, `artifacts/`, `build-tidy/`. Agents only add new files to `dataset*/` and `artifacts/`.
- **HARD RULE -- `build/` is disposable.** `rm -rf build` must lose only regenerable outputs (CMake tree, binaries, test builds, tidy cache/logs, repeatable run logs/CSVs). Never write reports, audits, specs, diffs, `state.json`/`ledger.json`/`handoff*.md`, scripts, INIs, recordings, models, or kept baselines into `build/` (enforced by `PreToolUse` hook `scripts/guard_build_writes.py`). Homes:
  - INI profiles -> `config/` (`config/<name>.ini`; never overwrite/delete profiles you did not create; report edits to `config/light_ai.ini`).
  - Recordings/datasets -> `dataset_<name>/`; models -> `misc/` or `artifacts/archive_models/`; kept baselines -> `artifacts/baselines/`; ad-hoc scripts -> `artifacts/scripts/` (reusable -> `scripts/` or `tools/` via PR); reports/audits/reviews -> `gdrive:light_ai_docs/` via `rclone copy <file> gdrive:light_ai_docs/` (project docs -> `docs/` via PR); handoff/state -> `artifacts/agent_state/`; session scratch -> `$TMPDIR` (`/mnt/nvme_data/claude/tmp`, NVMe).
- Never write project/temp outputs to `/tmp` or home (eMMC wear).
- **Scripts:** check `scripts/`, `tools/`, `artifacts/scripts/` first (`grep -rlI`). Reuse before creating; only main session writes scripts (`board-check`/`commit-reviewer` never do). Never rewrite existing `artifacts/scripts/*`.

## Git, Branches & Gates
- Run `git status` before any checkout/merge. Uncommitted changes in `light_ai/` -> stop and ask; outside `light_ai/` -> leave untouched. Never `git add -A`, `git add .` from git root, `git commit -a`, `stash`, `reset --hard`, or force-push. Always stage explicit paths inside `light_ai/`.
- Branches: `fix/*`, `feat/*`, `refactor/*`, `docs/*`. Never push directly to `master` (or active integration branch). Default PR base: `feat/bio-ai` (active integration branch; `master` for mainline releases).
- Full gate (run via `board-check` before PR/push): `./scripts/build.sh > build/gate.log 2>&1; echo rc=$?; tail -n 40 build/gate.log` (CMake + unit tests + TSan + 2-pass `clang-tidy-11`/`23` + `rules_lint.sh`). Narrow with `SKIP_TESTS=1` / `SKIP_TSAN=1` / `SKIP_TIDY=1`; strict A76 pinning: `BUILD_ON_A76=1`. Never override `isolcpus`/RT cpuset (`isolate_rt.sh on`) or run `taskset -c 0-7 ./scripts/build.sh`.
- License & hardware gates: run `bash scripts/audit_licenses.sh`; PRs touching `externals/biocore/` or `kernels/` must also run `./build/ocl_precompile` and `taskset -c 4 ./build/biocore_mali_bench --cache-dir /tmp/biocore_ocl_cache`; PRs touching `src/npu/`, `include/npu/`, `src/media/rga*`, or `src/app/pipeline.cpp` must also run `./build/rga2_smoke` + 60s `--pool 3` + `dmesg` (see `docs/board_sdk_and_ops.md`).
- Quick tidy on 1-3 changed `.cpp` TUs (allowed in main session):
      TIDY_FILES="src/a.cpp tests/b.cpp" bash scripts/tidy_run.sh > build/tidy-files.log 2>&1; echo rc=$?
      grep -E ': error: |^tidy: (PASS|FAIL|bad)' build/tidy-files.log
- Only one heavy job at a time (3.8 GiB RAM). Read logs via `tail`/`grep` or pipe through `~/.local/bin/ai_worker.sh`, never whole files.
- Board SDK sources in `/mnt/nvme_data/work` are read-only (never build/install/rebase without user OK).

## Context Hygiene & Tiering
- Run `/clear` between stages/PRs using a concise `artifacts/agent_state/handoff_*.md` (`<= 120` lines); keep stdout to LLM `<= 80` lines; `state.json <= 40` lines; `docs/state.md <= 350` lines (archive older milestones to `docs/archive/`). Max 2 fix iterations per stage before escalating.
- **Tiering:** Tier 0 (docs/configs) -> deterministic lint only; Tier 1 (1-5 files) -> executor + 1 clean-context `commit-reviewer` (`sonnet`) after deterministic gate; Tier 2 (concurrency/RT/net/drivers/OpenCL/DD) -> add fuzzer/soak + primary-source Rule 9 check before coding (1-2 doc queries, anti-patterns list, ablation of every system tweak) + `commit-reviewer` with explicit `model: "opus"` override.

## Project Rules Summary (full text: [CONTRIBUTING.md](CONTRIBUTING.md))
`(gate)` = enforced by `scripts/tidy_run.sh` + `scripts/rules_lint.sh` (do not re-check by hand; `NOLINT` on `custom-*` / `misc-const-correctness` requires `: <reason>` + `scripts/rules_allow.txt`, never `NOLINTBEGIN/END`). `(review)` = checked by `commit-reviewer`.
- **C++17 (review):** no virtuals/inheritance (gate; only private non-virtual `NonCopyable`/`NonMovable`); templates for static polymorphism.
- **Memory & state (gate/review):** no `new`/`delete`/`malloc`/smart pointers, no `static`s of any kind, no globals, no `const_cast` (gate). Frame/hot path: zero heap allocation, preallocated outputs cleared by callee (review). Pixels exist only as `dma-buf` (no CPU pixel copies, review).
- **Const & DI:** `const` by default (gate: `misc-const-correctness`; member/ctor/lambda params & `const` methods: review). Inject dependencies by reference (`StopFlag&`, `const Log&`, review).
- **Files & includes (gate):** headers `.hpp` only; no `class`/`struct`/`union` in `src/**/*.cpp` (`tests/*.cpp` exempt); `core/` includes only C++17 stdlib + `core/*`; system/SDK headers above project headers; no GStreamer/OpenCV; max 140 cols. Header-only `externals/` libs may keep file statics only if included from `.cpp` (review).
- **Control flow (gate):** no `else if` ladders (`if constexpr` too), no empty-body loops, no `for (;;)`/`while (true)`.
- **Errors & logging:** `Status` (`include/core/status.hpp`) for recoverable errors; exceptions startup-only; hot path & threads `noexcept` (no `throw`, review; no `catch (...)` outside allowlist, gate). Diagnostics via `Log`; only `main.cpp` uses `std::cout`/`cerr`; no C stdio (gate). Exit codes: `0` ok, `1` fatal, `2` bad CLI/config, `3` startup fail (review).
- **Layout, reuse & behavior (review):** functions before data per visibility section; C++17 STL / linked SDK / `core/` reuse first; comments match code/docs; no viewer -> output sleeps (`enc=0.0`), recognition viewer-independent.
