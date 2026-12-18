# light_ai -- Board SDK & Operations Reference (On-Demand)

Read this file only when working on board SDK libraries, `BUILD_ON_A76` internals, `clangd`, live camera/NPU/Re-ID runs, or USB camera replug tests.

## Board SDK (self-built libraries, forks)
Checked 2026-11-20. Sources: `/mnt/nvme_data/work` (`~/work` links there): user-owned, read only -- never build,
install, rebase, push or clean there without the user's decision (a new `/usr/local` install changes every later gate
and FPS figure). Distro packages stay installed: `librockchip-mpp1` 1.5.0, `librga2` 2.2.0 (`.pc`: 1.3.8 / 2.1.0), FFmpeg 4.3 (`so.58`).
- **FFmpeg (`ffmpeg-rockchip/`):** fork `myfork` = `xdcsystems/ffmpeg-rockchip`, `origin` = `nyanmisaka/ffmpeg-rockchip`.
  Installed build `129a3cf0d7` (`origin/8.1` `b187bf5276`, FFmpeg 8.1.3 + 2 `h264_rkmpp` EOS fixes `f5f6da6337`, `129a3cf0d7`),
  `/usr/local`, `libavcodec` 62.28.103 (`--enable-rkmpp --enable-rkrga --enable-libdrm --enable-libx264 --enable-libx265 --enable-libvpx --enable-pic --enable-shared --disable-static`).
  CMake pins `libav*` via `FFMPEG_PKGCONF_DIR` (`/usr/local/lib/pkgconfig`) so distro FFmpeg cannot leak in.
- **MPP (`mpp/`):** `HermanChen/mpp` `develop` @ `20959ec3`, `/usr/local` (`rockchip_mpp.pc` 1.3.10, headers `/usr/local/include/rockchip/`).
  Always include `<rockchip/...>`; bare `#include <rk_mpi.h>` does not compile.
- **RGA (`librga/`):** `airockchip/librga` 1.10.6_[3] (`2b32edc`), prebuilt `librga.so` in `/usr/local/lib`, flat headers in `/usr/local/include/` (`<im2d.h>`, `<rga.h>`).
  Never `#include <rga/im2d.h>` (picks distro 2.2.0 headers against 1.10.6 library).
- **Include/library paths:** `CMakeLists.txt` prepends `/usr/local/lib/pkgconfig` to `PKG_CONFIG_PATH`; `AV` check runs with `PKG_CONFIG_PATH` unset so `-DFFMPEG_PKGCONF_DIR` wins. `pkg_check_modules` caches in `CMakeCache.txt` (verify path changes in a fresh build dir).
- **RKNN (`rknn_model_zoo/`):** V2.5.0 (`837db8e`); `/usr/lib/librknnrt.so` (2.5.0); `rknn_api.h` found via `HINTS /mnt/nvme_data/work/rknn_model_zoo/3rdparty/rknpu2/include` (`-DRKNN_ROOT=` overrides).
- **Loader RPATH:** `light_ai` has `RUNPATH /usr/local/lib`; `/usr/local/bin/ffmpeg` CLI has no RPATH (needs `LD_LIBRARY_PATH=/usr/local/lib`).
  Verify: `ldd build/light_ai | grep -E 'av|mpp|rga|rknn'`.

## `BUILD_ON_A76`, `isolcpus` & Two-Pass Tidy Internals
- `BUILD_ON_A76` (resolved by `scripts/a76_env.sh` in `build.sh`, `test.sh`, `tidy_run.sh`; invalid value exits 2):
  - `auto` (default): A76 cores `4-7` if `a76_slot.sh --check` passes, else unpinned with 1-line reason.
  - `1`: strict (failed preflight exits 1); `0`: unpinned, no preflight.
  - Each compile/tidy job takes 1 of 4 `flock` slots on `4-7` (`scripts/a76_slot.sh`, `-j4`); test binaries are never pinned.
  - Launcher uses `CMAKE_RULE_LAUNCH_COMPILE` (kept out of `compile_commands.json`; never use `CMAKE_CXX_COMPILER_LAUNCHER`).
  - Preflight fails if `light_ai` / `light_ai*.service` runs or cpuset blocks `4-7` (`isolate_rt.sh on`).
  - Never override `isolcpus=4-7` / cpuset RT isolation (`isolate_rt.sh on`) or pin builds onto isolated RT cores with `taskset -c 0-7 ./scripts/build.sh`.
- **Two-pass tidy:** self-test + `scripts/rules_lint.sh`, then `main` (`clang-tidy-11`, `.clang-tidy`, `tests/.clang-tidy`) and `rules` (pinned `clang-tidy==23.1.4` in `venv/`, `scripts/tidy_rules.yaml`: cognitive complexity 20, `misc-const-correctness`, `custom-*`).
  Logs: `build/tidy/{src,tests}/<path>.log`, `build/tidy/rules/{src,tests}/<path>.log`, `build/tidy/selftest/`. Cache: `build/tidy-cache` (`TIDY_NO_CACHE=1`).
- **Editor `clangd`:** `venv/bin/clangd` (`22.1.1`) symlinked from `~/.local/bin/clangd`. Single-file check:
  `venv/bin/clangd --check=src/a.cpp 2>&1 | grep -E '^E\[[^]]*\] \['` (hints only; gate is authority).
- **Unit tests:** `bash scripts/test.sh` (host-side, SDK-free). Single suite / flake hunt:
  `./build/tests/light_ai_tests [substr...] [--repeat N]` (also `light_ai_tests_tsan`).

## Live Runs, Hardware NPU / Re-ID Gate & USB Replug
- **Live run:**
      sudo -n timeout -s INT 90 ./build/light_ai --device /dev/video20 --pool 3 --frames 600 > build/run.log 2>&1
  `timeout` MUST run inside `sudo` (`sudo` does not relay SIGINT from its own pgrp). Exit 124 = timer stop (normal).
  Captures (`--cal`) go to `--cal-dir dataset_<name>`, never `build/` or existing `dataset/`.
  Restore ownership after `sudo` runs: `sudo -n chown -R linaro: build dataset` (and `dataset_<name>`).
- **Hardware NPU / Re-ID gate** (PRs touching `src/npu/`, `include/npu/`, `src/media/rga*`, `src/app/pipeline.cpp`, `reid*`):
  1. `./build/reid_smoke` (5 s, never while `light_ai` runs: both use NPU core 2; skip only if model missing in `misc/` -> report in `Not run:`).
  2. Live `--pool 3` run with Re-ID >= 60 s.
  3. `dmesg | grep -Ei "Oops|BUG:|rknpu|Unable to handle"` (zero new errors).
- **USB camera unplug/replug** (never ask the user to pull the cable):
      sudo -n /usr/local/sbin/light-usb-replug list
      sudo -n /usr/local/sbin/light-usb-replug cycle /dev/video20 5
      sudo -n /usr/local/sbin/light-usb-replug off /dev/video20
      sudo -n /usr/local/sbin/light-usb-replug on <busid>
  Camera may return as `/dev/video21` (check `list`). Root-owned copy of `scripts/usb_replug.sh`.
- **Models:** `light_ai/misc/` (not in git; default `./misc/yolov5s_relu_int8_mmse_v5.rknn`).

## Free Google AI Studio Worker (`~/.local/bin/ai_worker.sh`)

`~/.local/bin/ai_worker.sh` offloads routine LLM tasks on CoolPi RK3588 (~15 MB RSS,
stdlib Python 3, zero paid Claude quota) using `~/.config/light_ai/aistudio.env`
internally via the `x-goog-api-key` HTTPS header.

### Standard Usage Patterns (Compatible with Current Board Worker)
- Pipe long build, test, or `clang-tidy` logs (`> 20` lines) via stdin:
      tail -n 200 build/gate.log | ~/.local/bin/ai_worker.sh "Group failures by check/file:line in <= 12 lines"
- First-pass static checklist on a staged diff before `commit-reviewer`:
      git diff --staged | head -c 60000 | ~/.local/bin/ai_worker.sh "Check C++17 rules, stubs, NOLINT hacks, ASCII, SPDX, <=90 LOC"
- Summarize multi-file code or draft Russian/English status reports:
      git log -n 5 --stat | ~/.local/bin/ai_worker.sh "Draft a concise Russian progress summary (<= 10 lines)"

### Active Free-Tier Model Pool (Verified Dec 2026)
Quotas (RPM, TPM, RPD resetting at midnight Pacific Time) are enforced per Google Cloud
project and per model. Failing over across distinct free-tier models on HTTP 429/503
with exponential backoff multiplies daily capacity:
- Fast pool: `gemini-3.5-flash-lite` -> `gemini-3.1-flash-lite` -> `gemini-3.6-flash` -> `gemma-4-26b-a4b-it`
- Deep pool (diffs, static review, reports): `gemini-3.8-flash` -> `gemini-4-hydrogen` -> `gemini-3.6-flash` -> `gemma-4-31b-it`
- Do NOT use deprecated `gemini-2.5-flash` / `gemini-2.5-pro` (shut down 2026-12-01) or paid-only `gemini-4-carbon` / `gemini-4-neon`.
- Omit deprecated `temperature`/`top_p`/`top_k` on Gemini 3.5+/4; use `thinking_level: "minimal"` on `gemini-3.5-flash-lite` and `"low"` on `gemini-3.8-flash`/`gemini-4-hydrogen`.

### Secret Hygiene & Free-Tier Data Rules
- NEVER read, grep, echo, or log `~/.config/light_ai/aistudio.env` or `GEMINI_API_KEY`.
- NEVER pipe `.env` files, API keys, SSH keys, or private tokens into `ai_worker.sh` (Free Tier prompts may be used to improve Google products).
- Cap stdin payloads to `<= 60,000` bytes (`head -c 60000` / `tail -c 60000`) to stay well within Free-Tier TPM.
