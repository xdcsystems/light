# `light_ai` -- Prerequisites, Build, Tests & Tooling

Setup, static-analysis, testing, and tooling guide for [`light_ai`](../README.md). For coding rules and PR review policy, see [`CONTRIBUTING.md`](../CONTRIBUTING.md).

## Prerequisites

### Hardware

- **SoC:** Rockchip RK3588 or RK3588S (`aarch64`: 4x Cortex-A76 + 4x Cortex-A55, 3-core RKNPU2, RGA3/RGA2, MPP, Mali G610).
- **Memory:** `>= 4 GB` RAM (on `>= 8 GB` boards, DMA allocations use `/dev/dma_heap/system-dma32`; see [`docs/architecture.md`](architecture.md#verified-hardware-sdk-constraints)).
- **Storage:** External NVMe or USB SSD for repository checkout, builds, and `clang-tidy` cache (avoids wearing internal eMMC flash). All build outputs, test binaries, tidy caches, logs, and calibration dumps stay inside `build/` or `dataset*/` (both git-ignored); [`scripts/storage_guard.sh`](../scripts/storage_guard.sh) emits a non-fatal warning if build outputs land on `/dev/mmcblk*` or `/`.
- **Video Inputs:** USB V4L2 MJPEG camera and/or HTTP MJPEG / RTSP H.264 streams (up to 4 concurrent sources).
- **Cooling:** Active heatsink/fan cooling recommended for sustained 24/7 multi-core NPU + GPU + H.264 operation.

### OS, Kernel & Soft-RTOS Runtime

- **OS & Init:** Linux `aarch64` (verified on Debian 11 / ALIP with `5.10.226-preempt`) and `systemd`.
- **Kernel Config (24/7 Soft-RTOS):** `CONFIG_PREEMPT=y`, `CONFIG_NO_HZ_FULL=y`, `CONFIG_RCU_NOCB_CPU=y`, `CONFIG_NVME_HWMON=y`.
- **Kernel `bootargs`:** Clean isolation flags `isolcpus=4-7 nohz_full=4-7 rcu_nocbs=4-7 irqaffinity=0-3` (without `rcupdate.rcu_expedited=1` or `rcu_nocbs=all`).
- **Permissions & Device Nodes:** Passwordless `sudo -n` (for RT thread pinning, `mlockall`, CPU/NPU/DDR governors, and `isolate_rt.sh`) and read/write access to `/dev/video*`, `/dev/dri/renderD*`, `/dev/dma_heap/system-dma32`, `/dev/rknpu`, and `/dev/cpu_dma_latency`.

### Build & Test Dependencies

- **Host-only tests (`./scripts/test.sh`):** `cmake >= 3.16`, GCC 10+ or Clang 11+ (C++17), `pthread`, `libanl` (no Rockchip/FFmpeg/EGL SDKs required).
- **Full RK3588 build (`./scripts/build.sh`):**
  - `cmake >= 3.16`, `pkg-config`, `rockchip_mpp`, `librga`, `egl`, `glesv2`, `libgbm`, `libOpenCL.so.1` (Mali G610 OpenCL 3.0 ICD).
  - Isolated LGPL-3.0 shared `ffmpeg-rockchip` built into `/opt/light_ai/deps` via [`scripts/build_deps_opt.sh`](../scripts/build_deps_opt.sh) (`LIGHT_AI_DEPS_DIR=/opt/light_ai/deps`, `LIGHT_AI_DEPS_PKGCONF_DIR=/opt/light_ai/deps/lib/pkgconfig`, strict `DT_RPATH=/opt/light_ai/deps/lib` with `--disable-new-dtags` so distro FFmpeg 4.x `so.58` and any `/usr/local/lib/libav*` never leak in; see [License Isolation Matrix](../THIRD_PARTY_LICENSES.md#1-license-isolation-matrix)):
    ```bash
    ./scripts/build_deps_opt.sh --only ffmpeg-lgpl --ffmpeg-src /path/to/ffmpeg-rockchip
    ```
    Verify LGPL-3.0 flags and strict `DT_RPATH` isolation after building with `bash scripts/audit_licenses.sh`.
  - RKNPU2 `2.5.0` (`rknn_api.h` and `librknnrt.so`, or override via `-DRKNN_ROOT=/path/to/rknpu2`).
- **Optional (Gate, Benchmarks & Python Tools):**
  - **2-pass `clang-tidy` gate & editor:** system `clang-tidy-11` + `light_ai/venv` (`clang-tidy==23.1.4`, `clangd==22.1.1`). One-time venv setup from `light_ai/`:
    ```bash
    python3 -m venv venv && venv/bin/pip install --no-cache-dir clang-tidy==23.1.4 clangd==22.1.1
    ```
  - **Benchmarks & viewer checks:** `rt-tests` (`cyclictest`), `ffmpeg` / `ffplay`.
  - **Python diagnostics (`scripts/`, `tools/`):** install `rknn-toolkit-lite2==2.5.0` from GitHub Releases with SHA-256 verification via `./scripts/install_rknn.sh`.

## Build & Static Analysis

```bash
./scripts/build.sh
```

> **Note (`isolcpus=4-7`):** Because boot-time `isolcpus=4-7` removes Cortex-A76 cores `4-7` from CFS load balancing until reboot, unpinned jobs run on the housekeeping Cortex-A55 cores `0-3`. A bare `taskset -c 0-7 ./scripts/build.sh` is still forbidden: it only raises `nproc` without migrating compiler/tidy jobs onto `4-7`. The scripts put jobs on the A76 cores themselves (`BUILD_ON_A76`, below). If `isolate_rt.sh on` was run manually earlier, verify `./scripts/isolate_rt.sh status` (`user.slice`) before long builds.

#### Building on the A76 cores (`BUILD_ON_A76`)

```bash
./scripts/build.sh                 # auto (default): A76 when the preflight passes, else unpinned
BUILD_ON_A76=1 ./scripts/build.sh  # strict: A76, or exit 1
BUILD_ON_A76=0 ./scripts/build.sh  # unpinned, no preflight
```

- **Values** (resolved by [`scripts/a76_env.sh`](../scripts/a76_env.sh) in `build.sh`, `test.sh` and `tidy_run.sh`):

  | `BUILD_ON_A76` | Preflight passes | Preflight fails |
  |---|---|---|
  | `auto` (default, unset or empty) | A76 slots (`1`) | unpinned (`0`), the reason on one `BUILD_ON_A76=auto -> 0` line, no failure |
  | `1` | A76 slots | exit `1` |
  | `0` | unpinned, not run | unpinned, not run |

  Any other value exits `2`. `build.sh` exports the resolved `1` or `0`, so after `auto -> 1` `test.sh` and `tidy_run.sh` repeat the preflight strictly: if `light_ai` is started during the build, the next of them fails.
- **When A76 is meant to be used:** on the RK3588 board, with `light_ai` stopped and boot-time `isolcpus=4-7` active. `auto` does not check `isolcpus` or the board model: on any machine where the preflight passes it pins to CPUs `4-7` with at most 4 jobs; `BUILD_ON_A76=0` turns that off.
- **How:** [`scripts/a76_slot.sh`](../scripts/a76_slot.sh) gives every compile and `clang-tidy` job one of 4 `flock` slots (`build/.a76_slot_{4..7}`) and pins it to that core: one core per job, because the scheduler does not balance isolated cores. Builds run with `-j4` (a 4-job ceiling for `3.8 GB` RAM); tidy defaults to `min(4, MemAvailable / 400 MB)` jobs, and the wait for a slot is not part of the per-TU timeout. CMake itself, the link steps and the test binaries are not pinned (one core would weaken ThreadSanitizer).
- **Compile database:** the launcher is passed as `-DCMAKE_RULE_LAUNCH_COMPILE=...`. CMake reads no variable of that name, so both `CMakeLists.txt` files forward it to the global property `RULE_LAUNCH_COMPILE`. The property stays out of `compile_commands.json`, so `clang-tidy` and the tidy cache see the same commands in both modes. Do not use `CMAKE_CXX_COMPILER_LAUNCHER`, which does enter the database. When `BUILD_ON_A76` resolves to `0` the scripts pass an empty value, which clears the cached one.
- **Preflight (`a76_slot.sh --check`):** fails if a `light_ai` process or a `light_ai*.service` unit is active, if that cannot be determined, or if the cpuset blocks a core of `4-7` (`sudo -n ./scripts/isolate_rt.sh off`). It runs when a script starts, not per job: do not start `light_ai` during a build.
- **Cached launcher:** the CMake cache keeps the launcher until the next run of the scripts. Without `BUILD_ON_A76=1` in the environment `a76_slot.sh` runs the command unpinned, so a manual `cmake --build`, `make` or IDE build does not reach cores `4-7` without a preflight.

`scripts/build.sh` runs three gates in sequence and fails on the first error:
1. **Release CMake build** (C++17, `-Wall -Wextra`; the `-O` level comes from `CMAKE_BUILD_TYPE`, `BUILD_TYPE=...` for `build.sh`: `Release`, the default, gives `-O3 -DNDEBUG`, `RelWithDebInfo` `-O2 -g -DNDEBUG`, `Debug` `-g`).
   - Core binary & libraries: `build/light_ai`, static BioCore libraries `biocore_cpu` (`light_ai::biocore_cpu`, CPU NEON FP64) and `biocore` (`light_ai::biocore`, OpenCL/Mali-enabled when `libOpenCL` is present), and `light_ai_tracker` (`OBJECT` library shared between `light_ai` and `person_jitter` so each TU has one `compile_commands.json` entry).
   - Companion services & hardware tools: `build/light-ai-telemetry` (HTTP/SSE telemetry daemon), `build/bion_inspect` (`.bion` genome inspector), `build/ocl_precompile` (atomic Mali OpenCL kernel precompiler), `build/biocore_mali_bench` (Mali G610 OpenCL vs CPU FP64 parity/throughput bench, built when `libOpenCL` is available), `build/rga2_smoke` (RGA2 DMA-BUF hardware smoke), and `build/person_jitter` ([`tools/person_jitter.cpp`](../tools/person_jitter.cpp), offline jitter/lag probe).
   - Relay module: builds `ts_fanout` into `build/ts_fanout/` and, when `/usr/local/bin/light-ai-fanout` exists, compares the SHA-256 of the two: a difference (with the install command), an unreadable file or a failed `sha256sum` prints a warning and never fails the build; without an installed copy nothing is printed.
2. **Host unit tests + ThreadSanitizer** (`scripts/test.sh`; `light_ai_tests` builds at `-O2`, the TSan binary at `-O1 -g`; skip tests with `SKIP_TESTS=1`, skip only TSan with `SKIP_TSAN=1`).
3. **Two-pass `clang-tidy` gate** (`scripts/tidy_run.sh`; skip with `SKIP_TIDY=1`).

### CMake Options & CPU Flags

- **CPU tuning (`TARGET_CPU_FLAGS` in [`CMakeLists.txt`](../CMakeLists.txt)):**
  - GCC default: `-march=armv8.2-a+dotprod+fp16+crc -mtune=cortex-a76.cortex-a55`
  - Clang default: `-march=armv8.2-a+dotprod+fp16+crc -mtune=cortex-a76` (Clang rejects GCC's dotted `-mtune` syntax)
  - Override via `cmake -DTARGET_CPU_FLAGS="..." ..`.
- **Deterministic FP flags (`LIGHT_AI_FP_FLAGS`):** `-fno-fast-math -ffp-contract=off -fno-math-errno` applied across `light_ai`, `biocore_cpu`/`biocore`, `light-ai-telemetry`, tools, and host tests so IEEE-754 double-double and conservation arithmetic remain bit-reproducible.
- **Isolated dependencies (`LIGHT_AI_DEPS_DIR`):** Defaults to `/opt/light_ai/deps` (`LIGHT_AI_DEPS_PKGCONF_DIR=${LIGHT_AI_DEPS_DIR}/lib/pkgconfig`) with strict `DT_RPATH=${LIGHT_AI_DEPS_DIR}/lib` (`--disable-new-dtags`, zero `/usr/local/lib` fallback).
- **RKNN SDK (`RKNN_ROOT`):** Locate `rknn_api.h` and `librknnrt.so` via `-DRKNN_ROOT=/path/to/rknpu2` or standard `/usr/local`, `/usr` paths.

### Disposable `build/`

`build/` holds only regenerable output: deleting it costs a rebuild, a re-run and a refilled tidy cache, nothing else.
Hand-written or irreplaceable files have their own homes (INI -> `config/`, captures -> `dataset_*/`, kept baselines
and ad-hoc scripts -> `artifacts/`, reports -> the project Drive folder); the full list is in
[`CLAUDE.md`](../CLAUDE.md). The Claude Code `PreToolUse` hook [`scripts/guard_build_writes.py`](../scripts/guard_build_writes.py)
enforces it for agents.

### `clang-tidy` Gate Operations (`scripts/tidy_run.sh`)

Rule definitions, function-size limits, `rules_lint.sh` checks, `tests/tidy_probe/` self-tests, and NOLINT allowlist policy (`scripts/rules_allow.txt`) are documented canonically in [`CONTRIBUTING.md`](../CONTRIBUTING.md#pre-pr-verification-gate). Operational details:

- **Logs & hangs:** `build/tidy/{src,tests}/<path>.log`, `build/tidy/rules/{src,tests}/<path>.log`, `build/tidy/selftest/` (self-test and lint), `build/tidy/HANGS.txt`.
- **Cache & parallelism:** Result cache in `build/tidy-cache` (`scripts/tidy_cache.py`; disable with `TIDY_NO_CACHE=1`), parallel jobs via `TIDY_JOBS=N` (defaults to `min(nproc, MemAvailable / 400 MB)`; `4` instead of `nproc` on the A76 slots).
- **Per-run memo (`build/tidy/pp-cache`):** emptied at the start of every run, under the run lock. The `main` pass stores each TU's preprocessor digest and the `rules` pass reuses it instead of preprocessing again; the digest comes with the `stat` stamps of the files it read and, as `dir_stamps`, of the include search directories (`-I` / `-isystem` / `-iquote`, the source's own and those of the project headers read), so a file edited, or a header created or removed there, between the passes gets the TU preprocessed anew (a directory `mtime` is not recursive: a file added to an existing, unlisted subdirectory is not seen, and neither are the compiler's built-in system directories). The `--version` outputs are taken once per run (compiler) and once per pass (`clang-tidy`).
- **Subset run (`TIDY_FILES`):** `TIDY_FILES="src/a.cpp tests/b.cpp" bash scripts/tidy_run.sh` runs the self-test, lint, and both passes on only those translation units (`src/**/*.cpp`, `tests/*.cpp`, `externals/biocore/src/*.cpp`, `modules/telemetry/*.cpp`, `tools/*.cpp`; a header or missing file exits with `2`), updating only their logs. Quick check while editing only -- `scripts/build.sh` always runs every TU.
- **Rules pass & config verification:** The `rules` pass invokes `venv/bin/clang-tidy` (`23.1.4`) with `--experimental-custom-checks` on `scripts/tidy_rules.yaml`, and `clang-tidy --verify-config` runs on `scripts/tidy_rules.yaml` (verified against [`tests/tidy_probe/verify_typo.yaml`](../tests/tidy_probe/verify_typo.yaml)) so mistyped option keys cannot silently pass.

### Editor Diagnostics (`clangd`)

[`.clangd`](../.clangd) configures `clangd` 22.1.1 from `light_ai/venv`: it reads both compile DBs (`build/`, `build/tests/`), strips `-mtune`/`-mcpu`, disables the background index (RAM), enables `readability-function-cognitive-complexity` (`Threshold: 20`) and `misc-const-correctness` (`FastCheckFilter: None`), and disables LLVM 12+ checks absent from `clang-tidy-11` (`custom-*` rules do not run in `clangd`; use `TIDY_FILES`). Quick CLI check on one file: `venv/bin/clangd --check=src/a.cpp`. Editor diagnostics are hints only (e.g. LLVM 22 counts constructor initializers as statements, so `Pipeline::Pipeline` reports `67 > 60` in the editor only).

## Tests

```bash
./scripts/test.sh
```

[`tests/CMakeLists.txt`](../tests/CMakeLists.txt) is an independent host CMake project requiring only a C++17 compiler and `pthread` (zero Rockchip/FFmpeg/EGL dependencies -- runs identically on the board and on x86_64/arm64 hosts). For current suite and check counts, see [`docs/state.md`](state.md) or run `./scripts/test.sh`.

- **Unit binary (`build/tests/light_ai_tests`):** full host unit suite (core, detection/tracking, sources, encoder/transport, BioCore physics/soak, `.bion` format, RPATH verification, telemetry).
- **ThreadSanitizer binary (`build/tests/light_ai_tests_tsan`, `-fsanitize=thread`):** threaded concurrency suites (`source_threads`, `source_prober_threads`, `preview_ring_threads`, `packet_queue_threads`, `session_gate_threads`, `pi_mutex`, `async_log_sink_threads`, `infer_slot_threads`, `stream_output_threads`, `tcp_pull_threads`, `rtsp_jitter_threads`, `ipc_mpmc_tsan`, `bio_engine_threads`).
- **Custom runner options ([`tests/suite_runner.hpp`](../tests/suite_runner.hpp)):**
  ```bash
  ./build/tests/light_ai_tests [substr...] [--repeat N]
  ./build/tests/light_ai_tests_tsan --repeat 200 packet_queue_threads
  ```
  Exits `0` on pass, `1` on check failure, `2` on invalid runner argument.

### Covered Test Suite Areas (registered in `tests/test_main.cpp`)

- **Core & Containers:** `check_harness`, `pod_containers`, `geometry`, `fp16`, `box_math`, `rga_limits`, `fixed_fmt`, `status`, `stop_flag`, `joining_thread`, `non_copyable`, `log`, `async_log_sink_threads` *(TSan)*, `timings`, `perf_clock`, `perf_reporter`, `rpath_verify`, `ipc_mpmc_tsan` *(TSan)*
- **BioCore, `.bion` & Telemetry:** `bion_format`, `biocore`, `biocore_ab`, `biocore_state`, `biocore_soak_16n`, `biocore_retina`, `biocore_ion_soak_2h`, `bio_engine_sleep`, `bio_engine_threads` *(TSan)*, `telemetry`
- **Detection, Tracking, Labels & Reference:** `yolo_decoder`, `yolo_head_shape`, `box_filter`, `box_smoother`, `kalman_axis`, `associator`, `auto_orient`, `trail_window`, `tracker`, `glyph_font`, `callout_layout`, `overlay_raster`, `box_mapper`, `reference_chain` (Layer B golden check; see [`tests/data/README`](../tests/data/README))
- **Config, CLI, Signals, Affinity & Platform:** `config`, `signals`, `cpu_affinity`, `pi_mutex` *(TSan)*, `sd_watchdog`, `unique_fd`, `console_reporter`, `cal_dumper`
- **Inference Pool & Output:** `inference_pool`, `infer_slot_threads` *(TSan)*, `stream_output_threads` *(TSan)*, `ts_fanout`
- **Sources & HTTP/RTSP:** `jpeg_probe`, `byte_window`, `rtp_clock`, `rtsp_jitter_pacer`, `rtsp_jitter_threads` *(TSan)*, `http_url`, `http_head`, `multipart_reader`, `line_scan`, `buffered_socket`, `mjpeg_slot_pool`, `net_mjpeg_source`, `usb_node_locator`, `source_channel`, `source_threads` *(TSan)*, `source_set`, `source_prober`, `source_prober_threads` *(TSan)*
- **Encoder, Session & Transport:** `tcp_retry`, `tcp_send`, `tcp_pull_threads` *(TSan)*, `encoder_config`, `param_set_cache`, `pts_clock`, `encode_pacer`, `session_warmup`, `idle_plate`, `preview_ring`, `preview_ring_threads` *(TSan)*, `packet_queue`, `packet_queue_threads` *(TSan)*, `session_gate`, `session_gate_threads` *(TSan)*

**Not unit-tested (verified by live hardware runs, hardware tools & Layer A replay):** V4L2 capture, MPP MJPEG decode, RGA3/RGA2 DMA-BUF resize/compose, RKNN NPU execution, Mali G610 EGL/GLES2 drawing and OpenCL 3.0 kernels, and `h264_rkmpp` encoding.

## Scripts & Tools

- **Build, test, compliance & system (`scripts/`):**
  - [`scripts/build.sh`](../scripts/build.sh) -- full release build + unit/TSan tests + 2-pass clang-tidy gate.
  - [`scripts/test.sh`](../scripts/test.sh) -- host-side `light_ai_tests` + `light_ai_tests_tsan`.
  - [`scripts/build_deps_opt.sh`](../scripts/build_deps_opt.sh) -- builds isolated LGPL-3.0 `ffmpeg-rockchip` and third-party dependencies into `/opt/light_ai/deps` without modifying `/usr/local`.
  - [`scripts/audit_licenses.sh`](../scripts/audit_licenses.sh) -- verifies LGPL-3.0 `ffmpeg-rockchip`, strict `DT_RPATH=/opt/light_ai/deps/lib` (zero `RUNPATH`, zero `/usr/local/lib/libav*`), zero `orchestrator_evolution` symbols in map files, and `public-hygiene`.
  - [`scripts/a76_env.sh`](../scripts/a76_env.sh) -- resolves `BUILD_ON_A76` (`auto` by default, `1`, `0`) for the three gate scripts (sourced, functions only).
  - [`scripts/a76_slot.sh`](../scripts/a76_slot.sh) -- one build job per Cortex-A76 core when `BUILD_ON_A76` resolves to `1` (preflight + 4 `flock` slots).
  - [`scripts/tidy_run.sh`](../scripts/tidy_run.sh), [`scripts/tidy_cache.py`](../scripts/tidy_cache.py), [`scripts/tidy_rules.yaml`](../scripts/tidy_rules.yaml), [`scripts/rules_lint.sh`](../scripts/rules_lint.sh), [`scripts/rules_allow.txt`](../scripts/rules_allow.txt) -- 2-pass `clang-tidy` runner & cache, project-rule checks, lint, and allowlist (self-test fixtures: `tests/tidy_probe/`).
  - [`scripts/storage_guard.sh`](../scripts/storage_guard.sh) -- warns (non-fatally) if build output targets `/` or internal eMMC (`/dev/mmcblk*`) to help protect flash endurance on eMMC boards.
  - [`scripts/install_rknn.sh`](../scripts/install_rknn.sh) -- downloads & verifies `rknn_toolkit_lite2==2.5.0` wheel.
  - [`scripts/run.sh`](../scripts/run.sh), [`config/light_ai.ini.example`](../config/light_ai.ini.example), [`config/systemd/light_ai.service.example`](../config/systemd/light_ai.service.example) -- wrapper launcher (loads `config/light_ai.ini` by default, `LIGHT_AI_CONFIG` or `--config` override it; it changes to the project root first, so a relative path there and inside the INI resolves against `light_ai/`), INI profile template, and hardened `systemd` unit template. All runtime profiles live in [`config/`](../config/README.md) (`*.ini` git-ignored), never in `build/`, which may be wiped at any time.
  - [`scripts/isolate_rt.sh`](../scripts/isolate_rt.sh), [`scripts/run_bench.sh`](../scripts/run_bench.sh) -- IRQ affinity isolation (`CPU 0-3` A55) and isolated `cyclictest` + loopback latency benchmark.
  - [`scripts/set_governors.sh`](../scripts/set_governors.sh) -- pins CPU/NPU/DDR governors to `performance` (`sudo`).
  - [`scripts/usb_replug.sh`](../scripts/usb_replug.sh) -- sysfs USB camera power-cycle helper (installed at `/usr/local/sbin/light-usb-replug`).
  - [`scripts/collect_state.sh`](../scripts/collect_state.sh), [`scripts/collect_project.sh`](../scripts/collect_project.sh) -- collects board state / source snapshots under `build/`.
  - [`scripts/probe_yolo.py`](../scripts/probe_yolo.py), [`scripts/test_inference.py`](../scripts/test_inference.py), [`scripts/diag_zero_out.py`](../scripts/diag_zero_out.py), [`scripts/compare_night.py`](../scripts/compare_night.py), [`scripts/split_mjpeg.py`](../scripts/split_mjpeg.py) -- RKNNLite Python diagnostics and offline MJPEG comparison helpers (run with `venv/bin/python`).
- **BioCore, hardware gates, replay & benchmarks (`tools/`):**
  - [`tools/bion_inspect.cpp`](../tools/bion_inspect.cpp) -- inspects and validates `.bion` BioCore genome/checkpoint containers (`build/bion_inspect`).
  - [`tools/ocl_precompile.cpp`](../tools/ocl_precompile.cpp) -- atomically precompiles Mali G610 OpenCL 3.0 kernels into the disk binary cache (`build/ocl_precompile`).
  - [`tools/biocore_mali_bench.cpp`](../tools/biocore_mali_bench.cpp) -- Mali G610 OpenCL vs CPU NEON FP64 parity, ion-conservation, and latency benchmark (`build/biocore_mali_bench`).
  - [`tools/rga2_smoke.cpp`](../tools/rga2_smoke.cpp) -- on-board RGA2 DMA-BUF hardware smoke test (`build/rga2_smoke`).
  - [`tools/person_jitter.cpp`](../tools/person_jitter.cpp) -- person display-jitter and lag probe over a `--box-log` CSV (`build/person_jitter <box-log.csv> [--ts <sidecar.csv>] [--size <WxH>]`), built by CMake.
  - [`tools/ref_replay.sh`](../tools/ref_replay.sh) + [`tools/mjpeg_replay.py`](../tools/mjpeg_replay.py) -- Layer A drop-free MJPEG regression replay (`tests/data/ref_evening.csv`).
  - [`tools/oracle_check.py`](../tools/oracle_check.py) -- C++ `--box-log` vs. Python RKNNLite parity verifier over `--cal` PPM dumps.
  - [`tools/tcp_viewer.py`](../tools/tcp_viewer.py) -- TCP pull viewer for `--net` runs (`--port N [--secs S] [--reconnect] [--segment OUT.ts] [--dump OUT.ts] [--rate-Bps R]`): byte count, video PES segment with arrival marks, raw dump with per-recv timestamps, slow-client throttling; use it instead of writing another loopback viewer.
  - [`tools/ab_run.py`](../tools/ab_run.py), [`tools/compare.py`](../tools/compare.py), [`tools/list_missed.py`](../tools/list_missed.py) -- offline model A/B comparison scripts; [`tools/visualize.py`](../tools/visualize.py) (oracle boxes on one frame), [`tools/night_survey.py`](../tools/night_survey.py) (`[--band]` brightness survey of night frames).
  - [`tools/bench_npu.c`](../tools/bench_npu.c), [`tools/bench_npu_pool.cpp`](../tools/bench_npu_pool.cpp) -- pure NPU throughput microbenchmarks.
  - [`tools/gen_glyph_font.py`](../tools/gen_glyph_font.py) -- bakes the callout label font (DejaVu Sans) into the generated `include/core/glyph_font_table.hpp`.
