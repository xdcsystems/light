# light_ai -- Board SDK & Operations Reference (On-Demand)

Read this file only when working on board SDK libraries, `BUILD_ON_A76` internals, `clangd`,
live camera/NPU/GPU hardware gates, USB camera replug tests, or systemd/NVMe ops.

## Board SDK & Isolated Dependencies
Distro packages stay installed for baseline OS compatibility: `librockchip-mpp1` 1.5.0, `librga2` 2.2.0 (`.pc`: 1.3.8 / 2.1.0), FFmpeg 4.3 (`so.58`).
Never modify user-owned SDK source checkouts or `/usr/local` without explicit approval.
- **FFmpeg (`ffmpeg-rockchip`, LGPL-3.0 in `/opt/light_ai/deps`):**
  Built in isolation via [`scripts/build_deps_opt.sh`](../scripts/build_deps_opt.sh) (`./scripts/build_deps_opt.sh --only ffmpeg-lgpl --ffmpeg-src /path/to/ffmpeg-rockchip`) with `--enable-version3 --disable-gpl --disable-nonfree --enable-shared --disable-static --enable-rkmpp --enable-rkrga --enable-libdrm --enable-pic`.
  CMake pins `libav*` via `LIGHT_AI_DEPS_DIR=/opt/light_ai/deps` (`LIGHT_AI_DEPS_PKGCONF_DIR=/opt/light_ai/deps/lib/pkgconfig`) so distro FFmpeg 4.x and any `/usr/local/lib/libav*` cannot leak in.
- **OpenSSL 3.5 LTS (Apache-2.0, EOL `2030-04-08`, in `/opt/light_ai/deps/lib`):**
  Built in isolation via `./scripts/build_deps_opt.sh --only openssl3 --openssl-src <dir|tarball>` with
  `--prefix=/opt/light_ai/deps --libdir=lib --openssldir=/etc/ssl`, `shared no-tests no-docs no-static-engine`,
  and `-Wl,--disable-new-dtags -Wl,-rpath,/opt/light_ai/deps/lib` (`make install_sw`, `.a` removed, never touches
  system `libssl1.1`). `light-ai-curiosity` loads `/opt/light_ai/deps/lib/libssl.so.3` via `dlopen`.
- **MPP (`rockchip_mpp`):** `/usr/local` (`rockchip_mpp.pc`, headers `/usr/local/include/rockchip/`).
  Always include `<rockchip/...>`; bare `#include <rk_mpi.h>` does not compile.
- **RGA (`librga`):** `airockchip/librga` 1.10.6_[3], prebuilt `librga.so` in `/usr/local/lib`, flat headers in `/usr/local/include/` (`<im2d.h>`, `<rga.h>`).
  Never `#include <rga/im2d.h>` (picks distro 2.2.0 headers against 1.10.6 library).
- **Include/library paths:** `CMakeLists.txt` resolves FFmpeg strictly from `LIGHT_AI_DEPS_PKGCONF_DIR` (`/opt/light_ai/deps/lib/pkgconfig`). `pkg_check_modules` caches in `CMakeCache.txt` (verify path changes in a fresh build dir).
- **RKNN (`rknpu2`):** V2.5.0; `/usr/lib/librknnrt.so` (2.5.0); override header/library discovery via `-DRKNN_ROOT=/path/to/rknpu2`.
- **Mali OpenCL 3.0 (`libOpenCL.so.1` / `libmali`):** Khronos ICD loader + ARM Mali G610 driver; clean-room headers vendored in `externals/opencl_headers`.
- **Loader `DT_RPATH`:** `light_ai`, `light-ai-telemetry`, and the Bio-AI tools (`bion_inspect`, `ocl_precompile`, `rga2_smoke`, `biocore_mali_bench` when `BIOCORE_BUILD_OPENCL_TARGET=ON`) link with strict `DT_RPATH=/opt/light_ai/deps/lib` (`--disable-new-dtags`, zero `RUNPATH`, zero `/usr/local/lib/libav*`); `light_ai` and `light-ai-telemetry` additionally enforce startup `dl_iterate_phdr` verification (`rpath_verify`).
  Verify: `bash scripts/audit_licenses.sh` and `ldd build/light_ai | grep -E 'av|mpp|rga|rknn'`.

## `BUILD_ON_A76`, `isolcpus` & Two-Pass Tidy Internals
- `BUILD_ON_A76` (resolved by `scripts/a76_env.sh` in `build.sh`, `test.sh`, `tidy_run.sh`; invalid value exits 2):
  - `auto` (default): A76 cores `4-7` if `a76_slot.sh --check` passes, else unpinned with 1-line reason.
  - `1`: strict (failed preflight exits 1); `0`: unpinned, no preflight.
  - Each compile/tidy job takes 1 of 4 `flock` slots on `4-7` (`scripts/a76_slot.sh`, `-j4` for builds/tests; `min(4, MemAvailable/400 MB)` for tidy); in `scripts/test.sh`, only the two single-threaded BioCore soak suites (`biocore_ion_soak_2h`, `biocore_soak_16n`) take A76 slots when `BUILD_ON_A76=1` (all other test and TSan suites stay unpinned).
  - Launcher uses `CMAKE_RULE_LAUNCH_COMPILE` (kept out of `compile_commands.json`; never use `CMAKE_CXX_COMPILER_LAUNCHER`).
  - Preflight fails if `light_ai` / `light_ai*.service` runs or cpuset blocks `4-7` (`isolate_rt.sh on`).
  - Never override `isolcpus=4-7` / cpuset RT isolation (`isolate_rt.sh on`) or pin builds onto isolated RT cores with `taskset -c 0-7 ./scripts/build.sh`.
- **Two-pass tidy:** self-test + `scripts/rules_lint.sh`, then `main` (`clang-tidy-11`, `.clang-tidy`, `tests/.clang-tidy`) and `rules` (pinned `clang-tidy==23.1.4` in `venv/`, `scripts/tidy_rules.yaml`: cognitive complexity 20, `misc-const-correctness`, `custom-*`).
  Logs: `build/tidy/{src,tests,externals,modules,tools}/<path>.log`, `build/tidy/rules/{src,tests,externals,modules,tools}/<path>.log`, `build/tidy/selftest/`. Cache: `build/tidy-cache` (`TIDY_NO_CACHE=1`).
- **Editor `clangd`:** `venv/bin/clangd` (`22.1.1`) symlinked from `~/.local/bin/clangd`. Single-file check:
  `venv/bin/clangd --check=src/a.cpp 2>&1 | grep -E '^E\[[^]]*\] \['` (hints only; gate is authority).
- **Unit tests:** `bash scripts/test.sh` (host-side, SDK-free). Single suite / flake hunt:
  `./build/tests/light_ai_tests [substr...] [--exclude substr] [--repeat N]` (also `light_ai_tests_tsan`).

## Live Runs, Hardware Gates & USB Replug
- **Live run:**
      sudo -n timeout -s INT 90 ./build/light_ai --device /dev/video20 --pool 3 --frames 600 > build/run.log 2>&1
  `timeout` MUST run inside `sudo` (`sudo` does not relay SIGINT from its own pgrp). Exit 124 = timer stop (normal).
  Captures (`--cal`) go to `--cal-dir dataset_<name>`, never `build/` or existing `dataset/`.
  Restore ownership after `sudo` runs: `sudo -n chown -R "$(id -un):" build dataset` (and `dataset_<name>`).
- **License, RPATH & Hardware Gates:**
  1. **License & RPATH audit:** `bash scripts/audit_licenses.sh` (verifies LGPL-3.0 `ffmpeg-rockchip`, strict `DT_RPATH=/opt/light_ai/deps/lib`, zero `orchestrator_evolution` symbols, and `public-hygiene`).
  2. **Mali OpenCL / BioCore gate** (PRs touching `externals/biocore/`, `kernels/`, `tools/ocl_precompile.cpp`, or `tools/biocore_mali_bench.cpp`):
     - `./build/ocl_precompile --cache-dir "${TMPDIR:-./build}/biocore_ocl_cache"` (atomic OpenCL binary cache build)
     - `BUILD_ON_A76=1 bash scripts/a76_slot.sh ./build/biocore_mali_bench --cache-dir "${TMPDIR:-./build}/biocore_ocl_cache"` (Mali G610 vs CPU NEON FP64 parity, ion conservation, and latency)
  3. **RGA2 DMA-BUF & NPU gate** (PRs touching `src/npu/`, `include/npu/`, `src/media/rga*`, or `src/app/pipeline.cpp`):
     - `./build/rga2_smoke --src-size 1920x1080 --dst-y8 320x320 --crop 640x320:640x640 --stress-dma32` (never concurrent with `light_ai`)
     - Live `--pool 2` run >= 60 s (when `light-ai-voice` owns `CORE_2`; use `--pool 3` only standalone with `light-ai-voice` stopped)
     - `dmesg | grep -Ei "Oops|BUG:|rknpu|Unable to handle"` (zero new errors).
- **USB camera unplug/replug** (never ask the user to pull the cable):
      sudo -n /usr/local/sbin/light-usb-replug list
      sudo -n /usr/local/sbin/light-usb-replug cycle /dev/video20 5
      sudo -n /usr/local/sbin/light-usb-replug off /dev/video20
      sudo -n /usr/local/sbin/light-usb-replug on <busid>
  Camera may return as `/dev/video21` (check `list`). Root-owned copy of `scripts/usb_replug.sh`.
- **Models:** `light_ai/misc/` (not in git; default `./misc/yolov5s_relu_int8_mmse_v5.rknn`).

## Verified Board Hardware Probe (`PR-W1-01`, 2026-12-19)
Read-only probe on `/proc/device-tree/model`: `Rockchip RK3588 CokePi Plus LP4 V10 Board RK3588_CPP_DEBUG_FIX_V2` (`compatible=rockchip,rk3588-cpp-mipi0-v10`, board silkscreen CoolPi Model Plus RK3588 V1.0 / `CPP-3588`, Debian 11 `aarch64`):
- **ALSA audio cards (`/proc/asound/cards`, `arecord -l`, `aplay -l`):**
  - `card 0` (`rockchiphdmi0`): playback (`pcmC0D0p`).
  - `card 1` (`rockchiphdmi1`): playback (`pcmC1D0p`).
  - `card 2` (`rockchipes8389`, onboard `everest,es8389` at `/i2c@feab0000/es8389@10`, bound by DT node `/es8388-sound`): capture (`pcmC2D0c`) and playback (`pcmC2D0p`).
  - `card 3` (`Webcam`, USB Audio capture device `1bcf:2283`): capture (`pcmC3D0c`).
- **Audio DTS nodes (`/proc/device-tree/`):**
  - **HW-VAD: NO** (`/vad@fe4d0000`, `rockchip,rk3588-vad`, `status=disabled`); Wave 2 `PR-W2-01` uses software energy/ZCR/NN-VAD on A55 over ALSA.
  - **PDM:** disabled (`/pdm@fe4b0000`, `/pdm@fe4c0000`, `rockchip,rk3588-pdm`, `status=disabled`).
  - **Enabled I2S-TDM DT nodes (`status=okay`):** `/i2s@fe470000`, `/i2s@fddf0000`, `/i2s@fddf4000`, `/i2s@fddf8000` (`/i2s@fddf8000` has no bound ALSA card); sound nodes `/es8388-sound` (serves `es8389@10` as `rockchip-es8389`), `/hdmi0-sound`, `/hdmi1-sound` are `status=okay`, while `/i2c@feab0000/es8388@11` is `status=disabled`.
- **CMA & DMA-BUF heaps (`/proc/meminfo`, `/dev/dma_heap/`):**
  - Baseline: `MemTotal=4000632 kB` (~3907 MiB), `MemAvailable=3627116 kB`, `SwapTotal=2097148 kB` (`zram0`), `CmaTotal=524288 kB` (512 MiB), `CmaFree=399740 kB` (~390.4 MiB).
  - Available heaps: `cma`, `cma-uncached`, `system`, `system-dma32`, `system-uncached`, `system-uncached-dma32`.
- **`librga` 1.10.6 grayscale formats & RGA/MPP hardware:**
  - On RK3588 `RK_FORMAT_YCbCr_400` (`0x15 << 8`, `/usr/local/include/rga.h:75`) is **RGA2-only** (`IM_SCHEDULER_RGA2_CORE0`, all buffers `dma32`); RGA3 has no grayscale format, and `RK_FORMAT_Y8` (`0x34 << 8`, `/usr/local/include/rga.h:135`) is not listed for RK3588 (RGA2-Pro only). For RGB sources set a full-range CSC mode (default is BT.601 limited).
  - Platform RGA devices: `fdb60000.rga`, `fdb70000.rga`, `fdb80000.rga` (2x RGA3 + 1x RGA2).
  - MPP hardware & headers: `rkvdec-core0/1` (`mpp_rkvdec2`, VDPU381 lists HEVC in `mpp_soc.c`), `rkvenc-core0/1` (`mpp_rkvenc2`), headers expose `MPP_VIDEO_CodingHEVC` (`/usr/local/include/rockchip/rk_type.h:131`) and `MPP_FMT_YUV400` (`/usr/local/include/rockchip/mpp_frame.h:270`); runtime H.265 encode/decode not exercised in this probe.

## Soak Drop-In & NVMe Retention Deploy (`PR-OPS-02`)
- **Systemd local soak drop-in (`/etc/systemd/system/light_ai.service.d/10-local-soak.conf`):**
  - Keep host-specific NVMe soak paths out of `light_ai.service` and tracked repo files; place overrides only in the drop-in.
  - Copy [`config/systemd/10-local-soak.conf.example`](../config/systemd/10-local-soak.conf.example) to
    `/etc/systemd/system/light_ai.service.d/10-local-soak.conf`, replace `<nvme_soak_dir>` with a verified NVMe directory
    (never `/` or `/dev/mmcblk*`), create `<nvme_soak_dir>/tmp` (`0750`, `light-ai-core:light-ai`), and run
    `sudo -n systemctl daemon-reload`.
  - Sets `ReadWritePaths=<nvme_soak_dir> /var/lib/light_ai/clips`, `Environment="TMPDIR=<nvme_soak_dir>/tmp"`, and
    `TimeoutStopSec=45s` for clean soak flush without writing temporary files to tmpfs RAM or eMMC.
- **5-unit `MemoryMax` budget (CoolPi RK3588 4 GB):**
  - `light_ai` (`1150M`) + `light-ai-voice` (`1600M`) + `light-ai-curiosity` (`64M`) + `light-ai-telemetry` (`24M`) +
    `light-ai-nvme-retention` (`24M`) = `2,862 MiB <= 2,867.20 MiB` (`2.8 GiB`), all with `MemorySwapMax=0`.
- **NVMe retention deploy runbook (`/var/lib/light_ai/clips` & `light-ai-nvme-retention.timer`):**
  - Do **not** create `/var/lib/light_ai/clips` via `tmpfiles.d`: `systemd-tmpfiles` runs before NVMe mount guards and would
    create the directory on eMMC `/` if NVMe is unmounted.
  0. On the CoolPi `/` is on the eMMC, so the whole `/var/lib/light_ai` is a bind mount of an NVMe directory (`root:light-ai`, `0770`),
     deployed 2026-12-25 with an `/etc/fstab` line `<nvme_state_dir> /var/lib/light_ai none bind,nofail,x-systemd.requires-mounts-for=<nvme_mount> 0 0`.
     With `nofail` the board boots without the NVMe; then `/var/lib/light_ai` is the empty eMMC directory again, so check
     `findmnt -T /var/lib/light_ai` before starting services.
  1. Verify `/var/lib/light_ai/clips` resolves to NVMe (refuses `/` and `/dev/mmcblk*`) by reusing `scripts/storage_guard.sh`:
         sudo -n bash -c 'set -euo pipefail; source ./scripts/storage_guard.sh; \
           STORAGE_GUARD_STRICT=1 storage_guard nvme-clips /var/lib/light_ai/clips'
  2. Create the clips directory only after `storage_guard` succeeds:
         sudo -n install -d -o light-ai-core -g light-ai -m 0750 /var/lib/light_ai/clips
  3. Install the cleanup script (`0755`) and systemd units (`0644`):
         sudo -n install -D -m 0755 scripts/nvme_retention_cleanup.sh /opt/light_ai/scripts/nvme_retention_cleanup.sh
         sudo -n install -m 0644 config/systemd/light-ai-nvme-retention.service.example /etc/systemd/system/light-ai-nvme-retention.service
         sudo -n install -m 0644 config/systemd/light-ai-nvme-retention.timer.example /etc/systemd/system/light-ai-nvme-retention.timer
         sudo -n systemctl daemon-reload
  4. Verify dry-run as `light-ai-core` before enabling the timer:
         sudo -n -u light-ai-core /opt/light_ai/scripts/nvme_retention_cleanup.sh --target-dir /var/lib/light_ai/clips --dry-run
  5. Enable and verify the hourly timer:
         sudo -n systemctl enable --now light-ai-nvme-retention.timer
         systemctl list-timers light-ai-nvme-retention.timer

## Isolated OpenSSL 3.5 LTS Deploy (`PR-OPS-03`)
- Closes `light-ai-curiosity` exit 3 (`curiosity_openssl3_not_found`) without touching Debian 11 system `libssl1.1`.
- Permissions: `/opt/light_ai/deps/lib` (`0755`) and `libssl.so.3`/`libcrypto.so.3` (`0755`) stay readable by non-root
  `User=light-ai-curiosity` under `ProtectSystem=strict` and `MemoryDenyWriteExecute=yes` (non-executable `GNU_STACK`).
  1. Build and install OpenSSL 3.5 LTS from a verified tarball (or unpacked source dir):
         ./scripts/build_deps_opt.sh --only openssl3 --openssl-src /path/to/openssl-3.5.x.tar.gz \
           --openssl-sha256 <64-hex-sha256>
  2. Verify strict `DT_RPATH`, zero `RUNPATH`, and `audit_licenses.sh`:
         bash scripts/audit_licenses.sh
  3. Verify `light-ai-curiosity.service` (`RSS < 64M`, socket `/run/light_ai_curiosity/curiosity.sock` under `2750` dir)
     and run the real loopback TLS test (no silent skip):
         ./build/tests/light_ai_tests curiosity
