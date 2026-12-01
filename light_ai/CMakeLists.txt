cmake_minimum_required(VERSION 3.10)
project(light_ai C CXX)

# The launcher of scripts/a76_slot.sh (BUILD_ON_A76=1). CMake reads no variable of this name: forward it to the global
# property. Unlike CMAKE_CXX_COMPILER_LAUNCHER, the property stays out of compile_commands.json (tidy and its cache).
if(CMAKE_RULE_LAUNCH_COMPILE)
    set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "${CMAKE_RULE_LAUNCH_COMPILE}")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# The self-built MPP / RGA .pc files of /usr/local win over the distro ones, also for a direct cmake call (the same
# prepend as scripts/build.sh). PKG_CONFIG_PATH only prepends: the distro .pc files stay visible for egl / glesv2.
set(LOCAL_PKGCONF_DIR "/usr/local/lib/pkgconfig")
if(IS_DIRECTORY "${LOCAL_PKGCONF_DIR}" AND NOT "$ENV{PKG_CONFIG_PATH}" MATCHES "^${LOCAL_PKGCONF_DIR}(:|$)")
    if("$ENV{PKG_CONFIG_PATH}" STREQUAL "")
        set(ENV{PKG_CONFIG_PATH} "${LOCAL_PKGCONF_DIR}")
    else()
        set(ENV{PKG_CONFIG_PATH} "${LOCAL_PKGCONF_DIR}:$ENV{PKG_CONFIG_PATH}")
    endif()
endif()

find_package(PkgConfig REQUIRED)
pkg_check_modules(MPP REQUIRED rockchip_mpp)
pkg_check_modules(RGA REQUIRED librga)

# M3.7: GPU box drawing (Mali G610) — EGL/GBM + GLES2/3 (ES3 context, ES2 fallback), entry points via
# eglGetProcAddress at runtime; libdl for the dlopen'ed libgbm.
pkg_check_modules(EGL REQUIRED egl glesv2)

# Self-built ffmpeg (prefix /usr/local) — for the M3.5 phase A0 preview only.
# Pin libav* to the self-built ffmpeg in /usr/local. The distro ffmpeg 4.x
# headers/libs must never leak back into the build: they caused the ABI
# mismatch crashes (codecpar segfault, 'No codec tag defined').
# PKG_CONFIG_LIBDIR *replaces* the pkg-config search list, so the distro
# .pc files cannot be picked up. Override: cmake -DFFMPEG_PKGCONF_DIR=...
if(NOT DEFINED FFMPEG_PKGCONF_DIR)
    set(FFMPEG_PKGCONF_DIR "/usr/local/lib/pkgconfig")
endif()
if(NOT EXISTS "${FFMPEG_PKGCONF_DIR}/libavformat.pc")
    message(FATAL_ERROR "libavformat.pc not found in ${FFMPEG_PKGCONF_DIR}\n"
        "Install the self-built ffmpeg as shared libs first:\n"
        "  cd ~/work/ffmpeg-rockchip && ./configure --enable-shared "
        "--disable-static --prefix=/usr/local <flags>\n"
        "  make -j$(nproc) && sudo make install && sudo ldconfig")
endif()
set(ENV{PKG_CONFIG_LIBDIR} "${FFMPEG_PKGCONF_DIR}")
# PKG_CONFIG_PATH is searched before PKG_CONFIG_LIBDIR and would beat the FFMPEG_PKGCONF_DIR override: unset it
# for the AV check only.
set(SAVED_PKG_CONFIG_PATH "$ENV{PKG_CONFIG_PATH}")
unset(ENV{PKG_CONFIG_PATH})

pkg_check_modules(AV REQUIRED libavformat libavcodec libavutil)

if(NOT SAVED_PKG_CONFIG_PATH STREQUAL "")
    set(ENV{PKG_CONFIG_PATH} "${SAVED_PKG_CONFIG_PATH}")
endif()

# --- RKNN runtime -----------------------------------------------------------
# rknn_api.h and librknnrt.so are located via standard CMake find calls.
# Override: cmake -DRKNN_ROOT=/path/to/rknpu2 .. (or export the
# RKNN_ROOT environment variable). The legacy hardcoded NVMe path is
# kept only as HINTS — checked first on the dev board, while on any
# other machine CMake silently proceeds to the standard system paths.
find_path(RKNN_API_INCLUDE_DIR rknn_api.h
    HINTS ${RKNN_ROOT}/include $ENV{RKNN_ROOT}/include
          /mnt/nvme_data/work/rknn_model_zoo/3rdparty/rknpu2/include
    PATHS /usr/local/include /usr/include
    PATH_SUFFIXES rknn
)

find_library(RKNN_RT_LIBRARY rknnrt
    HINTS ${RKNN_ROOT}/lib $ENV{RKNN_ROOT}/lib
    PATHS /usr/local/lib /usr/lib
)

if(NOT RKNN_API_INCLUDE_DIR)
    message(FATAL_ERROR
        "rknn_api.h not found.\n"
        "Set -DRKNN_ROOT=/path/to/rknpu2 (the dir containing include/ and lib/),\n"
        "or install the Rockchip NPU runtime system-wide (rknn_api.h in /usr/include[/rknn]).")
endif()
if(NOT RKNN_RT_LIBRARY)
    message(FATAL_ERROR
        "librknnrt.so not found (looked in RKNN_ROOT/lib, /usr/local/lib, /usr/lib).\n"
        "Set -DRKNN_ROOT=/path/to/rknpu2 or install librknnrt.so system-wide.")
endif()
message(STATUS "RKNN include: ${RKNN_API_INCLUDE_DIR}")
message(STATUS "RKNN lib:     ${RKNN_RT_LIBRARY}")

set(CMAKE_BUILD_RPATH "/usr/local/lib")
set(CMAKE_INSTALL_RPATH "/usr/local/lib")

# The SDK-free tracker, built once and linked into light_ai and person_jitter: one compile-DB entry per TU.
add_library(light_ai_tracker OBJECT
    src/core/tracker.cpp
    src/core/associator.cpp
    src/core/trail_window.cpp
)
target_include_directories(light_ai_tracker PRIVATE include)

# RGA crop/resize + RKNN engine (+ the status/geometry TUs they need), built once for light_ai and reid_smoke.
add_library(light_ai_npu_io OBJECT
    src/npu/rknn_engine.cpp
    src/media/rga_resizer.cpp
    src/core/status.cpp
    src/core/geometry.cpp
)
target_include_directories(light_ai_npu_io PRIVATE include ${RGA_INCLUDE_DIRS} ${RKNN_API_INCLUDE_DIR})

add_executable(light_ai
    $<TARGET_OBJECTS:light_ai_tracker>
    $<TARGET_OBJECTS:light_ai_npu_io>
    src/main.cpp
    src/source/camera_v4l2.cpp
    src/media/mpp_decoder.cpp
    src/media/mpp_h264_decoder.cpp
    src/npu/reid_worker.cpp
    src/npu/yolo_postprocess.cpp
    src/app/pipeline.cpp
    src/app/preprocessor.cpp
    src/app/analytics_stage.cpp
    src/app/stream_output.cpp
    src/app/source_supervisor.cpp
    src/source/sources.cpp
    src/render/overlay_sink.cpp
    src/platform/tcp_pull_server.cpp
    src/platform/tcp_send.cpp
    src/net/tcp_avio.cpp
    src/net/net_preview.cpp
    src/net/net_encoder.cpp
    src/render/gpu_box_drawer.cpp
    src/source/net_mjpeg_source.cpp
    src/source/net_rtsp_source.cpp
    src/render/box_mapper.cpp
    src/render/box_smoother.cpp
    src/core/timings.cpp
    src/app/console_reporter.cpp
    src/npu/cal_dumper.cpp
    src/config/cli.cpp
    src/config/option_registry.cpp
    src/config/config_file.cpp
    src/core/encoder_config.cpp
    src/core/param_set_cache.cpp
    src/core/pts_clock.cpp
    src/core/encode_pacer.cpp
    src/core/session_warmup.cpp
    src/core/glyph_font.cpp
    src/core/callout.cpp
    src/core/overlay_raster.cpp
    src/core/idle_plate.cpp
    src/core/perf_reporter.cpp
    src/core/rtsp_jitter_pacer.cpp
    src/core/http_url.cpp
    src/core/http_head.cpp
    src/core/multipart_reader.cpp
    src/core/yolo_decoder.cpp
    src/core/auto_orient.cpp
    src/core/global_track.cpp
    src/platform/buffered_socket.cpp
    src/source/mjpeg_slot_pool.cpp
    src/net/encoder_frame_pool.cpp
    src/net/frame_composer.cpp
    src/net/av_packet_queue.cpp
    src/net/av_packet.cpp
    src/net/mux_session.cpp
    src/net/h264_encoder.cpp
    src/net/network_init.cpp
    src/sys/process_env.cpp
    src/sys/signal_waiter.cpp
    src/sys/cpu_affinity.cpp
    externals/inih/ini.c
)
target_compile_definitions(light_ai PRIVATE INI_CALL_HANDLER_ON_NEW_SECTION=1)

# Offline display-jitter probe over a --box-log CSV (tools/person_jitter.cpp), host only.
add_executable(person_jitter
    tools/person_jitter.cpp
    $<TARGET_OBJECTS:light_ai_tracker>
)
target_include_directories(person_jitter PRIVATE include)

# On-board hardware Re-ID smoke (RGA crop_resize -> DMA sync -> RknnEngine on one slot).
add_executable(reid_smoke
    tools/reid_smoke.cpp
    $<TARGET_OBJECTS:light_ai_npu_io>
)
target_include_directories(reid_smoke PRIVATE include ${RGA_INCLUDE_DIRS} ${RKNN_API_INCLUDE_DIR})
target_link_libraries(reid_smoke PRIVATE ${RGA_LIBRARIES} ${RKNN_RT_LIBRARY} pthread dl)
target_link_directories(reid_smoke PRIVATE ${RGA_LIBRARY_DIRS})

target_include_directories(light_ai PRIVATE
    include
    externals/inih
    ${MPP_INCLUDE_DIRS}
    ${RGA_INCLUDE_DIRS}
    ${RKNN_API_INCLUDE_DIR}
    ${AV_INCLUDE_DIRS}
    ${EGL_INCLUDE_DIRS}
)

target_link_libraries(light_ai PRIVATE
    ${MPP_LIBRARIES}
    ${RGA_LIBRARIES}
    ${AV_LIBRARIES}
    ${RKNN_RT_LIBRARY}
    pthread
    anl   # getaddrinfo_a / gai_suspend / gai_cancel (BufferedSocket hostname lookup)
    ${EGL_LIBRARIES}
    dl
)

target_link_directories(light_ai PRIVATE ${MPP_LIBRARY_DIRS} ${RGA_LIBRARY_DIRS} ${AV_LIBRARY_DIRS})

# --- CPU flags (RK3588: 4x Cortex-A76 cpu4-7 + 4x Cortex-A55 cpu0-3) --------
#
# Both clusters expose an IDENTICAL feature set (verified on the board 2026-11-03,
# /proc/cpuinfo, cpu0 == cpu4): fp asimd aes sha2 crc32 atomics (LSE)
# fphp asimdhp lrcpc dcpop asimddp (dotprod). A binary built with +dotprod/+crypto 
# is therefore legal on ALL eight cores. Instruction set aside, the hot
# threads (pipeline main + NPU workers) are pinned to the A76 cluster by
# cpu_affinity.cpp (best-effort; 2026-11-12 audit follow-up): a bursty
# cv-woken worker may drift to A55 under CFS/EAS. Network/background
# threads stay with the scheduler.
# LSE atomics (std::atomic stop flag) are valid on A55 as well.
# Clang rejects the dotted "cortex-a76.cortex-a55" form in -mtune (GCC-only big.LITTLE syntax),
# so the compiler branches are separate.
# -DTARGET_CPU_FLAGS="..." from the CLI enters the cache BEFORE this
# block, and DEFINED sees both cache and normal variables: the default is set only
# when no override was given. Previously a plain set() shadowed the cache and
# silently overwrote the CLI value.

if(NOT DEFINED TARGET_CPU_FLAGS)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set(TARGET_CPU_FLAGS "-mcpu=cortex-a76+crypto+dotprod")
    else()
        set(TARGET_CPU_FLAGS "-mcpu=cortex-a76+dotprod+crypto -mtune=cortex-a76.cortex-a55")
    endif()
    set(TARGET_CPU_FLAGS "${TARGET_CPU_FLAGS}" CACHE STRING
        "CPU flags for the target SoC")
endif()

# spaces -> semicolons so CMake passes each flag to the compiler as a separate argument
string(REPLACE " " ";" TARGET_CPU_FLAGS_LIST "${TARGET_CPU_FLAGS}")

# No -O level here: CMAKE_BUILD_TYPE sets it (Release, the default: -O3 -DNDEBUG; RelWithDebInfo: -O2 -g -DNDEBUG;
# Debug: -g).
target_compile_options(light_ai PRIVATE
    ${TARGET_CPU_FLAGS_LIST}
    -Wall -Wextra
)
target_compile_options(light_ai_tracker PRIVATE ${TARGET_CPU_FLAGS_LIST} -Wall -Wextra)
target_compile_options(light_ai_npu_io PRIVATE ${TARGET_CPU_FLAGS_LIST} -Wall -Wextra)
target_compile_options(person_jitter PRIVATE ${TARGET_CPU_FLAGS_LIST} -Wall -Wextra -Werror)
target_compile_options(reid_smoke PRIVATE ${TARGET_CPU_FLAGS_LIST} -Wall -Wextra -Werror)
