cmake_minimum_required(VERSION 3.16)
project(light_ai C CXX)

if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "/opt/light_ai" CACHE PATH "Default Aurora Bio-AI install prefix" FORCE)
endif()

if(NOT (CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$" AND CMAKE_SYSTEM_NAME STREQUAL "Linux"))
    message(FATAL_ERROR "light_ai Bio-AI builds strictly on CoolPi RK3588 Linux aarch64.")
endif()

# Forward A76 slot launcher without polluting compile_commands.json
if(CMAKE_RULE_LAUNCH_COMPILE)
    set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "${CMAKE_RULE_LAUNCH_COMPILE}")
endif()

# Homogeneous C++17 across root CMakeLists.txt, tests/, modules/*, and externals/biocore/
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Isolated third-party prefix (/opt/light_ai/deps) MUST precede /usr/local/lib/pkgconfig
set(LIGHT_AI_DEPS_DIR "/opt/light_ai/deps" CACHE PATH "Isolated third-party deps prefix")
set(LIGHT_AI_DEPS_PKGCONF_DIR "${LIGHT_AI_DEPS_DIR}/lib/pkgconfig" CACHE PATH "Isolated pkg-config dir")
set(LOCAL_PKGCONF_DIR "/usr/local/lib/pkgconfig")

if(NOT EXISTS "${LIGHT_AI_DEPS_PKGCONF_DIR}/libavformat.pc")
    message(FATAL_ERROR
        "LGPLv3 ffmpeg-rockchip not found in ${LIGHT_AI_DEPS_PKGCONF_DIR}. "
        "Run ./scripts/build_deps_opt.sh --only ffmpeg-lgpl first.")
endif()

# Prepend /usr/local/lib/pkgconfig for self-built MPP / RGA (distro .pc stay visible for egl/glesv2)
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
pkg_check_modules(EGL REQUIRED egl glesv2)

# Strict PKG_CONFIG_LIBDIR lookup helper for /opt/light_ai/deps packages:
# clears PKG_CONFIG_PATH during the call so /usr/local/lib/pkgconfig (GPL ffmpeg) can never leak in.
function(light_ai_pkg_check_opt prefix)
    set(_saved_libdir "$ENV{PKG_CONFIG_LIBDIR}")
    set(_saved_path "$ENV{PKG_CONFIG_PATH}")
    unset(ENV{PKG_CONFIG_PATH})
    set(ENV{PKG_CONFIG_LIBDIR} "${LIGHT_AI_DEPS_PKGCONF_DIR}")
    pkg_check_modules(${prefix} REQUIRED IMPORTED_TARGET ${ARGN})
    get_target_property(_opt_inc PkgConfig::${prefix} INTERFACE_INCLUDE_DIRECTORIES)
    if(_opt_inc)
        set_target_properties(PkgConfig::${prefix} PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES ""
            INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_opt_inc}"
        )
    endif()
    if(NOT _saved_libdir STREQUAL "")
        set(ENV{PKG_CONFIG_LIBDIR} "${_saved_libdir}")
    else()
        unset(ENV{PKG_CONFIG_LIBDIR})
    endif()
    if(NOT _saved_path STREQUAL "")
        set(ENV{PKG_CONFIG_PATH} "${_saved_path}")
    else()
        unset(ENV{PKG_CONFIG_PATH})
    endif()
endfunction()

light_ai_pkg_check_opt(AV libavformat libavcodec libavutil)

# Strict DT_RPATH pointing ONLY to /opt/light_ai/deps/lib (--disable-new-dtags; zero /usr/local/lib fallback).
set(CMAKE_SKIP_BUILD_RPATH FALSE)
set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH FALSE)
set(CMAKE_INSTALL_RPATH "${LIGHT_AI_DEPS_DIR}/lib")
add_link_options(-Wl,--disable-new-dtags)

# External SDK paths (zero hardcoded host mount paths in git)
set(RKNN_ROOT "" CACHE PATH "Path to rknpu2 SDK containing include/rknn_api.h")
set(OCL_HEADERS_ROOT "" CACHE PATH "Optional path to OpenCL 3.0 headers (fallback: externals/opencl_headers)")
set(LIGHT_AI_CORE_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include" CACHE PATH "Header-only include/core/ contracts")
set(BIOCORE_UPSTREAM_DIR "" CACHE PATH "Optional out-of-tree path to private BioNeuronCore upstream")

find_path(RKNN_API_INCLUDE_DIR rknn_api.h
    HINTS ${RKNN_ROOT}/include $ENV{RKNN_ROOT}/include
          ${RKNN_ROOT} $ENV{RKNN_ROOT}
          ${LIGHT_AI_DEPS_DIR}/include
    PATHS /usr/local/include /usr/include
    PATH_SUFFIXES rknn include
)
find_library(RKNN_RT_LIBRARY rknnrt
    HINTS ${RKNN_ROOT}/lib $ENV{RKNN_ROOT}/lib
    PATHS /usr/local/lib /usr/lib /usr/lib/aarch64-linux-gnu
)
if(NOT RKNN_API_INCLUDE_DIR)
    message(FATAL_ERROR
        "rknn_api.h not found. Pass -DRKNN_ROOT=/path/to/rknpu2 or export RKNN_ROOT.")
endif()
if(NOT RKNN_RT_LIBRARY)
    message(FATAL_ERROR
        "librknnrt.so not found. Pass -DRKNN_ROOT=/path/to/rknpu2 or install librknnrt.so.")
endif()
message(STATUS "RKNN include: ${RKNN_API_INCLUDE_DIR}")
message(STATUS "RKNN lib:     ${RKNN_RT_LIBRARY}")

# Cacheable two-branch TARGET_CPU_FLAGS (no -O* here: CMAKE_BUILD_TYPE controls optimization)
if(NOT DEFINED TARGET_CPU_FLAGS)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set(TARGET_CPU_FLAGS "-march=armv8.2-a+dotprod+fp16+crc+rcpc+crypto -mtune=cortex-a76")
    else()
        set(TARGET_CPU_FLAGS "-march=armv8.2-a+dotprod+fp16+crc+rcpc+crypto -mtune=cortex-a76.cortex-a55")
    endif()
    set(TARGET_CPU_FLAGS "${TARGET_CPU_FLAGS}" CACHE STRING "Target aarch64 CPU tuning flags")
endif()
separate_arguments(TARGET_CPU_FLAGS_LIST UNIX_COMMAND "${TARGET_CPU_FLAGS}")

# Deterministic IEEE-754 flags (0 ULP A55 vs A76) and strict first-party warning flags
set(LIGHT_AI_FP_FLAGS -fno-fast-math -ffp-contract=off -fno-math-errno)
set(LIGHT_AI_WARN_FLAGS -Wall -Wextra -Wpedantic -Werror)

# Two-contour self-contained BioCore subproject (light_ai::biocore + light_ai::biocore_cpu)
add_subdirectory(externals/biocore)

# SDK-free tracker object library shared by light_ai and person_jitter
add_library(light_ai_tracker OBJECT
    src/core/tracker.cpp
    src/core/associator.cpp
    src/core/trail_window.cpp
)
target_include_directories(light_ai_tracker PRIVATE include)
target_compile_options(light_ai_tracker PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} -Wall -Wextra)

add_executable(light_ai
    $<TARGET_OBJECTS:light_ai_tracker>
    src/main.cpp
    src/core/status.cpp
    src/core/crc32c.cpp
    src/core/bion_format.cpp
    src/core/bion_format_v16.cpp
    src/core/bion_sidecar.cpp
    src/core/audit_log.cpp
    src/core/thermal_policy.cpp
    src/core/geometry.cpp
    src/npu/rknn_engine.cpp
    src/media/rga_resizer.cpp
    src/source/camera_v4l2.cpp
    src/media/mpp_decoder.cpp
    src/media/mpp_h264_decoder.cpp
    src/media/mpp_clip_encoder.cpp
    src/npu/yolo_postprocess.cpp
    src/app/pipeline.cpp
    src/app/preprocessor.cpp
    src/app/analytics_stage.cpp
    src/app/bio_runtime_stage.cpp
    src/app/modular_cortex_runtime.cpp
    src/app/bion_checkpoint_worker.cpp
    src/app/memory_index_bridge.cpp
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
    src/sys/rpath_verify.cpp
    src/sys/meminfo_preflight.cpp
    src/sys/thermal_sysfs.cpp
    src/sys/core_ipc_shm.cpp
    src/sys/guard_shm_reader.cpp
    src/sys/bio_rate_monitor.cpp
    src/audio/vad_trigger.cpp
    src/audio/alsa_capture.cpp
    src/vision/vision_latent_sdr.cpp
    src/vision/vision_foa_loop.cpp
    externals/inih/ini.c
)
target_compile_definitions(light_ai PRIVATE INI_CALL_HANDLER_ON_NEW_SECTION=1 LIGHT_AI_HAS_RKMPP=1 LIGHT_AI_DEPS_LIB_PREFIX="${LIGHT_AI_DEPS_DIR}/lib/")
target_include_directories(light_ai PRIVATE include)
target_include_directories(light_ai SYSTEM PRIVATE
    externals/inih
    ${MPP_INCLUDE_DIRS}
    ${RGA_INCLUDE_DIRS}
    ${RKNN_API_INCLUDE_DIR}
    ${EGL_INCLUDE_DIRS}
)
target_link_libraries(light_ai PRIVATE
    light_ai::biocore_cpu
    PkgConfig::AV
    ${MPP_LIBRARIES}
    ${RGA_LIBRARIES}
    ${RKNN_RT_LIBRARY}
    pthread
    anl
    rt
    ${EGL_LIBRARIES}
    dl
)
target_link_directories(light_ai PRIVATE "${LIGHT_AI_DEPS_DIR}/lib")
target_compile_options(light_ai PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} -Wall -Wextra)
target_link_options(light_ai PRIVATE "-Wl,-Map=${CMAKE_BINARY_DIR}/light_ai.map")

# Offline display-jitter probe over a --box-log CSV (tools/person_jitter.cpp), host only.
add_executable(person_jitter
    tools/person_jitter.cpp
    $<TARGET_OBJECTS:light_ai_tracker>
)
target_include_directories(person_jitter PRIVATE include)
target_compile_options(person_jitter PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} -Wall -Wextra -Werror)

# Stage 1 Bio-AI hardware & snapshot inspection tools (PR-1D)
add_executable(bion_inspect
    tools/bion_inspect.cpp
    src/core/bion_format.cpp
    src/core/bion_format_v16.cpp
    src/core/bion_sidecar.cpp
    src/core/crc32c.cpp
)
target_include_directories(bion_inspect PRIVATE include)
target_compile_options(bion_inspect PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

add_executable(gen0_seed_writer
    tools/gen0_seed_writer.cpp
    src/core/bion_format.cpp
    src/core/bion_format_v16.cpp
    src/core/bion_sidecar.cpp
    src/core/crc32c.cpp
    src/core/audit_log.cpp
    src/core/status.cpp
    src/platform/audit_file_sink.cpp
)
target_include_directories(gen0_seed_writer PRIVATE include)
target_link_libraries(gen0_seed_writer PRIVATE light_ai::biocore_cpu)
target_compile_options(gen0_seed_writer PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

add_executable(adex_bottleneck_parity
    tools/adex_bottleneck_parity.cpp
    src/core/status.cpp
)
target_include_directories(adex_bottleneck_parity PRIVATE include)
target_link_libraries(adex_bottleneck_parity PRIVATE light_ai::biocore_cpu)
target_compile_options(adex_bottleneck_parity PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

add_executable(sdr_gate
    tools/sdr_gate.cpp
    src/audio/voice_sdr_encoder.cpp
    src/core/status.cpp
)
target_include_directories(sdr_gate PRIVATE include)
target_compile_options(sdr_gate PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

add_executable(ec_calib_bench
    tools/ec_calib_bench.cpp
    src/audio/ec_index_calib_sprt.cpp
    src/audio/voice_sdr_encoder.cpp
    src/app/memory_index_bridge.cpp
    src/core/audit_log.cpp
    src/core/crc32c.cpp
    src/core/status.cpp
)
target_include_directories(ec_calib_bench PRIVATE include)
target_link_libraries(ec_calib_bench PRIVATE light_ai::biocore_cpu)
target_compile_options(ec_calib_bench PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

add_executable(ps01_calib_bench
    tools/ps01_calib_bench.cpp
    src/app/ps01_dg_ca3_bench.cpp
    src/core/audit_log.cpp
    src/core/crc32c.cpp
    src/core/status.cpp
)
target_include_directories(ps01_calib_bench PRIVATE include)
target_link_libraries(ps01_calib_bench PRIVATE light_ai::biocore_cpu)
target_compile_options(ps01_calib_bench PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

add_executable(vision_closed_loop_bench
    tools/vision_closed_loop_bench.cpp
    src/vision/vision_microbench.cpp
    src/vision/vision_latent_sdr.cpp
    src/vision/vision_foa_loop.cpp
    src/audio/voice_sdr_encoder.cpp
    src/core/crc32c.cpp
    src/core/status.cpp
)
target_include_directories(vision_closed_loop_bench PRIVATE include)
target_link_libraries(vision_closed_loop_bench PRIVATE light_ai::biocore_cpu)
target_compile_options(vision_closed_loop_bench PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

add_executable(vision_foa_feature_dump
    tools/vision_foa_feature_dump.cpp
    src/vision/vision_foa_loop.cpp
    src/npu/rknn_engine.cpp
    src/sys/cpu_affinity.cpp
    src/sys/rpath_verify.cpp
    src/core/status.cpp
)
target_compile_definitions(vision_foa_feature_dump PRIVATE
    LIGHT_AI_HAS_AV=1
    LIGHT_AI_HAS_RKNN=1
    LIGHT_AI_DEPS_LIB_PREFIX="${LIGHT_AI_DEPS_DIR}/lib/"
)
target_include_directories(vision_foa_feature_dump PRIVATE include tools)
target_include_directories(vision_foa_feature_dump SYSTEM PRIVATE ${RKNN_API_INCLUDE_DIR})
target_link_libraries(vision_foa_feature_dump PRIVATE
    light_ai::biocore_cpu
    PkgConfig::AV
    ${RKNN_RT_LIBRARY}
    pthread
    rt
    dl
)
target_link_directories(vision_foa_feature_dump PRIVATE "${LIGHT_AI_DEPS_DIR}/lib")
target_compile_options(vision_foa_feature_dump PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

add_executable(cognitive_kpi_bench
    tools/cognitive_kpi_bench.cpp
    src/vision/vision_microbench.cpp
    src/vision/vision_latent_sdr.cpp
    src/vision/vision_foa_loop.cpp
    src/audio/voice_sdr_encoder.cpp
    src/core/audit_log.cpp
    src/core/crc32c.cpp
    src/core/status.cpp
)
target_include_directories(cognitive_kpi_bench PRIVATE include)
target_link_libraries(cognitive_kpi_bench PRIVATE light_ai::biocore_cpu)
target_compile_options(cognitive_kpi_bench PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

add_executable(learnability_probe
    tools/learnability_probe.cpp
    src/core/bion_format.cpp
    src/core/bion_format_v16.cpp
    src/core/bion_sidecar.cpp
    src/core/crc32c.cpp
    src/core/status.cpp
)
target_include_directories(learnability_probe PRIVATE include tools)
target_link_libraries(learnability_probe PRIVATE light_ai::biocore_cpu)
target_compile_options(learnability_probe PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

add_executable(speech_00a_probe
    tools/speech_00a_probe.cpp
    src/core/audit_log.cpp
    src/core/bion_format.cpp
    src/core/bion_format_v16.cpp
    src/core/bion_sidecar.cpp
    src/core/crc32c.cpp
    src/core/status.cpp
)
target_include_directories(speech_00a_probe PRIVATE include tools)
target_link_libraries(speech_00a_probe PRIVATE light_ai::biocore_cpu)
target_compile_options(speech_00a_probe PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

add_executable(teacher_exam
    tools/teacher_exam.cpp
    src/core/audit_log.cpp
    src/core/bion_format.cpp
    src/core/bion_format_v16.cpp
    src/core/bion_sidecar.cpp
    src/core/crc32c.cpp
    src/core/status.cpp
)
target_include_directories(teacher_exam PRIVATE include tools)
target_link_libraries(teacher_exam PRIVATE light_ai::biocore_cpu)
target_compile_options(teacher_exam PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

add_executable(sleep_retention_gate
    tools/sleep_retention_gate.cpp
    src/app/memory_index_bridge.cpp
    src/core/audit_log.cpp
    src/core/crc32c.cpp
    src/core/status.cpp
)
target_include_directories(sleep_retention_gate PRIVATE include)
target_link_libraries(sleep_retention_gate PRIVATE light_ai::biocore_cpu)
target_compile_options(sleep_retention_gate PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

add_executable(bio_t5_consolidation_bench
    tools/bio_t5_consolidation_bench.cpp
    src/audio/ec_index_calib_sprt.cpp
    src/audio/voice_sdr_encoder.cpp
    src/app/memory_index_bridge.cpp
    src/core/audit_log.cpp
    src/core/crc32c.cpp
    src/core/status.cpp
)
target_include_directories(bio_t5_consolidation_bench PRIVATE include)
target_link_libraries(bio_t5_consolidation_bench PRIVATE light_ai::biocore_cpu)
target_compile_options(bio_t5_consolidation_bench PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

add_executable(training_harness
    tools/training_harness.cpp
    src/core/bion_format.cpp
    src/core/bion_format_v16.cpp
    src/core/bion_sidecar.cpp
    src/core/crc32c.cpp
    src/core/audit_log.cpp
    src/core/thermal_policy.cpp
    src/core/status.cpp
    src/platform/audit_file_sink.cpp
    src/sys/bio_rate_monitor.cpp
    src/sys/core_ipc_shm.cpp
    src/sys/guard_shm_reader.cpp
    src/sys/meminfo_preflight.cpp
    externals/inih/ini.c
)
target_compile_definitions(training_harness PRIVATE INI_CALL_HANDLER_ON_NEW_SECTION=1)
target_include_directories(training_harness PRIVATE include)
target_include_directories(training_harness SYSTEM PRIVATE externals/inih)
target_link_libraries(training_harness PRIVATE light_ai::biocore_cpu rt)
target_compile_options(training_harness PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

if(OCL_HEADERS_ROOT)
    set(LIGHT_AI_OCL_INCLUDE_DIR "${OCL_HEADERS_ROOT}")
else()
    set(LIGHT_AI_OCL_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/externals/opencl_headers")
endif()
find_library(OPENCL_ICD_LIBRARY
    NAMES OpenCL libOpenCL.so.1
    PATHS /usr/lib/aarch64-linux-gnu /usr/local/lib /usr/lib
)
if(NOT OPENCL_ICD_LIBRARY)
    message(FATAL_ERROR "libOpenCL.so.1 not found for ocl_precompile.")
endif()
message(STATUS "OpenCL ICD:   ${OPENCL_ICD_LIBRARY}")

add_executable(ocl_precompile
    tools/ocl_precompile.cpp
)
target_include_directories(ocl_precompile PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/externals/biocore/include")
target_include_directories(ocl_precompile SYSTEM PRIVATE "${LIGHT_AI_OCL_INCLUDE_DIR}")
target_link_libraries(ocl_precompile PRIVATE "${OPENCL_ICD_LIBRARY}")
target_compile_options(ocl_precompile PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

# PR-3A.4 CPU/Mali parity + fused-step latency bench (links the OpenCL contour; never light_ai_tests)
if(BIOCORE_BUILD_OPENCL_TARGET)
    add_executable(biocore_mali_bench
        tools/biocore_mali_bench.cpp
        src/core/bion_format.cpp
        src/core/bion_format_v16.cpp
        src/core/bion_sidecar.cpp
        src/core/crc32c.cpp
        src/core/audit_log.cpp
    )
    target_include_directories(biocore_mali_bench PRIVATE include)
    target_link_libraries(biocore_mali_bench PRIVATE light_ai::biocore)
    target_compile_options(biocore_mali_bench PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

    add_executable(adex_tier1_bench
        tools/adex_tier1_bench.cpp
        src/core/bion_format.cpp
        src/core/bion_format_v16.cpp
        src/core/bion_sidecar.cpp
        src/core/crc32c.cpp
        src/core/audit_log.cpp
    )
    target_include_directories(adex_tier1_bench PRIVATE include)
    target_include_directories(adex_tier1_bench SYSTEM PRIVATE "${LIGHT_AI_OCL_INCLUDE_DIR}")
    target_link_libraries(adex_tier1_bench PRIVATE light_ai::biocore "${OPENCL_ICD_LIBRARY}")
    target_compile_options(adex_tier1_bench PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})
endif()

add_executable(rga2_smoke
    tools/rga2_smoke.cpp
)
target_include_directories(rga2_smoke PRIVATE include)
target_include_directories(rga2_smoke SYSTEM PRIVATE ${RGA_INCLUDE_DIRS})
target_link_directories(rga2_smoke PRIVATE ${RGA_LIBRARY_DIRS})
target_link_libraries(rga2_smoke PRIVATE ${RGA_LIBRARIES})
target_compile_options(rga2_smoke PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

# Stage 2 headless telemetry HTTP/SSE daemon (PR-2A, < 10 MiB RSS, 0 AI/media/DB/OpenSSL deps)
add_executable(light-ai-telemetry
    modules/telemetry/telemetry_main.cpp
    modules/telemetry/telemetry_config.cpp
    modules/telemetry/shm_reader.cpp
    modules/telemetry/telemetry_json.cpp
    modules/telemetry/http_server.cpp
    src/core/status.cpp
    src/core/crc32c.cpp
    src/sys/process_env.cpp
    src/sys/signal_waiter.cpp
    src/sys/rpath_verify.cpp
    externals/inih/ini.c
)
target_compile_definitions(light-ai-telemetry PRIVATE
    INI_CALL_HANDLER_ON_NEW_SECTION=1
    LIGHT_AI_DEPS_LIB_PREFIX="${LIGHT_AI_DEPS_DIR}/lib/"
)
target_include_directories(light-ai-telemetry PRIVATE include modules/telemetry)
target_include_directories(light-ai-telemetry SYSTEM PRIVATE externals/inih)
target_link_libraries(light-ai-telemetry PRIVATE pthread rt dl)
target_compile_options(light-ai-telemetry PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

# Wave 4 isolated A55 curiosity daemon (PR-W4-03): allowlist + SSRF guard + HTML sanitizer,
# AF_UNIX SOCK_SEQPACKET IPC, zero biocore/sqlite3/GPU/NPU/libssl1.1 dependencies.
add_executable(light-ai-curiosity
    modules/curiosity/curiosity_main.cpp
    modules/curiosity/allowlist_config.cpp
    modules/curiosity/html_sanitizer.cpp
    modules/curiosity/curiosity_policy.cpp
    modules/curiosity/curiosity_ipc.cpp
    modules/curiosity/curiosity_https_fetch.cpp
    src/core/ssrf_ip_check.cpp
    src/core/status.cpp
    src/core/crc32c.cpp
    src/sys/process_env.cpp
    src/sys/signal_waiter.cpp
)
target_include_directories(light-ai-curiosity PRIVATE include modules/curiosity)
target_link_libraries(light-ai-curiosity PRIVATE pthread rt dl)
target_compile_options(light-ai-curiosity PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

# PR-GUARD-01b Part 1a: pure rules, B3 limits parser, and frozen HB/STOP wire protocol
add_library(aurora_guard_core STATIC
    modules/guard/guard_limits.cpp
    modules/guard/guard_protocol.cpp
    modules/guard/guard_rules.cpp
    externals/inih/ini.c
)
target_compile_definitions(aurora_guard_core PRIVATE INI_CALL_HANDLER_ON_NEW_SECTION=1)
target_include_directories(aurora_guard_core PRIVATE include modules/guard)
target_include_directories(aurora_guard_core SYSTEM PRIVATE externals/inih)
target_compile_options(aurora_guard_core PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

# PR-GUARD-01b Part 1b: injectable POSIX/sysfs/procfs/cgroup/slot sensor reader
add_library(aurora_guard_sensors STATIC
    modules/guard/guard_sensors.cpp
)
target_include_directories(aurora_guard_sensors PRIVATE include modules/guard)
target_link_libraries(aurora_guard_sensors PRIVATE aurora_guard_core)
target_compile_options(aurora_guard_sensors PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

# PR-GUARD-01b Part 2: standalone aurora-guard supervisor daemon (< 16 MiB RSS, 0 AI/media/DB deps)
add_executable(aurora-guard
    modules/guard/guard_main.cpp
    modules/guard/guard_daemon.cpp
    modules/guard/guard_incident.cpp
    modules/guard/guard_link_socket.cpp
    modules/telemetry/shm_reader.cpp
    src/core/status.cpp
    src/core/crc32c.cpp
    src/core/thermal_policy.cpp
    src/sys/thermal_sysfs.cpp
    src/sys/meminfo_preflight.cpp
    src/sys/core_ipc_shm.cpp
    src/sys/process_env.cpp
    src/sys/signal_waiter.cpp
)
target_include_directories(aurora-guard PRIVATE include modules/guard modules/telemetry)
target_link_libraries(aurora-guard PRIVATE aurora_guard_sensors aurora_guard_core pthread rt)
target_compile_options(aurora-guard PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

# Wave 2 dedicated A55 voice daemon (PR-W2-02): sole owner of RKNN_NPU_CORE_2 (KWS/ASR/TTS),
# ALSA/VAD capture + zero-heap 80-bin MelFrontend + EventFd barge-in (< 200 ms).
add_executable(light-ai-voice
    src/main_voice.cpp
    src/audio/mel_frontend.cpp
    src/audio/voice_npu_stage.cpp
    src/audio/fast_predictor_ipc.cpp
    src/audio/fast_predictor_head.cpp
    src/audio/voice_rknn_backend.cpp
    src/audio/alsa_capture.cpp
    src/audio/alsa_playback.cpp
    src/audio/resampler_24k.cpp
    src/audio/speex_aec.cpp
    src/audio/vocos_contract.cpp
    src/audio/vocos_istft.cpp
    src/audio/vocos_rknn_backend.cpp
    src/audio/voice_latent_bank.cpp
    src/audio/voice_sdr_encoder.cpp
    src/audio/ec_index_calib_sprt.cpp
    src/speech/sqlite_wal_store.cpp
    src/speech/emmc_backup.cpp
    src/speech/voice_backup_worker.cpp
    src/app/memory_index_bridge.cpp
    src/audio/vad_trigger.cpp
    src/audio/curiosity_client.cpp
    src/audio/companion_s2s_wire.cpp
    src/audio/companion_s2s_jitter.cpp
    src/audio/companion_s2s_arbiter.cpp
    src/audio/voice_daemon_helpers.cpp
    src/sys/core_ipc_shm.cpp
    src/npu/rknn_engine.cpp
    src/core/status.cpp
    src/core/crc32c.cpp
    src/sys/process_env.cpp
    src/sys/signal_waiter.cpp
    src/sys/cpu_affinity.cpp
    src/sys/rpath_verify.cpp
)
target_compile_definitions(light-ai-voice PRIVATE
    LIGHT_AI_DEPS_LIB_PREFIX="${LIGHT_AI_DEPS_DIR}/lib/"
)
target_include_directories(light-ai-voice PRIVATE include)
target_include_directories(light-ai-voice SYSTEM PRIVATE ${RKNN_API_INCLUDE_DIR})
target_link_libraries(light-ai-voice PRIVATE ${RKNN_RT_LIBRARY} pthread rt dl)
target_compile_options(light-ai-voice PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})
target_link_options(light-ai-voice PRIVATE "-Wl,-Map=${CMAKE_BINARY_DIR}/light-ai-voice.map")

# Vocos RKNN NPU CORE_2 standalone smoke bench (PR-SMOKE-01): A55 pinned, reuses VoiceNpuStage + VocosRknnBackend + VocosIstft
execute_process(
    COMMAND git rev-parse --short HEAD
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    RESULT_VARIABLE _vocos_git_rc
    OUTPUT_VARIABLE _vocos_git_commit
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
if(NOT _vocos_git_rc EQUAL 0 OR NOT _vocos_git_commit)
    set(_vocos_git_commit "unknown")
endif()
add_executable(vocos_npu_smoke
    tools/vocos_npu_smoke.cpp
    src/audio/voice_npu_stage.cpp
    src/audio/voice_rknn_backend.cpp
    src/audio/vocos_contract.cpp
    src/audio/vocos_istft.cpp
    src/audio/vocos_rknn_backend.cpp
    src/npu/rknn_engine.cpp
    src/sys/cpu_affinity.cpp
    src/sys/meminfo_preflight.cpp
    src/core/status.cpp
)
target_compile_definitions(vocos_npu_smoke PRIVATE
    LIGHT_AI_BUILD_COMMIT="${_vocos_git_commit}"
)
target_include_directories(vocos_npu_smoke PRIVATE include tools)
target_include_directories(vocos_npu_smoke SYSTEM PRIVATE ${RKNN_API_INCLUDE_DIR})
target_link_libraries(vocos_npu_smoke PRIVATE ${RKNN_RT_LIBRARY} pthread rt dl)
target_compile_options(vocos_npu_smoke PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

# Standalone 4-scenario unattended ALSA/AEC/barge-in diagnostic probe (zero edits to light-ai-voice)
add_executable(voice_scenarios_probe
    tools/voice_scenarios_probe.cpp
    src/audio/alsa_capture.cpp
    src/audio/alsa_playback.cpp
    src/audio/resampler_24k.cpp
    src/audio/speex_aec.cpp
    src/audio/vad_trigger.cpp
    src/audio/mel_frontend.cpp
    src/audio/curiosity_client.cpp
    src/audio/companion_s2s_wire.cpp
    src/audio/companion_s2s_jitter.cpp
    src/audio/companion_s2s_arbiter.cpp
    src/audio/voice_daemon_helpers.cpp
    src/audio/vocos_contract.cpp
    src/audio/vocos_istft.cpp
    src/audio/voice_latent_bank.cpp
    src/core/status.cpp
    src/core/crc32c.cpp
    src/sys/process_env.cpp
    src/sys/signal_waiter.cpp
    src/sys/cpu_affinity.cpp
)
target_include_directories(voice_scenarios_probe PRIVATE include tools)
target_link_libraries(voice_scenarios_probe PRIVATE pthread rt dl)
target_compile_options(voice_scenarios_probe PRIVATE ${TARGET_CPU_FLAGS_LIST} ${LIGHT_AI_FP_FLAGS} ${LIGHT_AI_WARN_FLAGS})

# ------------------------------------------------------------------------------
# Install rules for /opt/light_ai staging deploy (preserves DT_RPATH=/opt/light_ai/deps/lib)
# ------------------------------------------------------------------------------
set(_light_ai_install_targets
    light_ai
    light-ai-voice
    light-ai-curiosity
    light-ai-telemetry
    aurora-guard
    training_harness
    gen0_seed_writer
    bion_inspect
    sdr_gate
    ocl_precompile
    vocos_npu_smoke
)
foreach(_t IN LISTS _light_ai_install_targets)
    if(TARGET "${_t}")
        set_target_properties("${_t}" PROPERTIES
            INSTALL_RPATH "${LIGHT_AI_DEPS_DIR}/lib"
            BUILD_WITH_INSTALL_RPATH ON
            INSTALL_RPATH_USE_LINK_PATH FALSE
        )
        install(TARGETS "${_t}" RUNTIME DESTINATION bin)
    endif()
endforeach()

install(PROGRAMS
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/nvme_retention_cleanup.sh"
    DESTINATION scripts
)

file(GLOB _light_ai_systemd_examples
    CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/config/systemd/*.service.example"
    "${CMAKE_CURRENT_SOURCE_DIR}/config/systemd/*.timer.example"
    "${CMAKE_CURRENT_SOURCE_DIR}/config/systemd/*.slice.example"
    "${CMAKE_CURRENT_SOURCE_DIR}/config/systemd/*.conf.example"
    "${CMAKE_CURRENT_SOURCE_DIR}/config/systemd/*.env.example"
)
if(_light_ai_systemd_examples)
    install(FILES ${_light_ai_systemd_examples}
        DESTINATION share/light_ai/systemd
    )
endif()
