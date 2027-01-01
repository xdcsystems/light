# Host-side unit tests for the pure-logic modules of light_ai.
# Standalone project: it needs only a C++17 compiler and pthreads -- no MPP/RGA/RKNN/ffmpeg/EGL --
# so it builds on the board and on any PC:
#   cmake -S tests -B build/tests && cmake --build build/tests && build/tests/light_ai_tests
# (or: bash scripts/test.sh). A module belongs here once it compiles without SDK headers.
cmake_minimum_required(VERSION 3.10)
project(light_ai_tests C CXX)

# The launcher of scripts/a76_slot.sh (BUILD_ON_A76=1). CMake reads no variable of this name: forward it to the global
# property. Unlike CMAKE_CXX_COMPILER_LAUNCHER, the property stays out of compile_commands.json (tidy and its cache).
if(CMAKE_RULE_LAUNCH_COMPILE)
    set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "${CMAKE_RULE_LAUNCH_COMPILE}")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# compile_commands.json for the clang-tidy gate (scripts/tidy_run.sh runs tests/*.cpp through both passes; #43)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(LIGHT_AI_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)

# Standalone CPU-only BioCore target (BIOCORE_ENABLE_OPENCL=0, zero libmali/OpenCL deps)
set(LIGHT_AI_CORE_INCLUDE_DIR "${LIGHT_AI_ROOT}/include" CACHE PATH "light_ai include/ directory")
set(BIOCORE_BUILD_OPENCL_TARGET OFF CACHE BOOL "Disable OpenCL target in standalone tests" FORCE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    set(TARGET_CPU_FLAGS_LIST -march=armv8.2-a+dotprod+fp16+crc+rcpc+crypto)
endif()
add_subdirectory(${LIGHT_AI_ROOT}/externals/biocore ${CMAKE_CURRENT_BINARY_DIR}/biocore)

# The ODR guard of externals/biocore must really stop CMake: configure the probe project (configure only, nothing is
# built) once per way to bring both flavours to one link line, and once with a single flavour as the control.
foreach(_probe control direct via_public_lib)
    execute_process(
        COMMAND ${CMAKE_COMMAND} -S ${CMAKE_CURRENT_SOURCE_DIR}/biocore_odr_probe
                -B ${CMAKE_CURRENT_BINARY_DIR}/biocore_odr_probe/${_probe}
                -DPROBE=${_probe} -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
                -DLIGHT_AI_CORE_INCLUDE_DIR=${LIGHT_AI_ROOT}/include
                -DBIOCORE_LINK_OPENCL_ICD=OFF
        RESULT_VARIABLE _probe_rc OUTPUT_VARIABLE _probe_out ERROR_VARIABLE _probe_out)
    if(_probe STREQUAL "control" AND NOT _probe_rc EQUAL 0)
        message(FATAL_ERROR "biocore ODR probe: the single-flavour control does not configure:\n${_probe_out}")
    endif()
    if(NOT _probe STREQUAL "control" AND (_probe_rc EQUAL 0 OR NOT _probe_out MATCHES "BIOCORE_OCL_MODE"))
        message(FATAL_ERROR "biocore ODR guard is dead: '${_probe}' links biocore and biocore_cpu together:\n${_probe_out}")
    endif()
endforeach()
message(STATUS "biocore ODR guard: OK (both flavours in one binary are rejected)")

add_executable(light_ai_tests
    test_main.cpp
    test_check_harness.cpp
    test_pod_containers.cpp
    test_box_math.cpp
    test_fp16.cpp
    test_rga_limits.cpp
    test_rknn_tensor_attr.cpp
    test_fixed_fmt.cpp
    test_line_scan.cpp
    test_yolo_decoder.cpp
    test_geometry.cpp
    test_jpeg_probe.cpp
    test_byte_window.cpp
    test_rtp_clock.cpp
    test_rtsp_jitter_pacer.cpp
    test_rtsp_jitter_threads.cpp
    test_status.cpp
    test_stop_flag.cpp
    test_joining_thread.cpp
    test_unique_fd.cpp
    test_non_copyable.cpp
    test_tcp_retry.cpp
    test_tcp_send.cpp
    test_tcp_pull_threads.cpp
    test_yolo_head_shape.cpp
    test_http_url.cpp
    test_http_head.cpp
    test_multipart_reader.cpp
    test_buffered_socket.cpp
    test_mjpeg_slot_pool.cpp
    test_net_mjpeg_source.cpp
    test_box_smoother.cpp
    test_box_filter.cpp
    test_kalman_axis.cpp
    test_associator.cpp
    test_auto_orient.cpp
    test_trail_window.cpp
    test_tracker.cpp
    test_box_mapper.cpp
    test_reference_chain.cpp
    test_config.cpp
    test_signals.cpp
    test_log.cpp
    test_async_log_sink.cpp
    test_cpu_affinity.cpp
    test_inference_pool.cpp
    test_timings.cpp
    test_perf_clock.cpp
    test_perf_reporter.cpp
    test_pi_mutex.cpp
    test_sd_watchdog.cpp
    test_console_reporter.cpp
    test_stream_output_threads.cpp
    test_cal_dumper.cpp
    test_usb_node_locator.cpp
    test_source_channel.cpp
    test_source_threads.cpp
    test_source_set.cpp
    test_source_prober.cpp
    test_encoder_config.cpp
    test_param_set_cache.cpp
    test_pts_clock.cpp
    test_encode_pacer.cpp
    test_session_warmup.cpp
    test_idle_plate.cpp
    test_glyph_font.cpp
    test_callout_layout.cpp
    test_overlay_raster.cpp
    test_rpath_verify.cpp
    test_preview_ring.cpp
    test_packet_queue.cpp
    test_session_gate.cpp
    test_infer_slot_threads.cpp
    test_ts_fanout.cpp
    test_bit_cast_crc32c.cpp
    test_ipc_contracts.cpp
    test_bion_format.cpp
    test_bion_v16.cpp
    test_bion_v16_r3_sidecar.cpp
    test_bion_horizon.cpp
    test_kls_coverage.cpp
    test_gronwall_horizon.cpp
    test_thermal_policy.cpp
    test_ipc_mpmc_tsan.cpp
    test_biocore.cpp
    test_biocore_ab.cpp
    test_biocore_state.cpp
    test_synapse_variant_c.cpp
    test_biocore_soak_16n.cpp
    test_biocore_ion_soak_2h.cpp
    test_biocore_retina.cpp
    test_da_stdp_math.cpp
    test_basal_ganglia.cpp
    test_bg_arbiter_stn_sbf.cpp
    test_adex_tier1.cpp
    test_adex_tier1_soa.cpp
    test_adex_tier1_event_qos.cpp
    test_modular_cortex_scale.cpp
    test_area_registry.cpp
    test_ec_split_and_frozen_gate.cpp
    test_ec_flags_online_elig.cpp
    test_ec_gini_allocator.cpp
    test_ewc_sleep_guard.cpp
    test_schema_consolidation_gate.cpp
    test_bio_freeze_guards.cpp
    test_teacher_attention_gate.cpp
    test_bg_autonomy_guard.cpp
    test_voice_sdr_encoder.cpp
    test_ec_index_calib_sprt.cpp
    test_vision_latent_sdr.cpp
    test_vision_foa_loop.cpp
    test_vision_foa_feature_dump.cpp
    test_qos_floor_foa_override.cpp
    test_vision_microbench.cpp
    test_hybrid_bridge.cpp
    test_hybrid_bridge_300k.cpp
    test_grn68.cpp
    test_bio_engine_sleep.cpp
    test_sleep.cpp
    test_audit_log.cpp
    test_gen0_harness.cpp
    test_audio_ring_vad.cpp
    test_mel_frontend.cpp
    test_voice_sink_vocos_aec.cpp
    test_voice_aec_barge_in.cpp
    test_voice_aec_continuous_sync.cpp
    test_voice_scenarios_probe.cpp
    test_companion_s2s.cpp
    test_kws_contract.cpp
    test_vocos_contract.cpp
    test_vocos_npu_smoke.cpp
    test_voice_latent_bank.cpp
    test_voice_sprt_aec_reactive.cpp
    test_fast_predictor_w8_01.cpp
    test_fast_predictor_w8_02.cpp
    test_training_lesson.cpp
    test_training_lesson_v2_map.cpp
    test_training_av_sdr_bridge.cpp
    test_training_readout_fc.cpp
    test_training_cross_route_eval.cpp
    test_training_cross_route_runner.cpp
    test_teacher_exam.cpp
    test_training_trial.cpp
    test_training_p0_p1.cpp
    test_training_p2_curator.cpp
    test_training_guard_telem.cpp
    test_training_promote_card.cpp
    test_telemetry.cpp
    test_bio_runtime_stage.cpp
    test_ps01_dg_ca3.cpp
    test_bion_checkpoint_worker.cpp
    test_thermal_sysfs.cpp
    test_meminfo_preflight.cpp
    test_vision_telemetry_tracker.cpp
    test_mpp_clip_encoder.cpp
    test_sqlite.cpp
    test_backup.cpp
    test_voice_backup_worker.cpp
    test_memory_bridge_reindex_waf.cpp
    test_speech_tag_capture.cpp
    test_alsa_drift_guard.cpp
    test_nightly_sleep_fsm.cpp
    # modules under test
    ${LIGHT_AI_ROOT}/src/core/geometry.cpp
    ${LIGHT_AI_ROOT}/src/core/encoder_config.cpp
    ${LIGHT_AI_ROOT}/src/media/mpp_clip_encoder.cpp
    ${LIGHT_AI_ROOT}/src/core/param_set_cache.cpp
    ${LIGHT_AI_ROOT}/src/core/pts_clock.cpp
    ${LIGHT_AI_ROOT}/src/core/encode_pacer.cpp
    ${LIGHT_AI_ROOT}/src/core/session_warmup.cpp
    ${LIGHT_AI_ROOT}/src/core/glyph_font.cpp
    ${LIGHT_AI_ROOT}/src/core/callout.cpp
    ${LIGHT_AI_ROOT}/src/core/overlay_raster.cpp
    ${LIGHT_AI_ROOT}/src/core/idle_plate.cpp
    ${LIGHT_AI_ROOT}/src/core/perf_reporter.cpp
    ${LIGHT_AI_ROOT}/src/core/status.cpp
    ${LIGHT_AI_ROOT}/src/core/crc32c.cpp
    ${LIGHT_AI_ROOT}/src/core/bion_format.cpp
    ${LIGHT_AI_ROOT}/src/core/bion_format_v16.cpp
    ${LIGHT_AI_ROOT}/src/core/bion_sidecar.cpp
    ${LIGHT_AI_ROOT}/src/core/audit_log.cpp
    ${LIGHT_AI_ROOT}/src/audio/vad_trigger.cpp
    ${LIGHT_AI_ROOT}/src/audio/alsa_capture.cpp
    ${LIGHT_AI_ROOT}/src/audio/mel_frontend.cpp
    ${LIGHT_AI_ROOT}/src/audio/voice_npu_stage.cpp
    ${LIGHT_AI_ROOT}/src/audio/fast_predictor_ipc.cpp
    ${LIGHT_AI_ROOT}/src/audio/fast_predictor_head.cpp
    ${LIGHT_AI_ROOT}/src/audio/resampler_24k.cpp
    ${LIGHT_AI_ROOT}/src/audio/vocos_contract.cpp
    ${LIGHT_AI_ROOT}/src/audio/vocos_istft.cpp
    ${LIGHT_AI_ROOT}/src/audio/speex_aec.cpp
    ${LIGHT_AI_ROOT}/src/audio/alsa_playback.cpp
    ${LIGHT_AI_ROOT}/src/audio/companion_s2s_wire.cpp
    ${LIGHT_AI_ROOT}/src/audio/companion_s2s_jitter.cpp
    ${LIGHT_AI_ROOT}/src/audio/companion_s2s_arbiter.cpp
    ${LIGHT_AI_ROOT}/src/audio/voice_daemon_helpers.cpp
    ${LIGHT_AI_ROOT}/src/audio/voice_latent_bank.cpp
    ${LIGHT_AI_ROOT}/src/audio/voice_sdr_encoder.cpp
    ${LIGHT_AI_ROOT}/src/audio/ec_index_calib_sprt.cpp
    ${LIGHT_AI_ROOT}/src/vision/vision_latent_sdr.cpp
    ${LIGHT_AI_ROOT}/src/vision/vision_foa_loop.cpp
    ${LIGHT_AI_ROOT}/src/vision/vision_microbench.cpp
    ${LIGHT_AI_ROOT}/src/speech/sqlite_wal_store.cpp
    ${LIGHT_AI_ROOT}/src/speech/emmc_backup.cpp
    ${LIGHT_AI_ROOT}/src/speech/voice_backup_worker.cpp
    ${LIGHT_AI_ROOT}/src/app/bio_runtime_stage.cpp
    ${LIGHT_AI_ROOT}/src/app/ps01_dg_ca3_bench.cpp
    ${LIGHT_AI_ROOT}/src/app/modular_cortex_runtime.cpp
    ${LIGHT_AI_ROOT}/src/app/bion_checkpoint_worker.cpp
    ${LIGHT_AI_ROOT}/src/app/memory_index_bridge.cpp
    ${LIGHT_AI_ROOT}/src/platform/audit_file_sink.cpp
    ${LIGHT_AI_ROOT}/src/core/thermal_policy.cpp
    ${LIGHT_AI_ROOT}/src/core/rtsp_jitter_pacer.cpp
    ${LIGHT_AI_ROOT}/src/core/http_url.cpp
    ${LIGHT_AI_ROOT}/src/core/http_head.cpp
    ${LIGHT_AI_ROOT}/src/core/multipart_reader.cpp
    ${LIGHT_AI_ROOT}/src/core/yolo_decoder.cpp
    ${LIGHT_AI_ROOT}/src/core/associator.cpp
    ${LIGHT_AI_ROOT}/src/core/auto_orient.cpp
    ${LIGHT_AI_ROOT}/src/core/trail_window.cpp
    ${LIGHT_AI_ROOT}/src/platform/buffered_socket.cpp
    ${LIGHT_AI_ROOT}/src/source/mjpeg_slot_pool.cpp
    ${LIGHT_AI_ROOT}/src/source/net_mjpeg_source.cpp
    ${LIGHT_AI_ROOT}/src/render/box_smoother.cpp
    ${LIGHT_AI_ROOT}/src/core/tracker.cpp
    ${LIGHT_AI_ROOT}/src/render/box_mapper.cpp
    ${LIGHT_AI_ROOT}/src/config/cli.cpp
    ${LIGHT_AI_ROOT}/src/config/option_registry.cpp
    ${LIGHT_AI_ROOT}/src/config/config_file.cpp
    ${LIGHT_AI_ROOT}/src/sys/process_env.cpp
    ${LIGHT_AI_ROOT}/src/sys/signal_waiter.cpp
    ${LIGHT_AI_ROOT}/src/sys/cpu_affinity.cpp
    ${LIGHT_AI_ROOT}/src/sys/rpath_verify.cpp
    ${LIGHT_AI_ROOT}/src/sys/meminfo_preflight.cpp
    ${LIGHT_AI_ROOT}/src/sys/thermal_sysfs.cpp
    ${LIGHT_AI_ROOT}/src/sys/core_ipc_shm.cpp
    ${LIGHT_AI_ROOT}/src/sys/guard_shm_reader.cpp
    ${LIGHT_AI_ROOT}/src/sys/bio_rate_monitor.cpp
    ${LIGHT_AI_ROOT}/src/audio/curiosity_client.cpp
    ${LIGHT_AI_ROOT}/src/core/timings.cpp
    ${LIGHT_AI_ROOT}/src/app/console_reporter.cpp
    ${LIGHT_AI_ROOT}/src/npu/cal_dumper.cpp
    ${LIGHT_AI_ROOT}/src/platform/tcp_pull_server.cpp
    ${LIGHT_AI_ROOT}/src/platform/tcp_send.cpp
    ${LIGHT_AI_ROOT}/externals/inih/ini.c
    ${LIGHT_AI_ROOT}/modules/telemetry/telemetry_config.cpp
    ${LIGHT_AI_ROOT}/modules/telemetry/shm_reader.cpp
    ${LIGHT_AI_ROOT}/modules/telemetry/telemetry_json.cpp
    ${LIGHT_AI_ROOT}/modules/telemetry/http_server.cpp
    test_learnability_probe.cpp
    test_speech_00a_probe.cpp
    test_aurora_guard.cpp
    ${LIGHT_AI_ROOT}/modules/guard/guard_limits.cpp
    ${LIGHT_AI_ROOT}/modules/guard/guard_protocol.cpp
    ${LIGHT_AI_ROOT}/modules/guard/guard_rules.cpp
    test_aurora_guard_sensors.cpp
    ${LIGHT_AI_ROOT}/modules/guard/guard_sensors.cpp
    test_guard_main.cpp
    ${LIGHT_AI_ROOT}/modules/guard/guard_incident.cpp
    ${LIGHT_AI_ROOT}/modules/guard/guard_link_socket.cpp
    ${LIGHT_AI_ROOT}/modules/guard/guard_daemon.cpp
    test_curiosity.cpp
    ${LIGHT_AI_ROOT}/src/core/ssrf_ip_check.cpp
    ${LIGHT_AI_ROOT}/modules/curiosity/allowlist_config.cpp
    ${LIGHT_AI_ROOT}/modules/curiosity/html_sanitizer.cpp
    ${LIGHT_AI_ROOT}/modules/curiosity/curiosity_policy.cpp
    ${LIGHT_AI_ROOT}/modules/curiosity/curiosity_ipc.cpp
    ${LIGHT_AI_ROOT}/modules/curiosity/curiosity_https_fetch.cpp
)
# Same inih switch as the main target: the config-file handler relies on it.
target_compile_definitions(light_ai_tests PRIVATE
    LIGHT_AI_SQL_DIR="${LIGHT_AI_ROOT}/config/sql" INI_CALL_HANDLER_ON_NEW_SECTION=1)
# The fixtures (tests/data/, see its README): read at run time from the source tree.
target_compile_definitions(light_ai_tests PRIVATE LIGHT_AI_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")

target_include_directories(light_ai_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${LIGHT_AI_ROOT}/include
    ${LIGHT_AI_ROOT}/externals/inih
    ${LIGHT_AI_ROOT}/modules/telemetry
    ${LIGHT_AI_ROOT}/modules/curiosity
    ${LIGHT_AI_ROOT}/modules/guard
    ${LIGHT_AI_ROOT}/tools
)

# -O2 after the -O3 of Release (the last -O wins): the ~100 TUs of the plain test binary build faster. light_ai itself
# stays at -O3 (the root CMakeLists.txt).
target_compile_options(light_ai_tests PRIVATE -Wall -Wextra -O2 -fno-fast-math -ffp-contract=off -fno-math-errno)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    target_compile_options(light_ai_tests PRIVATE -march=armv8.2-a+dotprod+fp16+crc+rcpc+crypto)
endif()

find_package(Threads REQUIRED)
target_link_libraries(light_ai_tests PRIVATE light_ai::biocore_cpu Threads::Threads anl rt ${CMAKE_DL_LIBS})  # anl: BufferedSocket's getaddrinfo_a

# Threaded suites under ThreadSanitizer (the SourceChannel hand-over, the
# SourceProber thread against a detaching frame thread): a data
# race fails the run. Separate binary: TSan slows everything ~5-15x and must
# not mix with the plain build. Built and run by scripts/test.sh unless SKIP_TSAN=1.
add_executable(light_ai_tests_tsan EXCLUDE_FROM_ALL
    tsan_main.cpp
    test_source_threads.cpp
    test_source_prober.cpp
    test_preview_ring.cpp
    test_packet_queue.cpp
    test_session_gate.cpp
    test_pi_mutex.cpp
    test_async_log_sink.cpp
    test_infer_slot_threads.cpp
    test_stream_output_threads.cpp
    test_tcp_pull_threads.cpp
    test_rtsp_jitter_threads.cpp
    test_ipc_mpmc_tsan.cpp
    test_bio_engine_threads.cpp
    test_audio_ring_vad.cpp
    test_voice_sink_vocos_aec.cpp
    test_voice_aec_barge_in.cpp
    test_voice_aec_continuous_sync.cpp
    test_voice_scenarios_probe.cpp
    test_companion_s2s.cpp
    test_vision_latent_sdr.cpp
    test_vocos_contract.cpp
    test_fast_predictor_w8_01.cpp
    test_voice_backup_worker.cpp
    test_bio_runtime_stage.cpp
    test_bion_checkpoint_worker.cpp
    test_ewc_sleep_guard.cpp
    test_schema_consolidation_gate.cpp
    test_bio_freeze_guards.cpp
    ${LIGHT_AI_ROOT}/src/core/crc32c.cpp
    ${LIGHT_AI_ROOT}/src/core/bion_format.cpp
    ${LIGHT_AI_ROOT}/src/core/bion_format_v16.cpp
    ${LIGHT_AI_ROOT}/src/core/bion_sidecar.cpp
    ${LIGHT_AI_ROOT}/src/core/audit_log.cpp
    ${LIGHT_AI_ROOT}/src/audio/vad_trigger.cpp
    ${LIGHT_AI_ROOT}/src/audio/alsa_capture.cpp
    ${LIGHT_AI_ROOT}/src/audio/resampler_24k.cpp
    ${LIGHT_AI_ROOT}/src/audio/vocos_contract.cpp
    ${LIGHT_AI_ROOT}/src/audio/vocos_istft.cpp
    ${LIGHT_AI_ROOT}/src/audio/speex_aec.cpp
    ${LIGHT_AI_ROOT}/src/audio/alsa_playback.cpp
    ${LIGHT_AI_ROOT}/src/audio/companion_s2s_wire.cpp
    ${LIGHT_AI_ROOT}/src/audio/companion_s2s_jitter.cpp
    ${LIGHT_AI_ROOT}/src/audio/companion_s2s_arbiter.cpp
    ${LIGHT_AI_ROOT}/src/audio/mel_frontend.cpp
    ${LIGHT_AI_ROOT}/src/audio/voice_daemon_helpers.cpp
    ${LIGHT_AI_ROOT}/src/audio/voice_latent_bank.cpp
    ${LIGHT_AI_ROOT}/src/audio/voice_npu_stage.cpp
    ${LIGHT_AI_ROOT}/src/audio/fast_predictor_ipc.cpp
    ${LIGHT_AI_ROOT}/src/audio/fast_predictor_head.cpp
    ${LIGHT_AI_ROOT}/src/audio/voice_sdr_encoder.cpp
    ${LIGHT_AI_ROOT}/src/speech/sqlite_wal_store.cpp
    ${LIGHT_AI_ROOT}/src/speech/emmc_backup.cpp
    ${LIGHT_AI_ROOT}/src/speech/voice_backup_worker.cpp
    ${LIGHT_AI_ROOT}/src/app/bio_runtime_stage.cpp
    ${LIGHT_AI_ROOT}/src/app/modular_cortex_runtime.cpp
    ${LIGHT_AI_ROOT}/src/app/bion_checkpoint_worker.cpp
    ${LIGHT_AI_ROOT}/src/app/memory_index_bridge.cpp
    ${LIGHT_AI_ROOT}/src/core/thermal_policy.cpp
    ${LIGHT_AI_ROOT}/src/sys/core_ipc_shm.cpp
    ${LIGHT_AI_ROOT}/src/sys/guard_shm_reader.cpp
    ${LIGHT_AI_ROOT}/src/sys/bio_rate_monitor.cpp
    ${LIGHT_AI_ROOT}/src/sys/meminfo_preflight.cpp
    ${LIGHT_AI_ROOT}/src/audio/curiosity_client.cpp
    ${LIGHT_AI_ROOT}/modules/telemetry/shm_reader.cpp
    ${LIGHT_AI_ROOT}/modules/telemetry/telemetry_json.cpp
    ${LIGHT_AI_ROOT}/src/vision/vision_latent_sdr.cpp
    ${LIGHT_AI_ROOT}/src/vision/vision_foa_loop.cpp
    ${LIGHT_AI_ROOT}/src/core/rtsp_jitter_pacer.cpp
    ${LIGHT_AI_ROOT}/src/core/geometry.cpp
    ${LIGHT_AI_ROOT}/src/core/status.cpp
    ${LIGHT_AI_ROOT}/src/app/console_reporter.cpp
    ${LIGHT_AI_ROOT}/src/sys/cpu_affinity.cpp
    ${LIGHT_AI_ROOT}/src/platform/tcp_pull_server.cpp
    ${LIGHT_AI_ROOT}/src/platform/tcp_send.cpp
)
target_include_directories(light_ai_tests_tsan PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${LIGHT_AI_ROOT}/include
    ${LIGHT_AI_ROOT}/modules/telemetry
    ${LIGHT_AI_ROOT}/tools
)
target_compile_options(light_ai_tests_tsan PRIVATE -Wall -Wextra -fsanitize=thread -O1 -g)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    target_compile_options(light_ai_tests_tsan PRIVATE -march=armv8.2-a+dotprod+fp16+crc+rcpc+crypto)
endif()
target_link_options(light_ai_tests_tsan PRIVATE -fsanitize=thread)
target_link_libraries(light_ai_tests_tsan PRIVATE Threads::Threads rt ${CMAKE_DL_LIBS})
# BioEngine threads suite: the biocore sources are compiled into the TSan binary itself (instrumented), with the
# CPU flavour (BIOCORE_ENABLE_OPENCL=0) and the project FP flags; never linked against light_ai::biocore_cpu.
foreach(_bio_src aosoa16_layout hines_cn_sg curator_voice cpu_neon_fp64_backend bion_ab_writer
        bion_sidecar_store bio_backend da_stdp_math basal_ganglia grn68 bio_engine sleep_replay_planner
        retina_y8 retina_temporal_diff adex_tier1_backend adex_tier1_soa adex_tier1_event_qos
        hybrid_bridge gen0_seed modular_cortex_scale area_registry sparse_elig_table ec_gini_allocator
        ec_split_and_frozen_gate ewc_sleep_guard schema_consolidation_gate)
    target_sources(light_ai_tests_tsan PRIVATE ${LIGHT_AI_ROOT}/externals/biocore/src/${_bio_src}.cpp)
endforeach()
target_include_directories(light_ai_tests_tsan PRIVATE ${LIGHT_AI_ROOT}/externals/biocore/include)
target_compile_definitions(light_ai_tests_tsan PRIVATE BIOCORE_ENABLE_OPENCL=0 BIOCORE_HAS_UPSTREAM_HEADERS=0 LIGHT_AI_SQL_DIR="${LIGHT_AI_ROOT}/config/sql")
target_compile_options(light_ai_tests_tsan PRIVATE ${LIGHT_AI_FP_FLAGS})

enable_testing()
add_test(NAME light_ai_tests COMMAND light_ai_tests)
