# SPDX-License-Identifier: MIT
# externals/biocore/CMakeLists.txt
# Two-contour self-contained BioCore subproject (Master Plan v3.0 s1.4):
#   - Contour A (first-party MIT): include/biocore/*.hpp + src/*.cpp, strict LIGHT_AI_WARN_FLAGS (-Werror),
#     deterministic LIGHT_AI_FP_FLAGS (-fno-fast-math -ffp-contract=off -fno-math-errno), non-SYSTEM PUBLIC include.
#   - Contour B (optional third-party upstream NC/R&D): resolved via BIOCORE_UPSTREAM_DIR or
#     third_party/bioneuroncore/ if present; headers only as PRIVATE SYSTEM includes (no upstream TU is compiled in
#     Stage 1), never committed to public MIT git.
# Exports:
#   - light_ai::biocore_cpu (PUBLIC BIOCORE_ENABLE_OPENCL=0, zero libmali/OpenCL deps)
#   - light_ai::biocore     (PUBLIC BIOCORE_ENABLE_OPENCL=1, when BIOCORE_BUILD_OPENCL_TARGET=ON)
# RULE: Never link both light_ai::biocore and light_ai::biocore_cpu into the same binary (ODR mismatch).

cmake_minimum_required(VERSION 3.16)
project(light_ai_biocore LANGUAGES CXX)

option(BIOCORE_BUILD_OPENCL_TARGET "Build light_ai::biocore target with BIOCORE_ENABLE_OPENCL=1" ON)
option(BIOCORE_LINK_OPENCL_ICD "Require and link OpenCL ICD library for light_ai::biocore" ON)

if(NOT DEFINED LIGHT_AI_CORE_INCLUDE_DIR OR LIGHT_AI_CORE_INCLUDE_DIR STREQUAL "")
    set(LIGHT_AI_CORE_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../include" CACHE PATH "light_ai include/ directory")
endif()

if(NOT DEFINED LIGHT_AI_FP_FLAGS)
    set(LIGHT_AI_FP_FLAGS -fno-fast-math -ffp-contract=off -fno-math-errno)
endif()

if(NOT DEFINED LIGHT_AI_WARN_FLAGS)
    set(LIGHT_AI_WARN_FLAGS -Wall -Wextra -Wpedantic -Werror)
endif()

# Optional Contour B upstream discovery (zero hardcoded host paths; skipped cleanly when absent)
set(_biocore_upstream_root "")
if(DEFINED BIOCORE_UPSTREAM_DIR AND NOT BIOCORE_UPSTREAM_DIR STREQUAL "" AND IS_DIRECTORY "${BIOCORE_UPSTREAM_DIR}/include")
    set(_biocore_upstream_root "${BIOCORE_UPSTREAM_DIR}")
elseif(IS_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bioneuroncore/include")
    set(_biocore_upstream_root "${CMAKE_CURRENT_SOURCE_DIR}/third_party/bioneuroncore")
endif()

if(NOT _biocore_upstream_root STREQUAL "")
    message(STATUS "BioCore upstream reference dir detected (PRIVATE SYSTEM): ${_biocore_upstream_root}")
endif()

set(BIOCORE_MIT_SOURCES
    src/aosoa16_layout.cpp
    src/hines_cn_sg.cpp
    src/curator_voice.cpp
    src/cpu_neon_fp64_backend.cpp
    src/bion_ab_writer.cpp
    src/bion_sidecar_store.cpp
    src/bio_backend.cpp
    src/da_stdp_math.cpp
    src/basal_ganglia.cpp
    src/grn68.cpp
    src/bio_engine.cpp
    src/sleep_replay_planner.cpp
    src/retina_y8.cpp
    src/retina_temporal_diff.cpp
    src/adex_tier1_backend.cpp
    src/adex_tier1_soa.cpp
    src/adex_tier1_event_qos.cpp
    src/hybrid_bridge.cpp
    src/gen0_seed.cpp
    src/modular_cortex_scale.cpp
    src/area_registry.cpp
    src/ec_split_and_frozen_gate.cpp
    src/sparse_elig_table.cpp
    src/ec_gini_allocator.cpp
    src/ewc_sleep_guard.cpp
    src/schema_consolidation_gate.cpp
    src/sts_atl_vlpfc_wire.cpp
)

# PosixMutex (include/platform/posix_mutex.hpp) in BioEngine uses pthread directly.
find_package(Threads REQUIRED)

function(biocore_configure_target tgt ocl_enabled)
    add_library(${tgt} STATIC ${BIOCORE_MIT_SOURCES})
    target_compile_features(${tgt} PUBLIC cxx_std_17)
    set_target_properties(${tgt} PROPERTIES CXX_EXTENSIONS OFF)

    # First-party MIT headers are exported as regular (non-SYSTEM) PUBLIC includes so clang-tidy/warnings apply.
    target_include_directories(${tgt} PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${LIGHT_AI_CORE_INCLUDE_DIR}"
    )

    if(NOT _biocore_upstream_root STREQUAL "")
        target_include_directories(${tgt} SYSTEM PRIVATE "${_biocore_upstream_root}/include")
        target_compile_definitions(${tgt} PRIVATE BIOCORE_HAS_UPSTREAM_HEADERS=1)
    else()
        target_compile_definitions(${tgt} PRIVATE BIOCORE_HAS_UPSTREAM_HEADERS=0)
    endif()

    target_compile_definitions(${tgt} PUBLIC BIOCORE_ENABLE_OPENCL=${ocl_enabled})
    # ODR guard: CMake fails at generate time if one link line gets both biocore and biocore_cpu (tests/biocore_odr_probe).
    # It does not see a flavour behind a PRIVATE static library: there the link itself fails (biocore/flavour.hpp).
    set_property(TARGET ${tgt} PROPERTY INTERFACE_BIOCORE_OCL_MODE "${ocl_enabled}")
    set_property(TARGET ${tgt} APPEND PROPERTY COMPATIBLE_INTERFACE_STRING BIOCORE_OCL_MODE)
    set(_biocore_cpu_flags "")
    if(DEFINED TARGET_CPU_FLAGS_LIST)
        set(_biocore_cpu_flags ${TARGET_CPU_FLAGS_LIST})
        if(_biocore_cpu_flags)
            list(FILTER _biocore_cpu_flags EXCLUDE REGEX "^-mtune=")
        endif()
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
            list(APPEND _biocore_cpu_flags -mtune=cortex-a76)
        endif()
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
        set(_biocore_cpu_flags -march=armv8.2-a+dotprod+fp16+crc+rcpc+crypto -mtune=cortex-a76)
    endif()
    target_compile_options(${tgt} PRIVATE
        ${_biocore_cpu_flags}
        ${LIGHT_AI_FP_FLAGS}
        ${LIGHT_AI_WARN_FLAGS}
    )
    target_link_libraries(${tgt} PUBLIC Threads::Threads)
endfunction()

biocore_configure_target(biocore_cpu 0)
add_library(light_ai::biocore_cpu ALIAS biocore_cpu)

if(BIOCORE_BUILD_OPENCL_TARGET)
    if(NOT DEFINED LIGHT_AI_OCL_INCLUDE_DIR OR LIGHT_AI_OCL_INCLUDE_DIR STREQUAL "")
        if(DEFINED OCL_HEADERS_ROOT AND NOT OCL_HEADERS_ROOT STREQUAL "")
            set(LIGHT_AI_OCL_INCLUDE_DIR "${OCL_HEADERS_ROOT}")
        else()
            set(LIGHT_AI_OCL_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../opencl_headers")
        endif()
    endif()
    biocore_configure_target(biocore 1)
    target_sources(biocore PRIVATE src/mali_ocl3_backend.cpp)
    target_include_directories(biocore SYSTEM PRIVATE "${LIGHT_AI_OCL_INCLUDE_DIR}")
    if(BIOCORE_LINK_OPENCL_ICD)
        find_library(OPENCL_ICD_LIBRARY
            NAMES OpenCL libOpenCL.so.1
            PATHS /usr/lib/aarch64-linux-gnu /usr/local/lib /usr/lib
        )
        if(NOT OPENCL_ICD_LIBRARY)
            message(FATAL_ERROR "libOpenCL.so.1 not found for light_ai::biocore (BIOCORE_LINK_OPENCL_ICD=ON).")
        endif()
        target_link_libraries(biocore PRIVATE "${OPENCL_ICD_LIBRARY}")
    endif()
    add_library(light_ai::biocore ALIAS biocore)
endif()
