# SPDX-License-Identifier: MIT
# Negative probe of the ODR guard of externals/biocore. tests/CMakeLists.txt configures the first three on every run:
#   PROBE=control          one flavour only: must configure
#   PROBE=direct           biocore + biocore_cpu in one link line: CMake must fail
#   PROBE=via_public_lib   one flavour comes through a PUBLIC static library: CMake must fail
# By hand, it has to compile both libraries:
#   PROBE=via_private_lib  one flavour comes through a PRIVATE static library (link-only, unseen by CMake): configures, and
#                          the link must fail with "multiple definition of ...one_flavour_per_binary" (biocore/flavour.hpp)
cmake_minimum_required(VERSION 3.16)
project(biocore_odr_probe LANGUAGES CXX)

set(BIOCORE_BUILD_OPENCL_TARGET ON)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../externals/biocore biocore)

set(_core ${LIGHT_AI_CORE_INCLUDE_DIR}/../src/core)
add_executable(probe probe_main.cpp ${_core}/status.cpp ${_core}/bion_format.cpp ${_core}/bion_format_v16.cpp ${_core}/crc32c.cpp)
target_link_libraries(probe PRIVATE light_ai::biocore_cpu)

if(PROBE STREQUAL "direct")
    target_link_libraries(probe PRIVATE light_ai::biocore)
endif()
if(PROBE STREQUAL "via_public_lib" OR PROBE STREQUAL "via_private_lib")
    set(_scope PRIVATE)
    if(PROBE STREQUAL "via_public_lib")
        set(_scope PUBLIC)
    endif()
    add_library(middle STATIC probe_middle.cpp)
    target_link_libraries(middle ${_scope} light_ai::biocore)
    target_link_libraries(probe PRIVATE middle)
    target_compile_definitions(probe PRIVATE PROBE_MIDDLE=1)
endif()
