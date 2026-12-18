#!/bin/bash
# test.sh: build and run the host-side unit tests (tests/, target light_ai_tests).
# Needs only cmake + a C++17 compiler: no MPP/RGA/RKNN/ffmpeg/EGL,
# so it runs on the board and on any PC.
# Usage: bash scripts/test.sh   (SKIP_TSAN=1: skip the ThreadSanitizer run of the threaded suites;
#                                BUILD_ON_A76=auto|1|0, default auto (scripts/a76_env.sh): 1 runs compiles and
#                                the two single-threaded BioCore soak suites on A76 cores via scripts/a76_slot.sh)
# Build dir: build/tests (separate CMake project, the main build/ cache is untouched).
set -e

PROJ_ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd -P)"
TEST_BUILD_DIR="$PROJ_ROOT/build/tests"

# Compiles and the two single-threaded BioCore soak suites use A76 slots when BUILD_ON_A76=1.
# All other light_ai_tests suites (including threaded ones) and light_ai_tests_tsan stay unpinned on
# CFS-balanced cores so multi-thread interleaving and TSan coverage are never collapsed onto one core.
# a76_resolve exports the resolved value: the compile launcher (a76_slot.sh) reads it from the environment
# shellcheck source=a76_env.sh
. "$PROJ_ROOT/scripts/a76_env.sh"
a76_resolve test "$PROJ_ROOT/scripts/a76_slot.sh" || exit $?
if [ "$BUILD_ON_A76" = "1" ]; then
    JOBS=4
else
    JOBS="$(nproc)"
fi

cmake -S "$PROJ_ROOT/tests" -B "$TEST_BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DCMAKE_RULE_LAUNCH_COMPILE="$LAUNCH" > /dev/null
cmake --build "$TEST_BUILD_DIR" --target light_ai_tests -j"$JOBS"

# The config tests write a temporary INI into the working directory.
cd "$TEST_BUILD_DIR"
if [ -n "$LAUNCH" ]; then
    soak_2h_log="$TEST_BUILD_DIR/soak_2h.log"
    soak_16n_log="$TEST_BUILD_DIR/soak_16n.log"
    rm -f "$soak_2h_log" "$soak_16n_log"
    pid_soak_2h=""
    pid_soak_16n=""
    cleanup_soaks() {
        if [ -n "$pid_soak_2h" ]; then
            kill "$pid_soak_2h" 2>/dev/null || true
            wait "$pid_soak_2h" 2>/dev/null || true
            pid_soak_2h=""
        fi
        if [ -n "$pid_soak_16n" ]; then
            kill "$pid_soak_16n" 2>/dev/null || true
            wait "$pid_soak_16n" 2>/dev/null || true
            pid_soak_16n=""
        fi
        rm -f "$soak_2h_log" "$soak_16n_log"
    }
    trap cleanup_soaks EXIT
    trap 'cleanup_soaks; trap - EXIT; exit 130' INT
    trap 'cleanup_soaks; trap - EXIT; exit 143' TERM
    "$LAUNCH" ./light_ai_tests biocore_ion_soak_2h > "$soak_2h_log" 2>&1 &
    pid_soak_2h=$!
    "$LAUNCH" ./light_ai_tests biocore_soak_16n > "$soak_16n_log" 2>&1 &
    pid_soak_16n=$!
    rc_main=0
    ./light_ai_tests --exclude=biocore_ion_soak_2h --exclude=biocore_soak_16n || rc_main=$?
    if [ "$rc_main" -eq 2 ]; then
        cleanup_soaks
        trap - EXIT INT TERM
        exit 2
    fi
    rc_16n=0
    wait "$pid_soak_16n" || rc_16n=$?
    pid_soak_16n=""
    rc_2h=0
    wait "$pid_soak_2h" || rc_2h=$?
    pid_soak_2h=""
    cat "$soak_16n_log" "$soak_2h_log"
    rm -f "$soak_16n_log" "$soak_2h_log"
    trap - EXIT INT TERM
    if [ "$rc_main" -ne 0 ] || [ "$rc_16n" -ne 0 ] || [ "$rc_2h" -ne 0 ]; then
        exit 1
    fi
else
    ./light_ai_tests
fi

# Threaded suites under ThreadSanitizer: a data race exits non-zero (set -e fails the gate).
if [ "${SKIP_TSAN:-0}" != "1" ]; then
    tsan_t0=$(date +%s)
    cmake --build "$TEST_BUILD_DIR" --target light_ai_tests_tsan -j"$JOBS"
    ./light_ai_tests_tsan
    echo "tsan: build + run $(( $(date +%s) - tsan_t0 )) s"
else
    echo "tsan: skipped (SKIP_TSAN=1)"
fi
