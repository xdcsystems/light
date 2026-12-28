#!/bin/bash
# test.sh: build and run the host-side unit tests (tests/, target light_ai_tests).
# Needs only cmake + a C++17 compiler: no MPP/RGA/RKNN/ffmpeg/EGL,
# so it runs on the board and on any PC.
# Usage: bash scripts/test.sh   (SKIP_TSAN=1: skip the ThreadSanitizer run of the threaded suites;
#                                BUILD_ON_A76=auto|1|0, default auto (scripts/a76_env.sh): 1 runs compiles and
#                                heavy single-threaded suites on A76 cores via scripts/a76_slot.sh)
# Build dir: build/tests (separate CMake project, the main build/ cache is untouched).
set -e

PROJ_ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd -P)"
TEST_BUILD_DIR="$PROJ_ROOT/build/tests"

# Compiles and heavy single-threaded CPU suites use A76 slots when BUILD_ON_A76=1.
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
    # Verified single-threaded CPU-heavy suites (0 threads/sleeps/SHM) spread across the 4 A76 slots.
    # All multi-threaded suites remain in the unpinned CFS run below.
    A76_SUITES=(
        biocore_ion_soak_2h
        biocore_soak_16n
        speech_00a_probe
        learnability_probe
        aurora_guard
    )
    A76_PIDS=()
    A76_LOGS=()
    cleanup_a76() {
        for p in "${A76_PIDS[@]}"; do
            if [ -n "$p" ]; then
                kill "$p" 2>/dev/null || true
                wait "$p" 2>/dev/null || true
            fi
        done
        A76_PIDS=()
        for lf in "${A76_LOGS[@]}"; do
            [ -n "$lf" ] && rm -f "$lf"
        done
        A76_LOGS=()
    }
    trap cleanup_a76 EXIT
    trap 'cleanup_a76; trap - EXIT; exit 130' INT
    trap 'cleanup_a76; trap - EXIT; exit 143' TERM

    EXCLUDE_ARGS=()
    for s in "${A76_SUITES[@]}"; do
        lf="$TEST_BUILD_DIR/a76_${s}.log"
        rm -f "$lf"
        "$LAUNCH" ./light_ai_tests "$s" > "$lf" 2>&1 &
        A76_PIDS+=("$!")
        A76_LOGS+=("$lf")
        EXCLUDE_ARGS+=("--exclude=$s")
    done

    rc_main=0
    ./light_ai_tests "${EXCLUDE_ARGS[@]}" || rc_main=$?
    if [ "$rc_main" -eq 2 ]; then
        cleanup_a76
        trap - EXIT INT TERM
        exit 2
    fi

    rc_any=$rc_main
    for i in "${!A76_PIDS[@]}"; do
        rc_w=0
        wait "${A76_PIDS[$i]}" || rc_w=$?
        A76_PIDS[$i]=""
        if [ "$rc_w" -ne 0 ]; then
            rc_any=1
        fi
    done
    for lf in "${A76_LOGS[@]}"; do
        cat "$lf"
        rm -f "$lf"
    done
    A76_LOGS=()
    trap - EXIT INT TERM
    if [ "$rc_any" -ne 0 ]; then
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
