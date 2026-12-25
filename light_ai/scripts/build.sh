#!/bin/bash
set -e

# Canonical physical path to the project root — symlinks resolved
PROJ_ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd -P)"
BUILD_DIR="$PROJ_ROOT/build"

# Pin the working directory to its physical path: CMake inherits the
# path spelling from cwd, and without this SSH and VS Code would see
# different paths in "Build files have been written to"
cd "$PROJ_ROOT"

echo "PROJ_ROOT=$PROJ_ROOT"
echo "BUILD_DIR=$BUILD_DIR"
# The build tree, the test builds, the tidy logs and cache all live under build/: warn when it is on the eMMC
# shellcheck source=storage_guard.sh
. "$PROJ_ROOT/scripts/storage_guard.sh"
storage_guard build "$BUILD_DIR"

# BUILD_ON_A76=auto (default) | 1 | 0, resolved by a76_env.sh. With 1 (only with light_ai stopped) every compile and
# clang-tidy run takes one of the A76 cores 4-7 (scripts/a76_slot.sh), 4 jobs at most (3.8 GB RAM). Exported
# resolved (1 or 0): test.sh and tidy_run.sh follow it. An empty LAUNCH is passed to cmake anyway: it clears the
# value cached by an earlier BUILD_ON_A76=1 run.
# shellcheck source=a76_env.sh
. "$PROJ_ROOT/scripts/a76_env.sh"
a76_resolve build "$PROJ_ROOT/scripts/a76_slot.sh" || exit $?
if [ "$BUILD_ON_A76" = "1" ]; then
    JOBS=4
else
    JOBS="$(nproc)"
fi
echo "BUILD_ON_A76=$BUILD_ON_A76 (-j$JOBS)"

# Pin the libav* checks to the self-built ffmpeg (same pin as CMakeLists):
# PKG_CONFIG_PATH prepends -- distro .pc files stay visible for
# MPP/RGA/EGL, self-built libav* win by search order. PKG_CONFIG_LIBDIR
# (LIBDIR-replace) would hide rockchip_mpp.pc from this loop.
DEPS_DIR="${LIGHT_AI_DEPS_DIR:-/opt/light_ai/deps}"
if [ -f "$DEPS_DIR/lib/pkgconfig/libavformat.pc" ]; then
    export PKG_CONFIG_PATH="$DEPS_DIR/lib/pkgconfig:/usr/local/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
elif [ -f /usr/local/lib/pkgconfig/libavformat.pc ]; then
    export PKG_CONFIG_PATH="/usr/local/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
fi

echo "==> Prebuild checks:"
[ -n "$RKNN_ROOT" ] && echo "  RKNN_ROOT=$RKNN_ROOT (explicit override)"
for m in rockchip_mpp librga libavformat libavcodec libavutil egl glesv2; do
    v=$(pkg-config --modversion $m 2>/dev/null)
    p=$(pkg-config --variable=pcfiledir $m 2>/dev/null)
    if [ -n "$v" ]; then echo "  $m: $v (${p:-?})"; else echo "  $m: NOT FOUND"; fi
done

echo "==> CMake + build:"
# BUILD_TYPE=RelWithDebInfo scripts/build.sh  -- for gdb sessions
BUILD_TYPE="${BUILD_TYPE:-Release}"
CMAKE_EXTRA_ARGS=(-DLIGHT_AI_DEPS_DIR="$DEPS_DIR")
[ -n "${RKNN_ROOT:-}" ] && CMAKE_EXTRA_ARGS+=(-DRKNN_ROOT="$RKNN_ROOT")
[ -n "${OCL_HEADERS_ROOT:-}" ] && CMAKE_EXTRA_ARGS+=(-DOCL_HEADERS_ROOT="$OCL_HEADERS_ROOT")
[ -n "${BIOCORE_UPSTREAM_DIR:-}" ] && CMAKE_EXTRA_ARGS+=(-DBIOCORE_UPSTREAM_DIR="$BIOCORE_UPSTREAM_DIR")
cmake -S "$PROJ_ROOT" -B "$BUILD_DIR" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
      -DCMAKE_RULE_LAUNCH_COMPILE="$LAUNCH" "${CMAKE_EXTRA_ARGS[@]}"
cmake --build "$BUILD_DIR" -j"$JOBS"

# The ts_fanout relay (modules/ts_fanout, its own Makefile): built into build/, the module directory stays clean.
echo "==> modules/ts_fanout:"
${LAUNCH:+"$LAUNCH"} make -C "$PROJ_ROOT/modules/ts_fanout" OUT_DIR="$BUILD_DIR/ts_fanout"

# The installed relay is a copy made by hand (build.sh never installs it): tell when it differs from this build.
# A report only: nothing here fails the build.
FANOUT_BUILT="$BUILD_DIR/ts_fanout/light-ai-fanout"
FANOUT_INSTALLED=/usr/local/bin/light-ai-fanout
if [ -f "$FANOUT_BUILT" ] && [ -e "$FANOUT_INSTALLED" ]; then
    if [ ! -r "$FANOUT_INSTALLED" ]; then
        echo "  WARNING: cannot read $FANOUT_INSTALLED: its SHA-256 is not checked"
    elif built_sha=$(sha256sum "$FANOUT_BUILT" 2>/dev/null) && inst_sha=$(sha256sum "$FANOUT_INSTALLED" 2>/dev/null); then
        if [ "${built_sha%% *}" = "${inst_sha%% *}" ]; then
            echo "  $FANOUT_INSTALLED: up to date (SHA-256 of this build)"
        else
            echo "  WARNING: $FANOUT_INSTALLED differs from this build (SHA-256). To install this build, from light_ai/:"
            echo "    sudo install -m 755 build/ts_fanout/light-ai-fanout $FANOUT_INSTALLED"
        fi
    else
        echo "  WARNING: sha256sum failed: $FANOUT_INSTALLED is not checked"
    fi
fi

TEST_GATE_LOG="$BUILD_DIR/test_gate.log"
if [ "${SKIP_TESTS:-0}" != "1" ]; then
    echo "==> unit tests gate (SKIP_TESTS=1 to skip):"
    ( set -o pipefail; bash "$PROJ_ROOT/scripts/test.sh" 2>&1 | tee "$TEST_GATE_LOG" ) || {
        echo "unit tests FAILED -- build rejected"
        exit 1
    }
fi

if [ "${SKIP_TIDY:-0}" != "1" ]; then
    echo "==> clang-tidy gate (SKIP_TIDY=1 to skip):"
    # always every TU: a TIDY_FILES left in the environment (a subset run, #93) must not narrow the gate
    env -u TIDY_FILES bash "$PROJ_ROOT/scripts/tidy_run.sh" 600 || {
        echo "tidy gate FAILED -- build rejected"
        exit 1
    }
fi

if [ "${SKIP_TESTS:-0}" != "1" ] && [ -f "$TEST_GATE_LOG" ]; then
    echo "==> unit tests / TSan summary:"
    grep -E 'passed|tsan:' "$TEST_GATE_LOG" || true
fi
