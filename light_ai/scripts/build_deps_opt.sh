#!/bin/bash
# build_deps_opt.sh: build isolated LGPLv3 / MIT / Apache-2.0 / BSD-3 dependencies into /opt/light_ai/deps
# without modifying /usr/local or any user-owned source checkout.
# Usage:
#   ./scripts/build_deps_opt.sh --only ffmpeg-lgpl [--ffmpeg-src /path/to/ffmpeg-rockchip] [--prefix /opt/light_ai/deps]
# Env:
#   LIGHT_AI_DEPS_DIR   install prefix (default: /opt/light_ai/deps)
#   FFMPEG_ROCKCHIP_SRC source git repo for ffmpeg-rockchip (or pass --ffmpeg-src)
#   BUILD_JOBS          parallel make jobs (default: 4)
set -euo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd -P)"
PROJ_ROOT="$(cd "$HERE/.." && pwd -P)"
BUILD_ROOT="$PROJ_ROOT/build/deps-build"
PREFIX="${LIGHT_AI_DEPS_DIR:-/opt/light_ai/deps}"
ONLY=""
FFMPEG_SRC="${FFMPEG_ROCKCHIP_SRC:-}"
JOBS="${BUILD_JOBS:-4}"

usage() {
    echo "Usage: $0 [--only ffmpeg-lgpl] [--ffmpeg-src DIR] [--prefix DIR] [--jobs N]"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --only) [ $# -ge 2 ] || { echo "build_deps_opt: --only requires a value" >&2; exit 2; }; ONLY="$2"; shift 2 ;;
        --ffmpeg-src) [ $# -ge 2 ] || { echo "build_deps_opt: --ffmpeg-src requires a value" >&2; exit 2; }; FFMPEG_SRC="$2"; shift 2 ;;
        --prefix) [ $# -ge 2 ] || { echo "build_deps_opt: --prefix requires a value" >&2; exit 2; }; PREFIX="$2"; shift 2 ;;
        --jobs) [ $# -ge 2 ] || { echo "build_deps_opt: --jobs requires a value" >&2; exit 2; }; JOBS="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "build_deps_opt: unknown arg: $1" >&2; usage >&2; exit 2 ;;
    esac
done

# shellcheck source=storage_guard.sh
. "$HERE/storage_guard.sh"
mkdir -p "$BUILD_ROOT"
storage_guard build "$BUILD_ROOT"

if [ ! -w "$PREFIX" ]; then
    echo "build_deps_opt: prefix $PREFIX is not writable (create and chown it first)" >&2
    exit 1
fi

symlink_rockchip_libs() {
    mkdir -p "$PREFIX/lib" "$PREFIX/include"
    local mpp_lib="/usr/local/lib/librockchip_mpp.so.1"
    local rga_lib="/usr/local/lib/librga.so"
    if [ ! -e "$mpp_lib" ] || [ ! -e "$rga_lib" ]; then
        echo "build_deps_opt: FAIL -- vendor $mpp_lib or $rga_lib missing in /usr/local/lib" >&2
        exit 1
    fi
    ln -sfn "$mpp_lib" "$PREFIX/lib/librockchip_mpp.so.1"
    if [ -e /usr/local/lib/librockchip_mpp.so ]; then
        ln -sfn /usr/local/lib/librockchip_mpp.so "$PREFIX/lib/librockchip_mpp.so"
    fi
    ln -sfn "$rga_lib" "$PREFIX/lib/librga.so"
    if [ -e /usr/local/lib/librga.so.2 ]; then
        ln -sfn /usr/local/lib/librga.so.2 "$PREFIX/lib/librga.so.2"
    fi
    if [ -n "${RKNN_ROOT:-}" ] && [ -f "$RKNN_ROOT/include/rknn_api.h" ]; then
        ln -sfn "$RKNN_ROOT/include/rknn_api.h" "$PREFIX/include/rknn_api.h"
    fi
}

build_ffmpeg_lgpl() {
    if [ -z "$FFMPEG_SRC" ] || [ ! -d "$FFMPEG_SRC" ]; then
        echo "build_deps_opt: pass --ffmpeg-src <dir> or set FFMPEG_ROCKCHIP_SRC to ffmpeg-rockchip checkout" >&2
        exit 2
    fi
    local src_copy="$BUILD_ROOT/ffmpeg-lgpl-src"
    local obj_dir="$BUILD_ROOT/ffmpeg-lgpl-obj"
    rm -rf "$src_copy" "$obj_dir"
    mkdir -p "$src_copy" "$obj_dir"

    echo "==> Exporting clean ffmpeg-rockchip snapshot from $FFMPEG_SRC"
    local ff_rev="8.1-vendor"
    if [ -d "$FFMPEG_SRC/.git" ]; then
        ff_rev="$(git -C "$FFMPEG_SRC" rev-parse --short=10 HEAD 2>/dev/null || echo 8.1-vendor)"
        git -C "$FFMPEG_SRC" archive HEAD | tar -x -C "$src_copy"
    else
        cp -a "$FFMPEG_SRC/." "$src_copy/"
    fi
    printf '%s\n' "$ff_rev" > "$src_copy/VERSION"

    symlink_rockchip_libs

    echo "==> Configuring LGPLv3 ffmpeg-rockchip (prefix=$PREFIX, jobs=$JOBS)"
    (
        cd "$obj_dir"
        export PKG_CONFIG_PATH="/usr/local/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
        local cpu_flags="-march=armv8.2-a+dotprod+fp16+crypto -mtune=cortex-a76.cortex-a55"
        "$src_copy/configure" \
            --prefix="$PREFIX" \
            --arch=aarch64 \
            --enable-neon \
            --enable-asm \
            --enable-vfp \
            --enable-version3 \
            --enable-shared \
            --disable-static \
            --enable-pic \
            --enable-rkmpp \
            --enable-rkrga \
            --enable-libdrm \
            --disable-gpl \
            --disable-nonfree \
            --disable-doc \
            --disable-htmlpages \
            --disable-manpages \
            --disable-podpages \
            --disable-txtpages \
            --extra-version="rk3588-lgplv3" \
            --extra-cflags="$cpu_flags" \
            --extra-cxxflags="$cpu_flags" \
            --extra-ldflags="-Wl,--disable-new-dtags -Wl,-rpath,$PREFIX/lib"
        make -j"$JOBS"
        make install
    )

    echo "==> Verifying LGPLv3 build configuration"
    local conf
    conf="$("$PREFIX/bin/ffmpeg" -buildconf 2>&1)"
    if printf '%s\n' "$conf" | grep -Eq 'enable-gpl|enable-nonfree|enable-libx264|enable-libx265'; then
        echo "build_deps_opt: FAIL -- GPL or nonfree flag detected in $PREFIX/bin/ffmpeg" >&2
        exit 1
    fi
    echo "build_deps_opt: LGPLv3 ffmpeg-rockchip installed to $PREFIX (OK)"
}

case "${ONLY:-ffmpeg-lgpl}" in
    ffmpeg-lgpl)
        build_ffmpeg_lgpl
        ;;
    *)
        echo "build_deps_opt: unsupported --only target: $ONLY (Stage 1 supports: ffmpeg-lgpl)" >&2
        exit 2
        ;;
esac
