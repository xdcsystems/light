#!/bin/bash
# SPDX-License-Identifier: MIT
# build_deps_opt.sh: build isolated LGPLv3 / MIT / Apache-2.0 / BSD-3 dependencies into /opt/light_ai/deps
# without modifying /usr/local, /etc/ssl, or any user-owned source checkout.
# Usage:
#   ./scripts/build_deps_opt.sh --only ffmpeg-lgpl [--ffmpeg-src DIR] [--prefix DIR] [--jobs N]
#   ./scripts/build_deps_opt.sh --only openssl3 --openssl-src DIR_OR_TARBALL [--openssl-sha256 HEX]
#       [--prefix DIR] [--jobs N] [--print-configure]
# Env:
#   LIGHT_AI_DEPS_DIR   install prefix (default: /opt/light_ai/deps)
#   FFMPEG_ROCKCHIP_SRC source git repo for ffmpeg-rockchip (or pass --ffmpeg-src)
#   OPENSSL3_SRC        source dir or tarball for OpenSSL 3.5 LTS (or pass --openssl-src)
#   OPENSSL3_SHA256     optional expected SHA-256 hex digest for OpenSSL tarball
#   BUILD_JOBS          parallel make jobs (default: 4)
set -euo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd -P)"
PROJ_ROOT="$(cd "$HERE/.." && pwd -P)"
BUILD_ROOT="$PROJ_ROOT/build/deps-build"
PREFIX="${LIGHT_AI_DEPS_DIR:-/opt/light_ai/deps}"
ONLY=""
FFMPEG_SRC="${FFMPEG_ROCKCHIP_SRC:-}"
OPENSSL_SRC="${OPENSSL3_SRC:-}"
OPENSSL_SHA256="${OPENSSL3_SHA256:-}"
JOBS="${BUILD_JOBS:-4}"
PRINT_CONFIGURE=0

usage() {
    cat <<EOF
Usage: $0 [--only ffmpeg-lgpl|openssl3] [--ffmpeg-src DIR] [--openssl-src DIR_OR_TARBALL]
          [--openssl-sha256 HEX] [--prefix DIR] [--jobs N] [--print-configure]
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --only)
            [ $# -ge 2 ] || { echo "build_deps_opt: --only requires a value" >&2; exit 2; }
            ONLY="$2"; shift 2
            ;;
        --ffmpeg-src)
            [ $# -ge 2 ] || { echo "build_deps_opt: --ffmpeg-src requires a value" >&2; exit 2; }
            FFMPEG_SRC="$2"; shift 2
            ;;
        --openssl-src)
            [ $# -ge 2 ] || { echo "build_deps_opt: --openssl-src requires a value" >&2; exit 2; }
            OPENSSL_SRC="$2"; shift 2
            ;;
        --openssl-sha256)
            [ $# -ge 2 ] || { echo "build_deps_opt: --openssl-sha256 requires a value" >&2; exit 2; }
            OPENSSL_SHA256="$2"; shift 2
            ;;
        --prefix)
            [ $# -ge 2 ] || { echo "build_deps_opt: --prefix requires a value" >&2; exit 2; }
            PREFIX="$2"; shift 2
            ;;
        --jobs)
            [ $# -ge 2 ] || { echo "build_deps_opt: --jobs requires a value" >&2; exit 2; }
            JOBS="$2"; shift 2
            ;;
        --print-configure)
            PRINT_CONFIGURE=1; shift
            ;;
        -h|--help)
            usage; exit 0
            ;;
        *)
            echo "build_deps_opt: unknown arg: $1" >&2; usage >&2; exit 2
            ;;
    esac
done

TARGET="${ONLY:-ffmpeg-lgpl}"
case "$TARGET" in
    ffmpeg-lgpl|openssl3) ;;
    *)
        echo "build_deps_opt: unsupported --only target: $TARGET (supported: ffmpeg-lgpl, openssl3)" >&2
        exit 2
        ;;
esac

if ! [[ "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "build_deps_opt: invalid --jobs value: $JOBS (expected positive integer)" >&2
    exit 2
fi

ensure_build_env() {
    # shellcheck source=storage_guard.sh
    . "$HERE/storage_guard.sh"
    mkdir -p "$BUILD_ROOT"
    storage_guard build "$BUILD_ROOT"
    if [ ! -w "$PREFIX" ]; then
        echo "build_deps_opt: prefix $PREFIX is not writable (create and chown it first)" >&2
        exit 1
    fi
}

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
    local cpu_flags="-march=armv8.2-a+dotprod+fp16+crypto -mtune=cortex-a76.cortex-a55"
    local cfg_args=(
        --prefix="$PREFIX"
        --arch=aarch64
        --enable-neon
        --enable-asm
        --enable-vfp
        --enable-version3
        --enable-shared
        --disable-static
        --enable-pic
        --enable-rkmpp
        --enable-rkrga
        --enable-libdrm
        --disable-gpl
        --disable-nonfree
        --disable-doc
        --disable-htmlpages
        --disable-manpages
        --disable-podpages
        --disable-txtpages
        --extra-version=rk3588-lgplv3
        --extra-cflags="$cpu_flags"
        --extra-cxxflags="$cpu_flags"
        --extra-ldflags="-Wl,--disable-new-dtags -Wl,-rpath,$PREFIX/lib"
    )
    if [ "$PRINT_CONFIGURE" = "1" ]; then
        printf '%s\n' "configure ${cfg_args[*]}"
        return 0
    fi

    ensure_build_env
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
        "$src_copy/configure" "${cfg_args[@]}"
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

verify_openssl3_install() {
    local ssl_so="$PREFIX/lib/libssl.so.3"
    local crypto_so="$PREFIX/lib/libcrypto.so.3"
    if [ ! -f "$ssl_so" ] || [ ! -f "$crypto_so" ]; then
        echo "build_deps_opt: FAIL -- missing $ssl_so or $crypto_so after install_sw" >&2
        exit 1
    fi
    if [ -e "$PREFIX/lib/libssl.a" ] || [ -e "$PREFIX/lib/libcrypto.a" ]; then
        echo "build_deps_opt: FAIL -- static OpenSSL archives must not remain in $PREFIX/lib" >&2
        exit 1
    fi
    local lib dyn
    for lib in "$ssl_so" "$crypto_so"; do
        dyn="$(readelf -d "$lib" 2>/dev/null || true)"
        if printf '%s\n' "$dyn" | grep -q '(RUNPATH)'; then
            echo "build_deps_opt: FAIL -- $lib has DT_RUNPATH instead of strict DT_RPATH" >&2
            exit 1
        fi
        if ! printf '%s\n' "$dyn" | grep -F '(RPATH)' | grep -Fq "[$PREFIX/lib]"; then
            echo "build_deps_opt: FAIL -- $lib DT_RPATH is not strictly [$PREFIX/lib]" >&2
            exit 1
        fi
        if readelf -lW "$lib" 2>/dev/null | grep -E 'GNU_STACK.*RWE' >/dev/null; then
            echo "build_deps_opt: FAIL -- $lib requests executable stack (incompatible with MDWE)" >&2
            exit 1
        fi
    done
    local ldd_out
    ldd_out="$(ldd "$ssl_so" 2>/dev/null || true)"
    if ! printf '%s\n' "$ldd_out" | grep -Fq "libcrypto.so.3 => $PREFIX/lib/libcrypto.so.3"; then
        echo "build_deps_opt: FAIL -- $ssl_so does not resolve libcrypto.so.3 from $PREFIX/lib" >&2
        exit 1
    fi
    if printf '%s\n' "$ldd_out" | grep -Eq 'lib(ssl|crypto)\.so\.1'; then
        echo "build_deps_opt: FAIL -- $ssl_so references EOL OpenSSL 1.x library" >&2
        exit 1
    fi
    if [ -x "$PREFIX/bin/openssl" ]; then
        local ver
        ver="$("$PREFIX/bin/openssl" version 2>&1 || true)"
        if ! printf '%s\n' "$ver" | grep -Eq '^OpenSSL 3\.5\.'; then
            echo "build_deps_opt: FAIL -- expected OpenSSL 3.5.x LTS, got: $ver" >&2
            exit 1
        fi
        echo "build_deps_opt: verified $ver in $PREFIX (OK)"
    fi
}

build_openssl3() {
    if [ -z "$OPENSSL_SRC" ]; then
        echo "build_deps_opt: pass --openssl-src <dir|tarball> or set OPENSSL3_SRC" >&2
        exit 2
    fi
    local is_tarball=0
    if [ -d "$OPENSSL_SRC" ]; then
        if [ ! -f "$OPENSSL_SRC/Configure" ]; then
            echo "build_deps_opt: OpenSSL source dir missing Configure: $OPENSSL_SRC" >&2
            exit 2
        fi
    elif [ -f "$OPENSSL_SRC" ]; then
        is_tarball=1
    else
        echo "build_deps_opt: OpenSSL source not found: $OPENSSL_SRC" >&2
        exit 2
    fi

    if [ -n "$OPENSSL_SHA256" ]; then
        if ! [[ "$OPENSSL_SHA256" =~ ^[0-9a-fA-F]{64}$ ]]; then
            echo "build_deps_opt: invalid --openssl-sha256 (expected 64 hex chars)" >&2
            exit 2
        fi
        if [ "$is_tarball" -ne 1 ]; then
            echo "build_deps_opt: --openssl-sha256 requires a tarball file, not a directory" >&2
            exit 2
        fi
    fi

    local cfg_args=(
        linux-aarch64
        --prefix="$PREFIX"
        --libdir=lib
        --openssldir=/etc/ssl
        shared
        no-tests
        no-docs
        no-static-engine
        -Wl,--disable-new-dtags
        "-Wl,-rpath,$PREFIX/lib"
    )
    if [ "$PRINT_CONFIGURE" = "1" ]; then
        printf '%s\n' "Configure ${cfg_args[*]}"
        return 0
    fi

    if [ -n "$OPENSSL_SHA256" ]; then
        local actual_sha
        actual_sha="$(sha256sum "$OPENSSL_SRC" | awk '{print $1}')"
        if [ "${actual_sha,,}" != "${OPENSSL_SHA256,,}" ]; then
            echo "build_deps_opt: FAIL -- SHA-256 mismatch for $OPENSSL_SRC (got $actual_sha)" >&2
            exit 1
        fi
    fi

    ensure_build_env
    local src_copy="$BUILD_ROOT/openssl3-src"
    local obj_dir="$BUILD_ROOT/openssl3-obj"
    rm -rf "$src_copy" "$obj_dir"
    mkdir -p "$src_copy" "$obj_dir"

    if [ "$is_tarball" -eq 1 ]; then
        echo "==> Extracting OpenSSL 3.5 LTS tarball from $OPENSSL_SRC"
        tar -xf "$OPENSSL_SRC" -C "$src_copy" --strip-components=1
    elif [ -d "$OPENSSL_SRC/.git" ]; then
        echo "==> Exporting clean OpenSSL 3.5 LTS snapshot from $OPENSSL_SRC"
        git -C "$OPENSSL_SRC" archive HEAD | tar -x -C "$src_copy"
    else
        echo "==> Copying OpenSSL 3.5 LTS source from $OPENSSL_SRC"
        cp -a "$OPENSSL_SRC/." "$src_copy/"
    fi

    if [ ! -f "$src_copy/Configure" ]; then
        echo "build_deps_opt: FAIL -- extracted OpenSSL source missing Configure" >&2
        exit 1
    fi

    echo "==> Configuring isolated OpenSSL 3.5 LTS (prefix=$PREFIX, openssldir=/etc/ssl, jobs=$JOBS)"
    (
        cd "$obj_dir"
        "$src_copy/Configure" "${cfg_args[@]}"
        make -j"$JOBS"
        # install_sw installs libs/headers/pkg-config/bin into $PREFIX without modifying /etc/ssl.
        make install_sw
    )
    rm -f "$PREFIX/lib/libssl.a" "$PREFIX/lib/libcrypto.a"
    chmod 0755 "$PREFIX" "$PREFIX/lib" "$PREFIX/lib/libssl.so.3" "$PREFIX/lib/libcrypto.so.3"

    verify_openssl3_install
    echo "build_deps_opt: isolated OpenSSL 3.5 LTS installed to $PREFIX/lib (OK)"
}

case "$TARGET" in
    ffmpeg-lgpl)
        build_ffmpeg_lgpl
        ;;
    openssl3)
        build_openssl3
        ;;
esac
