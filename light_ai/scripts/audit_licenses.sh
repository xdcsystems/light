#!/bin/bash
# audit_licenses.sh: verify LGPLv3 ffmpeg build, DT_RPATH isolation, forbidden links,
# no orchestrator_evolution symbols in map files, and public-hygiene across tracked files.
# Usage: bash scripts/audit_licenses.sh [build_dir]
set -euo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd -P)"
PROJ_ROOT="$(cd "$HERE/.." && pwd -P)"
BUILD_DIR="${1:-$PROJ_ROOT/build}"
DEPS_DIR="${LIGHT_AI_DEPS_DIR:-/opt/light_ai/deps}"
FAIL=0

fail() {
    echo "audit_licenses: FAIL -- $1"
    FAIL=1
}

echo "==> 1. Checking LGPLv3 ffmpeg-rockchip in $DEPS_DIR"
if [ ! -x "$DEPS_DIR/bin/ffmpeg" ]; then
    fail "missing $DEPS_DIR/bin/ffmpeg (run ./scripts/build_deps_opt.sh --only ffmpeg-lgpl)"
else
    if ! CONF="$("$DEPS_DIR/bin/ffmpeg" -buildconf 2>&1)"; then
        fail "$DEPS_DIR/bin/ffmpeg -buildconf exited non-zero"
    elif ! printf '%s\n' "$CONF" | grep -q 'configuration:'; then
        fail "$DEPS_DIR/bin/ffmpeg -buildconf output missing configuration:"
    elif printf '%s\n' "$CONF" | grep -Eq 'enable-gpl|enable-nonfree|enable-libx264|enable-libx265'; then
        fail "$DEPS_DIR/bin/ffmpeg was configured with GPL or nonfree flags"
    else
        echo "  LGPLv3 ffmpeg-rockchip: OK"
    fi
fi

check_binary() {
    local bin="$1"
    local strict_core="$2"
    local require_rpath="${3:-1}"
    local before_fail="$FAIL"
    if [ ! -x "$bin" ]; then
        return 0
    fi
    echo "==> 2. Auditing ELF RPATH and shared libraries: $bin"
    local dyn
    dyn="$(readelf -d "$bin" 2>/dev/null || true)"
    if printf '%s\n' "$dyn" | grep -q '(RUNPATH)'; then
        fail "$bin has DT_RUNPATH instead of strict DT_RPATH (--disable-new-dtags required)"
    fi
    if [ "$require_rpath" = "1" ]; then
        if ! printf '%s\n' "$dyn" | grep -F "(RPATH)" | grep -Fq "[$DEPS_DIR/lib]"; then
            fail "$bin DT_RPATH is not strictly [$DEPS_DIR/lib]"
        fi
    fi

    local libs
    libs="$(ldd "$bin" 2>/dev/null || true)"
    if printf '%s\n' "$libs" | grep -q '=> not found'; then
        fail "$bin has unresolved shared library dependencies (not found)"
    fi
    if printf '%s\n' "$libs" | grep -Eq 'libx264|libx265|libopencv'; then
        fail "$bin links forbidden x264/x265 or opencv"
    fi
    local bad_av
    bad_av="$(printf '%s\n' "$libs" | grep -E 'lib(avformat|avcodec|avutil|swresample)\.so' | grep -Fv "=> $DEPS_DIR/lib/" || true)"
    if [ -n "$bad_av" ]; then
        fail "$bin links libav*/libswresample outside $DEPS_DIR/lib/: $bad_av"
    fi
    if [ "$strict_core" = "1" ]; then
        if printf '%s\n' "$libs" | grep -Eq 'onnxruntime|libllama|libsqlite3|libasound|libcurl|piper|espeak'; then
            fail "$bin links a library forbidden in light-ai-core"
        fi
    fi
    if [ "$FAIL" -eq "$before_fail" ]; then
        echo "  ELF RPATH + ldd ($bin): OK"
    fi
}

AUDITED_BINS=0
if [ -x "$BUILD_DIR/light_ai" ]; then check_binary "$BUILD_DIR/light_ai" 1; AUDITED_BINS=$((AUDITED_BINS + 1)); fi
if [ -x "$BUILD_DIR/light-ai-core" ]; then check_binary "$BUILD_DIR/light-ai-core" 1; AUDITED_BINS=$((AUDITED_BINS + 1)); fi
for tool in bion_inspect ocl_precompile rga2_smoke gen0_seed_writer training_harness adex_bottleneck_parity ec_calib_bench vision_closed_loop_bench sdr_gate; do
    if [ -x "$BUILD_DIR/$tool" ]; then
        check_binary "$BUILD_DIR/$tool" 1
    elif [ "$AUDITED_BINS" -gt 0 ] && [ -f "$PROJ_ROOT/tools/$tool.cpp" ]; then
        fail "missing Bio-AI tool binary: $BUILD_DIR/$tool"
    fi
done
if grep -q '^BIOCORE_BUILD_OPENCL_TARGET:BOOL=ON$' "$BUILD_DIR/CMakeCache.txt" 2>/dev/null; then
    if [ -x "$BUILD_DIR/biocore_mali_bench" ]; then
        check_binary "$BUILD_DIR/biocore_mali_bench" 1
    elif [ "$AUDITED_BINS" -gt 0 ] && [ -f "$PROJ_ROOT/tools/biocore_mali_bench.cpp" ]; then
        fail "missing Stage 3 tool binary: $BUILD_DIR/biocore_mali_bench"
    fi
    if [ -x "$BUILD_DIR/adex_tier1_bench" ]; then
        check_binary "$BUILD_DIR/adex_tier1_bench" 1
    elif [ "$AUDITED_BINS" -gt 0 ] && [ -f "$PROJ_ROOT/tools/adex_tier1_bench.cpp" ]; then
        fail "missing Tier 1 bench binary: $BUILD_DIR/adex_tier1_bench"
    fi
fi
if [ -x "$BUILD_DIR/ts_fanout/light-ai-fanout" ]; then
    check_binary "$BUILD_DIR/ts_fanout/light-ai-fanout" 1 0
elif [ "$AUDITED_BINS" -gt 0 ] && [ -f "$PROJ_ROOT/modules/ts_fanout/Makefile" ]; then
    fail "missing fanout binary: $BUILD_DIR/ts_fanout/light-ai-fanout"
fi
if [ -x "$BUILD_DIR/light-ai-voice" ]; then
    check_binary "$BUILD_DIR/light-ai-voice" 0
fi
if [ -x "$BUILD_DIR/light-ai-curiosity" ]; then
    check_binary "$BUILD_DIR/light-ai-curiosity" 0
fi
if [ -x "$BUILD_DIR/light-ai-telemetry" ]; then
    check_binary "$BUILD_DIR/light-ai-telemetry" 1
    telemetry_forbidden='OpenCL|librga|rockchip_mpp|rknnrt|biocore|libssl|libcrypto|libav|libswresample'
    if ldd "$BUILD_DIR/light-ai-telemetry" 2>/dev/null | grep -Eq "$telemetry_forbidden"; then
        fail "light-ai-telemetry must have zero AI/media/DB/OpenSSL/curl dependencies"
    fi
elif [ "$AUDITED_BINS" -gt 0 ] && [ -d "$PROJ_ROOT/modules/telemetry" ]; then
    fail "missing Stage 2 telemetry binary: $BUILD_DIR/light-ai-telemetry"
fi
if [ -x "$BUILD_DIR/bion_inspect" ]; then
    if ldd "$BUILD_DIR/bion_inspect" 2>/dev/null | grep -Eq 'OpenCL|librga|rockchip_mpp|rknnrt|biocore'; then
        fail "bion_inspect must stay strictly core/ only (forbidden accelerator/biocore link)"
    fi
fi
if [ "$AUDITED_BINS" -eq 0 ]; then
    fail "no production binary found in $BUILD_DIR (expected light_ai or light-ai-core)"
fi

echo "==> 3. Checking linker map files for orchestrator_evolution leakage"
for m in "$BUILD_DIR"/light_ai.map "$BUILD_DIR"/light-ai-core.map "$BUILD_DIR"/light-ai-voice.map; do
    if [ -f "$m" ]; then
        if grep -q 'orchestrator_evolution' "$m"; then
            fail "orchestrator_evolution symbol found in linker map $m"
        else
            echo "  map clean: $m"
        fi
    fi
done

echo "==> 4. Running public-hygiene check over git ls-files"
python3 - "$PROJ_ROOT" << 'PYEOF'
import os, re, subprocess, sys

root = sys.argv[1]
files = subprocess.check_output(["git", "-C", root, "ls-files", "-z", "."]).split(b"\0")
ip_re = re.compile(r'\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b')
host_re = re.compile(r'(?:' + '/mnt/' + 'nvme_data/|' + '/user' + 'data/|' + '/home/' + 'linaro|' + r'\blinaro-' + r'alip\b)')
ip_allow_paths = {
    "include/core/ssrf_ip_check.hpp",
    "src/core/ssrf_ip_check.cpp",
    "tests/test_curiosity.cpp",
    "config/systemd/light-ai-curiosity.service.example",
}
strict_prefixes = (
    "src/", "include/", "modules/", "externals/biocore/", "scripts/", "config/", "kernels/",
    "tools/bion_inspect.cpp", "tools/ocl_precompile.cpp", "tools/rga2_smoke.cpp", "tools/biocore_mali_bench.cpp", "tools/adex_tier1_bench.cpp",
    "tools/training_harness.cpp", "tools/adex_bottleneck_parity.cpp", "tools/ec_calib_bench.cpp", "tools/vision_closed_loop_bench.cpp",
    "tools/gen0_seed_writer.cpp", "tools/sdr_gate.cpp",
    "modules/telemetry/", "CMakeLists.txt", "tests/CMakeLists.txt",
)
hits = []
for fb in files:
    if not fb:
        continue
    rel = fb.decode("utf-8", "replace")
    if not rel.startswith(strict_prefixes):
        continue
    if rel.startswith("tests/tidy_probe/") or rel.startswith("externals/biocore/third_party/"):
        continue
    full = os.path.join(root, rel)
    try:
        raw = open(full, "rb").read()
    except OSError:
        continue
    if b"\0" in raw:
        continue
    for lineno, line in enumerate(raw.decode("utf-8", "replace").splitlines(), 1):
        if rel not in ip_allow_paths and ip_re.search(line):
            hits.append(f"{rel}:{lineno}: private LAN IP in tracked file")
        if host_re.search(line):
            hits.append(f"{rel}:{lineno}: hardcoded host path or hostname in tracked file")
if hits:
    for h in hits[:40]:
        print("  HYGIENE:", h)
    sys.exit(1)
print("  public-hygiene: PASS (0 hits)")
PYEOF
if [ $? -ne 0 ]; then
    fail "public-hygiene violations detected"
fi

if [ "$FAIL" -ne 0 ]; then
    echo "audit_licenses: FAIL"
    exit 1
fi
echo "audit_licenses: PASS"
