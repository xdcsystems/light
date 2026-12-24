#!/bin/bash
# SPDX-License-Identifier: MIT
# test_build_deps_opt.sh: Host-side unit tests for scripts/build_deps_opt.sh (--only openssl3)
# and PR-OPS-03 license/systemd invariants. Zero writes outside build/ scratch dir.
set -euo pipefail

SCRIPT_PATH="$(readlink -f "$0")"
PROJ_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd -P)"
BUILD_SCRIPT="${PROJ_ROOT}/scripts/build_deps_opt.sh"
SCRATCH_DIR="${PROJ_ROOT}/build/test_build_deps_opt_$$"

PASS_COUNT=0
FAIL_COUNT=0

cleanup() {
    if [[ -n "$SCRATCH_DIR" && "$SCRATCH_DIR" == "${PROJ_ROOT}/build/test_build_deps_opt_"* ]]; then
        rm -rf "$SCRATCH_DIR"
    fi
}
trap cleanup EXIT INT TERM HUP

assert_eq() {
    local name="$1"
    local expected="$2"
    local actual="$3"
    if [[ "$expected" == "$actual" ]]; then
        PASS_COUNT=$((PASS_COUNT + 1))
    else
        echo "FAIL [$name]: expected='$expected' actual='$actual'" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
}

assert_contains() {
    local name="$1"
    local haystack="$2"
    local needle="$3"
    if printf '%s\n' "$haystack" | grep -Fq -- "$needle"; then
        PASS_COUNT=$((PASS_COUNT + 1))
    else
        echo "FAIL [$name]: missing substring '$needle'" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
}

assert_not_contains() {
    local name="$1"
    local haystack="$2"
    local needle="$3"
    if ! printf '%s\n' "$haystack" | grep -Fq -- "$needle"; then
        PASS_COUNT=$((PASS_COUNT + 1))
    else
        echo "FAIL [$name]: unexpected substring '$needle'" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
}

mkdir -p "$SCRATCH_DIR/stub_openssl" "$SCRATCH_DIR/prefix"
touch "$SCRATCH_DIR/stub_openssl/Configure"

# ---------------------------------------------------------------------------
# Test 1: --help lists openssl3 and required flags
# ---------------------------------------------------------------------------
rc=0
help_out="$(bash "$BUILD_SCRIPT" --help 2>&1)" || rc=$?
assert_eq "t1_help_rc" "0" "$rc"
assert_contains "t1_help_openssl3" "$help_out" "openssl3"
assert_contains "t1_help_openssl_src" "$help_out" "--openssl-src"
assert_contains "t1_help_openssl_sha256" "$help_out" "--openssl-sha256"
assert_contains "t1_help_print_configure" "$help_out" "--print-configure"

# ---------------------------------------------------------------------------
# Test 2: Fail-closed CLI validation (exit 2)
# ---------------------------------------------------------------------------
rc=0
bash "$BUILD_SCRIPT" --unknown-flag >/dev/null 2>&1 || rc=$?
assert_eq "t2_unknown_flag_rc" "2" "$rc"

rc=0
bash "$BUILD_SCRIPT" --only bogus >/dev/null 2>&1 || rc=$?
assert_eq "t2_bad_only_rc" "2" "$rc"

rc=0
bash "$BUILD_SCRIPT" --only openssl3 --jobs 0 >/dev/null 2>&1 || rc=$?
assert_eq "t2_zero_jobs_rc" "2" "$rc"

rc=0
OPENSSL3_SRC="" bash "$BUILD_SCRIPT" --only openssl3 >/dev/null 2>&1 || rc=$?
assert_eq "t2_missing_openssl_src_rc" "2" "$rc"

rc=0
bash "$BUILD_SCRIPT" --only openssl3 --openssl-src "$SCRATCH_DIR/no_such_path" >/dev/null 2>&1 || rc=$?
assert_eq "t2_nonexistent_openssl_src_rc" "2" "$rc"

rc=0
bash "$BUILD_SCRIPT" --only openssl3 --openssl-src "$SCRATCH_DIR/stub_openssl" \
    --openssl-sha256 "not-a-valid-sha256" >/dev/null 2>&1 || rc=$?
assert_eq "t2_bad_sha256_rc" "2" "$rc"

rc=0
bash "$BUILD_SCRIPT" --only openssl3 --openssl-src "$SCRATCH_DIR/stub_openssl" \
    --openssl-sha256 "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef" \
    >/dev/null 2>&1 || rc=$?
assert_eq "t2_sha256_on_dir_rc" "2" "$rc"

# ---------------------------------------------------------------------------
# Test 3: --only openssl3 --print-configure outputs exact isolated flags
# ---------------------------------------------------------------------------
rc=0
cfg_out="$(bash "$BUILD_SCRIPT" --only openssl3 \
    --openssl-src "$SCRATCH_DIR/stub_openssl" \
    --prefix "$SCRATCH_DIR/prefix" \
    --print-configure 2>&1)" || rc=$?
assert_eq "t3_print_cfg_rc" "0" "$rc"
assert_contains "t3_target_aarch64" "$cfg_out" "linux-aarch64"
assert_contains "t3_prefix" "$cfg_out" "--prefix=$SCRATCH_DIR/prefix"
assert_contains "t3_libdir" "$cfg_out" "--libdir=lib"
assert_contains "t3_openssldir" "$cfg_out" "--openssldir=/etc/ssl"
assert_contains "t3_shared" "$cfg_out" " shared "
assert_contains "t3_no_tests" "$cfg_out" " no-tests "
assert_contains "t3_no_docs" "$cfg_out" " no-docs "
assert_contains "t3_no_static_engine" "$cfg_out" " no-static-engine "
assert_contains "t3_disable_new_dtags" "$cfg_out" "-Wl,--disable-new-dtags"
assert_contains "t3_rpath" "$cfg_out" "-Wl,-rpath,$SCRATCH_DIR/prefix/lib"
assert_not_contains "t3_no_invalid_no_static" "$cfg_out" " no-static "

# ---------------------------------------------------------------------------
# Test 4: THIRD_PARTY_LICENSES.md & light-ai-curiosity.service.example guards
# ---------------------------------------------------------------------------
LIC_FILE="${PROJ_ROOT}/THIRD_PARTY_LICENSES.md"
lic_row="$(grep 'OpenSSL 3.5 LTS' "$LIC_FILE" || true)"
assert_contains "t4_lic_openssl35" "$lic_row" "OpenSSL 3.5 LTS"
assert_contains "t4_lic_apache2" "$lic_row" "Apache-2.0"
assert_contains "t4_lic_url" "$lic_row" "https://github.com/openssl/openssl"
assert_contains "t4_lic_openssldir" "$lic_row" "--openssldir=/etc/ssl"

CUR_UNIT="${PROJ_ROOT}/config/systemd/light-ai-curiosity.service.example"
assert_eq "t4_curiosity_protect_system" "1" "$(grep -c '^ProtectSystem=strict$' "$CUR_UNIT" || true)"
assert_eq "t4_curiosity_mem_max" "1" "$(grep -c '^MemoryMax=64M$' "$CUR_UNIT" || true)"
assert_eq "t4_curiosity_swap_zero" "1" "$(grep -c '^MemorySwapMax=0$' "$CUR_UNIT" || true)"
assert_eq "t4_curiosity_rt_mode" "1" "$(grep -c '^RuntimeDirectoryMode=2750$' "$CUR_UNIT" || true)"
assert_eq "t4_curiosity_rt_preserve" "1" "$(grep -c '^RuntimeDirectoryPreserve=yes$' "$CUR_UNIT" || true)"
assert_eq "t4_curiosity_umask" "1" "$(grep -c '^UMask=0007$' "$CUR_UNIT" || true)"

echo "test_build_deps_opt: $PASS_COUNT passed, $FAIL_COUNT failed"
[[ "$FAIL_COUNT" -eq 0 ]]
