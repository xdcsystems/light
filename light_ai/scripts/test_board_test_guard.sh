#!/bin/bash
# SPDX-License-Identifier: MIT
# scripts/test_board_test_guard.sh
# Self-contained test suite for scripts/board_test_guard.sh (PR-GUARD-01b).
# Uses scratch space inside light_ai/build/ and removes all temporary dirs via trap.

set -euo pipefail
export LC_ALL=C

if [[ "${OSTYPE:-}" == msys* || "${OSTYPE:-}" == cygwin* ]]; then
    export MSYS="winsymlinks:nativestrict"
fi

SCRIPT_PATH="$(readlink -f "$0")"
PROJ_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd -P)"
GUARD_SCRIPT="${PROJ_ROOT}/scripts/board_test_guard.sh"
SCRATCH_DIR="${PROJ_ROOT}/build/test_board_test_guard_$$"
CLEANED=0

cleanup() {
    if [[ "$CLEANED" -eq 1 ]]; then
        return 0
    fi
    CLEANED=1
    trap '' INT TERM HUP
    if [[ -n "${SCRATCH_DIR:-}" && "${SCRATCH_DIR}" != "/" \
          && ! -L "${SCRATCH_DIR}" && -d "${SCRATCH_DIR}" \
          && "$(basename -- "${SCRATCH_DIR}")" == "test_board_test_guard_$$" ]]; then
        rm -rf -- "${SCRATCH_DIR}"
    fi
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

mkdir -p -- "${SCRATCH_DIR}"

PASS_COUNT=0
FAIL_COUNT=0
SKIP_COUNT=0

assert_eq() {
    local label="$1"
    local expected="$2"
    local actual="$3"
    if [[ "$expected" == "$actual" ]]; then
        PASS_COUNT=$((PASS_COUNT + 1))
    else
        printf 'FAIL [%s]: expected=%s actual=%s\n' "$label" "$expected" "$actual" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
}

assert_contains() {
    local label="$1"
    local haystack="$2"
    local needle="$3"
    if [[ "$haystack" == *"$needle"* ]]; then
        PASS_COUNT=$((PASS_COUNT + 1))
    else
        printf 'FAIL [%s]: missing %s in: %s\n' "$label" "$needle" "$haystack" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
}

# Create deterministic protected fixtures with sentinel files.
PROT_PARENT="${SCRATCH_DIR}/prod_root"
PROT_DIR="${PROT_PARENT}/bion_ab"
PROT_DIR_2="${PROT_PARENT}/bion_backup"
SAFE_DIR="${SCRATCH_DIR}/dryrun_state"
SIBLING_PREFIX_DIR="${PROT_PARENT}/bion_ab_test"

mkdir -p -- "$PROT_DIR/nested" "$PROT_DIR_2" "$SAFE_DIR" "$SIBLING_PREFIX_DIR"
printf 'slot-a-sentinel-v15\n' > "$PROT_DIR/slot_A.bion"
printf 'slot-b-sentinel-v15\n' > "$PROT_DIR/slot_B.bion"
printf 'nested-sentinel\n' > "$PROT_DIR/nested/marker.bin"
printf 'backup-sentinel\n' > "$PROT_DIR_2/approved.bion"

snapshot_protected() {
    local target="$1"
    local meta=""
    local hashes=""
    meta="$(find "$target" -maxdepth 4 -print0 2>/dev/null | LC_ALL=C sort -z \
        | xargs -0 -r stat -c '%F|%s|%Y|%n')"
    hashes="$(find "$target" -maxdepth 4 -type f -print0 2>/dev/null | LC_ALL=C sort -z \
        | xargs -0 -r sha256sum)"
    printf '%s\n--\n%s\n' "$meta" "$hashes"
}

PROT1_BASELINE="$(snapshot_protected "$PROT_DIR")"
PROT2_BASELINE="$(snapshot_protected "$PROT_DIR_2")"

# Mock systemctl script driven by MOCK_SYSTEMCTL_* environment variables.
MOCK_SYSTEMCTL="${SCRATCH_DIR}/mock_systemctl.sh"
MOCK_SYSTEMCTL_ARGS_LOG="${SCRATCH_DIR}/mock_systemctl_args.log"
cat > "$MOCK_SYSTEMCTL" <<'EOF'
#!/bin/bash
if [[ -n "${MOCK_SYSTEMCTL_ARGS_LOG:-}" ]]; then
    printf '%s\n' "$*" > "$MOCK_SYSTEMCTL_ARGS_LOG"
fi
if [[ "${MOCK_SYSTEMCTL_RC:-0}" -ne 0 ]]; then
    exit "${MOCK_SYSTEMCTL_RC}"
fi
if [[ "${MOCK_SYSTEMCTL_RAW_MODE:-0}" -eq 1 ]]; then
    printf '%b' "${MOCK_SYSTEMCTL_OUT:-}"
else
    printf '%s\n' "${MOCK_SYSTEMCTL_OUT:-inactive}"
fi
EOF
chmod 0755 "$MOCK_SYSTEMCTL"

# Run board_test_guard.sh, verify exit code, stdout emptiness, stderr single-line rule,
# and verify protected directories were never mutated.
run_guard_expect() {
    local label="$1"
    local expected_rc="$2"
    local expected_err_substr="$3"
    local use_testing_env="$4"
    shift 4

    local out_file="${SCRATCH_DIR}/last_stdout.txt"
    local err_file="${SCRATCH_DIR}/last_stderr.txt"
    : > "$out_file"
    : > "$err_file"

    local rc=0
    if [[ "$use_testing_env" == "1" ]]; then
        BOARD_TEST_GUARD_TESTING=1 bash "$GUARD_SCRIPT" "$@" >"$out_file" 2>"$err_file" || rc=$?
    elif [[ "$use_testing_env" == "0" ]]; then
        BOARD_TEST_GUARD_TESTING=0 bash "$GUARD_SCRIPT" "$@" >"$out_file" 2>"$err_file" || rc=$?
    else
        env -u BOARD_TEST_GUARD_TESTING bash "$GUARD_SCRIPT" "$@" >"$out_file" 2>"$err_file" || rc=$?
    fi

    assert_eq "${label}_rc" "$expected_rc" "$rc"

    local stdout_bytes=""
    stdout_bytes="$(wc -c < "$out_file" | tr -d '[:space:]')"
    assert_eq "${label}_stdout_empty" "0" "$stdout_bytes"

    local err_lines=""
    err_lines="$(wc -l < "$err_file" | tr -d '[:space:]')"
    local err_text=""
    err_text="$(cat "$err_file")"
    if [[ "$expected_rc" -eq 0 ]]; then
        assert_eq "${label}_stderr_empty" "0" "$err_lines"
    else
        assert_eq "${label}_stderr_one_line" "1" "$err_lines"
        if [[ -n "$expected_err_substr" ]]; then
            assert_contains "${label}_stderr_msg" "$err_text" "$expected_err_substr"
        fi
    fi

    local prot1_now=""
    local prot2_now=""
    prot1_now="$(snapshot_protected "$PROT_DIR")"
    prot2_now="$(snapshot_protected "$PROT_DIR_2")"
    assert_eq "${label}_prot1_unchanged" "$PROT1_BASELINE" "$prot1_now"
    assert_eq "${label}_prot2_unchanged" "$PROT2_BASELINE" "$prot2_now"
}

export MOCK_SYSTEMCTL_RC=0
export MOCK_SYSTEMCTL_RAW_MODE=0
export MOCK_SYSTEMCTL_OUT="inactive"
export MOCK_SYSTEMCTL_ARGS_LOG

# ---------------------------------------------------------------------------
# 1. Execution mode & CLI arguments (Req 1 & 2)
# ---------------------------------------------------------------------------
src_rc=0
src_err="$(bash -c 'source "$1" --state-dir "$2" --protected-dir "$3"' _ \
    "$GUARD_SCRIPT" "$SAFE_DIR" "$PROT_DIR" 2>&1)" || src_rc=$?
assert_eq "source_refused_rc" "2" "$src_rc"
assert_contains "source_refused_msg" "$src_err" "do not source"

run_guard_expect "no_args" 2 "--state-dir is required" 1
run_guard_expect "missing_state_dir" 2 "--state-dir is required" 1 \
    --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "missing_protected_dir" 2 "--protected-dir is required" 1 \
    --state-dir "$SAFE_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "dup_state_dir" 2 "only be specified once" 1 \
    --state-dir "$SAFE_DIR" --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" \
    --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "unknown_flag" 2 "unknown option" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" --bogus-flag
run_guard_expect "help_flag_rejected" 2 "unknown option" 1 --help
run_guard_expect "positional_arg" 2 "unexpected argument" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" extra_arg
run_guard_expect "missing_state_val" 2 "requires a value" 1 --state-dir
run_guard_expect "missing_prot_val" 2 "requires a value" 1 \
    --state-dir "$SAFE_DIR" --protected-dir

# Testing hooks must be rejected with code 2 unless BOARD_TEST_GUARD_TESTING=1.
run_guard_expect "systemctl_bin_unset_env" 2 "BOARD_TEST_GUARD_TESTING=1" unset \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "systemctl_bin_zero_env" 2 "BOARD_TEST_GUARD_TESTING=1" 0 \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "systemctl_bin_eq_unset" 2 "BOARD_TEST_GUARD_TESTING=1" unset \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" "--systemctl-bin=${MOCK_SYSTEMCTL}"
run_guard_expect "stat_bin_unset_env" 2 "BOARD_TEST_GUARD_TESTING=1" unset \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" --stat-bin "/usr/bin/stat"
run_guard_expect "stat_bin_zero_env" 2 "BOARD_TEST_GUARD_TESTING=1" 0 \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" --stat-bin "/usr/bin/stat"
run_guard_expect "empty_systemctl_bin" 2 "must not be empty" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" --systemctl-bin ""

# Verify --opt=val syntax and exact systemctl CLI arguments.
run_guard_expect "eq_syntax_allow" 0 "" 1 \
    "--state-dir=${SAFE_DIR}" "--protected-dir=${PROT_DIR}" "--systemctl-bin=${MOCK_SYSTEMCTL}"
logged_args="$(cat "$MOCK_SYSTEMCTL_ARGS_LOG")"
assert_eq "systemctl_exact_args" "show -p ActiveState --value aurora-guard.service" "$logged_args"

# ---------------------------------------------------------------------------
# 2. Raw path validation (Req 4, code 2)
# ---------------------------------------------------------------------------
run_guard_expect "empty_state_dir" 2 "must not be empty" 1 \
    --state-dir "" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "empty_prot_dir" 2 "must not be empty" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "relative_state_dir" 2 "must be absolute" 1 \
    --state-dir "relative/state" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "relative_prot_dir" 2 "must be absolute" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "relative/prot" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "root_state_dir" 2 "root directory" 1 \
    --state-dir "/" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "triple_slash_state" 2 "root directory" 1 \
    --state-dir "///" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "dot_root_state" 2 "root directory" 1 \
    --state-dir "/." --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "root_prot_dir" 2 "root directory" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "/" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "dotdot_mid_state" 2 "'..'" 1 \
    --state-dir "${SAFE_DIR}/../other" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "dotdot_end_state" 2 "'..'" 1 \
    --state-dir "${SAFE_DIR}/.." --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "dotdot_root_state" 2 "'..'" 1 \
    --state-dir "/.." --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "dotdot_prot" 2 "'..'" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "${PROT_DIR}/../bion_ab" --systemctl-bin "$MOCK_SYSTEMCTL"

# Two dots inside a normal filename (not a '..' component) must be allowed.
DOTS_NAME_DIR="${SCRATCH_DIR}/run..v1"
mkdir -p -- "$DOTS_NAME_DIR"
run_guard_expect "dots_in_filename_ok" 0 "" 1 \
    --state-dir "$DOTS_NAME_DIR" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"

# ---------------------------------------------------------------------------
# 3. aurora-guard.service states (Req 3)
# ---------------------------------------------------------------------------
for active_state in active activating reloading deactivating; do
    MOCK_SYSTEMCTL_OUT="$active_state" run_guard_expect "svc_${active_state}" 3 "$active_state" 1 \
        --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
done

MOCK_SYSTEMCTL_OUT="inactive" run_guard_expect "svc_inactive" 0 "" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"

MOCK_SYSTEMCTL_OUT="failed" run_guard_expect "svc_failed_failclosed" 1 "unrecognized ActiveState" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"

MOCK_SYSTEMCTL_OUT="mystery" run_guard_expect "svc_unknown_state" 1 "unrecognized ActiveState" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"

MOCK_SYSTEMCTL_RAW_MODE=1 MOCK_SYSTEMCTL_OUT="" run_guard_expect "svc_empty_output" 1 "unrecognized ActiveState" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"

MOCK_SYSTEMCTL_RAW_MODE=1 MOCK_SYSTEMCTL_OUT='inactive\nactive\n' \
    run_guard_expect "svc_multiline_output" 1 "unrecognized ActiveState" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"

MOCK_SYSTEMCTL_RC=1 run_guard_expect "svc_systemctl_nonzero" 1 "exited with status 1" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"

run_guard_expect "svc_systemctl_missing" 1 "systemctl binary unavailable" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" \
    --systemctl-bin "${SCRATCH_DIR}/no_such_systemctl"

# ---------------------------------------------------------------------------
# 4. Protected directory missing / non-directory / multiple (Req 6)
# ---------------------------------------------------------------------------
run_guard_expect "prot_missing" 1 "does not exist" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "${SCRATCH_DIR}/missing_prot" \
    --systemctl-bin "$MOCK_SYSTEMCTL"

REG_FILE="${SCRATCH_DIR}/plain_file.txt"
printf 'hello\n' > "$REG_FILE"
run_guard_expect "prot_is_file" 1 "not a directory" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "$REG_FILE" --systemctl-bin "$MOCK_SYSTEMCTL"

run_guard_expect "multi_prot_second_missing" 1 "does not exist" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" \
    --protected-dir "${SCRATCH_DIR}/missing_prot2" --systemctl-bin "$MOCK_SYSTEMCTL"

run_guard_expect "multi_prot_both_safe" 0 "" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" --protected-dir "$PROT_DIR_2" \
    --systemctl-bin "$MOCK_SYSTEMCTL"

run_guard_expect "multi_prot_second_conflict" 3 "equals" 1 \
    --state-dir "$PROT_DIR_2" --protected-dir "$PROT_DIR" --protected-dir "$PROT_DIR_2" \
    --systemctl-bin "$MOCK_SYSTEMCTL"

# ---------------------------------------------------------------------------
# 5. Path overlap, sibling prefix, non-existent state-dir, symlinks (Req 4)
# ---------------------------------------------------------------------------
run_guard_expect "safe_existing" 0 "" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"

run_guard_expect "sibling_prefix_safe" 0 "" 1 \
    --state-dir "$SIBLING_PREFIX_DIR" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"

run_guard_expect "exact_match" 3 "equals" 1 \
    --state-dir "$PROT_DIR" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"

run_guard_expect "exact_match_trailing_slash" 3 "equals" 1 \
    --state-dir "${PROT_DIR}/" --protected-dir "${PROT_DIR}/" --systemctl-bin "$MOCK_SYSTEMCTL"

run_guard_expect "nested_existing" 3 "lies inside" 1 \
    --state-dir "${PROT_DIR}/nested" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"

run_guard_expect "nested_nonexistent" 3 "lies inside" 1 \
    --state-dir "${PROT_DIR}/future_a/future_b" --protected-dir "$PROT_DIR" \
    --systemctl-bin "$MOCK_SYSTEMCTL"

run_guard_expect "parent_contains_prot" 3 "contains" 1 \
    --state-dir "$PROT_PARENT" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"

run_guard_expect "grandparent_contains_prot" 3 "contains" 1 \
    --state-dir "$SCRATCH_DIR" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"

run_guard_expect "nonexistent_safe_deep" 0 "" 1 \
    --state-dir "${SAFE_DIR}/not_created_yet/sub_dir" --protected-dir "$PROT_DIR" \
    --systemctl-bin "$MOCK_SYSTEMCTL"

# Symlink tests
SYMLINK_PROBE="${SCRATCH_DIR}/probe_symlink"
if ln -s "$SAFE_DIR" "$SYMLINK_PROBE" 2>/dev/null && [[ -L "$SYMLINK_PROBE" ]]; then
    rm -f -- "$SYMLINK_PROBE"

    LINK_TO_PROT="${SCRATCH_DIR}/link_to_prot"
    LINK_TO_PARENT="${SCRATCH_DIR}/link_to_parent"
    LINK_TO_SAFE="${SCRATCH_DIR}/link_to_safe"
    LINK_BROKEN_IN_PROT="${SCRATCH_DIR}/link_broken_in_prot"
    LINK_BROKEN_SAFE="${SCRATCH_DIR}/link_broken_safe"
    LINK_TO_ROOT="${SCRATCH_DIR}/link_to_root"
    LOOP_A="${SCRATCH_DIR}/loop_a"
    LOOP_B="${SCRATCH_DIR}/loop_b"

    ln -s "$PROT_DIR" "$LINK_TO_PROT"
    ln -s "$PROT_PARENT" "$LINK_TO_PARENT"
    ln -s "$SAFE_DIR" "$LINK_TO_SAFE"
    ln -s "${PROT_DIR}/future_slot" "$LINK_BROKEN_IN_PROT"
    ln -s "${SAFE_DIR}/future_safe" "$LINK_BROKEN_SAFE"
    ln -s "/" "$LINK_TO_ROOT"
    ln -s "$LOOP_B" "$LOOP_A"
    ln -s "$LOOP_A" "$LOOP_B"

    run_guard_expect "symlink_to_prot" 3 "equals" 1 \
        --state-dir "$LINK_TO_PROT" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
    run_guard_expect "symlink_to_prot_trailing_slash" 3 "equals" 1 \
        --state-dir "${LINK_TO_PROT}/" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
    run_guard_expect "symlink_to_prot_nonexistent_sub" 3 "lies inside" 1 \
        --state-dir "${LINK_TO_PROT}/new1/new2" --protected-dir "$PROT_DIR" \
        --systemctl-bin "$MOCK_SYSTEMCTL"
    run_guard_expect "symlink_to_parent" 3 "contains" 1 \
        --state-dir "$LINK_TO_PARENT" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
    run_guard_expect "symlink_to_safe" 0 "" 1 \
        --state-dir "$LINK_TO_SAFE" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
    run_guard_expect "symlink_broken_into_prot" 3 "lies inside" 1 \
        --state-dir "$LINK_BROKEN_IN_PROT" --protected-dir "$PROT_DIR" \
        --systemctl-bin "$MOCK_SYSTEMCTL"
    run_guard_expect "symlink_broken_into_prot_sub" 3 "lies inside" 1 \
        --state-dir "${LINK_BROKEN_IN_PROT}/deep" --protected-dir "$PROT_DIR" \
        --systemctl-bin "$MOCK_SYSTEMCTL"
    run_guard_expect "symlink_broken_safe" 0 "" 1 \
        --state-dir "$LINK_BROKEN_SAFE" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
    run_guard_expect "symlink_prot_arg_matches_real_state" 3 "equals" 1 \
        --state-dir "$PROT_DIR" --protected-dir "$LINK_TO_PROT" --systemctl-bin "$MOCK_SYSTEMCTL"
    run_guard_expect "symlink_to_root" 3 "resolves to '/'" 1 \
        --state-dir "$LINK_TO_ROOT" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
    run_guard_expect "symlink_loop_failclosed" 1 "cannot verify --state-dir" 1 \
        --state-dir "$LOOP_A" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
    run_guard_expect "symlink_loop_sub_failclosed" 1 "cannot verify --state-dir" 1 \
        --state-dir "${LOOP_A}/sub" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
else
    printf 'NOTE: filesystem does not allow native symlinks; skipping symlink tests\n'
    SKIP_COUNT=$((SKIP_COUNT + 1))
fi

# ---------------------------------------------------------------------------
# 6. Spaces, glob characters, and newlines in directory names
# ---------------------------------------------------------------------------
SPACE_BASE="${SCRATCH_DIR}/dir with spaces"
SPACE_PROT="${SPACE_BASE}/prot [1] dir"
SPACE_SAFE="${SPACE_BASE}/safe state dir"
mkdir -p -- "${SPACE_PROT}/sub dir" "$SPACE_SAFE"
printf 'space-sentinel\n' > "${SPACE_PROT}/slot.bion"
SPACE_BASELINE="$(snapshot_protected "$SPACE_PROT")"

run_guard_expect "spaces_safe" 0 "" 1 \
    --state-dir "$SPACE_SAFE" --protected-dir "$SPACE_PROT" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "spaces_exact" 3 "equals" 1 \
    --state-dir "$SPACE_PROT" --protected-dir "$SPACE_PROT" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "spaces_nested" 3 "lies inside" 1 \
    --state-dir "${SPACE_PROT}/sub dir" --protected-dir "$SPACE_PROT" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "spaces_nested_nonexistent" 3 "lies inside" 1 \
    --state-dir "${SPACE_PROT}/new sub/leaf" --protected-dir "$SPACE_PROT" \
    --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "spaces_parent" 3 "contains" 1 \
    --state-dir "$SPACE_BASE" --protected-dir "$SPACE_PROT" --systemctl-bin "$MOCK_SYSTEMCTL"
assert_eq "spaces_prot_unchanged" "$SPACE_BASELINE" "$(snapshot_protected "$SPACE_PROT")"

# Newlines in non-existent state-dir paths (works on every OS, including Windows/NTFS).
NL_SAFE_PATH="${SAFE_DIR}/sub"$'\n'"name"
NL_PROT_PATH="${PROT_DIR}/sub"$'\n'"name"
NL_DOTDOT_PATH="${SAFE_DIR}/sub"$'\n'"/../escape"

run_guard_expect "newline_nonexistent_safe" 0 "" 1 \
    --state-dir "$NL_SAFE_PATH" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "newline_nonexistent_in_prot" 3 "lies inside" 1 \
    --state-dir "$NL_PROT_PATH" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"
run_guard_expect "newline_dotdot_rejected" 2 "'..'" 1 \
    --state-dir "$NL_DOTDOT_PATH" --protected-dir "$PROT_DIR" --systemctl-bin "$MOCK_SYSTEMCTL"

# Real on-disk directories with embedded and trailing newlines (supported on Linux ext4/tmpfs).
NL_PARENT="${SCRATCH_DIR}/nl_root"
NL_PROT_REAL="${NL_PARENT}/prot"$'\n'"dir"
NL_TRAIL_REAL="${NL_PARENT}/trail"$'\n'
NL_SAFE_REAL="${NL_PARENT}/safe"$'\n'"dir"
mkdir -p -- "$NL_PARENT"
if mkdir -- "$NL_PROT_REAL" 2>/dev/null && mkdir -- "$NL_TRAIL_REAL" 2>/dev/null \
   && mkdir -- "$NL_SAFE_REAL" 2>/dev/null; then
    printf 'nl-sentinel\n' > "${NL_PROT_REAL}/slot.bion"
    run_guard_expect "newline_disk_safe" 0 "" 1 \
        --state-dir "$NL_SAFE_REAL" --protected-dir "$NL_PROT_REAL" --systemctl-bin "$MOCK_SYSTEMCTL"
    run_guard_expect "newline_disk_exact" 3 "equals" 1 \
        --state-dir "$NL_PROT_REAL" --protected-dir "$NL_PROT_REAL" --systemctl-bin "$MOCK_SYSTEMCTL"
    run_guard_expect "newline_disk_nested" 3 "lies inside" 1 \
        --state-dir "${NL_PROT_REAL}/child" --protected-dir "$NL_PROT_REAL" \
        --systemctl-bin "$MOCK_SYSTEMCTL"
    run_guard_expect "newline_disk_parent" 3 "contains" 1 \
        --state-dir "$NL_PARENT" --protected-dir "$NL_PROT_REAL" --systemctl-bin "$MOCK_SYSTEMCTL"
    run_guard_expect "newline_disk_trailing_exact" 3 "equals" 1 \
        --state-dir "$NL_TRAIL_REAL" --protected-dir "$NL_TRAIL_REAL" --systemctl-bin "$MOCK_SYSTEMCTL"
    run_guard_expect "newline_disk_trailing_nested" 3 "lies inside" 1 \
        --state-dir "${NL_TRAIL_REAL}/nested" --protected-dir "$NL_TRAIL_REAL" \
        --systemctl-bin "$MOCK_SYSTEMCTL"
else
    printf 'NOTE: filesystem forbids newline in directory names; skipping on-disk newline dir tests\n'
    SKIP_COUNT=$((SKIP_COUNT + 1))
fi

# ---------------------------------------------------------------------------
# 7. Bind-mount protection via st_dev:st_ino (Req 5)
# ---------------------------------------------------------------------------
BIND_EXACT_DIR="${SCRATCH_DIR}/simulated_bind_exact"
BIND_PARENT_DIR="${SCRATCH_DIR}/simulated_bind_parent"
mkdir -p -- "$BIND_EXACT_DIR" "$BIND_PARENT_DIR"

PROT_CANON="$(readlink -e -- "$PROT_DIR")"
PROT_PARENT_CANON="$(readlink -e -- "$PROT_PARENT")"
BIND_EXACT_CANON="$(readlink -e -- "$BIND_EXACT_DIR")"
BIND_PARENT_CANON="$(readlink -e -- "$BIND_PARENT_DIR")"
REAL_PROT_DEVINO="$(stat -L -c '%d:%i' -- "$PROT_CANON")"
REAL_PARENT_DEVINO="$(stat -L -c '%d:%i' -- "$PROT_PARENT_CANON")"

REAL_STAT_BIN="$(command -v stat)"
export REAL_STAT_BIN
export MOCK_STAT_MODE="normal"
export MOCK_STAT_ALIAS_PATH=""
export MOCK_STAT_ALIAS_DEVINO=""

MOCK_STAT="${SCRATCH_DIR}/mock_stat.sh"
cat > "$MOCK_STAT" <<'EOF'
#!/bin/bash
if [[ "${MOCK_STAT_MODE:-normal}" == "fail" ]]; then
    exit 1
fi
if [[ "${MOCK_STAT_MODE:-normal}" == "garbage" ]]; then
    printf 'not_a_dev_ino\n'
    exit 0
fi
target="${!#}"
if [[ -n "${MOCK_STAT_ALIAS_PATH:-}" && "$target" == "$MOCK_STAT_ALIAS_PATH" ]]; then
    printf '%s\n' "${MOCK_STAT_ALIAS_DEVINO}"
    exit 0
fi
exec "$REAL_STAT_BIN" "$@"
EOF
chmod 0755 "$MOCK_STAT"

MOCK_STAT_MODE=normal MOCK_STAT_ALIAS_PATH="$BIND_EXACT_CANON" MOCK_STAT_ALIAS_DEVINO="$REAL_PROT_DEVINO" \
    run_guard_expect "bind_exact_devino_refused" 3 "st_dev:st_ino" 1 \
    --state-dir "$BIND_EXACT_DIR" --protected-dir "$PROT_DIR" \
    --systemctl-bin "$MOCK_SYSTEMCTL" --stat-bin "$MOCK_STAT"

MOCK_STAT_MODE=normal MOCK_STAT_ALIAS_PATH="$BIND_EXACT_CANON" MOCK_STAT_ALIAS_DEVINO="$REAL_PROT_DEVINO" \
    run_guard_expect "bind_nested_nonexistent_devino_refused" 3 "st_dev:st_ino" 1 \
    --state-dir "${BIND_EXACT_DIR}/sub_new/leaf" --protected-dir "$PROT_DIR" \
    --systemctl-bin "$MOCK_SYSTEMCTL" --stat-bin "$MOCK_STAT"

MOCK_STAT_MODE=normal MOCK_STAT_ALIAS_PATH="$BIND_PARENT_CANON" MOCK_STAT_ALIAS_DEVINO="$REAL_PARENT_DEVINO" \
    run_guard_expect "bind_parent_devino_refused" 3 "st_dev:st_ino" 1 \
    --state-dir "$BIND_PARENT_DIR" --protected-dir "$PROT_DIR" \
    --systemctl-bin "$MOCK_SYSTEMCTL" --stat-bin "$MOCK_STAT"

MOCK_STAT_MODE=normal MOCK_STAT_ALIAS_PATH="$BIND_EXACT_CANON" MOCK_STAT_ALIAS_DEVINO="$REAL_PROT_DEVINO" \
    run_guard_expect "bind_unrelated_safe_allowed" 0 "" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" \
    --systemctl-bin "$MOCK_SYSTEMCTL" --stat-bin "$MOCK_STAT"

MOCK_STAT_MODE=fail \
    run_guard_expect "stat_failure_failclosed" 1 "stat failed" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" \
    --systemctl-bin "$MOCK_SYSTEMCTL" --stat-bin "$MOCK_STAT"

MOCK_STAT_MODE=garbage \
    run_guard_expect "stat_garbage_failclosed" 1 "stat failed" 1 \
    --state-dir "$SAFE_DIR" --protected-dir "$PROT_DIR" \
    --systemctl-bin "$MOCK_SYSTEMCTL" --stat-bin "$MOCK_STAT"

printf 'test_board_test_guard: %d passed, %d failed, %d skipped\n' "$PASS_COUNT" "$FAIL_COUNT" "$SKIP_COUNT"
[[ "$FAIL_COUNT" -eq 0 ]]
