#!/bin/bash
# SPDX-License-Identifier: MIT
# scripts/board_test_guard.sh
# Pre-flight safety guard for on-board test, benchmark, and probe scripts (PR-GUARD-01b).
# Refuses execution if aurora-guard.service is active/transitioning or if --state-dir
# overlaps any --protected-dir (after symlink resolution and by st_dev:st_ino).
# Strictly read-only: creates nothing, deletes nothing, stops nothing; no sudo, eval, or network.
#
# Usage:
#   bash scripts/board_test_guard.sh --state-dir <dir> --protected-dir <dir> [--protected-dir <dir> ...]
#
# Exit codes:
#   0  allowed
#   1  verification failed (fail-closed: caller must not proceed)
#   2  invalid arguments or unsafe raw path
#   3  refused (aurora-guard.service active/transitioning or --state-dir overlaps --protected-dir)

if [[ "${BASH_SOURCE[0]:-}" != "$0" ]]; then
    printf 'board_test_guard: error: execute directly (bash scripts/board_test_guard.sh), do not source\n' >&2
    return 2 2>/dev/null || exit 2
fi

set -euo pipefail
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
export LC_ALL=C

readonly GUARD_UNIT="aurora-guard.service"

STATE_DIR=""
STATE_DIR_SET=0
PROTECTED_DIRS=()
PROT_CANON_DIRS=()
PROT_DEV_INOS=()
SYSTEMCTL_BIN=""
SYSTEMCTL_BIN_SET=0
STAT_BIN=""
STAT_BIN_SET=0
RESOLVED_STAT_BIN=""
RESOLVED_PATH=""
PARENT_DIR=""
DEV_INO=""

sanitize_for_log() {
    local text="$1"
    text="${text//$'\n'/\\n}"
    text="${text//$'\r'/\\r}"
    printf '%s' "$text"
}

die() {
    local code="$1"
    local msg="$2"
    local safe_msg=""
    safe_msg="$(sanitize_for_log "$msg")"
    printf 'board_test_guard: %s\n' "$safe_msg" >&2
    exit "$code"
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --state-dir)
                if [[ $# -lt 2 ]]; then
                    die 2 "invalid arguments: --state-dir requires a value"
                fi
                if [[ "$STATE_DIR_SET" -ne 0 ]]; then
                    die 2 "invalid arguments: --state-dir may only be specified once"
                fi
                STATE_DIR="$2"
                STATE_DIR_SET=1
                shift 2
                ;;
            --state-dir=*)
                if [[ "$STATE_DIR_SET" -ne 0 ]]; then
                    die 2 "invalid arguments: --state-dir may only be specified once"
                fi
                STATE_DIR="${1#--state-dir=}"
                STATE_DIR_SET=1
                shift
                ;;
            --protected-dir)
                if [[ $# -lt 2 ]]; then
                    die 2 "invalid arguments: --protected-dir requires a value"
                fi
                PROTECTED_DIRS+=("$2")
                shift 2
                ;;
            --protected-dir=*)
                PROTECTED_DIRS+=("${1#--protected-dir=}")
                shift
                ;;
            --systemctl-bin)
                if [[ "${BOARD_TEST_GUARD_TESTING:-}" != "1" ]]; then
                    die 2 "invalid arguments: --systemctl-bin requires BOARD_TEST_GUARD_TESTING=1"
                fi
                if [[ $# -lt 2 ]]; then
                    die 2 "invalid arguments: --systemctl-bin requires a value"
                fi
                if [[ "$SYSTEMCTL_BIN_SET" -ne 0 ]]; then
                    die 2 "invalid arguments: --systemctl-bin may only be specified once"
                fi
                SYSTEMCTL_BIN="$2"
                SYSTEMCTL_BIN_SET=1
                shift 2
                ;;
            --systemctl-bin=*)
                if [[ "${BOARD_TEST_GUARD_TESTING:-}" != "1" ]]; then
                    die 2 "invalid arguments: --systemctl-bin requires BOARD_TEST_GUARD_TESTING=1"
                fi
                if [[ "$SYSTEMCTL_BIN_SET" -ne 0 ]]; then
                    die 2 "invalid arguments: --systemctl-bin may only be specified once"
                fi
                SYSTEMCTL_BIN="${1#--systemctl-bin=}"
                SYSTEMCTL_BIN_SET=1
                shift
                ;;
            --stat-bin)
                if [[ "${BOARD_TEST_GUARD_TESTING:-}" != "1" ]]; then
                    die 2 "invalid arguments: --stat-bin requires BOARD_TEST_GUARD_TESTING=1"
                fi
                if [[ $# -lt 2 ]]; then
                    die 2 "invalid arguments: --stat-bin requires a value"
                fi
                if [[ "$STAT_BIN_SET" -ne 0 ]]; then
                    die 2 "invalid arguments: --stat-bin may only be specified once"
                fi
                STAT_BIN="$2"
                STAT_BIN_SET=1
                shift 2
                ;;
            --stat-bin=*)
                if [[ "${BOARD_TEST_GUARD_TESTING:-}" != "1" ]]; then
                    die 2 "invalid arguments: --stat-bin requires BOARD_TEST_GUARD_TESTING=1"
                fi
                if [[ "$STAT_BIN_SET" -ne 0 ]]; then
                    die 2 "invalid arguments: --stat-bin may only be specified once"
                fi
                STAT_BIN="${1#--stat-bin=}"
                STAT_BIN_SET=1
                shift
                ;;
            *)
                die 2 "invalid arguments: unknown option or unexpected argument '$1'"
                ;;
        esac
    done

    if [[ "$STATE_DIR_SET" -eq 0 ]]; then
        die 2 "invalid arguments: --state-dir is required"
    fi
    if [[ "${#PROTECTED_DIRS[@]}" -eq 0 ]]; then
        die 2 "invalid arguments: at least one --protected-dir is required"
    fi
    if [[ "$SYSTEMCTL_BIN_SET" -ne 0 && -z "$SYSTEMCTL_BIN" ]]; then
        die 2 "invalid arguments: --systemctl-bin must not be empty"
    fi
    if [[ "$STAT_BIN_SET" -ne 0 && -z "$STAT_BIN" ]]; then
        die 2 "invalid arguments: --stat-bin must not be empty"
    fi
}

validate_raw_path() {
    local label="$1"
    local path="$2"

    if [[ -z "$path" ]]; then
        die 2 "invalid ${label}: path must not be empty"
    fi
    if [[ "$path" != /* ]]; then
        die 2 "invalid ${label}: path must be absolute: '${path}'"
    fi
    if [[ "${path}/" == *"/../"* ]]; then
        die 2 "invalid ${label}: path must not contain '..' components: '${path}'"
    fi

    local collapsed="/${path}/"
    while [[ "$collapsed" == *"//"* ]]; do
        collapsed="${collapsed//\/\//\/}"
    done
    while [[ "$collapsed" == *"/./"* ]]; do
        collapsed="${collapsed//\/.\//\/}"
    done
    if [[ "$collapsed" == "/" ]]; then
        die 2 "invalid ${label}: root directory '/' is not allowed"
    fi
}

check_guard_service() {
    local sc_bin=""
    if [[ "$SYSTEMCTL_BIN_SET" -ne 0 ]]; then
        if [[ ! -f "$SYSTEMCTL_BIN" || ! -x "$SYSTEMCTL_BIN" ]]; then
            die 1 "cannot verify ${GUARD_UNIT}: systemctl binary unavailable: '${SYSTEMCTL_BIN}'"
        fi
        sc_bin="$SYSTEMCTL_BIN"
    else
        if ! sc_bin="$(command -v systemctl 2>/dev/null)"; then
            die 1 "cannot verify ${GUARD_UNIT}: systemctl not found in fixed PATH"
        fi
    fi

    local raw_state=""
    local rc=0
    raw_state="$("$sc_bin" show -p ActiveState --value "$GUARD_UNIT" 2>/dev/null && printf 'x')" || rc=$?
    if [[ "$rc" -ne 0 ]]; then
        die 1 "cannot verify ${GUARD_UNIT}: systemctl exited with status ${rc}"
    fi
    if [[ "$raw_state" != *x ]]; then
        die 1 "cannot verify ${GUARD_UNIT}: unexpected systemctl output"
    fi
    raw_state="${raw_state%x}"
    raw_state="${raw_state%$'\n'}"

    case "$raw_state" in
        active|activating|reloading|deactivating)
            die 3 "refused: ${GUARD_UNIT} is ${raw_state}"
            ;;
        inactive)
            return 0
            ;;
        *)
            die 1 "cannot verify ${GUARD_UNIT}: unrecognized ActiveState '${raw_state}'"
            ;;
    esac
}

init_stat_bin() {
    if [[ "$STAT_BIN_SET" -ne 0 ]]; then
        if [[ ! -f "$STAT_BIN" || ! -x "$STAT_BIN" ]]; then
            die 1 "cannot verify paths: stat binary unavailable: '${STAT_BIN}'"
        fi
        RESOLVED_STAT_BIN="$STAT_BIN"
    else
        if ! RESOLVED_STAT_BIN="$(command -v stat 2>/dev/null)"; then
            die 1 "cannot verify paths: stat not found in fixed PATH"
        fi
    fi
}

resolve_existing_path() {
    local input="$1"
    local raw=""
    if ! raw="$(readlink -e -- "$input" 2>/dev/null && printf 'x')"; then
        return 1
    fi
    if [[ "$raw" != *x ]]; then
        return 1
    fi
    raw="${raw%x}"
    raw="${raw%$'\n'}"
    if [[ -z "$raw" || "$raw" != /* ]]; then
        return 1
    fi
    RESOLVED_PATH="$raw"
}

resolve_missing_path() {
    local input="$1"
    local raw=""
    if ! raw="$(readlink -m -- "$input" 2>/dev/null && printf 'x')"; then
        return 1
    fi
    if [[ "$raw" != *x ]]; then
        return 1
    fi
    raw="${raw%x}"
    raw="${raw%$'\n'}"
    if [[ -z "$raw" || "$raw" != /* ]]; then
        return 1
    fi
    RESOLVED_PATH="$raw"
}

parent_dir() {
    local path="$1"
    local parent="${path%/*}"
    if [[ -z "$parent" ]]; then
        PARENT_DIR="/"
    else
        PARENT_DIR="$parent"
    fi
}

get_dev_ino() {
    local path="$1"
    local out=""
    if ! out="$("$RESOLVED_STAT_BIN" -L -c '%d:%i' -- "$path" 2>/dev/null)"; then
        return 1
    fi
    if [[ ! "$out" =~ ^[0-9]+:[0-9]+$ ]]; then
        return 1
    fi
    DEV_INO="$out"
}

resolve_protected_dirs() {
    local raw_dir=""
    local canon=""
    for raw_dir in "${PROTECTED_DIRS[@]}"; do
        if [[ ! -d "$raw_dir" ]]; then
            die 1 "cannot verify: --protected-dir does not exist or is not a directory: '${raw_dir}'"
        fi
        if ! resolve_existing_path "$raw_dir"; then
            die 1 "cannot verify: failed to resolve --protected-dir: '${raw_dir}'"
        fi
        canon="$RESOLVED_PATH"
        if [[ "$canon" == "/" ]]; then
            die 2 "invalid --protected-dir: resolves to root directory '/': '${raw_dir}'"
        fi
        if ! get_dev_ino "$canon"; then
            die 1 "cannot verify: stat failed on --protected-dir: '${raw_dir}'"
        fi
        PROT_CANON_DIRS+=("$canon")
        PROT_DEV_INOS+=("$DEV_INO")
    done
}

check_path_overlap() {
    local state_canon="$1"
    local i=0
    local prot_canon=""
    for ((i = 0; i < ${#PROT_CANON_DIRS[@]}; i++)); do
        prot_canon="${PROT_CANON_DIRS[i]}"
        if [[ "$state_canon" == "/" ]]; then
            die 3 "refused: --state-dir '${STATE_DIR}' resolves to '/' (contains '${PROTECTED_DIRS[i]}')"
        fi
        if [[ "$state_canon" == "$prot_canon" ]]; then
            die 3 "refused: --state-dir '${STATE_DIR}' equals --protected-dir '${PROTECTED_DIRS[i]}'"
        fi
        if [[ "$state_canon" == "${prot_canon}/"* ]]; then
            die 3 "refused: --state-dir '${STATE_DIR}' lies inside --protected-dir '${PROTECTED_DIRS[i]}'"
        fi
        if [[ "$prot_canon" == "${state_canon}/"* ]]; then
            die 3 "refused: --state-dir '${STATE_DIR}' contains --protected-dir '${PROTECTED_DIRS[i]}'"
        fi
    done
}

check_dev_ino_overlap() {
    local state_canon="$1"
    local cur="$state_canon"
    local existing_prefix=""
    local state_exists=0

    while :; do
        if [[ -L "$cur" ]]; then
            die 1 "cannot verify --state-dir: unresolved symlink or symlink loop at '${cur}'"
        fi
        if [[ -e "$cur" ]]; then
            existing_prefix="$cur"
            if [[ "$cur" == "$state_canon" ]]; then
                state_exists=1
            fi
            break
        fi
        if [[ "$cur" == "/" ]]; then
            die 1 "cannot verify --state-dir: no existing ancestor for '${state_canon}'"
        fi
        parent_dir "$cur"
        cur="$PARENT_DIR"
    done

    local anc="$existing_prefix"
    local i=0
    while :; do
        if [[ -L "$anc" ]]; then
            die 1 "cannot verify --state-dir: unresolved symlink or symlink loop at '${anc}'"
        fi
        if ! get_dev_ino "$anc"; then
            die 1 "cannot verify --state-dir: stat failed on '${anc}'"
        fi
        for ((i = 0; i < ${#PROT_DEV_INOS[@]}; i++)); do
            if [[ "$DEV_INO" == "${PROT_DEV_INOS[i]}" ]]; then
                die 3 "refused: --state-dir '${STATE_DIR}' overlaps '${PROTECTED_DIRS[i]}' (st_dev:st_ino ${DEV_INO})"
            fi
        done
        if [[ "$anc" == "/" ]]; then
            break
        fi
        parent_dir "$anc"
        anc="$PARENT_DIR"
    done

    if [[ "$state_exists" -eq 1 ]]; then
        if ! get_dev_ino "$state_canon"; then
            die 1 "cannot verify --state-dir: stat failed on '${state_canon}'"
        fi
        local state_dev_ino="$DEV_INO"
        local p_anc=""
        for ((i = 0; i < ${#PROT_CANON_DIRS[@]}; i++)); do
            p_anc="${PROT_CANON_DIRS[i]}"
            while :; do
                if ! get_dev_ino "$p_anc"; then
                    die 1 "cannot verify --protected-dir: stat failed on '${p_anc}'"
                fi
                if [[ "$DEV_INO" == "$state_dev_ino" ]]; then
                    local p_raw="${PROTECTED_DIRS[i]}"
                    die 3 "refused: --state-dir '${STATE_DIR}' contains '${p_raw}' (st_dev:st_ino ${state_dev_ino})"
                fi
                if [[ "$p_anc" == "/" ]]; then
                    break
                fi
                parent_dir "$p_anc"
                p_anc="$PARENT_DIR"
            done
        done
    fi
}

main() {
    parse_args "$@"

    validate_raw_path "--state-dir" "$STATE_DIR"
    local p=""
    for p in "${PROTECTED_DIRS[@]}"; do
        validate_raw_path "--protected-dir" "$p"
    done

    check_guard_service
    init_stat_bin
    resolve_protected_dirs

    local state_canon=""
    if resolve_existing_path "$STATE_DIR"; then
        state_canon="$RESOLVED_PATH"
    elif resolve_missing_path "$STATE_DIR"; then
        state_canon="$RESOLVED_PATH"
    else
        die 1 "cannot verify --state-dir: failed to resolve '${STATE_DIR}'"
    fi

    check_path_overlap "$state_canon"
    check_dev_ino_overlap "$state_canon"

    exit 0
}

main "$@"
