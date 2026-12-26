#!/bin/bash
# SPDX-License-Identifier: MIT
# scripts/test_guard_units.sh
# Offline validator and mutation test suite for PR-GUARD-01b systemd units,
# session drop-ins, and sysusers config. Requires no systemd and no root.
# Uses build-dir scratch space only (zero writes to /tmp or $HOME).

set -euo pipefail

SCRIPT_PATH="$(readlink -f "$0")"
PROJ_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd -P)"
SCRATCH_DIR="${PROJ_ROOT}/build/test_guard_units_$$"
CLEANED=0

cleanup() {
    if [[ "$CLEANED" -eq 1 ]]; then
        return 0
    fi
    CLEANED=1
    trap '' INT TERM HUP
    if [[ -n "${SCRATCH_DIR:-}" && "${SCRATCH_DIR}" != "/" \
          && ! -L "${SCRATCH_DIR}" && -d "${SCRATCH_DIR}" \
          && "$(basename -- "${SCRATCH_DIR}")" == "test_guard_units_$$" ]]; then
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

pass_check() {
    PASS_COUNT=$((PASS_COUNT + 1))
}

fail_check() {
    local label="$1"
    local msg="$2"
    echo "FAIL [$label]: $msg" >&2
    FAIL_COUNT=$((FAIL_COUNT + 1))
}

# ---------------------------------------------------------------------------
# Low-level file inspection helpers (pure POSIX tools, no systemd/root)
# ---------------------------------------------------------------------------

check_ascii_lf() {
    local file="$1"
    local bad_bytes
    if [[ ! -f "$file" ]]; then
        echo "missing file: $file" >&2
        return 1
    fi
    bad_bytes="$(LC_ALL=C tr -d '\t\n -~' < "$file" | wc -c)"
    if [[ "${bad_bytes}" -ne 0 ]]; then
        echo "CRLF or non-ASCII/control byte detected in $file (${bad_bytes} bad bytes)" >&2
        return 1
    fi
    return 0
}

count_section() {
    local file="$1"
    local section="$2"
    TARGET_SEC="[$section]" awk '
        BEGIN { sec = ENVIRON["TARGET_SEC"] }
        $0 == sec { c++ }
        END { print c + 0 }
    ' "$file"
}

require_directive() {
    local file="$1"
    local section="$2"
    local key="$3"
    local expected="$4"
    TARGET_SEC="[$section]" TARGET_KEY="$key" TARGET_VAL="$expected" awk '
        BEGIN {
            target = ENVIRON["TARGET_SEC"]
            key = ENVIRON["TARGET_KEY"]
            expected = ENVIRON["TARGET_VAL"]
            in_sec = 0
            total = 0
            sec_cnt = 0
            val = ""
        }
        /^[[:space:]]*([#;]|$)/ { next }
        /^\[.*\]$/ { in_sec = ($0 == target); next }
        {
            idx = index($0, "=")
            if (idx > 0 && substr($0, 1, idx - 1) == key) {
                total++
                if (in_sec) {
                    sec_cnt++
                    if (sec_cnt == 1) {
                        val = substr($0, idx + 1)
                    }
                }
            }
        }
        END {
            if (total != 1) {
                printf "%s: expected %s once globally, found %d\n", FILENAME, key, total > "/dev/stderr"
                exit 1
            }
            if (sec_cnt != 1) {
                printf "%s: expected %s once in %s, found %d\n", FILENAME, key, target, sec_cnt > "/dev/stderr"
                exit 1
            }
            if (val != expected) {
                printf "%s: %s %s expected \047%s\047, got \047%s\047\n", FILENAME, target, key, expected, val > "/dev/stderr"
                exit 1
            }
        }
    ' "$file"
}

require_nonempty_directive() {
    local file="$1"
    local section="$2"
    local key="$3"
    TARGET_SEC="[$section]" TARGET_KEY="$key" awk '
        BEGIN {
            target = ENVIRON["TARGET_SEC"]
            key = ENVIRON["TARGET_KEY"]
            in_sec = 0
            total = 0
            sec_cnt = 0
            val = ""
        }
        /^[[:space:]]*([#;]|$)/ { next }
        /^\[.*\]$/ { in_sec = ($0 == target); next }
        {
            idx = index($0, "=")
            if (idx > 0 && substr($0, 1, idx - 1) == key) {
                total++
                if (in_sec) {
                    sec_cnt++
                    if (sec_cnt == 1) {
                        val = substr($0, idx + 1)
                    }
                }
            }
        }
        END {
            if (total != 1 || sec_cnt != 1 || length(val) == 0) {
                printf "%s: expected non-empty %s once in %s\n", FILENAME, key, target > "/dev/stderr"
                exit 1
            }
        }
    ' "$file"
}

forbid_regex_noncomment() {
    local file="$1"
    local pattern="$2"
    local desc="$3"
    if FORBID_PAT="$pattern" awk '
        BEGIN { pat = ENVIRON["FORBID_PAT"] }
        /^[[:space:]]*([#;]|$)/ { next }
        $0 ~ pat { found = 1; exit }
        END { exit(found ? 0 : 1) }
    ' "$file"; then
        echo "$file: forbidden pattern matched ($desc): $pattern" >&2
        return 1
    fi
    return 0
}

# ---------------------------------------------------------------------------
# File validators (return 0 iff valid, non-zero otherwise)
# ---------------------------------------------------------------------------

validate_guard_unit() {
    local file="$1"
    check_ascii_lf "$file" || return 1
    grep -Fqx '# SPDX-License-Identifier: MIT' "$file" || {
        echo "$file: missing SPDX-License-Identifier: MIT" >&2
        return 1
    }

    local cnt
    cnt="$(count_section "$file" "Unit")"
    [[ "$cnt" -eq 1 ]] || { echo "$file: expected 1 [Unit], found $cnt" >&2; return 1; }
    cnt="$(count_section "$file" "Service")"
    [[ "$cnt" -eq 1 ]] || { echo "$file: expected 1 [Service], found $cnt" >&2; return 1; }
    cnt="$(count_section "$file" "Install")"
    [[ "$cnt" -eq 0 ]] || { echo "$file: forbidden [Install] section found" >&2; return 1; }

    # [Unit] directives
    require_nonempty_directive "$file" "Unit" "Description" || return 1
    require_directive "$file" "Unit" "After" "local-fs.target" || return 1

    # Required [Service] directives from PR-GUARD-01 TZ 4.3 + hardening audit
    require_directive "$file" "Service" "Type" "notify" || return 1
    require_directive "$file" "Service" "NotifyAccess" "main" || return 1
    require_directive "$file" "Service" "WatchdogSec" "2s" || return 1
    require_directive "$file" "Service" "TimeoutStartSec" "10s" || return 1
    require_directive "$file" "Service" "TimeoutStopSec" "5s" || return 1
    require_directive "$file" "Service" "Restart" "no" || return 1
    require_directive "$file" "Service" "User" "light-ai-guard" || return 1
    require_directive "$file" "Service" "Group" "light-ai" || return 1
    require_directive "$file" "Service" "RuntimeDirectory" "light_ai_guard" || return 1
    require_directive "$file" "Service" "RuntimeDirectoryMode" "0750" || return 1
    require_directive "$file" "Service" "UMask" "0007" || return 1
    require_directive "$file" "Service" "EnvironmentFile" "-/etc/light_ai/aurora-guard.env" || return 1
    require_directive "$file" "Service" "ExecStart" \
        '/opt/light_ai/bin/aurora-guard --config /etc/light_ai/guard_limits.ini --core-comm light_ai $AURORA_GUARD_EXTRA_ARGS' || return 1
    require_directive "$file" "Service" "AllowedCPUs" "0-3" || return 1
    require_directive "$file" "Service" "MemoryMax" "16M" || return 1
    require_directive "$file" "Service" "MemorySwapMax" "0" || return 1
    require_directive "$file" "Service" "OOMScoreAdjust" "-600" || return 1
    require_directive "$file" "Service" "OOMPolicy" "stop" || return 1
    require_directive "$file" "Service" "NoNewPrivileges" "yes" || return 1
    require_directive "$file" "Service" "ProtectSystem" "strict" || return 1
    require_directive "$file" "Service" "ReadWritePaths" "/dev/shm /var/lib/light_ai/incidents" || return 1
    require_directive "$file" "Service" "ReadOnlyPaths" "-/var/lib/light_ai/bion" || return 1
    require_directive "$file" "Service" "ProtectHome" "yes" || return 1
    require_directive "$file" "Service" "PrivateTmp" "yes" || return 1
    require_directive "$file" "Service" "PrivateDevices" "yes" || return 1
    require_directive "$file" "Service" "PrivateNetwork" "yes" || return 1
    require_directive "$file" "Service" "ProtectKernelTunables" "yes" || return 1
    require_directive "$file" "Service" "ProtectKernelModules" "yes" || return 1
    require_directive "$file" "Service" "ProtectControlGroups" "yes" || return 1
    require_directive "$file" "Service" "ProtectClock" "yes" || return 1
    require_directive "$file" "Service" "ProtectKernelLogs" "yes" || return 1
    require_directive "$file" "Service" "ProtectHostname" "yes" || return 1
    require_directive "$file" "Service" "RestrictNamespaces" "yes" || return 1
    require_directive "$file" "Service" "LockPersonality" "yes" || return 1
    require_directive "$file" "Service" "RestrictRealtime" "yes" || return 1
    require_directive "$file" "Service" "RestrictSUIDSGID" "yes" || return 1
    require_directive "$file" "Service" "MemoryDenyWriteExecute" "yes" || return 1
    require_directive "$file" "Service" "SystemCallArchitectures" "native" || return 1
    require_directive "$file" "Service" "SystemCallFilter" "@system-service" || return 1
    require_directive "$file" "Service" "CapabilityBoundingSet" "" || return 1
    require_directive "$file" "Service" "AmbientCapabilities" "" || return 1
    require_directive "$file" "Service" "RestrictAddressFamilies" "AF_UNIX" || return 1

    # Forbidden patterns
    forbid_regex_noncomment "$file" '^\[Install\]$' "no Install section" || return 1
    forbid_regex_noncomment "$file" '^Restart=(on-failure|always|on-abnormal|on-abort|on-watchdog|on-success)$' \
        "no auto-restart" || return 1
    forbid_regex_noncomment "$file" '^RestartSec=' "no RestartSec" || return 1
    forbid_regex_noncomment "$file" '^ProcSubset=pid$' "ProcSubset=pid hides /proc/meminfo" || return 1
    forbid_regex_noncomment "$file" '^ReadWritePaths=.*(/var/lib/light_ai($|[[:space:]]|/bion)|/var/backups/light_ai|bion)' \
        "no write access to slot directory or /var/lib/light_ai root" || return 1
    forbid_regex_noncomment "$file" '^StateDirectory=' "no StateDirectory under /var/lib" || return 1
    forbid_regex_noncomment "$file" '^RestrictAddressFamilies=.*(AF_INET|AF_INET6)' \
        "AF_UNIX only" || return 1
    forbid_regex_noncomment "$file" '^(After|Wants|Requires|BindsTo)=.*light_ai\.service' \
        "no dependency cycle on light_ai.service" || return 1
    return 0
}

validate_session_dropin() {
    local file="$1"
    check_ascii_lf "$file" || return 1
    grep -Fqx '# SPDX-License-Identifier: MIT' "$file" || {
        echo "$file: missing SPDX-License-Identifier: MIT" >&2
        return 1
    }

    local cnt
    cnt="$(count_section "$file" "Unit")"
    [[ "$cnt" -eq 1 ]] || { echo "$file: expected 1 [Unit], found $cnt" >&2; return 1; }
    cnt="$(count_section "$file" "Service")"
    [[ "$cnt" -eq 1 ]] || { echo "$file: expected 1 [Service], found $cnt" >&2; return 1; }
    cnt="$(count_section "$file" "Install")"
    [[ "$cnt" -eq 0 ]] || { echo "$file: forbidden [Install] section found" >&2; return 1; }

    require_directive "$file" "Unit" "BindsTo" "aurora-guard.service" || return 1
    require_directive "$file" "Unit" "After" "aurora-guard.service" || return 1
    require_directive "$file" "Service" "Restart" "no" || return 1
    require_directive "$file" "Service" "TimeoutStopSec" "8s" || return 1

    forbid_regex_noncomment "$file" '^\[Install\]$' "no Install section" || return 1
    forbid_regex_noncomment "$file" '^Restart=(on-failure|always|on-abnormal|on-abort|on-watchdog|on-success)$' \
        "no auto-restart" || return 1
    forbid_regex_noncomment "$file" '^RestartSec=' "no RestartSec" || return 1
    forbid_regex_noncomment "$file" '^ExecStart(Pre)?=' "no ExecStart/ExecStartPre in session drop-in" || return 1
    return 0
}

validate_genome_dropin() {
    local file="$1"
    check_ascii_lf "$file" || return 1
    grep -Fqx '# SPDX-License-Identifier: MIT' "$file" || {
        echo "$file: missing SPDX-License-Identifier: MIT" >&2
        return 1
    }

    local cnt
    cnt="$(count_section "$file" "Service")"
    [[ "$cnt" -eq 1 ]] || { echo "$file: expected 1 [Service], found $cnt" >&2; return 1; }
    cnt="$(count_section "$file" "Install")"
    [[ "$cnt" -eq 0 ]] || { echo "$file: forbidden [Install] section found" >&2; return 1; }

    require_directive "$file" "Service" "ExecStartPre" \
        "/usr/bin/sha256sum --check --strict /etc/light_ai/approved_genome.sha256" || return 1

    forbid_regex_noncomment "$file" '^\[Install\]$' "no Install section" || return 1
    forbid_regex_noncomment "$file" '^Restart=' "no Restart in genome check drop-in" || return 1
    forbid_regex_noncomment "$file" '^ReadWritePaths=.*(/var/lib/light_ai|bion)' \
        "no write access to slot directory" || return 1
    return 0
}

validate_sysusers() {
    local file="$1"
    check_ascii_lf "$file" || return 1

    # Verify all pre-existing non-comment lines remain intact (exact line match, count == 1).
    local expected_lines=(
        'g light-ai           - -'
        'g light-ai-curiosity - -'
        'u light-ai-core      - "light_ai Bio-AI RT Core"               /nonexistent /usr/sbin/nologin'
        'u light-ai-voice     - "light_ai Bio-AI Voice and Broca LLM"   /nonexistent /usr/sbin/nologin'
        'u light-ai-telemetry - "light_ai Bio-AI Headless Telemetry"    /nonexistent /usr/sbin/nologin'
        'u light-ai-curiosity - "light_ai Bio-AI Web Curiosity Sandbox" /nonexistent /usr/sbin/nologin'
        'm light-ai-core      light-ai'
        'm light-ai-core      video'
        'm light-ai-core      render'
        'm light-ai-voice     light-ai'
        'm light-ai-voice     light-ai-curiosity'
        'm light-ai-voice     audio'
        'm light-ai-voice     video'
        'm light-ai-voice     render'
        'm light-ai-telemetry light-ai'
    )
    local line cnt
    for line in "${expected_lines[@]}"; do
        cnt="$(TARGET_LINE="$line" awk 'BEGIN { t = ENVIRON["TARGET_LINE"] } $0 == t { c++ } END { print c + 0 }' "$file")"
        if [[ "$cnt" -ne 1 ]]; then
            echo "$file: existing sysusers line missing or duplicated: $line (count=$cnt)" >&2
            return 1
        fi
    done

    # Exactly 1 new user (light-ai-guard) -> total 5 'u' lines.
    local total_users guard_users guard_members guard_light_ai_members
    total_users="$(awk '/^u[[:space:]]+/ { c++ } END { print c + 0 }' "$file")"
    if [[ "$total_users" -ne 5 ]]; then
        echo "$file: expected exactly 5 user lines (4 existing + light-ai-guard), found $total_users" >&2
        return 1
    fi
    guard_users="$(awk '/^u[[:space:]]+light-ai-guard[[:space:]]+-[[:space:]]+"[^"]+"[[:space:]]+\/nonexistent[[:space:]]+\/usr\/sbin\/nologin$/ { c++ } END { print c + 0 }' "$file")"
    if [[ "$guard_users" -ne 1 ]]; then
        echo "$file: expected light-ai-guard user entry once with /nonexistent /usr/sbin/nologin, found $guard_users" >&2
        return 1
    fi

    # Membership: light-ai-guard belongs ONLY to group light-ai.
    guard_members="$(awk '/^m[[:space:]]+light-ai-guard[[:space:]]+/ { c++ } END { print c + 0 }' "$file")"
    if [[ "$guard_members" -ne 1 ]]; then
        echo "$file: expected exactly 1 membership line for light-ai-guard, found $guard_members" >&2
        return 1
    fi
    guard_light_ai_members="$(awk '/^m[[:space:]]+light-ai-guard[[:space:]]+light-ai$/ { c++ } END { print c + 0 }' "$file")"
    if [[ "$guard_light_ai_members" -ne 1 ]]; then
        echo "$file: expected 'm light-ai-guard light-ai' once, found $guard_light_ai_members" >&2
        return 1
    fi
    return 0
}

validate_env_example() {
    local file="$1"
    check_ascii_lf "$file" || return 1
    grep -Fqx '# SPDX-License-Identifier: MIT' "$file" || {
        echo "$file: missing SPDX-License-Identifier: MIT" >&2
        return 1
    }
    grep -Fq 'AURORA_GUARD_EXTRA_ARGS=--allowed-uid <operator_uid>' "$file" || {
        echo "$file: missing AURORA_GUARD_EXTRA_ARGS placeholder" >&2
        return 1
    }
    forbid_regex_noncomment "$file" '^AURORA_GUARD_EXTRA_ARGS=' "example must not hardcode active UID" || return 1
    if grep -Eq -- '--allowed-uid[[:space:]]+[0-9]+' "$file"; then
        echo "$file: real numeric UID forbidden in tracked template" >&2
        return 1
    fi
    return 0
}

validate_doc() {
    local file="$1"
    check_ascii_lf "$file" || return 1
    grep -Fqx '<!-- SPDX-License-Identifier: MIT -->' "$file" || {
        echo "$file: missing SPDX-License-Identifier: MIT" >&2
        return 1
    }
    grep -Fq 'light-ai-nvme-retention' "$file" || {
        echo "$file: missing light-ai-nvme-retention explanation" >&2
        return 1
    }
    grep -Fq '72' "$file" || {
        echo "$file: missing 72-hour run warning" >&2
        return 1
    }
    grep -Fq 'aurora-guard.service' "$file" || {
        echo "$file: missing aurora-guard.service reference" >&2
        return 1
    }
    grep -Fq '/var/lib/light_ai/incidents' "$file" || {
        echo "$file: missing /var/lib/light_ai/incidents setup" >&2
        return 1
    }
    grep -Fq '/etc/light_ai/aurora-guard.env' "$file" || {
        echo "$file: missing /etc/light_ai/aurora-guard.env setup" >&2
        return 1
    }
    return 0
}

# ---------------------------------------------------------------------------
# Assertion runners
# ---------------------------------------------------------------------------

expect_pass() {
    local label="$1"
    shift
    if "$@"; then
        pass_check
    else
        fail_check "$label" "expected PASS but validator failed"
    fi
}

expect_fail() {
    local label="$1"
    shift
    if "$@" >/dev/null 2>&1; then
        fail_check "$label" "expected FAIL on corrupted copy, but validator passed"
    else
        pass_check
    fi
}

# ---------------------------------------------------------------------------
# 1. Positive validation of tracked files
# ---------------------------------------------------------------------------

GUARD_UNIT="${PROJ_ROOT}/config/systemd/aurora-guard.service.example"
GUARD_ENV="${PROJ_ROOT}/config/systemd/aurora-guard.env.example"
SESSION_DROPIN="${PROJ_ROOT}/config/systemd/80-aurora-session.conf.example"
GENOME_DROPIN="${PROJ_ROOT}/config/systemd/81-aurora-genome-check.conf.example"
SYSUSERS_CONF="${PROJ_ROOT}/config/sysusers.d/light-ai.conf"
DOC_FILE="${PROJ_ROOT}/docs/aurora_guard_units.md"

expect_pass "pos_guard_unit" validate_guard_unit "$GUARD_UNIT"
expect_pass "pos_guard_env" validate_env_example "$GUARD_ENV"
expect_pass "pos_session_dropin" validate_session_dropin "$SESSION_DROPIN"
expect_pass "pos_genome_dropin" validate_genome_dropin "$GENOME_DROPIN"
expect_pass "pos_sysusers_conf" validate_sysusers "$SYSUSERS_CONF"
expect_pass "pos_doc_file" validate_doc "$DOC_FILE"

# ---------------------------------------------------------------------------
# 2. Negative / mutation tests: corrupted copies MUST fail
# ---------------------------------------------------------------------------

# 2a. aurora-guard.service.example mutations
m_guard_missing="${SCRATCH_DIR}/guard_missing.service"
grep -v '^WatchdogSec=' "$GUARD_UNIT" > "$m_guard_missing"
expect_fail "mut_guard_missing_watchdog" validate_guard_unit "$m_guard_missing"

m_guard_dup="${SCRATCH_DIR}/guard_dup.service"
cp -- "$GUARD_UNIT" "$m_guard_dup"
printf 'MemoryMax=16M\n' >> "$m_guard_dup"
expect_fail "mut_guard_duplicate_memory_max" validate_guard_unit "$m_guard_dup"

m_guard_bad_mem="${SCRATCH_DIR}/guard_bad_mem.service"
sed 's/^MemoryMax=16M$/MemoryMax=32M/' "$GUARD_UNIT" > "$m_guard_bad_mem"
expect_fail "mut_guard_wrong_memory_max" validate_guard_unit "$m_guard_bad_mem"

m_guard_bad_oom="${SCRATCH_DIR}/guard_bad_oom.service"
sed 's/^OOMScoreAdjust=-600$/OOMScoreAdjust=0/' "$GUARD_UNIT" > "$m_guard_bad_oom"
expect_fail "mut_guard_wrong_oom" validate_guard_unit "$m_guard_bad_oom"

m_guard_restart="${SCRATCH_DIR}/guard_restart.service"
sed 's/^Restart=no$/Restart=on-failure/' "$GUARD_UNIT" > "$m_guard_restart"
expect_fail "mut_guard_forbidden_restart" validate_guard_unit "$m_guard_restart"

m_guard_install="${SCRATCH_DIR}/guard_install.service"
cp -- "$GUARD_UNIT" "$m_guard_install"
printf '\n[Install]\nWantedBy=multi-user.target\n' >> "$m_guard_install"
expect_fail "mut_guard_forbidden_install" validate_guard_unit "$m_guard_install"

m_guard_slot_rw="${SCRATCH_DIR}/guard_slot_rw.service"
sed 's|^ReadWritePaths=.*$|ReadWritePaths=/dev/shm /var/lib/light_ai/incidents /var/lib/light_ai/bion|' "$GUARD_UNIT" > "$m_guard_slot_rw"
expect_fail "mut_guard_forbidden_slot_rw" validate_guard_unit "$m_guard_slot_rw"

m_guard_root_rw="${SCRATCH_DIR}/guard_root_rw.service"
sed 's|^ReadWritePaths=.*$|ReadWritePaths=/dev/shm /var/lib/light_ai|' "$GUARD_UNIT" > "$m_guard_root_rw"
expect_fail "mut_guard_forbidden_root_rw" validate_guard_unit "$m_guard_root_rw"

m_env_real_uid="${SCRATCH_DIR}/guard_real_uid.env"
printf '# SPDX-License-Identifier: MIT\n# AURORA_GUARD_EXTRA_ARGS=--allowed-uid <operator_uid>\nAURORA_GUARD_EXTRA_ARGS=--allowed-uid 1000\n' > "$m_env_real_uid"
expect_fail "mut_env_real_uid" validate_env_example "$m_env_real_uid"

m_guard_procsubset="${SCRATCH_DIR}/guard_procsubset.service"
cp -- "$GUARD_UNIT" "$m_guard_procsubset"
printf 'ProcSubset=pid\n' >> "$m_guard_procsubset"
expect_fail "mut_guard_forbidden_procsubset" validate_guard_unit "$m_guard_procsubset"

m_guard_no_shm="${SCRATCH_DIR}/guard_no_shm.service"
grep -v '^ReadWritePaths=' "$GUARD_UNIT" > "$m_guard_no_shm"
expect_fail "mut_guard_missing_shm_rw" validate_guard_unit "$m_guard_no_shm"

m_guard_inet="${SCRATCH_DIR}/guard_inet.service"
sed 's/^RestrictAddressFamilies=AF_UNIX$/RestrictAddressFamilies=AF_UNIX AF_INET/' "$GUARD_UNIT" > "$m_guard_inet"
expect_fail "mut_guard_forbidden_inet" validate_guard_unit "$m_guard_inet"

m_guard_cycle="${SCRATCH_DIR}/guard_cycle.service"
sed 's/^After=local-fs.target$/After=local-fs.target light_ai.service/' "$GUARD_UNIT" > "$m_guard_cycle"
expect_fail "mut_guard_forbidden_cycle" validate_guard_unit "$m_guard_cycle"

m_guard_crlf="${SCRATCH_DIR}/guard_crlf.service"
cp -- "$GUARD_UNIT" "$m_guard_crlf"
printf '# crlf\r\n' >> "$m_guard_crlf"
expect_fail "mut_guard_crlf" validate_guard_unit "$m_guard_crlf"

m_guard_nonascii="${SCRATCH_DIR}/guard_nonascii.service"
cp -- "$GUARD_UNIT" "$m_guard_nonascii"
printf '# \303\251\n' >> "$m_guard_nonascii"
expect_fail "mut_guard_nonascii" validate_guard_unit "$m_guard_nonascii"

# 2b. 80-aurora-session.conf.example mutations
m_sess_missing="${SCRATCH_DIR}/sess_missing.conf"
grep -v '^BindsTo=' "$SESSION_DROPIN" > "$m_sess_missing"
expect_fail "mut_session_missing_bindsto" validate_session_dropin "$m_sess_missing"

m_sess_dup="${SCRATCH_DIR}/sess_dup.conf"
cp -- "$SESSION_DROPIN" "$m_sess_dup"
printf 'TimeoutStopSec=8s\n' >> "$m_sess_dup"
expect_fail "mut_session_duplicate_timeout" validate_session_dropin "$m_sess_dup"

m_sess_bad_timeout="${SCRATCH_DIR}/sess_bad_timeout.conf"
sed 's/^TimeoutStopSec=8s$/TimeoutStopSec=35s/' "$SESSION_DROPIN" > "$m_sess_bad_timeout"
expect_fail "mut_session_wrong_timeout" validate_session_dropin "$m_sess_bad_timeout"

m_sess_restart="${SCRATCH_DIR}/sess_restart.conf"
sed 's/^Restart=no$/Restart=on-failure/' "$SESSION_DROPIN" > "$m_sess_restart"
expect_fail "mut_session_forbidden_restart" validate_session_dropin "$m_sess_restart"

m_sess_install="${SCRATCH_DIR}/sess_install.conf"
cp -- "$SESSION_DROPIN" "$m_sess_install"
printf '\n[Install]\nWantedBy=multi-user.target\n' >> "$m_sess_install"
expect_fail "mut_session_forbidden_install" validate_session_dropin "$m_sess_install"

# 2c. 81-aurora-genome-check.conf.example mutations
m_gen_missing="${SCRATCH_DIR}/gen_missing.conf"
grep -v '^ExecStartPre=' "$GENOME_DROPIN" > "$m_gen_missing"
expect_fail "mut_genome_missing_execstartpre" validate_genome_dropin "$m_gen_missing"

m_gen_dup="${SCRATCH_DIR}/gen_dup.conf"
cp -- "$GENOME_DROPIN" "$m_gen_dup"
printf 'ExecStartPre=/usr/bin/sha256sum --check --strict /etc/light_ai/approved_genome.sha256\n' >> "$m_gen_dup"
expect_fail "mut_genome_duplicate_execstartpre" validate_genome_dropin "$m_gen_dup"

m_gen_bad_cmd="${SCRATCH_DIR}/gen_bad_cmd.conf"
sed 's/ --strict / /' "$GENOME_DROPIN" > "$m_gen_bad_cmd"
expect_fail "mut_genome_wrong_execstartpre" validate_genome_dropin "$m_gen_bad_cmd"

m_gen_install="${SCRATCH_DIR}/gen_install.conf"
cp -- "$GENOME_DROPIN" "$m_gen_install"
printf '\n[Install]\nWantedBy=multi-user.target\n' >> "$m_gen_install"
expect_fail "mut_genome_forbidden_install" validate_genome_dropin "$m_gen_install"

# 2d. config/sysusers.d/light-ai.conf mutations
m_sys_missing_user="${SCRATCH_DIR}/sys_missing_user.conf"
grep -v '^u light-ai-guard ' "$SYSUSERS_CONF" > "$m_sys_missing_user"
expect_fail "mut_sysusers_missing_guard_user" validate_sysusers "$m_sys_missing_user"

m_sys_dup_user="${SCRATCH_DIR}/sys_dup_user.conf"
cp -- "$SYSUSERS_CONF" "$m_sys_dup_user"
printf 'u light-ai-guard     - "light_ai Bio-AI On-Board Safety Guard" /nonexistent /usr/sbin/nologin\n' >> "$m_sys_dup_user"
expect_fail "mut_sysusers_duplicate_guard_user" validate_sysusers "$m_sys_dup_user"

m_sys_extra_user="${SCRATCH_DIR}/sys_extra_user.conf"
cp -- "$SYSUSERS_CONF" "$m_sys_extra_user"
printf 'u light-ai-extra     - "unexpected user" /nonexistent /usr/sbin/nologin\n' >> "$m_sys_extra_user"
expect_fail "mut_sysusers_extra_user" validate_sysusers "$m_sys_extra_user"

m_sys_missing_grp="${SCRATCH_DIR}/sys_missing_grp.conf"
grep -v '^m light-ai-guard ' "$SYSUSERS_CONF" > "$m_sys_missing_grp"
expect_fail "mut_sysusers_missing_guard_group" validate_sysusers "$m_sys_missing_grp"

m_sys_extra_grp="${SCRATCH_DIR}/sys_extra_grp.conf"
cp -- "$SYSUSERS_CONF" "$m_sys_extra_grp"
printf 'm light-ai-guard     video\n' >> "$m_sys_extra_grp"
expect_fail "mut_sysusers_extra_guard_group" validate_sysusers "$m_sys_extra_grp"

m_sys_modified="${SCRATCH_DIR}/sys_modified.conf"
sed 's/light_ai Bio-AI RT Core/light_ai Modified Core/' "$SYSUSERS_CONF" > "$m_sys_modified"
expect_fail "mut_sysusers_modified_existing_line" validate_sysusers "$m_sys_modified"

# 2e. docs/aurora_guard_units.md mutation (missing SPDX)
m_doc_no_spdx="${SCRATCH_DIR}/doc_no_spdx.md"
grep -v 'SPDX-License-Identifier' "$DOC_FILE" > "$m_doc_no_spdx"
expect_fail "mut_doc_missing_spdx" validate_doc "$m_doc_no_spdx"

echo "test_guard_units: ${PASS_COUNT} passed, ${FAIL_COUNT} failed"
[[ "${FAIL_COUNT}" -eq 0 ]]
