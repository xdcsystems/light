#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# scripts/approve_genome.sh
# T16/T20/T21: Operator-driven genome approval and manual A/B slot restoration.
#
# Approves a verified candidate .bion file in strict fail-safe order:
#   1. Verifies candidate byte-level SHA-256 against --expected-sha256 via sha256sum,
#      checks optional session card, and ensures --approved-dir is strictly outside --slot-dir (T21).
#   2. Stores read-only (0444, root-owned when run as root, optional chattr +i) reference copy
#      in --approved-dir and optional host backup in --host-copy-dir, verifying SHA-256.
#      Idempotent retry: if a destination already exists with the exact same SHA-256, reuses it;
#      if SHA-256 differs, fails closed without touching existing files or A/B slots.
#   3. Promotes candidate into the inactive A/B slot via training_harness --promote (T16),
#      passing --quarantine-slots <dir> when requested (or always on --restore).
#   4. Writes approved_genome.sha256 atomically containing BOTH the active slot and reference copy,
#      then validates it with `sha256sum --check --strict` (ExecStartPre parity).

set -euo pipefail

TMP_FILES=()
cleanup() {
    local f
    for f in "${TMP_FILES[@]:-}"; do
        if [[ -n "${f}" && -e "${f}" ]]; then
            rm -f -- "${f}" || true
        fi
    done
}
trap cleanup EXIT

usage() {
    cat >&2 <<'EOF'
Usage:
  approve_genome.sh --candidate <candidate.bion> --expected-sha256 <64hex> \
                    --slot-dir <bion_ab_dir> --approved-dir <ref_dir_outside_slots> \
                    --manifest <approved_genome.sha256> [--harness-bin <path>] \
                    [--session-card <card_file>] [--host-copy-dir <dir>] \
                    [--quarantine-slots <dir>] [--emmc-backup-dir <dir>] \
                    [--audit-log <path>] [--allow-fresh-slots] [--immutable]

  approve_genome.sh --restore --reference <approved_copy.bion> --expected-sha256 <64hex> \
                    --slot-dir <bion_ab_dir> --manifest <approved_genome.sha256> \
                    [--quarantine-slots <dir>] [--harness-bin <path>] \
                    [--session-card <card_file>] [--emmc-backup-dir <dir>] \
                    [--audit-log <path>] [--allow-fresh-slots]
EOF
}

die() {
    echo "approve_genome.sh: ERROR: $*" >&2
    exit 1
}

is_valid_sha256() {
    [[ "$1" =~ ^[0-9a-f]{64}$ ]]
}

compute_sha256() {
    local file="$1"
    local line
    line="$(sha256sum -- "${file}")"
    printf '%s' "${line%% *}"
}

canon_dir() {
    local d="$1"
    mkdir -p -- "${d}"
    (cd -- "${d}" && pwd -P)
}

is_same_or_child_dir() {
    local child="$1"
    local parent="$2"
    [[ "${child}" == "${parent}" || "${child}" == "${parent}/"* ]]
}

check_dir_outside_slots() {
    local label="$1"
    local dir_real="$2"
    local slot_real="$3"
    if is_same_or_child_dir "${dir_real}" "${slot_real}" || \
       is_same_or_child_dir "${slot_real}" "${dir_real}"; then
        die "${label} (${dir_real}) must be strictly outside --slot-dir (${slot_real})"
    fi
}

extract_card_generation() {
    local card="$1"
    local line
    line="$(grep -E '^result_generation=[0-9]+$' -- "${card}" | head -n 1 || true)"
    [[ -n "${line}" ]] || die "session card missing numeric result_generation: ${card}"
    printf '%s' "${line#result_generation=}"
}

copy_readonly_verified() {
    local src="$1"
    local dst="$2"
    local expected_sha="$3"
    local dst_dir
    dst_dir="$(dirname -- "${dst}")"
    if [[ -e "${dst}" ]]; then
        [[ -f "${dst}" && ! -L "${dst}" ]] || die "existing destination is not a regular non-symlink file: ${dst}"
        local existing_sha
        existing_sha="$(compute_sha256 "${dst}")"
        if [[ "${existing_sha}" == "${expected_sha}" ]]; then
            echo "approve_genome.sh: reusing verified existing copy: ${dst}" >&2
            return 0
        fi
        die "destination already exists with mismatched SHA-256 (${existing_sha} != ${expected_sha}): ${dst}"
    fi
    local tmp
    tmp="$(mktemp "${dst_dir}/.approve_tmp.XXXXXX")"
    TMP_FILES+=("${tmp}")
    cp -- "${src}" "${tmp}"
    if [[ "$(id -u)" -eq 0 ]]; then
        chown root:root -- "${tmp}"
    fi
    chmod 0444 -- "${tmp}"
    sync -- "${tmp}" 2>/dev/null || true
    ln -- "${tmp}" "${dst}"
    rm -f -- "${tmp}"
    local actual_sha
    actual_sha="$(compute_sha256 "${dst}")"
    if [[ "${actual_sha}" != "${expected_sha}" ]]; then
        die "post-copy SHA-256 mismatch on ${dst}"
    fi
}

write_manifest_atomic() {
    local manifest="$1"
    local expected_sha="$2"
    local slot_path="$3"
    local ref_path="$4"
    local mdir
    mdir="$(dirname -- "${manifest}")"
    mkdir -p -- "${mdir}"
    local tmp
    tmp="$(mktemp "${mdir}/.manifest_tmp.XXXXXX")"
    TMP_FILES+=("${tmp}")
    printf '%s  %s\n%s  %s\n' "${expected_sha}" "${slot_path}" "${expected_sha}" "${ref_path}" > "${tmp}"
    if [[ "$(id -u)" -eq 0 ]]; then
        chown root:root -- "${tmp}"
    fi
    chmod 0444 -- "${tmp}"
    mv -f -- "${tmp}" "${manifest}"
    sha256sum --check --strict -- "${manifest}" >/dev/null
}

RESTORE_MODE=0
CANDIDATE=""
REFERENCE=""
EXPECTED_SHA=""
SLOT_DIR=""
APPROVED_DIR=""
MANIFEST=""
HARNESS_BIN="training_harness"
SESSION_CARD=""
HOST_COPY_DIR=""
QUARANTINE_SLOTS_DIR=""
EMMC_BACKUP_DIR=""
AUDIT_LOG=""
ALLOW_FRESH_SLOTS=0
SET_IMMUTABLE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --restore)
            RESTORE_MODE=1
            shift
            ;;
        --candidate)
            [[ $# -ge 2 ]] || { usage; exit 2; }
            CANDIDATE="$2"
            shift 2
            ;;
        --reference)
            [[ $# -ge 2 ]] || { usage; exit 2; }
            REFERENCE="$2"
            shift 2
            ;;
        --expected-sha256)
            [[ $# -ge 2 ]] || { usage; exit 2; }
            EXPECTED_SHA="$2"
            shift 2
            ;;
        --slot-dir)
            [[ $# -ge 2 ]] || { usage; exit 2; }
            SLOT_DIR="$2"
            shift 2
            ;;
        --approved-dir)
            [[ $# -ge 2 ]] || { usage; exit 2; }
            APPROVED_DIR="$2"
            shift 2
            ;;
        --manifest)
            [[ $# -ge 2 ]] || { usage; exit 2; }
            MANIFEST="$2"
            shift 2
            ;;
        --harness-bin)
            [[ $# -ge 2 ]] || { usage; exit 2; }
            HARNESS_BIN="$2"
            shift 2
            ;;
        --session-card)
            [[ $# -ge 2 ]] || { usage; exit 2; }
            SESSION_CARD="$2"
            shift 2
            ;;
        --host-copy-dir)
            [[ $# -ge 2 ]] || { usage; exit 2; }
            HOST_COPY_DIR="$2"
            shift 2
            ;;
        --quarantine-slots)
            [[ $# -ge 2 ]] || { usage; exit 2; }
            QUARANTINE_SLOTS_DIR="$2"
            shift 2
            ;;
        --emmc-backup-dir)
            [[ $# -ge 2 ]] || { usage; exit 2; }
            EMMC_BACKUP_DIR="$2"
            shift 2
            ;;
        --audit-log)
            [[ $# -ge 2 ]] || { usage; exit 2; }
            AUDIT_LOG="$2"
            shift 2
            ;;
        --allow-fresh-slots)
            ALLOW_FRESH_SLOTS=1
            shift
            ;;
        --immutable)
            SET_IMMUTABLE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "approve_genome.sh: unknown argument: $1" >&2
            usage
            exit 2
            ;;
    esac
done

is_valid_sha256 "${EXPECTED_SHA}" || die "--expected-sha256 must be 64 lowercase hex characters"
[[ -n "${SLOT_DIR}" ]] || die "--slot-dir is required"
[[ -n "${MANIFEST}" ]] || die "--manifest is required"
command -v sha256sum >/dev/null 2>&1 || die "sha256sum not found in PATH"
[[ -x "${HARNESS_BIN}" ]] || command -v "${HARNESS_BIN}" >/dev/null 2>&1 || die "training_harness binary not executable: ${HARNESS_BIN}"

SLOT_DIR_REAL="$(canon_dir "${SLOT_DIR}")"

SOURCE_BION="${CANDIDATE}"
if [[ "${RESTORE_MODE}" -eq 1 ]]; then
    [[ -n "${REFERENCE}" ]] || die "--restore requires --reference <approved_copy.bion>"
    SOURCE_BION="${REFERENCE}"
else
    [[ -n "${CANDIDATE}" ]] || die "--candidate is required"
    [[ -n "${APPROVED_DIR}" ]] || die "--approved-dir is required"
fi

[[ -f "${SOURCE_BION}" && ! -L "${SOURCE_BION}" ]] || die "source .bion must be a regular non-symlink file: ${SOURCE_BION}"

ACTUAL_SHA="$(compute_sha256 "${SOURCE_BION}")"
if [[ "${ACTUAL_SHA}" != "${EXPECTED_SHA}" ]]; then
    die "SHA-256 mismatch for ${SOURCE_BION}: expected ${EXPECTED_SHA}, got ${ACTUAL_SHA}"
fi

CARD_GEN=""
if [[ -n "${SESSION_CARD}" ]]; then
    [[ -f "${SESSION_CARD}" && ! -L "${SESSION_CARD}" ]] || die "session card not found: ${SESSION_CARD}"
    if ! grep -Fxq "result_sha256=${EXPECTED_SHA}" -- "${SESSION_CARD}"; then
        die "session card result_sha256 does not match --expected-sha256"
    fi
    CARD_GEN="$(extract_card_generation "${SESSION_CARD}")"
fi

SHORT_SHA="${EXPECTED_SHA:0:12}"
REF_PATH=""
QUARANTINE_DIR_REAL=""

if [[ "${RESTORE_MODE}" -eq 1 ]]; then
    REF_DIR_REAL="$(cd -- "$(dirname -- "${REFERENCE}")" && pwd -P)"
    REF_PATH="${REF_DIR_REAL}/$(basename -- "${REFERENCE}")"
    if [[ -n "${QUARANTINE_SLOTS_DIR}" ]]; then
        QUARANTINE_DIR_REAL="$(canon_dir "${QUARANTINE_SLOTS_DIR}")"
    else
        QUARANTINE_DIR_REAL="$(canon_dir "${REF_DIR_REAL}/quarantine/restore_$(date -u +%Y%m%dT%H%M%SZ)_$$")"
    fi
    check_dir_outside_slots "--quarantine-slots" "${QUARANTINE_DIR_REAL}" "${SLOT_DIR_REAL}"
else
    APPROVED_DIR_REAL="$(canon_dir "${APPROVED_DIR}")"
    check_dir_outside_slots "--approved-dir" "${APPROVED_DIR_REAL}" "${SLOT_DIR_REAL}"
    if [[ -n "${QUARANTINE_SLOTS_DIR}" ]]; then
        QUARANTINE_DIR_REAL="$(canon_dir "${QUARANTINE_SLOTS_DIR}")"
        check_dir_outside_slots "--quarantine-slots" "${QUARANTINE_DIR_REAL}" "${SLOT_DIR_REAL}"
    fi

    # Step 1 (B4): Reference copy + optional host copy + SHA-256 verification BEFORE touching A/B slots.
    if [[ -n "${CARD_GEN}" ]]; then
        REF_BASENAME="approved_gen${CARD_GEN}_${SHORT_SHA}.bion"
    else
        REF_BASENAME="approved_${SHORT_SHA}.bion"
    fi
    REF_PATH="${APPROVED_DIR_REAL}/${REF_BASENAME}"
    copy_readonly_verified "${SOURCE_BION}" "${REF_PATH}" "${EXPECTED_SHA}"

    if [[ -n "${SESSION_CARD}" ]]; then
        CARD_SHA="$(compute_sha256 "${SESSION_CARD}")"
        copy_readonly_verified "${SESSION_CARD}" "${REF_PATH}.card" "${CARD_SHA}"
    fi

    if [[ "${SET_IMMUTABLE}" -eq 1 ]]; then
        command -v chattr >/dev/null 2>&1 || die "chattr not available for --immutable"
        chattr +i -- "${REF_PATH}" || die "chattr +i failed on ${REF_PATH}"
    fi

    if [[ -n "${HOST_COPY_DIR}" ]]; then
        HOST_DIR_REAL="$(canon_dir "${HOST_COPY_DIR}")"
        HOST_REF_PATH="${HOST_DIR_REAL}/${REF_BASENAME}"
        copy_readonly_verified "${SOURCE_BION}" "${HOST_REF_PATH}" "${EXPECTED_SHA}"
        if [[ -n "${SESSION_CARD}" ]]; then
            CARD_SHA="$(compute_sha256 "${SESSION_CARD}")"
            copy_readonly_verified "${SESSION_CARD}" "${HOST_REF_PATH}.card" "${CARD_SHA}"
        fi
    else
        echo "approve_genome.sh: REMINDER (T21): copy ${REF_PATH} to an off-board host backup (sudo can override 0444)." >&2
    fi
fi

# Step 2 (B4/B2): Promote verified candidate/reference into A/B slot.
PROMOTE_CMD=(
    "${HARNESS_BIN}"
    --promote "${SOURCE_BION}"
    --expected-sha256 "${EXPECTED_SHA}"
    --slot-dir "${SLOT_DIR_REAL}"
)
if [[ -n "${QUARANTINE_DIR_REAL}" ]]; then
    PROMOTE_CMD+=(--quarantine-slots "${QUARANTINE_DIR_REAL}")
fi
if [[ -n "${SESSION_CARD}" ]]; then
    PROMOTE_CMD+=(--session-card "${SESSION_CARD}")
fi
if [[ -n "${EMMC_BACKUP_DIR}" ]]; then
    PROMOTE_CMD+=(--emmc-backup-dir "${EMMC_BACKUP_DIR}")
fi
if [[ -n "${AUDIT_LOG}" ]]; then
    PROMOTE_CMD+=(--audit-log "${AUDIT_LOG}")
fi
if [[ "${ALLOW_FRESH_SLOTS}" -eq 1 ]]; then
    PROMOTE_CMD+=(--allow-fresh-slots)
fi

PROMOTE_OUT="$("${PROMOTE_CMD[@]}")"
if [[ "${PROMOTE_OUT}" != PROMOTE_OK\ * ]]; then
    die "unexpected training_harness --promote output: ${PROMOTE_OUT}"
fi

PROMOTED_SLOT_PATH=""
PROMOTED_GEN=""
set -f
IFS=' ' read -r -a promote_tokens <<< "${PROMOTE_OUT}"
set +f
for tok in "${promote_tokens[@]}"; do
    case "${tok}" in
        path=*) PROMOTED_SLOT_PATH="${tok#path=}" ;;
        generation=*) PROMOTED_GEN="${tok#generation=}" ;;
    esac
done
[[ -n "${PROMOTED_SLOT_PATH}" && -f "${PROMOTED_SLOT_PATH}" ]] || die "promoted slot path missing: ${PROMOTE_OUT}"
[[ -n "${PROMOTED_GEN}" ]] || die "promoted generation missing: ${PROMOTE_OUT}"

SLOT_SHA="$(compute_sha256 "${PROMOTED_SLOT_PATH}")"
if [[ "${SLOT_SHA}" != "${EXPECTED_SHA}" ]]; then
    die "promoted slot SHA-256 verification failed: ${PROMOTED_SLOT_PATH}"
fi

# Step 3 (B4): Atomic manifest write + sha256sum --check --strict.
write_manifest_atomic "${MANIFEST}" "${EXPECTED_SHA}" "${PROMOTED_SLOT_PATH}" "${REF_PATH}"

if [[ "${RESTORE_MODE}" -eq 1 ]]; then
    printf "RESTORE_OK generation=%s sha256=%s slot=%s reference=%s quarantine=%s manifest=%s\n" \
        "${PROMOTED_GEN}" "${EXPECTED_SHA}" "${PROMOTED_SLOT_PATH}" "${REF_PATH}" "${QUARANTINE_DIR_REAL}" "${MANIFEST}"
    exit 0
fi

echo "APPROVE_OK generation=${PROMOTED_GEN} sha256=${EXPECTED_SHA} slot=${PROMOTED_SLOT_PATH} reference=${REF_PATH} manifest=${MANIFEST}"
