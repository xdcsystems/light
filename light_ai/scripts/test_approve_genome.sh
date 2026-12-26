#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# scripts/test_approve_genome.sh
# End-to-end shell test for scripts/approve_genome.sh (T16/T20/T21, B2/B4).

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
APPROVE_SH="${SCRIPT_DIR}/approve_genome.sh"
TMP_ROOT="$(mktemp -d)"

cleanup() {
    if [[ -d "${TMP_ROOT}" ]]; then
        chmod -R u+w -- "${TMP_ROOT}" 2>/dev/null || true
        rm -rf -- "${TMP_ROOT}" || true
    fi
}
trap cleanup EXIT

PASS=0
FAIL=0

assert_ok() {
    local label="$1"
    shift
    if "$@"; then
        PASS=$((PASS + 1))
    else
        echo "FAIL: ${label}" >&2
        FAIL=$((FAIL + 1))
    fi
}

assert_fail() {
    local label="$1"
    shift
    if "$@" >/dev/null 2>&1; then
        echo "FAIL (expected non-zero): ${label}" >&2
        FAIL=$((FAIL + 1))
    else
        PASS=$((PASS + 1))
    fi
}

# Build a lightweight mock training_harness --promote binary for standalone shell testing
# (real C++ training_harness --promote is tested exhaustively in test_training_promote_card.cpp).
MOCK_HARNESS="${TMP_ROOT}/mock_training_harness.sh"
MOCK_TRACE="${TMP_ROOT}/mock_trace.log"
cat > "${MOCK_HARNESS}" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
CAND=""
EXP_SHA=""
SLOT_DIR=""
QUARANTINE_DIR=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --promote) CAND="$2"; shift 2 ;;
        --expected-sha256) EXP_SHA="$2"; shift 2 ;;
        --slot-dir) SLOT_DIR="$2"; shift 2 ;;
        --quarantine-slots) QUARANTINE_DIR="$2"; shift 2 ;;
        --session-card|--emmc-backup-dir|--audit-log) shift 2 ;;
        --allow-fresh-slots) shift ;;
        *) exit 2 ;;
    esac
done
if [[ -n "${MOCK_TRACE_FILE:-}" ]]; then
    printf 'promote=%s slot_dir=%s quarantine=%s\n' "${CAND}" "${SLOT_DIR}" "${QUARANTINE_DIR}" >> "${MOCK_TRACE_FILE}"
fi
if [[ -n "${MOCK_REQUIRE_EXISTS:-}" ]]; then
    [[ -f "${MOCK_REQUIRE_EXISTS}" ]] || { echo "ORDER_VIOLATION: ${MOCK_REQUIRE_EXISTS} missing before promote" >&2; exit 11; }
fi
if [[ "${MOCK_FAIL_PROMOTE:-0}" == "1" ]]; then
    echo "MOCK_PROMOTE_FORCED_FAILURE" >&2
    exit 1
fi
ACT_SHA="$(sha256sum -- "${CAND}" | awk '{print $1}')"
[[ "${ACT_SHA}" == "${EXP_SHA}" ]] || exit 1
if [[ -n "${QUARANTINE_DIR}" ]]; then
    mkdir -p -- "${QUARANTINE_DIR}"
    if [[ -f "${SLOT_DIR}/slot_A.bion" ]]; then
        mv -- "${SLOT_DIR}/slot_A.bion" "${QUARANTINE_DIR}/slot_A.bion"
    fi
    if [[ -f "${SLOT_DIR}/slot_B.bion" ]]; then
        mv -- "${SLOT_DIR}/slot_B.bion" "${QUARANTINE_DIR}/slot_B.bion"
    fi
fi
TARGET="${SLOT_DIR}/slot_A.bion"
if [[ -f "${SLOT_DIR}/slot_A.bion" && ! -f "${SLOT_DIR}/slot_B.bion" ]]; then
    TARGET="${SLOT_DIR}/slot_B.bion"
fi
cp -f -- "${CAND}" "${TARGET}"
echo "PROMOTE_OK slot=A generation=1 sha256=${ACT_SHA} crc32c=12345678 path=${TARGET}"
EOF
chmod +x "${MOCK_HARNESS}"

CAND_DIR="${TMP_ROOT}/candidates"
SLOT_DIR="${TMP_ROOT}/bion_ab"
APPROVED_DIR="${TMP_ROOT}/approved_ref"
HOST_DIR="${TMP_ROOT}/host_backup"
MANIFEST="${TMP_ROOT}/etc/approved_genome.sha256"
mkdir -p "${CAND_DIR}" "${SLOT_DIR}" "${APPROVED_DIR}" "${HOST_DIR}"

CAND_FILE="${CAND_DIR}/candidate_phase0_gen1.bion"
printf 'AURORA_TEST_GENOME_PAYLOAD_V15_GEN1' > "${CAND_FILE}"
CAND_SHA="$(sha256sum -- "${CAND_FILE}" | awk '{print $1}')"
CARD_FILE="${CAND_FILE}.card"
cat > "${CARD_FILE}" <<EOF
format=1
kind=session
phase=0
mode=phase0
seed=0
base_generation=0
result_generation=1
base_sha256=${CAND_SHA}
base_crc32c=00000000
lesson_sha256=none
result_sha256=${CAND_SHA}
result_crc32c=12345678
EOF

# 1. Wrong SHA-256 must fail closed
WRONG_SHA="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
assert_fail "reject wrong SHA-256" \
    bash "${APPROVE_SH}" --candidate "${CAND_FILE}" --expected-sha256 "${WRONG_SHA}" \
    --slot-dir "${SLOT_DIR}" --approved-dir "${APPROVED_DIR}" --manifest "${MANIFEST}" \
    --harness-bin "${MOCK_HARNESS}" --allow-fresh-slots

# 2. --approved-dir inside --slot-dir must fail closed (T21)
assert_fail "reject approved-dir inside slot-dir" \
    bash "${APPROVE_SH}" --candidate "${CAND_FILE}" --expected-sha256 "${CAND_SHA}" \
    --slot-dir "${SLOT_DIR}" --approved-dir "${SLOT_DIR}/sub" --manifest "${MANIFEST}" \
    --harness-bin "${MOCK_HARNESS}" --allow-fresh-slots

# 3. Strict B4 order: reference copy + host copy exist BEFORE training_harness --promote runs
REF_FILE="${APPROVED_DIR}/approved_gen1_${CAND_SHA:0:12}.bion"
HOST_FILE="${HOST_DIR}/approved_gen1_${CAND_SHA:0:12}.bion"
OUT="$(MOCK_REQUIRE_EXISTS="${REF_FILE}" MOCK_TRACE_FILE="${MOCK_TRACE}" \
    bash "${APPROVE_SH}" --candidate "${CAND_FILE}" --expected-sha256 "${CAND_SHA}" \
    --slot-dir "${SLOT_DIR}" --approved-dir "${APPROVED_DIR}" --manifest "${MANIFEST}" \
    --session-card "${CARD_FILE}" --host-copy-dir "${HOST_DIR}" \
    --harness-bin "${MOCK_HARNESS}" --allow-fresh-slots)"
assert_ok "approve output starts with APPROVE_OK (B4 order verified)" test "${OUT%% *}" = "APPROVE_OK"
assert_ok "manifest passes sha256sum --check --strict" sha256sum --check --strict -- "${MANIFEST}"
assert_ok "reference copy exists" test -f "${REF_FILE}"
assert_ok "reference card exists" test -f "${REF_FILE}.card"
assert_ok "host copy exists" test -f "${HOST_FILE}"
PERM="$(stat -c '%a' -- "${REF_FILE}")"
assert_ok "reference copy mode is 444" test "${PERM}" = "444"

# 4. B2: --restore passes --quarantine-slots to training_harness and restores cleanly
Q_DIR="${TMP_ROOT}/quarantine_restore"
RESTORE_OUT="$(MOCK_TRACE_FILE="${MOCK_TRACE}" \
    bash "${APPROVE_SH}" --restore --reference "${REF_FILE}" --expected-sha256 "${CAND_SHA}" \
    --slot-dir "${SLOT_DIR}" --quarantine-slots "${Q_DIR}" --manifest "${MANIFEST}" \
    --harness-bin "${MOCK_HARNESS}" --allow-fresh-slots)"
assert_ok "restore output starts with RESTORE_OK" test "${RESTORE_OUT%% *}" = "RESTORE_OK"
assert_ok "restore passed --quarantine-slots to harness" grep -Fq "quarantine=${Q_DIR}" -- "${MOCK_TRACE}"
assert_ok "restore quarantined previous slot_A.bion" test -f "${Q_DIR}/slot_A.bion"
assert_ok "manifest passes after restore" sha256sum --check --strict -- "${MANIFEST}"

# 5. B4: Simulated promote failure leaves reference + host copy intact, slots & manifest untouched,
#    and idempotent retry succeeds when reference SHA-256 matches
RETRY_SLOT="${TMP_ROOT}/retry_slots"
RETRY_APPROVED="${TMP_ROOT}/retry_approved"
RETRY_HOST="${TMP_ROOT}/retry_host"
RETRY_MANIFEST="${TMP_ROOT}/retry_etc/approved_genome.sha256"
mkdir -p "${RETRY_SLOT}" "${RETRY_APPROVED}" "${RETRY_HOST}"
RETRY_REF="${RETRY_APPROVED}/approved_gen1_${CAND_SHA:0:12}.bion"
RETRY_HOST_REF="${RETRY_HOST}/approved_gen1_${CAND_SHA:0:12}.bion"

assert_fail "simulated promote failure returns non-zero" \
    env MOCK_FAIL_PROMOTE=1 bash "${APPROVE_SH}" --candidate "${CAND_FILE}" --expected-sha256 "${CAND_SHA}" \
    --slot-dir "${RETRY_SLOT}" --approved-dir "${RETRY_APPROVED}" --host-copy-dir "${RETRY_HOST}" \
    --manifest "${RETRY_MANIFEST}" --session-card "${CARD_FILE}" \
    --harness-bin "${MOCK_HARNESS}" --allow-fresh-slots
assert_ok "reference copy created before failed promote" test -f "${RETRY_REF}"
assert_ok "host copy created before failed promote" test -f "${RETRY_HOST_REF}"
assert_ok "slot dir untouched on failed promote" test ! -f "${RETRY_SLOT}/slot_A.bion"
assert_ok "manifest not written on failed promote" test ! -f "${RETRY_MANIFEST}"

RETRY_OUT="$(bash "${APPROVE_SH}" --candidate "${CAND_FILE}" --expected-sha256 "${CAND_SHA}" \
    --slot-dir "${RETRY_SLOT}" --approved-dir "${RETRY_APPROVED}" --host-copy-dir "${RETRY_HOST}" \
    --manifest "${RETRY_MANIFEST}" --session-card "${CARD_FILE}" \
    --harness-bin "${MOCK_HARNESS}" --allow-fresh-slots)"
assert_ok "idempotent retry succeeds on matching SHA-256" test "${RETRY_OUT%% *}" = "APPROVE_OK"
assert_ok "idempotent retry writes valid manifest" sha256sum --check --strict -- "${RETRY_MANIFEST}"

# 6. B4: Existing reference copy with DIFFERENT SHA-256 must fail closed without modifying ref or slots
MISMATCH_SLOT="${TMP_ROOT}/mismatch_slots"
MISMATCH_APPROVED="${TMP_ROOT}/mismatch_approved"
MISMATCH_MANIFEST="${TMP_ROOT}/mismatch_etc/approved_genome.sha256"
mkdir -p "${MISMATCH_SLOT}" "${MISMATCH_APPROVED}"
MISMATCH_REF="${MISMATCH_APPROVED}/approved_gen1_${CAND_SHA:0:12}.bion"
printf 'CORRUPTED_DIFFERENT_PAYLOAD' > "${MISMATCH_REF}"
chmod 0444 -- "${MISMATCH_REF}"
ORIG_MISMATCH_SHA="$(sha256sum -- "${MISMATCH_REF}" | awk '{print $1}')"

assert_fail "reject existing reference copy with mismatched SHA-256" \
    bash "${APPROVE_SH}" --candidate "${CAND_FILE}" --expected-sha256 "${CAND_SHA}" \
    --slot-dir "${MISMATCH_SLOT}" --approved-dir "${MISMATCH_APPROVED}" \
    --manifest "${MISMATCH_MANIFEST}" --session-card "${CARD_FILE}" \
    --harness-bin "${MOCK_HARNESS}" --allow-fresh-slots
AFTER_MISMATCH_SHA="$(sha256sum -- "${MISMATCH_REF}" | awk '{print $1}')"
assert_ok "mismatched reference file left untouched" test "${ORIG_MISMATCH_SHA}" = "${AFTER_MISMATCH_SHA}"
assert_ok "slot dir untouched on mismatched reference" test ! -f "${MISMATCH_SLOT}/slot_A.bion"
assert_ok "manifest not written on mismatched reference" test ! -f "${MISMATCH_MANIFEST}"

echo "test_approve_genome.sh: ${PASS} passed, ${FAIL} failed"
[[ "${FAIL}" -eq 0 ]]
