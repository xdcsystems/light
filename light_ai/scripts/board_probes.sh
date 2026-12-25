#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# scripts/board_probes.sh
# Runs on-board PR-PROBE-06 part 6c (8000 pairs, seed 2) CPU STDP x dopamine probe ONLY
# (in-memory gen-0 copy, Variant V: g_axial=1.0, tau_syn_ms=5 ms, async input +-30% / 0-5 ms,
# bias 6 nA, OU noise OFF; P1-P4 and 6a skipped) via scripts/a76_slot.sh (BUILD_ON_A76=auto|1|0)
# and writes atomic learnability_p6c_stdp_seed2.{json,md} into BOARD_PROBE_OUT_DIR.
# Never writes a seed1 report for a different master seed.
# Prints verdict to console (N2) and keeps exit code 0 when the report is written.
# Never opens, modifies, or writes production A/B slots.
set -euo pipefail

PROJ_ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd -P)"
BUILD_DIR="${BUILD_DIR:-$PROJ_ROOT/build}"
OUT_DIR="${BOARD_PROBE_OUT_DIR:-$BUILD_DIR/board_probes}"
mkdir -p "$OUT_DIR"

PROBE_BIN=""
if [ -x "$BUILD_DIR/learnability_probe" ]; then
    PROBE_BIN="$BUILD_DIR/learnability_probe"
elif [ -x "$BUILD_DIR/tools/learnability_probe" ]; then
    PROBE_BIN="$BUILD_DIR/tools/learnability_probe"
else
    echo "error: learnability_probe binary not found under $BUILD_DIR" >&2
    exit 1
fi

LAUNCH=""
if [ -f "$PROJ_ROOT/scripts/a76_env.sh" ] && [ -x "$PROJ_ROOT/scripts/a76_slot.sh" ]; then
    # shellcheck source=a76_env.sh
    . "$PROJ_ROOT/scripts/a76_env.sh"
    a76_resolve board_probes "$PROJ_ROOT/scripts/a76_slot.sh" || exit $?
fi

PROBE_PART_RAW="${PROBE_PART:-6c}"
PROBE_PART="$(printf '%s' "$PROBE_PART_RAW" | tr '[:upper:]' '[:lower:]' | tr -cd '0-9a-z_-')"
[ -z "$PROBE_PART" ] && PROBE_PART="6c"
GEN0_SEED="${PROBE_GEN0_SEED:-0x2026122400000001}"
MASTER_SEED="${PROBE_MASTER_SEED:-0x1111111111111111}"
WARMUP_TICKS="${PROBE_WARMUP_TICKS:-1000}"
TICKS_PER_TRIAL="${PROBE_TICKS_PER_TRIAL:-400}"
TRAIN_PAIRS="${PROBE_P6B_TRAIN_PAIRS:-8000}"
CONTROL_PAIRS="${PROBE_P6B_CONTROL_PAIRS:-200}"
EVAL_TRIALS="${PROBE_P6B_EVAL_TRIALS:-200}"
TIMEOUT_SEC="${PROBE_P6B_TIMEOUT_SEC:-3300}"

MASTER_SEED_LC="$(printf '%s' "$MASTER_SEED" | tr '[:upper:]' '[:lower:]')"
case "${PROBE_PART}:${MASTER_SEED_LC}" in
    6c:0x1111111111111111)
        SEED_LABEL="Seed 2"
        REPORT_STEM="learnability_p6c_stdp_seed2"
        PROBE_JSON_NAME="PR-PROBE-06c-seed2"
        ;;
    6b:0xa0b1c2d3e4f50617)
        SEED_LABEL="Seed 1"
        REPORT_STEM="learnability_p6b_stdp_seed1"
        PROBE_JSON_NAME="PR-PROBE-06b"
        ;;
    *)
        SAFE_SEED="$(printf '%s' "$MASTER_SEED_LC" | tr -cd '0-9a-fx')"
        [ -z "$SAFE_SEED" ] && SAFE_SEED="custom"
        SEED_LABEL="Custom Seed ${SAFE_SEED}"
        REPORT_STEM="learnability_p${PROBE_PART}_stdp_${SAFE_SEED}"
        PROBE_JSON_NAME="PR-PROBE-0${PROBE_PART}-${SAFE_SEED}"
        ;;
esac

TMP_JSON=""
TMP_MD=""

cleanup() {
    [ -n "$TMP_JSON" ] && rm -f "$TMP_JSON"
    [ -n "$TMP_MD" ] && rm -f "$TMP_MD"
    return 0
}
trap cleanup EXIT

HEAD_SHA="$(git -C "$PROJ_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
RUN_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
ARCH="$(uname -m)"

OUT_JSON="$OUT_DIR/${REPORT_STEM}.json"
OUT_MD="$OUT_DIR/${REPORT_STEM}.md"

TMP_JSON="$(mktemp "$OUT_DIR/.${REPORT_STEM}.json.XXXXXX")"
TMP_MD="$(mktemp "$OUT_DIR/.${REPORT_STEM}.md.XXXXXX")"

{
    printf '# PR-PROBE-06 Part %s On-Board CPU STDP x Dopamine Probe Report (%s pairs, %s)\n\n' \
        "$PROBE_PART" "$TRAIN_PAIRS" "$SEED_LABEL"
    printf -- '- Timestamp (UTC): `%s`\n' "$RUN_UTC"
    printf -- '- Architecture: `%s`\n' "$ARCH"
    printf -- '- Git HEAD: `%s`\n' "$HEAD_SHA"
    printf -- '- Mode: CPU-only in-memory gen-0 copy, Variant V (g_axial=1.0, tau_syn_ms=5.0, async +-30%% / 0-5 ms, bias=6.0 nA, OU=OFF)\n'
    printf -- '- Scope: PR-PROBE-0%s (%s) ONLY (fwd %sp, rev %sp, cp 0/1000/2000/4000/8000, ctrl %sp, silence+RUNAWAY fwd+rev)\n' \
        "$PROBE_PART" "$SEED_LABEL" "$TRAIN_PAIRS" "$TRAIN_PAIRS" "$CONTROL_PAIRS"
    printf -- '- Seeds: gen0=`%s`, master=`%s` (in-memory gen-0 copy; A/B slots untouched)\n' "$GEN0_SEED" "$MASTER_SEED"
    printf -- '- Train Pairs: `%s`, Control Pairs: `%s`, Eval Trials/Sit: `%s`, Timeout: `%s` s\n' \
        "$TRAIN_PAIRS" "$CONTROL_PAIRS" "$EVAL_TRIALS" "$TIMEOUT_SEC"
    printf -- '- A76 Pinning (`BUILD_ON_A76`): `%s`\n\n' "${BUILD_ON_A76:-0}"
    printf '```text\n'
    ${LAUNCH:+"$LAUNCH"} "$PROBE_BIN" \
        --p6b-stdp-only \
        --probe-name "$PROBE_JSON_NAME" \
        --seed "$GEN0_SEED" \
        --master-seed "$MASTER_SEED" \
        --warmup-ticks "$WARMUP_TICKS" \
        --ticks-per-trial "$TICKS_PER_TRIAL" \
        --p6a-train-pairs "$TRAIN_PAIRS" \
        --p6a-control-pairs "$CONTROL_PAIRS" \
        --p6a-eval-trials "$EVAL_TRIALS" \
        --p6a-timeout-sec "$TIMEOUT_SEC" \
        --commit "$HEAD_SHA" \
        --json-out "$TMP_JSON"
    printf '```\n'
} > "$TMP_MD"

chmod 0644 "$TMP_JSON" "$TMP_MD"
mv -f "$TMP_JSON" "$OUT_JSON"
mv -f "$TMP_MD" "$OUT_MD"
TMP_JSON=""
TMP_MD=""

VERDICT_LINE="$(grep -m1 '^verdict=' "$OUT_MD" || echo 'verdict=UNKNOWN')"
echo "board_probes: $VERDICT_LINE"
echo "board_probes: wrote $OUT_JSON ($(wc -c < "$OUT_JSON") bytes) and $OUT_MD ($(wc -c < "$OUT_MD") bytes)"
