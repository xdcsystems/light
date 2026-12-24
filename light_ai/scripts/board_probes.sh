#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# scripts/board_probes.sh
# Runs on-board PR-PROBE-06 part 6a CPU STDP x dopamine probe ONLY (in-memory gen-0 copy,
# Variant V: g_axial=1.0, tau_syn_ms=5 ms, async input +-30% / 0-5 ms, bias 6 nA, OU noise OFF;
# P1-P4 skipped) via scripts/a76_slot.sh (BUILD_ON_A76=auto|1|0) and writes atomic
# learnability_p6a_stdp.{json,md} into BOARD_PROBE_OUT_DIR
# (collected by bridge as probe_learnability_p6a_stdp.{json,md}).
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

GEN0_SEED="${PROBE_GEN0_SEED:-0x2026122400000001}"
WARMUP_TICKS="${PROBE_WARMUP_TICKS:-1000}"
TICKS_PER_TRIAL="${PROBE_TICKS_PER_TRIAL:-400}"
TRAIN_PAIRS="${PROBE_P6A_TRAIN_PAIRS:-1000}"
CONTROL_PAIRS="${PROBE_P6A_CONTROL_PAIRS:-200}"
EVAL_TRIALS="${PROBE_P6A_EVAL_TRIALS:-200}"
TIMEOUT_SEC="${PROBE_P6A_TIMEOUT_SEC:-3300}"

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

OUT_JSON="$OUT_DIR/learnability_p6a_stdp.json"
OUT_MD="$OUT_DIR/learnability_p6a_stdp.md"

TMP_JSON="$(mktemp "$OUT_DIR/.learnability_p6a_stdp.json.XXXXXX")"
TMP_MD="$(mktemp "$OUT_DIR/.learnability_p6a_stdp.md.XXXXXX")"

{
    printf '# PR-PROBE-06 Part 6a On-Board CPU STDP x Dopamine Probe Report\n\n'
    printf -- '- Timestamp (UTC): `%s`\n' "$RUN_UTC"
    printf -- '- Architecture: `%s`\n' "$ARCH"
    printf -- '- Git HEAD: `%s`\n' "$HEAD_SHA"
    printf -- '- Mode: CPU-only in-memory gen-0 copy, Variant V (g_axial=1.0, tau_syn_ms=5.0, async +-30%% / 0-5 ms, bias=6.0 nA, OU=OFF)\n'
    printf -- '- Scope: PR-PROBE-06a ONLY (forward %sp, reverse %sp, control da=0 %sp, control gate=0 %sp, silence+RUNAWAY); P1-P4 skipped\n' "$TRAIN_PAIRS" "$TRAIN_PAIRS" "$CONTROL_PAIRS" "$CONTROL_PAIRS"
    printf -- '- Seed: `%s` (in-memory gen-0 copy; A/B slots untouched)\n' "$GEN0_SEED"
    printf -- '- Train Pairs: `%s`, Control Pairs: `%s`, Eval Trials/Sit: `%s`, Timeout: `%s` s\n' \
        "$TRAIN_PAIRS" "$CONTROL_PAIRS" "$EVAL_TRIALS" "$TIMEOUT_SEC"
    printf -- '- A76 Pinning (`BUILD_ON_A76`): `%s`\n\n' "${BUILD_ON_A76:-0}"
    printf '```text\n'
    ${LAUNCH:+"$LAUNCH"} "$PROBE_BIN" \
        --p6a-stdp-only \
        --seed "$GEN0_SEED" \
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
echo "board_probes: wrote $OUT_JSON ($(wc -c < "$OUT_JSON") bytes) and $OUT_MD ($(wc -c < "$OUT_MD") bytes)"
