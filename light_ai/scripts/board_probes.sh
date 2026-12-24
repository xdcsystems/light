#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# scripts/board_probes.sh
# Runs read-only on-board measurement probes (PR-PROBE-02 learnability_probe
# with decaying synaptic current tau_syn_ms in {2, 5, 10} ms, CPU-only, opt-in)
# via scripts/a76_slot.sh (BUILD_ON_A76=auto|1|0) and writes atomic
# learnability_tau{2,5,10}ms.{json,md} into BOARD_PROBE_OUT_DIR.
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
TRIALS="${PROBE_TRIALS:-100}"
WARMUP_TICKS="${PROBE_WARMUP_TICKS:-1000}"
TICKS_PER_TRIAL="${PROBE_TICKS_PER_TRIAL:-400}"
TAU_LIST="${PROBE_TAU_SYN_LIST:-2 5 10}"

TMP_JSON=""
TMP_MD=""

cleanup() {
    rm -f "$TMP_JSON" "$TMP_MD"
}
trap cleanup EXIT

HEAD_SHA="$(git -C "$PROJ_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
RUN_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
ARCH="$(uname -m)"

for TAU in $TAU_LIST; do
    TAU_TAG="${TAU//./p}"
    OUT_JSON="$OUT_DIR/learnability_tau${TAU_TAG}ms.json"
    OUT_MD="$OUT_DIR/learnability_tau${TAU_TAG}ms.md"

    TMP_JSON="$(mktemp "$OUT_DIR/.learnability_tau${TAU_TAG}ms.json.XXXXXX")"
    TMP_MD="$(mktemp "$OUT_DIR/.learnability_tau${TAU_TAG}ms.md.XXXXXX")"

    {
        printf '# PR-PROBE-02 On-Board Learnability Probe Report (tau_syn_ms=%s ms)\n\n' "$TAU"
        printf -- '- Timestamp (UTC): `%s`\n' "$RUN_UTC"
        printf -- '- Architecture: `%s`\n' "$ARCH"
        printf -- '- Git HEAD: `%s`\n' "$HEAD_SHA"
        printf -- '- Synaptic Decay (`tau_syn_ms`): `%s` ms (CPU-only, opt-in; production default OFF)\n' "$TAU"
        printf -- '- Seed: `%s` (in-memory gen-0 copy; A/B slots untouched)\n' "$GEN0_SEED"
        printf -- '- Trials: `%s`, Warmup Ticks: `%s`, Measure Ticks/Trial: `%s`\n' \
            "$TRIALS" "$WARMUP_TICKS" "$TICKS_PER_TRIAL"
        printf -- '- A76 Pinning (`BUILD_ON_A76`): `%s`\n\n' "${BUILD_ON_A76:-0}"
        printf '```text\n'
        ${LAUNCH:+"$LAUNCH"} "$PROBE_BIN" \
            --seed "$GEN0_SEED" \
            --trials "$TRIALS" \
            --warmup-ticks "$WARMUP_TICKS" \
            --ticks-per-trial "$TICKS_PER_TRIAL" \
            --tau-syn-ms "$TAU" \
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
done
