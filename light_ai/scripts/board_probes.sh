#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# scripts/board_probes.sh
# Runs read-only on-board measurement probes (PR-PROBE-01 learnability_probe)
# and writes bounded Markdown results into BOARD_PROBE_OUT_DIR for CoolPi Bridge v4.3.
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

GEN0_SEED="${PROBE_GEN0_SEED:-0x2026122400000001}"
TRIALS="${PROBE_TRIALS:-100}"
TICKS_PER_TRIAL="${PROBE_TICKS_PER_TRIAL:-50}"
OUT_FILE="$OUT_DIR/learnability_probe_gen0.md"
TMP_FILE="$(mktemp "$OUT_DIR/.learnability_probe_gen0.XXXXXX")"

cleanup() {
    rm -f "$TMP_FILE"
}
trap cleanup EXIT

HEAD_SHA="$(git -C "$PROJ_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
RUN_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
ARCH="$(uname -m)"

{
    printf '# PR-PROBE-01 On-Board Learnability Probe Report\n\n'
    printf -- '- Timestamp (UTC): `%s`\n' "$RUN_UTC"
    printf -- '- Architecture: `%s`\n' "$ARCH"
    printf -- '- Git HEAD: `%s`\n' "$HEAD_SHA"
    printf -- '- Seed: `%s` (in-memory gen-0 copy; A/B slots untouched)\n' "$GEN0_SEED"
    printf -- '- Trials: `%s`, Ticks/Trial: `%s`\n\n' "$TRIALS" "$TICKS_PER_TRIAL"
    printf '```text\n'
    "$PROBE_BIN" --seed "$GEN0_SEED" --trials "$TRIALS" --ticks-per-trial "$TICKS_PER_TRIAL"
    printf '```\n'
} > "$TMP_FILE"

mv -f "$TMP_FILE" "$OUT_FILE"
echo "board_probes: wrote $OUT_FILE ($(wc -c < "$OUT_FILE") bytes)"
