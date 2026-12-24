#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# scripts/board_probes.sh
# Runs read-only on-board measurement probe (PR-PROBE-04: CPU-only situational-context
# Basal Ganglia P4 probe across 20 fixed seeds + controls + P4_LEGACY; P1-P3 skipped)
# via scripts/a76_slot.sh (BUILD_ON_A76=auto|1|0) and writes atomic
# p4_context.{json,md} into BOARD_PROBE_OUT_DIR
# (collected by bridge as probe_p4_context.{json,md}).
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

OUT_JSON="$OUT_DIR/p4_context.json"
OUT_MD="$OUT_DIR/p4_context.md"

TMP_JSON="$(mktemp "$OUT_DIR/.p4_context.json.XXXXXX")"
TMP_MD="$(mktemp "$OUT_DIR/.p4_context.md.XXXXXX")"

{
    printf '# PR-PROBE-04 On-Board Situational-Context P4 Probe Report\n\n'
    printf -- '- Timestamp (UTC): `%s`\n' "$RUN_UTC"
    printf -- '- Architecture: `%s`\n' "$ARCH"
    printf -- '- Git HEAD: `%s`\n' "$HEAD_SHA"
    printf -- '- Scope: CPU-only, probe-only (P4 context + controls + P4_LEGACY; P1-P3 skipped; BgState=208B unchanged)\n'
    printf -- '- A76 Pinning (`BUILD_ON_A76`): `%s`\n\n' "${BUILD_ON_A76:-0}"
    printf '```text\n'
    ${LAUNCH:+"$LAUNCH"} "$PROBE_BIN" \
        --p4-context-only \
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
