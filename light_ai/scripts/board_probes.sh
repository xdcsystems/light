#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# scripts/board_probes.sh
# Runs read-only on-board measurement probes (PR-PROBE-03: Variant V g_axial=1.0 + async
# and Variant G OU noise 0.5 nA + async at tau_syn_ms=5 ms, CPU-only, opt-in)
# via scripts/a76_slot.sh (BUILD_ON_A76=auto|1|0) and writes atomic
# learnability_gax1_async.{json,md} and learnability_noise_async.{json,md}
# into BOARD_PROBE_OUT_DIR (collected by bridge as probe_learnability_*.{json,md}).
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
TAU_MS="${PROBE_TAU_SYN_MS:-5}"
EXTRA_SEEDS="${PROBE_EXTRA_SEEDS:-0x1111111111111111,0x2222222222222222,0x3333333333333333}"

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

run_variant() {
    local name="$1"
    local title="$2"
    local mode_desc="$3"
    shift 3

    local out_json="$OUT_DIR/${name}.json"
    local out_md="$OUT_DIR/${name}.md"

    TMP_JSON="$(mktemp "$OUT_DIR/.${name}.json.XXXXXX")"
    TMP_MD="$(mktemp "$OUT_DIR/.${name}.md.XXXXXX")"

    {
        printf '# PR-PROBE-03 On-Board Learnability Probe Report (%s)\n\n' "$title"
        printf -- '- Timestamp (UTC): `%s`\n' "$RUN_UTC"
        printf -- '- Architecture: `%s`\n' "$ARCH"
        printf -- '- Git HEAD: `%s`\n' "$HEAD_SHA"
        printf -- '- Mode: %s\n' "$mode_desc"
        printf -- '- Synaptic Decay (`tau_syn_ms`): `%s` ms (CPU-only, opt-in)\n' "$TAU_MS"
        printf -- '- Seed: `%s` (in-memory gen-0 copy; A/B slots untouched)\n' "$GEN0_SEED"
        printf -- '- Extra Seeds (P1+P2 at 6 nA): `%s`\n' "$EXTRA_SEEDS"
        printf -- '- Trials: `%s`, Warmup Ticks: `%s`, Measure Ticks/Trial: `%s`\n' \
            "$TRIALS" "$WARMUP_TICKS" "$TICKS_PER_TRIAL"
        printf -- '- A76 Pinning (`BUILD_ON_A76`): `%s`\n\n' "${BUILD_ON_A76:-0}"
        printf '```text\n'
        ${LAUNCH:+"$LAUNCH"} "$PROBE_BIN" \
            --seed "$GEN0_SEED" \
            --trials "$TRIALS" \
            --warmup-ticks "$WARMUP_TICKS" \
            --ticks-per-trial "$TICKS_PER_TRIAL" \
            --tau-syn-ms "$TAU_MS" \
            --extra-seeds "$EXTRA_SEEDS" \
            --commit "$HEAD_SHA" \
            --json-out "$TMP_JSON" \
            "$@"
        printf '```\n'
    } > "$TMP_MD"

    chmod 0644 "$TMP_JSON" "$TMP_MD"
    mv -f "$TMP_JSON" "$out_json"
    mv -f "$TMP_MD" "$out_md"
    TMP_JSON=""
    TMP_MD=""
    echo "board_probes: wrote $out_json ($(wc -c < "$out_json") bytes) and $out_md ($(wc -c < "$out_md") bytes)"
}

run_variant \
    "learnability_gax1_async" \
    "Variant V: g_axial=1.0 + async input, tau_syn_ms=${TAU_MS} ms" \
    "g_axial=1.0, async_input=ON (spread=+-0.30, max_delay=5.0 ms), OU_noise=OFF" \
    --g-axial 1.0 \
    --async-input \
    --async-spread 0.30 \
    --async-max-delay-ms 5.0

run_variant \
    "learnability_noise_async" \
    "Variant G: OU noise 0.5 nA + async input, g_axial=0.25, tau_syn_ms=${TAU_MS} ms" \
    "g_axial=0.25, async_input=ON (spread=+-0.30, max_delay=5.0 ms), OU_noise=ON (sigma=0.5 nA, tau_corr=5.0 ms, upd=10 ticks, pre=200 ticks)" \
    --g-axial 0.25 \
    --async-input \
    --async-spread 0.30 \
    --async-max-delay-ms 5.0 \
    --noise-sigma-na 0.5 \
    --noise-tau-ms 5.0 \
    --noise-update-ticks 10 \
    --noise-pre-ticks 200
