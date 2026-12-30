#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Deterministic unit test suite for deploy_voice_opt.sh and convert_rknn_host.sh (zero /tmp writes).
set -euo pipefail
IFS=$'\n\t'

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJ_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEPLOY_SH="${SCRIPT_DIR}/deploy_voice_opt.sh"
CONVERT_SH="${SCRIPT_DIR}/convert_rknn_host.sh"

PASS_COUNT=0
FAIL_COUNT=0
SANDBOX=""

cleanup() {
    local rc=$?
    if [[ -n "$SANDBOX" && -d "$SANDBOX" ]]; then
        rm -rf "$SANDBOX" || true
    fi
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

assert_eq() {
    local name="$1"
    local expected="$2"
    local actual="$3"
    if [[ "$expected" == "$actual" ]]; then
        PASS_COUNT=$((PASS_COUNT + 1))
    else
        printf '[FAIL] %s: expected=%s actual=%s\n' "$name" "$expected" "$actual" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
}

run_expect_rc() {
    local name="$1"
    local expected_rc="$2"
    shift 2
    local actual_rc=0
    set +e
    "$@" >/dev/null 2>&1
    actual_rc=$?
    set -e
    assert_eq "$name" "$expected_rc" "$actual_rc"
}

sha256_of() {
    local digest=""
    IFS=' ' read -r digest _ < <(sha256sum "$1")
    printf '%s' "${digest#\\}"
}

SANDBOX="${PROJ_ROOT}/.test_deploy_rknn_sandbox.$$"
mkdir -p "${SANDBOX}/build/bin" "${SANDBOX}/models" "${SANDBOX}/prefix" "${SANDBOX}/mockbin" "${SANDBOX}/out"

# Build minimal valid ELF binary fixture (or copy system /bin/true).
ELF_SRC="/bin/true"
[[ -f "$ELF_SRC" ]] || ELF_SRC="$(command -v sh)"
cp "$ELF_SRC" "${SANDBOX}/build/bin/light-ai-voice"
chmod 0755 "${SANDBOX}/build/bin/light-ai-voice"
printf 'RKNN_DUMMY_V1' > "${SANDBOX}/models/vocos_decoder_rk3588_fp16.rknn"
printf 'ONNX_DUMMY' > "${SANDBOX}/models/distilhubert_l2.onnx"
printf 'ONNX_VOCOS' > "${SANDBOX}/models/vocos_decoder.onnx"

VOICE_SHA="$(sha256_of "${SANDBOX}/build/bin/light-ai-voice")"
MODEL_SHA="$(sha256_of "${SANDBOX}/models/vocos_decoder_rk3588_fp16.rknn")"

MANIFEST="${SANDBOX}/SHA256SUMS"
cat > "$MANIFEST" <<EOF
${VOICE_SHA}  bin/light-ai-voice
${MODEL_SHA}  models/vocos_decoder_rk3588_fp16.rknn
EOF

# Mock readelf controlled via MOCK_READELF_MODE.
cat > "${SANDBOX}/mockbin/readelf" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
mode="${MOCK_READELF_MODE:-good_rpath}"
if [[ "$1" == "-h" ]]; then
    if [[ "$mode" == "non_elf" ]]; then
        exit 1
    fi
    printf 'ELF Header:\n'
    exit 0
fi
if [[ "$1" == "-d" ]]; then
    case "$mode" in
        good_rpath)
            printf ' 0x000000000000000f (RPATH) Library rpath: [/opt/light_ai/deps/lib]\n'
            ;;
        bad_runpath)
            printf ' 0x000000000000001d (RUNPATH) Library runpath: [/opt/light_ai/deps/lib]\n'
            ;;
        wrong_rpath)
            printf ' 0x000000000000000f (RPATH) Library rpath: [/usr/local/lib]\n'
            ;;
        multi_rpath)
            printf ' 0x000000000000000f (RPATH) Library rpath: [/opt/light_ai/deps/lib]\n'
            printf ' 0x000000000000000f (RPATH) Library rpath: [/evil/lib]\n'
            ;;
        missing_rpath)
            printf ' 0x0000000000000001 (NEEDED) Shared library: [libc.so.6]\n'
            ;;
    esac
    exit 0
fi
exit 1
EOF
chmod 0755 "${SANDBOX}/mockbin/readelf"
export PATH="${SANDBOX}/mockbin:${PATH}"

# T01: Help output and exit 0.
run_expect_rc "t01_deploy_help" 0 "$DEPLOY_SH" --help
run_expect_rc "t02_convert_help" 0 "$CONVERT_SH" --help

# T03: Dry-run deploy succeeds with zero mutation of --prefix.
MOCK_READELF_MODE=good_rpath run_expect_rc "t03_deploy_dry_run" 0 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --build-dir "${SANDBOX}/build" \
    --models-dir "${SANDBOX}/models" --sha256-manifest "$MANIFEST" --dry-run
assert_eq "t03_no_live_bin" "0" "$(test -e "${SANDBOX}/prefix/bin" && echo 1 || echo 0)"
MOCK_READELF_MODE=good_rpath run_expect_rc "t03b_default_is_dry_run" 0 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --build-dir "${SANDBOX}/build" \
    --models-dir "${SANDBOX}/models" --sha256-manifest "$MANIFEST"
assert_eq "t03b_default_no_mutation" "0" "$(test -e "${SANDBOX}/prefix/bin" && echo 1 || echo 0)"
run_expect_rc "t03c_apply_dry_run_mutex" 2 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --build-dir "${SANDBOX}/build" \
    --models-dir "${SANDBOX}/models" --sha256-manifest "$MANIFEST" --apply --dry-run

# T04: Dry-run catches DT_RUNPATH before live deploy.
MOCK_READELF_MODE=bad_runpath run_expect_rc "t04_dry_run_catches_runpath" 3 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --build-dir "${SANDBOX}/build" \
    --models-dir "${SANDBOX}/models" --sha256-manifest "$MANIFEST" --dry-run

# T05: Live atomic deploy succeeds and preserves untouched sibling binaries & models.
mkdir -p "${SANDBOX}/prefix/bin" "${SANDBOX}/prefix/models"
printf '#!/bin/sh\nexit 0\n' > "${SANDBOX}/prefix/bin/light_ai"
chmod 0755 "${SANDBOX}/prefix/bin/light_ai"
printf 'EXISTING_KWS_MODEL' > "${SANDBOX}/prefix/models/kws_mel80_slovo_t96_fp16.rknn"
SIBLING_BIN_SHA="$(sha256_of "${SANDBOX}/prefix/bin/light_ai")"
SIBLING_MODEL_SHA="$(sha256_of "${SANDBOX}/prefix/models/kws_mel80_slovo_t96_fp16.rknn")"

MOCK_READELF_MODE=good_rpath run_expect_rc "t05_deploy_live_with_siblings" 0 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --build-dir "${SANDBOX}/build" \
    --models-dir "${SANDBOX}/models" --sha256-manifest "$MANIFEST" \
    --rollback-dir "${SANDBOX}/prefix/.rb_v1" --apply
assert_eq "t05_live_voice_sha" "$VOICE_SHA" "$(sha256_of "${SANDBOX}/prefix/bin/light-ai-voice")"
assert_eq "t05_live_model_sha" "$MODEL_SHA" "$(sha256_of "${SANDBOX}/prefix/models/vocos_decoder_rk3588_fp16.rknn")"
assert_eq "t05_sibling_bin_preserved" "$SIBLING_BIN_SHA" "$(sha256_of "${SANDBOX}/prefix/bin/light_ai")"
assert_eq "t05_sibling_model_preserved" "$SIBLING_MODEL_SHA" \
    "$(sha256_of "${SANDBOX}/prefix/models/kws_mel80_slovo_t96_fp16.rknn")"

# T06: Reusing an existing --rollback-dir with .prev backups is rejected (exit 3).
MOCK_READELF_MODE=good_rpath run_expect_rc "t06_reject_rollback_collision" 3 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --build-dir "${SANDBOX}/build" \
    --models-dir "${SANDBOX}/models" --sha256-manifest "$MANIFEST" \
    --rollback-dir "${SANDBOX}/prefix/.rb_v1" --apply

# T07-T10: RPATH policy enforcement (RUNPATH, wrong RPATH, multi RPATH, missing RPATH, non-ELF).
MOCK_READELF_MODE=bad_runpath run_expect_rc "t07_reject_runpath" 3 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --build-dir "${SANDBOX}/build" \
    --models-dir "${SANDBOX}/models" --sha256-manifest "$MANIFEST"
MOCK_READELF_MODE=wrong_rpath run_expect_rc "t08_reject_wrong_rpath" 3 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --build-dir "${SANDBOX}/build" \
    --models-dir "${SANDBOX}/models" --sha256-manifest "$MANIFEST"
MOCK_READELF_MODE=multi_rpath run_expect_rc "t09_reject_multi_rpath" 3 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --build-dir "${SANDBOX}/build" \
    --models-dir "${SANDBOX}/models" --sha256-manifest "$MANIFEST"
MOCK_READELF_MODE=missing_rpath run_expect_rc "t10a_reject_missing_rpath" 3 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --build-dir "${SANDBOX}/build" \
    --models-dir "${SANDBOX}/models" --sha256-manifest "$MANIFEST"
MOCK_READELF_MODE=non_elf run_expect_rc "t10b_reject_non_elf" 3 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --build-dir "${SANDBOX}/build" \
    --models-dir "${SANDBOX}/models" --sha256-manifest "$MANIFEST"

# T11: SHA-256 mismatch leaves live v1 completely intact.
printf 'RKNN_V2_CORRUPT' > "${SANDBOX}/models/vocos_decoder_rk3588_fp16.rknn"
MOCK_READELF_MODE=good_rpath run_expect_rc "t11_reject_sha_mismatch" 1 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --build-dir "${SANDBOX}/build" \
    --models-dir "${SANDBOX}/models" --sha256-manifest "$MANIFEST"
assert_eq "t11_v1_preserved" "$MODEL_SHA" "$(sha256_of "${SANDBOX}/prefix/models/vocos_decoder_rk3588_fp16.rknn")"
printf 'RKNN_DUMMY_V1' > "${SANDBOX}/models/vocos_decoder_rk3588_fp16.rknn"

# T12-T15: Manifest attacks (traversal, bin/., duplicate entry, empty/malformed).
printf '%s  ../evil/bin\n' "$VOICE_SHA" > "${SANDBOX}/bad_trav.sha256"
run_expect_rc "t12_reject_traversal" 3 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --build-dir "${SANDBOX}/build" \
    --sha256-manifest "${SANDBOX}/bad_trav.sha256"

printf '%s  bin/.\n' "$VOICE_SHA" > "${SANDBOX}/bad_dot.sha256"
run_expect_rc "t13_reject_bin_dot" 3 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --build-dir "${SANDBOX}/build" \
    --sha256-manifest "${SANDBOX}/bad_dot.sha256"

cat > "${SANDBOX}/bad_dup.sha256" <<EOF
${VOICE_SHA}  bin/light-ai-voice
${VOICE_SHA}  bin/light-ai-voice
EOF
run_expect_rc "t14_reject_duplicate_manifest" 3 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --build-dir "${SANDBOX}/build" \
    --sha256-manifest "${SANDBOX}/bad_dup.sha256"

printf '# comment only\n\n' > "${SANDBOX}/empty.sha256"
run_expect_rc "t15a_reject_empty_manifest" 3 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --build-dir "${SANDBOX}/build" \
    --sha256-manifest "${SANDBOX}/empty.sha256"

printf 'not_a_hash  bin/light-ai-voice\n' > "${SANDBOX}/malformed.sha256"
run_expect_rc "t15b_reject_malformed_manifest" 3 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --build-dir "${SANDBOX}/build" \
    --sha256-manifest "${SANDBOX}/malformed.sha256"

# T16-T18: Banned models (file, symlink, manifest-only) and symlinked source.
mkdir -p "${SANDBOX}/bad_models"
printf 'NO' > "${SANDBOX}/bad_models/Whisper_tiny.rknn"
run_expect_rc "t16a_reject_whisper_file" 3 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --build-dir "${SANDBOX}/build" \
    --models-dir "${SANDBOX}/bad_models" --sha256-manifest "$MANIFEST"
rm -f "${SANDBOX}/bad_models/Whisper_tiny.rknn"

ln -s "${SANDBOX}/models/vocos_decoder_rk3588_fp16.rknn" "${SANDBOX}/bad_models/wavlm_base.rknn"
run_expect_rc "t16b_reject_wavlm_symlink" 3 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --build-dir "${SANDBOX}/build" \
    --models-dir "${SANDBOX}/bad_models" --sha256-manifest "$MANIFEST"
rm -f "${SANDBOX}/bad_models/wavlm_base.rknn"

printf '%s  models/whisper_small.rknn\n' "$MODEL_SHA" > "${SANDBOX}/bad_manifest_banned.sha256"
run_expect_rc "t16c_reject_banned_in_manifest" 3 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --models-dir "${SANDBOX}/models" \
    --sha256-manifest "${SANDBOX}/bad_manifest_banned.sha256"

ln -s "${SANDBOX}/models/vocos_decoder_rk3588_fp16.rknn" "${SANDBOX}/bad_models/vocos_decoder_rk3588_fp16.rknn"
printf '%s  models/vocos_decoder_rk3588_fp16.rknn\n' "$MODEL_SHA" > "${SANDBOX}/sym_src.sha256"
run_expect_rc "t17_reject_symlink_source" 3 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --models-dir "${SANDBOX}/bad_models" \
    --sha256-manifest "${SANDBOX}/sym_src.sha256"

# T18: /tmp and non-canonical //tmp and /var/tmp paths rejected.
run_expect_rc "t18a_reject_tmp_prefix" 3 \
    "$DEPLOY_SH" --prefix "/tmp/bad_opt" --build-dir "${SANDBOX}/build" \
    --models-dir "${SANDBOX}/models" --sha256-manifest "$MANIFEST" --dry-run
run_expect_rc "t18b_reject_noncanon_tmp" 3 \
    "$DEPLOY_SH" --prefix "//tmp/bad_opt" --build-dir "${SANDBOX}/build" \
    --models-dir "${SANDBOX}/models" --sha256-manifest "$MANIFEST" --dry-run
run_expect_rc "t18c_reject_var_tmp_rollback" 3 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --rollback-dir "/var/tmp/rb" \
    --build-dir "${SANDBOX}/build" --models-dir "${SANDBOX}/models" \
    --sha256-manifest "$MANIFEST" --dry-run

# T19-T24: convert_rknn_host.sh policy guards & dry-run.
AURORA_ARCH_OVERRIDE=aarch64 run_expect_rc "t19_convert_reject_aarch64" 3 \
    "$CONVERT_SH" --onnx "${SANDBOX}/models/distilhubert_l2.onnx" \
    --role distilhubert_l2 --out-dir "${SANDBOX}/out" --dry-run
AURORA_ARCH_OVERRIDE=x86_64 run_expect_rc "t20_convert_reject_tmp_out" 3 \
    "$CONVERT_SH" --onnx "${SANDBOX}/models/distilhubert_l2.onnx" \
    --role distilhubert_l2 --out-dir "//tmp/rknn_out" --dry-run
printf 'NO' > "${SANDBOX}/models/WavLM_base.onnx"
AURORA_ARCH_OVERRIDE=x86_64 run_expect_rc "t21_convert_reject_wavlm" 3 \
    "$CONVERT_SH" --onnx "${SANDBOX}/models/WavLM_base.onnx" \
    --role distilhubert_l2 --out-dir "${SANDBOX}/out" --dry-run
rm -f "${SANDBOX}/models/WavLM_base.onnx"
AURORA_ARCH_OVERRIDE=x86_64 run_expect_rc "t22_convert_reject_bad_target" 3 \
    "$CONVERT_SH" --onnx "${SANDBOX}/models/distilhubert_l2.onnx" \
    --role distilhubert_l2 --out-dir "${SANDBOX}/out" --target rk3568 --dry-run
AURORA_ARCH_OVERRIDE=x86_64 run_expect_rc "t23_convert_i8_needs_calib" 2 \
    "$CONVERT_SH" --onnx "${SANDBOX}/models/distilhubert_l2.onnx" \
    --role distilhubert_l2 --out-dir "${SANDBOX}/out" --quant i8 --dry-run
AURORA_ARCH_OVERRIDE=x86_64 run_expect_rc "t24_convert_dry_run_ok" 0 \
    "$CONVERT_SH" --onnx "${SANDBOX}/models/distilhubert_l2.onnx" \
    --role distilhubert_l2 --out-dir "${SANDBOX}/out" --dry-run
AURORA_ARCH_OVERRIDE=x86_64 run_expect_rc "t24b_convert_mhubert147_rd_ok" 0 \
    "$CONVERT_SH" --onnx "${SANDBOX}/models/distilhubert_l2.onnx" \
    --role mhubert147 --out-dir "${SANDBOX}/out" --dry-run
AURORA_ARCH_OVERRIDE=x86_64 run_expect_rc "t24c_convert_hubert_l6_ok" 0 \
    "$CONVERT_SH" --onnx "${SANDBOX}/models/distilhubert_l2.onnx" \
    --role hubert_l6 --out-dir "${SANDBOX}/out" --dry-run

# T25: Mocked python3 end-to-end conversion preserving sibling SHA256SUMS + direct deploy compatibility.
cat > "${SANDBOX}/mockbin/python3" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
[[ "$1" == "-" ]] || exit 91
[[ -f "$2" ]] || exit 92
[[ "$4" == "rk3588" ]] || exit 93
cat >/dev/null
printf 'MOCK_RKNN_FOR_%s' "$(basename "$2")" > "$3"
EOF
chmod 0755 "${SANDBOX}/mockbin/python3"

# On real aarch64/arm64 (CoolPi), verify live guard cannot be bypassed by AURORA_ARCH_OVERRIDE,
# then inject a test-only uname=x86_64 shim for mocked python3 end-to-end SHA256SUMS merge tests.
MOCK_X86_PATH="${PATH}"
REAL_HOST_ARCH="$(uname -m)"
if [[ "$REAL_HOST_ARCH" == "aarch64" || "$REAL_HOST_ARCH" == "arm64" ]]; then
    AURORA_ARCH_OVERRIDE=x86_64 run_expect_rc "t25_0_live_aarch64_guard_unbypassable" 3 \
        "$CONVERT_SH" --onnx "${SANDBOX}/models/distilhubert_l2.onnx" \
        --role distilhubert_l2 --out-dir "${SANDBOX}/out"
    mkdir -p "${SANDBOX}/mockx86"
    printf '#!/usr/bin/env bash\necho x86_64\n' > "${SANDBOX}/mockx86/uname"
    chmod 0755 "${SANDBOX}/mockx86/uname"
    MOCK_X86_PATH="${SANDBOX}/mockx86:${PATH}"
fi

PATH="${MOCK_X86_PATH}" AURORA_ARCH_OVERRIDE=x86_64 run_expect_rc "t25a_convert_first_model" 0 \
    "$CONVERT_SH" --onnx "${SANDBOX}/models/distilhubert_l2.onnx" \
    --role distilhubert_l2 --out-dir "${SANDBOX}/out"
PATH="${MOCK_X86_PATH}" AURORA_ARCH_OVERRIDE=x86_64 run_expect_rc "t25b_convert_second_model" 0 \
    "$CONVERT_SH" --onnx "${SANDBOX}/models/vocos_decoder.onnx" \
    --role vocos --out-dir "${SANDBOX}/out"

assert_eq "t25c_both_rknn_exist" "1" \
    "$(test -f "${SANDBOX}/out/distilhubert_l2_rk3588_fp16.rknn" \
        && test -f "${SANDBOX}/out/vocos_decoder_rk3588_fp16.rknn" && echo 1 || echo 0)"
assert_eq "t25d_sums_has_two_lines" "2" "$(wc -l < "${SANDBOX}/out/SHA256SUMS")"

# T26: Output SHA256SUMS from convert_rknn_host.sh plugs directly into deploy_voice_opt.sh!
MOCK_READELF_MODE=good_rpath run_expect_rc "t26_deploy_converted_models" 0 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/prefix" --models-dir "${SANDBOX}/out" \
    --sha256-manifest "${SANDBOX}/out/SHA256SUMS" --rollback-dir "${SANDBOX}/prefix/.rb_v2" --apply
assert_eq "t26_sibling_bin_still_intact" "$SIBLING_BIN_SHA" "$(sha256_of "${SANDBOX}/prefix/bin/light_ai")"

# T27: Mid-swap rollback restores v1 bin & models when second component swap fails.
mkdir -p "${SANDBOX}/rb_prefix/bin" "${SANDBOX}/rb_prefix/models" "${SANDBOX}/mv_fail_bin"
printf '#!/bin/sh\necho v1\n' > "${SANDBOX}/rb_prefix/bin/light-ai-voice"
chmod 0755 "${SANDBOX}/rb_prefix/bin/light-ai-voice"
printf 'RKNN_LIVE_V1' > "${SANDBOX}/rb_prefix/models/vocos_decoder_rk3588_fp16.rknn"
RB_V1_BIN_SHA="$(sha256_of "${SANDBOX}/rb_prefix/bin/light-ai-voice")"
RB_V1_MOD_SHA="$(sha256_of "${SANDBOX}/rb_prefix/models/vocos_decoder_rk3588_fp16.rknn")"
REAL_MV="$(command -v mv)"
printf '0\n' > "${SANDBOX}/mv_count"
cat > "${SANDBOX}/mv_fail_bin/mv" <<MVEOF
#!/usr/bin/env bash
set -euo pipefail
c=\$(cat "${SANDBOX}/mv_count")
c=\$((c + 1))
printf '%d\n' "\$c" > "${SANDBOX}/mv_count"
if [[ "\$c" -eq 4 ]]; then
    exit 1
fi
exec "${REAL_MV}" "\$@"
MVEOF
chmod 0755 "${SANDBOX}/mv_fail_bin/mv"
PATH="${SANDBOX}/mv_fail_bin:${PATH}" MOCK_READELF_MODE=good_rpath run_expect_rc "t27a_mid_swap_fails" 1 \
    "$DEPLOY_SH" --prefix "${SANDBOX}/rb_prefix" --build-dir "${SANDBOX}/build" \
    --models-dir "${SANDBOX}/models" --sha256-manifest "$MANIFEST" \
    --rollback-dir "${SANDBOX}/rb_prefix/.rb_fail" --apply
assert_eq "t27b_bin_rolled_back_v1" "$RB_V1_BIN_SHA" "$(sha256_of "${SANDBOX}/rb_prefix/bin/light-ai-voice")"
assert_eq "t27c_models_rolled_back_v1" "$RB_V1_MOD_SHA" \
    "$(sha256_of "${SANDBOX}/rb_prefix/models/vocos_decoder_rk3588_fp16.rknn")"
assert_eq "t27d_rollback_mv_ran" "6" "$(cat "${SANDBOX}/mv_count")"

printf '[TEST SUMMARY] %d passed, %d failed\n' "$PASS_COUNT" "$FAIL_COUNT"
if [[ "$FAIL_COUNT" -ne 0 ]]; then
    exit 1
fi
