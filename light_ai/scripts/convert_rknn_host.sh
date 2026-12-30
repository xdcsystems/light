#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Host-only (x86_64) ONNX -> RKNN (RK3588) voice model converter with canonical naming & SHA256SUMS.
set -euo pipefail
IFS=$'\n\t'

SCRIPT_NAME="$(basename "$0")"
ONNX_PATH=""
MODEL_ROLE=""
OUT_DIR=""
TARGET="rk3588"
QUANT="fp16"
CALIB_LIST=""
DRY_RUN=0
STAGING_DIR=""
COMMIT_IN_PROGRESS=0
FINAL_RKNN=""
FINAL_SUMS=""

usage() {
    cat <<EOF
Usage: ${SCRIPT_NAME} --onnx <file.onnx> --role <distilhubert_l2|hubert_l6|mhubert147|vocos|kws> --out-dir <dir> [options]

Options:
  --onnx <file>         Input ONNX model file
  --role <role>         Canonical role: distilhubert_l2 | hubert_l6 | mhubert147 | vocos | kws
  --out-dir <dir>       Output directory for .rknn and SHA256SUMS (/tmp and /var/tmp forbidden)
  --target <platform>   RKNN target platform (default: rk3588; only rk3588 supported)
  --quant <dtype>       Quantization: fp16 | i8 (default: fp16)
  --calib-list <file>   Calibration dataset list (required when --quant i8)
  --dry-run             Validate host arch, role, naming, and inputs without running rknn-toolkit2
  -h, --help            Show this help

Exit codes:
  0  Success
  1  Missing input, missing rknn-toolkit2, or conversion failure
  2  CLI usage error
  3  Policy rejection (aarch64 host, banned model, /tmp path, invalid target/quant)
EOF
}

die() {
    local code="$1"
    shift
    printf '[ERROR] %s\n' "$*" >&2
    exit "$code"
}

cleanup() {
    local rc=$?
    if [[ "$COMMIT_IN_PROGRESS" -eq 1 && -n "$STAGING_DIR" && -d "$STAGING_DIR" ]]; then
        if [[ -n "$FINAL_RKNN" ]]; then
            if [[ -f "${STAGING_DIR}/prev.rknn" ]]; then
                mv -f "${STAGING_DIR}/prev.rknn" "$FINAL_RKNN" || true
            else
                rm -f "$FINAL_RKNN" || true
            fi
        fi
        if [[ -n "$FINAL_SUMS" ]]; then
            if [[ -f "${STAGING_DIR}/prev.SHA256SUMS" ]]; then
                mv -f "${STAGING_DIR}/prev.SHA256SUMS" "$FINAL_SUMS" || true
            else
                rm -f "$FINAL_SUMS" || true
            fi
        fi
    fi
    if [[ -n "$STAGING_DIR" && -d "$STAGING_DIR" ]]; then
        rm -rf "$STAGING_DIR" || true
    fi
    exit "$rc"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

is_banned_name() {
    local lower
    lower="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
    case "$lower" in
        *whisper*|*wavlm*) return 0 ;;
        *) return 1 ;;
    esac
}

canonicalize_path() {
    local val="$1"
    if command -v realpath >/dev/null 2>&1; then
        realpath -m -- "$val"
    else
        printf '%s' "$val"
    fi
}

check_no_tmp_path() {
    local label="$1"
    local val="$2"
    local canon
    if [[ "$val" == /tmp || "$val" == /tmp/* || "$val" == /var/tmp || "$val" == /var/tmp/* ]]; then
        die 3 "${label} must not point inside /tmp or /var/tmp: ${val}"
    fi
    canon="$(canonicalize_path "$val")"
    if [[ "$canon" == /tmp || "$canon" == /tmp/* || "$canon" == /var/tmp || "$canon" == /var/tmp/* ]]; then
        die 3 "${label} resolves inside /tmp or /var/tmp: ${val} -> ${canon}"
    fi
}

sha256_of_file() {
    local file="$1"
    local digest=""
    IFS=' ' read -r digest _ < <(sha256sum "$file")
    digest="${digest#\\}"
    if [[ ! "$digest" =~ ^[0-9a-f]{64}$ ]]; then
        die 1 "unexpected sha256sum output for ${file}"
    fi
    printf '%s' "$digest"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --onnx)
            [[ $# -ge 2 ]] || die 2 "--onnx requires a value"
            ONNX_PATH="$2"
            shift 2
            ;;
        --role)
            [[ $# -ge 2 ]] || die 2 "--role requires a value"
            MODEL_ROLE="$2"
            shift 2
            ;;
        --out-dir)
            [[ $# -ge 2 ]] || die 2 "--out-dir requires a value"
            OUT_DIR="$2"
            shift 2
            ;;
        --target)
            [[ $# -ge 2 ]] || die 2 "--target requires a value"
            TARGET="$2"
            shift 2
            ;;
        --quant)
            [[ $# -ge 2 ]] || die 2 "--quant requires a value"
            QUANT="$2"
            shift 2
            ;;
        --calib-list)
            [[ $# -ge 2 ]] || die 2 "--calib-list requires a value"
            CALIB_LIST="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die 2 "unknown argument: $1"
            ;;
    esac
done

[[ -n "$ONNX_PATH" ]] || die 2 "--onnx is required"
[[ -n "$MODEL_ROLE" ]] || die 2 "--role is required"
[[ -n "$OUT_DIR" ]] || die 2 "--out-dir is required"

check_no_tmp_path "--out-dir" "$OUT_DIR"
check_no_tmp_path "--onnx" "$ONNX_PATH"

REAL_ARCH="$(uname -m)"
if [[ "$DRY_RUN" -eq 0 && ( "$REAL_ARCH" == "aarch64" || "$REAL_ARCH" == "arm64" ) ]]; then
    die 3 "rknn-toolkit2 conversion is host-only (x86_64); refusing live run on real ${REAL_ARCH} (CoolPi 4GB OOM guard)"
fi
HOST_ARCH="${AURORA_ARCH_OVERRIDE:-$REAL_ARCH}"
if [[ "$HOST_ARCH" != "x86_64" ]]; then
    die 3 "rknn-toolkit2 conversion is host-only (x86_64); refusing to run on ${HOST_ARCH} (CoolPi 4GB OOM guard)"
fi

if [[ "$TARGET" != "rk3588" ]]; then
    die 3 "unsupported RKNN target '${TARGET}' (only rk3588 is permitted)"
fi

case "$QUANT" in
    fp16) ;;
    i8)
        [[ -n "$CALIB_LIST" ]] || die 2 "--calib-list is required when --quant i8"
        [[ -f "$CALIB_LIST" ]] || die 1 "calibration list not found: ${CALIB_LIST}"
        ;;
    *)
        die 3 "unsupported quantization '${QUANT}' (expected fp16 or i8)"
        ;;
esac

if is_banned_name "$(basename "$ONNX_PATH")"; then
    die 3 "banned model name (${ONNX_PATH}): Whisper and WavLM are forbidden"
fi

REFERENCE_ONLY="False"
LICENSE_NOTE=""
case "$MODEL_ROLE" in
    distilhubert_l2)
        CANONICAL_NAME="distilhubert_l2_rk3588_${QUANT}.rknn"
        ;;
    hubert_l6)
        CANONICAL_NAME="hubert_l6_rk3588_${QUANT}.rknn"
        ;;
    mhubert147)
        CANONICAL_NAME="mhubert147_rk3588_${QUANT}.rknn"
        REFERENCE_ONLY="True"
        LICENSE_NOTE="CC-BY-NC-SA 4.0 (non-commercial R&D, reference_only=True)"
        ;;
    vocos)
        CANONICAL_NAME="vocos_decoder_rk3588_${QUANT}.rknn"
        ;;
    kws)
        CANONICAL_NAME="kws_mel80_slovo_t96_${QUANT}.rknn"
        ;;
    *)
        die 2 "unknown --role '${MODEL_ROLE}' (expected distilhubert_l2 | hubert_l6 | mhubert147 | vocos | kws)"
        ;;
esac

[[ -f "$ONNX_PATH" ]] || die 1 "ONNX file not found: ${ONNX_PATH}"
if [[ -L "$ONNX_PATH" ]]; then
    die 3 "symlinked --onnx input is forbidden: ${ONNX_PATH}"
fi
command -v sha256sum >/dev/null 2>&1 || die 1 "sha256sum not found in PATH"

if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[DRY-RUN] host_arch=%s target=%s quant=%s role=%s reference_only=%s\n' \
        "$HOST_ARCH" "$TARGET" "$QUANT" "$MODEL_ROLE" "$REFERENCE_ONLY"
    if [[ -n "$LICENSE_NOTE" ]]; then
        printf '[DRY-RUN] license=%s\n' "$LICENSE_NOTE"
    fi
    printf '[DRY-RUN] input=%s -> output=%s/%s (manifest key: models/%s)\n' \
        "$ONNX_PATH" "$OUT_DIR" "$CANONICAL_NAME" "$CANONICAL_NAME"
    exit 0
fi

command -v python3 >/dev/null 2>&1 || die 1 "python3 not found in PATH"

mkdir -p "$OUT_DIR"
STAGING_DIR="$(mktemp -d "${OUT_DIR}/.staging.XXXXXX")"
STAGED_RKNN="${STAGING_DIR}/${CANONICAL_NAME}"

DO_QUANT="false"
if [[ "$QUANT" == "i8" ]]; then
    DO_QUANT="true"
fi

python3 - "$ONNX_PATH" "$STAGED_RKNN" "$TARGET" "$DO_QUANT" "$CALIB_LIST" <<'PYEOF'
import sys

onnx_path, out_path, target, do_quant_str, calib_list = sys.argv[1:6]
do_quant = (do_quant_str == "true")

try:
    from rknn.api import RKNN
except Exception as exc:
    sys.stderr.write(f"[ERROR] rknn-toolkit2 unavailable: {exc}\n")
    sys.exit(1)

rknn = RKNN(verbose=False)
try:
    rc = rknn.config(target_platform=target)
    if rc != 0:
        sys.stderr.write(f"[ERROR] rknn.config failed rc={rc}\n")
        sys.exit(1)
    rc = rknn.load_onnx(model=onnx_path)
    if rc != 0:
        sys.stderr.write(f"[ERROR] rknn.load_onnx failed rc={rc}\n")
        sys.exit(1)
    if do_quant:
        rc = rknn.build(do_quantization=True, dataset=calib_list)
    else:
        rc = rknn.build(do_quantization=False)
    if rc != 0:
        sys.stderr.write(f"[ERROR] rknn.build failed rc={rc}\n")
        sys.exit(1)
    rc = rknn.export_rknn(out_path)
    if rc != 0:
        sys.stderr.write(f"[ERROR] rknn.export_rknn failed rc={rc}\n")
        sys.exit(1)
finally:
    rknn.release()
PYEOF

[[ -f "$STAGED_RKNN" ]] || die 1 "rknn export did not produce ${STAGED_RKNN}"
digest="$(sha256_of_file "$STAGED_RKNN")"

FINAL_RKNN="${OUT_DIR}/${CANONICAL_NAME}"
FINAL_SUMS="${OUT_DIR}/SHA256SUMS"
STAGED_SUMS="${STAGING_DIR}/SHA256SUMS"
MANIFEST_KEY="models/${CANONICAL_NAME}"

: > "$STAGED_SUMS"
if [[ -f "$FINAL_SUMS" ]]; then
    while IFS= read -r existing_line || [[ -n "$existing_line" ]]; do
        clean_line="${existing_line%$'\r'}"
        [[ -z "$clean_line" ]] && continue
        if [[ "$clean_line" =~ ^[0-9a-fA-F]{64}[[:space:]]+(\*?)(.+)$ ]]; then
            existing_key="${BASH_REMATCH[2]}"
            if [[ "$existing_key" == "$MANIFEST_KEY" || "$existing_key" == "$CANONICAL_NAME" ]]; then
                continue
            fi
        fi
        printf '%s\n' "$clean_line" >> "$STAGED_SUMS"
    done < "$FINAL_SUMS"
fi
printf '%s  %s\n' "$digest" "$MANIFEST_KEY" >> "$STAGED_SUMS"

if [[ -f "$FINAL_RKNN" ]]; then
    cp -a "$FINAL_RKNN" "${STAGING_DIR}/prev.rknn"
fi
if [[ -f "$FINAL_SUMS" ]]; then
    cp -a "$FINAL_SUMS" "${STAGING_DIR}/prev.SHA256SUMS"
fi

COMMIT_IN_PROGRESS=1
mv -f "$STAGED_RKNN" "$FINAL_RKNN"
mv -f "$STAGED_SUMS" "$FINAL_SUMS"
COMMIT_IN_PROGRESS=0

printf '[OK] converted %s -> %s (sha256=%s, manifest_key=%s)\n' \
    "$ONNX_PATH" "$FINAL_RKNN" "$digest" "$MANIFEST_KEY"
