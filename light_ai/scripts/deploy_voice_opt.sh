#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Atomic staging deploy of Aurora Bio-AI binaries and RKNN voice models into /opt/light_ai.
set -euo pipefail
IFS=$'\n\t'

SCRIPT_NAME="$(basename "$0")"
PREFIX="/opt/light_ai"
BUILD_DIR=""
MODELS_DIR=""
MANIFEST=""
ROLLBACK_DIR=""
EXPECTED_RPATH="/opt/light_ai/deps/lib"
APPLY=0
DRY_RUN_FLAG=0

STAGING_DIR=""
SWAP_IN_PROGRESS=0
ROLLBACK_DIR_CREATED=0
declare -a SWAPPED_COMPONENTS=()
declare -A HAD_PREV=()

usage() {
    cat <<EOF
Usage: ${SCRIPT_NAME} --sha256-manifest <file> [options]

Options:
  --prefix <dir>           Install prefix (default: /opt/light_ai; /tmp and /var/tmp forbidden)
  --build-dir <dir>        Directory containing built binaries (required if manifest lists bin/*)
  --models-dir <dir>       Directory containing .rknn models (required if manifest lists models/*)
  --sha256-manifest <file> SHA-256 manifest listing bin/<name> and/or models/<name> entries
  --rollback-dir <dir>     Backup directory on same filesystem as --prefix
  --expected-rpath <path>  Required ELF DT_RPATH (default: /opt/light_ai/deps/lib)
  --apply                  Execute atomic swap into --prefix (default is --dry-run)
  --dry-run                Validate manifest, sources, RPATH, and SHA-256 without modifying --prefix
  -h, --help               Show this help

Exit codes:
  0  Success
  1  Missing input, missing tool, or checksum verification failure
  2  CLI usage error
  3  Policy rejection (/tmp, banned model, path traversal, symlink, cross-mount, RPATH/RUNPATH)
EOF
}

die() {
    local code="$1"
    shift
    printf '[ERROR] %s\n' "$*" >&2
    exit "$code"
}

rollback_swap() {
    local i comp
    if (( ${#SWAPPED_COMPONENTS[@]} == 0 )); then
        return 0
    fi
    printf '[WARN] rolling back partial swap in %s\n' "$PREFIX" >&2
    for (( i = ${#SWAPPED_COMPONENTS[@]} - 1; i >= 0; i-- )); do
        comp="${SWAPPED_COMPONENTS[$i]}"
        if [[ -d "${ROLLBACK_DIR}/${comp}.prev" ]]; then
            if [[ -e "${PREFIX}/${comp}" ]]; then
                rm -rf "${PREFIX}/${comp}" || printf '[ERROR] rollback rm failed for %s/%s\n' "$PREFIX" "$comp" >&2
            fi
            if ! mv "${ROLLBACK_DIR}/${comp}.prev" "${PREFIX}/${comp}"; then
                printf '[ERROR] rollback restore failed for %s/%s\n' "$PREFIX" "$comp" >&2
            fi
        elif [[ "${HAD_PREV[$comp]:-0}" -eq 0 && -d "${PREFIX}/${comp}" ]]; then
            rm -rf "${PREFIX}/${comp}" || printf '[ERROR] rollback cleanup failed for %s/%s\n' "$PREFIX" "$comp" >&2
        fi
    done
}

cleanup() {
    local rc=$?
    if [[ "$SWAP_IN_PROGRESS" -eq 1 ]]; then
        rollback_swap
    fi
    if [[ -n "$STAGING_DIR" && -d "$STAGING_DIR" ]]; then
        rm -rf "$STAGING_DIR" || true
    fi
    if [[ "$ROLLBACK_DIR_CREATED" -eq 1 && -n "$ROLLBACK_DIR" && -d "$ROLLBACK_DIR" ]]; then
        rmdir "$ROLLBACK_DIR" 2>/dev/null || true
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

nearest_existing_dir() {
    local p="$1"
    p="$(canonicalize_path "$p")"
    while [[ ! -e "$p" && "$p" != "/" ]]; do
        p="$(dirname "$p")"
    done
    printf '%s' "$p"
}

verify_same_filesystem() {
    local p1="$1"
    local p2="$2"
    local d1 d2 dev1 dev2
    d1="$(nearest_existing_dir "$p1")"
    d2="$(nearest_existing_dir "$p2")"
    dev1="$(stat -c %d "$d1")"
    dev2="$(stat -c %d "$d2")"
    if [[ "$dev1" != "$dev2" ]]; then
        die 3 "rollback-dir (${p2}) must be on the same filesystem as prefix (${p1})"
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

verify_relpath() {
    local rel="$1"
    if [[ -z "$rel" || "$rel" == /* || "$rel" == *".."* ]]; then
        die 3 "manifest path traversal or absolute path forbidden: ${rel}"
    fi
    case "$rel" in
        bin/*|models/*)
            local rest="${rel#*/}"
            if [[ -z "$rest" || "$rest" == "." || "$rest" == ".." || "$rest" == */* ]]; then
                die 3 "manifest path must be single-level bin/<file> or models/<file>: ${rel}"
            fi
            if [[ ! "$rest" =~ ^[A-Za-z0-9._-]+$ ]]; then
                die 3 "manifest filename contains disallowed characters: ${rel}"
            fi
            ;;
        *)
            die 3 "manifest path must start with bin/ or models/: ${rel}"
            ;;
    esac
}

verify_elf_rpath() {
    local file="$1"
    local magic=""
    LC_ALL=C IFS= read -r -n 2 magic < "$file" || true
    if [[ "$magic" == "#!" ]]; then
        return 0
    fi
    if ! readelf -h "$file" >/dev/null 2>&1; then
        die 3 "non-ELF or corrupt binary in bin/: ${file}"
    fi
    local dyn
    dyn="$(readelf -d "$file" 2>/dev/null || true)"
    if printf '%s\n' "$dyn" | grep -q '(RUNPATH)'; then
        die 3 "forbidden DT_RUNPATH detected in ${file} (must use DT_RPATH only)"
    fi
    local rpath_lines
    rpath_lines="$(printf '%s\n' "$dyn" | grep '(RPATH)' || true)"
    if [[ -z "$rpath_lines" ]]; then
        die 3 "missing DT_RPATH in ${file} (expected ${EXPECTED_RPATH})"
    fi
    local count=0
    local line=""
    while IFS= read -r line; do
        [[ -z "$line" ]] && continue
        count=$((count + 1))
        if [[ ! "$line" =~ \(RPATH\)[[:space:]]+Library[[:space:]]+rpath:[[:space:]]+\[([^]]+)\]$ ]]; then
            die 3 "unparseable DT_RPATH entry in ${file}: ${line}"
        fi
        if [[ "${BASH_REMATCH[1]}" != "$EXPECTED_RPATH" ]]; then
            die 3 "unexpected DT_RPATH in ${file}: [${BASH_REMATCH[1]}] (expected [${EXPECTED_RPATH}])"
        fi
    done <<< "$rpath_lines"
    if [[ "$count" -ne 1 ]]; then
        die 3 "multiple DT_RPATH entries (${count}) detected in ${file}"
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix)
            [[ $# -ge 2 ]] || die 2 "--prefix requires a value"
            PREFIX="$2"
            shift 2
            ;;
        --build-dir)
            [[ $# -ge 2 ]] || die 2 "--build-dir requires a value"
            BUILD_DIR="$2"
            shift 2
            ;;
        --models-dir)
            [[ $# -ge 2 ]] || die 2 "--models-dir requires a value"
            MODELS_DIR="$2"
            shift 2
            ;;
        --sha256-manifest)
            [[ $# -ge 2 ]] || die 2 "--sha256-manifest requires a value"
            MANIFEST="$2"
            shift 2
            ;;
        --rollback-dir)
            [[ $# -ge 2 ]] || die 2 "--rollback-dir requires a value"
            ROLLBACK_DIR="$2"
            shift 2
            ;;
        --expected-rpath)
            [[ $# -ge 2 ]] || die 2 "--expected-rpath requires a value"
            EXPECTED_RPATH="$2"
            shift 2
            ;;
        --apply)
            APPLY=1
            shift
            ;;
        --dry-run)
            DRY_RUN_FLAG=1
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

if [[ "$APPLY" -eq 1 && "$DRY_RUN_FLAG" -eq 1 ]]; then
    die 2 "--apply and --dry-run are mutually exclusive"
fi
[[ -n "$MANIFEST" ]] || die 2 "--sha256-manifest is required"
[[ -f "$MANIFEST" ]] || die 1 "manifest file not found: ${MANIFEST}"
[[ -n "$PREFIX" ]] || die 2 "--prefix cannot be empty"
check_no_tmp_path "--prefix" "$PREFIX"
if [[ -n "$ROLLBACK_DIR" ]]; then
    check_no_tmp_path "--rollback-dir" "$ROLLBACK_DIR"
fi

if [[ -L "$PREFIX" ]]; then
    die 3 "--prefix must not be a symlink: ${PREFIX}"
fi
for comp in bin models; do
    if [[ -L "${PREFIX}/${comp}" ]]; then
        die 3 "live target ${PREFIX}/${comp} must not be a symlink"
    fi
done

command -v sha256sum >/dev/null 2>&1 || die 1 "sha256sum not found in PATH"
command -v readelf >/dev/null 2>&1 || die 1 "readelf not found in PATH"
command -v stat >/dev/null 2>&1 || die 1 "stat not found in PATH"

if [[ -n "$MODELS_DIR" ]]; then
    [[ -d "$MODELS_DIR" ]] || die 1 "--models-dir not found: ${MODELS_DIR}"
    while IFS= read -r -d '' found_file; do
        base_f="$(basename "$found_file")"
        if is_banned_name "$base_f"; then
            die 3 "banned model detected in models-dir (${base_f}): Whisper and WavLM are forbidden"
        fi
    done < <(find "$MODELS_DIR" -maxdepth 4 \( -type f -o -type l \) -print0)
fi

declare -a MANIFEST_PATHS=()
declare -A MANIFEST_HASHES=()
HAS_BIN=0
HAS_MODELS=0

while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
    line="${raw_line%$'\r'}"
    [[ -z "$line" || "$line" =~ ^[[:space:]]*# ]] && continue
    if [[ ! "$line" =~ ^([0-9a-fA-F]{64})[[:space:]]+(\*?)(.+)$ ]]; then
        die 3 "malformed manifest line: ${line}"
    fi
    expected_hash="$(printf '%s' "${BASH_REMATCH[1]}" | tr '[:upper:]' '[:lower:]')"
    rel_path="${BASH_REMATCH[3]}"
    verify_relpath "$rel_path"
    if [[ -n "${MANIFEST_HASHES[$rel_path]+x}" ]]; then
        die 3 "duplicate manifest entry: ${rel_path}"
    fi
    base_name="$(basename "$rel_path")"
    if is_banned_name "$base_name"; then
        die 3 "banned model in manifest (${rel_path}): Whisper and WavLM are forbidden"
    fi
    if [[ "$rel_path" == bin/* ]]; then
        HAS_BIN=1
    else
        HAS_MODELS=1
    fi
    MANIFEST_PATHS+=("$rel_path")
    MANIFEST_HASHES["$rel_path"]="$expected_hash"
done < "$MANIFEST"

if (( ${#MANIFEST_PATHS[@]} == 0 )); then
    die 3 "manifest contains no deployable entries: ${MANIFEST}"
fi

BUILD_DIR_REAL=""
MODELS_DIR_REAL=""
if [[ "$HAS_BIN" -eq 1 ]]; then
    [[ -n "$BUILD_DIR" && -d "$BUILD_DIR" ]] || die 1 "--build-dir is required and must exist for bin/* entries"
    BUILD_DIR_REAL="$(canonicalize_path "$BUILD_DIR")"
fi
if [[ "$HAS_MODELS" -eq 1 ]]; then
    [[ -n "$MODELS_DIR" && -d "$MODELS_DIR" ]] || die 1 "--models-dir is required and must exist for models/* entries"
    MODELS_DIR_REAL="$(canonicalize_path "$MODELS_DIR")"
fi

if [[ -z "$ROLLBACK_DIR" ]]; then
    ts="$(date -u +%Y%m%dT%H%M%SZ)"
    ROLLBACK_DIR="${PREFIX}/.backup.${ts}.$$"
fi
verify_same_filesystem "$PREFIX" "$ROLLBACK_DIR"

for comp in bin models; do
    if [[ -e "${ROLLBACK_DIR}/${comp}.prev" ]]; then
        die 3 "rollback backup already exists (refusing to overwrite): ${ROLLBACK_DIR}/${comp}.prev"
    fi
done

declare -A SRC_PATHS=()
for rel_path in "${MANIFEST_PATHS[@]}"; do
    base_name="$(basename "$rel_path")"
    if [[ "$rel_path" == bin/* ]]; then
        if [[ -e "${BUILD_DIR}/bin/${base_name}" || -L "${BUILD_DIR}/bin/${base_name}" ]]; then
            src="${BUILD_DIR}/bin/${base_name}"
        elif [[ -e "${BUILD_DIR}/${base_name}" || -L "${BUILD_DIR}/${base_name}" ]]; then
            src="${BUILD_DIR}/${base_name}"
        else
            die 1 "binary not found in build-dir for ${rel_path}"
        fi
        root_real="$BUILD_DIR_REAL"
    else
        if [[ -e "${MODELS_DIR}/models/${base_name}" || -L "${MODELS_DIR}/models/${base_name}" ]]; then
            src="${MODELS_DIR}/models/${base_name}"
        elif [[ -e "${MODELS_DIR}/${base_name}" || -L "${MODELS_DIR}/${base_name}" ]]; then
            src="${MODELS_DIR}/${base_name}"
        else
            die 1 "model not found in models-dir for ${rel_path}"
        fi
        root_real="$MODELS_DIR_REAL"
    fi
    if [[ -L "$src" ]]; then
        die 3 "symlinked manifest source is forbidden: ${src}"
    fi
    [[ -f "$src" ]] || die 1 "source is not a regular file: ${src}"
    src_real="$(canonicalize_path "$src")"
    if [[ "$src_real" != "${root_real}/"* ]]; then
        die 3 "source escapes allowed root directory: ${src}"
    fi
    if is_banned_name "$(basename "$src_real")"; then
        die 3 "banned model detected via resolved path: ${src_real}"
    fi
    actual_hash="$(sha256_of_file "$src")"
    if [[ "$actual_hash" != "${MANIFEST_HASHES[$rel_path]}" ]]; then
        die 1 "SHA-256 mismatch for ${rel_path}: expected ${MANIFEST_HASHES[$rel_path]}, got ${actual_hash}"
    fi
    if [[ "$rel_path" == bin/* ]]; then
        verify_elf_rpath "$src"
    fi
    SRC_PATHS["$rel_path"]="$src"
done

if [[ "$APPLY" -eq 0 ]]; then
    printf '[DRY-RUN] validated %d entries for prefix=%s (expected_rpath=%s)\n' \
        "${#MANIFEST_PATHS[@]}" "$PREFIX" "$EXPECTED_RPATH"
    for rel_path in "${MANIFEST_PATHS[@]}"; do
        printf '[DRY-RUN]   %s <- %s (sha256=%s)\n' "$rel_path" "${SRC_PATHS[$rel_path]}" "${MANIFEST_HASHES[$rel_path]}"
    done
    exit 0
fi

mkdir -p "$PREFIX"
STAGING_DIR="$(mktemp -d "${PREFIX}/.staging.XXXXXX")"

if [[ "$HAS_BIN" -eq 1 ]]; then
    mkdir -p "${STAGING_DIR}/bin"
    if [[ -d "${PREFIX}/bin" ]]; then
        cp -a "${PREFIX}/bin/." "${STAGING_DIR}/bin/"
    fi
fi
if [[ "$HAS_MODELS" -eq 1 ]]; then
    mkdir -p "${STAGING_DIR}/models"
    if [[ -d "${PREFIX}/models" ]]; then
        cp -a "${PREFIX}/models/." "${STAGING_DIR}/models/"
    fi
fi

for rel_path in "${MANIFEST_PATHS[@]}"; do
    dst="${STAGING_DIR}/${rel_path}"
    if [[ "$rel_path" == bin/* ]]; then
        install -m 0755 "${SRC_PATHS[$rel_path]}" "$dst"
        verify_elf_rpath "$dst"
    else
        install -m 0644 "${SRC_PATHS[$rel_path]}" "$dst"
    fi
    staged_hash="$(sha256_of_file "$dst")"
    if [[ "$staged_hash" != "${MANIFEST_HASHES[$rel_path]}" ]]; then
        die 1 "staged SHA-256 mismatch for ${rel_path}"
    fi
done

if [[ ! -d "$ROLLBACK_DIR" ]]; then
    mkdir -p "$ROLLBACK_DIR"
    ROLLBACK_DIR_CREATED=1
fi

SWAP_IN_PROGRESS=1
for comp in bin models; do
    if [[ "$comp" == "bin" && "$HAS_BIN" -eq 0 ]]; then
        continue
    fi
    if [[ "$comp" == "models" && "$HAS_MODELS" -eq 0 ]]; then
        continue
    fi
    if [[ -d "${PREFIX}/${comp}" ]]; then
        HAD_PREV["$comp"]=1
    else
        HAD_PREV["$comp"]=0
    fi
    SWAPPED_COMPONENTS+=("$comp")
    if [[ "${HAD_PREV[$comp]}" -eq 1 ]]; then
        mv "${PREFIX}/${comp}" "${ROLLBACK_DIR}/${comp}.prev"
    fi
    mv "${STAGING_DIR}/${comp}" "${PREFIX}/${comp}"
done

for rel_path in "${MANIFEST_PATHS[@]}"; do
    live_file="${PREFIX}/${rel_path}"
    live_hash="$(sha256_of_file "$live_file")"
    if [[ "$live_hash" != "${MANIFEST_HASHES[$rel_path]}" ]]; then
        die 1 "post-swap SHA-256 mismatch for ${live_file}"
    fi
done
SWAP_IN_PROGRESS=0

printf '[OK] deployed %d entries to %s (rollback backup: %s)\n' \
    "${#MANIFEST_PATHS[@]}" "$PREFIX" "$ROLLBACK_DIR"
