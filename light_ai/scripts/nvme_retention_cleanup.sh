#!/bin/bash
# SPDX-License-Identifier: MIT
# scripts/nvme_retention_cleanup.sh
# PR-SEC-01 (Risk #24): Deterministic two-phase NVMe TTL/quota retention cleanup.
# Targets CoolPi RK3588 runtime clip/cache directories with fail-closed safety guards
# and zero writes to /tmp, /var/tmp, $HOME, or eMMC/rootfs.

set -euo pipefail

TARGET_DIRS=()
CANON_DIRS=()
TTL_HOURS="${NVME_RETENTION_TTL_HOURS:-168}"
MIN_AGE_SEC="${NVME_RETENTION_MIN_AGE_SEC:-300}"
MAX_USAGE_PCT="${NVME_RETENTION_MAX_USAGE_PCT:-80}"
TARGET_USAGE_PCT="${NVME_RETENTION_TARGET_USAGE_PCT:-70}"
MAX_BYTES="${NVME_RETENTION_MAX_BYTES:-0}"
TARGET_BYTES="${NVME_RETENTION_TARGET_BYTES:-0}"
DRY_RUN=0
ALLOW_TEST_FS=0
CLEANED=0

cleanup() {
    if [[ "$CLEANED" -eq 1 ]]; then
        return 0
    fi
    CLEANED=1
    trap '' INT TERM HUP
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

usage() {
    printf '%s\n' \
        "Usage: scripts/nvme_retention_cleanup.sh [options]" \
        "" \
        "Options:" \
        "  --target-dir <dir>        Target directory (repeatable; default: NVME_RETENTION_DIR)" \
        "  --ttl-hours <int>         Evict eligible files older than TTL hours (default: 168, >= 1)" \
        "  --min-age-sec <int>       Active-recording grace window in seconds (default: 300, >= 0)" \
        "  --max-usage-pct <int>     Trigger Phase 2 when FS usage >= pct (default: 80, 1..99)" \
        "  --target-usage-pct <int>  Stop Phase 2 when FS usage <= pct (default: 70, 0..98, < max)" \
        "  --max-bytes <int>         Optional byte quota trigger (default: 0 = disabled)" \
        "  --target-bytes <int>      Optional byte quota stop watermark (default: 0, < max-bytes)" \
        "  --dry-run                 Print planned deletions without unlinking files" \
        "  --allow-test-fs           Opt-in for unit tests to bypass eMMC/rootfs mount refusal" \
        "  -h, --help                Show this help message and exit 0"
}

validate_uint() {
    local flag="$1"
    local raw="$2"
    if [[ ! "$raw" =~ ^[0-9]+$ ]]; then
        echo "ERROR: $flag must be a non-negative integer (got '$raw')" >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --target-dir)
            [[ $# -ge 2 ]] || { echo "ERROR: --target-dir requires a value" >&2; exit 2; }
            TARGET_DIRS+=("$2")
            shift 2
            ;;
        --ttl-hours)
            [[ $# -ge 2 ]] || { echo "ERROR: --ttl-hours requires a value" >&2; exit 2; }
            TTL_HOURS="$2"
            shift 2
            ;;
        --min-age-sec)
            [[ $# -ge 2 ]] || { echo "ERROR: --min-age-sec requires a value" >&2; exit 2; }
            MIN_AGE_SEC="$2"
            shift 2
            ;;
        --max-usage-pct)
            [[ $# -ge 2 ]] || { echo "ERROR: --max-usage-pct requires a value" >&2; exit 2; }
            MAX_USAGE_PCT="$2"
            shift 2
            ;;
        --target-usage-pct)
            [[ $# -ge 2 ]] || { echo "ERROR: --target-usage-pct requires a value" >&2; exit 2; }
            TARGET_USAGE_PCT="$2"
            shift 2
            ;;
        --max-bytes)
            [[ $# -ge 2 ]] || { echo "ERROR: --max-bytes requires a value" >&2; exit 2; }
            MAX_BYTES="$2"
            shift 2
            ;;
        --target-bytes)
            [[ $# -ge 2 ]] || { echo "ERROR: --target-bytes requires a value" >&2; exit 2; }
            TARGET_BYTES="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --allow-test-fs)
            ALLOW_TEST_FS=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if (( ${#TARGET_DIRS[@]} == 0 )); then
    if [[ -n "${NVME_RETENTION_DIR:-}" ]]; then
        TARGET_DIRS+=("$NVME_RETENTION_DIR")
    else
        echo "ERROR: at least one --target-dir (or NVME_RETENTION_DIR) is required" >&2
        exit 2
    fi
fi

validate_uint "--ttl-hours" "$TTL_HOURS"
TTL_HOURS=$((10#$TTL_HOURS))
validate_uint "--min-age-sec" "$MIN_AGE_SEC"
MIN_AGE_SEC=$((10#$MIN_AGE_SEC))
validate_uint "--max-usage-pct" "$MAX_USAGE_PCT"
MAX_USAGE_PCT=$((10#$MAX_USAGE_PCT))
validate_uint "--target-usage-pct" "$TARGET_USAGE_PCT"
TARGET_USAGE_PCT=$((10#$TARGET_USAGE_PCT))
validate_uint "--max-bytes" "$MAX_BYTES"
MAX_BYTES=$((10#$MAX_BYTES))
validate_uint "--target-bytes" "$TARGET_BYTES"
TARGET_BYTES=$((10#$TARGET_BYTES))

if (( TTL_HOURS < 1 )); then
    echo "ERROR: --ttl-hours must be >= 1" >&2
    exit 2
fi
if (( MAX_USAGE_PCT < 1 || MAX_USAGE_PCT > 99 )); then
    echo "ERROR: --max-usage-pct must be in 1..99" >&2
    exit 2
fi
if (( TARGET_USAGE_PCT < 0 || TARGET_USAGE_PCT > 98 )); then
    echo "ERROR: --target-usage-pct must be in 0..98" >&2
    exit 2
fi
if (( TARGET_USAGE_PCT >= MAX_USAGE_PCT )); then
    echo "ERROR: --target-usage-pct ($TARGET_USAGE_PCT) must be < --max-usage-pct ($MAX_USAGE_PCT)" >&2
    exit 2
fi
if (( MAX_BYTES == 0 && TARGET_BYTES > 0 )); then
    echo "ERROR: --target-bytes cannot be > 0 when --max-bytes is 0" >&2
    exit 2
fi
if (( MAX_BYTES > 0 && TARGET_BYTES >= MAX_BYTES )); then
    echo "ERROR: --target-bytes ($TARGET_BYTES) must be < --max-bytes ($MAX_BYTES)" >&2
    exit 2
fi

is_refused_system_dir() {
    case "$1" in
        /|/bin|/boot|/dev|/etc|/home|/lib|/lib64|/lost+found|/media|/mnt|/opt)
            return 0
            ;;
        /proc|/root|/run|/sbin|/srv|/sys|/tmp|/usr|/var|/var/lib|/var/backups|/var/tmp)
            return 0
            ;;
        /proc/*|/sys/*|/dev/*|/boot/*|/etc/*|/usr/*|/tmp/*|/var/tmp/*)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

validate_target_dir() {
    local raw_dir="$1"
    if [[ -z "$raw_dir" ]]; then
        echo "ERROR: --target-dir cannot be empty" >&2
        exit 2
    fi

    local trimmed="$raw_dir"
    while [[ "$trimmed" != "/" && "$trimmed" == */ ]]; do
        trimmed="${trimmed%/}"
    done

    if [[ -L "$trimmed" ]]; then
        echo "ERROR: refusing symlink target directory: $raw_dir" >&2
        exit 2
    fi

    local canon_dir=""
    if ! canon_dir="$(realpath -e -- "$trimmed" 2>/dev/null)"; then
        echo "ERROR: target directory does not exist: $raw_dir" >&2
        exit 2
    fi

    if [[ ! -d "$canon_dir" ]]; then
        echo "ERROR: target path is not a directory: $raw_dir" >&2
        exit 2
    fi

    if is_refused_system_dir "$canon_dir"; then
        echo "ERROR: refusing system directory: $canon_dir" >&2
        exit 2
    fi

    if [[ "$ALLOW_TEST_FS" -eq 0 ]]; then
        if ! command -v findmnt >/dev/null 2>&1; then
            echo "ERROR: findmnt is required to verify target is not on eMMC/rootfs" >&2
            exit 2
        fi
        local src="" root_src=""
        read -r src _ < <(findmnt -n -o SOURCE,TARGET -T "$canon_dir" 2>/dev/null || true) || true
        root_src="$(findmnt -n -o SOURCE / 2>/dev/null || true)"
        src="${src%%\[*}"
        root_src="${root_src%%\[*}"
        if [[ -z "$src" || -z "$root_src" ]]; then
            echo "ERROR: cannot determine mount source for target: $canon_dir" >&2
            exit 2
        fi
        if [[ "$src" == "$root_src" || "$src" == /dev/mmcblk* ]]; then
            echo "ERROR: refusing eMMC/rootfs target $canon_dir (source=$src)" >&2
            exit 2
        fi
    fi

    if [[ ! -r "$canon_dir" || ! -x "$canon_dir" ]]; then
        echo "ERROR: target directory is not readable/accessible: $canon_dir" >&2
        exit 1
    fi

    CANON_DIRS+=("$canon_dir")
}

is_eligible_extension() {
    case "$1" in
        *.h265|*.h264|*.cache|*.tmp.stale)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

is_protected_file() {
    local f="$1"
    local base="$2"
    local canon_dir="$3"

    if [[ "$f" == */keys/* ]]; then
        return 0
    fi

    case "$base" in
        *.bion*|postmortem_*|*manifest*|shard_*_g*.bin*)
            return 0
            ;;
        *.db*|*.sqlite*|*.lock*)
            return 0
            ;;
    esac

    local parent_raw="" parent=""
    parent_raw="$(dirname -- "$f")"
    if ! parent="$(realpath -e -- "$parent_raw" 2>/dev/null)"; then
        return 0
    fi
    if [[ "$parent" != "$canon_dir" && "$parent" != "$canon_dir/"* ]]; then
        return 0
    fi

    return 1
}

emit_tracked_records() {
    local canon_dir="$1"
    local f="" base="" stat_out="" mtime="" size=""

    while IFS= read -r -d '' f; do
        if [[ -L "$f" || ! -f "$f" ]]; then
            continue
        fi
        base="$(basename -- "$f")"
        if ! is_eligible_extension "$base"; then
            continue
        fi
        if is_protected_file "$f" "$base" "$canon_dir"; then
            continue
        fi
        if ! stat_out="$(stat -c '%Y %s' -- "$f" 2>/dev/null)"; then
            continue
        fi
        mtime="${stat_out%% *}"
        size="${stat_out##* }"
        if [[ ! "$mtime" =~ ^-?[0-9]+$ || ! "$size" =~ ^[0-9]+$ ]]; then
            continue
        fi
        printf '%s\t%s\t%s\0' "$mtime" "$size" "$f"
    done < <(find -P "$canon_dir" -maxdepth 2 -type f -print0)
}

get_fs_usage_pct() {
    local dir="$1"
    local out=""
    out="$(df --output=pcent -- "$dir" 2>/dev/null | awk 'NR==2 {sub(/%/,"",$1); print $1}')"
    if [[ ! "$out" =~ ^[0-9]+$ ]]; then
        echo "ERROR: failed to query filesystem usage pct for $dir" >&2
        return 1
    fi
    printf '%d' "$((10#$out))"
}

get_fs_used_and_usable() {
    local dir="$1"
    local out="" used="" avail="" usable=0
    out="$(df -B1 --output=used,avail -- "$dir" 2>/dev/null | awk 'NR==2 {print $1, $2}')"
    used="${out%% *}"
    avail="${out##* }"
    if [[ ! "$used" =~ ^[0-9]+$ || ! "$avail" =~ ^[0-9]+$ ]]; then
        echo "ERROR: failed to query filesystem bytes for $dir" >&2
        return 1
    fi
    usable=$((10#$used + 10#$avail))
    printf '%s %s' "$((10#$used))" "$usable"
}

calc_ceil_usage_pct() {
    local used="$1"
    local usable="$2"
    if (( usable <= 0 || used <= 0 )); then
        printf '0'
        return 0
    fi
    local pct=$(( (used * 100 + usable - 1) / usable ))
    if (( pct > 100 )); then pct=100; fi
    printf '%d' "$pct"
}

# Returns: 0 = removed (or planned in dry-run), 3 = skipped due to race/symlink, 1 = IO error.
unlink_or_simulate() {
    local f="$1"
    local size="$2"
    local reason="$3"

    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf 'DRY-RUN [%s] remove=%s bytes=%s\n' "$reason" "$f" "$size"
        return 0
    fi

    if [[ ! -L "$f" && -f "$f" ]]; then
        if ! rm -- "$f"; then
            echo "ERROR: failed to remove file: $f" >&2
            return 1
        fi
        return 0
    fi

    echo "WARN: skipping non-regular or symlink file at unlink time: $f" >&2
    return 3
}

process_target_dir() {
    local canon_dir="$1"
    local now_epoch=""
    now_epoch="$(date +%s)"

    local fs_bytes_out="" fs_used_bytes=0 fs_usable_bytes=0 sim_fs_used_bytes=0
    if ! fs_bytes_out="$(get_fs_used_and_usable "$canon_dir")"; then
        return 1
    fi
    fs_used_bytes="${fs_bytes_out%% *}"
    fs_usable_bytes="${fs_bytes_out##* }"
    sim_fs_used_bytes="$fs_used_bytes"

    local -a rec_mtimes=()
    local -a rec_sizes=()
    local -a rec_paths=()
    local -a rec_evicted=()
    local cur_bytes=0
    local eligible_count=0
    local line="" rest="" mtime="" size="" fpath="" age=0

    while IFS= read -r -d '' line; do
        mtime="${line%%$'\t'*}"
        rest="${line#*$'\t'}"
        size="${rest%%$'\t'*}"
        fpath="${rest#*$'\t'}"

        cur_bytes=$((cur_bytes + size))
        age=$((now_epoch - mtime))
        if (( age < MIN_AGE_SEC )); then
            continue
        fi

        rec_mtimes+=("$mtime")
        rec_sizes+=("$size")
        rec_paths+=("$fpath")
        rec_evicted+=(0)
        eligible_count=$((eligible_count + 1))
    done < <(emit_tracked_records "$canon_dir" | LC_ALL=C sort -z -S 8M --parallel=1 -t $'\t' -k1,1n -k3)

    local ttl_sec=$((TTL_HOURS * 3600))
    local removed_count=0
    local bytes_reclaimed=0
    local i=0 rc=0

    # Phase 1: TTL expiry (oldest-first, deterministic).
    for (( i = 0; i < eligible_count; i++ )); do
        mtime="${rec_mtimes[i]}"
        size="${rec_sizes[i]}"
        fpath="${rec_paths[i]}"
        age=$((now_epoch - mtime))
        if (( age >= ttl_sec )); then
            rc=0
            unlink_or_simulate "$fpath" "$size" "ttl" || rc=$?
            if (( rc == 1 )); then
                return 1
            fi
            rec_evicted[i]=1
            if (( rc == 0 )); then
                cur_bytes=$((cur_bytes - size))
                if (( cur_bytes < 0 )); then cur_bytes=0; fi
                sim_fs_used_bytes=$((sim_fs_used_bytes - size))
                if (( sim_fs_used_bytes < 0 )); then sim_fs_used_bytes=0; fi
                removed_count=$((removed_count + 1))
                bytes_reclaimed=$((bytes_reclaimed + size))
            fi
        fi
    done

    # Recompute filesystem usage percentage before Phase 2 trigger check.
    local cur_usage_pct=0
    if [[ "$DRY_RUN" -eq 1 ]] && (( fs_usable_bytes > 0 )); then
        cur_usage_pct="$(calc_ceil_usage_pct "$sim_fs_used_bytes" "$fs_usable_bytes")"
    else
        if ! cur_usage_pct="$(get_fs_usage_pct "$canon_dir")"; then
            return 1
        fi
    fi

    # Phase 2: Quota / usage watermark eviction with per-dimension hysteresis.
    local pct_triggered=0 bytes_triggered=0
    if (( cur_usage_pct >= MAX_USAGE_PCT )); then
        pct_triggered=1
    fi
    if (( MAX_BYTES > 0 && cur_bytes > MAX_BYTES )); then
        bytes_triggered=1
    fi
    if (( pct_triggered == 1 || bytes_triggered == 1 )); then
        for (( i = 0; i < eligible_count; i++ )); do
            if (( rec_evicted[i] == 1 )); then
                continue
            fi
            if (( pct_triggered == 0 || cur_usage_pct <= TARGET_USAGE_PCT )) \
               && (( bytes_triggered == 0 || cur_bytes <= TARGET_BYTES )); then
                break
            fi

            size="${rec_sizes[i]}"
            fpath="${rec_paths[i]}"
            rc=0
            unlink_or_simulate "$fpath" "$size" "quota" || rc=$?
            if (( rc == 1 )); then
                return 1
            fi
            rec_evicted[i]=1
            if (( rc == 0 )); then
                cur_bytes=$((cur_bytes - size))
                if (( cur_bytes < 0 )); then cur_bytes=0; fi
                sim_fs_used_bytes=$((sim_fs_used_bytes - size))
                if (( sim_fs_used_bytes < 0 )); then sim_fs_used_bytes=0; fi
                removed_count=$((removed_count + 1))
                bytes_reclaimed=$((bytes_reclaimed + size))

                if [[ "$DRY_RUN" -eq 1 ]] && (( fs_usable_bytes > 0 )); then
                    cur_usage_pct="$(calc_ceil_usage_pct "$sim_fs_used_bytes" "$fs_usable_bytes")"
                else
                    if ! cur_usage_pct="$(get_fs_usage_pct "$canon_dir")"; then
                        return 1
                    fi
                fi
            fi
        done
    fi

    printf 'nvme_retention_cleanup: target=%s eligible=%d removed=%d bytes_reclaimed=%d dry_run=%d\n' \
        "$canon_dir" "$eligible_count" "$removed_count" "$bytes_reclaimed" "$DRY_RUN"
    return 0
}

for raw_dir in "${TARGET_DIRS[@]}"; do
    validate_target_dir "$raw_dir"
done

OVERALL_RC=0
for canon_dir in "${CANON_DIRS[@]}"; do
    if ! process_target_dir "$canon_dir"; then
        OVERALL_RC=1
    fi
done

exit "$OVERALL_RC"
