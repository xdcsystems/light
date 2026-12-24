#!/bin/bash
# SPDX-License-Identifier: MIT
# scripts/test_nvme_retention_cleanup.sh
# Deterministic self-tests for scripts/nvme_retention_cleanup.sh (PR-SEC-01 / Risk #24).
# Uses build-dir scratch space only (zero writes to /tmp, /var/tmp, $HOME, or eMMC).

set -euo pipefail

SCRIPT_PATH="$(readlink -f "$0")"
PROJ_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd -P)"
CLEANUP_SCRIPT="${PROJ_ROOT}/scripts/nvme_retention_cleanup.sh"
SCRATCH_DIR="${PROJ_ROOT}/build/test_nvme_retention_$$"
CLEANED=0

cleanup() {
    if [[ "$CLEANED" -eq 1 ]]; then
        return 0
    fi
    CLEANED=1
    trap '' INT TERM HUP
    if [[ -n "${SCRATCH_DIR:-}" && "${SCRATCH_DIR}" != "/" \
          && ! -L "${SCRATCH_DIR}" && -d "${SCRATCH_DIR}" \
          && "$(basename -- "${SCRATCH_DIR}")" == "test_nvme_retention_$$" ]]; then
        rm -rf -- "${SCRATCH_DIR}"
    fi
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

mkdir -p -- "${SCRATCH_DIR}"

PASS_COUNT=0
FAIL_COUNT=0

assert_eq() {
    local label="$1"
    local expected="$2"
    local actual="$3"
    if [[ "$expected" == "$actual" ]]; then
        PASS_COUNT=$((PASS_COUNT + 1))
    else
        echo "FAIL [$label]: expected='$expected' actual='$actual'" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
}

assert_contains() {
    local label="$1"
    local haystack="$2"
    local needle="$3"
    if [[ "$haystack" == *"$needle"* ]]; then
        PASS_COUNT=$((PASS_COUNT + 1))
    else
        echo "FAIL [$label]: missing '$needle' in output: $haystack" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
}

assert_exists() {
    local label="$1"
    local path="$2"
    if [[ -e "$path" || -L "$path" ]]; then
        PASS_COUNT=$((PASS_COUNT + 1))
    else
        echo "FAIL [$label]: expected path to exist: $path" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
}

assert_missing() {
    local label="$1"
    local path="$2"
    if [[ ! -e "$path" && ! -L "$path" ]]; then
        PASS_COUNT=$((PASS_COUNT + 1))
    else
        echo "FAIL [$label]: expected path to be removed: $path" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
}

make_sized_file() {
    local path="$1"
    local bytes="$2"
    local epoch="$3"
    mkdir -p -- "$(dirname -- "$path")"
    truncate -s "$bytes" -- "$path"
    touch -d "@$epoch" -- "$path"
}

NOW="$(date +%s)"

# ---------------------------------------------------------------------------
# Test 1: TTL expiry (oldest-first, spaces in filename), min-age-sec grace, empty dir
# ---------------------------------------------------------------------------
t1_empty="${SCRATCH_DIR}/t1_empty"
mkdir -p -- "$t1_empty"
rc=0
out="$(bash "$CLEANUP_SCRIPT" --allow-test-fs --target-dir "$t1_empty" \
    --ttl-hours 168 --min-age-sec 300 --max-usage-pct 99 --target-usage-pct 98)" || rc=$?
assert_eq "t1_empty_rc" "0" "$rc"
assert_contains "t1_empty_summary" "$out" "eligible=0 removed=0 bytes_reclaimed=0 dry_run=0"

t1_dir="${SCRATCH_DIR}/t1_ttl"
mkdir -p -- "$t1_dir/sub"
make_sized_file "$t1_dir/old clip 1.h265" 4096 $((NOW - 200 * 3600))
make_sized_file "$t1_dir/old2.h264" 4096 $((NOW - 190 * 3600))
make_sized_file "$t1_dir/sub/old3.cache" 4096 $((NOW - 180 * 3600))
make_sized_file "$t1_dir/old4.tmp.stale" 4096 $((NOW - 170 * 3600))
make_sized_file "$t1_dir/keep_within_ttl.h265" 4096 $((NOW - 24 * 3600))
make_sized_file "$t1_dir/active_clip.h265" 4096 $((NOW - 10))

rc=0
out="$(bash "$CLEANUP_SCRIPT" --allow-test-fs --dry-run --target-dir "$t1_dir" \
    --ttl-hours 168 --min-age-sec 300 --max-usage-pct 99 --target-usage-pct 98)" || rc=$?
assert_eq "t1_dry_rc" "0" "$rc"
assert_contains "t1_dry_summary" "$out" "eligible=5 removed=4 bytes_reclaimed=16384 dry_run=1"
assert_exists "t1_dry_keeps_space_file" "$t1_dir/old clip 1.h265"
assert_exists "t1_dry_keeps_stale_file" "$t1_dir/old4.tmp.stale"

# Verify oldest-first deterministic ordering in dry-run output.
idx_1="${out%%old clip 1.h265*}"
idx_2="${out%%old2.h264*}"
idx_3="${out%%old3.cache*}"
idx_4="${out%%old4.tmp.stale*}"
order_ok=0
if (( ${#idx_1} < ${#idx_2} && ${#idx_2} < ${#idx_3} \
      && ${#idx_3} < ${#idx_4} && ${#idx_4} < ${#out} )); then
    order_ok=1
fi
assert_eq "t1_oldest_first_order" "1" "$order_ok"

rc=0
out="$(bash "$CLEANUP_SCRIPT" --allow-test-fs --target-dir "$t1_dir" \
    --ttl-hours 168 --min-age-sec 300 --max-usage-pct 99 --target-usage-pct 98)" || rc=$?
assert_eq "t1_live_rc" "0" "$rc"
assert_contains "t1_live_summary" "$out" "eligible=5 removed=4 bytes_reclaimed=16384 dry_run=0"
assert_missing "t1_removed_space_h265" "$t1_dir/old clip 1.h265"
assert_missing "t1_removed_h264" "$t1_dir/old2.h264"
assert_missing "t1_removed_cache" "$t1_dir/sub/old3.cache"
assert_missing "t1_removed_tmp_stale" "$t1_dir/old4.tmp.stale"
assert_exists "t1_kept_within_ttl" "$t1_dir/keep_within_ttl.h265"
assert_exists "t1_kept_active_grace" "$t1_dir/active_clip.h265"

# Verify min-age-sec protects active clips even if older than TTL.
t1_grace="${SCRATCH_DIR}/t1_grace"
make_sized_file "$t1_grace/active_recording.h265" 4096 $((NOW - 4000))
rc=0
out="$(bash "$CLEANUP_SCRIPT" --allow-test-fs --target-dir "$t1_grace" \
    --ttl-hours 1 --min-age-sec 7200 --max-usage-pct 99 --target-usage-pct 98)" || rc=$?
assert_eq "t1_grace_override_rc" "0" "$rc"
assert_contains "t1_grace_override_summary" "$out" "eligible=0 removed=0 bytes_reclaimed=0 dry_run=0"
assert_exists "t1_grace_override_kept" "$t1_grace/active_recording.h265"

# ---------------------------------------------------------------------------
# Test 2: Quota rotation (--max-bytes / --target-bytes: >80% -> 70% watermark)
# ---------------------------------------------------------------------------
t2_dir="${SCRATCH_DIR}/t2_quota"
mkdir -p -- "$t2_dir"
for n in 1 2 3 4 5 6 7 8 9 10; do
    fname="$(printf 'clip_%02d.h265' "$n")"
    make_sized_file "$t2_dir/$fname" 10240 $((NOW - (20 - n) * 3600))
done

# 10 * 10240 = 102400 bytes; max=81920 (80%), target=71680 (70%) -> must evict 3 oldest clips.
rc=0
out="$(bash "$CLEANUP_SCRIPT" --allow-test-fs --dry-run --target-dir "$t2_dir" \
    --ttl-hours 168 --min-age-sec 300 --max-usage-pct 99 --target-usage-pct 98 \
    --max-bytes 81920 --target-bytes 71680)" || rc=$?
assert_eq "t2_dry_rc" "0" "$rc"
assert_contains "t2_dry_summary" "$out" "eligible=10 removed=3 bytes_reclaimed=30720 dry_run=1"
assert_exists "t2_dry_keeps_clip01" "$t2_dir/clip_01.h265"
assert_exists "t2_dry_keeps_clip03" "$t2_dir/clip_03.h265"

rc=0
out="$(bash "$CLEANUP_SCRIPT" --allow-test-fs --target-dir "$t2_dir" \
    --ttl-hours 168 --min-age-sec 300 --max-usage-pct 99 --target-usage-pct 98 \
    --max-bytes 81920 --target-bytes 71680)" || rc=$?
assert_eq "t2_live_rc" "0" "$rc"
assert_contains "t2_live_summary" "$out" "eligible=10 removed=3 bytes_reclaimed=30720 dry_run=0"
assert_missing "t2_removed_clip01" "$t2_dir/clip_01.h265"
assert_missing "t2_removed_clip02" "$t2_dir/clip_02.h265"
assert_missing "t2_removed_clip03" "$t2_dir/clip_03.h265"
assert_exists "t2_kept_clip04" "$t2_dir/clip_04.h265"
assert_exists "t2_kept_clip10" "$t2_dir/clip_10.h265"

# Hysteresis: adding one clip reaches exactly 81920 (not > max-bytes), so 0 evicted.
make_sized_file "$t2_dir/clip_11.h265" 10240 $((NOW - 2 * 3600))
rc=0
out="$(bash "$CLEANUP_SCRIPT" --allow-test-fs --target-dir "$t2_dir" \
    --ttl-hours 168 --min-age-sec 300 --max-usage-pct 99 --target-usage-pct 98 \
    --max-bytes 81920 --target-bytes 71680)" || rc=$?
assert_eq "t2_hysteresis_rc" "0" "$rc"
assert_contains "t2_hysteresis_summary" "$out" "eligible=8 removed=0 bytes_reclaimed=0 dry_run=0"

# Regression: --max-bytes triggers while FS usage is inside (target_usage_pct=0, max_usage_pct=99).
# Must stop at target_bytes (20480) instead of wiping all remaining eligible clips.
t2b_dir="${SCRATCH_DIR}/t2b_band_hysteresis"
make_sized_file "$t2b_dir/clip_a.h265" 10240 $((NOW - 6 * 3600))
make_sized_file "$t2b_dir/clip_b.h265" 10240 $((NOW - 5 * 3600))
make_sized_file "$t2b_dir/clip_c.h265" 10240 $((NOW - 4 * 3600))
make_sized_file "$t2b_dir/clip_d.h265" 10240 $((NOW - 3 * 3600))
rc=0
out="$(bash "$CLEANUP_SCRIPT" --allow-test-fs --target-dir "$t2b_dir" \
    --ttl-hours 168 --min-age-sec 300 --max-usage-pct 99 --target-usage-pct 0 \
    --max-bytes 30720 --target-bytes 20480)" || rc=$?
assert_eq "t2b_band_rc" "0" "$rc"
assert_contains "t2b_band_summary" "$out" "eligible=4 removed=2 bytes_reclaimed=20480 dry_run=0"
assert_missing "t2b_removed_a" "$t2b_dir/clip_a.h265"
assert_missing "t2b_removed_b" "$t2b_dir/clip_b.h265"
assert_exists "t2b_kept_c" "$t2b_dir/clip_c.h265"
assert_exists "t2b_kept_d" "$t2b_dir/clip_d.h265"

# ---------------------------------------------------------------------------
# Test 3: Protected-file immunity (even when expired and over quota)
# ---------------------------------------------------------------------------
t3_dir="${SCRATCH_DIR}/t3_protected"
old_ts=$((NOW - 300 * 3600))
make_sized_file "$t3_dir/brain.bion" 8192 "$old_ts"
make_sized_file "$t3_dir/brain.bion.tmp" 8192 "$old_ts"
make_sized_file "$t3_dir/postmortem_crash.h265" 8192 "$old_ts"
make_sized_file "$t3_dir/manifest_A.bin" 8192 "$old_ts"
make_sized_file "$t3_dir/manifest_A.cache" 8192 "$old_ts"
make_sized_file "$t3_dir/shard_0_g1.bin" 8192 "$old_ts"
make_sized_file "$t3_dir/shard_0_g1.bin.cache" 8192 "$old_ts"
make_sized_file "$t3_dir/episodic.db" 8192 "$old_ts"
make_sized_file "$t3_dir/episodic.db-wal" 8192 "$old_ts"
make_sized_file "$t3_dir/episodic.db-shm" 8192 "$old_ts"
make_sized_file "$t3_dir/episodic.db-journal" 8192 "$old_ts"
make_sized_file "$t3_dir/state.sqlite3" 8192 "$old_ts"
make_sized_file "$t3_dir/brain.bion.tmp.stale" 8192 "$old_ts"
make_sized_file "$t3_dir/episodic.db.cache" 8192 "$old_ts"
make_sized_file "$t3_dir/test.lock" 8192 "$old_ts"
make_sized_file "$t3_dir/test.lock.tmp.stale" 8192 "$old_ts"
make_sized_file "$t3_dir/keys/secret.h265" 8192 "$old_ts"
make_sized_file "$t3_dir/deletable.h265" 4096 "$old_ts"
make_sized_file "$t3_dir/active.h265" 8192 $((NOW - 5))

rc=0
out="$(bash "$CLEANUP_SCRIPT" --allow-test-fs --target-dir "$t3_dir" \
    --ttl-hours 1 --min-age-sec 300 --max-usage-pct 99 --target-usage-pct 98 \
    --max-bytes 1024 --target-bytes 512)" || rc=$?
assert_eq "t3_protected_rc" "0" "$rc"
assert_contains "t3_protected_summary" "$out" "eligible=1 removed=1 bytes_reclaimed=4096 dry_run=0"
assert_missing "t3_deletable_removed" "$t3_dir/deletable.h265"
assert_exists "t3_active_kept" "$t3_dir/active.h265"
for prot in \
    brain.bion brain.bion.tmp postmortem_crash.h265 manifest_A.bin manifest_A.cache \
    shard_0_g1.bin shard_0_g1.bin.cache episodic.db episodic.db-wal episodic.db-shm \
    episodic.db-journal state.sqlite3 brain.bion.tmp.stale episodic.db.cache \
    test.lock test.lock.tmp.stale keys/secret.h265; do
    assert_exists "t3_prot_${prot}" "$t3_dir/$prot"
done

# ---------------------------------------------------------------------------
# Test 4: Fail-closed safety (/, symlinks with/without trailing slash, eMMC/rootfs, CLI args)
# ---------------------------------------------------------------------------
rc=0
bash "$CLEANUP_SCRIPT" --allow-test-fs --dry-run --target-dir / >/dev/null 2>&1 || rc=$?
assert_eq "t4_refuse_root" "2" "$rc"

rc=0
bash "$CLEANUP_SCRIPT" --allow-test-fs --dry-run --target-dir /// >/dev/null 2>&1 || rc=$?
assert_eq "t4_refuse_triple_slash_root" "2" "$rc"

rc=0
bash "$CLEANUP_SCRIPT" --allow-test-fs --dry-run --target-dir /var/lib >/dev/null 2>&1 || rc=$?
assert_eq "t4_refuse_var_lib" "2" "$rc"

t4_real="${SCRATCH_DIR}/t4_real"
t4_link="${SCRATCH_DIR}/t4_link"
mkdir -p -- "$t4_real"
ln -s -- "$t4_real" "$t4_link"

rc=0
bash "$CLEANUP_SCRIPT" --allow-test-fs --dry-run --target-dir "$t4_link" >/dev/null 2>&1 || rc=$?
assert_eq "t4_refuse_symlink_target" "2" "$rc"

rc=0
bash "$CLEANUP_SCRIPT" --allow-test-fs --dry-run --target-dir "${t4_link}/" >/dev/null 2>&1 || rc=$?
assert_eq "t4_refuse_symlink_target_trailing_slash" "2" "$rc"

# Refuse eMMC/rootfs without --allow-test-fs (probe read-only with --dry-run).
root_src="$(findmnt -n -o SOURCE / 2>/dev/null || true)"
rootfs_probe=""
rc=0
bash "$CLEANUP_SCRIPT" --allow-test-fs --dry-run --target-dir /dev/shm >/dev/null 2>&1 || rc=$?
assert_eq "t4_refuse_dev_shm" "2" "$rc"

for cand in "$t4_real" /var/log; do
    if [[ -d "$cand" && ! -L "$cand" ]]; then
        cand_src=""
        read -r cand_src _ < <(findmnt -n -o SOURCE,TARGET -T "$cand" 2>/dev/null || true) || true
        if [[ -n "$cand_src" ]] && { [[ "$cand_src" == "$root_src" ]] || [[ "$cand_src" == /dev/mmcblk* ]]; }; then
            rootfs_probe="$cand"
            break
        fi
    fi
done
if [[ -n "$rootfs_probe" ]]; then
    rc=0
    err="$(bash "$CLEANUP_SCRIPT" --dry-run --target-dir "$rootfs_probe" 2>&1 >/dev/null)" || rc=$?
    assert_eq "t4_refuse_emmc_rootfs_rc" "2" "$rc"
    assert_contains "t4_refuse_emmc_rootfs_msg" "$err" "eMMC/rootfs"
else
    echo "WARN: no rootfs/mmcblk probe dir found; skipping rootfs refusal check" >&2
fi

# Symlink inside target dir and external target file must NEVER be deleted.
t4_outside="${SCRATCH_DIR}/t4_outside"
t4_inside="${SCRATCH_DIR}/t4_inside"
make_sized_file "$t4_outside/external.h265" 4096 "$old_ts"
make_sized_file "$t4_outside/sub_file.h265" 4096 "$old_ts"
make_sized_file "$t4_inside/real_old.h265" 4096 "$old_ts"
ln -s -- "$t4_outside/external.h265" "$t4_inside/link_clip.h265"
ln -s -- "$t4_outside" "$t4_inside/link_sub"

rc=0
out="$(bash "$CLEANUP_SCRIPT" --allow-test-fs --target-dir "$t4_inside" \
    --ttl-hours 1 --min-age-sec 0 --max-usage-pct 99 --target-usage-pct 98)" || rc=$?
assert_eq "t4_symlink_inside_rc" "0" "$rc"
assert_contains "t4_symlink_inside_summary" "$out" "eligible=1 removed=1 bytes_reclaimed=4096 dry_run=0"
assert_missing "t4_real_old_removed" "$t4_inside/real_old.h265"
assert_exists "t4_symlink_file_kept" "$t4_inside/link_clip.h265"
assert_exists "t4_symlink_dir_kept" "$t4_inside/link_sub"
assert_exists "t4_external_file_kept" "$t4_outside/external.h265"
assert_exists "t4_external_subfile_kept" "$t4_outside/sub_file.h265"

# Invalid CLI arguments fail with exit 2; base-10 leading-zero integer succeeds.
rc=0
bash "$CLEANUP_SCRIPT" --unknown-flag >/dev/null 2>&1 || rc=$?
assert_eq "t4_unknown_flag_rc" "2" "$rc"

rc=0
bash "$CLEANUP_SCRIPT" --allow-test-fs --target-dir "$t1_empty" \
    --max-bytes 0 --target-bytes 100 >/dev/null 2>&1 || rc=$?
assert_eq "t4_target_bytes_without_max_rc" "2" "$rc"

rc=0
bash "$CLEANUP_SCRIPT" --allow-test-fs --target-dir "$t1_empty" \
    --max-usage-pct 70 --target-usage-pct 70 >/dev/null 2>&1 || rc=$?
assert_eq "t4_usage_pct_equal_rc" "2" "$rc"

rc=0
bash "$CLEANUP_SCRIPT" --target-dir >/dev/null 2>&1 || rc=$?
assert_eq "t4_missing_target_val_rc" "2" "$rc"

rc=0
bash "$CLEANUP_SCRIPT" --allow-test-fs --target-dir "$t1_empty" \
    --ttl-hours 08 --max-usage-pct 99 --target-usage-pct 98 >/dev/null 2>&1 || rc=$?
assert_eq "t4_base10_leading_zero_rc" "0" "$rc"

rc=0
NVME_RETENTION_DIR="$t1_empty" bash "$CLEANUP_SCRIPT" --allow-test-fs \
    --max-usage-pct 99 --target-usage-pct 98 >/dev/null 2>&1 || rc=$?
assert_eq "t4_env_default_dir_rc" "0" "$rc"

# ---------------------------------------------------------------------------
# Test 5: Verify 0 new files created in /tmp during script execution
# ---------------------------------------------------------------------------
t5_dir="${SCRATCH_DIR}/t5_tmp_check"
make_sized_file "$t5_dir/old_a.h265" 4096 "$old_ts"
make_sized_file "$t5_dir/old_b.cache" 4096 "$old_ts"

declare -A tmp_before_map=()
tmp_entry=""
while IFS= read -r -d '' tmp_entry; do
    tmp_before_map["$tmp_entry"]=1
done < <(find /tmp -maxdepth 1 -mindepth 1 -print0 2>/dev/null || true)

rc=0
bash "$CLEANUP_SCRIPT" --help >/dev/null || rc=$?
assert_eq "t5_help_rc" "0" "$rc"

rc=0
bash "$CLEANUP_SCRIPT" --allow-test-fs --dry-run --target-dir "$t5_dir" \
    --ttl-hours 1 --min-age-sec 0 --max-usage-pct 99 --target-usage-pct 98 >/dev/null || rc=$?
assert_eq "t5_dry_rc" "0" "$rc"

rc=0
bash "$CLEANUP_SCRIPT" --allow-test-fs --target-dir "$t5_dir" \
    --ttl-hours 1 --min-age-sec 0 --max-usage-pct 99 --target-usage-pct 98 >/dev/null || rc=$?
assert_eq "t5_live_rc" "0" "$rc"

new_tmp_count=0
while IFS= read -r -d '' tmp_entry; do
    if [[ -z "${tmp_before_map[$tmp_entry]+x}" ]]; then
        echo "FAIL [t5_tmp_zero_new]: unexpected new /tmp entry: $tmp_entry" >&2
        new_tmp_count=$((new_tmp_count + 1))
    fi
done < <(find /tmp -maxdepth 1 -mindepth 1 -print0 2>/dev/null || true)
assert_eq "t5_tmp_zero_new_files" "0" "$new_tmp_count"

# ---------------------------------------------------------------------------
# Test 6: Systemd retention cap, soak drop-in template, and 5-unit RAM budget
# ---------------------------------------------------------------------------
SYSTEMD_DIR="${PROJ_ROOT}/config/systemd"
RETENTION_UNIT="${SYSTEMD_DIR}/light-ai-nvme-retention.service.example"
SOAK_DROPIN="${SYSTEMD_DIR}/10-local-soak.conf.example"

retention_mem="$(awk -F= '/^MemoryMax=/{print $2}' "$RETENTION_UNIT")"
assert_eq "t6_retention_memory_max" "24M" "$retention_mem"

retention_swap="$(awk -F= '/^MemorySwapMax=/{print $2}' "$RETENTION_UNIT")"
assert_eq "t6_retention_memory_swap_max" "0" "$retention_swap"

if [[ -f "$SOAK_DROPIN" ]]; then
    assert_eq "t6_soak_dropin_rw" "1" "$(grep -c '^ReadWritePaths=' "$SOAK_DROPIN" || true)"
    assert_eq "t6_soak_dropin_tmpdir" "1" "$(grep -c '^Environment="TMPDIR=' "$SOAK_DROPIN" || true)"
    assert_eq "t6_soak_dropin_stop" "1" "$(grep -c '^TimeoutStopSec=' "$SOAK_DROPIN" || true)"
else
    echo "FAIL [t6_soak_dropin_exists]: missing $SOAK_DROPIN" >&2
    FAIL_COUNT=$((FAIL_COUNT + 1))
fi

core_units=(
    "${SYSTEMD_DIR}/light_ai.service.example"
    "${SYSTEMD_DIR}/light-ai-voice.service.example"
    "${SYSTEMD_DIR}/light-ai-curiosity.service.example"
    "${SYSTEMD_DIR}/light-ai-telemetry.service.example"
    "${RETENTION_UNIT}"
)
budget_sum=0
for unit_file in "${core_units[@]}"; do
    val="$(awk -F= '/^MemoryMax=/{sub(/M$/, "", $2); print $2; exit}' "$unit_file")"
    if [[ "$val" =~ ^[0-9]+$ ]]; then
        budget_sum=$((budget_sum + 10#$val))
    else
        echo "FAIL [t6_unit_memory_max_parse]: invalid MemoryMax='$val' in $unit_file" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
done
assert_eq "t6_five_unit_budget_sum_mib" "2862" "$budget_sum"

echo "test_nvme_retention_cleanup: $PASS_COUNT passed, $FAIL_COUNT failed"
[[ "$FAIL_COUNT" -eq 0 ]]
