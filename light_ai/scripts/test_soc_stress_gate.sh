#!/bin/bash
# SPDX-License-Identifier: MIT
# scripts/test_soc_stress_gate.sh
# Deterministic host/CI smoke tests for scripts/soc_stress_gate.sh (no RK3588 hardware required).

set -euo pipefail

SCRIPT_PATH="$(readlink -f "$0")"
PROJ_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd -P)"
GATE_SCRIPT="$PROJ_ROOT/scripts/soc_stress_gate.sh"

TMP_ROOT="$(mktemp -d)"
trap 'rm -rf -- "$TMP_ROOT"' EXIT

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
        echo "FAIL [$label]: missing '$needle' in output" >&2
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
}

make_fixture() {
    local dir="$1"
    local mem_kib="$2"
    local cma_kib="$3"
    local temp_mc="$4"
    local p99="$5"
    local max_ms="$6"
    local extra_mali="$7"
    local dmesg_line="$8"

    rm -rf -- "$dir"
    mkdir -p "$dir/thermal/thermal_zone0" "$dir/thermal/thermal_zone1"
    cat > "$dir/meminfo" <<EOF
MemTotal:        3999744 kB
MemAvailable:    $mem_kib kB
CmaTotal:         524288 kB
CmaFree:          $cma_kib kB
EOF
    cat > "$dir/status" <<EOF
Name:   light_ai
VmLck:       4096 kB
EOF
    echo "$temp_mc" > "$dir/thermal/thermal_zone0/temp"
    echo "48000" > "$dir/thermal/thermal_zone1/temp"
    cat > "$dir/mali.log" <<EOF
  [hybrid dt_T1=0.5 ms, steps=10000, T1=15000N, T1_mem=7.381 MiB, W_hot=524288 B]
  | hybrid T0+Ret+15K dt=0.5 | 0.62 | 0.81 | $p99 | $max_ms | 0 | 0 |
  $extra_mali
EOF
    printf "%s\n" "$dmesg_line" > "$dir/dmesg.log"
}

# 1. --help
out_help="$(bash "$GATE_SCRIPT" --help)"
assert_contains "help_flag" "$out_help" "--mock-sysfs"
assert_contains "help_duration" "$out_help" "--duration"

# 2. --dry-run (hybrid and tier1)
dry_nvme="$TMP_ROOT/dry_nvme"
out_dry="$(bash "$GATE_SCRIPT" --dry-run --duration 300 --nvme-dir "$dry_nvme")"
assert_contains "dry_run_status" "$out_dry" "status=DRY_RUN_OK"
assert_contains "dry_run_pool2" "$out_dry" "--pool 2"
assert_eq "dry_run_no_nvme_created" "0" "$( [[ -d "$dry_nvme" ]] && echo 1 || echo 0 )"

out_dry_t1="$(bash "$GATE_SCRIPT" --dry-run --mali-mode tier1 --nvme-dir "$dry_nvme")"
assert_contains "dry_run_tier1" "$out_dry_t1" "adex_tier1_bench"

# 3. Live mode fail-closed when binaries are absent (check rc + stderr)
rc_live=0
err_live="$(bash "$GATE_SCRIPT" --build-dir "$TMP_ROOT/empty_build" --nvme-dir "$TMP_ROOT/nvme" \
    --log-dir "$TMP_ROOT/live_logs" 2>&1 >/dev/null)" || rc_live=$?
assert_eq "live_missing_bins_rc" "2" "$rc_live"
assert_contains "live_missing_bins_err" "$err_live" "missing executable"

# 4. --mock-sysfs PASS fixture
fx_pass="$TMP_ROOT/fx_pass"
log_pass="$TMP_ROOT/log_pass"
nvme_pass="$TMP_ROOT/nvme_pass"
make_fixture "$fx_pass" 921600 256000 62000 0.92 1.15 "missed_10ms=0" "[ 10.0] normal boot log"
rc_pass=0
out_pass="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_pass" --nvme-dir "$nvme_pass" --log-dir "$log_pass")" || rc_pass=$?
assert_eq "mock_pass_rc" "0" "$rc_pass"
assert_contains "mock_pass_status" "$out_pass" "status=PASS"
assert_contains "mock_pass_vmlck" "$out_pass" "max_vm_lck_kib=4096"
assert_eq "mock_pass_summary_exists" "1" "$( [[ -f "$log_pass/summary.txt" ]] && echo 1 || echo 0 )"
leftover_scratch="$(find "$nvme_pass" -maxdepth 1 -name 'soc_stress_tmp.*' | wc -l)"
assert_eq "mock_pass_scratch_cleaned" "0" "$leftover_scratch"

# 5. Two-row hybrid fixture: dt=0.5 FAILS (1.80) while dt=1.0 PASSES (0.70) -> must FAIL
fx_2row="$TMP_ROOT/fx_2row"
make_fixture "$fx_2row" 921600 256000 62000 1.80 2.10 \
    "| hybrid T0+Ret+15K dt=1.0 | 0.50 | 0.60 | 0.70 | 0.90 | 0 | 0 |" ""
rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_2row" --nvme-dir "$TMP_ROOT/n2r" --log-dir "$TMP_ROOT/l2r")" || rc=$?
assert_eq "two_row_hybrid_rc" "1" "$rc"
assert_contains "two_row_hybrid_reason" "$out" "mali_p99_at_or_above_1_50_ms:1.800"

# 6. tier1 log format PASS fixture
fx_t1="$TMP_ROOT/fx_t1"
make_fixture "$fx_t1" 921600 256000 62000 0.92 1.15 "" ""
cat > "$fx_t1/mali.log" <<EOF
adex_tier1_bench: p50=0.41 ms p95=0.58 ms p99=0.72 ms max=0.95 ms
EOF
rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_t1" --nvme-dir "$TMP_ROOT/nt1" --log-dir "$TMP_ROOT/lt1")" || rc=$?
assert_eq "tier1_pass_rc" "0" "$rc"
assert_contains "tier1_pass_p99" "$out" "mali_p99_ms=0.720"

# 7. Malformed hybrid row ("...") fails cleanly with summary.txt (no ValueError crash)
fx_bad="$TMP_ROOT/fx_bad"
make_fixture "$fx_bad" 921600 256000 62000 0.92 1.15 "" ""
cat > "$fx_bad/mali.log" <<EOF
  | hybrid T0+Ret+15K dt=0.5 | ... | 0.81 | 0.92 | 1.15 | 0 | 0 |
EOF
rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_bad" --nvme-dir "$TMP_ROOT/nbad" --log-dir "$TMP_ROOT/lbad")" || rc=$?
assert_eq "malformed_hybrid_rc" "1" "$rc"
assert_contains "malformed_hybrid_reason" "$out" "missing_mali_latency"
assert_eq "malformed_hybrid_summary" "1" "$( [[ -f "$TMP_ROOT/lbad/summary.txt" ]] && echo 1 || echo 0 )"

# 8. --mock-sysfs FAIL: p99 > 2.50 ms emits revisit_trigger warning
fx_rev="$TMP_ROOT/fx_rev"
make_fixture "$fx_rev" 921600 256000 62000 2.75 3.10 "missed_10ms=0" ""
rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_rev" --nvme-dir "$TMP_ROOT/n2" --log-dir "$TMP_ROOT/l2")" || rc=$?
assert_eq "fail_revisit_rc" "1" "$rc"
assert_contains "fail_revisit_warn" "$out" "revisit_trigger"

# 9. --mock-sysfs FAIL: explicit missed_10ms=1 even when max < 10.0
fx_miss="$TMP_ROOT/fx_miss"
make_fixture "$fx_miss" 921600 256000 62000 0.85 1.50 "missed_10ms=1" ""
rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_miss" --nvme-dir "$TMP_ROOT/n3" --log-dir "$TMP_ROOT/l3")" || rc=$?
assert_eq "fail_missed_rc" "1" "$rc"
assert_contains "fail_missed_reason" "$out" "missed_10ms_windows:1"

# 10. --mock-sysfs FAIL: MemAvailable < 600 MiB, CmaFree missing, SoC temp >= 80 C
fx_mem="$TMP_ROOT/fx_mem"
make_fixture "$fx_mem" 563200 256000 62000 0.85 1.10 "missed_10ms=0" ""
rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_mem" --nvme-dir "$TMP_ROOT/n4" --log-dir "$TMP_ROOT/l4")" || rc=$?
assert_eq "fail_mem_rc" "1" "$rc"
assert_contains "fail_mem_reason" "$out" "mem_available_below_600_mib"

fx_nocma="$TMP_ROOT/fx_nocma"
make_fixture "$fx_nocma" 921600 256000 62000 0.85 1.10 "missed_10ms=0" ""
grep -v '^CmaFree:' "$fx_nocma/meminfo" > "$fx_nocma/meminfo.tmp"
mv "$fx_nocma/meminfo.tmp" "$fx_nocma/meminfo"
rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_nocma" --nvme-dir "$TMP_ROOT/n5" --log-dir "$TMP_ROOT/l5")" || rc=$?
assert_eq "fail_missing_cma_rc" "1" "$rc"
assert_contains "fail_missing_cma_reason" "$out" "missing_cma_free"

fx_tmp="$TMP_ROOT/fx_tmp"
make_fixture "$fx_tmp" 921600 256000 81000 0.85 1.10 "missed_10ms=0" ""
rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_tmp" --nvme-dir "$TMP_ROOT/n6" --log-dir "$TMP_ROOT/l6")" || rc=$?
assert_eq "fail_temp_rc" "1" "$rc"
assert_contains "fail_temp_reason" "$out" "soc_temp_at_or_above_80c"

# 11. --mock-sysfs FAIL: dmesg rkvenc/rknpu error + dmesg ring-buffer wraparound detection
fx_dm="$TMP_ROOT/fx_dm"
make_fixture "$fx_dm" 921600 256000 62000 0.85 1.10 "missed_10ms=0" "[ 99.1] rkvenc0: hardware timeout error"
rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_dm" --nvme-dir "$TMP_ROOT/n7" --log-dir "$TMP_ROOT/l7")" || rc=$?
assert_eq "fail_dmesg_rkvenc_rc" "1" "$rc"
assert_contains "fail_dmesg_rkvenc_reason" "$out" "dmesg_errors:1"

fx_wrap="$TMP_ROOT/fx_wrap"
make_fixture "$fx_wrap" 921600 256000 62000 0.85 1.10 "missed_10ms=0" ""
printf "[ 1.0] old_anchor_gone\n" > "$fx_wrap/dmesg_before.log"
printf "[ 500.0] rknpu: job timeout failure\n" > "$fx_wrap/dmesg_after.log"
rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_wrap" --nvme-dir "$TMP_ROOT/n8" --log-dir "$TMP_ROOT/l8")" || rc=$?
assert_eq "fail_dmesg_wrap_rc" "1" "$rc"
assert_contains "fail_dmesg_wrap_flag" "$out" "dmesg_wraparound=1"
assert_contains "fail_dmesg_wrap_err" "$out" "dmesg_errors:1"

# 12. Leading-zero octal args rejected cleanly (rc=2)
rc=0
bash "$GATE_SCRIPT" --dry-run --duration 08 >/dev/null 2>&1 || rc=$?
assert_eq "octal_duration_rc" "2" "$rc"
rc=0
bash "$GATE_SCRIPT" --dry-run --mali-cpu 09 >/dev/null 2>&1 || rc=$?
assert_eq "octal_cpu_rc" "2" "$rc"

# 13. Benign debug: lines do NOT false-positive on BUG:
fx_dbg="$TMP_ROOT/fx_dbg"
make_fixture "$fx_dbg" 921600 256000 62000 0.85 1.10 "missed_10ms=0" ""
printf "[ 10.1] debug: probe ok\n[ 10.2] rknpu debug: job ok\n[ 10.3] drm: debug: active\n" > "$fx_dbg/dmesg.log"
rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_dbg" --nvme-dir "$TMP_ROOT/ndbg" --log-dir "$TMP_ROOT/ldbg")" || rc=$?
assert_eq "dmesg_debug_pass_rc" "0" "$rc"
assert_contains "dmesg_debug_pass_zero" "$out" "dmesg_errors=0"

# 14. SoC stress dmesg faults fail (BUG:, CMA, OOM, Mali, rkvdec, NVMe)
idx_f=0
for fault_line in \
    "[ 20.0] kernel BUG: failure at mm/slab.c:123" \
    "[ 20.1] cma: cma_alloc: linux,cma: alloc failed, req-size: 64 pages" \
    "[ 20.2] Out of memory: Killed process 1234 (light_ai)" \
    "[ 20.3] mali fb000000.gpu: GPU_FAULT status=0x58" \
    "[ 20.4] rkvdec: hardware timeout error" \
    "[ 20.5] nvme nvme0: I/O timeout, aborting"; do
    idx_f=$((idx_f + 1))
    fx_f="$TMP_ROOT/fx_fault_$idx_f"
    make_fixture "$fx_f" 921600 256000 62000 0.85 1.10 "missed_10ms=0" "$fault_line"
    rc=0
    out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_f" --nvme-dir "$TMP_ROOT/nf_$idx_f" --log-dir "$TMP_ROOT/lf_$idx_f")" || rc=$?
    assert_eq "dmesg_fault_${idx_f}_rc" "1" "$rc"
    assert_contains "dmesg_fault_${idx_f}_err" "$out" "dmesg_errors:1"
done

# 15. CmaFree < 150 MiB fails
fx_cma_low="$TMP_ROOT/fx_cma_low"
make_fixture "$fx_cma_low" 921600 153599 62000 0.85 1.10 "missed_10ms=0" ""
rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_cma_low" --nvme-dir "$TMP_ROOT/ncl" --log-dir "$TMP_ROOT/lcl")" || rc=$?
assert_eq "fail_cma_low_rc" "1" "$rc"
assert_contains "fail_cma_low_reason" "$out" "cma_free_below_150_mib"

# 16. Exact boundary values: 600 MiB PASS, 150 MiB PASS, 80.0 C FAIL, 1.50 ms FAIL
fx_bpass="$TMP_ROOT/fx_bpass"
make_fixture "$fx_bpass" 614400 153600 79999 1.499 1.499 "missed_10ms=0" ""
rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_bpass" --nvme-dir "$TMP_ROOT/nbp" --log-dir "$TMP_ROOT/lbp")" || rc=$?
assert_eq "boundary_pass_rc" "0" "$rc"
assert_contains "boundary_pass_status" "$out" "status=PASS"

fx_btemp="$TMP_ROOT/fx_btemp"
make_fixture "$fx_btemp" 614400 153600 80000 1.00 1.10 "missed_10ms=0" ""
rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_btemp" --nvme-dir "$TMP_ROOT/nbt" --log-dir "$TMP_ROOT/lbt")" || rc=$?
assert_eq "boundary_temp80_rc" "1" "$rc"
assert_contains "boundary_temp80_reason" "$out" "soc_temp_at_or_above_80c:80.0"

fx_bp99="$TMP_ROOT/fx_bp99"
make_fixture "$fx_bp99" 614400 153600 62000 1.50 1.60 "missed_10ms=0" ""
rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_bp99" --nvme-dir "$TMP_ROOT/nbm" --log-dir "$TMP_ROOT/lbm")" || rc=$?
assert_eq "boundary_p99_150_rc" "1" "$rc"
assert_contains "boundary_p99_150_reason" "$out" "mali_p99_at_or_above_1_50_ms:1.500"

# 17. Steady-state full ring buffer: shorter line count with valid 3-line anchor -> no false wraparound
fx_steady="$TMP_ROOT/fx_steady"
make_fixture "$fx_steady" 921600 256000 62000 0.85 1.10 "missed_10ms=0" ""
printf "[1] kernel BUG: old pre-test boot error\n[2] b\n[3] c\n[4] d\n[5] e\n" > "$fx_steady/dmesg_before.log"
printf "[3] c\n[4] d\n[5] e\n[6] debug: steady\n" > "$fx_steady/dmesg_after.log"
rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_steady" --nvme-dir "$TMP_ROOT/nst" --log-dir "$TMP_ROOT/lst")" || rc=$?
assert_eq "dmesg_steady_rc" "0" "$rc"
assert_contains "dmesg_steady_nowrap" "$out" "dmesg_wraparound=0"
assert_contains "dmesg_steady_noerr" "$out" "dmesg_errors=0"

# 18. Optional KWS: without --kws-model -> dry-run omits flag and mock summary reports kws=disabled
rc=0
out="$(bash "$GATE_SCRIPT" --dry-run --nvme-dir "$TMP_ROOT/nk0" --log-dir "$TMP_ROOT/lk0")" || rc=$?
assert_eq "no_kws_dry_rc" "0" "$rc"
assert_contains "no_kws_dry_status" "$out" "kws=disabled"
if echo "$out" | grep -q -- "--kws-model"; then
    echo "FAIL [no_kws_dry_no_flag]: unexpected --kws-model in dry-run output" >&2
    FAIL_COUNT=$((FAIL_COUNT + 1))
else
    PASS_COUNT=$((PASS_COUNT + 1))
fi
rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_steady" --nvme-dir "$TMP_ROOT/nk1" --log-dir "$TMP_ROOT/lk1")" || rc=$?
assert_eq "no_kws_mock_rc" "0" "$rc"
assert_contains "no_kws_mock_kws" "$out" "kws=disabled"

# 19. Explicit readable --kws-model -> dry-run passes flag and mock summary reports kws=enabled
fake_kws="$TMP_ROOT/fake_kws.rknn"
printf "fake-rknn" > "$fake_kws"
rc=0
out="$(bash "$GATE_SCRIPT" --dry-run --kws-model "$fake_kws" --nvme-dir "$TMP_ROOT/nk2" --log-dir "$TMP_ROOT/lk2")" || rc=$?
assert_eq "with_kws_dry_rc" "0" "$rc"
assert_contains "with_kws_dry_status" "$out" "kws=enabled"
assert_contains "with_kws_dry_flag" "$out" "--kws-model $fake_kws"
rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_steady" --kws-model "$fake_kws" --nvme-dir "$TMP_ROOT/nk3" --log-dir "$TMP_ROOT/lk3")" || rc=$?
assert_eq "with_kws_mock_rc" "0" "$rc"
assert_contains "with_kws_mock_kws" "$out" "kws=enabled"

# 20. Unreadable or empty --kws-model -> fail closed with exit 2
rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_steady" --kws-model "$TMP_ROOT/missing_kws.rknn" \
    --nvme-dir "$TMP_ROOT/nk4" --log-dir "$TMP_ROOT/lk4" 2>&1)" || rc=$?
assert_eq "unreadable_kws_rc" "2" "$rc"
assert_contains "unreadable_kws_err" "$out" "readable file"

rc=0
out="$(bash "$GATE_SCRIPT" --mock-sysfs "$fx_steady" --kws-model "" --nvme-dir "$TMP_ROOT/nk5" --log-dir "$TMP_ROOT/lk5" 2>&1)" || rc=$?
assert_eq "empty_kws_rc" "2" "$rc"
assert_contains "empty_kws_err" "$out" "non-empty"

echo "test_soc_stress_gate: $PASS_COUNT passed, $FAIL_COUNT failed"
[[ "$FAIL_COUNT" -eq 0 ]]
