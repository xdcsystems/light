#!/bin/bash
# SPDX-License-Identifier: MIT
# scripts/soc_stress_gate.sh
# PR-W3-03 (PR-B6-STRESS-CMA-BUS): Full SoC LPDDR4X bus, CMA, thermal, and Mali p99 stress gate.
# Launches all DMA masters concurrently (light_ai --pool 2 on CORE_0/1, light-ai-voice on CORE_2,
# Mali T0+T1 15K benchmark pinned on A76, and NVMe scratch I/O) and enforces hard acceptance gates.
# Supports --dry-run and --mock-sysfs <dir> for deterministic host/CI validation without RK3588.

set -euo pipefail

SCRIPT_PATH="$(readlink -f "$0")"
PROJ_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd -P)"

DURATION_S=60
SAMPLE_INTERVAL_S=1
BUILD_DIR="$PROJ_ROOT/build"
NVME_DIR="$PROJ_ROOT/build/soc_stress_nvme"
LOG_DIR=""
CACHE_DIR="${TMPDIR:-$PROJ_ROOT/build}/biocore_ocl_cache"
LIGHT_AI_ARGS=""
KWS_MODEL=""
KWS_MODEL_SET=0
MALI_MODE="hybrid"
MALI_CPU="4"
NVME_BLOCK_MIB=64
SET_GOVERNORS=0
DRY_RUN=0
MOCK_SYSFS=""

CHILD_PIDS=()
EXTRA_FAILURES=()
NVME_SCRATCH_DIR=""
CLEANED=0
USE_SETSID=0

usage() {
    cat <<'EOF'
Usage: scripts/soc_stress_gate.sh [options]

Options:
  --duration <sec>           Stress duration in seconds (alias: --duration-s, default: 60)
  --duration-s <sec>         Stress duration in seconds (default: 60)
  --sample-interval-s <sec>  Telemetry sampling interval in seconds (default: 1)
  --build-dir <dir>          Build directory with binaries (default: <repo>/build)
  --nvme-dir <dir>           Writable NVMe directory for scratch I/O
  --log-dir <dir>            Output directory for logs and summary.txt
  --cache-dir <dir>          OpenCL kernel cache directory for Mali benchmark
  --light-ai-args "<args>"   Extra space-separated arguments for light_ai alongside --pool 2
  --kws-model <path>         Optional KWS RKNN model path for light-ai-voice (omit for kws=disabled)
  --mali-mode <hybrid|tier1> Mali benchmark mode (default: hybrid)
  --mali-cpu <n>             CPU core for taskset pinning of Mali benchmark (default: 4)
  --nvme-block-mib <N>       Scratch I/O file size in MiB (default: 64)
  --set-governors            Invoke scripts/set_governors.sh before launch in live mode
  --dry-run                  Print resolved plan and gates without launching processes
  --mock-sysfs <dir>         Evaluate synthetic fixtures from <dir> (deterministic CI mode)
  -h, --help                 Show this help message
EOF
}

is_pos_int() {
    [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

is_nonneg_int() {
    [[ "$1" =~ ^(0|[1-9][0-9]*)$ ]]
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --duration|--duration-s)
            [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
            DURATION_S="$2"; shift 2 ;;
        --sample-interval-s)
            [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
            SAMPLE_INTERVAL_S="$2"; shift 2 ;;
        --build-dir)
            [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
            BUILD_DIR="$2"; shift 2 ;;
        --nvme-dir)
            [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
            NVME_DIR="$2"; shift 2 ;;
        --log-dir)
            [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
            LOG_DIR="$2"; shift 2 ;;
        --cache-dir)
            [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
            CACHE_DIR="$2"; shift 2 ;;
        --light-ai-args)
            [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
            LIGHT_AI_ARGS="$2"; shift 2 ;;
        --kws-model)
            [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
            [[ -n "$2" ]] || { echo "ERROR: --kws-model requires a non-empty path" >&2; exit 2; }
            KWS_MODEL="$2"; KWS_MODEL_SET=1; shift 2 ;;
        --mali-mode)
            [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
            MALI_MODE="$2"; shift 2 ;;
        --mali-cpu)
            [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
            MALI_CPU="$2"; shift 2 ;;
        --nvme-block-mib)
            [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
            NVME_BLOCK_MIB="$2"; shift 2 ;;
        --set-governors)
            SET_GOVERNORS=1; shift ;;
        --dry-run)
            DRY_RUN=1; shift ;;
        --mock-sysfs)
            [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
            MOCK_SYSFS="$2"; shift 2 ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            usage >&2
            exit 2 ;;
    esac
done

if [[ -z "$LOG_DIR" ]]; then
    LOG_DIR="$BUILD_DIR/soc_stress_logs"
fi

[[ -n "$NVME_DIR" ]] || { echo "ERROR: --nvme-dir cannot be empty" >&2; exit 2; }
is_pos_int "$DURATION_S" || { echo "ERROR: --duration-s must be a positive integer" >&2; exit 2; }
is_pos_int "$SAMPLE_INTERVAL_S" || { echo "ERROR: --sample-interval-s must be a positive integer" >&2; exit 2; }
is_nonneg_int "$MALI_CPU" || { echo "ERROR: --mali-cpu must be a non-negative integer" >&2; exit 2; }
is_pos_int "$NVME_BLOCK_MIB" || { echo "ERROR: --nvme-block-mib must be a positive integer" >&2; exit 2; }

if [[ "$MALI_MODE" != "hybrid" && "$MALI_MODE" != "tier1" ]]; then
    echo "ERROR: --mali-mode must be 'hybrid' or 'tier1'" >&2
    exit 2
fi

if [[ "$MALI_MODE" == "hybrid" ]]; then
    MALI_BIN="$BUILD_DIR/biocore_mali_bench"
else
    MALI_BIN="$BUILD_DIR/adex_tier1_bench"
fi

LIGHT_AI_BIN="$BUILD_DIR/light_ai"
VOICE_BIN="$BUILD_DIR/light-ai-voice"

LIGHT_AI_EXTRA_ARGS=()
if [[ -n "$LIGHT_AI_ARGS" ]]; then
    set -f
    read -r -a LIGHT_AI_EXTRA_ARGS <<< "$LIGHT_AI_ARGS"
    set +f
fi

KWS_STATUS="disabled"
if [[ "$KWS_MODEL_SET" -eq 1 ]]; then
    KWS_STATUS="enabled"
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "mode=dry_run"
    echo "duration_s=$DURATION_S"
    echo "sample_interval_s=$SAMPLE_INTERVAL_S"
    echo "kws=$KWS_STATUS"
    echo "light_ai_cmd=$LIGHT_AI_BIN --pool 2 ${LIGHT_AI_EXTRA_ARGS[*]:-}"
    if [[ "$KWS_MODEL_SET" -eq 1 ]]; then
        echo "voice_cmd=$VOICE_BIN --kws-model $KWS_MODEL"
    else
        echo "voice_cmd=$VOICE_BIN"
    fi
    if [[ "$MALI_MODE" == "hybrid" ]]; then
        echo "mali_cmd=taskset -c $MALI_CPU $MALI_BIN --cache-dir $CACHE_DIR --hybrid"
    else
        echo "mali_cmd=taskset -c $MALI_CPU $MALI_BIN --neurons 15000 --steps 2000 --warmup 100 --cache-dir $CACHE_DIR --dt 0.5"
    fi
    echo "nvme_dir=$NVME_DIR"
    echo "nvme_block_mib=$NVME_BLOCK_MIB"
    echo "log_dir=$LOG_DIR"
    echo "gates=mali_p99_ms<1.50,missed_10ms==0,mem_avail_mib>=600,cma_free_mib>=150,temp_c<80,dmesg_errors==0"
    echo "status=DRY_RUN_OK"
    exit 0
fi

is_pid_running() {
    local pid="$1"
    [[ -n "$pid" ]] || return 1
    kill -0 "$pid" 2>/dev/null || return 1
    if [[ -r "/proc/$pid/stat" ]]; then
        local stat_line="" rest="" st=""
        if IFS= read -r stat_line < "/proc/$pid/stat" 2>/dev/null; then
            rest="${stat_line##*) }"
            st="${rest%% *}"
            [[ "$st" != "Z" ]] || return 1
        else
            return 1
        fi
    fi
    return 0
}

require_non_emmc_non_tmpfs_dir() {
    local label="$1"
    local dir="$2"
    local ancestor="$dir"
    while [[ ! -e "$ancestor" && "$ancestor" != "/" ]]; do
        ancestor="$(dirname "$ancestor")"
    done
    command -v findmnt >/dev/null 2>&1 || {
        echo "ERROR: findmnt is required to verify $label ($dir) is not on eMMC or tmpfs/ramfs" >&2
        exit 2
    }
    local src="" fstype="" root_src=""
    read -r src fstype < <(findmnt -n -o SOURCE,FSTYPE -T "$ancestor" 2>/dev/null) || {
        echo "ERROR: findmnt failed for $label ($ancestor)" >&2
        exit 2
    }
    root_src="$(findmnt -n -o SOURCE / 2>/dev/null || true)"
    if [[ -z "$src" || -z "$fstype" ]]; then
        echo "ERROR: cannot determine mount source/fstype for $label ($ancestor)" >&2
        exit 2
    fi
    if [[ "$fstype" == "tmpfs" || "$fstype" == "ramfs" ]]; then
        echo "ERROR: $label ($dir) resolves to RAM filesystem ($fstype via $ancestor); pass --nvme-dir on NVMe" >&2
        exit 2
    fi
    if [[ "$src" == "$root_src" || "$src" == /dev/mmcblk* ]]; then
        echo "ERROR: $label ($dir) resolves to eMMC ($src via $ancestor); pass --nvme-dir on NVMe" >&2
        exit 2
    fi
}

signal_child_tree() {
    local sig="$1"
    local pid="$2"
    [[ -n "$pid" ]] || return 0
    if [[ "$USE_SETSID" -eq 1 ]]; then
        kill "-$sig" -- "-$pid" 2>/dev/null || true
    fi
    if command -v pkill >/dev/null 2>&1; then
        pkill "-$sig" -P "$pid" 2>/dev/null || true
    fi
    kill "-$sig" "$pid" 2>/dev/null || true
}

cleanup() {
    if [[ "$CLEANED" -eq 1 ]]; then
        return 0
    fi
    CLEANED=1
    trap '' INT TERM HUP
    local pid
    for pid in "${CHILD_PIDS[@]:-}"; do
        if is_pid_running "$pid"; then
            signal_child_tree TERM "$pid"
        fi
    done
    local wait_try=0
    while [[ "$wait_try" -lt 10 ]]; do
        local any_alive=0
        for pid in "${CHILD_PIDS[@]:-}"; do
            if is_pid_running "$pid"; then
                any_alive=1
            fi
        done
        [[ "$any_alive" -eq 0 ]] && break
        sleep 0.5
        wait_try=$((wait_try + 1))
    done
    for pid in "${CHILD_PIDS[@]:-}"; do
        if is_pid_running "$pid"; then
            signal_child_tree KILL "$pid"
        fi
        if [[ -n "$pid" ]]; then
            wait "$pid" 2>/dev/null || true
        fi
    done
    if [[ -n "$NVME_SCRATCH_DIR" && "$NVME_SCRATCH_DIR" != "/" && ! -L "$NVME_SCRATCH_DIR" \
          && -d "$NVME_SCRATCH_DIR" && "$(basename "$NVME_SCRATCH_DIR")" == "soc_stress_tmp.$$" ]]; then
        rm -rf -- "$NVME_SCRATCH_DIR"
    fi
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

evaluate_gates() {
    local mode="$1"
    local samples_path="$2"
    local mali_log_path="$3"
    local dmesg_path="$4"
    local summary_path="$5"
    local extra_fail_csv="$6"
    local wrap_flag="$7"
    local kws_status="${8:-disabled}"
    python3 - "$mode" "$samples_path" "$mali_log_path" "$dmesg_path" \
        "$summary_path" "$extra_fail_csv" "$wrap_flag" "$kws_status" <<'PY'
import math
import re
import sys

(
    mode,
    samples_path,
    mali_path,
    dmesg_path,
    summary_path,
    extra_fail_csv,
    wrap_flag,
    kws_status,
) = sys.argv[1:9]

failures = []
if extra_fail_csv:
    for item in extra_fail_csv.split(","):
        item = item.strip()
        if item:
            failures.append(item)

# 1. Parse samples TSV: mem_avail_kib, cma_free_kib, vm_lck_kib, max_temp_mc
min_mem_kib = None
min_cma_kib = None
max_vmlck_kib = 0
max_temp_mc = None
sample_rows = 0

try:
    with open(samples_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            sample_rows += 1
            mem_s, cma_s, vml_s, tmp_s = parts[0], parts[1], parts[2], parts[3]
            if mem_s != "NA":
                v = int(mem_s)
                min_mem_kib = v if min_mem_kib is None else min(min_mem_kib, v)
            if cma_s != "NA":
                v = int(cma_s)
                min_cma_kib = v if min_cma_kib is None else min(min_cma_kib, v)
            if vml_s != "NA":
                max_vmlck_kib = max(max_vmlck_kib, int(vml_s))
            if tmp_s != "NA":
                v = int(tmp_s)
                max_temp_mc = v if max_temp_mc is None else max(max_temp_mc, v)
except (OSError, ValueError) as exc:
    failures.append(f"samples_read_error:{exc}")

if sample_rows == 0:
    failures.append("no_telemetry_samples")

min_mem_mib = (min_mem_kib / 1024.0) if min_mem_kib is not None else None
min_cma_mib = (min_cma_kib / 1024.0) if min_cma_kib is not None else None
max_temp_c = (max_temp_mc / 1000.0) if max_temp_mc is not None else None

if min_mem_mib is None:
    failures.append("missing_mem_available")
elif min_mem_mib < 600.0:
    failures.append(f"mem_available_below_600_mib:{min_mem_mib:.1f}")

if min_cma_mib is None:
    failures.append("missing_cma_free")
elif min_cma_mib < 150.0:
    failures.append(f"cma_free_below_150_mib:{min_cma_mib:.1f}")

if max_temp_c is None:
    failures.append("missing_soc_temp")
elif max_temp_c >= 80.0:
    failures.append(f"soc_temp_at_or_above_80c:{max_temp_c:.1f}")

# 2. Parse Mali latency log (anchor strictly on dt=0.5 for hybrid so dt=1.0 never overwrites it)
p50 = p95 = p99 = max_ms = None
missed_10ms = None
missed_source = "missing"

num = r"[0-9]+(?:\.[0-9]+)?"
hybrid_dt05_re = re.compile(
    rf"\|\s*hybrid[^|]*dt=0\.5\s*\|\s*({num})\s*\|\s*({num})\s*\|\s*({num})\s*\|\s*({num})\s*\|"
)
tier1_re = re.compile(
    rf"p50=({num})\s*ms\s+p95=({num})\s*ms\s+p99=({num})\s*ms\s+max=({num})\s*ms"
)
missed_re = re.compile(r"missed_10ms\s*=\s*([0-9]+)")

try:
    with open(mali_path, "r", encoding="utf-8", errors="replace") as f:
        mali_text = f.read()
    for m in hybrid_dt05_re.finditer(mali_text):
        try:
            vals = [float(m.group(i)) for i in range(1, 5)]
        except ValueError:
            failures.append("mali_parse_error")
            continue
        if p99 is None or vals[2] > p99:
            p50, p95, p99 = vals[0], vals[1], vals[2]
        max_ms = vals[3] if max_ms is None else max(max_ms, vals[3])
    if p99 is None:
        for m in tier1_re.finditer(mali_text):
            try:
                vals = [float(m.group(i)) for i in range(1, 5)]
            except ValueError:
                failures.append("mali_parse_error")
                continue
            if p99 is None or vals[2] > p99:
                p50, p95, p99 = vals[0], vals[1], vals[2]
            max_ms = vals[3] if max_ms is None else max(max_ms, vals[3])
    for m in missed_re.finditer(mali_text):
        val = int(m.group(1))
        missed_10ms = val if missed_10ms is None else max(missed_10ms, val)
        missed_source = "explicit"
except OSError as exc:
    failures.append(f"mali_log_read_error:{exc}")

if p99 is None or max_ms is None or not (math.isfinite(p99) and math.isfinite(max_ms)):
    failures.append("missing_mali_latency")
else:
    if missed_10ms is None:
        missed_10ms = 1 if max_ms >= 10.0 else 0
        missed_source = "derived_from_max"

revisit_warning = 0
if p99 is not None:
    if p99 > 2.50:
        revisit_warning = 1
    if p99 >= 1.50:
        failures.append(f"mali_p99_at_or_above_1_50_ms:{p99:.3f}")

if missed_10ms is None:
    failures.append("missing_missed_10ms")
elif missed_10ms > 0:
    failures.append(f"missed_10ms_windows:{missed_10ms}")

if max_ms is not None and max_ms >= 10.0 and "missed_10ms_windows" not in " ".join(failures):
    failures.append(f"mali_max_at_or_above_10ms:{max_ms:.3f}")

# 3. Scan dmesg for Oops / BUG / panic / lockup / OOM / CMA / Mali / MPP / NPU / NVMe errors
dmesg_err_re = re.compile(
    r"(?:\bBUG:"
    r"|(?i:\bOops\b|Unable to handle|Kernel panic|soft lockup|hard lockup"
    r"|Out of memory|oom-killer|GPU_FAULT|Unhandled Page fault"
    r"|\b(?:cma_alloc|alloc_contig_range|dma_alloc_coherent)\b[^\n]*(?:fail|error|busy|cannot|unable)"
    r"|\b(?:mali|kbase)[a-z0-9_]*\b[^\n]*(?:error|fail|timeout|reset|fault|hung)"
    r"|\b(?:rkvenc|rkvdec|mpp|rknpu|nvme)[a-z0-9_]*\b[^\n]*(?:error|fail|timeout|reset)))"
)
dmesg_errors = 0
try:
    with open(dmesg_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if dmesg_err_re.search(line):
                dmesg_errors += 1
except OSError as exc:
    failures.append(f"dmesg_read_error:{exc}")

if dmesg_errors > 0:
    failures.append(f"dmesg_errors:{dmesg_errors}")

status = "PASS" if not failures else "FAIL"

def fmt_f(v):
    return "NA" if v is None else f"{v:.3f}"

lines = [
    f"mode={mode}",
    f"status={status}",
    f"kws={kws_status}",
    f"samples={sample_rows}",
    f"mali_p50_ms={fmt_f(p50)}",
    f"mali_p95_ms={fmt_f(p95)}",
    f"mali_p99_ms={fmt_f(p99)}",
    f"mali_max_ms={fmt_f(max_ms)}",
    f"missed_10ms={'NA' if missed_10ms is None else missed_10ms}",
    f"missed_10ms_source={missed_source}",
    f"min_mem_available_mib={fmt_f(min_mem_mib)}",
    f"min_cma_free_mib={fmt_f(min_cma_mib)}",
    f"max_vm_lck_kib={max_vmlck_kib}",
    f"max_soc_temp_c={fmt_f(max_temp_c)}",
    f"dmesg_errors={dmesg_errors}",
    f"dmesg_wraparound={wrap_flag}",
    f"revisit_warning={revisit_warning}",
    f"failures={','.join(failures) if failures else 'none'}",
]
if revisit_warning == 1:
    lines.append("WARNING: revisit_trigger mali_p99_ms > 2.5 ms")

out = "\n".join(lines) + "\n"
with open(summary_path, "w", encoding="utf-8") as f:
    f.write(out)
sys.stdout.write(out)
sys.exit(0 if status == "PASS" else 1)
PY
}

sample_from_files() {
    local meminfo_file="$1"
    local status_files="$2"
    local thermal_glob="$3"
    local out_file="$4"
    python3 - "$meminfo_file" "$status_files" "$thermal_glob" "$out_file" <<'PY'
import glob
import re
import sys

meminfo_file, status_files_csv, thermal_glob, out_file = sys.argv[1:5]

mem_avail = "NA"
cma_free = "NA"
try:
    with open(meminfo_file, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                m = re.search(r"(\d+)", line)
                if m:
                    mem_avail = m.group(1)
            elif line.startswith("CmaFree:"):
                m = re.search(r"(\d+)", line)
                if m:
                    cma_free = m.group(1)
except OSError:
    pass

vmlck_sum = 0
vmlck_found = False
for sp in status_files_csv.split(","):
    sp = sp.strip()
    if not sp:
        continue
    try:
        with open(sp, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("VmLck:"):
                    m = re.search(r"(\d+)", line)
                    if m:
                        vmlck_sum += int(m.group(1))
                        vmlck_found = True
    except OSError:
        pass
vmlck_str = str(vmlck_sum) if vmlck_found else "NA"

max_temp = None
for tp in glob.glob(thermal_glob):
    try:
        with open(tp, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read().strip()
        if raw:
            val = int(raw)
            max_temp = val if max_temp is None else max(max_temp, val)
    except (OSError, ValueError):
        pass
temp_str = str(max_temp) if max_temp is not None else "NA"

with open(out_file, "a", encoding="utf-8") as f:
    f.write(f"{mem_avail}\t{cma_free}\t{vmlck_str}\t{temp_str}\n")
PY
}

compute_dmesg_delta() {
    local before_file="$1"
    local after_file="$2"
    local delta_file="$3"
    python3 - "$before_file" "$after_file" "$delta_file" <<'PY'
import sys

before_path, after_path, delta_path = sys.argv[1:4]
with open(before_path, "r", encoding="utf-8", errors="replace") as f:
    before_lines = f.read().splitlines()
with open(after_path, "r", encoding="utf-8", errors="replace") as f:
    after_lines = f.read().splitlines()

wrap = 0
if not before_lines:
    delta = after_lines
else:
    k = min(3, len(before_lines))
    anchor = before_lines[-k:]
    idx = -1
    for i in range(len(after_lines) - k, -1, -1):
        if after_lines[i:i + k] == anchor:
            idx = i
            break
    if idx == -1:
        # Ring buffer wrapped or cleared: fail-safe by scanning full after log.
        wrap = 1
        delta = after_lines
    else:
        delta = after_lines[idx + k:]

with open(delta_path, "w", encoding="utf-8") as f:
    if delta:
        f.write("\n".join(delta) + "\n")
print(wrap)
PY
}

# --- Deterministic Host/CI Mock Mode ---
if [[ -n "$MOCK_SYSFS" ]]; then
    if [[ ! -d "$MOCK_SYSFS" ]]; then
        echo "ERROR: --mock-sysfs directory does not exist: $MOCK_SYSFS" >&2
        exit 2
    fi
    mkdir -p "$LOG_DIR" "$NVME_DIR"
    SAMPLES_FILE="$LOG_DIR/samples.tsv"
    SUMMARY_FILE="$LOG_DIR/summary.txt"
    DMESG_LOG="$LOG_DIR/dmesg_delta.log"
    MALI_LOG="$LOG_DIR/mali.log"
    : > "$SAMPLES_FILE"
    NVME_SCRATCH_DIR="$NVME_DIR/soc_stress_tmp.$$"
    mkdir -p "$NVME_SCRATCH_DIR"
    sample_from_files "$MOCK_SYSFS/meminfo" "$MOCK_SYSFS/status" "$MOCK_SYSFS/thermal/thermal_zone*/temp" "$SAMPLES_FILE"
    if [[ -f "$MOCK_SYSFS/mali.log" ]]; then
        cp "$MOCK_SYSFS/mali.log" "$MALI_LOG"
    else
        : > "$MALI_LOG"
    fi
    WRAP_FLAG=0
    if [[ -f "$MOCK_SYSFS/dmesg_before.log" && -f "$MOCK_SYSFS/dmesg_after.log" ]]; then
        WRAP_FLAG="$(compute_dmesg_delta "$MOCK_SYSFS/dmesg_before.log" "$MOCK_SYSFS/dmesg_after.log" "$DMESG_LOG")"
    elif [[ -f "$MOCK_SYSFS/dmesg.log" ]]; then
        cp "$MOCK_SYSFS/dmesg.log" "$DMESG_LOG"
    else
        : > "$DMESG_LOG"
    fi
    if [[ "$KWS_MODEL_SET" -eq 1 && ! -r "$KWS_MODEL" ]]; then
        echo "ERROR: --kws-model must point to a readable file" >&2
        exit 2
    fi
    evaluate_gates "mock_sysfs" "$SAMPLES_FILE" "$MALI_LOG" "$DMESG_LOG" "$SUMMARY_FILE" "" "$WRAP_FLAG" "$KWS_STATUS"
    exit $?
fi

# --- Live RK3588 Fail-Closed Preflight ---
[[ -x "$LIGHT_AI_BIN" ]] || { echo "ERROR: missing executable $LIGHT_AI_BIN" >&2; exit 2; }
[[ -x "$VOICE_BIN" ]] || { echo "ERROR: missing executable $VOICE_BIN" >&2; exit 2; }
[[ -x "$MALI_BIN" ]] || { echo "ERROR: missing executable $MALI_BIN" >&2; exit 2; }
if [[ "$KWS_MODEL_SET" -eq 1 ]]; then
    [[ -n "$KWS_MODEL" && -r "$KWS_MODEL" ]] || { echo "ERROR: --kws-model must point to a readable file" >&2; exit 2; }
fi
[[ -r /proc/meminfo ]] || { echo "ERROR: /proc/meminfo is not readable" >&2; exit 2; }
command -v taskset >/dev/null 2>&1 || { echo "ERROR: taskset is required for pinned A76 Mali execution" >&2; exit 2; }
command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 is required for telemetry and gate evaluation" >&2; exit 2; }

if [[ -f "$PROJ_ROOT/scripts/storage_guard.sh" ]]; then
    command -v findmnt >/dev/null 2>&1 || { echo "ERROR: findmnt is required for storage_guard preflight" >&2; exit 2; }
    # shellcheck source=/dev/null
    source "$PROJ_ROOT/scripts/storage_guard.sh"
    STORAGE_GUARD_STRICT=1 storage_guard "soc_stress_nvme" "$NVME_DIR" || exit 2
    STORAGE_GUARD_STRICT=1 storage_guard "soc_stress_logs" "$LOG_DIR" || exit 2
fi
require_non_emmc_non_tmpfs_dir "soc_stress_nvme" "$NVME_DIR"
require_non_emmc_non_tmpfs_dir "soc_stress_logs" "$LOG_DIR"

if [[ "$SET_GOVERNORS" -eq 1 ]]; then
    [[ -x "$PROJ_ROOT/scripts/set_governors.sh" ]] || {
        echo "ERROR: missing executable $PROJ_ROOT/scripts/set_governors.sh" >&2
        exit 2
    }
fi

THERMAL_FILES=(/sys/class/thermal/thermal_zone*/temp)
if [[ ! -r "${THERMAL_FILES[0]}" ]]; then
    echo "ERROR: no readable /sys/class/thermal/thermal_zone*/temp" >&2
    exit 2
fi

if command -v setsid >/dev/null 2>&1; then
    USE_SETSID=1
fi

read_dmesg_to_file() {
    local dst="$1"
    if dmesg > "$dst" 2>/dev/null; then
        return 0
    fi
    if sudo -n dmesg > "$dst" 2>/dev/null; then
        return 0
    fi
    return 1
}

mkdir -p "$LOG_DIR" "$NVME_DIR" "$CACHE_DIR"
SAMPLES_FILE="$LOG_DIR/samples.tsv"
SUMMARY_FILE="$LOG_DIR/summary.txt"
DMESG_LOG="$LOG_DIR/dmesg_delta.log"
MALI_LOG="$LOG_DIR/mali.log"
DMESG_BASE_FILE="$LOG_DIR/dmesg_before.log"

if ! read_dmesg_to_file "$DMESG_BASE_FILE"; then
    echo "ERROR: cannot read dmesg (neither direct nor sudo -n dmesg)" >&2
    exit 2
fi

NVME_SCRATCH_DIR="$NVME_DIR/soc_stress_tmp.$$"
mkdir -p "$NVME_SCRATCH_DIR"

if [[ "$SET_GOVERNORS" -eq 1 ]]; then
    "$PROJ_ROOT/scripts/set_governors.sh"
fi

: > "$SAMPLES_FILE"

launch_bg() {
    local log_path="$1"
    shift
    if [[ "$USE_SETSID" -eq 1 ]]; then
        setsid "$@" > "$log_path" 2>&1 &
    else
        "$@" > "$log_path" 2>&1 &
    fi
}

# 1. Vision + MPP dec/enc + RGA (CORE_0/1 via --pool 2)
launch_bg "$LOG_DIR/light_ai.log" "$LIGHT_AI_BIN" --pool 2 \
    ${LIGHT_AI_EXTRA_ARGS[@]+"${LIGHT_AI_EXTRA_ARGS[@]}"}
LIGHT_AI_PID=$!
CHILD_PIDS+=("$LIGHT_AI_PID")

# 2. Voice NPU daemon (sole owner of CORE_2)
VOICE_ARGS=()
if [[ "$KWS_MODEL_SET" -eq 1 ]]; then
    VOICE_ARGS+=(--kws-model "$KWS_MODEL")
fi
launch_bg "$LOG_DIR/voice.log" "$VOICE_BIN" ${VOICE_ARGS[@]+"${VOICE_ARGS[@]}"}
VOICE_PID=$!
CHILD_PIDS+=("$VOICE_PID")

# 3. Mali T0+T1 (15K) benchmark loop on pinned A76 core across the stress window
if [[ "$MALI_MODE" == "hybrid" ]]; then
    MALI_CMD=(taskset -c "$MALI_CPU" "$MALI_BIN" --cache-dir "$CACHE_DIR" --hybrid)
else
    MALI_CMD=(taskset -c "$MALI_CPU" "$MALI_BIN" --neurons 15000 --steps 2000 \
        --warmup 100 --cache-dir "$CACHE_DIR" --dt 0.5)
fi
launch_bg "$MALI_LOG" bash -c '
    set -uo pipefail
    duration_s="$1"
    shift
    SECONDS=0
    iter=0
    first_rc=0
    fail_count=0
    child_pid=""
    stop_req=0
    cleanup_mali() {
        stop_req=1
        if [[ -n "$child_pid" ]]; then
            kill -TERM "$child_pid" 2>/dev/null || true
            wait "$child_pid" 2>/dev/null || true
            child_pid=""
        fi
        if command -v pkill >/dev/null 2>&1; then
            pkill -TERM -P "$$" 2>/dev/null || true
        fi
        echo "mali_loop_summary iters=$iter fail_count=$fail_count first_rc=$first_rc interrupted=1"
        exit "$first_rc"
    }
    trap cleanup_mali TERM INT HUP
    while [[ "$stop_req" -eq 0 ]] && { [[ "$iter" -eq 0 ]] || [[ "$SECONDS" -lt "$duration_s" ]]; }; do
        iter=$((iter + 1))
        echo "=== mali_iter=$iter elapsed_s=$SECONDS ==="
        "$@" &
        child_pid=$!
        rc=0
        wait "$child_pid" || rc=$?
        child_pid=""
        if [[ "$stop_req" -eq 1 ]]; then
            break
        fi
        if [[ "$rc" -ne 0 ]]; then
            fail_count=$((fail_count + 1))
            if [[ "$first_rc" -eq 0 ]]; then
                first_rc="$rc"
            fi
            echo "mali_iter_rc=$rc iter=$iter"
        fi
    done
    echo "mali_loop_summary iters=$iter fail_count=$fail_count first_rc=$first_rc interrupted=0"
    exit "$first_rc"
' _ "$DURATION_S" "${MALI_CMD[@]}"
MALI_PID=$!
CHILD_PIDS+=("$MALI_PID")

# 4. Concurrent NVMe sequential write+fsync+direct-read workload
launch_bg "$LOG_DIR/nvme_io.log" bash -c '
    set -euo pipefail
    child_pid=""
    stop_req=0
    cleanup_io() {
        stop_req=1
        if [[ -n "$child_pid" ]]; then
            kill -TERM "$child_pid" 2>/dev/null || true
            wait "$child_pid" 2>/dev/null || true
            child_pid=""
        fi
        if command -v pkill >/dev/null 2>&1; then
            pkill -TERM -P "$$" 2>/dev/null || true
        fi
        exit 0
    }
    trap cleanup_io TERM INT HUP
    scratch_file="$1/nvme_io_probe.bin"
    block_mib="$2"
    iter=0
    while [[ "$stop_req" -eq 0 && "$iter" -lt 1000000 ]]; do
        dd if=/dev/zero of="$scratch_file" bs=1M count="$block_mib" conv=fsync status=none &
        child_pid=$!
        wait "$child_pid"
        child_pid=""
        if ! { dd if="$scratch_file" of=/dev/null bs=1M iflag=direct status=none & child_pid=$!; wait "$child_pid"; }; then
            child_pid=""
            echo "ERROR: nvme_io read dd with iflag=direct failed on $scratch_file" >&2
            exit 2
        fi
        child_pid=""
        iter=$((iter + 1))
    done
' _ "$NVME_SCRATCH_DIR" "$NVME_BLOCK_MIB"
NVME_PID=$!
CHILD_PIDS+=("$NVME_PID")

LIGHT_AI_DEAD=0
VOICE_DEAD=0
NVME_DEAD=0

SECONDS=0
while [[ "$SECONDS" -lt "$DURATION_S" ]]; do
    status_list="/proc/$LIGHT_AI_PID/status,/proc/$VOICE_PID/status"
    sample_from_files "/proc/meminfo" "$status_list" "/sys/class/thermal/thermal_zone*/temp" "$SAMPLES_FILE"
    if [[ "$LIGHT_AI_DEAD" -eq 0 ]] && ! is_pid_running "$LIGHT_AI_PID"; then
        LIGHT_AI_DEAD=1
        EXTRA_FAILURES+=("light_ai_exited_early")
    fi
    if [[ "$VOICE_DEAD" -eq 0 ]] && ! is_pid_running "$VOICE_PID"; then
        VOICE_DEAD=1
        EXTRA_FAILURES+=("voice_exited_early")
    fi
    if [[ "$NVME_DEAD" -eq 0 ]] && ! is_pid_running "$NVME_PID"; then
        NVME_DEAD=1
        EXTRA_FAILURES+=("nvme_io_exited_early")
    fi
    sleep "$SAMPLE_INTERVAL_S"
done

# Verify daemons survived the full window before teardown
if [[ "$LIGHT_AI_DEAD" -eq 0 ]] && ! is_pid_running "$LIGHT_AI_PID"; then
    EXTRA_FAILURES+=("light_ai_exited_early")
fi
if [[ "$VOICE_DEAD" -eq 0 ]] && ! is_pid_running "$VOICE_PID"; then
    EXTRA_FAILURES+=("voice_exited_early")
fi
if [[ "$NVME_DEAD" -eq 0 ]] && ! is_pid_running "$NVME_PID"; then
    EXTRA_FAILURES+=("nvme_io_exited_early")
fi

# Wait briefly for Mali bench to finish writing its latency table and verify exit code
wait_mali=0
while is_pid_running "$MALI_PID" && [[ "$wait_mali" -lt 30 ]]; do
    sleep 1
    wait_mali=$((wait_mali + 1))
done
if is_pid_running "$MALI_PID"; then
    EXTRA_FAILURES+=("mali_timed_out")
else
    MALI_RC=0
    wait "$MALI_PID" 2>/dev/null || MALI_RC=$?
    if [[ "$MALI_RC" -ne 0 ]]; then
        EXTRA_FAILURES+=("mali_exit_nonzero:$MALI_RC")
    fi
fi

DMESG_AFTER_FILE="$LOG_DIR/dmesg_after.log"
WRAP_FLAG=0
if ! read_dmesg_to_file "$DMESG_AFTER_FILE"; then
    EXTRA_FAILURES+=("dmesg_after_read_failed")
    : > "$DMESG_LOG"
else
    WRAP_FLAG="$(compute_dmesg_delta "$DMESG_BASE_FILE" "$DMESG_AFTER_FILE" "$DMESG_LOG")"
fi

cleanup
EXTRA_CSV=""
if [[ "${#EXTRA_FAILURES[@]}" -gt 0 ]]; then
    EXTRA_CSV="$(IFS=,; echo "${EXTRA_FAILURES[*]}")"
fi
evaluate_gates "live" "$SAMPLES_FILE" "$MALI_LOG" "$DMESG_LOG" "$SUMMARY_FILE" "$EXTRA_CSV" "$WRAP_FLAG" "$KWS_STATUS"
exit $?
