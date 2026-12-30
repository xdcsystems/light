#!/bin/bash
set -euo pipefail

MODE="${1:-on}"
STATE_FILE="${STATE_FILE:-/run/light_ai_rt.state}"
DMA_UNIT="light_ai-dma-latency.service"
RT_SLICE="${RT_SLICE:-light-ai-rt.slice}"
THP_FILE="/sys/kernel/mm/transparent_hugepage/enabled"
PROC_INTERRUPTS="${PROC_INTERRUPTS:-/proc/interrupts}"
PROC_IRQ_DIR="${PROC_IRQ_DIR:-/proc/irq}"
CGROUP_ROOT="${CGROUP_ROOT:-/sys/fs/cgroup}"

rt_slice_cpuset_path() {
    local slice="$1"
    local base="${slice%.slice}"
    local path="$CGROUP_ROOT"
    local prefix="" part
    local -a parts=()
    IFS='-' read -r -a parts <<< "$base"
    for part in "${parts[@]}"; do
        [ -z "$part" ] && continue
        if [ -z "$prefix" ]; then
            prefix="$part"
        else
            prefix="${prefix}-${part}"
        fi
        path="${path}/${prefix}.slice"
    done
    printf '%s/cpuset.cpus.effective\n' "$path"
}

pin_irq() {
    local pattern="$1" cpus="$2"
    [ -r "$PROC_INTERRUPTS" ] || return 0
    awk -v pat="$pattern" '$0 ~ pat {gsub(/:/, "", $1); print $1}' "$PROC_INTERRUPTS" | while read -r irq; do
        if [ -w "$PROC_IRQ_DIR/$irq/smp_affinity_list" ]; then
            echo "$cpus" > "$PROC_IRQ_DIR/$irq/smp_affinity_list" 2>/dev/null || true
        fi
    done
}

case "$MODE" in
    on)
        systemctl stop irqbalance 2>/dev/null || true

        for u in init.scope system.slice user.slice; do
            systemctl set-property --runtime "$u" AllowedCPUs=0-3
        done

        # Keep dedicated RT slice outside system.slice so A76 cores remain usable
        systemctl set-property --runtime "$RT_SLICE" AllowedCPUs=0-7 2>/dev/null || true

        # Save original VM/THP values once (repeated "on" will not overwrite them)
        if [ ! -f "$STATE_FILE" ]; then
            {
                [ -r /proc/sys/vm/swappiness ]    && echo "SWAPPINESS=$(cat /proc/sys/vm/swappiness)"
                [ -r /proc/sys/vm/stat_interval ] && echo "STAT_INTERVAL=$(cat /proc/sys/vm/stat_interval)"
                if [ -r /proc/sys/kernel/sched_rt_runtime_us ]; then
                    rt_cur="$(cat /proc/sys/kernel/sched_rt_runtime_us)"
                    [ "${rt_cur:-0}" -le 0 ] 2>/dev/null && rt_cur=950000
                    echo "SCHED_RT_RUNTIME_US=$rt_cur"
                fi
                if [ -r "$THP_FILE" ]; then
                    thp_cur="$(sed -n 's/.*\[\([^]]*\)\].*/\1/p' "$THP_FILE")"
                    [ -n "$thp_cur" ] && echo "THP=$thp_cur"
                fi
            } > "$STATE_FILE"
        fi

        # Reduce kernel memory background noise (MemorySwapMax=0; swap is disabled on systemd units)
        [ -w /proc/sys/vm/swappiness ]    && echo 1  > /proc/sys/vm/swappiness
        [ -w /proc/sys/vm/stat_interval ] && echo 60 > /proc/sys/vm/stat_interval
        [ -w "$THP_FILE" ]                && echo never > "$THP_FILE" 2>/dev/null || true

        # Disable RT throttling strictly when watchdog is active
        if [ "${ENABLE_RT_UNLIMITED:-0}" = "1" ] && [ -w /proc/sys/kernel/sched_rt_runtime_us ]; then
            echo -1 > /proc/sys/kernel/sched_rt_runtime_us 2>/dev/null || true
        fi

        # Disable deep C-states during RT run (fd kept open in system.slice)
        if [ "${SKIP_DMA_LATENCY:-0}" != "1" ] && [ -w /dev/cpu_dma_latency ]; then
            if ! systemctl is-active --quiet "$DMA_UNIT"; then
                systemctl reset-failed "$DMA_UNIT" 2>/dev/null || true
                systemd-run --unit="$DMA_UNIT" --collect \
                    --slice=system.slice \
                    --description="Hold /dev/cpu_dma_latency=0 for light_ai RT isolation" \
                    /bin/bash -c 'exec 3>/dev/cpu_dma_latency && printf "\000\000\000\000" >&3 && exec sleep infinity' \
                    >/dev/null 2>&1 || true
            fi
        fi

        # System and network IRQs -> A55 (0-3)
        pin_irq 'eth0-'        '0-3'
        pin_irq 'dw-mci'       '0-1'
        pin_irq 'mmc0'         '0-1'
        pin_irq 'saradc'       '0-1'
        pin_irq 'i2c|spi'      '0-1'
        pin_irq 'xhci-hcd'     '2'

        # GPU and H.264 encoder IRQs -> A55 (0-3) to keep CPU 4 (pipeline main) clear
        pin_irq 'fb000000\.gpu' '0-3'
        pin_irq 'rkvenc-core'   '0-3'

        # RGA and JPEG IRQs -> A55 (0-3) to avoid colliding with CPU 4 (pipeline main / Mali bench)
        pin_irq 'rga3'          '0-3'
        pin_irq 'rga2'          '0-3'
        pin_irq 'jpegd'         '0-3'

        # Three NPU cores -> dedicated A76 cores 5, 6, 7
        npu_cores=(5 6 7)
        idx=0
        if [ -r "$PROC_INTERRUPTS" ]; then
            awk '/fdab0000\.npu/ {gsub(/:/, "", $1); print $1}' "$PROC_INTERRUPTS" | while read -r irq; do
                if [ -w "$PROC_IRQ_DIR/$irq/smp_affinity_list" ]; then
                    echo "${npu_cores[$idx]}" > "$PROC_IRQ_DIR/$irq/smp_affinity_list" 2>/dev/null || true
                fi
                idx=$(( (idx + 1) % 3 ))
            done
        fi
        ;;

    off)
        # Release /dev/cpu_dma_latency (restore C-states)
        systemctl stop "$DMA_UNIT" 2>/dev/null || true

        # Restore original VM/THP settings
        if [ -f "$STATE_FILE" ]; then
            while IFS='=' read -r k v; do
                [ -z "$v" ] && continue
                case "$k" in
                    SWAPPINESS)    [ -w /proc/sys/vm/swappiness ]    && echo "$v" > /proc/sys/vm/swappiness 2>/dev/null || true ;;
                    STAT_INTERVAL) [ -w /proc/sys/vm/stat_interval ] && echo "$v" > /proc/sys/vm/stat_interval 2>/dev/null || true ;;
                    THP)                 [ -w "$THP_FILE" ]                && echo "$v" > "$THP_FILE" 2>/dev/null || true ;;
                    SCHED_RT_RUNTIME_US) [ -w /proc/sys/kernel/sched_rt_runtime_us ] && echo "$v" > /proc/sys/kernel/sched_rt_runtime_us 2>/dev/null || true ;;
                esac
            done < "$STATE_FILE"
            rm -f "$STATE_FILE"
        fi
        if [ -r /proc/sys/kernel/sched_rt_runtime_us ] && [ -w /proc/sys/kernel/sched_rt_runtime_us ]; then
            rt_after="$(cat /proc/sys/kernel/sched_rt_runtime_us)"
            if [ "${rt_after:-0}" -le 0 ] 2>/dev/null; then
                echo 950000 > /proc/sys/kernel/sched_rt_runtime_us 2>/dev/null || true
            fi
        fi

        # Restore all 8 cores for OS and builds (keep IRQ affinity as it is always beneficial)
        for u in init.scope system.slice user.slice; do
            systemctl set-property --runtime "$u" AllowedCPUs=0-7
        done
        ;;

    status)
        rt_cpuset_file="$(rt_slice_cpuset_path "$RT_SLICE")"
        if [ -r "$rt_cpuset_file" ]; then
            rt_cpuset="$(cat "$rt_cpuset_file" 2>/dev/null || echo n/a)"
        else
            rt_cpuset="$(systemctl show -p AllowedCPUs --value "$RT_SLICE" 2>/dev/null || echo n/a)"
            if [ -z "$rt_cpuset" ]; then rt_cpuset="n/a"; fi
        fi
        echo "system.slice:     $(cat "$CGROUP_ROOT/system.slice/cpuset.cpus.effective" 2>/dev/null || echo n/a)"
        echo "user.slice:       $(cat "$CGROUP_ROOT/user.slice/cpuset.cpus.effective" 2>/dev/null || echo n/a)"
        echo "${RT_SLICE}: ${rt_cpuset}"
        echo "irqbalance:       $(systemctl is-active irqbalance 2>/dev/null || true)"
        dma_state="$(systemctl is-active "$DMA_UNIT" 2>/dev/null || true)"
        if [ -r /dev/cpu_dma_latency ]; then
            dma_val="$(od -An -td4 -N4 /dev/cpu_dma_latency 2>/dev/null | tr -d ' ')"
            echo "cpu_dma_latency:  ${dma_state} (${dma_val} us)"
        else
            echo "cpu_dma_latency:  ${dma_state}"
        fi
        echo "vm.swappiness:    $(cat /proc/sys/vm/swappiness 2>/dev/null || echo n/a)"
        echo "vm.stat_interval: $(cat /proc/sys/vm/stat_interval 2>/dev/null || echo n/a)"
        echo "sched_rt_runtime: $(cat /proc/sys/kernel/sched_rt_runtime_us 2>/dev/null || echo n/a)"
        [ -r "$THP_FILE" ] && echo "thp:              $(cat "$THP_FILE")"
        if [ -r "$PROC_INTERRUPTS" ]; then
            irq_pat='fdab0000\.npu|fb000000\.gpu|rga3|rga2|jpegd|rkvenc-core|xhci-hcd|eth0-0$'
            for irq in $(IRQ_PAT="$irq_pat" awk '$0 ~ ENVIRON["IRQ_PAT"] {gsub(/:/, "", $1); print $1}' "$PROC_INTERRUPTS"); do
                printf "IRQ %-4s -> CPU %s\n" "$irq" "$(cat "$PROC_IRQ_DIR/$irq/smp_affinity_list" 2>/dev/null || echo n/a)"
            done
        fi
        ;;

    *)
        echo "Usage: $0 {on|off|status}" >&2
        exit 2
        ;;
esac
