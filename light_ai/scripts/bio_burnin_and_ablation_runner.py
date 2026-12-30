#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fail-closed CLI runner for Aurora Bio-AI 1h burn-in and learning ablation (alice_otvet_007)."""

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

EXIT_OK = 0
EXIT_INTERNAL_ERROR = 1
EXIT_USAGE_ERROR = 2
EXIT_GATE_FAIL = 3

REQUIRED_ARMS = ("ON", "OFF", "ON-shuf", "late-OFF")
REQUIRED_PHASES = ("baseline", "steady_hearing", "peak_hearing_synth", "npu_queue_flood", "fault_injections")

MEMORY_PEAK_MAX_MIB = 2767.0
SOC_TEMP_SOFT_C = 70.0
SOC_TEMP_HARD_C = 72.0
RT_P99_MAX_MS = 1.0
NPU_DISTIL_BASE_P95_MS = 35.08
NPU_VOCOS_BASE_P95_MS = 5.31
NPU_DRIFT_SOFT = 1.05
NPU_DRIFT_HARD = 1.10
NVME_12H_MAX_GIB = 4.0
NVME_24H_WARN_GIB = 5.0
ION_DRIFT_MAX = 1.0e-9

_T95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def _is_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _reject_nonfinite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def _require_finite_float(val: Any, name: str, min_val: Optional[float] = None) -> float:
    if not _is_finite(val):
        raise ValueError(f"Expected finite number for {name}")
    fval = float(val)
    if min_val is not None and fval < min_val:
        raise ValueError(f"Value for {name} below minimum {min_val}: {fval}")
    return fval


def _require_int(val: Any, name: str, min_val: Optional[int] = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Expected integer for {name}")
    if min_val is not None and val < min_val:
        raise ValueError(f"Value for {name} below minimum {min_val}: {val}")
    return val


def _check_no_symlink_ancestors(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink path: {path}")
    for anc in path.parents:
        if anc.exists() and anc.is_symlink():
            raise ValueError(f"Refusing symlink ancestor: {anc}")


def load_json_nofollow(path: Path) -> Dict[str, Any]:
    _check_no_symlink_ancestors(path)
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0))
    try:
        st = os.fstat(fd)
        if (st.st_mode & 0o170000) != 0o100000:
            raise ValueError(f"Not a regular file: {path}")
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = -1
            data = json.load(fh, parse_constant=_reject_nonfinite_constant)
    finally:
        if fd >= 0:
            os.close(fd)
    if not isinstance(data, dict):
        raise ValueError("Input JSON root must be an object")
    return data


def write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    parent = path.parent
    _check_no_symlink_ancestors(path)
    parent.mkdir(parents=True, exist_ok=True)
    dfd = os.open(str(parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
    try:
        encoded = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=".bio_runner_", suffix=".tmp", dir=str(parent))
        tmp_path = Path(tmp_name)
        try:
            os.fchmod(fd, 0o644)
            view = memoryview(encoded)
            written = 0
            while written < len(encoded):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("Short write")
                written += n
            os.fsync(fd)
            os.close(fd)
            fd = -1
            os.replace(str(tmp_path), str(path))
        except Exception:
            if fd >= 0:
                os.close(fd)
            if tmp_path.exists():
                tmp_path.unlink()
            raise
        os.fsync(dfd)
    finally:
        os.close(dfd)


def ks_2samp_stdlib(sample_a: Sequence[float], sample_b: Sequence[float]) -> Tuple[float, float]:
    if not isinstance(sample_a, (list, tuple)) or not isinstance(sample_b, (list, tuple)):
        return 1.0, 0.0
    if any(not _is_finite(x) for x in sample_a) or any(not _is_finite(x) for x in sample_b):
        return 1.0, 0.0
    a = sorted(float(x) for x in sample_a)
    b = sorted(float(x) for x in sample_b)
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 1.0, 0.0
    i = j = 0
    d_max = 0.0
    while i < n1 and j < n2:
        val = a[i] if a[i] <= b[j] else b[j]
        while i < n1 and a[i] <= val:
            i += 1
        while j < n2 and b[j] <= val:
            j += 1
        d_max = max(d_max, abs((i / n1) - (j / n2)))
    root = math.sqrt((n1 * n2) / (n1 + n2))
    lam = (root + 0.12 + (0.11 / root)) * d_max
    if lam < 0.2:
        return d_max, 1.0
    p_sum = 0.0
    for k in range(1, 101):
        term = math.exp(-2.0 * k * k * lam * lam)
        p_sum += term if (k % 2 == 1) else -term
        if term < 1.0e-12:
            break
    return d_max, max(0.0, min(1.0, 2.0 * p_sum))


def paired_sign_flip_permutation(deltas: Sequence[float]) -> Dict[str, Any]:
    clean = [_require_finite_float(x, f"deltas[{idx}]") for idx, x in enumerate(deltas)]
    n = len(clean)
    if n < 3:
        raise ValueError("Paired permutation test requires >= 3 seeds")
    obs = statistics.fmean(clean)
    se = statistics.stdev(clean) / math.sqrt(n)
    t_crit = _T95.get(n - 1, 1.960)
    ci_lo, ci_hi = obs - (t_crit * se), obs + (t_crit * se)
    abs_obs = abs(obs)
    ge1 = ge2 = 0
    if n <= 16:
        total = 1 << n
        for mask in range(total):
            pm = sum(clean[k] if ((mask >> k) & 1) == 0 else -clean[k] for k in range(n)) / n
            ge1 += int(pm >= obs - 1.0e-12)
            ge2 += int(abs(pm) >= abs_obs - 1.0e-12)
        p1, p2, exact = ge1 / total, ge2 / total, True
    else:
        total = 4096
        n_blocks = (n + 255) // 256
        for draw in range(total):
            digs = [hashlib.sha256(f"perm:{draw}:{blk}".encode("ascii")).digest() for blk in range(n_blocks)]
            pm = sum(
                clean[k] if ((digs[k // 256][(k // 8) % 32] >> (k % 8)) & 1) == 0 else -clean[k]
                for k in range(n)
            ) / n
            ge1 += int(pm >= obs - 1.0e-12)
            ge2 += int(abs(pm) >= abs_obs - 1.0e-12)
        p1, p2, exact = (ge1 + 1) / (total + 1), (ge2 + 1) / (total + 1), False
    return {
        "n_seeds": n, "mean_delta": round(obs, 6), "ci_95_low": round(ci_lo, 6), "ci_95_high": round(ci_hi, 6),
        "ci_contains_zero": bool(ci_lo <= 0.0 <= ci_hi), "p_one_sided": round(p1, 6), "p_two_sided": round(p2, 6),
        "exact_enumeration": exact,
    }


def _check_arms_consistency(arms: Dict[str, Any]) -> Tuple[bool, List[str]]:
    errs = [f"missing_arm:{a}" for a in REQUIRED_ARMS if a not in arms or not isinstance(arms[a], dict)]
    if errs:
        return False, errs
    ref_sha, ref_seeds = arms["ON"].get("snapshot_sha256"), arms["ON"].get("seeds")
    if not isinstance(ref_sha, str) or len(ref_sha.strip()) < 8:
        errs.append("invalid_snapshot_sha256:ON")
    if not isinstance(ref_seeds, list) or len(ref_seeds) < 3:
        errs.append("invalid_seeds_min_3:ON")
    if errs:
        return False, errs
    for name in REQUIRED_ARMS[1:]:
        if arms[name].get("snapshot_sha256") != ref_sha:
            errs.append(f"snapshot_sha256_mismatch:{name}")
        if arms[name].get("seeds") != ref_seeds:
            errs.append(f"seeds_mismatch:{name}")
    return len(errs) == 0, errs


def evaluate_ablation(payload: Dict[str, Any]) -> Dict[str, Any]:
    dur_h = _require_finite_float(payload.get("duration_hours", 1.0), "duration_hours", min_val=0.0)
    arms = payload.get("arms", {})
    if not isinstance(arms, dict):
        return {"mode": "ablation", "verdict": "FAIL_SNAPSHOT_MISMATCH", "gate_pass": False,
                "absence_of_learning_proven": False, "errors": ["arms_must_be_object"]}
    ok_snap, snap_errs = _check_arms_consistency(arms)
    if not ok_snap:
        return {"mode": "ablation", "duration_hours": dur_h, "verdict": "FAIL_SNAPSHOT_MISMATCH",
                "gate_pass": False, "absence_of_learning_proven": False, "errors": snap_errs}

    a_on, a_off, a_shuf, a_late = arms["ON"], arms["OFF"], arms["ON-shuf"], arms["late-OFF"]
    on_e = [_require_finite_float(x, "ON.heldout_error_by_seed") for x in a_on["heldout_error_by_seed"]]
    off_e = [_require_finite_float(x, "OFF.heldout_error_by_seed") for x in a_off["heldout_error_by_seed"]]
    shuf_e = [_require_finite_float(x, "ON-shuf.heldout_error_by_seed") for x in a_shuf["heldout_error_by_seed"]]
    if not (len(on_e) == len(off_e) == len(shuf_e) == len(a_on["seeds"])):
        return {"mode": "ablation", "duration_hours": dur_h, "verdict": "FAIL_SNAPSHOT_MISMATCH",
                "gate_pass": False, "absence_of_learning_proven": False, "errors": ["seed_length_mismatch"]}

    deltas = [off_e[i] - on_e[i] for i in range(len(on_e))]
    shuf_deltas = [off_e[i] - shuf_e[i] for i in range(len(on_e))]
    perm = paired_sign_flip_permutation(deltas)
    n_s = perm["n_seeds"]
    p_lim = 0.05 if n_s >= 5 else (1.0 / (1 << n_s)) + 1.0e-9
    m1_ok = (perm["mean_delta"] > 0.0 and not perm["ci_contains_zero"]
             and perm["ci_95_low"] > 0.0 and perm["p_one_sided"] <= p_lim)

    on_sel = _require_finite_float(a_on["rpe_selectivity_index"], "ON.rpe_selectivity_index")
    off_fl = _require_finite_float(a_off["rpe_selectivity_noise_floor"], "OFF.rpe_selectivity_noise_floor", min_val=0.0)
    shuf_sel = _require_finite_float(a_shuf["rpe_selectivity_index"], "ON-shuf.rpe_selectivity_index")
    shuf_at_off = shuf_sel <= (off_fl * 1.25 + 1.0e-9)
    m2_ok = (on_sel > off_fl * 1.5) and shuf_at_off

    on_bg, off_bg = a_on["bg_arbiter"], a_off["bg_arbiter"]
    on_mg = (_require_finite_float(on_bg["repeat_margin"], "ON.repeat_margin")
             - _require_finite_float(on_bg["novel_margin"], "ON.novel_margin"))
    off_mg = (_require_finite_float(off_bg["repeat_margin"], "OFF.repeat_margin")
              - _require_finite_float(off_bg["novel_margin"], "OFF.novel_margin"))
    on_ld = (_require_finite_float(on_bg["repeat_latency_ms"], "ON.repeat_latency_ms", min_val=0.0)
             - _require_finite_float(on_bg["novel_latency_ms"], "ON.novel_latency_ms", min_val=0.0))
    m3_ok = (on_mg > 0.0) and (on_mg > off_mg) and (on_ld < 0.0)

    ks_d, ks_p = ks_2samp_stdlib(a_on["firing_rates_hz"], a_off["firing_rates_hz"])
    ks_ok = (ks_d <= 0.25) and (ks_p >= 0.05)
    shuf_mean = statistics.fmean(shuf_deltas)
    shuf_ok = (shuf_mean <= max(0.01, 0.35 * max(0.0, perm["mean_delta"]))) and shuf_at_off
    trap_a_ok = ks_ok and shuf_ok

    g_sw = _require_finite_float(a_late["gain_at_switch"], "late-OFF.gain_at_switch")
    g_end = _require_finite_float(a_late["retained_gain_end"], "late-OFF.retained_gain_end")
    g_post = _require_finite_float(a_late["post_switch_growth"], "late-OFF.post_switch_growth")
    trap_b_ok = (g_sw > 0.0) and (g_end >= 0.70 * g_sw) and (g_post <= 0.02)

    if not trap_a_ok:
        verdict = "FAIL_TRAP_A"
    elif not trap_b_ok:
        verdict = "FAIL_TRAP_B"
    elif m1_ok and m2_ok and m3_ok:
        verdict = "PASS_LEARNING_PROVEN"
    elif perm["ci_contains_zero"] or perm["mean_delta"] > 0.0:
        verdict = "EXTEND_TO_2H" if dur_h < 2.0 else "INCONCLUSIVE"
    else:
        verdict = "FAIL_METRICS"

    return {
        "mode": "ablation", "snapshot_sha256": a_on["snapshot_sha256"], "seeds": a_on["seeds"],
        "duration_hours": dur_h, "verdict": verdict, "gate_pass": verdict == "PASS_LEARNING_PROVEN",
        "absence_of_learning_proven": False,
        "metrics": {
            "heldout_error_permutation": perm, "heldout_error_pass": m1_ok,
            "rpe_selectivity": {"on": round(on_sel, 6), "off_noise_floor": round(off_fl, 6),
                                "on_shuf": round(shuf_sel, 6), "on_shuf_at_off_level": shuf_at_off, "pass": m2_ok},
            "bg_adaptation": {"on_margin_gain": round(on_mg, 6), "off_margin_gain": round(off_mg, 6),
                              "on_latency_delta_ms": round(on_ld, 6), "pass": m3_ok},
        },
        "traps": {
            "trap_a_ks_and_shuf": {"ks_d": round(ks_d, 6), "ks_p": round(ks_p, 6), "ks_pass": ks_ok,
                                   "shuf_mean_delta": round(shuf_mean, 6),
                                   "shuf_no_spurious_gain": shuf_ok, "pass": trap_a_ok},
            "trap_b_late_off": {"gain_at_switch": round(g_sw, 6), "retained_gain_end": round(g_end, 6),
                                "post_switch_growth": round(g_post, 6), "pass": trap_b_ok},
        },
    }


def evaluate_burnin_1h(payload: Dict[str, Any]) -> Dict[str, Any]:
    phases = payload.get("phases")
    if not isinstance(phases, dict):
        return {"mode": "burnin-1h", "verdict": "NO_GO", "gate_pass": False, "errors": ["phases_must_be_object"]}
    missing = [p for p in REQUIRED_PHASES if p not in phases or not isinstance(phases[p], dict)]
    if missing:
        return {"mode": "burnin-1h", "verdict": "NO_GO", "gate_pass": False, "errors": [f"missing_phase:{p}" for p in missing]}
    tot = payload.get("totals")
    if not isinstance(tot, dict):
        return {"mode": "burnin-1h", "verdict": "NO_GO", "gate_pass": False, "errors": ["totals_must_be_object"]}

    mem_pk = max(_require_finite_float(phases[p]["cgroup_memory_peak_mib"], f"{p}.cgroup_memory_peak_mib", 0.0)
                 for p in REQUIRED_PHASES)
    swap_mx = max(_require_finite_float(phases[p]["swap_mib"], f"{p}.swap_mib", 0.0) for p in REQUIRED_PHASES)
    majflt = sum(_require_int(phases[p]["major_page_fault_delta"], f"{p}.major_page_fault_delta", 0)
                 for p in REQUIRED_PHASES)
    temp_mx = max(_require_finite_float(phases[p]["max_soc_temp_c"], f"{p}.max_soc_temp_c", 0.0)
                  for p in REQUIRED_PHASES)
    throt = sum(_require_int(phases[p]["throttle_events"], f"{p}.throttle_events", 0) for p in REQUIRED_PHASES)
    rt_p99 = max(_require_finite_float(phases[p]["rt_p99_ms"], f"{p}.rt_p99_ms", 0.0) for p in REQUIRED_PHASES)
    distil = max(_require_finite_float(phases[p]["npu_distil_p95_ms"], f"{p}.npu_distil_p95_ms", 0.0)
                 for p in REQUIRED_PHASES)
    vocos = max(_require_finite_float(phases[p]["npu_vocos_p95_ms"], f"{p}.npu_vocos_p95_ms", 0.0)
                for p in REQUIRED_PHASES)

    nvme_1h = _require_finite_float(tot["nvme_1h_gib"], "totals.nvme_1h_gib", 0.0)
    emmc_b = _require_int(tot["emmc_writes_bytes"], "totals.emmc_writes_bytes", 0)
    wal_v = _require_int(tot["wal_burst_rt_violations"], "totals.wal_burst_rt_violations", 0)
    oops = _require_int(tot["dmesg_oops_count"], "totals.dmesg_oops_count", 0)
    nan_c = _require_int(tot["nan_inf_count"], "totals.nan_inf_count", 0)
    ion_d = _require_finite_float(tot["ion_drift_max"], "totals.ion_drift_max", 0.0)
    crc_e = _require_int(tot["crc32c_errors"], "totals.crc32c_errors", 0)
    oom_k = _require_int(tot["oom_kills"], "totals.oom_kills", 0)

    d_hard, v_hard = NPU_DISTIL_BASE_P95_MS * NPU_DRIFT_HARD, NPU_VOCOS_BASE_P95_MS * NPU_DRIFT_HARD
    nvme_12h, nvme_24h = nvme_1h * 12.0, nvme_1h * 24.0
    gates = {
        "memory": (mem_pk <= MEMORY_PEAK_MAX_MIB) and (swap_mx == 0.0) and (majflt == 0),
        "thermal": (temp_mx <= SOC_TEMP_HARD_C) and (throt == 0),
        "latency": (rt_p99 <= RT_P99_MAX_MS) and (distil <= d_hard) and (vocos <= v_hard),
        "nvme": (nvme_12h <= NVME_12H_MAX_GIB) and (emmc_b == 0) and (wal_v == 0),
        "stability": (oops == 0 and nan_c == 0 and ion_d <= ION_DRIFT_MAX and crc_e == 0 and oom_k == 0),
    }

    soft: List[str] = []
    plan: List[str] = []
    if SOC_TEMP_SOFT_C < temp_mx <= SOC_TEMP_HARD_C and throt == 0:
        soft.append(f"soc_temp_soft_band:{temp_mx:.2f}C")
        plan.append("Enable thermal duty-cycle cap on vision NPU and lower curiosity cadence above 70C.")
    if NPU_DISTIL_BASE_P95_MS * NPU_DRIFT_SOFT < distil <= d_hard:
        soft.append(f"npu_distil_p95_drift_5_10pct:{distil:.2f}ms")
        plan.append("Throttle non-essential CORE_2 batching and audit NPU thermal frequency floor.")
    if NPU_VOCOS_BASE_P95_MS * NPU_DRIFT_SOFT < vocos <= v_hard:
        soft.append(f"npu_vocos_p95_drift_5_10pct:{vocos:.2f}ms")
        plan.append("Prioritize Vocos lane in speech NPU 2-lane queue and monitor CORE_2 contention.")

    verdict = "NO_GO" if not all(gates.values()) else ("CONDITIONAL_GO" if soft else "GO")
    res: Dict[str, Any] = {
        "mode": "burnin-1h", "verdict": verdict, "gate_pass": verdict in ("GO", "CONDITIONAL_GO"),
        "phases_checked": list(REQUIRED_PHASES), "gates": gates, "soft_signals": soft,
        "metrics": {
            "cgroup_memory_peak_mib": round(mem_pk, 3), "swap_mib": round(swap_mx, 3), "major_page_fault_delta": majflt,
            "max_soc_temp_c": round(temp_mx, 3), "throttle_events": throt, "rt_p99_ms": round(rt_p99, 4),
            "npu_distil_p95_ms": round(distil, 3), "npu_vocos_p95_ms": round(vocos, 3),
            "nvme_1h_gib": round(nvme_1h, 4), "daily_active_12h_gib": round(nvme_12h, 4),
            "daily_worst_24h_gib": round(nvme_24h, 4), "daily_worst_24h_warning": nvme_24h > NVME_24H_WARN_GIB,
            "emmc_writes_bytes": emmc_b, "wal_burst_rt_violations": wal_v, "dmesg_oops_count": oops,
            "nan_inf_count": nan_c, "ion_drift_max": ion_d, "crc32c_errors": crc_e, "oom_kills": oom_k,
        },
    }
    if verdict == "CONDITIONAL_GO":
        res["degradation_plan"] = plan
    return res


def make_dry_run_fixture(mode: str) -> Dict[str, Any]:
    if mode == "ablation":
        snap, seeds = "a" * 64, [101, 202, 303, 404, 505]
        r_base = [4.0 + (i * 0.05) for i in range(40)]
        r_on = [4.02 + (i * 0.05) for i in range(40)]
        return {
            "duration_hours": 1.0,
            "arms": {
                "ON": {"snapshot_sha256": snap, "seeds": seeds, "heldout_error_by_seed": [0.21, 0.22, 0.20, 0.23, 0.21],
                       "rpe_selectivity_index": 0.42, "firing_rates_hz": r_on,
                       "bg_arbiter": {"repeat_margin": 0.34, "novel_margin": 0.14,
                                      "repeat_latency_ms": 18.0, "novel_latency_ms": 27.0}},
                "OFF": {"snapshot_sha256": snap, "seeds": seeds, "heldout_error_by_seed": [0.35, 0.36, 0.34, 0.37, 0.36],
                        "rpe_selectivity_noise_floor": 0.08, "firing_rates_hz": r_base,
                        "bg_arbiter": {"repeat_margin": 0.15, "novel_margin": 0.14,
                                       "repeat_latency_ms": 26.5, "novel_latency_ms": 27.0}},
                "ON-shuf": {"snapshot_sha256": snap, "seeds": seeds, "heldout_error_by_seed": [0.35, 0.35, 0.34, 0.37, 0.36],
                            "rpe_selectivity_index": 0.09, "firing_rates_hz": r_base,
                            "bg_arbiter": {"repeat_margin": 0.15, "novel_margin": 0.14,
                                           "repeat_latency_ms": 26.8, "novel_latency_ms": 27.0}},
                "late-OFF": {"snapshot_sha256": snap, "seeds": seeds, "heldout_error_by_seed": [0.25, 0.26, 0.24, 0.27, 0.25],
                             "gain_at_switch": 0.10, "retained_gain_end": 0.095, "post_switch_growth": 0.004},
            },
        }
    ph = {"cgroup_memory_peak_mib": 2540.0, "swap_mib": 0.0, "major_page_fault_delta": 0, "max_soc_temp_c": 65.5,
          "throttle_events": 0, "rt_p99_ms": 0.74, "npu_distil_p95_ms": 35.40, "npu_vocos_p95_ms": 5.35}
    return {
        "phases": {name: dict(ph) for name in REQUIRED_PHASES},
        "totals": {"nvme_1h_gib": 0.18, "emmc_writes_bytes": 0, "wal_burst_rt_violations": 0, "dmesg_oops_count": 0,
                   "nan_inf_count": 0, "ion_drift_max": 2.85e-14, "crc32c_errors": 0, "oom_kills": 0},
    }


def run_cli(
    argv: Optional[Sequence[str]] = None,
    loader: Callable[[Path], Dict[str, Any]] = load_json_nofollow,
    writer: Callable[[Path, Dict[str, Any]], None] = write_json_atomic,
    stdout: Any = None,
) -> int:
    out = sys.stdout if stdout is None else stdout
    parser = argparse.ArgumentParser(description="Aurora Bio-AI 1h burn-in & learning ablation runner")
    parser.add_argument("--mode", required=True, choices=("ablation", "burnin-1h"))
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return EXIT_USAGE_ERROR if exc.code != 0 else EXIT_OK
    if not args.dry_run and args.input is None:
        out.write(json.dumps({"mode": args.mode, "verdict": "USAGE_ERROR", "gate_pass": False,
                              "error": "--input is required unless --dry-run is set"}, allow_nan=False) + "\n")
        return EXIT_USAGE_ERROR
    try:
        payload = make_dry_run_fixture(args.mode) if args.dry_run else loader(args.input)
        res = evaluate_ablation(payload) if args.mode == "ablation" else evaluate_burnin_1h(payload)
        res["dry_run"] = bool(args.dry_run)
        if args.output is not None:
            writer(args.output, res)
        out.write(json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        out.write(json.dumps({"mode": args.mode, "verdict": "ERROR", "gate_pass": False,
                              "error": str(exc)}, allow_nan=False) + "\n")
        return EXIT_INTERNAL_ERROR
    return EXIT_OK if res.get("gate_pass") else EXIT_GATE_FAIL


if __name__ == "__main__":
    raise SystemExit(run_cli())
