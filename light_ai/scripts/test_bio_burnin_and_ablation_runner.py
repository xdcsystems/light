#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for bio_burnin_and_ablation_runner.py (K-53 Task 3 + fix1)."""

import copy
import importlib.util
import io
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

_RUNNER_PATH = Path(__file__).resolve().parent / "bio_burnin_and_ablation_runner.py"
_SPEC = importlib.util.spec_from_file_location("bio_burnin_and_ablation_runner", _RUNNER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
runner = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(runner)


class TestBurnInAndAblationRunner(unittest.TestCase):
    def test_burnin_go_and_dry_run(self) -> None:
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "burnin_out.json"
            rc = runner.run_cli(["--mode", "burnin-1h", "--dry-run", "--output", str(out_file)], stdout=buf)
            self.assertEqual(rc, runner.EXIT_OK)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["verdict"], "GO")
            self.assertTrue(data["gate_pass"])
            self.assertTrue(out_file.exists())
            self.assertEqual(stat.S_IMODE(out_file.stat().st_mode), 0o644)

    def test_burnin_conditional_go_temp_and_npu_drift(self) -> None:
        fx = runner.make_dry_run_fixture("burnin-1h")
        fx["phases"]["peak_hearing_synth"]["max_soc_temp_c"] = 71.2
        fx["phases"]["npu_queue_flood"]["npu_distil_p95_ms"] = 35.08 * 1.07
        fx["phases"]["steady_hearing"]["npu_vocos_p95_ms"] = 5.31 * 1.07
        res = runner.evaluate_burnin_1h(fx)
        self.assertEqual(res["verdict"], "CONDITIONAL_GO")
        self.assertTrue(res["gate_pass"])
        self.assertEqual(len(res["degradation_plan"]), 3)

    def test_burnin_no_go_each_of_5_gates(self) -> None:
        fx1 = runner.make_dry_run_fixture("burnin-1h")
        fx1["phases"]["peak_hearing_synth"]["cgroup_memory_peak_mib"] = 2768.0
        r1 = runner.evaluate_burnin_1h(fx1)
        self.assertEqual(r1["verdict"], "NO_GO")
        self.assertFalse(r1["gates"]["memory"])

        fx2 = runner.make_dry_run_fixture("burnin-1h")
        fx2["phases"]["npu_queue_flood"]["throttle_events"] = 1
        r2 = runner.evaluate_burnin_1h(fx2)
        self.assertEqual(r2["verdict"], "NO_GO")
        self.assertFalse(r2["gates"]["thermal"])

        fx3 = runner.make_dry_run_fixture("burnin-1h")
        fx3["phases"]["fault_injections"]["rt_p99_ms"] = 1.05
        r3 = runner.evaluate_burnin_1h(fx3)
        self.assertEqual(r3["verdict"], "NO_GO")
        self.assertFalse(r3["gates"]["latency"])

        fx4 = runner.make_dry_run_fixture("burnin-1h")
        fx4["totals"]["nvme_1h_gib"] = 0.35
        r4 = runner.evaluate_burnin_1h(fx4)
        self.assertEqual(r4["verdict"], "NO_GO")
        self.assertFalse(r4["gates"]["nvme"])
        self.assertTrue(r4["metrics"]["daily_worst_24h_warning"])

        fx4b = runner.make_dry_run_fixture("burnin-1h")
        fx4b["totals"]["nvme_1h_gib"] = 0.25
        r4b = runner.evaluate_burnin_1h(fx4b)
        self.assertEqual(r4b["verdict"], "GO")
        self.assertTrue(r4b["metrics"]["daily_worst_24h_warning"])

        fx5 = runner.make_dry_run_fixture("burnin-1h")
        fx5["totals"]["ion_drift_max"] = 2.0e-9
        r5 = runner.evaluate_burnin_1h(fx5)
        self.assertEqual(r5["verdict"], "NO_GO")
        self.assertFalse(r5["gates"]["stability"])

    def test_burnin_nan_inf_bool_and_negative_fail_closed(self) -> None:
        fx_nan = runner.make_dry_run_fixture("burnin-1h")
        fx_nan["phases"]["peak_hearing_synth"]["max_soc_temp_c"] = float("nan")
        with self.assertRaises(ValueError):
            runner.evaluate_burnin_1h(fx_nan)

        fx_inf = runner.make_dry_run_fixture("burnin-1h")
        fx_inf["phases"]["fault_injections"]["rt_p99_ms"] = float("inf")
        with self.assertRaises(ValueError):
            runner.evaluate_burnin_1h(fx_inf)

        fx_bool = runner.make_dry_run_fixture("burnin-1h")
        fx_bool["totals"]["ion_drift_max"] = False
        with self.assertRaises(ValueError):
            runner.evaluate_burnin_1h(fx_bool)

        fx_neg = runner.make_dry_run_fixture("burnin-1h")
        fx_neg["totals"]["ion_drift_max"] = -1.0
        with self.assertRaises(ValueError):
            runner.evaluate_burnin_1h(fx_neg)

        fx_neg_flt = runner.make_dry_run_fixture("burnin-1h")
        fx_neg_flt["phases"]["baseline"]["major_page_fault_delta"] = 1
        fx_neg_flt["phases"]["steady_hearing"]["major_page_fault_delta"] = -1
        with self.assertRaises(ValueError):
            runner.evaluate_burnin_1h(fx_neg_flt)

        fx_miss_tot = runner.make_dry_run_fixture("burnin-1h")
        del fx_miss_tot["totals"]
        r_mt = runner.evaluate_burnin_1h(fx_miss_tot)
        self.assertEqual(r_mt["verdict"], "NO_GO")
        self.assertIn("totals_must_be_object", r_mt["errors"])

        fx_miss_ph = runner.make_dry_run_fixture("burnin-1h")
        del fx_miss_ph["phases"]["fault_injections"]
        r_mp = runner.evaluate_burnin_1h(fx_miss_ph)
        self.assertEqual(r_mp["verdict"], "NO_GO")
        self.assertIn("missing_phase:fault_injections", r_mp["errors"])

    def test_ablation_pass_and_dry_run(self) -> None:
        buf = io.StringIO()
        rc = runner.run_cli(["--mode", "ablation", "--dry-run"], stdout=buf)
        self.assertEqual(rc, runner.EXIT_OK)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["verdict"], "PASS_LEARNING_PROVEN")
        self.assertTrue(data["gate_pass"])
        self.assertFalse(data["absence_of_learning_proven"])

    def test_ablation_snapshot_mismatch_fail_closed(self) -> None:
        fx = runner.make_dry_run_fixture("ablation")
        fx["arms"]["OFF"]["snapshot_sha256"] = "b" * 64
        res = runner.evaluate_ablation(fx)
        self.assertEqual(res["verdict"], "FAIL_SNAPSHOT_MISMATCH")
        self.assertFalse(res["gate_pass"])

    def test_ablation_trap_a_ks_nan_and_on_shuf(self) -> None:
        fx_ks = runner.make_dry_run_fixture("ablation")
        fx_ks["arms"]["ON"]["firing_rates_hz"] = [12.0 + (i * 0.05) for i in range(40)]
        r_ks = runner.evaluate_ablation(fx_ks)
        self.assertEqual(r_ks["verdict"], "FAIL_TRAP_A")
        self.assertFalse(r_ks["traps"]["trap_a_ks_and_shuf"]["ks_pass"])

        fx_nan = runner.make_dry_run_fixture("ablation")
        fx_nan["arms"]["ON"]["firing_rates_hz"][5] = float("nan")
        r_nan = runner.evaluate_ablation(fx_nan)
        self.assertEqual(r_nan["verdict"], "FAIL_TRAP_A")
        self.assertFalse(r_nan["traps"]["trap_a_ks_and_shuf"]["ks_pass"])

        fx_shuf = runner.make_dry_run_fixture("ablation")
        fx_shuf["arms"]["ON-shuf"]["rpe_selectivity_index"] = 0.35
        r_shuf = runner.evaluate_ablation(fx_shuf)
        self.assertEqual(r_shuf["verdict"], "FAIL_TRAP_A")
        self.assertFalse(r_shuf["traps"]["trap_a_ks_and_shuf"]["shuf_no_spurious_gain"])

    def test_ablation_trap_b_and_fail_metrics(self) -> None:
        fx = runner.make_dry_run_fixture("ablation")
        fx["arms"]["late-OFF"]["post_switch_growth"] = 0.08
        res = runner.evaluate_ablation(fx)
        self.assertEqual(res["verdict"], "FAIL_TRAP_B")
        self.assertFalse(res["traps"]["trap_b_late_off"]["pass"])

        fx_fm = runner.make_dry_run_fixture("ablation")
        fx_fm["arms"]["ON"]["heldout_error_by_seed"] = [0.50, 0.51, 0.49, 0.52, 0.50]
        r_fm = runner.evaluate_ablation(fx_fm)
        self.assertEqual(r_fm["verdict"], "FAIL_METRICS")
        self.assertFalse(r_fm["gate_pass"])

    def test_ablation_extend_to_2h_and_inconclusive(self) -> None:
        fx1h = runner.make_dry_run_fixture("ablation")
        fx1h["duration_hours"] = 1.0
        fx1h["arms"]["ON"]["heldout_error_by_seed"] = [0.34, 0.37, 0.33, 0.38, 0.35]
        r1h = runner.evaluate_ablation(fx1h)
        self.assertEqual(r1h["verdict"], "EXTEND_TO_2H")
        self.assertFalse(r1h["absence_of_learning_proven"])
        self.assertTrue(r1h["metrics"]["heldout_error_permutation"]["ci_contains_zero"])

        fx2h = copy.deepcopy(fx1h)
        fx2h["duration_hours"] = 2.0
        r2h = runner.evaluate_ablation(fx2h)
        self.assertEqual(r2h["verdict"], "INCONCLUSIVE")
        self.assertFalse(r2h["absence_of_learning_proven"])

    def test_ks_small_lam_and_large_n_permutation(self) -> None:
        a = [float(i) for i in range(1000)]
        b = list(a)
        b[0] = -1.0
        d_val, p_val = runner.ks_2samp_stdlib(a, b)
        self.assertGreater(d_val, 0.0)
        self.assertEqual(p_val, 1.0)

        deltas = [0.15 + (0.001 * (i % 5)) for i in range(40)]
        perm = runner.paired_sign_flip_permutation(deltas)
        self.assertEqual(perm["n_seeds"], 40)
        self.assertFalse(perm["exact_enumeration"])
        self.assertLess(perm["p_one_sided"], 0.01)

    def test_cli_di_exit_codes_and_json_nan_rejection(self) -> None:
        buf_use = io.StringIO()
        self.assertEqual(runner.run_cli(["--mode", "burnin-1h"], stdout=buf_use), runner.EXIT_USAGE_ERROR)
        self.assertEqual(json.loads(buf_use.getvalue())["verdict"], "USAGE_ERROR")

        captured: Dict[str, Any] = {}
        fx_fail = runner.make_dry_run_fixture("burnin-1h")
        fx_fail["totals"]["oom_kills"] = 1
        buf_fail = io.StringIO()
        rc_fail = runner.run_cli(
            ["--mode", "burnin-1h", "--input", "mem.json", "--output", "out.json"],
            loader=lambda _p: fx_fail,
            writer=lambda _p, payload: captured.update(payload),
            stdout=buf_fail,
        )
        self.assertEqual(rc_fail, runner.EXIT_GATE_FAIL)
        self.assertEqual(captured["verdict"], "NO_GO")

        with tempfile.TemporaryDirectory() as tmp:
            bad_json = Path(tmp) / "nan.json"
            bad_json.write_text('{"phases": {"baseline": {"max_soc_temp_c": NaN}}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                runner.load_json_nofollow(bad_json)
            buf_err = io.StringIO()
            rc_err = runner.run_cli(["--mode", "burnin-1h", "--input", str(bad_json)], stdout=buf_err)
            self.assertEqual(rc_err, runner.EXIT_INTERNAL_ERROR)

    def test_symlink_rejection_on_read_and_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            real_file = base / "real.json"
            real_file.write_text("{}", encoding="utf-8")
            sym_in = base / "sym_in.json"
            sym_out = base / "sym_out.json"
            os.symlink(real_file, sym_in)
            os.symlink(real_file, sym_out)

            with self.assertRaises(ValueError):
                runner.load_json_nofollow(sym_in)
            with self.assertRaises(ValueError):
                runner.write_json_atomic(sym_out, {"ok": True})


if __name__ == "__main__":
    unittest.main()
