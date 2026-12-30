#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for bio_day0_lrr_and_72h_digest.py (K-56 Task 2)."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest

_MOD_PATH = Path(__file__).resolve().parent / "bio_day0_lrr_and_72h_digest.py"
_SPEC = importlib.util.spec_from_file_location("bio_day0_lrr_and_72h_digest", _MOD_PATH)
assert _SPEC is not None and _SPEC.loader is not None
mod = importlib.util.module_from_spec(_SPEC)
sys.modules["bio_day0_lrr_and_72h_digest"] = mod
_SPEC.loader.exec_module(mod)


class TestDay0LrrAnd72hDigest(unittest.TestCase):
    def _lrr(self, **ov) -> dict:
        d = copy.deepcopy(mod.make_dry_run_payload("day0-lrr"))
        d.update(ov)
        return d

    def _dig(self, **ov) -> dict:
        d = copy.deepcopy(mod.make_dry_run_payload("digest-72h"))
        d.update(ov)
        return d

    def test_lrr_launch_full_and_each_hard_blocker(self) -> None:
        rep = mod.evaluate_day0_lrr(self._lrr(), "2026-12-29T18:00:00Z")
        self.assertEqual(rep["verdict"], "LAUNCH_FULL")
        self.assertTrue(rep["da_stdp_gate_allowed"])
        self.assertEqual(rep["hard_blockers_failed"], [])

        for key in mod.ALWAYS_HARD_BLOCKERS:
            with self.subTest(hard_blocker=key):
                r = mod.evaluate_day0_lrr(self._lrr(**{key: False}))
                self.assertEqual(r["verdict"], "NO_GO")
                self.assertIn(key, r["hard_blockers_failed"])
                self.assertFalse(r["da_stdp_gate_allowed"])

    def test_lrr_conditional_plasticity_and_waivable_guards(self) -> None:
        for key in mod.CONDITIONAL_PLASTICITY_BLOCKERS:
            r_hard = mod.evaluate_day0_lrr(self._lrr(**{key: False, "plasticity_requested": True}))
            self.assertEqual(r_hard["verdict"], "NO_GO")
            self.assertIn(key, r_hard["hard_blockers_failed"])

            r_guard = mod.evaluate_day0_lrr(self._lrr(**{key: False, "plasticity_requested": False}))
            self.assertEqual(r_guard["verdict"], "LAUNCH_GUARDED")
            self.assertFalse(r_guard["da_stdp_gate_allowed"])
            self.assertEqual(r_guard["da_stdp_gate"], 0)

        r_rt = mod.evaluate_day0_lrr(self._lrr(rt_p99_mixed_passed=False))
        self.assertEqual(r_rt["verdict"], "LAUNCH_GUARDED")
        self.assertIn("DegradedSlowTime", r_rt["active_guards"])

        r_th_ok = mod.evaluate_day0_lrr(self._lrr(thermal_burnin_passed=False, degradation_hierarchy_recorded=True))
        self.assertEqual(r_th_ok["verdict"], "LAUNCH_GUARDED")
        self.assertIn("ThermalDegradationHierarchy", r_th_ok["active_guards"])

        r_th_fail = mod.evaluate_day0_lrr(self._lrr(thermal_burnin_passed=False, degradation_hierarchy_recorded=False))
        self.assertEqual(r_th_fail["verdict"], "NO_GO")
        self.assertIn("thermal_burnin_passed", r_th_fail["hard_blockers_failed"])

    def test_digest_72h_healthy_and_all_four_patterns(self) -> None:
        r_ok = mod.evaluate_digest_72h(self._dig())
        self.assertEqual(r_ok["status"], "HEALTHY")
        self.assertEqual(r_ok["flags"], [])

        # Pattern 1: BG arbiter stickiness
        r_bg = mod.evaluate_digest_72h(self._dig(max_starvation_ticks=5))
        self.assertEqual(r_bg["status"], "WATCH")
        self.assertIn("bg_arbiter_stickiness", r_bg["flags"])

        # Pattern 2: Cortex excitability
        r_rail = mod.evaluate_digest_72h(self._dig(homeo_bus_rail_hours=6.0))
        self.assertEqual(r_rail["status"], "WATCH")
        self.assertIn("cortex_excitability_anomaly", r_rail["flags"])
        r_seiz = mod.evaluate_digest_72h(self._dig(seizure_guard_count=1))
        self.assertEqual(r_seiz["status"], "INTERVENE_FREEZE")

        # Pattern 3: Silent consolidation failure
        r_cons = mod.evaluate_digest_72h(self._dig(replayed_episodes=0))
        self.assertEqual(r_cons["status"], "INTERVENE_FREEZE")
        self.assertIn("silent_consolidation_failure", r_cons["flags"])
        r_ret = mod.evaluate_digest_72h(self._dig(retention_below_band_consecutive_nights=2))
        self.assertEqual(r_ret["status"], "INTERVENE_FREEZE")

        # Pattern 4: Room novelty saturation
        r_nov_hi_sp = mod.evaluate_digest_72h(self._dig(rpe_rail_clamped_fraction=0.5, speech_event_share=0.4))
        self.assertEqual(r_nov_hi_sp["status"], "HEALTHY")
        r_nov = mod.evaluate_digest_72h(self._dig(rpe_rail_clamped_fraction=0.5, speech_event_share=0.01))
        self.assertEqual(r_nov["status"], "WATCH")
        self.assertIn("room_novelty_saturation", r_nov["flags"])
        r_kws = mod.evaluate_digest_72h(self._dig(false_kws_wakes_per_hour=2.5))
        self.assertIn("room_novelty_saturation", r_kws["flags"])

    def test_strict_json_bool_nan_and_symlink_refusal(self) -> None:
        with self.assertRaises(mod.GateError):
            mod.loads_strict_json('{"a": 1, "a": 2}')
        with self.assertRaises(mod.GateError):
            mod.loads_strict_json('{"a": NaN}')
        with self.assertRaises(mod.GateError):
            mod.evaluate_digest_72h(self._dig(replayed_episodes=True))
        with self.assertRaises(mod.GateError):
            mod.evaluate_digest_72h(self._dig(max_channel_win_share=False))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_p = root / "in.json"
            out_p = root / "out.json"
            in_p.write_text(json.dumps(self._lrr()), encoding="utf-8")

            rc, rep = mod.run_tool("day0-lrr", in_p, out_p, now_fn=lambda: "2026-12-29T18:00:00Z")
            self.assertEqual(rc, mod.EXIT_OK)
            self.assertEqual(rep["verdict"], "LAUNCH_FULL")
            self.assertEqual(stat.S_IMODE(os.lstat(out_p).st_mode), 0o644)

            sym_in = root / "sym_in.json"
            sym_in.symlink_to(in_p)
            with self.assertRaises(mod.GateError):
                mod.read_json_file(sym_in)

            sym_out = root / "sym_out.json"
            sym_out.symlink_to(out_p)
            with self.assertRaises(mod.GateError):
                mod.write_text_atomic_0644(sym_out, "{}\n")

            buf = io.StringIO()
            rc_dry, _ = mod.run_tool("digest-72h", None, root / "no_write.json", dry_run=True, stdout=buf)
            self.assertEqual(rc_dry, mod.EXIT_OK)
            self.assertFalse((root / "no_write.json").exists())
            self.assertEqual(json.loads(buf.getvalue())["status"], "HEALTHY")


if __name__ == "__main__":
    unittest.main()
