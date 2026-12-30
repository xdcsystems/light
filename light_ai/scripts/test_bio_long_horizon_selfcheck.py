#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for bio_long_horizon_selfcheck.py (K-55 Task 2)."""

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

_MOD_PATH = Path(__file__).resolve().parent / "bio_long_horizon_selfcheck.py"
_SPEC = importlib.util.spec_from_file_location("bio_long_horizon_selfcheck", _MOD_PATH)
assert _SPEC is not None and _SPEC.loader is not None
mod = importlib.util.module_from_spec(_SPEC)
sys.modules["bio_long_horizon_selfcheck"] = mod
_SPEC.loader.exec_module(mod)


class TestLongHorizonSelfCheck(unittest.TestCase):
    def _base(self) -> dict:
        return copy.deepcopy(mod.make_dry_run_telemetry())

    def test_nominal_all_ok(self) -> None:
        rep = mod.evaluate_telemetry(self._base(), generated_at_utc="2026-12-29T18:00:00Z")
        self.assertEqual(rep["action"], mod.ACTION_OK)
        self.assertEqual(rep["reasons"], [])
        self.assertTrue(rep["da_stdp_gate_allowed"])
        self.assertFalse(rep["vacuum_scheduled_in_sleep"])
        self.assertFalse(rep["backup_attention_required"])

    def test_wal_rt_vacuum_instant_freeze(self) -> None:
        data = self._base()
        data["wal_nvme"]["vacuum_in_sleep_window_only"] = False
        data["wal_nvme"]["consecutive_breach_days"] = 0
        rep = mod.evaluate_telemetry(data)
        self.assertEqual(rep["action"], mod.ACTION_DEGRADED_FREEZE)
        self.assertFalse(rep["da_stdp_gate_allowed"])
        self.assertIn("WAL_VACUUM_ON_RT_PATH", rep["reasons"])

    def test_wal_nvme_1day_vs_2day_escalation(self) -> None:
        data = self._base()
        data["wal_nvme"]["daily_nvme_gib"] = 6.2
        data["wal_nvme"]["consecutive_breach_days"] = 1
        r1 = mod.evaluate_telemetry(data)
        self.assertEqual(r1["action"], mod.ACTION_SLEEP_MAINTENANCE)
        self.assertTrue(r1["vacuum_scheduled_in_sleep"])
        self.assertTrue(r1["da_stdp_gate_allowed"])

        data["wal_nvme"]["consecutive_breach_days"] = 2
        r2 = mod.evaluate_telemetry(data)
        self.assertEqual(r2["action"], mod.ACTION_DEGRADED_FREEZE)
        self.assertFalse(r2["da_stdp_gate_allowed"])

    def test_alsa_self_voice_1day_vs_2day_escalation(self) -> None:
        data = self._base()
        data["alsa_self_voice"]["self_voice_probe_unflagged"] = 1
        data["alsa_self_voice"]["consecutive_breach_days"] = 1
        r1 = mod.evaluate_telemetry(data)
        self.assertEqual(r1["action"], mod.ACTION_RESYNC_BLANKING)
        self.assertTrue(r1["da_stdp_gate_allowed"])

        data["alsa_self_voice"]["consecutive_breach_days"] = 2
        r2 = mod.evaluate_telemetry(data)
        self.assertEqual(r2["action"], mod.ACTION_DEGRADED_FREEZE)
        self.assertFalse(r2["da_stdp_gate_allowed"])

    def test_tier1_homeo_1day_vs_2day_escalation(self) -> None:
        data = self._base()
        data["tier1_homeostasis"]["rail_clamped_synapse_ratio"] = 0.12
        data["tier1_homeostasis"]["consecutive_breach_days"] = 1
        r1 = mod.evaluate_telemetry(data)
        self.assertEqual(r1["action"], mod.ACTION_SLEEP_MAINTENANCE)
        self.assertIn("SLEEP_HOMEO_RECALIBRATE", r1["reasons"])
        self.assertTrue(r1["da_stdp_gate_allowed"])

        data["tier1_homeostasis"]["consecutive_breach_days"] = 2
        r2 = mod.evaluate_telemetry(data)
        self.assertEqual(r2["action"], mod.ACTION_DEGRADED_FREEZE)
        self.assertFalse(r2["da_stdp_gate_allowed"])

    def test_emmc_backup_crc_age_usage_fail(self) -> None:
        for field, val in (("emmc_used_pct", 76.0), ("backup_age_days", 8.0), ("backup_crc32c_match", False)):
            data = self._base()
            data["emmc_backup"][field] = val
            buf = io.StringIO()
            rc, rep = mod.run_selfcheck(
                Path("in.json"),
                dry_run=True,
                read_json_fn=lambda _p, d=data: d,
                now_fn=lambda: "2026-12-29T18:00:00Z",
                stdout=buf,
            )
            self.assertEqual(rc, mod.EXIT_NON_OK_ACTION)
            self.assertTrue(rep["backup_attention_required"])
            self.assertIn("BACKUP_VERIFY_FAIL", rep["reasons"])

    def test_action_precedence(self) -> None:
        data = self._base()
        data["wal_nvme"]["wal_bytes"] = 999 * 1024 * 1024
        data["wal_nvme"]["consecutive_breach_days"] = 1
        data["alsa_self_voice"]["capture_ppm"] = 200.0
        data["alsa_self_voice"]["consecutive_breach_days"] = 1
        r1 = mod.evaluate_telemetry(data)
        self.assertEqual(r1["action"], mod.ACTION_RESYNC_BLANKING)

        data["tier1_homeostasis"]["probe_spike_response_ok"] = False
        data["tier1_homeostasis"]["consecutive_breach_days"] = 2
        r2 = mod.evaluate_telemetry(data)
        self.assertEqual(r2["action"], mod.ACTION_DEGRADED_FREEZE)
        self.assertFalse(r2["da_stdp_gate_allowed"])

    def test_strict_json_rejects_dup_keys_nan_inf_bool(self) -> None:
        with self.assertRaises(mod.SelfCheckError):
            mod.loads_strict_json('{"a": 1, "a": 2}')
        with self.assertRaises(mod.SelfCheckError):
            mod.loads_strict_json('{"a": NaN}')
        with self.assertRaises(mod.SelfCheckError):
            mod.loads_strict_json('{"a": Infinity}')

        data = self._base()
        data["wal_nvme"]["wal_bytes"] = True
        with self.assertRaises(mod.SelfCheckError):
            mod.evaluate_telemetry(data)

        data2 = self._base()
        data2["alsa_self_voice"]["capture_ppm"] = False
        with self.assertRaises(mod.SelfCheckError):
            mod.evaluate_telemetry(data2)

    def test_atomic_write_0644_symlink_refusal_and_dry_run_di(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_path = root / "in.json"
            out_path = root / "out.json"
            in_path.write_text(json.dumps(self._base()), encoding="utf-8")

            rc, rep = mod.run_selfcheck(in_path, out_path, now_fn=lambda: "2026-12-29T18:00:00Z")
            self.assertEqual(rc, mod.EXIT_OK)
            self.assertEqual(rep["action"], mod.ACTION_OK)
            mode = stat.S_IMODE(os.lstat(out_path).st_mode)
            self.assertEqual(mode, 0o644)

            sym_in = root / "sym_in.json"
            sym_in.symlink_to(in_path)
            with self.assertRaises(mod.SelfCheckError):
                mod.read_json_file(sym_in)

            sym_out = root / "sym_out.json"
            sym_out.symlink_to(out_path)
            with self.assertRaises(mod.SelfCheckError):
                mod.write_text_atomic_0644(sym_out, "{}\n")

            sym_dir = root / "sym_dir"
            sym_dir.symlink_to(root)
            with self.assertRaises(mod.SelfCheckError):
                mod.write_text_atomic_0644(sym_dir / "x.json", "{}\n")

            wrote = []
            buf = io.StringIO()
            rc_dry, _ = mod.run_selfcheck(
                None,
                root / "never_written.json",
                dry_run=True,
                write_text_fn=lambda p, c: wrote.append((p, c)),
                now_fn=lambda: "2026-12-29T18:00:00Z",
                stdout=buf,
            )
            self.assertEqual(rc_dry, mod.EXIT_OK)
            self.assertEqual(wrote, [])
            self.assertFalse((root / "never_written.json").exists())
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["schema_version"], mod.SCHEMA_VERSION)


if __name__ == "__main__":
    unittest.main()
