#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for bio_live_upgrade_manager.py."""

from __future__ import annotations

import copy
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bio_live_upgrade_manager as mgr  # noqa: E402

SHA_A, SHA_B, SHA_C = "a" * 64, "b" * 64, "c" * 64


def _valid_pre() -> dict:
    return {
        "schema_version": 1,
        "rule1": {
            "phase": "S0_PRE_NIGHT",
            "current": {"bion_gen_id": 12, "fpred_gen_id": 12, "binary_sha256": SHA_A, "config_sha256": SHA_B},
            "target": {"bion_gen_id": 12, "fpred_gen_id": 12, "binary_sha256": SHA_C, "config_sha256": SHA_B},
        },
        "rule2": {
            "artifacts": {name: SHA_A for name in mgr.REQUIRED_BUNDLE_ARTIFACTS},
            "backup_restore_shadow_verified": True,
            "emmc_used_pct": 62.5,
        },
        "rule3": {
            "da_stdp_gate": 0, "weight_sha256_match": True, "rt_p99_ms": 0.82,
            "nan_inf_count": 0, "ion_drift_max": 1.0e-11, "ram_peak_mib": 1950.0,
            "behavioral_probes_passed": True,
        },
    }


def _valid_wd() -> dict:
    return {
        "schema_version": 1, "retention_drop_pp": 0.4, "max_retention_drop_pp": 1.5,
        "crc32c_errors": 0, "weight_norm_jump_ok": True, "probe_regress": False,
    }


class TestBioLiveUpgradeManager(unittest.TestCase):
    def test_pre_upgrade_go_all_allowed_phases(self) -> None:
        for phase in ("S0_PRE_NIGHT", "S6_POST_COMMIT", "S7_SELF_CHECK"):
            with self.subTest(phase=phase):
                p = _valid_pre()
                p["rule1"]["phase"] = phase
                rep = mgr.evaluate_pre_upgrade(p)
                self.assertEqual(rep["verdict"], "GO")
                self.assertEqual(rep["reason_codes"], [])
                self.assertTrue(rep["identity"]["changed_binary"])
        cfg = _valid_pre()
        cfg["rule1"]["target"]["binary_sha256"] = SHA_A
        cfg["rule1"]["target"]["config_sha256"] = SHA_C
        self.assertEqual(mgr.evaluate_pre_upgrade(cfg)["verdict"], "GO")

    def test_rule1_phases_and_one_change_limit(self) -> None:
        for bad in ("S1_WAKE", "S2_TRAIN", "S3_CONSOLIDATE", "S4_EVAL", "S5_COMMIT", "UNKNOWN", ""):
            with self.subTest(bad=bad):
                p = _valid_pre()
                p["rule1"]["phase"] = bad
                rep = mgr.evaluate_pre_upgrade(p)
                self.assertEqual(rep["verdict"], "NO_GO")
                self.assertIn("INVALID_MUTATION_PHASE", rep["reason_codes"])
        both = _valid_pre()
        both["rule1"]["target"]["binary_sha256"] = SHA_C
        both["rule1"]["target"]["config_sha256"] = SHA_C
        self.assertIn("ONE_CHANGE_PER_NIGHT_VIOLATION", mgr.evaluate_pre_upgrade(both)["reason_codes"])
        same = _valid_pre()
        same["rule1"]["target"]["binary_sha256"] = SHA_A
        self.assertIn("NO_CHANGE_REQUESTED", mgr.evaluate_pre_upgrade(same)["reason_codes"])

    def test_rule2_bundle_unverified_and_emmc(self) -> None:
        for missing in mgr.REQUIRED_BUNDLE_ARTIFACTS:
            with self.subTest(missing=missing):
                p = _valid_pre()
                del p["rule2"]["artifacts"][missing]
                self.assertIn("INVALID_BUNDLE_SHA256", mgr.evaluate_pre_upgrade(p)["reason_codes"])
        for bad_v in (False, 1, "true", None):
            p = _valid_pre()
            p["rule2"]["backup_restore_shadow_verified"] = bad_v
            self.assertIn("BACKUP_RESTORE_UNVERIFIED", mgr.evaluate_pre_upgrade(p)["reason_codes"])
        for bad_e in (75.01, -0.1, float("nan"), float("inf"), True):
            p = _valid_pre()
            p["rule2"]["emmc_used_pct"] = bad_e
            self.assertIn("EMMC_SPACE_EXCEEDED", mgr.evaluate_pre_upgrade(p)["reason_codes"])
        ok_b = _valid_pre()
        ok_b["rule2"]["emmc_used_pct"] = 75.0
        self.assertEqual(mgr.evaluate_pre_upgrade(ok_b)["verdict"], "GO")

    def test_rule3_shadow_replay_gates(self) -> None:
        cases = [
            ("da_stdp_gate", 1, "DA_STDP_GATE_NONZERO"),
            ("da_stdp_gate", False, "DA_STDP_GATE_NONZERO"),
            ("da_stdp_gate", 0.0, "DA_STDP_GATE_NONZERO"),
            ("weight_sha256_match", False, "WEIGHT_SHA256_MISMATCH"),
            ("weight_sha256_match", 1, "WEIGHT_SHA256_MISMATCH"),
            ("rt_p99_ms", 1.01, "RT_P99_EXCEEDED"),
            ("rt_p99_ms", float("nan"), "RT_P99_EXCEEDED"),
            ("nan_inf_count", 1, "NAN_INF_DETECTED"),
            ("ion_drift_max", 2.0e-9, "ION_DRIFT_EXCEEDED"),
            ("ram_peak_mib", 2867.1, "RAM_BUDGET_EXCEEDED"),
            ("ram_peak_mib", 0.0, "RAM_BUDGET_EXCEEDED"),
            ("behavioral_probes_passed", False, "BEHAVIORAL_PROBES_FAILED"),
        ]
        for field, val, code in cases:
            with self.subTest(field=field, val=val):
                p = _valid_pre()
                p["rule3"][field] = val
                rep = mgr.evaluate_pre_upgrade(p)
                self.assertEqual(rep["verdict"], "NO_GO")
                self.assertIn(code, rep["reason_codes"])

    def test_rule4_watchdog_promote_and_rollback(self) -> None:
        self.assertEqual(mgr.evaluate_post_upgrade_watchdog(_valid_wd())["verdict"], "PROMOTE_KEEP")
        imp = _valid_wd()
        imp["retention_drop_pp"] = -0.5
        self.assertEqual(mgr.evaluate_post_upgrade_watchdog(imp)["verdict"], "PROMOTE_KEEP")
        for field, val, code in (
            ("retention_drop_pp", 1.51, "RETENTION_DROP_EXCEEDED"),
            ("retention_drop_pp", float("nan"), "INVALID_RETENTION_DROP"),
            ("crc32c_errors", 1, "CRC32C_ERROR_DETECTED"),
            ("crc32c_errors", False, "CRC32C_ERROR_DETECTED"),
            ("weight_norm_jump_ok", False, "WEIGHT_NORM_JUMP"),
            ("weight_norm_jump_ok", 1, "WEIGHT_NORM_JUMP"),
            ("probe_regress", True, "PROBE_REGRESSION"),
            ("probe_regress", 0, "PROBE_REGRESSION"),
        ):
            with self.subTest(field=field, val=val):
                p = copy.deepcopy(_valid_wd())
                p[field] = val
                rep = mgr.evaluate_post_upgrade_watchdog(p)
                self.assertEqual(rep["verdict"], "AUTO_ROLLBACK_TO_BUNDLE")
                self.assertIn(code, rep["reason_codes"])

    def test_symlinks_atomic_0644_dry_run_and_di(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_f, out_f = root / "in.json", root / "out.json"
            in_f.write_text(json.dumps(_valid_pre()), encoding="utf-8")

            buf = io.StringIO()
            deps = mgr.ManagerDeps(stdout=buf, stderr=io.StringIO())
            self.assertEqual(mgr.main(["--mode", "pre-upgrade", "--input", str(in_f), "--output", str(out_f), "--dry-run"], deps), 0)
            self.assertFalse(out_f.exists())
            self.assertEqual(json.loads(buf.getvalue())["verdict"], "GO")

            deps2 = mgr.ManagerDeps(stdout=io.StringIO(), stderr=io.StringIO())
            self.assertEqual(mgr.main(["--mode", "pre-upgrade", "--input", str(in_f), "--output", str(out_f)], deps2), 0)
            self.assertEqual(stat.S_IMODE(os.lstat(str(out_f)).st_mode), 0o644)
            self.assertEqual([p.name for p in root.iterdir() if p.name.endswith(".tmp")], [])

            in_link = root / "in_l.json"
            os.symlink(str(in_f), str(in_link))
            self.assertEqual(mgr.main(["--mode", "pre-upgrade", "--input", str(in_link), "--dry-run"], deps2), 1)
            out_link = root / "out_l.json"
            os.symlink(str(out_f), str(out_link))
            self.assertEqual(mgr.main(["--mode", "pre-upgrade", "--input", str(in_f), "--output", str(out_link)], deps2), 1)
            dir_link = root / "dir_l"
            os.symlink(str(root), str(dir_link))
            self.assertEqual(mgr.main(["--mode", "pre-upgrade", "--input", str(in_f), "--output", str(dir_link / "r.json")], deps2), 1)

            dup = root / "dup.json"
            dup.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
            self.assertEqual(mgr.main(["--mode", "pre-upgrade", "--input", str(dup), "--dry-run"], deps2), 1)
            nan_f = root / "nan.json"
            nan_f.write_text('{"retention_drop_pp": NaN}', encoding="utf-8")
            self.assertEqual(mgr.main(["--mode", "post-upgrade-watchdog", "--input", str(nan_f), "--dry-run"], deps2), 1)

        written: list = []
        di = mgr.ManagerDeps(
            read_bytes_fn=lambda _p: json.dumps(_valid_wd()).encode("utf-8"),
            write_json_fn=lambda p, d: written.append((p, d)),
            check_output_fn=lambda _p: None,
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        self.assertEqual(mgr.main(["--mode", "post-upgrade-watchdog", "--input", "m.json", "--output", "o.json"], di), 0)
        self.assertEqual(written[0][1]["verdict"], "PROMOTE_KEEP")
        self.assertEqual(mgr.main(["--mode", "pre-upgrade", "--input", "m.json"], di), 2)


if __name__ == "__main__":
    unittest.main()
