#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for PR-W5-04 release_300k_acceptance_audit.py."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

import release_300k_acceptance_audit as audit


def _write_artifact(base: Path, rel: str, payload: Dict[str, Any]) -> Dict[str, str]:
    p = base / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    p.write_bytes(raw)
    return {"path": rel, "sha256": hashlib.sha256(raw).hexdigest()}


def _build_valid_bundle(base: Path) -> tuple:
    artifacts = {
        "exp_a": _write_artifact(base, "ev/exp_a.json", {"verdict": "PASS"}),
        "exp_b": _write_artifact(base, "ev/exp_b.json", {"verdict": "PASS"}),
        "exp_c": _write_artifact(base, "ev/exp_c.json", {"verdict": "PASS"}),
        "exp_d": _write_artifact(base, "ev/exp_d.json", {"verdict": "PASS"}),
        "rss_300k": _write_artifact(
            base,
            "ev/rss_300k.json",
            {
                "modes": {
                    "none": {"vm_hwm_mib": 871.81, "vm_rss_mib": 779.38, "swap_mib": 0.0},
                    "int16": {"vm_hwm_mib": 899.55, "vm_rss_mib": 899.55, "swap_mib": 0.0},
                    "int16_q213_sr": {"vm_hwm_mib": 899.55, "vm_rss_mib": 899.55, "swap_mib": 0.0},
                    "fp32": {"vm_hwm_mib": 979.66, "vm_rss_mib": 979.66, "swap_mib": 0.0},
                }
            },
        ),
        "mali_long_parity": _write_artifact(
            base,
            "ev/mali_long_parity.json",
            {
                "passed": True,
                "nan_inf_count": 0,
                "max_abs_vm_err_mv": 5.0e-4,
                "ion_drift": 2.85e-14,
                "argmax_rel_err": 1.66e-4,
                "delta_w_ref": 2.0e-3,
                "max_delta_w_err": 2.5e-5,
            },
        ),
        "grid_118g": _write_artifact(
            base,
            "ev/grid_118g.json",
            {"cells_passed": 24, "cells_total": 24, "seizures": 0, "ion_drift": 0.0},
        ),
        "soak_72h": _write_artifact(
            base,
            "ev/soak_72h.json",
            {
                "duration_hours": 72.0,
                "max_ram_mib": 2450.0,
                "max_temp_c": 68.5,
                "nvme_gib_per_day": 2.1,
                "rt_p99_ms": 0.62,
                "nan_inf_count": 0,
                "crc32c_errors": 0,
            },
        ),
        "rules_lint": _write_artifact(
            base, "ev/rules_lint.json", {"passed": True, "findings": 0}
        ),
        "audit_licenses": _write_artifact(
            base, "ev/audit_licenses.json", {"passed": True, "violations": 0}
        ),
    }
    mpath = base / "manifest.json"
    mpath.write_text(
        json.dumps({"release_id": "aurora-300k-rc1", "artifacts": artifacts}, indent=2),
        encoding="utf-8",
    )
    return mpath, artifacts




class TestRelease300kAcceptanceAudit(unittest.TestCase):
    def test_synthetic_go_and_atomic_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mpath, _ = _build_valid_bundle(base)
            jout = base / "out.json"
            mout = base / "out.md"
            rc = audit.main(["--manifest", str(mpath), "--json-out", str(jout), "--md-out", str(mout)])
            self.assertEqual(rc, 0)
            rep = json.loads(jout.read_text(encoding="utf-8"))
            self.assertEqual(rep["verdict"], "GO")
            self.assertEqual(rep["passed_count"], 10)
            self.assertEqual(rep["total_count"], 10)
            self.assertEqual(stat.S_IMODE(os.lstat(jout).st_mode), 0o644)
            self.assertEqual(stat.S_IMODE(os.lstat(mout).st_mode), 0o644)
            self.assertIn("`GO`", mout.read_text(encoding="utf-8"))

    def test_fail_closed_each_threshold(self) -> None:
        cases = [
            ("exp_a", {"verdict": "FAIL"}),
            ("exp_b", {"verdict": "KILL"}),
            ("exp_c", {"verdict": "INCOMPLETE"}),
            ("exp_d", {"verdict": "FAIL"}),
            (
                "rss_300k",
                {
                    "modes": {
                        "none": {"vm_hwm_mib": 1000.01, "vm_rss_mib": 800.0, "swap_mib": 0.0},
                        "int16": {"vm_hwm_mib": 899.0, "vm_rss_mib": 899.0, "swap_mib": 0.0},
                        "int16_q213_sr": {"vm_hwm_mib": 899.0, "vm_rss_mib": 899.0, "swap_mib": 0.0},
                        "fp32": {"vm_hwm_mib": 980.0, "vm_rss_mib": 980.0, "swap_mib": 0.0},
                    }
                },
            ),
            (
                "rss_300k",
                {
                    "modes": {
                        "none": {"vm_hwm_mib": 870.0, "vm_rss_mib": 780.0, "swap_mib": 1.0},
                        "int16": {"vm_hwm_mib": 899.0, "vm_rss_mib": 899.0, "swap_mib": 0.0},
                        "int16_q213_sr": {"vm_hwm_mib": 899.0, "vm_rss_mib": 899.0, "swap_mib": 0.0},
                        "fp32": {"vm_hwm_mib": 980.0, "vm_rss_mib": 980.0, "swap_mib": 0.0},
                    }
                },
            ),
            ("mali_long_parity", {"passed": True, "nan_inf_count": 1}),
            ("grid_118g", {"cells_passed": 23, "cells_total": 24, "seizures": 0, "ion_drift": 0.0}),
            ("grid_118g", {"cells_passed": 24, "cells_total": 24, "seizures": 1, "ion_drift": 0.0}),
            (
                "soak_72h",
                {
                    "duration_hours": 71.9,
                    "max_ram_mib": 2400.0,
                    "max_temp_c": 65.0,
                    "nvme_gib_per_day": 1.0,
                    "rt_p99_ms": 0.5,
                    "nan_inf_count": 0,
                    "crc32c_errors": 0,
                },
            ),
            (
                "soak_72h",
                {
                    "duration_hours": 72.0,
                    "max_ram_mib": 2867.1,
                    "max_temp_c": 65.0,
                    "nvme_gib_per_day": 1.0,
                    "rt_p99_ms": 0.5,
                    "nan_inf_count": 0,
                    "crc32c_errors": 0,
                },
            ),
            (
                "soak_72h",
                {
                    "duration_hours": 72.0,
                    "max_ram_mib": 2400.0,
                    "max_temp_c": 75.0,
                    "nvme_gib_per_day": 1.0,
                    "rt_p99_ms": 0.5,
                    "nan_inf_count": 0,
                    "crc32c_errors": 0,
                },
            ),
            (
                "soak_72h",
                {
                    "duration_hours": 72.0,
                    "max_ram_mib": 2400.0,
                    "max_temp_c": 65.0,
                    "nvme_gib_per_day": 5.01,
                    "rt_p99_ms": 0.5,
                    "nan_inf_count": 0,
                    "crc32c_errors": 0,
                },
            ),
            (
                "soak_72h",
                {
                    "duration_hours": 72.0,
                    "max_ram_mib": 2400.0,
                    "max_temp_c": 65.0,
                    "nvme_gib_per_day": 1.0,
                    "rt_p99_ms": 1.01,
                    "nan_inf_count": 0,
                    "crc32c_errors": 0,
                },
            ),
            (
                "soak_72h",
                {
                    "duration_hours": 72.0,
                    "max_ram_mib": 2400.0,
                    "max_temp_c": 65.0,
                    "nvme_gib_per_day": 1.0,
                    "rt_p99_ms": 0.5,
                    "nan_inf_count": 0,
                    "crc32c_errors": 1,
                },
            ),
            ("rules_lint", {"passed": True, "findings": 1}),
            ("audit_licenses", {"passed": True, "violations": 1}),
        ]
        for idx, (art_key, bad_payload) in enumerate(cases):
            with self.subTest(case=idx, key=art_key):
                with tempfile.TemporaryDirectory() as td:
                    base = Path(td)
                    mpath, artifacts = _build_valid_bundle(base)
                    artifacts[art_key] = _write_artifact(base, f"ev/{art_key}.json", bad_payload)
                    mpath.write_text(
                        json.dumps({"release_id": "rc1", "artifacts": artifacts}, indent=2),
                        encoding="utf-8",
                    )
                    rep = audit.run_acceptance_audit(mpath)
                    self.assertEqual(rep["verdict"], "NO-GO")
                    self.assertEqual(rep["artifacts"][art_key]["status"], "FAIL")

    def test_fail_closed_sha256_mismatch_missing_and_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mpath, artifacts = _build_valid_bundle(base)
            # 1. Tamper artifact without updating sha256.
            (base / "ev/exp_a.json").write_text('{"verdict": "PASS"}\n', encoding="utf-8")
            rep = audit.run_acceptance_audit(mpath)
            self.assertEqual(rep["verdict"], "NO-GO")
            self.assertIn("sha256 mismatch", rep["artifacts"]["exp_a"]["failures"][0])

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mpath, _ = _build_valid_bundle(base)
            # 2. Missing file.
            (base / "ev/exp_b.json").unlink()
            rep = audit.run_acceptance_audit(mpath)
            self.assertEqual(rep["verdict"], "NO-GO")
            self.assertEqual(rep["artifacts"]["exp_b"]["status"], "FAIL")

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mpath, artifacts = _build_valid_bundle(base)
            # 3. Symlink artifact rejected via lstat.
            real_target = base / "ev/exp_c_real.json"
            (base / "ev/exp_c.json").rename(real_target)
            os.symlink(real_target, base / "ev/exp_c.json")
            rep = audit.run_acceptance_audit(mpath)
            self.assertEqual(rep["verdict"], "NO-GO")
            self.assertIn("symlink", rep["artifacts"]["exp_c"]["failures"][0])

    def test_reject_symlink_output_and_empty_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mpath, _ = _build_valid_bundle(base)
            real = base / "real.json"
            real.write_text("{}", encoding="utf-8")
            link = base / "link.json"
            os.symlink(real, link)
            rc = audit.main(["--manifest", str(mpath), "--json-out", str(link), "--md-out", str(base / "out.md")])
            self.assertEqual(rc, 1)
            rc_empty = audit.main(["--manifest", "", "--json-out", str(base / "a.json"), "--md-out", str(base / "a.md")])
            self.assertEqual(rc_empty, 2)


    def test_mali_123_4_strict_thresholds_and_anti_relaxation(self) -> None:
        self.assertLessEqual(audit.MAX_MALI_DELTA_W_ABS_FLOOR, 3.0e-5)
        self.assertLessEqual(audit.MAX_MALI_DELTA_W_REL_TOL, 2.0e-2)
        self.assertLessEqual(audit.MAX_MALI_ARGMAX_REL_ERR, 2.0e-2)
        self.assertLessEqual(audit.MAX_MALI_VM_ERR_MV, 1.0e-3)
        self.assertLessEqual(audit.MAX_MALI_ION_DRIFT, 1.0e-9)
        self.assertEqual(audit.MAX_MALI_NAN_INF, 0)
        self.assertFalse(hasattr(audit, "MAX_MALI_DELTA_W_ERR"))
        self.assertFalse(hasattr(audit, "MAX_MALI_STATE_ERR"))

        base_ok = {
            "passed": True,
            "nan_inf_count": 0,
            "max_abs_vm_err_mv": 1.0e-3,
            "ion_drift": 1.0e-9,
            "argmax_rel_err": 2.0e-2,
            "delta_w_ref": 0.0,
            "max_delta_w_err": 3.0e-5,
        }
        self.assertEqual(audit._check_mali_long_parity(base_ok), [])
        rel_ok = dict(base_ok, delta_w_ref=1.0e-2, max_delta_w_err=2.0e-4)
        self.assertEqual(audit._check_mali_long_parity(rel_ok), [])

        # Negative anti-relaxation cases (values that old 5e-4/1e-4 would wrongly accept must fail).
        strict_fails = [
            dict(base_ok, delta_w_ref=1.0e-3, max_delta_w_err=1.8e-4),
            dict(base_ok, delta_w_ref=1.0e-3, max_delta_w_err=3.01e-5),
            dict(base_ok, delta_w_ref=1.0e-2, max_delta_w_err=2.01e-4),
            dict(base_ok, argmax_rel_err=2.01e-2, max_delta_w_err=1.0e-6),
            dict(base_ok, max_abs_vm_err_mv=1.01e-3),
            dict(base_ok, max_abs_vm_err_mv=-1.0e-6),
            dict(base_ok, ion_drift=1.01e-9),
            dict(base_ok, ion_drift=-1.0e-12),
            dict(base_ok, nan_inf_count=1),
            dict(base_ok, nan_inf_count=-1),
            dict(base_ok, delta_w_ref=-1.0e-3),
            dict(base_ok, max_delta_w_err=-1.0e-6),
            dict(base_ok, passed=False),
        ]
        for key in ("passed", "nan_inf_count", "max_abs_vm_err_mv", "ion_drift",
                    "argmax_rel_err", "delta_w_ref", "max_delta_w_err"):
            missing = dict(base_ok)
            del missing[key]
            strict_fails.append(missing)
        for idx, payload in enumerate(strict_fails):
            self.assertTrue(audit._check_mali_long_parity(payload), f"case {idx} must fail")

    def test_mali_123_4_bounds_rss_nonpositive_and_hardening(self) -> None:
        mali_base = {
            "passed": True,
            "nan_inf_count": 0,
            "max_abs_vm_err_mv": 5.0e-4,
            "ion_drift": 1.0e-12,
            "argmax_rel_err": 1.0e-3,
            "delta_w_ref": 1.0e-3,
            "max_delta_w_err": 2.0e-5,
        }
        bad_cases = [
            ("mali_long_parity", dict(mali_base, max_abs_vm_err_mv=1.01e-3)),
            ("mali_long_parity", dict(mali_base, max_delta_w_err=3.01e-5)),
            ("mali_long_parity", dict(mali_base, ion_drift=1.01e-9)),
            ("mali_long_parity", dict(mali_base, argmax_rel_err=2.01e-2)),
            ("mali_long_parity", {"passed": True, "nan_inf_count": 0}),
            ("mali_long_parity", dict(mali_base, passed=False)),
            (
                "rss_300k",
                {
                    "modes": {
                        "none": {"vm_hwm_mib": 0.0, "vm_rss_mib": 0.0, "swap_mib": 0.0},
                        "int16": {"vm_hwm_mib": 800.0, "vm_rss_mib": 790.0, "swap_mib": 0.0},
                        "int16_q213_sr": {"vm_hwm_mib": 800.0, "vm_rss_mib": 790.0, "swap_mib": 0.0},
                        "fp32": {"vm_hwm_mib": 900.0, "vm_rss_mib": 890.0, "swap_mib": 0.0},
                    }
                },
            ),
            (
                "rss_300k",
                {
                    "modes": {
                        "none": {"vm_hwm_mib": 700.0, "vm_rss_mib": 750.0, "swap_mib": 0.0},
                        "int16": {"vm_hwm_mib": 800.0, "vm_rss_mib": 790.0, "swap_mib": 0.0},
                        "int16_q213_sr": {"vm_hwm_mib": 800.0, "vm_rss_mib": 790.0, "swap_mib": 0.0},
                        "fp32": {"vm_hwm_mib": 900.0, "vm_rss_mib": 890.0, "swap_mib": 0.0},
                    }
                },
            ),
            ("grid_118g", {"cells_passed": 24, "cells_total": 24, "seizures": 0, "ion_drift": 1e-12}),
            ("rules_lint", {"passed": False, "findings": 0}),
            ("audit_licenses", {"passed": False, "violations": 0}),
        ]
        for idx, (art_key, bad_payload) in enumerate(bad_cases):
            with self.subTest(hard_case=idx, key=art_key):
                with tempfile.TemporaryDirectory() as td:
                    base = Path(td)
                    mpath, artifacts = _build_valid_bundle(base)
                    artifacts[art_key] = _write_artifact(base, f"ev/{art_key}.json", bad_payload)
                    mpath.write_text(json.dumps({"release_id": "rc1", "artifacts": artifacts}, indent=2), encoding="utf-8")
                    rep = audit.run_acceptance_audit(mpath)
                    self.assertEqual(rep["verdict"], "NO-GO")
                    self.assertEqual(rep["artifacts"][art_key]["status"], "FAIL")

        # Validate both outputs before writing either (md_out symlink must not leave json_out written)
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            mpath, _ = _build_valid_bundle(base)
            real = base / "real.md"
            real.write_text("x", encoding="utf-8")
            bad_md = base / "bad.md"
            os.symlink(real, bad_md)
            json_out = base / "report.json"
            rc = audit.main(["--manifest", str(mpath), "--json-out", str(json_out), "--md-out", str(bad_md)])
            self.assertEqual(rc, 1)
            self.assertFalse(json_out.exists())
            # Identical json_out and md_out rejected
            rc2 = audit.main(["--manifest", str(mpath), "--json-out", str(json_out), "--md-out", str(json_out)])
            self.assertEqual(rc2, 1)

if __name__ == "__main__":
    unittest.main()
