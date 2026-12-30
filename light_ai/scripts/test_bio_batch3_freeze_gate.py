#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for bio_batch3_freeze_gate.py (K-61 Task 2)."""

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
from unittest.mock import patch

SCRIPT_DIR = str(Path(__file__).resolve().parent)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import bio_batch3_freeze_gate as mod  # noqa: E402

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
TREE_A = "1" * 40
TREE_B = "2" * 40
TREE_C = "3" * 40


def _valid_manifest() -> dict:
    counters = []
    for spec in mod.CANONICAL_TELEMETRY_REGISTRY:
        item = {
            "name": spec.name,
            "section": spec.section,
            "type": spec.value_type,
            "unit": spec.unit,
        }
        if spec.day0_baseline_required:
            item["day0_baseline_present"] = True
        if spec.denominator is not None:
            item["denominator"] = spec.denominator
        counters.append(item)

    return {
        "telemetry_registry": {
            "schema_version": 1,
            "counters": counters,
        },
        "flux_components": [
            {
                "name": "vad_snr_adaptive",
                "status": "frozen",
                "config_sha256": SHA_A,
                "connected_to_acceptance_gate": True,
            },
            {
                "name": "exp_b_envelope_align",
                "status": "experimental",
                "config_sha256": "",
                "connected_to_acceptance_gate": False,
            },
        ],
        "merge_waves": {
            "prs": [
                {
                    "pr_id": "PR-101",
                    "wave": "A",
                    "role": "base_contracts",
                    "order_index": 0,
                    "depends_on": [],
                    "modular_golden_changed": False,
                },
                {
                    "pr_id": "PR-102",
                    "wave": "B",
                    "role": "consumers_gates",
                    "order_index": 1,
                    "depends_on": ["PR-101"],
                    "modular_golden_changed": True,
                    "golden_update_justification": "Updated modular speech gate baseline",
                },
                {
                    "pr_id": "PR-103",
                    "wave": "C",
                    "role": "integration_tests_docs",
                    "order_index": 2,
                    "depends_on": ["PR-102"],
                    "modular_golden_changed": False,
                },
            ],
            "wave_boundaries": {
                "A": {"tsan_passed": True, "tree_sha256": TREE_A},
                "B": {"tsan_passed": True, "tree_sha256": TREE_B},
                "C": {"tsan_passed": True, "tree_sha256": TREE_C},
            },
            "core_golden_mutated": False,
            "expected_core_goldens": {"adex_stdp_core": SHA_B},
            "core_goldens": {"adex_stdp_core": SHA_B},
        },
        "interlocks": {
            "degraded_freeze_active": True,
            "upgrade_allowed": False,
            "utterance_rate_limiter_present": True,
        },
    }


def _codes(report: dict) -> set:
    return {v["code"] for v in report["violations"]}


class TestBioBatch3FreezeGate(unittest.TestCase):
    def test_valid_manifest_passes(self) -> None:
        report = mod.run_freeze_gate(_valid_manifest())
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["violations"], [])
        self.assertEqual(report["k_max_speech_tags"], 4096)
        body = {k: v for k, v in report.items() if k != "report_sha256"}
        self.assertEqual(report["report_sha256"], mod.canonical_sha256(body))

    def test_telemetry_rename_without_bump_fails(self) -> None:
        m = _valid_manifest()
        for c in m["telemetry_registry"]["counters"]:
            if c["name"] == "cortex_fpred_weekly_median_abs_rpe_vs_day0":
                c["name"] = "cortex_fpred_rpe_renamed"
        report = mod.run_freeze_gate(m)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertIn("FREEZE_VIOLATION", _codes(report))

    def test_telemetry_unit_or_denominator_change_without_bump_fails(self) -> None:
        m = _valid_manifest()
        for c in m["telemetry_registry"]["counters"]:
            if c["name"] == "speech_tag_occupancy_ratio":
                c["denominator"] = 2048
        report = mod.run_freeze_gate(m)
        self.assertIn("FREEZE_VIOLATION", _codes(report))

    def test_telemetry_missing_day0_baseline_fails(self) -> None:
        m = _valid_manifest()
        for c in m["telemetry_registry"]["counters"]:
            if c["name"] == "vad_novelty_ks_vs_day0":
                c["day0_baseline_present"] = False
        report = mod.run_freeze_gate(m)
        self.assertIn("FREEZE_VIOLATION", _codes(report))

    def test_flux_frozen_requires_64hex_sha256(self) -> None:
        m = _valid_manifest()
        m["flux_components"][0]["config_sha256"] = "not-a-sha"
        report = mod.run_freeze_gate(m)
        self.assertIn("EXPERIMENTAL_IN_GATE_FORBIDDEN", _codes(report))

    def test_flux_experimental_in_gate_forbidden(self) -> None:
        m = _valid_manifest()
        m["flux_components"][1]["connected_to_acceptance_gate"] = True
        report = mod.run_freeze_gate(m)
        self.assertIn("EXPERIMENTAL_IN_GATE_FORBIDDEN", _codes(report))

    def test_flux_extra_component_also_checked(self) -> None:
        m = _valid_manifest()
        m["flux_components"].append(
            {
                "name": "extra_exp_probe",
                "status": "experimental",
                "connected_to_acceptance_gate": True,
            }
        )
        report = mod.run_freeze_gate(m)
        self.assertIn("EXPERIMENTAL_IN_GATE_FORBIDDEN", _codes(report))

    def test_merge_wave_cross_order_violation(self) -> None:
        m = _valid_manifest()
        m["merge_waves"]["prs"][1]["order_index"] = 3
        report = mod.run_freeze_gate(m)
        self.assertIn("MERGE_WAVE_ORDER_VIOLATION", _codes(report))

    def test_merge_wave_missing_tsan_or_tree_sha_on_wave_c(self) -> None:
        m = _valid_manifest()
        m["merge_waves"]["wave_boundaries"]["C"]["tsan_passed"] = False
        report = mod.run_freeze_gate(m)
        self.assertIn("MERGE_WAVE_ORDER_VIOLATION", _codes(report))

        m2 = _valid_manifest()
        m2["merge_waves"]["wave_boundaries"]["C"]["tree_sha256"] = "bad"
        report2 = mod.run_freeze_gate(m2)
        self.assertIn("MERGE_WAVE_ORDER_VIOLATION", _codes(report2))

    def test_modular_golden_requires_justification_and_core_forbidden(self) -> None:
        m = _valid_manifest()
        m["merge_waves"]["prs"][1]["golden_update_justification"] = "   "
        report = mod.run_freeze_gate(m)
        self.assertIn("MERGE_WAVE_ORDER_VIOLATION", _codes(report))

        m2 = _valid_manifest()
        m2["merge_waves"]["core_goldens"]["adex_stdp_core"] = SHA_C
        report2 = mod.run_freeze_gate(m2)
        self.assertIn("CORE_GOLDEN_MUTATION_FORBIDDEN", _codes(report2))

    def test_interlock_degraded_freeze_and_rate_limiter_checks(self) -> None:
        m = _valid_manifest()
        m["interlocks"]["upgrade_allowed"] = True
        report = mod.run_freeze_gate(m)
        self.assertIn("INTERLOCK_VIOLATION", _codes(report))

        m2 = _valid_manifest()
        m2["interlocks"]["utterance_rate_limiter_present"] = False
        report2 = mod.run_freeze_gate(m2)
        self.assertIn("RATE_LIMITER_MISSING", _codes(report2))

    def test_strict_json_rejects_duplicate_keys_nan_inf_bool_as_int(self) -> None:
        with self.assertRaises(ValueError):
            mod.load_strict_json(b'{"k": NaN}')
        with self.assertRaises(ValueError):
            mod.load_strict_json(b'{"k": Infinity}')
        with self.assertRaises(ValueError):
            mod.load_strict_json(b'{"k": 1, "k": 2}')

        m = copy.deepcopy(_valid_manifest())
        m["telemetry_registry"]["schema_version"] = True
        report = mod.run_freeze_gate(m)
        self.assertIn("FREEZE_VIOLATION", _codes(report))

    def test_cli_dry_run_atomic_0644_and_symlink_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "manifest.json"
            out = root / "report.json"
            inp.write_text(json.dumps(_valid_manifest()), encoding="ascii")

            writes = []
            buf = io.StringIO()
            with patch.object(sys, "stdout", buf):
                rc = mod.main(
                    ["--input", str(inp), "--output", str(out), "--dry-run"],
                    write_fn=lambda p, d: writes.append((p, d)),
                )
            self.assertEqual(rc, 0)
            self.assertEqual(writes, [])
            self.assertFalse(out.exists())

            buf2 = io.StringIO()
            with patch.object(sys, "stdout", buf2):
                rc2 = mod.main(["--input", str(inp), "--output", str(out)])
            self.assertEqual(rc2, 0)
            self.assertEqual(stat.S_IMODE(os.stat(out).st_mode), 0o644)

            sym_in = root / "sym_in.json"
            sym_in.symlink_to(inp)
            err = io.StringIO()
            with patch.object(sys, "stderr", err):
                rc3 = mod.main(["--input", str(sym_in), "--dry-run"])
            self.assertEqual(rc3, 2)

            sym_out = root / "sym_out.json"
            sym_out.symlink_to(out)
            err2 = io.StringIO()
            with patch.object(sys, "stderr", err2):
                rc4 = mod.main(["--input", str(inp), "--output", str(sym_out)])
            self.assertEqual(rc4, 2)

    def test_io_open_flags_include_cloexec_nonblock_and_directory_fsync(self) -> None:
        calls = []
        real_open = os.open

        def spy_open(path, flags, *args, **kwargs):
            calls.append((str(path), flags))
            return real_open(path, flags, *args, **kwargs)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "out.json"
            with patch("os.open", side_effect=spy_open):
                mod.atomic_write_0644(p, b'{"ok":true}\n')
                raw = mod.read_regular_file_bytes(p)
            self.assertEqual(raw, b'{"ok":true}\n')
            self.assertEqual(len(calls), 3)
            tmp_f, dir_f, rd_f = calls[0][1], calls[1][1], calls[2][1]
            self.assertTrue(tmp_f & getattr(os, "O_CLOEXEC", 0))
            self.assertTrue(tmp_f & getattr(os, "O_NOFOLLOW", 0))
            self.assertTrue(dir_f & getattr(os, "O_DIRECTORY", 0))
            self.assertTrue(dir_f & getattr(os, "O_NOFOLLOW", 0))
            self.assertTrue(dir_f & getattr(os, "O_CLOEXEC", 0))
            self.assertTrue(rd_f & getattr(os, "O_CLOEXEC", 0))
            self.assertTrue(rd_f & getattr(os, "O_NONBLOCK", 0))
            self.assertTrue(rd_f & getattr(os, "O_NOFOLLOW", 0))

if __name__ == "__main__":
    unittest.main()
