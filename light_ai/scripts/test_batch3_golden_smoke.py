#!/usr/bin/env python3
"""Unit tests for light_ai/scripts/batch3_golden_smoke.py (full DI, fail-closed)."""

from __future__ import annotations

import json
import math
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch3_golden_smoke as smoke  # noqa: E402


class Batch3GoldenSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cfg_dir = self.root / "light_ai" / "config"
        self.cfg_dir.mkdir(parents=True, exist_ok=True)
        (self.cfg_dir / "default.ini").write_text(
            "[bio]\n"
            "bion_schema_rev = 16r3\n"
            "ewc_enabled = false\n"
            "schema_consolidation_enabled = false\n"
            "fast_predictor_feedback = false\n"
            "modular_router_enabled = false\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _base_deps(self, **overrides: object) -> smoke.SmokeDependencies:
        base = smoke.build_dry_run_dependencies(self.root, self.cfg_dir)
        data = {f.name: getattr(base, f.name) for f in smoke.dataclasses.fields(base)}
        data.update(overrides)
        return smoke.SmokeDependencies(**data)

    def test_all_seven_pass_on_clean_inputs(self) -> None:
        report = smoke.run_golden_smoke(self._base_deps(), dry_run=True)
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["passed_count"], 7)
        self.assertEqual(report["total_count"], 7)
        self.assertEqual(report["failed_checks"], [])

    def test_check1_rejects_opt_in_true_and_allows_bion_schema_rev(self) -> None:
        ok = smoke.check_config_opt_in_defaults(self.cfg_dir)
        self.assertTrue(ok.passed)
        self.assertEqual(ok.metrics["opt_in_keys_checked"], 4)

        (self.cfg_dir / "bad.ini").write_text("[bio]\nmodular_cortex = true\n", encoding="utf-8")
        bad = smoke.check_config_opt_in_defaults(self.cfg_dir)
        self.assertFalse(bad.passed)
        self.assertTrue(any("modular_cortex" in v for v in bad.metrics["violations"]))

    def test_check1_supports_flat_ini_and_enforces_opt_in_fail_closed(self) -> None:
        (self.cfg_dir / "flat_ok.ini").write_text(
            "# flat runtime config without section headers\n"
            "device = /dev/video20\n"
            "ewc_enabled = false\n"
            "modular_router_enabled = false\n",
            encoding="utf-8",
        )
        ok = smoke.check_config_opt_in_defaults(self.cfg_dir)
        self.assertTrue(ok.passed)
        self.assertEqual(ok.metrics["opt_in_keys_checked"], 6)

        (self.cfg_dir / "flat_bad.ini").write_text(
            "device = /dev/video20\newc_enabled = true\n",
            encoding="utf-8",
        )
        bad = smoke.check_config_opt_in_defaults(self.cfg_dir)
        self.assertFalse(bad.passed)
        self.assertTrue(any("[__root__].ewc_enabled" in v for v in bad.metrics["violations"]))

        (self.cfg_dir / "flat_bad.ini").unlink()
        (self.cfg_dir / "flat_malformed.ini").write_text("not_a_kv_line\n", encoding="utf-8")
        mal = smoke.check_config_opt_in_defaults(self.cfg_dir)
        self.assertFalse(mal.passed)
        self.assertTrue(any("parse_error=" in v for v in mal.metrics["violations"]))

    def test_check2_voice_sdr_hash_and_forbidden_tails(self) -> None:
        good_hash = "b" * 64
        r_ok = smoke.check_voice_sdr_identity_and_hygiene(
            self.root,
            {"pre_346_sha256": good_hash, "post_346_sha256": good_hash, "scan_paths": [self.cfg_dir]},
            lambda _r: (True, "ok"),
        )
        self.assertTrue(r_ok.passed)

        r_mismatch = smoke.check_voice_sdr_identity_and_hygiene(
            self.root,
            {"pre_346_sha256": "a" * 64, "post_346_sha256": "b" * 64, "scan_paths": [self.cfg_dir]},
            lambda _r: (True, "ok"),
        )
        self.assertFalse(r_mismatch.passed)

        (self.cfg_dir / "legacy.ini").write_text("[audio]\nzipformer_chunk_ms = 160\n", encoding="utf-8")
        r_tail = smoke.check_voice_sdr_identity_and_hygiene(
            self.root,
            {"pre_346_sha256": good_hash, "post_346_sha256": good_hash, "scan_paths": [self.cfg_dir]},
            lambda _r: (True, "ok"),
        )
        self.assertFalse(r_tail.passed)
        self.assertTrue(r_tail.metrics["forbidden_tail_hits"])

    def test_check3_rt_budget_fail_closed(self) -> None:
        self.assertTrue(smoke.check_rt_budget({"rt_p99_ms": 1.0, "hot_path_allocs": 0, "page_faults": 0}).passed)
        self.assertFalse(smoke.check_rt_budget({"rt_p99_ms": 1.01, "hot_path_allocs": 0, "page_faults": 0}).passed)
        self.assertFalse(smoke.check_rt_budget({"rt_p99_ms": math.nan, "hot_path_allocs": 0, "page_faults": 0}).passed)
        self.assertFalse(smoke.check_rt_budget({"rt_p99_ms": 0.5, "hot_path_allocs": 1, "page_faults": 0}).passed)
        self.assertFalse(smoke.check_rt_budget({"rt_p99_ms": 0.5, "hot_path_allocs": 0, "page_faults": 1}).passed)

    def test_check4_npu_smoke_rejects_core012_and_limits(self) -> None:
        base = {"distilhubert_ms": 45.0, "vocos_ms": 10.0, "nan_inf": 0, "npu_core_mask": "CORE_2"}
        self.assertTrue(smoke.check_npu_smoke(base).passed)
        self.assertFalse(smoke.check_npu_smoke({**base, "npu_core_mask": "core0"}).passed)
        self.assertFalse(smoke.check_npu_smoke({**base, "npu_core_mask": "core012"}).passed)
        self.assertFalse(smoke.check_npu_smoke({**base, "distilhubert_ms": 45.1}).passed)
        self.assertFalse(smoke.check_npu_smoke({**base, "vocos_ms": 10.1}).passed)
        self.assertFalse(smoke.check_npu_smoke({**base, "nan_inf": 1}).passed)

    def test_check5_mini_sleep_fail_closed(self) -> None:
        base = {
            "phase": "SLEEP_CONSOLIDATION",
            "atomic_bion_commit": True,
            "bion_crc32c_errors": 0,
            "emmc_writes": 0}
        self.assertTrue(smoke.check_mini_sleep(base).passed)
        self.assertFalse(smoke.check_mini_sleep({**base, "emmc_writes": 1}).passed)
        self.assertFalse(smoke.check_mini_sleep({**base, "bion_crc32c_errors": 1}).passed)
        self.assertFalse(smoke.check_mini_sleep({**base, "atomic_bion_commit": False}).passed)

    def test_check6_bg_arbiter_channels_and_starvation(self) -> None:
        base = {"channels_present": [0, 1, 2, 3, 4], "max_starvation_ticks": 4, "nan_fail_safe": True}
        self.assertTrue(smoke.check_bg_arbiter(base).passed)
        self.assertFalse(smoke.check_bg_arbiter({**base, "channels_present": [0, 1, 2, 3]}).passed)
        self.assertFalse(smoke.check_bg_arbiter({**base, "max_starvation_ticks": 5}).passed)
        self.assertFalse(smoke.check_bg_arbiter({**base, "nan_fail_safe": False}).passed)

    def test_check7_aurora_guard_e2e_strict_200ms(self) -> None:
        self.assertTrue(smoke.check_aurora_guard_e2e({"passed": 14, "total": 14, "duration_ms": 199.9}).passed)
        self.assertFalse(smoke.check_aurora_guard_e2e({"passed": 14, "total": 14, "duration_ms": 200.0}).passed)
        self.assertFalse(smoke.check_aurora_guard_e2e({"passed": 13, "total": 14, "duration_ms": 50.0}).passed)

    def test_atomic_json_write_mode_and_symlink_rejection(self) -> None:
        out_path = self.root / "out" / "smoke.json"
        rc = smoke.main([
            "--repo-root", str(self.root),
            "--config-dir", str(self.cfg_dir),
            "--dry-run",
            "--out-json", str(out_path),
        ])
        self.assertEqual(rc, 0)
        self.assertTrue(out_path.is_file())
        mode = stat.S_IMODE(os.lstat(out_path).st_mode)
        self.assertEqual(mode, 0o644)
        parsed = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(parsed["verdict"], "PASS")
        self.assertEqual(parsed["passed_count"], 7)

        link_path = self.root / "out" / "symlink.json"
        link_path.symlink_to(out_path)
        with self.assertRaises(ValueError):
            smoke.write_json_atomic(link_path, parsed)

    def test_missing_live_probes_fail_closed(self) -> None:
        rc = smoke.main(["--repo-root", str(self.root), "--config-dir", str(self.cfg_dir)])
        self.assertEqual(rc, 1)



class TestBatch3GoldenSmokeFix1(unittest.TestCase):
    def test_missing_or_empty_scan_roots_fail_closed_and_probe_scan_paths_ignored(self) -> None:
        import batch3_golden_smoke as bgs
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "cfg"
            cfg.mkdir()
            (cfg / "a.ini").write_text("ewc_enabled=false\n", encoding="utf-8")
            missing = root / "does_not_exist"
            res_missing = bgs.check_voice_sdr_identity_and_hygiene(
                root,
                {"pre_346_sha256": "a" * 64, "post_346_sha256": "a" * 64, "scan_paths": []},
                lambda _r: (True, "ok"),
                scan_roots=(missing,),
                config_dir=cfg,
            )
            self.assertFalse(res_missing.passed)
            self.assertIn("forbidden_tails=", res_missing.reason)

            res_empty = bgs.check_voice_sdr_identity_and_hygiene(
                root,
                {"pre_346_sha256": "a" * 64, "post_346_sha256": "a" * 64},
                lambda _r: (True, "ok"),
                scan_roots=(),
                config_dir=cfg,
            )
            self.assertFalse(res_empty.passed)

    def test_probe_json_cli_config_dir_precedence_and_nan_sanitized_json(self) -> None:
        import batch3_golden_smoke as bgs
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cli_cfg = root / "cli_cfg"
            cli_cfg.mkdir()
            (cli_cfg / "opt.ini").write_text("ewc_enabled=false\n", encoding="utf-8")
            probe_cfg = root / "probe_cfg"
            probe_cfg.mkdir()
            (probe_cfg / "opt.ini").write_text("ewc_enabled=true\n", encoding="utf-8")
            deps = bgs.build_probe_json_dependencies(root, {"config_dir": str(probe_cfg)}, config_dir=cli_cfg)
            self.assertEqual(deps.config_dir, cli_cfg)
            out_p = root / "nan_out.json"
            bgs.write_json_atomic(out_p, {"rt_p99_ms": float("nan"), "ok": False})
            parsed = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertIsNone(parsed["rt_p99_ms"])

    def test_write_json_atomic_single_open_flags_no_toctou(self) -> None:
        import batch3_golden_smoke as bgs
        from unittest.mock import patch

        calls = []
        real_open = os.open

        def spy_open(path, flags, *args, **kwargs):
            calls.append((str(path), flags))
            return real_open(path, flags, *args, **kwargs)

        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "atomic.json"
            with patch("os.open", side_effect=spy_open):
                bgs.write_json_atomic(out_p, {"ok": True})
            self.assertEqual(len(calls), 2)
            tmp_flags = calls[0][1]
            dir_flags = calls[1][1]
            self.assertTrue(tmp_flags & os.O_CREAT)
            self.assertTrue(tmp_flags & os.O_EXCL)
            self.assertTrue(tmp_flags & getattr(os, "O_NOFOLLOW", 0))
            self.assertTrue(tmp_flags & getattr(os, "O_CLOEXEC", 0))
            self.assertTrue(dir_flags & getattr(os, "O_DIRECTORY", 0))
            self.assertTrue(dir_flags & getattr(os, "O_NOFOLLOW", 0))
            self.assertTrue(dir_flags & getattr(os, "O_CLOEXEC", 0))
            self.assertEqual(os.stat(out_p).st_mode & 0o777, 0o644)

if __name__ == "__main__":
    unittest.main()
