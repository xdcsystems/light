#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# scripts/test_rss_123_3_four_mode_probe.py
# Unit tests for rss_123_3_four_mode_probe.py using pure stdlib mocks.

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import unittest
from typing import List, Optional, Sequence, Tuple

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import rss_123_3_four_mode_probe as probe  # noqa: E402


def make_mock_json(rss_mib: float, hwm_mib: float) -> str:
    return json.dumps(
        {
            "VmRSS": int(rss_mib * probe.BYTES_PER_MIB),
            "VmHWM": int(hwm_mib * probe.BYTES_PER_MIB),
            "within_1000mib_limit": hwm_mib <= 1000.0,
        }
    )


class TestRssFourModeProbe(unittest.TestCase):
    def setUp(self) -> None:
        self._root = SCRIPT_DIR.parent / ".tmp_test_rss_probe"
        self.base_dir = self._root / self._testMethodName
        if self.base_dir.exists():
            shutil.rmtree(self.base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self.base_dir.exists():
            shutil.rmtree(self.base_dir, ignore_errors=True)

    @classmethod
    def tearDownClass(cls) -> None:
        root = SCRIPT_DIR.parent / ".tmp_test_rss_probe"
        if root.exists():
            shutil.rmtree(root, ignore_errors=True)

    def test_validate_out_dir_rejects_tmp_var_tmp_and_home(self) -> None:
        with self.assertRaises(ValueError):
            probe.validate_out_dir(pathlib.Path("/tmp/bad_rss_out"))
        with self.assertRaises(ValueError):
            probe.validate_out_dir(pathlib.Path("/var/tmp/bad_rss_out"))
        home_env = os.environ.get("HOME", "")
        if home_env:
            with self.assertRaises(ValueError):
                probe.validate_out_dir(pathlib.Path(home_env))

    def test_parse_nested_nan_bool_and_nonpositive_rejected(self) -> None:
        rss_b, hwm_b, has_nan, err = probe.parse_memory_from_output(
            '{"after_deltas_traces_touch": {"vm_rss_bytes": NaN, "vm_hwm_bytes": 1000}}',
            "",
        )
        self.assertIsNone(rss_b)
        self.assertIsNone(hwm_b)
        self.assertTrue(has_nan)
        self.assertTrue(err)

        rss_b2, hwm_b2, _, err2 = probe.parse_memory_from_output(
            '{"VmRSS": true, "VmHWM": -1}',
            "",
        )
        self.assertIsNone(rss_b2)
        self.assertIsNone(hwm_b2)
        self.assertTrue(err2)

        out = (
            "log: info about inf path\n"
            "{\n"
            '  "after_deltas_traces_touch": {\n'
            '    "vm_rss_bytes": 819200000,\n'
            '    "vm_hwm_bytes": 900000000\n'
            "  }\n"
            "}\n"
        )
        rss_b3, hwm_b3, has_nan3, err3 = probe.parse_memory_from_output(out, "")
        self.assertEqual(rss_b3, 819200000)
        self.assertEqual(hwm_b3, 900000000)
        self.assertFalse(has_nan3)
        self.assertEqual(err3, "")

    def test_parse_proc_status_fallback(self) -> None:
        rss_b, hwm_b, has_nan, err = probe.parse_memory_from_output("VmRSS:\t800000 kB\nVmHWM:\t850000 kB\n", "")
        self.assertEqual(rss_b, 800000 * 1024)
        self.assertEqual(hwm_b, 850000 * 1024)
        self.assertFalse(has_nan)
        self.assertEqual(err, "")

    def test_four_mode_happy_path_and_sha256sums(self) -> None:
        seen_cmds: List[List[str]] = []
        mode_outputs = {
            "none": make_mock_json(781.5, 874.0),
            "int16": make_mock_json(890.0, 903.5),
            "fp32_21": make_mock_json(970.0, 983.5),
            "fp32_15": make_mock_json(912.0, 926.0),
        }

        def fake_which(name: str) -> Optional[str]:
            return f"/usr/bin/{name}" if name in ("systemd-run", "sudo") else None

        def fake_run(cmd: Sequence[str], _timeout: int) -> Tuple[int, str, str]:
            cmd_list = list(cmd)
            if cmd_list[:2] == ["git", "rev-parse"]:
                return 0, "d080334a", ""
            if "-c" in cmd_list:
                return 0, "memory.max=1048576000 memory.swap.max=0", ""
            seen_cmds.append(cmd_list)
            tf = cmd_list[cmd_list.index("--trace-format") + 1]
            if tf == "none":
                return 0, mode_outputs["none"], ""
            if tf == "int16":
                return 0, mode_outputs["int16"], ""
            if "15000000" in cmd_list:
                return 0, mode_outputs["fp32_15"], ""
            return 0, mode_outputs["fp32_21"], ""

        rc, summary = probe.run_four_mode_probe(
            binary="build/tools/training_harness",
            out_dir=self.base_dir,
            cgroup_mode="systemd-run",
            require_cgroup=True,
            run_fn=fake_run,
            which_fn=fake_which,
            swap_total_kib=0,
        )
        self.assertEqual(rc, 0)
        self.assertTrue(summary["all_passed"])
        self.assertTrue(summary["cgroup"]["confirmed"])
        self.assertEqual(summary["cgroup"]["active_mode"], "systemd-run-user")
        self.assertEqual(len(seen_cmds), 4)

        by_name = {m["name"]: m for m in summary["modes"]}
        self.assertAlmostEqual(by_name["none"]["delta_vs_none_mib"], 0.0, places=2)
        self.assertAlmostEqual(by_name["int16_21m"]["delta_vs_none_mib"], 29.5, places=2)
        self.assertAlmostEqual(by_name["fp32_21m"]["delta_vs_none_mib"], 109.5, places=2)
        self.assertAlmostEqual(by_name["fp32_15m"]["delta_vs_none_mib"], 52.0, places=2)

        sums_lines = (self.base_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(sums_lines), 6)
        for line in sums_lines:
            digest, fname = line.split("  ", 1)
            actual = hashlib.sha256((self.base_dir / fname).read_bytes()).hexdigest()
            self.assertEqual(digest, actual)

    def test_sudo_fallback_and_cgroup_probe_exception(self) -> None:
        def fake_which(name: str) -> Optional[str]:
            return f"/usr/bin/{name}" if name in ("systemd-run", "sudo") else None

        def fake_run(cmd: Sequence[str], _timeout: int) -> Tuple[int, str, str]:
            cmd_list = list(cmd)
            if "--user" in cmd_list:
                raise OSError("no user bus")
            if cmd_list[0].endswith("sudo") and "-c" in cmd_list:
                return 0, "memory.max=1048576000 memory.swap.max=0", ""
            return 1, "", "unexpected"

        cfg = probe.detect_cgroup_config("auto", 1000, which_fn=fake_which, run_fn=fake_run, swap_total_kib=0)
        self.assertTrue(cfg.confirmed)
        self.assertEqual(cfg.active_mode, "sudo-systemd-run")

    def test_auto_cgroup_fails_closed_when_unconfirmed(self) -> None:
        def fake_which(name: str) -> Optional[str]:
            return "/usr/bin/systemd-run" if name == "systemd-run" else None

        def fake_run(_cmd: Sequence[str], _timeout: int) -> Tuple[int, str, str]:
            return 1, "memory.max=max memory.swap.max=max", ""

        with self.assertRaises(RuntimeError):
            probe.run_four_mode_probe(
                binary="build/tools/training_harness",
                out_dir=self.base_dir,
                cgroup_mode="auto",
                run_fn=fake_run,
                which_fn=fake_which,
                swap_total_kib=2048,
            )

    def test_timeout_nonzero_rc_and_byte_exact_cap_emit_artifacts(self) -> None:
        def fake_run(cmd: Sequence[str], timeout: int) -> Tuple[int, str, str]:
            cmd_list = list(cmd)
            if cmd_list[:2] == ["git", "rev-parse"]:
                raise subprocess.TimeoutExpired(cmd_list, timeout)
            if "none" in cmd_list:
                return (
                    0,
                    json.dumps({"VmRSS": 800 * probe.BYTES_PER_MIB_INT, "VmHWM": 1000 * probe.BYTES_PER_MIB_INT + 1}),
                    "",
                )
            if "int16" in cmd_list:
                raise subprocess.TimeoutExpired(cmd_list, timeout)
            if "15000000" in cmd_list:
                raise OSError("exec failed")
            return 137, "", "killed"

        rc, summary = probe.run_four_mode_probe(
            binary="build/tools/training_harness",
            out_dir=self.base_dir,
            cgroup_mode="none",
            run_fn=fake_run,
            swap_total_kib=0,
        )
        self.assertEqual(rc, 1)
        self.assertFalse(summary["all_passed"])
        by_name = {m["name"]: m for m in summary["modes"]}
        self.assertFalse(by_name["none"]["within_1000_mib"])
        self.assertEqual(by_name["int16_21m"]["rc"], 124)
        self.assertEqual(by_name["fp32_15m"]["rc"], 126)
        self.assertEqual(by_name["fp32_21m"]["rc"], 137)
        self.assertTrue((self.base_dir / "SHA256SUMS.txt").is_file())

    def test_dry_run_and_invalid_cli_args(self) -> None:
        def fail_if_called(cmd: Sequence[str], _timeout: int) -> Tuple[int, str, str]:
            if list(cmd)[:2] == ["git", "rev-parse"]:
                return 0, "d080334a", ""
            raise AssertionError("subprocess should not run in dry-run")

        rc, summary = probe.run_four_mode_probe(
            binary="build/tools/training_harness",
            out_dir=self.base_dir,
            cgroup_mode="auto",
            dry_run=True,
            run_fn=fail_if_called,
            swap_total_kib=0,
        )
        self.assertEqual(rc, 0)
        self.assertTrue(summary["dry_run"])
        self.assertFalse(summary["all_passed"])
        rep = (self.base_dir / "report_123_3.md").read_text(encoding="utf-8")
        self.assertIn("DRY_RUN", rep)
        self.assertNotIn("| PASS |", rep)

        self.assertEqual(probe.main(["--out-dir", str(self.base_dir), "--memory-max-mib", "1500", "--cgroup-mode", "none"]), 2)
        self.assertEqual(probe.main(["--out-dir", str(self.base_dir), "--memory-max-mib", "1500", "--dry-run"]), 2)
        self.assertEqual(probe.main(["--out-dir", str(self.base_dir), "--timeout-sec", "0", "--cgroup-mode", "none"]), 2)
        self.assertEqual(probe.main(["--out-dir", str(self.base_dir), "--cgroup-mode", "none", "--require-cgroup"]), 2)

    def test_cgroup_verify_cmd_compiles_and_parses_cleanly(self) -> None:
        cmd = probe._build_cgroup_verify_cmd(1000, 0)
        self.assertEqual(len(cmd), 3)
        self.assertEqual(cmd[1], "-c")
        code_obj = compile(cmd[2], "<cgroup_verify>", "exec")
        self.assertIsNotNone(code_obj)
        # Verify real Python parser accepts the script without SyntaxError.
        proc = subprocess.run(
            [sys.executable, "-c", "import ast, sys; ast.parse(sys.argv[1])", cmd[2]],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("cgroup_v2_missing", cmd[2])

    def test_non_finite_array_and_sub_byte_float_and_timeout_bytes(self) -> None:
        # Earlier JSON object has array NaN; later object has valid VmRSS/VmHWM.
        multi = '{"vals": [1.0, NaN]}\n{"VmRSS": 1048576, "VmHWM": 2097152}'
        rss_b, hwm_b, has_nan, _ = probe.parse_memory_from_output(multi, "")
        self.assertEqual(rss_b, 1048576)
        self.assertEqual(hwm_b, 2097152)
        self.assertTrue(has_nan)
        self.assertIsNone(probe._parse_positive_int_bytes(0.5))
        self.assertEqual(probe._parse_positive_int_bytes(1024), 1024)

        def fake_timeout_bytes(cmd: Sequence[str], timeout: int) -> Tuple[int, str, str]:
            cmd_list = list(cmd)
            if cmd_list[:2] == ["git", "rev-parse"]:
                return 0, "d080334a", ""
            raise subprocess.TimeoutExpired(cmd_list, timeout, output=b"partial-out", stderr=b"partial-err")

        rc, _ = probe.run_four_mode_probe(
            binary="build/tools/training_harness",
            out_dir=self.base_dir,
            cgroup_mode="none",
            run_fn=fake_timeout_bytes,
            swap_total_kib=0,
        )
        self.assertEqual(rc, 1)
        log_txt = (self.base_dir / "mode_none.log").read_text(encoding="utf-8")
        self.assertIn("partial-out", log_txt)
        self.assertIn("partial-err", log_txt)


if __name__ == "__main__":
    unittest.main()
