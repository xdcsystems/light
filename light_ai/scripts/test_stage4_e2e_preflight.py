#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for stage4_e2e_preflight.py (Python 3.9+ stdlib-only)."""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import stage4_e2e_preflight as preflight  # noqa: E402


GOOD_MEMINFO = (
    "MemTotal:        3984384 kB\n"
    "MemFree:          900000 kB\n"
    "MemAvailable:    1600000 kB\n"
    "SwapTotal:             0 kB\n"
    "CmaTotal:         262144 kB\n"
    "CmaFree:          204800 kB\n"
)


def make_good_probes() -> preflight.HostProbes:
    return preflight.HostProbes(
        read_meminfo=lambda: GOOD_MEMINFO,
        read_swap_max=lambda: 0,
        read_nvme_free_gib=lambda _p: 45.5,
        read_rtc_utc=lambda: datetime(2026, 12, 29, 0, 15, 0, tzinfo=timezone.utc),
        read_voice_unit_text=lambda: "[Service]\n# curiosity disabled\nExecStart=/usr/bin/light-ai-voice --mode=clean\n",
        list_active_processes=lambda: ["/sbin/init", "/usr/bin/python3 worker.py", "grep cmake README.md"],
    )


class TestStage4E2EPreflight(unittest.TestCase):
    def setUp(self) -> None:
        self.repo_root = preflight.default_repo_light_ai_dir()
        self.build_root = preflight.default_build_root(self.repo_root)
        self.test_root = self.build_root / f".test_stage4_preflight_{os.getpid()}_{id(self)}"
        if self.test_root.exists():
            shutil.rmtree(self.test_root)
        self.test_root.mkdir(parents=True, exist_ok=True)
        self.addCleanup(self._cleanup_test_root)

    def _cleanup_test_root(self) -> None:
        if self.test_root.exists():
            shutil.rmtree(self.test_root, ignore_errors=True)

    def _create_mock_repo(self) -> Path:
        mock_repo = self.test_root / "mock_repo"
        ini_dir = mock_repo / "config" / "training"
        scripts_dir = mock_repo / "scripts"
        ini_dir.mkdir(parents=True, exist_ok=True)
        scripts_dir.mkdir(parents=True, exist_ok=True)
        for name in preflight.REQUIRED_PHASE_INIS:
            (ini_dir / name).write_text(
                "# SPDX-License-Identifier: MIT\n[training]\nphase_id = ok\n",
                encoding="ascii",
            )
        for rel in preflight.DEFAULT_REQUIRED_TOOLS:
            target = mock_repo / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("#!/bin/sh\nexit 0\n", encoding="ascii")
        return mock_repo

    def test_clean_repo_dry_run_passes_and_writes_0644_under_strict_umask(self) -> None:
        mock_repo = self._create_mock_repo()
        out_dir = mock_repo / "build" / "out_clean"
        old_umask = os.umask(0o077)
        try:
            rc = preflight.main(
                ["--repo-root", str(mock_repo), "--out-dir", str(out_dir), "--dry-run"],
                probes=make_good_probes(),
            )
        finally:
            os.umask(old_umask)
        self.assertEqual(rc, preflight.EXIT_OK)

        json_path = out_dir / "stage4_preflight.json"
        md_path = out_dir / "stage4_preflight.md"
        sha_path = out_dir / "SHA256SUMS.txt"

        for artifact in (json_path, md_path, sha_path):
            self.assertTrue(artifact.is_file(), f"missing artifact: {artifact}")
            mode = stat.S_IMODE(artifact.stat().st_mode)
            self.assertEqual(mode, 0o644, f"expected 0644 for {artifact}, got {oct(mode)}")

        payload = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["verdict"], "PASS")
        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["failed_checks"], [])

        sha_lines = sha_path.read_text(encoding="ascii").strip().splitlines()
        self.assertEqual(len(sha_lines), 2)
        self.assertIn(f"{preflight.sha256_file(json_path)}  stage4_preflight.json", sha_lines)
        self.assertIn(f"{preflight.sha256_file(md_path)}  stage4_preflight.md", sha_lines)

    def test_ini_rejects_banned_token_non_ascii_missing_and_symlink(self) -> None:
        mock_repo = self._create_mock_repo()
        bad_tok_a = "zip" + "former"
        bad_tok_b = "shadow_" + "asr"
        ini3a = mock_repo / "config" / "training" / "phase3a_ei_settle.ini"
        ini3a.write_text(f"[training]\nbackend = {bad_tok_b}\n", encoding="ascii")

        ini4 = mock_repo / "config" / "training" / "phase4_crossmodal_sts_atl.ini"
        ini4.write_text(f"[training]\nbackend = {bad_tok_a}\n", encoding="ascii")

        ini5 = mock_repo / "config" / "training" / "phase5_pbwm_attention.ini"
        ini5.write_bytes(b"[training]\nnote = \xd0\x90\n")

        ini6 = mock_repo / "config" / "training" / "phase6_voice_dialogue_curiosity.ini"
        ini6_real = mock_repo / "config" / "training" / "real_target.txt"
        ini6_real.write_text("[training]\nphase_id = 6\n", encoding="ascii")
        ini6.unlink()
        ini6.symlink_to(ini6_real)

        ini7 = mock_repo / "config" / "training" / "phase7_sleep_retention.ini"
        ini7.unlink()

        out_dir = mock_repo / "build" / "out_bad_ini"
        rc, payload = preflight.run_preflight(
            repo_root=mock_repo,
            out_dir=out_dir,
            probes=make_good_probes(),
            dry_run=True,
        )
        self.assertEqual(rc, preflight.EXIT_PREFLIGHT_FAIL)
        failed = set(payload["failed_checks"])
        self.assertIn("ini:phase3a_ei_settle.ini", failed)
        self.assertIn("ini:phase4_crossmodal_sts_atl.ini", failed)
        self.assertIn("ini:phase5_pbwm_attention.ini", failed)
        self.assertIn("ini:phase6_voice_dialogue_curiosity.ini", failed)
        self.assertIn("ini:phase7_sleep_retention.ini", failed)

    def test_manifest_spec_and_sha256sums_pass_tamper_uncovered_and_duplicates(self) -> None:
        mock_repo = self._create_mock_repo()
        tool_a = mock_repo / "scripts" / "soak_24h_guard.py"
        tool_b = mock_repo / "scripts" / "board_test_guard.sh"
        sha_a = preflight.sha256_file(tool_a)
        sha_b = preflight.sha256_file(tool_b)

        sha_file = mock_repo / "SHA256SUMS.txt"
        sha_file.write_text(
            f"{sha_a}  scripts/soak_24h_guard.py\n{sha_b}  scripts/board_test_guard.sh\n",
            encoding="ascii",
        )
        spec_file = mock_repo / "manifest_spec.json"
        spec_file.write_text(
            json.dumps(
                {
                    "paths": ["scripts/soak_24h_guard.py", "scripts/board_test_guard.sh"],
                    "sha256sums": "SHA256SUMS.txt",
                },
                allow_nan=False,
            ),
            encoding="ascii",
        )

        rc_ok, payload_ok = preflight.run_preflight(
            repo_root=mock_repo,
            out_dir=mock_repo / "build" / "out_manifest_ok",
            manifest_spec_path=spec_file,
            probes=make_good_probes(),
            dry_run=True,
        )
        self.assertEqual(rc_ok, preflight.EXIT_OK)
        self.assertEqual(payload_ok["verdict"], "PASS")

        # Normalized duplicate entry in SHA256SUMS -> must fail closed
        sha_file.write_text(
            f"{sha_a}  scripts/soak_24h_guard.py\n"
            f"{sha_a}  ././scripts/soak_24h_guard.py\n"
            f"{sha_b}  scripts/board_test_guard.sh\n",
            encoding="ascii",
        )
        rc_dup, payload_dup = preflight.run_preflight(
            repo_root=mock_repo,
            out_dir=mock_repo / "build" / "out_manifest_dup",
            manifest_spec_path=spec_file,
            probes=make_good_probes(),
            dry_run=True,
        )
        self.assertEqual(rc_dup, preflight.EXIT_PREFLIGHT_FAIL)
        self.assertIn("sha256sums_parse", payload_dup["failed_checks"])

        # Restore SHA256SUMS, tamper with tool_b -> must fail closed on sha256 check
        sha_file.write_text(
            f"{sha_a}  scripts/soak_24h_guard.py\n{sha_b}  scripts/board_test_guard.sh\n",
            encoding="ascii",
        )
        tool_b.write_text("#!/bin/sh\necho tampered\n", encoding="ascii")
        rc_bad, payload_bad = preflight.run_preflight(
            repo_root=mock_repo,
            out_dir=mock_repo / "build" / "out_manifest_tamper",
            manifest_spec_path=spec_file,
            probes=make_good_probes(),
            dry_run=True,
        )
        self.assertEqual(rc_bad, preflight.EXIT_PREFLIGHT_FAIL)
        self.assertIn("sha256:scripts/board_test_guard.sh", payload_bad["failed_checks"])

        # Uncovered required path in SHA256SUMS -> must fail closed
        sha_file.write_text(f"{sha_a}  scripts/soak_24h_guard.py\n", encoding="ascii")
        rc_uncov, payload_uncov = preflight.run_preflight(
            repo_root=mock_repo,
            out_dir=mock_repo / "build" / "out_manifest_uncov",
            manifest_spec_path=spec_file,
            probes=make_good_probes(),
            dry_run=True,
        )
        self.assertEqual(rc_uncov, preflight.EXIT_PREFLIGHT_FAIL)
        self.assertIn("sha256_cover:scripts/board_test_guard.sh", payload_uncov["failed_checks"])

    def test_host_invariants_and_boundary_edge_cases_fail_closed(self) -> None:
        mock_repo = self._create_mock_repo()
        base = make_good_probes()

        bad_cases = [
            # Exact KiB boundary: 2935812 KiB = 2867.0039 MiB (rounds to 2867.00, must FAIL)
            (
                "host_ram_used",
                preflight.HostProbes(
                    read_meminfo=lambda: (
                        "MemTotal: 3935812 kB\nMemAvailable: 1000000 kB\nCmaFree: 204800 kB\n"
                    ),
                    read_swap_max=base.read_swap_max,
                    read_nvme_free_gib=base.read_nvme_free_gib,
                    read_rtc_utc=base.read_rtc_utc,
                    read_voice_unit_text=base.read_voice_unit_text,
                    list_active_processes=base.list_active_processes,
                ),
            ),
            # Exact KiB boundary: 614396 KiB = 599.996 MiB (rounds to 600.00, must FAIL)
            (
                "host_mem_available",
                preflight.HostProbes(
                    read_meminfo=lambda: (
                        "MemTotal: 2048000 kB\nMemAvailable: 614396 kB\nCmaFree: 204800 kB\n"
                    ),
                    read_swap_max=base.read_swap_max,
                    read_nvme_free_gib=base.read_nvme_free_gib,
                    read_rtc_utc=base.read_rtc_utc,
                    read_voice_unit_text=base.read_voice_unit_text,
                    list_active_processes=base.list_active_processes,
                ),
            ),
            # Exact KiB boundary: 153596 KiB = 149.996 MiB (rounds to 150.00, must FAIL)
            (
                "host_cma_free",
                preflight.HostProbes(
                    read_meminfo=lambda: (
                        "MemTotal: 3984384 kB\nMemAvailable: 1600000 kB\nCmaFree: 153596 kB\n"
                    ),
                    read_swap_max=base.read_swap_max,
                    read_nvme_free_gib=base.read_nvme_free_gib,
                    read_rtc_utc=base.read_rtc_utc,
                    read_voice_unit_text=base.read_voice_unit_text,
                    list_active_processes=base.list_active_processes,
                ),
            ),
            # Python bool False == 0 must FAIL
            (
                "host_memory_swap_max",
                preflight.HostProbes(
                    read_meminfo=base.read_meminfo,
                    read_swap_max=lambda: False,  # type: ignore[return-value]
                    read_nvme_free_gib=base.read_nvme_free_gib,
                    read_rtc_utc=base.read_rtc_utc,
                    read_voice_unit_text=base.read_voice_unit_text,
                    list_active_processes=base.list_active_processes,
                ),
            ),
            # NaN NVMe free must FAIL cleanly (EXIT_PREFLIGHT_FAIL, no JSON crash)
            (
                "host_nvme_free",
                preflight.HostProbes(
                    read_meminfo=base.read_meminfo,
                    read_swap_max=base.read_swap_max,
                    read_nvme_free_gib=lambda _p: float("nan"),
                    read_rtc_utc=base.read_rtc_utc,
                    read_voice_unit_text=base.read_voice_unit_text,
                    list_active_processes=base.list_active_processes,
                ),
            ),
            # Naive datetime RTC must FAIL
            (
                "host_rtc",
                preflight.HostProbes(
                    read_meminfo=base.read_meminfo,
                    read_swap_max=base.read_swap_max,
                    read_nvme_free_gib=base.read_nvme_free_gib,
                    read_rtc_utc=lambda: datetime(2026, 12, 29, 0, 15, 0),
                    read_voice_unit_text=base.read_voice_unit_text,
                    list_active_processes=base.list_active_processes,
                ),
            ),
            (
                "host_voice_no_curiosity",
                preflight.HostProbes(
                    read_meminfo=base.read_meminfo,
                    read_swap_max=base.read_swap_max,
                    read_nvme_free_gib=base.read_nvme_free_gib,
                    read_rtc_utc=base.read_rtc_utc,
                    read_voice_unit_text=lambda: "ExecStart=/usr/bin/light-ai-voice --enable-curiosity\n",
                    list_active_processes=base.list_active_processes,
                ),
            ),
            (
                "host_no_active_build",
                preflight.HostProbes(
                    read_meminfo=base.read_meminfo,
                    read_swap_max=base.read_swap_max,
                    read_nvme_free_gib=base.read_nvme_free_gib,
                    read_rtc_utc=base.read_rtc_utc,
                    read_voice_unit_text=base.read_voice_unit_text,
                    list_active_processes=lambda: ["/usr/bin/clang-tidy-23 src/main.cpp"],
                ),
            ),
        ]

        for idx, (expected_fail, probe_set) in enumerate(bad_cases):
            out_dir = mock_repo / "build" / f"out_inv_{idx}"
            rc, payload = preflight.run_preflight(
                repo_root=mock_repo,
                out_dir=out_dir,
                probes=probe_set,
                dry_run=True,
            )
            self.assertEqual(rc, preflight.EXIT_PREFLIGHT_FAIL, f"expected fail for {expected_fail}")
            self.assertIn(expected_fail, payload["failed_checks"])
            self.assertTrue((out_dir / "stage4_preflight.json").is_file())

    def test_out_dir_and_allowed_root_forbid_tmp_home_traversal_and_symlinks(self) -> None:
        mock_repo = self._create_mock_repo()

        # 1. /tmp must be rejected even with --allowed-root /tmp
        rc_tmp = preflight.main(
            [
                "--repo-root",
                str(mock_repo),
                "--allowed-root",
                "/tmp",
                "--out-dir",
                "/tmp/stage4_bad",
                "--dry-run",
            ],
            probes=make_good_probes(),
        )
        self.assertEqual(rc_tmp, preflight.EXIT_USAGE_ERROR)

        # 2. $HOME must be rejected
        home_str = str(Path.home())
        rc_home = preflight.main(
            ["--repo-root", str(mock_repo), "--out-dir", home_str, "--dry-run"],
            probes=make_good_probes(),
        )
        self.assertEqual(rc_home, preflight.EXIT_USAGE_ERROR)

        # 3. Traversal '..' must be rejected
        rc_trav = preflight.main(
            [
                "--repo-root",
                str(mock_repo),
                "--out-dir",
                str(mock_repo / "build" / ".." / "outside"),
                "--dry-run",
            ],
            probes=make_good_probes(),
        )
        self.assertEqual(rc_trav, preflight.EXIT_USAGE_ERROR)

        # 4. Symlinked default build/ directory must be rejected
        sym_repo = self.test_root / "sym_build_repo"
        sym_repo.mkdir(parents=True, exist_ok=True)
        real_outside = self.test_root / "real_outside"
        real_outside.mkdir(parents=True, exist_ok=True)
        (sym_repo / "build").symlink_to(real_outside)
        rc_sym_build = preflight.main(
            ["--repo-root", str(sym_repo), "--out-dir", str(sym_repo / "build" / "sub"), "--dry-run"],
            probes=make_good_probes(),
        )
        self.assertEqual(rc_sym_build, preflight.EXIT_USAGE_ERROR)

        # 5. Symlinked --out-dir inside build/ must be rejected
        real_target = mock_repo / "build" / "real_dir"
        real_target.mkdir(parents=True, exist_ok=True)
        sym_dir = mock_repo / "build" / "sym_out"
        sym_dir.symlink_to(real_target)
        rc_sym = preflight.main(
            ["--repo-root", str(mock_repo), "--out-dir", str(sym_dir), "--dry-run"],
            probes=make_good_probes(),
        )
        self.assertEqual(rc_sym, preflight.EXIT_USAGE_ERROR)

    def test_non_dry_run_fails_closed_when_voice_unit_missing(self) -> None:
        mock_repo = self._create_mock_repo()
        base = make_good_probes()
        no_voice = preflight.HostProbes(
            read_meminfo=base.read_meminfo,
            read_swap_max=base.read_swap_max,
            read_nvme_free_gib=base.read_nvme_free_gib,
            read_rtc_utc=base.read_rtc_utc,
            read_voice_unit_text=lambda: "",
            list_active_processes=base.list_active_processes,
        )
        rc, payload = preflight.run_preflight(
            repo_root=mock_repo,
            out_dir=mock_repo / "build" / "out_no_voice",
            probes=no_voice,
            dry_run=False,
        )
        self.assertEqual(rc, preflight.EXIT_PREFLIGHT_FAIL)
        self.assertIn("host_voice_no_curiosity", payload["failed_checks"])


    def test_b1_curiosity_regex_rejects_fractional_and_disable_zero(self) -> None:
        self.assertTrue(preflight._voice_unit_has_curiosity("ExecStart=/usr/bin/light-ai-voice --curiosity=0.5\n"))
        self.assertTrue(preflight._voice_unit_has_curiosity("Environment=CURIOSITY=0.1\n"))
        self.assertTrue(preflight._voice_unit_has_curiosity("Environment=DISABLE_CURIOSITY=0\n"))
        self.assertFalse(preflight._voice_unit_has_curiosity("ExecStart=/usr/bin/light-ai-voice --no-curiosity\n"))
        self.assertFalse(preflight._voice_unit_has_curiosity("Environment=CURIOSITY=0\n"))

    def test_b2_manifest_spec_bad_sha256sums_rejected(self) -> None:
        mock_repo = self._create_mock_repo()
        spec = mock_repo / "bad_spec.json"
        spec.write_text(json.dumps({"paths": ["scripts/build.sh"], "sha256sums": ["SHA256SUMS.txt"]}), encoding="utf-8")
        res = preflight.check_manifest_and_tools(mock_repo, spec, None)
        self.assertTrue(any(r.name == "manifest_spec" and not r.passed for r in res))

    def test_fix2_curiosity_double_negation_and_cross_compiler_and_repo_root(self) -> None:
        for bad_unit in (
            "ExecStart=/usr/bin/light-ai-voice --disable-curiosity=0",
            "ExecStart=/usr/bin/light-ai-voice --disable-curiosity=false",
            "ExecStart=/usr/bin/light-ai-voice --no-curiosity=0",
            "ExecStart=/usr/bin/light-ai-voice --curiosity=0,1",
        ):
            self.assertTrue(preflight._voice_unit_has_curiosity(bad_unit), msg=bad_unit)
        self.assertFalse(preflight._voice_unit_has_curiosity("ExecStart=/usr/bin/light-ai-voice --disable-curiosity"))
        self.assertFalse(preflight._voice_unit_has_curiosity("ExecStart=/usr/bin/light-ai-voice --curiosity=false"))
        self.assertTrue(preflight._is_banned_build_process("aarch64-linux-gnu-g++-13 -O2 foo.cpp"))
        self.assertTrue(preflight._is_banned_build_process("aarch64-linux-gnu-gcc-12 -c a.c"))
        self.assertEqual(preflight.main(["--repo-root", "", "--out-dir", str(self.test_root / "o")]), preflight.EXIT_USAGE_ERROR)

    def test_b3_allowed_root_rejects_fs_root_and_var(self) -> None:
        with self.assertRaises(ValueError):
            preflight.validate_allowed_root("/", self.repo_root)
        with self.assertRaises(ValueError):
            preflight.validate_allowed_root("/var", self.repo_root)

    def test_nb1_nb2_shell_chain_and_multiline_markdown_sanitized(self) -> None:
        self.assertTrue(preflight._is_banned_build_process('bash -c "ninja;echo ok"'))
        self.assertTrue(preflight._is_banned_build_process("aarch64-linux-gnu-g++ -c a.cpp"))
        md = preflight.render_markdown_report(
            {
                "schema_version": "1",
                "verdict": "FAIL",
                "dry_run": False,
                "generated_utc": "2026-12-29T00:00:00Z",
                "passed_checks": 0,
                "total_checks": 1,
                "checks": [{"name": "ini:phase4_\u00fc.ini", "passed": False, "detail": "line1\nline2|pipe"}],
            }
        )
        self.assertTrue(md.isascii())
        self.assertIn("line1 line2/pipe", md)

if __name__ == "__main__":
    unittest.main()
