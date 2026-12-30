#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for scripts/run_day0_t3_burnin.py."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bio_burnin_and_ablation_runner as burnin_eval  # noqa: E402
import run_day0_t3_burnin as t3  # noqa: E402


class TestRunDay0T3Burnin(unittest.TestCase):
    @classmethod
    def tearDownClass(cls) -> None:
        base = Path.cwd() / "artifacts" / "test_t3_tmp"
        if base.exists():
            try:
                base.rmdir()
            except OSError:
                pass

    def _make_non_tmp_dir(self) -> Path:
        base = Path.cwd() / "artifacts" / "test_t3_tmp"
        base.mkdir(parents=True, exist_ok=True)
        d = Path(tempfile.mkdtemp(dir=str(base)))
        self.addCleanup(lambda: self._rm_tree(d))
        return d

    @staticmethod
    def _rm_tree(path: Path) -> None:
        if not path.exists():
            return
        for root, dirs, files in os.walk(path, topdown=False):
            for f in files:
                (Path(root) / f).unlink(missing_ok=True)
            for d in dirs:
                (Path(root) / d).rmdir()
        path.rmdir()

    def test_pure_sysfs_and_dmesg_parsers(self) -> None:
        work = self._make_non_tmp_dir()
        proc_dir = work / "proc"
        proc_dir.mkdir()
        (proc_dir / "vmstat").write_text("pgfault 100\npgmajfault 42\n", encoding="utf-8")
        (proc_dir / "meminfo").write_text(
            "MemTotal: 4000000 kB\nMemAvailable: 2000000 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
            encoding="utf-8",
        )
        self.assertEqual(t3.read_pgmajfault(proc_dir), 42)
        used_mib, swap_mib = t3.read_meminfo_used_and_swap_mib(proc_dir)
        self.assertAlmostEqual(used_mib, 2000000 / 1024.0, places=3)
        self.assertEqual(swap_mib, 0.0)

        blk = work / "block"
        (blk / "nvme0n1").mkdir(parents=True)
        (blk / "nvme0n1" / "stat").write_text("1 2 3 4 5 6 8192 8 9 10 11\n", encoding="utf-8")
        (blk / "mmcblk0").mkdir(parents=True)
        (blk / "mmcblk0" / "dev").write_text("179:0\n", encoding="utf-8")
        self.assertEqual(t3.read_block_sectors_written(blk, "nvme0n1"), 8192)
        self.assertEqual(t3.read_block_major(blk, "mmcblk0"), 179)
        with self.assertRaises(RuntimeError):
            t3.read_block_sectors_written(blk, "mmcblk0")

        therm = work / "thermal"
        (therm / "thermal_zone0").mkdir(parents=True)
        (therm / "thermal_zone0" / "temp").write_text("48500\n", encoding="utf-8")
        (therm / "cooling_device0").mkdir(parents=True)
        (therm / "cooling_device0" / "cur_state").write_text("1\n", encoding="utf-8")
        temp_c, throt = t3.read_thermal_and_throttle(therm)
        self.assertAlmostEqual(temp_c, 48.5)
        self.assertEqual(throt, 1)

        oops, oom = t3.scan_dmesg_counts("ok\nInternal error: Oops\nOut of memory: Killed process 123\n")
        self.assertEqual(oops, 1)
        self.assertEqual(oom, 1)

    def test_sysfs_and_dmesg_fail_closed(self) -> None:
        work = self._make_non_tmp_dir()
        empty_dir = work / "empty"
        empty_dir.mkdir()
        with self.assertRaises(RuntimeError):
            t3.read_meminfo_used_and_swap_mib(empty_dir)
        with self.assertRaises(RuntimeError):
            t3.read_pgmajfault(empty_dir)
        with self.assertRaises(RuntimeError):
            t3.read_thermal_and_throttle(work / "no_thermal")
        with self.assertRaises(RuntimeError):
            t3.read_block_major(empty_dir, "mmcblk0")

        zero_therm = work / "zero_therm"
        (zero_therm / "thermal_zone0").mkdir(parents=True)
        (zero_therm / "thermal_zone0" / "temp").write_text("0\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            t3.read_thermal_and_throttle(zero_therm)

        bad_proc = work / "bad_proc"
        bad_proc.mkdir()
        (bad_proc / "meminfo").write_text("MemTotal: 0 kB\nMemAvailable: 0 kB\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            t3.read_meminfo_used_and_swap_mib(bad_proc)

        fail_proc = subprocess.CompletedProcess(args=["dmesg"], returncode=1, stdout="", stderr="EPERM")
        with mock.patch.object(t3.subprocess, "run", return_value=fail_proc):
            with self.assertRaises(RuntimeError):
                t3.default_read_dmesg()

    def test_cgroup_linux510_fallback_and_multi_unit_aggregation(self) -> None:
        work = self._make_non_tmp_dir()
        cg1 = work / "cg1"
        cg2 = work / "cg2"
        cg1.mkdir()
        cg2.mkdir()
        (cg1 / "memory.current").write_text(str(512 * 1024 * 1024), encoding="utf-8")
        (cg1 / "memory.swap.current").write_text("0\n", encoding="utf-8")
        (cg1 / "memory.events").write_text("oom 0\noom_kill 0\n", encoding="utf-8")
        (cg2 / "memory.current").write_text(str(256 * 1024 * 1024), encoding="utf-8")
        (cg2 / "memory.swap.current").write_text("0\n", encoding="utf-8")
        (cg2 / "memory.events").write_text("oom 0\noom_kill 1\n", encoding="utf-8")

        res = t3.read_cgroup_mem(cg1, require_swap=True)
        self.assertEqual(res["source"], "memory.current_fallback")
        self.assertAlmostEqual(res["peak_mib"], 512.0)
        self.assertEqual(res["swap_mib"], 0.0)

        agg = t3.aggregate_cgroups_mem((cg1, cg2, cg1), t3.read_cgroup_mem, require_swap=True)
        self.assertAlmostEqual(agg["peak_mib"], 768.0)
        self.assertEqual(agg["swap_mib"], 0.0)
        self.assertEqual(agg["oom_kill"], 1)

        # Missing memory.swap.current must fail closed when require_swap=True.
        cg_noswap = work / "cg_noswap"
        cg_noswap.mkdir()
        (cg_noswap / "memory.current").write_text("1048576\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            t3.read_cgroup_mem(cg_noswap, require_swap=True)
        with self.assertRaises(RuntimeError):
            t3.aggregate_cgroups_mem((cg_noswap,), t3.read_cgroup_mem, require_swap=True)

    def test_live_systemd_ignores_host_zram_and_flags_emmc_writable_fd(self) -> None:
        work = self._make_non_tmp_dir()
        # Verify host zram (3.8 MiB) + host eMMC writes (64 KiB) do NOT fail live-systemd when cgroup swap=0 and FDs=clean.
        sensors = t3.make_dry_run_sensors()
        sensors.read_meminfo = lambda: (1820.0, 3.8)
        sec_calls = [0]

        def _sec(dev: str) -> int:
            sec_calls[0] += 1
            if dev == "mmcblk0":
                return 100 if sec_calls[0] <= 2 else 228
            return 1000

        sensors.read_sectors_written = _sec
        payload = t3.collect_t3_burnin(
            mode="live-systemd",
            phase_durations_s=(1.0, 1.0, 1.0, 1.0, 1.0),
            poll_interval_s=1.0,
            cgroup_dir=None,
            telemetry_url=t3.DEFAULT_TELEMETRY_URL,
            telemetry_token="",
            units=t3.DEFAULT_UNITS,
            nvme_dev="nvme0n1",
            emmc_dev="mmcblk0",
            emmc_audit_mode="auto",
            vocos_bin="/opt/light_ai/bin/vocos_npu_smoke",
            vocos_model=None,
            vocos_frames=10,
            vocos_cycles=1,
            bion_inspect_bin="/opt/light_ai/bin/bion_inspect",
            bion_path=None,
            schema_hash="",
            distil_p95_ms=35.1,
            vocos_p95_ms=3.01,
            work_dir=work,
            sensors=sensors,
        )
        verdict = burnin_eval.evaluate_burnin_1h(payload)
        self.assertTrue(verdict["gate_pass"])
        self.assertEqual(payload["provenance"]["emmc_audit_mode"], "cgroup-fd")
        self.assertAlmostEqual(payload["provenance"]["host_swap_mib_diag"], 3.8)
        self.assertEqual(payload["provenance"]["host_emmc_writes_bytes_diag"], 128 * 512)
        self.assertEqual(payload["totals"]["emmc_writes_bytes"], 0)

        # Writable FD on eMMC major must fail gates.nvme.
        sensors_bad = t3.make_dry_run_sensors()
        sensors_bad.scan_emmc_fds = lambda _cgs, _maj: [
            {"pid": 42, "fd": "7", "target": "/var/backups/light_ai/bion/x.bion", "dev_major": 179, "dev_minor": 6}
        ]
        payload_bad = t3.collect_t3_burnin(
            mode="live-systemd",
            phase_durations_s=(1.0, 1.0, 1.0, 1.0, 1.0),
            poll_interval_s=1.0,
            cgroup_dir=None,
            telemetry_url=t3.DEFAULT_TELEMETRY_URL,
            telemetry_token="",
            units=t3.DEFAULT_UNITS,
            nvme_dev="nvme0n1",
            emmc_dev="mmcblk0",
            emmc_audit_mode="cgroup-fd",
            vocos_bin="/opt/light_ai/bin/vocos_npu_smoke",
            vocos_model=None,
            vocos_frames=10,
            vocos_cycles=1,
            bion_inspect_bin="/opt/light_ai/bin/bion_inspect",
            bion_path=None,
            schema_hash="",
            distil_p95_ms=35.1,
            vocos_p95_ms=3.01,
            work_dir=work,
            sensors=sensors_bad,
        )
        verdict_bad = burnin_eval.evaluate_burnin_1h(payload_bad)
        self.assertFalse(verdict_bad["gate_pass"])
        self.assertFalse(verdict_bad["gates"]["nvme"])
        self.assertEqual(payload_bad["totals"]["emmc_writes_bytes"], 1)

    def test_emmc_path_and_fd_scanner_fail_closed(self) -> None:
        work = self._make_non_tmp_dir()
        st = os.stat(work)
        work_major = os.major(st.st_dev)
        with self.assertRaises(RuntimeError):
            t3.verify_paths_not_on_device_major((work,), work_major, required_paths=(work,))
        with self.assertRaises(RuntimeError):
            t3.verify_paths_not_on_device_major((work / "missing",), work_major, required_paths=(work / "missing",))

        # Synthetic /proc/<pid>/fd + fdinfo test.
        cg = work / "cg_proc"
        cg.mkdir()
        (cg / "cgroup.procs").write_text("9999\n", encoding="utf-8")
        proc = work / "proc"
        (proc / "9999" / "fd").mkdir(parents=True)
        (proc / "9999" / "fdinfo").mkdir(parents=True)
        target_f = work / "emmc_file.bin"
        target_f.write_text("x", encoding="utf-8")
        (proc / "9999" / "fd" / "3").symlink_to(target_f)
        (proc / "9999" / "fdinfo" / "3").write_text("pos:\t0\nflags:\t0100001\n", encoding="utf-8")
        (proc / "9999" / "fd" / "4").symlink_to(target_f)
        (proc / "9999" / "fdinfo" / "4").write_text("pos:\t0\nflags:\t0100000\n", encoding="utf-8")
        hits = t3.scan_cgroup_writable_fds_on_major((cg,), work_major, proc_root=proc)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["fd"], "3")
        self.assertNotIn(Path("/var/backups/light_ai/bion"), t3.DEFAULT_PERSISTENT_PATHS)

        # Fail closed on malformed flags: line in fdinfo.
        (proc / "9999" / "fdinfo" / "3").write_text("pos:\t0\nflags:\tNOTOCTAL\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            t3.scan_cgroup_writable_fds_on_major((cg,), work_major, proc_root=proc)

        # Fail closed on missing fdinfo directory while PID exists.
        proc_no_info = work / "proc_no_info"
        (proc_no_info / "9999" / "fd").mkdir(parents=True)
        (proc_no_info / "9999" / "fd" / "3").symlink_to(target_f)
        with self.assertRaises(RuntimeError):
            t3.scan_cgroup_writable_fds_on_major((cg,), work_major, proc_root=proc_no_info)

        # Dangling symlink and symlink to forbidden major both fail closed.
        dangling = work / "dangling_link"
        dangling.symlink_to(work / "nonexistent_target")
        with self.assertRaises(RuntimeError):
            t3.verify_paths_not_on_device_major((dangling,), work_major, required_paths=())
        good_link = work / "good_link"
        good_link.symlink_to(target_f)
        with self.assertRaises(RuntimeError):
            t3.verify_paths_not_on_device_major((good_link,), work_major, required_paths=())

        # read_block_major rejects traversal and 0:0.
        with self.assertRaises(ValueError):
            t3.read_block_major(work, "../etc")
        zero_blk = work / "zero_blk"
        (zero_blk / "baddev").mkdir(parents=True)
        (zero_blk / "baddev" / "dev").write_text("0:0\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            t3.read_block_major(zero_blk, "baddev")

        # default_resolve_unit_cgroup rejects root "/" and non-zero rc.
        root_res = subprocess.CompletedProcess(args=["systemctl"], returncode=0, stdout="/\n", stderr="")
        with mock.patch.object(t3.subprocess, "run", return_value=root_res):
            with self.assertRaises(RuntimeError):
                t3.default_resolve_unit_cgroup("light_ai.service")

        # aggregate_cgroups_mem with require_swap=False preserves swap_mib=None (never silently 0.0).
        cg_ns = work / "cg_ns_opt"
        cg_ns.mkdir()
        (cg_ns / "memory.current").write_text("1048576\n", encoding="utf-8")
        agg_opt = t3.aggregate_cgroups_mem((cg_ns,), t3.read_cgroup_mem, require_swap=False)
        self.assertIsNone(agg_opt["swap_mib"])

    def test_vocos_report_parser_and_dry_run_end_to_end(self) -> None:
        work = self._make_non_tmp_dir()
        rep = work / "vocos.json"
        rep.write_text(
            json.dumps(
                {
                    "verdict": "PASS",
                    "latency_ms": {"npu_istft": {"p95_ms": 2.88, "p99_ms": 3.01}},
                    "error_count": 0,
                    "non_finite_samples": 0,
                }
            ),
            encoding="utf-8",
        )
        parsed = t3.parse_vocos_smoke_report(rep)
        self.assertEqual(parsed["verdict"], "PASS")
        self.assertAlmostEqual(parsed["p95_ms"], 2.88)

        rep_bool = work / "vocos_bool.json"
        rep_bool.write_text(
            json.dumps({"verdict": "PASS", "latency_ms": {"npu_istft": {"p95_ms": True}}}),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            t3.parse_vocos_smoke_report(rep_bool)

        stale_rep = work / "stale_vocos.json"
        stale_rep.write_text(rep.read_text(encoding="utf-8"), encoding="utf-8")
        fail_run = subprocess.CompletedProcess(args=["vocos"], returncode=2, stdout="", stderr="boom")
        with mock.patch.object(t3.subprocess, "run", return_value=fail_run):
            with self.assertRaises(RuntimeError):
                t3.default_run_vocos_smoke("/opt/light_ai/bin/vocos_npu_smoke", work / "m.rknn", stale_rep, 10, 1)
        self.assertFalse(stale_rep.exists())

        out_in = work / "burnin_in.json"
        out_v = work / "burnin_verdict.json"
        rc = t3.main(
            [
                "--mode",
                "live-systemd",
                "--output",
                str(out_in),
                "--verdict-output",
                str(out_v),
                "--phase-durations",
                "1,1,1,1,1",
                "--poll-interval-sec",
                "1",
                "--dry-run",
            ]
        )
        self.assertEqual(rc, t3.EXIT_OK)
        self.assertEqual(stat.S_IMODE(out_in.stat().st_mode), 0o644)
        self.assertEqual(stat.S_IMODE(out_v.stat().st_mode), 0o644)
        verdict = json.loads(out_v.read_text(encoding="utf-8"))
        self.assertEqual(verdict["verdict"], "GO")
        self.assertTrue(verdict["gate_pass"])
        direct = burnin_eval.evaluate_burnin_1h(json.loads(out_in.read_text(encoding="utf-8")))
        self.assertEqual(direct["verdict"], "GO")

    def test_adversarial_cli_and_telemetry_validation(self) -> None:
        work = self._make_non_tmp_dir()
        for bad_args in (
            ["--mode", "standalone-probes", "--output", str(work / "a.json"), "--vocos-frames", "0", "--dry-run"],
            ["--mode", "standalone-probes", "--output", str(work / "b.json"), "--vocos-cycles", "-1", "--dry-run"],
            ["--mode", "live-systemd", "--output", str(work / "c.json"), "--distil-p95-ms", "NaN", "--dry-run"],
            ["--mode", "live-systemd", "--output", str(work / "d.json"), "--vocos-p95-ms", "-0.1", "--dry-run"],
        ):
            rc = t3.main(bad_args)
            self.assertEqual(rc, t3.EXIT_INTERNAL_ERROR)

        http_503 = urllib.error.HTTPError(t3.DEFAULT_TELEMETRY_URL, 503, "Service Unavailable", {}, None)
        with mock.patch.object(t3.urllib.request, "urlopen", side_effect=http_503):
            with self.assertRaises(RuntimeError):
                t3.fetch_telemetry_snapshot(t3.DEFAULT_TELEMETRY_URL)

        with self.assertRaises(ValueError):
            t3.loads_strict_json('{"perf": {"rt_p99_jitter_ms": NaN}}')

        with self.assertRaises(ValueError):
            t3._extract_snapshot_metrics({})
        with self.assertRaises(ValueError):
            t3._extract_snapshot_metrics(
                {
                    "perf": {"rt_p99_jitter_ms": True},
                    "training": {"ion_drift_max": 0.0, "nonfinite_mask": 0},
                    "temps_c": {"soc": 45.0},
                }
            )

    def test_refuses_tmp_and_symlink_and_core2_conflict(self) -> None:
        with self.assertRaises(ValueError):
            t3.validate_no_tmp_and_no_symlink(Path("/tmp/bad.json"), "--output")

        work = self._make_non_tmp_dir()
        real_f = work / "real.json"
        real_f.write_text("{}", encoding="utf-8")
        link_f = work / "link.json"
        link_f.symlink_to(real_f)
        with self.assertRaises(ValueError):
            t3.validate_no_tmp_and_no_symlink(link_f, "--output")

        s_bridge = t3.make_dry_run_sensors()
        s_bridge.unit_state = lambda u: "activating"
        with self.assertRaises(RuntimeError):
            t3.collect_t3_burnin(
                mode="live-systemd",
                phase_durations_s=(1.0, 1.0, 1.0, 1.0, 1.0),
                poll_interval_s=1.0,
                cgroup_dir=None,
                telemetry_url=t3.DEFAULT_TELEMETRY_URL,
                telemetry_token="",
                units=t3.DEFAULT_UNITS,
                nvme_dev="nvme0n1",
                emmc_dev="mmcblk0",
                vocos_bin="/opt/light_ai/bin/vocos_npu_smoke",
                vocos_model=None,
                vocos_frames=10,
                vocos_cycles=1,
                bion_inspect_bin="/opt/light_ai/bin/bion_inspect",
                bion_path=None,
                schema_hash="",
                distil_p95_ms=35.0,
                vocos_p95_ms=3.0,
                work_dir=work,
                sensors=s_bridge,
            )

        s_voice = t3.make_dry_run_sensors()
        s_voice.unit_state = lambda u: "active" if u == t3.VOICE_UNIT else "inactive"
        with self.assertRaises(RuntimeError):
            t3.collect_t3_burnin(
                mode="standalone-probes",
                phase_durations_s=(1.0, 1.0, 1.0, 1.0, 1.0),
                poll_interval_s=1.0,
                cgroup_dir=None,
                telemetry_url=t3.DEFAULT_TELEMETRY_URL,
                telemetry_token="",
                units=t3.DEFAULT_UNITS,
                nvme_dev="nvme0n1",
                emmc_dev="mmcblk0",
                vocos_bin="/opt/light_ai/bin/vocos_npu_smoke",
                vocos_model=work / "dummy.rknn",
                vocos_frames=10,
                vocos_cycles=1,
                bion_inspect_bin="/opt/light_ai/bin/bion_inspect",
                bion_path=None,
                schema_hash="",
                distil_p95_ms=35.0,
                vocos_p95_ms=None,
                work_dir=work,
                sensors=s_voice,
            )


    def test_cgroup_pgmajfault_isolation_and_fail_closed(self) -> None:
        work = self._make_non_tmp_dir()
        cg1 = work / "cg1"
        cg2 = work / "cg2"
        cg1.mkdir()
        cg2.mkdir()
        (cg1 / "memory.stat").write_text("anon 1024\npgmajfault 3\npgfault 99\n", encoding="utf-8")
        (cg2 / "memory.stat").write_text("pgmajfault 4\n", encoding="utf-8")

        self.assertEqual(t3.read_cgroup_pgmajfault(cg1), 3)
        self.assertEqual(
            t3.aggregate_cgroups_pgmajfault((cg1, cg2, cg1), t3.read_cgroup_pgmajfault),
            7,
        )

        # Fail-closed on missing file, missing key, malformed, negative, bool, empty.
        cg_missing = work / "cg_missing"
        cg_missing.mkdir()
        with self.assertRaises(RuntimeError):
            t3.read_cgroup_pgmajfault(cg_missing)

        cg_nokey = work / "cg_nokey"
        cg_nokey.mkdir()
        (cg_nokey / "memory.stat").write_text("anon 1024\npgfault 5\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            t3.read_cgroup_pgmajfault(cg_nokey)

        cg_bad = work / "cg_bad"
        cg_bad.mkdir()
        (cg_bad / "memory.stat").write_text("pgmajfault nope\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            t3.read_cgroup_pgmajfault(cg_bad)

        cg_neg = work / "cg_neg"
        cg_neg.mkdir()
        (cg_neg / "memory.stat").write_text("pgmajfault -1\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            t3.read_cgroup_pgmajfault(cg_neg)

        with self.assertRaises(RuntimeError):
            t3.aggregate_cgroups_pgmajfault((), t3.read_cgroup_pgmajfault)
        with self.assertRaises(RuntimeError):
            t3.aggregate_cgroups_pgmajfault((cg1,), lambda _d: True)  # type: ignore[arg-type,return-value]

        # Live-systemd isolates Aurora cgroup pgmajfault from host /proc/vmstat noise.
        host_calls = [0]

        def _noisy_host_pgmajfault() -> int:
            host_calls[0] += 1
            return 100 if host_calls[0] == 1 else 105

        s_ok = t3.make_dry_run_sensors()
        s_ok.read_pgmajfault = _noisy_host_pgmajfault
        s_ok.read_cgroup_pgmajfault = lambda _d: 2
        res_ok = t3.collect_t3_burnin(
            mode="live-systemd",
            phase_durations_s=(1.0, 1.0, 1.0, 1.0, 1.0),
            poll_interval_s=1.0,
            cgroup_dir=None,
            telemetry_url=t3.DEFAULT_TELEMETRY_URL,
            telemetry_token="",
            units=t3.DEFAULT_UNITS,
            nvme_dev="nvme0n1",
            emmc_dev="mmcblk0",
            vocos_bin="/opt/light_ai/bin/vocos_npu_smoke",
            vocos_model=None,
            vocos_frames=10,
            vocos_cycles=1,
            bion_inspect_bin="/opt/light_ai/bin/bion_inspect",
            bion_path=None,
            schema_hash="",
            distil_p95_ms=35.0,
            vocos_p95_ms=3.0,
            work_dir=work,
            sensors=s_ok,
        )
        self.assertEqual(res_ok["provenance"]["pgmajfault_source"], "cgroup_memory_stat")
        self.assertEqual(res_ok["provenance"]["host_pgmajfault_delta_diag"], 5)
        self.assertTrue(all(p["major_page_fault_delta"] == 0 for p in res_ok["phases"].values()))
        verdict_ok = burnin_eval.evaluate_burnin_1h(res_ok)
        self.assertEqual(verdict_ok["verdict"], "GO")
        self.assertTrue(verdict_ok["gates"]["memory"])

        # Real Aurora cgroup pgmajfault increment must fail the memory gate.
        cg_calls = [0]

        def _aurora_pgmajfault(_d: Path) -> int:
            cg_calls[0] += 1
            return 0 if cg_calls[0] <= len(t3.DEFAULT_UNITS) else 1

        s_fail = t3.make_dry_run_sensors()
        s_fail.read_cgroup_pgmajfault = _aurora_pgmajfault
        res_fail = t3.collect_t3_burnin(
            mode="live-systemd",
            phase_durations_s=(1.0, 1.0, 1.0, 1.0, 1.0),
            poll_interval_s=1.0,
            cgroup_dir=None,
            telemetry_url=t3.DEFAULT_TELEMETRY_URL,
            telemetry_token="",
            units=t3.DEFAULT_UNITS,
            nvme_dev="nvme0n1",
            emmc_dev="mmcblk0",
            vocos_bin="/opt/light_ai/bin/vocos_npu_smoke",
            vocos_model=None,
            vocos_frames=10,
            vocos_cycles=1,
            bion_inspect_bin="/opt/light_ai/bin/bion_inspect",
            bion_path=None,
            schema_hash="",
            distil_p95_ms=35.0,
            vocos_p95_ms=3.0,
            work_dir=work,
            sensors=s_fail,
        )
        verdict_fail = burnin_eval.evaluate_burnin_1h(res_fail)
        self.assertFalse(verdict_fail["gates"]["memory"])
        self.assertEqual(verdict_fail["verdict"], "NO_GO")


if __name__ == "__main__":
    unittest.main()
