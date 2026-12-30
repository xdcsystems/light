#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for verify_300k_bion_streaming_proof.py (DI, zero heavy binaries, zero sleep)."""

from __future__ import annotations

import dataclasses
import errno
import importlib.util
import json
import os
import stat
import struct
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path


def _load_mod():
    path = Path(__file__).resolve().parent / "verify_300k_bion_streaming_proof.py"
    spec = importlib.util.spec_from_file_location("verify_300k_bion_streaming_proof", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


M = _load_mod()


def _sig(b: bytes) -> bytes:
    return b + struct.pack("<I", M.crc32c(b))


def _deps(
    swap: str = "0\n", cg_pk: int = 1022033920, hwm: int = 1022033920, ru: int = 1022033920,
    pp: int = M.EXPECTED_SIDECAR_PING_PONG_BYTES, bad_b: bool = False, tmp_f: bool = False, irc: int = 0,
):
    cg, bd, sd = Path("/fake/cg"), Path("/fake/bion"), Path("/fake/sc")
    sb = bytearray(_sig(b"SLOT_B_DATA"))
    if bad_b:
        sb[0] ^= 0xFF
    blobs = {
        bd / "slot_A.bion": _sig(b"SLOT_A_DATA"), bd / "slot_B.bion": bytes(sb),
        sd / "manifest_B.bin": _sig(b"MANIFEST_V1"), sd / "shard_0_g1.bin": _sig(b"SHARD_0"),
    }
    texts = {cg / "memory.swap.max": swap, cg / "memory.peak": f"{cg_pk}\n"}

    def _run(argv, _t):
        if "bion_inspect" in argv[0]:
            return M.CmdResult(irc, "", "")
        out = json.dumps({
            "VmHWM": hwm, "within_1000mib_limit": hwm <= M.MAX_PEAK_RSS_BYTES,
            "fits_1000_mib_limit": hwm <= M.MAX_PEAK_RSS_BYTES, "ping_pong_allocated_bytes": pp,
        })
        return M.CmdResult(0, out, "", ru, hwm)

    def _lst(p: Path):
        mt = 200.0 if p.name == "slot_B.bion" else 100.0
        return os.stat_result((stat.S_IFREG | 0o644, 0, 0, 1, 0, 0, len(blobs[p]), mt, mt, mt))

    def _ldir(p: Path):
        if p == bd:
            return [bd / "slot_A.bion", bd / "slot_B.bion"] + ([bd / "slot_A.bion.tmp"] if tmp_f else [])
        return [sd / "manifest_B.bin", sd / "shard_0_g1.bin"] if p == sd else []

    return M.ProofDeps(
        run_cmd=_run, read_text=lambda p: texts[p], read_bytes=lambda p: blobs[p],
        list_dir=_ldir, lstat=_lst, write_atomic=M.write_atomic_0644, now_utc=lambda: "2026-12-29T15:30:00Z",
    ), cg, bd, sd


def _run_case(tmp: str, deps, cg, bd, sd, *, inspect=None, exp_slot=None):
    return M.execute_proof(
        profile="b1d", harness_bin=Path("/fake/th"), cgroup_dir=cg, bion_dir=bd, sidecar_dir=sd,
        bion_inspect_bin=inspect, schema_hash="a" * 64 if inspect else None, output_json=Path(tmp) / "out.json",
        timeout_s=30.0, strict_mode_0644=True, expected_active_slot=exp_slot, dry_run=True, deps=deps,
    )


class TestVerify300kBionStreamingProof(unittest.TestCase):
    def test_crc32c_known_vector(self) -> None:
        self.assertEqual(M.crc32c(b"123456789"), 0xE3069283)

    def test_dry_run_passes_and_writes_0644_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "proof.json"
            self.assertEqual(M.main(["--dry-run", "--output-json", str(out)]), M.EXIT_OK)
            self.assertEqual(stat.S_IMODE(os.stat(out).st_mode), 0o644)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["verdict"], "PASS")
            self.assertEqual((data["schema_version"], data["bion_streaming"]["crc32c_errors"]), (M.SCHEMA_VERSION, 0))

    def test_rss_over_1000mib_and_max_across_sources_fail_closed(self) -> None:
        deps, cg, bd, sd = _deps(hwm=900 * 1048576, ru=920 * 1048576, cg_pk=1001 * 1048576)
        with tempfile.TemporaryDirectory() as tmp:
            rc, rep = _run_case(tmp, deps, cg, bd, sd, exp_slot="B")
            self.assertEqual((rc, rep["memory"]["effective_peak_mib"]), (M.EXIT_PROOF_FAIL, 1001.0))
            self.assertIn("peak_rss_lte_1000mib", rep["failures"])

    def test_cgroup_swap_max_nonzero_fails(self) -> None:
        for bad in ("max\n", "1048576\n"):
            deps, cg, bd, sd = _deps(swap=bad)
            with tempfile.TemporaryDirectory() as tmp:
                rc, rep = _run_case(tmp, deps, cg, bd, sd)
                self.assertEqual(rc, M.EXIT_PROOF_FAIL)
                self.assertFalse(rep["memory"]["swap_disabled_ok"])
                self.assertIn("cgroup_swap_max_zero", rep["failures"])

    def test_bion_buffer_over_64mib_fails(self) -> None:
        deps, cg, bd, sd = _deps(pp=M.MAX_BION_BUFFER_BYTES + 1)
        with tempfile.TemporaryDirectory() as tmp:
            rc, rep = _run_case(tmp, deps, cg, bd, sd)
            self.assertEqual(rc, M.EXIT_PROOF_FAIL)
            self.assertIn("bion_buffer_lte_64mib", rep["failures"])

    def test_crc32c_mismatch_and_bion_inspect_fail(self) -> None:
        deps, cg, bd, sd = _deps(bad_b=True)
        with tempfile.TemporaryDirectory() as tmp:
            rc, rep = _run_case(tmp, deps, cg, bd, sd)
            self.assertEqual((rc, rep["bion_streaming"]["crc32c_errors"]), (M.EXIT_PROOF_FAIL, 1))
        deps2, cg2, bd2, sd2 = _deps(irc=4)
        with tempfile.TemporaryDirectory() as tmp:
            rc2, rep2 = _run_case(tmp, deps2, cg2, bd2, sd2, inspect=Path("/fake/bion_inspect"))
            self.assertEqual((rc2, rep2["bion_streaming"]["bion_inspect_rc"]), (M.EXIT_PROOF_FAIL, 4))

    def test_ab_stale_tmp_and_wrong_expected_slot_fail(self) -> None:
        deps, cg, bd, sd = _deps(tmp_f=True)
        with tempfile.TemporaryDirectory() as tmp:
            rc, rep = _run_case(tmp, deps, cg, bd, sd, exp_slot="A")
            self.assertEqual(rc, M.EXIT_PROOF_FAIL)
            self.assertFalse(rep["bion_streaming"]["ab_rotation_ok"])
            self.assertIn("slot_A.bion.tmp", rep["bion_streaming"]["stale_tmp_files"])

    def test_symlink_rejected_and_cli_usage_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            real_f = Path(tmp) / "real.json"
            real_f.write_text("{}", encoding="utf-8")
            sym = Path(tmp) / "sym.json"
            sym.symlink_to(real_f)
            with self.assertRaises(ValueError):
                M.write_atomic_0644(sym, b"{}\n")
            self.assertEqual(M.main(["--output-json", str(Path(tmp) / "x.json")]), M.EXIT_USAGE_ERROR)
            self.assertEqual(M.main(["--dry-run", "--probe-timeout-s", "0", "--output-json", str(real_f)]), M.EXIT_USAGE_ERROR)
            self.assertEqual(M.main(["--dry-run", "--schema-hash", "bad", "--output-json", str(real_f)]), M.EXIT_USAGE_ERROR)



class TestVerify300kFix1(unittest.TestCase):
    def test_cgroup_memory_peak_read_after_rss_probe_and_missing_ping_pong_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "proof.json"
            base_deps, cg, bd, sd = M._make_dry_run_deps()
            state = {"peak": "20000000\n"}

            def dyn_read_text(p: Path) -> str:
                if p.name == "memory.peak":
                    return state["peak"]
                return base_deps.read_text(p)

            def dyn_run(argv, timeout_s):
                state["peak"] = "1060000000\n"
                return base_deps.run_cmd(argv, timeout_s)

            deps = dataclasses.replace(base_deps, read_text=dyn_read_text, run_cmd=dyn_run)
            rc, rep = M.execute_proof(
                profile="b1d", harness_bin=Path("/dry_run/training_harness"), cgroup_dir=cg, bion_dir=bd,
                sidecar_dir=sd, bion_inspect_bin=None, schema_hash=None, output_json=out_p, timeout_s=30.0,
                strict_mode_0644=True, expected_active_slot="B", dry_run=True, deps=deps,
            )
            self.assertEqual(rc, M.EXIT_PROOF_FAIL)
            self.assertIn("cgroup_memory_peak", rep["failures"])
            self.assertIn("peak_rss_lte_1000mib", rep["failures"])

            def missing_pp_run(_a, _t):
                out = json.dumps({"VmHWM": 900000000, "within_1000mib_limit": True, "fits_1000_mib_limit": True})
                return M.CmdResult(0, out, "", 900000000, 0)

            deps2 = dataclasses.replace(base_deps, run_cmd=missing_pp_run)
            rc2, rep2 = M.execute_proof(
                profile="b1d", harness_bin=Path("/dry_run/training_harness"), cgroup_dir=cg, bion_dir=bd,
                sidecar_dir=sd, bion_inspect_bin=None, schema_hash=None, output_json=out_p, timeout_s=30.0,
                strict_mode_0644=True, expected_active_slot="B", dry_run=True, deps=deps2,
            )
            self.assertEqual(rc2, M.EXIT_PROOF_FAIL)
            self.assertIn("rss_probe_parse", rep2["failures"])
            self.assertIn("bion_buffer_lte_64mib", rep2["failures"])

    def test_strict_bool_non_dict_timeout_empty_sidecar_and_oversized_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "proof.json"
            base_deps, cg, bd, sd = M._make_dry_run_deps()

            def str_bool_run(_a, _t):
                out = json.dumps({
                    "VmHWM": 1000, "within_1000mib_limit": "false",
                    "fits_1000_mib_limit": True, "ping_pong_allocated_bytes": 1024,
                })
                return M.CmdResult(0, out, "", 1000, 0)

            rc, rep = M.execute_proof(
                profile="a1", harness_bin=Path("/dry_run/training_harness"), cgroup_dir=cg, bion_dir=bd,
                sidecar_dir=sd, bion_inspect_bin=None, schema_hash=None, output_json=out_p, timeout_s=30.0,
                strict_mode_0644=True, expected_active_slot="B", dry_run=True,
                deps=dataclasses.replace(base_deps, run_cmd=str_bool_run),
            )
            self.assertEqual(rc, M.EXIT_PROOF_FAIL)
            self.assertIn("rss_probe_parse", rep["failures"])

            def list_run(_a, _t):
                return M.CmdResult(0, "[1,2,3]", "", 1000, 0)

            rc_l, rep_l = M.execute_proof(
                profile="a1", harness_bin=Path("/dry_run/training_harness"), cgroup_dir=cg, bion_dir=bd,
                sidecar_dir=sd, bion_inspect_bin=None, schema_hash=None, output_json=out_p, timeout_s=30.0,
                strict_mode_0644=True, expected_active_slot="B", dry_run=True,
                deps=dataclasses.replace(base_deps, run_cmd=list_run),
            )
            self.assertEqual(rc_l, M.EXIT_PROOF_FAIL)
            self.assertIn("rss_probe_parse", rep_l["failures"])

            def timeout_inspect(argv, timeout_s):
                if "--verify-only" in argv:
                    raise subprocess.TimeoutExpired(argv, timeout_s)
                return base_deps.run_cmd(argv, timeout_s)

            rc_t, rep_t = M.execute_proof(
                profile="b1d", harness_bin=Path("/dry_run/training_harness"), cgroup_dir=cg, bion_dir=bd,
                sidecar_dir=sd, bion_inspect_bin=Path("/dry_run/bion_inspect"), schema_hash=None, output_json=out_p,
                timeout_s=5.0, strict_mode_0644=True, expected_active_slot="B", dry_run=True,
                deps=dataclasses.replace(base_deps, run_cmd=timeout_inspect),
            )
            self.assertEqual(rc_t, M.EXIT_PROOF_FAIL)
            self.assertIn("crc32c_zero_errors", rep_t["failures"])

            rc_e, rep_e = M.execute_proof(
                profile="b1d", harness_bin=Path("/dry_run/training_harness"), cgroup_dir=cg, bion_dir=bd,
                sidecar_dir=sd, bion_inspect_bin=None, schema_hash=None, output_json=out_p, timeout_s=5.0,
                strict_mode_0644=True, expected_active_slot="B", dry_run=True,
                deps=dataclasses.replace(base_deps, list_dir=lambda p: [] if p == sd else base_deps.list_dir(p)),
            )
            self.assertEqual(rc_e, M.EXIT_PROOF_FAIL)
            self.assertIn("sidecar_bounds", rep_e["failures"])

            read_called = []

            def oversized_lstat(p: Path):
                if p.name == "slot_B.bion":
                    return os.stat_result((stat.S_IFREG | 0o644, 0, 0, 1, 0, 0, M.MAX_BION_BUFFER_BYTES + 1024, 200, 200, 200))
                return base_deps.lstat(p)

            def track_read(p: Path) -> bytes:
                read_called.append(p.name)
                return base_deps.read_bytes(p)

            rc_o, rep_o = M.execute_proof(
                profile="b1d", harness_bin=Path("/dry_run/training_harness"), cgroup_dir=cg, bion_dir=bd,
                sidecar_dir=sd, bion_inspect_bin=None, schema_hash=None, output_json=out_p, timeout_s=5.0,
                strict_mode_0644=True, expected_active_slot="B", dry_run=True,
                deps=dataclasses.replace(base_deps, lstat=oversized_lstat, read_bytes=track_read),
            )
            self.assertEqual(rc_o, M.EXIT_PROOF_FAIL)
            self.assertIn("slot_B_size", rep_o["failures"])
            self.assertNotIn("slot_B.bion", read_called)



class TestVerify300kCgroupFallback(unittest.TestCase):
    def _fallback_deps(
        self,
        *,
        mem_max: str | None = "1048576000\n",
        mem_events: str | None = "low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\n",
        hwm: int = 1022033920,
        ru: int = 1022033920,
        peak_exc: Exception | None = None,
        read_log: list[str] | None = None,
    ):
        base_deps, cg, bd, sd = _deps(hwm=hwm, ru=ru)
        texts = {cg / "memory.swap.max": "0\n"}
        if mem_max is not None:
            texts[cg / "memory.max"] = mem_max
        if mem_events is not None:
            texts[cg / "memory.events"] = mem_events

        def _read_text(p: Path) -> str:
            if read_log is not None:
                read_log.append(p.name)
            if p == cg / "memory.peak":
                if peak_exc is not None:
                    raise peak_exc
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(p))
            if p not in texts:
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(p))
            return texts[p]

        return dataclasses.replace(base_deps, read_text=_read_text), cg, bd, sd

    def test_linux_510_fallback_passes_when_peak_missing(self) -> None:
        deps, cg, bd, sd = self._fallback_deps()
        with tempfile.TemporaryDirectory() as tmp:
            rc, rep = _run_case(tmp, deps, cg, bd, sd, exp_slot="B")
            self.assertEqual(rc, M.EXIT_OK)
            self.assertEqual(rep["verdict"], "PASS")
            self.assertEqual(rep["memory"]["cgroup_memory_peak_bytes"], -1)
            self.assertIsNone(rep["memory"]["cgroup_memory_peak_mib"])
            self.assertEqual(rep["memory"]["cgroup_memory_peak_source"], "memory.max+events_fallback")
            self.assertEqual(rep["memory"]["effective_peak_bytes"], 1022033920)
            self.assertGreater(rep["memory"]["headroom_mib"], 0.0)

    def test_linux_510_fallback_allows_nonzero_max_event_when_oom_zero(self) -> None:
        deps, cg, bd, sd = self._fallback_deps(mem_events="low 0\nhigh 0\nmax 3\noom 0\noom_kill 0\n")
        with tempfile.TemporaryDirectory() as tmp:
            rc, rep = _run_case(tmp, deps, cg, bd, sd, exp_slot="B")
            self.assertEqual(rc, M.EXIT_OK)
            peak_chk = next(c for c in rep["checks"] if c["name"] == "cgroup_memory_peak")
            self.assertTrue(peak_chk["ok"])
            self.assertIn("max=3", peak_chk["detail"])

    def test_linux_510_fallback_fails_on_bad_memory_max(self) -> None:
        bad_cases = ["max\n", f"{M.MAX_PEAK_RSS_BYTES + 1}\n", "0\n", "abc\n", None]
        for bad_max in bad_cases:
            with self.subTest(bad_max=bad_max):
                deps, cg, bd, sd = self._fallback_deps(mem_max=bad_max)
                with tempfile.TemporaryDirectory() as tmp:
                    rc, rep = _run_case(tmp, deps, cg, bd, sd)
                    self.assertEqual(rc, M.EXIT_PROOF_FAIL)
                    self.assertEqual(rep["memory"]["cgroup_memory_peak_source"], "unavailable")
                    self.assertIn("cgroup_memory_peak", rep["failures"])
                    self.assertIn("peak_rss_lte_1000mib", rep["failures"])

    def test_linux_510_fallback_fails_on_oom_or_bad_events(self) -> None:
        bad_events = [
            "low 0\nhigh 0\nmax 0\noom 1\noom_kill 0\n",
            "low 0\nhigh 0\nmax 0\noom 0\noom_kill 1\n",
            None,
            "low 0\noom 0\n",
            "oom 0\noom 0\noom_kill 0\n",
            "oom abc\noom_kill 0\n",
        ]
        for ev in bad_events:
            with self.subTest(mem_events=ev):
                deps, cg, bd, sd = self._fallback_deps(mem_events=ev)
                with tempfile.TemporaryDirectory() as tmp:
                    rc, rep = _run_case(tmp, deps, cg, bd, sd)
                    self.assertEqual(rc, M.EXIT_PROOF_FAIL)
                    self.assertIn("cgroup_memory_peak", rep["failures"])
                    self.assertIn("peak_rss_lte_1000mib", rep["failures"])

    def test_linux_510_fallback_fails_when_vm_hwm_is_zero(self) -> None:
        deps, cg, bd, sd = self._fallback_deps(hwm=0, ru=900 * 1048576)
        with tempfile.TemporaryDirectory() as tmp:
            rc, rep = _run_case(tmp, deps, cg, bd, sd)
            self.assertEqual(rc, M.EXIT_PROOF_FAIL)
            self.assertIn("peak_rss_lte_1000mib", rep["failures"])

    def test_memory_peak_permission_error_does_not_fallback(self) -> None:
        log: list[str] = []
        deps, cg, bd, sd = self._fallback_deps(
            peak_exc=PermissionError(errno.EACCES, os.strerror(errno.EACCES), "/fake/cg/memory.peak"),
            read_log=log,
        )
        with tempfile.TemporaryDirectory() as tmp:
            rc, rep = _run_case(tmp, deps, cg, bd, sd)
            self.assertEqual(rc, M.EXIT_PROOF_FAIL)
            self.assertEqual(rep["memory"]["cgroup_memory_peak_source"], "unavailable")
            self.assertIn("cgroup_memory_peak", rep["failures"])
            self.assertNotIn("memory.max", log)
            self.assertNotIn("memory.events", log)

    def test_memory_peak_unicode_digits_rejected(self) -> None:
        base_deps, cg, bd, sd = _deps()
        texts = {cg / "memory.swap.max": "0\n", cg / "memory.peak": "\u00b2\n"}
        deps = dataclasses.replace(base_deps, read_text=lambda p: texts[p])
        with tempfile.TemporaryDirectory() as tmp:
            rc, rep = _run_case(tmp, deps, cg, bd, sd)
            self.assertEqual(rc, M.EXIT_PROOF_FAIL)
            self.assertIn("cgroup_memory_peak", rep["failures"])


if __name__ == "__main__":
    unittest.main()
