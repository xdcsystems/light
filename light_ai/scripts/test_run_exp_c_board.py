#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for run_exp_c_board.py (dry-run, preflight guards, and stubbed execution)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exp_c_board as runner  # noqa: E402


def _create_stub_scripts(scripts_dir: Path, fail_step: str = "") -> None:
    """Create minimal stub scripts for the 3 pipeline steps inside a temp directory."""
    scripts_dir.mkdir(parents=True, exist_ok=True)
    for name in runner.REQUIRED_STEP_SCRIPTS:
        body = (
            "#!/usr/bin/env python3\n"
            "import json, pathlib, sys\n"
            "args = sys.argv[1:]\n"
        )
        if name == fail_step:
            body += "print('forced failure', file=sys.stderr)\nsys.exit(3)\n"
        elif name == "speech_00c_hearing_bench.py":
            body += (
                "out = pathlib.Path(args[args.index('--output-json') + 1])\n"
                "out.write_text(json.dumps({'ok': True}), encoding='utf-8')\n"
                "print('bench ok')\n"
            )
        elif name == "exp_c_short_slice_audit.py":
            body += (
                "preds_path = pathlib.Path(args[args.index('--predictions') + 1])\n"
                "payload = json.loads(preds_path.read_text(encoding='utf-8'))\n"
                "if not isinstance(payload, dict) or not isinstance(payload.get('predictions'), list):\n"
                "    print('invalid predictions schema', file=sys.stderr)\n"
                "    sys.exit(1)\n"
                "jout = pathlib.Path(args[args.index('--json-out') + 1])\n"
                "mout = pathlib.Path(args[args.index('--md-out') + 1])\n"
                "jout.write_text(json.dumps({'short_count': 11}), encoding='utf-8')\n"
                "mout.write_text('# short slice\\n', encoding='utf-8')\n"
                "print('audit ok')\n"
            )
        else:
            body += "print('verify ok')\n"
        p = scripts_dir / name
        p.write_text(body, encoding="utf-8")


class TestRunExpCBoard(unittest.TestCase):
    """Tests for run_exp_c_board.py preflight, dry-run, fail-closed, and 3-step orchestration."""

    _safe_root_bases: list = []

    @classmethod
    def tearDownClass(cls) -> None:
        for base in cls._safe_root_bases:
            try:
                base.rmdir()
            except OSError:
                pass
        cls._safe_root_bases.clear()
        super().tearDownClass()

    def _make_safe_root(self) -> tempfile.TemporaryDirectory:
        """Allocate a temp dir outside /tmp (under current workspace) so /tmp guard passes."""
        base = Path.cwd() / ".tmp_test_exp_c_runner"
        base.mkdir(parents=True, exist_ok=True)
        if base not in self._safe_root_bases:
            self._safe_root_bases.append(base)
        return tempfile.TemporaryDirectory(dir=str(base))

    def test_dry_run_preflight_and_atomic_summary(self) -> None:
        with self._make_safe_root() as td:
            root = Path(td)
            manifest = root / "manifest.csv"
            manifest.write_text("utt_id,word_id\n", encoding="utf-8")
            manifest_sha = runner.sha256_file(manifest)
            preds = root / "preds.json"
            preds.write_text(json.dumps({"predictions": [{"utt_id": "u1", "correct": True}]}), encoding="utf-8")
            bridge = root / "bridge_status.json"
            bridge.write_text(json.dumps({"status": "IDLE"}), encoding="utf-8")
            scripts_dir = root / "scripts"
            _create_stub_scripts(scripts_dir)
            out_dir = root / "out_dry"

            rc = runner.main([
                "--manifest", str(manifest),
                "--out-dir", str(out_dir),
                "--predictions", str(preds),
                "--expected-manifest-sha256", manifest_sha,
                "--bridge-status-file", str(bridge),
                "--scripts-dir", str(scripts_dir),
                "--dry-run",
            ])
            self.assertEqual(rc, 0)
            sjson = out_dir / "exp_c_board_summary.json"
            smd = out_dir / "exp_c_board_summary.md"
            self.assertTrue(sjson.is_file())
            self.assertTrue(smd.is_file())
            self.assertEqual(stat.S_IMODE(sjson.stat().st_mode), 0o644)
            self.assertEqual(stat.S_IMODE(smd.stat().st_mode), 0o644)
            data = json.loads(sjson.read_text(encoding="utf-8"))
            self.assertEqual(data["mode"], "dry_run")
            self.assertEqual(data["status"], "DRY_RUN_OK")
            self.assertEqual(data["manifest_sha256"], manifest_sha)
            self.assertEqual([s["name"] for s in data["steps"]], ["verify_manifest", "hearing_bench", "short_slice_audit"])
            self.assertFalse((out_dir / "exp_c_hearing_bench.json").exists())

    def test_rejects_missing_predictions_without_skip_and_bad_preflight(self) -> None:
        with self._make_safe_root() as td:
            root = Path(td)
            manifest = root / "manifest.csv"
            manifest.write_text("utt_id,word_id\n", encoding="utf-8")
            preds = root / "preds.json"
            preds.write_text(json.dumps({"predictions": []}), encoding="utf-8")
            scripts_dir = root / "scripts"
            _create_stub_scripts(scripts_dir)

            # Missing --predictions without --skip-short-slice-audit must fail closed.
            rc_no_preds = runner.main([
                "--manifest", str(manifest),
                "--out-dir", str(root / "out_no_preds"),
                "--scripts-dir", str(scripts_dir),
                "--dry-run",
            ])
            self.assertEqual(rc_no_preds, 2)

            # NaN threshold must fail closed.
            rc_nan = runner.main([
                "--manifest", str(manifest),
                "--out-dir", str(root / "out_nan"),
                "--predictions", str(preds),
                "--short-threshold-ms", "nan",
                "--scripts-dir", str(scripts_dir),
                "--dry-run",
            ])
            self.assertEqual(rc_nan, 2)

            rc_tmp = runner.main([
                "--manifest", str(manifest),
                "--out-dir", "/tmp/exp_c_forbidden",
                "--predictions", str(preds),
                "--scripts-dir", str(scripts_dir),
                "--dry-run",
            ])
            self.assertEqual(rc_tmp, 2)

            rc_build = runner.main([
                "--manifest", str(manifest),
                "--out-dir", str(root / "build" / "exp_c_out"),
                "--predictions", str(preds),
                "--scripts-dir", str(scripts_dir),
                "--dry-run",
            ])
            self.assertEqual(rc_build, 2)

            busy_bridge = root / "bridge_busy.txt"
            busy_bridge.write_text("RUNNING\n", encoding="utf-8")
            rc_busy = runner.main([
                "--manifest", str(manifest),
                "--out-dir", str(root / "out_ok"),
                "--predictions", str(preds),
                "--bridge-status-file", str(busy_bridge),
                "--scripts-dir", str(scripts_dir),
                "--dry-run",
            ])
            self.assertEqual(rc_busy, 2)

            rc_sha = runner.main([
                "--manifest", str(manifest),
                "--out-dir", str(root / "out_ok"),
                "--predictions", str(preds),
                "--expected-manifest-sha256", "0" * 64,
                "--scripts-dir", str(scripts_dir),
                "--dry-run",
            ])
            self.assertEqual(rc_sha, 2)

    def test_rejects_symlink_out_dir_and_symlink_manifest_parent(self) -> None:
        with self._make_safe_root() as td:
            root = Path(td)
            manifest = root / "manifest.csv"
            manifest.write_text("utt_id,word_id\n", encoding="utf-8")
            scripts_dir = root / "scripts"
            _create_stub_scripts(scripts_dir)
            real_dir = root / "real_out"
            real_dir.mkdir()
            sym_dir = root / "sym_out"
            os.symlink(str(real_dir), str(sym_dir))

            rc = runner.main([
                "--manifest", str(manifest),
                "--out-dir", str(sym_dir),
                "--skip-short-slice-audit",
                "--scripts-dir", str(scripts_dir),
                "--dry-run",
            ])
            self.assertEqual(rc, 2)

            sym_in_dir = root / "sym_in"
            os.symlink(str(root), str(sym_in_dir))
            rc_in = runner.main([
                "--manifest", str(sym_in_dir / "manifest.csv"),
                "--out-dir", str(root / "out_clean"),
                "--skip-short-slice-audit",
                "--scripts-dir", str(scripts_dir),
                "--dry-run",
            ])
            self.assertEqual(rc_in, 2)

    def test_stubbed_execution_three_step_two_step_and_fail_closed(self) -> None:
        with self._make_safe_root() as td:
            root = Path(td)
            manifest = root / "manifest.csv"
            manifest.write_text("utt_id,word_id\n", encoding="utf-8")
            preds = root / "preds.json"
            preds.write_text(json.dumps({"predictions": [{"utt_id": "u1", "correct": True}]}), encoding="utf-8")
            scripts_ok = root / "scripts_ok"
            _create_stub_scripts(scripts_ok)
            out_ok = root / "out_exec_ok"

            rc = runner.main([
                "--manifest", str(manifest),
                "--out-dir", str(out_ok),
                "--predictions", str(preds),
                "--scripts-dir", str(scripts_ok),
            ])
            self.assertEqual(rc, 0)
            data = json.loads((out_ok / "exp_c_board_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(data["status"], "PASS")
            self.assertEqual([s["status"] for s in data["steps"]], ["PASS", "PASS", "PASS"])
            self.assertIn("bench_json", data["artifact_sha256"])
            self.assertIn("short_slice_json", data["artifact_sha256"])
            self.assertIn("short_slice_md", data["artifact_sha256"])

            # Explicit 2-step mode (--skip-short-slice-audit) without --predictions.
            out_two = root / "out_exec_two"
            rc_two = runner.main([
                "--manifest", str(manifest),
                "--out-dir", str(out_two),
                "--skip-short-slice-audit",
                "--scripts-dir", str(scripts_ok),
            ])
            self.assertEqual(rc_two, 0)
            data_two = json.loads((out_two / "exp_c_board_summary.json").read_text(encoding="utf-8"))
            self.assertEqual([s["name"] for s in data_two["steps"]], ["verify_manifest", "hearing_bench"])

            # Fail-closed on step 1 failure: steps 2 and 3 must not run.
            scripts_fail = root / "scripts_fail"
            _create_stub_scripts(scripts_fail, fail_step="pack_speech_00c_manifest.py")
            out_fail = root / "out_exec_fail"
            rc_fail = runner.main([
                "--manifest", str(manifest),
                "--out-dir", str(out_fail),
                "--predictions", str(preds),
                "--scripts-dir", str(scripts_fail),
            ])
            self.assertEqual(rc_fail, 3)
            data_fail = json.loads((out_fail / "exp_c_board_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(data_fail["status"], "FAIL")
            self.assertEqual(len(data_fail["steps"]), 1)
            self.assertFalse((out_fail / "exp_c_hearing_bench.json").exists())


    def test_empty_expected_sha_and_output_symlink_rejected(self) -> None:
        with self._make_safe_root() as td:
            root = Path(td)
            manifest = root / "manifest.csv"
            manifest.write_text("utt_id,split,wav_path,word\n", encoding="utf-8")
            scripts_dir = root / "scripts"
            scripts_dir.mkdir()
            for name in ("pack_speech_00c_manifest.py", "speech_00c_hearing_bench.py", "exp_c_short_slice_audit.py"):
                (scripts_dir / name).write_text("import sys; sys.exit(0)\n", encoding="utf-8")
            out_dir = root / "out"
            rc_empty = runner.main(
                [
                    "--manifest", str(manifest),
                    "--out-dir", str(out_dir),
                    "--expected-manifest-sha256", "",
                    "--skip-short-slice-audit",
                    "--scripts-dir", str(scripts_dir),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc_empty, 2)

            # Pre-existing symlink at output path must be rejected
            out_dir.mkdir(parents=True, exist_ok=True)
            real_f = root / "outside.json"
            real_f.write_text("{}", encoding="utf-8")
            (out_dir / "exp_c_hearing_bench.json").symlink_to(real_f)
            rc_sym = runner.main(
                [
                    "--manifest", str(manifest),
                    "--out-dir", str(out_dir),
                    "--skip-short-slice-audit",
                    "--scripts-dir", str(scripts_dir),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc_sym, 2)
            (out_dir / "exp_c_hearing_bench.json").unlink()

            # Missing output from zero-exit bench stub must fail closed
            rc_miss = runner.main(
                [
                    "--manifest", str(manifest),
                    "--out-dir", str(out_dir),
                    "--skip-short-slice-audit",
                    "--scripts-dir", str(scripts_dir),
                ]
            )
            self.assertEqual(rc_miss, 1)

    def test_sha256_and_bridge_idle_reject_symlink_and_directory_via_nofollow(self) -> None:
        with self._make_safe_root() as td:
            root = Path(td)
            real_file = root / "real.txt"
            real_file.write_text('{"status": "IDLE"}\n', encoding="utf-8")
            sym_file = root / "sym.txt"
            sym_file.symlink_to(real_file)
            sub_dir = root / "subdir"
            sub_dir.mkdir()

            # sha256_file must reject symlink and directory directly via O_NOFOLLOW + fstat
            with self.assertRaises(ValueError):
                runner.sha256_file(sym_file)
            with self.assertRaises(ValueError):
                runner.sha256_file(sub_dir)
            self.assertEqual(len(runner.sha256_file(real_file)), 64)

            # _check_bridge_idle must accept valid IDLE JSON and reject symlink / NaN JSON
            res = runner._check_bridge_idle(real_file)
            self.assertEqual(res["status"], "IDLE")
            with self.assertRaises(ValueError):
                runner._check_bridge_idle(sym_file)
            nan_file = root / "nan_bridge.json"
            nan_file.write_text('{"status": NaN}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                runner._check_bridge_idle(nan_file)

if __name__ == "__main__":
    unittest.main()
