#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for scripts/bion_prebatch_rollback.py (W1-3a)."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bion_prebatch_rollback as RB  # noqa: E402


STUB_HARNESS_SH = """#!/usr/bin/env bash
set -euo pipefail
SRC=""
EXP_SHA=""
SLOT_DIR=""
QUAR_DIR=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --promote) SRC="$2"; shift 2 ;;
    --expected-sha256) EXP_SHA="$2"; shift 2 ;;
    --slot-dir) SLOT_DIR="$2"; shift 2 ;;
    --quarantine-slots) QUAR_DIR="$2"; shift 2 ;;
    --allow-fresh-slots) shift ;;
    --audit-log|--session-card|--emmc-backup-dir) shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
mkdir -p "${SLOT_DIR}" "${QUAR_DIR}"
for f in slot_A.bion slot_B.bion; do
  if [[ -f "${SLOT_DIR}/${f}" ]]; then
    mv "${SLOT_DIR}/${f}" "${QUAR_DIR}/${f}"
  fi
done
TARGET="${SLOT_DIR}/slot_B.bion"
cp -f "${SRC}" "${TARGET}"
chmod 0644 "${TARGET}"
echo "PROMOTE_OK generation=1 sha256=${EXP_SHA} path=${TARGET}"
"""


class TestBionPrebatchRollback(unittest.TestCase):
    @classmethod
    def tearDownClass(cls) -> None:
        base = Path.cwd() / "artifacts" / "test_w1_3a_tmp"
        if base.exists():
            try:
                base.rmdir()
            except OSError:
                pass

    def _make_non_tmp_dir(self) -> Path:
        base = Path.cwd() / "artifacts" / "test_w1_3a_tmp"
        base.mkdir(parents=True, exist_ok=True)
        d = Path(tempfile.mkdtemp(dir=str(base)))
        self.addCleanup(lambda: self._rm_tree(d))
        return d

    @staticmethod
    def _rm_tree(path: Path) -> None:
        if not path.exists():
            return
        for root, dirs, files in os.walk(path):
            for f in files:
                fp = Path(root) / f
                if not fp.is_symlink():
                    try:
                        os.chmod(str(fp), 0o600)
                    except OSError:
                        pass
            for d in dirs:
                dp = Path(root) / d
                if not dp.is_symlink():
                    try:
                        os.chmod(str(dp), 0o700)
                    except OSError:
                        pass
        shutil.rmtree(str(path), ignore_errors=True)

    @staticmethod
    def _make_fake_sys_block(root: Path, major: int = 999) -> Path:
        sb = root / "sys_block"
        (sb / "mmcblk0").mkdir(parents=True, exist_ok=True)
        (sb / "mmcblk0" / "dev").write_text(f"{major}:0\n", encoding="utf-8")
        return sb

    @staticmethod
    def _make_stub_harness(root: Path) -> Path:
        hb = root / "stub_training_harness.sh"
        hb.write_text(STUB_HARNESS_SH, encoding="utf-8")
        os.chmod(str(hb), 0o755)
        return hb

    def test_snapshot_happy_path_and_sha256_sidecar(self) -> None:
        root = self._make_non_tmp_dir()
        sb = self._make_fake_sys_block(root, major=999)
        slot_dir = root / "slots"
        slot_dir.mkdir()
        src = slot_dir / "slot_A.bion"
        payload = b"BION_GEN0_TEST_PAYLOAD_001"
        src.write_bytes(payload)
        expected_sha = hashlib.sha256(payload).hexdigest()

        snap_dir = root / "snapshots" / "pkg_001"
        buf = io.StringIO()
        with mock.patch.object(sys, "stdout", buf):
            rc = RB.main([
                "snapshot",
                "--source-bion", str(src),
                "--snapshot-dir", str(snap_dir),
                "--curator-package-id", "phase1_pkg_001",
                "--slot-dir", str(slot_dir),
                "--sys-block-root", str(sb),
            ])
        self.assertEqual(rc, 0)
        self.assertIn("SNAPSHOT_OK curator_package_id=phase1_pkg_001", buf.getvalue())

        m_path = snap_dir / "snapshot_manifest.json"
        self.assertTrue(m_path.is_file())
        doc = json.loads(m_path.read_text(encoding="utf-8"))
        self.assertEqual(doc["curator_package_id"], "phase1_pkg_001")
        self.assertEqual(doc["snapshot_sha256"], expected_sha)
        snap_file = Path(doc["snapshot_bion_path"])
        self.assertEqual(stat.S_IMODE(snap_file.stat().st_mode), 0o444)

        chk = subprocess.run(
            ["sha256sum", "--check", "--strict", "snapshot_manifest.json.sha256"],
            cwd=str(snap_dir),
            capture_output=True,
            text=True,
        )
        self.assertEqual(chk.returncode, 0, msg=chk.stderr)

    def test_snapshot_rejects_tmp_symlink_nested_and_emmc(self) -> None:
        root = self._make_non_tmp_dir()
        sb_ok = self._make_fake_sys_block(root, major=999)
        slot_dir = root / "slots"
        slot_dir.mkdir()
        src = slot_dir / "slot_A.bion"
        src.write_bytes(b"BION_DATA")

        # /tmp rejected
        with self.assertRaises(RB.RollbackError):
            RB.run_snapshot(
                source_bion=src, snapshot_dir=Path("/tmp/w1_3a_forbidden"),
                curator_package_id="pkg_1", slot_dir=slot_dir, sys_block_root=sb_ok,
            )
        # nested inside slot_dir rejected
        with self.assertRaises(RB.RollbackError):
            RB.run_snapshot(
                source_bion=src, snapshot_dir=slot_dir / "nested_snap",
                curator_package_id="pkg_1", slot_dir=slot_dir, sys_block_root=sb_ok,
            )
        # symlink source rejected
        sym_src = root / "sym.bion"
        sym_src.symlink_to(src)
        with self.assertRaises(RB.RollbackError):
            RB.run_snapshot(
                source_bion=sym_src, snapshot_dir=root / "snaps",
                curator_package_id="pkg_1", slot_dir=slot_dir, sys_block_root=sb_ok,
            )
        # matching eMMC major rejected
        real_major = os.major(os.stat(str(root)).st_dev)
        sb_emmc = self._make_fake_sys_block(root / "emmc_case", major=real_major)
        with self.assertRaises(RB.RollbackError) as ctx:
            RB.run_snapshot(
                source_bion=src, snapshot_dir=root / "snaps_emmc",
                curator_package_id="pkg_1", slot_dir=slot_dir, sys_block_root=sb_emmc,
            )
        self.assertIn("eMMC write guard", str(ctx.exception))

    def test_snapshot_bion_inspect_pass_and_fail(self) -> None:
        root = self._make_non_tmp_dir()
        sb = self._make_fake_sys_block(root, major=999)
        slot_dir = root / "slots"
        slot_dir.mkdir()
        src = slot_dir / "slot_A.bion"
        src.write_bytes(b"BION_INSPECT_OK")

        ok_bin = root / "bion_inspect_ok.sh"
        ok_bin.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        os.chmod(str(ok_bin), 0o755)
        res = RB.run_snapshot(
            source_bion=src, snapshot_dir=root / "snap_ok",
            curator_package_id="pkg_ok", slot_dir=slot_dir,
            bion_inspect_bin=str(ok_bin), sys_block_root=sb,
        )
        self.assertTrue(Path(res["manifest_path"]).is_file())

        bad_bin = root / "bion_inspect_bad.sh"
        bad_bin.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
        os.chmod(str(bad_bin), 0o755)
        snap_fail_dir = root / "snap_fail"
        with self.assertRaises(RB.RollbackError):
            RB.run_snapshot(
                source_bion=src, snapshot_dir=snap_fail_dir,
                curator_package_id="pkg_bad", slot_dir=slot_dir,
                bion_inspect_bin=str(bad_bin), sys_block_root=sb,
            )
        self.assertFalse((snap_fail_dir / "snapshot_manifest.json").exists())

    def test_rollback_watchdog_auto_rollback_invokes_real_approve_genome(self) -> None:
        root = self._make_non_tmp_dir()
        sb = self._make_fake_sys_block(root, major=999)
        slot_dir = root / "slots"
        slot_dir.mkdir()
        src = slot_dir / "slot_A.bion"
        orig_bytes = b"BION_PREBATCH_GOOD_STATE_V1"
        src.write_bytes(orig_bytes)
        orig_sha = hashlib.sha256(orig_bytes).hexdigest()

        snap_res = RB.run_snapshot(
            source_bion=src, snapshot_dir=root / "snaps",
            curator_package_id="phase2_pkg_007", slot_dir=slot_dir, sys_block_root=sb,
        )
        # Simulate corrupted post-batch slot_A.bion.
        src.write_bytes(b"BION_BAD_DRIFTED_STATE")

        wd_path = root / "watchdog.json"
        wd_path.write_text(json.dumps({"schema_version": 1, "verdict": "AUTO_ROLLBACK_TO_BUNDLE"}), encoding="utf-8")
        quarantine_dir = root / "quarantine"
        approve_manifest = root / "approved_genome.sha256"
        harness_bin = self._make_stub_harness(root)

        buf = io.StringIO()
        with mock.patch.object(sys, "stdout", buf):
            rc = RB.main([
                "rollback",
                "--manifest", snap_res["manifest_path"],
                "--slot-dir", str(slot_dir),
                "--approve-manifest", str(approve_manifest),
                "--quarantine-slots", str(quarantine_dir),
                "--harness-bin", str(harness_bin),
                "--watchdog-json", str(wd_path),
                "--sys-block-root", str(sb),
            ])
        self.assertEqual(rc, 0)
        self.assertIn("ROLLBACK_OK curator_package_id=phase2_pkg_007", buf.getvalue())
        self.assertTrue((quarantine_dir / "slot_A.bion").is_file())
        self.assertEqual(hashlib.sha256((slot_dir / "slot_B.bion").read_bytes()).hexdigest(), orig_sha)

        chk = subprocess.run(
            ["sha256sum", "--check", "--strict", str(approve_manifest)],
            capture_output=True, text=True,
        )
        self.assertEqual(chk.returncode, 0, msg=chk.stderr)
        receipt = json.loads((root / "snaps" / "rollback_receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(receipt["action"], "ROLLBACK_RESTORED")
        self.assertEqual(receipt["watchdog_verdict"], "AUTO_ROLLBACK_TO_BUNDLE")

    def test_rollback_watchdog_promote_keep_skips_and_force_overrides(self) -> None:
        root = self._make_non_tmp_dir()
        sb = self._make_fake_sys_block(root, major=999)
        slot_dir = root / "slots"
        slot_dir.mkdir()
        src = slot_dir / "slot_A.bion"
        src.write_bytes(b"BION_KEEP_STATE")

        snap_res = RB.run_snapshot(
            source_bion=src, snapshot_dir=root / "snaps",
            curator_package_id="pkg_keep", slot_dir=slot_dir, sys_block_root=sb,
        )
        wd_path = root / "wd_keep.json"
        wd_path.write_text(json.dumps({"verdict": "PROMOTE_KEEP"}), encoding="utf-8")

        res = RB.run_rollback(
            manifest_path=Path(snap_res["manifest_path"]),
            slot_dir=slot_dir,
            approve_manifest=root / "approved.sha256",
            quarantine_slots=root / "quar_skip",
            watchdog_json=wd_path,
            receipt_out=root / "snaps" / "receipt_skip.json",
            sys_block_root=sb,
        )
        self.assertEqual(res["receipt"]["action"], "NOOP_WATCHDOG_KEEP")
        self.assertFalse((root / "quar_skip").exists())

        harness_bin = self._make_stub_harness(root)
        res_force = RB.run_rollback(
            manifest_path=Path(snap_res["manifest_path"]),
            slot_dir=slot_dir,
            approve_manifest=root / "approved_force.sha256",
            quarantine_slots=root / "quar_force",
            harness_bin=str(harness_bin),
            watchdog_json=wd_path,
            force_rollback=True,
            receipt_out=root / "snaps" / "receipt_force.json",
            sys_block_root=sb,
        )
        self.assertEqual(res_force["receipt"]["action"], "ROLLBACK_RESTORED")
        self.assertTrue(res_force["receipt"]["forced"])

    def test_rollback_tampered_snapshot_and_malformed_manifest_fail_closed(self) -> None:
        root = self._make_non_tmp_dir()
        sb = self._make_fake_sys_block(root, major=999)
        slot_dir = root / "slots"
        slot_dir.mkdir()
        src = slot_dir / "slot_A.bion"
        src.write_bytes(b"BION_CLEAN_BYTES")

        snap_res = RB.run_snapshot(
            source_bion=src, snapshot_dir=root / "snaps",
            curator_package_id="pkg_tamper", slot_dir=slot_dir, sys_block_root=sb,
        )
        snap_file = Path(snap_res["manifest"]["snapshot_bion_path"])
        os.chmod(str(snap_file), 0o644)
        snap_file.write_bytes(b"BION_TAMPERED_XX")

        with self.assertRaises(RB.RollbackError) as ctx:
            RB.run_rollback(
                manifest_path=Path(snap_res["manifest_path"]),
                slot_dir=slot_dir,
                approve_manifest=root / "approved.sha256",
                quarantine_slots=root / "quar_tamper",
                sys_block_root=sb,
            )
        self.assertIn("tampered", str(ctx.exception))
        self.assertFalse((root / "snaps" / "rollback_receipt.json").exists())

        dup_m = root / "dup_manifest.json"
        dup_raw = '{"curator_package_id":"a","curator_package_id":"b"}\n'
        dup_m.write_text(dup_raw, encoding="utf-8")
        dup_sha = hashlib.sha256(dup_raw.encode("utf-8")).hexdigest()
        Path(f"{dup_m}.sha256").write_text(f"{dup_sha}  {dup_m.name}\n", encoding="utf-8")
        with self.assertRaises(RB.RollbackError) as ctx_dup:
            RB._load_snapshot_manifest(dup_m)
        self.assertIn("duplicate JSON key", str(ctx_dup.exception))



    def test_rollback_rejects_emmc_slot_dir_sidecar_tamper_traversal_and_empty_bion(self) -> None:
        root = self._make_non_tmp_dir()
        fake_sys = self._make_fake_sys_block(root, major=999)
        slot_dir = root / "slots"
        slot_dir.mkdir()
        quarantine_dir = root / "quarantine"
        approve_manifest = root / "approved_genome.sha256"
        src_bion = root / "active.bion"
        src_bion.write_bytes(b"BION_VALID_PAYLOAD_V1" * 16)

        # 1. Empty 0-byte .bion rejected on snapshot
        empty_bion = root / "empty.bion"
        empty_bion.write_bytes(b"")
        with self.assertRaises(RB.RollbackError) as cm_empty:
            RB.run_snapshot(
                source_bion=empty_bion,
                snapshot_dir=root / "snap_empty",
                curator_package_id="pkg_empty_01",
                slot_dir=slot_dir,
                sys_block_root=fake_sys,
            )
        self.assertEqual(cm_empty.exception.exit_code, RB.EXIT_GATE_FAIL)

        # Create a valid snapshot first
        snap_dir = root / "snap_adv"
        snap_res = RB.run_snapshot(
            source_bion=src_bion,
            snapshot_dir=snap_dir,
            curator_package_id="pkg_adv_01",
            slot_dir=slot_dir,
            sys_block_root=fake_sys,
        )
        m_path = Path(snap_res["manifest_path"])

        # 2. Tampered manifest (valid JSON, sidecar not updated) rejected
        orig_text = m_path.read_text(encoding="utf-8")
        m_path.write_text(orig_text.replace("pkg_adv_01", "pkg_evil_99"), encoding="utf-8")
        with self.assertRaises(RB.RollbackError) as cm_sidecar:
            RB.run_rollback(
                manifest_path=m_path,
                slot_dir=slot_dir,
                approve_manifest=approve_manifest,
                quarantine_slots=quarantine_dir,
                sys_block_root=fake_sys,
            )
        self.assertEqual(cm_sidecar.exception.exit_code, RB.EXIT_GATE_FAIL)
        m_path.write_text(orig_text, encoding="utf-8")

        # 3. Manifest with snapshot_bion_path outside manifest dir (even with updated sidecar) rejected
        outside_bion = root / "outside_copy.bion"
        outside_bion.write_bytes(src_bion.read_bytes())
        bad_doc = json.loads(orig_text)
        bad_doc["snapshot_bion_path"] = str(outside_bion.resolve())
        RB._write_json_with_sha256_sidecar(m_path, bad_doc)
        with self.assertRaises(RB.RollbackError) as cm_out:
            RB.run_rollback(
                manifest_path=m_path,
                slot_dir=slot_dir,
                approve_manifest=approve_manifest,
                quarantine_slots=quarantine_dir,
                sys_block_root=fake_sys,
            )
        self.assertEqual(cm_out.exception.exit_code, RB.EXIT_GATE_FAIL)

        # Restore original manifest + sidecar
        RB._write_json_with_sha256_sidecar(m_path, json.loads(orig_text))

        # 4. Rollback rejects slot_dir residing on mocked eMMC major
        dev_major = os.major(os.stat(str(slot_dir)).st_dev)
        emmc_sys = self._make_fake_sys_block(root / "emmc_rb", major=dev_major)
        with self.assertRaises(RB.RollbackError) as cm_emmc:
            RB.run_rollback(
                manifest_path=m_path,
                slot_dir=slot_dir,
                approve_manifest=approve_manifest,
                quarantine_slots=quarantine_dir,
                sys_block_root=emmc_sys,
            )
        self.assertEqual(cm_emmc.exception.exit_code, RB.EXIT_GATE_FAIL)



    def test_review_fix1_fail_closed_emmc_traversal_clobber_pkg_and_spoofed_restore(self) -> None:
        root = self._make_non_tmp_dir()
        src_a = root / "src_a.bion"
        src_b = root / "src_b.bion"
        src_a.write_bytes(b"BION_A_PAYLOAD_001")
        src_b.write_bytes(b"BION_B_PAYLOAD_002")
        snaps = root / "snaps"
        slots = root / "slots"
        slots.mkdir()

        # 1) Missing eMMC descriptor must fail closed by default
        with self.assertRaises(RB.RollbackError) as ctx_emmc:
            RB.run_snapshot(
                source_bion=src_a,
                snapshot_dir=snaps,
                curator_package_id="pkg-a",
                slot_dir=slots,
                sys_block_root=root / "no_sys",
            )
        self.assertIn("eMMC device descriptor missing", str(ctx_emmc.exception))

        # 2) Path traversal in --emmc-dev must be rejected
        with self.assertRaises(RB.RollbackError) as ctx_trav:
            RB.run_snapshot(
                source_bion=src_a,
                snapshot_dir=snaps,
                curator_package_id="pkg-a",
                slot_dir=slots,
                sys_block_root=root / "no_sys",
                emmc_dev="../../../etc/passwd",
            )
        self.assertIn("invalid --emmc-dev", str(ctx_trav.exception))

        # 3) Create snapshot A, then refuse clobbering snapshot_manifest.json with snapshot B
        res_a = RB.run_snapshot(
            source_bion=src_a,
            snapshot_dir=snaps,
            curator_package_id="pkg-a",
            slot_dir=slots,
            sys_block_root=root / "no_sys",
            allow_missing_emmc_dev=True,
        )
        with self.assertRaises(RB.RollbackError) as ctx_clobber:
            RB.run_snapshot(
                source_bion=src_b,
                snapshot_dir=snaps,
                curator_package_id="pkg-b",
                slot_dir=slots,
                sys_block_root=root / "no_sys",
                allow_missing_emmc_dev=True,
            )
        self.assertIn("refusing to clobber", str(ctx_clobber.exception))
        # Ensure zero orphan 0444 .bion left behind for src_b on clobber refusal
        bion_files = sorted(p.name for p in snaps.glob("*.bion"))
        self.assertEqual(len(bion_files), 1)

        # 4) --expect-curator-package-id mismatch must fail closed
        m_path = Path(res_a["manifest_path"])
        with self.assertRaises(RB.RollbackError) as ctx_pkg:
            RB.run_rollback(
                manifest_path=m_path,
                slot_dir=slots,
                approve_manifest=root / "approve.manifest",
                quarantine_slots=root / "quarantine",
                expect_curator_package_id="pkg-wrong",
                sys_block_root=root / "no_sys",
                allow_missing_emmc_dev=True,
            )
        self.assertIn("curator_package_id mismatch", str(ctx_pkg.exception))

        # 5) Spoofed approve_script printing RESTORE_OK without writing matching SHA-256 on disk must fail
        spoof_slot = slots / "slot_a.bion"
        spoof_slot.write_bytes(b"TAMPERED_SLOT_DATA")
        spoof_script = root / "spoof_approve.sh"
        exp_sha = res_a["manifest"]["snapshot_sha256"]
        spoof_script.write_text(
            f"#!/usr/bin/env bash\necho \"RESTORE_OK generation=1 sha256={exp_sha} slot={spoof_slot}\"\n",
            encoding="utf-8",
        )
        with self.assertRaises(RB.RollbackError) as ctx_spoof:
            RB.run_rollback(
                manifest_path=m_path,
                slot_dir=slots,
                approve_manifest=root / "approve.manifest",
                quarantine_slots=root / "quarantine",
                approve_script=spoof_script,
                sys_block_root=root / "no_sys",
                allow_missing_emmc_dev=True,
            )
        self.assertIn("on-disk SHA-256 mismatch", str(ctx_spoof.exception))


    def test_review_fix2_utf8_exec_bin_and_watchdog_binding(self) -> None:
        root = self._make_non_tmp_dir()
        src_a = root / "src_a.bion"
        src_a.write_bytes(b"BION_FIX2_PAYLOAD_001")
        snaps = root / "snaps"
        slots = root / "slots"
        slots.mkdir()

        # 1) /tmp or symlink bion_inspect_bin must fail closed
        with self.assertRaises(RB.RollbackError) as ctx_tmp_bin:
            RB.run_snapshot(
                source_bion=src_a,
                snapshot_dir=snaps,
                curator_package_id="pkg-fix2",
                slot_dir=slots,
                bion_inspect_bin="/tmp/fake_bion_inspect",
                sys_block_root=root / "no_sys",
                allow_missing_emmc_dev=True,
            )
        self.assertIn("/tmp", str(ctx_tmp_bin.exception))

        real_bin = self._make_stub_harness(root)
        sym_bin = root / "sym_bin.sh"
        sym_bin.symlink_to(real_bin)
        with self.assertRaises(RB.RollbackError) as ctx_sym_bin:
            RB.run_snapshot(
                source_bion=src_a,
                snapshot_dir=snaps,
                curator_package_id="pkg-fix2",
                slot_dir=slots,
                bion_inspect_bin=str(sym_bin),
                sys_block_root=root / "no_sys",
                allow_missing_emmc_dev=True,
            )
        self.assertIn("symlink", str(ctx_sym_bin.exception).lower())

        res = RB.run_snapshot(
            source_bion=src_a,
            snapshot_dir=snaps,
            curator_package_id="pkg-fix2",
            slot_dir=slots,
            sys_block_root=root / "no_sys",
            allow_missing_emmc_dev=True,
        )
        m_path = Path(res["manifest_path"])

        # 2) Non-UTF-8 watchdog JSON must raise RollbackError (EXIT_GATE_FAIL=3), not UnicodeDecodeError
        bad_utf8 = root / "bad_watchdog.json"
        bad_utf8.write_bytes(b"\xff\xfe\xfd")
        with self.assertRaises(RB.RollbackError) as ctx_utf8:
            RB.run_rollback(
                manifest_path=m_path,
                slot_dir=slots,
                approve_manifest=root / "approve.manifest",
                quarantine_slots=root / "quarantine",
                watchdog_json=bad_utf8,
                sys_block_root=root / "no_sys",
                allow_missing_emmc_dev=True,
            )
        self.assertEqual(ctx_utf8.exception.exit_code, RB.EXIT_GATE_FAIL)

        # 3) Mismatched curator_package_id / snapshot_sha256 in watchdog JSON must fail closed
        wd_bad_pkg = root / "wd_bad_pkg.json"
        wd_bad_pkg.write_text(
            json.dumps({"verdict": "PROMOTE_KEEP", "curator_package_id": "pkg-other"}),
            encoding="utf-8",
        )
        with self.assertRaises(RB.RollbackError) as ctx_wd_pkg:
            RB.run_rollback(
                manifest_path=m_path,
                slot_dir=slots,
                approve_manifest=root / "approve.manifest",
                quarantine_slots=root / "quarantine",
                watchdog_json=wd_bad_pkg,
                sys_block_root=root / "no_sys",
                allow_missing_emmc_dev=True,
            )
        self.assertIn("watchdog curator_package_id mismatch", str(ctx_wd_pkg.exception))

        wd_bad_sha = root / "wd_bad_sha.json"
        wd_bad_sha.write_text(
            json.dumps({"verdict": "PROMOTE_KEEP", "snapshot_sha256": "0" * 64}),
            encoding="utf-8",
        )
        with self.assertRaises(RB.RollbackError) as ctx_wd_sha:
            RB.run_rollback(
                manifest_path=m_path,
                slot_dir=slots,
                approve_manifest=root / "approve.manifest",
                quarantine_slots=root / "quarantine",
                watchdog_json=wd_bad_sha,
                sys_block_root=root / "no_sys",
                allow_missing_emmc_dev=True,
            )
        self.assertIn("watchdog snapshot_sha256 mismatch", str(ctx_wd_sha.exception))

        # 4) /tmp harness_bin must fail closed before invoking approve_genome.sh
        with self.assertRaises(RB.RollbackError) as ctx_hb:
            RB.run_rollback(
                manifest_path=m_path,
                slot_dir=slots,
                approve_manifest=root / "approve.manifest",
                quarantine_slots=root / "quarantine",
                harness_bin="/tmp/fake_harness",
                sys_block_root=root / "no_sys",
                allow_missing_emmc_dev=True,
            )
        self.assertIn("/tmp", str(ctx_hb.exception))

if __name__ == "__main__":
    unittest.main(verbosity=2)
