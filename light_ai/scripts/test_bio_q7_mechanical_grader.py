#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for light_ai/scripts/bio_q7_mechanical_grader.py (non-/tmp scratch)."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import unittest
from typing import Optional, Tuple
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bio_q7_mechanical_grader as grader  # noqa: E402


def _make_trials(
    prefix: str,
    n_total: int,
    n_correct: int,
    n_choices: int = 4,
    *,
    situations: tuple = (),
) -> list:
    trials = []
    for idx in range(n_total):
        gold = idx % n_choices
        pred = gold if idx < n_correct else (gold + 1) % n_choices
        rec = {
            "trial_id": f"{prefix}_{idx:04d}",
            "gold_choice": gold,
            "pred_choice": pred,
        }
        if situations:
            rec["situation_id"] = situations[idx % len(situations)]
        trials.append(rec)
    return trials


def _default_prereg_thresholds() -> dict:
    return {
        "n_choices": 4,
        "min_trials": 40,
        "pass_accuracy": 0.75,
        "max_shuffled_accuracy": 0.35,
        "min_shuffled_margin": 0.40,
        "min_ood_trials": 40,
        "min_ood_ci_low": 0.60,
        "min_post_ewc_plasticity": 0.15,
        "max_bio_time_sec": 3600.0,
    }


def _valid_payload(prereg_sha: str, thresholds: Optional[dict] = None) -> dict:
    spec = dict(_default_prereg_thresholds() if thresholds is None else thresholds)
    spec["prereg_spec_sha256"] = prereg_sha
    return {
        "schema_version": grader.INPUT_SCHEMA_VERSION,
        "prereg_spec": spec,
        "exam_trials": _make_trials("exam", 40, 34, 4),  # 0.85
        "shuffled_trials": _make_trials("shuf", 40, 10, 4),  # 0.25 (margin 0.60)
        "ood_trials": _make_trials(
            "ood", 40, 32, 4, situations=("room_echo", "pitch_shift")
        ),  # 0.80, Wilson CI low ~0.652
        "metrics": {
            "post_ewc_plasticity_score": 0.28,
            "bio_time_sec": 1800.0,
            "wall_time_sec": 420.5,
        },
    }


class TestBioQ7MechanicalGrader(unittest.TestCase):
    def setUp(self) -> None:
        self._scratch_base = SCRIPT_DIR / ".tmp_test_q7_grader"
        self._scratch_base.mkdir(parents=True, exist_ok=True)
        self._tmpdir = Path(tempfile.mkdtemp(prefix="run_", dir=str(self._scratch_base)))
        self._prereg_file, self._prereg_sha = self._write_prereg_file(
            _default_prereg_thresholds(), "prereg_spec.json"
        )
        self._canonical_sha = grader.canonical_prereg_spec_sha256(_default_prereg_thresholds())
        self._fake_sys_block = self._tmpdir / "sys_block"
        self._fake_sys_block.mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)
        try:
            if self._scratch_base.exists() and not any(self._scratch_base.iterdir()):
                self._scratch_base.rmdir()
        except OSError:
            pass

    def _write_prereg_file(self, thresholds: dict, name: str) -> Tuple[Path, str]:
        p = self._tmpdir / name
        raw = (json.dumps(thresholds, indent=2, sort_keys=True) + "\n").encode("utf-8")
        p.write_bytes(raw)
        return p, hashlib.sha256(raw).hexdigest()

    def _write_input(self, payload: dict, name: str = "eval_input.json") -> Path:
        p = self._tmpdir / name
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p

    def test_all_four_gates_pass_and_write_canonical_sidecar(self) -> None:
        inp = self._write_input(_valid_payload(self._prereg_sha))
        out = self._tmpdir / "q7_report.json"
        rc = grader.main(
            [
                "--input",
                str(inp),
                "--output",
                str(out),
                "--prereg-spec-file",
                str(self._prereg_file),
                "--sys-block-root",
                str(self._fake_sys_block),
                "--allow-missing-emmc-dev",
            ],
            clock_fn=lambda: "2026-12-31T12:00:00Z",
        )
        self.assertEqual(rc, grader.EXIT_OK)
        self.assertTrue(out.exists())
        sidecar = Path(f"{out}.sha256")
        self.assertTrue(sidecar.exists())
        self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o644)
        self.assertEqual(stat.S_IMODE(sidecar.stat().st_mode), 0o644)

        raw = out.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        self.assertEqual(sidecar.read_text(encoding="utf-8"), f"{digest}  {out.name}\n")

        report = json.loads(raw.decode("utf-8"))
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["failed_gates"], [])
        self.assertEqual(report["generated_at_utc"], "2026-12-31T12:00:00Z")
        self.assertEqual(
            set(report["gates"]["gate3_ood_generalization"]["per_situation"].keys()),
            {"pitch_shift", "room_echo"},
        )

    def test_gate1_accuracy_and_min_trials_failures(self) -> None:
        low_acc = _valid_payload(self._prereg_sha)
        low_acc["exam_trials"] = _make_trials("exam", 40, 28, 4)  # 0.70 < 0.75
        inp = self._write_input(low_acc, "low_acc.json")
        out = self._tmpdir / "low_acc_out.json"
        rc = grader.main(
            [
                "--input",
                str(inp),
                "--output",
                str(out),
                "--prereg-spec-file",
                str(self._prereg_file),
                "--sys-block-root",
                str(self._fake_sys_block),
                "--allow-missing-emmc-dev",
            ]
        )
        self.assertEqual(rc, grader.EXIT_FAIL)
        rep = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertIn("gate1_forced_choice_exam", rep["failed_gates"])

        too_few = _valid_payload(self._prereg_sha)
        too_few["exam_trials"] = _make_trials("exam", 20, 18, 4)  # 20 < 40
        inp2 = self._write_input(too_few, "too_few.json")
        out2 = self._tmpdir / "too_few_out.json"
        rc2 = grader.main(
            [
                "--input",
                str(inp2),
                "--output",
                str(out2),
                "--prereg-spec-file",
                str(self._prereg_file),
                "--sys-block-root",
                str(self._fake_sys_block),
                "--allow-missing-emmc-dev",
            ]
        )
        self.assertEqual(rc2, grader.EXIT_FAIL)
        rep2 = json.loads(out2.read_text(encoding="utf-8"))
        self.assertIn("gate1_forced_choice_exam", rep2["failed_gates"])

    def test_gate2_shuffled_control_and_margin_failures(self) -> None:
        leak = _valid_payload(self._prereg_sha)
        leak["shuffled_trials"] = _make_trials("shuf", 40, 20, 4)  # 0.50 > 0.35
        inp = self._write_input(leak, "leak.json")
        out = self._tmpdir / "leak_out.json"
        rc = grader.main(
            [
                "--input",
                str(inp),
                "--output",
                str(out),
                "--prereg-spec-file",
                str(self._prereg_file),
                "--sys-block-root",
                str(self._fake_sys_block),
                "--allow-missing-emmc-dev",
            ]
        )
        self.assertEqual(rc, grader.EXIT_FAIL)
        rep = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(rep["failed_gates"], ["gate2_shuffled_label_control"])

        tight_thresholds = _default_prereg_thresholds()
        tight_thresholds["min_shuffled_margin"] = 0.45
        tight_prereg_file, tight_prereg_sha = self._write_prereg_file(
            tight_thresholds, "prereg_tight_margin.json"
        )
        tight_margin = _valid_payload(tight_prereg_sha, tight_thresholds)
        tight_margin["exam_trials"] = _make_trials("exam", 40, 30, 4)  # 0.75
        tight_margin["shuffled_trials"] = _make_trials("shuf", 40, 14, 4)  # 0.35, margin 0.40 < 0.45
        inp2 = self._write_input(tight_margin, "margin.json")
        out2 = self._tmpdir / "margin_out.json"
        rc2 = grader.main(
            [
                "--input",
                str(inp2),
                "--output",
                str(out2),
                "--prereg-spec-file",
                str(tight_prereg_file),
                "--sys-block-root",
                str(self._fake_sys_block),
                "--allow-missing-emmc-dev",
            ]
        )
        self.assertEqual(rc2, grader.EXIT_FAIL)
        rep2 = json.loads(out2.read_text(encoding="utf-8"))
        self.assertEqual(rep2["failed_gates"], ["gate2_shuffled_label_control"])

    def test_gate3_wilson_ci_reference_and_ood_failure(self) -> None:
        lo80, hi80 = grader.wilson_95_ci(80, 100)
        self.assertAlmostEqual(lo80, 0.71117, places=4)
        self.assertAlmostEqual(hi80, 0.86664, places=4)
        lo0, hi0 = grader.wilson_95_ci(0, 10)
        self.assertEqual(lo0, 0.0)
        self.assertAlmostEqual(hi0, 0.27754, places=4)
        lo10, hi10 = grader.wilson_95_ci(10, 10)
        self.assertAlmostEqual(lo10, 0.72246, places=4)
        self.assertEqual(hi10, 1.0)

        low_ood = _valid_payload(self._prereg_sha)
        low_ood["ood_trials"] = _make_trials("ood", 40, 26, 4, situations=("s1", "s2"))
        inp = self._write_input(low_ood, "low_ood.json")
        out = self._tmpdir / "low_ood_out.json"
        rc = grader.main(
            [
                "--input",
                str(inp),
                "--output",
                str(out),
                "--prereg-spec-file",
                str(self._prereg_file),
                "--sys-block-root",
                str(self._fake_sys_block),
                "--allow-missing-emmc-dev",
            ]
        )
        self.assertEqual(rc, grader.EXIT_FAIL)
        rep = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(rep["failed_gates"], ["gate3_ood_generalization"])

    def test_gate4_post_ewc_rigidity_and_bio_time_budget_failures(self) -> None:
        frozen = _valid_payload(self._prereg_sha)
        frozen["metrics"]["post_ewc_plasticity_score"] = 0.04  # dead-zone < 0.15
        inp = self._write_input(frozen, "frozen.json")
        out = self._tmpdir / "frozen_out.json"
        rc = grader.main(
            [
                "--input",
                str(inp),
                "--output",
                str(out),
                "--prereg-spec-file",
                str(self._prereg_file),
                "--sys-block-root",
                str(self._fake_sys_block),
                "--allow-missing-emmc-dev",
            ]
        )
        self.assertEqual(rc, grader.EXIT_FAIL)
        rep = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(rep["failed_gates"], ["gate4_post_ewc_plasticity_and_budget"])

        over_budget = _valid_payload(self._prereg_sha)
        over_budget["metrics"]["bio_time_sec"] = 4200.0  # > 3600.0
        inp2 = self._write_input(over_budget, "over_budget.json")
        out2 = self._tmpdir / "over_budget_out.json"
        rc2 = grader.main(
            [
                "--input",
                str(inp2),
                "--output",
                str(out2),
                "--prereg-spec-file",
                str(self._prereg_file),
                "--sys-block-root",
                str(self._fake_sys_block),
                "--allow-missing-emmc-dev",
            ]
        )
        self.assertEqual(rc2, grader.EXIT_FAIL)
        rep2 = json.loads(out2.read_text(encoding="utf-8"))
        self.assertEqual(rep2["failed_gates"], ["gate4_post_ewc_plasticity_and_budget"])

    def test_schema_validation_and_strict_json_fail_closed(self) -> None:
        # Duplicate trial_id
        dup = _valid_payload(self._canonical_sha)
        dup["exam_trials"][1]["trial_id"] = dup["exam_trials"][0]["trial_id"]
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(self._write_input(dup, "dup.json")),
                    "--prereg-spec-sha256",
                    self._canonical_sha,
                    "--dry-run",
                ]
            ),
            grader.EXIT_ERROR,
        )

        # Out-of-range choice
        oob = _valid_payload(self._canonical_sha)
        oob["exam_trials"][0]["pred_choice"] = 4
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(self._write_input(oob, "oob.json")),
                    "--prereg-spec-sha256",
                    self._canonical_sha,
                    "--dry-run",
                ]
            ),
            grader.EXIT_ERROR,
        )

        # Exam / OOD trial_id overlap
        ov = _valid_payload(self._canonical_sha)
        ov["ood_trials"][0]["trial_id"] = ov["exam_trials"][0]["trial_id"]
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(self._write_input(ov, "ov.json")),
                    "--prereg-spec-sha256",
                    self._canonical_sha,
                    "--dry-run",
                ]
            ),
            grader.EXIT_ERROR,
        )

        # Prereg spec sha mismatch
        mismatch = _valid_payload("0" * 64)
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(self._write_input(mismatch, "mis.json")),
                    "--prereg-spec-file",
                    str(self._prereg_file),
                    "--dry-run",
                ]
            ),
            grader.EXIT_ERROR,
        )

        # Bool where number expected
        bool_metric = _valid_payload(self._canonical_sha)
        bool_metric["metrics"]["post_ewc_plasticity_score"] = True
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(self._write_input(bool_metric, "bool.json")),
                    "--prereg-spec-sha256",
                    self._canonical_sha,
                    "--dry-run",
                ]
            ),
            grader.EXIT_ERROR,
        )

        # NaN and duplicate JSON keys
        nan_file = self._tmpdir / "nan.json"
        nan_file.write_text('{"schema_version": "bio_q7_eval_input_v1", "x": NaN}', encoding="utf-8")
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(nan_file),
                    "--prereg-spec-sha256",
                    self._canonical_sha,
                    "--dry-run",
                ]
            ),
            grader.EXIT_ERROR,
        )

        dup_key_file = self._tmpdir / "dup_key.json"
        dup_key_file.write_text(
            '{"schema_version": "bio_q7_eval_input_v1", "schema_version": "bio_q7_eval_input_v1"}',
            encoding="utf-8",
        )
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(dup_key_file),
                    "--prereg-spec-sha256",
                    self._canonical_sha,
                    "--dry-run",
                ]
            ),
            grader.EXIT_ERROR,
        )

    def test_safety_guards_tmp_symlink_emmc_and_dry_run(self) -> None:
        inp = self._write_input(_valid_payload(self._canonical_sha))

        # /tmp output rejected
        rc_tmp = grader.main(
            [
                "--input",
                str(inp),
                "--output",
                "/tmp/q7_forbidden.json",
                "--prereg-spec-sha256",
                self._canonical_sha,
            ]
        )
        self.assertEqual(rc_tmp, grader.EXIT_ERROR)

        # Symlink input rejected
        sym_inp = self._tmpdir / "sym_input.json"
        sym_inp.symlink_to(inp)
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(sym_inp),
                    "--prereg-spec-sha256",
                    self._canonical_sha,
                    "--dry-run",
                ]
            ),
            grader.EXIT_ERROR,
        )

        # eMMC major match rejected
        out_dir_major = os.major(os.stat(str(self._tmpdir)).st_dev)
        emmc_dir = self._fake_sys_block / "mmcblk0"
        emmc_dir.mkdir()
        (emmc_dir / "dev").write_text(f"{out_dir_major}:0\n", encoding="utf-8")
        blocked_out = self._tmpdir / "blocked_emmc.json"
        rc_emmc = grader.main(
            [
                "--input",
                str(inp),
                "--output",
                str(blocked_out),
                "--prereg-spec-sha256",
                self._canonical_sha,
                "--sys-block-root",
                str(self._fake_sys_block),
            ]
        )
        self.assertEqual(rc_emmc, grader.EXIT_ERROR)
        self.assertFalse(blocked_out.exists())

        # --dry-run prints canonical JSON to stdout and writes nothing
        dry_out = self._tmpdir / "should_not_exist.json"
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc_dry = grader.main(
                [
                    "--input",
                    str(inp),
                    "--output",
                    str(dry_out),
                    "--prereg-spec-sha256",
                    self._canonical_sha,
                    "--dry-run",
                ],
                clock_fn=lambda: "2026-12-31T12:00:00Z",
            )
        self.assertEqual(rc_dry, grader.EXIT_OK)
        self.assertFalse(dry_out.exists())
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["verdict"], "PASS")

    def test_paired_write_no_partial_on_sidecar_dir_and_exact_fraction_tie(self) -> None:
        tie_thresholds = _default_prereg_thresholds()
        tie_thresholds["min_trials"] = 10
        tie_thresholds["pass_accuracy"] = 0.70
        tie_thresholds["max_shuffled_accuracy"] = 0.30
        tie_thresholds["min_shuffled_margin"] = 0.40
        tie_sha = grader.canonical_prereg_spec_sha256(tie_thresholds)
        tie = _valid_payload(tie_sha, tie_thresholds)
        tie["exam_trials"] = _make_trials("exam", 10, 7, 4)
        tie["shuffled_trials"] = _make_trials("shuf", 10, 3, 4)
        inp_tie = self._write_input(tie, "tie.json")
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(inp_tie),
                    "--prereg-spec-sha256",
                    tie_sha,
                    "--dry-run",
                ]
            ),
            grader.EXIT_OK,
        )

        out_pair = self._tmpdir / "pair_report.json"
        Path(f"{out_pair}.sha256").mkdir()
        rc_pair = grader.main(
            [
                "--input",
                str(inp_tie),
                "--output",
                str(out_pair),
                "--prereg-spec-sha256",
                tie_sha,
                "--sys-block-root",
                str(self._fake_sys_block),
                "--allow-missing-emmc-dev",
            ]
        )
        self.assertEqual(rc_pair, grader.EXIT_ERROR)
        self.assertFalse(out_pair.exists())

        rc_req = grader.main(
            [
                "--input",
                str(inp_tie),
                "--output",
                str(self._tmpdir / "req_emmc.json"),
                "--sys-block-root",
                str(self._fake_sys_block),
                "--prereg-spec-sha256",
                tie_sha,
                "--require-emmc-check",
            ]
        )
        self.assertEqual(rc_req, grader.EXIT_ERROR)

        empty_arr = _valid_payload(self._canonical_sha)
        empty_arr["exam_trials"] = []
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(self._write_input(empty_arr, "empty.json")),
                    "--prereg-spec-sha256",
                    self._canonical_sha,
                    "--dry-run",
                ]
            ),
            grader.EXIT_ERROR,
        )

    def test_review_fix1_fail_closed_prereg_emmc_overflow_and_same_path(self) -> None:
        inp = self._write_input(_valid_payload(self._canonical_sha), "fix1_in.json")
        out = self._tmpdir / "fix1_out.json"

        # 1) Missing external preregistration pin must fail closed (EXIT_ERROR)
        self.assertEqual(
            grader.main(["--input", str(inp), "--dry-run"]),
            grader.EXIT_ERROR,
        )

        # 2) Missing eMMC sysfs descriptor must fail closed by default (no --allow-missing-emmc-dev)
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(inp),
                    "--output",
                    str(out),
                    "--prereg-spec-sha256",
                    self._canonical_sha,
                    "--sys-block-root",
                    str(self._fake_sys_block),
                ]
            ),
            grader.EXIT_ERROR,
        )
        self.assertFalse(out.exists())

        # 3) Unbounded JSON integer (10**400) must return EXIT_ERROR (2), never EXIT_FAIL (1)
        huge_payload = _valid_payload(self._canonical_sha)
        huge_payload["metrics"]["bio_time_sec"] = 10**400
        huge_in = self._write_input(huge_payload, "huge_int.json")
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(huge_in),
                    "--prereg-spec-sha256",
                    self._canonical_sha,
                    "--dry-run",
                ]
            ),
            grader.EXIT_ERROR,
        )

        # 4) --output == --input must be rejected
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(inp),
                    "--output",
                    str(inp),
                    "--prereg-spec-sha256",
                    self._canonical_sha,
                    "--sys-block-root",
                    str(self._fake_sys_block),
                    "--allow-missing-emmc-dev",
                ]
            ),
            grader.EXIT_ERROR,
        )

    def test_review_fix2_b1_prereg_threshold_authentication(self) -> None:
        # B1.1: Changed threshold in input under unchanged --prereg-spec-file SHA -> EXIT_ERROR
        tampered = _valid_payload(self._prereg_sha)
        tampered["prereg_spec"]["pass_accuracy"] = 0.50
        tampered["exam_trials"] = _make_trials("exam", 40, 28, 4)  # 0.70
        tampered_in = self._write_input(tampered, "tampered_file_mode.json")
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(tampered_in),
                    "--prereg-spec-file",
                    str(self._prereg_file),
                    "--dry-run",
                ]
            ),
            grader.EXIT_ERROR,
        )

        # B1.2: Prereg file missing thresholds -> EXIT_ERROR
        empty_prereg = self._tmpdir / "empty_prereg.json"
        empty_prereg.write_bytes(b'{"study":"aurora_gen0_q7"}\n')
        empty_sha = hashlib.sha256(empty_prereg.read_bytes()).hexdigest()
        inp_for_empty = self._write_input(_valid_payload(empty_sha), "for_empty_prereg.json")
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(inp_for_empty),
                    "--prereg-spec-file",
                    str(empty_prereg),
                    "--dry-run",
                ]
            ),
            grader.EXIT_ERROR,
        )

        # B1.2b: Prereg file with empty JSON object (missing required threshold keys) -> EXIT_ERROR
        blank_prereg = self._tmpdir / "blank_prereg.json"
        blank_prereg.write_bytes(b"{}\n")
        blank_sha = hashlib.sha256(blank_prereg.read_bytes()).hexdigest()
        inp_for_blank = self._write_input(_valid_payload(blank_sha), "for_blank_prereg.json")
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(inp_for_blank),
                    "--prereg-spec-file",
                    str(blank_prereg),
                    "--dry-run",
                ]
            ),
            grader.EXIT_ERROR,
        )

        # B1.3: Input omitting prereg_spec grades directly from --prereg-spec-file
        no_embedded = _valid_payload(self._prereg_sha)
        del no_embedded["prereg_spec"]
        no_embedded_in = self._write_input(no_embedded, "no_embedded_spec.json")
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = grader.main(
                [
                    "--input",
                    str(no_embedded_in),
                    "--prereg-spec-file",
                    str(self._prereg_file),
                    "--dry-run",
                ]
            )
        self.assertEqual(rc, grader.EXIT_OK)
        rep = json.loads(buf.getvalue())
        self.assertEqual(rep["prereg_spec_sha256"], self._prereg_sha)

        # B1.4: SHA-only mode rejects tampered threshold under unchanged SHA
        tampered_sha_only = _valid_payload(self._canonical_sha)
        tampered_sha_only["prereg_spec"]["pass_accuracy"] = 0.50
        tampered_sha_in = self._write_input(tampered_sha_only, "tampered_sha_only.json")
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(tampered_sha_in),
                    "--prereg-spec-sha256",
                    self._canonical_sha,
                    "--dry-run",
                ]
            ),
            grader.EXIT_ERROR,
        )

        # B1.5: Mismatch between --prereg-spec-file and --prereg-spec-sha256 -> EXIT_ERROR
        valid_in = self._write_input(_valid_payload(self._prereg_sha), "pin_mismatch.json")
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(valid_in),
                    "--prereg-spec-file",
                    str(self._prereg_file),
                    "--prereg-spec-sha256",
                    "0" * 64,
                    "--dry-run",
                ]
            ),
            grader.EXIT_ERROR,
        )

    def test_review_fix2_n1_n2_n3_n4_hardening(self) -> None:
        inp = self._write_input(_valid_payload(self._prereg_sha), "n_test_in.json")

        # N1: --output == --prereg-spec-file rejected
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(inp),
                    "--output",
                    str(self._prereg_file),
                    "--prereg-spec-file",
                    str(self._prereg_file),
                    "--sys-block-root",
                    str(self._fake_sys_block),
                    "--allow-missing-emmc-dev",
                ]
            ),
            grader.EXIT_ERROR,
        )

        # N1: hardlink to --prereg-spec-file rejected via samefile
        hardlink_out = self._tmpdir / "hardlink_prereg.json"
        os.link(str(self._prereg_file), str(hardlink_out))
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(inp),
                    "--output",
                    str(hardlink_out),
                    "--prereg-spec-file",
                    str(self._prereg_file),
                    "--sys-block-root",
                    str(self._fake_sys_block),
                    "--allow-missing-emmc-dev",
                ]
            ),
            grader.EXIT_ERROR,
        )

        # N1: sidecar collision with --prereg-spec-file rejected
        sidecar_prereg = self._tmpdir / "report_collide.json.sha256"
        sidecar_prereg.write_bytes(self._prereg_file.read_bytes())
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(inp),
                    "--output",
                    str(self._tmpdir / "report_collide.json"),
                    "--prereg-spec-file",
                    str(sidecar_prereg),
                    "--sys-block-root",
                    str(self._fake_sys_block),
                    "--allow-missing-emmc-dev",
                ]
            ),
            grader.EXIT_ERROR,
        )

        # N2: failure on second os.replace cleans up newly created output
        out_fail_replace = self._tmpdir / "fail_second_replace.json"
        real_replace = os.replace
        calls = {"n": 0}

        def _fail_second_replace(src: str, dst: str) -> None:
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("injected second replace failure")
            real_replace(src, dst)

        with mock.patch("os.replace", side_effect=_fail_second_replace):
            rc_rep = grader.main(
                [
                    "--input",
                    str(inp),
                    "--output",
                    str(out_fail_replace),
                    "--prereg-spec-file",
                    str(self._prereg_file),
                    "--sys-block-root",
                    str(self._fake_sys_block),
                    "--allow-missing-emmc-dev",
                ]
            )
        self.assertEqual(rc_rep, grader.EXIT_ERROR)
        self.assertFalse(out_fail_replace.exists())

        # N3: min_ood_ci_low <= chance (1/n_choices = 0.25) rejected
        bad_ood = _default_prereg_thresholds()
        bad_ood["min_ood_ci_low"] = 0.25
        bad_ood_file, bad_ood_sha = self._write_prereg_file(bad_ood, "bad_ood_ci.json")
        bad_ood_in = self._write_input(_valid_payload(bad_ood_sha, bad_ood), "bad_ood_in.json")
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(bad_ood_in),
                    "--prereg-spec-file",
                    str(bad_ood_file),
                    "--dry-run",
                ]
            ),
            grader.EXIT_ERROR,
        )

        # N4: unknown keys in prereg_spec, metrics, and root rejected
        bad_spec_file = self._tmpdir / "unknown_spec_key.json"
        bad_spec_obj = _default_prereg_thresholds()
        bad_spec_obj["min_shuffled_trial"] = 40  # typo
        bad_spec_file.write_text(json.dumps(bad_spec_obj), encoding="utf-8")
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(inp),
                    "--prereg-spec-file",
                    str(bad_spec_file),
                    "--dry-run",
                ]
            ),
            grader.EXIT_ERROR,
        )

        bad_metrics = _valid_payload(self._prereg_sha)
        bad_metrics["metrics"]["extra_metric"] = 1.0
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(self._write_input(bad_metrics, "bad_metrics.json")),
                    "--prereg-spec-file",
                    str(self._prereg_file),
                    "--dry-run",
                ]
            ),
            grader.EXIT_ERROR,
        )

        bad_root = _valid_payload(self._prereg_sha)
        bad_root["unexpected_top_key"] = 123
        self.assertEqual(
            grader.main(
                [
                    "--input",
                    str(self._write_input(bad_root, "bad_root.json")),
                    "--prereg-spec-file",
                    str(self._prereg_file),
                    "--dry-run",
                ]
            ),
            grader.EXIT_ERROR,
        )


if __name__ == "__main__":
    unittest.main()
