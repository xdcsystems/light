#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Deterministic invariant tests for config/training/phase0..phase7*.ini (P2b)."""

import configparser
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = REPO_ROOT / "config" / "training"

EXPECTED_INIS = (
    "phase0_homeostasis.ini",
    "phase1_retina.ini",
    "phase2_curator.ini",
    "phase3a_ei_settle.ini",
    "phase3b_unimodal_sdr.ini",
    "phase4_crossmodal_sts_atl.ini",
    "phase5_pbwm_attention.ini",
    "phase6_voice_dialogue_curiosity.ini",
    "phase7_sleep_retention.ini",
)

BANNED_TOKENS = ("whisper", "wavlm")


class TrainingInisP2bTest(unittest.TestCase):
    def test_all_nine_inis_present_ascii_and_valid(self) -> None:
        for name in EXPECTED_INIS:
            path = TRAINING_DIR / name
            self.assertTrue(path.is_file(), f"missing {name}")
            self.assertFalse(path.is_symlink(), f"symlink forbidden: {name}")

            raw = path.read_bytes()
            self.assertTrue(all(b < 128 for b in raw), f"non-ASCII byte in {name}")
            text = raw.decode("ascii")
            for idx, line in enumerate(text.splitlines(), start=1):
                self.assertLessEqual(len(line), 140, f"{name}:{idx} exceeds 140 chars")

            lower = text.lower()
            for tok in BANNED_TOKENS:
                self.assertNotIn(tok, lower, f"banned token {tok} in {name}")

            cp = configparser.ConfigParser(interpolation=None, strict=True)
            cp.read_string(text)
            self.assertIn("training", cp, f"missing [training] in {name}")
            self.assertIn("hard_abort", cp, f"missing [hard_abort] in {name}")

            tr = cp["training"]
            ha = cp["hard_abort"]

            phase = int(tr["phase"])
            ticks = int(tr["target_ticks"])
            dt_ms = float(tr["dt_ms"])
            fused_k = int(tr["fused_k"])
            da_gate = int(tr["da_stdp_gate"])
            sleep_cycles = int(tr["run_sleep_cycles"])
            zero_abort = float(ha["zero_hz_abort_sec"])
            high_abort = float(ha["high_hz_abort_sec"])
            rss_limit = int(ha["rss_limit_bytes"])

            self.assertGreaterEqual(phase, 0)
            self.assertLessEqual(phase, 7)
            self.assertGreater(ticks, 0)
            self.assertLess(ticks, 1 << 32)
            self.assertGreater(fused_k, 0)
            self.assertLessEqual(fused_k, 64)
            self.assertEqual(ticks % fused_k, 0, f"{name}: target_ticks not multiple of fused_k")
            self.assertGreaterEqual(sleep_cycles, 0)
            self.assertEqual(rss_limit, 1048576000, f"{name}: rss_limit_bytes must be 1000 MiB")

            session_bio_sec = ticks * dt_ms * 1e-3
            self.assertGreater(session_bio_sec, zero_abort, f"{name}: session <= zero_hz_abort_sec")
            self.assertGreater(session_bio_sec, high_abort, f"{name}: session <= high_hz_abort_sec")

            if name in ("phase1_retina.ini", "phase2_curator.ini"):
                self.assertGreaterEqual(ticks, 4000000, f"{name}: target_ticks too small for 0.04 shift")
                self.assertEqual(da_gate, 1)
                self.assertGreaterEqual(sleep_cycles, 1)
            if name == "phase3a_ei_settle.ini":
                self.assertEqual(da_gate, 0)
            if name in (
                "phase3b_unimodal_sdr.ini",
                "phase4_crossmodal_sts_atl.ini",
                "phase5_pbwm_attention.ini",
                "phase6_voice_dialogue_curiosity.ini",
            ):
                self.assertEqual(da_gate, 1)
                self.assertGreaterEqual(sleep_cycles, 1)
            if name == "phase7_sleep_retention.ini":
                self.assertEqual(da_gate, 0)
                self.assertGreaterEqual(sleep_cycles, 1)


if __name__ == "__main__":
    unittest.main()
