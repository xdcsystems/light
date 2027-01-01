#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for standalone PR-SPEECH-00c2 manifest packer (K-51 / W1-2b)."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import stat
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from typing import Optional
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import pack_speech_00c2_manifest as PACKER  # noqa: E402
import speech_00c2_hearing_bench as BENCH_C2  # noqa: E402


def _write_clean_wav(
    path: Path,
    *,
    duration_sec: float,
    freq_hz: float = 220.0,
    amp: float = 0.40,
    sr: int = 16000,
    n_ch: int = 1,
    sw: int = 2,
    clip: bool = False,
    noisy: bool = False,
) -> str:
    n = int(round(duration_sec * sr))
    samples: list[int] = []
    # Keep first/last 25% quiet so active-vs-noise-floor SNR is high unless noisy=True.
    q = n // 4
    for i in range(n):
        t = i / float(sr)
        if noisy:
            val = 0.30 * math.sin(2.0 * math.pi * (freq_hz + (i % 7) * 53.0) * t)
        elif i < q or i >= n - q:
            val = 0.002 * math.sin(2.0 * math.pi * 110.0 * t)
        else:
            val = amp * math.sin(2.0 * math.pi * freq_hz * t)
            if clip:
                val = 1.0 if val >= 0 else -1.0
        s = int(max(-32768, min(32767, round(val * 32767.0))))
        samples.append(s)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = struct.pack(f"<{len(samples)}h", *samples)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_ch)
        wf.setsampwidth(sw)
        wf.setframerate(sr)
        wf.writeframes(raw if n_ch == 1 else raw * n_ch)
    return hashlib.sha256(raw).hexdigest()


def _build_fixture(
    root: Path,
    *,
    n_speakers_per_gender: int = 10,
    license_spdx: str = "CC-BY-4.0",
    genders: tuple[str, ...] = ("female", "male"),
) -> tuple[Path, dict[str, str]]:
    durations = (0.28, 0.44, 0.68)
    words = ("w_baza", "w_vaza", "w_dom")
    rows: list[dict[str, str]] = []
    shas: dict[str, str] = {}
    idx = 0
    for g_idx, g in enumerate(genders):
        for s_idx in range(n_speakers_per_gender):
            spk = f"spk_{g}_{s_idx:02d}"
            ses = f"ses_{g}_{s_idx:02d}"
            for d_idx, dur in enumerate(durations):
                utt = f"utt_{idx:04d}"
                wpath = root / "wavs" / f"{utt}.wav"
                freq = 140.0 + 3.0 * idx + 40.0 * g_idx
                sha = _write_clean_wav(wpath, duration_sec=dur, freq_hz=freq)
                shas[utt] = sha
                rows.append({
                    "utt_id": utt,
                    "word_id": words[d_idx],
                    "speaker_id": spk,
                    "session_id": ses,
                    "gender_timbre": g,
                    "wav_path": str(wpath.relative_to(root)),
                    "license_spdx": license_spdx,
                })
                idx += 1
    cand_csv = root / "candidates.csv"
    with cand_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return cand_csv, shas


class TestPackSpeech00c2Manifest(unittest.TestCase):
    @classmethod
    def tearDownClass(cls) -> None:
        base = Path.cwd() / "artifacts" / "test_c2_tmp"
        if base.exists():
            try:
                base.rmdir()
            except OSError:
                pass

    def _make_non_tmp_dir(self) -> Path:
        base = Path.cwd() / "artifacts" / "test_c2_tmp"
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
                dp = Path(root) / d
                if dp.is_symlink():
                    dp.unlink(missing_ok=True)
                else:
                    dp.rmdir()
        path.rmdir()

    def test_happy_path_disjoint_balanced_stratified_atomic_and_negatives(self) -> None:
        root = self._make_non_tmp_dir()
        cand_csv, _ = _build_fixture(root, n_speakers_per_gender=10)
        out_csv = root / "out" / "speech_00c2_manifest.csv"
        rep = PACKER.pack_c2_manifest(
            cand_csv, out_csv, min_heldout_speakers=6, min_heldout_utts=1, min_words=1, allow_missing_emmc_dev=True,
        )

        self.assertEqual(rep["n_clips_total"], 60)
        self.assertGreaterEqual(rep["n_speakers_by_split"]["heldout"], 6)
        self.assertGreaterEqual(rep["n_speakers_by_split"]["train_fit"], 1)
        self.assertGreaterEqual(rep["n_speakers_by_split"]["train_cal"], 1)
        self.assertEqual(rep["n_heldout_words"], 3)

        # Gender balance INSIDE train and INSIDE heldout separately.
        self.assertEqual(rep["gender_balance"]["heldout"]["female"], rep["gender_balance"]["heldout"]["male"])
        self.assertEqual(rep["gender_balance"]["train"]["female"], rep["gender_balance"]["train"]["male"])

        # All 3 duration strata populated in both train and heldout.
        for grp in ("train", "heldout"):
            for b in PACKER.DURATION_BINS:
                self.assertGreater(rep["duration_stratification"][grp][b], 0)

        # Atomic file mode 0644 and valid .sha256 sidecar.
        mode = stat.S_IMODE(out_csv.stat().st_mode)
        self.assertEqual(mode, 0o644)
        sidecar = Path(rep["manifest_sha256_file"])
        self.assertTrue(sidecar.is_file())
        self.assertIn(rep["manifest_sha256"], sidecar.read_text(encoding="utf-8"))
        self.assertNotEqual(rep["manifest_sha256"], PACKER.EXHAUSTED_EXP_C_MANIFEST_SHA256)

        # Main manifest schema strictly matches speech_00c2_hearing_bench.py.
        with out_csv.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            self.assertEqual(tuple(reader.fieldnames or ()), PACKER.MANIFEST_COLUMNS)
            rows = list(reader)
        self.assertEqual(len(rows), 60)
        self.assertTrue(all(r["split"] in PACKER.VALID_SPLITS for r in rows))

        # Negative controls CSV + WAVs + .sha256 include silence, white_noise, and pure_tone.
        neg_csv = Path(rep["negative_controls_csv"])
        self.assertTrue(neg_csv.is_file())
        self.assertTrue(Path(f"{neg_csv}.sha256").is_file())
        with neg_csv.open("r", encoding="utf-8", newline="") as fh:
            neg_rows = list(csv.DictReader(fh))
        expected_neg = (
            PACKER.DEFAULT_NEG_SILENCE_COUNT
            + PACKER.DEFAULT_NEG_NOISE_COUNT
            + PACKER.DEFAULT_NEG_PURE_TONE_COUNT
        )
        self.assertEqual(len(neg_rows), expected_neg)
        types = {r["control_type"] for r in neg_rows}
        self.assertEqual(types, {"silence", "white_noise", "pure_tone"})
        self.assertTrue(all(Path(r["wav_path"]).is_file() for r in neg_rows))
        self.assertEqual(rep["negative_controls_by_type"]["pure_tone"], PACKER.DEFAULT_NEG_PURE_TONE_COUNT)

        # Pure tone WAVs must be 16 kHz mono PCM16, non-zero RMS, and zero clipping.
        pt_rows = [r for r in neg_rows if r["control_type"] == "pure_tone"]
        for r in pt_rows:
            with wave.open(r["wav_path"], "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), PACKER.SAMPLE_RATE_HZ)
                raw = wf.readframes(wf.getnframes())
            samps = struct.unpack(f"<{len(raw) // 2}h", raw)
            self.assertGreater(max(abs(s) for s in samps), 7000)
            self.assertLess(max(abs(s) for s in samps), 32000)

    def test_exhausted_exp_c_disjointness_speaker_session_and_sha256(self) -> None:
        root = self._make_non_tmp_dir()
        cand_csv, shas = _build_fixture(root, n_speakers_per_gender=6)
        for key, val in (
            ("speakers", ["spk_female_00"]),
            ("sessions", ["ses_male_01"]),
            ("pcm_sha256", [shas["utt_0000"]]),
        ):
            ex_path = root / f"ex_{key}.json"
            ex_path.write_text(json.dumps({key: val}), encoding="utf-8")
            with self.assertRaises(PACKER.PackerError) as ctx_ex:
                PACKER.pack_c2_manifest(
                    cand_csv, root / f"out_{key}.csv", exclusions_json=ex_path,
                    min_heldout_speakers=4, min_heldout_utts=1, min_words=1,
                    allow_missing_emmc_dev=True,
                )
            self.assertIn("overlaps exhausted Experiment C", str(ctx_ex.exception))

    def test_license_allowlist_fail_closed(self) -> None:
        for ok_lic in ("MIT", "Apache-2.0", "BSD-3-Clause", "CC0-1.0", "CC-BY-4.0", "CC-BY"):
            self.assertEqual(PACKER.validate_license_spdx(ok_lic), ok_lic)
        for bad_lic in ("CC-BY-NC-4.0", "CC-BY-SA-4.0", "CC-BY-NC-SA-4.0", "GPL-3.0", "AGPL-3.0", "", "unknown"):
            with self.assertRaises(PACKER.PackerError):
                PACKER.validate_license_spdx(bad_lic)

    def test_gender_skew_min_speakers_min_utts_and_min_words_fail_closed(self) -> None:
        root = self._make_non_tmp_dir()
        cand_csv, _ = _build_fixture(root, n_speakers_per_gender=4)
        # Default production min_heldout_speakers=24 must reject small 8-speaker pool.
        with self.assertRaises(PACKER.PackerError) as ctx_spk:
            PACKER.pack_c2_manifest(cand_csv, root / "out_small.csv", allow_missing_emmc_dev=True)
        self.assertIn("min_heldout_speakers=24", str(ctx_spk.exception))
        # Default production min_heldout_utts=768 must reject small 12-utt heldout.
        with self.assertRaises(PACKER.PackerError) as ctx_utts:
            PACKER.pack_c2_manifest(cand_csv, root / "out_small_utts.csv", min_heldout_speakers=2, min_words=1, allow_missing_emmc_dev=True)
        self.assertIn("heldout utterances", str(ctx_utts.exception))
        # Default production min_words=20 must reject 3-word fixture.
        with self.assertRaises(PACKER.PackerError) as ctx_words:
            PACKER.pack_c2_manifest(cand_csv, root / "out_small_words.csv", min_heldout_speakers=2, min_heldout_utts=1, allow_missing_emmc_dev=True)
        self.assertIn("heldout distinct words", str(ctx_words.exception))
        # Single-gender pool must fail closed.
        cand_one, _ = _build_fixture(root / "one_g", n_speakers_per_gender=6, genders=("female",))
        with self.assertRaises(PACKER.PackerError) as ctx_one:
            PACKER.pack_c2_manifest(
                cand_one, root / "out_one.csv", min_heldout_speakers=2, min_heldout_utts=1, min_words=1,
                allow_missing_emmc_dev=True,
            )
        self.assertIn("gender/timbre", str(ctx_one.exception))

    def test_wav_validation_codec_snr_clipping_and_symlink_fail_closed(self) -> None:
        root = self._make_non_tmp_dir()
        bad_sr = root / "bad_sr.wav"
        _write_clean_wav(bad_sr, duration_sec=0.40, sr=24000)
        with self.assertRaises(PACKER.PackerError):
            PACKER.inspect_wav_pcm16_16k(bad_sr)

        bad_clip = root / "bad_clip.wav"
        _write_clean_wav(bad_clip, duration_sec=0.40, clip=True)
        with self.assertRaises(PACKER.PackerError):
            PACKER.inspect_wav_pcm16_16k(bad_clip)

        bad_snr = root / "bad_snr.wav"
        _write_clean_wav(bad_snr, duration_sec=0.40, noisy=True)
        with self.assertRaises(PACKER.PackerError):
            PACKER.inspect_wav_pcm16_16k(bad_snr)

        good = root / "good.wav"
        _write_clean_wav(good, duration_sec=0.40)
        sym = root / "sym.wav"
        sym.symlink_to(good)
        with self.assertRaises(PACKER.PackerError):
            PACKER.inspect_wav_pcm16_16k(sym)

    def test_nvme_no_tmp_and_emmc_major_guards_fail_closed(self) -> None:
        root = self._make_non_tmp_dir()
        cand_csv, _ = _build_fixture(root, n_speakers_per_gender=6)
        # /tmp output must be rejected fail-closed.
        with self.assertRaises(PACKER.PackerError):
            PACKER.pack_c2_manifest(
                cand_csv, Path("/tmp/c2_forbidden_manifest.csv"),
                min_heldout_speakers=4, min_heldout_utts=1, min_words=1,
            )
        with self.assertRaises(PACKER.PackerError):
            PACKER.atomic_write_bytes(Path("/tmp/c2_forbidden_file.txt"), b"nope")

        # Synthetic /sys/block/mmcblk0/dev matching root's st_dev major must fail closed.
        root_major = os.major(os.stat(str(root)).st_dev)
        fake_sys_block = root / "fake_sys_block"
        (fake_sys_block / "mmcblk0").mkdir(parents=True)
        (fake_sys_block / "mmcblk0" / "dev").write_text(f"{root_major}:0\n", encoding="utf-8")
        with self.assertRaises(PACKER.PackerError) as ctx_emmc:
            PACKER.pack_c2_manifest(
                cand_csv, root / "emmc_out" / "manifest.csv",
                min_heldout_speakers=4, min_heldout_utts=1, min_words=1,
                sys_block_root=fake_sys_block, emmc_dev="mmcblk0",
            )
        self.assertIn("eMMC write guard", str(ctx_emmc.exception))

    def test_offline_wav_dir_scanner_filters_qc_exclusions_and_packs(self) -> None:
        root = self._make_non_tmp_dir()
        raw_dir = root / "raw_nvme_t7"
        durations = (0.28, 0.44, 0.68)
        words = ("w_baza", "w_vaza", "w_dom")
        idx = 0
        for g_idx, g in enumerate(("female", "male")):
            for s_idx in range(6):
                spk = f"spk_{g}_{s_idx:02d}"
                ses = f"ses_{g}_{s_idx:02d}"
                for d_idx, dur in enumerate(durations):
                    wp = raw_dir / g / spk / ses / words[d_idx] / f"utt_{idx:04d}.wav"
                    _write_clean_wav(wp, duration_sec=dur, freq_hz=150.0 + 4.0 * idx + 30.0 * g_idx)
                    idx += 1
        # Add clips that MUST be filtered out (bad SR, noisy, excluded Exp C speaker).
        _write_clean_wav(raw_dir / "female" / "spk_female_00" / "ses_female_00" / "w_baza" / "bad_sr.wav",
                         duration_sec=0.40, sr=24000)
        _write_clean_wav(raw_dir / "male" / "spk_male_00" / "ses_male_00" / "w_dom" / "bad_snr.wav",
                         duration_sec=0.40, noisy=True)
        _write_clean_wav(raw_dir / "female" / "spk_expc_old" / "ses_expc_old" / "w_baza" / "old_utt.wav",
                         duration_sec=0.40, freq_hz=900.0)

        ex_json = root / "exclusions.json"
        ex_json.write_text(json.dumps({"speakers": ["spk_expc_old"]}), encoding="utf-8")
        out_cand = root / "out" / "scanned_candidates.csv"
        out_manifest = root / "out" / "speech_00c2_manifest.csv"

        buf = io.StringIO()
        with mock.patch.object(sys, "stdout", buf):
            rc = PACKER.main([
                "--scan-wav-dir", str(raw_dir),
                "--out-candidates", str(out_cand),
                "--default-license-spdx", "CC-BY-4.0",
                "--exclusions-json", str(ex_json),
                "--out-manifest", str(out_manifest),
                "--min-heldout-speakers", "4",
                "--min-heldout-utts", "1",
                "--min-words", "1",
                "--allow-missing-emmc-dev",
            ])
        self.assertEqual(rc, 0)
        rep = json.loads(buf.getvalue())
        self.assertEqual(rep["scan_summary"]["n_scanned"], 39)
        self.assertEqual(rep["scan_summary"]["n_accepted"], 36)
        self.assertEqual(rep["scan_summary"]["rejected_counts"]["wav_qc"], 2)
        self.assertEqual(rep["scan_summary"]["rejected_counts"]["excluded_exp_c"], 1)
        self.assertEqual(rep["n_clips_total"], 36)
        self.assertTrue(Path(rep["scan_summary"]["candidates_sha256_file"]).is_file())

        # Symlink inside wav_dir must fail closed.
        sym = raw_dir / "female" / "spk_female_00" / "ses_female_00" / "w_baza" / "evil_sym.wav"
        sym.symlink_to(raw_dir / "female" / "spk_female_00" / "ses_female_00" / "w_baza" / "utt_0000.wav")
        with self.assertRaises(PACKER.PackerError):
            PACKER.scan_wav_dir_to_candidates(
                raw_dir, root / "out" / "cand_sym.csv", default_license_spdx="CC-BY-4.0", allow_missing_emmc_dev=True,
            )

    def test_cli_end_to_end_and_error_code(self) -> None:
        root = self._make_non_tmp_dir()
        cand_csv, _ = _build_fixture(root, n_speakers_per_gender=6)
        out_csv = root / "cli_out" / "manifest.csv"
        buf = io.StringIO()
        with mock.patch.object(sys, "stdout", buf):
            rc = PACKER.main([
                str(cand_csv), "--out-manifest", str(out_csv),
                "--min-heldout-speakers", "4", "--min-heldout-utts", "1", "--min-words", "1", "--allow-missing-emmc-dev",
                "--allow-missing-emmc-dev",
            ])
        self.assertEqual(rc, 0)
        rep = json.loads(buf.getvalue())
        self.assertEqual(rep["n_clips_total"], 36)

        err_buf = io.StringIO()
        with mock.patch.object(sys, "stderr", err_buf):
            rc_err = PACKER.main([str(root / "missing.csv"), "--out-manifest", str(out_csv)])
        self.assertEqual(rc_err, 2)
        self.assertIn("PR-SPEECH-00c2 packer error", err_buf.getvalue())

    def test_roundtrip_loads_in_speech_00c2_hearing_bench_and_rejects_dangling_symlink(self) -> None:
        root = self._make_non_tmp_dir()
        cand_csv, _ = _build_fixture(root, n_speakers_per_gender=6)
        out_csv = root / "out" / "c2_manifest.csv"
        PACKER.pack_c2_manifest(
            cand_csv, out_csv, min_heldout_speakers=4, min_heldout_utts=1, min_words=1, seed=20261229, allow_missing_emmc_dev=True,
        )

        # Must load and validate cleanly in speech_00c2_hearing_bench.py (relative wav_path).
        rows, manifest_sha = BENCH_C2.load_c2_manifest_csv(out_csv)
        self.assertEqual(len(rows), 36)
        for row in rows:
            self.assertFalse(Path(row.wav_path).is_absolute())
            self.assertNotIn("..", Path(row.wav_path).parts)
        cfg = BENCH_C2.C2GateConfig(min_heldout_speakers=4, min_heldout_utts=1, min_words=1)
        summary = BENCH_C2.validate_c2_manifest(rows, manifest_sha, cfg)
        self.assertEqual(summary["contract_incomplete_reasons"], [])

        # Dangling symlink at target_path must be rejected by atomic_write_bytes.
        dangling = root / "out" / "dangling.csv"
        dangling.symlink_to(root / "nonexistent_target.csv")
        with self.assertRaises(PACKER.PackerError):
            PACKER.atomic_write_bytes(dangling, b"test")



    def test_review_fix1_missing_emmc_sysfs_fail_closed_and_no_partial_manifest_on_neg_error(self) -> None:
        root = self._make_non_tmp_dir()
        cand_csv, _ = _build_fixture(root, n_speakers_per_gender=6)
        out_m = root / "missing_sysfs_manifest.csv"
        empty_sys = root / "empty_sys_block"
        empty_sys.mkdir()
        # 1) Missing eMMC descriptor must fail closed by default
        with self.assertRaises(PACKER.PackerError) as ctx_emmc:
            PACKER.pack_c2_manifest(
                cand_csv,
                out_m,
                min_heldout_speakers=4,
                min_heldout_utts=1,
                min_words=1,
                sys_block_root=empty_sys,
            )
        self.assertIn("eMMC device descriptor missing", str(ctx_emmc.exception))
        self.assertFalse(out_m.exists())

        # 2) If negative control generation fails (neg_pure_tone_count=0), manifest CSV must NOT be written
        out_partial = root / "partial_check_manifest.csv"
        with self.assertRaises(PACKER.PackerError):
            PACKER.pack_c2_manifest(
                cand_csv,
                out_partial,
                min_heldout_speakers=4,
                min_heldout_utts=1,
                min_words=1,
                neg_pure_tone_count=0,
                allow_missing_emmc_dev=True,
            )
        self.assertFalse(out_partial.exists())
        self.assertFalse(Path(f"{out_partial}.sha256").exists())

    def _rewrite_sessions(self, cand_csv: Path, label: Optional[str]) -> None:
        """Set every session_id to label, or drop the column when label is None."""
        with cand_csv.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            r["session_id"] = label or ""
            if label is None:
                del r["session_id"]
        with cand_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    def test_session_id_is_derived_per_speaker_and_deterministic(self) -> None:
        ses = PACKER.derive_speaker_session_id("spk_003f388bdb")
        self.assertEqual(ses, "s_" + hashlib.sha256(b"spk_003f388bdb").hexdigest()[:8])
        self.assertNotEqual(ses, PACKER.derive_speaker_session_id("spk_005cc5b96d"))
        for bad in ("", "a b", "../x"):
            with self.assertRaises(PACKER.PackerError):
                PACKER.derive_speaker_session_id(bad)
        for label in (None, ""):
            root = self._make_non_tmp_dir()
            cand_csv, _ = _build_fixture(root, n_speakers_per_gender=6)
            self._rewrite_sessions(cand_csv, label)
            clips = PACKER.load_candidates_csv(cand_csv)
            self.assertTrue(all(c.session_id == PACKER.derive_speaker_session_id(c.speaker_id) for c in clips))
            self.assertEqual(len({c.session_id for c in clips}), 12)
            rep = PACKER.pack_c2_manifest(
                cand_csv, root / "out" / "m.csv", min_heldout_speakers=4, min_heldout_utts=1, min_words=1, allow_missing_emmc_dev=True,
            )
            self.assertEqual((rep["n_sessions_total"], rep["n_clips_with_derived_session_id"]), (12, 36))

    def test_shared_session_label_fails_closed_until_it_is_replaced(self) -> None:
        root = self._make_non_tmp_dir()
        cand_csv, _ = _build_fixture(root, n_speakers_per_gender=6)
        self._rewrite_sessions(cand_csv, "s01")
        base = [str(cand_csv), "--out-manifest", str(root / "out" / "m.csv"), "--min-heldout-speakers", "4",
                "--min-heldout-utts", "1", "--min-words", "1", "--allow-missing-emmc-dev"]
        err = io.StringIO()
        with mock.patch.object(sys, "stderr", err):
            self.assertEqual(PACKER.main(base), 2)
        self.assertIn("session_id collision: session 's01' shared by multiple speakers", err.getvalue())
        self.assertFalse((root / "out" / "m.csv").exists())
        buf = io.StringIO()
        with mock.patch.object(sys, "stdout", buf):
            self.assertEqual(PACKER.main(base + ["--derive-session-ids"]), 0)
        self.assertEqual(json.loads(buf.getvalue())["n_sessions_total"], 12)
        # Replacing the labels does not lift an exclusion that names one of them.
        ex_json = root / "ex.json"
        ex_json.write_text(json.dumps({"sessions": ["s01"]}), encoding="utf-8")
        with mock.patch.object(sys, "stderr", io.StringIO()):
            self.assertEqual(PACKER.main(base + ["--derive-session-ids", "--exclusions-json", str(ex_json)]), 2)

    def test_hash_collision_of_two_speakers_is_fatal(self) -> None:
        pairs = [("spk_a", "s_1"), ("spk_a", "s_2"), ("spk_b", "s_3")]
        self.assertEqual(PACKER.check_session_speaker_map(pairs), {"s_1": "spk_a", "s_2": "spk_a", "s_3": "spk_b"})
        root = self._make_non_tmp_dir()
        cand_csv, _ = _build_fixture(root, n_speakers_per_gender=2)
        self._rewrite_sessions(cand_csv, None)
        with mock.patch.object(PACKER, "SESSION_ID_HASH_HEX", 0), self.assertRaisesRegex(PACKER.PackerError, "session_id collision"):
            PACKER.load_candidates_csv(cand_csv)

    def test_scanner_reads_layouts_without_a_session_level(self) -> None:
        root = self._make_non_tmp_dir()
        spk_map = root / "map.json"
        spk_map.write_text(json.dumps({"spk_a": "female", "spk_b": "male"}), encoding="utf-8")
        for n, prefix in enumerate(("", "heldout/")):
            wav_dir = root / f"wavs_{n}"
            for i, spk in enumerate(("spk_a", "spk_b")):
                _write_clean_wav(wav_dir / f"{prefix}{spk}" / "w_dom" / f"u{i}.wav", duration_sec=0.4, freq_hz=200.0 + 50.0 * i)
            out = root / f"cand_{n}.csv"
            PACKER.scan_wav_dir_to_candidates(
                wav_dir, out, default_license_spdx="CC-BY-4.0", speaker_map_json=spk_map, allow_missing_emmc_dev=True,
            )
            clips = PACKER.load_candidates_csv(out, wav_root=wav_dir)
            self.assertEqual({(c.speaker_id, c.session_id) for c in clips},
                             {(s, PACKER.derive_speaker_session_id(s)) for s in ("spk_a", "spk_b")})
        shared = root / "wavs_shared"
        for i, (g, spk) in enumerate((("female", "spk_a"), ("male", "spk_b"))):
            _write_clean_wav(shared / g / spk / "s01" / "w_dom" / f"u{i}.wav", duration_sec=0.4, freq_hz=200.0 + 50.0 * i)
        with self.assertRaisesRegex(PACKER.PackerError, "session_id collision"):
            PACKER.scan_wav_dir_to_candidates(
                shared, root / "shared.csv", default_license_spdx="CC-BY-4.0", allow_missing_emmc_dev=True,
            )
        self.assertFalse((root / "shared.csv").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
