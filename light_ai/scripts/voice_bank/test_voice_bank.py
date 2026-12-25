#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Self-contained test suite for VLB1 voice latent bank builder and inspector.

Generates synthetic 24 kHz mono 16-bit PCM WAV files inside temporary directories
that are cleaned up automatically. Safe to run under `python3 -I`.

Usage:
  python3 -I scripts/voice_bank/test_voice_bank.py
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest import mock
import wave

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent


def _load_sibling(module_name: str, filename: str) -> ModuleType:
    path = SCRIPT_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load sibling module {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


build_vlb1 = _load_sibling("build_vlb1", "build_vlb1.py")
inspect_vlb1 = _load_sibling("inspect_vlb1", "inspect_vlb1.py")


# Reference values verified against Vocos 24 kHz window and filterbank weights.
MEL_REF_BINS = (0, 5, 11, 20, 37, 60, 88, 99)
MEL_REF_TABLE = {
    0: (2.2672, 2.8799, 2.8644, 0.3534, 3.2346, -0.4439, -0.3224, -0.3356),
    1: (1.5677, 2.1828, 2.2595, -0.3241, 3.0350, -1.1368, -1.0155, -1.0287),
    12: (-3.1218, -0.6578, 0.3143, -4.6417, 2.7694, -9.3344, -11.2602, -12.8150),
    24: (1.3906, 2.0113, 1.9074, -0.6559, 3.6331, 0.2024, -3.4652, -2.2644),
}


def write_pcm_wav(
    path: Path,
    samples_i16: np.ndarray,
    sample_rate: int = 24000,
    channels: int = 1,
    sampwidth: int = 2,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        if sampwidth == 2:
            wf.writeframes(np.asarray(samples_i16, dtype="<i2").tobytes())
        elif sampwidth == 1:
            wf.writeframes(np.asarray(samples_i16, dtype=np.uint8).tobytes())
        elif sampwidth == 3:
            # 24-bit signed little-endian packed from int32
            arr = np.asarray(samples_i16, dtype="<i4")
            raw = bytearray()
            for v in arr:
                b = int(v).to_bytes(4, "little", signed=True)
                raw.extend(b[:3])
            wf.writeframes(bytes(raw))
        else:
            wf.writeframes(np.asarray(samples_i16, dtype="<i4").tobytes())


def make_synthetic_tone_pcm(
    n_samples: int,
    base_freq_hz: float,
    amplitude: float = 0.28,
    phase: float = 0.0,
) -> np.ndarray:
    """Create a smooth, zero-DC, unclipped multi-harmonic synthetic vocalization tone."""
    t = np.arange(n_samples, dtype=np.float64) / float(build_vlb1.SAMPLE_RATE_HZ)
    env = np.sin(np.pi * np.arange(n_samples, dtype=np.float64) / float(n_samples))
    env = np.power(env, 0.35)
    sig = (
        0.65 * np.sin((2.0 * np.pi * base_freq_hz * t) + phase)
        + 0.25 * np.sin((2.0 * np.pi * (base_freq_hz * 2.0) * t) + (phase * 0.7))
        + 0.10 * np.sin((2.0 * np.pi * (base_freq_hz * 3.0) * t) + (phase * 1.3))
    ) * (amplitude * env)
    sig = sig - np.mean(sig)
    return np.clip(np.round(sig * 32767.0), -32000, 32000).astype("<i2")


def create_valid_dataset(root: Path, slot_count: int = 16) -> tuple[Path, list[dict[str, object]]]:
    """Create a valid manifest and synthetic WAV files inside root."""
    clips_dir = root / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    tones = build_vlb1.TONE_NAMES
    base_freqs = {
        "calm": 220.0,
        "warm": 260.0,
        "curious": 310.0,
        "cautious": 195.0,
        "sleepy": 175.0,
    }
    manifest: list[dict[str, object]] = []
    for i in range(slot_count):
        tone = tones[i % len(tones)]
        tone_idx = i // len(tones)
        n_samples = 6144 + ((i % 4) * 1024)
        freq = base_freqs[tone] + (18.0 * tone_idx)
        pcm = make_synthetic_tone_pcm(n_samples, freq, amplitude=0.25 + (0.01 * (i % 5)), phase=0.2 * i)
        rel = f"clips/slot_{i:02d}_{tone}.wav"
        write_pcm_wav(root / rel, pcm)

        if tone_idx == 0:
            directives = ["respond"]
        elif tone_idx == 1:
            directives = ["initiate"]
        else:
            directives = ["respond", "initiate"]

        scene: object = "any" if (i % 3 == 0) else (i % 4)
        manifest.append(
            {
                "wav": rel,
                "tone": tone,
                "scene": scene,
                "directives": directives,
                "gain": round(0.65 + (0.02 * (i % 10)), 3),
                "base_score": round(-0.20 + (0.05 * (i % 9)), 3),
            }
        )

    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path, manifest


def recompute_bank_crcs(buf: bytearray) -> None:
    """Recompute payload and header CRC-32C in-place (for testing non-CRC loader checks)."""
    crc_payload = build_vlb1.crc32c(memoryview(buf)[build_vlb1.HEADER_SIZE :])
    struct.pack_into("<I", buf, 48, crc_payload)
    crc_header = build_vlb1.crc32c(memoryview(buf)[: build_vlb1.HEADER_CRC_OFFSET])
    struct.pack_into("<I", buf, 52, crc_header)


class TestCrcAndStructs(unittest.TestCase):
    def test_crc32c_standard_vector(self) -> None:
        self.assertEqual(build_vlb1.crc32c(b"123456789"), 0xE3069283)
        self.assertEqual(inspect_vlb1.crc32c(b"123456789"), 0xE3069283)
        self.assertEqual(build_vlb1.crc32c(b""), 0)
        part = build_vlb1.crc32c(b"1234")
        self.assertEqual(build_vlb1.crc32c(b"56789", prev_crc=part), 0xE3069283)

    def test_struct_sizes_and_field_offsets(self) -> None:
        self.assertEqual(build_vlb1.HEADER_SIZE, 64)
        self.assertEqual(build_vlb1.SLOT_META_SIZE, 64)
        self.assertEqual(build_vlb1.PLASTICITY_SIZE, 40)
        self.assertEqual(inspect_vlb1.HEADER_SIZE, 64)
        self.assertEqual(inspect_vlb1.SLOT_META_SIZE, 64)
        self.assertEqual(inspect_vlb1.PLASTICITY_SIZE, 40)
        self.assertEqual(build_vlb1.MAX_FILE_BYTES, 6560320)
        self.assertEqual(inspect_vlb1.MAX_FILE_BYTES, 6560320)

        hdr = build_vlb1.HEADER_STRUCT.pack(
            0x564C4231,  # offset 0
            1,  # offset 4
            0x1234,  # offset 8
            0xABCD,  # offset 10
            16,  # offset 12
            100,  # offset 16
            512,  # offset 20
            0x11223344,  # offset 24
            0x55667788,  # offset 28
            0x0102030405060708,  # offset 32
            0x1112131415161718,  # offset 40
            0xCAFEBABE,  # offset 48
            0xDEADBEEF,  # offset 52
            bytes(range(8)),  # offset 56..63
        )
        self.assertEqual(len(hdr), 64)
        self.assertEqual(struct.unpack_from("<I", hdr, 0)[0], 0x564C4231)
        self.assertEqual(struct.unpack_from("<I", hdr, 4)[0], 1)
        self.assertEqual(struct.unpack_from("<H", hdr, 8)[0], 0x1234)
        self.assertEqual(struct.unpack_from("<H", hdr, 10)[0], 0xABCD)
        self.assertEqual(struct.unpack_from("<I", hdr, 12)[0], 16)
        self.assertEqual(struct.unpack_from("<I", hdr, 16)[0], 100)
        self.assertEqual(struct.unpack_from("<I", hdr, 20)[0], 512)
        self.assertEqual(struct.unpack_from("<I", hdr, 24)[0], 0x11223344)
        self.assertEqual(struct.unpack_from("<I", hdr, 28)[0], 0x55667788)
        self.assertEqual(struct.unpack_from("<Q", hdr, 32)[0], 0x0102030405060708)
        self.assertEqual(struct.unpack_from("<Q", hdr, 40)[0], 0x1112131415161718)
        self.assertEqual(struct.unpack_from("<I", hdr, 48)[0], 0xCAFEBABE)
        self.assertEqual(struct.unpack_from("<I", hdr, 52)[0], 0xDEADBEEF)
        self.assertEqual(hdr[56:64], bytes(range(8)))

        meta = build_vlb1.SLOT_META_STRUCT.pack(
            0x1122334455667788,  # offset 0
            7,  # offset 8
            123,  # offset 12
            0.25,  # offset 16
            0.5,  # offset 20
            25,  # offset 24
            16384,  # offset 26
            3,  # offset 28
            0xFF,  # offset 29
            6,  # offset 30
            1,  # offset 31
            bytes(range(32)),  # offset 32..63
        )
        self.assertEqual(len(meta), 64)
        self.assertEqual(struct.unpack_from("<Q", meta, 0)[0], 0x1122334455667788)
        self.assertEqual(struct.unpack_from("<I", meta, 8)[0], 7)
        self.assertEqual(struct.unpack_from("<I", meta, 12)[0], 123)
        self.assertAlmostEqual(struct.unpack_from("<f", meta, 16)[0], 0.25, places=6)
        self.assertAlmostEqual(struct.unpack_from("<f", meta, 20)[0], 0.5, places=6)
        self.assertEqual(struct.unpack_from("<H", meta, 24)[0], 25)
        self.assertEqual(struct.unpack_from("<H", meta, 26)[0], 16384)
        self.assertEqual(struct.unpack_from("<B", meta, 28)[0], 3)
        self.assertEqual(struct.unpack_from("<B", meta, 29)[0], 0xFF)
        self.assertEqual(struct.unpack_from("<B", meta, 30)[0], 6)
        self.assertEqual(struct.unpack_from("<B", meta, 31)[0], 1)
        self.assertEqual(meta[32:64], bytes(range(32)))


class TestVocosMelReference(unittest.TestCase):
    def test_vocos_24khz_mel_reference_table(self) -> None:
        n = np.arange(6144, dtype=np.float64)
        t = n / 24000.0
        x = (
            0.30 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.15 * np.sin((2.0 * np.pi * 1330.0 * t) + 0.7)
            + 0.05 * np.sin((2.0 * np.pi * 5200.0 * t) + 1.1)
        )
        log_mel = build_vlb1.compute_vocos_log_mel(x)
        self.assertEqual(log_mel.shape, (25, 100))

        mel_fp16 = build_vlb1.log_mel_to_fp16_le(log_mel)
        self.assertEqual(mel_fp16.shape, (25, 100))
        self.assertEqual(mel_fp16.dtype, np.dtype("<f2"))

        for frame_idx, expected_vals in MEL_REF_TABLE.items():
            for bin_idx, ref in zip(MEL_REF_BINS, expected_vals):
                if ref > -5.0:
                    got_f64 = float(log_mel[frame_idx, bin_idx])
                    got_f16 = float(mel_fp16[frame_idx, bin_idx])
                    self.assertLessEqual(
                        abs(got_f64 - ref),
                        0.01,
                        f"frame {frame_idx} bin {bin_idx}: got {got_f64:.4f}, ref {ref:.4f}",
                    )
                    self.assertLessEqual(
                        abs(got_f16 - ref),
                        0.01,
                        f"fp16 frame {frame_idx} bin {bin_idx}: got {got_f16:.4f}, ref {ref:.4f}",
                    )


class TestBuildInspectAndRejections(unittest.TestCase):
    def test_valid_build_inspect_determinism_card_and_force(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vlb1_test_") as td:
            tmp = Path(td)
            manifest_path, _ = create_valid_dataset(tmp, slot_count=16)
            out1 = tmp / "bank1.vlb1"
            out2 = tmp / "bank2.vlb1"

            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                rc1 = build_vlb1.main([str(manifest_path), "-o", str(out1), "--created-epoch", "1767225600"])
            self.assertEqual(rc1, 0, err_buf.getvalue())

            proc_build = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(SCRIPT_DIR / "build_vlb1.py"),
                    str(manifest_path),
                    "-o",
                    str(out2),
                    "--created-epoch",
                    "1767225600",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_build.returncode, 0, proc_build.stderr)

            bytes1 = out1.read_bytes()
            bytes2 = out2.read_bytes()
            self.assertEqual(bytes1, bytes2)

            card1_path = tmp / "bank1.card.json"
            card2_path = tmp / "bank2.card.json"
            self.assertTrue(card1_path.is_file())
            self.assertEqual(card1_path.read_bytes(), card2_path.read_bytes())

            card_text = card1_path.read_text(encoding="utf-8")
            self.assertNotIn(".wav", card_text)
            self.assertNotIn("clips", card_text)
            self.assertNotIn(str(tmp), card_text)
            card = json.loads(card_text)
            self.assertEqual(card["bank_sha256"], hashlib.sha256(bytes1).hexdigest())
            self.assertEqual(len(card["slots"]), 16)
            self.assertFalse(card["parameters"]["plasticity_included"])
            self.assertEqual(sum(card["slots_by_tone"].values()), 16)

            # Inspect via Python API and CLI under -I
            info = inspect_vlb1.inspect_file(out1, strict_coverage=True)
            self.assertTrue(info["valid"])
            self.assertEqual(info["header"]["flags"], "0x00000000")
            self.assertFalse(info["header"]["has_plasticity"])
            for s in info["slots"]:
                self.assertEqual(s["topic_hash"], 0)
                self.assertTrue(s["active"])
                self.assertFalse(s["quarantined"])

            proc = subprocess.run(
                [sys.executable, "-I", str(SCRIPT_DIR / "inspect_vlb1.py"), str(out1), "--strict-coverage"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("VLB1 Bank Inspection: VALID", proc.stdout)

            # Refuse overwrite without --force
            err_nf = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err_nf):
                rc_no_force = build_vlb1.main([str(manifest_path), "-o", str(out1), "--created-epoch", "1"])
            self.assertNotEqual(rc_no_force, 0)
            self.assertIn("already exists", err_nf.getvalue())
            self.assertEqual(out1.read_bytes(), bytes1)

            # Allow overwrite with --force
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc_force = build_vlb1.main([str(manifest_path), "-o", str(out1), "--created-epoch", "1", "--force"])
            self.assertEqual(rc_force, 0)
            self.assertNotEqual(out1.read_bytes(), bytes1)
            self.assertEqual(inspect_vlb1.inspect_file(out1)["header"]["created_epoch_s"], 1)

            # No leftover .tmp files
            self.assertEqual(list(tmp.glob("*.tmp")), [])

    def test_single_byte_corruption_and_non_finite_fp16(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vlb1_corrupt_") as td:
            tmp = Path(td)
            manifest_path, _ = create_valid_dataset(tmp, slot_count=16)
            bank_bytes, _ = build_vlb1.build_bank_bytes(manifest_path, created_epoch_s=1767225600)
            self.assertTrue(inspect_vlb1.validate_bank_bytes(bank_bytes)["valid"])

            meta_start = build_vlb1.HEADER_SIZE
            mel_start = meta_start + (16 * build_vlb1.SLOT_META_SIZE)
            corrupt_positions = [
                ("header_magic", 0),
                ("header_version", 4),
                ("header_endian", 8),
                ("header_slot_count", 12),
                ("header_flags", 24),
                ("header_crc_payload", 48),
                ("header_crc_header", 52),
                ("header_reserved_first", 56),
                ("header_reserved_last", 63),
                ("slot_meta_first", meta_start),
                ("slot_meta_mid", meta_start + 17),
                ("slot_meta_reserved", meta_start + 45),
                ("slot_meta_last", mel_start - 1),
                ("mel_first", mel_start),
                ("mel_mid", mel_start + ((len(bank_bytes) - mel_start) // 2)),
                ("mel_last", len(bank_bytes) - 1),
            ]
            for label, pos in corrupt_positions:
                corrupted = bytearray(bank_bytes)
                corrupted[pos] ^= 0x01
                with self.subTest(corrupt=label, pos=pos):
                    with self.assertRaises(inspect_vlb1.InspectError):
                        inspect_vlb1.validate_bank_bytes(bytes(corrupted))

            # CLI exit code on corrupted file must be non-zero
            bad_path = tmp / "bad.vlb1"
            corrupted_mel = bytearray(bank_bytes)
            corrupted_mel[mel_start + 10] ^= 0x80
            bad_path.write_bytes(bytes(corrupted_mel))
            proc = subprocess.run(
                [sys.executable, "-I", str(SCRIPT_DIR / "inspect_vlb1.py"), str(bad_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("INVALID:", proc.stderr)

            # Non-finite FP16 values with valid CRCs must still be rejected
            for label, bad_fp16 in (
                ("quiet_nan", 0x7E00),
                ("sig_nan", 0x7C01),
                ("pos_inf", 0x7C00),
                ("neg_inf", 0xFC00),
            ):
                with self.subTest(bad_fp16=label):
                    buf = bytearray(bank_bytes)
                    struct.pack_into("<H", buf, mel_start, bad_fp16)
                    recompute_bank_crcs(buf)
                    with self.assertRaises(inspect_vlb1.InspectError):
                        inspect_vlb1.validate_bank_bytes(bytes(buf))

            # Truncation and extra trailing byte must fail
            with self.assertRaises(inspect_vlb1.InspectError):
                inspect_vlb1.validate_bank_bytes(bank_bytes[:-1])
            with self.assertRaises(inspect_vlb1.InspectError):
                inspect_vlb1.validate_bank_bytes(bank_bytes + b"\x00")

            # Valid plasticity section accepted; invalid plasticity rejected
            with_plast = bytearray(bank_bytes)
            struct.pack_into("<I", with_plast, 24, build_vlb1.FLAG_HAS_PLASTICITY)
            with_plast.extend(b"\x00" * (16 * build_vlb1.PLASTICITY_SIZE))
            recompute_bank_crcs(with_plast)
            info_p = inspect_vlb1.validate_bank_bytes(bytes(with_plast))
            self.assertTrue(info_p["header"]["has_plasticity"])
            self.assertEqual(len(info_p["plasticity"]), 16)

            bad_plast = bytearray(with_plast)
            # Set backoff_stage = 4 (out of range 0..3) at slot 0 offset 32 inside plasticity
            plast_start = len(bank_bytes)
            bad_plast[plast_start + 32] = 4
            recompute_bank_crcs(bad_plast)
            with self.assertRaises(inspect_vlb1.InspectError):
                inspect_vlb1.validate_bank_bytes(bytes(bad_plast))

            # Recomputed-CRC structural violations in header and slot_meta must still fail
            structural_mutations = [
                ("hdr_reserved_nonzero", lambda b: b.__setitem__(56, 1)),
                ("slot_reserved_nonzero", lambda b: b.__setitem__(meta_start + 32, 1)),
                ("slot_tone_oob", lambda b: b.__setitem__(meta_start + 28, 5)),
                ("slot_gain_oob", lambda b: struct.pack_into("<H", b, meta_start + 26, 32768)),
                ("slot_dir_bad_bit", lambda b: b.__setitem__(meta_start + 30, 1)),
                ("slot_flag_bad_bit", lambda b: b.__setitem__(meta_start + 31, 4)),
            ]
            for label, mutate in structural_mutations:
                with self.subTest(structural=label):
                    buf = bytearray(bank_bytes)
                    mutate(buf)
                    recompute_bank_crcs(buf)
                    with self.assertRaises(inspect_vlb1.InspectError):
                        inspect_vlb1.validate_bank_bytes(bytes(buf))

    def test_manifest_json_rejections(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vlb1_manifest_") as td:
            tmp = Path(td)
            manifest_path, base = create_valid_dataset(tmp, slot_count=16)

            # Duplicate JSON key
            dup_json = tmp / "dup.json"
            dup_text = json.dumps(base)
            dup_text = dup_text.replace('"gain":', '"gain": 0.5, "gain":', 1)
            dup_json.write_text(dup_text, encoding="utf-8")
            with self.assertRaisesRegex(build_vlb1.BuildError, "duplicate JSON key"):
                build_vlb1.build_bank_bytes(dup_json)

            # Non-standard JSON NaN
            nan_json = tmp / "nan.json"
            nan_text = json.dumps(base).replace('"gain": ' + str(base[0]["gain"]), '"gain": NaN', 1)
            nan_json.write_text(nan_text, encoding="utf-8")
            with self.assertRaisesRegex(build_vlb1.BuildError, "non-standard JSON"):
                build_vlb1.build_bank_bytes(nan_json)

            # Forbidden text fields and arbitrary unknown fields
            for bad_key in ("text", "transcript", "phrase", "unknown_extra"):
                with self.subTest(bad_key=bad_key):
                    bad = json.loads(json.dumps(base))
                    bad[0][bad_key] = "nope"
                    p = tmp / f"bad_{bad_key}.json"
                    p.write_text(json.dumps(bad), encoding="utf-8")
                    with self.assertRaises(build_vlb1.BuildError):
                        build_vlb1.build_bank_bytes(p)

            # Missing each required key
            for req_key in sorted(build_vlb1.REQUIRED_SLOT_KEYS):
                with self.subTest(missing=req_key):
                    bad = json.loads(json.dumps(base))
                    del bad[0][req_key]
                    p = tmp / f"missing_{req_key}.json"
                    p.write_text(json.dumps(bad), encoding="utf-8")
                    with self.assertRaisesRegex(build_vlb1.BuildError, "missing required"):
                        build_vlb1.build_bank_bytes(p)

            # Invalid field domains
            invalid_cases = [
                ("bad_tone", {"tone": "angry"}),
                ("scene_255", {"scene": 255}),
                ("scene_neg", {"scene": -1}),
                ("scene_bool", {"scene": True}),
                ("scene_str", {"scene": "kitchen"}),
                ("dir_empty", {"directives": []}),
                ("dir_bad", {"directives": ["whisper"]}),
                ("dir_dup", {"directives": ["respond", "respond"]}),
                ("gain_neg", {"gain": -0.01}),
                ("gain_gt1", {"gain": 1.01}),
                ("gain_bool", {"gain": True}),
                ("score_lt_neg1", {"base_score": -1.01}),
                ("score_gt1", {"base_score": 1.01}),
                ("score_bool", {"base_score": False}),
            ]
            for label, patch in invalid_cases:
                with self.subTest(case=label):
                    bad = json.loads(json.dumps(base))
                    bad[0].update(patch)
                    p = tmp / f"invalid_{label}.json"
                    p.write_text(json.dumps(bad), encoding="utf-8")
                    with self.assertRaises(build_vlb1.BuildError):
                        build_vlb1.build_bank_bytes(p)

            # Coverage and slot count rejections
            p_short = tmp / "short15.json"
            p_short.write_text(json.dumps(base[:15]), encoding="utf-8")
            with self.assertRaisesRegex(build_vlb1.BuildError, "slot count"):
                build_vlb1.build_bank_bytes(p_short)

            p_long = tmp / "long65.json"
            p_long.write_text(json.dumps((base * 5)[:65]), encoding="utf-8")
            with self.assertRaisesRegex(build_vlb1.BuildError, "slot count"):
                build_vlb1.build_bank_bytes(p_long)

            # Fewer than 3 slots for one tone
            bad_tone_cov = json.loads(json.dumps(base))
            for entry in bad_tone_cov:
                if entry["tone"] == "sleepy":
                    entry["tone"] = "calm"
                    break
            p_tone = tmp / "tone_cov.json"
            p_tone.write_text(json.dumps(bad_tone_cov), encoding="utf-8")
            with self.assertRaisesRegex(build_vlb1.BuildError, "minimum is 3"):
                build_vlb1.build_bank_bytes(p_tone)

            # Missing initiate for a tone
            bad_no_init = json.loads(json.dumps(base))
            for entry in bad_no_init:
                if entry["tone"] == "warm":
                    entry["directives"] = ["respond"]
            p_no_init = tmp / "no_init.json"
            p_no_init.write_text(json.dumps(bad_no_init), encoding="utf-8")
            with self.assertRaisesRegex(build_vlb1.BuildError, "initiate"):
                build_vlb1.build_bank_bytes(p_no_init)

            # Missing respond for a tone
            bad_no_resp = json.loads(json.dumps(base))
            for entry in bad_no_resp:
                if entry["tone"] == "curious":
                    entry["directives"] = ["initiate"]
            p_no_resp = tmp / "no_resp.json"
            p_no_resp.write_text(json.dumps(bad_no_resp), encoding="utf-8")
            with self.assertRaisesRegex(build_vlb1.BuildError, "respond"):
                build_vlb1.build_bank_bytes(p_no_resp)

    def test_path_security_rejections(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vlb1_path_") as td:
            outer = Path(td)
            sub = outer / "bank_dir"
            sub.mkdir()
            manifest_path, base = create_valid_dataset(sub, slot_count=16)

            outside_wav = outer / "outside.wav"
            write_pcm_wav(outside_wav, make_synthetic_tone_pcm(6144, 220.0))

            for label, bad_wav in (
                ("parent_traversal", "../outside.wav"),
                ("nested_dotdot", "clips/../clips/slot_00_calm.wav"),
                ("abs_posix", "/etc/passwd"),
                ("abs_resolved", str(outside_wav)),
                ("backslash", "clips\\slot_00_calm.wav"),
                ("missing_file", "clips/does_not_exist.wav"),
            ):
                with self.subTest(path_case=label):
                    bad = json.loads(json.dumps(base))
                    bad[0]["wav"] = bad_wav
                    p = sub / f"path_{label}.json"
                    p.write_text(json.dumps(bad), encoding="utf-8")
                    with self.assertRaises(build_vlb1.BuildError):
                        build_vlb1.build_bank_bytes(p)

            # Symlink rejection: test real symlink when OS allows, plus deterministic lstat mock.
            link_path = sub / "clips" / "sym.wav"
            symlink_created = False
            try:
                os.symlink(str(sub / "clips" / "slot_00_calm.wav"), str(link_path))
                symlink_created = True
            except (OSError, NotImplementedError):
                symlink_created = False

            if symlink_created:
                bad = json.loads(json.dumps(base))
                bad[0]["wav"] = "clips/sym.wav"
                p_sym = sub / "path_sym.json"
                p_sym.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaisesRegex(build_vlb1.BuildError, "symlink"):
                    build_vlb1.build_bank_bytes(p_sym)

            real_lstat = os.lstat

            def fake_lstat(path_arg: os.PathLike[str] | str) -> os.stat_result:
                res = real_lstat(path_arg)
                if Path(path_arg).name == "slot_00_calm.wav":
                    lst = list(res)
                    lst[0] = (lst[0] & ~stat.S_IFMT(lst[0])) | stat.S_IFLNK
                    return os.stat_result(lst)
                return res

            with mock.patch("os.lstat", side_effect=fake_lstat):
                with self.assertRaisesRegex(build_vlb1.BuildError, "symlink"):
                    build_vlb1.build_bank_bytes(manifest_path)

    def test_wav_format_and_signal_quality_rejections(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vlb1_wav_") as td:
            tmp = Path(td)
            _, base = create_valid_dataset(tmp, slot_count=16)

            def check_bad_wav(name: str, wav_path: Path, pattern: str) -> None:
                bad = json.loads(json.dumps(base))
                bad[0]["wav"] = wav_path.relative_to(tmp).as_posix()
                p = tmp / f"m_{name}.json"
                p.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaisesRegex(build_vlb1.BuildError, pattern):
                    build_vlb1.build_bank_bytes(p)

            # Wrong sample rate
            w_sr = tmp / "clips" / "sr16k.wav"
            write_pcm_wav(w_sr, make_synthetic_tone_pcm(6144, 220.0), sample_rate=16000)
            check_bad_wav("sr16k", w_sr, "sample rate")

            # Stereo
            w_stereo = tmp / "clips" / "stereo.wav"
            mono = make_synthetic_tone_pcm(6144, 220.0)
            stereo = np.column_stack((mono, mono)).reshape(-1)
            write_pcm_wav(w_stereo, stereo, channels=2)
            check_bad_wav("stereo", w_stereo, "channels")

            # 8-bit sample width
            w_8bit = tmp / "clips" / "u8.wav"
            write_pcm_wav(w_8bit, np.full(6144, 128, dtype=np.uint8), sampwidth=1)
            check_bad_wav("u8", w_8bit, "sample width")

            # 24-bit sample width
            w_24bit = tmp / "clips" / "i24.wav"
            write_pcm_wav(w_24bit, np.zeros(6144, dtype="<i4"), sampwidth=3)
            check_bad_wav("i24", w_24bit, "sample width")

            # Non-PCM / invalid WAV
            w_badfmt = tmp / "clips" / "notwav.wav"
            w_badfmt.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x03\x00\x01\x00")
            check_bad_wav("notwav", w_badfmt, "invalid or unsupported WAV")

            # Too short (< 0.1 s = 2400 samples)
            w_short = tmp / "clips" / "short.wav"
            write_pcm_wav(w_short, make_synthetic_tone_pcm(2399, 220.0))
            check_bad_wav("short", w_short, "duration")

            # Too long (> 2.0 s = 48000 samples)
            w_long = tmp / "clips" / "long.wav"
            write_pcm_wav(w_long, make_synthetic_tone_pcm(48001, 220.0))
            check_bad_wav("long", w_long, "duration")

            # Clipping: 3 consecutive at +32767 rejected
            w_clip_pos = tmp / "clips" / "clip_pos.wav"
            pcm_cp = make_synthetic_tone_pcm(6144, 220.0)
            pcm_cp[100:103] = 32767
            write_pcm_wav(w_clip_pos, pcm_cp)
            check_bad_wav("clip_pos", w_clip_pos, "clipping")

            # Clipping: 3 consecutive at -32768 rejected
            w_clip_neg = tmp / "clips" / "clip_neg.wav"
            pcm_cn = make_synthetic_tone_pcm(6144, 220.0)
            pcm_cn[200:203] = -32768
            write_pcm_wav(w_clip_neg, pcm_cn)
            check_bad_wav("clip_neg", w_clip_neg, "clipping")

            # Only 2 consecutive samples at limit must be allowed
            w_clip_ok = tmp / "clips" / "clip_ok2.wav"
            pcm_ok = make_synthetic_tone_pcm(6144, 220.0)
            pcm_ok[100:102] = 32767
            write_pcm_wav(w_clip_ok, pcm_ok)
            ok_manifest = json.loads(json.dumps(base))
            ok_manifest[0]["wav"] = "clips/clip_ok2.wav"
            p_ok = tmp / "m_clip_ok2.json"
            p_ok.write_text(json.dumps(ok_manifest), encoding="utf-8")
            bank_ok, _ = build_vlb1.build_bank_bytes(p_ok)
            self.assertTrue(inspect_vlb1.validate_bank_bytes(bank_ok)["valid"])

            # Low RMS (< 0.003)
            w_quiet = tmp / "clips" / "quiet.wav"
            write_pcm_wav(w_quiet, make_synthetic_tone_pcm(6144, 220.0, amplitude=0.002))
            check_bad_wav("quiet", w_quiet, "RMS")

            # High DC offset (> 0.01)
            w_dc = tmp / "clips" / "dc.wav"
            pcm_dc = make_synthetic_tone_pcm(6144, 220.0, amplitude=0.2) + np.int16(500)
            write_pcm_wav(w_dc, pcm_dc)
            check_bad_wav("dc", w_dc, "DC offset")


if __name__ == "__main__":
    unittest.main(verbosity=2)
