#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Standalone Experiment C2 manifest packer (PR-SPEECH-00c2, K-51 / W1-2b).

Leak-free, license-audited, speaker/session/SHA-256 disjoint CSV manifest
compatible with speech_00c2_hearing_bench.py + deterministic negative controls
(silence, white_noise, pure_tone), offline NVMe WAV scanner, fail-closed
no-/tmp/no-symlink/no-eMMC output guards, and atomic 0644/fsync/O_NOFOLLOW
writes. Does NOT touch pack_speech_00c_manifest.py.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import re
import stat
import struct
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_day0_t3_burnin import (  # noqa: E402
    read_block_major,
    read_text_nofollow,
    validate_no_tmp_and_no_symlink,
    verify_paths_not_on_device_major,
)

EXHAUSTED_EXP_C_MANIFEST_SHA256 = "c37008e48cc30b16aa5f73c813aac01ffa65aa433f0fe078012cff97402dac53"
SESSION_ID_HASH_HEX = 8
# Split directories of a packed corpus: in <split>/<speaker>/<word>/<utt>.wav the first level is not a speaker.
CORPUS_SPLIT_DIRS = frozenset({"train", "train_fit", "train_cal", "heldout", "val", "valid", "test", "dev"})
CANDIDATE_COLUMNS = ("utt_id", "word_id", "speaker_id", "session_id", "gender_timbre", "wav_path", "license_spdx")
MANIFEST_COLUMNS = ("utt_id", "word_id", "speaker_id", "split", "wav_path", "pcm_sha256", "license_spdx", "duration_sec")
NEG_CONTROL_COLUMNS = ("control_id", "control_type", "wav_path", "pcm_sha256", "duration_sec", "seed")
VALID_SPLITS = ("train_fit", "train_cal", "heldout")
DURATION_BINS = ("lt_0.35s", "0.35_0.55s", "gt_0.55s")

SAMPLE_RATE_HZ = 16000
MIN_DURATION_SEC, MAX_DURATION_SEC = 0.15, 2.50
DEFAULT_MIN_HELDOUT_SPEAKERS = 24
DEFAULT_MIN_HELDOUT_UTTS = 768
DEFAULT_MIN_WORDS = 20
DEFAULT_MAX_GENDER_SKEW = 0.15
DEFAULT_MIN_SNR_DB = 10.0
DEFAULT_MAX_CLIP_RATIO = 0.01
DEFAULT_TRAIN_CAL_FRACTION = 0.25
DEFAULT_HELDOUT_SPEAKER_FRACTION = 0.30
DEFAULT_NEG_SILENCE_COUNT = 8
DEFAULT_NEG_NOISE_COUNT = 8
DEFAULT_NEG_PURE_TONE_COUNT = 8
DEFAULT_SEED = 20261229
DEFAULT_EMMC_DEV = "mmcblk0"
PURE_TONE_FREQS_HZ = (440.0, 660.0, 880.0, 1000.0, 1320.0, 1760.0, 2200.0, 3000.0)
PURE_TONE_AMPLITUDE = 8192.0

SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._:-]+$")
ALLOWED_LICENSES = frozenset({
    "MIT", "APACHE-2.0", "BSD", "BSD-2-CLAUSE", "BSD-3-CLAUSE", "BSD-3-CLAUSE-CLEAR",
    "CC0", "CC0-1.0", "CC-BY", "CC-BY-2.0", "CC-BY-3.0", "CC-BY-4.0",
})
FORBIDDEN_LICENSE_TOKENS = ("-NC", "-SA", "GPL", "PROPRIETARY", "UNKNOWN", "ALL-RIGHTS")


class PackerError(ValueError):
    """Fail-closed validation or packing error for Experiment C2."""


@dataclass(frozen=True)
class CandidateClip:
    utt_id: str
    word_id: str
    speaker_id: str
    session_id: str
    gender_timbre: str
    wav_path: Path
    rel_wav_path: str
    license_spdx: str
    session_label: str = ""  # session_id as written in the CSV; empty when the CSV has none


@dataclass(frozen=True)
class ValidatedClip:
    utt_id: str
    word_id: str
    speaker_id: str
    session_id: str
    gender_timbre: str
    wav_path: Path
    rel_wav_path: str
    pcm_sha256: str
    license_spdx: str
    duration_sec: float
    duration_bin: str
    snr_db: float
    clip_ratio: float


def derive_speaker_session_id(speaker_id: str) -> str:
    """Deterministic session_id of a speaker whose corpus metadata carries no session label."""
    if not isinstance(speaker_id, str) or not SAFE_ID_RE.fullmatch(speaker_id):
        raise PackerError(f"cannot derive session_id from speaker_id={speaker_id!r}")
    return f"s_{hashlib.sha256(speaker_id.encode('utf-8')).hexdigest()[:SESSION_ID_HASH_HEX]}"


def check_session_speaker_map(pairs: Iterable[Tuple[str, str]]) -> Dict[str, str]:
    """Map session_id -> speaker_id over (speaker_id, session_id) pairs; two speakers on one session fail closed.

    One speaker may own several sessions: those are real recordings of the same person.
    """
    owner: Dict[str, str] = {}
    for spk, ses in pairs:
        first = owner.setdefault(ses, spk)
        if first != spk:
            raise PackerError(
                f"session_id collision: session {ses!r} shared by multiple speakers {sorted((first, spk))}; "
                "a constant placeholder label can be replaced with --derive-session-ids"
            )
    return owner


def _deepest_existing_ancestor(path: Path) -> Path:
    cur = path if path.is_absolute() else (Path.cwd() / path)
    while not cur.exists() and not cur.is_symlink():
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return cur


def _validate_output_path(
    path: Path,
    label: str,
    *,
    sys_block_root: Path = Path("/sys/block"),
    emmc_dev: str = DEFAULT_EMMC_DEV,
    allow_missing_emmc_dev: bool = False,
) -> Path:
    """Fail-closed guard: reject /tmp, symlinks, and eMMC (mmcblk0) write targets."""
    if not emmc_dev or "/" in emmc_dev or "\\" in emmc_dev or emmc_dev in (".", ".."):
        raise PackerError(f"invalid --emmc-dev device name: {emmc_dev!r}")
    try:
        checked = validate_no_tmp_and_no_symlink(path, label)
    except ValueError as exc:
        raise PackerError(str(exc)) from exc
    dev_file = sys_block_root / emmc_dev / "dev"
    if not dev_file.exists():
        if allow_missing_emmc_dev:
            return checked
        raise PackerError(f"eMMC device descriptor missing under {sys_block_root}: {emmc_dev}")
    try:
        emmc_major = read_block_major(sys_block_root, emmc_dev)
        probe = _deepest_existing_ancestor(checked)
        verify_paths_not_on_device_major((probe,), emmc_major, required_paths=())
    except (RuntimeError, ValueError, OSError) as exc:
        raise PackerError(f"eMMC write guard rejected {label} ({path}): {exc}") from exc
    return checked


def validate_license_spdx(raw_license: str) -> str:
    """Fail-closed license allowlist: MIT, Apache-2.0, BSD, CC0, CC-BY only."""
    if not isinstance(raw_license, str) or not raw_license.strip():
        raise PackerError("empty or non-string license_spdx")
    cleaned = raw_license.strip()
    upper = cleaned.upper()
    for tok in FORBIDDEN_LICENSE_TOKENS:
        if tok in upper:
            raise PackerError(f"forbidden license_spdx '{cleaned}' (matched '{tok}')")
    if upper not in ALLOWED_LICENSES:
        raise PackerError(f"unlisted license_spdx '{cleaned}' rejected by fail-closed allowlist")
    return cleaned


def duration_bin_for(duration_sec: float) -> str:
    return "lt_0.35s" if duration_sec < 0.35 else ("0.35_0.55s" if duration_sec <= 0.55 else "gt_0.55s")


def _compute_snr_and_clip(samples: Sequence[int]) -> tuple[float, float]:
    n = len(samples)
    if n == 0:
        raise PackerError("empty PCM sample buffer")
    clip_ratio = sum(1 for s in samples if s >= 32767 or s <= -32768) / float(n)
    frame_len = 160
    powers = [
        sum((s / 32768.0) ** 2 for s in samples[i : i + frame_len]) / float(len(samples[i : i + frame_len]))
        for i in range(0, n, frame_len)
        if len(samples[i : i + frame_len]) >= frame_len // 2
    ]
    if not powers:
        raise PackerError("clip too short for frame SNR analysis")
    powers.sort()
    k = max(1, int(math.floor(0.20 * len(powers))))
    noise_p = sum(powers[:k]) / float(k)
    sig_p = sum(powers[-k:]) / float(k)
    if sig_p <= 1e-12:
        return -100.0, clip_ratio
    return float(10.0 * math.log10(sig_p / max(noise_p, 1e-12))), float(clip_ratio)


def inspect_wav_pcm16_16k(
    wav_path: Path, *, min_snr_db: float = DEFAULT_MIN_SNR_DB, max_clip_ratio: float = DEFAULT_MAX_CLIP_RATIO,
    min_dur_sec: float = MIN_DURATION_SEC, max_dur_sec: float = MAX_DURATION_SEC,
) -> tuple[str, float, float, float]:
    """Validate 16 kHz mono 16-bit uncompressed PCM WAV; return (pcm_sha256, dur, snr_db, clip)."""
    if wav_path.is_symlink():
        raise PackerError(f"WAV symlink rejected (O_NOFOLLOW policy): {wav_path}")
    if not wav_path.is_file():
        raise PackerError(f"WAV file not found: {wav_path}")
    try:
        fd = os.open(str(wav_path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        raise PackerError(f"failed to open WAV with O_NOFOLLOW {wav_path}: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise PackerError(f"WAV is not a regular file: {wav_path}")
        with os.fdopen(fd, "rb") as raw_fh, wave.open(raw_fh, "rb") as wf:
            if wf.getcomptype() != "NONE":
                raise PackerError(f"WAV {wav_path} must be uncompressed PCM, got {wf.getcomptype()}")
            n_ch, sw, sr, n_frames = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
            if n_ch != 1 or sw != 2 or sr != SAMPLE_RATE_HZ or n_frames <= 0:
                raise PackerError(
                    f"WAV {wav_path} must be 16 kHz mono 16-bit PCM, got ch={n_ch} sw={sw} sr={sr} n={n_frames}"
                )
            raw = wf.readframes(n_frames)
    except (wave.Error, EOFError, OSError) as exc:
        raise PackerError(f"invalid WAV {wav_path}: {exc}") from exc
    if len(raw) != n_frames * 2:
        raise PackerError(f"truncated WAV payload in {wav_path}")
    dur = n_frames / float(SAMPLE_RATE_HZ)
    if dur < min_dur_sec or dur > max_dur_sec:
        raise PackerError(f"WAV {wav_path} duration {dur:.3f}s outside [{min_dur_sec}, {max_dur_sec}]s")
    snr_db, clip_ratio = _compute_snr_and_clip(struct.unpack(f"<{n_frames}h", raw))
    if snr_db < min_snr_db:
        raise PackerError(f"WAV {wav_path} SNR {snr_db:.2f} dB < {min_snr_db:.2f} dB")
    if clip_ratio > max_clip_ratio:
        raise PackerError(f"WAV {wav_path} clip_ratio {clip_ratio:.4f} > {max_clip_ratio:.4f}")
    return hashlib.sha256(raw).hexdigest(), dur, snr_db, clip_ratio


def load_exclusions(
    exclusions_json: Optional[Path] = None, exp_c_manifest_csv: Optional[Path] = None,
) -> tuple[set[str], set[str], set[str]]:
    """Load excluded speakers, sessions, and pcm_sha256 from Exp C manifest and/or JSON."""
    ex_spk, ex_ses, ex_sha = set(), set(), set()
    if exclusions_json is not None:
        if not exclusions_json.is_file():
            raise PackerError(f"exclusions JSON not found: {exclusions_json}")
        try:
            raw_json = read_text_nofollow(exclusions_json)
        except OSError as exc:
            raise PackerError(f"failed to read exclusions JSON {exclusions_json}: {exc}") from exc
        data = json.loads(raw_json)
        if not isinstance(data, dict):
            raise PackerError("exclusions JSON must be an object")
        ex_spk.update(str(s).strip() for s in data.get("speakers", []))
        ex_ses.update(str(s).strip() for s in data.get("sessions", []))
        for h in data.get("pcm_sha256", []):
            hv = str(h).strip().lower()
            if not SHA256_HEX_RE.fullmatch(hv):
                raise PackerError(f"invalid exclusion pcm_sha256: {h!r}")
            ex_sha.add(hv)
    if exp_c_manifest_csv is not None:
        if not exp_c_manifest_csv.is_file():
            raise PackerError(f"Exp C manifest CSV not found: {exp_c_manifest_csv}")
        try:
            raw_csv = read_text_nofollow(exp_c_manifest_csv)
        except OSError as exc:
            raise PackerError(f"failed to read Exp C manifest {exp_c_manifest_csv}: {exc}") from exc
        for row in csv.DictReader(io.StringIO(raw_csv)):
            if row.get("speaker_id"):
                ex_spk.add(row["speaker_id"].strip())
            if row.get("session_id"):
                ex_ses.add(row["session_id"].strip())
            if row.get("pcm_sha256"):
                ex_sha.add(row["pcm_sha256"].strip().lower())
    return ex_spk, ex_ses, ex_sha


def _load_speaker_map(speaker_map_json: Optional[Path]) -> dict[str, str]:
    if speaker_map_json is None:
        return {}
    if not speaker_map_json.is_file():
        raise PackerError(f"speaker map JSON not found: {speaker_map_json}")
    try:
        raw = read_text_nofollow(speaker_map_json)
    except OSError as exc:
        raise PackerError(f"failed to read speaker map JSON {speaker_map_json}: {exc}") from exc
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise PackerError("speaker map JSON must be an object mapping speaker_id -> gender_timbre")
    out: dict[str, str] = {}
    for spk, val in data.items():
        spk_s = str(spk).strip()
        if not spk_s or not SAFE_ID_RE.fullmatch(spk_s):
            raise PackerError(f"invalid speaker_id in speaker map: {spk!r}")
        g_raw = val.get("gender_timbre") if isinstance(val, dict) else val
        if not isinstance(g_raw, str) or not g_raw.strip() or not SAFE_ID_RE.fullmatch(g_raw.strip()):
            raise PackerError(f"invalid gender_timbre for speaker '{spk_s}' in speaker map")
        out[spk_s] = g_raw.strip().lower()
    return out


def _parse_scanned_wav_metadata(rel_p: Path, speaker_map: dict[str, str]) -> tuple[str, str, str, str, str]:
    """Extract (utt_id, word_id, speaker_id, session_label, gender_timbre) from relative WAV path.

    session_label is empty for the layouts without a session level.

    Supported deterministic layouts under wav_dir:
      - 5-part: <gender_timbre>/<speaker_id>/<session_id>/<word_id>/<utt_id>.wav
      - 4-part: <speaker_id>/<session_id>/<word_id>/<utt_id>.wav (requires speaker_map entry)
      - 4-part: <split>/<speaker_id>/<word_id>/<utt_id>.wav (requires speaker_map entry)
      - 3-part: <speaker_id>/<word_id>/<utt_id>.wav (requires speaker_map entry)
    """
    parts = rel_p.parts
    if len(parts) == 5:
        gender, spk, ses, word, fname = parts
        utt = Path(fname).stem
    elif len(parts) in (3, 4):
        if len(parts) == 3:
            spk, word, fname = parts
            ses = ""
        elif parts[0] in CORPUS_SPLIT_DIRS and parts[0] not in speaker_map:
            _split, spk, word, fname = parts
            ses = ""
        else:
            spk, ses, word, fname = parts
        utt = Path(fname).stem
        if spk not in speaker_map:
            raise PackerError(f"missing gender_timbre in speaker_map for {len(parts)}-level path: {rel_p.as_posix()}")
        gender = speaker_map[spk]
    else:
        raise PackerError(
            f"unsupported WAV path layout '{rel_p.as_posix()}': expected "
            "<gender>/<speaker>/<session>/<word>/<utt>.wav, <speaker>/<session>/<word>/<utt>.wav, "
            "<split>/<speaker>/<word>/<utt>.wav or <speaker>/<word>/<utt>.wav"
        )
    if spk in speaker_map and speaker_map[spk] != gender.lower():
        raise PackerError(f"gender_timbre mismatch for speaker '{spk}' at {rel_p.as_posix()}")
    for label, val in (
        ("utt_id", utt), ("word_id", word), ("speaker_id", spk), ("session_id", ses), ("gender_timbre", gender),
    ):
        if label == "session_id" and not val and len(parts) != 5:
            continue
        if not val or not SAFE_ID_RE.fullmatch(val):
            raise PackerError(f"invalid {label}={val!r} in {rel_p.as_posix()}")
    return utt, word, spk, ses, gender.lower()


def scan_wav_dir_to_candidates(
    wav_dir: Path,
    out_candidates_csv: Path,
    *,
    default_license_spdx: str,
    speaker_map_json: Optional[Path] = None,
    exclusions_json: Optional[Path] = None,
    exp_c_manifest_csv: Optional[Path] = None,
    min_snr_db: float = DEFAULT_MIN_SNR_DB,
    max_clip_ratio: float = DEFAULT_MAX_CLIP_RATIO,
    min_dur_sec: float = MIN_DURATION_SEC,
    max_dur_sec: float = MAX_DURATION_SEC,
    derive_session_ids: bool = False,
    sys_block_root: Path = Path("/sys/block"),
    emmc_dev: str = DEFAULT_EMMC_DEV,
    allow_missing_emmc_dev: bool = False,
) -> dict[str, Any]:
    """Offline local NVMe WAV scanner/filter producing a validated candidates CSV + .sha256."""
    try:
        validate_no_tmp_and_no_symlink(wav_dir, "wav_dir")
    except ValueError as exc:
        raise PackerError(str(exc)) from exc
    if not wav_dir.is_dir():
        raise PackerError(f"wav_dir not found or not a directory: {wav_dir}")
    _validate_output_path(out_candidates_csv, "out_candidates_csv", sys_block_root=sys_block_root, emmc_dev=emmc_dev, allow_missing_emmc_dev=allow_missing_emmc_dev)
    lic = validate_license_spdx(default_license_spdx)
    ex_spk, ex_ses, ex_sha = load_exclusions(exclusions_json, exp_c_manifest_csv)
    speaker_map = _load_speaker_map(speaker_map_json)

    wav_root = wav_dir.resolve()
    wav_files: list[Path] = []
    for root_str, dirnames, filenames in os.walk(str(wav_root), followlinks=False):
        root_p = Path(root_str)
        dirnames.sort()
        for d in dirnames:
            dp = root_p / d
            if dp.is_symlink():
                raise PackerError(f"symlink directory rejected under wav_dir: {dp}")
        for fn in sorted(filenames):
            if fn.lower().endswith(".wav"):
                fp = root_p / fn
                if fp.is_symlink():
                    raise PackerError(f"symlink WAV rejected under wav_dir: {fp}")
                wav_files.append(fp)

    rows: list[dict[str, str]] = []
    seen_utts: set[str] = set()
    seen_shas: set[str] = set()
    rejected: dict[str, int] = {
        "excluded_exp_c": 0, "wav_qc": 0, "duplicate_utt": 0, "duplicate_sha256": 0,
    }
    for wp in wav_files:
        rel_p = wp.relative_to(wav_root)
        utt, word, spk, label, gender = _parse_scanned_wav_metadata(rel_p, speaker_map)
        ses = label if label and not derive_session_ids else derive_speaker_session_id(spk)
        if spk in ex_spk or ses in ex_ses or label in ex_ses:
            rejected["excluded_exp_c"] += 1
            continue
        if utt in seen_utts:
            rejected["duplicate_utt"] += 1
            continue
        try:
            pcm_sha, _dur, _snr, _clip = inspect_wav_pcm16_16k(
                wp, min_snr_db=min_snr_db, max_clip_ratio=max_clip_ratio,
                min_dur_sec=min_dur_sec, max_dur_sec=max_dur_sec,
            )
        except PackerError:
            rejected["wav_qc"] += 1
            continue
        if pcm_sha in ex_sha:
            rejected["excluded_exp_c"] += 1
            continue
        if pcm_sha in seen_shas:
            rejected["duplicate_sha256"] += 1
            continue
        seen_utts.add(utt)
        seen_shas.add(pcm_sha)
        rows.append({
            "utt_id": utt, "word_id": word, "speaker_id": spk, "session_id": ses,
            "gender_timbre": gender, "wav_path": rel_p.as_posix(), "license_spdx": lic,
        })
    if not rows:
        raise PackerError(f"no valid WAV clips accepted from {wav_dir} (rejected={rejected})")
    check_session_speaker_map((r["speaker_id"], r["session_id"]) for r in rows)

    sbuf = io.StringIO()
    w = csv.DictWriter(sbuf, fieldnames=list(CANDIDATE_COLUMNS), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    cand_sha = atomic_write_bytes(
        out_candidates_csv, sbuf.getvalue().encode("utf-8"),
        sys_block_root=sys_block_root, emmc_dev=emmc_dev,
        allow_missing_emmc_dev=allow_missing_emmc_dev,
    )
    sidecar = write_sha256_sidecar(
        out_candidates_csv, cand_sha, sys_block_root=sys_block_root, emmc_dev=emmc_dev, allow_missing_emmc_dev=allow_missing_emmc_dev,
    )
    return {
        "candidates_csv": str(out_candidates_csv),
        "candidates_sha256": cand_sha,
        "candidates_sha256_file": str(sidecar),
        "wav_root": str(wav_root),
        "n_scanned": len(wav_files),
        "n_accepted": len(rows),
        "rejected_counts": rejected,
    }


def load_candidates_csv(
    candidates_csv: Path, wav_root: Optional[Path] = None, *, derive_session_ids: bool = False,
) -> list[CandidateClip]:
    """Load candidates; an absent or empty session_id is derived from speaker_id, never filled with a constant."""
    req = tuple(c for c in CANDIDATE_COLUMNS if c != "session_id")
    if not candidates_csv.is_file():
        raise PackerError(f"candidates CSV not found: {candidates_csv}")
    try:
        raw_csv = read_text_nofollow(candidates_csv)
    except OSError as exc:
        raise PackerError(f"failed to read candidates CSV {candidates_csv}: {exc}") from exc
    base_dir = wav_root.resolve() if wav_root is not None else candidates_csv.resolve().parent
    out: list[CandidateClip] = []
    reader = csv.DictReader(io.StringIO(raw_csv))
    if not reader.fieldnames or any(c not in reader.fieldnames for c in req):
        raise PackerError(f"candidates CSV must contain columns: {req}")
    for idx, row in enumerate(reader, start=2):
        v = {c: (row.get(c) or "").strip() for c in CANDIDATE_COLUMNS}
        session_label = v["session_id"]
        if SAFE_ID_RE.fullmatch(v["speaker_id"]) and (derive_session_ids or not session_label):
            v["session_id"] = derive_speaker_session_id(v["speaker_id"])
        for k in ("utt_id", "word_id", "speaker_id", "session_id", "gender_timbre"):
            if not v[k] or not SAFE_ID_RE.fullmatch(v[k]):
                raise PackerError(f"row {idx}: invalid {k}={v[k]!r}")
        lic = validate_license_spdx(v["license_spdx"])
        raw_wp = v["wav_path"]
        if not raw_wp or "\x00" in raw_wp:
            raise PackerError(f"row {idx}: invalid wav_path={raw_wp!r}")
        wp = Path(raw_wp)
        if wp.is_absolute():
            try:
                rel_p = wp.relative_to(base_dir)
            except ValueError as exc:
                raise PackerError(
                    f"row {idx}: absolute wav_path {wp} is outside wav_root {base_dir}"
                ) from exc
            abs_p = wp
        else:
            if ".." in wp.parts:
                raise PackerError(f"row {idx}: parent traversal '..' forbidden in wav_path={raw_wp!r}")
            rel_p = wp
            abs_p = base_dir / wp
        rel_str = rel_p.as_posix()
        if not rel_str or rel_str.startswith("/") or ".." in Path(rel_str).parts:
            raise PackerError(f"row {idx}: invalid relative wav_path={rel_str!r}")
        out.append(CandidateClip(
            v["utt_id"], v["word_id"], v["speaker_id"], v["session_id"],
            v["gender_timbre"].lower(), abs_p, rel_str, lic, session_label,
        ))
    if not out:
        raise PackerError("candidates CSV is empty")
    check_session_speaker_map((c.speaker_id, c.session_id) for c in out)
    return out


def atomic_write_bytes(
    target_path: Path,
    data: bytes,
    *,
    sys_block_root: Path = Path("/sys/block"),
    emmc_dev: str = DEFAULT_EMMC_DEV,
    allow_missing_emmc_dev: bool = False,
) -> str:
    """Atomically write bytes with 0644, O_NOFOLLOW, fsync, parent fsync, and NVMe/no-tmp guard."""
    _validate_output_path(target_path, "output_file", sys_block_root=sys_block_root, emmc_dev=emmc_dev, allow_missing_emmc_dev=allow_missing_emmc_dev)
    if target_path.is_symlink():
        raise PackerError(f"refusing to overwrite symlink: {target_path}")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.name}.tmp.{os.getpid()}.{random.randrange(1 << 30):08x}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(tmp_path), flags, 0o644)
    try:
        os.fchmod(fd, 0o644)
        view, pos = memoryview(data), 0
        while pos < len(data):
            pos += os.write(fd, view[pos:])
        os.fsync(fd)
    except Exception:
        os.close(fd)
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise
    os.close(fd)
    os.replace(str(tmp_path), str(target_path))
    dir_fd = os.open(str(target_path.parent), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
    return hashlib.sha256(data).hexdigest()


def write_sha256_sidecar(
    target_path: Path,
    digest_hex: str,
    *,
    sys_block_root: Path = Path("/sys/block"),
    emmc_dev: str = DEFAULT_EMMC_DEV,
    allow_missing_emmc_dev: bool = False,
) -> Path:
    sidecar = Path(f"{target_path}.sha256")
    atomic_write_bytes(
        sidecar, f"{digest_hex}  {target_path.name}\n".encode("utf-8"),
        sys_block_root=sys_block_root, emmc_dev=emmc_dev,
        allow_missing_emmc_dev=allow_missing_emmc_dev,
    )
    return sidecar


def _check_gender_balance(clips: Sequence[ValidatedClip], group_name: str, max_skew: float) -> dict[str, int]:
    counts: dict[str, int] = {}
    for c in clips:
        counts[c.gender_timbre] = counts.get(c.gender_timbre, 0) + 1
    if len(counts) < 2:
        raise PackerError(f"{group_name} lacks >=2 gender/timbre classes: {counts}")
    total, ideal = float(len(clips)), 1.0 / float(len(counts))
    worst = max(abs((v / total) - ideal) for v in counts.values())
    if worst > max_skew + 1e-12:
        raise PackerError(f"{group_name} gender/timbre skew {worst:.3f} > max {max_skew:.3f}: {counts}")
    return counts


def _assign_speaker_splits(
    clips: Sequence[ValidatedClip], *, min_heldout_speakers: int,
    heldout_speaker_fraction: float, train_cal_fraction: float, seed: int,
) -> dict[str, str]:
    if not (0.0 < heldout_speaker_fraction < 1.0) or not (0.0 < train_cal_fraction < 1.0):
        raise PackerError("split fractions must be in (0, 1)")
    spk_gender: dict[str, str] = {}
    for c in clips:
        if c.speaker_id in spk_gender and spk_gender[c.speaker_id] != c.gender_timbre:
            raise PackerError(f"speaker {c.speaker_id} has conflicting gender_timbre labels")
        spk_gender[c.speaker_id] = c.gender_timbre
    check_session_speaker_map((c.speaker_id, c.session_id) for c in clips)
    by_g: dict[str, list[str]] = {}
    for spk, g in sorted(spk_gender.items()):
        by_g.setdefault(g, []).append(spk)
    if len(by_g) < 2:
        raise PackerError(f"dataset requires >=2 gender/timbre classes, got {sorted(by_g)}")
    rng = random.Random(seed)
    for g in sorted(by_g):
        rng.shuffle(by_g[g])
    n_spk = len(spk_gender)
    target_h = max(min_heldout_speakers, int(round(n_spk * heldout_speaker_fraction)))
    if target_h >= n_spk - 1:
        raise PackerError(f"not enough speakers ({n_spk}) for min_heldout_speakers={min_heldout_speakers}")
    genders = sorted(by_g)
    per_g, rem = target_h // len(genders), target_h % len(genders)
    spk_to_split: dict[str, str] = {}
    train_by_g: dict[str, list[str]] = {}
    n_held = 0
    for idx, g in enumerate(genders):
        spks = by_g[g]
        k = per_g + (1 if idx < rem else 0)
        if k < 1 or k >= len(spks):
            raise PackerError(f"gender '{g}' has {len(spks)} speakers; cannot allocate {k} heldout and >=1 train")
        for s in spks[:k]:
            spk_to_split[s] = "heldout"
            n_held += 1
        train_by_g[g] = spks[k:]
    if n_held < min_heldout_speakers:
        raise PackerError(f"heldout speaker clusters {n_held} < required {min_heldout_speakers}")
    n_fit = n_cal = 0
    for g in genders:
        ts = train_by_g[g]
        if len(ts) < 2:
            for s in ts:
                spk_to_split[s] = "train_fit"
                n_fit += 1
            continue
        k_cal = min(len(ts) - 1, max(1, int(round(len(ts) * train_cal_fraction))))
        for s in ts[:k_cal]:
            spk_to_split[s] = "train_cal"
            n_cal += 1
        for s in ts[k_cal:]:
            spk_to_split[s] = "train_fit"
            n_fit += 1
    if n_cal < 1 or n_fit < 1:
        raise PackerError(f"train split requires >=1 train_fit and >=1 train_cal (fit={n_fit}, cal={n_cal})")
    return spk_to_split


def generate_negative_controls(
    out_dir: Path,
    *,
    silence_count: int = DEFAULT_NEG_SILENCE_COUNT,
    noise_count: int = DEFAULT_NEG_NOISE_COUNT,
    pure_tone_count: int = DEFAULT_NEG_PURE_TONE_COUNT,
    seed: int = DEFAULT_SEED,
    sys_block_root: Path = Path("/sys/block"),
    emmc_dev: str = DEFAULT_EMMC_DEV,
    allow_missing_emmc_dev: bool = False,
) -> tuple[list[dict[str, Any]], Path, str]:
    """Generate deterministic silence + white-noise + pure-tone 16 kHz PCM16 WAVs and manifest."""
    if silence_count < 1 or noise_count < 1 or pure_tone_count < 1:
        raise PackerError("silence_count, noise_count, and pure_tone_count must be >= 1")
    _validate_output_path(out_dir, "negative_controls_root", sys_block_root=sys_block_root, emmc_dev=emmc_dev, allow_missing_emmc_dev=allow_missing_emmc_dev)
    neg_dir = out_dir / "negative_controls"
    _validate_output_path(neg_dir, "negative_controls_dir", sys_block_root=sys_block_root, emmc_dev=emmc_dev, allow_missing_emmc_dev=allow_missing_emmc_dev)
    neg_dir.mkdir(parents=True, exist_ok=True)
    durations = (0.28, 0.45, 0.65)
    rows: list[dict[str, Any]] = []

    def _emit(cid: str, ctype: str, samples: list[int], dur: float, s_val: int) -> None:
        raw = struct.pack(f"<{len(samples)}h", *samples)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE_HZ)
            wf.writeframes(raw)
        wpath = neg_dir / f"{cid}.wav"
        atomic_write_bytes(wpath, buf.getvalue(), sys_block_root=sys_block_root, emmc_dev=emmc_dev, allow_missing_emmc_dev=allow_missing_emmc_dev)
        rows.append({
            "control_id": cid, "control_type": ctype, "wav_path": str(wpath),
            "pcm_sha256": hashlib.sha256(raw).hexdigest(), "duration_sec": f"{dur:.4f}", "seed": str(s_val),
        })

    for i in range(silence_count):
        dur = durations[i % len(durations)]
        _emit(f"neg_silence_{i:03d}", "silence", [0] * int(round(dur * SAMPLE_RATE_HZ)), dur, seed + i)
    for i in range(noise_count):
        dur = durations[i % len(durations)]
        rng = random.Random(seed + 10000 + i)
        samps = [
            int(max(-12000, min(12000, round(rng.gauss(0.0, 2800.0)))))
            for _ in range(int(round(dur * SAMPLE_RATE_HZ)))
        ]
        _emit(f"neg_white_noise_{i:03d}", "white_noise", samps, dur, seed + 10000 + i)
    for i in range(pure_tone_count):
        dur = durations[i % len(durations)]
        freq_hz = PURE_TONE_FREQS_HZ[i % len(PURE_TONE_FREQS_HZ)]
        n_samps = int(round(dur * SAMPLE_RATE_HZ))
        samps = [
            int(round(PURE_TONE_AMPLITUDE * math.sin(2.0 * math.pi * freq_hz * (j / float(SAMPLE_RATE_HZ)))))
            for j in range(n_samps)
        ]
        _emit(f"neg_pure_tone_{i:03d}", "pure_tone", samps, dur, seed + 20000 + i)

    sbuf = io.StringIO()
    w = csv.DictWriter(sbuf, fieldnames=list(NEG_CONTROL_COLUMNS), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    neg_csv = out_dir / "speech_00c2_negative_controls.csv"
    neg_sha = atomic_write_bytes(
        neg_csv, sbuf.getvalue().encode("utf-8"), sys_block_root=sys_block_root, emmc_dev=emmc_dev, allow_missing_emmc_dev=allow_missing_emmc_dev,
    )
    write_sha256_sidecar(neg_csv, neg_sha, sys_block_root=sys_block_root, emmc_dev=emmc_dev, allow_missing_emmc_dev=allow_missing_emmc_dev)
    return rows, neg_csv, neg_sha


def pack_c2_manifest(
    candidates_csv: Path, out_manifest_csv: Path, *, wav_root: Optional[Path] = None,
    exclusions_json: Optional[Path] = None, exp_c_manifest_csv: Optional[Path] = None,
    min_heldout_speakers: int = DEFAULT_MIN_HELDOUT_SPEAKERS,
    min_heldout_utts: int = DEFAULT_MIN_HELDOUT_UTTS,
    min_words: int = DEFAULT_MIN_WORDS,
    max_gender_skew: float = DEFAULT_MAX_GENDER_SKEW,
    min_snr_db: float = DEFAULT_MIN_SNR_DB, max_clip_ratio: float = DEFAULT_MAX_CLIP_RATIO,
    heldout_speaker_fraction: float = DEFAULT_HELDOUT_SPEAKER_FRACTION,
    train_cal_fraction: float = DEFAULT_TRAIN_CAL_FRACTION,
    neg_silence_count: int = DEFAULT_NEG_SILENCE_COUNT, neg_noise_count: int = DEFAULT_NEG_NOISE_COUNT,
    neg_pure_tone_count: int = DEFAULT_NEG_PURE_TONE_COUNT,
    require_all_duration_bins: bool = True, seed: int = DEFAULT_SEED, derive_session_ids: bool = False,
    sys_block_root: Path = Path("/sys/block"), emmc_dev: str = DEFAULT_EMMC_DEV,
    allow_missing_emmc_dev: bool = False,
) -> dict[str, Any]:
    """Validate, stratify, audit disjointness, and atomically write Experiment C2 manifest."""
    if min_heldout_speakers < 1 or min_heldout_utts < 1 or min_words < 1:
        raise PackerError("min_heldout_speakers, min_heldout_utts, and min_words must be >= 1")
    _validate_output_path(out_manifest_csv, "out_manifest_csv", sys_block_root=sys_block_root, emmc_dev=emmc_dev, allow_missing_emmc_dev=allow_missing_emmc_dev)
    _validate_output_path(out_manifest_csv.parent, "out_manifest_dir", sys_block_root=sys_block_root, emmc_dev=emmc_dev, allow_missing_emmc_dev=allow_missing_emmc_dev)
    ex_spk, ex_ses, ex_sha = load_exclusions(exclusions_json, exp_c_manifest_csv)
    cands = load_candidates_csv(candidates_csv, wav_root=wav_root, derive_session_ids=derive_session_ids)
    seen_utts, seen_shas, validated = set(), set(), []
    for c in cands:
        if c.utt_id in seen_utts:
            raise PackerError(f"duplicate utt_id: {c.utt_id}")
        if c.speaker_id in ex_spk:
            raise PackerError(f"speaker_id '{c.speaker_id}' overlaps exhausted Experiment C")
        # The label of the CSV is checked too, so deriving session ids cannot lift an exclusion.
        for ses in (c.session_id, c.session_label):
            if ses in ex_ses:
                raise PackerError(f"session_id '{ses}' overlaps exhausted Experiment C")
        pcm_sha, dur, snr_db, clip_r = inspect_wav_pcm16_16k(
            c.wav_path, min_snr_db=min_snr_db, max_clip_ratio=max_clip_ratio,
        )
        if pcm_sha in ex_sha:
            raise PackerError(f"pcm_sha256 {pcm_sha} ({c.utt_id}) overlaps exhausted Experiment C")
        if pcm_sha in seen_shas:
            raise PackerError(f"duplicate pcm_sha256 {pcm_sha} ({c.utt_id}) within candidates")
        seen_utts.add(c.utt_id)
        seen_shas.add(pcm_sha)
        validated.append(ValidatedClip(
            c.utt_id, c.word_id, c.speaker_id, c.session_id, c.gender_timbre, c.wav_path,
            c.rel_wav_path, pcm_sha, c.license_spdx, dur, duration_bin_for(dur), snr_db, clip_r,
        ))
    spk_to_split = _assign_speaker_splits(
        validated, min_heldout_speakers=min_heldout_speakers,
        heldout_speaker_fraction=heldout_speaker_fraction, train_cal_fraction=train_cal_fraction, seed=seed,
    )
    by_split: dict[str, list[ValidatedClip]] = {s: [] for s in VALID_SPLITS}
    for vc in validated:
        by_split[spk_to_split[vc.speaker_id]].append(vc)
    for i, s1 in enumerate(VALID_SPLITS):
        for s2 in VALID_SPLITS[i + 1 :]:
            if {c.speaker_id for c in by_split[s1]} & {c.speaker_id for c in by_split[s2]}:
                raise PackerError(f"speaker leak between {s1} and {s2}")
            if {c.session_id for c in by_split[s1]} & {c.session_id for c in by_split[s2]}:
                raise PackerError(f"session leak between {s1} and {s2}")
            if {c.pcm_sha256 for c in by_split[s1]} & {c.pcm_sha256 for c in by_split[s2]}:
                raise PackerError(f"pcm_sha256 leak between {s1} and {s2}")
    missing_words = sorted({c.word_id for c in by_split["heldout"]} - {c.word_id for c in by_split["train_fit"]})
    if missing_words:
        raise PackerError(f"heldout words missing in train_fit: {missing_words}")
    train_clips, heldout_clips = by_split["train_fit"] + by_split["train_cal"], by_split["heldout"]
    if len(heldout_clips) < min_heldout_utts:
        raise PackerError(f"heldout utterances {len(heldout_clips)} < required {min_heldout_utts}")
    heldout_words = {c.word_id for c in heldout_clips}
    if len(heldout_words) < min_words:
        raise PackerError(f"heldout distinct words {len(heldout_words)} < required {min_words}")
    train_gender = _check_gender_balance(train_clips, "train", max_gender_skew)
    heldout_gender = _check_gender_balance(heldout_clips, "heldout", max_gender_skew)
    dur_strat: dict[str, dict[str, int]] = {}
    for gname, gclips in (("train", train_clips), ("heldout", heldout_clips)):
        bc = {b: 0 for b in DURATION_BINS}
        for c in gclips:
            bc[c.duration_bin] += 1
        if require_all_duration_bins and any(v == 0 for v in bc.values()):
            raise PackerError(f"{gname} missing duration stratum: {bc}")
        dur_strat[gname] = bc
    sbuf = io.StringIO()
    w = csv.DictWriter(sbuf, fieldnames=list(MANIFEST_COLUMNS), lineterminator="\n")
    w.writeheader()
    for vc in sorted(validated, key=lambda c: (VALID_SPLITS.index(spk_to_split[c.speaker_id]), c.utt_id)):
        w.writerow({
            "utt_id": vc.utt_id, "word_id": vc.word_id, "speaker_id": vc.speaker_id,
            "split": spk_to_split[vc.speaker_id], "wav_path": vc.rel_wav_path,
            "pcm_sha256": vc.pcm_sha256, "license_spdx": vc.license_spdx, "duration_sec": f"{vc.duration_sec:.4f}",
        })
    csv_bytes = sbuf.getvalue().encode("utf-8")
    manifest_sha = hashlib.sha256(csv_bytes).hexdigest()
    if manifest_sha == EXHAUSTED_EXP_C_MANIFEST_SHA256:
        raise PackerError("output manifest SHA-256 equals exhausted Experiment C manifest SHA-256")
    neg_rows, neg_csv, neg_sha = generate_negative_controls(
        out_manifest_csv.parent, silence_count=neg_silence_count, noise_count=neg_noise_count,
        pure_tone_count=neg_pure_tone_count, seed=seed, sys_block_root=sys_block_root, emmc_dev=emmc_dev,
        allow_missing_emmc_dev=allow_missing_emmc_dev,
    )
    written_sha = atomic_write_bytes(
        out_manifest_csv, csv_bytes, sys_block_root=sys_block_root, emmc_dev=emmc_dev,
        allow_missing_emmc_dev=allow_missing_emmc_dev,
    )
    sidecar = write_sha256_sidecar(
        out_manifest_csv, written_sha, sys_block_root=sys_block_root, emmc_dev=emmc_dev,
        allow_missing_emmc_dev=allow_missing_emmc_dev,
    )
    neg_by_type: dict[str, int] = {}
    for nr in neg_rows:
        ct = str(nr["control_type"])
        neg_by_type[ct] = neg_by_type.get(ct, 0) + 1
    return {
        "experiment": "PR-SPEECH-00c2-manifest-packer",
        "exhausted_exp_c_manifest_sha256": EXHAUSTED_EXP_C_MANIFEST_SHA256,
        "manifest_csv": str(out_manifest_csv), "manifest_sha256": written_sha, "manifest_sha256_file": str(sidecar),
        "negative_controls_csv": str(neg_csv), "negative_controls_sha256": neg_sha,
        "negative_controls_count": len(neg_rows), "negative_controls_by_type": neg_by_type,
        "n_clips_total": len(validated), "n_clips_by_split": {s: len(by_split[s]) for s in VALID_SPLITS},
        "n_speakers_by_split": {s: len({c.speaker_id for c in by_split[s]}) for s in VALID_SPLITS},
        "n_sessions_total": len({c.session_id for c in cands}),
        "n_clips_with_derived_session_id": sum(c.session_id == derive_speaker_session_id(c.speaker_id) for c in cands),
        "n_heldout_words": len(heldout_words),
        "gender_balance": {"train": train_gender, "heldout": heldout_gender}, "duration_stratification": dur_strat,
        "min_heldout_speakers": min_heldout_speakers, "min_heldout_utts": min_heldout_utts,
        "min_words": min_words, "max_gender_skew": max_gender_skew, "seed": seed,
    }


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="PR-SPEECH-00c2 standalone manifest packer and offline WAV scanner.")
    p.add_argument("candidates_csv", nargs="?", type=Path, default=None, help="Input candidates CSV")
    p.add_argument("--scan-wav-dir", type=Path, default=None, help="Offline local NVMe WAV dir to scan")
    p.add_argument("--out-candidates", type=Path, default=None, help="Output candidates CSV for --scan-wav-dir")
    p.add_argument("--default-license-spdx", type=str, default=None, help="SPDX license for --scan-wav-dir")
    p.add_argument("--speaker-map-json", type=Path, default=None, help="Optional speaker->gender map JSON")
    p.add_argument("--out-manifest", type=Path, default=None, help="Output C2 manifest CSV")
    p.add_argument("--out-report", type=Path, default=None, help="Optional JSON report path")
    p.add_argument("--wav-root", type=Path, default=None, help="Root dir for relative wav_path")
    p.add_argument("--exclusions-json", type=Path, default=None, help="Excluded speakers/sessions/SHA-256 JSON")
    p.add_argument("--exp-c-manifest", type=Path, default=None, help="Exhausted Exp C manifest CSV to exclude")
    p.add_argument("--min-heldout-speakers", type=int, default=DEFAULT_MIN_HELDOUT_SPEAKERS)
    p.add_argument("--min-heldout-utts", type=int, default=DEFAULT_MIN_HELDOUT_UTTS)
    p.add_argument("--min-words", type=int, default=DEFAULT_MIN_WORDS)
    p.add_argument("--max-gender-skew", type=float, default=DEFAULT_MAX_GENDER_SKEW)
    p.add_argument("--min-snr-db", type=float, default=DEFAULT_MIN_SNR_DB)
    p.add_argument("--max-clip-ratio", type=float, default=DEFAULT_MAX_CLIP_RATIO)
    p.add_argument("--derive-session-ids", action="store_true",
                   help="Replace every session label with a per-speaker id (for a corpus with a constant placeholder label)")
    p.add_argument("--emmc-dev", type=str, default=DEFAULT_EMMC_DEV, help="Forbidden eMMC block device name")
    p.add_argument("--sys-block-root", type=Path, default=Path("/sys/block"), help="sysfs block root")
    p.add_argument("--allow-missing-emmc-dev", action="store_true", help="Off-target opt-out if eMMC sysfs missing")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args(argv)
    try:
        scan_rep: Optional[dict[str, Any]] = None
        cand_csv = args.candidates_csv
        wav_root = args.wav_root
        if args.scan_wav_dir is not None:
            if args.out_candidates is None:
                raise PackerError("--scan-wav-dir requires --out-candidates")
            if not args.default_license_spdx:
                raise PackerError("--scan-wav-dir requires --default-license-spdx")
            scan_rep = scan_wav_dir_to_candidates(
                args.scan_wav_dir, args.out_candidates, default_license_spdx=args.default_license_spdx,
                speaker_map_json=args.speaker_map_json, exclusions_json=args.exclusions_json,
                exp_c_manifest_csv=args.exp_c_manifest, min_snr_db=args.min_snr_db,
                max_clip_ratio=args.max_clip_ratio, derive_session_ids=args.derive_session_ids,
                sys_block_root=args.sys_block_root, emmc_dev=args.emmc_dev, allow_missing_emmc_dev=args.allow_missing_emmc_dev,
            )
            cand_csv = args.out_candidates
            if wav_root is None:
                wav_root = args.scan_wav_dir
        if args.out_manifest is not None:
            if cand_csv is None:
                raise PackerError("candidates_csv or --scan-wav-dir is required when --out-manifest is set")
            rep = pack_c2_manifest(
                cand_csv, args.out_manifest, wav_root=wav_root, exclusions_json=args.exclusions_json,
                exp_c_manifest_csv=args.exp_c_manifest, min_heldout_speakers=args.min_heldout_speakers,
                min_heldout_utts=args.min_heldout_utts, min_words=args.min_words,
                max_gender_skew=args.max_gender_skew, min_snr_db=args.min_snr_db,
                max_clip_ratio=args.max_clip_ratio, seed=args.seed,
                derive_session_ids=args.derive_session_ids, sys_block_root=args.sys_block_root,
                emmc_dev=args.emmc_dev, allow_missing_emmc_dev=args.allow_missing_emmc_dev,
            )
            if scan_rep is not None:
                rep["scan_summary"] = scan_rep
        elif scan_rep is not None:
            rep = scan_rep
        else:
            raise PackerError("specify --out-manifest and/or --scan-wav-dir")
        payload = (json.dumps(rep, indent=2, sort_keys=True) + "\n").encode("utf-8")
        if args.out_report is not None:
            atomic_write_bytes(args.out_report, payload, sys_block_root=args.sys_block_root, emmc_dev=args.emmc_dev, allow_missing_emmc_dev=args.allow_missing_emmc_dev)
        else:
            sys.stdout.write(payload.decode("utf-8"))
    except (PackerError, OSError, ValueError) as exc:
        sys.stderr.write(f"PR-SPEECH-00c2 packer error: {exc}\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
