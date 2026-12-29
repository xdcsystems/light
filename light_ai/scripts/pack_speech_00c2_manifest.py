#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Standalone Experiment C2 manifest packer (PR-SPEECH-00c2, K-51).

Leak-free, license-audited, speaker/session/SHA-256 disjoint CSV manifest
compatible with speech_00c2_hearing_bench.py + deterministic negative controls
and atomic 0644/fsync/O_NOFOLLOW writes. Does NOT touch pack_speech_00c_manifest.py.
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
from typing import Any, Sequence

EXHAUSTED_EXP_C_MANIFEST_SHA256 = "c37008e48cc30b16aa5f73c813aac01ffa65aa433f0fe078012cff97402dac53"
MANIFEST_COLUMNS = ("utt_id", "word_id", "speaker_id", "split", "wav_path", "pcm_sha256", "license_spdx", "duration_sec")
NEG_CONTROL_COLUMNS = ("control_id", "control_type", "wav_path", "pcm_sha256", "duration_sec", "seed")
VALID_SPLITS = ("train_fit", "train_cal", "heldout")
DURATION_BINS = ("lt_0.35s", "0.35_0.55s", "gt_0.55s")

SAMPLE_RATE_HZ = 16000
MIN_DURATION_SEC, MAX_DURATION_SEC = 0.15, 2.50
DEFAULT_MIN_HELDOUT_SPEAKERS = 24
DEFAULT_MAX_GENDER_SKEW = 0.15
DEFAULT_MIN_SNR_DB = 10.0
DEFAULT_MAX_CLIP_RATIO = 0.01
DEFAULT_TRAIN_CAL_FRACTION = 0.25
DEFAULT_HELDOUT_SPEAKER_FRACTION = 0.30
DEFAULT_NEG_SILENCE_COUNT = 8
DEFAULT_NEG_NOISE_COUNT = 8
DEFAULT_SEED = 20261229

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
                raise PackerError(f"WAV {wav_path} must be 16 kHz mono 16-bit PCM, got ch={n_ch} sw={sw} sr={sr} n={n_frames}")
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
    exclusions_json: Path | None = None, exp_c_manifest_csv: Path | None = None,
) -> tuple[set[str], set[str], set[str]]:
    """Load excluded speakers, sessions, and pcm_sha256 from Exp C manifest and/or JSON."""
    ex_spk, ex_ses, ex_sha = set(), set(), set()
    if exclusions_json is not None:
        if not exclusions_json.is_file():
            raise PackerError(f"exclusions JSON not found: {exclusions_json}")
        data = json.loads(exclusions_json.read_text(encoding="utf-8"))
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
        with exp_c_manifest_csv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("speaker_id"):
                    ex_spk.add(row["speaker_id"].strip())
                if row.get("session_id"):
                    ex_ses.add(row["session_id"].strip())
                if row.get("pcm_sha256"):
                    ex_sha.add(row["pcm_sha256"].strip().lower())
    return ex_spk, ex_ses, ex_sha


def load_candidates_csv(candidates_csv: Path, wav_root: Path | None = None) -> list[CandidateClip]:
    req = ("utt_id", "word_id", "speaker_id", "session_id", "gender_timbre", "wav_path", "license_spdx")
    if not candidates_csv.is_file():
        raise PackerError(f"candidates CSV not found: {candidates_csv}")
    base_dir = wav_root.resolve() if wav_root is not None else candidates_csv.resolve().parent
    out: list[CandidateClip] = []
    with candidates_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or any(c not in reader.fieldnames for c in req):
            raise PackerError(f"candidates CSV must contain columns: {req}")
        for idx, row in enumerate(reader, start=2):
            v = {c: (row.get(c) or "").strip() for c in req}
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
                v["gender_timbre"].lower(), abs_p, rel_str, lic,
            ))
    if not out:
        raise PackerError("candidates CSV is empty")
    return out


def atomic_write_bytes(target_path: Path, data: bytes) -> str:
    """Atomically write bytes with 0644, O_NOFOLLOW, fsync, and parent dir fsync."""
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


def write_sha256_sidecar(target_path: Path, digest_hex: str) -> Path:
    sidecar = Path(f"{target_path}.sha256")
    atomic_write_bytes(sidecar, f"{digest_hex}  {target_path.name}\n".encode("utf-8"))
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
    ses_spks: dict[str, set[str]] = {}
    for c in clips:
        if c.speaker_id in spk_gender and spk_gender[c.speaker_id] != c.gender_timbre:
            raise PackerError(f"speaker {c.speaker_id} has conflicting gender_timbre labels")
        spk_gender[c.speaker_id] = c.gender_timbre
        ses_spks.setdefault(c.session_id, set()).add(c.speaker_id)
    for ses, spks in ses_spks.items():
        if len(spks) > 1:
            raise PackerError(f"session {ses} shared by multiple speakers {sorted(spks)}")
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
    out_dir: Path, *, silence_count: int = DEFAULT_NEG_SILENCE_COUNT,
    noise_count: int = DEFAULT_NEG_NOISE_COUNT, seed: int = DEFAULT_SEED,
) -> tuple[list[dict[str, Any]], Path, str]:
    """Generate deterministic silence + white-noise 16 kHz PCM16 WAVs and manifest."""
    if silence_count < 1 or noise_count < 1:
        raise PackerError("silence_count and noise_count must be >= 1")
    neg_dir = out_dir / "negative_controls"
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
        atomic_write_bytes(wpath, buf.getvalue())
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
        samps = [int(max(-12000, min(12000, round(rng.gauss(0.0, 2800.0))))) for _ in range(int(round(dur * SAMPLE_RATE_HZ)))]
        _emit(f"neg_white_noise_{i:03d}", "white_noise", samps, dur, seed + 10000 + i)

    sbuf = io.StringIO()
    w = csv.DictWriter(sbuf, fieldnames=list(NEG_CONTROL_COLUMNS), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    neg_csv = out_dir / "speech_00c2_negative_controls.csv"
    neg_sha = atomic_write_bytes(neg_csv, sbuf.getvalue().encode("utf-8"))
    write_sha256_sidecar(neg_csv, neg_sha)
    return rows, neg_csv, neg_sha


def pack_c2_manifest(
    candidates_csv: Path, out_manifest_csv: Path, *, wav_root: Path | None = None,
    exclusions_json: Path | None = None, exp_c_manifest_csv: Path | None = None,
    min_heldout_speakers: int = DEFAULT_MIN_HELDOUT_SPEAKERS, max_gender_skew: float = DEFAULT_MAX_GENDER_SKEW,
    min_snr_db: float = DEFAULT_MIN_SNR_DB, max_clip_ratio: float = DEFAULT_MAX_CLIP_RATIO,
    heldout_speaker_fraction: float = DEFAULT_HELDOUT_SPEAKER_FRACTION,
    train_cal_fraction: float = DEFAULT_TRAIN_CAL_FRACTION,
    neg_silence_count: int = DEFAULT_NEG_SILENCE_COUNT, neg_noise_count: int = DEFAULT_NEG_NOISE_COUNT,
    require_all_duration_bins: bool = True, seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Validate, stratify, audit disjointness, and atomically write Experiment C2 manifest."""
    ex_spk, ex_ses, ex_sha = load_exclusions(exclusions_json, exp_c_manifest_csv)
    cands = load_candidates_csv(candidates_csv, wav_root=wav_root)
    seen_utts, seen_shas, validated = set(), set(), []
    for c in cands:
        if c.utt_id in seen_utts:
            raise PackerError(f"duplicate utt_id: {c.utt_id}")
        if c.speaker_id in ex_spk:
            raise PackerError(f"speaker_id '{c.speaker_id}' overlaps exhausted Experiment C")
        if c.session_id in ex_ses:
            raise PackerError(f"session_id '{c.session_id}' overlaps exhausted Experiment C")
        pcm_sha, dur, snr_db, clip_r = inspect_wav_pcm16_16k(c.wav_path, min_snr_db=min_snr_db, max_clip_ratio=max_clip_ratio)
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
    written_sha = atomic_write_bytes(out_manifest_csv, csv_bytes)
    sidecar = write_sha256_sidecar(out_manifest_csv, written_sha)
    neg_rows, neg_csv, neg_sha = generate_negative_controls(
        out_manifest_csv.parent, silence_count=neg_silence_count, noise_count=neg_noise_count, seed=seed,
    )
    return {
        "experiment": "PR-SPEECH-00c2-manifest-packer",
        "exhausted_exp_c_manifest_sha256": EXHAUSTED_EXP_C_MANIFEST_SHA256,
        "manifest_csv": str(out_manifest_csv), "manifest_sha256": written_sha, "manifest_sha256_file": str(sidecar),
        "negative_controls_csv": str(neg_csv), "negative_controls_sha256": neg_sha, "negative_controls_count": len(neg_rows),
        "n_clips_total": len(validated), "n_clips_by_split": {s: len(by_split[s]) for s in VALID_SPLITS},
        "n_speakers_by_split": {s: len({c.speaker_id for c in by_split[s]}) for s in VALID_SPLITS},
        "gender_balance": {"train": train_gender, "heldout": heldout_gender}, "duration_stratification": dur_strat,
        "min_heldout_speakers": min_heldout_speakers, "max_gender_skew": max_gender_skew, "seed": seed,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="PR-SPEECH-00c2 standalone manifest packer.")
    p.add_argument("candidates_csv", type=Path, help="Input candidates CSV")
    p.add_argument("--out-manifest", required=True, type=Path, help="Output C2 manifest CSV")
    p.add_argument("--out-report", type=Path, default=None, help="Optional JSON report path")
    p.add_argument("--wav-root", type=Path, default=None, help="Root dir for relative wav_path")
    p.add_argument("--exclusions-json", type=Path, default=None, help="Excluded speakers/sessions/SHA-256 JSON")
    p.add_argument("--exp-c-manifest", type=Path, default=None, help="Exhausted Exp C manifest CSV to exclude")
    p.add_argument("--min-heldout-speakers", type=int, default=DEFAULT_MIN_HELDOUT_SPEAKERS)
    p.add_argument("--max-gender-skew", type=float, default=DEFAULT_MAX_GENDER_SKEW)
    p.add_argument("--min-snr-db", type=float, default=DEFAULT_MIN_SNR_DB)
    p.add_argument("--max-clip-ratio", type=float, default=DEFAULT_MAX_CLIP_RATIO)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args(argv)
    try:
        rep = pack_c2_manifest(
            args.candidates_csv, args.out_manifest, wav_root=args.wav_root, exclusions_json=args.exclusions_json,
            exp_c_manifest_csv=args.exp_c_manifest, min_heldout_speakers=args.min_heldout_speakers,
            max_gender_skew=args.max_gender_skew, min_snr_db=args.min_snr_db,
            max_clip_ratio=args.max_clip_ratio, seed=args.seed,
        )
        payload = (json.dumps(rep, indent=2, sort_keys=True) + "\n").encode("utf-8")
        if args.out_report is not None:
            atomic_write_bytes(args.out_report, payload)
        else:
            sys.stdout.write(payload.decode("utf-8"))
    except (PackerError, OSError, ValueError) as exc:
        sys.stderr.write(f"PR-SPEECH-00c2 packer error: {exc}\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
