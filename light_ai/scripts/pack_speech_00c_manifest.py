#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pack and strictly validate Experiment C (speaker-disjoint hearing bench) CSV manifests.

Validates 16 kHz mono 16-bit PCM WAV files (no symlinks, no empty/corrupt files,
0 duplicate PCM SHA-256), enforces strict speaker separation (>= 8 heldout speakers,
>= 400 heldout utterances, >= 20/speaker, >= 8/word, 0 speaker_id overlap between
train and heldout), verifies the output directly with speech_00c_hearing_bench,
and writes atomically via .tmp + verify-before-replace with .tmp cleanup on failure.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import wave

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import speech_00c_hearing_bench as bench_00c  # noqa: E402

SAMPLE_RATE_HZ = bench_00c.DEFAULT_SAMPLE_RATE
CHANNELS = 1
SAMPWIDTH_BYTES = 2
DEFAULT_MIN_HELDOUT_SPEAKERS = bench_00c.DEFAULT_MIN_HELDOUT_SPEAKERS
DEFAULT_MIN_HELDOUT_UTTERANCES = bench_00c.DEFAULT_MIN_HELDOUT_UTTERANCES
DEFAULT_MIN_PER_SPEAKER = bench_00c.DEFAULT_MIN_UTTERANCES_PER_SPEAKER
DEFAULT_MIN_PER_WORD = bench_00c.DEFAULT_MIN_HELDOUT_UTTERANCES_PER_WORD
DEFAULT_MIN_WORDS = bench_00c.DEFAULT_MIN_WORDS
CSV_COLUMNS = ("utt_id", "word_id", "speaker_id", "split", "source_mode", "wav_path", "start_ms", "end_ms")
VALID_SOURCE_KINDS = ("isolated_word", "forced_aligned_slice")


@dataclass(frozen=True)
class UtteranceRecord:
    """Validated Experiment C utterance row ready for CSV serialization."""

    utt_id: str
    word_id: str
    speaker_id: str
    split: str
    source_mode: str
    wav_path: str
    pcm_sha256: str
    start_ms: str = ""
    end_ms: str = ""


def _ensure_no_symlink_inside(root_dir: Path, target_path: Path) -> Path:
    """Ensure target_path stays inside root_dir and traverses zero symlinks."""
    root_resolved = root_dir.resolve(strict=True)
    rel = target_path.relative_to(root_dir)
    cur = root_dir
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Symlink not allowed in dataset path: {cur}")
    resolved = target_path.resolve(strict=True)
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"Path escapes manifest root: {target_path}")
    if not resolved.is_file():
        raise ValueError(f"Path is not a regular file: {target_path}")
    return resolved


def validate_wav_16k_mono_pcm16(wav_path: Path, root_dir: Path) -> Tuple[str, str, int]:
    """Strictly validate a 16 kHz mono 16-bit PCM WAV; return (rel_posix, pcm_sha256, nframes)."""
    resolved = _ensure_no_symlink_inside(root_dir, wav_path)
    try:
        with wave.open(str(resolved), "rb") as wf:
            comptype = wf.getcomptype()
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            raw_pcm = wf.readframes(nframes)
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError(f"Invalid WAV file {wav_path}: {exc}") from exc

    if comptype != "NONE":
        raise ValueError(f"WAV must be uncompressed PCM (got {comptype}): {wav_path}")
    if framerate != SAMPLE_RATE_HZ:
        raise ValueError(f"WAV sample rate must be {SAMPLE_RATE_HZ} Hz (got {framerate}): {wav_path}")
    if nchannels != CHANNELS:
        raise ValueError(f"WAV must be mono (got {nchannels} ch): {wav_path}")
    if sampwidth != SAMPWIDTH_BYTES:
        raise ValueError(f"WAV must be 16-bit PCM (got {sampwidth * 8}-bit): {wav_path}")
    if nframes <= 0:
        raise ValueError(f"WAV has zero frames: {wav_path}")
    expected_bytes = nframes * SAMPWIDTH_BYTES * CHANNELS
    if len(raw_pcm) != expected_bytes:
        raise ValueError(f"WAV PCM byte length mismatch ({len(raw_pcm)} != {expected_bytes}): {wav_path}")

    pcm_sha256 = hashlib.sha256(raw_pcm).hexdigest()
    rel_posix = wav_path.relative_to(root_dir).as_posix()
    return rel_posix, pcm_sha256, nframes


def _validate_slice_bounds_for_frames(start_v: float, end_v: float, nframes: int, label: str) -> None:
    """Validate forced_aligned_slice bounds against actual WAV frame count (non-empty, in-bounds)."""
    if not (math.isfinite(start_v) and math.isfinite(end_v) and start_v >= 0.0 and end_v > start_v):
        raise ValueError(f"Invalid slice bounds ({start_v}, {end_v}) for {label}")
    max_ms = (nframes * 1000.0) / float(SAMPLE_RATE_HZ)
    start_frame = int(round((start_v / 1000.0) * SAMPLE_RATE_HZ))
    end_frame = int(round((end_v / 1000.0) * SAMPLE_RATE_HZ))
    if end_v > max_ms + 1e-6 or end_frame > nframes:
        raise ValueError(
            f"Slice end_ms={end_v} exceeds WAV duration {max_ms:.3f} ms ({nframes} frames) for {label}"
        )
    if start_frame < 0 or end_frame <= start_frame:
        raise ValueError(
            f"Slice ({start_v}, {end_v}) produces empty frame range [{start_frame}, {end_frame}) for {label}"
        )


def _load_slices_csv(slices_csv: Optional[Path]) -> Dict[str, Tuple[float, float]]:
    """Load optional per-file slice bounds CSV with columns wav_path,start_ms,end_ms."""
    if slices_csv is None:
        return {}
    if not slices_csv.is_file():
        raise ValueError(f"Slices CSV not found: {slices_csv}")
    bounds: Dict[str, Tuple[float, float]] = {}
    with slices_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or not {"wav_path", "start_ms", "end_ms"}.issubset(set(reader.fieldnames)):
            raise ValueError("Slices CSV must contain columns: wav_path, start_ms, end_ms")
        for row_num, row in enumerate(reader, start=2):
            key = (row.get("wav_path") or "").strip().replace("\\", "/")
            if not key:
                raise ValueError(f"Slices CSV row {row_num}: empty wav_path")
            if key in bounds:
                raise ValueError(f"Slices CSV row {row_num}: duplicate wav_path {key!r}")
            try:
                start_v = float((row.get("start_ms") or "").strip())
                end_v = float((row.get("end_ms") or "").strip())
            except ValueError as exc:
                raise ValueError(f"Slices CSV row {row_num}: invalid float start_ms/end_ms") from exc
            if not (math.isfinite(start_v) and math.isfinite(end_v) and start_v >= 0.0 and end_v > start_v):
                raise ValueError(f"Slices CSV row {row_num}: invalid slice bounds ({start_v}, {end_v})")
            bounds[key] = (start_v, end_v)
    return bounds


def _compute_safe_slice_ms(
    rel_posix: str,
    nframes: int,
    slices_map: Dict[str, Tuple[float, float]],
) -> Tuple[str, str]:
    """Compute finite start_ms/end_ms strings guaranteed to stay within WAV frame count."""
    max_ms = (nframes * 1000.0) / float(SAMPLE_RATE_HZ)
    if rel_posix in slices_map:
        start_v, end_v = slices_map[rel_posix]
        _validate_slice_bounds_for_frames(start_v, end_v, nframes, rel_posix)
        start_str = f"{start_v:.3f}"
        end_str = f"{end_v:.3f}"
        _validate_slice_bounds_for_frames(float(start_str), float(end_str), nframes, rel_posix)
        return start_str, end_str
    end_v = math.floor(max_ms * 1000.0) / 1000.0
    if int(round((end_v / 1000.0) * SAMPLE_RATE_HZ)) > nframes:
        end_v = max(0.0, end_v - 0.001)
    if end_v <= 0.0:
        raise ValueError(f"WAV duration too short for forced_aligned_slice: {rel_posix}")
    start_str = "0.000"
    end_str = f"{end_v:.3f}"
    _validate_slice_bounds_for_frames(float(start_str), float(end_str), nframes, rel_posix)
    return start_str, end_str


def _collect_wav_paths_no_symlink_dirs(input_dir: Path) -> List[Path]:
    """Walk input_dir without following symlinks and fail closed on any symlinked directory."""
    if input_dir.is_symlink():
        raise ValueError(f"Symlink directory not allowed in dataset path: {input_dir}")
    wav_paths: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(str(input_dir), followlinks=False):
        cur_dir = Path(dirpath)
        dirnames.sort()
        for dname in dirnames:
            sub = cur_dir / dname
            if sub.is_symlink():
                raise ValueError(f"Symlink directory not allowed in dataset path: {sub}")
        for fname in sorted(filenames):
            if fname.endswith(".wav"):
                wav_paths.append(cur_dir / fname)
    wav_paths.sort()
    return wav_paths


def scan_corpus_directory(
    input_dir: Path,
    root_dir: Path,
    source_kind: str = "isolated_word",
    slices_csv: Optional[Path] = None,
) -> List[UtteranceRecord]:
    """Scan <input_dir>/<split>/<speaker_id>/<word_id>/*.wav and reject duplicate PCM SHA-256."""
    if source_kind not in VALID_SOURCE_KINDS:
        raise ValueError(f"Invalid source_kind {source_kind!r}; expected one of {VALID_SOURCE_KINDS}")
    if slices_csv is not None and source_kind != "forced_aligned_slice":
        raise ValueError("slices_csv is only allowed when source_kind == 'forced_aligned_slice'")
    slices_map = _load_slices_csv(slices_csv)
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    wav_paths = _collect_wav_paths_no_symlink_dirs(input_dir)
    if not wav_paths:
        raise ValueError(f"No .wav files found in {input_dir}")

    records: List[UtteranceRecord] = []
    seen_sha: Dict[str, str] = {}
    seen_utt_ids: Set[str] = set()
    matched_slice_keys: Set[str] = set()

    for idx, wp in enumerate(wav_paths):
        rel_in = wp.relative_to(input_dir)
        parts = rel_in.parts
        if len(parts) < 4:
            raise ValueError(
                f"Expected <split>/<speaker_id>/<word_id>/<file>.wav layout (got {rel_in.as_posix()})"
            )
        split, speaker_id, word_id = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if split not in ("train", "heldout"):
            raise ValueError(f"Invalid split {split!r} in {rel_in.as_posix()} (must be train or heldout)")
        if not speaker_id or not word_id:
            raise ValueError(f"Empty speaker_id or word_id in {rel_in.as_posix()}")

        rel_posix, pcm_sha, nframes = validate_wav_16k_mono_pcm16(wp, root_dir)
        if pcm_sha in seen_sha:
            raise ValueError(f"Duplicate PCM SHA-256 detected: {rel_posix} matches {seen_sha[pcm_sha]}")
        seen_sha[pcm_sha] = rel_posix

        start_ms = ""
        end_ms = ""
        if source_kind == "forced_aligned_slice":
            if rel_posix in slices_map:
                matched_slice_keys.add(rel_posix)
            start_ms, end_ms = _compute_safe_slice_ms(rel_posix, nframes, slices_map)

        utt_id = f"{split}_{speaker_id}_{word_id}_{idx:06d}"
        if utt_id in seen_utt_ids:
            raise ValueError(f"Duplicate utt_id: {utt_id}")
        seen_utt_ids.add(utt_id)
        records.append(
            UtteranceRecord(
                utt_id=utt_id,
                word_id=word_id,
                speaker_id=speaker_id,
                split=split,
                source_mode=source_kind,
                wav_path=rel_posix,
                start_ms=start_ms,
                end_ms=end_ms,
                pcm_sha256=pcm_sha,
            )
        )

    if slices_map:
        unmatched = sorted(set(slices_map.keys()) - matched_slice_keys)
        if unmatched:
            raise ValueError(
                f"Slices CSV contains {len(unmatched)} unmatched wav_path keys: {unmatched[:5]}"
            )
    return records


def _validate_records_contract(
    records: Sequence[UtteranceRecord],
    min_heldout_speakers: int,
    min_heldout_utterances: int,
    min_per_speaker: int,
    min_per_word: int,
    min_words: int,
) -> None:
    """Check strict speaker separation, counts, and zero duplicate PCM SHA-256."""
    train_speakers: Set[str] = set()
    heldout_speakers: Set[str] = set()
    train_words: Set[str] = set()
    heldout_by_speaker: Dict[str, int] = {}
    heldout_by_word: Dict[str, int] = {}
    seen_sha: Set[str] = set()
    heldout_count = 0

    for r in records:
        if r.source_mode not in VALID_SOURCE_KINDS:
            raise ValueError(f"Invalid source_mode {r.source_mode!r} for {r.utt_id}")
        if r.source_mode == "forced_aligned_slice":
            if not r.start_ms or not r.end_ms:
                raise ValueError(f"forced_aligned_slice requires start_ms and end_ms for {r.utt_id}")
            s_val = float(r.start_ms)
            e_val = float(r.end_ms)
            if not (math.isfinite(s_val) and math.isfinite(e_val) and s_val >= 0.0 and e_val > s_val):
                raise ValueError(f"Invalid slice bounds ({r.start_ms}, {r.end_ms}) for {r.utt_id}")
        if r.pcm_sha256 in seen_sha:
            raise ValueError(f"Duplicate PCM SHA-256 in records: {r.wav_path}")
        seen_sha.add(r.pcm_sha256)
        if r.split == "train":
            train_speakers.add(r.speaker_id)
            train_words.add(r.word_id)
        elif r.split == "heldout":
            heldout_speakers.add(r.speaker_id)
            heldout_by_speaker[r.speaker_id] = heldout_by_speaker.get(r.speaker_id, 0) + 1
            heldout_by_word[r.word_id] = heldout_by_word.get(r.word_id, 0) + 1
            heldout_count += 1
        else:
            raise ValueError(f"Invalid split: {r.split!r}")

    overlap = sorted(train_speakers & heldout_speakers)
    if overlap:
        raise ValueError(f"Speaker leakage between train and heldout: {overlap}")
    missing_words = sorted(set(heldout_by_word.keys()) - train_words)
    if missing_words:
        raise ValueError(f"Heldout words missing from train split: {missing_words}")
    if len(train_words) < min_words:
        raise ValueError(f"Need >= {min_words} distinct train words (got {len(train_words)})")
    if len(heldout_speakers) < min_heldout_speakers:
        raise ValueError(f"Need >= {min_heldout_speakers} heldout speakers (got {len(heldout_speakers)})")
    if heldout_count < min_heldout_utterances:
        raise ValueError(f"Need >= {min_heldout_utterances} heldout utterances (got {heldout_count})")
    low_spk = {s: c for s, c in heldout_by_speaker.items() if c < min_per_speaker}
    if low_spk:
        raise ValueError(f"Heldout speakers below {min_per_speaker} utterances: {low_spk}")
    low_words = {w: c for w, c in heldout_by_word.items() if c < min_per_word}
    if low_words:
        raise ValueError(f"Heldout words below {min_per_word} utterances: {low_words}")


def validate_manifest_csv_file(
    manifest_path: Path,
    min_heldout_speakers: int = DEFAULT_MIN_HELDOUT_SPEAKERS,
    min_heldout_utterances: int = DEFAULT_MIN_HELDOUT_UTTERANCES,
    min_per_speaker: int = DEFAULT_MIN_PER_SPEAKER,
    min_per_word: int = DEFAULT_MIN_PER_WORD,
    min_words: int = DEFAULT_MIN_WORDS,
) -> Dict[str, Any]:
    """Verify CSV manifest via speech_00c_hearing_bench loader + WAV/SHA-256/slice/contract checks."""
    manifest_abs = Path(os.path.abspath(str(manifest_path)))
    root_dir = manifest_abs.parent
    items = bench_00c.load_manifest_csv(manifest_abs)
    cfg = bench_00c.BenchConfig(
        min_heldout_speakers=min_heldout_speakers,
        min_heldout_utterances=min_heldout_utterances,
        min_utterances_per_speaker=min_per_speaker,
        min_heldout_utterances_per_word=min_per_word,
        min_words=min_words,
    )
    contract = bench_00c.validate_manifest_contract(items, cfg)
    if contract["speaker_leakage_count"] != 0:
        raise ValueError(f"Speaker leakage detected: {contract['speaker_leakage_count']}")
    if contract["heldout_speakers"] < min_heldout_speakers:
        raise ValueError(
            f"Heldout speakers {contract['heldout_speakers']} < required {min_heldout_speakers}"
        )
    if contract["heldout_utterances"] < min_heldout_utterances:
        raise ValueError(
            f"Heldout utterances {contract['heldout_utterances']} < required {min_heldout_utterances}"
        )
    if contract["num_words"] < min_words:
        raise ValueError(f"Distinct words {contract['num_words']} < required {min_words}")
    if contract["min_heldout_utterances_per_speaker"] < min_per_speaker:
        raise ValueError(
            f"Min utterances/speaker {contract['min_heldout_utterances_per_speaker']} < {min_per_speaker}"
        )
    if contract["min_heldout_utterances_per_word"] < min_per_word:
        raise ValueError(
            f"Min utterances/word {contract['min_heldout_utterances_per_word']} < {min_per_word}"
        )

    train_words = {it.word_id for it in items if it.split == "train"}
    heldout_words = {it.word_id for it in items if it.split == "heldout"}
    missing_words = sorted(heldout_words - train_words)
    if missing_words:
        raise ValueError(f"Heldout words missing from train split: {missing_words}")
    if len(train_words) < min_words:
        raise ValueError(f"Need >= {min_words} distinct train words (got {len(train_words)})")

    seen_sha: Dict[str, str] = {}
    for item in items:
        wav_path = root_dir / item.wav_path
        _, pcm_sha, nframes = validate_wav_16k_mono_pcm16(wav_path, root_dir)
        if item.source_mode == "forced_aligned_slice":
            if item.start_ms is None or item.end_ms is None:
                raise ValueError(f"forced_aligned_slice requires start_ms and end_ms for {item.utt_id}")
            _validate_slice_bounds_for_frames(item.start_ms, item.end_ms, nframes, item.utt_id)
        if pcm_sha in seen_sha:
            raise ValueError(
                f"Duplicate PCM SHA-256 in manifest: {item.wav_path} matches {seen_sha[pcm_sha]}"
            )
        seen_sha[pcm_sha] = item.wav_path

    return {
        "valid": True,
        "total_utterances": contract["total_utterances"],
        "heldout_speakers": contract["heldout_speakers"],
        "heldout_utterances": contract["heldout_utterances"],
        "num_words": contract["num_words"],
        "speaker_leakage_count": contract["speaker_leakage_count"],
        "contract_complete": True,
    }


def write_manifest_csv_atomic_verified(
    records: Sequence[UtteranceRecord],
    output_path: Path,
    min_heldout_speakers: int = DEFAULT_MIN_HELDOUT_SPEAKERS,
    min_heldout_utterances: int = DEFAULT_MIN_HELDOUT_UTTERANCES,
    min_per_speaker: int = DEFAULT_MIN_PER_SPEAKER,
    min_per_word: int = DEFAULT_MIN_PER_WORD,
    min_words: int = DEFAULT_MIN_WORDS,
) -> Dict[str, Any]:
    """Write CSV to .tmp, verify with bench_00c loader before replace, and clean .tmp on failure."""
    _validate_records_contract(
        records,
        min_heldout_speakers=min_heldout_speakers,
        min_heldout_utterances=min_heldout_utterances,
        min_per_speaker=min_per_speaker,
        min_per_word=min_per_word,
        min_words=min_words,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=str(output_path.parent),
            prefix=f".{output_path.name}.tmp.",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(CSV_COLUMNS)
            for r in records:
                writer.writerow(
                    [r.utt_id, r.word_id, r.speaker_id, r.split, r.source_mode, r.wav_path, r.start_ms, r.end_ms]
                )
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(str(tmp_path), 0o644)
        summary = validate_manifest_csv_file(
            tmp_path,
            min_heldout_speakers=min_heldout_speakers,
            min_heldout_utterances=min_heldout_utterances,
            min_per_speaker=min_per_speaker,
            min_per_word=min_per_word,
            min_words=min_words,
        )
        os.replace(str(tmp_path), str(output_path))
        if os.name == "posix":
            dir_fd = os.open(str(output_path.parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        return summary
    except BaseException:
        if tmp_path is not None and (tmp_path.exists() or tmp_path.is_symlink()):
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def pack_manifest(
    input_dir: Path,
    output_path: Path,
    min_heldout_speakers: int = DEFAULT_MIN_HELDOUT_SPEAKERS,
    min_heldout_utterances: int = DEFAULT_MIN_HELDOUT_UTTERANCES,
    min_per_speaker: int = DEFAULT_MIN_PER_SPEAKER,
    min_per_word: int = DEFAULT_MIN_PER_WORD,
    min_words: int = DEFAULT_MIN_WORDS,
    source_kind: str = "isolated_word",
    slices_csv: Optional[Path] = None,
) -> Dict[str, Any]:
    """End-to-end scan, validate, pack CSV, verify-before-replace, and atomic write."""
    input_norm = Path(os.path.abspath(str(input_dir)))
    output_norm = Path(os.path.abspath(str(output_path)))
    root_dir = output_norm.parent
    if not input_norm.resolve().is_relative_to(root_dir.resolve()):
        raise ValueError("input_dir must reside inside output manifest parent directory")
    if not input_norm.is_relative_to(root_dir):
        raise ValueError("input_dir must be syntactically inside output manifest parent directory")
    records = scan_corpus_directory(
        input_norm,
        root_dir,
        source_kind=source_kind,
        slices_csv=slices_csv,
    )
    return write_manifest_csv_atomic_verified(
        records,
        output_norm,
        min_heldout_speakers=min_heldout_speakers,
        min_heldout_utterances=min_heldout_utterances,
        min_per_speaker=min_per_speaker,
        min_per_word=min_per_word,
        min_words=min_words,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Pack and validate Experiment C CSV manifest.")
    parser.add_argument("--input-dir", type=Path, help="Corpus dir with <split>/<speaker>/<word>/*.wav layout.")
    parser.add_argument("--output", type=Path, help="Destination manifest CSV path.")
    parser.add_argument("--verify-only", type=Path, help="Validate an existing CSV manifest without writing.")
    parser.add_argument("--min-heldout-speakers", type=int, default=DEFAULT_MIN_HELDOUT_SPEAKERS)
    parser.add_argument("--min-heldout-utterances", type=int, default=DEFAULT_MIN_HELDOUT_UTTERANCES)
    parser.add_argument("--min-per-speaker", type=int, default=DEFAULT_MIN_PER_SPEAKER)
    parser.add_argument("--min-per-word", type=int, default=DEFAULT_MIN_PER_WORD)
    parser.add_argument("--min-words", type=int, default=DEFAULT_MIN_WORDS)
    parser.add_argument(
        "--source-kind",
        choices=VALID_SOURCE_KINDS,
        default="isolated_word",
        help="Manifest source_mode (forced_aligned_slice for MSWC/phrase slices, isolated_word for isolated clips).",
    )
    parser.add_argument(
        "--slices-csv",
        type=Path,
        default=None,
        help="Optional CSV (wav_path,start_ms,end_ms) with per-utterance slice bounds for forced_aligned_slice.",
    )
    args = parser.parse_args(argv)

    if args.verify_only is not None:
        summary = validate_manifest_csv_file(
            args.verify_only,
            min_heldout_speakers=args.min_heldout_speakers,
            min_heldout_utterances=args.min_heldout_utterances,
            min_per_speaker=args.min_per_speaker,
            min_per_word=args.min_per_word,
            min_words=args.min_words,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.input_dir is None or args.output is None:
        parser.error("Provide --input-dir and --output, or --verify-only")
    if args.slices_csv is not None and args.source_kind != "forced_aligned_slice":
        parser.error("--slices-csv requires --source-kind forced_aligned_slice")
    summary = pack_manifest(
        args.input_dir,
        args.output,
        min_heldout_speakers=args.min_heldout_speakers,
        min_heldout_utterances=args.min_heldout_utterances,
        min_per_speaker=args.min_per_speaker,
        min_per_word=args.min_per_word,
        min_words=args.min_words,
        source_kind=args.source_kind,
        slices_csv=args.slices_csv,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
