#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""PR-SPEECH-00c (fix5): Experiment C Russian speech hearing benchmark harness.

Implements Entry 096 + Entry 104 Section V + Entry 105 Section V contract:
  - Entry 096 thresholds:
      Top-1 >= 0.75, sdr_gap >= 0.40, jaccard_same >= 0.50,
      jaccard_diff <= 0.15, KILL if Top-1 < 0.40, plus per-speaker min >= 0.40.
  - Enforces single 16 kHz PCM mono sample rate, >= 8 held-out speakers,
    >= 20 words, >= 400 held-out utterances, >= 20 held-out utterances/speaker,
    >= 8 held-out utterances/word, zero speaker leakage, and 3 deterministic seeds.
  - Decisive binary SDR rows (`sdr_mel_baseline`, `sdr_improved`,
    `distilhubert_sdr256`) compute Top-1, Wilson CI, worst-speaker accuracy,
    shuffled-label control (<= 0.10, else INVALID), shuffled-frame control,
    and Jaccard gap from the SAME binary 256-bit k=24 SDR code; 3-third float
    pooling is recorded as reference-only diagnostics.
  - Applies train-only per-channel z-score centering/std before 256/24 SDR
    projection for SSL rows and `sdr_mel_baseline` (zero held-out leakage).
  - Marks `mhubert_147_sdr256` (CC-BY-NC-SA-4.0) as reference_only=True,
    decisive_row=False so commercial-safe completion does not depend on it.
  - Calls verify_dataset_coverage in run_benchmark and forces INCOMPLETE when
    SSL `_meta` provenance (model_rev, layer_idx, sample_rate_hz=16000) is
    missing on a decisive SSL row.
  - Provides built-in positive/negative --self-check on BOTH Mel-SDR and SSL
    256/24 SDR paths (including sigma=20 constant channel offset).
"""

from __future__ import annotations

import argparse
from array import array
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import struct
import sys
import tempfile
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, TextIO, Tuple
import wave


DEFAULT_SEEDS: Tuple[int, ...] = (
    0x5350454543483030,
    0x1111111111111111,
    0x2222222222222222,
)
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_MIN_HELDOUT_SPEAKERS = 8
DEFAULT_MIN_HELDOUT_UTTERANCES = 400
DEFAULT_MIN_UTTERANCES_PER_SPEAKER = 20
DEFAULT_MIN_HELDOUT_UTTERANCES_PER_WORD = 8
DEFAULT_MIN_WORDS = 20
DEFAULT_MEL_BINS = 80
DEFAULT_SDR_DIM = 256
DEFAULT_SDR_K = 24
TEMPORAL_SEGMENTS = 3

# Entry 096 pre-registered thresholds (restored per Entry 104 Section V.1).
PASS_TOP1_MIN = 0.75
PASS_SDR_GAP_MIN = 0.40
PASS_JACCARD_SAME_MIN = 0.50
PASS_JACCARD_DIFF_MAX = 0.15
KILL_TOP1_MAX = 0.40
PASS_MIN_SPEAKER_ACC = 0.40
MAX_SHUFFLED_LABEL_TOP1 = 0.10

COMPARISON_RULE_ID = "binary_sdr256_k24_jaccard_decisive_and_float_ref_v3"

# Standard 20-word Russian lexicon (ASCII slug IDs; high-frequency words in Golos & Common Voice RU).
DEFAULT_RUSSIAN_20_WORDS: Tuple[str, ...] = (
    "da",
    "net",
    "stop",
    "tiho",
    "gromche",
    "privet",
    "poka",
    "svet",
    "zvuk",
    "voda",
    "ruka",
    "dom",
    "kot",
    "stol",
    "okno",
    "dver",
    "den",
    "noch",
    "odin",
    "dva",
)


@dataclass(frozen=True)
class EncoderSpec:
    """Metadata and license contract for one Experiment C encoder row."""

    name: str
    backend: str
    is_binary_sdr: bool
    decisive_row: bool
    license_spdx: str
    commercial_ok: bool
    reference_only: bool
    uses_text_labels: bool
    hf_model_id: str
    ssl_source_key: str
    license_note: str


ENCODER_REGISTRY: Dict[str, EncoderSpec] = {
    "sdr_mel_baseline": EncoderSpec(
        name="sdr_mel_baseline",
        backend="builtin_mel80_sdr256",
        is_binary_sdr=True,
        decisive_row=True,
        license_spdx="MIT",
        commercial_ok=True,
        reference_only=False,
        uses_text_labels=False,
        hf_model_id="",
        ssl_source_key="",
        license_note=(
            "Pure-Python Mel-80 -> fixed 256-bit k=24 binary SDR baseline "
            "(NOT the C++ voice_sdr_zipformer.cpp SdrEncoder)."
        ),
    ),
    "sdr_improved": EncoderSpec(
        name="sdr_improved",
        backend="builtin_mel80_cmvn_delta_sdr256",
        is_binary_sdr=True,
        decisive_row=True,
        license_spdx="MIT",
        commercial_ok=True,
        reference_only=False,
        uses_text_labels=False,
        hf_model_id="",
        ssl_source_key="",
        license_note="In-repo Mel-80 + per-utterance CMVN + delta -> 256-bit k=24 binary SDR.",
    ),
    "distilhubert_sdr256": EncoderSpec(
        name="distilhubert_sdr256",
        backend="ssl_precomputed_sdr256",
        is_binary_sdr=True,
        decisive_row=True,
        license_spdx="Apache-2.0",
        commercial_ok=True,
        reference_only=False,
        uses_text_labels=False,
        hf_model_id="ntu-spml/distilhubert",
        ssl_source_key="distilhubert",
        license_note="Confirmed Apache-2.0; decisive row projected to 256-bit k=24 SDR.",
    ),
    "mhubert_147_sdr256": EncoderSpec(
        name="mhubert_147_sdr256",
        backend="ssl_precomputed_sdr256",
        is_binary_sdr=True,
        decisive_row=False,
        license_spdx="CC-BY-NC-SA-4.0",
        commercial_ok=False,
        reference_only=True,
        uses_text_labels=False,
        hf_model_id="utter-project/mHuBERT-147",
        ssl_source_key="mhubert_147",
        license_note=(
            "Non-commercial (CC-BY-NC-SA-4.0); reference-only 256-bit k=24 SDR row "
            "(not required for decisive commercial-safe experiment completion)."
        ),
    ),
    "distilhubert_float": EncoderSpec(
        name="distilhubert_float",
        backend="ssl_precomputed_float_ref",
        is_binary_sdr=False,
        decisive_row=False,
        license_spdx="Apache-2.0",
        commercial_ok=True,
        reference_only=True,
        uses_text_labels=False,
        hf_model_id="ntu-spml/distilhubert",
        ssl_source_key="distilhubert",
        license_note="Full float vector upper-bound reference only (not fed directly to cortex).",
    ),
    "mhubert_147_float": EncoderSpec(
        name="mhubert_147_float",
        backend="ssl_precomputed_float_ref",
        is_binary_sdr=False,
        decisive_row=False,
        license_spdx="CC-BY-NC-SA-4.0",
        commercial_ok=False,
        reference_only=True,
        uses_text_labels=False,
        hf_model_id="utter-project/mHuBERT-147",
        ssl_source_key="mhubert_147",
        license_note="Full float vector upper-bound reference only (CC-BY-NC-SA-4.0).",
    ),
}

ENCODER_ORDER: Tuple[str, ...] = (
    "sdr_mel_baseline",
    "sdr_improved",
    "distilhubert_sdr256",
    "mhubert_147_sdr256",
    "distilhubert_float",
    "mhubert_147_float",
)


@dataclass(frozen=True)
class UtteranceItem:
    """One labeled word utterance from the Experiment C manifest."""

    utt_id: str
    word_id: str
    speaker_id: str
    split: str
    source_mode: str
    wav_path: str
    start_ms: Optional[float] = None
    end_ms: Optional[float] = None


@dataclass(frozen=True)
class SslFeatureBundle:
    """Loaded precomputed SSL features with provenance metadata."""

    frames_by_utt: Dict[str, Sequence[Sequence[float]]]
    sha256: str
    model_rev: str
    layer_idx: int
    sample_rate_hz: int
    has_valid_meta: bool = True
    meta_missing_fields: Tuple[str, ...] = ()


@dataclass(frozen=True)
class BenchConfig:
    """Pre-registered Experiment C thresholds and constraints (Entry 096 + 104 V)."""

    seeds: Tuple[int, ...] = DEFAULT_SEEDS
    min_heldout_speakers: int = DEFAULT_MIN_HELDOUT_SPEAKERS
    min_heldout_utterances: int = DEFAULT_MIN_HELDOUT_UTTERANCES
    min_utterances_per_speaker: int = DEFAULT_MIN_UTTERANCES_PER_SPEAKER
    min_heldout_utterances_per_word: int = DEFAULT_MIN_HELDOUT_UTTERANCES_PER_WORD
    min_words: int = DEFAULT_MIN_WORDS
    pass_top1_min: float = PASS_TOP1_MIN
    pass_sdr_gap_min: float = PASS_SDR_GAP_MIN
    pass_jaccard_same_min: float = PASS_JACCARD_SAME_MIN
    pass_jaccard_diff_max: float = PASS_JACCARD_DIFF_MAX
    kill_top1_max: float = KILL_TOP1_MAX
    pass_min_speaker_acc: float = PASS_MIN_SPEAKER_ACC
    max_shuffled_label_top1: float = MAX_SHUFFLED_LABEL_TOP1
    required_sample_rate_hz: int = DEFAULT_SAMPLE_RATE

    def __post_init__(self) -> None:
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be non-empty and distinct")
        if self.min_heldout_speakers < 1:
            raise ValueError(f"min_heldout_speakers must be >= 1, got {self.min_heldout_speakers}")
        if self.min_heldout_utterances < 1:
            raise ValueError(f"min_heldout_utterances must be >= 1, got {self.min_heldout_utterances}")
        if self.min_utterances_per_speaker < 1:
            raise ValueError(
                f"min_utterances_per_speaker must be >= 1, got {self.min_utterances_per_speaker}"
            )
        if self.min_heldout_utterances_per_word < 1:
            raise ValueError(
                f"min_heldout_utterances_per_word must be >= 1, got {self.min_heldout_utterances_per_word}"
            )
        if self.min_words < 2:
            raise ValueError(f"min_words must be >= 2, got {self.min_words}")
        if self.required_sample_rate_hz != DEFAULT_SAMPLE_RATE:
            raise ValueError(f"Experiment C requires single sample rate 16000 Hz, got {self.required_sample_rate_hz}")
        for name, val in (
            ("pass_top1_min", self.pass_top1_min),
            ("pass_jaccard_same_min", self.pass_jaccard_same_min),
            ("pass_jaccard_diff_max", self.pass_jaccard_diff_max),
            ("kill_top1_max", self.kill_top1_max),
            ("pass_min_speaker_acc", self.pass_min_speaker_acc),
            ("max_shuffled_label_top1", self.max_shuffled_label_top1),
        ):
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} out of [0, 1]: {val}")
        if not (0.0 <= self.pass_sdr_gap_min <= 1.0):
            raise ValueError(f"pass_sdr_gap_min out of [0, 1]: {self.pass_sdr_gap_min}")


def sha256_file(path: Path) -> str:
    """Computes lowercase hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _validate_no_nul(raw_path: str, label: str) -> None:
    if "\x00" in raw_path:
        raise ValueError(f"{label} contains NUL byte")


def _validate_relative_wav_path_syntax(raw_wav_path: str) -> None:
    _validate_no_nul(raw_wav_path, "wav_path")
    rel = Path(raw_wav_path)
    if rel.is_absolute():
        raise ValueError(f"absolute wav_path is forbidden: {raw_wav_path}")
    if ".." in rel.parts:
        raise ValueError(f"path traversal in wav_path is forbidden: {raw_wav_path}")


def _resolve_safe_wav_path(base_dir: Path, raw_wav_path: str) -> Path:
    """Resolves a manifest-relative WAV path and fails closed on directory escape."""
    _validate_relative_wav_path_syntax(raw_wav_path)
    resolved_base = base_dir.resolve(strict=True)
    candidate = (resolved_base / Path(raw_wav_path)).resolve(strict=False)
    if not candidate.is_relative_to(resolved_base):
        raise ValueError(f"wav_path escapes manifest directory: {raw_wav_path}")
    if not candidate.is_file():
        raise FileNotFoundError(f"wav file not found: {candidate}")
    return candidate


def wilson_ci95(correct: int, total: int) -> Tuple[float, float]:
    """Computes two-sided 95% Wilson score confidence interval."""
    if total < 0 or correct < 0 or correct > total:
        raise ValueError(f"invalid counts for wilson_ci95: correct={correct}, total={total}")
    if total == 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = float(correct) / float(total)
    z2 = z * z
    denom = 1.0 + (z2 / float(total))
    center = (p + (z2 / (2.0 * float(total)))) / denom
    half = (z / denom) * math.sqrt(
        (p * (1.0 - p) / float(total)) + (z2 / (4.0 * float(total) * float(total)))
    )
    return (max(0.0, center - half), min(1.0, center + half))


def l2_normalize(vec: Sequence[float]) -> List[float]:
    """L2-normalizes a finite vector; raises ValueError on non-finite or norm <= 1e-12."""
    sq_sum = 0.0
    for val in vec:
        if not math.isfinite(val):
            raise ValueError("non-finite value in embedding vector")
        sq_sum += val * val
    if sq_sum <= 1e-24:
        raise ValueError("zero-norm embedding vector")
    inv_norm = 1.0 / math.sqrt(sq_sum)
    return [val * inv_norm for val in vec]


def dot_product(a: Sequence[float], b: Sequence[float]) -> float:
    """Exact inner product of equal-length vectors."""
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} != {len(b)}")
    total = 0.0
    for x, y in zip(a, b):
        total += x * y
    return total


def binary_jaccard(a: Sequence[float], b: Sequence[float]) -> float:
    """Computes Jaccard similarity |A & B| / |A | B| on binary 0/1 SDR vectors."""
    if len(a) != len(b):
        raise ValueError(f"SDR dimension mismatch: {len(a)} != {len(b)}")
    inter = 0
    union = 0
    for x, y in zip(a, b):
        xa = x > 0.5
        yb = y > 0.5
        if xa and yb:
            inter += 1
            union += 1
        elif xa or yb:
            union += 1
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def _topk_binary_sdr(scores: Sequence[float], k_active: int) -> List[float]:
    """Selects top-k indices deterministically (tie-break by smallest index)."""
    dim = len(scores)
    k = min(max(1, k_active), dim)
    ranked = sorted(range(dim), key=lambda idx: (-scores[idx], idx))
    out = [0.0] * dim
    for idx in ranked[:k]:
        out[idx] = 1.0
    return out


def pool_variable_length_utterance(frames: Sequence[Sequence[float]]) -> List[float]:
    """Unified 3-third temporal pooling + L2 normalization for float/SDR classification."""
    n_frames = len(frames)
    if n_frames <= 0:
        raise ValueError("utterance has zero frames")
    dim = len(frames[0])
    if dim <= 0:
        raise ValueError("frame embedding has zero dimension")
    for frame in frames:
        if len(frame) != dim:
            raise ValueError("inconsistent frame embedding dimensions")
        for val in frame:
            if not math.isfinite(val):
                raise ValueError("non-finite frame embedding value")

    pooled: List[float] = []
    for seg_idx in range(TEMPORAL_SEGMENTS):
        start_idx = (seg_idx * n_frames) // TEMPORAL_SEGMENTS
        end_idx = ((seg_idx + 1) * n_frames) // TEMPORAL_SEGMENTS
        if end_idx <= start_idx:
            pick = min(start_idx, n_frames - 1)
            seg_frames = [frames[pick]]
        else:
            seg_frames = list(frames[start_idx:end_idx])
        inv_len = 1.0 / float(len(seg_frames))
        mean_vec = [0.0] * dim
        for frame in seg_frames:
            for d in range(dim):
                mean_vec[d] += frame[d] * inv_len
        pooled.extend(l2_normalize(mean_vec))
    return l2_normalize(pooled)


def pool_utterance_binary_sdr(
    frames: Sequence[Sequence[float]],
    k_active: int = DEFAULT_SDR_K,
) -> List[float]:
    """Pools variable-length binary SDR frames into one utterance-level 256-bit k=24 SDR."""
    n_frames = len(frames)
    if n_frames <= 0:
        raise ValueError("utterance has zero frames")
    dim = len(frames[0])
    counts = [0.0] * dim
    for frame in frames:
        if len(frame) != dim:
            raise ValueError("inconsistent SDR frame dimension")
        for d in range(dim):
            counts[d] += frame[d]
    return _topk_binary_sdr(counts, k_active)


def load_manifest_csv(manifest_path: Path) -> List[UtteranceItem]:
    """Reads and validates Experiment C CSV manifest."""
    _validate_no_nul(str(manifest_path), "manifest_path")
    resolved_manifest = manifest_path.resolve(strict=False)
    if not resolved_manifest.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    items: List[UtteranceItem] = []
    seen_ids: set[str] = set()
    with resolved_manifest.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"utt_id", "word_id", "speaker_id", "split", "source_mode", "wav_path"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"manifest missing required columns: {sorted(required)}")
        for row_num, row in enumerate(reader, start=2):
            utt_id = (row.get("utt_id") or "").strip()
            word_id = (row.get("word_id") or "").strip()
            speaker_id = (row.get("speaker_id") or "").strip()
            split = (row.get("split") or "").strip()
            source_mode = (row.get("source_mode") or "").strip()
            wav_path = (row.get("wav_path") or "").strip()
            if not utt_id or not word_id or not speaker_id or not wav_path:
                raise ValueError(f"row {row_num}: empty required field")
            _validate_relative_wav_path_syntax(wav_path)
            if utt_id in seen_ids:
                raise ValueError(f"row {row_num}: duplicate utt_id {utt_id}")
            seen_ids.add(utt_id)
            if split not in ("train", "heldout"):
                raise ValueError(f"row {row_num}: invalid split '{split}' (expected train|heldout)")
            if source_mode not in ("isolated_word", "forced_aligned_slice"):
                raise ValueError(f"row {row_num}: invalid source_mode '{source_mode}'")
            start_ms: Optional[float] = None
            end_ms: Optional[float] = None
            if source_mode == "forced_aligned_slice":
                raw_start = (row.get("start_ms") or "").strip()
                raw_end = (row.get("end_ms") or "").strip()
                if not raw_start or not raw_end:
                    raise ValueError(f"row {row_num}: forced_aligned_slice requires start_ms and end_ms")
                start_ms = float(raw_start)
                end_ms = float(raw_end)
                if not math.isfinite(start_ms) or not math.isfinite(end_ms) or start_ms < 0.0 or end_ms <= start_ms:
                    raise ValueError(f"row {row_num}: invalid slice [{start_ms}, {end_ms}]")
            items.append(
                UtteranceItem(
                    utt_id=utt_id,
                    word_id=word_id,
                    speaker_id=speaker_id,
                    split=split,
                    source_mode=source_mode,
                    wav_path=wav_path,
                    start_ms=start_ms,
                    end_ms=end_ms,
                )
            )
    return items


def validate_manifest_contract(items: Sequence[UtteranceItem], cfg: BenchConfig) -> Dict[str, Any]:
    """Enforces zero speaker leakage, speaker/word/utterance minimums."""
    train_items = [it for it in items if it.split == "train"]
    heldout_items = [it for it in items if it.split == "heldout"]
    if not train_items or not heldout_items:
        raise ValueError("manifest must contain both train and heldout utterances")

    train_speakers = {it.speaker_id for it in train_items}
    heldout_speakers = {it.speaker_id for it in heldout_items}
    overlap_speakers = sorted(train_speakers.intersection(heldout_speakers))
    if overlap_speakers:
        raise ValueError(f"speaker leakage between train and heldout: {overlap_speakers}")
    if len(heldout_speakers) < cfg.min_heldout_speakers:
        raise ValueError(
            f"heldout speakers {len(heldout_speakers)} < required {cfg.min_heldout_speakers}"
        )

    heldout_by_spk: Dict[str, int] = {}
    for it in heldout_items:
        heldout_by_spk[it.speaker_id] = heldout_by_spk.get(it.speaker_id, 0) + 1
    min_spk_utts = min(heldout_by_spk.values())

    train_words = {it.word_id for it in train_items}
    heldout_words = {it.word_id for it in heldout_items}
    missing_in_train = sorted(heldout_words.difference(train_words))
    if missing_in_train:
        raise ValueError(f"heldout words missing from train split: {missing_in_train}")
    if len(train_words) < cfg.min_words:
        raise ValueError(f"word count {len(train_words)} < required {cfg.min_words}")

    heldout_by_word: Dict[str, int] = {w: 0 for w in train_words}
    for it in heldout_items:
        heldout_by_word[it.word_id] = heldout_by_word.get(it.word_id, 0) + 1
    min_word_utts = min(heldout_by_word.values()) if heldout_by_word else 0

    source_modes = sorted({it.source_mode for it in items})
    return {
        "total_utterances": len(items),
        "train_utterances": len(train_items),
        "heldout_utterances": len(heldout_items),
        "train_speakers": len(train_speakers),
        "heldout_speakers": len(heldout_speakers),
        "min_heldout_utterances_per_speaker": min_spk_utts,
        "min_heldout_utterances_per_word": min_word_utts,
        "speaker_leakage_count": 0,
        "num_words": len(train_words),
        "source_modes": source_modes,
    }


def read_wav_pcm16_mono(
    wav_path: Path,
    start_ms: Optional[float] = None,
    end_ms: Optional[float] = None,
    required_sample_rate_hz: int = DEFAULT_SAMPLE_RATE,
) -> Tuple[List[float], int]:
    """Reads 16-bit PCM mono 16 kHz WAV (or slices [start_ms, end_ms]) into [-1, 1]."""
    if (start_ms is None) != (end_ms is None):
        raise ValueError("start_ms and end_ms must both be provided or both omitted")
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        if n_channels != 1 or sampwidth != 2 or sample_rate != required_sample_rate_hz or n_frames <= 0:
            raise ValueError(
                f"unsupported WAV format {wav_path}: ch={n_channels} sw={sampwidth} "
                f"sr={sample_rate} (expected mono 16-bit {required_sample_rate_hz} Hz)"
            )
        raw = wf.readframes(n_frames)
    expected_bytes = n_frames * 2
    if len(raw) != expected_bytes:
        raise ValueError(
            f"truncated WAV frame data in {wav_path}: got {len(raw)} bytes, expected {expected_bytes}"
        )
    samples_i16 = struct.unpack(f"<{n_frames}h", raw)
    samples = [float(s) / 32768.0 for s in samples_i16]
    if start_ms is not None and end_ms is not None:
        if not math.isfinite(start_ms) or not math.isfinite(end_ms):
            raise ValueError(f"non-finite slice bounds [{start_ms}, {end_ms}]")
        i0 = int(round((start_ms / 1000.0) * float(sample_rate)))
        i1 = int(round((end_ms / 1000.0) * float(sample_rate)))
        if i0 < 0 or i1 > len(samples) or i1 <= i0:
            raise ValueError(f"slice [{start_ms}, {end_ms}] ms out of range for {wav_path}")
        samples = samples[i0:i1]
    return samples, sample_rate


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + (hz / 700.0))


def _mel_to_hz(mel: float) -> float:
    return 700.0 * ((10.0 ** (mel / 2595.0)) - 1.0)


def extract_log_mel_frames(
    samples: Sequence[float],
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    n_mels: int = DEFAULT_MEL_BINS,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> List[List[float]]:
    """Lightweight deterministic log-mel filterbank (pure stdlib, 80 bins, 16 kHz)."""
    if sample_rate != DEFAULT_SAMPLE_RATE:
        raise ValueError(f"expected 16000 Hz sample rate, got {sample_rate}")
    frame_len = max(16, int(round(sample_rate * frame_ms / 1000.0)))
    hop_len = max(8, int(round(sample_rate * hop_ms / 1000.0)))
    if not samples:
        raise ValueError("empty audio buffer")

    buf = list(samples)
    if len(buf) < frame_len:
        buf.extend([0.0] * (frame_len - len(buf)))

    mel_lo = _hz_to_mel(80.0)
    mel_hi = _hz_to_mel(min(7600.0, 0.5 * float(sample_rate)))
    centers_hz = [
        _mel_to_hz(mel_lo + ((mel_hi - mel_lo) * float(m) / float(max(1, n_mels - 1))))
        for m in range(n_mels)
    ]
    hann = [
        0.5 - (0.5 * math.cos((2.0 * math.pi * float(n)) / float(frame_len - 1)))
        for n in range(frame_len)
    ]
    coeffs = [2.0 * math.cos(2.0 * math.pi * (hz / float(sample_rate))) for hz in centers_hz]

    frames: List[List[float]] = []
    pos = 0
    while pos + frame_len <= len(buf):
        windowed = [buf[pos + n] * hann[n] for n in range(frame_len)]
        mel_vec: List[float] = []
        for coeff in coeffs:
            s_prev = 0.0
            s_prev2 = 0.0
            for x in windowed:
                s = x + (coeff * s_prev) - s_prev2
                s_prev2 = s_prev
                s_prev = s
            power = max(1e-10, (s_prev2 * s_prev2) + (s_prev * s_prev) - (coeff * s_prev * s_prev2))
            mel_vec.append(math.log(power))
        frames.append(mel_vec)
        pos += hop_len
    return frames


def _build_projection_matrix(in_dim: int, out_dim: int, seed: int) -> List[List[float]]:
    """Deterministic SHA-256 projection matrix for 256-bit k=24 SDR mapping."""
    scale = 1.0 / math.sqrt(float(in_dim))
    matrix: List[List[float]] = []
    for row_idx in range(out_dim):
        row: List[float] = []
        block_idx = 0
        while len(row) < in_dim:
            digest = hashlib.sha256(f"{seed}:{row_idx}:{block_idx}".encode("ascii")).digest()
            for byte_val in digest:
                if len(row) >= in_dim:
                    break
                row.append(((float(byte_val) / 127.5) - 1.0) * scale)
            block_idx += 1
        matrix.append(row)
    return matrix


DEFAULT_MIN_STD = 1e-6
DEFAULT_REL_STD_FLOOR = 0.05


def fit_train_channel_stats(
    items: Sequence[UtteranceItem],
    frames_by_utt: Dict[str, Sequence[Sequence[float]]],
    min_std: float = DEFAULT_MIN_STD,
    rel_std_floor: float = DEFAULT_REL_STD_FLOOR,
) -> Tuple[List[float], List[float]]:
    """Fits per-channel mean and std strictly on split=='train' frames (zero held-out leakage)."""
    train_ids = sorted(it.utt_id for it in items if it.split == "train")
    if not train_ids:
        raise ValueError("cannot fit train channel stats without train utterances")
    dim: Optional[int] = None
    total_frames = 0
    sums: List[float] = []
    for uid in train_ids:
        if uid not in frames_by_utt:
            raise KeyError(f"missing frames for train utterance {uid}")
        seq = frames_by_utt[uid]
        if not seq:
            raise ValueError(f"empty frame sequence for train utterance {uid}")
        for frame in seq:
            if dim is None:
                dim = len(frame)
                if dim <= 0:
                    raise ValueError("zero-dimension frame in train split")
                sums = [0.0] * dim
            elif len(frame) != dim:
                raise ValueError(f"inconsistent frame dimension in train split: {len(frame)} != {dim}")
            for d in range(dim):
                val = frame[d]
                if not math.isfinite(val):
                    raise ValueError(f"non-finite feature in train utterance {uid}")
                sums[d] += val
            total_frames += 1
    assert dim is not None
    inv_n = 1.0 / float(total_frames)
    means = [s * inv_n for s in sums]
    sq_diffs = [0.0] * dim
    for uid in train_ids:
        for frame in frames_by_utt[uid]:
            for d in range(dim):
                diff = frame[d] - means[d]
                sq_diffs[d] += diff * diff
    raw_stds = [math.sqrt(sq * inv_n) for sq in sq_diffs]
    median_std = statistics.median(raw_stds) if raw_stds else 0.0
    if median_std <= min_std:
        print(
            f"warning: median train channel std is near zero ({median_std:.3e}); "
            f"using min_std floor ({min_std:.3e})",
            file=sys.stderr,
        )
    std_floor = max(min_std, rel_std_floor * median_std)
    stds = [max(std_floor, sd) for sd in raw_stds]
    return means, stds


def apply_channel_standardization(
    frames: Sequence[Sequence[float]],
    channel_mean: Sequence[float],
    channel_std: Sequence[float],
) -> List[List[float]]:
    """Applies fixed train-fitted per-channel z-score centering/scaling to frame sequence."""
    dim = len(channel_mean)
    if len(channel_std) != dim or dim <= 0:
        raise ValueError("invalid channel_mean / channel_std dimensions")
    out: List[List[float]] = []
    for frame in frames:
        if len(frame) != dim:
            raise ValueError(f"frame dimension {len(frame)} != stats dimension {dim}")
        out.append([(frame[d] - channel_mean[d]) / channel_std[d] for d in range(dim)])
    return out


def project_frames_to_sdr256(
    frames: Sequence[Sequence[float]],
    seed: int,
    k_active: int = DEFAULT_SDR_K,
    proj_cache: Optional[Dict[Tuple[int, int], List[List[float]]]] = None,
    channel_mean: Optional[Sequence[float]] = None,
    channel_std: Optional[Sequence[float]] = None,
) -> List[List[float]]:
    """Projects float frame vectors (optionally train-standardized) to 256-bit k=24 binary SDR."""
    if not frames:
        raise ValueError("empty frame sequence")
    if (channel_mean is None) != (channel_std is None):
        raise ValueError("channel_mean and channel_std must both be provided or both omitted")
    active_frames: Sequence[Sequence[float]] = (
        apply_channel_standardization(frames, channel_mean, channel_std)
        if channel_mean is not None and channel_std is not None
        else frames
    )
    in_dim = len(active_frames[0])
    key = (in_dim, seed)
    if proj_cache is not None and key in proj_cache:
        proj = proj_cache[key]
    else:
        proj = _build_projection_matrix(in_dim, DEFAULT_SDR_DIM, seed)
        if proj_cache is not None:
            proj_cache[key] = proj
    out: List[List[float]] = []
    for frame in active_frames:
        if len(frame) != in_dim:
            raise ValueError(f"inconsistent frame dimension: {len(frame)} != {in_dim}")
        scores = [dot_product(row, frame) for row in proj]
        out.append(_topk_binary_sdr(scores, k_active))
    return out


class BuiltinSdrMelBaselineEncoder:
    """Pure-Python Mel-80 -> fixed 256-bit k=24 SDR baseline (NOT C++ SdrEncoder)."""

    def __init__(
        self,
        seed: int = DEFAULT_SEEDS[0],
        channel_mean: Optional[Sequence[float]] = None,
        channel_std: Optional[Sequence[float]] = None,
    ) -> None:
        if (channel_mean is None) != (channel_std is None):
            raise ValueError("channel_mean and channel_std must both be provided or both omitted")
        if channel_mean is not None and len(channel_mean) != DEFAULT_MEL_BINS:
            raise ValueError(f"expected {DEFAULT_MEL_BINS} channel_mean entries, got {len(channel_mean)}")
        if channel_std is not None and len(channel_std) != DEFAULT_MEL_BINS:
            raise ValueError(f"expected {DEFAULT_MEL_BINS} channel_std entries, got {len(channel_std)}")
        self._proj = _build_projection_matrix(DEFAULT_MEL_BINS, DEFAULT_SDR_DIM, seed)
        self._channel_mean = list(channel_mean) if channel_mean is not None else None
        self._channel_std = list(channel_std) if channel_std is not None else None

    def encode_mel_frames(self, mel_frames: Sequence[Sequence[float]]) -> List[List[float]]:
        if not mel_frames:
            raise ValueError("empty mel frames")
        active_frames: Sequence[Sequence[float]] = (
            apply_channel_standardization(mel_frames, self._channel_mean, self._channel_std)
            if self._channel_mean is not None and self._channel_std is not None
            else mel_frames
        )
        out: List[List[float]] = []
        for mel in active_frames:
            if len(mel) != DEFAULT_MEL_BINS:
                raise ValueError(f"expected {DEFAULT_MEL_BINS} mel bins, got {len(mel)}")
            scores = [dot_product(row, mel) for row in self._proj]
            out.append(_topk_binary_sdr(scores, DEFAULT_SDR_K))
        return out


class BuiltinSdrImprovedEncoder:
    """Mel-80 + per-utterance CMVN + delta -> 256-bit k=24 binary SDR."""

    def __init__(self, seed: int = DEFAULT_SEEDS[0]) -> None:
        self._proj = _build_projection_matrix(DEFAULT_MEL_BINS * 2, DEFAULT_SDR_DIM, seed ^ 0xA5A5A5A5)

    def encode_mel_frames(self, mel_frames: Sequence[Sequence[float]]) -> List[List[float]]:
        n_frames = len(mel_frames)
        if n_frames == 0:
            raise ValueError("empty mel frames")
        n_bins = len(mel_frames[0])
        if n_bins != DEFAULT_MEL_BINS:
            raise ValueError(f"expected {DEFAULT_MEL_BINS} mel bins, got {n_bins}")
        for frame in mel_frames:
            if len(frame) != n_bins:
                raise ValueError(f"inconsistent mel bin count: expected {n_bins}, got {len(frame)}")

        means = [0.0] * n_bins
        for frame in mel_frames:
            for b in range(n_bins):
                means[b] += frame[b]
        inv_n = 1.0 / float(n_frames)
        means = [m * inv_n for m in means]

        stds = [0.0] * n_bins
        for frame in mel_frames:
            for b in range(n_bins):
                diff = frame[b] - means[b]
                stds[b] += diff * diff
        stds = [max(1.0, math.sqrt(v * inv_n)) for v in stds]

        normed = [[(frame[b] - means[b]) / stds[b] for b in range(n_bins)] for frame in mel_frames]
        out: List[List[float]] = []
        for t in range(n_frames):
            prev_f = normed[max(0, t - 1)]
            next_f = normed[min(n_frames - 1, t + 1)]
            feat = list(normed[t]) + [0.5 * (next_f[b] - prev_f[b]) for b in range(n_bins)]
            scores = [dot_product(row, feat) for row in self._proj]
            out.append(_topk_binary_sdr(scores, DEFAULT_SDR_K))
        return out


def _contract_incomplete_reasons(manifest_stats: Dict[str, Any], cfg: BenchConfig) -> List[str]:
    """Returns Entry 096 + Entry 104 V contract shortfalls that force INCOMPLETE."""
    reasons: List[str] = []
    if len(cfg.seeds) < 3:
        reasons.append(f"seed count {len(cfg.seeds)} < Entry 104 contract (3)")
    if cfg.min_heldout_speakers < DEFAULT_MIN_HELDOUT_SPEAKERS:
        reasons.append(
            f"min_heldout_speakers={cfg.min_heldout_speakers} below Entry 096 ({DEFAULT_MIN_HELDOUT_SPEAKERS})"
        )
    if manifest_stats["heldout_speakers"] < DEFAULT_MIN_HELDOUT_SPEAKERS:
        reasons.append(
            f"heldout_speakers={manifest_stats['heldout_speakers']} below Entry 096 ({DEFAULT_MIN_HELDOUT_SPEAKERS})"
        )
    if manifest_stats["heldout_utterances"] < DEFAULT_MIN_HELDOUT_UTTERANCES:
        reasons.append(
            f"heldout_utterances={manifest_stats['heldout_utterances']} below Entry 104 ({DEFAULT_MIN_HELDOUT_UTTERANCES})"
        )
    if manifest_stats["min_heldout_utterances_per_speaker"] < DEFAULT_MIN_UTTERANCES_PER_SPEAKER:
        reasons.append(
            "min_heldout_utterances_per_speaker="
            f"{manifest_stats['min_heldout_utterances_per_speaker']} below ({DEFAULT_MIN_UTTERANCES_PER_SPEAKER})"
        )
    min_word_utts = manifest_stats.get("min_heldout_utterances_per_word", 0)
    if min_word_utts < DEFAULT_MIN_HELDOUT_UTTERANCES_PER_WORD:
        reasons.append(
            "min_heldout_utterances_per_word="
            f"{min_word_utts} below ({DEFAULT_MIN_HELDOUT_UTTERANCES_PER_WORD})"
        )
    if cfg.min_words < DEFAULT_MIN_WORDS:
        reasons.append(f"min_words={cfg.min_words} below Entry 096 ({DEFAULT_MIN_WORDS})")
    if manifest_stats["num_words"] < DEFAULT_MIN_WORDS:
        reasons.append(f"num_words={manifest_stats['num_words']} below Entry 096 ({DEFAULT_MIN_WORDS})")
    return reasons


def _reject_symlinks_in_output_path(path: Path, label: str) -> Path:
    """Fail closed if path contains NUL, is a directory, or traverses any symlink."""
    _validate_no_nul(str(path), label)
    abs_path = Path(os.path.abspath(str(path)))
    cur = Path(abs_path.anchor) if abs_path.anchor else Path(".")
    parts = abs_path.parts[1:] if abs_path.anchor else abs_path.parts
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"symlink not allowed in {label}: {cur}")
    if abs_path.exists() and abs_path.is_dir():
        raise ValueError(f"{label} must not be a directory: {abs_path}")
    return abs_path


def _atomic_write_predictions_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    """Atomically write per-utterance predictions JSONL with 0644 permissions and .tmp cleanup."""
    abs_path = _reject_symlinks_in_output_path(path, "dump_predictions")
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(abs_path.parent),
            prefix=f".{abs_path.name}.tmp.",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            for rec in records:
                fh.write(json.dumps(rec, sort_keys=False, allow_nan=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(str(tmp_path), 0o644)
        os.replace(str(tmp_path), str(abs_path))
        if os.name == "posix":
            dir_fd = os.open(str(abs_path.parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    except BaseException:
        if tmp_path is not None and (tmp_path.exists() or tmp_path.is_symlink()):
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _make_prediction_record(it: UtteranceItem, predicted_word: str, hit: int) -> Dict[str, Any]:
    """Build one per-utterance prediction dict compatible with exp_c_short_slice_audit.py."""
    duration_ms: Optional[float] = (
        round(it.end_ms - it.start_ms, 6)
        if (it.start_ms is not None and it.end_ms is not None)
        else None
    )
    return {
        "utt_id": it.utt_id,
        "wav_path": it.wav_path,
        "expected_word": it.word_id,
        "predicted_word": predicted_word,
        "predicted_word_id": predicted_word,
        "correct": bool(hit),
        "duration_ms": duration_ms,
        "split": it.split,
    }


def _classify_nearest_centroid(
    items: Sequence[UtteranceItem],
    pooled_by_utt: Dict[str, List[float]],
    train_word_override: Optional[Dict[str, str]] = None,
    predictions_out: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[int, int, Dict[str, float], float, float]:
    """Builds train centroids and scores held-out utterances deterministically."""
    train_by_word: Dict[str, List[Tuple[str, List[float]]]] = {}
    for it in items:
        if it.split == "train":
            label = train_word_override[it.utt_id] if train_word_override is not None else it.word_id
            train_by_word.setdefault(label, []).append((it.utt_id, pooled_by_utt[it.utt_id]))

    sorted_words = sorted(train_by_word.keys())
    centroids: Dict[str, List[float]] = {}
    for word_id in sorted_words:
        vecs = [vec for _, vec in sorted(train_by_word[word_id], key=lambda pair: pair[0])]
        dim = len(vecs[0])
        mean_vec = [0.0] * dim
        inv_c = 1.0 / float(len(vecs))
        for vec in vecs:
            for d in range(dim):
                mean_vec[d] += vec[d] * inv_c
        centroids[word_id] = l2_normalize(mean_vec)

    total_correct = 0
    total_heldout = 0
    per_speaker_hits: Dict[str, List[int]] = {}
    intra_cos: List[float] = []
    inter_cos: List[float] = []

    for it in sorted((x for x in items if x.split == "heldout"), key=lambda x: x.utt_id):
        vec = pooled_by_utt[it.utt_id]
        best_word = ""
        best_sim = -2.0
        for word_id in sorted_words:
            sim = dot_product(vec, centroids[word_id])
            if word_id == it.word_id:
                intra_cos.append(sim)
            else:
                inter_cos.append(sim)
            if sim > best_sim:
                best_sim = sim
                best_word = word_id
        hit = 1 if best_word == it.word_id else 0
        total_correct += hit
        total_heldout += 1
        per_speaker_hits.setdefault(it.speaker_id, []).append(hit)
        if predictions_out is not None:
            predictions_out.append(_make_prediction_record(it, best_word, hit))

    per_speaker_acc = {
        spk: float(sum(hits)) / float(len(hits))
        for spk, hits in sorted(per_speaker_hits.items())
    }
    intra_mean = statistics.mean(intra_cos) if intra_cos else 0.0
    inter_mean = statistics.mean(inter_cos) if inter_cos else 0.0
    return total_correct, total_heldout, per_speaker_acc, intra_mean, inter_mean


def _classify_binary_sdr_jaccard(
    items: Sequence[UtteranceItem],
    sdr_by_utt: Dict[str, List[float]],
    train_word_override: Optional[Dict[str, str]] = None,
    predictions_out: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[int, int, Dict[str, float], float, float, float]:
    """Classifies held-out 256/24 binary SDRs against train 256/24 binary word centroids via Jaccard."""
    train_by_word: Dict[str, List[List[float]]] = {}
    for it in sorted((x for x in items if x.split == "train"), key=lambda x: x.utt_id):
        label = train_word_override[it.utt_id] if train_word_override is not None else it.word_id
        train_by_word.setdefault(label, []).append(sdr_by_utt[it.utt_id])

    sorted_words = sorted(train_by_word.keys())
    word_sdr_centroids: Dict[str, List[float]] = {}
    for word_id in sorted_words:
        word_sdr_centroids[word_id] = pool_utterance_binary_sdr(train_by_word[word_id], DEFAULT_SDR_K)

    total_correct = 0
    total_heldout = 0
    per_speaker_hits: Dict[str, List[int]] = {}
    same_vals: List[float] = []
    diff_vals: List[float] = []

    for it in sorted((x for x in items if x.split == "heldout"), key=lambda x: x.utt_id):
        u_sdr = sdr_by_utt[it.utt_id]
        best_word = ""
        best_j = -1.0
        for word_id in sorted_words:
            j = binary_jaccard(u_sdr, word_sdr_centroids[word_id])
            if word_id == it.word_id:
                same_vals.append(j)
            else:
                diff_vals.append(j)
            if j > best_j:
                best_j = j
                best_word = word_id
        hit = 1 if best_word == it.word_id else 0
        total_correct += hit
        total_heldout += 1
        per_speaker_hits.setdefault(it.speaker_id, []).append(hit)
        if predictions_out is not None:
            predictions_out.append(_make_prediction_record(it, best_word, hit))

    per_speaker_acc = {
        spk: float(sum(hits)) / float(len(hits))
        for spk, hits in sorted(per_speaker_hits.items())
    }
    j_same = statistics.mean(same_vals) if same_vals else 0.0
    j_diff = statistics.mean(diff_vals) if diff_vals else 0.0
    return total_correct, total_heldout, per_speaker_acc, j_same, j_diff, j_same - j_diff


def pool_utterance_binary_sdr_thirds(
    frames: Sequence[Sequence[float]],
    k_active: int = DEFAULT_SDR_K,
) -> Tuple[List[float], ...]:
    """Pools an utterance into 3 contiguous temporal thirds, each a 256/24 binary SDR (Entry 106 C2)."""
    n_frames = len(frames)
    if n_frames <= 0:
        raise ValueError("utterance has zero frames")
    thirds: List[List[float]] = []
    for seg_idx in range(TEMPORAL_SEGMENTS):
        start_idx = (seg_idx * n_frames) // TEMPORAL_SEGMENTS
        end_idx = ((seg_idx + 1) * n_frames) // TEMPORAL_SEGMENTS
        if end_idx <= start_idx:
            pick = min(start_idx, n_frames - 1)
            seg_frames = [frames[pick]]
        else:
            seg_frames = list(frames[start_idx:end_idx])
        thirds.append(pool_utterance_binary_sdr(seg_frames, k_active))
    return tuple(thirds)


def _classify_binary_sdr_thirds_jaccard(
    items: Sequence[UtteranceItem],
    sdr_thirds_by_utt: Dict[str, Tuple[List[float], ...]],
    train_word_override: Optional[Dict[str, str]] = None,
) -> Tuple[int, int]:
    """Classifies held-out utterances by mean Jaccard across 3 temporal-third 256/24 binary SDRs."""
    train_by_word: Dict[str, List[Tuple[List[float], ...]]] = {}
    for it in sorted((x for x in items if x.split == "train"), key=lambda x: x.utt_id):
        label = train_word_override[it.utt_id] if train_word_override is not None else it.word_id
        train_by_word.setdefault(label, []).append(sdr_thirds_by_utt[it.utt_id])

    sorted_words = sorted(train_by_word.keys())
    word_centroids: Dict[str, Tuple[List[float], ...]] = {}
    for word_id in sorted_words:
        word_samples = train_by_word[word_id]
        seg_centroids: List[List[float]] = []
        for seg_idx in range(TEMPORAL_SEGMENTS):
            seg_centroids.append(
                pool_utterance_binary_sdr([sample[seg_idx] for sample in word_samples], DEFAULT_SDR_K)
            )
        word_centroids[word_id] = tuple(seg_centroids)

    total_correct = 0
    total_heldout = 0
    inv_segs = 1.0 / float(TEMPORAL_SEGMENTS)
    for it in sorted((x for x in items if x.split == "heldout"), key=lambda x: x.utt_id):
        u_thirds = sdr_thirds_by_utt[it.utt_id]
        best_word = ""
        best_j = -1.0
        for word_id in sorted_words:
            c_thirds = word_centroids[word_id]
            mean_j = sum(binary_jaccard(u_thirds[i], c_thirds[i]) for i in range(TEMPORAL_SEGMENTS)) * inv_segs
            if mean_j > best_j:
                best_j = mean_j
                best_word = word_id
        if best_word == it.word_id:
            total_correct += 1
        total_heldout += 1
    return total_correct, total_heldout


def _compute_sdr_jaccard_metrics(
    items: Sequence[UtteranceItem],
    sdr_by_utt: Dict[str, List[float]],
) -> Tuple[float, float, float]:
    """Computes held-out jaccard_same, jaccard_diff, and sdr_gap against train word SDR centroids."""
    _, _, _, j_same, j_diff, sdr_gap = _classify_binary_sdr_jaccard(items, sdr_by_utt)
    return j_same, j_diff, sdr_gap


def _evaluate_single_seed(
    spec: EncoderSpec,
    items: Sequence[UtteranceItem],
    frame_embeddings_by_utt: Dict[str, Sequence[Sequence[float]]],
    seed: int,
    cfg: BenchConfig,
    manifest_stats: Dict[str, Any],
    extra_incomplete_reasons: Sequence[str] = (),
    predictions_out: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Evaluates one encoder on one seed plus shuffled-label and shuffled-frame controls."""
    pooled_by_utt: Dict[str, List[float]] = {}
    sdr_by_utt: Dict[str, List[float]] = {}
    sdr_thirds_by_utt: Dict[str, Tuple[List[float], ...]] = {}
    shuffled_frames_pooled: Dict[str, List[float]] = {}
    shuffled_frames_sdr_thirds: Dict[str, Tuple[List[float], ...]] = {}
    expected_dim: Optional[int] = None
    rng_frames = random.Random(seed ^ 0xF00DF00D)

    for it in sorted(items, key=lambda x: x.utt_id):
        if it.utt_id not in frame_embeddings_by_utt:
            raise KeyError(f"missing frame embeddings for utt_id={it.utt_id} ({spec.name})")
        frames = frame_embeddings_by_utt[it.utt_id]
        pooled = pool_variable_length_utterance(frames)
        if expected_dim is None:
            expected_dim = len(pooled)
        elif len(pooled) != expected_dim:
            raise ValueError(f"inconsistent pooled dim for {it.utt_id}: {len(pooled)} != {expected_dim}")
        pooled_by_utt[it.utt_id] = pooled
        shuf_seq = list(frames)
        rng_frames.shuffle(shuf_seq)
        shuffled_frames_pooled[it.utt_id] = pool_variable_length_utterance(shuf_seq)
        if spec.is_binary_sdr:
            sdr_by_utt[it.utt_id] = pool_utterance_binary_sdr(frames, DEFAULT_SDR_K)
            sdr_thirds_by_utt[it.utt_id] = pool_utterance_binary_sdr_thirds(frames, DEFAULT_SDR_K)
            shuffled_frames_sdr_thirds[it.utt_id] = pool_utterance_binary_sdr_thirds(shuf_seq, DEFAULT_SDR_K)

    # Always compute 3-third float-pooled metrics as reference diagnostics.
    float_preds = predictions_out if (predictions_out is not None and not spec.is_binary_sdr) else None
    f_corr, f_tot, f_per_spk_acc, intra_cos, inter_cos = _classify_nearest_centroid(
        items, pooled_by_utt, predictions_out=float_preds
    )
    float_ref_top1 = float(f_corr) / float(f_tot)
    f_shuf_corr, f_shuf_tot, _, _, _ = _classify_nearest_centroid(items, shuffled_frames_pooled)
    float_ref_shuf_frames_top1 = float(f_shuf_corr) / float(f_shuf_tot)

    train_items_sorted = sorted((x for x in items if x.split == "train"), key=lambda x: x.utt_id)
    base_labels = [it.word_id for it in train_items_sorted]

    if spec.is_binary_sdr:
        # Entry 105 C1: decisive binary SDR rows score Top-1, worst-speaker, and controls on 256/24 SDR.
        correct, total, per_spk_acc, j_same, j_diff, sdr_gap = _classify_binary_sdr_jaccard(
            items, sdr_by_utt, predictions_out=predictions_out
        )
        shuf_accs: List[float] = []
        for perm_idx in range(5):
            shuf_labels = list(base_labels)
            rng_labels = random.Random(seed ^ 0x5A5A5A5A ^ (perm_idx * 0x9E3779B1))
            rng_labels.shuffle(shuf_labels)
            label_override = {it.utt_id: lbl for it, lbl in zip(train_items_sorted, shuf_labels)}
            sl_corr, sl_tot, _, _, _, _ = _classify_binary_sdr_jaccard(items, sdr_by_utt, label_override)
            shuf_accs.append(float(sl_corr) / float(sl_tot))
        shuffled_label_top1 = statistics.mean(shuf_accs)
        # Entry 106 C2: whole-utterance SDR is order-invariant -> mark shuffled_frames N/A on decisive row,
        # and evaluate shuffled_frames on the 3-third 256/24 SDR reference row.
        shuffled_frame_top1: Optional[float] = None
        shuffled_frames_note = "N/A (order-invariant whole-utterance SDR; see sdr_thirds_ref_shuffled_frames_top1)"
        t3_corr, t3_tot = _classify_binary_sdr_thirds_jaccard(items, sdr_thirds_by_utt)
        sdr_thirds_ref_top1: Optional[float] = float(t3_corr) / float(t3_tot)
        t3_sf_corr, t3_sf_tot = _classify_binary_sdr_thirds_jaccard(items, shuffled_frames_sdr_thirds)
        sdr_thirds_ref_shuf_frames_top1: Optional[float] = float(t3_sf_corr) / float(t3_sf_tot)
    else:
        correct, total, per_spk_acc = f_corr, f_tot, f_per_spk_acc
        j_same, j_diff, sdr_gap = 0.0, 0.0, intra_cos - inter_cos
        shuf_accs = []
        for perm_idx in range(5):
            shuf_labels = list(base_labels)
            rng_labels = random.Random(seed ^ 0x5A5A5A5A ^ (perm_idx * 0x9E3779B1))
            rng_labels.shuffle(shuf_labels)
            label_override = {it.utt_id: lbl for it, lbl in zip(train_items_sorted, shuf_labels)}
            sl_corr, sl_tot, _, _, _ = _classify_nearest_centroid(items, pooled_by_utt, label_override)
            shuf_accs.append(float(sl_corr) / float(sl_tot))
        shuffled_label_top1 = statistics.mean(shuf_accs)
        shuffled_frame_top1 = float_ref_shuf_frames_top1
        shuffled_frames_note = "3-third float-pooled utterance order sensitivity"
        sdr_thirds_ref_top1 = None
        sdr_thirds_ref_shuf_frames_top1 = None

    if predictions_out is not None:
        seed_hex = f"0x{seed:016x}"
        for rec in predictions_out:
            rec["encoder"] = spec.name
            rec["seed"] = seed_hex
    top1 = float(correct) / float(total)
    ci_low, ci_high = wilson_ci95(correct, total)
    spk_vals = list(per_spk_acc.values())
    spk_min = min(spk_vals)

    incomplete_reasons = _contract_incomplete_reasons(manifest_stats, cfg) + list(extra_incomplete_reasons)
    control_valid = shuffled_label_top1 <= cfg.max_shuffled_label_top1

    if not control_valid:
        verdict = "INVALID"
    elif incomplete_reasons:
        verdict = "INCOMPLETE"
    elif top1 < cfg.kill_top1_max:
        verdict = "KILL"
    else:
        if spec.is_binary_sdr:
            passed = (
                top1 >= cfg.pass_top1_min
                and sdr_gap >= cfg.pass_sdr_gap_min
                and j_same >= cfg.pass_jaccard_same_min
                and j_diff <= cfg.pass_jaccard_diff_max
                and spk_min >= cfg.pass_min_speaker_acc
            )
        else:
            passed = (
                top1 >= cfg.pass_top1_min
                and (intra_cos - inter_cos) >= cfg.pass_sdr_gap_min
                and spk_min >= cfg.pass_min_speaker_acc
            )
        verdict = "PASS" if passed else "FAIL"

    return {
        "seed": f"0x{seed:016x}",
        "top1_accuracy": round(top1, 6),
        "correct": correct,
        "total": total,
        "wilson_ci95_low": round(ci_low, 6),
        "wilson_ci95_high": round(ci_high, 6),
        "speaker_accuracy_min": round(spk_min, 6),
        "speaker_accuracy_mean": round(statistics.mean(spk_vals), 6),
        "speaker_accuracy_std": round(statistics.stdev(spk_vals) if len(spk_vals) >= 2 else 0.0, 6),
        "per_speaker_accuracy": {k: round(v, 6) for k, v in per_spk_acc.items()},
        "jaccard_same": round(j_same, 6),
        "jaccard_diff": round(j_diff, 6),
        "sdr_gap": round(sdr_gap, 6),
        "float_pool_ref_top1": round(float_ref_top1, 6),
        "float_pool_ref_shuffled_frames_top1": round(float_ref_shuf_frames_top1, 6),
        "intra_cosine_mean": round(intra_cos, 6),
        "inter_cosine_mean": round(inter_cos, 6),
        "shuffled_labels_top1": round(shuffled_label_top1, 6),
        "shuffled_frames_top1": round(shuffled_frame_top1, 6) if shuffled_frame_top1 is not None else None,
        "shuffled_frames_note": shuffled_frames_note,
        "sdr_thirds_ref_top1": round(sdr_thirds_ref_top1, 6) if sdr_thirds_ref_top1 is not None else None,
        "sdr_thirds_ref_shuffled_frames_top1": (
            round(sdr_thirds_ref_shuf_frames_top1, 6) if sdr_thirds_ref_shuf_frames_top1 is not None else None
        ),
        "control_valid": control_valid,
        "verdict": verdict,
    }


def evaluate_encoder_multiseed(
    encoder_name: str,
    items: Sequence[UtteranceItem],
    frames_by_seed: Dict[int, Dict[str, Sequence[Sequence[float]]]],
    cfg: BenchConfig,
    manifest_stats: Dict[str, Any],
    extra_incomplete_reasons: Sequence[str] = (),
    predictions_out: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Aggregates 3-seed evaluation for one encoder row under Entry 096 + 104 V + 105 V."""
    if encoder_name not in ENCODER_REGISTRY:
        raise ValueError(f"unknown encoder: {encoder_name}")
    spec = ENCODER_REGISTRY[encoder_name]

    seed_rows: List[Dict[str, Any]] = []
    for seed_idx, seed in enumerate(cfg.seeds):
        seed_preds = predictions_out if (predictions_out is not None and seed_idx == 0) else None
        seed_rows.append(
            _evaluate_single_seed(
                spec,
                items,
                frames_by_seed[seed],
                seed,
                cfg,
                manifest_stats,
                extra_incomplete_reasons,
                predictions_out=seed_preds,
            )
        )

    verdicts = [r["verdict"] for r in seed_rows]
    incomplete_reasons = _contract_incomplete_reasons(manifest_stats, cfg) + list(extra_incomplete_reasons)
    if any(v == "INVALID" for v in verdicts):
        agg_verdict = "INVALID"
    elif incomplete_reasons or any(v == "INCOMPLETE" for v in verdicts):
        agg_verdict = "INCOMPLETE"
    elif all(v == "PASS" for v in verdicts):
        agg_verdict = "PASS"
    elif any(v == "KILL" for v in verdicts):
        agg_verdict = "KILL"
    else:
        agg_verdict = "FAIL"

    return {
        "encoder": spec.name,
        "backend": spec.backend,
        "is_binary_sdr": spec.is_binary_sdr,
        "decisive_row": spec.decisive_row,
        "hf_model_id": spec.hf_model_id,
        "license_spdx": spec.license_spdx,
        "commercial_ok": spec.commercial_ok,
        "reference_only": spec.reference_only,
        "uses_text_labels": spec.uses_text_labels,
        "license_note": spec.license_note,
        "comparison_rule": COMPARISON_RULE_ID,
        "top1_accuracy_mean": round(statistics.mean(r["top1_accuracy"] for r in seed_rows), 6),
        "top1_accuracy_min": round(min(r["top1_accuracy"] for r in seed_rows), 6),
        "float_pool_ref_top1_mean": round(statistics.mean(r["float_pool_ref_top1"] for r in seed_rows), 6),
        "jaccard_same_mean": round(statistics.mean(r["jaccard_same"] for r in seed_rows), 6),
        "jaccard_diff_mean": round(statistics.mean(r["jaccard_diff"] for r in seed_rows), 6),
        "sdr_gap_mean": round(statistics.mean(r["sdr_gap"] for r in seed_rows), 6),
        "speaker_accuracy_min": round(min(r["speaker_accuracy_min"] for r in seed_rows), 6),
        "shuffled_labels_top1_max": round(max(r["shuffled_labels_top1"] for r in seed_rows), 6),
        "shuffled_frames_top1_mean": (
            None
            if spec.is_binary_sdr
            else round(statistics.mean(r["shuffled_frames_top1"] for r in seed_rows), 6)
        ),
        "shuffled_frames_note": (
            "N/A (order-invariant whole-utterance SDR; see sdr_thirds_ref_shuffled_frames_top1_mean)"
            if spec.is_binary_sdr
            else "3-third float-pooled utterance order sensitivity"
        ),
        "sdr_thirds_ref_top1_mean": (
            round(statistics.mean(r["sdr_thirds_ref_top1"] for r in seed_rows), 6)
            if spec.is_binary_sdr
            else None
        ),
        "sdr_thirds_ref_shuffled_frames_top1_mean": (
            round(statistics.mean(r["sdr_thirds_ref_shuffled_frames_top1"] for r in seed_rows), 6)
            if spec.is_binary_sdr
            else None
        ),
        "per_seed": seed_rows,
        "contract_complete": len(incomplete_reasons) == 0,
        "incomplete_reasons": incomplete_reasons,
        "verdict": agg_verdict,
    }


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant is forbidden: {token}")


def _reject_duplicate_json_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = val
    return out


class _JsonWindow:
    """Reads one JSON file piece by piece and decodes a single value at a time."""

    # One utterance takes a few MB; a longer value is a broken file, not a reason to read all of it into memory.
    MAX_VALUE_CHARS = 1 << 28
    # The end of a piece can cut a number, a literal or an escape, all far shorter than this.
    CUT_TOKEN_CHARS = 64

    def __init__(self, stream: TextIO, chunk_chars: int) -> None:
        if chunk_chars < 1:
            raise ValueError(f"chunk_chars must be positive, got {chunk_chars}")
        self._stream = stream
        self._chunk_chars = chunk_chars
        self._text = ""
        self._pos = 0
        self._eof = False
        self._decoder = json.JSONDecoder(
            parse_constant=_reject_json_constant, object_pairs_hook=_reject_duplicate_json_keys
        )

    def _read_more(self) -> None:
        # At least doubles the unread text, so a long value is retried only a few times.
        chunk = self._stream.read(max(self._chunk_chars, len(self._text) - self._pos))
        self._eof = not chunk
        self._text = self._text[self._pos :] + chunk
        self._pos = 0

    def peek(self) -> str:
        """Next character that is not white space, or an empty string at the end of the file."""
        while True:
            while self._pos < len(self._text) and self._text[self._pos] in " \t\r\n":
                self._pos += 1
            if self._pos < len(self._text) or self._eof:
                return self._text[self._pos : self._pos + 1]
            self._read_more()

    def take(self, expected: str) -> None:
        found = self.peek()
        if found != expected:
            raise ValueError(f"malformed JSON: expected {expected!r}, found {found!r}")
        self._pos += 1

    def value(self) -> Any:
        self.peek()
        while True:
            try:
                result, end = self._decoder.raw_decode(self._text, self._pos)
                if end + 2 < len(self._text) or self._eof:
                    self._pos = end
                    return result
                # Too close to the end of the piece: '1' could be the start of '12', '1.5' or '1e-5'.
            except json.JSONDecodeError as exc:
                cut = exc.msg.startswith("Unterminated string") or exc.pos + self.CUT_TOKEN_CHARS >= len(self._text)
                if self._eof or not cut:
                    raise
            except RecursionError as exc:
                raise ValueError("malformed JSON: nested too deeply") from exc
            if len(self._text) - self._pos > self.MAX_VALUE_CHARS:
                raise ValueError(f"malformed JSON: a value is longer than {self.MAX_VALUE_CHARS} characters")
            self._read_more()


def _iter_top_level_json_items(path: Path, chunk_chars: int = 1 << 24) -> Iterator[Tuple[str, Any]]:
    """Yields (key, value) of the top-level JSON object of a file.

    json.loads() of a whole feature file keeps every number as a Python object (over 2 GB for 1000 utterances).
    """
    with path.open("r", encoding="utf-8") as stream:
        window = _JsonWindow(stream, chunk_chars)
        window.take("{")
        seen: Set[str] = set()
        while window.peek() != "}" or seen:
            if window.peek() != '"':
                raise ValueError(f"malformed JSON: expected a key, found {window.peek()!r}")
            key = window.value()
            if key in seen:
                raise ValueError(f"duplicate JSON key: {key}")
            seen.add(key)
            window.take(":")
            value = window.value()
            if window.peek() not in (",", "}"):
                raise ValueError(f"malformed JSON after the value of {key}")
            yield key, value
            if window.peek() == "}":
                break
            window.take(",")
        window.take("}")
        if window.peek():
            raise ValueError("malformed JSON: extra data after the object")


def _parse_ssl_utterance(utt_id: str, seq: Any, features_json: Path) -> List[Sequence[float]]:
    """Checks every number of one utterance and packs each frame into a compact array of doubles."""
    if not utt_id.strip():
        raise ValueError(f"invalid utt_id key in {features_json}")
    if not isinstance(seq, list) or not seq:
        raise ValueError(f"invalid frame sequence for {utt_id} in {features_json}")
    parsed_seq: List[Sequence[float]] = []
    for frame in seq:
        if not isinstance(frame, list) or not frame:
            raise ValueError(f"invalid frame entry for {utt_id} in {features_json}")
        for x in frame:
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                raise ValueError(f"non-numeric SSL feature for {utt_id} in {features_json}")
            if not -sys.float_info.max <= x <= sys.float_info.max:
                raise ValueError(f"non-finite SSL feature for {utt_id} in {features_json}")
        parsed_seq.append(array("d", frame))
    return parsed_seq


def load_precomputed_ssl_features(features_json: Path) -> SslFeatureBundle:
    """Loads and validates precomputed SSL features + provenance metadata."""
    _validate_no_nul(str(features_json), "features_json")
    digest = sha256_file(features_json)
    meta: Any = None
    out: Dict[str, Sequence[Sequence[float]]] = {}
    width = 0
    for key, value in _iter_top_level_json_items(features_json):
        if key == "_meta":
            meta = value
            continue
        out[key] = _parse_ssl_utterance(key, value, features_json)
        width = width or len(out[key][0])
        if any(len(frame) != width for frame in out[key]):
            raise ValueError(f"frames of different width for {key} in {features_json}")

    model_rev = "unspecified"
    layer_idx = -1
    sample_rate_hz = DEFAULT_SAMPLE_RATE
    missing_meta: List[str] = []
    if meta is None:
        missing_meta.append("_meta")
    else:
        if not isinstance(meta, dict):
            raise ValueError(f"_meta must be a JSON object in {features_json}")
        raw_rev = meta.get("model_rev")
        if isinstance(raw_rev, str) and raw_rev.strip() and raw_rev.strip() != "unspecified":
            model_rev = raw_rev.strip()
        else:
            missing_meta.append("model_rev")
        raw_layer = meta.get("layer_idx")
        if isinstance(raw_layer, int) and not isinstance(raw_layer, bool) and raw_layer >= 0:
            layer_idx = raw_layer
        else:
            missing_meta.append("layer_idx")
        raw_sr = meta.get("sample_rate_hz")
        if raw_sr is None:
            missing_meta.append("sample_rate_hz")
        else:
            if isinstance(raw_sr, bool) or not isinstance(raw_sr, int):
                raise ValueError(f"invalid SSL sample_rate_hz={raw_sr!r} in {features_json}")
            sample_rate_hz = raw_sr
            if sample_rate_hz != DEFAULT_SAMPLE_RATE:
                raise ValueError(f"SSL feature sample_rate_hz={sample_rate_hz} != 16000 in {features_json}")

    if not out:
        raise ValueError(f"no utterance features found in {features_json}")
    return SslFeatureBundle(
        frames_by_utt=out,
        sha256=digest,
        model_rev=model_rev,
        layer_idx=layer_idx,
        sample_rate_hz=sample_rate_hz,
        has_valid_meta=len(missing_meta) == 0,
        meta_missing_fields=tuple(missing_meta),
    )


def verify_dataset_coverage(
    items: Sequence[UtteranceItem],
    target_words: Sequence[str] = DEFAULT_RUSSIAN_20_WORDS,
    min_heldout_per_word: int = DEFAULT_MIN_HELDOUT_UTTERANCES_PER_WORD,
) -> Dict[str, Any]:
    """Checks Golos/Common Voice manifest coverage: >=20 words, >=8 speakers, >=400 utts, per-word min."""
    target_set = set(target_words)
    all_words = sorted({it.word_id for it in items})
    present_words = {it.word_id for it in items if it.word_id in target_set}
    heldout_spks = {it.speaker_id for it in items if it.split == "heldout"}
    heldout_count = sum(1 for it in items if it.split == "heldout")
    heldout_by_word: Dict[str, int] = {w: 0 for w in all_words}
    for it in items:
        if it.split == "heldout":
            heldout_by_word[it.word_id] = heldout_by_word.get(it.word_id, 0) + 1
    min_word_heldout = min(heldout_by_word.values()) if heldout_by_word else 0
    underrepresented = sorted(w for w, c in heldout_by_word.items() if c < min_heldout_per_word)
    return {
        "target_word_count": len(target_set),
        "matched_target_words": len(present_words),
        "missing_target_words": sorted(target_set.difference(present_words)),
        "heldout_speakers": len(heldout_spks),
        "heldout_utterances": heldout_count,
        "min_heldout_utterances_per_word": min_word_heldout,
        "underrepresented_words": underrepresented,
        "meets_entry104_minimums": (
            len(present_words) >= DEFAULT_MIN_WORDS
            and len(heldout_spks) >= DEFAULT_MIN_HELDOUT_SPEAKERS
            and heldout_count >= DEFAULT_MIN_HELDOUT_UTTERANCES
            and min_word_heldout >= min_heldout_per_word
        ),
    }


def run_benchmark(
    manifest_path: Path,
    encoders: Sequence[str],
    cfg: BenchConfig,
    ssl_features_dir: Optional[Path] = None,
    custom_extractors: Optional[Dict[str, Callable[[UtteranceItem, int], Sequence[Sequence[float]]]]] = None,
    dump_predictions_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Runs Experiment C across requested encoders and 3 seeds."""
    if not encoders:
        raise ValueError("empty encoders list")
    if len(set(encoders)) != len(encoders):
        raise ValueError(f"duplicate encoder names in request: {list(encoders)}")
    for enc_name in encoders:
        if enc_name not in ENCODER_REGISTRY:
            raise ValueError(f"unknown encoder '{enc_name}'")
    if dump_predictions_path is not None:
        _reject_symlinks_in_output_path(dump_predictions_path, "dump_predictions")

    items = load_manifest_csv(manifest_path)
    manifest_sha256 = sha256_file(manifest_path)
    manifest_stats = validate_manifest_contract(items, cfg)
    dataset_coverage = verify_dataset_coverage(
        items, min_heldout_per_word=cfg.min_heldout_utterances_per_word
    )
    base_dir = manifest_path.resolve(strict=True).parent

    resolved_ssl_dir: Optional[Path] = None
    if ssl_features_dir is not None:
        _validate_no_nul(str(ssl_features_dir), "ssl_features_dir")
        resolved_ssl_dir = ssl_features_dir.resolve(strict=False)
        if not resolved_ssl_dir.is_dir():
            raise FileNotFoundError(f"ssl_features_dir not found: {ssl_features_dir}")

    mel_cache: Dict[str, List[List[float]]] = {}
    need_mel = any(
        name in ("sdr_mel_baseline", "sdr_improved")
        and (custom_extractors is None or name not in custom_extractors)
        for name in encoders
    )
    if need_mel:
        for it in items:
            wav_file = _resolve_safe_wav_path(base_dir, it.wav_path)
            samples, sr = read_wav_pcm16_mono(
                wav_file, it.start_ms, it.end_ms, cfg.required_sample_rate_hz
            )
            mel_cache[it.utt_id] = extract_log_mel_frames(samples, sample_rate=sr)

    def _make_skipped_row(row_spec: EncoderSpec, reason: str) -> Dict[str, Any]:
        return {
            "encoder": row_spec.name,
            "backend": row_spec.backend,
            "is_binary_sdr": row_spec.is_binary_sdr,
            "decisive_row": row_spec.decisive_row,
            "hf_model_id": row_spec.hf_model_id,
            "license_spdx": row_spec.license_spdx,
            "commercial_ok": row_spec.commercial_ok,
            "reference_only": row_spec.reference_only,
            "uses_text_labels": row_spec.uses_text_labels,
            "license_note": row_spec.license_note,
            "comparison_rule": COMPARISON_RULE_ID,
            "skipped": True,
            "skip_reason": reason,
            "contract_complete": False,
            "incomplete_reasons": [reason],
            "top1_accuracy_mean": None,
            "top1_accuracy_std": None,
            "jaccard_same_mean": None,
            "jaccard_diff_mean": None,
            "sdr_gap_mean": None,
            "min_speaker_acc_mean": None,
            "shuffled_label_top1_mean": None,
            "shuffled_frames_top1_mean": None,
            "verdict": "SKIPPED",
        }

    ssl_bundles: Dict[str, SslFeatureBundle] = {}
    failed_optional_ssl: Dict[str, str] = {}
    ssl_provenance: Dict[str, Dict[str, Any]] = {}
    proj_cache: Dict[Tuple[int, int], List[List[float]]] = {}

    mel_train_stats: Optional[Tuple[List[float], List[float]]] = None
    if need_mel:
        mel_train_stats = fit_train_channel_stats(items, mel_cache)

    ssl_train_stats: Dict[str, Tuple[List[float], List[float]]] = {}
    rows: List[Dict[str, Any]] = []
    dumped_by_encoder: Dict[str, List[Dict[str, Any]]] = {}
    for enc_name in encoders:
        spec = ENCODER_REGISTRY[enc_name]
        frames_by_seed: Dict[int, Dict[str, Sequence[Sequence[float]]]] = {}
        extra_incomplete: List[str] = []

        if custom_extractors is not None and enc_name in custom_extractors:
            for seed in cfg.seeds:
                frames_by_seed[seed] = {it.utt_id: custom_extractors[enc_name](it, seed) for it in items}
        elif enc_name == "sdr_mel_baseline":
            assert mel_train_stats is not None
            mel_mean, mel_std = mel_train_stats
            for seed in cfg.seeds:
                enc = BuiltinSdrMelBaselineEncoder(seed=seed, channel_mean=mel_mean, channel_std=mel_std)
                frames_by_seed[seed] = {it.utt_id: enc.encode_mel_frames(mel_cache[it.utt_id]) for it in items}
        elif enc_name == "sdr_improved":
            for seed in cfg.seeds:
                enc_imp = BuiltinSdrImprovedEncoder(seed=seed)
                frames_by_seed[seed] = {it.utt_id: enc_imp.encode_mel_frames(mel_cache[it.utt_id]) for it in items}
        else:
            ssl_key = spec.ssl_source_key
            is_optional_ref = spec.reference_only and not spec.decisive_row
            if is_optional_ref and ssl_key in failed_optional_ssl:
                rows.append(_make_skipped_row(spec, failed_optional_ssl[ssl_key]))
                continue
            if ssl_key not in ssl_bundles:
                missing_ref_reason: Optional[str] = None
                if resolved_ssl_dir is None:
                    if is_optional_ref:
                        missing_ref_reason = f"optional reference_only SSL dir not provided ({ssl_key}.json)"
                    else:
                        raise ValueError(f"encoder '{enc_name}' requires --ssl-features-dir containing {ssl_key}.json")
                else:
                    feat_path = (resolved_ssl_dir / f"{ssl_key}.json").resolve(strict=False)
                    if not feat_path.is_relative_to(resolved_ssl_dir):
                        raise ValueError(f"SSL feature path escapes ssl_features_dir: {feat_path}")
                    if not feat_path.is_file():
                        if is_optional_ref:
                            missing_ref_reason = f"optional reference_only SSL features unavailable: {ssl_key}.json"
                        else:
                            raise FileNotFoundError(f"precomputed SSL features missing: {feat_path}")
                if missing_ref_reason is not None:
                    failed_optional_ssl[ssl_key] = missing_ref_reason
                    rows.append(_make_skipped_row(spec, missing_ref_reason))
                    continue
                try:
                    bundle = load_precomputed_ssl_features(feat_path)
                except (OSError, ValueError) as exc:
                    if is_optional_ref:
                        reason = f"optional reference_only SSL features unreadable: {ssl_key}.json ({exc})"
                        failed_optional_ssl[ssl_key] = reason
                        rows.append(_make_skipped_row(spec, reason))
                        continue
                    raise
                ssl_bundles[ssl_key] = bundle
                ssl_provenance[f"{ssl_key}.json"] = {
                    "sha256": bundle.sha256,
                    "model_rev": bundle.model_rev,
                    "layer_idx": bundle.layer_idx,
                    "sample_rate_hz": bundle.sample_rate_hz,
                    "has_valid_meta": bundle.has_valid_meta,
                    "meta_missing_fields": list(bundle.meta_missing_fields),
                }
            bundle = ssl_bundles[ssl_key]
            raw_frames = bundle.frames_by_utt
            if spec.decisive_row and not bundle.has_valid_meta:
                extra_incomplete.append(
                    f"missing SSL _meta fields in {ssl_key}.json: {','.join(bundle.meta_missing_fields)}"
                )
            try:
                if spec.is_binary_sdr:
                    if ssl_key not in ssl_train_stats:
                        ssl_train_stats[ssl_key] = fit_train_channel_stats(items, raw_frames)
                    c_mean, c_std = ssl_train_stats[ssl_key]
                    for seed in cfg.seeds:
                        frames_by_seed[seed] = {
                            it.utt_id: project_frames_to_sdr256(
                                raw_frames[it.utt_id],
                                seed=seed,
                                k_active=DEFAULT_SDR_K,
                                proj_cache=proj_cache,
                                channel_mean=c_mean,
                                channel_std=c_std,
                            )
                            for it in items
                        }
                else:
                    missing_utts = [it.utt_id for it in items if it.utt_id not in raw_frames]
                    if missing_utts:
                        raise KeyError(f"missing utterance frames: {missing_utts[0]}")
                    for seed in cfg.seeds:
                        frames_by_seed[seed] = raw_frames
            except (KeyError, ValueError) as exc:
                if is_optional_ref:
                    reason = f"optional reference_only SSL features malformed: {ssl_key}.json ({exc})"
                    failed_optional_ssl[ssl_key] = reason
                    rows.append(_make_skipped_row(spec, reason))
                    continue
                raise

        enc_preds: Optional[List[Dict[str, Any]]] = [] if dump_predictions_path is not None else None
        rows.append(
            evaluate_encoder_multiseed(
                enc_name,
                items,
                frames_by_seed,
                cfg,
                manifest_stats,
                extra_incomplete_reasons=extra_incomplete,
                predictions_out=enc_preds,
            )
        )
        if enc_preds is not None:
            dumped_by_encoder[enc_name] = enc_preds

    decisive_required = [name for name in ENCODER_ORDER if ENCODER_REGISTRY[name].decisive_row]
    missing_encoders = [name for name in decisive_required if name not in encoders]
    experiment_incomplete_reasons = _contract_incomplete_reasons(manifest_stats, cfg)
    if missing_encoders:
        experiment_incomplete_reasons.append(
            f"missing decisive encoders: {','.join(missing_encoders)}"
        )

    commercial_passed = [
        r["encoder"]
        for r in rows
        if r["verdict"] == "PASS" and r["decisive_row"] and r["commercial_ok"] and not r["reference_only"]
    ]
    reference_only_passed = [
        r["encoder"]
        for r in rows
        if r["verdict"] == "PASS" and r["decisive_row"] and r["reference_only"]
    ]

    if any(r["verdict"] == "INVALID" for r in rows if r["decisive_row"]):
        experiment_verdict = "INVALID"
        verdict_note = "Shuffled-label control exceeded 10% on a decisive row."
    elif experiment_incomplete_reasons or any(r["verdict"] == "INCOMPLETE" for r in rows if r["decisive_row"]):
        experiment_verdict = "INCOMPLETE"
        verdict_note = "Entry 096 / 104 V contract incomplete; cannot emit PASS."
    elif commercial_passed:
        experiment_verdict = "PASS"
        verdict_note = f"Commercial-safe decisive 256/24 SDR PASS: {', '.join(commercial_passed)}."
    elif reference_only_passed:
        experiment_verdict = "FAIL"
        verdict_note = (
            f"Only non-commercial reference_only encoder(s) passed ({', '.join(reference_only_passed)}); "
            "commercial-safe replacement required."
        )
    elif all(r["verdict"] == "KILL" for r in rows if r["decisive_row"]):
        experiment_verdict = "KILL"
        verdict_note = "All decisive encoders fell below 40% Top-1 KILL floor."
    else:
        experiment_verdict = "FAIL"
        verdict_note = "No commercial-safe decisive encoder met Entry 096 PASS thresholds."

    if dump_predictions_path is not None:
        selected_enc: Optional[str] = None
        for r in rows:
            if not r.get("skipped") and r.get("decisive_row") and r["encoder"] in dumped_by_encoder:
                selected_enc = r["encoder"]
                break
        if selected_enc is None:
            for r in rows:
                if not r.get("skipped") and r["encoder"] in dumped_by_encoder:
                    selected_enc = r["encoder"]
                    break
        if selected_enc is None or not dumped_by_encoder.get(selected_enc):
            raise ValueError("no evaluated encoder produced predictions to dump")
        _atomic_write_predictions_jsonl(dump_predictions_path, dumped_by_encoder[selected_enc])

    return {
        "schema_version": 3,
        "experiment": "PR-SPEECH-00c",
        "experiment_verdict": experiment_verdict,
        "verdict_note": verdict_note,
        "missing_encoders": missing_encoders,
        "incomplete_reasons": experiment_incomplete_reasons,
        "comparison_rule": COMPARISON_RULE_ID,
        "channel_standardization": "train_only_zscore",
        "rel_std_floor": DEFAULT_REL_STD_FLOOR,
        "min_std": DEFAULT_MIN_STD,
        "sample_rate_hz": cfg.required_sample_rate_hz,
        "seeds": [f"0x{s:016x}" for s in cfg.seeds],
        "manifest_sha256": manifest_sha256,
        "ssl_feature_files": ssl_provenance,
        "dataset_coverage": dataset_coverage,
        "criteria": {
            "min_heldout_speakers": cfg.min_heldout_speakers,
            "min_heldout_utterances": cfg.min_heldout_utterances,
            "min_utterances_per_speaker": cfg.min_utterances_per_speaker,
            "min_heldout_utterances_per_word": cfg.min_heldout_utterances_per_word,
            "min_words": cfg.min_words,
            "pass_top1_min": cfg.pass_top1_min,
            "pass_sdr_gap_min": cfg.pass_sdr_gap_min,
            "pass_jaccard_same_min": cfg.pass_jaccard_same_min,
            "pass_jaccard_diff_max": cfg.pass_jaccard_diff_max,
            "kill_top1_max": cfg.kill_top1_max,
            "pass_min_speaker_acc": cfg.pass_min_speaker_acc,
            "max_shuffled_label_top1": cfg.max_shuffled_label_top1,
        },
        "manifest": manifest_stats,
        "results": rows,
    }


def _synth_formant_frames(
    word_idx: int,
    spk_idx: int,
    utt_seed: int,
    noise_only: bool,
) -> List[List[float]]:
    """Generates deterministic 80-bin multi-formant frames for real-path self-check."""
    rng = random.Random(utt_seed)
    n_frames = 9
    frames: List[List[float]] = []
    # Three distinct narrowband formant peaks per word + speaker offset & low noise.
    f1 = 2.0 + float((word_idx * 4) % 76)
    f2 = 2.0 + float((word_idx * 11 + 19) % 76)
    f3 = 2.0 + float((word_idx * 17 + 41) % 76)
    spk_offset = ((spk_idx % 5) - 2.0) * 0.12
    for t in range(n_frames):
        vec = [rng.gauss(0.0, 0.04) + spk_offset for _ in range(DEFAULT_MEL_BINS)]
        if not noise_only:
            third = t // 3
            c_main = f1 if third == 0 else (f2 if third == 1 else f3)
            c_sec = f2 if third == 0 else (f3 if third == 1 else f1)
            env = 1.0 if third == 1 else (0.75 if third == 0 else 0.55)
            for b in range(DEFAULT_MEL_BINS):
                d1 = (float(b) - c_main) / 1.5
                d2 = (float(b) - c_sec) / 1.8
                vec[b] += env * ((9.0 * math.exp(-0.5 * d1 * d1)) + (5.0 * math.exp(-0.5 * d2 * d2)))
        frames.append(vec)
    return frames


def _synth_ssl_frames(
    word_idx: int,
    utt_seed: int,
    channel_offset: Sequence[float],
    noise_only: bool,
    dim: int = 32,
) -> List[List[float]]:
    """Generates deterministic SSL-like float frames with a constant channel offset."""
    rng = random.Random(utt_seed)
    n_frames = 6
    frames: List[List[float]] = []
    # Distinct word signature across 3 channels + constant DC offset (sigma=20) + speaker/frame jitter.
    c1 = (word_idx * 3) % dim
    c2 = (word_idx * 7 + 5) % dim
    c3 = (word_idx * 11 + 13) % dim
    for _ in range(n_frames):
        vec = [channel_offset[d] + rng.gauss(0.0, 0.25) for d in range(dim)]
        if not noise_only:
            vec[c1] += 4.5
            vec[c2] += 3.5
            vec[c3] -= 4.0
        frames.append(vec)
    return frames


def run_positive_negative_self_check(cfg: Optional[BenchConfig] = None) -> Dict[str, Any]:
    """Entry 104/105 self-check: positive -> PASS and negative -> KILL on Mel AND SSL paths (with offset)."""
    active_cfg = cfg if cfg is not None else BenchConfig()
    words = DEFAULT_RUSSIAN_20_WORDS[: active_cfg.min_words]
    items: List[UtteranceItem] = []
    pos_mel: Dict[str, List[List[float]]] = {}
    neg_mel: Dict[str, List[List[float]]] = {}
    pos_ssl: Dict[str, List[List[float]]] = {}
    neg_ssl: Dict[str, List[List[float]]] = {}

    offset_rng = random.Random(0x5510FF5E7)
    ssl_dim = 32
    ssl_offset_sigma = 20.0
    ssl_channel_offset = [offset_rng.gauss(0.0, ssl_offset_sigma) for _ in range(ssl_dim)]

    # 2 train speakers (1 utt/word each) + 8 held-out speakers (20 words x 3 repeats = 480 held-out utts >= 400).
    idx = 0
    for spk_i in range(2):
        for w_i, word in enumerate(words):
            uid = f"tr_{spk_i}_{w_i}"
            items.append(UtteranceItem(uid, word, f"spk_tr_{spk_i}", "train", "isolated_word", f"{uid}.wav"))
            pos_mel[uid] = _synth_formant_frames(w_i, spk_i, 1000 + idx, noise_only=False)
            neg_mel[uid] = _synth_formant_frames(w_i, spk_i, 50000 + idx, noise_only=True)
            pos_ssl[uid] = _synth_ssl_frames(w_i, 10000 + idx, ssl_channel_offset, noise_only=False, dim=ssl_dim)
            neg_ssl[uid] = _synth_ssl_frames(w_i, 70000 + idx, ssl_channel_offset, noise_only=True, dim=ssl_dim)
            idx += 1

    for spk_i in range(active_cfg.min_heldout_speakers):
        for rep in range(3):
            for w_i, word in enumerate(words):
                uid = f"ho_{spk_i}_{rep}_{w_i}"
                items.append(
                    UtteranceItem(uid, word, f"spk_ho_{spk_i}", "heldout", "isolated_word", f"{uid}.wav")
                )
                pos_mel[uid] = _synth_formant_frames(w_i, spk_i + 10, 2000 + idx, noise_only=False)
                neg_mel[uid] = _synth_formant_frames(w_i, spk_i + 10, 60000 + idx, noise_only=True)
                pos_ssl[uid] = _synth_ssl_frames(w_i, 20000 + idx, ssl_channel_offset, noise_only=False, dim=ssl_dim)
                neg_ssl[uid] = _synth_ssl_frames(w_i, 80000 + idx, ssl_channel_offset, noise_only=True, dim=ssl_dim)
                idx += 1

    manifest_stats = validate_manifest_contract(items, active_cfg)

    # 1. Mel-improved path
    pos_imp_by_seed: Dict[int, Dict[str, Sequence[Sequence[float]]]] = {}
    neg_imp_by_seed: Dict[int, Dict[str, Sequence[Sequence[float]]]] = {}
    # 2. Mel-baseline path with train-only channel centering
    pos_mel_mean, pos_mel_std = fit_train_channel_stats(items, pos_mel)
    neg_mel_mean, neg_mel_std = fit_train_channel_stats(items, neg_mel)
    pos_base_by_seed: Dict[int, Dict[str, Sequence[Sequence[float]]]] = {}
    neg_base_by_seed: Dict[int, Dict[str, Sequence[Sequence[float]]]] = {}
    # 3. SSL 256/24 SDR path with sigma=20 constant channel offset + train-only centering
    pos_ssl_mean, pos_ssl_std = fit_train_channel_stats(items, pos_ssl)
    neg_ssl_mean, neg_ssl_std = fit_train_channel_stats(items, neg_ssl)
    pos_ssl_by_seed: Dict[int, Dict[str, Sequence[Sequence[float]]]] = {}
    neg_ssl_by_seed: Dict[int, Dict[str, Sequence[Sequence[float]]]] = {}
    proj_cache: Dict[Tuple[int, int], List[List[float]]] = {}

    for seed in active_cfg.seeds:
        enc_imp = BuiltinSdrImprovedEncoder(seed=seed)
        pos_imp_by_seed[seed] = {it.utt_id: enc_imp.encode_mel_frames(pos_mel[it.utt_id]) for it in items}
        neg_imp_by_seed[seed] = {it.utt_id: enc_imp.encode_mel_frames(neg_mel[it.utt_id]) for it in items}

        enc_base_pos = BuiltinSdrMelBaselineEncoder(seed=seed, channel_mean=pos_mel_mean, channel_std=pos_mel_std)
        enc_base_neg = BuiltinSdrMelBaselineEncoder(seed=seed, channel_mean=neg_mel_mean, channel_std=neg_mel_std)
        pos_base_by_seed[seed] = {it.utt_id: enc_base_pos.encode_mel_frames(pos_mel[it.utt_id]) for it in items}
        neg_base_by_seed[seed] = {it.utt_id: enc_base_neg.encode_mel_frames(neg_mel[it.utt_id]) for it in items}

        pos_ssl_by_seed[seed] = {
            it.utt_id: project_frames_to_sdr256(
                pos_ssl[it.utt_id],
                seed=seed,
                k_active=DEFAULT_SDR_K,
                proj_cache=proj_cache,
                channel_mean=pos_ssl_mean,
                channel_std=pos_ssl_std,
            )
            for it in items
        }
        neg_ssl_by_seed[seed] = {
            it.utt_id: project_frames_to_sdr256(
                neg_ssl[it.utt_id],
                seed=seed,
                k_active=DEFAULT_SDR_K,
                proj_cache=proj_cache,
                channel_mean=neg_ssl_mean,
                channel_std=neg_ssl_std,
            )
            for it in items
        }

    pos_res = evaluate_encoder_multiseed("sdr_improved", items, pos_imp_by_seed, active_cfg, manifest_stats)
    neg_res = evaluate_encoder_multiseed("sdr_improved", items, neg_imp_by_seed, active_cfg, manifest_stats)
    pos_base_res = evaluate_encoder_multiseed("sdr_mel_baseline", items, pos_base_by_seed, active_cfg, manifest_stats)
    neg_base_res = evaluate_encoder_multiseed("sdr_mel_baseline", items, neg_base_by_seed, active_cfg, manifest_stats)
    pos_ssl_res = evaluate_encoder_multiseed("distilhubert_sdr256", items, pos_ssl_by_seed, active_cfg, manifest_stats)
    neg_ssl_res = evaluate_encoder_multiseed("distilhubert_sdr256", items, neg_ssl_by_seed, active_cfg, manifest_stats)

    passed = (
        pos_res["verdict"] == "PASS"
        and neg_res["verdict"] == "KILL"
        and pos_base_res["verdict"] == "PASS"
        and neg_base_res["verdict"] == "KILL"
        and pos_ssl_res["verdict"] == "PASS"
        and neg_ssl_res["verdict"] == "KILL"
    )
    return {
        "passed": passed,
        "positive_verdict": pos_res["verdict"],
        "positive_top1_mean": pos_res["top1_accuracy_mean"],
        "positive_jaccard_same_mean": pos_res["jaccard_same_mean"],
        "positive_jaccard_diff_mean": pos_res["jaccard_diff_mean"],
        "positive_sdr_gap_mean": pos_res["sdr_gap_mean"],
        "positive_shuffled_labels_top1_max": pos_res["shuffled_labels_top1_max"],
        "negative_verdict": neg_res["verdict"],
        "negative_top1_mean": neg_res["top1_accuracy_mean"],
        "mel_baseline_positive_verdict": pos_base_res["verdict"],
        "mel_baseline_positive_top1_mean": pos_base_res["top1_accuracy_mean"],
        "mel_baseline_negative_verdict": neg_base_res["verdict"],
        "mel_baseline_negative_top1_mean": neg_base_res["top1_accuracy_mean"],
        "ssl_channel_offset_sigma": ssl_offset_sigma,
        "ssl_positive_verdict": pos_ssl_res["verdict"],
        "ssl_positive_top1_mean": pos_ssl_res["top1_accuracy_mean"],
        "ssl_positive_jaccard_same_mean": pos_ssl_res["jaccard_same_mean"],
        "ssl_positive_jaccard_diff_mean": pos_ssl_res["jaccard_diff_mean"],
        "ssl_positive_sdr_gap_mean": pos_ssl_res["sdr_gap_mean"],
        "ssl_positive_shuffled_labels_top1_max": pos_ssl_res["shuffled_labels_top1_max"],
        "ssl_negative_verdict": neg_ssl_res["verdict"],
        "ssl_negative_top1_mean": neg_ssl_res["top1_accuracy_mean"],
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PR-SPEECH-00c: Experiment C Russian speech hearing benchmark."
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Path to CSV manifest.")
    parser.add_argument(
        "--encoders",
        type=str,
        default=",".join(ENCODER_ORDER),
        help="Comma-separated encoder list.",
    )
    parser.add_argument(
        "--ssl-features-dir",
        type=Path,
        default=None,
        help="Directory with precomputed <ssl_key>.json frame sequences.",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Output JSON report path.")
    parser.add_argument(
        "--dump-predictions",
        type=Path,
        default=None,
        help="Optional path to atomically dump per-utterance heldout predictions JSONL (0644, no symlinks).",
    )
    parser.add_argument("--self-check", action="store_true", help="Run real-path positive/negative self-check.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_check:
        sc = run_positive_negative_self_check()
        print(json.dumps(sc, indent=2, allow_nan=False))
        return 0 if sc["passed"] else 1

    if args.manifest is None or args.output_json is None:
        print("error: --manifest and --output-json are required unless --self-check is used", file=sys.stderr)
        return 2
    encoders = [tok.strip() for tok in args.encoders.split(",") if tok.strip()]
    if not encoders:
        print("error: empty --encoders list", file=sys.stderr)
        return 2
    try:
        cfg = BenchConfig()
        report = run_benchmark(
            manifest_path=args.manifest,
            encoders=encoders,
            cfg=cfg,
            ssl_features_dir=args.ssl_features_dir,
            dump_predictions_path=args.dump_predictions,
        )
    except Exception as exc:  # pylint: disable=broad-except
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(report, indent=2, sort_keys=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError) as exc:
        print(f"error: failed writing {args.output_json}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
