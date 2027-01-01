#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build and verify the Experiment B same-word donor bundle (exp_b_t7_bundle_v2.tar.gz).

Cuts whole words out of a single-speaker Russian corpus by CTC forced alignment and writes a bundle
whose donor unit always comes from another utterance of the SAME normalized word.

Commands:
  build         corpus + alignments (or a CTC model) -> exp_b_t7_bundle_v2.tar.gz, .sha256, build report
  verify        re-check every gate on a finished bundle, trusting none of its counters
  check-report  check whole_ref LSD and CTC accuracy of a speech_00b_vocos_concat_bench.py report

Gates (fail closed):
  - Words are whole tokens. Stress marks ("+" or U+0301 inside a word) are removed BEFORE matching: they are
    not word characters, so a word boundary alone would still split a stressed word in two.
  - A word segment lasts >= 300 ms between its first and last aligned character; a word has takes from
    >= 2 distinct utterances.
  - word_count >= 60, speaker_count == 1, minimal_pair_count >= 10 with both words of a pair present.
  - Source PCM is mono 16-bit or 32-bit float at 24000/48000 Hz. A 44100 Hz corpus needs an explicit
    --allow-44100-downsample and is recorded as such. Rates below 24 kHz and recordings with a spectral
    cliff at 8 kHz (audio upsampled from 16 kHz) are rejected.

Exit codes: 0 pass, 2 bad input or failed build gate, 3 bench report below target.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tarfile
import tempfile
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import unicodedata

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import capture_plan_preflight as preflight  # noqa: E402
import pack_speech_00b_manifest as packer  # noqa: E402
import speech_00b_vocos_concat_bench as bench  # noqa: E402

BUNDLE_NAME = "exp_b_t7_bundle_v2.tar.gz"
BUNDLE_SCHEMA = "exp_b_same_word_bundle_v2"
ALIGNMENT_SCHEMA = "exp_b_ctc_alignment_v1"
BENCH_MANIFEST = "exp_b_bench_manifest.json"
PREFLIGHT_MANIFEST = "exp_b_preflight_manifest.json"
METADATA_CSV = "exp_b_metadata.csv"
SEGMENTS_CSV = "exp_b_segments.csv"
SEGMENT_COLUMNS = (
    "filename", "word_ru", "word_id", "utterance_id", "speaker_id", "duration_ms", "align_score", "peak_abs", "pcm_sha256",
)

MIN_WORD_COUNT = bench.MIN_WORDS
MIN_MINIMAL_PAIRS = 10
MIN_SEGMENT_MS = 300.0
MAX_SEGMENT_MS = 1500.0
MIN_UTTERANCES_PER_WORD = 2
MIN_WORD_LEN, MAX_WORD_LEN = 3, 15
TARGET_WORDS = 90
TARGET_PAIRS = 16
TAKES_PER_WORD = 3
MAX_TAKES_TRIED = 8
ENOUGH_UTTERANCES = 4  # beyond this supply longer words go first: short ones rarely reach 300 ms
MAX_PEAK_ABS = 0.99  # exclusive, same bound as validate_exp_b
MIN_PEAK_ABS = 0.02
MIN_ALIGN_SCORE = -1.0  # mean log-probability per aligned character
CUT_PAD_S = 0.06
HALO = packer.DEFAULT_HALO_FRAMES
SEAM_SEARCH_FRAMES = 2

BUNDLE_RATE_HZ = bench.SAMPLE_RATE_HZ
NATIVE_RATES_HZ = (24000, 48000)
OPT_IN_RATE_HZ = 44100
CTC_RATE_HZ = 16000
SINC_ZEROS, SINC_ROLLOFF, SINC_BETA = 64, 0.9475, 14.77
# A 16 kHz recording upsampled to 24 kHz has no speech above 8 kHz. On RUSLAN the native drop between these bands is
# at most 15 dB, after band-limited upsampling from 16 kHz it is at least 39 dB. Plain linear interpolation leaves
# mirrored images above 8 kHz and is not detected here.
CLIFF_LOW_HZ, CLIFF_HIGH_HZ = (6000.0, 7500.0), (9500.0, 11300.0)
MAX_CLIFF_DROP_DB = 25.0

# Escaped Cyrillic: a..ya, yo.
_LETTER = "\\u0430-\\u044f\\u0451"
_HYPHENS = "\\-\\u2010\\u2011"
WHOLE_WORD_RE = re.compile(
    r"(?<![^\W_])(?<![%s])[%s]{%d,%d}(?![^\W_])(?![%s])" % (_HYPHENS, _LETTER, MIN_WORD_LEN, MAX_WORD_LEN, _HYPHENS),
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[^\W_]+")
_CYRILLIC_TOKEN_RE = re.compile(r"[%s]+" % _LETTER)
_STRESS_RE = re.compile(r"\u0301|\+(?=[%s])" % _LETTER, re.IGNORECASE)
VOWELS = frozenset("\u0430\u0435\u0438\u043e\u0443\u044b\u044d\u044e\u044f")
_TRANSLIT = dict(zip(
    "\u0430\u0431\u0432\u0433\u0434\u0435\u0436\u0437\u0438\u0439\u043a\u043b\u043c\u043d\u043e\u043f"
    "\u0440\u0441\u0442\u0443\u0444\u0445\u0446\u0447\u0448\u0449\u044a\u044b\u044c\u044d\u044e\u044f",
    "a b v g d e zh z i j k l m n o p r s t u f kh c ch sh shch x y q eh yu ya".split(),
))


class BundleError(ValueError):
    """Fail-closed corpus, alignment, or bundle error."""


@dataclass(frozen=True)
class Utterance:
    """One corpus recording; read_pcm returns float64 samples in [-1, 1] and the native sample rate."""

    utt_id: str
    speaker_id: str
    text: str
    read_pcm: Callable[[], Tuple[np.ndarray, int]]


@dataclass(frozen=True)
class WordSpan:
    """One aligned word; char_s holds (start, end) seconds of every character."""

    word: str
    char_s: Tuple[Tuple[float, float], ...]
    score: float


@dataclass(frozen=True)
class Take:
    """One 24 kHz PCM16 recording of a word, cut from one utterance."""

    word: str
    utt_id: str
    speaker_id: str
    pcm: np.ndarray
    char_s: Tuple[Tuple[float, float], ...]
    duration_ms: float
    score: float


@dataclass(frozen=True)
class Seam:
    ref: Take
    donor: Take
    ref_frame: int
    donor_start: int
    donor_end: int


# --- text -------------------------------------------------------------------------------------------------------------


def strip_stress_marks(text: str) -> str:
    """Compose the text and drop stress marks, so a stressed word stays one token."""
    return _STRESS_RE.sub("", unicodedata.normalize("NFC", text))


def normalize_word(word: str) -> str:
    """Word identity used by every gate; the same rule as the benchmark (case folding, yo -> ye)."""
    return bench._normalize_ru_word(strip_stress_marks(word))


def whole_words(text: str) -> List[str]:
    """Normalized whole words of MIN_WORD_LEN..MAX_WORD_LEN letters; no part of a longer or hyphenated word."""
    return [normalize_word(m) for m in WHOLE_WORD_RE.findall(strip_stress_marks(text))]


def alignment_tokens(text: str) -> Optional[List[str]]:
    """Every spoken token in order, or None when the text has a token that is not Cyrillic letters."""
    tokens = [normalize_word(t) for t in _TOKEN_RE.findall(strip_stress_marks(text))]
    if not tokens or any(_CYRILLIC_TOKEN_RE.fullmatch(t) is None for t in tokens):
        return None
    return tokens


def transliterate(word: str) -> str:
    return "".join(_TRANSLIT[ch] for ch in word)


def is_minimal_pair(a: str, b: str) -> bool:
    return len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1


def find_minimal_pairs(words: Dict[str, int], limit: int) -> List[Tuple[str, str]]:
    """Disjoint word pairs that differ in one letter; words maps a word to its number of utterances."""
    buckets: Dict[str, List[str]] = {}
    for w in sorted(words):
        for i in range(len(w)):
            buckets.setdefault(w[:i] + "*" + w[i + 1:], []).append(w)
    pairs = {(a, b) for g in buckets.values() for i, a in enumerate(g) for b in g[i + 1:]}
    ranked = sorted(pairs, key=lambda p: (-min(words[p[0]], words[p[1]], ENOUGH_UTTERANCES), -len(p[0]), p))
    used: set = set()
    out: List[Tuple[str, str]] = []
    for a, b in ranked:
        if len(out) >= limit:
            break
        if a not in used and b not in used:
            used.update((a, b))
            out.append((a, b))
    return out


# --- audio ------------------------------------------------------------------------------------------------------------


def decode_wav_bytes(raw: bytes, label: str) -> Tuple[np.ndarray, int]:
    """Decode a mono PCM16 or float32 RIFF/WAVE file; every other container or codec is rejected."""
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise BundleError(f"{label}: not an uncompressed RIFF/WAVE file")
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(raw) and data is None:
        cid, size = raw[pos:pos + 4], struct.unpack_from("<I", raw, pos + 4)[0]
        body = raw[pos + 8:pos + 8 + size]
        if len(body) != size:
            raise BundleError(f"{label}: truncated WAV chunk {cid!r}")
        if cid == b"fmt ":
            fmt = body
        elif cid == b"data":
            data = body
        pos += 8 + size + (size & 1)
    if fmt is None or len(fmt) < 16 or not data:
        raise BundleError(f"{label}: WAV has no fmt or data chunk")
    tag, channels, rate, _, block, bits = struct.unpack_from("<HHIIHH", fmt)
    if tag == 0xFFFE and len(fmt) >= 26:
        tag = struct.unpack_from("<H", fmt, 24)[0]
    if channels != 1 or (tag, bits) not in ((1, 16), (3, 32)) or block != bits // 8 or len(data) % block:
        raise BundleError(f"{label}: need mono PCM16 or float32, got format={tag} channels={channels} bits={bits}")
    if tag == 1:
        pcm = np.frombuffer(data, dtype="<i2").astype(np.float64) / 32768.0
    else:
        pcm = np.frombuffer(data, dtype="<f4").astype(np.float64)
    if not np.all(np.isfinite(pcm)):
        raise BundleError(f"{label}: non-finite samples")
    return pcm, int(rate)


def check_source_rate(rate: int, allow_44100: bool, label: str) -> None:
    if rate in NATIVE_RATES_HZ or (rate == OPT_IN_RATE_HZ and allow_44100):
        return
    hint = "; 44100 Hz needs --allow-44100-downsample" if rate == OPT_IN_RATE_HZ else ""
    raise BundleError(f"{label}: source rate {rate} Hz is not in {NATIVE_RATES_HZ}{hint}")


def cliff_drop_db(pcm: np.ndarray, rate: int) -> float:
    """Power drop in dB from the band below 8 kHz to the band above it."""
    n = 2048
    if pcm.size < n:
        pcm = np.pad(pcm, (0, n - pcm.size))
    frames = np.lib.stride_tricks.sliding_window_view(pcm, n)[::n // 2] * np.hanning(n)
    power = np.mean(np.abs(np.fft.rfft(frames, axis=1)) ** 2, axis=0)
    hz = np.fft.rfftfreq(n, 1.0 / rate)
    low, high = (float(np.mean(power[(hz >= lo) & (hz < hi)])) for lo, hi in (CLIFF_LOW_HZ, CLIFF_HIGH_HZ))
    return 10.0 * math.log10(max(low, 1e-20) / max(high, 1e-20))


def resample_sinc(pcm: np.ndarray, rate_in: int, rate_out: int, start: int = 0, count: Optional[int] = None) -> np.ndarray:
    """Band-limited downsampling (Kaiser-windowed sinc); start/count select output samples. Never upsamples."""
    if rate_out > rate_in:
        raise BundleError(f"refusing to upsample {rate_in} -> {rate_out} Hz")
    total = pcm.size * rate_out // rate_in
    stop = total if count is None else min(total, start + count)
    if start < 0 or start >= stop:
        raise BundleError("empty resampling range")
    if rate_in == rate_out:
        return pcm[start:stop].copy()
    g = math.gcd(rate_in, rate_out)
    up, down = rate_out // g, rate_in // g
    cutoff = SINC_ROLLOFF * up / down  # relative to the input Nyquist frequency
    half = int(math.ceil(SINC_ZEROS / cutoff))
    offsets = np.arange(-half, half + 1)
    # One filter per output phase: output sample n sits (n * down % up) / up after input sample n * down // up.
    dist = offsets[None, :] - np.arange(up)[:, None] / float(up)
    window = np.i0(SINC_BETA * np.sqrt(np.clip(1.0 - (dist / (half + 1)) ** 2, 0.0, None))) / np.i0(SINC_BETA)
    taps = cutoff * np.sinc(cutoff * dist) * window
    padded = np.pad(pcm, (half, half + 1))
    out = np.empty(stop - start, dtype=np.float64)
    for lo in range(start, stop, 8192):
        idx = np.arange(lo, min(stop, lo + 8192), dtype=np.int64) * down
        rows = padded[(idx // up)[:, None] + half + offsets[None, :]]
        out[lo - start:lo - start + idx.size] = np.einsum("ij,ij->i", rows, taps[idx % up])
    return out


def resampler_id(rate: int) -> str:
    if rate == BUNDLE_RATE_HZ:
        return "none_native_24000"
    g = math.gcd(rate, BUNDLE_RATE_HZ)
    return f"kaiser_windowed_sinc_{BUNDLE_RATE_HZ // g}_{rate // g}"


# --- alignment --------------------------------------------------------------------------------------------------------


def ctc_forced_align(
    log_probs: np.ndarray, tokens: Sequence[str], vocab: Dict[str, int], blank_id: int, delimiter_id: int, duration_s: float,
) -> Optional[List[WordSpan]]:
    """Viterbi alignment of the whole token sequence; None when it cannot fit or has an unknown letter.

    Times and scores are rounded to the precision of the saved alignments, so a rebuild from them gives the same bundle.
    """
    ids: List[int] = []
    for i, word in enumerate(tokens):
        if any(ch not in vocab for ch in word):
            return None
        ids.extend(([delimiter_id] if i else []) + [vocab[ch] for ch in word])
    ext = np.full(2 * len(ids) + 1, blank_id, dtype=np.int64)
    ext[1::2] = ids
    n_frames, n_states = log_probs.shape[0], ext.size
    can_skip = np.zeros(n_states, dtype=bool)
    can_skip[2:] = (ext[2:] != blank_id) & (ext[2:] != ext[:-2])
    score = np.full(n_states, -np.inf)
    score[:2] = log_probs[0, ext[:2]]
    back = np.zeros((n_frames, n_states), dtype=np.int8)
    for t in range(1, n_frames):
        moves = np.full((3, n_states), -np.inf)
        moves[0] = score
        moves[1, 1:] = score[:-1]
        moves[2, can_skip] = score[:-2][can_skip[2:]]
        back[t] = np.argmax(moves, axis=0)
        score = np.max(moves, axis=0) + log_probs[t, ext]
    state = n_states - 1 if score[-1] >= score[-2] else n_states - 2
    if not math.isfinite(float(score[state])):
        return None
    path = np.empty(n_frames, dtype=np.int64)
    for t in range(n_frames - 1, -1, -1):
        path[t] = state
        state -= int(back[t, state])
    step = duration_s / n_frames
    spans: List[WordSpan] = []
    cursor = 0
    for word in tokens:
        chars: List[Tuple[float, float]] = []
        scores: List[float] = []
        for k in range(cursor, cursor + len(word)):
            frames = np.flatnonzero(path == 2 * k + 1)
            chars.append((round(float(frames[0]) * step, 4), round(float(frames[-1] + 1) * step, 4)))
            scores.append(float(np.max(log_probs[frames, ids[k]])))
        spans.append(WordSpan(word, tuple(chars), round(float(np.mean(scores)), 4)))
        cursor += len(word) + 1
    return spans


def make_ctc_aligner(model_id: str) -> Callable[[Utterance, Sequence[str]], Optional[List[WordSpan]]]:
    """Aligner over a wav2vec2 CTC model (local directory or hub id); torch is imported only here."""
    if preflight.FORBIDDEN_ENCODER_RE.search(model_id):
        raise BundleError(f"forbidden alignment model: {model_id}")
    try:
        import torch  # type: ignore[import-not-found]
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor  # type: ignore[import-not-found]
    except ImportError as exc:
        raise BundleError("--ctc-model needs torch and transformers; or pass --alignments") from exc
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = Wav2Vec2Processor.from_pretrained(model_id)
    model = Wav2Vec2ForCTC.from_pretrained(model_id).to(device).eval()
    vocab = {k.lower(): v for k, v in processor.tokenizer.get_vocab().items()}
    blank, delimiter = processor.tokenizer.pad_token_id, vocab.get("|")
    if blank is None or delimiter is None:
        raise BundleError(f"{model_id}: vocabulary has no blank or word delimiter")

    def _align(utt: Utterance, tokens: Sequence[str]) -> Optional[List[WordSpan]]:
        pcm, rate = utt.read_pcm()
        audio = resample_sinc(pcm, rate, CTC_RATE_HZ).astype(np.float32)
        inputs = processor(audio, sampling_rate=CTC_RATE_HZ, return_tensors="pt").input_values.to(device)
        with torch.no_grad():
            logits = model(inputs).logits[0].float().cpu().numpy()
        return ctc_forced_align(bench.ctc_log_softmax(logits), tokens, vocab, int(blank), int(delimiter), pcm.size / float(rate))

    return _align


def dump_alignments(aligner_id: str, records: Dict[str, Optional[List[WordSpan]]]) -> str:
    lines = [json.dumps({"schema": ALIGNMENT_SCHEMA, "aligner_id": aligner_id}, sort_keys=True)]
    for utt_id in sorted(records):
        spans = records[utt_id]
        words = None if spans is None else [
            {"word": s.word, "char_s": [list(c) for c in s.char_s], "score": s.score} for s in spans
        ]
        lines.append(json.dumps({"utt_id": utt_id, "words": words}, sort_keys=True))
    return "\n".join(lines) + "\n"


def load_alignments(path: Path) -> Tuple[str, Dict[str, Optional[List[WordSpan]]]]:
    """Read a saved alignment JSONL; a null entry is an utterance the aligner could not align."""
    try:
        rows = [
            json.loads(line, parse_constant=preflight._reject_const, object_pairs_hook=preflight._reject_dup_keys)
            for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        if not rows or rows[0].get("schema") != ALIGNMENT_SCHEMA or not preflight._non_empty_str(rows[0].get("aligner_id")):
            raise BundleError(f"{path}: first line must be a {ALIGNMENT_SCHEMA} header")
        out: Dict[str, Optional[List[WordSpan]]] = {}
        for row in rows[1:]:
            if row["utt_id"] in out:
                raise BundleError(f"{path}: duplicate utt_id {row['utt_id']!r}")
            out[row["utt_id"]] = None if row["words"] is None else [
                WordSpan(w["word"], tuple((float(a), float(b)) for a, b in w["char_s"]), float(w["score"])) for w in row["words"]
            ]
    except (KeyError, TypeError, AttributeError) as exc:
        raise BundleError(f"{path}: malformed alignment record: {exc!r}") from exc
    return rows[0]["aligner_id"], out


def check_spans(utt_id: str, spans: Sequence[WordSpan], tokens: Sequence[str]) -> None:
    """The alignment must describe exactly this transcript with ordered character times."""
    if [s.word for s in spans] != list(tokens):
        raise BundleError(f"{utt_id}: alignment words do not match the transcript")
    last = 0.0
    for s in spans:
        if len(s.char_s) != len(s.word) or not math.isfinite(s.score):
            raise BundleError(f"{utt_id}: malformed alignment of a {len(s.word)}-letter word")
        for a, b in s.char_s:
            if not (math.isfinite(b) and last - 1e-3 <= a < b):
                raise BundleError(f"{utt_id}: character times are not increasing")
            last = b


# --- corpus -----------------------------------------------------------------------------------------------------------


def load_corpus_csv(csv_path: Path, wav_root: Path) -> List[Utterance]:
    """Corpus CSV with utt_id, speaker_id, wav_path, text; WAV paths stay inside wav_root."""
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    out: List[Utterance] = []
    for i, row in enumerate(rows, start=2):
        v = {k: (row.get(k) or "").strip() for k in ("utt_id", "speaker_id", "wav_path", "text")}
        empty = [k for k in v if not v[k]]
        if empty:
            raise BundleError(f"{csv_path} row {i}: empty {empty}")
        wav = packer._ensure_no_symlink_inside(wav_root, wav_root / v["wav_path"])
        out.append(Utterance(
            v["utt_id"], v["speaker_id"], v["text"], lambda p=wav, n=v["utt_id"]: decode_wav_bytes(p.read_bytes(), n),
        ))
    return out


def load_parquet(paths: Sequence[Path], speaker_id: str) -> List[Utterance]:
    """Hugging Face audio shards (audio.bytes + normalized_text or transcript); a speaker column wins over speaker_id."""
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError as exc:
        raise BundleError("--parquet needs pyarrow; or pass --corpus-csv") from exc
    out: List[Utterance] = []
    cache: Dict[str, Any] = {}

    def _read(path: Path, group: int, row: int, utt_id: str) -> Tuple[np.ndarray, int]:
        if cache.get("key") != (path, group):
            cache["audio"] = pq.ParquetFile(str(path)).read_row_group(group, columns=["audio"])["audio"]
            cache["key"] = (path, group)
        blob = cache["audio"][row].as_py()
        if not isinstance(blob, dict) or not blob.get("bytes"):
            raise BundleError(f"{utt_id}: no embedded audio bytes")
        return decode_wav_bytes(blob["bytes"], utt_id)

    for path in paths:
        pf = pq.ParquetFile(str(path))
        names = set(pf.schema_arrow.names)
        text_col = next((c for c in ("normalized_text", "transcript") if c in names), None)
        spk_col = next((c for c in ("speaker_id", "speaker") if c in names), None)
        if "audio" not in names or text_col is None:
            raise BundleError(f"{path}: need columns audio and normalized_text or transcript")
        if spk_col is None and not speaker_id:
            raise BundleError(f"{path}: no speaker column; name the speaker with --speaker-id")
        for group in range(pf.num_row_groups):
            table = pf.read_row_group(group, columns=[text_col] + ([spk_col] if spk_col else []))
            texts = table[text_col].to_pylist()
            speakers = [str(s) for s in table[spk_col].to_pylist()] if spk_col else [speaker_id] * len(texts)
            for row, (text, spk) in enumerate(zip(texts, speakers)):
                uid = f"{path.stem}_{group:03d}_{row:05d}"
                out.append(Utterance(uid, spk, text or "", lambda a=path, g=group, r=row, u=uid: _read(a, g, r, u)))
    return out


def check_corpus(utts: Sequence[Utterance]) -> None:
    ids = {u.utt_id for u in utts}
    if not utts or len(ids) != len(utts):
        raise BundleError(f"corpus is empty or has duplicate utt_id ({len(utts)} rows, {len(ids)} ids)")
    speakers = sorted({u.speaker_id for u in utts})
    if len(speakers) != 1:
        raise BundleError(f"speaker_count must be 1, got {len(speakers)}: {speakers[:5]}")


# --- takes and seams --------------------------------------------------------------------------------------------------


def cut_take(utt: Utterance, pcm: np.ndarray, rate: int, spans: Sequence[WordSpan], pos: int) -> Tuple[Optional[Take], str]:
    """Cut one aligned word at 24 kHz; returns (take, "") or (None, rejection reason)."""
    span = spans[pos]
    start, end = span.char_s[0][0], span.char_s[-1][1]
    duration_ms = (end - start) * 1000.0
    if duration_ms < MIN_SEGMENT_MS - 1e-6:
        return None, "shorter_than_300ms"
    if duration_ms > MAX_SEGMENT_MS:
        return None, "too_long"
    if span.score < MIN_ALIGN_SCORE:
        return None, "low_alignment_score"
    # The pad never reaches past the middle of the gap to a neighbour word.
    prev_end = spans[pos - 1].char_s[-1][1] if pos > 0 else 0.0
    next_start = spans[pos + 1].char_s[0][0] if pos + 1 < len(spans) else pcm.size / float(rate)
    cut0 = max(start - CUT_PAD_S, 0.5 * (prev_end + start) if pos > 0 else 0.0)
    cut1 = min(end + CUT_PAD_S, 0.5 * (end + next_start) if pos + 1 < len(spans) else next_start)
    first = int(round(cut0 * BUNDLE_RATE_HZ))
    seg = resample_sinc(pcm, rate, BUNDLE_RATE_HZ, first, int(round(cut1 * BUNDLE_RATE_HZ)) - first)
    peak = float(np.max(np.abs(seg)))
    if not MIN_PEAK_ABS <= peak < MAX_PEAK_ABS:
        return None, "peak_out_of_range"
    offset = first / float(BUNDLE_RATE_HZ)
    chars = tuple((a - offset, b - offset) for a, b in span.char_s)
    pcm16 = np.round(seg * 32768.0).astype("<i2")
    return Take(span.word, utt.utt_id, utt.speaker_id, pcm16, chars, duration_ms, span.score), ""


def _frame(seconds: float) -> int:
    return int(round(seconds * BUNDLE_RATE_HZ / bench.HOP_LENGTH))


def _vowel_centres(take: Take) -> Dict[int, int]:
    """Frame in the middle of every vowel: from its onset to the onset of the next character."""
    out: Dict[int, int] = {}
    for k, ch in enumerate(take.word):
        if ch in VOWELS:
            end = take.char_s[k + 1][0] if k + 1 < len(take.word) else take.char_s[k][1]
            out[k] = _frame(0.5 * (take.char_s[k][0] + end))
    return out


def choose_seam(takes: Sequence[Take]) -> Optional[Seam]:
    """Cheapest join inside the same vowel of two utterances, with HALO frames kept on both sides.

    The donor part is as long as the part it replaces when the donor has enough frames, so the word keeps its duration.
    """
    mels = [bench.compute_mel100(t.pcm.astype(np.float64) / 32768.0) for t in takes]
    centres = [_vowel_centres(t) for t in takes]
    best: Optional[Tuple[Tuple[bool, float, int, int, int, int], Seam]] = None
    shifts = range(-SEAM_SEARCH_FRAMES, SEAM_SEARCH_FRAMES + 1)
    for i, ref in enumerate(takes):
        scale = max(float(np.median(np.linalg.norm(np.diff(mels[i], axis=0), axis=1))), 1e-9)
        for j, donor in enumerate(takes):
            if donor.utt_id == ref.utt_id:
                continue
            n_ref, n_don = mels[i].shape[0], mels[j].shape[0]
            for k in centres[i]:
                for a in (centres[i][k] + d for d in shifts):
                    for b in (centres[j][k] + d for d in shifts):
                        if not (HALO <= a <= n_ref - HALO and HALO <= b <= n_don - HALO):
                            continue
                        end = min(n_don, b + n_ref - a)
                        jump = float(np.linalg.norm(mels[j][b] - mels[i][a - 1])) / scale
                        cost = jump + 0.25 * abs((n_don - b) - (n_ref - a))
                        key = (end - b != n_ref - a, cost, i, j, a, b)
                        if best is None or key < best[0]:
                            best = (key, Seam(ref, donor, a, b, end))
    return best[1] if best is not None else None


def assert_same_word_donors(words: Sequence[Dict[str, Any]], segments: Dict[str, Dict[str, str]]) -> None:
    """Fatal unless every unit is the word itself and every donor unit comes from another utterance of it."""
    for w in words:
        target = normalize_word(w["word_ru"])
        ref = segments.get(w["ref_wav"])
        if not target or ref is None or normalize_word(ref["word_ru"]) != target:
            raise BundleError(f"word '{w['word_id']}': reference recording is not this word")
        donors = 0
        for i, unit in enumerate(w["units"]):
            seg = segments.get(unit["source_wav"])
            if seg is None:
                raise BundleError(f"word '{w['word_id']}' units[{i}]: unknown source {unit['source_wav']!r}")
            if normalize_word(seg["word_ru"]) != target:
                raise BundleError(f"word '{w['word_id']}' units[{i}]: cross-word donor splicing is forbidden")
            if unit["source_wav"] == w["ref_wav"]:
                continue
            if seg["utterance_id"] == ref["utterance_id"] or seg["pcm_sha256"] == ref["pcm_sha256"]:
                raise BundleError(f"word '{w['word_id']}' units[{i}]: donor is the reference utterance itself")
            donors += 1
        if donors == 0:
            raise BundleError(f"word '{w['word_id']}' has no donor unit")


def assert_corpus_gates(
    segments: Iterable[Dict[str, str]], words: Sequence[str], pairs: Sequence[Sequence[str]],
) -> None:
    """Word, speaker, utterance, duration, and minimal-pair gates, recomputed from the segments."""
    utts: Dict[str, set] = {}
    speakers = set()
    for s in segments:
        if float(s["duration_ms"]) < MIN_SEGMENT_MS - 1e-6:
            raise BundleError(f"{s['filename']}: segment is shorter than {MIN_SEGMENT_MS:.0f} ms")
        utts.setdefault(normalize_word(s["word_ru"]), set()).add(s["utterance_id"])
        speakers.add(s["speaker_id"])
    few = sorted(transliterate(w) for w, u in utts.items() if len(u) < MIN_UTTERANCES_PER_WORD)
    if few:
        raise BundleError(f"words with fewer than {MIN_UTTERANCES_PER_WORD} distinct utterances: {few[:5]}")
    if len(speakers) != 1:
        raise BundleError(f"speaker_count must be 1, got {len(speakers)}")
    if len(set(words)) != len(words) or set(words) != set(utts):
        raise BundleError("manifest words do not match the recorded words")
    if len(words) < MIN_WORD_COUNT:
        raise BundleError(f"word_count {len(words)} < required {MIN_WORD_COUNT}")
    members = [w for p in pairs for w in p]
    if any(len(p) != 2 or not is_minimal_pair(p[0], p[1]) for p in pairs) or not set(members) <= set(words):
        raise BundleError("a minimal pair is broken: both words must be present and differ in one letter")
    if len(set(members)) != len(members):
        raise BundleError("a word is counted in two minimal pairs")
    if len(pairs) < MIN_MINIMAL_PAIRS:
        raise BundleError(f"minimal_pair_count {len(pairs)} < required {MIN_MINIMAL_PAIRS}")


# --- bundle -----------------------------------------------------------------------------------------------------------


def select_seams(
    utts: Sequence[Utterance], align: Callable[[Utterance, Sequence[str]], Optional[List[WordSpan]]], allow_44100: bool,
) -> Tuple[List[Seam], List[Tuple[str, str]], Dict[str, int], int]:
    """Pick words (minimal pairs first), cut their takes, and choose one seam per word."""
    tokens = {u.utt_id: alignment_tokens(u.text) for u in utts}
    where: Dict[str, List[Utterance]] = {}
    for u in utts:
        toks = tokens[u.utt_id]
        if toks is not None:
            for w in sorted(set(whole_words(u.text)) & set(toks)):
                if VOWELS & set(w):
                    where.setdefault(w, []).append(u)
    counts = {w: len(v) for w, v in where.items() if len(v) >= MIN_UTTERANCES_PER_WORD}
    pairs = find_minimal_pairs(counts, 4 * TARGET_PAIRS)
    by_supply = sorted(counts, key=lambda w: (-min(counts[w], ENOUGH_UTTERANCES), -len(w), w))

    rejects: Dict[str, int] = {}
    rates: set = set()
    audio_ok: set = set()

    def _takes(word: str) -> List[Take]:
        takes: List[Take] = []
        for u in where[word][:MAX_TAKES_TRIED]:
            if len(takes) >= TAKES_PER_WORD:
                break
            toks = tokens[u.utt_id]
            pcm, rate = u.read_pcm()
            check_source_rate(rate, allow_44100, u.utt_id)
            rates.add(rate)
            if len(rates) > 1:
                raise BundleError(f"corpus mixes sample rates {sorted(rates)}")
            if u.utt_id not in audio_ok:
                drop = cliff_drop_db(pcm, rate)
                if drop > MAX_CLIFF_DROP_DB:
                    raise BundleError(f"{u.utt_id}: {drop:.1f} dB drop at 8 kHz, looks upsampled from 16 kHz")
                audio_ok.add(u.utt_id)
            spans = align(u, toks)
            if spans is None:
                rejects["not_alignable"] = rejects.get("not_alignable", 0) + 1
                continue
            check_spans(u.utt_id, spans, toks)
            take, reason = cut_take(u, pcm, rate, spans, toks.index(word))
            if take is None:
                rejects[reason] = rejects.get(reason, 0) + 1
            elif not any(np.array_equal(take.pcm, t.pcm) for t in takes):
                takes.append(take)
        return takes

    tried: Dict[str, Optional[Seam]] = {}

    def _seam(word: str) -> Optional[Seam]:
        if word not in tried:
            takes = _takes(word)
            tried[word] = choose_seam(takes) if len(takes) >= MIN_UTTERANCES_PER_WORD else None
            if tried[word] is None:
                rejects["word_without_two_takes_or_seam"] = rejects.get("word_without_two_takes_or_seam", 0) + 1
        return tried[word]

    seams: Dict[str, Seam] = {}
    kept: List[Tuple[str, str]] = []
    for a, b in pairs:
        if len(kept) >= TARGET_PAIRS:
            break
        first = _seam(a)
        second = _seam(b) if first is not None else None
        if first is not None and second is not None:
            seams[a], seams[b] = first, second
            kept.append((a, b))
    for w in by_supply:
        if len(seams) >= TARGET_WORDS:
            break
        seam = _seam(w) if w not in seams else None
        if seam is not None:
            seams[w] = seam
    if not rates:
        raise BundleError("no word occurs in two or more utterances")
    return [seams[w] for w in sorted(seams)], kept, rejects, rates.pop()


def _json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")


def _csv_bytes(columns: Sequence[str], rows: Sequence[Dict[str, Any]]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(columns), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def write_stage(
    stage: Path, seams: Sequence[Seam], pairs: Sequence[Tuple[str, str]], rate: int,
    license_spdx: str, dataset_source: str, aligner_id: str,
) -> None:
    """Write WAVs, CSVs, and both manifests into an empty directory."""
    pair_of = {w: f"pair_{i:02d}" for i, p in enumerate(pairs, start=1) for w in p}
    segments: List[Dict[str, Any]] = []
    words: List[Dict[str, Any]] = []
    metadata: List[Dict[str, str]] = []
    for n, seam in enumerate(seams, start=1):
        word = seam.ref.word
        word_id = f"w{n:03d}_{transliterate(word)}"
        names = []
        for role, take in (("ref", seam.ref), ("donor", seam.donor)):
            name = f"wavs/{word_id}_{role}.wav"
            packer._write_pcm16_wav_atomic(stage / name, take.pcm)
            names.append(name)
            segments.append({
                "filename": name, "word_ru": word, "word_id": word_id, "utterance_id": take.utt_id, "speaker_id": take.speaker_id,
                "duration_ms": f"{take.duration_ms:.1f}", "align_score": f"{take.score:.4f}",
                "peak_abs": f"{float(np.max(np.abs(take.pcm.astype(np.int32)))) / 32768.0:.6f}",
                "pcm_sha256": hashlib.sha256(take.pcm.tobytes()).hexdigest(),
            })
        words.append({
            "word_id": word_id, "word_ru": word, "ref_wav": names[0],
            "units": [
                {"source_wav": names[0], "start_frame": 0, "end_frame": seam.ref_frame},
                {"source_wav": names[1], "start_frame": seam.donor_start, "end_frame": seam.donor_end},
            ],
        })
        metadata.append({"filename": names[0], "word_id": word, "minimal_pair_id": pair_of.get(word, "")})
    manifest: Dict[str, Any] = {
        "experiment": "exp_b", "bundle_schema": BUNDLE_SCHEMA, "dataset_source": dataset_source, "license_spdx": license_spdx,
        "non_commercial_only": "-NC" in license_spdx.upper(), "aligner_id": aligner_id,
        "speaker_count": len({s["speaker_id"] for s in segments}), "word_count": len(words), "minimal_pair_count": len(pairs),
        "utterance_count": len({s["utterance_id"] for s in segments}), "take_count": len(segments),
        "min_segment_ms": MIN_SEGMENT_MS, "min_utterances_per_word": MIN_UTTERANCES_PER_WORD,
        "sample_rate_hz": BUNDLE_RATE_HZ, "source_sample_rate_hz": rate, "resampler_id": resampler_id(rate),
        "lossy_codec": False, "agc_enabled": False, "active_mask_policy": "vad_energy_minus35dbfs", "phase_align_enabled": True,
        "xfade_frames": [0, 1, 2], "max_peak_abs": max((float(s["peak_abs"]) for s in segments), default=0.0),
    }
    manifest["manifest_sha256"] = preflight.compute_canonical_manifest_sha256(manifest)
    (stage / BENCH_MANIFEST).write_bytes(_json_bytes({
        "schema": BUNDLE_SCHEMA, "donor_policy": "same_word_other_utterance", "minimal_pairs": [list(p) for p in pairs], "words": words,
    }))
    (stage / PREFLIGHT_MANIFEST).write_bytes(_json_bytes(manifest))
    (stage / METADATA_CSV).write_bytes(_csv_bytes(("filename", "word_id", "minimal_pair_id"), metadata))
    (stage / SEGMENTS_CSV).write_bytes(_csv_bytes(SEGMENT_COLUMNS, segments))


def verify_stage(stage: Path) -> Dict[str, Any]:
    """Re-check all gates on an unpacked bundle from its WAVs and segment table."""
    try:
        doc = bench._VLB1.load_strict_json(stage / BENCH_MANIFEST)
        manifest = bench._VLB1.load_strict_json(stage / PREFLIGHT_MANIFEST)
        with (stage / SEGMENTS_CSV).open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        segments = {r["filename"]: r for r in rows}
        if len(segments) != len(rows):
            raise BundleError("duplicate filename in the segment table")
        peak = 0.0
        for name, seg in segments.items():
            raw, pcm = packer._read_pcm16_24k_mono(packer._ensure_no_symlink_inside(stage, stage / name), Path(name))
            if hashlib.sha256(raw).hexdigest() != seg["pcm_sha256"]:
                raise BundleError(f"{name}: PCM does not match its recorded SHA-256")
            if pcm.size * 1000.0 / BUNDLE_RATE_HZ < float(seg["duration_ms"]) - 1.0:
                raise BundleError(f"{name}: WAV is shorter than its recorded word duration")
            peak = max(peak, float(np.max(np.abs(pcm))))
        on_disk = {p.relative_to(stage).as_posix() for p in stage.rglob("*.wav")}
        if on_disk != set(segments):
            raise BundleError("WAV files and the segment table differ")
        words, pairs = doc["words"], doc["minimal_pairs"]
        assert_same_word_donors(words, segments)
        assert_corpus_gates(rows, [normalize_word(w["word_ru"]) for w in words], pairs)
        bench.require_distinct_measurements(bench.parse_manifest(stage / BENCH_MANIFEST, min_words=MIN_WORD_COUNT))
        measured = {
            "word_count": len(words), "minimal_pair_count": len(pairs), "speaker_count": len({r["speaker_id"] for r in rows}),
            "take_count": len(rows), "utterance_count": len({r["utterance_id"] for r in rows}),
        }
        wrong = [k for k, v in measured.items() if manifest.get(k) != v]
        if wrong or abs(float(manifest["max_peak_abs"]) - peak) > 1e-5:
            raise BundleError(f"preflight manifest does not match the recordings: {wrong or ['max_peak_abs']}")
        if manifest.get("source_sample_rate_hz") not in NATIVE_RATES_HZ + (OPT_IN_RATE_HZ,):
            raise BundleError(f"source_sample_rate_hz {manifest.get('source_sample_rate_hz')!r} is not allowed")
        rc, report = preflight.run_preflight("exp_b", stage / PREFLIGHT_MANIFEST, None, False, False)
    except (KeyError, TypeError, AttributeError) as exc:
        raise BundleError(f"malformed bundle: {exc!r}") from exc
    if rc != preflight.EXIT_OK:
        raise BundleError(f"capture_plan_preflight rejected the manifest: {[e['code'] for e in report['errors']]}")
    return dict(
        measured, status="PASS", source_sample_rate_hz=manifest["source_sample_rate_hz"], resampler_id=manifest["resampler_id"],
        license_spdx=manifest["license_spdx"], max_peak_abs=manifest["max_peak_abs"],
        min_duration_ms=min(float(r["duration_ms"]) for r in rows),
        bench_manifest_sha256=hashlib.sha256((stage / BENCH_MANIFEST).read_bytes()).hexdigest(),
    )


def pack_stage(stage: Path) -> bytes:
    """Deterministic tar.gz: sorted names, zero times and owners."""
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", fileobj=buf, mode="wb", mtime=0) as gz, tarfile.open(
        fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT,
    ) as tf:
        for path in sorted(p for p in stage.rglob("*") if p.is_file()):
            info = tarfile.TarInfo(path.relative_to(stage).as_posix())
            data = path.read_bytes()
            info.size, info.mode = len(data), 0o644
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def unpack_bundle(bundle: Path, dest: Path) -> None:
    """Extract regular files only; any other member type or an unsafe name is fatal."""
    try:
        with tarfile.open(str(bundle), "r:gz") as tf:
            for m in tf:
                parts = Path(m.name).parts
                src = tf.extractfile(m) if m.isreg() else None
                if src is None or not parts or Path(m.name).is_absolute() or ".." in parts or (dest / m.name).exists():
                    raise BundleError(f"unsafe or duplicate bundle member: {m.name!r}")
                (dest / m.name).parent.mkdir(parents=True, exist_ok=True)
                (dest / m.name).write_bytes(src.read())
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise BundleError(f"cannot read bundle {bundle}: {exc}") from exc


def verify_bundle(bundle: Path) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(dir=str(bundle.resolve().parent), prefix=".exp_b_verify.") as td:
        unpack_bundle(bundle, Path(td))
        return verify_stage(Path(td))


def _write_atomic(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.tmp.")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, str(path))
    except BaseException:
        os.unlink(tmp)
        raise


def build_bundle(
    utts: Sequence[Utterance],
    align: Callable[[Utterance, Sequence[str]], Optional[List[WordSpan]]],
    out_dir: Path,
    *,
    license_spdx: str,
    dataset_source: str,
    aligner_id: str,
    allow_44100: bool = False,
) -> Dict[str, Any]:
    """Build, verify, and atomically publish the bundle; nothing is published when a gate fails."""
    if not license_spdx.strip() or not dataset_source.strip():
        raise BundleError("license_spdx and dataset_source are required")
    check_corpus(utts)
    out_dir.mkdir(parents=True, exist_ok=True)
    seams, pairs, rejects, rate = select_seams(utts, align, allow_44100)
    with tempfile.TemporaryDirectory(dir=str(out_dir), prefix=".exp_b_stage.") as td:
        stage = Path(td)
        write_stage(stage, seams, pairs, rate, license_spdx.strip(), dataset_source.strip(), aligner_id)
        try:
            report = verify_stage(stage)
        except BundleError as exc:
            raise BundleError(f"{exc} (rejected takes: {rejects})") from exc
        data = pack_stage(stage)
    digest = hashlib.sha256(data).hexdigest()
    _write_atomic(out_dir / BUNDLE_NAME, data)
    _write_atomic(out_dir / f"{BUNDLE_NAME}.sha256", f"{digest}  {BUNDLE_NAME}\n".encode("ascii"))
    return dict(report, bundle=str(out_dir / BUNDLE_NAME), bundle_sha256=digest, rejected_takes=rejects)


def check_bench_report(bundle: Path, report_path: Path) -> Dict[str, Any]:
    """Target check of a bench report that was produced from exactly this bundle."""
    verified = verify_bundle(bundle)
    report = bench._VLB1.load_strict_json(report_path)
    try:
        if report["manifest_sha256"] != verified["bench_manifest_sha256"]:
            raise BundleError("the bench report was made from another manifest")
        lsd = report["modes"]["whole_ref"]["lsd_db_median"]
        models = (report["ctc_forced_choice"] or {"models": []})["models"]
        accuracy = {m["model_id"]: m["whole_ref_accuracy"] for m in models}
    except (KeyError, TypeError) as exc:
        raise BundleError(f"malformed bench report: {exc!r}") from exc
    if not accuracy:
        raise BundleError("the bench report has no CTC forced-choice result; whole_ref accuracy is unknown")
    if not all(preflight._is_num(v) for v in [lsd, *accuracy.values()]):
        raise BundleError("the bench report has a non-numeric whole_ref metric")
    lsd_ok = lsd <= bench.PASS_WHOLE_REF_LSD_DB_MAX
    ctc_ok = min(accuracy.values()) >= bench.MIN_ASR_MEASURER_WHOLE_REF_INTELLIGIBILITY
    return {
        "status": "PASS" if lsd_ok and ctc_ok else "BELOW_TARGET",
        "whole_ref_lsd_db": lsd, "whole_ref_lsd_db_max": bench.PASS_WHOLE_REF_LSD_DB_MAX, "whole_ref_lsd_ok": lsd_ok,
        "whole_ref_ctc_accuracy": accuracy, "whole_ref_ctc_accuracy_min": bench.MIN_ASR_MEASURER_WHOLE_REF_INTELLIGIBILITY,
        "whole_ref_ctc_ok": ctc_ok, "bench_manifest_sha256": verified["bench_manifest_sha256"],
    }


def _run_build(args: argparse.Namespace) -> Dict[str, Any]:
    if args.parquet:
        utts = load_parquet(args.parquet, args.speaker_id)
    else:
        utts = load_corpus_csv(args.corpus_csv, args.wav_root or args.corpus_csv.resolve().parent)
    known: Dict[str, Optional[List[WordSpan]]] = {}
    if args.alignments is not None:
        aligner_id, known = load_alignments(args.alignments)

        def _align(utt: Utterance, tokens: Sequence[str]) -> Optional[List[WordSpan]]:
            if utt.utt_id not in known:
                raise BundleError(f"{utt.utt_id}: missing from {args.alignments}")
            return known[utt.utt_id]
    else:
        aligner_id, model = args.ctc_model, make_ctc_aligner(args.ctc_model)

        def _align(utt: Utterance, tokens: Sequence[str]) -> Optional[List[WordSpan]]:
            if utt.utt_id not in known:
                known[utt.utt_id] = model(utt, tokens)
                if len(known) % 50 == 0:
                    sys.stderr.write(f"aligned {len(known)} utterances\n")
            return known[utt.utt_id]
    try:
        return build_bundle(
            utts, _align, args.out_dir, license_spdx=args.license_spdx, dataset_source=args.dataset_source,
            aligner_id=aligner_id, allow_44100=args.allow_44100_downsample,
        )
    finally:
        if args.save_alignments is not None:
            _write_atomic(args.save_alignments, dump_alignments(aligner_id, known).encode("utf-8"))


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment B same-word donor bundle (exp_b_t7_bundle_v2)")
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="Build the bundle")
    src = b.add_mutually_exclusive_group(required=True)
    src.add_argument("--parquet", type=Path, nargs="+", help="Local Hugging Face audio shards")
    src.add_argument("--corpus-csv", type=Path, help="CSV with utt_id,speaker_id,wav_path,text")
    b.add_argument("--wav-root", type=Path, default=None, help="Root of wav_path (default: directory of the CSV)")
    b.add_argument("--speaker-id", default="", help="Speaker of a parquet corpus that has no speaker column")
    b.add_argument("--license-spdx", required=True, help="License of the corpus (RUSLAN: CC-BY-NC-SA-4.0)")
    b.add_argument("--dataset-source", required=True, help="Dataset name and revision")
    al = b.add_mutually_exclusive_group(required=True)
    al.add_argument("--ctc-model", help="wav2vec2 CTC model: local directory or hub id")
    al.add_argument("--alignments", type=Path, help="Alignments written earlier by --save-alignments")
    b.add_argument("--save-alignments", type=Path, default=None, help="Write the alignments used by this build")
    b.add_argument("--allow-44100-downsample", action="store_true", help="Accept a native 44100 Hz corpus (recorded in the manifest)")
    b.add_argument("--out-dir", type=Path, required=True)
    v = sub.add_parser("verify", help="Re-check a finished bundle")
    v.add_argument("bundle", type=Path)
    c = sub.add_parser("check-report", help="Check whole_ref targets of a bench report made from the bundle")
    c.add_argument("bundle", type=Path)
    c.add_argument("report", type=Path)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "build":
            result = _run_build(args)
        elif args.command == "verify":
            result = verify_bundle(args.bundle)
        else:
            result = check_bench_report(args.bundle, args.report)
    except (ValueError, OSError, csv.Error) as exc:
        sys.stderr.write(f"build_exp_b_ruslan_bundle: error: {exc}\n")
        return 2
    sys.stdout.write(_json_bytes(result).decode("utf-8"))
    return 0 if result["status"] == "PASS" else 3


if __name__ == "__main__":
    raise SystemExit(main())
