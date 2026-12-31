#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Experiment C2 standalone hearing benchmark harness (Record 126-3)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import stat
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

EXHAUSTED_EXP_C_MANIFEST_SHA256 = "c37008e48cc30b16aa5f73c813aac01ffa65aa433f0fe078012cff97402dac53"
DEFAULT_SEEDS: Tuple[int, ...] = (0x43325331, 0x43325332, 0x43325333)
DECISIVE_SDR_GEOMETRIES: Tuple[str, ...] = ("256/24", "3x256/24", "5x256/24", "768/72")
OPTIONAL_FLOAT_GEOMETRY = "float"
ALL_VALID_GEOMETRIES: FrozenSet[str] = frozenset(DECISIVE_SDR_GEOMETRIES + (OPTIONAL_FLOAT_GEOMETRY,))
VALID_SPLITS: Tuple[str, ...] = ("train_fit", "train_cal", "heldout")

DEFAULT_MIN_HELDOUT_SPEAKERS = 24
DEFAULT_MIN_HELDOUT_UTTS = 768
DEFAULT_MIN_WORDS = 20
DEFAULT_PASS_TOP1 = 0.75
DEFAULT_PASS_WORST_SPK = 0.40
DEFAULT_MAX_SHUFFLED_TOP1 = 0.10
DEFAULT_MIN_JACCARD_SAME = 0.50
DEFAULT_MIN_SDR_GAP = 0.40
PRED_SCHEMA_VERSION = 1
REPORT_FILE_MODE = 0o644

_BASE_MOD_CACHE: Optional[Any] = None


def _load_base_module() -> Any:
    global _BASE_MOD_CACHE
    if _BASE_MOD_CACHE is not None:
        return _BASE_MOD_CACHE
    base_path = Path(__file__).resolve().parent / "speech_00c_hearing_bench.py"
    spec = importlib.util.spec_from_file_location("speech_00c_hearing_bench", str(base_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load frozen helper: {base_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _BASE_MOD_CACHE = mod
    return mod


@dataclass(frozen=True)
class C2EncoderSpec:
    name: str
    hf_model_id: str
    layer_idx: int
    license_spdx: str
    commercial_ok: bool
    uses_text_labels: bool
    decisive_allowed: bool
    reference_only: bool = False
    model_rev: str = "pinned"


C2_ENCODER_REGISTRY: Dict[str, C2EncoderSpec] = {
    "distilhubert": C2EncoderSpec("distilhubert", "ntu-spml/distilhubert", 2, "Apache-2.0", True, False, True),
    "hubert_base": C2EncoderSpec("hubert_base", "facebook/hubert-base-ls960", 6, "Apache-2.0", True, False, True),
    "xls_r_300m": C2EncoderSpec("xls_r_300m", "facebook/wav2vec2-xls-r-300m", 12, "Apache-2.0", True, False, False, True),
    "mhubert_147": C2EncoderSpec("mhubert_147", "utter-project/mHuBERT-147", 6, "CC-BY-NC-SA-4.0", False, False, False, True),
}


@dataclass(frozen=True)
class C2UtteranceItem:
    utt_id: str
    word_id: str
    speaker_id: str
    split: str
    wav_path: str
    pcm_sha256: str
    license_spdx: str = ""


@dataclass(frozen=True)
class C2GateConfig:
    min_heldout_speakers: int = DEFAULT_MIN_HELDOUT_SPEAKERS
    min_heldout_utts: int = DEFAULT_MIN_HELDOUT_UTTS
    min_words: int = DEFAULT_MIN_WORDS
    pass_top1: float = DEFAULT_PASS_TOP1
    pass_worst_spk: float = DEFAULT_PASS_WORST_SPK
    max_shuffled_top1: float = DEFAULT_MAX_SHUFFLED_TOP1
    min_jaccard_same: float = DEFAULT_MIN_JACCARD_SAME
    min_sdr_gap: float = DEFAULT_MIN_SDR_GAP


DECISIVE_ALLOWED_LICENSES: FrozenSet[str] = frozenset({"Apache-2.0", "MIT"})
RND_REFERENCE_ALLOWED_LICENSES: FrozenSet[str] = frozenset({"Apache-2.0", "MIT", "CC-BY-NC-SA-4.0"})


def is_disallowed_license(spdx: str, *, allow_rnd_reference: bool = False) -> bool:
    cleaned = spdx.strip()
    if allow_rnd_reference:
        return cleaned not in RND_REFERENCE_ALLOWED_LICENSES
    if cleaned not in DECISIVE_ALLOWED_LICENSES:
        return True
    u = cleaned.upper()
    return ("NC" in u) or ("-SA" in u) or ("SHAREALIKE" in u)


def validate_encoder_spec(spec: C2EncoderSpec, require_decisive: bool = True) -> None:
    if not spec.name or not spec.hf_model_id:
        raise ValueError("encoder requires name and hf_model_id")
    allow_rnd_ref = (not require_decisive) and spec.reference_only and (not spec.decisive_allowed)
    if is_disallowed_license(spec.license_spdx, allow_rnd_reference=allow_rnd_ref):
        raise ValueError(f"disallowed license {spec.license_spdx!r} for {spec.name}")
    if not spec.commercial_ok and not allow_rnd_ref:
        raise ValueError(f"non-commercial encoder forbidden: {spec.name}")
    if spec.uses_text_labels:
        raise ValueError(f"text-trained encoder forbidden: {spec.name}")
    if require_decisive and (not spec.decisive_allowed or spec.reference_only):
        raise ValueError(f"reference-only encoder not allowed in decisive rows: {spec.name}")


def resolve_encoders(names: Sequence[str], allow_reference: bool = False) -> List[C2EncoderSpec]:
    if not names:
        raise ValueError("at least one encoder is required")
    specs: List[C2EncoderSpec] = []
    seen: Set[str] = set()
    for raw in names:
        name = raw.strip()
        if name not in C2_ENCODER_REGISTRY:
            raise ValueError(f"unapproved encoder: {name!r}")
        if name in seen:
            continue
        spec = C2_ENCODER_REGISTRY[name]
        validate_encoder_spec(spec, require_decisive=(not allow_reference or not spec.reference_only))
        seen.add(name)
        specs.append(spec)
    if not any(s.decisive_allowed and not s.reference_only for s in specs):
        raise ValueError("at least one decisive Apache-2.0/MIT encoder is required")
    return specs


def _sha256_regular_file(path: Path) -> str:
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"non-regular file: {path}")
        h = hashlib.sha256()
        while chunk := os.read(fd, 65536):
            h.update(chunk)
        return h.hexdigest()
    finally:
        os.close(fd)


def _atomic_write_no_symlink(target: Path, payload: bytes) -> None:
    if target.is_symlink():
        raise ValueError(f"refusing symlink target: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    fd: Optional[int] = None
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        for i in range(16):
            cand = target.parent / f".{target.name}.tmp.{os.getpid()}.{time.monotonic_ns()}.{i}"
            try:
                fd, tmp_path = os.open(str(cand), flags, REPORT_FILE_MODE), cand
                break
            except FileExistsError:
                continue
        if fd is None or tmp_path is None:
            raise OSError(f"cannot create temp file for {target}")
        view, written = memoryview(payload), 0
        while written < len(payload):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError(f"short write: {tmp_path}")
            written += n
        os.fchmod(fd, REPORT_FILE_MODE)
        os.fsync(fd)
        os.close(fd)
        fd = None
        if target.is_symlink():
            raise ValueError(f"refusing symlink target: {target}")
        os.replace(str(tmp_path), str(target))
        tmp_path = None
        try:
            dfd = os.open(str(target.parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0))
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError:
            pass
    except BaseException:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _is_hex64(val: str) -> bool:
    return len(val) == 64 and all(c in "0123456789abcdefABCDEF" for c in val)


def load_c2_manifest_csv(manifest_path: Path) -> Tuple[List[C2UtteranceItem], str]:
    base = _load_base_module()
    digest = _sha256_regular_file(manifest_path)
    if digest.lower() == EXHAUSTED_EXP_C_MANIFEST_SHA256:
        raise ValueError("exhausted Exp C manifest SHA-256 rejected")
    items: List[C2UtteranceItem] = []
    seen_utts: Set[str] = set()
    req = ("utt_id", "word_id", "speaker_id", "split", "wav_path", "pcm_sha256")
    with open(manifest_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or any(c not in reader.fieldnames for c in req):
            raise ValueError(f"manifest missing columns: {req}")
        for idx, row in enumerate(reader, start=2):
            u, w, s = (row.get("utt_id") or "").strip(), (row.get("word_id") or "").strip(), (row.get("speaker_id") or "").strip()
            sp, wp = (row.get("split") or "").strip(), (row.get("wav_path") or "").strip()
            sha = (row.get("pcm_sha256") or "").strip().lower()
            lic = (row.get("license_spdx") or "").strip()
            if not u or not w or not s or u in seen_utts or sp not in VALID_SPLITS or not _is_hex64(sha):
                raise ValueError(f"invalid manifest row at line {idx}")
            base._validate_relative_wav_path_syntax(wp)
            seen_utts.add(u)
            items.append(C2UtteranceItem(u, w, s, sp, wp, sha, lic))
    if not items:
        raise ValueError("manifest is empty")
    return items, digest


def validate_c2_manifest(items: Sequence[C2UtteranceItem], manifest_sha256: str, cfg: C2GateConfig) -> Dict[str, Any]:
    if manifest_sha256.lower() == EXHAUSTED_EXP_C_MANIFEST_SHA256:
        raise ValueError("exhausted Exp C manifest SHA-256 rejected")
    by_split: Dict[str, List[C2UtteranceItem]] = {s: [] for s in VALID_SPLITS}
    for it in items:
        if it.split not in by_split:
            raise ValueError(f"invalid split {it.split!r}")
        by_split[it.split].append(it)
    if not by_split["train_fit"] or not by_split["heldout"]:
        raise ValueError("train_fit and heldout splits must be non-empty")
    for i, s1 in enumerate(VALID_SPLITS):
        for s2 in VALID_SPLITS[i + 1:]:
            for attr in ("speaker_id", "utt_id", "pcm_sha256"):
                ov = {getattr(x, attr) for x in by_split[s1]} & {getattr(x, attr) for x in by_split[s2]}
                if ov:
                    raise ValueError(f"{attr} overlap {s1}/{s2}: {sorted(ov)[:5]}")
    train_words = {x.word_id for x in by_split["train_fit"]}
    held_words = {x.word_id for x in by_split["heldout"]}
    if held_words - train_words:
        raise ValueError(f"heldout words missing in train_fit: {sorted(held_words - train_words)[:5]}")
    held_spks = {x.speaker_id for x in by_split["heldout"]}
    inc: List[str] = []
    if len(held_spks) < cfg.min_heldout_speakers:
        inc.append(f"heldout_speakers={len(held_spks)}<{cfg.min_heldout_speakers}")
    if len(by_split["heldout"]) < cfg.min_heldout_utts:
        inc.append(f"heldout_utts={len(by_split['heldout'])}<{cfg.min_heldout_utts}")
    if len(held_words) < cfg.min_words:
        inc.append(f"heldout_words={len(held_words)}<{cfg.min_words}")
    return {
        "manifest_sha256": manifest_sha256,
        "train_fit_utts": len(by_split["train_fit"]),
        "train_cal_utts": len(by_split["train_cal"]),
        "heldout_utts": len(by_split["heldout"]),
        "heldout_speakers": len(held_spks),
        "heldout_words": len(held_words),
        "contract_incomplete_reasons": inc,
    }


def _mean_pool(frames: Sequence[Sequence[float]]) -> List[float]:
    if not frames or not frames[0]:
        raise ValueError("empty frames")
    dim = len(frames[0])
    acc = [0.0] * dim
    for fr in frames:
        if len(fr) != dim:
            raise ValueError("inconsistent frame dim")
        for j, v in enumerate(fr):
            if not math.isfinite(v):
                raise ValueError("non-finite frame feature")
            acc[j] += v
    inv = 1.0 / len(frames)
    return [x * inv for x in acc]


def _split_temporal_segments(frames: Sequence[Sequence[float]], num_segments: int) -> List[List[Sequence[float]]]:
    n = len(frames)
    if n == 0:
        raise ValueError("empty frames")
    if num_segments < 1:
        raise ValueError(f"num_segments must be >= 1, got {num_segments}")
    if num_segments == 3:
        if n == 1:
            return [[frames[0]], [frames[0]], [frames[0]]]
        if n == 2:
            return [[frames[0]], [frames[0], frames[1]], [frames[1]]]
    out: List[List[Sequence[float]]] = []
    for seg in range(num_segments):
        start = (seg * n) // num_segments
        end = ((seg + 1) * n) // num_segments
        if end <= start:
            out.append([frames[min(start, n - 1)]])
        else:
            out.append(list(frames[start:end]))
    return out


def _split_temporal_thirds(frames: Sequence[Sequence[float]]) -> List[List[Sequence[float]]]:
    return _split_temporal_segments(frames, 3)


def _project_vec(vec: Sequence[float], mat: Sequence[Sequence[float]]) -> List[float]:
    return [sum(row[j] * vec[j] for j in range(len(vec))) for row in mat]


def encode_utterance_geometry(
    frames: Sequence[Sequence[float]],
    geometry: str,
    proj_cache: Dict[Tuple[int, int, int], List[List[float]]],
    seed: int,
) -> Tuple[List[float], Optional[FrozenSet[int]]]:
    base = _load_base_module()
    if geometry not in ALL_VALID_GEOMETRIES:
        raise ValueError(f"unsupported geometry: {geometry!r}")
    dim = len(frames[0])

    def _mat(out_dim: int, s: int) -> List[List[float]]:
        key = (dim, out_dim, s)
        if key not in proj_cache:
            proj_cache[key] = base._build_projection_matrix(dim, out_dim, s)
        return proj_cache[key]

    if geometry == OPTIONAL_FLOAT_GEOMETRY:
        return base.l2_normalize(base.pool_variable_length_utterance(frames)), None
    if geometry in ("256/24", "768/72"):
        out_dim, k_act = (256, 24) if geometry == "256/24" else (768, 72)
        dense = base._topk_binary_sdr(_project_vec(base.l2_normalize(_mean_pool(frames)), _mat(out_dim, seed)), k_act)
        return base.l2_normalize(dense), frozenset(i for i, v in enumerate(dense) if v > 0.0)
    num_segs = 3 if geometry == "3x256/24" else 5
    active: Set[int] = set()
    dense_multi: List[float] = []
    for idx, seg_frames in enumerate(_split_temporal_segments(frames, num_segs)):
        seg_seed = (seed ^ (0x9E3779B9 * (idx + 1))) & 0xFFFFFFFF
        seg_dense = base._topk_binary_sdr(_project_vec(base.l2_normalize(_mean_pool(seg_frames)), _mat(256, seg_seed)), 24)
        off = idx * 256
        active.update(off + i for i, v in enumerate(seg_dense) if v > 0.0)
        dense_multi.extend(seg_dense)
    return base.l2_normalize(dense_multi), frozenset(active)


def jaccard_index(a: FrozenSet[int], b: FrozenSet[int]) -> float:
    u = len(a | b)
    return 0.0 if u == 0 else len(a & b) / u


def _sdr_jaccard_stats(
    held_active: FrozenSet[int], true_word: str, train_sdrs: Dict[str, List[FrozenSet[int]]]
) -> Tuple[float, float, float]:
    same = [jaccard_index(held_active, r) for r in train_sdrs.get(true_word, [])]
    diff = [jaccard_index(held_active, r) for w, refs in train_sdrs.items() if w != true_word for r in refs]
    js = sum(same) / len(same) if same else 0.0
    jd = sum(diff) / len(diff) if diff else 0.0
    return js, jd, js - jd


def _evaluate_cell(
    enc: C2EncoderSpec,
    geometry: str,
    seed: int,
    shuffled: bool,
    train_items: Sequence[C2UtteranceItem],
    held_items: Sequence[C2UtteranceItem],
    feats: Dict[str, List[List[float]]],
    proj_cache: Dict[Tuple[int, int, int], List[List[float]]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    base = _load_base_module()
    s_train = sorted(train_items, key=lambda x: x.utt_id)
    s_held = sorted(held_items, key=lambda x: x.utt_id)
    labels = [x.word_id for x in s_train]
    if shuffled:
        random.Random((seed ^ 0x5A5A5A5A) & 0xFFFFFFFF).shuffle(labels)
    vecs_w: Dict[str, List[List[float]]] = {}
    sdrs_w: Dict[str, List[FrozenSet[int]]] = {}
    for item, lbl in zip(s_train, labels):
        v, act = encode_utterance_geometry(feats[item.utt_id], geometry, proj_cache, seed)
        vecs_w.setdefault(lbl, []).append(v)
        if act is not None:
            sdrs_w.setdefault(lbl, []).append(act)
    centroids = {
        w: base.l2_normalize([sum(v[j] for v in grp) / len(grp) for j in range(len(grp[0]))])
        for w, grp in sorted(vecs_w.items())
    }
    c_words = sorted(centroids)
    rows: List[Dict[str, Any]] = []
    ok_n, spk_ok, spk_tot = 0, {}, {}
    js_l: List[float] = []
    jd_l: List[float] = []
    gap_l: List[float] = []
    for item in s_held:
        v, act = encode_utterance_geometry(feats[item.utt_id], geometry, proj_cache, seed)
        sc = sorted(((base.dot_product(v, centroids[w]), w) for w in c_words), key=lambda x: (-x[0], x[1]))
        top1, pred = sc[0]
        sec = sc[1][0] if len(sc) > 1 else top1
        t_sc = base.dot_product(v, centroids[item.word_id])
        ok = pred == item.word_id
        ok_n += int(ok)
        spk_tot[item.speaker_id] = spk_tot.get(item.speaker_id, 0) + 1
        spk_ok[item.speaker_id] = spk_ok.get(item.speaker_id, 0) + int(ok)
        if act is not None:
            js, jd, gap = _sdr_jaccard_stats(act, item.word_id, sdrs_w)
            js_l.append(js)
            jd_l.append(jd)
            gap_l.append(gap)
        else:
            js = jd = gap = None
        rows.append({
            "schema_version": PRED_SCHEMA_VERSION, "encoder": enc.name, "hf_model_id": enc.hf_model_id,
            "model_rev": enc.model_rev, "layer_idx": enc.layer_idx, "sdr_geometry": geometry, "seed": seed,
            "shuffled_labels": shuffled, "split": item.split, "utt_id": item.utt_id, "speaker_id": item.speaker_id,
            "true_word_id": item.word_id, "pred_word_id": pred, "correct": ok, "top1_score": round(top1, 6),
            "true_word_score": round(t_sc, 6), "margin": round(top1 - sec, 6),
            "jaccard_same_mean": round(js, 6) if js is not None else None,
            "jaccard_diff_mean": round(jd, 6) if jd is not None else None,
            "sdr_gap": round(gap, 6) if gap is not None else None,
        })
    tot = len(s_held)
    lo, hi = base.wilson_ci95(ok_n, tot)
    worst = min((spk_ok[s] / c for s, c in spk_tot.items()), default=0.0)
    return rows, {
        "encoder": enc.name, "hf_model_id": enc.hf_model_id, "license_spdx": enc.license_spdx,
        "decisive_allowed": enc.decisive_allowed and not enc.reference_only, "sdr_geometry": geometry,
        "seed": seed, "shuffled_labels": shuffled, "n_heldout": tot,
        "overall_top1": round(ok_n / tot if tot else 0.0, 6), "wilson_ci95": [round(lo, 6), round(hi, 6)],
        "worst_speaker_acc": round(worst, 6),
        "jaccard_same_mean": round(sum(js_l) / len(js_l), 6) if js_l else None,
        "jaccard_diff_mean": round(sum(jd_l) / len(jd_l), 6) if jd_l else None,
        "sdr_gap": round(sum(gap_l) / len(gap_l), 6) if gap_l else None,
    }


def verify_predictions_completeness(
    jsonl_path: Path, sha_path: Path, expected_keys: Set[Tuple[str, str, int, bool, str]]
) -> Tuple[bool, Optional[str]]:
    base = _load_base_module()
    try:
        actual_sha = _sha256_regular_file(jsonl_path)
        sha_line = sha_path.read_text(encoding="ascii").strip()
    except (OSError, ValueError) as exc:
        return False, f"artifact read error: {exc}"
    if sha_line != f"{actual_sha}  {jsonl_path.name}":
        return False, f"sha256 mismatch for {jsonl_path.name}"
    seen: Set[Tuple[str, str, int, bool, str]] = set()
    try:
        with open(jsonl_path, "r", encoding="utf-8") as fh:
            for ln, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    return False, f"empty line {ln}"
                obj = json.loads(line, parse_constant=base._reject_json_constant, object_pairs_hook=base._reject_duplicate_json_keys)
                key = (str(obj["encoder"]), str(obj["sdr_geometry"]), int(obj["seed"]), bool(obj["shuffled_labels"]), str(obj["utt_id"]))
                if key in seen:
                    return False, f"duplicate key line {ln}"
                seen.add(key)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return False, f"jsonl parse error: {exc}"
    if seen != expected_keys:
        return False, f"completeness mismatch: missing={len(expected_keys - seen)}, extra={len(seen - expected_keys)}"
    return True, None


def compute_c2_verdict(
    cells: Sequence[Dict[str, Any]], cfg: C2GateConfig, integrity_errors: Sequence[str], completeness_ok: bool
) -> Tuple[str, List[str]]:
    reasons = list(integrity_errors) + ([] if completeness_ok else ["predictions_jsonl_incomplete_or_corrupt"])
    if reasons:
        return "INVALID", reasons
    for c in cells:
        if c["shuffled_labels"] and c["overall_top1"] > cfg.max_shuffled_top1:
            reasons.append(f"shuffled_leakage {c['encoder']}/{c['sdr_geometry']}:{c['overall_top1']:.4f}")
    if reasons:
        return "INVALID", reasons
    decisive = [c for c in cells if (not c["shuffled_labels"]) and c["decisive_allowed"] and c["sdr_geometry"] in DECISIVE_SDR_GEOMETRIES]
    if not decisive:
        return "INVALID", ["no_decisive_cells_evaluated"]
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for c in decisive:
        grouped.setdefault((c["encoder"], c["sdr_geometry"]), []).append(c)
    any_full = any_acc = False
    for grp in grouped.values():
        m_top1 = sum(c["overall_top1"] for c in grp) / len(grp)
        min_w = min(c["worst_speaker_acc"] for c in grp)
        m_js = sum(c["jaccard_same_mean"] for c in grp) / len(grp)
        m_gap = sum(c["sdr_gap"] for c in grp) / len(grp)
        if m_top1 >= cfg.pass_top1 and min_w >= cfg.pass_worst_spk:
            any_acc = True
            if m_js >= cfg.min_jaccard_same and m_gap >= cfg.min_sdr_gap:
                any_full = True
    if any_full:
        return "PASS", []
    if any_acc:
        return "PARTIAL", ["accuracy_passed_but_sdr_jaccard_or_gap_below_threshold"]
    return "KILL", ["no_apache2_decisive_encoder_reached_accuracy_gate"]


def run_c2_benchmark(
    items: Sequence[C2UtteranceItem],
    manifest_sha256: str,
    encoders: Sequence[C2EncoderSpec],
    geometries: Sequence[str],
    seeds: Sequence[int],
    feature_loader: Callable[[C2EncoderSpec, Sequence[C2UtteranceItem]], Dict[str, List[List[float]]]],
    output_dir: Path,
    cfg: C2GateConfig = C2GateConfig(),
) -> Dict[str, Any]:
    if not seeds:
        raise ValueError("at least one seed is required")
    for g in geometries:
        if g not in ALL_VALID_GEOMETRIES:
            raise ValueError(f"unsupported geometry: {g!r}")
    for enc in encoders:
        validate_encoder_spec(enc, require_decisive=(not enc.reference_only))
    m_stats = validate_c2_manifest(items, manifest_sha256, cfg)
    train_items = [x for x in items if x.split == "train_fit"]
    held_items = [x for x in items if x.split == "heldout"]
    all_rows: List[Dict[str, Any]] = []
    summaries: List[Dict[str, Any]] = []
    exp_keys: Set[Tuple[str, str, int, bool, str]] = set()
    for enc in encoders:
        feats = feature_loader(enc, items)
        pcache: Dict[Tuple[int, int, int], List[List[float]]] = {}
        for geom in geometries:
            for seed in seeds:
                for shuf in (False, True):
                    rows, summ = _evaluate_cell(enc, geom, seed, shuf, train_items, held_items, feats, pcache)
                    all_rows.extend(rows)
                    summaries.append(summ)
                    exp_keys.update((enc.name, geom, seed, shuf, it.utt_id) for it in held_items)
    jsonl_p = output_dir / "exp_c2_predictions.jsonl"
    sha_p = output_dir / "exp_c2_predictions.sha256"
    sum_p = output_dir / "exp_c2_summary.json"
    j_bytes = "".join(json.dumps(r, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n" for r in all_rows).encode("utf-8")
    _atomic_write_no_symlink(jsonl_p, j_bytes)
    j_sha = _sha256_regular_file(jsonl_p)
    _atomic_write_no_symlink(sha_p, f"{j_sha}  {jsonl_p.name}\n".encode("ascii"))
    comp_ok, comp_err = verify_predictions_completeness(jsonl_p, sha_p, exp_keys)
    integ = list(m_stats["contract_incomplete_reasons"]) + ([comp_err] if comp_err else [])
    verdict, reasons = compute_c2_verdict(summaries, cfg, integ, comp_ok)
    report: Dict[str, Any] = {
        "schema_version": "exp_c2_hearing_bench_v1", "verdict": verdict, "verdict_reasons": reasons,
        "manifest": m_stats, "encoders": [e.name for e in encoders], "geometries": list(geometries),
        "seeds": list(seeds), "predictions_jsonl": str(jsonl_p), "predictions_sha256": j_sha,
        "predictions_row_count": len(all_rows), "completeness_ok": comp_ok, "cells": summaries,
    }
    _atomic_write_no_symlink(sum_p, (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    return report


def _build_synthetic_self_check_data() -> Tuple[List[C2UtteranceItem], Dict[str, List[List[float]]]]:
    words, dim = [f"w{i:02d}" for i in range(20)], 48
    rp = random.Random(0xC2002026)
    protos = [[[rp.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(5)] for _ in words]
    items: List[C2UtteranceItem] = []
    feats: Dict[str, List[List[float]]] = {}
    for sp, n_spk in (("train_fit", 6), ("train_cal", 2), ("heldout", 24)):
        for si in range(n_spk):
            spk = f"{sp}_spk{si:02d}"
            for wi, w in enumerate(words):
                uid = f"{sp}_{spk}_{w}"
                sha = hashlib.sha256(uid.encode("ascii")).hexdigest()
                items.append(C2UtteranceItem(uid, w, spk, sp, f"audio/{uid}.wav", sha, "Apache-2.0"))
                r = random.Random(int(sha[:8], 16))
                feats[uid] = [[protos[wi][t][d] + r.gauss(0.0, 0.05) for d in range(dim)] for t in range(5)]
    return items, feats


def run_self_check() -> int:
    items, synth = _build_synthetic_self_check_data()
    sha = hashlib.sha256(b"exp_c2_self_check_manifest_v1").hexdigest()
    encs = resolve_encoders(["distilhubert", "hubert_base"])
    cfg = C2GateConfig(min_heldout_speakers=24, min_heldout_utts=480, min_words=20)
    with tempfile.TemporaryDirectory() as tmp:
        rep = run_c2_benchmark(items, sha, encs, DECISIVE_SDR_GEOMETRIES, DEFAULT_SEEDS, lambda _e, _i: synth, Path(tmp) / "c2", cfg)
        if rep["verdict"] != "PASS" or not rep["completeness_ok"]:
            sys.stderr.write(f"speech_00c2_hearing_bench: self-check failed: {rep['verdict']}\n")
            return 1
        print(json.dumps({
            "self_check": "PASS", "verdict": rep["verdict"],
            "predictions_row_count": rep["predictions_row_count"], "predictions_sha256": rep["predictions_sha256"],
        }, sort_keys=True, allow_nan=False))
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment C2 standalone hearing benchmark harness")
    p.add_argument("--self-check", action="store_true")
    p.add_argument("--manifest", default=None)
    p.add_argument("--ssl-features-dir", default=None)
    p.add_argument("--encoders", default="distilhubert,hubert_base")
    p.add_argument("--allow-reference", action="store_true")
    p.add_argument("--include-float", action="store_true")
    p.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    p.add_argument("--output-dir", default=None)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_check:
        return run_self_check()
    if not args.manifest or not args.ssl_features_dir or not args.output_dir:
        sys.stderr.write("speech_00c2_hearing_bench: --manifest, --ssl-features-dir, and --output-dir required\n")
        return 2
    base = _load_base_module()
    try:
        encs = resolve_encoders([x.strip() for x in args.encoders.split(",") if x.strip()], allow_reference=args.allow_reference)
        seeds = [int(x.strip(), 0) for x in args.seeds.split(",") if x.strip()]
        geoms = list(DECISIVE_SDR_GEOMETRIES) + ([OPTIONAL_FLOAT_GEOMETRY] if args.include_float else [])
        items, m_sha = load_c2_manifest_csv(Path(args.manifest))
        froot = Path(args.ssl_features_dir)
        rep = run_c2_benchmark(
            items, m_sha, encs, geoms, seeds,
            lambda e, _i: base.load_precomputed_ssl_features(froot / f"{e.name}.json"),
            Path(args.output_dir),
        )
        print(json.dumps({"verdict": rep["verdict"], "rows": rep["predictions_row_count"]}, allow_nan=False))
        return 0 if rep["verdict"] == "PASS" else 1
    except (ValueError, OSError) as exc:
        sys.stderr.write(f"speech_00c2_hearing_bench: error: {exc}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
