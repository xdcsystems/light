#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Slot-weighted C2 SDR evaluator with train-only permutation null and forced-choice gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import secrets
import stat
import sys
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, TextIO, Tuple

SCHEMA_VERSION = "c2_minpair_null_gate_v1"
ALLOWED_SLOT_COUNTS: Tuple[int, ...] = (1, 3, 5)
SLOT_DIM = 256
WEIGHT_SUM_TOL = 1e-6


class GateValidationError(ValueError):
    """Fail-closed validation or I/O error."""


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _req_float(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise GateValidationError(f"{label}: expected finite number")
    out = float(val)
    if not math.isfinite(out):
        raise GateValidationError(f"{label}: non-finite")
    return out


def _reject_const(tok: str) -> Any:
    raise GateValidationError(f"JSON constant rejected: {tok}")


def _reject_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    obj: Dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise GateValidationError(f"Duplicate JSON key: {k}")
        obj[k] = v
    return obj


def loads_strict_json(text: str, label: str = "input") -> Any:
    try:
        return json.loads(text, parse_constant=_reject_const, object_pairs_hook=_reject_dups)
    except GateValidationError:
        raise
    except Exception as exc:
        raise GateValidationError(f"Invalid JSON ({label}): {exc}") from exc


def read_regular_file_bytes(path: Path, label: str) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise GateValidationError(f"Cannot open {label}: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise GateValidationError(f"{label}: not a regular file")
        chunks: List[bytes] = []
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def assert_output_path_safe(out_path: Path, label: str = "output") -> None:
    try:
        pst = os.lstat(str(out_path.parent))
    except OSError as exc:
        raise GateValidationError(f"{label} parent error: {exc}") from exc
    if stat.S_ISLNK(pst.st_mode) or not stat.S_ISDIR(pst.st_mode):
        raise GateValidationError(f"{label} parent must be a real directory")
    try:
        ost = os.lstat(str(out_path))
    except FileNotFoundError:
        return
    except OSError as exc:
        raise GateValidationError(f"Cannot stat {label}: {exc}") from exc
    if stat.S_ISLNK(ost.st_mode) or not stat.S_ISREG(ost.st_mode):
        raise GateValidationError(f"{label} must not be a symlink or non-regular file")


def atomic_write_json_0644(out_path: Path, payload: Mapping[str, Any], label: str = "output") -> None:
    assert_output_path_safe(out_path, label)
    data = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(str(tmp_path), flags, 0o644)
    moved = False
    try:
        view, pos = memoryview(data), 0
        while pos < len(view):
            n = os.write(fd, view[pos:])
            if n <= 0:
                raise OSError("Short write")
            pos += n
        os.fchmod(fd, 0o644)
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(str(tmp_path), str(out_path))
        moved = True
        dflags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        dfd = os.open(str(out_path.parent), dflags)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        if fd >= 0:
            os.close(fd)
        if not moved:
            try:
                os.unlink(str(tmp_path))
            except OSError:
                pass


def validate_slot_weights(slot_count: int, raw_weights: Optional[Sequence[Any]]) -> Tuple[float, ...]:
    if not _is_strict_int(slot_count) or slot_count not in ALLOWED_SLOT_COUNTS:
        raise GateValidationError(f"slot_count must be in {ALLOWED_SLOT_COUNTS}")
    if raw_weights is None:
        return tuple(1.0 / float(slot_count) for _ in range(slot_count))
    if not isinstance(raw_weights, (list, tuple)) or len(raw_weights) != slot_count:
        raise GateValidationError(f"slot_weights length must equal {slot_count}")
    weights = tuple(_req_float(w, f"slot_weights[{i}]") for i, w in enumerate(raw_weights))
    if any(w <= 0.0 for w in weights):
        raise GateValidationError("slot_weights must be strictly positive")
    if abs(sum(weights) - 1.0) > WEIGHT_SUM_TOL:
        raise GateValidationError("slot_weights must sum to 1.0")
    return weights


def parse_sdr_slots(raw_sdr: Any, slot_count: int, slot_dim: int, label: str) -> Tuple[FrozenSet[int], ...]:
    if not isinstance(raw_sdr, (list, tuple)) or not raw_sdr:
        raise GateValidationError(f"{label}: non-empty list required")
    if isinstance(raw_sdr[0], (list, tuple)):
        if len(raw_sdr) != slot_count:
            raise GateValidationError(f"{label}: expected {slot_count} slots")
        slots: List[FrozenSet[int]] = []
        for s_idx, slot in enumerate(raw_sdr):
            if not isinstance(slot, (list, tuple)) or not slot:
                raise GateValidationError(f"{label}[{s_idx}]: empty slot")
            seen = set()
            for bit in slot:
                if not _is_strict_int(bit) or bit < 0 or bit >= slot_dim or bit in seen:
                    raise GateValidationError(f"{label}[{s_idx}]: invalid or duplicate bit")
                seen.add(bit)
            slots.append(frozenset(seen))
        return tuple(slots)
    buckets: List[set] = [set() for _ in range(slot_count)]
    max_bit, seen_flat = slot_count * slot_dim, set()
    for bit in raw_sdr:
        if not _is_strict_int(bit) or bit < 0 or bit >= max_bit or bit in seen_flat:
            raise GateValidationError(f"{label}: invalid or duplicate flat bit")
        seen_flat.add(bit)
        buckets[bit // slot_dim].add(bit % slot_dim)
    return tuple(frozenset(b) for b in buckets)


def slot_jaccard(a_slot: FrozenSet[int], b_slot: FrozenSet[int]) -> float:
    u = len(a_slot | b_slot)
    return 0.0 if u == 0 else float(len(a_slot & b_slot)) / float(u)


def weighted_sdr_jaccard(
    a_slots: Tuple[FrozenSet[int], ...],
    b_slots: Tuple[FrozenSet[int], ...],
    weights: Tuple[float, ...],
) -> float:
    return sum(w * slot_jaccard(sa, sb) for w, sa, sb in zip(weights, a_slots, b_slots))


def _pairwise_gap(
    labels: Sequence[str],
    sim_matrix: Sequence[Sequence[float]],
    minpair_set: FrozenSet[Tuple[str, str]],
) -> Tuple[float, float, float, int, int]:
    same_sum, same_cnt, mp_sum, mp_cnt = 0.0, 0, 0.0, 0
    n = len(labels)
    for i in range(n):
        wi, row = labels[i], sim_matrix[i]
        for j in range(i + 1, n):
            wj = labels[j]
            if wi == wj:
                same_sum += row[j]
                same_cnt += 1
            elif ((wi, wj) if wi < wj else (wj, wi)) in minpair_set:
                mp_sum += row[j]
                mp_cnt += 1
    if same_cnt == 0 or mp_cnt == 0:
        raise GateValidationError("Split lacks same-word or minimal pairs")
    ms, mm = same_sum / float(same_cnt), mp_sum / float(mp_cnt)
    return ms, mm, ms - mm, same_cnt, mp_cnt


def _build_sim_matrix(items: Sequence[Dict[str, Any]], weights: Tuple[float, ...]) -> List[List[float]]:
    n = len(items)
    mat: List[List[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        si = items[i]["slots"]
        for j in range(i + 1, n):
            v = weighted_sdr_jaccard(si, items[j]["slots"], weights)
            mat[i][j] = mat[j][i] = v
    return mat


def _forced_choice_acc(
    test_items: Sequence[Dict[str, Any]],
    train_items: Sequence[Dict[str, Any]],
    train_labels: Sequence[str],
    minpairs: Sequence[Tuple[str, str]],
    weights: Tuple[float, ...],
) -> Tuple[float, int]:
    by_word: Dict[str, List[int]] = {}
    for idx, w in enumerate(train_labels):
        by_word.setdefault(w, []).append(idx)
    correct, trials = 0, 0
    for wa, wb in minpairs:
        ra, rb = by_word.get(wa, []), by_word.get(wb, [])
        if not ra or not rb:
            raise GateValidationError(f"Minimal pair ({wa}, {wb}) missing train refs")
        for q in test_items:
            qw = q["word"]
            if qw != wa and qw != wb:
                continue
            qs = q["slots"]
            sa = sum(weighted_sdr_jaccard(qs, train_items[r]["slots"], weights) for r in ra) / float(len(ra))
            sb = sum(weighted_sdr_jaccard(qs, train_items[r]["slots"], weights) for r in rb) / float(len(rb))
            trials += 1
            if (qw == wa and sa > sb) or (qw == wb and sb > sa):
                correct += 1
    if trials == 0:
        raise GateValidationError("No forced-choice test trials")
    return float(correct) / float(trials), trials


def evaluate_c2_gate(
    payload: Mapping[str, Any],
    *,
    seed: int = 42,
    n_permutations: int = 1000,
    min_fc_acc: float = 0.70,
    max_shuffled_acc: float = 0.65,
    control_reps: int = 10,
    slot_weights_override: Optional[Sequence[Any]] = None,
    input_sha256: str = "",
) -> Dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise GateValidationError("Payload must be a JSON object")
    if not _is_strict_int(seed) or not _is_strict_int(n_permutations) or n_permutations < 1:
        raise GateValidationError("Invalid seed or n_permutations")
    if not _is_strict_int(control_reps) or control_reps < 1:
        raise GateValidationError("Invalid control_reps")
    min_fc = _req_float(min_fc_acc, "min_fc_acc")
    max_shuf = _req_float(max_shuffled_acc, "max_shuffled_acc")
    if not (0.0 < min_fc <= 1.0) or not (0.0 <= max_shuf < 1.0):
        raise GateValidationError("Threshold out of range")

    slot_count = payload.get("slot_count")
    slot_dim = payload.get("slot_dim", SLOT_DIM)
    if not _is_strict_int(slot_dim) or slot_dim != SLOT_DIM:
        raise GateValidationError(f"slot_dim must equal {SLOT_DIM}")
    raw_w = slot_weights_override if slot_weights_override is not None else payload.get("slot_weights")
    weights = validate_slot_weights(slot_count, raw_w)

    raw_pairs = payload.get("minimal_pairs")
    if not isinstance(raw_pairs, (list, tuple)) or not raw_pairs:
        raise GateValidationError("minimal_pairs required")
    pair_list: List[Tuple[str, str]] = []
    pair_seen = set()
    for i, e in enumerate(raw_pairs):
        if not isinstance(e, (list, tuple)) or len(e) != 2:
            raise GateValidationError(f"minimal_pairs[{i}] invalid")
        if not isinstance(e[0], str) or not isinstance(e[1], str) or not e[0].strip() or not e[1].strip():
            raise GateValidationError(f"minimal_pairs[{i}] empty word")
        wa, wb = e[0].strip(), e[1].strip()
        if wa == wb:
            raise GateValidationError(f"minimal_pairs[{i}] identical words")
        canon = (wa, wb) if wa < wb else (wb, wa)
        if canon not in pair_seen:
            pair_seen.add(canon)
            pair_list.append(canon)
    minpair_set = frozenset(pair_seen)

    raw_items = payload.get("items")
    if not isinstance(raw_items, (list, tuple)) or not raw_items:
        raise GateValidationError("items required")
    train_items: List[Dict[str, Any]] = []
    test_items: List[Dict[str, Any]] = []
    seen_ids = set()
    for i, it in enumerate(raw_items):
        if not isinstance(it, Mapping):
            raise GateValidationError(f"items[{i}] invalid")
        iid, sp, wd = it.get("item_id"), it.get("split"), it.get("word")
        if not isinstance(iid, str) or not iid.strip() or iid.strip() in seen_ids:
            raise GateValidationError(f"items[{i}] missing or duplicate item_id")
        seen_ids.add(iid.strip())
        if sp not in ("train", "test") or not isinstance(wd, str) or not wd.strip():
            raise GateValidationError(f"items[{i}] invalid split or word")
        parsed = {
            "item_id": iid.strip(),
            "split": sp,
            "word": wd.strip(),
            "slots": parse_sdr_slots(it.get("sdr"), slot_count, slot_dim, f"items[{i}].sdr"),
        }
        (train_items if sp == "train" else test_items).append(parsed)
    if not train_items or not test_items:
        raise GateValidationError("Both train and test splits must be non-empty")

    tr_labels = [x["word"] for x in train_items]
    te_labels = [x["word"] for x in test_items]
    tr_sim = _build_sim_matrix(train_items, weights)
    te_sim = _build_sim_matrix(test_items, weights)

    _, _, _, same_tr, mp_tr = _pairwise_gap(tr_labels, tr_sim, minpair_set)
    mean_same_te, mean_mp_te, gap_test, same_te, mp_te = _pairwise_gap(te_labels, te_sim, minpair_set)

    rng = random.Random(seed)
    perm_labels = list(tr_labels)
    null_gaps: List[float] = []
    for _ in range(n_permutations):
        rng.shuffle(perm_labels)
        null_gaps.append(_pairwise_gap(perm_labels, tr_sim, minpair_set)[2])
    null_gaps.sort()
    p95_idx = max(0, min(len(null_gaps) - 1, math.ceil(0.95 * len(null_gaps)) - 1))
    null_p95 = null_gaps[p95_idx]
    null_mean = sum(null_gaps) / float(len(null_gaps))

    minpair_fc_acc, fc_trials = _forced_choice_acc(test_items, train_items, tr_labels, pair_list, weights)
    ctrl_rng = random.Random(seed ^ 0x5A5A5A5A)
    ctrl_labels = list(tr_labels)
    shuf_accs: List[float] = []
    for _ in range(control_reps):
        ctrl_rng.shuffle(ctrl_labels)
        shuf_accs.append(_forced_choice_acc(test_items, train_items, ctrl_labels, pair_list, weights)[0])
    shuffled_fc_acc = sum(shuf_accs) / float(len(shuf_accs))

    reasons: List[str] = []
    if gap_test <= null_p95:
        reasons.append("gap_below_null_p95")
    if minpair_fc_acc < min_fc:
        reasons.append("minpair_fc_acc_below_min")
    if shuffled_fc_acc > max_shuf:
        reasons.append("shuffled_fc_acc_above_max")
    return {
        "schema_version": SCHEMA_VERSION,
        "verdict": "GO" if not reasons else "NO_GO",
        "reasons": reasons,
        "config": {
            "slot_count": slot_count,
            "slot_dim": slot_dim,
            "slot_weights": list(weights),
            "seed": seed,
            "n_permutations": n_permutations,
            "min_fc_acc": min_fc,
            "max_shuffled_acc": max_shuf,
            "control_reps": control_reps,
        },
        "counts": {
            "train_items": len(train_items),
            "test_items": len(test_items),
            "minimal_pairs": len(pair_list),
            "same_pairs_train": same_tr,
            "minpair_pairs_train": mp_tr,
            "same_pairs_test": same_te,
            "minpair_pairs_test": mp_te,
            "fc_trials": fc_trials,
        },
        "metrics": {
            "mean_same_test": round(mean_same_te, 8),
            "mean_minpair_test": round(mean_mp_te, 8),
            "gap_same_minpair": round(gap_test, 8),
            "null_mean": round(null_mean, 8),
            "null_p95": round(null_p95, 8),
            "minpair_fc_acc": round(minpair_fc_acc, 8),
            "shuffled_fc_acc": round(shuffled_fc_acc, 8),
        },
        "input_sha256": input_sha256,
    }


def load_input_json(path: Path) -> Tuple[Dict[str, Any], str]:
    raw = read_regular_file_bytes(path, "input")
    obj = loads_strict_json(raw.decode("utf-8"), label=str(path))
    if not isinstance(obj, dict):
        raise GateValidationError("Input JSON root must be an object")
    return obj, hashlib.sha256(raw).hexdigest()


def _parse_weights_csv(csv_text: Optional[str]) -> Optional[List[float]]:
    if csv_text is None:
        return None
    parts = [p.strip() for p in csv_text.split(",")]
    if not parts or any(not p for p in parts):
        raise GateValidationError("--slot-weights empty")
    try:
        return [_req_float(float(p), "slot_weight") for p in parts]
    except ValueError as exc:
        raise GateValidationError(f"Invalid weight: {exc}") from exc


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="C2 minimal-pair slot-weighted SDR null gate.")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-permutations", type=int, default=1000)
    p.add_argument("--min-fc-acc", type=float, default=0.70)
    p.add_argument("--max-shuffled-acc", type=float, default=0.65)
    p.add_argument("--control-reps", type=int, default=10)
    p.add_argument("--slot-weights", default=None)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    loader: Callable[[Path], Tuple[Dict[str, Any], str]] = load_input_json,
    writer: Callable[[Path, Mapping[str, Any], str], None] = atomic_write_json_0644,
    stdout: Optional[TextIO] = None,
    stderr: Optional[TextIO] = None,
) -> int:
    out_s = stdout if stdout is not None else sys.stdout
    err_s = stderr if stderr is not None else sys.stderr
    try:
        args = parse_args(argv)
        if not args.dry_run and not args.output:
            raise GateValidationError("--output required unless --dry-run")
        payload, sha = loader(Path(args.input))
        report = evaluate_c2_gate(
            payload,
            seed=args.seed,
            n_permutations=args.n_permutations,
            min_fc_acc=args.min_fc_acc,
            max_shuffled_acc=args.max_shuffled_acc,
            control_reps=args.control_reps,
            slot_weights_override=_parse_weights_csv(args.slot_weights),
            input_sha256=sha,
        )
        if args.dry_run:
            out_s.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        else:
            writer(Path(args.output), report, "output")
        return 0 if report["verdict"] == "GO" else 1
    except (GateValidationError, OSError, UnicodeDecodeError) as exc:
        err_s.write(f"ERROR: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
