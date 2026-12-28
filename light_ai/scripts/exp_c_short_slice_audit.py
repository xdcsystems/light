#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Read-only post-processor for Experiment C short-segment (<150 ms) accuracy reporting.

Implements read-only Experiment C short-segment reporting without modifying any
PASS/KILL threshold or touching speech_00c_hearing_bench.py.
Reuses speech_00c_hearing_bench.wilson_ci95.
Python 3.9+ stdlib only. Zero network calls, zero subprocess spawns.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import speech_00c_hearing_bench as bench_00c

SCHEMA_VERSION = 1
DEFAULT_SHORT_THRESHOLD_MS = 150.0
DEFAULT_EXPECTED_SHORT_COUNT = 11


class SliceAuditError(ValueError):
    """Fail-closed validation error for short-slice reporting."""


def _read_regular_file_bytes_and_sha256(path: Path, label: str) -> Tuple[bytes, str]:
    """Single-open O_NOFOLLOW + O_NONBLOCK + fstat(S_ISREG) read returning raw bytes and SHA-256."""
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(str(path), flags)
    except FileNotFoundError as exc:
        raise SliceAuditError(f"{label} missing: {path}") from exc
    except OSError as exc:
        raise SliceAuditError(f"{label} open failed (symlink or inaccessible): {path} ({exc})") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SliceAuditError(f"{label} is not a regular file: {path}")
        fh = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    chunks: List[bytes] = []
    digest = hashlib.sha256()
    try:
        with fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                digest.update(chunk)
                chunks.append(chunk)
    except OSError as exc:
        raise SliceAuditError(f"{label} read failed: {path} ({exc})") from exc
    return b"".join(chunks), digest.hexdigest()


def _assert_output_safe(out_path: Path, label: str) -> None:
    if out_path.exists() or out_path.is_symlink():
        st = os.lstat(out_path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise SliceAuditError(f"{label} target is symlink or non-regular: {out_path}")
    parent = out_path.parent
    if not parent.exists():
        raise SliceAuditError(f"{label} parent directory does not exist: {parent}")
    pst = os.lstat(parent)
    if stat.S_ISLNK(pst.st_mode) or not stat.S_ISDIR(pst.st_mode):
        raise SliceAuditError(f"{label} parent directory is invalid or symlink: {parent}")


def _reject_json_constant(token: str) -> Any:
    raise SliceAuditError(f"non-finite JSON constant rejected: {token}")


def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise SliceAuditError(f"duplicate JSON key rejected: {k}")
        out[k] = v
    return out


def _loads_strict_json(text: str, label: str) -> Any:
    try:
        return json.loads(
            text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except SliceAuditError:
        raise
    except json.JSONDecodeError as exc:
        raise SliceAuditError(f"{label} invalid JSON: {exc}") from exc


def load_heldout_durations(manifest_path: Path) -> Tuple[str, Dict[str, Dict[str, Any]]]:
    """Load heldout utterances and finite segment durations (ms) from forced-aligned CSV."""
    raw_bytes, manifest_sha = _read_regular_file_bytes_and_sha256(manifest_path, "manifest")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SliceAuditError(f"manifest unreadable UTF-8: {exc}") from exc
    heldout: Dict[str, Dict[str, Any]] = {}
    with io.StringIO(text, newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"utt_id", "word_id", "speaker_id", "split", "start_ms", "end_ms"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise SliceAuditError("manifest missing required columns (utt_id, word_id, speaker_id, split, start_ms, end_ms)")
        for idx, row in enumerate(reader, start=2):
            if (row.get("split") or "").strip() != "heldout":
                continue
            utt_id = (row.get("utt_id") or "").strip()
            word_id = (row.get("word_id") or "").strip()
            speaker_id = (row.get("speaker_id") or "").strip()
            if not utt_id or not word_id or not speaker_id:
                raise SliceAuditError(f"row {idx}: empty utt_id/word_id/speaker_id")
            if utt_id in heldout:
                raise SliceAuditError(f"row {idx}: duplicate heldout utt_id {utt_id}")
            try:
                start_ms = float(row["start_ms"])
                end_ms = float(row["end_ms"])
            except (TypeError, ValueError) as exc:
                raise SliceAuditError(f"row {idx}: invalid start_ms/end_ms") from exc
            if not (math.isfinite(start_ms) and math.isfinite(end_ms)) or end_ms <= start_ms:
                raise SliceAuditError(f"row {idx}: non-finite or non-positive duration for {utt_id}")
            heldout[utt_id] = {
                "utt_id": utt_id,
                "word_id": word_id,
                "speaker_id": speaker_id,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "duration_ms": end_ms - start_ms,
            }
    if not heldout:
        raise SliceAuditError("manifest contains zero heldout utterances")
    return manifest_sha, heldout


def load_per_utterance_predictions(pred_path: Path) -> Tuple[str, Dict[str, Dict[str, Any]]]:
    """Load per-utterance prediction log (JSONL or JSON list/object with 'predictions')."""
    raw_bytes, pred_sha = _read_regular_file_bytes_and_sha256(pred_path, "predictions")
    try:
        raw = raw_bytes.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise SliceAuditError(f"predictions unreadable UTF-8: {exc}") from exc
    if not raw:
        raise SliceAuditError("predictions log is empty")

    records: List[Dict[str, Any]] = []
    if raw.startswith("["):
        arr = _loads_strict_json(raw, "predictions")
        if not isinstance(arr, list):
            raise SliceAuditError("predictions JSON must be a list")
        records = arr
    elif raw.startswith("{"):
        # Try whole-file JSON object first (single-line or multi-line); fall back to JSONL if multi-line.
        try:
            obj = _loads_strict_json(raw, "predictions")
            if isinstance(obj, dict) and isinstance(obj.get("predictions"), list):
                records = obj["predictions"]
            elif isinstance(obj, dict) and "utt_id" in obj:
                records = [obj]
            else:
                raise SliceAuditError("JSON object must contain list field 'predictions' or 'utt_id'")
        except SliceAuditError as whole_exc:
            if "\n" not in raw or "duplicate JSON key" in str(whole_exc) or "non-finite JSON" in str(whole_exc):
                raise
            for line_no, line in enumerate(raw.splitlines(), start=1):
                s = line.strip()
                if not s:
                    continue
                item = _loads_strict_json(s, f"predictions line {line_no}")
                if not isinstance(item, dict):
                    raise SliceAuditError(f"predictions line {line_no}: expected JSON object")
                records.append(item)
    else:
        raise SliceAuditError("predictions must be JSON array, JSON object, or JSONL")

    by_utt: Dict[str, Dict[str, Any]] = {}
    for idx, rec in enumerate(records, start=1):
        if not isinstance(rec, dict):
            raise SliceAuditError(f"prediction record #{idx} is not an object")
        utt_id = str(rec.get("utt_id") or "").strip()
        if not utt_id:
            raise SliceAuditError(f"prediction record #{idx} missing utt_id")
        if utt_id in by_utt:
            raise SliceAuditError(f"duplicate prediction for utt_id {utt_id}")
        by_utt[utt_id] = rec
    return pred_sha, by_utt


def _resolve_hit(rec: Dict[str, Any], true_word: str) -> bool:
    if "correct" in rec:
        val = rec["correct"]
        if not isinstance(val, bool):
            raise SliceAuditError(f"utt {rec.get('utt_id')}: 'correct' must be boolean")
        return val
    if "predicted_word_id" in rec:
        pred = str(rec["predicted_word_id"] or "").strip()
        if not pred:
            raise SliceAuditError(f"utt {rec.get('utt_id')}: empty predicted_word_id")
        return pred == true_word
    raise SliceAuditError(f"utt {rec.get('utt_id')}: missing 'correct' or 'predicted_word_id'")


def _slice_stats(correct: int, total: int) -> Dict[str, Any]:
    ci_lo, ci_hi = bench_00c.wilson_ci95(correct, total)
    acc = (float(correct) / float(total)) if total > 0 else 0.0
    return {
        "correct": correct,
        "total": total,
        "top1_acc": acc,
        "wilson_ci95_low": ci_lo,
        "wilson_ci95_high": ci_hi,
    }


def evaluate_short_slice(
    manifest_path: Path,
    predictions_path: Path,
    threshold_ms: float = DEFAULT_SHORT_THRESHOLD_MS,
    expected_short_count: int = DEFAULT_EXPECTED_SHORT_COUNT,
) -> Dict[str, Any]:
    """Audit Experiment C heldout accuracy separately for <threshold_ms and >=threshold_ms."""
    if not math.isfinite(threshold_ms) or threshold_ms <= 0.0:
        raise SliceAuditError(f"invalid threshold_ms: {threshold_ms}")
    if expected_short_count < 0:
        raise SliceAuditError(f"invalid expected_short_count: {expected_short_count}")

    manifest_sha, heldout = load_heldout_durations(manifest_path)
    pred_sha, preds = load_per_utterance_predictions(predictions_path)

    short_ids = sorted(u for u, info in heldout.items() if info["duration_ms"] < threshold_ms)
    long_ids = sorted(u for u, info in heldout.items() if info["duration_ms"] >= threshold_ms)

    failures: List[str] = []
    if len(short_ids) != expected_short_count:
        failures.append(
            f"manifest short heldout count={len(short_ids)} != expected {expected_short_count}"
        )

    missing_short = [u for u in short_ids if u not in preds]
    missing_long = [u for u in long_ids if u not in preds]
    if missing_short:
        failures.append(
            f"missing {len(missing_short)} short (<{threshold_ms:.1f} ms) predictions: {missing_short[:5]}"
        )
    if missing_long:
        failures.append(
            f"missing {len(missing_long)} long (>={threshold_ms:.1f} ms) predictions: {missing_long[:5]}"
        )

    short_correct = 0
    short_rows: List[Dict[str, Any]] = []
    for u in short_ids:
        info = heldout[u]
        if u in preds:
            hit = _resolve_hit(preds[u], info["word_id"])
            short_correct += 1 if hit else 0
            short_rows.append(
                {
                    "utt_id": u,
                    "word_id": info["word_id"],
                    "speaker_id": info["speaker_id"],
                    "duration_ms": round(info["duration_ms"], 3),
                    "correct": hit,
                }
            )

    long_correct = 0
    for u in long_ids:
        if u in preds:
            long_correct += 1 if _resolve_hit(preds[u], heldout[u]["word_id"]) else 0

    status = "OK" if not failures else "FAIL_INCOMPLETE_SHORT_SLICE"
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": "PR-SPEECH-00c-short-slice",
        "status": status,
        "threshold_ms": threshold_ms,
        "expected_short_count": expected_short_count,
        "manifest_sha256": manifest_sha,
        "predictions_sha256": pred_sha,
        "short_heldout_count": len(short_ids),
        "long_heldout_count": len(long_ids),
        "missing_short_count": len(missing_short),
        "missing_long_count": len(missing_long),
        "failures": failures,
        "slices": {
            "short_lt_threshold_ms": _slice_stats(short_correct, len(short_ids) - len(missing_short)),
            "long_ge_threshold_ms": _slice_stats(long_correct, len(long_ids) - len(missing_long)),
            "overall": _slice_stats(
                short_correct + long_correct,
                len(heldout) - len(missing_short) - len(missing_long),
            ),
        },
        "short_utterances": short_rows,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    """Render concise ASCII Markdown table with separate <150 ms and >=150 ms rows."""
    thr = report["threshold_ms"]
    s_short = report["slices"]["short_lt_threshold_ms"]
    s_long = report["slices"]["long_ge_threshold_ms"]
    s_all = report["slices"]["overall"]
    lines = [
        "# Experiment C Short-Segment Accuracy Audit",
        "",
        f"- **Status:** `{report['status']}`",
        f"- **Threshold:** `< {thr:.1f} ms` (expected short count: `{report['expected_short_count']}`)",
        f"- **Manifest SHA-256:** `{report['manifest_sha256']}`",
        f"- **Predictions SHA-256:** `{report['predictions_sha256']}`",
        "",
        "| Slice | Correct / Total | Top-1 Accuracy | Wilson 95% CI |",
        "|---|---:|---:|---|",
        f"| `< {thr:.1f} ms` | {s_short['correct']} / {s_short['total']} | "
        f"{s_short['top1_acc'] * 100.0:.2f}% | "
        f"[{s_short['wilson_ci95_low'] * 100.0:.2f}%, {s_short['wilson_ci95_high'] * 100.0:.2f}%] |",
        f"| `>= {thr:.1f} ms` | {s_long['correct']} / {s_long['total']} | "
        f"{s_long['top1_acc'] * 100.0:.2f}% | "
        f"[{s_long['wilson_ci95_low'] * 100.0:.2f}%, {s_long['wilson_ci95_high'] * 100.0:.2f}%] |",
        f"| `overall` | {s_all['correct']} / {s_all['total']} | "
        f"{s_all['top1_acc'] * 100.0:.2f}% | "
        f"[{s_all['wilson_ci95_low'] * 100.0:.2f}%, {s_all['wilson_ci95_high'] * 100.0:.2f}%] |",
        "",
    ]
    if report["failures"]:
        lines.append("## Failures")
        for f in report["failures"]:
            lines.append(f"- {f}")
        lines.append("")
    return "\n".join(lines)


def atomic_write_text_0644(out_path: Path, text: str, label: str) -> None:
    _assert_output_safe(out_path, label)
    tmp_path: Optional[Path] = None
    try:
        fd, raw_tmp = tempfile.mkstemp(
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            dir=str(out_path.parent),
        )
        tmp_path = Path(raw_tmp)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, out_path)
        tmp_path = None
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only Experiment C <150 ms short-slice accuracy audit."
    )
    parser.add_argument("--manifest", required=True, help="Forced-aligned Experiment C manifest CSV.")
    parser.add_argument("--predictions", required=True, help="Per-utterance predictions JSON/JSONL.")
    parser.add_argument("--json-out", required=True, help="Output JSON report path.")
    parser.add_argument("--md-out", required=True, help="Output Markdown report path.")
    parser.add_argument(
        "--threshold-ms",
        type=float,
        default=DEFAULT_SHORT_THRESHOLD_MS,
        help="Short-segment duration threshold in ms (default: 150.0).",
    )
    parser.add_argument(
        "--expected-short-count",
        type=int,
        default=DEFAULT_EXPECTED_SHORT_COUNT,
        help="Expected count of heldout segments below threshold (default: 11).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if (
        not args.manifest.strip()
        or not args.predictions.strip()
        or not args.json_out.strip()
        or not args.md_out.strip()
    ):
        sys.stderr.write("error: empty CLI path argument rejected\n")
        return 2
    try:
        json_out = Path(args.json_out)
        md_out = Path(args.md_out)
        _assert_output_safe(json_out, "json_out")
        _assert_output_safe(md_out, "md_out")
        if os.path.abspath(str(json_out)) == os.path.abspath(str(md_out)):
            raise SliceAuditError("json_out and md_out must be distinct paths")
        report = evaluate_short_slice(
            manifest_path=Path(args.manifest),
            predictions_path=Path(args.predictions),
            threshold_ms=args.threshold_ms,
            expected_short_count=args.expected_short_count,
        )
        json_payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        md_payload = render_markdown(report)
        atomic_write_text_0644(json_out, json_payload, "json_out")
        atomic_write_text_0644(md_out, md_payload, "md_out")
    except (SliceAuditError, OSError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    return 0 if report["status"] == "OK" else 1


if __name__ == "__main__":
    sys.exit(main())
