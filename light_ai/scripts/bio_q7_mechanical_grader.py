#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Deterministic mechanical Q7 code grader for Aurora Bio-AI Gen-0 evaluation.

Implements all four mandatory Go/No-Go gates from
Aurora_PostDay0_Training_and_Teacher_Design_Notes Section 5:
  1. Preregistered forced-choice exam (deterministic trial-by-trial scoring, never LLM).
  2. Shuffled-label baseline control (rules out pseudo-plasticity / leakage).
  3. Out-of-distribution (OOD) generalization with pooled Wilson 95% CI.
  4. Post-EWC residual plasticity / rigidity threshold + biological time budget.

Exit codes:
  0: PASS (all 4 gates passed)
  1: FAIL (valid input, one or more gates failed)
  2: ERROR (CLI usage, IO, safety guard, or schema validation error)
"""

from __future__ import annotations

import argparse
import datetime
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_day0_t3_burnin import (  # noqa: E402
    read_block_major,
    validate_no_tmp_and_no_symlink,
    verify_paths_not_on_device_major,
)

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_ERROR = 2

INPUT_SCHEMA_VERSION = "bio_q7_eval_input_v1"
REPORT_SCHEMA_VERSION = "bio_q7_eval_report_v1"
WILSON_Z_95 = 1.959963984540054
MAX_JSON_BYTES = 64 * 1024 * 1024
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

DEFAULT_EMMC_DEV = "mmcblk0"
DEFAULT_SYS_BLOCK_ROOT = "/sys/block"

PREREG_THRESHOLD_KEYS: Set[str] = {
    "n_choices",
    "min_trials",
    "min_shuffled_trials",
    "pass_accuracy",
    "max_shuffled_accuracy",
    "min_shuffled_margin",
    "min_ood_trials",
    "min_ood_ci_low",
    "min_post_ewc_plasticity",
    "max_bio_time_sec",
}
ALLOWED_ROOT_KEYS: Set[str] = {
    "schema_version",
    "prereg_spec",
    "exam_trials",
    "shuffled_trials",
    "ood_trials",
    "metrics",
}
ALLOWED_METRICS_KEYS: Set[str] = {
    "post_ewc_plasticity_score",
    "bio_time_sec",
    "wall_time_sec",
}


class GraderError(ValueError):
    """Fail-closed validation, IO, or safety guard error (maps to exit 2)."""


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_path_string(raw: str, label: str) -> Path:
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise GraderError(f"{label} must be a non-empty path without NUL bytes")
    path = Path(raw)
    try:
        validate_no_tmp_and_no_symlink(path, label)
    except ValueError as exc:
        raise GraderError(str(exc)) from exc
    return path


def _check_no_path_collision(
    dest: Path,
    dest_label: str,
    protected_paths: Sequence[Tuple[str, Path]],
) -> None:
    dest_real = os.path.realpath(str(dest))
    dest_exists = dest.exists()
    for src_label, src_path in protected_paths:
        if dest_real == os.path.realpath(str(src_path)):
            raise GraderError(f"{dest_label} must not overwrite {src_label}: {dest}")
        if dest_exists and src_path.exists():
            try:
                if os.path.samefile(str(dest), str(src_path)):
                    raise GraderError(
                        f"{dest_label} must not overwrite {src_label} (samefile): {dest}"
                    )
            except OSError as exc:
                raise GraderError(
                    f"failed to compare {dest_label} and {src_label}: {exc}"
                ) from exc


def read_regular_file_bytes_nofollow(path: Path, label: str) -> bytes:
    """Read a regular file without following symlinks and without blocking on FIFOs."""
    try:
        validate_no_tmp_and_no_symlink(path, label)
    except ValueError as exc:
        raise GraderError(str(exc)) from exc

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise GraderError(f"failed to open {label} ({path}): {exc}") from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise GraderError(f"{label} must be a regular file: {path}")
        if st.st_size > MAX_JSON_BYTES:
            raise GraderError(f"{label} exceeds max allowed size ({MAX_JSON_BYTES} bytes): {path}")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_JSON_BYTES:
                raise GraderError(f"{label} exceeds max allowed size ({MAX_JSON_BYTES} bytes): {path}")
            chunks.append(chunk)
        return b"".join(chunks)
    except OSError as exc:
        raise GraderError(f"failed to read {label} ({path}): {exc}") from exc
    finally:
        os.close(fd)


def loads_strict_json(text: str, label: str) -> Dict[str, Any]:
    """Parse JSON rejecting NaN/Infinity and duplicate keys, requiring a root object."""

    def _reject_constant(token: str) -> Any:
        raise GraderError(f"{label} contains non-finite JSON constant: {token}")

    def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise GraderError(f"{label} contains duplicate JSON key: {key!r}")
            result[key] = value
        return result

    try:
        parsed = json.loads(
            text,
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except GraderError:
        raise
    except (ValueError, TypeError) as exc:
        raise GraderError(f"{label} is not valid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise GraderError(f"{label} root must be a JSON object")
    return parsed


def _reject_unknown_keys(obj: Mapping[str, Any], allowed: Set[str], label: str) -> None:
    extra_keys = set(obj.keys()) - allowed
    if extra_keys:
        raise GraderError(f"{label} contains unexpected keys: {sorted(extra_keys)}")


def _require_mapping(obj: Mapping[str, Any], key: str, label: str) -> Mapping[str, Any]:
    if key not in obj or not isinstance(obj[key], Mapping):
        raise GraderError(f"{label}.{key} must be a JSON object")
    return obj[key]


def _require_nonempty_str(obj: Mapping[str, Any], key: str, label: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        raise GraderError(f"{label}.{key} must be a non-empty string")
    return val


def _require_strict_int(obj: Mapping[str, Any], key: str, label: str) -> int:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise GraderError(f"{label}.{key} must be an integer (not bool)")
    return val


def _require_finite_float(obj: Mapping[str, Any], key: str, label: str) -> float:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise GraderError(f"{label}.{key} must be a finite number (not bool)")
    if isinstance(val, int) and abs(val) > (1 << 53):
        raise GraderError(f"{label}.{key} integer magnitude exceeds safe float53 range")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise GraderError(f"{label}.{key} overflows float range") from exc
    if not math.isfinite(fval):
        raise GraderError(f"{label}.{key} must be finite")
    return fval


def _extract_threshold_fields(spec: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: spec[k] for k in sorted(PREREG_THRESHOLD_KEYS)}


def canonical_prereg_spec_sha256(spec: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over validated preregistration threshold fields."""
    validated = _validate_prereg_spec(spec, require_sha=False, label="prereg_spec")
    payload = _extract_threshold_fields(validated)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_prereg_spec(
    spec: Mapping[str, Any],
    *,
    require_sha: bool = True,
    label: str = "prereg_spec",
) -> Dict[str, Any]:
    allowed = set(PREREG_THRESHOLD_KEYS)
    if require_sha:
        allowed.add("prereg_spec_sha256")
    _reject_unknown_keys(spec, allowed, label)

    sha: Optional[str] = None
    if require_sha:
        sha = _require_nonempty_str(spec, "prereg_spec_sha256", label)
        if not HEX64_RE.match(sha):
            raise GraderError(f"{label}.prereg_spec_sha256 must be 64 lowercase hex characters")

    n_choices = _require_strict_int(spec, "n_choices", label)
    if not (2 <= n_choices <= 1024):
        raise GraderError(f"{label}.n_choices must be in [2, 1024]")

    min_trials = _require_strict_int(spec, "min_trials", label)
    if not (1 <= min_trials <= 10_000_000):
        raise GraderError(f"{label}.min_trials must be in [1, 10000000]")

    if "min_shuffled_trials" in spec:
        min_shuffled_trials = _require_strict_int(spec, "min_shuffled_trials", label)
        if not (1 <= min_shuffled_trials <= 10_000_000):
            raise GraderError(f"{label}.min_shuffled_trials must be in [1, 10000000]")
    else:
        min_shuffled_trials = min_trials

    chance = 1.0 / float(n_choices)
    pass_accuracy = _require_finite_float(spec, "pass_accuracy", label)
    if not (chance < pass_accuracy <= 1.0):
        raise GraderError(
            f"{label}.pass_accuracy ({pass_accuracy}) must be in ({chance:.6f}, 1.0]"
        )

    max_shuffled_accuracy = _require_finite_float(spec, "max_shuffled_accuracy", label)
    if not (0.0 <= max_shuffled_accuracy <= 1.0):
        raise GraderError(f"{label}.max_shuffled_accuracy must be in [0.0, 1.0]")
    if max_shuffled_accuracy >= pass_accuracy:
        raise GraderError(f"{label}.max_shuffled_accuracy must be < {label}.pass_accuracy")

    min_shuffled_margin = _require_finite_float(spec, "min_shuffled_margin", label)
    if not (0.0 < min_shuffled_margin <= 1.0):
        raise GraderError(f"{label}.min_shuffled_margin must be in (0.0, 1.0]")

    min_ood_trials = _require_strict_int(spec, "min_ood_trials", label)
    if not (1 <= min_ood_trials <= 10_000_000):
        raise GraderError(f"{label}.min_ood_trials must be in [1, 10000000]")

    min_ood_ci_low = _require_finite_float(spec, "min_ood_ci_low", label)
    if not (chance < min_ood_ci_low <= 1.0):
        raise GraderError(
            f"{label}.min_ood_ci_low ({min_ood_ci_low}) must be in ({chance:.6f}, 1.0]"
        )

    min_post_ewc_plasticity = _require_finite_float(spec, "min_post_ewc_plasticity", label)
    if min_post_ewc_plasticity <= 0.0:
        raise GraderError(f"{label}.min_post_ewc_plasticity must be > 0.0")

    max_bio_time_sec = _require_finite_float(spec, "max_bio_time_sec", label)
    if max_bio_time_sec <= 0.0:
        raise GraderError(f"{label}.max_bio_time_sec must be > 0.0")

    result: Dict[str, Any] = {
        "n_choices": n_choices,
        "min_trials": min_trials,
        "min_shuffled_trials": min_shuffled_trials,
        "pass_accuracy": pass_accuracy,
        "max_shuffled_accuracy": max_shuffled_accuracy,
        "min_shuffled_margin": min_shuffled_margin,
        "min_ood_trials": min_ood_trials,
        "min_ood_ci_low": min_ood_ci_low,
        "min_post_ewc_plasticity": min_post_ewc_plasticity,
        "max_bio_time_sec": max_bio_time_sec,
    }
    if sha is not None:
        result["prereg_spec_sha256"] = sha
    return result


def _validate_trials(
    raw_trials: Any,
    label: str,
    n_choices: int,
    *,
    require_situation_id: bool,
) -> Tuple[List[Dict[str, Any]], Set[str]]:
    if not isinstance(raw_trials, list) or len(raw_trials) == 0:
        raise GraderError(f"{label} must be a non-empty JSON array")

    allowed_keys = {"trial_id", "gold_choice", "pred_choice"}
    if require_situation_id:
        allowed_keys.add("situation_id")

    seen_ids: Set[str] = set()
    validated: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_trials):
        item_label = f"{label}[{idx}]"
        if not isinstance(item, Mapping):
            raise GraderError(f"{item_label} must be a JSON object")
        _reject_unknown_keys(item, allowed_keys, item_label)

        trial_id = _require_nonempty_str(item, "trial_id", item_label)
        if trial_id in seen_ids:
            raise GraderError(f"{label} contains duplicate trial_id: {trial_id!r}")
        seen_ids.add(trial_id)

        gold = _require_strict_int(item, "gold_choice", item_label)
        pred = _require_strict_int(item, "pred_choice", item_label)
        if not (0 <= gold < n_choices):
            raise GraderError(f"{item_label}.gold_choice ({gold}) out of range [0, {n_choices})")
        if not (0 <= pred < n_choices):
            raise GraderError(f"{item_label}.pred_choice ({pred}) out of range [0, {n_choices})")

        rec: Dict[str, Any] = {
            "trial_id": trial_id,
            "gold_choice": gold,
            "pred_choice": pred,
        }
        if require_situation_id:
            rec["situation_id"] = _require_nonempty_str(item, "situation_id", item_label)
        validated.append(rec)

    return validated, seen_ids


def wilson_95_ci(k: int, n: int) -> Tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval for binomial proportion k/n."""
    if isinstance(k, bool) or isinstance(n, bool) or not isinstance(k, int) or not isinstance(n, int):
        raise ValueError("k and n must be integers")
    if n <= 0:
        raise ValueError("n must be > 0")
    if k < 0 or k > n:
        raise ValueError("k must satisfy 0 <= k <= n")

    p = float(k) / float(n)
    z2 = WILSON_Z_95 * WILSON_Z_95
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (WILSON_Z_95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))) / denom
    lower = 0.0 if k == 0 else max(0.0, center - half)
    upper = 1.0 if k == n else min(1.0, center + half)
    return (lower, upper)


def _resolve_authenticated_prereg_spec(
    payload: Mapping[str, Any],
    *,
    pinned_prereg_spec: Optional[Mapping[str, Any]],
    expected_prereg_sha256: Optional[str],
) -> Dict[str, Any]:
    if pinned_prereg_spec is not None:
        if expected_prereg_sha256 is None or not HEX64_RE.match(expected_prereg_sha256):
            raise GraderError("pinned_prereg_spec requires a valid 64-hex expected_prereg_sha256")
        spec = _validate_prereg_spec(
            pinned_prereg_spec, require_sha=False, label="prereg_spec_file"
        )
        spec["prereg_spec_sha256"] = expected_prereg_sha256
        if "prereg_spec" in payload:
            input_spec = _validate_prereg_spec(
                _require_mapping(payload, "prereg_spec", "root"),
                require_sha=True,
                label="prereg_spec",
            )
            if input_spec["prereg_spec_sha256"] != expected_prereg_sha256:
                raise GraderError(
                    "prereg_spec_sha256 mismatch against --prereg-spec-file: "
                    f"input={input_spec['prereg_spec_sha256']} file={expected_prereg_sha256}"
                )
            if _extract_threshold_fields(input_spec) != _extract_threshold_fields(spec):
                raise GraderError(
                    "input prereg_spec thresholds do not match pinned --prereg-spec-file"
                )
        return spec

    if expected_prereg_sha256 is None or not HEX64_RE.match(expected_prereg_sha256):
        raise GraderError(
            "external preregistration pin required: pass --prereg-spec-file or --prereg-spec-sha256"
        )
    input_spec = _validate_prereg_spec(
        _require_mapping(payload, "prereg_spec", "root"),
        require_sha=True,
        label="prereg_spec",
    )
    if input_spec["prereg_spec_sha256"] != expected_prereg_sha256:
        raise GraderError(
            "prereg_spec_sha256 mismatch against --prereg-spec-sha256: "
            f"input={input_spec['prereg_spec_sha256']} expected={expected_prereg_sha256}"
        )
    computed_sha = canonical_prereg_spec_sha256(_extract_threshold_fields(input_spec))
    if computed_sha != expected_prereg_sha256:
        raise GraderError(
            "canonical prereg_spec digest mismatch in SHA-only mode: "
            f"computed={computed_sha} expected={expected_prereg_sha256}"
        )
    return input_spec


def grade_q7_payload(
    payload: Mapping[str, Any],
    *,
    input_sha256: str,
    pinned_prereg_spec: Optional[Mapping[str, Any]] = None,
    expected_prereg_file_sha256: Optional[str] = None,
    clock_fn: Callable[[], str] = _utc_now_iso,
) -> Dict[str, Any]:
    """Validate and deterministically grade a Q7 evaluation input payload."""
    _reject_unknown_keys(payload, ALLOWED_ROOT_KEYS, "root")
    schema_version = _require_nonempty_str(payload, "schema_version", "root")
    if schema_version != INPUT_SCHEMA_VERSION:
        raise GraderError(
            f"unsupported schema_version: {schema_version!r} (expected {INPUT_SCHEMA_VERSION!r})"
        )

    spec = _resolve_authenticated_prereg_spec(
        payload,
        pinned_prereg_spec=pinned_prereg_spec,
        expected_prereg_sha256=expected_prereg_file_sha256,
    )

    n_choices = spec["n_choices"]
    exam_trials, exam_ids = _validate_trials(
        payload.get("exam_trials"), "exam_trials", n_choices, require_situation_id=False
    )
    shuffled_trials, _ = _validate_trials(
        payload.get("shuffled_trials"), "shuffled_trials", n_choices, require_situation_id=False
    )
    ood_trials, ood_ids = _validate_trials(
        payload.get("ood_trials"), "ood_trials", n_choices, require_situation_id=True
    )

    overlap_ids = sorted(exam_ids.intersection(ood_ids))
    if overlap_ids:
        raise GraderError(f"exam_trials and ood_trials share trial_id(s): {overlap_ids[:5]}")

    metrics = _require_mapping(payload, "metrics", "root")
    _reject_unknown_keys(metrics, ALLOWED_METRICS_KEYS, "metrics")
    post_ewc_plasticity = _require_finite_float(metrics, "post_ewc_plasticity_score", "metrics")
    if post_ewc_plasticity < 0.0:
        raise GraderError("metrics.post_ewc_plasticity_score must be >= 0.0")
    bio_time_sec = _require_finite_float(metrics, "bio_time_sec", "metrics")
    if bio_time_sec < 0.0:
        raise GraderError("metrics.bio_time_sec must be >= 0.0")
    wall_time_sec = _require_finite_float(metrics, "wall_time_sec", "metrics")
    if wall_time_sec < 0.0:
        raise GraderError("metrics.wall_time_sec must be >= 0.0")

    # Gate 1: Preregistered forced-choice exam
    n_exam = len(exam_trials)
    exam_correct = sum(1 for t in exam_trials if t["pred_choice"] == t["gold_choice"])
    exam_acc_frac = Fraction(exam_correct, n_exam)
    exam_accuracy = float(exam_acc_frac)
    gate1_reasons: List[str] = []
    if n_exam < spec["min_trials"]:
        gate1_reasons.append(f"n_trials={n_exam} < min_trials={spec['min_trials']}")
    if exam_acc_frac < Fraction(str(spec["pass_accuracy"])):
        gate1_reasons.append(
            f"exam_accuracy={exam_accuracy:.6f} < pass_accuracy={spec['pass_accuracy']:.6f}"
        )
    gate1_pass = len(gate1_reasons) == 0

    # Gate 2: Shuffled-label baseline control
    n_shuffled = len(shuffled_trials)
    shuffled_correct = sum(1 for t in shuffled_trials if t["pred_choice"] == t["gold_choice"])
    shuf_acc_frac = Fraction(shuffled_correct, n_shuffled)
    shuffled_accuracy = float(shuf_acc_frac)
    margin_frac = exam_acc_frac - shuf_acc_frac
    shuffled_margin = float(margin_frac)
    gate2_reasons: List[str] = []
    if n_shuffled < spec["min_shuffled_trials"]:
        gate2_reasons.append(
            f"n_shuffled_trials={n_shuffled} < min_shuffled_trials={spec['min_shuffled_trials']}"
        )
    if shuf_acc_frac > Fraction(str(spec["max_shuffled_accuracy"])):
        gate2_reasons.append(
            f"shuffled_accuracy={shuffled_accuracy:.6f} > "
            f"max_shuffled_accuracy={spec['max_shuffled_accuracy']:.6f}"
        )
    if margin_frac < Fraction(str(spec["min_shuffled_margin"])):
        gate2_reasons.append(
            f"shuffled_margin={shuffled_margin:.6f} < "
            f"min_shuffled_margin={spec['min_shuffled_margin']:.6f}"
        )
    gate2_pass = len(gate2_reasons) == 0

    # Gate 3: OOD generalization with pooled Wilson 95% CI
    n_ood = len(ood_trials)
    ood_correct = sum(1 for t in ood_trials if t["pred_choice"] == t["gold_choice"])
    ood_accuracy = float(ood_correct) / float(n_ood)
    ood_ci_low, ood_ci_high = wilson_95_ci(ood_correct, n_ood)

    by_situation: Dict[str, List[int]] = {}
    for t in ood_trials:
        sit = str(t["situation_id"])
        counts = by_situation.setdefault(sit, [0, 0])
        counts[0] += 1
        if t["pred_choice"] == t["gold_choice"]:
            counts[1] += 1
    per_situation: Dict[str, Dict[str, Any]] = {}
    for sit in sorted(by_situation.keys()):
        n_sit, c_sit = by_situation[sit]
        per_situation[sit] = {
            "n_trials": n_sit,
            "correct": c_sit,
            "accuracy": round(float(c_sit) / float(n_sit), 6),
        }

    gate3_reasons: List[str] = []
    if n_ood < spec["min_ood_trials"]:
        gate3_reasons.append(f"n_ood_trials={n_ood} < min_ood_trials={spec['min_ood_trials']}")
    if ood_ci_low < spec["min_ood_ci_low"]:
        gate3_reasons.append(
            f"ood_wilson95_ci_low={ood_ci_low:.6f} < min_ood_ci_low={spec['min_ood_ci_low']:.6f}"
        )
    gate3_pass = len(gate3_reasons) == 0

    # Gate 4: Post-EWC residual plasticity / rigidity + biological time budget
    gate4_reasons: List[str] = []
    if post_ewc_plasticity < spec["min_post_ewc_plasticity"]:
        gate4_reasons.append(
            f"post_ewc_plasticity_score={post_ewc_plasticity:.6f} < "
            f"min_post_ewc_plasticity={spec['min_post_ewc_plasticity']:.6f}"
        )
    if bio_time_sec > spec["max_bio_time_sec"]:
        gate4_reasons.append(
            f"bio_time_sec={bio_time_sec:.6f} > max_bio_time_sec={spec['max_bio_time_sec']:.6f}"
        )
    gate4_pass = len(gate4_reasons) == 0

    gates = {
        "gate1_forced_choice_exam": {
            "pass": gate1_pass,
            "n_trials": n_exam,
            "correct": exam_correct,
            "accuracy": round(exam_accuracy, 6),
            "threshold_min_trials": spec["min_trials"],
            "threshold_pass_accuracy": spec["pass_accuracy"],
            "reasons": gate1_reasons,
        },
        "gate2_shuffled_label_control": {
            "pass": gate2_pass,
            "n_trials": n_shuffled,
            "correct": shuffled_correct,
            "shuffled_accuracy": round(shuffled_accuracy, 6),
            "exam_minus_shuffled_margin": round(shuffled_margin, 6),
            "threshold_min_shuffled_trials": spec["min_shuffled_trials"],
            "threshold_max_shuffled_accuracy": spec["max_shuffled_accuracy"],
            "threshold_min_shuffled_margin": spec["min_shuffled_margin"],
            "reasons": gate2_reasons,
        },
        "gate3_ood_generalization": {
            "pass": gate3_pass,
            "n_trials": n_ood,
            "correct": ood_correct,
            "pooled_accuracy": round(ood_accuracy, 6),
            "wilson95_ci_low": round(ood_ci_low, 6),
            "wilson95_ci_high": round(ood_ci_high, 6),
            "threshold_min_ood_trials": spec["min_ood_trials"],
            "threshold_min_ood_ci_low": spec["min_ood_ci_low"],
            "per_situation": per_situation,
            "reasons": gate3_reasons,
        },
        "gate4_post_ewc_plasticity_and_budget": {
            "pass": gate4_pass,
            "post_ewc_plasticity_score": round(post_ewc_plasticity, 6),
            "threshold_min_post_ewc_plasticity": spec["min_post_ewc_plasticity"],
            "bio_time_sec": round(bio_time_sec, 6),
            "threshold_max_bio_time_sec": spec["max_bio_time_sec"],
            "wall_time_sec": round(wall_time_sec, 6),
            "reasons": gate4_reasons,
        },
    }

    failed_gates = [name for name, g in gates.items() if not g["pass"]]
    verdict = "PASS" if not failed_gates else "FAIL"

    return {
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "generated_at_utc": str(clock_fn()),
        "input_sha256": input_sha256,
        "prereg_spec_sha256": spec["prereg_spec_sha256"],
        "n_choices": n_choices,
        "verdict": verdict,
        "failed_gates": failed_gates,
        "gates": gates,
    }


def _check_output_not_on_emmc(
    out_path: Path,
    *,
    emmc_dev: str,
    sys_block_root: Path,
    require_emmc_check: bool,
) -> None:
    if not emmc_dev or "/" in emmc_dev or "\\" in emmc_dev or emmc_dev in (".", ".."):
        raise GraderError(f"invalid --emmc-dev device name: {emmc_dev!r}")
    emmc_dev_file = sys_block_root / emmc_dev / "dev"
    if not emmc_dev_file.exists():
        if require_emmc_check:
            raise GraderError(f"eMMC device descriptor missing under {sys_block_root}: {emmc_dev}")
        return
    try:
        forbidden_major = read_block_major(sys_block_root, emmc_dev)
        verify_paths_not_on_device_major(
            (out_path.parent,),
            forbidden_major,
            required_paths=(out_path.parent,),
        )
    except (ValueError, RuntimeError, OSError) as exc:
        raise GraderError(f"output path failed eMMC guard: {exc}") from exc


def _ensure_dest_writable_regular_or_absent(dest: Path, label: str) -> None:
    try:
        validate_no_tmp_and_no_symlink(dest, label)
    except ValueError as exc:
        raise GraderError(str(exc)) from exc
    parent = dest.parent
    if not parent.exists() or not parent.is_dir():
        raise GraderError(f"{label} parent directory does not exist: {parent}")
    try:
        st = os.lstat(str(dest))
    except FileNotFoundError:
        return
    except OSError as exc:
        raise GraderError(f"failed to stat {label} ({dest}): {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise GraderError(f"{label} target exists and is not a regular file: {dest}")


def _write_temp_file_0644(dest: Path, data: bytes, label: str) -> Path:
    tmp_path = dest.parent / f".{dest.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}"
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    fd: Optional[int] = None
    created_tmp = False
    try:
        fd = os.open(str(tmp_path), flags, 0o644)
        created_tmp = True
        os.fchmod(fd, 0o644)
        view = memoryview(data)
        written = 0
        while written < len(data):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write")
            written += n
        os.fsync(fd)
        os.close(fd)
        fd = None
        return tmp_path
    except OSError as exc:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if created_tmp:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise GraderError(f"failed to stage {label} ({dest}): {exc}") from exc


def _write_pair_0644(
    out_path: Path,
    report_bytes: bytes,
    sidecar_path: Path,
    sidecar_bytes: bytes,
) -> None:
    """Stage and fsync both report and sidecar before committing; best-effort cleanup on failure."""
    _ensure_dest_writable_regular_or_absent(out_path, "output")
    _ensure_dest_writable_regular_or_absent(sidecar_path, "output_sidecar")
    out_existed = out_path.exists()
    sidecar_existed = sidecar_path.exists()
    tmp_out: Optional[Path] = None
    tmp_sidecar: Optional[Path] = None
    replaced_out = False
    replaced_sidecar = False
    try:
        tmp_out = _write_temp_file_0644(out_path, report_bytes, "output")
        tmp_sidecar = _write_temp_file_0644(sidecar_path, sidecar_bytes, "output_sidecar")
        os.replace(str(tmp_out), str(out_path))
        tmp_out = None
        replaced_out = True
        os.replace(str(tmp_sidecar), str(sidecar_path))
        tmp_sidecar = None
        replaced_sidecar = True
        dir_flags = (
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        dir_fd = os.open(str(out_path.parent), dir_flags)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except (OSError, GraderError) as exc:
        for leftover in (tmp_out, tmp_sidecar):
            if leftover is not None:
                try:
                    leftover.unlink()
                except OSError:
                    pass
        if replaced_out and not out_existed:
            try:
                out_path.unlink()
            except OSError:
                pass
        if replaced_sidecar and not sidecar_existed:
            try:
                sidecar_path.unlink()
            except OSError:
                pass
        if isinstance(exc, GraderError):
            raise
        raise GraderError(f"failed to commit output pair ({out_path}): {exc}") from exc


def _format_canonical_json_bytes(report: Mapping[str, Any]) -> bytes:
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    return text.encode("utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deterministic mechanical Q7 code grader (4 mandatory Go/No-Go gates)."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to Q7 evaluation input JSON (regular file, no /tmp, no symlinks).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output report JSON path (also writes <output>.sha256 sidecar).",
    )
    parser.add_argument(
        "--prereg-spec-file",
        default=None,
        help="Preregistered spec JSON file whose parsed thresholds and SHA-256 govern grading.",
    )
    parser.add_argument(
        "--prereg-spec-sha256",
        default=None,
        help="Explicit 64-hex SHA-256 pin (file digest if --prereg-spec-file given, else canonical spec digest).",
    )
    parser.add_argument(
        "--emmc-dev",
        default=DEFAULT_EMMC_DEV,
        help=f"Block device name treated as forbidden eMMC (default: {DEFAULT_EMMC_DEV}).",
    )
    parser.add_argument(
        "--sys-block-root",
        default=DEFAULT_SYS_BLOCK_ROOT,
        help=f"sysfs block root for eMMC major lookup (default: {DEFAULT_SYS_BLOCK_ROOT}).",
    )
    parser.add_argument(
        "--require-emmc-check",
        action="store_true",
        help="Fail closed if --sys-block-root/--emmc-dev/dev does not exist (default behavior).",
    )
    parser.add_argument(
        "--allow-missing-emmc-dev",
        action="store_true",
        help="Explicit off-target opt-out when --sys-block-root/--emmc-dev/dev does not exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate and print canonical report JSON to stdout without writing files.",
    )
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    clock_fn: Callable[[], str] = _utc_now_iso,
) -> int:
    parser = build_arg_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_ERROR

    try:
        input_path = _validate_path_string(args.input, "input")
        raw_bytes = read_regular_file_bytes_nofollow(input_path, "input")
        input_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GraderError(f"input file is not valid UTF-8: {exc}") from exc
        payload = loads_strict_json(raw_text, "input")

        prereg_path: Optional[Path] = None
        pinned_prereg_spec: Optional[Dict[str, Any]] = None
        expected_prereg_sha: Optional[str] = None
        if args.prereg_spec_file is not None:
            prereg_path = _validate_path_string(args.prereg_spec_file, "prereg_spec_file")
            prereg_bytes = read_regular_file_bytes_nofollow(prereg_path, "prereg_spec_file")
            expected_prereg_sha = hashlib.sha256(prereg_bytes).hexdigest()
            try:
                prereg_text = prereg_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise GraderError(f"prereg_spec_file is not valid UTF-8: {exc}") from exc
            pinned_prereg_spec = loads_strict_json(prereg_text, "prereg_spec_file")

        if args.prereg_spec_sha256 is not None:
            cli_sha = str(args.prereg_spec_sha256).strip().lower()
            if not HEX64_RE.match(cli_sha):
                raise GraderError(
                    f"--prereg-spec-sha256 must be 64 lowercase hex chars: {args.prereg_spec_sha256!r}"
                )
            if expected_prereg_sha is not None and expected_prereg_sha != cli_sha:
                raise GraderError(
                    f"--prereg-spec-sha256 ({cli_sha}) mismatches --prereg-spec-file ({expected_prereg_sha})"
                )
            expected_prereg_sha = cli_sha
        if expected_prereg_sha is None:
            raise GraderError(
                "external preregistration pin required: pass --prereg-spec-file or --prereg-spec-sha256"
            )

        out_path: Optional[Path] = None
        sidecar_path: Optional[Path] = None
        if args.output is not None and not args.dry_run:
            out_path = _validate_path_string(args.output, "output")
            sidecar_path = Path(f"{out_path}.sha256")
            _validate_path_string(str(sidecar_path), "output_sidecar")
            protected: List[Tuple[str, Path]] = [("--input", input_path)]
            if prereg_path is not None:
                protected.append(("--prereg-spec-file", prereg_path))
            _check_no_path_collision(out_path, "--output", protected)
            _check_no_path_collision(sidecar_path, "--output sidecar", protected)
            if not out_path.parent.exists() or not out_path.parent.is_dir():
                raise GraderError(f"output parent directory does not exist: {out_path.parent}")
            sys_block_root = Path(args.sys_block_root)
            require_emmc = True if args.require_emmc_check else (not bool(args.allow_missing_emmc_dev))
            _check_output_not_on_emmc(
                out_path,
                emmc_dev=args.emmc_dev,
                sys_block_root=sys_block_root,
                require_emmc_check=require_emmc,
            )

        report = grade_q7_payload(
            payload,
            input_sha256=input_sha256,
            pinned_prereg_spec=pinned_prereg_spec,
            expected_prereg_file_sha256=expected_prereg_sha,
            clock_fn=clock_fn,
        )
        report_bytes = _format_canonical_json_bytes(report)
        report_sha256 = hashlib.sha256(report_bytes).hexdigest()

        if out_path is not None and sidecar_path is not None:
            sidecar_bytes = f"{report_sha256}  {out_path.name}\n".encode("utf-8")
            _write_pair_0644(out_path, report_bytes, sidecar_path, sidecar_bytes)
        else:
            sys.stdout.write(report_bytes.decode("utf-8"))
            sys.stdout.flush()

        return EXIT_OK if report["verdict"] == "PASS" else EXIT_FAIL
    except GraderError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        sys.stderr.flush()
        return EXIT_ERROR
    except Exception as exc:
        sys.stderr.write(f"ERROR: unexpected grader failure: {exc}\n")
        sys.stderr.flush()
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
