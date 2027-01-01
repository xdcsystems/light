#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fail-closed pre-capture manifest validator for Exp B, Exp C2, and Exp D (K-54 Task 3)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import secrets
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

EXIT_OK = 0
EXIT_INTERNAL_ERROR = 1
EXIT_USAGE_ERROR = 2
EXIT_GATE_FAIL = 3

REQUIRED_C2_STRATA = ("<0.35s", "0.35..0.55s", ">0.55s")
REQUIRED_C2_CONTROLS = ("silence", "white_noise", "pure_tone")
ALLOWED_LICENSES = frozenset({"apache-2.0", "mit"})
RND_PERMITTED_ENCODERS = {"mhubert-147": "cc-by-nc-sa-4.0"}
FORBIDDEN_ENCODER_RE = re.compile(r"(whisper|wavlm)", re.IGNORECASE)
XFADE4_RE = re.compile(r"xfade[-_ ]?4", re.IGNORECASE)
SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}")


def _is_bool(v: Any) -> bool:
    return isinstance(v, bool)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(float(v))
    except OverflowError:
        return False


def _non_empty_str(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _reject_const(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {tok}")


def _reject_dup_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key rejected: {k}")
        out[k] = v
    return out


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def reject_symlink_path(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink path: {path}")
    for parent in path.parents:
        if parent.is_symlink():
            raise ValueError(f"Refusing symlink ancestor: {parent}")


def read_regular_file_bytes(path: Path) -> bytes:
    reject_symlink_path(path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Not a regular file: {path}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return fh.read()
    finally:
        if fd >= 0:
            os.close(fd)


def atomic_write_json_0644(dest: Path, content: str) -> None:
    reject_symlink_path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = content.encode("utf-8")
    tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(str(tmp), flags, 0o644)
    try:
        os.fchmod(fd, 0o644)
        view = memoryview(raw)
        written = 0
        while written < len(raw):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("Short write")
            written += n
        os.fsync(fd)
        os.close(fd)
        fd = -1
        if dest.is_symlink():
            raise ValueError(f"Refusing symlink destination: {dest}")
        os.replace(str(tmp), str(dest))
    except Exception:
        if fd >= 0:
            os.close(fd)
        if tmp.exists():
            tmp.unlink()
        raise
    dfd = os.open(
        str(dest.parent),
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
    )
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def compute_canonical_manifest_sha256(manifest: Dict[str, Any]) -> str:
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _err(errors: List[Dict[str, str]], code: str, detail: str) -> None:
    errors.append({"code": code, "detail": detail})


def validate_exp_b(m: Dict[str, Any]) -> Tuple[List[Dict[str, str]], List[str]]:
    errs: List[Dict[str, str]] = []
    if not (_is_int(m.get("speaker_count")) and m["speaker_count"] == 1):
        _err(errs, "exp_b_speaker_count", "speaker_count must be == 1")
    if not (_is_int(m.get("word_count")) and m["word_count"] >= 60):
        _err(errs, "exp_b_word_count", "word_count must be >= 60")
    if not (_is_int(m.get("minimal_pair_count")) and m["minimal_pair_count"] >= 10):
        _err(errs, "exp_b_minimal_pair_count", "minimal_pair_count must be >= 10")

    sr = m.get("sample_rate_hz")
    resampler = m.get("resampler_id")
    if not (_is_int(sr) and sr in (24000, 48000)):
        _err(errs, "exp_b_sample_rate", "sample_rate_hz must be 24000 or 48000")
    elif sr == 48000:
        if not _non_empty_str(resampler) or "boxcar" in str(resampler).lower():
            _err(errs, "exp_b_resampler_id", "48000 Hz requires non-boxcar resampler_id")
    if _non_empty_str(resampler) and "boxcar" in str(resampler).lower():
        _err(errs, "exp_b_boxcar_forbidden", "boxcar resampler is forbidden")

    if not (_is_bool(m.get("agc_enabled")) and m["agc_enabled"] is False):
        _err(errs, "exp_b_agc_enabled", "agc_enabled must be false")
    if not (_is_bool(m.get("lossy_codec")) and m["lossy_codec"] is False):
        _err(errs, "exp_b_lossy_codec", "lossy_codec must be false")
    pk = m.get("max_peak_abs")
    if not (_is_num(pk) and 0.0 <= float(pk) < 0.99):
        _err(errs, "exp_b_max_peak_abs", "max_peak_abs must be in [0.0, 0.99)")

    amp = m.get("active_mask_policy")
    if not (_non_empty_str(amp) or (isinstance(amp, dict) and len(amp) > 0)):
        _err(errs, "exp_b_active_mask_policy", "active_mask_policy is required")
    if not (_is_bool(m.get("phase_align_enabled")) and m["phase_align_enabled"] is True):
        _err(errs, "exp_b_phase_align", "phase_align_enabled must be true")

    xf = m.get("xfade_frames")
    xf_vals = [xf] if _is_int(xf) else (xf if isinstance(xf, list) and len(xf) > 0 else None)
    if xf_vals is None or not all(_is_int(v) and v in (0, 1, 2) for v in xf_vals):
        _err(errs, "exp_b_xfade_frames", "xfade_frames must be in {0, 1, 2} (xfade_4 forbidden)")
    prof = str(m.get("xfade_profile", ""))
    if XFADE4_RE.search(prof):
        _err(errs, "exp_b_xfade4_forbidden", "xfade_4 profile is forbidden")
    if "manifest_sha256" in m:
        pinned = m.get("manifest_sha256")
        computed = compute_canonical_manifest_sha256(m)
        if not (_non_empty_str(pinned) and SHA256_HEX_RE.fullmatch(str(pinned)) and pinned == computed):
            _err(errs, "exp_b_manifest_sha256", "optional manifest_sha256 does not match canonical hash")
    return errs, []


def validate_exp_c2(m: Dict[str, Any]) -> Tuple[List[Dict[str, str]], List[str]]:
    errs: List[Dict[str, str]] = []
    if not (_is_int(m.get("new_speaker_count")) and m["new_speaker_count"] >= 24):
        _err(errs, "exp_c2_new_speaker_count", "new_speaker_count must be >= 24")

    strata = m.get("duration_strata_quotas")
    if not isinstance(strata, dict):
        _err(errs, "exp_c2_strata_missing", "duration_strata_quotas object required")
    else:
        for k in REQUIRED_C2_STRATA:
            if not (_is_int(strata.get(k)) and strata[k] > 0):
                _err(errs, f"exp_c2_stratum_{k}", f"stratum {k} must have quota > 0")

    ctrls = m.get("controls")
    if not isinstance(ctrls, list):
        _err(errs, "exp_c2_controls_missing", "controls list required")
    else:
        norm = {str(c).strip().lower() for c in ctrls if isinstance(c, str)}
        for req in REQUIRED_C2_CONTROLS:
            if req not in norm:
                _err(errs, f"exp_c2_control_{req}", f"missing mandatory control: {req}")

    encs = m.get("encoders")
    if not isinstance(encs, list) or len(encs) == 0:
        _err(errs, "exp_c2_encoders_missing", "non-empty encoders list required")
    else:
        for idx, enc in enumerate(encs):
            if not isinstance(enc, dict) or not _non_empty_str(enc.get("name")) or not _non_empty_str(enc.get("license")):
                _err(errs, f"exp_c2_encoder_schema_{idx}", "encoder must have non-empty name and license")
                continue
            name = str(enc["name"]).strip()
            lic = str(enc["license"]).strip().lower()
            for fld in ("name", "model_id", "repo", "checkpoint"):
                fval = enc.get(fld)
                if _non_empty_str(fval) and FORBIDDEN_ENCODER_RE.search(str(fval)):
                    _err(errs, "exp_c2_forbidden_encoder", f"forbidden encoder rejected in {fld}: {fval}")
                    break
            rnd_lic = RND_PERMITTED_ENCODERS.get(name.lower())
            is_rnd_ok = (rnd_lic is not None) and (lic == rnd_lic) and (enc.get("reference_only") is True)
            if (lic not in ALLOWED_LICENSES) and (not is_rnd_ok):
                _err(
                    errs,
                    "exp_c2_forbidden_license",
                    f"license must be Apache-2.0 or MIT (or reference_only R&D mHuBERT-147 CC-BY-NC-SA-4.0), got: {lic}",
                )
    if "manifest_sha256" in m:
        pinned = m.get("manifest_sha256")
        computed = compute_canonical_manifest_sha256(m)
        if not (_non_empty_str(pinned) and SHA256_HEX_RE.fullmatch(str(pinned)) and pinned == computed):
            _err(errs, "exp_c2_manifest_sha256", "optional manifest_sha256 does not match canonical hash")
    return errs, []


def validate_exp_d(m: Dict[str, Any], check_final_accept: bool) -> Tuple[List[Dict[str, str]], List[str]]:
    errs: List[Dict[str, str]] = []
    warns: List[str] = []
    if not (_is_int(m.get("object_count")) and m["object_count"] >= 20):
        _err(errs, "exp_d_object_count", "object_count must be >= 20")
    if not (_is_int(m.get("clips_per_object")) and m["clips_per_object"] >= 8):
        _err(errs, "exp_d_clips_per_object", "clips_per_object must be >= 8")
    if not (_is_int(m.get("sessions_per_similar_object")) and m["sessions_per_similar_object"] >= 15):
        _err(errs, "exp_d_similar_sessions", "sessions_per_similar_object must be >= 15")
    if not (_is_int(m.get("background_change_count")) and m["background_change_count"] >= 2):
        _err(errs, "exp_d_background_changes", "background_change_count must be >= 2")
    source = m.get("capture_source", "hardware_camera")
    if not isinstance(source, str) or source not in ("hardware_camera", "internet_clips"):
        _err(errs, "exp_d_capture_source", "capture_source must be hardware_camera or internet_clips")
    elif source == "internet_clips":
        if not (_is_bool(m.get("camera_preflight_passed")) and m["camera_preflight_passed"] is True):
            _err(errs, "exp_d_camera_preflight", "internet_clips requires camera_preflight_passed == true")
        if "exposure_ms" in m and m["exposure_ms"] is not None:
            _err(errs, "exp_d_fabricated_exposure", "exposure_ms must not be fabricated for internet_clips")
    else:
        if not (_is_bool(m.get("auto_exposure_disabled")) and m["auto_exposure_disabled"] is True):
            _err(errs, "exp_d_auto_exposure", "auto_exposure_disabled must be true")
        exp_ms = m.get("exposure_ms")
        if not (_is_num(exp_ms) and 0.0 < float(exp_ms) <= 30.0):
            _err(errs, "exp_d_exposure_ms", "exposure_ms must be in (0, 30.0]")

    pinned = m.get("manifest_sha256")
    computed = compute_canonical_manifest_sha256(m)
    if not (_non_empty_str(pinned) and SHA256_HEX_RE.fullmatch(str(pinned)) and pinned == computed):
        _err(errs, "exp_d_manifest_sha256", "manifest_sha256 missing or does not match canonical hash")

    if not (_is_bool(m.get("neon_signoff_required")) and m["neon_signoff_required"] is True):
        _err(errs, "exp_d_neon_signoff_required", "neon_signoff_required must be true")
    status = m.get("neon_signoff_status")
    if check_final_accept:
        if status != "APPROVED":
            _err(errs, "exp_d_neon_signoff_status", "neon_signoff_status must be APPROVED under --check-final-accept")
    elif status == "PENDING":
        warns.append("neon_signoff_pending:PENDING")
    elif status != "APPROVED":
        _err(errs, "exp_d_neon_signoff_status", "neon_signoff_status must be APPROVED or PENDING")
    return errs, warns


def make_dry_run_fixture(experiment: str) -> Dict[str, Any]:
    if experiment == "exp_b":
        return {
            "speaker_count": 1,
            "word_count": 64,
            "minimal_pair_count": 12,
            "sample_rate_hz": 24000,
            "agc_enabled": False,
            "lossy_codec": False,
            "max_peak_abs": 0.91,
            "active_mask_policy": "vad_energy_minus35dbfs",
            "phase_align_enabled": True,
            "xfade_frames": [0, 1, 2],
        }
    if experiment == "exp_c2":
        return {
            "new_speaker_count": 24,
            "duration_strata_quotas": {"<0.35s": 80, "0.35..0.55s": 80, ">0.55s": 80},
            "controls": ["silence", "white_noise", "pure_tone"],
            "encoders": [
                {"name": "DistilHuBERT-L2", "license": "Apache-2.0"},
                {"name": "HuBERT-base-L6", "license": "Apache-2.0"},
            ],
        }
    if experiment != "exp_d":
        raise ValueError(f"Unsupported experiment: {experiment}")
    d: Dict[str, Any] = {
        "object_count": 20,
        "clips_per_object": 8,
        "sessions_per_similar_object": 15,
        "background_change_count": 2,
        "auto_exposure_disabled": True,
        "exposure_ms": 20.0,
        "neon_signoff_required": True,
        "neon_signoff_status": "APPROVED",
    }
    d["manifest_sha256"] = compute_canonical_manifest_sha256(d)
    return d


def run_preflight(
    experiment: str,
    input_path: Optional[Path],
    output_path: Optional[Path],
    dry_run: bool,
    check_final_accept: bool,
    *,
    read_bytes_fn: Callable[[Path], bytes] = read_regular_file_bytes,
    write_json_fn: Callable[[Path, str], None] = atomic_write_json_0644,
    now_fn: Callable[[], str] = _utc_now_iso,
) -> Tuple[int, Dict[str, Any]]:
    if not dry_run and input_path is None:
        raise ValueError("--input is required when --dry-run is not set")
    if input_path is not None:
        raw = read_bytes_fn(input_path)
        manifest = json.loads(raw.decode("utf-8"), parse_constant=_reject_const, object_pairs_hook=_reject_dup_keys)
        if not isinstance(manifest, dict):
            raise ValueError("Manifest root must be a JSON object")
        raw_sha = hashlib.sha256(raw).hexdigest()
    else:
        manifest = make_dry_run_fixture(experiment)
        raw_sha = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()

    if experiment == "exp_b":
        errs, warns = validate_exp_b(manifest)
    elif experiment == "exp_c2":
        errs, warns = validate_exp_c2(manifest)
    elif experiment == "exp_d":
        errs, warns = validate_exp_d(manifest, check_final_accept)
    else:
        raise ValueError(f"Unsupported experiment: {experiment}")

    report: Dict[str, Any] = {
        "schema_version": "capture_plan_preflight_v1",
        "experiment": experiment,
        "status": "PASS" if not errs else "NO_GO",
        "dry_run": bool(dry_run),
        "check_final_accept": bool(check_final_accept),
        "timestamp_utc": now_fn(),
        "raw_file_sha256": raw_sha,
        "manifest_sha256": compute_canonical_manifest_sha256(manifest),
        "error_count": len(errs),
        "errors": errs,
        "warnings": warns,
    }
    if output_path is not None:
        if write_json_fn is atomic_write_json_0644:
            reject_symlink_path(output_path)
        if not dry_run:
            write_json_fn(output_path, json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return (EXIT_OK if not errs else EXIT_GATE_FAIL), report


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    read_bytes_fn: Callable[[Path], bytes] = read_regular_file_bytes,
    write_json_fn: Callable[[Path, str], None] = atomic_write_json_0644,
    now_fn: Callable[[], str] = _utc_now_iso,
    stdout: Any = None,
) -> int:
    out = sys.stdout if stdout is None else stdout
    parser = argparse.ArgumentParser(description="Aurora Bio-AI pre-capture manifest preflight (Exp B, C2, D)")
    parser.add_argument("--experiment", required=True, choices=("exp_b", "exp_c2", "exp_d"))
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-final-accept", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return EXIT_USAGE_ERROR if exc.code != 0 else EXIT_OK
    try:
        rc, report = run_preflight(
            args.experiment,
            args.input,
            args.output,
            args.dry_run,
            args.check_final_accept,
            read_bytes_fn=read_bytes_fn,
            write_json_fn=write_json_fn,
            now_fn=now_fn,
        )
        out.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return rc
    except ValueError as exc:
        out.write(json.dumps({"experiment": args.experiment, "status": "USAGE_ERROR", "error": str(exc)}) + "\n")
        return EXIT_USAGE_ERROR
    except OSError as exc:
        out.write(json.dumps({"experiment": args.experiment, "status": "INTERNAL_ERROR", "error": str(exc)}) + "\n")
        return EXIT_INTERNAL_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
