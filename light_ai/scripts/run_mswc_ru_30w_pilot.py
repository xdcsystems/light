#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline MSWC-ru 30-word pilot of Experiment C2 (W2-1).

Scans (or takes a candidates CSV for) a local 16 kHz PCM16 WAV tree, packs it with pack_speech_00c2_manifest.py, runs the
real `speech_00c2_hearing_bench.py --manifest` CLI and writes a deterministic pilot_summary.json. No network access.

Exit codes: 0 PASS, 1 other verdict, 2 bad input or contract violation.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import pack_speech_00c2_manifest as PACKER  # noqa: E402
import speech_00c2_hearing_bench as BENCH  # noqa: E402

PILOT_WORDS = 30
DECISIVE_ENCODERS = ("distilhubert", "hubert_base")
REFERENCE_ENCODERS = ("mhubert_147",)
CONTROL_TYPES = ("silence", "white_noise", "pure_tone")
BENCH_OUTPUTS = ("pilot_summary.json", "exp_c2_summary.json", "exp_c2_predictions.jsonl", "exp_c2_predictions.sha256")


def _parse_encoders(raw: str) -> List[str]:
    names = [x.strip() for x in raw.split(",") if x.strip()]
    banned = [x for x in names if x not in DECISIVE_ENCODERS + REFERENCE_ENCODERS]
    if banned:
        raise ValueError(f"encoders not allowed in the pilot: {banned}")
    if any(x not in names for x in DECISIVE_ENCODERS):
        raise ValueError(f"the pilot requires both decisive encoders: {list(DECISIVE_ENCODERS)}")
    return names


def _check_words(manifest_csv: Path) -> None:
    items, _ = BENCH.load_c2_manifest_csv(manifest_csv)
    words = {x.word_id for x in items}
    heldout = {x.word_id for x in items if x.split == "heldout"}
    if len(words) != PILOT_WORDS or len(heldout) != PILOT_WORDS:
        raise ValueError(f"the pilot needs exactly {PILOT_WORDS} words, got {len(words)} (heldout {len(heldout)})")


def build_pilot_summary(report: Dict[str, Any], encoders: Sequence[str]) -> Dict[str, Any]:
    """Seed-aggregated primary-geometry rows of one bench report; no paths or timestamps."""
    primary = report["primary_geometry"]
    rows: Dict[str, Any] = {}
    for name in encoders:
        cells = [c for c in report["cells"] if c["encoder"] == name and c["sdr_geometry"] == primary]
        real = [c for c in cells if not c["shuffled_labels"]]
        shuffled = [c for c in cells if c["shuffled_labels"]]
        ref = report["reference_status"].get(name)
        row: Dict[str, Any] = {
            "reference_only": name in REFERENCE_ENCODERS,
            "status": ref["status"] if ref else "OK",
            "status_reason": ref["reason"] if ref else "",
        }
        if real and shuffled:
            row.update({
                "top1": round(sum(c["overall_top1"] for c in real) / len(real), 6),
                "worst_speaker_acc": min(c["worst_speaker_acc"] for c in real),
                "jaccard_same": round(sum(c["jaccard_same_mean"] for c in real) / len(real), 6),
                "sdr_gap": round(sum(c["sdr_gap"] for c in real) / len(real), 6),
                "shuffled_top1_max": max(c["overall_top1"] for c in shuffled),
            })
        rows[name] = row
    return {
        "schema_version": "mswc_ru_30w_pilot_v1",
        "verdict": report["verdict"], "verdict_reasons": report["verdict_reasons"],
        "manifest_sha256": report["manifest"]["manifest_sha256"],
        "heldout_speakers": report["manifest"]["heldout_speakers"],
        "heldout_utts": report["manifest"]["heldout_utts"],
        "primary_geometry": primary, "vad_source": report["vad_source"], "seeds": report["seeds"],
        "encoders": rows,
    }


def run_pilot(args: argparse.Namespace) -> int:
    encoders = _parse_encoders(args.encoders)
    guard: Dict[str, Any] = {
        "sys_block_root": args.sys_block_root, "emmc_dev": args.emmc_dev,
        "allow_missing_emmc_dev": args.allow_missing_emmc_dev,
    }
    out_dir = args.output_dir
    PACKER._validate_output_path(out_dir, "output_dir", **guard)
    out_dir.mkdir(parents=True, exist_ok=True)
    # A failed rerun must not leave the previous verdict behind.
    for name in BENCH_OUTPUTS:
        if (out_dir / name).exists():
            (out_dir / name).unlink()

    candidates = args.candidates_csv
    if candidates is None:
        candidates = out_dir / "candidates.csv"
        PACKER.scan_wav_dir_to_candidates(
            args.wav_dir, candidates, default_license_spdx=args.license_spdx,
            speaker_map_json=args.speaker_map_json, exp_c_manifest_csv=args.exp_c_manifest,
            derive_session_ids=args.derive_session_ids, **guard,
        )
    manifest = out_dir / "speech_00c2_manifest.csv"
    packed = PACKER.pack_c2_manifest(
        candidates, manifest, wav_root=args.wav_dir, exp_c_manifest_csv=args.exp_c_manifest,
        derive_session_ids=args.derive_session_ids, **guard,
    )
    _check_words(manifest)
    missing = [t for t in CONTROL_TYPES if packed["negative_controls_by_type"].get(t, 0) < 1]
    if missing:
        raise ValueError(f"missing negative controls: {missing}")

    cmd = [
        sys.executable, "-I", str(SCRIPT_DIR / "speech_00c2_hearing_bench.py"),
        "--manifest", str(manifest), "--ssl-features-dir", str(args.ssl_features_dir), "--wav-root", str(args.wav_dir),
        "--output-dir", str(out_dir), "--encoders", ",".join(encoders), "--seeds", args.seeds,
        "--primary-geometry", BENCH.DEFAULT_PRIMARY_GEOMETRY,
    ]
    if any(x in REFERENCE_ENCODERS for x in encoders):
        cmd.append("--allow-reference")
    proc = subprocess.run(cmd, check=False)
    if proc.returncode not in (0, 1):
        raise ValueError(f"bench failed with exit code {proc.returncode}")

    report = json.loads((out_dir / "exp_c2_summary.json").read_text(encoding="utf-8"))
    summary = build_pilot_summary(report, encoders)
    buf = io.StringIO()
    json.dump(summary, buf, indent=2, sort_keys=True, allow_nan=False)
    PACKER.atomic_write_bytes(out_dir / "pilot_summary.json", (buf.getvalue() + "\n").encode("utf-8"), **guard)
    return proc.returncode


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MSWC-ru 30-word offline pilot of Experiment C2")
    p.add_argument("--wav-dir", required=True, type=Path, help="Local NVMe 16 kHz mono PCM16 WAV tree")
    p.add_argument("--ssl-features-dir", required=True, type=Path, help="Directory with <encoder>.json features")
    p.add_argument("--output-dir", required=True, type=Path, help="NVMe output directory (never /tmp or eMMC)")
    p.add_argument("--candidates-csv", type=Path, default=None, help="Use instead of scanning --wav-dir")
    p.add_argument("--speaker-map-json", type=Path, default=None, help="speaker_id -> gender_timbre map for the scan")
    p.add_argument("--license-spdx", default="CC-BY-4.0", help="License of scanned clips (MSWC is CC-BY-4.0)")
    p.add_argument("--exp-c-manifest", type=Path, default=None, help="Exhausted Exp C manifest to exclude")
    p.add_argument("--derive-session-ids", action="store_true", help="Per-speaker ids instead of the corpus session labels")
    p.add_argument("--encoders", default=",".join(DECISIVE_ENCODERS), help="mhubert_147 may be added as reference")
    p.add_argument("--seeds", default=",".join(str(s) for s in BENCH.DEFAULT_SEEDS))
    p.add_argument("--emmc-dev", default=PACKER.DEFAULT_EMMC_DEV)
    p.add_argument("--sys-block-root", type=Path, default=Path("/sys/block"))
    p.add_argument("--allow-missing-emmc-dev", action="store_true", help="Off-target opt-out if eMMC sysfs is missing")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        return run_pilot(args)
    except (ValueError, OSError, csv.Error) as exc:
        sys.stderr.write(f"run_mswc_ru_30w_pilot: error: {exc}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
