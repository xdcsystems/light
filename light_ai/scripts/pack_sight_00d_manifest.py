#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pack per-clip JSON records from vision_foa_feature_dump into a 00d manifest JSON."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Set


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def safe_sample_json_path(out_dir: Path, sample_id: str) -> Path:
    if not sample_id or "/" in sample_id or "\\" in sample_id or sample_id in (".", "..") or ".." in sample_id:
        raise ValueError(f"unsafe sample_id for output filename: {sample_id!r}")
    out_json = out_dir / f"{sample_id}.json"
    if out_json.resolve().parent != out_dir.resolve():
        raise ValueError(f"sample_id escapes output directory: {sample_id!r}")
    return out_json


def require_nonempty_str(mapping: Dict[str, Any], key: str, ctx: str) -> str:
    if key not in mapping:
        raise ValueError(f"{ctx}: missing required key '{key}'")
    val = mapping[key]
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{ctx}: '{key}' must be a non-empty string")
    return val


def validate_bbox_dict(val: Any, key: str, ctx: str) -> None:
    if not isinstance(val, dict):
        raise ValueError(f"{ctx}: '{key}' must be a JSON object")
    for coord in ("x", "y", "w", "h"):
        if coord not in val:
            raise ValueError(f"{ctx}: '{key}.{coord}' missing")
        num = val[coord]
        if isinstance(num, bool) or not isinstance(num, (int, float)) or not math.isfinite(float(num)):
            raise ValueError(f"{ctx}: '{key}.{coord}' must be a finite number")
    if float(val["w"]) <= 0.0 or float(val["h"]) <= 0.0:
        raise ValueError(f"{ctx}: '{key}' must have positive w and h")


def register_unique_ids(sample_id: str, clip_id: str, seen_samples: Set[str], seen_clips: Set[str], ctx: str) -> None:
    if sample_id in seen_samples:
        raise ValueError(f"{ctx}: duplicate sample_id {sample_id!r}")
    if clip_id in seen_clips:
        raise ValueError(f"{ctx}: duplicate clip_id {clip_id!r}")
    seen_samples.add(sample_id)
    seen_clips.add(clip_id)


def run_dumper_for_row(
    dumper_bin: str,
    row: Dict[str, Any],
    rknn_path: str,
    p4_idx: int,
    p5_idx: int,
    out_dir: Path,
) -> Path:
    sample_id = require_nonempty_str(row, "sample_id", "clip-index row")
    object_id = require_nonempty_str(row, "object_id", f"clip-index row {sample_id}")
    clip_id = require_nonempty_str(row, "clip_id", f"clip-index row {sample_id}")
    video_path = require_nonempty_str(row, "video_path", f"clip-index row {sample_id}")
    out_json = safe_sample_json_path(out_dir, sample_id)
    raw_cls = row.get("coco_cls", -1)
    coco_cls = -1 if raw_cls is None else int(raw_cls)
    cmd: List[str] = [
        dumper_bin,
        "--video",
        video_path,
        "--sample-id",
        sample_id,
        "--object-id",
        object_id,
        "--clip-id",
        clip_id,
        "--session-id",
        str(row.get("session_id") or clip_id),
        "--group",
        str(row.get("group", "coco")),
        "--split",
        str(row.get("split", "eval")),
        "--view-tag",
        str(row.get("view_tag", "center")),
        "--coco-cls",
        str(coco_cls),
        "--out-json",
        str(out_json),
    ]
    if row.get("pair_id"):
        cmd.extend(["--pair-id", str(row["pair_id"])])
    if rknn_path:
        cmd.extend(["--rknn", rknn_path, "--p4-output-idx", str(p4_idx)])
        if p5_idx >= 0:
            cmd.extend(["--p5-output-idx", str(p5_idx)])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"vision_foa_feature_dump failed for {sample_id} (rc={res.returncode}): {res.stderr.strip()}"
        )
    return out_json


def is_valid_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


def load_sample_record(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        rec = json.load(fh)
    ctx = str(path)
    if not isinstance(rec, dict):
        raise ValueError(f"{ctx}: JSON root must be an object, got {type(rec).__name__}")
    for req_str in ("sample_id", "object_id", "group", "split", "clip_id", "source_path"):
        require_nonempty_str(rec, req_str, ctx)
    if "keyframe_idx" not in rec:
        raise ValueError(f"{ctx}: missing required key 'keyframe_idx'")
    kf = rec["keyframe_idx"]
    if isinstance(kf, bool) or not isinstance(kf, int) or kf < 0:
        raise ValueError(f"{ctx}: keyframe_idx must be a non-negative integer")
    if "source_sha256" not in rec or not is_valid_sha256_hex(rec["source_sha256"]):
        raise ValueError(f"{ctx}: source_sha256 must be a 64-char lowercase hex string")
    if "foa_bbox" not in rec:
        raise ValueError(f"{ctx}: missing required key 'foa_bbox'")
    validate_bbox_dict(rec["foa_bbox"], "foa_bbox", ctx)
    if rec.get("bg_random_bbox") is not None:
        validate_bbox_dict(rec["bg_random_bbox"], "bg_random_bbox", ctx)
    return rec


def verify_with_00d_loader(manifest_path: Path, bench_script: Path, expected_count: int) -> None:
    import importlib.util

    if not bench_script.is_file():
        raise RuntimeError(f"00d bench script not found for --verify-00d-loader: {bench_script}")
    spec = importlib.util.spec_from_file_location("sight_00d_vision_bench", str(bench_script))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load module spec from {bench_script}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    records, meta = mod.load_manifest(manifest_path)
    mod.validate_samples(records)
    if len(records) != expected_count:
        raise RuntimeError(f"00d loader count mismatch: got {len(records)}, expected {expected_count}")
    if meta.foa_source != "cpp_vision_foa_loop":
        raise RuntimeError(f"00d loader foa_source mismatch: {meta.foa_source!r}")


def load_clip_index_rows(index_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen_samples: Set[str] = set()
    seen_clips: Set[str] = set()
    with index_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            ctx = f"{index_path}:{line_no}"
            if not isinstance(row, dict):
                raise ValueError(f"{ctx}: JSONL entry must be an object")
            sid = require_nonempty_str(row, "sample_id", ctx)
            cid = require_nonempty_str(row, "clip_id", ctx)
            require_nonempty_str(row, "object_id", ctx)
            require_nonempty_str(row, "video_path", ctx)
            register_unique_ids(sid, cid, seen_samples, seen_clips, ctx)
            rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack vision_foa_feature_dump outputs into 00d JSON manifest")
    ap.add_argument("--weights", required=True, help="Path to RKNN/ONNX weights file for _meta.weights_sha256")
    ap.add_argument("--quantization", choices=("int8", "fp32"), default="int8")
    ap.add_argument("--feature-layer", choices=("P4", "P4+P5"), default="P4")
    ap.add_argument("--merge-dir", help="Directory of already-dumped per-clip *.json files")
    ap.add_argument("--clip-index-jsonl", help="JSONL clip index to run --dumper-bin over")
    ap.add_argument("--dumper-bin", help="Path to compiled vision_foa_feature_dump binary")
    ap.add_argument("--p4-output-idx", type=int, default=-1)
    ap.add_argument("--p5-output-idx", type=int, default=-1)
    ap.add_argument("--work-dir", help="Temp directory for per-clip JSONs when using --clip-index-jsonl")
    ap.add_argument("--out-manifest", required=True, help="Output UTF-8 JSON manifest for sight_00d_vision_bench.py")
    ap.add_argument("--verify-00d-loader", action="store_true", help="Verify output manifest with sight_00d_vision_bench.load_manifest()")
    ap.add_argument("--bench-script", help="Path to sight_00d_vision_bench.py (default: sibling in scripts/)")
    args = ap.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.is_file():
        print(f"error: weights file not found: {weights_path}", file=sys.stderr)
        return 2
    if bool(args.merge_dir) == bool(args.clip_index_jsonl):
        print("error: specify exactly one of --merge-dir or --clip-index-jsonl", file=sys.stderr)
        return 2

    try:
        samples: List[Dict[str, Any]] = []
        seen_samples: Set[str] = set()
        seen_clips: Set[str] = set()
        if args.merge_dir:
            merge_dir = Path(args.merge_dir)
            for p in sorted(merge_dir.glob("*.json")):
                rec = load_sample_record(p)
                register_unique_ids(rec["sample_id"], rec["clip_id"], seen_samples, seen_clips, str(p))
                samples.append(rec)
        else:
            if not args.dumper_bin or not os.access(args.dumper_bin, os.X_OK):
                print("error: --clip-index-jsonl requires executable --dumper-bin", file=sys.stderr)
                return 2
            if args.p4_output_idx < 0:
                print("error: --clip-index-jsonl requires --p4-output-idx >= 0", file=sys.stderr)
                return 2
            rows = load_clip_index_rows(Path(args.clip_index_jsonl))
            if not rows:
                print("error: zero samples packed", file=sys.stderr)
                return 2
            work_dir = Path(args.work_dir or (Path(args.out_manifest).parent / "clip_dumps"))
            work_dir.mkdir(parents=True, exist_ok=True)
            for row in rows:
                out_json = run_dumper_for_row(
                    args.dumper_bin, row, str(weights_path), args.p4_output_idx, args.p5_output_idx, work_dir
                )
                rec = load_sample_record(out_json)
                register_unique_ids(rec["sample_id"], rec["clip_id"], seen_samples, seen_clips, str(out_json))
                samples.append(rec)

        if not samples:
            print("error: zero samples packed", file=sys.stderr)
            return 2

        manifest = {
            "_meta": {
                "weights_path": str(weights_path),
                "weights_sha256": sha256_file(weights_path),
                "quantization": args.quantization,
                "feature_layer": args.feature_layer,
                "foa_source": "cpp_vision_foa_loop",
            },
            "samples": samples,
        }
        out_path = Path(args.out_manifest)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
        promoted = False
        try:
            with tmp_path.open("w", encoding="utf-8") as fh:
                json.dump(manifest, fh, indent=2)
                fh.write("\n")
            if args.verify_00d_loader:
                bench_path = (
                    Path(args.bench_script)
                    if args.bench_script
                    else (Path(__file__).resolve().parent / "sight_00d_vision_bench.py")
                )
                verify_with_00d_loader(tmp_path, bench_path, len(samples))
            os.replace(tmp_path, out_path)
            promoted = True
        finally:
            if not promoted and tmp_path.exists():
                tmp_path.unlink()

        print(f"packed {len(samples)} samples -> {out_path} (weights_sha256={manifest['_meta']['weights_sha256'][:16]}...)")
        return 0
    except (RuntimeError, ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
