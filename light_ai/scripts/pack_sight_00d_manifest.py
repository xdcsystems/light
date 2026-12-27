#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pack per-clip JSON records from vision_foa_feature_dump into a 00d manifest JSON."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List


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


def run_dumper_for_row(
    dumper_bin: str,
    row: Dict[str, Any],
    rknn_path: str,
    p4_idx: int,
    p5_idx: int,
    out_dir: Path,
) -> Path:
    sample_id = str(row["sample_id"])
    out_json = safe_sample_json_path(out_dir, sample_id)
    raw_cls = row.get("coco_cls", -1)
    coco_cls = -1 if raw_cls is None else int(raw_cls)
    cmd: List[str] = [
        dumper_bin,
        "--video",
        str(row["video_path"]),
        "--sample-id",
        sample_id,
        "--object-id",
        str(row["object_id"]),
        "--clip-id",
        str(row["clip_id"]),
        "--session-id",
        str(row.get("session_id") or row["clip_id"]),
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
    for req in ("sample_id", "object_id", "group", "split", "clip_id", "source_path", "keyframe_idx", "source_sha256", "foa_bbox"):
        if req not in rec:
            raise ValueError(f"{path}: missing required key '{req}'")
    if not isinstance(rec["source_path"], str) or not rec["source_path"]:
        raise ValueError(f"{path}: source_path must be a non-empty string")
    kf = rec["keyframe_idx"]
    if isinstance(kf, bool) or not isinstance(kf, int) or kf < 0:
        raise ValueError(f"{path}: keyframe_idx must be a non-negative integer")
    if not is_valid_sha256_hex(rec["source_sha256"]):
        raise ValueError(f"{path}: source_sha256 must be a 64-char lowercase hex string")
    return rec


def verify_with_00d_loader(manifest_path: Path, bench_script: Path, expected_count: int) -> None:
    import importlib.util

    if not bench_script.is_file():
        raise FileNotFoundError(f"00d bench script not found: {bench_script}")
    spec = importlib.util.spec_from_file_location("sight_00d_vision_bench_verify", str(bench_script))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load module spec from {bench_script}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    records, meta = mod.load_manifest(manifest_path)
    if len(records) != expected_count:
        raise ValueError(f"00d loader returned {len(records)} records, expected {expected_count}")
    if not meta.weights_sha256 or not meta.manifest_sha256:
        raise ValueError("00d loader returned empty provenance sha256")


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
        if args.merge_dir:
            merge_dir = Path(args.merge_dir)
            for p in sorted(merge_dir.glob("*.json")):
                samples.append(load_sample_record(p))
        else:
            if not args.dumper_bin or not os.access(args.dumper_bin, os.X_OK):
                print("error: --clip-index-jsonl requires executable --dumper-bin", file=sys.stderr)
                return 2
            if args.p4_output_idx < 0:
                print("error: --clip-index-jsonl requires --p4-output-idx >= 0", file=sys.stderr)
                return 2
            work_dir = Path(args.work_dir or (Path(args.out_manifest).parent / "clip_dumps"))
            work_dir.mkdir(parents=True, exist_ok=True)
            with Path(args.clip_index_jsonl).open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    out_json = run_dumper_for_row(
                        args.dumper_bin, row, str(weights_path), args.p4_output_idx, args.p5_output_idx, work_dir
                    )
                    samples.append(load_sample_record(out_json))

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
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_path, out_path)
        if args.verify_00d_loader:
            bench_path = Path(args.bench_script) if args.bench_script else (Path(__file__).resolve().parent / "sight_00d_vision_bench.py")
            verify_with_00d_loader(out_path, bench_path, len(samples))
        print(f"packed {len(samples)} samples -> {out_path} (weights_sha256={manifest['_meta']['weights_sha256'][:16]}...)")
        return 0
    except (RuntimeError, ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
