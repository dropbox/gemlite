#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""Prepare tuning groups and refresh dense coverage from offline measurements."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def tuning_groups(records, *, device, **metadata):
    """Group checked timing records for one operation. Preserve exact M."""
    if not isinstance(device, list) or not device or not all(isinstance(d, str) and d for d in device):
        raise ValueError("Expected a non-empty list of CUDA device names")
    groups = defaultdict(dict)
    for key, result in records.items():
        mode, layers = result["mode"], result["layers"]
        if mode not in ("fast", "max") or type(layers) is not int or layers < 1:
            raise ValueError(f"Invalid tuning metadata for {key}")
        if key.split("x", 1)[0] != str(result["measured_m"]):
            raise ValueError(f"Bucket result for {key}. Use retune=True to measure exact M.")
        groups[mode, layers][key] = result["file"]
    return [dict(device=device, **metadata, mode=mode, layers=layers, shapes=shapes)
            for (mode, layers), shapes in sorted(groups.items())]


def _variants(manifest):
    if manifest["schema"] != 1:
        raise ValueError("Expected manifest schema 1")
    variants = {v["file"]: v for v in manifest["variants"]}
    if len(variants) != len(manifest["variants"]):
        raise ValueError("Repeated PTX filename")
    return variants


def _check_shape(manifest, variants, row):
    file = row["file"]
    if file not in variants:
        raise ValueError(f"Unknown PTX file {file}")
    v = variants[file]
    if row["body_sha256"] != v["body_sha256"]:
        raise ValueError(f"Stale PTX checksum for {file}")
    if "operations" in manifest:
        spec = manifest["operations"].get(v["operation"])
        if not spec or spec["kernel_type"] != "dense":
            raise ValueError(f"Unknown dense operation for {file}")
        alignment = spec["k_alignment"]
    else:
        if v["operation"] != "dense_nvfp4_bf16":
            raise ValueError(f"Unknown legacy operation for {file}")
        alignment = 256
    c = v["constraints"]
    m, n, k = (int(row[x]) for x in ("m", "n", "k"))
    bm, bn, bk = c["mnk_multiple"]
    if not (min(m, n, k, bm, bn, bk) > 0 and max(m*n, m*k, n*k) < 2**31
            and c["fixed_nk"] is None and c.get("fixed_m", m) == m
            and (c.get("m_tail", False) or m % bm == 0)
            and (c.get("n_tail", False) or n % bn == 0)
            and k % bk == k % alignment == 0 and k >= c.get("min_k", 1)
            and k // bk >= c.get("k_splits", 1)
            and (v["layout"] == "gemlite_2d_e4m3_g16" or n % 64 == 0)):
        raise ValueError(f"Invalid shape for {file} at M={m}, N={n}, K={k}")
    return m, n, k


def with_validated_shapes(manifest, audits):
    """Replace coverage from a complete audit export, independently of timings."""
    variants = _variants(manifest)
    shapes = defaultdict(set)
    for row in audits:
        m, n, k = _check_shape(manifest, variants, row)
        shapes[row["file"]].add((m, k, n))
    if not shapes:
        raise ValueError("Expected at least one audited PTX shape")
    return dict(manifest, validated_shape_order=["M", "K", "N"], variants=[
        dict(v, validated_shapes=[list(shape) for shape in sorted(shapes[file])])
        for file, v in variants.items()
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--validated-shapes", type=Path, required=True, help="Complete audited-shape CSV")
    args = parser.parse_args()
    with args.validated_shapes.open(newline="") as f:
        new = with_validated_shapes(json.loads(args.manifest.read_text()), csv.DictReader(f))
    with args.output.open("x") as f:
        f.write(json.dumps(new, indent=2) + "\n")
