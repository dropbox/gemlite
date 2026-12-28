# SPDX-License-Identifier: Apache-2.0
"""Offline multi-GPU manifest builder using the native C++ max autotuner."""

import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
import time

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))


def build_jobs():
    """Generate the (B, Q, KV, H_q, H_kv, causal) bucket matrix."""
    jobs = []
    geoms = [
        (32, 2, 1),   # Glimmer target (G=16)
        (32, 8, 0),   # Glimmer DFlash drafter (G=4, non-causal)
        (64, 8, 1),   # Llama-3 70B / G=8
        (32, 8, 1),   # Llama-3 8B / Mistral / G=4
        (32, 4, 1),   # Qwen / G=8
        (28, 4, 1),   # Qwen non-pow2 G=7
        (32, 32, 1),  # MHA G=1
    ]
    for (hq, hkv, causal) in geoms:
        is_primary = (hq, hkv) in ((32, 2), (32, 8))
        # Decode (Q=1)
        if causal == 1:
            b_list = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64] if is_primary else [1, 4, 8, 16, 32]
            kv_list = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536] if is_primary else [2048, 4096, 16384, 32768, 65536]
            for b in b_list:
                for kv in kv_list:
                    if b * hkv * kv > 4 * 1024 * 1024:
                        continue
                    jobs.append((b, 1, kv, hq, hkv, causal))

        # Spec-decode verify / DFlash drafter (Q in {4, 8, 16, 32})
        if (hq, hkv, causal) == (32, 8, 0):
            for q in (8, 16, 32):
                for b in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64):
                    for kv in (512, 1024, 2048, 4096, 8192, 16384):
                        if b * hkv * kv > 4 * 1024 * 1024:
                            continue
                        jobs.append((b, q, kv, hq, hkv, causal))
        elif is_primary:
            for q in (4, 8, 16, 32):
                for b in (1, 2, 4, 8, 12, 16, 24, 32):
                    for kv in (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536):
                        if b * hkv * kv > 4 * 1024 * 1024 or kv < q:
                            continue
                        jobs.append((b, q, kv, hq, hkv, causal))
        else:
            for b in (1, 4, 8, 16):
                for kv in (2048, 8192, 32768):
                    if b * hkv * kv > 4 * 1024 * 1024:
                        continue
                    jobs.append((b, 16, kv, hq, hkv, causal))

        # Prefill (Q >= 64)
        if causal == 1:
            q_list = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384] if is_primary else [256, 1024, 4096, 8192, 16384]
            for q in q_list:
                b_list = [1, 2, 4] if q <= 4096 else [1]
                for b in b_list:
                    if b * q > 16384:
                        continue
                    kv_cands = [2048, 4096, 8192, 16384, 32768, 65536] if is_primary else [2048, 8192, 16384, 32768]
                    for kv in kv_cands:
                        if kv < q and kv != 2048:
                            continue
                        if b * hkv * max(kv, q) > 4 * 1024 * 1024:
                            continue
                        jobs.append((b, q, kv, hq, hkv, causal))
    return jobs


def parse_label(label: str) -> dict:
    parts = label.split("@")
    entry = {"kernel": parts[0], "splits": 1}
    for p in parts[1:]:
        if p.startswith("sp="):
            entry["splits"] = int(p[3:])
        elif p in ("c1", "c2"):
            entry["reduce"] = p
    if entry["splits"] <= 1:
        entry.pop("reduce", None)
    return entry


def worker(gpu_id, jobs, out_file):
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    import torch
    from gemlite import ptx
    from gemlite.ptx.attention import open_attention_for_tuning, ptx_attention_submit

    torch.cuda.set_device(0)
    ptx.set_autotune("max")
    handle = open_attention_for_tuning(0, mode="max")
    page_size = 16
    scale = 1.0 / math.sqrt(128)
    t0 = time.time()

    for idx, (b, q, kv, hq, hkv, causal) in enumerate(jobs):
        actual_kv = max(kv, q)
        window_size = kv if (kv < q or causal == 0) else -1
        pages_per_seq = (actual_kv + page_size - 1) // page_size
        num_blocks = b * pages_per_seq

        q_t = torch.randn(b * q, hq, 128, device="cuda", dtype=torch.bfloat16)
        kv_pool = torch.randn(num_blocks, hkv, page_size, 256, device="cuda", dtype=torch.bfloat16)
        k_cache, v_cache = kv_pool.transpose(1, 2).split(128, dim=-1)
        out = torch.empty_like(q_t)
        cu_q = torch.arange(0, b * q + 1, q, device="cuda", dtype=torch.int32)
        sl = torch.full((b,), actual_kv, device="cuda", dtype=torch.int32)
        bt = torch.arange(num_blocks, device="cuda", dtype=torch.int32).view(b, pages_per_seq)

        if q <= 32:
            po = torch.empty(b * q, hq, 94, 128, device="cuda", dtype=torch.bfloat16)
            plse = torch.empty(b * q, hq, 94, device="cuda", dtype=torch.float32)
        else:
            po = None
            plse = None

        ptx_attention_submit(
            q_t, k_cache, v_cache, out, cu_q, sl, bt,
            q, actual_kv, scale, window_size, bool(causal), po, plse,
            handle=handle,
        )
        torch.cuda.synchronize()
        del q_t, kv_pool, k_cache, v_cache, out, cu_q, sl, bt, po, plse

        if (idx + 1) % 30 == 0 or (idx + 1) == len(jobs):
            print(f"[GPU {gpu_id}] {idx+1}/{len(jobs)} buckets ({time.time()-t0:.1f}s)", flush=True)

    raw_results = handle.tuning_results()
    Path(out_file).write_text(json.dumps(raw_results))
    print(f"[GPU {gpu_id}] done: {len(raw_results)} C++ max records in {time.time()-t0:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument(
        "--manifest",
        type=str,
        default=str(REPO_ROOT / "gemlite/ptx/kernels/sm_120a/attn_hd128_bf16/manifest.json"),
    )
    args = parser.parse_args()

    jobs = build_jobs()
    print(f"Total attention buckets for C++ max autotuning: {len(jobs)} across {args.gpus} GPUs", flush=True)

    shards = [jobs[i::args.gpus] for i in range(args.gpus)]
    tmp_files = [f"/tmp/glptx_attn_cpp_max_gpu{i}.json" for i in range(args.gpus)]

    ctx = mp.get_context("spawn")
    procs = []
    for g in range(args.gpus):
        p = ctx.Process(target=worker, args=(g, shards[g], tmp_files[g]))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker exited with code {p.exitcode}")

    merged_records = {}
    for f in tmp_files:
        merged_records.update(json.loads(Path(f).read_text()))
        Path(f).unlink(missing_ok=True)

    props = torch.cuda.get_device_properties(0)
    drv = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    ).decode().splitlines()[0].strip()

    shapes_dict = {}
    for k in sorted(merged_records.keys()):
        rec = merged_records[k]
        shapes_dict[k] = parse_label(rec["file"])

    manifest_path = Path(args.manifest)
    doc = json.loads(manifest_path.read_text())
    doc["autotuned_shapes"] = [{
        "device": [props.name],
        "measured_on": props.name,
        "driver": drv,
        "sm_count": props.multi_processor_count,
        "mode": "max",
        "shapes": shapes_dict,
    }]
    manifest_path.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"Updated {manifest_path} with {len(shapes_dict)} C++ max-autotuned bucket winners!", flush=True)

    print("\n=== Sample Glimmer Target & DFlash Drafter C++ Max Winners ===")
    for k in [
        "1x1x4096x32x2x1", "1x1x32768x32x2x1", "8x1x32768x32x2x1", "16x1x65536x32x2x1", "8x1x2048x32x2x1",
        "1x16x32768x32x2x1", "8x16x65536x32x2x1", "16x16x65536x32x2x1", "16x16x2048x32x2x1",
        "1x16x2048x32x8x0", "4x16x2048x32x8x0", "8x16x2048x32x8x0", "16x16x2048x32x8x0",
        "1x4096x4096x32x2x1", "1x16384x65536x32x2x1", "1x16384x2048x32x2x1",
        "1x1x32768x64x8x1", "8x1x32768x64x8x1", "1x1x32768x32x8x1", "1x1x16384x32x32x1",
    ]:
        if k in merged_records:
            rec = merged_records[k]
            f = rec["file"]
            us = rec["median_us"][f]
            print(f"  {k:<24} -> {f:<38} ({us:.2f} us, layers={rec['layers']}, trials={rec['trials']})")


if __name__ == "__main__":
    main()
