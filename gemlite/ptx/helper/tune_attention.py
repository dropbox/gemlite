# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""Offline multi-GPU manifest builder using the native C++ max autotuner (head_dim=128, 256, 512)."""

import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))


def build_jobs(head_dim: int = 128, kv_dtype: str = "bf16"):
    """Generate the (B, Q, KV, H_q, H_kv, causal) bucket matrix for a given head_dim."""
    jobs = []
    # Cap single-layer KV pool footprint to <= 4 GiB so multi-layer C++ tuning fits comfortably in 96 GiB VRAM
    kv_eb = 1 if kv_dtype == "fp8_e4m3" else 2
    max_kv_tokens_heads = (4 << 30) // (head_dim * 2 * kv_eb)

    if head_dim == 128:
        geoms = [
            (32, 2, 1),   # Glimmer target (G=16)
            (32, 8, 0),   # Glimmer DFlash drafter (G=4, non-causal)
            (64, 8, 1),   # Llama-3 70B / Gemma 4 DFlash drafter (G=8)
            (64, 8, 0),   # Gemma 4 DFlash drafter non-causal (G=8)
            (32, 8, 1),   # Llama-3 8B / Mistral / G=4
            (32, 4, 1),   # Qwen / G=8
            (28, 4, 1),   # Qwen non-pow2 G=7
            (32, 32, 1),  # MHA G=1
        ]
        primaries = {(32, 2), (32, 8)}
        verify_qs = (4, 8, 16, 32)
        prefill_kv_primary = (2048, 4096, 8192, 16384, 32768, 65536)
        prefill_kv_gen = (2048, 8192, 16384, 32768)
    elif head_dim == 256:
        geoms = [
            (32, 16, 1),  # Gemma 4 31B sliding layers (G=2, w=1024 & full)
            (32, 8, 1),   # General G=4
            (32, 4, 1),   # General G=8
            (28, 4, 1),   # General non-pow2 G=7
            (16, 16, 1),  # MHA G=1
        ]
        primaries = {(32, 16)}
        verify_qs = (4, 8, 16, 32)
        prefill_kv_primary = (1024, 2048, 4096, 8192, 16384, 32768, 65536)
        prefill_kv_gen = (1024, 4096, 16384, 32768)
    elif head_dim == 512:
        geoms = [
            (32, 4, 1),   # Gemma 4 31B global/full layers (G=8)
            (32, 8, 1),   # General G=4
            (32, 16, 1),  # General G=2
            (28, 4, 1),   # General non-pow2 G=7
            (16, 16, 1),  # MHA G=1
        ]
        primaries = {(32, 4)}
        verify_qs = (4, 8, 16, 32)
        prefill_kv_primary = (1024, 2048, 4096, 8192, 16384, 32768, 65536)
        prefill_kv_gen = (4096, 16384, 32768)
    else:
        raise ValueError(f"Unsupported head_dim={head_dim}")

    for (hq, hkv, causal) in geoms:
        is_primary = (hq, hkv) in primaries
        # Decode (Q=1)
        if causal == 1:
            b_list = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64] if is_primary else [1, 4, 8, 16]
            kv_list = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536] if is_primary else [1024, 4096, 16384, 32768, 65536]
            for b in b_list:
                for kv in kv_list:
                    if b * hkv * kv > max_kv_tokens_heads:
                        continue
                    jobs.append((b, 1, kv, hq, hkv, causal))

        # Verify / DFlash drafter (Q in {4, 8, 16, 32})
        if causal == 0:
            for q in (8, 16, 32):
                for b in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64):
                    for kv in (512, 1024, 2048, 4096, 8192, 16384):
                        if b * hkv * kv > max_kv_tokens_heads:
                            continue
                        jobs.append((b, q, kv, hq, hkv, causal))
        elif is_primary:
            for q in verify_qs:
                for b in (1, 2, 4, 8, 12, 16, 24, 32):
                    for kv in (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536):
                        if b * hkv * kv > max_kv_tokens_heads or kv < q:
                            continue
                        jobs.append((b, q, kv, hq, hkv, causal))
        else:
            for q in (8, 16):
                for b in (1, 4, 8):
                    for kv in (1024, 4096, 32768):
                        if b * hkv * kv > max_kv_tokens_heads:
                            continue
                        jobs.append((b, q, kv, hq, hkv, causal))

        # Prefill (Q >= 64)
        if causal == 1:
            q_list = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384] if is_primary else [256, 1024, 4096, 8192, 16384]
            for q in q_list:
                b_list = [1, 2, 4] if q <= 4096 else [1]
                for b in b_list:
                    if b * q > 16384:
                        continue
                    kv_cands = prefill_kv_primary if is_primary else prefill_kv_gen
                    for kv in kv_cands:
                        if kv < q and kv not in (1024, 2048):
                            continue
                        if b * hkv * max(kv, q) > max_kv_tokens_heads:
                            continue
                        jobs.append((b, q, kv, hq, hkv, causal))
    return jobs


def parse_label(label: str) -> dict:
    parts = label.split("@")
    entry = {"kernel": parts[0], "splits": 1}
    for p in parts[1:]:
        if p.startswith("sp="):
            entry["splits"] = int(p[3:])
        elif p.startswith("c") and p[1:].isdigit():
            entry["reduce"] = p
    if entry["splits"] <= 1:
        entry.pop("reduce", None)
    return entry


def worker(gpu_id, head_dim, kv_dtype, manifest_path, jobs, out_file):
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    import torch
    from gemlite import ptx
    from gemlite.ptx.attention import open_attention_for_tuning, ptx_attention_submit

    torch.cuda.set_device(0)
    ptx.set_autotune("max")
    handle = open_attention_for_tuning(0, mode="max", head_dim=head_dim, kv_dtype=kv_dtype, manifest_path=manifest_path)
    page_size = 16
    scale = 1.0 / math.sqrt(head_dim)
    t0 = time.time()

    for idx, (b, q, kv, hq, hkv, causal) in enumerate(jobs):
        actual_kv = max(kv, q)
        window_size = kv if (kv < q or causal == 0) else -1
        pages_per_seq = (actual_kv + page_size - 1) // page_size
        num_blocks = b * pages_per_seq

        q_t = torch.randn(b * q, hq, head_dim, device="cuda", dtype=torch.bfloat16)
        kv_pool = torch.randn(num_blocks, hkv, page_size, head_dim * 2, device="cuda", dtype=torch.bfloat16)
        if kv_dtype == "fp8_e4m3":
            kv_pool = (kv_pool * 0.5).to(torch.float8_e4m3fn)
        k_cache, v_cache = kv_pool.transpose(1, 2).split(head_dim, dim=-1)
        out = torch.empty_like(q_t)
        cu_q = torch.arange(0, b * q + 1, q, device="cuda", dtype=torch.int32)
        sl = torch.full((b,), actual_kv, device="cuda", dtype=torch.int32)
        bt = torch.arange(num_blocks, device="cuda", dtype=torch.int32).view(b, pages_per_seq)

        if q <= 32:
            po = torch.empty(b * q, hq, 94, head_dim, device="cuda", dtype=torch.bfloat16)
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
            print(f"[GPU {gpu_id} hd={head_dim} kv={kv_dtype}] {idx+1}/{len(jobs)} buckets ({time.time()-t0:.1f}s)", flush=True)

    raw_results = handle.tuning_results()
    Path(out_file).write_text(json.dumps(raw_results))
    print(f"[GPU {gpu_id} hd={head_dim} kv={kv_dtype}] done: {len(raw_results)} C++ max records in {time.time()-t0:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head-dim", type=int, default=128, choices=(128, 256, 512))
    parser.add_argument("--kv-dtype", type=str, default="bf16", choices=("bf16", "fp8_e4m3"))
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--replace", action="store_true", help="Replace all existing autotuned_shapes profiles instead of upserting")
    args = parser.parse_args()

    manifest_path = Path(
        args.manifest
        or (REPO_ROOT / f"gemlite/ptx/kernels/sm_120a/attn_hd{args.head_dim}_bf16{'_kvfp8' if args.kv_dtype == 'fp8_e4m3' else ''}/manifest.json")
    )
    jobs = build_jobs(args.head_dim, args.kv_dtype)
    print(f"Total hd={args.head_dim} attention buckets for C++ max autotuning: {len(jobs)} across {args.gpus} GPUs", flush=True)

    shards = [jobs[i::args.gpus] for i in range(args.gpus)]
    merged_records = {}
    with tempfile.TemporaryDirectory(prefix="glptx_attn_tune_") as tmpdir:
        tmp_files = [str(Path(tmpdir) / f"gpu{i}.json") for i in range(args.gpus)]
        ctx = mp.get_context("spawn")
        procs = []
        for g in range(args.gpus):
            p = ctx.Process(target=worker, args=(g, args.head_dim, args.kv_dtype, str(manifest_path), shards[g], tmp_files[g]))
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Worker exited with code {p.exitcode}")
        for f in tmp_files:
            merged_records.update(json.loads(Path(f).read_text()))

    gpu_props = [torch.cuda.get_device_properties(g) for g in range(args.gpus)]
    gpu_ids = {(gp.name, gp.multi_processor_count) for gp in gpu_props}
    if len(gpu_ids) != 1:
        raise RuntimeError(f"Refusing to merge attention tuning across heterogeneous GPUs: {gpu_ids}")
    props = gpu_props[0]
    drv = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    ).decode().splitlines()[0].strip()

    shapes_dict = {}
    for k in sorted(merged_records.keys()):
        rec = merged_records[k]
        shapes_dict[k] = parse_label(rec["file"])

    new_profile = {
        "device": [props.name],
        "measured_on": props.name,
        "driver": drv,
        "sm_count": props.multi_processor_count,
        "mode": "max",
        "shapes": shapes_dict,
    }
    doc = json.loads(manifest_path.read_text())
    existing = doc.get("autotuned_shapes", [])
    if args.replace or not isinstance(existing, list):
        doc["autotuned_shapes"] = [new_profile]
    else:
        replaced = False
        for i, entry in enumerate(existing):
            if entry.get("measured_on") == props.name or props.name in entry.get("device", []):
                existing[i] = new_profile
                replaced = True
                break
        if not replaced:
            existing.append(new_profile)
        doc["autotuned_shapes"] = existing
    manifest_path.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"Updated {manifest_path} with {len(shapes_dict)} C++ max-autotuned bucket winners!", flush=True)

    sample_keys = [
        k for k in sorted(merged_records.keys())
        if any(k.startswith(p) for p in (
            "1x1x1024x", "4x1x1024x", "8x1x1024x", "16x1x1024x",
            "1x1x32768x", "8x1x32768x", "16x1x65536x",
            "1x8x1024x", "4x8x1024x", "8x8x1024x",
            "1x8x32768x", "4x8x32768x", "8x8x32768x", "8x8x65536x",
            "1x4096x", "1x16384x",
        ))
    ][:24]
    print(f"\n=== Sample hd={args.head_dim} C++ Max Winners ===")
    for k in sample_keys:
        rec = merged_records[k]
        f = rec["file"]
        us = rec["median_us"][f]
        print(f"  {k:<24} -> {f:<40} ({us:.2f} us, layers={rec['layers']}, trials={rec['trials']})")


if __name__ == "__main__":
    main()
