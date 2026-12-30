# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""Regenerate GemLite Triton RMSNorm baselines and retain the tuned PTX schedules."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import triton
import triton.language as tl
from triton.compiler import ASTSource

from gemlite.quant_utils import _load_activation, _pack_fp4, next_power_of_2_triton


@triton.jit
def _scale(peak, BLOCK: tl.constexpr = False, OFFSET: tl.constexpr = False):
    amax = peak.to(tl.float32, bitcast=True)
    bounded = tl.minimum(amax, 3.3895313892515355e38)
    if BLOCK:
        # Rounding amax / 448 once keeps E4M3 ties stable.
        return tl.where(amax != amax, amax, tl.div_rn(tl.maximum(bounded, 1.e-10), 448.))
    floor: tl.constexpr = 1. / (512 * 448) if OFFSET else 1.e-6
    return tl.where(amax != amax, amax, tl.maximum(bounded / 448., floor))


@triton.jit
def _mx_row(row):
    # Same 128-row permutation as GemLite's W64 tensor core inputs.
    return (row & -128) + (row & 15) * 8 + (row & 16) // 4 + (row >> 5 & 3)


@triton.jit
def _store_mx(S, encoded, row, M, K, WIDTH: tl.constexpr, PAIR: tl.constexpr):
    padded = (M + 127) // 128 * 128
    g = tl.arange(0, WIDTH // 32)
    offset = ((g // PAIR) * padded + _mx_row(row)) * PAIR + g % PAIR
    tl.store(S + offset, encoded, g < K // 32)


@triton.jit
def _pad_mx(S, cta, M, K, PAIR: tl.constexpr):
    # Adjacent lanes cover consecutive bytes of the final 128-row panel.
    # Invert the W64 permutation to leave every live scale byte untouched.
    i = cta * 1024 + tl.arange(0, 1024)
    plane = i // (128 * PAIR)
    lane = i // PAIR % 128
    row = (lane >> 3) | ((lane & 4) << 2) | ((lane & 3) << 5)
    panel = (M // 128) * 128
    offset = (plane * (panel + 128) + panel) * PAIR + i % (128 * PAIR)
    tl.store(S + offset, 127, (panel + row >= M) & (plane < K // (32 * PAIR)))


@triton.jit
def rms_quant(X, W, Y, S, R, T, K, eps, G, M, RESIDUAL: tl.constexpr, WIDTH: tl.constexpr,
              FAMILY: tl.constexpr, OFFSET: tl.constexpr):
    row = tl.program_id(0)
    if FAMILY == "mxfp4" or FAMILY == "mxfp8":
        if row >= M:
            _pad_mx(S, row - M, M, K, 2 if FAMILY == "mxfp4" else 1)
            return
    # Compute the reciprocal before loading the row to limit live registers.
    inv_k = tl.inline_asm_elementwise("rcp.rn.f32 $0, $1;", constraints="=f,f",
                                      args=[K.to(tl.float32)], dtype=tl.float32, is_pure=False, pack=1)
    col = tl.arange(0, WIDTH)
    mask = col < K
    off = row * K + col
    x = _load_activation(X + off, mask, 0, "none").to(tl.float32)
    if RESIDUAL:
        x = x + tl.load(R + off, mask, other=0.).to(tl.float32)
        tl.store(T + off, x.to(tl.bfloat16), mask)
    w = tl.load(W + col, mask, other=0.).to(tl.float32)
    # Match the mean and separate epsilon add in vLLM's native RMSNorm.
    # Explicit rounding prevents contraction into a single FMA.
    mean = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", constraints="=f,f,f",
                                     args=[tl.sum(x * x, 0), inv_k],
                                     dtype=tl.float32, is_pure=True, pack=1)
    norm = x * tl.rsqrt(mean + eps)
    if OFFSET:
        normalized = norm * (1. + w)
    else:
        normalized = norm.to(tl.bfloat16).to(tl.float32) * w
    x = normalized.to(tl.bfloat16).to(tl.float32)
    if FAMILY == "nvfp4" or FAMILY == "mxfp4" or FAMILY == "mxfp8":
        group: tl.constexpr = 16 if FAMILY == "nvfp4" else 32
        tiles = tl.reshape(x, (WIDTH // group, group))
        peak = tl.max(tl.abs(tiles).to(tl.int32, bitcast=True), axis=1).to(tl.float32, bitcast=True)
        if FAMILY == "nvfp4":
            multiplier = tl.load(G)
            encoded = tl.minimum(peak * (1. / 6.) * multiplier, 448.).to(tl.float8e4nv)
            sx = tl.maximum(encoded.to(tl.float32) / multiplier, 1.e-6)
            inv = tl.inline_asm_elementwise("rcp.approx.f32 $0, $1;", constraints="=f,f",
                                            args=[sx], dtype=tl.float32, is_pure=True, pack=1)
            g = tl.arange(0, WIDTH // 16)
            tl.store(S + row * (K // 16) + g, encoded, g < K // 16)
        else:
            limit: tl.constexpr = 6. if FAMILY == "mxfp4" else 448.
            _, encoded = next_power_of_2_triton(peak * (1. / limit), -30)
            inv = tl.maximum((254 - encoded) << 23, 0x00400000).to(tl.float32, bitcast=True)
            encoded = tl.where(peak != peak, 255, encoded)
            _store_mx(S, encoded, row, M, K, WIDTH, 2 if FAMILY == "mxfp4" else 1)
        scaled = tiles * inv[:, None]
        if FAMILY == "mxfp8":
            y = tl.reshape(scaled, (WIDTH,))
            tl.store(Y + off, y.to(tl.float8e4nv), mask)
        else:
            half = tl.arange(0, WIDTH // 2)
            packed = _pack_fp4(scaled, 1, WIDTH, True)
            tl.store(Y + row * (K // 2) + half, tl.reshape(packed, (WIDTH // 2,)), half < K // 2)
    else:
        if FAMILY == "fp8_block":
            tiles = tl.reshape(x, (WIDTH // 128, 128))
            peak = tl.max(tl.abs(tiles).to(tl.int32, bitcast=True), axis=1)
            sx = _scale(peak, True)
            y = tl.reshape(tiles * tl.div_rn(1., sx[:, None]), (WIDTH,))
            g = tl.arange(0, WIDTH // 128)
            tl.store(S + row * (K // 128) + g, sx, g < K // 128)
        else:
            # vLLM's unit-offset path takes amax in FP32 and scales the BF16-rounded values.
            peak = tl.max(tl.abs(normalized if OFFSET else x).to(tl.int32, bitcast=True), axis=0)
            sx = _scale(peak, OFFSET=OFFSET)
            tl.store(S + row, sx)
            y = x * (1. / sx)
        tl.store(Y + off, y.to(tl.float8e4nv), mask)


def entry(variant, family, mode):
    types = dict(X="*bf16", W="*bf16", Y="*fp8e4nv", S="*fp32", R="*bf16", T="*bf16", K="i32", eps="fp32", G="*fp32", M="i32")
    if family in ("nvfp4", "mxfp4"):
        types["Y"] = "*u8"
    if family in ("mxfp4", "mxfp8"):
        types["S"] = "*u8"
    if family == "nvfp4":
        types["S"] = "*fp8e4nv"
    flags = dict(RESIDUAL=bool(mode & 2), WIDTH=variant["max_k"], FAMILY=family, OFFSET=bool(mode & 1))
    names = rms_quant.arg_names
    sig = {n: types.get(n, "constexpr") for n in names}
    attrs = {(i,): [["tt.divisibility", 16]] for i, n in enumerate(names) if n in types and n not in ("eps", "G", "M")}
    constants = {(names.index(n),): v for n, v in flags.items()}
    source = ASTSource(rms_quant, signature=sig, constexprs=constants, attrs=attrs)
    threads = variant["threads"]
    code = triton.compile(source, options=dict(num_warps=threads // 32, num_stages=1,
                                              ptx_version=90, enable_fp_fusion=True))
    text = code.asm["ptx"]
    if (".target sm_120a" not in text or code.metadata.shared > variant["shared_bytes"]
            or code.metadata.global_scratch_size or code.metadata.profile_scratch_size):
        raise ValueError("Incompatible Triton compilation target or scratch requirements")

    # Keep the GemLite body, dropping debug records, unused residual arguments
    # and the two implicit Triton scratch pointers.
    body = text[:text.rindex("ret;") + 4].split("\n{", 1)[1]
    body = re.sub(r"//.*|(?m:^\s*\.loc[^\n]*)", "", body)
    body = "\n".join(" ".join(line.split()) for line in body.splitlines()
                     if line.strip() and not line.startswith(("$L__tmp", "$L__func_begin", "$L__func_end")))
    args = ["X", "W", "Y", "S"]
    if family == "nvfp4":
        args.append("G")
    if flags["RESIDUAL"]:
        args.extend(("R", "T"))
    args.extend(("K", "eps"))
    if family in ("mxfp4", "mxfp8"):
        args.append("M")

    def param(match):
        name = names[int(match[3])]
        if name not in args:
            raise ValueError(f"Unexpected parameter {name}")
        return f"ld.param.{match[1]} {match[2]}, [arg_{name}];"

    body = re.sub(r"ld\.param\.(\w+) +(%\w+), *\[rms_quant_param_(\d+)\];", param, body)
    if "_param_" in body or body.count("{") != body.count("}"):
        raise ValueError("Unexpected Triton PTX structure")
    header = ",\n".join(f".param .{'u64' if types[n].startswith('*') else 'f32' if n == 'eps' else 'u32'} arg_{n}"
                        for n in args)
    return code.metadata.shared, f".visible .entry rms_quant_{mode}(\n{header}\n)\n.reqntid {threads}\n{{\n{body}\n}}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory for offline comparison")
    root = parser.parse_args().output
    root.mkdir(parents=True, exist_ok=False)
    for family in ("fp8_block", "fp8_channel", "mxfp8", "mxfp4", "nvfp4"):
        name = "rmsnorm_act_quant_" + family
        path = Path(__file__).resolve().parents[1] / "kernels" / "sm_120a" / name
        manifest = json.loads((path / "manifest.json").read_text())
        (root / name).mkdir()
        for spec in manifest["variants"]:
            body = ".version 9.0\n.target sm_120a\n.address_size 64\n.extern .shared .align 16 .b8 global_smem[];\n"
            if spec.get("hand_tuned"):
                # These schedules are maintained as PTX, like the dense tiles.
                code = (path / spec["file"]).read_bytes()
                if hashlib.sha256(code).hexdigest() != spec["body_sha256"]:
                    raise ValueError(f"Modified PTX artifact {spec['file']}")
                (root / name / spec["file"]).write_bytes(code)
                continue
            entries = [entry(spec, family, mode) for mode in range(4)]
            spec["shared_bytes"] = max(size for size, _ in entries)
            body += "\n".join(text for _, text in entries)
            (root / name / spec["file"]).write_text(body)
            spec["body_sha256"] = hashlib.sha256(body.encode()).hexdigest()
        (root / name / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
