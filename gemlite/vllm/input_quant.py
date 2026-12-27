# SPDX-License-Identifier: Apache-2.0
"""Consume native RMSNorm outputs or vLLM-quantized inputs in PTX linears."""
from typing import Optional

import torch
from torch import Tensor
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fusion.quant_activation import as_quantized_activation
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym, kFp8DynamicTokenSym, kMxfp4Dynamic, kMxfp8Dynamic, kNvfp4Dynamic,
)

from gemlite import core, ptx
from gemlite.ptx.rmsnorm import RMSNORM_FORMATS
from gemlite.ptx.packing import BY_ID, FP8_BLOCK, FP8_CHANNEL, MXFP4, MXFP8, NVFP4


@torch.library.custom_op("gemlite::ptx_gemm_out", mutates_args=("out",))
def _gemm_out(out: Tensor, a: Tensor, b: Tensor, sa: Tensor, sb: Tensor, alpha: Optional[Tensor],
              source: str, n: int, k: int, swizzled: bool, ordered: bool) -> None:
    """Write the prequantized GEMM directly into the caller's BF16 output."""
    if not ordered and not swizzled:
        from gemlite.ptx.linear import prequantized
        prequantized(source, n, k, a, b, sa, sb, alpha, out=out)
        return
    m = a.size(0)
    large = m * max(n, k) >= 2**31
    plan = ptx._cached_plan(source, None if large else m, n, k, a.device, ordered=ordered)
    rule = plan.packer.rule
    if rule is NVFP4 and swizzled:
        # vLLM CUTLASS scale tiles are [M/128, groups/4, 32, 4, 4].
        sa = sa.view(torch.uint8).view(-1, k // 64, 32, 4, 4)
        sa = sa.permute(0, 3, 2, 1, 4).reshape(-1, k // 16)[:m].view(plan.scale_dtype)
    elif rule is MXFP8 and swizzled:
        # W64 scales are K-group first, then lane-ordered rows.
        sa = sa.view(torch.uint8).view(-1, (k + 127) // 128, 2, 16, 4, 4)
        sa = sa.permute(1, 5, 0, 3, 2, 4).contiguous().view(-1, (m + 127) // 128 * 128)[:k // 32]
    elif rule is not NVFP4 and not large:
        sa = sa.contiguous().view(plan._scale_shape())
    if large:
        ptx._large_linear(source, a, (b, sb), None, n, k, ordered=ordered, scales=sa, alpha=alpha, out=out)
    else:
        plan(a, b, sa, sb, alpha, out=out)


def _gemm(a, b, sa, sb, alpha, source, n, k, swizzled, ordered):
    # Expose the allocation to Inductor, as vLLM does for CUTLASS. This affects
    # how it tiles consumers of the QKV buffer, including rotary embeddings.
    out = a.new_empty((a.size(0), n), dtype=torch.bfloat16)
    _gemm_out(out, a, b, sa, sb, alpha, source, n, k, swizzled, ordered)
    return out


class NormalizedInput(torch.nn.Module):
    """Consume the native scale layout emitted by the adjacent PTX RMSNorm."""

    def __init__(self, rule):
        super().__init__()
        from gemlite.ptx.linear import prequantized
        self._submit = prequantized
        self.source = core._PTX_SOURCE[rule.key]
        self.key = {FP8_BLOCK: kFp8Dynamic128Sym, FP8_CHANNEL: kFp8DynamicTokenSym,
                    MXFP8: kMxfp8Dynamic, MXFP4: kMxfp4Dynamic, NVFP4: kNvfp4Dynamic}[rule]
        self.format = next(name for name, spec in RMSNORM_FORMATS.items() if spec is rule)

    def forward(self, gl, x):
        qa = as_quantized_activation(x, self.key)
        if qa is None:
            raise ValueError("Expected prequantized PTX RMSNorm output")
        _, n, k = gl._ptx_meta
        a = qa.data.view(-1, qa.data.size(-1))
        if torch.compiler.is_compiling():
            y = _gemm(a, gl.W_q, qa.scale, gl.scales, gl.alpha, self.source, n, k,
                      swizzled=False, ordered=gl._ptx_ordered)
        else:
            y = self._submit(self.source, n, k, a, gl.W_q, qa.scale, gl.scales, gl.alpha,
                             ordered=gl._ptx_ordered)
        return y.view(*qa.orig_shape[:-1], n)


class InputQuant(torch.nn.Module):
    """Use vLLM's input quantizers, requesting row-major FP8 scales for PTX."""

    def __init__(self, gl):
        super().__init__()
        layout, _, k = gl._ptx_meta
        rule = BY_ID[layout].rule
        self.source = core._PTX_SOURCE[rule.key]
        self.padding = k - gl.in_features
        self.fuse_silu = False
        if rule is FP8_BLOCK or rule is FP8_CHANNEL:
            block = rule is FP8_BLOCK
            self.key = kFp8Dynamic128Sym if block else kFp8DynamicTokenSym
            self.fp8 = QuantFP8(static=False, group_shape=self.key.scale.group_shape,
                                column_major_scales=False, use_ue8m0=False)
        elif rule is NVFP4 and gl.input_meta_scale is not None:
            self.key = kNvfp4Dynamic
        elif rule is MXFP8:
            self.key = kMxfp8Dynamic
        else:
            raise ValueError("vLLM input quantization supports calibrated NVFP4, MXFP8 and FP8")

    def forward(self, gl, x):
        _, n, k = gl._ptx_meta
        qa = as_quantized_activation(x, self.key)
        # vLLM fused SiLU and prequantized producers use 128x4 scale tiles.
        # Plain NVFP4 writes the layout the GEMM already expects.
        swizzled = self.fuse_silu or qa is not None or self.key == kMxfp8Dynamic
        if qa is not None:
            if self.padding:
                raise ValueError("PTX K padding requires unquantized input")
            shape = qa.orig_shape
            a, sa = qa.data, qa.scale
        else:
            shape = x.shape
            x = x.reshape(-1, gl.in_features)
            if self.padding:
                x = torch.nn.functional.pad(x, (0, self.padding))
            if self.key == kNvfp4Dynamic:
                a, sa = ops.scaled_fp4_quant(x, gl.input_meta_scale, is_sf_swizzled_layout=swizzled)
            elif self.key == kMxfp8Dynamic:
                a, sa = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
            else:
                a, sa = self.fp8(x)
        out = _gemm(a.view(-1, a.size(-1)), gl.W_q, sa, gl.scales, gl.alpha, self.source, n, k, swizzled, ordered=True)
        return out.view(*shape[:-1], n)
