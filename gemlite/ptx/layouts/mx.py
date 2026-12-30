# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""64-channel MX weight panels and lane-ordered E8M0 scales."""

import torch

from . import LocalScales, pack_w64
from ..dense_formats import MXFP4, MXFP8


class MXW64(LocalScales):
    """One 32-byte vector per lane-ordered scale (MXFP8) or scale pair (MXFP4)."""

    uses_workspace = True

    @staticmethod
    def scale_shape(plan, rows, scales):
        pair = plan.activation_elements_per_byte
        return plan.scale_k // pair, rows * pair

    @classmethod
    def views(cls, weight, scales, packed):
        if cls.rule.weight_bits == 4 and not packed:
            weight = weight[:, ::2] | (weight[:, 1::2] << 4)
        return weight.contiguous(), scales.contiguous()

    @classmethod
    def validate(cls, b, sb, n, k):
        spec = cls.rule
        if (k % cls.k_alignment or n % cls.n_alignment or b.dtype != torch.uint8
                or b.shape != (n*k*spec.weight_bits//8,) or not b.is_contiguous()):
            raise ValueError(f"Expected compact {spec.input_dtype.name} W64 weights")
        if sb.dtype != torch.uint8 or sb.shape != (n*k//spec.group_size,) or not sb.is_contiguous():
            raise ValueError("Expected lane-ordered E8M0 weight scales")

    @classmethod
    def pack(cls, plan, b, sb):
        if (b.dtype != cls.rule.weight_dtype or b.shape != (plan.n, plan.k // plan.weight_elements_per_byte)
                or not b.is_contiguous() or sb.shape != (plan.n, plan.scale_k) or not sb.is_contiguous()
                or sb.dtype not in (cls.rule.scale_dtype, torch.uint8)):
            raise ValueError(f"Expected row-major {cls.rule.input_dtype.name} weights and [N,K/32] E8M0 scales")
        return pack_w64(plan, b, sb, b.new_empty(b.numel(), dtype=torch.uint8),
                        sb.new_empty(sb.numel(), dtype=torch.uint8))


class MXFP8W64(MXW64):
    id = 3
    k_alignment = 32
    n_alignment = 64
    rule = MXFP8
    activation_dtype = torch.float8_e4m3fn


class MXFP4W64(MXW64):
    id = 4
    k_alignment = 64
    n_alignment = 64
    rule = MXFP4
    activation_dtype = torch.uint8
