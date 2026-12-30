# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""Row-major FP8 weights with channel or block scales."""

import torch

from . import LocalScales
from ..dense_formats import FP8_BLOCK, FP8_CHANNEL


class FP8Channel(LocalScales):
    """Row-major E4M3 weights and one FP32 scale per output channel."""

    id = 5
    k_alignment = 32
    n_alignment = 64
    rule = FP8_CHANNEL
    uses_workspace = True
    activation_dtype = torch.float8_e4m3fn

    @classmethod
    def scale_shape(cls, plan, rows, scales):
        return rows, cls.rule.scale_columns(plan.k)

    @staticmethod
    def views(weight, scales, packed):
        return weight, scales

    @classmethod
    def validate(cls, b, sb, n, k):
        s = cls.rule
        if (k % cls.k_alignment or n % cls.n_alignment or b.dtype != s.weight_dtype
                or b.shape != (n, k) or not b.is_contiguous()):
            raise ValueError("Expected row-major FP8 weights with shape [N,K]")
        rows, cols = s.weight_scale_shape(n, k)
        shape = (rows, cols) if s.per_row else (cols, rows)
        if sb.dtype != s.scale_dtype or sb.shape != shape or not sb.is_contiguous():
            raise ValueError(f"Expected contiguous FP32 weight scales of shape {shape}")

    @classmethod
    def pack(cls, plan, b, sb):
        raw = cls.rule.weight_scale_shape(plan.n, plan.k)
        if sb.shape != raw:
            raise ValueError(f"Expected FP32 weight scales of shape {raw}")
        if not cls.rule.per_row:
            sb = sb.T
        b, sb = b.contiguous(), sb.contiguous()
        cls.validate(b, sb, plan.n, plan.k)
        return (b.clone() if b.data_ptr() % 16 else b,
                sb.clone() if sb.data_ptr() % 16 else sb)


class FP8Block(FP8Channel):
    """FP32 block scales stored K-group first, then N-group."""

    id = 6
    k_alignment = 128
    n_alignment = 64
    rule = FP8_BLOCK
