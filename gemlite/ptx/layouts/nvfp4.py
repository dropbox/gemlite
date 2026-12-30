# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""Linear and 64-channel tiled NVFP4 storage."""

import torch

from . import WeightLayout, pack_w64
from ..dense_formats import NVFP4


class NVFP4Linear(WeightLayout):
    id = 1
    k_alignment = 256
    n_alignment = 1  # Linear storage has no output-channel panels.
    rule = NVFP4
    activation_dtype = torch.uint8
    has_alpha = True
    uses_workspace = False

    @staticmethod
    def scale_shape(plan, rows, scales):
        # Prequantized NVFP4 also accepts unpadded scale rows.
        if scales is not None and scales.shape[:1] == (plan.m,):
            rows = plan.m
        return rows, plan.scale_k

    @staticmethod
    def check_input(plan, x, meta, activation, weight):
        if x.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("NVFP4 expects FP16 or BF16 activations")

    @staticmethod
    def views(weight, scales, packed):
        if not packed:
            weight = weight[:, ::2] | (weight[:, 1::2] << 4)
        return weight.contiguous().T, scales.T.contiguous().T

    @staticmethod
    def validate(b, sb, n, k):
        if b.dtype != torch.uint8 or b.shape != (k // 2, n) or b.stride() != (1, k // 2):
            raise ValueError("Expected PTX B to be a transposed [N, K/2] uint8 matrix")
        if sb.dtype != torch.float8_e4m3fn or sb.shape != (n, k // 16) or sb.stride() != (1, n):
            raise ValueError("Expected PTX B scales to be a transposed [K/16, N] E4M3 matrix")

    @staticmethod
    def pack(plan, b, sb):
        NVFP4Linear.validate(b, sb, plan.n, plan.k)
        return b, sb


class NVFP4W64(NVFP4Linear):
    uses_workspace = True
    id = 2
    k_alignment = 256
    n_alignment = 64

    @classmethod
    def validate(cls, b, sb, n, k):
        tiles = (k // 128, n // 64)
        if (n % cls.n_alignment or k % cls.k_alignment or b.dtype != torch.uint8 or b.shape != (*tiles, 4096)
                or not b.is_contiguous()):
            raise ValueError("Expected PTX W64 B tiles. Pack raw weights before calling the plan")
        if sb.dtype != torch.float8_e4m3fn or sb.shape != (*tiles, 512) or not sb.is_contiguous():
            raise ValueError("Expected PTX W64 B scales in 512-byte tiles")

    @staticmethod
    def pack(plan, b, sb):
        NVFP4Linear.validate(b, sb, plan.n, plan.k)
        # Each 128 x 64 tile holds 4096 packed bytes and 512 scale bytes.
        tiles = (plan.k // 128, plan.n // 64)
        weights = b.new_empty((*tiles, 4096))
        scales = sb.new_empty((*tiles, 512))
        return pack_w64(plan, b, sb, weights, scales)
