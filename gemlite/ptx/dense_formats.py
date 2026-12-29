# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""Logical dense formats and their frontend operation keys."""

from dataclasses import dataclass

import torch

from ..dtypes import DType


@dataclass(frozen=True)
class DenseFormat:
    """Quantization semantics shared by all layouts of one dense operation."""

    abi: str
    bundle: str
    input_dtype: DType
    weight_bits: int
    group_size: int
    weight_dtype: torch.dtype
    scale_dtype: torch.dtype
    scale_one: int
    vllm_scheme: str
    fused_activation: bool = False
    weight_zero: int = 0
    independent_rows: bool = False
    channel_scale_mode: int = 4
    per_row: bool = False
    weight_rows_per_scale: int = 1

    def scale_columns(self, k):
        return 1 if self.per_row else (k + self.group_size - 1) // self.group_size

    def weight_scale_shape(self, n, k):
        return (n + self.weight_rows_per_scale - 1) // self.weight_rows_per_scale, self.scale_columns(k)

    @property
    def key(self):
        # These three fields already travel in GemLite's layer metadata.
        return self.input_dtype.value, self.weight_bits, self.group_size


NVFP4 = DenseFormat("dense_nvfp4_v1", "a4w4_dense_nvfp4", DType.NVFP4, weight_bits=4, group_size=16,
                    weight_dtype=torch.uint8, scale_dtype=torch.float8_e4m3fn, scale_one=0x38,
                    vllm_scheme="A4W4_NVFP_DYNAMIC", fused_activation=True)
MXFP8 = DenseFormat("dense_mxfp8_v1", "a8w8_dense_mxfp8", DType.MXFP8, weight_bits=8, group_size=32,
                    weight_dtype=torch.float8_e4m3fn, scale_dtype=torch.float8_e8m0fnu, scale_one=127,
                    vllm_scheme="A8W8_MXFP_DYNAMIC", independent_rows=True, fused_activation=True)
MXFP4 = DenseFormat("dense_mxfp4_v1", "a4w4_dense_mxfp4", DType.MXFP4, weight_bits=4, group_size=32,
                    weight_dtype=torch.uint8, scale_dtype=torch.float8_e8m0fnu, scale_one=127,
                    vllm_scheme="A4W4_MXFP_DYNAMIC", independent_rows=True, fused_activation=True)
FP8_CHANNEL = DenseFormat("dense_fp8_channel_v1", "a8w8_dense_channel_fp8", DType.FP8,
                          weight_bits=8, group_size=1,
                          weight_dtype=torch.float8_e4m3fn, scale_dtype=torch.float32, scale_one=1,
                          vllm_scheme="A8W8_FP8_DYNAMIC", independent_rows=True, fused_activation=True,
                          channel_scale_mode=3, per_row=True)
FP8_BLOCK = DenseFormat("dense_fp8_block_v1", "a8w8_dense_block_fp8", DType.FP8,
                        weight_bits=8, group_size=128,
                        weight_dtype=torch.float8_e4m3fn, scale_dtype=torch.float32, scale_one=1,
                        vllm_scheme="A8W8_FP8_DYNAMIC", independent_rows=True, fused_activation=True,
                        channel_scale_mode=5, weight_rows_per_scale=128)
FORMATS = {spec.abi: spec for spec in (NVFP4, MXFP8, MXFP4, FP8_CHANNEL, FP8_BLOCK)}
VLLM_SCHEMES = frozenset(rule.vllm_scheme for rule in FORMATS.values())
FUSED_ACTIVATIONS = frozenset((r.input_dtype, r.channel_scale_mode) for r in FORMATS.values() if r.fused_activation)
