# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""Select the manifest layout, pad K once and pack the layer for that layout."""

import torch

from ..dtypes import DType, TORCH_TO_DTYPE
from .dense_formats import (
    FORMATS, FP8_BLOCK, FP8_CHANNEL, FUSED_ACTIVATIONS, MXFP4, MXFP8, NVFP4, VLLM_SCHEMES,
)
from .layouts.fp8 import FP8Block, FP8Channel
from .layouts.mx import MXFP4W64, MXFP8W64
from .layouts.nvfp4 import NVFP4Linear, NVFP4W64


# The manifest selects by layout name. Checkpoints store its stable numeric ID.
PACKERS = {
    "gemlite_fp8_channel": FP8Channel,
    "gemlite_fp8_block": FP8Block,
    "gemlite_mxfp4_w64_k64": MXFP4W64,
    "gemlite_mxfp8_w64_k32": MXFP8W64,
    "gemlite_2d_e4m3_g16": NVFP4Linear,
    "gemlite_nvfp4_w64_lane4": NVFP4W64,
}
BY_ID = {packer.id: packer for packer in PACKERS.values()}
if len(BY_ID) != len(PACKERS):
    raise ValueError("Duplicate PTX checkpoint layout ID")


def _prepare(layout, weight, scales, n, k, packed):
    """Pad the final axis only. Never mix partial groups from different rows."""
    rule = layout.rule
    if k <= 0 or n <= 0 or n % layout.n_alignment:
        raise ValueError(f"PTX requires positive K and positive N divisible by {layout.n_alignment}")
    physical = layout.width(k)
    if n * physical >= 2**31:
        raise ValueError("Packed weights exceed signed 32-bit indexing")
    per_byte = 8 // rule.weight_bits
    columns = (k + per_byte - 1) // per_byte if packed else k
    scale_shape = rule.weight_scale_shape(n, k)
    if weight.dtype != rule.weight_dtype or weight.shape != (n, columns):
        raise ValueError(f"Expected {rule.weight_dtype} weights of shape {(n, columns)}")
    if scales is None or scales.shape != scale_shape or (scales.dtype != rule.scale_dtype and
            not (scales.dtype == torch.uint8 and rule.scale_dtype.itemsize == 1)):
        raise ValueError(f"Expected {rule.scale_dtype} scales of shape {scale_shape}, including any partial group")
    if not weight.is_cuda or scales.device != weight.device:
        raise ValueError("Pack PTX weights and scales on the same CUDA device")

    # Pad in byte storage. E4M3/E8M0 are bit representations, not casts.
    w = weight.view(torch.uint8)
    s = scales if scales.dtype == rule.scale_dtype else scales.view(rule.scale_dtype)
    target = physical // per_byte if packed else physical
    if target != columns:
        w = torch.nn.functional.pad(w, (0, target - columns), value=rule.weight_zero)
    extra = rule.scale_columns(physical) - scale_shape[1]
    if extra:
        storage = s.view(torch.uint8) if s.element_size() == 1 else s
        s = torch.nn.functional.pad(storage, (0, extra), value=rule.scale_one).view(rule.scale_dtype)
    return w.view(rule.weight_dtype), s, physical


def validate_metadata(meta):
    """Validate the serialized format once at load, or on direct functional calls."""
    packer = BY_ID.get(meta[12])
    if (packer is None or not meta[0] or packer.rule.key != (meta[5], meta[1], meta[2]) or
            meta[4] != 8 // packer.rule.weight_bits or
            meta[6] != DType.BF16.value or meta[7] != DType.FP32.value or
            meta[9] != packer.rule.channel_scale_mode):
        raise ValueError("PTX requires matching dense weights, BF16 output and FP32 accumulation")


def validate_checkpoint(meta, weights, scales, n, k):
    layout_id, packed_n, packed_k = meta
    if layout_id not in BY_ID:
        raise ValueError(f"Unknown GemLite PTX weight layout ID {layout_id}")
    expected = BY_ID[layout_id].width(k)
    if (min(n, k) <= 0 or packed_n != n or packed_k != expected
            or packed_n * packed_k >= 2**31):
        raise ValueError("PTX checkpoint dimensions disagree with the packed weight layout")
    if scales is None or scales.device != weights.device:
        raise ValueError("PTX checkpoint needs weight scales on the same device as the weights")
    BY_ID[layout_id].validate(weights, scales, packed_n, packed_k)


def prepare_weights(plan, b, sb):
    """Convert native input views to the plan's storage layout once."""
    if b.device != plan.device or sb.device != plan.device:
        raise ValueError("PTX weights and scales must be on the plan's CUDA device")
    with torch.cuda.device(plan.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Pack PTX weights before CUDA graph capture")
        return plan.packer.pack(plan, b, sb)


@torch.no_grad()
def pack_layer(layer, source, weight, scales, zeros, bias, *, packed):
    """Pack E4M3 weights or plain/nibble-packed E2M1 weights."""
    from . import _cached_dispatch, _load_packer

    if source is None or not weight.is_cuda:
        raise ValueError("PTX requires a supported dense format on CUDA")
    with torch.cuda.device(weight.device):
        layout = _cached_dispatch(source, weight.device).weight_layout
    if layout not in PACKERS:
        raise RuntimeError(f"No compatible PTX weight layout for {layout!r}")
    packer = PACKERS[layout]
    rule = packer.rule
    if not (layer.input_dtype == rule.input_dtype and layer.W_nbits == rule.weight_bits
            and layer.group_size == rule.group_size
            and layer.scaled_activations and layer.output_dtype == DType.BF16
            and layer.acc_dtype == DType.FP32 and zeros is None):
        raise ValueError("PTX packing requires matching dense weights with BF16 output and FP32 accumulation")

    n, k = layer.out_features, layer.in_features
    weight, scales, packed_k = _prepare(packer, weight, scales, n, k, packed)
    plan = _load_packer(source, n, packed_k, weight.device)
    if plan.packer is not packer:
        raise ValueError("PTX manifest does not match the layer weight format")
    b, sb = packer.views(weight, scales, packed)
    weights, weight_scales = prepare_weights(plan, b, sb)
    if bias is not None:
        bias = bias.to(device=weights.device, dtype=torch.bfloat16)

    layer._set_nvfp4_input_scale(None)
    layer.device = weights.device
    layer.elements_per_sample = plan.weight_elements_per_byte
    layer.W_group_mode = 0
    layer.channel_scale_mode = rule.channel_scale_mode
    layer.meta_dtype = TORCH_TO_DTYPE[weight_scales.dtype]
    layer.meta_is_channelwise = False
    layer.data_contiguous = weights.is_contiguous()
    layer._ptx_meta = (plan.packer.id, n, packed_k)
    zeros = weights.new_empty((1, 0), dtype=torch.int32)
    return layer._register_packed_state(weights, weight_scales, zeros, bias)
