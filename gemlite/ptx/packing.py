# SPDX-License-Identifier: Apache-2.0
"""Layer-owned FP8, NVFP4 and MX weight layouts. Conversion runs only during setup."""

from dataclasses import dataclass

import torch

from ..dtypes import DType, TORCH_TO_DTYPE


@dataclass(frozen=True)
class PackingRule:
    """Physical constraints and byte encodings for one family of packed weights."""

    abi: str
    bundle: str
    input_dtype: DType
    k_alignment: int
    n_alignment: int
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

    def width(self, k):
        return k + (-k % self.k_alignment)

    def prepare(self, weight, scales, n, k, packed):
        """Pad the final axis only. Never mix partial groups from different rows."""
        if k <= 0 or n <= 0 or n % self.n_alignment:
            raise ValueError(f"PTX requires positive K and positive N divisible by {self.n_alignment}")
        physical = self.width(k)
        if n * physical >= 2**31:
            raise ValueError("Packed weights exceed signed 32-bit indexing")
        per_byte = 8 // self.weight_bits
        columns = (k + per_byte - 1) // per_byte if packed else k
        scale_shape = self.weight_scale_shape(n, k)
        if weight.dtype != self.weight_dtype or weight.shape != (n, columns):
            raise ValueError(f"Expected {self.weight_dtype} weights of shape {(n, columns)}")
        if scales is None or scales.shape != scale_shape or (scales.dtype != self.scale_dtype and
                not (scales.dtype == torch.uint8 and self.scale_dtype.itemsize == 1)):
            raise ValueError(f"Expected {self.scale_dtype} scales of shape {scale_shape}, including any partial group")
        if not weight.is_cuda or scales.device != weight.device:
            raise ValueError("Pack PTX weights and scales on the same CUDA device")

        # Pad in byte storage. E4M3/E8M0 are bit representations, not casts.
        w = weight.view(torch.uint8)
        s = scales if scales.dtype == self.scale_dtype else scales.view(self.scale_dtype)
        target = physical // per_byte if packed else physical
        if target != columns:
            w = torch.nn.functional.pad(w, (0, target - columns), value=self.weight_zero)
        extra = self.scale_columns(physical) - scale_shape[1]
        if extra:
            storage = s.view(torch.uint8) if s.element_size() == 1 else s
            s = torch.nn.functional.pad(storage, (0, extra), value=self.scale_one).view(self.scale_dtype)
        return w.view(self.weight_dtype), s, physical


# Each weight layout declares its own alignment and neutral scale encoding.
# The runtime manifest chooses the layout. IDs are stable across checkpoints.
NVFP4 = PackingRule("dense_nvfp4_v1", "a4w4_dense_nvfp4", DType.NVFP4,
                    k_alignment=256, n_alignment=64, weight_bits=4, group_size=16,
                    weight_dtype=torch.uint8, scale_dtype=torch.float8_e4m3fn, scale_one=0x38,
                    vllm_scheme="A4W4_NVFP_DYNAMIC", fused_activation=True)
MXFP8 = PackingRule("dense_mxfp8_v1", "a8w8_dense_mxfp8", DType.MXFP8,
                    k_alignment=32, n_alignment=64, weight_bits=8, group_size=32,
                    weight_dtype=torch.float8_e4m3fn, scale_dtype=torch.float8_e8m0fnu, scale_one=127,
                    vllm_scheme="A8W8_MXFP_DYNAMIC", independent_rows=True, fused_activation=True)


MXFP4 = PackingRule("dense_mxfp4_v1", "a4w4_dense_mxfp4", DType.MXFP4,
                    k_alignment=64, n_alignment=64, weight_bits=4, group_size=32,
                    weight_dtype=torch.uint8, scale_dtype=torch.float8_e8m0fnu, scale_one=127,
                    vllm_scheme="A4W4_MXFP_DYNAMIC", independent_rows=True, fused_activation=True)
FP8_CHANNEL = PackingRule("dense_fp8_channel_v1", "a8w8_dense_channel_fp8", DType.FP8,
                          k_alignment=32, n_alignment=64, weight_bits=8, group_size=1,
                          weight_dtype=torch.float8_e4m3fn, scale_dtype=torch.float32, scale_one=1,
                          vllm_scheme="A8W8_FP8_DYNAMIC", independent_rows=True, fused_activation=True,
                          channel_scale_mode=3, per_row=True)
FP8_BLOCK = PackingRule("dense_fp8_block_v1", "a8w8_dense_block_fp8", DType.FP8,
                        k_alignment=128, n_alignment=64, weight_bits=8, group_size=128,
                        weight_dtype=torch.float8_e4m3fn, scale_dtype=torch.float32, scale_one=1,
                        vllm_scheme="A8W8_FP8_DYNAMIC", independent_rows=True, fused_activation=True,
                        channel_scale_mode=5, weight_rows_per_scale=128)
FORMATS = {spec.abi: spec for spec in (NVFP4, MXFP8, MXFP4, FP8_CHANNEL, FP8_BLOCK)}
VLLM_SCHEMES = frozenset(rule.vllm_scheme for rule in FORMATS.values())
FUSED_ACTIVATIONS = frozenset((r.input_dtype, r.channel_scale_mode) for r in FORMATS.values() if r.fused_activation)


# Stable checkpoint IDs. Never reuse an ID for a different physical layout.
class NVFP4Linear:
    id = 1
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
    rule = NVFP4

    @staticmethod
    def validate(b, sb, n, k):
        tiles = (k // 128, n // 64)
        if (n % NVFP4.n_alignment or k % NVFP4.k_alignment or b.dtype != torch.uint8 or b.shape != (*tiles, 4096)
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
        return _pack_w64(plan, b, sb, weights, scales)


class LocalScales:
    """Quantize without a tensor-wide multiplier."""
    has_alpha = False

    @staticmethod
    def check_input(plan, x, meta, activation, weight):
        factor = 2 if activation.endswith("_and_mul") else 1
        if (x.dtype not in (torch.bfloat16, torch.float16) or x.shape[-1] % factor
                or x.shape[-1] // factor > plan.k or meta is not None or weight is not None):
            raise ValueError("PTX requires BF16 or FP16 input without global multipliers")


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
        if (k % spec.k_alignment or n % spec.n_alignment or b.dtype != torch.uint8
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
        return _pack_w64(plan, b, sb, b.new_empty(b.numel(), dtype=torch.uint8),
                         sb.new_empty(sb.numel(), dtype=torch.uint8))


class MXFP8W64(MXW64):
    id = 3
    rule = MXFP8
    activation_dtype = torch.float8_e4m3fn


class MXFP4W64(MXW64):
    id = 4
    rule = MXFP4
    activation_dtype = torch.uint8


def _pack_w64(plan, b, sb, weights, scales):
    from . import _check_launch

    stream = torch.cuda.current_stream(plan.device)
    _check_launch(plan.lib.glptx_pack_weights(
        plan.handle, b.data_ptr(), sb.data_ptr(), weights.data_ptr(), scales.data_ptr(), stream.cuda_stream,
    ))
    b.record_stream(stream)
    sb.record_stream(stream)
    return weights, scales


class FP8Channel(LocalScales):
    """Row-major E4M3 weights and one FP32 scale per output channel."""

    id = 5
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
        if (k % s.k_alignment or n % s.n_alignment or b.dtype != s.weight_dtype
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
    rule = FP8_BLOCK


PACKERS = {
    "gemlite_fp8_channel": FP8Channel,
    "gemlite_fp8_block": FP8Block,
    "gemlite_mxfp4_w64_k64": MXFP4W64,
    "gemlite_mxfp8_w64_k32": MXFP8W64,
    "gemlite_2d_e4m3_g16": NVFP4Linear,
    "gemlite_nvfp4_w64_lane4": NVFP4W64,
}
BY_ID = {packer.id: packer for packer in PACKERS.values()}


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
    expected = BY_ID[layout_id].rule.width(k)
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
    weight, scales, packed_k = rule.prepare(weight, scales, n, k, packed)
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

