# SPDX-License-Identifier: Apache-2.0
"""gemlite LinearMethod schemes: FP8 block / per-tensor, NVFP4, MXFP4,
INT8 (A16W8, A8W8), A16Wn GPTQ/HQQ, A16Wn AWQ, GGUF, and compressed-tensors
wrappers for NVFP4/MXFP4/MXFP8."""

from __future__ import annotations

import logging
import os

import torch

from gemlite.helper import (
    A4W4_MXFP_dynamic, A4W4_NVFP_dynamic, A8W4_MXFP_dynamic, A8W8_fp8_dynamic,
    A8W8_int8_dynamic, A8W8_MXFP_dynamic,
    A16W2_HQQ_INT, A16W4_HQQ_INT, A16W4_MXFP, A16W4_NVFP,
    A16W8_HQQ_INT, A16W8_INT8, A16W8_FP8,
)
from gemlite.triton_kernels.config import BLOCK_QUANT_SIZE

from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsScheme, CompressedTensorsW4A4Fp4,
    CompressedTensorsW8A8Fp8, CompressedTensorsW8A8Int8,
    CompressedTensorsW8A16Fp8,
    CompressedTensorsWNA16,
)
try:
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW4A16Fp4 as _CompressedTensorsW4A16Fp4Base,
    )
    _CT_NVFP4_USES_A16_FLAG = False
except ImportError:
    # vLLM >= 0.23 folds W4A16 into W4A4Fp4(use_a16=True).
    _CompressedTensorsW4A16Fp4Base = CompressedTensorsW4A4Fp4
    _CT_NVFP4_USES_A16_FLAG = True
try:
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW4A16Mxfp4 as _CompressedTensorsMxfp4Base,
    )
except ImportError:
    # vLLM >= 0.23 uses one loader for both the SM100+ W4A4 kernel and its
    # weight-only fallback. GemLite chooses the execution mode below.
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW4A4Mxfp4 as _CompressedTensorsMxfp4Base,
    )
try:
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW8A8Mxfp8,
    )
except ImportError:
    # Older vLLM versions have no compressed-tensors MXFP8 loader.
    CompressedTensorsW8A8Mxfp8 = None

from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
from vllm.model_executor.layers.quantization.utils.w8a8_utils import (
    convert_to_channelwise,
)
try:
    from vllm.model_executor.layers.quantization.gguf import GGUFLinearMethod
except ModuleNotFoundError:
    from vllm.model_executor.layers.linear import LinearMethodBase
    GGUFLinearMethod = LinearMethodBase

from .common import (
    GemliteApplyMixin, GemliteCTApplyMixin, StockWrappedGemliteMethod,
    clear_layer_attrs, save_cache,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------

HQQ_INT_BY_BITS = {2: A16W2_HQQ_INT, 4: A16W4_HQQ_INT, 8: A16W8_HQQ_INT}


def _scalar_max_fp32(t):
    return (t.max() if t.ndim else t).to(torch.float32)


def _fp8_channel_scales(layer, weight):
    """Expand serialized tensor/shard scales to the rows GemLite consumes."""
    scales = layer.weight_scale.data.view(-1, 1)
    rows = weight.shape[0]
    if scales.numel() == rows:
        return scales.contiguous()
    if scales.numel() == 1:
        return scales.expand(rows, 1).contiguous()
    widths = layer.logical_widths
    if scales.numel() != len(widths) or sum(widths) != rows:
        raise ValueError(
            f"FP8 scale count {scales.numel()} does not match {rows} rows "
            f"or logical shard widths {widths}"
        )
    return convert_to_channelwise(scales, widths).contiguous()


def _mx_scales(layer):
    """vLLM stores E8M0 exponent bytes; GemLite accepts typed E8M0 values."""
    scales = layer.weight_scale.data
    if scales.dtype == torch.uint8:
        return scales.view(torch.float8_e8m0fnu)
    if scales.dtype == torch.float8_e8m0fnu:
        return scales
    raise ValueError(f"Unsupported MX weight_scale dtype: {scales.dtype}")


def _pick_dtype(obj, *, attr: str = "orig_dtype", default=torch.bfloat16):
    """Prefer obj.<attr>, fall back to default. Handles the None sentinel too."""
    return getattr(obj, attr, None) or default


def _resolve_group_size(cfg, K: int) -> int:
    """GPTQ/AWQ/CT group_size convention: -1 (or missing/None) = per-channel."""
    gs = getattr(cfg, "group_size", -1)
    return K if not gs or gs == -1 else gs


def _ptx_input_policy(gl):
    """Select input quantization and GEMM order independently at load time."""
    if not getattr(gl, "_ptx_meta", ()):
        return False, False
    from vllm import config
    from gemlite.ptx.packing import BY_ID, FP8_BLOCK, FP8_CHANNEL, MXFP8, NVFP4

    current = getattr(config, "get_current_vllm_config_or_none", None)
    spec = getattr(current(), "speculative_config", None) if current else None
    dflash = getattr(spec, "method", None) == "dflash"
    rule = BY_ID[gl._ptx_meta[0]].rule
    ordered = dflash and rule in (FP8_BLOCK, FP8_CHANNEL, MXFP8, NVFP4)
    setting = os.getenv("VLLM_GEMLITE_USE_VLLM_QUANT", "auto")
    if setting == "auto":
        use_vllm = ordered and (rule is not NVFP4 or gl.input_meta_scale is not None)
    else:
        use_vllm = setting == "1"
    return use_vllm, ordered


def _attach(layer, gl, cleanup):
    """Set gemlite_linear, drop the stock tensors, empty cache, save autotune."""
    layer.gemlite_linear = gl
    use_vllm, gl._ptx_ordered = _ptx_input_policy(gl)
    if use_vllm:
        from .input_quant import InputQuant
        layer.gemlite_input_quant = InputQuant(gl)
        layer.requires_unquantized_input = bool(layer.gemlite_input_quant.padding)
        layer._input_quant_key = layer.gemlite_input_quant.key
        layer._input_scale_layout = None
    else:
        layer.requires_unquantized_input = True
        if hasattr(layer, "_input_quant_key"):
            layer._input_quant_key = None
    clear_layer_attrs(layer, cleanup)
    torch.cuda.empty_cache()
    save_cache()


def _build_hqq_int(*, bits: int, W_q, scales, zeros, device, dtype):
    """Dispatch to A16W{bits}_HQQ_INT and build a GemLiteLinear."""
    return HQQ_INT_BY_BITS[bits](device=device, dtype=dtype).from_weights(
        W_q=W_q, scales=scales, zeros=zeros, bias=None,
    )


# AWQ packs 8 nibbles per int32 with the permutation [0,4,1,5,2,6,3,7]; stock
# (GPTQ / CT / HQQ) uses the identity order. The `awq=True` flag on
# unpack_int32 selects between them.
_AWQ_SHIFTS = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], dtype=torch.int32)


def unpack_int32(packed: torch.Tensor, bits: int, pack_dim: int,
                 awq: bool = False) -> torch.Tensor:
    """int32 [R, C] -> uint8, bit-unpacked along pack_dim."""
    pack_factor = 32 // bits
    mask = (1 << bits) - 1
    if awq:
        assert bits == 4, "AWQ nibble interleave is 4-bit only"
        shifts = _AWQ_SHIFTS.to(packed.device) * bits
    else:
        shifts = torch.arange(pack_factor, device=packed.device,
                              dtype=torch.int32) * bits
    out = ((packed.unsqueeze(-1) >> shifts) & mask).to(torch.uint8)
    R, C = packed.shape
    if pack_dim == 1:
        return out.reshape(R, C * pack_factor)
    return out.permute(0, 2, 1).reshape(R * pack_factor, C)


# ---------------------------------------------------------------------------
# FP8 (inherits weight-loading from Fp8LinearMethod; not StockWrapped)
# ---------------------------------------------------------------------------

_FP8_CLEANUP = ("weight", "weight_scale", "weight_scale_inv", "input_scale")


class _GemliteFp8Base(GemliteApplyMixin, Fp8LinearMethod):
    pass


class GemliteFp8BlockLinearMethod(_GemliteFp8Base):
    """DeepSeek-style block-FP8 (weight_scale_inv [N//B, K//B])."""

    def process_weights_after_loading(self, layer) -> None:
        assert self.block_quant and self.weight_block_size is not None
        bn, bk = self.weight_block_size
        assert bn == BLOCK_QUANT_SIZE and bk == BLOCK_QUANT_SIZE, (
            f"gemlite block FP8 requires {BLOCK_QUANT_SIZE}x{BLOCK_QUANT_SIZE}, "
            f"got {self.weight_block_size}"
        )
        w = layer.weight.data
        gl = A8W8_fp8_dynamic(
            device=w.device, dtype=layer.orig_dtype, block_quant=True,
        ).from_weights(w, bias=None, scales=layer.weight_scale_inv.data)
        _attach(layer, gl, _FP8_CLEANUP)
        # vLLM's DeepGEMM warmup detects block-FP8 layers through this stock
        # kernel selector.  GemLite has replaced the stock tensors above, so
        # leaving it set makes recent vLLM nightlies try to warm up DeepGEMM
        # against a layer that no longer has ``weight`` / ``weight_scale``.
        self.fp8_linear = None


class GemliteFp8PerTensorLinearMethod(_GemliteFp8Base):
    """Per-tensor / per-channel FP8 with dynamic or 16-bit activations."""

    def __init__(self, quant_config, weight_only=False):
        super().__init__(quant_config)
        self.weight_only = weight_only

    def process_weights_after_loading(self, layer) -> None:
        assert not self.block_quant
        w = layer.weight.data
        scale = _fp8_channel_scales(layer, w)
        if self.weight_only:
            processor = A16W8_FP8(device=w.device, dtype=layer.orig_dtype)
        else:
            processor = A8W8_fp8_dynamic(
                device=w.device, dtype=layer.orig_dtype, block_quant=False,
            )
        gl = processor.from_weights(w, bias=None, scales=scale)
        _attach(layer, gl, _FP8_CLEANUP)
        self.fp8_linear = None


# ---------------------------------------------------------------------------
# NVFP4 (ModelOpt)
# ---------------------------------------------------------------------------

_NVFP4_CLEANUP = ("weight", "weight_scale", "weight_scale_2",
                  "input_scale", "input_scale_inv", "alpha")


class GemliteNvFp4LinearMethod(StockWrappedGemliteMethod):
    """ModelOpt's weight_scale_2 = global_amax/(448*6); gemlite's meta_scale
    is the reciprocal."""

    def process_weights_after_loading(self, layer) -> None:
        w = layer.weight.data
        weight_scale = _scalar_max_fp32(layer.weight_scale_2.data)

        input_scale = None
        _is = getattr(layer, "input_scale", None)
        if _is is not None:
            input_scale = _scalar_max_fp32(_is.data if hasattr(_is, "data") else _is)

        gl = A4W4_NVFP_dynamic(
            device=w.device, dtype=_pick_dtype(layer),
        ).from_weights(
            weight=w, scales=layer.weight_scale.data,
            meta_scale=1.0 / weight_scale, packed=True,
        )
        if input_scale is not None:
            gl._set_nvfp4_input_scale(1.0 / input_scale, checkpoint_alpha=weight_scale * input_scale)
            gl._frozen_calibration = True
        _attach(layer, gl, _NVFP4_CLEANUP)


# ---------------------------------------------------------------------------
# MXFP4 weight-only
# ---------------------------------------------------------------------------

_MXFP4_CLEANUP = ("weight", "weight_packed", "weight_scale",
                  "weight_global_scale", "weight_scale_2")


class GemliteMxfp4WeightOnlyLinearMethod(StockWrappedGemliteMethod):
    def process_weights_after_loading(self, layer) -> None:
        w = (getattr(layer, "weight_packed", None) or layer.weight).data
        gl = A16W4_MXFP(
            device=w.device, dtype=_pick_dtype(layer),
        ).from_packed_weights(
            W_q_packed=w, scales=layer.weight_scale.data, bias=None,
        )
        _attach(layer, gl, _MXFP4_CLEANUP)


# ---------------------------------------------------------------------------
# INT8 (A16W8 weight-only, A8W8 dynamic)
# ---------------------------------------------------------------------------

_INT8_CLEANUP = ("weight", "weight_scale", "input_scale")


def _pack_channelwise_int8(layer, helper_cls):
    w = layer.weight.data
    scale = layer.weight_scale.data.view(-1, 1)
    return helper_cls(device=w.device, dtype=_pick_dtype(layer)).from_weights(
        weight=w, bias=None, scales=scale,
    )


class GemliteA16W8Int8LinearMethod(StockWrappedGemliteMethod):
    def process_weights_after_loading(self, layer) -> None:
        _attach(layer, _pack_channelwise_int8(layer, A16W8_INT8), _INT8_CLEANUP)


class GemliteA8W8Int8DynamicLinearMethod(StockWrappedGemliteMethod):
    def process_weights_after_loading(self, layer) -> None:
        _attach(layer, _pack_channelwise_int8(layer, A8W8_int8_dynamic),
                _INT8_CLEANUP)


# ---------------------------------------------------------------------------
# A16Wn INT (HQQ / GPTQ / GPTQMarlin)
# ---------------------------------------------------------------------------

_INT4_CLEANUP = ("qweight", "qzeros", "scales", "g_idx", "exllama_state")


def _normalize_zeros(qzeros, *, bits, packed_dim, N, G, out_dtype,
                     gptq_v1_plus_one=False):
    """int32-packed qzeros -> [N, G] out_dtype. Returns None if empty."""
    if qzeros is None or not isinstance(qzeros, torch.Tensor) or qzeros.numel() == 0:
        return None

    if qzeros.dtype == torch.int32:
        z = unpack_int32(qzeros, bits, pack_dim=packed_dim)
        if gptq_v1_plus_one:
            z = (z.to(torch.int32) + 1).to(torch.uint8)
        z = z.to(out_dtype)
    else:
        z = qzeros.to(out_dtype)

    if z.shape == (N, G):
        return z.contiguous()
    if z.shape == (G, N):
        return z.t().contiguous()
    raise ValueError(f"qzeros shape {tuple(z.shape)}; want [N={N}, G={G}] or [G, N]")


def _gptq_perm_from_g_idx(g_idx, K, group_size):
    """[K] permutation that sorts g_idx so GPTQ groups are contiguous; None if
    g_idx is trivial (k // group_size)."""
    if g_idx is None:
        return None
    g = g_idx.data if hasattr(g_idx, "data") else g_idx
    if not isinstance(g, torch.Tensor) or g.numel() != K:
        return None
    g = g.to(torch.int64)
    trivial = torch.arange(K, device=g.device, dtype=torch.int64) // group_size
    if torch.equal(g, trivial):
        return None
    return torch.argsort(g, stable=True)


class GemliteA16W4GroupLinearMethod(StockWrappedGemliteMethod):
    """HQQ / GPTQ int weight-only (4 or 8 bit) via A16W{4,8}_HQQ_INT."""

    def __init__(self, quant_config, stock_method,
                 weight_bits=4, qweight_pack_dim=0, qzeros_pack_dim=1,
                 gptq_v1_plus_one=True):
        super().__init__(quant_config, stock_method)
        assert weight_bits in (4, 8), f"A16W{weight_bits} unsupported"
        self.weight_bits = weight_bits
        self.qweight_pack_dim = qweight_pack_dim
        self.qzeros_pack_dim = qzeros_pack_dim
        self.gptq_v1_plus_one = gptq_v1_plus_one

    def apply(self, layer, x, bias=None):
        perm = getattr(layer, "gemlite_act_perm", None)
        if perm is not None:
            x = x.index_select(-1, perm)
        out = layer.gemlite_linear(x)
        return out if bias is None else out + bias

    def process_weights_after_loading(self, layer) -> None:
        qweight = layer.qweight.data
        scales = layer.scales.data

        W_q_kn = unpack_int32(qweight, self.weight_bits,
                              pack_dim=self.qweight_pack_dim)
        K, N = W_q_kn.shape
        group_size = _resolve_group_size(self.quant_config, K)
        G = K // group_size

        # GPTQ desc_act=True: sort W_q rows by argsort(g_idx) so groups become
        # contiguous; each HQQ group of group_size rows maps to one GPTQ group
        # and shares scales/zeros exactly. apply() gathers x by the same perm.
        perm = _gptq_perm_from_g_idx(getattr(layer, "g_idx", None),
                                     K=K, group_size=group_size)
        if perm is not None:
            W_q_kn = W_q_kn.index_select(0, perm).contiguous()
        W_q = W_q_kn.t().contiguous()

        scales_ng = scales.t().contiguous()
        zeros = _normalize_zeros(
            getattr(layer, "qzeros", None),
            bits=self.weight_bits, packed_dim=self.qzeros_pack_dim,
            N=N, G=G, out_dtype=scales_ng.dtype,
            gptq_v1_plus_one=self.gptq_v1_plus_one,
        )
        if zeros is None:
            zeros = torch.zeros_like(scales_ng)

        gl = _build_hqq_int(
            bits=self.weight_bits, W_q=W_q, scales=scales_ng, zeros=zeros,
            device=qweight.device, dtype=scales.dtype,
        )
        if perm is not None:
            layer.gemlite_act_perm = perm.to(torch.int32)
        _attach(layer, gl, _INT4_CLEANUP)


# ---------------------------------------------------------------------------
# A16Wn AWQ / AWQMarlin
# ---------------------------------------------------------------------------

_AWQ_CLEANUP = ("qweight", "qzeros", "scales", "g_idx", "workspace")


class GemliteAwqLinearMethod(StockWrappedGemliteMethod):
    """AWQ via A16W{4,8}_HQQ_INT. Handles both `awq` and `awq_marlin` — the
    raw tensor layout is identical."""

    def __init__(self, quant_config, stock_method,
                 weight_bits=4, zero_point=True):
        super().__init__(quant_config, stock_method)
        assert weight_bits in (4, 8), f"AWQ A16W{weight_bits} unsupported"
        self.weight_bits = weight_bits
        self.zero_point = zero_point

    def process_weights_after_loading(self, layer) -> None:
        qweight = layer.qweight.data   # int32 [K, N//8]
        scales = layer.scales.data     # fp16  [G, N]

        W_q_kn = unpack_int32(qweight, self.weight_bits, pack_dim=1, awq=True)
        K, N = W_q_kn.shape
        W_q = W_q_kn.t().contiguous()

        group_size = _resolve_group_size(self.quant_config, K)
        G = K // group_size
        assert scales.shape == (G, N), (
            f"scales shape {tuple(scales.shape)} != [G={G}, N={N}]"
        )

        scales_ng = scales.t().contiguous()
        if self.zero_point:
            z = unpack_int32(layer.qzeros.data, self.weight_bits,
                             pack_dim=1, awq=True)
            zeros = z.t().contiguous().to(scales.dtype)
        else:
            zeros = torch.zeros_like(scales_ng)

        gl = _build_hqq_int(
            bits=self.weight_bits, W_q=W_q, scales=scales_ng, zeros=zeros,
            device=qweight.device, dtype=scales.dtype,
        )
        _attach(layer, gl, _AWQ_CLEANUP)


# ---------------------------------------------------------------------------
# compressed-tensors wrappers
# ---------------------------------------------------------------------------

class GemliteCTW8A8Fp8(GemliteCTApplyMixin, CompressedTensorsW8A8Fp8):
    """Compressed-tensors FP8 with dynamic activations."""

    def process_weights_after_loading(self, layer) -> None:
        assert not self.is_static_input_scheme
        weight = layer.weight.data
        block_quant = self.weight_block_size is not None
        scales = layer.weight_scale.data
        if block_quant:
            assert self.weight_block_size == [BLOCK_QUANT_SIZE,
                                              BLOCK_QUANT_SIZE], (
                f"gemlite block FP8 requires "
                f"{BLOCK_QUANT_SIZE}x{BLOCK_QUANT_SIZE}, "
                f"got {self.weight_block_size}"
            )
        else:
            scales = _fp8_channel_scales(layer, weight)
        gl = A8W8_fp8_dynamic(
            device=weight.device, dtype=layer.orig_dtype,
            block_quant=block_quant,
        ).from_weights(
            weight, bias=None, scales=scales,
        )
        # Drop the loader's unused FP8 kernel so vLLM reports the active scheme.
        self.fp8_linear = None
        _attach(layer, gl, ("weight", "weight_scale", "input_scale"))


class GemliteCTW8A16Fp8(GemliteCTApplyMixin, CompressedTensorsW8A16Fp8):
    """Serialized tensor/channel FP8 weights with BF16/FP16 activations."""

    def process_weights_after_loading(self, layer) -> None:
        assert self.weight_block_size is None
        weight = layer.weight.data
        gl = A16W8_FP8(
            device=weight.device, dtype=layer.orig_dtype,
        ).from_weights(
            weight, bias=None, scales=_fp8_channel_scales(layer, weight),
        )
        _attach(layer, gl, ("weight", "weight_scale", "input_scale"))
        self.linear_kernel = None


class GemliteCTW8A8Int8(GemliteCTApplyMixin, CompressedTensorsW8A8Int8):
    """Compressed-tensors channel-wise INT8 with dynamic token activations."""

    def create_weights(self, layer, output_partition_sizes,
                       input_size_per_partition, params_dtype, weight_loader,
                       **kwargs) -> None:
        layer.orig_dtype = params_dtype
        return super().create_weights(
            layer=layer,
            output_partition_sizes=output_partition_sizes,
            input_size_per_partition=input_size_per_partition,
            params_dtype=params_dtype,
            weight_loader=weight_loader,
            **kwargs,
        )

    def process_weights_after_loading(self, layer) -> None:
        assert not self.is_static_input_scheme
        assert self.input_symmetric
        weight = layer.weight.data
        scales = layer.weight_scale.data.view(-1, 1)
        if scales.numel() == 1:
            scales = scales.expand(weight.shape[0], 1).contiguous()
        gl = A8W8_int8_dynamic(
            device=weight.device, dtype=layer.orig_dtype,
        ).from_weights(weight, bias=None, scales=scales)
        _attach(
            layer,
            gl,
            ("weight", "weight_scale", "input_scale", "input_zero_point",
             "azp_adj"),
        )


def _attach_mxfp8(layer):
    w = layer.weight.data
    scales = _mx_scales(layer)
    from gemlite import get_backend
    groups = (w.shape[1] + 31) // 32 if get_backend() == "ptx" else w.shape[1] // 32
    if w.dtype != torch.float8_e4m3fn or scales.shape != (w.shape[0], groups):
        raise ValueError(f"Invalid MXFP8 weights {w.dtype} {w.shape} or scales {scales.shape}")
    helper = A8W8_MXFP_dynamic(device=w.device, dtype=layer.params_dtype, post_scale=False)
    gl = helper.from_packed_weights(w, scales=scales)
    _attach(layer, gl, ("weight", "weight_scale"))


class GemliteMxFp8LinearMethod(StockWrappedGemliteMethod):
    """ModelOpt stores E4M3 weights and one E8M0 scale per 32 inputs."""

    def process_weights_after_loading(self, layer):
        _attach_mxfp8(layer)


if CompressedTensorsW8A8Mxfp8 is not None:
    class GemliteCTW8A8Mxfp8(GemliteCTApplyMixin, CompressedTensorsW8A8Mxfp8):
        def process_weights_after_loading(self, layer):
            _attach_mxfp8(layer)
            # Drop the loader's unused kernel so vLLM reports the active scheme.
            self.kernel = None
else:
    GemliteCTW8A8Mxfp8 = None


class GemliteCTW4A4Fp4(GemliteCTApplyMixin, CompressedTensorsW4A4Fp4):
    """W4A4 NVFP4.

    CT checkpoints store `weight_global_scale = 448*6/amax(W)` and
    `input_global_scale = 448*6/amax(x)` (see stock vLLM's
    `compressed_tensors_w4a4_nvfp4.py`). Gemlite's A4W4_NVFP_dynamic helper:
      - stores `meta_scale` verbatim (kernel uses it as-is), so we pass CT's
        `weight_global_scale` directly.
      - accepts ModelOpt input scales. CT already stores the quantizer
        multiplier, so set it directly to avoid a reciprocal round trip.
    """

    def process_weights_after_loading(self, layer) -> None:
        w = layer.weight_packed.data
        gl = A4W4_NVFP_dynamic(
            device=w.device, dtype=_pick_dtype(layer, attr="params_dtype"),
        ).from_weights(
            weight=w, scales=layer.weight_scale.data,
            meta_scale=_scalar_max_fp32(layer.weight_global_scale),
            packed=True,
        )
        gl._set_nvfp4_input_scale(_scalar_max_fp32(layer.input_global_scale))
        gl._frozen_calibration = True
        # Drop the loader's unused kernel so vLLM reports the active scheme.
        self.kernel = None
        _attach(layer, gl, ("weight_packed", "weight_scale",
                            "weight_global_scale", "input_global_scale", "alpha"))


class GemliteCTW4A16Fp4(GemliteCTApplyMixin, _CompressedTensorsW4A16Fp4Base):
    """W4A16 NVFP4 — weight-only NVFP4."""

    def __init__(self) -> None:
        if _CT_NVFP4_USES_A16_FLAG:
            super().__init__(use_a16=True)
        else:
            super().__init__()

    def process_weights_after_loading(self, layer) -> None:
        w = layer.weight_packed.data
        wg = getattr(layer, "weight_global_scale", None)
        gl = A16W4_NVFP(
            device=w.device, dtype=_pick_dtype(layer, attr="params_dtype"),
        ).from_packed_weights(
            weight_packed=w, scales=layer.weight_scale.data,
            meta_scale=_scalar_max_fp32(wg) if wg is not None else None,
        )
        _attach(layer, gl, ("weight_packed", "weight_scale", "weight_global_scale"))


class GemliteCTW4A8Mxfp4(GemliteCTApplyMixin, _CompressedTensorsMxfp4Base):
    """W4A8 MXFP4 weights with dynamic MXFP8 activations."""

    def process_weights_after_loading(self, layer) -> None:
        w = layer.weight_packed.data
        gl = A8W4_MXFP_dynamic(
            device=w.device, dtype=_pick_dtype(layer, attr="params_dtype"),
            post_scale=False,
        ).from_packed_weights(
            weight_packed=w, scales=_mx_scales(layer), bias=None,
        )
        _attach(layer, gl, ("weight_packed", "weight_scale"))


class GemliteCTW4A4Mxfp4(GemliteCTApplyMixin, _CompressedTensorsMxfp4Base):
    """W4A4 MXFP4 — dynamically quantized MXFP4 activations."""

    def process_weights_after_loading(self, layer) -> None:
        w = layer.weight_packed.data
        gl = A4W4_MXFP_dynamic(
            device=w.device, dtype=_pick_dtype(layer, attr="params_dtype"),
        ).from_packed_weights(
            weight_packed=w, scales=_mx_scales(layer), bias=None,
        )
        _attach(layer, gl, ("weight_packed", "weight_scale"))
        self.kernel = None


class GemliteCTW4A16Mxfp4(GemliteCTApplyMixin, _CompressedTensorsMxfp4Base):
    """W4A16 MXFP4 — e8m0 scales, no global scale."""

    def process_weights_after_loading(self, layer) -> None:
        w = layer.weight_packed.data
        gl = A16W4_MXFP(
            device=w.device, dtype=_pick_dtype(layer, attr="params_dtype"),
        ).from_packed_weights(
            W_q_packed=w, scales=_mx_scales(layer), bias=None,
        )
        _attach(layer, gl, ("weight_packed", "weight_scale"))


# ---------------------------------------------------------------------------
# compressed-tensors WNA16 int (pack_quantized, type=int) -> A16W{4,8}_HQQ_INT
# ---------------------------------------------------------------------------

_CT_WNA16_CLEANUP = ("weight_packed", "weight_scale", "weight_zero_point",
                     "weight_shape", "weight_g_idx")


class GemliteCTWNA16Int(GemliteCTApplyMixin, CompressedTensorsWNA16):
    """CT pack_quantized W{4,8}A16 int. Expects weight_packed [N, K//8] int32,
    weight_scale [N, K/gs]; asym adds weight_zero_point [N//8, K/gs] int32.
    Does not handle actorder='group' (caller routes to stock)."""

    def __init__(self, num_bits: int, *args, **kwargs) -> None:
        super().__init__(num_bits=num_bits, *args, **kwargs)
        self.num_bits = num_bits  # parent takes it but doesn't store it

    def process_weights_after_loading(self, layer) -> None:
        wp = layer.weight_packed.data
        scales = layer.weight_scale.data

        W_q = unpack_int32(wp, self.num_bits, pack_dim=1)       # [N, K]
        N, K = W_q.shape
        G = K // _resolve_group_size(self, K)
        assert scales.shape == (N, G), (
            f"scales shape {tuple(scales.shape)} != [N={N}, G={G}]"
        )

        if self.symmetric:
            zeros = torch.full((N, G), 1 << (self.num_bits - 1),
                               dtype=scales.dtype, device=scales.device)
        else:
            zeros = unpack_int32(layer.weight_zero_point.data,
                                 self.num_bits, pack_dim=0).to(scales.dtype)
            assert zeros.shape == (N, G), zeros.shape

        gl = _build_hqq_int(
            bits=self.num_bits, W_q=W_q, scales=scales, zeros=zeros,
            device=wp.device,
            dtype=_pick_dtype(layer, attr="params_dtype", default=scales.dtype),
        )
        _attach(layer, gl, _CT_WNA16_CLEANUP)


# ---------------------------------------------------------------------------
# GGUF (Q4_0 / Q4_1 / Q4_K / Q8_0 / Q2_K -> A16W{2,4,8}_HQQ_INT)
# ---------------------------------------------------------------------------

class GemliteGGUFLinearMethod(GemliteApplyMixin, GGUFLinearMethod):
    """GGUF weight-only via A16W{2,4,8}_HQQ_INT for supported block types.

    Inherits create_weights from stock GGUFLinearMethod, runs the stock
    padded-weight materialization, then decodes each shard and attaches a
    GemLiteLinear. apply() always routes through gemlite_linear so
    torch.compile never traces stock's ggml_mul_mat_a8 path."""

    def process_weights_after_loading(self, layer):
        # Stock pads shards across N, sets up qweight.shard_offset_map /
        # shard_weight_type, re-registers qweight as a Parameter. Need all
        # of that before decoding.
        super().process_weights_after_loading(layer)
        prefix = getattr(layer, "prefix", "") or layer.__class__.__name__

        try:
            gl = self._build_gemlite(layer)
        except Exception as e:
            logger.warning("Failed to use gemlite at %s (%s: %s), reverting to stock",
                           prefix, type(e).__name__, e)
            layer.quant_method = GGUFLinearMethod(self.quant_config)
            return
        if gl is None:
            logger.warning("Unsupported GGUF ggml_type at %s, reverting to stock",
                           prefix)
            layer.quant_method = GGUFLinearMethod(self.quant_config)
            return

        logger.warning("gemlite GGUF attached at %s", prefix)
        layer.gemlite_linear = gl
        # NOTE: do NOT clear layer.qweight / layer.qweight_type. GGUF's qweight
        # is a Parameter that torch.compile captures as a graph input when
        # tracing the embedding layer; setting it to None triggers
        # copy_misaligned_inputs -> AssertionError during profile_run. Costs
        # ~weight_size VRAM until model init completes.
        torch.cuda.empty_cache()
        save_cache()

    @staticmethod
    def _collect_shards(qweight, qw_type):
        """[(ggml_type, bytes_blob)] in apply() order; unpads fused shards."""
        shard_offset_map = getattr(qweight, "shard_offset_map", None)
        if shard_offset_map is None:
            return [(int(qw_type.weight_type), qweight.data.contiguous())]

        shard_ids = list(qweight.shard_id)
        if "q" in shard_ids:
            shard_ids = ["q", "k", "v"]  # canonicalize QKV
        out = []
        for i in shard_ids:
            s, e, nb = shard_offset_map[i]
            out.append((int(qw_type.shard_weight_type[i]),
                        qweight.data[s:e, :nb].contiguous()))
        return out

    def _build_gemlite(self, layer):
        from .gguf_loader import _decoders, decode, supported_ggml_types

        qweight = layer.qweight
        shards = self._collect_shards(qweight, layer.qweight_type)

        supported = supported_ggml_types()
        if any(t not in supported for t, _ in shards):
            return None
        nbits_set = {_decoders()[t][0] for t, _ in shards}
        if len(nbits_set) != 1:
            return None  # mixed bitwidths: fall back
        nbits = nbits_set.pop()

        # tensor_shape = (out_total, in_per_partition), set in create_weights.
        K = qweight.tensor_shape[1] if hasattr(qweight, "tensor_shape") else None
        if K is None:
            return None

        dtype = _pick_dtype(self, attr="params_dtype", default=torch.float16)
        parts = [decode(t, blob, K, dtype=dtype) for t, blob in shards]
        W_q = torch.cat([p[0] for p in parts], dim=0).contiguous()
        scales = torch.cat([p[1] for p in parts], dim=0).contiguous()
        zeros = torch.cat([p[2] for p in parts], dim=0).contiguous()

        return _build_hqq_int(
            bits=nbits, W_q=W_q, scales=scales, zeros=zeros,
            device=W_q.device, dtype=dtype,
        )
