# SPDX-License-Identifier: Apache-2.0
# Written by Dr. Hicham Badri @Mobius Labs GmbH - 2025

from typing import Tuple
from functools import lru_cache
import torch
from torch import Tensor
import triton
import triton.language as tl
from triton.language.extra import libdevice
from .triton_kernels.utils import IS_HIP, get_closest_m, is_gated_activation, pre_activation_function, tile_mask
from .dtypes import *

GEMLITE_ENABLE_PTX_FP4_PACK = None  # Automatic until explicitly overridden.


@lru_cache(maxsize=None)
def _has_fp4_pack(device):
    if torch.cuda.get_device_capability(device)[0] < 10:
        return False
    from triton.knobs import nvidia
    version = getattr(getattr(nvidia, "ptxas_blackwell", None), "version", None)
    return bool(version and int(version.split(".")[0]) >= 13)


def _use_fp4_pack(device):
    if GEMLITE_ENABLE_PTX_FP4_PACK is not None:
        return GEMLITE_ENABLE_PTX_FP4_PACK
    return not IS_HIP and _has_fp4_pack(device)


def set_ptx_fp4_pack_flag(enabled: bool):
    global GEMLITE_ENABLE_PTX_FP4_PACK
    GEMLITE_ENABLE_PTX_FP4_PACK = enabled

#Get dtype min/max range based on compute dtype
def get_dtype_range(compute_dtype: torch.dtype) -> float:
    if(compute_dtype.is_floating_point):
        dtype_info = torch.finfo(compute_dtype)
    else:
        dtype_info = torch.iinfo(compute_dtype)
    return dtype_info.min, dtype_info.max

def _make_fp4_tables(device):
    """Only materialize the lookup tables on devices actually using FP4."""
    values = torch.tensor(
        [0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.],
        dtype=torch.float32, device=device,
    )
    thresholds = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.], dtype=torch.float32, device=device)
    return values, thresholds


_cached_fp4_tables = lru_cache(maxsize=None)(_make_fp4_tables)


def _fp4_tables(device):
    # Let Dynamo lift constants into the graph without caching a fake tensor.
    if torch.compiler.is_compiling():
        return _make_fp4_tables(device)
    return _cached_fp4_tables(device)


class WeightQuantizerMXFP:
    def __init__(self, compute_dtype=torch.bfloat16, device="cuda:0"):
        self.compute_dtype = compute_dtype
        self.device        = device

    def round_to_closest_fp4(self, tensor):
        values, thresholds = _fp4_tables(tensor.device)
        out = values[:8][torch.searchsorted(thresholds.to(tensor.dtype), tensor.abs())].to(tensor.dtype)
        out *= tensor.sign()
        return out

    def to_index(self, W_q):
        assert W_q.is_floating_point(), "Input should be floating point fp4 values."
        values, _ = _fp4_tables(W_q.device)
        return (
            (W_q.view(-1, 1) == values.to(W_q.dtype).view(1, -1))
            .to(torch.uint8)
            .argmax(dim=1)
            .to(torch.uint8)
            .view(W_q.shape)
        )

    @torch.compile(fullgraph=True)
    def quantize_mxfp8(
        self,
        W: torch.Tensor,
        index: bool = False,
        mx_fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    ) -> (torch.Tensor, torch.Tensor):
        group_size: int = 32
        eps_exp: int = -30
        eps: float = 2 ** eps_exp
        min_val = torch.finfo(mx_fp8_dtype).min
        max_val = torch.finfo(mx_fp8_dtype).max

        W_flat = W.view(-1, group_size).float()
        ideal_scale = W_flat.abs().amax(dim=1, keepdim=True)
        ideal_scale /= max_val

        scales = (2 ** torch.ceil(torch.log2(ideal_scale))).clamp_(min=eps)

        W_q = (W_flat / scales).clamp_(min=min_val, max=max_val)
        scales = scales.to(torch.float8_e8m0fnu)

        if(index):
            W_q = W_q.to(mx_fp8_dtype)
        else:
            W_q = W_q.to(mx_fp8_dtype).to(W_flat.dtype)

        return W_q, scales
    
    @torch.compile(fullgraph=True)
    def quantize_mxfp4(
        self, W: torch.Tensor, window_size: int = 0, index: bool = False
    ) -> (torch.Tensor, torch.Tensor):
        group_size: int = 32
        eps_exp: int = -30
        eps: float = 2 ** eps_exp
        W_nbits = 4
        max_val = 6

        W_flat = W.view(-1, group_size).float()
        ideal_scale = W_flat.abs().amax(dim=1, keepdim=True)
        ideal_scale /= max_val

        if(window_size == 0):
            scales = 2 ** torch.ceil(torch.log2(ideal_scale))
        else:
            initial_log2_scales = torch.ceil(torch.log2(ideal_scale))
            search_offsets = torch.arange(
                -window_size,
                window_size + 1,
                device=W.device,
                dtype=initial_log2_scales.dtype,
            ).view(1, -1)
            candidate_scales = torch.pow(2, initial_log2_scales + search_offsets)
            candidate_scales[candidate_scales < eps] = eps

            W_q_candidates = self.round_to_closest_fp4(W_flat.unsqueeze(1) / candidate_scales.unsqueeze(-1))
            W_r_candidates = W_q_candidates * candidate_scales.unsqueeze(-1)
            errors = (W_flat.unsqueeze(1) - W_r_candidates).abs().mean(dim=-1)
            scales = torch.gather(candidate_scales, 1, torch.argmin(errors, dim=1, keepdim=True))

        scales = scales.clamp_(eps)
        W_q = self.round_to_closest_fp4(W_flat / scales)
        scales = scales.to(torch.float8_e8m0fnu)

        if(index):
            W_q = self.to_index(W_q)
        return W_q, scales
    
    @torch.compile(fullgraph=True)
    def quantize_nvfp4(
        self, W: torch.Tensor, window_size: int = 0, index: bool = False,
    ) -> (torch.Tensor, torch.Tensor, torch.Tensor):

        group_size: int = 16
        eps: float = 1e-6
        W_nbits = 4
        max_val = 6
        fp8_dtype = torch.float8_e4m3fn #This is for Nvidia only.
        max_fp8 = torch.finfo(fp8_dtype).max #448

        W_flat = W.view(-1, group_size).float()
        ideal_scale = W_flat.abs().amax(dim=1, keepdim=True)
        ideal_scale /= max_val
        meta_scales = (max_fp8 / ideal_scale.max().clamp_(min=eps)).float()
        ideal_scale *= meta_scales
        ideal_scale = ideal_scale.clamp_(max=max_fp8).to(fp8_dtype)

        if(window_size == 0):
            scales = ideal_scale
        else:
            search_offsets = torch.arange(
                -window_size, window_size + 1, device=W.device, dtype=torch.int
            ).view(1, -1)

            candidate_scales = (
                (ideal_scale.view(torch.int8) + search_offsets)
                .clamp_(-128, 127)
                .to(torch.int8)
            )

            #Avoid nan in int8 range (-1, 127 as int8 as e4m3 nans)
            candidate_scales[candidate_scales==-1] = 1
            candidate_scales[candidate_scales==127] = 1
            candidate_scales = candidate_scales.view(fp8_dtype).float()
            candidate_scales[candidate_scales < eps] = eps

            W_q_candidates = self.round_to_closest_fp4(W_flat.unsqueeze(1) * (meta_scales / candidate_scales).unsqueeze(-1))
            W_r_candidates = W_q_candidates * (candidate_scales / meta_scales).unsqueeze(-1)
            errors = (W_flat.unsqueeze(1) - W_r_candidates).abs().mean(dim=-1)
            scales = torch.gather(candidate_scales, 1, torch.argmin(errors, dim=1, keepdim=True)).to(fp8_dtype)

        scales_full = (scales.to(W_flat.dtype) / meta_scales).clamp_(min=eps)
        W_q = self.round_to_closest_fp4(W_flat / scales_full)

        if(index):
            W_q = self.to_index(W_q)

        return W_q, scales, meta_scales

    def dequantize(self, W_q, scales, shape = None, dtype = None, meta_scales = None):
        if(W_q.dtype == torch.uint8): #from indices
            values, _ = _fp4_tables(W_q.device)
            W_q = values[W_q.int()]

        group_size = W_q.numel() // scales.numel()
        out = (W_q.view([-1, group_size]).float() * scales.reshape(-1, 1).float())
        if meta_scales is not None:
            out = out / meta_scales
        if(shape is not None):
            out = out.view(shape)
        return out.to(self.compute_dtype if dtype is None else dtype)

####################################################################################################################
#INT8 / FP8 per-token activations
####################################################################################################################
def _activation_width(tensor, pre_activation):
    gated = is_gated_activation(pre_activation)
    if not gated and pre_activation not in ("none", "silu", "gelu", "gelu_tanh", "relu2"):
        raise ValueError(f"Unknown pre_activation: {pre_activation!r}")
    width = tensor.shape[-1]
    if not width or (gated and width % 2):
        raise ValueError(f"Invalid input width {width} for {pre_activation}")
    return width // 2 if gated else width


def _pre_activation_torch(tensor, pre_activation):
    # Keep this outside the compiled reference so Inductor preserves the
    # rounding to input dtype before the FP32 scale reduction.
    if pre_activation == "none":
        return tensor
    width = _activation_width(tensor, pre_activation)
    x = tensor[..., :width].float()
    if pre_activation in ("silu", "silu_and_mul"):
        x = torch.nn.functional.silu(x)
    elif pre_activation == "relu2":
        x = torch.relu(x).square()
    else:
        approx = "tanh" if pre_activation in ("gelu_tanh", "gelu_tanh_and_mul") else "none"
        x = torch.nn.functional.gelu(x, approximate=approx)
    if is_gated_activation(pre_activation):
        x = x * tensor[..., width:].float()
    return x.to(tensor.dtype)


@triton.jit
def _load_activation(ptrs, mask, up_offset: tl.constexpr, pre_activation: tl.constexpr):
    x = tl.load(ptrs, mask=mask, other=None if mask is None else 0.)
    return pre_activation_function(x, pre_activation, ptrs + up_offset, mask)


def scale_activations_per_token_torch(
    tensor: Tensor, w_dtype: torch.dtype, fp32_scale: bool = True, *, pre_activation: str = "none",
) -> Tuple[Tensor, Tensor]:
    tensor = _pre_activation_torch(tensor, pre_activation)
    return _scale_activations_per_token_torch(tensor, w_dtype, fp32_scale)


@torch.compile(fullgraph=True)
def _scale_activations_per_token_torch(tensor, w_dtype, fp32_scale):
    min_val, max_val = get_dtype_range(w_dtype)
    if fp32_scale:
        tensor = tensor.to(torch.float32, copy=False)
    out = tensor.reshape(-1, tensor.shape[-1])
    scales = torch.abs(out).amax(axis=1, keepdim=True)
    scales.div_(max_val)
    scales.clamp_(min=1e-6)
    out = (out / scales).clamp_(min_val, max_val)
    if not w_dtype.is_floating_point:
        out.round_()
    return out.to(dtype=w_dtype).view(tensor.shape), scales


@triton.jit
def round_triton_nvidia(tensor):
    return libdevice.round(tensor)

@triton.jit
def round_triton_amd(tensor):
    return libdevice.floor(tensor + 0.50)

if IS_HIP:
    round_triton = round_triton_amd
else:
    round_triton = round_triton_nvidia


_BLOCK_ALIGNMENT = {"EVEN_M": lambda args: args["M"] % args["BLOCK_SIZE_M"] == 0}


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE_M': 1}, num_warps=8, num_stages=1),
        triton.Config({'BLOCK_SIZE_M': 2}, num_warps=8, num_stages=1),
        triton.Config({'BLOCK_SIZE_M': 4}, num_warps=8, num_stages=1),
    ],
    key=['M_CLOSEST', 'K', 'OUTPUT_K', 'PRE_ACTIVATION'],
)
@triton.heuristics(_BLOCK_ALIGNMENT)
@triton.jit
def scale_activations_per_token_triton_kernel(
    tensor_ptr, scale_ptr, y_ptr,
    M, K: tl.constexpr, M_CLOSEST,
    stride_m: tl.constexpr, stride_k: tl.constexpr,
    stride_sm: tl.constexpr,
    min_val: tl.constexpr, max_val: tl.constexpr,
    fp32_scale: tl.constexpr, ROUND: tl.constexpr,
    PRE_ACTIVATION: tl.constexpr, OUTPUT_K: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    start_pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    num_tiles = tl.cdiv(M, BLOCK_SIZE_M)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    for pid_m in range(start_pid, num_tiles, num_programs):
        offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        mask = tile_mask(offs_m, offs_k, M, K, EVEN_M, K == BLOCK_SIZE_K)
        offsets = offs_m[:, None].to(tl.int64) * stride_m + offs_k[None, :] * stride_k
        tensor = _load_activation(tensor_ptr + offsets, mask, K * stride_k, PRE_ACTIVATION)
        if fp32_scale:
            tensor = tensor.to(tl.float32)

        scales_x = tl.max(tl.abs(tensor), axis=1) / max_val
        scales_x = tl.maximum(scales_x, 1e-6)
        tensor = tensor / scales_x[:, None]
        tensor = tl.minimum(tl.maximum(tensor, min_val), max_val)
        if ROUND:
            tensor = round_triton(tensor)

        # Input rows may be strided or contain both gate and up.
        out = y_ptr + offs_m[:, None].to(tl.int64) * OUTPUT_K + offs_k[None, :]
        tl.store(out, tensor, mask=tile_mask(offs_m, offs_k, M, OUTPUT_K, EVEN_M, OUTPUT_K == BLOCK_SIZE_K))
        tl.store(scale_ptr + offs_m * stride_sm, scales_x, mask=None if EVEN_M else offs_m < M)


def scale_activations_per_token_triton(
    tensor: Tensor, w_dtype: torch.dtype, fp32_scale: bool = True, *,
    pre_activation: str = "none", output_width=None,
) -> Tuple[Tensor, Tensor]:
    min_val, max_val = get_dtype_range(w_dtype)
    k = _activation_width(tensor, pre_activation)
    out_k = k if output_width is None else output_width
    if out_k < k:
        raise ValueError("Invalid quantized output width")
    x = tensor.reshape(-1, tensor.shape[-1])
    m = x.shape[0]
    scales = torch.empty((m, 1), dtype=torch.float32 if fp32_scale else tensor.dtype, device=tensor.device)
    y = torch.empty((*tensor.shape[:-1], out_k), dtype=w_dtype, device=tensor.device)
    if m:
        sms = torch.cuda.get_device_properties(x.device).multi_processor_count
        grid = lambda meta: (min(sms, triton.cdiv(m, meta['BLOCK_SIZE_M'])),)
        scale_activations_per_token_triton_kernel[grid](
            x, scales, y, m, k, get_closest_m(m),
            x.stride(0), x.stride(1), scales.stride(0),
            min_val=min_val, max_val=max_val,
            fp32_scale=fp32_scale, ROUND=not w_dtype.is_floating_point,
            PRE_ACTIVATION=pre_activation, OUTPUT_K=out_k,
            BLOCK_SIZE_K=triton.next_power_of_2(out_k),
        )
    return y, scales


####################################################################################################################
#MXFP8
####################################################################################################################
@triton.jit
def next_power_of_2_triton(val, eps_exp: tl.constexpr):
    xi = tl.cast(val, tl.uint32, bitcast=True)
    exp  = (xi >> 23) & 0xFF
    mant = xi & 0x7FFFFF
    exp += tl.where(mant != 0, 1, 0)
    exp = tl.maximum(tl.minimum(exp, 254), 127 + eps_exp)
    scales = tl.cast(exp << 23, tl.float32, bitcast=True)
    return scales, exp


####################################################################################################################
#MXFP8
####################################################################################################################
@torch.compile(fullgraph=True)
def scale_activations_mxfp8_torch(
    tensor: Tensor, w_dtype: torch.dtype = torch.float8_e4m3fn
) -> Tuple[Tensor, Tensor]:

    group_size: int = 32
    eps_exp: int = -30
    eps: float = 2 ** eps_exp
    min_val, max_val = get_dtype_range(w_dtype)

    orig_shape = tensor.shape
    tensor = tensor.view(-1, tensor.shape[-1])
    inter_shape = tensor.shape

    pad_rows = (group_size - inter_shape[0] % group_size) % group_size
    if(pad_rows > 0):
        tensor = torch.nn.functional.pad(tensor, (0, 0, 0, pad_rows))
    post_pad_shape = tensor.shape

    W_flat = tensor.view(-1, group_size).float()
    scales = W_flat.abs().amax(dim=1, keepdim=True)
    scales /= max_val
    scales = (2 ** torch.ceil(torch.log2(scales))).clamp_(eps) 

    W_q = (W_flat / scales).clamp_(min_val, max_val).to(w_dtype)
    if(pad_rows > 0):
        W_q = W_q.view(post_pad_shape)[:inter_shape[0], :]

    W_q = W_q.view(orig_shape)
    scales = (
        scales.to(torch.float8_e8m0fnu)
        .view(torch.uint8)
        .view(post_pad_shape[0], post_pad_shape[1] // group_size)
    )

    return W_q, scales


def _pack_fp4_torch(x: Tensor) -> Tensor:
    # E2M1 midpoint ties go to the even code, including signed zero.
    v = x.abs()
    code = ((v > 0.25).to(torch.uint8) + (v >= 0.75)
            + (v > 1.25) + (v >= 1.75)
            + (v > 2.5) + (v >= 3.5) + (v > 5.0))
    code |= torch.signbit(x).to(torch.uint8) << 3
    return code[:, ::2] | (code[:, 1::2] << 4)


@torch.compile(fullgraph=True)
def scale_activations_mxfp4_torch(tensor: Tensor) -> Tuple[Tensor, Tensor]:
    group_size: int = 32
    eps_exp: int = -30
    eps: float = 2 ** eps_exp
    max_val: float = 6

    orig_shape = tensor.shape
    tensor = tensor.view(-1, tensor.shape[-1])
    inter_shape = tensor.shape

    pad_rows = (group_size - inter_shape[0] % group_size) % group_size
    if(pad_rows > 0):
        tensor = torch.nn.functional.pad(tensor, (0, 0, 0, pad_rows))
    post_pad_shape = tensor.shape

    W_flat = tensor.view(-1, group_size).float()
    scales = W_flat.abs().amax(dim=1, keepdim=True)
    scales /= max_val
    scales = (2 ** torch.ceil(torch.log2(scales))).clamp_(eps)

    W_q = W_flat / scales
    W_q = _pack_fp4_torch(W_q.view(post_pad_shape)[:inter_shape[0]])

    #Reshape scales
    scales = (
        scales.to(torch.float8_e8m0fnu)
        .view(torch.uint8)
        .view(post_pad_shape[0], post_pad_shape[1] // group_size)
    )
    return W_q, scales

@torch.compile(fullgraph=True)
def scale_activations_nvfp4_torch(tensor: Tensor, meta_scale=None) -> Tuple[Tensor, Tensor]:
    group_size: int = 16
    eps: float = 1e-6
    max_val: float = 6
    fp8_dtype = torch.float8_e4m3fn #Support Nvidia only
    max_fp8 = torch.finfo(fp8_dtype).max #448

    orig_shape = tensor.shape
    tensor = tensor.view(-1, tensor.shape[-1])
    inter_shape = tensor.shape

    pad_rows = (group_size - inter_shape[0] % group_size) % group_size
    if(pad_rows > 0):
        tensor = torch.nn.functional.pad(tensor, (0, 0, 0, pad_rows))
    post_pad_shape = tensor.shape

    W_flat = tensor.view(-1, group_size).float()
    scales = W_flat.abs().amax(dim=1, keepdim=True)
    scales /= max_val
    meta_scales = meta_scale if meta_scale is not None else (max_fp8 / scales.max().clamp_(min=eps)).float()
    scales *= meta_scales
    scales = scales.clamp(max=max_fp8).to(fp8_dtype).to(W_flat.dtype)

    W_q = W_flat / (scales / meta_scales).clamp_min(eps)
    W_q = _pack_fp4_torch(W_q.view(post_pad_shape)[:inter_shape[0]])

    #Reshape scales
    scales = (
        scales
        .to(fp8_dtype)
        .view(post_pad_shape[0], post_pad_shape[1] // group_size)
    )
    return W_q, scales, meta_scales.float()


# Group-scaled activations. Each program owns one or more complete scale groups.
def _activation_configs():
    tiles = [
        (4, 128, 2), (8, 128, 4), (16, 64, 4),
        (16, 128, 4), (16, 256, 4), (32, 64, 4), (32, 256, 8),
    ]
    return [
        triton.Config(dict(BLOCK_SIZE_M=bm, BLOCK_SIZE_K=bk), num_warps=warps, num_stages=1)
        for bm, bk, warps in tiles
    ]


def _prune_activation_configs(configs, named_args, **kwargs):
    m, k = named_args['M_CLOSEST'], named_args['K']
    if named_args.get('DYNAMIC'):
        # The global reduction needs a resident grid with a fixed tile size.
        return [triton.Config(dict(BLOCK_SIZE_M=32 if m >= 32 else 16, BLOCK_SIZE_K=256),
                              num_warps=4, num_stages=1)]
    # Small tiles expose more parallelism for decode. Once even the largest
    # tile supplies four blocks per SM, avoid paying for many narrow tiles.
    sms = torch.cuda.get_device_properties(named_args['X'].device).multi_processor_count
    wide = m >= 32 and k >= 128 and m * k >= 4 * sms * 32 * 256
    min_rows = 16 if wide else (8 if m > 32 else 4)
    return [
        c for c in configs
        if min_rows <= c.kwargs['BLOCK_SIZE_M'] <= max(16, m)
        and (128 if wide else 64) <= c.kwargs['BLOCK_SIZE_K'] <= max(64, k)
        and (m > 64 or c.kwargs['BLOCK_SIZE_K'] <= 128)
    ]


def _activation_input(tensor, group_size, pre_activation, output_width=None):
    width = _activation_width(tensor, pre_activation)
    x = tensor.contiguous().view(-1, tensor.shape[-1])
    # Keep each row independent. Only the packed output has a padded last group.
    k = triton.cdiv(width, group_size) * group_size
    if output_width is not None:
        if output_width < k or output_width % group_size:
            raise ValueError("Invalid quantized output width")
        k = output_width
    return x, k, triton.cdiv(x.shape[0], group_size) * group_size


# The grid covers all scale rows, including padding. Even a tile-aligned
# input can have extra programs that must not read or write actual data.
_ACTIVATION_ALIGNMENT = {
    "EVEN_M": lambda args: (args["M"] == args["M_PADDED"]
                            and args["M"] % args["BLOCK_SIZE_M"] == 0),
    "EVEN_PADDED_M": lambda args: args["M_PADDED"] % args["BLOCK_SIZE_M"] == 0,
}


@triton.jit
def _activation_tile(X, rows, cols, M, K: tl.constexpr, STRIDE: tl.constexpr,
                     PRE_ACTIVATION: tl.constexpr, EVEN_M: tl.constexpr):
    # The up projection starts at the logical width, before any K padding.
    width: tl.constexpr = STRIDE // 2 if is_gated_activation(PRE_ACTIVATION) else STRIDE
    mask = tile_mask(rows, cols, M, width, EVEN_M, width == K and K % cols.shape[0] == 0)
    ptrs = X + rows[:, None].to(tl.int64) * STRIDE + cols[None, :]
    return _load_activation(ptrs, mask, width, PRE_ACTIVATION).to(tl.float32)


@triton.jit
def _store_group_scales(S, scales, rows, tile_k, M, M_PADDED, K: tl.constexpr,
                        GROUP_SIZE: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                        IDENTITY: tl.constexpr, EVEN_M: tl.constexpr, EVEN_PADDED_M: tl.constexpr):
    groups: tl.constexpr = BK // GROUP_SIZE
    cols = tile_k * groups + tl.arange(0, groups)
    values = tl.reshape(scales, (BM, groups))
    # Use the identity only for padding. Valid zero groups retain their own scale.
    if not EVEN_M:
        values = tl.where(rows[:, None] < M, values, tl.full((BM, groups), IDENTITY, dtype=values.dtype))
    tl.store(S + rows[:, None] * (K // GROUP_SIZE) + cols[None, :], values,
             mask=tile_mask(rows, cols, M_PADDED, K // GROUP_SIZE, EVEN_PADDED_M, K % BK == 0))


@triton.jit
def _pack_fp4(values, BM: tl.constexpr, BK: tl.constexpr, PTX_PACK: tl.constexpr):
    pairs = tl.reshape(values, (BM, BK // 2, 2))
    if PTX_PACK:
        # Convert directly from FP32 to avoid double rounding near E2M1 midpoints.
        lo, hi = tl.split(pairs)
        return tl.inline_asm_elementwise(
            asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; cvt.u32.u8 $0, tmp; }",
            constraints="=r,f,f", args=[lo, hi], dtype=tl.int32, is_pure=True, pack=1,
        ).to(tl.uint8)
    else:
        # Round halfway cases to the even code and preserve the sign of zero.
        v = tl.abs(pairs)
        code = ((v > 0.25).to(tl.int32) + (v >= 0.75).to(tl.int32)
                + (v > 1.25).to(tl.int32) + (v >= 1.75).to(tl.int32)
                + (v > 2.5).to(tl.int32) + (v >= 3.5).to(tl.int32)
                + (v > 5.).to(tl.int32))
        sign = (pairs.to(tl.uint32, bitcast=True) >> 28) & 8
        lo, hi = tl.split((code | sign).to(tl.uint8))
        return lo | (hi << 4)


@triton.jit
def _fp4_tile(X, Y, S, M, M_PADDED, K: tl.constexpr, STRIDE: tl.constexpr,
              tile_m, tile_k, meta_scale, GROUP_SIZE: tl.constexpr,
              PRE_ACTIVATION: tl.constexpr, PTX_PACK: tl.constexpr,
              BM: tl.constexpr, BK: tl.constexpr, EVEN_M: tl.constexpr, EVEN_PADDED_M: tl.constexpr):
    rows = tile_m * BM + tl.arange(0, BM)
    cols = tile_k * BK + tl.arange(0, BK)
    x = _activation_tile(X, rows, cols, M, K, STRIDE, PRE_ACTIVATION, EVEN_M)
    groups = tl.reshape(x, (BM * BK // GROUP_SIZE, GROUP_SIZE))
    amax = tl.max(tl.abs(groups), axis=1, keep_dims=True)
    if GROUP_SIZE == 16:
        # NVFP4 stores E4M3 scales relative to one tensor-wide multiplier.
        encoded = tl.minimum((amax / 6.) * meta_scale, 448.).to(tl.float8e4nv)
        scale = tl.maximum(encoded.to(tl.float32) / meta_scale, 1e-6)
    else:
        scale, encoded = next_power_of_2_triton(amax / 6., -30)

    packed = _pack_fp4(groups / scale, BM, BK, PTX_PACK)
    packed_cols = tile_k * (BK // 2) + tl.arange(0, BK // 2)
    tl.store(Y + rows[:, None].to(tl.int64) * (K // 2) + packed_cols[None, :], packed,
             mask=tile_mask(rows, packed_cols, M, K // 2, EVEN_M, K % BK == 0))
    _store_group_scales(S, encoded, rows, tile_k, M, M_PADDED, K, GROUP_SIZE,
                        BM, BK, 1 if GROUP_SIZE == 16 else 127, EVEN_M, EVEN_PADDED_M)


@triton.autotune(
    configs=_activation_configs(),
    key=['M_CLOSEST', 'STRIDE', 'PRE_ACTIVATION', 'PTX_PACK'],
    prune_configs_by={'early_config_prune': _prune_activation_configs},
)
@triton.heuristics(_ACTIVATION_ALIGNMENT)
@triton.jit
def scale_activations_mxfp4_triton_kernel(
    X, Y, S, M, M_PADDED, K: tl.constexpr, M_CLOSEST, STRIDE: tl.constexpr,
    PRE_ACTIVATION: tl.constexpr, PTX_PACK: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_PADDED_M: tl.constexpr,
):
    _fp4_tile(X, Y, S, M, M_PADDED, K, STRIDE, tl.program_id(0), tl.program_id(1),
              None, 32, PRE_ACTIVATION, PTX_PACK, BLOCK_SIZE_M, BLOCK_SIZE_K,
              EVEN_M, EVEN_PADDED_M)


@triton.autotune(
    configs=_activation_configs(),
    key=['M_CLOSEST', 'STRIDE', 'PRE_ACTIVATION'],
    prune_configs_by={'early_config_prune': _prune_activation_configs},
)
@triton.heuristics(_ACTIVATION_ALIGNMENT)
@triton.jit
def scale_activations_mxfp8_triton_kernel(
    X, Y, S, M, M_PADDED, K: tl.constexpr, M_CLOSEST, STRIDE: tl.constexpr,
    PRE_ACTIVATION: tl.constexpr, MIN_VAL: tl.constexpr, MAX_VAL: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_PADDED_M: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    cols = tl.program_id(1) * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
    x = _activation_tile(X, rows, cols, M, K, STRIDE, PRE_ACTIVATION, EVEN_M)
    groups = tl.reshape(x, (BLOCK_SIZE_M * BLOCK_SIZE_K // 32, 32))
    amax = tl.max(tl.abs(groups), axis=1, keep_dims=True)
    scale, encoded = next_power_of_2_triton(amax / MAX_VAL, -30)
    out = tl.clamp(groups * (1. / scale), MIN_VAL, MAX_VAL).to(Y.dtype.element_ty)
    tl.store(Y + rows[:, None].to(tl.int64) * K + cols[None, :],
             tl.reshape(out, (BLOCK_SIZE_M, BLOCK_SIZE_K)),
             mask=tile_mask(rows, cols, M, K, EVEN_M, K % BLOCK_SIZE_K == 0))
    _store_group_scales(S, encoded, rows, tl.program_id(1), M, M_PADDED, K,
                        32, BLOCK_SIZE_M, BLOCK_SIZE_K, 127, EVEN_M, EVEN_PADDED_M)


# Keep reduction state private to each stream. The returned scale has its own
# storage, so later calls cannot overwrite previously returned results.
_nvfp4_workspace = {}


def _nvfp4_scratch(device):
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    if key not in _nvfp4_workspace:
        _nvfp4_workspace[key] = (
            torch.zeros(1, device=device, dtype=torch.float32),
            torch.zeros(1, device=device, dtype=torch.int32),
            torch.zeros(1, device=device, dtype=torch.int64),
        )
    return _nvfp4_workspace[key]


@triton.jit
def _nvfp4_global_scale(X, META, AMAX, COUNTER, STATE, M, K: tl.constexpr,
                        STRIDE: tl.constexpr, PRE_ACTIVATION: tl.constexpr,
                        tiles, tiles_k, BM: tl.constexpr, BK: tl.constexpr, EVEN_M: tl.constexpr):
    # Read the previous epoch before arriving at the grid barrier.
    previous = tl.atomic_add(STATE, 0, sem="relaxed")
    local_max = tl.full((1,), 0., tl.float32)
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        rows = (tile // tiles_k) * BM + tl.arange(0, BM)
        cols = (tile % tiles_k) * BK + tl.arange(0, BK)
        x = _activation_tile(X, rows, cols, M, K, STRIDE, PRE_ACTIVATION, EVEN_M)
        local_max = tl.maximum(local_max, tl.max(tl.abs(x)))

    # Publish the scale and epoch together. Only the last program resets scratch.
    tl.atomic_max(AMAX, tl.max(local_max, axis=0), sem="relaxed")
    arrived = tl.atomic_add(COUNTER, 1, sem="acq_rel")
    if arrived == tl.num_programs(0) - 1:
        scale = 2688. / tl.maximum(tl.load(AMAX, cache_modifier=".cg"), 1e-6)
        tl.store(META, scale)
        tl.store(AMAX, 0.)
        tl.store(COUNTER, 0)
        bits = scale.to(tl.uint32, bitcast=True).to(tl.int64)
        epoch = ((previous >> 32) + 1) << 32
        tl.atomic_xchg(STATE, epoch | bits, sem="release")
    else:
        state = tl.atomic_add(STATE, 0, sem="acquire")
        while state == previous:
            state = tl.atomic_add(STATE, 0, sem="acquire")
        scale = (state & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
    return scale


@triton.autotune(
    configs=_activation_configs(),
    key=['M_CLOSEST', 'K', 'STRIDE', 'PRE_ACTIVATION', 'PTX_PACK', 'DYNAMIC'],
    prune_configs_by={'early_config_prune': _prune_activation_configs},
)
@triton.heuristics(_ACTIVATION_ALIGNMENT)
@triton.jit
def scale_activations_nvfp4_triton_kernel(
    X, Y, S, META, AMAX, COUNTER, STATE, M, M_PADDED, K: tl.constexpr,
    M_CLOSEST, STRIDE: tl.constexpr, PRE_ACTIVATION: tl.constexpr,
    PTX_PACK: tl.constexpr, DYNAMIC: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_PADDED_M: tl.constexpr,
):
    if DYNAMIC:
        tiles_k = tl.cdiv(K, BLOCK_SIZE_K)
        tiles = tl.cdiv(M_PADDED, BLOCK_SIZE_M) * tiles_k
        scale = _nvfp4_global_scale(X, META, AMAX, COUNTER, STATE, M, K, STRIDE,
                                    PRE_ACTIVATION, tiles, tiles_k, BLOCK_SIZE_M, BLOCK_SIZE_K, EVEN_M)
        for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
            _fp4_tile(X, Y, S, M, M_PADDED, K, STRIDE, tile // tiles_k, tile % tiles_k,
                      scale, 16, PRE_ACTIVATION, PTX_PACK, BLOCK_SIZE_M, BLOCK_SIZE_K,
                      EVEN_M, EVEN_PADDED_M)
    else:
        scale = tl.load(META).to(tl.float32)
        _fp4_tile(X, Y, S, M, M_PADDED, K, STRIDE, tl.program_id(0), tl.program_id(1),
                  scale, 16, PRE_ACTIVATION, PTX_PACK, BLOCK_SIZE_M, BLOCK_SIZE_K,
                  EVEN_M, EVEN_PADDED_M)


def _activation_grid(m_padded, k):
    return lambda cfg: (triton.cdiv(m_padded, cfg['BLOCK_SIZE_M']),
                        triton.cdiv(k, cfg['BLOCK_SIZE_K']))


def scale_activations_mxfp8_triton(
    tensor: Tensor, w_dtype: torch.dtype = torch.float8_e4m3fn, *, pre_activation: str = "none",
) -> Tuple[Tensor, Tensor]:
    x, k, padded = _activation_input(tensor, 32, pre_activation)
    m = x.shape[0]
    out = torch.empty((m, k), device=x.device, dtype=w_dtype)
    scales = torch.empty((padded, k // 32), device=x.device, dtype=torch.uint8)
    if m:
        scale_activations_mxfp8_triton_kernel[_activation_grid(padded, k)](
            x, out, scales, m, padded, k, get_closest_m(m), tensor.shape[-1],
            pre_activation, *get_dtype_range(w_dtype),
        )
    return out, scales


def scale_activations_mxfp4_triton(
    tensor: Tensor, *, pre_activation: str = "none",
) -> Tuple[Tensor, Tensor]:
    x, k, padded = _activation_input(tensor, 32, pre_activation)
    m = x.shape[0]
    out = torch.empty((m, k // 2), device=x.device, dtype=torch.uint8)
    scales = torch.empty((padded, k // 32), device=x.device, dtype=torch.uint8)
    if m:
        scale_activations_mxfp4_triton_kernel[_activation_grid(padded, k)](
            x, out, scales, m, padded, k, get_closest_m(m), tensor.shape[-1],
            pre_activation, _use_fp4_pack(x.device),
        )
    return out, scales


def scale_activations_nvfp4_triton(
    tensor: Tensor, meta_scale=None, *, pre_activation: str = "none", output_width=None, autotune=True,
) -> Tuple[Tensor, Tensor, Tensor]:
    x, k, padded = _activation_input(tensor, 16, pre_activation, output_width)
    m = x.shape[0]
    out = torch.empty((m, k // 2), device=x.device, dtype=torch.uint8)
    scales = torch.empty((padded, k // 16), device=x.device, dtype=torch.float8_e4m3fn)
    dynamic = meta_scale is None
    if dynamic:
        if not m:
            raise ValueError("Cannot compute a dynamic NVFP4 scale from empty input")
        meta_scale = torch.empty(1, device=x.device, dtype=torch.float32)
        amax, counter, state = _nvfp4_scratch(x.device)
        # All participants in the global reduction must fit on the device.
        sms = torch.cuda.get_device_properties(x.device).multi_processor_count

        def grid(cfg):
            tiles = triton.cdiv(padded, cfg['BLOCK_SIZE_M']) * triton.cdiv(k, cfg['BLOCK_SIZE_K'])
            return (min(tiles, sms),)
    else:
        amax = counter = state = None
        grid = _activation_grid(padded, k)
    if m:
        kernel = scale_activations_nvfp4_triton_kernel
        launch = {}
        if not autotune:
            # Offline SM120 NVFP4 prefill choices. Keep the alignment heuristics
            # and bypass the autotuner, including for a cold calibrated layer.
            kernel = kernel.fn
            wide = not dynamic and k > 8192
            launch = dict(BLOCK_SIZE_M=32 if dynamic or wide else 16, BLOCK_SIZE_K=256,
                          num_warps=8 if wide else 4, num_stages=1)
        kernel[grid](
            x, out, scales, meta_scale, amax, counter, state, m, padded, k,
            get_closest_m(m), tensor.shape[-1], pre_activation, _use_fp4_pack(x.device), dynamic, **launch,
        )
    return out, scales, meta_scale


#INT8 / FP8 per-block activations (block quantization)
####################################################################################################################
from .triton_kernels.config import BLOCK_QUANT_SIZE

def scale_activations_per_block_torch(
    tensor: Tensor, w_dtype: torch.dtype, block_size: int = BLOCK_QUANT_SIZE, *, pre_activation: str = "none",
) -> Tuple[Tensor, Tensor]:
    tensor = _pre_activation_torch(tensor, pre_activation)
    return _scale_activations_per_block_torch(tensor, w_dtype, block_size)


@torch.compile(fullgraph=True)
def _scale_activations_per_block_torch(tensor, w_dtype, block_size):
    min_val, max_val = get_dtype_range(w_dtype)
    out_shape = tensor.shape
    tensor = tensor.float().reshape(-1, tensor.shape[-1])
    M, K = tensor.shape
    assert K % block_size == 0, "K must be divisible by block_size for per-block activation quantization."

    # [M, K//B, B] -> amax over B
    t = tensor.view(M, K // block_size, block_size)
    scales = t.abs().amax(dim=-1) / max_val  # [M, K//B]
    scales = scales.clamp_(min=1e-6)
    out = t / scales.unsqueeze(-1)
    out = out.clamp_(min_val, max_val)
    if not w_dtype.is_floating_point:
        out = out.round_()
    out = out.to(dtype=w_dtype).view(out_shape)
    return out, scales.contiguous()


# Flatten the row and group axes to compute one amax per quantization block.
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE_M': 1,  'BLOCK_SIZE_K': 128},  num_warps=4, num_stages=1),
        triton.Config({'BLOCK_SIZE_M': 1,  'BLOCK_SIZE_K': 512},  num_warps=4, num_stages=2),
        triton.Config({'BLOCK_SIZE_M': 2,  'BLOCK_SIZE_K': 512},  num_warps=4, num_stages=2),
        triton.Config({'BLOCK_SIZE_M': 4,  'BLOCK_SIZE_K': 512},  num_warps=4, num_stages=2),
        triton.Config({'BLOCK_SIZE_M': 8,  'BLOCK_SIZE_K': 512},  num_warps=4, num_stages=2),
        triton.Config({'BLOCK_SIZE_M': 4,  'BLOCK_SIZE_K': 1024}, num_warps=8, num_stages=2),
        triton.Config({'BLOCK_SIZE_M': 8,  'BLOCK_SIZE_K': 1024}, num_warps=8, num_stages=2),
        triton.Config({'BLOCK_SIZE_M': 16, 'BLOCK_SIZE_K': 512},  num_warps=8, num_stages=2),
    ],
    key=['M_CLOSEST', 'K', 'GROUP_SIZE', 'PRE_ACTIVATION'],
)
@triton.heuristics(_BLOCK_ALIGNMENT)
@triton.jit
def scale_activations_per_block_triton_kernel(
    tensor_ptr, scale_ptr, y_ptr,
    M, K: tl.constexpr, M_CLOSEST,
    stride_m: tl.constexpr, stride_k: tl.constexpr,
    stride_sm: tl.constexpr, stride_sg: tl.constexpr,
    ROUND: tl.constexpr, PRE_ACTIVATION: tl.constexpr,
    min_val: tl.constexpr, max_val: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    GROUPS_PER_BLOCK: tl.constexpr = BLOCK_SIZE_K // GROUP_SIZE
    FLAT_M: tl.constexpr = BLOCK_SIZE_M * GROUPS_PER_BLOCK

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_k = pid_k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
    mask = tile_mask(offs_m, offs_k, M, K, EVEN_M, K % BLOCK_SIZE_K == 0)

    offsets = offs_m[:, None].to(tl.int64) * stride_m + offs_k[None, :] * stride_k
    x = _load_activation(tensor_ptr + offsets, mask, K * stride_k, PRE_ACTIVATION).to(tl.float32)

    x_flat = tl.reshape(x, (FLAT_M, GROUP_SIZE))
    amax = tl.max(tl.abs(x_flat), axis=1)
    scales_x = tl.maximum(amax / max_val, 1e-6)
    xq = x_flat * (1.0 / scales_x[:, None])
    xq = tl.clamp(xq, min_val, max_val)
    if ROUND:
        xq = round_triton(xq)

    xq = tl.reshape(xq, (BLOCK_SIZE_M, BLOCK_SIZE_K)).to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + offs_m[:, None].to(tl.int64) * K + offs_k[None, :], xq, mask=mask)

    scales_2d = tl.reshape(scales_x, (BLOCK_SIZE_M, GROUPS_PER_BLOCK))
    offs_g = pid_k * GROUPS_PER_BLOCK + tl.arange(0, GROUPS_PER_BLOCK)
    mask = tile_mask(offs_m, offs_g, M, K // GROUP_SIZE, EVEN_M, K % BLOCK_SIZE_K == 0)
    tl.store(scale_ptr + offs_m[:, None] * stride_sm + offs_g[None, :] * stride_sg, scales_2d, mask=mask)


def scale_activations_per_block_triton(
    tensor: Tensor, w_dtype: torch.dtype, block_size: int = BLOCK_QUANT_SIZE, *, pre_activation: str = "none",
) -> Tuple[Tensor, Tensor]:
    min_val, max_val = get_dtype_range(w_dtype)
    K = _activation_width(tensor, pre_activation)
    x = tensor.reshape(-1, tensor.shape[-1])
    M = x.shape[0]
    assert K % block_size == 0, "K must be divisible by block_size for per-block activation quantization."

    scales = torch.empty((M, K // block_size), dtype=torch.float32, device=tensor.device)
    y = torch.empty((*tensor.shape[:-1], K), dtype=w_dtype, device=tensor.device)
    if M:
        grid = lambda meta: (triton.cdiv(M, meta['BLOCK_SIZE_M']), triton.cdiv(K, meta['BLOCK_SIZE_K']))
        scale_activations_per_block_triton_kernel[grid](
            x, scales, y, M, K, get_closest_m(M),
            x.stride(0), x.stride(1), scales.stride(0), scales.stride(1),
            ROUND=not w_dtype.is_floating_point, PRE_ACTIVATION=pre_activation,
            min_val=min_val, max_val=max_val, GROUP_SIZE=block_size,
        )
    return y, scales


####################################################################################################################
scale_activations_per_token = scale_activations_per_token_triton
scale_activations_per_block = scale_activations_per_block_triton
scale_activations_mxfp8 = scale_activations_mxfp8_triton
scale_activations_mxfp4 = scale_activations_mxfp4_triton
scale_activations_nvfp4 = scale_activations_nvfp4_triton
