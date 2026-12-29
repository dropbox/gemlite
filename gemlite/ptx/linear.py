# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""Dense PTX inference. The PyTorch operator boundary is only needed during tracing."""
import ctypes as ct
import weakref
from struct import Struct
from typing import Optional

import torch
from torch import Tensor

from .. import core, ptx
from . import (_ACTIVATION, _cached_dispatch, _cached_plan, _check_launch,
               _driver, _large_linear, _scratch, _get_device, _stream_ptr)
from .packing import BY_ID, PACKERS

_lib = _driver()
# Native glptx_dense_args in gemlite_ptx.h. Pack integers in a single C call.
_packet = Struct("@PPii8QNP")
_dense_submit = _lib.glptx_dense_submit
_dense_submit.argtypes = [ct.c_void_p, ct.c_size_t]
_gemm_packet = Struct("@P7QNP")  # glptx_gemm_args
_gemm_submit = _lib.glptx_gemm_submit
_gemm_submit.argtypes = [ct.c_void_p, ct.c_size_t]
_scratch_bytes = _lib.glptx_dense_scratch_bytes
_is_capturing = torch.cuda.is_current_stream_capturing
_MAX_SAVED_SCRATCH = 1 << 20  # bytes per host thread


def _temporary(x, index, stream, need):
    # Keep at most one small, stream-local tensor per caller. Graph capture
    # must allocate from its own pool. Never retain large prefill workspaces.
    if need > _MAX_SAVED_SCRATCH or _is_capturing():
        return x.new_empty(need, dtype=torch.uint8)
    entry = getattr(_scratch, "last", None)
    if entry is not None and entry[0] == index and entry[1] == stream and entry[2] >= need:
        return entry[3]
    buf = x.new_empty(need, dtype=torch.uint8)
    _scratch.last = index, stream, need, buf
    return buf


def _acquire_plan(source, index, m, n, k, ordered):
    """Own the plan through submission, even if another thread evicts it."""
    dispatch = _cached_dispatch(source, torch.device("cuda", index), ordered=ordered)
    acquire = _lib.glptx_acquire_cached if _is_capturing() else _lib.glptx_acquire
    ptr = acquire(dispatch.handle, m, n, k)
    if not ptr:
        raise RuntimeError(_lib.glptx_error().decode())
    handle = ct.c_void_p(ptr)
    weakref.finalize(handle, _lib.glptx_release, ptr)
    quant = dispatch.quant_handle().value
    size = _scratch_bytes(ptr) if _lib.glptx_id(ptr) else None
    return handle, quant, size, PACKERS[dispatch.weight_layout], dispatch


def _layout(t):
    return t.device, t.dtype, t.shape, t.stride()


def prequantized(source, n, k, a, b, sa, sb, alpha, *, ordered=ptx.GEMM_ORDERED_K, out=None):
    """Launch a GEMM with native activation scales, without opening a quantizer."""
    if not a.is_cuda:
        raise ValueError("Prequantized activations must be on CUDA")
    index = a.get_device()
    if index != _get_device():
        with torch.cuda.device(index):
            return prequantized(source, n, k, a, b, sa, sb, alpha, ordered=ordered, out=out)

    m = a.size(0)
    if m * max(n, k) >= 2**31:
        return _large_linear(source, a, (b, sb), None, n, k, ordered=ordered, scales=sa, alpha=alpha, out=out)
    plans = ptx._PLAN_CACHE
    # Distinguish GEMM-only workspace from the fused quantize + GEMM slab.
    key = source, index, m, n, k, "gemm", ordered
    hit = plans.get(key)
    # The cache owns no operands. Validate a change of layout, but always
    # submit the current addresses, including replacements and storage offsets.
    if out is None:
        out = a.new_empty((m, n), dtype=torch.bfloat16)
    else:
        ptx._check_output_storage(out, a, b, sa, sb, alpha)
    layout = (_layout(a), _layout(b), _layout(sa), _layout(sb), _layout(out),
              None if alpha is None else (alpha.device, alpha.dtype, alpha.numel()))
    if hit is None:
        plan = ptx.Plan(source, m, n, k, a.device, ordered=ordered)
        size = plan.workspace_bytes
        previous = None
    else:
        plan, size, previous = hit
    if layout != previous:
        plan._validate_buffers((a, b, sa, sb, alpha, out))

    stream = _stream_ptr(index)
    scratch = _temporary(a, index, stream, size) if size else None
    packet = _gemm_packet.pack(plan.handle, a.data_ptr(), b.data_ptr(), sa.data_ptr(), sb.data_ptr(),
                               alpha.data_ptr() if alpha is not None else 0, out.data_ptr(),
                               scratch.data_ptr() if size else 0, size, stream)
    status = _gemm_submit(packet, len(packet))
    if status:
        _check_launch(status)
    if hit is None:
        # Retain the owned plan and the winning kernel's workspace after warmup.
        ptx._cache_plan(plans, key, (plan, plan.workspace_bytes, layout))
    return out


def forward(x, b, sb, bias, weight_scale, input_scale, alpha, layout, n, k, width, activation, cache=None, *,
            ordered=ptx.GEMM_ORDERED_K):
    if torch.compiler.is_compiling():
        source = core._PTX_SOURCE[BY_ID[layout].rule.key]
        # Expose the allocation to Inductor so consumers (such as 2D RoPE) tile
        # the GEMM output buffer consistently with preallocated ops.
        out = x.new_empty((*x.shape[:-1], n), dtype=torch.bfloat16)
        torch.ops.gemlite.forward_functional_ptx_out.default(
            out, x, b, sb, bias, weight_scale, input_scale, alpha, source, layout, n, k, width, activation, ordered)
        return out
    return _run(x, b, sb, bias, weight_scale, input_scale, alpha, None, layout, n, k, width, activation, cache, ordered)


def _dense_out(out: Tensor, x: Tensor, b: Tensor, sb: Tensor, bias: Optional[Tensor], weight_scale: Tensor,
               input_scale: Optional[Tensor], alpha: Optional[Tensor], source: str, layout: int,
               n: int, k: int, width: int, activation: str, ordered: bool = False) -> None:
    _run(x, b, sb, bias, weight_scale, input_scale, alpha, source, layout, n, k, width, activation, None, ordered, out=out)


def _dense(x: Tensor, b: Tensor, sb: Tensor, bias: Optional[Tensor], weight_scale: Tensor,
           input_scale: Optional[Tensor], alpha: Optional[Tensor], source: str, layout: int,
           n: int, k: int, width: int, activation: str, ordered: bool = False) -> Tensor:
    return _run(x, b, sb, bias, weight_scale, input_scale, alpha, source, layout, n, k, width, activation, None, ordered)


def _scalar_key(t):
    return None if t is None else (t.data_ptr(), t.get_device(), t.dtype, t.numel())


def _validate(b, sb, weight, scale, alpha, layout, n, k, width, activation):
    packer = BY_ID[layout]
    if packer.width(width) != k:
        raise ValueError("PTX kernel and packed layer weight layouts differ")
    packer.validate(b, sb, n, k)
    mode = _ACTIVATION.get(activation)
    if mode is None:
        raise ValueError(f"Unsupported activation {activation!r}")
    if (scale is None) != (alpha is None):
        raise ValueError("Expected both the calibrated activation scale and GEMM alpha")
    for t in (weight, scale, alpha):
        if t is not None and (t.device != b.device or t.dtype != torch.float32 or t.numel() != 1):
            raise ValueError("Expected an FP32 multiplier on the activation device")
    return mode, width * (2 if mode >= 5 else 1)


def _static_alpha(weight, scale, stream, cache):
    # A cached product must not outlive its inputs or race another stream.
    # The packer creates versioned scales even in inference mode. A caller
    # can still replace them with unversioned tensors. Never cache those.
    if cache is None or weight.is_inference() or scale.is_inference() or _is_capturing():
        return (1.0 / weight) * (1.0 / scale)
    key = (weight.data_ptr(), weight._version, scale.data_ptr(), scale._version, stream)
    last = cache.get("alpha")
    if last is None or last[0] != key or last[1] is not weight or last[2] is not scale:
        last = key, weight, scale, (1.0 / weight) * (1.0 / scale)
        cache["alpha"] = last
    return last[3]


def _run(x, b, sb, bias, weight_scale, input_scale, alpha, source, layout, n, k, width, activation, cache, ordered, out=None):
    index = x.get_device()
    if (not x.is_cuda or not b.is_cuda or not sb.is_cuda or
            b.get_device() != index or sb.get_device() != index):
        raise ValueError("PTX activations, weights and scales must be on the same CUDA device")
    if index != _get_device():
        with torch.cuda.device(index):
            return _run(x, b, sb, bias, weight_scale, input_scale, alpha, source, layout, n, k, width, activation, cache, ordered, out=out)
    dtype = x.dtype
    if dtype is not torch.bfloat16 and dtype is not torch.float16:
        raise ValueError("PTX expects BF16 or FP16 input")
    shape = x.shape
    if len(shape) == 2:
        m, stride = shape
        output_shape = m, n
    else:
        if not shape:
            raise ValueError("PTX requires at least one input dimension")
        stride = shape[-1]
        m = x.numel() // stride if stride else 0
        output_shape = (*shape[:-1], n)
    if not 0 < m < 2**31 or not core.enable_activation_scaling(m):
        raise ValueError("PTX requires a positive batch and quantized activations")
    b_ptr, sb_ptr = b.data_ptr(), sb.data_ptr()
    if cache is None:
        mode, expected = _validate(b, sb, weight_scale, input_scale, alpha, layout, n, k, width, activation)
        if source is None:
            source = core._PTX_SOURCE[BY_ID[layout].rule.key]
    else:
        # Storage can be replaced or resized without going through pack().
        # Check strides and dtypes too, even for same-address views.
        signature = (index, b_ptr, sb_ptr, b.shape, sb.shape, b.dtype, sb.dtype,
                     b.stride(), sb.stride(), layout, n, k, width, activation)
        if BY_ID[layout].has_alpha:
            signature += (_scalar_key(weight_scale),)
        if input_scale is not None or alpha is not None:
            signature += (_scalar_key(input_scale), _scalar_key(alpha))
        last = cache.get("weights")
        if last is None or last[0] is not core._PTX_SOURCE or last[1] != signature:
            mode, expected = _validate(b, sb, weight_scale, input_scale, alpha, layout, n, k, width, activation)
            source = core._PTX_SOURCE[BY_ID[layout].rule.key]
            last = core._PTX_SOURCE, signature, source, mode, expected
            cache["weights"] = last
        _, _, source, mode, expected = last
    if stride != expected or not 0 < stride < 2**31:
        raise ValueError("PTX activation width does not match the logical weight width")
    if not x.is_contiguous():
        x = x.contiguous()
    if m * max(n, k) >= 2**31:
        if not BY_ID[layout].rule.independent_rows or mode:
            raise ValueError("PTX dimensions exceed the supported indexing range")
        return _large_linear(source, x, (b, sb), bias, n, k, ordered=ordered, out=out)
    plans = ptx._PLAN_CACHE
    # A native quantizer can feed either profile. Keep their reduction orders separate.
    key = source, index, m, n, k, ordered
    hit = plans.get(key)
    handle, quant, size, packer, dispatch = hit if hit is not None else _acquire_plan(*key)
    if packer.id != layout:
        raise ValueError("PTX kernel and packed layer weight layouts differ")
    stream = _stream_ptr(index)
    weight = 0
    if packer.has_alpha and input_scale is None:
        if weight_scale is None:
            raise ValueError("Missing PTX weight multiplier")
        if core.GEMLITE_FAST_NVFP4:
            input_scale = core.GEMLITE_NVFP4_META_SCALES[index]
            alpha = _static_alpha(weight_scale, input_scale, stream, cache)
        elif dispatch.can_fuse_alpha:
            weight = weight_scale.data_ptr()
        else:
            # Legacy activation exports only return the activation multiplier.
            plan = _cached_plan(source, m, n, k, x.device, ordered=ordered)
            a, sa, multiplier = plan.quantize(x, pre_activation=activation)
            y = plan(a, b, sa, sb, (1.0 / weight_scale) * (1.0 / multiplier),
                     out=None if out is None else out.view(m, n)).view(output_shape)
            return y.add_(bias) if bias is not None else y
    elif not packer.has_alpha and input_scale is not None:
        raise ValueError("This PTX format uses local scales only")
    need = size if size is not None else _scratch_bytes(handle)
    scratch = _temporary(x, index, stream, need)
    if out is None:
        out = (torch.empty_like(x) if dtype is torch.bfloat16 and n == stride
               else x.new_empty(output_shape, dtype=torch.bfloat16))
    else:
        if (not out.is_cuda or out.get_device() != index or out.dtype is not torch.bfloat16
                or tuple(out.shape) != tuple(output_shape) or not out.is_contiguous()):
            raise ValueError("PTX output must be a contiguous BF16 CUDA tensor of matching shape")
        ptx._check_output_storage(out, x, b, sb, bias, weight_scale, input_scale, alpha)
    packet = _packet.pack(handle.value, quant, stride, mode + 8 * (dtype is torch.float16),
                          x.data_ptr(), b_ptr, sb_ptr, weight,
                          input_scale.data_ptr() if input_scale is not None else 0,
                          alpha.data_ptr() if alpha is not None else 0, out.data_ptr(),
                          scratch.data_ptr(), need, stream)
    status = _dense_submit(packet, len(packet))
    if status:
        _check_launch(status)
    if hit is None:
        # A tuning miss only knows the winner's scratch size after launch.
        if size is None:
            size = _scratch_bytes(handle)
        ptx._cache_plan(plans, key, (handle, quant, size, packer, dispatch))
    if bias is not None:
        out.add_(bias)
    return out


# Register only the flat schema for Dynamo. No pointers or stream IDs enter
# the traced program. Dispatch and scratch allocation happen at execution.
_ops = torch.library.Library("gemlite", "FRAGMENT")
_ops.define("forward_functional_ptx" + torch.library.infer_schema(_dense, mutates_args=()))
_ops.impl("forward_functional_ptx", _dense, "CUDA")
_ops.define("forward_functional_ptx_out" + torch.library.infer_schema(_dense_out, mutates_args=("out",)))
_ops.impl("forward_functional_ptx_out", _dense_out, "CUDA")


@torch.library.register_fake("gemlite::forward_functional_ptx")
def _fake(x, b, sb, bias, weight_scale, input_scale, alpha, source, layout, n, k, width, activation, ordered=False):
    return x.new_empty((*x.shape[:-1], n), dtype=torch.bfloat16)


@torch.library.register_fake("gemlite::forward_functional_ptx_out")
def _fake_out(out, x, b, sb, bias, weight_scale, input_scale, alpha, source, layout, n, k, width, activation, ordered=False):
    return None
