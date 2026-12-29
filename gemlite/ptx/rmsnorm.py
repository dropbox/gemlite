# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""Row-wise RMSNorm fused with quantization into native PTX input layouts."""

from functools import lru_cache
import math
from struct import Struct

import torch

from . import _get_device, _stream_ptr
from .layouts.fp8 import FP8Block, FP8Channel
from .layouts.mx import MXFP4W64, MXFP8W64
from .layouts.nvfp4 import NVFP4W64
from .dense_formats import MXFP4, MXFP8, NVFP4


MAX_K = 32768
# The fused output must match the consuming layout's activation contract.
_RMS_LAYOUTS = {
    "fp8_channel": FP8Channel, "fp8_block": FP8Block,
    "mxfp8": MXFP8W64, "mxfp4": MXFP4W64, "nvfp4": NVFP4W64,
}
RMSNORM_FORMATS = {name: layout.rule for name, layout in _RMS_LAYOUTS.items()}


def _outputs(x, weight, residual, input_scale, epsilon, format, unit_offset):
    rule = RMSNORM_FORMATS[format]
    k = x.size(-1)
    pair = 8 // rule.weight_bits
    values = x.new_empty((*x.shape[:-1], k // pair), dtype=rule.weight_dtype)
    groups = rule.scale_columns(k)
    if rule is MXFP8 or rule is MXFP4:
        # The matrix cores read groups first and 128-row panels in lane order.
        m = x.numel() // k
        scales = x.new_empty((groups // pair, ((m + 127) // 128) * 128 * pair), dtype=torch.uint8)
    else:
        scales = x.new_empty((x.numel() // k, groups), dtype=rule.scale_dtype)
    return values, scales, torch.empty_like(residual) if residual is not None else None


_packet = Struct("@Piiif7QP")  # glptx_rmsnorm_args


@lru_cache(maxsize=None)
def _launcher(index, format):
    from . import _cached_dispatch, _driver
    dispatch = _cached_dispatch("rmsnorm_act_quant_" + format, torch.device("cuda", index))
    return dispatch, dispatch.quant_handle().value, _driver().glptx_rmsnorm_submit


def _submit(x, weight, residual, input_scale, epsilon, format, unit_offset, updated):

    # Validate scalar arguments inside the op so symbolic tracing never
    # needs a Python boolean from a dynamic float.
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("RMSNorm requires a finite positive epsilon")
    k = x.shape[-1]
    m = x.numel() // k
    index = x.get_device()
    if index != _get_device():
        with torch.cuda.device(index):
            return _submit(x, weight, residual, input_scale, epsilon, format, unit_offset, updated)
    _, handle, submit = _launcher(index, format)
    y, scales, _ = _outputs(x, weight, None, input_scale, epsilon, format, unit_offset)
    packet = _packet.pack(handle, m, k, unit_offset, epsilon, x.data_ptr(), weight.data_ptr(),
                          y.data_ptr(), scales.data_ptr(), input_scale.data_ptr() if input_scale is not None else 0,
                          residual.data_ptr() if residual is not None else 0,
                          updated.data_ptr() if updated is not None else 0, _stream_ptr(index))
    status = submit(packet, len(packet))
    if status:
        from . import _check_launch
        _check_launch(status)
    return y, scales


def _run(x, weight, residual, input_scale, epsilon, format, unit_offset):
    updated = torch.empty_like(residual) if residual is not None else None
    return (*_submit(x, weight, residual, input_scale, epsilon, format, unit_offset, updated), updated)


def _inplace(x, weight, residual, input_scale, epsilon, format, unit_offset):
    return _submit(x, weight, residual, input_scale, epsilon, format, unit_offset, residual)


def _fake_inplace(x, weight, residual, input_scale, epsilon, format, unit_offset):
    return _outputs(x, weight, None, input_scale, epsilon, format, unit_offset)[:2]


_ops = torch.library.Library("gemlite", "FRAGMENT")
_ops.define("rmsnorm_quantize(Tensor x, Tensor weight, Tensor? residual, Tensor? input_scale, "
            "float epsilon, str format, bool unit_offset) -> (Tensor, Tensor, Tensor?)")
_ops.define("rmsnorm_quantize_(Tensor x, Tensor weight, Tensor(a!) residual, Tensor? input_scale, "
            "float epsilon, str format, bool unit_offset) -> (Tensor, Tensor)")
_ops.impl("rmsnorm_quantize", _run, "CUDA")
_ops.impl("rmsnorm_quantize_", _inplace, "CUDA")
torch.library.register_fake("gemlite::rmsnorm_quantize")(_outputs)
torch.library.register_fake("gemlite::rmsnorm_quantize_")(_fake_inplace)


def rmsnorm_quantize(x, weight, epsilon=1e-6, *, format="fp8_channel", input_scale=None,
                     unit_offset=False, residual=None, inplace=False):
    """Return packed rows and native scales. With a residual also return the updated BF16 sum.

    Set unit_offset for the FP32 (1 + weight) convention. Use inplace=True only
    when the residual owns writable storage and its old value is no longer needed.
    For NVFP4, input_scale is the calibrated FP32 multiplier on the same device.
    """
    layout = _RMS_LAYOUTS.get(format)
    if layout is None:
        raise ValueError(f"Unknown RMSNorm quantization format {format}")
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim < 1:
        raise ValueError("RMSNorm expects BF16 CUDA activations")
    k = x.shape[-1]
    if not 0 < x.numel() < 2**31 or k > MAX_K or k % layout.k_alignment:
        raise ValueError(f"RMSNorm requires K <= {MAX_K} divisible by {layout.k_alignment}")
    if weight is None:
        raise ValueError("RMSNorm requires a BF16 weight vector")
    if (input_scale is not None) != (layout.rule is NVFP4):
        raise ValueError("Only calibrated NVFP4 takes an input_scale multiplier")
    if input_scale is not None and (input_scale.device != x.device or
                                    input_scale.dtype != torch.float32 or input_scale.numel() != 1):
        raise ValueError("Expected a single FP32 input multiplier on the activation device")
    for tensor, shape in ((weight, (k,)), (residual, x.shape)):
        if tensor is not None and (tensor.shape != shape or tensor.device != x.device or
                                   tensor.dtype != x.dtype or not tensor.is_contiguous()):
            raise ValueError("RMSNorm requires matching BF16 weight[K] and optional residual shaped like X")
    if not x.is_contiguous():
        x = x.contiguous()
    if inplace:
        if residual is None:
            raise ValueError("In-place RMSNorm requires a residual")
        op = torch.ops.gemlite.rmsnorm_quantize_.default if torch.compiler.is_compiling() else _inplace
        y, scales = op(
            x, weight, residual, input_scale, epsilon, format, unit_offset)
        return y, scales, residual
    op = torch.ops.gemlite.rmsnorm_quantize.default if torch.compiler.is_compiling() else _run
    y, scales, updated = op(x, weight, residual, input_scale, epsilon, format, unit_offset)
    return (y, scales) if residual is None else (y, scales, updated)
