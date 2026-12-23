# SPDX-License-Identifier: Apache-2.0
# Written by Dr. Hicham Badri @Mobius Labs GmbH - 2025

import torch
from torch import Tensor
import numpy as np
from enum import Enum
import math, json, os
import warnings, random
from typing import List, Union, Tuple, Callable
import logging
from functools import partial
    
from .dtypes import *
from .triton_kernels import *
from .triton_kernels.utils import gpu_supports_float16_acc, IS_HIP
from .triton_kernels import utils

from .bitpack import (
    pack_weights_over_cols_triton,
    pack_weights_over_cols_torch,
)

from .quant_utils import (
    scale_activations_per_token,
    scale_activations_per_block,
    scale_activations_mxfp8,
    scale_activations_mxfp4,
    scale_activations_nvfp4,
)

import threading
FILE_LOCK = threading.Lock()

logger = logging.getLogger(__name__)

###################################################################################################################################
# Global variables
###################################################################################################################################
GEMLITE_ACC_DTYPE = {
    DType.FP16: DType.FP32,
    DType.BF16: DType.FP32,
    DType.FP32: DType.FP32,
    DType.FP8: DType.FP32,
    DType.FP8e4: DType.FP32,
    DType.FP8e4nuz: DType.FP32,
    DType.FP8e5: DType.FP32, 
    DType.FP8e5nuz: DType.FP32,
    DType.INT8: DType.INT32,
    DType.MXFP16: DType.FP32,
    DType.MXBF16: DType.FP32,
    DType.MXFP8: DType.FP32,
    DType.MXFP4: DType.FP32,
    DType.NVFP4: DType.FP32,
}

GEMLITE_TRITON_KERNELS = [
    gemv,
    gemv_revsplitK,
    gemv_splitK,
    gemm_splitK, #gemm_splitK / gemm_splitK_persistent
    gemm,
]

GEMLITE_TRITON_MAPPING       = {kernel.matmul_type : kernel for kernel in GEMLITE_TRITON_KERNELS}
GEMLITE_MATMUL_TYPES         = [kernel.matmul_type for kernel in GEMLITE_TRITON_KERNELS]
GEMLITE_MATMUL_TYPES_MAPPING = {GEMLITE_MATMUL_TYPES[i]: i for i in range(len(GEMLITE_MATMUL_TYPES))}
GEMLITE_TRITON_CONFIG_CACHE  = {} #Global config cache for all the kernels
_GROUP_SIZE_WARNED           = False
GEMLITE_USE_TMA              = False # Set to False for faster MXFP8 on sm_120
GEMLITE_ENABLE_PTX_FP4_PACK  = False # Set to True for hardware e2m1x2 FP4 packing (requires CUDA 13.0+ ptxas)
GEMLITE_TRANSPOSED_DOT_SCALED = True
GEMLITE_FAST_NVFP4           = False
GEMLITE_NVFP4_META_SCALES    = []  # Pre-allocated per-GPU meta_scale tensors

###################################################################################
#Utils

#Main function to cache kernel autotune config
def cache_kernel_config(kernel, num_keys):
    kernel_cache = kernel.cache
    k_config = {}
    if(len(kernel_cache) > 0):
        for k in kernel_cache:
            key    = list(k[:num_keys])
            # GEMM already passed its bucket, including the NVFP4 boundary.
            if kernel.keys[0] != 'M_CLOSEST':
                key[0] = utils.get_closest_m(key[0])
            # Keep ordinary six-field cache entries compatible. Packed tiles
            # depend on the number of preallocated FP32 planes.
            if 'packed_splits' in kernel.keys:
                splits = k[kernel.keys.index('packed_splits')]
                if splits:
                    key.append(splits)
            key = tuple(key)
            if 'use_5d_scales' in kernel.keys:
                key = utils.mx_config_key(key, k[kernel.keys.index('input_dtype')],
                                         k[kernel.keys.index('use_5d_scales')],
                                         k[kernel.keys.index('transposed_dot_scaled')])
            k_config[str(key)] = kernel_cache[k].all_kwargs()
    return k_config

#Set M autotune logic
def set_autotune_setting(fct): #fct = lambda M: M for max-autotune
    utils.get_closest_m = fct 

#set default packing format
def set_packing_bitwidth(packing_bitwidth : int):
    GemLiteLinearTriton.PACKING_BITWIDTH = packing_bitwidth

#Set accumulation dtype
def set_acc_dtype(dtype):
    global GEMLITE_ACC_DTYPE
    assert dtype in [DType.FP16, DType.FP32], "Invalid dtype (should be DType.FP16 or DType.FP32)."
    GEMLITE_ACC_DTYPE[DType.FP16] = dtype

#Enable/disable TMA for MX kernel data loading
def enable_tma(enabled: bool = True):
    global GEMLITE_USE_TMA
    GEMLITE_USE_TMA = enabled

def set_transposed_dot_scaled(enabled: bool = True):
    """Compute MX GEMM and split-K as (B.T @ A.T).T. Set before CUDA graph capture."""
    global GEMLITE_TRANSPOSED_DOT_SCALED
    GEMLITE_TRANSPOSED_DOT_SCALED = enabled

#Enable/disable Triton warp specialization.
def enable_warp_specialize(enabled: bool = True):
    from .triton_kernels import config as _cfg
    _cfg.WARP_SPECIALIZE = enabled

#Enable/disable BF16 native atomic add (disable for higher FP8/INT8 accuracy)
def set_native_atomic_bfp16(enabled: bool = True):
    from .triton_kernels import utils as _utils
    _utils.GEMLITE_USE_NATIVE_ATOMIC_BFP16 = enabled

#Enable/disable using the input dtype as GEMV accumulator (faster on some GPUs, lower accuracy)
def set_fast_gemv_acc(enabled: bool = True):
    from .triton_kernels import config as _cfg
    _cfg.GEMLITE_FAST_GEMV_ACC = enabled

#Enable/disable hardware PTX FP4 packing in activation quantization (requires CUDA 13.0+ ptxas)
def set_ptx_fp4_pack(enabled: bool = True):
    global GEMLITE_ENABLE_PTX_FP4_PACK
    GEMLITE_ENABLE_PTX_FP4_PACK = enabled
    from .quant_utils import set_ptx_fp4_pack_flag
    set_ptx_fp4_pack_flag(enabled)


# Auto-detect ptxas-blackwell version for hardware FP4 packing support
def auto_detect_ptx_fp4_pack():
    #TRITON_PTXAS_BLACKWELL_PATH=/usr/local/cuda-13.0/bin/ptxas for example.
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10):
        return False
    try:
        from triton.knobs import nvidia
        major, minor = (int(x) for x in nvidia.ptxas_blackwell.version.split('.'))
        if (major, minor) >= (13, 0):
            set_ptx_fp4_pack(True)
            return True
    except Exception:
        pass
    return False


#Enable/disable CUDA graph-based autotuning (more accurate but slower)
#Enable/disable fast NVFP4 mode (pre-allocated static meta_scale, skips dynamic computation)
def set_fast_nvfp4(enabled: bool = True, default_value: float = 448.0):
    global GEMLITE_FAST_NVFP4, GEMLITE_NVFP4_META_SCALES
    GEMLITE_FAST_NVFP4 = enabled
    if enabled and len(GEMLITE_NVFP4_META_SCALES) == 0:
        num_gpus = torch.cuda.device_count()
        GEMLITE_NVFP4_META_SCALES = [
            torch.full((1,), fill_value=default_value, device=f"cuda:{i}", dtype=torch.float32)
            for i in range(num_gpus)
        ]

def enable_cudagraph_autotune(enabled: bool = True):
    set_autotune("fast", use_cuda_graph=enabled)

#Return the default gemv kernel to use for M==1
def get_default_gemv(
    W_nbits: int,
    mx_dtype: bool = False,
    group_size: int = None,
    elements_per_sample: int = None,
) -> str:
    #TODO: adapt mx for IS_HIP = True
    if mx_dtype:
        return 'GEMM_SPLITK' #TODO:'GEMV' if (W_nbits < 8) else 'GEMM_SPLITK' -> Revisit NVFP4 failing test.
    if W_nbits >= 8:
        return 'GEMV_SPLITK'
    # GEMV_REVSPLITK runs 2 K-stages per scale load (BLOCK_SIZE_K * 2 <= group_size)
    # and requires BLOCK_SIZE_K >= elements_per_sample. When elements_per_sample <= group_size < 2 * elements_per_sample
    # (e.g. W1 g=32, W2 g=16 at 32-bit packing), route to GEMV which only needs BLOCK_SIZE_K <= group_size.
    if (
        group_size is not None
        and group_size > 1
        and elements_per_sample is not None
        and group_size < 2 * elements_per_sample
    ):
        return 'GEMV'
    return 'GEMV_REVSPLITK'

#matmul type selection logic
def get_matmul_type(
    batch_size: int,
    W_nbits: int,
    mx_dtype: bool = False,
    group_size: int = None,
    elements_per_sample: int = None,
):
    gemm_limit = 64
    if batch_size >= gemm_limit:
        return "GEMM"
    gemv_limit = 4 if (W_nbits < 8 and not mx_dtype) else 2 # previous 1
    if batch_size > gemv_limit:
        return "GEMM_SPLITK"
    else:
        return get_default_gemv(W_nbits, mx_dtype, group_size, elements_per_sample)

#######################################################################################################################
def enable_activation_scaling(batch_size):
    """
    This functions enables adaptive activation quantization based on the batch-size. 
    For example, it would only do dynamic activation in more compute-bound settings (batch_size >=32 / 64). 
    Only works with the MXFP format - use with A8W4_MXFP/A4W4_MXFP.
    """
    return True
    #return batch_size >= 2 #TODO: Needs Triton fix https://github.com/triton-lang/triton/pull/9577


def supports_pre_activation(dtype: DType, channel_scale_mode: int) -> bool:
    if dtype in FP8_INT8_DTYPES:
        return channel_scale_mode in (2, 3, 5)
    if dtype == DType.MXFP8:
        return channel_scale_mode in (2, 4)
    return dtype in (DType.MXFP4, DType.NVFP4) and channel_scale_mode == 4


#Main functional forward call
@torch.library.custom_op("gemlite::forward_functional", mutates_args=())
def forward_functional(
    x: Tensor,
    bias: Union[None, Tensor],
    tensor_args: List[Tensor],
    meta_args: List[int],
    matmul_type: int = -1, #-1: auto, >=0: manual
    pre_activation: str = "none",
) -> Tensor:
    
    data_contiguous = bool(meta_args[-1])
    W_nbits = meta_args[1]
    out_features = tensor_args[0].shape[1]

    #Get type_id for autotune: use same autotune for float16/bfloat16
    input_dtype = meta_args[5]
    input_dtype = DType.FP16.value if (input_dtype == DType.BF16.value) else input_dtype
    input_dtype = DType.MXFP16.value if (input_dtype == DType.MXBF16.value) else input_dtype
    type_id = input_dtype * 100 + W_nbits

    if not x.is_contiguous():
        x = x.contiguous()

    batch_size = x.numel() // x.shape[-1]
    orig_shape = x.shape
    out_shape = x.shape[:-1] + (out_features,)
    x_dtype = x.dtype

    scaled_activations = bool(meta_args[0]) and enable_activation_scaling(batch_size)
    width = x.shape[-1]
    if pre_activation != "none":
        if not scaled_activations or not supports_pre_activation(DType(input_dtype), meta_args[9]):
            raise ValueError("Fused activation requires a supported dynamic activation quantizer")
        if utils.is_gated_activation(pre_activation):
            if width % 2:
                raise ValueError("Gated activation requires equally sized gate and up projections")
            width //= 2

    # The quantizer reads the logical width and writes zeros up to the packed K.
    # In particular, the up projection starts at width, before any padding.
    output_width = None
    if pre_activation != "none" or (meta_args[0] and width % GemLiteLinearTriton.MIN_SIZE):
        packed_k = tensor_args[0].shape[0] * meta_args[4]
        if packed_k != width:
            if not (scaled_activations and is_mx_dtype(input_dtype)
                    and 0 < packed_k - width < GemLiteLinearTriton.MIN_SIZE):
                raise ValueError("Activation output width does not match packed weight width")
            output_width = packed_k

    #Dynamic activation quantization
    scales_x = None
    meta_scale = 0.0
    if(scaled_activations):
        input_dtype = DType(meta_args[5])
        channel_scale_mode = meta_args[9]

        if(input_dtype in FP8_INT8_DTYPES and channel_scale_mode == 5): #INT8 / FP8 block quantization
            x, scales_x = scale_activations_per_block(x, w_dtype=DTYPE_TO_TORCH[input_dtype.value], pre_activation=pre_activation)

        elif(input_dtype in FP8_INT8_DTYPES): #INT8 / FP8
            x, scales_x = scale_activations_per_token(x, w_dtype=DTYPE_TO_TORCH[input_dtype.value], pre_activation=pre_activation)

        elif(input_dtype in [DType.MXFP8] and channel_scale_mode == 4): #MXPF8
            x, scales_x = scale_activations_mxfp8(x, w_dtype=torch.float8_e4m3fn, pre_activation=pre_activation)

        elif(input_dtype in [DType.MXFP8] and channel_scale_mode == 2): #MXPF8 with post-scale for the activations
            x, scales_x = scale_activations_per_token(
                x, w_dtype=torch.float8_e4m3fn, pre_activation=pre_activation, output_width=output_width)

        elif(input_dtype in [DType.MXFP4] and channel_scale_mode == 4): #MXPF4
            x, scales_x = scale_activations_mxfp4(x, pre_activation=pre_activation)

        elif input_dtype == DType.NVFP4 and channel_scale_mode == 4:
            if len(tensor_args) > 4:
                # Calibrated layers supply the quantizer scale and final GEMM alpha.
                input_meta_scale, meta_scale = tensor_args[4:]
                x, scales_x, _ = scale_activations_nvfp4(
                    x, meta_scale=input_meta_scale, pre_activation=pre_activation, output_width=output_width)
            else:
                # Fast mode can be toggled after loading the layer.
                static = GEMLITE_NVFP4_META_SCALES[x.device.index] if GEMLITE_FAST_NVFP4 else None
                x, scales_x, meta_scale_a = scale_activations_nvfp4(
                    x, meta_scale=static, pre_activation=pre_activation, output_width=output_width)
                meta_scale = 1.0 / (tensor_args[3] * meta_scale_a)

    # For weight-only NVFP4 (group_size=16): pass stored meta_scale to the kernel
    if not scaled_activations and meta_args[2] == 16:
        meta_scale = tensor_args[3]

    x = x.view(-1, x.shape[-1])

    group_size          = meta_args[2]
    elements_per_sample = meta_args[4]

    if(matmul_type >= 0):
        matmul_type_str = GEMLITE_MATMUL_TYPES[matmul_type]
    else:
        matmul_type_str = get_matmul_type(
            x.shape[0], W_nbits, is_mx_dtype(input_dtype), group_size, elements_per_sample
        )

    # Asymmetric INT4 with folded BF16 offsets. Keep manual dispatch and
    # other quantization schemes on their existing paths.
    w, scales, zeros = tensor_args[:3]
    grouped_decode = (
        matmul_type < 0 and x.is_cuda and not IS_HIP and 1 <= batch_size <= 32
        and x.dtype == torch.bfloat16 and meta_args[6] == DType.BF16.value
        and W_nbits == 4 and group_size == 64 and elements_per_sample == 8
        and meta_args[9] == 0 and meta_args[10] == 4 and not scaled_activations
        and w.dtype == torch.int32 and scales.dtype == zeros.dtype == torch.bfloat16
        and w.is_contiguous() and scales.is_contiguous() and zeros.is_contiguous()
        and x.shape[1] >= group_size and x.shape[1] % group_size == 0
        and out_features > 0
        and scales.shape == zeros.shape == (x.shape[1] // 64, out_features)
    )
    if grouped_decode and batch_size > 2:
        out = GEMLITE_TRITON_MAPPING["GEMM_SPLITK"].forward(
            x, w, scales, zeros, scales_x, *meta_args[1:-1], data_contiguous, type_id,
            meta_scale=meta_scale, packed_groups=True,
        ).view(out_shape)
    elif grouped_decode:
        # Use a separate FP32 reduction buffer. The optional GEMV output
        # cache is indexed by shape only and can contain BF16 tensors.
        args = meta_args[1:-1]
        args[5] = DType.FP32.value
        out = GEMLITE_TRITON_MAPPING[matmul_type_str].forward(
            x, w, scales, zeros, scales_x, *args, data_contiguous, type_id,
            meta_scale=meta_scale, use_output_cache=False,
        ).to(torch.bfloat16).view(out_shape)
    else:
        out = GEMLITE_TRITON_MAPPING[matmul_type_str].forward(
            x, w, scales, zeros, scales_x, *meta_args[1:-1], data_contiguous, type_id,
            meta_scale=meta_scale,
        ).view(out_shape)

    if bias is not None:
        out += bias

    return out

@torch.library.register_fake("gemlite::forward_functional")
def forward_functional_fake(
    x: Tensor,
    bias: Union[None, Tensor],
    tensor_args: List[Tensor],
    meta_args: List[int],
    matmul_type: int = -1,
    pre_activation: str = "none",
) -> Tensor:
    out_features = tensor_args[0].shape[1]
    return torch.empty(x.shape[:-1] + (out_features,), device=x.device, dtype=x.dtype)

#######################################################################################################################
#Main class
class GemLiteLinearTriton(torch.nn.Module):
    SUPPORTED_BITS_TRITON = [1, 2, 4, 8, 16]
    SUPPORTED_DTYPES = [
        DType.FP16,
        DType.BF16,
        DType.FP32,
        DType.FP8,
        DType.FP8e4,
        DType.FP8e4nuz,
        DType.FP8e5,
        DType.FP8e5nuz,
        DType.INT8,
        DType.MXFP16,
        DType.MXBF16,
        DType.MXFP8,
        DType.MXFP4,
        DType.NVFP4,
    ]
    MIN_SIZE = 32
    PACKING_BITWIDTH = 32  # Default packing bitwidth

    def __init__(
        self,
        W_nbits = 4,
        group_size = 64,
        in_features = None,
        out_features = None,
        input_dtype = DType.FP16,
        output_dtype = DType.FP16,
        acc_dtype = None,
        scaled_activations = False,
    ):
        global _GROUP_SIZE_WARNED

        super().__init__()

        if W_nbits not in GemLiteLinearTriton.SUPPORTED_BITS_TRITON:
            raise NotImplementedError(
                "Only "
                + str(GemLiteLinearTriton.SUPPORTED_BITS_TRITON)
                + " W_nbits are supported."
            )

        if in_features is not None and out_features is not None:
            if (in_features % GemLiteLinearTriton.MIN_SIZE != 0) or (
                (in_features % group_size != 0) if (group_size is not None and W_nbits < 16) else False
            ):
                raise NotImplementedError(
                    "Invalid input shapes: "
                    + str(in_features)
                    + " , "
                    + str(out_features)
                    + ". in_features should be divisible by 32 or the group_size"
                )

        #Warning: Input dtype should be the same as dequantize() weights dtype.
        if input_dtype not in GemLiteLinearTriton.SUPPORTED_DTYPES:
            raise NotImplementedError("Unsupport input dtype: " + str(input_dtype))

        if(group_size is not None):
            if(group_size < 16):
                raise NotImplementedError("Only group_size >= 16 is supported.")
            is_power_of_2 = (group_size & (group_size - 1)) == 0
            is_channelwise = (in_features is not None) and (group_size == in_features)
            if not (is_power_of_2 or is_channelwise):
                raise NotImplementedError(
                    f"Only power-of-2 group_size (or None / in_features for channel-wise) is supported, got group_size={group_size}."
                )

        group_size = 1 if (group_size is None) else group_size

        self.in_features  = in_features
        self.out_features = out_features
        self.W_nbits      = W_nbits
        self.group_size   = group_size
        self.unpack_mask  = 2**self.W_nbits - 1
        self.elements_per_sample = None
        self.signature = (in_features, out_features, W_nbits, group_size)

        self.input_dtype   = input_dtype
        self.output_dtype  = output_dtype
        self.compute_dtype = DTYPE_TO_TORCH[self.input_dtype.value]
        self.meta_dtype    = input_dtype

        #Accumulation
        self.acc_dtype = GEMLITE_ACC_DTYPE[self.input_dtype] if(acc_dtype is None) else acc_dtype

        #Scales activations
        if(self.compute_dtype in [torch.float16, torch.bfloat16, torch.float32]):
            self.scaled_activations = False
        else:
            self.scaled_activations = scaled_activations

        #Default forward
        self.pre_activation = "none"
        self.forward = self.forward_auto_no_warmup

        # Register the serialized checkpoint schema up front so fresh modules
        # advertise their keys via state_dict() (issue #68). Placeholders are
        # empty tensors; real dtype/shape come from pack() or load.
        self.register_buffer("W_q",        torch.empty(0, dtype=torch.uint8))
        self.register_buffer("scales",     torch.empty(0, dtype=torch.uint8))
        self.register_buffer("zeros",      torch.empty(0, dtype=torch.int32))
        self.register_buffer("metadata",   torch.empty(0, dtype=torch.int32))
        self.register_buffer("orig_shape", torch.empty(0, dtype=torch.int32))
        self.register_buffer("meta_scale", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("input_meta_scale", None)
        self.register_buffer("alpha", None, persistent=False)
        # bias mirrors nn.Linear: key appears in state_dict only when populated.
        self.register_parameter("bias", None)

    # Schema slots registered in __init__ are buffers (or a None parameter for
    # bias). nn.Module enforces slot types in __setattr__, so intermediate
    # assignments like `self.zeros = int(...)` or `self.bias = tensor.to(...)`
    # inside pack() would raise TypeError. _clear_pack_slots drops these
    # four (which pack() reassigns mid-body) so the body can stash plain
    # Python values; _promote_to_parameter re-registers them at the end.
    _PACK_MUTATED_NAMES = ("W_q", "scales", "zeros", "bias")

    def _clear_pack_slots(self):
        for name in self._PACK_MUTATED_NAMES:
            self._clear_slot(name)

    def _clear_slot(self, name):
        # Remove a name from any storage (buffer, parameter, plain __dict__
        # entry) before re-registering it.
        self._buffers.pop(name, None)
        self._parameters.pop(name, None)
        self.__dict__.pop(name, None)

    def _promote_to_parameter(self, name, tensor):
        self._clear_slot(name)
        self.register_parameter(name, torch.nn.Parameter(tensor, requires_grad=False))

    def _register_none_param(self, name):
        # nn.Linear-style: name appears in state_dict() only when populated.
        self._clear_slot(name)
        self.register_parameter(name, None)

    def _set_nvfp4_input_scale(self, input_meta_scale):
        """Store the calibrated quantizer multiplier and derive GEMM alpha once."""
        if input_meta_scale is None:
            self.input_meta_scale = self.alpha = None
            return
        self.input_meta_scale = input_meta_scale.detach().to(
            device=self.W_q.device, dtype=torch.float32
        ).reshape(1)
        self.alpha = 1.0 / (self.meta_scale * self.input_meta_scale)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        # Rebuild metadata from live attributes to ensure consistency
        # (helpers may override channel_scale_mode/W_group_mode after pack()).
        # Skip on fresh modules where W_q is still an empty placeholder.
        if (self.W_q is not None and isinstance(self.W_q, torch.Tensor)
                and self.W_q.numel() > 0 and hasattr(self, 'W_nbits')):
            _device = self.W_q.device
            self._promote_to_parameter(
                "metadata",
                torch.tensor(self.get_meta_args(), device=_device, dtype=torch.int32),
            )
        super()._save_to_state_dict(destination, prefix, keep_vars)

    def _apply_state_dict(self, sd):
        """Parse a (short-keyed) checkpoint dict and populate this module.
        Shared by load_state_dict() and _load_from_state_dict() so both code
        paths produce identical state."""
        W_q        = sd.get("W_q",        None)
        bias       = sd.get("bias",       None)
        scales     = sd.get("scales",     None)
        zeros      = sd.get("zeros",      None)
        metadata   = sd.get("metadata",   None)
        orig_shape = sd.get("orig_shape", None)
        _meta_scale = sd.get("meta_scale", None)

        if metadata is None or orig_shape is None or W_q is None:
            raise RuntimeError(
                "GemLite checkpoint is missing required keys "
                "(W_q / metadata / orig_shape). "
                f"Got keys: {sorted(sd.keys())}"
            )

        metadata_list = [v.item() for v in metadata]
        orig_shape_t  = tuple(v.item() for v in orig_shape)

        (self.scaled_activations,
        self.W_nbits,
        self.group_size,
        self.unpack_mask,
        self.elements_per_sample,
        self.input_dtype,
        self.output_dtype,
        self.acc_dtype,
        self.meta_dtype,
        self.channel_scale_mode,
        self.W_group_mode,
        self.data_contiguous) = metadata_list

        self.input_dtype  = DType(self.input_dtype)
        self.output_dtype = DType(self.output_dtype)
        self.acc_dtype    = DType(self.acc_dtype)
        self.meta_dtype   = DType(self.meta_dtype)

        # Restore meta_scale with backward compat for old checkpoints
        if _meta_scale is not None:
            meta_scale_val = _meta_scale.float() if isinstance(_meta_scale, torch.Tensor) else float(_meta_scale)
        else:
            meta_scale_val = 0.05 if self.input_dtype == DType.NVFP4 else 0.0

        self.out_features, self.in_features = orig_shape_t
        self.compute_dtype = DTYPE_TO_TORCH[self.input_dtype.value]
        self.scaled_activations = bool(self.scaled_activations)
        self.data_contiguous = bool(self.data_contiguous)

        # Convert 2D MX scales to 5D TMA layout if needed
        if is_mx_dtype(self.input_dtype) and scales is not None and scales.ndim == 2:
            s_2d = scales.contiguous()  # [N, K_S]
            N_dim, K_S = s_2d.shape[0], s_2d.shape[1]
            if GEMLITE_USE_TMA and self.elements_per_sample > 1 and N_dim % 128 == 0 and K_S % 4 == 0:
                scales = s_2d.reshape(N_dim // 128, 4, 32, K_S // 4, 4).permute(0, 3, 2, 1, 4).reshape(1, N_dim // 128, K_S // 4, 2, 256).contiguous()

        # Promote tensors from buffers to Parameters (preserves prior contract).
        _device = W_q.device
        self._promote_to_parameter("W_q", W_q)
        if bias is not None:
            self._promote_to_parameter("bias", bias)
        else:
            # nn.Linear-style: bias key absent from state_dict unless populated.
            self._register_none_param("bias")
        self._promote_to_parameter("scales", scales)
        self._promote_to_parameter("zeros",  zeros)
        self._promote_to_parameter(
            "metadata",
            torch.tensor(self.get_meta_args(), device=_device, dtype=torch.int32),
        )
        self._promote_to_parameter(
            "orig_shape",
            torch.tensor([self.out_features, self.in_features], device=_device, dtype=torch.int32),
        )
        _ms = meta_scale_val.item() if isinstance(meta_scale_val, torch.Tensor) else float(meta_scale_val)
        self._promote_to_parameter(
            "meta_scale",
            torch.tensor(_ms, device=_device, dtype=torch.float32),
        )
        self._set_nvfp4_input_scale(sd.get("input_meta_scale"))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # Backward-compat path: existing callers passing the raw checkpoint dict
        # directly. Pop GemLite keys (and the stale scales_5d from old saves).
        sd = {
            "W_q":        state_dict.pop("W_q",        None),
            "bias":       state_dict.pop("bias",       None),
            "scales":     state_dict.pop("scales",     None),
            "zeros":      state_dict.pop("zeros",      None),
            "metadata":   state_dict.pop("metadata",   None),
            "orig_shape": state_dict.pop("orig_shape", None),
            "meta_scale": state_dict.pop("meta_scale", None),
            "input_meta_scale": state_dict.pop("input_meta_scale", None),
        }
        state_dict.pop("scales_5d", None)
        self._apply_state_dict(sd)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Path taken by standard PyTorch loaders (HF Diffusers, nn.Sequential,
        # etc.) when load_state_dict() is called on a parent module. Our
        # placeholders have shape/dtype that don't match the real checkpoint
        # tensors, so we extract our keys here and delegate to _apply_state_dict
        # instead of letting nn.Module's default copy_-based loader run.
        sd = {}
        keys = ("W_q", "bias", "scales", "zeros", "metadata", "orig_shape", "meta_scale", "input_meta_scale")
        for k in keys:
            full = prefix + k
            if full in state_dict:
                sd[k] = state_dict.pop(full)
        # Backward compat: pop stale scales_5d from old saves
        state_dict.pop(prefix + "scales_5d", None)

        if "W_q" not in sd:
            # Nothing GemLite-shaped here; let super handle missing-key reporting.
            super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                          missing_keys, unexpected_keys, error_msgs)
            return

        try:
            self._apply_state_dict(sd)
        except Exception as e:
            error_msgs.append(f"GemLite load error at prefix '{prefix}': {e}")



    #Make sure to feed UINT8 W_q for packing
    def pack(
        self,
        W_q: Tensor,
        scales: Tensor,
        zeros: Union[Tensor, int, float],
        bias: Union[Tensor, None] = None,
        fma_mode: bool = True,
        contiguous: Union[int, None] = None,
        packing_bitwidth: Union[int, None] = None,
        packed: bool = False,
    ):

        # Drop slots that pack() reassigns mid-body so intermediate writes
        # (e.g. self.zeros = int(zeros), self.bias = tensor) aren't rejected
        # by nn.Module's typed setattr. Re-registered at the end of pack().
        self._clear_pack_slots()
        self._set_nvfp4_input_scale(None)

        #Check inputs
        raise_unsupported = False
        if zeros is not None and self.input_dtype == DType.INT8:
            if isinstance(zeros, Tensor):
                if zeros.mean() != zeros.int().float().mean():
                    raise_unsupported = True
            elif isinstance(zeros, float):
                raise_unsupported = True

        if raise_unsupported:
            raise Exception("INT8 inputs is not compatible with floating-point zeros.")

        #Set packing bitwidth
        if(packing_bitwidth is None):
            packing_bitwidth = GemLiteLinearTriton.PACKING_BITWIDTH

        #Only 8-bit packing is supported for microscaling
        if(is_mx_dtype(self.input_dtype)):
            packing_bitwidth = 8

        #Non-packed weights
        self.W_q = None
        if(W_q.dtype in [torch.int8] or W_q.is_floating_point()):
            if(W_q.dtype in [torch.float32]):
                assert self.W_nbits == 32, "Invalid fp32 weights."
            elif(W_q.dtype in [torch.float16, torch.bfloat16]): 
                assert self.W_nbits == 16, "Invalid fp16 weights."
            else: 
                assert self.W_nbits == 8, "Invalid 8-bit weights."

            self.W_q = W_q.t()
            self.elements_per_sample = 1

            if(contiguous is None): 
                contiguous = False

        # Pre-packed weights (already packed, shape [N, K//elements_per_sample])
        if packed and W_q.dtype in [torch.uint8, torch.int16, torch.int32, torch.int64]:
            actual_packing_bitwidth = W_q.element_size() * 8
            self.elements_per_sample = actual_packing_bitwidth // self.W_nbits
            self.W_q = W_q.view(self.out_features, self.in_features // self.elements_per_sample).t()

            if contiguous is None:
                contiguous = not is_mx_dtype(self.input_dtype)

        # Packed weigths
        elif W_q.dtype == torch.uint8:  
            _pack_weights_over_cols = pack_weights_over_cols_triton if (W_q.device.type == "cuda") else pack_weights_over_cols_torch

            self.W_q, self.elements_per_sample = _pack_weights_over_cols(
                W_q.view((self.out_features, self.in_features)),
                W_nbits=self.W_nbits,
                packing_bitwidth=packing_bitwidth,
                transpose=True,
            )  # Over-K
            
            if contiguous is None:
                if(is_mx_dtype(self.input_dtype)):
                    contiguous = False
                else:
                    contiguous = True

        if(self.W_q is None):
            raise Exception('Weights were not packed, please check your W_q.dtype')
        
        #Bias / device
        self.device = self.W_q.device
        self.bias = None if (bias is None) else bias.to(device=self.device)
        
        #initial values
        self.W_group_mode = -1
        self.channel_scale_mode = 0

        #FP16 x FP16 / FP8 x FP8 / INT8 x INT8 - no meta-data case 
        if((scales is None) and (zeros is None)):
            self.zeros  = None
            self.scales = None
            self.W_group_mode = 0
            self.channel_scale_mode = 2 if self.scaled_activations else 0 
            
        #The rest of the use-cases require some kind of meta-data
        if(scales is not None):
            self.scales = scales.view((self.out_features, -1)).t()
        else:
            self.scales = None

        #channel-wise scaling 
        self.meta_is_channelwise = False if(self.scales is None) else self.scales.numel() == self.out_features 

        #Symmetric no shift
        if(zeros is None):  
            self.zeros = None
            self.W_group_mode = 2 if(self.scales is not None) else 0
        else:
            #Asymmetric or Symmetric with shift
            if(isinstance(zeros, torch.Tensor)):
                if(fma_mode and (self.meta_is_channelwise is False)): #W ~ Wq * scales + zeros
                    self.zeros = (-zeros.float() * scales.float()).to(zeros.dtype).view((self.out_features, -1)).t()
                    self.W_group_mode = 4
                else: #W ~ (Wq - zeros) * scales
                    self.zeros = zeros.view((self.out_features, -1)).t()
                    self.W_group_mode = 3 
            else: #Scalar (int or float)
                if isinstance(zeros, float) and not zeros.is_integer():
                    zero_dtype = self.scales.dtype if (self.scales is not None) else self.compute_dtype
                    self.zeros = torch.tensor(zeros, dtype=zero_dtype, device=self.device)
                else:
                    self.zeros = int(zeros)
                if(self.scales is not None):
                    self.W_group_mode = 3 #Symmetric with shift
                else:
                    self.W_group_mode = 1 #Shift only with scalar

        assert self.W_group_mode > -1, "Invalid scales/zeros settings."

        #weight-only
        if((self.scaled_activations == False) and (self.meta_is_channelwise == True)):
            self.channel_scale_mode = 1
            self.W_group_mode = 1 if(self.zeros is not None) else 0 #only with fma_mode=False

        #activation-only
        if((self.scaled_activations == True) and (self.meta_is_channelwise == False)):
            self.channel_scale_mode = 2

        #weight + activation mode
        if((self.scaled_activations == True) and (self.meta_is_channelwise == True)):
             self.channel_scale_mode = 3
             self.W_group_mode = 1 if(self.zeros is not None) else 0 #only with fma_mode=False

        if(self.channel_scale_mode in [1, 3]):
            assert self.W_group_mode not in [3, 4], "Can't use channel_scale_mode with W_group_mode == 3 or 4."

        # if(self.input_dtype == DType.INT8):
        #     assert self.W_group_mode in [1], "Only channel-wise symmetric quantization is supported for INT8 inputs."

        #Dummy values 
        if(isinstance(self.zeros, int)): #Union[Tensor, int] not supported by custom op
            self.zeros = torch.tensor(self.zeros, dtype=torch.int32, device=self.device)
        if(self.zeros is None):
            self.zeros = torch.tensor([[]], dtype=torch.int32, device=self.device)
        if(self.scales is None):
            self.scales = torch.tensor([[]], dtype=torch.int32, device=self.device)

        #Force contiguous
        if(contiguous):
            self.data_contiguous = True
            self.W_q = self.W_q.contiguous()
        else:
            self.data_contiguous = False

        if(isinstance(self.scales, torch.Tensor)):
            self.scales = self.scales.contiguous()
        if(isinstance(self.zeros, torch.Tensor)):
            self.zeros = self.zeros.contiguous()

        #MX dtypes scaling
        if(self.input_dtype in [DType.MXFP16, DType.MXBF16, DType.MXFP8, DType.MXFP4]):
            self.scales = self.scales.to(torch.float8_e8m0fnu).view(torch.uint8)
        if(self.input_dtype in [DType.NVFP4]):
            self.scales = self.scales.to(torch.float8_e4m3fn)
        if(is_mx_dtype(self.input_dtype)):
            self.W_group_mode = 2
            self.channel_scale_mode = 0
            
            ################################
            # TMA
            K, N = self.W_q.shape
            
            if(self.input_dtype in [DType.MXFP4, DType.NVFP4]):
                K *= 2
                group_size = 2 * self.W_q.numel() // self.scales.numel()
            else:
                group_size = self.W_q.numel() // self.scales.numel()
            
            # Preshuffle weight scales to 5D TMA layout for fast loading
            # Original: [K_S, N] -> transpose to [N, K_S] -> 5D: [1, N//128, K_S//4, 2, 256]
            K_S = K // group_size
            if GEMLITE_USE_TMA and self.elements_per_sample > 1 and N % 128 == 0 and K_S % 4 == 0:
                # Currently TMA only enabled for MXFP4/NVFP4 NOT for MXFP8 because of poor performance on sm_120 (self.elements_per_sample > 1 check)
                self.scales = self.scales.T.contiguous().reshape(N // 128, 4, 32, K_S // 4, 4).permute(0, 3, 2, 1, 4).reshape(1, N // 128, K_S // 4, 2, 256).contiguous()
            else:
                # Keep 2D transposed layout for pointer-based fallback
                self.scales = self.scales.T
            ################################

        if(self.scales is not None and self.scales.numel() > 0):
            self.meta_dtype = TORCH_TO_DTYPE[self.scales.dtype]
        elif(self.zeros is not None and self.zeros.numel() > 0 and self.zeros.is_floating_point()):
            self.meta_dtype = TORCH_TO_DTYPE[self.zeros.dtype]
        elif(self.input_dtype in FP8_INT8_DTYPES):
            self.meta_dtype = self.acc_dtype

        # Register schema entries as Parameters (slots were demoted at the top
        # of pack()). Plain Python values were assigned above; now formalize.
        _W_q, _scales, _zeros = self.W_q, self.scales, self.zeros
        _bias = self.bias
        self._promote_to_parameter("W_q",    _W_q)
        self._promote_to_parameter("scales", _scales)
        self._promote_to_parameter("zeros",  _zeros)
        if _bias is not None:
            self._promote_to_parameter("bias", _bias)
        else:
            self._register_none_param("bias")

        #Register metadata
        self._promote_to_parameter(
            "metadata",
            torch.tensor(self.get_meta_args(), device=self.device, dtype=torch.int32),
        )
        self._promote_to_parameter(
            "orig_shape",
            torch.tensor([self.out_features, self.in_features], device=self.device, dtype=torch.int32),
        )

        # self.meta_scale may currently be a buffer (fresh) or a Parameter set
        # by a helper (e.g. A4W4_NVFP_dynamic) - normalize to a fp32 Parameter.
        _ms = self.meta_scale
        if isinstance(_ms, torch.Tensor):
            _ms_val = float(_ms.item())
        else:
            _ms_val = float(_ms)
        self._promote_to_parameter(
            "meta_scale",
            torch.tensor(_ms_val, device=self.device, dtype=torch.float32),
        )

        return self

    #Return the main arguments
    def get_tensor_args(self):
        meta_scale = self.meta_scale
        if not isinstance(meta_scale, torch.Tensor):
            meta_scale = torch.tensor(meta_scale, dtype=torch.float32, device=self.W_q.device)
        args = [self.W_q, self.scales, self.zeros, meta_scale]
        if self.input_meta_scale is not None:
            args.extend((self.input_meta_scale, self.alpha))
        return args

    def get_meta_args(self):
        return [int(self.scaled_activations),
                self.W_nbits,
                self.group_size,
                self.unpack_mask,
                self.elements_per_sample,
                self.input_dtype.value,
                self.output_dtype.value,
                self.acc_dtype.value,
                self.meta_dtype.value,
                self.channel_scale_mode,
                self.W_group_mode,
                int(self.data_contiguous),
                ]

    # #Main manual call
    def forward_manual(self, x: Tensor, matmul_type: str="GEMM") -> Tensor:
        return forward_functional(
            x,
            self.bias,
            self.get_tensor_args(),
            self.get_meta_args(),
            GEMLITE_MATMUL_TYPES_MAPPING[matmul_type],
            pre_activation=self.pre_activation,
        )

    # #Main auto call without exhaustive search
    def forward_auto_no_warmup(self, x: Tensor) -> Tensor:
        return forward_functional(
            x,
            self.bias,
            self.get_tensor_args(),
            self.get_meta_args(),
            pre_activation=self.pre_activation,
        )

    @staticmethod
    def cache_config(filename: str):
        global GEMLITE_TRITON_CONFIG_CACHE
        #Load existing cache if available
        try:
            with FILE_LOCK, open(filename, 'r') as json_file:
                config = json.load(json_file)
        except:
            config = {}
    
        for name in GEMLITE_TRITON_MAPPING:
            if(name not in config): 
                config[name] = {}
            
            if(name in GEMLITE_TRITON_CONFIG_CACHE):
                config[name].update(GEMLITE_TRITON_CONFIG_CACHE[name])

            for kernel in GEMLITE_TRITON_MAPPING[name].kernel:
                config[name].update(cache_kernel_config(kernel, 6)) #5: len(prune_keys)

        #Save combined cache
        with FILE_LOCK, open(filename, "w") as json_file: 
            json.dump(config, json_file)

    @staticmethod
    def load_config(
        filename: str, print_error: bool = True, overwrite: bool = False
    ):
        global GEMLITE_TRITON_CONFIG_CACHE
        if(filename is None):
            return False
        try:
            with FILE_LOCK, open(filename, 'r') as json_file:
                config = json.load(json_file)
                if(overwrite):
                    GEMLITE_TRITON_CONFIG_CACHE = config
                else:
                    for name in config:
                        if(name not in GEMLITE_TRITON_CONFIG_CACHE): 
                            GEMLITE_TRITON_CONFIG_CACHE[name] = {}
                        GEMLITE_TRITON_CONFIG_CACHE[name].update(config[name])

        except Exception as e:
            if(print_error):
                logger.error(f"Failed to load the cache file '{filename}': {e}")
            return False
        return True 

    @staticmethod
    def reset_config():
        global GEMLITE_TRITON_CONFIG_CACHE
        GEMLITE_TRITON_CONFIG_CACHE = {}

###################################################################################################################################
###################################################################################################################################
GemLiteLinear = GemLiteLinearTriton  # Triton by default

#Setting default config
def get_default_cache_config():
    root_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs/")
    
    def get_tags(path):
        return [f.split('.')[0] for f in os.listdir(path)]

    name = torch.cuda.get_device_properties(0).name.lower().replace(' ', '_')
    tags = get_tags(root_path)
    tags.sort(key=len, reverse=True)

    selected_tag = None
    for tag in tags:
        if(tag in name):
            selected_tag = os.path.join(root_path, tag + '.json')
            break
    
    return selected_tag

selected_tag = get_default_cache_config()
if(GemLiteLinear.load_config(selected_tag)):
    logger.warning('Loaded ' + selected_tag + ' config.')
