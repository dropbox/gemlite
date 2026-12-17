# SPDX-License-Identifier: Apache-2.0
# Written by Dr. Hicham Badri @Mobius Labs GmbH - 2025

import sys
if sys.version_info < (3, 12): import imp
else: import importlib as imp
from typing import Union

MATMUL_DTYPES = ['GEMV', 'GEMV_REVSPLITK', 'GEMV_SPLITK', 'GEMM_SPLITK', 'GEMM']

# Block-quant tile used for FP8/INT8 block-level quantization
BLOCK_QUANT_SIZE = 128

# Triton warp specialization on the k-loop.
WARP_SPECIALIZE = False

# Use input dtype (fp16/bf16/fp32) as GEMV accumulator instead of the configured acc_dtype.
# Faster on some GPUs but reduces accuracy — off by default; toggle via core.set_fast_gemv_acc().
GEMLITE_FAST_GEMV_ACC = False

class AUTOTUNE:
	GEMV           = "fast" #"max", "fast", "default" 
	GEMV_REVSPLITK = "fast"
	GEMV_SPLITK    = "fast"
	GEMM_SPLITK    = "fast"
	GEMM           = "fast"
	USE_CUDA_GRAPH = False

class KERNEL_CACHE:
	ENABLE     = False
	CACHE_SIZE = 256
	CACHE      = {} 

def reload_all_modules():
	#Avoid circular imports
	from . import gemm_kernels
	from . import gemm_splitK_kernels
	from . import gemm_splitK_persistent_kernels
	from . import gemv_kernels
	from . import gemv_splitK_kernels
	from . import gemv_revsplitK_kernels

	imp.reload(gemm_kernels)
	imp.reload(gemm_splitK_kernels)
	imp.reload(gemm_splitK_persistent_kernels)
	imp.reload(gemv_kernels)
	imp.reload(gemv_splitK_kernels)
	imp.reload(gemv_revsplitK_kernels)

	# Refresh package-level and core kernel mappings so reloaded @triton.autotune objects are used
	triton_pkg = sys.modules.get("gemlite.triton_kernels")
	if triton_pkg is not None:
		triton_pkg.gemm = gemm_kernels.gemm
		triton_pkg.gemm_splitK = gemm_splitK_kernels.gemm_splitK
		triton_pkg.gemm_splitK_persistent = gemm_splitK_persistent_kernels.gemm_splitK_persistent
		triton_pkg.gemv = gemv_kernels.gemv
		triton_pkg.gemv_splitK = gemv_splitK_kernels.gemv_splitK
		triton_pkg.gemv_revsplitK = gemv_revsplitK_kernels.gemv_revsplitK

	core_mod = sys.modules.get("gemlite.core")
	if core_mod is not None:
		core_mod.gemv = gemv_kernels.gemv
		core_mod.gemv_revsplitK = gemv_revsplitK_kernels.gemv_revsplitK
		core_mod.gemv_splitK = gemv_splitK_kernels.gemv_splitK
		core_mod.gemm_splitK = gemm_splitK_kernels.gemm_splitK
		core_mod.gemm = gemm_kernels.gemm
		core_mod.GEMLITE_TRITON_KERNELS[:] = [
			gemv_kernels.gemv,
			gemv_revsplitK_kernels.gemv_revsplitK,
			gemv_splitK_kernels.gemv_splitK,
			gemm_splitK_kernels.gemm_splitK,
			gemm_kernels.gemm,
		]
		core_mod.GEMLITE_TRITON_MAPPING.clear()
		core_mod.GEMLITE_TRITON_MAPPING.update(
			{kernel.matmul_type: kernel for kernel in core_mod.GEMLITE_TRITON_KERNELS}
		)

def set_kernel_caching(enable: bool):
	KERNEL_CACHE.ENABLE = enable

def set_autotune(config: Union[dict, str, bool], **kwargs):
	if(type(config) == str):
		for key in MATMUL_DTYPES:
			setattr(AUTOTUNE, key, config.lower())

	if(type(config) == bool):
		for key in MATMUL_DTYPES:
			setattr(AUTOTUNE, key, "max" if config else "default")

	if(type(config) == dict):
		for key in config:
			setattr(AUTOTUNE, key, config[key])

	if('use_cuda_graph' in kwargs):
		setattr(AUTOTUNE, 'USE_CUDA_GRAPH', bool(kwargs['use_cuda_graph']))

	reload_all_modules()