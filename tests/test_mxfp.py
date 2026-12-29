# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
# Usage: python3 test_mxfp.py [--autotune]
import sys
_autotune = '--autotune' in sys.argv
if _autotune: sys.argv.remove('--autotune')

import unittest
import torch
import gemlite
from gemlite import reset_config, set_autotune
from gemlite.triton_kernels.config import KERNEL_CACHE
from gemlite.helper import *

def is_fp8_supported(device_index=0):
    if not torch.cuda.is_available():
        return False
    capability = torch.cuda.get_device_capability(device_index) 
    return capability >= (8, 9)  

device        = 'cuda:0'
compute_dtype = torch.bfloat16 #float16, bfloat16
matmul_types  = ['GEMM', 'GEMM_SPLITK'] #TODO: improve GEMV mxfp accuracy.

reset_config()
if _autotune is False: set_autotune(False)
#gemlite.enable_tma(True)
#gemlite.set_fast_nvfp4(True)
#gemlite.set_ptx_fp4_pack(True) # with cuda13 ptxas-blackwell / TRITON_PTXAS_BLACKWELL_PATH
#gemlite.set_native_atomic_bfp16(False)Ft
KERNEL_CACHE.ENABLE = False

manual_seed               = 0
in_features, out_features = 4224, 2048 # test 5D TMA
#in_features, out_features = 4032, 2048 # test 2D scales fall-back
batch_sizes               = [1, 3, 16, 30, 32, 60, 100, 128]

torch.random.manual_seed(manual_seed)
linear_layer              = torch.nn.Linear(in_features=in_features, out_features=out_features, device=device, dtype=compute_dtype, bias=False)
linear_layer.weight.data /= 10.
linear_layer.weight.requires_grad = False

assert in_features % 32 == 0, "in_features must be divisible by 32 for the current implementation"

#Pre-cache data for faster processing
input_data = {}
for batch_size in batch_sizes:
	torch.random.manual_seed(manual_seed)
	input_data[batch_size] = torch.randn((batch_size, in_features), dtype=compute_dtype, device=device) / 10.

@unittest.skipIf(torch.version.hip is not None, "CUDA-only decode search")
class TestMXDecodeConfigs(unittest.TestCase):
    def test_fast_mx_tiles(self):
        from unittest.mock import patch
        from gemlite.dtypes import DType
        from gemlite.triton_kernels import gemm_kernels, gemm_splitK_kernels

        fp4 = torch.empty(0, device=device, dtype=torch.uint8)
        fp8 = torch.empty(0, device=device, dtype=torch.float8_e4m3fn)
        cases = ((fp4, fp4, 16, DType.NVFP4), (fp4, fp4, 32, DType.MXFP4),
                 (fp8, fp4, 32, DType.MXFP8), (fp8, fp8, 32, DType.MXFP8))
        for kernel in (gemm_kernels, gemm_splitK_kernels):
            configs = kernel.get_fast_autotune_config_nvidia()
            with patch.object(kernel, 'AUTOTUNE_SETTING', 'fast'):
                for a, b, group, dtype in cases:
                    args = dict(a_ptr=a, b_ptr=b, N=4096, K=4096, group_size=group,
                                elements_per_sample=2 if b is fp4 else 1, a_sizeof=1, b_sizeof=1,
                                type_id=dtype.value * 100 + (4 if b is fp4 else 8))
                    kw = dict(load_scales_as_block=True, channel_scale_mode=4, input_dtype=str(a.dtype))
                    for m in (1, 16, 17, 24, 25, 31):
                        args.update(M=m, M_CLOSEST=m)
                        # Aligned dimensions alone do not require a 5D scale descriptor.
                        tiles = list(kernel.kernel_config_pruner(configs, args, use_5d_scales=False, **kw))
                        self.assertLessEqual(len(tiles), len(configs))
                        narrow = [c for c in tiles if c.num_warps < 4]
                        self.assertEqual({c.kwargs['BLOCK_SIZE_N'] for c in narrow}, {16, 32})
                        self.assertEqual(len(narrow), 2)
                        for c in narrow:
                            self.assertEqual(c.kwargs.get('SPLIT_K', 1), 1)
                            self.assertIsNone(c.pre_hook)

                        tma = list(kernel.kernel_config_pruner(configs, args, use_5d_scales=True, **kw))
                        self.assertTrue(tma)
                        for c in tma:
                            self.assertGreaterEqual(c.kwargs['BLOCK_SIZE_N'], 128)
                            self.assertEqual(c.kwargs['BLOCK_SIZE_K'] % (4 * group), 0)


    @unittest.skipUnless(torch.cuda.get_device_capability()[0] >= 9, "Requires TMA")
    def test_mx_cache_separates_scale_layouts(self):
        from unittest.mock import patch
        from gemlite import core

        self.addCleanup(gemlite.enable_tma, core.GEMLITE_USE_TMA)
        weight = torch.ones((256, 128), device=device, dtype=torch.uint8)
        scales = torch.full((256, 8), 127, device=device, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        processor = A4W4_MXFP_dynamic(device=device, dtype=compute_dtype)
        for path, m in (("GEMM_SPLITK", 4), ("GEMM", 64)):
            kernel = core.GEMLITE_TRITON_MAPPING[path].kernel[1]
            x = torch.ones((m, 256), device=device, dtype=compute_dtype)
            with self.subTest(path=path), patch.object(kernel, "cache", {}):
                for tma in (False, True):
                    gemlite.enable_tma(tma)
                    layer = processor.from_packed_weights(weight, scales=scales)
                    self.assertEqual(layer.scales.ndim, 5 if tma else 2)
                    layer(x)
                self.assertEqual(len(core.cache_kernel_config(kernel, 6)), 2)

    def test_fast_mx_scale_layouts(self):
        from unittest.mock import patch
        from gemlite.dtypes import DType
        from gemlite.triton_kernels import gemm_kernels, gemm_splitK_kernels

        fp8 = torch.empty(0, device=device, dtype=torch.float8_e4m3fn)
        fp4 = torch.empty(0, device=device, dtype=torch.uint8)
        for kernel, m in ((gemm_kernels, 1024), (gemm_splitK_kernels, 8)):
            args = dict(a_ptr=fp8, b_ptr=fp4, M=m, M_CLOSEST=m, N=4096, K=4096, group_size=32,
                        elements_per_sample=2, a_sizeof=1, b_sizeof=1, type_id=DType.MXFP8.value * 100 + 4)
            configs = kernel.get_fast_autotune_config_nvidia()
            kw = dict(load_scales_as_block=True, channel_scale_mode=4, input_dtype=str(fp8.dtype))
            with patch.object(kernel, 'AUTOTUNE_SETTING', 'fast'):
                tiles = list(kernel.kernel_config_pruner(configs, args, use_5d_scales=False, **kw))
                tma = list(kernel.kernel_config_pruner(configs, args, use_5d_scales=True, **kw))
                self.assertTrue(tma)
                self.assertTrue(all(c.kwargs['BLOCK_SIZE_K'] >= 128 for c in tma))
                if kernel is gemm_kernels:
                    self.assertIn(64, {c.kwargs['BLOCK_SIZE_K'] for c in tiles})
                else:
                    self.assertTrue(all(c.kwargs['BLOCK_SIZE_K'] >= 128 for c in tiles))
                    long_tiles = {c.kwargs['BLOCK_SIZE_N'] for c in tiles if c.num_warps == 4
                                  and c.kwargs['BLOCK_SIZE_K'] == 512 and c.kwargs['SPLIT_K'] == 1}
                    self.assertTrue({32, 64}.issubset(long_tiles))


class TestGemliteMXFP(unittest.TestCase):
	def eval(self, gemlite_linear, tol: float = 1e-3):
		for batch_size in batch_sizes:
			x = input_data[batch_size]
			y_ref = linear_layer(x)
			for matmul_type in matmul_types:
				if(batch_size>1  and 'GEMV' in matmul_type): continue
				y_gem = gemlite_linear.forward_manual(x, matmul_type=matmul_type)
				err   = (y_ref - y_gem).abs().mean().item()
				self.assertTrue(err < tol, str(err) + ', expected < ' + str(tol) + ' | ' + matmul_type + ' | batch_size: ' + str(batch_size))

	# @unittest.skipIf(not is_fp8_supported(), "Skipping test: GPU does not support FP8")
	# def test_A16W8_MXFP(self):
	# 	gemlite_linear = A16W8_MXFP(device=device, dtype=compute_dtype).from_linear(linear_layer, del_orig=False)
	# 	self.assertTrue(gemlite_linear.W_q.numel() * gemlite_linear.W_q.itemsize == (in_features * out_features))
	# 	self.assertTrue(not gemlite_linear.scaled_activations)
	# 	self.eval(gemlite_linear, tol = 2e-4)

	# def test_A16W4_MXFP(self):
	# 	gemlite_linear = A16W4_MXFP(device=device, dtype=compute_dtype).from_linear(linear_layer, del_orig=False)
	# 	self.assertTrue(gemlite_linear.W_q.numel() * gemlite_linear.W_q.itemsize == (in_features * out_features // 2))
	# 	self.assertTrue(not gemlite_linear.scaled_activations)
	# 	self.eval(gemlite_linear, tol = 7e-4)
 
	@unittest.skipIf(not is_fp8_supported(), "Skipping test: GPU does not support FP8")
	def test_A8W8_MXFP_post_scale_dynamic(self):
		gemlite_linear = A8W8_MXFP_dynamic(device=device, dtype=compute_dtype, post_scale=True).from_linear(linear_layer, del_orig=False)
		self.assertTrue(gemlite_linear.W_q.numel() * gemlite_linear.W_q.itemsize == (in_features * out_features))
		self.assertTrue(gemlite_linear.scaled_activations)
		self.eval(gemlite_linear, tol = 2e-4)
  
	@unittest.skipIf(not is_fp8_supported(), "Skipping test: GPU does not support FP8")
	def test_A8W8_MXFP_dynamic(self):
		gemlite_linear = A8W8_MXFP_dynamic(device=device, dtype=compute_dtype, post_scale=False).from_linear(linear_layer, del_orig=False)
		self.assertTrue(gemlite_linear.W_q.numel() * gemlite_linear.W_q.itemsize == (in_features * out_features))
		self.assertTrue(gemlite_linear.scaled_activations)
		self.eval(gemlite_linear, tol = 2e-4)

	@unittest.skipIf(not is_fp8_supported(), "Skipping test: GPU does not support FP8")
	def test_A8W4_MXFP_dynamic(self):
		gemlite_linear = A8W4_MXFP_dynamic(device=device, dtype=compute_dtype).from_linear(linear_layer, del_orig=False)
		self.assertTrue(gemlite_linear.W_q.numel() * gemlite_linear.W_q.itemsize == (in_features * out_features // 2))
		self.assertTrue(gemlite_linear.scaled_activations)
		self.eval(gemlite_linear, tol = 7e-4)

	def test_A4W4_MXFP_dynamic(self):
		gemlite_linear = A4W4_MXFP_dynamic(device=device, dtype=compute_dtype).from_linear(linear_layer, del_orig=False)
		self.assertTrue(gemlite_linear.W_q.numel() * gemlite_linear.W_q.itemsize == (in_features * out_features // 2))
		self.assertTrue(gemlite_linear.scaled_activations)
		self.eval(gemlite_linear, tol = 1e-3)

	def test_transposed_dot_scaled(self):
		from unittest.mock import patch
		from gemlite import core

		self.addCleanup(gemlite.set_transposed_dot_scaled, core.GEMLITE_TRANSPOSED_DOT_SCALED)
		layer = A4W4_NVFP_dynamic(device=device, dtype=compute_dtype).from_linear(linear_layer, del_orig=False)
		for path, batch in (("GEMM", 128), ("GEMM_SPLITK", 3)):
			kernel = core.GEMLITE_TRITON_MAPPING[path].kernel[1]
			x = input_data[batch]
			ref = linear_layer(x)
			with self.subTest(path=path), patch.object(kernel, "cache", {}):
				for enabled in (True, False, True):
					gemlite.set_transposed_dot_scaled(enabled)
					y = layer.forward_manual(x, matmul_type=path)
					self.assertLess((y - ref).abs().mean().item(), 2e-3)

				index = kernel.keys.index("transposed_dot_scaled")
				self.assertEqual({key[index] for key in kernel.cache}, {True, False})
				self.assertEqual(len(core.cache_kernel_config(kernel, 6)), 2)

	def test_A4W4_NVFP_dynamic(self):
		gemlite_linear = A4W4_NVFP_dynamic(device=device, dtype=compute_dtype).from_linear(linear_layer, del_orig=False)
		self.assertTrue(gemlite_linear.W_q.numel() * gemlite_linear.W_q.itemsize == (in_features * out_features // 2))
		self.assertTrue(gemlite_linear.scaled_activations)
		self.eval(gemlite_linear, tol = 2e-3)



if __name__ == '__main__':
    unittest.main()
