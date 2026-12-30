# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
# Usage: python3 test_int.py [--autotune]
import sys
_autotune = '--autotune' in sys.argv
if _autotune: sys.argv.remove('--autotune')


import unittest
import torch
from gemlite import reset_config, set_autotune, set_native_atomic_bfp16
from gemlite.core import GemLiteLinearTriton, DType, TORCH_TO_DTYPE, forward_functional
from gemlite.triton_kernels.config import KERNEL_CACHE
from gemlite.quant_utils import scale_activations_per_token_torch as scale_activations

def is_fp8_supported():
    if not torch.cuda.is_available():
        return False
    capability = torch.cuda.get_device_capability(0) 
    return capability >= (8, 9)  

device        = 'cuda:0'
compute_dtype = torch.bfloat16 #float16, bfloat16
fp8_dtype     = torch.float8_e4m3fn #float8_e4m3fn / torch.float8_e5m2 (Nvidia)
gemlite_dtype = TORCH_TO_DTYPE[compute_dtype]
matmul_types  = ['GEMV_REVSPLITK', 'GEMV', 'GEMV_SPLITK', 'GEMM_SPLITK', 'GEMM']

reset_config()
if _autotune is False: set_autotune(False)
#set_native_atomic_bfp16(False)
KERNEL_CACHE.ENABLE = False

manual_seed               = 0
in_features, out_features = 4032, 2032
batch_sizes               = [1, 3, 5, 16, 30, 65, 100, 250]
W_nbits, group_size       = 4, 128 #128 / in_features

assert in_features % 32 == 0, "in_features must be divisible by 32 for the current implementation"

if group_size is None:
    group_size = in_features
if group_size < in_features:
    in_features = (in_features // group_size) * group_size #ensure divisibility for current implementation

def gen_data(in_features, out_features, W_nbits, group_size, dtype=compute_dtype):

    W_q = torch.randint(0, 2**W_nbits - 1, (out_features, in_features), device=device).to(torch.uint8)

    shape  = (out_features, in_features)
    gs     = W_q.numel() // group_size
    scales = torch.ones((gs, 1), device=device, dtype=dtype) * 0.001
    zeros  = torch.zeros((gs, 1), device=device, dtype=dtype) * ((2**W_nbits - 1)//2)
    W      = ((W_q.reshape([-1, group_size]) - zeros) * scales).to(fp8_dtype).to(dtype)

    zeros = torch.mean(W_q.reshape([-1, group_size]).float() - (W / scales).float(), axis=1, keepdim=True).to(dtype)
    W     = ((W_q.reshape([-1, group_size]).to(dtype) - zeros) * scales)
    W     = W.reshape(shape)

    return W, W_q, scales, zeros

torch.random.manual_seed(manual_seed)
W, W_q, scales, zeros  = gen_data(in_features, out_features, W_nbits=W_nbits, group_size=group_size)

#Pre-cache data for faster processing
input_data = {}
for batch_size in batch_sizes:
    torch.random.manual_seed(manual_seed)
    input_data[batch_size] = torch.randn((batch_size, in_features), dtype=compute_dtype, device=device) / 10.

class TestGemLiteLinearTriton(unittest.TestCase):

    def eval(self, gemlite_linear, ref_fn, tol: float = 1e-3, input_fn=None, _matmul_types=None):
        """
        Shared evaluation method.
        Args:
            gemlite_linear: the quantized linear layer to test
            ref_fn: callable(x) -> y_ref, computes the reference output
            tol: error tolerance
            input_fn: optional callable(batch_size) -> x, custom input generator.
                      If None, uses pre-cached input_data.
            _matmul_types: optional list of matmul types to test. If None, uses global matmul_types.
        """
        if _matmul_types is None:
            _matmul_types = matmul_types

        for batch_size in batch_sizes:
            if input_fn is not None:
                x = input_fn(batch_size)
            else:
                x = input_data[batch_size]

            y_ref = ref_fn(x)

            for matmul_type in _matmul_types:
                if batch_size > 4 and 'GEMV' in matmul_type:
                    continue
                y_gem = gemlite_linear.forward_manual(x, matmul_type=matmul_type)
                err   = (y_ref - y_gem).abs().mean().item()
                self.assertTrue(err < tol, str(err) + ', expected < ' + str(tol) + ' | ' + matmul_type + ' | batch_size: ' + str(batch_size))

    def test_fp16xfp16(self):
        gemlite_linear = GemLiteLinearTriton(W_nbits=16, 
                        group_size=None, 
                        in_features=in_features, 
                        out_features=out_features, 
                        input_dtype=gemlite_dtype, 
                        output_dtype=gemlite_dtype,
                        scaled_activations=False)

        gemlite_linear.pack(W, None, None, None)

        #No weight unpacking / dequant
        self.assertTrue(gemlite_linear.W_group_mode == 0 and gemlite_linear.channel_scale_mode == 0)
        #Use non-contiguous when data is not packed
        self.assertTrue(gemlite_linear.data_contiguous == False)

        def ref_fn(x):
            return torch.matmul(x.to(compute_dtype), W.T)

        self.eval(gemlite_linear, ref_fn, tol=5e-3) #higher tol for gemv kernels, otherwise 1e-3 is fine

    def test_fp16xWn_asymmetric(self):
        #FP16 x Wn / asymmetric 
        gemlite_linear = GemLiteLinearTriton(W_nbits, 
                        group_size=group_size, 
                        in_features=in_features, 
                        out_features=out_features, 
                        input_dtype=gemlite_dtype, 
                        output_dtype=gemlite_dtype)

        gemlite_linear.pack(W_q, scales, zeros, None)

        if(group_size == in_features):
            #Weights are unpacked() then shift only if group_size == in_features (1) otherwise (3)
            self.assertTrue((gemlite_linear.W_group_mode == 1 and gemlite_linear.channel_scale_mode == 1) or 
                            (gemlite_linear.W_group_mode == 3 and gemlite_linear.channel_scale_mode == 0)) 
        else:
            self.assertTrue(gemlite_linear.W_group_mode in [3, 4] and gemlite_linear.channel_scale_mode == 0)

        #Use-contiguous when data is packed
        self.assertTrue(gemlite_linear.data_contiguous == True)

        def ref_fn(x):
            return torch.matmul(x.to(compute_dtype), W.T)

        self.eval(gemlite_linear, ref_fn, tol=1e-3)

    def test_int8xWn_symmetric_no_activation_scaling(self):
        #INT8 x Wn - symmetric / no scaling activation scaling

        gemlite_linear = GemLiteLinearTriton(W_nbits, 
                        group_size=group_size, 
                        in_features=in_features, #only channelwise is supported 
                        out_features=out_features, 
                        input_dtype=DType.INT8, 
                        output_dtype=DType.FP32,
                        scaled_activations=False) 

        _scales = torch.randn((out_features, 1), dtype=compute_dtype, device=device) * 1e-4
        gemlite_linear.pack(W_q, scales=_scales, zeros=7, bias=None)

        #Weights are unpacked() then shifted by 7
        self.assertTrue(gemlite_linear.W_group_mode == 1) 
        #Since the scales are channel-wise, we perform scaling post K-sum
        self.assertTrue(gemlite_linear.channel_scale_mode == 1)

        def input_fn(batch_size):
            return (torch.randint(-10, 10, (batch_size, in_features), device=device)).to(torch.int8)

        def ref_fn(x):
            return torch.matmul(x.to(compute_dtype), ((W_q.to(compute_dtype) - 7) * _scales).T)

        self.eval(gemlite_linear, ref_fn, tol=1e-3, input_fn=input_fn)

    def test_int8xWn_scaled_activations(self):
        #INT8 x Wn - activation scaling only

        gemlite_linear = GemLiteLinearTriton(W_nbits=W_nbits, 
                        group_size=group_size, 
                        in_features=in_features, 
                        out_features=out_features, 
                        input_dtype=DType.INT8, 
                        output_dtype=DType.FP32,
                        scaled_activations=True)

        gemlite_linear.pack(W_q, scales=None, zeros=7, bias=None)
        gemlite_linear.meta_dtype = DType.FP32

        #Weights are unpacked() then shifted by 7
        self.assertTrue(gemlite_linear.W_group_mode == 1) 
        #Activations only are scaled
        self.assertTrue(gemlite_linear.channel_scale_mode == 2)

        def input_fn(batch_size):
            return torch.randn((batch_size, in_features), dtype=torch.float16, device=device) / 20.

        def ref_fn(x):
            _x, _x_scaled = scale_activations(x, w_dtype=torch.int8)
            return torch.matmul(_x.to(torch.float16), (W_q.to(torch.float16) - 7).T) * _x_scaled

        self.eval(gemlite_linear, ref_fn, tol=7e-3, input_fn=input_fn)

    def test_int8Wn_scaled_weights_scaled_activations(self):
        #INT8 x Wn - activation scaling only

        gemlite_linear = GemLiteLinearTriton(W_nbits=8, 
                        group_size=in_features,  #only channel-wise supported
                        in_features=in_features, 
                        out_features=out_features, 
                        input_dtype=DType.INT8, 
                        output_dtype=DType.FP32,
                        scaled_activations=True)

        _scales = torch.randn((out_features, 1), dtype=compute_dtype, device=device) * 1e-4
        gemlite_linear.pack(W_q, scales=_scales, zeros=7, bias=None)

        #Weights are unpacked() then shifted by 7 if group_size == in_features (1), otherwise (3)
        self.assertTrue(gemlite_linear.W_group_mode == 1) 
        #Activations only are scaled if group_size != in_features (2) otherwise bot are scales merged (3)
        self.assertTrue(gemlite_linear.channel_scale_mode == 3)

        def ref_fn(x):
            _x, _x_scaled = scale_activations(x, w_dtype=torch.int8)
            return torch.matmul(_x.to(compute_dtype), ((W_q.to(compute_dtype) - 7) * _scales).T) * _x_scaled

        self.eval(gemlite_linear, ref_fn, tol=1e-3)

    @unittest.skipIf(not is_fp8_supported(), "Skipping test: GPU does not support FP8")
    def test_fp8xfp8(self):
        #FP8 x FP8 - no scaling

        gemlite_linear = GemLiteLinearTriton(W_nbits=8, 
                        group_size=None, 
                        in_features=in_features, 
                        out_features=out_features, 
                        input_dtype=TORCH_TO_DTYPE[fp8_dtype], 
                        output_dtype=gemlite_dtype,
                        scaled_activations=False)

        gemlite_linear.pack(W.to(fp8_dtype), None, None, None)

        #No weight unpacking / dequant
        self.assertTrue(gemlite_linear.W_group_mode == 0)
        #No channel-wise scaling
        self.assertTrue(gemlite_linear.channel_scale_mode == 0)

        def input_fn(batch_size):
            return (torch.randn((batch_size, in_features), dtype=compute_dtype, device=device) / 10.).to(fp8_dtype)

        def ref_fn(x):
            return torch.matmul(x.to(compute_dtype), W.T)

        self.eval(gemlite_linear, ref_fn, tol=5e-3, input_fn=input_fn) #needs higher tolerance with fp8

    @unittest.skipIf(not is_fp8_supported(), "Skipping test: GPU does not support FP8")
    def test_fp8xfp8_scaled_weights_scaled_activations(self):
        #FP8 x FP8 - both activations and weights are scaled

        gemlite_linear = GemLiteLinearTriton(W_nbits=8, 
                        group_size=in_features, 
                        in_features=in_features, 
                        out_features=out_features, 
                        input_dtype=TORCH_TO_DTYPE[fp8_dtype], 
                        output_dtype=gemlite_dtype,
                        scaled_activations=True)

        _scales = torch.randn((1, out_features), dtype=compute_dtype, device=device) * 1e-4
        gemlite_linear.pack(W.to(fp8_dtype), scales=_scales, zeros=None, bias=None)

        #No weight unpacking / dequant
        self.assertTrue(gemlite_linear.W_group_mode == 0)
        #Both activations and weights are scales
        self.assertTrue(gemlite_linear.channel_scale_mode == 3)

        def ref_fn(x):
            _x, scales_x = scale_activations(x, w_dtype=fp8_dtype)
            return torch.matmul(_x.to(compute_dtype), W.T) * (_scales * scales_x)

        self.eval(gemlite_linear, ref_fn, tol=5e-3) #needs higher tolerance with fp8

    @unittest.skipIf(not is_fp8_supported(), "Skipping test: GPU does not support FP8")
    def test_fp8xWn_scaled_activations(self):
        #FP8 x Wn - asymmetric, with activation scaling

        gemlite_linear = GemLiteLinearTriton(W_nbits, 
                        group_size=group_size, 
                        in_features=in_features, 
                        out_features=out_features, 
                        input_dtype=TORCH_TO_DTYPE[fp8_dtype], 
                        output_dtype=gemlite_dtype,
                        scaled_activations=True)

        gemlite_linear.pack(W_q, scales, zeros, None)

        if(group_size == in_features):
            #weight unpacking and shift if group_size == in_features else (3)
            self.assertTrue((gemlite_linear.W_group_mode == 1) and (gemlite_linear.channel_scale_mode == 3) or
                            (gemlite_linear.W_group_mode == 3 and gemlite_linear.channel_scale_mode == 2))
        else:
            #activations and weights are scaled psot accumulation if group_size==in_features else (2)
            self.assertTrue(gemlite_linear.W_group_mode in [3, 4])
            self.assertTrue(gemlite_linear.channel_scale_mode == 2)

        def input_fn(batch_size):
            return (torch.randn((batch_size, in_features), dtype=compute_dtype, device=device) / 10.).to(fp8_dtype).to(compute_dtype)

        def ref_fn(x):
            _x, _scaled_x = scale_activations(x, w_dtype=fp8_dtype)
            return torch.matmul(_x.to(compute_dtype), W.T) * _scaled_x

        self.eval(gemlite_linear, ref_fn, tol=5e-3, input_fn=input_fn) #needs higher tolerance with fp8

    @unittest.skipIf(not is_fp8_supported(), "Skipping test: GPU does not support FP8")
    def test_fp8xWn_no_activation_scaling(self):
        #FP8 x Wn - asymmetric, no activation scaling

        gemlite_linear = GemLiteLinearTriton(W_nbits, 
                        group_size=group_size, 
                        in_features=in_features, 
                        out_features=out_features, 
                        input_dtype=TORCH_TO_DTYPE[fp8_dtype], 
                        output_dtype=gemlite_dtype,
                        scaled_activations=False)

        gemlite_linear.pack(W_q, scales, zeros, None)

        if(group_size == in_features):
            #Weight shift only if group_size==in_features else (3)
            self.assertTrue((gemlite_linear.W_group_mode == 1 and gemlite_linear.channel_scale_mode == 1) or
                            (gemlite_linear.W_group_mode == 3 and gemlite_linear.channel_scale_mode == 0))
        else:
            #weight scaling only - post accumulator if group_size==in_features else (0) 
            self.assertTrue(gemlite_linear.W_group_mode in [3, 4])
            self.assertTrue(gemlite_linear.channel_scale_mode == 0)

        def input_fn(batch_size):
            return (torch.randn((batch_size, in_features), dtype=compute_dtype, device=device) / 10.).to(fp8_dtype)

        def ref_fn(x):
            return torch.matmul(x.to(compute_dtype), W.T)

        self.eval(gemlite_linear, ref_fn, tol=5e-3, input_fn=input_fn) #needs higher tolerance with fp8

    def test_int8_block_quant(self):
        #A8W8 INT8 dynamic with DeepSeek-style 128x128 block quantization
        from gemlite.helper import A8W8_INT8_dynamic
        lin = torch.nn.Linear(in_features, out_features, bias=False, dtype=compute_dtype, device=device)
        with torch.no_grad():
            lin.weight.copy_(W.to(compute_dtype))
        gemlite_linear = A8W8_INT8_dynamic(device=device, dtype=compute_dtype, block_quant=True).from_linear(lin, del_orig=False)

        self.assertTrue(gemlite_linear.W_group_mode == 0)
        self.assertTrue(gemlite_linear.channel_scale_mode == 5)

        def input_fn(batch_size):
            return torch.randn((batch_size, in_features), dtype=compute_dtype, device=device) / 10.

        def ref_fn(x):
            return torch.matmul(x.to(compute_dtype), W.T)

        self.eval(gemlite_linear, ref_fn, tol=5e-3, input_fn=input_fn, _matmul_types=matmul_types)

    @unittest.skipIf(not is_fp8_supported(), "Skipping test: GPU does not support FP8")
    def test_fp8_block_quant(self):
        #A8W8 FP8 dynamic with DeepSeek-style 128x128 block quantization
        from gemlite.helper import A8W8_FP8_dynamic
        lin = torch.nn.Linear(in_features, out_features, bias=False, dtype=compute_dtype, device=device)
        with torch.no_grad():
            lin.weight.copy_(W.to(compute_dtype))
        gemlite_linear = A8W8_FP8_dynamic(device=device, dtype=compute_dtype, block_quant=True).from_linear(lin, del_orig=False)

        self.assertTrue(gemlite_linear.W_group_mode == 0)
        self.assertTrue(gemlite_linear.channel_scale_mode == 5)

        def input_fn(batch_size):
            return torch.randn((batch_size, in_features), dtype=compute_dtype, device=device) / 10.

        def ref_fn(x):
            return torch.matmul(x.to(compute_dtype), W.T)

        self.eval(gemlite_linear, ref_fn, tol=5e-3, input_fn=input_fn, _matmul_types=matmul_types)

    @unittest.skipIf(not is_fp8_supported(), "FP8 required")
    def test_block_scale_edges(self):
        from gemlite.helper import A8W8_FP8_dynamic, A8W8_INT8_dynamic

        # Only the last column contributes. Distinct row and block scales
        # expose an incorrect scale index even when the output is finite.
        for n, k in ((256, 256), (131, 384)):
            weight = torch.zeros((n, k), dtype=compute_dtype, device=device)
            weight[:128, -1] = 1
            weight[128:, -1] = -2
            for dynamic in (A8W8_FP8_dynamic, A8W8_INT8_dynamic):
                layer = dynamic(device=device, dtype=compute_dtype, block_quant=True).from_weights(weight)
                for m in (1, 10, 32):
                    x = torch.zeros((m, k), device=device, dtype=compute_dtype)
                    x[:, -1] = torch.arange(1, m + 1, device=device)
                    expected = x[:, -1:] * weight[:, -1]
                    for path in matmul_types if m == 1 else ("GEMM", "GEMM_SPLITK"):
                        with self.subTest(dtype=dynamic.__name__, path=path, m=m, n=n, k=k):
                            torch.testing.assert_close(layer.forward_manual(x, path), expected)

    @unittest.skipIf(torch.version.hip is not None, "NVIDIA fast configs")
    def test_channelwise_fp8_tile_width(self):
        from gemlite.triton_kernels import gemm_kernels, gemm_splitK_kernels

        # The scale group spans the full input width. Clamping after rounding
        # would give tl.arange a non-power-of-two K tile.
        a = torch.empty(0, device=device, dtype=fp8_dtype)
        for kernel, m in ((gemm_kernels, 129), (gemm_splitK_kernels, 10)):
            args = dict(a_ptr=a, b_ptr=a, M=m, M_CLOSEST=m, N=257, K=224, group_size=224,
                        elements_per_sample=1, a_sizeof=1, b_sizeof=1,
                        type_id=TORCH_TO_DTYPE[fp8_dtype].value * 100 + 8)
            tiles = list(kernel.kernel_config_pruner(
                kernel.get_fast_autotune_config_nvidia(), args, load_scales_as_block=False,
                use_5d_scales=False, channel_scale_mode=3, input_dtype=str(a.dtype)))
            self.assertTrue(tiles)
            for tile in tiles:
                width = tile.kwargs['BLOCK_SIZE_K']
                self.assertTrue(width > 0 and width & (width - 1) == 0, tile)

    @unittest.skipIf(torch.version.hip is not None, "CUDA grouped INT4 decode")
    def test_decode_dispatch(self):
        from gemlite.core import get_matmul_type

        for group_size in (32, 64, 128, 256, None):
            for m, expected in ((1, "GEMV_REVSPLITK"), (2, "GEMV_REVSPLITK"),
                                (3, "GEMM_SPLITK"), (32, "GEMM_SPLITK"), (33, "GEMM")):
                self.assertEqual(get_matmul_type(m, 4, False, group_size, 8), expected)
        self.assertEqual(get_matmul_type(2, 1, False, 32, 32), "GEMV")
        self.assertEqual(get_matmul_type(2, 4, True, 16, 2), "GEMM_SPLITK")
        self.assertEqual(get_matmul_type(2, 8, False, None, 1), "GEMV_SPLITK")

    def test_grouped_int4_partial_output_tiles(self):
        # Include odd group counts, partial N tiles and both channel-wise encodings.
        for group, k, n in ((32, 96, 31), (64, 192, 67), (128, 384, 67), (256, 768, 67),
                            (None, 224, 67), (224, 224, 67)):
            q = torch.arange(n * k, device=device).view(n, k).remainder(15).to(torch.uint8)
            scales = torch.tensor([1., 2., 4.], device=device, dtype=torch.bfloat16)[:k // (group or k)].repeat(n, 1)
            zeros = torch.full_like(scales, 7)
            layer = GemLiteLinearTriton(4, group, k, n, input_dtype=DType.BF16, output_dtype=DType.BF16)
            layer.pack(q, scales, zeros)
            w = (q.float() - 7) * scales.float().repeat_interleave(group or k, dim=1)
            for m in (1, 2, 3, 32, 33):
                with self.subTest(group=group, m=m, n=n):
                    x = torch.zeros((m, k), device=device, dtype=torch.bfloat16)
                    x[:, [0, k // 3, -1]] = torch.arange(m * 3, device=device).view(m, 3).remainder(5).bfloat16()
                    torch.testing.assert_close(layer(x).float(), x.float() @ w.T, rtol=0, atol=0)

    def test_low_bit_small_group_gemv_routing(self):
        from gemlite.core import get_default_gemv

        self.assertEqual(get_default_gemv(1, False, 32, 32), "GEMV")
        self.assertEqual(get_default_gemv(2, False, 16, 16), "GEMV")
        self.assertEqual(get_default_gemv(4, False, 64, 8), "GEMV_REVSPLITK")

        cases = ((1, 32), (2, 16))
        for nbits, group_size in cases:
            for k in (128, 256):
                for dtype in (torch.float16, torch.bfloat16):
                    for fma_mode in (False, True):
                        torch.manual_seed(0)
                        n = 1
                        q = torch.randint(0, 1 << nbits, (n, k), device=device, dtype=torch.uint8)
                        scales = (torch.rand((n, k // group_size), device=device, dtype=dtype) + 0.01) * 0.05
                        zeros = torch.rand((n, k // group_size), device=device, dtype=dtype) * 0.5
                        x = torch.randn((1, k), device=device, dtype=dtype) / 10.0

                        dt = TORCH_TO_DTYPE[dtype]
                        layer = GemLiteLinearTriton(
                            nbits, group_size, k, n, input_dtype=dt, output_dtype=dt
                        )
                        layer = layer.pack(q, scales, zeros, fma_mode=fma_mode)
                        out = layer(x)

                        s = scales.repeat_interleave(group_size, dim=1).double()
                        z = zeros.repeat_interleave(group_size, dim=1).double()
                        ref = (x.double() @ (q.double() * s - z * s).T).to(dtype)
                        tol = 1e-2 if dtype == torch.bfloat16 else 2e-3
                        self.assertTrue((out - ref).abs().max().item() < tol)

if __name__ == '__main__':
    unittest.main()
