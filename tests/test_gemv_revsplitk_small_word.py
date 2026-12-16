"""Regression tests for GEMV_REVSPLITK with one-bit weights and small groups."""

import unittest

import torch

import gemlite
from gemlite import DType


class TestGemvRevSplitKSmallWord(unittest.TestCase):
    def _run_case(self, k, dtype, fma_mode):
        torch.manual_seed(0)
        n, group_size, nbits = 1, 32, 1
        q = torch.randint(0, 2, (n, k), device="cuda", dtype=torch.uint8)
        scales = (torch.rand((n, k // group_size), device="cuda", dtype=dtype) + 0.01) * 0.05
        zeros = torch.rand((n, k // group_size), device="cuda", dtype=dtype) * 0.5
        x = torch.randn((1, k), device="cuda", dtype=dtype) / 10

        dt = {torch.float16: DType.FP16, torch.bfloat16: DType.BF16}[dtype]
        layer = gemlite.GemLiteLinearTriton(
            nbits, group_size, k, n, input_dtype=dt, output_dtype=dt
        )
        layer = layer.pack(q, scales, zeros, fma_mode=fma_mode)
        out = layer.forward_manual(x, "GEMV_REVSPLITK")

        s = scales.repeat_interleave(group_size, dim=1).double()
        z = zeros.repeat_interleave(group_size, dim=1).double()
        ref = (x.double() @ (q.double() * s - z * s).T).to(dtype)
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

    def test_one_bit_small_group(self):
        for dtype in (torch.float16, torch.bfloat16):
            for fma_mode in (True, False):
                for k in (128, 256):
                    with self.subTest(dtype=dtype, fma_mode=fma_mode, k=k):
                        self._run_case(k, dtype, fma_mode)


if __name__ == "__main__":
    unittest.main()
