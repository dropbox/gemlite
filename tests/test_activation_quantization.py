# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
import unittest
from functools import partial
from unittest.mock import patch

import torch
from torch.nn import functional as F

from gemlite import quant_utils as q


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestActivationQuantization(unittest.TestCase):
    def test_pre_activation_and_padding(self):
        # Both dimensions have partial tiles. Use a strided input to check
        # that the up projection starts at the logical half-width.
        gate = torch.linspace(-3, 3, 35 * 96, device="cuda").view(35, 96).bfloat16()
        up = gate.flip(0) * 0.5
        x = torch.stack((gate, up), dim=1).reshape(35, 192)
        x = torch.stack((x, -x), dim=-1)[..., 0]
        silu = F.silu(gate.float())
        gelu = F.gelu(gate.float())
        gelu_tanh = F.gelu(gate.float(), approximate="tanh")
        scale = torch.tensor([32.], device="cuda")
        for quantize, group, identity, kwargs in (
            (q.scale_activations_mxfp8, 32, 127, {}),
            (q.scale_activations_mxfp4, 32, 127, {}),
            (q.scale_activations_nvfp4, 16, 1, {"meta_scale": scale}),
            (q.scale_activations_nvfp4, 16, 1, {}),
        ):
            for mode, inp, ref in (
                ("silu", gate, silu),
                ("silu_and_mul", x, silu * up.float()),
                ("gelu", gate, gelu),
                ("gelu_tanh", gate, gelu_tanh),
                ("gelu_and_mul", x, gelu * up.float()),
                ("gelu_tanh_and_mul", x, gelu_tanh * up.float()),
                ("relu2", gate, F.relu(gate.float()).square()),
            ):
                with self.subTest(format=quantize.__name__, mode=mode, static=bool(kwargs)):
                    actual = quantize(inp, pre_activation=mode, **kwargs)
                    expected = quantize(ref.bfloat16(), **kwargs)
                    for a, b in zip(actual, expected):
                        torch.testing.assert_close(a.view(torch.uint8), b.view(torch.uint8))
                    scales = actual[1]
                    self.assertEqual(scales.shape, (64 if group == 32 else 48, 96 // group))
                    self.assertTrue((scales[35:].float() == identity).all())

    def test_fp8_int8_pre_activation(self):
        for quantize, k in ((q.scale_activations_per_token, 301),
                            (q.scale_activations_per_block, 384)):
            # Strided reads, dense stores, and a partial final tile.
            x = torch.arange(15 * 4 * k, device="cuda").reshape(3, 5, 4 * k)
            x = ((x % 17 - 8) / 4).bfloat16()[..., ::2]
            gate, up = x.chunk(2, dim=-1)
            for mode, value in (("silu", F.silu(gate.float())),
                                ("gelu", F.gelu(gate.float())),
                                ("gelu_tanh", F.gelu(gate.float(), approximate="tanh")),
                                ("relu2", F.relu(gate.float()).square())):
                modes = [(mode, gate, value)]
                if mode != "relu2":
                    modes.append((mode + "_and_mul", x, value * up.float()))
                for activation, inp, ref in modes:
                    for dtype in (torch.int8, torch.float8_e4m3fn):
                        with self.subTest(k=k, activation=activation, dtype=dtype):
                            actual = quantize(inp, dtype, pre_activation=activation)
                            expected = quantize(ref.bfloat16().contiguous(), dtype)
                            self.assertEqual(actual[0].shape, (3, 5, k))
                            for a, b in zip(actual, expected):
                                torch.testing.assert_close(a.view(torch.uint8), b.view(torch.uint8))

    def test_gated_quantization_reference(self):
        # Round the product once, before computing the scale.
        x = torch.linspace(-2, 3, 10 * 768, device="cuda").view(2, 5, 768).bfloat16()
        gate, up = x.chunk(2, -1)
        activated = (F.silu(gate.float()) * up.float()).bfloat16()
        for fn in (q.scale_activations_per_token_torch, q.scale_activations_per_block_torch):
            actual = fn(x, torch.int8, pre_activation="silu_and_mul")
            expected = fn(activated, torch.int8)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_fp8_int8_gated_linear(self):
        from gemlite.helper import A8W8_fp8_dynamic, A8W8_int8_dynamic

        source = torch.nn.Linear(384, 256, bias=False, device="cuda", dtype=torch.bfloat16)
        x = source.weight.new_zeros((2, 5, 768))
        x[..., 383] = 1
        x[..., -1] = torch.arange(1, 11, device="cuda").view(2, 5)
        gate, up = x.chunk(2, dim=-1)
        activated = (F.silu(gate.float()) * up.float()).bfloat16()
        for cls in (A8W8_fp8_dynamic, A8W8_int8_dynamic):
            for block in (False, True):
                with self.subTest(processor=cls.__name__, block=block):
                    layer = cls(block_quant=block).from_linear(source, del_orig=False)
                    expected = layer(activated)
                    layer.pre_activation = "silu_and_mul"
                    torch.testing.assert_close(layer(x), expected)
                    with self.assertRaisesRegex(ValueError, "width"):
                        layer(x[..., :-2])

    def test_fp4_midpoints_and_packing(self):
        # Amax 6 gives scale 1. E2M1 ties round to even, low nibble first.
        values = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5., 6.]
        x = torch.tensor([values + [-v for v in values]], device="cuda").repeat(1, 2)
        expected = torch.tensor([[0x20, 0x42, 0x64, 0x76, 0xA8, 0xCA, 0xEC, 0xFE]],
                                dtype=torch.uint8, device="cuda").repeat(1, 2)
        torch.testing.assert_close(q.scale_activations_mxfp4_torch(x)[0], expected)
        torch.testing.assert_close(q.scale_activations_nvfp4_torch(x, meta_scale=x.new_ones(1))[0], expected)
        for ptx in {False, q.GEMLITE_ENABLE_PTX_FP4_PACK}:
            with patch.object(q, "GEMLITE_ENABLE_PTX_FP4_PACK", ptx):
                torch.testing.assert_close(q.scale_activations_mxfp4(x)[0], expected)
                torch.testing.assert_close(
                    q.scale_activations_nvfp4(x, meta_scale=x.new_ones(1))[0], expected)

    def test_nvfp4_scale_rounding(self):
        # Multiplying first rounds the FP32 intermediate to the E4M3
        # midpoint 1.8125, which rounds down to 1.75 instead of up to 1.875.
        x = torch.full((1, 16), 0.283203125, dtype=torch.bfloat16, device="cuda")
        meta_scale = torch.tensor([38.4], dtype=torch.float32, device=x.device)
        _, scales, _ = q.scale_activations_nvfp4(x, meta_scale=meta_scale)
        self.assertEqual(scales[0, 0].float().item(), 1.875)

    def test_dynamic_scale_lifetime(self):
        x = torch.ones((33, 96), device="cuda", dtype=torch.bfloat16)
        x[-1, -1] = 4.
        first = q.scale_activations_nvfp4(x)[2]
        second = q.scale_activations_nvfp4(2 * x)[2]
        self.assertEqual(first.item(), 448 * 6 / 4)
        self.assertEqual(second.item(), 448 * 6 / 8)

    def test_aligned_data_with_extra_scale_rows(self):
        # M=16 fills the data tile, but the grid also covers 16 padding rows.
        # K=120 needs an input mask even though the packed width fits a tile.
        for k in (120, 128):
            x = torch.ones((16, k), device="cuda", dtype=torch.bfloat16)
            for fn in (q.scale_activations_mxfp4, q.scale_activations_mxfp8):
                with self.subTest(width=k, quantizer=fn.__name__):
                    packed, scales = fn(x)
                    self.assertEqual(scales.shape, (32, 4))
                    self.assertTrue((scales[16:] == 127).all())
                    if fn is q.scale_activations_mxfp4:
                        # A unit value uses scale 1/4 and E2M1 code 6.
                        self.assertTrue((packed[:, :k // 2] == 0x66).all())
                        self.assertTrue((packed[:, k // 2:] == 0).all())
                    else:
                        self.assertTrue((packed[:, :k].float() == 256).all())
                        self.assertTrue((packed[:, k:].float() == 0).all())

    def test_partial_group_is_padded_per_row(self):
        for k in (3000, 2981):
            gate = torch.randn(10, k, device="cuda", dtype=torch.bfloat16)
            up = torch.randn_like(gate)
            for fn, group in ((q.scale_activations_mxfp4, 32),
                              (q.scale_activations_mxfp8, 32),
                              (q.scale_activations_nvfp4, 16)):
                pad = (0, -k % group)
                for mode in ("none", "silu_and_mul", "gelu_and_mul", "gelu_tanh_and_mul", "relu2"):
                    with self.subTest(k=k, quantizer=fn.__name__, mode=mode):
                        inputs = (gate, up) if mode.endswith("_and_mul") else (gate,)
                        x = torch.cat(inputs, dim=1)
                        padded = torch.cat([F.pad(t, pad) for t in inputs], dim=1)
                        actual = fn(x, pre_activation=mode)
                        expected = fn(padded, pre_activation=mode)
                        for a, b in zip(actual, expected):
                            torch.testing.assert_close(a.view(torch.uint8), b.view(torch.uint8))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10
                         and not torch.version.hip, "Requires NVIDIA scaled dot support")
    def test_unaligned_linear_last_column(self):
        from gemlite.helper import A4W4_MXFP_dynamic, A4W4_NVFP_dynamic, A8W8_MXFP_dynamic

        # Exact powers of two in the last column expose lost tails and values
        # leaking across rows. Only that column contributes to the product.
        layer = torch.nn.Linear(3000, 4000, bias=False, dtype=torch.bfloat16, device="cuda")
        with torch.no_grad():
            layer.weight.zero_()
            layer.weight[::2, -1] = 1
            layer.weight[1::2, -1] = -1
        x = layer.weight.new_zeros((10, 3000))
        x[:, -1] = 1
        reference = x.float() @ layer.weight.float().T
        for processor in (A4W4_MXFP_dynamic(), A4W4_NVFP_dynamic(),
                          A8W8_MXFP_dynamic(post_scale=False)):
            with self.subTest(processor=type(processor).__name__):
                linear = processor.from_linear(layer, del_orig=False)
                self.assertEqual(linear.in_features, 3000)
                self.assertEqual(linear.orig_shape.tolist(), [4000, 3000])
                torch.testing.assert_close(linear(x).float(), reference)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10
                         and not torch.version.hip, "Requires NVIDIA scaled dot support")
    def test_gated_linear_partial_width(self):
        from gemlite.helper import A4W4_MXFP_dynamic, A4W4_NVFP_dynamic, A8W8_MXFP_dynamic

        # K=97 needs a full extra NVFP4 group. Padding the concatenated tensor
        # at the end would shift the split and read up values from the wrong row.
        k = 97
        source = torch.nn.Linear(k, 67, bias=False, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            source.weight.zero_()
            source.weight[:, -1] = 1
        x = source.weight.new_zeros((2, 5, 2 * k))
        x[..., k - 1] = 1
        x[..., -1] = torch.arange(1, 11, device="cuda").view(2, 5)
        gate, up = x.chunk(2, dim=-1)
        activated = (F.gelu(gate.float(), approximate="tanh") * up.float()).bfloat16()
        for processor in (A4W4_MXFP_dynamic(), A4W4_NVFP_dynamic(),
                          A8W8_MXFP_dynamic(post_scale=False), A8W8_MXFP_dynamic(post_scale=True)):
            layer = processor.from_linear(source, del_orig=False)
            with patch.object(F, "pad", side_effect=AssertionError("unexpected activation padding")):
                expected = layer(activated)
                self.assertTrue((expected > 0).all())
                layer.pre_activation = "gelu_tanh_and_mul"
                torch.testing.assert_close(layer(x), expected)
            with self.assertRaisesRegex(ValueError, "width"):
                layer(x[..., :64])

    def test_invalid_activation_and_width(self):
        # 384 input columns are aligned, but the 192-column product is not.
        with self.assertRaisesRegex(AssertionError, "divisible"):
            q.scale_activations_per_block(torch.ones((3, 384), device="cuda"),
                                          torch.int8, pre_activation="silu_and_mul")
        x = torch.ones((3, 96), device="cuda")
        for fn in (q.scale_activations_mxfp4, q.scale_activations_mxfp8,
                   q.scale_activations_nvfp4, partial(q.scale_activations_per_token, w_dtype=torch.int8),
                   partial(q.scale_activations_per_block, w_dtype=torch.int8)):
            with self.assertRaisesRegex(ValueError, "pre_activation"):
                fn(x, pre_activation="unknown")
            with self.assertRaisesRegex(ValueError, "width"):
                fn(x[:, :47], pre_activation="silu_and_mul")


if __name__ == "__main__":
    unittest.main()
