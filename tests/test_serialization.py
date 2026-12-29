# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
# Usage: python3 test_serialization.py [--autotune]
import sys
_autotune = '--autotune' in sys.argv
if _autotune: sys.argv.remove('--autotune')

import unittest
import torch
from gemlite import reset_config, set_autotune
from gemlite.core import GemLiteLinearTriton, DType, TORCH_TO_DTYPE
from gemlite.triton_kernels.config import KERNEL_CACHE
from gemlite.helper import A4W4_MXFP_dynamic, A4W4_NVFP_dynamic, patch_model

def is_fp8_supported():
    if not torch.cuda.is_available():
        return False
    capability = torch.cuda.get_device_capability(0)
    return capability >= (8, 9)

device        = 'cuda:0'
compute_dtype = torch.bfloat16
gemlite_dtype = TORCH_TO_DTYPE[compute_dtype]
dummy_file    = "/tmp/_test_serial.pt"

reset_config()
if not _autotune: set_autotune(False)
KERNEL_CACHE.ENABLE = False

def _check_serialization(test_case, gemlite_linear, matmul_type='GEMM', batch_size=32, tol=1e-7):
    """Shared serialization round-trip check."""
    in_features = gemlite_linear.in_features

    torch.save(gemlite_linear.state_dict(), dummy_file)

    loaded = GemLiteLinearTriton()
    loaded.load_state_dict(torch.load(dummy_file))

    # Check meta_args match
    ref_meta = gemlite_linear.get_meta_args()
    loaded_meta = loaded.get_meta_args()
    for i in range(len(ref_meta)):
        test_case.assertEqual(ref_meta[i], loaded_meta[i], f"meta_args mismatch at {i}: {ref_meta[i]} != {loaded_meta[i]}")

    # Check tensor_args match
    ref_tensors = gemlite_linear.get_tensor_args()
    loaded_tensors = loaded.get_tensor_args()
    for i in range(len(ref_tensors)):
        if ref_tensors[i] is not None and ref_tensors[i].numel() > 0:
            diff = (ref_tensors[i].float() - loaded_tensors[i].float()).abs().mean().item()
            test_case.assertEqual(diff, 0, f"tensor_args mismatch at {i}: mean diff = {diff}")

    # Check inference matches
    x = torch.randn(batch_size, in_features, dtype=compute_dtype, device=device) / 10.
    y_ref = gemlite_linear.forward_manual(x, matmul_type=matmul_type)
    y_loaded = loaded.forward_manual(x, matmul_type=matmul_type)
    diff = (y_ref - y_loaded).abs().mean().item()
    test_case.assertTrue(diff < tol, f"Inference mismatch: mean diff = {diff}, expected < {tol}")


class TestSerializationINT(unittest.TestCase):
    """Serialization tests for INT quantized layers."""

    def test_A16W4(self):
        in_features, out_features = 4096, 2048
        W_nbits, group_size = 4, 128

        W_q = torch.randint(0, 2**W_nbits - 1, (out_features, in_features), device=device).to(torch.uint8)
        gs = W_q.numel() // group_size
        scales = torch.ones((gs, 1), device=device, dtype=compute_dtype) * 0.001
        zeros  = torch.full((gs, 1), (2**W_nbits - 1) // 2, device=device, dtype=compute_dtype)

        gemlite_linear = GemLiteLinearTriton(W_nbits,
                        group_size=group_size,
                        in_features=in_features,
                        out_features=out_features,
                        input_dtype=gemlite_dtype,
                        output_dtype=gemlite_dtype)
        gemlite_linear.pack(W_q, scales, zeros, None)

        _check_serialization(self, gemlite_linear)

    @unittest.skipIf(not is_fp8_supported(), "Skipping test: GPU does not support FP8")
    def test_A8W8(self):
        in_features, out_features = 4096, 2048
        fp8_dtype = torch.float8_e4m3fn

        W = torch.randn((out_features, in_features), dtype=compute_dtype, device=device) / 10.
        _scales = torch.rand((1, out_features), dtype=compute_dtype, device=device) * 1e-4

        gemlite_linear = GemLiteLinearTriton(W_nbits=8,
                        group_size=in_features,
                        in_features=in_features,
                        out_features=out_features,
                        input_dtype=TORCH_TO_DTYPE[fp8_dtype],
                        output_dtype=gemlite_dtype,
                        scaled_activations=True)
        gemlite_linear.pack(W.to(fp8_dtype), scales=_scales, zeros=None, bias=None)

        _check_serialization(self, gemlite_linear)


class TestSerializationMX(unittest.TestCase):
    """Serialization tests for MXFP/NVFP quantized layers."""

    def setUp(self):
        self.in_features, self.out_features = 4224, 2048
        torch.manual_seed(42)
        self.linear_layer = torch.nn.Linear(
            self.in_features, self.out_features, dtype=compute_dtype, device=device, bias=False
        )
        self.linear_layer.weight.data /= 10.
        self.linear_layer.weight.requires_grad = False

    def _quantize(self, processor_fn):
        model = torch.nn.Sequential(
            torch.nn.Linear(self.in_features, self.out_features, dtype=compute_dtype, device=device, bias=False)
        )
        model.requires_grad_(False)
        model[0].weight.data = self.linear_layer.weight.data.clone()
        processor = processor_fn(dtype=compute_dtype)
        patch_model(model, device=device, processor=processor)
        return model[0]

    def test_A4W4_MXFP(self):
        gemlite_linear = self._quantize(A4W4_MXFP_dynamic)
        _check_serialization(self, gemlite_linear, matmul_type='GEMM')
        _check_serialization(self, gemlite_linear, matmul_type='GEMM_SPLITK', batch_size=2)

    def test_A4W4_NVFP(self):
        gemlite_linear = self._quantize(A4W4_NVFP_dynamic)
        _check_serialization(self, gemlite_linear, matmul_type='GEMM')
        _check_serialization(self, gemlite_linear, matmul_type='GEMM_SPLITK', batch_size=2)

    def test_calibrated_nvfp4_alpha(self):
        n, k = 128, 256
        # These FP32 scales distinguish the two orders of operations.
        input_scale = torch.tensor(0.1, device=device)
        weight_scale = torch.tensor(5.0, device=device)
        helper = A4W4_NVFP_dynamic(device=device, dtype=compute_dtype)
        weight = torch.full((n, k // 2), 0x22, device=device, dtype=torch.uint8)
        scales = torch.ones((n, k // 16), device=device).to(torch.float8_e4m3fn)
        for invalid in (None, 0.0, -1.0, float("nan"), float("inf"), torch.ones(2)):
            with self.assertRaisesRegex(ValueError, "meta_scale"):
                helper.from_packed_weights(weight, scales=scales, meta_scale=invalid)
        layer = helper.from_packed_weights(weight, scales=scales, meta_scale=weight_scale, input_scale=input_scale)
        multiplier = (1.0 / input_scale).reshape(1)
        expected = weight_scale.reciprocal() * multiplier.reciprocal()
        self.assertFalse(torch.equal(expected, 1.0 / (weight_scale * multiplier)))
        self.assertTrue(torch.equal(layer.input_meta_scale, multiplier))
        self.assertTrue(torch.equal(layer.alpha, expected))
        self.assertIn("input_meta_scale", layer.state_dict())
        self.assertNotIn("alpha", layer.state_dict())

        _check_serialization(self, layer, matmul_type="GEMM")
        loaded = torch.nn.Sequential(GemLiteLinearTriton())
        loaded.load_state_dict(torch.nn.Sequential(layer).state_dict(), strict=True)
        self.assertTrue(torch.equal(loaded[0].alpha, expected))
        x = torch.ones((2, k), dtype=compute_dtype, device=device)
        self.assertTrue(torch.equal(layer(x), loaded(x)))

        layer.meta_scale.mul_(2)
        self.assertTrue(torch.equal(layer.get_tensor_args()[-1], expected / 2))
        layer.input_meta_scale.mul_(2)
        self.assertTrue(torch.equal(layer.get_tensor_args()[-1], expected / 4))

        # A legacy checkpoint has no calibration. Loading it into an existing
        # layer must clear both the quantizer multiplier and the derived alpha.
        legacy = layer.state_dict()
        legacy.pop("input_meta_scale")
        missing = legacy.copy()
        missing.pop("meta_scale")
        with self.assertRaisesRegex(ValueError, "meta_scale"):
            GemLiteLinearTriton().load_state_dict(missing)
        loaded[0].load_state_dict(legacy)
        self.assertIsNone(loaded[0].input_meta_scale)
        self.assertIsNone(loaded[0].alpha)
        self.assertEqual(len(loaded[0].get_tensor_args()), 4)


class TestReSerializer(unittest.TestCase):
    """Test that loaded models can be re-saved and produce correct results."""

    def test_resave_INT(self):
        """Save -> load -> save -> load -> compare inference."""
        in_features, out_features = 4096, 2048
        W_nbits, group_size = 4, 128
        W_q = torch.randint(0, 2**W_nbits - 1, (out_features, in_features), device=device).to(torch.uint8)
        gs = W_q.numel() // group_size
        scales = torch.ones((gs, 1), device=device, dtype=compute_dtype) * 0.001
        zeros  = torch.full((gs, 1), (2**W_nbits - 1) // 2, device=device, dtype=compute_dtype)

        orig = GemLiteLinearTriton(W_nbits,
                        group_size=group_size,
                        in_features=in_features,
                        out_features=out_features,
                        input_dtype=gemlite_dtype,
                        output_dtype=gemlite_dtype)
        orig.pack(W_q, scales, zeros, None)

        # First save/load
        torch.save(orig.state_dict(), dummy_file)
        loaded1 = GemLiteLinearTriton()
        loaded1.load_state_dict(torch.load(dummy_file))

        # Verify Parameters are registered
        params = list(loaded1.parameters())
        self.assertGreater(len(params), 0, "No parameters after load_state_dict")

        # Re-save/load
        torch.save(loaded1.state_dict(), dummy_file)
        sd2 = torch.load(dummy_file)
        self.assertIn("W_q", sd2, "W_q missing from re-saved state_dict")
        self.assertIn("scales", sd2, "scales missing from re-saved state_dict")

        loaded2 = GemLiteLinearTriton()
        loaded2.load_state_dict(sd2)

        # Compare inference
        x = torch.randn(32, in_features, dtype=compute_dtype, device=device) / 10.
        y_orig = orig.forward_manual(x, matmul_type='GEMM')
        y_loaded2 = loaded2.forward_manual(x, matmul_type='GEMM')
        diff = (y_orig - y_loaded2).abs().mean().item()
        self.assertTrue(diff < 1e-7, f"Re-serialized inference mismatch: {diff}")


class TestMXScales2Dto5D(unittest.TestCase):
    """Test that 2D MX scales (old/no-TMA checkpoints) are correctly converted to 5D on load."""

    def setUp(self):
        self.in_features, self.out_features = 4224, 2048
        torch.manual_seed(42)
        self.linear_layer = torch.nn.Linear(
            self.in_features, self.out_features, dtype=compute_dtype, device=device, bias=False
        )
        self.linear_layer.weight.data /= 10.
        self.linear_layer.weight.requires_grad = False

    def test_2d_to_5d_MXFP(self):
        import gemlite.core as gc

        # Pack with TMA (produces 5D scales)
        model_tma = torch.nn.Sequential(
            torch.nn.Linear(self.in_features, self.out_features, dtype=compute_dtype, device=device, bias=False)
        )
        model_tma.requires_grad_(False)
        model_tma[0].weight.data = self.linear_layer.weight.data.clone()
        processor = A4W4_MXFP_dynamic(dtype=compute_dtype)
        old_tma = gc.GEMLITE_USE_TMA
        gc.GEMLITE_USE_TMA = True
        patch_model(model_tma, device=device, processor=processor)
        ref = model_tma[0]

        # Pack without TMA (produces 2D scales)
        model_notma = torch.nn.Sequential(
            torch.nn.Linear(self.in_features, self.out_features, dtype=compute_dtype, device=device, bias=False)
        )
        model_notma.requires_grad_(False)
        model_notma[0].weight.data = self.linear_layer.weight.data.clone()
        gc.GEMLITE_USE_TMA = False
        processor2 = A4W4_MXFP_dynamic(dtype=compute_dtype)
        patch_model(model_notma, device=device, processor=processor2)
        notma = model_notma[0]

        # Save 2D checkpoint
        torch.save(notma.state_dict(), dummy_file)

        # Load with TMA enabled (should convert 2D -> 5D correctly)
        gc.GEMLITE_USE_TMA = True
        loaded = GemLiteLinearTriton()
        loaded.load_state_dict(torch.load(dummy_file))

        # Scales should match the TMA-packed reference
        ref_scales = ref.scales.data
        loaded_scales = loaded.scales.data
        self.assertEqual(ref_scales.shape, loaded_scales.shape,
                         f"Shape mismatch: ref={ref_scales.shape} loaded={loaded_scales.shape}")
        diff = (ref_scales.float() - loaded_scales.float()).abs().mean().item()
        self.assertEqual(diff, 0.0, f"Scales differ after 2D->5D conversion: {diff}")

        # Inference should match
        x = torch.randn(32, self.in_features, dtype=compute_dtype, device=device) / 10.
        y_ref = ref.forward_manual(x, matmul_type='GEMM')
        y_loaded = loaded.forward_manual(x, matmul_type='GEMM')
        inf_diff = (y_ref - y_loaded).abs().mean().item()
        self.assertTrue(inf_diff < 1e-7, f"Inference mismatch: {inf_diff}")

        gc.GEMLITE_USE_TMA = old_tma


class TestFreshStateDictSchema(unittest.TestCase):
    """Fresh modules should advertise the serialized GemLite checkpoint schema
    so generic PyTorch loaders (HF Diffusers etc.) can match keys before
    dispatching load logic. See issue #68."""

    def test_fresh_module_exposes_quantized_weight_keys(self):
        layer = GemLiteLinearTriton()
        keys = set(layer.state_dict().keys())
        expected = {"W_q", "scales", "zeros", "metadata", "orig_shape", "meta_scale"}
        self.assertTrue(
            expected.issubset(keys),
            f"Fresh state_dict() missing keys: {expected - keys}",
        )
        # bias absent on fresh module (nn.Linear-style: registered only when populated)
        self.assertNotIn("bias", keys)

    def test_fresh_module_placeholder_shapes(self):
        layer = GemLiteLinearTriton()
        sd = layer.state_dict()
        self.assertEqual(sd["W_q"].numel(),        0)
        self.assertEqual(sd["scales"].numel(),     0)
        self.assertEqual(sd["zeros"].numel(),      0)
        self.assertEqual(sd["metadata"].numel(),   0)
        self.assertEqual(sd["orig_shape"].numel(), 0)
        # meta_scale is a 0-D scalar
        self.assertEqual(sd["meta_scale"].dim(),   0)


class TestNnSequentialRoundTrip(unittest.TestCase):
    """The actual HF-style loader path: a parent nn.Module owns the GemLite
    layer and calls load_state_dict() on the parent. PyTorch then dispatches
    _load_from_state_dict() to each submodule. The pre-existing direct-load
    tests do NOT exercise this path (they call
    GemLiteLinearTriton.load_state_dict() at the top level), and this is
    the path issue #68 cares about."""

    def _make_INT_layer(self):
        in_features, out_features = 4096, 2048
        W_nbits, group_size = 4, 128

        W_q = torch.randint(0, 2**W_nbits - 1, (out_features, in_features), device=device).to(torch.uint8)
        gs = W_q.numel() // group_size
        scales = torch.ones((gs, 1), device=device, dtype=compute_dtype) * 0.001
        zeros  = torch.full((gs, 1), (2**W_nbits - 1) // 2, device=device, dtype=compute_dtype)

        layer = GemLiteLinearTriton(W_nbits,
                        group_size=group_size,
                        in_features=in_features,
                        out_features=out_features,
                        input_dtype=gemlite_dtype,
                        output_dtype=gemlite_dtype)
        layer.pack(W_q, scales, zeros, None)
        return layer, in_features

    def test_sequential_save_load_INT(self):
        layer, in_features = self._make_INT_layer()
        ref = torch.nn.Sequential(layer).to(device)

        torch.save(ref.state_dict(), dummy_file)

        loaded = torch.nn.Sequential(GemLiteLinearTriton()).to(device)
        # Standard PyTorch flow: load_state_dict on the parent module.
        # This goes through _load_from_state_dict(prefix='0.') for our layer,
        # NOT GemLiteLinearTriton.load_state_dict at the top level.
        missing, unexpected = loaded.load_state_dict(torch.load(dummy_file), strict=False)
        self.assertEqual(missing,    [], f"missing keys: {missing}")
        self.assertEqual(unexpected, [], f"unexpected keys: {unexpected}")

        x = torch.randn(32, in_features, dtype=compute_dtype, device=device) / 10.
        y_ref = ref[0].forward_manual(x, matmul_type='GEMM')
        y_loaded = loaded[0].forward_manual(x, matmul_type='GEMM')
        diff = (y_ref - y_loaded).abs().mean().item()
        self.assertTrue(diff < 1e-7, f"Sequential round-trip inference mismatch: {diff}")

    def test_sequential_strict_load_INT(self):
        """strict=True must succeed: confirms _load_from_state_dict consumed
        every GemLite key cleanly (no stragglers, no missing)."""
        layer, _ = self._make_INT_layer()
        ref = torch.nn.Sequential(layer).to(device)
        torch.save(ref.state_dict(), dummy_file)

        loaded = torch.nn.Sequential(GemLiteLinearTriton()).to(device)
        loaded.load_state_dict(torch.load(dummy_file), strict=True)


class TestPackingBitwidthDtypes(unittest.TestCase):
    """W_q dtype depends on packing_bitwidth: uint8 (pb=8), int16 (pb=16),
    int32 (pb=32). Round-trip must preserve dtype across all three."""

    def test_packing_bitwidth_matrix(self):
        in_features, out_features = 2048, 1024
        W_nbits, group_size = 4, 128

        W_q_raw = torch.randint(0, 2**W_nbits - 1, (out_features, in_features), device=device).to(torch.uint8)
        gs = W_q_raw.numel() // group_size

        for pb, expected_dtype in ((8, torch.uint8), (16, torch.int16), (32, torch.int32)):
            with self.subTest(packing_bitwidth=pb):
                scales = torch.ones((gs, 1), device=device, dtype=compute_dtype) * 0.001
                zeros  = torch.full((gs, 1), (2**W_nbits - 1) // 2, device=device, dtype=compute_dtype)

                layer = GemLiteLinearTriton(W_nbits,
                                group_size=group_size,
                                in_features=in_features,
                                out_features=out_features,
                                input_dtype=gemlite_dtype,
                                output_dtype=gemlite_dtype)
                layer.pack(W_q_raw.clone(), scales, zeros, None, packing_bitwidth=pb)
                self.assertEqual(layer.W_q.dtype, expected_dtype,
                                 f"pb={pb}: expected W_q dtype {expected_dtype}, got {layer.W_q.dtype}")

                _check_serialization(self, layer)


class TestBiasRoundTrip(unittest.TestCase):
    """Bias must survive a save/load round-trip on both code paths."""

    def _make_layer_with_bias(self):
        in_features, out_features = 2048, 1024
        W_nbits, group_size = 4, 128
        W_q = torch.randint(0, 2**W_nbits - 1, (out_features, in_features), device=device).to(torch.uint8)
        gs = W_q.numel() // group_size
        scales = torch.ones((gs, 1), device=device, dtype=compute_dtype) * 0.001
        zeros  = torch.full((gs, 1), (2**W_nbits - 1) // 2, device=device, dtype=compute_dtype)
        bias = torch.randn(out_features, dtype=compute_dtype, device=device) * 0.01

        layer = GemLiteLinearTriton(W_nbits,
                        group_size=group_size,
                        in_features=in_features,
                        out_features=out_features,
                        input_dtype=gemlite_dtype,
                        output_dtype=gemlite_dtype)
        layer.pack(W_q, scales, zeros, bias)
        return layer, in_features

    def test_bias_in_state_dict(self):
        layer, _ = self._make_layer_with_bias()
        sd = layer.state_dict()
        self.assertIn("bias", sd)

    def test_bias_direct_round_trip(self):
        layer, _ = self._make_layer_with_bias()
        _check_serialization(self, layer)

    def test_bias_sequential_round_trip(self):
        layer, in_features = self._make_layer_with_bias()
        ref = torch.nn.Sequential(layer).to(device)
        torch.save(ref.state_dict(), dummy_file)

        loaded = torch.nn.Sequential(GemLiteLinearTriton()).to(device)
        loaded.load_state_dict(torch.load(dummy_file), strict=True)

        self.assertIsNotNone(loaded[0].bias)
        self.assertTrue(torch.equal(ref[0].bias, loaded[0].bias))

        x = torch.randn(32, in_features, dtype=compute_dtype, device=device) / 10.
        diff = (ref[0].forward_manual(x, matmul_type='GEMM')
                - loaded[0].forward_manual(x, matmul_type='GEMM')).abs().mean().item()
        self.assertTrue(diff < 1e-7, f"Sequential bias round-trip inference mismatch: {diff}")


class TestAssignTrueLoad(unittest.TestCase):
    """HF Diffusers' meta-device path uses load_state_dict(..., assign=True),
    which tells PyTorch to swap tensor objects rather than copy_ into them.
    Our _load_from_state_dict already swaps objects via _promote_to_parameter,
    so this should work identically to the default path."""

    def _make_INT_layer(self):
        in_features, out_features = 2048, 1024
        W_nbits, group_size = 4, 128
        W_q = torch.randint(0, 2**W_nbits - 1, (out_features, in_features), device=device).to(torch.uint8)
        gs = W_q.numel() // group_size
        scales = torch.ones((gs, 1), device=device, dtype=compute_dtype) * 0.001
        zeros  = torch.full((gs, 1), (2**W_nbits - 1) // 2, device=device, dtype=compute_dtype)
        layer = GemLiteLinearTriton(W_nbits,
                        group_size=group_size,
                        in_features=in_features,
                        out_features=out_features,
                        input_dtype=gemlite_dtype,
                        output_dtype=gemlite_dtype)
        layer.pack(W_q, scales, zeros, None)
        return layer, in_features

    def test_assign_true_sequential(self):
        layer, in_features = self._make_INT_layer()
        ref = torch.nn.Sequential(layer).to(device)
        torch.save(ref.state_dict(), dummy_file)

        loaded = torch.nn.Sequential(GemLiteLinearTriton()).to(device)
        loaded.load_state_dict(torch.load(dummy_file), strict=True, assign=True)

        x = torch.randn(32, in_features, dtype=compute_dtype, device=device) / 10.
        diff = (ref[0].forward_manual(x, matmul_type='GEMM')
                - loaded[0].forward_manual(x, matmul_type='GEMM')).abs().mean().item()
        self.assertTrue(diff < 1e-7, f"assign=True Sequential inference mismatch: {diff}")


class TestNnSequentialRoundTripMX(unittest.TestCase):
    """Sequential round-trip for the MXFP/NVFP helper-quantized layers.
    Helpers post-mutate state after pack() (e.g. A4W4_NVFP_dynamic sets
    meta_scale as a Parameter; channel_scale_mode=4). The first save must
    capture those post-pack mutations via _save_to_state_dict's metadata
    rebuild, and the Sequential load must reproduce them faithfully."""

    def setUp(self):
        self.in_features, self.out_features = 4224, 2048
        torch.manual_seed(42)
        self.linear_layer = torch.nn.Linear(
            self.in_features, self.out_features, dtype=compute_dtype, device=device, bias=False
        )
        self.linear_layer.weight.data /= 10.
        self.linear_layer.weight.requires_grad = False

    def _quantize(self, processor_fn):
        model = torch.nn.Sequential(
            torch.nn.Linear(self.in_features, self.out_features, dtype=compute_dtype, device=device, bias=False)
        )
        model.requires_grad_(False)
        model[0].weight.data = self.linear_layer.weight.data.clone()
        patch_model(model, device=device, processor=processor_fn(dtype=compute_dtype))
        return model

    def _run_sequential_round_trip(self, processor_fn, matmul_type='GEMM', batch_size=32, tol=1e-7):
        ref = self._quantize(processor_fn)
        torch.save(ref.state_dict(), dummy_file)

        loaded = torch.nn.Sequential(GemLiteLinearTriton()).to(device)
        loaded.load_state_dict(torch.load(dummy_file), strict=True)

        # post-pack helpers may set meta_scale; verify it survived
        self.assertEqual(ref[0].meta_scale.dtype, loaded[0].meta_scale.dtype)
        self.assertTrue(torch.equal(ref[0].meta_scale, loaded[0].meta_scale),
                        f"meta_scale mismatch ref={ref[0].meta_scale} loaded={loaded[0].meta_scale}")

        x = torch.randn(batch_size, self.in_features, dtype=compute_dtype, device=device) / 10.
        y_ref = ref[0].forward_manual(x, matmul_type=matmul_type)
        y_loaded = loaded[0].forward_manual(x, matmul_type=matmul_type)
        diff = (y_ref - y_loaded).abs().mean().item()
        self.assertTrue(diff < tol, f"Sequential MX round-trip mismatch ({matmul_type}): diff={diff}")

    def test_A4W4_MXFP_sequential(self):
        self._run_sequential_round_trip(A4W4_MXFP_dynamic, matmul_type='GEMM')
        self._run_sequential_round_trip(A4W4_MXFP_dynamic, matmul_type='GEMM_SPLITK', batch_size=2)

    def test_A4W4_NVFP_sequential(self):
        self._run_sequential_round_trip(A4W4_NVFP_dynamic, matmul_type='GEMM')
        self._run_sequential_round_trip(A4W4_NVFP_dynamic, matmul_type='GEMM_SPLITK', batch_size=2)


if __name__ == '__main__':
    unittest.main()
