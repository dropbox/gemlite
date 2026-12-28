# SPDX-License-Identifier: Apache-2.0
"""Numerical checks through GemLite's native CUDA driver bindings."""
import unittest
from unittest.mock import patch

import torch

from gemlite import core, ptx


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
                     "Requires an SM120 GPU")
class TestPTX(unittest.TestCase):
    def check_launch(self, plan, a, sa, b, sb, alpha, expected):
        # Warm up outside capture. All paths must compute the same product.
        self.assertTrue(torch.equal(plan(a, b, sa, sb, alpha), expected))
        self.assertTrue(torch.equal(plan.bind_weights(b, sb)(a, sa, alpha), expected))
        call = plan.bind(a, b, sa, sb, alpha)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = call()
        for _ in range(2):
            out.zero_()
            graph.replay()
            self.assertTrue(torch.equal(out, expected))

    def test_nvfp4(self):
        m, k, n = 129, 512, 256
        manifest = ptx.manifest_path(ptx.NVFP4.bundle)
        plan = ptx.load(manifest, m, n, k)
        # E2M1 codes 2 and 10 encode +1 and -1. Each activation group peaks at 6.
        signs = torch.randint(2, (n, k), dtype=torch.uint8, device="cuda")
        codes = 2 + 8 * signs
        w = codes[:, ::2] | (codes[:, 1::2] << 4)
        scale = torch.randint(1, 4, (k // 16, n), device="cuda").float()
        b, sb = ptx.prepare_weights(plan, w.T, scale.to(torch.float8_e4m3fn).T)
        x = (torch.randint(2, (m, k), device="cuda").float() * 2 - 1) * 6
        a, sa, _ = plan.quantize(x.bfloat16(), torch.ones(1, device="cuda"))
        alpha = torch.full((1,), 0.5, device="cuda")
        weight = (1 - 2 * signs.float()) * scale.T.repeat_interleave(16, 1)
        expected = ((x @ weight.T) * alpha).bfloat16()
        self.check_launch(plan, a, sa, b, sb, alpha, expected)
        for kernel in ("gemm_64x64x256", "gemm_64x128x256",
                       "gemm_streamk_128x128x128", "gemm_streamk_128x256x128"):
            tiled = ptx.load(manifest.with_name(kernel + ".ptx"), m, n, k)
            self.check_launch(tiled, a, sa, b, sb, alpha, expected)

        # Just over one wave, two CTAs can share a tile. Replay reuses their counters.
        sms = torch.cuda.get_device_properties(x.device).multi_processor_count
        rows = torch.arange((sms // 2 + 1) * 128 - 1, device=x.device) % m
        stream = ptx.load(manifest.with_name("gemm_streamk_128x128x128.ptx"), rows.numel(), n, k)
        wide = ptx.load(manifest, rows.numel(), n, k)
        qa, qs, _ = wide.quantize(x[rows].bfloat16(), torch.ones(1, device=x.device))
        self.check_launch(stream, qa, qs, b, sb, alpha, expected[rows])

        # RMSNorm of a constant row rounds to one in BF16. Check the native
        # FP4 encodings and the permuted MX scale rows against standalone packing.
        for fmt, rule in (("nvfp4", ptx.NVFP4), ("mxfp4", ptx.MXFP4), ("mxfp8", ptx.MXFP8)):
            path = ptx.manifest_path(rule.bundle)
            width = 6656
            gamma = torch.zeros(width, dtype=torch.bfloat16, device="cuda")
            meta = torch.ones(1, device="cuda") if fmt == "nvfp4" else None
            for rows in (1, 4, 129):
                value = torch.full((rows, width), 3, dtype=gamma.dtype, device=gamma.device)
                residual = torch.ones_like(value)
                q, scales, _ = ptx.rmsnorm_quantize(value, gamma, format=fmt, residual=residual,
                                                    input_scale=meta, unit_offset=True, inplace=True)
                ref, ref_scales, _ = ptx.load(path, rows, n, width).quantize(torch.ones_like(value), meta)
                self.assertTrue(torch.all(residual == 4))
                self.assertTrue(torch.equal(q.view(torch.uint8), ref.view(torch.uint8)))
                self.assertTrue(torch.equal(scales.view(torch.uint8), ref_scales[:scales.size(0)].view(torch.uint8)))
        # The dynamic quantizer must round the two FP32 reciprocals separately.
        w_scale = torch.tensor([3.0], device="cuda")
        _, _, a_scale = plan.quantize(x.bfloat16())
        _, _, fused = plan.quantize_for_gemm(x.bfloat16(), w_scale)
        self.assertTrue(torch.equal(fused, w_scale.reciprocal() * a_scale.reciprocal()))
        self.assertFalse(torch.equal(fused, 1.0 / (w_scale * a_scale)))

    def test_dense_forward(self):
        from gemlite.helper import A4W4_NVFP_dynamic
        from gemlite.ptx import linear

        scales = [torch.ones(1, device="cuda")] * torch.cuda.device_count()
        with patch.object(core, "_PTX_SOURCE", ptx.configure_sources()), \
             patch.object(core, "_ptx_linear", linear), \
             patch.object(core, "GEMLITE_FAST_NVFP4", True), \
             patch.object(core, "GEMLITE_NVFP4_META_SCALES", scales):
            layer = A4W4_NVFP_dynamic(device="cuda", dtype=torch.bfloat16).from_packed_weights(
                torch.full((128, 128), 0x22, device="cuda", dtype=torch.uint8),
                scales=torch.ones((128, 16), device="cuda").to(torch.float8_e4m3fn),
                meta_scale=torch.tensor(2.0, device="cuda"))
            x = torch.full((2, 256), 6.0, device="cuda", dtype=torch.float16)
            expected = torch.full((2, 128), 768.0, device="cuda", dtype=torch.bfloat16)
            self.assertTrue(torch.equal(layer(x), expected))
            layer.meta_scale.mul_(2)
            expected.mul_(0.5)
            self.assertTrue(torch.equal(layer(x), expected))
            compiled = torch.compile(layer, backend="eager", fullgraph=True)
            self.assertTrue(torch.equal(compiled(x), expected))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = layer(x)
            x.neg_()
            graph.replay()
            self.assertTrue(torch.equal(out, -expected))
            layer.to("cpu").to("cuda")
            self.assertTrue(torch.equal(layer(x), -expected))
            layer.W_q = torch.nn.Parameter(torch.zeros_like(layer.W_q), requires_grad=False)
            self.assertTrue(torch.equal(layer(x), torch.zeros_like(expected)))

    def test_mxfp8(self):
        m, k, n = 13, 736, 192
        manifest = ptx.manifest_path(ptx.MXFP8.bundle)
        plan = ptx.load(manifest, m, n, k)
        w = torch.randint(-4, 5, (n, k), device="cuda").to(torch.float8_e4m3fn)
        scale = torch.randint(125, 130, (n, k // 32), dtype=torch.uint8, device="cuda")
        b, sb = ptx.prepare_weights(plan, w, scale)
        # Exercise the K32 tail with a 16-byte aligned weight view.
        b = b.new_empty(b.numel() + 16)[16:].copy_(b)
        x = torch.randint(-4, 5, (m, k), device="cuda").float()
        a, sa, _ = plan.quantize(x.bfloat16())
        weight = w.float() * (scale.float() - 127).exp2().repeat_interleave(32, 1)
        self.check_launch(plan, a, sa, b, sb, None, (x @ weight.T).bfloat16())
        # A compact K32 panel exercises both exceptional E8M0 encodings in GEMV.
        gemv = ptx.load(manifest.with_name("gemv_1x16x64_v2.ptx"), 1, n, 32)
        ones = torch.ones((n, 32), dtype=torch.float8_e4m3fn, device="cuda")
        sw = torch.zeros((n, 1), dtype=torch.uint8, device="cuda")
        sw[1] = 255
        packed, sb = ptx.prepare_weights(gemv, ones, sw)
        sa = torch.full((1, 128), 133, dtype=torch.uint8, device="cuda")
        y = gemv(ones[:1], packed, sa, sb)
        self.assertEqual(y[0, 0].item(), 2.0 ** -116)
        self.assertTrue(torch.isnan(y[0, 1]))
        # Sliced FP16 input, including a NaN in the first group.
        sliced = torch.zeros(m * k + 1, device="cuda", dtype=torch.float16)[1:].view(m, k)
        sliced[0, 0] = float("nan")
        _, scales, _ = plan.quantize(sliced, pre_activation="relu2")
        self.assertEqual(scales[0, 0].item(), 255)

    def test_mxfp4(self):
        # A partial group and a compact final panel. Every 32 values change scale.
        m, k, n = 13, 704, 192
        plan = ptx.load(ptx.manifest_path(ptx.MXFP4.bundle), m, n, k)
        signs = torch.randint(2, (n, k), dtype=torch.uint8, device="cuda")
        codes = 2 + 8 * signs
        scale = torch.randint(125, 130, (n, k // 32), dtype=torch.uint8, device="cuda")
        b, sb = ptx.prepare_weights(plan, codes[:, ::2] | (codes[:, 1::2] << 4), scale)
        x = torch.randint(5, (m, k // 32), device="cuda").float().exp2().repeat_interleave(32, 1)
        # Eight-element stride alignment alone cannot guarantee a vector load.
        x = x[:, :-8].contiguous()
        sliced = torch.empty(x.numel() + 1, dtype=torch.bfloat16, device="cuda")[1:].view_as(x)
        a, sa, _ = plan.quantize(sliced.copy_(x))
        weight = (1 - 2 * signs.float()) * (scale.float() - 127).exp2().repeat_interleave(32, 1)
        self.check_launch(plan, a, sa, b, sb, None, (x @ weight[:, :-8].T).bfloat16())
        sliced[0, 0] = float("nan")
        _, scales, _ = plan.quantize(sliced, pre_activation="relu2")
        self.assertEqual(scales[0, 0].item(), 255)

    def test_fp8_channel_and_block(self):
        m, k, n = 13, 384, 192
        w = torch.randint(-3, 4, (n, k), device="cuda").to(torch.float8_e4m3fn)
        # Two complete K blocks and a logical tail. The final N block has 64 rows.
        x = torch.full((m, k - 7), 448.0, device="cuda", dtype=torch.bfloat16)
        x[:, 128:256] = 224
        x[0] = 0
        padded = torch.nn.functional.pad(x.float(), (0, 7))
        # Adjacent row views may overlap even when the base pointers differ.
        rows = padded.bfloat16()
        with self.assertRaisesRegex(RuntimeError, "overlap"):
            ptx.rmsnorm_quantize(rows[:-1], torch.ones_like(rows[0]), residual=rows[1:], inplace=True)

        for rule, block in ((ptx.FP8_CHANNEL, False), (ptx.FP8_BLOCK, True)):
            manifest = ptx.manifest_path(rule.bundle)
            plan = ptx.load(manifest, m, n, k)
            # Both weight conventions give a multiplier of two.
            row = torch.full((m, k), 3., device="cuda", dtype=torch.bfloat16)
            gamma = torch.full_like(row[0], 1. if block else 2.)
            q, s, residual = ptx.rmsnorm_quantize(
                row, gamma, format="fp8_block" if block else "fp8_channel",
                unit_offset=block, residual=torch.ones_like(row))
            self.assertTrue(torch.all(residual == 4))
            self.assertTrue(torch.all(q.float() == 448))
            torch.testing.assert_close(s, torch.full_like(s, 2 / 448))

            if not block:
                # An FP32 peak and BF16-rounded numerator put column 1 below the E4M3 midpoint.
                row.fill_(1)
                row[0].zero_()
                gamma.fill_(1 / 256)
                gamma[0] = 243 / 512
                q, s = ptx.rmsnorm_quantize(row, gamma, 1e-5, format="fp8_channel", unit_offset=True)
                peak = (1 + 243 / 512) / (1 + 1e-5) ** 0.5
                torch.testing.assert_close(s[1:], torch.full_like(s[1:], peak / 448), rtol=2e-6, atol=0)
                self.assertEqual(s[0].item(), torch.tensor(1 / (448 * 512)).item())
                self.assertTrue(torch.all(q.float()[1:, 1] == 288))
            sw = torch.arange(1, 7 if block else n + 1, device="cuda").float().view(-1, 3 if block else 1)
            b, sb = ptx.prepare_weights(plan, w, sw)
            a, sa, _ = plan.quantize(x)
            scale = sw.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1) if block else sw
            expected = (padded @ (w.float() * scale).T).bfloat16()
            self.check_launch(plan, a, sa, b, sb, None, expected)
            if block:
                # vLLM uses different minimum scales for plain and fused quantization.
                self.assertTrue(torch.equal(sa[0], torch.full_like(sa[0], 1e-10 / 448)))
                # This peak distinguishes division from a rounded reciprocal multiply.
                peak = 3.296875
                _, scales, _ = plan.quantize(torch.full_like(x, peak))
                self.assertTrue(torch.equal(scales, torch.full_like(scales, peak / 448)))
                # The fused gate product stays in FP32 up to quantization.
                gate = torch.ones((m, 2 * k), dtype=x.dtype, device=x.device)
                _, scales, _ = plan.quantize(gate, None, "silu_and_mul")
                expected_scale = torch.sigmoid(torch.ones_like(scales)) / 448
                torch.testing.assert_close(scales, expected_scale, rtol=1e-6, atol=0)
                _, scales, _ = plan.quantize(gate.zero_(), None, "silu_and_mul")
                self.assertTrue(torch.equal(scales, torch.full_like(scales, 1 / (448 * 512))))
                tiled = ptx.load(manifest.with_name("gemm_128x128x128_v4.ptx"), m, n, k)
                self.check_launch(tiled, a, sa, b, sb, None, expected)
            stream = ptx.load(manifest.with_name("gemm_streamk_128x128x128.ptx"), m, n, k)
            self.check_launch(stream, a, sa, b, sb, None, expected)

            # One slab holds padded A, scales and the Stream-K partials.
            size = stream.lib.glptx_dense_scratch_bytes(stream.handle)
            scratch = x.new_empty(size, dtype=torch.uint8)
            out = torch.empty_like(expected)
            args = (stream.handle, plan._dispatch.quant_handle(), x.size(1), 0,
                    x.data_ptr(), b.data_ptr(), sb.data_ptr(), 0, 0, 0, out.data_ptr(), scratch.data_ptr())
            submit = stream.lib.glptx_dense_forward
            cuda_stream = torch.cuda.current_stream().cuda_stream
            self.assertNotEqual(submit(*args, size - 1, cuda_stream), 0)
            self.assertEqual(submit(*args, size, cuda_stream), 0)
            self.assertTrue(torch.equal(out, expected))

            # Place a dot product of three on either side of a BF16 midpoint.
            # Reassociating the FP32 scales changes the last output bit.
            ordered = ptx.load(manifest, m, n, k, ordered=True)
            x3 = torch.zeros((m, k), device="cuda")
            x3[:, :3] = 1
            a3 = x3.to(plan.a_dtype)
            b3 = torch.ones_like(w, dtype=torch.float32).to(w.dtype)
            ax, bx = ((0.356619, 0.3623805) if block else (0.4252848, 0.5128303))
            sa3, sb3 = torch.full_like(sa, ax), torch.full_like(sb, bx)
            scale_a, scale_b = sa3[0, 0], sb3[0, 0]
            ref = 3 * (scale_a * scale_b) if block else (3 * scale_b) * scale_a
            self.check_launch(ordered, a3, sa3, b3, sb3, None, ref.bfloat16().expand(m, n))
            if block:
                # Only the first K panel contributes, isolating scale order from reduction order.
                split = ptx.load(manifest.with_name("gemm_splitk_16x32x128.ptx"), m, n, k)
                self.check_launch(split, a3, sa3, b3, sb3, None, ref.bfloat16().expand(m, n))

    def test_invalid_dimensions(self):
        with self.assertRaises(RuntimeError):
            ptx.load(ptx.manifest_path(ptx.NVFP4.bundle), 1, 64, 255)
        with self.assertRaises(RuntimeError):
            ptx.load(ptx.manifest_path(ptx.MXFP8.bundle), 1, 63, 256)

    def test_gemlite_ptxas_path(self):
        import os, shutil
        from pathlib import Path

        manifest = ptx.manifest_path(ptx.NVFP4.bundle)
        kernel = manifest.with_name("gemm_128x128x128_v2.ptx")
        prev = os.environ.get("GEMLITE_PTXAS_PATH")
        try:
            os.environ["GEMLITE_PTXAS_PATH"] = "/nonexistent/ptxas_binary"
            with self.assertRaises(RuntimeError):
                ptx.load(kernel, 128, 256, 512)

            ptxas_bin = shutil.which("ptxas")
            if ptxas_bin is None:
                cuda_home = os.environ.get("CUDA_HOME")
                if cuda_home:
                    cand = Path(cuda_home) / "bin" / "ptxas"
                    if cand.is_file():
                        ptxas_bin = str(cand)
            if ptxas_bin is None:
                self.skipTest("No ptxas binary available")

            os.environ.pop("GEMLITE_PTXAS_PATH", None)
            mplan = ptx.load(manifest, 128, 256, 512)
            plan_jit = ptx.load(kernel, 128, 256, 512)
            os.environ["GEMLITE_PTXAS_PATH"] = ptxas_bin
            plan_ext = ptx.load(kernel, 128, 256, 512)

            torch.manual_seed(0)
            x = torch.randn((128, 512), device="cuda", dtype=torch.bfloat16)
            w = torch.randint(0, 256, (256, 256), device="cuda", dtype=torch.uint8)
            sw = torch.randint(38, 75, (32, 256), device="cuda", dtype=torch.uint8).T.view(torch.float8_e4m3fn)
            alpha = torch.full((1,), 1 / 256, device="cuda")
            b, sb = ptx.prepare_weights(plan_jit, w.T, sw)
            a, sa, _ = mplan.quantize(x, alpha)
            out_jit = plan_jit(a, b, sa, sb, alpha)
            out_ext = plan_ext(a, b, sa, sb, alpha)
            torch.testing.assert_close(out_ext, out_jit, rtol=0, atol=0)
        finally:
            if prev is None:
                os.environ.pop("GEMLITE_PTXAS_PATH", None)
            else:
                os.environ["GEMLITE_PTXAS_PATH"] = prev
