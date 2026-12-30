# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
import math
import unittest
from unittest import mock

import torch

import gemlite.ptx as ptx
from gemlite.ptx.attention import (
    open_attention_for_tuning,
    ptx_attention_submit,
)


def _sm120a_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return (major, minor) == (12, 0)


def _ref_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    scale: float,
    window_size: int = -1,
    is_causal: bool = True,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> torch.Tensor:
    page_size = k_cache.shape[1]
    h_q = q.shape[1]
    h_kv = k_cache.shape[2]
    g = h_q // h_kv
    out = torch.empty_like(q)
    cu = cu_seqlens_q.tolist()
    sls = seq_lens.tolist()
    bt = block_table.tolist()

    for s_idx, kv_len in enumerate(sls):
        q_start, q_end = cu[s_idx], cu[s_idx + 1]
        q_len = q_end - q_start
        n_pages = (kv_len + page_size - 1) // page_size
        pages = bt[s_idx][:n_pages]
        k_seq = k_cache[pages].reshape(-1, h_kv, q.shape[-1])[:kv_len].float() * k_scale
        v_seq = v_cache[pages].reshape(-1, h_kv, q.shape[-1])[:kv_len].float() * v_scale
        k_seq = k_seq.repeat_interleave(g, dim=1)
        v_seq = v_seq.repeat_interleave(g, dim=1)
        q_seq = q[q_start:q_end].float()

        scores = torch.einsum("qhd,khd->hqk", q_seq, k_seq) * scale
        q_pos = torch.arange(kv_len - q_len, kv_len, device=q.device)[:, None]
        k_pos = torch.arange(kv_len, device=q.device)[None, :]
        mask = torch.ones((q_len, kv_len), dtype=torch.bool, device=q.device)
        if is_causal:
            mask &= k_pos <= q_pos
        if window_size > 0:
            mask &= k_pos >= (q_pos - window_size + 1)
        scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        o_seq = torch.einsum("hqk,khd->qhd", probs, v_seq)
        out[q_start:q_end] = o_seq.to(torch.bfloat16)
    return out


def _make_paged_kv(kv_lens, page_size, h_kv, hd, kv_dtype, *, interleaved=False):
    pages_per_seq = [(kv + page_size - 1) // page_size for kv in kv_lens]
    total_pages = sum(pages_per_seq)
    max_pages = max(pages_per_seq)
    perm = torch.randperm(total_pages, dtype=torch.int32)
    bt = torch.zeros((len(kv_lens), max_pages), dtype=torch.int32)
    offset = 0
    for i, npg in enumerate(pages_per_seq):
        bt[i, :npg] = perm[offset : offset + npg]
        offset += npg
    if interleaved:
        pool = torch.randn((total_pages, 2, page_size, h_kv, hd), device="cuda", dtype=torch.bfloat16) * 0.5
        if kv_dtype == torch.float8_e4m3fn:
            pool = pool.to(torch.float8_e4m3fn)
        k_cache = pool[:, 0]
        v_cache = pool[:, 1]
    else:
        k_cache = (torch.randn((total_pages, page_size, h_kv, hd), device="cuda", dtype=torch.bfloat16) * 0.5).to(kv_dtype)
        v_cache = (torch.randn((total_pages, page_size, h_kv, hd), device="cuda", dtype=torch.bfloat16) * 0.5).to(kv_dtype)
    return k_cache, v_cache, bt.cuda()


@unittest.skipUnless(_sm120a_available(), "Requires SM120a GPU")
class TestPtxAttention(unittest.TestCase):
    def setUp(self):
        ptx.set_autotune(None)
        torch.manual_seed(0)

    def _run_and_compare(
        self,
        *,
        hd: int,
        h_q: int,
        h_kv: int,
        q_lens: list[int],
        kv_lens: list[int],
        kv_dtype: torch.dtype,
        window_size: int = -1,
        is_causal: bool = True,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
        max_splits: int = 16,
        force_splits: int = 0,
        interleaved: bool = False,
        cuda_graph: bool = False,
    ):
        page_size = 16
        total_q = sum(q_lens)
        q = torch.randn((total_q, h_q, hd), device="cuda", dtype=torch.bfloat16) * 0.5
        k_cache, v_cache, bt = _make_paged_kv(kv_lens, page_size, h_kv, hd, kv_dtype, interleaved=interleaved)
        cu_q = torch.tensor([0] + [sum(q_lens[: i + 1]) for i in range(len(q_lens))], device="cuda", dtype=torch.int32)
        sl = torch.tensor(kv_lens, device="cuda", dtype=torch.int32)
        out = torch.empty_like(q)
        po = torch.empty((total_q, h_q, max_splits, hd), device="cuda", dtype=torch.bfloat16) if max_splits > 1 else None
        plse = torch.empty((total_q, h_q, max_splits), device="cuda", dtype=torch.float32) if max_splits > 1 else None
        scale = 1.0 / math.sqrt(hd)

        def call():
            ptx_attention_submit(
                q, k_cache, v_cache, out, cu_q, sl, bt,
                max(q_lens), max(kv_lens), scale, window_size, is_causal,
                po, plse, force_splits=force_splits, k_scale=k_scale, v_scale=v_scale,
            )

        if cuda_graph:
            stream = torch.cuda.Stream()
            torch.cuda.synchronize()
            with torch.cuda.stream(stream):
                call()
            stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                call()
            out.zero_()
            with torch.cuda.stream(stream):
                g.replay()
            stream.synchronize()
        else:
            call()
            torch.cuda.synchronize()

        ref = _ref_paged_attention(
            q, k_cache, v_cache, cu_q, sl, bt, scale, window_size, is_causal, k_scale=k_scale, v_scale=v_scale
        )
        self.assertTrue(torch.isfinite(out).all().item())
        cos = torch.nn.functional.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0).item()
        max_err = (out.float() - ref.float()).abs().max().item()
        if kv_dtype == torch.bfloat16:
            self.assertGreater(cos, 0.9995, f"BF16 cos={cos:.6f}, max_err={max_err:.4f}")
            self.assertLess(max_err, 0.05, f"BF16 max_err={max_err:.4f}")
        else:
            rel_l2 = (out.float() - ref.float()).norm().item() / max(ref.float().norm().item(), 1e-6)
            self.assertGreater(cos, 0.998, f"FP8 cos={cos:.6f}, rel_l2={rel_l2:.4f}, max_err={max_err:.4f}")
            self.assertLess(rel_l2, 0.06, f"FP8 magnitude mismatch: rel_l2={rel_l2:.4f}, cos={cos:.6f}")

    def test_all_six_bundles_prefill_decode_verify(self):
        for hd in (128, 256, 512):
            for kv_dtype in (torch.bfloat16, torch.float8_e4m3fn):
                ks = 1.0 if kv_dtype == torch.bfloat16 else 0.75
                vs = 1.0 if kv_dtype == torch.bfloat16 else 1.25
                with self.subTest(hd=hd, kv_dtype=kv_dtype, mode="prefill"):
                    self._run_and_compare(
                        hd=hd, h_q=16, h_kv=2, q_lens=[65], kv_lens=[65],
                        kv_dtype=kv_dtype, k_scale=ks, v_scale=vs, max_splits=1,
                    )
                with self.subTest(hd=hd, kv_dtype=kv_dtype, mode="decode_splitk"):
                    self._run_and_compare(
                        hd=hd, h_q=16, h_kv=2, q_lens=[1, 1], kv_lens=[512, 33],
                        kv_dtype=kv_dtype, k_scale=ks, v_scale=vs, max_splits=16, force_splits=8,
                        interleaved=True,
                    )
                with self.subTest(hd=hd, kv_dtype=kv_dtype, mode="verify_graph"):
                    self._run_and_compare(
                        hd=hd, h_q=16, h_kv=2, q_lens=[8, 2], kv_lens=[129, 17],
                        kv_dtype=kv_dtype, k_scale=ks, v_scale=vs, max_splits=8,
                        cuda_graph=True,
                    )

    def test_ragged_gqa_sliding_window_noncausal_page_boundaries(self):
        # Unusual GQA G=7 (Qwen-style) + ragged page boundaries 15/16/17/33
        self._run_and_compare(
            hd=128, h_q=28, h_kv=4, q_lens=[1, 2, 16, 33], kv_lens=[15, 16, 17, 65],
            kv_dtype=torch.bfloat16, max_splits=8,
        )
        # Sliding window + FP8 KV
        self._run_and_compare(
            hd=256, h_q=32, h_kv=4, q_lens=[33], kv_lens=[256],
            kv_dtype=torch.float8_e4m3fn, window_size=48, k_scale=0.6, v_scale=0.8, max_splits=1,
        )
        # Non-causal (drafter) + empty splits (force_splits=16 on 2 pages)
        self._run_and_compare(
            hd=128, h_q=32, h_kv=2, q_lens=[1, 1], kv_lens=[31, 16],
            kv_dtype=torch.bfloat16, is_causal=False, max_splits=16, force_splits=16,
        )

    def test_tuning_transposed_strided_q_o_and_interleaved_kv(self):
        # Regression for Finding #1: Q/O with shape [2, 4, 128] and strides [128, 256, 1]
        for mode in ("fast", "max"):
            with self.subTest(mode=mode):
                handle = open_attention_for_tuning(0, mode=mode, head_dim=128, kv_dtype="bf16")
                q_base = torch.randn((4, 2, 128), device="cuda", dtype=torch.bfloat16) * 0.5
                q_strided = q_base.transpose(0, 1)  # shape [2, 4, 128], strides [128, 256, 1]
                o_base = torch.empty((4, 2, 128), device="cuda", dtype=torch.bfloat16)
                o_strided = o_base.transpose(0, 1)
                k_cache, v_cache, bt = _make_paged_kv([32, 48], 16, 1, 128, torch.bfloat16, interleaved=True)
                cu_q = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
                sl = torch.tensor([32, 48], device="cuda", dtype=torch.int32)
                po = torch.empty((2, 4, 8, 128), device="cuda", dtype=torch.bfloat16)
                plse = torch.empty((2, 4, 8), device="cuda", dtype=torch.float32)
                scale = 1.0 / math.sqrt(128)

                # Tuning miss then cache hit on strided tensors
                ptx_attention_submit(q_strided, k_cache, v_cache, o_strided, cu_q, sl, bt, 1, 48, scale, -1, True, po, plse, handle=handle)
                o_miss = o_strided.clone()
                o_strided.zero_()
                ptx_attention_submit(q_strided, k_cache, v_cache, o_strided, cu_q, sl, bt, 1, 48, scale, -1, True, po, plse, handle=handle)
                torch.cuda.synchronize()
                ref = _ref_paged_attention(q_strided, k_cache, v_cache, cu_q, sl, bt, scale)
                for got in (o_miss, o_strided):
                    self.assertTrue(torch.isfinite(got).all().item())
                    cos = torch.nn.functional.cosine_similarity(got.float().reshape(-1), ref.float().reshape(-1), dim=0).item()
                    self.assertGreater(cos, 0.9995)

                # Disjoint interleaved Q/O views sharing bounding span (layout.bytes == 0 -> must not SIGFPE)
                inter = torch.randn((2, 2, 4, 128), device="cuda", dtype=torch.bfloat16) * 0.5
                q_int = inter[:, 0]
                o_int = inter[:, 1]
                h_int = open_attention_for_tuning(0, mode=mode, head_dim=128, kv_dtype="bf16")
                ptx_attention_submit(q_int, k_cache, v_cache, o_int, cu_q, sl, bt, 1, 48, scale, -1, True, po, plse, handle=h_int)
                torch.cuda.synchronize()
                ref_int = _ref_paged_attention(q_int, k_cache, v_cache, cu_q, sl, bt, scale)
                cos_int = torch.nn.functional.cosine_similarity(o_int.float().reshape(-1), ref_int.float().reshape(-1), dim=0).item()
                self.assertGreater(cos_int, 0.9995)

    def test_input_validation_rejects_invalid_layouts(self):
        # Regression for Finding #2
        q = torch.randn((4, 8, 128), device="cuda", dtype=torch.bfloat16)
        o = torch.empty_like(q)
        k = torch.randn((2, 16, 2, 128), device="cuda", dtype=torch.bfloat16)
        v = torch.randn((2, 16, 2, 128), device="cuda", dtype=torch.bfloat16)
        cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
        sl = torch.tensor([4], device="cuda", dtype=torch.int32)
        bt = torch.tensor([[0, 1]], device="cuda", dtype=torch.int32)
        scale = 128 ** -0.5

        with self.assertRaises(ValueError):
            ptx_attention_submit(q.cpu(), k, v, o, cu, sl, bt, 4, 4, scale)
        with self.assertRaises(ValueError):
            ptx_attention_submit(q.float(), k, v, o, cu, sl, bt, 4, 4, scale)
        with self.assertRaises(ValueError):
            ptx_attention_submit(q, k, v.to(torch.float8_e4m3fn), o, cu, sl, bt, 4, 4, scale)
        with self.assertRaises(ValueError):
            ptx_attention_submit(q, k, v, o, cu.to(torch.int64), sl, bt, 4, 4, scale)
        with self.assertRaises(ValueError):
            ptx_attention_submit(q, k, v, o, cu, sl, bt, 4, 4, scale, partial_o=torch.empty((4, 8, 2, 128), device="cuda", dtype=torch.bfloat16), partial_lse=None)
        with self.assertRaises(ValueError):
            # Mismatched split capacity: partial_o has 1 split, partial_lse has 8 splits
            ptx_attention_submit(
                q, k, v, o, cu, sl, bt, 4, 4, scale,
                partial_o=torch.empty((4, 8, 1, 128), device="cuda", dtype=torch.bfloat16),
                partial_lse=torch.empty((4, 8, 8), device="cuda", dtype=torch.float32),
            )
        with self.assertRaises(ValueError):
            # Non-contiguous last axis
            q_nc = torch.randn((4, 128, 8), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
            ptx_attention_submit(q_nc, k, v, o, cu, sl, bt, 4, 4, scale)
        with self.assertRaises(ValueError):
            # Handle head_dim mismatch
            h256 = open_attention_for_tuning(0, mode="fast", head_dim=256, kv_dtype="bf16")
            ptx_attention_submit(q, k, v, o, cu, sl, bt, 4, 4, scale, handle=h256)
        with self.assertRaises(ValueError):
            # Expanded zero-stride writable output
            o_exp = torch.empty((1, 8, 128), device="cuda", dtype=torch.bfloat16).expand(4, 8, 128)
            ptx_attention_submit(q, k, v, o_exp, cu, sl, bt, 4, 4, scale)
        with self.assertRaises(ValueError):
            # Misaligned 2-byte storage offset on contiguous partial_o
            po_raw = torch.empty((4 * 8 * 2 * 128 + 1,), device="cuda", dtype=torch.bfloat16)
            po_unaligned = po_raw[1:].view(4, 8, 2, 128)
            plse_ok = torch.empty((4, 8, 2), device="cuda", dtype=torch.float32)
            ptx_attention_submit(q, k, v, o, cu, sl, bt, 4, 4, scale, partial_o=po_unaligned, partial_lse=plse_ok)
        with self.assertRaises(ValueError):
            # Mismatched custom manifest_path (hd=256 manifest opened as hd=128)
            hd256_manifest = ptx.manifest_path("attn_hd256_bf16")
            open_attention_for_tuning(0, mode="fast", head_dim=128, kv_dtype="bf16", manifest_path=hd256_manifest)

    def test_vllm_plugin_registration_and_batch_invariance(self):
        # Regressions for Findings #3 and #4
        try:
            from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
            from gemlite.vllm.attention import (
                GemlitePtxAttentionBackend,
                register_gemlite_ptx_attention_backend,
            )
        except Exception:
            self.skipTest("vLLM not installed")

        self.assertFalse(GemlitePtxAttentionBackend.supports_batch_invariance())

        sentinel_path = "tests.dummy.SentinelCustomBackend"
        try:
            prev_custom = AttentionBackendEnum.CUSTOM.get_path()
        except ValueError:
            prev_custom = None
        try:
            register_backend(AttentionBackendEnum.CUSTOM, sentinel_path)
            member = register_gemlite_ptx_attention_backend()
            self.assertEqual(member, AttentionBackendEnum.GEMLITE_PTX)
            self.assertEqual(AttentionBackendEnum.CUSTOM.get_path(), sentinel_path)
        finally:
            if prev_custom is not None:
                register_backend(AttentionBackendEnum.CUSTOM, prev_custom)

    def test_large_linear_3d_preallocated_output(self):
        # Regression for Finding #7: 3D input with preallocated 3D out through _large_linear
        manifest = ptx.manifest_path("a8w8_dense_channel_fp8")
        n, k = 256, 512
        x = torch.randn((2, 16, k), device="cuda", dtype=torch.bfloat16)
        w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        plan = ptx.load(manifest, 16, n, k)
        sw = torch.rand(plan.packer.rule.weight_scale_shape(n, k), device="cuda", dtype=torch.float32).add_(0.1)
        b, sb = ptx.prepare_weights(plan, w, sw)
        out_3d = torch.empty((2, 16, n), device="cuda", dtype=torch.bfloat16)
        with mock.patch.object(ptx, "_row_chunk", return_value=16):
            got = ptx._large_linear(manifest, x, (b, sb), None, n, k, out=out_3d)
            ref = ptx._large_linear(manifest, x, (b, sb), None, n, k, out=None)
        self.assertEqual(tuple(got.shape), (2, 16, n))
        self.assertEqual(got.data_ptr(), out_3d.data_ptr())
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
