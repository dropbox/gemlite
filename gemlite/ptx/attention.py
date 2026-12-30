# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""Paged BF16/FP8-KV attention (head_dim=128, 256, 512) via native PTX kernels and C++ autotuned dispatch."""

import ctypes as ct
from functools import lru_cache
import json
import math
from pathlib import Path
from struct import Struct
import weakref

import torch

from . import (
    KERNELS,
    _PLAN_CACHE_LOCK,
    _allocate_eviction,
    _check_launch,
    _dispatches,
    _driver,
    _get_device,
    _release_eviction,
    _stream_ptr,
)


LOG2E = 1.4426950408889634
SUPPORTED_HEAD_DIMS = (128, 256, 512)
SUPPORTED_KV_DTYPES = ("bf16", "fp8_e4m3")

# glptx_attn_args in gemlite_ptx.h:
#   const glptx_attn* attn (P)
#   9 x CUdeviceptr (9Q): q, k, v, out, cuq, sl, bt, po, plse
#   14 x int (14i): num_seqs, total_q_tokens, max_q_len, max_kv_len,
#                   h_q, h_kv, page_size, window_size, is_causal,
#                   max_splits, kv_pool_blocks, force_kernel, force_splits, force_reduce
#   2 x float (2f): scale_log2e, v_scale
#   11 x uint64 (11Q): sq_tok, sq_head, so_tok, so_head,
#                      sk_blk, sk_pos, sk_head, sv_blk, sv_pos, sv_head, sbt_seq
#   CUstream (P): stream
_packet = Struct("@P9Q14i2f11QP")


def _manifest_subdir(head_dim: int, kv_dtype: str) -> str:
    if kv_dtype == "bf16":
        return f"attn_hd{head_dim}_bf16"
    if kv_dtype == "fp8_e4m3":
        return f"attn_hd{head_dim}_bf16_kvfp8"
    raise RuntimeError(f"Unsupported PTX attention kv_dtype={kv_dtype}; supported: {SUPPORTED_KV_DTYPES}")


def _infer_kv_dtype(k_cache: torch.Tensor) -> str:
    dt = k_cache.dtype
    if dt == torch.bfloat16:
        return "bf16"
    if dt == torch.float8_e4m3fn:
        return "fp8_e4m3"
    raise RuntimeError(f"Unsupported PTX attention KV cache dtype: {dt}")


class _AttnHandle:
    def __init__(
        self,
        device_index: int,
        head_dim: int = 128,
        kv_dtype: str = "bf16",
        *,
        retune: bool = False,
        mode: str | None = None,
        manifest_path: str | Path | None = None,
    ):
        from . import _autotune
        if head_dim not in SUPPORTED_HEAD_DIMS:
            raise RuntimeError(f"Unsupported PTX attention head_dim={head_dim}; supported: {SUPPORTED_HEAD_DIMS}")
        lib = _driver()
        arch = lib.glptx_architecture(str(KERNELS).encode(), device_index)
        if not arch:
            err = lib.glptx_error()
            raise RuntimeError(f"Unsupported PTX attention device: {err.decode() if err else 'unknown'}")
        manifest = Path(manifest_path) if manifest_path is not None else (
            KERNELS / arch.decode() / _manifest_subdir(head_dim, kv_dtype) / "manifest.json"
        )
        if not manifest.is_file():
            raise RuntimeError(f"Missing PTX attention manifest: {manifest}")
        if manifest_path is not None:
            doc = json.loads(manifest.read_text())
            mf_hd = doc.get("head_dim")
            mf_kv = doc.get("kv_dtype", "bf16")
            if doc.get("kernel_type") != "attention" or mf_hd != head_dim or mf_kv != kv_dtype:
                raise ValueError(
                    f"PTX attention manifest mismatch for {manifest}: "
                    f"expected (head_dim={head_dim}, kv_dtype={kv_dtype}), "
                    f"got (kernel_type={doc.get('kernel_type')}, head_dim={mf_hd}, kv_dtype={mf_kv})"
                )
        eff_mode = mode if mode is not None else (_autotune or "none")
        handle = ct.c_void_p()
        with torch.cuda.device(device_index):
            opener = lib.glptx_attn_open_for_tuning if retune else lib.glptx_attn_open_tuned
            status = opener(str(manifest).encode(), eff_mode.encode(), ct.byref(handle))
        if status:
            err = lib.glptx_error()
            raise RuntimeError(f"glptx_attn_open failed: {err.decode() if err else status}")
        self.device_index = device_index
        self.head_dim = head_dim
        self.kv_dtype = kv_dtype
        self.manifest = manifest
        self.handle = handle
        self.ptr = handle.value
        self._finalizer = weakref.finalize(self, lib.glptx_attn_close, handle)
        if lib.glptx_attn_set_allocator(self.handle, _allocate_eviction, _release_eviction):
            err = lib.glptx_error()
            raise RuntimeError(f"glptx_attn_set_allocator failed: {err.decode() if err else 'unknown'}")
        if not retune:
            with _PLAN_CACHE_LOCK:
                from . import _autotune as cur_mode
                cur = cur_mode or "none"
                if eff_mode != cur:
                    self.set_autotune(cur)
                _dispatches.add(self)

    def set_autotune(self, mode: str) -> None:
        lib = _driver()
        if lib.glptx_attn_set_autotune(self.handle, mode.encode()):
            err = lib.glptx_error()
            raise RuntimeError(err.decode() if err else "glptx_attn_set_autotune failed")

    def tuning_results(self) -> dict:
        lib = _driver()
        raw = lib.glptx_attn_tuning_results(self.handle)
        if raw is None:
            err = lib.glptx_error()
            raise RuntimeError(err.decode() if err else "glptx_attn_tuning_results failed")
        return json.loads(raw.decode())


@lru_cache(maxsize=None)
def _attn_launcher(device_index: int, head_dim: int = 128, kv_dtype: str = "bf16"):
    lib = _driver()
    h = _AttnHandle(device_index, head_dim, kv_dtype)
    return h, h.ptr, lib.glptx_attn_submit


def open_attention_for_tuning(
    device_index: int = 0,
    mode: str = "max",
    head_dim: int = 128,
    kv_dtype: str = "bf16",
    manifest_path: str | Path | None = None,
) -> _AttnHandle:
    """Open an isolated attention handle ignoring manifest autotuned_shapes for C++ retuning."""
    return _AttnHandle(device_index, head_dim, kv_dtype, retune=True, mode=mode, manifest_path=manifest_path)


def attention_tuning_results(
    device_index: int = 0,
    head_dim: int = 128,
    kv_dtype: str = "bf16",
) -> dict:
    """Return C++ autotuner measurement records for the active attention handle."""
    h, _, _ = _attn_launcher(device_index, head_dim, kv_dtype)
    return h.tuning_results()


def clear_attention_cache() -> None:
    """Reload manifests (e.g. after updating manifest.json)."""
    _attn_launcher.cache_clear()


def ptx_attention_submit(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_q_len: int,
    max_kv_len: int,
    scale: float,
    window_size: int = -1,
    is_causal: bool = True,
    partial_o: torch.Tensor | None = None,
    partial_lse: torch.Tensor | None = None,
    force_kernel: int = -1,
    force_splits: int = 0,
    force_reduce: int = -1,
    handle: _AttnHandle | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> None:
    """Validate metadata and submit into libgemlite_ptx.so (CUDA-graph safe).

    Device-side metadata values (block_table page indices, cu_seqlens_q prefix
    sums, and seq_lens bounds) are trusted so launches stay asynchronous.
    """
    if not q.is_cuda:
        raise ValueError("PTX attention requires CUDA tensors")
    index = q.get_device()
    if (
        not out.is_cuda or not k_cache.is_cuda or not v_cache.is_cuda
        or not cu_seqlens_q.is_cuda or not seq_lens.is_cuda or not block_table.is_cuda
        or out.get_device() != index or k_cache.get_device() != index or v_cache.get_device() != index
        or cu_seqlens_q.get_device() != index or seq_lens.get_device() != index or block_table.get_device() != index
    ):
        raise ValueError("All PTX attention tensors must reside on the same CUDA device")
    if q.ndim != 3 or out.ndim != 3 or k_cache.ndim != 4 or v_cache.ndim != 4:
        raise ValueError("Expected 3D Q/out [tokens, H_q, D] and 4D K/V [blocks, page, H_kv, D]")
    if q.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        raise ValueError(f"PTX attention requires bfloat16 Q/out, got {q.dtype} / {out.dtype}")
    if k_cache.dtype != v_cache.dtype:
        raise ValueError(f"PTX attention K and V dtypes must match, got {k_cache.dtype} vs {v_cache.dtype}")
    kv_dtype = _infer_kv_dtype(k_cache)
    if out.shape != q.shape:
        raise ValueError(f"PTX attention out shape {tuple(out.shape)} must match Q {tuple(q.shape)}")
    if v_cache.shape != k_cache.shape:
        raise ValueError(f"PTX attention V shape {tuple(v_cache.shape)} must match K {tuple(k_cache.shape)}")
    total_q_tokens, h_q, head_dim = q.shape
    kv_pool_blocks, page_size, h_kv, kv_head_dim = k_cache.shape
    if head_dim not in SUPPORTED_HEAD_DIMS or kv_head_dim != head_dim:
        raise ValueError(f"Unsupported PTX attention head_dim={head_dim} (kv={kv_head_dim}); supported: {SUPPORTED_HEAD_DIMS}")
    if total_q_tokens <= 0 or h_q <= 0 or h_kv <= 0 or (h_q % h_kv) != 0:
        raise ValueError(f"Invalid PTX attention token/head dimensions: tokens={total_q_tokens}, H_q={h_q}, H_kv={h_kv}")
    if kv_pool_blocks <= 0 or page_size < 16 or (page_size & (page_size - 1)) != 0:
        raise ValueError(f"Invalid PTX attention KV cache geometry: blocks={kv_pool_blocks}, page_size={page_size}")
    if q.stride(2) != 1 or out.stride(2) != 1 or k_cache.stride(3) != 1 or v_cache.stride(3) != 1:
        raise ValueError("PTX attention requires contiguous last (head_dim) axis for Q, out, K, V")
    if (
        q.stride(0) < 0 or q.stride(1) < 0 or out.stride(0) < 0 or out.stride(1) < 0
        or k_cache.stride(0) < 0 or k_cache.stride(1) < 0 or k_cache.stride(2) < 0
        or v_cache.stride(0) < 0 or v_cache.stride(1) < 0 or v_cache.stride(2) < 0
    ):
        raise ValueError("PTX attention does not support negative strides")
    kv_eb = k_cache.element_size()
    if (
        (q.data_ptr() & 15) or (out.data_ptr() & 15) or (k_cache.data_ptr() & 15) or (v_cache.data_ptr() & 15)
        or ((q.stride(0) * 2) & 15) or ((q.stride(1) * 2) & 15)
        or ((out.stride(0) * 2) & 15) or ((out.stride(1) * 2) & 15)
        or ((k_cache.stride(0) * kv_eb) & 15) or ((k_cache.stride(1) * kv_eb) & 15) or ((k_cache.stride(2) * kv_eb) & 15)
        or ((v_cache.stride(0) * kv_eb) & 15) or ((v_cache.stride(1) * kv_eb) & 15) or ((v_cache.stride(2) * kv_eb) & 15)
    ):
        raise ValueError("PTX attention Q, out, K, V pointers and strides must be 16-byte aligned")
    if (total_q_tokens > 1 and out.stride(0) < head_dim) or (h_q > 1 and out.stride(1) < head_dim):
        raise ValueError("PTX attention out tensor has overlapping token/head strides")
    if total_q_tokens > 1 and h_q > 1:
        lo_s, hi_s = (out.stride(0), out.stride(1)) if out.stride(0) <= out.stride(1) else (out.stride(1), out.stride(0))
        lo_d = total_q_tokens if out.stride(0) <= out.stride(1) else h_q
        if hi_s < lo_d * lo_s:
            raise ValueError("PTX attention out tensor has overlapping strides")
    if cu_seqlens_q.ndim != 1 or seq_lens.ndim != 1 or block_table.ndim != 2:
        raise ValueError("Expected 1D cu_seqlens_q/seq_lens and 2D block_table")
    if cu_seqlens_q.dtype != torch.int32 or seq_lens.dtype != torch.int32 or block_table.dtype != torch.int32:
        raise ValueError("PTX attention metadata (cu_seqlens_q, seq_lens, block_table) must be int32")
    if not cu_seqlens_q.is_contiguous() or not seq_lens.is_contiguous() or block_table.stride(1) != 1 or block_table.stride(0) < 0:
        raise ValueError("PTX attention metadata must be contiguous (row-contiguous block_table)")
    num_seqs = seq_lens.shape[0]
    if num_seqs <= 0 or cu_seqlens_q.shape[0] < num_seqs + 1 or block_table.shape[0] < num_seqs:
        raise ValueError(f"PTX attention metadata size mismatch for num_seqs={num_seqs}")
    if (partial_o is None) != (partial_lse is None):
        raise ValueError("partial_o and partial_lse must both be provided or both be None")
    if partial_lse is not None:
        if not partial_o.is_cuda or not partial_lse.is_cuda or partial_o.get_device() != index or partial_lse.get_device() != index:
            raise ValueError("PTX attention split-K scratch tensors must be on the same CUDA device")
        if partial_o.dtype != torch.bfloat16 or partial_lse.dtype != torch.float32:
            raise ValueError(f"Expected bfloat16 partial_o and float32 partial_lse, got {partial_o.dtype} / {partial_lse.dtype}")
        if not partial_o.is_contiguous() or not partial_lse.is_contiguous():
            raise ValueError("PTX attention split-K scratch tensors must be contiguous")
        if (partial_o.data_ptr() & 15) or (partial_lse.data_ptr() & 3):
            raise ValueError("PTX attention split-K scratch pointers must be aligned (partial_o 16B, partial_lse 4B)")
        if partial_lse.ndim != 3 or partial_o.ndim != 4:
            raise ValueError("Expected 3D partial_lse [tokens, H_q, splits] and 4D partial_o [tokens, H_q, splits, D]")
        max_splits = partial_lse.shape[2]
        if max_splits < 1 or partial_lse.shape[:2] != (total_q_tokens, h_q) or partial_o.shape != (total_q_tokens, h_q, max_splits, head_dim):
            raise ValueError(
                f"PTX attention split-K scratch shape mismatch: partial_o={tuple(partial_o.shape)}, "
                f"partial_lse={tuple(partial_lse.shape)}, expected tokens={total_q_tokens}, H_q={h_q}, D={head_dim}"
            )
        po_ptr = partial_o.data_ptr()
        plse_ptr = partial_lse.data_ptr()
    else:
        max_splits = 1
        po_ptr = 0
        plse_ptr = 0
    if handle is not None:
        if handle.device_index != index or handle.head_dim != head_dim or handle.kv_dtype != kv_dtype:
            raise ValueError(
                f"PTX attention handle mismatch: handle=(dev={handle.device_index}, D={handle.head_dim}, kv={handle.kv_dtype}) "
                f"vs inputs=(dev={index}, D={head_dim}, kv={kv_dtype})"
            )

    if index != _get_device():
        with torch.cuda.device(index):
            return ptx_attention_submit(
                q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table,
                max_q_len, max_kv_len, scale, window_size, is_causal,
                partial_o, partial_lse, force_kernel, force_splits, force_reduce, handle,
                k_scale=k_scale, v_scale=v_scale,
            )
    if handle is None:
        _, handle_ptr, submit = _attn_launcher(index, head_dim, kv_dtype)
    else:
        handle_ptr = handle.ptr
        submit = _driver().glptx_attn_submit

    pkt = _packet.pack(
        handle_ptr,
        q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), out.data_ptr(),
        cu_seqlens_q.data_ptr(), seq_lens.data_ptr(), block_table.data_ptr(),
        po_ptr, plse_ptr,
        num_seqs, total_q_tokens, max_q_len, max_kv_len,
        h_q, h_kv, page_size, int(window_size), 1 if is_causal else 0,
        max_splits, kv_pool_blocks, int(force_kernel), int(force_splits), int(force_reduce),
        float(scale * k_scale * LOG2E),
        float(v_scale),
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        block_table.stride(0),
        _stream_ptr(index),
    )
    status = submit(pkt, len(pkt))
    if status:
        _check_launch(status)


def _op_ptx_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_q_len: int,
    max_kv_len: int,
    scale: float,
    window_size: int,
    is_causal: bool,
    partial_o: torch.Tensor | None,
    partial_lse: torch.Tensor | None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> None:
    ptx_attention_submit(
        q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table,
        max_q_len, max_kv_len, scale, window_size, is_causal,
        partial_o, partial_lse, k_scale=k_scale, v_scale=v_scale,
    )


def _fake_ptx_attention(
    q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table,
    max_q_len, max_kv_len, scale, window_size, is_causal,
    partial_o, partial_lse, k_scale=1.0, v_scale=1.0,
) -> None:
    return None


_ops = torch.library.Library("gemlite", "FRAGMENT")
_ops.define(
    "ptx_attention(Tensor q, Tensor k_cache, Tensor v_cache, Tensor(a!) out, "
    "Tensor cu_seqlens_q, Tensor seq_lens, Tensor block_table, "
    "int max_q_len, int max_kv_len, float scale, int window_size, bool is_causal, "
    "Tensor(b!)? partial_o, Tensor(c!)? partial_lse, "
    "float k_scale=1.0, float v_scale=1.0) -> ()"
)
_ops.impl("ptx_attention", _op_ptx_attention, "CUDA")
torch.library.register_fake("gemlite::ptx_attention")(_fake_ptx_attention)


def ptx_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_q_len: int,
    max_kv_len: int,
    scale: float | None = None,
    window_size: int = -1,
    is_causal: bool = True,
    partial_o: torch.Tensor | None = None,
    partial_lse: torch.Tensor | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> torch.Tensor:
    """Run GemLite PTX paged BF16/FP8-KV attention (head_dim=128, 256, 512) writing into `out`."""
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    if torch.compiler.is_compiling():
        torch.ops.gemlite.ptx_attention.default(
            q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table,
            max_q_len, max_kv_len, float(scale), int(window_size), bool(is_causal),
            partial_o, partial_lse, float(k_scale), float(v_scale),
        )
    else:
        ptx_attention_submit(
            q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table,
            max_q_len, max_kv_len, float(scale), int(window_size), bool(is_causal),
            partial_o, partial_lse, k_scale=float(k_scale), v_scale=float(v_scale),
        )
    return out
