# SPDX-License-Identifier: Apache-2.0
"""Paged BF16 attention (head_dim=128) via native PTX kernels and C++ autotuned dispatch."""

import ctypes as ct
from functools import lru_cache
import json
import math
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

KERNEL_PREFILL_M128N32 = 0
KERNEL_PREFILL_M64N64  = 1
KERNEL_VERIFY_M128N32  = 2
KERNEL_DECODE_M16      = 3
KERNEL_DECODE_GQA8     = 4

KERNEL_NAMES = (
    "attn_prefill_m128n32_w4.ptx",
    "attn_prefill_m64n64_w4.ptx",
    "attn_verify_m128n32_w4.ptx",
    "attn_decode_m16_w4.ptx",
    "attn_decode_gqa8_w4.ptx",
)

# glptx_attn_args in gemlite_ptx.h:
#   const glptx_attn* attn (P)
#   9 x CUdeviceptr (9Q): q, k, v, out, cuq, sl, bt, po, plse
#   14 x int (14i): num_seqs, total_q_tokens, max_q_len, max_kv_len,
#                   h_q, h_kv, page_size, window_size, is_causal,
#                   max_splits, kv_pool_blocks, force_kernel, force_splits, force_reduce
#   float (f): scale_log2e
#   11 x uint64 (11Q): sq_tok, sq_head, so_tok, so_head,
#                      sk_blk, sk_pos, sk_head, sv_blk, sv_pos, sv_head, sbt_seq
#   CUstream (P): stream
_packet = Struct("@P9Q14if11QP")


class _AttnHandle:
    def __init__(self, device_index: int, *, retune: bool = False, mode: str | None = None):
        from . import _autotune
        lib = _driver()
        arch = lib.glptx_architecture(str(KERNELS).encode(), device_index)
        if not arch:
            err = lib.glptx_error()
            raise RuntimeError(f"Unsupported PTX attention device: {err.decode() if err else 'unknown'}")
        manifest = KERNELS / arch.decode() / "attn_hd128_bf16" / "manifest.json"
        if not manifest.is_file():
            raise RuntimeError(f"Missing PTX attention manifest: {manifest}")
        eff_mode = mode if mode is not None else (_autotune or "none")
        handle = ct.c_void_p()
        with torch.cuda.device(device_index):
            opener = lib.glptx_attn_open_for_tuning if retune else lib.glptx_attn_open_tuned
            status = opener(str(manifest).encode(), eff_mode.encode(), ct.byref(handle))
        if status:
            err = lib.glptx_error()
            raise RuntimeError(f"glptx_attn_open failed: {err.decode() if err else status}")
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
def _attn_launcher(device_index: int):
    lib = _driver()
    h = _AttnHandle(device_index)
    return h, h.ptr, lib.glptx_attn_submit


def open_attention_for_tuning(device_index: int = 0, mode: str = "max") -> _AttnHandle:
    """Open an isolated attention handle ignoring manifest autotuned_shapes for C++ retuning."""
    return _AttnHandle(device_index, retune=True, mode=mode)


def attention_tuning_results(device_index: int = 0) -> dict:
    """Return C++ autotuner measurement records for the active attention handle."""
    h, _, _ = _attn_launcher(device_index)
    return h.tuning_results()


def clear_attention_cache() -> None:
    """Reload manifest (e.g. after updating manifest.json)."""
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
) -> None:
    """Direct zero-overhead submit into libgemlite_ptx.so (CUDA-graph safe)."""
    index = q.get_device()
    if index != _get_device():
        with torch.cuda.device(index):
            return ptx_attention_submit(
                q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table,
                max_q_len, max_kv_len, scale, window_size, is_causal,
                partial_o, partial_lse, force_kernel, force_splits, force_reduce, handle,
            )
    if handle is None:
        _, handle_ptr, submit = _attn_launcher(index)
    else:
        handle_ptr = handle.ptr
        submit = _driver().glptx_attn_submit
    num_seqs = seq_lens.shape[0]
    total_q_tokens = q.shape[0]
    h_q = q.shape[1]
    kv_pool_blocks = k_cache.shape[0]
    page_size = k_cache.shape[1]
    h_kv = k_cache.shape[2]
    max_splits = partial_lse.shape[2] if partial_lse is not None else 1
    po_ptr = partial_o.data_ptr() if partial_o is not None else 0
    plse_ptr = partial_lse.data_ptr() if partial_lse is not None else 0

    pkt = _packet.pack(
        handle_ptr,
        q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), out.data_ptr(),
        cu_seqlens_q.data_ptr(), seq_lens.data_ptr(), block_table.data_ptr(),
        po_ptr, plse_ptr,
        num_seqs, total_q_tokens, max_q_len, max_kv_len,
        h_q, h_kv, page_size, int(window_size), 1 if is_causal else 0,
        max_splits, kv_pool_blocks, int(force_kernel), int(force_splits), int(force_reduce),
        float(scale * LOG2E),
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
) -> None:
    ptx_attention_submit(
        q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table,
        max_q_len, max_kv_len, scale, window_size, is_causal,
        partial_o, partial_lse,
    )


def _fake_ptx_attention(
    q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table,
    max_q_len, max_kv_len, scale, window_size, is_causal,
    partial_o, partial_lse,
) -> None:
    return None


_ops = torch.library.Library("gemlite", "FRAGMENT")
_ops.define(
    "ptx_attention(Tensor q, Tensor k_cache, Tensor v_cache, Tensor(a!) out, "
    "Tensor cu_seqlens_q, Tensor seq_lens, Tensor block_table, "
    "int max_q_len, int max_kv_len, float scale, int window_size, bool is_causal, "
    "Tensor(b!)? partial_o, Tensor(c!)? partial_lse) -> ()"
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
) -> torch.Tensor:
    """Run GemLite PTX paged BF16 attention (head_dim=128) writing into `out`."""
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    if torch.compiler.is_compiling():
        torch.ops.gemlite.ptx_attention.default(
            q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table,
            max_q_len, max_kv_len, float(scale), int(window_size), bool(is_causal),
            partial_o, partial_lse,
        )
    else:
        ptx_attention_submit(
            q, k_cache, v_cache, out, cu_seqlens_q, seq_lens, block_table,
            max_q_len, max_kv_len, float(scale), int(window_size), bool(is_causal),
            partial_o, partial_lse,
        )
    return out
