# BF16 paged attention (head_dim = 512) · SM120a

## Operation

Multi-head, grouped-query, and multi-query paged attention (`H_q % H_kv == 0`, arbitrary `G = H_q / H_kv`) with BF16 inputs/outputs and FP32 softmax/accumulation:

`O = softmax(scale · Q Kᵀ + mask) V`

Supports full causal, runtime sliding-window (`window_size > 0`), and non-causal (`is_causal = 0`) attention with deterministic sequential Split-K reduction.

## Tensor layout

- `Q` and `O` are ragged `[total_q_tokens, H_q, 512]` BF16 with `cu_seqlens_q [B + 1]` and `seq_lens [B]` (`int32`).
- `K` and `V` are paged views `[num_blocks, page_size, H_kv, 512]` BF16 with arbitrary block/position/head strides (compatible with vLLM’s interleaved `[num_blocks, H_kv, page_size, 1024]` layout in both HND and NHD order) indexed by `block_table [B, max_pages]` (`int32`).
- Split-K scratch: `partial_o [total_q_tokens, H_q, max_splits, 512]` BF16 and `partial_lse [total_q_tokens, H_q, max_splits]` FP32.

## Constraints

- `head_dim = 512`, `bfloat16` queries, outputs, and KV cache.
- Power-of-two `page_size ≥ 16`.
- Decode kernels (`attn_decode_gqa8_*`) handle arbitrary `G` by tiling `min(G, 8)` query heads per CTA (`G > 8` splits across head groups).

## PTX files

| PTX | Role | Implementation |
|---|---|---|
| [attn_prefill_m64n32_w8.ptx](attn_prefill_m64n32_w8.ptx) | Prefill | 64×32 Split-D tile (4M×2D = 8 warps), 80 KiB SMEM, symmetric dual-warp softmax, packed `mul.rn.f32x2` rescale-skip, 1-way XOR epilogue, 0 spills |
| [attn_verify_m64n32_w8.ptx](attn_verify_m64n32_w8.ptx) | Verify / medium Q | 64×32 Split-D Split-K tile, 8 warps, 80 KiB SMEM, symmetric dual-warp softmax, 1-way XOR epilogue, 0 spills |
| [attn_decode_gqa8_w2.ptx](attn_decode_gqa8_w2.ptx) | Decode / verify | Transposed MMA (`movmatrix`), half-D ping-pong `cp.async.wait_group 1`, single-pass merge, early page-table prefetch, 2 warps, 32,896 B SMEM (3 CTAs/SM), 0 spills |
| [attn_decode_gqa8_w4.ptx](attn_decode_gqa8_w4.ptx) | Decode / verify | Transposed MMA (`movmatrix`), half-D ping-pong `cp.async.wait_group 1`, single-pass merge, early page-table prefetch, 4 warps, 65,792 B SMEM, 0 spills |
| [attn_splitk_reduce_c1.ptx](attn_splitk_reduce_c1.ptx) | Split-K reducer | Deterministic sequential reduction `0 .. splits-1`, 1 CTA per `(token, head)`, conflict-free vector-first merge |
| [attn_splitk_reduce_c2.ptx](attn_splitk_reduce_c2.ptx) | Split-K reducer | Deterministic sequential reduction `0 .. splits-1`, 2 CTAs per `(token, head)` |
| [attn_splitk_reduce_c4.ptx](attn_splitk_reduce_c4.ptx) | Split-K reducer | Deterministic sequential reduction `0 .. splits-1`, 4 CTAs per `(token, head)` for small `B·Q·H_q` |

## Bucketing

[manifest.json](manifest.json) defines `b_buckets`, `q_buckets`, and `kv_buckets` for key `{b}x{q}x{kv}x{h_q}x{h_kv}x{causal}`, where `eff_kv = min(max_kv_len, window_size)` when `window_size > 0` else `max_kv_len`. All three dimensions snap upward to the next bucket boundary for dispatch only. Unseen shapes autotune in C++ (`fast` / `max`) or use the analytical wave-cap heuristic when `GEMLITE_PTX_AUTOTUNE=none`.
