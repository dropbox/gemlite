# BF16 paged attention (head_dim = 128) · SM120a

## Operation

Multi-head, grouped-query, and multi-query paged attention (`H_q % H_kv == 0`, arbitrary `G = H_q / H_kv`) with BF16 inputs/outputs and FP32 softmax/accumulation:

`O = softmax(scale · Q Kᵀ + mask) V`

Supports full causal, runtime sliding-window (`window_size > 0`), and non-causal (`is_causal = 0`, e.g., DFlash2 drafter) attention with deterministic sequential Split-K reduction.

## Tensor layout

- `Q` and `O` are ragged `[total_q_tokens, H_q, 128]` BF16 with `cu_seqlens_q [B + 1]` and `seq_lens [B]` (`int32`).
- `K` and `V` are paged views `[num_blocks, page_size, H_kv, 128]` BF16 with arbitrary block/position/head strides (compatible with vLLM’s interleaved `[num_blocks, H_kv, page_size, 256]` layout in both HND and NHD order) indexed by `block_table [B, max_pages]` (`int32`).
- Split-K scratch: `partial_o [total_q_tokens, H_q, max_splits, 128]` BF16 and `partial_lse [total_q_tokens, H_q, max_splits]` FP32.

## Constraints

- `head_dim = 128`, `bfloat16` queries, outputs, and KV cache.
- Power-of-two `page_size ≥ 16`.
- `attn_decode_gqa8_w4.ptx` requires `G = H_q / H_kv ≤ 8`.

## PTX files

| PTX | Role | Implementation |
|---|---|---|
| [attn_prefill_m128n32_w4.ptx](attn_prefill_m128n32_w4.ptx) | Prefill | 128×32 tile, 4 warps, 48 KiB SMEM, 2-stage `cp.async` pipeline |
| [attn_prefill_m64n64_w4.ptx](attn_prefill_m64n64_w4.ptx) | Prefill | 64×64 tile, 4 warps, 32 KiB SMEM, higher CTA occupancy for medium Q |
| [attn_verify_m128n32_w4.ptx](attn_verify_m128n32_w4.ptx) | Verify / medium Q | 128×32 Split-K tile, 4 warps, 48 KiB SMEM (speculative verify & medium Q) |
| [attn_decode_m16_w4.ptx](attn_decode_m16_w4.ptx) | Decode / drafter | 16×16 Split-K tile, 4 warps, 32 KiB SMEM (3 CTAs/SM), XOR-swizzled epilogue |
| [attn_decode_gqa8_w4.ptx](attn_decode_gqa8_w4.ptx) | Decode (`G ≤ 8`) | Transposed MMA (`movmatrix`), 4 warps, 32 KiB SMEM, halved accumulator footprint |
| [attn_splitk_reduce_c1.ptx](attn_splitk_reduce_c1.ptx) | Split-K reducer | Deterministic sequential reduction `0 .. splits-1`, 1 CTA per `(token, head)` |
| [attn_splitk_reduce_c2.ptx](attn_splitk_reduce_c2.ptx) | Split-K reducer | Deterministic sequential reduction `0 .. splits-1`, 2 CTAs per `(token, head)` for small `B·Q·H_q` |

## Bucketing

[manifest.json](manifest.json) defines `b_buckets`, `q_buckets`, and `kv_buckets` for key `{b}x{q}x{kv}x{h_q}x{h_kv}x{causal}`, where `eff_kv = min(max_kv_len, window_size)` when `window_size > 0` else `max_kv_len`. All three dimensions snap upward to the next bucket boundary for dispatch only. Unseen shapes autotune in C++ (`fast` / `max`) or use the analytical wave-cap heuristic when `GEMLITE_PTX_AUTOTUNE=none`.
