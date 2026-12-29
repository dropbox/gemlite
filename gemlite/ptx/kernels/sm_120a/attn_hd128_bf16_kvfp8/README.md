# FP8 KV Paged Attention (`head_dim = 128`, BF16 Q/O, FP8 E4M3 K/V)

Prefill, decode, speculative verify, and non-causal drafter kernels for `head_dim = 128` using native SM120a `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` with on-the-fly per-head dynamic FP8 Q quantization, bank-conflict-free V-only XOR swizzle (`ldmatrix.m16n16.x2.trans.b8`), exponent-shifted `P × 256` online softmax, and deterministic sequential Split-K reduction.

- **Measured SM120a performance (Driver 580 JIT):** Up to **630.1 TFLOP/s** (`74.0%` clock-adjusted FP8 peak) on 16K prefill (`2.03×` vs FlashInfer FA2, `6.38×` vs Triton), up to **1,490 GB/s** (`93.3%` peak BW) on decode, and `1.58–1.96×` vs FlashInfer FA2 on `Q = 16` verify.
- **Autotuned buckets:** `1623` C++ `max`-autotuned shapes in [`manifest.json`](manifest.json).
- **Capabilities:** arbitrary GQA/MHA/MQA (including non-power-of-2 group sizes such as `G = 7`), full causal, non-causal, runtime sliding window, arbitrary power-of-2 page sizes `>= 16`, per-tensor `k_scale` / `v_scale`, and deterministic sequential Split-K.

## Variants

| File | Role | Tile (`M × N`) | Threads | Shared memory | Split-K |
| --- | --- | --- | ---: | ---: | --- |
| `attn_prefill_m128n64_w8.ptx` | `prefill` | `128 × 64` | 256 | 32,768 B | no |
| `attn_prefill_m64n64_w4.ptx` | `prefill` | `64 × 64` | 128 | 32,768 B | no |
| `attn_verify_m64n64_w4.ptx` | `verify` | `64 × 64` | 128 | 32,768 B | yes |
| `attn_verify_m32n64_w2.ptx` | `verify` | `32 × 64` | 64 | 32,768 B | yes |
| `attn_decode_m16_w1.ptx` | `decode` | `16 × 32` | 32 | 8,192 B | yes |
| `attn_decode_m16_w2.ptx` | `decode` | `16 × 32` | 64 | 16,640 B | yes |
| `attn_decode_m16_w4.ptx` | `decode` | `16 × 32` | 128 | 32,768 B | yes |
| `attn_decode_gqa8_w1.ptx` | `decode` | `8 × 32` | 32 | 8,192 B | yes |
| `attn_decode_gqa8_w2.ptx` | `decode` | `8 × 32` | 64 | 16,384 B | yes |
| `attn_decode_gqa8_w4.ptx` | `decode` | `8 × 32` | 128 | 32,768 B | yes |
| `attn_splitk_reduce_c1.ptx` | `reduce_c1` | — | 128 | 0 B | reducer |
| `attn_splitk_reduce_c2.ptx` | `reduce_c2` | — | 128 | 0 B | reducer |
