# FP8 KV Paged Attention (`head_dim = 256`, BF16 Q/O, FP8 E4M3 K/V)

Prefill, decode, and speculative verify kernels for `head_dim = 256` (e.g. Gemma 4 31B sliding layers) using native SM120a FP8 `m16n8k32` Tensor Cores, split `P[0:32]/[32:64]` softmax/PV overlap, zero-barrier `M16N32 W1` verify and `W1` decode tiles, V-only XOR swizzle, and deterministic sequential Split-K reduction.

- **Measured SM120a performance (Driver 580 JIT):** Up to **665.8 TFLOP/s** (`78.2%` clock-adjusted FP8 peak) on 16K full prefill (`3.11×` vs FlashInfer FA2, `9.46×` vs Triton), **552.2 TFLOP/s** on 16K sliding (`w = 1024`, `3.17×` vs FA2), and up to **1,527 GB/s** (`95.6%` peak BW) on decode.
- **Autotuned buckets:** `777` C++ `max`-autotuned shapes in [`manifest.json`](manifest.json).
- **Capabilities:** arbitrary GQA/MHA/MQA (including non-power-of-2 group sizes such as `G = 7`), full causal, non-causal, runtime sliding window, arbitrary power-of-2 page sizes `>= 16`, per-tensor `k_scale` / `v_scale`, and deterministic sequential Split-K.

## Variants

| File | Role | Tile (`M × N`) | Threads | Shared memory | Split-K |
| --- | --- | --- | ---: | ---: | --- |
| `attn_prefill_m128n64_w8.ptx` | `prefill` | `128 × 64` | 256 | 65,536 B | no |
| `attn_prefill_m64n64_w4.ptx` | `prefill` | `64 × 64` | 128 | 49,152 B | no |
| `attn_verify_m64n64_w4.ptx` | `verify` | `64 × 64` | 128 | 49,152 B | yes |
| `attn_verify_m16n32_w1.ptx` | `verify` | `16 × 32` | 32 | 32,768 B | yes |
| `attn_decode_gqa8_w1.ptx` | `decode` | `8 × 32` | 32 | 16,384 B | yes |
| `attn_decode_gqa8_w2.ptx` | `decode` | `8 × 32` | 64 | 32,768 B | yes |
| `attn_decode_gqa8_w4.ptx` | `decode` | `8 × 32` | 128 | 65,536 B | yes |
| `attn_splitk_reduce_c1.ptx` | `reduce_c1` | — | 128 | 0 B | reducer |
| `attn_splitk_reduce_c2.ptx` | `reduce_c2` | — | 128 | 0 B | reducer |
