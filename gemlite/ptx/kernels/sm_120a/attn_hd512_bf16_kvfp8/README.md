# FP8 KV Paged Attention (`head_dim = 512`, BF16 Q/O, FP8 E4M3 K/V)

Prefill, decode, and speculative verify kernels for `head_dim = 512` (e.g. Gemma 4 31B global layers) using Split-N QK / Split-D PV across warp pairs (`69 KiB` SMEM, `-81%` inter-warp exchange), single-pass decode merge, 1-chain QK decode pipeline, V-only XOR swizzle, and deterministic sequential Split-K reduction (`c1`/`c2`/`c4`).

- **Measured SM120a performance (Driver 580 JIT):** Up to **578.6 TFLOP/s** (`67.9%` clock-adjusted FP8 peak) on `16K@64K` prefill (`3.71×` vs FlashInfer FA2, `4.15×` vs Triton), up to **1,532 GB/s** (`95.9%` peak BW) on decode, and `1.48–1.60×` vs FlashInfer FA2 (`3.75–4.03×` vs Triton) on `Q = 8` verify.
- **Autotuned buckets:** `749` C++ `max`-autotuned shapes in [`manifest.json`](manifest.json).
- **Capabilities:** arbitrary GQA/MHA/MQA (including non-power-of-2 group sizes such as `G = 7`), full causal, non-causal, runtime sliding window, arbitrary power-of-2 page sizes `>= 16`, per-tensor `k_scale` / `v_scale`, and deterministic sequential Split-K.

## Variants

| File | Role | Tile (`M × N`) | Threads | Shared memory | Split-K |
| --- | --- | --- | ---: | ---: | --- |
| `attn_prefill_m64n64_w8.ptx` | `prefill` | `64 × 64` | 256 | 70,656 B | no |
| `attn_prefill_m64n32_w8.ptx` | `prefill` | `64 × 32` | 256 | 49,152 B | no |
| `attn_verify_m64n64_w8.ptx` | `verify` | `64 × 64` | 256 | 70,656 B | yes |
| `attn_verify_m64n32_w8.ptx` | `verify` | `64 × 32` | 256 | 49,152 B | yes |
| `attn_decode_gqa8_w2.ptx` | `decode` | `8 × 32` | 64 | 32,896 B | yes |
| `attn_decode_gqa8_w4.ptx` | `decode` | `8 × 32` | 128 | 65,792 B | yes |
| `attn_splitk_reduce_c1.ptx` | `reduce_c1` | — | 128 | 0 B | reducer |
| `attn_splitk_reduce_c2.ptx` | `reduce_c2` | — | 128 | 0 B | reducer |
| `attn_splitk_reduce_c4.ptx` | `reduce_c4` | — | 128 | 0 B | reducer |
