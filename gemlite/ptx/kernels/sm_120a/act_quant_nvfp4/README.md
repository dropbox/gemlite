# NVFP4 activation quantization · SM120a

## Operation

Pack two E2M1 values per byte for [A4W4 NVFP4](../a4w4_dense_nvfp4/README.md). For each 16-value group `g` of the transformed input `X`, store one E4M3 scale. `amax` = maximum absolute value.

`s[g] = E4M3(min(448, a × amax(g) / 6))` → `Q[g] = E2M1(X[g] / max(s[g] / a, 1e-6))`

Use the calibrated multiplier `a` or compute `a = 2688 / max(amax(X), 1e-6)` dynamically.

## Tensor layout

- Input is row-major `[M, L]` or `[M, 2L]` for gating (gate then up). `K` is `L` after padding.
- `Q` is row-major `uint8 [M, K/2]`. Each byte holds two E2M1 values, even K index in the low nibble.
- `s` is row-major E4M3 `[round_up(M, 16), K/16]`. Only the scale buffer rounds up the row count. `a` is a single FP32 multiplier.

## Constraints

- BF16 or FP16. SiLU, GELU and tanh-GELU support gating. Squared ReLU runs ungated.
- The quantizer accepts `K % 16 = 0`. NVFP4 matmul uses `K % 256 = 0` after zero-padding.
- Single-block dynamic quantization needs unpadded, 16-byte aligned input. Limit `M × K ≤ 32768` for plain or SiLU-mul, `8192` otherwise.

## PTX files

| PTX (M×K tile) | Implementation | Extra constraints |
|---|---|---|
| [act_quant_1x512.ptx](act_quant_1x512.ptx) | 64-thread pack and reduction, two vectors per lane for small decode | — |
| [act_quant_1x1024.ptx](act_quant_1x1024.ptx) | 64 or 256 pack threads, block-wide maximum reduction | — |
| [act_quant_1x2048.ptx](act_quant_1x2048.ptx) | 256-thread pack, streaming loads, one maximum update per warp | — |

## M bucketing

Exact `M×input_stride×K×mode×dynamic×fused_alpha×aligned16` matches in this device’s `autotuned_shapes` take priority. [manifest.json](manifest.json) defines `buckets` for reuse (`9 → 16`, capped at `2048`). Round M up for selection only. If no compatible choice exists, tune or use the default when tuning is disabled. `split_at_l2` also splits buckets at the L2 capacity boundary.
