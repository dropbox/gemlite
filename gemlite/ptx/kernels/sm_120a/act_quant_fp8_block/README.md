# Blockwise FP8 activation quantization · SM120a

## Operation

For [A8W8 blockwise FP8](../a8w8_dense_block_fp8/README.md), each group `g` of 128 consecutive values in a transformed row `X` uses one FP32 scale. `amax` = maximum absolute value.

`s[g] = max(amax(g), 1e-10) / 448` → `Q[g] = E4M3(X[g] / s[g])`

Plain quantization multiplies by the rounded FP32 reciprocal. Fused SiLU-mul follows vLLM’s fused operator. It keeps the product in FP32, floors the scale at `1 / (448 × 512)` and divides by the scale before E4M3 conversion.

## Tensor layout

- Input is row-major `[M, L]` or `[M, 2L]` for gating (gate then up). `K` is `L` after padding.
- `Q` is row-major `E4M3 [M, K]`.
- `s` is row-major FP32 `[M, K/128]`, one scale per 128 consecutive values.

## Constraints

- GemLite zero-pads K to `K % 128 = 0`.
- BF16 or FP16. SiLU, GELU and tanh-GELU support gating. Squared ReLU runs ungated.
- BF16-only kernels require 16-byte alignment, no K padding and plain input or SiLU-mul.

## PTX files

| PTX (M×K tile) | Implementation | Extra constraints |
|---|---|---|
| [act_quant_1x128.ptx](act_quant_1x128.ptx) | 128 threads mask the final group and reduce its maximum | — |
| [act_quant_1x128_v2.ptx](act_quant_1x128_v2.ptx) | 32 threads use vector loads and mask K tails | 16-byte aligned input, `stride % 16 = 0` |
| [act_quant_1x512.ptx](act_quant_1x512.ptx) | 128 threads, one warp per group, direct scale stores | BF16 only |
| [act_quant_4x1024.ptx](act_quant_4x1024.ptx) | 256 threads, 16 values per lane, 128-bit stores | BF16 only |

## M bucketing

Exact `M×input_stride×K×mode×dynamic×fused_alpha×aligned16` matches in this device’s `autotuned_shapes` take priority. [manifest.json](manifest.json) defines `buckets` for reuse (`9 → 16`, capped at `2048`). Round M up for selection only. If no compatible choice exists, tune or use the default when tuning is disabled.
