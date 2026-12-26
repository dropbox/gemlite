# MXFP8 activation quantization · SM120a

## Operation

Quantize each 32-value group `g` of the transformed input `X` for [A8W8 MXFP8](../a8w8_dense_mxfp8/README.md). Store one power-of-two E8M0 scale per group. `amax` = maximum absolute value.

`s[g] = 2^ceil(log2(max(amax(g) / 448, 2^-30)))` → `Q[g] = E4M3(X[g] / s[g])`

## Constraints

- BF16 or FP16. SiLU, GELU and tanh-GELU support gating. Squared ReLU runs ungated.
- GemLite zero-pads K to `K % 32 = 0`. Gated input stores gate then up in each row. Scale storage rounds M up to a multiple of 128.

## PTX files

| PTX (M×K tile) | Implementation | Extra constraints |
|---|---|---|
| [act_quant_1x512.ptx](act_quant_1x512.ptx) | 64 threads per segment. Row 0 fills unused scale slots | `M ≤ 16`, 16-byte aligned BF16, no K padding, plain or SiLU-mul |
| [act_quant_8x256.ptx](act_quant_8x256.ptx) | 256 threads stream input across long row segments | — |
| [act_quant_16x128.ptx](act_quant_16x128.ptx) | 256 threads, reversed grid axes, L2 retention for outputs | — |
| [act_quant_32x64.ptx](act_quant_32x64.ptx) | 256 threads cover consecutive rows with short K segments | — |

## M bucketing

Exact `M×input_stride×K×mode×dynamic×fused_alpha×aligned16` matches in this device’s `autotuned_shapes` take priority. [manifest.json](manifest.json) defines `buckets` for reuse (`9 → 16`, capped at `2048`). Round M up for selection only. If no compatible choice exists, tune or use the default when tuning is disabled.
