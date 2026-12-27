# MXFP4 activation quantization · SM120a

## Operation

Quantize each 32-value group `g` of the transformed input `X` for [A4W4 MXFP4](../a4w4_dense_mxfp4/README.md). Store one power-of-two E8M0 scale per group. `amax` = maximum absolute value.

`s[g] = 2^ceil(log2(max(amax(g) / 6, 2^-30)))` → `Q[g] = E2M1(X[g] / s[g])`

## Tensor layout

- Input is row-major `[M, L]` or `[M, 2L]` for gating (gate then up). `K` is `L` after padding.
- `Q` is row-major `uint8 [M, K/2]`. Each byte holds two E2M1 values, even K index in the low nibble.
- `s` stores E8M0 bytes in `[K/64, 2P]`, viewed as `[K/64, P, 2]`. The last axis pairs consecutive groups of 32 K values. `P = round_up(M, 128)`. Each 128-row panel uses `[16, 2, 4]` order. Row `r = m % 128` maps to `[r % 16, (r // 16) % 2, r // 32]`. Padded rows use byte `127` (scale 1).

## Constraints

- BF16 or FP16. SiLU, GELU and tanh-GELU support gating. Squared ReLU runs ungated.
- GemLite zero-pads K to `K % 64 = 0`.

## PTX files

| PTX (M×K tile) | Implementation | Extra constraints |
|---|---|---|
| [act_quant_1x512.ptx](act_quant_1x512.ptx) | 64 threads per segment. Row 0 fills unused scale slots | `M ≤ 16`, 16-byte aligned BF16, no K padding, plain or SiLU-mul |
| [act_quant_8x256.ptx](act_quant_8x256.ptx) | 256 threads stream input across long row segments | — |
| [act_quant_16x128.ptx](act_quant_16x128.ptx) | 256 threads, reversed grid axes, L2 retention for outputs | — |
| [act_quant_32x64.ptx](act_quant_32x64.ptx) | 256 threads cover consecutive rows with short K segments | — |

## M bucketing

Exact `M×input_stride×K×mode×dynamic×fused_alpha×aligned16` matches in this device’s `autotuned_shapes` take priority. [manifest.json](manifest.json) defines `buckets` for reuse (`9 → 16`, capped at `2048`). Round M up for selection only. If no compatible choice exists, tune or use the default when tuning is disabled.
