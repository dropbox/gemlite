# Per-token FP8 activation quantization · SM120a

## Operation

For [A8W8 channelwise FP8](../a8w8_dense_channel_fp8/README.md), each transformed row `g` of `X` uses one FP32 scale. `amax` = maximum absolute value.

`s[g] = max(amax(g) / 448, 1e-6)` → `Q[g] = E4M3(X[g] / s[g])`

## Tensor layout

- Input is row-major `[M, L]` or `[M, 2L]` for gating (gate then up). `K` is `L` after padding.
- `Q` is row-major `E4M3 [M, K]`.
- `s` is FP32 `[M, 1]`, one scale per row.

## Constraints

- GemLite zero-pads K to `K % 32 = 0`.
- BF16 or FP16. SiLU, GELU and tanh-GELU support gating. Squared ReLU runs ungated.
- BF16-only kernels require 16-byte alignment, no K padding and plain input or SiLU-mul. Cluster variants share row maxima across blocks and require cluster launch support.

## PTX files

| PTX (M×K tile) | Implementation | Extra constraints |
|---|---|---|
| [act_quant_1x1024.ptx](act_quant_1x1024.ptx) | 128 threads scan a row in masked chunks | — |
| [act_quant_1x1024_v2.ptx](act_quant_1x1024_v2.ptx) | 128 threads use vector loads and mask K tails | 16-byte aligned input, `stride % 16 = 0` |
| [act_quant_1x4096.ptx](act_quant_1x4096.ptx) | One 512-thread block per row | BF16 only, `K ≤ 4096` |
| [act_quant_1x8192.ptx](act_quant_1x8192.ptx) | One 512-thread block per row | BF16 only, `K ≤ 8192` |
| [act_quant_1x8192_v2.ptx](act_quant_1x8192_v2.ptx) | 4-block cluster per row, 256 threads per block | BF16 only, `K ≤ 8192`, `M ≤ 32` |
| [act_quant_1x16384.ptx](act_quant_1x16384.ptx) | One 1024-thread block per row | BF16 only, `K ≤ 16384` |
| [act_quant_1x16384_v2.ptx](act_quant_1x16384_v2.ptx) | 4-block cluster per row, 256 threads per block | BF16 only, `K ≤ 16384`, `M ≤ 32` |
| [act_quant_1x16384_v3.ptx](act_quant_1x16384_v3.ptx) | 8-block cluster per row, 256 threads per block | BF16 only, `K ≤ 16384`, `M ≤ 32` |
| [act_quant_1x32768.ptx](act_quant_1x32768.ptx) | One 1024-thread block per row | BF16 only, `K ≤ 32768` |
| [act_quant_1x32768_v2.ptx](act_quant_1x32768_v2.ptx) | 4-block cluster per row, 512 threads per block | BF16 only, `K ≤ 32768`, `M ≤ 32` |
| [act_quant_1x32768_v3.ptx](act_quant_1x32768_v3.ptx) | 8-block cluster per row, 256 threads per block | BF16 only, `K ≤ 32768`, `M ≤ 32` |
| [act_quant_1x65536.ptx](act_quant_1x65536.ptx) | 8-block cluster per row, 256 threads per block | BF16 only, `K ≤ 65536`, `M ≤ 32` |

## M bucketing

Exact `M×input_stride×K×mode×dynamic×fused_alpha×aligned16` matches in this device’s `autotuned_shapes` take priority. [manifest.json](manifest.json) defines `buckets` for reuse (`9 → 16`, capped at `2048`). Round M up for selection only. If no compatible choice exists, tune or use the default when tuning is disabled.
