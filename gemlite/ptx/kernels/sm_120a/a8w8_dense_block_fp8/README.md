# A8W8 blockwise FP8 matmul · SM120a

## Operation

E4M3 matmul with FP32 accumulation. Apply FP32 scales per [activation group](../act_quant_fp8_block/README.md) `g` of 128 K values and per 128×128 weight block.

`Y[m,n] = BF16(Σ_g (sA[m,g] × sW[g,⌊n/128⌋] × dot(A[m,g], W[n,g])))`

## Tensor layout

Layout `gemlite_fp8_block`. `L` is the original input width and `K` is the padded width.

| Tensor | Layer packer input | GEMM storage |
|---|---|---|
| Weights `W` | E4M3 `[N, L]` | E4M3 `[N, K]` |
| Weight scales `sW` | FP32 `[ceil(N/128), ceil(L/128)]` | FP32 `[K/128, ceil(N/128)]` |

The packer transposes only the scale grid. Each scale covers up to 128 output channels and 128 K values.
`A` is E4M3 `[M, K]` and `sA` is FP32 `[M, K/128]`. All GEMM buffers are row-major.

## Constraints

- GemLite zero-pads K to `K % 128 = 0`. N must already satisfy `N % 64 = 0`.
- Any positive M unless restricted below. Use 16-byte aligned buffers. Each matrix must have fewer than 2³¹ elements.

## PTX files

| PTX (M×N×K tile) | Implementation | Extra constraints |
|---|---|---|
| [gemv_1x4x128.ptx](gemv_1x4x128.ptx) | 4 warps compute dot products with 4-byte loads per lane | — |
| [gemv_1x4x128_v2.ptx](gemv_1x4x128_v2.ptx) | 8 warps compute dot products with 2-byte loads per lane | — |
| [gemv_1x8x128_v1.ptx](gemv_1x8x128_v1.ptx) | 4 warps compute dot products with 8-byte loads per lane | — |
| [gemv_1x8x128_v2.ptx](gemv_1x8x128_v2.ptx) | 8 warps compute dot products with 4-byte loads per lane | — |
| [gemm_16x32x128.ptx](gemm_16x32x128.ptx) | 4 warps stage narrow weight panels with `cp.async` | — |
| [gemm_16x64x128.ptx](gemm_16x64x128.ptx) | 4 warps stage 64 channels with `cp.async` | — |
| [gemm_16x64x128_v2.ptx](gemm_16x64x128_v2.ptx) | 2-stage TMA, one producer warp feeds 4 compute warps | — |
| [gemm_16x128x128.ptx](gemm_16x128x128.ptx) | 4 warps stage a full weight block with `cp.async` | `N % 128 = 0` |
| [gemm_32x64x128.ptx](gemm_32x64x128.ptx) | 4 warps share weights across 32 rows with `cp.async` | — |
| [gemm_32x128x128.ptx](gemm_32x128x128.ptx) | 2-stage TMA, 4 compute warps, streaming weights | — |
| [gemm_64x64x128.ptx](gemm_64x64x128.ptx) | 4 warps stage both operands and scales with `cp.async` | — |
| [gemm_64x64x128_v2.ptx](gemm_64x64x128_v2.ptx) | 2-stage TMA, 4 compute warps, streaming weights | — |
| [gemm_64x128x128.ptx](gemm_64x128x128.ptx) | 8 warps stage a full weight block with `cp.async` | — |
| [gemm_64x128x128_v2.ptx](gemm_64x128x128_v2.ptx) | 4 warps stage a full weight block with `cp.async` | — |
| [gemm_64x128x128_v3.ptx](gemm_64x128x128_v3.ptx) | 3-stage TMA, one producer warp feeds 8 compute warps | — |
| [gemm_128x128x64_v2.ptx](gemm_128x128x64_v2.ptx) | 5-stage warp-specialized TMA, two K64 steps per scale | — |
| [gemm_128x128x128_v1.ptx](gemm_128x128x128_v1.ptx) | 8 warps use `cp.async` on full tiles | `M % 128 = 0`, `N % 128 = 0` |
| [gemm_128x128x128_v2.ptx](gemm_128x128x128_v2.ptx) | 8 warps use `cp.async` with masked M and N tails | — |
| [gemm_128x128x128_v3.ptx](gemm_128x128x128_v3.ptx) | 3-stage warp-specialized TMA, scale loads before each wait | — |
| [gemm_128x128x128_v4.ptx](gemm_128x128x128_v4.ptx) | 3-stage TMA, combined FP32 scale, wider CTA stripes for long prefills | — |
| [gemm_splitk_16x32x128.ptx](gemm_splitk_16x32x128.ptx) | Split-K over interleaved K128 panels, separate FP32 reduction | `K ≥ 256`, `2 × output tiles ≤ SM count` |
| [gemm_splitk_16x64x128.ptx](gemm_splitk_16x64x128.ptx) | Split-K over K128 panels, 4-warp FP32 reducer | `K ≥ 256`, `2 × output tiles ≤ SM count` |
| [gemm_splitk_64x64x128.ptx](gemm_splitk_64x64x128.ptx) | Split-K over K128 panels, 16-warp FP32 reducer | `K ≥ 256`, `2 × output tiles ≤ SM count` |
| [gemm_streamk_128x128x128.ptx](gemm_streamk_128x128x128.ptx) | Fractional Stream-K, 3-stage TMA, scale partials before reduction | — |
| [gemm_streamk_128x128x128_v2.ptx](gemm_streamk_128x128x128_v2.ptx) | Hybrid Stream-K, full CTA waves then a split tail, groups of 8 tiles along M | — |
| [gemm_128x128x128_v5.ptx](gemm_128x128x128_v5.ptx) | 3-stage TMA, combined FP32 scales, groups of 32 tiles along M | — |
| [gemm_128x128x128_v6.ptx](gemm_128x128x128_v6.ptx) | 3-stage TMA, fixed stage offsets and interleaved FP32 scale application | — |
| [gemm_128x128x128_v7.ptx](gemm_128x128x128_v7.ptx) | Persistent 2-stage TMA, dedicated epilogue staging, groups of 32 tiles along M | — |
| [gemm_128x128x128_v8.ptx](gemm_128x128x128_v8.ptx) | Persistent 2-stage TMA, dedicated epilogue staging, groups of 16 tiles along M | — |

## M bucketing

Exact `M×K×N` matches in this device’s `autotuned_shapes` take priority. [manifest.json](manifest.json) defines `buckets` for reuse (`37 → 48`, capped at `16384`). Round M up for selection only. If no compatible choice exists, tune or use the default when tuning is disabled.

The optional `ordered_k` profile in [manifest.json](manifest.json) limits saved and measured choices to full-K kernels for DFlash.
