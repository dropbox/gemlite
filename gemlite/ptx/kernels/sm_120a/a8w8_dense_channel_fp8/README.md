# A8W8 channelwise FP8 matmul · SM120a

## Operation

E4M3 matmul with FP32 accumulation. Apply the [token scale](../act_quant_fp8_channel/README.md) and output-channel scale once, both in FP32.

`Y[m,n] = BF16(dot(A[m,:], W[n,:]) × sA[m] × sW[n])`

## Tensor layout

Layout `gemlite_fp8_channel`. `L` is the original input width and `K` is the padded width.

| Tensor | Layer packer input | GEMM storage |
|---|---|---|
| Weights `W` | E4M3 `[N, L]` | E4M3 `[N, K]` |
| Weight scales `sW` | FP32 `[N, 1]` | FP32 `[N, 1]` |

`A` is E4M3 `[M, K]` and `sA` is FP32 `[M, 1]`. All GEMM buffers are row-major.
Each scale applies across all K values of its row.

## Constraints

- GemLite zero-pads K to `K % 32 = 0`. N must already satisfy `N % 64 = 0`.
- Any positive M unless restricted below. Use 16-byte aligned buffers. Each matrix must have fewer than 2³¹ elements.

## PTX files

| PTX (M×N×K tile) | Implementation | Extra constraints |
|---|---|---|
| [gemv_1x2x4096.ptx](gemv_1x2x4096.ptx) | 8 warps reuse one activation vector across two weight rows | — |
| [gemv_1x4x1024_v1.ptx](gemv_1x4x1024_v1.ptx) | 4 warps share vector loads across channel pairs | — |
| [gemv_1x4x1024_v2.ptx](gemv_1x4x1024_v2.ptx) | 8 warps reduce dot products for four channels | — |
| [gemv_1x8x1024.ptx](gemv_1x8x1024.ptx) | 16 warps broadcast A into FP8 MMA fragments and reduce K | `M = 1`, `K % 64 = 0` |
| [gemm_16x32x128.ptx](gemm_16x32x128.ptx) | 4 warps use `cp.async` with a masked K tail | — |
| [gemm_16x32x128_v2.ptx](gemm_16x32x128_v2.ptx) | 4 warps use `cp.async` on full K128 panels | `K % 128 = 0` |
| [gemm_16x64x128.ptx](gemm_16x64x128.ptx) | 4-stage TMA, one producer warp feeds 4 compute warps | `K % 128 = 0` |
| [gemm_16x64x128_v2.ptx](gemm_16x64x128_v2.ptx) | 5-stage TMA, 4 compute warps, streaming weights | `K % 128 = 0` |
| [gemm_16x64x256.ptx](gemm_16x64x256.ptx) | 4 warps use `cp.async` on full K256 panels | `K % 256 = 0` |
| [gemm_16x128x256.ptx](gemm_16x128x256.ptx) | 4 warps stage K256 with `cp.async` for 128 channels | `K % 256 = 0`, `N % 128 = 0` |
| [gemm_32x64x128.ptx](gemm_32x64x128.ptx) | 4 warps share weights across 32 rows with `cp.async` | `K % 128 = 0` |
| [gemm_32x128x128.ptx](gemm_32x128x128.ptx) | 3-stage TMA, one producer warp feeds 8 compute warps | `K % 128 = 0` |
| [gemm_64x64x128.ptx](gemm_64x64x128.ptx) | 6-stage TMA, one producer warp feeds 4 compute warps | `K % 128 = 0` |
| [gemm_64x128x128.ptx](gemm_64x128x128.ptx) | 3-stage TMA, 8 compute warps, streaming weights | `K % 128 = 0` |
| [gemm_64x128x128_v2.ptx](gemm_64x128x128_v2.ptx) | 4 warps use `cp.async` and mask the final N tile | `K % 128 = 0` |
| [gemm_64x128x256.ptx](gemm_64x128x256.ptx) | 8 warps use `cp.async` and mask the final N tile | `K % 256 = 0` |
| [gemm_128x128x64.ptx](gemm_128x128x64.ptx) | 4 warps use `cp.async` with a masked K tail | — |
| [gemm_128x128x64_v2.ptx](gemm_128x128x64_v2.ptx) | 5-stage TMA, one producer warp feeds 8 compute warps | `K % 64 = 0` |
| [gemm_128x128x128_v1.ptx](gemm_128x128x128_v1.ptx) | 8 warps use `cp.async` on full tiles | `M % 128 = 0`, `K % 128 = 0`, `N % 128 = 0` |
| [gemm_128x128x128_v2.ptx](gemm_128x128x128_v2.ptx) | 8 warps use `cp.async` with masked M and N tails | `K % 128 = 0` |
| [gemm_128x128x128_v3.ptx](gemm_128x128x128_v3.ptx) | 3-stage warp-specialized TMA with a 128-byte input swizzle | `K % 128 = 0` |
| [gemm_128x256x64.ptx](gemm_128x256x64.ptx) | Persistent warp-specialized TMA with double-buffered BF16 stores | — |
| [gemm_128x256x128.ptx](gemm_128x256x128.ptx) | 8 warps use `cp.async` for full 256-channel tiles | `M % 128 = 0`, `K % 128 = 0`, `N % 256 = 0` |
| [gemm_splitk_16x32x128.ptx](gemm_splitk_16x32x128.ptx) | Split-K over interleaved K128 panels, separate FP32 reduction | `K % 128 = 0`, `K ≥ 256`, `2 × output tiles ≤ SM count` |
| [gemm_splitk_16x64x128.ptx](gemm_splitk_16x64x128.ptx) | Split-K over K128 panels, 4-warp FP32 reducer | `K % 128 = 0`, `K ≥ 256`, `2 × output tiles ≤ SM count` |
| [gemm_splitk_64x64x128.ptx](gemm_splitk_64x64x128.ptx) | Split-K over K128 panels, 16-warp FP32 reducer | `K % 128 = 0`, `K ≥ 256`, `2 × output tiles ≤ SM count` |
| [gemm_streamk_128x128x128.ptx](gemm_streamk_128x128x128.ptx) | Fractional Stream-K, 3-stage TMA, scale after FP32 reduction | `K % 128 = 0` |
| [gemm_128x256x64_v2.ptx](gemm_128x256x64_v2.ptx) | Persistent TMA, groups of 32 tiles along M | — |
| [gemm_streamk_128x256x64.ptx](gemm_streamk_128x256x64.ptx) | Hybrid Stream-K, full CTA waves then a split tail, groups of 8 tiles along M | `K % 64 = 0` |

## M bucketing

Exact `M×K×N` matches in this device’s `autotuned_shapes` take priority. [manifest.json](manifest.json) defines `buckets` for reuse (`37 → 48`, capped at `16384`). Round M up for selection only. If no compatible choice exists, tune or use the default when tuning is disabled.

The optional `ordered_k` profile in [manifest.json](manifest.json) limits saved and measured choices to full-K kernels for DFlash.
