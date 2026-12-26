# A4W4 MXFP4 matmul · SM120a

## Operation

E2M1 matmul with weights packed in 64-channel panels and FP32 accumulation. Each group `g` of 32 K values has separate E8M0 [activation](../act_quant_mxfp4/README.md) and weight scales.

`Y[m,n] = BF16(Σ_g (sA[m,g] × sW[n,g] × dot(A[m,g], W[n,g])))`

## Constraints

- GemLite zero-pads K to `K % 64 = 0`. N must already satisfy `N % 64 = 0`.
- Any positive M unless restricted below. Use 16-byte aligned buffers. Each matrix must have fewer than 2³¹ elements.

## PTX files

| PTX (M×N×K tile) | Implementation | Extra constraints |
|---|---|---|
| [gemv_1x8x128.ptx](gemv_1x8x128.ptx) | 8 warps share K with DP4A and a separate K64 tail | `M = 1` |
| [gemv_1x16x128_v1.ptx](gemv_1x16x128_v1.ptx) | 16 warps reduce all 16 channels with DP4A | `M = 1` |
| [gemv_1x16x128_v2.ptx](gemv_1x16x128_v2.ptx) | Two 8-warp groups each reduce 8 channels with DP4A | `M = 1` |
| [gemv_2x32x128.ptx](gemv_2x32x128.ptx) | 16 warps share weight loads across two DP4A rows | `M = 2` |
| [gemm_8x32x128.ptx](gemm_8x32x128.ptx) | One warp pipelines two 16-channel fragments with `cp.async` | — |
| [gemm_16x32x128.ptx](gemm_16x32x128.ptx) | One warp, `cp.async`, weight reuse across two 8-row fragments | — |
| [gemm_32x64x128.ptx](gemm_32x64x128.ptx) | Two warps share a 64-channel panel and load scale pairs | — |
| [gemm_32x128x256.ptx](gemm_32x128x256.ptx) | 3-stage TMA, one producer feeds 4 compute warps, K64 tails | — |
| [gemm_64x64x128.ptx](gemm_64x64x128.ptx) | 5-stage TMA, one producer warp feeds 2 compute warps | `K % 128 = 0` |
| [gemm_64x64x256.ptx](gemm_64x64x256.ptx) | 4-stage TMA, 4 compute warps with register redistribution | `K % 256 = 0` |
| [gemm_64x128x128.ptx](gemm_64x128x128.ptx) | 2-stage TMA, one issuer, 4 compute warps | `K % 128 = 0`, `N % 128 = 0` |
| [gemm_64x128x256.ptx](gemm_64x128x256.ptx) | 3-stage TMA, 8 compute warps, compact final panel | — |
| [gemm_128x64x128_v2.ptx](gemm_128x64x128_v2.ptx) | 7-stage TMA, one producer warp feeds 4 compute warps | `K % 128 = 0` |
| [gemm_128x128x128_v1.ptx](gemm_128x128x128_v1.ptx) | 2-stage TMA, 4 compute warps also issue data and scale copies | `K % 128 = 0`, `N % 128 = 0` |
| [gemm_128x128x128_v2.ptx](gemm_128x128x128_v2.ptx) | 5-stage TMA, one producer warp feeds 8 compute warps | `K % 128 = 0`, `N % 128 = 0` |
| [gemm_128x128x128_v3.ptx](gemm_128x128x128_v3.ptx) | 2-stage TMA, 4 warps, packed scale loads and a K64 tail | `N % 128 = 0` |
| [gemm_128x128x256.ptx](gemm_128x128x256.ptx) | 2-stage TMA, 8 compute warps, two K128 panels per stage | `K % 256 = 0` |
| [gemm_128x128x256_v2.ptx](gemm_128x128x256_v2.ptx) | 2-stage TMA, 4 producer lanes, compact final panel | — |
| [gemm_128x256x128_v2.ptx](gemm_128x256x128_v2.ptx) | Persistent warp-specialized TMA, M first for weight reuse | `N % 256 = 0` |
| [gemm_128x256x128_v3.ptx](gemm_128x256x128_v3.ptx) | Persistent warp-specialized TMA, N first for activation reuse | — |
| [gemm_splitk_8x32x128.ptx](gemm_splitk_8x32x128.ptx) | 4-way Split-K, 8-row FP32 reduction in shared memory | `K ≥ 512` |
| [gemm_splitk_16x32x128.ptx](gemm_splitk_16x32x128.ptx) | 4-way Split-K, 16-row FP32 reduction in shared memory | `K ≥ 512` |
| [gemm_splitk_64x64x256.ptx](gemm_splitk_64x64x256.ptx) | 4-stage TMA, 2 or 4 blocks per tile, separate FP32 reduction | `K % 256 = 0`, `K ≥ 512`, `2 × output tiles ≤ SM count` |
| [gemm_streamk_128x128x128.ptx](gemm_streamk_128x128x128.ptx) | Fractional Stream-K, continuous 3-stage TMA ring | — |
| [gemm_streamk_128x256x128.ptx](gemm_streamk_128x256x128.ptx) | Warp-specialized TMA, fractional Stream-K and FP32 reduction | `N % 256 = 0` |

## M bucketing

Exact `M×K×N` matches in this device’s `autotuned_shapes` take priority. [manifest.json](manifest.json) defines `buckets` for reuse (`37 → 48`, capped at `16384`). Round M up for selection only. If no compatible choice exists, tune or use the default when tuning is disabled.
