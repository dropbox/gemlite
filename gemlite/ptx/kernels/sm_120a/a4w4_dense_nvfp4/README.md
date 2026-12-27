# A4W4 NVFP4 matmul · SM120a

## Operation

E2M1 matmul with weights packed in 64-channel panels and FP32 accumulation. Each group `g` of 16 K values has separate E4M3 activation and weight scales.

`Y[m,n] = BF16(α × Σ_g (sA[m,g] × sW[n,g] × dot(A[m,g], W[n,g])))`

For global [activation](../act_quant_nvfp4/README.md) and weight multipliers `a` and `w`, use `α = (1/w) × (1/a)`.

## Tensor layout

Layout `gemlite_nvfp4_w64_lane4`. `L` is the original input width and `K` is the padded width.

| Tensor | Layer packer input | GEMM storage |
|---|---|---|
| Weights `W` | E2M1 codes `[N, L]` or packed bytes `[N, L/2]` | `uint8 [K/128, N/64, 4096]` |
| Weight scales `sW` | E4M3 `[N, ceil(L/16)]` | E4M3 `[K/128, N/64, 512]` |

- Each tile covers 64 channels and 128 K values. In channel `r = n % 64`, 16-byte chunk `v` goes to slot `v XOR ((r // 2) % 4)` within the 64-byte row.
- View each scale tile as `[8, 4, 2, 8]`. Channel `r` maps to `[r % 8, (r // 8) % 4, r // 32]` followed by its eight consecutive scales.
- `A` is row-major `uint8 [M, K/2]`. Both `A` and `W` store even K indices in the low nibble. `sA` is row-major E4M3 `[M, K/16]` or `[round_up(M, 16), K/16]`. `α` is one FP32 scalar.

For direct `ptx.prepare_weights` calls with padded row-major tensors, pass `W.T` (packed bytes) and `sW.T.contiguous().T`. The layer packer creates these views automatically.

## Constraints

- GemLite zero-pads K to `K % 256 = 0`. N must already satisfy `N % 64 = 0`.
- Any positive M unless restricted below. Use 16-byte aligned buffers. Each matrix must have fewer than 2³¹ elements.

## PTX files

| PTX (M×N×K tile) | Implementation | Extra constraints |
|---|---|---|
| [gemv_1x16x128_v1.ptx](gemv_1x16x128_v1.ptx) | 16 warps reduce K across all 16 channels with DP4A | `M = 1` |
| [gemv_1x16x128_v2.ptx](gemv_1x16x128_v2.ptx) | Two 8-warp groups each reduce 8 channels with DP4A | `M = 1` |
| [gemv_2x16x128.ptx](gemv_2x16x128.ptx) | 16 warps share weights across two DP4A rows | `M = 2` |
| [gemv_2x32x128.ptx](gemv_2x32x128.ptx) | 16 warps share weights for two rows of 32 DP4A outputs | `M = 2` |
| [gemm_1x32x128.ptx](gemm_1x32x128.ptx) | One warp issues FP4 MMA for a single row | `M = 1` |
| [gemm_2x32x128.ptx](gemm_2x32x128.ptx) | One warp reuses weights for two FP4 MMA rows | `M = 2` |
| [gemm_8x32x128.ptx](gemm_8x32x128.ptx) | One warp stages two 16-channel fragments with `cp.async` | — |
| [gemm_16x32x128.ptx](gemm_16x32x128.ptx) | One warp, `cp.async`, weight reuse across two 8-row fragments | — |
| [gemm_16x64x128.ptx](gemm_16x64x128.ptx) | One warp reuses activations across 64 channels | — |
| [gemm_32x32x128.ptx](gemm_32x32x128.ptx) | Two warps share weights and compute 16 rows each | — |
| [gemm_32x64x128.ptx](gemm_32x64x128.ptx) | Two warps share a 64-channel panel and compute 16 rows each | — |
| [gemm_64x128x128.ptx](gemm_64x128x128.ptx) | 2-stage TMA, one issuer, 4 compute warps | `N % 128 = 0` |
| [gemm_64x64x256.ptx](gemm_64x64x256.ptx) | 4-stage TMA, one producer warp feeds 4 compute warps | — |
| [gemm_64x128x256.ptx](gemm_64x128x256.ptx) | 3-stage TMA, one producer warp feeds 8 compute warps | `N % 128 = 0` |
| [gemm_streamk_128x128x128.ptx](gemm_streamk_128x128x128.ptx) | Persistent Stream-K with 3 TMA stages. Split tiles use an in-kernel FP32 sum when tiles ≥ workers and a separate reducer otherwise. | `N % 128 = 0` |
| [gemm_streamk_128x256x128.ptx](gemm_streamk_128x256x128.ptx) | Persistent Stream-K with register redistribution and double-buffered BF16 stores | `N % 256 = 0` |
| [gemm_128x128x128_v1.ptx](gemm_128x128x128_v1.ptx) | 2-stage TMA, 4 compute warps also issue A and W copies | `N % 128 = 0` |
| [gemm_128x128x128_v2.ptx](gemm_128x128x128_v2.ptx) | 5-stage TMA, one producer warp feeds 8 compute warps | `N % 128 = 0` |
| [gemm_128x256x128_v1.ptx](gemm_128x256x128_v1.ptx) | 3-stage TMA, 8 compute warps issue their own copies | `N % 256 = 0` |
| [gemm_128x256x128_v2.ptx](gemm_128x256x128_v2.ptx) | Persistent warp-specialized TMA, M first for weight reuse | `N % 256 = 0` |
| [gemm_128x256x128_v3.ptx](gemm_128x256x128_v3.ptx) | Persistent warp-specialized TMA, N first for activation reuse | `N % 256 = 0` |
| [gemm_splitk_8x32x128.ptx](gemm_splitk_8x32x128.ptx) | 4-way Split-K, 8-row FP32 reduction in shared memory | `K ≥ 512` |
| [gemm_splitk_16x32x128.ptx](gemm_splitk_16x32x128.ptx) | 4-way Split-K, 16-row FP32 reduction in shared memory | `K ≥ 512` |
| [gemm_streamk_128x128x128_v2.ptx](gemm_streamk_128x128x128_v2.ptx) | Hybrid Stream-K, full CTA waves then a split tail, groups of 64 tiles along N | `N % 128 = 0` |
| [gemm_streamk_128x256x128_v2.ptx](gemm_streamk_128x256x128_v2.ptx) | Hybrid Stream-K, groups of 8 tiles along N, three K256 pairs per consumer loop | `N % 256 = 0` |
| [gemm_128x128x256.ptx](gemm_128x128x256.ptx) | Persistent two-stage TMA, full K reduction with one final scale | `N % 128 = 0` |

## M bucketing

Exact `M×K×N` matches in this device’s `autotuned_shapes` take priority. [manifest.json](manifest.json) defines `buckets` for reuse (`37 → 48`, capped at `16384`). Round M up for selection only. If no compatible choice exists, tune or use the default when tuning is disabled.

The optional `ordered_k` profile in [manifest.json](manifest.json) limits saved and measured choices to full-K kernels for DFlash.
