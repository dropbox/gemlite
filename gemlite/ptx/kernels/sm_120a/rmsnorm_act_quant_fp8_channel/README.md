# RMSNorm and FP8 channel quantization · SM120a

## Operation

The kernel normalizes each BF16 row, then quantizes it to E4M3 with one FP32 scale per row.

`z = x + residual`, `h = z / sqrt(mean(z²) + ε)`, `s = max(amax(abs(u)) / 448, floor)`, `q = E4M3(y / s)`.

Standard RMSNorm uses `u = y = BF16(BF16(h) × weight)` and `floor = 1e-6`. With a unit offset, compute `u = h × (1 + weight)` in FP32 for the row maximum, then use `y = BF16(u)` for conversion and `floor = 1 / (512 × 448)`. Without a residual, `z = x`. With a residual the kernel also returns `BF16(z)`.

## Tensor layout

- `X` and the optional residual are BF16 `[..., K]`. The BF16 norm weight `[K]` is shared by all `M` rows.
- `q` is row-major `E4M3 [..., K]`.
- `s` is FP32 `[M, 1]`, one scale per row.

## Constraints

- Use contiguous, 16-byte aligned tensors and positive ε.
- `K % 32 = 0`, `0 < K ≤ 32768`, fewer than 2³¹ input elements.

## PTX files

| PTX | Threads per CTA | Max K | Schedule |
|---|---:|---:|---|
| [rmsnorm_act_quant_1x4096.ptx](rmsnorm_act_quant_1x4096.ptx) | 128 | 4096 | GemLite Triton, one CTA per row |
| [rmsnorm_act_quant_1x8192_v1.ptx](rmsnorm_act_quant_1x8192_v1.ptx) | 256 | 8192 | GemLite Triton, one CTA per row |
| [rmsnorm_act_quant_1x8192_v2.ptx](rmsnorm_act_quant_1x8192_v2.ptx) | 512 | 8192 | GemLite Triton, one CTA per row |
| [rmsnorm_act_quant_1x16384.ptx](rmsnorm_act_quant_1x16384.ptx) | 512 | 16384 | GemLite Triton, one CTA per row |
| [rmsnorm_act_quant_1x32768.ptx](rmsnorm_act_quant_1x32768.ptx) | 1024 | 32768 | GemLite Triton, one CTA per row |
| [rmsnorm_act_quant_1x8192_v3.ptx](rmsnorm_act_quant_1x8192_v3.ptx) | 1024 | 8192 | One CTA, eight contiguous elements per lane |
| [rmsnorm_act_quant_1x8192_v4.ptx](rmsnorm_act_quant_1x8192_v4.ptx) | 512 | 8192 | Ordered FP32 reduction for one row, 2048 ≤ K ≤ 8192 |
| [rmsnorm_act_quant_1x8192_v5.ptx](rmsnorm_act_quant_1x8192_v5.ptx) | 128 | 8192 | Eight CTAs per row, 2 ≤ M ≤ 16, 6656 ≤ K ≤ 8192. Cluster reductions for sum of squares and row maximum |

All tiles mask K tails. Four entries support standard and unit-offset weights with or without residual addition.

## M bucketing

[manifest.json](manifest.json) checks exact device entries before rounding M up for selection. Single-row overrides preserve the FP32 addition order at the validated widths. At K = 6656, the eight-CTA kernel replaces v3 for residual addition with unit offset at M = 2, 4 and 8. Both use the same FP32 reduction order. Other saved choices use 16-layer max timings. A miss times eligible kernels or uses a compatible default when tuning is disabled.
