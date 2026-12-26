# RMSNorm and MXFP8 quantization · SM120a

## Operation

One E8M0 scale per 32 values, stored in the [dense kernel](../a8w8_dense_mxfp8/README.md) lane order. Only the scale storage rounds M up to 128.

`z = x + residual`, `h = z / sqrt(mean(z²) + ε)`, `s = 2^max(ceil(log2(amax(abs(y)) / 448)), -30)`, `q = E4M3(y / s)`.

Standard RMSNorm uses `y = BF16(BF16(h) × weight)`. Unit offset uses `y = BF16(h × (1 + weight))`. Without a residual, `z = x`. With a residual the kernel also returns `BF16(z)`.

## Constraints

- Contiguous BF16 X and optional residual `[..., K]`, BF16 weight `[K]`, positive ε, 16-byte aligned.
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
| [rmsnorm_act_quant_1x8192_v4.ptx](rmsnorm_act_quant_1x8192_v4.ptx) | 256 | 8192 | 4 CTAs per row, distributed warp reductions for M = 2…32 |
| [rmsnorm_act_quant_1x8192_v5.ptx](rmsnorm_act_quant_1x8192_v5.ptx) | 128 | 8192 | 8 CTAs per row, distributed warp reductions for M = 2…32 |
| [rmsnorm_act_quant_1x8192_v6.ptx](rmsnorm_act_quant_1x8192_v6.ptx) | 512 | 8192 | Ordered FP32 reduction for one row, 2048 ≤ K ≤ 8192 |

All tiles mask K tails. Four entries support standard and unit-offset weights with or without residual addition.
Extra CTAs fill only the missing scale rows in the final W64 panel.

## M bucketing

[manifest.json](manifest.json) checks exact device entries before rounding M up for selection. Single-row overrides preserve the FP32 addition order at the validated widths. Other saved choices use 16-layer max timings. A miss times eligible kernels or uses a compatible default when tuning is disabled.
