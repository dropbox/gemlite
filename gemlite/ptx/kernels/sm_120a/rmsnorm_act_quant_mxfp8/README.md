# RMSNorm and MXFP8 quantization · SM120a

## Operation

One E8M0 scale per 32 values, stored in the [dense kernel](../a8w8_dense_mxfp8/README.md) lane order.

`z = x + residual`, `h = z / sqrt(mean(z²) + ε)`, `s = 2^max(ceil(log2(amax(abs(y)) / 448)), -30)`, `q = E4M3(y / s)`.

Standard RMSNorm uses `y = BF16(BF16(h) × weight)`. Unit offset uses `y = BF16(h × (1 + weight))`. Without a residual, `z = x`. With a residual the kernel also returns `BF16(z)`.

## Tensor layout

- `X` and the optional residual are BF16 `[..., K]`. The BF16 norm weight `[K]` is shared by all `M` rows.
- `q` is row-major `E4M3 [..., K]`.
- `s` stores E8M0 bytes in `[K/32, P]`, one plane per group of 32 K values. `P = round_up(M, 128)`. Each 128-row panel uses `[16, 2, 4]` order. Row `r = m % 128` maps to `[r % 16, (r // 16) % 2, r // 32]`. Padded rows use byte `127` (scale 1).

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
| [rmsnorm_act_quant_1x8192_v4.ptx](rmsnorm_act_quant_1x8192_v4.ptx) | 256 | 8192 | 4 CTAs per row, distributed warp reductions for M = 2…32 |
| [rmsnorm_act_quant_1x8192_v5.ptx](rmsnorm_act_quant_1x8192_v5.ptx) | 128 | 8192 | 8 CTAs per row, distributed warp reductions for M = 2…32 |
| [rmsnorm_act_quant_1x8192_v6.ptx](rmsnorm_act_quant_1x8192_v6.ptx) | 512 | 8192 | Ordered FP32 reduction for one row, 2048 ≤ K ≤ 8192 |

All tiles mask K tails. Four entries support standard and unit-offset weights with or without residual addition.
Extra CTAs fill unused scale rows in the last 128-row panel.

## M bucketing

[manifest.json](manifest.json) checks exact device entries before rounding M up for selection. Single-row overrides preserve the FP32 addition order at the validated widths. Other saved choices use 16-layer max timings. A miss times eligible kernels or uses a compatible default when tuning is disabled.
