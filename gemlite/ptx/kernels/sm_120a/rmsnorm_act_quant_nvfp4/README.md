# RMSNorm and NVFP4 quantization · SM120a

## Operation

Packed E2M1 pairs and one E4M3 scale per 16 values. Use the positive FP32 checkpoint multiplier `g`. The GEMM applies alpha once.

`z = x + residual`, `h = z / sqrt(mean(z²) + ε)`, `s = E4M3(min(amax(abs(y)) × g / 6, 448))`, `q = E2M1(y / max(s / g, 1e-6))`.

Standard RMSNorm uses `y = BF16(BF16(h) × weight)`. Unit offset uses `y = BF16(h × (1 + weight))`. Without a residual, `z = x`. With a residual the kernel also returns `BF16(z)`.

## Tensor layout

- `X` and the optional residual are BF16 `[..., K]`. The BF16 norm weight `[K]` is shared by all `M` rows.
- `q` is row-major `uint8 [..., K/2]`. Each byte holds two E2M1 values, even K index in the low nibble.
- `s` is row-major E4M3 `[M, K/16]` with no extra rows. `g` is a single FP32 multiplier.

## Constraints

- Use contiguous, 16-byte aligned tensors and positive ε.
- `K % 256 = 0`, `0 < K ≤ 32768`, fewer than 2³¹ input elements.

## PTX files

| PTX | Threads per CTA | Max K | Schedule |
|---|---:|---:|---|
| [rmsnorm_act_quant_1x4096.ptx](rmsnorm_act_quant_1x4096.ptx) | 128 | 4096 | GemLite Triton, one CTA per row |
| [rmsnorm_act_quant_1x8192_v1.ptx](rmsnorm_act_quant_1x8192_v1.ptx) | 256 | 8192 | GemLite Triton, one CTA per row |
| [rmsnorm_act_quant_1x8192_v2.ptx](rmsnorm_act_quant_1x8192_v2.ptx) | 512 | 8192 | GemLite Triton, one CTA per row |
| [rmsnorm_act_quant_1x16384.ptx](rmsnorm_act_quant_1x16384.ptx) | 512 | 16384 | GemLite Triton, one CTA per row |
| [rmsnorm_act_quant_1x32768.ptx](rmsnorm_act_quant_1x32768.ptx) | 1024 | 32768 | GemLite Triton, one CTA per row |
| [rmsnorm_act_quant_1x8192_v3.ptx](rmsnorm_act_quant_1x8192_v3.ptx) | 1024 | 8192 | One CTA, eight contiguous elements per lane |
| [rmsnorm_act_quant_1x8192_v4.ptx](rmsnorm_act_quant_1x8192_v4.ptx) | 128 | 8192 | 8 CTAs per row, distributed warp reductions for M = 2…32 |
| [rmsnorm_act_quant_1x8192_v5.ptx](rmsnorm_act_quant_1x8192_v5.ptx) | 512 | 8192 | Ordered FP32 reduction for one row, 2048 ≤ K ≤ 8192 |

All tiles mask K tails. Four entries support standard and unit-offset weights with or without residual addition.

## M bucketing

[manifest.json](manifest.json) checks exact device entries before rounding M up for selection. Single-row overrides preserve the FP32 addition order at the validated widths. Other saved choices use 16-layer max timings. A miss times eligible kernels or uses a compatible default when tuning is disabled.
