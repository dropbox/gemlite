# GemLite PTX on SM120a

[Supported GPUs](manifest.json) · [GEMM benchmarks](#gemm-benchmarks) · [Glimmer 1.5 30B](#glimmer-15-30b) · [Gemma 4 31B](#gemma-4-31b) · [vLLM commands](#reproduce-the-vllm-runs)

## Kernel cards

| Format | GEMM | Activation quantization | Fused RMSNorm + quantization |
| --- | --- | --- | --- |
| A4W4 NVFP4 | [GEMM](a4w4_dense_nvfp4/README.md) | [Quantize](act_quant_nvfp4/README.md) | [RMSNorm + quantize](rmsnorm_act_quant_nvfp4/README.md) |
| A4W4 MXFP4 | [GEMM](a4w4_dense_mxfp4/README.md) | [Quantize](act_quant_mxfp4/README.md) | [RMSNorm + quantize](rmsnorm_act_quant_mxfp4/README.md) |
| A8W8 MXFP8 | [GEMM](a8w8_dense_mxfp8/README.md) | [Quantize](act_quant_mxfp8/README.md) | [RMSNorm + quantize](rmsnorm_act_quant_mxfp8/README.md) |
| A8W8 block FP8 | [GEMM](a8w8_dense_block_fp8/README.md) | [Quantize](act_quant_fp8_block/README.md) | [RMSNorm + quantize](rmsnorm_act_quant_fp8_block/README.md) |
| A8W8 channel FP8 | [GEMM](a8w8_dense_channel_fp8/README.md) | [Quantize](act_quant_fp8_channel/README.md) | [RMSNorm + quantize](rmsnorm_act_quant_fp8_channel/README.md) |

## Benchmark setup

- NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB), driver `580.95.05`, one GPU per run.
- GemLite `0.7.0`, PyTorch `2.14.0`, CUDA `13.0`, vLLM `0.36.0rc1.dev592+g3b8085b64`, FlashInfer `0.7.7`, CUTLASS `4.5.0`, Humming `0.1.21.post1`.

## GEMM benchmarks

We timed GEMM on prequantized inputs using a 16-layer CUDA graph with distinct buffers per layer.
Each cell shows **CUTLASS time / GemLite PTX time**. Values above 1× favor GemLite.

Rows show the projection and K × N. Columns show M, the number of input rows. The matrices cover Glimmer 1.5 30B, Gemma 4 31B and two square shapes.

<details>
<summary>A4W4 NVFP4 · FlashInfer CUTLASS</summary>

| Projection | K×N | M=1 | M=2 | M=4 | M=8 | M=13 | M=16 | M=24 | M=32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.19× | 1.16× | 1.18× | 1.17× | 1.18× | 1.17× | 1.11× | 1.11× |
| Glimmer Q | 6656×4096 | 1.21× | 1.17× | 1.22× | 1.20× | 1.19× | 1.20× | 1.11× | 1.09× |
| Glimmer K/V | 6656×256 | **3.13×** | **2.91×** | **2.90×** | **2.71×** | **2.71×** | **2.71×** | **2.72×** | **2.56×** |
| Glimmer O | 4096×6656 | 1.12× | 1.10× | 1.12× | 1.08× | 1.08× | 1.06× | 1.03× | 1.03× |
| Glimmer gate/up | 6656×39936 | 1.02× | 1.02× | 1.02× | 1.02× | 1.01× | 1.02× | 1.02× | 1.02× |
| Glimmer down | 19968×6656 | 1.09× | 1.08× | 1.08× | 1.08× | 1.08× | 1.09× | 1.06× | 1.07× |
| Gemma sliding QKV | 5376×16384 | 1.04× | 1.04× | 1.05× | 1.05× | 1.04× | 1.04× | 1.03× | 1.00× |
| Gemma sliding O | 8192×5376 | 1.10× | 1.09× | 1.09× | 1.08× | 1.09× | 1.09× | 1.05× | 1.04× |
| Gemma full QKV | 5376×20480 | 1.02× | 1.03× | 1.04× | 1.04× | 1.03× | 1.04× | 1.03× | 1.02× |
| Gemma full O | 16384×5376 | 1.07× | 1.06× | 1.06× | 1.06× | 1.06× | 1.06× | 1.03× | 1.03× |
| Gemma gate/up | 5376×43008 | 1.02× | 1.02× | 1.02× | 1.02× | 1.02× | 1.02× | 1.02× | 1.02× |
| Gemma down | 21504×5376 | 1.13× | 1.12× | 1.13× | 1.12× | 1.12× | 1.12× | 1.11× | 1.11× |
| Square 8K | 8192×8192 | 1.06× | 1.05× | 1.05× | 1.04× | 1.05× | 1.05× | 1.02× | 1.02× |
| Square 16K | 16384×16384 | 1.02× | 1.01× | 1.02× | 1.02× | 1.01× | 1.01× | 1.00× | 0.99× |

| Projection | K×N | M=64 | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.05× | 1.05× | 1.07× | 1.00× | 1.02× | 0.96× | 0.97× | 0.95× | 1.01× |
| Glimmer Q | 6656×4096 | 1.04× | 1.08× | 1.08× | 1.00× | 0.97× | 0.97× | 1.02× | 1.00× | 1.02× |
| Glimmer K/V | 6656×256 | **2.50×** | **2.24×** | 1.84× | 1.23× | 1.05× | 1.21× | 0.98× | 1.04× | 1.02× |
| Glimmer O | 4096×6656 | 1.03× | 1.05× | 1.03× | 1.02× | 0.90× | 0.96× | 1.00× | 1.02× | 1.02× |
| Glimmer gate/up | 6656×39936 | 1.03× | 1.04× | 1.04× | 0.94× | 1.03× | 1.02× | 1.02× | 1.02× | 1.01× |
| Glimmer down | 19968×6656 | 1.07× | 1.10× | 1.02× | 0.99× | 0.99× | 0.97× | 0.97× | 1.02× | 1.01× |
| Gemma sliding QKV | 5376×16384 | 1.05× | 1.03× | 1.06× | 0.97× | 1.02× | 1.02× | 1.02× | 1.02× | 1.02× |
| Gemma sliding O | 8192×5376 | 1.02× | 1.07× | 1.05× | 0.99× | 1.02× | 1.02× | 1.02× | 0.96× | 1.01× |
| Gemma full QKV | 5376×20480 | 1.02× | 1.04× | 1.06× | 1.04× | 0.96× | 1.02× | 1.02× | 1.02× | 1.02× |
| Gemma full O | 16384×5376 | 1.03× | 1.03× | 1.02× | 0.99× | 1.02× | 1.02× | 1.02× | 0.96× | 0.99× |
| Gemma gate/up | 5376×43008 | 1.03× | 1.04× | 1.04× | 1.03× | 1.00× | 1.02× | 1.03× | 1.02× | 1.02× |
| Gemma down | 21504×5376 | 1.09× | 1.13× | 1.04× | 0.98× | 1.01× | 1.01× | 1.02× | 0.94× | 0.99× |
| Square 8K | 8192×8192 | 0.99× | 1.01× | 1.03× | 0.95× | 0.97× | 1.02× | 1.00× | 1.02× | 1.02× |
| Square 16K | 16384×16384 | 0.98× | 1.00× | 1.02× | 0.99× | 1.02× | 0.99× | 1.02× | 1.02× | 1.11× |

</details>

<details>
<summary>A4W4 MXFP4 · CUTLASS C++</summary>

| Projection | K×N | M=1 | M=2 | M=4 | M=8 | M=13 | M=16 | M=24 | M=32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.19× | 1.14× | 1.18× | 1.17× | 1.17× | 1.18× | 1.12× | 1.11× |
| Glimmer Q | 6656×4096 | 1.22× | 1.16× | 1.20× | 1.20× | 1.18× | 1.20× | 1.13× | 1.09× |
| Glimmer K/V | 6656×256 | **3.49×** | **3.23×** | **3.13×** | **2.90×** | **2.91×** | **2.91×** | **2.90×** | **2.77×** |
| Glimmer O | 4096×6656 | 1.12× | 1.12× | 1.11× | 1.11× | 1.08× | 1.08× | 1.07× | 1.06× |
| Glimmer gate/up | 6656×39936 | 1.04× | 1.02× | 1.03× | 1.03× | 1.03× | 1.02× | 1.03× | 1.03× |
| Glimmer down | 19968×6656 | 1.08× | 1.08× | 1.08× | 1.07× | 1.07× | 1.07× | 1.08× | 1.08× |
| Gemma sliding QKV | 5376×16384 | 1.06× | 1.06× | 1.06× | 1.06× | 1.06× | 1.05× | 1.03× | 1.03× |
| Gemma sliding O | 8192×5376 | 1.10× | 1.11× | 1.10× | 1.09× | 1.09× | 1.09× | 1.06× | 1.05× |
| Gemma full QKV | 5376×20480 | 1.03× | 1.04× | 1.05× | 1.05× | 1.04× | 1.04× | 1.04× | 1.03× |
| Gemma full O | 16384×5376 | 1.06× | 1.06× | 1.06× | 1.05× | 1.05× | 1.05× | 1.03× | 1.03× |
| Gemma gate/up | 5376×43008 | 1.03× | 1.03× | 1.03× | 1.03× | 1.03× | 1.02× | 1.03× | 1.03× |
| Gemma down | 21504×5376 | 1.11× | 1.10× | 1.11× | 1.10× | 1.11× | 1.11× | 1.10× | 1.09× |
| Square 8K | 8192×8192 | 1.06× | 1.07× | 1.06× | 1.06× | 1.04× | 1.05× | 1.03× | 1.03× |
| Square 16K | 16384×16384 | 1.03× | 1.02× | 1.03× | 1.02× | 1.02× | 1.02× | 1.01× | 1.00× |

| Projection | K×N | M=64 | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.12× | 1.08× | 1.09× | 1.10× | 1.07× | 1.02× | 1.05× | 1.01× | 1.07× |
| Glimmer Q | 6656×4096 | 1.04× | 1.11× | 1.07× | 1.09× | 1.03× | 1.06× | 1.08× | 1.07× | 1.09× |
| Glimmer K/V | 6656×256 | **2.74×** | **2.29×** | 1.85× | 1.53× | 1.31× | 1.27× | 1.01× | 1.08× | 1.06× |
| Glimmer O | 4096×6656 | 1.07× | 1.06× | 1.12× | 1.11× | 1.01× | 1.06× | 1.08× | 1.08× | 1.09× |
| Glimmer gate/up | 6656×39936 | 1.04× | 1.06× | 1.07× | 1.04× | 1.09× | 1.08× | 1.09× | 1.09× | 1.09× |
| Glimmer down | 19968×6656 | 1.08× | 1.13× | 1.00× | 1.05× | 1.03× | 1.02× | 1.01× | 1.06× | 1.05× |
| Gemma sliding QKV | 5376×16384 | 1.02× | 1.05× | 1.07× | 1.06× | 1.08× | 1.09× | 1.08× | 1.09× | 1.09× |
| Gemma sliding O | 8192×5376 | 1.07× | 1.02× | 1.04× | 1.08× | 1.06× | 1.08× | 1.08× | 1.02× | 1.07× |
| Gemma full QKV | 5376×20480 | 1.03× | 1.03× | 1.09× | 1.09× | 1.06× | 1.08× | 1.08× | 1.09× | 1.09× |
| Gemma full O | 16384×5376 | 1.05× | 1.03× | 1.03× | 1.06× | 1.05× | 1.05× | 1.06× | 1.01× | 1.04× |
| Gemma gate/up | 5376×43008 | 1.05× | 1.05× | 1.06× | 1.09× | 1.05× | 1.09× | 1.09× | 1.09× | 1.08× |
| Gemma down | 21504×5376 | 1.10× | 1.08× | 1.06× | 1.07× | 1.05× | 1.05× | 1.06× | 0.98× | 1.03× |
| Square 8K | 8192×8192 | 1.03× | 1.03× | 1.06× | 1.00× | 1.06× | 1.08× | 1.06× | 1.08× | 1.08× |
| Square 16K | 16384×16384 | 1.00× | 1.01× | 1.01× | 1.04× | 1.06× | 1.03× | 1.07× | 1.06× | 1.15× |

</details>

<details>
<summary>A8W8 MXFP8 · FlashInfer CUTLASS</summary>

| Projection | K×N | M=1 | M=2 | M=4 | M=8 | M=13 | M=16 | M=24 | M=32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.07× | 1.08× | 1.08× | 1.07× | 1.13× | 1.09× | 1.06× | 1.06× |
| Glimmer Q | 6656×4096 | 1.14× | 1.05× | 1.03× | 1.04× | 1.14× | 1.05× | 1.07× | 1.06× |
| Glimmer K/V | 6656×256 | **3.87×** | **3.51×** | **2.93×** | **2.76×** | **2.74×** | **2.75×** | **2.73×** | **2.67×** |
| Glimmer O | 4096×6656 | 1.06× | 1.05× | 1.05× | 1.03× | 1.04× | 1.04× | 1.04× | 1.04× |
| Glimmer gate/up | 6656×39936 | 1.03× | 1.04× | 1.04× | 1.04× | 1.03× | 1.03× | 1.03× | 1.03× |
| Glimmer down | 19968×6656 | 1.06× | 1.07× | 1.06× | 1.07× | 1.06× | 1.06× | 1.06× | 1.06× |
| Gemma sliding QKV | 5376×16384 | 1.05× | 1.04× | 1.05× | 1.05× | 1.05× | 1.04× | 1.04× | 1.03× |
| Gemma sliding O | 8192×5376 | 1.05× | 1.06× | 1.05× | 1.04× | 1.04× | 1.02× | 1.02× | 1.02× |
| Gemma full QKV | 5376×20480 | 1.04× | 1.02× | 1.04× | 1.04× | 1.04× | 1.03× | 1.03× | 1.03× |
| Gemma full O | 16384×5376 | 1.03× | 1.03× | 1.03× | 1.01× | 1.00× | 1.00× | 1.01× | 1.01× |
| Gemma gate/up | 5376×43008 | 1.03× | 1.03× | 1.03× | 1.03× | 1.03× | 1.03× | 1.03× | 1.03× |
| Gemma down | 21504×5376 | 1.12× | 1.13× | 1.12× | 1.12× | 1.11× | 1.11× | 1.12× | 1.12× |
| Square 8K | 8192×8192 | 1.02× | 1.01× | 1.03× | 1.02× | 1.02× | 1.01× | 0.99× | 1.01× |
| Square 16K | 16384×16384 | 1.01× | 1.01× | 1.01× | 1.00× | 1.00× | 1.00× | 1.00× | 0.99× |

| Projection | K×N | M=64 | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.09× | 1.05× | 1.04× | 1.02× | 1.12× | 1.14× | 1.02× | 1.07× | 1.12× |
| Glimmer Q | 6656×4096 | 1.08× | 1.08× | 1.02× | 1.00× | 1.16× | 1.05× | 1.14× | 1.09× | 1.15× |
| Glimmer K/V | 6656×256 | **2.58×** | **2.15×** | 1.90× | 1.78× | 1.31× | 1.23× | 1.01× | 1.09× | 1.10× |
| Glimmer O | 4096×6656 | 1.04× | 1.04× | 1.03× | 1.13× | 1.00× | 1.02× | 1.04× | 1.11× | 1.11× |
| Glimmer gate/up | 6656×39936 | 1.04× | 1.07× | 1.13× | 1.08× | 1.12× | 1.11× | 1.13× | 1.13× | 1.14× |
| Glimmer down | 19968×6656 | 1.06× | 1.13× | 1.05× | 1.52× | 1.03× | 1.06× | 1.05× | 1.17× | 1.15× |
| Gemma sliding QKV | 5376×16384 | 1.03× | 1.08× | 1.13× | 1.06× | 1.12× | 1.08× | 1.14× | 1.14× | 1.13× |
| Gemma sliding O | 8192×5376 | 1.03× | 1.00× | 1.02× | 1.01× | 1.11× | 1.11× | 1.11× | 1.07× | 1.09× |
| Gemma full QKV | 5376×20480 | 1.02× | 1.05× | 1.20× | 1.12× | 1.04× | 1.13× | 1.13× | 1.12× | 1.13× |
| Gemma full O | 16384×5376 | 1.01× | 1.01× | 1.04× | 1.01× | 1.11× | 1.11× | 1.10× | 1.04× | 1.06× |
| Gemma gate/up | 5376×43008 | 1.04× | 1.04× | 1.14× | 1.10× | 1.08× | 1.11× | 1.13× | 1.13× | 1.13× |
| Gemma down | 21504×5376 | 1.11× | 1.08× | 1.13× | 1.05× | 1.14× | 1.14× | 1.10× | 1.07× | 1.10× |
| Square 8K | 8192×8192 | 1.01× | 1.02× | 1.01× | 1.18× | 1.07× | 1.11× | 1.06× | 1.12× | 1.11× |
| Square 16K | 16384×16384 | 0.99× | 1.01× | 1.12× | 1.10× | 1.10× | 1.05× | 1.11× | 1.12× | 1.49× |

</details>

<details>
<summary>A8W8 block FP8 · FlashInfer CUTLASS</summary>

| Projection | K×N | M=1 | M=2 | M=4 | M=8 | M=13 | M=16 | M=24 | M=32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.08× | 1.09× | 1.08× | 1.07× | 1.07× | 1.07× | 1.06× | 1.06× |
| Glimmer Q | 6656×4096 | 1.23× | 1.11× | 1.11× | 1.10× | 1.09× | 1.08× | 1.08× | 1.07× |
| Glimmer K/V | 6656×256 | **4.25×** | **4.12×** | **4.12×** | **3.99×** | **3.99×** | **3.99×** | **4.06×** | **4.02×** |
| Glimmer O | 4096×6656 | 1.20× | 1.15× | 1.16× | 1.15× | 1.18× | 1.18× | 1.03× | 1.12× |
| Glimmer gate/up | 6656×39936 | 1.02× | 1.03× | 1.03× | 1.03× | 1.04× | 1.04× | 1.04× | 1.04× |
| Glimmer down | 19968×6656 | 1.05× | 0.99× | 1.04× | 1.03× | 1.03× | 1.03× | 1.03× | 1.03× |
| Gemma sliding QKV | 5376×16384 | 1.06× | 1.04× | 1.04× | 1.05× | 1.06× | 1.06× | 1.02× | 1.04× |
| Gemma sliding O | 8192×5376 | 1.05× | 1.04× | 1.04× | 1.05× | 1.05× | 1.04× | 1.04× | 1.03× |
| Gemma full QKV | 5376×20480 | 1.04× | 1.03× | 1.03× | 1.05× | 1.03× | 1.05× | 1.04× | 1.04× |
| Gemma full O | 16384×5376 | 1.04× | 1.03× | 1.03× | 1.02× | 1.02× | 1.02× | 1.02× | 1.02× |
| Gemma gate/up | 5376×43008 | 1.04× | 1.04× | 1.04× | 1.04× | 1.04× | 1.04× | 1.05× | 1.05× |
| Gemma down | 21504×5376 | 1.10× | 1.08× | 1.08× | 1.08× | 1.08× | 1.08× | 1.09× | 1.08× |
| Square 8K | 8192×8192 | 1.10× | 1.04× | 1.03× | 1.04× | 1.04× | 1.05× | 1.02× | 1.02× |
| Square 16K | 16384×16384 | 1.02× | 1.01× | 1.01× | 1.00× | 0.99× | 1.00× | 1.00× | 1.00× |

| Projection | K×N | M=64 | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.19× | 1.08× | 1.43× | 1.02× | 1.00× | 1.03× | 0.99× | 1.02× | 0.99× |
| Glimmer Q | 6656×4096 | 1.26× | 1.10× | 1.31× | 1.03× | 1.06× | 1.02× | 1.02× | 1.01× | 1.00× |
| Glimmer K/V | 6656×256 | **5.62×** | **4.44×** | **6.44×** | **5.47×** | **3.52×** | **2.30×** | 1.47× | 1.09× | 1.05× |
| Glimmer O | 4096×6656 | 0.99× | 1.03× | 1.03× | 1.19× | 0.99× | 0.97× | 0.97× | 0.97× | 0.97× |
| Glimmer gate/up | 6656×39936 | 1.02× | 1.03× | 1.03× | 0.99× | 0.98× | 0.99× | 0.99× | 0.99× | 0.97× |
| Glimmer down | 19968×6656 | 1.08× | 0.99× | 1.12× | 1.25× | 1.01× | 1.03× | 1.01× | 1.06× | 1.05× |
| Gemma sliding QKV | 5376×16384 | 1.06× | 1.12× | 1.06× | 1.00× | 0.99× | 0.99× | 0.98× | 0.98× | 0.96× |
| Gemma sliding O | 8192×5376 | 1.07× | 1.01× | 1.35× | 1.02× | 0.99× | 0.99× | 0.97× | 0.98× | 0.97× |
| Gemma full QKV | 5376×20480 | 1.06× | 1.03× | 1.02× | 0.99× | 0.99× | 0.98× | 0.98× | 0.98× | 0.96× |
| Gemma full O | 16384×5376 | 1.07× | 1.00× | 1.32× | 1.01× | 1.00× | 0.99× | 0.98× | 0.99× | 0.98× |
| Gemma gate/up | 5376×43008 | 1.03× | 1.02× | 1.02× | 0.97× | 0.98× | 0.98× | 0.97× | 0.97× | 0.94× |
| Gemma down | 21504×5376 | 1.21× | 1.08× | 1.32× | 1.01× | 1.01× | 1.03× | 0.99× | 1.02× | 1.02× |
| Square 8K | 8192×8192 | 1.03× | 1.00× | 1.01× | 0.99× | 0.99× | 0.98× | 0.98× | 0.99× | 0.98× |
| Square 16K | 16384×16384 | 1.00× | 1.05× | 1.01× | 1.00× | 0.99× | 0.99× | 0.99× | 1.06× | 1.33× |

</details>

<details>
<summary>A8W8 channel FP8 · vLLM CUTLASS</summary>

| Projection | K×N | M=1 | M=2 | M=4 | M=8 | M=13 | M=16 | M=24 | M=32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.22× | 1.19× | 1.18× | 1.22× | 1.23× | 1.15× | 1.20× | 1.22× |
| Glimmer Q | 6656×4096 | 1.37× | 1.21× | 1.20× | 1.24× | 1.25× | 1.21× | 1.21× | 1.22× |
| Glimmer K/V | 6656×256 | **4.64×** | **3.93×** | **3.41×** | **2.61×** | **2.53×** | **2.53×** | **2.88×** | **2.82×** |
| Glimmer O | 4096×6656 | 1.38× | 1.18× | 1.22× | 1.26× | 1.27× | 1.24× | 1.20× | 1.22× |
| Glimmer gate/up | 6656×39936 | 1.06× | 1.00× | 1.03× | 1.03× | 1.05× | 1.06× | 1.04× | 1.06× |
| Glimmer down | 19968×6656 | 1.09× | 1.08× | 1.05× | 1.05× | 1.06× | 1.03× | 1.03× | 1.04× |
| Gemma sliding QKV | 5376×16384 | 1.11× | 1.06× | 1.06× | 1.07× | 1.07× | 1.08× | 1.06× | 1.07× |
| Gemma sliding O | 8192×5376 | 1.13× | 1.13× | 1.13× | 1.16× | 1.17× | 1.19× | 1.09× | 1.10× |
| Gemma full QKV | 5376×20480 | 1.08× | 1.05× | 1.05× | 1.06× | 1.06× | 1.07× | 1.08× | 1.07× |
| Gemma full O | 16384×5376 | 1.09× | 1.07× | 1.07× | 1.09× | 1.09× | 1.09× | 1.08× | 1.10× |
| Gemma gate/up | 5376×43008 | 1.07× | 1.03× | 1.05× | 1.05× | 1.05× | 1.05× | 1.06× | 1.07× |
| Gemma down | 21504×5376 | 1.07× | 1.05× | 1.04× | 1.05× | 1.06× | 1.06× | 1.06× | 1.07× |
| Square 8K | 8192×8192 | 1.08× | 1.00× | 1.09× | 1.09× | 1.11× | 1.13× | 1.10× | 1.11× |
| Square 16K | 16384×16384 | 1.05× | 1.03× | 1.04× | 1.04× | 1.04× | 1.05× | 1.05× | 1.06× |

| Projection | K×N | M=64 | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.14× | 1.10× | 1.33× | 1.02× | 1.07× | 1.08× | 0.99× | 1.02× | 1.06× |
| Glimmer Q | 6656×4096 | 1.13× | 1.10× | 1.12× | 1.01× | 1.14× | 1.02× | 1.09× | 1.03× | 1.09× |
| Glimmer K/V | 6656×256 | **3.41×** | **2.56×** | **2.05×** | **5.38×** | **3.45×** | **2.42×** | 1.54× | 1.10× | 1.13× |
| Glimmer O | 4096×6656 | 1.23× | 1.37× | 1.06× | 1.21× | 1.03× | 0.98× | 0.97× | 1.05× | 1.05× |
| Glimmer gate/up | 6656×39936 | 1.06× | 0.99× | 1.27× | 1.00× | 1.06× | 1.04× | 1.07× | 1.06× | 1.05× |
| Glimmer down | 19968×6656 | 1.05× | 1.25× | 1.26× | 1.08× | 1.02× | 1.05× | 1.02× | 1.11× | 1.09× |
| Gemma sliding QKV | 5376×16384 | 1.08× | 1.03× | 1.23× | 1.01× | 1.04× | 1.01× | 1.07× | 1.08× | 1.08× |
| Gemma sliding O | 8192×5376 | 1.08× | 1.13× | 1.38× | 1.01× | 1.05× | 1.05× | 1.05× | 0.98× | 1.01× |
| Gemma full QKV | 5376×20480 | 1.10× | 1.06× | 1.39× | 1.07× | 0.99× | 1.07× | 1.06× | 1.06× | 1.07× |
| Gemma full O | 16384×5376 | 1.03× | 1.06× | 1.30× | 1.00× | 1.04× | 1.04× | 1.03× | 0.98× | 1.00× |
| Gemma gate/up | 5376×43008 | 1.05× | 1.04× | 1.31× | 1.04× | 0.98× | 1.04× | 1.06× | 1.06× | 1.06× |
| Gemma down | 21504×5376 | 1.05× | 1.04× | 1.26× | 1.01× | 1.07× | 1.09× | 1.03× | 1.03× | 1.03× |
| Square 8K | 8192×8192 | 1.12× | 1.14× | 1.25× | 1.05× | 1.00× | 1.04× | 0.99× | 1.04× | 1.04× |
| Square 16K | 16384×16384 | 1.05× | 1.00× | 1.27× | 1.00× | 1.03× | 1.00× | 1.04× | 1.09× | 1.45× |

</details>

## vLLM benchmarks

Each comparison used the same GPU, prequantized checkpoint, prompts and seeds. vLLM used its default compiler settings and selected the HTTP frontend automatically. It chose Python for the GemLite plugin and Rust for the reference servers. FlashInfer could select any supported tactic, including Stream-K.

- **GemLite PTX** fuses activation quantization with RMSNorm and SiLU or GELU where supported. With DFlash, vLLM handles RMSNorm and input quantization, and GemLite uses ordered PTX GEMMs.
- **CUTLASS** uses vLLM’s `flashinfer_cutlass` backend for mixed Glimmer and NVFP4 Gemma 4, and `cutlass` for FP8 block and channel.
- **Humming** uses vLLM’s `humming` backend.

We timed one wave of concurrent requests per setting after two warmups, using text-only inference, CUDA graphs, greedy decoding and 16,384-token prefill chunks.

Each column shows **prompt length × concurrent requests**. The 32K and 64K prompts generated 512 and 1,024 tokens per request, respectively.
Timing and throughput are request medians. **Bold** marks the best displayed time or throughput.

- **TTFT** is time to first token in seconds, including queueing and prefill.
- **Decode** is tokens per second per request after the first token.
- **E2E** is time in seconds from submission to stream completion.

### Glimmer 1.5 30B

Glimmer used FlashInfer attention. The mixed checkpoint uses **MXFP8 attention projections and NVFP4 MLPs**. With DFlash, it uses an **MXFP8 drafter**. The FP8 block and channel checkpoints use drafters with matching FP8 scaling.

DFlash proposed 15 tokens per step at every concurrency. Acceptance is the percentage of proposed tokens accepted. GemLite PTX and CUTLASS matched on **0 of 174 complete token sequences** and on draft counters in **0 of 24 settings**. Acceptance affects decode throughput and can change even when restarting the same backend.

<details>
<summary>Glimmer · Mixed MXFP8 + NVFP4 · No drafter</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | **2.07** | **6.14** | **10.31** | **18.67** | **4.81** | **12.97** | **22.61** | **41.96** |
|  | CUTLASS | 2.26 | 6.73 | 11.27 | 20.39 | 5.19 | 14.00 | 24.38 | 45.25 |
|  | Humming | 2.54 | 7.55 | 12.65 | 22.92 | 5.75 | 15.54 | 27.05 | 50.15 |
| Decode (tok/s) ↑ | GemLite PTX | **67.82** | **51.33** | **34.57** | **20.88** | **66.44** | **44.44** | **29.08** | **17.18** |
|  | CUTLASS | 61.70 | 47.71 | 32.03 | 19.35 | 60.65 | 41.54 | 27.23 | 16.12 |
|  | Humming | 62.47 | 46.95 | 30.62 | 18.05 | 61.38 | 40.72 | 26.09 | 15.18 |
| E2E (s) ↓ | GemLite PTX | **9.61** | **16.20** | **25.17** | **43.18** | **20.21** | **36.23** | **57.96** | **101.59** |
|  | CUTLASS | 10.55 | 17.56 | 27.30 | 46.85 | 22.06 | 38.89 | 62.13 | 108.80 |
|  | Humming | 10.72 | 18.58 | 29.43 | 51.29 | 22.42 | 40.97 | 66.47 | 117.66 |

</details>

<details>
<summary>Glimmer · Mixed MXFP8 + NVFP4 · DFlash</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | **2.24** | 6.95 | **11.52** | **20.70** | **5.17** | **14.29** | **24.74** | **45.67** |
|  | CUTLASS | 2.29 | **6.91** | 11.58 | 21.02 | 5.29 | 14.41 | 25.10 | 46.56 |
|  | Humming | 2.58 | 7.78 | 13.03 | 23.60 | 5.86 | 15.99 | 27.80 | 51.56 |
| Decode (tok/s) ↑ | GemLite PTX | 142.65 | **88.45** | **45.47** | **23.87** | 132.18 | **71.29** | 36.38 | **19.07** |
|  | CUTLASS | 142.76 | 82.45 | 44.61 | 22.83 | **140.76** | 70.67 | **37.10** | 18.49 |
|  | Humming | **143.94** | 80.56 | 41.34 | 19.80 | 126.18 | 65.88 | 33.81 | 17.04 |
| E2E (s) ↓ | GemLite PTX | **5.82** | **12.95** | **22.87** | **42.35** | 12.91 | **29.50** | **52.20** | **99.10** |
|  | CUTLASS | 5.87 | 13.47 | 23.31 | 43.33 | **12.56** | 29.72 | 53.14 | 101.21 |
|  | Humming | 6.13 | 14.33 | 25.45 | 49.89 | 13.97 | 32.22 | 58.22 | 113.04 |
| Draft acceptance (%) | GemLite PTX | 14.67 | 14.03 | 13.78 | 15.39 | 13.59 | 13.56 | 13.62 | 13.35 |
|  | CUTLASS | 15.08 | 12.92 | 14.08 | 15.39 | 14.85 | 14.17 | 13.92 | 13.44 |
|  | Humming | 14.67 | 14.45 | 14.17 | 14.13 | 12.49 | 13.65 | 13.15 | 13.64 |

</details>

<details>
<summary>Glimmer · FP8 block · No drafter</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | 3.26 | 9.69 | 16.26 | 29.41 | 7.18 | 19.51 | 33.94 | 62.85 |
|  | CUTLASS | **3.20** | **9.51** | **15.93** | **28.84** | **7.07** | **19.14** | **33.31** | **61.76** |
|  | Humming | 4.83 | 14.40 | 24.12 | 43.58 | 10.35 | 28.13 | 48.88 | 90.44 |
| Decode (tok/s) ↑ | GemLite PTX | **45.52** | **34.93** | **23.38** | **14.07** | **44.91** | **31.01** | **20.48** | **12.22** |
|  | CUTLASS | 43.35 | 33.74 | 22.96 | 14.01 | 42.82 | 30.11 | 20.18 | 12.17 |
|  | Humming | 44.52 | 31.42 | 19.11 | 10.72 | 43.95 | 27.59 | 16.91 | 9.54 |
| E2E (s) ↓ | GemLite PTX | **14.48** | **24.49** | **38.24** | 65.80 | **29.96** | **52.88** | **84.13** | 146.73 |
|  | CUTLASS | 14.99 | 24.82 | 38.30 | **65.39** | 30.96 | 53.48 | 84.23 | **145.99** |
|  | Humming | 16.31 | 31.01 | 51.07 | 91.37 | 33.62 | 65.91 | 109.79 | 197.96 |

</details>

<details>
<summary>Glimmer · FP8 block · DFlash</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | 3.37 | 10.22 | 17.16 | 31.04 | 7.50 | 20.49 | 35.64 | 66.01 |
|  | CUTLASS | **3.24** | **9.81** | **16.47** | **29.86** | **7.27** | **19.81** | **34.47** | **63.91** |
|  | Humming | 4.91 | 14.85 | 24.88 | 44.98 | 10.59 | 29.00 | 50.35 | 93.21 |
| Decode (tok/s) ↑ | GemLite PTX | **104.48** | 64.25 | 31.74 | 15.89 | **106.22** | 48.09 | 27.38 | 13.77 |
|  | CUTLASS | 96.25 | **65.30** | **33.33** | **16.42** | 97.76 | **49.95** | **27.64** | **13.87** |
|  | Humming | 103.61 | 52.87 | 24.26 | 11.42 | 97.54 | 40.85 | 21.30 | 10.16 |
| E2E (s) ↓ | GemLite PTX | **8.26** | 18.94 | 33.40 | 63.66 | **17.13** | 42.26 | 74.33 | 140.83 |
|  | CUTLASS | 8.55 | **18.10** | **32.44** | **61.08** | 17.73 | **40.57** | **72.09** | **137.68** |
|  | Humming | 9.85 | 25.03 | 46.16 | 89.81 | 21.08 | 54.06 | 99.54 | 193.95 |
| Draft acceptance (%) | GemLite PTX | 14.44 | 14.62 | 15.54 | 14.51 | 15.21 | 13.08 | 13.16 | 13.85 |
|  | CUTLASS | 12.91 | 15.47 | 15.01 | 14.98 | 13.59 | 13.62 | 13.49 | 13.42 |
|  | Humming | 13.98 | 15.18 | 14.66 | 15.10 | 13.10 | 13.53 | 14.03 | 13.89 |

</details>

<details>
<summary>Glimmer · FP8 channel · No drafter</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | **3.04** | **9.04** | **15.16** | **27.44** | **6.76** | **18.33** | **31.91** | **59.11** |
|  | CUTLASS | 3.14 | 9.32 | 15.62 | 28.28 | 6.95 | 18.83 | 32.75 | 60.73 |
|  | Humming | 4.77 | 14.23 | 23.81 | 43.09 | 10.24 | 27.83 | 48.37 | 89.51 |
| Decode (tok/s) ↑ | GemLite PTX | **46.38** | **35.57** | **24.14** | **14.71** | **45.71** | **31.61** | **21.10** | **12.71** |
|  | CUTLASS | 43.36 | 33.97 | 23.19 | 14.20 | 42.79 | 30.29 | 20.35 | 12.31 |
|  | Humming | 44.66 | 31.59 | 19.26 | 10.81 | 44.09 | 27.74 | 17.03 | 9.61 |
| E2E (s) ↓ | GemLite PTX | **14.06** | **23.56** | **36.43** | **62.25** | **29.14** | **51.04** | **80.61** | **139.76** |
|  | CUTLASS | 14.92 | 24.53 | 37.76 | 64.34 | 30.86 | 52.95 | 83.26 | 143.99 |
|  | Humming | 16.21 | 30.74 | 50.55 | 90.47 | 33.44 | 65.40 | 108.88 | 196.21 |

</details>

<details>
<summary>Glimmer · FP8 channel · DFlash</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | **3.06** | **9.28** | **15.57** | **28.16** | **6.88** | **18.76** | **32.66** | **60.52** |
|  | CUTLASS | 3.12 | 9.44 | 15.86 | 28.76 | 7.01 | 19.12 | 33.28 | 61.68 |
|  | Humming | 4.77 | 14.41 | 24.14 | 43.65 | 10.30 | 28.17 | 48.91 | 90.55 |
| Decode (tok/s) ↑ | GemLite PTX | **102.80** | **68.44** | **33.72** | **17.32** | 95.12 | **53.65** | **28.76** | **14.98** |
|  | CUTLASS | 101.05 | 61.49 | 32.73 | 16.38 | **102.46** | 51.72 | 28.12 | 14.13 |
|  | Humming | 97.70 | 54.03 | 25.17 | 11.69 | 102.24 | 44.00 | 21.35 | 10.43 |
| E2E (s) ↓ | GemLite PTX | **8.03** | **17.11** | **31.02** | **57.87** | 17.64 | **38.33** | **68.65** | **130.10** |
|  | CUTLASS | 8.18 | 17.87 | 31.46 | 60.10 | **17.00** | 39.49 | 70.24 | 133.96 |
|  | Humming | 10.00 | 24.76 | 45.06 | 87.05 | 20.30 | 52.85 | 97.63 | 188.55 |
| Draft acceptance (%) | GemLite PTX | 13.22 | 16.21 | 13.19 | 14.79 | 12.07 | 14.05 | 13.26 | 13.61 |
|  | CUTLASS | 13.73 | 14.13 | 14.43 | 14.01 | 14.40 | 13.65 | 13.51 | 13.66 |
|  | Humming | 12.84 | 14.14 | 14.02 | 14.91 | 14.18 | 14.03 | 12.94 | 14.10 |

</details>

### Gemma 4 31B

Gemma 4 used Triton attention, chunked prefill and FP8 KV cache, without a drafter.

- **NVFP4** · <https://huggingface.co/RedHatAI/gemma-4-31B-it-NVFP4>
- **FP8 block** · <https://huggingface.co/RedHatAI/gemma-4-31B-it-FP8-block>

<details>
<summary>Gemma 4 · NVFP4 · No drafter</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | **3.19** | **10.59** | **18.53** | **34.42** | **8.86** | **28.23** | **52.15** | **100.01** |
|  | CUTLASS | 3.35 | 11.12 | 19.36 | 35.85 | 9.16 | 29.12 | 53.64 | 102.62 |
|  | Humming | 3.88 | 12.64 | 21.93 | 40.51 | 10.21 | 31.95 | 58.54 | 111.69 |
| Decode (tok/s) ↑ | GemLite PTX | **61.61** | **35.85** | **20.66** | **11.31** | **58.39** | **26.05** | **14.20** | **7.57** |
|  | CUTLASS | 56.99 | 34.08 | 19.85 | 10.93 | 54.27 | 25.03 | 13.78 | 7.41 |
|  | Humming | 56.89 | 32.84 | 18.64 | 10.12 | 54.15 | 24.25 | 13.17 | 7.02 |
| E2E (s) ↓ | GemLite PTX | **11.48** | **25.11** | **43.41** | **79.69** | **26.38** | **68.38** | **124.70** | **235.41** |
|  | CUTLASS | 12.31 | 26.39 | 45.26 | 82.69 | 28.01 | 70.89 | 128.35 | 241.02 |
|  | Humming | 12.86 | 28.54 | 49.53 | 91.11 | 29.10 | 75.15 | 136.80 | 257.74 |

</details>

<details>
<summary>Gemma 4 · FP8 block · No drafter</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | **4.84** | **15.56** | **26.85** | **49.47** | **12.17** | **37.38** | **67.99** | **129.23** |
|  | CUTLASS | 4.89 | 15.77 | 27.13 | 49.90 | 12.25 | 37.62 | 68.41 | 129.94 |
|  | Humming | 6.74 | 21.19 | 36.22 | 66.35 | 15.92 | 47.69 | 85.84 | 162.16 |
| Decode (tok/s) ↑ | GemLite PTX | **39.66** | **24.96** | **14.89** | **8.31** | **38.30** | **19.45** | **11.11** | **6.25** |
|  | CUTLASS | 37.76 | 24.38 | 14.63 | 8.22 | 36.54 | 19.05 | 10.95 | 6.19 |
|  | Humming | 38.82 | 22.90 | 12.75 | 6.83 | 37.54 | 17.88 | 9.79 | 5.34 |
| E2E (s) ↓ | GemLite PTX | **17.73** | **36.41** | **61.40** | **111.09** | **38.88** | **91.05** | **160.67** | **293.35** |
|  | CUTLASS | 18.42 | 37.10 | 62.29 | 112.18 | 40.25 | 92.37 | 162.47 | 295.61 |
|  | Humming | 19.90 | 44.11 | 76.63 | 141.36 | 43.17 | 106.43 | 191.16 | 354.10 |

</details>

## Reproduce the vLLM runs

<details>
<summary>vLLM server commands for GemLite PTX, CUTLASS and Humming</summary>

Start from a clean shell with the benchmark packages installed. The reference servers run without the GemLite plugin. Each server used its own vLLM cache directory during warmup.

Set `GLIMMER_MIXED` to the mixed checkpoint directory containing `drafter_mxfp8/`.
Set `FP8_ROOT` to the parent of `Muse-Glimmer-1.5-30B-FP8-block/` and `Muse-Glimmer-1.5-30B-FP8-channel/`, each containing `assistant/`.

```bash
export CUDA_VISIBLE_DEVICES=0
export FP8_ROOT="${FP8_ROOT:-$HOME/.cache/huggingface/hub}"

bench() (
  set -eu
  local preset=$1 engine=$2 draft=${3:-off}
  [[ $draft == on || $draft == off ]] || return 2
  local model assistant="" ref=flashinfer_cutlass
  local -a args=(
    --served-model-name bench --host 127.0.0.1 --port 8000
    --max-num-seqs 16 --max-model-len 73728 --gpu-memory-utilization 0.91
    --language-model-only --max-num-batched-tokens 16384
  )
  case "$preset" in
    mixed) model=${GLIMMER_MIXED:?Set GLIMMER_MIXED}
           assistant="$model/drafter_mxfp8" ;;
    block|channel)
      model="$FP8_ROOT/Muse-Glimmer-1.5-30B-FP8-$preset"
      assistant="$model/assistant"
      ref=cutlass ;;
    gemma-nvfp4) model=RedHatAI/gemma-4-31B-it-NVFP4 ;;
    gemma-block) model=RedHatAI/gemma-4-31B-it-FP8-block; ref=cutlass ;;
    *) return 2 ;;
  esac
  if [[ -n $assistant ]]; then
    args+=(--attention-backend FLASHINFER)
    if [[ $draft == on ]]; then
      args+=(--speculative-config '{"method":"dflash","model":"'"$assistant"'","num_speculative_tokens":15}')
    fi
  else
    [[ $draft == off ]] || return 2
    args+=(--attention-backend TRITON_ATTN --enable-chunked-prefill --kv-cache-dtype fp8)
  fi

  # Keep the GemLite plugin out of the reference servers.
  export VLLM_PLUGINS=""
  case "$engine" in
    ptx)
      export VLLM_PLUGINS=gemlite GEMLITE_BACKEND=ptx VLLM_GEMLITE_ENABLE=1
      if [[ $draft == off ]]; then
        export VLLM_GEMLITE_FUSE_RMSNORM_QUANT=1
      fi ;;
    cutlass) args+=(--linear-backend "$ref") ;;
    humming) args+=(--linear-backend humming) ;;
    *) return 2 ;;
  esac
  vllm serve "$model" "${args[@]}"
)
```

Start one server at a time on the same GPU.

| Model | GemLite PTX | CUTLASS | Humming |
| --- | --- | --- | --- |
| Glimmer mixed | `bench mixed ptx` | `bench mixed cutlass` | `bench mixed humming` |
| Glimmer mixed + DFlash | `bench mixed ptx on` | `bench mixed cutlass on` | `bench mixed humming on` |
| Glimmer FP8 block | `bench block ptx` | `bench block cutlass` | `bench block humming` |
| Glimmer FP8 block + DFlash | `bench block ptx on` | `bench block cutlass on` | `bench block humming on` |
| Glimmer FP8 channel | `bench channel ptx` | `bench channel cutlass` | `bench channel humming` |
| Glimmer FP8 channel + DFlash | `bench channel ptx on` | `bench channel cutlass on` | `bench channel humming on` |
| Gemma 4 NVFP4 | `bench gemma-nvfp4 ptx` | `bench gemma-nvfp4 cutlass` | `bench gemma-nvfp4 humming` |
| Gemma 4 FP8 block | `bench gemma-block ptx` | `bench gemma-block cutlass` | `bench gemma-block humming` |

After warmup, stream requests to `/v1/completions` using the same prompt IDs and seeds across backends.
Set `temperature=0`, `ignore_eos=true` and `min_tokens=max_tokens`. Use a fresh `cache_salt` per request to prevent prefix hits.

</details>
