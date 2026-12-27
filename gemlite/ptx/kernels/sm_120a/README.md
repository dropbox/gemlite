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
- GemLite `0.7.0`, PyTorch `2.14.0`, CUDA `13.0`, vLLM `0.36.0rc1.dev592+g3b8085b64`, FlashInfer `0.7.7`, CUTLASS `4.5.0`, NVIDIA CUTLASS DSL `4.8.0`, Humming `0.1.21.post1`.

## GEMM benchmarks

We timed GEMM on prequantized inputs using a 16-layer CUDA graph with distinct buffers per layer. Each cell reports the geometric mean of the speedups measured on two GPUs.
Each cell shows **CUTLASS time / GemLite PTX time**. Values above 1× favor GemLite.

Rows show the projection and K × N. Columns show M, the number of input rows. The matrices cover Glimmer 1.5 30B, Gemma 4 31B and two square shapes.

<details>
<summary>A4W4 NVFP4 · FlashInfer CUTLASS</summary>

| Projection | K×N | M=1 | M=2 | M=4 | M=8 | M=13 | M=16 | M=24 | M=32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.19× | 1.16× | 1.17× | 1.17× | 1.17× | 1.17× | 1.11× | 1.11× |
| Glimmer Q | 6656×4096 | 1.22× | 1.17× | 1.22× | 1.21× | 1.20× | 1.20× | 1.11× | 1.09× |
| Glimmer K/V | 6656×256 | **3.13×** | **2.91×** | **2.90×** | **2.71×** | **2.71×** | **2.71×** | **2.71×** | **2.54×** |
| Glimmer O | 4096×6656 | 1.12× | 1.10× | 1.12× | 1.08× | 1.07× | 1.06× | 1.03× | 1.03× |
| Glimmer gate/up | 6656×39936 | 1.02× | 1.02× | 1.02× | 1.02× | 1.01× | 1.02× | 1.02× | 1.02× |
| Glimmer down | 19968×6656 | 1.09× | 1.08× | 1.08× | 1.08× | 1.08× | 1.09× | 1.06× | 1.07× |
| Gemma sliding QKV | 5376×16384 | 1.04× | 1.04× | 1.05× | 1.05× | 1.04× | 1.04× | 1.03× | 0.99× |
| Gemma sliding O | 8192×5376 | 1.10× | 1.09× | 1.09× | 1.07× | 1.10× | 1.09× | 1.05× | 1.04× |
| Gemma full QKV | 5376×20480 | 1.02× | 1.03× | 1.04× | 1.04× | 1.04× | 1.04× | 1.03× | 1.02× |
| Gemma full O | 16384×5376 | 1.07× | 1.06× | 1.06× | 1.06× | 1.06× | 1.06× | 1.03× | 1.03× |
| Gemma gate/up | 5376×43008 | 1.02× | 1.02× | 1.02× | 1.02× | 1.02× | 1.02× | 1.02× | 1.02× |
| Gemma down | 21504×5376 | 1.14× | 1.12× | 1.13× | 1.12× | 1.12× | 1.12× | 1.11× | 1.11× |
| Square 8K | 8192×8192 | 1.06× | 1.05× | 1.06× | 1.04× | 1.05× | 1.05× | 1.03× | 1.03× |
| Square 16K | 16384×16384 | 1.02× | 1.01× | 1.02× | 1.02× | 1.01× | 1.01× | 1.00× | 0.99× |

| Projection | K×N | M=64 | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.04× | 1.06× | 1.07× | 1.00× | 1.02× | 0.94× | 0.97× | 0.95× | 1.00× |
| Glimmer Q | 6656×4096 | 1.04× | 1.07× | 1.07× | 1.00× | 0.96× | 0.96× | 1.02× | 1.00× | 1.02× |
| Glimmer K/V | 6656×256 | **2.50×** | **2.23×** | 1.84× | 1.23× | 1.05× | 1.22× | 0.98× | 1.04× | 1.03× |
| Glimmer O | 4096×6656 | 1.02× | 1.05× | 1.03× | 1.02× | 0.89× | 0.96× | 1.00× | 1.03× | 1.02× |
| Glimmer gate/up | 6656×39936 | 1.03× | 1.04× | 1.04× | 0.94× | 1.03× | 1.02× | 1.03× | 1.02× | 1.02× |
| Glimmer down | 19968×6656 | 1.07× | 1.11× | 1.02× | 1.00× | 0.99× | 0.98× | 0.97× | 1.02× | 1.02× |
| Gemma sliding QKV | 5376×16384 | 1.02× | 1.02× | 1.06× | 0.97× | 1.03× | 1.02× | 1.03× | 1.03× | 1.02× |
| Gemma sliding O | 8192×5376 | 1.02× | 1.07× | 1.05× | 1.00× | 1.02× | 1.03× | 1.02× | 0.96× | 1.01× |
| Gemma full QKV | 5376×20480 | 1.02× | 1.04× | 1.06× | 1.04× | 0.96× | 1.03× | 1.03× | 1.03× | 1.02× |
| Gemma full O | 16384×5376 | 1.02× | 1.03× | 1.02× | 0.99× | 1.02× | 1.02× | 1.02× | 0.96× | 1.00× |
| Gemma gate/up | 5376×43008 | 1.03× | 1.04× | 1.04× | 1.03× | 1.00× | 1.03× | 1.03× | 1.03× | 1.02× |
| Gemma down | 21504×5376 | 1.09× | 1.13× | 1.04× | 0.98× | 1.02× | 1.02× | 1.02× | 0.95× | 0.99× |
| Square 8K | 8192×8192 | 0.99× | 1.01× | 1.04× | 0.95× | 0.97× | 1.02× | 1.00× | 1.03× | 1.02× |
| Square 16K | 16384×16384 | 0.98× | 1.00× | 1.03× | 0.99× | 1.02× | 0.99× | 1.03× | 1.02× | 1.12× |

</details>

<details>
<summary>A4W4 MXFP4 · CUTLASS C++</summary>

| Projection | K×N | M=1 | M=2 | M=4 | M=8 | M=13 | M=16 | M=24 | M=32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.19× | 1.14× | 1.17× | 1.17× | 1.17× | 1.18× | 1.12× | 1.10× |
| Glimmer Q | 6656×4096 | 1.22× | 1.16× | 1.20× | 1.19× | 1.18× | 1.20× | 1.13× | 1.09× |
| Glimmer K/V | 6656×256 | **3.43×** | **3.20×** | **3.12×** | **2.88×** | **2.81×** | **2.90×** | **2.88×** | **2.77×** |
| Glimmer O | 4096×6656 | 1.13× | 1.12× | 1.12× | 1.12× | 1.07× | 1.08× | 1.07× | 1.07× |
| Glimmer gate/up | 6656×39936 | 1.04× | 1.02× | 1.03× | 1.03× | 1.03× | 1.03× | 1.03× | 1.03× |
| Glimmer down | 19968×6656 | 1.08× | 1.08× | 1.08× | 1.08× | 1.08× | 1.07× | 1.08× | 1.08× |
| Gemma sliding QKV | 5376×16384 | 1.06× | 1.06× | 1.06× | 1.06× | 1.05× | 1.05× | 1.03× | 1.03× |
| Gemma sliding O | 8192×5376 | 1.10× | 1.10× | 1.10× | 1.09× | 1.09× | 1.09× | 1.05× | 1.05× |
| Gemma full QKV | 5376×20480 | 1.04× | 1.05× | 1.05× | 1.05× | 1.04× | 1.03× | 1.04× | 1.03× |
| Gemma full O | 16384×5376 | 1.06× | 1.06× | 1.06× | 1.05× | 1.05× | 1.05× | 1.03× | 1.03× |
| Gemma gate/up | 5376×43008 | 1.03× | 1.03× | 1.03× | 1.03× | 1.03× | 1.03× | 1.03× | 1.03× |
| Gemma down | 21504×5376 | 1.11× | 1.10× | 1.11× | 1.11× | 1.10× | 1.11× | 1.10× | 1.10× |
| Square 8K | 8192×8192 | 1.06× | 1.06× | 1.06× | 1.06× | 1.03× | 1.05× | 1.03× | 1.04× |
| Square 16K | 16384×16384 | 1.03× | 1.02× | 1.03× | 1.02× | 1.02× | 1.02× | 1.01× | 1.00× |

| Projection | K×N | M=64 | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.12× | 1.08× | 1.09× | 1.10× | 1.06× | 1.01× | 1.04× | 1.01× | 1.06× |
| Glimmer Q | 6656×4096 | 1.04× | 1.11× | 1.06× | 1.09× | 1.03× | 1.06× | 1.08× | 1.07× | 1.09× |
| Glimmer K/V | 6656×256 | **2.74×** | **2.29×** | 1.85× | 1.53× | 1.30× | 1.27× | 1.02× | 1.09× | 1.06× |
| Glimmer O | 4096×6656 | 1.07× | 1.06× | 1.11× | 1.10× | 1.00× | 1.05× | 1.07× | 1.08× | 1.09× |
| Glimmer gate/up | 6656×39936 | 1.04× | 1.06× | 1.07× | 1.05× | 1.09× | 1.08× | 1.09× | 1.09× | 1.09× |
| Glimmer down | 19968×6656 | 1.08× | 1.13× | 1.00× | 1.05× | 1.02× | 1.02× | 1.01× | 1.06× | 1.06× |
| Gemma sliding QKV | 5376×16384 | 1.02× | 1.05× | 1.08× | 1.06× | 1.08× | 1.09× | 1.08× | 1.09× | 1.09× |
| Gemma sliding O | 8192×5376 | 1.07× | 1.03× | 1.05× | 1.09× | 1.06× | 1.08× | 1.08× | 1.01× | 1.07× |
| Gemma full QKV | 5376×20480 | 1.03× | 1.03× | 1.09× | 1.09× | 1.06× | 1.08× | 1.08× | 1.09× | 1.09× |
| Gemma full O | 16384×5376 | 1.04× | 1.03× | 1.04× | 1.07× | 1.05× | 1.05× | 1.06× | 1.01× | 1.04× |
| Gemma gate/up | 5376×43008 | 1.05× | 1.05× | 1.06× | 1.08× | 1.05× | 1.09× | 1.09× | 1.09× | 1.08× |
| Gemma down | 21504×5376 | 1.10× | 1.08× | 1.06× | 1.06× | 1.05× | 1.05× | 1.05× | 0.98× | 1.03× |
| Square 8K | 8192×8192 | 1.03× | 1.03× | 1.06× | 0.99× | 1.06× | 1.08× | 1.06× | 1.08× | 1.08× |
| Square 16K | 16384×16384 | 0.99× | 1.01× | 1.01× | 1.04× | 1.06× | 1.02× | 1.06× | 1.06× | 1.16× |

</details>

<details>
<summary>A8W8 MXFP8 · FlashInfer CUTLASS</summary>

| Projection | K×N | M=1 | M=2 | M=4 | M=8 | M=13 | M=16 | M=24 | M=32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.10× | 1.10× | 1.11× | 1.10× | 1.13× | 1.10× | 1.10× | 1.11× |
| Glimmer Q | 6656×4096 | 1.15× | 1.12× | 1.12× | 1.12× | 1.14× | 1.11× | 1.10× | 1.09× |
| Glimmer K/V | 6656×256 | **3.87×** | **3.55×** | **2.95×** | **2.79×** | **2.73×** | **2.74×** | **2.73×** | **2.67×** |
| Glimmer O | 4096×6656 | 1.06× | 1.05× | 1.05× | 1.03× | 1.04× | 1.05× | 1.03× | 1.04× |
| Glimmer gate/up | 6656×39936 | 1.03× | 1.03× | 1.04× | 1.04× | 1.03× | 1.03× | 1.03× | 1.03× |
| Glimmer down | 19968×6656 | 1.06× | 1.06× | 1.06× | 1.07× | 1.06× | 1.06× | 1.06× | 1.06× |
| Gemma sliding QKV | 5376×16384 | 1.05× | 1.04× | 1.05× | 1.05× | 1.04× | 1.04× | 1.04× | 1.04× |
| Gemma sliding O | 8192×5376 | 1.05× | 1.06× | 1.05× | 1.04× | 1.04× | 1.02× | 1.02× | 1.02× |
| Gemma full QKV | 5376×20480 | 1.04× | 1.02× | 1.04× | 1.04× | 1.04× | 1.03× | 1.03× | 1.03× |
| Gemma full O | 16384×5376 | 1.03× | 1.03× | 1.03× | 1.01× | 1.01× | 1.00× | 1.01× | 1.01× |
| Gemma gate/up | 5376×43008 | 1.03× | 1.03× | 1.03× | 1.03× | 1.03× | 1.03× | 1.03× | 1.03× |
| Gemma down | 21504×5376 | 1.12× | 1.13× | 1.12× | 1.12× | 1.11× | 1.11× | 1.12× | 1.12× |
| Square 8K | 8192×8192 | 1.02× | 1.01× | 1.03× | 1.02× | 1.02× | 1.01× | 0.99× | 1.01× |
| Square 16K | 16384×16384 | 1.01× | 1.01× | 1.01× | 1.00× | 1.00× | 1.00× | 1.00× | 0.99× |

| Projection | K×N | M=64 | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.09× | 1.05× | 1.04× | 1.02× | 1.12× | 1.14× | 1.02× | 1.08× | 1.12× |
| Glimmer Q | 6656×4096 | 1.08× | 1.08× | 1.03× | 1.00× | 1.15× | 1.05× | 1.14× | 1.09× | 1.15× |
| Glimmer K/V | 6656×256 | **2.57×** | **2.15×** | 1.90× | 1.78× | 1.32× | 1.23× | 1.01× | 1.10× | 1.09× |
| Glimmer O | 4096×6656 | 1.04× | 1.04× | 1.03× | 1.13× | 1.00× | 1.02× | 1.04× | 1.11× | 1.11× |
| Glimmer gate/up | 6656×39936 | 1.04× | 1.07× | 1.13× | 1.08× | 1.12× | 1.11× | 1.14× | 1.13× | 1.14× |
| Glimmer down | 19968×6656 | 1.06× | 1.13× | 1.05× | 1.52× | 1.03× | 1.06× | 1.05× | 1.17× | 1.17× |
| Gemma sliding QKV | 5376×16384 | 1.03× | 1.08× | 1.12× | 1.06× | 1.12× | 1.08× | 1.14× | 1.14× | 1.14× |
| Gemma sliding O | 8192×5376 | 1.02× | 1.01× | 1.01× | 1.02× | 1.12× | 1.12× | 1.11× | 1.07× | 1.09× |
| Gemma full QKV | 5376×20480 | 1.02× | 1.05× | 1.21× | 1.12× | 1.05× | 1.14× | 1.13× | 1.12× | 1.13× |
| Gemma full O | 16384×5376 | 1.01× | 1.00× | 1.03× | 1.02× | 1.11× | 1.12× | 1.10× | 1.04× | 1.07× |
| Gemma gate/up | 5376×43008 | 1.04× | 1.04× | 1.14× | 1.10× | 1.08× | 1.11× | 1.13× | 1.13× | 1.13× |
| Gemma down | 21504×5376 | 1.11× | 1.08× | 1.13× | 1.05× | 1.14× | 1.15× | 1.10× | 1.07× | 1.10× |
| Square 8K | 8192×8192 | 1.01× | 1.02× | 1.01× | 1.18× | 1.07× | 1.12× | 1.07× | 1.12× | 1.11× |
| Square 16K | 16384×16384 | 0.99× | 1.01× | 1.12× | 1.10× | 1.10× | 1.05× | 1.11× | 1.13× | 1.43× |

</details>

<details>
<summary>A8W8 block FP8 · FlashInfer CUTLASS</summary>

| Projection | K×N | M=1 | M=2 | M=4 | M=8 | M=13 | M=16 | M=24 | M=32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.09× | 1.09× | 1.08× | 1.08× | 1.07× | 1.07× | 1.07× | 1.07× |
| Glimmer Q | 6656×4096 | 1.19× | 1.11× | 1.11× | 1.09× | 1.09× | 1.08× | 1.07× | 1.07× |
| Glimmer K/V | 6656×256 | **4.26×** | **4.25×** | **4.12×** | **4.07×** | **3.99×** | **3.99×** | **4.13×** | **4.02×** |
| Glimmer O | 4096×6656 | 1.16× | 1.16× | 1.16× | 1.19× | 1.18× | 1.18× | 1.10× | 1.12× |
| Glimmer gate/up | 6656×39936 | 1.02× | 1.03× | 1.03× | 1.03× | 1.04× | 1.04× | 1.04× | 1.04× |
| Glimmer down | 19968×6656 | 1.06× | 0.99× | 1.04× | 1.03× | 1.03× | 1.03× | 1.03× | 1.03× |
| Gemma sliding QKV | 5376×16384 | 1.06× | 1.04× | 1.04× | 1.05× | 1.06× | 1.06× | 1.05× | 1.05× |
| Gemma sliding O | 8192×5376 | 1.05× | 1.04× | 1.04× | 1.04× | 1.04× | 1.05× | 1.04× | 1.03× |
| Gemma full QKV | 5376×20480 | 1.05× | 1.03× | 1.03× | 1.05× | 1.05× | 1.05× | 1.05× | 1.06× |
| Gemma full O | 16384×5376 | 1.04× | 1.03× | 1.03× | 1.02× | 1.02× | 1.02× | 1.02× | 1.02× |
| Gemma gate/up | 5376×43008 | 1.04× | 1.04× | 1.03× | 1.04× | 1.04× | 1.04× | 1.05× | 1.05× |
| Gemma down | 21504×5376 | 1.10× | 1.08× | 1.08× | 1.08× | 1.08× | 1.07× | 1.08× | 1.08× |
| Square 8K | 8192×8192 | 1.08× | 1.04× | 1.04× | 1.05× | 1.05× | 1.05× | 1.02× | 1.03× |
| Square 16K | 16384×16384 | 1.02× | 1.01× | 1.01× | 1.02× | 1.02× | 1.02× | 1.02× | 1.01× |

| Projection | K×N | M=64 | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.19× | 1.08× | 1.44× | 1.03× | 1.00× | 1.04× | 0.99× | 1.02× | 0.99× |
| Glimmer Q | 6656×4096 | 1.25× | 1.10× | 1.31× | 1.03× | 1.06× | 1.02× | 1.02× | 1.02× | 1.00× |
| Glimmer K/V | 6656×256 | **5.78×** | **4.44×** | **6.51×** | **5.54×** | **3.55×** | **2.30×** | 1.54× | 1.09× | 1.05× |
| Glimmer O | 4096×6656 | 1.12× | 1.03× | 1.03× | 1.18× | 0.99× | 0.98× | 0.97× | 0.97× | 0.97× |
| Glimmer gate/up | 6656×39936 | 1.04× | 1.03× | 1.03× | 0.99× | 0.99× | 0.99× | 1.00× | 0.99× | 0.97× |
| Glimmer down | 19968×6656 | 1.08× | 1.00× | 1.11× | 1.25× | 1.01× | 1.04× | 1.01× | 1.06× | 1.05× |
| Gemma sliding QKV | 5376×16384 | 1.08× | 1.14× | 1.05× | 1.00× | 0.99× | 0.99× | 0.98× | 0.98× | 0.96× |
| Gemma sliding O | 8192×5376 | 1.08× | 1.00× | 1.36× | 1.02× | 0.99× | 0.99× | 0.97× | 0.98× | 0.97× |
| Gemma full QKV | 5376×20480 | 1.08× | 1.02× | 1.02× | 0.99× | 0.99× | 0.98× | 0.98× | 0.98× | 0.96× |
| Gemma full O | 16384×5376 | 1.07× | 1.00× | 1.32× | 1.01× | 1.00× | 0.99× | 0.98× | 0.99× | 0.98× |
| Gemma gate/up | 5376×43008 | 1.04× | 1.02× | 1.02× | 0.97× | 0.98× | 0.98× | 0.97× | 0.97× | 0.94× |
| Gemma down | 21504×5376 | 1.21× | 1.08× | 1.33× | 1.01× | 1.01× | 1.04× | 0.99× | 1.02× | 1.02× |
| Square 8K | 8192×8192 | 1.03× | 1.02× | 1.01× | 0.99× | 0.99× | 0.98× | 0.98× | 0.99× | 0.98× |
| Square 16K | 16384×16384 | 1.01× | 1.06× | 1.01× | 1.00× | 0.99× | 0.99× | 0.99× | 1.06× | 1.33× |

</details>

<details>
<summary>A8W8 channel FP8 · vLLM CUTLASS</summary>

| Projection | K×N | M=1 | M=2 | M=4 | M=8 | M=13 | M=16 | M=24 | M=32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.22× | 1.19× | 1.18× | 1.18× | 1.24× | 1.24× | 1.20× | 1.21× |
| Glimmer Q | 6656×4096 | 1.30× | 1.21× | 1.20× | 1.24× | 1.25× | 1.25× | 1.21× | 1.21× |
| Glimmer K/V | 6656×256 | **4.66×** | **3.93×** | **3.41×** | **2.54×** | **2.53×** | **2.53×** | **2.82×** | **2.82×** |
| Glimmer O | 4096×6656 | 1.31× | 1.18× | 1.23× | 1.26× | 1.27× | 1.30× | 1.21× | 1.22× |
| Glimmer gate/up | 6656×39936 | 1.06× | 1.00× | 1.03× | 1.04× | 1.05× | 1.06× | 1.04× | 1.06× |
| Glimmer down | 19968×6656 | 1.09× | 1.08× | 1.05× | 1.05× | 1.06× | 1.03× | 1.03× | 1.04× |
| Gemma sliding QKV | 5376×16384 | 1.12× | 1.06× | 1.06× | 1.07× | 1.06× | 1.08× | 1.06× | 1.08× |
| Gemma sliding O | 8192×5376 | 1.13× | 1.13× | 1.13× | 1.16× | 1.17× | 1.18× | 1.09× | 1.10× |
| Gemma full QKV | 5376×20480 | 1.09× | 1.05× | 1.05× | 1.06× | 1.07× | 1.07× | 1.08× | 1.09× |
| Gemma full O | 16384×5376 | 1.09× | 1.07× | 1.07× | 1.09× | 1.09× | 1.09× | 1.08× | 1.10× |
| Gemma gate/up | 5376×43008 | 1.07× | 1.04× | 1.04× | 1.05× | 1.06× | 1.06× | 1.06× | 1.07× |
| Gemma down | 21504×5376 | 1.07× | 1.05× | 1.04× | 1.06× | 1.06× | 1.06× | 1.06× | 1.07× |
| Square 8K | 8192×8192 | 1.07× | 1.00× | 1.09× | 1.11× | 1.11× | 1.13× | 1.10× | 1.11× |
| Square 16K | 16384×16384 | 1.05× | 1.03× | 1.04× | 1.04× | 1.05× | 1.05× | 1.05× | 1.05× |

| Projection | K×N | M=64 | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 1.14× | 1.10× | 1.34× | 1.03× | 1.07× | 1.09× | 0.99× | 1.03× | 1.06× |
| Glimmer Q | 6656×4096 | 1.13× | 1.11× | 1.12× | 1.02× | 1.15× | 1.02× | 1.10× | 1.04× | 1.09× |
| Glimmer K/V | 6656×256 | **3.41×** | **2.56×** | **2.05×** | **5.38×** | **3.44×** | **2.43×** | 1.54× | 1.10× | 1.13× |
| Glimmer O | 4096×6656 | 1.23× | 1.38× | 1.06× | 1.20× | 1.03× | 0.98× | 0.98× | 1.06× | 1.05× |
| Glimmer gate/up | 6656×39936 | 1.06× | 0.99× | 1.26× | 1.00× | 1.06× | 1.05× | 1.08× | 1.07× | 1.06× |
| Glimmer down | 19968×6656 | 1.04× | 1.25× | 1.26× | 1.08× | 1.02× | 1.05× | 1.02× | 1.12× | 1.11× |
| Gemma sliding QKV | 5376×16384 | 1.09× | 1.02× | 1.24× | 1.01× | 1.05× | 1.02× | 1.08× | 1.08× | 1.08× |
| Gemma sliding O | 8192×5376 | 1.07× | 1.13× | 1.37× | 1.01× | 1.05× | 1.05× | 1.06× | 0.99× | 1.02× |
| Gemma full QKV | 5376×20480 | 1.10× | 1.06× | 1.40× | 1.07× | 0.99× | 1.08× | 1.07× | 1.06× | 1.07× |
| Gemma full O | 16384×5376 | 1.03× | 1.06× | 1.29× | 1.00× | 1.05× | 1.05× | 1.04× | 0.98× | 1.01× |
| Gemma gate/up | 5376×43008 | 1.06× | 1.04× | 1.32× | 1.04× | 0.98× | 1.05× | 1.06× | 1.06× | 1.06× |
| Gemma down | 21504×5376 | 1.04× | 1.04× | 1.26× | 1.01× | 1.08× | 1.10× | 1.04× | 1.03× | 1.04× |
| Square 8K | 8192×8192 | 1.12× | 1.14× | 1.26× | 1.05× | 1.00× | 1.05× | 0.99× | 1.05× | 1.05× |
| Square 16K | 16384×16384 | 1.05× | 1.00× | 1.27× | 1.00× | 1.04× | 1.00× | 1.05× | 1.11× | 1.46× |

</details>

### Memory bandwidth at M = 1

For 1 × 16,384 × 16,384, effective bandwidth counts one read of the packed weights, activations and scales, plus one BF16 output write. It excludes padding and cache traffic.

The NVIDIA RTX PRO 6000 Blackwell Server Edition has a theoretical memory bandwidth of **1,597 GB/s**.

| Format | GemLite PTX (GB/s) | GemLite % of peak | CUTLASS (GB/s) | CUTLASS % of peak |
| --- | ---: | ---: | ---: | ---: |
| NVFP4 | 1,514.1 | 94.8% | 1,487.1 | 93.1% |
| MXFP4 | 1,511.9 | 94.7% | 1,465.6 | 91.8% |
| MXFP8 | 1,524.1 | 95.4% | 1,509.7 | 94.5% |
| FP8 block | 1,537.2 | 96.3% | 1,512.3 | 94.7% |
| FP8 channel | 1,554.6 | 97.3% | 1,484.0 | 92.9% |

### Compute throughput at M = K = N = 16,384

Throughput counts 2 × M × K × N operations. Both tables use the geometric mean of the per-layer timings on two GPUs.

At its maximum SM clock of 2,430 MHz, the NVIDIA RTX PRO 6000 Blackwell Server Edition (188 SMs) has a theoretical dense Tensor Core peak of **1,871.2 TFLOP/s for FP4** and **935.6 TFLOP/s for FP8**.

**Clock-adjusted estimates** use the peak at **2,223.5 MHz**, the median SM clock during a separate run on one GPU at ≥99% utilization. Both backends and all five formats use this same clock. Individual kernels may run at different frequencies.

| Format | GemLite PTX (TFLOP/s) | % of peak | Adjusted % | CUTLASS (TFLOP/s) | % of peak | Adjusted % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NVFP4 | 1,584.0 | 84.7% | 92.5% | 1,419.4 | 75.9% | 82.9% |
| MXFP4 | 1,606.6 | 85.9% | 93.8% | 1,388.6 | 74.2% | 81.1% |
| MXFP8 | 748.5 | 80.0% | 87.4% | 523.1 | 55.9% | 61.1% |
| FP8 block | 716.4 | 76.6% | 83.7% | 539.3 | 57.6% | 63.0% |
| FP8 channel | 790.8 | 84.5% | 92.4% | 539.8 | 57.7% | 63.1% |

The GPU can sustain high boost clocks for extended periods. Power and thermal limits can keep it below the maximum clock during long runs.

## vLLM benchmarks

### Enable GemLite PTX

vLLM discovers the installed GemLite plugin automatically. The benchmarks used these settings for prequantized checkpoints.

```bash
export VLLM_GEMLITE_ENABLE=1              # Route supported linear layers through GemLite
export GEMLITE_BACKEND=ptx                # Use the native PTX backend
export VLLM_GEMLITE_FUSE_RMSNORM_QUANT=1  # Fuse eligible RMSNorm and quantization operations (default)
```

### Benchmark setup and metrics

We benchmarked GemLite PTX, CUTLASS, CuTe-DSL and Humming in vLLM using the same prequantized checkpoints, prompts and seeds for each comparison. We kept the default compiler and scheduler settings and let FlashInfer select any supported tactic, including Stream-K.

After two warmups, we timed one wave of 1, 4, 8 or 16 concurrent requests per setting. Runs used text-only inference, CUDA graphs, greedy decoding and 16,384-token prefill chunks.

Each column shows **prompt length × concurrent requests**. The 32K and 64K prompts generated 512 and 1,024 tokens per request, respectively.
Timing and throughput are request medians. **Bold** marks the best displayed time or throughput.

- **TTFT** is time to first token in seconds, including queueing and prefill.
- **Decode** is tokens per second per request after the first token.
- **E2E** is time in seconds from submission to stream completion.

### Glimmer 1.5 30B

Glimmer used FlashInfer attention. The mixed checkpoint uses **MXFP8 attention projections and NVFP4 MLPs**. With DFlash, it uses an **MXFP8 drafter**. The FP8 block and channel checkpoints use drafters with matching FP8 scaling.

Glimmer FP8 channel uses dynamic per-token activation scales and per-channel weight scales. The installed B12X tensor FP8 kernel requires static per-tensor scales, so the channel tables omit CuTe-DSL.

DFlash proposed 15 tokens per step at every concurrency. The Glimmer target fused 104 RMSNorm operations with PTX quantization. The assistant uses BF16 inputs for the grouped convolutions between RMSNorm and projection.

**Pooled DFlash acceptance** uses the total accepted tokens divided by the total proposed across all eight settings per configuration.

| Glimmer configuration | GemLite | CUTLASS | Humming | CuTe-DSL (B12X) |
|---|---:|---:|---:|---:|
| NVFP4 + MXFP8 | 14.447% | 14.205% | 14.201% | 13.958% |
| FP8 block | 14.074% | 13.910% | 14.358% | 13.811% |
| FP8 channel | 13.599% | 13.875% | 14.058% | — |

> We replayed layer 0 of Glimmer (NVFP4 + MXFP8) before and after the change to GemLite’s QKV output buffer. The GEMM outputs were bit-identical. Inductor changed the FP32 normalization reduction order, affecting 1,222 of 268 million BF16 values on the actual 64K prompt.

<details>
<summary>Glimmer · Mixed MXFP8 + NVFP4 · No drafter</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | **1.97** | **5.83** | **9.79** | **17.74** | **4.59** | **12.39** | **21.60** | **40.09** |
|  | CUTLASS | 2.26 | 6.73 | 11.28 | 20.40 | 5.19 | 13.99 | 24.37 | 45.25 |
|  | Humming | 2.54 | 7.54 | 12.64 | 22.90 | 5.74 | 15.51 | 27.01 | 50.11 |
|  | CuTe-DSL (B12X) | 2.61 | 7.75 | 13.01 | 23.51 | 5.87 | 15.90 | 27.65 | 51.28 |
| Decode (tok/s) ↑ | GemLite PTX | **68.34** | **52.16** | **35.56** | **21.64** | **66.88** | **45.19** | **29.78** | **17.70** |
|  | CUTLASS | 61.67 | 47.75 | 32.20 | 19.41 | 60.60 | 41.56 | 27.25 | 16.13 |
|  | Humming | 62.43 | 46.95 | 30.74 | 18.09 | 61.33 | 40.74 | 26.10 | 15.21 |
|  | CuTe-DSL (B12X) | 59.81 | 45.14 | 29.64 | 17.51 | 58.79 | 39.28 | 25.31 | 14.77 |
| E2E (s) ↓ | GemLite PTX | **9.44** | **15.72** | **24.23** | **41.39** | **19.89** | **35.25** | **56.10** | **97.98** |
|  | CUTLASS | 10.54 | 17.54 | 27.23 | 46.77 | 22.07 | 38.87 | 62.10 | 108.76 |
|  | Humming | 10.73 | 18.57 | 29.36 | 51.20 | 22.42 | 40.94 | 66.40 | 117.51 |
|  | CuTe-DSL (B12X) | 11.15 | 19.22 | 30.35 | 52.76 | 23.28 | 42.26 | 68.29 | 120.66 |

</details>

<details>
<summary>Glimmer · Mixed MXFP8 + NVFP4 · DFlash</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | **2.08** | **6.36** | **10.63** | **19.15** | **4.86** | **13.29** | **23.10** | **42.78** |
|  | CUTLASS | 2.29 | 6.92 | 11.59 | 21.00 | 5.29 | 14.42 | 25.07 | 46.51 |
|  | Humming | 2.58 | 7.78 | 13.03 | 23.58 | 5.86 | 15.97 | 27.77 | 51.51 |
|  | CuTe-DSL (B12X) | 2.66 | 8.08 | 13.52 | 24.40 | 6.00 | 16.42 | 28.56 | 53.02 |
| Decode (tok/s) ↑ | GemLite PTX | **152.41** | **91.27** | **50.01** | **25.29** | **140.80** | **76.25** | **41.49** | **20.32** |
|  | CUTLASS | 142.90 | 83.40 | 45.24 | 22.94 | 140.73 | 70.73 | 35.93 | 18.90 |
|  | Humming | 141.15 | 82.08 | 41.84 | 19.59 | 123.35 | 64.38 | 34.82 | 17.32 |
|  | CuTe-DSL (B12X) | 136.77 | 79.11 | 40.65 | 18.21 | 135.08 | 63.41 | 33.76 | 17.24 |
| E2E (s) ↓ | GemLite PTX | **5.44** | **12.21** | **21.33** | **39.95** | **12.13** | **27.35** | **48.80** | **93.07** |
|  | CUTLASS | 5.87 | 13.26 | 23.19 | 43.29 | 12.56 | 29.71 | 53.19 | 100.24 |
|  | Humming | 6.20 | 14.42 | 25.56 | 49.59 | 14.15 | 32.35 | 57.58 | 111.66 |
|  | CuTe-DSL (B12X) | 6.39 | 15.04 | 26.43 | 52.45 | 13.57 | 33.10 | 59.54 | 112.93 |
| Draft acceptance (%) | GemLite PTX | 15.16 | 13.95 | 14.12 | 14.94 | 14.00 | 14.87 | 14.94 | 14.02 |
|  | CUTLASS | 15.08 | 13.84 | 14.19 | 15.13 | 14.85 | 14.17 | 13.86 | 13.93 |
|  | Humming | 14.23 | 13.68 | 14.08 | 14.71 | 12.11 | 13.01 | 14.43 | 14.40 |
|  | CuTe-DSL (B12X) | 15.08 | 13.44 | 14.09 | 14.66 | 14.85 | 13.66 | 13.53 | 13.86 |

</details>

<details>
<summary>Glimmer · FP8 block · No drafter</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | **3.16** | **9.41** | **15.77** | **28.49** | **6.98** | **18.95** | **32.97** | **61.03** |
|  | CUTLASS | 3.19 | 9.50 | 15.93 | 28.80 | 7.05 | 19.12 | 33.27 | 61.65 |
|  | Humming | 4.83 | 14.38 | 24.08 | 43.54 | 10.32 | 28.10 | 48.81 | 90.35 |
|  | CuTe-DSL (B12X) | 4.18 | 12.44 | 20.81 | 37.57 | 9.01 | 24.47 | 42.51 | 78.68 |
| Decode (tok/s) ↑ | GemLite PTX | **45.74** | **35.28** | **23.83** | **14.40** | **45.14** | **31.36** | **20.81** | **12.48** |
|  | CUTLASS | 43.32 | 33.74 | 23.05 | 14.04 | 42.78 | 30.13 | 20.20 | 12.19 |
|  | Humming | 44.48 | 31.44 | 19.17 | 10.74 | 43.92 | 27.62 | 16.94 | 9.56 |
|  | CuTe-DSL (B12X) | 43.43 | 31.46 | 20.34 | 11.64 | 42.89 | 27.93 | 17.95 | 10.30 |
| E2E (s) ↓ | GemLite PTX | **14.34** | **24.06** | **37.33** | **64.04** | **29.64** | **51.93** | **82.37** | **143.18** |
|  | CUTLASS | 14.99 | 24.81 | 38.21 | 65.26 | 30.96 | 53.43 | 84.14 | 145.72 |
|  | Humming | 16.31 | 30.98 | 50.95 | 91.24 | 33.62 | 65.84 | 109.65 | 197.62 |
|  | CuTe-DSL (B12X) | 15.95 | 28.94 | 46.10 | 81.57 | 32.87 | 61.64 | 99.85 | 178.22 |

</details>

<details>
<summary>Glimmer · FP8 block · DFlash</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | **3.22** | **9.77** | **16.40** | **29.64** | **7.19** | **19.64** | **34.17** | **63.27** |
|  | CUTLASS | 3.26 | 9.84 | 16.50 | 29.89 | 7.27 | 19.82 | 34.49 | 63.89 |
|  | Humming | 4.92 | 14.86 | 24.88 | 45.00 | 10.60 | 29.02 | 50.37 | 93.20 |
|  | CuTe-DSL (B12X) | 4.25 | 12.85 | 21.47 | 38.76 | 9.22 | 25.24 | 43.80 | 81.04 |
| Decode (tok/s) ↑ | GemLite PTX | **102.88** | **62.89** | **32.74** | **16.66** | 105.02 | **51.90** | **28.24** | **14.19** |
|  | CUTLASS | 96.26 | 60.84 | 32.57 | 16.08 | 98.40 | 50.54 | 27.10 | 13.95 |
|  | Humming | 93.38 | 52.07 | 25.10 | 11.48 | **113.11** | 43.37 | 21.42 | 10.22 |
|  | CuTe-DSL (B12X) | 101.17 | 55.76 | 26.92 | 13.08 | 98.73 | 43.16 | 23.22 | 11.47 |
| E2E (s) ↓ | GemLite PTX | **8.19** | **18.25** | **32.15** | **60.74** | **16.93** | **40.04** | **71.14** | **135.24** |
|  | CUTLASS | 8.57 | 18.43 | 32.65 | 61.53 | 17.67 | 40.48 | 72.12 | 137.06 |
|  | Humming | 10.40 | 25.15 | 46.28 | 89.77 | 19.64 | 53.90 | 99.54 | 193.49 |
|  | CuTe-DSL (B12X) | 9.30 | 22.61 | 40.57 | 77.83 | 19.58 | 49.01 | 88.14 | 169.70 |
| Draft acceptance (%) | GemLite PTX | 13.49 | 14.34 | 14.62 | 15.25 | 14.32 | 13.74 | 13.35 | 13.82 |
|  | CUTLASS | 12.91 | 14.23 | 13.94 | 14.41 | 13.71 | 14.03 | 13.46 | 13.87 |
|  | Humming | 12.06 | 14.60 | 14.73 | 14.53 | 16.43 | 14.47 | 14.19 | 14.17 |
|  | CuTe-DSL (B12X) | 15.37 | 15.19 | 14.22 | 14.38 | 14.87 | 13.19 | 14.01 | 13.24 |

</details>

<details>
<summary>Glimmer · FP8 channel · No drafter</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | **2.93** | **8.73** | **14.64** | **26.47** | **6.54** | **17.72** | **30.86** | **57.18** |
|  | CUTLASS | 3.14 | 9.32 | 15.61 | 28.28 | 6.95 | 18.82 | 32.74 | 60.68 |
|  | Humming | 4.77 | 14.21 | 23.79 | 43.05 | 10.21 | 27.78 | 48.28 | 89.40 |
| Decode (tok/s) ↑ | GemLite PTX | **46.62** | **35.96** | **24.63** | **15.10** | **45.97** | **31.98** | **21.48** | **13.00** |
|  | CUTLASS | 43.33 | 33.87 | 23.21 | 14.21 | 42.77 | 30.23 | 20.36 | 12.31 |
|  | Humming | 44.65 | 31.61 | 19.32 | 10.83 | 44.08 | 27.77 | 17.05 | 9.63 |
| E2E (s) ↓ | GemLite PTX | **13.89** | **23.09** | **35.49** | **60.38** | **28.79** | **50.03** | **78.70** | **136.01** |
|  | CUTLASS | 14.93 | 24.56 | 37.73 | 64.31 | 30.87 | 53.00 | 83.21 | 143.90 |
|  | Humming | 16.22 | 30.71 | 50.46 | 90.35 | 33.42 | 65.30 | 108.70 | 195.85 |

</details>

<details>
<summary>Glimmer · FP8 channel · DFlash</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | **2.93** | **8.89** | **14.92** | **26.98** | **6.60** | **18.05** | **31.40** | **58.20** |
|  | CUTLASS | 3.13 | 9.48 | 15.88 | 28.76 | 7.01 | 19.11 | 33.23 | 61.63 |
|  | Humming | 4.78 | 14.41 | 24.13 | 43.64 | 10.29 | 28.17 | 48.90 | 90.46 |
| Decode (tok/s) ↑ | GemLite PTX | 99.18 | 62.03 | **36.45** | **18.07** | **104.41** | **53.12** | **29.16** | **15.41** |
|  | CUTLASS | 100.72 | **64.77** | 33.32 | 16.31 | 99.06 | 51.49 | 27.90 | 14.11 |
|  | Humming | **102.32** | 53.50 | 24.82 | 11.89 | 98.93 | 46.32 | 21.28 | 10.62 |
| E2E (s) ↓ | GemLite PTX | **8.08** | **17.16** | **29.25** | **55.50** | **16.40** | **37.84** | **66.74** | **125.66** |
|  | CUTLASS | 8.20 | 17.69 | 31.61 | 60.13 | 17.34 | 39.58 | 69.92 | 133.63 |
|  | Humming | 9.77 | 24.31 | 45.23 | 87.29 | 20.63 | 51.74 | 97.23 | 188.44 |
| Draft acceptance (%) | GemLite PTX | 12.27 | 12.88 | 15.38 | 15.12 | 13.57 | 12.61 | 12.74 | 13.33 |
|  | CUTLASS | 13.77 | 15.14 | 14.17 | 13.86 | 13.77 | 13.39 | 14.08 | 13.70 |
|  | Humming | 13.77 | 15.65 | 14.04 | 14.59 | 13.41 | 15.89 | 13.40 | 13.60 |

</details>

### Gemma 4 31B

Gemma 4 used Triton attention, chunked prefill and FP8 KV cache, without a drafter.

- **NVFP4** · <https://huggingface.co/RedHatAI/gemma-4-31B-it-NVFP4>
- **FP8 block** · <https://huggingface.co/RedHatAI/gemma-4-31B-it-FP8-block>

<details>
<summary>Gemma 4 · NVFP4 · No drafter</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | **3.18** | **10.58** | **18.51** | **34.38** | **8.84** | **28.19** | **52.10** | **99.90** |
|  | CUTLASS | 3.34 | 11.13 | 19.37 | 35.87 | 9.16 | 29.13 | 53.64 | 102.66 |
|  | Humming | 3.87 | 12.64 | 21.93 | 40.51 | 10.21 | 31.95 | 58.56 | 111.71 |
|  | CuTe-DSL (B12X) | 3.63 | 11.92 | 20.73 | 38.37 | 9.73 | 30.64 | 56.28 | 107.54 |
|  | CuTe-DSL (FlashInfer B12X) | 3.61 | 11.87 | 20.65 | 38.24 | 9.71 | 30.56 | 56.17 | 107.30 |
| Decode (tok/s) ↑ | GemLite PTX | **61.58** | **35.85** | **20.70** | **11.33** | **58.36** | **26.05** | **14.21** | **7.58** |
|  | CUTLASS | 56.97 | 34.09 | 19.88 | 10.94 | 54.24 | 25.03 | 13.79 | 7.39 |
|  | Humming | 56.85 | 32.85 | 18.67 | 10.14 | 54.15 | 24.25 | 13.17 | 7.01 |
|  | CuTe-DSL (B12X) | 55.32 | 32.81 | 19.02 | 10.42 | 52.76 | 24.30 | 13.35 | 7.16 |
|  | CuTe-DSL (FlashInfer B12X) | 56.14 | 33.17 | 19.14 | 10.48 | 53.50 | 24.49 | 13.42 | 7.18 |
| E2E (s) ↓ | GemLite PTX | **11.48** | **25.09** | **43.35** | **79.57** | **26.37** | **68.33** | **124.59** | **235.19** |
|  | CUTLASS | 12.31 | 26.39 | 45.23 | 82.65 | 28.02 | 70.89 | 128.35 | 241.27 |
|  | Humming | 12.86 | 28.53 | 49.50 | 91.03 | 29.10 | 75.15 | 136.78 | 257.92 |
|  | CuTe-DSL (B12X) | 12.87 | 27.79 | 47.77 | 87.49 | 29.12 | 73.67 | 133.41 | 250.73 |
|  | CuTe-DSL (FlashInfer B12X) | 12.72 | 27.58 | 47.52 | 87.09 | 28.83 | 73.28 | 132.90 | 249.97 |

</details>

<details>
<summary>Gemma 4 · FP8 block · No drafter</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | **4.85** | **15.58** | **26.87** | **49.52** | **12.18** | **37.37** | **68.02** | **129.29** |
|  | CUTLASS | 4.89 | 15.79 | 27.15 | 49.95 | 12.26 | 37.63 | 68.43 | 130.00 |
|  | Humming | 6.74 | 21.20 | 36.25 | 66.42 | 15.93 | 47.65 | 85.83 | 162.14 |
|  | CuTe-DSL (B12X) | 6.21 | 19.69 | 33.70 | 61.71 | 14.79 | 44.76 | 80.83 | 152.69 |
| Decode (tok/s) ↑ | GemLite PTX | **39.63** | **24.95** | **14.89** | **8.32** | **38.29** | **19.46** | **11.11** | **6.27** |
|  | CUTLASS | 37.78 | 24.38 | 14.66 | 8.23 | 36.56 | 19.06 | 10.95 | 6.22 |
|  | Humming | 38.80 | 22.90 | 12.77 | 6.83 | 37.52 | 17.89 | 9.79 | 5.37 |
|  | CuTe-DSL (B12X) | 38.23 | 23.44 | 13.20 | 7.11 | 36.99 | 18.24 | 10.07 | 5.54 |
| E2E (s) ↓ | GemLite PTX | **17.75** | **36.44** | **61.41** | **111.06** | **38.89** | **91.03** | **160.73** | **292.71** |
|  | CUTLASS | 18.42 | 37.11 | 62.23 | 112.16 | 40.24 | 92.36 | 162.50 | 294.90 |
|  | Humming | 19.91 | 44.12 | 76.61 | 141.38 | 43.20 | 106.37 | 191.18 | 353.23 |
|  | CuTe-DSL (B12X) | 19.57 | 42.02 | 72.71 | 133.76 | 42.45 | 102.24 | 183.21 | 337.85 |

</details>

## Reproduce the vLLM runs

Start one server at a time on the same GPU. For GemLite, use the [PTX environment variables](#enable-gemlite-ptx) above. The examples use port 8000.

### Glimmer 1.5 30B arguments

Replace the checkpoint path with the local directory for the precision you want to run.

```bash
vllm serve /path/to/Muse-Glimmer-1.5-30B-NVFP4-MXFP8 \
  --served-model-name bench \
  --host 127.0.0.1 --port 8000 \
  --language-model-only \
  --attention-backend FLASHINFER \
  --max-model-len 73728 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.91
```

| Precision | Checkpoint directory | DFlash assistant inside the checkpoint |
| --- | --- | --- |
| NVFP4 + MXFP8 | `Muse-Glimmer-1.5-30B-NVFP4-MXFP8` | `drafter_mxfp8/` |
| FP8 block | `Muse-Glimmer-1.5-30B-FP8-block` | `assistant/` |
| FP8 channel | `Muse-Glimmer-1.5-30B-FP8-channel` | `assistant/` |

For **DFlash**, append this argument to the Glimmer command and point `model` to the matching assistant.

```bash
--speculative-config '{
  "method": "dflash",
  "model": "/path/to/Muse-Glimmer-1.5-30B-NVFP4-MXFP8/drafter_mxfp8",
  "num_speculative_tokens": 15
}'
```

### Gemma 4 31B arguments

Both Gemma 4 runs used Triton attention, chunked prefill and an FP8 KV cache without a drafter. For FP8 block, replace the model ID with `RedHatAI/gemma-4-31B-it-FP8-block`.

```bash
vllm serve RedHatAI/gemma-4-31B-it-NVFP4 \
  --served-model-name bench \
  --host 127.0.0.1 --port 8000 \
  --language-model-only \
  --attention-backend TRITON_ATTN \
  --enable-chunked-prefill \
  --kv-cache-dtype fp8 \
  --max-model-len 73728 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.91
```

### CUTLASS, Humming and CuTe-DSL

In a clean shell, set `export VLLM_PLUGINS=""` to keep the GemLite plugin out of the reference server. Append the corresponding argument to the same model command.

| Reference | Checkpoints | Additional argument |
| --- | --- | --- |
| FlashInfer CUTLASS | Glimmer NVFP4 + MXFP8, Gemma 4 NVFP4 | `--linear-backend flashinfer_cutlass` |
| vLLM CUTLASS | Glimmer FP8 block or channel, Gemma 4 FP8 block | `--linear-backend cutlass` |
| Humming | All | `--linear-backend humming` |
| CuTe-DSL (B12X) | Glimmer mixed and FP8 block, both Gemma 4 checkpoints | `--linear-backend b12x` |
| CuTe-DSL (FlashInfer B12X) | Gemma 4 NVFP4 | `--linear-backend flashinfer_b12x` |
