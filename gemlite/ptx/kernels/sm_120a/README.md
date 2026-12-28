# GemLite PTX on SM120a

[Supported GPUs](manifest.json) · [GEMM benchmarks](#gemm-benchmarks) · [Attention benchmarks](#attention-benchmarks) · [Glimmer 1.5 30B](#glimmer-15-30b) · [Gemma 4 31B](#gemma-4-31b) · [vLLM commands](#reproduce-the-vllm-runs)

## Kernel cards

| Format | GEMM | Activation quantization | Fused RMSNorm + quantization |
| --- | --- | --- | --- |
| A4W4 NVFP4 | [GEMM](a4w4_dense_nvfp4/README.md) | [Quantize](act_quant_nvfp4/README.md) | [RMSNorm + quantize](rmsnorm_act_quant_nvfp4/README.md) |
| A4W4 MXFP4 | [GEMM](a4w4_dense_mxfp4/README.md) | [Quantize](act_quant_mxfp4/README.md) | [RMSNorm + quantize](rmsnorm_act_quant_mxfp4/README.md) |
| A8W8 MXFP8 | [GEMM](a8w8_dense_mxfp8/README.md) | [Quantize](act_quant_mxfp8/README.md) | [RMSNorm + quantize](rmsnorm_act_quant_mxfp8/README.md) |
| A8W8 block FP8 | [GEMM](a8w8_dense_block_fp8/README.md) | [Quantize](act_quant_fp8_block/README.md) | [RMSNorm + quantize](rmsnorm_act_quant_fp8_block/README.md) |
| A8W8 channel FP8 | [GEMM](a8w8_dense_channel_fp8/README.md) | [Quantize](act_quant_fp8_channel/README.md) | [RMSNorm + quantize](rmsnorm_act_quant_fp8_channel/README.md) |

| Attention | Kernel card |
| --- | --- |
| BF16 paged attention (`head_dim = 128`) | [Attention](attn_hd128_bf16/README.md) |

## Benchmark setup

- NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB), driver `580.95.05`, one GPU per run.
- GemLite `0.7.0` (source build), PyTorch `2.14.0`, CUDA `13.0`, vLLM `0.36.0rc1.dev592+g3b8085b64`, FlashInfer `0.7.7`, CUTLASS `4.5.0`, NVIDIA CUTLASS DSL `4.8.0`, Humming `0.1.21.post1`.

## GEMM benchmarks

Both backends used the same prequantized inputs in 16-layer CUDA graphs with distinct buffers per layer. Before timing each replay, we swept a separate 512 MiB buffer (4× L2). All 16 layers ran back to back.

Each cell shows **CUTLASS time / GemLite PTX time**, averaged geometrically across two GPUs. We used median replay times for the manifest-selected PTX kernel and the fastest CUTLASS finalist on each GPU. **Bold** marks ratios of 1.00× or higher at the displayed precision.

Rows show the projection and K × N. Columns show M, the number of input rows. Glimmer runs a fused QKV projection in vLLM. The isolated K or V row measures a single projection, and the Q shape also matches Glimmer’s output gate.

<details>
<summary>A4W4 NVFP4 · FlashInfer CUTLASS</summary>

| Projection | K×N | M=1 | M=2 | M=4 | M=8 | M=13 | M=16 | M=24 | M=32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | **1.35×** | **1.28×** | **1.15×** | **1.14×** | **1.14×** | **1.15×** | **1.10×** | **1.11×** |
| Glimmer Q / output gate | 6656×4096 | **1.40×** | **1.33×** | **1.19×** | **1.18×** | **1.18×** | **1.19×** | **1.12×** | **1.12×** |
| Glimmer K or V (isolated) | 6656×256 | **2.28×** | **2.27×** | **2.28×** | **2.23×** | **2.19×** | **2.18×** | **2.19×** | **2.22×** |
| Glimmer O | 4096×6656 | **1.29×** | **1.28×** | **1.10×** | **1.08×** | **1.08×** | **1.07×** | **1.05×** | **1.03×** |
| Glimmer gate/up | 6656×39936 | **1.04×** | **1.02×** | **1.02×** | **1.02×** | **1.02×** | **1.01×** | **1.01×** | **1.02×** |
| Glimmer down | 19968×6656 | **1.13×** | **1.12×** | **1.07×** | **1.07×** | **1.08×** | **1.07×** | **1.05×** | **1.06×** |
| Gemma sliding QKV | 5376×16384 | **1.10×** | **1.10×** | **1.05×** | **1.05×** | **1.04×** | **1.04×** | **1.03×** | **1.01×** |
| Gemma sliding O | 8192×5376 | **1.21×** | **1.19×** | **1.08×** | **1.07×** | **1.08×** | **1.07×** | **1.05×** | **1.05×** |
| Gemma full QKV | 5376×20480 | **1.07×** | **1.08×** | **1.04×** | **1.04×** | **1.03×** | **1.03×** | **1.03×** | **1.01×** |
| Gemma full O | 16384×5376 | **1.13×** | **1.12×** | **1.06×** | **1.06×** | **1.05×** | **1.06×** | **1.03×** | **1.01×** |
| Gemma gate/up | 5376×43008 | **1.04×** | **1.04×** | **1.02×** | **1.02×** | **1.02×** | **1.01×** | **1.02×** | **1.02×** |
| Gemma down | 21504×5376 | **1.18×** | **1.16×** | **1.12×** | **1.11×** | **1.09×** | **1.10×** | **1.10×** | **1.09×** |
| Square 8K | 8192×8192 | **1.14×** | **1.12×** | **1.04×** | **1.03×** | **1.04×** | **1.04×** | **1.02×** | **1.02×** |
| Square 16K | 16384×16384 | **1.04×** | **1.03×** | **1.02×** | **1.01×** | **1.01×** | **1.01×** | **1.00×** | **1.00×** |

| Projection | K×N | M=64 | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | **1.02×** | **1.05×** | **1.07×** | **1.01×** | **1.01×** | 0.95× | 0.98× | **1.01×** | **1.00×** |
| Glimmer Q / output gate | 6656×4096 | **1.03×** | **1.05×** | **1.08×** | **1.01×** | 0.95× | 0.96× | **1.01×** | **1.01×** | **1.03×** |
| Glimmer K or V (isolated) | 6656×256 | **2.17×** | **1.97×** | **1.79×** | **1.16×** | **1.06×** | **1.15×** | 0.97× | **1.04×** | **1.02×** |
| Glimmer O | 4096×6656 | **1.03×** | **1.06×** | **1.04×** | **1.01×** | 0.94× | 0.96× | 0.98× | **1.02×** | **1.02×** |
| Glimmer gate/up | 6656×39936 | **1.03×** | **1.04×** | **1.04×** | **1.00×** | **1.03×** | **1.03×** | **1.03×** | **1.03×** | **1.02×** |
| Glimmer down | 19968×6656 | **1.05×** | **1.10×** | **1.01×** | 0.98× | 0.98× | **1.01×** | **1.01×** | **1.02×** | **1.02×** |
| Gemma sliding QKV | 5376×16384 | **1.02×** | **1.03×** | **1.06×** | 0.97× | **1.03×** | **1.01×** | **1.03×** | **1.03×** | **1.02×** |
| Gemma sliding O | 8192×5376 | **1.00×** | **1.01×** | **1.05×** | **1.00×** | **1.02×** | **1.02×** | **1.03×** | **1.02×** | **1.01×** |
| Gemma full QKV | 5376×20480 | **1.01×** | **1.04×** | **1.05×** | **1.04×** | 0.96× | **1.03×** | **1.03×** | **1.03×** | **1.02×** |
| Gemma full O | 16384×5376 | **1.02×** | **1.02×** | **1.02×** | 0.99× | **1.02×** | **1.02×** | **1.05×** | **1.01×** | **1.00×** |
| Gemma gate/up | 5376×43008 | **1.03×** | **1.04×** | **1.04×** | **1.03×** | **1.02×** | **1.03×** | **1.03×** | **1.03×** | **1.02×** |
| Gemma down | 21504×5376 | **1.07×** | **1.08×** | **1.04×** | 0.99× | **1.02×** | **1.02×** | **1.05×** | **1.00×** | 0.99× |
| Square 8K | 8192×8192 | **1.00×** | **1.02×** | **1.04×** | 0.93× | 0.97× | **1.03×** | **1.01×** | **1.03×** | **1.02×** |
| Square 16K | 16384×16384 | 0.99× | 0.97× | **1.03×** | 0.99× | **1.02×** | **1.01×** | **1.03×** | **1.02×** | **1.11×** |

</details>

<details>
<summary>A4W4 MXFP4 · CUTLASS C++</summary>

| Projection | K×N | M=1 | M=2 | M=4 | M=8 | M=13 | M=16 | M=24 | M=32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | **1.31×** | **1.26×** | **1.14×** | **1.13×** | **1.13×** | **1.15×** | **1.11×** | **1.11×** |
| Glimmer Q / output gate | 6656×4096 | **1.36×** | **1.30×** | **1.16×** | **1.16×** | **1.15×** | **1.16×** | **1.12×** | **1.11×** |
| Glimmer K or V (isolated) | 6656×256 | **2.22×** | **2.21×** | **2.20×** | **2.18×** | **2.13×** | **2.14×** | **2.14×** | **2.13×** |
| Glimmer O | 4096×6656 | **1.30×** | **1.28×** | **1.10×** | **1.10×** | **1.08×** | **1.07×** | **1.07×** | **1.07×** |
| Glimmer gate/up | 6656×39936 | **1.06×** | **1.04×** | **1.03×** | **1.03×** | **1.02×** | **1.02×** | **1.03×** | **1.03×** |
| Glimmer down | 19968×6656 | **1.12×** | **1.11×** | **1.07×** | **1.06×** | **1.07×** | **1.06×** | **1.07×** | **1.05×** |
| Gemma sliding QKV | 5376×16384 | **1.12×** | **1.11×** | **1.05×** | **1.05×** | **1.05×** | **1.04×** | **1.03×** | **1.03×** |
| Gemma sliding O | 8192×5376 | **1.21×** | **1.21×** | **1.08×** | **1.07×** | **1.08×** | **1.08×** | **1.05×** | **1.05×** |
| Gemma full QKV | 5376×20480 | **1.09×** | **1.10×** | **1.05×** | **1.05×** | **1.04×** | **1.04×** | **1.04×** | **1.03×** |
| Gemma full O | 16384×5376 | **1.12×** | **1.12×** | **1.05×** | **1.04×** | **1.05×** | **1.05×** | **1.03×** | **1.03×** |
| Gemma gate/up | 5376×43008 | **1.05×** | **1.05×** | **1.02×** | **1.02×** | **1.02×** | **1.02×** | **1.02×** | **1.03×** |
| Gemma down | 21504×5376 | **1.16×** | **1.14×** | **1.10×** | **1.09×** | **1.09×** | **1.10×** | **1.09×** | **1.06×** |
| Square 8K | 8192×8192 | **1.14×** | **1.14×** | **1.05×** | **1.05×** | **1.04×** | **1.04×** | **1.03×** | **1.04×** |
| Square 16K | 16384×16384 | **1.05×** | **1.04×** | **1.02×** | **1.02×** | **1.01×** | **1.02×** | **1.01×** | 0.99× |

| Projection | K×N | M=64 | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | **1.02×** | **1.06×** | **1.09×** | **1.09×** | **1.06×** | **1.01×** | **1.03×** | **1.00×** | **1.06×** |
| Glimmer Q / output gate | 6656×4096 | **1.03×** | **1.07×** | **1.08×** | **1.09×** | **1.05×** | **1.05×** | **1.09×** | **1.06×** | **1.09×** |
| Glimmer K or V (isolated) | 6656×256 | **2.10×** | **1.90×** | **1.65×** | **1.40×** | **1.19×** | **1.17×** | **1.02×** | **1.07×** | **1.06×** |
| Glimmer O | 4096×6656 | **1.08×** | **1.05×** | **1.09×** | **1.08×** | **1.00×** | **1.05×** | **1.04×** | **1.08×** | **1.09×** |
| Glimmer gate/up | 6656×39936 | **1.04×** | **1.06×** | **1.07×** | **1.04×** | **1.09×** | **1.08×** | **1.09×** | **1.09×** | **1.09×** |
| Glimmer down | 19968×6656 | **1.04×** | **1.11×** | **1.00×** | **1.04×** | **1.02×** | **1.01×** | **1.01×** | **1.06×** | **1.05×** |
| Gemma sliding QKV | 5376×16384 | **1.03×** | **1.03×** | **1.08×** | **1.06×** | **1.09×** | **1.06×** | **1.08×** | **1.09×** | **1.09×** |
| Gemma sliding O | 8192×5376 | 0.98× | **1.01×** | **1.05×** | **1.08×** | **1.06×** | **1.08×** | **1.08×** | **1.01×** | **1.07×** |
| Gemma full QKV | 5376×20480 | **1.02×** | **1.03×** | **1.09×** | **1.10×** | **1.06×** | **1.08×** | **1.09×** | **1.09×** | **1.09×** |
| Gemma full O | 16384×5376 | 0.97× | **1.02×** | **1.04×** | **1.07×** | **1.06×** | **1.06×** | **1.06×** | **1.01×** | **1.03×** |
| Gemma gate/up | 5376×43008 | **1.04×** | **1.05×** | **1.06×** | **1.09×** | **1.05×** | **1.09×** | **1.09×** | **1.09×** | **1.08×** |
| Gemma down | 21504×5376 | **1.04×** | **1.07×** | **1.06×** | **1.06×** | **1.05×** | **1.05×** | **1.06×** | 0.98× | **1.02×** |
| Square 8K | 8192×8192 | **1.03×** | **1.03×** | **1.05×** | **1.02×** | **1.06×** | **1.08×** | **1.05×** | **1.09×** | **1.08×** |
| Square 16K | 16384×16384 | **1.00×** | **1.02×** | **1.02×** | **1.04×** | **1.06×** | **1.02×** | **1.06×** | **1.06×** | **1.15×** |

</details>

<details>
<summary>A8W8 MXFP8 · FlashInfer CUTLASS</summary>

| Projection | K×N | M=1 | M=2 | M=4 | M=8 | M=13 | M=16 | M=24 | M=32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | **1.20×** | **1.22×** | **1.18×** | **1.18×** | **1.18×** | **1.18×** | **1.17×** | **1.17×** |
| Glimmer Q / output gate | 6656×4096 | **1.24×** | **1.26×** | **1.20×** | **1.20×** | **1.19×** | **1.19×** | **1.17×** | **1.17×** |
| Glimmer K or V (isolated) | 6656×256 | **2.10×** | **2.10×** | **2.10×** | **2.09×** | **2.09×** | **2.11×** | **2.07×** | **2.05×** |
| Glimmer O | 4096×6656 | **1.17×** | **1.13×** | **1.14×** | **1.15×** | **1.15×** | **1.15×** | **1.03×** | **1.03×** |
| Glimmer gate/up | 6656×39936 | **1.05×** | **1.04×** | **1.04×** | **1.05×** | **1.05×** | **1.05×** | **1.03×** | **1.03×** |
| Glimmer down | 19968×6656 | **1.09×** | **1.09×** | **1.09×** | **1.09×** | **1.09×** | **1.09×** | **1.05×** | **1.05×** |
| Gemma sliding QKV | 5376×16384 | **1.09×** | **1.07×** | **1.06×** | **1.07×** | **1.07×** | **1.07×** | **1.04×** | **1.04×** |
| Gemma sliding O | 8192×5376 | **1.11×** | **1.13×** | **1.09×** | **1.09×** | **1.09×** | **1.07×** | **1.07×** | **1.07×** |
| Gemma full QKV | 5376×20480 | **1.07×** | **1.05×** | **1.05×** | **1.06×** | **1.06×** | **1.06×** | **1.03×** | **1.03×** |
| Gemma full O | 16384×5376 | **1.06×** | **1.07×** | **1.05×** | **1.04×** | **1.04×** | **1.04×** | **1.04×** | **1.03×** |
| Gemma gate/up | 5376×43008 | **1.05×** | **1.04×** | **1.04×** | **1.04×** | **1.04×** | **1.04×** | **1.03×** | **1.03×** |
| Gemma down | 21504×5376 | **1.14×** | **1.15×** | **1.13×** | **1.13×** | **1.13×** | **1.13×** | **1.13×** | **1.13×** |
| Square 8K | 8192×8192 | **1.07×** | **1.06×** | **1.05×** | **1.06×** | **1.06×** | **1.06×** | 0.99× | 0.98× |
| Square 16K | 16384×16384 | **1.02×** | **1.02×** | **1.01×** | **1.01×** | **1.01×** | **1.01×** | **1.00×** | **1.00×** |

| Projection | K×N | M=64 | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | **1.01×** | **1.03×** | **1.05×** | **1.03×** | **1.13×** | **1.22×** | **1.14×** | **1.11×** | **1.12×** |
| Glimmer Q / output gate | 6656×4096 | 0.99× | **1.05×** | **1.04×** | **1.03×** | **1.13×** | **1.05×** | **1.14×** | **1.09×** | **1.15×** |
| Glimmer K or V (isolated) | 6656×256 | **2.01×** | **1.87×** | **1.79×** | **1.61×** | **1.28×** | **1.17×** | **1.00×** | **1.10×** | **1.08×** |
| Glimmer O | 4096×6656 | **1.04×** | **1.05×** | **1.03×** | **1.13×** | **1.07×** | **1.05×** | **1.04×** | **1.11×** | **1.11×** |
| Glimmer gate/up | 6656×39936 | **1.04×** | **1.07×** | **1.13×** | **1.08×** | **1.12×** | **1.11×** | **1.13×** | **1.13×** | **1.14×** |
| Glimmer down | 19968×6656 | **1.04×** | **1.12×** | **1.23×** | **1.52×** | **1.27×** | **1.13×** | **1.05×** | **1.17×** | **1.16×** |
| Gemma sliding QKV | 5376×16384 | **1.03×** | **1.05×** | **1.09×** | **1.06×** | **1.12×** | **1.08×** | **1.13×** | **1.13×** | **1.14×** |
| Gemma sliding O | 8192×5376 | 0.95× | 0.99× | **1.02×** | **1.02×** | **1.11×** | **1.11×** | **1.11×** | **1.07×** | **1.09×** |
| Gemma full QKV | 5376×20480 | **1.02×** | **1.04×** | **1.21×** | **1.12×** | **1.03×** | **1.13×** | **1.12×** | **1.12×** | **1.13×** |
| Gemma full O | 16384×5376 | 0.97× | **1.00×** | **1.01×** | **1.02×** | **1.11×** | **1.11×** | **1.10×** | **1.04×** | **1.07×** |
| Gemma gate/up | 5376×43008 | **1.04×** | **1.04×** | **1.14×** | **1.10×** | **1.08×** | **1.11×** | **1.12×** | **1.12×** | **1.12×** |
| Gemma down | 21504×5376 | **1.06×** | **1.08×** | **1.11×** | **1.05×** | **1.14×** | **1.14×** | **1.10×** | **1.07×** | **1.10×** |
| Square 8K | 8192×8192 | **1.01×** | 0.91× | **1.01×** | **1.18×** | **1.07×** | **1.11×** | **1.06×** | **1.12×** | **1.11×** |
| Square 16K | 16384×16384 | 0.99× | **1.01×** | **1.11×** | **1.10×** | **1.10×** | **1.05×** | **1.10×** | **1.12×** | **1.47×** |

</details>

<details>
<summary>A8W8 block FP8 · vLLM / FlashInfer CUTLASS</summary>

| Projection | K×N | M=1 | M=2 | M=4 | M=8 | M=13 | M=16 | M=24 | M=32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | **1.11×** | **1.07×** | **1.06×** | **1.06×** | **1.05×** | **1.05×** | **1.05×** | **1.04×** |
| Glimmer Q / output gate | 6656×4096 | **1.17×** | **1.11×** | **1.09×** | **1.08×** | **1.06×** | **1.05×** | **1.06×** | **1.05×** |
| Glimmer K or V (isolated) | 6656×256 | **2.79×** | **2.81×** | **2.80×** | **2.73×** | **2.71×** | **2.70×** | **2.74×** | **2.75×** |
| Glimmer O | 4096×6656 | **1.13×** | **1.12×** | **1.11×** | **1.12×** | **1.11×** | **1.11×** | **1.09×** | **1.09×** |
| Glimmer gate/up | 6656×39936 | **1.03×** | **1.02×** | **1.02×** | **1.02×** | **1.02×** | **1.03×** | **1.03×** | **1.03×** |
| Glimmer down | 19968×6656 | **1.05×** | **1.03×** | **1.03×** | **1.03×** | **1.03×** | **1.03×** | **1.03×** | **1.03×** |
| Gemma sliding QKV | 5376×16384 | **1.06×** | **1.03×** | **1.03×** | **1.04×** | **1.04×** | **1.04×** | **1.04×** | **1.04×** |
| Gemma sliding O | 8192×5376 | **1.07×** | **1.04×** | **1.04×** | **1.03×** | **1.03×** | **1.03×** | **1.03×** | **1.03×** |
| Gemma full QKV | 5376×20480 | **1.04×** | **1.03×** | **1.04×** | **1.04×** | **1.04×** | **1.04×** | **1.04×** | **1.04×** |
| Gemma full O | 16384×5376 | **1.02×** | **1.02×** | **1.02×** | **1.02×** | **1.01×** | **1.01×** | **1.02×** | **1.02×** |
| Gemma gate/up | 5376×43008 | **1.03×** | **1.02×** | **1.03×** | **1.03×** | **1.03×** | **1.03×** | **1.03×** | **1.04×** |
| Gemma down | 21504×5376 | **1.08×** | **1.07×** | **1.07×** | **1.07×** | **1.07×** | **1.06×** | **1.08×** | **1.08×** |
| Square 8K | 8192×8192 | **1.06×** | **1.03×** | **1.04×** | **1.04×** | **1.03×** | **1.03×** | **1.03×** | **1.02×** |
| Square 16K | 16384×16384 | **1.01×** | **1.01×** | **1.01×** | **1.01×** | **1.01×** | **1.01×** | **1.01×** | **1.01×** |

| Projection | K×N | M=64 | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | 0.97× | **1.05×** | **1.04×** | **1.03×** | **1.00×** | **1.12×** | **1.01×** | **1.01×** | **1.00×** |
| Glimmer Q / output gate | 6656×4096 | **1.02×** | **1.08×** | **1.00×** | **1.02×** | **1.06×** | **1.01×** | **1.02×** | **1.01×** | **1.00×** |
| Glimmer K or V (isolated) | 6656×256 | **2.42×** | **3.27×** | **2.98×** | **4.45×** | **3.11×** | **2.06×** | **1.47×** | **1.09×** | **1.04×** |
| Glimmer O | 4096×6656 | **1.07×** | **1.04×** | **1.03×** | **1.18×** | **1.04×** | **1.00×** | **1.00×** | **1.01×** | **1.01×** |
| Glimmer gate/up | 6656×39936 | **1.03×** | **1.03×** | 0.99× | **1.00×** | 0.99× | 0.98× | 0.98× | 0.98× | **1.01×** |
| Glimmer down | 19968×6656 | 0.99× | **1.00×** | **1.11×** | **1.31×** | **1.10×** | **1.03×** | **1.01×** | **1.05×** | **1.05×** |
| Gemma sliding QKV | 5376×16384 | **1.05×** | **1.12×** | 0.94× | **1.02×** | **1.00×** | 0.99× | 0.99× | 0.99× | **1.00×** |
| Gemma sliding O | 8192×5376 | 0.99× | **1.00×** | 0.99× | **1.01×** | **1.00×** | **1.00×** | **1.00×** | **1.00×** | **1.00×** |
| Gemma full QKV | 5376×20480 | **1.04×** | **1.01×** | **1.04×** | **1.02×** | **1.00×** | 0.99× | 0.99× | 0.99× | 0.99× |
| Gemma full O | 16384×5376 | **1.02×** | **1.00×** | 0.93× | **1.00×** | 0.99× | 0.99× | 0.99× | 0.99× | 0.98× |
| Gemma gate/up | 5376×43008 | **1.02×** | **1.01×** | **1.02×** | **1.00×** | 0.99× | 0.99× | 0.98× | 0.98× | **1.00×** |
| Gemma down | 21504×5376 | **1.02×** | **1.08×** | 0.99× | **1.02×** | **1.01×** | **1.04×** | 0.99× | **1.01×** | **1.01×** |
| Square 8K | 8192×8192 | **1.03×** | **1.02×** | **1.01×** | **1.00×** | **1.00×** | 0.99× | 0.99× | 0.99× | 0.99× |
| Square 16K | 16384×16384 | 0.97× | **1.05×** | 0.90× | **1.00×** | 0.99× | 0.99× | 0.99× | **1.02×** | **1.02×** |

</details>

<details>
<summary>A8W8 channel FP8 · vLLM CUTLASS</summary>

| Projection | K×N | M=1 | M=2 | M=4 | M=8 | M=13 | M=16 | M=24 | M=32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | **1.18×** | **1.15×** | **1.14×** | **1.14×** | **1.15×** | **1.16×** | **1.17×** | **1.17×** |
| Glimmer Q / output gate | 6656×4096 | **1.22×** | **1.16×** | **1.16×** | **1.15×** | **1.17×** | **1.17×** | **1.18×** | **1.19×** |
| Glimmer K or V (isolated) | 6656×256 | **2.53×** | **2.45×** | **2.46×** | **1.79×** | **1.81×** | **1.84×** | **1.93×** | **1.94×** |
| Glimmer O | 4096×6656 | **1.21×** | **1.13×** | **1.18×** | **1.18×** | **1.18×** | **1.19×** | **1.15×** | **1.16×** |
| Glimmer gate/up | 6656×39936 | **1.05×** | **1.04×** | **1.04×** | **1.04×** | **1.04×** | **1.04×** | **1.04×** | **1.04×** |
| Glimmer down | 19968×6656 | **1.07×** | **1.07×** | **1.05×** | **1.04×** | **1.05×** | **1.05×** | **1.03×** | **1.03×** |
| Gemma sliding QKV | 5376×16384 | **1.08×** | **1.06×** | **1.06×** | **1.06×** | **1.07×** | **1.07×** | **1.06×** | **1.06×** |
| Gemma sliding O | 8192×5376 | **1.07×** | **1.00×** | **1.11×** | **1.12×** | **1.12×** | **1.13×** | **1.15×** | **1.14×** |
| Gemma full QKV | 5376×20480 | **1.07×** | **1.05×** | **1.06×** | **1.06×** | **1.06×** | **1.06×** | **1.06×** | **1.06×** |
| Gemma full O | 16384×5376 | **1.06×** | **1.05×** | **1.06×** | **1.07×** | **1.07×** | **1.07×** | **1.08×** | **1.09×** |
| Gemma gate/up | 5376×43008 | **1.05×** | **1.04×** | **1.05×** | **1.05×** | **1.05×** | **1.05×** | **1.04×** | **1.05×** |
| Gemma down | 21504×5376 | **1.06×** | **1.05×** | **1.04×** | **1.05×** | **1.05×** | **1.05×** | **1.06×** | **1.07×** |
| Square 8K | 8192×8192 | **1.08×** | **1.08×** | **1.08×** | **1.08×** | **1.09×** | **1.09×** | **1.08×** | **1.09×** |
| Square 16K | 16384×16384 | **1.03×** | **1.02×** | **1.04×** | **1.04×** | **1.04×** | **1.04×** | **1.04×** | **1.04×** |

| Projection | K×N | M=64 | M=128 | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | **1.13×** | **1.12×** | **1.32×** | **1.04×** | **1.08×** | **1.16×** | **1.13×** | **1.12×** | **1.09×** |
| Glimmer Q / output gate | 6656×4096 | **1.14×** | **1.13×** | **1.34×** | **1.03×** | **1.15×** | **1.03×** | **1.12×** | **1.07×** | **1.09×** |
| Glimmer K or V (isolated) | 6656×256 | **2.31×** | **1.96×** | **1.78×** | **4.35×** | **3.01×** | **2.29×** | **1.48×** | **1.11×** | **1.14×** |
| Glimmer O | 4096×6656 | **1.20×** | **1.36×** | **1.18×** | **1.21×** | **1.03×** | **1.03×** | **1.00×** | **1.06×** | **1.05×** |
| Glimmer gate/up | 6656×39936 | **1.05×** | 0.99× | **1.26×** | **1.00×** | **1.06×** | **1.05×** | **1.08×** | **1.07×** | **1.07×** |
| Glimmer down | 19968×6656 | **1.04×** | **1.23×** | **1.33×** | **1.29×** | **1.05×** | **1.05×** | **1.02×** | **1.12×** | **1.10×** |
| Gemma sliding QKV | 5376×16384 | **1.06×** | **1.01×** | **1.21×** | **1.02×** | **1.07×** | **1.04×** | **1.08×** | **1.08×** | **1.08×** |
| Gemma sliding O | 8192×5376 | **1.07×** | **1.08×** | **1.35×** | **1.01×** | **1.05×** | **1.05×** | **1.10×** | **1.05×** | **1.04×** |
| Gemma full QKV | 5376×20480 | **1.06×** | **1.04×** | **1.33×** | **1.09×** | 0.99× | **1.07×** | **1.07×** | **1.06×** | **1.07×** |
| Gemma full O | 16384×5376 | **1.04×** | **1.08×** | **1.32×** | **1.01×** | **1.05×** | **1.05×** | **1.08×** | **1.04×** | **1.02×** |
| Gemma gate/up | 5376×43008 | **1.05×** | **1.04×** | **1.31×** | **1.05×** | **1.04×** | **1.05×** | **1.07×** | **1.06×** | **1.06×** |
| Gemma down | 21504×5376 | **1.05×** | **1.05×** | **1.28×** | **1.03×** | **1.08×** | **1.11×** | **1.06×** | **1.07×** | **1.04×** |
| Square 8K | 8192×8192 | **1.12×** | **1.14×** | **1.27×** | **1.06×** | **1.00×** | **1.05×** | **1.02×** | **1.05×** | **1.05×** |
| Square 16K | 16384×16384 | **1.05×** | **1.00×** | **1.26×** | **1.00×** | **1.04×** | **1.00×** | **1.05×** | **1.10×** | **1.48×** |

</details>

### Memory bandwidth at M = 1

For 1 × 16,384 × 16,384, effective bandwidth counts one read of the packed weights, activations and scales, plus one BF16 output write. It excludes padding and cache traffic.

The NVIDIA RTX PRO 6000 Blackwell Server Edition has a theoretical memory bandwidth of **1,597 GB/s**.

| Format | GemLite PTX (GB/s) | GemLite % of peak | CUTLASS (GB/s) | CUTLASS % of peak |
| --- | ---: | ---: | ---: | ---: |
| NVFP4 | **1,489.7** | **93.3%** | 1,433.3 | 89.7% |
| MXFP4 | **1,486.5** | **93.1%** | 1,411.5 | 88.4% |
| MXFP8 | **1,508.0** | **94.4%** | 1,480.5 | 92.7% |
| FP8 block | **1,494.7** | **93.6%** | 1,480.6 | 92.7% |
| FP8 channel | **1,504.1** | **94.2%** | 1,453.7 | 91.0% |

### Compute throughput at M = K = N = 16,384

Throughput counts 2 × M × K × N operations. Both tables use the geometric mean of the per-layer timings on two GPUs.

At its maximum SM clock of 2,430 MHz, the NVIDIA RTX PRO 6000 Blackwell Server Edition (188 SMs) has a theoretical dense Tensor Core peak of **1,871.2 TFLOP/s for FP4** and **935.6 TFLOP/s for FP8**.

**Clock-adjusted estimates** use the peak at **2,212.0 MHz**, the median SM clock at ≥99% utilization during a separate run on one GPU. This shared estimate includes tactic screening and cache eviction. Individual kernels can run at different clocks.

| Format | GemLite PTX (TFLOP/s) | Clock-adjusted % of peak | CUTLASS (TFLOP/s) | Clock-adjusted % of peak |
| --- | ---: | ---: | ---: | ---: |
| NVFP4 | **1,568.0** | **92.1%** | 1,406.6 | 82.6% |
| MXFP4 | **1,614.4** | **94.8%** | 1,399.5 | 82.2% |
| MXFP8 | **772.1** | **90.7%** | 524.5 | 61.6% |
| FP8 block | **736.8** | **86.5%** | 722.7 | 84.9% |
| FP8 channel | **798.8** | **93.8%** | 540.0 | 63.4% |

The GPU can sustain high boost clocks for extended periods. Power and thermal limits can keep it below the maximum clock during long runs.

## Attention benchmarks

Paged BF16 attention (`head_dim = 128`, page size 16) in 16-layer CUDA graphs with distinct `Q`, `KV`, and `O` buffers per layer. Before timing each replay, we swept a separate 512 MiB buffer (4× L2). All 16 layers ran back to back using the manifest-selected PTX kernel (`ptx.set_autotune(None)`, zero Python/PyTorch dispatch overhead).

Each cell shows **FlashAttention time / GemLite PTX time** (FlashAttention via FlashInfer FA2 on prefill/verify/drafter, and the faster of FlashInfer FA2 and FlashInfer Tensor-Core Decode on decode `Q = 1`). On RTX PRO 6000 Blackwell (188 SMs), theoretical BF16 Tensor Core peak is **467.8 TFLOP/s** at 2,430 MHz (**425.8 TFLOP/s** clock-adjusted at 2,212.0 MHz, matching the GEMM table), and theoretical memory bandwidth is **1,597 GB/s**.

<details>
<summary>Prefill (full causal & sliding window w = 2048) · FlashInfer FA2</summary>

| Shape | H_q / H_kv | Q × KV | Window | Speedup vs FlashAttention | GemLite PTX (µs) | FlashAttention (µs) | GemLite TFLOP/s | Clock-adjusted % of peak |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Glimmer 4K full | 32 / 2 | 4096 × 4096 | full | **1.22×** | 456.1 | 554.0 | 301.4 | 70.8% |
| Glimmer 8K full | 32 / 2 | 8192 × 8192 | full | **1.14×** | 1508.5 | 1724.7 | 364.5 | 85.6% |
| Glimmer 16K full | 32 / 2 | 16384 × 16384 | full | **1.07×** | 5873.1 | 6303.8 | 374.4 | 87.9% |
| Glimmer 16K @ 32K | 32 / 2 | 16384 × 32768 | full | **1.05×** | 17795.7 | 18665.8 | 370.7 | 87.1% |
| Glimmer 16K @ 64K | 32 / 2 | 16384 × 65536 | full | **1.04×** | 41536.3 | 42996.3 | 370.6 | 87.0% |
| Glimmer 16K sliding | 32 / 2 | 16384 × 16384 | 2048 | **1.01×** | 1487.1 | 1497.1 | 346.6 | 81.4% |
| Llama 3 16K full | 64 / 8 | 16384 × 16384 | full | **1.06×** | 11843.0 | 12509.4 | 371.4 | 87.2% |
| Qwen 16K full (G = 7) | 28 / 4 | 16384 × 16384 | full | **1.08×** | 5171.3 | 5604.3 | 372.1 | 87.4% |

</details>

<details>
<summary>Decode (Q = 1, full causal & sliding window w = 2048) · Best of FlashInfer FA2 / Decode</summary>

| Shape | H_q / H_kv | B × KV | Window | Speedup vs FlashAttention | GemLite PTX (µs) | FlashAttention (µs) | GemLite GB/s | % of peak BW |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Glimmer B=1 KV=4K | 32 / 2 | 1 × 4096 | full | **1.10×** | 10.37 | 11.39 | 405 | 25.4% |
| Glimmer B=1 KV=32K | 32 / 2 | 1 × 32768 | full | **1.14×** | 31.90 | 36.48 | 1,052 | 65.9% |
| Glimmer B=1 KV=64K | 32 / 2 | 1 × 65536 | full | **1.09×** | 53.79 | 58.66 | 1,248 | 78.1% |
| Glimmer B=4 KV=32K | 32 / 2 | 4 × 32768 | full | **1.03×** | 98.81 | 102.01 | 1,358 | 85.0% |
| Glimmer B=8 KV=32K | 32 / 2 | 8 × 32768 | full | **1.02×** | 186.84 | 189.86 | 1,437 | 90.0% |
| Glimmer B=16 KV=32K | 32 / 2 | 16 × 32768 | full | **1.01×** | 362.13 | 364.98 | 1,483 | 92.9% |
| Glimmer B=16 KV=64K | 32 / 2 | 16 × 65536 | full | **1.00×** | 711.91 | 715.41 | 1,508 | 94.4% |
| Glimmer B=8 sliding | 32 / 2 | 8 × 32768 | 2048 | **1.12×** | 20.43 | 22.88 | 821 | 51.4% |
| Glimmer B=16 sliding | 32 / 2 | 16 × 65536 | 2048 | **1.09×** | 31.67 | 34.63 | 1,059 | 66.3% |
| Llama 3 B=1 KV=32K | 64 / 8 | 1 × 32768 | full | **1.03×** | 97.95 | 101.31 | 1,370 | 85.8% |
| Llama 3 B=8 KV=32K | 64 / 8 | 8 × 32768 | full | **1.01×** | 708.96 | 713.63 | 1,515 | 94.9% |
| Llama 3 B=1 KV=32K | 32 / 8 | 1 × 32768 | full | **1.04×** | 97.78 | 101.21 | 1,373 | 86.0% |
| Qwen B=8 KV=32K (G = 7) | 28 / 4 | 8 × 32768 | full | **1.01×** | 359.63 | 363.46 | 1,493 | 93.5% |
| MHA B=1 KV=16K (G = 1) | 32 / 32 | 1 × 16384 | full | **1.02×** | 183.89 | 187.95 | 1,460 | 91.4% |

</details>

<details>
<summary>Speculative Verify (Q = 16, causal) & DFlash2 Drafter (Q = 16, non-causal, w = 2048) · FlashInfer FA2</summary>

| Shape | H_q / H_kv | B × KV | Mode | Speedup vs FlashAttention | GemLite PTX (µs) | FlashAttention (µs) | GemLite GB/s | % of peak BW |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Glimmer Verify B=1 KV=32K | 32 / 2 | 1 × 32768 | causal full | **1.01×** | 40.07 | 40.32 | 837 | 52.4% |
| Glimmer Verify B=4 KV=32K | 32 / 2 | 4 × 32768 | causal full | 0.99× | 122.38 | 121.64 | 1,097 | 68.7% |
| Glimmer Verify B=8 KV=32K | 32 / 2 | 8 × 32768 | causal full | 0.99× | 237.34 | 236.04 | 1,131 | 70.8% |
| Glimmer Verify B=8 KV=64K | 32 / 2 | 8 × 65536 | causal full | 0.99× | 450.62 | 445.15 | 1,191 | 74.6% |
| Glimmer Verify B=16 KV=32K | 32 / 2 | 16 × 32768 | causal full | **1.03×** | 453.46 | 465.82 | 1,184 | 74.1% |
| Glimmer Verify B=16 KV=64K | 32 / 2 | 16 × 65536 | causal full | **1.08×** | 879.04 | 945.06 | 1,221 | 76.5% |
| Glimmer Verify B=8 sliding | 32 / 2 | 8 × 32768 | causal w=2048 | **1.19×** | 27.13 | 32.38 | 618 | 38.7% |
| Glimmer Verify B=16 sliding | 32 / 2 | 16 × 65536 | causal w=2048 | **1.20×** | 46.72 | 55.87 | 718 | 45.0% |
| DFlash2 Drafter B=1 | 32 / 8 | 1 × 2048 | non-causal w=2048 | **1.01×** | 15.49 | 15.62 | 542 | 33.9% |
| DFlash2 Drafter B=4 | 32 / 8 | 4 × 2048 | non-causal w=2048 | **1.11×** | 33.54 | 37.07 | 1,001 | 62.7% |
| DFlash2 Drafter B=8 | 32 / 8 | 8 × 2048 | non-causal w=2048 | **1.18×** | 53.66 | 63.10 | 1,251 | 78.3% |
| DFlash2 Drafter B=16 | 32 / 8 | 16 × 2048 | non-causal w=2048 | **1.18×** | 99.71 | 117.47 | 1,346 | 84.3% |

</details>

## vLLM benchmarks

### Enable GemLite PTX

vLLM discovers the installed GemLite plugin automatically. The benchmarks used these settings for prequantized checkpoints.

```bash
export VLLM_GEMLITE_ENABLE=1              # Route supported linear layers through GemLite
export GEMLITE_BACKEND=ptx                # Use the native PTX backend
export VLLM_GEMLITE_FUSE_RMSNORM_QUANT=1  # Fuse eligible RMSNorm and quantization operations (default)
export VLLM_USE_RUST_FRONTEND=1           # Match the Rust frontend used by reference backends
```

All runs — both standard and DFlash — ran from a single unified codebase using the default kernel policy (`GEMLITE_GEMM_ORDERED_K=0`), allowing Split-K and Stream-K kernels without hurting draft acceptance.

By default, all benchmarked kernels were JIT-compiled by NVIDIA driver `580.95.05`, which ships `ptxas` `13.0` (`V13.0.94`). You can also set `GEMLITE_PTXAS_PATH=/path/to/ptxas` to compile `.ptx` kernels with a specific `ptxas` binary instead (cached on disk under `${XDG_CACHE_HOME:-$HOME/.cache}/gemlite/ptxas`); testing with `ptxas` `13.5.79` yielded **1.2–2.1% faster** large-M GEMM kernels across NVFP4, MXFP4, MXFP8 and FP8 channel.

### Benchmark setup and metrics

We benchmarked GemLite PTX, CUTLASS, CuTe-DSL and Humming in vLLM using the same prequantized checkpoints, prompts and seeds for each comparison. We used the default compiler settings, allowed FlashInfer to select any supported tactic, including Stream-K, and set a 16,384-token batch budget. All backends ran with vLLM’s Rust frontend (`VLLM_USE_RUST_FRONTEND=1` for GemLite).

After two warmups, we submitted one wave of 1, 4, 8 or 16 requests together per setting. Runs used text-only prompts, greedy decoding and CUDA graphs for decode. All GemLite runs were freshly measured from a single unified tree on the original GPUs against the archived reference measurements.

Each column shows **prompt length × requests submitted together**. The 32K and 64K prompts generated 512 and 1,024 tokens per request, respectively.
TTFT, decode throughput and E2E are request medians. **Bold** marks the best displayed time or throughput.

- **TTFT** is time to first token in seconds, including queueing and prefill.
- **Decode** is tokens per second per request from first to last token, including scheduling pauses. Requests can start decoding at different times.
- **E2E** is time in seconds from submission to stream completion.
- **ms/round** for one request is the time from first to last token divided by vLLM’s draft-round count. For concurrent requests, we average intervals between streamed token groups while all requests are decoding. A dash means no complete interval was shared or the interval count differed from vLLM’s draft count.

With this vLLM configuration, Humming uses BF16 activations and FP8 weights (**A16W8**) for both block and channel FP8. We therefore exclude it from the **A8W8** comparisons.

**Measurement notes**

- **TorchInductor fused RoPE consistency**: TorchInductor can generate different tiled RoPE/epilogue kernels when a custom GEMM op hides its output allocation internally. GemLite PTX exposes explicit pre-allocated output tensors (`gemlite::ptx_gemm_out` / `gemlite::forward_functional_ptx_out`, matching vLLM’s CUTLASS convention) so Inductor generates consistent fused RoPE kernels across runs without relying on compiler non-determinism.
- **Multi-GPU GEMM sweep and clock estimate**: The 1,190-cell GEMM sweep parallelized format groups across all 8 identical GPUs while interleaving GemLite PTX and CUTLASS in the same CUDA-graph timing loop on each GPU; clock-adjusted peak estimates reuse the single-GPU `2,212.0 MHz` clock sample.
- **Greedy DFlash acceptance variance**: Fixed-length greedy generation (`ignore_eos=True`) can occasionally hit repetitive tails on individual requests on any backend, shifting single-cell acceptance (for example, on FP8 channel `64K ×1`, the FlashInfer attention baseline fell into a repetitive tail with 47 distinct tokens in the last 200 vs 116–133 for GemLite attention, inflating single-prompt acceptance to `16.16%`, while 4-way A/B pooled acceptance across `32K/64K ×1/4/8` was `14.163%` for GemLite attention vs `14.057%` for FlashInfer, and `64K ×16` converged to `13.72%` vs `13.68%`/`13.70%`). Reported TTFT, Decode and E2E are request medians and `ms/round` measures per-step kernel latency directly.

### Glimmer 1.5 30B

`GemLite (GEMM + Attn)` runs GemLite PTX end-to-end — GEMMs, fused RMSNorm/activation quantization, and `GEMLITE_PTX` paged attention on both the target model and the DFlash2 drafter (auto-selected when `VLLM_GEMLITE_ENABLE=1 GEMLITE_BACKEND=ptx`). `GemLite (GEMM only)` and all reference backends used FlashInfer attention (`--attention-backend FLASHINFER`). The mixed checkpoint uses **MXFP8 attention projections, an MXFP8 output head and NVFP4 MLPs**. With DFlash, it uses an **MXFP8 drafter**. The FP8 block and channel checkpoints use BF16 output heads and drafters with matching FP8 scaling.

Glimmer FP8 channel uses dynamic per-token activation scales and per-channel weight scales. The installed B12X tensor FP8 kernel requires static per-tensor scales, so the channel tables omit CuTe-DSL.

DFlash proposed 15 tokens per step at every concurrency. GemLite fused 104 RMSNorm operations with PTX quantization in the Glimmer target. The assistant uses BF16 inputs for the grouped convolutions between RMSNorm and projection.

**Pooled DFlash acceptance** uses the total accepted tokens divided by the total proposed across all eight settings per configuration. Fresh compiler runs can change normalization rounding, draft acceptance and decode speed, particularly for a single request.

| Glimmer configuration | GemLite (GEMM + Attn) | GemLite (GEMM only) | CUTLASS | Humming | CuTe-DSL (B12X) |
|---|---:|---:|---:|---:|---:|
| NVFP4 + MXFP8 | 14.147% | 14.257% | 14.205% | 14.201% | 13.958% |
| FP8 block | 13.817% | 14.199% | 13.910% | — | 13.811% |
| FP8 channel | 13.763% | 14.222% | 13.875% | — | — |

<details>
<summary>Glimmer · Mixed MXFP8 + NVFP4 · No drafter</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite (GEMM + Attn) | **1.95** | **5.76** | 9.74 | **17.62** | **4.55** | **12.23** | **21.31** | **39.53** |
|  | GemLite (GEMM only) | 1.96 | 5.79 | **9.72** | 17.65 | 4.59 | 12.33 | 21.48 | 39.90 |
|  | CUTLASS | 2.26 | 6.73 | 11.28 | 20.40 | 5.19 | 13.99 | 24.37 | 45.25 |
|  | Humming | 2.54 | 7.54 | 12.64 | 22.90 | 5.74 | 15.51 | 27.01 | 50.11 |
|  | CuTe-DSL (B12X) | 2.61 | 7.75 | 13.01 | 23.51 | 5.87 | 15.90 | 27.65 | 51.28 |
| Decode (tok/s) ↑ | GemLite (GEMM + Attn) | **72.00** | **53.14** | **35.88** | 21.64 | **70.57** | **46.07** | **30.12** | **17.91** |
|  | GemLite (GEMM only) | 68.75 | 52.54 | 35.75 | **21.70** | 67.38 | 45.46 | 29.90 | 17.75 |
|  | CUTLASS | 61.67 | 47.75 | 32.20 | 19.41 | 60.60 | 41.56 | 27.25 | 16.13 |
|  | Humming | 62.43 | 46.95 | 30.74 | 18.09 | 61.33 | 40.74 | 26.10 | 15.21 |
|  | CuTe-DSL (B12X) | 59.81 | 45.14 | 29.64 | 17.51 | 58.79 | 39.28 | 25.31 | 14.77 |
| E2E (s) ↓ | GemLite (GEMM + Attn) | **9.05** | **15.47** | **24.05** | 41.27 | **19.04** | **34.66** | **55.42** | **96.72** |
|  | GemLite (GEMM only) | 9.39 | 15.61 | 24.08 | **41.23** | 19.77 | 35.05 | 55.84 | 97.62 |
|  | CUTLASS | 10.54 | 17.54 | 27.23 | 46.77 | 22.07 | 38.87 | 62.10 | 108.76 |
|  | Humming | 10.73 | 18.57 | 29.36 | 51.20 | 22.42 | 40.94 | 66.40 | 117.51 |
|  | CuTe-DSL (B12X) | 11.15 | 19.22 | 30.35 | 52.76 | 23.28 | 42.26 | 68.29 | 120.66 |

</details>

<details>
<summary>Glimmer · Mixed MXFP8 + NVFP4 · DFlash</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite (GEMM + Attn) | **1.96** | **5.83** | **9.91** | **17.95** | **4.59** | **12.41** | **21.65** | **40.25** |
|  | GemLite (GEMM only) | 1.99 | 5.99 | 10.05 | 18.21 | 4.67 | 12.67 | 22.12 | 41.08 |
|  | CUTLASS | 2.29 | 6.92 | 11.59 | 21.00 | 5.29 | 14.42 | 25.07 | 46.51 |
|  | Humming | 2.58 | 7.78 | 13.03 | 23.58 | 5.86 | 15.97 | 27.77 | 51.51 |
|  | CuTe-DSL (B12X) | 2.66 | 8.08 | 13.52 | 24.40 | 6.00 | 16.42 | 28.56 | 53.02 |
| Decode (tok/s) ↑ | GemLite (GEMM + Attn) | **173.42** | **96.47** | **53.83** | **26.82** | **172.03** | **80.77** | **45.56** | **22.06** |
|  | GemLite (GEMM only) | 140.30 | 89.20 | 53.33 | 25.88 | 132.05 | 75.00 | 42.03 | 21.16 |
|  | CUTLASS | 142.90 | 83.40 | 45.24 | 22.94 | 140.73 | 70.73 | 35.93 | 18.90 |
|  | Humming | 141.15 | 82.08 | 41.84 | 19.59 | 123.35 | 64.38 | 34.82 | 17.32 |
|  | CuTe-DSL (B12X) | 136.77 | 79.11 | 40.65 | 18.21 | 135.08 | 63.41 | 33.76 | 17.24 |
| E2E (s) ↓ | GemLite (GEMM + Attn) | **4.91** | **11.30** | **19.66** | **37.22** | **10.54** | **25.06** | **45.05** | **86.42** |
|  | GemLite (GEMM only) | 5.63 | 11.87 | 20.26 | 37.99 | 12.42 | 26.86 | 47.39 | 89.22 |
|  | CUTLASS | 5.87 | 13.26 | 23.19 | 43.29 | 12.56 | 29.71 | 53.19 | 100.24 |
|  | Humming | 6.20 | 14.42 | 25.56 | 49.59 | 14.15 | 32.35 | 57.58 | 111.66 |
|  | CuTe-DSL (B12X) | 6.39 | 15.04 | 26.43 | 52.45 | 13.57 | 33.10 | 59.54 | 112.93 |
| ms/round ↓ | GemLite (GEMM + Attn) | **18.19** | **20.19** | **23.27** | **32.10** | **18.47** | **21.49** | **25.87** | **37.36** |
|  | GemLite (GEMM only) | 20.81 | 22.61 | 26.58 | 36.64 | 21.40 | 24.47 | 30.48 | 45.17 |
|  | CUTLASS | 22.35 | 24.21 | 28.72 | 39.86 | 22.93 | 26.12 | 32.63 | 48.31 |
|  | Humming | 22.21 | 24.35 | 28.80 | 43.77 | 22.78 | 26.25 | 32.79 | 51.88 |
|  | CuTe-DSL (B12X) | 23.35 | 25.23 | 29.77 | 41.14 | 23.89 | 27.12 | 33.66 | 49.33 |
| Draft acceptance (%) | GemLite (GEMM + Attn) | 14.40 | 13.45 | 15.03 | 14.58 | 14.55 | 15.12 | 14.30 | 13.49 |
|  | GemLite (GEMM only) | 12.80 | 13.41 | 15.14 | 15.03 | 12.19 | 13.76 | 14.13 | 14.16 |
|  | CUTLASS | 15.08 | 13.84 | 14.19 | 15.13 | 14.85 | 14.17 | 13.86 | 13.93 |
|  | Humming | 14.23 | 13.68 | 14.08 | 14.71 | 12.11 | 13.01 | 14.43 | 14.40 |
|  | CuTe-DSL (B12X) | 15.08 | 13.44 | 14.09 | 14.66 | 14.85 | 13.66 | 13.53 | 13.86 |

</details>

<details>
<summary>Glimmer · FP8 block · No drafter</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite (GEMM + Attn) | **3.05** | **9.08** | **15.28** | **27.60** | **6.75** | **18.33** | **31.85** | **59.01** |
|  | GemLite (GEMM only) | 3.08 | 9.18 | 15.37 | 27.78 | 6.83 | 18.54 | 32.20 | 59.66 |
|  | CUTLASS | 3.19 | 9.50 | 15.93 | 28.80 | 7.05 | 19.12 | 33.27 | 61.65 |
|  | CuTe-DSL (B12X) | 4.18 | 12.44 | 20.81 | 37.57 | 9.01 | 24.47 | 42.51 | 78.68 |
| Decode (tok/s) ↑ | GemLite (GEMM + Attn) | **47.47** | **35.76** | **24.18** | **14.64** | **46.84** | **31.82** | **21.17** | **12.73** |
|  | GemLite (GEMM only) | 46.04 | 35.41 | 24.06 | 14.61 | 45.44 | 31.49 | 21.01 | 12.62 |
|  | CUTLASS | 43.32 | 33.74 | 23.05 | 14.04 | 42.78 | 30.13 | 20.20 | 12.19 |
|  | CuTe-DSL (B12X) | 43.43 | 31.46 | 20.34 | 11.64 | 42.89 | 27.93 | 17.95 | 10.30 |
| E2E (s) ↓ | GemLite (GEMM + Attn) | **13.81** | **23.53** | **36.53** | **62.58** | **28.60** | **50.83** | **80.40** | **139.49** |
|  | GemLite (GEMM only) | 14.18 | 23.77 | 36.71 | 62.83 | 29.35 | 51.38 | 81.13 | 140.84 |
|  | CUTLASS | 14.99 | 24.81 | 38.21 | 65.26 | 30.96 | 53.43 | 84.14 | 145.72 |
|  | CuTe-DSL (B12X) | 15.95 | 28.94 | 46.10 | 81.57 | 32.87 | 61.64 | 99.85 | 178.22 |

</details>

<details>
<summary>Glimmer · FP8 block · DFlash</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite (GEMM + Attn) | **3.12** | **9.38** | **15.84** | **28.67** | **6.97** | **18.97** | **33.02** | **61.27** |
|  | GemLite (GEMM only) | 3.14 | 9.48 | 15.90 | 28.79 | 7.02 | 19.15 | 33.33 | 61.79 |
|  | CUTLASS | 3.26 | 9.84 | 16.50 | 29.89 | 7.27 | 19.82 | 34.49 | 63.89 |
|  | CuTe-DSL (B12X) | 4.25 | 12.85 | 21.47 | 38.76 | 9.22 | 25.24 | 43.80 | 81.04 |
| Decode (tok/s) ↑ | GemLite (GEMM + Attn) | **119.45** | 63.57 | **34.79** | **17.27** | 105.78 | **55.55** | **29.46** | **14.99** |
|  | GemLite (GEMM only) | 104.74 | **65.25** | 33.71 | 16.89 | **106.96** | 49.82 | 28.84 | 14.63 |
|  | CUTLASS | 96.26 | 60.84 | 32.57 | 16.08 | 98.40 | 50.54 | 27.10 | 13.95 |
|  | CuTe-DSL (B12X) | 101.17 | 55.76 | 26.92 | 13.08 | 98.73 | 43.16 | 23.22 | 11.47 |
| E2E (s) ↓ | GemLite (GEMM + Attn) | **7.40** | 17.65 | **30.56** | **58.59** | 16.64 | **38.04** | **68.06** | **129.76** |
|  | GemLite (GEMM only) | 8.02 | **17.55** | 31.17 | 59.22 | **16.58** | 39.88 | 69.64 | 131.99 |
|  | CUTLASS | 8.57 | 18.43 | 32.65 | 61.53 | 17.67 | 40.48 | 72.12 | 137.06 |
|  | CuTe-DSL (B12X) | 9.30 | 22.61 | 40.57 | 77.83 | 19.58 | 49.01 | 88.14 | 169.70 |
| ms/round ↓ | GemLite (GEMM + Attn) | **26.57** | **28.92** | **33.10** | **45.00** | **26.79** | **30.18** | **35.70** | **50.64** |
|  | GemLite (GEMM only) | 29.22 | 31.57 | 36.49 | 49.77 | 29.79 | 33.46 | 40.51 | 58.54 |
|  | CUTLASS | 30.51 | 32.54 | 38.22 | 53.63 | 31.03 | 34.45 | 42.19 | 62.26 |
|  | CuTe-DSL (B12X) | 32.17 | 34.21 | 38.92 | 55.99 | 32.69 | 36.12 | 42.90 | 64.66 |
| Draft acceptance (%) | GemLite (GEMM + Attn) | 14.49 | 13.11 | 15.20 | 14.77 | 12.23 | 13.29 | 13.55 | 13.49 |
|  | GemLite (GEMM only) | 13.73 | 15.47 | 14.85 | 14.53 | 14.58 | 12.69 | 14.13 | 14.16 |
|  | CUTLASS | 12.91 | 14.23 | 13.94 | 14.41 | 13.71 | 14.03 | 13.46 | 13.87 |
|  | CuTe-DSL (B12X) | 15.37 | 15.19 | 14.22 | 14.38 | 14.87 | 13.19 | 14.01 | 13.24 |

</details>

<details>
<summary>Glimmer · FP8 channel · No drafter</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite (GEMM + Attn) | **2.86** | **8.49** | **14.31** | **25.86** | **6.38** | **17.26** | **30.04** | **55.69** |
|  | GemLite (GEMM only) | 2.89 | 8.59 | 14.40 | 26.07 | 6.46 | 17.47 | 30.41 | 56.39 |
|  | CUTLASS | 3.14 | 9.32 | 15.61 | 28.28 | 6.95 | 18.82 | 32.74 | 60.68 |
| Decode (tok/s) ↑ | GemLite (GEMM + Attn) | **48.54** | **36.48** | **24.96** | **15.30** | **47.87** | **32.50** | **21.81** | **13.21** |
|  | GemLite (GEMM only) | 47.02 | 36.16 | 24.84 | 15.23 | 46.38 | 32.17 | 21.65 | 13.10 |
|  | CUTLASS | 43.33 | 33.87 | 23.21 | 14.21 | 42.77 | 30.23 | 20.36 | 12.31 |
| E2E (s) ↓ | GemLite (GEMM + Attn) | **13.38** | **22.64** | **34.89** | **59.33** | **27.75** | **49.06** | **77.16** | **133.27** |
|  | GemLite (GEMM only) | 13.76 | 22.87 | 35.07 | 59.68 | 28.51 | 49.58 | 77.88 | 134.64 |
|  | CUTLASS | 14.93 | 24.56 | 37.73 | 64.31 | 30.87 | 53.00 | 83.21 | 143.90 |

</details>

<details>
<summary>Glimmer · FP8 channel · DFlash</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite (GEMM + Attn) | **2.87** | **8.64** | **14.58** | **26.40** | **6.47** | **17.57** | **30.59** | **56.76** |
|  | GemLite (GEMM only) | 2.89 | 8.75 | 14.66 | 26.54 | 6.51 | 17.76 | 30.89 | 57.28 |
|  | CUTLASS | 3.13 | 9.48 | 15.88 | 28.76 | 7.01 | 19.11 | 33.23 | 61.63 |
| Decode (tok/s) ↑ | GemLite (GEMM + Attn) | 120.78 | **70.62** | **37.17** | 18.67 | 101.73 | 58.10 | **31.42** | **15.87** |
|  | GemLite (GEMM only) | **125.65** | 69.48 | 35.29 | **18.72** | **118.65** | **62.37** | 29.91 | 15.58 |
|  | CUTLASS | 100.72 | 64.77 | 33.32 | 16.31 | 99.06 | 51.49 | 27.90 | 14.11 |
| E2E (s) ↓ | GemLite (GEMM + Attn) | 7.10 | **16.11** | **28.56** | **54.07** | 16.52 | **35.97** | **63.79** | **120.49** |
|  | GemLite (GEMM only) | **6.96** | 16.49 | 29.29 | 54.67 | **15.13** | 37.07 | 65.44 | 123.35 |
|  | CUTLASS | 8.20 | 17.69 | 31.61 | 60.13 | 17.34 | 39.58 | 69.92 | 133.63 |
| ms/round ↓ | GemLite (GEMM + Attn) | **25.96** | **27.99** | **32.43** | **43.57** | **26.19** | **29.30** | **35.02** | **49.01** |
|  | GemLite (GEMM only) | 28.24 | 30.35 | 35.83 | 48.13 | 28.84 | 32.28 | 39.76 | 56.68 |
|  | CUTLASS | 30.38 | 32.11 | 37.87 | 56.67 | 30.92 | 34.03 | 41.87 | 65.25 |
| Draft acceptance (%) | GemLite (GEMM + Attn) | 14.23 | 14.37 | 14.59 | 14.68 | 11.09 | 13.16 | 13.11 | 13.72 |
|  | GemLite (GEMM only) | 17.04 | 14.88 | 14.54 | 14.79 | 16.16 | 14.41 | 13.89 | 13.73 |
|  | CUTLASS | 13.77 | 15.14 | 14.17 | 13.86 | 13.77 | 13.39 | 14.08 | 13.70 |

</details>

### Gemma 4 31B

Both checkpoints used Triton attention, chunked prefill and FP8 KV cache. GemLite fused GELU, gate multiplication and activation quantization in all 60 layers, with and without DFlash.

- **NVFP4** · <https://huggingface.co/RedHatAI/gemma-4-31B-it-NVFP4>
- **FP8 block** · <https://huggingface.co/RedHatAI/gemma-4-31B-it-FP8-block>

With DFlash, both targets used the same BF16 drafter, <https://huggingface.co/z-lab/gemma-4-31B-it-DFlash>, with **7 draft tokens** per round. vLLM selected FlashInfer attention for the drafter. The target and drafter both used FP8 KV cache.

Gemma 4 DFlash benchmarks are capped at concurrency 8 because with `--gpu-memory-utilization 0.91` and the BF16 drafter, KV cache capacity saturates at concurrency 16 and serializes 32K/64K requests into sequential waves.

**Pooled DFlash acceptance** divides the total accepted tokens by the total proposed across all six settings per checkpoint.

| Gemma 4 configuration | GemLite | CUTLASS | Humming | CuTe-DSL (B12X) | CuTe-DSL (FlashInfer B12X) |
|---|---:|---:|---:|---:|---:|
| NVFP4 | 25.265% | 24.991% | 24.639% | 24.905% | 24.969% |
| FP8 block | 25.317% | 25.311% | — | 25.612% | — |

<details>
<summary>Gemma 4 · NVFP4 · No drafter</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | **3.18** | **10.58** | **18.50** | **34.40** | **8.84** | **28.20** | **52.12** | **99.95** |
|  | CUTLASS | 3.34 | 11.13 | 19.37 | 35.87 | 9.16 | 29.13 | 53.64 | 102.66 |
|  | Humming | 3.87 | 12.64 | 21.93 | 40.51 | 10.21 | 31.95 | 58.56 | 111.71 |
|  | CuTe-DSL (B12X) | 3.63 | 11.92 | 20.73 | 38.37 | 9.73 | 30.64 | 56.28 | 107.54 |
|  | CuTe-DSL (FlashInfer B12X) | 3.61 | 11.87 | 20.65 | 38.24 | 9.71 | 30.56 | 56.17 | 107.30 |
| Decode (tok/s) ↑ | GemLite PTX | **61.59** | **35.85** | **20.69** | **11.33** | **58.39** | **26.05** | **14.19** | **7.57** |
|  | CUTLASS | 56.97 | 34.09 | 19.88 | 10.94 | 54.24 | 25.03 | 13.79 | 7.39 |
|  | Humming | 56.85 | 32.85 | 18.67 | 10.14 | 54.15 | 24.25 | 13.17 | 7.01 |
|  | CuTe-DSL (B12X) | 55.32 | 32.81 | 19.02 | 10.42 | 52.76 | 24.30 | 13.35 | 7.16 |
|  | CuTe-DSL (FlashInfer B12X) | 56.14 | 33.17 | 19.14 | 10.48 | 53.50 | 24.49 | 13.42 | 7.18 |
| E2E (s) ↓ | GemLite PTX | **11.48** | **25.10** | **43.36** | **79.58** | **26.36** | **68.34** | **124.71** | **235.28** |
|  | CUTLASS | 12.31 | 26.39 | 45.23 | 82.65 | 28.02 | 70.89 | 128.35 | 241.27 |
|  | Humming | 12.86 | 28.53 | 49.50 | 91.03 | 29.10 | 75.15 | 136.78 | 257.92 |
|  | CuTe-DSL (B12X) | 12.87 | 27.79 | 47.77 | 87.49 | 29.12 | 73.67 | 133.41 | 250.73 |
|  | CuTe-DSL (FlashInfer B12X) | 12.72 | 27.58 | 47.52 | 87.09 | 28.83 | 73.28 | 132.90 | 249.97 |

</details>

<details>
<summary>Gemma 4 · NVFP4 · DFlash</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 64K ×1 | 64K ×4 | 64K ×8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | **3.26** | **13.19** | **20.89** | **9.01** | **30.87** | **54.75** |
|  | CUTLASS | 3.42 | 13.74 | 21.75 | 9.32 | 31.77 | 56.20 |
|  | Humming | 3.95 | 15.60 | 24.66 | 10.35 | 34.91 | 61.49 |
|  | CuTe-DSL (B12X) | 3.71 | 14.73 | 23.28 | 9.87 | 33.46 | 59.02 |
|  | CuTe-DSL (FlashInfer B12X) | 3.68 | 14.66 | 23.16 | 9.83 | 33.31 | 58.82 |
| Decode (tok/s) ↑ | GemLite PTX | **118.07** | **73.28** | 31.48 | **111.61** | **40.40** | **18.98** |
|  | CUTLASS | 115.18 | 67.28 | **31.75** | 102.18 | 38.47 | 18.55 |
|  | Humming | 109.75 | 67.75 | 28.70 | 99.65 | 38.28 | 17.69 |
|  | CuTe-DSL (B12X) | 100.60 | 67.89 | 29.30 | 98.12 | 38.79 | 18.34 |
|  | CuTe-DSL (FlashInfer B12X) | 100.85 | 71.50 | 29.29 | 99.49 | 38.04 | 18.04 |
| E2E (s) ↓ | GemLite PTX | **7.59** | **20.70** | **37.11** | **18.17** | **57.15** | **109.13** |
|  | CUTLASS | 7.86 | 21.47 | 38.12 | 19.33 | 59.62 | 112.11 |
|  | Humming | 8.61 | 23.83 | 42.86 | 20.62 | 63.25 | 120.67 |
|  | CuTe-DSL (B12X) | 8.79 | 22.62 | 41.11 | 20.30 | 61.69 | 116.04 |
|  | CuTe-DSL (FlashInfer B12X) | 8.75 | 22.39 | 40.63 | 20.11 | 61.59 | 116.26 |
| ms/round ↓ | GemLite PTX | **24.18** | **29.42** | **35.81** | **25.39** | **34.36** | **45.14** |
|  | CUTLASS | 25.35 | 30.50 | 37.02 | 26.63 | 35.43 | 46.39 |
|  | Humming | 25.44 | 30.59 | 36.82 | 26.66 | 35.61 | 46.20 |
|  | CuTe-DSL (B12X) | 25.78 | 31.07 | 36.85 | 27.15 | 36.03 | 46.26 |
|  | CuTe-DSL (FlashInfer B12X) | 25.46 | 30.71 | 37.12 | 26.85 | 35.63 | 46.52 |
| Draft acceptance (%) | GemLite PTX | 26.50 | 24.09 | 24.34 | 26.20 | 26.20 | 25.40 |
|  | CUTLASS | 27.43 | 24.23 | 27.05 | 24.58 | 23.67 | 24.80 |
|  | Humming | 25.84 | 23.18 | 23.58 | 23.75 | 25.62 | 25.14 |
|  | CuTe-DSL (B12X) | 22.77 | 24.76 | 23.86 | 23.77 | 25.06 | 25.70 |
|  | CuTe-DSL (FlashInfer B12X) | 22.40 | 25.91 | 24.84 | 23.87 | 24.35 | 25.44 |

</details>

<details>
<summary>Gemma 4 · FP8 block · No drafter</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | **4.71** | **15.12** | **26.10** | **48.12** | **11.88** | **36.56** | **66.60** | **126.61** |
|  | CUTLASS | 4.89 | 15.79 | 27.15 | 49.95 | 12.26 | 37.63 | 68.43 | 130.00 |
|  | CuTe-DSL (B12X) | 6.21 | 19.69 | 33.70 | 61.71 | 14.79 | 44.76 | 80.83 | 152.69 |
| Decode (tok/s) ↑ | GemLite PTX | **39.52** | **25.20** | **15.13** | **8.48** | **38.17** | **19.63** | **11.23** | **6.36** |
|  | CUTLASS | 37.78 | 24.38 | 14.66 | 8.23 | 36.56 | 19.06 | 10.95 | 6.22 |
|  | CuTe-DSL (B12X) | 38.23 | 23.44 | 13.20 | 7.11 | 36.99 | 18.24 | 10.07 | 5.54 |
| E2E (s) ↓ | GemLite PTX | **17.64** | **35.75** | **60.09** | **108.53** | **38.68** | **89.71** | **158.31** | **287.90** |
|  | CUTLASS | 18.42 | 37.11 | 62.23 | 112.16 | 40.24 | 92.36 | 162.50 | 294.90 |
|  | CuTe-DSL (B12X) | 19.57 | 42.02 | 72.71 | 133.76 | 42.45 | 102.24 | 183.21 | 337.85 |

</details>

<details>
<summary>Gemma 4 · FP8 block · DFlash</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 64K ×1 | 64K ×4 | 64K ×8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite PTX | **4.78** | **18.50** | **29.28** | **12.07** | 39.95 | **67.12** |
|  | CUTLASS | 4.98 | 19.13 | 30.27 | 12.43 | **39.51** | 67.94 |
|  | CuTe-DSL (B12X) | 6.28 | 23.67 | 37.46 | 14.99 | 47.03 | 80.00 |
| Decode (tok/s) ↑ | GemLite PTX | **78.60** | **55.37** | **23.63** | 76.61 | **32.75** | **17.24** |
|  | CUTLASS | 75.40 | 54.57 | 22.80 | **80.13** | 29.65 | 16.77 |
|  | CuTe-DSL (B12X) | 71.29 | 50.68 | 19.85 | 77.97 | 27.05 | 14.65 |
| E2E (s) ↓ | GemLite PTX | **11.29** | **28.34** | **50.81** | 25.42 | **72.83** | **136.58** |
|  | CUTLASS | 11.75 | 29.38 | 52.70 | **25.20** | 74.55 | 137.17 |
|  | CuTe-DSL (B12X) | 13.45 | 34.67 | 63.39 | 28.11 | 85.94 | 160.98 |
| ms/round ↓ | GemLite PTX | **33.17** | **38.48** | **45.39** | **34.50** | **43.45** | — |
|  | CUTLASS | 34.58 | 39.78 | 46.51 | 35.76 | 44.76 | — |
|  | CuTe-DSL (B12X) | 34.30 | 41.29 | 47.97 | 35.75 | 46.22 | — |
| Draft acceptance (%) | GemLite PTX | 23.10 | 24.96 | 25.63 | 23.66 | 25.49 | 25.53 |
|  | CUTLASS | 22.96 | 25.15 | 25.49 | 26.65 | 26.56 | 24.66 |
|  | CuTe-DSL (B12X) | 20.64 | 25.51 | 26.01 | 25.57 | 25.90 | 25.65 |

</details>

## Reproduce the vLLM runs

Start one server at a time on the same GPU. For GemLite, use the [PTX environment variables](#enable-gemlite-ptx) above. The examples use port 8000. To compare runs, keep the checkpoint, prompts, seeds and output lengths fixed.

### Glimmer 1.5 30B arguments

Use the local prequantized checkpoint for the precision you want to run. We quantized only the decoder attention and MLP weights for the FP8 block and channel targets.

```bash
vllm serve /path/to/Muse-Glimmer-1.5-30B-NVFP4-MXFP8 \
  --served-model-name bench \
  --host 127.0.0.1 --port 8000 \
  --language-model-only \
  --max-model-len 73728 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.91
```

With `VLLM_GEMLITE_ENABLE=1 GEMLITE_BACKEND=ptx`, omitting `--attention-backend` automatically selects `GEMLITE_PTX` for both the target model and the DFlash2 drafter (`GemLite (GEMM + Attn)`). Pass `--attention-backend FLASHINFER` for `GemLite (GEMM only)` or reference backends.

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

Use the following command for NVFP4. For FP8 block, replace the model ID with `RedHatAI/gemma-4-31B-it-FP8-block`.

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

For **DFlash** on either Gemma 4 checkpoint, append this argument.

```bash
--speculative-config '{
  "method": "dflash",
  "model": "z-lab/gemma-4-31B-it-DFlash",
  "num_speculative_tokens": 7
}'
```

### CUTLASS, Humming and CuTe-DSL

In a clean shell, set `export VLLM_PLUGINS=""` to keep the GemLite plugin out of the reference server. Append the corresponding argument to the same model command.

| Reference | Checkpoints | Additional argument |
| --- | --- | --- |
| FlashInfer CUTLASS | Glimmer NVFP4 + MXFP8, Gemma 4 NVFP4 | `--linear-backend flashinfer_cutlass` |
| vLLM CUTLASS | Glimmer FP8 block or channel, Gemma 4 FP8 block | `--linear-backend cutlass` |
| Humming | Glimmer NVFP4 + MXFP8, Gemma 4 NVFP4 | `--linear-backend humming` |
| CuTe-DSL (B12X) | Glimmer mixed and FP8 block, both Gemma 4 checkpoints | `--linear-backend b12x` |
| CuTe-DSL (FlashInfer B12X) | Gemma 4 NVFP4 | `--linear-backend flashinfer_b12x` |
