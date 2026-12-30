# GemLite PTX on SM120a

Hand-tuned native PTX kernels for NVIDIA Blackwell (`sm_120a`) — quantized dense GEMMs, fused RMSNorm + activation quantization, and paged BF16 / FP8-KV attention — built on pure `libcuda` with zero CUDA-toolkit, cuBLAS, or FlashInfer runtime dependencies, native C++ CUDA-graph autotuning, and drop-in vLLM integration.

[Tested GPUs & setup](#tested-gpus-and-setup) · [Highlights](#highlights) · [Kernel cards](#kernel-cards) · [Supported GPUs](manifest.json) · [RTX PRO 6000](#rtx-pro-6000-blackwell--raw-benchmarks) · [RTX 5090](#geforce-rtx-5090--raw-benchmarks) · [RTX PRO 4000](#rtx-pro-4000-blackwell--raw-benchmarks) · [vLLM benchmarks](#vllm-benchmarks-rtx-pro-6000-blackwell) · [vLLM commands](#reproduce-the-vllm-runs)

## Tested GPUs and setup

All PTX kernels in this directory were **developed and hand-tuned on the NVIDIA RTX PRO 6000 Blackwell Server Edition** (Driver `580.95.05`, CUDA `13.0`). They were also validated out-of-the-box — **without any PTX modification** — on the **NVIDIA GeForce RTX 5090** (Driver `595.112.13`, CUDA `13.2`) and **NVIDIA RTX PRO 4000 Blackwell** (Driver `595.112.07`, CUDA `13.2`), with per-GPU `max`-autotuned dispatch profiles merged into every shared `manifest.json`. While the unmodified kernels already outperform CUTLASS, FlashInfer, and Triton across the vast majority of shapes on all three GPUs, target-specific fine-grained PTX optimizations could improve GeForce RTX 5090 and RTX PRO 4000 performance even further.

| GPU | Role | VRAM / SMs / Peak BW | Driver | CUDA | Software stack |
| --- | --- | --- | --- | --- | --- |
| **NVIDIA RTX PRO 6000 Blackwell Server Edition** | Primary development & vLLM serving target | 96 GB · 188 SMs · 1,597 GB/s | `580.95.05` | `13.0` | GemLite `0.7.0`, PyTorch `2.14.0`, vLLM `0.36.0rc1.dev592`, FlashInfer `0.7.7`, CUTLASS `4.5.0`, CUTLASS DSL `4.8.0`, Humming `0.1.21.post1` |
| **NVIDIA GeForce RTX 5090** | Out-of-the-box validation (no PTX changes) | 32 GB · 170 SMs · 1,792 GB/s | `595.112.13` | `13.2` | GemLite `0.7.0`, PyTorch `2.14.0+cu132`, FlashInfer `0.7.7`, Triton `3.8.0` |
| **NVIDIA RTX PRO 4000 Blackwell** | Out-of-the-box validation (no PTX changes) | 24 GB · 70 SMs · 672 GB/s | `595.112.07` | `13.2` | GemLite `0.7.0`, PyTorch `2.14.0+cu132`, FlashInfer `0.7.7`, Triton `3.8.0` |

## Highlights

Primary results measured on a single **NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, `sm_120a`, 188 SMs)** with default driver `580.95.05` JIT compilation (no `--enforce-eager`, 4× L2 cache eviction on all raw kernel benchmarks):

- **Dense GEMMs at 91–95% of clock-adjusted Tensor Core peak (`M = K = N = 16,384`):** **1,614.4 TFLOP/s** (`94.8%`) on `MXFP4`, **1,568.0 TFLOP/s** (`92.1%`) on `NVFP4`, **798.8 TFLOP/s** (`93.8%`) on channel `FP8`, and **772.1 TFLOP/s** (`90.7%`) on `MXFP8` — beating CUTLASS by up to **1.48×** on FP8 and **1.15×** on FP4.
- **GEMV (`M = 1`) at 93–94% of theoretical memory bandwidth:** **1,486.5–1,508.0 GB/s** (`93.1%–94.4%` of `1,597 GB/s`) across all five formats (`NVFP4`, `MXFP4`, `MXFP8`, block `FP8`, channel `FP8`), up to **2.28× faster than CUTLASS** on narrow projections.
- **Paged attention 3–4× faster than FlashInfer and Triton on Gemma 4 31B (`FP8 KV`, `63/63` wins vs. both):**
  - `head_dim = 512` prefill: **3.60–3.79× faster than FlashInfer FA2** and **3.78–4.26× faster than vLLM Triton** (up to **578.6 TFLOP/s**); **2.02–2.10× faster** on `BF16 KV`.
  - `head_dim = 256` prefill: **2.75–3.17× faster than FlashInfer FA2** and **4.20–9.46× faster than Triton** (up to **665.8 TFLOP/s**, `78.2%` of clock-adjusted FP8 peak).
  - `head_dim = 128` prefill: **1.82–2.13× faster than FlashInfer FA2** and **5.46–7.30× faster than Triton** (up to **630.1 TFLOP/s**; **374.4 TFLOP/s** / `87.9%` peak on `BF16 KV`).
  - Decode & verify: up to **1,533 GB/s (`96.0%` of peak BW)** on `BF16 KV` and **1,532 GB/s (`95.9%` of peak BW)** on `FP8 KV`, with **1.48–1.96×** faster speculative verify than FlashInfer FA2.
- **End-to-end vLLM serving exceeding 2× faster E2E than CUTLASS + FlashInfer (32K–64K context, RTX PRO 6000):**
  - **Gemma 4 31B (`FP8 KV`):** **fastest in all `95/95` comparable timing cells** (and the only backend with a non-saturated decode interval in the 96th) across NVFP4 and FP8-block (standard + DFlash) — **2.04× faster E2E** than CUTLASS + FlashInfer (`61.37s` vs. `125.06s` on NVFP4 DFlash `64K ×8`, **2.14×** vs. CuTe-DSL, **2.19×** vs. Humming), **up to 2.29× faster TTFT** (`27.93s` vs. `64.08s`), and **up to 1.81× faster decode** (`30.77` vs. `16.99 tok/s`).
  - **Gemma 4 31B (`BF16 KV`):** **24/24 TTFT and 24/24 E2E wins**, up to **1.54–1.66× faster E2E** than CUTLASS/CuTe-DSL/Humming with FlashInfer.
  - **Glimmer 1.5 30B (`BF16 KV`):** Beats CUTLASS, Humming, and CuTe-DSL (B12X) across NVFP4+MXFP8, FP8 block, and FP8 channel, reaching **173.4 tok/s** at `32K ×1` (`172.0 tok/s` at `64K ×1`) with DFlash.
- **Lower memory footprint / more KV cache for free:** `GEMLITE_PTX` cuts Gemma 4 31B DFlash CUDA-graph overhead by **4.4×** (`1.24–1.25 GiB` vs. `5.42–5.45 GiB` for FlashInfer, freeing `~4.2 GiB` of VRAM) — expanding FP8 KV capacity by **+22.5%** on NVFP4 (`238.8K` vs. `195.0K` tokens) and **+32.6%** on FP8 block (`181.2K` vs. `136.7K` tokens), keeping high-concurrency batches out of wave serialization.
- **Out-of-the-box multi-GPU `sm_120a` portability (zero PTX edits):**
  - **GeForce RTX 5090 (170 SMs, `1,792 GB/s`):** **70/80 GEMM wins** (up to **1,432.4 TFLOP/s** `16K³` MXFP4 and **1,668.1 GB/s / 93.1% peak BW** at `M = 1`) and **38/39 FlashInfer + 39/39 Triton attention wins** (up to **2.90×** vs. FlashInfer on FP8 `head_dim = 512` prefill and **1,665.8 GB/s / 93.0% peak BW** decode).
  - **RTX PRO 4000 Blackwell (70 SMs, `672 GB/s`):** **71/80 GEMM wins** (up to **1.58×** NVFP4 and **2.08×** MXFP4 at `16K³`, **615.9 GB/s / 91.6% peak BW** at `M = 1`) and **38/39 FlashInfer + 39/39 Triton attention wins** (up to **3.17×** vs. FlashInfer on FP8 `head_dim = 512` prefill and **615.9 GB/s / 91.6% peak BW** decode).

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
| BF16 paged attention (`head_dim = 256`) | [Attention](attn_hd256_bf16/README.md) |
| BF16 paged attention (`head_dim = 512`) | [Attention](attn_hd512_bf16/README.md) |
| FP8 KV paged attention (`head_dim = 128`) | [Attention](attn_hd128_bf16_kvfp8/README.md) |
| FP8 KV paged attention (`head_dim = 256`) | [Attention](attn_hd256_bf16_kvfp8/README.md) |
| FP8 KV paged attention (`head_dim = 512`) | [Attention](attn_hd512_bf16_kvfp8/README.md) |

## RTX PRO 6000 Blackwell — raw benchmarks

Measured on **NVIDIA RTX PRO 6000 Blackwell Server Edition** (96 GB, 188 SMs, `1,597 GB/s`, Driver `580.95.05`, CUDA `13.0`), one GPU per run.

### GEMM benchmarks

Both backends used the same prequantized inputs in 16-layer CUDA graphs with distinct buffers per layer. Before timing each replay, we swept a separate 512 MiB buffer (4× L2). All 16 layers ran back to back.

Each cell shows **CUTLASS time / GemLite PTX time**, averaged geometrically across two GPUs. We used median replay times for the manifest-selected PTX kernel and the fastest CUTLASS finalist on each GPU. **Bold** marks ratios of 1.00× or higher at the displayed precision.

Rows show the projection and K × N. Columns show M, the number of input rows. Glimmer runs a fused QKV projection in vLLM. The unfused K or V row (`6656×256`, `H_kv = 2, head_dim = 128`) measures a single narrow K/V projection, and the Q shape also matches Glimmer’s output gate.

<details>
<summary>A4W4 NVFP4 · FlashInfer CUTLASS</summary>

| Projection | K×N | M=1 | M=2 | M=4 | M=8 | M=13 | M=16 | M=24 | M=32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer QKV | 6656×4608 | **1.35×** | **1.28×** | **1.15×** | **1.14×** | **1.14×** | **1.15×** | **1.10×** | **1.11×** |
| Glimmer Q / output gate | 6656×4096 | **1.40×** | **1.33×** | **1.19×** | **1.18×** | **1.18×** | **1.19×** | **1.12×** | **1.12×** |
| Glimmer K or V (unfused) | 6656×256 | **2.28×** | **2.27×** | **2.28×** | **2.23×** | **2.19×** | **2.18×** | **2.19×** | **2.22×** |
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
| Glimmer K or V (unfused) | 6656×256 | **2.17×** | **1.97×** | **1.79×** | **1.16×** | **1.06×** | **1.15×** | 0.97× | **1.04×** | **1.02×** |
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
| Glimmer K or V (unfused) | 6656×256 | **2.22×** | **2.21×** | **2.20×** | **2.18×** | **2.13×** | **2.14×** | **2.14×** | **2.13×** |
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
| Glimmer K or V (unfused) | 6656×256 | **2.10×** | **1.90×** | **1.65×** | **1.40×** | **1.19×** | **1.17×** | **1.02×** | **1.07×** | **1.06×** |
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
| Glimmer K or V (unfused) | 6656×256 | **2.10×** | **2.10×** | **2.10×** | **2.09×** | **2.09×** | **2.11×** | **2.07×** | **2.05×** |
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
| Glimmer K or V (unfused) | 6656×256 | **2.01×** | **1.87×** | **1.79×** | **1.61×** | **1.28×** | **1.17×** | **1.00×** | **1.10×** | **1.08×** |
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
| Glimmer K or V (unfused) | 6656×256 | **2.79×** | **2.81×** | **2.80×** | **2.73×** | **2.71×** | **2.70×** | **2.74×** | **2.75×** |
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
| Glimmer K or V (unfused) | 6656×256 | **2.42×** | **3.27×** | **2.98×** | **4.45×** | **3.11×** | **2.06×** | **1.47×** | **1.09×** | **1.04×** |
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
| Glimmer K or V (unfused) | 6656×256 | **2.53×** | **2.45×** | **2.46×** | **1.79×** | **1.81×** | **1.84×** | **1.93×** | **1.94×** |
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
| Glimmer K or V (unfused) | 6656×256 | **2.31×** | **1.96×** | **1.78×** | **4.35×** | **3.01×** | **2.29×** | **1.48×** | **1.11×** | **1.14×** |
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

#### Memory bandwidth at M = 1

For 1 × 16,384 × 16,384, effective bandwidth counts one read of the packed weights, activations and scales, plus one BF16 output write. It excludes padding and cache traffic.

The NVIDIA RTX PRO 6000 Blackwell Server Edition has a theoretical memory bandwidth of **1,597 GB/s**.

| Format | GemLite PTX (GB/s) | GemLite % of peak | CUTLASS (GB/s) | CUTLASS % of peak |
| --- | ---: | ---: | ---: | ---: |
| NVFP4 | **1,489.7** | **93.3%** | 1,433.3 | 89.7% |
| MXFP4 | **1,486.5** | **93.1%** | 1,411.5 | 88.4% |
| MXFP8 | **1,508.0** | **94.4%** | 1,480.5 | 92.7% |
| FP8 block | **1,494.7** | **93.6%** | 1,480.6 | 92.7% |
| FP8 channel | **1,504.1** | **94.2%** | 1,453.7 | 91.0% |

#### Compute throughput at M = K = N = 16,384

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

### Attention benchmarks

#### BF16 KV cache (`head_dim = 128, 256, 512`)

Paged BF16 attention (`head_dim = 128, 256, 512`, page size 16) in stacked CUDA graphs (up to 16 layers with distinct `Q`, `KV`, and `O` buffers per layer). Before timing each replay, we swept a separate 512 MiB buffer (4× L2). All layers ran back to back using the manifest-selected PTX kernel (`ptx.set_autotune(None)`, zero Python/PyTorch dispatch overhead).

Each cell shows **FlashAttention time / GemLite PTX time** (FlashAttention via FlashInfer FA2 on prefill/verify/drafter, and the fastest of FlashInfer FA2, Tensor-Core Decode, and non-TC Decode on decode `Q = 1`). For `head_dim = 256` and `512`, we also report speedup against vLLM `TRITON_ATTN` (best of 16/64 parallel softmax segments). On RTX PRO 6000 Blackwell (188 SMs), theoretical BF16 Tensor Core peak is **467.8 TFLOP/s** at 2,430 MHz (**425.8 TFLOP/s** clock-adjusted at 2,212.0 MHz, matching the GEMM table), and theoretical memory bandwidth is **1,597 GB/s**.

<details>
<summary>head_dim = 128 · Prefill (full causal & sliding window w = 2048) · FlashInfer FA2</summary>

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
<summary>head_dim = 128 · Decode (Q = 1, full causal & sliding window w = 2048) · Best of FlashInfer FA2 / Decode</summary>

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
<summary>head_dim = 128 · Speculative Verify (Q = 16, causal) & DFlash2 Drafter (Q = 16, non-causal, w = 2048) · FlashInfer FA2</summary>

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

<details>
<summary>head_dim = 256 · Prefill (sliding window w = 1024 & full causal) · FlashInfer FA2 & vLLM Triton</summary>

| Shape | H_q / H_kv | Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite TFLOP/s | Clock-adjusted % of peak |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 31B 32/16 4K w=1024 | 32 / 16 | 4096 × 4096 | 1024 | **1.03×** | **2.50×** | 453.7 | 468.3 | 265.1 | 62.3% |
| Gemma 4 31B 32/16 8K w=1024 | 32 / 16 | 8192 × 8192 | 1024 | **1.03×** | **2.61×** | 907.4 | 936.5 | 284.0 | 66.7% |
| Gemma 4 31B 32/16 16K w=1024 | 32 / 16 | 16384 × 16384 | 1024 | **1.02×** | **2.69×** | 1733.1 | 1764.4 | 307.3 | 72.2% |
| Gemma 4 31B 32/16 16K@32K w=1024 | 32 / 16 | 16384 × 32768 | 1024 | **1.02×** | **2.67×** | 1813.4 | 1846.8 | 303.2 | 71.2% |
| Gemma 4 31B 32/16 16K full | 32 / 16 | 16384 × 16384 | full | **1.15×** | **3.29×** | 12463.3 | 14373.4 | 352.9 | 82.9% |
| General-256 32/8 16K full (G=4) | 32 / 8 | 16384 × 16384 | full | **1.19×** | **3.51×** | 12074.9 | 14413.2 | 364.3 | 85.5% |

</details>

<details>
<summary>head_dim = 256 · Decode (Q = 1) & Speculative Verify (Q = 8) · Best of FlashInfer FA2 / Decode & vLLM Triton</summary>

| Shape | H_q / H_kv | B × Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite GB/s | % of peak BW |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 31B 32/16 B=1  w=1024 | 32 / 16 | 1 × 1 × 32768 | 1024 | **1.14×** | **1.10×** | 19.1 | 21.7 | 880 | 55.1% |
| Gemma 4 31B 32/16 B=4  w=1024 | 32 / 16 | 4 × 1 × 32768 | 1024 | **1.09×** | **1.05×** | 51.2 | 56.1 | 1,310 | 82.0% |
| Gemma 4 31B 32/16 B=8  w=1024 | 32 / 16 | 8 × 1 × 32768 | 1024 | **1.06×** | **1.05×** | 97.3 | 103.0 | 1,380 | 86.4% |
| Gemma 4 31B 32/16 B=16 w=1024 | 32 / 16 | 16 × 1 × 32768 | 1024 | **1.02×** | **1.08×** | 190.9 | 194.0 | 1,406 | 88.1% |
| General-256 32/16 B=1  KV=32K | 32 / 16 | 1 × 1 × 32768 | full | **1.01×** | **1.01×** | 358.7 | 363.9 | 1,497 | 93.7% |
| General-256 32/16 B=8  KV=32K | 32 / 16 | 8 × 1 × 32768 | full | **1.00×** | **1.01×** | 2803.5 | 2804.8 | 1,532 | 95.9% |
| General-256 32/8  B=1  KV=32K | 32 / 8 | 1 × 1 × 32768 | full | **1.03×** | **1.02×** | 185.1 | 189.9 | 1,450 | 90.8% |
| General-256 32/4  B=1  KV=32K | 32 / 4 | 1 × 1 × 32768 | full | **1.05×** | **1.03×** | 98.3 | 102.8 | 1,365 | 85.5% |
| Gemma 4 31B 32/16 Q=8 B=1 w=1024 | 32 / 16 | 1 × 8 × 32768 | 1024 | **1.11×** | **2.27×** | 20.7 | 23.1 | 809 | 50.7% |
| Gemma 4 31B 32/16 Q=8 B=4 w=1024 | 32 / 16 | 4 × 8 × 32768 | 1024 | **1.13×** | **1.55×** | 52.8 | 59.9 | 1,270 | 79.5% |
| Gemma 4 31B 32/16 Q=8 B=8 w=1024 | 32 / 16 | 8 × 8 × 32768 | 1024 | **1.08×** | **1.47×** | 99.6 | 107.3 | 1,347 | 84.4% |
| General-256 32/16 Q=8 B=8 full | 32 / 16 | 8 × 8 × 32768 | full | **1.00×** | **1.03×** | 2809.6 | 2819.9 | 1,529 | 95.7% |

</details>

<details>
<summary>head_dim = 512 · Prefill (full causal) · FlashInfer FA2 & vLLM Triton</summary>

| Shape | H_q / H_kv | Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite TFLOP/s | Clock-adjusted % of peak |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 31B 32/4  4K full | 32 / 4 | 4096 × 4096 | full | **2.10×** | **2.57×** | 1918.0 | 4025.6 | 286.7 | 67.3% |
| Gemma 4 31B 32/4  8K full | 32 / 4 | 8192 × 8192 | full | **2.07×** | **2.56×** | 7397.2 | 15348.5 | 297.3 | 69.8% |
| Gemma 4 31B 32/4 16K full | 32 / 4 | 16384 × 16384 | full | **2.04×** | **2.54×** | 29384.1 | 60042.3 | 299.4 | 70.3% |
| Gemma 4 31B 32/4 16K@32K full | 32 / 4 | 16384 × 32768 | full | **2.02×** | **2.52×** | 88276.3 | 178259.4 | 298.9 | 70.2% |
| Gemma 4 31B 32/4 16K@64K full | 32 / 4 | 16384 × 65536 | full | **2.02×** | **2.53×** | 207253.1 | 417633.3 | 297.1 | 69.8% |
| General-512 32/8 16K full (G=4) | 32 / 8 | 16384 × 16384 | full | **2.06×** | **2.52×** | 29103.2 | 60014.5 | 302.3 | 71.0% |

</details>

<details>
<summary>head_dim = 512 · Decode (Q = 1) & Speculative Verify (Q = 8) · Best of FlashInfer FA2 / Decode & vLLM Triton</summary>

| Shape | H_q / H_kv | B × Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite GB/s | % of peak BW |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 31B 32/4 B=1  KV=4K | 32 / 4 | 1 × 1 × 4096 | full | **1.05×** | **1.17×** | 31.9 | 33.5 | 1,051 | 65.8% |
| Gemma 4 31B 32/4 B=1  KV=32K | 32 / 4 | 1 × 1 × 32768 | full | **1.05×** | **1.04×** | 187.1 | 196.2 | 1,435 | 89.8% |
| Gemma 4 31B 32/4 B=1  KV=64K | 32 / 4 | 1 × 1 × 65536 | full | **1.03×** | **1.02×** | 361.0 | 370.9 | 1,487 | 93.1% |
| Gemma 4 31B 32/4 B=4  KV=32K | 32 / 4 | 4 × 1 × 32768 | full | **1.01×** | **1.01×** | 709.6 | 718.9 | 1,513 | 94.8% |
| Gemma 4 31B 32/4 B=8  KV=32K | 32 / 4 | 8 × 1 × 32768 | full | **1.01×** | **1.02×** | 1407.3 | 1422.2 | 1,526 | 95.6% |
| Gemma 4 31B 32/4 B=8  KV=64K | 32 / 4 | 8 × 1 × 65536 | full | **1.02×** | **1.02×** | 2803.4 | 2846.8 | 1,532 | 95.9% |
| Gemma 4 31B 32/4 B=16 KV=32K | 32 / 4 | 16 × 1 × 32768 | full | **1.01×** | **1.02×** | 2801.1 | 2832.9 | 1,533 | 96.0% |
| Gemma 4 31B 32/4 B=16 KV=64K | 32 / 4 | 16 × 1 × 65536 | full | **1.01×** | **1.02×** | 5606.2 | 5637.3 | 1,532 | 95.9% |
| Gemma 4 31B 32/4 Q=8 B=1  KV=32K | 32 / 4 | 1 × 8 × 32768 | full | **1.13×** | **1.30×** | 195.4 | 221.1 | 1,374 | 86.0% |
| Gemma 4 31B 32/4 Q=8 B=4  KV=32K | 32 / 4 | 4 × 8 × 32768 | full | **1.08×** | **1.21×** | 728.4 | 785.8 | 1,474 | 92.3% |
| Gemma 4 31B 32/4 Q=8 B=8  KV=32K | 32 / 4 | 8 × 8 × 32768 | full | **1.05×** | **1.20×** | 1434.2 | 1507.2 | 1,497 | 93.8% |
| Gemma 4 31B 32/4 Q=8 B=8  KV=64K | 32 / 4 | 8 × 8 × 65536 | full | **1.05×** | **1.16×** | 2844.1 | 2975.9 | 1,510 | 94.6% |

</details>

#### FP8 KV cache (`head_dim = 128, 256, 512`, BF16 Q/O, FP8 E4M3 K/V)

Same stacked CUDA-graph + 4× L2 eviction methodology (`ptx.set_autotune(None)`, `k_scale = v_scale = 0.5`). Compares GemLite PTX FP8 KV (`m16n8k32` FP8 Tensor Cores with on-the-fly per-head dynamic FP8 Q quantization) against the best of FlashInfer (`FA2`, Tensor-Core Decode, and non-TC Decode) and vLLM `TRITON_ATTN` (`KVQuantMode.FP8_PER_TENSOR`, best of 16/64 parallel softmax segments). FP8 Tensor Core clock-adjusted peak is **851.6 TFLOP/s** at 2,212.0 MHz (**935.6 TFLOP/s** at 2,430 MHz), and theoretical memory bandwidth is **1,597 GB/s**. All 63 measured shapes match FlashInfer FA2 with cosine similarity `>= 0.99958`. On `Q = 16` verify (`head_dim = 128`, e.g. `48.43×` vs. Triton at `B = 1, KV = 32K`), vLLM's `triton_unified_attention.py` hard-caps 3D split-KV at `MAX_3D_QUERY_LEN = 8` and falls back to the 2D non-split kernel.

<details>
<summary>FP8 KV · head_dim = 128 · Prefill (full causal & sliding window w = 2048) · FlashInfer FA2 & vLLM Triton</summary>

| Shape | H_q / H_kv | Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite TFLOP/s | Clock-adjusted % of peak |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer-128 32/2  4K full | 32 / 2 | 4096 × 4096 | full | **2.13×** | **5.46×** | 278.8 | 593.9 | 493.1 | 57.9% |
| Glimmer-128 32/2  8K full | 32 / 2 | 8192 × 8192 | full | **2.07×** | **6.03×** | 939.6 | 1943.2 | 585.1 | 68.7% |
| Glimmer-128 32/2 16K full | 32 / 2 | 16384 × 16384 | full | **2.03×** | **6.38×** | 3490.0 | 7067.8 | 630.1 | 74.0% |
| Glimmer-128 32/2 16K@32K full | 32 / 2 | 16384 × 32768 | full | **1.88×** | **6.21×** | 10691.3 | 20122.0 | 617.1 | 72.5% |
| Glimmer-128 32/2 16K@64K full | 32 / 2 | 16384 × 65536 | full | **1.82×** | **6.13×** | 25193.2 | 45937.1 | 611.0 | 71.7% |
| Glimmer-128 32/2 16K w=2048 | 32 / 2 | 16384 × 16384 | 2048 | **1.94×** | **5.93×** | 892.9 | 1736.6 | 577.2 | 67.8% |
| Llama3-128  64/8 16K full | 64 / 8 | 16384 × 16384 | full | **1.95×** | **6.34×** | 7040.9 | 13729.3 | 624.7 | 73.4% |
| Qwen-128    28/4 16K full (G=7) | 28 / 4 | 16384 × 16384 | full | **2.04×** | **7.30×** | 3074.4 | 6262.5 | 625.9 | 73.5% |

</details>

<details>
<summary>FP8 KV · head_dim = 128 · Decode (Q = 1), Speculative Verify (Q = 16) & DFlash2 Drafter (Q = 16) · Best of FlashInfer & vLLM Triton</summary>

| Shape | H_q / H_kv | B × Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite GB/s | % of peak BW |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer-128 32/2 B=1  KV=4K | 32 / 2 | 1 × 1 × 4096 | full | **1.46×** | **1.42×** | 8.5 | 12.5 | 246 | 15.4% |
| Glimmer-128 32/2 B=1  KV=32K | 32 / 2 | 1 × 1 × 32768 | full | **1.44×** | **2.35×** | 20.0 | 28.7 | 840 | 52.6% |
| Glimmer-128 32/2 B=1  KV=64K | 32 / 2 | 1 × 1 × 65536 | full | **1.28×** | **2.70×** | 31.3 | 39.9 | 1,072 | 67.1% |
| Glimmer-128 32/2 B=4  KV=32K | 32 / 2 | 4 × 1 × 32768 | full | **1.12×** | **1.18×** | 53.2 | 59.5 | 1,261 | 79.0% |
| Glimmer-128 32/2 B=8  KV=32K | 32 / 2 | 8 × 1 × 32768 | full | **1.08×** | **1.23×** | 98.6 | 106.4 | 1,361 | 85.2% |
| Glimmer-128 32/2 B=16 KV=32K | 32 / 2 | 16 × 1 × 32768 | full | **1.04×** | **1.14×** | 187.9 | 196.1 | 1,429 | 89.5% |
| Glimmer-128 32/2 B=16 KV=64K | 32 / 2 | 16 × 1 × 65536 | full | **1.03×** | **1.10×** | 362.4 | 372.3 | 1,481 | 92.8% |
| Glimmer-128 32/2 B=8  w=2048 | 32 / 2 | 8 × 1 × 32768 | 2048 | **1.36×** | **1.24×** | 14.3 | 19.5 | 585 | 36.6% |
| Glimmer-128 32/2 B=16 w=2048 | 32 / 2 | 16 × 1 × 65536 | 2048 | **1.31×** | **1.17×** | 20.1 | 26.2 | 835 | 52.3% |
| Llama3-128  64/8 B=8  KV=32K | 64 / 8 | 8 × 1 × 32768 | full | **1.02×** | **1.12×** | 360.4 | 369.2 | 1,490 | 93.3% |
| Qwen-128    28/4 B=8  KV=32K | 28 / 4 | 8 × 1 × 32768 | full | **1.05×** | **1.10×** | 185.7 | 194.1 | 1,445 | 90.5% |
| MHA-128    32/32 B=1  KV=16K | 32 / 32 | 1 × 1 × 16384 | full | **1.07×** | **1.07×** | 96.6 | 103.4 | 1,389 | 87.0% |
| Glimmer-128 32/2 Q=16 B=1  KV=32K | 32 / 2 | 1 × 16 × 32768 | full | **1.58×** | **48.43×** | 25.6 | 40.4 | 656 | 41.1% |
| Glimmer-128 32/2 Q=16 B=8  KV=32K | 32 / 2 | 8 × 16 × 32768 | full | **1.70×** | **9.67×** | 150.2 | 255.4 | 894 | 56.0% |
| Glimmer-128 32/2 Q=16 B=16 KV=64K | 32 / 2 | 16 × 16 × 65536 | full | **1.96×** | **6.57×** | 500.2 | 982.3 | 1,073 | 67.2% |
| Glimmer-128 32/2 Q=16 B=8  w=2048 | 32 / 2 | 8 × 16 × 32768 | 2048 | **1.71×** | **4.89×** | 20.9 | 35.9 | 400 | 25.1% |
| DFlash2-128 32/8 Q=16 B=1  w=2048 | 32 / 8 | 1 × 16 × 2048 | non-causal 2048 | **1.40×** | **8.72×** | 10.4 | 14.5 | 405 | 25.3% |
| DFlash2-128 32/8 Q=16 B=8  w=2048 | 32 / 8 | 8 × 16 × 2048 | non-causal 2048 | **1.24×** | **3.01×** | 34.9 | 43.4 | 961 | 60.2% |
| DFlash2-128 32/8 Q=16 B=16 w=2048 | 32 / 8 | 16 × 16 × 2048 | non-causal 2048 | **1.39×** | **2.87×** | 54.5 | 76.0 | 1,231 | 77.1% |

</details>

<details>
<summary>FP8 KV · head_dim = 256 · Prefill (sliding window w = 1024 & full causal) · FlashInfer FA2 & vLLM Triton</summary>

| Shape | H_q / H_kv | Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite TFLOP/s | Clock-adjusted % of peak |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 31B 32/16 4K w=1024 | 32 / 16 | 4096 × 4096 | 1024 | **2.75×** | **4.20×** | 244.4 | 673.1 | 492.2 | 57.8% |
| Gemma 4 31B 32/16 8K w=1024 | 32 / 16 | 8192 × 8192 | 1024 | **2.99×** | **4.34×** | 490.3 | 1467.2 | 525.7 | 61.7% |
| Gemma 4 31B 32/16 16K w=1024 | 32 / 16 | 16384 × 16384 | 1024 | **3.17×** | **4.54×** | 964.4 | 3052.9 | 552.2 | 64.8% |
| Gemma 4 31B 32/16 16K@32K w=1024 | 32 / 16 | 16384 × 32768 | 1024 | **3.15×** | **4.49×** | 999.0 | 3142.6 | 550.3 | 64.6% |
| Gemma 4 31B 32/16 16K full | 32 / 16 | 16384 × 16384 | full | **3.11×** | **9.46×** | 6606.0 | 20518.7 | 665.8 | 78.2% |
| General-256 32/8 16K full (G=4) | 32 / 8 | 16384 × 16384 | full | **3.00×** | **9.25×** | 6776.0 | 20314.8 | 649.1 | 76.2% |

</details>

<details>
<summary>FP8 KV · head_dim = 256 · Decode (Q = 1) & Speculative Verify (Q = 8) · Best of FlashInfer & vLLM Triton</summary>

| Shape | H_q / H_kv | B × Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite GB/s | % of peak BW |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 31B 32/16 B=1  w=1024 | 32 / 16 | 1 × 1 × 32768 | 1024 | **1.35×** | **1.26×** | 13.5 | 18.2 | 624 | 39.0% |
| Gemma 4 31B 32/16 B=4  w=1024 | 32 / 16 | 4 × 1 × 32768 | 1024 | **1.33×** | **1.33×** | 29.3 | 38.9 | 1,145 | 71.7% |
| Gemma 4 31B 32/16 B=8  w=1024 | 32 / 16 | 8 × 1 × 32768 | 1024 | **1.19×** | **1.27×** | 51.6 | 61.1 | 1,301 | 81.5% |
| Gemma 4 31B 32/16 B=16 w=1024 | 32 / 16 | 16 × 1 × 32768 | 1024 | **1.05×** | **1.27×** | 97.2 | 102.3 | 1,380 | 86.4% |
| General-256 32/16 B=1  KV=32K | 32 / 16 | 1 × 1 × 32768 | full | **1.05×** | **1.09×** | 184.9 | 193.8 | 1,452 | 90.9% |
| General-256 32/16 B=8  KV=32K | 32 / 16 | 8 × 1 × 32768 | full | **1.01×** | **1.05×** | 1406.1 | 1418.6 | 1,527 | 95.6% |
| General-256 32/8  B=1  KV=32K | 32 / 8 | 1 × 1 × 32768 | full | **1.07×** | **1.29×** | 97.5 | 104.3 | 1,377 | 86.2% |
| General-256 32/4  B=1  KV=32K | 32 / 4 | 1 × 1 × 32768 | full | **1.17×** | **1.20×** | 53.8 | 63.0 | 1,248 | 78.2% |
| Gemma 4 31B 32/16 Q=8 B=1 w=1024 | 32 / 16 | 1 × 8 × 32768 | 1024 | **1.25×** | **3.02×** | 15.2 | 19.0 | 551 | 34.5% |
| Gemma 4 31B 32/16 Q=8 B=4 w=1024 | 32 / 16 | 4 × 8 × 32768 | 1024 | **1.23×** | **2.26×** | 34.4 | 42.4 | 974 | 61.0% |
| Gemma 4 31B 32/16 Q=8 B=8 w=1024 | 32 / 16 | 8 × 8 × 32768 | 1024 | **1.14×** | **1.63×** | 56.2 | 64.2 | 1,194 | 74.8% |
| General-256 32/16 Q=8 B=8 full | 32 / 16 | 8 × 8 × 32768 | full | **1.01×** | **1.10×** | 1416.6 | 1432.6 | 1,516 | 94.9% |

</details>

<details>
<summary>FP8 KV · head_dim = 512 · Prefill (full causal) · FlashInfer FA2 & vLLM Triton</summary>

| Shape | H_q / H_kv | Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite TFLOP/s | Clock-adjusted % of peak |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 31B 32/4  4K full | 32 / 4 | 4096 × 4096 | full | **3.60×** | **3.78×** | 1107.8 | 3986.0 | 496.4 | 58.3% |
| Gemma 4 31B 32/4  8K full | 32 / 4 | 8192 × 8192 | full | **3.75×** | **4.04×** | 3999.2 | 14988.0 | 549.9 | 64.6% |
| Gemma 4 31B 32/4 16K full | 32 / 4 | 16384 × 16384 | full | **3.79×** | **4.17×** | 15267.6 | 57861.8 | 576.2 | 67.7% |
| Gemma 4 31B 32/4 16K@32K full | 32 / 4 | 16384 × 32768 | full | **3.70×** | **4.13×** | 45928.9 | 170030.7 | 574.6 | 67.5% |
| Gemma 4 31B 32/4 16K@64K full | 32 / 4 | 16384 × 65536 | full | **3.71×** | **4.15×** | 106415.8 | 394425.9 | 578.6 | 67.9% |
| General-512 32/8 16K full (G=4) | 32 / 8 | 16384 × 16384 | full | **3.78×** | **4.26×** | 15316.3 | 57842.9 | 574.3 | 67.4% |

</details>

<details>
<summary>FP8 KV · head_dim = 512 · Decode (Q = 1) & Speculative Verify (Q = 8) · Best of FlashInfer & vLLM Triton</summary>

| Shape | H_q / H_kv | B × Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite GB/s | % of peak BW |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 31B 32/4 B=1  KV=4K | 32 / 4 | 1 × 1 × 4096 | full | **1.22×** | **1.42×** | 21.5 | 26.2 | 782 | 49.0% |
| Gemma 4 31B 32/4 B=1  KV=32K | 32 / 4 | 1 × 1 × 32768 | full | **1.11×** | **1.43×** | 100.0 | 111.1 | 1,342 | 84.0% |
| Gemma 4 31B 32/4 B=1  KV=64K | 32 / 4 | 1 × 1 × 65536 | full | **1.06×** | **1.51×** | 188.9 | 200.7 | 1,421 | 89.0% |
| Gemma 4 31B 32/4 B=4  KV=32K | 32 / 4 | 4 × 1 × 32768 | full | **1.04×** | **1.20×** | 361.5 | 376.5 | 1,485 | 93.0% |
| Gemma 4 31B 32/4 B=8  KV=32K | 32 / 4 | 8 × 1 × 32768 | full | **1.03×** | **1.13×** | 710.6 | 728.4 | 1,511 | 94.6% |
| Gemma 4 31B 32/4 B=8  KV=64K | 32 / 4 | 8 × 1 × 65536 | full | **1.02×** | **1.09×** | 1410.2 | 1443.0 | 1,523 | 95.4% |
| Gemma 4 31B 32/4 B=16 KV=32K | 32 / 4 | 16 × 1 × 32768 | full | **1.03×** | **1.13×** | 1407.8 | 1444.8 | 1,525 | 95.5% |
| Gemma 4 31B 32/4 B=16 KV=64K | 32 / 4 | 16 × 1 × 65536 | full | **1.01×** | **1.09×** | 2803.6 | 2837.8 | 1,532 | 95.9% |
| Gemma 4 31B 32/4 Q=8 B=1  KV=32K | 32 / 4 | 1 × 8 × 32768 | full | **1.53×** | **3.75×** | 106.5 | 162.9 | 1,260 | 78.9% |
| Gemma 4 31B 32/4 Q=8 B=4  KV=32K | 32 / 4 | 4 × 8 × 32768 | full | **1.48×** | **4.03×** | 373.8 | 554.9 | 1,436 | 89.9% |
| Gemma 4 31B 32/4 Q=8 B=8  KV=32K | 32 / 4 | 8 × 8 × 32768 | full | **1.60×** | **3.82×** | 729.1 | 1163.5 | 1,473 | 92.2% |
| Gemma 4 31B 32/4 Q=8 B=8  KV=64K | 32 / 4 | 8 × 8 × 65536 | full | **1.60×** | **3.82×** | 1430.1 | 2295.2 | 1,502 | 94.0% |

</details>

## GeForce RTX 5090 — raw benchmarks

Measured on a single **NVIDIA GeForce RTX 5090** (32 GB, 170 SMs, `1,792.1 GB/s`, 575 W, Driver `595.112.13`, CUDA `13.2`) using the exact same PTX files developed for RTX PRO 6000 (**zero PTX modifications**), dispatched via the merged RTX 5090 `manifest.json` profiles (`autotune=None`). Target-specific PTX tuning could further improve performance.

<details>
<summary>Show GeForce RTX 5090 raw benchmarks (GEMM & Attention)</summary>

### GEMM benchmarks

Both backends used the same prequantized inputs in stacked CUDA graphs with distinct buffers per layer and a 4× L2 cache eviction sweep before each timed replay. Each cell shows **reference time / GemLite PTX time** for the manifest-selected PTX kernel (`autotune=None`, **zero PTX modifications**; **70/80 wins**, max relative error `0.00032`). **Bold** marks ratios of 1.00× or higher at the displayed precision; `—` marks `(K×N, M)` combinations not included in the 16-shape single-GPU validation subset.

<details>
<summary>A4W4 NVFP4 · FlashInfer CUTLASS</summary>

| Projection | K×N | M=1 | M=8 | M=16 | M=64 | M=512 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QKV (4K×12K) | 4096×12288 | **1.07×** | **1.01×** | 0.97× | 0.94× | 0.95× | **1.05×** | — | — |
| Gemma full QKV | 5376×20480 | **1.03×** | — | **1.01×** | 0.99× | — | **1.06×** | — | — |
| Llama down | 14336×4096 | **1.25×** | — | **1.21×** | — | — | **1.02×** | — | — |
| Square 8K | 8192×8192 | — | — | — | — | — | — | **1.03×** | — |
| Square 16K | 16384×16384 | **1.01×** | — | — | — | — | — | — | **1.16×** |

</details>

<details>
<summary>A4W4 MXFP4 · FlashInfer cuDNN</summary>

| Projection | K×N | M=1 | M=8 | M=16 | M=64 | M=512 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QKV (4K×12K) | 4096×12288 | **1.56×** | **1.46×** | **1.46×** | **1.47×** | **1.26×** | **1.32×** | — | — |
| Gemma full QKV | 5376×20480 | **1.37×** | — | **1.34×** | **1.35×** | — | **1.29×** | — | — |
| Llama down | 14336×4096 | **1.25×** | — | **1.22×** | — | — | **1.43×** | — | — |
| Square 8K | 8192×8192 | — | — | — | — | — | — | **1.25×** | — |
| Square 16K | 16384×16384 | **1.30×** | — | — | — | — | — | — | **2.26×** |

</details>

<details>
<summary>A8W8 MXFP8 · FlashInfer CUTLASS</summary>

| Projection | K×N | M=1 | M=8 | M=16 | M=64 | M=512 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QKV (4K×12K) | 4096×12288 | **1.04×** | **1.01×** | 0.98× | 0.97× | **1.06×** | **1.06×** | — | — |
| Gemma full QKV | 5376×20480 | **1.04×** | — | **1.01×** | **1.03×** | — | **1.04×** | — | — |
| Llama down | 14336×4096 | **1.16×** | — | **1.12×** | — | — | **1.17×** | — | — |
| Square 8K | 8192×8192 | — | — | — | — | — | — | **1.01×** | — |
| Square 16K | 16384×16384 | **1.00×** | — | — | — | — | — | — | **1.23×** |

</details>

<details>
<summary>A8W8 block FP8 · vLLM / FlashInfer CUTLASS</summary>

| Projection | K×N | M=1 | M=8 | M=16 | M=64 | M=512 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QKV (4K×12K) | 4096×12288 | 0.98× | **1.03×** | **1.02×** | **1.04×** | **1.20×** | **1.01×** | — | — |
| Gemma full QKV | 5376×20480 | **1.02×** | — | **1.02×** | **1.03×** | — | 0.98× | — | — |
| Llama down | 14336×4096 | **1.13×** | — | **1.12×** | — | — | **1.13×** | — | — |
| Square 8K | 8192×8192 | — | — | — | — | — | — | 0.99× | — |
| Square 16K | 16384×16384 | **1.02×** | — | — | — | — | — | — | **1.01×** |

</details>

<details>
<summary>A8W8 channel FP8 · vLLM CUTLASS</summary>

| Projection | K×N | M=1 | M=8 | M=16 | M=64 | M=512 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QKV (4K×12K) | 4096×12288 | **1.13×** | **1.11×** | **1.11×** | **1.23×** | **1.19×** | **1.05×** | — | — |
| Gemma full QKV | 5376×20480 | 0.97× | — | **1.05×** | **1.02×** | — | **1.02×** | — | — |
| Llama down | 14336×4096 | **1.11×** | — | **1.05×** | — | — | **1.17×** | — | — |
| Square 8K | 8192×8192 | — | — | — | — | — | — | **1.04×** | — |
| Square 16K | 16384×16384 | **1.03×** | — | — | — | — | — | — | **1.09×** |

</details>

#### Memory bandwidth at M = 1

For 1 × 16,384 × 16,384, effective bandwidth counts one read of the packed weights, activations and scales, plus one BF16 output write. It excludes padding and cache traffic.

The NVIDIA GeForce RTX 5090 has a theoretical memory bandwidth of **1,792.1 GB/s**.

| Format | GemLite PTX (GB/s) | GemLite % of peak | Reference (GB/s) | Reference % of peak |
| --- | ---: | ---: | ---: | ---: |
| NVFP4 | **1,630.1** | **91.0%** | 1,620.7 | 90.4% |
| MXFP4 | **1,622.6** | **90.5%** | 1,247.9 | 69.6% |
| MXFP8 | **1,661.2** | **92.7%** | 1,655.4 | 92.4% |
| FP8 block | **1,662.2** | **92.8%** | 1,635.6 | 91.3% |
| FP8 channel | **1,668.1** | **93.1%** | 1,617.9 | 90.3% |

#### Compute throughput at M = K = N = 16,384

Throughput counts 2 × M × K × N operations (median per-layer CUDA-graph replay time).

At NVIDIA's reference boost clock of **2,407 MHz** (170 SMs), the GeForce RTX 5090 has a theoretical dense Tensor Core peak of **1,676.2 TFLOP/s for FP4**, **838.1 TFLOP/s for MXFP8**, and **419.0 TFLOP/s for standard FP8 with FP32 accumulation** (GeForce halves standard FP8 FP32-accumulate MMA rate relative to MXFP8/RTX PRO cards). Percentages are computed against this reference boost clock (no separate sustained-clock survey was recorded on RTX 5090); under 575 W TDP live SM clocks can boost above 2,407 MHz, so standard FP8 values can exceed 100% of reference boost.

| Format | GemLite PTX (TFLOP/s) | Boost-clock % of peak | Reference (TFLOP/s) | Boost-clock % of peak |
| --- | ---: | ---: | ---: | ---: |
| NVFP4 | **1,347.3** | **80.4%** | 1,160.1 | 69.2% |
| MXFP4 | **1,432.4** | **85.5%** | 632.6 | 37.7% |
| MXFP8 | **629.7** | **75.1%** | 510.3 | 60.9% |
| FP8 block | **448.5** | **107.1%** | 445.9 | 106.4% |
| FP8 channel | **468.5** | **111.8%** | 430.5 | 102.7% |

### Attention benchmarks

#### BF16 KV cache (`head_dim = 128, 256, 512`)

Paged BF16 attention (`head_dim = 128, 256, 512`, page size 16) in stacked CUDA graphs with 4× L2 eviction using the manifest-selected PTX kernel (`ptx.set_autotune(None)`, zero PTX modifications). Each cell shows **FlashAttention time / GemLite PTX time** (FlashAttention via FlashInfer FA2 on prefill/verify/drafter, and the fastest of FlashInfer FA2, Tensor-Core Decode, and non-TC Decode on decode `Q = 1`), alongside speedup vs. vLLM `TRITON_ATTN`. At NVIDIA's reference boost clock of **2,407 MHz** (170 SMs), GeForce RTX 5090 BF16 FP32-accumulate Tensor Core peak is **209.5 TFLOP/s** (live boost clocks under 575 W TDP can run above 2,407 MHz, so values can exceed 100% of reference boost). Theoretical memory bandwidth is **1,792.1 GB/s**.

<details>
<summary>head_dim = 128 · Prefill (full causal & sliding window w = 2048) · FlashInfer FA2 & vLLM Triton</summary>

| Shape | H_q / H_kv | Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite TFLOP/s | Boost-clock % of peak |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer-128 32/2 4K full | 32 / 2 | 4096 × 4096 | full | **1.23×** | **2.00×** | 658.8 | 812.8 | 208.7 | 99.6% |
| Glimmer-128 32/2 16K full | 32 / 2 | 16384 × 16384 | full | **1.03×** | **2.13×** | 9850.0 | 10175.1 | 223.3 | 106.6% |
| Glimmer-128 32/2 16K w=2048 | 32 / 2 | 16384 × 16384 | 2048 | **1.01×** | **2.30×** | 2408.4 | 2420.8 | 214.0 | 102.2% |
| Qwen-128 28/4 16K full (G=7) | 28 / 4 | 16384 × 16384 | full | **1.04×** | **2.42×** | 8681.9 | 9029.7 | 221.6 | 105.8% |

</details>

<details>
<summary>head_dim = 128 · Decode (Q = 1), Speculative Verify (Q = 16) & DFlash2 Drafter (Q = 16) · Best of FlashInfer & vLLM Triton</summary>

| Shape | H_q / H_kv | B × Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite GB/s | % of peak BW |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer-128 32/2 B=1 KV=32K | 32 / 2 | 1 × 1 × 32768 | full | **1.16×** | **1.49×** | 25.3 | 29.3 | 1,324 | 73.9% |
| Glimmer-128 32/2 B=8 KV=32K | 32 / 2 | 8 × 1 × 32768 | full | **1.01×** | **1.03×** | 166.2 | 168.6 | 1,615 | 90.1% |
| Llama3-128 64/8 B=4 KV=32K | 64 / 8 | 4 × 1 × 32768 | full | **1.01×** | **1.01×** | 324.7 | 328.2 | 1,654 | 92.3% |
| MHA-128 32/32 B=1 KV=16K | 32 / 32 | 1 × 1 × 16384 | full | **1.01×** | **1.02×** | 164.0 | 164.9 | 1,636 | 91.3% |
| Glimmer-128 32/2 Q=16 B=4 KV=32K | 32 / 2 | 4 × 16 × 32768 | full | **1.00×** | **6.06×** | 173.1 | 173.1 | 775 | 43.3% |
| DFlash2-128 32/8 Q=16 B=8 w=2048 | 32 / 8 | 8 × 16 × 2048 | non-causal 2048 | **1.18×** | **1.61×** | 47.9 | 56.6 | 1,402 | 78.2% |

</details>

<details>
<summary>head_dim = 256 · Prefill (sliding window w = 1024 & full causal) · FlashInfer FA2 & vLLM Triton</summary>

| Shape | H_q / H_kv | Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite TFLOP/s | Boost-clock % of peak |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma4-256 32/16 4K w=1024 | 32 / 16 | 4096 × 4096 | 1024 | **1.08×** | **2.12×** | 591.5 | 637.0 | 203.3 | 97.1% |
| Gemma4-256 32/16 16K w=1024 | 32 / 16 | 16384 × 16384 | 1024 | **1.04×** | **2.06×** | 2602.5 | 2698.3 | 204.6 | 97.7% |
| Gemma4-256 32/16 16K full | 32 / 16 | 16384 × 16384 | full | **1.10×** | **2.10×** | 19894.3 | 21832.7 | 221.1 | 105.5% |

</details>

<details>
<summary>head_dim = 256 · Decode (Q = 1) & Speculative Verify (Q = 8) · Best of FlashInfer & vLLM Triton</summary>

| Shape | H_q / H_kv | B × Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite GB/s | % of peak BW |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma4-256 32/16 B=1 w=1024 | 32 / 16 | 1 × 1 × 32768 | 1024 | **1.15×** | **1.10×** | 14.8 | 17.1 | 1,135 | 63.3% |
| Gemma4-256 32/16 B=8 w=1024 | 32 / 16 | 8 × 1 × 32768 | 1024 | **1.06×** | **1.05×** | 87.0 | 92.2 | 1,542 | 86.0% |
| General-256 32/16 B=1 KV=32K | 32 / 16 | 1 × 1 × 32768 | full | **1.02×** | **1.01×** | 322.3 | 328.0 | 1,666 | 93.0% |
| Gemma4-256 32/16 Q=8 B=4 w=1024 | 32 / 16 | 4 × 8 × 32768 | 1024 | **1.14×** | **1.55×** | 48.1 | 54.8 | 1,394 | 77.8% |

</details>

<details>
<summary>head_dim = 512 · Prefill (full causal) · FlashInfer FA2 & vLLM Triton</summary>

| Shape | H_q / H_kv | Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite TFLOP/s | Boost-clock % of peak |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma4-512 32/4 4K full | 32 / 4 | 4096 × 4096 | full | **1.60×** | **1.91×** | 2849.2 | 4562.5 | 193.0 | 92.1% |
| Gemma4-512 32/4 16K full | 32 / 4 | 16384 × 16384 | full | **1.55×** | **1.89×** | 44236.5 | 68687.4 | 198.9 | 94.9% |

</details>

<details>
<summary>head_dim = 512 · Decode (Q = 1) & Speculative Verify (Q = 8) · Best of FlashInfer & vLLM Triton</summary>

| Shape | H_q / H_kv | B × Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite GB/s | % of peak BW |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma4-512 32/4 B=1 KV=32K | 32 / 4 | 1 × 1 × 32768 | full | **1.06×** | **1.05×** | 165.4 | 175.4 | 1,623 | 90.6% |
| Gemma4-512 32/4 B=4 KV=32K | 32 / 4 | 4 × 1 × 32768 | full | **1.01×** | **1.02×** | 646.2 | 653.8 | 1,662 | 92.7% |
| Gemma4-512 32/4 Q=8 B=4 KV=32K | 32 / 4 | 4 × 8 × 32768 | full | **1.13×** | **1.45×** | 656.5 | 742.9 | 1,636 | 91.3% |

</details>

#### FP8 KV cache (`head_dim = 128, 256, 512`, BF16 Q/O, FP8 E4M3 K/V)

Same stacked CUDA-graph + 4× L2 eviction methodology (`ptx.set_autotune(None)`, `k_scale = v_scale = 0.5`). Compares GemLite PTX FP8 KV against the best of FlashInfer (`FA2`, Tensor-Core Decode, non-TC Decode) and vLLM `TRITON_ATTN`. At NVIDIA's reference boost clock of **2,407 MHz** (170 SMs), GeForce RTX 5090 standard FP8 FP32-accumulate Tensor Core peak is **419.0 TFLOP/s** (live boost clocks under 575 W TDP can run above 2,407 MHz). Theoretical memory bandwidth is **1,792.1 GB/s**; all 39 measured shapes match FlashInfer FA2 with cosine similarity `>= 0.99959` (**38/39 wins vs. FlashInfer**, **39/39 wins vs. Triton**). On `Q = 16` verify (`head_dim = 128`), vLLM's `triton_unified_attention.py` hard-caps 3D split-KV at `MAX_3D_QUERY_LEN = 8` and falls back to the 2D non-split kernel.

<details>
<summary>FP8 KV · head_dim = 128 · Prefill (full causal & sliding window w = 2048) · FlashInfer FA2 & vLLM Triton</summary>

| Shape | H_q / H_kv | Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite TFLOP/s | Boost-clock % of peak |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer-128 32/2 4K full | 32 / 2 | 4096 × 4096 | full | **2.36×** | **3.89×** | 371.4 | 877.3 | 370.2 | 88.3% |
| Glimmer-128 32/2 16K full | 32 / 2 | 16384 × 16384 | full | **1.99×** | **4.28×** | 5353.2 | 10655.0 | 410.8 | 98.0% |

</details>

<details>
<summary>FP8 KV · head_dim = 128 · Decode (Q = 1) & Speculative Verify (Q = 16) · Best of FlashInfer & vLLM Triton</summary>

| Shape | H_q / H_kv | B × Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite GB/s | % of peak BW |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer-128 32/2 B=1 KV=32K | 32 / 2 | 1 × 1 × 32768 | full | **1.42×** | **2.59×** | 15.1 | 21.5 | 1,111 | 62.0% |
| Glimmer-128 32/2 B=8 KV=32K | 32 / 2 | 8 × 1 × 32768 | full | **1.08×** | **1.21×** | 86.7 | 93.4 | 1,547 | 86.3% |
| Glimmer-128 32/2 Q=16 B=4 KV=32K | 32 / 2 | 4 × 16 × 32768 | full | **1.91×** | **11.56×** | 96.4 | 184.0 | 696 | 38.8% |

</details>

<details>
<summary>FP8 KV · head_dim = 256 · Prefill (sliding window w = 1024 & full causal) · FlashInfer FA2 & vLLM Triton</summary>

| Shape | H_q / H_kv | Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite TFLOP/s | Boost-clock % of peak |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma4-256 32/16 4K w=1024 | 32 / 16 | 4096 × 4096 | 1024 | **2.65×** | **3.51×** | 329.7 | 873.1 | 364.8 | 87.1% |
| Gemma4-256 32/16 16K w=1024 | 32 / 16 | 16384 × 16384 | 1024 | **2.87×** | **3.62×** | 1366.8 | 3925.4 | 389.7 | 93.0% |
| Gemma4-256 32/16 16K full | 32 / 16 | 16384 × 16384 | full | **2.68×** | **5.85×** | 10296.0 | 27589.3 | 427.2 | 102.0% |

</details>

<details>
<summary>FP8 KV · head_dim = 256 · Decode (Q = 1) & Speculative Verify (Q = 8) · Best of FlashInfer & vLLM Triton</summary>

| Shape | H_q / H_kv | B × Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite GB/s | % of peak BW |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma4-256 32/16 B=1 w=1024 | 32 / 16 | 1 × 1 × 32768 | 1024 | **1.38×** | **1.42×** | 9.8 | 13.6 | 854 | 47.6% |
| Gemma4-256 32/16 B=8 w=1024 | 32 / 16 | 8 × 1 × 32768 | 1024 | **1.19×** | **1.44×** | 46.1 | 54.7 | 1,456 | 81.3% |
| General-256 32/16 B=1 KV=32K | 32 / 16 | 1 × 1 × 32768 | full | **1.04×** | **1.20×** | 164.5 | 171.9 | 1,631 | 91.0% |
| Gemma4-256 32/16 Q=8 B=4 w=1024 | 32 / 16 | 4 × 8 × 32768 | 1024 | **1.26×** | **2.31×** | 28.7 | 36.0 | 1,170 | 65.3% |

</details>

<details>
<summary>FP8 KV · head_dim = 512 · Prefill (full causal) · FlashInfer FA2 & vLLM Triton</summary>

| Shape | H_q / H_kv | Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite TFLOP/s | Boost-clock % of peak |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma4-512 32/4 4K full | 32 / 4 | 4096 × 4096 | full | **2.84×** | **3.00×** | 1584.0 | 4491.2 | 347.2 | 82.9% |
| Gemma4-512 32/4 16K full | 32 / 4 | 16384 × 16384 | full | **2.90×** | **3.21×** | 22678.3 | 65756.7 | 387.9 | 92.6% |

</details>

<details>
<summary>FP8 KV · head_dim = 512 · Decode (Q = 1) & Speculative Verify (Q = 8) · Best of FlashInfer & vLLM Triton</summary>

| Shape | H_q / H_kv | B × Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite GB/s | % of peak BW |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma4-512 32/4 B=1 KV=32K | 32 / 4 | 1 × 1 × 32768 | full | **1.16×** | **1.45×** | 88.3 | 102.5 | 1,521 | 84.9% |
| Gemma4-512 32/4 B=4 KV=32K | 32 / 4 | 4 × 1 × 32768 | full | **1.04×** | **1.35×** | 327.8 | 339.5 | 1,638 | 91.4% |
| Gemma4-512 32/4 Q=8 B=4 KV=32K | 32 / 4 | 4 × 8 × 32768 | full | **1.80×** | **4.52×** | 338.6 | 610.6 | 1,586 | 88.5% |

</details>

</details>

## RTX PRO 4000 Blackwell — raw benchmarks

Measured on a single **NVIDIA RTX PRO 4000 Blackwell** (24 GB, 70 SMs, `672.0 GB/s`, 145 W, Driver `595.112.07`, CUDA `13.2`) using the exact same PTX files developed for RTX PRO 6000 (**zero PTX modifications**), dispatched via the merged RTX PRO 4000 `manifest.json` profiles (`autotune=None`). Target-specific PTX tuning could further improve performance.

<details>
<summary>Show RTX PRO 4000 Blackwell raw benchmarks (GEMM & Attention)</summary>

### GEMM benchmarks

Both backends used the same prequantized inputs in stacked CUDA graphs with distinct buffers per layer and a 4× L2 cache eviction sweep before each timed replay. Each cell shows **reference time / GemLite PTX time** for the manifest-selected PTX kernel (`autotune=None`, **zero PTX modifications**; **71/80 wins**, max relative error `0.00027`). **Bold** marks ratios of 1.00× or higher at the displayed precision; `—` marks `(K×N, M)` combinations not included in the 16-shape single-GPU validation subset.

<details>
<summary>A4W4 NVFP4 · FlashInfer CUTLASS</summary>

| Projection | K×N | M=1 | M=8 | M=16 | M=64 | M=512 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QKV (4K×12K) | 4096×12288 | **1.03×** | **1.01×** | **1.00×** | **1.01×** | **1.04×** | **1.04×** | — | — |
| Gemma full QKV | 5376×20480 | **1.02×** | — | **1.02×** | **1.03×** | — | **1.04×** | — | — |
| Llama down | 14336×4096 | **1.06×** | — | **1.06×** | — | — | **1.04×** | — | — |
| Square 8K | 8192×8192 | — | — | — | — | — | — | **1.04×** | — |
| Square 16K | 16384×16384 | **1.04×** | — | — | — | — | — | — | **1.58×** |

</details>

<details>
<summary>A4W4 MXFP4 · FlashInfer cuDNN</summary>

| Projection | K×N | M=1 | M=8 | M=16 | M=64 | M=512 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QKV (4K×12K) | 4096×12288 | **1.23×** | **1.20×** | **1.18×** | **1.18×** | **1.21×** | **1.23×** | — | — |
| Gemma full QKV | 5376×20480 | **1.36×** | — | **1.36×** | **1.35×** | — | **1.22×** | — | — |
| Llama down | 14336×4096 | **1.37×** | — | **1.38×** | — | — | **1.31×** | — | — |
| Square 8K | 8192×8192 | — | — | — | — | — | — | **1.36×** | — |
| Square 16K | 16384×16384 | **1.48×** | — | — | — | — | — | — | **2.08×** |

</details>

<details>
<summary>A8W8 MXFP8 · FlashInfer CUTLASS</summary>

| Projection | K×N | M=1 | M=8 | M=16 | M=64 | M=512 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QKV (4K×12K) | 4096×12288 | **1.03×** | **1.03×** | **1.02×** | **1.05×** | **1.14×** | **1.11×** | — | — |
| Gemma full QKV | 5376×20480 | **1.03×** | — | **1.02×** | **1.01×** | — | **1.12×** | — | — |
| Llama down | 14336×4096 | **1.04×** | — | **1.02×** | — | — | **1.23×** | — | — |
| Square 8K | 8192×8192 | — | — | — | — | — | — | **1.44×** | — |
| Square 16K | 16384×16384 | **1.04×** | — | — | — | — | — | — | **1.54×** |

</details>

<details>
<summary>A8W8 block FP8 · vLLM / FlashInfer CUTLASS</summary>

| Projection | K×N | M=1 | M=8 | M=16 | M=64 | M=512 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QKV (4K×12K) | 4096×12288 | **1.03×** | **1.00×** | **1.00×** | **1.00×** | 0.98× | 0.98× | — | — |
| Gemma full QKV | 5376×20480 | **1.01×** | — | **1.01×** | **1.02×** | — | 0.98× | — | — |
| Llama down | 14336×4096 | **1.01×** | — | **1.01×** | — | — | 0.99× | — | — |
| Square 8K | 8192×8192 | — | — | — | — | — | — | **1.02×** | — |
| Square 16K | 16384×16384 | **1.02×** | — | — | — | — | — | — | 0.98× |

</details>

<details>
<summary>A8W8 channel FP8 · vLLM CUTLASS</summary>

| Projection | K×N | M=1 | M=8 | M=16 | M=64 | M=512 | M=4096 | M=8192 | M=16384 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QKV (4K×12K) | 4096×12288 | 0.96× | **1.04×** | **1.03×** | **1.01×** | **1.08×** | **1.06×** | — | — |
| Gemma full QKV | 5376×20480 | **1.04×** | — | **1.02×** | **1.01×** | — | **1.06×** | — | — |
| Llama down | 14336×4096 | **1.05×** | — | **1.04×** | — | — | **1.18×** | — | — |
| Square 8K | 8192×8192 | — | — | — | — | — | — | **1.52×** | — |
| Square 16K | 16384×16384 | **1.04×** | — | — | — | — | — | — | **1.55×** |

</details>

#### Memory bandwidth at M = 1

For 1 × 16,384 × 16,384, effective bandwidth counts one read of the packed weights, activations and scales, plus one BF16 output write. It excludes padding and cache traffic.

The NVIDIA RTX PRO 4000 Blackwell has a theoretical memory bandwidth of **672.0 GB/s**.

| Format | GemLite PTX (GB/s) | GemLite % of peak | Reference (GB/s) | Reference % of peak |
| --- | ---: | ---: | ---: | ---: |
| NVFP4 | **611.2** | **90.9%** | 589.7 | 87.8% |
| MXFP4 | **611.0** | **90.9%** | 412.3 | 61.3% |
| MXFP8 | **614.8** | **91.5%** | 591.4 | 88.0% |
| FP8 block | **607.0** | **90.3%** | 597.7 | 88.9% |
| FP8 channel | **615.9** | **91.6%** | 593.8 | 88.4% |

#### Compute throughput at M = K = N = 16,384

Throughput counts 2 × M × K × N operations (median per-layer CUDA-graph replay time).

From NVIDIA's published boost-clock specification (70 SMs, 1,290 sparse AI TOPS), the RTX PRO 4000 Blackwell has a theoretical dense Tensor Core peak of **645.1 TFLOP/s for FP4** and **322.6 TFLOP/s for FP8**. Percentages are computed against this published boost-clock peak (no separate sustained-clock survey was recorded on RTX PRO 4000); under its 145 W TDP limit, sustained SM clocks during dense 16K³ GEMMs run significantly below peak boost.

| Format | GemLite PTX (TFLOP/s) | Boost-clock % of peak | Reference (TFLOP/s) | Boost-clock % of peak |
| --- | ---: | ---: | ---: | ---: |
| NVFP4 | **438.9** | **68.0%** | 278.1 | 43.1% |
| MXFP4 | **406.5** | **63.0%** | 195.5 | 30.3% |
| MXFP8 | **201.5** | **62.5%** | 131.2 | 40.7% |
| FP8 block | 193.1 | 59.9% | **196.7** | **61.0%** |
| FP8 channel | **211.0** | **65.4%** | 135.8 | 42.1% |

### Attention benchmarks

#### BF16 KV cache (`head_dim = 128, 256, 512`)

Paged BF16 attention (`head_dim = 128, 256, 512`, page size 16) in stacked CUDA graphs with 4× L2 eviction using the manifest-selected PTX kernel (`ptx.set_autotune(None)`, zero PTX modifications). Each cell shows **FlashAttention time / GemLite PTX time** (FlashAttention via FlashInfer FA2 on prefill/verify/drafter, and the fastest of FlashInfer FA2, Tensor-Core Decode, and non-TC Decode on decode `Q = 1`), alongside speedup vs. vLLM `TRITON_ATTN`. From NVIDIA's published boost-clock specification (70 SMs), RTX PRO 4000 Blackwell dense BF16 Tensor Core peak is **161.3 TFLOP/s** (sustained clocks run lower under 145 W TDP). Theoretical memory bandwidth is **672.0 GB/s**.

<details>
<summary>head_dim = 128 · Prefill (full causal & sliding window w = 2048) · FlashInfer FA2 & vLLM Triton</summary>

| Shape | H_q / H_kv | Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite TFLOP/s | Boost-clock % of peak |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer-128 32/2 4K full | 32 / 2 | 4096 × 4096 | full | **1.04×** | **2.72×** | 1400.5 | 1461.0 | 98.2 | 60.9% |
| Glimmer-128 32/2 16K full | 32 / 2 | 16384 × 16384 | full | **1.01×** | **2.78×** | 21428.4 | 21569.1 | 102.6 | 63.6% |
| Glimmer-128 32/2 16K w=2048 | 32 / 2 | 16384 × 16384 | 2048 | 0.99× | **3.30×** | 5366.2 | 5325.6 | 96.0 | 59.5% |
| Qwen-128 28/4 16K full (G=7) | 28 / 4 | 16384 × 16384 | full | **1.01×** | **3.34×** | 18990.9 | 19115.7 | 101.3 | 62.8% |

</details>

<details>
<summary>head_dim = 128 · Decode (Q = 1), Speculative Verify (Q = 16) & DFlash2 Drafter (Q = 16) · Best of FlashInfer & vLLM Triton</summary>

| Shape | H_q / H_kv | B × Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite GB/s | % of peak BW |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer-128 32/2 B=1 KV=32K | 32 / 2 | 1 × 1 × 32768 | full | **1.04×** | **1.03×** | 60.9 | 63.4 | 551 | 81.9% |
| Glimmer-128 32/2 B=8 KV=32K | 32 / 2 | 8 × 1 × 32768 | full | **1.00×** | **1.02×** | 442.4 | 444.4 | 607 | 90.3% |
| Llama3-128 64/8 B=4 KV=32K | 64 / 8 | 4 × 1 × 32768 | full | **1.00×** | **1.05×** | 872.8 | 875.9 | 615 | 91.5% |
| MHA-128 32/32 B=1 KV=16K | 32 / 32 | 1 × 1 × 16384 | full | **1.00×** | **1.01×** | 439.2 | 440.6 | 611 | 90.9% |
| Glimmer-128 32/2 Q=16 B=4 KV=32K | 32 / 2 | 4 × 16 × 32768 | full | **1.00×** | **3.13×** | 422.0 | 422.6 | 318 | 47.3% |
| DFlash2-128 32/8 Q=16 B=8 w=2048 | 32 / 8 | 8 × 16 × 2048 | non-causal 2048 | **1.17×** | **1.77×** | 119.0 | 138.8 | 564 | 83.9% |

</details>

<details>
<summary>head_dim = 256 · Prefill (sliding window w = 1024 & full causal) · FlashInfer FA2 & vLLM Triton</summary>

| Shape | H_q / H_kv | Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite TFLOP/s | Boost-clock % of peak |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma4-256 32/16 4K w=1024 | 32 / 16 | 4096 × 4096 | 1024 | **1.14×** | **2.32×** | 1394.0 | 1585.1 | 86.3 | 53.5% |
| Gemma4-256 32/16 16K w=1024 | 32 / 16 | 16384 × 16384 | 1024 | **1.13×** | **2.34×** | 6064.8 | 6824.5 | 87.8 | 54.4% |
| Gemma4-256 32/16 16K full | 32 / 16 | 16384 × 16384 | full | **1.11×** | **2.90×** | 45929.6 | 50926.1 | 95.8 | 59.4% |

</details>

<details>
<summary>head_dim = 256 · Decode (Q = 1) & Speculative Verify (Q = 8) · Best of FlashInfer & vLLM Triton</summary>

| Shape | H_q / H_kv | B × Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite GB/s | % of peak BW |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma4-256 32/16 B=1 w=1024 | 32 / 16 | 1 × 1 × 32768 | 1024 | **1.16×** | **1.07×** | 31.9 | 37.2 | 525 | 78.1% |
| Gemma4-256 32/16 B=8 w=1024 | 32 / 16 | 8 × 1 × 32768 | 1024 | **1.01×** | **1.04×** | 229.4 | 232.3 | 585 | 87.1% |
| General-256 32/16 B=1 KV=32K | 32 / 16 | 1 × 1 × 32768 | full | **1.01×** | **1.01×** | 871.9 | 876.5 | 616 | 91.6% |
| Gemma4-256 32/16 Q=8 B=4 w=1024 | 32 / 16 | 4 × 8 × 32768 | 1024 | **1.06×** | **1.23×** | 119.9 | 127.5 | 559 | 83.3% |

</details>

<details>
<summary>head_dim = 512 · Prefill (full causal) · FlashInfer FA2 & vLLM Triton</summary>

| Shape | H_q / H_kv | Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite TFLOP/s | Boost-clock % of peak |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma4-512 32/4 4K full | 32 / 4 | 4096 × 4096 | full | **1.77×** | **2.06×** | 6611.8 | 11728.6 | 83.2 | 51.6% |
| Gemma4-512 32/4 16K full | 32 / 4 | 16384 × 16384 | full | **1.71×** | **2.03×** | 103961.0 | 178138.0 | 84.6 | 52.5% |

</details>

<details>
<summary>head_dim = 512 · Decode (Q = 1) & Speculative Verify (Q = 8) · Best of FlashInfer & vLLM Triton</summary>

| Shape | H_q / H_kv | B × Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite GB/s | % of peak BW |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma4-512 32/4 B=1 KV=32K | 32 / 4 | 1 × 1 × 32768 | full | **1.02×** | **1.01×** | 442.0 | 452.2 | 607 | 90.4% |
| Gemma4-512 32/4 B=4 KV=32K | 32 / 4 | 4 × 1 × 32768 | full | **1.01×** | **1.01×** | 1743.3 | 1764.2 | 616 | 91.6% |
| Gemma4-512 32/4 Q=8 B=4 KV=32K | 32 / 4 | 4 × 8 × 32768 | full | **1.14×** | **1.63×** | 1768.5 | 2012.0 | 607 | 90.3% |

</details>

#### FP8 KV cache (`head_dim = 128, 256, 512`, BF16 Q/O, FP8 E4M3 K/V)

Same stacked CUDA-graph + 4× L2 eviction methodology (`ptx.set_autotune(None)`, `k_scale = v_scale = 0.5`). Compares GemLite PTX FP8 KV against the best of FlashInfer (`FA2`, Tensor-Core Decode, non-TC Decode) and vLLM `TRITON_ATTN`. From NVIDIA's published boost-clock specification (70 SMs), RTX PRO 4000 Blackwell dense FP8 Tensor Core peak is **322.6 TFLOP/s** (sustained clocks run lower under 145 W TDP). Theoretical memory bandwidth is **672.0 GB/s**; all 39 measured shapes match FlashInfer FA2 with cosine similarity `>= 0.99959` (**38/39 wins vs. FlashInfer**, **39/39 wins vs. Triton**). On `Q = 16` verify (`head_dim = 128`), vLLM's `triton_unified_attention.py` hard-caps 3D split-KV at `MAX_3D_QUERY_LEN = 8` and falls back to the 2D non-split kernel.

<details>
<summary>FP8 KV · head_dim = 128 · Prefill (full causal & sliding window w = 2048) · FlashInfer FA2 & vLLM Triton</summary>

| Shape | H_q / H_kv | Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite TFLOP/s | Boost-clock % of peak |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer-128 32/2 4K full | 32 / 2 | 4096 × 4096 | full | **1.78×** | **5.31×** | 902.9 | 1607.2 | 152.3 | 47.2% |
| Glimmer-128 32/2 16K full | 32 / 2 | 16384 × 16384 | full | **1.79×** | **5.76×** | 13010.5 | 23312.1 | 169.0 | 52.4% |

</details>

<details>
<summary>FP8 KV · head_dim = 128 · Decode (Q = 1) & Speculative Verify (Q = 16) · Best of FlashInfer & vLLM Triton</summary>

| Shape | H_q / H_kv | B × Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite GB/s | % of peak BW |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Glimmer-128 32/2 B=1 KV=32K | 32 / 2 | 1 × 1 × 32768 | full | **1.15×** | **1.63×** | 32.8 | 37.9 | 511 | 76.0% |
| Glimmer-128 32/2 B=8 KV=32K | 32 / 2 | 8 × 1 × 32768 | full | **1.05×** | **1.24×** | 227.2 | 238.3 | 591 | 87.9% |
| Glimmer-128 32/2 Q=16 B=4 KV=32K | 32 / 2 | 4 × 16 × 32768 | full | **1.63×** | **5.21×** | 261.6 | 425.6 | 257 | 38.2% |

</details>

<details>
<summary>FP8 KV · head_dim = 256 · Prefill (sliding window w = 1024 & full causal) · FlashInfer FA2 & vLLM Triton</summary>

| Shape | H_q / H_kv | Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite TFLOP/s | Boost-clock % of peak |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma4-256 32/16 4K w=1024 | 32 / 16 | 4096 × 4096 | 1024 | **2.54×** | **3.67×** | 867.8 | 2202.6 | 138.6 | 43.0% |
| Gemma4-256 32/16 16K w=1024 | 32 / 16 | 16384 × 16384 | 1024 | **2.60×** | **3.76×** | 3741.6 | 9734.4 | 142.3 | 44.1% |
| Gemma4-256 32/16 16K full | 32 / 16 | 16384 × 16384 | full | **2.18×** | **5.94×** | 28959.1 | 63109.0 | 151.9 | 47.1% |

</details>

<details>
<summary>FP8 KV · head_dim = 256 · Decode (Q = 1) & Speculative Verify (Q = 8) · Best of FlashInfer & vLLM Triton</summary>

| Shape | H_q / H_kv | B × Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite GB/s | % of peak BW |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma4-256 32/16 B=1 w=1024 | 32 / 16 | 1 × 1 × 32768 | 1024 | **1.50×** | **1.40×** | 18.2 | 27.2 | 462 | 68.7% |
| Gemma4-256 32/16 B=8 w=1024 | 32 / 16 | 8 × 1 × 32768 | 1024 | **1.06×** | **1.43×** | 117.8 | 124.8 | 570 | 84.8% |
| General-256 32/16 B=1 KV=32K | 32 / 16 | 1 × 1 × 32768 | full | **1.03×** | **1.19×** | 440.2 | 453.3 | 610 | 90.7% |
| Gemma4-256 32/16 Q=8 B=4 w=1024 | 32 / 16 | 4 × 8 × 32768 | 1024 | **1.14×** | **1.49×** | 65.0 | 73.8 | 517 | 76.9% |

</details>

<details>
<summary>FP8 KV · head_dim = 512 · Prefill (full causal) · FlashInfer FA2 & vLLM Triton</summary>

| Shape | H_q / H_kv | Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite TFLOP/s | Boost-clock % of peak |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma4-512 32/4 4K full | 32 / 4 | 4096 × 4096 | full | **3.17×** | **3.34×** | 3774.5 | 11964.4 | 145.7 | 45.2% |
| Gemma4-512 32/4 16K full | 32 / 4 | 16384 × 16384 | full | **3.04×** | **3.39×** | 57395.8 | 174215.5 | 153.3 | 47.5% |

</details>

<details>
<summary>FP8 KV · head_dim = 512 · Decode (Q = 1) & Speculative Verify (Q = 8) · Best of FlashInfer & vLLM Triton</summary>

| Shape | H_q / H_kv | B × Q × KV | Window | Speedup vs FlashAttention | Speedup vs Triton | GemLite PTX (µs) | FlashAttention (µs) | GemLite GB/s | % of peak BW |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma4-512 32/4 B=1 KV=32K | 32 / 4 | 1 × 1 × 32768 | full | **1.09×** | **1.30×** | 227.3 | 248.3 | 590 | 87.9% |
| Gemma4-512 32/4 B=4 KV=32K | 32 / 4 | 4 × 1 × 32768 | full | **1.05×** | **1.34×** | 876.3 | 920.2 | 613 | 91.2% |
| Gemma4-512 32/4 Q=8 B=4 KV=32K | 32 / 4 | 4 × 8 × 32768 | full | **1.93×** | **4.37×** | 896.4 | 1730.3 | 599 | 89.1% |

</details>

</details>

## vLLM benchmarks (RTX PRO 6000 Blackwell)

All end-to-end vLLM serving benchmarks below were conducted on a single **NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, Driver `580.95.05`, CUDA `13.0`)**.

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

After two warmups, we submitted one wave of 1, 4, 8 or 16 requests together per setting. Runs used text-only prompts, greedy decoding and CUDA graphs for decode. All GemLite runs used a single unified codebase on the same GPUs, checkpoints, prompts and seeds as the reference backends.

Each column shows **prompt length × requests submitted together**. The 32K and 64K prompts generated 512 and 1,024 tokens per request, respectively.
TTFT, decode throughput and E2E are request medians. **Bold** marks the best displayed time or throughput.

- **TTFT** is time to first token in seconds, including queueing and prefill.
- **Decode** is tokens per second per request from first to last token, including scheduling pauses. Requests can start decoding at different times.
- **E2E** is time in seconds from submission to stream completion.
- **ms/round** for one request is the time from first to last token divided by vLLM’s draft-round count. For concurrent requests, we average intervals between streamed token groups while all requests are decoding simultaneously. A dash (`—`) means no shared decode window existed across all requests (typically because KV cache saturated and serialized requests into waves, so early requests finished decoding before later ones completed prefill) or the streamed interval count differed from vLLM’s draft count.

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
<summary>Glimmer 1.5 30B · Mixed MXFP8 + NVFP4 · No drafter</summary>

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
<summary>Glimmer 1.5 30B · Mixed MXFP8 + NVFP4 · DFlash</summary>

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
<summary>Glimmer 1.5 30B · FP8 block · No drafter</summary>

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
<summary>Glimmer 1.5 30B · FP8 block · DFlash</summary>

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
<summary>Glimmer 1.5 30B · FP8 channel · No drafter</summary>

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
<summary>Glimmer 1.5 30B · FP8 channel · DFlash</summary>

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

#### BF16 KV cache (GemLite PTX Attention vs. FlashInfer)

Both checkpoints used chunked prefill and BF16 KV cache (`VLLM_USE_RUST_FRONTEND=1`). `GemLite (GEMM + Attn)` omits `--attention-backend` and auto-selects `GEMLITE_PTX` paged attention on all 60 target layers (`head_dim = 256` sliding and `head_dim = 512` full) and all 5 DFlash drafter layers (`head_dim = 128`). `GemLite (GEMM only)` and all reference backends use `--attention-backend FLASHINFER` (`FLASH_ATTN` on SM120a falls back to FA2 and does not support `head_dim = 512`).

BF16 KV cache halves KV capacity relative to FP8 KV cache, so all BF16 runs are capped at concurrency 8 (with `--gpu-memory-utilization 0.91`, NVFP4 stays non-saturated up to `32K ×8` and `64K ×4` on `GEMLITE_PTX`, while FP8 block DFlash saturates above `32K ×4` / `64K ×1`; FlashInfer saturates earlier on DFlash because its CUDA graphs take `5.43–5.45 GiB` vs. `1.23–1.25 GiB` for GemLite PTX). When KV cache saturates and requests serialize into smaller waves, per-request median Decode can appear higher for backends running fewer requests concurrently, while TTFT and E2E reflect the full speedup.

**Pooled DFlash acceptance (BF16 KV cache)**

| Gemma 4 31B configuration | GemLite (GEMM + Attn) | GemLite (GEMM only) | CUTLASS | Humming | CuTe-DSL (B12X) | CuTe-DSL (FlashInfer B12X) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NVFP4 | 24.883% | 24.891% | 25.067% | 23.897% | 25.549% | 25.736% |
| FP8 block | 25.135% | 26.304% | 24.960% | — | 25.839% | — |

<details>
<summary>Gemma 4 31B · NVFP4 · No drafter (BF16 KV cache)</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 64K ×1 | 64K ×4 | 64K ×8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite (GEMM + Attn) | **2.93** | **8.52** | **14.47** | **8.16** | **21.62** | **36.90** |
|  | GemLite (GEMM only) | 4.15 | 11.85 | 20.17 | 13.14 | 33.65 | 59.34 |
|  | CUTLASS | 4.31 | 12.62 | 21.26 | 13.46 | 34.68 | 60.86 |
|  | Humming | 4.85 | 13.98 | 23.69 | 14.55 | 37.34 | 65.64 |
|  | CuTe-DSL (B12X) | 4.61 | 13.24 | 22.46 | 14.04 | 36.05 | 63.42 |
|  | CuTe-DSL (FlashInfer B12X) | 4.60 | 13.24 | 22.45 | 14.04 | 36.04 | 63.40 |
| Decode (tok/s) ↑ | GemLite (GEMM + Attn) | **58.23** | **33.39** | **19.73** | **52.78** | **24.18** | **15.03** |
|  | GemLite (GEMM only) | 56.83 | 29.98 | 16.90 | 51.44 | 20.18 | 12.82 |
|  | CUTLASS | 52.48 | 29.17 | 16.50 | 47.88 | 19.62 | 12.46 |
|  | Humming | 52.13 | 27.85 | 15.54 | 47.72 | 18.98 | 11.91 |
|  | CuTe-DSL (B12X) | 51.20 | 27.91 | 15.80 | 46.80 | 19.08 | 12.11 |
|  | CuTe-DSL (FlashInfer B12X) | 51.84 | 28.15 | 15.86 | 47.35 | 19.17 | 12.15 |
| E2E (s) ↓ | GemLite (GEMM + Attn) | **11.71** | **23.96** | **40.45** | **27.54** | **64.32** | **105.18** |
|  | GemLite (GEMM only) | 13.14 | 29.14 | 50.54 | 33.03 | 85.01 | 139.33 |
|  | CUTLASS | 14.05 | 30.39 | 52.38 | 34.82 | 87.47 | 143.21 |
|  | Humming | 14.66 | 32.63 | 56.75 | 35.99 | 91.97 | 151.74 |
|  | CuTe-DSL (B12X) | 14.59 | 31.83 | 54.97 | 35.91 | 90.37 | 148.11 |
|  | CuTe-DSL (FlashInfer B12X) | 14.46 | 31.67 | 54.84 | 35.64 | 90.09 | 147.85 |

</details>

<details>
<summary>Gemma 4 31B · NVFP4 · DFlash (BF16 KV cache)</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 64K ×1 | 64K ×4 | 64K ×8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite (GEMM + Attn) | **2.96** | **8.66** | **13.61** | **8.26** | **20.78** | **44.18** |
|  | GemLite (GEMM only) | 4.29 | 10.85 | 20.30 | 13.44 | 33.72 | 74.77 |
|  | CUTLASS | 4.45 | 11.50 | 20.52 | 13.75 | 34.64 | 77.55 |
|  | Humming | 4.97 | 12.70 | 22.74 | 14.78 | 37.16 | 82.70 |
|  | CuTe-DSL (B12X) | 4.73 | 12.08 | 21.63 | 14.30 | 35.96 | 80.27 |
|  | CuTe-DSL (FlashInfer B12X) | 4.72 | 12.03 | 21.58 | 14.26 | 35.92 | 80.23 |
| Decode (tok/s) ↑ | GemLite (GEMM + Attn) | **120.19** | **58.71** | **29.43** | **104.80** | 40.05 | **33.39** |
|  | GemLite (GEMM only) | 102.99 | 38.94 | 29.15 | 99.37 | 36.22 | 26.36 |
|  | CUTLASS | 91.85 | 40.64 | 22.21 | 86.42 | 34.54 | 24.32 |
|  | Humming | 90.61 | 35.53 | 24.76 | 78.77 | 27.97 | 27.77 |
|  | CuTe-DSL (B12X) | 104.75 | 37.32 | 23.98 | 80.43 | **45.57** | 23.22 |
|  | CuTe-DSL (FlashInfer B12X) | 105.18 | 37.35 | 25.96 | 80.15 | 45.19 | 29.90 |
| E2E (s) ↓ | GemLite (GEMM + Attn) | **7.21** | **17.69** | **31.19** | **18.02** | **46.94** | **83.10** |
|  | GemLite (GEMM only) | 9.25 | 24.30 | 42.17 | 23.74 | 68.87 | 116.30 |
|  | CUTLASS | 10.02 | 24.63 | 43.63 | 25.58 | 71.31 | 120.29 |
|  | Humming | 10.61 | 27.53 | 48.51 | 27.77 | 75.00 | 128.08 |
|  | CuTe-DSL (B12X) | 9.61 | 26.22 | 45.51 | 27.02 | 72.74 | 124.50 |
|  | CuTe-DSL (FlashInfer B12X) | 9.57 | 26.16 | 45.58 | 27.03 | 72.83 | 121.75 |
| ms/round ↓ | GemLite (GEMM + Attn) | **22.49** | **30.26** | **40.52** | **24.53** | **37.93** | — |
|  | GemLite (GEMM only) | 28.19 | 36.64 | — | 29.93 | — | — |
|  | CUTLASS | 29.59 | 38.34 | — | 31.91 | — | — |
|  | Humming | 29.52 | 38.34 | — | 32.07 | — | — |
|  | CuTe-DSL (B12X) | 29.93 | 38.89 | — | 32.36 | — | — |
|  | CuTe-DSL (FlashInfer B12X) | 29.81 | 38.96 | — | 32.48 | — | — |
| Draft acceptance (%) | GemLite (GEMM + Attn) | 24.34 | 23.61 | 25.75 | 22.54 | 25.59 | 24.79 |
|  | GemLite (GEMM only) | 27.19 | 23.61 | 24.12 | 28.49 | 24.79 | 25.12 |
|  | CUTLASS | 24.54 | 26.09 | 25.95 | 25.18 | 23.56 | 25.19 |
|  | Humming | 24.23 | 22.02 | 24.04 | 21.80 | 25.27 | 23.91 |
|  | CuTe-DSL (B12X) | 30.76 | 24.33 | 26.53 | 22.90 | 25.94 | 25.25 |
|  | CuTe-DSL (FlashInfer B12X) | 30.76 | 24.33 | 26.54 | 22.90 | 25.94 | 25.70 |

</details>

<details>
<summary>Gemma 4 31B · FP8 block · No drafter (BF16 KV cache)</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 64K ×1 | 64K ×4 | 64K ×8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite (GEMM + Attn) | **4.48** | **12.18** | **20.31** | **11.26** | **28.27** | **71.13** |
|  | GemLite (GEMM only) | 5.59 | 14.01 | 25.28 | 16.03 | 40.14 | 109.41 |
|  | CUTLASS | 5.77 | 14.57 | 26.18 | 16.36 | 41.06 | 112.39 |
|  | CuTe-DSL (B12X) | 7.06 | 17.82 | 32.00 | 18.93 | 47.48 | 123.34 |
| Decode (tok/s) ↑ | GemLite (GEMM + Attn) | **38.34** | **22.77** | **14.31** | **35.87** | **17.92** | 13.77 |
|  | GemLite (GEMM only) | 37.82 | 20.35 | 13.23 | 35.37 | 16.99 | **14.78** |
|  | CUTLASS | 35.75 | 19.74 | 12.85 | 33.60 | 16.49 | 14.37 |
|  | CuTe-DSL (B12X) | 36.42 | 18.67 | 11.59 | 34.19 | 15.75 | 13.51 |
| E2E (s) ↓ | GemLite (GEMM + Attn) | **17.81** | **34.69** | **56.17** | **39.78** | **85.89** | **145.47** |
|  | GemLite (GEMM only) | 19.10 | 39.43 | 64.10 | 44.96 | 101.39 | 178.64 |
|  | CUTLASS | 20.06 | 40.76 | 66.16 | 46.81 | 104.12 | 183.60 |
|  | CuTe-DSL (B12X) | 21.09 | 45.63 | 76.36 | 48.85 | 113.75 | 199.07 |

</details>

<details>
<summary>Gemma 4 31B · FP8 block · DFlash (BF16 KV cache)</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 64K ×1 | 64K ×4 | 64K ×8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite (GEMM + Attn) | **4.49** | **11.35** | **20.58** | **11.31** | **34.85** | **72.18** |
|  | GemLite (GEMM only) | 5.69 | 17.66 | 36.22 | 16.23 | 61.03 | 121.65 |
|  | CUTLASS | 5.89 | 18.54 | 37.16 | 16.60 | 62.91 | 128.80 |
|  | CuTe-DSL (B12X) | 7.23 | 21.99 | 43.98 | 19.27 | 71.34 | 139.14 |
| Decode (tok/s) ↑ | GemLite (GEMM + Attn) | **85.94** | 37.91 | 24.88 | **80.56** | 41.36 | 40.64 |
|  | GemLite (GEMM only) | 81.61 | **57.20** | **39.57** | 73.43 | **74.02** | **72.78** |
|  | CUTLASS | 66.97 | 38.03 | 38.58 | 64.47 | 67.55 | 65.31 |
|  | CuTe-DSL (B12X) | 70.14 | 34.42 | 34.06 | 65.20 | 68.16 | 69.93 |
| E2E (s) ↓ | GemLite (GEMM + Attn) | **10.43** | **25.30** | **41.51** | **24.01** | **60.37** | **91.92** |
|  | GemLite (GEMM only) | 11.95 | 30.54 | 49.15 | 30.16 | 74.79 | 135.34 |
|  | CUTLASS | 13.52 | 31.81 | 50.83 | 32.46 | 78.62 | 144.62 |
|  | CuTe-DSL (B12X) | 14.51 | 36.63 | 59.09 | 34.96 | 86.27 | 152.95 |
| ms/round ↓ | GemLite (GEMM + Attn) | **31.29** | **38.94** | — | **33.33** | — | — |
|  | GemLite (GEMM only) | 37.05 | — | — | 39.02 | — | — |
|  | CUTLASS | 38.34 | — | — | 40.79 | — | — |
|  | CuTe-DSL (B12X) | 38.35 | — | — | 40.76 | — | — |
| Draft acceptance (%) | GemLite (GEMM + Attn) | 24.14 | 24.95 | 26.73 | 24.15 | 25.71 | 24.34 |
|  | GemLite (GEMM only) | 29.08 | 26.54 | 26.00 | 26.69 | 27.02 | 25.84 |
|  | CUTLASS | 22.47 | 25.08 | 25.39 | 23.32 | 25.86 | 24.66 |
|  | CuTe-DSL (B12X) | 24.14 | 26.96 | 25.41 | 23.71 | 25.75 | 26.22 |

</details>

#### FP8 KV cache (GemLite PTX Attention vs. FlashInfer)

Both checkpoints used chunked prefill and `--kv-cache-dtype fp8` (`VLLM_USE_RUST_FRONTEND=1`). `GemLite (GEMM + Attn)` omits `--attention-backend` and auto-selects `GEMLITE_PTX` FP8 KV paged attention across all 60 target layers (`head_dim = 256` sliding and `head_dim = 512` full) and all 5 DFlash drafter layers (`head_dim = 128`). `GemLite (GEMM only)` and all reference backends use `--attention-backend FLASHINFER`. DFlash is capped at concurrency 8 because `--gpu-memory-utilization 0.91` with the BF16 drafter saturates KV cache at concurrency 16 (wave serialization).

**Pooled DFlash acceptance (FP8 KV cache · GemLite PTX vs. FlashInfer)**

| Gemma 4 31B configuration | GemLite (GEMM + Attn) | GemLite (GEMM only) | CUTLASS | Humming | CuTe-DSL (B12X) | CuTe-DSL (FlashInfer B12X) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NVFP4 | 25.497% | 25.120% | 25.885% | 24.940% | 25.190% | 24.927% |
| FP8 block | 25.488% | 26.062% | 24.866% | — | 26.089% | — |

<details>
<summary>Gemma 4 31B · NVFP4 · No drafter (FP8 KV cache)</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite (GEMM + Attn) | **2.33** | **6.83** | **11.61** | **21.01** | **5.87** | **15.70** | **27.49** | **51.22** |
|  | GemLite (GEMM only) | 4.11 | 11.75 | 19.97 | 36.45 | 12.68 | 33.18 | 58.57 | 109.45 |
|  | CUTLASS | 4.26 | 12.50 | 21.02 | 38.11 | 12.98 | 34.29 | 60.29 | 112.37 |
|  | Humming | 4.81 | 13.88 | 23.48 | 42.73 | 14.07 | 37.04 | 65.20 | 121.63 |
|  | CuTe-DSL (B12X) | 4.57 | 13.17 | 22.33 | 40.67 | 13.62 | 35.78 | 63.04 | 117.66 |
|  | CuTe-DSL (FlashInfer B12X) | 4.56 | 13.11 | 22.21 | 40.47 | 13.56 | 35.64 | 62.80 | 117.21 |
| Decode (tok/s) ↑ | GemLite (GEMM + Attn) | **62.00** | **41.41** | **26.36** | **15.29** | **58.74** | **32.94** | **19.98** | **11.25** |
|  | GemLite (GEMM only) | 60.99 | 35.26 | 20.34 | 11.01 | 57.71 | 25.34 | 13.72 | 7.29 |
|  | CUTLASS | 56.67 | 34.27 | 19.80 | 10.70 | 53.90 | 24.60 | 13.41 | 7.15 |
|  | Humming | 56.32 | 32.49 | 18.41 | 9.87 | 53.57 | 23.67 | 12.76 | 6.76 |
|  | CuTe-DSL (B12X) | 55.12 | 32.55 | 18.75 | 10.13 | 52.47 | 23.76 | 12.94 | 6.89 |
|  | CuTe-DSL (FlashInfer B12X) | 55.85 | 32.86 | 18.89 | 10.20 | 53.15 | 23.93 | 13.01 | 6.92 |
| E2E (s) ↓ | GemLite (GEMM + Attn) | **10.57** | **19.28** | **31.06** | **54.46** | **23.29** | **47.02** | **78.84** | **142.25** |
|  | GemLite (GEMM only) | 12.49 | 26.52 | 45.26 | 82.96 | 30.41 | 74.52 | 133.67 | 250.01 |
|  | CUTLASS | 13.28 | 27.70 | 47.00 | 85.94 | 31.96 | 76.86 | 137.09 | 255.81 |
|  | Humming | 13.88 | 29.96 | 51.44 | 94.63 | 33.17 | 81.36 | 145.97 | 273.34 |
|  | CuTe-DSL (B12X) | 13.85 | 29.19 | 49.76 | 91.19 | 33.11 | 79.88 | 142.69 | 266.43 |
|  | CuTe-DSL (FlashInfer B12X) | 13.71 | 28.98 | 49.45 | 90.67 | 32.81 | 79.43 | 142.02 | 265.28 |

</details>

<details>
<summary>Gemma 4 31B · NVFP4 · DFlash (FP8 KV cache)</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 64K ×1 | 64K ×4 | 64K ×8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite (GEMM + Attn) | **2.35** | **6.92** | **11.80** | **5.93** | **15.91** | **27.93** |
|  | GemLite (GEMM only) | 4.24 | 14.80 | 23.29 | 12.92 | 36.54 | 62.55 |
|  | CUTLASS | 4.40 | 15.32 | 24.12 | 13.23 | 37.47 | 64.08 |
|  | Humming | 4.95 | 17.24 | 27.12 | 14.31 | 40.74 | 69.53 |
|  | CuTe-DSL (B12X) | 4.71 | 16.43 | 25.86 | 13.87 | 39.39 | 67.23 |
|  | CuTe-DSL (FlashInfer B12X) | 4.69 | 16.35 | 25.74 | 13.82 | 39.26 | 67.03 |
| Decode (tok/s) ↑ | GemLite (GEMM + Attn) | **123.40** | **72.27** | **40.51** | **127.43** | **55.25** | **30.77** |
|  | GemLite (GEMM only) | 93.73 | 62.51 | 27.73 | 88.91 | 36.01 | 16.90 |
|  | CUTLASS | 82.48 | 62.21 | 26.92 | 89.23 | 34.66 | 16.99 |
|  | Humming | 93.12 | 59.38 | 25.40 | 85.38 | 33.40 | 17.14 |
|  | CuTe-DSL (B12X) | 89.82 | 57.56 | 26.34 | 91.27 | 33.89 | 16.69 |
|  | CuTe-DSL (FlashInfer B12X) | 90.21 | 57.86 | 25.35 | 91.80 | 34.42 | 16.07 |
| E2E (s) ↓ | GemLite (GEMM + Attn) | **6.49** | **14.08** | **24.73** | **13.96** | **34.73** | **61.37** |
|  | GemLite (GEMM only) | 9.70 | 23.56 | 41.71 | 24.43 | 66.27 | 123.57 |
|  | CUTLASS | 10.60 | 24.02 | 43.25 | 24.69 | 68.04 | 125.06 |
|  | Humming | 10.44 | 26.31 | 47.93 | 26.29 | 73.00 | 134.45 |
|  | CuTe-DSL (B12X) | 10.40 | 25.90 | 45.75 | 25.07 | 71.26 | 130.30 |
|  | CuTe-DSL (FlashInfer B12X) | 10.36 | 25.77 | 45.79 | 24.96 | 70.38 | 131.09 |
| ms/round ↓ | GemLite (GEMM + Attn) | **21.24** | **25.75** | **30.88** | **22.24** | **29.77** | **38.58** |
|  | GemLite (GEMM only) | 28.40 | 34.82 | 43.09 | 29.66 | 39.75 | 54.31 |
|  | CUTLASS | 29.64 | 35.37 | 43.95 | 30.41 | 40.45 | 55.11 |
|  | Humming | 29.82 | 35.82 | 44.19 | 30.80 | 40.73 | 53.82 |
|  | CuTe-DSL (B12X) | 29.94 | 36.31 | 44.06 | 31.22 | 41.29 | 54.41 |
|  | CuTe-DSL (FlashInfer B12X) | 29.81 | 36.12 | 45.06 | 31.04 | 41.25 | 56.30 |
| Draft acceptance (%) | GemLite (GEMM + Attn) | 23.22 | 26.23 | 24.31 | 26.24 | 25.60 | 25.95 |
|  | GemLite (GEMM only) | 24.11 | 23.74 | 25.62 | 23.42 | 26.39 | 24.91 |
|  | CUTLASS | 20.78 | 26.03 | 25.21 | 24.55 | 24.13 | 27.73 |
|  | Humming | 25.85 | 25.02 | 23.80 | 23.28 | 24.11 | 26.13 |
|  | CuTe-DSL (B12X) | 24.29 | 23.18 | 24.85 | 26.46 | 24.41 | 26.22 |
|  | CuTe-DSL (FlashInfer B12X) | 24.29 | 23.18 | 24.45 | 26.46 | 25.23 | 25.34 |

</details>

<details>
<summary>Gemma 4 31B · FP8 block · No drafter (FP8 KV cache)</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 32K ×16 | 64K ×1 | 64K ×4 | 64K ×8 | 64K ×16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite (GEMM + Attn) | **3.82** | **11.32** | **19.10** | **34.47** | **8.86** | **23.92** | **41.73** | **77.57** |
|  | GemLite (GEMM only) | 5.54 | 16.05 | 27.14 | 49.38 | 15.53 | 41.02 | 72.10 | 133.32 |
|  | CUTLASS | 5.74 | 16.77 | 28.27 | 51.31 | 15.94 | 42.27 | 74.18 | 137.03 |
|  | CuTe-DSL (B12X) | 7.02 | 20.63 | 34.67 | 62.83 | 18.49 | 49.29 | 86.32 | 159.01 |
| Decode (tok/s) ↑ | GemLite (GEMM + Attn) | **39.97** | **27.97** | **18.05** | **10.57** | **38.57** | **23.42** | **14.64** | **9.00** |
|  | GemLite (GEMM only) | 39.53 | 25.17 | 15.12 | 8.41 | 38.18 | 19.40 | 11.04 | 6.31 |
|  | CUTLASS | 37.62 | 24.30 | 14.64 | 8.15 | 36.37 | 18.80 | 10.75 | 6.15 |
|  | CuTe-DSL (B12X) | 38.21 | 23.37 | 13.24 | 7.06 | 36.93 | 18.01 | 9.92 | 5.48 |
| E2E (s) ↓ | GemLite (GEMM + Attn) | **16.61** | **29.78** | **47.53** | **82.87** | **35.39** | **68.04** | **111.89** | **191.36** |
|  | GemLite (GEMM only) | 18.46 | 36.71 | 61.14 | 110.29 | 42.32 | 94.86 | 165.36 | 295.72 |
|  | CUTLASS | 19.32 | 38.17 | 63.42 | 114.13 | 44.07 | 97.81 | 169.96 | 303.69 |
|  | CuTe-DSL (B12X) | 20.39 | 43.03 | 73.58 | 135.37 | 46.19 | 107.53 | 190.31 | 345.91 |

</details>

<details>
<summary>Gemma 4 31B · FP8 block · DFlash (FP8 KV cache)</summary>

| Metric | Backend | 32K ×1 | 32K ×4 | 32K ×8 | 64K ×1 | 64K ×4 | 64K ×8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TTFT (s) ↓ | GemLite (GEMM + Attn) | **3.90** | **11.58** | **19.60** | **9.07** | **24.53** | **42.83** |
|  | GemLite (GEMM only) | 5.68 | 19.81 | 31.18 | 15.77 | 43.44 | 72.53 |
|  | CUTLASS | 5.88 | 20.50 | 32.26 | 16.19 | 44.63 | 74.42 |
|  | CuTe-DSL (B12X) | 7.17 | 24.97 | 39.33 | 18.73 | 51.98 | 86.24 |
| Decode (tok/s) ↑ | GemLite (GEMM + Attn) | **82.41** | **52.27** | **25.99** | **86.98** | **41.31** | **22.23** |
|  | GemLite (GEMM only) | 76.60 | 50.47 | 21.41 | 72.52 | 27.83 | 19.52 |
|  | CUTLASS | 68.69 | 45.67 | 21.05 | 73.57 | 27.60 | 20.91 |
|  | CuTe-DSL (B12X) | 69.98 | 48.20 | 18.48 | 71.50 | 25.54 | 16.06 |
| E2E (s) ↓ | GemLite (GEMM + Attn) | **10.10** | **22.10** | **38.98** | **20.83** | **50.07** | **89.93** |
|  | GemLite (GEMM only) | 12.36 | 30.68 | 54.86 | 29.88 | 80.56 | 137.84 |
|  | CUTLASS | 13.32 | 32.00 | 56.83 | 30.10 | 82.70 | 149.61 |
|  | CuTe-DSL (B12X) | 14.47 | 36.74 | 67.19 | 33.04 | 93.07 | 169.72 |
| ms/round ↓ | GemLite (GEMM + Attn) | **30.70** | **34.37** | **40.33** | **32.14** | **38.21** | **48.05** |
|  | GemLite (GEMM only) | 37.48 | 43.61 | 52.24 | 38.33 | 48.36 | — |
|  | CUTLASS | 38.35 | 44.16 | 52.73 | 39.39 | 49.32 | — |
|  | CuTe-DSL (B12X) | 38.43 | 46.09 | 54.62 | 39.31 | 51.05 | — |
| Draft acceptance (%) | GemLite (GEMM + Attn) | 21.99 | 25.10 | 24.27 | 25.64 | 26.40 | 25.99 |
|  | GemLite (GEMM only) | 26.73 | 25.78 | 24.49 | 25.43 | 25.78 | 27.16 |
|  | CUTLASS | 23.49 | 23.12 | 24.97 | 27.28 | 25.33 | 24.85 |
|  | CuTe-DSL (B12X) | 24.29 | 27.26 | 25.28 | 26.14 | 26.31 | 26.22 |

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
  --enable-chunked-prefill \
  --kv-cache-dtype fp8 \
  --max-model-len 73728 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.91
```

With `VLLM_GEMLITE_ENABLE=1 GEMLITE_BACKEND=ptx`, omitting `--attention-backend` auto-selects `GEMLITE_PTX` on all 60 target layers (`head_dim = 256` sliding and `head_dim = 512` full) and all 5 DFlash drafter layers (`head_dim = 128`) for both **FP8 KV cache** (`--kv-cache-dtype fp8`) and **BF16 KV cache** (omit `--kv-cache-dtype fp8`). Pass `--attention-backend FLASHINFER` for `GemLite (GEMM only)` or reference backends.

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
