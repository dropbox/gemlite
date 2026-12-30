# Introduction

GemLite ships GPU kernels as `.ptx` files written in NVIDIA’s Parallel Thread
Execution (PTX) assembly language. The C++ dispatcher selects a kernel variant
and the CUDA driver compiles it for the GPU at load time.

The GemLite frontend manages tensors and passes device pointers, the input shape
and the current CUDA stream to `libgemlite_ptx.so`. The library uses the CUDA
Driver API directly and has no PyTorch dependency.

```python
import gemlite

gemlite.set_backend("ptx")  # Select before creating or packing layers
gemlite.set_autotune("fast")
```

```text
                     Kernel manifests
                            │
                            ▼
GemLite frontend ──► C++ dispatcher ──► CUDA driver ──► GPU
                            ▲
                            │
                       Autotuner
```

## Kernel layout

Find the [PTX sources](kernels/) at `kernels/<sm_version>/<kernel>/*.ptx`.
Each kernel directory groups variants of one operation for a GPU architecture.

```text
kernels/
└── <sm_version>/          GPU architecture, e.g. sm_120a
    ├── manifest.json      Supported devices
    ├── README.md          Kernel index and benchmarks
    └── <kernel>/          Operation, e.g. act_quant_fp8_channel
        ├── *.ptx          PTX source files for the kernel variants
        ├── manifest.json  Variant constraints and saved kernel choices
        └── README.md      Operation, variant descriptions and input requirements
```

Use `ptx.manifest_path(bundle, device=...)` to inspect a bundle on a specific GPU.
Omit `device` for the current GPU or pass `sm` to read files without initializing CUDA.

```python
from gemlite import ptx

path = ptx.manifest_path(ptx.MXFP8.bundle, device="cuda:0")
offline = ptx.manifest_path("act_quant_fp8_block", sm="sm_120a")
```

For dense layers, the manifest’s `weight_layout` selects a [packer](layouts/).
At load time GemLite pads K and checks N using that layout’s alignment rules.
GPUs that use the same layout share the same packer.

## Kernel selection

The dispatcher queries each GPU once, checks the architecture’s device list
and loads the requested operation’s manifest.

1. Check `autotuned_shapes` for an exact match on this GPU.
2. Reuse a compatible cached choice or a saved choice for the shape’s bucket.
   Bucketing groups similar shapes for selection. The launch uses the actual shape.
3. If there’s no match, apply the policy below. A single eligible kernel skips timing.

By default (`GEMLITE_GEMM_ORDERED_K=0`), all compatible GEMM variants are eligible.
Set `GEMLITE_GEMM_ORDERED_K=1` before importing GemLite to restrict selection to
the manifest’s `ordered_k` profile. This avoids splitting the K reduction across
workers and can reduce throughput. Each dense manifest in use must provide that
profile. For a single plan, `ptx.load(..., ordered=True)` or `ordered=False`
overrides the default.

## External `ptxas` compiler (`GEMLITE_PTXAS_PATH`)

By default, the CUDA driver JIT-compiles `.ptx` kernels at load time. Set
`GEMLITE_PTXAS_PATH=/path/to/ptxas` to compile PTX kernels with a specific `ptxas`
binary instead (for example, a newer CUDA toolkit `ptxas` than the one bundled
with the installed driver). Compiled CUBINs are cached on disk under
`${XDG_CACHE_HOME:-$HOME/.cache}/gemlite/ptxas`.

## Autotuning

| `gemlite.set_autotune(...)` | On a miss |
| --- | --- |
| `"fast"` (default) | Measure eligible kernels on the GPU, then retime the fastest candidates. |
| `"max"` | Screen all compatible kernels and benchmark up to ten finalists in CUDA graphs with up to 16 layers. |
| `None` | Use the manifest’s compatible default without benchmarking. |

The dispatcher caches measured choices in memory and leaves the manifests unchanged.
Warm up the shapes you plan to capture before recording a CUDA graph.

## Environment variables

Most users only need `GEMLITE_BACKEND=ptx` and `VLLM_GEMLITE_ENABLE=1` (plus `GEMLITE_PTXAS_PATH` if overriding the driver’s built-in PTX compiler). Everything else defaults to the fastest settings and is intended for custom overrides or debugging.

### Common

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMLITE_BACKEND` | `triton` | Set to `ptx` before starting vLLM to use the native PTX backend (standalone Python uses `gemlite.set_backend("ptx")`). |
| `VLLM_GEMLITE_ENABLE` | `0` | Set to `1` to route supported pre-quantized vLLM checkpoints through GemLite. |
| `GEMLITE_PTXAS_PATH` | (unset) | Path to a standalone `ptxas` binary (e.g., a newer CUDA toolkit `ptxas` on an older driver). Compiled CUBINs are cached in `${XDG_CACHE_HOME:-$HOME/.cache}/gemlite/ptxas`. |
| `GEMLITE_BUILD_BACKENDS` | `triton,ptx` (Linux), `triton` (other) | Build-time comma-separated backend list (`triton`, `ptx`). Set `GEMLITE_BUILD_BACKENDS=triton` during `pip install` to skip compiling `libgemlite_ptx.so`. |

### Advanced / debug

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMLITE_PTX_AUTOTUNE` | `fast` | On an uncached `(M, N, K)` shape: `fast` runs a quick GPU sweep, `max` runs a deeper multi-layer CUDA-graph sweep, and `none` skips timing and picks the manifest’s default/nearest bucket. |
| `GEMLITE_GEMM_ORDERED_K` | `0` | Set to `1` before import to restrict GEMM selection to single-CTA full-K kernels (`ordered_k` profile, disabling Split-K / Stream-K) for stricter reduction-order determinism at lower small/mid-M speed. |
| `GEMLITE_PTX_MANIFEST` | (unset) | Dev/testing override: point to a custom `manifest.json` to override that format for fused linear inference (single `.ptx` files are for the explicit prequantized `ptx.load(...)` API only). |
| `VLLM_GEMLITE_ENABLE_LIST` | (unset) | Comma-separated subset of quantization schemes to run on GemLite (e.g., `A4W4_NVFP_DYNAMIC`); other formats in the checkpoint stay on stock vLLM. |
| `VLLM_GEMLITE_ONTHEFLY_QUANT` | (unset) | For unquantized BF16/FP16 checkpoints: preset name (e.g., `NVFP4_DYNAMIC`, `MXFP8_DYNAMIC`) to quantize weights on the fly at load time. |
| `VLLM_GEMLITE_SKIP_MODULES` | `lm_head,visual,vision` | Comma-separated module name components kept on stock vLLM (vision modules are always skipped). |
| `VLLM_GEMLITE_FUSE_ACT_QUANT` | `1` | Fuse dense MLP activations (`silu_and_mul`, `gelu_tanh_and_mul`, etc.) into `down_proj`’s quantization kernel to avoid a BF16 global-memory round-trip (`0` disables). |
| `VLLM_GEMLITE_FUSE_RMSNORM_QUANT` | `1` | Fuse decoder `RMSNorm` (+ residual add) directly into the following linear’s PTX quantization kernel (`0` disables). |
| `VLLM_GEMLITE_ATTENTION` | `1` | Auto-select the `GEMLITE_PTX` paged attention backend (`head_dim = 128, 256, 512`, BF16 and FP8-E4M3 KV cache, SM120a) for both target and DFlash drafter models when `--attention-backend` is not explicitly set (`0` disables auto-selection; explicit `--attention-backend` always overrides). |
| `VLLM_GEMLITE_USE_VLLM_QUANT` | `0` | Debug/fallback flag: set to `1` to use vLLM’s stock activation quantizers instead of GemLite’s native PTX quantizers (also disables RMSNorm fusion). |

[Kernel cards and benchmarks](kernels/sm_120a/README.md) · [vLLM integration](../vllm/README.md)
