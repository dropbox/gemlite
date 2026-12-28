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

### PTX backend

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMLITE_BACKEND` | `triton` | Set to `ptx` before creating or packing layers to use the native PTX backend. |
| `GEMLITE_PTX_AUTOTUNE` | `fast` | Autotune policy on a manifest miss: `fast`, `max`, or `none` (manifest default only). |
| `GEMLITE_GEMM_ORDERED_K` | `0` | Set to `1` before import to restrict GEMM selection to each manifest’s `ordered_k` profile (disables Split-K / Stream-K). |
| `GEMLITE_PTX_MANIFEST` | (unset) | Override a single format’s manifest with an absolute path to a manifest JSON file. |
| `GEMLITE_PTXAS_PATH` | (unset) | Path to a standalone `ptxas` binary to compile `.ptx` kernels instead of the CUDA driver JIT (CUBINs cached in `${XDG_CACHE_HOME:-$HOME/.cache}/gemlite/ptxas`). |

### vLLM integration

| Variable | Default | Purpose |
| --- | --- | --- |
| `VLLM_GEMLITE_ENABLE` | `0` | Set to `1` to route supported pre-quantized checkpoints through GemLite. |
| `VLLM_GEMLITE_ENABLE_LIST` | (unset) | Comma-separated subset of supported quantization schemes to enable. |
| `VLLM_GEMLITE_ONTHEFLY_QUANT` | (unset) | Preset name enabling on-the-fly quantization for BF16/FP16 checkpoints. |
| `VLLM_GEMLITE_SKIP_MODULES` | `lm_head,visual,vision` | Comma-separated module name components kept on stock vLLM (vision modules are always skipped). |
| `VLLM_GEMLITE_FUSE_ACT_QUANT` | `1` | Fuse eligible dense MLP activations into GemLite input quantization (`0` disables). |
| `VLLM_GEMLITE_FUSE_RMSNORM_QUANT` | `1` | Fuse eligible decoder `RMSNorm` layers with native PTX quantization (`0` disables). |
| `VLLM_GEMLITE_USE_VLLM_QUANT` | `0` | Set to `1` to delegate PTX activation quantization to vLLM instead of GemLite’s native quantizers (disables RMSNorm fusion). |

[Kernel cards and benchmarks](kernels/sm_120a/README.md) · [vLLM integration](../vllm/README.md)
