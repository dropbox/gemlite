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

## Autotuning

| `gemlite.set_autotune(...)` | On a miss |
| --- | --- |
| `"fast"` (default) | Measure eligible kernels on the GPU, then retime the fastest candidates. |
| `"max"` | Screen all compatible kernels and benchmark up to ten finalists in CUDA graphs with up to 16 layers. |
| `None` | Use the manifest’s compatible default without benchmarking. |

The dispatcher caches measured choices in memory and leaves the manifests unchanged.
Warm up the shapes you plan to capture before recording a CUDA graph.

[Kernel cards and benchmarks](kernels/sm_120a/README.md) · [vLLM integration](../vllm/README.md)
