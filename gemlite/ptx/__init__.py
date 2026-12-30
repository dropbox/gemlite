# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""GemLite tensor frontend for the standalone CUDA Driver API library."""

import ctypes as ct
from functools import lru_cache
import json
import os
from pathlib import Path
from threading import Lock, local
import weakref

import torch

# Read the actual stream on every call, including CUDA graph capture.
_stream_ptr = getattr(torch._C, "_cuda_getCurrentRawStream",
                      lambda index: torch.cuda.current_stream(index).cuda_stream)
_get_device = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)

from .rmsnorm import rmsnorm_quantize
from .packing import FORMATS, FP8_CHANNEL, FP8_BLOCK, MXFP4, MXFP8, NVFP4, PACKERS, prepare_weights


KERNELS = Path(__file__).parent / "kernels"
# Resolve once before creating plans or tracing a model. Activation-only
# dispatchers and weight packing do not select a GEMM profile.
GEMM_ORDERED_K = os.getenv("GEMLITE_GEMM_ORDERED_K", "0") == "1"

_dispatches = weakref.WeakSet()
# Own launch templates only while hot. Dispatches retain bucket winners
# and their CUDA modules independently for the lifetime of captured graphs.
_PLAN_CACHE = {}
_PLAN_CACHE_LOCK = Lock()
_PLAN_CACHE_LIMIT = 2048
_scratch = local()  # One bounded eager buffer per calling thread.
_autotune = "fast"


def set_autotune(mode):
    """Select fast, max or None before loading plans. Existing GEMM handles stay fixed."""
    global _autotune, _PLAN_CACHE
    if mode in ("none", "None", "off"):
        mode = None
    if mode not in ("fast", "max", None):
        raise ValueError("Expected PTX autotune mode fast, max or None")
    with _PLAN_CACHE_LOCK:
        if mode == _autotune:
            return
        for dispatch in list(_dispatches):
            dispatch.set_autotune(mode or "none")
        _autotune = mode
        _cached_plan.cache_clear()
        # A concurrent miss can finish under the previous policy. Give the
        # new policy a fresh table so it never inherits that stale plan.
        _PLAN_CACHE = {}
        _scratch.last = None


def _cache_plan(plans, key, plan):
    with _PLAN_CACHE_LOCK:
        if plans is not _PLAN_CACHE or key in plans:
            return
        if len(plans) >= _PLAN_CACHE_LIMIT:
            del plans[next(iter(plans))]
        plans[key] = plan


# Keep ctypes callbacks alive for every dispatch using the Python adapter.
@ct.CFUNCTYPE(ct.c_uint64, ct.c_size_t, ct.c_void_p, ct.c_int)
def _allocate_eviction(size, stream, device):
    try:
        if _autotune == "max":
            # Max tuning adds independent layers one at a time. Decline requests
            # that cannot fit before the allocator starts flushing its cache.
            free, total = torch.cuda.mem_get_info(device)
            stats = torch.cuda.memory_stats(device)
            reserved = stats.get("reserved_bytes.all.current", 0)
            active = stats.get("active_bytes.all.current", 0)
            limit = int(total * torch.cuda.memory.get_per_process_memory_fraction(device))
            if size > min(free + reserved, limit) - active:
                return 0
        return torch.cuda.caching_allocator_alloc(size, device=device, stream=stream or 0)
    except RuntimeError:
        return 0


@ct.CFUNCTYPE(None, ct.c_uint64)
def _release_eviction(ptr):
    torch.cuda.caching_allocator_delete(ptr)


class _Format(ct.Structure):
    # glptx_format in gemlite_ptx.h. Read once with the plan.
    _fields_ = [(key, ct.c_char_p) for key in ("abi", "scale_dtype", "output_dtype", "acc_dtype")] + [
        (key, ct.c_int) for key in ("activation_bits", "weight_bits", "group_size", "has_alpha",
                                    "k_alignment", "scale_row_multiple")
    ]


_DTYPES = {b"ue8m0": torch.uint8, b"fp8e4nv": torch.float8_e4m3fn, b"bf16": torch.bfloat16, b"fp32": torch.float32}


class _Buffers(ct.Structure):
    _fields_ = [(key, ct.c_uint64) for key in ("a", "b", "sa", "sb", "alpha", "c")]


@lru_cache(maxsize=1)
def _driver():
    path = Path(__file__).with_name("libgemlite_ptx.so")
    if not path.is_file():
        raise RuntimeError(f"Missing {path}. Reinstall the Linux wheel or run make -C {path.parent}")
    lib = ct.CDLL(str(path))
    ptr = ct.c_void_p
    lib.glptx_architecture.argtypes = [ct.c_char_p, ct.c_int]
    lib.glptx_architecture.restype = ct.c_char_p
    lib.glptx_error.argtypes = []
    lib.glptx_error.restype = ct.c_char_p
    lib.glptx_has_quantizer.argtypes = [ptr]
    lib.glptx_can_fuse_alpha.argtypes = [ptr]
    lib.glptx_rmsnorm_submit.argtypes = [ptr, ct.c_size_t]
    lib.glptx_attn_open.argtypes = [ct.c_char_p, ct.POINTER(ptr)]
    lib.glptx_attn_open_tuned.argtypes = [ct.c_char_p, ct.c_char_p, ct.POINTER(ptr)]
    lib.glptx_attn_open_for_tuning.argtypes = [ct.c_char_p, ct.c_char_p, ct.POINTER(ptr)]
    lib.glptx_attn_set_autotune.argtypes = [ptr, ct.c_char_p]
    lib.glptx_attn_set_allocator.argtypes = [ptr, type(_allocate_eviction), type(_release_eviction)]
    lib.glptx_attn_tuning_results.argtypes = [ptr]
    lib.glptx_attn_tuning_results.restype = ct.c_char_p
    lib.glptx_attn_close.argtypes = [ptr]
    lib.glptx_attn_close.restype = None
    lib.glptx_attn_submit.argtypes = [ptr, ct.c_size_t]
    lib.glptx_rmsnorm_quantize.argtypes = [
        ptr, ct.c_int, ct.c_int, ct.c_int, ct.c_float, *([ct.c_uint64] * 7), ptr,
    ]
    lib.glptx_load_quantizer.argtypes = [ptr, ct.POINTER(ptr)]
    lib.glptx_release_quantizer.argtypes = [ptr]
    lib.glptx_release_quantizer.restype = None
    dims = [ct.c_int] * 4
    lib.glptx_quantize_can_fuse.argtypes = [ptr, *dims, ct.c_uint64, ct.c_uint64]
    lib.glptx_quantize_for_gemm.argtypes = [ptr, *dims, *([ct.c_uint64] * 6), ptr]
    lib.glptx_plan_format.argtypes = [ptr]
    lib.glptx_plan_format.restype = ct.POINTER(_Format)
    lib.glptx_plan_operation.argtypes = [ptr]
    lib.glptx_plan_operation.restype = ct.c_char_p
    lib.glptx_bucket_m.argtypes = [ptr]
    lib.glptx_id.argtypes = [ptr]
    lib.glptx_id.restype = ct.c_char_p
    lib.glptx_load.argtypes = [ct.c_char_p, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ptr)]
    lib.glptx_load_packer.argtypes = [ct.c_char_p, ct.c_int, ct.c_int, ct.POINTER(ptr)]
    lib.glptx_open.argtypes = [ct.c_char_p, ct.POINTER(ptr)]
    lib.glptx_open_tuned.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_char_p, ct.POINTER(ptr)]
    lib.glptx_open_ordered.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_char_p, ct.c_int, ct.POINTER(ptr)]
    lib.glptx_open_for_tuning.argtypes = lib.glptx_open_tuned.argtypes
    lib.glptx_set_autotune.argtypes = [ptr, ct.c_char_p]
    lib.glptx_set_allocator.argtypes = [ptr, type(_allocate_eviction), type(_release_eviction)]
    lib.glptx_tuning_results.argtypes = [ptr, ptr]
    lib.glptx_tuning_results.restype = ct.c_char_p
    lib.glptx_resolve.argtypes = [ptr, ct.c_int, ct.c_int, ct.c_int]
    lib.glptx_resolve.restype = ptr
    lib.glptx_acquire.argtypes = lib.glptx_resolve.argtypes
    lib.glptx_acquire.restype = ptr
    lib.glptx_acquire_cached.argtypes = lib.glptx_resolve.argtypes
    lib.glptx_acquire_cached.restype = ptr
    lib.glptx_dispatch_layout.argtypes = [ptr]
    lib.glptx_dispatch_layout.restype = ct.c_char_p
    lib.glptx_layout.argtypes = [ptr]
    lib.glptx_layout.restype = ct.c_char_p
    lib.glptx_requires_pack.argtypes = [ptr]
    lib.glptx_pack_weights.argtypes = [ptr, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64, ptr]
    lib.glptx_bind_prepared.argtypes = [ptr, ct.POINTER(_Buffers), ct.POINTER(ptr)]
    lib.glptx_gemm_prepared.argtypes = [ptr, ct.POINTER(_Buffers), ptr]
    lib.glptx_workspace_bytes.argtypes = [ptr]
    lib.glptx_workspace_bytes.restype = ct.c_size_t
    workspace = [ct.c_uint64, ct.c_size_t]
    lib.glptx_gemm_workspace.argtypes = [ptr, ct.POINTER(_Buffers), *workspace, ptr]
    lib.glptx_dense_scratch_bytes.argtypes = [ptr]
    lib.glptx_dense_scratch_bytes.restype = ct.c_size_t
    lib.glptx_dense_forward.argtypes = [ptr, ptr, ct.c_int, ct.c_int, *([ct.c_uint64]*8), ct.c_size_t, ptr]
    lib.glptx_bind_workspace.argtypes = [ptr, ct.POINTER(_Buffers), *workspace, ct.POINTER(ptr)]
    lib.glptx_launch_weights_workspace.argtypes = [ptr, *([ct.c_uint64]*4), *workspace, ptr]
    lib.glptx_launch.argtypes = [ptr, ptr]
    lib.glptx_bind_weights.argtypes = [ptr, ct.c_uint64, ct.c_uint64, ct.POINTER(ptr)]
    lib.glptx_launch_weights.argtypes = [ptr, ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64, ptr]
    lib.glptx_unbind_weights.argtypes = [ptr]
    lib.glptx_unbind_weights.restype = None
    for release in (lib.glptx_close, lib.glptx_release, lib.glptx_unbind):
        release.argtypes = [ptr]
        release.restype = None
    return lib


@lru_cache(maxsize=None)
def _architecture(ordinal):
    torch.cuda.init()
    lib = _driver()
    target = lib.glptx_architecture(os.fsencode(KERNELS), ordinal)
    if target is None:
        err = lib.glptx_error()
        raise RuntimeError(err.decode() if err else "glptx_architecture failed")
    return target.decode()


def _cuda_device(device):
    device = torch.device("cuda" if device is None else device)
    if device.type != "cuda":
        raise ValueError("The PTX backend requires CUDA")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


@lru_cache(maxsize=None)
def _bundle_path(sm, bundle):
    if not sm.startswith("sm_") or Path(sm).name != sm:
        raise ValueError(f"Invalid PTX architecture name: {sm!r}")
    if not bundle or bundle == ".." or Path(bundle).name != bundle:
        raise ValueError(f"Invalid PTX bundle name: {bundle!r}")
    path = KERNELS / sm / bundle / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"No PTX manifest for {bundle!r} on {sm}: {path}")
    return path


def manifest_path(bundle: str, *, device=None, sm=None) -> Path:
    """Resolve a bundled operation on a CUDA device, or pass sm for offline use."""
    if sm is None:
        sm = _architecture(_cuda_device(device).index)
    elif device is not None:
        raise ValueError("Specify either device or sm, not both")
    return _bundle_path(sm, bundle)


def configure(manifest=None, *, device=None):
    """Resolve an explicit override or this CUDA device's NVFP4 bundle."""
    if manifest is None:
        manifest = os.environ.get("GEMLITE_PTX_MANIFEST")
    if manifest is None:
        return str(manifest_path(NVFP4.bundle, device=device))
    if not manifest:
        raise ValueError("Expected a nonempty PTX manifest path")
    path = Path(manifest).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Expected a PTX manifest file, got {path}")
    _driver()
    return str(path)


def configure_sources(manifest=None):
    """Keep bundle names device-independent until each worker selects its CUDA device."""
    _driver()
    # vLLM can register plugins before forking. Do not create a CUDA context
    # in the parent. Check the current device immediately when already active.
    if torch.cuda.is_initialized():
        _architecture(torch.cuda.current_device())
    sources = {}
    for rule in FORMATS.values():
        if rule.key in sources:
            raise ValueError(f"Duplicate PTX operation {rule.key}")
        sources[rule.key] = rule.bundle
    if manifest is not None or "GEMLITE_PTX_MANIFEST" in os.environ:
        path = configure(manifest)
        with open(path) as f:
            if path.endswith(".ptx"):
                header = json.loads(f.readline().removeprefix("// gemlite_ptx "))
                abi = header["launch"].get("abi")
            else:
                doc = json.load(f)
                op = doc.get("default_operation", "dense_nvfp4_bf16")
                abi = doc.get("operations", {}).get(op, {}).get("abi")
        # Legacy NVFP4 exports predate explicit ABI names.
        if abi is None:
            abi = NVFP4.abi
        if abi not in FORMATS:
            raise ValueError(f"Unsupported PTX ABI {abi!r}")
        sources[FORMATS[abi].key] = path
    return sources


def _check_launch(status):
    if status:
        detail = _driver().glptx_error().decode() if status == 999 else ""
        raise RuntimeError(detail or f"PTX launch failed with CUDA driver error {status}")


def _storage(scratch):
    return (scratch.data_ptr(), scratch.numel()) if scratch is not None else (0, 0)


class BoundGemm:
    """Retains the argument storage and tensors. Do not resize them while bound."""

    def __init__(self, plan, tensors):
        self._plan = plan
        a, b, sa, sb, alpha, out = tensors
        # Preserve direct binding from native input views. Layer-owned
        # W64 tensors are already tiled and pass through without conversion.
        if plan.requires_pack and b.ndim == 2:
            b, sb = prepare_weights(plan, b, sb)
        self._tensors = (a, b, sa, sb, alpha, out)
        buffers = plan.buffers(self._tensors)
        self.output = tensors[-1]
        self._call = ct.c_void_p()
        self._scratch = plan._workspace()
        with torch.cuda.device(plan.device):
            if plan.lib.glptx_bind_workspace(plan.handle, ct.byref(buffers), *_storage(self._scratch),
                                            ct.byref(self._call)):
                raise RuntimeError(plan.lib.glptx_error().decode())
        weakref.finalize(self, plan.lib.glptx_unbind, self._call)

    def __call__(self):
        with torch.cuda.device(self.output.device):
            stream = torch.cuda.current_stream()
            _check_launch(self._plan.lib.glptx_launch(self._call, stream.cuda_stream))
        return self.output


class BoundWeights:
    """Keep one layer's prepared storage fixed while A, scales, alpha and C vary."""

    def __init__(self, plan, b, sb):
        self.plan, self.b, self.sb = plan, b, sb
        if b.device != plan.device or sb.device != plan.device:
            raise ValueError("Weights must be on the plan's CUDA device")
        plan.packer.validate(b, sb, plan.n, plan.k)
        self.pointers = (b.data_ptr(), sb.data_ptr())
        self.handle = ct.c_void_p()
        with torch.cuda.device(plan.device):
            if plan.lib.glptx_bind_weights(plan.handle, *self.pointers, ct.byref(self.handle)):
                raise RuntimeError(plan.lib.glptx_error().decode())
        weakref.finalize(self, plan.lib.glptx_unbind_weights, self.handle)

    def __call__(self, a, sa, alpha=None):
        plan = self.plan
        out = torch.empty((plan.m, plan.n), device=plan.device, dtype=plan.output_dtype)
        buffers = plan.buffers((a, self.b, sa, self.sb, alpha, out))
        if (buffers.b, buffers.sb) != self.pointers:
            raise RuntimeError("Weight storage changed, bind the weights again")
        with torch.cuda.device(plan.device):
            stream = torch.cuda.current_stream()
            scratch = plan._workspace()
            _check_launch(plan.lib.glptx_launch_weights_workspace(
                self.handle, buffers.a, buffers.sa, buffers.alpha, buffers.c,
                *_storage(scratch), stream.cuda_stream))
        return out


class _Dispatch:
    """Own the native manifest snapshot, loaded modules and bucket choices."""

    def __init__(self, path, device, *, retune=False, ordered=False):
        self.quant = None
        self.quant_lock = Lock()
        mode = _autotune or "none"
        lib = _driver()
        self.handle = ct.c_void_p()
        if ordered:
            status = lib.glptx_open_ordered(os.fsencode(path), None, mode.encode(), retune, ct.byref(self.handle))
        else:
            open_dispatch = lib.glptx_open_for_tuning if retune else lib.glptx_open_tuned
            status = open_dispatch(os.fsencode(path), None, mode.encode(), ct.byref(self.handle))
        if status:
            raise RuntimeError(lib.glptx_error().decode())
        weakref.finalize(self, lib.glptx_close, self.handle)
        if lib.glptx_set_allocator(self.handle, _allocate_eviction, _release_eviction):
            raise RuntimeError(lib.glptx_error().decode())
        self.weight_layout = lib.glptx_dispatch_layout(self.handle).decode()
        self.has_quantizer = bool(lib.glptx_has_quantizer(self.handle))
        self.can_fuse_alpha = bool(lib.glptx_can_fuse_alpha(self.handle))
        if not retune:
            with _PLAN_CACHE_LOCK:
                # Opening a dispatch can overlap a policy change.
                if mode != (_autotune or "none"):
                    self.set_autotune(_autotune or "none")
                _dispatches.add(self)

    def quant_handle(self):
        if self.quant is None:
            with self.quant_lock:
                if self.quant is None:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("Warm up the PTX quantizer before CUDA graph capture")
                    lib = _driver()
                    handle = ct.c_void_p()
                    if lib.glptx_load_quantizer(self.handle, ct.byref(handle)):
                        raise RuntimeError(lib.glptx_error().decode())
                    weakref.finalize(self, lib.glptx_release_quantizer, handle)
                    self.quant = handle
        return self.quant

    def set_autotune(self, mode):
        if _driver().glptx_set_autotune(self.handle, mode.encode()):
            raise RuntimeError(_driver().glptx_error().decode())


_open_dispatch = lru_cache(maxsize=None)(_Dispatch)


def _cached_dispatch(source, device, *, ordered=False):
    sm = _architecture(device.index)
    # Explicit paths are absolute. Normalize before caching so direct and
    # layer calls share the same native dispatch and measured winners.
    path = source if os.path.isabs(source) else str(_bundle_path(sm, source))
    return _open_dispatch(path, device, ordered=ordered)


_ACTIVATION = {name: i for i, name in enumerate((
    "none", "silu", "gelu", "gelu_tanh", "relu2", "silu_and_mul", "gelu_and_mul", "gelu_tanh_and_mul"
))}


def _check_output_storage(out, *inputs):
    storage = out.untyped_storage().data_ptr()
    if any(t is not None and t.untyped_storage().data_ptr() == storage for t in inputs):
        raise ValueError("PTX output must have separate storage")


class Plan:
    def __init__(self, path, m, n, k, device, *, retune=False, ordered=GEMM_ORDERED_K):
        self.lib = _driver()
        self.m, self.n, self.k, self.device = m, n, k, device
        with torch.cuda.device(device):
            capturing = torch.cuda.is_current_stream_capturing()
            if capturing and retune:
                raise RuntimeError("Retune PTX kernels outside CUDA graph capture")
            if not capturing:
                # Materialize a current context even when load() precedes tensor allocation.
                torch.empty(1, device=device)
            self._dispatch = (_Dispatch(path, device, retune=True, ordered=ordered) if retune
                              else _cached_dispatch(path, device, ordered=ordered))
            self.can_fuse_alpha = self._dispatch.can_fuse_alpha
            rows = 0 if m is None else m
            # After LRU eviction, capture can rebuild a plan from an already
            # resident winner. The cached-only call never JITs or tunes.
            acquire = self.lib.glptx_acquire_cached if capturing else self.lib.glptx_acquire
            self.handle = acquire(self._dispatch.handle, rows, n, k)
            if not self.handle:
                raise RuntimeError(self.lib.glptx_error().decode())
            weakref.finalize(self, self.lib.glptx_release, self.handle)
        self.bucket_m = self.lib.glptx_bucket_m(self.handle)
        self.operation = self.lib.glptx_plan_operation(self.handle).decode()
        fmt = self.lib.glptx_plan_format(self.handle).contents
        self.abi = fmt.abi.decode()
        self.weight_metadata = [fmt.weight_bits, fmt.group_size]
        self.weight_elements_per_byte = 8 // fmt.weight_bits
        self.activation_elements_per_byte = 8 // fmt.activation_bits
        self.packed_k = k // self.activation_elements_per_byte
        self.scale_row_multiple = fmt.scale_row_multiple
        self.has_alpha = bool(fmt.has_alpha)
        self.scale_dtype = _DTYPES[fmt.scale_dtype]
        self.output_dtype = _DTYPES[fmt.output_dtype]
        self.requires_pack = bool(self.lib.glptx_requires_pack(self.handle))
        self.layout = self.lib.glptx_layout(self.handle).decode()
        self.packer = PACKERS[self.layout]
        if self.packer.rule.abi != self.abi or self.packer.k_alignment != fmt.k_alignment:
            raise ValueError(f"PTX packing contract mismatch for {self.layout}")
        self.scale_k = self.packer.rule.scale_columns(k)
        self.a_dtype = self.packer.activation_dtype

    @property
    def kernel_id(self):
        """An uncached measured plan has no winner until its first GEMM."""
        return self.lib.glptx_id(self.handle).decode() or None

    @property
    def workspace_bytes(self):
        """Maximum candidate workspace until selection, then only the winning route."""
        return self.lib.glptx_workspace_bytes(self.handle) if self.packer.uses_workspace else 0

    def _workspace(self):
        size = self.workspace_bytes
        if size:
            return torch.empty(size, dtype=torch.uint8, device=self.device)
        return None

    def _scale_shape(self, scales=None):
        rows = (self.m + self.scale_row_multiple - 1) // self.scale_row_multiple * self.scale_row_multiple
        return self.packer.scale_shape(self, rows, scales)

    def _validate_buffers(self, tensors):
        a, b, sa, sb, alpha, out = tensors
        m, n, k = self.m, self.n, self.k
        for t in tensors:
            if t is not None and t.device != self.device:
                raise ValueError("All PTX operands must be on the plan's CUDA device")
        scale_shape = self._scale_shape(sa)
        self.packer.validate(b, sb, n, k)
        for name, t, dtype, shape, stride in (
            ("A", a, self.a_dtype, (m, self.packed_k), (self.packed_k, 1)),
            ("A scales", sa, self.scale_dtype, scale_shape, (scale_shape[1], 1)),
            ("output", out, self.output_dtype, (m, n), (n, 1)),
        ):
            if t.dtype != dtype or t.shape != shape or t.stride() != stride:
                raise ValueError(
                    f"Invalid PTX {name} layout, expected {dtype} {shape} with strides {stride}"
                )
        if self.has_alpha and (alpha is None or alpha.dtype != torch.float32 or alpha.numel() != 1):
            raise ValueError("PTX alpha must be a single FP32 scale")
        if not self.has_alpha and alpha is not None:
            raise ValueError(f"{self.operation} does not use alpha")

    def buffers(self, tensors):
        self._validate_buffers(tensors)
        return _Buffers(*(t.data_ptr() if t is not None else 0 for t in tensors))

    def tuning_results(self):
        """Return measured misses for this dispatch. Exact hits do not create timing records."""
        d = self._dispatch
        result = self.lib.glptx_tuning_results(d.handle, d.quant)
        if result is None:
            raise RuntimeError(self.lib.glptx_error().decode())
        return json.loads(result)

    def _quantize(self, x, meta, activation, weight=None):
        """Allocate activation outputs in the frontend and submit through the CUDA driver ABI."""
        if not self._dispatch.has_quantizer:
            raise RuntimeError("No compatible PTX activation quantizer in this manifest")
        if activation not in _ACTIVATION:
            raise ValueError(f"Unsupported activation {activation!r}")
        if (x.device != self.device
                or x.ndim < 1 or not x.is_contiguous() or not self.m or not 0 < x.shape[-1] <= 2**31-1
                or x.numel() != self.m*x.shape[-1]):
            raise ValueError("Invalid PTX activation input")
        self.packer.check_input(self, x, meta, activation, weight)
        for tensor in (meta, weight):
            if tensor is not None and (tensor.device != self.device or tensor.dtype != torch.float32 or tensor.numel() != 1):
                raise ValueError("Expected an FP32 multiplier on the activation device")
        with torch.cuda.device(self.device):
            handle = self._dispatch.quant_handle()
            stride = x.shape[-1]
            mode = _ACTIVATION[activation] + 8 * (x.dtype == torch.float16)
            out = x.new_empty((self.m, self.packed_k), dtype=self.a_dtype)
            scales = x.new_empty(self._scale_shape(), dtype=self.scale_dtype)
            scratch = 0
            if self.has_alpha and meta is None:
                mode |= 16  # GLPTX_DYNAMIC_SCALE
                fused = self.lib.glptx_quantize_can_fuse(
                    handle, self.m, stride, self.k, mode, x.data_ptr(), out.data_ptr())
                meta = x.new_empty((1 if fused else 2,), dtype=torch.float32)
                if not fused:
                    meta = meta[:1]
                    scratch = meta.data_ptr() + meta.element_size()
            stream = torch.cuda.current_stream()
            _check_launch(self.lib.glptx_quantize_for_gemm(
                handle, self.m, stride, self.k, mode, x.data_ptr(), out.data_ptr(), scales.data_ptr(),
                meta.data_ptr() if meta is not None else 0, scratch, weight.data_ptr() if weight is not None else 0, stream.cuda_stream))
            return out, scales, meta


    def quantize(self, x, meta_scale=None, pre_activation="none"):
        return self._quantize(x, meta_scale, pre_activation)

    def quantize_for_gemm(self, x, weight_multiplier, pre_activation="none"):
        """Return packed A, scales and the final GEMM alpha for dynamic NVFP4."""
        if not self.can_fuse_alpha:
            raise RuntimeError("The activation profile does not support fused GEMM alpha")
        return self._quantize(x, None, pre_activation, weight_multiplier)

    def bind_weights(self, b, sb):
        """Bind the final packed weights once. The returned callable takes A, A scales and alpha."""
        return BoundWeights(self, b, sb)

    def bind(self, a, b, sa, sb, alpha=None):
        """Bind layer-owned tiles directly, or convert native input views once at bind time."""
        out = torch.empty((self.m, self.n), device=self.device, dtype=self.output_dtype)
        return BoundGemm(self, (a, b, sa, sb, alpha, out))

    def __call__(self, a, b, sa, sb, alpha=None, *, out=None):
        """Launch with weights already in the layout selected by this plan."""
        if out is None:
            out = torch.empty((self.m, self.n), device=self.device, dtype=self.output_dtype)
        else:
            _check_output_storage(out, a, b, sa, sb, alpha)
        buffers = self.buffers((a, b, sa, sb, alpha, out))
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream()
            scratch = self._workspace()
            if scratch is None:
                _check_launch(self.lib.glptx_gemm_prepared(self.handle, ct.byref(buffers), stream.cuda_stream))
            else:
                _check_launch(self.lib.glptx_gemm_workspace(
                    self.handle, ct.byref(buffers), *_storage(scratch), stream.cuda_stream))
        return out


# Eviction drops only the cache reference. Live Python handles and bindings
# keep their plans. Dispatches retain modules for CUDA graph replay.
_cached_plan = lru_cache(maxsize=512)(Plan)
set_autotune(os.getenv("GEMLITE_PTX_AUTOTUNE", "fast"))


def _load_packer(path, n, k, device):
    if any(not 0 < dim < 2**31 for dim in (n, k)):
        raise ValueError("Expected positive int32 dimensions")
    return _cached_plan(path, None, n, k, device, ordered=False)


def load(path, m, n, k, *, device=None, retune=False, ordered=GEMM_ORDERED_K):
    """Load a trusted manifest or PTX. Pass None for the configured manifest.

    retune=True creates an isolated, exact-M dispatch for offline measurement.
    Both dense and activation calls bypass saved and in-process choices.
    ordered defaults to GEMLITE_GEMM_ORDERED_K (off). Pass True to require
    the ordered_k profile of a dense manifest, or False for all compatible kernels.
    """
    device = _cuda_device(device)
    if any(not 0 < dim < 2**31 for dim in (m, n, k)):
        raise ValueError("Expected positive int32 dimensions")
    if path is None:
        path = configure(device=device)
    if retune:
        return Plan(os.path.abspath(path), m, n, k, device, retune=True, ordered=ordered)
    return _cached_plan(os.path.abspath(path), m, n, k, device, ordered=ordered)


def _row_chunk(n, k):
    """Largest power of two that keeps input and output offsets in signed int32."""
    limit = (2**31 - 1) // max(n, k)
    return 1 << (limit.bit_length() - 1)


def _large_linear(path, x, weights, bias, n, k, *, ordered=False, scales=None, alpha=None, out=None):
    """Split rows for int32 indexing, retaining existing quantization when supplied."""
    chunk = _row_chunk(n, k)
    flat = x.view(-1, x.shape[-1])
    expected_nd = (*x.shape[:-1], n)
    if out is None:
        flat_out = x.new_empty((flat.size(0), n), dtype=torch.bfloat16)
    else:
        if out.shape not in (expected_nd, (flat.size(0), n)):
            raise ValueError("Invalid PTX output shape for chunked GEMM")
        if out.dtype != torch.bfloat16 or out.device != x.device or not out.is_contiguous():
            raise ValueError("Invalid PTX output buffer for chunked GEMM")
        flat_out = out.view(flat.size(0), n)
    b, sb = weights
    for start in range(0, flat.size(0), chunk):
        part = flat[start:start+chunk]
        plan = _cached_plan(path, part.size(0), n, k, x.device, ordered=ordered)
        if scales is None:
            a, sa, _ = plan.quantize(part)
        else:
            a = part
            if plan.packer.rule in (MXFP4, MXFP8):
                # The second axis stores lane-ordered panels of activation scales.
                if chunk % plan.scale_row_multiple:
                    raise ValueError("PTX row chunk cannot hold a complete MX scale panel")
                offset = start * plan.activation_elements_per_byte
                sa = scales[:, offset:offset + plan._scale_shape()[1]].contiguous()
            else:
                sa = scales[start:start + len(part)].contiguous()
                sa = sa.view(plan._scale_shape(sa))
        plan(a, b, sa, sb, alpha, out=flat_out[start:start+chunk])
    if bias is not None:
        flat_out.add_(bias)
    return flat_out.view(*x.shape[:-1], n)
