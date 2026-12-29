# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""Route pre-quantized checkpoints through gemlite by subclassing vLLM's
QuantizationConfigs and overriding get_quant_method. Also the env-driven
entry point (`patch_vllm`) and the vLLM plugin hook (`register`).

Subclasses are module-scoped so they pickle into worker subprocesses."""

from __future__ import annotations

import logging
import os
from typing import Iterable, Optional

from vllm.model_executor.layers.linear import LinearBase
try:
    from vllm.model_executor.layers.quantization.awq import (
        AWQConfig, AWQLinearMethod,
    )
    from vllm.model_executor.layers.quantization.awq_marlin import AWQMarlinConfig
    _AUTO_AWQ = False
    _AWQ_LINEAR_METHODS = (AWQLinearMethod,)
except ModuleNotFoundError:
    from vllm.model_executor.layers.quantization.auto_awq import (
        AutoAWQConfig as AWQConfig, AutoAWQMarlinLinearMethod,
        AutoAWQLinearMethod as AWQLinearMethod,
    )
    AWQMarlinConfig = AWQConfig
    _AUTO_AWQ = True
    _AWQ_LINEAR_METHODS = (AWQLinearMethod, AutoAWQMarlinLinearMethod)
from vllm.model_executor.layers.quantization.compressed_tensors import schemes as ct_schemes
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW8A8Fp8, CompressedTensorsW8A8Int8,
    CompressedTensorsW8A16Fp8,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
try:
    from vllm.model_executor.layers.quantization.gguf import (
        GGUFConfig, GGUFLinearMethod,
    )
    _HAS_GGUF = True
except ModuleNotFoundError:
    from vllm.model_executor.layers.linear import LinearMethodBase
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
    GGUFConfig = QuantizationConfig
    GGUFLinearMethod = LinearMethodBase
    _HAS_GGUF = False
try:
    from vllm.model_executor.layers.quantization.gptq import (
        GPTQConfig, GPTQLinearMethod,
    )
    from vllm.model_executor.layers.quantization.gptq_marlin import GPTQMarlinConfig
    _AUTO_GPTQ = False
except ModuleNotFoundError:
    from vllm.model_executor.layers.quantization.auto_gptq import (
        AutoGPTQConfig as GPTQConfig,
        AutoGPTQLinearMethod as GPTQLinearMethod,
    )
    GPTQMarlinConfig = GPTQConfig
    _AUTO_GPTQ = True
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
try:
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4LinearMethod
except ImportError:
    # vLLM >= 0.30 merged the format-specific ModelOpt linear methods.
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptLinearMethod as ModelOptNvFp4LinearMethod,
    )

try:
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptMxFp8Config, ModelOptLinearMethod,
    )
except ImportError:
    ModelOptMxFp8Config = None

from gemlite import get_backend
from gemlite.triton_kernels.config import BLOCK_QUANT_SIZE

import torch

from .common import is_layer_skipped, load_cache
from .schemes import (
    GemliteAwqLinearMethod, GemliteCTW4A4Fp4, GemliteCTW4A4Mxfp4,
    GemliteCTW4A8Mxfp4, GemliteCTW4A16Fp4, GemliteCTW4A16Mxfp4, GemliteCTW8A8Fp8,
    GemliteCTW8A16Fp8, GemliteCTW8A8Mxfp8,
    GemliteCTW8A8Int8, GemliteCTWNA16Int,
    GemliteFp8BlockLinearMethod, GemliteFp8PerTensorLinearMethod,
    GemliteA16W4GroupLinearMethod, GemliteGGUFLinearMethod,
    GemliteNvFp4LinearMethod, GemliteMxFp8LinearMethod,
)


logger = logging.getLogger(__name__)


_VLLM_ENV_DEFAULTS = {
    "GEMLITE_BACKEND": "triton",
    "GEMLITE_PTX_MANIFEST": "",
    "VLLM_GEMLITE_ENABLE": "0",
    "VLLM_GEMLITE_FUSE_ACT_QUANT": "1",
    "VLLM_GEMLITE_USE_VLLM_QUANT": "0",
    "GEMLITE_GEMM_ORDERED_K": "0",
    "VLLM_GEMLITE_FUSE_RMSNORM_QUANT": "1",
    "VLLM_GEMLITE_ATTENTION": "1",
    "VLLM_GEMLITE_ENABLE_LIST": "",
    "VLLM_GEMLITE_ONTHEFLY_QUANT": "",
    "VLLM_GEMLITE_SKIP_MODULES": "lm_head,visual,vision",
}


def _register_vllm_env_vars() -> None:
    """Teach recent vLLM releases about GemLite's plugin environment.

    Besides suppressing unknown-variable warnings, this includes the GemLite
    settings in vLLM's torch.compile cache key.  Without that, graphs created
    with different GemLite modes can be incorrectly reused across launches.
    """
    try:
        import vllm.envs as vllm_envs
    except ImportError:
        return

    registry = getattr(vllm_envs, "environment_variables", None)
    if not isinstance(registry, dict):
        return

    # The default enable list is implicit. Adding a scheme changes the graph
    # even when all user-facing environment variables stay the same.
    registry.setdefault("VLLM_GEMLITE_SUPPORTED_SCHEMES", lambda: sorted(SUPPORTED))

    for name, default in _VLLM_ENV_DEFAULTS.items():
        registry.setdefault(
            name,
            lambda name=name, default=default: os.getenv(name, default),
        )


_register_vllm_env_vars()


SUPPORTED = {
    "A8W8_FP8_DYNAMIC",     # FP8 dynamic (block + per-tensor/channel)
    "A16W8_FP8",            # FP8 weight-only per-channel
    "A16W8_INT8",           # INT8 weight-only
    "A8W8_INT8_DYNAMIC",    # INT8 dynamic
    "A8W8_MXFP_DYNAMIC",    # MXFP8 dynamic (compressed-tensors and PTX ModelOpt)
    "A4W4_NVFP_DYNAMIC",    # NVFP4 (ModelOpt + compressed-tensors)
    "A8W4_MXFP_DYNAMIC",    # MXFP4 weights + dynamic MXFP8 activations
    "A4W4_MXFP_DYNAMIC",    # MXFP4 dynamic
    "A16W4_MXFP",           # MXFP4 weight-only
    "A16W2_HQQ_INT",        # GGUF Q2_K int2 weight-only
    "A16W4_HQQ_INT",        # HQQ/GPTQ/AWQ int4 weight-only
    "A16W8_HQQ_INT",        # HQQ/GPTQ/AWQ int8 weight-only
}

_ALIASES = {"A16W4_INT": "A16W4_HQQ_INT", "A16W8_INT": "A16W8_HQQ_INT"}
_HQQ_TOGGLE = {4: "A16W4_HQQ_INT", 8: "A16W8_HQQ_INT"}
_PATCHED = False
_ENABLED: set[str] = set()
_SKIP_MODULES: list[str] = []
_OVERRIDES: dict[str, type] = {}
_REGISTRY_ORIGINALS: dict[str, type] = {}


def _layer_skipped(prefix: str) -> bool:
    return is_layer_skipped(prefix, _SKIP_MODULES)


def _ptx_incompatibility_reason(layer, k_align: int) -> str | None:
    if get_backend() != "ptx":
        return None
    dtype = getattr(layer, "params_dtype", None)
    if dtype is not None and dtype != torch.bfloat16:
        return f"params_dtype={dtype} (requires bfloat16)"
    n = getattr(layer, "output_size_per_partition", None)
    if n is None:
        n = getattr(layer, "output_size", None)
    k = getattr(layer, "input_size_per_partition", None)
    if k is None:
        k = getattr(layer, "input_size", None)
    if not (isinstance(n, int) and isinstance(k, int) and n > 0 and k > 0):
        return f"unknown layer shape (N={n}, K={k})"
    if n % 64 != 0:
        return f"output_size N={n} not divisible by 64"
    packed_k = ((k + k_align - 1) // k_align) * k_align
    if n * packed_k >= (1 << 31):
        return f"N*packed_K={n}*{packed_k} exceeds int32 indexing"
    return None


def _ptx_compatible(layer, k_align: int, prefix: str = "") -> bool:
    reason = _ptx_incompatibility_reason(layer, k_align)
    if reason is not None:
        logger.warning(
            "GemLite PTX GEMM skipped at %s (falling back to stock): %s",
            prefix or "<unnamed>",
            reason,
        )
        return False
    return True


# ---------------------------------------------------------------------------
# FP8
# ---------------------------------------------------------------------------

class GemliteFp8Config(Fp8Config):
    @classmethod
    def get_name(cls):
        return "fp8"

    def _block_ok(self) -> bool:
        if self.weight_block_size is None:
            return False
        bn, bk = self.weight_block_size
        return bn == BLOCK_QUANT_SIZE and bk == BLOCK_QUANT_SIZE

    def get_quant_method(self, layer, prefix):
        method = super().get_quant_method(layer, prefix)
        if _layer_skipped(prefix) or not (isinstance(method, Fp8LinearMethod)
                and self.is_checkpoint_fp8_serialized):
            return method
        if self.weight_block_size is not None and not self._block_ok() and "A8W8_FP8_DYNAMIC" in _ENABLED:
            logger.warning("GemLite FP8 block GEMM skipped at %s (falling back to stock): "
                           "unsupported weight_block_size=%s (requires [%d, %d])",
                           prefix, self.weight_block_size, BLOCK_QUANT_SIZE, BLOCK_QUANT_SIZE)
        if self._block_ok() and "A8W8_FP8_DYNAMIC" in _ENABLED and _ptx_compatible(layer, 128, prefix):
            return GemliteFp8BlockLinearMethod(self)
        if (self.weight_block_size is None
                and self.activation_scheme == "dynamic"):
            if "A8W8_FP8_DYNAMIC" in _ENABLED and _ptx_compatible(layer, 32, prefix):
                return GemliteFp8PerTensorLinearMethod(self)
            if "A16W8_FP8" in _ENABLED and get_backend() != "ptx":
                return GemliteFp8PerTensorLinearMethod(self, weight_only=True)
        return method


# ---------------------------------------------------------------------------
# NVFP4 (ModelOpt) + compressed-tensors
# ---------------------------------------------------------------------------

class GemliteModelOptNvFp4Config(ModelOptNvFp4Config):
    @classmethod
    def get_name(cls):
        return "modelopt_fp4"

    def get_quant_method(self, layer, prefix):
        method = super().get_quant_method(layer, prefix)
        # Legacy configs only support NVFP4 and lack quant_method.
        # Newer configs also handle W4A16; this wrapper expects W4A4.
        if (not _layer_skipped(prefix)
                and isinstance(method, ModelOptNvFp4LinearMethod)
                and (not hasattr(self, "quant_method")
                     or self.quant_method == "NVFP4")
                and "A4W4_NVFP_DYNAMIC" in _ENABLED
                and _ptx_compatible(layer, 256, prefix)):
            return GemliteNvFp4LinearMethod(self, method)
        return method


if ModelOptMxFp8Config is not None:
    class GemliteModelOptMxFp8Config(ModelOptMxFp8Config):
        def get_quant_method(self, layer, prefix):
            method = super().get_quant_method(layer, prefix)
            if (not _layer_skipped(prefix)
                    and "A8W8_MXFP_DYNAMIC" in _ENABLED and self.quant_method == "MXFP8"
                    and isinstance(method, ModelOptLinearMethod)
                    and _ptx_compatible(layer, 64, prefix)):
                return GemliteMxFp8LinearMethod(self, method)
            return method


class GemliteCompressedTensorsConfig(CompressedTensorsConfig):
    @classmethod
    def get_name(cls):
        return "compressed-tensors"

    def get_quant_method(self, layer, prefix):
        if _layer_skipped(prefix):
            return CompressedTensorsConfig.get_quant_method(self, layer, prefix)
        method = super().get_quant_method(layer, prefix)
        scheme = getattr(layer, "scheme", None)
        if get_backend() == "ptx" and scheme is not None:
            k_align = None
            if isinstance(scheme, (GemliteCTW4A4Fp4, GemliteCTW4A4Mxfp4)):
                k_align = 256
            elif GemliteCTW8A8Mxfp8 is not None and isinstance(scheme, GemliteCTW8A8Mxfp8):
                k_align = 64
            elif isinstance(scheme, GemliteCTW8A8Fp8):
                k_align = 128 if scheme.weight_block_size is not None else 32
            if k_align is not None and not _ptx_compatible(layer, k_align, prefix):
                return CompressedTensorsConfig.get_quant_method(self, layer, prefix)
        return method

    def _get_scheme_from_parts(self, weight_quant, input_quant,
                               output_quant=None, format=None, layer_name=None):
        if ("A8W8_MXFP_DYNAMIC" in _ENABLED
                and GemliteCTW8A8Mxfp8 is not None
                and hasattr(self, "_is_mxfp8")
                and self._is_mxfp8(weight_quant)
                and input_quant is not None and input_quant.dynamic
                and self._is_mxfp8(input_quant)):
            return GemliteCTW8A8Mxfp8()
        if input_quant is None:
            nvfp4 = self._is_nvfp4_format(weight_quant)
            mxfp4 = self._is_mxfp4(weight_quant)
            if get_backend() == "ptx" and (nvfp4 or mxfp4):
                # The unified vLLM MXFP4 loader defaults to dynamic FP4 on CUDA.
                # Request its weight-only path explicitly to preserve 16-bit inputs.
                if mxfp4 and not hasattr(ct_schemes, "CompressedTensorsW4A16Mxfp4"):
                    return ct_schemes.CompressedTensorsW4A4Mxfp4(activation_quant_key=None)
                return super()._get_scheme_from_parts(
                    weight_quant, input_quant, output_quant=output_quant,
                    format=format, layer_name=layer_name,
                )
            if nvfp4 and _ENABLED & {"A16W4_MXFP", "A4W4_NVFP_DYNAMIC"}:
                return GemliteCTW4A16Fp4()
            if mxfp4 and "A16W4_MXFP" in _ENABLED:
                return GemliteCTW4A16Mxfp4()
        is_mxfp4_w4a8 = (
            hasattr(self, "_is_mxfp4_w4a8_fp8")
            and self._is_mxfp4_w4a8_fp8(weight_quant, input_quant)
        ) or (
            self._is_mxfp4(weight_quant)
            and input_quant is not None
            and getattr(input_quant, "num_bits", None) == 8
            and str(getattr(input_quant, "type", "")).lower().endswith("float")
        )
        if is_mxfp4_w4a8:
            # Enabling PTX A4W4 must preserve the activation precision of W4A8 checkpoints.
            if get_backend() == "ptx":
                return super()._get_scheme_from_parts(
                    weight_quant, input_quant, output_quant=output_quant,
                    format=format, layer_name=layer_name,
                )
            if "A8W4_MXFP_DYNAMIC" in _ENABLED:
                return GemliteCTW4A8Mxfp4()
            if "A4W4_MXFP_DYNAMIC" in _ENABLED:
                return GemliteCTW4A4Mxfp4()
            if "A16W4_MXFP" in _ENABLED:
                return GemliteCTW4A16Mxfp4()
        if input_quant is not None and self._is_mxfp4(weight_quant):
            if "A4W4_MXFP_DYNAMIC" in _ENABLED:
                return GemliteCTW4A4Mxfp4()
            if "A16W4_MXFP" in _ENABLED:
                return GemliteCTW4A16Mxfp4()

        # compressed_tensors moved this helper between versions; vLLM also
        # re-exports it from its CT utils module. Try all known locations so
        # we never silently fall back to act_fmt=False (which hid NVFP4 W4A4
        # routing in earlier revisions).
        is_act = None
        for _modname, _attr in (
            ("compressed_tensors.quantization", "is_activation_quantization_format"),
            ("compressed_tensors.compressors.format", "is_activation_quantization_format"),
            ("vllm.model_executor.layers.quantization.compressed_tensors.utils",
             "is_activation_quantization_format"),
        ):
            try:
                _m = __import__(_modname, fromlist=[_attr])
                is_act = getattr(_m, _attr, None)
                if is_act is not None:
                    break
            except Exception:
                continue
        if is_act is None:
            raise RuntimeError(
                "gemlite.vllm: could not locate is_activation_quantization_format "
                "in compressed_tensors or vllm; update the gemlite backend."
            )
        act_fmt = is_act(format or self.quant_format)
        if (act_fmt
                and self._is_nvfp4_format(weight_quant)
                and self._is_nvfp4_format(input_quant)
                and "A4W4_NVFP_DYNAMIC" in _ENABLED):
            return GemliteCTW4A4Fp4()

        # CT pack_quantized WNA16 int4/int8 (weight-only) without actorder.
        # Shares the A16W{4,8}_HQQ_INT toggle with GPTQ/AWQ.
        if (input_quant is None
                and getattr(weight_quant, "type", None) == "int"
                and weight_quant.num_bits in (4, 8)
                and weight_quant.strategy in ("group", "channel")
                and not weight_quant.dynamic
                and getattr(weight_quant, "actorder", None) in (None, "static")
                and (_HQQ_TOGGLE[weight_quant.num_bits] in _ENABLED
                     or (weight_quant.num_bits == 8
                         and weight_quant.strategy == "channel"
                         and "A16W8_INT8" in _ENABLED))
                and (format or self.quant_format) == "pack-quantized"):
            return GemliteCTWNA16Int(
                num_bits=weight_quant.num_bits,
                strategy=weight_quant.strategy,
                symmetric=weight_quant.symmetric,
                group_size=weight_quant.group_size,
                layer_name=layer_name,
            )

        stock_scheme = super()._get_scheme_from_parts(
            weight_quant, input_quant, output_quant=output_quant,
            format=format, layer_name=layer_name,
        )
        if ("A8W8_FP8_DYNAMIC" in _ENABLED
                and isinstance(stock_scheme, CompressedTensorsW8A8Fp8)
                and not stock_scheme.is_static_input_scheme
                and (stock_scheme.weight_block_size is None
                     or stock_scheme.weight_block_size == [BLOCK_QUANT_SIZE,
                                                           BLOCK_QUANT_SIZE])):
            return GemliteCTW8A8Fp8(
                weight_quant=weight_quant,
                is_static_input_scheme=stock_scheme.is_static_input_scheme,
            )
        if ("A16W8_FP8" in _ENABLED
                and isinstance(stock_scheme, (CompressedTensorsW8A8Fp8,
                                              CompressedTensorsW8A16Fp8))
                and not stock_scheme.is_static_input_scheme
                and stock_scheme.weight_block_size is None):
            return GemliteCTW8A16Fp8(
                weight_quant=weight_quant,
                is_static_input_scheme=False,
            )
        if ("A8W8_INT8_DYNAMIC" in _ENABLED
                and isinstance(stock_scheme, CompressedTensorsW8A8Int8)
                and not stock_scheme.is_static_input_scheme
                and stock_scheme.input_symmetric
                and getattr(stock_scheme.strategy, "value",
                            stock_scheme.strategy) == "channel"):
            return GemliteCTW8A8Int8(
                strategy=stock_scheme.strategy,
                is_static_input_scheme=stock_scheme.is_static_input_scheme,
                input_symmetric=stock_scheme.input_symmetric,
            )
        return stock_scheme


# ---------------------------------------------------------------------------
# GPTQ + AWQ (and their marlin auto-upgrades)
# ---------------------------------------------------------------------------

def _gptq_method(cfg, stock, is_v1):
    return GemliteA16W4GroupLinearMethod(
        cfg, stock, weight_bits=cfg.weight_bits,
        qweight_pack_dim=0, qzeros_pack_dim=1, gptq_v1_plus_one=is_v1,
    )


def _awq_method(cfg, stock):
    return GemliteAwqLinearMethod(
        cfg, stock, weight_bits=cfg.weight_bits, zero_point=cfg.zero_point,
    )


def _gptq_enabled(cfg) -> bool:
    return (cfg.weight_bits in (4, 8)
            and _HQQ_TOGGLE[cfg.weight_bits] in _ENABLED)


class GemliteGptqConfig(GPTQConfig):
    @classmethod
    def get_name(cls):
        return "gptq"

    def get_quant_method(self, layer, prefix):
        method = super().get_quant_method(layer, prefix)
        if not _layer_skipped(prefix) and isinstance(method, GPTQLinearMethod) and _gptq_enabled(self):
            is_v1 = getattr(self, "checkpoint_format", "") != "gptq_v2"
            return _gptq_method(self, method, is_v1)
        return method


class GemliteGptqMarlinConfig(GPTQMarlinConfig):
    """Catches vLLM's auto-upgrade `gptq` -> `gptq_marlin`."""

    @classmethod
    def get_name(cls):
        return "gptq_marlin"

    def get_quant_method(self, layer, prefix):
        if (not _layer_skipped(prefix) and _gptq_enabled(self) and isinstance(layer, LinearBase)
                and self.is_sym):
            stock = GPTQLinearMethod(GPTQConfig(
                weight_bits=self.weight_bits, group_size=self.group_size,
                desc_act=self.desc_act,
                lm_head_quantized=self.lm_head_quantized,
                dynamic=self.dynamic,
            ))
            is_v1 = self.full_config.get("checkpoint_format", "") != "gptq_v2"
            return _gptq_method(self, stock, is_v1)
        return super().get_quant_method(layer, prefix)


class GemliteAwqConfig(AWQConfig):
    @classmethod
    def get_name(cls):
        return "awq"

    def get_quant_method(self, layer, prefix):
        method = super().get_quant_method(layer, prefix)
        if not _layer_skipped(prefix) and isinstance(method, _AWQ_LINEAR_METHODS) and _gptq_enabled(self):
            return _awq_method(self, method)
        return method


class GemliteAwqMarlinConfig(AWQMarlinConfig):
    """Catches vLLM's auto-upgrade `awq` -> `awq_marlin`."""

    @classmethod
    def get_name(cls):
        return "awq_marlin"

    def get_quant_method(self, layer, prefix):
        if not _layer_skipped(prefix) and _gptq_enabled(self) and isinstance(layer, LinearBase):
            stock = AWQLinearMethod(AWQConfig(
                weight_bits=self.weight_bits, group_size=self.group_size,
                zero_point=self.zero_point,
                modules_to_not_convert=self.modules_to_not_convert,
            ))
            return _awq_method(self, stock)
        return super().get_quant_method(layer, prefix)


# ---------------------------------------------------------------------------
# GGUF
# ---------------------------------------------------------------------------

_GGUF_TOGGLES = frozenset({"A16W2_HQQ_INT", "A16W4_HQQ_INT", "A16W8_HQQ_INT"})


class GemliteGGUFConfig(GGUFConfig):
    """Wrap stock GGUFLinearMethod with GemliteGGUFLinearMethod for supported
    affine block types:
        Q4_0 / Q4_1 / Q4_K -> A16W4_HQQ_INT
        Q8_0               -> A16W8_HQQ_INT
        Q2_K               -> A16W2_HQQ_INT
    Unsupported types (Q3_K/Q5_K/Q6_K, IQ_*, MoE, embedding) fall through."""

    @classmethod
    def get_name(cls):
        return "gguf"

    def get_quant_method(self, layer, prefix):
        method = super().get_quant_method(layer, prefix)
        if (not _layer_skipped(prefix) and type(method) is GGUFLinearMethod
                and _ENABLED & _GGUF_TOGGLES):
            return GemliteGGUFLinearMethod(self)
        return method


# ---------------------------------------------------------------------------
# enable_gemlite
# ---------------------------------------------------------------------------

_V2_SUPPORTED_METHODS = (
    "GemliteNvFp4LinearMethod", "GemliteMxFp8LinearMethod",
    "GemliteFp8BlockLinearMethod",
    "GemliteFp8PerTensorLinearMethod",
    "GemliteA16W4GroupLinearMethod",
    "GemliteAwqLinearMethod",
    "GemliteA16W8Int8LinearMethod",
    "GemliteA8W8Int8DynamicLinearMethod",
    # GGUF uses the legacy weight loader (shard_id / data_container) — keep it
    # OFF the v2 list or fused qkv/gate_up loading routes to load_qkv_weight
    # which isn't set up on plain UninitializedParameters.
)


def _register_v2_methods() -> None:
    # Fused MergedColumn/QKV loaders only dispatch to the v2 path for classes
    # in WEIGHT_LOADER_V2_SUPPORTED; without this they fall back to naive copy
    # and crash on shape mismatch.
    import vllm.model_executor.layers.linear as _vl
    for name in _V2_SUPPORTED_METHODS:
        if name not in _vl.WEIGHT_LOADER_V2_SUPPORTED:
            _vl.WEIGHT_LOADER_V2_SUPPORTED.append(name)


def _build_overrides() -> dict[str, type]:
    o: dict[str, type] = {}
    if (get_backend() == "ptx" and ModelOptMxFp8Config is not None
            and "A8W8_MXFP_DYNAMIC" in _ENABLED):
        o["modelopt_mxfp8"] = GemliteModelOptMxFp8Config
    if _ENABLED & {"A8W8_FP8_DYNAMIC", "A16W8_FP8"}:
        o["fp8"] = GemliteFp8Config
    if "A4W4_NVFP_DYNAMIC" in _ENABLED:
        o["modelopt_fp4"] = GemliteModelOptNvFp4Config
    if _ENABLED & {"A8W8_FP8_DYNAMIC", "A8W8_INT8_DYNAMIC", "A8W8_MXFP_DYNAMIC",
                   "A16W8_FP8", "A16W8_INT8",
                   "A4W4_NVFP_DYNAMIC", "A8W4_MXFP_DYNAMIC", "A4W4_MXFP_DYNAMIC",
                   "A16W4_MXFP", "A16W4_HQQ_INT", "A16W8_HQQ_INT"}:
        o["compressed-tensors"] = GemliteCompressedTensorsConfig
    if _ENABLED & {"A16W4_HQQ_INT", "A16W8_HQQ_INT"}:
        if _AUTO_GPTQ:
            o.update({name: GemliteGptqConfig
                      for name in ("gptq", "gptq_marlin", "auto_gptq")})
        else:
            o["gptq"] = GemliteGptqConfig
            o["gptq_marlin"] = GemliteGptqMarlinConfig
        if _AUTO_AWQ:
            o.update({name: GemliteAwqConfig
                      for name in ("awq", "awq_marlin", "auto_awq")})
        else:
            o["awq"] = GemliteAwqConfig
            o["awq_marlin"] = GemliteAwqMarlinConfig
    if _HAS_GGUF and _ENABLED & _GGUF_TOGGLES:
        o["gguf"] = GemliteGGUFConfig
    return o


def _maybe_install_activation_fusion():
    from .fusion import install_activation_fusion, rmsnorm_fusion_enabled
    if os.getenv("VLLM_GEMLITE_FUSE_ACT_QUANT", "1") == "1" or rmsnorm_fusion_enabled():
        install_activation_fusion()


def enable_gemlite(names: Optional[Iterable[str]] = None) -> None:
    """Swap vLLM's quant-config registry so requested types load through
    gemlite. With `names=None` enable all schemes supported by the backend."""
    global _PATCHED, _ENABLED, _OVERRIDES
    import vllm.model_executor.layers.quantization as _vq

    # A mixed checkpoint can also contain MXFP8 or other vLLM-native layers.
    # Only claim schemes for which this backend implements the full linear.
    available = SUPPORTED
    if get_backend() == "ptx":
        from gemlite.ptx.packing import VLLM_SCHEMES
        available = VLLM_SCHEMES
    requested = {_ALIASES.get(n, n) for n in (names if names is not None else available)}
    unknown = requested - SUPPORTED
    if unknown:
        raise ValueError(f"Unknown gemlite quant names: {sorted(unknown)}. "
                         f"Supported: {sorted(SUPPORTED)}")
    if requested - available:
        raise ValueError(f"Unsupported {get_backend()} schemes: {sorted(requested - available)}")
    _ENABLED = requested

    load_cache()
    _register_v2_methods()
    previous = _OVERRIDES
    _OVERRIDES = _build_overrides()

    if not _PATCHED:
        orig = _vq.get_quantization_config

        def _patched(quantization: str):
            return _OVERRIDES.get(quantization) or orig(quantization)

        _vq.get_quantization_config = _patched
        # Other modules `from ...quantization import get_quantization_config`,
        # which captures the original as a local name — patch those bindings
        # too or they keep returning the stock classes.
        for modname in (
            "vllm.model_executor.model_loader.weight_utils",
            "vllm.model_executor.models.llama4_eagle",
            "vllm.model_executor.models.mistral_large_3_eagle",
        ):
            try:
                _mod = __import__(modname, fromlist=["get_quantization_config"])
            except Exception:
                continue
            if getattr(_mod, "get_quantization_config", None) is orig:
                _mod.get_quantization_config = _patched
        _PATCHED = True

    # Recent vLLM uses a list of supported names. Only mapping-based versions
    # need class replacement, and a narrower enable list must restore stock entries.
    registry = getattr(_vq, "QUANTIZATION_METHODS", None)
    if isinstance(registry, dict):
        for name in previous.keys() - _OVERRIDES.keys():
            original = _REGISTRY_ORIGINALS.pop(name, None)
            if registry.get(name) is previous[name]:
                if original is None:
                    del registry[name]
                else:
                    registry[name] = original
        for name, cls in _OVERRIDES.items():
            if name in registry and registry[name] is not previous.get(name):
                _REGISTRY_ORIGINALS[name] = registry[name]
            registry[name] = cls

    if _ENABLED:
        _maybe_install_activation_fusion()
    logger.warning("gemlite enabled for: %s", sorted(_ENABLED))


# ---------------------------------------------------------------------------
# Env-driven entry point + vLLM plugin hook
#
# Env vars:
#   VLLM_GEMLITE_ENABLE         -- "0"/"1" (default "0"). Pre-quantized path.
#   VLLM_GEMLITE_FUSE_ACT_QUANT -- "0"/"1" (default "1"). Eligible GemLite layers only.
#   VLLM_GEMLITE_USE_VLLM_QUANT -- "1" explicitly delegates input quantization to vLLM.
#   GEMLITE_GEMM_ORDERED_K  -- "1" restricts PTX GEMMs to the ordered K profile.
#   VLLM_GEMLITE_FUSE_RMSNORM_QUANT -- "0" to disable native PTX fusion (default "1").
#   VLLM_GEMLITE_ENABLE_LIST    -- comma-separated subset of SUPPORTED names.
#   VLLM_GEMLITE_ONTHEFLY_QUANT -- preset name; on-the-fly quantization.
#   VLLM_GEMLITE_SKIP_MODULES   -- comma-separated skip list overrides.
# ---------------------------------------------------------------------------

_DEFAULT_SKIP = ["lm_head", "visual", "vision"]

_ONTHEFLY_PRESETS = {
    "A16W8_INT8":             dict(weight_bits=8, group_size=None, quant_mode="int8_weightonly"),
    "A16W8_FP8":              dict(weight_bits=8, group_size=None, quant_mode="fp8_weightonly"),
    "A16W4_INT4_HQQ":         dict(weight_bits=4, group_size=64,   quant_mode="int4_weightonly"),
    "A8W8_INT8_DYNAMIC":      dict(weight_bits=8, group_size=None, quant_mode="int8_dynamic"),
    "A8W8_FP8_DYNAMIC":       dict(weight_bits=8, group_size=None, quant_mode="fp8_dynamic"),
    "A8W8_FP8_DYNAMIC_BLOCK": dict(weight_bits=8, quant_mode="fp8_dynamic", block_quant=True),
    "MXFP8_DYNAMIC":          dict(weight_bits=8, group_size=32,   quant_mode="mxfp8_dynamic"),
    "MXFP4_WEIGHTONLY":       dict(weight_bits=4, quant_mode="mxfp4_weightonly"),
    "MXFP4_DYNAMIC":          dict(weight_bits=4, quant_mode="mxfp4_dynamic"),
    "A8W4_MXFP_DYNAMIC":      dict(weight_bits=4, quant_mode="mxfp8_dynamic"),
    "NVFP4_DYNAMIC":          dict(weight_bits=4, quant_mode="nvfp4_dynamic"),
}

_APPLIED = False


def _split_csv(val: str) -> list[str]:
    return [s.strip() for s in val.split(",") if s.strip()]


def _register_ptx_attention() -> None:
    ptx_active = (
        os.environ.get("GEMLITE_BACKEND") == "ptx"
        and (
            os.environ.get("VLLM_GEMLITE_ENABLE", "0") != "0"
            or bool(os.environ.get("VLLM_GEMLITE_ONTHEFLY_QUANT"))
        )
        and os.environ.get("VLLM_GEMLITE_ATTENTION", "1") != "0"
    )
    try:
        from .attention import (
            install_gemlite_ptx_attention_auto_select,
            register_gemlite_ptx_attention_backend,
        )
        register_gemlite_ptx_attention_backend()
        if ptx_active:
            install_gemlite_ptx_attention_auto_select()
        elif (
            os.environ.get("GEMLITE_BACKEND") == "ptx"
            and os.environ.get("VLLM_GEMLITE_ATTENTION", "1") == "0"
        ):
            logger.warning("GemLite PTX attention auto-selection disabled (VLLM_GEMLITE_ATTENTION=0)")
    except Exception as e:
        if ptx_active:
            logger.warning("Failed to register GEMLITE_PTX attention backend: %s", e)
        else:
            logger.debug("Skipping GEMLITE_PTX attention backend registration: %s", e)


def patch_vllm() -> None:
    """Idempotent. Called from vllm/engine/__init__.py at import time."""
    global _APPLIED
    if _APPLIED:
        return
    if os.getenv("VLLM_GEMLITE_ENABLE", "0") != "0" or os.getenv("VLLM_GEMLITE_ONTHEFLY_QUANT"):
        if "GEMLITE_BACKEND" in os.environ:
            from gemlite import set_backend
            set_backend(os.environ["GEMLITE_BACKEND"])
    _APPLIED = True
    _register_ptx_attention()

    global _SKIP_MODULES
    skip_env = os.environ.get("VLLM_GEMLITE_SKIP_MODULES")
    skip_modules = _split_csv(skip_env) if skip_env is not None else list(_DEFAULT_SKIP)
    _SKIP_MODULES = list(skip_modules)

    if os.environ.get("VLLM_GEMLITE_ENABLE", "0") != "0":
        names_env = os.environ.get("VLLM_GEMLITE_ENABLE_LIST")
        try:
            enable_gemlite(_split_csv(names_env) if names_env else None)
        except Exception as e:
            if os.environ.get("GEMLITE_BACKEND") == "ptx":
                raise
            logger.warning("enable_gemlite failed: %s", e)

    mode = os.environ.get("VLLM_GEMLITE_ONTHEFLY_QUANT")
    if mode:
        preset = _ONTHEFLY_PRESETS.get(mode)
        if preset is None:
            logger.warning("VLLM_GEMLITE_ONTHEFLY_QUANT=%r unknown; valid: %s",
                           mode, sorted(_ONTHEFLY_PRESETS))
        else:
            from .onthefly import set_onthefly_quant
            set_onthefly_quant(skip_modules=skip_modules, **preset)
            _maybe_install_activation_fusion()

    logger.warning("gemlite vLLM patch applied (mode=%s)", mode)


def register() -> None:
    """vLLM plugin entry point. Install in setup.py:
        entry_points={"vllm.general_plugins":
                      ["gemlite = gemlite.vllm.backend:register"]}"""
    try:
        from . import onthefly  # noqa: F401  (registers gemlite_onthefly)
        patch_vllm()
    except Exception as e:
        if "GEMLITE_BACKEND" in os.environ:
            raise
        logger.warning("gemlite plugin register() failed: %s", e)


# v1 spawn children don't run the engine/__init__ autopatch; re-run here so
# _ENABLED is populated when a Gemlite*Config unpickles and imports us.
if os.environ.get("VLLM_GEMLITE_ENABLE", "0") != "0" or os.environ.get(
    "VLLM_GEMLITE_ONTHEFLY_QUANT"
):
    try:
        patch_vllm()
    except Exception as _e:
        if "GEMLITE_BACKEND" in os.environ:
            raise
        logger.warning("gemlite backend import-time autopatch failed: %s", _e)
