# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""Run with: python3 -m pytest tests/vllm_test.py"""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

from compressed_tensors.quantization import QuantizationArgs
from gemlite.vllm import backend
from gemlite.vllm.schemes import GemliteCTWNA16Int, GemliteNvFp4LinearMethod, _fp8_channel_scales, _mx_scales
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import modelopt


@pytest.mark.parametrize("legacy_name", [False, True])
def test_modelopt_import_compatibility(legacy_name):
    # Emulate the two exported API names in a fresh process so imports cannot
    # accidentally pass because backend.py was already cached in sys.modules.
    code = f"""
from vllm.model_executor.layers.quantization import modelopt
legacy = getattr(modelopt, 'ModelOptNvFp4LinearMethod', None)
merged = getattr(modelopt, 'ModelOptLinearMethod', None)
method = legacy if legacy is not None else merged
assert method is not None
if {legacy_name!r}:
    modelopt.ModelOptNvFp4LinearMethod = method
else:
    if legacy is not None:
        del modelopt.ModelOptNvFp4LinearMethod
    modelopt.ModelOptLinearMethod = method
from gemlite.vllm.backend import ModelOptNvFp4LinearMethod
assert ModelOptNvFp4LinearMethod is method
"""
    env = os.environ.copy()
    for name in ("VLLM_GEMLITE_ENABLE", "VLLM_GEMLITE_ONTHEFLY_QUANT"):
        env.pop(name, None)
    result = subprocess.run([sys.executable, "-c", code], env=env,
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture
def routing_layer():
    # Dispatch does not need allocated weights or a distributed process group.
    config = VllmConfig()
    config.model_config = SimpleNamespace(dtype=torch.bfloat16)
    with set_current_vllm_config(config):
        yield LinearBase(128, 128, params_dtype=torch.bfloat16, disable_tp=True)


@pytest.mark.parametrize("legacy_config", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_modelopt_nvfp4_routing(monkeypatch, routing_layer, enabled, legacy_config):
    monkeypatch.setattr(backend, "_ENABLED",
                        {"A4W4_NVFP_DYNAMIC"} if enabled else set())
    config = backend.GemliteModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None, exclude_modules=[])
    if legacy_config:
        stock = backend.ModelOptNvFp4Config.get_quant_method(
            config, routing_layer, "proj")
        # Legacy configs lack quant_method and only dispatch NVFP4.
        monkeypatch.delattr(config, "quant_method", raising=False)
        monkeypatch.setattr(backend.ModelOptNvFp4Config, "get_quant_method",
                            lambda self, layer, prefix: stock)
    method = config.get_quant_method(routing_layer, "proj")
    if enabled:
        assert isinstance(method, GemliteNvFp4LinearMethod)
        assert isinstance(method._stock, backend.ModelOptNvFp4LinearMethod)
    else:
        assert isinstance(method, backend.ModelOptNvFp4LinearMethod)


def test_modelopt_excluded_layer_keeps_stock_method(monkeypatch, routing_layer):
    monkeypatch.setattr(backend, "_ENABLED", {"A4W4_NVFP_DYNAMIC"})
    config = backend.GemliteModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True, exclude_modules=["proj"])
    method = config.get_quant_method(routing_layer, "proj")
    assert isinstance(method, UnquantizedLinearMethod)


@pytest.mark.skipif(not hasattr(modelopt, "ModelOptLinearMethod"),
                    reason="The merged ModelOpt API is not available")
def test_modelopt_weight_only_keeps_stock_method(monkeypatch, routing_layer):
    monkeypatch.setattr(backend, "_ENABLED", {"A4W4_NVFP_DYNAMIC"})
    config = backend.GemliteModelOptNvFp4Config(
        quant_method="W4A16_NVFP4", is_checkpoint_nvfp4_serialized=True)
    method = config.get_quant_method(routing_layer, "proj")
    assert isinstance(method, modelopt.ModelOptLinearMethod)
    assert method.spec.activation is None


@pytest.mark.parametrize("num_bits", [4, 8])
@pytest.mark.parametrize("actorder", [None, "static"])
def test_compressed_tensors_packed_int_routing(monkeypatch, num_bits, actorder):
    monkeypatch.setattr(backend, "_ENABLED", {f"A16W{num_bits}_HQQ_INT"})
    weights = QuantizationArgs(num_bits=num_bits, type="int", strategy="group",
                               group_size=128, symmetric=True, actorder=actorder)
    config = backend.GemliteCompressedTensorsConfig.from_config({
        "format": "pack-quantized", "ignore": [],
        "config_groups": {"group_0": {
            "targets": ["Linear"], "weights": weights.model_dump(mode="json"),
            "input_activations": None,
        }},
    })
    scheme = config._get_scheme_from_parts(weights, None,
                                           format="pack-quantized", layer_name="proj")
    assert isinstance(scheme, GemliteCTWNA16Int)
    assert scheme.num_bits == num_bits
    assert scheme.group_size == 128


@pytest.mark.parametrize("toggle", ["A8W8_FP8_DYNAMIC", "A16W8_FP8"])
def test_native_tensor_fp8_routes_through_gemlite(monkeypatch, routing_layer, toggle):
    monkeypatch.setattr(backend, "_ENABLED", {toggle})
    config = backend.GemliteFp8Config(is_checkpoint_fp8_serialized=True,
                                     activation_scheme="dynamic")
    method = config.get_quant_method(routing_layer, "proj")
    assert type(method).__name__ == "GemliteFp8PerTensorLinearMethod"


@pytest.mark.parametrize("toggle", ["A16W8_FP8", "A16W8_INT8"])
def test_weight_only_flags_register_compressed_tensors(monkeypatch, toggle):
    monkeypatch.setattr(backend, "_ENABLED", {toggle})
    assert backend._build_overrides()["compressed-tensors"] is backend.GemliteCompressedTensorsConfig


@pytest.mark.parametrize("toggle,expected", [
    ("A8W8_FP8_DYNAMIC", "GemliteCTW8A8Fp8"),
    ("A16W8_FP8", "GemliteCTW8A16Fp8"),
])
def test_compressed_tensor_fp8_activation_mode(monkeypatch, routing_layer, toggle, expected):
    monkeypatch.setattr(backend, "_ENABLED", {toggle})
    weights = QuantizationArgs(num_bits=8, type="float", strategy="channel", symmetric=True)
    inputs = QuantizationArgs(num_bits=8, type="float", strategy="token", dynamic=True, symmetric=True)
    config = backend.GemliteCompressedTensorsConfig.from_config({
        "format": "float-quantized", "ignore": [],
        "config_groups": {"group_0": {"targets": ["Linear"],
            "weights": weights.model_dump(mode="json"),
            "input_activations": inputs.model_dump(mode="json")}},
    })
    scheme = config._get_scheme_from_parts(weights, inputs,
                                           format="float-quantized", layer_name="proj")
    assert type(scheme).__name__ == expected


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (10, 0),
    reason="Requires NVIDIA Blackwell or newer",
)
def test_compressed_tensor_nvfp4_calibration(monkeypatch, tmp_path):
    from gemlite.vllm import common

    monkeypatch.setattr(common, "CACHE_FILE", str(tmp_path / "cache.json"))
    layer = torch.nn.Module()
    layer.params_dtype = torch.bfloat16
    layer.weight_packed = torch.full((256, 128), 0x22, dtype=torch.uint8, device="cuda")
    layer.weight_scale = torch.ones(256, 16, device="cuda").to(torch.float8_e4m3fn)
    # In FP32, the reciprocal of the rounded reciprocal of 7 differs from 7.
    a = layer.input_global_scale = torch.tensor([7.0], device="cuda")
    w = layer.weight_global_scale = torch.tensor([11.0], device="cuda")
    backend.GemliteCTW4A4Fp4().process_weights_after_loading(layer)

    gl = layer.gemlite_linear
    assert torch.equal(gl.input_meta_scale, a)
    assert torch.equal(gl.alpha, (1.0 / a) * (1.0 / w))


@pytest.mark.skipif(backend.GemliteCTW8A8Mxfp8 is None, reason="vLLM lacks the MXFP8 loader")
@pytest.mark.parametrize("toggle,dynamic,expected", [
    ("A8W8_MXFP_DYNAMIC", True, "GemliteCTW8A8Mxfp8"),
    ("A8W8_FP8_DYNAMIC", True, "CompressedTensorsW8A8Mxfp8"),
    ("A8W8_MXFP_DYNAMIC", False, "CompressedTensorsW8A8Mxfp8"),
])
def test_compressed_tensor_mxfp8_routing(monkeypatch, routing_layer, toggle, dynamic, expected):
    monkeypatch.setattr(backend, "_ENABLED", {toggle})
    args = dict(num_bits=8, type="float", strategy="group", symmetric=True,
                group_size=32, scale_dtype=torch.uint8)
    weights = QuantizationArgs(**args)
    inputs = QuantizationArgs(**args, dynamic=dynamic)
    config = backend._build_overrides()["compressed-tensors"].from_config({
        "format": "mixed-precision", "ignore": [],
        "config_groups": {"group_0": {"targets": ["Linear"],
            "weights": weights.model_dump(mode="json"),
            "input_activations": inputs.model_dump(mode="json")}},
    })
    scheme = config._get_scheme_from_parts(weights, inputs, format="mixed-precision", layer_name="proj")
    assert type(scheme).__name__ == expected


@pytest.mark.skipif(backend.GemliteCTW8A8Mxfp8 is None, reason="vLLM lacks the MXFP8 loader")
def test_mxfp8_rejects_incomplete_scale_groups():
    layer = torch.nn.Module()
    layer.register_buffer("weight", torch.empty(16, 64, dtype=torch.float8_e4m3fn))
    layer.register_buffer("weight_scale", torch.empty(16, 1, dtype=torch.uint8))
    with pytest.raises(ValueError, match="Invalid MXFP8"):
        backend.GemliteCTW8A8Mxfp8().process_weights_after_loading(layer)


@pytest.mark.skipif(
    backend.GemliteCTW8A8Mxfp8 is None or not torch.cuda.is_available()
    or torch.version.hip or torch.cuda.get_device_capability() < (10, 0),
    reason="Requires vLLM MXFP8 and NVIDIA Blackwell or newer",
)
def test_mxfp8_packed_weights(monkeypatch, tmp_path):
    from gemlite.vllm import common

    monkeypatch.setattr(common, "CACHE_FILE", str(tmp_path / "cache.json"))
    layer = torch.nn.Module()
    layer.params_dtype = torch.bfloat16
    weights = torch.ones((256, 256), device="cuda").to(torch.float8_e4m3fn)
    # One E8M0 scale for each group of 32 input columns.
    scales = torch.arange(123, 131, device="cuda", dtype=torch.uint8).expand(256, 8).contiguous()
    layer.register_buffer("weight", weights)
    layer.register_buffer("weight_scale", scales)
    scheme = backend.GemliteCTW8A8Mxfp8()
    scheme.process_weights_after_loading(layer)
    assert layer.weight is None and layer.weight_scale is None
    assert layer.requires_unquantized_input
    expected = scales.view(torch.float8_e8m0fnu).float().sum(1) * 32
    for m in (1, 64):
        x = torch.ones((m, 256), device="cuda", dtype=layer.params_dtype)
        actual = scheme.apply_weights(layer, x)
        torch.testing.assert_close(actual.float(), expected.expand(m, -1))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="Requires an SM120 GPU",
)
@pytest.mark.parametrize("ordered", [False, True])
def test_compiled_ptx_gemm_output(ordered):
    from gemlite.ptx.packing import FP8_CHANNEL
    from gemlite.vllm.input_quant import _gemm, _gemm_out

    # Exercise the default and explicitly ordered GEMM profiles with a symbolic row count.
    n, k = 256, 512
    b = torch.ones((n, k), device="cuda").to(torch.float8_e4m3fn)
    sb = torch.ones((n, 1), device="cuda")
    compiled = torch.compile(_gemm, fullgraph=True, dynamic=True)
    for m in (8, 37):
        a = b[:m].clone()
        sa = torch.arange(1, m + 1, dtype=torch.float32, device="cuda").view(m, 1)
        args = (a, b, sa, sb, None, FP8_CHANNEL.bundle, n, k, False, ordered)
        expected = (sa * k).bfloat16().expand(m, n)
        out = torch.full((m, n), torch.nan, dtype=torch.bfloat16, device="cuda")
        assert _gemm_out(out, *args) is None
        assert torch.equal(out, expected)
        assert torch.equal(compiled(*args), expected)
        with pytest.raises(ValueError, match="separate storage"):
            _gemm_out(a.view(torch.bfloat16), *args)


@pytest.mark.parametrize("scales,widths,expected", [
    ([2.0], [4], [2.0, 2.0, 2.0, 2.0]),
    ([1.0, 2.0, 3.0, 4.0], [4], [1.0, 2.0, 3.0, 4.0]),
    ([0.25, 0.5, 1.0], [2, 1, 1], [0.25, 0.25, 0.5, 1.0]),
])
def test_fp8_scales_preserve_logical_shard_dequantization(scales, widths, expected):
    layer = torch.nn.Module()
    layer.logical_widths = widths
    layer.weight_scale = torch.nn.Parameter(torch.tensor(scales), requires_grad=False)
    quantized = torch.tensor([[1.0, 2.0]] * sum(widths)).to(torch.float8_e4m3fn)
    expanded = _fp8_channel_scales(layer, quantized)
    actual_weights = quantized.float() * expanded
    reference_weights = quantized.float() * torch.tensor(expected).view(-1, 1)
    torch.testing.assert_close(actual_weights, reference_weights)


def test_fp8_scales_reject_unmatched_shards():
    layer = torch.nn.Module()
    layer.logical_widths = [2, 1, 1]
    layer.weight_scale = torch.nn.Parameter(torch.tensor([0.25, 0.5]), requires_grad=False)
    with pytest.raises(ValueError, match="does not match"):
        _fp8_channel_scales(layer, torch.zeros(4, 2))


@pytest.mark.parametrize("typed", [False, True])
def test_mx_scale_bytes_preserve_physical_scale(typed):
    encoded = torch.tensor([118, 127, 130], dtype=torch.uint8)
    scale = encoded.view(torch.float8_e8m0fnu) if typed else encoded
    layer = torch.nn.Module()
    layer.register_buffer("weight_scale", scale)
    decoded = _mx_scales(layer)
    assert decoded.dtype == torch.float8_e8m0fnu
    torch.testing.assert_close(decoded.float(), torch.tensor([2 ** -9, 1.0, 8.0]))


def test_mx_rejects_nvfp4_scale_format():
    layer = torch.nn.Module()
    layer.register_buffer("weight_scale", torch.tensor([1.0]).to(torch.float8_e4m3fn))
    with pytest.raises(ValueError, match="Unsupported MX"):
        _mx_scales(layer)


@pytest.mark.parametrize("enable,act,norm,expected", [
    (None, None, None, ()),
    ("0", "1", "1", ()),
    ("1", None, None, ("act", "norm")),
    ("1", "0", None, ("norm",)),
    ("1", "1", "0", ("act",)),
    ("1", "0", "0", ()),
    ("1", "0", "1", ("norm",)),
])
def test_activation_quantization_flag(monkeypatch, enable, act, norm, expected):
    from vllm.model_executor.model_loader import utils
    from gemlite.vllm import fusion

    calls = []
    monkeypatch.setattr(fusion, "get_backend", lambda: "ptx")
    monkeypatch.setattr(fusion, "fuse_activation_quantization", lambda model: calls.append("act"))
    monkeypatch.setattr(fusion, "fuse_rmsnorm_quantization", lambda model: calls.append("norm"))
    monkeypatch.delenv("VLLM_GEMLITE_USE_VLLM_QUANT", raising=False)
    # Exercise the real enable path without changing vLLM's global registries.
    monkeypatch.setattr(backend, "_APPLIED", False)
    monkeypatch.setattr(backend, "_ENABLED", set())
    monkeypatch.setattr(backend, "_PATCHED", True)
    monkeypatch.setattr(backend, "_OVERRIDES", {})
    monkeypatch.setattr(backend, "_build_overrides", lambda: {})
    monkeypatch.setattr(backend, "_register_v2_methods", lambda: None)
    monkeypatch.setattr(backend, "load_cache", lambda: None)

    def original(model):
        return model

    monkeypatch.setattr(utils, "finalize_model_weights", original)
    monkeypatch.delenv("VLLM_GEMLITE_ENABLE_LIST", raising=False)
    monkeypatch.delenv("VLLM_GEMLITE_ONTHEFLY_QUANT", raising=False)
    for key, value in (("VLLM_GEMLITE_ENABLE", enable), ("VLLM_GEMLITE_FUSE_ACT_QUANT", act),
                       ("VLLM_GEMLITE_FUSE_RMSNORM_QUANT", norm)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    backend.patch_vllm()
    backend.patch_vllm()
    assert bool(backend._ENABLED) == (enable == "1")
    assert (utils.finalize_model_weights is not original) == bool(expected)
    utils.finalize_model_weights(None)
    assert tuple(calls) == expected

    # Explicit enablement also works after an initially disabled plugin registered.
    backend.enable_gemlite(["A8W8_MXFP_DYNAMIC"])
    installed = utils.finalize_model_weights
    assert (installed is not original) == (act != "0" or norm != "0")
    backend.enable_gemlite(["A8W8_FP8_DYNAMIC"])
    assert utils.finalize_model_weights is installed


def _empty_module(cls):
    # Avoid initializing a tensor-parallel process group in plugin routing tests.
    module = object.__new__(cls)
    torch.nn.Module.__init__(module)
    return module


@pytest.mark.parametrize("name,approximate,mode", [
    ("SiluAndMul", None, "silu_and_mul"),
    ("GeluAndMul", "none", "gelu_and_mul"),
    ("GeluAndMul", "tanh", "gelu_tanh_and_mul"),
    ("GELU", None, "gelu"),
    ("GELUTanh", None, "gelu_tanh"),
    ("ReLUSquaredActivation", None, "relu2"),
])
def test_fuse_activation_quantization(name, approximate, mode):
    from vllm.model_executor.layers import activation
    from vllm.model_executor.layers.linear import RowParallelLinear
    from gemlite.core import DType, GemLiteLinearTriton
    from gemlite.vllm.fusion import fuse_activation_quantization

    class Gemma3MLP(torch.nn.Module):
        __module__ = "vllm.model_executor.models.gemma3"

    class NemotronHMLP(torch.nn.Module):
        __module__ = "vllm.models.nemotron_h.common.model"

    gated = mode.endswith("_and_mul")
    mlp = Gemma3MLP() if gated else NemotronHMLP()
    act = _empty_module(getattr(activation, name))
    if approximate:
        act.approximate = approximate
    mlp.act_fn = act
    up = torch.nn.Identity()
    up.output_size_per_partition = 256 if gated else 128
    setattr(mlp, "gate_up_proj" if gated else "up_proj", up)
    down = mlp.down_proj = _empty_module(RowParallelLinear)
    down.input_is_parallel = True
    assert not fuse_activation_quantization(mlp)
    assert mlp.act_fn is act

    gl = down.gemlite_linear = _empty_module(GemLiteLinearTriton)
    gl.in_features = 128
    gl.scaled_activations = True
    gl.input_dtype = DType.MXFP8
    gl.channel_scale_mode = 3
    assert not fuse_activation_quantization(mlp)
    gl.channel_scale_mode = 4
    up.output_size_per_partition += 1
    assert not fuse_activation_quantization(mlp)
    assert mlp.act_fn is act
    up.output_size_per_partition -= 1
    for dtype, scale_mode in (
        (DType.NVFP4, 4), (DType.MXFP4, 4), (DType.MXFP8, 4), (DType.MXFP8, 2),
        (DType.FP8, 3), (DType.FP8, 5), (DType.INT8, 3), (DType.INT8, 5),
    ):
        gl.input_dtype = dtype
        gl.channel_scale_mode = scale_mode
        assert fuse_activation_quantization(mlp) == {(mode, dtype.name): 1}
        assert isinstance(mlp.act_fn, torch.nn.Identity)
        assert gl.pre_activation == mode
    # A reload may change the scheme. Restore the real activation in that case.
    gl.scaled_activations = False
    assert not fuse_activation_quantization(mlp)
    assert mlp.act_fn is act and gl.pre_activation == "none"
