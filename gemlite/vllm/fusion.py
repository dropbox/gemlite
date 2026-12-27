# SPDX-License-Identifier: Apache-2.0
"""Fuse supported decoder operations into their GemLite input quantizers at load time."""

from collections import Counter
from functools import wraps
import logging
import os

import torch

from torch import nn
from vllm.model_executor.layers import activation
from vllm.model_executor.layers.linear import RowParallelLinear

from gemlite.core import GemLiteLinearTriton, get_backend, supports_pre_activation
from gemlite.triton_kernels.utils import is_gated_activation

logger = logging.getLogger(__name__)

# Only direct, single-consumer activation -> down projection paths. Do not
# infer data flow from attribute names in arbitrary models or routed experts.
_DENSE_MLPS = {
    "muse_glimmer.MuseGlimmerMLP", "llama.LlamaMLP", "mistral.MistralMLP",
    "qwen2.Qwen2MLP", "qwen3.Qwen3MLP", "qwen3_moe.Qwen3MoeMLP",
    "gemma2.Gemma2MLP", "gemma3.Gemma3MLP", "gemma4.Gemma4MLP",
    "nemotron_h.NemotronHMLP", "nemotron_h.common.model.NemotronHMLP",
    "deepseek_v2.DeepseekV2MLP", "nemotron.NemotronMLP", "nemotron_nas.DeciLMMLP",
}


def _activation_name(act):
    if type(act) is activation.SiluAndMul:
        return "silu_and_mul"
    if type(act) is nn.SiLU:
        return "silu"
    if type(act) in (activation.GeluAndMul, nn.GELU):
        name = "gelu_tanh" if act.approximate == "tanh" else "gelu"
        return name + "_and_mul" if type(act) is activation.GeluAndMul else name
    if type(act) is getattr(activation, "GELU", None):
        return "gelu"
    if type(act) is getattr(activation, "GELUTanh", None):
        return "gelu_tanh"
    if type(act) is getattr(activation, "ReLUSquaredActivation", None):
        return "relu2"
    return None


class _FusedActivation(nn.Identity):
    """Keep the original activation available when reloading weights."""

    def __init__(self, original):
        super().__init__()
        self.original = original


def fuse_activation_quantization(model):
    counts = Counter()
    for mlp in model.modules():
        cls = type(mlp)
        module = cls.__module__
        if not module.startswith(("vllm.model_executor.models.", "vllm.models.")):
            continue
        module = module.removeprefix("vllm.model_executor.models.").removeprefix("vllm.models.")
        key = f"{module}.{cls.__name__}"
        if key == "bert.BertLayer":
            owner, attr = mlp.intermediate, "intermediate_act_fn"
            up, down = owner.dense, mlp.output.dense
        elif key in _DENSE_MLPS:
            owner, attr = mlp, "act_fn"
            up = getattr(mlp, "gate_up_proj", None)
            if up is None:
                up = getattr(mlp, "up_proj", None)
            down = getattr(mlp, "down_proj", None)
        else:
            continue

        act = getattr(owner, attr, None)
        if act is None:
            continue
        if isinstance(act, _FusedActivation):
            act = act.original
            setattr(owner, attr, act)
        # Keep TP reductions, bias and quantization routing on the original
        # linear. Wrappers such as LoRA may also require the activated tensor.
        if type(down) is not RowParallelLinear or not down.input_is_parallel:
            continue
        quant = getattr(down, "gemlite_input_quant", None)
        if quant is not None:
            # Leave the activation visible to vLLM's SiLU + quant pass.
            quant.fuse_silu = type(act) is activation.SiluAndMul
            continue
        gl = getattr(down, "gemlite_linear", None)
        if not isinstance(gl, GemLiteLinearTriton):
            continue
        gl.pre_activation = "none"
        if not gl.scaled_activations or not supports_pre_activation(gl.input_dtype, gl.channel_scale_mode):
            continue
        name = _activation_name(act)
        if name is None:
            continue
        width = gl.in_features * (2 if is_gated_activation(name) else 1)
        if getattr(up, "output_size_per_partition", None) != width:
            continue
        gl.pre_activation = name
        setattr(owner, attr, _FusedActivation(act))
        counts[(name, gl.input_dtype.name)] += 1

    for (name, dtype), count in counts.items():
        logger.warning("GemLite fused activation quantization: %d x %s (%s)", count, name, dtype)
    return counts


class _QuantizingRMSNorm(nn.Module):
    """Return the same quantized activation to all consumers of a normalized row."""

    def __init__(self, norm, consumer, unit_offset, input_scale):
        super().__init__()
        self.weight = norm.weight
        self.epsilon = norm.variance_epsilon
        self.key = consumer.key
        self.format = consumer.format
        self.register_buffer("input_scale", input_scale, persistent=False)
        self.unit_offset = unit_offset

    def forward(self, x, residual=None):
        from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
        from gemlite.ptx import rmsnorm_quantize

        # Glimmer calls both norms with x alone and saves cloned draft states.
        # Gemma 4 may retain the incoming residual as an auxiliary hidden
        # state. Its post-attention norm result is dead after this add.
        # Put the sum there and return it as the new residual.
        if residual is not None:
            x, residual = residual, x
        result = rmsnorm_quantize(x, self.weight, self.epsilon, format=self.format,
                                  input_scale=self.input_scale, unit_offset=self.unit_offset,
                                  residual=residual, inplace=residual is not None)
        qa = QuantizedActivation(result[0], result[1], x.dtype, x.shape, self.key)
        return qa if residual is None else (qa, result[2])


def fuse_rmsnorm_quantization(model):
    """Only fuse known decoder edges where every reader accepts the same packed data."""
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear, MergedColumnParallelLinear, QKVParallelLinear, ReplicatedLinear,
    )
    from gemlite.ptx.packing import BY_ID, NVFP4
    from gemlite.ptx.rmsnorm import MAX_K, RMSNORM_FORMATS
    from .input_quant import InputQuant, NormalizedInput

    def bind(owner, attr, consumers):
        norm = getattr(owner, attr, None)
        if type(norm) not in (GemmaRMSNorm, RMSNorm) or norm.weight.dtype != torch.bfloat16:
            return False
        if getattr(norm, "variance_size_override", None) or not getattr(norm, "has_weight", True):
            return False
        quantizers = []
        scale = None
        for layer in consumers:
            if type(layer) not in (ColumnParallelLinear, MergedColumnParallelLinear,
                                   QKVParallelLinear, ReplicatedLinear):
                return False
            # DFlash may have installed our generic quantizer at weight load.
            # Only replace it when every consumer can use this RMSNorm output.
            current = getattr(layer, "gemlite_input_quant", None)
            if current is not None and type(current) is not InputQuant:
                return False
            gl = getattr(layer, "gemlite_linear", None)
            if not getattr(gl, "_ptx_meta", ()):
                return False
            layout, _, k = gl._ptx_meta
            rule = BY_ID[layout].rule
            if (rule not in RMSNORM_FORMATS.values() or k != gl.in_features or k > MAX_K
                    or norm.weight.shape != (k,) or gl.W_q.device != norm.weight.device):
                return False
            if rule is NVFP4:
                # A shared producer can only emit one checkpoint calibration.
                if (gl.input_meta_scale is None or not gl._frozen_calibration
                        or (scale is not None and not torch.equal(scale, gl.input_meta_scale))):
                    return False
                scale = gl.input_meta_scale
            quantizers.append(NormalizedInput(rule))
        key = quantizers[0].key
        if any(q.key != key for q in quantizers):
            return False
        setattr(owner, attr, _QuantizingRMSNorm(norm, quantizers[0], type(norm) is GemmaRMSNorm, scale))
        for layer, quant in zip(consumers, quantizers):
            # Only the paired RMSNorm emits GemLite's native scale layout.
            # Do not advertise it as a general vLLM producer capability.
            layer.gemlite_input_quant = quant
            layer.requires_unquantized_input = True
            layer._input_quant_key = None
        return True

    count = 0
    for layer in model.modules():
        cls = type(layer)
        name = f"{cls.__module__}.{cls.__name__}"
        if name not in ("vllm.model_executor.models.muse_glimmer.MuseGlimmerDecoderLayer",
                        "vllm.model_executor.models.gemma4.Gemma4DecoderLayer"):
            continue
        attn = layer.self_attn
        q = attn.q_proj if getattr(attn, "is_kv_shared_layer", False) else attn.qkv_proj
        readers = [q]
        if hasattr(attn, "output_gate_proj"):
            readers.append(attn.output_gate_proj)
        count += bind(layer, "input_layernorm", readers)
        count += bind(layer, "pre_feedforward_layernorm", [layer.mlp.gate_up_proj])
    if count:
        logger.warning("GemLite fused %d RMSNorm layers with PTX quantization", count)
    return count


def rmsnorm_fusion_enabled():
    return (get_backend() == "ptx"
            and os.getenv("VLLM_GEMLITE_FUSE_RMSNORM_QUANT", "1") == "1"
            and os.getenv("VLLM_GEMLITE_USE_VLLM_QUANT") != "1")


def install_activation_fusion():
    from vllm.model_executor.model_loader import utils

    original = utils.finalize_model_weights
    if getattr(original, "_gemlite_activation_fusion", False):
        return

    @wraps(original)
    def finalize(model, *args, **kwargs):
        result = original(model, *args, **kwargs)
        if os.getenv("VLLM_GEMLITE_FUSE_ACT_QUANT", "1") == "1":
            fuse_activation_quantization(model)
        if rmsnorm_fusion_enabled():
            fuse_rmsnorm_quantization(model)
        return result

    finalize._gemlite_activation_fusion = True
    utils.finalize_model_weights = finalize
