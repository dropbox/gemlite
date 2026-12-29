# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""Fuse supported decoder operations into their GemLite input quantizers at load time."""

from collections import Counter
from functools import wraps
import inspect
import logging
import os

import torch

from torch import nn
from vllm.model_executor.layers import activation
from vllm.model_executor.layers.linear import RowParallelLinear

from gemlite.core import GemLiteLinearTriton, get_backend, supports_pre_activation
from gemlite.triton_kernels.utils import is_gated_activation

logger = logging.getLogger(__name__)

# Direct single-consumer dense MLP blocks (no routers, experts, convs, or wrappers).
_DENSE_MLP_CHILDREN = (
    frozenset({"gate_up_proj", "act_fn", "down_proj"}),
    frozenset({"up_proj", "act_fn", "down_proj"}),
)
_SPLIT_MLP_CHILDREN = frozenset({"gate_proj", "up_proj", "act_fn", "down_proj"})

# Standard transformer decoder blocks where norms feed directly into self_attn / mlp.
_STANDARD_DECODER_CHILDREN = frozenset({
    "self_attn",
    "mlp",
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
})
_CROSS_ATTN_PARAMS = frozenset({"target_hidden", "encoder_hidden_states", "context_hidden"})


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
    skipped = Counter()
    for mlp in model.modules():
        children = frozenset(name for name, _ in mlp.named_children())
        if children not in _DENSE_MLP_CHILDREN:
            continue
        up = mlp.gate_up_proj if "gate_up_proj" in children else mlp.up_proj
        down = mlp.down_proj
        act = mlp.act_fn
        if isinstance(act, _FusedActivation):
            act = act.original
            mlp.act_fn = act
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
            skipped[f"format {gl.input_dtype.name} does not support pre-activation fusion"] += 1
            continue
        name = _activation_name(act)
        if name is None:
            skipped[f"unsupported activation {type(act).__name__}"] += 1
            continue
        width = gl.in_features * (2 if is_gated_activation(name) else 1)
        if getattr(up, "output_size_per_partition", None) != width:
            skipped[f"width mismatch for {name}"] += 1
            continue
        gl.pre_activation = name
        mlp.act_fn = _FusedActivation(act)
        counts[(name, gl.input_dtype.name)] += 1

    for (name, dtype), count in counts.items():
        logger.warning("GemLite fused activation quantization: %d x %s (%s)", count, name, dtype)
    for reason, n in skipped.items():
        logger.warning("GemLite skipped activation quantization fusion: %d x %s", n, reason)
    return counts


class _QuantizingRMSNorm(nn.Module):
    """Return the same quantized activation to all consumers of a normalized row."""

    def __init__(self, norm, consumer, unit_offset, input_scale):
        super().__init__()
        self.weight = norm.weight
        self.variance_epsilon = norm.variance_epsilon
        self.key = consumer.key
        self.format = consumer.format
        self.register_buffer("input_scale", input_scale, persistent=False)
        self.unit_offset = unit_offset

    def forward(self, x, residual=None):
        from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
        from gemlite.ptx import rmsnorm_quantize

        result = rmsnorm_quantize(x, self.weight, self.variance_epsilon, format=self.format,
                                  input_scale=self.input_scale, unit_offset=self.unit_offset,
                                  residual=residual, inplace=False)
        qa = QuantizedActivation(result[0], result[1], x.dtype, x.shape, self.key)
        return qa if residual is None else (qa, result[2])


def fuse_rmsnorm_quantization(model):
    """Fuse direct RMSNorm -> PTX linear edges in standard transformer decoder blocks."""
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear, MergedColumnParallelLinear, QKVParallelLinear, ReplicatedLinear,
    )
    from gemlite.ptx.packing import BY_ID, NVFP4
    from gemlite.ptx.rmsnorm import MAX_K, RMSNORM_FORMATS
    from .input_quant import InputQuant, NormalizedInput

    skipped_norms = Counter()

    def bind(owner, attr, consumers):
        norm = getattr(owner, attr, None)
        if not try_bind(owner, attr, norm, consumers):
            if isinstance(norm, _QuantizingRMSNorm):
                raise ValueError(f"Reloaded {attr} no longer supports fused RMSNorm quantization")
            return False
        return True

    def try_bind(owner, attr, norm, consumers):
        if type(norm) not in (GemmaRMSNorm, RMSNorm, _QuantizingRMSNorm) or norm.weight.dtype != torch.bfloat16:
            return False
        if getattr(norm, "variance_size_override", None) or not getattr(norm, "has_weight", True):
            return False
        quantizers = []
        scale = None
        for layer in consumers:
            if type(layer) not in (ColumnParallelLinear, MergedColumnParallelLinear,
                                   QKVParallelLinear, ReplicatedLinear):
                skipped_norms[f"unsupported consumer type {type(layer).__name__}"] += 1
                return False
            # Only replace it when every consumer can use this RMSNorm output.
            current = getattr(layer, "gemlite_input_quant", None)
            if current is not None and type(current) not in (InputQuant, NormalizedInput):
                skipped_norms["consumer already has custom input quantizer"] += 1
                return False
            gl = getattr(layer, "gemlite_linear", None)
            if not getattr(gl, "_ptx_meta", ()):
                skipped_norms["non-PTX or unquantized consumer"] += 1
                return False
            layout, _, k = gl._ptx_meta
            rule = BY_ID[layout].rule
            if (rule not in RMSNORM_FORMATS.values() or k != gl.in_features or k > MAX_K
                    or norm.weight.shape != (k,) or gl.W_q.device != norm.weight.device):
                skipped_norms[f"unsupported format/K (K={k}, max={MAX_K})"] += 1
                return False
            if rule is NVFP4:
                # A shared producer can only emit one checkpoint calibration.
                if (gl.input_meta_scale is None or not gl._frozen_calibration
                        or (scale is not None and not torch.equal(scale, gl.input_meta_scale))):
                    skipped_norms["missing or mismatched NVFP4 calibration scale"] += 1
                    return False
                scale = gl.input_meta_scale
            quantizers.append(NormalizedInput(rule))
        key = quantizers[0].key
        if any(q.key != key for q in quantizers):
            skipped_norms["mixed consumer quantization formats"] += 1
            return False
        # Rebuild on weight reload so the wrapper uses the new calibration.
        offset = norm.unit_offset if isinstance(norm, _QuantizingRMSNorm) else type(norm) is GemmaRMSNorm
        setattr(owner, attr, _QuantizingRMSNorm(norm, quantizers[0], offset, scale))
        for layer, quant in zip(consumers, quantizers):
            # Only the paired RMSNorm emits GemLite's native scale layout.
            # Do not advertise it as a general vLLM producer capability.
            layer.gemlite_input_quant = quant
            layer.requires_unquantized_input = True
            layer._input_quant_key = None
        return True

    count = 0
    for layer in model.modules():
        children = frozenset(name for name, _ in layer.named_children())
        if not children or not (children <= _STANDARD_DECODER_CHILDREN):
            if "self_attn" in children and "input_layernorm" in children:
                extra = sorted(children - _STANDARD_DECODER_CHILDREN)
                skipped_norms[f"non-standard decoder layer ({', '.join(extra[:3])})"] += 1
            continue

        if "self_attn" in children and "input_layernorm" in children:
            attn = layer.self_attn
            params = inspect.signature(attn.forward).parameters
            if not (_CROSS_ATTN_PARAMS & set(params)):
                readers = []
                if getattr(attn, "is_kv_shared_layer", False) and hasattr(attn, "q_proj"):
                    readers = [attn.q_proj]
                elif hasattr(attn, "qkv_proj"):
                    readers = [attn.qkv_proj]
                elif all(hasattr(attn, a) for a in ("q_proj", "k_proj", "v_proj")):
                    readers = [attn.q_proj, attn.k_proj, attn.v_proj]
                if readers:
                    if hasattr(attn, "output_gate_proj"):
                        readers.append(attn.output_gate_proj)
                    count += bind(layer, "input_layernorm", readers)

        if "mlp" in children:
            mlp = layer.mlp
            mlp_children = frozenset(name for name, _ in mlp.named_children())
            mlp_readers = []
            if mlp_children in _DENSE_MLP_CHILDREN:
                mlp_readers = [mlp.gate_up_proj if "gate_up_proj" in mlp_children else mlp.up_proj]
            elif mlp_children == _SPLIT_MLP_CHILDREN:
                mlp_readers = [mlp.gate_proj, mlp.up_proj]
            if mlp_readers:
                if "pre_feedforward_layernorm" in children:
                    mlp_norm = "pre_feedforward_layernorm"
                elif "post_attention_layernorm" in children and "post_feedforward_layernorm" not in children:
                    mlp_norm = "post_attention_layernorm"
                else:
                    mlp_norm = None
                if mlp_norm is not None:
                    count += bind(layer, mlp_norm, mlp_readers)

    if count:
        logger.warning("GemLite fused %d RMSNorm layers with PTX quantization", count)
    for reason, n in skipped_norms.items():
        logger.warning("GemLite skipped RMSNorm+PTX quantization fusion: %d x %s", n, reason)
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
        from .common import save_cache
        result = original(model, *args, **kwargs)
        if os.getenv("VLLM_GEMLITE_FUSE_ACT_QUANT", "1") == "1":
            fuse_activation_quantization(model)
        if rmsnorm_fusion_enabled():
            fuse_rmsnorm_quantization(model)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        save_cache()
        return result

    finalize._gemlite_activation_fusion = True
    utils.finalize_model_weights = finalize
