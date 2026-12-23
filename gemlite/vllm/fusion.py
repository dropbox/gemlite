# SPDX-License-Identifier: Apache-2.0
"""Move a dense MLP's activation into its GemLite input quantizer at load time."""

from collections import Counter
from functools import wraps
import logging

from torch import nn
from vllm.model_executor.layers import activation
from vllm.model_executor.layers.linear import RowParallelLinear

from gemlite.core import GemLiteLinearTriton, supports_pre_activation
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


def install_activation_fusion():
    from vllm.model_executor.model_loader import utils

    original = utils.finalize_model_weights
    if getattr(original, "_gemlite_activation_fusion", False):
        return

    @wraps(original)
    def finalize(model, *args, **kwargs):
        result = original(model, *args, **kwargs)
        fuse_activation_quantization(model)
        return result

    finalize._gemlite_activation_fusion = True
    utils.finalize_model_weights = finalize
