# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""Shared operations for PTX weight layouts."""

import torch


class WeightLayout:
    """One physical representation, shared by every bundle that names it."""

    id: int
    k_alignment: int
    n_alignment: int

    @classmethod
    def width(cls, k):
        return k + (-k % cls.k_alignment)


class LocalScales(WeightLayout):
    """Quantize without a tensor-wide multiplier."""
    has_alpha = False

    @staticmethod
    def check_input(plan, x, meta, activation, weight):
        factor = 2 if activation.endswith("_and_mul") else 1
        if (x.dtype not in (torch.bfloat16, torch.float16) or x.shape[-1] % factor
                or x.shape[-1] // factor > plan.k or meta is not None or weight is not None):
            raise ValueError("PTX requires BF16 or FP16 input without global multipliers")


def pack_w64(plan, b, sb, weights, scales):
    from .. import _check_launch

    stream = torch.cuda.current_stream(plan.device)
    _check_launch(plan.lib.glptx_pack_weights(
        plan.handle, b.data_ptr(), sb.data_ptr(), weights.data_ptr(), scales.data_ptr(), stream.cuda_stream,
    ))
    b.record_stream(stream)
    sb.record_stream(stream)
    return weights, scales
