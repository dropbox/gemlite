# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""GemLite PTX Attention Backend for vLLM (sm_120a, head_dim=128/256/512, BF16 & FP8-E4M3 KV).

Supports target models (prefill, decode, speculative verify, full causal and
sliding-window attention) and non-causal speculative drafters (e.g. DFlash2)
with full CUDA graph capture and zero runtime autotuning from manifest.json.
"""

from dataclasses import dataclass
from typing import ClassVar

import torch

from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.utils import get_num_attention_heads_from_layers
from vllm.v1.kv_cache_interface import AttentionSpec

from gemlite.ptx.attention import SUPPORTED_HEAD_DIMS, ptx_attention_submit

logger = init_logger(__name__)


# Shared per-device persistent Split-K scratch pool (~130 MiB total across all
# attention groups on a GPU: 128 MiB BF16 partial_o + 2 MiB FP32 partial_lse).
# Contract: vLLM V1 executes attention layers and graph replays serially per GPU
# worker stream; overlapping concurrent streams on one GPU are not supported.
_SCRATCH_PO_ELEMS = 64 * 1024 * 1024  # 128 MiB in BF16 (512K head-split rows of 128)
_MAX_SPLITS = 94
_DEVICE_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_splitk_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    pair = _DEVICE_SCRATCH.get(idx)
    if pair is None:
        po = torch.empty(_SCRATCH_PO_ELEMS, dtype=torch.bfloat16, device=device)
        plse = torch.empty(_SCRATCH_PO_ELEMS // 128, dtype=torch.float32, device=device)
        pair = (po, plse)
        _DEVICE_SCRATCH[idx] = pair
    return pair


@dataclass
class GemlitePtxAttentionMetadata:
    num_actual_tokens: int
    max_query_len: int
    query_start_loc: torch.Tensor
    max_seq_len: int
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    causal: bool
    partial_o: torch.Tensor | None
    partial_lse: torch.Tensor | None


class GemlitePtxAttentionMetadataBuilder(
    AttentionMetadataBuilder[GemlitePtxAttentionMetadata]
):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS
    supports_draft_decode_metadata_update = True

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.block_size = kv_cache_spec.block_size
        model_config = vllm_config.model_config
        self.num_heads_q = get_num_attention_heads_from_layers(
            vllm_config, layer_names
        ) or model_config.get_num_attention_heads(vllm_config.parallel_config)
        self.num_heads_kv = kv_cache_spec.num_kv_heads
        self.headdim = kv_cache_spec.head_size
        self._po_flat, self._plse_flat = _get_splitk_scratch(device)
        self._total_token_split_slots = min(
            self._plse_flat.numel() // self.num_heads_q,
            self._po_flat.numel() // (self.num_heads_q * self.headdim),
        )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> GemlitePtxAttentionMetadata:
        attn_metadata = self.build(0, common_attn_metadata)
        # Keep max_seq_len = max_model_len so manifest dispatch freezes the
        # optimal long-context split-K kernel inside the CUDA graph, while
        # dummy seq_lens = 1 keeps graph capture fast.
        attn_metadata.seq_lens.fill_(1)
        return attn_metadata

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> GemlitePtxAttentionMetadata:
        num_actual_tokens = common_attn_metadata.num_actual_tokens
        max_query_len = common_attn_metadata.max_query_len
        causal_raw = common_attn_metadata.causal
        if isinstance(causal_raw, torch.Tensor):
            causal = bool(causal_raw.item())
        else:
            causal = bool(causal_raw)

        partial_o: torch.Tensor | None = None
        partial_lse: torch.Tensor | None = None
        if max_query_len <= 32 and num_actual_tokens > 0:
            max_sp = min(_MAX_SPLITS, self._total_token_split_slots // num_actual_tokens)
            if max_sp > 1:
                used_lse = num_actual_tokens * self.num_heads_q * max_sp
                partial_lse = self._plse_flat[:used_lse].view(
                    num_actual_tokens, self.num_heads_q, max_sp
                )
                partial_o = self._po_flat[: used_lse * self.headdim].view(
                    num_actual_tokens, self.num_heads_q, max_sp, self.headdim
                )

        return GemlitePtxAttentionMetadata(
            num_actual_tokens=num_actual_tokens,
            max_query_len=max_query_len,
            query_start_loc=common_attn_metadata.query_start_loc,
            max_seq_len=common_attn_metadata.max_seq_len,
            seq_lens=common_attn_metadata.seq_lens,
            block_table=common_attn_metadata.block_table_tensor,
            causal=causal,
            partial_o=partial_o,
            partial_lse=partial_lse,
        )

    def update_draft_decode_metadata(
        self, _metadata: GemlitePtxAttentionMetadata
    ) -> None:
        pass


class GemlitePtxAttentionBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["auto", "bfloat16", "fp8", "fp8_e4m3"]
    forward_includes_kv_cache_update: bool = False

    @staticmethod
    def get_name() -> str:
        return "GEMLITE_PTX"

    @staticmethod
    def get_impl_cls() -> type["GemlitePtxAttentionImpl"]:
        return GemlitePtxAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[GemlitePtxAttentionMetadataBuilder]:
        return GemlitePtxAttentionMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec=None,
    ) -> list[int | MultipleOf]:
        return [16, 32, 64, 128]

    @classmethod
    def supports_block_size(cls, block_size: int | None) -> bool:
        if block_size is None:
            return True
        return block_size >= 16 and (block_size & (block_size - 1)) == 0

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size in SUPPORTED_HEAD_DIMS

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_non_causal(cls) -> bool:
        return True

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return False

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 12 and capability.minor == 0


class GemlitePtxAttentionImpl(AttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        if head_size not in SUPPORTED_HEAD_DIMS:
            raise ValueError(
                f"GEMLITE_PTX attention requires head_size in {SUPPORTED_HEAD_DIMS}, got {head_size}"
            )
        if alibi_slopes is not None:
            raise NotImplementedError("GEMLITE_PTX attention does not support ALiBi slopes")
        if logits_soft_cap is not None and logits_soft_cap != 0:
            raise NotImplementedError("GEMLITE_PTX attention does not support logits soft cap")
        if sinks is not None:
            raise NotImplementedError("GEMLITE_PTX attention does not support attention sinks")
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError(f"GEMLITE_PTX attention only supports DECODER, got {attn_type}")
        if kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3"):
            raise ValueError(
                f"GEMLITE_PTX attention requires BF16 or FP8 E4M3 KV cache, got {kv_cache_dtype}"
            )

        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.window_size = int(sliding_window) if sliding_window is not None else -1
        self.kv_cache_dtype = kv_cache_dtype
        self._is_fp8_kv = kv_cache_dtype in ("fp8", "fp8_e4m3")
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self.attn_type = attn_type
        self.dcp_world_size = 1

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if self.kv_sharing_target_layer_name is None:
            k_cache, v_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
            torch.ops._C_cache_ops.reshape_and_cache_flash(
                key,
                value,
                k_cache,
                v_cache,
                slot_mapping,
                self.kv_cache_dtype,
                layer._k_scale,
                layer._v_scale,
            )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: GemlitePtxAttentionMetadata | None,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "GEMLITE_PTX attention does not support fused output quantization"
            )
        if attn_metadata is None:
            return output.fill_(0)

        n = attn_metadata.num_actual_tokens
        if n <= 0:
            return output

        if self._is_fp8_kv and kv_cache.dtype != torch.float8_e4m3fn:
            kv_cache = kv_cache.view(torch.float8_e4m3fn)
        k_cache, v_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        q_in = query if query.shape[0] == n else query[:n]
        o_out = output if output.shape[0] == n else output[:n]
        k_scale = float(getattr(layer, "_k_scale_float", 1.0)) if self._is_fp8_kv else 1.0
        v_scale = float(getattr(layer, "_v_scale_float", 1.0)) if self._is_fp8_kv else 1.0

        ptx_attention_submit(
            q_in,
            k_cache,
            v_cache,
            o_out,
            attn_metadata.query_start_loc,
            attn_metadata.seq_lens,
            attn_metadata.block_table,
            attn_metadata.max_query_len,
            attn_metadata.max_seq_len,
            self.scale,
            self.window_size,
            attn_metadata.causal,
            attn_metadata.partial_o,
            attn_metadata.partial_lse,
            k_scale=k_scale,
            v_scale=v_scale,
        )
        return output


def register_gemlite_ptx_attention_backend():
    """Register the uniquely named GEMLITE_PTX backend in vLLM's registry (spawn-pickle safe)."""
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    cls_path = "gemlite.vllm.attention.GemlitePtxAttentionBackend"
    if "GEMLITE_PTX" not in AttentionBackendEnum._member_map_:
        register_backend("GEMLITE_PTX", cls_path)
    else:
        register_backend(AttentionBackendEnum.GEMLITE_PTX, cls_path)
    member = AttentionBackendEnum.GEMLITE_PTX
    member.__reduce_ex__ = lambda proto: (register_gemlite_ptx_attention_backend, ())
    return member


_AUTO_SELECT_INSTALLED = False
_LOGGED_ATTN_EVENTS: set[tuple] = set()


def install_gemlite_ptx_attention_auto_select() -> None:
    """Prefer GEMLITE_PTX when vLLM auto-selects an attention backend (backend=None).

    Any explicit user override (e.g. --attention-backend TRITON_ATTN or FLASHINFER)
    passes selected_backend != None and bypasses this hook untouched. Incompatible
    layers (non-SM120, unsupported head_size, unsupported KV dtype, MLA, sinks, etc.) fall
    through cleanly to vLLM's default platform selector and log why once per config.
    """
    global _AUTO_SELECT_INSTALLED
    if _AUTO_SELECT_INSTALLED:
        return
    from vllm.platforms.cuda import CudaPlatform

    orig_fn = CudaPlatform.get_attn_backend_cls.__func__

    def _gemlite_get_attn_backend_cls(
        cls,
        selected_backend,
        attn_selector_config,
        num_heads=None,
    ) -> str:
        if selected_backend is not None:
            if selected_backend.name != "GEMLITE_PTX":
                ev = ("override", selected_backend.name)
                if ev not in _LOGGED_ATTN_EVENTS:
                    _LOGGED_ATTN_EVENTS.add(ev)
                    logger.warning(
                        "GemLite PTX attention overridden by explicit --attention-backend %s",
                        selected_backend.name,
                    )
            return orig_fn(cls, selected_backend, attn_selector_config, num_heads)

        device_capability = cls.get_device_capability()
        invalid_reasons = (
            ["CUDA device capability unavailable"]
            if device_capability is None
            else GemlitePtxAttentionBackend.validate_configuration(
                device_capability=device_capability,
                **attn_selector_config._asdict(),
            )
        )
        if not invalid_reasons:
            ev = (
                "selected",
                attn_selector_config.head_size,
                str(attn_selector_config.dtype),
                attn_selector_config.kv_cache_dtype,
                attn_selector_config.use_non_causal,
            )
            if ev not in _LOGGED_ATTN_EVENTS:
                _LOGGED_ATTN_EVENTS.add(ev)
                logger.info(
                    "GemLite PTX attention auto-selected "
                    "[head_size=%s, dtype=%s, kv_cache_dtype=%s, non_causal=%s]",
                    attn_selector_config.head_size,
                    attn_selector_config.dtype,
                    attn_selector_config.kv_cache_dtype,
                    attn_selector_config.use_non_causal,
                )
            return "gemlite.vllm.attention.GemlitePtxAttentionBackend"

        fallback = orig_fn(cls, selected_backend, attn_selector_config, num_heads)
        ev = (
            "fallback",
            fallback,
            tuple(invalid_reasons),
            attn_selector_config.head_size,
            str(attn_selector_config.dtype),
            attn_selector_config.kv_cache_dtype,
            attn_selector_config.use_non_causal,
        )
        if ev not in _LOGGED_ATTN_EVENTS:
            _LOGGED_ATTN_EVENTS.add(ev)
            logger.warning(
                "GemLite PTX attention skipped (falling back to %s): %s "
                "[head_size=%s, dtype=%s, kv_cache_dtype=%s, non_causal=%s]",
                fallback.rsplit(".", 1)[-1],
                ", ".join(invalid_reasons),
                attn_selector_config.head_size,
                attn_selector_config.dtype,
                attn_selector_config.kv_cache_dtype,
                attn_selector_config.use_non_causal,
            )
        return fallback

    CudaPlatform.get_attn_backend_cls = classmethod(_gemlite_get_attn_backend_cls)

    from vllm.config.vllm import VllmConfig

    orig_try_verify = VllmConfig.try_verify_and_update_config

    def _gemlite_try_verify_and_update_config(self) -> None:
        attn_cfg = getattr(self, "attention_config", None)
        user_selected = attn_cfg.backend if attn_cfg is not None else None
        orig_try_verify(self)
        if user_selected is not None or attn_cfg is None or attn_cfg.backend is None:
            return
        model_cfg = getattr(self, "model_config", None)
        cache_cfg = getattr(self, "cache_config", None)
        if model_cfg is None or cache_cfg is None:
            return
        if getattr(model_cfg, "use_mla", False) or getattr(model_cfg, "rswa_window", None) is not None:
            return
        cap = current_platform.get_device_capability()
        if cap is None or not GemlitePtxAttentionBackend.supports_compute_capability(cap):
            return
        if not GemlitePtxAttentionBackend.supports_dtype(model_cfg.dtype):
            return
        if not GemlitePtxAttentionBackend.supports_kv_cache_dtype(cache_cfg.cache_dtype):
            return
        arch_cfg = getattr(model_cfg, "model_arch_config", None)
        if arch_cfg is not None:
            n_layers = getattr(arch_cfg, "total_num_hidden_layers", 0)
            for idx in range(n_layers):
                hs = getattr(arch_cfg[idx], "head_size", None)
                if hs is not None and not GemlitePtxAttentionBackend.supports_head_size(hs):
                    return
        logger.info(
            "GemLite PTX attention clearing model-default backend %s for auto-selection",
            attn_cfg.backend.name,
        )
        attn_cfg.backend = None

    VllmConfig.try_verify_and_update_config = _gemlite_try_verify_and_update_config
    _AUTO_SELECT_INSTALLED = True
