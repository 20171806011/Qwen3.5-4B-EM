"""Hugging Face PretrainedConfig for Qwen3.5-4B-EM (supports Route 2 Operator + Route 1 Native GDN)."""
from __future__ import annotations

from typing import Any

from transformers import PretrainedConfig


class Qwen3_5EMConfig(PretrainedConfig):
    """Self-contained HF config wrapping Qwen3.5-4B with EM-conditional prefix-latched adapters."""

    model_type = "qwen3_5_em"

    def __init__(
        self,
        base_model_name_or_path: str = "Qwen/Qwen3.5-4B",
        base_model_revision: str = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        em_architecture_mode: str = "route2_operator",  # "route2_operator" | "route1_native_gdn" | "hybrid"
        em_frontend_version: str = "v2_unified",        # "v1_classic352" | "v2_unified"
        em_lora_layers: list[int] | None = None,
        em_attn_lora_rank: int = 16,
        em_attn_lora_alpha: float = 16.0,
        em_mlp_lora_rank: int = 8,
        em_mlp_lora_alpha: float = 8.0,
        em_gate_mode: str = "prefix_latched",
        em_strict_text_byte_equal: bool = True,
        em_patch_len: int = 32,
        em_adapter_filename: str = "em_adapter.safetensors",
        em_adapter_sha256: str = "",
        base_text_config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.base_model_name_or_path = str(base_model_name_or_path)
        self.base_model_revision = str(base_model_revision)
        self.em_architecture_mode = str(em_architecture_mode)
        self.em_frontend_version = str(em_frontend_version)
        self.em_lora_layers = list(em_lora_layers) if em_lora_layers is not None else [3, 7, 11, 15, 19, 23, 27, 31]
        self.em_attn_lora_rank = int(em_attn_lora_rank)
        self.em_attn_lora_alpha = float(em_attn_lora_alpha)
        self.em_mlp_lora_rank = int(em_mlp_lora_rank)
        self.em_mlp_lora_alpha = float(em_mlp_lora_alpha)
        self.em_gate_mode = str(em_gate_mode)
        self.em_strict_text_byte_equal = bool(em_strict_text_byte_equal)
        self.em_patch_len = int(em_patch_len)
        self.em_adapter_filename = str(em_adapter_filename)
        self.em_adapter_sha256 = str(em_adapter_sha256)
        self.base_text_config = dict(base_text_config) if base_text_config is not None else None
