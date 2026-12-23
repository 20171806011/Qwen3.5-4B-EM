"""Processor wrapper pairing Qwen3.5 tokenizer with EMSignalOperatorFrontend."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from transformers import AutoTokenizer

try:
    from .em_operator_frontend import EMSignalOperatorFrontend
except ImportError:
    from em_operator_frontend import EMSignalOperatorFrontend
try:
    from .modeling_qwen3_5_em import (
        CLASSIC_S20_SYSTEM_PROMPT,
        DEFAULT_EM_SYSTEM_PROMPT_V2,
        Qwen3_5EMForCausalLM,
    )
except ImportError:
    from modeling_qwen3_5_em import (
        CLASSIC_S20_SYSTEM_PROMPT,
        DEFAULT_EM_SYSTEM_PROMPT_V2,
        Qwen3_5EMForCausalLM,
    )


class EMQwenProcessor:
    """Ergonomic multimodal RF + Text processor for Qwen3.5-4B-EM."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        patch_len: int = 32,
        frontend_mode: Literal["v2_unified", "v1_classic352"] = "v2_unified",
    ) -> None:
        self.tokenizer = tokenizer
        self.frontend = EMSignalOperatorFrontend(patch_len=patch_len)
        self.frontend_mode = frontend_mode

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str | Path,
        *,
        local_files_only: bool = False,
        frontend_mode: Literal["v2_unified", "v1_classic352"] = "v2_unified",
    ) -> "EMQwenProcessor":
        tok = AutoTokenizer.from_pretrained(str(model_name_or_path), local_files_only=local_files_only)
        return cls(tok, frontend_mode=frontend_mode)

    def __call__(
        self,
        *,
        text: str,
        iq: np.ndarray | str | Path | None = None,
        sample_rate_hz: float | None = None,
        system_prompt: str | None = None,
        return_tensors: str = "pt",
    ) -> dict[str, Any]:
        if iq is None:
            # Pure-text native path -> em_signal_span_mask=None -> 100% byte_equal!
            msgs = [{"role": "user", "content": text}]
            try:
                rendered = self.tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                rendered = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = list(self.tokenizer.encode(rendered, add_special_tokens=False))
            out: dict[str, Any] = {
                "input_ids": torch.tensor([ids], dtype=torch.long) if return_tensors == "pt" else ids,
                "attention_mask": torch.ones((1, len(ids)), dtype=torch.long) if return_tensors == "pt" else [1] * len(ids),
                "em_signal_span_mask": None,
            }
            return out

        extracted = self.frontend.extract(iq, sample_rate_hz=sample_rate_hz)
        frame = (
            extracted["classic_table"]
            if self.frontend_mode == "v1_classic352"
            else extracted["unified_v2_frame"]
        )
        sys_p = system_prompt or (
            CLASSIC_S20_SYSTEM_PROMPT if self.frontend_mode == "v1_classic352" else DEFAULT_EM_SYSTEM_PROMPT_V2
        )
        pre_ids, sig_ids, suf_ids = Qwen3_5EMForCausalLM.build_em_chat_input_ids(
            self.tokenizer, frame, text, system_prompt=sys_p
        )
        full_ids = pre_ids + sig_ids + suf_ids
        sig_mask = [False] * len(pre_ids) + [True] * len(sig_ids) + [False] * len(suf_ids)
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor([full_ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(full_ids)), dtype=torch.long),
                "em_signal_span_mask": torch.tensor([sig_mask], dtype=torch.bool),
                "telemetry": self.frontend.to_json_dict(extracted),
            }
        return {
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "em_signal_span_mask": sig_mask,
            "telemetry": self.frontend.to_json_dict(extracted),
        }
