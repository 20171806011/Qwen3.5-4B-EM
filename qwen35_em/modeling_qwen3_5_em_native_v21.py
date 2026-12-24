"""Qwen3.5-4B-EM v2.1 Drop-In Production Model: `Qwen3_5EMNativeV21ForCausalLM`.

Fuses our v2.1 14-Slot Equivariant Continuous Token blueprint with Dot #91 (4 Astra 6.2 Ultra subagents):
  - ZERO ASCII tables; raw 8,192-sample complex baseband IQ goes directly into Layer 0 side-path FP32/complex64
    operators (`NestedComplexStiefelPair` + 32-head Resonant GDN + Vernier + 4-Slot Gram);
  - Pre-reserves `14` continuous virtual slot positions inside `<iq_signal>...</iq_signal>` BEFORE L0 (zero
    dynamic sequence/KV length changes during prefill!) and writes L0's 14 S4-equivariant orthogonal physical tokens
    in-place for ALL 31 downstream layers (`L1..L31`, incl. all 8 Full-Attention layers `{3,7,11,15,19,23,27,31}`);
  - 18x shorter physical span (`14` tokens vs `256` raw patches) => ~3-5x faster GPU training & inference;
  - Dual-track zero-state gate: differentiable soft collapse in training + certifiable hard abstain guard at inference;
  - Pure text (including deceptive `<iq_signal>` text prompts): **100% bit-exact (`byte_equal = True`, `0.0`)**.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, PretrainedConfig, PreTrainedModel

try:
    from safetensors.torch import load_file as safetensors_load_file
    from safetensors.torch import save_file as safetensors_save_file
    _HAS_SAFETENSORS = True
except Exception:
    _HAS_SAFETENSORS = False

from .em_operator_frontend import PAGE_SAMPLES, load_iq_capture, pad_or_crop_page
from .modeling_qwen3_5_em import (
    build_prefix_latched_mask,
    em_modality_context,
    extract_em_adapter_state_dict,
    hash_adapter_state_dict,
    inject_em_conditional_lora,
    load_em_adapter_state_dict,
)
from .native_kernel_v21 import (
    NativeEMV21Session,
    UnifiedL0V21SlotAdapter,
    V21_NUM_SLOTS,
    V21_SLOT_NAMES,
    inject_v21_native_slot_kernel,
    v21_em_session_context,
)

V21_IQ_SENTINEL: str = "<<<QWEN35_EM_V21_14SLOT_SPAN>>>"

DEFAULT_V21_SYSTEM_PROMPT: str = (
    "You are Qwen3.5-4B-EM v2.1 (Native 14-Slot Continuous-IQ Kernel), a physics-grounded electromagnetic baseband "
    "reasoning model. Inspect the 14 continuous physical slot embeddings inside <iq_signal>...</iq_signal> directly. "
    "Never guess when the signal is silent, pure noise, phase-erased, or lacks mutual slot coherence — "
    "output an honest ABSTAIN instead. Follow the user's exact requested format and language."
)


def extract_semantic_role_anchors(model: nn.Module, tokenizer: Any | None) -> dict[str, torch.Tensor] | None:
    """Mean-pool frozen base vocabulary embeddings for `S0..S3` / `S0>S1..S2>S3` as initial role anchors (Dot #91-B)."""
    if tokenizer is None:
        return None
    emb_w = model.get_input_embeddings().weight.detach().to(torch.float32)
    labels = {
        "GATE": "signal gate valid abstain",
        "CFO": "carrier frequency offset CFO",
        "GAP": "silent cross gap phase",
        "S0": "S0", "S1": "S1", "S2": "S2", "S3": "S3",
        "P01": "S0>S1", "P02": "S0>S2", "P03": "S0>S3",
        "P12": "S1>S2", "P13": "S1>S3", "P23": "S2>S3",
        "WILSON": "triangle holonomy loop",
    }
    anchors: dict[str, torch.Tensor] = {}
    for k, txt in labels.items():
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if ids:
            anchors[k] = emb_w[ids].mean(dim=0).cpu()
    return anchors


class Qwen3_5EMNativeV21Config(PretrainedConfig):
    model_type = "qwen3_5_em_native_v21"

    def __init__(
        self,
        base_model_name_or_path: str = "Qwen/Qwen3.5-4B",
        base_model_revision: str = "",
        base_text_config: dict[str, Any] | None = None,
        em_page_samples: int = PAGE_SAMPLES,
        em_stiefel_mode: Literal["frozen", "cayley"] = "frozen",
        em_lora_layers: Sequence[int] = (3, 7, 11, 15, 19, 23, 27, 31),
        em_attn_lora_rank: int = 16,
        em_attn_lora_alpha: float = 16.0,
        em_mlp_lora_rank: int = 8,
        em_mlp_lora_alpha: float = 8.0,
        em_hard_abstain_guard: bool = True,
        em_native_weights_filename: str = "em_native_v21.safetensors",
        em_native_weights_sha256: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.base_model_name_or_path = str(base_model_name_or_path)
        self.base_model_revision = str(base_model_revision)
        self.base_text_config = dict(base_text_config) if base_text_config is not None else None
        self.em_page_samples = int(em_page_samples)
        self.em_stiefel_mode = str(em_stiefel_mode)
        self.em_lora_layers = [int(x) for x in em_lora_layers]
        self.em_attn_lora_rank = int(em_attn_lora_rank)
        self.em_attn_lora_alpha = float(em_attn_lora_alpha)
        self.em_mlp_lora_rank = int(em_mlp_lora_rank)
        self.em_mlp_lora_alpha = float(em_mlp_lora_alpha)
        self.em_hard_abstain_guard = bool(em_hard_abstain_guard)
        self.em_native_weights_filename = str(em_native_weights_filename)
        self.em_native_weights_sha256 = str(em_native_weights_sha256)


class Qwen3_5EMNativeV21ForCausalLM(PreTrainedModel):
    """Drop-in v2.1 14-Slot Equivariant Continuous-IQ Qwen3.5-4B Model (ZERO ASCII tables, `byte_equal = True`)."""

    config_class = Qwen3_5EMNativeV21Config

    def __init__(
        self,
        config: Qwen3_5EMNativeV21Config,
        base_model: nn.Module | None = None,
        *,
        tokenizer_for_anchors: Any | None = None,
    ) -> None:
        super().__init__(config)
        if base_model is not None:
            self.qwen_model = base_model
        elif config.base_text_config is not None:
            from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

            self.qwen_model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**config.base_text_config))
        else:
            self.qwen_model = AutoModelForCausalLM.from_pretrained(
                config.base_model_name_or_path,
                revision=config.base_model_revision or None,
                trust_remote_code=True,
            )

        for p in self.qwen_model.parameters():
            p.requires_grad_(False)

        text_cfg = getattr(self.qwen_model.config, "text_config", self.qwen_model.config)
        hidden_size = int(getattr(text_cfg, "hidden_size", 2560))
        dev = next(self.qwen_model.parameters()).device

        # 14 pre-L0 virtual placeholder embeddings (overwritten in-place by L0's 14 equivariant physical tokens!)
        self.virtual_slot_placeholders = nn.Parameter(
            torch.zeros((V21_NUM_SLOTS, hidden_size), dtype=torch.float32, device=dev)
        )

        anchors = extract_semantic_role_anchors(self.qwen_model, tokenizer_for_anchors)
        self.native_kernel_info = inject_v21_native_slot_kernel(
            self.qwen_model,
            stiefel_mode=config.em_stiefel_mode,  # type: ignore[arg-type]
            semantic_role_anchors=anchors,
        )
        self.lora_info = inject_em_conditional_lora(
            self.qwen_model,
            target_layers=config.em_lora_layers,
            attn_rank=config.em_attn_lora_rank,
            attn_alpha=config.em_attn_lora_alpha,
            mlp_rank=config.em_mlp_lora_rank,
            mlp_alpha=config.em_mlp_lora_alpha,
        )

    def get_l0_adapter(self) -> UnifiedL0V21SlotAdapter:
        return self.native_kernel_info["l0_adapter"]

    def get_input_embeddings(self) -> nn.Module:
        return self.qwen_model.get_input_embeddings()

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Pure-text path runs unmodified Qwen3.5 verbatim (`byte_equal = True`, `max_abs_diff = 0.0`)."""
        return self.qwen_model(*args, **kwargs)

    @torch.no_grad()
    def generate(self, *args: Any, **kwargs: Any) -> Any:
        return self.qwen_model.generate(*args, **kwargs)

    @staticmethod
    def build_prompt_segments(
        tokenizer: Any,
        question: str,
        *,
        system_prompt: str = DEFAULT_V21_SYSTEM_PROMPT,
    ) -> tuple[list[int], list[int]]:
        user_msg = f"Observed RF baseband IQ capture:\n<iq_signal>\n{V21_IQ_SENTINEL}\n</iq_signal>\n{question}"
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ]
        try:
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if V21_IQ_SENTINEL not in rendered:
            raise RuntimeError("V21_IQ_SENTINEL missing after apply_chat_template")
        pre_txt, suf_txt = rendered.split(V21_IQ_SENTINEL, 1)
        return (
            list(tokenizer.encode(pre_txt, add_special_tokens=False)),
            list(tokenizer.encode(suf_txt, add_special_tokens=False)),
        )

    def _prepare_iq_tensor(
        self,
        iq_source: np.ndarray | torch.Tensor | str | Path,
        *,
        sample_rate_hz: float | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if isinstance(iq_source, torch.Tensor):
            arr = iq_source.detach().cpu().numpy()
            c64 = pad_or_crop_page(arr, self.config.em_page_samples)
            meta: dict[str, Any] = {"source": "tensor", "sample_rate_hz": sample_rate_hz, "num_samples": int(c64.shape[0])}
        else:
            raw_c, meta = load_iq_capture(iq_source, max_samples=self.config.em_page_samples)
            if sample_rate_hz is not None:
                meta["sample_rate_hz"] = float(sample_rate_hz)
            c64 = pad_or_crop_page(raw_c, self.config.em_page_samples)
        dev = next(self.qwen_model.parameters()).device
        return torch.from_numpy(c64).to(device=dev).unsqueeze(0), meta

    @staticmethod
    def _format_hard_abstain_response(question: str, info_gate: str) -> str:
        """Certifiable deterministic ABSTAIN response when hard physical certificate trips (Dot #91-B)."""
        ql = question.lower()
        if "json" in ql:
            return json.dumps(
                {
                    "info_gate": info_gate,
                    "mode": "UNINFORMATIVE",
                    "cfo_sign": "NONE",
                    "cfo_quad_band": "NONE",
                    "gap_verdict": "NONE",
                    "abstain": True,
                },
                separators=(",", ":"),
            )
        if any("\u4e00" <= ch <= "\u9fff" for ch in question):
            return f"ABSTAIN｜信息不足拒答：信号门控={info_gate}，物理相干度低于可判别门限，拒绝猜测频偏或相位。"
        return f"NO_COHERENCE|{info_gate}|ABSTAIN"

    def forward_em_training_step(
        self,
        iq_batch: torch.Tensor,         # [1, 8192] complex64
        pre_ids: Sequence[int],
        suf_ids: Sequence[int],
        tgt_ids: Sequence[int],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Differentiable single-sample EM forward returning `(logits_sl [n_pred, V], telemetry)`."""
        embed = self.get_input_embeddings()
        dev = next(self.qwen_model.parameters()).device
        model_dtype = next(self.qwen_model.parameters()).dtype

        pre_e = embed(torch.tensor([pre_ids], dtype=torch.long, device=dev)).to(dtype=model_dtype)
        slot_e = self.virtual_slot_placeholders.unsqueeze(0).to(device=dev, dtype=model_dtype)
        suf_e = embed(torch.tensor([suf_ids], dtype=torch.long, device=dev)).to(dtype=model_dtype)
        tgt_e = embed(torch.tensor([tgt_ids[:-1]], dtype=torch.long, device=dev)).to(dtype=model_dtype)

        full_e = torch.cat((pre_e, slot_e, suf_e, tgt_e), dim=1)
        full_len = int(full_e.shape[1])
        n_pre = len(pre_ids)
        prompt_len = n_pre + V21_NUM_SLOTS + len(suf_ids)

        slot_mask = torch.zeros((1, full_len), dtype=torch.bool, device=dev)
        slot_mask[:, n_pre : n_pre + V21_NUM_SLOTS] = True
        lat_mask = build_prefix_latched_mask(slot_mask)
        attn_mask = torch.ones((1, full_len), dtype=torch.long, device=dev)
        pos_ids = torch.arange(full_len, dtype=torch.long, device=dev).unsqueeze(0)

        sess = NativeEMV21Session(
            em_active=True,
            raw_iq=iq_batch.to(device=dev),
            slot_span_mask=slot_mask,
            latched_mask=lat_mask,
            training_mode=True,
        )
        with em_modality_context(lat_mask), v21_em_session_context(sess):
            out = self.qwen_model(
                inputs_embeds=full_e,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                use_cache=False,
                return_dict=True,
            )
            telem = (self.get_l0_adapter()._last_telemetry or [{}])[0]
        logits_sl = out.logits[0, prompt_len - 1 : prompt_len - 1 + len(tgt_ids), :].to(torch.float32)
        return logits_sl, telem

    @torch.no_grad()
    def analyze_iq(
        self,
        tokenizer: Any,
        iq_source: np.ndarray | torch.Tensor | str | Path,
        question: str,
        *,
        sample_rate_hz: float | None = None,
        system_prompt: str = DEFAULT_V21_SYSTEM_PROMPT,
        max_new_tokens: int = 128,
        stop_on_newline: bool = False,
        use_hard_abstain_guard: bool | None = None,
    ) -> dict[str, Any]:
        """End-to-end ZERO-ASCII-TABLE 14-slot native complex-IQ inference API."""
        self.eval()
        iq_t, io_meta = self._prepare_iq_tensor(iq_source, sample_rate_hz=sample_rate_hz)

        # Pre-check physical L0 telemetry & certifiable hard abstain gate (Dot #91-B)
        guard_on = self.config.em_hard_abstain_guard if use_hard_abstain_guard is None else bool(use_hard_abstain_guard)
        l0_ad = self.get_l0_adapter()
        l0_preview = l0_ad.extract_14_slots_from_raw_iq(iq_t)
        telem = dict(l0_preview["telemetry"][0])
        fs = io_meta.get("sample_rate_hz")
        if fs is not None and "cfo_cycles_per_patch" in telem:
            telem["sample_rate_hz"] = float(fs)
            telem["cfo_hz"] = round(float(telem["cfo_cycles_per_patch"]) * float(fs) / 32.0, 2)

        if guard_on and bool(telem.get("hard_abstain_certificate", False)):
            ans = self._format_hard_abstain_response(question, str(telem["info_gate"]))
            return {
                "answer": ans,
                "abstained": True,
                "hard_guarded": True,
                "telemetry": telem,
                "io_meta": io_meta,
            }

        pre_ids, suf_ids = self.build_prompt_segments(tokenizer, question, system_prompt=system_prompt)
        embed = self.get_input_embeddings()
        dev = next(self.qwen_model.parameters()).device
        model_dtype = next(self.qwen_model.parameters()).dtype

        pre_e = embed(torch.tensor([pre_ids], dtype=torch.long, device=dev)).to(dtype=model_dtype)
        slot_e = self.virtual_slot_placeholders.unsqueeze(0).to(device=dev, dtype=model_dtype)
        suf_e = embed(torch.tensor([suf_ids], dtype=torch.long, device=dev)).to(dtype=model_dtype)
        cur_emb = torch.cat((pre_e, slot_e, suf_e), dim=1)
        n_pre = len(pre_ids)

        stop_ids: set[int] = set()
        if getattr(tokenizer, "eos_token_id", None) is not None:
            stop_ids.add(int(tokenizer.eos_token_id))
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            stop_ids.add(im_end)
        if stop_on_newline:
            nl_ids = tokenizer.encode("\n", add_special_tokens=False)
            if len(nl_ids) == 1:
                stop_ids.add(int(nl_ids[0]))

        cached_slots = l0_preview["slot_tokens"].detach()
        gen_ids: list[int] = []
        for _ in range(int(max_new_tokens)):
            seq_len = int(cur_emb.shape[1])
            slot_mask = torch.zeros((1, seq_len), dtype=torch.bool, device=dev)
            slot_mask[:, n_pre : n_pre + V21_NUM_SLOTS] = True
            lat_mask = build_prefix_latched_mask(slot_mask)
            attn_mask = torch.ones((1, seq_len), dtype=torch.long, device=dev)
            pos_ids = torch.arange(seq_len, dtype=torch.long, device=dev).unsqueeze(0)

            sess = NativeEMV21Session(
                em_active=True,
                raw_iq=None,
                precomputed_slot_tokens=cached_slots,
                slot_span_mask=slot_mask,
                latched_mask=lat_mask,
                training_mode=False,
            )
            with em_modality_context(lat_mask), v21_em_session_context(sess):
                try:
                    out = self.qwen_model(
                        inputs_embeds=cur_emb,
                        attention_mask=attn_mask,
                        position_ids=pos_ids,
                        use_cache=False,
                        logits_to_keep=1,
                        return_dict=True,
                    )
                except TypeError:
                    out = self.qwen_model(
                        inputs_embeds=cur_emb,
                        attention_mask=attn_mask,
                        position_ids=pos_ids,
                        use_cache=False,
                        return_dict=True,
                    )
            logits = out.logits[0, -1, :].to(torch.float32)
            nxt = int(torch.argmax(logits).item())
            if nxt in stop_ids:
                break
            gen_ids.append(nxt)
            nxt_e = embed(torch.tensor([[nxt]], dtype=torch.long, device=dev)).to(dtype=model_dtype)
            cur_emb = torch.cat((cur_emb, nxt_e), dim=1)

        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return {
            "answer": text,
            "abstained": "ABSTAIN" in text.upper(),
            "hard_guarded": False,
            "telemetry": telem,
            "io_meta": io_meta,
        }

    def export_native_state_dict(self) -> dict[str, torch.Tensor]:
        """Export pure inference weights (virtual placeholders + L0 14-slot kernel + conditional LoRA)."""
        sd: dict[str, torch.Tensor] = {
            "virtual_slot_placeholders": self.virtual_slot_placeholders.detach().cpu().to(torch.float32).contiguous()
        }
        l0_ad = self.get_l0_adapter()
        for name, t in l0_ad.state_dict().items():
            if name.startswith("native_gdn."):
                continue
            sd[f"l0_adapter.{name}"] = t.detach().cpu().to(torch.float32).contiguous()
        for k, v in extract_em_adapter_state_dict(self.qwen_model).items():
            sd[f"lora.{k}"] = v.detach().cpu().to(torch.float32).contiguous()
        return sd

    def load_native_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        dev = next(self.qwen_model.parameters()).device
        self.virtual_slot_placeholders.data.copy_(sd["virtual_slot_placeholders"].to(device=dev, dtype=torch.float32))
        l0_ad = self.get_l0_adapter()
        l0_sub = {k[len("l0_adapter."):]: v.to(device=dev) for k, v in sd.items() if k.startswith("l0_adapter.")}
        l0_ad.load_state_dict(l0_sub, strict=False)
        lora_sub = {k[len("lora."):]: v for k, v in sd.items() if k.startswith("lora.")}
        if lora_sub:
            load_em_adapter_state_dict(self.qwen_model, lora_sub)

    def save_em_native(self, save_directory: str | Path) -> dict[str, Any]:
        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        sd = self.export_native_state_dict()
        sha = hash_adapter_state_dict(sd)
        fname = self.config.em_native_weights_filename or "em_native_v21.safetensors"
        wpath = out_dir / fname
        if _HAS_SAFETENSORS and fname.endswith(".safetensors"):
            safetensors_save_file(sd, str(wpath))
        else:
            if fname.endswith(".safetensors"):
                fname = fname[:-len(".safetensors")] + ".pt"
                wpath = out_dir / fname
            torch.save(sd, wpath)

        self.config.em_native_weights_filename = fname
        self.config.em_native_weights_sha256 = sha
        self.config.auto_map = {
            "AutoConfig": "modeling_qwen3_5_em_native_v21.Qwen3_5EMNativeV21Config",
            "AutoModelForCausalLM": "modeling_qwen3_5_em_native_v21.Qwen3_5EMNativeV21ForCausalLM",
        }
        self.config.save_pretrained(out_dir)
        return {
            "save_dir": str(out_dir),
            "weights_file": fname,
            "sha256": sha,
            "num_tensors": len(sd),
            "total_params": sum(int(t.numel()) for t in sd.values()),
        }

    @classmethod
    def from_em_pretrained(
        cls,
        pretrained_dir: str | Path,
        *,
        base_model: nn.Module | None = None,
        verify_sha256: bool = True,
        **kwargs: Any,
    ) -> "Qwen3_5EMNativeV21ForCausalLM":
        pdir = Path(pretrained_dir)
        cfg = Qwen3_5EMNativeV21Config.from_pretrained(pdir)
        model = cls(cfg, base_model=base_model)
        wpath = pdir / cfg.em_native_weights_filename
        if wpath.suffix == ".safetensors" and _HAS_SAFETENSORS:
            sd = safetensors_load_file(str(wpath), device="cpu")
        else:
            sd = torch.load(wpath, map_location="cpu", weights_only=True)
        if verify_sha256 and cfg.em_native_weights_sha256:
            got = hash_adapter_state_dict(sd)
            if got != cfg.em_native_weights_sha256:
                raise ValueError(f"v2.1 SHA-256 mismatch: expected {cfg.em_native_weights_sha256}, got {got}")
        model.load_native_state_dict(sd)
        return model
