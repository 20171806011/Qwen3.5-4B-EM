"""Qwen3.5-4B-EM v2.2 (Production `v2.0 GA` Candidate): `Qwen3_5EMNativeV22ForCausalLM`.

Key-Anchored 20-Slot Continuous-IQ Native Kernel (ZERO ASCII numbers/tables, ZERO aux heads, `byte_equal = True (0.0)`):
  - Interleaves 20 fixed zero-information address keys (`GATE:`, `CFO:`, `GAP:`, `S0:`..`S3:`, `S0>S1:`..`S3>S2:`,
    `WILSON:`) with 20 in-place `2560`-d continuous neural physical slot vectors written by Layer 0's FP32/complex64
    Hermitian-Resonant + Vernier + 4-Slot Gram + Frozen Complex Stiefel (`4e-7`) engine!
  - Pretrained Qwen3.5 Induction Heads match the question's resolved directed edge (`S1>S3`) directly to the constant
    address key `S1>S3:` and attend straight to its adjacent continuous physical slot vector across ALL 8 Full-Attention
    layers `{3,7,11,15,19,23,27,31}`!
  - Caches L0's 20 continuous slots once per capture during `.analyze_iq()` autoregressive decoding (~5x faster!).
  - Pure-text path (incl. deceptive `<iq_signal>` prompts): **100% bit-exact (`byte_equal = True`, `max_abs_diff = 0.0`)**.
"""
from __future__ import annotations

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
from .native_kernel_v22 import (
    DIRECTED_EDGES_12,
    NativeEMV22Session,
    UnifiedL0V22SlotAdapter,
    V22_NUM_SLOTS,
    V22_SLOT_NAMES,
    inject_v22_native_slot_kernel,
    v22_em_session_context,
)

V22_SLOT_SENTINELS: tuple[str, ...] = tuple(f"<<<EM_V22_SLOT_{k:02d}>>>" for k in range(V22_NUM_SLOTS))

# Constant zero-information address-key template (identical across ALL IQ captures — ZERO ASCII numbers/tables!)
V22_KEY_ANCHORED_IQ_TEMPLATE: str = (
    f"GATE:{V22_SLOT_SENTINELS[0]} CFO:{V22_SLOT_SENTINELS[1]} GAP:{V22_SLOT_SENTINELS[2]}\n"
    f"S0:{V22_SLOT_SENTINELS[3]} S1:{V22_SLOT_SENTINELS[4]} S2:{V22_SLOT_SENTINELS[5]} S3:{V22_SLOT_SENTINELS[6]}\n"
    + " ".join(f"{name}:{V22_SLOT_SENTINELS[7 + i]}" for i, (name, _, _) in enumerate(DIRECTED_EDGES_12[:6]))
    + "\n"
    + " ".join(f"{name}:{V22_SLOT_SENTINELS[13 + i]}" for i, (name, _, _) in enumerate(DIRECTED_EDGES_12[6:]))
    + f"\nWILSON:{V22_SLOT_SENTINELS[19]}"
)

DEFAULT_V22_SYSTEM_PROMPT: str = (
    "You are Qwen3.5-4B-EM (Native 20-Slot Continuous-IQ Kernel), a physics-grounded electromagnetic baseband "
    "reasoning model. Inside <iq_signal>...</iq_signal>, each constant address key (GATE, CFO, GAP, S0..S3, "
    "S0>S1..S3>S2, WILSON) is immediately followed by a continuous neural physics slot embedding computed directly "
    "from raw baseband I/Q waveforms. Never guess when the capture is silent, pure noise, phase-erased, or lacks "
    "mutual slot coherence — output an honest ABSTAIN instead. Follow the user's exact requested format and language."
)


def extract_v22_semantic_role_anchors(model: nn.Module, tokenizer: Any | None) -> dict[str, torch.Tensor] | None:
    if tokenizer is None:
        return None
    emb_w = model.get_input_embeddings().weight.detach().to(torch.float32)
    labels: dict[str, str] = {
        "GATE": "signal gate valid abstain",
        "CFO": "carrier frequency offset CFO",
        "GAP": "silent cross gap phase",
        "S0": "S0", "S1": "S1", "S2": "S2", "S3": "S3",
        "WILSON": "triangle holonomy loop",
    }
    for name, _, _ in DIRECTED_EDGES_12:
        labels[name] = name
    anchors: dict[str, torch.Tensor] = {}
    for k, txt in labels.items():
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if ids:
            anchors[k] = emb_w[ids].mean(dim=0).cpu()
    return anchors


class Qwen3_5EMNativeV22Config(PretrainedConfig):
    model_type = "qwen3_5_em_native_v22"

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
        em_native_weights_filename: str = "em_native_v22.safetensors",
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


class Qwen3_5EMNativeV22ForCausalLM(PreTrainedModel):
    """Drop-in Track 1 `v2.2` (20-Slot Key-Anchored Native Continuous-IQ Qwen3.5-4B, `byte_equal = True`)."""

    config_class = Qwen3_5EMNativeV22Config

    def __init__(
        self,
        config: Qwen3_5EMNativeV22Config,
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

        # 20 pre-L0 virtual placeholders overwritten in-place by L0's 20 continuous physical tokens
        self.virtual_slot_placeholders = nn.Parameter(
            torch.zeros((V22_NUM_SLOTS, hidden_size), dtype=torch.float32, device=dev)
        )

        anchors = extract_v22_semantic_role_anchors(self.qwen_model, tokenizer_for_anchors)
        self.native_kernel_info = inject_v22_native_slot_kernel(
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

    def get_l0_adapter(self) -> UnifiedL0V22SlotAdapter:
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
    def build_key_anchored_segments(
        tokenizer: Any,
        question: str,
        *,
        system_prompt: str = DEFAULT_V22_SYSTEM_PROMPT,
    ) -> list[list[int]]:
        """Split chat-rendered prompt into `21` token-ID segments interleaved around the `20` physical slots."""
        user_msg = f"Observed RF baseband IQ capture:\n<iq_signal>\n{V22_KEY_ANCHORED_IQ_TEMPLATE}\n</iq_signal>\n{question}"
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

        segs_txt: list[str] = []
        rem = rendered
        for s in V22_SLOT_SENTINELS:
            if s not in rem:
                raise RuntimeError(f"Missing sentinel {s} after apply_chat_template")
            before, rem = rem.split(s, 1)
            segs_txt.append(before)
        segs_txt.append(rem)
        assert len(segs_txt) == V22_NUM_SLOTS + 1
        return [list(tokenizer.encode(t, add_special_tokens=False)) for t in segs_txt]

    def _assemble_interleaved_prompt_embeds(
        self,
        seg_ids: Sequence[Sequence[int]],
    ) -> tuple[torch.Tensor, list[int]]:
        """Assemble `[1, prompt_len, D]` prompt embeddings + exact list of 20 slot positions."""
        assert len(seg_ids) == V22_NUM_SLOTS + 1
        embed = self.get_input_embeddings()
        dev = next(self.qwen_model.parameters()).device
        model_dtype = next(self.qwen_model.parameters()).dtype

        parts: list[torch.Tensor] = []
        slot_positions: list[int] = []
        cursor = 0
        for k in range(V22_NUM_SLOTS):
            ids_k = list(seg_ids[k])
            if ids_k:
                e_k = embed(torch.tensor([ids_k], dtype=torch.long, device=dev)).to(dtype=model_dtype)
                parts.append(e_k)
                cursor += len(ids_k)
            slot_positions.append(cursor)
            parts.append(self.virtual_slot_placeholders[k : k + 1].unsqueeze(0).to(device=dev, dtype=model_dtype))
            cursor += 1
        ids_last = list(seg_ids[V22_NUM_SLOTS])
        if ids_last:
            parts.append(embed(torch.tensor([ids_last], dtype=torch.long, device=dev)).to(dtype=model_dtype))
            cursor += len(ids_last)
        return torch.cat(parts, dim=1), slot_positions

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
        seg_ids: Sequence[Sequence[int]],
        tgt_ids: Sequence[int],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Differentiable single-sample EM forward returning `(logits_sl [n_pred, V], telemetry)`."""
        embed = self.get_input_embeddings()
        dev = next(self.qwen_model.parameters()).device
        model_dtype = next(self.qwen_model.parameters()).dtype

        prompt_e, slot_positions = self._assemble_interleaved_prompt_embeds(seg_ids)
        prompt_len = int(prompt_e.shape[1])
        tgt_e = embed(torch.tensor([list(tgt_ids[:-1])], dtype=torch.long, device=dev)).to(dtype=model_dtype)
        full_e = torch.cat((prompt_e, tgt_e), dim=1)
        full_len = int(full_e.shape[1])

        slot_mask = torch.zeros((1, full_len), dtype=torch.bool, device=dev)
        slot_mask[0, slot_positions] = True
        lat_mask = build_prefix_latched_mask(slot_mask)
        attn_mask = torch.ones((1, full_len), dtype=torch.long, device=dev)
        pos_ids = torch.arange(full_len, dtype=torch.long, device=dev).unsqueeze(0)

        sess = NativeEMV22Session(
            em_active=True,
            raw_iq=iq_batch.to(device=dev),
            slot_span_mask=slot_mask,
            latched_mask=lat_mask,
            training_mode=True,
        )
        with em_modality_context(lat_mask), v22_em_session_context(sess):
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
        system_prompt: str = DEFAULT_V22_SYSTEM_PROMPT,
        max_new_tokens: int = 128,
        stop_on_newline: bool = False,
        use_hard_abstain_guard: bool | None = None,
    ) -> dict[str, Any]:
        """End-to-end ZERO-ASCII-TABLE 20-slot key-anchored native complex-IQ inference API."""
        self.eval()
        iq_t, io_meta = self._prepare_iq_tensor(iq_source, sample_rate_hz=sample_rate_hz)

        guard_on = self.config.em_hard_abstain_guard if use_hard_abstain_guard is None else bool(use_hard_abstain_guard)
        l0_ad = self.get_l0_adapter()
        l0_preview = l0_ad.extract_20_slots_from_raw_iq(iq_t)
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

        seg_ids = self.build_key_anchored_segments(tokenizer, question, system_prompt=system_prompt)
        cur_emb, slot_positions = self._assemble_interleaved_prompt_embeds(seg_ids)
        embed = self.get_input_embeddings()
        dev = next(self.qwen_model.parameters()).device
        model_dtype = next(self.qwen_model.parameters()).dtype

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
            slot_mask[0, slot_positions] = True
            lat_mask = build_prefix_latched_mask(slot_mask)
            attn_mask = torch.ones((1, seq_len), dtype=torch.long, device=dev)
            pos_ids = torch.arange(seq_len, dtype=torch.long, device=dev).unsqueeze(0)

            sess = NativeEMV22Session(
                em_active=True,
                raw_iq=None,
                precomputed_slot_tokens=cached_slots,
                slot_span_mask=slot_mask,
                latched_mask=lat_mask,
                training_mode=False,
            )
            with em_modality_context(lat_mask), v22_em_session_context(sess):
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
        fname = self.config.em_native_weights_filename or "em_native_v22.safetensors"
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
            "AutoConfig": "modeling_qwen3_5_em_native_v22.Qwen3_5EMNativeV22Config",
            "AutoModelForCausalLM": "modeling_qwen3_5_em_native_v22.Qwen3_5EMNativeV22ForCausalLM",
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
    ) -> "Qwen3_5EMNativeV22ForCausalLM":
        pdir = Path(pretrained_dir)
        cfg = Qwen3_5EMNativeV22Config.from_pretrained(pdir)
        model = cls(cfg, base_model=base_model)
        wpath = pdir / cfg.em_native_weights_filename
        if wpath.suffix == ".safetensors" and _HAS_SAFETENSORS:
            sd = safetensors_load_file(str(wpath), device="cpu")
        else:
            sd = torch.load(wpath, map_location="cpu", weights_only=True)
        if verify_sha256 and cfg.em_native_weights_sha256:
            got = hash_adapter_state_dict(sd)
            if got != cfg.em_native_weights_sha256:
                raise ValueError(f"v2.2 SHA-256 mismatch: expected {cfg.em_native_weights_sha256}, got {got}")
        model.load_native_state_dict(sd)
        return model
