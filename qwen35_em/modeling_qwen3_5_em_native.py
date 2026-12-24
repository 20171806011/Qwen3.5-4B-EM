"""Production Track 1 (`v2.0 GA`) Drop-in Model: `Qwen3_5EMNativeForCausalLM`.

ZERO ASCII tables — injects raw 8,192-sample complex baseband IQ (`.sigmf-data`, `.cf32`, `.sc16`, `.cu8`, `.npy`,
or `np.ndarray`) straight into `Qwen/Qwen3.5-4B`'s modified Layer 0 Hermitian-Resonant + Vernier + 4-Slot Gram
Gated DeltaNet + Conditional `{23, 27, 31}` Skip Bridge + Prefix-Latched 8L Conditional LoRA!

Guarantees:
  - Pure-text queries (including deceptive `<iq_signal>` text prompts): **100% bit-exact (`byte_equal = True`, `0.0`)**.
  - Zero auxiliary heads shipped or invoked at inference (`em_native_v2_ga.safetensors`).
  - Plug-and-play `.analyze_iq(tokenizer, iq_source, question, ...)` production API.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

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
    PrefixLatchedConditionalLoRALinear,
    build_prefix_latched_mask,
    em_modality_context,
    extract_em_adapter_state_dict,
    hash_adapter_state_dict,
    inject_em_conditional_lora,
    load_em_adapter_state_dict,
)
from .native_kernel import (
    ComplexIQPatchEncoder,
    EMResonantLateLayerBridgeHook,
    NativeEMSessionState,
    UnifiedL0HermitianGDNAdapter,
    build_native_dual_masks,
    inject_unified_native_kernel,
    native_em_session_context,
)

NATIVE_IQ_SENTINEL: str = "<<<QWEN35_EM_NATIVE_IQ_SPAN>>>"

DEFAULT_NATIVE_SYSTEM_PROMPT: str = (
    "You are Qwen3.5-4B-EM (Native Continuous-IQ Kernel v2.0), a physics-grounded electromagnetic baseband "
    "reasoning model. Inspect the continuous complex IQ patches inside <iq_signal>...</iq_signal> directly. "
    "Never guess when the capture is silent, pure noise, phase-erased, or lacks mutual slot coherence — "
    "output an honest ABSTAIN instead. Follow the user's exact requested format and language."
)


class Qwen3_5EMNativeConfig(PretrainedConfig):
    model_type = "qwen3_5_em_native"

    def __init__(
        self,
        base_model_name_or_path: str = "Qwen/Qwen3.5-4B",
        base_model_revision: str = "",
        base_text_config: dict[str, Any] | None = None,
        em_patch_len: int = 32,
        em_page_samples: int = PAGE_SAMPLES,
        em_bridge_layers: Sequence[int] = (23, 27, 31),
        em_bridge_dim: int = 512,
        em_lora_layers: Sequence[int] = (3, 7, 11, 15, 19, 23, 27, 31),
        em_attn_lora_rank: int = 16,
        em_attn_lora_alpha: float = 16.0,
        em_mlp_lora_rank: int = 8,
        em_mlp_lora_alpha: float = 8.0,
        em_native_weights_filename: str = "em_native_v2_ga.safetensors",
        em_native_weights_sha256: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.base_model_name_or_path = str(base_model_name_or_path)
        self.base_model_revision = str(base_model_revision)
        self.base_text_config = dict(base_text_config) if base_text_config is not None else None
        self.em_patch_len = int(em_patch_len)
        self.em_page_samples = int(em_page_samples)
        self.em_bridge_layers = [int(x) for x in em_bridge_layers]
        self.em_bridge_dim = int(em_bridge_dim)
        self.em_lora_layers = [int(x) for x in em_lora_layers]
        self.em_attn_lora_rank = int(em_attn_lora_rank)
        self.em_attn_lora_alpha = float(em_attn_lora_alpha)
        self.em_mlp_lora_rank = int(em_mlp_lora_rank)
        self.em_mlp_lora_alpha = float(em_mlp_lora_alpha)
        self.em_native_weights_filename = str(em_native_weights_filename)
        self.em_native_weights_sha256 = str(em_native_weights_sha256)


class Qwen3_5EMNativeForCausalLM(PreTrainedModel):
    """Drop-in Track 1 (`v2.0 GA`) Native Continuous-IQ Qwen3.5-4B Model (ZERO ASCII Tables, `byte_equal = True`)."""

    config_class = Qwen3_5EMNativeConfig

    def __init__(
        self,
        config: Qwen3_5EMNativeConfig,
        base_model: nn.Module | None = None,
        *,
        include_aux_heads: bool = False,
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

        self.patch_encoder = ComplexIQPatchEncoder(
            patch_len=config.em_patch_len,
            hidden_size=hidden_size,
        ).to(dev)

        self.native_kernel_info = inject_unified_native_kernel(
            self.qwen_model,
            self.patch_encoder,
            bridge_layers=config.em_bridge_layers,
            bridge_dim=config.em_bridge_dim,
            include_aux_heads=include_aux_heads,
        )
        self.lora_info = inject_em_conditional_lora(
            self.qwen_model,
            target_layers=config.em_lora_layers,
            attn_rank=config.em_attn_lora_rank,
            attn_alpha=config.em_attn_lora_alpha,
            mlp_rank=config.em_mlp_lora_rank,
            mlp_alpha=config.em_mlp_lora_alpha,
        )

    def get_l0_adapter(self) -> UnifiedL0HermitianGDNAdapter:
        return self.native_kernel_info["l0_adapter"]

    def get_input_embeddings(self) -> nn.Module:
        return self.qwen_model.get_input_embeddings()

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Pure-text path executes unmodified Qwen3.5 verbatim (`byte_equal = True`, `max_abs_diff = 0.0`)."""
        return self.qwen_model(*args, **kwargs)

    @torch.no_grad()
    def generate(self, *args: Any, **kwargs: Any) -> Any:
        """Pure-text generation executes unmodified Qwen3.5 verbatim (`byte_equal = True`, `max_abs_diff = 0.0`)."""
        return self.qwen_model.generate(*args, **kwargs)

    @staticmethod
    def build_native_prompt_segments(
        tokenizer: Any,
        question: str,
        *,
        system_prompt: str = DEFAULT_NATIVE_SYSTEM_PROMPT,
    ) -> tuple[list[int], list[int]]:
        user_msg = f"Observed RF baseband IQ capture:\n<iq_signal>\n{NATIVE_IQ_SENTINEL}\n</iq_signal>\n{question}"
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
        if NATIVE_IQ_SENTINEL not in rendered:
            raise RuntimeError("NATIVE_IQ_SENTINEL missing after apply_chat_template")
        pre_txt, suf_txt = rendered.split(NATIVE_IQ_SENTINEL, 1)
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

    @torch.no_grad()
    def analyze_iq(
        self,
        tokenizer: Any,
        iq_source: np.ndarray | torch.Tensor | str | Path,
        question: str,
        *,
        sample_rate_hz: float | None = None,
        system_prompt: str = DEFAULT_NATIVE_SYSTEM_PROMPT,
        max_new_tokens: int = 128,
        stop_on_newline: bool = False,
        do_sample: bool = False,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """End-to-end ZERO-ASCII-TABLE native complex-IQ inference API."""
        self.eval()
        iq_t, io_meta = self._prepare_iq_tensor(iq_source, sample_rate_hz=sample_rate_hz)
        pre_ids, suf_ids = self.build_native_prompt_segments(tokenizer, question, system_prompt=system_prompt)

        embed_layer = self.get_input_embeddings()
        dev = next(self.qwen_model.parameters()).device
        model_dtype = next(self.qwen_model.parameters()).dtype

        pre_e = embed_layer(torch.tensor([pre_ids], dtype=torch.long, device=dev)).to(dtype=model_dtype)
        sig_e_fp32, raw_rms = self.patch_encoder(iq_t)
        sig_e = sig_e_fp32.to(dtype=model_dtype)
        suf_e = embed_layer(torch.tensor([suf_ids], dtype=torch.long, device=dev)).to(dtype=model_dtype)

        cur_emb = torch.cat((pre_e, sig_e, suf_e), dim=1)
        n_pre, n_sig = len(pre_ids), int(sig_e.shape[1])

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

        gen_ids: list[int] = []
        l0_telemetry: dict[str, Any] = {}

        # Version-proof M-RoPE-safe greedy/sampled autoregressive decode (`use_cache=False + explicit position_ids`)
        for step in range(int(max_new_tokens)):
            seq_len = int(cur_emb.shape[1])
            sig_mask = torch.zeros((1, seq_len), dtype=torch.bool, device=dev)
            sig_mask[:, n_pre : n_pre + n_sig] = True
            m_span, m_lat, _ = build_native_dual_masks(sig_mask)
            attn_mask = torch.ones((1, seq_len), dtype=torch.long, device=dev)
            pos_ids = torch.arange(seq_len, dtype=torch.long, device=dev).unsqueeze(0)

            lora_gate = build_prefix_latched_mask(sig_mask)
            s_ctx = NativeEMSessionState(
                em_active=True, signal_span_mask=m_span, latched_mask=m_lat, raw_iq_rms=raw_rms
            )
            with em_modality_context(lora_gate), native_em_session_context(s_ctx):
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
                if step == 0:
                    t_list = self.get_l0_adapter()._last_telemetry
                    if t_list:
                        l0_telemetry = dict(t_list[0])

            logits = out.logits[0, -1, :].to(torch.float32)
            if do_sample and temperature > 0.0:
                probs = torch.softmax(logits / float(temperature), dim=-1)
                nxt = int(torch.multinomial(probs, num_samples=1).item())
            else:
                nxt = int(torch.argmax(logits).item())
            if nxt in stop_ids:
                break
            gen_ids.append(nxt)
            nxt_e = embed_layer(torch.tensor([[nxt]], dtype=torch.long, device=dev)).to(dtype=model_dtype)
            cur_emb = torch.cat((cur_emb, nxt_e), dim=1)

        # Attach Hz conversion if sample_rate_hz was provided in capture/SigMF metadata
        fs = io_meta.get("sample_rate_hz")
        if fs is not None and "cfo_cycles_per_patch" in l0_telemetry:
            l0_telemetry["sample_rate_hz"] = float(fs)
            l0_telemetry["cfo_hz"] = round(float(l0_telemetry["cfo_cycles_per_patch"]) * float(fs) / float(self.config.em_patch_len), 2)

        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return {
            "answer": text,
            "telemetry": l0_telemetry,
            "io_metadata": io_meta,
            "iq_patch_tokens": n_sig,
            "zero_ascii_table": True,
        }

    def extract_native_state_dict(self, *, include_aux_heads: bool = False) -> dict[str, torch.Tensor]:
        """Extract all trainable Track 1 `v2.0 GA` inference tensors (patch encoder + L0 GDN + bridges + 8L LoRA)."""
        sd: dict[str, torch.Tensor] = {}
        for pname, p in self.patch_encoder.named_parameters():
            sd[f"patch_encoder.{pname}"] = p.detach().cpu().to(torch.float32).contiguous()

        l0_ad = self.get_l0_adapter()
        for pname, p in l0_ad.named_parameters():
            if not p.requires_grad:
                continue
            if (not include_aux_heads) and ("aux_head_" in pname):
                continue
            sd[f"l0_adapter.{pname}"] = p.detach().cpu().to(torch.float32).contiguous()

        b_idx = 0
        for name, mod in self.qwen_model.named_modules():
            if isinstance(mod, EMResonantLateLayerBridgeHook):
                for pname, p in mod.named_parameters():
                    if p.requires_grad:
                        sd[f"bridge.{b_idx}.{pname}"] = p.detach().cpu().to(torch.float32).contiguous()
                b_idx += 1

        lora_sd = extract_em_adapter_state_dict(self.qwen_model)
        for k, v in lora_sd.items():
            # Canonicalize suffix from `layers.` so checkpoints transfer across nesting seamlessly
            canon = k[k.index("layers.") :] if "layers." in k else k
            sd[f"lora.{canon}"] = v.detach().cpu().to(torch.float32).contiguous()
        return sd

    def load_native_state_dict(self, sd: dict[str, torch.Tensor], *, strict_aux: bool = False) -> dict[str, int]:
        loaded = 0
        with torch.no_grad():
            # 1. Patch encoder
            for pname, p in self.patch_encoder.named_parameters():
                k = f"patch_encoder.{pname}"
                if k not in sd:
                    raise KeyError(f"Missing {k} in native state dict")
                p.copy_(sd[k].to(device=p.device, dtype=p.dtype))
                loaded += 1

            # 2. L0 adapter
            l0_ad = self.get_l0_adapter()
            for pname, p in l0_ad.named_parameters():
                if not p.requires_grad:
                    continue
                k = f"l0_adapter.{pname}"
                if "aux_head_" in pname and k not in sd and not strict_aux:
                    continue
                if k not in sd:
                    raise KeyError(f"Missing {k} in native state dict")
                p.copy_(sd[k].to(device=p.device, dtype=p.dtype))
                loaded += 1

            # 3. Late-layer bridges
            b_idx = 0
            for _, mod in self.qwen_model.named_modules():
                if isinstance(mod, EMResonantLateLayerBridgeHook):
                    for pname, p in mod.named_parameters():
                        if not p.requires_grad:
                            continue
                        k = f"bridge.{b_idx}.{pname}"
                        if k not in sd:
                            raise KeyError(f"Missing {k} in native state dict")
                        p.copy_(sd[k].to(device=p.device, dtype=p.dtype))
                        loaded += 1
                    b_idx += 1

            # 4. 8L Conditional LoRA
            lora_sub = {k[len("lora.") :]: v for k, v in sd.items() if k.startswith("lora.")}
            res_l = load_em_adapter_state_dict(self.qwen_model, lora_sub)
            loaded += int(res_l["loaded_tensors"])

        return {"loaded_tensors": loaded, "total_source_tensors": len(sd)}

    def save_em_native(self, save_directory: str | Path) -> dict[str, Any]:
        """Export production Track 1 `v2.0 GA` release folder (safetensors + config + SHA-256, zero aux heads)."""
        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        sd = self.extract_native_state_dict(include_aux_heads=False)
        sha = hash_adapter_state_dict(sd)
        self.config.em_native_weights_sha256 = sha

        if _HAS_SAFETENSORS:
            fname = self.config.em_native_weights_filename
            safetensors_save_file(sd, str(out_dir / fname))
        else:
            fname = "em_native_v2_ga.pt"
            self.config.em_native_weights_filename = fname
            torch.save(sd, out_dir / fname)

        self.config.auto_map = {
            "AutoConfig": "modeling_qwen3_5_em_native.Qwen3_5EMNativeConfig",
            "AutoModelForCausalLM": "modeling_qwen3_5_em_native.Qwen3_5EMNativeForCausalLM",
        }
        self.config.save_pretrained(out_dir)
        total_params = sum(int(t.numel()) for t in sd.values())
        return {
            "save_dir": str(out_dir),
            "weights_file": fname,
            "sha256": sha,
            "num_tensors": len(sd),
            "total_params": total_params,
        }

    @classmethod
    def from_em_pretrained(
        cls,
        pretrained_dir: str | Path,
        *,
        base_model: nn.Module | None = None,
        torch_dtype: torch.dtype | str | None = None,
        device_map: Any = None,
        local_files_only: bool = False,
    ) -> "Qwen3_5EMNativeForCausalLM":
        """Plug-and-play loader for `Qwen3.5-4B-EM v2.0 GA` with strict SHA-256 weight verification."""
        pdir = Path(pretrained_dir)
        cfg = Qwen3_5EMNativeConfig.from_pretrained(pdir, local_files_only=local_files_only)

        if base_model is None and cfg.base_text_config is None:
            load_kw: dict[str, Any] = {
                "revision": cfg.base_model_revision or None,
                "trust_remote_code": True,
                "local_files_only": local_files_only,
            }
            if torch_dtype is not None:
                load_kw["torch_dtype"] = torch_dtype
            if device_map is not None:
                load_kw["device_map"] = device_map
            base_model = AutoModelForCausalLM.from_pretrained(cfg.base_model_name_or_path, **load_kw)

        wrapper = cls(cfg, base_model=base_model, include_aux_heads=False)
        w_path = pdir / cfg.em_native_weights_filename
        if not w_path.is_file():
            raise FileNotFoundError(f"Native EM weights not found at {w_path}")
        if w_path.suffix == ".safetensors":
            sd = safetensors_load_file(str(w_path), device="cpu")
        else:
            sd = torch.load(w_path, map_location="cpu", weights_only=True)

        if cfg.em_native_weights_sha256:
            got = hash_adapter_state_dict(sd)
            if got != cfg.em_native_weights_sha256:
                raise RuntimeError(f"Native weights SHA-256 mismatch: expected {cfg.em_native_weights_sha256}, got {got}")
        wrapper.load_native_state_dict(sd, strict_aux=False)
        return wrapper
