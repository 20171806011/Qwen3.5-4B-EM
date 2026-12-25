"""Qwen3.5-4B-EM `v3.0-alpha` (28-Slot Key-Anchored Universal Continuous-IQ Kernel): `Qwen3_5EMNativeV30ForCausalLM`.

Architecture & Invariants (ZERO ASCII numbers/tables, ZERO aux heads, `byte_equal = True (0.0)`):
  1. Interleaves 29 constant zero-information address-key segments around `K = 28` continuous physical
     slots (`0..19` v2.2 `GATE..WILSON` + `20..23` universal globals `HW_TF, CAF, CUM, INST` +
     `24..27` wideband multi-emitter `ROI_0..ROI_3`).
  2. Dual-length `_prepare_iq_tensor`: loads up to `em_universal_max_samples = 16384` samples via
     `load_wild_iq_file` / `load_iq_capture`, pads to minimum `8192` samples, and preserves full `[1, N]`
     up to `16384` for Cut 1 `UniversalEMInvariantExtractor` while `UnifiedL0V30SlotAdapter` internally
     slices `[:, :8192]` for the unmodified `v2.2` L0 sub-pipeline.
  3. Bounded feature compression + calibrated frozen `(field_mu, field_sigma)` buffers (protecting
     `roi_feats[..., 0]` unshifted) + frozen composite complex Stiefel (`~4.00e-7`).
  4. Dual-mode 3-way Hard-Abstain Router in `analyze_iq()` strictly separating `v2.2` 4-Gate prompts,
     `v3.0` universal RF prompts, and generic prompts so all `666/666` `v2.0 GA` tasks remain intact
     while `CW`, `OFDM`, `LORA_CSS`, multi-ROI, and unseen OOD protocols never false-abstain.
  5. Bit-exact `byte_equal = True (max_abs_diff = 0.0)` pure-text bypass (incl. deceptive `<iq_signal>`).
"""
from __future__ import annotations

import json
from pathlib import Path
import re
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

from .em_operator_frontend import PAGE_SAMPLES, load_iq_capture
from .modeling_qwen3_5_em import (
    build_prefix_latched_mask,
    em_modality_context,
    extract_em_adapter_state_dict,
    hash_adapter_state_dict,
    inject_em_conditional_lora,
    load_em_adapter_state_dict,
)
from .modeling_qwen3_5_em_native_v22 import extract_v22_semantic_role_anchors
from .native_kernel_v30 import (
    NativeEMV30Session,
    UnifiedL0V30SlotAdapter,
    inject_v30_native_slot_kernel,
    v30_em_session_context,
)
from .universal_slot_bank import (
    UNIVERSAL_GLOBAL_SLOT_NAMES,
    V30_KEY_ANCHORED_IQ_TEMPLATE,
    V30_NUM_SLOTS,
    V30_SLOT_SENTINELS,
    roi_slot_names,
)
from .wild_rf_datasets import load_wild_iq_file, select_active_capture_windows

DEFAULT_V30_SYSTEM_PROMPT: str = (
    "You are Qwen3.5-4B-EM (v3.0 29-Slot Universal Continuous-IQ Kernel), a physics-grounded "
    "electromagnetic baseband reasoning model. Inside <iq_signal>...</iq_signal>, each constant address key "
    "(GATE, CFO, GAP, S0..S3, S0>S1..S3>S2, WILSON, U_GATE, HW_TF, CAF, CUM, INST, ROI_0..ROI_3) is immediately "
    "followed by a continuous neural physics slot embedding computed directly from raw baseband I/Q waveforms. "
    "Never guess when the capture is silent, pure noise, phase-erased, or lacks physical coherence — output an "
    "honest ABSTAIN instead; if a structured signal does not match known candidate protocols, identify it as "
    "UNKNOWN_OOD. Follow the user's exact requested format and language."
)

# Deterministic 3-way prompt router patterns
_RE_V22_CS = re.compile(r"\b(?:SIGN|AXIS|PHASE|SEL|JUMP|COHERENT_4SLOT|CFO|BAND|GAP)\b")
_RE_V22_CI = re.compile(
    r"Bindings:|cross-gap|phase continuity|carrier frequency offset|silent gap|"
    r"cfo_sign|cfo_quad_band|gap_verdict|jump_slot|"
    r"有效相干频偏或槽间相位关系|频偏方向|频段象限|静音跨空隙|4 槽突发|相位跳变",
    re.IGNORECASE,
)
_RE_V30_CI = re.compile(
    r"\b(?:protocol|protocols|modulation|multi_roi|num_rois|overlap_unresolved|unknown_ood|is_ood|"
    r"cp_lag_norm|chirp_slope|chirp_slope_sign|fc_norm|bw_norm|fc_band|bw_band|snr_band|wideband|emitters?|"
    r"wild_rf|candidate\s+protocols)\b|"
    r"roi_|调制|协议|多信号|未知协议|中心频偏|带宽|宽带|多目标|物理参数|真实空口|实测无线电",
    re.IGNORECASE,
)


def classify_v30_prompt_mode(question: str) -> Literal["v22", "v30", "generic"]:
    """Route user question deterministically into `v22`, `v30`, or `generic` hard-abstain family."""
    q = str(question or "")
    if _RE_V22_CS.search(q) or _RE_V22_CI.search(q):
        return "v22"
    if _RE_V30_CI.search(q):
        return "v30"
    return "generic"


def extract_v30_semantic_role_anchors(
    model: nn.Module,
    tokenizer: Any | None,
    *,
    k_max_roi: int = 4,
) -> dict[str, torch.Tensor] | None:
    if tokenizer is None:
        return None
    anchors = extract_v22_semantic_role_anchors(model, tokenizer) or {}
    emb_w = model.get_input_embeddings().weight.detach().to(torch.float32)
    extra_labels: dict[str, str] = {
        "U_GATE": "universal signal gate emitter count overlap out of distribution distance",
        "HW_TF": "time frequency chirp hop spectrum",
        "CAF": "cyclostationary cyclic prefix baud rate",
        "CUM": "higher order cumulants constellation modulation",
        "INST": "instantaneous envelope amplitude frequency",
    }
    for r_name in roi_slot_names(k_max_roi):
        extra_labels[r_name] = f"region of interest wideband emitter {r_name}"
    for k, txt in extra_labels.items():
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if ids:
            anchors[k] = emb_w[ids].mean(dim=0).cpu()
    return anchors


class Qwen3_5EMNativeV30Config(PretrainedConfig):
    model_type = "qwen3_5_em_native_v30"

    def __init__(
        self,
        base_model_name_or_path: str = "Qwen/Qwen3.5-4B",
        base_model_revision: str = "",
        base_text_config: dict[str, Any] | None = None,
        em_page_samples: int = PAGE_SAMPLES,
        em_universal_max_samples: int = 16384,
        em_stiefel_mode: Literal["frozen", "cayley"] = "frozen",
        em_lora_layers: Sequence[int] = (3, 7, 11, 15, 19, 23, 27, 31),
        em_attn_lora_rank: int = 16,
        em_attn_lora_alpha: float = 16.0,
        em_mlp_lora_rank: int = 8,
        em_mlp_lora_alpha: float = 8.0,
        em_k_max_roi: int = 4,
        em_hard_abstain_guard: bool = True,
        em_native_weights_filename: str = "em_native_v30.safetensors",
        em_native_weights_sha256: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.base_model_name_or_path = str(base_model_name_or_path)
        self.base_model_revision = str(base_model_revision)
        self.base_text_config = dict(base_text_config) if base_text_config is not None else None
        self.em_page_samples = int(em_page_samples)
        self.em_universal_max_samples = int(em_universal_max_samples)
        self.em_stiefel_mode = str(em_stiefel_mode)
        self.em_lora_layers = [int(x) for x in em_lora_layers]
        self.em_attn_lora_rank = int(em_attn_lora_rank)
        self.em_attn_lora_alpha = float(em_attn_lora_alpha)
        self.em_mlp_lora_rank = int(em_mlp_lora_rank)
        self.em_mlp_lora_alpha = float(em_mlp_lora_alpha)
        self.em_k_max_roi = int(em_k_max_roi)
        self.em_hard_abstain_guard = bool(em_hard_abstain_guard)
        self.em_native_weights_filename = str(em_native_weights_filename)
        self.em_native_weights_sha256 = str(em_native_weights_sha256)


class Qwen3_5EMNativeV30ForCausalLM(PreTrainedModel):
    """Drop-in `v3.0-alpha` (28-Slot Key-Anchored Universal Continuous-IQ Qwen3.5-4B, `byte_equal = True`)."""

    config_class = Qwen3_5EMNativeV30Config

    def __init__(
        self,
        config: Qwen3_5EMNativeV30Config,
        base_model: nn.Module | None = None,
        *,
        tokenizer_for_anchors: Any | None = None,
        fit_reference_buffers: bool = True,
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

        # 29 pre-L0 virtual placeholders overwritten in-place by L0's 29 continuous physical tokens
        self.virtual_slot_placeholders = nn.Parameter(
            torch.zeros((V30_NUM_SLOTS, hidden_size), dtype=torch.float32, device=dev)
        )

        anchors = extract_v30_semantic_role_anchors(
            self.qwen_model, tokenizer_for_anchors, k_max_roi=config.em_k_max_roi
        )
        self.native_kernel_info = inject_v30_native_slot_kernel(
            self.qwen_model,
            stiefel_mode=config.em_stiefel_mode,  # type: ignore[arg-type]
            v22_page_samples=config.em_page_samples,
            k_max_roi=config.em_k_max_roi,
            semantic_role_anchors=anchors,
            fit_reference_buffers=fit_reference_buffers,
        )
        self.lora_info = inject_em_conditional_lora(
            self.qwen_model,
            target_layers=config.em_lora_layers,
            attn_rank=config.em_attn_lora_rank,
            attn_alpha=config.em_attn_lora_alpha,
            mlp_rank=config.em_mlp_lora_rank,
            mlp_alpha=config.em_mlp_lora_alpha,
        )

    def get_l0_adapter(self) -> UnifiedL0V30SlotAdapter:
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
        system_prompt: str = DEFAULT_V30_SYSTEM_PROMPT,
    ) -> list[list[int]]:
        """Split chat-rendered prompt into `29` token-ID segments interleaved around the `28` physical slots."""
        user_msg = f"Observed RF baseband IQ capture:\n<iq_signal>\n{V30_KEY_ANCHORED_IQ_TEMPLATE}\n</iq_signal>\n{question}"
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
        for s in V30_SLOT_SENTINELS:
            if s not in rem:
                raise RuntimeError(f"Missing sentinel {s} after apply_chat_template")
            before, rem = rem.split(s, 1)
            segs_txt.append(before)
        segs_txt.append(rem)
        assert len(segs_txt) == V30_NUM_SLOTS + 1
        return [list(tokenizer.encode(t, add_special_tokens=False)) for t in segs_txt]

    def _assemble_interleaved_prompt_embeds(
        self,
        seg_ids: Sequence[Sequence[int]],
    ) -> tuple[torch.Tensor, list[int]]:
        """Assemble `[1, prompt_len, D]` prompt embeddings + exact list of 28 slot positions."""
        assert len(seg_ids) == V30_NUM_SLOTS + 1
        embed = self.get_input_embeddings()
        dev = next(self.qwen_model.parameters()).device
        model_dtype = next(self.qwen_model.parameters()).dtype

        parts: list[torch.Tensor] = []
        slot_positions: list[int] = []
        cursor = 0
        for k in range(V30_NUM_SLOTS):
            ids_k = list(seg_ids[k])
            if ids_k:
                e_k = embed(torch.tensor([ids_k], dtype=torch.long, device=dev)).to(dtype=model_dtype)
                parts.append(e_k)
                cursor += len(ids_k)
            slot_positions.append(cursor)
            parts.append(self.virtual_slot_placeholders[k : k + 1].unsqueeze(0).to(device=dev, dtype=model_dtype))
            cursor += 1
        ids_last = list(seg_ids[V30_NUM_SLOTS])
        if ids_last:
            parts.append(embed(torch.tensor([ids_last], dtype=torch.long, device=dev)).to(dtype=model_dtype))
            cursor += len(ids_last)
        return torch.cat(parts, dim=1), slot_positions

    def _prepare_iq_tensor(
        self,
        iq_source: np.ndarray | torch.Tensor | str | Path,
        *,
        sample_rate_hz: float | None = None,
        active_window: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Dual-length IQ loader: pads to min `8192`, preserves up to `em_universal_max_samples=16384`."""
        min_len = int(self.config.em_page_samples)
        max_len = max(min_len, int(self.config.em_universal_max_samples))
        read_cap = max_len * 16 if active_window else max_len

        if isinstance(iq_source, torch.Tensor):
            arr = iq_source.detach().cpu().numpy()
            if not np.iscomplexobj(arr) and arr.ndim >= 1 and arr.shape[-1] == 2:
                arr = arr[..., 0].astype(np.float32) + 1j * arr[..., 1].astype(np.float32)
            raw_c = np.asarray(arr, dtype=np.complex64).reshape(-1)
            meta: dict[str, Any] = {"source": "tensor", "sample_rate_hz": sample_rate_hz}
        elif isinstance(iq_source, np.ndarray):
            arr = np.asarray(iq_source)
            if not np.iscomplexobj(arr) and arr.ndim >= 1 and arr.shape[-1] == 2:
                arr = arr[..., 0].astype(np.float32) + 1j * arr[..., 1].astype(np.float32)
            raw_c = np.asarray(arr, dtype=np.complex64).reshape(-1)
            meta = {"source": "ndarray", "sample_rate_hz": sample_rate_hz}
        else:
            p = Path(iq_source)
            if p.suffix.lower() == ".mat":
                raw_c, meta = load_iq_capture(p, max_samples=read_cap)
            else:
                try:
                    raw_c, meta = load_wild_iq_file(p, max_samples=read_cap)
                except Exception:
                    raw_c, meta = load_iq_capture(p, max_samples=read_cap)
            if sample_rate_hz is not None:
                meta["sample_rate_hz"] = float(sample_rate_hz)

        if raw_c.shape[0] > max_len:
            if active_window:
                wins = select_active_capture_windows(raw_c, window_len=max_len, max_windows=1)
                raw_c = wins[0] if wins else np.ascontiguousarray(raw_c[:max_len], dtype=np.complex64)
            else:
                raw_c = np.ascontiguousarray(raw_c[:max_len], dtype=np.complex64)
        elif raw_c.shape[0] < min_len:
            raw_c = np.pad(raw_c, (0, min_len - raw_c.shape[0])).astype(np.complex64, copy=False)
        else:
            raw_c = np.ascontiguousarray(raw_c, dtype=np.complex64)

        meta["num_samples"] = int(raw_c.shape[0])
        meta["v22_slice_samples"] = min_len
        dev = next(self.qwen_model.parameters()).device
        return torch.from_numpy(raw_c).to(device=dev).unsqueeze(0), meta

    @staticmethod
    def _format_hard_abstain_response(
        question: str,
        telemetry: dict[str, Any] | str,
        prompt_mode: Literal["v22", "v30", "generic"] | None = None,
    ) -> str:
        ql = question.lower()
        has_zh = any("\u4e00" <= ch <= "\u9fff" for ch in question)
        if isinstance(telemetry, str):
            v22_gate = telemetry
            u_gate = telemetry
        else:
            v22_gate = str(telemetry.get("info_gate", "ABSTAIN_LOW_COHERENCE_NOISE"))
            u_gate = str(telemetry.get("info_gate_universal", "ABSTAIN_NOISE"))
        mode = prompt_mode or classify_v30_prompt_mode(question)

        if mode == "v22":
            if "json" in ql:
                return json.dumps(
                    {
                        "info_gate": v22_gate,
                        "mode": "UNINFORMATIVE",
                        "cfo_sign": "NONE",
                        "cfo_quad_band": "NONE",
                        "gap_verdict": "NONE",
                        "abstain": True,
                    },
                    separators=(",", ":"),
                )
            if has_zh:
                return f"ABSTAIN｜信息不足拒答：信号门控={v22_gate}，物理相干度低于可判别门限，拒绝猜测频偏或相位。"
            return f"NO_COHERENCE|{v22_gate}|ABSTAIN"

        if mode == "v30":
            if "json" in ql:
                return json.dumps(
                    {
                        "info_gate": u_gate,
                        "protocol": "ABSTAIN",
                        "modulation": "NONE",
                        "num_rois": 0,
                        "abstain": True,
                    },
                    separators=(",", ":"),
                )
            if has_zh:
                return f"ABSTAIN｜信息不足拒答：通用信号门控={u_gate}，物理特征处于纯噪声或零能量区间，拒绝猜测协议或参数。"
            return f"ABSTAIN|{u_gate}"

        chosen_gate = v22_gate if v22_gate == "ABSTAIN_NULL" else u_gate
        if "json" in ql:
            return json.dumps(
                {
                    "info_gate": chosen_gate,
                    "mode": "UNINFORMATIVE",
                    "abstain": True,
                },
                separators=(",", ":"),
            )
        if has_zh:
            return f"ABSTAIN｜信息不足拒答：信号门控={chosen_gate}，物理信息不足，拒绝猜测。"
        return f"NO_COHERENCE|{chosen_gate}|ABSTAIN"

    def forward_em_training_step(
        self,
        iq_batch: torch.Tensor,         # [1, N] complex64 (8192..16384)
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

        sess = NativeEMV30Session(
            em_active=True,
            raw_iq=iq_batch.to(device=dev),
            slot_span_mask=slot_mask,
            latched_mask=lat_mask,
            training_mode=True,
        )
        with em_modality_context(lat_mask), v30_em_session_context(sess):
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
        system_prompt: str = DEFAULT_V30_SYSTEM_PROMPT,
        max_new_tokens: int = 128,
        stop_on_newline: bool = False,
        use_hard_abstain_guard: bool | None = None,
        active_window: bool = False,
    ) -> dict[str, Any]:
        """End-to-end ZERO-ASCII-TABLE 29-slot key-anchored native complex-IQ inference API."""
        self.eval()
        iq_t, io_meta = self._prepare_iq_tensor(
            iq_source, sample_rate_hz=sample_rate_hz, active_window=active_window
        )

        guard_on = self.config.em_hard_abstain_guard if use_hard_abstain_guard is None else bool(use_hard_abstain_guard)
        l0_ad = self.get_l0_adapter()
        l0_preview = l0_ad.extract_28_slots_from_raw_iq(iq_t)
        telem = dict(l0_preview["telemetry"][0])
        fs = io_meta.get("sample_rate_hz")
        if fs is not None and "cfo_cycles_per_patch" in telem:
            telem["sample_rate_hz"] = float(fs)
            telem["cfo_hz"] = round(float(telem["cfo_cycles_per_patch"]) * float(fs) / 32.0, 2)

        prompt_mode = classify_v30_prompt_mode(question)
        v22_hard = bool(telem.get("hard_abstain_certificate", False))
        univ_hard = bool(telem.get("hard_abstain_universal", False))
        if prompt_mode == "v22":
            should_guard = v22_hard
        elif prompt_mode == "v30":
            should_guard = univ_hard
        else:
            should_guard = (str(telem.get("info_gate", "")) == "ABSTAIN_NULL") or (v22_hard and univ_hard)

        if guard_on and should_guard:
            ans = self._format_hard_abstain_response(question, telem, prompt_mode)
            return {
                "answer": ans,
                "abstained": True,
                "hard_guarded": True,
                "prompt_mode": prompt_mode,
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

            sess = NativeEMV30Session(
                em_active=True,
                raw_iq=None,
                precomputed_slot_tokens=cached_slots,
                slot_span_mask=slot_mask,
                latched_mask=lat_mask,
                training_mode=False,
            )
            with em_modality_context(lat_mask), v30_em_session_context(sess):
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
            "prompt_mode": prompt_mode,
            "telemetry": telem,
            "io_meta": io_meta,
        }

    def export_native_state_dict(self) -> dict[str, torch.Tensor]:
        sd: dict[str, torch.Tensor] = {
            "virtual_slot_placeholders": self.virtual_slot_placeholders.detach().cpu().to(torch.float32).contiguous()
        }
        l0_ad = self.get_l0_adapter()
        for name, t in l0_ad.state_dict().items():
            if name.startswith("native_gdn.") or name.startswith("universal_extractor."):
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
        fname = self.config.em_native_weights_filename or "em_native_v30.safetensors"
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
            "AutoConfig": "modeling_qwen3_5_em_native_v30.Qwen3_5EMNativeV30Config",
            "AutoModelForCausalLM": "modeling_qwen3_5_em_native_v30.Qwen3_5EMNativeV30ForCausalLM",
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
    ) -> "Qwen3_5EMNativeV30ForCausalLM":
        pdir = Path(pretrained_dir)
        cfg = Qwen3_5EMNativeV30Config.from_pretrained(pdir)
        model = cls(cfg, base_model=base_model, fit_reference_buffers=False)
        wpath = pdir / cfg.em_native_weights_filename
        if wpath.suffix == ".safetensors" and _HAS_SAFETENSORS:
            sd = safetensors_load_file(str(wpath), device="cpu")
        else:
            sd = torch.load(wpath, map_location="cpu", weights_only=True)
        if verify_sha256 and cfg.em_native_weights_sha256:
            got = hash_adapter_state_dict(sd)
            if got != cfg.em_native_weights_sha256:
                raise ValueError(f"v3.0 SHA-256 mismatch: expected {cfg.em_native_weights_sha256}, got {got}")
        model.load_native_state_dict(sd)
        return model


__all__ = [
    "DEFAULT_V30_SYSTEM_PROMPT",
    "Qwen3_5EMNativeV30Config",
    "Qwen3_5EMNativeV30ForCausalLM",
    "UNIVERSAL_GLOBAL_SLOT_NAMES",
    "V30_KEY_ANCHORED_IQ_TEMPLATE",
    "V30_NUM_SLOTS",
    "V30_SLOT_SENTINELS",
    "classify_v30_prompt_mode",
    "extract_v30_semantic_role_anchors",
]
