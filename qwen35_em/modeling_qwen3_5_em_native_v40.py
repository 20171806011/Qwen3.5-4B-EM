"""Qwen3.5-4B-EM `v4.0` (33-Slot Key-Anchored Streaming Universal Native Kernel): `Qwen3_5EMNativeV40ForCausalLM`.

Full Constructive Architecture (Dot #94 & Dot #95: C1–C4):
  1. Interleaves 34 constant zero-information address-key segments around `K = 33` continuous physical
     slots:
       - `0..19`:  exact `v2.2` coherent core (`GATE, CFO, GAP, S0..S3, S0>S1..S3>S2, WILSON`)
       - `20..28`: exact `v3.0` universal bank (`U_GATE, HW_TF, CAF, CUM, INST, ROI_0..ROI_3`)
       - `29..32`: new `v4.0` thin-QR orthogonal-complement slots (`STREAM_GDN`, `DECONF_COH`,
                   `SEP_CERT`, `CONF_CERT`)
  2. Arbitrary-length `_prepare_iq_tensor`: supports up to `em_stream_max_samples = 131072` (configurable
     to `10^7+`) in strict `O(N)` time and `O(1)` state memory via C1 `MultiScaleStreamingComplexGDN`,
     while preserving exact `16384` universal slice and `8192` `v2.2` coherent slice.
  3. 1:1 Warm-Start Remapper (`load_v30_warm_start_into_v40`) from `Qwen3.5-4B-EM v3.0 GA` with
     automatic post-load thin-QR re-orthogonalization of Slots `29..32` against Slots `0..28`.
  4. Optional capture-level `HierarchicalMondrianConformalCalibrator` persisted bit-for-bit alongside
     SHA-256-verified `em_native_v40.safetensors`.
  5. Strict `byte_equal = True (max_abs_diff = 0.0)` pure-text bypass (incl. deceptive `<iq_signal>`).
"""
from __future__ import annotations

from contextvars import ContextVar
import hashlib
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
from .hierarchical_conformal_v40 import HierarchicalMondrianConformalCalibrator
from .modeling_qwen3_5_em import (
    build_prefix_latched_mask,
    em_modality_context,
    extract_em_adapter_state_dict,
    hash_adapter_state_dict,
    inject_em_conditional_lora,
    load_em_adapter_state_dict,
)
from .modeling_qwen3_5_em_native_v30 import (
    Qwen3_5EMNativeV30ForCausalLM,
    _RE_V22_CI,
    _RE_V22_CS,
    _RE_V30_CI,
    classify_v30_prompt_mode,
    extract_v30_semantic_role_anchors,
)
from .native_kernel_v40 import (
    NativeEMV40Session,
    UnifiedL0V40SlotAdapter,
    V40_KEY_ANCHORED_IQ_TEMPLATE,
    V40_NUM_SLOTS,
    V40_SLOT_NAMES,
    V40_SLOT_SENTINELS,
    inject_v40_native_slot_kernel,
    v40_em_session_context,
)
from .universal_slot_bank import V30_NUM_SLOTS
from .wild_rf_datasets import load_wild_iq_file, select_active_capture_windows

DEFAULT_V40_SYSTEM_PROMPT: str = (
    "You are Qwen3.5-4B-EM (v4.0 33-Slot Streaming Universal Continuous-IQ Kernel), a physics-grounded "
    "electromagnetic baseband reasoning model. Inside <iq_signal>...</iq_signal>, each constant address key "
    "(GATE, CFO, GAP, S0..S3, S0>S1..S3>S2, WILSON, U_GATE, HW_TF, CAF, CUM, INST, ROI_0..ROI_3, "
    "STREAM_GDN, DECONF_COH, SEP_CERT, CONF_CERT) is immediately followed by a continuous neural physics slot "
    "embedding computed directly from raw baseband I/Q waveforms. Never guess when the capture is silent, "
    "pure noise, phase-erased, or lacks physical coherence — output an honest ABSTAIN; when two emitters "
    "collide unidentifiably report OVERLAP_UNIDENTIFIABLE; when a modulation super-family is calibrated but "
    "leaf sample count is insufficient report FAMILY_OK_LEAF_UNRESOLVED; if outside all calibrated families "
    "report UNKNOWN_OOD. Follow the user's exact requested format and language."
)


_RE_V40_OVERLAP_CI = re.compile(
    r"\b(?:SEP_CERT|RESOLVED_2SRC|OVERLAP_UNIDENTIFIABLE|SINGLE_OR_MISMATCH|overlap_status|sep_status|two_source|two-source)\b",
    re.IGNORECASE,
)
_RE_V40_UNIV_CI = re.compile(
    r"\b(?:STREAM_GDN|DECONF_COH|CONF_CERT|FAMILY_AND_LEAF_CALIBRATED|FAMILY_OK_LEAF_UNRESOLVED|"
    r"NO_FAMILY_ACCEPTED_OOD|macro_burst|duty_band|late_burst|w_cum4|quant_c4_ok|wl_verdict|"
    r"super_family|best_family|best_leaf|conf_status|conformal)\b",
    re.IGNORECASE,
)


_IN_FROM_EM_PRETRAINED: ContextVar[bool] = ContextVar("_IN_FROM_EM_PRETRAINED", default=False)


def classify_v40_prompt_mode(question: str) -> Literal["v22", "v30", "v40_overlap", "generic"]:
    """Route user question deterministically into `v40_overlap`, `v30`, `v22`, or `generic`."""
    q = str(question or "")
    if _RE_V40_OVERLAP_CI.search(q):
        return "v40_overlap"
    if _RE_V40_UNIV_CI.search(q) or _RE_V30_CI.search(q):
        return "v30"
    if _RE_V22_CS.search(q) or _RE_V22_CI.search(q):
        return "v22"
    return "generic"


def extract_v40_semantic_role_anchors(
    model: nn.Module,
    tokenizer: Any | None,
    *,
    k_max_roi: int = 4,
) -> dict[str, torch.Tensor] | None:
    if tokenizer is None:
        return None
    anchors = extract_v30_semantic_role_anchors(model, tokenizer, k_max_roi=k_max_roi) or {}
    emb_w = model.get_input_embeddings().weight.detach().to(torch.float32)
    extra_v40: dict[str, str] = {
        "STREAM_GDN": "multi scale streaming complex state persistence macro burst duration",
        "DECONF_COH": "hardware deconfounded cyclic spectral coherence quantization imbalance",
        "SEP_CERT": "two source overlap separation conditioning unidentifiable collision certificate",
        "CONF_CERT": "hierarchical mondrian conformal calibration super family leaf coverage ood",
    }
    for k, txt in extra_v40.items():
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if ids:
            anchors[k] = emb_w[ids].mean(dim=0).cpu()
    return anchors


class Qwen3_5EMNativeV40Config(PretrainedConfig):
    model_type = "qwen3_5_em_native_v40"

    def __init__(
        self,
        base_model_name_or_path: str = "Qwen/Qwen3.5-4B",
        base_model_revision: str = "",
        base_text_config: dict[str, Any] | None = None,
        em_page_samples: int = PAGE_SAMPLES,
        em_universal_max_samples: int = 16384,
        em_stream_max_samples: int = 131072,
        em_stream_split_samples: int = 16384,
        em_stiefel_mode: Literal["frozen", "cayley"] = "frozen",
        em_lora_layers: Sequence[int] = (3, 7, 11, 15, 19, 23, 27, 31),
        em_attn_lora_rank: int = 16,
        em_attn_lora_alpha: float = 16.0,
        em_mlp_lora_rank: int = 8,
        em_mlp_lora_alpha: float = 8.0,
        em_k_max_roi: int = 4,
        em_hard_abstain_guard: bool = True,
        em_native_weights_filename: str = "em_native_v40.safetensors",
        em_native_weights_sha256: str = "",
        em_conformal_calibrator_filename: str = "",
        em_conformal_calibrator_sha256: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.base_model_name_or_path = str(base_model_name_or_path)
        self.base_model_revision = str(base_model_revision)
        self.base_text_config = dict(base_text_config) if base_text_config is not None else None
        self.em_page_samples = int(em_page_samples)
        self.em_universal_max_samples = int(em_universal_max_samples)
        self.em_stream_max_samples = int(em_stream_max_samples)
        self.em_stream_split_samples = max(2, int(em_stream_split_samples))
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
        self.em_conformal_calibrator_filename = str(em_conformal_calibrator_filename)
        self.em_conformal_calibrator_sha256 = str(em_conformal_calibrator_sha256)


class Qwen3_5EMNativeV40ForCausalLM(PreTrainedModel):
    """Drop-in `v4.0` (33-Slot Streaming Universal Continuous-IQ Qwen3.5-4B, `byte_equal = True`)."""

    config_class = Qwen3_5EMNativeV40Config

    def __init__(
        self,
        config: Qwen3_5EMNativeV40Config,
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
            if getattr(p.device, "type", "") == "meta":
                raise RuntimeError(
                    "Qwen3_5EMNativeV40ForCausalLM detected weights offloaded to 'meta' device; "
                    "use single-device placement or multi-GPU device_map without meta/disk offload."
                )
            p.requires_grad_(False)

        text_cfg = getattr(self.qwen_model.config, "text_config", self.qwen_model.config)
        hidden_size = int(getattr(text_cfg, "hidden_size", 2560))
        dev = self._get_embed_device()

        # 33 pre-L0 virtual placeholders overwritten in-place by L0's 33 continuous physical tokens
        self.virtual_slot_placeholders = nn.Parameter(
            torch.zeros((V40_NUM_SLOTS, hidden_size), dtype=torch.float32, device=dev)
        )

        anchors = extract_v40_semantic_role_anchors(
            self.qwen_model, tokenizer_for_anchors, k_max_roi=config.em_k_max_roi
        )
        self.native_kernel_info = inject_v40_native_slot_kernel(
            self.qwen_model,
            stiefel_mode=config.em_stiefel_mode,  # type: ignore[arg-type]
            v22_page_samples=config.em_page_samples,
            universal_max_samples=config.em_universal_max_samples,
            stream_split_samples=int(getattr(config, "em_stream_split_samples", 16384)),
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

    def get_l0_adapter(self) -> UnifiedL0V40SlotAdapter:
        return self.native_kernel_info["l0_adapter"]

    def attach_conformal_calibrator(self, calibrator: HierarchicalMondrianConformalCalibrator | None) -> None:
        self.get_l0_adapter().attach_conformal_calibrator(calibrator)

    def get_input_embeddings(self) -> nn.Module:
        return self.qwen_model.get_input_embeddings()

    def _get_embed_device(self) -> torch.device:
        embed = self.get_input_embeddings()
        if embed is not None:
            for p in embed.parameters():
                if getattr(p.device, "type", "") != "meta":
                    return p.device
        for p in self.qwen_model.parameters():
            if getattr(p.device, "type", "") != "meta":
                return p.device
        raise RuntimeError(
            "Qwen3_5EMNativeV40ForCausalLM has no materialized non-meta parameters; "
            "avoid meta/disk offloading in device_map."
        )

    def _get_embed_dtype(self) -> torch.dtype:
        embed = self.get_input_embeddings()
        if embed is not None:
            for p in embed.parameters():
                if getattr(p.device, "type", "") != "meta":
                    return p.dtype
        for p in self.qwen_model.parameters():
            if getattr(p.device, "type", "") != "meta":
                return p.dtype
        raise RuntimeError(
            "Qwen3_5EMNativeV40ForCausalLM has no materialized non-meta parameters; "
            "avoid meta/disk offloading in device_map."
        )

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
        system_prompt: str = DEFAULT_V40_SYSTEM_PROMPT,
    ) -> list[list[int]]:
        """Split chat-rendered prompt into `34` token-ID segments interleaved around the `33` physical slots."""
        user_msg = f"Observed RF baseband IQ capture:\n<iq_signal>\n{V40_KEY_ANCHORED_IQ_TEMPLATE}\n</iq_signal>\n{question}"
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
        for s in V40_SLOT_SENTINELS:
            if s not in rem:
                raise RuntimeError(f"Missing sentinel {s} after apply_chat_template")
            before, rem = rem.split(s, 1)
            segs_txt.append(before)
        segs_txt.append(rem)
        assert len(segs_txt) == V40_NUM_SLOTS + 1
        return [list(tokenizer.encode(t, add_special_tokens=False)) for t in segs_txt]

    def _assemble_interleaved_prompt_embeds(
        self,
        seg_ids: Sequence[Sequence[int]],
    ) -> tuple[torch.Tensor, list[int]]:
        """Assemble `[1, prompt_len, D]` prompt embeddings + exact list of 33 slot positions."""
        assert len(seg_ids) == V40_NUM_SLOTS + 1
        embed = self.get_input_embeddings()
        dev = self._get_embed_device()
        model_dtype = self._get_embed_dtype()

        parts: list[torch.Tensor] = []
        slot_positions: list[int] = []
        cursor = 0
        for k in range(V40_NUM_SLOTS):
            ids_k = list(seg_ids[k])
            if ids_k:
                e_k = embed(torch.tensor([ids_k], dtype=torch.long, device=dev)).to(dtype=model_dtype)
                parts.append(e_k)
                cursor += len(ids_k)
            slot_positions.append(cursor)
            parts.append(self.virtual_slot_placeholders[k : k + 1].unsqueeze(0).to(device=dev, dtype=model_dtype))
            cursor += 1
        ids_last = list(seg_ids[V40_NUM_SLOTS])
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
        """Arbitrary-length streaming IQ loader: pads to min `8192`, streams up to `em_stream_max_samples`."""
        min_len = int(self.config.em_page_samples)
        stream_cap = max(min_len, int(self.config.em_universal_max_samples), int(self.config.em_stream_max_samples))
        read_cap = stream_cap * 4 if active_window else stream_cap

        if isinstance(iq_source, torch.Tensor):
            arr = iq_source.detach().resolve_conj().cpu().numpy()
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

        orig_len = int(raw_c.shape[0])
        truncated = bool(orig_len > stream_cap)
        if raw_c.shape[0] > stream_cap:
            if active_window:
                wins = select_active_capture_windows(raw_c, window_len=stream_cap, max_windows=1)
                raw_c = wins[0] if wins else np.ascontiguousarray(raw_c[:stream_cap], dtype=np.complex64)
            else:
                raw_c = np.ascontiguousarray(raw_c[:stream_cap], dtype=np.complex64)
        elif raw_c.shape[0] < min_len:
            raw_c = np.pad(raw_c, (0, min_len - raw_c.shape[0])).astype(np.complex64, copy=False)
        else:
            raw_c = np.ascontiguousarray(raw_c, dtype=np.complex64)

        meta["original_num_samples"] = orig_len
        meta["truncated"] = truncated
        meta["num_samples"] = int(raw_c.shape[0])
        meta["v22_slice_samples"] = min_len
        meta["universal_slice_samples"] = min(int(raw_c.shape[0]), int(self.config.em_universal_max_samples))
        fmt_tag = str(
            meta.get("sigmf_datatype") or meta.get("datatype") or meta.get("sample_format") or meta.get("format") or ""
        ).strip().lower()
        if not fmt_tag and not isinstance(iq_source, (torch.Tensor, np.ndarray)):
            fmt_tag = Path(iq_source).suffix.lower().lstrip(".")
        inferred_delta: float | None = None
        if fmt_tag in ("cu8", "u8", "rtlsdr"):
            inferred_delta = 1.0 / 127.5
        elif fmt_tag in ("ci8", "ci8_le", "cs8", "i8"):
            inferred_delta = 1.0 / 128.0
        elif fmt_tag in ("sc16", "cs16", "ci16", "ci16_le", "ci16_be", "sc16_be", "int16", "ri16", "ri16_le", "ri16_be"):
            inferred_delta = 1.0 / 32768.0
        elif fmt_tag in ("ci32", "ci32_le", "sc32", "cs32", "ci32_be", "sc32_be"):
            inferred_delta = 1.0 / 2147483648.0
        elif fmt_tag in ("wav", "wav_iq"):
            afmt = meta.get("audio_fmt")
            if afmt == 3:
                inferred_delta = None
            else:
                bps = meta.get("bits_per_sample")
                if bps == 8:
                    inferred_delta = 1.0 / 128.0
                elif bps == 16:
                    inferred_delta = 1.0 / 32768.0
                elif bps == 24:
                    inferred_delta = 1.0 / 8388608.0
                elif bps == 32:
                    inferred_delta = 1.0 / 2147483648.0
        if inferred_delta is not None:
            meta["inferred_delta_step"] = float(inferred_delta)
        dev = self._get_embed_device()
        return torch.from_numpy(raw_c).to(device=dev).unsqueeze(0), meta

    def forward_em_training_step(
        self,
        iq_batch: torch.Tensor,         # [1, N] complex64 (8192..131072+)
        seg_ids: Sequence[Sequence[int]],
        tgt_ids: Sequence[int],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Differentiable single-sample EM forward returning `(logits_sl [n_pred, V], telemetry)`."""
        embed = self.get_input_embeddings()
        dev = self._get_embed_device()
        model_dtype = self._get_embed_dtype()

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

        sess = NativeEMV40Session(
            em_active=True,
            raw_iq=iq_batch.to(device=dev),
            slot_span_mask=slot_mask,
            latched_mask=lat_mask,
            training_mode=True,
        )
        with em_modality_context(lat_mask), v40_em_session_context(sess):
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

    @staticmethod
    def _format_hard_abstain_response(
        question: str,
        telemetry: dict[str, Any] | str,
        prompt_mode: Literal["v22", "v30", "v40_overlap", "generic"] | None = None,
    ) -> str:
        mode = prompt_mode or classify_v40_prompt_mode(question)
        if mode == "v40_overlap":
            if "json" in question.lower():
                return json.dumps(
                    {"sep_status": "SINGLE_OR_MISMATCH", "identifiable": False, "abstain": True},
                    separators=(",", ":"),
                )
            return "SEP_STATUS=SINGLE_OR_MISMATCH|IDENTIFIABLE=false"
        return Qwen3_5EMNativeV30ForCausalLM._format_hard_abstain_response(
            question, telemetry, prompt_mode=mode
        )

    @torch.no_grad()
    def analyze_iq(
        self,
        tokenizer: Any,
        iq_source: np.ndarray | torch.Tensor | str | Path,
        question: str,
        *,
        sample_rate_hz: float | None = None,
        delta_step: float | None = None,
        system_prompt: str = DEFAULT_V40_SYSTEM_PROMPT,
        max_new_tokens: int = 128,
        stop_on_newline: bool = False,
        use_hard_abstain_guard: bool | None = None,
        active_window: bool = False,
    ) -> dict[str, Any]:
        """End-to-end ZERO-ASCII-TABLE 33-slot key-anchored streaming native complex-IQ inference API."""
        self.eval()
        iq_t, io_meta = self._prepare_iq_tensor(
            iq_source, sample_rate_hz=sample_rate_hz, active_window=active_window
        )
        eff_delta = float(delta_step) if delta_step is not None else io_meta.get("inferred_delta_step")
        if eff_delta is not None:
            io_meta["effective_delta_step"] = float(eff_delta)

        guard_on = self.config.em_hard_abstain_guard if use_hard_abstain_guard is None else bool(use_hard_abstain_guard)
        l0_ad = self.get_l0_adapter()
        l0_preview = l0_ad.extract_33_slots_from_raw_iq(iq_t, delta_step=eff_delta)
        telem = dict(l0_preview["telemetry"][0])
        fs = io_meta.get("sample_rate_hz")
        if fs is not None and "cfo_cycles_per_patch" in telem:
            telem["sample_rate_hz"] = float(fs)
            telem["cfo_hz"] = round(float(telem["cfo_cycles_per_patch"]) * float(fs) / 32.0, 2)

        prompt_mode = classify_v40_prompt_mode(question)
        v22_hard = bool(telem.get("hard_abstain_certificate", False))
        univ_hard = bool(telem.get("hard_abstain_universal", False))
        is_true_null = (str(telem.get("info_gate", "")) == "ABSTAIN_NULL") or (
            str(telem.get("info_gate_universal", "")) == "ABSTAIN_NULL"
        )
        if prompt_mode == "v22":
            should_guard = v22_hard
        elif prompt_mode == "v40_overlap":
            # Do NOT short-circuit C3 overlap diagnostics via UniversalAbstainGate univ_hard;
            # only guard true zero-energy null gates so colored-Gaussian collisions reach Slot 31.
            should_guard = is_true_null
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
        dev = self._get_embed_device()
        model_dtype = self._get_embed_dtype()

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

            sess = NativeEMV40Session(
                em_active=True,
                raw_iq=None,
                precomputed_slot_tokens=cached_slots,
                slot_span_mask=slot_mask,
                latched_mask=lat_mask,
                training_mode=False,
            )
            with em_modality_context(lat_mask), v40_em_session_context(sess):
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
        frozen_prefixes = ("native_gdn.", "universal_extractor.", "stream_gdn_op.", "deconf_op.", "overlap_sep_op.")
        for name, t in l0_ad.state_dict().items():
            if name.startswith(frozen_prefixes):
                continue
            sd[f"l0_adapter.{name}"] = t.detach().cpu().to(torch.float32).contiguous()
        for k, v in extract_em_adapter_state_dict(self.qwen_model).items():
            sd[f"lora.{k}"] = v.detach().cpu().to(torch.float32).contiguous()
        return sd

    def load_native_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        embed_dev = self._get_embed_device()
        self.virtual_slot_placeholders.data.copy_(sd["virtual_slot_placeholders"].to(device=embed_dev, dtype=torch.float32))
        l0_ad = self.get_l0_adapter()
        l0_dev = l0_ad.env_to_g.weight.device
        l0_sub = {k[len("l0_adapter."):]: v.to(device=l0_dev) for k, v in sd.items() if k.startswith("l0_adapter.")}
        l0_ad.load_state_dict(l0_sub, strict=False)
        lora_sub = {k[len("lora."):]: v for k, v in sd.items() if k.startswith("lora.")}
        if lora_sub:
            load_em_adapter_state_dict(self.qwen_model, lora_sub)

    def save_em_native(self, save_directory: str | Path) -> dict[str, Any]:
        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        sd = self.export_native_state_dict()
        sha = hash_adapter_state_dict(sd)
        fname = self.config.em_native_weights_filename or "em_native_v40.safetensors"
        wpath = out_dir / fname
        if _HAS_SAFETENSORS and fname.endswith(".safetensors"):
            safetensors_save_file(sd, str(wpath))
        else:
            if fname.endswith(".safetensors"):
                fname = fname[:-len(".safetensors")] + ".pt"
                wpath = out_dir / fname
            torch.save(sd, wpath)

        cal = self.get_l0_adapter().conformal_calibrator
        cal_fname = ""
        cal_sha = ""
        if cal is not None:
            cal_fname = "conformal_calibrator_v40.json"
            cal_bytes = (json.dumps(cal.to_state_dict(), indent=2) + "\n").encode("utf-8")
            (out_dir / cal_fname).write_bytes(cal_bytes)
            cal_sha = hashlib.sha256(cal_bytes).hexdigest()

        self.config.em_native_weights_filename = fname
        self.config.em_native_weights_sha256 = sha
        self.config.em_conformal_calibrator_filename = cal_fname
        self.config.em_conformal_calibrator_sha256 = cal_sha
        self.config.auto_map = {
            "AutoConfig": "modeling_qwen3_5_em_native_v40.Qwen3_5EMNativeV40Config",
            "AutoModelForCausalLM": "modeling_qwen3_5_em_native_v40.Qwen3_5EMNativeV40ForCausalLM",
        }
        self.config.save_pretrained(out_dir)
        return {
            "save_dir": str(out_dir),
            "weights_file": fname,
            "sha256": sha,
            "conformal_file": cal_fname,
            "conformal_sha256": cal_sha,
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
        torch_dtype: torch.dtype | str | None = None,
        device_map: Any = None,
        local_files_only: bool = False,
        **kwargs: Any,
    ) -> "Qwen3_5EMNativeV40ForCausalLM":
        pdir = Path(pretrained_dir)
        fit_ref = bool(kwargs.pop("fit_reference_buffers", False))
        cfg_kw: dict[str, Any] = {"local_files_only": local_files_only}
        for k in ("cache_dir", "token", "proxies", "force_download", "revision"):
            if kwargs.get(k) is not None:
                cfg_kw[k] = kwargs[k]
        cfg = Qwen3_5EMNativeV40Config.from_pretrained(pdir, **cfg_kw)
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
            for k in (
                "token",
                "cache_dir",
                "attn_implementation",
                "low_cpu_mem_usage",
                "offload_folder",
                "max_memory",
                "proxies",
                "force_download",
                "resume_download",
                "subfolder",
                "variant",
                "use_safetensors",
            ):
                if kwargs.get(k) is not None:
                    load_kw[k] = kwargs[k]
            base_model = AutoModelForCausalLM.from_pretrained(cfg.base_model_name_or_path, **load_kw)
        model = cls(cfg, base_model=base_model, fit_reference_buffers=fit_ref)
        wpath = pdir / cfg.em_native_weights_filename
        if not wpath.is_file():
            raise FileNotFoundError(f"v4.0 native weights file not found: {wpath}")
        if wpath.suffix == ".safetensors" and _HAS_SAFETENSORS:
            sd = safetensors_load_file(str(wpath), device="cpu")
        else:
            sd = torch.load(wpath, map_location="cpu", weights_only=True)
        if verify_sha256 and cfg.em_native_weights_sha256:
            got = hash_adapter_state_dict(sd)
            if got != cfg.em_native_weights_sha256:
                raise ValueError(f"v4.0 SHA-256 mismatch: expected {cfg.em_native_weights_sha256}, got {got}")
        model.load_native_state_dict(sd)

        cal_fname = str(getattr(cfg, "em_conformal_calibrator_filename", "") or "").strip()
        if cal_fname:
            cal_path = pdir / cal_fname
            if not cal_path.is_file():
                raise FileNotFoundError(f"Configured conformal calibrator file not found: {cal_path}")
            cal_bytes = cal_path.read_bytes()
            exp_cal_sha = str(getattr(cfg, "em_conformal_calibrator_sha256", "") or "").strip()
            if verify_sha256 and exp_cal_sha:
                got_cal_sha = hashlib.sha256(cal_bytes).hexdigest()
                if got_cal_sha != exp_cal_sha:
                    raise ValueError(
                        f"v4.0 conformal calibrator SHA-256 mismatch: expected {exp_cal_sha}, got {got_cal_sha}"
                    )
            cal_state = json.loads(cal_bytes.decode("utf-8"))
            model.attach_conformal_calibrator(HierarchicalMondrianConformalCalibrator.from_state_dict(cal_state))
        return model

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path | None,
        *model_args: Any,
        **kwargs: Any,
    ) -> "Qwen3_5EMNativeV40ForCausalLM":
        """Route `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` cleanly into `from_em_pretrained`."""
        if pretrained_model_name_or_path is not None and not _IN_FROM_EM_PRETRAINED.get():
            local_only = bool(kwargs.get("local_files_only", False))
            resolved_dir: Path | None = None
            p_cand = Path(str(pretrained_model_name_or_path))
            if p_cand.is_dir() and (p_cand / "config.json").is_file():
                resolved_dir = p_cand
            else:
                try:
                    from huggingface_hub import snapshot_download

                    snap_kw: dict[str, Any] = {
                        "revision": kwargs.get("revision"),
                        "local_files_only": local_only,
                    }
                    for k in ("cache_dir", "token", "proxies", "force_download"):
                        if kwargs.get(k) is not None:
                            snap_kw[k] = kwargs[k]
                    snap_p = Path(snapshot_download(str(pretrained_model_name_or_path), **snap_kw))
                    if snap_p.is_dir() and (snap_p / "config.json").is_file():
                        resolved_dir = snap_p
                except Exception:
                    resolved_dir = None

            if resolved_dir is not None:
                try:
                    cfg_j = json.loads((resolved_dir / "config.json").read_text(encoding="utf-8"))
                except Exception:
                    cfg_j = {}
                w_fn = str(cfg_j.get("em_native_weights_filename", "") or "").strip()
                if w_fn and (resolved_dir / w_fn).is_file():
                    em_kwargs = dict(kwargs)
                    verify_sha256 = bool(em_kwargs.pop("verify_sha256", True))
                    torch_dtype = em_kwargs.pop("torch_dtype", None)
                    if torch_dtype is None:
                        torch_dtype = em_kwargs.pop("dtype", None)
                    else:
                        em_kwargs.pop("dtype", None)
                    device_map = em_kwargs.pop("device_map", None)
                    local_files_only = bool(em_kwargs.pop("local_files_only", False))
                    base_model = em_kwargs.pop("base_model", None)
                    tok = _IN_FROM_EM_PRETRAINED.set(True)
                    try:
                        return cls.from_em_pretrained(
                            resolved_dir,
                            base_model=base_model,
                            verify_sha256=verify_sha256,
                            torch_dtype=torch_dtype,
                            device_map=device_map,
                            local_files_only=local_files_only,
                            **em_kwargs,
                        )
                    finally:
                        _IN_FROM_EM_PRETRAINED.reset(tok)

        return super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)  # type: ignore[return-value]


def load_v30_warm_start_into_v40(
    model: Qwen3_5EMNativeV40ForCausalLM,
    v30_dir: str | Path,
    *,
    reorthogonalize_v40_roles: bool = True,
) -> dict[str, Any]:
    """Remap a saved `v3.0 GA` checkpoint (`em_native_v30.safetensors`) cleanly into `v4.0` (`K=33`).

    Preserves all 29 legacy `v3.0` slots, calibrated buffers, Stiefel (`< 1e-6`), and LoRA weights
    1:1, then projects Slots `29..32` strictly onto the thin-QR orthogonal complement of Slots `0..28`!
    """
    pdir = Path(v30_dir)
    if not pdir.is_dir():
        raise FileNotFoundError(f"v3.0 init directory not found: {pdir}")

    wpath: Path | None = None
    expected_sha256 = ""
    cfg_path = pdir / "config.json"
    if cfg_path.is_file():
        cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))
        fname = str(cfg_json.get("em_native_weights_filename", "")).strip()
        expected_sha256 = str(cfg_json.get("em_native_weights_sha256", "")).strip()
        if fname and (pdir / fname).is_file():
            wpath = pdir / fname
    if wpath is None:
        for cand in ("em_native_v3_ga.safetensors", "em_native_v30.safetensors", "em_native_v30.pt"):
            if (pdir / cand).is_file():
                wpath = pdir / cand
                break
    if wpath is None:
        raise FileNotFoundError(f"No v3.0 native weights found in {pdir}")

    if wpath.suffix == ".safetensors" and _HAS_SAFETENSORS:
        v30_sd = safetensors_load_file(str(wpath), device="cpu")
    else:
        v30_sd = torch.load(wpath, map_location="cpu", weights_only=True)

    got_sha256 = hash_adapter_state_dict(v30_sd)
    if expected_sha256 and got_sha256 != expected_sha256:
        raise ValueError(f"v3.0 warm-start SHA-256 mismatch: expected {expected_sha256}, got {got_sha256}")

    if "virtual_slot_placeholders" not in v30_sd:
        raise ValueError(f"Missing 'virtual_slot_placeholders' in v3.0 warm-start checkpoint {wpath}")

    dev = next(model.qwen_model.parameters()).device
    l0_ad = model.get_l0_adapter()

    src_virt = v30_sd["virtual_slot_placeholders"].to(device=dev, dtype=torch.float32)
    if src_virt.shape[0] != V30_NUM_SLOTS or src_virt.shape[1] != model.virtual_slot_placeholders.shape[1]:
        raise ValueError(
            f"Incompatible v3.0 virtual_slot_placeholders shape {tuple(src_virt.shape)} "
            f"for v4.0 {tuple(model.virtual_slot_placeholders.shape)}"
        )
    with torch.no_grad():
        model.virtual_slot_placeholders.data[:V30_NUM_SLOTS, :].copy_(src_virt)

    l0_remap: dict[str, torch.Tensor] = {}
    remapped_tok = 0
    for k, v in v30_sd.items():
        if not k.startswith("l0_adapter."):
            continue
        sub_k = k[len("l0_adapter."):]
        if sub_k.startswith("slot_tokenizer."):
            rest = sub_k[len("slot_tokenizer."):]
            if not rest.startswith("v30_tokenizer."):
                sub_k = f"slot_tokenizer.v30_tokenizer.{rest}"
            remapped_tok += 1
        l0_remap[sub_k] = v.to(device=dev)

    incompat = l0_ad.load_state_dict(l0_remap, strict=False)
    if incompat.unexpected_keys:
        raise RuntimeError(f"Unexpected keys during v3.0->v4.0 L0 warm-start: {list(incompat.unexpected_keys)}")

    lora_sub = {k[len("lora."):]: v for k, v in v30_sd.items() if k.startswith("lora.")}
    lora_res = load_em_adapter_state_dict(model.qwen_model, lora_sub) if lora_sub else {"loaded_tensors": 0}
    text_cfg = getattr(model.qwen_model.config, "text_config", model.qwen_model.config)
    n_hidden_layers = int(getattr(text_cfg, "num_hidden_layers", 0))
    if n_hidden_layers >= 32 and int(lora_res["loaded_tensors"]) != 112:
        raise RuntimeError(
            f"Expected 112 LoRA tensors for 32+-layer Qwen3.5-4B warm-start, got {int(lora_res['loaded_tensors'])}"
        )

    ortho_stats = (
        l0_ad.slot_tokenizer.reorthogonalize_v40_roles_against_legacy_()
        if reorthogonalize_v40_roles
        else {"max_cross_dot": 0.0, "max_new_gram_err": 0.0, "legacy_rank": float("nan")}
    )

    stiefel_err = l0_ad.stiefel_pair.composite_gram_error()
    if stiefel_err >= 1e-6:
        raise RuntimeError(f"Post v3.0->v4.0 warm-start Stiefel error too high: {stiefel_err:.3e}")
    if reorthogonalize_v40_roles:
        if ortho_stats["max_cross_dot"] >= 1e-6:
            raise RuntimeError(f"Post v3.0->v4.0 v40_ortho_max_cross_dot too high: {ortho_stats['max_cross_dot']:.3e}")
        if ortho_stats["max_new_gram_err"] >= 1e-6:
            raise RuntimeError(f"Post v3.0->v4.0 v40_ortho_gram_err too high: {ortho_stats['max_new_gram_err']:.3e}")

    return {
        "source_weights": str(wpath),
        "v30_weights_sha256": got_sha256,
        "remapped_v30_tokenizer_tensors": remapped_tok,
        "l0_loaded_tensors": len(l0_remap),
        "l0_unexpected_keys": list(incompat.unexpected_keys),
        "lora_loaded_tensors": int(lora_res["loaded_tensors"]),
        "stiefel_composite_gram_err": stiefel_err,
        "v40_ortho_max_cross_dot": ortho_stats["max_cross_dot"],
        "v40_ortho_gram_err": ortho_stats["max_new_gram_err"],
    }


__all__ = [
    "DEFAULT_V40_SYSTEM_PROMPT",
    "Qwen3_5EMNativeV40Config",
    "Qwen3_5EMNativeV40ForCausalLM",
    "V40_KEY_ANCHORED_IQ_TEMPLATE",
    "V40_NUM_SLOTS",
    "V40_SLOT_NAMES",
    "V40_SLOT_SENTINELS",
    "classify_v40_prompt_mode",
    "extract_v40_semantic_role_anchors",
    "load_v30_warm_start_into_v40",
]
