"""Real HuggingFace `Qwen3_5GatedDeltaNet` Adapter for Stage 24A (`T0 / R0 / D / I / V`).

Directly wraps real `transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5GatedDeltaNet`
modules at target layers (default `L0, L1, L2`), supporting BOTH `transformers 5.24.x`
and `5.27+` cleanly:
  - Clean non-EM path (`session is None or not session.em_active or mode == "frozen"`):
    invokes `self.native_gdn(hidden_states, *args, **kwargs)` verbatim -> GUARANTEED `byte_equal`.
  - EM path (`session.em_active == True`):
      1. `in_proj_qkv` -> `causal conv1d` -> `SiLU` -> split `(Q, K, V)`
      2. Conditional full-rank native `in_proj_a/b` gated strictly on `m_span`
      3. FP32 phase angle `dtheta = m_span * pi * tanh(phase_proj(x.float()))`
         - `ab_only` (Arm D): zero rotation
         - `non_cumulative_I` (Arm I): `Theta_t^I = dtheta_t`
         - `cumulative_V` (Arm V): `Theta_t^V = theta_prev + cumsum(dtheta_t)`
      4. Gauge transform `V_gauge = R(-Theta) V` -> HF's own `torch_chunk_gated_delta_rule`
         (exact chunkwise vectorized kernel, `use_qk_l2norm_in_kernel=True`) -> `Y = R(+Theta) Y_gauge`
      5. Native `Qwen3_5RMSNormGated(Y, Z)` -> `out_proj`
  - Fully compatible with `model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`.
"""
from __future__ import annotations

import inspect
import math
import sys
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..host.phase_cache_sidecar import rotate_pairs_torch, rotate_state_right_torch
from ..operators.conditional_native_ab import ConditionalFullRankLinear
from ..operators.gauge_rotary_gdn import (
    Stage24GDNMode,
    Stage24SessionState,
    get_stage24_session,
)


def locate_qwen35_text_layers(model: nn.Module) -> tuple[str, nn.ModuleList]:
    candidates = [
        ("model.language_model.layers", getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None)),
        ("language_model.layers", getattr(getattr(model, "language_model", None), "layers", None)),
        ("model.layers", getattr(getattr(model, "model", None), "layers", None)),
        ("layers", getattr(model, "layers", None)),
    ]
    for prefix, layers in candidates:
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            return prefix, layers
    raise ValueError("Could not locate Qwen3.5 text decoder layers on model")


def _resolve_hf_gdn_helpers(native_gdn: nn.Module) -> dict[str, Any]:
    """Resolve HF module functions (`torch_chunk_gated_delta_rule`, etc.) from the live class's module."""
    mod = sys.modules.get(type(native_gdn).__module__)
    chunk_fn = getattr(mod, "torch_chunk_gated_delta_rule", None)
    rec_fn = getattr(mod, "torch_recurrent_gated_delta_rule", None)
    conv_fn = getattr(mod, "causal_conv1d_forward", None)
    mask_fn = getattr(mod, "apply_mask_to_padding_states", None)
    if chunk_fn is None or rec_fn is None:
        raise RuntimeError(
            f"Live HF module {type(native_gdn).__module__!r} missing torch_chunk/recurrent_gated_delta_rule"
        )
    def _accepts_kw(fn: Any, kw: str) -> bool:
        try:
            params = inspect.signature(fn).parameters
            return (kw in params) or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except Exception:
            return True

    return {
        "module_name": type(native_gdn).__module__,
        "chunk_fn": chunk_fn,
        "rec_fn": rec_fn,
        "conv_fn": conv_fn,
        "mask_fn": mask_fn,
        "chunk_accepts_qk_norm": _accepts_kw(chunk_fn, "use_qk_l2norm_in_kernel"),
        "rec_accepts_qk_norm": _accepts_kw(rec_fn, "use_qk_l2norm_in_kernel"),
    }


def _apply_padding_mask_fallback(hidden_states: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
    if attention_mask is not None and attention_mask.shape[1] > 1 and attention_mask.shape[0] > 1:
        if attention_mask.ndim == 2:
            dtype = hidden_states.dtype
            hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)
    return hidden_states


class HFGaugeRotaryGDNAdapter(nn.Module):
    """Real HuggingFace `Qwen3_5GatedDeltaNet` wrapper implementing Route-A Conditional Resonant Dynamics."""

    def __init__(
        self,
        native_gdn: nn.Module,
        *,
        mode: Stage24GDNMode = "cumulative_V",
        layout: str = "half_split",
    ) -> None:
        super().__init__()
        for req_attr in (
            "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b",
            "conv1d", "A_log", "dt_bias", "norm", "out_proj",
            "key_dim", "value_dim", "head_k_dim", "head_v_dim",
            "num_k_heads", "num_v_heads", "layer_idx",
        ):
            if not hasattr(native_gdn, req_attr):
                raise TypeError(f"Expected Qwen3_5GatedDeltaNet with attribute {req_attr!r}, got {type(native_gdn).__name__}")

        self.native_gdn = native_gdn
        for p in self.native_gdn.parameters():
            p.requires_grad_(False)

        self.layer_idx = int(native_gdn.layer_idx)
        self.hidden_size = int(native_gdn.hidden_size)
        self.num_k_heads = int(native_gdn.num_k_heads)
        self.num_v_heads = int(native_gdn.num_v_heads)
        self.head_k_dim = int(native_gdn.head_k_dim)
        self.head_v_dim = int(native_gdn.head_v_dim)
        self.key_dim = int(native_gdn.key_dim)
        self.value_dim = int(native_gdn.value_dim)
        self.mode: Stage24GDNMode = mode
        self.layout = str(layout)
        self._hf_helpers = _resolve_hf_gdn_helpers(native_gdn)

        self.cond_in_proj_a: ConditionalFullRankLinear | None = None
        self.cond_in_proj_b: ConditionalFullRankLinear | None = None
        self.phase_proj: nn.Linear | None = None

        dev = native_gdn.in_proj_a.weight.device
        if mode in ("ab_only", "non_cumulative_I", "cumulative_V"):
            self.cond_in_proj_a = ConditionalFullRankLinear(native_gdn.in_proj_a, name=f"L{self.layer_idx}.in_proj_a").to(dev)
            self.cond_in_proj_b = ConditionalFullRankLinear(native_gdn.in_proj_b, name=f"L{self.layer_idx}.in_proj_b").to(dev)
        if mode in ("non_cumulative_I", "cumulative_V"):
            self.phase_proj = nn.Linear(self.hidden_size, self.num_v_heads, bias=False, dtype=torch.float32, device=dev)
            nn.init.zeros_(self.phase_proj.weight)

    def num_trainable_params(self) -> int:
        return sum(int(p.numel()) for p in self.parameters() if p.requires_grad)

    def _get_cache_recurrent_state(self, cache: Any) -> torch.Tensor | None:
        if cache is None:
            return None
        if hasattr(cache, "get_recurrent_state"):
            return cache.get_recurrent_state(self.layer_idx, state_idx=0)
        rec_map = getattr(cache, "recurrent_states", None)
        if isinstance(rec_map, dict):
            return rec_map.get(self.layer_idx)
        if isinstance(rec_map, list) and self.layer_idx < len(rec_map):
            return rec_map[self.layer_idx]
        return None

    def _set_cache_recurrent_state(self, cache: Any, state: torch.Tensor) -> None:
        if cache is None:
            return
        if hasattr(cache, "update_recurrent_state"):
            cache.update_recurrent_state(state, self.layer_idx)
            return
        rec_map = getattr(cache, "recurrent_states", None)
        if isinstance(rec_map, dict):
            rec_map[self.layer_idx] = state
        elif isinstance(rec_map, list) and self.layer_idx < len(rec_map):
            rec_map[self.layer_idx] = state
        else:
            raise RuntimeError(f"Unsupported cache object {type(cache).__name__} for recurrent_state update")

    def forward(
        self,
        hidden_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        session = get_stage24_session()
        if session is None or (not session.em_active) or self.mode == "frozen":
            # STRICT ZERO-OVERHEAD NATIVE BYPASS (exact `byte_equal`, ZERO `base + 0`)
            return self.native_gdn(hidden_states, *args, **kwargs)

        # Normalize `cache` vs deprecated `cache_params` across transformers 5.24.x / 5.27+
        cache = kwargs.get("cache", kwargs.get("cache_params", args[0] if len(args) >= 1 else None))
        attention_mask = kwargs.get("attention_mask", args[1] if len(args) >= 2 else None)

        mask_fn = self._hf_helpers["mask_fn"] or _apply_padding_mask_fallback
        hidden_states = mask_fn(hidden_states, attention_mask)

        batch_size, seq_len, _ = hidden_states.shape
        recurrent_state = self._get_cache_recurrent_state(cache)

        span_mask = (
            torch.ones((batch_size, seq_len), dtype=torch.bool, device=hidden_states.device)
            if session.signal_span_mask is None
            else session.signal_span_mask.to(device=hidden_states.device, dtype=torch.bool)
        )

        # 1. Native frontend BEFORE rotation (`in_proj_qkv` -> `causal conv1d` -> `SiLU` -> split)
        mixed_qkv = self.native_gdn.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.native_gdn.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)

        if cache is not None and self._hf_helpers["conv_fn"] is not None:
            mixed_qkv = self._hf_helpers["conv_fn"](
                self.native_gdn.conv1d,
                mixed_qkv,
                cache,
                self.layer_idx,
                activation=getattr(self.native_gdn, "activation", "silu"),
            )
        else:
            # Exact causal conv1d + SiLU (native conv1d already has padding=kernel_size-1)
            mixed_qkv = F.silu(self.native_gdn.conv1d(mixed_qkv)[:, :, :seq_len])
        mixed_qkv = mixed_qkv.transpose(1, 2)

        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        # 2. Conditional full-rank native `in_proj_a/b` gated strictly on `m_span`
        assert self.cond_in_proj_a is not None and self.cond_in_proj_b is not None
        a = self.cond_in_proj_a(hidden_states, em_active=True, span_mask=span_mask)
        b = self.cond_in_proj_b(hidden_states, em_active=True, span_mask=span_mask)

        beta = b.float().sigmoid().to(value.dtype)
        g = -self.native_gdn.A_log.float().exp() * F.softplus(a.float() + self.native_gdn.dt_bias.float())

        # 3. Phase rotation (if Arm I or Arm V), strictly FP32 and gated by `m_span`
        bundle = session.cache_bundle
        use_rot = (self.mode in ("non_cumulative_I", "cumulative_V")) and (self.phase_proj is not None)
        theta_seq: torch.Tensor | None = None
        theta_final: torch.Tensor | None = None

        if use_rot:
            assert self.phase_proj is not None
            dtheta_raw = math.pi * torch.tanh(self.phase_proj(hidden_states.to(torch.float32)))  # [B, T, H_v]
            dtheta = dtheta_raw * span_mask.to(torch.float32).unsqueeze(-1)

            theta_prev = torch.zeros(
                (batch_size, self.num_v_heads, 1), dtype=torch.float32, device=hidden_states.device
            )
            if bundle is not None:
                theta_prev = bundle.sidecar.ensure_layer(
                    self.layer_idx,
                    batch_size=batch_size,
                    num_v_heads=self.num_v_heads,
                    phase_dim=1,
                    device=hidden_states.device,
                )
                if recurrent_state is not None and bundle.sidecar.coord_frame.get(self.layer_idx, "physical") == "physical":
                    if float(theta_prev.abs().max().item()) > 0.0:
                        recurrent_state = rotate_state_right_torch(recurrent_state, theta_prev, layout=self.layout)

            if self.mode == "non_cumulative_I":
                theta_seq = dtheta.unsqueeze(-1)
            else:
                theta_seq = theta_prev.unsqueeze(1) + torch.cumsum(dtheta, dim=1).unsqueeze(-1)
            theta_final = theta_seq[:, -1, :, :]
            value_core = rotate_pairs_torch(value, -theta_seq, layout=self.layout)
        else:
            value_core = value

        # 4. Call HF's own exact GDN kernel (`torch_recurrent` for single-step decode, `torch_chunk` otherwise)
        output_final_state = cache is not None
        if recurrent_state is not None and seq_len == 1:
            rec_kw: dict[str, Any] = {
                "g": g,
                "beta": beta,
                "initial_state": recurrent_state,
                "output_final_state": output_final_state,
            }
            if self._hf_helpers["rec_accepts_qk_norm"]:
                rec_kw["use_qk_l2norm_in_kernel"] = True
            core_attn_out, last_recurrent_state = self._hf_helpers["rec_fn"](
                query, key, value_core, **rec_kw
            )
        else:
            chunk_kw: dict[str, Any] = {
                "g": g,
                "beta": beta,
                "initial_state": recurrent_state,
                "output_final_state": output_final_state,
            }
            if self._hf_helpers["chunk_accepts_qk_norm"]:
                chunk_kw["use_qk_l2norm_in_kernel"] = True
            core_attn_out, last_recurrent_state = self._hf_helpers["chunk_fn"](
                query, key, value_core, **chunk_kw
            )

        # 5. Rotate output back BEFORE RMSNormGated!
        if use_rot and theta_seq is not None:
            core_attn_out = rotate_pairs_torch(core_attn_out, theta_seq, layout=self.layout)

        # 6. Update cache (and optionally restore physical frame at span end!)
        if cache is not None and last_recurrent_state is not None:
            state_to_store = last_recurrent_state
            if bundle is not None and use_rot and theta_final is not None:
                if self.mode == "cumulative_V":
                    if session.restore_physical_after_span:
                        state_to_store = rotate_state_right_torch(
                            last_recurrent_state, -theta_final, layout=self.layout
                        ).contiguous()
                        bundle.sidecar.phase_theta[self.layer_idx] = torch.zeros_like(theta_final.detach())
                        bundle.sidecar.coord_frame[self.layer_idx] = "physical"
                    else:
                        two_pi = 2.0 * math.pi
                        th_wrap = torch.remainder(theta_final.detach() + math.pi, two_pi) - math.pi
                        bundle.sidecar.phase_theta[self.layer_idx] = th_wrap.contiguous()
                        bundle.sidecar.coord_frame[self.layer_idx] = "gauge"
                else:
                    bundle.sidecar.phase_theta[self.layer_idx] = torch.zeros_like(theta_final.detach())
                    bundle.sidecar.coord_frame[self.layer_idx] = "physical"
            self._set_cache_recurrent_state(cache, state_to_store)

        # 7. Native RMSNormGated(Y, Z) -> out_proj
        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z_flat = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.native_gdn.norm(core_attn_out, z_flat)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        return self.native_gdn.out_proj(core_attn_out)


def inject_stage24a_gdn_arm(
    model: nn.Module,
    *,
    mode: Stage24GDNMode,
    target_layers: Sequence[int] = (0, 1, 2),
) -> dict[str, Any]:
    """Attach `HFGaugeRotaryGDNAdapter` onto `layers[i].linear_attn` for `i in target_layers`.

    Leaves ALL non-target GDN layers and ALL base weights 100% frozen and untouched.
    """
    prefix, layers = locate_qwen35_text_layers(model)
    wrapped_names: list[str] = []
    added_params = 0

    for l_idx in target_layers:
        layer = layers[int(l_idx)]
        if not hasattr(layer, "linear_attn"):
            raise ValueError(f"Layer {prefix}.{l_idx} has no linear_attn (not a GatedDeltaNet layer!)")
        cur = layer.linear_attn
        if isinstance(cur, HFGaugeRotaryGDNAdapter):
            raise RuntimeError(f"Layer {l_idx} already wrapped by HFGaugeRotaryGDNAdapter")
        if mode == "frozen":
            continue
        adapter = HFGaugeRotaryGDNAdapter(cur, mode=mode)
        layer.linear_attn = adapter
        wrapped_names.append(f"{prefix}.{l_idx}.linear_attn")
        added_params += adapter.num_trainable_params()

    return {
        "mode": mode,
        "target_layers": [int(i) for i in target_layers],
        "wrapped_modules": wrapped_names,
        "added_gdn_trainable_params": int(added_params),
    }


def collect_stage24a_gdn_params(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    out: list[tuple[str, nn.Parameter]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, HFGaugeRotaryGDNAdapter):
            for pname, p in mod.named_parameters():
                if p.requires_grad:
                    out.append((f"{name}.{pname}", p))
    return out
