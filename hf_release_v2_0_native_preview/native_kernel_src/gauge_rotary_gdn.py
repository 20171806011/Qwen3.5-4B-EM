"""Stage 24A Differentiable Gauge-Rotated Complex Gated DeltaNet & Qwen3.5 Twin.

Implements EVERY Astra Section 2 & Section 8.4 invariant:
  1. Exact dual-gate separation:
       - `m_span(t)` (1 ONLY on physical IQ tokens): drives EM full-rank `in_proj_a/b` & `dtheta_t`
       - `m_latched(t)` (1 from first IQ token onward): tracks downstream readout latch
  2. Exact insertion order inside Qwen3_5GatedDeltaNet:
       in_proj_qkv -> causal depthwise conv1d (K=4) -> SiLU -> split(Q, K, V) ->
       Q/K L2-norm + scaling + GVA repeat -> [R(-Theta) V] -> standard GDN core ->
       [R(+Theta) Y] -> RMSNormGated(Y, Z) -> out_proj
  3. All 4 Stage 24A arms supported under one audited module:
       - `frozen`: native GDN unmodified
       - `ab_only` (Arm D): conditional full-rank `in_proj_a/b`, zero rotation
       - `non_cumulative_I` (Arm I): Arm D + non-cumulative local rotation Theta_t^I = d_t
       - `cumulative_V` (Arm V): Arm D + cumulative gauge phase transport Theta_t^V = sum_{s<=t} d_s
  4. Non-EM clean bypass (`not session.em_active`): directly calls `native_gdn.forward(...)`
     with ZERO wrapper arithmetic -> strict `byte_equal`.
  5. Optional one-shot physical coordinate restoration at signal-span end so subsequent
     autoregressive text decoding executes purely on native `recurrent_states`.
  6. ContextVar session state verified compatible with non-reentrant activation checkpointing.
"""
from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass
import math
import threading
from typing import Any, Iterator, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..host.phase_cache_sidecar import (
    HybridNativeCacheMock,
    Stage24CacheBundle,
    rotate_pairs_torch,
    rotate_state_right_torch,
)
from .conditional_native_ab import ConditionalFullRankLinear

Stage24GDNMode = Literal["frozen", "ab_only", "non_cumulative_I", "cumulative_V"]


@dataclass(frozen=True)
class Stage24SessionState:
    """Explicit dual-gate EM modality state for Stage 24A."""

    em_active: bool
    signal_span_mask: torch.Tensor | None = None  # [B, T] bool: True ONLY on raw IQ patch tokens
    latched_mask: torch.Tensor | None = None      # [B, T] bool: True from first IQ token onward
    restore_physical_after_span: bool = True
    cache_bundle: Stage24CacheBundle | None = None


_S24_UNSET: Any = object()
_S24_SESSION_VAR: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "stage24a_session_state", default=_S24_UNSET
)
_S24_SESSION_LOCK = threading.RLock()
_S24_SESSION_STACK: list[Stage24SessionState | None] = []


def get_stage24_session() -> Stage24SessionState | None:
    """Resolve active Stage 24 session across BOTH main thread (ContextVar) and CUDA autograd worker threads."""
    val = _S24_SESSION_VAR.get()
    if val is not _S24_UNSET:
        return val
    with _S24_SESSION_LOCK:
        if _S24_SESSION_STACK:
            return _S24_SESSION_STACK[-1]
    return None


@contextlib.contextmanager
def stage24_session_context(state: Stage24SessionState | None) -> Iterator[None]:
    tok = _S24_SESSION_VAR.set(state)
    with _S24_SESSION_LOCK:
        _S24_SESSION_STACK.append(state)
        idx = len(_S24_SESSION_STACK) - 1
    try:
        yield
    finally:
        with _S24_SESSION_LOCK:
            if idx < len(_S24_SESSION_STACK) and _S24_SESSION_STACK[idx] is state:
                _S24_SESSION_STACK.pop(idx)
            elif _S24_SESSION_STACK:
                _S24_SESSION_STACK.pop()
        _S24_SESSION_VAR.reset(tok)


def build_dual_gate_masks(
    signal_span_mask: torch.Tensor,
    prev_latched: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact `(m_span, m_latched, new_latched)` from `[B, T]` bool IQ token mask."""
    m_span = signal_span_mask.to(dtype=torch.bool)
    if m_span.ndim != 2:
        raise ValueError(f"signal_span_mask must be [B, T], got {tuple(m_span.shape)}")
    bsz = m_span.shape[0]
    lat_in = (
        torch.zeros((bsz,), dtype=torch.bool, device=m_span.device)
        if prev_latched is None
        else prev_latched.to(device=m_span.device, dtype=torch.bool).reshape(bsz)
    )
    causal = m_span.to(torch.int32).cumsum(dim=1) > 0
    m_latched = causal | lat_in.unsqueeze(1)
    new_latched = lat_in | m_span.any(dim=1)
    return m_span, m_latched, new_latched


def torch_recurrent_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable PyTorch reference for HF column-wise Gated DeltaNet (`M_t: [B, H_v, d_k, d_v]`).

    All recurrence math is executed in FP32 for numerical faithfulness, returning `(y, m_final)`
    with `y` cast back to `v.dtype` and `m_final` in FP32.
    """
    orig_dtype = v.dtype
    qf = q.to(torch.float32)
    kf = k.to(torch.float32)
    vf = v.to(torch.float32)
    gf = g.to(torch.float32)
    bf = beta.to(torch.float32)

    bsz, seq_len, h_v, d_v = vf.shape
    h_k = kf.shape[2]
    d_k = kf.shape[3]
    if h_k != h_v:
        if h_v % h_k != 0:
            raise ValueError(f"h_v={h_v} not divisible by h_k={h_k}")
        rep = h_v // h_k
        qf = qf.repeat_interleave(rep, dim=2)
        kf = kf.repeat_interleave(rep, dim=2)

    state = (
        torch.zeros((bsz, h_v, d_k, d_v), dtype=torch.float32, device=vf.device)
        if initial_state is None
        else initial_state.to(device=vf.device, dtype=torch.float32)
    )
    ys: list[torch.Tensor] = []
    for t in range(seq_len):
        qt = qf[:, t]                               # [B, H_v, d_k]
        kt = kf[:, t]                               # [B, H_v, d_k]
        vt = vf[:, t]                               # [B, H_v, d_v]
        at = torch.exp(gf[:, t]).unsqueeze(-1).unsqueeze(-1)  # [B, H_v, 1, 1]
        bt = bf[:, t].unsqueeze(-1)                 # [B, H_v, 1]

        state = state * at
        kv_mem = torch.sum(state * kt.unsqueeze(-1), dim=-2)  # [B, H_v, d_v]
        delta = (vt - kv_mem) * bt
        state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        yt = torch.sum(state * qt.unsqueeze(-1), dim=-2)      # [B, H_v, d_v]
        ys.append(yt)

    y_out = torch.stack(ys, dim=1).to(orig_dtype)
    return y_out, state


class RMSNormGated(nn.Module):
    """HF-compatible RMSNormGated(y, z) = RMSNorm(y) * SiLU(z)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.eps = float(eps)

    def forward(self, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        orig_dtype = y.dtype
        yf = y.to(torch.float32)
        zf = z.to(torch.float32)
        rms = torch.rsqrt(yf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = yf * rms * self.weight.to(dtype=torch.float32, device=y.device)
        out = normed * F.silu(zf)
        return out.to(orig_dtype)


class MockQwen35GatedDeltaNet(nn.Module):
    """Exact architectural twin of HuggingFace `Qwen3_5GatedDeltaNet` (scalable dimensions for CPU Gate 0).

    Matches `official.config.json` topology:
      - `in_proj_qkv` -> `causal depthwise conv1d (kernel=4)` -> `SiLU` -> split `(Q, K, V)`
      - `in_proj_a`, `in_proj_b`, `in_proj_z`
      - `A_log`, `dt_bias`
      - Q/K L2 normalization + `d_k^{-1/2}` scaling + GVA head expansion (`H_k -> H_v`)
      - `torch_recurrent_gated_delta_rule` -> `RMSNormGated(Y, Z)` -> `out_proj`
    """

    def __init__(
        self,
        *,
        layer_idx: int = 0,
        hidden_size: int = 64,
        num_k_heads: int = 2,
        num_v_heads: int = 4,
        head_k_dim: int = 8,
        head_v_dim: int = 8,
        conv_kernel_size: int = 4,
        dtype: torch.dtype = torch.float32,
        seed: int = 24001,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.hidden_size = int(hidden_size)
        self.num_k_heads = int(num_k_heads)
        self.num_v_heads = int(num_v_heads)
        self.head_k_dim = int(head_k_dim)
        self.head_v_dim = int(head_v_dim)
        self.conv_kernel_size = int(conv_kernel_size)
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim

        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 97 * int(layer_idx))
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False, dtype=dtype)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False, dtype=dtype)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False, dtype=dtype)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False, dtype=dtype)
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=True,
            dtype=dtype,
        )
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(self.num_v_heads, dtype=torch.float32))
        self.norm = RMSNormGated(self.head_v_dim)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False, dtype=dtype)

        with torch.no_grad():
            for lin in (self.in_proj_qkv, self.in_proj_z, self.in_proj_a, self.in_proj_b, self.out_proj):
                w = torch.randn(lin.weight.shape, generator=gen, dtype=torch.float32) * (0.5 / math.sqrt(lin.in_features))
                lin.weight.copy_(w.to(dtype))
            cw = torch.randn(self.conv1d.weight.shape, generator=gen, dtype=torch.float32) * 0.25
            cb = torch.randn(self.conv1d.bias.shape, generator=gen, dtype=torch.float32) * 0.05
            self.conv1d.weight.copy_(cw.to(dtype))
            self.conv1d.bias.copy_(cb.to(dtype))
            self.A_log.copy_(torch.randn(self.num_v_heads, generator=gen, dtype=torch.float32) * 0.3 - 1.0)
            self.dt_bias.copy_(torch.randn(self.num_v_heads, generator=gen, dtype=torch.float32) * 0.2 - 0.5)

    def _apply_causal_conv_and_split(
        self,
        qkv: torch.Tensor,
        native_cache: HybridNativeCacheMock | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact causal depthwise conv1d + SiLU + split `(Q, K, V)` with optional cache state."""
        bsz, seq_len, _ = qkv.shape
        x_ch = qkv.transpose(1, 2)  # [B, C, T]
        k_sz = self.conv_kernel_size
        if native_cache is not None and self.layer_idx in native_cache.conv_states:
            prev = native_cache.conv_states[self.layer_idx].to(device=x_ch.device, dtype=x_ch.dtype)
            x_pad = torch.cat((prev, x_ch), dim=-1)
        else:
            zeros = torch.zeros((bsz, self.conv_dim, k_sz - 1), dtype=x_ch.dtype, device=x_ch.device)
            x_pad = torch.cat((zeros, x_ch), dim=-1)

        if native_cache is not None:
            native_cache.conv_states[self.layer_idx] = x_pad[:, :, -(k_sz - 1):].detach().contiguous()

        conv_out = F.conv1d(x_pad, self.conv1d.weight, self.conv1d.bias, groups=self.conv_dim)
        act = F.silu(conv_out.transpose(1, 2))  # [B, T, C]
        q_raw, k_raw, v_raw = torch.split(act, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q_raw.reshape(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        k = k_raw.reshape(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        v = v_raw.reshape(bsz, seq_len, self.num_v_heads, self.head_v_dim)

        # Single L2-norm + d_k^{-1/2} query scaling (matching HF non-duplicate convention)
        q = F.normalize(q.to(torch.float32), p=2, dim=-1, eps=1e-6).to(q.dtype) * (self.head_k_dim ** -0.5)
        k = F.normalize(k.to(torch.float32), p=2, dim=-1, eps=1e-6).to(k.dtype)
        return q, k, v

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        native_cache: HybridNativeCacheMock | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states).reshape(bsz, seq_len, self.num_v_heads, self.head_v_dim)
        a = self.in_proj_a(hidden_states)
        b = self.in_proj_b(hidden_states)

        q, k, v = self._apply_causal_conv_and_split(qkv, native_cache=native_cache)
        g = -torch.exp(self.A_log.to(torch.float32)) * F.softplus(a.to(torch.float32) + self.dt_bias.to(torch.float32))
        beta = torch.sigmoid(b.to(torch.float32))

        init_state = None
        if native_cache is not None and self.layer_idx in native_cache.recurrent_states:
            init_state = native_cache.recurrent_states[self.layer_idx]

        y, final_state = torch_recurrent_gated_delta_rule(q, k, v, g, beta, initial_state=init_state)
        if native_cache is not None:
            native_cache.recurrent_states[self.layer_idx] = final_state.detach().contiguous()
            native_cache.cumulative_length_linear += seq_len

        y_gated = self.norm(y, z).reshape(bsz, seq_len, self.value_dim)
        return self.out_proj(y_gated)


class GaugeRotaryGDNWrapper(nn.Module):
    """Stage 24A wrapper around a frozen `MockQwen35GatedDeltaNet` (or HF `Qwen3_5GatedDeltaNet`).

    Exact non-EM execution path: when `session is None or not session.em_active`, immediately calls
    `self.native_gdn(hidden_states, native_cache=...)` with ZERO extra ops (`byte_equal`).
    """

    def __init__(
        self,
        native_gdn: MockQwen35GatedDeltaNet,
        *,
        mode: Stage24GDNMode = "cumulative_V",
        layout: Literal["half_split", "adjacent"] = "half_split",
        seed: int = 24001,
    ) -> None:
        super().__init__()
        self.native_gdn = native_gdn
        for p in self.native_gdn.parameters():
            p.requires_grad_(False)
        self.layer_idx = int(native_gdn.layer_idx)
        self.mode: Stage24GDNMode = mode
        self.layout = layout

        self.cond_in_proj_a: ConditionalFullRankLinear | None = None
        self.cond_in_proj_b: ConditionalFullRankLinear | None = None
        self.phase_proj: nn.Linear | None = None

        if mode in ("ab_only", "non_cumulative_I", "cumulative_V"):
            self.cond_in_proj_a = ConditionalFullRankLinear(native_gdn.in_proj_a, name=f"L{self.layer_idx}.in_proj_a")
            self.cond_in_proj_b = ConditionalFullRankLinear(native_gdn.in_proj_b, name=f"L{self.layer_idx}.in_proj_b")

        if mode in ("non_cumulative_I", "cumulative_V"):
            # One angular increment per value head (32 x hidden_size), zero-initialized so step-0 == Arm D!
            self.phase_proj = nn.Linear(native_gdn.hidden_size, native_gdn.num_v_heads, bias=False, dtype=torch.float32)
            nn.init.zeros_(self.phase_proj.weight)

    def num_trainable_params(self) -> int:
        return sum(int(p.numel()) for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        native_cache: HybridNativeCacheMock | None = None,
    ) -> torch.Tensor:
        session = get_stage24_session()
        if session is None or (not session.em_active) or self.mode == "frozen":
            # STRICT CLEAN BYPASS: execute native GDN directly, never `base + 0`
            return self.native_gdn(hidden_states, native_cache=native_cache)

        bsz, seq_len, _ = hidden_states.shape
        bundle = session.cache_bundle
        active_native_cache = bundle.native if bundle is not None else native_cache

        span_mask = (
            torch.ones((bsz, seq_len), dtype=torch.bool, device=hidden_states.device)
            if session.signal_span_mask is None
            else session.signal_span_mask.to(device=hidden_states.device, dtype=torch.bool)
        )

        # 1. Native frontend BEFORE rotation (`in_proj_qkv -> conv1d -> SiLU -> split -> Q/K norm`)
        qkv = self.native_gdn.in_proj_qkv(hidden_states)
        z = self.native_gdn.in_proj_z(hidden_states).reshape(
            bsz, seq_len, self.native_gdn.num_v_heads, self.native_gdn.head_v_dim
        )
        q, k, v = self.native_gdn._apply_causal_conv_and_split(qkv, native_cache=active_native_cache)

        # 2. Conditional full-rank native a/b dynamics strictly gated on `m_span`
        assert self.cond_in_proj_a is not None and self.cond_in_proj_b is not None
        a = self.cond_in_proj_a(hidden_states, em_active=True, span_mask=span_mask)
        b = self.cond_in_proj_b(hidden_states, em_active=True, span_mask=span_mask)
        g = -torch.exp(self.native_gdn.A_log.to(torch.float32)) * F.softplus(
            a.to(torch.float32) + self.native_gdn.dt_bias.to(torch.float32)
        )
        beta = torch.sigmoid(b.to(torch.float32))

        # 3. Phase angle computation in FP32 strictly gated on `m_span`
        init_state = None
        if active_native_cache is not None and self.layer_idx in active_native_cache.recurrent_states:
            init_state = active_native_cache.recurrent_states[self.layer_idx]

        if self.mode == "ab_only" or self.phase_proj is None:
            y, final_state = torch_recurrent_gated_delta_rule(q, k, v, g, beta, initial_state=init_state)
            if active_native_cache is not None:
                active_native_cache.recurrent_states[self.layer_idx] = final_state.detach().contiguous()
                active_native_cache.cumulative_length_linear += seq_len
            y_gated = self.native_gdn.norm(y, z).reshape(bsz, seq_len, self.native_gdn.value_dim)
            return self.native_gdn.out_proj(y_gated)

        dtheta_raw = math.pi * torch.tanh(self.phase_proj(hidden_states.to(torch.float32)))  # [B, T, H_v]
        dtheta = dtheta_raw * span_mask.to(torch.float32).unsqueeze(-1)  # 0 on non-IQ tokens!

        theta_prev = torch.zeros((bsz, self.native_gdn.num_v_heads, 1), dtype=torch.float32, device=hidden_states.device)
        if bundle is not None:
            theta_prev = bundle.sidecar.ensure_layer(
                self.layer_idx,
                batch_size=bsz,
                num_v_heads=self.native_gdn.num_v_heads,
                phase_dim=1,
                device=hidden_states.device,
            )
            # If previous cached state is physical and theta_prev != 0 (impossible under audit, defensive),
            # convert M -> M_tilde = M R(theta_prev)
            if init_state is not None and bundle.sidecar.coord_frame.get(self.layer_idx, "physical") == "physical":
                if float(theta_prev.abs().max().item()) > 0.0:
                    init_state = rotate_state_right_torch(init_state, theta_prev, layout=self.layout)

        if self.mode == "non_cumulative_I":
            # Matched-budget control Arm I: local non-cumulative angle Theta_t^I = d_t
            theta_seq = dtheta.unsqueeze(-1)  # [B, T, H_v, 1]
            theta_final = theta_seq[:, -1, :, :]
        else:
            # Cumulative gauge phase transport Arm V: Theta_t^V = theta_prev + cumsum(d_t)
            theta_seq = theta_prev.unsqueeze(1) + torch.cumsum(dtheta, dim=1).unsqueeze(-1)
            theta_final = theta_seq[:, -1, :, :]

        # 4. Exact Gauge Transform: V_gauge = R(-Theta) V -> standard GDN -> Y = R(+Theta) Y_gauge
        v_gauge = rotate_pairs_torch(v, -theta_seq, layout=self.layout)
        y_gauge, state_gauge = torch_recurrent_gated_delta_rule(
            q, k, v_gauge, g, beta, initial_state=init_state
        )
        y_phys = rotate_pairs_torch(y_gauge, theta_seq, layout=self.layout)

        # 5. Cache update (Strategy 1 keep gauge, or Strategy 2 restore physical at span end)
        if active_native_cache is not None:
            if bundle is not None:
                if self.mode == "cumulative_V":
                    if session.restore_physical_after_span:
                        # One-shot physical coordinate restoration M_T = M_tilde_T R(-Theta_T), theta -> 0
                        m_phys = rotate_state_right_torch(state_gauge, -theta_final, layout=self.layout)
                        active_native_cache.recurrent_states[self.layer_idx] = m_phys.detach().contiguous()
                        bundle.sidecar.phase_theta[self.layer_idx] = torch.zeros_like(theta_final.detach())
                        bundle.sidecar.coord_frame[self.layer_idx] = "physical"
                    else:
                        # Wrap cached angle modulo 2*pi in FP32 without breaking cos/sin continuity
                        two_pi = 2.0 * math.pi
                        th_wrapped = torch.remainder(theta_final.detach() + math.pi, two_pi) - math.pi
                        active_native_cache.recurrent_states[self.layer_idx] = state_gauge.detach().contiguous()
                        bundle.sidecar.phase_theta[self.layer_idx] = th_wrapped.contiguous()
                        bundle.sidecar.coord_frame[self.layer_idx] = "gauge"
                else:
                    active_native_cache.recurrent_states[self.layer_idx] = state_gauge.detach().contiguous()
                    bundle.sidecar.phase_theta[self.layer_idx] = torch.zeros_like(theta_final.detach())
                    bundle.sidecar.coord_frame[self.layer_idx] = "physical"
            else:
                active_native_cache.recurrent_states[self.layer_idx] = state_gauge.detach().contiguous()
            active_native_cache.cumulative_length_linear += seq_len

        # 6. Return to native output path STRICTLY AFTER rotating Y back
        y_gated = self.native_gdn.norm(y_phys, z).reshape(bsz, seq_len, self.native_gdn.value_dim)
        return self.native_gdn.out_proj(y_gated)
