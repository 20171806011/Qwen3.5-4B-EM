"""Stage 24A-v2: L0 Hermitian-Resonant Gated DeltaNet Operator (Exact U(1) + Pilot-Invariant, Strict `byte_equal`).

Addresses ALL 3 root causes empirically diagnosed from Stage 24A-v1 (`T0/R0/D/I/V` stuck at 40-53%):
  1. Replaces odd-parity input-linear `dtheta(h_t)` (which flipped sign under phi_0 -> phi_0 + pi and
     exploded `gn_ph = 12,104` under 256-step cumsum) with a U(1)-invariant learnable 32-head
     resonant oscillator bank `omega_h` spanning the full Nyquist band `[-0.46, +0.46]` cycles/patch.
  2. Preserves exact complex U(1) equivariance through L0 via:
       - `ConditionalSequenceRMSNorm` wrapping `layer0.input_layernorm` (strictly sequence-level RMS
         on `m_span==1` tokens so silent-gap amplitude is preserved AND global U(1) phase commutes;
         exact native `Qwen3_5RMSNorm` when `not em_active` -> `byte_equal`).
       - Complex-linear isometric EM projection `c_t = ComplexProj(h_t) in C^{64}`.
       - U(1)-invariant envelope-driven GDN memory controls `(a, b, k, q)` from `[|c_t|, log_power_t]`.
  3. Upgrades L0's EM output gate from real elementwise `RMSNormGated(y, z)` to **1-step-delayed
     Hermitian Bilinear Contraction**:
         y_pred_{t,h} = R(+omega_h) y_{t-1, h}       (strictly causal -> ZERO self-noise bias at -5 dB!)
         S_{t,h} = <z_t, y_pred_{t,h}>_C / sqrt(64)  (EXACT U(1) & unknown-pilot invariant!)
     feeding `[Re(S), Im(S), |S|, env_t]` cleanly into Qwen3.5's residual stream.
  4. On ANY non-EM session (`session is None or not session.em_active`), executes native `Qwen3_5RMSNorm`
     and native `Qwen3_5GatedDeltaNet` verbatim with ZERO wrapper arithmetic (`byte_equal == True`).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..host.phase_cache_sidecar import rotate_pairs_torch
from ..host.qwen35_adapter import _resolve_hf_gdn_helpers, locate_qwen35_text_layers
from .gauge_rotary_gdn import get_stage24_session


class ConditionalSequenceRMSNorm(nn.Module):
    """Wraps `layer0.input_layernorm` for exact U(1)-equivariant sequence-level RMS norm on `m_span==1`.

    - Non-EM (`session is None or not session.em_active`): directly calls `native_norm(x)` (`byte_equal`).
    - EM session: uses native `native_norm(x)` on `m_span==0` tokens, and exact U(1)-equivariant
      sequence-RMS normalization (preserving burst-vs-silent-gap relative amplitude!) on `m_span==1` tokens.
    """

    def __init__(self, native_norm: nn.Module, eps: float = 1e-6) -> None:
        super().__init__()
        self.native_norm = native_norm
        for p in self.native_norm.parameters():
            p.requires_grad_(False)
        self.eps = float(getattr(native_norm, "eps", eps))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        session = get_stage24_session()
        if session is None or (not session.em_active):
            return self.native_norm(hidden_states)

        bsz, seq_len, _ = hidden_states.shape
        span_mask = (
            torch.ones((bsz, seq_len), dtype=torch.bool, device=hidden_states.device)
            if session.signal_span_mask is None
            else session.signal_span_mask.to(device=hidden_states.device, dtype=torch.bool)
        )
        y_native = self.native_norm(hidden_states)

        # Sequence-level RMS strictly across active `m_span` tokens (scalar per batch item -> 100% U(1) equivariant
        # AND preserves relative burst-vs-gap power ratio!)
        xf = hidden_states.to(torch.float32)
        m_f = span_mask.to(torch.float32).unsqueeze(-1)  # [B, T, 1]
        denom = m_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        seq_ms = (xf.pow(2).mean(dim=-1, keepdim=True) * m_f).sum(dim=1, keepdim=True) / denom
        y_em = (xf * torch.rsqrt(seq_ms + 1e-12)).to(dtype=hidden_states.dtype)

        return torch.where(span_mask.unsqueeze(-1), y_em, y_native)


class ComplexLinearIso(nn.Module):
    """Exact complex-linear map `C^{in_c} -> C^{out_c}` on half-split `[Re; Im]` tensors, isometric at init."""

    def __init__(self, in_complex: int, out_complex: int, *, seed: int = 24201) -> None:
        super().__init__()
        self.in_complex = int(in_complex)
        self.out_complex = int(out_complex)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        # Complex semi-unitary initialization: W W^H = I_{out_c} (when out_c <= in_c)
        z = torch.complex(
            torch.randn((self.in_complex, self.out_complex), generator=gen, dtype=torch.float64),
            torch.randn((self.in_complex, self.out_complex), generator=gen, dtype=torch.float64),
        )
        q_mat, _ = torch.linalg.qr(z, mode="reduced")  # (in_c, out_c), Q^H Q = I_{out_c}
        w_init = q_mat.conj().t().contiguous()         # (out_c, in_c), W W^H = I_{out_c}
        # Scale so unit-RMS complex input maps to unit-RMS complex output
        scale = math.sqrt(float(self.in_complex) / float(self.out_complex))
        w_init = w_init * scale
        self.weight_re = nn.Parameter(w_init.real.to(torch.float32).contiguous())
        self.weight_im = nn.Parameter(w_init.imag.to(torch.float32).contiguous())

    def forward(self, x_halfsplit: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xf = x_halfsplit.to(torch.float32)
        xr = xf[..., : self.in_complex]
        xi = xf[..., self.in_complex :]
        yr = F.linear(xr, self.weight_re) - F.linear(xi, self.weight_im)
        yi = F.linear(xr, self.weight_im) + F.linear(xi, self.weight_re)
        return yr, yi


class HFHermitianResonantGDNAdapter(nn.Module):
    """L0 Hermitian-Resonant Gated DeltaNet wrapping real HF `Qwen3_5GatedDeltaNet`.

    Implements:
      - Exact `byte_equal` native bypass when `not session.em_active`
      - 32-head learnable U(1)-invariant Nyquist resonant frequency bank `omega_h`
      - Envelope-driven U(1)-invariant GDN memory controls `(a, b, k, q)` (zero odd-parity flip!)
      - Exact HF `torch_chunk_gated_delta_rule` via gauge transform `V_gauge = R(-Theta) V`, `Y = R(+Theta) Y_gauge`
      - 1-step-delayed Hermitian Bilinear Contraction `S_{t,h} = <z_t, R(+omega_h) y_{t-1,h}>_C`
        (ZERO self-noise bias at -5 dB, 100% U(1) & unknown-pilot invariant!)
    """

    def __init__(
        self,
        native_gdn: nn.Module,
        *,
        use_resonant_bank: bool = True,
        seed: int = 24201,
    ) -> None:
        super().__init__()
        self.native_gdn = native_gdn
        for p in self.native_gdn.parameters():
            p.requires_grad_(False)

        self.layer_idx = int(native_gdn.layer_idx)
        self.hidden_size = int(native_gdn.hidden_size)
        self.num_k_heads = int(native_gdn.num_k_heads)
        self.num_v_heads = int(native_gdn.num_v_heads)
        self.head_k_dim = int(native_gdn.head_k_dim)
        self.head_v_dim = int(native_gdn.head_v_dim)
        self.complex_v_dim = self.head_v_dim // 2  # 64 on Qwen3.5-4B (8 on tiny CPU)
        self.complex_in_dim = self.hidden_size // 2  # 1280 on Qwen3.5-4B (32 on tiny CPU)
        self.use_resonant_bank = bool(use_resonant_bank)
        self._hf_helpers = _resolve_hf_gdn_helpers(native_gdn)

        dev = native_gdn.in_proj_a.weight.device

        # 1. Exact U(1)-equivariant complex projection `C^{1280} -> C^{64}` (`163,840` params on 4B)
        self.em_complex_proj = ComplexLinearIso(self.complex_in_dim, self.complex_v_dim, seed=seed).to(dev)

        # 2. U(1)-invariant envelope features `[|c_t| (complex_v_dim), log_power (1), power_ratio (1)]`
        self.env_dim = self.complex_v_dim + 2
        self.env_to_g = nn.Linear(self.env_dim, self.num_v_heads, bias=True, dtype=torch.float32, device=dev)
        self.env_to_beta = nn.Linear(self.env_dim, self.num_v_heads, bias=True, dtype=torch.float32, device=dev)
        # Learnable envelope-modulated K/Q perturbation around coherent anchor e_1 (zero-init at step 0!)
        self.env_to_qk = nn.Linear(
            self.env_dim, 2 * self.num_k_heads * self.head_k_dim, bias=False, dtype=torch.float32, device=dev
        )
        nn.init.zeros_(self.env_to_g.weight)
        nn.init.zeros_(self.env_to_beta.weight)
        nn.init.zeros_(self.env_to_qk.weight)
        # Step-0 physics init: multi-scale retention alpha in [0.90, 0.99] across heads, smooth write beta ~ 0.12
        with torch.no_grad():
            # g = -softplus(raw_g) -> softplus(-2.5) ~ 0.079 => alpha ~ 0.924 (long coherent integration right at step 0!)
            self.env_to_g.bias.fill_(-2.8)
            # beta = sigmoid(raw_b) -> sigmoid(-2.0) ~ 0.119
            self.env_to_beta.bias.fill_(-2.0)

        # 3. U(1)-invariant 32-head learnable resonant frequency bank spanning Nyquist [-0.46, +0.46] cycles/patch
        if self.use_resonant_bank:
            grid_nu = torch.linspace(-0.46, 0.46, self.num_v_heads, dtype=torch.float32, device=dev)
            # omega_h = 2*pi * 0.49 * tanh(omega_raw_h)
            raw_init = torch.atanh((grid_nu / 0.49).clamp(-0.99, 0.99))
            self.omega_raw = nn.Parameter(raw_init)
        else:
            self.register_parameter("omega_raw", None)

        # 4. U(1)-invariant Hermitian readout -> Qwen residual stream (`[Re(S), Im(S), |S|, lag1_Re, lag1_Im, env]` -> hidden_size)
        #    Multi-lag / multi-scale coherent bank features:
        #      * 32 heads x (Re(S_h), Im(S_h), |S_h|) = 96 features (from resonant GDN memory y_{t-1})
        #      * 32 heads x (Re(S_short), Im(S_short))? Even better: direct 1-step lag <z_t, z_{t-1}>_C (2 scalars)
        #        + 32 resonant GDN heads (Re, Im, |S|) + log-RMS envelope (env_dim)
        self.readout_in_dim = 3 * self.num_v_heads + self.env_dim
        self.readout_norm = nn.LayerNorm(self.readout_in_dim, dtype=torch.float32, device=dev)
        self.em_readout_mlp = nn.Sequential(
            nn.Linear(self.readout_in_dim, 512, dtype=torch.float32, device=dev),
            nn.SiLU(),
            nn.Linear(512, self.hidden_size, dtype=torch.float32, device=dev),
        )
        # Small clean output scale at step 0 so Qwen L1..L31 residual stream isn't shocked
        with torch.no_grad():
            self.em_readout_mlp[2].weight.mul_(0.15)
            nn.init.zeros_(self.em_readout_mlp[2].bias)

    def current_omega_rad_per_patch(self) -> torch.Tensor:
        if self.omega_raw is None:
            return torch.zeros((self.num_v_heads,), dtype=torch.float32, device=self.env_to_g.weight.device)
        return (2.0 * math.pi * 0.49) * torch.tanh(self.omega_raw)

    def num_trainable_params(self) -> int:
        return sum(int(p.numel()) for p in self.parameters() if p.requires_grad)

    def extract_u1_invariant_features(
        self,
        hidden_states: torch.Tensor,
        span_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute strictly causal, U(1)- & pilot-invariant Hermitian-Resonant GDN features `[B, T, readout_in_dim]`."""
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        m_f = span_mask.to(device=device, dtype=torch.float32)  # [B, T]

        # 1. Exact U(1)-equivariant complex patch projection c_t in C^{64}
        cr, ci = self.em_complex_proj(hidden_states)  # each [B, T, C_v] FP32
        cr = cr * m_f.unsqueeze(-1)
        ci = ci * m_f.unsqueeze(-1)

        # 2. Exact U(1)-invariant envelope features (zero odd-parity dependence!)
        pow_c = cr.pow(2) + ci.pow(2)                 # [B, T, C_v]
        mag_c = torch.sqrt(pow_c + 1e-8)              # [B, T, C_v]
        mean_pow = pow_c.mean(dim=-1, keepdim=True)   # [B, T, 1]
        log_pow = torch.log(mean_pow + 1e-6)          # [B, T, 1]
        # Normalized power indicator in [0, ~2] separating active bursts from silent gaps!
        seq_mean_pow = (mean_pow * m_f.unsqueeze(-1)).sum(dim=1, keepdim=True) / m_f.sum(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1.0)
        rel_pow = mean_pow / (seq_mean_pow + 1e-6)    # [B, T, 1]
        env = torch.cat((mag_c, log_pow, rel_pow), dim=-1)  # [B, T, env_dim]

        # 3. U(1)-invariant GDN decay `g <= 0`, write rate `beta in (0, 1)`, and envelope-anchored Q/K
        g_raw = self.env_to_g(env)
        g = -F.softplus(g_raw) * m_f.unsqueeze(-1)    # [B, T, H_v] (0 outside span)
        # Gate beta by relative burst power softly (also learnable via env_to_beta!) so silent gaps preserve memory!
        beta = torch.sigmoid(self.env_to_beta(env)) * m_f.unsqueeze(-1)  # [B, T, H_v]

        qk_delta = self.env_to_qk(env).reshape(bsz, seq_len, 2, self.num_k_heads, self.head_k_dim)
        anchor = torch.zeros((1, 1, self.num_k_heads, self.head_k_dim), dtype=torch.float32, device=device)
        anchor[..., 0] = 1.0
        q = anchor + 0.1 * torch.tanh(qk_delta[:, :, 0])  # [B, T, H_k, d_k]
        k = anchor + 0.1 * torch.tanh(qk_delta[:, :, 1])  # [B, T, H_k, d_k]

        # 4. Broadcast complex phasor v_t = [cr; ci] across all 32 value heads: [B, T, H_v, d_v]
        v_single = torch.cat((cr, ci), dim=-1)        # [B, T, d_v]
        v = v_single.unsqueeze(2).expand(bsz, seq_len, self.num_v_heads, self.head_v_dim).contiguous()

        # 5. Exact U(1)-invariant cumulative linear phase ramp Theta_{t,h} = n_span(t) * omega_h
        omega = self.current_omega_rad_per_patch()    # [H_v]
        # Span-local step counter (0 outside span, 1, 2, ..., 256 inside IQ span)
        step_idx = torch.cumsum(m_f, dim=1)           # [B, T]
        theta_seq = (step_idx.unsqueeze(-1) * omega.view(1, 1, self.num_v_heads)).unsqueeze(-1)  # [B, T, H_v, 1]

        # 6. Execute HF's OWN exact `torch_chunk_gated_delta_rule` in gauge coordinates!
        v_gauge = rotate_pairs_torch(v, -theta_seq, layout="half_split")
        chunk_kw: dict[str, Any] = {
            "g": g,
            "beta": beta,
            "initial_state": None,
            "output_final_state": False,
        }
        if self._hf_helpers["chunk_accepts_qk_norm"]:
            chunk_kw["use_qk_l2norm_in_kernel"] = True
        y_gauge, _ = self._hf_helpers["chunk_fn"](q, k, v_gauge, **chunk_kw)
        y_phys = rotate_pairs_torch(y_gauge.to(torch.float32), theta_seq, layout="half_split")  # [B, T, H_v, d_v]

        # 7. STRICTLY CAUSAL 1-step resonant prediction: y_pred[t] = R(+omega_h) y_phys[t-1]
        #    Eliminates self-noise bias E[|n_t|^2] at -5 dB SNR!
        y_prev = F.pad(y_phys[:, :-1], (0, 0, 0, 0, 1, 0))  # [B, T, H_v, d_v], zero at t=0
        y_pred = rotate_pairs_torch(y_prev, omega.view(1, 1, self.num_v_heads, 1), layout="half_split")

        # 8. Exact Hermitian Bilinear Contraction S_{t,h} = <z_t, y_pred_{t,h}>_C / sqrt(C_v)
        #    where z_t = c_t is the current patch phasor:
        #      Re(<z, y>) = z_r y_r + z_i y_i
        #      Im(<z, y>) = z_r y_i - z_i y_r  (note: <z, y> = conj(z) * y => Im = Re(z)Im(y) - Im(z)Re(y))
        yp_r = y_pred[..., : self.complex_v_dim]      # [B, T, H_v, C_v]
        yp_i = y_pred[..., self.complex_v_dim :]      # [B, T, H_v, C_v]
        zr = cr.unsqueeze(2)                          # [B, T, 1, C_v]
        zi = ci.unsqueeze(2)                          # [B, T, 1, C_v]

        inv_sqrt_c = 1.0 / math.sqrt(float(self.complex_v_dim))
        s_re = (zr * yp_r + zi * yp_i).sum(dim=-1) * inv_sqrt_c  # [B, T, H_v]
        s_im = (zr * yp_i - zi * yp_r).sum(dim=-1) * inv_sqrt_c  # [B, T, H_v]
        s_mag = torch.sqrt(s_re.pow(2) + s_im.pow(2) + 1e-8)     # [B, T, H_v]

        # Compress dynamic range smoothly with signed log1p so -5 dB and noiseless both stay well-conditioned!
        s_re_c = torch.sign(s_re) * torch.log1p(s_re.abs())
        s_im_c = torch.sign(s_im) * torch.log1p(s_im.abs())
        s_mag_c = torch.log1p(s_mag)

        feat = torch.cat((s_re_c, s_im_c, s_mag_c, env), dim=-1)  # [B, T, 3*H_v + env_dim]
        return {
            "features": feat,
            "s_re": s_re,
            "s_im": s_im,
            "s_mag": s_mag,
            "omega": omega,
        }

    def forward(
        self,
        hidden_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        session = get_stage24_session()
        if session is None or (not session.em_active):
            # STRICT ZERO-OVERHEAD NATIVE BYPASS (`byte_equal == True`)
            return self.native_gdn(hidden_states, *args, **kwargs)

        bsz, seq_len, _ = hidden_states.shape
        span_mask = (
            torch.ones((bsz, seq_len), dtype=torch.bool, device=hidden_states.device)
            if session.signal_span_mask is None
            else session.signal_span_mask.to(device=hidden_states.device, dtype=torch.bool)
        )

        # Native output for non-IQ tokens (`m_span == 0`) so text prefix & query suffix behave identically to Qwen!
        y_native = self.native_gdn(hidden_states, *args, **kwargs)

        # U(1)-invariant Hermitian-Resonant GDN output on IQ span tokens (`m_span == 1`)!
        res = self.extract_u1_invariant_features(hidden_states, span_mask)
        y_em = self.em_readout_mlp(self.readout_norm(res["features"])).to(dtype=hidden_states.dtype)

        return torch.where(span_mask.unsqueeze(-1), y_em, y_native)


def inject_stage24a_v2_hermitian_l0(
    model: nn.Module,
    *,
    use_resonant_bank: bool = True,
    seed: int = 24201,
) -> dict[str, Any]:
    """Attach Stage 24A-v2 Hermitian-Resonant GDN strictly at Layer 0 (`input_layernorm` + `linear_attn`)."""
    prefix, layers = locate_qwen35_text_layers(model)
    l0 = layers[0]
    if not hasattr(l0, "linear_attn"):
        raise ValueError(f"{prefix}.0 is not a linear_attn GatedDeltaNet layer!")

    l0.input_layernorm = ConditionalSequenceRMSNorm(l0.input_layernorm)
    adapter = HFHermitianResonantGDNAdapter(l0.linear_attn, use_resonant_bank=use_resonant_bank, seed=seed)
    l0.linear_attn = adapter
    return {
        "layer": f"{prefix}.0",
        "use_resonant_bank": bool(use_resonant_bank),
        "added_hermitian_l0_params": adapter.num_trainable_params(),
    }


def collect_stage24a_v2_hermitian_params(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    out: list[tuple[str, nn.Parameter]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, HFHermitianResonantGDNAdapter):
            for pname, p in mod.named_parameters():
                if p.requires_grad:
                    out.append((f"{name}.{pname}", p))
    return out
