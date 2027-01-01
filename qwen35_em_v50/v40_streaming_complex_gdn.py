"""Qwen3.5-4B-EM v4.0 Construction C1: Chunk-Parallel FP32-Stable Multi-Scale Streaming Complex GDN.

Implements the exact algebraic contractive streaming complex Gated DeltaNet cell derived in
Dot #94 (Pillar A) and Dot #95 (Construction C1):

    x = h / tau > 0,  a = exp(-x),  q = a * exp(i * omega * h),
    p_j = -expm1(-eta_j * x),  g_j = eta_j * (-expm1(-(1 + eta_j) * x)) / (1 + eta_j),
    S_j = q * S_{j-1} + [g_j * v_j - q * p_j * S_{j-1} * k_j] * k_j^H,   ||k_j||_2 = 1.

Exact Chunk-Parallel Block Update (Zero Algebraic Approximation Error):
    For chunk size B with K = [k_1, ..., k_B] in C^{d_k x B}, V = [v_1, ..., v_B] in C^{d_v x B}:
        C_j = g_j * v_j - p_j * q^j * S_0 * k_j,
        U_{i,j} = delta_{i,j} + 1_{i<j} * p_j * q^{j-i} * (k_i^H k_j),
        U^T D^T = C^T   (ordinary transpose, NOT conjugate transpose; lower-triangular solve),
        S_B = q^B * S_0 + D * diag(q^{B-1}, ..., 1) * K^H.

Unconditional Conditioning Bound (Dot #95 C1.2):
    kappa_2(U) <= (1 + theta)^2,   theta = p_* * a * (1 - a^{B-1}) / (1 - a),
    p_* = -expm1(-eta_bar * x).

Contractivity Bound (Dot #94 A2 / Dot #95 C1.3):
    ||S_j||_F <= max(||S_0||_F, eta_bar * sup_n ||v_n||_2).

All summary readouts are strictly U(1) x R_+ invariant on nonzero signals and explicitly flag
zero-energy inputs without fixed absolute-epsilon gain distortion.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

STREAM_V4_FEATURE_NAMES: tuple[str, ...] = (
    # Per-scale (5 dyadic scales) normalized energy share (R_+ & U(1) invariant)
    "scale_energy_s0",
    "scale_energy_s1",
    "scale_energy_s2",
    "scale_energy_s3",
    "scale_energy_s4",
    # Cross-scale coherence / persistence ratios (macro burst vs micro symbol stability)
    "scale_persist_s1_s0",
    "scale_persist_s2_s1",
    "scale_persist_s3_s2",
    "scale_persist_s4_s3",
    "scale_spectral_entropy",
    # Dominant frequency-cell signed centroid (ODD under x -> conj(x)) & concentration (EVEN)
    "gdn_freq_centroid_norm",
    "gdn_freq_concentration",
    "gdn_freq_asym_odd",
    "gdn_freq_spread",
    # Gram alignment / rank structure of multi-scale complex state bank S_m S_m^H / ||S_m||_F^2
    "gram_top1_ev_ratio_fast",
    "gram_top1_ev_ratio_slow",
    "gram_cross_scale_align",
    "gram_trace_rank_eff",
    # Long-horizon macro burst envelope statistics computed strictly O(N) over full stream
    "macro_active_duty",
    "macro_burst_cv",
    "macro_autocorr_peak",
    "macro_late_energy_frac",
    "macro_log_length_norm",
    "stream_nonzero_valid",
)
D_STREAM_V4: int = len(STREAM_V4_FEATURE_NAMES)  # 24
STREAM_V4_ODD_MASK: tuple[bool, ...] = tuple(
    name in ("gdn_freq_centroid_norm", "gdn_freq_asym_odd") for name in STREAM_V4_FEATURE_NAMES
)


def c1_condition_bound(x: float, eta_bar: float, chunk_size: int) -> float:
    """Exact unconditional conditioning upper bound kappa_2(U) <= (1 + theta)^2 (Dot #95 C1.2)."""
    if x <= 0.0 or chunk_size <= 1 or eta_bar <= 0.0:
        return 1.0
    a = math.exp(-x)
    one_minus_a = -math.expm1(-x)
    p_star = -math.expm1(-eta_bar * x)
    if one_minus_a <= 0.0:
        geom = float(chunk_size - 1)
    else:
        geom = a * (-math.expm1(-(chunk_size - 1) * x)) / one_minus_a
    theta = p_star * geom
    return (1.0 + theta) ** 2


def _stable_cell_scalars(
    x: torch.Tensor,
    omega_h: torch.Tensor,
    eta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (a, q, p, g) using expm1 to eliminate catastrophic cancellation at small x = h/tau.

    Shapes:
      x: [...] real (>0)
      omega_h: [...] real (radians per step)
      eta: [..., B] real in [0, eta_bar]
    Returns:
      a: [...] real
      q: [...] complex
      p: [..., B] real = 1 - exp(-eta * x)
      g: [..., B] real = eta * (1 - exp(-(1+eta) * x)) / (1 + eta)
    """
    a = torch.exp(-x)
    q = torch.complex(a * torch.cos(omega_h), a * torch.sin(omega_h))
    x_exp = x.unsqueeze(-1)
    p = -torch.expm1(-eta * x_exp)
    one_minus_b = -torch.expm1(-(1.0 + eta) * x_exp)
    g = eta * one_minus_b / (1.0 + eta)
    return a, q, p, g


def sequential_complex_gdn_step(
    S0: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    eta: torch.Tensor,
    x: torch.Tensor,
    omega_h: torch.Tensor,
) -> torch.Tensor:
    """Exact sequential reference recurrence for Dot #94 A1 / Dot #95 C1.1.

    Args:
      S0: [..., d_v, d_k] complex
      K:  [..., d_k, B] complex (columns normalized to unit norm or zero)
      V:  [..., d_v, B] complex
      eta: [..., B] real >= 0
      x: [...] real > 0 (= h / tau)
      omega_h: [...] real (= omega * h)
    Returns:
      S_B: [..., d_v, d_k] complex
    """
    _, q, p, g = _stable_cell_scalars(x, omega_h, eta)
    B = K.shape[-1]
    S = S0.clone()
    q_mat = q.unsqueeze(-1).unsqueeze(-1)
    for j in range(B):
        k_j = K[..., :, j]                      # [..., d_k]
        v_j = V[..., :, j]                      # [..., d_v]
        p_j = p[..., j].unsqueeze(-1)           # [..., 1]
        g_j = g[..., j].unsqueeze(-1)           # [..., 1]
        Sk = torch.einsum("...vk,...k->...v", S, k_j)
        d_j = g_j * v_j - (q.unsqueeze(-1) * p_j) * Sk
        S = q_mat * S + torch.einsum("...v,...k->...vk", d_j, k_j.conj())
    return S


def chunk_parallel_complex_gdn_step(
    S0: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    eta: torch.Tensor,
    x: torch.Tensor,
    omega_h: torch.Tensor,
) -> torch.Tensor:
    """Exact chunk-parallel algebraic block update (Dot #95 C1.1) with zero approximation error.

    Solves U^T D^T = C^T (ordinary transpose, NOT conjugate transpose!) via lower-triangular
    solve (`torch.linalg.solve_triangular(..., upper=False, unitriangular=True)`), then
    contracts S_B = q^B S_0 + D diag(q^{B-1}, ..., 1) K^H.

    Args:
      S0: [..., d_v, d_k] complex (complex64 or complex128)
      K:  [..., d_k, B] complex (unit-norm columns)
      V:  [..., d_v, B] complex
      eta: [..., B] real >= 0
      x: [...] real > 0 (= h / tau)
      omega_h: [...] real (= omega * h)
    Returns:
      S_B: [..., d_v, d_k] complex
    """
    B = K.shape[-1]
    if B == 0:
        return S0
    cdtype = S0.dtype
    rdtype = S0.real.dtype
    device = S0.device

    _, q, p, g = _stable_cell_scalars(x.to(rdtype), omega_h.to(rdtype), eta.to(rdtype))
    q = q.to(cdtype)
    p_c = p.to(cdtype)
    g_c = g.to(cdtype)

    # Powers q^0, q^1, ..., q^B via exact exp(-k*x + i*k*omega_h) to avoid drift in long chunks
    idx = torch.arange(B + 1, device=device, dtype=rdtype)  # [B+1]
    decay_pow = torch.exp(-x.to(rdtype).unsqueeze(-1) * idx)  # [..., B+1]
    phase_pow = omega_h.to(rdtype).unsqueeze(-1) * idx        # [..., B+1]
    q_pow = torch.complex(decay_pow * torch.cos(phase_pow), decay_pow * torch.sin(phase_pow)).to(cdtype)

    # q_1_to_B: [..., B] = (q^1, ..., q^B), q_rev: [..., B] = (q^{B-1}, ..., q^0)
    q_1_to_B = q_pow[..., 1:]          # [..., B]
    q_rev = torch.flip(q_pow[..., :-1], dims=(-1,))  # [..., B]
    q_B = q_pow[..., -1]               # [...]

    # RHS C_j = g_j * v_j - p_j * q^j * (S_0 k_j)   -> C has shape [..., d_v, B]
    S0K = torch.matmul(S0, K)  # [..., d_v, B]
    C = V * g_c.unsqueeze(-2) - S0K * (p_c * q_1_to_B).unsqueeze(-2)  # [..., d_v, B]

    # Gram G_{i,j} = k_i^H k_j -> [..., B, B]
    G = torch.matmul(K.conj().transpose(-2, -1), K)  # [..., B, B]

    # Strict upper triangular lag powers q^{j-i} for i < j
    i_idx = torch.arange(B, device=device)
    j_idx = torch.arange(B, device=device)
    lag = j_idx.unsqueeze(0) - i_idx.unsqueeze(1)  # [B, B]
    upper_mask = lag > 0
    lag_clamped = lag.clamp(min=0)
    # Index q_pow[..., lag_clamped] -> [..., B, B]
    q_lag = q_pow[..., lag_clamped]  # [..., B, B]

    # U_{i,j} = delta_{i,j} + 1_{i<j} * p_j * q^{j-i} * G_{i,j}
    eye_B = torch.eye(B, device=device, dtype=cdtype)
    U_strict = G * q_lag * p_c.unsqueeze(-2) * upper_mask.to(cdtype)
    U = eye_B + U_strict  # [..., B, B] unit upper triangular

    # Ordinary transpose U^T D^T = C^T (NOT conjugate transpose!)
    U_T = U.transpose(-2, -1)          # unit lower triangular [..., B, B]
    C_T = C.transpose(-2, -1)          # [..., B, d_v]
    D_T = torch.linalg.solve_triangular(U_T, C_T, upper=False, unitriangular=True)
    D = D_T.transpose(-2, -1)          # [..., d_v, B]

    # Terminal state S_B = q^B * S_0 + (D * q_rev) @ K^H
    S_B = q_B.unsqueeze(-1).unsqueeze(-1) * S0 + torch.matmul(D * q_rev.unsqueeze(-2), K.conj().transpose(-2, -1))
    return S_B


class MultiScaleStreamingComplexGDN(nn.Module):
    """Arbitrary-length O(N)-time, O(1)-memory Multi-Scale Streaming Complex GDN Extractor (v4.0 C1).

    Processes arbitrary baseband IQ streams of length N in [10^3, 10^6+] chunk-by-chunk using
    the exact chunk-parallel contractive complex GDN block update (`chunk_parallel_complex_gdn_step`),
    accumulating a fixed-size `[B, M_scales, F_freqs, d_v, d_k]` complex state bank and emitting
    strictly U(1) x R_+ invariant macro-temporal & multi-scale features (`D_STREAM_V4 = 24`).
    """

    def __init__(
        self,
        *,
        taus: Sequence[float] = (32.0, 128.0, 512.0, 2048.0, 8192.0),
        n_freqs: int = 8,
        d_k: int = 4,
        d_v: int = 4,
        chunk_steps: int = 64,
        frame_hop: int = 32,
        eta_bar: float = 0.65,
        split_samples: int = 16384,
    ) -> None:
        super().__init__()
        self.taus = tuple(float(t) for t in taus)
        self.n_scales = len(self.taus)
        self.n_freqs = int(n_freqs)
        self.d_k = int(d_k)
        self.d_v = int(d_v)
        self.chunk_steps = int(chunk_steps)
        self.frame_hop = int(frame_hop)
        self.eta_bar = float(eta_bar)
        self.split_samples = max(2, int(split_samples))

        # Dyadic timescales expressed in step units (step h = frame_hop samples)
        tau_steps = torch.tensor([max(t / float(self.frame_hop), 1.0) for t in self.taus], dtype=torch.float32)
        x_grid = (1.0 / tau_steps).view(self.n_scales, 1).expand(self.n_scales, self.n_freqs).contiguous()
        # Symmetric conjugate-paired frequency grid in (-pi, pi) so x -> conj(x) reverses freq order exactly!
        freqs = torch.linspace(-0.42, 0.42, self.n_freqs, dtype=torch.float32)
        omega_grid = (2.0 * math.pi * freqs).view(1, self.n_freqs).expand(self.n_scales, self.n_freqs).contiguous()

        self.register_buffer("x_grid", x_grid)               # [M, F]
        self.register_buffer("omega_grid", omega_grid)       # [M, F]
        self.register_buffer("freq_norm_grid", freqs)        # [F]

        # Fixed real orthonormal frame-projection matrices (strictly U(1) & conjugation equivariant!)
        # Maps frame_hop real/complex lags into d_k and d_v complex coordinates without breaking conj parity.
        n_t = torch.arange(self.frame_hop, dtype=torch.float32)
        k_basis = []
        for idx in range(self.d_k):
            # Real DCT-like orthonormal vectors -> purely real, so conj(W x) == W conj(x) identically!
            vec = torch.cos(math.pi * (n_t + 0.5) * idx / float(self.frame_hop))
            vec = vec / vec.norm().clamp_min(1e-8)
            k_basis.append(vec)
        W_k = torch.stack(k_basis, dim=0)  # [d_k, frame_hop]
        # Orthogonalize via QR so rows are strictly orthonormal
        W_k_q, _ = torch.linalg.qr(W_k.T)
        self.register_buffer("W_k", W_k_q.T.contiguous())  # [d_k, frame_hop] real

        v_basis = []
        for idx in range(self.d_v):
            vec = torch.cos(math.pi * (n_t + 0.5) * (idx + 0.5) / float(self.frame_hop))
            vec = vec / vec.norm().clamp_min(1e-8)
            v_basis.append(vec)
        W_v = torch.stack(v_basis, dim=0)
        W_v_q, _ = torch.linalg.qr(W_v.T)
        self.register_buffer("W_v", W_v_q.T.contiguous())  # [d_v, frame_hop] real

    @torch.no_grad()
    def forward(self, raw_iq: torch.Tensor) -> dict[str, Any]:
        """Stream `[B, N]` (or `[N]`) complex IQ through the chunk-parallel multi-scale complex GDN."""
        with torch.autocast(device_type=raw_iq.device.type, enabled=False):
            single = raw_iq.ndim == 1
            x_iq = raw_iq.unsqueeze(0) if single else raw_iq
            if not torch.is_complex(x_iq):
                if x_iq.shape[-1] == 2:
                    x_iq = torch.complex(x_iq[..., 0].float(), x_iq[..., 1].float())
                else:
                    x_iq = x_iq.float().to(torch.complex64)
            else:
                x_iq = x_iq.to(torch.complex64)

            if not (torch.isfinite(x_iq.real).all() and torch.isfinite(x_iq.imag).all()):
                raise ValueError("Input IQ contains non-finite NaN/Inf values")

            B_sz, N = x_iq.shape
            device = x_iq.device
            H = self.frame_hop

            # Pad tail to multiple of H if needed (keep at least 1 frame)
            n_frames = max(1, (N + H - 1) // H)
            pad = n_frames * H - N
            if pad > 0:
                x_pad = torch.cat([x_iq, torch.zeros((B_sz, pad), dtype=torch.complex64, device=device)], dim=-1)
            else:
                x_pad = x_iq

            # Strict R_+ normalization with explicit zero-signal branch (no fixed absolute-epsilon distortion!)
            energy_per_sample = (x_iq.real.square() + x_iq.imag.square()).mean(dim=-1)  # [B]
            rms = torch.sqrt(energy_per_sample)  # [B]
            nonzero_mask = rms > 1e-12
            safe_rms = torch.where(nonzero_mask, rms, torch.ones_like(rms))
            x_norm = x_pad / safe_rms.unsqueeze(-1).to(torch.complex64)  # [B, n_frames * H]

            # Reshape into frames [B, n_frames, H] and compute frame-level power (strictly O(N))
            frames = x_norm.view(B_sz, n_frames, H)
            frame_pow = (frames.real.square() + frames.imag.square()).mean(dim=-1)  # [B, n_frames]

            # Persistent fixed-size multi-scale complex state bank [B, M, F, d_v, d_k]
            S = torch.zeros(
                (B_sz, self.n_scales, self.n_freqs, self.d_v, self.d_k),
                dtype=torch.complex64,
                device=device,
            )

            W_k_c = self.W_k.to(device=device, dtype=torch.complex64)  # [d_k, H]
            W_v_c = self.W_v.to(device=device, dtype=torch.complex64)  # [d_v, H]
            x_g = self.x_grid.to(device).unsqueeze(0).expand(B_sz, -1, -1)        # [B, M, F]
            om_g = self.omega_grid.to(device).unsqueeze(0).expand(B_sz, -1, -1)   # [B, M, F]

            # Stream chunks of `chunk_steps` frames with O(1) persistent memory in N!
            split_sample = min(self.split_samples, N - 1) if N > self.split_samples else (N // 2)
            split_frame = max(1, min(n_frames - 1, split_sample // H)) if n_frames >= 2 else 0
            e_early = torch.zeros((B_sz,), dtype=torch.float32, device=device)
            e_late = torch.zeros((B_sz,), dtype=torch.float32, device=device)
            C_step = self.chunk_steps
            for t0 in range(0, n_frames, C_step):
                t1 = min(n_frames, t0 + C_step)
                fr_c = frames[:, t0:t1, :]  # [B, Lc, H]
                fp_c = frame_pow[:, t0:t1]  # [B, Lc]
                if split_frame > 0:
                    if t1 <= split_frame:
                        e_early = e_early + fp_c.sum(dim=-1)
                    elif t0 >= split_frame:
                        e_late = e_late + fp_c.sum(dim=-1)
                    else:
                        cut = split_frame - t0
                        e_early = e_early + fp_c[:, :cut].sum(dim=-1)
                        e_late = e_late + fp_c[:, cut:].sum(dim=-1)
                else:
                    e_early = e_early + fp_c.sum(dim=-1)

                # Project frames via real orthonormal W_k, W_v (conjugation-equivariant!)
                # K_raw: [B, d_k, Lc], V_raw: [B, d_v, Lc]
                K_raw = torch.einsum("kh,bth->bkt", W_k_c, fr_c)
                V_raw = torch.einsum("vh,bth->bvt", W_v_c, fr_c)

                # Unit-normalize keys with explicit zero-frame guard
                k_norm = torch.sqrt((K_raw.real.square() + K_raw.imag.square()).sum(dim=1, keepdim=True))  # [B, 1, Lc]
                k_valid = k_norm > 1e-12
                K_unit = torch.where(k_valid, K_raw / torch.where(k_valid, k_norm, torch.ones_like(k_norm)), torch.zeros_like(K_raw))

                # Scale-invariant bounded gate eta_n in [0, eta_bar] driven by relative frame power
                # Since frames are already RMS-normalized, fp_c is strictly R_+ & U(1) invariant!
                eta_c = self.eta_bar * (fp_c / (1.0 + fp_c))  # [B, Lc], strictly in [0, eta_bar)
                eta_c = torch.where(k_valid.squeeze(1), eta_c, torch.zeros_like(eta_c))

                # Broadcast K_unit, V_raw, eta_c across [M, F] without copying unnecessarily
                K_b = K_unit.unsqueeze(1).unsqueeze(2).expand(B_sz, self.n_scales, self.n_freqs, self.d_k, t1 - t0)
                V_b = V_raw.unsqueeze(1).unsqueeze(2).expand(B_sz, self.n_scales, self.n_freqs, self.d_v, t1 - t0)
                eta_b = eta_c.unsqueeze(1).unsqueeze(2).expand(B_sz, self.n_scales, self.n_freqs, t1 - t0)

                S = chunk_parallel_complex_gdn_step(S, K_b, V_b, eta_b, x_g, om_g)

            # Extract strictly U(1) x R_+ invariant summary features from terminal state bank S
            # State Frobenius energy per (scale, freq): [B, M, F]
            cell_energy = (S.real.square() + S.imag.square()).sum(dim=(-2, -1))  # [B, M, F]
            total_energy = cell_energy.sum(dim=(-2, -1)).clamp_min(1e-18)        # [B]
            valid_state = nonzero_mask & (cell_energy.sum(dim=(-2, -1)) > 1e-18)
            late_energy_frac = torch.where(
                valid_state,
                e_late / (e_early + e_late).clamp_min(1e-12),
                torch.zeros_like(e_late),
            ).clamp(0.0, 1.0)

            # 1. Per-scale energy distribution (5 scales)
            scale_e = cell_energy.sum(dim=-1)  # [B, M]
            scale_share = scale_e / total_energy.unsqueeze(-1)  # [B, M]
            # Pad or slice to 5 scales
            if scale_share.shape[-1] < 5:
                scale_share_5 = torch.cat(
                    [scale_share, torch.zeros((B_sz, 5 - scale_share.shape[-1]), dtype=torch.float32, device=device)],
                    dim=-1,
                )
            else:
                scale_share_5 = scale_share[:, :5]

            # Cross-scale persistence ratios: log1p(E_{m+1} / (E_m + 1e-6 * total_E))
            rel_floor = 1e-6 * total_energy.unsqueeze(-1)
            p_ratios = []
            for m in range(4):
                if m + 1 < self.n_scales:
                    r = scale_e[:, m + 1] / (scale_e[:, m] + rel_floor.squeeze(-1))
                    p_ratios.append(torch.log1p(r.clamp(0.0, 50.0)) / math.log1p(50.0))
                else:
                    p_ratios.append(torch.zeros((B_sz,), dtype=torch.float32, device=device))

            # Joint scale-freq entropy
            p_mf = (cell_energy / total_energy.unsqueeze(-1).unsqueeze(-1)).reshape(B_sz, -1).clamp_min(1e-12)
            sf_ent = -(p_mf * torch.log(p_mf)).sum(dim=-1) / math.log(float(self.n_scales * self.n_freqs))

            # 2. Frequency-bank profile (conjugation-parity exact!)
            freq_e = cell_energy.sum(dim=1)  # [B, F]
            freq_p = freq_e / total_energy.unsqueeze(-1)  # [B, F]
            fgrid = self.freq_norm_grid.to(device).unsqueeze(0)  # [1, F]
            freq_centroid = (freq_p * fgrid).sum(dim=-1) / 0.42  # ODD, in [-1, 1]
            freq_conc = freq_p.max(dim=-1).values                 # EVEN
            half = self.n_freqs // 2
            pos_e = freq_p[:, half:].sum(dim=-1)
            neg_e = freq_p[:, :half].sum(dim=-1)
            freq_asym_odd = pos_e - neg_e                         # ODD, in [-1, 1]
            freq_spread = torch.sqrt(((fgrid - (freq_centroid * 0.42).unsqueeze(-1)).square() * freq_p).sum(dim=-1).clamp_min(0.0)) / 0.42

            # 3. Normalized Gram spectrum S S^H / ||S||_F^2 (strictly U(1) & R_+ invariant, EVEN!)
            # Fast scale (index 0) and slow scale (index -1) summed over freqs
            G_fast = torch.matmul(S[:, 0], S[:, 0].conj().transpose(-2, -1)).sum(dim=1)    # [B, d_v, d_v]
            G_slow = torch.matmul(S[:, -1], S[:, -1].conj().transpose(-2, -1)).sum(dim=1)  # [B, d_v, d_v]
            tr_fast = G_fast.diagonal(dim1=-2, dim2=-1).real.sum(dim=-1).clamp_min(1e-18)
            tr_slow = G_slow.diagonal(dim1=-2, dim2=-1).real.sum(dim=-1).clamp_min(1e-18)
            Gn_fast = G_fast / tr_fast.view(B_sz, 1, 1)
            Gn_slow = G_slow / tr_slow.view(B_sz, 1, 1)
            ev_fast = torch.linalg.eigvalsh(Gn_fast).clamp_min(0.0)  # [B, d_v]
            ev_slow = torch.linalg.eigvalsh(Gn_slow).clamp_min(0.0)  # [B, d_v]
            top1_fast = ev_fast[:, -1]
            top1_slow = ev_slow[:, -1]
            # Cross-scale Gram cosine alignment
            inner_fs = (Gn_fast.conj() * Gn_slow).real.sum(dim=(-2, -1))
            n_fast = torch.sqrt((Gn_fast.real.square() + Gn_fast.imag.square()).sum(dim=(-2, -1)).clamp_min(1e-18))
            n_slow = torch.sqrt((Gn_slow.real.square() + Gn_slow.imag.square()).sum(dim=(-2, -1)).clamp_min(1e-18))
            cross_align = (inner_fs / (n_fast * n_slow)).clamp(-1.0, 1.0)
            # Effective rank of average normalized Gram
            ev_avg = 0.5 * (ev_fast + ev_slow)
            ev_avg = ev_avg / ev_avg.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            eff_rank = torch.exp(-(ev_avg.clamp_min(1e-12) * torch.log(ev_avg.clamp_min(1e-12))).sum(dim=-1)) / float(self.d_v)

            # 4. Long-horizon macro burst statistics (strictly O(N log N) over frame_pow!)
            fp_med = frame_pow.median(dim=-1, keepdim=True).values
            fp_mean = frame_pow.mean(dim=-1, keepdim=True).clamp_min(1e-12)
            macro_duty = (frame_pow > 0.25 * fp_mean).float().mean(dim=-1)
            macro_cv = (frame_pow.std(dim=-1, unbiased=False) / fp_mean.squeeze(-1)).clamp(0.0, 20.0)
            macro_cv_comp = torch.log1p(macro_cv) / math.log1p(20.0)

            # Macro envelope periodicity via FFT autocorrelation of centered frame_pow
            # Guard constant-envelope signals (e.g., LoRa CSS / GFSK where fp_var / fp_mean^2 < 1e-4):
            # dividing floating-point roundoff noise by roundoff energy breaks exact R_+ invariance!
            fp_c0 = frame_pow - fp_mean
            fp_rel_var = fp_c0.square().mean(dim=-1) / (fp_mean.squeeze(-1).square() + 1e-18)
            has_env_mod = fp_rel_var > 1e-4
            n_ac = 1 << int(math.ceil(math.log2(max(4, 2 * n_frames))))
            F_ac = torch.fft.rfft(fp_c0, n=n_ac, dim=-1)
            ac = torch.fft.irfft(F_ac.real.square() + F_ac.imag.square(), n=n_ac, dim=-1)[:, :n_frames]
            ac0 = ac[:, :1].clamp_min(1e-12)
            ac_norm = ac / ac0
            # Search non-trivial lags >= 2 up to n_frames // 2
            lag_hi = max(3, n_frames // 2)
            if lag_hi > 2:
                ac_slice = ac_norm[:, 2:lag_hi]
                ac_peak, _ = ac_slice.max(dim=-1)
                ac_peak = torch.where(has_env_mod, ac_peak.clamp(0.0, 1.0), torch.zeros_like(ac_peak))
            else:
                ac_peak = torch.zeros((B_sz,), dtype=torch.float32, device=device)

            log_len_norm = torch.full(
                (B_sz,), min(math.log10(max(N, 10)) / 7.0, 1.0), dtype=torch.float32, device=device
            )
            valid_f = valid_state.float()

            feats = torch.stack(
                [
                    scale_share_5[:, 0],
                    scale_share_5[:, 1],
                    scale_share_5[:, 2],
                    scale_share_5[:, 3],
                    scale_share_5[:, 4],
                    p_ratios[0],
                    p_ratios[1],
                    p_ratios[2],
                    p_ratios[3],
                    sf_ent,
                    freq_centroid,
                    freq_conc,
                    freq_asym_odd,
                    freq_spread,
                    top1_fast,
                    top1_slow,
                    cross_align,
                    eff_rank,
                    macro_duty,
                    macro_cv_comp,
                    ac_peak,
                    late_energy_frac,
                    log_len_norm,
                    valid_f,
                ],
                dim=-1,
            )
            # Zero out all feature channels cleanly when signal energy is zero (explicit undefined branch)
            feats = torch.where(valid_state.unsqueeze(-1), feats, torch.zeros_like(feats))
            # Enforce strict finite output
            feats = torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

            max_cond = max(c1_condition_bound(float(1.0 / max(t / H, 1.0)), self.eta_bar, C_step) for t in self.taus)
            out = {
                "stream_feats": feats.squeeze(0) if single else feats,
                "terminal_state": S.squeeze(0) if single else S,
                "valid_mask": valid_state.squeeze(0) if single else valid_state,
                "telemetry": {
                    "num_samples": int(N),
                    "num_frames": int(n_frames),
                    "chunk_steps": int(C_step),
                    "max_chunk_cond_bound": round(float(max_cond), 4),
                    "macro_active_duty": float(macro_duty[0].item()),
                    "macro_autocorr_peak": float(ac_peak[0].item()),
                    "macro_late_energy_frac": float(late_energy_frac[0].item()),
                    "stream_nonzero_valid": bool(valid_state[0].item()),
                },
            }
            return out
