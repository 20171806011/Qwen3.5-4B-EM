"""Qwen3.5-4B-EM v2.5 / v3.0-alpha Zero-Training L0 Universal EM Physical Invariant Engine.

All operators execute strictly in FP32 / complex64 (`torch.autocast(..., enabled=False)`), accept `[B, N]`
(or `[N]`) complex IQ tensors on CPU or CUDA, and enforce:
  1. Strict U(1) global phase invariance (`x -> e^{i phi} x`, delta < 1e-5 away from zero).
  2. Strict AGC scale invariance (`x -> c x` for `c > 0`, delta < 1e-5 away from zero).
  3. Unknown sample-rate (`f_s`) dimensionless / rate-invariant class features cleanly partitioned from
     rate-covariant parameter estimates (`cp_lag_norm`, `caf_conj_alpha_norm`, `caf_nonconj_alpha_norm`).
  4. Blind residual CFO resilience via un-derotated circular cumulants (`C42`, `C63_circ`) + spectral-centroid &
     4th/2nd-power sub-bin FFT derotation for phase-sensitive cumulants (`C20`, `C40`, `C41`, `C63`).
  5. Calibrated 2D TF CFAR multi-emitter ROI proposal (boxcar/Bartlett smoothing + Gamma quantile noise floor
     + prominence/area gating -> >= 98% zero-ROI abstention on pure AWGN) with per-ROI baseband shift,
     raised-cosine bandpass, zoom decimation, and adaptive sub-operator extraction (`D_ROI = 58`).
  6. Decoupled L0 signal-informativeness gate (`INFO_OK`, `ABSTAIN_NULL`, `ABSTAIN_NOISE`) that preserves
     structured unknown/OOD protocols intact for downstream protocol-level OOD detection.
"""
from __future__ import annotations

import math
from typing import Mapping, Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GeneralizedHWComplexLiftOp(nn.Module):
    """Unified R_+ x Heisenberg-Weyl equivariant complex Gabor/STFT lift + transport invariants (Dot #91-A).

    For `gx[n] = a * exp(i*phi) * exp(2*pi*i*nu*n) * x[n - d]`:
      `Z_h(t, f) = sum_l x[t + l] * conj(w_h[l]) * exp(-2*pi*i*f*l)`
    satisfies exact covariance `Z'(t, f) = a * exp(i*(phi + 2*pi*nu*t)) * Z(t - d, f - nu)` in the valid
    interior (and exact cyclic covariance on circular domain). Transport `P_delta u(t, f) = exp(-2*pi*i*f*dt) u(t+dt, f+df)`
    makes `Gamma_{delta, h, h'} = conj(u_h) * P_delta u_{h'}` strictly invariant to local phase!
    """

    def __init__(self, win_len: int = 32, n_windows: int = 2, n_freqs: int = 32) -> None:
        super().__init__()
        self.win_len = int(win_len)
        self.n_windows = int(n_windows)
        self.n_freqs = int(n_freqs)
        # Initialize orthogonalized Hann + Gaussian-derivative window bank
        t = torch.linspace(-1.0, 1.0, win_len, dtype=torch.float64)
        w0 = 0.5 * (1.0 + torch.cos(math.pi * t))
        w1 = t * torch.exp(-2.5 * t.pow(2))
        ws = [w0 / w0.norm(), w1 / w1.norm()]
        for k in range(2, n_windows):
            wk = torch.cos((k + 1) * math.pi * t * 0.5) * w0
            ws.append(wk / wk.norm())
        W = torch.stack(ws[:n_windows], dim=0).to(torch.complex64)  # [H, L]
        self.register_buffer("windows_re", W.real.clone())
        self.register_buffer("windows_im", W.imag.clone())

    def lift_dtft(
        self,
        x: torch.Tensor,
        freqs: torch.Tensor,
        *,
        stride: int = 1,
        normalize_rms: bool = False,
    ) -> torch.Tensor:
        """Exact direct DTFT lift at arbitrary (even fractional/off-grid!) frequencies `freqs [F]`.

        x: [B, N] complex64/complex128 -> returns Z: [B, T, F, H] with `T = (N - L)//stride + 1`.
        """
        dtype = x.dtype
        rdtype = torch.float64 if dtype == torch.complex128 else torch.float32
        W = torch.complex(self.windows_re.to(rdtype), self.windows_im.to(rdtype))  # [H, L]
        bsz, n_samp = x.shape
        L = self.win_len
        if normalize_rms:
            rms = torch.sqrt((x.real.pow(2) + x.imag.pow(2)).mean(dim=-1, keepdim=True).clamp_min(0.0))
            x = torch.where(rms > 1e-12, x / rms.clamp_min(1e-12), torch.zeros_like(x))
        # Unfold windows: [B, T, L]
        patches = x.unfold(dimension=1, size=L, step=int(stride))  # [B, T, L]
        ell = torch.arange(L, dtype=rdtype, device=x.device)
        ang = (-2.0 * math.pi) * (freqs.to(rdtype).unsqueeze(1) * ell.unsqueeze(0))  # [F, L]
        E = torch.complex(torch.cos(ang), torch.sin(ang))  # [F, L]
        # Z[b, t, f, h] = sum_l patches[b, t, l] * conj(W[h, l]) * E[f, l]
        K = E.unsqueeze(1) * torch.conj(W).unsqueeze(0)  # [F, H, L]
        return torch.einsum("btl,fhl->btfh", patches, K)

    def transport_invariants(self, Z: torch.Tensor, freqs: torch.Tensor, dt: int = 1) -> torch.Tensor:
        """Compute local-phase-invariant transport cross-correlation `Gamma_{dt}(t, f, h, h')`."""
        rdtype = torch.float64 if Z.dtype == torch.complex128 else torch.float32
        phase = (-2.0 * math.pi) * (freqs.to(rdtype) * float(dt))
        trans = torch.complex(torch.cos(phase), torch.sin(phase)).view(1, 1, -1, 1)
        u0 = Z[:, :-dt]
        u1 = Z[:, dt:] * trans
        return torch.einsum("btfh,btfk->btfhk", torch.conj(u0), u1)


# ---------------------------------------------------------------------------
# Canonical Feature Schemas & Parity Metadata
# ---------------------------------------------------------------------------

HW_TF_FEATURE_NAMES: tuple[str, ...] = (
    "chirp_slope_norm",
    "chirp_linearity",
    "chirp_up_down_asym",
    "tf_ridge_coherence",
    "hop_rate_norm",
    "hop_freq_std",
    "hop_dwell_cv",
    "tf_entropy_norm",
    "fsk_bimodality",
    "fsk_tone_sep_norm",
    "spectral_peak_ratio",
    "spectral_flatness",
    "pulse_duty",
    "pulse_crest_ratio",
    "burst_cadence_peak",
    "gamma_dt_mag",
)
D_HW: int = len(HW_TF_FEATURE_NAMES)  # 16
HW_TF_ODD_MASK: tuple[bool, ...] = tuple(
    name in ("chirp_slope_norm", "chirp_up_down_asym") for name in HW_TF_FEATURE_NAMES
)

CAF_FEATURE_NAMES: tuple[str, ...] = (
    "cp_peak_mag",
    "cp_lag_norm",
    "cp_peak_prominence",
    "cp_coh_re",
    "cp_coh_im",
    "cp_harmonic_ratio",
    "caf_conj_peak_mag",
    "caf_conj_alpha_norm",
    "caf_nonconj_peak_mag",
    "caf_nonconj_alpha_norm",
    "caf_alpha_prominence",
    "caf_harmonic_comb_ratio",
    "x2_msk_tone_prom",
)
D_CAF: int = len(CAF_FEATURE_NAMES)  # 13
CAF_ODD_MASK: tuple[bool, ...] = tuple(name == "cp_coh_im" for name in CAF_FEATURE_NAMES)

CAF_RATE_COVARIANT_NAMES: tuple[str, ...] = (
    "cp_lag_norm",
    "caf_conj_alpha_norm",
    "caf_nonconj_alpha_norm",
)
CAF_RATE_INVARIANT_NAMES: tuple[str, ...] = tuple(
    name for name in CAF_FEATURE_NAMES if name not in CAF_RATE_COVARIANT_NAMES
)

CUM_FEATURE_NAMES: tuple[str, ...] = (
    "log_c20_mag",
    "log_c40_mag",
    "log_c41_mag",
    "c42_signed_log",
    "c63_circ_signed_log",
    "c63_derot_mag",
    "rel_c40_c20_cos",
    "rel_c40_c20_sin",
    "rel_c41_c20_cos",
    "rel_c41_c20_sin",
    "log_c40_deb_mag",
    "c42_deb_signed_log",
    "c63_deb_mag",
    "sps_valid",
    "sym_rate_norm",
    "log_c40_1sps_mag",
    "c42_1sps_signed_log",
    "c63_1sps_signed_log",
    "m84_1sps_log",
    "i_kurt_1sps_log",
    "amp_ring_spread_1sps",
)
D_CUM: int = len(CUM_FEATURE_NAMES)  # 21
CUM_ODD_MASK: tuple[bool, ...] = tuple(
    name in ("rel_c40_c20_sin", "rel_c41_c20_sin") for name in CUM_FEATURE_NAMES
)

INST_FEATURE_NAMES: tuple[str, ...] = (
    "papr_db_scaled",
    "crest_factor",
    "env_cv",
    "env_kurtosis_log",
    "env_skewness",
    "env_iqr_ratio",
    "cm_deviation",
    "inst_freq_std",
    "inst_freq_abs_mean",
    "inst_freq_kurtosis_log",
    "inst_freq_bimodality",
    "active_duty_frac",
    "inst_df_kurtosis_log",
    "inst_freq_edge_dwell_ratio",
)
D_INST: int = len(INST_FEATURE_NAMES)  # 14
INST_ODD_MASK: tuple[bool, ...] = (False,) * D_INST

ROI_GEOM_FEATURE_NAMES: tuple[str, ...] = (
    "valid",
    "fc_norm",
    "bw_norm",
    "t_start_norm",
    "t_end_norm",
    "snr_db_scaled",
    "rel_power",
    "occupancy_ratio",
    "overlap_unresolved",
)
D_ROI_GEOM: int = len(ROI_GEOM_FEATURE_NAMES)  # 9
ROI_GEOM_ODD_MASK: tuple[bool, ...] = tuple(name == "fc_norm" for name in ROI_GEOM_FEATURE_NAMES)

D_ROI: int = D_ROI_GEOM + D_HW + D_CAF + D_CUM + D_INST  # 73
ROI_FEATURE_NAMES: tuple[str, ...] = (
    ROI_GEOM_FEATURE_NAMES
    + tuple(f"hw_{n}" for n in HW_TF_FEATURE_NAMES)
    + tuple(f"caf_{n}" for n in CAF_FEATURE_NAMES)
    + tuple(f"cum_{n}" for n in CUM_FEATURE_NAMES)
    + tuple(f"inst_{n}" for n in INST_FEATURE_NAMES)
)
ROI_ODD_MASK: tuple[bool, ...] = (
    ROI_GEOM_ODD_MASK + HW_TF_ODD_MASK + CAF_ODD_MASK + CUM_ODD_MASK + INST_ODD_MASK
)

RATE_COVARIANT_GLOBAL_NAMES: tuple[str, ...] = (
    "hw_chirp_slope_norm",
    "hw_hop_rate_norm",
    "hw_fsk_tone_sep_norm",
    "hw_gamma_dt_mag",
    "caf_cp_lag_norm",
    "caf_caf_conj_alpha_norm",
    "caf_caf_nonconj_alpha_norm",
    "cum_sym_rate_norm",
)

# ---------------------------------------------------------------------------
# Internal Numerics & Normalization Utilities
# ---------------------------------------------------------------------------

_EPS_RMS = 1e-9
_EPS = 1e-8


def _as_complex_batch(
    raw_iq: torch.Tensor | np.ndarray,
    *,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, bool]:
    """Promote `[N]` or `[B, N]` IQ (complex or real/2-channel) to `[B, N]` complex64."""
    was_1d = False
    if isinstance(raw_iq, np.ndarray):
        arr = np.asarray(raw_iq)
        if np.iscomplexobj(arr):
            arr_c = arr if arr.dtype in (np.complex64, np.complex128) else arr.astype(np.complex64, copy=False)
            t = torch.from_numpy(arr_c)
        elif arr.ndim >= 1 and arr.shape[-1] == 2:
            f_dtype = np.float64 if arr.dtype == np.float64 else np.float32
            t = torch.complex(
                torch.from_numpy(arr[..., 0].astype(f_dtype, copy=False)),
                torch.from_numpy(arr[..., 1].astype(f_dtype, copy=False)),
            )
        else:
            f_dtype = np.float64 if arr.dtype == np.float64 else np.float32
            t = torch.complex(
                torch.from_numpy(arr.astype(f_dtype, copy=False)),
                torch.zeros(arr.shape, dtype=torch.float64 if f_dtype == np.float64 else torch.float32),
            )
    elif isinstance(raw_iq, torch.Tensor):
        t = raw_iq
        if t.is_complex():
            t = t if t.dtype in (torch.complex64, torch.complex128) else t.to(torch.complex64)
        elif t.ndim >= 1 and t.shape[-1] == 2:
            t = torch.complex(t[..., 0].to(torch.float32), t[..., 1].to(torch.float32))
        else:
            t = torch.complex(t.to(torch.float32), torch.zeros_like(t, dtype=torch.float32))
    else:
        raise TypeError(f"Unsupported raw_iq type: {type(raw_iq)!r}")

    if t.ndim == 1:
        t = t.unsqueeze(0)
        was_1d = True
    elif t.ndim != 2:
        raise ValueError(f"Expected 1D [N] or 2D [B, N] IQ tensor, got shape {tuple(t.shape)}")

    if device is not None and t.device != device:
        t = t.to(device)
    t = torch.where(torch.isfinite(t.real) & torch.isfinite(t.imag), t, torch.zeros_like(t))
    return t.contiguous(), was_1d


def _rms_and_unit_norm(
    x: torch.Tensor,
    *,
    zero_mean: bool = False,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(u, raw_rms, is_null)` where `u` has RMS=1 (or 0 if null), strictly U(1)/AGC clean."""
    xc = x.to(out_dtype) if out_dtype is not None else x
    raw_rms = torch.sqrt((xc.real * xc.real + xc.imag * xc.imag).mean(dim=-1).clamp_min(0.0))
    is_null = raw_rms <= _EPS_RMS
    if zero_mean:
        y = xc - xc.mean(dim=-1, keepdim=True)
        y_rms = torch.sqrt((y.real * y.real + y.imag * y.imag).mean(dim=-1).clamp_min(0.0))
        effective_null = is_null | (y_rms <= _EPS_RMS)
    else:
        y = xc
        y_rms = raw_rms
        effective_null = is_null
    inv = torch.where(effective_null, torch.zeros_like(y_rms), 1.0 / y_rms.clamp_min(_EPS_RMS))
    u = y * inv.unsqueeze(-1)
    return u, raw_rms, effective_null


def _complex_abs2(z: torch.Tensor) -> torch.Tensor:
    """Fast squared magnitude `|z|^2 = Re(z)^2 + Im(z)^2` avoiding slow CPU `std::complex::abs`."""
    return z.real * z.real + z.imag * z.imag


def _complex_abs(z: torch.Tensor) -> torch.Tensor:
    """Fast magnitude `sqrt(Re(z)^2 + Im(z)^2)` matching `z.abs()` within machine precision."""
    return torch.sqrt((z.real * z.real + z.imag * z.imag).clamp_min(0.0))


def _quantiles_lastdim(x: torch.Tensor, probs: Sequence[float]) -> torch.Tensor:
    """Fast linear-interpolated quantiles along last dim `[..., N]` -> `[..., len(probs)]`."""
    if x.device.type != "cpu" or x.requires_grad or x.shape[-1] <= 32:
        q_t = torch.tensor(list(probs), dtype=x.dtype, device=x.device)
        out = torch.quantile(x, q_t, dim=-1)
        return out.movedim(0, -1)
    arr = x.detach().numpy()
    n = int(arr.shape[-1])
    if n == 0:
        return torch.zeros((*x.shape[:-1], len(probs)), dtype=x.dtype, device=x.device)
    flat = arr.reshape(-1, n)
    idx_set: list[int] = []
    specs: list[tuple[int, int, float]] = []
    for p in probs:
        pos = float(p) * float(n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        frac = pos - float(lo)
        specs.append((lo, hi, frac))
        idx_set.append(lo)
        if hi != lo:
            idx_set.append(hi)
    kth = sorted(set(idx_set))
    part = np.partition(flat, kth, axis=-1)
    cols = [part[:, lo] * (1.0 - frac) + part[:, hi] * frac if hi != lo else part[:, lo] for lo, hi, frac in specs]
    out_np = np.stack(cols, axis=-1).reshape(*x.shape[:-1], len(probs))
    return torch.from_numpy(out_np).to(dtype=x.dtype)


def _run_length_bucketed(
    raw_iq: torch.Tensor | np.ndarray,
    lengths: torch.Tensor | None,
    fn: Any,
) -> torch.Tensor:
    """Execute `fn` on exact-length buckets when `lengths` varies so zero-padding never corrupts statistics."""
    x_in, was_1d = _as_complex_batch(raw_iq)
    if lengths is None:
        out = fn(x_in)
        return out.squeeze(0) if was_1d else out

    bsz, n_samp = x_in.shape
    len_t = torch.as_tensor(lengths, dtype=torch.long, device=x_in.device).reshape(-1)
    if len_t.numel() != bsz:
        raise ValueError(f"Expected lengths of shape [{bsz}], got {tuple(len_t.shape)}")
    len_t = len_t.clamp(min=1, max=n_samp)
    unique_lens = len_t.tolist()
    if len(set(unique_lens)) == 1 and unique_lens[0] == n_samp:
        out = fn(x_in)
        return out.squeeze(0) if was_1d else out

    buckets: dict[int, list[int]] = {}
    for b_idx, l_val in enumerate(unique_lens):
        buckets.setdefault(int(l_val), []).append(b_idx)

    out_full: torch.Tensor | None = None
    for l_val, idx_list in buckets.items():
        idx_t = torch.tensor(idx_list, dtype=torch.long, device=x_in.device)
        sub_out = fn(x_in[idx_t, :l_val])
        if out_full is None:
            out_full = torch.zeros((bsz, sub_out.shape[-1]), dtype=sub_out.dtype, device=sub_out.device)
        out_full[idx_t] = sub_out
    assert out_full is not None
    return out_full.squeeze(0) if was_1d else out_full


_WINDOW_CACHE: dict[tuple[str, int, float, str], torch.Tensor] = {}
_WINDOW_F32_CACHE: dict[tuple[str, int, float, str], torch.Tensor] = {}
_STFT_FREQ_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _get_stft_window(w_len: int, window: str, kaiser_beta: float, device: torch.device) -> torch.Tensor:
    key = (str(window).lower(), int(w_len), float(kaiser_beta), str(device))
    cached = _WINDOW_CACHE.get(key)
    if cached is not None:
        return cached
    t = torch.arange(w_len, dtype=torch.float64, device=device)
    win_key = key[0]
    if win_key == "hann":
        win = 0.5 * (1.0 - torch.cos(2.0 * math.pi * t / float(w_len)))
    elif win_key in ("blackman_harris", "blackman-harris", "bh4"):
        ang = (2.0 * math.pi / float(w_len)) * t
        win = (
            0.35875
            - 0.48829 * torch.cos(ang)
            + 0.14128 * torch.cos(2.0 * ang)
            - 0.01168 * torch.cos(3.0 * ang)
        )
    elif win_key == "kaiser":
        win = torch.kaiser_window(w_len, periodic=True, beta=float(kaiser_beta), dtype=torch.float64, device=device)
    else:
        raise ValueError(f"Unsupported STFT window: {window!r}")
    win = (win / win.norm().clamp_min(1e-12)).contiguous()
    _WINDOW_CACHE[key] = win
    _WINDOW_F32_CACHE[key] = win.to(torch.float32).contiguous()
    return win


def _stft_power(
    u: torch.Tensor,
    *,
    win_len: int,
    hop_len: int,
    window: str = "hann",
    kaiser_beta: float = 9.0,
    complex_dtype: torch.dtype = torch.complex128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Safe FFT-STFT on `[B, N]` complex returning `(S_complex [B, T, F], P_power [B, T, F], freqs [F])`.

    Supports `window in {"hann", "blackman_harris", "kaiser"}` (default `"hann"` strictly unchanged).
    Runs FFT in complex128 by default so symmetric-tie/ratio deltas stay < 1e-6 under U(1) & AGC.
    Pads short signals safely so `unfold` never crashes even for arbitrary `N >= 1`.
    """
    bsz, n_samp = u.shape
    w_len = int(win_len)
    h_len = max(1, int(hop_len))
    u_c = u if u.dtype == complex_dtype else u.to(complex_dtype)
    if n_samp < w_len:
        u_c = F.pad(u_c, (0, w_len - n_samp))
    frames = u_c.unfold(dimension=1, size=w_len, step=h_len)  # [B, T, w_len]
    win = _get_stft_window(w_len, window, kaiser_beta, u.device)
    if complex_dtype == torch.complex64:
        win_f = _WINDOW_F32_CACHE[(str(window).lower(), int(w_len), float(kaiser_beta), str(u.device))]
    else:
        win_f = win
    frames_w = frames * win_f.view(1, 1, w_len)
    spec = torch.fft.fftshift(torch.fft.fft(frames_w, dim=-1), dim=-1)  # [B, T, F]
    pwr = (spec.real * spec.real + spec.imag * spec.imag).to(torch.float64)
    fkey = (w_len, str(u.device))
    freqs = _STFT_FREQ_CACHE.get(fkey)
    if freqs is None:
        freqs = torch.fft.fftshift(torch.fft.fftfreq(w_len, d=1.0, device=u.device)).to(torch.float64)
        _STFT_FREQ_CACHE[fkey] = freqs
    return spec, pwr, freqs


def _skew_and_kurtosis(vals: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(skewness, excess_kurtosis)` along last dim `[B, M]` safely."""
    if mask is None:
        n_m = int(vals.shape[-1])
        if n_m < 4:
            z0 = torch.zeros(vals.shape[:-1], dtype=torch.float32, device=vals.device)
            return z0, z0
        mu = vals.mean(dim=-1, keepdim=True)
        diff = vals - mu
        var = (diff * diff).mean(dim=-1, keepdim=True)
        std = torch.sqrt(var + 1e-8)
        z = diff / std
        z2 = z * z
        skew = (z2 * z).mean(dim=-1)
        kurt = (z2 * z2).mean(dim=-1) - 3.0
        return skew.to(torch.float32), kurt.to(torch.float32)
    m_f = mask.to(vals.dtype if vals.dtype == torch.float64 else torch.float32)
    m_sum = m_f.sum(dim=-1)
    cnt = m_sum.unsqueeze(-1).clamp_min(1.0)
    mu = (vals * m_f).sum(dim=-1, keepdim=True) / cnt
    diff = (vals - mu) * m_f
    var = (diff * diff).sum(dim=-1, keepdim=True) / cnt
    std = torch.sqrt(var + 1e-8)
    z = (diff / std) * m_f
    z2 = z * z
    cnt_s = cnt.squeeze(-1)
    skew = (z2 * z).sum(dim=-1) / cnt_s
    kurt = (z2 * z2).sum(dim=-1) / cnt_s - 3.0
    valid_cnt = m_sum >= 4.0
    z_zero = torch.zeros_like(skew)
    skew = torch.where(valid_cnt, skew, z_zero).to(torch.float32)
    kurt = torch.where(valid_cnt, kurt, z_zero).to(torch.float32)
    return skew, kurt


# ---------------------------------------------------------------------------
# 1. Generalized R_+ x Heisenberg-Weyl Time-Frequency Operator (16 features)
# ---------------------------------------------------------------------------

_HW_GRID_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_HW_FAR_CACHE: dict[tuple[int, str], torch.Tensor] = {}
_HW_TRANSP_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}


class UniversalHWTimeFreqOp(nn.Module):
    """Multi-scale FFT-STFT + `GeneralizedHWComplexLiftOp` transport invariants -> `[B, 16]`."""

    def __init__(
        self,
        hw_win_len: int = 32,
        n_windows: int = 2,
        n_freqs: int = 32,
        short_win: int = 64,
        short_hop: int = 32,
        long_win: int = 256,
        long_hop: int = 64,
    ) -> None:
        super().__init__()
        self.hw_lift = GeneralizedHWComplexLiftOp(win_len=hw_win_len, n_windows=n_windows, n_freqs=n_freqs)
        self.short_win = int(short_win)
        self.short_hop = int(short_hop)
        self.long_win = int(long_win)
        self.long_hop = int(long_hop)
        self.n_freqs = int(n_freqs)

    def lift_dtft(
        self,
        x: torch.Tensor,
        freqs: torch.Tensor,
        *,
        stride: int = 1,
        normalize_rms: bool = False,
    ) -> torch.Tensor:
        """Delegate exact DTFT lift to `GeneralizedHWComplexLiftOp` with safe short-input padding."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_c, _ = _as_complex_batch(x)
            if x_c.shape[1] < self.hw_lift.win_len:
                x_c = F.pad(x_c, (0, self.hw_lift.win_len - x_c.shape[1]))
            return self.hw_lift.lift_dtft(x_c, freqs, stride=stride, normalize_rms=normalize_rms)

    def transport_invariants(self, Z: torch.Tensor, freqs: torch.Tensor, dt: int = 1) -> torch.Tensor:
        with torch.autocast(device_type=Z.device.type, enabled=False):
            return self.hw_lift.transport_invariants(Z, freqs, dt=dt)

    def forward(
        self,
        raw_iq: torch.Tensor | np.ndarray,
        *,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _run_length_bucketed(raw_iq, lengths, self._forward_batch)

    def _forward_batch(
        self,
        x_in: torch.Tensor,
        *,
        _pre_u: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        dev = x_in.device
        with torch.autocast(device_type=dev.type, enabled=False):
            if _pre_u is not None:
                u64, is_null = _pre_u
            else:
                u64, _rms, is_null = _rms_and_unit_norm(x_in, zero_mean=False, out_dtype=torch.complex128)
            u = u64.to(torch.complex64)
            bsz, n_samp = u.shape

            # Adaptive STFT window sizes so arbitrary N >= 32 executes safely without truncation/crashes
            s_win = min(self.short_win, 1 << max(4, int(math.floor(math.log2(max(16, n_samp))))))
            s_win = max(16, s_win)
            s_hop = max(4, s_win // 2)
            l_win = min(self.long_win, 1 << max(5, int(math.floor(math.log2(max(32, n_samp))))))
            l_win = max(32, l_win)
            l_hop = max(8, l_win // 4)

            _, p_short64, _f_short64 = _stft_power(u64, win_len=s_win, hop_len=s_hop)  # [B, Ts, Fs] float64
            _, p_long64, _f_long64 = _stft_power(u64, win_len=l_win, hop_len=l_hop)     # [B, Tl, Fl] float64

            # 1. Chirp & TF Ridge invariants (unshifted FFT correlation avoids 2x fftshift inside loop!)
            ts = int(p_short64.shape[1])
            fs = int(p_short64.shape[2])
            frame_e = p_short64.sum(dim=-1)  # [B, Ts]
            active_f = frame_e > (0.15 * frame_e.mean(dim=-1, keepdim=True).clamp_min(1e-18))

            gkey = (fs, str(dev))
            g_cached = _HW_GRID_CACHE.get(gkey)
            if g_cached is None:
                shifts_u = torch.fft.fftfreq(fs, d=1.0, device=dev).to(torch.float32)
                nonzero_u = shifts_u.abs() > (0.5 / float(fs))
                pos_u = ((shifts_u > (0.5 / float(fs))) & (shifts_u < 0.25)).to(torch.float32)
                neg_u = ((shifts_u < -(0.5 / float(fs))) & (shifts_u > -0.25)).to(torch.float32)
                f_shifted = torch.fft.fftshift(shifts_u)
                f_ang = (2.0 * math.pi) * f_shifted
                cs_mat = torch.stack((torch.cos(f_ang), torch.sin(f_ang)), dim=-1)  # [fs, 2] float32
                g_cached = (shifts_u, nonzero_u, pos_u, neg_u, cs_mat)
                _HW_GRID_CACHE[gkey] = g_cached
            shifts_u, nonzero_u, pos_u, neg_u, cs_mat = g_cached

            p_short32 = p_short64.to(torch.float32)
            if dev.type == "cpu" and not p_short32.requires_grad:
                ps_np = p_short32.detach().numpy()
                pl_np = p_long64.detach().numpy()
                fe_np = frame_e.detach().numpy()
                act_np = active_f.detach().numpy()
                sh_np = shifts_u.detach().numpy()
                nz_np = nonzero_u.detach().numpy()
                pos_np = pos_u.detach().numpy()
                neg_np = neg_u.detach().numpy()
                cs_np = cs_mat.detach().numpy()

                if ts >= 2:
                    p_norm_np = ps_np / np.maximum(np.sqrt((ps_np * ps_np).sum(axis=-1, keepdims=True)), 1e-12)
                    fp_all = torch.fft.rfft(torch.from_numpy(p_norm_np), dim=-1)
                    dt_cands = [1, 4] if ts >= 6 else [1]
                    best_slope_np = np.zeros((bsz,), dtype=np.float32)
                    best_lin_np = np.zeros((bsz,), dtype=np.float32)
                    best_asym_np = np.zeros((bsz,), dtype=np.float32)
                    best_coh_np = np.zeros((bsz,), dtype=np.float32)
                    for dt_k in dt_cands:
                        pm = (act_np[:, :-dt_k] & act_np[:, dt_k:]).astype(np.float32)
                        cs_k = torch.fft.irfft(fp_all[:, dt_k:, :] * torch.conj(fp_all[:, :-dt_k, :]), n=fs, dim=-1).detach().numpy()
                        pm_sum = np.maximum(pm.sum(axis=1, keepdims=True), 1.0)
                        corr_mean = (cs_k * pm[:, :, None]).sum(axis=1) / pm_sum
                        corr_nz = np.where(nz_np[None, :], corr_mean, np.float32(0.0))
                        pk_nz_idx = np.argmax(corr_nz, axis=-1)
                        pk_nz_val = corr_nz[np.arange(bsz), pk_nz_idx]
                        pk_all_val = corr_mean.max(axis=-1)
                        e_pos = (corr_mean * pos_np).sum(axis=-1)
                        e_neg = (corr_mean * neg_np).sum(axis=-1)
                        asym_k = (e_pos - e_neg) / (e_pos + e_neg + 1e-8)
                        corr_zero = corr_mean[:, 0]
                        slope_raw = sh_np[pk_nz_idx] * (2.0 / float(max(1, dt_k * s_hop))) * 16.0
                        asym_gate = np.clip(np.maximum(np.abs(asym_k) - 0.03, 0.0) / 0.12, 0.0, 1.0)
                        sig_m = 1.0 / (1.0 + np.exp(-np.clip(10.0 * (pk_nz_val - corr_zero * 0.92), -60.0, 60.0)))
                        slope_k = np.clip(slope_raw * sig_m * asym_gate, -1.0, 1.0)
                        bg_corr = np.maximum(corr_nz.mean(axis=-1), 1e-8)
                        sig_l = 1.0 / (1.0 + np.exp(-np.clip(6.0 * (pk_nz_val / (corr_zero + 1e-8) - 0.85), -60.0, 60.0)))
                        lin_k = np.clip(sig_l * np.clip((pk_nz_val - bg_corr) / (pk_nz_val + 1e-8), 0.0, 1.0) * asym_gate, 0.0, 1.0)
                        if dt_k == 1:
                            best_coh_np = np.clip(pk_all_val, 0.0, 1.0)
                            best_slope_np, best_lin_np, best_asym_np = slope_k, lin_k, asym_k
                        else:
                            tk = lin_k > best_lin_np
                            best_lin_np = np.where(tk, lin_k, best_lin_np)
                            best_slope_np = np.where(tk, slope_k, best_slope_np)
                            best_asym_np = np.where(np.abs(asym_k) > np.abs(best_asym_np), asym_k, best_asym_np)
                    chirp_slope_norm = torch.from_numpy(best_slope_np.astype(np.float32, copy=False))
                    chirp_linearity = torch.from_numpy(best_lin_np.astype(np.float32, copy=False))
                    chirp_up_down_asym = torch.from_numpy(best_asym_np.astype(np.float32, copy=False))
                    tf_ridge_coherence = torch.from_numpy(best_coh_np.astype(np.float32, copy=False))
                else:
                    chirp_slope_norm = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                    chirp_linearity = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                    chirp_up_down_asym = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                    tf_ridge_coherence = torch.zeros((bsz,), dtype=torch.float32, device=dev)

                p_sm_np = 0.5 * ps_np + 0.25 * (np.roll(ps_np, 1, axis=-1) + np.roll(ps_np, -1, axis=-1))
                p_sm2_np = p_sm_np * p_sm_np
                w_f_np = p_sm2_np * p_sm2_np
                w_f_sum_np = np.maximum(w_f_np.sum(axis=-1, keepdims=True), 1e-24)
                cs_f_np = (w_f_np / w_f_sum_np) @ cs_np
                cx_np, sx_np = cs_f_np[..., 0], cs_f_np[..., 1]
                ridge_conc_np = np.clip(np.sqrt(np.maximum(cx_np * cx_np + sx_np * sx_np + 1e-18, 0.0)), 0.0, 1.0)
                ridge_freq_np = np.arctan2(sx_np, cx_np) / (2.0 * math.pi)
                uni_w_np = act_np.astype(np.float32) * np.clip(np.maximum(ridge_conc_np - 0.70, 0.0) / 0.20, 0.0, 1.0)
                unimodal_np = act_np & (ridge_conc_np > 0.80)
                if ts >= 3:
                    df_np = ridge_freq_np[:, 1:] - ridge_freq_np[:, :-1]
                    df_np = df_np - np.round(df_np)
                    both_act_np = unimodal_np[:, 1:] & unimodal_np[:, :-1]
                    both_w_np = uni_w_np[:, 1:] * uni_w_np[:, :-1]
                    hop_thr = max(2.0 / float(fs), 0.04)
                    hop_soft_np = both_w_np * (1.0 / (1.0 + np.exp(-np.clip(40.0 * (np.abs(df_np) - hop_thr), -60.0, 60.0))))
                    hop_rate_norm = torch.from_numpy(np.clip(hop_soft_np.sum(axis=-1) / float(max(1, ts - 1)), 0.0, 1.0).astype(np.float32))
                    is_hop_np = (np.abs(df_np) > hop_thr) & both_act_np
                    act_cnt_np = uni_w_np.sum(axis=-1)
                    act_cnt_c = np.maximum(act_cnt_np, 1.0)
                    c_bar_np = (cx_np * uni_w_np).sum(axis=-1) / act_cnt_c
                    s_bar_np = (sx_np * uni_w_np).sum(axis=-1) / act_cnt_c
                    r_len_np = np.clip(np.sqrt(np.maximum(c_bar_np * c_bar_np + s_bar_np * s_bar_np + 1e-14, 0.0)), 0.0, 1.0)
                    raw_std_np = np.clip(np.sqrt(np.maximum(-2.0 * np.log(np.maximum(r_len_np, 1e-8)), 0.0)) / math.pi, 0.0, 1.0)
                    std_gate_np = np.clip(np.maximum(act_cnt_np - 2.0, 0.0) / 2.0, 0.0, 1.0)
                    hop_freq_std = torch.from_numpy((raw_std_np * std_gate_np).astype(np.float32))
                    dwell_cv_np = np.zeros((bsz,), dtype=np.float32)
                    for b in range(bsz):
                        idx_h = np.flatnonzero(is_hop_np[b])
                        if idx_h.size >= 2:
                            dw = np.diff(idx_h).astype(np.float32)
                            dwell_cv_np[b] = min(3.0, float(dw.std() / max(1.0, float(dw.mean())))) / 3.0
                    hop_dwell_cv = torch.from_numpy(dwell_cv_np)
                else:
                    hop_rate_norm = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                    hop_freq_std = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                    hop_dwell_cv = torch.zeros((bsz,), dtype=torch.float32, device=dev)

                p_flat_np = ps_np.reshape(bsz, -1)
                p_prob_np = p_flat_np / np.maximum(p_flat_np.sum(axis=-1, keepdims=True), 1e-18)
                tf_ent_np = -(p_prob_np * np.log(p_prob_np + 1e-18)).sum(axis=-1)
                tf_entropy_norm = torch.from_numpy(np.clip(tf_ent_np / math.log(float(max(2, p_flat_np.shape[-1]))), 0.0, 1.0).astype(np.float32))

                inv_tl = 1.0 / float(max(1, int(pl_np.shape[1])))
                psd_np = pl_np.sum(axis=1) * inv_tl
                fl = int(psd_np.shape[-1])
                inv_fl = 1.0 / float(max(1, fl))
                psd_norm_np = psd_np / np.maximum(psd_np.sum(axis=-1, keepdims=True), 1e-18)
                geo_m_np = np.exp(np.log(np.maximum(psd_np, 1e-18)).sum(axis=-1) * inv_fl)
                ari_m_np = np.maximum(psd_np.sum(axis=-1) * inv_fl, 1e-18)
                spectral_flatness = torch.from_numpy(np.clip(geo_m_np / ari_m_np, 0.0, 1.0).astype(np.float32))
                spectral_peak_ratio = torch.from_numpy((np.clip(psd_np.max(axis=-1) / ari_m_np, 0.0, float(fl)) / float(fl)).astype(np.float32))

                fsk_bim_np = np.zeros((bsz,), dtype=np.float32)
                fsk_sep_np = np.zeros((bsz,), dtype=np.float32)
                psd_q_np = np.round(psd_norm_np * 1e8) * 1e-8
                p1_idx_np = np.argmax(psd_q_np, axis=-1)
                p1_val_np = psd_q_np[np.arange(bsz), p1_idx_np]
                idx_r_np = np.arange(fl)[None, :]
                d_idx_np = np.abs(idx_r_np - p1_idx_np[:, None])
                far_m_np = np.minimum(d_idx_np, fl - d_idx_np) >= max(3, fl // 32)
                psd_far_np = np.where(far_m_np, psd_q_np, 0.0)
                p2_idx_np = np.argmax(psd_far_np, axis=-1)
                p2_val_np = psd_far_np[np.arange(bsz), p2_idx_np]
                for b in range(bsz):
                    i1, i2 = int(p1_idx_np[b]), int(p2_idx_np[b])
                    d_cw = (i2 - i1) % fl
                    d_ccw = (i1 - i2) % fl
                    start_i, sep_bins = (i1, d_cw) if d_cw <= d_ccw else (i2, d_ccw)
                    if sep_bins >= 2 and float(p1_val_np[b]) > 0.0:
                        end_i = start_i + sep_bins + 1
                        row_b = psd_norm_np[b]
                        valley = float(row_b[start_i:end_i].min()) if end_i <= fl else min(float(row_b[start_i:].min()), float(row_b[: end_i - fl].min()))
                        p2v, p1v = float(p2_val_np[b]), float(p1_val_np[b])
                        fsk_bim_np[b] = min(1.0, p2v / max(1e-12, p1v)) * max(0.0, 1.0 - valley / max(1e-12, p2v))
                        fsk_sep_np[b] = float(sep_bins) / float(fl // 2)
                fsk_bimodality = torch.from_numpy(fsk_bim_np)
                fsk_tone_sep_norm = torch.from_numpy(fsk_sep_np)

                fe_mean_np = np.maximum(fe_np.sum(axis=-1) / float(max(1, ts)), 1e-18)
                pulse_duty = torch.from_numpy(((fe_np > (0.25 * fe_mean_np[:, None])).sum(axis=-1) / float(max(1, ts))).astype(np.float32))
                pulse_crest_ratio = torch.from_numpy((np.log1p(np.clip(fe_np.max(axis=-1) / fe_mean_np, 0.0, 100.0)) / math.log(101.0)).astype(np.float32))
                if ts >= 4:
                    fe_c = frame_e - torch.from_numpy(fe_mean_np).unsqueeze(-1)
                    fe_fft = torch.fft.rfft(fe_c, dim=-1)
                    fe_pwr = (fe_fft.real * fe_fft.real + fe_fft.imag * fe_fft.imag).detach().numpy()
                    if fe_pwr.shape[-1] > 1:
                        fe_nz = fe_pwr[:, 1:]
                        e_fl = 0.01 * (fe_mean_np * fe_mean_np * float(ts * ts))
                        burst_cadence_peak = torch.from_numpy(np.clip(fe_nz.max(axis=-1) / (fe_nz.sum(axis=-1) + e_fl), 0.0, 1.0).astype(np.float32))
                    else:
                        burst_cadence_peak = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                else:
                    burst_cadence_peak = torch.zeros((bsz,), dtype=torch.float32, device=dev)
            else:
                if ts >= 2:
                    p_norm = p_short32 / p_short32.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    dt_cands = [1, 4] if ts >= 6 else [1]
                    best_slope = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                    best_lin = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                    best_asym = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                    best_coh = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                    fp_all = torch.fft.rfft(p_norm, dim=-1)
                    for dt_k in dt_cands:
                        pair_mask = (active_f[:, :-dt_k] & active_f[:, dt_k:]).to(torch.float32)
                        fp0 = fp_all[:, :-dt_k, :]
                        fp1 = fp_all[:, dt_k:, :]
                        corr_mean = (torch.fft.irfft(fp1 * torch.conj(fp0), n=fs, dim=-1) * pair_mask.unsqueeze(-1)).sum(dim=1) / pair_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
                        corr_nz = torch.where(nonzero_u.unsqueeze(0), corr_mean, torch.zeros_like(corr_mean))
                        peak_nz_val, peak_nz_idx = corr_nz.max(dim=-1)
                        peak_all_val, _ = corr_mean.max(dim=-1)
                        e_pos = (corr_mean * pos_u).sum(dim=-1)
                        e_neg = (corr_mean * neg_u).sum(dim=-1)
                        asym_k = (e_pos - e_neg) / (e_pos + e_neg + 1e-8)
                        corr_zero = corr_mean[:, 0]
                        slope_raw = shifts_u[peak_nz_idx] * (2.0 / float(max(1, dt_k * s_hop))) * 16.0
                        asym_abs = asym_k.abs()
                        asym_gate = ((asym_abs - 0.03).clamp_min(0.0) / 0.12).clamp(0.0, 1.0)
                        is_moving = torch.sigmoid(10.0 * (peak_nz_val - corr_zero * 0.92)) * asym_gate
                        slope_k = (slope_raw * is_moving).clamp(-1.0, 1.0)
                        bg_corr = corr_nz.mean(dim=-1).clamp_min(1e-8)
                        lin_k = (
                            torch.sigmoid(6.0 * (peak_nz_val / (corr_zero + 1e-8) - 0.85))
                            * ((peak_nz_val - bg_corr) / (peak_nz_val + 1e-8)).clamp(0.0, 1.0)
                            * asym_gate
                        ).clamp(0.0, 1.0)
                        if dt_k == 1:
                            best_coh = peak_all_val.clamp(0.0, 1.0)
                            best_slope, best_lin, best_asym = slope_k, lin_k, asym_k
                        else:
                            take_k = lin_k > best_lin
                            best_lin = torch.where(take_k, lin_k, best_lin)
                            best_slope = torch.where(take_k, slope_k, best_slope)
                            best_asym = torch.where(asym_k.abs() > best_asym.abs(), asym_k, best_asym)
                    chirp_slope_norm, chirp_linearity, chirp_up_down_asym, tf_ridge_coherence = best_slope, best_lin, best_asym, best_coh
                else:
                    chirp_slope_norm = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                    chirp_linearity = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                    chirp_up_down_asym = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                    tf_ridge_coherence = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                p_pad_f = torch.cat((p_short32[:, :, -1:], p_short32, p_short32[:, :, :1]), dim=-1)
                p_sm = 0.25 * p_pad_f[:, :, :-2] + 0.5 * p_pad_f[:, :, 1:-1] + 0.25 * p_pad_f[:, :, 2:]
                p_sm2 = p_sm * p_sm
                w_f = p_sm2 * p_sm2
                w_f_sum = w_f.sum(dim=-1, keepdim=True).clamp_min(1e-24)
                cs_f = torch.matmul(w_f / w_f_sum, cs_mat)
                cx_f, sx_f = cs_f[..., 0], cs_f[..., 1]
                ridge_conc = torch.sqrt((cx_f * cx_f + sx_f * sx_f + 1e-18).clamp_min(0.0)).clamp(0.0, 1.0)
                ridge_freq = torch.atan2(sx_f, cx_f) / (2.0 * math.pi)
                uni_weight = active_f.to(torch.float32) * ((ridge_conc - 0.70).clamp_min(0.0) / 0.20).clamp(0.0, 1.0)
                unimodal_f = active_f & (ridge_conc > 0.80)
                if ts >= 3:
                    df = ridge_freq[:, 1:] - ridge_freq[:, :-1]
                    df = df - torch.round(df)
                    both_act = unimodal_f[:, 1:] & unimodal_f[:, :-1]
                    both_w = uni_weight[:, 1:] * uni_weight[:, :-1]
                    hop_thr = max(2.0 / float(fs), 0.04)
                    hop_soft = both_w * torch.sigmoid(40.0 * (df.abs() - hop_thr))
                    hop_rate_norm = (hop_soft.sum(dim=-1) / float(max(1, ts - 1))).clamp(0.0, 1.0)
                    is_hop = (df.abs() > hop_thr) & both_act
                    act_cnt = uni_weight.sum(dim=-1)
                    c_bar = (cx_f * uni_weight).sum(dim=-1) / act_cnt.clamp_min(1.0)
                    s_bar = (sx_f * uni_weight).sum(dim=-1) / act_cnt.clamp_min(1.0)
                    r_len = torch.sqrt((c_bar * c_bar + s_bar * s_bar + 1e-14).clamp_min(0.0)).clamp(0.0, 1.0)
                    raw_std = (torch.sqrt((-2.0 * torch.log(r_len.clamp_min(1e-8))).clamp_min(0.0)) / math.pi).clamp(0.0, 1.0)
                    std_gate = ((act_cnt - 2.0).clamp_min(0.0) / 2.0).clamp(0.0, 1.0)
                    hop_freq_std = raw_std * std_gate
                    dwell_cv = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                    for b in range(bsz):
                        idx_h = torch.nonzero(is_hop[b], as_tuple=False).squeeze(-1)
                        if idx_h.numel() >= 2:
                            dwells = (idx_h[1:] - idx_h[:-1]).to(torch.float32)
                            dwell_cv[b] = (dwells.std(unbiased=False) / dwells.mean().clamp_min(1.0)).clamp(0.0, 3.0) / 3.0
                    hop_dwell_cv = dwell_cv
                else:
                    hop_rate_norm = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                    hop_freq_std = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                    hop_dwell_cv = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                p_flat = p_short32.reshape(bsz, -1)
                p_prob = p_flat / p_flat.sum(dim=-1, keepdim=True).clamp_min(1e-18)
                tf_ent = -(p_prob * torch.log(p_prob + 1e-18)).sum(dim=-1)
                tf_entropy_norm = (tf_ent / math.log(float(max(2, p_flat.shape[-1])))).clamp(0.0, 1.0)
                psd = p_long64.mean(dim=1)
                psd_norm = psd / psd.sum(dim=-1, keepdim=True).clamp_min(1e-18)
                fl = int(psd.shape[-1])
                log_psd = torch.log(psd.clamp_min(1e-18))
                geo_mean = torch.exp(log_psd.mean(dim=-1))
                ari_mean = psd.mean(dim=-1).clamp_min(1e-18)
                spectral_flatness = (geo_mean / ari_mean).clamp(0.0, 1.0).to(torch.float32)
                spectral_peak_ratio = ((psd.max(dim=-1).values / ari_mean).clamp(0.0, float(fl)) / float(fl)).to(torch.float32)
                fsk_bimodality = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                fsk_tone_sep_norm = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                psd_q = torch.round(psd_norm * 1e8) * 1e-8
                p1_val, p1_idx = psd_q.max(dim=-1)
                fkey_hw = (fl, str(dev))
                idx_row = _HW_FAR_CACHE.get(fkey_hw)
                if idx_row is None:
                    idx_row = torch.arange(fl, device=dev).unsqueeze(0)
                    _HW_FAR_CACHE[fkey_hw] = idx_row
                diff_idx = (idx_row - p1_idx.unsqueeze(1)).abs()
                far_mask = torch.minimum(diff_idx, fl - diff_idx) >= max(3, fl // 32)
                psd_far = torch.where(far_mask, psd_q, torch.zeros_like(psd_q))
                p2_val, p2_idx = psd_far.max(dim=-1)
                p1_idx_l, p2_idx_l, p1_val_l, p2_val_l = p1_idx.tolist(), p2_idx.tolist(), p1_val.tolist(), p2_val.tolist()
                for b in range(bsz):
                    i1, i2 = int(p1_idx_l[b]), int(p2_idx_l[b])
                    d_cw, d_ccw = (i2 - i1) % fl, (i1 - i2) % fl
                    start_i, sep_bins = (i1, d_cw) if d_cw <= d_ccw else (i2, d_ccw)
                    if sep_bins >= 2 and p1_val_l[b] > 0.0:
                        end_i = start_i + sep_bins + 1
                        row_b = psd_norm[b]
                        valley = float(row_b[start_i:end_i].min().item()) if end_i <= fl else min(float(row_b[start_i:].min().item()), float(row_b[: end_i - fl].min().item()))
                        p2v, p1v = float(p2_val_l[b]), float(p1_val_l[b])
                        fsk_bimodality[b] = float(min(1.0, p2v / max(1e-12, p1v)) * max(0.0, 1.0 - valley / max(1e-12, p2v)))
                        fsk_tone_sep_norm[b] = float(sep_bins) / float(fl // 2)
                fe_mean = frame_e.mean(dim=-1).clamp_min(1e-18)
                pulse_duty = (frame_e > 0.25 * fe_mean.unsqueeze(-1)).to(torch.float32).mean(dim=-1)
                pulse_crest_ratio = (torch.log1p((frame_e.max(dim=-1).values / fe_mean).clamp(0.0, 100.0)) / math.log(101.0)).to(torch.float32)
                if ts >= 4:
                    fe_c = frame_e - fe_mean.unsqueeze(-1)
                    fe_fft = torch.fft.rfft(fe_c, dim=-1)
                    fe_pwr = fe_fft.real * fe_fft.real + fe_fft.imag * fe_fft.imag
                    if fe_pwr.shape[-1] > 1:
                        fe_nz = fe_pwr[:, 1:]
                        energy_floor = 0.01 * (fe_mean * fe_mean * float(ts * ts))
                        burst_cadence_peak = (fe_nz.max(dim=-1).values / (fe_nz.sum(dim=-1) + energy_floor)).clamp(0.0, 1.0).to(torch.float32)
                    else:
                        burst_cadence_peak = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                else:
                    burst_cadence_peak = torch.zeros((bsz,), dtype=torch.float32, device=dev)

            # 5. Exact GeneralizedHWComplexLiftOp diagonal transport invariant |Gamma_{dt}|
            hw_stride = max(1, (max(self.hw_lift.win_len + 1, n_samp) - self.hw_lift.win_len) // 48)
            x_hw = u
            min_hw = self.hw_lift.win_len + hw_stride
            if x_hw.shape[1] < min_hw:
                x_hw = F.pad(x_hw, (0, min_hw - x_hw.shape[1]))
            tkey_hw = (self.n_freqs, str(dev))
            t_cached = _HW_TRANSP_CACHE.get(tkey_hw)
            if t_cached is None:
                freqs_hw = torch.linspace(-0.45, 0.45, self.n_freqs, dtype=torch.float32, device=dev)
                phase_hw = (-2.0 * math.pi) * freqs_hw
                trans_hw = torch.complex(torch.cos(phase_hw), torch.sin(phase_hw)).view(1, 1, -1, 1)
                t_cached = (freqs_hw, trans_hw)
                _HW_TRANSP_CACHE[tkey_hw] = t_cached
            freqs_hw, trans_hw = t_cached
            Z = self.hw_lift.lift_dtft(x_hw, freqs_hw, stride=hw_stride, normalize_rms=False)  # [B, T, F, H]
            gamma_diag_c = torch.conj(Z[:, :-1]) * (Z[:, 1:] * trans_hw)  # [B, T-1, F, H]
            gamma_diag = _complex_abs(gamma_diag_c).mean(dim=(1, 2, 3))
            gamma_dt_mag = torch.log1p(gamma_diag * float(self.n_freqs)).clamp(0.0, 5.0) / 5.0

            feats = torch.stack(
                (
                    chirp_slope_norm,
                    chirp_linearity,
                    chirp_up_down_asym,
                    tf_ridge_coherence,
                    hop_rate_norm,
                    hop_freq_std,
                    hop_dwell_cv,
                    tf_entropy_norm,
                    fsk_bimodality,
                    fsk_tone_sep_norm,
                    spectral_peak_ratio,
                    spectral_flatness,
                    pulse_duty,
                    pulse_crest_ratio,
                    burst_cadence_peak,
                    gamma_dt_mag,
                ),
                dim=-1,
            ).to(torch.float32)
            feats = torch.where(is_null.unsqueeze(-1), torch.zeros_like(feats), feats)
            feats = torch.where(torch.isfinite(feats), feats, torch.zeros_like(feats))
        return feats


# ---------------------------------------------------------------------------
# 2. Cyclostationary OFDM CP & Bounded-Lag Alpha-Profile Detector (12 features)
# ---------------------------------------------------------------------------

_CAF_GRID_CACHE: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}


class CyclostationaryCAFDetector(nn.Module):
    """OFDM CP autocorrelation + bounded-lag (`tau in {0,1,2,4,8}`) conj/non-conj CAF -> `[B, 12]`."""

    BOUNDED_LAGS: tuple[int, ...] = (0, 1, 2, 4, 8)

    def __init__(self, tau_min: int = 16, tau_max: int = 2048) -> None:
        super().__init__()
        self.tau_min = int(tau_min)
        self.tau_max = int(tau_max)

    def forward(
        self,
        raw_iq: torch.Tensor | np.ndarray,
        *,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _run_length_bucketed(raw_iq, lengths, self._forward_batch)

    def _forward_batch(
        self,
        x_in: torch.Tensor,
        *,
        _pre_u: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        dev = x_in.device
        with torch.autocast(device_type=dev.type, enabled=False):
            if _pre_u is not None:
                u64, is_null = _pre_u
            else:
                u64, _rms, is_null = _rms_and_unit_norm(x_in, zero_mean=True, out_dtype=torch.complex128)
            bsz, n_samp = u64.shape
            if n_samp < 32:
                u64 = F.pad(u64, (0, 32 - n_samp))
                n_samp = 32

            # --- A. OFDM Cyclic-Prefix R(tau) (complex128 FFT for < 1e-5 U(1)/AGC precision on high-prominence ratios) ---
            n_fft_ac = 1 << (2 * n_samp - 1).bit_length()
            U = torch.fft.fft(u64, n=n_fft_ac, dim=-1)
            r_full = torch.fft.ifft(U * torch.conj(U), dim=-1)[:, :n_samp]
            r0 = r_full[:, 0:1].real.clamp_min(1e-18)

            tau_hi = max(4, min(self.tau_max, n_samp // 4))
            tau_lo = min(self.tau_min, max(2, tau_hi // 2))
            if tau_hi <= tau_lo:
                tau_lo = max(1, tau_hi - 2)
            r_slice = r_full[:, tau_lo : tau_hi + 1] / r0  # [B, L_tau] divide ONLY slice!
            mag_slice = _complex_abs(r_slice)
            cp_peak_mag, rel_idx = mag_slice.max(dim=-1)
            tau_peak = (tau_lo + rel_idx).to(torch.float32)
            cp_lag_norm = (torch.log2(tau_peak.clamp_min(1.0)) / 11.0).clamp(0.0, 1.5)
            med_floor = _quantiles_lastdim(mag_slice, (0.5,))[:, 0].clamp_min(0.02)
            cp_peak_prominence = (cp_peak_mag / med_floor).clamp(0.0, 25.0).to(torch.float32)

            r_peak = r_slice.gather(1, rel_idx.unsqueeze(1)).squeeze(1)
            cp_coh_re = r_peak.real.clamp(-1.0, 1.0).to(torch.float32)
            cp_coh_im = r_peak.imag.clamp(-1.0, 1.0).to(torch.float32)

            # Harmonic ratio at 2 * tau_peak (read ONLY 2 scalar bins per batch item instead of full N-len sqrt!)
            cp_harmonic_ratio = torch.zeros((bsz,), dtype=torch.float32, device=dev)
            tau_pk_l = tau_peak.tolist()
            p_main_l = cp_peak_mag.tolist()
            r0_l = r0.squeeze(-1).tolist()
            for b in range(bsz):
                tp = int(tau_pk_l[b])
                p_main = float(p_main_l[b])
                if p_main > 1e-6:
                    inv_r0 = 1.0 / float(r0_l[b])
                    best_h = 0.0
                    if 2 * tp <= n_samp // 2:
                        best_h = max(best_h, abs(complex(r_full[b, 2 * tp].item())) * inv_r0)
                    if tp // 2 >= tau_lo:
                        best_h = max(best_h, abs(complex(r_full[b, tp // 2].item())) * inv_r0)
                    if best_h > 0.0:
                        cp_harmonic_ratio[b] = min(1.5, best_h / p_main)

            # --- B. Bounded-Lag Cyclic Autocorrelation Alpha-Profiles (Single Batched FFT!) ---
            lags = [tau for tau in self.BOUNDED_LAGS if tau < max(1, n_samp // 2)]
            if not lags:
                lags = [0]
            n_lags = len(lags)

            # Subtract support mean before FFT so alpha=0 DC energy never leaks into alpha > 0
            n_fft_caf = 1 << (n_samp - 1).bit_length()
            half_caf = n_fft_caf // 2
            idx_lo = 3 if half_caf > 4 else 1
            ckey = (n_fft_caf, n_samp, str(dev))
            c_cached = _CAF_GRID_CACHE.get(ckey)
            if c_cached is None:
                freqs = torch.fft.fftfreq(n_fft_caf, d=1.0, device=dev).to(torch.float32)
                alpha_base = freqs[idx_lo:half_caf]
                n_idx_c64 = torch.arange(n_samp, dtype=torch.float64, device=dev).unsqueeze(0)
                c_cached = (alpha_base, n_idx_c64)
                _CAF_GRID_CACHE[ckey] = c_cached
            alpha_vals, n_idx_c64 = c_cached

            # Pack 2*n_lags CAF rows + 1 row for derotated x^2 into ONE complex64 FFT call (in-place NumPy fill on CPU!)
            if dev.type == "cpu" and not u64.requires_grad:
                u64_np = u64.detach().numpy()
                u32_np = u64_np.astype(np.complex64, copy=False)
                u32c_np = np.conj(u32_np)
                caf_np = np.zeros((bsz, 2 * n_lags + 1, n_fft_caf), dtype=np.complex64)
                for l_idx, tau in enumerate(lags):
                    if tau == 0:
                        u_a, u_b, u_bc = u32_np, u32_np, u32c_np
                    else:
                        u_a, u_b, u_bc = u32_np[:, tau:], u32_np[:, :-tau], u32c_np[:, :-tau]
                    m_len = u_a.shape[1]
                    inv_m = np.float32(1.0 / float(max(1, m_len)))
                    dst_c = caf_np[:, l_idx, :m_len]
                    np.multiply(u_a, u_b, out=dst_c)
                    dst_c -= dst_c.mean(axis=-1, keepdims=True)
                    dst_c *= inv_m
                    dst_nc = caf_np[:, n_lags + l_idx, :m_len]
                    np.multiply(u_a, u_bc, out=dst_nc)
                    dst_nc -= dst_nc.mean(axis=-1, keepdims=True)
                    dst_nc *= inv_m

                r1_np = (u64_np[:, 1:] * np.conj(u64_np[:, :-1])).sum(axis=-1)
                r1_sig_np = (np.abs(r1_np) / float(max(1, n_samp - 1))) > max(0.08, 4.0 / math.sqrt(float(max(1, n_samp))))
                inv_n_32 = np.float32(1.0 / float(max(1, n_samp)))
                dst_x2 = caf_np[:, 2 * n_lags, :n_samp]
                np.multiply(u32_np, u32_np, out=dst_x2)
                if bool(np.any(r1_sig_np)):
                    nu_cent_np = np.where(r1_sig_np, np.arctan2(r1_np.imag, r1_np.real) / (2.0 * math.pi), 0.0)
                    ang2_np = (-4.0 * math.pi) * ((nu_cent_np[:, None] * n_idx_c64.detach().numpy()) % 1.0)
                    ang2_t = torch.from_numpy(ang2_np)
                    phasor2 = torch.complex(torch.cos(ang2_t), torch.sin(ang2_t)).to(torch.complex64).detach().numpy()
                    dst_x2 *= phasor2
                dst_x2 *= inv_n_32
                caf_buf = torch.from_numpy(caf_np)

                spec_all = torch.fft.fft(caf_buf, dim=-1)
                pwr_all_np = (spec_all.real * spec_all.real + spec_all.imag * spec_all.imag).detach().numpy()
                pwr_conj_np = pwr_all_np[:, :n_lags, :]
                pwr_nonconj_np = pwr_all_np[:, n_lags : 2 * n_lags, :]
                pwr_x2_np = pwr_all_np[:, 2 * n_lags, :]

                p_c_pos_1 = pwr_conj_np[:, :, idx_lo:half_caf].max(axis=1)
                p_nc_pos_1 = pwr_nonconj_np[:, :, idx_lo:half_caf].max(axis=1)
                if half_caf > idx_lo:
                    p_c_neg_1 = pwr_conj_np[:, :, half_caf + 1 : n_fft_caf - idx_lo + 1][:, :, ::-1].max(axis=1)
                    k_min = min(p_c_pos_1.shape[-1], p_c_neg_1.shape[-1])
                    p_c_pos_1 = np.maximum(p_c_pos_1[:, :k_min], p_c_neg_1[:, :k_min])

                    p_nc_neg_1 = pwr_nonconj_np[:, :, half_caf + 1 : n_fft_caf - idx_lo + 1][:, :, ::-1].max(axis=1)
                    k_min_nc = min(p_nc_pos_1.shape[-1], p_nc_neg_1.shape[-1])
                    p_nc_pos_1 = np.maximum(p_nc_pos_1[:, :k_min_nc], p_nc_neg_1[:, :k_min_nc])
                    alpha_vals = alpha_vals[:k_min]

                prof_c_np = np.sqrt(np.maximum(p_c_pos_1.astype(np.float64), 0.0))
                prof_nc_np = np.sqrt(np.maximum(p_nc_pos_1.astype(np.float64), 0.0))
                c_idx_np = np.argmax(prof_c_np, axis=-1)
                nc_idx_np = np.argmax(prof_nc_np, axis=-1)
                c_idx = torch.from_numpy(c_idx_np)
                nc_idx = torch.from_numpy(nc_idx_np)
                caf_conj_peak_mag = torch.from_numpy(prof_c_np[np.arange(bsz), c_idx_np])
                caf_nonconj_peak_mag = torch.from_numpy(prof_nc_np[np.arange(bsz), nc_idx_np])
                caf_conj_alpha_norm = (alpha_vals[c_idx] / 0.5).clamp(0.0, 1.0)
                caf_nonconj_alpha_norm = (alpha_vals[nc_idx] / 0.5).clamp(0.0, 1.0)

                prof_cat = np.concatenate((prof_c_np, prof_nc_np), axis=0)
                n_pr = prof_cat.shape[-1]
                pos_pr = 0.5 * float(n_pr - 1)
                lo_pr, hi_pr = int(math.floor(pos_pr)), int(math.ceil(pos_pr))
                part_pr = np.partition(prof_cat, sorted({lo_pr, hi_pr}), axis=-1)
                meds_pr = 0.5 * (part_pr[:, lo_pr] + part_pr[:, hi_pr]) if hi_pr != lo_pr else part_pr[:, lo_pr]
                conj_med = torch.from_numpy(np.maximum(meds_pr[:bsz].astype(np.float64), 0.02))
                nonconj_med = torch.from_numpy(np.maximum(meds_pr[bsz:].astype(np.float64), 0.02))
                prom_c = caf_conj_peak_mag / conj_med
                prom_nc = caf_nonconj_peak_mag / nonconj_med
                caf_alpha_prominence = torch.maximum(prom_c, prom_nc).clamp(0.0, 25.0).to(torch.float32)

                k_x2_lo = max(3, int(round(0.01 * float(n_fft_caf))))
                k_x2_hi = min(half_caf - 1, int(round(0.45 * float(n_fft_caf))))
                if k_x2_hi > k_x2_lo:
                    px_pos_np = pwr_x2_np[:, k_x2_lo:k_x2_hi]
                    px_neg_np = pwr_x2_np[:, n_fft_caf - k_x2_hi + 1 : n_fft_caf - k_x2_lo + 1][..., ::-1]
                    k_xm = min(px_pos_np.shape[-1], px_neg_np.shape[-1])
                    pair_max_x2 = np.minimum(px_pos_np[:, :k_xm], px_neg_np[:, :k_xm]).max(axis=-1)
                    pos_x2 = 0.5 * float(n_fft_caf - 1)
                    lo_x2, hi_x2 = int(math.floor(pos_x2)), int(math.ceil(pos_x2))
                    part_x2 = np.partition(pwr_x2_np, sorted({lo_x2, hi_x2}), axis=-1)
                    med_x2_np = np.maximum(0.5 * (part_x2[:, lo_x2] + part_x2[:, hi_x2]) if hi_x2 != lo_x2 else part_x2[:, lo_x2], 1e-12)
                    x2_msk_tone_prom = torch.from_numpy(np.log1p(np.clip(pair_max_x2 / med_x2_np, 0.0, 60.0)).astype(np.float32))
                else:
                    x2_msk_tone_prom = torch.zeros((bsz,), dtype=torch.float32, device=dev)

                n_alpha = int(alpha_vals.shape[0])
                alpha_np = alpha_vals.detach().numpy()
                caf_harmonic_comb_ratio = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                use_conj_l = (prom_c >= prom_nc).tolist()
                c_pk_l = caf_conj_peak_mag.tolist()
                nc_pk_l = caf_nonconj_peak_mag.tolist()
                for b in range(bsz):
                    uc = bool(use_conj_l[b])
                    p_val = float(c_pk_l[b] if uc else nc_pk_l[b])
                    if p_val > 1e-6:
                        p_idx = int(c_idx_np[b] if uc else nc_idx_np[b])
                        a2 = 2.0 * float(alpha_np[p_idx])
                        if a2 <= float(alpha_np[-1]):
                            idx2 = int(np.argmin(np.abs(alpha_np - a2)))
                            lo2, hi2 = max(0, idx2 - 1), min(n_alpha, idx2 + 2)
                            prof_b_np = prof_c_np[b] if uc else prof_nc_np[b]
                            h2 = float(prof_b_np[lo2:hi2].max())
                            caf_harmonic_comb_ratio[b] = min(1.5, h2 / p_val)
            else:
                caf_buf = torch.zeros((bsz, 2 * n_lags + 1, n_fft_caf), dtype=torch.complex64, device=dev)
                u32 = u64.to(torch.complex64)
                u32_conj = torch.conj(u32)
                for l_idx, tau in enumerate(lags):
                    if tau == 0:
                        u_a, u_b, u_bc = u32, u32, u32_conj
                    else:
                        u_a, u_b, u_bc = u32[:, tau:], u32[:, :-tau], u32_conj[:, :-tau]
                    m_len = int(u_a.shape[1])
                    inv_m = 1.0 / float(max(1, m_len))
                    y_conj = u_a * u_b
                    y_nonconj = u_a * u_bc
                    caf_buf[:, l_idx, :m_len] = (y_conj - y_conj.mean(dim=-1, keepdim=True)) * inv_m
                    caf_buf[:, n_lags + l_idx, :m_len] = (y_nonconj - y_nonconj.mean(dim=-1, keepdim=True)) * inv_m
                r1 = (u64[:, 1:] * torch.conj(u64[:, :-1])).sum(dim=-1)
                r1_sig = _complex_abs(r1) / float(max(1, n_samp - 1)) > max(0.08, 4.0 / math.sqrt(float(max(1, n_samp))))
                nu_cent = torch.where(r1_sig, torch.atan2(r1.imag, r1.real) / (2.0 * math.pi), torch.zeros_like(r1.real))
                ang2 = (-4.0 * math.pi) * nu_cent.unsqueeze(1) * n_idx_c64
                u_sq_derot = (u64 * u64) * torch.complex(torch.cos(ang2), torch.sin(ang2))
                caf_buf[:, 2 * n_lags, :n_samp] = (u_sq_derot / float(max(1, n_samp))).to(torch.complex64)

                spec_all = torch.fft.fft(caf_buf, dim=-1)
                pwr_all = _complex_abs2(spec_all).to(torch.float64)
                pwr_conj = pwr_all[:, :n_lags, :]
                pwr_nonconj = pwr_all[:, n_lags : 2 * n_lags, :]
                pwr_x2 = pwr_all[:, 2 * n_lags, :]

                p_c_pos = pwr_conj[:, :, idx_lo:half_caf]
                p_nc_pos = pwr_nonconj[:, :, idx_lo:half_caf]
                if half_caf > idx_lo:
                    p_c_neg = pwr_conj[:, :, half_caf + 1 : n_fft_caf - idx_lo + 1].flip(-1)
                    k_min = min(p_c_pos.shape[-1], p_c_neg.shape[-1])
                    p_c_pos = torch.maximum(p_c_pos[:, :, :k_min], p_c_neg[:, :, :k_min])

                    p_nc_neg = pwr_nonconj[:, :, half_caf + 1 : n_fft_caf - idx_lo + 1].flip(-1)
                    k_min_nc = min(p_nc_pos.shape[-1], p_nc_neg.shape[-1])
                    p_nc_pos = torch.maximum(p_nc_pos[:, :, :k_min_nc], p_nc_neg[:, :, :k_min_nc])
                    alpha_vals = alpha_vals[:k_min]

                prof_conj = torch.sqrt(p_c_pos.amax(dim=1).clamp_min(0.0))
                prof_nonconj = torch.sqrt(p_nc_pos.amax(dim=1).clamp_min(0.0))
                caf_conj_peak_mag, c_idx = prof_conj.max(dim=-1)
                caf_nonconj_peak_mag, nc_idx = prof_nonconj.max(dim=-1)
                caf_conj_alpha_norm = (alpha_vals[c_idx] / 0.5).clamp(0.0, 1.0)
                caf_nonconj_alpha_norm = (alpha_vals[nc_idx] / 0.5).clamp(0.0, 1.0)
                conj_med = _quantiles_lastdim(prof_conj, (0.5,))[:, 0].clamp_min(0.02)
                nonconj_med = _quantiles_lastdim(prof_nonconj, (0.5,))[:, 0].clamp_min(0.02)
                prom_c = caf_conj_peak_mag / conj_med
                prom_nc = caf_nonconj_peak_mag / nonconj_med
                caf_alpha_prominence = torch.maximum(prom_c, prom_nc).clamp(0.0, 25.0).to(torch.float32)

                k_x2_lo = max(3, int(round(0.01 * float(n_fft_caf))))
                k_x2_hi = min(half_caf - 1, int(round(0.45 * float(n_fft_caf))))
                if k_x2_hi > k_x2_lo:
                    px_pos = pwr_x2[:, k_x2_lo:k_x2_hi]
                    px_neg = pwr_x2[:, n_fft_caf - k_x2_hi + 1 : n_fft_caf - k_x2_lo + 1].flip(-1)
                    k_xm = min(px_pos.shape[-1], px_neg.shape[-1])
                    pair_min_x2 = torch.minimum(px_pos[:, :k_xm], px_neg[:, :k_xm])
                    med_x2 = _quantiles_lastdim(pwr_x2, (0.5,))[:, 0].clamp_min(1e-12)
                    x2_msk_tone_prom = torch.log1p((pair_min_x2.max(dim=-1).values / med_x2).clamp(0.0, 60.0)).to(torch.float32)
                else:
                    x2_msk_tone_prom = torch.zeros((bsz,), dtype=torch.float32, device=dev)

                n_alpha = int(alpha_vals.shape[0])
                caf_harmonic_comb_ratio = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                use_conj = prom_c >= prom_nc
                for b in range(bsz):
                    prof_b = prof_conj[b] if bool(use_conj[b].item()) else prof_nonconj[b]
                    p_idx = int((c_idx[b] if bool(use_conj[b].item()) else nc_idx[b]).item())
                    p_val = float(prof_b[p_idx].item())
                    if p_val > 1e-6:
                        a0 = float(alpha_vals[p_idx].item())
                        a2 = 2.0 * a0
                        if a2 <= float(alpha_vals[-1].item()):
                            idx2 = int(torch.argmin((alpha_vals - a2).abs()).item())
                            lo2, hi2 = max(0, idx2 - 1), min(n_alpha, idx2 + 2)
                            h2 = float(prof_b[lo2:hi2].max().item())
                            caf_harmonic_comb_ratio[b] = min(1.5, h2 / p_val)

            feats = torch.stack(
                (
                    cp_peak_mag.clamp(0.0, 1.0).to(torch.float32),
                    cp_lag_norm,
                    cp_peak_prominence,
                    cp_coh_re,
                    cp_coh_im,
                    cp_harmonic_ratio,
                    caf_conj_peak_mag.clamp(0.0, 2.0).to(torch.float32),
                    caf_conj_alpha_norm,
                    caf_nonconj_peak_mag.clamp(0.0, 2.0).to(torch.float32),
                    caf_nonconj_alpha_norm,
                    caf_alpha_prominence,
                    caf_harmonic_comb_ratio,
                    x2_msk_tone_prom,
                ),
                dim=-1,
            ).to(torch.float32)
            feats = torch.where(is_null.unsqueeze(-1), torch.zeros_like(feats), feats)
            feats = torch.where(torch.isfinite(feats), feats, torch.zeros_like(feats))
        return feats


# ---------------------------------------------------------------------------
# 3. CFO-Resilient Normalized Higher-Order Complex Cumulants (10 features)
# ---------------------------------------------------------------------------

def _parabolic_peak_freq_from_pwr(pwr: torch.Tensor, freqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sub-bin quadratic peak interpolation on circular `[B, F]` power spectrum (sqrt only on 3 peak bins)."""
    bsz, nf = pwr.shape
    if pwr.device.type == "cpu" and not pwr.requires_grad:
        p_np = pwr.detach().numpy()
        pk_idx_np = np.argmax(p_np, axis=-1)
        b_arange = np.arange(bsz)
        pk_val_np = p_np[b_arange, pk_idx_np]
        p_mean_np = np.maximum(p_np.sum(axis=-1) / float(nf), 1e-12)
        snr_ratio = torch.from_numpy(pk_val_np / p_mean_np)
        idx_m_np = (pk_idx_np - 1) % nf
        idx_p_np = (pk_idx_np + 1) % nf
        y_m_np = np.sqrt(np.maximum(p_np[b_arange, idx_m_np], 0.0))
        y_0_np = np.sqrt(np.maximum(pk_val_np, 0.0))
        y_p_np = np.sqrt(np.maximum(p_np[b_arange, idx_p_np], 0.0))
        denom_np = y_m_np - 2.0 * y_0_np + y_p_np
        on_grid = (pk_idx_np == 0) & (np.abs(y_m_np - y_p_np) < (0.02 * y_0_np))
        delta_np = np.where((np.abs(denom_np) > 1e-12) & (~on_grid), 0.5 * (y_m_np - y_p_np) / np.where(np.abs(denom_np) > 1e-12, denom_np, 1.0), 0.0)
        delta_np = np.clip(delta_np, -0.5, 0.5)
        nu_peak = freqs[torch.from_numpy(pk_idx_np)] + torch.from_numpy(delta_np * (1.0 / float(nf)))
        return nu_peak, snr_ratio
    peak_val, peak_idx = pwr.max(dim=-1)
    snr_ratio = peak_val / pwr.mean(dim=-1).clamp_min(1e-12)
    df = 1.0 / float(nf)
    idx_m = (peak_idx - 1) % nf
    idx_p = (peak_idx + 1) % nf
    y_m = torch.sqrt(pwr.gather(1, idx_m.unsqueeze(1)).squeeze(1).clamp_min(0.0))
    y_0 = torch.sqrt(peak_val.clamp_min(0.0))
    y_p = torch.sqrt(pwr.gather(1, idx_p.unsqueeze(1)).squeeze(1).clamp_min(0.0))
    denom = (y_m - 2.0 * y_0 + y_p)
    on_grid = (peak_idx == 0) & ((y_m - y_p).abs() < (0.02 * y_0))
    delta = torch.where(
        (denom.abs() > 1e-12) & (~on_grid),
        0.5 * (y_m - y_p) / denom,
        torch.zeros_like(denom),
    ).clamp(-0.5, 0.5)
    nu_peak = freqs[peak_idx] + delta * df
    return nu_peak, snr_ratio


_CUM_CFO_CACHE: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


class NormalizedCumulantOp(nn.Module):
    """Strict U(1)-, AGC-, and CFO-resilient 2nd/4th/6th-order normalized complex cumulants -> `[B, 10]`."""

    def __init__(
        self,
        gate_mag_thresh: float = 0.15,
        gate_sharpness: float = 12.0,
        phasor_eta: float = 1e-3,
    ) -> None:
        super().__init__()
        self.gate_mag_thresh = float(gate_mag_thresh)
        self.gate_sharpness = float(gate_sharpness)
        self.phasor_eta = float(phasor_eta)
        kt_c = torch.tensor([0.5, 1.0, 0.5], dtype=torch.float32)
        kf_c = torch.tensor([0.25, 0.75, 1.0, 0.75, 0.25], dtype=torch.float32)
        self.register_buffer("smooth_kernel_f32", (torch.outer(kt_c, kf_c) / 5.0).view(1, 1, 3, 5))

    def _estimate_blind_cfo(self, u: torch.Tensor) -> torch.Tensor:
        """Estimate residual CFO `nu_hat` (cycles/sample) via lag-1 spectral centroid + 4th/2nd-power refinement."""
        bsz, n_samp = u.shape
        dev = u.device
        if n_samp < 8:
            return torch.zeros((bsz,), dtype=torch.float64, device=dev)

        u64 = u.to(torch.complex128)
        # Stage 1: Circular spectral centroid via lag-1 correlation (only when |r1| is statistically significant
        # above 1/sqrt(N) IID floor so sps=1 uncorrelated symbols never get a random phase-noise CFO!)
        r1 = (u64[:, 1:] * torch.conj(u64[:, :-1])).sum(dim=-1)
        r1_norm = r1.abs() / float(max(1, n_samp - 1))
        r1_sig = r1_norm > max(0.08, 4.0 / math.sqrt(float(max(1, n_samp))))
        n_fft = max(256, 1 << (2 * n_samp - 1).bit_length())
        ckey_c = (n_samp, n_fft, str(dev))
        c_cached = _CUM_CFO_CACHE.get(ckey_c)
        if c_cached is None:
            n_idx_c = torch.arange(n_samp, dtype=torch.float64, device=dev).unsqueeze(0)
            n_idx_s2 = n_idx_c - 0.5 * float(n_samp - 1)
            freqs_c = torch.fft.fftfreq(n_fft, d=1.0, device=dev).to(torch.float64)
            freqs_n_c = torch.fft.fftfreq(n_samp, d=1.0, device=dev).to(torch.float64).abs()
            c_cached = (n_idx_c, n_idx_s2, freqs_c, freqs_n_c)
            _CUM_CFO_CACHE[ckey_c] = c_cached
        n_idx, _n_idx_s2, freqs, _freqs_n = c_cached
        if bool(r1_sig.any().item()):
            nu_cent = torch.where(r1_sig, torch.atan2(r1.imag, r1.real) / (2.0 * math.pi), torch.zeros_like(r1.real))
            ang1 = (-2.0 * math.pi) * nu_cent.unsqueeze(1) * n_idx
            u1 = u64 * torch.complex(torch.cos(ang1), torch.sin(ang1))
        else:
            nu_cent = torch.zeros_like(r1.real)
            u1 = u64

        # Stage 2: Sub-bin FFT peak on 4th-power (QAM/PSK) and 2nd-power (BPSK/PAM) in ONE batched FFT

        u1_2 = u1 * u1
        u1_4 = u1_2 * u1_2
        pwrs = _complex_abs2(torch.fft.fft(torch.stack((u1_4, u1_2), dim=1), n=n_fft, dim=-1))
        nu_both, snr_both = _parabolic_peak_freq_from_pwr(pwrs.reshape(2 * bsz, n_fft), freqs)
        nu_both = nu_both.reshape(bsz, 2)
        snr_both = snr_both.reshape(bsz, 2)
        nu4 = nu_both[:, 0] - torch.round(nu_both[:, 0])
        snr4 = snr_both[:, 0]
        dnu4 = nu4 * 0.25

        nu2 = nu_both[:, 1] - torch.round(nu_both[:, 1])
        snr2 = snr_both[:, 1]
        dnu2 = nu2 * 0.5

        # Clamp weights cleanly to 0 below SNR 16 so noisy/multi-peak sidelobes never trigger 2nd/4th-power peak flips
        w2 = ((snr2 - 16.0).clamp_min(0.0) / 8.0).clamp(0.0, 1.0) * torch.sigmoid(4.0 * (snr2 - 0.5 * snr4))
        w4 = ((snr4 - 16.0).clamp_min(0.0) / 8.0).clamp(0.0, 1.0) * (1.0 - w2)
        dnu = w2 * dnu2 + w4 * dnu4

        nu_total = nu_cent + dnu
        nu_total = nu_total - torch.round(nu_total)
        return nu_total.to(torch.float64)

    def forward(
        self,
        raw_iq: torch.Tensor | np.ndarray,
        *,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _run_length_bucketed(raw_iq, lengths, self._forward_batch)

    def _forward_batch(
        self,
        x_in: torch.Tensor,
        *,
        _pre_u: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        dev = x_in.device
        with torch.autocast(device_type=dev.type, enabled=False):
            # Step 1: Physical DC removal -> RMS normalization
            if _pre_u is not None:
                u_phys, is_null = _pre_u
            else:
                u_phys, _rms, is_null = _rms_and_unit_norm(x_in, zero_mean=True, out_dtype=torch.complex128)
            bsz, n_samp = u_phys.shape

            # Step 1-3: Physical cumulants, blind CFO derotation, and carrier-frame cumulants (fast fused NumPy on CPU)
            if dev.type == "cpu" and not u_phys.requires_grad:
                u_np = u_phys.detach().numpy()
                re_u = u_np.real
                im_u = u_np.imag
                abs2_u_np = re_u * re_u + im_u * im_u
                p_u_np = abs2_u_np.mean(axis=-1)
                abs4_u_np = abs2_u_np * abs2_u_np
                m42_u_np = abs4_u_np.mean(axis=-1)
                m63_u_np = (abs4_u_np * abs2_u_np).mean(axis=-1)
                c42_rad_np = m42_u_np - 2.0 * (p_u_np * p_u_np)
                c63_circ_np = m63_u_np - 9.0 * p_u_np * c42_rad_np - 6.0 * (p_u_np * p_u_np * p_u_np)

                nu_hat = self._estimate_blind_cfo(u_phys)
                nu_np = nu_hat.detach().numpy()
                if n_samp >= 8:
                    n_fft_c = max(256, 1 << (2 * n_samp - 1).bit_length())
                    n_idx_vec, n_idx, _f_c, freqs_n_cached = _CUM_CFO_CACHE[(n_samp, n_fft_c, str(dev))]
                    n_idx_np = n_idx.detach().numpy()
                else:
                    n_idx_np = (np.arange(n_samp, dtype=np.float64)[None, :] - 0.5 * float(n_samp - 1))
                    n_idx_vec = None
                    freqs_n_cached = None

                if bool(np.any(nu_np != 0.0)):
                    ang_t = (-2.0 * math.pi) * ((nu_hat.unsqueeze(1) * n_idx) % 1.0)
                    u_rot_np = u_np * torch.complex(torch.cos(ang_t), torch.sin(ang_t)).detach().numpy()
                else:
                    u_rot_np = u_np
                inv_n = 1.0 / float(max(1, n_samp))
                u_rot_c_np = u_rot_np - (u_rot_np.sum(axis=-1, keepdims=True) * inv_n)
                y_rms_np = np.sqrt(np.maximum((u_rot_c_np.real ** 2 + u_rot_c_np.imag ** 2).sum(axis=-1) * inv_n, 0.0))
                is_null_np = is_null.detach().numpy()
                has_cv_np = (~is_null_np) & (y_rms_np > 1e-4)
                u_derot_np = np.where(has_cv_np[:, None], u_rot_c_np / np.maximum(y_rms_np, 1e-4)[:, None], u_rot_np)
                u_derot = torch.from_numpy(u_derot_np)

                u2_np = u_derot_np * u_derot_np
                abs2_d_np = u_derot_np.real ** 2 + u_derot_np.imag ** 2
                abs4_d_np = abs2_d_np * abs2_d_np
                p_d_np = abs2_d_np.sum(axis=-1) * inv_n

                c20_np = u2_np.sum(axis=-1) * inv_n
                m40_np = (u2_np * u2_np).sum(axis=-1) * inv_n
                m41_np = (abs2_d_np * u2_np).sum(axis=-1) * inv_n
                m42_d_np = abs4_d_np.sum(axis=-1) * inv_n
                m30_np = (u2_np * u_derot_np).sum(axis=-1) * inv_n
                m31_np = (abs2_d_np * u_derot_np).sum(axis=-1) * inv_n
                m63_d_np = (abs4_d_np * abs2_d_np).sum(axis=-1) * inv_n

                c40_np = m40_np - 3.0 * c20_np * c20_np
                c41_np = m41_np - 3.0 * p_d_np * c20_np
                c20_mag2_np = c20_np.real ** 2 + c20_np.imag ** 2
                c42_np = m42_d_np - 2.0 * (p_d_np * p_d_np) - c20_mag2_np

                m30_mag2_np = m30_np.real ** 2 + m30_np.imag ** 2
                m31_mag2_np = m31_np.real ** 2 + m31_np.imag ** 2
                c63_derot_np = (
                    m63_d_np
                    - 9.0 * p_d_np * m42_d_np
                    - 6.0 * (np.conj(c20_np) * m41_np).real
                    - m30_mag2_np
                    - 9.0 * m31_mag2_np
                    + 12.0 * (p_d_np * p_d_np * p_d_np)
                    + 18.0 * p_d_np * c20_mag2_np
                )

                c20_mag_np = np.sqrt(np.maximum(c20_mag2_np, 0.0))
                c40_mag2_np = c40_np.real ** 2 + c40_np.imag ** 2
                c40_mag_np = np.sqrt(np.maximum(c40_mag2_np, 0.0))
                c41_mag2_np = c41_np.real ** 2 + c41_np.imag ** 2
                c41_mag_np = np.sqrt(np.maximum(c41_mag2_np, 0.0))

                log_c20_mag = torch.from_numpy(np.log1p(c20_mag_np))
                log_c40_mag = torch.from_numpy(np.log1p(c40_mag_np))
                log_c41_mag = torch.from_numpy(np.log1p(c41_mag_np))
                c42_signed_log = torch.from_numpy(np.sign(c42_np) * np.log1p(np.abs(c42_np)))
                c63_circ_signed_log = torch.from_numpy(np.sign(c63_circ_np) * np.log1p(np.abs(c63_circ_np)))
                c63_derot_mag = torch.from_numpy(np.log1p(np.abs(c63_derot_np)))

                eta2 = self.phasor_eta * self.phasor_eta
                q_c20_np = c20_np / np.sqrt(c20_mag2_np + eta2)
                q_c40_np = c40_np / np.sqrt(c40_mag2_np + eta2)
                q_c41_np = c41_np / np.sqrt(c41_mag2_np + eta2)
                rel_40_20 = torch.from_numpy(q_c40_np * np.conj(q_c20_np * q_c20_np))
                rel_41_20 = torch.from_numpy(q_c41_np * np.conj(q_c20_np))

                inv_sqrt_n = 1.0 / math.sqrt(float(max(1, n_samp)))
                tau_20 = max(self.gate_mag_thresh, 3.0 * inv_sqrt_n)
                tau_40 = max(self.gate_mag_thresh, 10.5 * inv_sqrt_n)
                tau_41 = max(self.gate_mag_thresh, 5.2 * inv_sqrt_n)

                def _sig_np(x_v: np.ndarray) -> np.ndarray:
                    x_c = np.clip(x_v, -60.0, 60.0)
                    return 1.0 / (1.0 + np.exp(-x_c))

                g_c20_np = _sig_np(self.gate_sharpness * (c20_mag_np - tau_20))
                g_c40_np = _sig_np(self.gate_sharpness * (c40_mag_np - tau_40))
                g_c41_np = _sig_np(self.gate_sharpness * (c41_mag_np - tau_41))
                g_40_20 = torch.from_numpy(g_c40_np * g_c20_np)
                g_41_20 = torch.from_numpy(g_c41_np * g_c20_np)
                c40_mag = torch.from_numpy(c40_mag_np)
                c42 = torch.from_numpy(c42_np)
                c63_derot = torch.from_numpy(c63_derot_np)
                abs2_u = torch.from_numpy(abs2_u_np)
            else:
                abs2_u = _complex_abs2(u_phys)
                p_u = abs2_u.mean(dim=-1)
                abs4_u = abs2_u * abs2_u
                m42_u = abs4_u.mean(dim=-1)
                m63_u = (abs4_u * abs2_u).mean(dim=-1)
                c42_rad = m42_u - 2.0 * (p_u * p_u)
                c63_circ = m63_u - 9.0 * p_u * c42_rad - 6.0 * (p_u * p_u * p_u)

                nu_hat = self._estimate_blind_cfo(u_phys)
                if n_samp >= 8:
                    n_fft_c = max(256, 1 << (2 * n_samp - 1).bit_length())
                    n_idx_vec, n_idx, _f_c, freqs_n_cached = _CUM_CFO_CACHE[(n_samp, n_fft_c, str(dev))]
                else:
                    n_idx = torch.arange(n_samp, dtype=torch.float64, device=dev).unsqueeze(0) - 0.5 * float(n_samp - 1)
                    n_idx_vec = None
                    freqs_n_cached = None
                ang = (-2.0 * math.pi) * nu_hat.unsqueeze(1) * n_idx
                u_rot = u_phys * torch.complex(torch.cos(ang), torch.sin(ang))
                u_rot_c = u_rot - u_rot.mean(dim=-1, keepdim=True)
                y_rms_d = torch.sqrt(_complex_abs2(u_rot_c).mean(dim=-1).clamp_min(0.0))
                has_carrier_var = (~is_null) & (y_rms_d > 1e-4)
                u_derot = torch.where(
                    has_carrier_var.unsqueeze(-1),
                    u_rot_c / y_rms_d.clamp_min(1e-4).unsqueeze(-1),
                    u_rot,
                )

                u2 = u_derot * u_derot
                u3 = u2 * u_derot
                u4 = u2 * u2
                abs2_d = _complex_abs2(u_derot)
                abs4_d = abs2_d * abs2_d
                p_d = abs2_d.mean(dim=-1)

                c20 = u2.mean(dim=-1)
                m40 = u4.mean(dim=-1)
                m41 = (abs2_d * u2).mean(dim=-1)
                m42_d = abs4_d.mean(dim=-1)
                m30 = u3.mean(dim=-1)
                m31 = (abs2_d * u_derot).mean(dim=-1)
                m63_d = (abs4_d * abs2_d).mean(dim=-1)

                c40 = m40 - 3.0 * c20 * c20
                c41 = m41 - 3.0 * p_d * c20
                c20_mag2 = _complex_abs2(c20)
                c42 = m42_d - 2.0 * (p_d * p_d) - c20_mag2

                m30_mag2 = _complex_abs2(m30)
                m31_mag2 = _complex_abs2(m31)
                c63_derot = (
                    m63_d
                    - 9.0 * p_d * m42_d
                    - 6.0 * (torch.conj(c20) * m41).real
                    - m30_mag2
                    - 9.0 * m31_mag2
                    + 12.0 * (p_d * p_d * p_d)
                    + 18.0 * p_d * c20_mag2
                )

                c20_mag = _complex_abs(c20)
                c40_mag = _complex_abs(c40)
                c41_mag = _complex_abs(c41)

                log_c20_mag = torch.log1p(c20_mag)
                log_c40_mag = torch.log1p(c40_mag)
                log_c41_mag = torch.log1p(c41_mag)
                c42_signed_log = torch.sign(c42) * torch.log1p(c42.abs())
                c63_circ_signed_log = torch.sign(c63_circ) * torch.log1p(c63_circ.abs())
                c63_derot_mag = torch.log1p(c63_derot.abs())

                eta2 = self.phasor_eta * self.phasor_eta
                q_c20 = c20 / torch.sqrt(c20_mag2 + eta2)
                q_c40 = c40 / torch.sqrt(_complex_abs2(c40) + eta2)
                q_c41 = c41 / torch.sqrt(_complex_abs2(c41) + eta2)

                rel_40_20 = q_c40 * torch.conj(q_c20 * q_c20)
                rel_41_20 = q_c41 * torch.conj(q_c20)

                inv_sqrt_n = 1.0 / math.sqrt(float(max(1, n_samp)))
                tau_20 = max(self.gate_mag_thresh, 3.0 * inv_sqrt_n)
                tau_40 = max(self.gate_mag_thresh, 10.5 * inv_sqrt_n)
                tau_41 = max(self.gate_mag_thresh, 5.2 * inv_sqrt_n)

                g_c20 = torch.sigmoid(self.gate_sharpness * (c20_mag - tau_20))
                g_c40 = torch.sigmoid(self.gate_sharpness * (c40_mag - tau_40))
                g_c41 = torch.sigmoid(self.gate_sharpness * (c41_mag - tau_41))
                g_40_20 = g_c40 * g_c20
                g_41_20 = g_c41 * g_c20

            # Step 4: Bounded SNR-shrinkage debiased cumulants (CUM[10..12], strictly gated on bandlimited signals!)
            # Preserves CUM[0..9] raw/un-amplified for sps=1 constellations and UniversalAbstainGate!
            if n_samp >= 64:
                lw_c = 64
                n_fr_c = n_samp // lw_c
                uc_s = u_phys[:, : n_fr_c * lw_c].reshape(bsz, n_fr_c, lw_c).to(torch.complex64)
                _get_stft_window(lw_c, "kaiser", 9.0, dev)
                win_c = _WINDOW_F32_CACHE[("kaiser", lw_c, 9.0, str(dev))].view(1, 1, lw_c)
                spec_c = torch.fft.fft(uc_s * win_c, dim=-1)
                p_c32 = spec_c.real * spec_c.real + spec_c.imag * spec_c.imag  # [B, T_c, 64]
                if dev.type == "cpu" and not u_phys.requires_grad:
                    p_c32_np = p_c32.detach().numpy()
                    p_c_flat = p_c32_np.reshape(bsz, -1)
                    n_pc = int(p_c_flat.shape[-1])
                    p_tot_c_np = np.maximum(p_c_flat.sum(axis=-1).astype(np.float64) / float(n_pc), 1e-18)
                    p25, p50 = 0.25 * float(n_pc - 1), 0.50 * float(n_pc - 1)
                    lo25, hi25 = int(math.floor(p25)), int(math.ceil(p25))
                    lo50, hi50 = int(math.floor(p50)), int(math.ceil(p50))
                    part_c = np.partition(p_c_flat, sorted({lo25, hi25, lo50, hi50}), axis=-1)
                    q25_c = (part_c[:, lo25] * (1.0 - (p25 - lo25)) + part_c[:, hi25] * (p25 - lo25) if hi25 != lo25 else part_c[:, lo25]).astype(np.float64)
                    q50_c = (part_c[:, lo50] * (1.0 - (p50 - lo50)) + part_c[:, hi50] * (p50 - lo50) if hi50 != lo50 else part_c[:, lo50]).astype(np.float64)
                    floor_c_np = np.maximum(np.minimum(q25_c / 0.28768207, q50_c / 0.69314718), 1e-18)
                    psd_c_np = p_c32_np.sum(axis=1) / float(max(1, n_fr_c))
                    pq25 = 0.25 * float(lw_c - 1)
                    lo_pq, hi_pq = int(math.floor(pq25)), int(math.ceil(pq25))
                    part_pq = np.partition(psd_c_np, sorted({lo_pq, hi_pq}), axis=-1)
                    psd_q25_np = np.maximum((part_pq[:, lo_pq] * (1.0 - (pq25 - lo_pq)) + part_pq[:, hi_pq] * (pq25 - lo_pq) if hi_pq != lo_pq else part_pq[:, lo_pq]).astype(np.float64), 1e-18)
                    psd_c_f64 = psd_c_np.astype(np.float64)
                    spec_occ_np = (psd_c_f64 > (2.5 * psd_q25_np[:, None])).sum(axis=-1) / float(lw_c)
                    spec_prom_np = psd_c_f64.max(axis=-1) / psd_q25_np
                    is_bl_np = (~is_null.detach().numpy()) & (spec_occ_np < 0.42) & (spec_prom_np > 5.0)
                    u_frac_np = np.clip(1.0 - (floor_c_np / p_tot_c_np), 0.0, 1.0)
                    n_eff = max(64.0, float(n_samp) * 0.25)
                    u4_f_np = u_frac_np ** 4
                    u6_f_np = u4_f_np * (u_frac_np * u_frac_np)
                    w_snr2_np = u4_f_np / (u4_f_np + 24.0 / n_eff)
                    w_snr3_np = u6_f_np / (u6_f_np + 36.0 / n_eff)
                    a_max = 3.5
                    r_min2, r_min3 = a_max ** (-0.5), a_max ** (-1.0 / 3.0)
                    h_2 = torch.from_numpy(np.where(is_bl_np, 1.0 + w_snr2_np * (np.minimum(a_max, np.maximum(u_frac_np, r_min2) ** (-2)) - 1.0), 1.0))
                    h_3 = torch.from_numpy(np.where(is_bl_np, 1.0 + w_snr3_np * (np.minimum(a_max, np.maximum(u_frac_np, r_min3) ** (-3)) - 1.0), 1.0))
                else:
                    p_tot_c = p_c32.mean(dim=(1, 2)).clamp_min(1e-18).to(torch.float64)
                    qs_c = _quantiles_lastdim(p_c32.reshape(bsz, -1), (0.25, 0.50)).to(torch.float64)
                    floor_c = torch.minimum(qs_c[:, 0] / 0.28768207, qs_c[:, 1] / 0.69314718).clamp_min(1e-18)
                    psd_c = p_c32.mean(dim=1).to(torch.float64)
                    psd_q25 = _quantiles_lastdim(psd_c, (0.25,))[:, 0].clamp_min(1e-18)
                    spec_occ = (psd_c > 2.5 * psd_q25.unsqueeze(1)).to(torch.float64).mean(dim=-1)
                    spec_prom = psd_c.max(dim=-1).values / psd_q25
                    is_bandlim = (~is_null) & (spec_occ < 0.42) & (spec_prom > 5.0)
                    u_frac = (1.0 - (floor_c / p_tot_c)).clamp(0.0, 1.0)
                    n_eff = max(64.0, float(n_samp) * 0.25)
                    u4_f = u_frac * u_frac * u_frac * u_frac
                    u6_f = u4_f * u_frac * u_frac
                    w_snr2 = u4_f / (u4_f + 24.0 / n_eff)
                    w_snr3 = u6_f / (u6_f + 36.0 / n_eff)
                    a_max = 3.5
                    r_min2, r_min3 = a_max ** (-0.5), a_max ** (-1.0 / 3.0)
                    h_2 = torch.where(
                        is_bandlim,
                        1.0 + w_snr2 * (torch.minimum(torch.full_like(u_frac, a_max), u_frac.clamp_min(r_min2).pow(-2)) - 1.0),
                        torch.ones_like(u_frac),
                    )
                    h_3 = torch.where(
                        is_bandlim,
                        1.0 + w_snr3 * (torch.minimum(torch.full_like(u_frac, a_max), u_frac.clamp_min(r_min3).pow(-3)) - 1.0),
                        torch.ones_like(u_frac),
                    )
            else:
                h_2 = torch.ones((bsz,), dtype=torch.float64, device=dev)
                h_3 = torch.ones((bsz,), dtype=torch.float64, device=dev)

            log_c40_deb_mag = torch.log1p(h_2 * c40_mag)
            c42_deb_signed_log = torch.sign(c42) * torch.log1p(h_2 * c42.abs())
            c63_deb_mag = torch.log1p(h_3 * c63_derot.abs())

            # Step 5: Blind Oerder-Meyr 1-sps Timing Recovery + Strobe Constellation Moments (CUM[13..20])
            sps_valid = torch.zeros((bsz,), dtype=torch.float64, device=dev)
            sym_rate_norm = torch.zeros((bsz,), dtype=torch.float64, device=dev)
            log_c40_1sps_mag = torch.zeros((bsz,), dtype=torch.float64, device=dev)
            c42_1sps_signed_log = torch.zeros((bsz,), dtype=torch.float64, device=dev)
            c63_1sps_signed_log = torch.zeros((bsz,), dtype=torch.float64, device=dev)
            m84_1sps_log = torch.zeros((bsz,), dtype=torch.float64, device=dev)
            i_kurt_1sps_log = torch.zeros((bsz,), dtype=torch.float64, device=dev)
            amp_ring_spread_1sps = torch.zeros((bsz,), dtype=torch.float64, device=dev)

            if n_samp >= 128:
                if dev.type == "cpu" and not u_phys.requires_grad:
                    amp_u_np = np.sqrt(abs2_u_np + 1e-12)
                    amp_u_mu = amp_u_np.mean(axis=-1)
                    amp_u_diff = amp_u_np - amp_u_mu[:, None]
                    env_cv_u_np = np.sqrt(np.maximum((amp_u_diff * amp_u_diff).mean(axis=-1), 0.0)) / np.maximum(amp_u_mu, 1e-6)
                    act_duty_u_np = (amp_u_np > 0.15).mean(axis=-1)
                    blk_sz = 32
                    n_blks = n_samp // blk_sz
                    blk_e_np = abs2_u_np[:, : n_blks * blk_sz].reshape(bsz, n_blks, blk_sz).mean(axis=-1)
                    blk_mean_np = np.maximum(blk_e_np.mean(axis=-1), 1e-18)
                    blk_duty_np = (blk_e_np > (0.25 * blk_mean_np[:, None])).mean(axis=-1)
                    blk_crest_np = np.log1p(np.clip(blk_e_np.max(axis=-1) / blk_mean_np, 0.0, 100.0)) / math.log(101.0)
                    guard_ok = torch.from_numpy(
                        (~is_null_np)
                        & (env_cv_u_np >= 0.08)
                        & (env_cv_u_np <= 0.58)
                        & (act_duty_u_np >= 0.68)
                        & (blk_duty_np >= 0.88)
                        & (blk_crest_np <= 0.32)
                    )
                else:
                    amp_u = torch.sqrt(abs2_u + 1e-12)
                    env_cv_u = amp_u.std(dim=-1, unbiased=False) / amp_u.mean(dim=-1).clamp_min(1e-6)
                    act_duty_u = (amp_u > 0.15).to(torch.float64).mean(dim=-1)
                    blk_sz = 32
                    n_blks = n_samp // blk_sz
                    blk_e = abs2_u[:, : n_blks * blk_sz].reshape(bsz, n_blks, blk_sz).mean(dim=-1)
                    blk_mean = blk_e.mean(dim=-1).clamp_min(1e-18)
                    blk_duty = (blk_e > 0.25 * blk_mean.unsqueeze(-1)).to(torch.float64).mean(dim=-1)
                    blk_crest = torch.log1p((blk_e.max(dim=-1).values / blk_mean).clamp(0.0, 100.0)) / math.log(101.0)
                    guard_ok = (
                        (~is_null)
                        & (env_cv_u >= 0.08)
                        & (env_cv_u <= 0.58)
                        & (act_duty_u >= 0.68)
                        & (blk_duty >= 0.88)
                        & (blk_crest <= 0.32)
                    )

                j0 = max(32, int(math.ceil(float(n_samp) / 32.0)))
                j1 = int(math.floor(0.40 * float(n_samp)))
                if j1 > j0 and bool(guard_ok.any().item()):
                    if dev.type == "cpu" and not u_phys.requires_grad:
                        y_sq_np = (abs2_u_np - (abs2_u_np.sum(axis=-1, keepdims=True) / float(n_samp))).astype(np.float32)
                        y_sq = torch.from_numpy(y_sq_np)
                        x_sq_fft = torch.fft.rfft(y_sq, dim=-1)
                        p_sq_np = (x_sq_fft.real * x_sq_fft.real + x_sq_fft.imag * x_sq_fft.imag).detach().numpy()
                        p_j_np = p_sq_np[:, j0 : j1 + 1]
                        k_bins = int(p_j_np.shape[-1])
                        pos_j = 0.5 * float(k_bins - 1)
                        lo_j, hi_j = int(math.floor(pos_j)), int(math.ceil(pos_j))
                        part_j = np.partition(p_j_np, sorted({lo_j, hi_j}), axis=-1)
                        med_j_np = np.maximum(0.5 * (part_j[:, lo_j] + part_j[:, hi_j]) if hi_j != lo_j else part_j[:, lo_j], 1e-18)
                        k_rel_np = np.argmax(p_j_np, axis=-1)
                        t_stat_np = p_j_np[np.arange(bsz), k_rel_np] / med_j_np
                        tau_bonf = 1.4426950408889634 * (math.log(float(max(2, k_bins))) + 5.298317366548036)
                        valid_mask_1 = guard_ok & torch.from_numpy(t_stat_np > tau_bonf)
                        k_rel = torch.from_numpy(k_rel_np)
                    else:
                        y_sq = (abs2_u - abs2_u.mean(dim=-1, keepdim=True)).to(torch.float32)
                        x_sq_fft = torch.fft.rfft(y_sq, dim=-1)
                        p_sq = x_sq_fft.real * x_sq_fft.real + x_sq_fft.imag * x_sq_fft.imag
                        p_j = p_sq[:, j0 : j1 + 1]
                        k_bins = int(p_j.shape[-1])
                        med_j = _quantiles_lastdim(p_j, (0.5,))[:, 0].clamp_min(1e-18)
                        t_stat = p_j.max(dim=-1).values / med_j
                        k_rel = p_j.argmax(dim=-1)
                        tau_bonf = 1.4426950408889634 * (math.log(float(max(2, k_bins))) + 5.298317366548036)
                        valid_mask_1 = guard_ok & (t_stat > tau_bonf)

                    if bool(valid_mask_1.any().item()):
                        n_vec = n_idx_vec.squeeze(0) if n_idx_vec is not None else torch.arange(n_samp, dtype=torch.float64, device=dev)
                        freqs_n = freqs_n_cached if freqs_n_cached is not None else torch.fft.fftfreq(n_samp, d=1.0, device=dev).to(torch.float64).abs()
                        freqs_n32 = freqs_n.to(torch.float32)
                        n_rfft = int(x_sq_fft.shape[-1])
                        v_indices = torch.nonzero(valid_mask_1, as_tuple=False).squeeze(-1)
                        u_specs_v = torch.fft.fft(u_derot[v_indices].to(torch.complex64), dim=-1)
                        for v_i, b in enumerate(v_indices.tolist()):
                            k_pk = j0 + int(k_rel[b].item())
                            delta_b = 0.0
                            if 1 <= k_pk < n_rfft - 1:
                                x_m = x_sq_fft[b, k_pk - 1]
                                x_0 = x_sq_fft[b, k_pk]
                                x_p = x_sq_fft[b, k_pk + 1]
                                denom = 2.0 * x_0 - x_m - x_p
                                d_abs = abs(complex(denom.item()))
                                if d_abs > 1e-12:
                                    ratio_j = (x_m - x_p) / denom
                                    delta_b = max(-0.5, min(0.5, float(ratio_j.real.item())))
                            f_sym = max(1.0 / 32.0, min(0.40, (float(k_pk) + delta_b) / float(n_samp)))

                            # Matched RRC lowpass filter around DC in float64 (cos ONLY on transition bins!)
                            f_lo_mf = 0.5 * f_sym * (1.0 - 0.35)
                            f_hi_mf = min(0.5, 0.5 * f_sym * (1.0 + 0.35))
                            h_rc = torch.zeros_like(freqs_n)
                            h_rc[freqs_n <= f_lo_mf] = 1.0
                            if f_hi_mf > f_lo_mf:
                                trans_mf = (freqs_n > f_lo_mf) & (freqs_n < f_hi_mf)
                                if bool(trans_mf.any().item()):
                                    h_rc[trans_mf] = 0.5 * (1.0 + torch.cos(math.pi * (freqs_n[trans_mf] - f_lo_mf) / (f_hi_mf - f_lo_mf)))
                            h_rrc32 = torch.sqrt(h_rc.clamp_min(0.0)).to(torch.float32)
                            u_spec32 = u_specs_v[v_i]
                            oob_m = freqs_n32 >= min(0.42, 0.75 * f_sym)
                            if bool(oob_m.any().item()):
                                us_o = u_spec32[oob_m]
                                if dev.type == "cpu" and not u_phys.requires_grad:
                                    psd_oob_np = ((us_o.real * us_o.real + us_o.imag * us_o.imag) / float(n_samp)).detach().numpy()
                                    pos_o = 0.5 * float(psd_oob_np.size - 1)
                                    lo_o, hi_o = int(math.floor(pos_o)), int(math.ceil(pos_o))
                                    part_o = np.partition(psd_oob_np, sorted({lo_o, hi_o}))
                                    med_o = 0.5 * float(part_o[lo_o] + part_o[hi_o]) if hi_o != lo_o else float(part_o[lo_o])
                                    n0_est = med_o / 0.69314718
                                else:
                                    psd_oob = (us_o.real * us_o.real + us_o.imag * us_o.imag) / float(n_samp)
                                    n0_est = float(_quantiles_lastdim(psd_oob.unsqueeze(0), (0.5,))[0, 0].item()) / 0.69314718
                            else:
                                n0_est = 0.0
                            mf_spec = u_spec32 * h_rrc32
                            p_mf = float(((mf_spec.real * mf_spec.real + mf_spec.imag * mf_spec.imag).sum().item()) / float(n_samp * n_samp))
                            n_mf = n0_est * float(h_rc.mean().item())
                            rho_n = max(0.0, min(0.60, n_mf / max(1e-12, p_mf)))
                            rho_s = 1.0 - rho_n
                            p_tot_u = 1.0 if (dev.type == "cpu" and not u_phys.requires_grad and bool(has_cv_np[b])) else float(_complex_abs2(u_derot[b]).mean().item())
                            sig_mf_est = max(0.0, p_mf - n_mf)
                            sig_tot_est = max(1e-12, p_tot_u - n0_est)
                            if (sig_mf_est / sig_tot_est) < 0.50:
                                continue
                            ub_mf = torch.fft.ifft(mf_spec)
                            amp_mf = _complex_abs(ub_mf)
                            cv_mf = float((amp_mf.std(unbiased=False) / amp_mf.mean().clamp_min(1e-6)).item())
                            if cv_mf < 0.21:
                                continue

                            # Exact Oerder-Meyr phase e in symbol units [0, 1) (deferred AFTER mf/cv guards!)
                            ang_1 = (-2.0 * math.pi * f_sym) * n_vec
                            ys_b = y_sq[b].to(torch.float64)
                            a1_re = float((ys_b * torch.cos(ang_1)).sum().item())
                            a1_im = float((ys_b * torch.sin(ang_1)).sum().item())
                            e_sym = (-math.atan2(a1_im, a1_re) / (2.0 * math.pi)) % 1.0
                            m_max = int(math.floor((float(n_samp - 3) * f_sym) - e_sym))
                            if m_max < 31:
                                continue
                            j_idx = torch.arange(m_max + 1, dtype=torch.float64, device=dev)
                            t_j = (e_sym + j_idx) / f_sym
                            valid_tj = (t_j >= 1.5) & (t_j <= float(n_samp - 2.5))
                            t_j = t_j[valid_tj]
                            if t_j.numel() < 32:
                                continue

                            # Catmull-Rom 4-tap cubic interpolation at t_j on matched-filtered u_derot[b]
                            i1 = torch.floor(t_j).to(torch.long)
                            frac = (t_j - i1.to(torch.float64)).to(torch.float32)
                            f2 = frac * frac
                            f3 = f2 * frac
                            w0 = -0.5 * f3 + f2 - 0.5 * frac
                            w1 = 1.5 * f3 - 2.5 * f2 + 1.0
                            w2 = -1.5 * f3 + 2.0 * f2 + 0.5 * frac
                            w3 = 0.5 * f3 - 0.5 * f2
                            z_sym = (
                                ub_mf[(i1 - 1).clamp(0, n_samp - 1)] * w0
                                + ub_mf[i1.clamp(0, n_samp - 1)] * w1
                                + ub_mf[(i1 + 1).clamp(0, n_samp - 1)] * w2
                                + ub_mf[(i1 + 2).clamp(0, n_samp - 1)] * w3
                            ).to(torch.complex128)
                            z_sym = z_sym - z_sym.mean()
                            z_rms = torch.sqrt(_complex_abs2(z_sym).mean().clamp_min(0.0))
                            if float(z_rms.item()) <= 1e-6:
                                continue
                            z_sym = z_sym / z_rms

                            # Fast lag-1 / 4th-power CFO polish on 1-sps strobe samples (avoids full 2*N FFT!)
                            z_u1 = z_sym
                            z1_4 = z_u1 * z_u1 * z_u1 * z_u1
                            r4_1 = (z1_4[1:] * torch.conj(z1_4[:-1])).sum()
                            nu_s = torch.atan2(r4_1.imag, r4_1.real) / (8.0 * math.pi)
                            if abs(float(nu_s.item())) > 1e-5:
                                m_vec = torch.arange(z_sym.shape[0], dtype=torch.float64, device=dev) - 0.5 * float(z_sym.shape[0] - 1)
                                ang_s = (-2.0 * math.pi) * nu_s * m_vec
                                z_sym = z_sym * torch.complex(torch.cos(ang_s), torch.sin(ang_s))
                                z_sym = z_sym - z_sym.mean()
                                z_rms2 = torch.sqrt(_complex_abs2(z_sym).mean().clamp_min(0.0))
                                if float(z_rms2.item()) <= 1e-6:
                                    continue
                                z_sym = z_sym / z_rms2

                            z2 = z_sym * z_sym
                            z3 = z2 * z_sym
                            z4 = z2 * z2
                            az2 = _complex_abs2(z_sym)
                            az4 = az2 * az2
                            pz = az2.mean()
                            c20_z = z2.mean()
                            c20_zm2 = _complex_abs2(c20_z)
                            m40_z = z4.mean()
                            m41_z = (az2 * z2).mean()
                            m42_z = az4.mean()
                            m63_z = (az4 * az2).mean()
                            m84_z = (az4 * az4).mean()

                            c40_z = m40_z - 3.0 * c20_z * c20_z
                            c42_z = m42_z - 2.0 * (pz * pz) - c20_zm2
                            c63_z = (
                                m63_z
                                - 9.0 * pz * m42_z
                                - 6.0 * (torch.conj(c20_z) * m41_z).real
                                - _complex_abs2(z3.mean())
                                - 9.0 * _complex_abs2((az2 * z_sym).mean())
                                + 12.0 * (pz * pz * pz)
                                + 18.0 * pz * c20_zm2
                            )

                            # 4th-power axis alignment for symmetric marginal kurtosis E[I^4]/E[I^2]^2
                            m40_mag = float(_complex_abs(m40_z).item())
                            if m40_mag > 1e-4:
                                th4 = 0.25 * math.atan2(float(m40_z.imag.item()), float(m40_z.real.item()))
                                z_al = z_sym * complex(math.cos(-th4), math.sin(-th4))
                            else:
                                z_al = z_sym
                            i_v = z_al.real
                            q_v = z_al.imag
                            i2 = (i_v * i_v).mean().clamp_min(1e-8)
                            q2 = (q_v * q_v).mean().clamp_min(1e-8)
                            ik_val = 0.5 * ((i_v * i_v * i_v * i_v).mean() / (i2 * i2) + (q_v * q_v * q_v * q_v).mean() / (q2 * q2))

                            sps_valid[b] = 1.0
                            sym_rate_norm[b] = f_sym
                            # Exact analytical AWGN moment debiasing inside matched-filter passband (rho_s + rho_n = 1)
                            rs2 = rho_s * rho_s
                            rs3 = rs2 * rho_s
                            rs4 = rs2 * rs2
                            rn2 = rho_n * rho_n
                            m42_v = float(m42_z.item())
                            m63_v = float(m63_z.item())
                            m84_v = float(m84_z.item())
                            m42_s = max(0.85, (m42_v - 4.0 * rho_s * rho_n - 2.0 * rn2) / rs2)
                            m63_s = max(0.80, (m63_v - 9.0 * rs2 * rho_n * m42_s - 18.0 * rho_s * rn2 - 6.0 * rn2 * rho_n) / rs3)
                            m84_s = max(0.75, (m84_v - 16.0 * rs3 * rho_n * m63_s - 72.0 * rs2 * rn2 * m42_s - 96.0 * rho_s * rn2 * rho_n - 24.0 * rn2 * rn2) / rs4)
                            c40_s = float(_complex_abs(c40_z).item()) / rs2
                            c42_s = m42_s - 2.0 - float(c20_zm2.item()) / rs2
                            c63_s = float(c63_z.item()) / rs3
                            ring_s = math.sqrt(max(0.0, m42_s - 1.0))

                            log_c40_1sps_mag[b] = math.log1p(min(1e3, c40_s))
                            c42_1sps_signed_log[b] = (1.0 if c42_s >= 0.0 else -1.0) * math.log1p(min(1e3, abs(c42_s)))
                            c63_1sps_signed_log[b] = (1.0 if c63_s >= 0.0 else -1.0) * math.log1p(min(1e3, abs(c63_s)))
                            m84_1sps_log[b] = math.log1p(min(1e4, m84_s))
                            i_kurt_1sps_log[b] = torch.log1p(ik_val.clamp(0.0, 100.0))
                            amp_ring_spread_1sps[b] = math.log1p(min(20.0, ring_s))

            feats = torch.stack(
                (
                    log_c20_mag,
                    log_c40_mag,
                    log_c41_mag,
                    c42_signed_log,
                    c63_circ_signed_log,
                    c63_derot_mag,
                    g_40_20 * rel_40_20.real.clamp(-1.0, 1.0),
                    g_40_20 * rel_40_20.imag.clamp(-1.0, 1.0),
                    g_41_20 * rel_41_20.real.clamp(-1.0, 1.0),
                    g_41_20 * rel_41_20.imag.clamp(-1.0, 1.0),
                    log_c40_deb_mag,
                    c42_deb_signed_log,
                    c63_deb_mag,
                    sps_valid,
                    sym_rate_norm,
                    log_c40_1sps_mag,
                    c42_1sps_signed_log,
                    c63_1sps_signed_log,
                    m84_1sps_log,
                    i_kurt_1sps_log,
                    amp_ring_spread_1sps,
                ),
                dim=-1,
            ).to(torch.float32)
            feats = torch.where(is_null.unsqueeze(-1), torch.zeros_like(feats), feats)
            feats = torch.where(torch.isfinite(feats), feats, torch.zeros_like(feats))
        return feats


# ---------------------------------------------------------------------------
# 4. Instantaneous Envelope / Frequency / PAPR Statistics (12 features)
# ---------------------------------------------------------------------------

class InstantaneousStatsOp(nn.Module):
    """Envelope, PAPR, constant-modulus, & active-masked instantaneous frequency stats -> `[B, 12]`."""

    def __init__(self, amp_mask_thresh: float = 0.15) -> None:
        super().__init__()
        self.amp_mask_thresh = float(amp_mask_thresh)

    def forward(
        self,
        raw_iq: torch.Tensor | np.ndarray,
        *,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _run_length_bucketed(raw_iq, lengths, self._forward_batch)

    def _forward_batch(
        self,
        x_in: torch.Tensor,
        *,
        _pre_u: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        dev = x_in.device
        with torch.autocast(device_type=dev.type, enabled=False):
            # Keep signal mean intact so OOK silent gaps remain <= 0.15 after RMS normalization!
            if _pre_u is not None:
                u, is_null = _pre_u
            else:
                u, _rms, is_null = _rms_and_unit_norm(x_in, zero_mean=False)
            bsz, n_samp = u.shape

            if dev.type == "cpu" and not u.requires_grad:
                u_np = u.detach().numpy()
                re = u_np.real
                im = u_np.imag
                pwr = re * re + im * im
                amp = np.sqrt(pwr + pwr.dtype.type(1e-12))
                mean_pwr = np.maximum(pwr.mean(axis=-1), 1e-12)
                peak_pwr = pwr.max(axis=-1)
                papr_db = 10.0 * np.log10(np.maximum(peak_pwr / mean_pwr, 1.0))
                papr_db_scaled = np.clip(papr_db / 20.0, 0.0, 2.0).astype(np.float32)

                crest_factor = (np.clip(amp.max(axis=-1) / np.sqrt(mean_pwr), 0.0, 20.0) / 10.0).astype(np.float32)
                amp_mu = amp.mean(axis=-1)
                amp_mean_c = np.maximum(amp_mu, 1e-6)
                amp_diff = amp - amp_mu[:, None]
                amp_var = (amp_diff * amp_diff).mean(axis=-1)
                amp_std = np.sqrt(np.maximum(amp_var, 0.0))
                env_cv = np.clip(amp_std / amp_mean_c, 0.0, 5.0).astype(np.float32)

                env_skew_t, env_kurt_t = _skew_and_kurtosis(torch.from_numpy(amp))
                env_skew = env_skew_t.detach().numpy()
                env_kurt = env_kurt_t.detach().numpy()
                env_skewness = np.clip(env_skew, -5.0, 5.0).astype(np.float32)
                env_kurtosis_log = (np.sign(env_kurt) * np.log1p(np.abs(env_kurt))).astype(np.float32)

                if n_samp == 0:
                    env_iqr_ratio = np.zeros((bsz,), dtype=np.float32)
                else:
                    q_specs = []
                    kth_q = []
                    for qp in (0.25, 0.50, 0.75):
                        pos = qp * float(n_samp - 1)
                        lo = int(math.floor(pos))
                        hi = int(math.ceil(pos))
                        q_specs.append((lo, hi, pos - float(lo)))
                        kth_q.append(lo)
                        if hi != lo:
                            kth_q.append(hi)
                    part_q = np.partition(amp.astype(np.float32, copy=False), sorted(set(kth_q)), axis=-1)
                    q_vals = [part_q[:, lo] * (1.0 - fr) + part_q[:, hi] * fr if hi != lo else part_q[:, lo] for lo, hi, fr in q_specs]
                    env_iqr_ratio = np.clip((q_vals[2] - q_vals[0]) / np.maximum(q_vals[1], 0.05), 0.0, 10.0).astype(np.float32)

                p_m1 = pwr - 1.0
                cm_dev_raw = (p_m1 * p_m1).mean(axis=-1)
                cm_deviation = np.log1p(np.clip(cm_dev_raw, 0.0, 100.0)).astype(np.float32)

                active_np = amp > self.amp_mask_thresh
                active_duty_frac = active_np.mean(axis=-1).astype(np.float32)

                if n_samp >= 2:
                    pair_act = active_np[:, 1:] & active_np[:, :-1]
                    u64_np = u_np.astype(np.complex128, copy=False)
                    d_u = u64_np[:, 1:] * np.conj(u64_np[:, :-1])
                    cnt = np.maximum(pair_act.sum(axis=-1).astype(np.float64), 1.0)
                    d_mean = (d_u * pair_act).sum(axis=-1, keepdims=True) / cnt[:, None]
                    d_cent = d_u * np.conj(d_mean)
                    dc_re = d_cent.real
                    dc_im = np.where((dc_re < 0.0) & (np.abs(d_cent.imag) < 1e-5 * np.abs(dc_re)), 0.0, d_cent.imag)
                    f_inst_np = (np.arctan2(dc_im, dc_re) / (2.0 * math.pi)).astype(np.float32)

                    pa_f = pair_act.astype(np.float32)
                    cnt32 = np.maximum(pa_f.sum(axis=-1), 1.0)
                    has_pairs = cnt32 >= 4.0
                    inst_freq_abs_mean = np.where(has_pairs, (np.abs(f_inst_np) * pa_f).sum(axis=-1) / cnt32, 0.0).astype(np.float32)
                    f_mu = (f_inst_np * pa_f).sum(axis=-1, keepdims=True) / cnt32[:, None]
                    f_diff = (f_inst_np - f_mu) * pa_f
                    f_var = (f_diff * f_diff).sum(axis=-1) / cnt32
                    inst_freq_std = np.where(has_pairs, np.sqrt(np.maximum(f_var, 0.0)), 0.0).astype(np.float32)
                    zf = (f_diff / np.sqrt(f_var + 1e-8)[:, None]) * pa_f
                    zf2 = zf * zf
                    f_skew = np.where(has_pairs, (zf2 * zf).sum(axis=-1) / cnt32, 0.0)
                    f_ex_kurt = np.where(has_pairs, (zf2 * zf2).sum(axis=-1) / cnt32 - 3.0, 0.0)
                    inst_freq_kurtosis_log = np.where(has_pairs, np.sign(f_ex_kurt) * np.log1p(np.abs(f_ex_kurt)), 0.0).astype(np.float32)
                    inst_freq_bimodality = np.where(has_pairs, np.clip((f_skew * f_skew + 1.0) / np.maximum(f_ex_kurt + 3.0, 1.0), 0.0, 1.0), 0.0).astype(np.float32)

                    use_lag3 = (inst_freq_abs_mean < 0.12) & (n_samp >= 10)
                    inst_df_kurtosis_log = np.zeros((bsz,), dtype=np.float32)
                    inst_freq_edge_dwell_ratio = np.zeros((bsz,), dtype=np.float32)
                    if bool(np.any(use_lag3)):
                        pa3 = active_np[:, 3:] & active_np[:, :-3]
                        d_u3 = u_np[:, 3:] * np.conj(u_np[:, :-3])
                        pa3_f = pa3.astype(np.float32)
                        c3 = np.maximum(pa3_f.sum(axis=-1, keepdims=True), 1.0)
                        d_m3 = (d_u3 * pa3_f).sum(axis=-1, keepdims=True) / c3
                        dc3 = d_u3 * np.conj(d_m3)
                        dc3_im = np.where((dc3.real < 0.0) & (np.abs(dc3.imag) < 1e-5 * np.abs(dc3.real)), 0.0, dc3.imag)
                        f_lag3 = (np.arctan2(dc3_im, dc3.real) / dc3.real.dtype.type(6.0 * math.pi)).astype(np.float32)
                        df3 = f_lag3[:, 3:] - f_lag3[:, :-3]
                        df3 = df3 - np.round(df3)
                        df3_valid_np = pa3[:, 3:] & pa3[:, :-3]
                        _, df3_kurt_t = _skew_and_kurtosis(torch.from_numpy(df3), torch.from_numpy(df3_valid_np))
                        df3_kurt = df3_kurt_t.detach().numpy()
                        has_df3 = use_lag3 & (df3_valid_np.sum(axis=-1) >= 8)
                        inst_df_kurtosis_log = np.where(has_df3, np.sign(df3_kurt) * np.log1p(np.abs(df3_kurt)), 0.0).astype(np.float32)

                        abs_f3 = np.abs(f_lag3)
                        if bool(np.any(~use_lag3)):
                            df_v = (pair_act[:, 1:] & pair_act[:, :-1]).astype(np.float32)
                            df_i = f_inst_np[:, 1:] - f_inst_np[:, :-1]
                            df_i = df_i - np.round(df_i)
                            cnt_di = np.maximum(df_v.sum(axis=-1), 1.0)
                            mu_di = (df_i * df_v).sum(axis=-1, keepdims=True) / cnt_di[:, None]
                            diff_di = (df_i - mu_di) * df_v
                            var_di = (diff_di * diff_di).sum(axis=-1) / cnt_di
                            zdi = (diff_di / np.sqrt(var_di + 1e-8)[:, None]) * df_v
                            zdi2 = zdi * zdi
                            df_raw_kurt = (zdi2 * zdi2).sum(axis=-1) / cnt_di - 3.0
                            has_dfr = (~use_lag3) & (df_v.sum(axis=-1) >= 8.0)
                            inst_df_kurtosis_log = np.where(
                                use_lag3,
                                inst_df_kurtosis_log,
                                np.where(has_dfr, np.sign(df_raw_kurt) * np.log1p(np.abs(df_raw_kurt)), 0.0),
                            ).astype(np.float32)

                        if f_lag3.shape[1] >= 16 and bool(np.all(use_lag3 & np.all(pa3, axis=-1))):
                            pos90 = 0.90 * float(abs_f3.shape[1] - 1)
                            lo90, hi90 = int(math.floor(pos90)), int(math.ceil(pos90))
                            fr90 = pos90 - float(lo90)
                            pq90 = np.partition(abs_f3, sorted({lo90, hi90}), axis=-1)
                            q90_v = pq90[:, lo90] * (1.0 - fr90) + pq90[:, hi90] * fr90 if hi90 != lo90 else pq90[:, lo90]
                            ok_q = q90_v > 1e-5
                            inst_freq_edge_dwell_ratio = np.where(ok_q, (abs_f3 >= (0.70 * q90_v[:, None])).mean(axis=-1), 0.0).astype(np.float32)
                        else:
                            abs_f_all = np.abs(f_inst_np)
                            for b in range(bsz):
                                if bool(use_lag3[b]) and f_lag3.shape[1] >= 16 and int(pa3[b].sum()) >= 16:
                                    vals_b = abs_f3[b, pa3[b]]
                                elif bool(has_pairs[b]):
                                    vals_b = abs_f_all[b, pair_act[b]]
                                else:
                                    continue
                                if vals_b.size >= 16:
                                    pos90 = 0.90 * float(vals_b.size - 1)
                                    lo90, hi90 = int(math.floor(pos90)), int(math.ceil(pos90))
                                    fr90 = pos90 - float(lo90)
                                    pq90 = np.partition(vals_b, sorted({lo90, hi90}))
                                    q90_b = float(pq90[lo90] * (1.0 - fr90) + pq90[hi90] * fr90 if hi90 != lo90 else pq90[lo90])
                                    if q90_b > 1e-5:
                                        inst_freq_edge_dwell_ratio[b] = float((vals_b >= (0.70 * q90_b)).mean())
                    elif n_samp >= 4:
                        df_v = (pair_act[:, 1:] & pair_act[:, :-1]).astype(np.float32)
                        df_i = f_inst_np[:, 1:] - f_inst_np[:, :-1]
                        df_i = df_i - np.round(df_i)
                        cnt_di = np.maximum(df_v.sum(axis=-1), 1.0)
                        mu_di = (df_i * df_v).sum(axis=-1, keepdims=True) / cnt_di[:, None]
                        diff_di = (df_i - mu_di) * df_v
                        var_di = (diff_di * diff_di).sum(axis=-1) / cnt_di
                        zdi = (diff_di / np.sqrt(var_di + 1e-8)[:, None]) * df_v
                        zdi2 = zdi * zdi
                        df_raw_kurt = (zdi2 * zdi2).sum(axis=-1) / cnt_di - 3.0
                        has_dfr = df_v.sum(axis=-1) >= 8.0
                        inst_df_kurtosis_log = np.where(has_dfr, np.sign(df_raw_kurt) * np.log1p(np.abs(df_raw_kurt)), 0.0).astype(np.float32)
                        abs_f_all = np.abs(f_inst_np)
                        for b in range(bsz):
                            if bool(has_pairs[b]):
                                vals_b = abs_f_all[b, pair_act[b]]
                                if vals_b.size >= 16:
                                    pos90 = 0.90 * float(vals_b.size - 1)
                                    lo90, hi90 = int(math.floor(pos90)), int(math.ceil(pos90))
                                    fr90 = pos90 - float(lo90)
                                    pq90 = np.partition(vals_b, sorted({lo90, hi90}))
                                    q90_b = float(pq90[lo90] * (1.0 - fr90) + pq90[hi90] * fr90 if hi90 != lo90 else pq90[lo90])
                                    if q90_b > 1e-5:
                                        inst_freq_edge_dwell_ratio[b] = float((vals_b >= (0.70 * q90_b)).mean())
                else:
                    inst_freq_std = np.zeros((bsz,), dtype=np.float32)
                    inst_freq_abs_mean = np.zeros((bsz,), dtype=np.float32)
                    inst_freq_kurtosis_log = np.zeros((bsz,), dtype=np.float32)
                    inst_freq_bimodality = np.zeros((bsz,), dtype=np.float32)
                    inst_df_kurtosis_log = np.zeros((bsz,), dtype=np.float32)
                    inst_freq_edge_dwell_ratio = np.zeros((bsz,), dtype=np.float32)

                feats_np = np.stack(
                    (
                        papr_db_scaled,
                        crest_factor,
                        env_cv,
                        env_kurtosis_log,
                        env_skewness,
                        env_iqr_ratio,
                        cm_deviation,
                        inst_freq_std,
                        inst_freq_abs_mean,
                        inst_freq_kurtosis_log,
                        inst_freq_bimodality,
                        active_duty_frac,
                        inst_df_kurtosis_log,
                        inst_freq_edge_dwell_ratio,
                    ),
                    axis=-1,
                ).astype(np.float32, copy=False)
                feats = torch.from_numpy(np.ascontiguousarray(feats_np))
                feats = torch.where(is_null.unsqueeze(-1), torch.zeros_like(feats), feats)
                feats = torch.where(torch.isfinite(feats), feats, torch.zeros_like(feats))
                return feats

            pwr = u.real * u.real + u.imag * u.imag
            amp = torch.sqrt(pwr + 1e-12)
            mean_pwr = pwr.mean(dim=-1).clamp_min(1e-12)
            peak_pwr = pwr.max(dim=-1).values
            papr_db = 10.0 * torch.log10((peak_pwr / mean_pwr).clamp_min(1.0))
            papr_db_scaled = (papr_db / 20.0).clamp(0.0, 2.0)

            crest_factor = (amp.max(dim=-1).values / torch.sqrt(mean_pwr)).clamp(0.0, 20.0) / 10.0
            amp_mean = amp.mean(dim=-1).clamp_min(1e-6)
            amp_std = amp.std(dim=-1, unbiased=False)
            env_cv = (amp_std / amp_mean).clamp(0.0, 5.0)

            env_skew, env_kurt = _skew_and_kurtosis(amp)
            env_skewness = env_skew.clamp(-5.0, 5.0)
            env_kurtosis_log = torch.sign(env_kurt) * torch.log1p(env_kurt.abs())

            qs = _quantiles_lastdim(amp, (0.25, 0.50, 0.75))
            q25, q50, q75 = qs[:, 0], qs[:, 1], qs[:, 2]
            env_iqr_ratio = ((q75 - q25) / q50.clamp_min(0.05)).clamp(0.0, 10.0)

            p_m1 = pwr - 1.0
            cm_dev_raw = (p_m1 * p_m1).mean(dim=-1)
            cm_deviation = torch.log1p(cm_dev_raw.clamp(0.0, 100.0))

            active = amp > self.amp_mask_thresh
            active_duty_frac = active.to(torch.float32).mean(dim=-1)

            if n_samp >= 2:
                pair_active = active[:, 1:] & active[:, :-1]
                u64 = u.to(torch.complex128)
                d_u = u64[:, 1:] * torch.conj(u64[:, :-1])
                pa_f = pair_active.to(torch.float64)
                d_mean = (d_u * pa_f).sum(dim=-1, keepdim=True) / pa_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
                d_centered = d_u * torch.conj(d_mean)
                # Stabilize exact -pi branch cut on BPSK phase inversions so +-1e-8 noise never flips +pi/-pi
                dc_re = d_centered.real
                dc_im = torch.where(
                    (dc_re < 0.0) & (d_centered.imag.abs() < 1e-5 * dc_re.abs()),
                    torch.zeros_like(d_centered.imag),
                    d_centered.imag,
                )
                f_inst = (torch.atan2(dc_im, dc_re) / (2.0 * math.pi)).to(torch.float32)
                pa_f32 = pair_active.to(torch.float32)
                cnt = pa_f32.sum(dim=-1).clamp_min(1.0)
                inst_freq_abs_mean = (f_inst.abs() * pa_f32).sum(dim=-1) / cnt
                f_mu = (f_inst * pa_f32).sum(dim=-1, keepdim=True) / cnt.unsqueeze(-1)
                f_var = ((f_inst - f_mu).pow(2) * pa_f32).sum(dim=-1) / cnt
                inst_freq_std = torch.sqrt(f_var.clamp_min(0.0))
                f_skew, f_ex_kurt = _skew_and_kurtosis(f_inst, pair_active)
                inst_freq_kurtosis_log = torch.sign(f_ex_kurt) * torch.log1p(f_ex_kurt.abs())
                full_kurt = (f_ex_kurt + 3.0).clamp_min(1.0)
                inst_freq_bimodality = ((f_skew.pow(2) + 1.0) / full_kurt).clamp(0.0, 1.0)
                has_pairs = pa_f32.sum(dim=-1) >= 4.0
                inst_freq_std = torch.where(has_pairs, inst_freq_std, torch.zeros_like(inst_freq_std))
                inst_freq_abs_mean = torch.where(has_pairs, inst_freq_abs_mean, torch.zeros_like(inst_freq_abs_mean))
                inst_freq_kurtosis_log = torch.where(has_pairs, inst_freq_kurtosis_log, torch.zeros_like(inst_freq_kurtosis_log))
                inst_freq_bimodality = torch.where(has_pairs, inst_freq_bimodality, torch.zeros_like(inst_freq_bimodality))

                # MSK vs GFSK instantaneous-frequency transition features (strictly rate/U(1)/AGC/conj invariant!)
                use_lag3 = (inst_freq_abs_mean < 0.12) & (n_samp >= 10)
                if n_samp >= 10 and bool(use_lag3.any().item()):
                    pa3 = active[:, 3:] & active[:, :-3]
                    d_u3 = u[:, 3:] * torch.conj(u[:, :-3])
                    pa3_f = pa3.to(torch.float32)
                    d_mean3 = (d_u3 * pa3_f).sum(dim=-1, keepdim=True) / pa3_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
                    dc3 = d_u3 * torch.conj(d_mean3)
                    dc3_im = torch.where(
                        (dc3.real < 0.0) & (dc3.imag.abs() < 1e-5 * dc3.real.abs()),
                        torch.zeros_like(dc3.imag),
                        dc3.imag,
                    )
                    f_lag3 = torch.atan2(dc3_im, dc3.real) / (6.0 * math.pi)
                    df3 = f_lag3[:, 3:] - f_lag3[:, :-3]
                    df3 = df3 - torch.round(df3)
                    df3_valid = pa3[:, 3:] & pa3[:, :-3]
                    _, df3_ex_kurt = _skew_and_kurtosis(df3, df3_valid)
                    has_df3 = use_lag3 & (df3_valid.sum(dim=-1) >= 8.0)
                    inst_df_kurtosis_log = torch.where(
                        has_df3,
                        torch.sign(df3_ex_kurt) * torch.log1p(df3_ex_kurt.abs()),
                        torch.zeros_like(df3_ex_kurt),
                    )
                    if bool((~use_lag3).any().item()):
                        df_valid = pair_active[:, 1:] & pair_active[:, :-1]
                        df_inst = f_inst[:, 1:] - f_inst[:, :-1]
                        df_inst = df_inst - torch.round(df_inst)
                        _, df_ex_kurt_raw = _skew_and_kurtosis(df_inst, df_valid)
                        has_df_raw = (~use_lag3) & (df_valid.sum(dim=-1) >= 8.0)
                        raw_kurt_log = torch.where(
                            has_df_raw,
                            torch.sign(df_ex_kurt_raw) * torch.log1p(df_ex_kurt_raw.abs()),
                            torch.zeros_like(df_ex_kurt_raw),
                        )
                        inst_df_kurtosis_log = torch.where(use_lag3, inst_df_kurtosis_log, raw_kurt_log)
                elif n_samp >= 4:
                    df_valid = pair_active[:, 1:] & pair_active[:, :-1]
                    df_inst = f_inst[:, 1:] - f_inst[:, :-1]
                    df_inst = df_inst - torch.round(df_inst)
                    _, df_ex_kurt = _skew_and_kurtosis(df_inst, df_valid)
                    has_df = df_valid.sum(dim=-1) >= 8.0
                    inst_df_kurtosis_log = torch.where(
                        has_df,
                        torch.sign(df_ex_kurt) * torch.log1p(df_ex_kurt.abs()),
                        torch.zeros_like(df_ex_kurt),
                    )
                    pa3 = torch.zeros((bsz, 0), dtype=torch.bool, device=dev)
                    f_lag3 = torch.zeros((bsz, 0), dtype=torch.float32, device=dev)
                else:
                    inst_df_kurtosis_log = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                    pa3 = torch.zeros((bsz, 0), dtype=torch.bool, device=dev)
                    f_lag3 = torch.zeros((bsz, 0), dtype=torch.float32, device=dev)

                inst_freq_edge_dwell_ratio = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                abs_f_all = f_inst.abs()
                abs_f3_all = f_lag3.abs()
                # Fast vectorized path when lag-3 active across batch
                if f_lag3.shape[1] >= 16 and bool((use_lag3 & pa3.all(dim=-1)).all().item()):
                    q90_vec = _quantiles_lastdim(abs_f3_all, (0.90,))[:, 0]
                    ok_q = q90_vec > 1e-5
                    inst_freq_edge_dwell_ratio = torch.where(
                        ok_q,
                        (abs_f3_all >= (0.70 * q90_vec.unsqueeze(-1))).to(torch.float32).mean(dim=-1),
                        torch.zeros_like(q90_vec),
                    )
                else:
                    for b in range(bsz):
                        if bool(use_lag3[b].item()) and f_lag3.shape[1] >= 16 and bool((pa3[b].sum() >= 16).item()):
                            vals_b = abs_f3_all[b, pa3[b]]
                        elif bool(has_pairs[b].item()):
                            vals_b = abs_f_all[b, pair_active[b]]
                        else:
                            continue
                        if int(vals_b.numel()) >= 16:
                            q90_b = float(_quantiles_lastdim(vals_b.unsqueeze(0), (0.90,))[0, 0].item())
                            if q90_b > 1e-5:
                                inst_freq_edge_dwell_ratio[b] = float((vals_b >= (0.70 * q90_b)).to(torch.float32).mean().item())
            else:
                inst_freq_std = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                inst_freq_abs_mean = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                inst_freq_kurtosis_log = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                inst_freq_bimodality = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                inst_df_kurtosis_log = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                inst_freq_edge_dwell_ratio = torch.zeros((bsz,), dtype=torch.float32, device=dev)

            feats = torch.stack(
                (
                    papr_db_scaled,
                    crest_factor,
                    env_cv,
                    env_kurtosis_log,
                    env_skewness,
                    env_iqr_ratio,
                    cm_deviation,
                    inst_freq_std,
                    inst_freq_abs_mean,
                    inst_freq_kurtosis_log,
                    inst_freq_bimodality,
                    active_duty_frac,
                    inst_df_kurtosis_log,
                    inst_freq_edge_dwell_ratio,
                ),
                dim=-1,
            ).to(torch.float32)
            feats = torch.where(is_null.unsqueeze(-1), torch.zeros_like(feats), feats)
            feats = torch.where(torch.isfinite(feats), feats, torch.zeros_like(feats))
        return feats


# ---------------------------------------------------------------------------
# 5. Calibrated 2D CFAR Wideband Multi-Signal TF ROI Proposal (D_ROI = 58)
# ---------------------------------------------------------------------------

def _complex_ar2_whiten(u64: torch.Tensor, ridge: float = 1e-4) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit a 2-tap complex linear predictor via normal equations on `[B, N]` -> `(residual [B, N-2], pred_err_ratio [B])`."""
    bsz, n_samp = u64.shape
    dev = u64.device
    if n_samp < 8:
        return u64, torch.ones((bsz,), dtype=torch.float64, device=dev)

    y = u64[:, 2:]
    x0 = u64[:, 1:-1]
    x1 = u64[:, :-2]

    a00 = (x0.real.pow(2) + x0.imag.pow(2)).mean(dim=-1) + float(ridge)
    a11 = (x1.real.pow(2) + x1.imag.pow(2)).mean(dim=-1) + float(ridge)
    a01 = (x1 * torch.conj(x0)).mean(dim=-1)
    a10 = torch.conj(a01)
    b0 = (y * torch.conj(x0)).mean(dim=-1)
    b1 = (y * torch.conj(x1)).mean(dim=-1)

    det = (a00 * a11 - (a01.real.pow(2) + a01.imag.pow(2))).clamp_min(1e-12)
    w0 = (a11 * b0 - a01 * b1) / det
    w1 = (a00 * b1 - a10 * b0) / det

    e = y - w0.unsqueeze(-1) * x0 - w1.unsqueeze(-1) * x1
    y_pwr = (y.real.pow(2) + y.imag.pow(2)).mean(dim=-1).clamp_min(1e-18)
    e_pwr = (e.real.pow(2) + e.imag.pow(2)).mean(dim=-1)
    pred_err_ratio = (e_pwr / y_pwr).clamp(0.0, 2.0)
    return e, pred_err_ratio


def _dilate_or_erode_2d(mask: torch.Tensor, kt: int, kf: int, mode: str) -> torch.Tensor:
    """2D binary morphology on `[1, 1, T, F]` boolean mask with circular wrap along F."""
    pt = kt // 2
    pf = kf // 2
    x = mask.to(torch.float32)
    x_pad = F.pad(x, (pf, pf, 0, 0), mode="circular")
    x_pad = F.pad(x_pad, (0, 0, pt, pt), mode="replicate")
    if mode == "dilate":
        out = F.max_pool2d(x_pad, kernel_size=(kt, kf), stride=1) > 0.5
    elif mode == "erode":
        out = -F.max_pool2d(-x_pad, kernel_size=(kt, kf), stride=1) > 0.5
    else:
        raise ValueError(mode)
    return out


def _morph_close_tf_np(mask_np: np.ndarray, *, time_only: bool = False) -> np.ndarray:
    """Fast 2D binary morphological closing on `(T, F)` bool array with circular F wrap.

    Uses `(3, 1)` time-only closing when `time_only=True` (preserving dense multi-channel
    fine-frequency spacing like FT8 50 Hz channels), else `(3, 1)` then `(3, 3)`.
    """
    m = np.asarray(mask_np, dtype=bool)
    t_len, f_len = m.shape
    if t_len == 0 or f_len == 0 or not np.any(m):
        return m

    def _op_3x1(arr: np.ndarray, is_dilate: bool) -> np.ndarray:
        if t_len == 1:
            return arr
        up = np.empty_like(arr)
        up[0] = arr[0]
        up[1:] = arr[:-1]
        dn = np.empty_like(arr)
        dn[-1] = arr[-1]
        dn[:-1] = arr[1:]
        return (arr | up | dn) if is_dilate else (arr & up & dn)

    def _op_1x3_circ(arr: np.ndarray, is_dilate: bool) -> np.ndarray:
        if f_len == 1:
            return arr
        lt = np.roll(arr, 1, axis=1)
        rt = np.roll(arr, -1, axis=1)
        return (arr | lt | rt) if is_dilate else (arr & lt & rt)

    # Close (3, 1)
    c1 = _op_3x1(_op_3x1(m, True), False)
    if time_only:
        return c1
    # Close (3, 3) = separable 3x1 + 1x3 dilate, then 3x1 + 1x3 erode
    d2 = _op_1x3_circ(_op_3x1(c1, True), True)
    e2 = _op_1x3_circ(_op_3x1(d2, False), False)
    return e2


def _connected_components_2d_numpy(
    mask_np: np.ndarray,
    *,
    min_cells: int = 1,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Zero-scipy vectorized scanline RLE + Union-Find 8-connected components on `(T, F)` with circular F wrap."""
    t_len, f_len = mask_np.shape
    if t_len == 0 or f_len == 0 or not np.any(mask_np):
        return []
    m = np.asarray(mask_np, dtype=bool)
    padded = np.zeros((t_len, f_len + 2), dtype=np.int8)
    padded[:, 1:-1] = m
    diffs = padded[:, 1:] - padded[:, :-1]
    st_r, st_c = np.nonzero(diffs == 1)
    _, en_c = np.nonzero(diffs == -1)
    en_c = en_c - 1
    n_runs = int(st_r.shape[0])
    if n_runs == 0:
        return []

    parent = list(range(n_runs))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    row_bounds = np.searchsorted(st_r, np.arange(t_len + 1))
    st_c_list = st_c.tolist()
    en_c_list = en_c.tolist()

    for y in range(t_len):
        r0, r1 = int(row_bounds[y]), int(row_bounds[y + 1])
        if r1 - r0 >= 2 and st_c_list[r0] == 0 and en_c_list[r1 - 1] == f_len - 1:
            _union(r0, r1 - 1)
        if y == 0:
            continue
        p0, p1 = int(row_bounds[y - 1]), int(row_bounds[y])
        if p0 == p1 or r0 == r1:
            continue

        if st_c_list[p0] == 0 and en_c_list[r1 - 1] == f_len - 1:
            _union(p0, r1 - 1)
        if en_c_list[p1 - 1] == f_len - 1 and st_c_list[r0] == 0:
            _union(p1 - 1, r0)

        i, j = p0, r0
        while i < p1 and j < r1:
            a0, a1 = st_c_list[i], en_c_list[i]
            b0, b1 = st_c_list[j], en_c_list[j]
            if a0 <= b1 + 1 and b0 <= a1 + 1:
                _union(i, j)
            if a1 < b1:
                i += 1
            else:
                j += 1

    roots = [_find(k) for k in range(n_runs)]
    if len(set(roots)) == 1:
        ys, xs = np.nonzero(m)
        if int(ys.size) < min_cells:
            return []
        return [(ys.astype(np.int64, copy=False), xs.astype(np.int64, copy=False))]
    st_r_list = st_r.tolist()
    lbl_grid = np.full((t_len, f_len), -1, dtype=np.int32)
    for rid, root in enumerate(roots):
        lbl_grid[st_r_list[rid], st_c_list[rid] : en_c_list[rid] + 1] = root

    if min_cells > 1:
        valid_lbls = (lbl_grid >= 0)
        counts = np.bincount(lbl_grid[valid_lbls])
        keep_lbls = np.flatnonzero(counts >= min_cells)
        if keep_lbls.size == 0:
            return []
        if keep_lbls.size == 1:
            ys, xs = np.nonzero(lbl_grid == int(keep_lbls[0]))
            return [(ys.astype(np.int64, copy=False), xs.astype(np.int64, copy=False))]
        lut = np.zeros(counts.shape[0] + 1, dtype=bool)
        lut[keep_lbls + 1] = True
        ys, xs = np.nonzero(lut[lbl_grid + 1])
    else:
        ys, xs = np.nonzero(m)

    lbls = lbl_grid[ys, xs]
    order = np.argsort(lbls, kind="mergesort")
    ys_s = ys[order].astype(np.int64, copy=False)
    xs_s = xs[order].astype(np.int64, copy=False)
    lbls_s = lbls[order]
    splits = np.nonzero(lbls_s[1:] != lbls_s[:-1])[0] + 1
    if splits.size == 0:
        return [(ys_s, xs_s)]
    return list(zip(np.split(ys_s, splits), np.split(xs_s, splits)))


def _connected_components_2d(
    mask_np: np.ndarray,
    *,
    min_cells: int = 1,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fast 8-connected components on 2D bool array `(T, F)` (circular in frequency F).

    Uses `scipy.ndimage.label` when available (with fast periodic column-seam union-find),
    otherwise uses the pure-NumPy vectorized RLE + Union-Find path (`_connected_components_2d_numpy`).
    """
    m = np.asarray(mask_np, dtype=bool)
    if m.size == 0 or not np.any(m):
        return []
    try:
        from scipy.ndimage import label as _scipy_label  # type: ignore[import-untyped]

        labeled, n_cc = _scipy_label(m, structure=np.ones((3, 3), dtype=np.int32))
        if n_cc == 0:
            return []
        if n_cc > 1 and np.any(m[:, 0]) and np.any(m[:, -1]):
            t_len = m.shape[0]
            c0 = labeled[:, 0]
            c1 = labeled[:, -1]
            parent = list(range(n_cc + 1))

            def _find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def _union(a: int, b: int) -> None:
                if a > 0 and b > 0:
                    ra, rb = _find(a), _find(b)
                    if ra != rb:
                        if ra < rb:
                            parent[rb] = ra
                        else:
                            parent[ra] = rb

            for y in range(t_len):
                a = int(c0[y])
                if a > 0:
                    _union(a, int(c1[y]))
                    if y > 0:
                        _union(a, int(c1[y - 1]))
                    if y + 1 < t_len:
                        _union(a, int(c1[y + 1]))
                b = int(c1[y])
                if b > 0:
                    if y > 0:
                        _union(b, int(c0[y - 1]))
                    if y + 1 < t_len:
                        _union(b, int(c0[y + 1]))

            remap = np.array([_find(i) for i in range(n_cc + 1)], dtype=np.int32)
            labeled = remap[labeled]
            if np.unique(remap[1:]).size == 1:
                ys, xs = np.nonzero(m)
                if int(ys.size) < min_cells:
                    return []
                return [(ys.astype(np.int64, copy=False), xs.astype(np.int64, copy=False))]

        if n_cc == 1:
            ys, xs = np.nonzero(labeled)
            if int(ys.size) < min_cells:
                return []
            return [(ys.astype(np.int64, copy=False), xs.astype(np.int64, copy=False))]

        if min_cells > 1:
            counts = np.bincount(labeled.ravel())
            keep_lbls = np.flatnonzero(counts[1:] >= min_cells) + 1
            if keep_lbls.size == 0:
                return []
            if keep_lbls.size == 1:
                ys, xs = np.nonzero(labeled == int(keep_lbls[0]))
                return [(ys.astype(np.int64, copy=False), xs.astype(np.int64, copy=False))]
            lut = np.zeros(counts.shape[0], dtype=bool)
            lut[keep_lbls] = True
            ys, xs = np.nonzero(lut[labeled])
        else:
            ys, xs = np.nonzero(labeled)

        lbls = labeled[ys, xs]
        order = np.argsort(lbls, kind="mergesort")
        ys_s = ys[order].astype(np.int64, copy=False)
        xs_s = xs[order].astype(np.int64, copy=False)
        lbls_s = lbls[order]
        splits = np.nonzero(lbls_s[1:] != lbls_s[:-1])[0] + 1
        if splits.size == 0:
            return [(ys_s, xs_s)]
        return list(zip(np.split(ys_s, splits), np.split(xs_s, splits)))
    except ImportError:
        return _connected_components_2d_numpy(m, min_cells=min_cells)


# Calibrated 3x5 Bartlett-smoothed STFT AWGN quantile floor multipliers (gamma_25, gamma_50)
_CFAR_GAMMA_TABLE: dict[tuple[str, int, int], tuple[float, float]] = {
    ("hann", 128, 32): (0.6240, 0.8962),
    ("hann", 64, 16): (0.6241, 0.8964),
    ("hann", 512, 128): (0.6217, 0.8948),
    ("blackman_harris", 64, 16): (0.6200, 0.8947),
    ("blackman_harris", 128, 32): (0.6198, 0.8963),
    ("blackman_harris", 512, 128): (0.6172, 0.8930),
    ("kaiser", 64, 16): (0.6211, 0.8957),
    ("kaiser", 128, 32): (0.6200, 0.8950),
    ("kaiser", 512, 128): (0.6170, 0.8926),
}


def _get_cfar_gammas(window: str, win_len: int, hop_len: int) -> tuple[float, float]:
    w_key = str(window).lower()
    if (w_key, int(win_len), int(hop_len)) in _CFAR_GAMMA_TABLE:
        return _CFAR_GAMMA_TABLE[(w_key, int(win_len), int(hop_len))]
    if w_key == "blackman_harris":
        return (0.6190, 0.8945)
    if w_key == "kaiser":
        return (0.6195, 0.8945)
    return (0.6240, 0.8962)


_TF_FREQ_TBL_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_ISOLATE_GRID_CACHE: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}


class WidebandTFROIProposalOp(nn.Module):
    """Calibrated multi-res 2D CFAR wideband TF ROI proposal + Crop-IFFT sub-operator extraction."""

    def __init__(
        self,
        hw_op: UniversalHWTimeFreqOp | None = None,
        caf_op: CyclostationaryCAFDetector | None = None,
        cum_op: NormalizedCumulantOp | None = None,
        inst_op: InstantaneousStatsOp | None = None,
        *,
        cfar_thresh_linear: float = 3.60,
        peak_prominence_linear: float = 5.00,
        min_area_frac: float = 0.0008,
        min_area_cells: int = 20,
        min_rel_power: float = 2e-4,
        pyramid_window: str = "kaiser",
        t_min_frames: int = 18,
    ) -> None:
        super().__init__()
        self.hw_op = hw_op if hw_op is not None else UniversalHWTimeFreqOp()
        self.caf_op = caf_op if caf_op is not None else CyclostationaryCAFDetector()
        self.cum_op = cum_op if cum_op is not None else NormalizedCumulantOp()
        self.inst_op = inst_op if inst_op is not None else InstantaneousStatsOp()

        self.cfar_thresh_linear = float(cfar_thresh_linear)
        self.peak_prominence_linear = float(peak_prominence_linear)
        self.min_area_frac = float(min_area_frac)
        self.min_area_cells = int(min_area_cells)
        self.min_rel_power = float(min_rel_power)
        self.pyramid_window = str(pyramid_window)
        self.t_min_frames = int(t_min_frames)

        # 2D separable Bartlett kernel (3x5 -> 15 cells)
        kt = torch.tensor([0.5, 1.0, 0.5], dtype=torch.float32)
        kf = torch.tensor([0.25, 0.75, 1.0, 0.75, 0.25], dtype=torch.float32)
        k2 = torch.outer(kt, kf)
        k2 = k2 / k2.sum()
        self.register_buffer("smooth_kernel", k2.view(1, 1, 3, 5))

    def _isolate_roi_waveform_ref(
        self,
        u_b: torch.Tensor,
        *,
        fc_norm: float,
        bw_norm: float,
        t_start_norm: float,
        t_end_norm: float,
    ) -> tuple[torch.Tensor, int]:
        """Unvectorized full-N reference ROI isolator (kept for exact numerical equivalence testing)."""
        n_samp = int(u_b.shape[0])
        dev = u_b.device
        i0 = max(0, min(n_samp - 1, int(math.floor(t_start_norm * n_samp))))
        i1 = max(i0 + 1, min(n_samp, int(math.ceil(t_end_norm * n_samp))))
        seg = u_b[i0:i1].to(torch.complex128)
        m_len = int(seg.shape[0])
        if m_len < 32:
            seg = F.pad(seg, (0, 32 - m_len))
            m_len = 32

        n_idx = torch.arange(m_len, dtype=torch.float64, device=dev)
        ang = (-2.0 * math.pi * float(fc_norm)) * n_idx
        seg_bb = seg * torch.complex(torch.cos(ang), torch.sin(ang))

        bw_eff = max(0.03, min(0.95, float(bw_norm) * 1.25 + 0.02))
        freqs = torch.fft.fftfreq(m_len, d=1.0, device=dev).to(torch.float64)
        f_abs = freqs.abs()
        pass_end = 0.5 * bw_eff
        trans_end = min(0.5, pass_end * 1.35 + 0.015)
        if trans_end > pass_end:
            ratio = ((f_abs - pass_end) / (trans_end - pass_end)).clamp(0.0, 1.0)
            lpf = 0.5 * (1.0 + torch.cos(math.pi * ratio))
            lpf = torch.where(f_abs <= pass_end, torch.ones_like(lpf), lpf)
            lpf = torch.where(f_abs >= trans_end, torch.zeros_like(lpf), lpf)
        else:
            lpf = (f_abs <= pass_end).to(torch.float64)

        seg_filt = torch.fft.ifft(torch.fft.fft(seg_bb) * lpf)

        orig_len = i1 - i0
        if bw_eff < 0.25 and m_len >= 256:
            max_d = max(1, min(8, int(math.floor(0.45 / max(0.03, float(trans_end))))))
            decim = 1
            for d_cand in (8, 4, 2):
                if d_cand <= max_d and (m_len // d_cand) >= 64 and (m_len % d_cand) == 0:
                    decim = d_cand
                    break
            if decim > 1:
                seg_filt = seg_filt[::decim]

        if seg_filt.shape[0] < 32:
            seg_filt = F.pad(seg_filt, (0, 32 - seg_filt.shape[0]))
        return seg_filt, orig_len

    def _isolate_roi_waveform(
        self,
        u_b: torch.Tensor,
        *,
        fc_norm: float,
        bw_norm: float,
        t_start_norm: float,
        t_end_norm: float,
        u_full_fft: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        """Exact fractional-bin Crop-IFFT ROI isolator (reuses `u_full_fft` when full-time)."""
        n_samp = int(u_b.shape[0])
        dev = u_b.device
        i0 = max(0, min(n_samp - 1, int(math.floor(t_start_norm * n_samp))))
        i1 = max(i0 + 1, min(n_samp, int(math.ceil(t_end_norm * n_samp))))
        orig_len = i1 - i0

        if i0 == 0 and i1 == n_samp and u_full_fft is not None and n_samp >= 32:
            spec_seg = u_full_fft
            m_len = n_samp
        else:
            seg = u_b[i0:i1].to(torch.complex128)
            m_len = int(seg.shape[0])
            if m_len < 32:
                seg = F.pad(seg, (0, 32 - m_len))
                m_len = 32
            spec_seg = torch.fft.fft(seg)

        # Nearest DFT bin k0 and residual fractional bin offset delta_f
        k0_signed = int(round(float(fc_norm) * float(m_len)))
        delta_f = float(fc_norm) - (float(k0_signed) / float(m_len))
        k0 = k0_signed % m_len

        bw_eff = max(0.03, min(0.95, float(bw_norm) * 1.25 + 0.02))
        pass_end = 0.5 * bw_eff
        trans_end = min(0.5, pass_end * 1.35 + 0.015)

        decim = 1
        if bw_eff < 0.25 and m_len >= 256:
            max_d = max(1, min(8, int(math.floor(0.45 / max(0.03, float(trans_end))))))
            for d_cand in (8, 4, 2):
                if d_cand <= max_d and (m_len // d_cand) >= 64 and (m_len % d_cand) == 0:
                    decim = d_cand
                    break

        m_decim = m_len // decim
        ikey = (m_len, m_decim, str(dev))
        ig_cached = _ISOLATE_GRID_CACHE.get(ikey)
        if ig_cached is None:
            cf_full = torch.fft.fftfreq(m_len, d=1.0, device=dev).to(torch.float64)
            np_vec = torch.arange(m_decim, dtype=torch.float64, device=dev)
            ig_cached = (cf_full, np_vec)
            _ISOLATE_GRID_CACHE[ikey] = ig_cached
        cf_full, np_vec = ig_cached

        if decim > 1:
            # Circularly crop M_decim passband bins centered at k0 (exact decimation without full-N IFFT!)
            offsets = torch.arange(m_decim, dtype=torch.long, device=dev)
            offsets = torch.where(offsets <= (m_decim - 1) // 2, offsets, offsets - m_decim)
            idx_bins = (k0 + offsets) % m_len
            crop_spec = spec_seg[idx_bins]
            crop_freqs = offsets.to(torch.float64) / float(m_len)
        else:
            # Full bandwidth ROI: circularly roll to k0 -> baseband
            crop_spec = spec_seg if k0 == 0 else torch.roll(spec_seg, shifts=-k0, dims=0)
            crop_freqs = cf_full

        # Evaluate raised-cosine LPF ONLY on transition-band bins (avoids 8192 double cos calls when pass/stop!)
        f_abs = (crop_freqs - delta_f).abs()
        if trans_end > pass_end:
            lpf = torch.zeros_like(f_abs)
            lpf[f_abs <= pass_end] = 1.0
            trans_m = (f_abs > pass_end) & (f_abs < trans_end)
            if bool(trans_m.any().item()):
                ratio_t = (f_abs[trans_m] - pass_end) / (trans_end - pass_end)
                lpf[trans_m] = 0.5 * (1.0 + torch.cos(math.pi * ratio_t))
        else:
            lpf = (f_abs <= pass_end).to(torch.float64)

        seg_decim = torch.fft.ifft(crop_spec * lpf) / float(decim)
        if abs(delta_f) > 0.0:
            ang = (-2.0 * math.pi * delta_f * float(decim)) * np_vec
            seg_decim = seg_decim * torch.complex(torch.cos(ang), torch.sin(ang))

        if seg_decim.shape[0] < 32:
            seg_decim = F.pad(seg_decim, (0, 32 - seg_decim.shape[0]))
        return seg_decim, orig_len

    def _compute_cfar_plane(
        self,
        u64: torch.Tensor,
        *,
        win_len: int,
        hop_len: int,
        window: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute smoothed STFT, calibrated 2D-safe noise floor, CFAR ratio, and active mask."""
        bsz = int(u64.shape[0])
        dev = u64.device
        _, pwr64, _ = _stft_power(u64, win_len=win_len, hop_len=hop_len, window=window, kaiser_beta=9.0)
        pwr = pwr64.to(torch.float32)
        t_len = int(pwr.shape[1])
        f_len = int(pwr.shape[2])

        p_4d = pwr.unsqueeze(1)
        p_pad = F.pad(p_4d, (2, 2, 0, 0), mode="circular")
        p_pad = F.pad(p_pad, (0, 0, 1, 1), mode="replicate")
        p_smooth = F.conv2d(p_pad, self.smooth_kernel.to(device=dev, dtype=torch.float32)).squeeze(1)

        gamma_25, gamma_50 = _get_cfar_gammas(window, win_len, hop_len)
        if dev.type == "cpu" and not p_smooth.requires_grad:
            p_sm_np = p_smooth.detach().numpy()
            flat_sm = p_sm_np.reshape(bsz, -1)
            n_sm = int(flat_sm.shape[-1])
            specs_g = []
            kth_g = []
            for qp in (0.25, 0.50):
                pos = qp * float(n_sm - 1)
                lo, hi = int(math.floor(pos)), int(math.ceil(pos))
                specs_g.append((lo, hi, pos - float(lo)))
                kth_g.append(lo)
                if hi != lo:
                    kth_g.append(hi)
            part_g = np.partition(flat_sm, sorted(set(kth_g)), axis=-1)
            q25_g = torch.from_numpy((part_g[:, specs_g[0][0]] * (1.0 - specs_g[0][2]) + part_g[:, specs_g[0][1]] * specs_g[0][2] if specs_g[0][1] != specs_g[0][0] else part_g[:, specs_g[0][0]]).astype(np.float32) / float(gamma_25))
            q50_g = torch.from_numpy((part_g[:, specs_g[1][0]] * (1.0 - specs_g[1][2]) + part_g[:, specs_g[1][1]] * specs_g[1][2] if specs_g[1][1] != specs_g[1][0] else part_g[:, specs_g[1][0]]).astype(np.float32) / float(gamma_50))
            floor_global = torch.minimum(q50_g, q25_g).clamp_min(1e-12)
        else:
            qs = _quantiles_lastdim(p_smooth.reshape(bsz, -1), (0.25, 0.50))
            q25_g = qs[:, 0] / gamma_25
            q50_g = qs[:, 1] / gamma_50
            floor_global = torch.minimum(q50_g, q25_g).clamp_min(1e-12)  # [B]

        # Wide spectral-neighborhood q25 floor (4 wide bands >= max(16, F//4), zero-copy when F % 4 == 0)
        band_w = max(16, f_len // 4)
        if t_len >= self.t_min_frames and f_len >= 32 and (t_len * band_w) >= 1024:
            if f_len % 4 == 0 and f_len >= 64:
                n_bands = 4
                if dev.type == "cpu" and not p_smooth.requires_grad:
                    sub_np = np.ascontiguousarray(p_sm_np.reshape(bsz, t_len, 4, f_len // 4).transpose(0, 2, 1, 3)).reshape(bsz, 4, t_len * (f_len // 4))
                    n_sub = int(sub_np.shape[-1])
                    pos_b = 0.25 * float(n_sub - 1)
                    lo_b, hi_b = int(math.floor(pos_b)), int(math.ceil(pos_b))
                    fr_b = pos_b - float(lo_b)
                    part_b = np.partition(sub_np, sorted({lo_b, hi_b}), axis=-1)
                    bf_np = (part_b[:, :, lo_b] * (1.0 - fr_b) + part_b[:, :, hi_b] * fr_b if hi_b != lo_b else part_b[:, :, lo_b]) / float(gamma_25)
                    band_floors = torch.from_numpy(bf_np.astype(np.float32, copy=False))
                else:
                    sub_planes = p_smooth.reshape(bsz, t_len, 4, f_len // 4).permute(0, 2, 1, 3).reshape(bsz, 4, t_len * (f_len // 4))
                    band_floors = _quantiles_lastdim(sub_planes, (0.25,))[:, :, 0] / gamma_25  # [B, 4]
                floor_band_f = band_floors.unsqueeze(-1).expand(bsz, 4, f_len // 4).reshape(bsz, f_len)
            else:
                n_bands = 4
                centers = torch.linspace(0, f_len - 1, steps=n_bands, device=dev).long()
                half_w = band_w // 2
                offsets = torch.arange(-half_w, band_w - half_w, dtype=torch.long, device=dev)
                cols_all = (centers.unsqueeze(1) + offsets.unsqueeze(0)) % f_len
                sub_planes = p_smooth[:, :, cols_all].permute(0, 2, 1, 3).reshape(bsz, n_bands, t_len * band_w)
                band_floors = _quantiles_lastdim(sub_planes, (0.25,))[:, :, 0] / gamma_25
                f_idx = torch.arange(f_len, dtype=torch.long, device=dev).unsqueeze(1)
                c_exp = centers.unsqueeze(0)
                dist = torch.minimum((f_idx - c_exp).abs(), f_len - (f_idx - c_exp).abs())
                nearest_b = dist.argmin(dim=1)
                floor_band_f = band_floors[:, nearest_b]
            noise_floor = torch.minimum(floor_global.unsqueeze(1), floor_band_f).clamp_min(1e-12)  # [B, F]
            cfar_ratio = p_smooth / noise_floor.unsqueeze(1)
        else:
            cfar_ratio = p_smooth / floor_global.view(bsz, 1, 1)

        active_mask = cfar_ratio >= self.cfar_thresh_linear
        return pwr64, p_smooth, cfar_ratio, active_mask

    def _has_any_cfar_roi(
        self,
        u64: torch.Tensor,
        *,
        n_fft: int,
        hop: int,
        window: str = "hann",
    ) -> torch.Tensor:
        """Fast boolean check whether each sample in `[B, N]` has >= 1 valid 2D CFAR TF component."""
        bsz = int(u64.shape[0])
        dev = u64.device
        _, _, ratio, active = self._compute_cfar_plane(u64, win_len=n_fft, hop_len=hop, window=window)
        t_len = int(active.shape[1])
        f_len = int(active.shape[2])
        min_cells = max(self.min_area_cells, int(math.ceil(self.min_area_frac * float(t_len * f_len))))
        min_cells = min(min_cells, max(4, (t_len * f_len) // 4))

        out = torch.zeros((bsz,), dtype=torch.bool, device=dev)
        active_np = active.detach().cpu().numpy()
        ratio_all_np = ratio.detach().cpu().numpy()
        for b in range(bsz):
            m_cl = _morph_close_tf_np(active_np[b])
            comps = _connected_components_2d(m_cl, min_cells=min_cells)
            ratio_np = ratio_all_np[b]
            for ct, cf in comps:
                if int(ct.size) < min_cells:
                    continue
                if float(ratio_np[ct, cf].max()) < self.peak_prominence_linear:
                    continue
                t_span = int(ct.max() - ct.min() + 1)
                if t_span >= 2:
                    out[b] = True
                    break
        return out

    def _detect_colored_gaussian_noise(
        self,
        u64: torch.Tensor,
        is_null: torch.Tensor,
        *,
        n_fft: int,
        hop: int,
        precomputed_global: Mapping[str, torch.Tensor] | None = None,
        pwr_u_short: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Detect pure AR(1)/AR(2) colored complex Gaussian noise with cheap structured short-circuit."""
        bsz, n_samp = u64.shape
        dev = u64.device
        if n_samp < 64:
            return torch.zeros((bsz,), dtype=torch.bool, device=dev)

        # Stage 1: Cheap non-Gaussian / structured predicates FIRST (before _complex_ar2_whiten or e_sub ops!)
        if precomputed_global is not None:
            hw_u = precomputed_global["hw_tf_feats"]
            caf_u = precomputed_global["caf_feats"]
            inst_u = precomputed_global["inst_feats"]
            env_cv = inst_u[:, INST_FEATURE_NAMES.index("env_cv")]
            cm_dev = inst_u[:, INST_FEATURE_NAMES.index("cm_deviation")]
            chirp_lin = hw_u[:, HW_TF_FEATURE_NAMES.index("chirp_linearity")]
            pulse_crest = hw_u[:, HW_TF_FEATURE_NAMES.index("pulse_crest_ratio")]
            cp_prom_u = caf_u[:, CAF_FEATURE_NAMES.index("cp_peak_prominence")]
            caf_prom_u = caf_u[:, CAF_FEATURE_NAMES.index("caf_alpha_prominence")]
            cand_mask = (
                (~is_null)
                & (env_cv > 0.38)
                & (cm_dev > 0.25)
                & (chirp_lin < 0.45)
                & (pulse_crest < 0.45)
                & (cp_prom_u < 3.8)
                & (caf_prom_u < 4.2)
            )
        else:
            # Standalone roi_op path: compute cheap scalar predicates directly without lift_dtft!
            u32 = u64.to(torch.complex64)
            if dev.type == "cpu" and not u32.requires_grad:
                u32_np = u32.detach().numpy()
                pwr_np = u32_np.real * u32_np.real + u32_np.imag * u32_np.imag
                amp_np = np.sqrt(pwr_np + np.float32(1e-12))
                inv_ns = 1.0 / float(max(1, n_samp))
                amp_mu = amp_np.sum(axis=-1) * inv_ns
                amp_diff = amp_np - amp_mu[:, None]
                amp_std = np.sqrt(np.maximum((amp_diff * amp_diff).sum(axis=-1) * inv_ns, 0.0))
                env_cv_np = np.clip(amp_std / np.maximum(amp_mu, 1e-6), 0.0, 5.0)
                pm1 = pwr_np - 1.0
                cm_dev_np = np.log1p(np.clip((pm1 * pm1).sum(axis=-1) * inv_ns, 0.0, 100.0))
                cand_mask = (~is_null) & torch.from_numpy((env_cv_np > 0.38) & (cm_dev_np > 0.25))
            else:
                pwr = u32.real * u32.real + u32.imag * u32.imag
                amp = torch.sqrt(pwr + 1e-12)
                env_cv = (amp.std(dim=-1, unbiased=False) / amp.mean(dim=-1).clamp_min(1e-6)).clamp(0.0, 5.0)
                p_m1 = pwr - 1.0
                cm_dev = torch.log1p((p_m1 * p_m1).mean(dim=-1).clamp(0.0, 100.0))
                cand_mask = (~is_null) & (env_cv > 0.38) & (cm_dev > 0.25)
            if pwr_u_short is not None:
                frame_e = pwr_u_short.sum(dim=-1)
                fe_mean = frame_e.mean(dim=-1).clamp_min(1e-18)
                pulse_crest = (torch.log1p((frame_e.max(dim=-1).values / fe_mean).clamp(0.0, 100.0)) / math.log(101.0)).to(torch.float32)
                cand_mask = cand_mask & (pulse_crest < 0.45)
            if bool(cand_mask.any().item()):
                # Fast single-FFT CP prominence check on surviving candidates (short-circuits OFDM immediately!)
                c_idx = torch.nonzero(cand_mask, as_tuple=False).squeeze(-1)
                u_c = u32[c_idx]
                n_fft_ac = 1 << (2 * n_samp - 1).bit_length()
                U_c = torch.fft.fft(u_c, n=n_fft_ac, dim=-1)
                r_full = torch.fft.ifft(U_c * torch.conj(U_c), dim=-1)[:, :n_samp]
                r0 = r_full[:, 0:1].real.clamp_min(1e-18)
                tau_hi = max(4, min(2048, n_samp // 4))
                tau_lo = min(16, max(2, tau_hi // 2))
                if tau_hi <= tau_lo:
                    tau_lo = max(1, tau_hi - 2)
                mag_slice = _complex_abs(r_full[:, tau_lo : tau_hi + 1] / r0)
                if dev.type == "cpu" and not mag_slice.requires_grad:
                    ms_np = mag_slice.detach().numpy()
                    pos_ms = 0.5 * float(ms_np.shape[-1] - 1)
                    lo_ms, hi_ms = int(math.floor(pos_ms)), int(math.ceil(pos_ms))
                    part_ms = np.partition(ms_np, sorted({lo_ms, hi_ms}), axis=-1)
                    med_f_np = np.maximum(0.5 * (part_ms[:, lo_ms] + part_ms[:, hi_ms]) if hi_ms != lo_ms else part_ms[:, lo_ms], 0.02)
                    cp_prom_c = torch.from_numpy(np.clip(ms_np.max(axis=-1) / med_f_np, 0.0, 25.0).astype(np.float32))
                else:
                    med_f = _quantiles_lastdim(mag_slice, (0.5,))[:, 0].clamp_min(0.02)
                    cp_prom_c = (mag_slice.max(dim=-1).values / med_f).clamp(0.0, 25.0)
                cand_mask[c_idx] = cp_prom_c < 3.8
            chirp_lin = None
            pulse_crest = None

        if not bool(cand_mask.any().item()):
            return torch.zeros((bsz,), dtype=torch.bool, device=dev)

        # Stage 2: 2-tap AR whitening ONLY on surviving candidates
        surv_idx = torch.nonzero(cand_mask, as_tuple=False).squeeze(-1)
        e_sub_raw, pred_err_ratio = _complex_ar2_whiten(u64[surv_idx])
        keep_ar = pred_err_ratio >= 0.04
        if not bool(keep_ar.any().item()):
            return torch.zeros((bsz,), dtype=torch.bool, device=dev)

        surv_idx = surv_idx[keep_ar]
        e_norm, _, e_null = _rms_and_unit_norm(e_sub_raw[keep_ar], zero_mean=True, out_dtype=torch.complex128)
        keep_nonnull = ~e_null
        if not bool(keep_nonnull.any().item()):
            return torch.zeros((bsz,), dtype=torch.bool, device=dev)

        cand_idx = surv_idx[keep_nonnull]
        e_sub = e_norm[keep_nonnull]
        u_sub = u64[cand_idx]

        # Fast whitened spectral flatness directly via _stft_power (avoids hw_op / lift_dtft!)
        l_win = min(256, 1 << max(5, int(math.floor(math.log2(max(32, int(e_sub.shape[1])))))))
        l_win = max(32, l_win)
        _, p_e_long, _ = _stft_power(e_sub, win_len=l_win, hop_len=max(8, l_win // 4), complex_dtype=torch.complex64)
        psd_e = p_e_long.mean(dim=1)
        flatness_e = (torch.exp(torch.log(psd_e.clamp_min(1e-18)).mean(dim=-1)) / psd_e.mean(dim=-1).clamp_min(1e-18)).clamp(0.0, 1.0).to(torch.float32)
        flat_thresh = min(0.980, max(0.76, 1.0 - 120.0 / float(max(64, n_samp))))
        keep_flat = flatness_e > flat_thresh
        if not bool(keep_flat.any().item()):
            return torch.zeros((bsz,), dtype=torch.bool, device=dev)

        cand_idx = cand_idx[keep_flat]
        e_sub = e_sub[keep_flat]
        u_sub = u_sub[keep_flat]

        # If standalone path didn't check chirp_linearity yet, check full hw_op on remaining noise candidates
        if precomputed_global is None:
            hw_u = self.hw_op(u_sub)
            chirp_u = hw_u[:, HW_TF_FEATURE_NAMES.index("chirp_linearity")]
            pulse_u = hw_u[:, HW_TF_FEATURE_NAMES.index("pulse_crest_ratio")]
            keep_hw = (chirp_u < 0.45) & (pulse_u < 0.45)
            if not bool(keep_hw.any().item()):
                return torch.zeros((bsz,), dtype=torch.bool, device=dev)
            cand_idx = cand_idx[keep_hw]
            e_sub = e_sub[keep_hw]

        has_roi_e = self._has_any_cfar_roi(e_sub, n_fft=n_fft, hop=hop, window="hann")
        caf_e = self.caf_op(e_sub)
        cp_prom_e = caf_e[:, CAF_FEATURE_NAMES.index("cp_peak_prominence")]
        caf_prom_e = caf_e[:, CAF_FEATURE_NAMES.index("caf_alpha_prominence")]
        cum_e = self.cum_op(e_sub)
        c20_e = cum_e[:, CUM_FEATURE_NAMES.index("log_c20_mag")]
        c40_e = cum_e[:, CUM_FEATURE_NAMES.index("log_c40_mag")]
        c42_e = cum_e[:, CUM_FEATURE_NAMES.index("c42_signed_log")].abs()
        c63_e = cum_e[:, CUM_FEATURE_NAMES.index("c63_circ_signed_log")].abs()
        cum_norm_e = torch.sqrt(c20_e * c20_e + c40_e * c40_e + c42_e * c42_e + (0.55 * c63_e).pow(2) + 1e-12)
        cum_thresh = max(0.24, 14.0 / math.sqrt(float(max(64, n_samp))))

        colored_sub = (
            (~has_roi_e)
            & (cp_prom_e < 3.8)
            & (caf_prom_e < 4.2)
            & (cum_norm_e < cum_thresh)
        )
        is_colored = torch.zeros((bsz,), dtype=torch.bool, device=dev)
        is_colored[cand_idx] = colored_sub
        return is_colored

    @staticmethod
    def _box_geometry_metrics(a: Mapping[str, float], b: Mapping[str, float]) -> tuple[float, float, float, float, float]:
        """Return `(box_iou, f_ov_over_union, df_c, t_ov_over_min, f_ov)` between two TF boxes."""
        df_c = abs(a["fc_norm"] - b["fc_norm"])
        df_c = min(df_c, 1.0 - df_c)
        f_ov = max(0.0, 0.5 * (a["bw_norm"] + b["bw_norm"]) - df_c)
        if a["bw_norm"] + b["bw_norm"] > 1.0:
            f_ov = max(f_ov, a["bw_norm"] + b["bw_norm"] - 1.0)
        f_ov = min(f_ov, a["bw_norm"], b["bw_norm"])
        f_union = max(1e-6, a["bw_norm"] + b["bw_norm"] - f_ov)

        t_ov = max(0.0, min(a["t_end_norm"], b["t_end_norm"]) - max(a["t_start_norm"], b["t_start_norm"]))
        t_union = max(1e-6, max(a["t_end_norm"], b["t_end_norm"]) - min(a["t_start_norm"], b["t_start_norm"]))
        t_min = max(1e-6, min(a["t_end_norm"] - a["t_start_norm"], b["t_end_norm"] - b["t_start_norm"]))
        box_iou = (f_ov / f_union) * (t_ov / t_union)
        return box_iou, f_ov / f_union, df_c, t_ov / t_min, f_ov

    def _extract_branch_candidates(
        self,
        *,
        active_b: torch.Tensor,
        ratio_b: torch.Tensor,
        pwr_b: torch.Tensor,
        total_pwr: float,
        scale_tag: str,
    ) -> list[dict[str, Any]]:
        t_len, f_len = int(active_b.shape[0]), int(active_b.shape[1])
        min_cells = max(self.min_area_cells, int(math.ceil(self.min_area_frac * float(t_len * f_len))))
        min_cells = min(min_cells, max(4, (t_len * f_len) // 4))

        # Time-only closing on fine-freq branch (f_len >= 256) preserves closely spaced narrowband channels (e.g. FT8)
        m_closed_np = _morph_close_tf_np(active_b.detach().cpu().numpy(), time_only=(f_len >= 256))
        comps = _connected_components_2d(m_closed_np, min_cells=min_cells)
        if not comps:
            return []
        ratio_np = ratio_b.detach().cpu().numpy()
        pwr_np = pwr_b.detach().cpu().numpy()

        tbl = _TF_FREQ_TBL_CACHE.get(f_len)
        if tbl is None:
            f_c = np.arange(f_len, dtype=np.float64) / float(f_len) - 0.5
            ang_f = (2.0 * math.pi) * f_c
            tbl = (f_c, np.cos(ang_f), np.sin(ang_f))
            _TF_FREQ_TBL_CACHE[f_len] = tbl
        f_centered, cos_tbl, sin_tbl = tbl

        cands: list[dict[str, Any]] = []
        for ct, cf in comps:
            n_cells = int(ct.size)
            if n_cells < min_cells:
                continue
            comp_ratios = ratio_np[ct, cf]
            peak_ratio = float(comp_ratios.max())
            if peak_ratio < self.peak_prominence_linear:
                continue

            ct0, ct1 = int(ct.min()), int(ct.max()) + 1
            t_span = ct1 - ct0
            comp_pwr = pwr_np[ct, cf]
            w_sum = max(1e-12, float(comp_pwr.sum()))
            rel_power = float(w_sum / total_pwr)
            if rel_power < self.min_rel_power:
                continue

            pwr_by_f = np.bincount(cf, weights=comp_pwr, minlength=f_len)
            c_ang = float(np.dot(pwr_by_f, cos_tbl) / w_sum)
            s_ang = float(np.dot(pwr_by_f, sin_tbl) / w_sum)
            fc_norm = float(math.atan2(s_ang, c_ang) / (2.0 * math.pi))
            if fc_norm >= 0.5:
                fc_norm -= 1.0

            f_occ = np.flatnonzero(pwr_by_f > 0.0)
            df_occ = f_centered[f_occ] - fc_norm
            df_occ = df_occ - np.round(df_occ)
            bw_full = float(max(2.0 / float(f_len), float(df_occ.max() - df_occ.min()) + 1.0 / float(f_len)))

            # Trim < -16 dB spectral sinc skirts so high-SNR FSK/BPSK boxes don't over-inflate bw_norm
            core_mask = comp_pwr >= (0.025 * float(comp_pwr.max()))
            if int(np.count_nonzero(core_mask)) >= 2:
                f_core = np.flatnonzero(np.bincount(cf[core_mask], minlength=f_len))
                df_core = f_centered[f_core] - fc_norm
                df_core = df_core - np.round(df_core)
                bw_norm = min(1.0, float(max(2.0 / float(f_len), float(df_core.max() - df_core.min()) + 1.0 / float(f_len))))
            else:
                bw_norm = min(1.0, bw_full)

            if t_span < 2 and bw_norm < (3.0 / float(f_len)):
                continue

            t_start_norm = float(ct0) / float(max(1, t_len))
            t_end_norm = min(1.0, float(ct1) / float(max(1, t_len)))
            mean_ratio = float(comp_ratios.mean())
            snr_db = float(10.0 * math.log10(max(1.0, peak_ratio)))
            occ_ratio = float(n_cells) / float(max(1, t_len * f_len))

            # Share sub_tf/prof/lo_ts/hi_ts/lr_span between spectral-valley splitter & internal-overlap ambiguity check!
            n_f_sub = max(3, int(round(bw_full * float(f_len))))
            sub_tf: np.ndarray | None = None
            prof: np.ndarray | None = None
            p_max = 0.0
            half_s = 0
            c_center = 0
            f_cols: np.ndarray | None = None
            lo_ts: np.ndarray | None = None
            hi_ts: np.ndarray | None = None
            lr_span = 0.0
            need_sub_tf = (n_f_sub < f_len and t_span >= 6) and (
                (f_len >= 256 and bw_full >= 0.12 and rel_power >= 0.05 and n_f_sub >= 16)
                or (rel_power >= 0.02 and f_len >= 128 and (t_end_norm - t_start_norm) >= 0.15 and bw_full >= 0.04 and n_f_sub >= 12)
            )
            if need_sub_tf:
                c_center = int(round((fc_norm + 0.5) * float(f_len))) % f_len
                half_s = n_f_sub // 2
                if (c_center - half_s) >= 0 and (c_center + half_s + 1) <= f_len:
                    f_cols = np.arange(c_center - half_s, c_center + half_s + 1)
                    sub_tf = pwr_np[ct0:ct1, c_center - half_s : c_center + half_s + 1]
                else:
                    f_cols = np.arange(c_center - half_s, c_center + half_s + 1) % f_len
                    sub_tf = pwr_np[ct0:ct1][:, f_cols]
                prof = sub_tf.mean(axis=0)
                p_max = float(prof.max())
                if p_max > 0.0:
                    ts_sub = t_span
                    n_blks = min(5, max(3, ts_sub // 3))
                    lo_ts = sub_tf[:, :half_s].mean(axis=1)
                    hi_ts = sub_tf[:, half_s + 1 :].mean(axis=1)
                    edges = np.linspace(0, ts_sub, n_blks + 1, dtype=int)
                    blk_lrs = [
                        math.log((float(hi_ts[edges[bi] : edges[bi + 1]].mean()) + 1e-12) / (float(lo_ts[edges[bi] : edges[bi + 1]].mean()) + 1e-12))
                        for bi in range(n_blks)
                        if edges[bi + 1] > edges[bi]
                    ]
                    lr_span = (max(blk_lrs) - min(blk_lrs)) if len(blk_lrs) >= 2 else 0.0

            # Multi-channel narrowband spectral-valley splitter on L_f >= 256 (e.g. FT8 passband with silent valleys)
            if f_len >= 256 and bw_full >= 0.12 and rel_power >= 0.05 and t_span >= 6 and n_f_sub >= 16 and prof is not None and p_max > 0.0:
                pks_s: list[int] = []
                for k in range(2, len(prof) - 2):
                    if prof[k] >= prof[k - 1] and prof[k] >= prof[k + 1] and prof[k] >= 0.02 * p_max:
                        if not pks_s or (k - pks_s[-1]) >= 4:
                            pks_s.append(k)
                is_ofdm_s = (len(pks_s) >= 8) and (lr_span < 0.30)
                if len(pks_s) >= 2 and (not is_ofdm_s):
                    split_cuts: list[int] = []
                    for pa, pb in zip(pks_s[:-1], pks_s[1:]):
                        seg_v = prof[pa : pb + 1]
                        vmin = float(seg_v.min())
                        if vmin < 0.25 * min(float(prof[pa]), float(prof[pb])):
                            split_cuts.append(pa + int(np.argmin(seg_v)))
                    if split_cuts:
                        assert f_cols is not None
                        rel_offs = (cf - (c_center - half_s)) % f_len
                        bounds = [0] + split_cuts + [len(f_cols)]
                        sub_emitted = 0
                        for sb0, sb1 in zip(bounds[:-1], bounds[1:]):
                            sel = (rel_offs >= sb0) & (rel_offs < sb1)
                            if int(np.count_nonzero(sel)) < max(8, min_cells // 2):
                                continue
                            ct_sub, cf_sub = ct[sel], cf[sel]
                            rat_sub = ratio_np[ct_sub, cf_sub]
                            pk_sub = float(rat_sub.max())
                            if pk_sub < self.peak_prominence_linear:
                                continue
                            pwr_sub = pwr_np[ct_sub, cf_sub]
                            ws_sub = max(1e-12, float(pwr_sub.sum()))
                            rp_sub = float(ws_sub / total_pwr)
                            if rp_sub < self.min_rel_power:
                                continue
                            pbf_sub = np.bincount(cf_sub, weights=pwr_sub, minlength=f_len)
                            fc_sub = float(math.atan2(float(np.dot(pbf_sub, sin_tbl) / ws_sub), float(np.dot(pbf_sub, cos_tbl) / ws_sub)) / (2.0 * math.pi))
                            if fc_sub >= 0.5:
                                fc_sub -= 1.0
                            cm_sub = pwr_sub >= (0.025 * float(pwr_sub.max()))
                            if int(np.count_nonzero(cm_sub)) >= 2:
                                fc_u = np.flatnonzero(np.bincount(cf_sub[cm_sub], minlength=f_len))
                            else:
                                fc_u = np.flatnonzero(pbf_sub > 0.0)
                            dfc_sub = f_centered[fc_u] - fc_sub
                            dfc_sub = dfc_sub - np.round(dfc_sub)
                            bw_sub = min(1.0, float(max(2.0 / float(f_len), float(dfc_sub.max() - dfc_sub.min()) + 1.0 / float(f_len))))
                            ts_sub_vec = pwr_np[:, np.flatnonzero(pbf_sub > 0.0)].mean(axis=1) if rp_sub >= 0.015 else None
                            cands.append(
                                {
                                    "fc_norm": fc_sub,
                                    "bw_norm": bw_sub,
                                    "t_start_norm": float(ct_sub.min()) / float(max(1, t_len)),
                                    "t_end_norm": min(1.0, float(ct_sub.max() + 1) / float(max(1, t_len))),
                                    "snr_db": float(10.0 * math.log10(max(1.0, pk_sub))),
                                    "mean_snr_db": float(10.0 * math.log10(max(1.0, float(rat_sub.mean())))),
                                    "rel_power": rp_sub,
                                    "occupancy_ratio": float(ct_sub.size) / float(max(1, t_len * f_len)),
                                    "overlap_unresolved": False,
                                    "_scale": scale_tag,
                                    "_ts_vec": ts_sub_vec,
                                }
                            )
                            sub_emitted += 1
                        if sub_emitted >= 2:
                            continue
                        if sub_emitted == 1:
                            cands.pop()

            ts_vec: np.ndarray | None = None
            if f_len >= 256 and rel_power >= 0.015:
                ts_vec = pwr_np[:, f_occ].mean(axis=1)

            # Check internal TF sub-peak overlap ambiguity (only when two spectral lobes are asynchronous!)
            internal_overlap = False
            if rel_power >= 0.02 and f_len >= 128 and (t_end_norm - t_start_norm) >= 0.15 and bw_full >= 0.04 and sub_tf is not None and prof is not None and p_max > 0.0 and n_f_sub >= 12:
                peaks: list[int] = []
                for k in range(2, len(prof) - 2):
                    if prof[k] >= prof[k - 1] and prof[k] >= prof[k + 1] and prof[k] >= 0.35 * p_max:
                        if not peaks or (k - peaks[-1]) >= 4:
                            peaks.append(k)
                has_deep_fsk = False
                is_ofdm_comb = (len(peaks) >= 8) and (lr_span < 0.25)

                if len(peaks) >= 2 and (not is_ofdm_comb):
                    peaks_sorted = sorted(peaks, key=lambda idx_p: -float(prof[idx_p]))[:2]
                    p_lo, p_hi = min(peaks_sorted), max(peaks_sorted)
                    valley = float(prof[p_lo : p_hi + 1].min())
                    min_pk_v = min(float(prof[p_lo]), float(prof[p_hi]))
                    if valley < 0.45 * min_pk_v:
                        assert lo_ts is not None and hi_ts is not None
                        ts1 = sub_tf[:, max(0, p_lo - 1) : p_lo + 2].mean(axis=1)
                        ts2 = sub_tf[:, max(0, p_hi - 1) : p_hi + 2].mean(axis=1)
                        s1, s2 = float(ts1.std()), float(ts2.std())
                        sl_h, sh_h = float(lo_ts.std()), float(hi_ts.std())
                        corr_halves = (
                            float(np.mean((lo_ts - lo_ts.mean()) * (hi_ts - hi_ts.mean())) / (sl_h * sh_h))
                            if (sl_h > 1e-12 and sh_h > 1e-12)
                            else 0.0
                        )
                        if s1 > 1e-12 and s2 > 1e-12:
                            corr = float(np.mean((ts1 - ts1.mean()) * (ts2 - ts2.mean())) / (s1 * s2))
                            if (corr_halves <= -0.50 or corr <= -0.40) and valley < 0.30 * min_pk_v:
                                has_deep_fsk = True
                            elif -0.35 < corr < 0.45:
                                internal_overlap = True
                if (not internal_overlap) and (not has_deep_fsk) and t_span >= 10 and half_s >= 4 and (t_end_norm - t_start_norm) >= 0.25:
                    if lr_span > 0.35:
                        internal_overlap = True

            cands.append(
                {
                    "fc_norm": fc_norm,
                    "bw_norm": bw_norm,
                    "t_start_norm": t_start_norm,
                    "t_end_norm": t_end_norm,
                    "snr_db": snr_db,
                    "mean_snr_db": float(10.0 * math.log10(max(1.0, mean_ratio))),
                    "rel_power": rel_power,
                    "occupancy_ratio": occ_ratio,
                    "overlap_unresolved": internal_overlap,
                    "_scale": scale_tag,
                    "_ts_vec": ts_vec,
                }
            )
        return cands

    def _fuse_and_group_candidates(
        self,
        cands_t: list[dict[str, Any]],
        cands_f: list[dict[str, Any]],
        *,
        k_cap: int,
    ) -> list[dict[str, Any]]:
        """Fuse multi-res `(L_t, L_f)` candidates, group same-band bursts, run NMS, & mark overlap_unresolved."""
        if cands_t:
            max_rt = max(float(c["rel_power"]) for c in cands_t)
            floor_t = max(self.min_rel_power, 0.02 * max_rt)
            cands_t = [c for c in cands_t if float(c["rel_power"]) >= floor_t]
        if cands_f:
            max_rf = max(float(c["rel_power"]) for c in cands_f)
            floor_f = max(self.min_rel_power, 0.02 * max_rf)
            cands_f = [c for c in cands_f if float(c["rel_power"]) >= floor_f]

        fused: list[dict[str, Any]] = []
        if not cands_f:
            fused = [dict(c) for c in cands_t]
        elif not cands_t:
            fused = [dict(c) for c in cands_f]
        else:
            used_f: set[int] = set()
            for ct in cands_t:
                # Find fine-freq candidates overlapping this coarse-time candidate
                matches: list[int] = []
                for fi, cf in enumerate(cands_f):
                    iou, _, _, t_ov_min, f_ov = self._box_geometry_metrics(ct, cf)
                    f_ov_fine = f_ov / max(1e-6, cf["bw_norm"])
                    if iou > 0.25 or (f_ov_fine >= 0.60 and t_ov_min >= 0.50):
                        matches.append(fi)
                if len(matches) == 2:
                    # Dual-tone FSK check: two close anti-correlated L_f tones inside one L_t emitter belong to ONE FSK box!
                    f0 = cands_f[matches[0]]
                    f1 = cands_f[matches[1]]
                    _, _, df_tones, t_ov_tones, _ = self._box_geometry_metrics(f0, f1)
                    ts0 = f0.get("_ts_vec")
                    ts1 = f1.get("_ts_vec")
                    anti_corr = False
                    if ts0 is not None and ts1 is not None and ts0.shape == ts1.shape and ts0.size >= 8:
                        s0 = float(ts0.std())
                        s1 = float(ts1.std())
                        if s0 > 1e-12 and s1 > 1e-12:
                            corr_t = float(np.mean((ts0 - ts0.mean()) * (ts1 - ts1.mean())) / (s0 * s1))
                            anti_corr = corr_t < -0.25
                    if df_tones < 0.28 and t_ov_tones >= 0.70 and anti_corr:
                        used_f.add(matches[0])
                        used_f.add(matches[1])
                        w0 = max(1e-9, f0["rel_power"])
                        w1 = max(1e-9, f1["rel_power"])
                        a0 = 2.0 * math.pi * f0["fc_norm"]
                        a1 = 2.0 * math.pi * f1["fc_norm"]
                        fc_m = math.atan2(w0 * math.sin(a0) + w1 * math.sin(a1), w0 * math.cos(a0) + w1 * math.cos(a1)) / (2.0 * math.pi)
                        if fc_m >= 0.5:
                            fc_m -= 1.0
                        def _wrel(v: float) -> float:
                            d = v - fc_m
                            return d - round(d)
                        lo_b = min(_wrel(f0["fc_norm"] - 0.5 * f0["bw_norm"]), _wrel(f1["fc_norm"] - 0.5 * f1["bw_norm"]))
                        hi_b = max(_wrel(f0["fc_norm"] + 0.5 * f0["bw_norm"]), _wrel(f1["fc_norm"] + 0.5 * f1["bw_norm"]))
                        fused.append(
                            {
                                "fc_norm": fc_m,
                                "bw_norm": min(1.0, max(f0["bw_norm"], f1["bw_norm"], hi_b - lo_b)),
                                "t_start_norm": ct["t_start_norm"],
                                "t_end_norm": ct["t_end_norm"],
                                "snr_db": max(ct["snr_db"], f0["snr_db"], f1["snr_db"]),
                                "mean_snr_db": max(ct["mean_snr_db"], f0["mean_snr_db"], f1["mean_snr_db"]),
                                "rel_power": min(1.0, max(ct["rel_power"], f0["rel_power"] + f1["rel_power"])),
                                "occupancy_ratio": max(f0["occupancy_ratio"], f1["occupancy_ratio"]),
                                "overlap_unresolved": False,
                            }
                        )
                        continue
                    # Otherwise keep resolved L_f sub-boxes
                    continue
                if len(matches) >= 3:
                    # Coarse L_t blob contains >= 3 resolved fine-freq emitters -> prefer resolved L_f sub-boxes!
                    continue
                if len(matches) == 1:
                    fi = matches[0]
                    used_f.add(fi)
                    cf = cands_f[fi]
                    # Sharp freq (fc_norm, bw_norm) from L_f; sharp time (t_start, t_end) from L_t!
                    fused.append(
                        {
                            "fc_norm": cf["fc_norm"],
                            "bw_norm": cf["bw_norm"],
                            "t_start_norm": ct["t_start_norm"],
                            "t_end_norm": ct["t_end_norm"],
                            "snr_db": max(ct["snr_db"], cf["snr_db"]),
                            "mean_snr_db": max(ct["mean_snr_db"], cf["mean_snr_db"]),
                            "rel_power": max(ct["rel_power"], cf["rel_power"]),
                            "occupancy_ratio": max(ct["occupancy_ratio"], cf["occupancy_ratio"]),
                            "overlap_unresolved": bool(ct["overlap_unresolved"] or cf["overlap_unresolved"]),
                        }
                    )
                else:
                    fused.append(dict(ct))
            for fi, cf in enumerate(cands_f):
                if fi not in used_f:
                    fused.append(dict(cf))

        # Frequency-consistent temporal burst grouping (merges fragmented OOK_ADSB / pulsed packets of one emitter)
        fused.sort(key=lambda d: (-round(d["snr_db"], 3), -round(d["rel_power"], 5), round(d["fc_norm"], 4)))
        grouped: list[dict[str, Any]] = []
        used_g = [False] * len(fused)
        for i in range(len(fused)):
            if used_g[i]:
                continue
            cur = dict(fused[i])
            cur.pop("_scale", None)
            cur.pop("_ts_vec", None)
            used_g[i] = True
            changed = True
            while changed:
                changed = False
                for j in range(len(fused)):
                    if used_g[j]:
                        continue
                    other = fused[j]
                    _, f_ov_u, df_c, t_ov_min, _ = self._box_geometry_metrics(cur, other)
                    max_bw = max(cur["bw_norm"], other["bw_norm"])
                    if df_c <= 0.5 * max_bw and f_ov_u >= 0.60 and t_ov_min < 0.35:
                        # Merge temporally disjoint same-band bursts
                        w1 = max(1e-9, cur["rel_power"])
                        w2 = max(1e-9, other["rel_power"])
                        a1 = 2.0 * math.pi * cur["fc_norm"]
                        a2 = 2.0 * math.pi * other["fc_norm"]
                        fc_new = math.atan2(w1 * math.sin(a1) + w2 * math.sin(a2), w1 * math.cos(a1) + w2 * math.cos(a2)) / (2.0 * math.pi)
                        if fc_new >= 0.5:
                            fc_new -= 1.0
                        # Union frequency span around fc_new
                        lo1 = cur["fc_norm"] - 0.5 * cur["bw_norm"]
                        hi1 = cur["fc_norm"] + 0.5 * cur["bw_norm"]
                        lo2 = other["fc_norm"] - 0.5 * other["bw_norm"]
                        hi2 = other["fc_norm"] + 0.5 * other["bw_norm"]
                        # Circular unwrap relative to fc_new
                        def _wrap_rel(v: float) -> float:
                            d = v - fc_new
                            return d - round(d)
                        bw_new = min(1.0, max(_wrap_rel(hi1), _wrap_rel(hi2)) - min(_wrap_rel(lo1), _wrap_rel(lo2)))
                        cur["fc_norm"] = fc_new
                        cur["bw_norm"] = max(cur["bw_norm"], other["bw_norm"], bw_new)
                        cur["t_start_norm"] = min(cur["t_start_norm"], other["t_start_norm"])
                        cur["t_end_norm"] = max(cur["t_end_norm"], other["t_end_norm"])
                        cur["snr_db"] = max(cur["snr_db"], other["snr_db"])
                        cur["mean_snr_db"] = max(cur["mean_snr_db"], other["mean_snr_db"])
                        cur["rel_power"] = min(1.0, cur["rel_power"] + other["rel_power"])
                        cur["occupancy_ratio"] = max(cur["occupancy_ratio"], other["occupancy_ratio"])
                        cur["overlap_unresolved"] = bool(cur["overlap_unresolved"] or other["overlap_unresolved"])
                        used_g[j] = True
                        changed = True
            grouped.append(cur)

        # NMS + contained weak sub-box & sinc sidelobe suppression + residual partial-overlap flagging (`0.15 <= box_iou <= 0.45`)
        grouped.sort(key=lambda d: (-round(d["snr_db"], 3), -round(d["rel_power"], 5), round(d["fc_norm"], 4)))
        max_rel = max((float(d["rel_power"]) for d in grouped), default=0.0)
        rel_floor = max(self.min_rel_power, 0.025 * max_rel)
        kept: list[dict[str, Any]] = []
        for cand in grouped:
            if float(cand["rel_power"]) < rel_floor:
                continue
            merged = False
            for prev in kept:
                box_iou, _, _, t_ov_min, f_ov = self._box_geometry_metrics(cand, prev)
                f_ov_c = f_ov / max(1e-6, cand["bw_norm"])
                is_weak_child = (
                    f_ov_c >= 0.70
                    and t_ov_min >= 0.70
                    and float(cand["snr_db"]) < float(prev["snr_db"]) - 5.0
                )
                if box_iou > 0.45 or is_weak_child:
                    merged = True
                    break
            if not merged:
                # Check if any previously kept box has partial overlap [0.15, 0.45] with this newly kept box
                for prev in kept:
                    box_iou, _, _, _, _ = self._box_geometry_metrics(cand, prev)
                    if 0.15 <= box_iou <= 0.45:
                        prev["overlap_unresolved"] = True
                        cand["overlap_unresolved"] = True
                kept.append(cand)
            if len(kept) >= k_cap:
                break
        return kept

    def forward(
        self,
        raw_iq: torch.Tensor | np.ndarray,
        *,
        k_max: int = 4,
        sample_rate_hz: float | None = None,
        precomputed_global: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        x_in, was_1d = _as_complex_batch(raw_iq)
        dev = x_in.device
        k_cap = max(1, int(k_max))
        with torch.autocast(device_type=dev.type, enabled=False):
            u, _rms, is_null = _rms_and_unit_norm(x_in, zero_mean=True, out_dtype=torch.complex128)
            bsz, n_samp = u.shape

            if n_samp < 32:
                u = F.pad(u, (0, 32 - n_samp))
                n_samp = 32

            # Two-scale multi-resolution TF pyramid with explicit T_min=16 short-slice guard:
            # 1) Fine-time branch (L_t=64, H_t=16), clamped safely for N < 64
            l_t = min(64, 1 << max(4, int(math.floor(math.log2(max(16, n_samp // 2))))))
            l_t = max(16, l_t)
            h_t = max(4, l_t // 4)
            pwr_t64, _, ratio_t, active_t = self._compute_cfar_plane(
                u, win_len=l_t, hop_len=h_t, window=self.pyramid_window
            )

            # 2) Fine-freq branch (L_f=512, H_f=128) when N >= L_f + (T_min - 1) * H_f = 2432,
            #    else clamped cleanly (and skipped if T_f < T_min or L_f <= L_t)
            has_fine_freq = False
            if n_samp >= 512 + (self.t_min_frames - 1) * 128:
                l_f, h_f = 512, 128
                has_fine_freq = True
            else:
                l_f_cand = min(512, 1 << max(5, int(math.floor(math.log2(max(32, n_samp // max(1, self.t_min_frames)))))))
                h_f_cand = max(8, l_f_cand // 4)
                t_f_est = (n_samp - l_f_cand) // h_f_cand + 1
                if l_f_cand > l_t and t_f_est >= self.t_min_frames:
                    l_f, h_f = l_f_cand, h_f_cand
                    has_fine_freq = True

            if has_fine_freq:
                pwr_f64, _, ratio_f, active_f = self._compute_cfar_plane(
                    u, win_len=l_f, hop_len=h_f, window=self.pyramid_window
                )

            roi_feats = torch.zeros((bsz, k_cap, D_ROI), dtype=torch.float32, device=dev)
            roi_valid_mask = torch.zeros((bsz, k_cap), dtype=torch.float32, device=dev)
            roi_boxes: list[list[dict[str, Any]]] = []
            cfar_peak_snr_db = torch.zeros((bsz,), dtype=torch.float32, device=dev)
            cfar_occ_frac = torch.zeros((bsz,), dtype=torch.float32, device=dev)

            is_colored_noise = self._detect_colored_gaussian_noise(
                u,
                is_null,
                n_fft=l_t,
                hop=h_t,
                precomputed_global=precomputed_global,
                pwr_u_short=pwr_t64,
            )

            # Collect all kept ROIs across batch so sub-operators run in exact-length buckets!
            pending_rois: list[tuple[int, int, torch.Tensor, dict[str, Any]]] = []
            for b in range(bsz):
                if bool(is_null[b].item()):
                    roi_boxes.append([])
                    continue

                peak_ratio_b = ratio_t[b].max()
                occ_b = active_t[b].to(torch.float32).mean()
                if has_fine_freq:
                    peak_ratio_b = torch.maximum(peak_ratio_b, ratio_f[b].max())
                    occ_b = torch.maximum(occ_b, active_f[b].to(torch.float32).mean())
                cfar_peak_snr_db[b] = 10.0 * torch.log10(peak_ratio_b.clamp_min(1.0))
                cfar_occ_frac[b] = occ_b

                if bool(is_colored_noise[b].item()):
                    roi_boxes.append([])
                    continue

                total_pwr_t = max(1e-18, float(pwr_t64[b].sum().item()))
                cands_t = self._extract_branch_candidates(
                    active_b=active_t[b],
                    ratio_b=ratio_t[b],
                    pwr_b=pwr_t64[b],
                    total_pwr=total_pwr_t,
                    scale_tag="L_t",
                )
                if has_fine_freq:
                    total_pwr_f = max(1e-18, float(pwr_f64[b].sum().item()))
                    cands_f = self._extract_branch_candidates(
                        active_b=active_f[b],
                        ratio_b=ratio_f[b],
                        pwr_b=pwr_f64[b],
                        total_pwr=total_pwr_f,
                        scale_tag="L_f",
                    )
                else:
                    cands_f = []

                kept = self._fuse_and_group_candidates(cands_t, cands_f, k_cap=k_cap)
                if not kept:
                    roi_boxes.append([])
                    continue

                needs_full_fft = any(box["t_start_norm"] <= 0.0 and box["t_end_norm"] >= 1.0 for box in kept)
                u_full_fft = torch.fft.fft(u[b]) if needs_full_fft else None

                boxes_b: list[dict[str, Any]] = []
                for k_idx, box in enumerate(kept):
                    x_roi, m_len_raw = self._isolate_roi_waveform(
                        u[b],
                        fc_norm=box["fc_norm"],
                        bw_norm=box["bw_norm"],
                        t_start_norm=box["t_start_norm"],
                        t_end_norm=box["t_end_norm"],
                        u_full_fft=u_full_fft,
                    )
                    box_meta: dict[str, Any] = dict(box)
                    box_meta["insufficient_cp_support"] = bool(m_len_raw < 64)
                    box_meta["overlap_unresolved"] = bool(box.get("overlap_unresolved", False))
                    if sample_rate_hz is not None:
                        fs_hz = float(sample_rate_hz)
                        box_meta["fc_hz"] = box["fc_norm"] * fs_hz
                        box_meta["bw_hz"] = box["bw_norm"] * fs_hz
                    boxes_b.append(box_meta)
                    pending_rois.append((b, k_idx, x_roi, box_meta))
                roi_boxes.append(boxes_b)

            # Exact-length bucketed batched sub-operator execution (ZERO zero-padding corruption!)
            if pending_rois:
                buckets: dict[int, list[int]] = {}
                for idx_r, (_b, _k, x_r, _meta) in enumerate(pending_rois):
                    buckets.setdefault(int(x_r.shape[0]), []).append(idx_r)

                for _len_val, r_indices in buckets.items():
                    x_batch_r = torch.stack([pending_rois[idx_r][2] for idx_r in r_indices], dim=0)
                    u_raw_r, _, null_raw_r = _rms_and_unit_norm(x_batch_r, zero_mean=False, out_dtype=torch.complex128)
                    u_zm_r, _, null_zm_r = _rms_and_unit_norm(x_batch_r, zero_mean=True, out_dtype=torch.complex128)
                    hw_r = self.hw_op._forward_batch(x_batch_r, _pre_u=(u_raw_r, null_raw_r))
                    caf_r = self.caf_op._forward_batch(x_batch_r, _pre_u=(u_zm_r, null_zm_r))
                    cum_r = self.cum_op._forward_batch(x_batch_r, _pre_u=(u_zm_r, null_zm_r))
                    inst_r = self.inst_op._forward_batch(x_batch_r, _pre_u=(u_raw_r, null_raw_r))
                    for local_i, idx_r in enumerate(r_indices):
                        b_i, k_i, _x_r, box_m = pending_rois[idx_r]
                        geom = torch.tensor(
                            [
                                1.0,
                                box_m["fc_norm"],
                                box_m["bw_norm"],
                                box_m["t_start_norm"],
                                box_m["t_end_norm"],
                                min(4.0, max(0.0, box_m["snr_db"] / 15.0)),
                                min(1.0, max(0.0, box_m["rel_power"])),
                                min(1.0, max(0.0, box_m["occupancy_ratio"])),
                                1.0 if box_m["overlap_unresolved"] else 0.0,
                            ],
                            dtype=torch.float32,
                            device=dev,
                        )
                        roi_vec = torch.cat((geom, hw_r[local_i], caf_r[local_i], cum_r[local_i], inst_r[local_i]), dim=-1)
                        roi_feats[b_i, k_i] = torch.where(torch.isfinite(roi_vec), roi_vec, torch.zeros_like(roi_vec))
                        roi_valid_mask[b_i, k_i] = 1.0

        if was_1d:
            return {
                "roi_feats": roi_feats.squeeze(0),
                "roi_valid_mask": roi_valid_mask.squeeze(0),
                "roi_boxes": roi_boxes[0],
                "cfar_peak_snr_db": cfar_peak_snr_db.squeeze(0),
                "cfar_occ_frac": cfar_occ_frac.squeeze(0),
                "is_colored_noise": is_colored_noise.squeeze(0),
            }
        return {
            "roi_feats": roi_feats,
            "roi_valid_mask": roi_valid_mask,
            "roi_boxes": roi_boxes,
            "cfar_peak_snr_db": cfar_peak_snr_db,
            "cfar_occ_frac": cfar_occ_frac,
            "is_colored_noise": is_colored_noise,
        }


# ---------------------------------------------------------------------------
# 6. Decoupled L0 Signal Informativeness Gate
# ---------------------------------------------------------------------------

class UniversalAbstainGate(nn.Module):
    """L0 signal-informativeness gate (`INFO_OK`, `ABSTAIN_NULL`, `ABSTAIN_NOISE`).

    Strictly decoupled from protocol-level OOD classification: any structured unknown/OOD waveform
    keeps `valid_gate ≈ 1.0` and `"INFO_OK"` so its intact physical invariants pass downstream.
    """

    def __init__(self, gate_threshold: float = 0.5) -> None:
        super().__init__()
        self.gate_threshold = float(gate_threshold)

    def forward(
        self,
        *,
        raw_rms: torch.Tensor,
        hw_tf_feats: torch.Tensor,
        caf_feats: torch.Tensor,
        cum_feats: torch.Tensor,
        inst_feats: torch.Tensor,
        roi_valid_mask: torch.Tensor,
        cfar_peak_snr_db: torch.Tensor,
        num_samples: int = 8192,
        is_colored_noise: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        dev = raw_rms.device
        with torch.autocast(device_type=dev.type, enabled=False):
            is_null = raw_rms <= _EPS_RMS
            bsz = int(raw_rms.shape[0])

            # Multiple independent physical informativeness witnesses
            has_roi = (roi_valid_mask.sum(dim=-1) >= 1.0).to(torch.float32)
            # TF / Spectral structure (narrowband, chirp, FSK, OOK)
            flatness = hw_tf_feats[:, HW_TF_FEATURE_NAMES.index("spectral_flatness")]
            ridge_coh = hw_tf_feats[:, HW_TF_FEATURE_NAMES.index("tf_ridge_coherence")]
            tf_ent = hw_tf_feats[:, HW_TF_FEATURE_NAMES.index("tf_entropy_norm")]
            s_spec = torch.sigmoid(10.0 * ((1.0 - flatness) - 0.35))
            s_ridge = torch.sigmoid(15.0 * (ridge_coh - 0.72))
            s_tf = torch.sigmoid(3.0 * (cfar_peak_snr_db - 9.5))
            s_ent = torch.sigmoid(15.0 * ((1.0 - tf_ent) - 0.22))

            # Cyclostationary structure (OFDM CP, BPSK/QAM/FSK/OOK cyclic peaks)
            cp_prom = caf_feats[:, CAF_FEATURE_NAMES.index("cp_peak_prominence")]
            caf_prom = caf_feats[:, CAF_FEATURE_NAMES.index("caf_alpha_prominence")]
            s_cp = torch.sigmoid(2.0 * (cp_prom - 4.6))
            s_caf = torch.sigmoid(2.0 * (caf_prom - 4.6))

            # Non-Gaussian higher-order cumulant witness (1/sqrt(N)-scaled cutoff to bound finite-sample AWGN variance!)
            c20_m = cum_feats[:, CUM_FEATURE_NAMES.index("log_c20_mag")]
            c40_m = cum_feats[:, CUM_FEATURE_NAMES.index("log_c40_mag")]
            c42_m = cum_feats[:, CUM_FEATURE_NAMES.index("c42_signed_log")].abs()
            c63_m = cum_feats[:, CUM_FEATURE_NAMES.index("c63_circ_signed_log")].abs()
            cum_norm = torch.sqrt(c20_m.pow(2) + c40_m.pow(2) + c42_m.pow(2) + (0.55 * c63_m).pow(2) + 1e-12)
            cum_thresh = max(0.24, 14.0 / math.sqrt(float(max(64, int(num_samples)))))
            s_cum = torch.sigmoid(12.0 * (cum_norm - cum_thresh))

            # Envelope non-Rayleighity (constant-modulus FM/GFSK has env_cv ~ 0 vs Rayleigh AWGN env_cv ~ 0.523)
            env_cv = inst_feats[:, INST_FEATURE_NAMES.index("env_cv")]
            cm_dev = inst_feats[:, INST_FEATURE_NAMES.index("cm_deviation")]
            s_cm = torch.sigmoid(12.0 * (0.25 - cm_dev)) * torch.sigmoid(12.0 * (0.35 - env_cv))

            # Combine physical structure witnesses without summing baseline sub-threshold noise
            evidence = torch.stack((has_roi, s_spec, s_ridge, s_tf, s_ent, s_cp, s_caf, s_cum, s_cm), dim=-1)
            raw_gate = evidence.max(dim=-1).values.clamp(0.0, 1.0)
            if is_colored_noise is not None:
                cn_mask = is_colored_noise.to(device=dev, dtype=torch.bool).reshape(bsz)
                raw_gate = torch.where(cn_mask, torch.minimum(raw_gate, torch.full_like(raw_gate, 0.05)), raw_gate)
            valid_gate = torch.where(is_null, torch.zeros_like(raw_gate), raw_gate)

            verdicts: list[str] = []
            hard_abstain: list[bool] = []
            for b in range(bsz):
                if bool(is_null[b].item()):
                    verdicts.append("ABSTAIN_NULL")
                    hard_abstain.append(True)
                elif float(valid_gate[b].item()) < self.gate_threshold:
                    verdicts.append("ABSTAIN_NOISE")
                    hard_abstain.append(True)
                else:
                    verdicts.append("INFO_OK")
                    hard_abstain.append(False)

        return {
            "valid_gate": valid_gate,
            "is_null": is_null,
            "verdicts": verdicts,
            "hard_abstain": hard_abstain,
            "cum_norm": cum_norm,
        }


# ---------------------------------------------------------------------------
# 7. Unified L0 Universal EM Invariant Extractor
# ---------------------------------------------------------------------------

class UniversalEMInvariantExtractor(nn.Module):
    """Unified zero-training L0 universal physical invariant extractor (6 families + multi-ROI + L0 gate)."""

    def __init__(self) -> None:
        super().__init__()
        self.hw_op = UniversalHWTimeFreqOp()
        self.caf_op = CyclostationaryCAFDetector()
        self.cum_op = NormalizedCumulantOp()
        self.inst_op = InstantaneousStatsOp()
        self.roi_op = WidebandTFROIProposalOp(
            hw_op=self.hw_op,
            caf_op=self.caf_op,
            cum_op=self.cum_op,
            inst_op=self.inst_op,
        )
        self.abstain_gate = UniversalAbstainGate()

    @torch.no_grad()
    def extract(
        self,
        raw_iq: torch.Tensor | np.ndarray,
        *,
        sample_rate_hz: float | None = None,
        k_max_roi: int = 4,
    ) -> dict[str, Any]:
        """Extract all 6 physical invariant families, multi-ROI features/boxes, valid_gate, and JSON telemetry."""
        x_in, _ = _as_complex_batch(raw_iq)
        dev = x_in.device
        with torch.autocast(device_type=dev.type, enabled=False):
            u_raw64, raw_rms_64, is_null_raw = _rms_and_unit_norm(x_in, zero_mean=False, out_dtype=torch.complex128)
            u_zm64, _, is_null_zm = _rms_and_unit_norm(x_in, zero_mean=True, out_dtype=torch.complex128)
            raw_rms = raw_rms_64.to(x_in.real.dtype)
            hw_tf_feats = self.hw_op._forward_batch(x_in, _pre_u=(u_raw64, is_null_raw))
            caf_feats = self.caf_op._forward_batch(x_in, _pre_u=(u_zm64, is_null_zm))
            cum_feats = self.cum_op._forward_batch(x_in, _pre_u=(u_zm64, is_null_zm))
            u_raw_inst, _, is_null_inst = (
                (u_raw64, None, is_null_raw)
                if x_in.dtype == torch.complex128
                else _rms_and_unit_norm(x_in, zero_mean=False)
            )
            inst_feats = self.inst_op._forward_batch(x_in, _pre_u=(u_raw_inst, is_null_inst))
            roi_out = self.roi_op(
                x_in,
                k_max=k_max_roi,
                sample_rate_hz=sample_rate_hz,
                precomputed_global={
                    "hw_tf_feats": hw_tf_feats,
                    "caf_feats": caf_feats,
                    "cum_feats": cum_feats,
                    "inst_feats": inst_feats,
                },
            )

            # Active-burst / dominant-ROI fusion for intermittent & narrowband signals (preserves CUM[0..9] & AbstainGate!)
            bsz = int(x_in.shape[0])
            idx_duty = INST_FEATURE_NAMES.index("active_duty_frac")
            idx_clin = HW_TF_FEATURE_NAMES.index("chirp_linearity")
            idx_cslope = HW_TF_FEATURE_NAMES.index("chirp_slope_norm")
            idx_casym = HW_TF_FEATURE_NAMES.index("chirp_up_down_asym")
            idx_rcoh = HW_TF_FEATURE_NAMES.index("tf_ridge_coherence")
            off_hw = D_ROI_GEOM
            off_cum = D_ROI_GEOM + D_HW + D_CAF

            for b in range(bsz):
                if float(roi_out["roi_valid_mask"][b, 0].item()) <= 0.5:
                    continue
                boxes_b = roi_out["roi_boxes"][b]
                if not boxes_b:
                    continue
                box0 = boxes_b[0]
                if bool(box0.get("insufficient_cp_support", False)):
                    continue
                t_span0 = float(box0.get("t_end_norm", 1.0)) - float(box0.get("t_start_norm", 0.0))
                bw0 = float(box0.get("bw_norm", 1.0))
                rel_p0 = float(box0.get("rel_power", 0.0))
                act_duty = float(inst_feats[b, idx_duty].item())
                if rel_p0 >= 0.25 and (act_duty < 0.85 or t_span0 < 0.85 or bw0 < 0.70):
                    roi_hw = roi_out["roi_feats"][b, 0, off_hw : off_hw + D_HW]
                    if float(roi_hw[idx_clin].item()) > float(hw_tf_feats[b, idx_clin].item()):
                        hw_tf_feats[b, idx_cslope] = roi_hw[idx_cslope]
                        hw_tf_feats[b, idx_clin] = roi_hw[idx_clin]
                        hw_tf_feats[b, idx_casym] = roi_hw[idx_casym]
                        hw_tf_feats[b, idx_rcoh] = roi_hw[idx_rcoh]
                    roi_cum = roi_out["roi_feats"][b, 0, off_cum : off_cum + D_CUM]
                    # Only fuse debiased channels [10..12] (and rate-invariant 1-sps channels [13, 15..20] if unlocked by ROI)
                    if act_duty < 0.85 or t_span0 < 0.85:
                        cum_feats[b, 10:13] = roi_cum[10:13]
                    if float(roi_cum[13].item()) > float(cum_feats[b, 13].item()):
                        cum_feats[b, 13] = roi_cum[13]
                        cum_feats[b, 15:D_CUM] = roi_cum[15:D_CUM]

            gate_out = self.abstain_gate(
                raw_rms=raw_rms,
                hw_tf_feats=hw_tf_feats,
                caf_feats=caf_feats,
                cum_feats=cum_feats,
                inst_feats=inst_feats,
                roi_valid_mask=roi_out["roi_valid_mask"],
                cfar_peak_snr_db=roi_out["cfar_peak_snr_db"],
                num_samples=int(x_in.shape[1]),
                is_colored_noise=roi_out["is_colored_noise"],
            )

            telemetry: list[dict[str, Any]] = []
            for b in range(bsz):
                boxes_b = roi_out["roi_boxes"][b]
                any_overlap = any(bool(bx.get("overlap_unresolved", False)) for bx in boxes_b)
                telemetry.append(
                    {
                        "info_gate": str(gate_out["verdicts"][b]),
                        "hard_abstain": bool(gate_out["hard_abstain"][b]),
                        "valid_gate_universal": round(float(gate_out["valid_gate"][b].item()), 5),
                        "is_null": bool(gate_out["is_null"][b].item()),
                        "raw_rms": float(raw_rms[b].item()),
                        "num_rois": int(len(boxes_b)),
                        "any_overlap_unresolved": any_overlap,
                        "cfar_peak_snr_db": round(float(roi_out["cfar_peak_snr_db"][b].item()), 3),
                        "cfar_occ_frac": round(float(roi_out["cfar_occ_frac"][b].item()), 5),
                        "cp_peak_mag": round(float(caf_feats[b, 0].item()), 4),
                        "cp_peak_prominence": round(float(caf_feats[b, 2].item()), 3),
                        "caf_alpha_prominence": round(float(caf_feats[b, 10].item()), 3),
                        "c42_signed_log": round(float(cum_feats[b, 3].item()), 4),
                        "c63_circ_signed_log": round(float(cum_feats[b, 4].item()), 4),
                        "chirp_slope_norm": round(float(hw_tf_feats[b, 0].item()), 4),
                        "chirp_linearity": round(float(hw_tf_feats[b, 1].item()), 4),
                        "spectral_flatness": round(float(hw_tf_feats[b, 11].item()), 4),
                        "roi_boxes": boxes_b,
                    }
                )

        return {
            "hw_tf_feats": hw_tf_feats,
            "caf_feats": caf_feats,
            "cum_feats": cum_feats,
            "inst_feats": inst_feats,
            "roi_feats": roi_out["roi_feats"],
            "roi_valid_mask": roi_out["roi_valid_mask"],
            "roi_boxes": roi_out["roi_boxes"],
            "valid_gate": gate_out["valid_gate"],
            "telemetry": telemetry,
        }

    def forward(
        self,
        raw_iq: torch.Tensor | np.ndarray,
        *,
        sample_rate_hz: float | None = None,
        k_max_roi: int = 4,
    ) -> dict[str, Any]:
        return self.extract(raw_iq, sample_rate_hz=sample_rate_hz, k_max_roi=k_max_roi)


def build_gate_feats_from_universal(
    extracted: dict[str, Any],
) -> torch.Tensor:
    """Build 6-float `gate_feats` `[B, 6]` compatible with `TypedUniversalSlotTokenizer.forward_v25_universal`."""
    valid_gate = extracted["valid_gate"].to(torch.float32)
    telem = extracted["telemetry"]
    dev = valid_gate.device
    bsz = int(valid_gate.shape[0])
    rows = []
    for b in range(bsz):
        t_b = telem[b]
        rows.append(
            [
                1.0 if t_b["is_null"] else 0.0,
                min(1.0, float(t_b["num_rois"]) / 4.0),
                float(t_b["cp_peak_mag"]),
                min(4.0, float(t_b["caf_alpha_prominence"]) / 25.0),
                float(valid_gate[b].item()),
                min(4.0, max(0.0, float(t_b["cfar_peak_snr_db"]) / 15.0)),
            ]
        )
    return torch.tensor(rows, dtype=torch.float32, device=dev)


__all__ = [
    "CAF_FEATURE_NAMES",
    "CAF_ODD_MASK",
    "CAF_RATE_COVARIANT_NAMES",
    "CAF_RATE_INVARIANT_NAMES",
    "CUM_FEATURE_NAMES",
    "CUM_ODD_MASK",
    "D_CAF",
    "D_CUM",
    "D_HW",
    "D_INST",
    "D_ROI",
    "D_ROI_GEOM",
    "HW_TF_FEATURE_NAMES",
    "HW_TF_ODD_MASK",
    "INST_FEATURE_NAMES",
    "INST_ODD_MASK",
    "RATE_COVARIANT_GLOBAL_NAMES",
    "ROI_FEATURE_NAMES",
    "ROI_GEOM_FEATURE_NAMES",
    "ROI_GEOM_ODD_MASK",
    "ROI_ODD_MASK",
    "CyclostationaryCAFDetector",
    "InstantaneousStatsOp",
    "NormalizedCumulantOp",
    "UniversalAbstainGate",
    "UniversalEMInvariantExtractor",
    "UniversalHWTimeFreqOp",
    "WidebandTFROIProposalOp",
    "build_gate_feats_from_universal",
]


def build_v30_u_gate_feats(
    *,
    is_null_u: torch.Tensor,
    valid_gate_universal: torch.Tensor,
    roi_valid_mask: torch.Tensor,
    roi_feats: torch.Tensor,
    cfar_peak_snr_db: torch.Tensor,
    cfar_occ_frac: torch.Tensor,
    hw_tf_feats: torch.Tensor,
    ood_scores: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """Assemble 24-d strictly U(1)/AGC/conjugation-even `U_GATE` tensor `[B, 24]` in FP32."""
    dev = valid_gate_universal.device
    bsz = int(valid_gate_universal.shape[0])
    is_null_f = is_null_u.to(device=dev, dtype=torch.float32).reshape(bsz)
    vg_f = valid_gate_universal.to(device=dev, dtype=torch.float32).reshape(bsz).clamp(0.0, 1.0)

    n_rois_f = roi_valid_mask.to(device=dev, dtype=torch.float32).sum(dim=-1)  # [B]
    n_rois_i = torch.round(n_rois_f).to(torch.long)
    num_rois_norm = (n_rois_f / 4.0).clamp(0.0, 1.0)

    idx_ov = ROI_GEOM_FEATURE_NAMES.index("overlap_unresolved")
    ov_per_roi = (roi_feats[:, :, idx_ov].to(device=dev, dtype=torch.float32) > 0.5) & (
        roi_valid_mask.to(device=dev, dtype=torch.float32) > 0.5
    )
    any_ov_f = ov_per_roi.any(dim=-1).to(torch.float32)

    cfar_snr_s = torch.log1p(cfar_peak_snr_db.to(device=dev, dtype=torch.float32).clamp_min(0.0) / 10.0)
    cfar_occ_f = cfar_occ_frac.to(device=dev, dtype=torch.float32).clamp(0.0, 1.0)

    ood_min_log = torch.log1p(ood_scores["ood_min"].to(device=dev, dtype=torch.float32).clamp_min(0.0))
    ood_maxf_log = torch.log1p(ood_scores["ood_maxfam"].to(device=dev, dtype=torch.float32).clamp_min(0.0))
    ood_margin_log = torch.log1p(ood_scores["ood_margin"].to(device=dev, dtype=torch.float32).clamp_min(0.0))
    ood_excess = ood_scores["ood_excess"].to(device=dev, dtype=torch.float32).clamp(-1.0, 1.0)

    cnt_0 = (n_rois_i == 0).to(torch.float32)
    cnt_1 = (n_rois_i == 1).to(torch.float32)
    cnt_2 = (n_rois_i == 2).to(torch.float32)
    cnt_3 = (n_rois_i == 3).to(torch.float32)
    cnt_4p = (n_rois_i >= 4).to(torch.float32)

    flat = hw_tf_feats[:, HW_TF_FEATURE_NAMES.index("spectral_flatness")].to(device=dev, dtype=torch.float32)
    band_snr_proxy = torch.log1p(((1.0 - flat).clamp(0.0, 1.0)) * 10.0)

    head16 = torch.stack(
        (
            is_null_f,
            vg_f,
            num_rois_norm,
            any_ov_f,
            cfar_snr_s,
            cfar_occ_f,
            ood_min_log,
            ood_maxf_log,
            ood_margin_log,
            ood_excess,
            cnt_0,
            cnt_1,
            cnt_2,
            cnt_3,
            cnt_4p,
            band_snr_proxy,
        ),
        dim=-1,
    )
    dists8 = torch.log1p(ood_scores["dists_norm"].to(device=dev, dtype=torch.float32).clamp_min(0.0))  # [B, 8]
    out = torch.cat((head16, dists8), dim=-1)  # [B, 24]
    return torch.where(torch.isfinite(out), out, torch.zeros_like(out))


# ---------------------------------------------------------------------------
# Typed Universal Slot Tokenizer (v2.5 9-Slot & v3.0-alpha 28-Slot)
# ---------------------------------------------------------------------------
