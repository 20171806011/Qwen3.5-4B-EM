"""Qwen3.5-4B-EM v4.0 Construction C3: Certified Two-Source Overlap Separation & Ambiguity Contract.

Grounded strictly in Dot #94 (Pillar B) and Dot #95 (Construction C3):
  1. Sharp Known Two-Column QR/SVD Solver (`solve_two_column_qr_certified`):
     For `y = D c + e` with unit columns `D = [d_1, d_2]`, `mu = |d_1^H d_2|`:
       sigma_min = sqrt(1 - mu),   kappa_2(D) = sqrt((1 + mu) / (1 - mu)),
       minimax worst-case error radius = delta / sqrt(1 - mu).
     Uses thin QR (never normal equations!) and explicitly rejects degenerate zero-norm or
     collinear (`mu -> 1`) columns.
  2. Three-State Honest Reporting Contract (Dot #95 C3.3):
     - `RESOLVED_2SRC`: Two distinct physical structures (e.g., chirp vs stationary emitter, or
       spectrally/temporally separable TF clusters) with certified conditioning `sigma_min >= 0.35`,
       low mask collinearity `mu_tf <= 0.72`, non-trivial secondary energy share, and verified
       residual reduction. Emits reconstructed `(s_hat_1, s_hat_2)` + fixed-dim certificate.
     - `OVERLAP_UNIDENTIFIABLE`: Co-channel collision where structures are indistinguishable
       (e.g., identical-spectrum proper complex Gaussians, NMF collinearity `mu_tf > 0.72`,
       or insufficient non-Gaussian / TF separation). Never fabricates fake separated waveforms.
     - `SINGLE_OR_MISMATCH`: Observation is well-explained by a single coherent emitter or
       pure noise/zero input (no second emitter supported).
"""
from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn

SEP_CERT_FEATURE_NAMES: tuple[str, ...] = (
    "is_resolved_2src",
    "is_overlap_unidentifiable",
    "is_single_or_mismatch",
    "mu_tf",
    "sigma_min_lb",
    "cond_log",
    "residual_energy_ratio",
    "sec_energy_share",
    "chirp_dechirp_gain",
    "spectral_bimodality",
    "non_gaussian_kurt_excess",
    "separation_confidence",
)
D_SEP_CERT: int = len(SEP_CERT_FEATURE_NAMES)  # 12
SEP_CERT_ODD_MASK: tuple[bool, ...] = (False,) * D_SEP_CERT


def solve_two_column_qr_certified(
    D: np.ndarray,
    y: np.ndarray,
    *,
    noise_bound_delta: float = 0.0,
) -> dict[str, Any]:
    """Sharp two-column complex linear solver via thin QR (Dot #95 C3.1).

    Avoids squaring the condition number via normal equations, checks exact column norms
    (never assigning mu=0 to zero-norm columns!), and computes exact `sigma_min = sqrt(1 - mu)`
    and minimax error radius `delta / sigma_min`.
    """
    D = np.asarray(D, dtype=np.complex128)
    y = np.asarray(y, dtype=np.complex128).reshape(-1)
    if D.ndim != 2 or D.shape[1] != 2 or D.shape[0] != y.size:
        raise ValueError(f"Expected D of shape (N, 2) and y of length N; got {D.shape}, {y.shape}")

    n0 = float(np.linalg.norm(D[:, 0]))
    n1 = float(np.linalg.norm(D[:, 1]))
    y_norm = float(np.linalg.norm(y))
    if n0 <= 1e-14 or n1 <= 1e-14:
        return {
            "status": "DEGENERATE_ZERO_COLUMN",
            "valid": False,
            "mu": float("nan"),
            "sigma_min": 0.0,
            "kappa_2": float("inf"),
            "coeffs": np.zeros((2,), dtype=np.complex128),
            "residual_norm": y_norm,
            "residual_ratio": float("nan") if y_norm <= 1e-14 else 1.0,
            "minimax_error_radius": float("inf"),
        }

    U_cols = np.column_stack([D[:, 0] / n0, D[:, 1] / n1])
    mu = float(min(abs(np.vdot(U_cols[:, 0], U_cols[:, 1])), 1.0))
    sigma_min = math.sqrt(max(0.0, 1.0 - mu))
    if sigma_min <= 1e-12:
        return {
            "status": "COLLINEAR_UNIDENTIFIABLE",
            "valid": False,
            "mu": mu,
            "sigma_min": 0.0,
            "kappa_2": float("inf"),
            "coeffs": np.zeros((2,), dtype=np.complex128),
            "residual_norm": y_norm,
            "residual_ratio": float("nan") if y_norm <= 1e-14 else 1.0,
            "minimax_error_radius": float("inf"),
        }

    kappa_2 = math.sqrt((1.0 + mu) / (1.0 - mu))
    Q, R = np.linalg.qr(U_cols, mode="reduced")
    qty = Q.conj().T @ y
    c_unit = np.linalg.solve(R, qty)
    y_hat = U_cols @ c_unit
    res_norm = float(np.linalg.norm(y - y_hat))
    res_ratio = float(res_norm / y_norm) if y_norm > 1e-14 else float("nan")

    # Rescale back to original columns D
    coeffs = np.array([c_unit[0] / n0, c_unit[1] / n1], dtype=np.complex128)
    err_rad = float(noise_bound_delta / sigma_min) if noise_bound_delta >= 0.0 else float("inf")

    return {
        "status": "SOLVED",
        "valid": True,
        "mu": mu,
        "sigma_min": sigma_min,
        "kappa_2": kappa_2,
        "coeffs": coeffs,
        "c_unit": c_unit,
        "residual_norm": res_norm,
        "residual_ratio": res_ratio,
        "minimax_error_radius": err_rad,
    }


def _stft_complex(x: np.ndarray, n_fft: int = 128, hop: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Centered Hann-windowed STFT with COLA synthesis window."""
    N = x.size
    win = np.hanning(n_fft).astype(np.float64)
    # Pad to cover all samples cleanly
    n_frames = max(1, 1 + (max(0, N - n_fft) + hop - 1) // hop)
    total = (n_frames - 1) * hop + n_fft
    xp = np.pad(x, (0, max(0, total - N)))
    idx = np.arange(n_frames)[:, None] * hop + np.arange(n_fft)[None, :]
    frames = xp[idx] * win[None, :]
    S = np.fft.fft(frames, axis=-1)  # [T, F]
    return S, win


def _istft_complex(S: np.ndarray, win: np.ndarray, hop: int, target_len: int) -> np.ndarray:
    """Weighted overlap-add (WOLA) iSTFT."""
    T, n_fft = S.shape
    total = (T - 1) * hop + n_fft
    out = np.zeros((total,), dtype=np.complex128)
    wsum = np.zeros((total,), dtype=np.float64)
    frames = np.fft.ifft(S, axis=-1)
    w2 = win * win
    for t in range(T):
        s0 = t * hop
        out[s0 : s0 + n_fft] += frames[t] * win
        wsum[s0 : s0 + n_fft] += w2
    safe = wsum > 1e-12
    out[safe] /= wsum[safe]
    return out[:target_len]


def _try_chirp_vs_stationary_separation(x: np.ndarray) -> dict[str, Any] | None:
    """Regime I-A: Dechirp-Radon separation for colliding linear chirp + stationary signal (O(N log N)).

    Tests a coarse-to-fine grid of chirp rates `mu_c` (cycles / sample^2). If dechirping concentrates
    energy into a sharp spectral peak (high peak-to-median gain) while leaving significant residual
    stationary energy, peels the chirp cleanly in the dechirped frequency domain.
    """
    N = x.size
    if N < 256:
        return None
    t = np.arange(N, dtype=np.float64) - 0.5 * (N - 1)
    t2 = t * t
    E_tot = float(np.sum(np.abs(x) ** 2))
    if E_tot <= 1e-24:
        return None

    # O(N log N) Lag-Product Quadratic Phase Function (CPF) chirp-rate estimator:
    # For s(t) = exp(i*pi*sl*t^2 + i*2pi*f0*t), y_L[n] = x[n+L]*conj(x[n]) has a sharp tone at nu = sl*L,
    # while ALL stationary tones collapse to DC (nu = 0) and cross-terms spread flat!
    min_slope = 0.03 / N
    cand_slopes: list[float] = []
    for L in (max(16, N // 4), max(16, N // 16)):
        if L >= N - 16:
            continue
        y_lag = x[L:] * np.conj(x[:-L])
        M = y_lag.size
        win_m = np.hanning(M)
        Y_f = np.abs(np.fft.fft(y_lag * win_m)) ** 2
        freqs_m = np.fft.fftfreq(M)
        # Mask out DC (stationary tones) and tiny near-zero slopes
        valid_mask = np.abs(freqs_m) >= max(min_slope * L, 2.5 / M)
        if not np.any(valid_mask):
            continue
        Y_masked = np.where(valid_mask, Y_f, 0.0)
        pk_m = int(np.argmax(Y_masked))
        med_m = max(float(np.median(Y_f[valid_mask])), 1e-24)
        if float(Y_masked[pk_m]) / med_m >= max(20.0, 2.5 * math.log(max(M, 16))):
            cand_slopes.append(float(freqs_m[pk_m]) / float(L))

    if not cand_slopes:
        return None

    # Fine coherent dechirp refinement at exact Rayleigh resolution (~1 / N^2) around each CPF peak
    best_slope = 0.0
    best_ratio = 0.0
    best_p2m = 0.0
    best_bin = 0
    for sl0 in cand_slopes:
        fine_slopes = np.linspace(sl0 - 6.0 / (N * N), sl0 + 6.0 / (N * N), 25)
        for sl in fine_slopes:
            if abs(sl) < min_slope:
                continue
            xd = x * np.exp(-1j * math.pi * sl * t2)
            Fd = np.abs(np.fft.fft(xd)) ** 2
            pk_idx = int(np.argmax(Fd))
            pk_val = float(Fd[pk_idx])
            ratio = pk_val / (E_tot * N)  # Parseval: sum(Fd) == N * E_tot
            if ratio > best_ratio:
                best_ratio = ratio
                best_slope = float(sl)
                best_bin = pk_idx
                best_p2m = pk_val / max(float(np.median(Fd)), 1e-24)

    # Require genuine dechirp concentration peak above white-noise extreme-value floor
    p2m_thresh = max(45.0, 4.5 * math.log(max(N, 16)))
    if best_ratio < 0.12 or best_p2m < p2m_thresh:
        return None

    # Extract narrow dechirped band around peak bin (flat-top core +/-2 + cosine taper) and re-chirp
    dechirp_phasor = np.exp(-1j * math.pi * best_slope * t2)
    Xd = np.fft.fft(x * dechirp_phasor)
    mask = np.zeros((N,), dtype=np.float64)
    core = 2
    taper = max(3, int(round(N * 0.002)))
    for d in range(-(core + taper), core + taper + 1):
        ad = abs(d)
        if ad <= core:
            mask[(best_bin + d) % N] = 1.0
        else:
            mask[(best_bin + d) % N] = 0.5 * (1.0 + math.cos(math.pi * (ad - core) / float(taper + 1)))
    s1_hat = np.fft.ifft(Xd * mask) * dechirp_phasor.conj()
    s2_hat = x - s1_hat

    e1 = float(np.sum(np.abs(s1_hat) ** 2))
    e2 = float(np.sum(np.abs(s2_hat) ** 2))
    sec_share = min(e1, e2) / E_tot
    if sec_share < 0.08 or e1 <= 1e-24:
        return None

    # Verify extracted s1_hat is genuinely chirped (far more concentrated in dechirped domain than stationary FFT!)
    F_s1_stat = np.abs(np.fft.fft(s1_hat)) ** 2
    F_s1_dech = np.abs(Xd * mask) ** 2
    stat_conc_s1 = float(np.max(F_s1_stat)) / max(e1 * N, 1e-24)
    dech_conc_s1 = float(np.max(F_s1_dech)) / max(e1 * N, 1e-24)
    chirp_gain = dech_conc_s1 / max(stat_conc_s1, 1e-6)
    if chirp_gain < 2.5:
        return None

    # Certify orthogonality / conditioning via exact two-column QR on normalized (s1_hat, s2_hat)!
    qr = solve_two_column_qr_certified(np.column_stack([s1_hat, s2_hat]), x)
    return {
        "mode": "DECHIRP_PEEL",
        "s1_hat": s1_hat,
        "s2_hat": s2_hat,
        "mu_tf": float(qr["mu"]),
        "sigma_min": float(qr["sigma_min"]),
        "kappa_2": float(qr["kappa_2"]),
        "residual_ratio": float(qr["residual_ratio"]),
        "sec_energy_share": float(sec_share),
        "chirp_dechirp_gain": float(min(math.log1p(chirp_gain) / math.log1p(50.0), 1.0)),
    }


def _try_tf_cluster_separation(x: np.ndarray, *, n_fft: int = 128, hop: int = 64) -> dict[str, Any] | None:
    """Regime I-B: O(N log N) STFT Wiener soft-mask separation on disjoint or bimodal TF support.

    Finds the top-2 distinct time-frequency energy clusters (or spectral peaks separated by >= 2 bins),
    builds smooth Wiener masks M1, M2, and certifies conditioning via exact `mu_tf = <M1, M2>/(||M1||||M2||)`
    and two-column QR on the reconstructed waveforms.
    """
    N = x.size
    S, win = _stft_complex(x, n_fft=n_fft, hop=hop)  # [T, F]
    P_tf = np.abs(S) ** 2  # [T, F]
    E_tot = float(np.sum(P_tf))
    if E_tot <= 1e-24:
        return None

    # Marginal frequency PSD (fftshifted for continuous frequency geometry)
    P_f = np.mean(P_tf, axis=0)  # [F]
    p_max = float(np.max(P_f))
    p_med = float(np.median(P_f))

    # Locate spectral local maxima with prominence above noise floor
    peaks = []
    for f in range(n_fft):
        fl = (f - 1) % n_fft
        fr = (f + 1) % n_fft
        if P_f[f] >= P_f[fl] and P_f[f] >= P_f[fr] and P_f[f] >= max(3.5 * p_med, 0.12 * p_max):
            peaks.append((float(P_f[f]), f))
    peaks.sort(reverse=True)

    # Pick two peaks separated circularly by at least 4 bins and with a genuine valley between them
    chosen = None
    if len(peaks) >= 2:
        p0_val, f0 = peaks[0]
        for p1_val, f1 in peaks[1:]:
            dist = min((f1 - f0) % n_fft, (f0 - f1) % n_fft)
            if dist < 4:
                continue
            # Check valley depth along shorter arc
            if (f1 - f0) % n_fft <= n_fft // 2:
                arc = [(f0 + d) % n_fft for d in range(1, (f1 - f0) % n_fft)]
            else:
                arc = [(f1 + d) % n_fft for d in range(1, (f0 - f1) % n_fft)]
            valley = float(np.min(P_f[arc])) if arc else min(p0_val, p1_val)
            if valley <= 0.45 * min(p0_val, p1_val):
                chosen = (f0, f1, valley / max(min(p0_val, p1_val), 1e-18))
                break

    if chosen is None:
        return None

    f0, f1, valley_ratio = chosen
    # Smooth frequency-distance Wiener masks around (f0, f1)
    freqs = np.arange(n_fft)
    d0 = np.minimum((freqs - f0) % n_fft, (f0 - freqs) % n_fft).astype(np.float64)
    d1 = np.minimum((freqs - f1) % n_fft, (f1 - freqs) % n_fft).astype(np.float64)
    sep_bw = max(2.0, 0.35 * min((f1 - f0) % n_fft, (f0 - f1) % n_fft))
    w0 = np.exp(-0.5 * (d0 / sep_bw) ** 2)
    w1 = np.exp(-0.5 * (d1 / sep_bw) ** 2)
    wsum = w0 + w1 + 1e-12
    M1 = np.broadcast_to((w0 / wsum)[None, :], S.shape)
    M2 = np.broadcast_to((w1 / wsum)[None, :], S.shape)

    # Energy-weighted mask collinearity mu_tf
    E1_tf = P_tf * M1
    E2_tf = P_tf * M2
    n1 = float(np.linalg.norm(E1_tf))
    n2 = float(np.linalg.norm(E2_tf))
    mu_tf = float(np.sum(E1_tf * E2_tf) / max(n1 * n2, 1e-18))

    s1_hat = _istft_complex(S * M1, win, hop, N)
    s2_hat = _istft_complex(S * M2, win, hop, N)
    e1 = float(np.sum(np.abs(s1_hat) ** 2))
    e2 = float(np.sum(np.abs(s2_hat) ** 2))
    et = float(np.sum(np.abs(x) ** 2))
    sec_share = min(e1, e2) / max(et, 1e-24)
    if sec_share < 0.08:
        return None

    qr = solve_two_column_qr_certified(np.column_stack([s1_hat, s2_hat]), x)
    mu_eff = max(mu_tf, float(qr["mu"]))
    return {
        "mode": "TF_WIENER_BIMODAL",
        "s1_hat": s1_hat,
        "s2_hat": s2_hat,
        "mu_tf": mu_eff,
        "sigma_min": math.sqrt(max(0.0, 1.0 - mu_eff)),
        "kappa_2": math.sqrt((1.0 + mu_eff) / max(1.0 - mu_eff, 1e-12)),
        "residual_ratio": float(qr["residual_ratio"]),
        "sec_energy_share": float(sec_share),
        "spectral_bimodality": float(max(0.0, 1.0 - valley_ratio)),
    }


class OverlapTwoSourceSeparatorV40(nn.Module):
    """O(N log N) certified two-source overlap separation operator with formal ambiguity gate (v4.0 C3)."""

    def __init__(
        self,
        *,
        mu_max_cert: float = 0.72,
        sigma_min_cert: float = 0.50,
        residual_max_cert: float = 0.25,
        n_fft: int = 128,
        hop: int = 64,
    ) -> None:
        super().__init__()
        self.mu_max_cert = float(mu_max_cert)
        self.sigma_min_cert = float(sigma_min_cert)
        self.residual_max_cert = float(residual_max_cert)
        self.n_fft = int(n_fft)
        self.hop = int(hop)

    @torch.no_grad()
    def forward(
        self,
        raw_iq: torch.Tensor,
        *,
        overlap_hint: bool | torch.Tensor = False,
    ) -> dict[str, Any]:
        """Attempt certified two-source separation on `[B, N]` (or `[N]`) baseband IQ.

        Never fabricates two sources on identical-spectrum proper Gaussian mixtures or high-mu collisions!
        """
        with torch.autocast(device_type=raw_iq.device.type, enabled=False):
            single = raw_iq.ndim == 1
            x_iq = raw_iq.unsqueeze(0) if single else raw_iq
            if not torch.is_complex(x_iq):
                x_iq = (
                    torch.complex(x_iq[..., 0].float(), x_iq[..., 1].float())
                    if x_iq.shape[-1] == 2
                    else x_iq.float().to(torch.complex64)
                )
            else:
                x_iq = x_iq.to(torch.complex64)

            if not (torch.isfinite(x_iq.real).all() and torch.isfinite(x_iq.imag).all()):
                raise ValueError("Input IQ contains non-finite NaN/Inf values")

            device = x_iq.device
            B_sz, N = x_iq.shape
            arr = x_iq.detach().resolve_conj().cpu().numpy()

        if isinstance(overlap_hint, torch.Tensor):
            hints = [bool(v) for v in overlap_hint.reshape(-1).tolist()]
        else:
            hints = [bool(overlap_hint)] * B_sz

        s1_out = np.zeros((B_sz, N), dtype=np.complex64)
        s2_out = np.zeros((B_sz, N), dtype=np.complex64)
        certs = []
        teles = []

        for b in range(B_sz):
            z = arr[b].astype(np.complex128)
            z = z - np.mean(z)
            p2 = float(np.mean(np.abs(z) ** 2))
            if p2 <= 1e-18:
                status: Literal["RESOLVED_2SRC", "OVERLAP_UNIDENTIFIABLE", "SINGLE_OR_MISMATCH"] = "SINGLE_OR_MISMATCH"
                certs.append([0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                teles.append({"sep_status": status, "mode": "ZERO_SIGNAL"})
                continue

            # Compute circular 4th cumulant excess |C42 / P^2| (0 for any Gaussian mixture!)
            m42 = float(np.mean(np.abs(z) ** 4))
            c20 = complex(np.mean(z * z))
            c42_norm = abs(m42 - abs(c20) ** 2 - 2.0 * p2 * p2) / (p2 * p2)

            # Try Regime I-A (dechirp peel) then Regime I-B (TF bimodal cluster)
            cand_a = _try_chirp_vs_stationary_separation(z)
            cand_b = _try_tf_cluster_separation(z, n_fft=self.n_fft, hop=self.hop)

            cand = None
            if cand_a is not None and cand_b is not None:
                cand = cand_a if cand_a["sigma_min"] >= cand_b["sigma_min"] else cand_b
            elif cand_a is not None:
                cand = cand_a
            elif cand_b is not None:
                cand = cand_b

            if (
                cand is not None
                and cand["mu_tf"] <= self.mu_max_cert
                and cand["sigma_min"] >= self.sigma_min_cert
                and cand["residual_ratio"] <= self.residual_max_cert
            ):
                status = "RESOLVED_2SRC"
                s1_out[b] = cand["s1_hat"].astype(np.complex64)
                s2_out[b] = cand["s2_hat"].astype(np.complex64)
                mu_v = float(cand["mu_tf"])
                smin_v = float(cand["sigma_min"])
                cond_v = float(min(math.log1p(cand["kappa_2"]) / math.log1p(20.0), 1.0))
                res_v = float(min(cand["residual_ratio"], 1.0))
                sec_v = float(cand["sec_energy_share"])
                ch_g = float(cand.get("chirp_dechirp_gain", 0.0))
                bi_g = float(cand.get("spectral_bimodality", 0.0))
                conf = float(np.clip(smin_v * (1.0 - res_v), 0.0, 1.0))
                certs.append([1.0, 0.0, 0.0, mu_v, smin_v, cond_v, res_v, sec_v, ch_g, bi_g, float(min(c42_norm, 2.0) / 2.0), conf])
                teles.append({
                    "sep_status": status,
                    "mode": cand["mode"],
                    "mu_tf": round(mu_v, 4),
                    "sigma_min": round(smin_v, 4),
                    "kappa_2": round(float(cand["kappa_2"]), 4),
                    "residual_ratio": round(res_v, 4),
                    "sec_energy_share": round(sec_v, 4),
                    "c42_norm_excess": round(c42_norm, 4),
                })
            else:
                # If overlap was flagged upstream OR a candidate collision failed conditioning certification
                is_ambig = bool(hints[b] or (cand is not None))
                status = "OVERLAP_UNIDENTIFIABLE" if is_ambig else "SINGLE_OR_MISMATCH"
                mu_v = float(cand["mu_tf"]) if cand is not None else 1.0
                smin_v = float(cand["sigma_min"]) if cand is not None else 0.0
                cond_v = 1.0 if cand is None else float(min(math.log1p(cand["kappa_2"]) / math.log1p(20.0), 1.0))
                res_v = float(min(cand["residual_ratio"], 1.0)) if cand is not None else 1.0
                certs.append([
                    0.0,
                    1.0 if status == "OVERLAP_UNIDENTIFIABLE" else 0.0,
                    1.0 if status == "SINGLE_OR_MISMATCH" else 0.0,
                    mu_v,
                    smin_v,
                    cond_v,
                    res_v,
                    float(cand["sec_energy_share"]) if cand is not None else 0.0,
                    float(cand.get("chirp_dechirp_gain", 0.0)) if cand is not None else 0.0,
                    float(cand.get("spectral_bimodality", 0.0)) if cand is not None else 0.0,
                    float(min(c42_norm, 2.0) / 2.0),
                    0.0,
                ])
                teles.append({
                    "sep_status": status,
                    "mode": "UNIDENTIFIABLE_COLLISION" if status == "OVERLAP_UNIDENTIFIABLE" else "SINGLE_SOURCE",
                    "mu_tf": round(mu_v, 4),
                    "sigma_min": round(smin_v, 4),
                    "c42_norm_excess": round(c42_norm, 4),
                })

        s1_t = torch.from_numpy(s1_out).to(device)
        s2_t = torch.from_numpy(s2_out).to(device)
        cert_t = torch.tensor(certs, dtype=torch.float32, device=device)
        return {
            "s1_hat": s1_t.squeeze(0) if single else s1_t,
            "s2_hat": s2_t.squeeze(0) if single else s2_t,
            "sep_cert_feats": cert_t.squeeze(0) if single else cert_t,
            "telemetry": teles[0] if single else teles,
        }
