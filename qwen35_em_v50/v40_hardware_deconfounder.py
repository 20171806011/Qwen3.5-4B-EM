"""Qwen3.5-4B-EM v4.0 Construction C2: Hardware-Deconfounded Spectral Coherence,
Non-Destructive Widely-Linear I/Q Imbalance Diagnostics & Quantization-Certified Cumulant Gate.

Grounded strictly in Dot #94 (Pillar C) and Dot #95 (Construction C2):
  1. AGC-Exact Scale-Invariant Normalized Spectral Coherence (C2.1 & C2.2):
     Uses scale-equivariant relative denominator floor `eps_rel = rho * median(PSD)` so global
     scaling `x -> c * exp(i phi) * x` cancels identically (no fixed absolute-epsilon bias).
     Computes BOTH rectangular-block aligned cyclic coherence (minimizing window/filter
     non-commutation noted in Dot #95 C2.2) AND Welch-smoothed passband cyclic coherence,
     strictly masked to active passband bins to prevent out-of-band noise division.
  2. Non-Destructive Widely-Linear I/Q Imbalance Diagnostic (C2.3):
     Measures circularity `|E[z^2]| / E[|z|^2]` and broadband mirror conjugate coherence
     `|E[Z(f) Z(-f)]| / sqrt(E|Z(f)|^2 E|Z(-f)|^2)`, comparing against the proper-source
     imbalance ceiling `2|t|/(1+|t|^2) <= 0.2934` (`|t| <= 0.15`) without destructively
     corrupting intrinsically non-circular real modulations (BPSK / OOK / ASK).
  3. Deterministic Quantization & Ratio Uncertainty Certificate (C2.4):
     Uses exact Stirling-Möbius cumulant amplification constants `T_2 = 2, T_4 = 26, T_6 = 1082`:
       b_p = T_p * ((Q + eps)^p - Q^p),  eps = delta_step / sqrt(2),
       B_p = b_p / m^{p/2} + |A_hat| * (p/2) * b_2 / m^{p/2 + 1},   m = P_hat - b_2 > 0,
     producing certified confidence weights `w_cum4, w_cum6 in [0, 1]` that automatically
     down-weight uncertified higher-order cumulants on 8-bit RTL-SDR `.cu8` or clipped captures.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

# Exact Stirling-Möbius cumulant amplification constants (verified in Dot #94 & Dot #95)
STIRLING_T2: float = 2.0
STIRLING_T4: float = 26.0
STIRLING_T6: float = 1082.0

DECONF_V4_FEATURE_NAMES: tuple[str, ...] = (
    # Passband LTI-normalized cyclic spectral coherence (rectangular-block & Welch)
    "coh_rect_max_nonconj",
    "coh_rect_max_conj",
    "coh_rect_mean_top4",
    "coh_rect_alpha_peak_norm",
    "coh_welch_max_nonconj",
    "coh_welch_max_conj",
    "coh_welch_passband_frac",
    "coh_welch_spectral_flatness_pb",
    # Passband normalized log-PSD shape (invariant to global gain & flat shift; tracks rolloff)
    "pb_bw_frac_3db",
    "pb_bw_frac_10db",
    "pb_shape_factor_10_3",
    "pb_centroid_odd",
    "pb_skew_odd",
    "pb_kurtosis_log",
    "pb_peak_to_median_db_scaled",
    "pb_multi_peak_count_norm",
    # Non-destructive widely-linear I/Q imbalance & circularity diagnostics
    "wl_circularity_mag",
    "wl_mirror_coh_mean",
    "wl_mirror_coh_max",
    "wl_mirror_phase_std",
    "wl_proper_imbalance_compat",
    "wl_intrinsic_noncirc_flag",
    # Deterministic quantization & cumulant margin certificate (C2.4)
    "quant_eff_bits_norm",
    "quant_overload_frac",
    "quant_b4_log",
    "quant_b6_log",
    "quant_w_cum4",
    "quant_w_cum6",
)
D_DECONF_V4: int = len(DECONF_V4_FEATURE_NAMES)  # 28
DECONF_V4_ODD_MASK: tuple[bool, ...] = tuple(
    name in ("pb_centroid_odd", "pb_skew_odd") for name in DECONF_V4_FEATURE_NAMES
)


def estimate_effective_quantization_proxy(iq_1d: np.ndarray) -> dict[str, float]:
    """Observable finite-record quantization proxy (strictly R_+ scale-invariant!).

    Note (Dot #95 C2.4): Observed unique-level spacings are an observable diagnostic proxy,
    not an unconditional ADC certificate. We normalize by peak amplitude `Q` so that scaling
    `x -> c * x` leaves `delta_over_q` and `eff_bits` invariant!
    """
    re = np.asarray(iq_1d.real, dtype=np.float64)
    im = np.asarray(iq_1d.imag, dtype=np.float64)
    mag = np.sqrt(re * re + im * im)
    Q = float(np.max(mag)) if mag.size else 0.0
    if Q <= 1e-12:
        return {
            "Q": 0.0,
            "delta_step": 0.0,
            "delta_over_q": 0.0,
            "eff_bits": 0.0,
            "overload_frac": 0.0,
        }

    # Normalize real/imag components by Q to guarantee exact R_+ invariance
    vals = np.concatenate([re / Q, im / Q])
    # Quantize to 6 decimals to merge float32 rounding noise without destroying 12-bit steps
    uniq = np.unique(np.round(vals, 6))
    n_uniq = int(uniq.size)
    if n_uniq <= 2:
        delta_norm = 1.0
    else:
        diffs = np.diff(uniq)
        pos_diffs = diffs[diffs > 1e-5]
        if pos_diffs.size == 0:
            delta_norm = 1e-6
        else:
            # 10th percentile positive spacing approximates the quantization step cleanly even with missing bins
            delta_norm = float(np.percentile(pos_diffs, 10))
            # If sample is effectively continuous float32 (many unique values), bound by 2^-23
            if n_uniq > 6000:
                delta_norm = min(delta_norm, 2.0 ** -20)

    # Effective bit-depth proxy across [-Q, +Q] span (2.0 normalized)
    eff_bits = float(np.clip(math.log2(max(2.0 / max(delta_norm, 1e-7), 1.0)), 1.0, 24.0))
    # Clipping / overload indicator: only flag genuine continuous-waveform ADC rail saturation
    # (when n_uniq > 16 so discrete PSK/BPSK constellations are not mistaken for ADC clipping!)
    max_re = float(np.max(np.abs(re)))
    max_im = float(np.max(np.abs(im)))
    if n_uniq > 16 and max_re > 1e-12 and max_im > 1e-12:
        rail_re = float(np.mean(np.abs(re) >= 0.999 * max_re))
        rail_im = float(np.mean(np.abs(im) >= 0.999 * max_im))
        overload_frac = max(rail_re, rail_im)
        overload_excess = max(0.0, overload_frac - max(4.0 / max(re.size, 1), 0.01))
    else:
        overload_excess = 0.0

    return {
        "Q": Q,
        "delta_step": delta_norm * Q,
        "delta_over_q": delta_norm,
        "eff_bits": eff_bits,
        "overload_frac": float(min(overload_excess * 10.0, 1.0)),
    }


def certify_quantization_cumulant_bounds(
    iq_1d: np.ndarray,
    *,
    delta_step: float | None = None,
    tol_c4: float = 0.25,
    tol_c6: float = 1.0,
) -> dict[str, Any]:
    """Exact Dot #94 C4 / Dot #95 C2.4 deterministic quantization cumulant perturbation certificate.

    Given known (or proxy) step `delta_step`, computes:
      eps = delta_step / sqrt(2)
      b_p = T_p * ((Q + eps)^p - Q^p),  p in {2, 4, 6}
      m   = P_hat - b_2
      B_p = b_p / m^{p/2} + |A_hat| * (p/2) * b_2 / m^{p/2 + 1}   (when m > 0)

    Note: All expressions scale homogeneously under `x -> c * x` when `delta_step` scales as `c`.
    """
    z = np.asarray(iq_1d, dtype=np.complex128)
    z = z - np.mean(z)
    prox = estimate_effective_quantization_proxy(z)
    Q = prox["Q"]
    if Q <= 1e-12:
        return {
            **prox,
            "P_hat": 0.0,
            "b2": 0.0,
            "b4": 0.0,
            "b6": 0.0,
            "B4": float("inf"),
            "B6": float("inf"),
            "cert_c4_ok": False,
            "cert_c6_ok": False,
            "w_cum4": 0.0,
            "w_cum6": 0.0,
        }

    step = float(delta_step) if delta_step is not None else prox["delta_step"]
    # Normalize by Q for numerical conditioning (exact scale invariance!)
    zn = z / Q
    eps = (step / Q) / math.sqrt(2.0)

    p2 = float(np.mean(np.abs(zn) ** 2))
    m42 = float(np.mean(np.abs(zn) ** 4))
    c20 = complex(np.mean(zn ** 2))
    # Empirical circular 4th cumulant C42 = E|z|^4 - |E[z^2]|^2 - 2 (E|z|^2)^2
    c42_hat = abs(m42 - abs(c20) ** 2 - 2.0 * p2 * p2)
    # Empirical 6th cumulant proxy magnitude |E|z|^6 - 9 E|z|^4 E|z|^2 + 12 (E|z|^2)^3|
    m63 = float(np.mean(np.abs(zn) ** 6))
    c63_hat = abs(m63 - 9.0 * m42 * p2 + 12.0 * (p2 ** 3))

    b2 = STIRLING_T2 * ((1.0 + eps) ** 2 - 1.0)
    b4 = STIRLING_T4 * ((1.0 + eps) ** 4 - 1.0)
    b6 = STIRLING_T6 * ((1.0 + eps) ** 6 - 1.0)

    m_denom = p2 - b2
    if m_denom <= 1e-12 or (delta_step is None and prox["overload_frac"] > 0.25):
        B4 = 1e6
        B6 = 1e6
        cert_c4_ok = False
        cert_c6_ok = False
    else:
        B4 = b4 / (m_denom ** 2) + c42_hat * 2.0 * b2 / (m_denom ** 3)
        B6 = b6 / (m_denom ** 3) + c63_hat * 3.0 * b2 / (m_denom ** 4)
        cert_c4_ok = bool(B4 <= tol_c4)
        cert_c6_ok = bool(B6 <= tol_c6)

    # Smooth bounded confidence weights in [0, 1]
    clip_pen = max(0.0, 1.0 - prox["overload_frac"])
    w_cum4 = float(clip_pen / (1.0 + (min(B4, 1e4) / max(tol_c4, 1e-6)) ** 2))
    w_cum6 = float(clip_pen / (1.0 + (min(B6, 1e4) / max(tol_c6, 1e-6)) ** 2))

    return {
        **prox,
        "P_hat": p2 * (Q * Q),
        "b2": b2,
        "b4": b4,
        "b6": b6,
        "B4": float(B4),
        "B6": float(B6),
        "cert_c4_ok": cert_c4_ok,
        "cert_c6_ok": cert_c6_ok,
        "w_cum4": w_cum4,
        "w_cum6": w_cum6,
    }


def diagnose_widely_linear_impropriety(
    iq_1d: np.ndarray,
    *,
    n_fft: int = 256,
    t_max_minor: float = 0.15,
) -> dict[str, float | str]:
    """Non-destructive widely-linear I/Q imbalance & circularity diagnostic (Dot #95 C2.3).

    Computes:
      - Time-domain circularity `|E[z^2]| / E[|z|^2]` (exact U(1) & R_+ invariant!)
      - Frequency-domain mirror conjugate coherence `|E[Z(f) Z(-f)]| / sqrt(E|Z(f)|^2 E|Z(-f)|^2)`
        across non-DC frequency bins with scale-equivariant relative floor.
      - Proper-source imbalance upper bound `2 * t_max / (1 + t_max^2)` (~0.2934 at `t_max=0.15`).

    Never mutates the waveform — reports `PROPER_BALANCED`, `MINOR_IMBALANCE_COMPATIBLE`,
    or `INTRINSIC_NONCIRCULAR_OR_SEVERE` so BPSK/OOK/ASK are preserved intact.
    """
    z = np.asarray(iq_1d, dtype=np.complex128)
    z = z - np.mean(z)
    p = float(np.mean(np.abs(z) ** 2))
    if p <= 1e-18 or z.size < n_fft:
        return {
            "circularity_mag": 0.0,
            "mirror_coh_mean": 0.0,
            "mirror_coh_max": 0.0,
            "mirror_phase_std": 0.0,
            "proper_imbalance_compat": 0.0,
            "intrinsic_noncirc_flag": 0.0,
            "verdict": "UNDEFINED_ZERO",
        }

    circ_mag = float(abs(np.mean(z * z)) / p)

    # Non-overlapping rectangular blocks of length n_fft for mirror conjugate coherence
    n_blk = z.size // n_fft
    if n_blk < 2:
        return {
            "circularity_mag": circ_mag,
            "mirror_coh_mean": 0.0,
            "mirror_coh_max": 0.0,
            "mirror_phase_std": 0.0,
            "proper_imbalance_compat": 1.0 if circ_mag <= 2.0 * t_max_minor / (1.0 + t_max_minor ** 2) else 0.0,
            "intrinsic_noncirc_flag": 1.0 if circ_mag > 0.65 else 0.0,
            "verdict": "INSUFFICIENT_BLOCKS",
        }

    Z = np.fft.fft(z[: n_blk * n_fft].reshape(n_blk, n_fft), axis=-1)  # [L, K]
    # Mirror bin of k is (-k) mod K
    k_idx = np.arange(1, n_fft // 2)  # exclude DC (0) and Nyquist (K/2)
    Z_pos = Z[:, k_idx]
    Z_neg = Z[:, (-k_idx) % n_fft]

    P_pos = np.mean(np.abs(Z_pos) ** 2, axis=0)
    P_neg = np.mean(np.abs(Z_neg) ** 2, axis=0)
    S_conj = np.mean(Z_pos * Z_neg, axis=0)

    # Scale-equivariant relative floor (exact R_+ invariance!)
    psd_med = float(np.median(np.concatenate([P_pos, P_neg])))
    eps_rel = 1e-3 * max(psd_med, 1e-30 * p)
    denom = np.sqrt(P_pos * P_neg) + eps_rel
    coh_vec = np.abs(S_conj) / denom

    # Restrict to bins with active power on at least one mirror side
    active = (P_pos > 0.5 * psd_med) | (P_neg > 0.5 * psd_med)
    if np.any(active):
        coh_act = coh_vec[active]
        ph_act = np.angle(S_conj[active])
        # Circular dispersion of mirror phase across active bins: low std => constant receiver t = b/conj(a)
        R_ph = float(abs(np.mean(np.exp(1j * ph_act))))
        mirror_phase_std = float(math.sqrt(max(0.0, -2.0 * math.log(max(R_ph, 1e-6)))))
        mirror_phase_std_norm = float(min(mirror_phase_std / math.pi, 1.0))
        mirror_coh_mean = float(np.mean(coh_act))
        mirror_coh_max = float(np.max(coh_act))
    else:
        mirror_coh_mean = 0.0
        mirror_coh_max = 0.0
        mirror_phase_std_norm = 1.0

    # Proper-source bound at |t| <= t_max_minor (Dot #95 C2.3: 0.2934 at 0.15)
    t_ceil = 2.0 * t_max_minor / (1.0 + t_max_minor ** 2)
    if circ_mag < 0.06 and mirror_coh_mean < 0.15:
        verdict = "PROPER_BALANCED"
        compat = 1.0
        noncirc = 0.0
    elif circ_mag <= t_ceil:
        verdict = "MINOR_IMBALANCE_COMPATIBLE"
        compat = 1.0
        noncirc = 0.0
    else:
        verdict = "INTRINSIC_NONCIRCULAR_OR_SEVERE"
        compat = 0.0
        noncirc = 1.0

    return {
        "circularity_mag": float(min(circ_mag, 1.0)),
        "mirror_coh_mean": float(min(mirror_coh_mean, 1.0)),
        "mirror_coh_max": float(min(mirror_coh_max, 1.0)),
        "mirror_phase_std": mirror_phase_std_norm,
        "proper_imbalance_compat": compat,
        "intrinsic_noncirc_flag": noncirc,
        "verdict": verdict,
    }


def _cyclic_spectral_coherence_block(
    z: np.ndarray,
    *,
    n_fft: int,
    use_hann: bool,
    rho_rel: float = 1e-4,
) -> dict[str, float]:
    """Compute AGC-exact, passband-masked normalized cyclic spectral coherence (Dot #95 C2.1-C2.2).

    Evaluates normalized cross-bin correlations across frequency shifts `d = 1 .. n_fft//2 - 1`:
      - Non-conjugate (ordinary cyclic spectrum): `|E[Z(f) conj(Z(f - d))]| / sqrt(P(f) P(f - d) + eps_rel)`
      - Conjugate cyclic spectrum:                `|E[Z(f) Z(d - f)]| / sqrt(P(f) P(d - f) + eps_rel)`
    Strictly preserves exact R_+ scaling & U(1) global phase invariance because `eps_rel` scales
    proportionally to `median(P)^2` and only magnitudes enter the outputs.
    """
    N = z.size
    hop = n_fft if not use_hann else max(1, n_fft // 2)
    if N < n_fft:
        return {
            "max_nonconj": 0.0,
            "max_conj": 0.0,
            "mean_top4": 0.0,
            "alpha_peak_norm": 0.0,
            "passband_frac": 0.0,
            "pb_flatness": 0.0,
        }

    starts = np.arange(0, N - n_fft + 1, hop)
    if starts.size < 2:
        return {
            "max_nonconj": 0.0,
            "max_conj": 0.0,
            "mean_top4": 0.0,
            "alpha_peak_norm": 0.0,
            "passband_frac": 0.0,
            "pb_flatness": 0.0,
        }

    idx = starts[:, None] + np.arange(n_fft)[None, :]
    blocks = z[idx]  # [L, K]
    if use_hann:
        win = np.hanning(n_fft).astype(np.float64)
        blocks = blocks * win[None, :]

    Z = np.fft.fftshift(np.fft.fft(blocks, axis=-1), axes=-1)  # [L, K] centered around 0
    P = np.mean(np.abs(Z) ** 2, axis=0)  # [K]
    p_med = float(np.median(P))
    p_max = float(np.max(P))
    if p_max <= 1e-30:
        return {
            "max_nonconj": 0.0,
            "max_conj": 0.0,
            "mean_top4": 0.0,
            "alpha_peak_norm": 0.0,
            "passband_frac": 0.0,
            "pb_flatness": 0.0,
        }

    # Relative scale-equivariant floor (exact R_+ invariance!)
    ref_scale = max(p_med, 1e-6 * p_max)
    eps_rel = rho_rel * ref_scale

    # Active passband support mask (bins above noise-floor proxy; avoid dividing noise by noise)
    pb_thresh = max(2.0 * p_med, 0.02 * p_max)
    pb_mask = P >= pb_thresh
    if int(np.sum(pb_mask)) < 2:
        pb_mask = P >= 0.1 * p_max
    pb_frac = float(np.mean(pb_mask))
    pb_vals = P[pb_mask]
    pb_flat = float(np.exp(np.mean(np.log(np.maximum(pb_vals, 1e-30 * p_max)))) / max(float(np.mean(pb_vals)), 1e-30))

    # Normalized spectral covariance matrices:
    # M_nonconj[i, j] = |E[Z_i conj(Z_j)]| / (sqrt(P_i P_j) + eps_rel)
    # M_conj[i, j]    = |E[Z_i Z_j]|       / (sqrt(P_i P_j) + eps_rel)
    L = float(Z.shape[0])
    denom = np.sqrt(np.outer(P, P)) + eps_rel
    M_nc = np.abs((Z.T @ Z.conj()) / L) / denom
    M_cj = np.abs((Z.T @ Z) / L) / denom

    # Restrict strictly to active passband pairs & exclude trivial zero-cycle diagonal (i == j for nonconj)
    pair_mask = np.outer(pb_mask, pb_mask)
    np.fill_diagonal(M_nc, 0.0)
    M_nc_pb = M_nc * pair_mask
    M_cj_pb = M_cj * pair_mask

    # Peak non-conjugate cyclic coherence and its cycle offset |i - j| / K
    flat_idx = int(np.argmax(M_nc_pb))
    i_pk, j_pk = divmod(flat_idx, n_fft)
    max_nc = float(M_nc_pb[i_pk, j_pk])
    alpha_pk = abs(i_pk - j_pk) / float(n_fft)

    max_cj = float(np.max(M_cj_pb))
    # Top-4 distinct off-diagonal non-conj coherences (captures OFDM/comb multi-cycle structure)
    tri_vals = M_nc_pb[np.triu_indices(n_fft, k=1)]
    if tri_vals.size >= 4:
        top4 = float(np.mean(np.partition(tri_vals, -4)[-4:]))
    elif tri_vals.size > 0:
        top4 = float(np.mean(tri_vals))
    else:
        top4 = 0.0

    return {
        "max_nonconj": float(min(max_nc, 1.0)),
        "max_conj": float(min(max_cj, 1.0)),
        "mean_top4": float(min(top4, 1.0)),
        "alpha_peak_norm": float(alpha_pk),
        "passband_frac": pb_frac,
        "pb_flatness": float(min(pb_flat, 1.0)),
    }


def _passband_shape_features(z: np.ndarray, *, n_fft: int = 256) -> dict[str, float]:
    """Scale- & phase-invariant passband spectral shape descriptors with exact conjugation parity."""
    N = z.size
    if N < n_fft:
        return {
            "bw_3db": 0.0,
            "bw_10db": 0.0,
            "shape_10_3": 0.0,
            "centroid_odd": 0.0,
            "skew_odd": 0.0,
            "kurt_log": 0.0,
            "peak_to_med_scaled": 0.0,
            "multi_peak_norm": 0.0,
        }
    n_blk = max(1, N // n_fft)
    blocks = z[: n_blk * n_fft].reshape(n_blk, n_fft)
    win = np.hanning(n_fft).astype(np.float64)
    Z = np.fft.fftshift(np.fft.fft(blocks * win[None, :], axis=-1), axes=-1)
    P = np.mean(np.abs(Z) ** 2, axis=0)
    p_max = float(np.max(P))
    if p_max <= 1e-30:
        return {
            "bw_3db": 0.0,
            "bw_10db": 0.0,
            "shape_10_3": 0.0,
            "centroid_odd": 0.0,
            "skew_odd": 0.0,
            "kurt_log": 0.0,
            "peak_to_med_scaled": 0.0,
            "multi_peak_norm": 0.0,
        }

    # Exact conjugation-symmetric frequency grid in [-0.5, 0.5]
    # Note: fftshift on even N puts bin 0 at -0.5 (Nyquist, self-conjugate) and bins 1..N-1 symmetric around N/2!
    # Exclude bin 0 (Nyquist ambiguity) when computing exact odd moments so x -> conj(x) negates cleanly!
    P_sym = P[1:]  # length n_fft - 1, strictly symmetric around center!
    f_sym = np.linspace(-0.5 + 1.0 / n_fft, 0.5 - 1.0 / n_fft, n_fft - 1)
    p_sum = float(np.sum(P_sym))
    w = P_sym / max(p_sum, 1e-30)

    centroid = float(np.sum(w * f_sym))  # ODD under x -> conj(x)
    df = f_sym - centroid
    var = float(np.sum(w * df * df))
    sd = math.sqrt(max(var, 1e-12))
    skew = float(np.sum(w * (df ** 3)) / (sd ** 3))   # ODD under x -> conj(x)
    kurt = float(np.sum(w * (df ** 4)) / (sd ** 4))   # EVEN

    bw_3db = float(np.mean(P_sym >= 0.5 * p_max))
    bw_10db = float(np.mean(P_sym >= 0.1 * p_max))
    shape_10_3 = float(min(bw_10db / max(bw_3db, 1.0 / n_fft), 16.0) / 16.0)

    p_med = float(np.median(P_sym))
    p2m_db = 10.0 * math.log10(max(p_max / max(p_med, 1e-12 * p_max), 1.0))
    p2m_scaled = float(min(p2m_db, 40.0) / 40.0)

    # Count distinct local spectral peaks above 25% of max (separates multi-tone FSK/CW from single-lobe)
    is_pk = (P_sym[1:-1] > P_sym[:-2]) & (P_sym[1:-1] > P_sym[2:]) & (P_sym[1:-1] >= 0.25 * p_max)
    multi_pk = float(min(int(np.sum(is_pk)), 16) / 16.0)

    return {
        "bw_3db": bw_3db,
        "bw_10db": bw_10db,
        "shape_10_3": shape_10_3,
        "centroid_odd": float(np.clip(centroid * 2.0, -1.0, 1.0)),
        "skew_odd": float(np.tanh(skew / 3.0)),
        "kurt_log": float(math.log1p(max(kurt, 0.0)) / math.log1p(50.0)),
        "peak_to_med_scaled": p2m_scaled,
        "multi_peak_norm": multi_pk,
    }


class HardwareDeconfoundedSpectralCoherenceOp(nn.Module):
    """Zero-training L0 hardware-deconfounded spectral coherence & quantization gate operator (v4.0 C2)."""

    def __init__(self, *, n_fft_rect: int = 64, n_fft_welch: int = 128) -> None:
        super().__init__()
        self.n_fft_rect = int(n_fft_rect)
        self.n_fft_welch = int(n_fft_welch)

    @torch.no_grad()
    def forward(
        self,
        raw_iq: torch.Tensor,
        *,
        delta_step: float | None = None,
    ) -> dict[str, Any]:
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

            device = x_iq.device
            B_sz = x_iq.shape[0]
            arr = x_iq.detach().resolve_conj().cpu().numpy()

        feats_list = []
        tele_list = []
        w4_list = []
        w6_list = []

        for b in range(B_sz):
            z = arr[b].astype(np.complex128)
            if not (np.isfinite(z.real).all() and np.isfinite(z.imag).all()):
                raise ValueError("Input IQ contains non-finite NaN/Inf values")
            z_zero = z - np.mean(z)
            # Rectangular-block cyclic coherence (exact diagonalization on periodic blocks; avoids Hann/filter commutator)
            c_rect = _cyclic_spectral_coherence_block(z_zero, n_fft=self.n_fft_rect, use_hann=False)
            c_welch = _cyclic_spectral_coherence_block(z_zero, n_fft=self.n_fft_welch, use_hann=True)
            pb = _passband_shape_features(z_zero, n_fft=min(256, max(64, self.n_fft_welch * 2)))
            wl = diagnose_widely_linear_impropriety(z_zero, n_fft=self.n_fft_welch)
            qc = certify_quantization_cumulant_bounds(z, delta_step=delta_step)

            vec = [
                c_rect["max_nonconj"],
                c_rect["max_conj"],
                c_rect["mean_top4"],
                c_rect["alpha_peak_norm"],
                c_welch["max_nonconj"],
                c_welch["max_conj"],
                c_welch["passband_frac"],
                c_welch["pb_flatness"],
                pb["bw_3db"],
                pb["bw_10db"],
                pb["shape_10_3"],
                pb["centroid_odd"],
                pb["skew_odd"],
                pb["kurt_log"],
                pb["peak_to_med_scaled"],
                pb["multi_peak_norm"],
                float(wl["circularity_mag"]),
                float(wl["mirror_coh_mean"]),
                float(wl["mirror_coh_max"]),
                float(wl["mirror_phase_std"]),
                float(wl["proper_imbalance_compat"]),
                float(wl["intrinsic_noncirc_flag"]),
                float(qc["eff_bits"] / 24.0),
                float(qc["overload_frac"]),
                float(math.log1p(min(qc["B4"], 1e4)) / math.log1p(1e4)),
                float(math.log1p(min(qc["B6"], 1e4)) / math.log1p(1e4)),
                float(qc["w_cum4"]),
                float(qc["w_cum6"]),
            ]
            feats_list.append(vec)
            w4_list.append(float(qc["w_cum4"]))
            w6_list.append(float(qc["w_cum6"]))
            tele_list.append(
                {
                    "quant_eff_bits": round(float(qc["eff_bits"]), 2),
                    "quant_B4": round(float(min(qc["B4"], 1e6)), 5),
                    "quant_B6": round(float(min(qc["B6"], 1e6)), 5),
                    "quant_cert_c4_ok": bool(qc["cert_c4_ok"]),
                    "quant_cert_c6_ok": bool(qc["cert_c6_ok"]),
                    "w_cum4": round(float(qc["w_cum4"]), 4),
                    "w_cum6": round(float(qc["w_cum6"]), 4),
                    "wl_verdict": str(wl["verdict"]),
                    "wl_circularity_mag": round(float(wl["circularity_mag"]), 4),
                    "coh_rect_max_nonconj": round(float(c_rect["max_nonconj"]), 4),
                    "coh_welch_max_nonconj": round(float(c_welch["max_nonconj"]), 4),
                }
            )

        feats = torch.tensor(feats_list, dtype=torch.float32, device=device)
        feats = torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
        w_cum4 = torch.tensor(w4_list, dtype=torch.float32, device=device)
        w_cum6 = torch.tensor(w6_list, dtype=torch.float32, device=device)
        return {
            "deconf_feats": feats.squeeze(0) if single else feats,
            "w_cum4": w_cum4.squeeze(0) if single else w_cum4,
            "w_cum6": w_cum6.squeeze(0) if single else w_cum6,
            "telemetry": tele_list[0] if single else tele_list,
        }
