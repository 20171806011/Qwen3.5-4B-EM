"""Zero-Training CPU Separability, Cross-Sample-Rate, Multi-ROI, & Protocol-OOD Benchmark.

Evaluates the L0 Universal Physical Invariant Suite (`UniversalEMInvariantExtractor`) and
`v2.2` Hermitian Gram/Vernier baseline (`Differentiable4SlotHermitianGramOp` +
`DifferentiableCrossGapVernierOp`) on:
  1. A deterministic controlled multi-protocol & multi-emitter synthetic suite across
     SNRs (`-5..+20 dB`), unknown sample-rate resampling (`1x`, `1.5x`, `2x`), blind residual
     CFO, labeled 2/3-emitter wideband mixtures, and AWGN/NULL/unseen-OOD controls.
  2. Cached real-world wild RF captures (`wild_rf_datasets.load_cached_wild_captures`),
     with CV splits strictly grouped by parent `capture_id` (zero window leakage).

All cross-f_s evaluations strictly partition out `RATE_COVARIANT_GLOBAL_NAMES`, and
protocol-level OOD calibration explicitly uses shrinkage Mahalanobis (`tilde_Sigma_c`)
and capture-level split-conformal sets logging independent capture counts `m_c`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .native_kernel import Differentiable4SlotHermitianGramOp, DifferentiableCrossGapVernierOp
from .universal_em_invariants import (
    CAF_FEATURE_NAMES,
    CUM_FEATURE_NAMES,
    D_CAF,
    D_CUM,
    D_HW,
    D_INST,
    D_ROI,
    HW_TF_FEATURE_NAMES,
    INST_FEATURE_NAMES,
    RATE_COVARIANT_GLOBAL_NAMES,
    UniversalEMInvariantExtractor,
)
from .waterfall_diagnostic import compute_waterfall_payload, export_waterfall_report
from .wild_rf_datasets import (
    build_wideband_composite_scene,
    iter_capture_windows,
    load_cached_wild_captures,
    resolve_wild_rf_cache_dir,
)

try:
    from sklearn.linear_model import LogisticRegression as _SklearnLogisticRegression
except Exception:  # pragma: no cover - pure NumPy fallback always active
    _SklearnLogisticRegression = None


GLOBAL_FEATURE_NAMES: tuple[str, ...] = (
    tuple(f"hw_{n}" for n in HW_TF_FEATURE_NAMES)
    + tuple(f"caf_{n}" for n in CAF_FEATURE_NAMES)
    + tuple(f"cum_{n}" for n in CUM_FEATURE_NAMES)
    + tuple(f"inst_{n}" for n in INST_FEATURE_NAMES)
)
RATE_INVARIANT_GLOBAL_MASK: np.ndarray = np.asarray(
    [name not in RATE_COVARIANT_GLOBAL_NAMES for name in GLOBAL_FEATURE_NAMES],
    dtype=bool,
)
HW_RATE_INVARIANT_MASK: np.ndarray = np.asarray(
    [f"hw_{n}" not in RATE_COVARIANT_GLOBAL_NAMES for n in HW_TF_FEATURE_NAMES],
    dtype=bool,
)
CAF_RATE_INVARIANT_MASK: np.ndarray = np.asarray(
    [f"caf_{n}" not in RATE_COVARIANT_GLOBAL_NAMES for n in CAF_FEATURE_NAMES],
    dtype=bool,
)
RATE_INVARIANT_GLOBAL_NAMES: tuple[str, ...] = tuple(
    name for name, keep in zip(GLOBAL_FEATURE_NAMES, RATE_INVARIANT_GLOBAL_MASK) if keep
)
RI_SPS_VALID_COL: int | None = (
    RATE_INVARIANT_GLOBAL_NAMES.index("cum_sps_valid")
    if "cum_sps_valid" in RATE_INVARIANT_GLOBAL_NAMES
    else None
)
RI_SUBSPACE_COLS: dict[str, np.ndarray] = {
    "all": np.arange(len(RATE_INVARIANT_GLOBAL_NAMES), dtype=np.int64),
    "hw": np.asarray([i for i, n in enumerate(RATE_INVARIANT_GLOBAL_NAMES) if n.startswith("hw_")], dtype=np.int64),
    "caf": np.asarray([i for i, n in enumerate(RATE_INVARIANT_GLOBAL_NAMES) if n.startswith("caf_")], dtype=np.int64),
    "cum": np.asarray([i for i, n in enumerate(RATE_INVARIANT_GLOBAL_NAMES) if n.startswith("cum_")], dtype=np.int64),
    "inst": np.asarray([i for i, n in enumerate(RATE_INVARIANT_GLOBAL_NAMES) if n.startswith("inst_")], dtype=np.int64),
    "cum_1sps": np.asarray(
        [i for i, n in enumerate(RATE_INVARIANT_GLOBAL_NAMES) if n.startswith("cum_") and "1sps" in n],
        dtype=np.int64,
    ),
}

CONTROLLED_PROTOCOLS: tuple[str, ...] = (
    "OFDM",
    "GFSK",
    "LORA_CSS",
    "OOK_ADSB",
    "FSK_2",
    "BPSK",
    "QPSK",
    "QAM16",
)
UNSEEN_OOD_PROTOCOLS: tuple[str, ...] = ("QAM64", "MSK", "FHSS_HOP")


# ---------------------------------------------------------------------------
# 1. Synthetic Signal & Controlled Multi-Emitter Suite Generator
# ---------------------------------------------------------------------------

def _rrc_taps(sps: int, beta: float = 0.35, span_syms: int = 6) -> np.ndarray:
    """Root-raised-cosine pulse shaping filter taps normalized to unit energy."""
    n_taps = int(span_syms * sps) + 1
    t = (np.arange(n_taps, dtype=np.float64) - 0.5 * (n_taps - 1)) / float(sps)
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = 1.0 + beta * (4.0 / math.pi - 1.0)
        elif abs(abs(4.0 * beta * ti) - 1.0) < 1e-8:
            h[i] = (beta / math.sqrt(2.0)) * (
                (1.0 + 2.0 / math.pi) * math.sin(math.pi / (4.0 * beta))
                + (1.0 - 2.0 / math.pi) * math.cos(math.pi / (4.0 * beta))
            )
        else:
            num = math.sin(math.pi * ti * (1.0 - beta)) + 4.0 * beta * ti * math.cos(math.pi * ti * (1.0 + beta))
            den = math.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
            h[i] = num / den
    h /= max(1e-12, float(np.sqrt(np.sum(h * h))))
    return h


def _pulse_shape_symbols(syms: np.ndarray, sps: int, out_len: int, beta: float = 0.35) -> np.ndarray:
    up = np.zeros((len(syms) * sps,), dtype=np.complex128)
    up[::sps] = syms
    taps = _rrc_taps(sps, beta=beta, span_syms=6)
    shaped = np.convolve(up, taps, mode="same")
    if len(shaped) < out_len:
        reps = int(math.ceil(out_len / max(1, len(shaped))))
        shaped = np.tile(shaped, reps)
    return shaped[:out_len]


def _resample_complex_bandlimited(x: np.ndarray, rate_scale: float, out_len: int) -> np.ndarray:
    """Bandlimited FFT interpolation for unknown sample-rate f_s' = rate_scale * f_s."""
    r = float(rate_scale)
    if abs(r - 1.0) < 1e-6:
        if len(x) >= out_len:
            return np.ascontiguousarray(x[:out_len], dtype=np.complex128)
        reps = int(math.ceil(out_len / max(1, len(x))))
        return np.tile(x, reps)[:out_len].astype(np.complex128, copy=False)

    margin_out = 64
    need_out = out_len + 2 * margin_out
    m_in = max(64, int(round(need_out / r)))
    # Ensure even length for symmetric frequency split
    if m_in % 2 == 1:
        m_in += 1
    n_out_tot = int(round(m_in * r))
    if n_out_tot % 2 == 1:
        n_out_tot += 1

    if len(x) < m_in:
        reps = int(math.ceil(m_in / max(1, len(x))))
        x_seg = np.tile(x, reps)[:m_in]
    else:
        x_seg = x[:m_in]

    spec = np.fft.fftshift(np.fft.fft(x_seg.astype(np.complex128, copy=False)))
    if n_out_tot >= m_in:
        pad_left = (n_out_tot - m_in) // 2
        pad_right = n_out_tot - m_in - pad_left
        spec_pad = np.pad(spec, (pad_left, pad_right), mode="constant")
        y = np.fft.ifft(np.fft.ifftshift(spec_pad)) * (float(n_out_tot) / float(m_in))
    else:
        trim_left = (m_in - n_out_tot) // 2
        spec_trim = spec[trim_left : trim_left + n_out_tot]
        y = np.fft.ifft(np.fft.ifftshift(spec_trim)) * (float(n_out_tot) / float(m_in))

    start = min(margin_out, max(0, len(y) - out_len))
    return np.ascontiguousarray(y[start : start + out_len], dtype=np.complex128)


def _generate_base_waveform(
    protocol: str,
    n_samples: int,
    rng: np.random.Generator,
    *,
    narrowband: bool = False,
) -> np.ndarray:
    """Generate clean base-rate (`1x`) synthetic complex baseband waveform for a protocol."""
    proto = protocol.upper()
    n_gen = max(n_samples + 256, 2048)

    if proto == "OFDM":
        n_fft = 64
        n_cp = 16
        sym_len = n_fft + n_cp
        n_syms = int(math.ceil(n_gen / sym_len)) + 2
        active_bins = list(range(-12, 0)) + list(range(1, 13)) if narrowband else (list(range(-20, 0)) + list(range(1, 21)))
        qpsk = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], dtype=np.complex128) / math.sqrt(2.0)
        blocks: list[np.ndarray] = []
        for _ in range(n_syms):
            freq_grid = np.zeros((n_fft,), dtype=np.complex128)
            vals = qpsk[rng.integers(0, 4, size=len(active_bins))]
            for b, v in zip(active_bins, vals):
                freq_grid[b % n_fft] = v
            t_sym = np.fft.ifft(freq_grid) * math.sqrt(n_fft)
            cp = t_sym[-n_cp:]
            blocks.append(np.concatenate([cp, t_sym]))
        sig = np.concatenate(blocks)[:n_gen]

    elif proto == "GFSK":
        sps = 14 if narrowband else 8
        n_syms = int(math.ceil(n_gen / sps)) + 8
        bits = rng.choice([-1.0, 1.0], size=n_syms)
        # Gaussian pulse filter (BT = 0.5)
        span = 3
        t_g = np.linspace(-span / 2.0, span / 2.0, span * sps + 1)
        alpha_g = math.sqrt(math.log(2.0) / 2.0) / 0.5
        g_taps = np.exp(-((math.pi * t_g / alpha_g) ** 2))
        g_taps /= np.sum(g_taps)
        up = np.repeat(bits, sps)
        freq_pulse = np.convolve(up, g_taps, mode="same")
        h_idx = 0.5
        dphi = math.pi * h_idx * freq_pulse / float(sps)
        phase = np.cumsum(dphi)
        sig = np.exp(1j * phase)[:n_gen]

    elif proto == "MSK":
        sps = 12 if narrowband else 8
        n_syms = int(math.ceil(n_gen / sps)) + 8
        bits = rng.choice([-1.0, 1.0], size=n_syms)
        up = np.repeat(bits, sps)
        dphi = math.pi * 0.5 * up / float(sps)
        sig = np.exp(1j * np.cumsum(dphi))[:n_gen]

    elif proto == "LORA_CSS":
        # Linear cyclic-shifted CSS chirps (up-chirp symbols + occasional down-chirp sync)
        sym_len = 256 if narrowband else 256
        bw = 0.14 if narrowband else 0.34
        n_syms = int(math.ceil(n_gen / sym_len)) + 2
        blocks = []
        t_vec = np.arange(sym_len, dtype=np.float64) / float(sym_len)
        for s_idx in range(n_syms):
            shift = float(rng.uniform(0.0, 1.0))
            sign = -1.0 if (s_idx % 8 == 0) else 1.0
            f_inst = sign * bw * (((t_vec + shift) % 1.0) - 0.5)
            phase = 2.0 * math.pi * np.cumsum(f_inst)
            blocks.append(np.exp(1j * phase))
        sig = np.concatenate(blocks)[:n_gen]

    elif proto == "OOK_ADSB":
        # Bursty Manchester / pulsed OOK packets separated by silent intervals
        sps = 12 if narrowband else 6
        sig = np.zeros((n_gen,), dtype=np.complex128)
        cursor = int(rng.integers(20, 80))
        while cursor + 120 * sps < n_gen:
            # Preamble + 48 Manchester bits -> ~112 half-bit slots
            frame_bits = [1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0]
            data_bits = rng.integers(0, 2, size=48).tolist()
            for b in data_bits:
                frame_bits.extend([1, 0] if b == 1 else [0, 1])
            for chip in frame_bits:
                if chip == 1 and cursor + sps <= n_gen:
                    sig[cursor : cursor + sps] = 1.0 + 0.0j
                cursor += sps
            # Silent gap between ADS-B squitters
            cursor += int(rng.integers(140 * sps, 300 * sps))

    elif proto == "FSK_2":
        sps = 16 if narrowband else 12
        n_syms = int(math.ceil(n_gen / sps)) + 6
        bits = rng.choice([-1.0, 1.0], size=n_syms)
        up = np.repeat(bits, sps)
        # Wide deviation (h ~ 2.0) -> strong spectral bimodality & distinct 2-tone valley
        df_cyc = (0.055 if narrowband else 0.11) * up
        phase = 2.0 * math.pi * np.cumsum(df_cyc)
        sig = np.exp(1j * phase)[:n_gen]

    elif proto == "BPSK":
        sps = 16 if narrowband else 8
        n_syms = int(math.ceil(n_gen / sps)) + 16
        syms = rng.choice([-1.0, 1.0], size=n_syms).astype(np.complex128)
        sig = _pulse_shape_symbols(syms, sps, n_gen, beta=0.35)

    elif proto == "QPSK":
        sps = 16 if narrowband else 8
        n_syms = int(math.ceil(n_gen / sps)) + 16
        const = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], dtype=np.complex128) / math.sqrt(2.0)
        syms = const[rng.integers(0, 4, size=n_syms)]
        sig = _pulse_shape_symbols(syms, sps, n_gen, beta=0.35)

    elif proto == "QAM16":
        sps = 16 if narrowband else 8
        n_syms = int(math.ceil(n_gen / sps)) + 16
        levels = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64)
        grid = np.array([a + 1j * b for a in levels for b in levels], dtype=np.complex128) / math.sqrt(10.0)
        syms = grid[rng.integers(0, 16, size=n_syms)]
        sig = _pulse_shape_symbols(syms, sps, n_gen, beta=0.35)

    elif proto == "QAM64":
        sps = 16 if narrowband else 8
        n_syms = int(math.ceil(n_gen / sps)) + 16
        levels = np.array([-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0], dtype=np.float64)
        grid = np.array([a + 1j * b for a in levels for b in levels], dtype=np.complex128) / math.sqrt(42.0)
        syms = grid[rng.integers(0, 64, size=n_syms)]
        sig = _pulse_shape_symbols(syms, sps, n_gen, beta=0.35)

    elif proto == "FHSS_HOP":
        # Fast frequency-hopping spread spectrum across 8 channels (unseen in known 8 classes)
        dwell = 256
        n_hops = int(math.ceil(n_gen / dwell)) + 1
        hop_freqs = np.linspace(-0.36, 0.36, 8)
        blocks = []
        for _ in range(n_hops):
            f_hop = float(rng.choice(hop_freqs))
            n_t = np.arange(dwell, dtype=np.float64)
            # Short DPSK payload inside each hop dwell
            syms = rng.choice([-1.0, 1.0], size=dwell // 16)
            base = np.repeat(syms, 16)
            blocks.append(base * np.exp(1j * 2.0 * math.pi * f_hop * n_t))
        sig = np.concatenate(blocks)[:n_gen]

    else:
        raise ValueError(f"Unknown synthetic protocol {protocol!r}")

    rms = float(np.sqrt(np.mean(sig.real * sig.real + sig.imag * sig.imag)))
    if rms > 1e-12:
        sig = sig / rms
    return sig


def _apply_channel_impairments(
    x: np.ndarray,
    *,
    snr_db: float,
    cfo_cycles: float,
    phi_rad: float,
    agc_gain: float,
    rng: np.random.Generator,
) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x.real * x.real + x.imag * x.imag)))
    u = x / max(1e-12, rms)
    n = np.arange(len(u), dtype=np.float64)
    rot = u * np.exp(1j * (phi_rad + 2.0 * math.pi * cfo_cycles * n))
    noise_pwr = 1.0 / (10.0 ** (float(snr_db) / 10.0))
    sigma = math.sqrt(0.5 * noise_pwr)
    w = sigma * (rng.standard_normal(len(u)) + 1j * rng.standard_normal(len(u)))
    return ((rot + w) * float(agc_gain)).astype(np.complex64)


def build_controlled_multiemitter_suite(
    *,
    seed: int = 42,
    window_len: int = 8192,
    snr_dbs: Sequence[float] = (-5.0, 0.0, 5.0, 10.0, 15.0, 20.0),
    rate_scales: Sequence[float] = (1.0, 1.5, 2.0),
    captures_per_condition: int = 2,
    cfo_max_cycles: float = 0.025,
) -> dict[str, Any]:
    """Build deterministic controlled multi-protocol + cross-f_s + wideband multi-emitter + OOD/noise suite."""
    rng = np.random.default_rng(int(seed))
    n_win = int(window_len)

    records: list[dict[str, Any]] = []
    cap_counter = 0

    # 1. Known 8-protocol single-emitter captures across SNRs, f_s scales, and blind residual CFO
    for proto in CONTROLLED_PROTOCOLS:
        for r_scale in rate_scales:
            for snr_db in snr_dbs:
                for rep in range(int(captures_per_condition)):
                    cap_id = f"ctrl_{proto.lower()}_r{r_scale:.1f}_snr{int(snr_db)}_{rep}"
                    base_need = int(math.ceil((n_win + 256) / float(r_scale))) + 256
                    x_base = _generate_base_waveform(proto, base_need, rng, narrowband=False)
                    x_res = _resample_complex_bandlimited(x_base, float(r_scale), n_win)
                    cfo = float(rng.uniform(-cfo_max_cycles, cfo_max_cycles))
                    phi = float(rng.uniform(-math.pi, math.pi))
                    agc = float(10.0 ** rng.uniform(-0.8, 0.8))
                    iq = _apply_channel_impairments(
                        x_res, snr_db=float(snr_db), cfo_cycles=cfo, phi_rad=phi, agc_gain=agc, rng=rng
                    )
                    records.append(
                        {
                            "capture_id": cap_id,
                            "protocol": proto,
                            "snr_db": float(snr_db),
                            "rate_scale": float(r_scale),
                            "cfo_cycles": cfo,
                            "iq": iq,
                            "group_split": f"{proto}_r{r_scale:.1f}_{rep}",
                        }
                    )
                    cap_counter += 1

    # 2. Labeled 2- and 3-emitter wideband composite mixtures
    wideband_specs: list[tuple[str, list[tuple[str, float, float, float]], float]] = [
        (
            "wb_3emit_ofdm_gfsk_lora",
            [("OFDM", -0.30, 0.0, 1.0), ("GFSK", 0.0, 0.0, 0.9), ("LORA_CSS", 0.30, 0.0, 1.0)],
            12.0,
        ),
        (
            "wb_3emit_bpsk_ook_lora",
            [("BPSK", -0.30, 0.0, 1.0), ("OOK_ADSB", 0.0, 0.10, 1.1), ("LORA_CSS", 0.30, 0.15, 0.95)],
            10.0,
        ),
        (
            "wb_2emit_fsk2_qpsk",
            [("FSK_2", -0.26, 0.0, 1.0), ("QPSK", 0.26, 0.0, 0.95)],
            10.0,
        ),
        (
            "wb_2emit_ofdm_qam16",
            [("OFDM", -0.25, 0.0, 1.0), ("QAM16", 0.25, 0.15, 1.0)],
            8.0,
        ),
    ]
    wb_len = max(16384, n_win)
    wideband_scenes: list[dict[str, Any]] = []
    for scene_name, comp_defs, snr_db in wideband_specs:
        comps: list[tuple[np.ndarray, float, float, float, str]] = []
        for c_proto, fc_norm, t_start, gain in comp_defs:
            # Upsample OFDM 2.5x so its occupied bandwidth fits cleanly inside 0.15 for disjoint multi-ROI test
            if c_proto == "OFDM":
                xb = _generate_base_waveform(c_proto, int(math.ceil(wb_len / 2.2)) + 256, rng, narrowband=True)
                comp_iq = _resample_complex_bandlimited(xb, 2.2, int(round(wb_len * (1.0 - t_start))))
            else:
                comp_iq = _generate_base_waveform(
                    c_proto, int(round(wb_len * (1.0 - t_start))), rng, narrowband=True
                )
            comps.append((comp_iq.astype(np.complex64), fc_norm, t_start, gain, c_proto))
        mix_iq, gt_boxes = build_wideband_composite_scene(
            comps,
            out_len=wb_len,
            noise_snr_db=snr_db,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        wideband_scenes.append(
            {
                "scene_id": scene_name,
                "snr_db": snr_db,
                "iq": mix_iq,
                "ground_truth_boxes": gt_boxes,
            }
        )

    # 3. Controls: NULL, AWGN (-5..+20 dB), and structured UNSEEN_OOD (QAM64, MSK)
    null_controls = [np.zeros((n_win,), dtype=np.complex64) for _ in range(4)]
    awgn_controls: list[dict[str, Any]] = []
    for snr_db in snr_dbs:
        for rep in range(3):
            scale = float(10.0 ** rng.uniform(-1.0, 1.0))
            w = (scale / math.sqrt(2.0)) * (
                rng.standard_normal(n_win) + 1j * rng.standard_normal(n_win)
            )
            awgn_controls.append({"snr_db": float(snr_db), "iq": w.astype(np.complex64)})

    ood_controls: list[dict[str, Any]] = []
    for ood_proto in UNSEEN_OOD_PROTOCOLS:
        for r_scale in rate_scales:
            for snr_db in (0.0, 5.0, 10.0, 15.0, 20.0):
                base_need = int(math.ceil((n_win + 256) / float(r_scale))) + 256
                x_base = _generate_base_waveform(ood_proto, base_need, rng, narrowband=False)
                x_res = _resample_complex_bandlimited(x_base, float(r_scale), n_win)
                cfo = float(rng.uniform(-cfo_max_cycles, cfo_max_cycles))
                phi = float(rng.uniform(-math.pi, math.pi))
                iq = _apply_channel_impairments(
                    x_res, snr_db=snr_db, cfo_cycles=cfo, phi_rad=phi, agc_gain=1.0, rng=rng
                )
                ood_controls.append(
                    {
                        "capture_id": f"ood_{ood_proto.lower()}_r{r_scale:.1f}_snr{int(snr_db)}",
                        "protocol": ood_proto,
                        "rate_scale": float(r_scale),
                        "snr_db": float(snr_db),
                        "iq": iq,
                    }
                )

    return {
        "records": records,
        "wideband_scenes": wideband_scenes,
        "null_controls": null_controls,
        "awgn_controls": awgn_controls,
        "ood_controls": ood_controls,
    }


# ---------------------------------------------------------------------------
# 2. Feature Extraction (6-Family Universal + v2.2 Baseline + CPU Latency)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _extract_v22_baseline_feats(
    windows: Sequence[np.ndarray],
    vernier_op: DifferentiableCrossGapVernierOp,
    gram4_op: Differentiable4SlotHermitianGramOp,
) -> np.ndarray:
    """Compute 112-d `v2.2` physical summary (`vernier_summary [10]` + `gram4_summary [102]`)."""
    if not windows:
        return np.zeros((0, 10 + Differentiable4SlotHermitianGramOp.OUT_DIM), dtype=np.float32)

    patch_len = 32
    rows: list[np.ndarray] = []
    with torch.autocast(device_type="cpu", enabled=False):
        for w in windows:
            arr = np.asarray(w, dtype=np.complex64).reshape(-1)
            n = int(arr.shape[0])
            pad_rem = (-n) % patch_len
            if pad_rem > 0:
                arr = np.pad(arr, (0, pad_rem))
            t = torch.from_numpy(arr).unsqueeze(0)  # [1, L]
            rms = torch.sqrt((t.real.pow(2) + t.imag.pow(2)).mean(dim=-1).clamp_min(0.0))
            is_null = rms <= 1e-9
            denom = torch.where(is_null, torch.ones_like(rms), rms).unsqueeze(-1)
            u = t / denom
            n_patches = int(u.shape[1]) // patch_len
            cr = u.real.reshape(1, n_patches, patch_len).to(torch.float32)
            ci = u.imag.reshape(1, n_patches, patch_len).to(torch.float32)
            span_mask = torch.ones((1, n_patches), dtype=torch.bool)
            v_out = vernier_op(cr, ci, span_mask, is_null)
            g_out = gram4_op(cr, ci, span_mask, is_null)
            vec = torch.cat((v_out["vernier_summary"], g_out["gram4_summary"]), dim=-1).squeeze(0)
            vec = torch.where(torch.isfinite(vec), vec, torch.zeros_like(vec))
            rows.append(vec.cpu().numpy().astype(np.float32))
    return np.stack(rows, axis=0)


@torch.no_grad()
def extract_feature_bundle(
    windows: Sequence[np.ndarray],
    *,
    extractor: UniversalEMInvariantExtractor | None = None,
    include_v22: bool = True,
    k_max_roi: int = 4,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Extract all universal feature families, optional v2.2 baseline, and telemetry."""
    ext = extractor if extractor is not None else UniversalEMInvariantExtractor()
    n_tot = len(windows)
    if n_tot == 0:
        return {
            "v22_only": np.zeros((0, 112), dtype=np.float32),
            "hw_tf": np.zeros((0, D_HW), dtype=np.float32),
            "caf": np.zeros((0, D_CAF), dtype=np.float32),
            "cum": np.zeros((0, D_CUM), dtype=np.float32),
            "inst": np.zeros((0, D_INST), dtype=np.float32),
            "hw_tf_rate_invariant": np.zeros((0, int(HW_RATE_INVARIANT_MASK.sum())), dtype=np.float32),
            "caf_rate_invariant": np.zeros((0, int(CAF_RATE_INVARIANT_MASK.sum())), dtype=np.float32),
            "all_universal": np.zeros((0, D_HW + D_CAF + D_CUM + D_INST), dtype=np.float32),
            "all_universal_rate_invariant": np.zeros((0, int(RATE_INVARIANT_GLOBAL_MASK.sum())), dtype=np.float32),
            "all_universal_with_roi": np.zeros((0, D_HW + D_CAF + D_CUM + D_INST + D_ROI), dtype=np.float32),
            "valid_gate": np.zeros((0,), dtype=np.float32),
            "telemetry": [],
            "roi_boxes": [],
        }

    hw_list: list[np.ndarray] = []
    caf_list: list[np.ndarray] = []
    cum_list: list[np.ndarray] = []
    inst_list: list[np.ndarray] = []
    roi0_list: list[np.ndarray] = []
    gate_list: list[np.ndarray] = []
    telem_all: list[dict[str, Any]] = []
    boxes_all: list[list[dict[str, float]]] = []

    with torch.autocast(device_type="cpu", enabled=False):
        for i0 in range(0, n_tot, max(1, int(batch_size))):
            chunk = [np.asarray(w, dtype=np.complex64).reshape(-1) for w in windows[i0 : i0 + batch_size]]
            max_len = max(int(w.shape[0]) for w in chunk)
            if all(int(w.shape[0]) == max_len for w in chunk):
                batch_np = np.stack(chunk, axis=0)
                out = ext.extract(batch_np, k_max_roi=k_max_roi)
                hw_list.append(out["hw_tf_feats"].cpu().numpy())
                caf_list.append(out["caf_feats"].cpu().numpy())
                cum_list.append(out["cum_feats"].cpu().numpy())
                inst_list.append(out["inst_feats"].cpu().numpy())
                roi0_list.append(out["roi_feats"][:, 0, :].cpu().numpy())
                gate_list.append(out["valid_gate"].cpu().numpy())
                telem_all.extend(out["telemetry"])
                boxes_all.extend(out["roi_boxes"])
            else:
                for w in chunk:
                    out = ext.extract(w, k_max_roi=k_max_roi)
                    hw_list.append(out["hw_tf_feats"].cpu().numpy())
                    caf_list.append(out["caf_feats"].cpu().numpy())
                    cum_list.append(out["cum_feats"].cpu().numpy())
                    inst_list.append(out["inst_feats"].cpu().numpy())
                    roi0_list.append(out["roi_feats"][:, 0, :].cpu().numpy())
                    gate_list.append(out["valid_gate"].cpu().numpy())
                    telem_all.extend(out["telemetry"])
                    boxes_all.extend(out["roi_boxes"])

    hw = np.concatenate(hw_list, axis=0).astype(np.float32)
    caf = np.concatenate(caf_list, axis=0).astype(np.float32)
    cum = np.concatenate(cum_list, axis=0).astype(np.float32)
    inst = np.concatenate(inst_list, axis=0).astype(np.float32)
    roi0 = np.concatenate(roi0_list, axis=0).astype(np.float32)
    valid_gate = np.concatenate(gate_list, axis=0).astype(np.float32)

    all_univ = np.concatenate([hw, caf, cum, inst], axis=-1).astype(np.float32)
    all_univ_ri = all_univ[:, RATE_INVARIANT_GLOBAL_MASK]
    all_univ_roi = np.concatenate([all_univ, roi0], axis=-1).astype(np.float32)

    bundle: dict[str, Any] = {
        "hw_tf": hw,
        "caf": caf,
        "cum": cum,
        "inst": inst,
        "hw_tf_rate_invariant": hw[:, HW_RATE_INVARIANT_MASK],
        "caf_rate_invariant": caf[:, CAF_RATE_INVARIANT_MASK],
        "all_universal": all_univ,
        "all_universal_rate_invariant": all_univ_ri,
        "all_universal_with_roi": all_univ_roi,
        "valid_gate": valid_gate,
        "telemetry": telem_all,
        "roi_boxes": boxes_all,
    }
    if include_v22:
        vernier_op = DifferentiableCrossGapVernierOp(n_coarse_bins=256)
        gram4_op = Differentiable4SlotHermitianGramOp()
        bundle["v22_only"] = _extract_v22_baseline_feats(windows, vernier_op, gram4_op)
    return bundle


def measure_cpu_latency_ms(
    *,
    extractor: UniversalEMInvariantExtractor | None = None,
    window_len: int = 8192,
    n_repeats: int = 10,
    seed: int = 0,
) -> dict[str, float]:
    """Measure CPU wall-clock latency (ms per 8192-sample window) across sub-operators."""
    ext = extractor if extractor is not None else UniversalEMInvariantExtractor()
    rng = np.random.default_rng(int(seed))
    x = _generate_base_waveform("OFDM", window_len, rng).astype(np.complex64)
    xt = torch.from_numpy(x).unsqueeze(0)

    # Warmup
    _ = ext.extract(xt, k_max_roi=4)

    def _bench(fn: Any) -> float:
        t0 = time.perf_counter()
        for _ in range(n_repeats):
            _ = fn(xt)
        return ((time.perf_counter() - t0) * 1000.0) / float(n_repeats)

    return {
        "hw_tf_ms": round(_bench(ext.hw_op), 3),
        "caf_ms": round(_bench(ext.caf_op), 3),
        "cum_ms": round(_bench(ext.cum_op), 3),
        "inst_ms": round(_bench(ext.inst_op), 3),
        "roi_ms": round(_bench(lambda z: ext.roi_op(z, k_max=4)), 3),
        "total_extract_ms": round(_bench(lambda z: ext.extract(z, k_max_roi=4)), 3),
    }


# ---------------------------------------------------------------------------
# 3. Non-Neural Classifiers & Shrinkage Mahalanobis OOD Scorer
# ---------------------------------------------------------------------------

def _standardize_fit(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(x_train, axis=0, dtype=np.float64)
    std = np.std(x_train, axis=0, dtype=np.float64)
    std = np.where(std < 1e-6, 1.0, std)
    z = (x_train.astype(np.float64) - mu) / std
    return z, mu, std


def _standardize_apply(x: np.ndarray, mu: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x.astype(np.float64) - mu) / std


def _fit_predict_nearest_centroid_cosine(
    z_train: np.ndarray, y_train: np.ndarray, z_test: np.ndarray, n_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    centroids = np.zeros((n_classes, z_train.shape[1]), dtype=np.float64)
    for c in range(n_classes):
        mask = y_train == c
        if np.any(mask):
            m = np.mean(z_train[mask], axis=0)
            norm = max(1e-12, float(np.linalg.norm(m)))
            centroids[c] = m / norm
    z_norms = np.maximum(1e-12, np.linalg.norm(z_test, axis=1, keepdims=True))
    z_unit = z_test / z_norms
    sims = z_unit @ centroids.T
    preds = np.argmax(sims, axis=1)
    ood_scores = 1.0 - np.max(sims, axis=1)
    return preds, ood_scores


def _fit_predict_nearest_centroid_euclidean(
    z_train: np.ndarray, y_train: np.ndarray, z_test: np.ndarray, n_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    centroids = np.zeros((n_classes, z_train.shape[1]), dtype=np.float64)
    for c in range(n_classes):
        mask = y_train == c
        if np.any(mask):
            centroids[c] = np.mean(z_train[mask], axis=0)
    dists2 = np.sum((z_test[:, None, :] - centroids[None, :, :]) ** 2, axis=-1)
    preds = np.argmin(dists2, axis=1)
    ood_scores = np.min(dists2, axis=1)
    return preds, ood_scores


def _fit_shrinkage_mahalanobis_model(
    z_train: np.ndarray,
    y_train: np.ndarray,
    n_classes: int,
    lam: float | None = None,
    *,
    min_var: float = 0.02,
    subspace_cols: Mapping[str, np.ndarray] | None = None,
    sps_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit per-class diagonal-shrinkage covariance `tilde_Sigma_c = (1 - lambda) S_c + lambda diag(S_c)`.

    When `subspace_cols` is provided (strictly derived from canonical feature families),
    also fits per-family regularized covariances with ID-only `sps_mask` sub-regime splitting
    so narrowband/constellation invariants (e.g. `1-sps` moments, `INST`/`CAF` cues) are not
    washed out by global high-dimensional variance.
    """
    d_dim = z_train.shape[1]
    if subspace_cols is None:
        means = np.zeros((n_classes, d_dim), dtype=np.float64)
        inv_covs = np.zeros((n_classes, d_dim, d_dim), dtype=np.float64)
        lambdas: list[float] = []

        for c in range(n_classes):
            xc = z_train[y_train == c]
            nc = int(xc.shape[0])
            if nc == 0:
                means[c] = 0.0
                inv_covs[c] = np.eye(d_dim, dtype=np.float64)
                lambdas.append(1.0)
                continue
            mu_c = np.mean(xc, axis=0)
            means[c] = mu_c
            if nc == 1:
                s_c = np.zeros((d_dim, d_dim), dtype=np.float64)
                diag_target = np.ones((d_dim,), dtype=np.float64)
                lam_c = 1.0
            else:
                diff = xc - mu_c
                s_c = (diff.T @ diff) / float(nc - 1)
                eff_min_var = max(float(min_var), 0.25 / float(max(1, nc))) if nc <= 5 else float(min_var)
                diag_target = np.maximum(np.diag(s_c), eff_min_var)
                lam_c = float(lam) if lam is not None else max(0.08, min(0.90, float(d_dim) / float(d_dim + 16 * nc)))
            sigma_tilde = (1.0 - lam_c) * s_c + lam_c * np.diag(diag_target)
            inv_covs[c] = np.linalg.inv(sigma_tilde)
            lambdas.append(round(lam_c, 4))

        return {"mode": "single", "means": means, "inv_covs": inv_covs, "lambdas": lambdas}

    class_submodels: list[list[tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]], bool]]] = []
    for c in range(n_classes):
        mask_c = y_train == c
        zc = z_train[mask_c]
        if len(zc) == 0:
            empty_fit: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
            for fname, cols in subspace_cols.items():
                if len(cols) == 0:
                    continue
                empty_fit[fname] = (
                    np.zeros((len(cols),), dtype=np.float64),
                    np.eye(len(cols), dtype=np.float64),
                    cols,
                    float(len(cols)),
                )
            class_submodels.append([(empty_fit, False)])
            continue

        if sps_mask is not None:
            sc_sps = np.asarray(sps_mask[mask_c], dtype=bool)
            if int(np.sum(sc_sps)) >= 2 and int(np.sum(~sc_sps)) >= 1:
                sub_list = [(zc[sc_sps], True), (zc[~sc_sps], False)]
            else:
                sub_list = [(zc, bool(np.mean(sc_sps) > 0.5))]
        else:
            sub_list = [(zc, True)]

        c_subs: list[tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]], bool]] = []
        for zp, sub_sps in sub_list:
            nc = int(zp.shape[0])
            fam_fit: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
            for fname, cols in subspace_cols.items():
                if len(cols) == 0:
                    continue
                zsub = zp[:, cols]
                d_sub = len(cols)
                mu_p = np.mean(zsub, axis=0)
                if nc <= 1:
                    s_p = np.zeros((d_sub, d_sub), dtype=np.float64)
                    diag_target = np.ones((d_sub,), dtype=np.float64)
                    lam_p = 1.0
                else:
                    diff = zsub - mu_p
                    s_p = (diff.T @ diff) / float(nc - 1)
                    sub_base_var = min(float(min_var), 0.005)
                    eff_min_var = max(sub_base_var, 0.25 / float(max(1, nc))) if nc <= 5 else sub_base_var
                    diag_target = np.maximum(np.diag(s_p), eff_min_var)
                    lam_p = float(lam) if lam is not None else max(0.30, min(0.95, float(d_sub) / float(d_sub + 2 * nc)))
                sig = (1.0 - lam_p) * s_p + lam_p * np.diag(diag_target)
                fam_fit[fname] = (mu_p, np.linalg.inv(sig), cols, float(d_sub))
            c_subs.append((fam_fit, sub_sps))
        class_submodels.append(c_subs)

    return {"mode": "subspace", "n_classes": n_classes, "class_submodels": class_submodels}


def _score_shrinkage_mahalanobis(
    model: Mapping[str, Any],
    z: np.ndarray,
    *,
    sps_mask: np.ndarray | None = None,
    class_scales: np.ndarray | None = None,
    use_max_family: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(preds, ood_score, per_class_score [N, C])`."""
    if model.get("mode", "single") != "subspace":
        means = model["means"]
        inv_covs = model["inv_covs"]
        n_classes = means.shape[0]
        dists = np.zeros((z.shape[0], n_classes), dtype=np.float64)
        for c in range(n_classes):
            diff = z - means[c]
            quad = np.einsum("ni,ij,nj->n", diff, inv_covs[c], diff)
            dists[:, c] = np.maximum(0.0, quad)
        if class_scales is not None:
            dists = dists / np.maximum(1e-6, class_scales[None, :])
        preds = np.argmin(dists, axis=1)
        min_d = np.min(dists, axis=1)
        return preds, min_d, dists

    class_submodels = model["class_submodels"]
    n_classes = int(model["n_classes"])
    n_q = int(z.shape[0])
    sps_q = np.ones((n_q,), dtype=bool) if sps_mask is None else np.asarray(sps_mask, dtype=bool)

    dists_all = np.zeros((n_q, n_classes), dtype=np.float64)
    dists_maxfam = np.zeros((n_q, n_classes), dtype=np.float64)
    for c, c_subs in enumerate(class_submodels):
        best_all: np.ndarray | None = None
        best_maxf: np.ndarray | None = None
        for fam_fit, sub_sps in c_subs:
            mu_a, inv_a, cols_a, d_a = fam_fit["all"]
            diff_a = z[:, cols_a] - mu_a
            q_all = np.maximum(0.0, np.einsum("ni,ij,nj->n", diff_a, inv_a, diff_a)) / d_a
            fam_ratios = [q_all]
            for fname, (mu_f, inv_f, cols_f, d_f) in fam_fit.items():
                if fname == "all":
                    continue
                diff_f = z[:, cols_f] - mu_f
                q_f = np.maximum(0.0, np.einsum("ni,ij,nj->n", diff_f, inv_f, diff_f)) / d_f
                if fname == "cum_1sps":
                    q_f = np.where(sps_q | sub_sps, q_f, 0.0)
                fam_ratios.append(q_f)
            q_max = np.maximum.reduce(fam_ratios)
            if best_all is None or best_maxf is None:
                best_all = q_all
                best_maxf = q_max
            else:
                pick = q_all < best_all
                best_all = np.where(pick, q_all, best_all)
                best_maxf = np.where(pick, q_max, best_maxf)
        dists_all[:, c] = best_all if best_all is not None else 0.0
        dists_maxfam[:, c] = best_maxf if best_maxf is not None else 0.0

    preds = np.argmin(dists_all, axis=1)
    if class_scales is not None:
        dists_norm = dists_maxfam / np.maximum(1e-6, class_scales[None, :])
        ood_score = dists_norm[np.arange(n_q), preds] if n_q > 0 else np.zeros((0,), dtype=np.float64)
        return preds, ood_score, dists_norm
    if use_max_family:
        ood_score = dists_maxfam[np.arange(n_q), preds] if n_q > 0 else np.zeros((0,), dtype=np.float64)
        return preds, ood_score, dists_maxfam
    ood_score = dists_all[np.arange(n_q), preds] if n_q > 0 else np.zeros((0,), dtype=np.float64)
    return preds, ood_score, dists_all


def _fit_predict_ridge_l2(
    z_train: np.ndarray, y_train: np.ndarray, z_test: np.ndarray, n_classes: int, alpha: float | None = None
) -> np.ndarray:
    """Closed-form L2 Ridge multi-class linear probe in pure NumPy (primal/dual)."""
    n_samples, d_dim = z_train.shape
    reg = float(alpha) if alpha is not None else max(1.0, 0.05 * float(d_dim))
    y_onehot = np.zeros((n_samples, n_classes), dtype=np.float64)
    y_onehot[np.arange(n_samples), y_train] = 1.0
    y_centered = y_onehot - np.mean(y_onehot, axis=0, keepdims=True)
    y_bias = np.mean(y_onehot, axis=0, keepdims=True)

    if d_dim <= n_samples:
        gram = z_train.T @ z_train + reg * np.eye(d_dim, dtype=np.float64)
        w = np.linalg.solve(gram, z_train.T @ y_centered)
    else:
        dual = z_train @ z_train.T + reg * np.eye(n_samples, dtype=np.float64)
        w = z_train.T @ np.linalg.solve(dual, y_centered)

    logits = z_test @ w + y_bias
    return np.argmax(logits, axis=1)


def _fit_predict_logistic_l2(
    z_train: np.ndarray, y_train: np.ndarray, z_test: np.ndarray, n_classes: int, seed: int = 42
) -> np.ndarray:
    """L2 multinomial logistic probe (`sklearn` when available, else pure-NumPy L2 softmax)."""
    present = np.unique(y_train)
    if len(present) <= 1:
        return np.full((z_test.shape[0],), int(present[0]) if len(present) == 1 else 0, dtype=np.int64)

    if _SklearnLogisticRegression is not None:
        clf = _SklearnLogisticRegression(C=2.0, max_iter=400, tol=1e-4, random_state=int(seed))
        clf.fit(z_train, y_train)
        return clf.predict(z_test).astype(np.int64)

    # Pure NumPy L2-regularized multinomial softmax (Nesterov momentum GD)
    n_samples, d_dim = z_train.shape
    w = np.zeros((d_dim, n_classes), dtype=np.float64)
    b = np.zeros((1, n_classes), dtype=np.float64)
    y_oh = np.zeros((n_samples, n_classes), dtype=np.float64)
    y_oh[np.arange(n_samples), y_train] = 1.0
    reg = 1.0 / float(max(1, n_samples))
    lr = 0.25
    vw = np.zeros_like(w)
    vb = np.zeros_like(b)
    for _ in range(180):
        logits = z_train @ w + b
        logits -= np.max(logits, axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=1, keepdims=True)
        diff = (probs - y_oh) / float(n_samples)
        gw = z_train.T @ diff + reg * w
        gb = np.sum(diff, axis=0, keepdims=True)
        vw = 0.85 * vw - lr * gw
        vb = 0.85 * vb - lr * gb
        w += vw
        b += vb
    return np.argmax(z_test @ w + b, axis=1)


# ---------------------------------------------------------------------------
# 4. Metrics, ROC-AUROC, & Capture-Level Split-Conformal OOD
# ---------------------------------------------------------------------------

def _classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
) -> dict[str, Any]:
    n_c = len(class_names)
    cm = np.zeros((n_c, n_c), dtype=np.int64)
    for yt, yp in zip(y_true.tolist(), y_pred.tolist()):
        if 0 <= yt < n_c and 0 <= yp < n_c:
            cm[yt, yp] += 1

    f1s: list[float] = []
    recalls: list[float] = []
    per_proto: dict[str, dict[str, float | int]] = {}
    for c, name in enumerate(class_names):
        tp = int(cm[c, c])
        fn = int(np.sum(cm[c, :]) - tp)
        fp = int(np.sum(cm[:, c]) - tp)
        sup = int(np.sum(cm[c, :]))
        prec = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if sup > 0:
            f1s.append(f1)
            recalls.append(rec)
        per_proto[name] = {
            "accuracy": round(rec, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sup,
        }

    total = max(1, int(len(y_true)))
    acc = float(np.sum(y_true == y_pred)) / float(total)
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "balanced_accuracy": round(float(np.mean(recalls)) if recalls else 0.0, 4),
        "num_samples": int(len(y_true)),
        "per_protocol": per_proto,
        "confusion_matrix": {
            "labels": list(class_names),
            "matrix": cm.tolist(),
        },
    }


def _evaluate_splits_with_classifiers(
    x_mat: np.ndarray,
    y_int: np.ndarray,
    class_names: Sequence[str],
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all 5 non-neural classifiers across provided `(train_idx, test_idx)` splits."""
    n_c = len(class_names)
    preds_by_clf: dict[str, list[np.ndarray]] = {
        "nearest_centroid_cosine": [],
        "nearest_centroid_euclidean": [],
        "shrinkage_mahalanobis": [],
        "ridge_l2": [],
        "logistic_l2": [],
    }
    y_trues: list[np.ndarray] = []

    for tr_idx, te_idx in splits:
        if len(tr_idx) == 0 or len(te_idx) == 0:
            continue
        z_tr, mu, std = _standardize_fit(x_mat[tr_idx])
        z_te = _standardize_apply(x_mat[te_idx], mu, std)
        y_tr = y_int[tr_idx]
        y_te = y_int[te_idx]
        y_trues.append(y_te)

        p_cos, _ = _fit_predict_nearest_centroid_cosine(z_tr, y_tr, z_te, n_c)
        p_euc, _ = _fit_predict_nearest_centroid_euclidean(z_tr, y_tr, z_te, n_c)
        mahal_model = _fit_shrinkage_mahalanobis_model(z_tr, y_tr, n_c)
        p_mah, _, _ = _score_shrinkage_mahalanobis(mahal_model, z_te)
        p_rdg = _fit_predict_ridge_l2(z_tr, y_tr, z_te, n_c)
        p_log = _fit_predict_logistic_l2(z_tr, y_tr, z_te, n_c, seed=seed)

        preds_by_clf["nearest_centroid_cosine"].append(p_cos)
        preds_by_clf["nearest_centroid_euclidean"].append(p_euc)
        preds_by_clf["shrinkage_mahalanobis"].append(p_mah)
        preds_by_clf["ridge_l2"].append(p_rdg)
        preds_by_clf["logistic_l2"].append(p_log)

    if not y_trues:
        return {"error": "no valid evaluation splits", "feature_dim": int(x_mat.shape[1])}

    y_cat = np.concatenate(y_trues, axis=0)
    clf_metrics: dict[str, Any] = {}
    best_name = ""
    best_f1 = -1.0
    for name, pred_chunks in preds_by_clf.items():
        p_cat = np.concatenate(pred_chunks, axis=0)
        m = _classification_metrics(y_cat, p_cat, class_names)
        m["feature_dim"] = int(x_mat.shape[1])
        m["name"] = name
        clf_metrics[name] = m
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_name = name

    return {
        "feature_dim": int(x_mat.shape[1]),
        "num_folds": len(y_trues),
        "best_classifier": clf_metrics[best_name],
        "classifiers": clf_metrics,
    }


def _group_cv_splits(groups: Sequence[str], *, leave_one_group_out: bool = True, n_folds: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build strictly group-disjoint `(train_idx, test_idx)` splits by `capture_id`."""
    grp_arr = np.asarray(list(groups))
    uniq = sorted(set(groups))
    if len(uniq) < 2:
        return []
    if leave_one_group_out or len(uniq) <= n_folds:
        splits: list[tuple[np.ndarray, np.ndarray]] = []
        for g in uniq:
            te = np.nonzero(grp_arr == g)[0]
            tr = np.nonzero(grp_arr != g)[0]
            if len(tr) > 0 and len(te) > 0:
                splits.append((tr, te))
        return splits
    # Round-robin deterministic k-fold over sorted groups
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    for idx, g in enumerate(uniq):
        folds[idx % n_folds].append(g)
    splits = []
    for f_groups in folds:
        f_set = set(f_groups)
        te_mask = np.asarray([g in f_set for g in groups], dtype=bool)
        tr = np.nonzero(~te_mask)[0]
        te = np.nonzero(te_mask)[0]
        if len(tr) > 0 and len(te) > 0:
            splits.append((tr, te))
    return splits


def _stratified_group_cv_splits(
    labels: Sequence[Any],
    groups: Sequence[str],
    *,
    max_loco_groups: int = 25,
    n_folds: int = 10,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Capture-disjoint CV: exact LOCO when `<= max_loco_groups`, else per-class stratified k-fold."""
    uniq = sorted(set(groups))
    if len(uniq) < 2:
        return []
    if len(uniq) <= int(max_loco_groups):
        return _group_cv_splits(groups, leave_one_group_out=True)

    caps_by_label: dict[Any, list[str]] = {}
    seen: set[tuple[Any, str]] = set()
    for lbl, g in zip(labels, groups):
        key = (lbl, str(g))
        if key not in seen:
            seen.add(key)
            caps_by_label.setdefault(lbl, []).append(str(g))

    eff_folds = max(2, int(n_folds))
    folds: list[set[str]] = [set() for _ in range(eff_folds)]
    for lbl in sorted(caps_by_label.keys(), key=str):
        c_caps = sorted(caps_by_label[lbl])
        for idx, cid in enumerate(c_caps):
            folds[idx % eff_folds].add(cid)

    grp_arr = np.asarray(list(groups))
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for f_set in folds:
        if not f_set:
            continue
        te_mask = np.isin(grp_arr, list(f_set))
        tr = np.nonzero(~te_mask)[0]
        te = np.nonzero(te_mask)[0]
        if len(tr) > 0 and len(te) > 0:
            splits.append((tr, te))
    return splits


def _roc_auroc_and_fpr95(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict[str, float]:
    """Compute AUROC & FPR@95TPR where higher score indicates OOD."""
    if len(id_scores) == 0 or len(ood_scores) == 0:
        return {"auroc": float("nan"), "fpr_at_95_tpr": float("nan")}
    # Pairwise rank comparison (exact AUROC with tie 0.5)
    diffs = ood_scores[:, None] - id_scores[None, :]
    auroc = float(np.mean((diffs > 0.0).astype(np.float64) + 0.5 * (diffs == 0.0).astype(np.float64)))
    # Threshold yielding >= 95% TPR on OOD
    thresh = float(np.quantile(ood_scores, 0.05))
    fpr95 = float(np.mean(id_scores >= thresh))
    return {"auroc": round(auroc, 4), "fpr_at_95_tpr": round(fpr95, 4)}


def _split_conformal_ood_eval(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_cal: np.ndarray,
    y_cal: np.ndarray,
    cal_capture_ids: Sequence[str],
    x_test_id: np.ndarray,
    y_test_id: np.ndarray,
    x_test_ood: np.ndarray,
    *,
    class_names: Sequence[str],
    alpha: float = 0.05,
    subspace_cols: Mapping[str, np.ndarray] | None = None,
    sps_col: int | None = None,
) -> dict[str, Any]:
    """Capture-level split-conformal OOD set C(z) = {c : p_c(z) > alpha} using independent captures m_c."""
    n_c = len(class_names)
    z_tr, mu, std = _standardize_fit(x_train)
    tr_sps = (x_train[:, sps_col] > 0.5) if (sps_col is not None and len(x_train) > 0) else None
    cal_sps = (x_cal[:, sps_col] > 0.5) if (sps_col is not None and len(x_cal) > 0) else None
    id_sps = (x_test_id[:, sps_col] > 0.5) if (sps_col is not None and len(x_test_id) > 0) else None
    ood_sps = (x_test_ood[:, sps_col] > 0.5) if (sps_col is not None and len(x_test_ood) > 0) else None

    model = _fit_shrinkage_mahalanobis_model(
        z_tr,
        y_train,
        n_c,
        subspace_cols=subspace_cols,
        sps_mask=tr_sps,
    )

    z_cal = _standardize_apply(x_cal, mu, std)
    _, _, cal_dists = _score_shrinkage_mahalanobis(
        model, z_cal, sps_mask=cal_sps, use_max_family=(subspace_cols is not None)
    )
    cls_scales = np.ones((n_c,), dtype=np.float64)
    if subspace_cols is not None:
        for c in range(n_c):
            sc_c = cal_dists[y_cal == c, c]
            if len(sc_c) > 0:
                cls_scales[c] = max(0.5, float(np.median(sc_c)))

    # Aggregate nonconformity scores per independent parent capture (NEVER treat windows as independent!)
    cal_scores_by_class: dict[int, list[float]] = {c: [] for c in range(n_c)}
    cap_to_indices: dict[tuple[int, str], list[int]] = {}
    for idx, (yc, cid) in enumerate(zip(y_cal.tolist(), cal_capture_ids)):
        cap_to_indices.setdefault((yc, str(cid)), []).append(idx)
    for (yc, _cid), idxs in cap_to_indices.items():
        # Mean capture score per independent parent capture
        cal_scores_by_class[yc].append(float(np.mean(cal_dists[idxs, yc])))

    m_c_per_class = {class_names[c]: len(cal_scores_by_class[c]) for c in range(n_c)}
    min_mc = min(m_c_per_class.values()) if m_c_per_class else 0
    min_p_val = 1.0 / float(min_mc + 1)
    req_mc = max(1, int(math.ceil(1.0 / float(alpha))) - 1)

    def _conformal_sets(z_q: np.ndarray, q_sps: np.ndarray | None) -> tuple[list[list[int]], list[str]]:
        preds_q, _, q_dists = _score_shrinkage_mahalanobis(
            model, z_q, sps_mask=q_sps, use_max_family=(subspace_cols is not None)
        )
        sets: list[list[int]] = []
        decisions: list[str] = []
        for i in range(q_dists.shape[0]):
            c_set: list[int] = []
            best_c = int(preds_q[i])
            for c in range(n_c):
                cal_c = cal_scores_by_class[c]
                m_c = len(cal_c)
                if m_c == 0:
                    continue
                ge_cnt = sum(1 for sc in cal_c if sc >= float(q_dists[i, c]))
                p_c = float(1 + ge_cnt) / float(m_c + 1)
                if p_c > float(alpha):
                    c_set.append(c)
            sets.append(c_set)
            decisions.append("OUT_OF_DISTRIBUTION_UNKNOWN" if len(c_set) == 0 else class_names[best_c])
        return sets, decisions

    z_id = _standardize_apply(x_test_id, mu, std)
    id_sets, id_dec = _conformal_sets(z_id, id_sps)
    id_cov = float(np.mean([int(yt in s) for yt, s in zip(y_test_id.tolist(), id_sets)])) if len(y_test_id) else 0.0
    id_abstain = float(np.mean([d == "OUT_OF_DISTRIBUTION_UNKNOWN" for d in id_dec])) if id_dec else 0.0

    z_ood = _standardize_apply(x_test_ood, mu, std)
    ood_sets, ood_dec = _conformal_sets(z_ood, ood_sps)
    ood_rej = float(np.mean([d == "OUT_OF_DISTRIBUTION_UNKNOWN" for d in ood_dec])) if ood_dec else 0.0

    # Continuous Mahalanobis OOD AUROC (normalized by ID-only calibration scale when subspace mode active)
    scale_vec = cls_scales if subspace_cols is not None else None
    _, id_min_d, _ = _score_shrinkage_mahalanobis(model, z_id, sps_mask=id_sps, class_scales=scale_vec)
    _, ood_min_d, _ = _score_shrinkage_mahalanobis(model, z_ood, sps_mask=ood_sps, class_scales=scale_vec)
    roc = _roc_auroc_and_fpr95(id_min_d, ood_min_d)

    return {
        "conformal_alpha": float(alpha),
        "m_c_per_class": m_c_per_class,
        "min_m_c": int(min_mc),
        "min_possible_p_value": round(min_p_val, 4),
        "required_m_c_for_alpha": int(req_mc),
        "conformal_feasible": bool(min_mc >= req_mc),
        "id_conformal_coverage": round(id_cov, 4),
        "id_false_unknown_rate": round(id_abstain, 4),
        "ood_rejection_rate": round(ood_rej, 4),
        "ood_auroc": roc["auroc"],
        "fpr_at_95_tpr": roc["fpr_at_95_tpr"],
    }


def _jackknife_cv_plus_ood_eval(
    x_id: np.ndarray,
    y_id: np.ndarray,
    id_capture_ids: Sequence[str],
    x_ood: np.ndarray,
    *,
    class_names: Sequence[str],
    alpha: float = 0.05,
    n_folds: int = 10,
) -> dict[str, Any]:
    """Capture-disjoint CV+ / Jackknife+ conformal OOD fallback when `19 <= m_c_total < 24`."""
    n_c = len(class_names)
    caps_by_class: dict[int, list[str]] = {c: [] for c in range(n_c)}
    seen_caps: set[tuple[int, str]] = set()
    for yc, cid in zip(y_id.tolist(), id_capture_ids):
        key = (yc, str(cid))
        if key not in seen_caps:
            seen_caps.add(key)
            caps_by_class[yc].append(str(cid))
    for c in range(n_c):
        caps_by_class[c].sort()

    m_c_total = {class_names[c]: len(caps_by_class[c]) for c in range(n_c)}
    min_mc_total = min(m_c_total.values()) if m_c_total else 0
    eff_folds = max(2, min(int(n_folds), max(2, min_mc_total)))

    cap_to_fold: dict[tuple[int, str], int] = {}
    for c in range(n_c):
        for idx, cid in enumerate(caps_by_class[c]):
            cap_to_fold[(c, cid)] = idx % eff_folds

    win_folds = np.asarray(
        [cap_to_fold[(yc, str(cid))] for yc, cid in zip(y_id.tolist(), id_capture_ids)],
        dtype=np.int64,
    )

    oof_id_dists = np.zeros((len(y_id), n_c), dtype=np.float64)
    ood_dists_by_fold: list[np.ndarray] = []
    cal_records: dict[int, list[tuple[str, int, float]]] = {c: [] for c in range(n_c)}

    for k in range(eff_folds):
        tr_mask = win_folds != k
        te_mask = win_folds == k
        z_tr, mu, std = _standardize_fit(x_id[tr_mask])
        model = _fit_shrinkage_mahalanobis_model(z_tr, y_id[tr_mask], n_c)

        if np.any(te_mask):
            z_te = _standardize_apply(x_id[te_mask], mu, std)
            _, _, d_te = _score_shrinkage_mahalanobis(model, z_te)
            te_indices = np.nonzero(te_mask)[0]
            oof_id_dists[te_indices] = d_te

            cap_rows: dict[tuple[int, str], list[int]] = {}
            for local_i, global_i in enumerate(te_indices.tolist()):
                cap_rows.setdefault((int(y_id[global_i]), str(id_capture_ids[global_i])), []).append(local_i)
            for (yc, cid), rows in cap_rows.items():
                cal_records[yc].append((cid, k, float(np.mean(d_te[rows, yc]))))

        if len(x_ood) > 0:
            z_ood = _standardize_apply(x_ood, mu, std)
            _, _, d_ood = _score_shrinkage_mahalanobis(model, z_ood)
            ood_dists_by_fold.append(d_ood)
        else:
            ood_dists_by_fold.append(np.zeros((0, n_c), dtype=np.float64))

    # ID conformal evaluation (strictly out-of-fold, excluding the query's own capture from calibration)
    id_sets: list[list[int]] = []
    id_dec: list[str] = []
    for i in range(len(y_id)):
        cid_i = str(id_capture_ids[i])
        best_c = int(np.argmin(oof_id_dists[i]))
        c_set: list[int] = []
        for c in range(n_c):
            cal_c = [sc for (cid_j, _fk, sc) in cal_records[c] if cid_j != cid_i]
            m_c = len(cal_c)
            if m_c == 0:
                continue
            ge_cnt = sum(1 for sc in cal_c if sc >= float(oof_id_dists[i, c]))
            p_c = float(1 + ge_cnt) / float(m_c + 1)
            if p_c > float(alpha):
                c_set.append(c)
        id_sets.append(c_set)
        id_dec.append("OUT_OF_DISTRIBUTION_UNKNOWN" if len(c_set) == 0 else class_names[best_c])

    id_cov = float(np.mean([int(yt in s) for yt, s in zip(y_id.tolist(), id_sets)])) if len(y_id) else 0.0
    id_abstain = float(np.mean([d == "OUT_OF_DISTRIBUTION_UNKNOWN" for d in id_dec])) if id_dec else 0.0

    # OOD CV+ evaluation comparing each calibration capture score against the same fold's model on x_ood
    ood_dec: list[str] = []
    for i in range(len(x_ood)):
        c_set = []
        mean_d = np.mean([ood_dists_by_fold[k][i] for k in range(eff_folds)], axis=0)
        best_c = int(np.argmin(mean_d))
        for c in range(n_c):
            recs_c = cal_records[c]
            m_c = len(recs_c)
            if m_c == 0:
                continue
            ge_cnt = sum(1 for (_cid_j, fk, sc) in recs_c if sc >= float(ood_dists_by_fold[fk][i, c]))
            p_c = float(1 + ge_cnt) / float(m_c + 1)
            if p_c > float(alpha):
                c_set.append(c)
        ood_dec.append("OUT_OF_DISTRIBUTION_UNKNOWN" if len(c_set) == 0 else class_names[best_c])

    ood_rej = float(np.mean([d == "OUT_OF_DISTRIBUTION_UNKNOWN" for d in ood_dec])) if ood_dec else 0.0
    id_min_d = np.min(oof_id_dists, axis=1) if len(y_id) else np.zeros((0,), dtype=np.float64)
    ood_min_d = (
        np.mean([np.min(ood_dists_by_fold[k], axis=1) for k in range(eff_folds)], axis=0)
        if len(x_ood) > 0
        else np.zeros((0,), dtype=np.float64)
    )
    roc = _roc_auroc_and_fpr95(id_min_d, ood_min_d)
    m_c_cal = {class_names[c]: max(0, len(cal_records[c]) - 1) for c in range(n_c)}

    return {
        "conformal_method": "jackknife_cv_plus",
        "conformal_alpha": float(alpha),
        "cv_folds": int(eff_folds),
        "m_c_total_per_class": m_c_total,
        "m_c_cal_per_class": m_c_cal,
        "min_m_c": int(min_mc_total),
        "min_possible_p_value": round(1.0 / float(max(1, min_mc_total)), 4),
        "split_conformal_feasible": False,
        "jackknife_plus_feasible": bool(min_mc_total >= 19),
        "id_conformal_coverage": round(id_cov, 4),
        "id_false_unknown_rate": round(id_abstain, 4),
        "ood_rejection_rate": round(ood_rej, 4),
        "ood_auroc": roc["auroc"],
        "fpr_at_95_tpr": roc["fpr_at_95_tpr"],
    }


# ---------------------------------------------------------------------------
# 5. Multi-ROI Wideband Evaluation Helper
# ---------------------------------------------------------------------------

def _tf_box_iou(pred: Mapping[str, float], gt: Mapping[str, Any]) -> tuple[float, float, float]:
    """Compute circular-frequency + time 2D TF box IoU, `fc_norm` error, and `bw_norm` error."""
    fc_p = float(pred.get("fc_norm", 0.0))
    bw_p = max(1e-4, float(pred.get("bw_norm", 0.0)))
    t0_p = float(pred.get("t_start_norm", 0.0))
    t1_p = float(pred.get("t_end_norm", 1.0))

    fc_g = float(gt.get("fc_norm", 0.0))
    bw_g = max(1e-4, float(gt.get("est_bw_norm", gt.get("bw_norm", 0.1))))
    t0_g = float(gt.get("t_start_norm", 0.0))
    t1_g = float(gt.get("t_end_norm", 1.0))

    df_c = abs(fc_p - fc_g)
    df_c = min(df_c, 1.0 - df_c)
    f_ov_direct = max(0.0, 0.5 * (bw_p + bw_g) - df_c)
    f_ov_wrap = max(0.0, 0.5 * (bw_p + bw_g) - (1.0 - df_c)) if (bw_p + bw_g) > 1.0 else 0.0
    f_ov = min(bw_p, bw_g, f_ov_direct + f_ov_wrap)
    f_union = max(1e-6, bw_p + bw_g - f_ov)
    f_iou = f_ov / f_union

    t_ov = max(0.0, min(t1_p, t1_g) - max(t0_p, t0_g))
    t_union = max(1e-6, max(t1_p, t1_g) - min(t0_p, t0_g))
    t_iou = t_ov / t_union

    box_iou = f_iou * t_iou
    return float(box_iou), float(df_c), abs(bw_p - bw_g)


def evaluate_wideband_multi_roi(
    scenes: Sequence[Mapping[str, Any]],
    *,
    extractor: UniversalEMInvariantExtractor,
    iou_thresh: float = 0.30,
) -> dict[str, Any]:
    """Evaluate Multi-ROI TF Box Recall (IoU >= 0.30), mean IoU, and `fc_norm` error."""
    total_gt = 0
    total_pred = 0
    matched_ge_thresh = 0
    all_ious: list[float] = []
    all_fc_errs: list[float] = []
    per_scene: list[dict[str, Any]] = []

    for sc in scenes:
        out = extractor.extract(sc["iq"], k_max_roi=4)
        preds = out["roi_boxes"][0]
        gts = sc["ground_truth_boxes"]
        total_gt += len(gts)
        total_pred += len(preds)

        # Greedy best-IoU bipartite matching
        pairs: list[tuple[float, float, int, int]] = []
        for gi, gt in enumerate(gts):
            for pi, pr in enumerate(preds):
                iou, df_c, _ = _tf_box_iou(pr, gt)
                pairs.append((iou, df_c, gi, pi))
        pairs.sort(key=lambda x: (-x[0], x[1]))

        used_g: set[int] = set()
        used_p: set[int] = set()
        scene_ious: list[float] = []
        scene_fc: list[float] = []
        for iou, df_c, gi, pi in pairs:
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            scene_ious.append(iou)
            scene_fc.append(df_c)
            all_ious.append(iou)
            all_fc_errs.append(df_c)
            if iou >= iou_thresh:
                matched_ge_thresh += 1

        per_scene.append(
            {
                "scene_id": sc["scene_id"],
                "num_gt": len(gts),
                "num_pred": len(preds),
                "matched_ious": [round(v, 4) for v in scene_ious],
                "mean_fc_norm_error": round(float(np.mean(scene_fc)) if scene_fc else 1.0, 4),
            }
        )

    recall = float(matched_ge_thresh) / float(max(1, total_gt))
    precision = float(matched_ge_thresh) / float(max(1, total_pred))
    return {
        "iou_threshold": float(iou_thresh),
        "total_gt_emitters": int(total_gt),
        "total_predicted_rois": int(total_pred),
        "matched_ge_threshold": int(matched_ge_thresh),
        "recall_iou_ge_030": round(recall, 4),
        "precision_iou_ge_030": round(precision, 4),
        "mean_iou": round(float(np.mean(all_ious)) if all_ious else 0.0, 4),
        "mean_fc_norm_error": round(float(np.mean(all_fc_errs)) if all_fc_errs else 1.0, 4),
        "per_scene": per_scene,
    }


# ---------------------------------------------------------------------------
# 6. Full Controlled & Wild RF Benchmark Orchestrator
# ---------------------------------------------------------------------------

def evaluate_controlled_suite(
    *,
    extractor: UniversalEMInvariantExtractor,
    seed: int = 42,
    window_len: int = 8192,
) -> dict[str, Any]:
    """Run controlled multi-protocol separability, cross-f_s, multi-ROI, L0 abstain, & OOD suite."""
    suite = build_controlled_multiemitter_suite(seed=seed, window_len=window_len)
    recs = suite["records"]
    windows = [r["iq"] for r in recs]
    protos = [r["protocol"] for r in recs]
    rates = np.asarray([r["rate_scale"] for r in recs], dtype=np.float64)
    snrs = np.asarray([r["snr_db"] for r in recs], dtype=np.float64)
    cap_ids = [r["capture_id"] for r in recs]
    # Group by (protocol, rate, rep) or capture_id; here each capture_id is an independent realization
    proto_to_id = {p: i for i, p in enumerate(CONTROLLED_PROTOCOLS)}
    y_int = np.asarray([proto_to_id[p] for p in protos], dtype=np.int64)

    bundle = extract_feature_bundle(windows, extractor=extractor, include_v22=True)

    # 1. Group-CV across ALL controlled records (grouped strictly by capture_id, 5-fold)
    all_splits = _group_cv_splits(cap_ids, leave_one_group_out=False, n_folds=5)
    ctrl_results: dict[str, Any] = {}
    for fam_key in (
        "v22_only",
        "hw_tf",
        "caf",
        "cum",
        "inst",
        "all_universal",
        "all_universal_rate_invariant",
        "all_universal_with_roi",
    ):
        ctrl_results[fam_key] = _evaluate_splits_with_classifiers(
            bundle[fam_key], y_int, CONTROLLED_PROTOCOLS, all_splits, seed=seed
        )

    # 2. SNR >= 5 dB subset & Low-SNR (-5..0 dB) breakdown on all_universal
    high_snr_idx = np.nonzero(snrs >= 5.0)[0]
    low_snr_idx = np.nonzero(snrs <= 0.0)[0]
    if len(high_snr_idx) > 0 and len(low_snr_idx) > 0:
        z_tr, mu, std = _standardize_fit(bundle["all_universal"][high_snr_idx])
        z_lo = _standardize_apply(bundle["all_universal"][low_snr_idx], mu, std)
        p_lo = _fit_predict_ridge_l2(z_tr, y_int[high_snr_idx], z_lo, len(CONTROLLED_PROTOCOLS))
        ctrl_results["low_snr_transfer_macro_f1"] = _classification_metrics(
            y_int[low_snr_idx], p_lo, CONTROLLED_PROTOCOLS
        )["macro_f1"]

    # 3. Cross-f_s evaluation: train on 1.0x, test on {1.5x, 2.0x}
    # Strictly partitioning out RATE_COVARIANT_GLOBAL_NAMES!
    tr_1x = np.nonzero(np.isclose(rates, 1.0))[0]
    te_xfs = np.nonzero(~np.isclose(rates, 1.0))[0]
    splits_1x_same = _group_cv_splits([cap_ids[i] for i in tr_1x], leave_one_group_out=False, n_folds=4)
    # Remap local indices inside tr_1x
    same_1x_ri = _evaluate_splits_with_classifiers(
        bundle["all_universal_rate_invariant"][tr_1x],
        y_int[tr_1x],
        CONTROLLED_PROTOCOLS,
        splits_1x_same,
        seed=seed,
    )
    cross_fs_ri = _evaluate_splits_with_classifiers(
        bundle["all_universal_rate_invariant"],
        y_int,
        CONTROLLED_PROTOCOLS,
        [(tr_1x, te_xfs)],
        seed=seed,
    )
    cross_fs_full = _evaluate_splits_with_classifiers(
        bundle["all_universal"],
        y_int,
        CONTROLLED_PROTOCOLS,
        [(tr_1x, te_xfs)],
        seed=seed,
    )
    same_f1 = same_1x_ri["best_classifier"]["macro_f1"]
    cross_f1 = cross_fs_ri["best_classifier"]["macro_f1"]
    ctrl_results["cross_fs_rate_invariant"] = {
        "partitioned_out_rate_covariant": list(RATE_COVARIANT_GLOBAL_NAMES),
        "rate_invariant_dim": int(bundle["all_universal_rate_invariant"].shape[1]),
        "same_fs_1x_macro_f1": same_f1,
        "cross_fs_macro_f1": cross_f1,
        "unknown_fs_drop": round(same_f1 - cross_f1, 4),
        "best_classifier": cross_fs_ri["best_classifier"],
        "full_50d_cross_fs_macro_f1": cross_fs_full["best_classifier"]["macro_f1"],
    }

    # 4. Multi-ROI wideband evaluation
    multi_roi_eval = evaluate_wideband_multi_roi(suite["wideband_scenes"], extractor=extractor)

    # 5. L0 Noise / NULL abstention & Structured OOD preservation
    null_out = extractor.extract(np.stack(suite["null_controls"], axis=0), k_max_roi=4)
    awgn_out = extractor.extract(np.stack([c["iq"] for c in suite["awgn_controls"]], axis=0), k_max_roi=4)
    ood_win = [c["iq"] for c in suite["ood_controls"]]
    ood_bundle = extract_feature_bundle(ood_win, extractor=extractor, include_v22=False)

    null_abstain_rate = float(np.mean([t["hard_abstain"] for t in null_out["telemetry"]]))
    awgn_abstain_rate = float(np.mean([t["hard_abstain"] for t in awgn_out["telemetry"]]))
    awgn_zero_roi_rate = float(np.mean([t["num_rois"] == 0 for t in awgn_out["telemetry"]]))
    id_info_ok_rate = float(np.mean([not t["hard_abstain"] for t in bundle["telemetry"]]))
    ood_info_ok_rate = float(np.mean([not t["hard_abstain"] for t in ood_bundle["telemetry"]]))

    l0_abstention = {
        "null_abstain_rate": round(null_abstain_rate, 4),
        "awgn_abstain_rate": round(awgn_abstain_rate, 4),
        "awgn_zero_roi_rate": round(awgn_zero_roi_rate, 4),
        "structured_id_info_ok_rate": round(id_info_ok_rate, 4),
        "structured_ood_info_ok_rate": round(ood_info_ok_rate, 4),
    }

    # 6. Protocol-level OOD & Split-Conformal Evaluation on Controlled Suite
    # Stratified capture-disjoint partition across all (rate_scale, snr_db) conditions so train/cal/test are exchangeable!
    all_caps_by_proto: dict[str, list[int]] = {p: [] for p in CONTROLLED_PROTOCOLS}
    for idx, p in enumerate(protos):
        all_caps_by_proto[p].append(idx)

    split_rng = np.random.default_rng(int(seed) + 777)
    tr_ood_idx: list[int] = []
    cal_ood_idx: list[int] = []
    te_ood_idx: list[int] = []
    for p, idxs in all_caps_by_proto.items():
        perm = split_rng.permutation(np.asarray(idxs, dtype=np.int64)).tolist()
        n_p = len(perm)
        n_cal = min(20, max(1, (n_p * 5) // 9))
        n_tr = max(1, (n_p - n_cal) * 2 // 3)
        tr_ood_idx.extend(perm[:n_tr])
        cal_ood_idx.extend(perm[n_tr : n_tr + n_cal])
        te_ood_idx.extend(perm[n_tr + n_cal :])

    x_ctrl_ri = bundle["all_universal_rate_invariant"]
    conformal_ctrl = _split_conformal_ood_eval(
        x_ctrl_ri[tr_ood_idx],
        y_int[tr_ood_idx],
        x_ctrl_ri[cal_ood_idx],
        y_int[cal_ood_idx],
        [cap_ids[i] for i in cal_ood_idx],
        x_ctrl_ri[te_ood_idx],
        y_int[te_ood_idx],
        ood_bundle["all_universal_rate_invariant"],
        class_names=CONTROLLED_PROTOCOLS,
        alpha=0.05,
        subspace_cols=RI_SUBSPACE_COLS,
        sps_col=RI_SPS_VALID_COL,
    )

    # Per-unseen-protocol OOD AUROC breakdown (comparing against matched SNR >= 0 dB ID test windows,
    # using subspace Mahalanobis fitted on tr_ood_idx and calibrated strictly on ID cal_ood_idx)
    te_hi_idx = [i for i in te_ood_idx if snrs[i] >= 0.0] or te_ood_idx
    z_tr_m, mu_m, std_m = _standardize_fit(x_ctrl_ri[tr_ood_idx])
    tr_sps_m = (x_ctrl_ri[tr_ood_idx, RI_SPS_VALID_COL] > 0.5) if RI_SPS_VALID_COL is not None else None
    cal_sps_m = (x_ctrl_ri[cal_ood_idx, RI_SPS_VALID_COL] > 0.5) if RI_SPS_VALID_COL is not None else None
    te_hi_sps_m = (x_ctrl_ri[te_hi_idx, RI_SPS_VALID_COL] > 0.5) if RI_SPS_VALID_COL is not None else None
    mahal_m = _fit_shrinkage_mahalanobis_model(
        z_tr_m,
        y_int[tr_ood_idx],
        len(CONTROLLED_PROTOCOLS),
        subspace_cols=RI_SUBSPACE_COLS,
        sps_mask=tr_sps_m,
    )
    _, _, cal_mat_m = _score_shrinkage_mahalanobis(
        mahal_m,
        _standardize_apply(x_ctrl_ri[cal_ood_idx], mu_m, std_m),
        sps_mask=cal_sps_m,
        use_max_family=True,
    )
    y_cal_m = y_int[cal_ood_idx]
    cls_scales_m = np.asarray(
        [
            max(0.5, float(np.median(cal_mat_m[y_cal_m == c, c]))) if np.any(y_cal_m == c) else 1.0
            for c in range(len(CONTROLLED_PROTOCOLS))
        ],
        dtype=np.float64,
    )
    _, id_scores_m, _ = _score_shrinkage_mahalanobis(
        mahal_m, _standardize_apply(x_ctrl_ri[te_hi_idx], mu_m, std_m), sps_mask=te_hi_sps_m, class_scales=cls_scales_m
    )
    per_ood_proto_auroc: dict[str, Any] = {}
    x_ood_ri = ood_bundle["all_universal_rate_invariant"]
    ood_protos_arr = np.asarray([c["protocol"] for c in suite["ood_controls"]])
    for op in UNSEEN_OOD_PROTOCOLS:
        omask = ood_protos_arr == op
        if np.any(omask):
            op_sps = (x_ood_ri[omask, RI_SPS_VALID_COL] > 0.5) if RI_SPS_VALID_COL is not None else None
            _, ood_s, _ = _score_shrinkage_mahalanobis(
                mahal_m, _standardize_apply(x_ood_ri[omask], mu_m, std_m), sps_mask=op_sps, class_scales=cls_scales_m
            )
            per_ood_proto_auroc[op] = _roc_auroc_and_fpr95(id_scores_m, ood_s)
    conformal_ctrl["per_unseen_ood_auroc"] = per_ood_proto_auroc

    # Leave-One-Protocol-Out (LOPO) OOD AUROC across the 8 distinct protocol families
    lopo_ood: dict[str, Any] = {}
    lopo_aurocs: list[float] = []
    for hold_idx, hold_proto in enumerate(CONTROLLED_PROTOCOLS):
        id_mask = y_int != hold_idx
        ood_mask = y_int == hold_idx
        idx_id = np.nonzero(id_mask)[0]
        perm_id = split_rng.permutation(idx_id)
        half = len(perm_id) // 2
        tr_h, te_h = perm_id[:half], perm_id[half:]
        y_tr_h = np.asarray([c if c < hold_idx else c - 1 for c in y_int[tr_h]], dtype=np.int64)
        z_tr_h, mu_h, std_h = _standardize_fit(x_ctrl_ri[tr_h])
        m_h = _fit_shrinkage_mahalanobis_model(z_tr_h, y_tr_h, len(CONTROLLED_PROTOCOLS) - 1)
        _, d_id_h, _ = _score_shrinkage_mahalanobis(m_h, _standardize_apply(x_ctrl_ri[te_h], mu_h, std_h))
        _, d_ood_h, _ = _score_shrinkage_mahalanobis(m_h, _standardize_apply(x_ctrl_ri[ood_mask], mu_h, std_h))
        roc_h = _roc_auroc_and_fpr95(d_id_h, d_ood_h)
        lopo_ood[hold_proto] = roc_h
        if math.isfinite(roc_h["auroc"]):
            lopo_aurocs.append(roc_h["auroc"])
    conformal_ctrl["lopo_protocol_ood"] = lopo_ood
    conformal_ctrl["lopo_mean_ood_auroc"] = round(float(np.mean(lopo_aurocs)) if lopo_aurocs else 0.0, 4)

    return {
        "controlled_suite": ctrl_results,
        "multi_roi_eval": multi_roi_eval,
        "l0_abstention": l0_abstention,
        "controlled_protocol_ood": conformal_ctrl,
    }


def evaluate_wild_rf_captures(
    cache_dir: str | Path | None = None,
    *,
    extractor: UniversalEMInvariantExtractor,
    max_windows_per_capture: int = 16,
    window_len: int = 8192,
    require_wild_protocols: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate zero-training physical separability on cached real-world wild RF captures.

    Strictly groups every CV fold by parent `capture_id` (zero same-capture leakage).
    """
    resolved_dir = resolve_wild_rf_cache_dir(cache_dir)
    captures = load_cached_wild_captures(resolved_dir, verified_only=True)
    verified_protocols = sorted({str(c["protocol"]) for c in captures})

    if require_wild_protocols > 0 and len(verified_protocols) < int(require_wild_protocols):
        raise RuntimeError(
            f"Found {len(verified_protocols)} verified wild protocols in cache ({verified_protocols}), "
            f"fewer than required --require-wild-protocols={require_wild_protocols}."
        )

    if not captures:
        return {
            "num_verified_captures": 0,
            "num_verified_protocols": 0,
            "verified_protocols": [],
            "per_capture_diagnostics": [],
            "protocol_loco": {},
            "modulation_family_loco": {},
            "wild_unseen_protocol_ood": {},
        }

    all_windows: list[np.ndarray] = []
    win_capture_ids: list[str] = []
    win_protocols: list[str] = []
    win_families: list[str] = []
    per_capture_ranges: list[tuple[dict[str, Any], int, int]] = []

    for cap in captures:
        wins = iter_capture_windows(
            cap["iq"],
            window_len=window_len,
            stride=window_len,
            min_rms=1e-6,
            max_windows=max_windows_per_capture,
        )
        i0 = len(all_windows)
        all_windows.extend(wins)
        i1 = len(all_windows)
        cid = str(cap["capture_id"])
        proto = str(cap["protocol"])
        fam = str(cap.get("modulation_family", proto))
        win_capture_ids.extend([cid] * (i1 - i0))
        win_protocols.extend([proto] * (i1 - i0))
        win_families.extend([fam] * (i1 - i0))
        per_capture_ranges.append((cap, i0, i1))

    bundle = extract_feature_bundle(all_windows, extractor=extractor, include_v22=True)

    per_capture_diag: list[dict[str, Any]] = []
    for cap, i0, i1 in per_capture_ranges:
        n_w = i1 - i0
        if n_w == 0:
            per_capture_diag.append(
                {
                    "capture_id": cap["capture_id"],
                    "protocol": cap["protocol"],
                    "modulation_family": cap.get("modulation_family", ""),
                    "hardware": cap.get("hardware", "unknown"),
                    "sample_rate_hz": cap.get("sample_rate_hz"),
                    "num_windows": 0,
                    "info_gate": "NO_WINDOWS",
                }
            )
            continue
        telem_slice = bundle["telemetry"][i0:i1]
        gates = [t["info_gate"] for t in telem_slice]
        info_ok_cnt = sum(1 for g in gates if g == "INFO_OK")
        dominant_gate = "INFO_OK" if info_ok_cnt >= max(1, n_w // 2) else gates[0]
        per_capture_diag.append(
            {
                "capture_id": cap["capture_id"],
                "protocol": cap["protocol"],
                "modulation_family": cap.get("modulation_family", ""),
                "hardware": cap.get("hardware", "unknown"),
                "sample_rate_hz": cap.get("sample_rate_hz"),
                "num_samples": int(cap["iq"].shape[0]),
                "num_windows": int(n_w),
                "info_gate": dominant_gate,
                "info_ok_rate": round(float(info_ok_cnt) / float(n_w), 4),
                "mean_valid_gate": round(float(np.mean(bundle["valid_gate"][i0:i1])), 4),
                "mean_num_rois": round(float(np.mean([t["num_rois"] for t in telem_slice])), 3),
                "mean_cfar_peak_snr_db": round(float(np.mean([t["cfar_peak_snr_db"] for t in telem_slice])), 2),
                "mean_cp_peak_mag": round(float(np.mean([t["cp_peak_mag"] for t in telem_slice])), 4),
                "mean_caf_alpha_prominence": round(float(np.mean([t["caf_alpha_prominence"] for t in telem_slice])), 2),
                "mean_c42_signed_log": round(float(np.mean([t["c42_signed_log"] for t in telem_slice])), 4),
                "mean_chirp_linearity": round(float(np.mean([t["chirp_linearity"] for t in telem_slice])), 4),
            }
        )

    def _run_loco_eval(label_seq: Sequence[str], *, exclude_labels: set[str] | None = None) -> dict[str, Any]:
        # Strictly select classes that have >= 2 independent parent captures (`capture_id`)!
        caps_per_label: dict[str, set[str]] = {}
        for lbl, cid in zip(label_seq, win_capture_ids):
            if exclude_labels and lbl in exclude_labels:
                continue
            caps_per_label.setdefault(lbl, set()).add(cid)

        eligible_labels = sorted(lbl for lbl, cset in caps_per_label.items() if len(cset) >= 2)
        if len(eligible_labels) < 2:
            return {
                "eligible_labels": eligible_labels,
                "m_c_captures_per_class": {k: len(v) for k, v in sorted(caps_per_label.items())},
                "note": "Need >= 2 classes with >= 2 independent parent captures for capture-disjoint LOCO CV.",
            }

        keep_idx = np.asarray([i for i, lbl in enumerate(label_seq) if lbl in eligible_labels], dtype=np.int64)
        lbl_to_id = {lbl: idx for idx, lbl in enumerate(eligible_labels)}
        y_sub = np.asarray([lbl_to_id[label_seq[i]] for i in keep_idx], dtype=np.int64)
        caps_sub = [win_capture_ids[i] for i in keep_idx]
        splits = _stratified_group_cv_splits(y_sub.tolist(), caps_sub, max_loco_groups=25, n_folds=10)

        res: dict[str, Any] = {
            "eligible_labels": eligible_labels,
            "m_c_captures_per_class": {lbl: len(caps_per_label[lbl]) for lbl in eligible_labels},
            "num_windows": int(len(keep_idx)),
            "num_captures": len(set(caps_sub)),
        }
        for fam_key in (
            "v22_only",
            "hw_tf",
            "caf",
            "cum",
            "inst",
            "all_universal",
            "all_universal_rate_invariant",
            "all_universal_with_roi",
        ):
            res[fam_key] = _evaluate_splits_with_classifiers(
                bundle[fam_key][keep_idx], y_sub, eligible_labels, splits, seed=seed
            )
        return res

    protocol_loco = _run_loco_eval(win_protocols)
    # Exclude MULTI_EMITTER composite band from single-emitter modulation family classification
    family_loco = _run_loco_eval(win_families, exclude_labels={"MULTI_EMITTER"})

    # Protocol-level Unseen OOD evaluation on real wild captures:
    # 1. Always log exact m_c_total and m_c_cal per class across verified captures with windows.
    # 2. Always evaluate full-LOCO Shrinkage Mahalanobis AUROC across all m_c_total >= 2 protocols
    #    (both vs unseen m_c_total == 1 protocols when present, and LOPO across m_c_total >= 2).
    # 3. When >= 2 ID protocols have m_c_total >= 24 (m_c_cal >= 19), run capture-level split-conformal
    #    OOD calibration at alpha=0.05; if 19 <= m_c_total < 24, run capture-level Jackknife+/CV+ fallback.
    wild_ood: dict[str, Any] = {}
    multi_protos = protocol_loco.get("eligible_labels", [])
    caps_all_by_proto: dict[str, set[str]] = {}
    for p, cid in zip(win_protocols, win_capture_ids):
        caps_all_by_proto.setdefault(p, set()).add(cid)
    m_c_total_all = {p: len(cset) for p, cset in sorted(caps_all_by_proto.items())}

    if len(multi_protos) >= 2:
        x_ri = bundle["all_universal_rate_invariant"]
        id_idx = np.asarray([i for i, p in enumerate(win_protocols) if p in multi_protos], dtype=np.int64)
        ood_idx = np.asarray([i for i, p in enumerate(win_protocols) if p not in multi_protos], dtype=np.int64)
        p_to_id = {p: idx for idx, p in enumerate(multi_protos)}
        y_id = np.asarray([p_to_id[win_protocols[i]] for i in id_idx], dtype=np.int64)
        caps_id = [win_capture_ids[i] for i in id_idx]

        # Capture-disjoint LOCO ID Mahalanobis distances across m_c_total >= 2
        id_dists: list[np.ndarray] = []
        for tr, te in _stratified_group_cv_splits(y_id.tolist(), caps_id, max_loco_groups=25, n_folds=10):
            z_tr, mu, std = _standardize_fit(x_ri[id_idx[tr]])
            model = _fit_shrinkage_mahalanobis_model(z_tr, y_id[tr], len(multi_protos))
            z_te = _standardize_apply(x_ri[id_idx[te]], mu, std)
            _, d_te, _ = _score_shrinkage_mahalanobis(model, z_te)
            id_dists.append(d_te)
        id_dist_arr = np.concatenate(id_dists, axis=0) if id_dists else np.zeros((0,), dtype=np.float64)

        # Leave-One-Protocol-Out (LOPO) Shrinkage Mahalanobis across m_c_total >= 2
        lopo_rng = np.random.default_rng(int(seed) + 505)
        lopo_ood: dict[str, Any] = {}
        lopo_aurocs: list[float] = []
        for hold_idx, hold_proto in enumerate(multi_protos):
            sub_id_caps = sorted({caps_id[j] for j in range(len(id_idx)) if y_id[j] != hold_idx})
            if len(sub_id_caps) < 2:
                continue
            perm_caps = lopo_rng.permutation(np.asarray(sub_id_caps)).tolist()
            half_c = max(1, len(perm_caps) // 2)
            tr_cap_set = set(perm_caps[:half_c])
            tr_h = [j for j in range(len(id_idx)) if y_id[j] != hold_idx and caps_id[j] in tr_cap_set]
            te_h = [j for j in range(len(id_idx)) if y_id[j] != hold_idx and caps_id[j] not in tr_cap_set]
            ood_h = [j for j in range(len(id_idx)) if y_id[j] == hold_idx]
            if not tr_h or not te_h or not ood_h:
                continue
            y_tr_h = np.asarray([y_id[j] if y_id[j] < hold_idx else y_id[j] - 1 for j in tr_h], dtype=np.int64)
            z_tr_h, mu_h, std_h = _standardize_fit(x_ri[id_idx[tr_h]])
            m_h = _fit_shrinkage_mahalanobis_model(z_tr_h, y_tr_h, len(multi_protos) - 1)
            _, d_id_h, _ = _score_shrinkage_mahalanobis(m_h, _standardize_apply(x_ri[id_idx[te_h]], mu_h, std_h))
            _, d_ood_h, _ = _score_shrinkage_mahalanobis(m_h, _standardize_apply(x_ri[id_idx[ood_h]], mu_h, std_h))
            roc_h = _roc_auroc_and_fpr95(d_id_h, d_ood_h)
            lopo_ood[hold_proto] = roc_h
            if math.isfinite(roc_h["auroc"]):
                lopo_aurocs.append(roc_h["auroc"])
        lopo_mean_auroc = round(float(np.mean(lopo_aurocs)) if lopo_aurocs else float("nan"), 4)

        if len(ood_idx) > 0:
            z_full, mu_f, std_f = _standardize_fit(x_ri[id_idx])
            model_full = _fit_shrinkage_mahalanobis_model(z_full, y_id, len(multi_protos))
            z_ood = _standardize_apply(x_ri[ood_idx], mu_f, std_f)
            _, ood_dists, _ = _score_shrinkage_mahalanobis(model_full, z_ood)
            roc_full = _roc_auroc_and_fpr95(id_dist_arr, ood_dists)
        else:
            roc_full = {"auroc": lopo_mean_auroc, "fpr_at_95_tpr": float("nan")}

        m_c_map = protocol_loco["m_c_captures_per_class"]
        min_mc_all = min(m_c_map.values()) if m_c_map else 0

        # Check conformal regimes on core classes
        conformal_id_protos = sorted(p for p in multi_protos if m_c_total_all.get(p, 0) >= 24)
        jackknife_id_protos = sorted(p for p in multi_protos if m_c_total_all.get(p, 0) >= 19)

        conformal_block: dict[str, Any] = {}
        m_c_cal_map: dict[str, int] = {p: 0 for p in multi_protos}
        if len(conformal_id_protos) >= 2:
            conf_rng = np.random.default_rng(int(seed) + 909)
            conf_p_to_id = {p: idx for idx, p in enumerate(conformal_id_protos)}
            tr_c_idx: list[int] = []
            cal_c_idx: list[int] = []
            te_c_idx: list[int] = []
            for p in conformal_id_protos:
                p_caps = sorted({win_capture_ids[i] for i, wp in enumerate(win_protocols) if wp == p})
                perm = conf_rng.permutation(np.asarray(p_caps)).tolist()
                m_p = len(perm)
                n_cal = max(19, min(m_p - 5, int(round(0.65 * m_p))))
                rem = m_p - n_cal
                n_tr = max(3, (rem * 3) // 5)
                tr_set = set(perm[:n_tr])
                cal_set = set(perm[n_tr : n_tr + n_cal])
                te_set = set(perm[n_tr + n_cal :])
                m_c_cal_map[p] = len(cal_set)
                for i, (wp, cid) in enumerate(zip(win_protocols, win_capture_ids)):
                    if wp != p:
                        continue
                    if cid in tr_set:
                        tr_c_idx.append(i)
                    elif cid in cal_set:
                        cal_c_idx.append(i)
                    elif cid in te_set:
                        te_c_idx.append(i)
            ood_c_idx = [i for i, wp in enumerate(win_protocols) if wp not in conf_p_to_id]
            y_all_conf = np.asarray([conf_p_to_id.get(wp, -1) for wp in win_protocols], dtype=np.int64)
            x_ood_conf = x_ri[ood_c_idx] if ood_c_idx else np.zeros((0, x_ri.shape[1]), dtype=x_ri.dtype)
            split_res = _split_conformal_ood_eval(
                x_ri[tr_c_idx],
                y_all_conf[tr_c_idx],
                x_ri[cal_c_idx],
                y_all_conf[cal_c_idx],
                [win_capture_ids[i] for i in cal_c_idx],
                x_ri[te_c_idx],
                y_all_conf[te_c_idx],
                x_ood_conf,
                class_names=conformal_id_protos,
                alpha=0.05,
                subspace_cols=RI_SUBSPACE_COLS if x_ri.shape[1] == len(RATE_INVARIANT_GLOBAL_NAMES) else None,
                sps_col=RI_SPS_VALID_COL if x_ri.shape[1] == len(RATE_INVARIANT_GLOBAL_NAMES) else None,
            )
            conformal_block = {
                "conformal_method": "split_conformal",
                "split_conformal_feasible": bool(split_res["conformal_feasible"]),
                "conformal_alpha_005_feasible": bool(split_res["conformal_feasible"]),
                "conformal_id_protocols": conformal_id_protos,
                "conformal_ood_protocols": sorted({win_protocols[i] for i in ood_c_idx}),
                "min_m_c": split_res["min_m_c"],
                "min_possible_p_value": split_res["min_possible_p_value"],
                "required_m_c_for_alpha": split_res["required_m_c_for_alpha"],
                "id_conformal_coverage": split_res["id_conformal_coverage"],
                "id_false_unknown_rate": split_res["id_false_unknown_rate"],
                "ood_rejection_rate": split_res["ood_rejection_rate"],
                "split_conformal_ood_auroc": split_res["ood_auroc"],
                "split_conformal_fpr_at_95_tpr": split_res["fpr_at_95_tpr"],
                "conformal_note": (
                    f"Split-conformal alpha=0.05 active across {len(conformal_id_protos)} ID protocols "
                    f"(min m_c_cal={split_res['min_m_c']} >= 19) vs {len({win_protocols[i] for i in ood_c_idx})} OOD protocols."
                ),
            }
        elif len(jackknife_id_protos) >= 2:
            jk_p_to_id = {p: idx for idx, p in enumerate(jackknife_id_protos)}
            jk_id_idx = [i for i, wp in enumerate(win_protocols) if wp in jk_p_to_id]
            jk_ood_idx = [i for i, wp in enumerate(win_protocols) if wp not in jk_p_to_id]
            y_jk = np.asarray([jk_p_to_id[win_protocols[i]] for i in jk_id_idx], dtype=np.int64)
            x_ood_jk = x_ri[jk_ood_idx] if jk_ood_idx else np.zeros((0, x_ri.shape[1]), dtype=x_ri.dtype)
            jk_res = _jackknife_cv_plus_ood_eval(
                x_ri[jk_id_idx],
                y_jk,
                [win_capture_ids[i] for i in jk_id_idx],
                x_ood_jk,
                class_names=jackknife_id_protos,
                alpha=0.05,
                n_folds=10,
            )
            for p, v in jk_res["m_c_cal_per_class"].items():
                m_c_cal_map[p] = v
            conformal_block = {
                "conformal_method": "jackknife_cv_plus",
                "split_conformal_feasible": False,
                "conformal_alpha_005_feasible": False,
                "jackknife_plus_feasible": jk_res["jackknife_plus_feasible"],
                "conformal_id_protocols": jackknife_id_protos,
                "conformal_ood_protocols": sorted({win_protocols[i] for i in jk_ood_idx}),
                "min_m_c": jk_res["min_m_c"],
                "min_possible_p_value": jk_res["min_possible_p_value"],
                "required_m_c_for_alpha": 19,
                "id_conformal_coverage": jk_res["id_conformal_coverage"],
                "id_false_unknown_rate": jk_res["id_false_unknown_rate"],
                "ood_rejection_rate": jk_res["ood_rejection_rate"],
                "jackknife_ood_auroc": jk_res["ood_auroc"],
                "jackknife_fpr_at_95_tpr": jk_res["fpr_at_95_tpr"],
                "conformal_note": (
                    f"19 <= m_c_total < 24 on {len(jackknife_id_protos)} protocols; split-conformal infeasible "
                    f"(m_c_cal < 19), reporting capture-level CV+/Jackknife+ conformal OOD fallback + full-LOCO AUROC."
                ),
            }
        else:
            conformal_block = {
                "conformal_method": "none_insufficient_captures",
                "split_conformal_feasible": False,
                "conformal_alpha_005_feasible": False,
                "min_m_c": int(min_mc_all),
                "min_possible_p_value": round(1.0 / float(min_mc_all + 1), 4),
                "required_m_c_for_alpha": 19,
                "conformal_note": (
                    f"Real wild cache has min m_c={min_mc_all} independent captures per protocol (< 19 required for "
                    f"alpha=0.05 split-conformal); reporting continuous Shrinkage Mahalanobis AUROC."
                ),
            }

        wild_ood = {
            "known_id_protocols": multi_protos,
            "unseen_ood_protocols": sorted({win_protocols[i] for i in ood_idx}),
            "m_c_per_class": m_c_map,
            "m_c_total_per_class": m_c_total_all,
            "m_c_cal_per_class": m_c_cal_map,
            "lopo_mean_ood_auroc": lopo_mean_auroc,
            "lopo_protocol_ood": lopo_ood,
            **roc_full,
            **conformal_block,
        }

    return {
        "num_verified_captures": len(captures),
        "num_verified_protocols": len(verified_protocols),
        "verified_protocols": verified_protocols,
        "total_windows": len(all_windows),
        "per_capture_diagnostics": per_capture_diag,
        "protocol_loco": protocol_loco,
        "modulation_family_loco": family_loco,
        "wild_unseen_protocol_ood": wild_ood,
        "_captures_cache": captures,  # internal reference stripped before JSON dump
    }


def run_benchmark(
    *,
    cache_dir: str | Path | None = None,
    out_json: str | Path | None = None,
    html_report: str | Path | None = None,
    require_wild_protocols: int = 0,
    max_windows_per_capture: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full CPU separability benchmark (controlled + real wild RF) and export optional JSON/HTML."""
    extractor = UniversalEMInvariantExtractor()

    wild_res = evaluate_wild_rf_captures(
        cache_dir=cache_dir,
        extractor=extractor,
        max_windows_per_capture=max_windows_per_capture,
        require_wild_protocols=require_wild_protocols,
        seed=seed,
    )
    captures = wild_res.pop("_captures_cache", [])

    ctrl_all = evaluate_controlled_suite(extractor=extractor, seed=seed)
    cpu_lat = measure_cpu_latency_ms(extractor=extractor, window_len=8192, n_repeats=8, seed=seed)

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "seed": int(seed),
        "cpu_latency_ms": cpu_lat,
        "controlled_suite": ctrl_all["controlled_suite"],
        "multi_roi_eval": ctrl_all["multi_roi_eval"],
        "l0_abstention": ctrl_all["l0_abstention"],
        "protocol_ood": {
            "controlled_lopo_ood_auroc": ctrl_all["controlled_protocol_ood"].get("lopo_mean_ood_auroc"),
            "controlled_ood_auroc": ctrl_all["controlled_protocol_ood"].get("ood_auroc"),
            "controlled_split_conformal": ctrl_all["controlled_protocol_ood"],
            "wild_unseen_ood_auroc": wild_res.get("wild_unseen_protocol_ood", {}).get("auroc"),
            "wild_unseen_protocol_ood": wild_res.get("wild_unseen_protocol_ood", {}),
        },
        "wild_rf": wild_res,
    }

    if out_json is not None:
        jp = Path(out_json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if html_report is not None:
        # Pick featured wideband capture (prefer multi-emitter wild capture if cached, else controlled 3-emitter scene)
        featured_cap = next((c for c in captures if c.get("is_wideband_multi_emitter")), None)
        if featured_cap is None and captures:
            featured_cap = captures[0]
        if featured_cap is not None:
            iq_vis = featured_cap["iq"][:16384]
            payload = compute_waterfall_payload(
                iq_vis,
                sample_rate_hz=featured_cap.get("sample_rate_hz"),
                k_max_roi=4,
                extractor=extractor,
                capture_id=str(featured_cap.get("capture_id", "")),
                protocol=str(featured_cap.get("protocol", "")),
                modulation_family=str(featured_cap.get("modulation_family", "")),
            )
        else:
            suite_vis = build_controlled_multiemitter_suite(seed=seed)
            sc0 = suite_vis["wideband_scenes"][0]
            payload = compute_waterfall_payload(
                sc0["iq"],
                k_max_roi=4,
                extractor=extractor,
                capture_id=str(sc0["scene_id"]),
                protocol="MULTI_EMITTER_SYNTH",
                modulation_family="MULTI_EMITTER",
            )
        export_waterfall_report(
            payload,
            html_report,
            title="Qwen3.5-4B-EM Wild RF Separability & Multi-ROI Waterfall Report",
            benchmark_summary=report,
        )

    return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Qwen3.5-4B-EM Universal RF CPU Separability Benchmark")
    p.add_argument("--cache-dir", type=str, default=None, help="Wild RF cache directory")
    p.add_argument("--out-json", type=str, default=None, help="Output JSON report path")
    p.add_argument("--html-report", type=str, default=None, help="Output self-contained HTML waterfall/benchmark report path")
    p.add_argument("--require-wild-protocols", type=int, default=0, help="Fail non-zero if fewer than N verified wild protocols exist")
    p.add_argument("--max-windows-per-capture", type=int, default=16, help="Max 8192-sample windows per cached capture")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        report = run_benchmark(
            cache_dir=args.cache_dir,
            out_json=args.out_json,
            html_report=args.html_report,
            require_wild_protocols=int(args.require_wild_protocols),
            max_windows_per_capture=int(args.max_windows_per_capture),
            seed=int(args.seed),
        )
    except RuntimeError as exc:
        print(f"[wild_rf_benchmark] ERROR: {exc}", file=sys.stderr)
        return 2

    ctrl = report["controlled_suite"]
    wild = report["wild_rf"]
    print(
        json.dumps(
            {
                "controlled_all_universal_macro_f1": ctrl["all_universal"]["best_classifier"]["macro_f1"],
                "controlled_v22_only_macro_f1": ctrl["v22_only"]["best_classifier"]["macro_f1"],
                "cross_fs_rate_invariant_macro_f1": ctrl["cross_fs_rate_invariant"]["cross_fs_macro_f1"],
                "cross_fs_drop": ctrl["cross_fs_rate_invariant"]["unknown_fs_drop"],
                "multi_roi_recall_iou_030": report["multi_roi_eval"]["recall_iou_ge_030"],
                "l0_awgn_abstain_rate": report["l0_abstention"]["awgn_abstain_rate"],
                "controlled_lopo_ood_auroc": report["protocol_ood"]["controlled_lopo_ood_auroc"],
                "controlled_ood_auroc": report["protocol_ood"]["controlled_ood_auroc"],
                "wild_verified_protocols": wild.get("num_verified_protocols", 0),
                "wild_protocol_loco_macro_f1": wild.get("protocol_loco", {}).get("all_universal", {}).get("best_classifier", {}).get("macro_f1"),
                "wild_family_loco_macro_f1": wild.get("modulation_family_loco", {}).get("all_universal", {}).get("best_classifier", {}).get("macro_f1"),
                "wild_unseen_ood_auroc": report["protocol_ood"]["wild_unseen_ood_auroc"],
                "cpu_total_ms_per_8192_win": report["cpu_latency_ms"]["total_extract_ms"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CAF_RATE_INVARIANT_MASK",
    "CONTROLLED_PROTOCOLS",
    "GLOBAL_FEATURE_NAMES",
    "HW_RATE_INVARIANT_MASK",
    "RATE_INVARIANT_GLOBAL_MASK",
    "UNSEEN_OOD_PROTOCOLS",
    "build_controlled_multiemitter_suite",
    "evaluate_controlled_suite",
    "evaluate_wideband_multi_roi",
    "evaluate_wild_rf_captures",
    "extract_feature_bundle",
    "main",
    "measure_cpu_latency_ms",
    "run_benchmark",
]
