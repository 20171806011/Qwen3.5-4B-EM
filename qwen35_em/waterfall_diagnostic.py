"""Pure-NumPy/Torch STFT Waterfall & Offline Self-Contained HTML/SVG Diagnostic Generator.

Generates structured JSON payloads and zero-dependency offline HTML reports (inline CSS,
inline SVG charts, and vanilla Canvas heatmap with SVG ROI overlay — zero external CDNs).
"""
from __future__ import annotations

import html as html_lib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .universal_em_invariants import (
    CAF_FEATURE_NAMES,
    CUM_FEATURE_NAMES,
    HW_TF_FEATURE_NAMES,
    INST_FEATURE_NAMES,
    UniversalEMInvariantExtractor,
    _as_complex_batch,
    _rms_and_unit_norm,
    _stft_power,
)


def _downsample_max_2d(arr: np.ndarray, max_t: int, max_f: int) -> np.ndarray:
    """Block-max downsample 2D `(T, F)` array to at most `(max_t, max_f)` preserving peaks."""
    t_len, f_len = arr.shape
    out = arr
    if t_len > max_t:
        edges = np.linspace(0, t_len, max_t + 1, dtype=int)
        rows = [np.max(out[edges[i] : max(edges[i] + 1, edges[i + 1]), :], axis=0) for i in range(max_t)]
        out = np.stack(rows, axis=0)
    if out.shape[1] > max_f:
        edges_f = np.linspace(0, out.shape[1], max_f + 1, dtype=int)
        cols = [np.max(out[:, edges_f[j] : max(edges_f[j] + 1, edges_f[j + 1])], axis=1) for j in range(max_f)]
        out = np.stack(cols, axis=1)
    return out


def _downsample_curve_peak_preserving(
    x_vals: np.ndarray,
    y_arrays: Sequence[np.ndarray],
    max_pts: int = 128,
) -> tuple[list[float], list[list[float]]]:
    """Downsample 1D curve(s) preserving local maxima in each bucket."""
    n = int(x_vals.shape[0])
    if n == 0:
        return [], [[] for _ in y_arrays]
    if n <= max_pts:
        return (
            [round(float(v), 6) for v in x_vals],
            [[round(float(v), 6) for v in arr] for arr in y_arrays],
        )
    edges = np.linspace(0, n, max_pts + 1, dtype=int)
    xs_out: list[float] = []
    ys_out: list[list[float]] = [[] for _ in y_arrays]
    primary = y_arrays[0]
    for i in range(max_pts):
        lo = int(edges[i])
        hi = max(lo + 1, int(edges[i + 1]))
        rel_idx = int(np.argmax(primary[lo:hi]))
        idx = lo + rel_idx
        xs_out.append(round(float(x_vals[idx]), 6))
        for k, arr in enumerate(y_arrays):
            ys_out[k].append(round(float(arr[idx]), 6))
    return xs_out, ys_out


def _format_freq_label(nu: float, sample_rate_hz: float | None) -> str:
    if sample_rate_hz is None or sample_rate_hz <= 0:
        return f"{nu:+.3f}"
    hz = nu * float(sample_rate_hz)
    a = abs(hz)
    if a >= 1e6:
        return f"{hz / 1e6:+.2f} MHz"
    if a >= 1e3:
        return f"{hz / 1e3:+.1f} kHz"
    return f"{hz:+.0f} Hz"


def _format_bw_label(bw_norm: float, sample_rate_hz: float | None) -> str:
    if sample_rate_hz is None or sample_rate_hz <= 0:
        return f"{bw_norm:.3f}"
    hz = bw_norm * float(sample_rate_hz)
    if hz >= 1e6:
        return f"{hz / 1e6:.2f} MHz"
    if hz >= 1e3:
        return f"{hz / 1e3:.1f} kHz"
    return f"{hz:.0f} Hz"


@torch.no_grad()
def compute_waterfall_payload(
    iq: torch.Tensor | np.ndarray,
    *,
    sample_rate_hz: float | None = None,
    k_max_roi: int = 4,
    n_fft: int = 256,
    hop: int = 64,
    max_time_bins: int = 160,
    max_freq_bins: int = 128,
    extractor: UniversalEMInvariantExtractor | None = None,
    capture_id: str = "",
    protocol: str = "",
    modulation_family: str = "",
) -> dict[str, Any]:
    """Compute STFT waterfall, CAF R(tau)/alpha curves, CUM constellation/fingerprint, and ROIs.

    Returns a strictly JSON-serializable dictionary suitable for `render_waterfall_html`.
    """
    ext = extractor if extractor is not None else UniversalEMInvariantExtractor()
    x_batch, _ = _as_complex_batch(iq)
    x_1 = x_batch[0:1]
    dev = x_1.device

    with torch.autocast(device_type=dev.type, enabled=False):
        extracted = ext.extract(x_1, sample_rate_hz=sample_rate_hz, k_max_roi=k_max_roi)
        u64, raw_rms, is_null = _rms_and_unit_norm(x_1, zero_mean=True, out_dtype=torch.complex128)
        n_samp = int(u64.shape[1])

        # 1. Waterfall STFT spectrogram in dB
        p2 = 1 << int(math.floor(math.log2(max(32, min(int(n_fft), max(32, n_samp // 4))))))
        eff_n_fft = max(32, min(int(n_fft), p2))
        eff_hop = max(8, min(int(hop), eff_n_fft // 2))
        _, pwr64, _ = _stft_power(u64, win_len=eff_n_fft, hop_len=eff_hop)
        pwr_np = pwr64[0].detach().cpu().numpy()  # [T, F]
        pwr_ds = _downsample_max_2d(pwr_np, max_t=max_time_bins, max_f=max_freq_bins)

        if bool(is_null[0].item()) or float(np.max(pwr_ds)) <= 1e-18:
            spec_db = np.full_like(pwr_ds, -60.0, dtype=np.float32)
            db_min, db_max = -60.0, 0.0
        else:
            ref = float(np.max(pwr_ds))
            rel_db = 10.0 * np.log10(np.maximum(pwr_ds / max(ref, 1e-18), 1e-6))
            spec_db = np.clip(rel_db, -55.0, 0.0).astype(np.float32)
            db_min = round(float(np.percentile(spec_db, 5.0)), 2)
            db_max = 0.0

        # 2. CAF CP R(tau) & alpha-profile curves
        u_pad = u64
        if u_pad.shape[1] < 32:
            u_pad = torch.nn.functional.pad(u_pad, (0, 32 - u_pad.shape[1]))
        n_caf = int(u_pad.shape[1])
        n_fft_ac = 1 << (2 * n_caf - 1).bit_length()
        u_f = torch.fft.fft(u_pad, n=n_fft_ac, dim=-1)
        r_full = torch.fft.ifft(u_f * torch.conj(u_f), dim=-1)[0, :n_caf]
        r0 = max(1e-18, float(r_full[0].real.item()))
        tau_hi = max(4, min(2048, n_caf // 4))
        tau_lo = min(16, max(2, tau_hi // 2))
        if tau_hi <= tau_lo:
            tau_lo = max(1, tau_hi - 2)
        cp_mags = (r_full[tau_lo : tau_hi + 1].abs() / r0).detach().cpu().numpy()
        cp_taus = np.arange(tau_lo, tau_hi + 1, dtype=np.float64)
        taus_ds, (cp_mags_ds,) = _downsample_curve_peak_preserving(cp_taus, [cp_mags], max_pts=128)

        n_fft_alpha = 1 << (n_caf - 1).bit_length()
        freqs_a = torch.fft.fftfreq(n_fft_alpha, d=1.0, device=dev).to(torch.float32)
        pos_bins = torch.nonzero((freqs_a > (2.0 / float(n_fft_alpha))) & (freqs_a <= 0.5), as_tuple=False).squeeze(-1)
        neg_bins = torch.nonzero((freqs_a < -(2.0 / float(n_fft_alpha))) & (freqs_a >= -0.5), as_tuple=False).squeeze(-1)
        if pos_bins.numel() == 0:
            pos_bins = torch.arange(1, max(2, n_fft_alpha // 2), device=dev)

        lags = [tau for tau in (0, 1, 2, 4, 8) if tau < max(1, n_caf // 2)] or [0]
        conj_list: list[torch.Tensor] = []
        nonconj_list: list[torch.Tensor] = []
        for tau in lags:
            u_a = u_pad if tau == 0 else u_pad[:, tau:]
            u_b = u_pad if tau == 0 else u_pad[:, :-tau]
            m_len = max(1, int(u_a.shape[1]))
            yc = u_a * u_b
            ync = u_a * torch.conj(u_b)
            yc = yc - yc.mean(dim=-1, keepdim=True)
            ync = ync - ync.mean(dim=-1, keepdim=True)
            sc = torch.fft.fft(yc, n=n_fft_alpha, dim=-1) / float(m_len)
            snc = torch.fft.fft(ync, n=n_fft_alpha, dim=-1) / float(m_len)
            p_c_pos = sc[0, pos_bins].abs()
            if neg_bins.numel() > 0:
                p_c_neg = sc[0, neg_bins].abs().flip(-1)
                k_min = min(p_c_pos.numel(), p_c_neg.numel())
                p_c = p_c_pos.clone()
                p_c[:k_min] = torch.maximum(p_c_pos[:k_min], p_c_neg[:k_min])
            else:
                p_c = p_c_pos
            conj_list.append(p_c)
            nonconj_list.append(snc[0, pos_bins].abs())

        prof_c = torch.stack(conj_list, dim=0).amax(dim=0).detach().cpu().numpy()
        prof_nc = torch.stack(nonconj_list, dim=0).amax(dim=0).detach().cpu().numpy()
        alpha_np = freqs_a[pos_bins].detach().cpu().numpy()
        alphas_ds, (prof_c_ds, prof_nc_ds) = _downsample_curve_peak_preserving(
            alpha_np, [prof_c, prof_nc], max_pts=128
        )

        # 3. Derotated IQ constellation subsample (<= 360 points)
        constellation: list[list[float]] = []
        if not bool(is_null[0].item()) and n_caf >= 8:
            nu_hat = ext.cum_op._estimate_blind_cfo(u_pad)
            n_idx = torch.arange(n_caf, dtype=torch.float64, device=dev).unsqueeze(0) - 0.5 * float(n_caf - 1)
            ang = (-2.0 * math.pi) * nu_hat.unsqueeze(1) * n_idx
            u_derot = (u_pad * torch.complex(torch.cos(ang), torch.sin(ang)))[0].detach().cpu().numpy()
            step = max(1, len(u_derot) // 360)
            pts = u_derot[::step][:360]
            # Align dominant axis only visually? Keep raw derotated IQ so U(1) rotation is authentic
            constellation = [[round(float(p.real), 4), round(float(p.imag), 4)] for p in pts]

    hw_vec = extracted["hw_tf_feats"][0].detach().cpu().tolist()
    caf_vec = extracted["caf_feats"][0].detach().cpu().tolist()
    cum_vec = extracted["cum_feats"][0].detach().cpu().tolist()
    inst_vec = extracted["inst_feats"][0].detach().cpu().tolist()
    telem = dict(extracted["telemetry"][0])
    roi_boxes = [dict(b) for b in extracted["roi_boxes"][0]]

    return {
        "schema_version": "1.0",
        "metadata": {
            "capture_id": str(capture_id),
            "protocol": str(protocol),
            "modulation_family": str(modulation_family),
            "num_samples": int(n_samp),
            "sample_rate_hz": float(sample_rate_hz) if sample_rate_hz is not None else None,
            "n_fft": int(eff_n_fft),
            "hop": int(eff_hop),
            "time_bins": int(spec_db.shape[0]),
            "freq_bins": int(spec_db.shape[1]),
            "db_min": float(db_min),
            "db_max": float(db_max),
        },
        "telemetry": telem,
        "roi_boxes": roi_boxes,
        "waterfall": {
            "spectrogram_db": [[round(float(v), 2) for v in row] for row in spec_db],
        },
        "caf_curves": {
            "cp_taus": taus_ds,
            "cp_mag": cp_mags_ds,
            "alphas": alphas_ds,
            "conj_mag": prof_c_ds,
            "nonconj_mag": prof_nc_ds,
        },
        "constellation_iq": constellation,
        "features": {
            "hw_tf": {k: round(float(v), 5) for k, v in zip(HW_TF_FEATURE_NAMES, hw_vec)},
            "caf": {k: round(float(v), 5) for k, v in zip(CAF_FEATURE_NAMES, caf_vec)},
            "cum": {k: round(float(v), 5) for k, v in zip(CUM_FEATURE_NAMES, cum_vec)},
            "inst": {k: round(float(v), 5) for k, v in zip(INST_FEATURE_NAMES, inst_vec)},
        },
    }


def _svg_polyline_chart(
    xs: Sequence[float],
    series: Sequence[tuple[str, Sequence[float], str]],
    *,
    width: int = 520,
    height: int = 190,
    x_label: str = "",
    y_label: str = "",
    y_min: float = 0.0,
    y_max: float | None = None,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 46, 14, 16, 30
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    if not xs or not series or not series[0][1]:
        return (
            f'<svg viewBox="0 0 {width} {height}" class="chart-svg">'
            f'<text x="{width // 2}" y="{height // 2}" text-anchor="middle" fill="#8fa3bf" font-size="12">'
            f'No curve data</text></svg>'
        )

    x_lo = float(min(xs))
    x_hi = float(max(xs))
    if x_hi <= x_lo:
        x_hi = x_lo + 1.0
    all_y = [float(v) for _, ys, _ in series for v in ys]
    if y_max is None:
        ymax = max(0.05, max(all_y) * 1.12)
    else:
        ymax = float(y_max)
    ymin = float(y_min)
    if ymax <= ymin:
        ymax = ymin + 1.0

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg">',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#0b1322" stroke="#22324d" stroke-width="1"/>',
    ]
    # Grid lines
    for k in range(5):
        frac = k / 4.0
        yy = pad_t + ph * (1.0 - frac)
        val = ymin + (ymax - ymin) * frac
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + pw}" y2="{yy:.1f}" stroke="#19273e" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{yy + 3:.1f}" text-anchor="end" fill="#8fa3bf" font-size="10">{val:.2f}</text>')

    for k in range(5):
        frac = k / 4.0
        xx = pad_l + pw * frac
        val = x_lo + (x_hi - x_lo) * frac
        lbl = f"{val:.0f}" if abs(x_hi - x_lo) >= 8.0 else f"{val:.2f}"
        parts.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + ph}" stroke="#19273e" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{pad_t + ph + 14}" text-anchor="middle" fill="#8fa3bf" font-size="10">{lbl}</text>')

    for name, ys, color in series:
        pts: list[str] = []
        peak_x, peak_y, peak_val = pad_l, pad_t + ph, -1e18
        for x_v, y_v in zip(xs, ys):
            px = pad_l + ((float(x_v) - x_lo) / (x_hi - x_lo)) * pw
            py = pad_t + (1.0 - max(0.0, min(1.0, (float(y_v) - ymin) / (ymax - ymin)))) * ph
            pts.append(f"{px:.1f},{py:.1f}")
            if float(y_v) > peak_val:
                peak_val = float(y_v)
                peak_x, peak_y = px, py
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.8" points="{" ".join(pts)}"/>')
        if peak_val > 0.0:
            parts.append(f'<circle cx="{peak_x:.1f}" cy="{peak_y:.1f}" r="3.2" fill="{color}"/>')

    # Legend & axis captions
    leg_x = pad_l + 8
    for idx, (name, _, color) in enumerate(series):
        lx = leg_x + idx * 125
        parts.append(f'<rect x="{lx}" y="{pad_t + 6}" width="10" height="4" fill="{color}"/>')
        parts.append(f'<text x="{lx + 14}" y="{pad_t + 11}" fill="#d8e4f5" font-size="10">{html_lib.escape(name)}</text>')

    if x_label:
        parts.append(
            f'<text x="{pad_l + pw / 2:.1f}" y="{height - 3}" text-anchor="middle" fill="#9fb4cf" font-size="10">{html_lib.escape(x_label)}</text>'
        )
    if y_label:
        parts.append(
            f'<text x="12" y="{pad_t + ph / 2:.1f}" transform="rotate(-90 12 {pad_t + ph / 2:.1f})" text-anchor="middle" fill="#9fb4cf" font-size="10">{html_lib.escape(y_label)}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_cumulant_bar_chart(cum_dict: Mapping[str, float], width: int = 520, height: int = 210) -> str:
    items = list(cum_dict.items())
    if not items:
        return f'<svg viewBox="0 0 {width} {height}" class="chart-svg"></svg>'
    pad_l, pad_r, pad_t, pad_b = 148, 22, 12, 18
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    max_abs = max(1.0, max(abs(float(v)) for _, v in items))
    zero_x = pad_l + pw * 0.5
    row_h = ph / float(len(items))

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg">',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#0b1322" stroke="#22324d"/>',
        f'<line x1="{zero_x:.1f}" y1="{pad_t}" x2="{zero_x:.1f}" y2="{pad_t + ph}" stroke="#39527a" stroke-width="1"/>',
    ]
    for idx, (k, val) in enumerate(items):
        v = float(val)
        cy = pad_t + idx * row_h
        bh = max(4.0, row_h * 0.62)
        by = cy + (row_h - bh) * 0.5
        bar_w = (abs(v) / max_abs) * (pw * 0.46)
        bx = zero_x if v >= 0.0 else (zero_x - bar_w)
        col = "#38bdf8" if v >= 0.0 else "#fb7185"
        parts.append(
            f'<text x="{pad_l - 8}" y="{cy + row_h * 0.66:.1f}" text-anchor="end" fill="#c7d6ea" font-size="10">{html_lib.escape(k)}</text>'
        )
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(1.5, bar_w):.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
        tx = (bx + bar_w + 4) if v >= 0.0 else (bx - 4)
        anc = "start" if v >= 0.0 else "end"
        parts.append(f'<text x="{tx:.1f}" y="{cy + row_h * 0.66:.1f}" text-anchor="{anc}" fill="#9fb4cf" font-size="9.5">{v:+.3f}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_constellation(points: Sequence[Sequence[float]], size: int = 230) -> str:
    pad = 22
    side = size - 2 * pad
    cx = pad + side * 0.5
    cy = pad + side * 0.5
    scale = side / 4.2  # maps [-2.1, +2.1]
    parts = [
        f'<svg viewBox="0 0 {size} {size}" class="chart-svg" style="max-width:{size}px">',
        f'<rect x="{pad}" y="{pad}" width="{side}" height="{side}" fill="#0b1322" stroke="#22324d"/>',
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{scale:.1f}" fill="none" stroke="#1f3454" stroke-dasharray="3,3"/>',
        f'<line x1="{pad}" y1="{cy:.1f}" x2="{pad + side}" y2="{cy:.1f}" stroke="#1c2c46"/>',
        f'<line x1="{cx:.1f}" y1="{pad}" x2="{cx:.1f}" y2="{pad + side}" stroke="#1c2c46"/>',
    ]
    for pt in points:
        if len(pt) < 2:
            continue
        x_val = max(-2.05, min(2.05, float(pt[0])))
        y_val = max(-2.05, min(2.05, float(pt[1])))
        px = cx + x_val * scale
        py = cy - y_val * scale
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.9" fill="#34d399" fill-opacity="0.72"/>')
    parts.append(f'<text x="{cx:.1f}" y="{size - 5}" text-anchor="middle" fill="#8fa3bf" font-size="10">I (derotated unit-RMS)</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_roi_overlay(
    roi_boxes: Sequence[Mapping[str, float]],
    sample_rate_hz: float | None,
    width: int = 760,
    height: int = 300,
) -> str:
    """SVG overlay matching waterfall canvas coordinate frame (x=time [0,1], y=freq [+0.5 top .. -0.5 bottom])."""
    palette = ("#38bdf8", "#f59e0b", "#34d399", "#f472b6", "#a78bfa", "#fb7185")
    parts = [f'<svg viewBox="0 0 {width} {height}" class="wf-overlay" preserveAspectRatio="none">']
    # Horizontal freq reference ticks
    for nu in (-0.4, -0.2, 0.0, 0.2, 0.4):
        yy = (0.5 - nu) * height
        parts.append(f'<line x1="0" y1="{yy:.1f}" x2="{width}" y2="{yy:.1f}" stroke="rgba(255,255,255,0.12)" stroke-dasharray="4,4"/>')

    for idx, box in enumerate(roi_boxes):
        col = palette[idx % len(palette)]
        fc = float(box.get("fc_norm", 0.0))
        bw = max(0.015, float(box.get("bw_norm", 0.05)))
        t0 = max(0.0, min(1.0, float(box.get("t_start_norm", 0.0))))
        t1 = max(t0 + 0.01, min(1.0, float(box.get("t_end_norm", 1.0))))
        snr_db = float(box.get("snr_db", 0.0))
        ov_unres = bool(box.get("overlap_unresolved", False))
        dash_attr = ' stroke-dasharray="6,3"' if ov_unres else ""

        x0 = t0 * width
        bw_px = (t1 - t0) * width
        f_lo = fc - 0.5 * bw
        f_hi = fc + 0.5 * bw

        # Handle circular wrap across +-0.5 cleanly
        segments: list[tuple[float, float]] = []
        if f_hi > 0.5:
            segments.append((f_lo, 0.5))
            segments.append((-0.5, f_hi - 1.0))
        elif f_lo < -0.5:
            segments.append((f_lo + 1.0, 0.5))
            segments.append((-0.5, f_hi))
        else:
            segments.append((f_lo, f_hi))

        for seg_idx, (slo, shi) in enumerate(segments):
            y_top = (0.5 - shi) * height
            y_bot = (0.5 - slo) * height
            rect_h = max(4.0, y_bot - y_top)
            parts.append(
                f'<rect x="{x0:.1f}" y="{y_top:.1f}" width="{bw_px:.1f}" height="{rect_h:.1f}" '
                f'fill="{col}" fill-opacity="0.10" stroke="{col}" stroke-width="2"{dash_attr}/>'
            )
            if seg_idx == 0:
                fc_txt = _format_freq_label(fc, sample_rate_hz)
                bw_txt = _format_bw_label(bw, sample_rate_hz)
                ov_tag = " [OVERLAP_UNRESOLVED]" if ov_unres else ""
                lbl = f"ROI_{idx} fc={fc_txt} bw={bw_txt} {snr_db:.1f}dB{ov_tag}"
                ly = max(14.0, y_top - 4.0) if y_top > 18.0 else min(height - 6.0, y_top + 14.0)
                lx = min(width - 250.0, max(4.0, x0 + 4.0))
                lbl_w = max(212, min(340, 6 * len(lbl) + 12))
                parts.append(
                    f'<rect x="{lx - 2:.1f}" y="{ly - 11:.1f}" width="{lbl_w}" height="14" rx="2" fill="rgba(8,14,26,0.85)" stroke="{col}" stroke-width="0.8"/>'
                )
                parts.append(
                    f'<text x="{lx + 2:.1f}" y="{ly:.1f}" fill="{col}" font-size="10" font-family="monospace">{html_lib.escape(lbl)}</text>'
                )

    parts.append("</svg>")
    return "\n".join(parts)


def _render_benchmark_summary_html(summary: Mapping[str, Any]) -> str:
    """Render benchmark summary KPI cards, ablation table, and capture table in pure HTML."""
    ctrl = summary.get("controlled_suite", {})
    wild = summary.get("wild_rf", {})
    roi_eval = summary.get("multi_roi_eval", {})
    abstain = summary.get("l0_abstention", {})
    lat = summary.get("cpu_latency_ms", {})

    def _fmt_pct(val: Any) -> str:
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            return "N/A"
        return f"{100.0 * float(val):.2f}%"

    def _fmt_num(val: Any, suffix: str = "") -> str:
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            return "N/A"
        return f"{float(val):.3f}{suffix}"

    ctrl_best = ctrl.get("all_universal", {}).get("best_classifier", {})
    cross_fs = ctrl.get("cross_fs_rate_invariant", {})
    wild_proto = wild.get("protocol_loco", {}).get("all_universal", {}).get("best_classifier", {})
    wild_fam = wild.get("modulation_family_loco", {}).get("all_universal", {}).get("best_classifier", {})
    ood = summary.get("protocol_ood", {})

    kpis = [
        ("Controlled Macro-F1 (8-proto)", _fmt_pct(ctrl_best.get("macro_f1")), ctrl_best.get("name", "")),
        ("Cross-fs Macro-F1 (rate-inv)", _fmt_pct(cross_fs.get("cross_fs_macro_f1")), f"drop: {_fmt_pct(cross_fs.get('unknown_fs_drop'))}"),
        ("Wild Protocol LOCO F1", _fmt_pct(wild_proto.get("macro_f1")), f"{wild.get('num_verified_protocols', 0)} verified protos"),
        ("Wild Family LOCO F1", _fmt_pct(wild_fam.get("macro_f1")), f"{wild.get('num_verified_captures', 0)} captures"),
        ("Multi-ROI Recall (IoU>=0.30)", _fmt_pct(roi_eval.get("recall_iou_ge_030")), f"mean IoU={_fmt_num(roi_eval.get('mean_iou'))}"),
        ("L0 AWGN Abstention", _fmt_pct(abstain.get("awgn_abstain_rate")), f"NULL={_fmt_pct(abstain.get('null_abstain_rate'))}"),
        ("Protocol OOD AUROC (LOPO)", _fmt_num(ood.get("controlled_lopo_ood_auroc", ood.get("controlled_ood_auroc"))), f"Wild OOD={_fmt_num(ood.get('wild_unseen_ood_auroc'))}"),
        ("CPU Latency / 8192-win", _fmt_num(lat.get("total_extract_ms"), " ms"), f"HW={_fmt_num(lat.get('hw_tf_ms'), 'ms')} CAF={_fmt_num(lat.get('caf_ms'), 'ms')}"),
    ]

    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-label">{html_lib.escape(lbl)}</div>'
        f'<div class="kpi-val">{html_lib.escape(val)}</div>'
        f'<div class="kpi-sub">{html_lib.escape(sub)}</div></div>'
        for lbl, val, sub in kpis
    )

    # Ablation rows
    ablation_rows: list[str] = []
    families = ("v22_only", "hw_tf", "caf", "cum", "inst", "all_universal", "all_universal_rate_invariant", "all_universal_with_roi")
    for fam in families:
        c_res = ctrl.get(fam, {}).get("best_classifier", {})
        wp_res = wild.get("protocol_loco", {}).get(fam, {}).get("best_classifier", {})
        wf_res = wild.get("modulation_family_loco", {}).get(fam, {}).get("best_classifier", {})
        if not c_res and not wp_res and not wf_res:
            continue
        dim = c_res.get("feature_dim", wp_res.get("feature_dim", wf_res.get("feature_dim", "-")))
        ablation_rows.append(
            "<tr>"
            f"<td><code>{html_lib.escape(fam)}</code></td>"
            f"<td>{dim}</td>"
            f"<td>{_fmt_pct(c_res.get('macro_f1'))}</td>"
            f"<td>{_fmt_pct(c_res.get('balanced_accuracy'))}</td>"
            f"<td>{_fmt_pct(wp_res.get('macro_f1'))}</td>"
            f"<td>{_fmt_pct(wf_res.get('macro_f1'))}</td>"
            "</tr>"
        )

    # Real captures summary rows
    cap_rows: list[str] = []
    for cap in wild.get("per_capture_diagnostics", []):
        cap_rows.append(
            "<tr>"
            f"<td><code>{html_lib.escape(str(cap.get('capture_id', '')))}</code></td>"
            f"<td>{html_lib.escape(str(cap.get('protocol', '')))}</td>"
            f"<td>{html_lib.escape(str(cap.get('modulation_family', '')))}</td>"
            f"<td>{cap.get('num_windows', 0)}</td>"
            f"<td>{html_lib.escape(str(cap.get('info_gate', '')))}</td>"
            f"<td>{cap.get('mean_num_rois', 0):.2f}</td>"
            f"<td>{cap.get('mean_cfar_peak_snr_db', 0):.1f} dB</td>"
            f"<td>{cap.get('mean_cp_peak_mag', 0):.3f}</td>"
            "</tr>"
        )

    return f"""
    <section class="panel">
      <h2>Separability, Cross-f<sub>s</sub>, Multi-ROI &amp; Wild RF Benchmark Summary</h2>
      <div class="kpi-grid">{kpi_html}</div>
      <h3>Per-Family Ablation (Controlled &amp; Capture-Disjoint Wild LOCO)</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Feature Family</th>
              <th>Dim</th>
              <th>Controlled Macro-F1</th>
              <th>Controlled Bal-Acc</th>
              <th>Wild Protocol LOCO F1</th>
              <th>Wild Family LOCO F1</th>
            </tr>
          </thead>
          <tbody>{''.join(ablation_rows)}</tbody>
        </table>
      </div>
      {"<h3>Cached Real Wild RF Capture Diagnostics</h3><div class='table-wrap'><table><thead><tr><th>Capture ID</th><th>Protocol</th><th>Family</th><th>Windows</th><th>L0 Gate</th><th>Mean ROIs</th><th>Peak CFAR SNR</th><th>Mean CP Peak</th></tr></thead><tbody>" + "".join(cap_rows) + "</tbody></table></div>" if cap_rows else ""}
    </section>
    """


def render_waterfall_html(
    payload: Mapping[str, Any],
    *,
    title: str = "Qwen3.5-4B-EM Universal RF Diagnostic",
    benchmark_summary: Mapping[str, Any] | None = None,
) -> str:
    """Render a standalone, 100% offline self-contained HTML/SVG/Canvas diagnostic report."""
    meta = payload.get("metadata", {})
    telem = payload.get("telemetry", {})
    rois = payload.get("roi_boxes", [])
    wf = payload.get("waterfall", {})
    caf_c = payload.get("caf_curves", {})
    const_pts = payload.get("constellation_iq", [])
    feats = payload.get("features", {})

    sr_hz = meta.get("sample_rate_hz")
    gate = str(telem.get("info_gate", "UNKNOWN"))
    gate_cls = "badge-ok" if gate == "INFO_OK" else "badge-abstain"

    spec_db = wf.get("spectrogram_db", [[]])
    wf_json = json.dumps(spec_db)
    db_min = float(meta.get("db_min", -55.0))
    db_max = float(meta.get("db_max", 0.0))

    roi_svg = _svg_roi_overlay(rois, sr_hz)
    cp_svg = _svg_polyline_chart(
        caf_c.get("cp_taus", []),
        [("OFDM CP |R(tau)|/R(0)", caf_c.get("cp_mag", []), "#38bdf8")],
        x_label="Lag tau (samples)",
        y_label="|R(tau)| / R(0)",
    )
    alpha_svg = _svg_polyline_chart(
        caf_c.get("alphas", []),
        [
            ("Conj |R_+(alpha)|", caf_c.get("conj_mag", []), "#f59e0b"),
            ("Non-conj |R_-(alpha)|", caf_c.get("nonconj_mag", []), "#34d399"),
        ],
        x_label="Normalized cyclic freq alpha (cycles/sample)",
        y_label="Cyclic |R|",
    )
    cum_dict = feats.get("cum", {})
    cum_svg = _svg_cumulant_bar_chart(cum_dict, height=max(210, 18 * len(cum_dict) + 30))
    const_svg = _svg_constellation(const_pts)

    freq_ticks = [_format_freq_label(nu, sr_hz) for nu in (0.5, 0.25, 0.0, -0.25, -0.5)]

    roi_rows = "".join(
        "<tr>"
        f"<td>ROI_{i}</td>"
        f"<td>{html_lib.escape(_format_freq_label(float(r.get('fc_norm', 0.0)), sr_hz))}</td>"
        f"<td>{html_lib.escape(_format_bw_label(float(r.get('bw_norm', 0.0)), sr_hz))}</td>"
        f"<td>{float(r.get('t_start_norm', 0.0)):.3f} .. {float(r.get('t_end_norm', 1.0)):.3f}</td>"
        f"<td>{float(r.get('snr_db', 0.0)):.2f} dB</td>"
        f"<td>{float(r.get('rel_power', 0.0)):.4f}</td>"
        f"<td>{float(r.get('occupancy_ratio', 0.0)):.4f}</td>"
        f"<td>{'<code>OVERLAP_UNRESOLVED</code>' if bool(r.get('overlap_unresolved', False)) else 'resolved'}</td>"
        "</tr>"
        for i, r in enumerate(rois)
    )
    if not roi_rows:
        roi_rows = '<tr><td colspan="8" style="text-align:center;color:#8fa3bf;">No active ROIs detected (noise/null abstention or below CFAR threshold).</td></tr>'

    hw_cards = "".join(
        f'<div class="kv"><span>{html_lib.escape(k)}</span><strong>{float(v):.4f}</strong></div>'
        for k, v in feats.get("hw_tf", {}).items()
    )
    inst_cards = "".join(
        f'<div class="kv"><span>{html_lib.escape(k)}</span><strong>{float(v):.4f}</strong></div>'
        for k, v in feats.get("inst", {}).items()
    )
    caf_cards = "".join(
        f'<div class="kv"><span>{html_lib.escape(k)}</span><strong>{float(v):.4f}</strong></div>'
        for k, v in feats.get("caf", {}).items()
    )

    bench_html = _render_benchmark_summary_html(benchmark_summary) if benchmark_summary else ""
    fs_str = f"{float(sr_hz):,.0f} Hz" if sr_hz else "Unknown (normalized cycles/sample)"
    cap_label = meta.get("capture_id") or "inline_iq"
    proto_label = meta.get("protocol") or "UNSPECIFIED"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html_lib.escape(title)}</title>
<style>
  :root {{
    --bg: #070d18; --panel: #0d1626; --border: #1e2f4d;
    --text: #e2ebf8; --muted: #8fa3bf; --accent: #38bdf8;
    --ok: #10b981; --warn: #f59e0b;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 20px; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; line-height: 1.45; }}
  .wrap {{ max-width: 1240px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }}
  .header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px 20px; }}
  h1 {{ margin: 0; font-size: 19px; font-weight: 600; }}
  h2 {{ margin: 0 0 12px 0; font-size: 15px; font-weight: 600; color: #dbeafe; }}
  h3 {{ margin: 14px 0 8px 0; font-size: 13px; font-weight: 600; color: #93c5fd; }}
  .sub {{ color: var(--muted); font-size: 12px; margin-top: 4px; }}
  .badge {{ padding: 6px 12px; border-radius: 999px; font-weight: 700; font-size: 12px; letter-spacing: 0.04em; }}
  .badge-ok {{ background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid #10b981; }}
  .badge-abstain {{ background: rgba(245,158,11,0.18); color: #fbbf24; border: 1px solid #f59e0b; }}
  .panel {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 16px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px; }}
  .kpi {{ background: #09111f; border: 1px solid #1c2c47; border-radius: 8px; padding: 10px 12px; }}
  .kpi-label {{ font-size: 11px; color: var(--muted); }}
  .kpi-val {{ font-size: 18px; font-weight: 700; color: #f8fafc; margin-top: 2px; }}
  .kpi-sub {{ font-size: 11px; color: #7dd3fc; margin-top: 2px; }}
  .wf-box {{ display: grid; grid-template-columns: 82px 1fr 22px; gap: 8px; align-items: stretch; }}
  .wf-yaxis {{ display: flex; flex-direction: column; justify-content: space-between; text-align: right; font-size: 11px; color: var(--muted); font-family: monospace; padding: 2px 0; }}
  .wf-stage {{ position: relative; width: 100%; height: 300px; background: #060b14; border: 1px solid #243757; border-radius: 6px; overflow: hidden; }}
  .wf-canvas {{ width: 100%; height: 100%; display: block; }}
  .wf-overlay {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }}
  .wf-cbar {{ width: 14px; border-radius: 4px; border: 1px solid #243757; background: linear-gradient(to bottom, #fde725, #5ec962, #21918c, #3b528b, #440154); }}
  .wf-xaxis {{ display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); margin: 6px 28px 0 90px; font-family: monospace; }}
  .chart-svg {{ width: 100%; height: auto; display: block; }}
  .const-wrap {{ display: flex; flex-wrap: wrap; gap: 16px; align-items: center; }}
  .kv-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 6px; }}
  .kv {{ display: flex; justify-content: space-between; background: #09111f; border: 1px solid #18263f; border-radius: 5px; padding: 5px 8px; font-size: 11px; }}
  .kv span {{ color: var(--muted); }}
  .kv strong {{ color: #e2e8f0; font-family: monospace; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid #1b2b45; }}
  th {{ color: #93c5fd; font-weight: 600; background: #0a1220; }}
  code {{ color: #7dd3fc; font-family: monospace; }}
</style>
</head>
<body>
<div class="wrap">
  <header class="header">
    <div>
      <h1>{html_lib.escape(title)}</h1>
      <div class="sub">
        Capture: <code>{html_lib.escape(str(cap_label))}</code> &middot;
        Protocol: <code>{html_lib.escape(str(proto_label))}</code> &middot;
        Samples: <code>{int(meta.get('num_samples', 0))}</code> &middot;
        f<sub>s</sub>: <code>{html_lib.escape(fs_str)}</code> &middot;
        ROIs: <code>{len(rois)}</code> &middot;
        overlap_unresolved: <code>{bool(telem.get('any_overlap_unresolved', False))}</code> &middot;
        CFAR Peak SNR: <code>{float(telem.get('cfar_peak_snr_db', 0.0)):.2f} dB</code> &middot;
        valid_gate: <code>{float(telem.get('valid_gate_universal', 0.0)):.4f}</code>
      </div>
    </div>
    <span class="badge {gate_cls}">{html_lib.escape(gate)}</span>
  </header>

  {bench_html}

  <section class="panel">
    <h2>Wideband Time-Frequency Waterfall &amp; Multi-ROI Proposal (dB scale: {db_min:.1f} .. {db_max:.1f} dB)</h2>
    <div class="wf-box">
      <div class="wf-yaxis">
        {''.join(f'<span>{html_lib.escape(t)}</span>' for t in freq_ticks)}
      </div>
      <div class="wf-stage">
        <canvas id="wfCanvas" class="wf-canvas"></canvas>
        {roi_svg}
      </div>
      <div class="wf-cbar" title="Power (dB)"></div>
    </div>
    <div class="wf-xaxis">
      <span>t = 0.00</span><span>0.25</span><span>0.50</span><span>0.75</span><span>t = 1.00</span>
    </div>
    <h3>Detected ROI Bounding Boxes</h3>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Slot</th><th>Center Freq</th><th>Bandwidth</th><th>Time Span</th><th>Peak SNR</th><th>Rel Power</th><th>Occupancy</th><th>Overlap Status</th></tr></thead>
        <tbody>{roi_rows}</tbody>
      </table>
    </div>
  </section>

  <div class="grid-2">
    <section class="panel">
      <h2>CAF Cyclic-Prefix R(&tau;) Profile</h2>
      {cp_svg}
    </section>
    <section class="panel">
      <h2>CAF Bounded-Lag &alpha;-Profile (Conjugate vs Non-Conjugate)</h2>
      {alpha_svg}
    </section>
  </div>

  <section class="panel">
    <h2>Higher-Order Complex Cumulants (CUM) &amp; Derotated Constellation Fingerprint</h2>
    <div class="const-wrap">
      <div style="flex: 1 1 460px;">{cum_svg}</div>
      <div style="flex: 0 0 230px;">{const_svg}</div>
    </div>
  </section>

  <section class="panel">
    <h2>Global Universal Physical Invariants (HW_TF / CAF / INST)</h2>
    <h3>HW_TF ({len(HW_TF_FEATURE_NAMES)})</h3>
    <div class="kv-grid">{hw_cards}</div>
    <h3>CAF ({len(CAF_FEATURE_NAMES)})</h3>
    <div class="kv-grid">{caf_cards}</div>
    <h3>INST ({len(INST_FEATURE_NAMES)})</h3>
    <div class="kv-grid">{inst_cards}</div>
  </section>
</div>

<script>
(function() {{
  const data = {wf_json};
  const canvas = document.getElementById("wfCanvas");
  if (!canvas || !data || !data.length || !data[0].length) return;
  const T = data.length;
  const F = data[0].length;
  canvas.width = T;
  canvas.height = F;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(T, F);
  const dbMin = {db_min:.4f};
  const dbMax = {db_max:.4f};
  const span = Math.max(1.0, dbMax - dbMin);

  function viridis(u) {{
    const t = Math.max(0.0, Math.min(1.0, u));
    const stops = [
      [68, 1, 84],
      [59, 82, 139],
      [33, 145, 140],
      [94, 201, 98],
      [253, 231, 37]
    ];
    const scaled = t * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(scaled));
    const frac = scaled - i;
    const a = stops[i], b = stops[i + 1];
    return [
      Math.round(a[0] + frac * (b[0] - a[0])),
      Math.round(a[1] + frac * (b[1] - a[1])),
      Math.round(a[2] + frac * (b[2] - a[2]))
    ];
  }}

  for (let t = 0; t < T; t++) {{
    const row = data[t];
    for (let f = 0; f < F; f++) {{
      const y = (F - 1) - f; // +0.5 at top, -0.5 at bottom
      const norm = (row[f] - dbMin) / span;
      const rgb = viridis(norm);
      const idx = (y * T + t) * 4;
      img.data[idx] = rgb[0];
      img.data[idx + 1] = rgb[1];
      img.data[idx + 2] = rgb[2];
      img.data[idx + 3] = 255;
    }}
  }}
  ctx.putImageData(img, 0, 0);
}})();
</script>
</body>
</html>
"""


def export_waterfall_report(
    iq_or_payload: torch.Tensor | np.ndarray | Mapping[str, Any],
    out_html_path: str | Path,
    *,
    out_json_path: str | Path | None = None,
    sample_rate_hz: float | None = None,
    k_max_roi: int = 4,
    title: str = "Qwen3.5-4B-EM Universal RF Diagnostic",
    benchmark_summary: Mapping[str, Any] | None = None,
    capture_id: str = "",
    protocol: str = "",
    modulation_family: str = "",
) -> dict[str, Any]:
    """Compute (if raw IQ) and export self-contained HTML (and optional JSON) ONLY to caller-specified paths."""
    if isinstance(iq_or_payload, Mapping) and "waterfall" in iq_or_payload and "features" in iq_or_payload:
        payload = dict(iq_or_payload)
    else:
        payload = compute_waterfall_payload(
            iq_or_payload,  # type: ignore[arg-type]
            sample_rate_hz=sample_rate_hz,
            k_max_roi=k_max_roi,
            capture_id=capture_id,
            protocol=protocol,
            modulation_family=modulation_family,
        )

    html_str = render_waterfall_html(payload, title=title, benchmark_summary=benchmark_summary)
    html_p = Path(out_html_path)
    html_p.parent.mkdir(parents=True, exist_ok=True)
    html_p.write_text(html_str, encoding="utf-8")

    json_p_str: str | None = None
    if out_json_path is not None:
        jp = Path(out_json_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        json_p_str = str(jp)

    return {
        "html_path": str(html_p),
        "json_path": json_p_str,
        "payload": payload,
    }


__all__ = [
    "compute_waterfall_payload",
    "export_waterfall_report",
    "render_waterfall_html",
]
