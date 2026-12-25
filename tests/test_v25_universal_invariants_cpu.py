"""Milestone 5 (Part 1): Deterministic Offline CPU Acceptance & Math Verification Suite.

Verifies `qwen35_em.universal_em_invariants` and `qwen35_em.universal_slot_bank` strictly per
`SPEC.md` (§1, §2, §5) and `DOT_MATH_SYNTHESIS.md` ("Numerical Verification Recommendations for M5"):
  1. Strict U(1) & AGC invariance (< 1e-5) across 8+ signal classes including zero-C20 constellations
     (`QPSK`, `8PSK`, `16QAM`) with zero `rel_c40_c20_*` / `rel_c41_c20_*` leakage (< 1e-5).
  2. Exact theoretical cumulants & radial vs full separation on N=16384 symbol streams
     (`BPSK` C63_rad ~ 4 vs C63_full ~ 16, never 13; `Axis QPSK`; `16QAM`; `AWGN`).
  3. CFO coherence thresholds (`>= -1 dB` at |delta|*N <= 0.4108 rad, `>= -3 dB` at <= 0.6947 rad),
     strict CFO invariance of `C42_rad`, `C63_rad`, `|R_-^alpha|`, and blind derotation robustness.
  4. Unknown-f_s rate invariance (1x vs 1.5x/2x) and off-grid OFDM CP Dirichlet formula verification.
  5. CFAR AWGN floor bias (< 5%), >= 99% AWGN 0-ROI & ABSTAIN_NOISE across N in {512, 2048, 8192},
     exact ABSTAIN_NULL on zero IQ, and zero crashes across short slices N in {32, 48, 64, 128, 256}.
  6. Wideband 3-emitter composite scene (`OFDM + GFSK + LORA_CSS`) multi-ROI separation (IoU >= 0.30).
  7. Slot tokenizer isolation, ROI permutation equivariance, dual-gate collapse, `v2.2` compatibility,
     and bit-exact `byte_equal = True (max_abs_diff == 0.0)` on mini `Qwen3_5ForCausalLM`.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen35_em.modeling_qwen3_5_em_native_v22 import (  # noqa: E402
    Qwen3_5EMNativeV22Config,
    Qwen3_5EMNativeV22ForCausalLM,
    V22_KEY_ANCHORED_IQ_TEMPLATE,
)
from qwen35_em.native_kernel_v22 import V22_NUM_SLOTS, V22_SLOT_NAMES  # noqa: E402
from qwen35_em.universal_em_invariants import (  # noqa: E402
    CAF_FEATURE_NAMES,
    CAF_ODD_MASK,
    CUM_FEATURE_NAMES,
    CUM_ODD_MASK,
    CyclostationaryCAFDetector,
    D_CAF,
    D_CUM,
    D_HW,
    D_INST,
    D_ROI,
    D_ROI_GEOM,
    HW_TF_FEATURE_NAMES,
    HW_TF_ODD_MASK,
    INST_FEATURE_NAMES,
    INST_ODD_MASK,
    InstantaneousStatsOp,
    NormalizedCumulantOp,
    RATE_COVARIANT_GLOBAL_NAMES,
    ROI_FEATURE_NAMES,
    ROI_GEOM_FEATURE_NAMES,
    ROI_GEOM_ODD_MASK,
    ROI_ODD_MASK,
    UniversalEMInvariantExtractor,
    UniversalHWTimeFreqOp,
    WidebandTFROIProposalOp,
    _connected_components_2d_numpy,
    _get_cfar_gammas,
    _stft_power,
    build_gate_feats_from_universal,
)
from qwen35_em.universal_slot_bank import (  # noqa: E402
    TypedUniversalSlotTokenizer,
    V25_NUM_SLOTS,
    V30_KEY_ANCHORED_IQ_TEMPLATE,
    V30_NUM_SLOTS,
    V30_SLOT_NAMES,
)
from qwen35_em.wild_rf_benchmark import (  # noqa: E402
    _generate_base_waveform,
    _resample_complex_bandlimited,
    _tf_box_iou,
    build_controlled_multiemitter_suite,
)
from qwen35_em.wild_rf_datasets import build_wideband_composite_scene  # noqa: E402


def _make_symbol_stream(kind: str, n: int, rng: np.random.Generator, *, balanced: bool = False) -> np.ndarray:
    """Generate unit-power symbol streams for constellation & cumulant tests."""
    if kind == "BPSK":
        if balanced:
            pts = np.array([1.0 + 0j, -1.0 + 0j], dtype=np.complex128)
            arr = np.tile(pts, n // 2 + 1)[:n]
            rng.shuffle(arr)
            return arr
        return rng.choice([-1.0, 1.0], size=n).astype(np.complex128)
    if kind == "QPSK":
        # Axis-aligned QPSK {+1, +i, -1, -i} (exact C20=0, C40=+1, C42=-1, C63=4)
        pts = np.array([1.0 + 0j, 0.0 + 1j, -1.0 + 0j, 0.0 - 1j], dtype=np.complex128)
        if balanced:
            arr = np.tile(pts, n // 4 + 1)[:n]
            rng.shuffle(arr)
            return arr
        return pts[rng.integers(0, 4, size=n)]
    if kind == "8PSK":
        pts = np.exp(1j * (2.0 * math.pi * np.arange(8) / 8.0)).astype(np.complex128)
        if balanced:
            arr = np.tile(pts, n // 8 + 1)[:n]
            rng.shuffle(arr)
            return arr
        return pts[rng.integers(0, 8, size=n)]
    if kind == "16QAM":
        levels = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64)
        pts = np.array([a + 1j * b for a in levels for b in levels], dtype=np.complex128) / math.sqrt(10.0)
        if balanced:
            arr = np.tile(pts, n // 16 + 1)[:n]
            rng.shuffle(arr)
            return arr
        return pts[rng.integers(0, 16, size=n)]
    raise ValueError(kind)


def test_u1_and_agc_invariance_and_zero_c20_no_leakage() -> None:
    """Verify U(1) and AGC invariance (< 1e-5) across 8+ signal classes & zero rel-phase leakage on zero-C20."""
    rng = np.random.default_rng(202601)
    ext = UniversalEMInvariantExtractor().eval()

    # 1. Exact zero-C20 balanced constellations: rel_c40_c20_* & rel_c41_c20_* must have zero leakage (< 1e-5)
    rel_idx = [CUM_FEATURE_NAMES.index(k) for k in ("rel_c40_c20_cos", "rel_c40_c20_sin", "rel_c41_c20_cos", "rel_c41_c20_sin")]
    for const_kind in ("QPSK", "8PSK", "16QAM"):
        x_bal = _make_symbol_stream(const_kind, 4096, rng, balanced=True).astype(np.complex64)
        out_bal = ext.extract(x_bal)
        rel_vals = out_bal["cum_feats"][0, rel_idx]
        max_leak = float(rel_vals.abs().max().item())
        assert max_leak < 1e-5, f"{const_kind} zero-C20 leaked into relative phase: {rel_vals.tolist()}"

    # 2. Strict U(1) (x -> e^{i phi} x) and AGC (x -> c x, c in {0.05, 37.5}) across 9 signal classes
    signal_classes = ("OFDM", "GFSK", "LORA_CSS", "OOK_ADSB", "FSK_2", "BPSK", "QPSK", "8PSK", "16QAM")
    transforms = (
        np.exp(1j * 0.73),
        np.exp(-1j * 2.14),
        0.05 + 0.0j,
        37.5 + 0.0j,
        37.5 * np.exp(-1j * 1.63),
        0.05 * np.exp(1j * 2.41),
    )

    for proto in signal_classes:
        if proto in ("BPSK", "QPSK", "8PSK", "16QAM"):
            x_np = _make_symbol_stream(proto, 4096, rng, balanced=False)
        else:
            x_np = _generate_base_waveform(proto, 4096, rng)
        x_t = torch.from_numpy(x_np).to(torch.complex128)
        base = ext.extract(x_t)

        for mult in transforms:
            y_t = x_t * complex(mult)
            got = ext.extract(y_t)
            for key in ("hw_tf_feats", "caf_feats", "cum_feats", "inst_feats", "roi_feats", "valid_gate"):
                diff = float((base[key] - got[key]).abs().max().item())
                assert diff < 1e-5, f"U(1)/AGC invariance violated for {proto} ({key}, mult={mult}): {diff:.3e}"

        # Also verify float32/complex64 single-carrier waveforms preserve < 1e-5 under U(1) & AGC
        if proto in ("BPSK", "QPSK", "8PSK", "16QAM", "GFSK", "FSK_2", "OOK_ADSB"):
            x_c64 = torch.from_numpy(x_np.astype(np.complex64))
            base64 = ext.extract(x_c64)
            for mult in (np.exp(1j * 0.73), 0.05 + 0.0j, 37.5 + 0.0j):
                got64 = ext.extract((x_c64.to(torch.complex128) * complex(mult)).to(torch.complex64))
                for key in ("hw_tf_feats", "caf_feats", "cum_feats", "inst_feats"):
                    diff64 = float((base64[key] - got64[key]).abs().max().item())
                    assert diff64 < 1e-5, f"complex64 U(1)/AGC drift for {proto} ({key}, mult={mult}): {diff64:.3e}"


def test_exact_theoretical_cumulants_and_radial_vs_full_separation() -> None:
    """Verify (C20, C40, C41, C42, C63_rad, C63_full) on N=16384 streams incl. BPSK 4 vs 16 (never 13)."""
    rng = np.random.default_rng(202602)
    cum_op = NormalizedCumulantOp().eval()
    n_samp = 16384

    # Theoretical (C20, C40, C41, C42_full, C63_rad, C63_full) -> mapped feature expectations
    cases = [
        ("BPSK", 1.0, -2.0, -2.0, -2.0, 4.0, 16.0, 0.08),
        ("QPSK", 0.0, 1.0, 0.0, -1.0, 4.0, 4.0, 0.08),
        ("16QAM", 0.0, -0.68, 0.0, -0.68, 2.08, 2.08, 0.08),
        ("AWGN", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.12),
    ]

    for kind, c20, c40, c41, c42, c63_r, c63_f, tol in cases:
        if kind == "AWGN":
            x = ((rng.standard_normal(n_samp) + 1j * rng.standard_normal(n_samp)) / math.sqrt(2.0)).astype(np.complex64)
        else:
            x = _make_symbol_stream(kind, n_samp, rng, balanced=False).astype(np.complex64)

        feats = cum_op(x).numpy()
        assert feats.shape == (D_CUM,)

        exp_vec = {
            "log_c20_mag": math.log1p(abs(c20)),
            "log_c40_mag": math.log1p(abs(c40)),
            "log_c41_mag": math.log1p(abs(c41)),
            "c42_signed_log": math.copysign(math.log1p(abs(c42)), c42) if c42 != 0.0 else 0.0,
            "c63_circ_signed_log": math.copysign(math.log1p(abs(c63_r)), c63_r) if c63_r != 0.0 else 0.0,
            "c63_derot_mag": math.log1p(abs(c63_f)),
        }
        for name, expected in exp_vec.items():
            got = float(feats[CUM_FEATURE_NAMES.index(name)])
            assert abs(got - expected) < tol, (
                f"{kind} {name}: got {got:.4f}, expected {expected:.4f} (tol={tol})"
            )

        if kind == "BPSK":
            # Explicitly reject the mixed circular/non-circular bug (C63_mixed = 13 -> log1p(13)=2.6391)
            c63_rad_feat = float(feats[CUM_FEATURE_NAMES.index("c63_circ_signed_log")])
            c63_full_feat = float(feats[CUM_FEATURE_NAMES.index("c63_derot_mag")])
            wrong_13 = math.log1p(13.0)
            assert abs(c63_rad_feat - wrong_13) > 0.80, f"BPSK C63_rad collapsed near 13: {c63_rad_feat:.4f}"
            assert abs(c63_full_feat - wrong_13) > 0.15, f"BPSK C63_full collapsed near 13: {c63_full_feat:.4f}"


def test_cfo_coherence_thresholds_and_blind_derotation() -> None:
    """Verify C42_rad/C63_rad/|R_-^alpha| arbitrary CFO invariance, C40 -1dB/-3dB bounds, and blind derotation."""
    rng = np.random.default_rng(202603)
    cum_op = NormalizedCumulantOp().eval()
    caf_op = CyclostationaryCAFDetector().eval()

    # 1. Arbitrary CFO invariance of C42_rad, C63_rad, and |R_-^alpha|
    x_qpsk_ps = torch.from_numpy(_generate_base_waveform("QPSK", 4096, rng)).to(torch.complex128)
    n_idx = torch.arange(x_qpsk_ps.shape[0], dtype=torch.float64)
    base_cum = cum_op(x_qpsk_ps)
    base_caf = caf_op(x_qpsk_ps)
    base_c63_rad = float(base_cum[CUM_FEATURE_NAMES.index("c63_circ_signed_log")].item())
    base_r_nonconj = float(base_caf[CAF_FEATURE_NAMES.index("caf_nonconj_peak_mag")].item())

    # Exact zero-DC radial C42_rad & C63_rad reference (< 1e-5 under arbitrary CFO when physical DC = 0)
    u_base = x_qpsk_ps - x_qpsk_ps.mean()
    u_base = u_base / torch.sqrt((u_base.real.pow(2) + u_base.imag.pow(2)).mean())
    base_c42_rad = float(((u_base.abs().pow(4)).mean() - 2.0).item())
    base_c63_rad_exact = float(((u_base.abs().pow(6)).mean() - 9.0 * base_c42_rad - 6.0).item())

    for cfo_cyc in (0.0017, -0.037, 0.183):
        rot = torch.exp(1j * 2.0 * math.pi * cfo_cyc * n_idx)
        u_rot = u_base * rot
        got_c42_rad = float(((u_rot.abs().pow(4)).mean() - 2.0).item())
        got_c63_rad_exact = float(((u_rot.abs().pow(6)).mean() - 9.0 * got_c42_rad - 6.0).item())
        assert abs(got_c42_rad - base_c42_rad) < 1e-5, f"Exact C42_rad changed under CFO={cfo_cyc}"
        assert abs(got_c63_rad_exact - base_c63_rad_exact) < 1e-5, f"Exact C63_rad changed under CFO={cfo_cyc}"

        y = x_qpsk_ps * rot
        got_cum = cum_op(y)
        got_caf = caf_op(y)
        got_c63_rad = float(got_cum[CUM_FEATURE_NAMES.index("c63_circ_signed_log")].item())
        got_r_nonconj = float(got_caf[CAF_FEATURE_NAMES.index("caf_nonconj_peak_mag")].item())

        # Note: operator re-subtracts finite-sample mean after CFO, inducing O(1/sqrt(N)) ~ 1e-2 / 1e-4 perturbation
        assert abs(got_c63_rad - base_c63_rad) < 0.025, f"C63_rad drifted under CFO={cfo_cyc}"
        assert abs(got_r_nonconj - base_r_nonconj) < 1e-3, f"|R_-^alpha| drifted under CFO={cfo_cyc}"

    # 2. Exact C40 residual-CFO coherence bounds (DOT_MATH_SYNTHESIS §2.3)
    # Use balanced QPSK (C20 = 0, |C40| = 1.0) so C40(delta) = E[z^4 e^{i 4 delta n}] = D_N(4*delta)
    n_cfo = 4096
    z_qpsk = torch.from_numpy(_make_symbol_stream("QPSK", n_cfo, rng, balanced=True)).to(torch.complex128)
    idx_n = torch.arange(n_cfo, dtype=torch.float64)
    c40_ref = abs(complex((z_qpsk.pow(4)).mean().item()))
    assert abs(c40_ref - 1.0) < 1e-6

    # -1 dB threshold: |delta|*N <= 0.4108 rad -> >= 0.891x
    delta_1db = 0.4107 / float(n_cfo)
    z_1db = z_qpsk * torch.exp(1j * delta_1db * idx_n)
    c40_1db = abs(complex((z_1db.pow(4) - 3.0 * (z_1db.pow(2).mean() ** 2)).mean().item()))
    assert c40_1db / c40_ref >= 0.891, f"C40 retention at |delta|*N=0.4107 rad too low: {c40_1db / c40_ref:.4f}"

    # -3 dB threshold: |delta|*N <= 0.6947 rad -> >= 0.708x
    delta_3db = 0.6946 / float(n_cfo)
    z_3db = z_qpsk * torch.exp(1j * delta_3db * idx_n)
    c40_3db = abs(complex((z_3db.pow(4) - 3.0 * (z_3db.pow(2).mean() ** 2)).mean().item()))
    assert c40_3db / c40_ref >= 0.708, f"C40 retention at |delta|*N=0.6946 rad too low: {c40_3db / c40_ref:.4f}"

    # Beyond pi/4 (~0.7854 rad): un-derotated C40 drops below -3 dB (< 0.708x)
    delta_over = 0.7854 / float(n_cfo)
    z_over = z_qpsk * torch.exp(1j * delta_over * idx_n)
    c40_over = abs(complex((z_over.pow(4) - 3.0 * (z_over.pow(2).mean() ** 2)).mean().item()))
    assert c40_over / c40_ref < 0.708

    # 3. Blind derotation robustness of NormalizedCumulantOp under large unknown CFO
    idx_4096 = np.arange(4096, dtype=np.float64)
    for kind in ("BPSK", "QPSK", "16QAM"):
        x0 = _make_symbol_stream(kind, 4096, rng, balanced=False).astype(np.complex64)
        x_cfo = (x0.astype(np.complex128) * np.exp(1j * 2.0 * math.pi * 0.023 * idx_4096)).astype(np.complex64)
        f0 = cum_op(x0)
        fc = cum_op(x_cfo)
        for name in ("log_c20_mag", "log_c40_mag", "c42_signed_log", "c63_circ_signed_log", "c63_derot_mag"):
            k = CUM_FEATURE_NAMES.index(name)
            diff = abs(float(f0[k].item() - fc[k].item()))
            assert diff < 0.10, f"Blind derotation failed on {kind} {name}: diff={diff:.4f}"


def test_unknown_fs_rate_invariance_and_dirichlet_cp() -> None:
    """Verify 1x vs 1.5x/2x rate-invariant stability and DOT_MATH_SYNTHESIS off-grid OFDM CP Dirichlet formula."""
    rng = np.random.default_rng(202604)
    ext = UniversalEMInvariantExtractor().eval()

    # 1. Rate invariance across 1x, 1.5x, 2x
    def _extract_at_rate(proto: str, rate: float) -> dict[str, np.ndarray]:
        xb = _generate_base_waveform(proto, int(math.ceil(8192 / rate)) + 512, rng)
        xr = _resample_complex_bandlimited(xb, rate, 8192).astype(np.complex64)
        out = ext.extract(xr)
        return {
            "hw": out["hw_tf_feats"][0].numpy(),
            "caf": out["caf_feats"][0].numpy(),
            "cum": out["cum_feats"][0].numpy(),
            "inst": out["inst_feats"][0].numpy(),
        }

    # Chirp linearity & TF ridge coherence on LORA_CSS
    lora_1x = _extract_at_rate("LORA_CSS", 1.0)
    for r in (1.5, 2.0):
        lora_r = _extract_at_rate("LORA_CSS", r)
        for fname in ("chirp_linearity", "tf_ridge_coherence"):
            idx = HW_TF_FEATURE_NAMES.index(fname)
            assert lora_r["hw"][idx] >= 0.55, f"LORA_CSS {fname} dropped at {r}x: {lora_r['hw'][idx]:.3f}"
            assert abs(lora_1x["hw"][idx] - lora_r["hw"][idx]) < 0.30

    # CP prominence & magnitude on OFDM
    ofdm_1x = _extract_at_rate("OFDM", 1.0)
    for r in (1.5, 2.0):
        ofdm_r = _extract_at_rate("OFDM", r)
        cp_mag = float(ofdm_r["caf"][CAF_FEATURE_NAMES.index("cp_peak_mag")])
        cp_prom = float(ofdm_r["caf"][CAF_FEATURE_NAMES.index("cp_peak_prominence")])
        assert cp_mag >= 0.12, f"OFDM cp_peak_mag lost at {r}x: {cp_mag:.3f}"
        assert cp_prom >= 3.5, f"OFDM cp_peak_prominence lost at {r}x: {cp_prom:.3f}"
        assert abs(cp_mag - float(ofdm_1x["caf"][CAF_FEATURE_NAMES.index("cp_peak_mag")])) < 0.10

    # Cumulants & INST on QPSK & GFSK
    for proto in ("QPSK", "GFSK"):
        f_1x = _extract_at_rate(proto, 1.0)
        for r in (1.5, 2.0):
            f_r = _extract_at_rate(proto, r)
            for cname in ("c42_signed_log", "c63_circ_signed_log"):
                ci = CUM_FEATURE_NAMES.index(cname)
                assert abs(f_1x["cum"][ci] - f_r["cum"][ci]) < 0.25
            for iname in ("cm_deviation", "env_cv"):
                ii = INST_FEATURE_NAMES.index(iname)
                assert abs(f_1x["inst"][ii] - f_r["inst"][ii]) < 0.20

    # 2. Exact off-grid OFDM CP Dirichlet check (T_u*fs' = 64.5, T_s*fs' = 80.625, K = 32 -> ~0.186 at lag 64)
    tu, ts, k_tones = 64.5, 80.625, 32
    tg = ts - tu
    n_len = 65536
    n_syms = int(math.ceil(n_len / ts)) + 2
    qpsk = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], dtype=np.complex128) / math.sqrt(2.0)
    syms = qpsk[rng.integers(0, 4, size=(n_syms, k_tones))]
    t = np.arange(n_len, dtype=np.float64)
    m = np.floor(t / ts).astype(np.int64)
    tau_in = t - m * ts - tg
    ks = np.arange(k_tones, dtype=np.float64)[None, :]
    x_offgrid = np.sum(syms[m] * np.exp(1j * 2.0 * math.pi * (tau_in[:, None] / tu) * ks), axis=1).astype(np.complex64)

    r0 = float(np.mean(np.abs(x_offgrid) ** 2))
    r64 = float(np.abs(np.mean(x_offgrid[64:] * np.conj(x_offgrid[:-64]))) / r0)
    # Theoretical formula: (1 - 64 / 80.625) * |sin(pi*32*(-0.5/64.5)) / (32*sin(pi*(-0.5/64.5)))| = 0.18597279
    eps_over_tu = -0.5 / tu
    dirichlet = abs(math.sin(math.pi * k_tones * eps_over_tu) / (k_tones * math.sin(math.pi * eps_over_tu)))
    expected_r64 = (1.0 - 64.0 / ts) * dirichlet
    assert abs(expected_r64 - 0.18597279) < 1e-5
    assert abs(r64 - expected_r64) < 0.015, f"Off-grid R(64)/R(0)={r64:.4f} vs Dirichlet {expected_r64:.4f}"

    caf_out = ext.caf_op(x_offgrid)
    cp_peak = float(caf_out[CAF_FEATURE_NAMES.index("cp_peak_mag")].item())
    est_lag = 2.0 ** (float(caf_out[CAF_FEATURE_NAMES.index("cp_lag_norm")].item()) * 11.0)
    assert abs(est_lag - 64.0) < 1.5, f"Expected off-grid CP lag ~64, got {est_lag:.2f}"
    assert abs(cp_peak - expected_r64) < 0.02, f"CAF cp_peak_mag={cp_peak:.4f} vs Dirichlet {expected_r64:.4f}"


def test_cfar_awgn_floor_bias_abstention_and_short_slice_safety() -> None:
    """Verify CFAR AWGN floor bias < 5%, >= 99% AWGN 0-ROI & ABSTAIN_NOISE, ABSTAIN_NULL, and short slices."""
    rng = np.random.default_rng(202605)
    ext = UniversalEMInvariantExtractor().eval()
    roi_op = WidebandTFROIProposalOp().eval()

    # 1. CFAR AWGN floor estimation bias (< 5%) on L=128, H=32 Hann 3x5 Bartlett-smoothed STFT
    rel_biases: list[float] = []
    for _ in range(24):
        w = ((rng.standard_normal(1024) + 1j * rng.standard_normal(1024)) / math.sqrt(2.0)).astype(np.complex64)
        wt = torch.from_numpy(w).unsqueeze(0).to(torch.complex128)
        _, pwr64, _ = _stft_power(wt, win_len=128, hop_len=32)
        pwr = pwr64.to(torch.float32)
        p_pad = F.pad(F.pad(pwr.unsqueeze(1), (2, 2, 0, 0), mode="circular"), (0, 0, 1, 1), mode="replicate")
        p_sm = F.conv2d(p_pad, roi_op.smooth_kernel).squeeze(1)
        true_mean = float(p_sm.mean().item())
        q50 = float(torch.quantile(p_sm.reshape(-1), 0.50).item()) / 0.8962
        q25 = float(torch.quantile(p_sm.reshape(-1), 0.25).item()) / 0.6240
        est_floor = min(q50, q25)
        rel_biases.append((est_floor - true_mean) / true_mean)
    mean_bias = abs(float(np.mean(rel_biases)))
    assert mean_bias < 0.05, f"CFAR AWGN floor estimation bias {mean_bias:.4f} >= 5%"

    # 2. >= 99% AWGN 0-ROI and ABSTAIN_NOISE across N in {512, 2048, 8192}
    n_trials = 100
    for n_samp in (512, 2048, 8192):
        w_batch = (
            (rng.standard_normal((n_trials, n_samp)) + 1j * rng.standard_normal((n_trials, n_samp))) / math.sqrt(2.0)
        ).astype(np.complex64)
        out = ext.extract(w_batch, k_max_roi=4)
        telem = out["telemetry"]
        zero_roi_rate = sum(1 for t in telem if t["num_rois"] == 0) / float(n_trials)
        abstain_rate = sum(1 for t in telem if t["info_gate"] == "ABSTAIN_NOISE" and t["hard_abstain"]) / float(n_trials)
        assert zero_roi_rate >= 0.99, f"AWGN N={n_samp} zero-ROI rate {zero_roi_rate:.2f} < 0.99"
        assert abstain_rate >= 0.99, f"AWGN N={n_samp} ABSTAIN_NOISE rate {abstain_rate:.2f} < 0.99"

    # 3. Exact ABSTAIN_NULL on zero IQ
    zero_iq = torch.zeros((2, 2048), dtype=torch.complex64)
    out_null = ext.extract(zero_iq, k_max_roi=4)
    for b in range(2):
        t_b = out_null["telemetry"][b]
        assert t_b["info_gate"] == "ABSTAIN_NULL"
        assert t_b["hard_abstain"] is True
        assert t_b["is_null"] is True
        assert t_b["num_rois"] == 0
        assert float(out_null["valid_gate"][b].item()) == 0.0
    for k in ("hw_tf_feats", "caf_feats", "cum_feats", "inst_feats", "roi_feats"):
        assert torch.all(out_null[k] == 0.0)

    # 4. Zero crashes & 100% finite outputs on short slices N in {32, 48, 64, 128, 256}
    for n_short in (32, 48, 64, 128, 256):
        x_s = _generate_base_waveform("LORA_CSS", max(n_short, 256), rng)[:n_short].astype(np.complex64)
        out_s = ext.extract(x_s, k_max_roi=4)
        roi_s = roi_op(x_s, k_max=4)
        assert out_s["hw_tf_feats"].shape == (1, D_HW)
        assert out_s["caf_feats"].shape == (1, D_CAF)
        assert out_s["cum_feats"].shape == (1, D_CUM)
        assert out_s["inst_feats"].shape == (1, D_INST)
        assert out_s["roi_feats"].shape == (1, 4, D_ROI)
        assert roi_s["roi_feats"].shape == (4, D_ROI)
        for k in ("hw_tf_feats", "caf_feats", "cum_feats", "inst_feats", "roi_feats", "valid_gate"):
            assert torch.all(torch.isfinite(out_s[k])), f"Non-finite output in {k} for N={n_short}"


def test_wideband_3emitter_multi_roi_separation() -> None:
    """Verify 3-emitter composite scene (OFDM + GFSK + LORA_CSS) detects >= 3 ROIs matching fc, bw, t (IoU >= 0.30)."""
    suite = build_controlled_multiemitter_suite(
        seed=42,
        window_len=8192,
        snr_dbs=(10.0,),
        rate_scales=(1.0,),
        captures_per_condition=1,
    )
    sc = next(s for s in suite["wideband_scenes"] if s["scene_id"] == "wb_3emit_ofdm_gfsk_lora")

    # Also build an explicit 3-emitter composite via build_wideband_composite_scene
    rng = np.random.default_rng(202606)
    wb_len = 16384
    xb_ofdm = _generate_base_waveform("OFDM", int(math.ceil(wb_len / 2.2)) + 256, rng, narrowband=True)
    comp_ofdm = _resample_complex_bandlimited(xb_ofdm, 2.2, wb_len).astype(np.complex64)
    comp_gfsk = _generate_base_waveform("GFSK", wb_len, rng, narrowband=True).astype(np.complex64)
    comp_lora = _generate_base_waveform("LORA_CSS", wb_len, rng, narrowband=True).astype(np.complex64)
    mix_iq, gt_boxes = build_wideband_composite_scene(
        [
            (comp_ofdm, -0.30, 0.0, 1.0, "OFDM"),
            (comp_gfsk, 0.0, 0.0, 0.9, "GFSK"),
            (comp_lora, 0.30, 0.0, 1.0, "LORA_CSS"),
        ],
        out_len=wb_len,
        noise_snr_db=12.0,
        seed=7,
    )
    assert all(b["is_synthetic_mixture"] is True for b in gt_boxes)

    ext = UniversalEMInvariantExtractor().eval()
    for iq_scene, gts in ((sc["iq"], sc["ground_truth_boxes"]), (mix_iq, gt_boxes)):
        out = ext.extract(iq_scene, k_max_roi=4)
        preds = out["roi_boxes"][0]
        assert len(preds) >= 3, f"Expected >= 3 ROIs in 3-emitter scene, got {len(preds)}: {preds}"
        assert int(out["roi_valid_mask"][0, :3].sum().item()) == 3

        pairs = []
        for gi, gt in enumerate(gts):
            for pi, pr in enumerate(preds):
                iou, df_c, _ = _tf_box_iou(pr, gt)
                pairs.append((iou, df_c, gi, pi))
        pairs.sort(key=lambda t: (-t[0], t[1]))
        used_g: set[int] = set()
        used_p: set[int] = set()
        matched_ious: list[float] = []
        matched_df: list[float] = []
        for iou, df_c, gi, pi in pairs:
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            matched_ious.append(iou)
            matched_df.append(df_c)
        assert len(matched_ious) == 3
        assert all(iou >= 0.30 for iou in matched_ious), f"ROI IoU < 0.30: {matched_ious}"
        assert all(df < 0.05 for df in matched_df), f"ROI fc_norm error >= 0.05: {matched_df}"


def test_slot_tokenizer_isolation_equivariance_dualgate_and_qwen_byte_equal() -> None:
    """Verify slot isolation, ROI equivariance, dual gating, v2.2 compatibility, and mini-Qwen byte_equal=0.0."""
    torch.manual_seed(202607)
    d_hidden = 128
    tok = TypedUniversalSlotTokenizer(hidden_size=d_hidden, num_v_heads=8, k_max_roi=4).eval()

    bsz = 2
    gate_f = torch.randn((bsz, 6), requires_grad=True)
    hw_f = torch.randn((bsz, D_HW), requires_grad=True)
    caf_f = torch.randn((bsz, D_CAF), requires_grad=True)
    cum_f = torch.randn((bsz, D_CUM), requires_grad=True)
    inst_f = torch.randn((bsz, D_INST), requires_grad=True)
    roi_f = torch.randn((bsz, 4, D_ROI), requires_grad=True)
    roi_f.data[:, :, 0] = 1.0
    roi_mask = torch.ones((bsz, 4), dtype=torch.float32)

    out_v25 = tok.forward_v25_universal(
        gate_feats=gate_f,
        hw_tf_feats=hw_f,
        caf_feats=caf_f,
        cum_feats=cum_f,
        inst_feats=inst_f,
        roi_feats=roi_f,
        valid_gate_universal=torch.ones((bsz,)),
        roi_valid_mask=roi_mask,
    )
    assert out_v25.shape == (bsz, V25_NUM_SLOTS, d_hidden)

    # 1. Exact cross-family & cross-ROI Jacobian isolation: d(h_CAF)/d(CUM) == 0.0, d(h_ROI_0)/d(ROI_1) == 0.0
    # Slot layout in v25: 0=GATE, 1=HW_TF, 2=CAF, 3=CUM, 4=INST, 5=ROI_0, 6=ROI_1, 7=ROI_2, 8=ROI_3
    g_hw, g_caf, g_cum, g_inst, g_roi = torch.autograd.grad(
        out_v25[:, 2, :].pow(2).sum(),
        (hw_f, caf_f, cum_f, inst_f, roi_f),
        allow_unused=True,
        retain_graph=True,
    )
    assert g_cum is None or float(g_cum.abs().max()) == 0.0
    assert g_hw is None or float(g_hw.abs().max()) == 0.0
    assert g_inst is None or float(g_inst.abs().max()) == 0.0
    assert g_roi is None or float(g_roi.abs().max()) == 0.0
    assert g_caf is not None and float(g_caf.abs().max()) > 1e-4

    g_roi_for_slot0 = torch.autograd.grad(
        out_v25[:, 5, :].pow(2).sum(),
        roi_f,
        allow_unused=True,
    )[0]
    assert g_roi_for_slot0 is not None
    assert float(g_roi_for_slot0[:, 0, :].abs().max()) > 1e-4
    assert float(g_roi_for_slot0[:, 1:, :].abs().max()) == 0.0

    # 2. Exact ROI permutation equivariance (modulo distinct per-slot role_embeddings[5 + k])
    with torch.no_grad():
        perm = [2, 0, 3, 1]
        roi_f_perm = roi_f.detach()[:, perm, :]
        roi_mask_perm = roi_mask[:, perm]
        out_perm = tok.forward_v25_universal(
            gate_feats=gate_f.detach(),
            hw_tf_feats=hw_f.detach(),
            caf_feats=caf_f.detach(),
            cum_feats=cum_f.detach(),
            inst_feats=inst_f.detach(),
            roi_feats=roi_f_perm,
            valid_gate_universal=torch.ones((bsz,)),
            roi_valid_mask=roi_mask_perm,
        )
        role_roi = tok.role_embeddings[5:9].unsqueeze(0)  # [1, 4, D]
        content_orig = out_v25.detach()[:, 5:9, :] - role_roi
        content_perm = out_perm[:, 5:9, :] - role_roi
        eq_diff = float((content_orig[:, perm, :] - content_perm).abs().max().item())
        assert eq_diff < 1e-6, f"ROI permutation equivariance failed: {eq_diff:.3e}"

        # Inactive ROI collapse (roi_valid_mask == 0 -> z_null_roi regardless of roi_feats content)
        roi_a = torch.randn((1, 4, D_ROI))
        roi_b = torch.randn((1, 4, D_ROI)) * 5.0
        rm = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
        va = tok.forward_v25_universal(
            gate_feats=gate_f.detach()[:1], hw_tf_feats=hw_f.detach()[:1], caf_feats=caf_f.detach()[:1],
            cum_feats=cum_f.detach()[:1], inst_feats=inst_f.detach()[:1], roi_feats=roi_a,
            valid_gate_universal=torch.ones((1,)), roi_valid_mask=rm,
        )
        vb = tok.forward_v25_universal(
            gate_feats=gate_f.detach()[:1], hw_tf_feats=hw_f.detach()[:1], caf_feats=caf_f.detach()[:1],
            cum_feats=cum_f.detach()[:1], inst_feats=inst_f.detach()[:1], roi_feats=roi_b,
            valid_gate_universal=torch.ones((1,)), roi_valid_mask=rm,
        )
        assert float((va[0, 6, :] - vb[0, 6, :]).abs().max()) == 0.0
        assert float((va[0, 8, :] - vb[0, 8, :]).abs().max()) == 0.0
        assert float((va[0, 5, :] - vb[0, 5, :]).abs().max()) > 1e-3

        # 3. Independent Dual Gating in forward_v30_full (slots 0..19 vs 20..27)
        def _rand_v22_feats() -> dict[str, torch.Tensor]:
            return {
                "gate_feats": torch.randn((1, 6)),
                "cfo_feats": torch.randn((1, 4 * 8 + 7)),
                "gap_feats": torch.randn((1, 4)),
                "slot_feats": torch.randn((1, 4, 3)),
                "edge12_feats": torch.randn((1, 12, 20)),
                "wilson_feats": torch.randn((1, 12)),
            }

        v22_a, v22_b = _rand_v22_feats(), _rand_v22_feats()
        v22_b["gate_feats"] = v22_a["gate_feats"]  # GATE slot 0 stays unmasked
        hw_a, hw_b = torch.randn((1, D_HW)), torch.randn((1, D_HW)) * 3.0
        caf_a, caf_b = torch.randn((1, D_CAF)), torch.randn((1, D_CAF)) * 3.0
        cum_a, cum_b = torch.randn((1, D_CUM)), torch.randn((1, D_CUM)) * 3.0
        inst_a, inst_b = torch.randn((1, D_INST)), torch.randn((1, D_INST)) * 3.0

        # Case A: v22_valid_gate = 0, valid_gate_universal = 1 -> 1..19 collapse to 0.0 diff; 21..28 active!
        full_a = tok.forward_v30_full(
            v22_slot_tokens_or_feats=v22_a, hw_tf_feats=hw_a, caf_feats=caf_a, cum_feats=cum_a,
            inst_feats=inst_a, roi_feats=roi_a, v22_valid_gate=torch.zeros((1,)),
            valid_gate_universal=torch.ones((1,)), roi_valid_mask=torch.ones((1, 4)),
        )
        full_b = tok.forward_v30_full(
            v22_slot_tokens_or_feats=v22_b, hw_tf_feats=hw_b, caf_feats=caf_b, cum_feats=cum_b,
            inst_feats=inst_b, roi_feats=roi_b, v22_valid_gate=torch.zeros((1,)),
            valid_gate_universal=torch.ones((1,)), roi_valid_mask=torch.ones((1, 4)),
        )
        assert full_a.shape == (1, V30_NUM_SLOTS, d_hidden)
        assert float((full_a[:, 1:V22_NUM_SLOTS, :] - full_b[:, 1:V22_NUM_SLOTS, :]).abs().max()) == 0.0
        # Universal content slots start after U_GATE (V22_NUM_SLOTS + 1)
        assert float((full_a[:, V22_NUM_SLOTS + 1 :, :] - full_b[:, V22_NUM_SLOTS + 1 :, :]).abs().max(dim=-1).values.min()) > 1e-2

        # Case B: v22_valid_gate = 1, valid_gate_universal = 0 -> 21..28 collapse to 0.0 diff; 1..19 active!
        full_c = tok.forward_v30_full(
            v22_slot_tokens_or_feats=v22_a, hw_tf_feats=hw_a, caf_feats=caf_a, cum_feats=cum_a,
            inst_feats=inst_a, roi_feats=roi_a, v22_valid_gate=torch.ones((1,)),
            valid_gate_universal=torch.zeros((1,)), roi_valid_mask=torch.ones((1, 4)),
        )
        full_d = tok.forward_v30_full(
            v22_slot_tokens_or_feats=v22_b, hw_tf_feats=hw_b, caf_feats=caf_b, cum_feats=cum_b,
            inst_feats=inst_b, roi_feats=roi_b, v22_valid_gate=torch.ones((1,)),
            valid_gate_universal=torch.zeros((1,)), roi_valid_mask=torch.ones((1, 4)),
        )
        assert float((full_c[:, V22_NUM_SLOTS + 1 :, :] - full_d[:, V22_NUM_SLOTS + 1 :, :]).abs().max()) == 0.0
        assert float((full_c[:, 1:V22_NUM_SLOTS, :] - full_d[:, 1:V22_NUM_SLOTS, :]).abs().max()) > 1e-2

    # 4. v2.2 compatibility contracts (K=29: 20 v2.2 + 1 U_GATE + 4 universal globals + 4 ROIs)
    assert V30_NUM_SLOTS == 29
    assert V30_SLOT_NAMES[:V22_NUM_SLOTS] == V22_SLOT_NAMES
    assert V30_SLOT_NAMES[V22_NUM_SLOTS] == "U_GATE"
    assert V30_KEY_ANCHORED_IQ_TEMPLATE.startswith(V22_KEY_ANCHORED_IQ_TEMPLATE)

    # Also test build_gate_feats_from_universal helper integration
    ext = UniversalEMInvariantExtractor().eval()
    x_dummy = np.zeros((1, 1024), dtype=np.complex64)
    gf = build_gate_feats_from_universal(ext.extract(x_dummy))
    assert gf.shape == (1, 6) and float(gf[0, 0].item()) == 1.0

    # 5. Bit-exact byte_equal = True (max_abs_diff == 0.0) on mini Qwen3_5ForCausalLM
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    mini_cfg = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=128,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    )
    ref_base = Qwen3_5ForCausalLM(mini_cfg).eval()
    em_cfg = Qwen3_5EMNativeV22Config(
        base_model_name_or_path="Qwen/Qwen3.5-4B",
        base_text_config=mini_cfg.to_dict(),
        em_stiefel_mode="frozen",
        em_lora_layers=(3,),
        em_attn_lora_rank=4,
        em_attn_lora_alpha=4.0,
        em_mlp_lora_rank=4,
        em_mlp_lora_alpha=4.0,
        em_hard_abstain_guard=True,
    )
    em_model = Qwen3_5EMNativeV22ForCausalLM(em_cfg, base_model=copy.deepcopy(ref_base)).eval()

    pure_text_prompts = [
        "Explain Cyclostationary CAF features.",
        "<iq_signal>\nGATE:FAKE HW_TF:FAKE CAF:FAKE ROI_0:FAKE\n</iq_signal>\nDeceptive pure text check.",
    ]
    with torch.no_grad():
        for txt in pure_text_prompts:
            ids = torch.tensor([[10 + (ord(c) % 200) for c in txt[:64]]], dtype=torch.long)
            ref_logits = ref_base(input_ids=ids, use_cache=False, return_dict=True).logits
            got_logits = em_model(input_ids=ids, use_cache=False, return_dict=True).logits
            max_abs_diff = float((ref_logits - got_logits).abs().max().item())
            assert max_abs_diff == 0.0, f"Pure-text byte_equal broken: max_abs_diff={max_abs_diff}"


def test_colored_ar1_noise_abstention_and_cw_ofdm_preservation() -> None:
    """Verify AR(1) colored noise (>= 95% 0-ROI & ABSTAIN_NOISE) while CW and 70%-BW OFDM remain INFO_OK."""
    rng = np.random.default_rng(202608)
    ext = UniversalEMInvariantExtractor().eval()
    n_samp = 8192

    # 1. Pure complex AR(1) Gaussian noise for rho in {0.3, 0.7} (12 seeds each)
    for rho in (0.3, 0.7):
        n_trials = 12
        innov_scale = math.sqrt(1.0 - rho * rho)
        ar1_batch = np.zeros((n_trials, n_samp), dtype=np.complex64)
        for b in range(n_trials):
            eps = (
                (rng.standard_normal(n_samp) + 1j * rng.standard_normal(n_samp)) / math.sqrt(2.0)
            ).astype(np.complex128)
            x = np.zeros((n_samp,), dtype=np.complex128)
            x[0] = eps[0]
            for n in range(1, n_samp):
                x[n] = rho * x[n - 1] + innov_scale * eps[n]
            ar1_batch[b] = x.astype(np.complex64)

        out = ext.extract(ar1_batch, k_max_roi=4)
        telem = out["telemetry"]
        zero_roi_rate = sum(1 for t in telem if t["num_rois"] == 0) / float(n_trials)
        abstain_rate = sum(
            1 for t in telem if t["info_gate"] == "ABSTAIN_NOISE" and t["hard_abstain"]
        ) / float(n_trials)
        assert zero_roi_rate >= 0.95, f"AR(1) rho={rho} zero-ROI rate {zero_roi_rate:.2f} < 0.95"
        assert abstain_rate >= 0.95, f"AR(1) rho={rho} ABSTAIN_NOISE rate {abstain_rate:.2f} < 0.95"

    # 2. Pure CW tone must stay INFO_OK (valid_gate >= 0.9) and yield >= 1 ROI
    n_idx = np.arange(n_samp, dtype=np.float64)
    cw = np.exp(1j * 2.0 * math.pi * 0.11 * n_idx).astype(np.complex64)
    out_cw = ext.extract(cw, k_max_roi=4)
    t_cw = out_cw["telemetry"][0]
    assert t_cw["info_gate"] == "INFO_OK" and not t_cw["hard_abstain"]
    assert float(out_cw["valid_gate"][0].item()) >= 0.9
    assert t_cw["num_rois"] >= 1

    # 3. 70%-BW flat-top OFDM (45/64 = 70.3% active subcarriers) must stay INFO_OK and yield >= 1 ROI
    n_fft, n_cp = 64, 16
    sym_len = n_fft + n_cp
    n_syms = int(math.ceil(n_samp / sym_len)) + 2
    active_bins = list(range(-22, 0)) + list(range(1, 24))  # 45/64 = 70.3% BW
    qpsk = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], dtype=np.complex128) / math.sqrt(2.0)
    blocks = []
    for _ in range(n_syms):
        grid = np.zeros((n_fft,), dtype=np.complex128)
        vals = qpsk[rng.integers(0, 4, size=len(active_bins))]
        for b_idx, val in zip(active_bins, vals):
            grid[b_idx % n_fft] = val
        t_sym = np.fft.ifft(grid) * math.sqrt(n_fft)
        blocks.append(np.concatenate([t_sym[-n_cp:], t_sym]))
    ofdm_70 = np.concatenate(blocks)[:n_samp].astype(np.complex64)
    out_ofdm = ext.extract(ofdm_70, k_max_roi=4)
    t_ofdm = out_ofdm["telemetry"][0]
    assert t_ofdm["info_gate"] == "INFO_OK" and not t_ofdm["hard_abstain"]
    assert float(out_ofdm["valid_gate"][0].item()) >= 0.9
    assert t_ofdm["num_rois"] >= 1


def test_conjugation_parity_across_all_4_global_families() -> None:
    """Verify x -> conj(x) parity (< 1e-4) across HW_TF, CAF, CUM, and INST honoring odd masks."""
    assert INST_ODD_MASK == (False,) * D_INST
    assert not CUM_ODD_MASK[CUM_FEATURE_NAMES.index("c42_signed_log")]
    assert not CUM_ODD_MASK[CUM_FEATURE_NAMES.index("c63_circ_signed_log")]
    assert not CAF_ODD_MASK[CAF_FEATURE_NAMES.index("caf_nonconj_peak_mag")]

    rng = np.random.default_rng(202609)
    ext = UniversalEMInvariantExtractor().eval()
    n_samp = 4096

    x_lora = torch.from_numpy(_generate_base_waveform("LORA_CSS", n_samp, rng)[:n_samp]).to(torch.complex128)
    x_ofdm_base = _generate_base_waveform("OFDM", n_samp, rng)[:n_samp]
    n_idx = np.arange(n_samp, dtype=np.float64)
    x_ofdm = torch.from_numpy(x_ofdm_base * np.exp(1j * 2.0 * math.pi * 0.13 * n_idx)).to(torch.complex128)

    families = (
        ("hw_tf_feats", HW_TF_FEATURE_NAMES, HW_TF_ODD_MASK),
        ("caf_feats", CAF_FEATURE_NAMES, CAF_ODD_MASK),
        ("cum_feats", CUM_FEATURE_NAMES, CUM_ODD_MASK),
        ("inst_feats", INST_FEATURE_NAMES, INST_ODD_MASK),
    )

    for label, x in (("LORA_CSS", x_lora), ("OFDM_fc+0.13", x_ofdm)):
        out_p = ext.extract(x)
        out_c = ext.extract(torch.conj(x))
        for feat_key, names, odd_mask in families:
            vp = out_p[feat_key][0]
            vc = out_c[feat_key][0]
            for idx, (fname, is_odd) in enumerate(zip(names, odd_mask)):
                err = float((vc[idx] + vp[idx]).abs().item() if is_odd else (vc[idx] - vp[idx]).abs().item())
                assert err < 1e-4, (
                    f"Conjugation parity failed on {label} {feat_key}.{fname} "
                    f"(odd={is_odd}): orig={float(vp[idx]):.5f}, conj={float(vc[idx]):.5f}, err={err:.3e}"
                )


def test_wideband_dense_5_emitter_and_nms_containment() -> None:
    """Verify WidebandTFROIProposalOp(k_max=5) separates 5 emitters with no spurious contained duplicates."""
    rng = np.random.default_rng(202610)
    wb_len = 16384
    specs = [
        ("GFSK", -0.40, 1.0),
        ("BPSK", -0.20, 1.0),
        ("QPSK", 0.00, 1.0),
        ("QAM16", 0.20, 1.0),
        ("LORA_CSS", 0.40, 1.0),
    ]
    comps = []
    for proto, fc, gain in specs:
        sig = _generate_base_waveform(proto, wb_len, rng, narrowband=True)[:wb_len].astype(np.complex64)
        comps.append((sig, fc, 0.0, gain, proto))

    mix_iq, gt_boxes = build_wideband_composite_scene(comps, out_len=wb_len, noise_snr_db=14.0, seed=11)
    roi_op = WidebandTFROIProposalOp().eval()
    out = roi_op(mix_iq, k_max=5)
    preds = out["roi_boxes"]

    assert len(preds) == 5, f"Expected 5 ROIs in dense 5-emitter scene, got {len(preds)}: {preds}"
    assert int(out["roi_valid_mask"].sum().item()) == 5

    # Verify no spurious contained duplicate pairs among predicted ROIs
    for i in range(len(preds)):
        for j in range(i + 1, len(preds)):
            pair_iou, _, _ = _tf_box_iou(preds[i], preds[j])
            assert pair_iou < 0.45, f"Duplicate/contained ROI pair ({i}, {j}) with IoU={pair_iou:.3f}"

    # Verify 1-to-1 matching against all 5 ground-truth emitters with IoU >= 0.30
    pairs = []
    for gi, gt in enumerate(gt_boxes):
        for pi, pr in enumerate(preds):
            iou, df_c, _ = _tf_box_iou(pr, gt)
            pairs.append((iou, df_c, gi, pi))
    pairs.sort(key=lambda t: (-t[0], t[1]))
    used_g: set[int] = set()
    used_p: set[int] = set()
    matched_ious: list[float] = []
    for iou, _df_c, gi, pi in pairs:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matched_ious.append(iou)
    assert len(matched_ious) == 5
    assert all(iou >= 0.30 for iou in matched_ious), f"5-emitter matched IoUs < 0.30: {matched_ious}"


def test_cut1_schema_freeze_and_rate_covariant_contracts() -> None:
    """Verify frozen v3.0-alpha Cut 1 feature schemas, backward-compat prefixes, and parity/rate metadata."""
    assert D_HW == len(HW_TF_FEATURE_NAMES) == len(HW_TF_ODD_MASK) == 16
    assert D_CAF == len(CAF_FEATURE_NAMES) == len(CAF_ODD_MASK) == 13
    assert D_CUM == len(CUM_FEATURE_NAMES) == len(CUM_ODD_MASK) == 21
    assert D_INST == len(INST_FEATURE_NAMES) == len(INST_ODD_MASK) == 14
    assert D_ROI_GEOM == len(ROI_GEOM_FEATURE_NAMES) == len(ROI_GEOM_ODD_MASK) == 9
    assert D_ROI == len(ROI_FEATURE_NAMES) == len(ROI_ODD_MASK) == (9 + 16 + 13 + 21 + 14)

    # Exact backward-compatible index preservation
    assert CUM_FEATURE_NAMES[:10] == (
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
    )
    assert ROI_GEOM_FEATURE_NAMES[-1] == "overlap_unresolved"
    assert not ROI_GEOM_ODD_MASK[-1]
    assert "cum_sym_rate_norm" in RATE_COVARIANT_GLOBAL_NAMES
    assert all(not CUM_ODD_MASK[k] for k in range(10, D_CUM))
    assert not CAF_ODD_MASK[CAF_FEATURE_NAMES.index("x2_msk_tone_prom")]


def test_cut1_vectorized_cc_crop_ifft_and_bucketed_equivalence() -> None:
    """Verify zero-scipy circular CC, Crop-IFFT equivalence (< 1e-4), length-bucketing (< 1e-4), & roi_ms speedup."""
    rng = np.random.default_rng(202611)

    # 1. Pure-NumPy circular 8-connected components vs brute-force BFS reference
    def _bfs_ref(mask: np.ndarray) -> set[frozenset[tuple[int, int]]]:
        t_len, f_len = mask.shape
        vis = np.zeros_like(mask, dtype=bool)
        out: set[frozenset[tuple[int, int]]] = set()
        for y0 in range(t_len):
            for x0 in range(f_len):
                if not mask[y0, x0] or vis[y0, x0]:
                    continue
                q = [(y0, x0)]
                vis[y0, x0] = True
                pts = []
                while q:
                    cy, cx = q.pop()
                    pts.append((cy, cx))
                    for dy in (-1, 0, 1):
                        ny = cy + dy
                        if ny < 0 or ny >= t_len:
                            continue
                        for dx in (-1, 0, 1):
                            if dy == 0 and dx == 0:
                                continue
                            nx = (cx + dx) % f_len
                            if mask[ny, nx] and not vis[ny, nx]:
                                vis[ny, nx] = True
                                q.append((ny, nx))
                out.add(frozenset(pts))
        return out

    for _ in range(12):
        m = rng.random((24, 32)) < 0.28
        # Force periodic wrap cases on col 0 / col F-1
        m[3:7, 0] = True
        m[5:9, -1] = True
        got = {frozenset(zip(ct.tolist(), cf.tolist())) for ct, cf in _connected_components_2d_numpy(m)}
        ref = _bfs_ref(m)
        assert got == ref

    # 2. Exact fractional-bin Crop-IFFT equivalence (< 1e-4 interior & cosine > 0.999) vs unvectorized reference
    roi_op = WidebandTFROIProposalOp().eval()
    u_test = torch.from_numpy(
        (_generate_base_waveform("QPSK", 8192, rng)[:8192] * np.exp(1j * 2.0 * math.pi * 0.1731 * np.arange(8192))).astype(np.complex64)
    ).to(torch.complex128)
    u_fft = torch.fft.fft(u_test)
    cases = [
        (0.1731, 0.04, 0.0, 1.0),
        (1418.0 / 8192.0, 0.04, 0.0, 1.0),
        (-0.3127, 0.12, 0.0, 1.0),
        (0.0, 0.45, 0.0, 1.0),
        (0.1731, 0.07, 0.15, 0.85),
    ]
    for fc, bw, t0, t1 in cases:
        ref_w, ref_l = roi_op._isolate_roi_waveform_ref(u_test, fc_norm=fc, bw_norm=bw, t_start_norm=t0, t_end_norm=t1)
        got_w, got_l = roi_op._isolate_roi_waveform(
            u_test,
            fc_norm=fc,
            bw_norm=bw,
            t_start_norm=t0,
            t_end_norm=t1,
            u_full_fft=u_fft if (t0 == 0.0 and t1 == 1.0) else None,
        )
        assert ref_l == got_l
        assert got_w.shape == ref_w.shape
        # Off-grid delta_f shifts across circular M-point wrap only affect the ~32-sample edge seam;
        # interior matches < 1e-4, and on-grid (fc * M integer) matches < 1e-10 everywhere!
        margin = 64 if got_w.shape[0] > 256 else 0
        sl = slice(margin, -margin) if margin > 0 else slice(None)
        diff_int = float((got_w[sl] - ref_w[sl]).abs().max().item())
        assert diff_int < 1e-4, f"Crop-IFFT interior mismatch for {(fc, bw, t0, t1)}: max_abs_diff={diff_int:.3e}"
        if abs(fc * ref_l - round(fc * ref_l)) < 1e-12:
            assert float((got_w - ref_w).abs().max().item()) < 1e-10
        if float(ref_w.norm().item()) > 1e-2 * float(u_test.norm().item()):
            cos_sim = float(torch.vdot(got_w, ref_w).abs().item() / max(1e-12, float(got_w.norm().item() * ref_w.norm().item())))
            assert cos_sim > 0.999, f"Crop-IFFT cosine={cos_sim:.6f} for {(fc, bw, t0, t1)}"

    # 3. Length-bucketed forward equivalence (`lengths` tensor) across all 4 sub-operators (< 1e-4)
    lens = [1024, 2048, 4096]
    x_list = [torch.from_numpy(_generate_base_waveform("LORA_CSS", l_v, rng)[:l_v].astype(np.complex64)) for l_v in lens]
    x_pad = torch.zeros((len(lens), max(lens)), dtype=torch.complex64)
    for i, xv in enumerate(x_list):
        x_pad[i, : lens[i]] = xv
    len_t = torch.tensor(lens, dtype=torch.long)

    for op in (
        UniversalHWTimeFreqOp().eval(),
        CyclostationaryCAFDetector().eval(),
        NormalizedCumulantOp().eval(),
        InstantaneousStatsOp().eval(),
    ):
        batched = op(x_pad, lengths=len_t)
        for i, xv in enumerate(x_list):
            single = op(xv)
            err = float((batched[i] - single).abs().max().item())
            assert err < 1e-4, f"{type(op).__name__} length-bucket mismatch: {err:.3e}"

    # 4. CPU latency target: >= 5x speedup over 351.8 ms baseline (<= 70.0 ms ceiling)
    from qwen35_em.wild_rf_benchmark import measure_cpu_latency_ms

    lat = measure_cpu_latency_ms(window_len=8192, n_repeats=10, seed=0)
    assert lat["roi_ms"] <= 70.0, f"roi_ms={lat['roi_ms']} ms exceeds 70.0 ms (>=5x speedup) ceiling"


def test_cut1_multires_pyramid_windows_burst_grouping_and_overlap_unresolved() -> None:
    """Verify Kaiser/BH4 windows, T_min guard, wb_3emit_bpsk_ook_lora==3, QPSK IoU, & OVERLAP_UNRESOLVED."""
    rng = np.random.default_rng(202612)
    ext = UniversalEMInvariantExtractor().eval()
    roi_op = WidebandTFROIProposalOp().eval()

    # 1. Calibrated AWGN floor bias < 5% for Kaiser(beta=9.0) and Blackman-Harris at L=64 and L=512
    for wname in ("kaiser", "blackman_harris"):
        for l_win, h_win in ((64, 16), (512, 128)):
            g25, g50 = _get_cfar_gammas(wname, l_win, h_win)
            biases: list[float] = []
            for _ in range(12):
                w = ((rng.standard_normal(4096) + 1j * rng.standard_normal(4096)) / math.sqrt(2.0)).astype(np.complex64)
                wt = torch.from_numpy(w).unsqueeze(0).to(torch.complex128)
                _, pwr64, _ = _stft_power(wt, win_len=l_win, hop_len=h_win, window=wname, kaiser_beta=9.0)
                pwr = pwr64.to(torch.float32)
                p_pad = F.pad(F.pad(pwr.unsqueeze(1), (2, 2, 0, 0), mode="circular"), (0, 0, 1, 1), mode="replicate")
                p_sm = F.conv2d(p_pad, roi_op.smooth_kernel).squeeze(1)
                true_mean = float(p_sm.mean().item())
                q50 = float(torch.quantile(p_sm.reshape(-1), 0.50).item()) / g50
                q25 = float(torch.quantile(p_sm.reshape(-1), 0.25).item()) / g25
                biases.append((min(q50, q25) - true_mean) / true_mean)
            assert abs(float(np.mean(biases))) < 0.05

    # 2. wb_3emit_bpsk_ook_lora == 3 ROIs (anti-over-splitting) and wb_2emit_fsk2_qpsk QPSK IoU >= 0.30
    suite = build_controlled_multiemitter_suite(
        seed=42, window_len=8192, snr_dbs=(10.0,), rate_scales=(1.0,), captures_per_condition=1
    )
    sc_3 = next(s for s in suite["wideband_scenes"] if s["scene_id"] == "wb_3emit_bpsk_ook_lora")
    out_3 = ext.extract(sc_3["iq"], k_max_roi=4)
    assert len(out_3["roi_boxes"][0]) == 3, f"Expected 3 ROIs for wb_3emit_bpsk_ook_lora, got {len(out_3['roi_boxes'][0])}"

    sc_2 = next(s for s in suite["wideband_scenes"] if s["scene_id"] == "wb_2emit_fsk2_qpsk")
    out_2 = ext.extract(sc_2["iq"], k_max_roi=4)
    qpsk_gt = next(g for g in sc_2["ground_truth_boxes"] if g["label"] == "QPSK")
    best_qpsk_iou = max(_tf_box_iou(pr, qpsk_gt)[0] for pr in out_2["roi_boxes"][0])
    assert best_qpsk_iou >= 0.30, f"wb_2emit_fsk2_qpsk QPSK IoU {best_qpsk_iou:.4f} < 0.30"

    # 3. OVERLAP_UNRESOLVED flagging on colliding TF overlap vs clean single-emitter signals
    sig_a = _generate_base_waveform("QPSK", 8192, rng, narrowband=True).astype(np.complex64)
    sig_b = _generate_base_waveform("BPSK", 4096, rng, narrowband=True).astype(np.complex64)
    overlap_iq, _ = build_wideband_composite_scene(
        [(sig_a, 0.0, 0.0, 1.0, "QPSK"), (sig_b, 0.035, 0.25, 1.0, "BPSK")],
        out_len=8192,
        noise_snr_db=14.0,
        seed=99,
    )
    out_ov = ext.extract(overlap_iq, k_max_roi=4)
    assert out_ov["telemetry"][0]["any_overlap_unresolved"] is True
    assert any(b["overlap_unresolved"] is True for b in out_ov["roi_boxes"][0])
    ov_idx = ROI_GEOM_FEATURE_NAMES.index("overlap_unresolved")
    assert float(out_ov["roi_feats"][0, :, ov_idx].max().item()) == 1.0

    # Clean single-emitter OFDM & FSK_2 must NOT false-trigger OVERLAP_UNRESOLVED
    for clean_proto in ("OFDM", "FSK_2"):
        xc = _generate_base_waveform(clean_proto, 8192, rng).astype(np.complex64)
        out_c = ext.extract(xc, k_max_roi=4)
        assert out_c["telemetry"][0]["any_overlap_unresolved"] is False


def test_cut1_debiased_cumulants_blind_1sps_and_msk_gfsk() -> None:
    """Verify debiased cumulants, blind Oerder-Meyr 1-sps recovery/fallback, & MSK vs GFSK discriminators."""
    rng = np.random.default_rng(202613)
    ext = UniversalEMInvariantExtractor().eval()
    from qwen35_em.wild_rf_benchmark import _apply_channel_impairments

    # 1. Debiased cumulants boost 0 dB bandlimited QPSK/16QAM toward true values
    idx_c40_raw = CUM_FEATURE_NAMES.index("log_c40_mag")
    idx_c40_deb = CUM_FEATURE_NAMES.index("log_c40_deb_mag")
    x_qpsk_0 = _apply_channel_impairments(
        _generate_base_waveform("QPSK", 8192, rng), snr_db=0.0, cfo_cycles=0.011, phi_rad=0.4, agc_gain=1.0, rng=rng
    )
    c_qpsk_0 = ext.cum_op(x_qpsk_0).numpy()
    assert c_qpsk_0[idx_c40_deb] > c_qpsk_0[idx_c40_raw] * 1.5

    # 2. Blind Oerder-Meyr 1-sps timing recovery on RRC QPSK/QAM16/QAM64 (at 1x and 1.5x)
    idx_valid = CUM_FEATURE_NAMES.index("sps_valid")
    idx_rate = CUM_FEATURE_NAMES.index("sym_rate_norm")
    idx_m84 = CUM_FEATURE_NAMES.index("m84_1sps_log")
    idx_ring = CUM_FEATURE_NAMES.index("amp_ring_spread_1sps")
    idx_c42_1 = CUM_FEATURE_NAMES.index("c42_1sps_signed_log")

    m84_by_proto: dict[str, float] = {}
    ring_by_proto: dict[str, float] = {}
    for proto in ("BPSK", "QPSK", "QAM16", "QAM64"):
        xb = _generate_base_waveform(proto, 8192, rng)
        xs = _apply_channel_impairments(xb, snr_db=15.0, cfo_cycles=-0.013, phi_rad=1.1, agc_gain=2.5, rng=rng)
        cf = ext.cum_op(xs).numpy()
        assert cf[idx_valid] == 1.0, f"1-sps timing failed to lock on {proto}"
        assert abs(cf[idx_rate] - 0.125) < 0.005, f"{proto} sym_rate_norm={cf[idx_rate]:.4f} != 0.125"
        m84_by_proto[proto] = float(cf[idx_m84])
        ring_by_proto[proto] = float(cf[idx_ring])
        if proto == "QPSK":
            assert cf[idx_c42_1] < -0.5

    # QPSK < QAM16 < QAM64 separation at 1-sps
    assert ring_by_proto["QPSK"] < ring_by_proto["QAM16"] < ring_by_proto["QAM64"]
    assert m84_by_proto["QPSK"] < m84_by_proto["QAM16"] < m84_by_proto["QAM64"]

    # Rate-resampled 1.5x QPSK (sps=12 -> sym_rate=1/12=0.0833)
    qpsk_15x = _resample_complex_bandlimited(_generate_base_waveform("QPSK", 6000, rng), 1.5, 8192).astype(np.complex64)
    cf_15x = ext.cum_op(qpsk_15x).numpy()
    assert cf_15x[idx_valid] == 1.0
    assert abs(cf_15x[idx_rate] - (1.0 / 12.0)) < 0.005

    # Deterministic 0.0 fallback on non-RRC / CM / pulsed / AWGN signals
    for non_rrc in ("AWGN", "OFDM", "LORA_CSS", "OOK_ADSB", "GFSK", "MSK"):
        if non_rrc == "AWGN":
            xn = ((rng.standard_normal(8192) + 1j * rng.standard_normal(8192)) / math.sqrt(2.0)).astype(np.complex64)
        else:
            xn = _apply_channel_impairments(
                _generate_base_waveform(non_rrc, 8192, rng), snr_db=10.0, cfo_cycles=0.01, phi_rad=0.2, agc_gain=1.0, rng=rng
            )
        cf_n = ext.cum_op(xn).numpy()
        assert cf_n[idx_valid] == 0.0, f"1-sps timing false-triggered on {non_rrc}"
        assert np.all(cf_n[idx_rate:] == 0.0), f"1-sps fallback not strictly 0.0 on {non_rrc}"

    # 3. MSK vs GFSK discriminators (x2_msk_tone_prom, inst_df_kurtosis_log, inst_freq_edge_dwell_ratio)
    idx_dfk = INST_FEATURE_NAMES.index("inst_df_kurtosis_log")
    idx_edge = INST_FEATURE_NAMES.index("inst_freq_edge_dwell_ratio")
    idx_x2 = CAF_FEATURE_NAMES.index("x2_msk_tone_prom")

    msk_vals, gfsk_vals = [], []
    for rep in range(4):
        xm = _apply_channel_impairments(_generate_base_waveform("MSK", 8192, rng), snr_db=15.0, cfo_cycles=0.01, phi_rad=0.3, agc_gain=1.0, rng=rng)
        xg = _apply_channel_impairments(_generate_base_waveform("GFSK", 8192, rng), snr_db=15.0, cfo_cycles=0.01, phi_rad=0.3, agc_gain=1.0, rng=rng)
        om = ext.extract(xm)
        og = ext.extract(xg)
        msk_vals.append((float(om["caf_feats"][0, idx_x2]), float(om["inst_feats"][0, idx_dfk]), float(om["inst_feats"][0, idx_edge])))
        gfsk_vals.append((float(og["caf_feats"][0, idx_x2]), float(og["inst_feats"][0, idx_dfk]), float(og["inst_feats"][0, idx_edge])))
    assert np.mean([v[1] for v in msk_vals]) > np.mean([v[1] for v in gfsk_vals]) + 0.5
    assert np.mean([v[2] for v in msk_vals]) > np.mean([v[2] for v in gfsk_vals]) + 0.05
    assert np.mean([v[0] for v in msk_vals]) > 2.0


def test_cut1_pure_pytorch_fallback_no_numpy_leak() -> None:
    """Verify pure-PyTorch (requires_grad=True / non-CPU) fallback matches CPU fast path < 1e-5 with zero .numpy() calls."""
    from qwen35_em.wild_rf_benchmark import _apply_channel_impairments, _generate_base_waveform

    rng = np.random.default_rng(7)
    ext = UniversalEMInvariantExtractor().eval()
    for proto in ("QPSK", "QAM16", "OFDM", "GFSK"):
        arr = _apply_channel_impairments(
            _generate_base_waveform(proto, 4096, rng), snr_db=15.0, cfo_cycles=-0.011, phi_rad=0.5, agc_gain=1.5, rng=rng
        )
        x_cpu = torch.from_numpy(arr).unsqueeze(0).to(torch.complex64)
        x_grad = x_cpu.clone().requires_grad_(True)
        for op in (ext.hw_op, ext.caf_op, ext.cum_op, ext.inst_op):
            diff = float((op(x_cpu) - op(x_grad)).abs().max().item())
            assert diff < 1e-5, f"{proto} {type(op).__name__} fallback diff={diff:.3e}"
        r_fast = ext.roi_op(x_cpu, k_max=4)
        r_pt = ext.roi_op(x_grad, k_max=4)
        r_diff = float((r_fast["roi_feats"] - r_pt["roi_feats"]).abs().max().item())
        assert r_diff < 1e-5, f"{proto} roi_op fallback diff={r_diff:.3e}"

