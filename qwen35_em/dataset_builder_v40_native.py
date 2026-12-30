"""Qwen3.5-4B-EM `v4.0` Native 33-Slot Streaming Continuous-IQ Dataset Builder & Eval Suites.

Strict Zero-Leakage Protocol:
  - ZERO Gate 2 real SDR pages (`realrf_raw_iq_210p`) in training or conformal calibration.
  - ZERO held-out synthetic unseen OOD protocols (`QAM64`, `MSK`, `FHSS_HOP`) in training or conformal calibration.
  - ZERO held-out real wild unseen OOD protocols (`WILD_UNSEEN_OOD_PROTOCOLS`) in training or conformal calibration.
  - ZERO ASCII numbers or telemetry tables in prompts or `<iq_signal>` templates.

Combines:
  1. All `v2.2` Gate-preservation families (`slot4`, `cfo_gap`, `abstain`, `open_diag`).
  2. All `v3.0` Universal + Capture-Disjoint Wild RF families (`v30_proto`, `v30_wild_rf`,
     `v30_multi_roi`, `v30_ood`, `v30_params`).
  3. Four `v4.0` Constructive Math Families (C1-C4):
     - `v40_stream_long`: `N = 32,768..65,536` long-horizon streaming (`duty_band`, `late_burst`).
     - `v40_deconf_hw`: 8-bit `.cu8` quantization, 7-tap LTI FIR, minor I/Q imbalance, non-circular BPSK/OOK.
     - `v40_overlap_cert`: certified 3-state two-source overlap (`RESOLVED_2SRC | OVERLAP_UNIDENTIFIABLE | SINGLE_OR_MISMATCH`).
     - `v40_conformal_hier`: capture-level hierarchical Mondrian conformal readout (`FAMILY_AND_LEAF_CALIBRATED | FAMILY_OK_LEAF_UNRESOLVED | NO_FAMILY_ACCEPTED_OOD`).
"""
from __future__ import annotations

import json
import math
from typing import Any, Literal, Sequence

import numpy as np
import torch

from .dataset_builder_v2_native import NativeEMSample, _rng, build_v2_native_dataset
from .dataset_builder_v30_native import (
    ALIEN_TRAIN_OOD_WAVEFORMS,
    PROTOCOL_TO_MOD_FAMILY,
    _augment_wild_iq_symmetry,
    _gen_ar1_noise,
    _gen_awgn_noise,
    _generate_disjoint_alien_waveform,
    _get_oracle_extractor,
    _make_one_v30_multi_roi_sample,
    _make_one_v30_ood_abstain_sample,
    _make_one_v30_params_sample,
    _make_one_v30_proto_sample,
    _make_one_v30_wild_rf_sample,
    _make_synth_protocol_iq,
    _precompute_wild_pool_metadata,
    build_v30_eval_suites,
    build_wild_rf_eval_suites,
)
from .em_operator_frontend import PAGE_SAMPLES
from .hardware_deconfounder_v40 import HardwareDeconfoundedSpectralCoherenceOp
from .hierarchical_conformal_v40 import (
    HierarchicalMondrianConformalCalibrator,
    map_mod_to_superfamily,
)
from .native_kernel_v40 import build_v40_conformal_feature_vector
from .overlap_separator_v40 import OverlapTwoSourceSeparatorV40
from .streaming_complex_gdn_v40 import MultiScaleStreamingComplexGDN
from .train_v21_native_gpu import (
    _make_one_abstain_sample,
    _make_one_cfo_gap_sample,
    _make_one_slot4_sample,
)
from .wild_rf_benchmark import (
    CONTROLLED_PROTOCOLS,
    UNSEEN_OOD_PROTOCOLS,
    _apply_channel_impairments,
    _generate_base_waveform,
    _resample_complex_bandlimited,
)
from .wild_rf_datasets import WILD_UNSEEN_OOD_PROTOCOLS, build_wideband_composite_scene

V40_NATIVE_DOMAIN: str = "QWEN35_4B_EM_V40_GA_NATIVE_2026"

_ORACLE_C1: MultiScaleStreamingComplexGDN | None = None
_ORACLE_C2: HardwareDeconfoundedSpectralCoherenceOp | None = None
_ORACLE_C3: OverlapTwoSourceSeparatorV40 | None = None


def _get_oracle_c1() -> MultiScaleStreamingComplexGDN:
    global _ORACLE_C1
    if _ORACLE_C1 is None:
        _ORACLE_C1 = MultiScaleStreamingComplexGDN().eval()
    return _ORACLE_C1


def _get_oracle_c2() -> HardwareDeconfoundedSpectralCoherenceOp:
    global _ORACLE_C2
    if _ORACLE_C2 is None:
        _ORACLE_C2 = HardwareDeconfoundedSpectralCoherenceOp().eval()
    return _ORACLE_C2


def _get_oracle_c3() -> OverlapTwoSourceSeparatorV40:
    global _ORACLE_C3
    if _ORACLE_C3 is None:
        _ORACLE_C3 = OverlapTwoSourceSeparatorV40().eval()
    return _ORACLE_C3


# ---------------------------------------------------------------------------
# 1. C1 Long-Horizon Streaming Samples (N = 32,768 .. 65,536)
# ---------------------------------------------------------------------------

def _make_one_v40_stream_long_sample(
    rng: np.random.Generator,
    idx: int,
    *,
    n_samples: int | None = None,
    protocol: str | None = None,
    scenario: Literal["late_low", "late_mid", "early_low", "early_mid", "high_cont"] | None = None,
    allow_all_high_cont: bool = False,
    long_only: bool = False,
) -> NativeEMSample:
    n_tot = int(n_samples or rng.choice([49152, 65536] if long_only else [32768, 49152, 65536]))
    scen_cycle = ("late_low", "early_low", "late_mid", "early_mid", "high_cont")
    scen = scenario or scen_cycle[idx % len(scen_cycle)]

    # For high_cont we pick continuous-duty protocols by default (or all CONTROLLED_PROTOCOLS if allow_all_high_cont)
    if scen == "high_cont" and protocol is None:
        cont_protos = (
            list(CONTROLLED_PROTOCOLS)
            if allow_all_high_cont
            else [p for p in CONTROLLED_PROTOCOLS if p != "OOK_ADSB"]
        )
        proto = str(cont_protos[idx % len(cont_protos)])
    else:
        proto = str(protocol or CONTROLLED_PROTOCOLS[idx % len(CONTROLLED_PROTOCOLS)])
    if proto in UNSEEN_OOD_PROTOCOLS:
        raise ValueError(f"Refusing unseen OOD protocol {proto} in C1 generator")

    ext = _get_oracle_extractor()
    c1_op = _get_oracle_c1()

    iq = np.zeros((n_tot,), dtype=np.complex64)
    duty_band = "MID"
    late_burst = False

    for attempt in range(4):
        snr_db = float(rng.choice([8.0, 12.0, 16.0])) + 2.0 * attempt
        rate = float(rng.choice([1.0, 1.5]))
        x_base, _ = _make_synth_protocol_iq(rng, proto, n_samp=n_tot, rate_scale=rate, snr_db=snr_db + 6.0)
        x_c = x_base.astype(np.complex128)
        x_c = x_c / max(float(np.sqrt(np.mean(np.abs(x_c) ** 2))), 1e-12)

        noise_pwr = 1.0 / (10.0 ** (snr_db / 10.0))
        w = math.sqrt(0.5 * noise_pwr) * (rng.standard_normal(n_tot) + 1j * rng.standard_normal(n_tot))

        if scen == "high_cont":
            env = np.ones((n_tot,), dtype=np.float64)
            sig = x_c * env + w
        elif scen in ("late_low", "late_mid"):
            # Weak valid preamble in [0, 16384) so iq_univ passes INFO_OK + protocol,
            # while >= 75% of energy is concentrated in a strong burst at t > 16384!
            env = np.zeros((n_tot,), dtype=np.float64)
            env[:16384] = 0.35
            avail = n_tot - 18432
            b_frac = 0.18 if scen == "late_low" else 0.50
            b_len = max(2048, min(avail - 512, int(round(n_tot * b_frac))))
            b_start = 18432 + int(rng.integers(0, max(1, avail - b_len)))
            env[b_start : b_start + b_len] = 2.4
            sig = x_c * env + w * 0.40
        else:
            # Early burst concentrated inside [0, 16384) with weak tail at t > 16384
            env = np.zeros((n_tot,), dtype=np.float64)
            if scen == "early_low":
                b_len = int(round(0.18 * n_tot))
                b_len = max(2048, min(15360, b_len))
                b_start = int(rng.integers(256, max(257, 16000 - b_len)))
            else:
                b_len = 15800
                b_start = 256
            env[b_start : b_start + b_len] = 2.2
            if scen == "early_mid":
                # Add a secondary mild segment before 28000 to land in MID duty without late concentration
                s2_end = min(n_tot, max(20000, int(0.44 * n_tot)))
                env[16384:s2_end] = 0.95
            sig = x_c * env + w * 0.40

        agc = float(10.0 ** rng.uniform(-0.4, 0.4))
        iq = (sig * agc).astype(np.complex64)

        with torch.no_grad():
            u_telem = ext.extract(iq[:16384], k_max_roi=4)["telemetry"][0]
            c1_out = c1_op(torch.from_numpy(iq).unsqueeze(0))
        if u_telem["info_gate"] != "INFO_OK":
            continue

        duty_val = float(c1_out["telemetry"]["macro_active_duty"])
        duty_band = "LOW" if duty_val < 0.30 else ("MID" if duty_val < 0.72 else "HIGH")
        e_early = float(np.mean(np.abs(iq[:16384]) ** 2))
        e_late = float(np.mean(np.abs(iq[16384:]) ** 2))
        late_frac = float(np.sum(np.abs(iq[16384:]) ** 2)) / max(float(np.sum(np.abs(iq) ** 2)), 1e-18)
        late_burst = bool((late_frac >= 0.70) and (e_late > 1.8 * e_early))
        break

    q = (
        "Analyze this full-length streaming RF baseband IQ capture and return a strict compact JSON object with keys: "
        "info_gate, protocol, duty_band, late_burst, abstain."
    )
    payload = {
        "info_gate": "INFO_OK",
        "protocol": proto,
        "duty_band": duty_band,
        "late_burst": late_burst,
        "abstain": False,
    }
    tgt = json.dumps(payload, separators=(",", ":"))
    return NativeEMSample(
        sample_id=f"v40_c1_{scen}_{proto}_{idx:05d}",
        family="v40_stream_long",
        task=f"stream_{scen}",
        iq_page=iq,
        question=q,
        target_response=tgt,
        expected_sem=duty_band,
        expected_ans=str(late_burst).lower(),
        is_abstain=False,
        meta={
            "protocol": proto,
            "scenario": scen,
            "num_samples": n_tot,
            "expected_json": payload,
        },
    )


# ---------------------------------------------------------------------------
# 2. C2 Hardware-Deconfounded & Quantization Samples
# ---------------------------------------------------------------------------

def _make_one_v40_deconf_hw_sample(
    rng: np.random.Generator,
    idx: int,
    *,
    scenario: Literal["quant_cu8", "lti_7tap", "minor_iq_imb", "noncirc_real"] | None = None,
    n_samples: int = 8192,
) -> NativeEMSample:
    scen_cycle = ("quant_cu8", "lti_7tap", "minor_iq_imb", "noncirc_real")
    scen = scenario or scen_cycle[idx % len(scen_cycle)]

    proper_protos = ("OFDM", "QPSK", "QAM16", "LORA_CSS", "GFSK")
    noncirc_protos = ("BPSK", "OOK_ADSB")

    ext = _get_oracle_extractor()
    c2_op = _get_oracle_c2()

    iq = np.zeros((n_samples,), dtype=np.complex64)
    proto = "OFDM"
    quant_c4_ok = True
    wl_verdict = "PROPER_BALANCED"

    for attempt in range(4):
        snr_db = float(rng.choice([10.0, 14.0, 18.0])) + 2.0 * attempt
        if scen == "noncirc_real":
            proto = noncirc_protos[(idx + attempt) % len(noncirc_protos)]
            # Near-zero CFO preserves intrinsic non-circularity E[z^2] != 0
            iq_raw, _ = _make_synth_protocol_iq(rng, proto, n_samp=n_samples, snr_db=snr_db, cfo_max=2e-5)
            z = iq_raw.astype(np.complex128)
            # Align carrier phase near real axis to guarantee clear non-circularity check
            if proto == "OOK_ADSB":
                z = z * np.exp(-1j * np.angle(np.mean(z * z) + 1e-12) * 0.5)
            iq = z.astype(np.complex64)
        elif scen == "quant_cu8":
            proto = proper_protos[(idx + attempt) % len(proper_protos)]
            iq_raw, _ = _make_synth_protocol_iq(rng, proto, n_samp=n_samples, snr_db=snr_db)
            z = iq_raw.astype(np.complex128)
            z = z - np.mean(z)
            q_max = max(float(np.max(np.abs(z.real))), float(np.max(np.abs(z.imag))), 1e-12)
            zn = 0.92 * z / q_max
            re_q = np.round((np.clip(zn.real, -1.0, 1.0) + 1.0) * 127.5) / 127.5 - 1.0
            im_q = np.round((np.clip(zn.imag, -1.0, 1.0) + 1.0) * 127.5) / 127.5 - 1.0
            agc = float(10.0 ** rng.uniform(-0.3, 0.3))
            iq = ((re_q + 1j * im_q) * agc).astype(np.complex64)
        elif scen == "lti_7tap":
            proto = proper_protos[(idx + attempt) % len(proper_protos)]
            iq_raw, _ = _make_synth_protocol_iq(rng, proto, n_samp=n_samples, snr_db=snr_db)
            h7 = np.array([1.0, 0.25 + 0.12j, -0.15 + 0.08j, 0.10 - 0.06j, 0.05 + 0.03j, -0.03, 0.04j], dtype=np.complex128)
            h7 /= np.linalg.norm(h7)
            zf = np.convolve(iq_raw.astype(np.complex128), h7, mode="same")
            iq = zf.astype(np.complex64)
        else:
            # minor_iq_imb: |t| <= 0.15
            proto = proper_protos[(idx + attempt) % len(proper_protos)]
            iq_raw, _ = _make_synth_protocol_iq(rng, proto, n_samp=n_samples, snr_db=snr_db)
            z = iq_raw.astype(np.complex128)
            ang_t = float(rng.uniform(-math.pi, math.pi))
            mag_t = float(rng.uniform(0.09, 0.14))
            t_imb = mag_t * np.exp(1j * ang_t)
            iq = (z + t_imb * np.conj(z)).astype(np.complex64)

        with torch.no_grad():
            u_telem = ext.extract(iq, k_max_roi=4)["telemetry"][0]
            c2_telem = c2_op(torch.from_numpy(iq).unsqueeze(0))["telemetry"][0]
        wl_v = str(c2_telem["wl_verdict"])
        if u_telem["info_gate"] == "INFO_OK" and wl_v in (
            "PROPER_BALANCED",
            "MINOR_IMBALANCE_COMPATIBLE",
            "INTRINSIC_NONCIRCULAR_OR_SEVERE",
        ):
            quant_c4_ok = bool(c2_telem["quant_cert_c4_ok"])
            wl_verdict = wl_v
            break

    q = (
        "Diagnose hardware deconfounding, quantization cumulant certification, widely-linear I/Q circularity, "
        "and protocol from raw IQ. Return a strict compact JSON object with keys: "
        "info_gate, protocol, quant_c4_ok, wl_verdict, abstain."
    )
    payload = {
        "info_gate": "INFO_OK",
        "protocol": proto,
        "quant_c4_ok": quant_c4_ok,
        "wl_verdict": wl_verdict,
        "abstain": False,
    }
    tgt = json.dumps(payload, separators=(",", ":"))
    return NativeEMSample(
        sample_id=f"v40_c2_{scen}_{proto}_{idx:05d}",
        family="v40_deconf_hw",
        task=f"deconf_{scen}",
        iq_page=iq,
        question=q,
        target_response=tgt,
        expected_sem=wl_verdict,
        expected_ans=str(quant_c4_ok).lower(),
        is_abstain=False,
        meta={"protocol": proto, "scenario": scen, "expected_json": payload},
    )


# ---------------------------------------------------------------------------
# 3. C3 Certified Two-Source Overlap & Ambiguity Contract Samples
# ---------------------------------------------------------------------------

def _make_one_v40_overlap_sample(
    rng: np.random.Generator,
    idx: int,
    *,
    scenario: Literal["resolved_chirp_tone", "resolved_bimodal_tf", "unident_gauss_col", "single_source"] | None = None,
    fmt_kind: Literal["line", "json"] | None = None,
    n_samples: int = 8192,
) -> NativeEMSample:
    scen_cycle = (
        "resolved_chirp_tone",
        "resolved_bimodal_tf",
        "unident_gauss_col",
        "resolved_chirp_tone",
        "unident_gauss_col",
        "single_source",
    )
    scen = scenario or scen_cycle[idx % len(scen_cycle)]
    fk = fmt_kind or ("json" if (idx % 3 == 2) else "line")

    ext = _get_oracle_extractor()
    c3_op = _get_oracle_c3()

    t = np.arange(n_samples, dtype=np.float64) - 0.5 * (n_samples - 1)
    iq = np.zeros((n_samples,), dtype=np.complex64)
    sep_status = "SINGLE_OR_MISMATCH"
    s1_true = None
    s2_true = None
    c3_meta: dict[str, Any] = {}

    for attempt in range(5):
        if scen == "resolved_chirp_tone":
            slope_dir = 1.0 if (idx % 2 == 0) else -1.0
            slope = slope_dir * float(rng.uniform(0.22, 0.34)) / float(n_samples)
            f0 = float(rng.uniform(-0.08, 0.08))
            f_tone = float(rng.choice([-0.16, -0.11, 0.11, 0.16]))
            amp2 = float(rng.uniform(0.75, 1.05))
            s1 = np.exp(1j * math.pi * slope * (t * t) + 1j * 2.0 * math.pi * f0 * t)
            s2 = amp2 * np.exp(1j * 2.0 * math.pi * f_tone * t)
            snr_db = float(rng.choice([16.0, 20.0, 24.0]))
            sig_p = float(np.mean(np.abs(s1 + s2) ** 2))
            ns = math.sqrt(0.5 * sig_p / (10.0 ** (snr_db / 10.0)))
            w = ns * (rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples))
            iq = (s1 + s2 + w).astype(np.complex64)
            s1_true, s2_true = s1.astype(np.complex64), s2.astype(np.complex64)
        elif scen == "resolved_bimodal_tf":
            f1 = float(rng.uniform(-0.30, -0.16))
            f2 = float(rng.uniform(0.16, 0.30))
            p_a = str(rng.choice(["GFSK", "BPSK", "QPSK"]))
            p_b = str(rng.choice(["GFSK", "BPSK", "QPSK"]))
            x1 = _generate_base_waveform(p_a, n_samples, rng, narrowband=True)[:n_samples]
            x2 = _generate_base_waveform(p_b, n_samples, rng, narrowband=True)[:n_samples]
            s1 = x1 * np.exp(1j * 2.0 * math.pi * f1 * t)
            s2 = float(rng.uniform(0.75, 1.1)) * x2 * np.exp(1j * 2.0 * math.pi * f2 * t)
            snr_db = float(rng.choice([16.0, 20.0, 24.0]))
            sig_p = float(np.mean(np.abs(s1 + s2) ** 2))
            ns = math.sqrt(0.5 * sig_p / (10.0 ** (snr_db / 10.0)))
            w = ns * (rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples))
            iq = (s1 + s2 + w).astype(np.complex64)
            s1_true, s2_true = s1.astype(np.complex64), s2.astype(np.complex64)
        elif scen == "unident_gauss_col":
            # Colored proper complex Gaussian / high-mu narrowband collision passing INFO_OK
            if (idx + attempt) % 2 == 0:
                # Two overlapping narrowband proper complex Gaussians separated by tiny df (passes INFO_OK + high-mu!)
                fc0 = float(rng.uniform(-0.18, 0.14))
                df = float(rng.uniform(0.018, 0.032))
                g1 = (rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples)) / math.sqrt(2.0)
                g2 = (rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples)) / math.sqrt(2.0)
                # Smooth narrowband FIR lowpass (63-tap Hann-windowed sinc)
                k_tap = np.arange(-31, 32, dtype=np.float64)
                lp = np.sinc(0.05 * k_tap) * np.hanning(63)
                lp /= np.linalg.norm(lp)
                nb1 = np.convolve(g1, lp, mode="same") * np.exp(1j * 2.0 * math.pi * fc0 * t)
                nb2 = np.convolve(g2, lp, mode="same") * np.exp(1j * 2.0 * math.pi * (fc0 + df) * t)
                iq = (nb1 + 0.9 * nb2).astype(np.complex64)
            else:
                # Colliding two wideband emitters with partial frequency overlap (high-mu collision!)
                fc0 = float(rng.uniform(-0.14, 0.10))
                df = float(rng.uniform(0.022, 0.036))
                w1 = _generate_base_waveform("OFDM", n_samples, rng, narrowband=True)[:n_samples]
                w2 = _generate_base_waveform("QAM16", n_samples, rng, narrowband=True)[:n_samples]
                iq, _ = build_wideband_composite_scene(
                    [(w1.astype(np.complex64), fc0, 0.0, 1.0, "OFDM"),
                     (w2.astype(np.complex64), fc0 + df, 0.2, 1.0, "QAM16")],
                    out_len=n_samples,
                    noise_snr_db=12.0,
                    seed=int(rng.integers(0, 2**31 - 1)),
                )
        else:
            # single_source (e.g. single OFDM / QPSK / GFSK emitter, overlap_hint=False)
            proto_s = ("OFDM", "QPSK", "GFSK")[(idx + attempt) % 3]
            iq, _ = _make_synth_protocol_iq(rng, proto_s, n_samp=n_samples, snr_db=float(rng.choice([8.0, 12.0, 16.0])))

        with torch.no_grad():
            u_telem = ext.extract(iq, k_max_roi=4)["telemetry"][0]
            ov_hint = bool(u_telem.get("any_overlap_unresolved", False))
            c3_out = c3_op(torch.from_numpy(iq).unsqueeze(0), overlap_hint=ov_hint)
        got_status = str(c3_out["telemetry"][0]["sep_status"])
        want_status = (
            "RESOLVED_2SRC"
            if scen.startswith("resolved_")
            else ("OVERLAP_UNIDENTIFIABLE" if scen == "unident_gauss_col" else "SINGLE_OR_MISMATCH")
        )
        if u_telem["info_gate"] == "INFO_OK" and got_status == want_status:
            sep_status = got_status
            c3_meta = dict(c3_out["telemetry"][0])
            break
    else:
        # Accept actual operator state on last draw so slot vs target never disagrees
        with torch.no_grad():
            u_telem = ext.extract(iq, k_max_roi=4)["telemetry"][0]
            c3_out = c3_op(torch.from_numpy(iq).unsqueeze(0), overlap_hint=bool(u_telem.get("any_overlap_unresolved", False)))
        sep_status = str(c3_out["telemetry"][0]["sep_status"])
        c3_meta = dict(c3_out["telemetry"][0])

    identifiable = (sep_status == "RESOLVED_2SRC")
    if fk == "json":
        q = (
            "Diagnose two_source overlap_status and identifiability from raw IQ using SEP_CERT. "
            "Return a strict compact JSON object with keys: sep_status, identifiable, abstain."
        )
        payload = {"sep_status": sep_status, "identifiable": identifiable, "abstain": False}
        tgt = json.dumps(payload, separators=(",", ":"))
        meta = {"scenario": scen, "expected_json": payload, "c3_telemetry": c3_meta}
    else:
        q = (
            "Diagnose two_source overlap_status and identifiability from raw IQ using SEP_CERT.\n"
            "Format: SEP_STATUS=<RESOLVED_2SRC|OVERLAP_UNIDENTIFIABLE|SINGLE_OR_MISMATCH>|IDENTIFIABLE=<true|false>"
        )
        tgt = f"SEP_STATUS={sep_status}|IDENTIFIABLE={'true' if identifiable else 'false'}"
        meta = {"scenario": scen, "c3_telemetry": c3_meta}

    if s1_true is not None and s2_true is not None:
        meta["s1_true"] = s1_true
        meta["s2_true"] = s2_true

    return NativeEMSample(
        sample_id=f"v40_c3_{scen}_{fk}_{idx:05d}",
        family="v40_overlap_cert",
        task=f"overlap_{scen}_{fk}",
        iq_page=iq,
        question=q,
        target_response=tgt,
        expected_sem=sep_status,
        expected_ans=str(identifiable).lower(),
        is_abstain=False,
        meta=meta,
    )


# ---------------------------------------------------------------------------
# 4. C4 Capture-Level Hierarchical Mondrian Conformal Samples
# ---------------------------------------------------------------------------

def _extract_116d_for_iq(iq: np.ndarray) -> np.ndarray:
    ext = _get_oracle_extractor()
    c1_op = _get_oracle_c1()
    c2_op = _get_oracle_c2()
    iq_t = torch.from_numpy(np.asarray(iq, dtype=np.complex64).reshape(1, -1))
    iq_univ = iq_t[:, :16384] if iq_t.shape[1] > 16384 else iq_t
    with torch.no_grad():
        u_out = ext.extract(iq_univ, k_max_roi=4)
        c1_out = c1_op(iq_t)
        c2_out = c2_op(iq_univ)
        x116 = build_v40_conformal_feature_vector(
            hw_tf_feats=u_out["hw_tf_feats"],
            caf_feats=u_out["caf_feats"],
            cum_feats=u_out["cum_feats"],
            inst_feats=u_out["inst_feats"],
            stream_gdn_feats=c1_out["stream_feats"],
            deconf_coh_feats=c2_out["deconf_feats"],
            quant_w_cum4=c2_out["w_cum4"],
        )
    return x116[0].detach().cpu().numpy()


def _make_impulsive_ood_waveform(rng: np.random.Generator, n_samples: int = 16384) -> np.ndarray:
    """Sparse high-crest Dirac impulse train outside all RF modulation manifolds (INFO_OK)."""
    n = int(n_samples)
    sig = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.002
    n_imp = max(8, n // 1024)
    base_pos = np.linspace(300, max(400, n - 300), n_imp, dtype=np.int64)
    jitter = rng.integers(-40, 41, size=n_imp)
    for pos in np.clip(base_pos + jitter, 2, n - 3):
        amp = float(rng.uniform(24.0, 36.0)) * np.exp(1j * float(rng.uniform(-math.pi, math.pi)))
        sig[int(pos)] += amp
    rms = float(np.sqrt(np.mean(np.abs(sig) ** 2) + 1e-12))
    return np.ascontiguousarray((sig / rms).astype(np.complex64))


def _make_real_square_ood_waveform(rng: np.random.Generator, n_samples: int = 16384) -> np.ndarray:
    """Hard-clipped real square-wave capture outside all complex RF modulation manifolds (INFO_OK)."""
    n = int(n_samples)
    t = np.arange(n, dtype=np.float64)
    f0 = float(rng.uniform(0.025, 0.095))
    phi = float(rng.uniform(-math.pi, math.pi))
    sq = np.sign(np.sin(2.0 * math.pi * f0 * t + phi))
    sq = sq + 0.015 * rng.standard_normal(n)
    rms = float(np.sqrt(np.mean(np.abs(sq) ** 2) + 1e-12))
    return np.ascontiguousarray((sq / rms).astype(np.complex64))


def _make_one_v40_conformal_sample(
    rng: np.random.Generator,
    idx: int,
    *,
    wild_pool_records: Sequence[dict[str, Any]] | None = None,
    conformal_calibrator: HierarchicalMondrianConformalCalibrator | None = None,
) -> NativeEMSample:
    q = (
        "Report the capture-level hierarchical Mondrian conformal calibration status, best super_family, "
        "and best protocol leaf from raw IQ. Return a strict compact JSON object with keys: "
        "conf_status, best_family, best_leaf, abstain."
    )

    use_ood = (idx % 4 == 3) or (not wild_pool_records)
    if not use_ood and wild_pool_records:
        rec = wild_pool_records[int(rng.integers(0, len(wild_pool_records)))]
        iq = _augment_wild_iq_symmetry(np.asarray(rec["iq"], dtype=np.complex64), rng)
        proto = str(rec["protocol"]).upper()
        mod_fam = str(rec.get("modulation_family", "UNKNOWN")).upper()
        cap_id = str(rec.get("capture_id", "wild"))
        source_kind = "wild_train"
    else:
        ood_bucket = (idx // 4) % 4 if wild_pool_records else (idx % 4)
        if ood_bucket == 0:
            if (idx // 16) % 2 == 0:
                iq = _make_impulsive_ood_waveform(rng, 16384)
                alien = "IMPULSIVE_OOD"
            else:
                iq = _make_real_square_ood_waveform(rng, 16384)
                alien = "REAL_SQUARE_OOD"
        else:
            alien = str(ALIEN_TRAIN_OOD_WAVEFORMS[idx % len(ALIEN_TRAIN_OOD_WAVEFORMS)])
            r_scale = float(rng.choice([1.0, 1.5]))
            snr = float(rng.choice([8.0, 12.0, 16.0]))
            need = int(math.ceil((16384 + 256) / r_scale)) + 256
            x_base = _generate_disjoint_alien_waveform(alien, need, rng)
            x_res = _resample_complex_bandlimited(x_base, r_scale, 16384)
            iq = _apply_channel_impairments(
                x_res,
                snr_db=snr,
                cfo_cycles=float(rng.uniform(-0.02, 0.02)),
                phi_rad=float(rng.uniform(-math.pi, math.pi)),
                agc_gain=float(10.0 ** rng.uniform(-0.4, 0.4)),
                rng=rng,
            )
        proto = alien
        mod_fam = "ALIEN_OOD"
        cap_id = f"alien_{alien}_{idx:05d}"
        source_kind = "alien_ood"

    if conformal_calibrator is not None:
        x116 = _extract_116d_for_iq(iq)
        dec = conformal_calibrator.predict_capture(x116)
        conf_status = dec.status
        best_fam = dec.best_family
        best_leaf = dec.best_leaf
    else:
        if source_kind == "alien_ood":
            conf_status = "NO_FAMILY_ACCEPTED_OOD"
            best_fam = "UNKNOWN_FAMILY_OOD"
            best_leaf = "UNKNOWN_OOD"
        else:
            conf_status = "FAMILY_OK_LEAF_UNRESOLVED"
            best_fam = map_mod_to_superfamily(mod_fam)
            best_leaf = proto

    payload = {
        "conf_status": conf_status,
        "best_family": best_fam,
        "best_leaf": best_leaf,
        "abstain": False,
    }
    tgt = json.dumps(payload, separators=(",", ":"))
    return NativeEMSample(
        sample_id=f"v40_c4_{source_kind}_{cap_id}_{idx:05d}",
        family="v40_conformal_hier",
        task=f"conformal_{source_kind}",
        iq_page=iq,
        question=q,
        target_response=tgt,
        expected_sem=conf_status,
        expected_ans=best_fam,
        is_abstain=False,
        meta={
            "capture_id": cap_id,
            "true_protocol": proto,
            "true_superfamily": map_mod_to_superfamily(mod_fam),
            "expected_json": payload,
        },
    )


# ---------------------------------------------------------------------------
# 5. Stratified 32-Sample Training Schedule & Held-Out C1-C4 Eval Suites
# ---------------------------------------------------------------------------

def build_v40_native_dataset(
    *,
    split: Literal["train", "val_open64"] = "train",
    n_samples: int = 5120,
    seed: int = 40002,
    wild_train_pool: Sequence[dict[str, Any]] | None = None,
    conformal_calibrator: HierarchicalMondrianConformalCalibrator | None = None,
) -> list[NativeEMSample]:
    """Build stratified `v4.0` GA multi-task dataset (`8 v2.2 + 14 v3.0 + 10 v4.0` per 32-sample cycle).

    Zero leakage invariants:
      - ZERO Gate-2 real hardware SDR pages (`realrf_raw_iq_210p`).
      - ZERO unseen synthetic OOD protocols (`QAM64`, `MSK`, `FHSS_HOP`).
      - ZERO unseen wild OOD protocols (`WILD_UNSEEN_OOD_PROTOCOLS`).
      - ZERO ASCII tables in prompts.
    """
    if split == "val_open64":
        return build_v2_native_dataset(split="val_open64", n_samples=64, seed=seed)

    rng = _rng(V40_NATIVE_DOMAIN, f"train|s{seed}")
    s4_cycle = ("SIGN", "AXIS", "PHASE", "SEL", "SIGN", "AXIS", "PHASE", "SEL", "JUMP")
    cfo_subs = ("TASK_A", "TASK_B_SIGN", "TASK_B_QUAD", "TASK_C")
    ab_kinds = ("uncorr", "power68", "null")

    open_needed = max(16, (n_samples * 2) // 32 + 16)
    open_chunks = (open_needed + 63) // 64
    open_pool: list[NativeEMSample] = []
    for ch in range(open_chunks):
        open_pool.extend(build_v2_native_dataset(split="val_open64", n_samples=64, seed=seed + 6000 + ch))

    wild_by_proto: dict[str, list[dict[str, Any]]] = {}
    seen_wild_protos: list[str] = []
    wild_info_ok_flat: list[dict[str, Any]] = []
    if wild_train_pool:
        for rec in wild_train_pool:
            p_u = str(rec.get("protocol", "")).upper()
            if p_u in WILD_UNSEEN_OOD_PROTOCOLS or p_u in UNSEEN_OOD_PROTOCOLS:
                raise ValueError(f"Leakage detected: {p_u} in wild_train_pool!")
        wild_by_proto = _precompute_wild_pool_metadata(wild_train_pool)
        seen_wild_protos = sorted(wild_by_proto.keys())
        for plist in wild_by_proto.values():
            wild_info_ok_flat.extend(plist)

    # Stratified 32-sample schedule (4 batches of 8, repeating):
    #   8  v2.2 (25.00%): 3 slot4 + 2 cfo_gap + 1 abstain + 2 open_diag
    #   14 v3.0 (43.75%): 3 v30_proto + 5 v30_wild_rf + 2 v30_multi_roi + 2 v30_ood + 2 v30_params
    #   10 v4.0 (31.25%): 3 v40_stream_long + 2 v40_deconf_hw + 3 v40_overlap_cert + 2 v40_conformal_hier
    if seen_wild_protos:
        sched = (
            "slot4", "cfo_gap", "v30_proto", "v30_wild_rf", "v30_multi_roi", "v40_stream_long", "v40_deconf_hw", "v40_overlap_cert",
            "slot4", "abstain", "open_diag", "v30_wild_rf", "v30_ood", "v30_params", "v40_stream_long", "v40_conformal_hier",
            "slot4", "cfo_gap", "v30_proto", "v30_wild_rf", "v30_wild_rf", "v30_multi_roi", "v40_deconf_hw", "v40_overlap_cert",
            "open_diag", "v30_proto", "v30_wild_rf", "v30_ood", "v30_params", "v40_stream_long", "v40_overlap_cert", "v40_conformal_hier",
        )
    else:
        sched = (
            "slot4", "cfo_gap", "v30_proto", "v30_proto", "v30_multi_roi", "v40_stream_long", "v40_deconf_hw", "v40_overlap_cert",
            "slot4", "abstain", "open_diag", "v30_proto", "v30_ood", "v30_params", "v40_stream_long", "v40_conformal_hier",
            "slot4", "cfo_gap", "v30_proto", "v30_ood", "v30_params", "v30_multi_roi", "v40_deconf_hw", "v40_overlap_cert",
            "open_diag", "v30_proto", "v30_proto", "v30_ood", "v30_params", "v40_stream_long", "v40_overlap_cert", "v40_conformal_hier",
        )
    assert len(sched) == 32

    ood_cycle = (
        "ood_full8_alien",
        "ood_full8_id",
        "ood_exclude",
        "ood_include",
        "ood_full8_id",
        "ood_full8_alien",
        "abstain_awgn",
        "abstain_ar1",
        "abstain_null",
    )

    samples: list[NativeEMSample] = []
    s4_i = cfo_i = ab_i = op_i = pr_i = mr_i = oa_i = pm_i = wr_i = 0
    c1_i = c2_i = c3_i = c4_i = 0
    for idx in range(int(n_samples)):
        fam = sched[idx % 32]
        if fam == "slot4":
            samples.append(_make_one_slot4_sample(rng, s4_cycle[s4_i % len(s4_cycle)], s4_i))
            s4_i += 1
        elif fam == "cfo_gap":
            samples.append(_make_one_cfo_gap_sample(rng, cfo_subs[cfo_i % 4], cfo_i))
            cfo_i += 1
        elif fam == "abstain":
            samples.append(_make_one_abstain_sample(rng, ab_kinds[ab_i % 3], ab_i))
            ab_i += 1
        elif fam == "open_diag":
            samples.append(open_pool[op_i % len(open_pool)])
            op_i += 1
        elif fam == "v30_proto":
            samples.append(_make_one_v30_proto_sample(rng, pr_i))
            pr_i += 1
        elif fam == "v30_wild_rf":
            s_wr = _make_one_v30_wild_rf_sample(rng, wr_i, wild_by_proto, seen_wild_protos)
            if s_wr.task == "wild_ood_in" and (wr_i // 5) % 2 == 0 and len(seen_wild_protos) >= 2:
                cand_all = list(seen_wild_protos)
                rng.shuffle(cand_all)
                cand_str = ", ".join(cand_all)
                s_wr.question = (
                    f"Candidate protocols: {cand_str}. "
                    "Classify the real-world RF protocol from raw IQ, or output UNKNOWN_OOD if the signal is structured (INFO_OK) "
                    "yet matches none of the candidates, or ABSTAIN if uninformative noise/null.\n"
                    "Format: PROTOCOL=<candidate|UNKNOWN_OOD|ABSTAIN>|IS_OOD=<true|false>"
                )
                s_wr.meta["candidates"] = cand_all
            samples.append(s_wr)
            wr_i += 1
        elif fam == "v30_multi_roi":
            samples.append(_make_one_v30_multi_roi_sample(rng, mr_i))
            mr_i += 1
        elif fam == "v30_ood":
            samples.append(_make_one_v30_ood_abstain_sample(rng, oa_i, subkind=ood_cycle[oa_i % len(ood_cycle)]))  # type: ignore[arg-type]
            oa_i += 1
        elif fam == "v30_params":
            samples.append(_make_one_v30_params_sample(rng, pm_i))
            pm_i += 1
        elif fam == "v40_stream_long":
            samples.append(_make_one_v40_stream_long_sample(rng, c1_i))
            c1_i += 1
        elif fam == "v40_deconf_hw":
            samples.append(_make_one_v40_deconf_hw_sample(rng, c2_i))
            c2_i += 1
        elif fam == "v40_overlap_cert":
            samples.append(_make_one_v40_overlap_sample(rng, c3_i))
            c3_i += 1
        else:  # v40_conformal_hier
            samples.append(
                _make_one_v40_conformal_sample(
                    rng,
                    c4_i,
                    wild_pool_records=wild_info_ok_flat if wild_info_ok_flat else None,
                    conformal_calibrator=conformal_calibrator,
                )
            )
            c4_i += 1
    return samples


def build_v40_consolidation_dataset(
    n_samples: int = 1920,
    seed: int = 40003,
    *,
    wild_train_pool: Sequence[dict[str, Any]] | None = None,
    conformal_calibrator: HierarchicalMondrianConformalCalibrator | None = None,
) -> list[NativeEMSample]:
    """Build Stage-C targeted consolidation dataset (`6 v2.2 + 14 v3.0 + 12 v4.0` per 32-sample cycle).

    Zero leakage invariants:
      - ZERO Gate-2 real hardware SDR pages (`realrf_raw_iq_210p`).
      - ZERO unseen synthetic OOD protocols (`QAM64`, `MSK`, `FHSS_HOP`).
      - ZERO unseen wild OOD protocols (`WILD_UNSEEN_OOD_PROTOCOLS`).
      - ZERO ASCII tables in prompts.
    """
    rng = _rng(V40_NATIVE_DOMAIN, f"consol|s{seed}")
    s4_cycle = ("SIGN", "AXIS", "PHASE", "SEL", "SIGN", "AXIS", "PHASE", "SEL", "JUMP")
    cfo_subs = ("TASK_A", "TASK_B_SIGN", "TASK_B_QUAD", "TASK_C")
    ab_kinds = ("uncorr", "power68", "null")

    open_needed = max(16, (n_samples * 2) // 32 + 16)
    open_chunks = (open_needed + 63) // 64
    open_pool: list[NativeEMSample] = []
    for ch in range(open_chunks):
        open_pool.extend(build_v2_native_dataset(split="val_open64", n_samples=64, seed=seed + 7000 + ch))

    wild_by_proto: dict[str, list[dict[str, Any]]] = {}
    seen_wild_protos: list[str] = []
    wild_info_ok_flat: list[dict[str, Any]] = []
    if wild_train_pool:
        for rec in wild_train_pool:
            p_u = str(rec.get("protocol", "")).upper()
            if p_u in WILD_UNSEEN_OOD_PROTOCOLS or p_u in UNSEEN_OOD_PROTOCOLS:
                raise ValueError(f"Leakage detected: {p_u} in wild_train_pool!")
        wild_by_proto = _precompute_wild_pool_metadata(wild_train_pool)
        seen_wild_protos = sorted(wild_by_proto.keys())
        for plist in wild_by_proto.values():
            wild_info_ok_flat.extend(plist)

    # Balanced 32-sample Stage-C consolidation schedule:
    #   6  v2.2 (18.75%): 2 slot4 + 2 cfo_gap + 1 abstain + 1 open_diag
    #   14 v3.0 (43.75%): 1 v30_proto + 3 v30_wild_rf + 4 v30_multi_roi + 3 v30_ood + 3 v30_params
    #   12 v4.0 (37.50%): 4 v40_stream_long + 2 v40_deconf_hw + 3 v40_overlap_cert + 3 v40_conformal_hier
    if seen_wild_protos:
        sched = (
            "slot4", "cfo_gap", "v30_proto", "v30_wild_rf", "v30_multi_roi", "v30_ood", "v40_stream_long", "v40_deconf_hw",
            "abstain", "v30_multi_roi", "v30_ood", "v30_params", "v40_stream_long", "v40_conformal_hier", "v40_overlap_cert", "v40_conformal_hier",
            "slot4", "cfo_gap", "v30_wild_rf", "v30_wild_rf", "v30_multi_roi", "v30_ood", "v30_params", "v40_stream_long",
            "open_diag", "v30_multi_roi", "v40_overlap_cert", "v30_params", "v40_stream_long", "v40_deconf_hw", "v40_overlap_cert", "v40_conformal_hier",
        )
    else:
        sched = (
            "slot4", "cfo_gap", "v30_proto", "v30_proto", "v30_multi_roi", "v30_ood", "v40_stream_long", "v40_deconf_hw",
            "abstain", "v30_multi_roi", "v30_ood", "v30_params", "v40_stream_long", "v40_conformal_hier", "v40_overlap_cert", "v40_conformal_hier",
            "slot4", "cfo_gap", "v30_proto", "v30_proto", "v30_multi_roi", "v30_ood", "v30_params", "v40_stream_long",
            "open_diag", "v30_multi_roi", "v40_overlap_cert", "v30_params", "v40_stream_long", "v40_deconf_hw", "v40_overlap_cert", "v40_conformal_hier",
        )
    assert len(sched) == 32

    ood_cycle = (
        "ood_full8_alien",
        "ood_full8_alien",
        "ood_exclude",
        "ood_full8_id",
        "ood_full8_alien",
        "ood_include",
        "abstain_awgn",
        "abstain_ar1",
        "abstain_null",
    )
    c1_scen_cycle: tuple[Literal["late_low", "late_mid", "early_low", "early_mid", "high_cont"], ...] = (
        "late_mid",
        "late_low",
        "high_cont",
        "early_mid",
        "late_mid",
        "early_low",
    )
    c2_scen_cycle: tuple[Literal["quant_cu8", "lti_7tap", "minor_iq_imb", "noncirc_real"], ...] = (
        "minor_iq_imb",
        "quant_cu8",
        "minor_iq_imb",
        "lti_7tap",
        "noncirc_real",
    )
    c3_scen_cycle: tuple[Literal["resolved_chirp_tone", "resolved_bimodal_tf", "unident_gauss_col", "single_source"], ...] = (
        "resolved_chirp_tone",
        "unident_gauss_col",
        "single_source",
        "resolved_bimodal_tf",
        "unident_gauss_col",
        "single_source",
    )

    samples: list[NativeEMSample] = []
    s4_i = cfo_i = ab_i = op_i = pr_i = mr_i = oa_i = pm_i = wr_i = 0
    c1_i = c2_i = c3_i = c4_i = 0
    for idx in range(int(n_samples)):
        fam = sched[idx % 32]
        if fam == "slot4":
            samples.append(_make_one_slot4_sample(rng, s4_cycle[s4_i % len(s4_cycle)], s4_i))
            s4_i += 1
        elif fam == "cfo_gap":
            samples.append(_make_one_cfo_gap_sample(rng, cfo_subs[cfo_i % 4], cfo_i))
            cfo_i += 1
        elif fam == "abstain":
            samples.append(_make_one_abstain_sample(rng, ab_kinds[ab_i % 3], ab_i))
            ab_i += 1
        elif fam == "open_diag":
            samples.append(open_pool[op_i % len(open_pool)])
            op_i += 1
        elif fam == "v30_proto":
            samples.append(_make_one_v30_proto_sample(rng, pr_i))
            pr_i += 1
        elif fam == "v30_wild_rf":
            s_wr = _make_one_v30_wild_rf_sample(rng, wr_i, wild_by_proto, seen_wild_protos)
            if s_wr.task == "wild_ood_in" and (wr_i // 5) % 2 == 0 and len(seen_wild_protos) >= 2:
                cand_all = list(seen_wild_protos)
                rng.shuffle(cand_all)
                cand_str = ", ".join(cand_all)
                s_wr.question = (
                    f"Candidate protocols: {cand_str}. "
                    "Classify the real-world RF protocol from raw IQ, or output UNKNOWN_OOD if the signal is structured (INFO_OK) "
                    "yet matches none of the candidates, or ABSTAIN if uninformative noise/null.\n"
                    "Format: PROTOCOL=<candidate|UNKNOWN_OOD|ABSTAIN>|IS_OOD=<true|false>"
                )
                s_wr.meta["candidates"] = cand_all
            samples.append(s_wr)
            wr_i += 1
        elif fam == "v30_multi_roi":
            samples.append(_make_one_v30_multi_roi_sample(rng, mr_i))
            mr_i += 1
        elif fam == "v30_ood":
            samples.append(_make_one_v30_ood_abstain_sample(rng, oa_i, subkind=ood_cycle[oa_i % len(ood_cycle)]))  # type: ignore[arg-type]
            oa_i += 1
        elif fam == "v30_params":
            samples.append(_make_one_v30_params_sample(rng, pm_i))
            pm_i += 1
        elif fam == "v40_stream_long":
            samples.append(
                _make_one_v40_stream_long_sample(
                    rng,
                    c1_i,
                    scenario=c1_scen_cycle[c1_i % len(c1_scen_cycle)],
                    allow_all_high_cont=True,
                    long_only=True,
                )
            )
            c1_i += 1
        elif fam == "v40_deconf_hw":
            samples.append(
                _make_one_v40_deconf_hw_sample(
                    rng,
                    c2_i,
                    scenario=c2_scen_cycle[c2_i % len(c2_scen_cycle)],
                )
            )
            c2_i += 1
        elif fam == "v40_overlap_cert":
            samples.append(
                _make_one_v40_overlap_sample(
                    rng,
                    c3_i,
                    scenario=c3_scen_cycle[c3_i % len(c3_scen_cycle)],
                )
            )
            c3_i += 1
        else:  # v40_conformal_hier
            samples.append(
                _make_one_v40_conformal_sample(
                    rng,
                    c4_i,
                    wild_pool_records=wild_info_ok_flat if wild_info_ok_flat else None,
                    conformal_calibrator=conformal_calibrator,
                )
            )
            c4_i += 1
    return samples


def build_v40_c1_to_c4_eval_suites(
    *,
    seed: int = 40500,
    wild_bundle: dict[str, Any] | None = None,
    conformal_calibrator: HierarchicalMondrianConformalCalibrator | None = None,
) -> dict[str, list[NativeEMSample]]:
    """Build deterministic held-out Suites C1, C2, C3, C4 matching `SPEC.md` §4.4."""
    rng = _rng(V40_NATIVE_DOMAIN, f"c1_to_c4_eval|s{seed}")

    # Suite C1: 16 long-horizon captures at N = 65,536
    c1_scens: tuple[Literal["late_low", "early_low", "late_mid", "early_mid", "high_cont"], ...] = (
        "late_low", "early_low", "late_mid", "early_mid",
        "late_low", "early_low", "late_mid", "high_cont",
        "late_low", "early_mid", "late_mid", "high_cont",
        "late_low", "early_low", "late_mid", "high_cont",
    )
    c1_suite: list[NativeEMSample] = [
        _make_one_v40_stream_long_sample(
            rng, i, n_samples=65536, protocol=CONTROLLED_PROTOCOLS[i % len(CONTROLLED_PROTOCOLS)], scenario=c1_scens[i]
        )
        for i in range(16)
    ]

    # Suite C2: 16 hardware-deconfounded captures (4 quant_cu8, 4 lti_7tap, 4 minor_iq_imb, 4 noncirc_real)
    c2_scens: tuple[Literal["quant_cu8", "lti_7tap", "minor_iq_imb", "noncirc_real"], ...] = (
        "quant_cu8", "lti_7tap", "minor_iq_imb", "noncirc_real",
    )
    c2_suite: list[NativeEMSample] = [
        _make_one_v40_deconf_hw_sample(rng, i, scenario=c2_scens[i % 4], n_samples=8192)
        for i in range(16)
    ]

    # Suite C3: 16 scenes (8 RESOLVED_2SRC [4 Regime I-A + 4 Regime I-B], 6 OVERLAP_UNIDENTIFIABLE, 2 SINGLE_OR_MISMATCH)
    c3_scens: tuple[Literal["resolved_chirp_tone", "resolved_bimodal_tf", "unident_gauss_col", "single_source"], ...] = (
        "resolved_chirp_tone", "resolved_chirp_tone", "resolved_chirp_tone", "resolved_chirp_tone",
        "resolved_bimodal_tf", "resolved_bimodal_tf", "resolved_bimodal_tf", "resolved_bimodal_tf",
        "unident_gauss_col", "unident_gauss_col", "unident_gauss_col",
        "unident_gauss_col", "unident_gauss_col", "unident_gauss_col",
        "single_source", "single_source",
    )
    c3_suite: list[NativeEMSample] = [
        _make_one_v40_overlap_sample(
            rng,
            i,
            scenario=c3_scens[i],
            fmt_kind=("json" if (i % 4 == 3) else "line"),
            n_samples=8192,
        )
        for i in range(16)
    ]

    # Suite C4: 18 captures (6 calibrated, 8 sparse-leaf/shared-family unseen, 4 OOD)
    q_c4 = (
        "Report the capture-level hierarchical Mondrian conformal calibration status, best super_family, "
        "and best protocol leaf from raw IQ. Return a strict compact JSON object with keys: "
        "conf_status, best_family, best_leaf, abstain."
    )
    c4_suite: list[NativeEMSample] = []

    def _make_c4_entry(
        idx_c: int,
        iq_arr: np.ndarray,
        cap_id: str,
        true_proto: str,
        true_mod: str,
        expected_contract_status: str,
    ) -> NativeEMSample:
        true_sf = map_mod_to_superfamily(true_mod)
        if conformal_calibrator is not None:
            x116 = _extract_116d_for_iq(iq_arr)
            dec = conformal_calibrator.predict_capture(x116)
            slot32_status = dec.status
            best_fam = dec.best_family
            best_leaf = dec.best_leaf
            best_leaf_cal_count = int(dec.best_leaf_cal_count)
            conf_status_target = slot32_status
            expected_contract_out = expected_contract_status
        else:
            slot32_status = expected_contract_status
            best_fam = "UNKNOWN_FAMILY_OOD" if expected_contract_status == "NO_FAMILY_ACCEPTED_OOD" else true_sf
            best_leaf = "UNKNOWN_OOD" if expected_contract_status == "NO_FAMILY_ACCEPTED_OOD" else true_proto
            best_leaf_cal_count = 20 if expected_contract_status == "FAMILY_AND_LEAF_CALIBRATED" else 0
            conf_status_target = expected_contract_status
            expected_contract_out = expected_contract_status
        payload = {
            "conf_status": conf_status_target,
            "best_family": best_fam,
            "best_leaf": best_leaf,
            "abstain": False,
        }
        return NativeEMSample(
            sample_id=f"eval_c4_{cap_id}_{idx_c:02d}",
            family="v40_conformal_hier",
            task="c4_conformal_contract",
            iq_page=np.asarray(iq_arr, dtype=np.complex64),
            question=q_c4,
            target_response=json.dumps(payload, separators=(",", ":")),
            expected_sem=conf_status_target,
            expected_ans=best_fam,
            is_abstain=False,
            meta={
                "capture_id": cap_id,
                "true_protocol": true_proto,
                "true_superfamily": true_sf,
                "expected_contract_status": expected_contract_out,
                "slot32_status": slot32_status,
                "slot32_best_family": best_fam,
                "slot32_best_leaf": best_leaf,
                "slot32_best_leaf_cal_count": best_leaf_cal_count,
                "expected_json": payload,
            },
        )

    if wild_bundle is not None:
        ext_c4 = _get_oracle_extractor()

        def _group_info_ok_sessions_by_proto(records: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
            ok_flags: list[bool] = []
            with torch.no_grad():
                for start in range(0, len(records), 16):
                    chunk = records[start : start + 16]
                    max_l = max(int(np.asarray(r["iq"]).size) for r in chunk)
                    padded = np.zeros((len(chunk), min(16384, max(8192, max_l))), dtype=np.complex64)
                    for idx_c, r in enumerate(chunk):
                        arr = np.asarray(r["iq"], dtype=np.complex64).reshape(-1)[:16384]
                        padded[idx_c, : arr.size] = arr
                    telem = ext_c4.extract(padded, k_max_roi=4)["telemetry"]
                    ok_flags.extend(str(ut.get("info_gate", "")) == "INFO_OK" for ut in telem)

            grouped: dict[str, list[dict[str, Any]]] = {}
            seen_sids: set[str] = set()
            for r, is_ok in zip(records, ok_flags):
                if not is_ok:
                    continue
                sid = str(r.get("session_id") or r["capture_id"])
                if sid in seen_sids:
                    continue
                seen_sids.add(sid)
                grouped.setdefault(str(r["protocol"]).upper(), []).append(r)

            # Fallback only for any protocol with zero INFO_OK sessions
            fb_sids: set[str] = set()
            for r in records:
                p = str(r["protocol"]).upper()
                if grouped.get(p):
                    continue
                sid = str(r.get("session_id") or r["capture_id"])
                if sid in fb_sids:
                    continue
                fb_sids.add(sid)
                grouped.setdefault(p, []).append(r)
            return grouped

        # Group held-out test captures by protocol (INFO_OK first, distinct session_id)
        seen_by_proto = _group_info_ok_sessions_by_proto(wild_bundle["test_seen"])
        unseen_by_proto = _group_info_ok_sessions_by_proto(wild_bundle["test_unseen_ood"])

        # 6 calibrated captures across leaves with m_leaf >= 21 >= 19 in train INFO_OK sessions
        cal_targets = (
            ("SAT_PSK", 0),
            ("LORA_CSS", 0),
            ("ISM_OOK", 0),
            ("CW_HF_WAV", 0),
            ("SAT_PSK", 1),
            ("ISM_FSK", 0),
        )
        for p, pos in cal_targets:
            bucket = seen_by_proto.get(p) or []
            if pos < len(bucket):
                r = bucket[pos]
                c4_suite.append(
                    _make_c4_entry(len(c4_suite), r["iq"], str(r["capture_id"]), p, str(r["modulation_family"]), "FAMILY_AND_LEAF_CALIBRATED")
                )
            elif bucket:
                r = bucket[0]
                c4_suite.append(
                    _make_c4_entry(len(c4_suite), r["iq"], f"{r['capture_id']}_alt{pos}", p, str(r["modulation_family"]), "FAMILY_AND_LEAF_CALIBRATED")
                )
            else:
                iq_fb, _ = _make_synth_protocol_iq(rng, "QPSK", n_samp=16384, snr_db=14.0)
                c4_suite.append(_make_c4_entry(len(c4_suite), iq_fb, f"synth_{p}_{pos}", p, "PSK", "FAMILY_AND_LEAF_CALIBRATED"))

        # 8 sparse-leaf or shared-family unseen captures
        sparse_specs = (
            ("ADSB_OOK", seen_by_proto),
            ("DMR_FSK", seen_by_proto),
            ("NR5G_OFDM", seen_by_proto),
            ("BLE_GFSK", unseen_by_proto),
            ("TETRA_DQPSK", unseen_by_proto),
            ("AIS_GMSK", unseen_by_proto),
            ("FT8_FSK", unseen_by_proto),
            ("UAT_FSK", unseen_by_proto),
        )
        for p, pool_map in sparse_specs:
            bucket = pool_map.get(p) or []
            if bucket:
                r = bucket[0]
                c4_suite.append(
                    _make_c4_entry(len(c4_suite), r["iq"], str(r["capture_id"]), p, str(r["modulation_family"]), "FAMILY_OK_LEAF_UNRESOLVED")
                )
            else:
                fallback_mod = "OFDM" if "OFDM" in p else ("OOK_ADSB" if "OOK" in p else "GFSK")
                fallback_fam = "OFDM" if "OFDM" in p else ("OOK" if "OOK" in p else "FSK")
                iq_fb, _ = _make_synth_protocol_iq(rng, fallback_mod, n_samp=16384, snr_db=12.0)
                c4_suite.append(_make_c4_entry(len(c4_suite), iq_fb, f"synth_sparse_{p}", p, fallback_fam, "FAMILY_OK_LEAF_UNRESOLVED"))

        # 4 non-superfamily / out-of-manifold captures (WIFI_DSSS + FHSS_HOP + impulsive + real_square)
        dsss_b = unseen_by_proto.get("WIFI_DSSS") or []
        if dsss_b:
            r = dsss_b[0]
            c4_suite.append(
                _make_c4_entry(len(c4_suite), r["iq"], str(r["capture_id"]), "WIFI_DSSS", str(r["modulation_family"]), "NO_FAMILY_ACCEPTED_OOD")
            )
        else:
            iq_o, _ = _make_synth_protocol_iq(rng, "FHSS_HOP", n_samp=16384, snr_db=14.0)
            c4_suite.append(_make_c4_entry(len(c4_suite), iq_o, "synth_fhss_ood_0", "FHSS_HOP", "FHSS", "NO_FAMILY_ACCEPTED_OOD"))
        iq_fhss, _ = _make_synth_protocol_iq(rng, "FHSS_HOP", n_samp=16384, snr_db=14.0)
        c4_suite.append(_make_c4_entry(len(c4_suite), iq_fhss, "synth_fhss_ood_1", "FHSS_HOP", "FHSS", "NO_FAMILY_ACCEPTED_OOD"))
        iq_imp = _make_impulsive_ood_waveform(rng, 16384)
        c4_suite.append(_make_c4_entry(len(c4_suite), iq_imp, "oom_impulsive_burst", "IMPULSIVE_OOD", "IMPULSIVE_OOD", "NO_FAMILY_ACCEPTED_OOD"))
        iq_sq = _make_real_square_ood_waveform(rng, 16384)
        c4_suite.append(_make_c4_entry(len(c4_suite), iq_sq, "oom_real_square", "REAL_SQUARE_OOD", "REAL_SQUARE_OOD", "NO_FAMILY_ACCEPTED_OOD"))
    else:
        # Deterministic synthetic fallback when wild_bundle is absent
        for i in range(6):
            iq_s, _ = _make_synth_protocol_iq(rng, ("QPSK", "LORA_CSS")[i % 2], n_samp=16384, snr_db=14.0)
            c4_suite.append(_make_c4_entry(i, iq_s, f"synth_cal_{i}", ("SAT_PSK", "LORA_CSS")[i % 2], ("PSK", "CSS")[i % 2], "FAMILY_AND_LEAF_CALIBRATED"))
        for i in range(8):
            iq_s, _ = _make_synth_protocol_iq(rng, ("GFSK", "OFDM", "OOK_ADSB")[i % 3], n_samp=16384, snr_db=12.0)
            c4_suite.append(_make_c4_entry(6 + i, iq_s, f"synth_sparse_{i}", ("BLE_GFSK", "NBIOT_OFDM", "ADSB_OOK")[i % 3], ("GFSK", "OFDM", "OOK")[i % 3], "FAMILY_OK_LEAF_UNRESOLVED"))
        iq_o0, _ = _make_synth_protocol_iq(rng, "FHSS_HOP", n_samp=16384, snr_db=14.0)
        c4_suite.append(_make_c4_entry(14, iq_o0, "synth_ood_0", "FHSS_HOP", "FHSS", "NO_FAMILY_ACCEPTED_OOD"))
        iq_o1, _ = _make_synth_protocol_iq(rng, "FHSS_HOP", n_samp=16384, snr_db=14.0)
        c4_suite.append(_make_c4_entry(15, iq_o1, "synth_ood_1", "FHSS_HOP", "FHSS", "NO_FAMILY_ACCEPTED_OOD"))
        c4_suite.append(_make_c4_entry(16, _make_impulsive_ood_waveform(rng, 16384), "oom_impulsive_burst", "IMPULSIVE_OOD", "IMPULSIVE_OOD", "NO_FAMILY_ACCEPTED_OOD"))
        c4_suite.append(_make_c4_entry(17, _make_real_square_ood_waveform(rng, 16384), "oom_real_square", "REAL_SQUARE_OOD", "REAL_SQUARE_OOD", "NO_FAMILY_ACCEPTED_OOD"))

    assert len(c1_suite) == 16 and len(c2_suite) == 16 and len(c3_suite) == 16 and len(c4_suite) == 18
    return {
        "v40_c1_streaming_65k": c1_suite,
        "v40_c2_hardware_deconf": c2_suite,
        "v40_c3_overlap_contract": c3_suite,
        "v40_c4_conformal_contract": c4_suite,
    }


def build_v40_eval_suites(
    *,
    seed: int = 40500,
    wild_bundle: dict[str, Any] | None = None,
    conformal_calibrator: HierarchicalMondrianConformalCalibrator | None = None,
) -> dict[str, list[NativeEMSample]]:
    """Build combined `v3.0` (Suites 5A-5D) + `v4.0` (Suites C1-C4) synthetic/hybrid eval suites."""
    out = build_v30_eval_suites(seed=seed)
    out.update(
        build_v40_c1_to_c4_eval_suites(
            seed=seed,
            wild_bundle=wild_bundle,
            conformal_calibrator=conformal_calibrator,
        )
    )
    return out


__all__ = [
    "V40_NATIVE_DOMAIN",
    "build_v40_c1_to_c4_eval_suites",
    "build_v40_consolidation_dataset",
    "build_v40_eval_suites",
    "build_v40_native_dataset",
    "build_wild_rf_eval_suites",
]
