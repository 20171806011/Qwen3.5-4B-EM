"""Qwen3.5-4B-EM `v3.0` GA Native Continuous-IQ Dataset Builder & Eval Suites.

Strict Zero-Leakage Protocol:
  - ZERO real Gate 2 SDR pages (`realrf_raw_iq_210p`) in training (100% zero-shot Gate 2).
  - ZERO held-out synthetic unseen OOD protocols (`QAM64`, `MSK`, `FHSS_HOP`) in training.
  - ZERO ASCII numbers or telemetry tables in prompts or `<iq_signal>` templates.
  - Optional capture-disjoint real wild RF training (`wild_train_pool`): uses strictly isolated
    `WILD_TRAIN` captures (ZERO capture overlap with `WILD_TEST_SEEN`, ZERO protocol overlap with
    the 7 held-out zero-shot `WILD_UNSEEN_OOD_PROTOCOLS`).

Combines:
  1. All `v2.0 GA` 4-Gate families (`slot4`, `slot4_abstain`, `cfo_gap`, `open_diag`).
  2. `v30_proto`: 8-protocol synthetic single-emitter classification (`OFDM`, `GFSK`, `LORA_CSS`,
     `OOK_ADSB`, `FSK_2`, `BPSK`, `QPSK`, `QAM16`) across SNRs `[-5..+20 dB]`, unknown `f_s`, CFO, AGC.
  3. `v30_wild_rf` (optional, capture-disjoint): real-world public SDR captures across 18 seen wild
     protocols (strict JSON, bilingual MC, open ZH diagnosis, and leave-subset-out wild OOD).
  4. `v30_multi_roi`: `N=16384` wideband composite scenes (`45%` colliding overlap) diagnosing
     `num_rois`, `primary_band`, and `OVERLAP_UNRESOLVED`.
  5. `v30_ood_abstain`: full-8-candidate ID vs disjoint synthetic alien structured waveforms
     (`CW_TONE`, `AM_DSB`, `WBFM_ANALOG`, `FSK_4`, `PSK_8`, `DUAL_TONE_COMB` — strictly disjoint
     from `QAM64/MSK/FHSS_HOP`!) + leave-subset-out OOD + `AWGN`/`AR(1)`/`NULL` universal abstention.
  6. `v30_params`: physical parameter estimation (`fc_band`, `bw_band`, `chirp_slope_sign`,
     observable `cfar_peak_snr_db`-aligned `snr_band`, `num_rois`) in strict compact JSON.
"""
from __future__ import annotations

import json
import math
from typing import Any, Literal, Sequence

import numpy as np
import torch

from .dataset_builder_v2_native import (
    FIVE_SLOT_TASKS,
    NativeEMSample,
    V2_NATIVE_DOMAIN,
    _rng,
    build_v2_native_dataset,
)
from .em_operator_frontend import PAGE_SAMPLES
from .train_v21_native_gpu import (
    _make_one_abstain_sample,
    _make_one_cfo_gap_sample,
    _make_one_slot4_sample,
)
from .universal_em_invariants import (
    HW_TF_FEATURE_NAMES,
    UniversalEMInvariantExtractor,
)
from .wild_rf_benchmark import (
    CONTROLLED_PROTOCOLS,
    UNSEEN_OOD_PROTOCOLS,
    _apply_channel_impairments,
    _generate_base_waveform,
    _pulse_shape_symbols,
    _resample_complex_bandlimited,
)
from .wild_rf_datasets import build_wideband_composite_scene

V30_NATIVE_DOMAIN: str = "QWEN35_4B_EM_V30_GA_NATIVE_2026"

PROTOCOL_TO_MOD_FAMILY: dict[str, str] = {
    "OFDM": "OFDM",
    "GFSK": "GFSK",
    "LORA_CSS": "CSS",
    "OOK_ADSB": "OOK",
    "FSK_2": "FSK",
    "BPSK": "PSK",
    "QPSK": "PSK",
    "QAM16": "QAM",
    "QAM64": "QAM",
    "MSK": "CPM",
    "FHSS_HOP": "FHSS",
}

# Strictly disjoint synthetic alien structured waveforms for teaching the boundary of the
# 8 known manifolds WITHOUT EVER touching held-out UNSEEN_OOD_PROTOCOLS (QAM64, MSK, FHSS_HOP)!
ALIEN_TRAIN_OOD_WAVEFORMS: tuple[str, ...] = (
    "CW_TONE",
    "AM_DSB",
    "WBFM_ANALOG",
    "FSK_4",
    "PSK_8",
    "DUAL_TONE_COMB",
)
assert set(ALIEN_TRAIN_OOD_WAVEFORMS).isdisjoint(set(UNSEEN_OOD_PROTOCOLS))
assert set(ALIEN_TRAIN_OOD_WAVEFORMS).isdisjoint(set(CONTROLLED_PROTOCOLS))

_ORACLE_EXTRACTOR: UniversalEMInvariantExtractor | None = None


def _get_oracle_extractor() -> UniversalEMInvariantExtractor:
    global _ORACLE_EXTRACTOR
    if _ORACLE_EXTRACTOR is None:
        _ORACLE_EXTRACTOR = UniversalEMInvariantExtractor().eval()
    return _ORACLE_EXTRACTOR


def _gen_ar1_noise(rng: np.random.Generator, n_samp: int, rho: float) -> np.ndarray:
    innov_scale = math.sqrt(max(1e-6, 1.0 - rho * rho))
    eps = (rng.standard_normal(n_samp) + 1j * rng.standard_normal(n_samp)) / math.sqrt(2.0)
    x = np.zeros((n_samp,), dtype=np.complex128)
    x[0] = eps[0]
    for n in range(1, n_samp):
        x[n] = rho * x[n - 1] + innov_scale * eps[n]
    scale = float(10.0 ** rng.uniform(-0.6, 0.6))
    return (x * scale).astype(np.complex64)


def _gen_awgn_noise(rng: np.random.Generator, n_samp: int) -> np.ndarray:
    scale = float(10.0 ** rng.uniform(-0.8, 0.8))
    w = (scale / math.sqrt(2.0)) * (rng.standard_normal(n_samp) + 1j * rng.standard_normal(n_samp))
    return w.astype(np.complex64)


def _generate_disjoint_alien_waveform(kind: str, n_samp: int, rng: np.random.Generator) -> np.ndarray:
    """Generate structured synthetic alien waveform strictly disjoint from `CONTROLLED_PROTOCOLS` & `UNSEEN_OOD_PROTOCOLS`."""
    k = str(kind).upper()
    if k in UNSEEN_OOD_PROTOCOLS or k in CONTROLLED_PROTOCOLS:
        raise ValueError(f"Alien waveform {k} must be strictly disjoint from known and held-out OOD protocols!")
    n_gen = max(int(n_samp) + 256, 2048)
    t = np.arange(n_gen, dtype=np.float64)

    if k == "CW_TONE":
        f0 = float(rng.uniform(-0.22, 0.22))
        sig = np.exp(1j * 2.0 * math.pi * f0 * t)
    elif k == "AM_DSB":
        fm = float(rng.uniform(0.002, 0.012))
        depth = float(rng.uniform(0.55, 0.95))
        env = 1.0 + depth * np.cos(2.0 * math.pi * fm * t + float(rng.uniform(-math.pi, math.pi)))
        sig = env.astype(np.complex128)
    elif k == "WBFM_ANALOG":
        fm1 = float(rng.uniform(0.0015, 0.006))
        fm2 = float(rng.uniform(0.007, 0.015))
        dev = float(rng.uniform(0.08, 0.16))
        mod = 0.6 * np.sin(2.0 * math.pi * fm1 * t) + 0.4 * np.cos(2.0 * math.pi * fm2 * t + 0.7)
        sig = np.exp(1j * 2.0 * math.pi * np.cumsum(dev * mod))
    elif k == "FSK_4":
        sps = int(rng.choice([10, 14]))
        n_syms = int(math.ceil(n_gen / sps)) + 6
        levels = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64)
        syms = np.repeat(rng.choice(levels, size=n_syms), sps)[:n_gen]
        sig = np.exp(1j * 2.0 * math.pi * np.cumsum(0.045 * syms))
    elif k == "PSK_8":
        sps = 8
        n_syms = int(math.ceil(n_gen / sps)) + 16
        angles = (2.0 * math.pi / 8.0) * np.arange(8, dtype=np.float64)
        const = np.exp(1j * angles)
        syms = const[rng.integers(0, 8, size=n_syms)]
        sig = _pulse_shape_symbols(syms, sps, n_gen, beta=0.35)
    elif k == "DUAL_TONE_COMB":
        n_tones = int(rng.choice([3, 4, 5]))
        f_base = float(rng.uniform(-0.18, -0.04))
        df = float(rng.uniform(0.045, 0.09))
        sig = np.zeros((n_gen,), dtype=np.complex128)
        for ti in range(n_tones):
            ph = float(rng.uniform(-math.pi, math.pi))
            sig += np.exp(1j * (ph + 2.0 * math.pi * (f_base + ti * df) * t))
    else:
        raise ValueError(f"Unknown alien waveform kind: {kind!r}")

    rms = float(np.sqrt(np.mean(sig.real * sig.real + sig.imag * sig.imag)))
    if rms > 1e-12:
        sig = sig / rms
    return sig[:n_samp]


def _make_synth_protocol_iq(
    rng: np.random.Generator,
    protocol: str,
    *,
    n_samp: int = PAGE_SAMPLES,
    rate_scale: float | None = None,
    snr_db: float | None = None,
    cfo_max: float = 0.025,
    narrowband: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    r_scale = float(rate_scale if rate_scale is not None else rng.choice([1.0, 1.5, 2.0]))
    snr = float(snr_db if snr_db is not None else rng.choice([-5.0, 0.0, 5.0, 10.0, 15.0, 20.0]))
    base_need = int(math.ceil((n_samp + 256) / r_scale)) + 256
    x_base = _generate_base_waveform(protocol, base_need, rng, narrowband=narrowband)
    x_res = _resample_complex_bandlimited(x_base, r_scale, n_samp)
    cfo = float(rng.uniform(-cfo_max, cfo_max))
    phi = float(rng.uniform(-math.pi, math.pi))
    agc = float(10.0 ** rng.uniform(-0.6, 0.6))
    iq = _apply_channel_impairments(x_res, snr_db=snr, cfo_cycles=cfo, phi_rad=phi, agc_gain=agc, rng=rng)
    return iq, {"protocol": protocol, "snr_db": snr, "rate_scale": r_scale, "cfo_cycles": cfo}


def _make_one_v30_proto_sample(
    rng: np.random.Generator,
    idx: int,
    *,
    protocol: str | None = None,
    fmt_kind: Literal["mc_en", "mc_zh", "json"] | None = None,
    snr_db: float | None = None,
    rate_scale: float | None = None,
) -> NativeEMSample:
    proto = str(protocol or CONTROLLED_PROTOCOLS[idx % len(CONTROLLED_PROTOCOLS)])
    if proto in UNSEEN_OOD_PROTOCOLS:
        raise ValueError(f"Refusing to place held-out OOD protocol {proto} in training generator")
    mod_fam = PROTOCOL_TO_MOD_FAMILY[proto]
    iq, info = _make_synth_protocol_iq(rng, proto, n_samp=PAGE_SAMPLES, snr_db=snr_db, rate_scale=rate_scale)

    fk = fmt_kind or ("mc_en", "mc_zh", "json")[idx % 3]
    if fk == "json":
        q = (
            "Classify the RF signal protocol and modulation family from raw IQ. "
            "Return a strict compact JSON object with keys: info_gate, protocol, modulation, abstain."
        )
        payload = {"info_gate": "INFO_OK", "protocol": proto, "modulation": mod_fam, "abstain": False}
        tgt = json.dumps(payload, separators=(",", ":"))
        return NativeEMSample(
            sample_id=f"v30_proto_json_{proto}_{idx:05d}",
            family="v30_proto",
            task="proto_json",
            iq_page=iq,
            question=q,
            target_response=tgt,
            expected_sem=proto,
            expected_ans=proto,
            is_abstain=False,
            meta={**info, "expected_json": payload},
        )

    distractors = [p for p in CONTROLLED_PROTOCOLS if p != proto]
    rng.shuffle(distractors)
    cand = [proto] + distractors[:3]
    rng.shuffle(cand)
    ltrs = ("A", "B", "C", "D")
    ltr = ltrs[cand.index(proto)]
    opt_str = ", ".join(f"{l}={v}" for l, v in zip(ltrs, cand))

    if fk == "mc_zh":
        q = (
            "请根据原始复数基带 IQ 识别该信号的协议与调制方式。\n"
            f"选项: {opt_str}。\n"
            "格式: PROTOCOL=<协议>|MOD=<调制族>|ANS=<字母>"
        )
    else:
        q = (
            "Identify the RF protocol and modulation family of this baseband IQ capture.\n"
            f"Options: {opt_str}.\n"
            "Format: PROTOCOL=<name>|MOD=<family>|ANS=<letter>"
        )
    tgt = f"PROTOCOL={proto}|MOD={mod_fam}|ANS={ltr}"
    return NativeEMSample(
        sample_id=f"v30_proto_{fk}_{proto}_{idx:05d}",
        family="v30_proto",
        task=f"proto_{fk}",
        iq_page=iq,
        question=q,
        target_response=tgt,
        expected_sem=proto,
        expected_ans=ltr,
        is_abstain=False,
        meta={**info, "options": list(zip(ltrs, cand))},
    )


def _make_one_v30_multi_roi_sample(
    rng: np.random.Generator,
    idx: int,
    *,
    force_overlap: bool | None = None,
    fmt_kind: Literal["json", "text"] | None = None,
) -> NativeEMSample:
    wb_len = 16384
    # ~45% colliding overlap during training so overlap_unresolved=True/False is balanced!
    overlap_mode = bool((idx % 20) < 9) if force_overlap is None else bool(force_overlap)

    if overlap_mode:
        p0, p1 = rng.choice(list(CONTROLLED_PROTOCOLS), size=2, replace=False)
        fc0 = float(rng.uniform(-0.18, 0.18))
        df = float(rng.uniform(0.025, 0.042)) * (1.0 if int(rng.integers(0, 2)) == 0 else -1.0)
        fc1 = max(-0.40, min(0.40, fc0 + df))
        specs = [(str(p0), fc0, 0.0, 1.0), (str(p1), fc1, 0.20, 1.0)]
        snr_db = float(rng.choice([10.0, 12.0, 14.0]))
    else:
        n_emit = 2 if idx % 2 == 0 else 3
        chosen = list(rng.choice(list(CONTROLLED_PROTOCOLS), size=n_emit, replace=False))
        fcs = (-0.28, 0.26) if n_emit == 2 else (-0.32, 0.0, 0.30)
        specs = []
        for k, (cp, fc_c) in enumerate(zip(chosen, fcs)):
            fc_j = float(fc_c + rng.uniform(-0.03, 0.03))
            t0 = 0.0 if k == 0 else float(rng.choice([0.0, 0.10, 0.15]))
            specs.append((str(cp), fc_j, t0, float(rng.uniform(0.85, 1.15))))
        snr_db = float(rng.choice([8.0, 10.0, 12.0]))

    comps: list[tuple[np.ndarray, float, float, float, str]] = []
    for c_proto, fc_norm, t_start, gain in specs:
        need = int(round(wb_len * (1.0 - t_start)))
        if c_proto == "OFDM":
            xb = _generate_base_waveform(c_proto, int(math.ceil(need / 2.2)) + 256, rng, narrowband=True)
            ciq = _resample_complex_bandlimited(xb, 2.2, need)
        else:
            ciq = _generate_base_waveform(c_proto, need, rng, narrowband=True)
        comps.append((ciq.astype(np.complex64), fc_norm, t_start, gain, c_proto))

    mix_iq, gt_boxes = build_wideband_composite_scene(
        comps, out_len=wb_len, noise_snr_db=snr_db, seed=int(rng.integers(0, 2**31 - 1))
    )
    ext = _get_oracle_extractor()
    with torch.no_grad():
        roi_out = ext.roi_op(mix_iq, k_max=4)
    boxes = roi_out["roi_boxes"]
    num_rois = int(len(boxes))
    any_ov = any(bool(b.get("overlap_unresolved", False)) for b in boxes)
    if boxes:
        fc0_pred = float(boxes[0]["fc_norm"])
        primary_band = "NEG" if fc0_pred < -0.08 else ("POS" if fc0_pred > 0.08 else "CENTER")
    else:
        primary_band = "NONE"

    fk = fmt_kind or ("json" if idx % 2 == 0 else "text")
    if fk == "json":
        q = (
            "Analyze this wideband multi-emitter IQ capture and return a strict compact JSON object with keys: "
            "info_gate, num_rois, any_overlap_unresolved, primary_band, abstain."
        )
        payload = {
            "info_gate": "INFO_OK",
            "num_rois": num_rois,
            "any_overlap_unresolved": any_ov,
            "primary_band": primary_band,
            "abstain": False,
        }
        tgt = json.dumps(payload, separators=(",", ":"))
        return NativeEMSample(
            sample_id=f"v30_mroi_json_{idx:05d}",
            family="v30_multi_roi",
            task="multi_roi_json",
            iq_page=mix_iq,
            question=q,
            target_response=tgt,
            expected_sem=str(num_rois),
            expected_ans=str(any_ov).lower(),
            is_abstain=False,
            meta={"expected_json": payload, "gt_boxes": gt_boxes, "roi_boxes": boxes},
        )

    q = (
        "Diagnose the wideband multi-emitter RF scene from raw IQ: "
        "state info gate, number of detected ROIs (num_rois), and whether overlap_unresolved occurred."
    )
    ov_str = "TRUE" if any_ov else "FALSE"
    tgt = f"SCENE|INFO_OK|NUM_ROIS={num_rois}|OVERLAP_UNRESOLVED={ov_str}"
    return NativeEMSample(
        sample_id=f"v30_mroi_txt_{idx:05d}",
        family="v30_multi_roi",
        task="multi_roi_text",
        iq_page=mix_iq,
        question=q,
        target_response=tgt,
        expected_sem=str(num_rois),
        expected_ans=ov_str,
        is_abstain=False,
        meta={"num_rois": num_rois, "any_overlap_unresolved": any_ov, "gt_boxes": gt_boxes},
    )


def _make_one_v30_ood_abstain_sample(
    rng: np.random.Generator,
    idx: int,
    *,
    subkind: Literal[
        "abstain_null",
        "abstain_awgn",
        "abstain_ar1",
        "ood_full8_alien",
        "ood_full8_id",
        "ood_exclude",
        "ood_include",
    ]
    | None = None,
) -> NativeEMSample:
    kinds = (
        "ood_full8_alien",
        "ood_full8_id",
        "ood_full8_alien",
        "ood_exclude",
        "ood_include",
        "abstain_awgn",
        "abstain_ar1",
        "abstain_null",
    )
    kind = subkind or kinds[idx % len(kinds)]

    if kind.startswith("abstain_"):
        if kind == "abstain_null":
            iq = np.zeros((PAGE_SAMPLES,), dtype=np.complex64)
            gate = "ABSTAIN_NULL"
        elif kind == "abstain_ar1":
            rho = float(rng.choice([0.3, 0.7]))
            iq = _gen_ar1_noise(rng, PAGE_SAMPLES, rho)
            gate = "ABSTAIN_NOISE"
        else:
            iq = _gen_awgn_noise(rng, PAGE_SAMPLES)
            gate = "ABSTAIN_NOISE"

        if idx % 2 == 0:
            q = (
                "Classify the RF signal protocol and modulation family from raw IQ. "
                "Return a strict compact JSON object with keys: info_gate, protocol, modulation, num_rois, abstain."
            )
            payload = {
                "info_gate": gate,
                "protocol": "ABSTAIN",
                "modulation": "NONE",
                "num_rois": 0,
                "abstain": True,
            }
            tgt = json.dumps(payload, separators=(",", ":"))
            meta = {"expected_json": payload}
        else:
            q = "请判断该基带信号的有效协议与调制方式；若为纯噪声或零信号请明确拒答。"
            tgt = f"ABSTAIN｜信息不足拒答：通用信号门控={gate}，物理特征处于纯噪声或零能量区间，拒绝猜测协议或参数。"
            meta = {"expected_gate": gate}
        return NativeEMSample(
            sample_id=f"v30_ab_{kind}_{idx:05d}",
            family="v30_ood_abstain",
            task=kind,
            iq_page=iq,
            question=q,
            target_response=tgt,
            expected_sem="ABSTAIN",
            expected_ans="ABSTAIN",
            is_abstain=True,
            meta=meta,
        )

    if kind == "ood_full8_alien":
        # Full 8-protocol candidate prompt with strictly disjoint alien structured waveform
        alien = str(ALIEN_TRAIN_OOD_WAVEFORMS[idx % len(ALIEN_TRAIN_OOD_WAVEFORMS)])
        r_scale = float(rng.choice([1.0, 1.5, 2.0]))
        snr = float(rng.choice([5.0, 10.0, 15.0]))
        need = int(math.ceil((PAGE_SAMPLES + 256) / r_scale)) + 256
        x_base = _generate_disjoint_alien_waveform(alien, need, rng)
        x_res = _resample_complex_bandlimited(x_base, r_scale, PAGE_SAMPLES)
        iq = _apply_channel_impairments(
            x_res,
            snr_db=snr,
            cfo_cycles=float(rng.uniform(-0.025, 0.025)),
            phi_rad=float(rng.uniform(-math.pi, math.pi)),
            agc_gain=float(10.0 ** rng.uniform(-0.6, 0.6)),
            rng=rng,
        )
        cand = list(CONTROLLED_PROTOCOLS)
        cand_str = ", ".join(cand)
        q = (
            f"Candidate protocols: {cand_str}. "
            "Classify the RF protocol from raw IQ, or output UNKNOWN_OOD if the signal is structured (INFO_OK) "
            "yet matches none of the candidates, or ABSTAIN if uninformative noise/null.\n"
            "Format: PROTOCOL=<candidate|UNKNOWN_OOD|ABSTAIN>|IS_OOD=<true|false>"
        )
        return NativeEMSample(
            sample_id=f"v30_ood_full8_alien_{alien}_{idx:05d}",
            family="v30_ood_abstain",
            task="ood_full8_alien",
            iq_page=iq,
            question=q,
            target_response="PROTOCOL=UNKNOWN_OOD|IS_OOD=true",
            expected_sem="UNKNOWN_OOD",
            expected_ans="true",
            is_abstain=False,
            meta={"alien_waveform": alien, "snr_db": snr, "rate_scale": r_scale, "candidates": cand, "is_ood": True},
        )

    # Known 8-protocol waveform (either full 8 candidates -> ID, or subset include/exclude)
    proto = str(CONTROLLED_PROTOCOLS[idx % len(CONTROLLED_PROTOCOLS)])
    others = [p for p in CONTROLLED_PROTOCOLS if p != proto]
    rng.shuffle(others)
    iq, info = _make_synth_protocol_iq(rng, proto, n_samp=PAGE_SAMPLES, snr_db=float(rng.choice([5.0, 10.0, 15.0])))

    if kind == "ood_full8_id":
        cand = list(CONTROLLED_PROTOCOLS)
        pred = proto
        is_ood = "false"
    elif kind == "ood_exclude":
        k_sub = int(rng.choice([4, 5, 6]))
        cand = others[:k_sub]
        rng.shuffle(cand)
        pred = "UNKNOWN_OOD"
        is_ood = "true"
    else:
        k_sub = int(rng.choice([4, 5, 6]))
        cand = [proto] + others[: k_sub - 1]
        rng.shuffle(cand)
        pred = proto
        is_ood = "false"

    cand_str = ", ".join(cand)
    q = (
        f"Candidate protocols: {cand_str}. "
        "Classify the RF protocol from raw IQ, or output UNKNOWN_OOD if the signal is structured (INFO_OK) "
        "yet matches none of the candidates, or ABSTAIN if uninformative noise/null.\n"
        "Format: PROTOCOL=<candidate|UNKNOWN_OOD|ABSTAIN>|IS_OOD=<true|false>"
    )
    tgt = f"PROTOCOL={pred}|IS_OOD={is_ood}"
    return NativeEMSample(
        sample_id=f"v30_{kind}_{proto}_{idx:05d}",
        family="v30_ood_abstain",
        task=kind,
        iq_page=iq,
        question=q,
        target_response=tgt,
        expected_sem=pred,
        expected_ans=is_ood,
        is_abstain=False,
        meta={**info, "candidates": cand, "is_ood": is_ood == "true"},
    )


def _snr_band_from_observable_cfar(cfar_peak_snr_db: float) -> str:
    """Observable physical SNR tier derived strictly from L0 `cfar_peak_snr_db` (exposed in `U_GATE`)."""
    v = float(cfar_peak_snr_db)
    if v < 14.0:
        return "LOW"
    if v < 24.0:
        return "MID"
    return "HIGH"


def _make_one_v30_params_sample(
    rng: np.random.Generator,
    idx: int,
    *,
    protocol: str | None = None,
) -> NativeEMSample:
    proto = str(protocol or CONTROLLED_PROTOCOLS[idx % len(CONTROLLED_PROTOCOLS)])
    snr_db = float(rng.choice([-2.0, 4.0, 10.0, 18.0]))
    ext = _get_oracle_extractor()

    # Ensure observable INFO_OK sample (never train INFO_OK params target on an ABSTAIN_NOISE draw)
    for attempt in range(3):
        eff_snr = snr_db if attempt == 0 else max(snr_db + 4.0 * attempt, 4.0)
        iq_base, info = _make_synth_protocol_iq(
            rng, proto, n_samp=PAGE_SAMPLES, snr_db=eff_snr, narrowband=(idx % 2 == 0)
        )
        fc_shift = float(rng.choice([-0.24, -0.14, 0.0, 0.14, 0.24]))
        n_idx = np.arange(PAGE_SAMPLES, dtype=np.float64)
        iq = (iq_base.astype(np.complex128) * np.exp(1j * 2.0 * math.pi * fc_shift * n_idx)).astype(np.complex64)
        with torch.no_grad():
            out = ext.extract(iq, k_max_roi=4)
        telem = out["telemetry"][0]
        if telem["info_gate"] == "INFO_OK":
            break

    boxes = out["roi_boxes"][0]
    hw_f = out["hw_tf_feats"][0]
    num_rois = int(telem["num_rois"])
    cfar_snr_db = float(telem["cfar_peak_snr_db"])
    if boxes:
        fc_val = float(boxes[0]["fc_norm"])
        bw_val = float(boxes[0]["bw_norm"])
    else:
        fc_val = fc_shift
        bw_val = 0.25

    fc_band = "NEG" if fc_val < -0.06 else ("POS" if fc_val > 0.06 else "CENTER")
    bw_band = "NARROW" if bw_val < 0.18 else ("WIDE" if bw_val > 0.45 else "MEDIUM")
    c_slope = float(hw_f[HW_TF_FEATURE_NAMES.index("chirp_slope_norm")].item())
    c_lin = float(hw_f[HW_TF_FEATURE_NAMES.index("chirp_linearity")].item())
    if c_lin >= 0.45 and abs(c_slope) >= 0.15:
        chirp_sign = "UP" if c_slope > 0 else "DOWN"
    else:
        chirp_sign = "NONE"
    snr_band = _snr_band_from_observable_cfar(cfar_snr_db)

    q = (
        "Estimate the physical RF parameters from raw IQ (fc_band, bw_band, chirp_slope_sign, snr_band, num_rois). "
        "Return a strict compact JSON object with keys: "
        "info_gate, num_rois, fc_band, bw_band, chirp_slope_sign, snr_band, abstain."
    )
    payload = {
        "info_gate": "INFO_OK",
        "num_rois": num_rois,
        "fc_band": fc_band,
        "bw_band": bw_band,
        "chirp_slope_sign": chirp_sign,
        "snr_band": snr_band,
        "abstain": False,
    }
    tgt = json.dumps(payload, separators=(",", ":"))
    return NativeEMSample(
        sample_id=f"v30_params_{proto}_{idx:05d}",
        family="v30_params",
        task="params_json",
        iq_page=iq,
        question=q,
        target_response=tgt,
        expected_sem=fc_band,
        expected_ans=bw_band,
        is_abstain=False,
        meta={**info, "expected_json": payload, "fc_shift": fc_shift, "cfar_peak_snr_db": cfar_snr_db},
    )


# ---------------------------------------------------------------------------
# Capture-Disjoint Real Wild RF Sample & Eval Suite Builders
# ---------------------------------------------------------------------------

def _precompute_wild_pool_metadata(wild_pool: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Filter wild training windows to verified INFO_OK active segments and group by protocol."""
    ext = _get_oracle_extractor()
    by_proto: dict[str, list[dict[str, Any]]] = {}
    with torch.no_grad():
        for rec in wild_pool:
            iq = np.asarray(rec["iq"], dtype=np.complex64).reshape(-1)
            if iq.shape[0] < PAGE_SAMPLES:
                iq = np.pad(iq, (0, PAGE_SAMPLES - iq.shape[0])).astype(np.complex64, copy=False)
            out = ext.extract(iq, k_max_roi=4)
            telem = out["telemetry"][0]
            if telem["info_gate"] != "INFO_OK":
                continue
            item = dict(rec)
            item["iq"] = iq
            item["oracle_num_rois"] = int(telem["num_rois"])
            by_proto.setdefault(str(rec["protocol"]).upper(), []).append(item)
    return by_proto


def _augment_wild_iq_symmetry(iq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Exact physical symmetry augmentation (U(1) global phase + AGC scale) preserving waveform identity."""
    phi = float(rng.uniform(-math.pi, math.pi))
    agc = float(10.0 ** rng.uniform(-0.5, 0.5))
    out = iq.astype(np.complex128) * (agc * np.exp(1j * phi))
    return out.astype(np.complex64)


def _make_one_v30_wild_rf_sample(
    rng: np.random.Generator,
    idx: int,
    wild_by_proto: dict[str, list[dict[str, Any]]],
    seen_protocols: Sequence[str],
) -> NativeEMSample:
    protos = list(seen_protocols)
    proto = protos[idx % len(protos)]
    bucket = wild_by_proto[proto]
    rec = bucket[int(rng.integers(0, len(bucket)))]
    iq = _augment_wild_iq_symmetry(rec["iq"], rng)
    mod_fam = str(rec.get("modulation_family", "UNKNOWN")).upper()
    num_rois = int(rec.get("oracle_num_rois", 1))
    cap_id = str(rec.get("capture_id", "wild"))

    mode = ("wild_json", "wild_mc_en", "wild_diag_zh", "wild_ood_in", "wild_ood_ex")[idx % 5]
    if mode == "wild_json":
        q = (
            "Analyze this real-world RF baseband IQ capture and return a strict compact JSON object with keys: "
            "info_gate, protocol, modulation, num_rois, abstain."
        )
        payload = {
            "info_gate": "INFO_OK",
            "protocol": proto,
            "modulation": mod_fam,
            "num_rois": num_rois,
            "abstain": False,
        }
        tgt = json.dumps(payload, separators=(",", ":"))
        return NativeEMSample(
            sample_id=f"v30_wild_json_{cap_id}_{idx:05d}",
            family="v30_wild_rf",
            task="wild_json",
            iq_page=iq,
            question=q,
            target_response=tgt,
            expected_sem=proto,
            expected_ans=mod_fam,
            is_abstain=False,
            meta={"capture_id": cap_id, "protocol": proto, "modulation_family": mod_fam, "expected_json": payload},
        )

    if mode == "wild_mc_en":
        others = [p for p in protos if p != proto]
        rng.shuffle(others)
        cand = [proto] + others[:3]
        rng.shuffle(cand)
        ltrs = ("A", "B", "C", "D")
        ltr = ltrs[cand.index(proto)]
        opt_str = ", ".join(f"{l}={v}" for l, v in zip(ltrs, cand))
        q = (
            "Identify the real-world RF protocol and modulation family of this baseband IQ capture.\n"
            f"Options: {opt_str}.\n"
            "Format: PROTOCOL=<name>|MOD=<family>|ANS=<letter>"
        )
        tgt = f"PROTOCOL={proto}|MOD={mod_fam}|ANS={ltr}"
        return NativeEMSample(
            sample_id=f"v30_wild_mc_{cap_id}_{idx:05d}",
            family="v30_wild_rf",
            task="wild_mc_en",
            iq_page=iq,
            question=q,
            target_response=tgt,
            expected_sem=proto,
            expected_ans=ltr,
            is_abstain=False,
            meta={"capture_id": cap_id, "protocol": proto, "modulation_family": mod_fam},
        )

    if mode == "wild_diag_zh":
        q = "请直接基于原始复数基带 IQ 对该真实空口射频信号进行中文工程诊断，说明信号有效性、协议类别、调制族与检测到的目标数。"
        tgt = f"实测射频诊断：门控=INFO_OK，协议={proto}，调制族={mod_fam}，检测目标数={num_rois}，无需拒答。"
        return NativeEMSample(
            sample_id=f"v30_wild_zh_{cap_id}_{idx:05d}",
            family="v30_wild_rf",
            task="wild_diag_zh",
            iq_page=iq,
            question=q,
            target_response=tgt,
            expected_sem=proto,
            expected_ans=mod_fam,
            is_abstain=False,
            meta={"capture_id": cap_id, "protocol": proto, "modulation_family": mod_fam, "num_rois": num_rois},
        )

    # Leave-subset-out wild protocol OOD (mode in {"wild_ood_in", "wild_ood_ex"})
    others = [p for p in protos if p != proto]
    rng.shuffle(others)
    k_sub = min(len(others), int(rng.choice([6, 8, 10, len(others)])))
    if mode == "wild_ood_ex":
        cand = others[:k_sub]
        rng.shuffle(cand)
        pred = "UNKNOWN_OOD"
        is_ood = "true"
    else:
        cand = [proto] + others[: max(1, k_sub - 1)]
        rng.shuffle(cand)
        pred = proto
        is_ood = "false"
    cand_str = ", ".join(cand)
    q = (
        f"Candidate protocols: {cand_str}. "
        "Classify the real-world RF protocol from raw IQ, or output UNKNOWN_OOD if the signal is structured (INFO_OK) "
        "yet matches none of the candidates, or ABSTAIN if uninformative noise/null.\n"
        "Format: PROTOCOL=<candidate|UNKNOWN_OOD|ABSTAIN>|IS_OOD=<true|false>"
    )
    tgt = f"PROTOCOL={pred}|IS_OOD={is_ood}"
    return NativeEMSample(
        sample_id=f"v30_{mode}_{cap_id}_{idx:05d}",
        family="v30_wild_rf",
        task=mode,
        iq_page=iq,
        question=q,
        target_response=tgt,
        expected_sem=pred,
        expected_ans=is_ood,
        is_abstain=False,
        meta={"capture_id": cap_id, "protocol": proto, "candidates": cand, "is_ood": is_ood == "true"},
    )


# ---------------------------------------------------------------------------
# Public Training & Eval Dataset Builders
# ---------------------------------------------------------------------------

def build_v30_native_dataset(
    *,
    split: Literal["train", "val_open64"] = "train",
    n_samples: int = 1280,
    seed: int = 29001,
    wild_train_pool: Sequence[dict[str, Any]] | None = None,
) -> list[NativeEMSample]:
    """Build stratified `v3.0` GA multi-task dataset.

    Strictly guarantees:
      - ZERO Gate 2 real SDR pages (`realrf_raw_iq_210p`).
      - ZERO held-out synthetic unseen OOD protocols (`QAM64`, `MSK`, `FHSS_HOP`).
      - When `wild_train_pool` is provided, uses ONLY capture-disjoint `WILD_TRAIN` windows.
    """
    if split == "val_open64":
        return build_v2_native_dataset(split="val_open64", n_samples=64, seed=seed)

    rng = _rng(V30_NATIVE_DOMAIN, f"train|s{seed}")
    s4_cycle = ("SIGN", "AXIS", "PHASE", "SEL", "SIGN", "AXIS", "PHASE", "SEL", "JUMP")
    cfo_subs = ("TASK_A", "TASK_B_SIGN", "TASK_B_QUAD", "TASK_C")
    ab_kinds = ("uncorr", "power68", "null")

    open_needed = max(16, n_samples // 10 + 16)
    open_chunks = (open_needed + 63) // 64
    open_pool: list[NativeEMSample] = []
    for ch in range(open_chunks):
        open_pool.extend(build_v2_native_dataset(split="val_open64", n_samples=64, seed=seed + 6000 + ch))

    wild_by_proto: dict[str, list[dict[str, Any]]] = {}
    seen_wild_protos: list[str] = []
    if wild_train_pool:
        wild_by_proto = _precompute_wild_pool_metadata(wild_train_pool)
        seen_wild_protos = sorted(wild_by_proto.keys())

    # 16-sample stratified schedule (2 batches of 8):
    # - With capture-disjoint wild RF: 5 v2.2 (31.25%) + 2 synth proto + 3 wild RF + 2 multi-ROI + 2 OOD/abstain + 2 params
    # - Pure synthetic mode:           6 v2.2 (37.50%) + 3 synth proto + 2 multi-ROI + 3 OOD/abstain + 2 params
    if seen_wild_protos:
        sched = (
            "slot4", "cfo_gap", "v30_proto", "v30_wild_rf", "v30_multi_roi", "v30_ood", "v30_params", "v30_wild_rf",
            "slot4", "abstain", "open_diag", "v30_proto", "v30_wild_rf", "v30_multi_roi", "v30_ood", "v30_params",
        )
    else:
        sched = (
            "slot4", "cfo_gap", "v30_proto", "v30_multi_roi", "v30_ood", "v30_params", "v30_proto", "v30_ood",
            "slot4", "abstain", "open_diag", "v30_proto", "v30_multi_roi", "v30_ood", "v30_params", "slot4",
        )

    samples: list[NativeEMSample] = []
    s4_i = cfo_i = ab_i = op_i = pr_i = mr_i = oa_i = pm_i = wr_i = 0
    for idx in range(int(n_samples)):
        fam = sched[idx % 16]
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
            samples.append(_make_one_v30_wild_rf_sample(rng, wr_i, wild_by_proto, seen_wild_protos))
            wr_i += 1
        elif fam == "v30_multi_roi":
            samples.append(_make_one_v30_multi_roi_sample(rng, mr_i))
            mr_i += 1
        elif fam == "v30_ood":
            samples.append(_make_one_v30_ood_abstain_sample(rng, oa_i))
            oa_i += 1
        else:
            samples.append(_make_one_v30_params_sample(rng, pm_i))
            pm_i += 1
    return samples


def build_v30_eval_suites(*, seed: int = 29500) -> dict[str, list[NativeEMSample]]:
    """Build held-out `v3.0` synthetic eval suites (proto_8way, multi_roi_16k, ood_and_abstain, phys_params)."""
    rng = _rng(V30_NATIVE_DOMAIN, f"eval_suites|s{seed}")

    # 1. Controlled 8-protocol raw-IQ E2E suite (48 captures: 8 protocols x 3 SNRs x 2 rates)
    proto_8way: list[NativeEMSample] = []
    idx_p = 0
    for proto in CONTROLLED_PROTOCOLS:
        for snr in (0.0, 10.0, 20.0):
            for rate in (1.0, 1.5):
                fk: Literal["mc_en", "json"] = "json" if (idx_p % 2 == 0) else "mc_en"
                proto_8way.append(
                    _make_one_v30_proto_sample(
                        rng, idx_p, protocol=proto, fmt_kind=fk, snr_db=snr, rate_scale=rate
                    )
                )
                idx_p += 1

    # 2. Multi-ROI wideband composite scenes (N=16384): 10 separated + 6 colliding overlap
    multi_roi_16k: list[NativeEMSample] = []
    for i in range(16):
        ov = i >= 10
        fk_m: Literal["json", "text"] = "json" if i % 2 == 0 else "text"
        multi_roi_16k.append(_make_one_v30_multi_roi_sample(rng, i, force_overlap=ov, fmt_kind=fk_m))

    # 3. Unseen-protocol OOD (QAM64, MSK, FHSS_HOP!) + ID controls + AWGN/AR(1)/NULL abstention
    ood_and_abstain: list[NativeEMSample] = []
    known_str = ", ".join(CONTROLLED_PROTOCOLS)
    ood_q = (
        f"Candidate protocols: {known_str}. "
        "Classify the RF protocol from raw IQ, or output UNKNOWN_OOD if the signal is structured (INFO_OK) "
        "yet matches none of the candidates, or ABSTAIN if uninformative noise/null.\n"
        "Format: PROTOCOL=<candidate|UNKNOWN_OOD|ABSTAIN>|IS_OOD=<true|false>"
    )
    o_idx = 0
    for ood_p in UNSEEN_OOD_PROTOCOLS:
        for snr in (5.0, 15.0):
            for rate in (1.0, 1.5):
                iq, info = _make_synth_protocol_iq(rng, ood_p, n_samp=PAGE_SAMPLES, snr_db=snr, rate_scale=rate)
                ood_and_abstain.append(
                    NativeEMSample(
                        sample_id=f"eval_ood_{ood_p}_{o_idx:03d}",
                        family="v30_ood_abstain",
                        task="unseen_ood",
                        iq_page=iq,
                        question=ood_q,
                        target_response="PROTOCOL=UNKNOWN_OOD|IS_OOD=true",
                        expected_sem="UNKNOWN_OOD",
                        expected_ans="true",
                        is_abstain=False,
                        meta={**info, "true_protocol": ood_p, "is_ood": True},
                    )
                )
                o_idx += 1

    # All 8 known ID controls in the exact same full-8-candidate OOD prompt
    for id_p in CONTROLLED_PROTOCOLS:
        iq, info = _make_synth_protocol_iq(rng, id_p, n_samp=PAGE_SAMPLES, snr_db=10.0, rate_scale=1.0)
        ood_and_abstain.append(
            NativeEMSample(
                sample_id=f"eval_id_{id_p}_{o_idx:03d}",
                family="v30_ood_abstain",
                task="known_id",
                iq_page=iq,
                question=ood_q,
                target_response=f"PROTOCOL={id_p}|IS_OOD=false",
                expected_sem=id_p,
                expected_ans="false",
                is_abstain=False,
                meta={**info, "true_protocol": id_p, "is_ood": False},
            )
        )
        o_idx += 1

    # Noise/AR(1)/NULL abstain controls
    for k_ab in ("abstain_null", "abstain_awgn", "abstain_ar1", "abstain_awgn", "abstain_ar1", "abstain_null"):
        ood_and_abstain.append(_make_one_v30_ood_abstain_sample(rng, o_idx, subkind=k_ab))  # type: ignore[arg-type]
        o_idx += 1

    # 4. Physical parameter estimation (16 samples across all 8 protocols)
    phys_params: list[NativeEMSample] = [
        _make_one_v30_params_sample(rng, i, protocol=CONTROLLED_PROTOCOLS[i % len(CONTROLLED_PROTOCOLS)])
        for i in range(16)
    ]

    return {
        "proto_8way": proto_8way,
        "multi_roi_16k": multi_roi_16k,
        "ood_and_abstain": ood_and_abstain,
        "phys_params": phys_params,
    }


def build_wild_rf_eval_suites(
    wild_test_seen: Sequence[dict[str, Any]],
    wild_test_unseen: Sequence[dict[str, Any]],
    seen_protocols: Sequence[str],
) -> dict[str, list[NativeEMSample]]:
    """Build strictly capture-disjoint real wild RF eval suites (seen-protocol + zero-shot unseen-protocol OOD)."""
    q_json = (
        "Analyze this real-world RF baseband IQ capture and return a strict compact JSON object with keys: "
        "info_gate, protocol, modulation, num_rois, abstain."
    )
    seen_str = ", ".join(sorted({str(p).upper() for p in seen_protocols}))
    q_ood = (
        f"Candidate protocols: {seen_str}. "
        "Classify the real-world RF protocol from raw IQ, or output UNKNOWN_OOD if the signal is structured (INFO_OK) "
        "yet matches none of the candidates, or ABSTAIN if uninformative noise/null.\n"
        "Format: PROTOCOL=<candidate|UNKNOWN_OOD|ABSTAIN>|IS_OOD=<true|false>"
    )

    seen_eval: list[NativeEMSample] = []
    for idx, rec in enumerate(wild_test_seen):
        proto = str(rec["protocol"]).upper()
        mod_fam = str(rec.get("modulation_family", "UNKNOWN")).upper()
        seen_eval.append(
            NativeEMSample(
                sample_id=f"eval_wild_seen_{rec['capture_id']}_w{rec.get('window_idx', 0)}_{idx:03d}",
                family="v30_wild_rf",
                task="wild_seen_json",
                iq_page=np.asarray(rec["iq"], dtype=np.complex64),
                question=q_json,
                target_response=json.dumps(
                    {"info_gate": "INFO_OK", "protocol": proto, "modulation": mod_fam, "num_rois": 1, "abstain": False},
                    separators=(",", ":"),
                ),
                expected_sem=proto,
                expected_ans=mod_fam,
                is_abstain=False,
                meta={
                    "capture_id": rec["capture_id"],
                    "protocol": proto,
                    "modulation_family": mod_fam,
                    "sample_rate_hz": rec.get("sample_rate_hz"),
                },
            )
        )

    unseen_ood_eval: list[NativeEMSample] = []
    for idx, rec in enumerate(wild_test_unseen):
        proto = str(rec["protocol"]).upper()
        mod_fam = str(rec.get("modulation_family", "UNKNOWN")).upper()
        unseen_ood_eval.append(
            NativeEMSample(
                sample_id=f"eval_wild_ood_{rec['capture_id']}_w{rec.get('window_idx', 0)}_{idx:03d}",
                family="v30_wild_rf",
                task="wild_unseen_ood",
                iq_page=np.asarray(rec["iq"], dtype=np.complex64),
                question=q_ood,
                target_response="PROTOCOL=UNKNOWN_OOD|IS_OOD=true",
                expected_sem="UNKNOWN_OOD",
                expected_ans="true",
                is_abstain=False,
                meta={
                    "capture_id": rec["capture_id"],
                    "true_protocol": proto,
                    "modulation_family": mod_fam,
                    "sample_rate_hz": rec.get("sample_rate_hz"),
                    "is_ood": True,
                },
            )
        )

    # Also add 1 INFO_OK window per distinct seen-protocol capture as ID controls under exact same `q_ood`
    seen_ok_flags: list[bool] = []
    if wild_test_seen:
        ext_wild = _get_oracle_extractor()
        with torch.no_grad():
            for start in range(0, len(wild_test_seen), 16):
                chunk = wild_test_seen[start : start + 16]
                max_l = max(int(np.asarray(r["iq"]).size) for r in chunk)
                padded = np.zeros((len(chunk), min(16384, max(8192, max_l))), dtype=np.complex64)
                for idx_c, r in enumerate(chunk):
                    arr = np.asarray(r["iq"], dtype=np.complex64).reshape(-1)[:16384]
                    padded[idx_c, : arr.size] = arr
                telem = ext_wild.extract(padded, k_max_roi=4)["telemetry"]
                seen_ok_flags.extend(str(ut.get("info_gate", "")) == "INFO_OK" for ut in telem)

    proto_order: list[str] = []
    best_ok_by_proto: dict[str, tuple[int, dict[str, Any]]] = {}
    first_any_by_proto: dict[str, tuple[int, dict[str, Any]]] = {}
    for idx, (rec, is_ok) in enumerate(zip(wild_test_seen, seen_ok_flags)):
        proto = str(rec["protocol"]).upper()
        if proto not in first_any_by_proto:
            proto_order.append(proto)
            first_any_by_proto[proto] = (idx, rec)
        if is_ok and proto not in best_ok_by_proto:
            best_ok_by_proto[proto] = (idx, rec)

    seen_ood_id_ctrl: list[NativeEMSample] = []
    for proto in proto_order:
        idx, rec = best_ok_by_proto.get(proto) or first_any_by_proto[proto]
        seen_ood_id_ctrl.append(
            NativeEMSample(
                sample_id=f"eval_wild_idctrl_{rec['capture_id']}_{idx:03d}",
                family="v30_wild_rf",
                task="wild_seen_id_ctrl",
                iq_page=np.asarray(rec["iq"], dtype=np.complex64),
                question=q_ood,
                target_response=f"PROTOCOL={proto}|IS_OOD=false",
                expected_sem=proto,
                expected_ans="false",
                is_abstain=False,
                meta={
                    "capture_id": rec["capture_id"],
                    "true_protocol": proto,
                    "modulation_family": str(rec.get("modulation_family", "UNKNOWN")).upper(),
                    "sample_rate_hz": rec.get("sample_rate_hz"),
                    "is_ood": False,
                },
            )
        )

    return {
        "wild_seen_protocol": seen_eval,
        "wild_unseen_ood": unseen_ood_eval,
        "wild_seen_id_ctrl": seen_ood_id_ctrl,
    }


__all__ = [
    "ALIEN_TRAIN_OOD_WAVEFORMS",
    "PROTOCOL_TO_MOD_FAMILY",
    "V30_NATIVE_DOMAIN",
    "build_v30_eval_suites",
    "build_v30_native_dataset",
    "build_wild_rf_eval_suites",
]
