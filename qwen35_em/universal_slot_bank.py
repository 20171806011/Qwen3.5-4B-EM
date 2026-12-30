"""Qwen3.5-4B-EM v2.5 / v3.0-alpha Universal Slot Bank & Dual-Gate Equivariant Tokenizer.

Provides:
  1. Backward-compatible `V30_SLOT_NAMES` (`K = 28`: all 20 `V22_SLOT_NAMES` + 4 universal global slots
     `HW_TF, CAF, CUM, INST` + 4 wideband multi-emitter slots `ROI_0..ROI_3`) and lightweight
     `V25_UNIVERSAL_ONLY_SLOT_NAMES` (`K = 9`: `GATE, HW_TF, CAF, CUM, INST, ROI_0..ROI_3`).
  2. `TypedUniversalSlotTokenizer(nn.Module)` reusing `_TypedSlotHead` with strict per-family isolation
     (`d(h_CAF)/d(CUM) == 0.0`, `d(h_ROI_k)/d(ROI_j) == 0.0`), odd-parity enforcement (`mu = 0` on signed
     odd channels), shared `enc_roi` across `ROI_0..K-1`, and independent dual gating (`v22_valid_gate` vs
     `valid_gate_universal` + `roi_valid_mask`).
  3. `V30_KEY_ANCHORED_IQ_TEMPLATE` (extending `V22_KEY_ANCHORED_IQ_TEMPLATE` with zero ASCII numbers/tables)
     and `UniversalSlotDiagnosticFrame` JSON diagnostic schema.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from .modeling_qwen3_5_em_native_v22 import V22_KEY_ANCHORED_IQ_TEMPLATE, V22_SLOT_SENTINELS
from .native_kernel_v21 import _TypedSlotHead
from .native_kernel_v22 import (
    TypedEquivariant20SlotTokenizer,
    V22_NUM_SLOTS,
    V22_SLOT_NAMES,
)
from .universal_em_invariants import (
    CAF_FEATURE_NAMES,
    CAF_ODD_MASK,
    CUM_FEATURE_NAMES,
    CUM_ODD_MASK,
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
    RATE_COVARIANT_GLOBAL_NAMES,
    ROI_GEOM_FEATURE_NAMES,
    ROI_ODD_MASK,
    UniversalEMInvariantExtractor,
)

# ---------------------------------------------------------------------------
# Canonical Slot Layouts & Key-Anchored Templates
# ---------------------------------------------------------------------------

UNIVERSAL_GLOBAL_SLOT_NAMES: tuple[str, ...] = ("HW_TF", "CAF", "CUM", "INST")
KNOWN8_PROTOCOLS: tuple[str, ...] = (
    "OFDM",
    "GFSK",
    "LORA_CSS",
    "OOK_ADSB",
    "FSK_2",
    "BPSK",
    "QPSK",
    "QAM16",
)
D_UGATE: int = 24
U_GATE_ODD_MASK: tuple[bool, ...] = (False,) * D_UGATE


def roi_slot_names(k_max: int = 4) -> tuple[str, ...]:
    return tuple(f"ROI_{k}" for k in range(int(k_max)))


ROI_SLOT_NAMES: tuple[str, ...] = roi_slot_names(4)

V25_UNIVERSAL_ONLY_SLOT_NAMES: tuple[str, ...] = (
    "GATE",
    *UNIVERSAL_GLOBAL_SLOT_NAMES,
    *ROI_SLOT_NAMES,
)
V25_NUM_SLOTS: int = len(V25_UNIVERSAL_ONLY_SLOT_NAMES)  # 9

V30_SLOT_NAMES: tuple[str, ...] = (
    *V22_SLOT_NAMES,
    "U_GATE",
    *UNIVERSAL_GLOBAL_SLOT_NAMES,
    *ROI_SLOT_NAMES,
)
V30_NUM_SLOTS: int = len(V30_SLOT_NAMES)  # 29

V25_SLOT_SENTINELS: tuple[str, ...] = tuple(f"<<<EM_V25_SLOT_{k:02d}>>>" for k in range(V25_NUM_SLOTS))
V25_KEY_ANCHORED_IQ_TEMPLATE: str = (
    f"GATE:{V25_SLOT_SENTINELS[0]} "
    f"HW_TF:{V25_SLOT_SENTINELS[1]} CAF:{V25_SLOT_SENTINELS[2]} "
    f"CUM:{V25_SLOT_SENTINELS[3]} INST:{V25_SLOT_SENTINELS[4]}\n"
    + " ".join(f"ROI_{k}:{V25_SLOT_SENTINELS[5 + k]}" for k in range(4))
)

V30_EXTRA_SENTINELS: tuple[str, ...] = tuple(f"<<<EM_V30_SLOT_{k:02d}>>>" for k in range(V22_NUM_SLOTS, V30_NUM_SLOTS))
V30_SLOT_SENTINELS: tuple[str, ...] = (*V22_SLOT_SENTINELS, *V30_EXTRA_SENTINELS)

V30_KEY_ANCHORED_IQ_TEMPLATE: str = (
    V22_KEY_ANCHORED_IQ_TEMPLATE
    + f"\nU_GATE:{V30_EXTRA_SENTINELS[0]} "
    + f"HW_TF:{V30_EXTRA_SENTINELS[1]} CAF:{V30_EXTRA_SENTINELS[2]} "
    + f"CUM:{V30_EXTRA_SENTINELS[3]} INST:{V30_EXTRA_SENTINELS[4]}\n"
    + " ".join(f"ROI_{k}:{V30_EXTRA_SENTINELS[5 + k]}" for k in range(4))
)


# ---------------------------------------------------------------------------
# Bounded Universal Feature Compression & Frozen Family Calibration (v3.0-alpha)
# ---------------------------------------------------------------------------

_IDX_CAF_CP_PROM: int = CAF_FEATURE_NAMES.index("cp_peak_prominence")
_IDX_CAF_ALPHA_PROM: int = CAF_FEATURE_NAMES.index("caf_alpha_prominence")
_IDX_INST_ENV_CV: int = INST_FEATURE_NAMES.index("env_cv")
_IDX_INST_ENV_SKEW: int = INST_FEATURE_NAMES.index("env_skewness")
_IDX_INST_ENV_IQR: int = INST_FEATURE_NAMES.index("env_iqr_ratio")
_IDX_ROI_SNR_SCALED: int = ROI_GEOM_FEATURE_NAMES.index("snr_db_scaled")


def _compress_hw_tf_tensor(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float32)


def _compress_caf_tensor(x: torch.Tensor) -> torch.Tensor:
    xf = x.to(torch.float32)
    cols = [
        torch.log1p(xf[..., i].clamp_min(0.0)) if i in (_IDX_CAF_CP_PROM, _IDX_CAF_ALPHA_PROM) else xf[..., i]
        for i in range(D_CAF)
    ]
    return torch.stack(cols, dim=-1)


def _compress_cum_tensor(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float32)


def _compress_inst_tensor(x: torch.Tensor) -> torch.Tensor:
    xf = x.to(torch.float32)
    cols = []
    for i in range(D_INST):
        if i in (_IDX_INST_ENV_CV, _IDX_INST_ENV_IQR):
            cols.append(torch.log1p(xf[..., i].clamp_min(0.0)))
        elif i == _IDX_INST_ENV_SKEW:
            v = xf[..., i]
            cols.append(torch.sign(v) * torch.log1p(v.abs()))
        else:
            cols.append(xf[..., i])
    return torch.stack(cols, dim=-1)


def _compress_roi_tensor(x: torch.Tensor) -> torch.Tensor:
    """Compress ROI features `[..., D_ROI]` while strictly protecting `roi_feats[..., 0]` (`valid`)."""
    xf = x.to(torch.float32)
    # Index 0 (`valid` in {0.0, 1.0}) is strictly untouched!
    geom_cols = [
        torch.log1p(xf[..., i].clamp_min(0.0)) if i == _IDX_ROI_SNR_SCALED else xf[..., i]
        for i in range(D_ROI_GEOM)
    ]
    geom = torch.stack(geom_cols, dim=-1)

    off_hw = D_ROI_GEOM
    off_caf = off_hw + D_HW
    off_cum = off_caf + D_CAF
    off_inst = off_cum + D_CUM

    return torch.cat(
        (
            geom,
            _compress_hw_tf_tensor(xf[..., off_hw:off_caf]),
            _compress_caf_tensor(xf[..., off_caf:off_cum]),
            _compress_cum_tensor(xf[..., off_cum:off_inst]),
            _compress_inst_tensor(xf[..., off_inst:]),
        ),
        dim=-1,
    )


def compress_universal_features_for_v30(
    *,
    hw_tf_feats: torch.Tensor,
    caf_feats: torch.Tensor,
    cum_feats: torch.Tensor,
    inst_feats: torch.Tensor,
    roi_feats: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Apply exact bounded `log1p`/`sign*log1p` compression ONLY to universal feature families.

    `v2.2` inputs are never touched, and `roi_feats[..., 0]` (`valid`) is strictly preserved unshifted.
    """
    return {
        "hw_tf_feats": _compress_hw_tf_tensor(hw_tf_feats),
        "caf_feats": _compress_caf_tensor(caf_feats),
        "cum_feats": _compress_cum_tensor(cum_feats),
        "inst_feats": _compress_inst_tensor(inst_feats),
        "roi_feats": _compress_roi_tensor(roi_feats),
    }


def _gen_calib_waveforms(n_samp: int = 4096, seed: int = 26301) -> list[np.ndarray]:
    """Generate deterministic synthetic multi-protocol & multi-ROI waveforms for calibration."""
    rng = np.random.default_rng(int(seed))
    waves: list[np.ndarray] = []

    def _awgn_mix(sig: np.ndarray, snr_db: float) -> np.ndarray:
        rms = max(1e-12, float(np.sqrt(np.mean(np.abs(sig) ** 2))))
        u = sig / rms
        n = np.arange(len(u), dtype=np.float64)
        cfo = float(rng.uniform(-0.02, 0.02))
        phi = float(rng.uniform(-math.pi, math.pi))
        u = u * np.exp(1j * (phi + 2.0 * math.pi * cfo * n))
        npwr = 10.0 ** (-snr_db / 10.0)
        w = math.sqrt(0.5 * npwr) * (rng.standard_normal(len(u)) + 1j * rng.standard_normal(len(u)))
        return (u + w).astype(np.complex64)

    # 1. Single-emitter synthetic protocols across varied SNRs
    t_vec = np.arange(n_samp, dtype=np.float64)
    for snr_db in (0.0, 10.0, 18.0):
        # OFDM
        n_fft, n_cp = 64, 16
        sym_len = n_fft + n_cp
        n_syms = int(math.ceil(n_samp / sym_len)) + 2
        qpsk = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], dtype=np.complex128) / math.sqrt(2.0)
        blocks = []
        active_bins = list(range(-18, 0)) + list(range(1, 19))
        for _ in range(n_syms):
            g = np.zeros((n_fft,), dtype=np.complex128)
            vals = qpsk[rng.integers(0, 4, size=len(active_bins))]
            for b, v in zip(active_bins, vals):
                g[b % n_fft] = v
            ts = np.fft.ifft(g) * math.sqrt(n_fft)
            blocks.append(np.concatenate([ts[-n_cp:], ts]))
        waves.append(_awgn_mix(np.concatenate(blocks)[:n_samp], snr_db))

        # GFSK
        sps = 8
        bits = rng.choice([-1.0, 1.0], size=n_samp // sps + 8)
        tg = np.linspace(-1.5, 1.5, 3 * sps + 1)
        gt = np.exp(-((math.pi * tg / (math.sqrt(math.log(2.0) / 2.0) / 0.5)) ** 2))
        gt /= np.sum(gt)
        fp = np.convolve(np.repeat(bits, sps), gt, mode="same")
        waves.append(_awgn_mix(np.exp(1j * np.cumsum(math.pi * 0.5 * fp / sps))[:n_samp], snr_db))

        # LORA_CSS
        c_blocks = []
        t_c = np.arange(256, dtype=np.float64) / 256.0
        for si in range(n_samp // 256 + 1):
            sh = float(rng.uniform(0.0, 1.0))
            sgn = -1.0 if si % 8 == 0 else 1.0
            c_blocks.append(np.exp(1j * 2.0 * math.pi * np.cumsum(sgn * 0.30 * (((t_c + sh) % 1.0) - 0.5))))
        waves.append(_awgn_mix(np.concatenate(c_blocks)[:n_samp], snr_db))

        # OOK_ADSB
        ook = np.zeros((n_samp,), dtype=np.complex128)
        cur = 30
        while cur + 400 < n_samp:
            for bit in rng.integers(0, 2, size=48):
                if bit == 1:
                    ook[cur : cur + 6] = 1.0
                cur += 12
            cur += 300
        waves.append(_awgn_mix(ook, snr_db))

        # FSK_2
        fsk_b = np.repeat(rng.choice([-1.0, 1.0], size=n_samp // 12 + 4), 12)[:n_samp]
        waves.append(_awgn_mix(np.exp(1j * 2.0 * math.pi * np.cumsum(0.11 * fsk_b)), snr_db))

        # BPSK / QPSK / QAM16 (RRC-like smooth pulse shaping)
        for kind in ("BPSK", "QPSK", "QAM16"):
            sps_q = 8
            n_sq = n_samp // sps_q + 8
            if kind == "BPSK":
                syms = rng.choice([-1.0, 1.0], size=n_sq).astype(np.complex128)
            elif kind == "QPSK":
                syms = qpsk[rng.integers(0, 4, size=n_sq)]
            else:
                lv = np.array([-3.0, -1.0, 1.0, 3.0])
                grid = np.array([a + 1j * b for a in lv for b in lv], dtype=np.complex128) / math.sqrt(10.0)
                syms = grid[rng.integers(0, 16, size=n_sq)]
            up = np.zeros((n_sq * sps_q,), dtype=np.complex128)
            up[::sps_q] = syms
            win = np.hanning(2 * sps_q + 1)
            win /= max(1e-12, float(np.linalg.norm(win)))
            waves.append(_awgn_mix(np.convolve(up, win, mode="same")[:n_samp], snr_db))

    # 2. Multi-ROI composite wideband scenes (2 and 3 emitters)
    for fc_pair in ((-0.28, 0.24), (-0.32, 0.0, 0.30)):
        mix = np.zeros((n_samp,), dtype=np.complex128)
        for j, fc in enumerate(fc_pair):
            if j % 2 == 0:
                base = np.exp(1j * 2.0 * math.pi * np.cumsum(0.03 * np.repeat(rng.choice([-1.0, 1.0], size=n_samp // 16 + 2), 16)[:n_samp]))
            else:
                tc = np.arange(256, dtype=np.float64) / 256.0
                base = np.concatenate([np.exp(1j * 2.0 * math.pi * np.cumsum(0.08 * (((tc + 0.2) % 1.0) - 0.5))) for _ in range(n_samp // 256 + 1)])[:n_samp]
            mix += base * np.exp(1j * 2.0 * math.pi * fc * t_vec)
        waves.append(_awgn_mix(mix, 12.0))

    return waves


@lru_cache(maxsize=1)
def _default_universal_family_stats(seed: int = 26301) -> dict[str, tuple[tuple[float, ...], tuple[float, ...]]]:
    """Compute deterministic frozen `(field_mu, field_sigma)` stats once per process."""
    ext = UniversalEMInvariantExtractor().eval()
    waves = _gen_calib_waveforms(n_samp=4096, seed=seed)
    batch = np.stack(waves, axis=0)
    with torch.no_grad():
        out = ext.extract(batch, k_max_roi=4)
        comp = compress_universal_features_for_v30(
            hw_tf_feats=out["hw_tf_feats"],
            caf_feats=out["caf_feats"],
            cum_feats=out["cum_feats"],
            inst_feats=out["inst_feats"],
            roi_feats=out["roi_feats"],
        )

    def _stats(t: torch.Tensor, odd_mask: Sequence[bool], protect_col0: bool = False) -> tuple[tuple[float, ...], tuple[float, ...]]:
        tf = t.to(torch.float32)
        mu = tf.mean(dim=0)
        sigma = tf.std(dim=0, unbiased=False).clamp(0.1, 10.0)
        om = torch.tensor([bool(x) for x in odd_mask], dtype=torch.bool)
        mu = torch.where(om, torch.zeros_like(mu), mu)
        if protect_col0:
            mu[0] = 0.0
            sigma[0] = 1.0
        return tuple(float(v) for v in mu.tolist()), tuple(float(v) for v in sigma.tolist())

    roi_mask = out["roi_valid_mask"] > 0.5
    roi_valid_rows = comp["roi_feats"][roi_mask]
    if roi_valid_rows.numel() == 0:
        roi_valid_rows = comp["roi_feats"].reshape(-1, D_ROI)

    return {
        "enc_hw_tf": _stats(comp["hw_tf_feats"], HW_TF_ODD_MASK),
        "enc_caf": _stats(comp["caf_feats"], CAF_ODD_MASK),
        "enc_cum": _stats(comp["cum_feats"], CUM_ODD_MASK),
        "enc_inst": _stats(comp["inst_feats"], INST_ODD_MASK),
        "enc_roi": _stats(roi_valid_rows, ROI_ODD_MASK, protect_col0=True),
    }


def calibrate_universal_family_stats(
    tokenizer: "TypedUniversalSlotTokenizer",
    waveforms: Sequence[np.ndarray | torch.Tensor] | None = None,
    *,
    seed: int = 26301,
) -> dict[str, dict[str, list[float]]]:
    """Populate frozen `(field_mu, field_sigma)` buffers on `enc_hw_tf/caf/cum/inst/roi` of `tokenizer`.

    Strictly enforces:
      - `field_mu[odd_mask] == 0.0` on every universal family head;
      - `enc_roi.field_mu[0] == 0.0` and `enc_roi.field_sigma[0] == 1.0` (`roi_feats[..., 0]` protected);
      - `field_sigma` clamped to `[0.1, 10.0]` for numerical stability;
      - `v22_tokenizer` buffers left completely untouched.
    """
    if waveforms is None:
        stats = _default_universal_family_stats(seed=seed)
    else:
        ext = UniversalEMInvariantExtractor().eval()
        hw_l, caf_l, cum_l, inst_l, roi_l = [], [], [], [], []
        with torch.no_grad():
            for w in waveforms:
                out = ext.extract(w, k_max_roi=tokenizer.k_max_roi)
                comp = compress_universal_features_for_v30(
                    hw_tf_feats=out["hw_tf_feats"],
                    caf_feats=out["caf_feats"],
                    cum_feats=out["cum_feats"],
                    inst_feats=out["inst_feats"],
                    roi_feats=out["roi_feats"],
                )
                hw_l.append(comp["hw_tf_feats"])
                caf_l.append(comp["caf_feats"])
                cum_l.append(comp["cum_feats"])
                inst_l.append(comp["inst_feats"])
                rm = out["roi_valid_mask"] > 0.5
                if bool(rm.any().item()):
                    roi_l.append(comp["roi_feats"][rm])

        def _calc(xs: list[torch.Tensor], odd_mask: Sequence[bool], protect_col0: bool = False) -> tuple[tuple[float, ...], tuple[float, ...]]:
            t = torch.cat(xs, dim=0).to(torch.float32)
            mu = t.mean(dim=0)
            sigma = t.std(dim=0, unbiased=False).clamp(0.1, 10.0)
            om = torch.tensor([bool(x) for x in odd_mask], dtype=torch.bool)
            mu = torch.where(om, torch.zeros_like(mu), mu)
            if protect_col0:
                mu[0] = 0.0
                sigma[0] = 1.0
            return tuple(float(v) for v in mu.tolist()), tuple(float(v) for v in sigma.tolist())

        stats = {
            "enc_hw_tf": _calc(hw_l, HW_TF_ODD_MASK),
            "enc_caf": _calc(caf_l, CAF_ODD_MASK),
            "enc_cum": _calc(cum_l, CUM_ODD_MASK),
            "enc_inst": _calc(inst_l, INST_ODD_MASK),
            "enc_roi": _calc(roi_l, ROI_ODD_MASK, protect_col0=True) if roi_l else (
                (0.0,) * D_ROI,
                (1.0,) * D_ROI,
            ),
        }

    summary: dict[str, dict[str, list[float]]] = {}
    with torch.no_grad():
        for head_name, (mu_vals, sig_vals) in stats.items():
            head = getattr(tokenizer, head_name)
            dev = head.field_mu.device
            mu_t = torch.tensor(mu_vals, dtype=torch.float32, device=dev)
            sig_t = torch.tensor(sig_vals, dtype=torch.float32, device=dev).clamp(0.1, 10.0)
            mu_t = torch.where(head.odd_mask, torch.zeros_like(mu_t), mu_t)
            if head_name == "enc_roi":
                mu_t[0] = 0.0
                sig_t[0] = 1.0
            head.field_mu.copy_(mu_t)
            head.field_sigma.copy_(sig_t)
            summary[head_name] = {
                "field_mu": [float(v) for v in mu_t.tolist()],
                "field_sigma": [float(v) for v in sig_t.tolist()],
            }
    return summary


# ---------------------------------------------------------------------------
# Frozen Zero-Leakage 8-Protocol Conjugation-Symmetric Shrinkage Mahalanobis L0 Reference
# ---------------------------------------------------------------------------

_GLOBAL_ALL_NAMES: tuple[str, ...] = (
    tuple(f"hw_{n}" for n in HW_TF_FEATURE_NAMES)
    + tuple(f"caf_{n}" for n in CAF_FEATURE_NAMES)
    + tuple(f"cum_{n}" for n in CUM_FEATURE_NAMES)
    + tuple(f"inst_{n}" for n in INST_FEATURE_NAMES)
)
_GLOBAL_ODD_MASK: tuple[bool, ...] = (
    tuple(HW_TF_ODD_MASK) + tuple(CAF_ODD_MASK) + tuple(CUM_ODD_MASK) + tuple(INST_ODD_MASK)
)
_RI_IDX: tuple[int, ...] = tuple(
    i for i, name in enumerate(_GLOBAL_ALL_NAMES) if name not in RATE_COVARIANT_GLOBAL_NAMES
)
_RI_NAMES: tuple[str, ...] = tuple(_GLOBAL_ALL_NAMES[i] for i in _RI_IDX)
_RI_ODD_FLAGS: tuple[bool, ...] = tuple(_GLOBAL_ODD_MASK[i] for i in _RI_IDX)
_RI_SPS_VALID_IDX: int = _RI_NAMES.index("cum_sps_valid")
_D_RI: int = len(_RI_IDX)

_SUBSPACE_SPECS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("all", tuple(range(_D_RI))),
    ("hw", tuple(i for i, n in enumerate(_RI_NAMES) if n.startswith("hw_"))),
    ("caf", tuple(i for i, n in enumerate(_RI_NAMES) if n.startswith("caf_"))),
    ("cum", tuple(i for i, n in enumerate(_RI_NAMES) if n.startswith("cum_"))),
    ("inst", tuple(i for i, n in enumerate(_RI_NAMES) if n.startswith("inst_"))),
    ("cum_1sps", tuple(i for i, n in enumerate(_RI_NAMES) if n.startswith("cum_") and "1sps" in n)),
)


@lru_cache(maxsize=1)
def _fit_default_known8_mahalanobis_buffers(seed: int = 26399) -> dict[str, torch.Tensor]:
    """Fit frozen conjugation-symmetric Shrinkage Mahalanobis reference STRICTLY on 8 synthetic ID protocols.

    ZERO unseen OOD protocols (`QAM64/MSK/FHSS_HOP`), ZERO wild RF captures, ZERO real Gate 2 SDR!
    """
    import importlib

    _wrb = (
        importlib.import_module(".wild_rf_benchmark", package=__package__)
        if __package__
        else importlib.import_module("wild_rf_benchmark")
    )
    _apply_channel_impairments = _wrb._apply_channel_impairments
    _generate_base_waveform = _wrb._generate_base_waveform
    _resample_complex_bandlimited = _wrb._resample_complex_bandlimited

    ext = UniversalEMInvariantExtractor().eval()
    rng = np.random.default_rng(int(seed))
    waves: list[np.ndarray] = []
    labels: list[int] = []
    for ci, proto in enumerate(KNOWN8_PROTOCOLS):
        for snr_db in (-2.0, 5.0, 12.0, 20.0, 35.0):
            for rate_scale in (1.0, 1.5, 2.0):
                for _rep in range(2):
                    need = int(math.ceil((8192 + 256) / rate_scale)) + 256
                    xb = _generate_base_waveform(proto, need, rng, narrowband=False)
                    xr = _resample_complex_bandlimited(xb, rate_scale, 8192)
                    iq = _apply_channel_impairments(
                        xr,
                        snr_db=snr_db,
                        cfo_cycles=float(rng.uniform(-0.025, 0.025)),
                        phi_rad=float(rng.uniform(-math.pi, math.pi)),
                        agc_gain=float(10.0 ** rng.uniform(-0.6, 0.6)),
                        rng=rng,
                    )
                    waves.append(iq)
                    labels.append(ci)

    # Batch extract for fast deterministic CPU calibration
    ri_idx_t = torch.tensor(_RI_IDX, dtype=torch.long)
    ri_odd_t = torch.tensor(_RI_ODD_FLAGS, dtype=torch.bool)
    rows: list[np.ndarray] = []
    with torch.no_grad():
        for i0 in range(0, len(waves), 16):
            batch_np = np.stack(waves[i0 : i0 + 16], axis=0)
            out = ext.extract(batch_np, k_max_roi=4)
            g_all = torch.cat((out["hw_tf_feats"], out["caf_feats"], out["cum_feats"], out["inst_feats"]), dim=-1)
            ri = g_all[:, ri_idx_t].clone()
            ri[:, ri_odd_t] = ri[:, ri_odd_t].abs()
            rows.append(ri.cpu().numpy().astype(np.float64))

    x_tr = np.concatenate(rows, axis=0)
    y_tr = np.asarray(labels, dtype=np.int64)
    n_c = len(KNOWN8_PROTOCOLS)

    std_mu = np.mean(x_tr, axis=0, dtype=np.float64)
    std_sig = np.std(x_tr, axis=0, dtype=np.float64)
    std_sig = np.where(std_sig < 1e-6, 1.0, std_sig)
    z_tr = (x_tr - std_mu) / std_sig
    sps_tr = x_tr[:, _RI_SPS_VALID_IDX] > 0.5

    bufs: dict[str, torch.Tensor] = {
        "std_mu": torch.from_numpy(std_mu.astype(np.float32)),
        "std_sig": torch.from_numpy(std_sig.astype(np.float32)),
    }
    sub_sps_arr = np.zeros((n_c, 2), dtype=np.float32)

    sub_fits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for fname, cols in _SUBSPACE_SPECS:
        d_sub = len(cols)
        sub_fits[fname] = (
            np.zeros((n_c, 2, d_sub), dtype=np.float64),
            np.zeros((n_c, 2, d_sub, d_sub), dtype=np.float64),
        )

    for c in range(n_c):
        mask_c = y_tr == c
        zc = z_tr[mask_c]
        sc_sps = sps_tr[mask_c]
        if int(np.sum(sc_sps)) >= 2 and int(np.sum(~sc_sps)) >= 1:
            regimes = [(zc[sc_sps], True), (zc[~sc_sps], False)]
        else:
            flag = bool(np.mean(sc_sps) > 0.5)
            regimes = [(zc, flag), (zc, flag)]

        for s_i, (zp, sub_sps) in enumerate(regimes):
            sub_sps_arr[c, s_i] = 1.0 if sub_sps else 0.0
            nc = int(zp.shape[0])
            for fname, cols in _SUBSPACE_SPECS:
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
                    eff_min_var = max(0.005, 0.25 / float(max(1, nc))) if nc <= 5 else 0.005
                    diag_target = np.maximum(np.diag(s_p), eff_min_var)
                    lam_p = max(0.30, min(0.95, float(d_sub) / float(d_sub + 2 * nc)))
                sig = (1.0 - lam_p) * s_p + lam_p * np.diag(diag_target)
                sub_fits[fname][0][c, s_i] = mu_p
                sub_fits[fname][1][c, s_i] = np.linalg.inv(sig)

    bufs["sub_sps"] = torch.from_numpy(sub_sps_arr)
    for fname, (mu_arr, inv_arr) in sub_fits.items():
        bufs[f"mu_{fname}"] = torch.from_numpy(mu_arr.astype(np.float32))
        bufs[f"inv_{fname}"] = torch.from_numpy(inv_arr.astype(np.float32))

    # Compute per-class median scales & ID q95 / IQR strictly on the ID calibration set
    tmp_ref = Known8MahalanobisReference(auto_fit=False)
    with torch.no_grad():
        for k, v in bufs.items():
            getattr(tmp_ref, k).copy_(v)
        # Score raw unscaled
        z_t = torch.from_numpy(z_tr.astype(np.float32))
        sps_t = torch.from_numpy(sps_tr)
        d_all, d_maxf = tmp_ref._raw_distances(z_t, sps_t)
        y_t = torch.from_numpy(y_tr)
        scales = np.ones((n_c,), dtype=np.float32)
        for c in range(n_c):
            vals_c = d_maxf[y_t == c, c].numpy()
            scales[c] = max(0.5, float(np.median(vals_c))) if vals_c.size > 0 else 1.0
        dists_norm = d_maxf.numpy() / np.maximum(1e-6, scales[None, :])
        preds = np.argmin(d_all.numpy(), axis=1)
        id_scores = dists_norm[np.arange(len(y_tr)), preds]
        q95 = float(np.quantile(id_scores, 0.95))
        q50 = float(np.quantile(id_scores, 0.50))
        iqr = max(0.5, float(np.quantile(id_scores, 0.75) - np.quantile(id_scores, 0.25)))

    bufs["class_scales"] = torch.from_numpy(scales)
    bufs["id_q95"] = torch.tensor(q95, dtype=torch.float32)
    bufs["id_q50"] = torch.tensor(q50, dtype=torch.float32)
    bufs["id_iqr"] = torch.tensor(iqr, dtype=torch.float32)
    return bufs


class Known8MahalanobisReference(nn.Module):
    """Frozen conjugation-symmetric 8-protocol Shrinkage Mahalanobis L0 OOD manifold scorer.

    Zero trainable parameters; serialized directly in `safetensors` buffers for instant reload.
    Strictly U(1), AGC, and complex-conjugation (`x -> conj(x)`) invariant.
    """

    def __init__(self, *, auto_fit: bool = True, seed: int = 26399) -> None:
        super().__init__()
        n_c = len(KNOWN8_PROTOCOLS)
        self.register_buffer("ri_idx", torch.tensor(_RI_IDX, dtype=torch.long), persistent=False)
        self.register_buffer("ri_odd", torch.tensor(_RI_ODD_FLAGS, dtype=torch.bool), persistent=False)
        self.register_buffer("std_mu", torch.zeros((_D_RI,), dtype=torch.float32))
        self.register_buffer("std_sig", torch.ones((_D_RI,), dtype=torch.float32))
        self.register_buffer("sub_sps", torch.ones((n_c, 2), dtype=torch.float32))
        self.register_buffer("class_scales", torch.ones((n_c,), dtype=torch.float32))
        self.register_buffer("id_q95", torch.tensor(2.3, dtype=torch.float32))
        self.register_buffer("id_q50", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("id_iqr", torch.tensor(0.8, dtype=torch.float32))

        for fname, cols in _SUBSPACE_SPECS:
            d_sub = len(cols)
            self.register_buffer(f"cols_{fname}", torch.tensor(cols, dtype=torch.long), persistent=False)
            self.register_buffer(f"mu_{fname}", torch.zeros((n_c, 2, d_sub), dtype=torch.float32))
            eye = torch.eye(d_sub, dtype=torch.float32).view(1, 1, d_sub, d_sub).expand(n_c, 2, d_sub, d_sub).clone()
            self.register_buffer(f"inv_{fname}", eye)

        if auto_fit:
            fitted = _fit_default_known8_mahalanobis_buffers(seed=seed)
            with torch.no_grad():
                for k, v in fitted.items():
                    getattr(self, k).copy_(v)

    def _raw_distances(self, z: torch.Tensor, sps_q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-class `(dists_all [B, 8], dists_maxfam [B, 8])` in FP32."""
        # z: [B, D_RI], sps_q: [B] bool
        # 1) "all" subspace -> [B, 8, 2]
        mu_a = self.mu_all  # [8, 2, d]
        inv_a = self.inv_all  # [8, 2, d, d]
        diff_a = z[:, None, None, :] - mu_a[None, :, :, :]  # [B, 8, 2, d]
        q_all = torch.einsum("bcsd,csde,bcse->bcs", diff_a, inv_a, diff_a).clamp_min(0.0) / float(_D_RI)
        q_max = q_all

        for fname, cols in _SUBSPACE_SPECS:
            if fname == "all":
                continue
            col_t = getattr(self, f"cols_{fname}")
            mu_f = getattr(self, f"mu_{fname}")
            inv_f = getattr(self, f"inv_{fname}")
            zf = z[:, col_t]
            diff_f = zf[:, None, None, :] - mu_f[None, :, :, :]
            q_f = torch.einsum("bcsd,csde,bcse->bcs", diff_f, inv_f, diff_f).clamp_min(0.0) / float(len(cols))
            if fname == "cum_1sps":
                active_1sps = sps_q[:, None, None] | (self.sub_sps[None, :, :] > 0.5)
                q_f = torch.where(active_1sps, q_f, torch.zeros_like(q_f))
            q_max = torch.maximum(q_max, q_f)

        # Pick best sub-regime per class using q_all
        pick_1 = q_all[:, :, 1] < q_all[:, :, 0]
        dists_all = torch.where(pick_1, q_all[:, :, 1], q_all[:, :, 0])
        dists_maxf = torch.where(pick_1, q_max[:, :, 1], q_max[:, :, 0])
        return dists_all, dists_maxf

    @torch.no_grad()
    def score(
        self,
        *,
        hw_tf_feats: torch.Tensor,
        caf_feats: torch.Tensor,
        cum_feats: torch.Tensor,
        inst_feats: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        dev = self.std_mu.device
        with torch.autocast(device_type=dev.type, enabled=False):
            g_all = torch.cat(
                (
                    hw_tf_feats.to(device=dev, dtype=torch.float32),
                    caf_feats.to(device=dev, dtype=torch.float32),
                    cum_feats.to(device=dev, dtype=torch.float32),
                    inst_feats.to(device=dev, dtype=torch.float32),
                ),
                dim=-1,
            )
            ri = g_all[:, self.ri_idx]
            ri = torch.where(self.ri_odd.unsqueeze(0), ri.abs(), ri)
            sps_q = ri[:, _RI_SPS_VALID_IDX] > 0.5
            z = (ri - self.std_mu.unsqueeze(0)) / self.std_sig.unsqueeze(0).clamp_min(1e-6)
            dists_all, dists_maxf = self._raw_distances(z, sps_q)
            dists_norm = dists_maxf / self.class_scales.unsqueeze(0).clamp_min(1e-6)
            bsz = int(z.shape[0])
            nearest_idx = torch.argmin(dists_all, dim=-1)  # [B]
            b_idx = torch.arange(bsz, device=dev)
            ood_maxfam = dists_norm[b_idx, nearest_idx]
            sorted_d, _ = torch.sort(dists_norm, dim=-1)
            ood_min = sorted_d[:, 0]
            ood_margin = (sorted_d[:, 1] - sorted_d[:, 0]).clamp_min(0.0)
            ood_excess = torch.tanh((ood_maxfam - self.id_q95) / self.id_iqr.clamp_min(0.5))
            return {
                "dists_norm": dists_norm,          # [B, 8]
                "nearest_idx": nearest_idx,        # [B] long
                "ood_min": ood_min,                # [B]
                "ood_maxfam": ood_maxfam,          # [B]
                "ood_margin": ood_margin,          # [B]
                "ood_excess": ood_excess,          # [B] in [-1, 1]
            }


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

class TypedUniversalSlotTokenizer(nn.Module):
    """Per-family isolated continuous physical slot tokenizer for `v2.5` (9-slot) & `v3.0-alpha` (28-slot)."""

    def __init__(
        self,
        hidden_size: int = 2560,
        num_v_heads: int = 32,
        k_max_roi: int = 4,
        *,
        semantic_role_anchors: Mapping[str, torch.Tensor] | None = None,
        compress_universal: bool = True,
        auto_calibrate_stats: bool = True,
        seed: int = 26300,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_v_heads = int(num_v_heads)
        self.k_max_roi = int(k_max_roi)
        self.compress_universal = bool(compress_universal)

        # Preserve full v2.2 20-slot tokenizer verbatim for slots 0..19 in forward_v30_full
        self.v22_tokenizer = TypedEquivariant20SlotTokenizer(
            hidden_size=self.hidden_size,
            num_v_heads=self.num_v_heads,
            semantic_role_anchors=dict(semantic_role_anchors) if semantic_role_anchors is not None else None,
            seed=seed - 100,
        )

        # Isolated v2.5 / universal family encoders (zero cross-family gradient mixing!)
        self.enc_gate = _TypedSlotHead(6, hidden_size, odd_mask=[False] * 6, init_gain=0.45, seed=seed + 1)
        self.enc_hw_tf = _TypedSlotHead(D_HW, hidden_size, odd_mask=HW_TF_ODD_MASK, init_gain=0.35, seed=seed + 2)
        self.enc_caf = _TypedSlotHead(D_CAF, hidden_size, odd_mask=CAF_ODD_MASK, init_gain=0.35, seed=seed + 3)
        self.enc_cum = _TypedSlotHead(D_CUM, hidden_size, odd_mask=CUM_ODD_MASK, init_gain=0.40, seed=seed + 4)
        self.enc_inst = _TypedSlotHead(D_INST, hidden_size, odd_mask=INST_ODD_MASK, init_gain=0.35, seed=seed + 5)
        # ONE shared ROI encoder across ROI_0..ROI_{k_max-1} -> exact ROI permutation equivariance!
        self.enc_roi = _TypedSlotHead(D_ROI, hidden_size, odd_mask=ROI_ODD_MASK, init_gain=0.30, seed=seed + 6)
        # Dedicated v3.0 GA universal summary & OOD manifold gate encoder (24-d strictly even)
        self.enc_u_gate = _TypedSlotHead(D_UGATE, hidden_size, odd_mask=U_GATE_ODD_MASK, init_gain=0.45, seed=seed + 7)

        if auto_calibrate_stats:
            calibrate_universal_family_stats(self, waveforms=None, seed=seed + 1)

        # Role embeddings: universal GATE + 4 universal globals + k_max ROIs + dedicated v3.0 U_GATE
        univ_names = ("GATE", *UNIVERSAL_GLOBAL_SLOT_NAMES, *roi_slot_names(self.k_max_roi), "U_GATE")
        n_univ = len(univ_names)
        gen = torch.Generator(device="cpu").manual_seed(int(seed + 99))
        roles = torch.randn((n_univ, hidden_size), generator=gen, dtype=torch.float32) * (0.12 / math.sqrt(hidden_size))
        if semantic_role_anchors is not None:
            for idx, name in enumerate(univ_names):
                if name in semantic_role_anchors:
                    anc = semantic_role_anchors[name].detach().to(torch.float32).reshape(-1)
                    if anc.numel() == hidden_size:
                        anc = anc / anc.norm().clamp_min(1e-6)
                        roles[idx] = 0.20 * anc + 0.02 * roles[idx]
        self.role_embeddings = nn.Parameter(roles)

        # Canonical uninformative zero-state embeddings for universal globals & inactive ROIs
        self.z_null_content = nn.Parameter(
            torch.randn((len(UNIVERSAL_GLOBAL_SLOT_NAMES), hidden_size), generator=gen, dtype=torch.float32)
            * (0.10 / math.sqrt(hidden_size))
        )
        self.z_null_roi = nn.Parameter(
            torch.randn((hidden_size,), generator=gen, dtype=torch.float32) * (0.10 / math.sqrt(hidden_size))
        )

    def _encode_universal_content(
        self,
        *,
        hw_tf_feats: torch.Tensor,
        caf_feats: torch.Tensor,
        cum_feats: torch.Tensor,
        inst_feats: torch.Tensor,
        roi_feats: torch.Tensor,
        valid_gate_universal: torch.Tensor,
        roi_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode universal slots `[HW_TF, CAF, CUM, INST, ROI_0..K-1]` -> `[B, 4 + K, D]`."""
        bsz = int(hw_tf_feats.shape[0])
        k_roi = int(roi_feats.shape[1])
        if k_roi > self.k_max_roi:
            raise ValueError(f"roi_feats has {k_roi} slots > configured k_max_roi={self.k_max_roi}")

        if self.compress_universal:
            comp = compress_universal_features_for_v30(
                hw_tf_feats=hw_tf_feats,
                caf_feats=caf_feats,
                cum_feats=cum_feats,
                inst_feats=inst_feats,
                roi_feats=roi_feats,
            )
            hw_in = comp["hw_tf_feats"]
            caf_in = comp["caf_feats"]
            cum_in = comp["cum_feats"]
            inst_in = comp["inst_feats"]
            roi_in = comp["roi_feats"]
        else:
            hw_in = hw_tf_feats
            caf_in = caf_feats
            cum_in = cum_feats
            inst_in = inst_feats
            roi_in = roi_feats

        h_hw = self.enc_hw_tf(hw_in, self.role_embeddings[1])
        h_caf = self.enc_caf(caf_in, self.role_embeddings[2])
        h_cum = self.enc_cum(cum_in, self.role_embeddings[3])
        h_inst = self.enc_inst(inst_in, self.role_embeddings[4])
        global_content = torch.stack((h_hw, h_caf, h_cum, h_inst), dim=1)  # [B, 4, D]

        g_u = valid_gate_universal.to(torch.float32).view(bsz, 1, 1).clamp(0.0, 1.0)
        z_null_g = self.z_null_content.unsqueeze(0).expand(bsz, -1, -1)
        global_gated = g_u * global_content + (1.0 - g_u) * z_null_g

        h_rois = torch.stack(
            [self.enc_roi(roi_in[:, k, :], self.role_embeddings[5 + k]) for k in range(k_roi)],
            dim=1,
        )  # [B, K, D]

        if roi_valid_mask is None:
            r_mask = (roi_feats[:, :, 0] > 0.5).to(torch.float32)
        else:
            r_mask = roi_valid_mask.to(torch.float32).clamp(0.0, 1.0)
        g_roi = (g_u * r_mask.unsqueeze(-1)).clamp(0.0, 1.0)
        z_null_r = self.z_null_roi.view(1, 1, -1).expand(bsz, k_roi, -1)
        roi_gated = g_roi * h_rois + (1.0 - g_roi) * z_null_r

        return torch.cat((global_gated, roi_gated), dim=1)  # [B, 4 + K, D]

    def forward_v25_universal(
        self,
        *,
        gate_feats: torch.Tensor,
        hw_tf_feats: torch.Tensor,
        caf_feats: torch.Tensor,
        cum_feats: torch.Tensor,
        inst_feats: torch.Tensor,
        roi_feats: torch.Tensor,
        valid_gate_universal: torch.Tensor,
        roi_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode 9-slot universal-only bank `[GATE, HW_TF, CAF, CUM, INST, ROI_0..K-1]` -> `[B, 5 + K, D]`."""
        h_gate = self.enc_gate(gate_feats, self.role_embeddings[0]).unsqueeze(1)  # [B, 1, D]
        content = self._encode_universal_content(
            hw_tf_feats=hw_tf_feats,
            caf_feats=caf_feats,
            cum_feats=cum_feats,
            inst_feats=inst_feats,
            roi_feats=roi_feats,
            valid_gate_universal=valid_gate_universal,
            roi_valid_mask=roi_valid_mask,
        )
        return torch.cat((h_gate, content), dim=1)

    def forward_v30_full(
        self,
        *,
        v22_slot_tokens_or_feats: torch.Tensor | Mapping[str, torch.Tensor],
        hw_tf_feats: torch.Tensor,
        caf_feats: torch.Tensor,
        cum_feats: torch.Tensor,
        inst_feats: torch.Tensor,
        roi_feats: torch.Tensor,
        v22_valid_gate: torch.Tensor,
        valid_gate_universal: torch.Tensor,
        u_gate_feats: torch.Tensor | None = None,
        roi_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode full 29-slot `v3.0` bank `[0..19 v2.2 | 20 U_GATE | 21..28 universal]` with independent dual gating."""
        bsz = int(hw_tf_feats.shape[0])
        g22 = v22_valid_gate.to(torch.float32).view(bsz, 1, 1).clamp(0.0, 1.0)

        if isinstance(v22_slot_tokens_or_feats, Mapping):
            v22_tokens = self.v22_tokenizer(
                gate_feats=v22_slot_tokens_or_feats["gate_feats"],
                cfo_feats=v22_slot_tokens_or_feats["cfo_feats"],
                gap_feats=v22_slot_tokens_or_feats["gap_feats"],
                slot_feats=v22_slot_tokens_or_feats["slot_feats"],
                edge12_feats=v22_slot_tokens_or_feats["edge12_feats"],
                wilson_feats=v22_slot_tokens_or_feats["wilson_feats"],
                valid_gate=v22_valid_gate,
            )
        else:
            raw_v22 = v22_slot_tokens_or_feats.to(torch.float32)
            if raw_v22.ndim != 3 or raw_v22.shape[1] != V22_NUM_SLOTS:
                raise ValueError(f"Expected v2.2 tokens [B, {V22_NUM_SLOTS}, D], got {tuple(raw_v22.shape)}")
            v22_gate = raw_v22[:, 0:1, :]
            v22_content = raw_v22[:, 1:, :]
            z_null_22 = self.v22_tokenizer.z_null_content.unsqueeze(0).expand(bsz, -1, -1)
            v22_tokens = torch.cat((v22_gate, g22 * v22_content + (1.0 - g22) * z_null_22), dim=1)

        if u_gate_feats is None:
            u_gate_in = torch.zeros((bsz, D_UGATE), dtype=torch.float32, device=hw_tf_feats.device)
            u_gate_in[:, 1] = valid_gate_universal.to(torch.float32).reshape(bsz)
        else:
            u_gate_in = u_gate_feats.to(torch.float32)
        h_u_gate = self.enc_u_gate(u_gate_in, self.role_embeddings[-1]).unsqueeze(1)  # [B, 1, D]

        univ_content = self._encode_universal_content(
            hw_tf_feats=hw_tf_feats,
            caf_feats=caf_feats,
            cum_feats=cum_feats,
            inst_feats=inst_feats,
            roi_feats=roi_feats,
            valid_gate_universal=valid_gate_universal,
            roi_valid_mask=roi_valid_mask,
        )
        return torch.cat((v22_tokens, h_u_gate, univ_content), dim=1)  # [B, 25 + K, D] = [B, 29, D]

    def forward(
        self,
        *,
        hw_tf_feats: torch.Tensor,
        caf_feats: torch.Tensor,
        cum_feats: torch.Tensor,
        inst_feats: torch.Tensor,
        roi_feats: torch.Tensor,
        valid_gate_universal: torch.Tensor,
        gate_feats: torch.Tensor | None = None,
        u_gate_feats: torch.Tensor | None = None,
        v22_slot_tokens_or_feats: torch.Tensor | Mapping[str, torch.Tensor] | None = None,
        v22_valid_gate: torch.Tensor | None = None,
        roi_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if v22_slot_tokens_or_feats is not None:
            if v22_valid_gate is None:
                v22_valid_gate = torch.zeros_like(valid_gate_universal)
            return self.forward_v30_full(
                v22_slot_tokens_or_feats=v22_slot_tokens_or_feats,
                hw_tf_feats=hw_tf_feats,
                caf_feats=caf_feats,
                cum_feats=cum_feats,
                inst_feats=inst_feats,
                roi_feats=roi_feats,
                v22_valid_gate=v22_valid_gate,
                valid_gate_universal=valid_gate_universal,
                u_gate_feats=u_gate_feats,
                roi_valid_mask=roi_valid_mask,
            )
        if gate_feats is None:
            bsz = int(hw_tf_feats.shape[0])
            gate_feats = torch.zeros((bsz, 6), dtype=torch.float32, device=hw_tf_feats.device)
            gate_feats[:, 4] = valid_gate_universal.to(torch.float32)
        return self.forward_v25_universal(
            gate_feats=gate_feats,
            hw_tf_feats=hw_tf_feats,
            caf_feats=caf_feats,
            cum_feats=cum_feats,
            inst_feats=inst_feats,
            roi_feats=roi_feats,
            valid_gate_universal=valid_gate_universal,
            roi_valid_mask=roi_valid_mask,
        )


# ---------------------------------------------------------------------------
# Diagnostic JSON Schema
# ---------------------------------------------------------------------------

@dataclass
class UniversalSlotDiagnosticFrame:
    """JSON-serializable diagnostic frame combining v2.2 telemetry, 6-family universal invariants, and ROIs."""

    info_gate_universal: str
    valid_gate_universal: float
    hard_abstain_universal: bool
    v22_telemetry: dict[str, Any] = field(default_factory=dict)
    hw_tf: dict[str, float] = field(default_factory=dict)
    caf: dict[str, float] = field(default_factory=dict)
    cum: dict[str, float] = field(default_factory=dict)
    inst: dict[str, float] = field(default_factory=dict)
    roi_boxes: list[dict[str, float]] = field(default_factory=list)
    ood_certificate: dict[str, Any] = field(default_factory=dict)
    sample_rate_hz: float | None = None
    capture_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)


__all__ = [
    "D_UGATE",
    "KNOWN8_PROTOCOLS",
    "Known8MahalanobisReference",
    "ROI_SLOT_NAMES",
    "TypedUniversalSlotTokenizer",
    "UNIVERSAL_GLOBAL_SLOT_NAMES",
    "U_GATE_ODD_MASK",
    "UniversalSlotDiagnosticFrame",
    "V25_KEY_ANCHORED_IQ_TEMPLATE",
    "V25_NUM_SLOTS",
    "V25_SLOT_SENTINELS",
    "V25_UNIVERSAL_ONLY_SLOT_NAMES",
    "V30_EXTRA_SENTINELS",
    "V30_KEY_ANCHORED_IQ_TEMPLATE",
    "V30_NUM_SLOTS",
    "V30_SLOT_NAMES",
    "V30_SLOT_SENTINELS",
    "build_v30_u_gate_feats",
    "calibrate_universal_family_stats",
    "compress_universal_features_for_v30",
    "roi_slot_names",
]
