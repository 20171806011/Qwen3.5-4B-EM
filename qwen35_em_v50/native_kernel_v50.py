"""Qwen3.5-4B-EM v5.0 GA Native Continuous-IQ Kernel (`EM_NATIVE_V5`).

Self-contained M1 module providing:
  1. `UMT-1` Physics Gates & v4.0 Isometry/Parity Primitives:
     - `STIRLING_T2`, `STIRLING_T4`, `STIRLING_T6`, `certify_quantization_cumulant_bounds`
     - `ValidGate`, `HardAbstainGuard` (`POWER_68` phase-erased & `NULL_68` zero-info controls)
     - `V40_KEY_ANCHORED_IQ_TEMPLATE` (33 slots) & `V50_KEY_ANCHORED_IQ_TEMPLATE` (37 slots)
     - Lazy PyTorch `NestedComplexStiefelPair`, `_TypedSlotHead`, `complex_stiefel_step_`
  2. `UMT-3` Multi-Scale Complex U(1) x R_+ x HW Equivariant Streaming GDN:
     - `StreamingGDNConfig`, `StreamingGDNState`, `MultiScaleComplexStreamingGDN` (NumPy, O(N) time, O(1) state)
     - `TorchMultiScaleComplexStreamingGDN` & `build_torch_streaming_gdn` (strict FP32 recurrent state,
       full parity with NumPy including `W_mlp1`/`W_mlp_g`/`W_mlp2`, `o_rms`, octave pooling,
       `sample_rate_hz` ZOH rescaling, `summary`, `sync_from_numpy`, and autograd)
  3. `UMT-3` Hardware-Deconfounded L0 Frontend:
     - `KNOWN_PROTOCOLS`, `L0_FEATURE_NAMES` (23 features), `HardwareImpairmentSpec`,
       `DeconfoundedL0Result`, `DeconfoundedL0Frontend`, `apply_hardware_impairments`,
       `synthesize_rf_protocol`, `extract_raw_fft_baseline`, `extract_naive_cumulants_baseline`
  4. `UMT-3` Differentiable O(N log N) Co-Channel Subspace Separator:
     - `CochannelSeparatorConfig`, `CochannelSeparationResult`, `CochannelSubspaceSeparator`
     - `differentiable_fresh_conjugate_forward`, `compute_separation_sir_db`, `compute_spectral_iou`
     - `TorchDifferentiableFreshSeparator` & `build_torch_cochannel_separator`
  5. `ZeroPerturbationTextGate` (NumPy & PyTorch) + `verify_bit_exact_identity`
  6. `R304-L2` `AdaptiveRereadController` (`RereadConfig`, `RereadDecision`)

Lazy-Torch Isolation:
  Top-level import of this module NEVER imports `torch`. PyTorch classes and builders
  are resolved lazily on first access via PEP 562 `__getattr__`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Iterable, Literal, Mapping, Sequence

import numpy as np

ARCH_TAG: str = "EM_NATIVE_V5"
OPERATOR_NAME: str = "MultiScaleComplexStreamingGDN-v5"

# Exact Stirling-Mobius cumulant amplification constants
STIRLING_T2: float = 2.0
STIRLING_T4: float = 26.0
STIRLING_T6: float = 1082.0

# Smallest active-power guard in float64: preserves exact R_+ homogeneity across
# >200 dB dynamic range while preventing 0/0 on exact silence.
_ACTIVE_POWER_FLOOR: float = 1e-240
_UNIT_NORM_FLOOR: float = 1e-30


# ===========================================================================
# 1. Slot Layouts (v2.2 -> v3.0 -> v4.0 33-Slot -> v5.0 37-Slot) & Parity Helpers
# ===========================================================================

DIRECTED_EDGES_12: tuple[tuple[str, int, int], ...] = (
    ("S0>S1", 0, 1),
    ("S0>S2", 0, 2),
    ("S0>S3", 0, 3),
    ("S1>S0", 1, 0),
    ("S1>S2", 1, 2),
    ("S1>S3", 1, 3),
    ("S2>S0", 2, 0),
    ("S2>S1", 2, 1),
    ("S2>S3", 2, 3),
    ("S3>S0", 3, 0),
    ("S3>S1", 3, 1),
    ("S3>S2", 3, 2),
)

V22_SLOT_NAMES: tuple[str, ...] = (
    "GATE",
    "CFO",
    "GAP",
    "S0",
    "S1",
    "S2",
    "S3",
    *(name for name, _, _ in DIRECTED_EDGES_12),
    "WILSON",
)
V22_NUM_SLOTS: int = len(V22_SLOT_NAMES)  # 20
V22_SLOT_SENTINELS: tuple[str, ...] = tuple(
    f"<<<EM_V22_SLOT_{k:02d}>>>" for k in range(V22_NUM_SLOTS)
)
V22_KEY_ANCHORED_IQ_TEMPLATE: str = (
    f"GATE:{V22_SLOT_SENTINELS[0]} CFO:{V22_SLOT_SENTINELS[1]} GAP:{V22_SLOT_SENTINELS[2]}\n"
    f"S0:{V22_SLOT_SENTINELS[3]} S1:{V22_SLOT_SENTINELS[4]} S2:{V22_SLOT_SENTINELS[5]} S3:{V22_SLOT_SENTINELS[6]}\n"
    + " ".join(f"{name}:{V22_SLOT_SENTINELS[7 + i]}" for i, (name, _, _) in enumerate(DIRECTED_EDGES_12[:6]))
    + "\n"
    + " ".join(f"{name}:{V22_SLOT_SENTINELS[13 + i]}" for i, (name, _, _) in enumerate(DIRECTED_EDGES_12[6:]))
    + f"\nWILSON:{V22_SLOT_SENTINELS[19]}"
)

UNIVERSAL_GLOBAL_SLOT_NAMES: tuple[str, ...] = ("HW_TF", "CAF", "CUM", "INST")
ROI_SLOT_NAMES: tuple[str, ...] = tuple(f"ROI_{k}" for k in range(4))
V30_SLOT_NAMES: tuple[str, ...] = (
    *V22_SLOT_NAMES,
    "U_GATE",
    *UNIVERSAL_GLOBAL_SLOT_NAMES,
    *ROI_SLOT_NAMES,
)
V30_NUM_SLOTS: int = len(V30_SLOT_NAMES)  # 29
V30_EXTRA_SENTINELS: tuple[str, ...] = tuple(
    f"<<<EM_V30_SLOT_{k:02d}>>>" for k in range(V22_NUM_SLOTS, V30_NUM_SLOTS)
)
V30_SLOT_SENTINELS: tuple[str, ...] = (*V22_SLOT_SENTINELS, *V30_EXTRA_SENTINELS)
V30_KEY_ANCHORED_IQ_TEMPLATE: str = (
    V22_KEY_ANCHORED_IQ_TEMPLATE
    + f"\nU_GATE:{V30_EXTRA_SENTINELS[0]} "
    + f"HW_TF:{V30_EXTRA_SENTINELS[1]} CAF:{V30_EXTRA_SENTINELS[2]} "
    + f"CUM:{V30_EXTRA_SENTINELS[3]} INST:{V30_EXTRA_SENTINELS[4]}\n"
    + " ".join(f"ROI_{k}:{V30_EXTRA_SENTINELS[5 + k]}" for k in range(4))
)

V40_EXTRA_SLOT_NAMES: tuple[str, ...] = ("STREAM_GDN", "DECONF_COH", "SEP_CERT", "CONF_CERT")
V40_SLOT_NAMES: tuple[str, ...] = (*V30_SLOT_NAMES, *V40_EXTRA_SLOT_NAMES)
V40_NUM_SLOTS: int = len(V40_SLOT_NAMES)  # 33
V40_EXTRA_SENTINELS: tuple[str, ...] = tuple(
    f"<<<EM_V40_SLOT_{k:02d}>>>" for k in range(V30_NUM_SLOTS, V40_NUM_SLOTS)
)
V40_SLOT_SENTINELS: tuple[str, ...] = (*V30_SLOT_SENTINELS, *V40_EXTRA_SENTINELS)
V40_KEY_ANCHORED_IQ_TEMPLATE: str = (
    V30_KEY_ANCHORED_IQ_TEMPLATE
    + f"\nSTREAM_GDN:{V40_EXTRA_SENTINELS[0]} "
    + f"DECONF_COH:{V40_EXTRA_SENTINELS[1]} "
    + f"SEP_CERT:{V40_EXTRA_SENTINELS[2]} "
    + f"CONF_CERT:{V40_EXTRA_SENTINELS[3]}"
)

V50_EXTRA_SLOT_NAMES: tuple[str, ...] = (
    "V50_STREAM_GDN",
    "V50_DECONF_L0",
    "V50_SEP_SUBSPACE",
    "V50_REREAD_CONF",
)
V50_SLOT_NAMES: tuple[str, ...] = (*V40_SLOT_NAMES, *V50_EXTRA_SLOT_NAMES)
V50_NUM_SLOTS: int = len(V50_SLOT_NAMES)  # 37
V50_EXTRA_SENTINELS: tuple[str, ...] = tuple(
    f"<<<EM_V50_SLOT_{k:02d}>>>" for k in range(V40_NUM_SLOTS, V50_NUM_SLOTS)
)
V50_SLOT_SENTINELS: tuple[str, ...] = (*V40_SLOT_SENTINELS, *V50_EXTRA_SENTINELS)
V50_KEY_ANCHORED_IQ_TEMPLATE: str = (
    V40_KEY_ANCHORED_IQ_TEMPLATE
    + f"\nV50_STREAM_GDN:{V50_EXTRA_SENTINELS[0]} "
    + f"V50_DECONF_L0:{V50_EXTRA_SENTINELS[1]} "
    + f"V50_SEP_SUBSPACE:{V50_EXTRA_SENTINELS[2]} "
    + f"V50_REREAD_CONF:{V50_EXTRA_SENTINELS[3]}"
)


def odd_mask_from_names(
    feature_names: Sequence[str],
    odd_names: Sequence[str] | set[str],
) -> tuple[bool, ...]:
    """Build deterministic boolean `odd_mask` tuple aligned with `feature_names`."""
    odd_set = set(odd_names)
    return tuple(name in odd_set for name in feature_names)


def apply_odd_parity_sign(
    x: np.ndarray,
    odd_mask: Sequence[bool],
    sign: float = -1.0,
) -> np.ndarray:
    """Apply sign flip strictly to odd-parity features while preserving even invariants."""
    arr = np.asarray(x, dtype=np.float64).copy()
    om = np.asarray([bool(v) for v in odd_mask], dtype=bool)
    if arr.shape[-1] != om.size:
        raise ValueError(f"Expected last dim {om.size}, got {arr.shape[-1]}")
    if sign < 0.0:
        arr[..., om] = -arr[..., om]
    return arr


# ===========================================================================
# 2. UMT-1 Anti-Shortcut ValidGate / HardAbstainGuard & Quantization Bounds
# ===========================================================================

@dataclass(frozen=True)
class ValidGateDecision:
    """UMT-1 physics conservation & anti-shortcut gate output."""

    valid_gate: float
    decision: Literal["VALID", "ABSTAIN_NO_INFO"]
    abstention_reason: str | None
    control_mode: str
    raw_rms: float
    is_phase_erased: bool
    is_null_capture: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ValidGate:
    """UMT-1 anti-shortcut physics conservation gate (`POWER_68` & `NULL_68`)."""

    def __init__(
        self,
        *,
        null_rms_floor: float = 1e-9,
        low_snr_floor_db: float = -8.0,
        min_coherence_floor: float = 0.08,
    ) -> None:
        self.null_rms_floor = float(null_rms_floor)
        self.low_snr_floor_db = float(low_snr_floor_db)
        self.min_coherence_floor = float(min_coherence_floor)

    @staticmethod
    def _to_complex_1d(iq: np.ndarray) -> np.ndarray:
        arr = np.asarray(iq)
        if np.iscomplexobj(arr):
            return arr.astype(np.complex128, copy=False).reshape(-1)
        if arr.ndim >= 1 and arr.shape[-1] == 2:
            return (arr[..., 0].astype(np.float64) + 1j * arr[..., 1].astype(np.float64)).reshape(-1)
        return arr.astype(np.complex128, copy=False).reshape(-1)

    def evaluate(
        self,
        iq: np.ndarray,
        *,
        control_mode: Literal["full", "power_only", "null"] = "full",
        snr_db: float | None = None,
        coherence_score: float | None = None,
        phase_erased: bool | None = None,
    ) -> ValidGateDecision:
        x = self._to_complex_1d(iq)
        if x.size == 0:
            return ValidGateDecision(
                valid_gate=0.0,
                decision="ABSTAIN_NO_INFO",
                abstention_reason="EMPTY_CAPTURE_NULL",
                control_mode=str(control_mode),
                raw_rms=0.0,
                is_phase_erased=False,
                is_null_capture=True,
            )

        if not (np.all(np.isfinite(x.real)) and np.all(np.isfinite(x.imag))):
            return ValidGateDecision(
                valid_gate=0.0,
                decision="ABSTAIN_NO_INFO",
                abstention_reason="NON_FINITE_IQ_SAMPLES",
                control_mode=str(control_mode),
                raw_rms=0.0,
                is_phase_erased=False,
                is_null_capture=True,
            )

        raw_rms = float(math.sqrt(max(0.0, float(np.mean(x.real ** 2 + x.imag ** 2)))))

        if control_mode == "null":
            return ValidGateDecision(
                valid_gate=0.0,
                decision="ABSTAIN_NO_INFO",
                abstention_reason="NULL_68_ZERO_INFORMATION_CONTROL",
                control_mode=str(control_mode),
                raw_rms=raw_rms,
                is_phase_erased=False,
                is_null_capture=True,
            )

        # Detect phase-stripped magnitude-only captures (`x -> |x|`) without
        # misclassifying genuine zero-CFO bipolar BPSK (`min(real) < 0`).
        auto_phase_erased = (
            raw_rms > self.null_rms_floor
            and float(np.max(np.abs(x.imag))) <= 1e-12 * max(1.0, raw_rms)
            and float(np.min(x.real)) >= -1e-12 * max(1.0, raw_rms)
        )
        is_phase_erased = bool(
            control_mode == "power_only" or phase_erased is True or auto_phase_erased
        )
        if is_phase_erased:
            return ValidGateDecision(
                valid_gate=0.0,
                decision="ABSTAIN_NO_INFO",
                abstention_reason="PHASE_STRIPPED_POWER_ONLY_CONTROL",
                control_mode=str(control_mode),
                raw_rms=raw_rms,
                is_phase_erased=True,
                is_null_capture=False,
            )

        if raw_rms <= self.null_rms_floor:
            return ValidGateDecision(
                valid_gate=0.0,
                decision="ABSTAIN_NO_INFO",
                abstention_reason="NULL_68_ZERO_ENERGY_CAPTURE",
                control_mode=str(control_mode),
                raw_rms=raw_rms,
                is_phase_erased=False,
                is_null_capture=True,
            )

        # Check signal variance (pure constant DC has zero modulation information)
        x_ac = x - np.mean(x)
        ac_rms = float(math.sqrt(max(0.0, float(np.mean(x_ac.real ** 2 + x_ac.imag ** 2)))))
        if ac_rms <= self.null_rms_floor:
            return ValidGateDecision(
                valid_gate=0.0,
                decision="ABSTAIN_NO_INFO",
                abstention_reason="NULL_68_CONSTANT_DC_CAPTURE",
                control_mode=str(control_mode),
                raw_rms=raw_rms,
                is_phase_erased=False,
                is_null_capture=True,
            )

        # Check coherence floor for pure noise captures when SNR and coherence indicate no signal
        if snr_db is not None and float(snr_db) < self.low_snr_floor_db:
            coh_ok = coherence_score is not None and float(coherence_score) >= self.min_coherence_floor
            if not coh_ok:
                return ValidGateDecision(
                    valid_gate=0.0,
                    decision="ABSTAIN_NO_INFO",
                    abstention_reason="NULL_68_BELOW_PHYSICAL_COHERENCE_FLOOR",
                    control_mode=str(control_mode),
                    raw_rms=raw_rms,
                    is_phase_erased=False,
                    is_null_capture=True,
                )

        return ValidGateDecision(
            valid_gate=1.0,
            decision="VALID",
            abstention_reason=None,
            control_mode=str(control_mode),
            raw_rms=raw_rms,
            is_phase_erased=False,
            is_null_capture=False,
        )


class HardAbstainGuard(ValidGate):
    """Hard abstention guard enforcing `ValidGate` + cyclostationary noise-floor check."""

    def guard(
        self,
        iq: np.ndarray,
        *,
        control_mode: Literal["full", "power_only", "null"] = "full",
        l0_result: DeconfoundedL0Result | None = None,
        phase_erased: bool | None = None,
    ) -> ValidGateDecision:
        snr_db: float | None = None
        coh_score: float | None = None
        if l0_result is not None:
            snr_db = float(l0_result.estimated_snr_db)
            fmap = l0_result.feature_map
            coh_score = max(
                float(fmap.get("scf_nonconj_peak", 0.0)),
                float(fmap.get("scf_conj_excess", 0.0)),
                float(fmap.get("cyc_m20_norm", 0.0)),
                float(fmap.get("cyc_m40_norm", 0.0)),
                float(fmap.get("chirp_dechirp_tau8", 0.0)),
                float(fmap.get("ofdm_cp_corr_peak", 0.0)),
            )
        return self.evaluate(
            iq,
            control_mode=control_mode,
            snr_db=snr_db,
            coherence_score=coh_score,
            phase_erased=phase_erased,
        )


def estimate_effective_quantization_proxy(iq_1d: np.ndarray) -> dict[str, float]:
    """Observable finite-record quantization proxy (strictly R_+ scale-invariant)."""
    re = np.asarray(iq_1d.real, dtype=np.float64)
    im = np.asarray(iq_1d.imag, dtype=np.float64)
    mag = np.sqrt(re * re + im * im)
    q_max = float(np.max(mag)) if mag.size else 0.0
    if q_max <= 1e-12:
        return {
            "Q": 0.0,
            "delta_step": 0.0,
            "delta_over_q": 0.0,
            "eff_bits": 0.0,
            "overload_frac": 0.0,
        }

    vals = np.concatenate([re / q_max, im / q_max])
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
            delta_norm = float(np.percentile(pos_diffs, 10))
            if n_uniq > 6000:
                delta_norm = min(delta_norm, 2.0 ** -20)

    eff_bits = float(np.clip(math.log2(max(2.0 / max(delta_norm, 1e-7), 1.0)), 1.0, 24.0))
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
        "Q": q_max,
        "delta_step": delta_norm * q_max,
        "delta_over_q": delta_norm,
        "eff_bits": eff_bits,
        "overload_frac": float(min(overload_excess * 10.0, 1.0)),
    }


def certify_quantization_cumulant_bounds(
    iq_1d: np.ndarray | None = None,
    *,
    delta_step: float | None = None,
    bits: int | None = None,
    signal_rms: float | None = None,
    tol_c4: float = 0.25,
    tol_c6: float = 1.0,
) -> dict[str, Any]:
    """Exact Stirling-Mobius (`T2=2, T4=26, T6=1082`) quantization cumulant perturbation certificate."""
    if iq_1d is None:
        b_eff = float(max(1, int(bits) if bits is not None else 8))
        q_max = 1.0
        rms = float(signal_rms if signal_rms is not None else 0.35)
        step = float(delta_step) if delta_step is not None else (2.0 * q_max) / (2.0 ** b_eff)
        eps = (step / max(q_max, 1e-12)) / math.sqrt(2.0)
        p2 = max(rms * rms, 1e-12)
        c42_hat = 1.0 * (p2 ** 2)
        c63_hat = 4.0 * (p2 ** 3)
        b2 = STIRLING_T2 * ((1.0 + eps) ** 2 - 1.0)
        b4 = STIRLING_T4 * ((1.0 + eps) ** 4 - 1.0)
        b6 = STIRLING_T6 * ((1.0 + eps) ** 6 - 1.0)
        m_denom = p2 - b2
        if m_denom <= 1e-12:
            b4_bound = 1e6
            b6_bound = 1e6
            cert_c4_ok = False
            cert_c6_ok = False
        else:
            b4_bound = b4 / (m_denom ** 2) + c42_hat * 2.0 * b2 / (m_denom ** 3)
            b6_bound = b6 / (m_denom ** 3) + c63_hat * 3.0 * b2 / (m_denom ** 4)
            cert_c4_ok = bool(b4_bound <= tol_c4)
            cert_c6_ok = bool(b6_bound <= tol_c6)
        w_cum4 = float(1.0 / (1.0 + (min(b4_bound, 1e4) / max(tol_c4, 1e-6)) ** 2))
        w_cum6 = float(1.0 / (1.0 + (min(b6_bound, 1e4) / max(tol_c6, 1e-6)) ** 2))
        return {
            "Q": q_max,
            "delta_step": step,
            "delta_over_q": step / q_max,
            "eff_bits": b_eff,
            "overload_frac": 0.0,
            "P_hat": p2,
            "b2": b2,
            "b4": b4,
            "b6": b6,
            "B4": float(b4_bound),
            "B6": float(b6_bound),
            "cert_c4_ok": cert_c4_ok,
            "cert_c6_ok": cert_c6_ok,
            "w_cum4": w_cum4,
            "w_cum6": w_cum6,
        }

    z = np.asarray(iq_1d, dtype=np.complex128).reshape(-1)
    z = z - np.mean(z)
    prox = estimate_effective_quantization_proxy(z)
    q_max = prox["Q"]
    if q_max <= 1e-12:
        return {
            **prox,
            "P_hat": 0.0,
            "b2": 0.0,
            "b4": 0.0,
            "b6": 0.0,
            "B4": 1e6,
            "B6": 1e6,
            "cert_c4_ok": False,
            "cert_c6_ok": False,
            "w_cum4": 0.0,
            "w_cum6": 0.0,
        }

    step = float(delta_step) if delta_step is not None else prox["delta_step"]
    zn = z / q_max
    eps = (step / q_max) / math.sqrt(2.0)

    p2 = float(np.mean(np.abs(zn) ** 2))
    m42 = float(np.mean(np.abs(zn) ** 4))
    c20 = complex(np.mean(zn ** 2))
    c42_hat = abs(m42 - abs(c20) ** 2 - 2.0 * p2 * p2)
    m63 = float(np.mean(np.abs(zn) ** 6))
    c63_hat = abs(m63 - 9.0 * m42 * p2 + 12.0 * (p2 ** 3))

    b2 = STIRLING_T2 * ((1.0 + eps) ** 2 - 1.0)
    b4 = STIRLING_T4 * ((1.0 + eps) ** 4 - 1.0)
    b6 = STIRLING_T6 * ((1.0 + eps) ** 6 - 1.0)

    m_denom = p2 - b2
    if m_denom <= 1e-12 or (delta_step is None and prox["overload_frac"] > 0.25):
        b4_bound = 1e6
        b6_bound = 1e6
        cert_c4_ok = False
        cert_c6_ok = False
    else:
        b4_bound = b4 / (m_denom ** 2) + c42_hat * 2.0 * b2 / (m_denom ** 3)
        b6_bound = b6 / (m_denom ** 3) + c63_hat * 3.0 * b2 / (m_denom ** 4)
        cert_c4_ok = bool(b4_bound <= tol_c4)
        cert_c6_ok = bool(b6_bound <= tol_c6)

    clip_pen = max(0.0, 1.0 - prox["overload_frac"])
    w_cum4 = float(clip_pen / (1.0 + (min(b4_bound, 1e4) / max(tol_c4, 1e-6)) ** 2))
    w_cum6 = float(clip_pen / (1.0 + (min(b6_bound, 1e4) / max(tol_c6, 1e-6)) ** 2))

    return {
        **prox,
        "P_hat": p2 * (q_max * q_max),
        "b2": b2,
        "b4": b4,
        "b6": b6,
        "B4": float(b4_bound),
        "B6": float(b6_bound),
        "cert_c4_ok": cert_c4_ok,
        "cert_c6_ok": cert_c6_ok,
        "w_cum4": w_cum4,
        "w_cum6": w_cum6,
    }


# ===========================================================================
# 3. UMT-3 Multi-Scale Complex U(1) x R_+ x HW Streaming GDN + ZeroPerturbationGate
# ===========================================================================

def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 30.0, x, np.log1p(np.exp(np.clip(x, -40.0, 30.0))))


def _causal_iir_scalar(x: np.ndarray, lam: float, prev: float) -> tuple[np.ndarray, float]:
    """Exact scalar causal IIR: y[n] = lam * y[n-1] + (1 - lam) * x[n]."""
    n = int(x.shape[0])
    out = np.empty(n, dtype=np.float64)
    a = float(lam)
    b = 1.0 - a
    acc = float(prev)
    block = 64
    if n <= 128:
        for i in range(n):
            acc = a * acc + b * float(x[i])
            out[i] = acc
        return out, acc

    idx = np.arange(block, dtype=np.float64)
    pows = a ** (idx + 1.0)
    diff = idx[:, None] - idx[None, :]
    mat = np.where(diff >= 0, b * (a ** np.maximum(diff, 0.0)), 0.0)

    pos = 0
    while pos + block <= n:
        xb = x[pos : pos + block]
        yb = acc * pows + mat @ xb
        out[pos : pos + block] = yb
        acc = float(yb[-1])
        pos += block
    for i in range(pos, n):
        acc = a * acc + b * float(x[i])
        out[i] = acc
    return out, acc


def _causal_iir_complex(x: np.ndarray, lam: float, prev: complex) -> tuple[np.ndarray, complex]:
    """Exact complex causal IIR: y[n] = lam * y[n-1] + (1 - lam) * x[n]."""
    re_out, re_last = _causal_iir_scalar(x.real, lam, float(prev.real))
    im_out, im_last = _causal_iir_scalar(x.imag, lam, float(prev.imag))
    return re_out + 1j * im_out, complex(re_last, im_last)


def verify_bit_exact_identity(a: Any, b: Any) -> dict[str, Any]:
    """Verify strict IEEE-754 / BFloat16 bit-for-bit identity between two NumPy arrays or Tensor-like objects."""
    def _to_raw_and_val(x: Any) -> tuple[np.ndarray, np.ndarray, str, tuple[int, ...]]:
        if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
            dt_str = str(getattr(x, "dtype", ""))
            xc = x.detach().contiguous().cpu()
            if dt_str == "torch.bfloat16":
                import torch as _torch
                raw_u8 = np.ascontiguousarray(xc.view(_torch.uint16).numpy()).view(np.uint8).reshape(-1)
                val_arr = np.ascontiguousarray(xc.float().numpy())
                return raw_u8, val_arr, dt_str, tuple(xc.shape)
            arr = np.ascontiguousarray(xc.numpy())
            return arr.view(np.uint8).reshape(-1), arr, str(arr.dtype), tuple(arr.shape)
        arr = np.ascontiguousarray(x)
        return arr.view(np.uint8).reshape(-1), arr, str(arr.dtype), tuple(arr.shape)

    bytes_a, arr_a, dtype_a, shape_a = _to_raw_and_val(a)
    bytes_b, arr_b, dtype_b, shape_b = _to_raw_and_val(b)

    if shape_a != shape_b or dtype_a != dtype_b:
        return {
            "bit_exact": False,
            "byte_equal_diff": 1.0,
            "max_abs_diff": float("inf"),
            "shape_match": shape_a == shape_b,
            "dtype_match": dtype_a == dtype_b,
        }
    diff_bytes = int(np.count_nonzero(bytes_a != bytes_b))
    byte_diff_ratio = float(diff_bytes) / float(max(1, bytes_a.size))
    if np.iscomplexobj(arr_a):
        max_abs = float(np.max(np.abs(arr_a - arr_b))) if arr_a.size > 0 else 0.0
    else:
        with np.errstate(invalid="ignore"):
            finite_mask = np.isfinite(arr_a) & np.isfinite(arr_b)
            if np.any(finite_mask):
                max_abs = float(np.max(np.abs(arr_a[finite_mask] - arr_b[finite_mask])))
            else:
                max_abs = 0.0 if diff_bytes == 0 else float("inf")
    return {
        "bit_exact": diff_bytes == 0,
        "byte_equal_diff": 0.0 if diff_bytes == 0 else byte_diff_ratio,
        "differing_bytes": diff_bytes,
        "total_bytes": int(bytes_a.size),
        "max_abs_diff": max_abs,
    }


@dataclass(frozen=True)
class StreamingGDNConfig:
    """Configuration for Multi-Scale Complex U(1) x R_+ x HW Equivariant Streaming GDN."""

    input_channels: int = 1
    num_layers: int = 8
    hidden_dim: int = 32
    num_heads: int = 4
    head_dim: int = 8
    max_lag: int = 4
    scales: tuple[float, ...] = (4.0, 16.0, 64.0, 256.0)
    agc_tau: float = 32.0
    cfo_tau: float = 16.0
    ref_sample_rate_hz: float = 1.0
    residual_scale: float = 0.25
    seed: int = 20261229
    arch_tag: str = ARCH_TAG

    def __post_init__(self) -> None:
        if self.input_channels <= 0:
            raise ValueError(f"input_channels must be positive, got {self.input_channels}")
        if not (1 <= self.num_layers <= 16):
            raise ValueError(f"num_layers must be in [1, 16], got {self.num_layers}")
        if self.hidden_dim <= 0 or self.num_heads <= 0 or self.head_dim <= 0:
            raise ValueError("hidden_dim, num_heads, head_dim must be positive")
        if self.num_heads * self.head_dim != self.hidden_dim:
            raise ValueError(
                f"Expected num_heads * head_dim == hidden_dim, got "
                f"{self.num_heads} * {self.head_dim} != {self.hidden_dim}"
            )
        if len(self.scales) != self.num_heads:
            raise ValueError(
                f"Expected len(scales) == num_heads ({self.num_heads}), got {len(self.scales)}"
            )
        if any(s <= 0.0 for s in self.scales):
            raise ValueError(f"All scales must be positive, got {self.scales}")
        if self.max_lag < 1:
            raise ValueError(f"max_lag must be >= 1, got {self.max_lag}")
        if self.agc_tau <= 0.0 or self.cfo_tau <= 0.0 or self.ref_sample_rate_hz <= 0.0:
            raise ValueError("agc_tau, cfo_tau, and ref_sample_rate_hz must be positive")


@dataclass
class StreamingGDNState:
    """Strictly O(1)-memory streaming state across arbitrary sequence lengths N."""

    agc_power: float
    agc_weight: float
    cfo_r1: complex
    cfo_weight: float
    prev_x_norm: np.ndarray
    prev_z_layers: list[np.ndarray]
    S_layers: list[np.ndarray]
    samples_processed: int = 0
    inv_mean_acc: np.ndarray | None = None
    inv_sq_acc: np.ndarray | None = None
    inv_max_acc: np.ndarray | None = None

    def state_bytes(self) -> int:
        total = 64
        total += int(self.prev_x_norm.nbytes)
        total += sum(int(arr.nbytes) for arr in self.prev_z_layers)
        total += sum(int(arr.nbytes) for arr in self.S_layers)
        if self.inv_mean_acc is not None:
            total += int(self.inv_mean_acc.nbytes)
        if self.inv_sq_acc is not None:
            total += int(self.inv_sq_acc.nbytes)
        if self.inv_max_acc is not None:
            total += int(self.inv_max_acc.nbytes)
        return total

    def copy(self) -> StreamingGDNState:
        return StreamingGDNState(
            agc_power=float(self.agc_power),
            agc_weight=float(self.agc_weight),
            cfo_r1=complex(self.cfo_r1),
            cfo_weight=float(self.cfo_weight),
            prev_x_norm=self.prev_x_norm.copy(),
            prev_z_layers=[arr.copy() for arr in self.prev_z_layers],
            S_layers=[arr.copy() for arr in self.S_layers],
            samples_processed=int(self.samples_processed),
            inv_mean_acc=None if self.inv_mean_acc is None else self.inv_mean_acc.copy(),
            inv_sq_acc=None if self.inv_sq_acc is None else self.inv_sq_acc.copy(),
            inv_max_acc=None if self.inv_max_acc is None else self.inv_max_acc.copy(),
        )


@dataclass
class _ComplexGDNLayerParams:
    """Parameters for a single gauge-covariant multi-scale complex GDN layer."""

    w_alpha: np.ndarray
    b_alpha: np.ndarray
    w_beta: np.ndarray
    b_beta: np.ndarray
    W_k: np.ndarray
    W_q: np.ndarray
    W_v: np.ndarray
    W_g: np.ndarray
    W_o: np.ndarray
    W_mlp1: np.ndarray
    W_mlp_g: np.ndarray
    W_mlp2: np.ndarray


class ZeroPerturbationTextGate:
    """Strict Zero Plain-Text Perturbation Gate (NumPy)."""

    def __init__(
        self,
        text_dim: int = 64,
        iq_dim: int = 64,
        *,
        gate_init: float = 0.0,
        seed: int = 20261229,
    ) -> None:
        self.text_dim = int(text_dim)
        self.iq_dim = int(iq_dim)
        rng = np.random.default_rng(seed)
        scale = 1.0 / math.sqrt(float(max(1, iq_dim)))
        self.proj = (rng.standard_normal((self.iq_dim, self.text_dim)) * scale).astype(np.float32)
        self.gate_scalar = float(gate_init)

    def __call__(
        self,
        hidden_states: Any,
        iq_features: Any | None = None,
        *,
        iq_present: bool = False,
        sig_mask: Any | None = None,
    ) -> Any:
        return self.apply(
            hidden_states,
            iq_features,
            iq_present=iq_present,
            sig_mask=sig_mask,
        )

    def apply(
        self,
        hidden_states: Any,
        iq_features: Any | None = None,
        *,
        iq_present: bool = False,
        sig_mask: Any | None = None,
    ) -> Any:
        if (not iq_present) or (iq_features is None) or (self.gate_scalar == 0.0):
            return hidden_states

        feats = np.asarray(iq_features, dtype=np.float32)
        if feats.shape[-1] != self.iq_dim:
            raise ValueError(
                f"Expected iq_features last dim {self.iq_dim}, got {feats.shape[-1]}"
            )
        delta = (feats @ self.proj) * np.float32(self.gate_scalar)
        while delta.ndim < hidden_states.ndim:
            delta = np.expand_dims(delta, axis=0)
        if sig_mask is not None:
            mask = np.asarray(sig_mask, dtype=bool)
            out = hidden_states.copy()
            out[mask] = out[mask] + delta.astype(hidden_states.dtype, copy=False)
            return out
        return (hidden_states + delta.astype(hidden_states.dtype, copy=False)).astype(
            hidden_states.dtype, copy=False
        )


class MultiScaleComplexStreamingGDN:
    """Multi-Layer (L0-L7) Complex U(1) x R_+ x HW Equivariant Streaming GDN Operator."""

    arch_tag: str = ARCH_TAG
    operator_name: str = OPERATOR_NAME

    def __init__(self, config: StreamingGDNConfig | None = None) -> None:
        self.config = config if config is not None else StreamingGDNConfig()
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)

        self.in_inv_dim = cfg.input_channels * (1 + 2 * cfg.max_lag)
        self.layer_inv_dim = self.in_inv_dim + 3 * cfg.hidden_dim
        # Output invariant readout dimension: |z_L| (D) + cyclic neighbor Hermitian Re/Im (2 * D)
        self.out_inv_dim = 3 * cfg.hidden_dim

        s_in = 1.0 / math.sqrt(2.0 * cfg.input_channels)
        self.W_in = (
            rng.standard_normal((cfg.hidden_dim, cfg.input_channels))
            + 1j * rng.standard_normal((cfg.hidden_dim, cfg.input_channels))
        ) * s_in

        self.layers: list[_ComplexGDNLayerParams] = []
        f_dim = self.layer_inv_dim
        h_cnt = cfg.num_heads
        d_k = cfg.head_dim
        d_v = cfg.head_dim
        d_hid = cfg.hidden_dim

        for _ in range(cfg.num_layers):
            w_alpha = rng.standard_normal((h_cnt, f_dim)) * (0.15 / math.sqrt(f_dim))
            b_alpha = np.zeros(h_cnt, dtype=np.float64)
            w_beta = rng.standard_normal((h_cnt, f_dim)) * (0.15 / math.sqrt(f_dim))
            b_beta = np.full(h_cnt, -0.5, dtype=np.float64)
            W_k = (
                rng.standard_normal((h_cnt, d_k, f_dim))
                + 1j * rng.standard_normal((h_cnt, d_k, f_dim))
            ) / math.sqrt(2.0 * f_dim)
            W_q = (
                rng.standard_normal((h_cnt, d_k, f_dim))
                + 1j * rng.standard_normal((h_cnt, d_k, f_dim))
            ) / math.sqrt(2.0 * f_dim)
            W_v = (
                rng.standard_normal((h_cnt, d_v, d_hid))
                + 1j * rng.standard_normal((h_cnt, d_v, d_hid))
            ) / math.sqrt(2.0 * d_hid)
            W_g = rng.standard_normal((h_cnt, d_v, f_dim)) / math.sqrt(f_dim)
            W_o = (
                rng.standard_normal((d_hid, d_hid)) + 1j * rng.standard_normal((d_hid, d_hid))
            ) / math.sqrt(2.0 * d_hid)
            W_mlp1 = (
                rng.standard_normal((d_hid, d_hid)) + 1j * rng.standard_normal((d_hid, d_hid))
            ) / math.sqrt(2.0 * d_hid)
            W_mlp_g = rng.standard_normal((d_hid, f_dim)) / math.sqrt(f_dim)
            W_mlp2 = (
                rng.standard_normal((d_hid, d_hid)) + 1j * rng.standard_normal((d_hid, d_hid))
            ) / math.sqrt(2.0 * d_hid)
            self.layers.append(
                _ComplexGDNLayerParams(
                    w_alpha=w_alpha,
                    b_alpha=b_alpha,
                    w_beta=w_beta,
                    b_beta=b_beta,
                    W_k=W_k,
                    W_q=W_q,
                    W_v=W_v,
                    W_g=W_g,
                    W_o=W_o,
                    W_mlp1=W_mlp1,
                    W_mlp_g=W_mlp_g,
                    W_mlp2=W_mlp2,
                )
            )

    def init_state(self) -> StreamingGDNState:
        cfg = self.config
        return StreamingGDNState(
            agc_power=0.0,
            agc_weight=0.0,
            cfo_r1=0.0 + 0.0j,
            cfo_weight=0.0,
            prev_x_norm=np.zeros((cfg.max_lag, cfg.input_channels), dtype=np.complex128),
            prev_z_layers=[
                np.zeros((cfg.hidden_dim,), dtype=np.complex128) for _ in range(cfg.num_layers)
            ],
            S_layers=[
                np.zeros((cfg.num_heads, cfg.head_dim, cfg.head_dim), dtype=np.complex128)
                for _ in range(cfg.num_layers)
            ],
            samples_processed=0,
            inv_mean_acc=np.zeros((self.out_inv_dim,), dtype=np.float64),
            inv_sq_acc=np.zeros((self.out_inv_dim,), dtype=np.float64),
            inv_max_acc=np.full((self.out_inv_dim,), -np.inf, dtype=np.float64),
        )

    def _normalize_input_array(self, iq: np.ndarray) -> np.ndarray:
        arr = np.asarray(iq)
        if np.iscomplexobj(arr):
            x = arr.astype(np.complex128, copy=False)
        elif arr.ndim >= 1 and arr.shape[-1] == 2:
            x = arr[..., 0].astype(np.float64) + 1j * arr[..., 1].astype(np.float64)
        else:
            raise ValueError(
                f"Expected complex array or (..., 2) I/Q array, got shape={arr.shape}, dtype={arr.dtype}"
            )
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or x.shape[1] != self.config.input_channels:
            raise ValueError(
                f"Expected shape [N, {self.config.input_channels}], got {x.shape}"
            )
        if not (np.all(np.isfinite(x.real)) and np.all(np.isfinite(x.imag))):
            raise ValueError("Input I/Q sequence contains NaN or Inf")
        return x

    def forward_chunk(
        self,
        iq_chunk: np.ndarray,
        *,
        state: StreamingGDNState | None = None,
        sample_rate_hz: float | None = None,
        return_sequences: bool = True,
    ) -> dict[str, Any]:
        cfg = self.config
        x = self._normalize_input_array(iq_chunk)
        n_len = int(x.shape[0])
        st = self.init_state() if state is None else state

        if n_len == 0:
            empty_z = np.zeros((0, cfg.hidden_dim), dtype=np.complex128)
            empty_y = np.zeros((0, self.out_inv_dim), dtype=np.float64)
            return {
                "z_equiv": empty_z if return_sequences else None,
                "y_inv": empty_y if return_sequences else None,
                "u_hat": np.zeros((0,), dtype=np.complex128) if return_sequences else None,
                "state": st,
                "summary": self.extract_state_summary(st),
            }

        rate_scale = (
            float(sample_rate_hz) / float(cfg.ref_sample_rate_hz)
            if sample_rate_hz is not None and sample_rate_hz > 0.0
            else 1.0
        )

        # 1. Bias-free causal running RMS normalization + phase-preserving radial soft-limiter
        #    (strictly U(1) x R_+ x HW equivariant; prevents impulsive burst overshoot > 6x RMS)
        lam_agc = math.exp(-1.0 / max(cfg.agc_tau * rate_scale, 1e-6))
        inst_pow = np.sum(x.real * x.real + x.imag * x.imag, axis=1)
        p_raw, new_agc_p = _causal_iir_scalar(inst_pow, lam_agc, st.agc_power)
        w_raw, new_agc_w = _causal_iir_scalar(
            np.ones(n_len, dtype=np.float64), lam_agc, st.agc_weight
        )
        p_unbiased = p_raw / np.maximum(w_raw, 1e-30)
        active = p_unbiased > _ACTIVE_POWER_FLOOR
        inv_rms = np.where(active, 1.0 / np.sqrt(np.where(active, p_unbiased, 1.0)), 0.0)
        x_norm = x * inv_rms[:, None]
        x_pow_n = np.sum(x_norm.real * x_norm.real + x_norm.imag * x_norm.imag, axis=1, keepdims=True)
        x_norm = x_norm / np.sqrt(1.0 + x_pow_n / 36.0)

        # 2. Causal gauge connection u_hat[n]
        x_ext = np.concatenate([st.prev_x_norm, x_norm], axis=0)
        new_prev_x = x_ext[-cfg.max_lag :].copy()

        x_lag1 = x_ext[cfg.max_lag - 1 : cfg.max_lag - 1 + n_len]
        prod_lag1 = np.sum(x_norm * np.conj(x_lag1), axis=1)
        lam_cfo = math.exp(-1.0 / max(cfg.cfo_tau * rate_scale, 1e-6))
        r1_seq, new_cfo_r1 = _causal_iir_complex(prod_lag1, lam_cfo, st.cfo_r1)
        _, new_cfo_w = _causal_iir_scalar(
            np.ones(n_len, dtype=np.float64), lam_cfo, st.cfo_weight
        )

        r1_abs = np.abs(r1_seq)
        u_hat = np.where(
            r1_abs > _UNIT_NORM_FLOOR,
            r1_seq / np.where(r1_abs > _UNIT_NORM_FLOOR, r1_abs, 1.0),
            1.0 + 0.0j,
        )
        u_conj = np.conj(u_hat)

        # 3. Local differential invariant features f_in (smoothly compressed via asinh)
        inv_parts: list[np.ndarray] = [np.abs(x_norm)]
        u_conj_pow = np.ones(n_len, dtype=np.complex128)
        for lag in range(1, cfg.max_lag + 1):
            u_conj_pow = u_conj_pow * u_conj
            x_prev_k = x_ext[cfg.max_lag - lag : cfg.max_lag - lag + n_len]
            g_k = (x_norm * np.conj(x_prev_k)) * u_conj_pow[:, None]
            inv_parts.append(g_k.real)
            inv_parts.append(g_k.imag)
        f_in = np.arcsinh(np.concatenate(inv_parts, axis=1))

        # 4. Bias-free complex lift
        z = x_norm @ self.W_in.T

        # 5. L0..L_{num_layers-1} multi-scale complex GDN layers (exact Chunk-Parallel, bounded gates)
        base_taus = np.asarray(cfg.scales, dtype=np.float64) * rate_scale
        eta = float(cfg.residual_scale)
        h_cnt = cfg.num_heads
        d_k = cfg.head_dim
        d_v = cfg.head_dim

        def _bounded_silu_np(u: np.ndarray) -> np.ndarray:
            return _silu(4.0 * np.tanh(u * 0.25))

        def _cmatmul_rc(a_real: np.ndarray, b_cplx_t: np.ndarray) -> np.ndarray:
            return (a_real @ b_cplx_t.real) + 1j * (a_real @ b_cplx_t.imag)

        def _cmatmul_cc(a_cplx: np.ndarray, b_cplx_t: np.ndarray) -> np.ndarray:
            ar, ai = a_cplx.real, a_cplx.imag
            br, bi = b_cplx_t.real, b_cplx_t.imag
            return (ar @ br - ai @ bi) + 1j * (ar @ bi + ai @ br)

        chunk_sz = 16
        macro_chunks = 256  # 4096 samples/macro-batch -> <4 MB peak RAM even for N=1e7
        tril_full = np.tril(np.ones((chunk_sz, chunk_sz), dtype=bool))
        strict_full = np.tril(np.ones((chunk_sz, chunk_sz), dtype=bool), k=-1)
        eye_full = np.eye(chunk_sz, dtype=np.complex128)
        eye_d = np.eye(d_k, dtype=np.complex128)

        new_prev_z: list[np.ndarray] = []
        new_S_layers: list[np.ndarray] = []
        last_head_mags: np.ndarray | None = None

        for layer_idx, lp in enumerate(self.layers):
            prev_z = st.prev_z_layers[layer_idx]
            z_prev_seq = np.empty_like(z)
            z_prev_seq[0] = prev_z
            if n_len > 1:
                z_prev_seq[1:] = z[:-1]
            new_prev_z.append(z[-1].copy())

            # U(1)-invariant RMS normalization of dz eliminates 8-layer |z|^(2^L) double-exponential blowup
            z_rms = np.sqrt(np.mean(z.real * z.real + z.imag * z.imag, axis=-1, keepdims=True) + 1e-12)
            z_prev_rms = np.sqrt(
                np.mean(z_prev_seq.real * z_prev_seq.real + z_prev_seq.imag * z_prev_seq.imag, axis=-1, keepdims=True)
                + 1e-12
            )
            dz_hat = ((z * np.conj(z_prev_seq)) * u_conj[:, None]) / (z_rms * z_prev_rms + 1e-12)
            f_l = np.concatenate([f_in, np.arcsinh(np.abs(z)), dz_hat.real, dz_hat.imag], axis=1)

            tau_mod = _softplus(f_l @ lp.w_alpha.T + lp.b_alpha[None, :]) + 0.5
            alpha = np.exp(-1.0 / np.maximum(base_taus[None, :] * tau_mod, 1e-6))

            beta_raw = _sigmoid(f_l @ lp.w_beta.T + lp.b_beta[None, :])
            if rate_scale != 1.0:
                log_1mb = np.log(np.clip(1.0 - beta_raw, 1e-9, 1.0))
                beta = 1.0 - np.exp(np.clip(log_1mb / max(rate_scale, 1e-9), -50.0, 0.0))
            else:
                beta = beta_raw

            # Direct BLAS DGEMM projections (10-50x faster than unoptimized np.einsum on complex128)
            f_dim_l = int(f_l.shape[1])
            wk_t = lp.W_k.reshape(h_cnt * d_k, f_dim_l).T
            wq_t = lp.W_q.reshape(h_cnt * d_k, f_dim_l).T
            wv_t = lp.W_v.reshape(h_cnt * d_v, cfg.hidden_dim).T
            wg_t = lp.W_g.reshape(h_cnt * d_v, f_dim_l).T

            k_raw = _cmatmul_rc(f_l, wk_t).reshape(n_len, h_cnt, d_k)
            q_raw = _cmatmul_rc(f_l, wq_t).reshape(n_len, h_cnt, d_k)
            k_norm = np.sqrt(
                np.sum(k_raw.real * k_raw.real + k_raw.imag * k_raw.imag, axis=-1, keepdims=True) + 1e-12
            )
            q_norm = np.sqrt(
                np.sum(q_raw.real * q_raw.real + q_raw.imag * q_raw.imag, axis=-1, keepdims=True) + 1e-12
            )
            k_seq = k_raw / k_norm
            q_seq = q_raw / q_norm

            v_seq = _cmatmul_cc(z, wv_t).reshape(n_len, h_cnt, d_v)
            g_seq = _bounded_silu_np(f_l @ wg_t).reshape(n_len, h_cnt, d_v)

            # Exact WY-Batched Chunk-Parallel Complex Gated DeltaNet
            # Algebraically identical to step-by-step recurrence (<=1e-14), O(1) peak RAM via macro-batching
            S = st.S_layers[layer_idx].copy()  # [H, D, D]
            o_chunks_np: list[np.ndarray] = []
            alpha_nh = alpha  # [N, H]
            beta_nh = beta    # [N, H]
            k_nhd = k_seq     # [N, H, D]
            kc_nhd = np.conj(k_nhd)
            qc_nhd = np.conj(q_seq)
            v_nhd = v_seq
            u_ang_all = np.angle(u_hat)  # [N]

            def _run_wy_block(start_i: int, m_cnt: int, cl: int, s_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                end_i = start_i + m_cnt * cl
                a_m = np.transpose(alpha_nh[start_i:end_i].reshape(m_cnt, cl, h_cnt), (0, 2, 1))
                b_m = np.transpose(beta_nh[start_i:end_i].reshape(m_cnt, cl, h_cnt), (0, 2, 1))
                k_m = np.transpose(k_nhd[start_i:end_i].reshape(m_cnt, cl, h_cnt, d_k), (0, 2, 1, 3))
                kc_m = np.transpose(kc_nhd[start_i:end_i].reshape(m_cnt, cl, h_cnt, d_k), (0, 2, 1, 3))
                qc_m = np.transpose(qc_nhd[start_i:end_i].reshape(m_cnt, cl, h_cnt, d_k), (0, 2, 1, 3))
                v_m = np.transpose(v_nhd[start_i:end_i].reshape(m_cnt, cl, h_cnt, d_v), (0, 2, 1, 3))
                u_m = u_ang_all[start_i:end_i].reshape(m_cnt, cl)

                log_a = np.log(np.maximum(a_m, 1e-12))
                cum_log = np.cumsum(log_a, axis=-1)              # [M, H, cl]
                cum_ang = np.cumsum(u_m, axis=-1)                # [M, cl]
                cum_u = np.cos(cum_ang) + 1j * np.sin(cum_ang)   # [M, cl]

                if cl == chunk_sz:
                    tril_mask = tril_full
                    strict_tril = strict_full
                    eye_cl = eye_full
                else:
                    tril_mask = np.tril(np.ones((cl, cl), dtype=bool))
                    strict_tril = np.tril(np.ones((cl, cl), dtype=bool), k=-1)
                    eye_cl = np.eye(cl, dtype=np.complex128)

                dlog = cum_log[:, :, :, None] - cum_log[:, :, None, :]
                dlog = np.where(tril_mask, dlog, -1e9)
                dmag = np.exp(dlog)
                du = cum_u[:, None, :, None] * np.conj(cum_u[:, None, None, :])
                decay_all = dmag * du                            # [M, H, cl, cl]
                decay_strict = np.where(strict_tril, decay_all, 0.0)

                p_start = np.exp(cum_log) * cum_u[:, None, :]    # [M, H, cl]
                g_kk = kc_m @ np.swapaxes(k_m, -1, -2)           # [M, H, cl, cl]
                mat_a = eye_cl + (b_m[:, :, :, None] * decay_strict) * g_kk

                # Batched solve for U = M^{-1}(b*V) and W = M^{-1}(b*p*K^*) in ONE LAPACK call
                rhs_both = np.concatenate(
                    [b_m[:, :, :, None] * v_m, (b_m * p_start)[:, :, :, None] * kc_m],
                    axis=-1,
                )                                                # [M, H, cl, 2*D]
                sol_both = np.linalg.solve(mat_a, rhs_both)
                u_sol = sol_both[..., :d_v]                      # [M, H, cl, D]
                w_sol = sol_both[..., d_v:]                      # [M, H, cl, D]

                p_last = p_start[:, :, -1]                       # [M, H]
                p_to_end = decay_all[:, :, -1, :]                # [M, H, cl]
                k_scaled_t = np.swapaxes(k_m * p_to_end[:, :, :, None], -1, -2)  # [M, H, D, cl]
                a_trans = p_last[:, :, None, None] * eye_d - k_scaled_t @ w_sol  # [M, H, D, D]
                b_trans = k_scaled_t @ u_sol                                     # [M, H, D, D]

                s_hist = np.empty((m_cnt, h_cnt, d_k, d_v), dtype=np.complex128)
                for m_i in range(m_cnt):
                    s_hist[m_i] = s_cur
                    s_cur = a_trans[m_i] @ s_cur + b_trans[m_i]

                dv_m = u_sol - w_sol @ s_hist                    # [M, H, cl, D]
                g_qk = qc_m @ np.swapaxes(k_m, -1, -2)           # [M, H, cl, cl]
                o_state = (qc_m @ s_hist) * p_start[:, :, :, None]
                o_intra = (decay_all * g_qk) @ dv_m
                o_blk = np.transpose(o_state + o_intra, (0, 2, 1, 3)).reshape(m_cnt * cl, h_cnt, d_v)
                return o_blk, s_cur

            n_full_chunks = n_len // chunk_sz
            pos = 0
            for c_start in range(0, n_full_chunks, macro_chunks):
                m_take = min(macro_chunks, n_full_chunks - c_start)
                o_blk, S = _run_wy_block(pos, m_take, chunk_sz, S)
                o_chunks_np.append(o_blk)
                pos += m_take * chunk_sz
            rem_len = n_len - pos
            if rem_len > 0:
                o_blk, S = _run_wy_block(pos, 1, rem_len, S)
                o_chunks_np.append(o_blk)

            o_seq = np.concatenate(o_chunks_np, axis=0)
            new_S_layers.append(S)

            o_rms = np.sqrt(
                np.mean(o_seq.real * o_seq.real + o_seq.imag * o_seq.imag, axis=-1, keepdims=True) + 1e-12
            )
            o_norm = o_seq / o_rms
            if layer_idx == cfg.num_layers - 1:
                last_head_mags = np.sqrt(
                    np.mean(o_seq.real * o_seq.real + o_seq.imag * o_seq.imag, axis=-1) + 1e-24
                )

            o_gated = (g_seq * o_norm).reshape(n_len, cfg.hidden_dim)
            z = z + eta * _cmatmul_cc(o_gated, lp.W_o.T)

            # Complex equivariant Mod-SwiGLU MLP (phase-preserving RMS norm + bounded gate prevents drift)
            z_mlp_rms = np.sqrt(
                np.mean(z.real * z.real + z.imag * z.imag, axis=-1, keepdims=True) + 1e-12
            )
            z_mlp_in = z / z_mlp_rms
            mlp_gate = _bounded_silu_np(f_l @ lp.W_mlp_g.T)
            z_m1 = _cmatmul_cc(z_mlp_in, lp.W_mlp1.T)
            z = z + eta * _cmatmul_cc(mlp_gate * z_m1, lp.W_mlp2.T)

        # 6. Readout y_inv [N, 3 * hidden_dim]
        z_mag = np.abs(z)
        z_roll = np.roll(z, -1, axis=1)
        herm_pair = z * np.conj(z_roll)
        assert last_head_mags is not None
        oct_mean = np.mean(last_head_mags, axis=1, keepdims=True)
        oct_max = np.max(last_head_mags, axis=1, keepdims=True)
        oct_min = np.min(last_head_mags, axis=1, keepdims=True)
        oct_std = np.std(last_head_mags, axis=1, keepdims=True)
        octave_stats = np.concatenate([oct_mean, oct_max, oct_min, oct_std], axis=1)
        y_inv = np.concatenate(
            [z_mag, herm_pair.real, herm_pair.imag],
            axis=1,
        )

        # 7. Update O(1) streaming state & running invariant summary (in-place on passed state)
        prev_cnt = st.samples_processed
        new_cnt = prev_cnt + n_len
        chunk_sum = np.sum(y_inv, axis=0)
        chunk_sq_sum = np.sum(y_inv * y_inv, axis=0)
        chunk_max = np.max(y_inv, axis=0)

        prev_sum = (
            np.zeros(self.out_inv_dim, dtype=np.float64)
            if st.inv_mean_acc is None or prev_cnt == 0
            else st.inv_mean_acc * float(prev_cnt)
        )
        prev_sq = (
            np.zeros(self.out_inv_dim, dtype=np.float64)
            if st.inv_sq_acc is None or prev_cnt == 0
            else st.inv_sq_acc * float(prev_cnt)
        )
        new_mean = (prev_sum + chunk_sum) / float(new_cnt)
        new_sq = (prev_sq + chunk_sq_sum) / float(new_cnt)
        new_max = (
            chunk_max
            if st.inv_max_acc is None or prev_cnt == 0
            else np.maximum(st.inv_max_acc, chunk_max)
        )

        st.agc_power = new_agc_p
        st.agc_weight = new_agc_w
        st.cfo_r1 = new_cfo_r1
        st.cfo_weight = new_cfo_w
        st.prev_x_norm = new_prev_x
        st.prev_z_layers = new_prev_z
        st.S_layers = new_S_layers
        st.samples_processed = new_cnt
        st.inv_mean_acc = new_mean
        st.inv_sq_acc = new_sq
        st.inv_max_acc = new_max

        return {
            "z_equiv": z if return_sequences else None,
            "y_inv": y_inv if return_sequences else None,
            "u_hat": u_hat if return_sequences else None,
            "octave_stats": octave_stats if return_sequences else None,
            "state": st,
            "summary": self.extract_state_summary(st),
        }

    def forward_stream(
        self,
        chunks: Iterable[np.ndarray] | np.ndarray,
        *,
        sample_rate_hz: float | None = None,
        return_sequences: bool = True,
    ) -> dict[str, Any]:
        chunk_iter: Iterable[np.ndarray]
        if isinstance(chunks, np.ndarray):
            chunk_iter = [chunks]
        else:
            chunk_iter = chunks

        st = self.init_state()
        z_chunks: list[np.ndarray] = []
        y_chunks: list[np.ndarray] = []
        u_chunks: list[np.ndarray] = []
        num_chunks = 0
        peak_state_bytes = st.state_bytes()

        for ch in chunk_iter:
            out = self.forward_chunk(
                ch,
                state=st,
                sample_rate_hz=sample_rate_hz,
                return_sequences=return_sequences,
            )
            st = out["state"]
            peak_state_bytes = max(peak_state_bytes, st.state_bytes())
            num_chunks += 1
            if return_sequences:
                z_chunks.append(out["z_equiv"])
                y_chunks.append(out["y_inv"])
                u_chunks.append(out["u_hat"])

        return {
            "z_equiv": np.concatenate(z_chunks, axis=0) if (return_sequences and z_chunks) else None,
            "y_inv": np.concatenate(y_chunks, axis=0) if (return_sequences and y_chunks) else None,
            "u_hat": np.concatenate(u_chunks, axis=0) if (return_sequences and u_chunks) else None,
            "state": st,
            "summary": self.extract_state_summary(st),
            "num_chunks": num_chunks,
            "samples_processed": st.samples_processed,
            "peak_state_bytes": peak_state_bytes,
        }

    def extract_state_summary(self, state: StreamingGDNState) -> np.ndarray:
        if state.samples_processed == 0 or state.inv_mean_acc is None or state.inv_sq_acc is None:
            return np.zeros((2 * self.out_inv_dim,), dtype=np.float64)
        mean = state.inv_mean_acc
        var = np.maximum(state.inv_sq_acc - mean * mean, 0.0)
        std = np.sqrt(var)
        return np.concatenate([mean, std], axis=0)

    def estimate_cfo_rad_per_sample(self, state: StreamingGDNState) -> float:
        if abs(state.cfo_r1) <= _UNIT_NORM_FLOOR:
            return 0.0
        return float(np.angle(state.cfo_r1))


# ===========================================================================
# 4. UMT-3 Hardware-Deconfounded L0 Frontend (23 Features, 8 Protocols)
# ===========================================================================

KNOWN_PROTOCOLS: tuple[str, ...] = (
    "BPSK",
    "QPSK",
    "8PSK",
    "16QAM",
    "OFDM",
    "LoRa-CSS",
    "GFSK",
    "FM",
)

L0_FEATURE_NAMES: tuple[str, ...] = (
    "cyc_m20_norm",
    "cyc_m40_norm",
    "cyc_m80_norm",
    "c40_over_c42_cyc",
    "c63_over_c42_pow1p5",
    "sym_c42_norm",
    "scf_nonconj_peak",
    "scf_nonconj_mean",
    "scf_conj_excess",
    "caf_lag0_cyc_peak",
    "env_cv",
    "env_papr_db_scaled",
    "inst_freq_std",
    "inst_freq_kurtosis",
    "inst_freq_ac1",
    "inst_freq_ac4",
    "inst_freq_ac12",
    "chirp_dechirp_tau8",
    "chirp_dechirp_tau16",
    "ofdm_cp_corr_peak",
    "amp_weighted_diff2",
    "amp_weighted_diff4",
    "amp_weighted_diff8",
)


@dataclass(frozen=True)
class HardwareImpairmentSpec:
    """Controlled RF hardware impairment parameters for benchmark & stress testing."""

    iq_imbalance_mag: float = 0.0
    iq_imbalance_phase_rad: float = 0.0
    filter_slope_db: float = 0.0
    filter_rolloff_strength: float = 0.0
    filter_ripple_db: float = 0.0
    colored_noise_snr_db: float = float("inf")
    colored_noise_ar1: complex = 0.65 + 0.25j
    cfo_rad_per_sample: float = 0.0
    global_phase_rad: float = 0.0
    agc_gain: float = 1.0
    passband_tilt: float | None = None
    ar1_noise_rho: float | complex | None = None
    cfo_norm: float | None = None

    def __post_init__(self) -> None:
        if self.passband_tilt is not None and self.filter_slope_db == 0.0:
            object.__setattr__(self, "filter_slope_db", float(self.passband_tilt) * 10.0)
        if self.ar1_noise_rho is not None:
            rho = complex(self.ar1_noise_rho)
            object.__setattr__(self, "colored_noise_ar1", rho)
            if not math.isfinite(float(self.colored_noise_snr_db)) and abs(rho) > 1e-6:
                object.__setattr__(self, "colored_noise_snr_db", 18.0)
        if self.cfo_norm is not None and self.cfo_rad_per_sample == 0.0:
            object.__setattr__(self, "cfo_rad_per_sample", 2.0 * math.pi * float(self.cfo_norm))


@dataclass(frozen=True)
class DeconfoundedL0Result:
    """Output bundle from `DeconfoundedL0Frontend.extract(...)`."""

    features: np.ndarray
    feature_map: dict[str, float]
    estimated_iq_kappa: complex
    iq_deconfounded: bool
    intrinsic_improper_detected: bool
    estimated_snr_db: float
    occupied_bw_fraction: float
    estimated_cfo_rad: float
    estimated_cyclic_rate_norm: float | None
    clean_iq: np.ndarray
    unmixed_iq: np.ndarray


def apply_hardware_impairments(
    x: np.ndarray,
    spec: HardwareImpairmentSpec,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> np.ndarray:
    """Apply first-order I/Q imbalance, smooth linear roll-off H(w), colored AR(1) noise, CFO, phase, and AGC."""
    if rng is None:
        rng = np.random.default_rng(12345 if seed is None else int(seed))
    sig = np.asarray(x, dtype=np.complex128).reshape(-1)
    n = int(sig.shape[0])
    if n == 0:
        return sig.copy()

    t = np.arange(n, dtype=np.float64)
    if spec.cfo_rad_per_sample != 0.0 or spec.global_phase_rad != 0.0:
        sig = sig * np.exp(1j * (spec.global_phase_rad + spec.cfo_rad_per_sample * t))

    if (
        spec.filter_slope_db != 0.0
        or spec.filter_rolloff_strength != 0.0
        or spec.filter_ripple_db != 0.0
    ):
        X = np.fft.fft(sig)
        freqs = np.fft.fftfreq(n)
        f_norm = 2.0 * freqs
        db_resp = (
            0.5 * spec.filter_slope_db * f_norm
            - 10.0 * spec.filter_rolloff_strength * (f_norm ** 2)
            + 0.5 * spec.filter_ripple_db * np.cos(2.0 * math.pi * f_norm)
        )
        mag_h = np.power(10.0, db_resp / 20.0)
        phase_h = 0.25 * spec.filter_rolloff_strength * (f_norm ** 2)
        H = mag_h * np.exp(1j * phase_h)
        sig = np.fft.ifft(X * H)

    sig_pow = float(np.mean(sig.real ** 2 + sig.imag ** 2))
    if sig_pow > 0.0 and np.isfinite(spec.colored_noise_snr_db) and spec.colored_noise_snr_db < 90.0:
        target_noise_pow = sig_pow * (10.0 ** (-float(spec.colored_noise_snr_db) / 10.0))
        white = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2.0)
        pole = complex(spec.colored_noise_ar1)
        if abs(pole) >= 0.92:
            pole = pole * (0.92 / abs(pole))
        if abs(pole) > 1e-6:
            freqs = np.fft.fftfreq(n)
            H_ar = 1.0 / (1.0 - pole * np.exp(-1j * 2.0 * math.pi * freqs))
            colored = np.fft.ifft(np.fft.fft(white) * H_ar)
        else:
            colored = white
        c_pow = float(np.mean(colored.real ** 2 + colored.imag ** 2))
        colored = colored * math.sqrt(target_noise_pow / max(c_pow, 1e-30))
        sig = sig + colored

    if spec.iq_imbalance_mag > 0.0:
        beta_ratio = float(spec.iq_imbalance_mag) * np.exp(1j * float(spec.iq_imbalance_phase_rad))
        alpha = 1.0 / math.sqrt(1.0 + abs(beta_ratio) ** 2)
        beta = alpha * beta_ratio
        sig = alpha * sig + beta * np.conj(sig)

    if spec.agc_gain != 1.0:
        sig = sig * float(spec.agc_gain)

    return sig


def _compute_welch_frames(
    x: np.ndarray,
    nfft: int = 256,
    hop: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(x.shape[0])
    nfft = min(nfft, max(64, 1 << (n.bit_length() - 1)))
    hop = max(1, min(hop, nfft // 2))
    win = np.hanning(nfft).astype(np.float64)
    win_norm = math.sqrt(float(np.sum(win * win)))
    win = win / max(win_norm, 1e-12)

    if n < nfft:
        padded = np.zeros(nfft, dtype=np.complex128)
        padded[:n] = x
        frames = np.fft.fftshift(np.fft.fft(padded * win))[None, :]
        starts_arr = np.array([0], dtype=np.float64)
    else:
        starts = list(range(0, n - nfft + 1, hop))
        buf = np.stack([x[s : s + nfft] * win for s in starts], axis=0)
        frames = np.fft.fftshift(np.fft.fft(buf, axis=1), axes=1)
        starts_arr = np.asarray(starts, dtype=np.float64)
    psd = np.mean(frames.real ** 2 + frames.imag ** 2, axis=0)
    return frames, psd, starts_arr


def _smooth_1d(arr: np.ndarray, radius: int = 5) -> np.ndarray:
    k = 2 * radius + 1
    if arr.size < k:
        return arr.copy()
    kernel = np.hanning(k + 2)[1:-1]
    kernel = kernel / np.sum(kernel)
    padded = np.pad(arr, (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _compute_complex_cumulants(z: np.ndarray) -> dict[str, complex | float]:
    x = z - np.mean(z)
    abs2 = x.real ** 2 + x.imag ** 2
    abs4 = abs2 * abs2
    abs6 = abs4 * abs2

    c21 = float(np.mean(abs2))
    c20 = complex(np.mean(x * x))
    m40 = complex(np.mean(x ** 4))
    m41 = complex(np.mean((x ** 3) * np.conj(x)))
    m42 = float(np.mean(abs4))
    m63 = float(np.mean(abs6))

    c40 = m40 - 3.0 * (c20 * c20)
    c41 = m41 - 3.0 * c20 * c21
    c42 = m42 - (abs(c20) ** 2) - 2.0 * (c21 * c21)
    c63 = (
        m63
        - 9.0 * c42 * c21
        - 6.0 * (c21 ** 3)
        - 9.0 * (abs(c20) ** 2) * c21
        - 3.0 * float((c41 * np.conj(c20) + np.conj(c41) * c20).real)
    )
    return {
        "c21": c21,
        "c20": c20,
        "c40": c40,
        "c41": c41,
        "c42": float(c42),
        "c63": float(c63),
    }


def _cyclic_nth_moment_peak(x: np.ndarray, order: int) -> tuple[float, float]:
    n = int(x.shape[0])
    if n < 16:
        return 0.0, 0.0
    p = float(np.mean(x.real ** 2 + x.imag ** 2))
    if p <= 1e-30:
        return 0.0, 0.0
    xn = x / math.sqrt(p)
    xp = xn ** order
    nfft = 1 << max(6, (2 * n - 1).bit_length())
    spec = np.abs(np.fft.fft(xp, n=nfft)) / float(n)
    k_peak = int(np.argmax(spec))
    peak_val = float(spec[k_peak])
    freq_norm = float(np.fft.fftfreq(nfft)[k_peak])
    return peak_val, 2.0 * math.pi * freq_norm / float(order)


def _estimate_blind_symbol_samples(x: np.ndarray) -> tuple[np.ndarray, float | None]:
    n = int(x.shape[0])
    if n < 64:
        return x, None
    env2 = x.real ** 2 + x.imag ** 2
    env2_z = env2 - np.mean(env2)
    spec = np.abs(np.fft.rfft(env2_z))
    spec[0] = 0.0
    k_min = max(2, int(round(n / 16.5)))
    k_max = min(spec.size - 2, int(round(n / 2.4)))
    if k_max <= k_min:
        return x, None
    band = spec[k_min : k_max + 1]
    peak_rel = int(np.argmax(band))
    peak_idx = k_min + peak_rel
    med = float(np.median(band)) + 1e-12
    peak_val = float(band[peak_rel])
    if peak_val / med > 4.5:
        cyc_freq = float(peak_idx) / float(n)
        sps_est = int(round(1.0 / max(cyc_freq, 1e-4)))
        if 2 <= sps_est <= 16:
            best_phase = 0
            best_pow = -1.0
            for ph in range(sps_est):
                sub = x[ph::sps_est]
                p = float(np.mean(sub.real ** 2 + sub.imag ** 2))
                if p > best_pow:
                    best_pow = p
                    best_phase = ph
            return x[best_phase::sps_est], cyc_freq
    return x, None


class DeconfoundedL0Frontend:
    """Hardware-Impairment Deconfounded L0 Cyclostationary & Cumulant Frontend."""

    def __init__(
        self,
        *,
        nfft: int = 256,
        max_kappa_mag: float = 0.32,
        improper_guard_threshold: float = 0.68,
    ) -> None:
        self.nfft = int(nfft)
        self.max_kappa_mag = float(max_kappa_mag)
        self.improper_guard_threshold = float(improper_guard_threshold)

    def unmix_iq(self, iq: np.ndarray) -> dict[str, Any]:
        """Stage 1 widely-linear I/Q imbalance unmixing with intrinsic 1D-improper guard."""
        arr = np.asarray(iq)
        if np.iscomplexobj(arr):
            y = arr.astype(np.complex128, copy=False).reshape(-1)
        elif arr.ndim >= 1 and arr.shape[-1] == 2:
            y = (arr[..., 0].astype(np.float64) + 1j * arr[..., 1].astype(np.float64)).reshape(-1)
        else:
            raise ValueError(f"Unsupported IQ shape={arr.shape}, dtype={arr.dtype}")

        n = int(y.shape[0])
        if n == 0:
            return {
                "unmixed_iq": y.astype(np.complex64),
                "iq_unmixed": y.astype(np.complex64),
                "estimated_iq_kappa": 0.0j,
                "iq_deconfounded": False,
                "intrinsic_improper_detected": False,
            }

        y_ac = y - np.mean(y)
        total_pow = float(np.mean(y_ac.real ** 2 + y_ac.imag ** 2))
        if total_pow <= 1e-30:
            zeros = np.zeros(n, dtype=np.complex64)
            return {
                "unmixed_iq": zeros,
                "iq_unmixed": zeros,
                "estimated_iq_kappa": 0.0j,
                "iq_deconfounded": False,
                "intrinsic_improper_detected": False,
            }
        y_ac_n = y_ac / math.sqrt(total_pow)
        c20_raw = complex(np.mean(y_ac_n * y_ac_n))
        c21_raw = float(np.mean(y_ac_n.real ** 2 + y_ac_n.imag ** 2))
        rho_time = c20_raw / max(c21_raw, 1e-12)
        intrinsic_improper = bool(abs(rho_time) > self.improper_guard_threshold)

        est_kappa = 0.0 + 0.0j
        iq_deconfounded = False
        y_n = y / math.sqrt(total_pow)
        if not intrinsic_improper and abs(rho_time) > 1e-4:
            rho_clamped = rho_time
            if abs(rho_clamped) > 0.65:
                rho_clamped = rho_clamped * (0.65 / abs(rho_clamped))
            disc = math.sqrt(max(1.0 - abs(rho_clamped) ** 2, 1e-6))
            kappa_raw = rho_clamped / (1.0 + disc)
            if abs(kappa_raw) > self.max_kappa_mag:
                kappa_raw = kappa_raw * (self.max_kappa_mag / abs(kappa_raw))
            est_kappa = complex(kappa_raw)
            denom_wl = max(1.0 - abs(est_kappa) ** 2, 0.5)
            x_iq = (y_n - est_kappa * np.conj(y_n)) / denom_wl
            iq_deconfounded = True
        else:
            x_iq = y_n.copy()

        p_iq = float(np.mean(x_iq.real ** 2 + x_iq.imag ** 2))
        if p_iq > 1e-30:
            x_iq = x_iq / math.sqrt(p_iq)
        x_iq_c64 = x_iq.astype(np.complex64)
        return {
            "unmixed_iq": x_iq_c64,
            "iq_unmixed": x_iq_c64,
            "estimated_iq_kappa": est_kappa,
            "iq_deconfounded": iq_deconfounded,
            "intrinsic_improper_detected": intrinsic_improper,
        }

    def extract(
        self,
        iq: np.ndarray,
        *,
        sample_rate_hz: float | None = None,
    ) -> DeconfoundedL0Result:
        del sample_rate_hz
        arr = np.asarray(iq)
        if np.iscomplexobj(arr):
            y = arr.astype(np.complex128, copy=False).reshape(-1)
        elif arr.ndim >= 1 and arr.shape[-1] == 2:
            y = (arr[..., 0].astype(np.float64) + 1j * arr[..., 1].astype(np.float64)).reshape(-1)
        else:
            raise ValueError(f"Unsupported IQ shape={arr.shape}, dtype={arr.dtype}")

        n = int(y.shape[0])
        if n < 32:
            zeros = np.zeros(len(L0_FEATURE_NAMES), dtype=np.float64)
            return DeconfoundedL0Result(
                features=zeros,
                feature_map={k: 0.0 for k in L0_FEATURE_NAMES},
                estimated_iq_kappa=0.0j,
                iq_deconfounded=False,
                intrinsic_improper_detected=False,
                estimated_snr_db=-30.0,
                occupied_bw_fraction=0.0,
                estimated_cfo_rad=0.0,
                estimated_cyclic_rate_norm=None,
                clean_iq=y.astype(np.complex64),
                unmixed_iq=y.astype(np.complex64),
            )

        y = y - np.mean(y)
        total_pow = float(np.mean(y.real ** 2 + y.imag ** 2))
        if total_pow <= 1e-30:
            zeros = np.zeros(len(L0_FEATURE_NAMES), dtype=np.float64)
            return DeconfoundedL0Result(
                features=zeros,
                feature_map={k: 0.0 for k in L0_FEATURE_NAMES},
                estimated_iq_kappa=0.0j,
                iq_deconfounded=False,
                intrinsic_improper_detected=False,
                estimated_snr_db=-50.0,
                occupied_bw_fraction=0.0,
                estimated_cfo_rad=0.0,
                estimated_cyclic_rate_norm=None,
                clean_iq=np.zeros(n, dtype=np.complex64),
                unmixed_iq=np.zeros(n, dtype=np.complex64),
            )
        y = y / math.sqrt(total_pow)

        # Stage 1: Widely-Linear I/Q Imbalance Unmixing + Intrinsic 1D-Improper Guard
        c20_raw = complex(np.mean(y * y))
        c21_raw = float(np.mean(y.real ** 2 + y.imag ** 2))
        rho_time = c20_raw / max(c21_raw, 1e-12)
        intrinsic_improper = bool(abs(rho_time) > self.improper_guard_threshold)

        est_kappa = 0.0 + 0.0j
        iq_deconfounded = False
        if not intrinsic_improper and abs(rho_time) > 1e-4:
            rho_clamped = rho_time
            if abs(rho_clamped) > 0.65:
                rho_clamped = rho_clamped * (0.65 / abs(rho_clamped))
            disc = math.sqrt(max(1.0 - abs(rho_clamped) ** 2, 1e-6))
            kappa_raw = rho_clamped / (1.0 + disc)
            if abs(kappa_raw) > self.max_kappa_mag:
                kappa_raw = kappa_raw * (self.max_kappa_mag / abs(kappa_raw))
            est_kappa = complex(kappa_raw)
            denom_wl = max(1.0 - abs(est_kappa) ** 2, 0.5)
            x_iq = (y - est_kappa * np.conj(y)) / denom_wl
            iq_deconfounded = True
        else:
            x_iq = y.copy()

        p_iq = float(np.mean(x_iq.real ** 2 + x_iq.imag ** 2))
        if p_iq > 1e-30:
            x_iq = x_iq / math.sqrt(p_iq)

        # Stage 2: Colored Noise Floor Estimation & H(w)-Invariant FAM SCF
        # Cap FAM Welch frame input at 4096 samples (preserves exact 4096-pt parity while 4x faster on 16k+ captures)
        x_iq_scf = x_iq[: min(n, 4096)]
        frames, psd, _ = _compute_welch_frames(x_iq_scf, nfft=self.nfft, hop=self.nfft // 2)
        nfft_eff = int(psd.shape[0])
        psd_s = _smooth_1d(psd, radius=3)

        win_q = max(17, nfft_eff // 7)
        half_q = win_q // 2
        psd_pad = np.pad(psd_s, (half_q, half_q), mode="edge")
        local_floor = np.array(
            [np.percentile(psd_pad[i : i + win_q], 20.0) for i in range(nfft_eff)],
            dtype=np.float64,
        )
        global_q15 = float(np.percentile(psd_s, 15.0))
        noise_floor = np.minimum(local_floor, 2.2 * global_q15 + 1e-12)
        noise_floor = _smooth_1d(noise_floor, radius=5)

        sig_psd_est = np.maximum(psd_s - noise_floor, 0.0)
        sig_power_est = float(np.sum(sig_psd_est))
        noise_power_est = float(np.sum(noise_floor))
        snr_lin = sig_power_est / max(noise_power_est, 1e-12)
        est_snr_db = float(10.0 * math.log10(max(snr_lin, 1e-5)))

        peak_psd = float(np.max(psd_s))
        excess_ratio = psd_s / np.maximum(noise_floor, 1e-12)
        inband = (excess_ratio > 2.2) & (psd_s > 0.04 * peak_psd)
        if int(np.sum(inband)) < 4:
            inband = psd_s >= np.percentile(psd_s, 75.0)
        occ_bw_frac = float(np.mean(inband))

        bin_pow = psd + 1e-12
        m_frames = int(frames.shape[0])
        m_fft = 1 << max(4, (2 * m_frames - 1).bit_length())
        scf_nc_vals: list[float] = []
        max_shift = min(nfft_eff // 2, 96)
        for d in range(3, max_shift):
            valid_f = inband[d:] & inband[:-d]
            if int(np.sum(valid_f)) < 2:
                continue
            prod = frames[:, d:] * np.conj(frames[:, :-d])
            prod_v = prod[:, valid_f]
            denom_v = np.sqrt(bin_pow[d:][valid_f] * bin_pow[:-d][valid_f])[None, :]
            coh_spec = np.abs(np.fft.fft(prod_v, n=m_fft, axis=0)) / (float(m_frames) * denom_v)
            scf_nc_vals.append(float(np.max(np.mean(coh_spec, axis=1))))
        scf_nonconj_peak = max(scf_nc_vals) if scf_nc_vals else 0.0
        scf_nonconj_mean = float(np.mean(scf_nc_vals)) if scf_nc_vals else 0.0

        scf_conj_vals: list[float] = []
        idx_arr = np.arange(nfft_eff)
        for shift in range(-nfft_eff // 2 + 2, nfft_eff // 2 - 2, 2):
            partner = (nfft_eff - idx_arr + shift) % nfft_eff
            valid_c = inband & inband[partner]
            if int(np.sum(valid_c)) < 4:
                continue
            prod_c = frames[:, idx_arr[valid_c]] * frames[:, partner[valid_c]]
            denom_c = np.sqrt(bin_pow[idx_arr[valid_c]] * bin_pow[partner[valid_c]])[None, :]
            coh_c_spec = np.abs(np.fft.fft(prod_c, n=m_fft, axis=0)) / (float(m_frames) * denom_c)
            scf_conj_vals.append(float(np.max(np.mean(coh_c_spec, axis=1))))
        if scf_conj_vals:
            scf_conj_excess = float(max(0.0, max(scf_conj_vals) - float(np.median(scf_conj_vals))))
        else:
            scf_conj_excess = 0.0

        # Stage 3: Smooth Roll-off Equalization + Tight Passband Colored Noise Gate
        X_full = np.fft.fftshift(np.fft.fft(x_iq))
        freqs_full = np.linspace(-0.5, 0.5, n, endpoint=False)
        freqs_w = np.linspace(-0.5, 0.5, nfft_eff, endpoint=False)

        psd_full = np.interp(freqs_full, freqs_w, psd_s)
        nf_full = np.interp(freqs_full, freqs_w, noise_floor)
        inband_dilated = (
            np.convolve(inband.astype(np.float64), np.ones(5, dtype=np.float64), mode="same") > 0.0
        )
        inband_soft = _smooth_1d(inband_dilated.astype(np.float64), radius=2)
        inband_full_soft = np.interp(freqs_full, freqs_w, inband_soft)
        ib_idx = np.flatnonzero(inband_full_soft > 0.35)

        wiener_full = np.clip((psd_full - nf_full) / (psd_full + 1e-12), 0.0, 1.0)
        G_eq = (wiener_full ** 2) * (inband_full_soft ** 2)

        if ib_idx.size >= 16:
            f_ib = freqs_full[ib_idx]
            f_center = float(np.mean(f_ib))
            f_span = max(float(np.max(f_ib) - np.min(f_ib)), 0.04)
            u_ib = (f_ib - f_center) / (0.5 * f_span)
            sig_ib = np.maximum(psd_full[ib_idx] - 0.9 * nf_full[ib_idx], 0.05 * psd_full[ib_idx])
            log_s = np.log(sig_ib + 1e-12)
            V = np.stack([np.ones_like(u_ib), u_ib], axis=1)
            coef, _, _, _ = np.linalg.lstsq(V, log_s, rcond=None)
            trend = V @ coef
            trend_centered = trend - float(np.mean(trend))
            eq_ib = np.clip(np.exp(-0.5 * trend_centered), 0.55, 1.85)
            G_eq[ib_idx] = (
                eq_ib
                * np.maximum(wiener_full[ib_idx], 0.05)
                * np.sqrt(inband_full_soft[ib_idx])
            )

        X_clean = X_full * G_eq
        x_clean = np.fft.ifft(np.fft.ifftshift(X_clean))
        p_clean = float(np.mean(x_clean.real ** 2 + x_clean.imag ** 2))
        if p_clean > 1e-30:
            x_clean = x_clean / math.sqrt(p_clean)

        psd_eq_full = np.abs(X_clean) ** 2
        cfo_freq_norm = float(
            np.sum(freqs_full * psd_eq_full) / max(float(np.sum(psd_eq_full)), 1e-12)
        )
        est_cfo_rad = 2.0 * math.pi * cfo_freq_norm
        t_idx = np.arange(n, dtype=np.float64)
        x_bb = x_clean * np.exp(-1j * est_cfo_rad * t_idx)

        # Stage 4: CFO- & Noise-Immune Cyclic Cumulants & Protocol Signatures
        x_sym, cyc_rate_norm = _estimate_blind_symbol_samples(x_bb)
        p_sym = float(np.mean(x_sym.real ** 2 + x_sym.imag ** 2))
        if p_sym > 1e-30:
            x_sym = x_sym / math.sqrt(p_sym)

        cyc_m20_norm, cfo_fine_2 = _cyclic_nth_moment_peak(x_sym, 2)
        cyc_m40_norm, cfo_fine_4 = _cyclic_nth_moment_peak(x_sym, 4)
        cyc_m80_norm, _ = _cyclic_nth_moment_peak(x_sym, 8)

        if cyc_m20_norm > 0.35:
            x_sym_aligned = x_sym * np.exp(
                -1j * cfo_fine_2 * np.arange(x_sym.shape[0], dtype=np.float64)
            )
        elif cyc_m40_norm > 0.25:
            x_sym_aligned = x_sym * np.exp(
                -1j * cfo_fine_4 * np.arange(x_sym.shape[0], dtype=np.float64)
            )
        else:
            x_sym_aligned = x_sym

        cum_sym = _compute_complex_cumulants(x_sym_aligned)
        c21_sym = max(float(cum_sym["c21"]), 1e-12)
        sym_c42_norm = float(np.clip(float(cum_sym["c42"]) / (c21_sym ** 2), -2.5, 2.5))
        c42_abs_sym = abs(float(cum_sym["c42"]))
        c40_abs_cyc = abs(complex(cum_sym["c40"]))
        c63_sym = float(cum_sym["c63"])

        denom4 = c42_abs_sym + 0.15 * (c21_sym ** 2)
        c40_over_c42_cyc = float(np.clip(c40_abs_cyc / denom4, 0.0, 2.5))
        c63_over_c42_p15 = float(np.clip(c63_sym / (denom4 ** 1.5), -10.0, 10.0))

        env2_bb = x_bb.real ** 2 + x_bb.imag ** 2
        env2_spec = np.abs(np.fft.rfft(env2_bb - np.mean(env2_bb))) / max(float(n), 1.0)
        if env2_spec.size > 16:
            env2_spec[:4] = 0.0
            caf_lag0_cyc_peak = float(np.max(env2_spec)) / (float(np.mean(env2_bb)) + 1e-12)
        else:
            caf_lag0_cyc_peak = 0.0

        amp = np.abs(x_bb)
        amp_mean = float(np.mean(amp)) + 1e-12
        env_cv = float(np.std(amp) / amp_mean)
        papr_lin = float(np.percentile(amp ** 2, 99.0)) / max(float(np.mean(amp ** 2)), 1e-12)
        env_papr_db_scaled = float(10.0 * math.log10(max(papr_lin, 1.0)) / 10.0)

        dprod = x_bb[1:] * np.conj(x_bb[:-1])
        inst_freq = np.angle(dprod)
        amp_pair = np.minimum(amp[1:], amp[:-1])
        if_mask = amp_pair > 0.35 * amp_mean
        if_valid = inst_freq[if_mask] if int(np.sum(if_mask)) >= 32 else inst_freq
        if_zero = if_valid - float(np.mean(if_valid))
        if_std = float(np.std(if_zero))
        if_var = if_std * if_std + 1e-12
        if_kurt = float(np.mean(if_zero ** 4) / (if_var ** 2) - 3.0)
        if_kurt_clipped = float(np.clip(if_kurt, -3.0, 6.0))

        if_c = inst_freq - float(np.mean(inst_freq))
        if_v_all = float(np.mean(if_c * if_c)) + 1e-12
        inst_freq_ac1 = float(np.mean(if_c[1:] * if_c[:-1]) / if_v_all)
        inst_freq_ac4 = float(np.mean(if_c[4:] * if_c[:-4]) / if_v_all) if if_c.size > 8 else 0.0
        inst_freq_ac12 = float(np.mean(if_c[12:] * if_c[:-12]) / if_v_all) if if_c.size > 24 else 0.0

        def _bilinear_chirp_peak(sig_in: np.ndarray, tau_c: int) -> float:
            if sig_in.shape[0] < max(128, tau_c * 4):
                return 0.0
            seg_c = sig_in[: min(sig_in.shape[0], 2048)]
            lag_prod = seg_c[tau_c:] * np.conj(seg_c[:-tau_c])
            lp_fft = np.abs(np.fft.fft(lag_prod))
            lp_pow = float(np.sum(lp_fft ** 2)) + 1e-12
            lp_fft[:4] = 0.0
            lp_fft[-3:] = 0.0
            return float(np.max(lp_fft ** 2) / lp_pow)

        chirp_dechirp_tau8 = _bilinear_chirp_peak(x_bb, 8)
        chirp_dechirp_tau16 = _bilinear_chirp_peak(x_bb, 16)

        ofdm_cp_peak = 0.0
        if n >= 512:
            seg_len = min(n, 4096)
            n_ac = 1 << (seg_len * 2 - 1).bit_length()
            X_ac = np.fft.fft(x_bb[:seg_len], n=n_ac)
            ac_full = np.fft.ifft(X_ac * np.conj(X_ac))
            r0 = max(float(abs(ac_full[0])), 1e-12)
            lag_lo = 32
            lag_hi = min(280, seg_len // 4)
            if lag_hi > lag_lo:
                ac_band = np.abs(ac_full[lag_lo:lag_hi]) / r0
                ofdm_cp_peak = float(max(0.0, float(np.max(ac_band)) - float(np.median(ac_band))))

        if x_sym.size >= 16:
            ds_raw = x_sym[1:] * np.conj(x_sym[:-1])
            ds_abs = np.abs(ds_raw)
            w_pow = ds_abs ** 2
            w_sum = float(np.sum(w_pow)) + 1e-12
            ds_unit = ds_raw / np.maximum(ds_abs, 1e-12)
            amp_weighted_diff2 = float(abs(np.sum(w_pow * (ds_unit ** 2))) / w_sum)
            amp_weighted_diff4 = float(abs(np.sum(w_pow * (ds_unit ** 4))) / w_sum)
            amp_weighted_diff8 = float(abs(np.sum(w_pow * (ds_unit ** 8))) / w_sum)
        else:
            amp_weighted_diff2 = 0.0
            amp_weighted_diff4 = 0.0
            amp_weighted_diff8 = 0.0

        vals = np.array(
            [
                cyc_m20_norm,
                cyc_m40_norm,
                cyc_m80_norm,
                c40_over_c42_cyc,
                c63_over_c42_p15,
                sym_c42_norm,
                scf_nonconj_peak,
                scf_nonconj_mean,
                scf_conj_excess,
                caf_lag0_cyc_peak,
                env_cv,
                env_papr_db_scaled,
                if_std,
                if_kurt_clipped,
                inst_freq_ac1,
                inst_freq_ac4,
                inst_freq_ac12,
                chirp_dechirp_tau8,
                chirp_dechirp_tau16,
                ofdm_cp_peak,
                amp_weighted_diff2,
                amp_weighted_diff4,
                amp_weighted_diff8,
            ],
            dtype=np.float64,
        )
        vals = np.nan_to_num(vals, nan=0.0, posinf=10.0, neginf=-10.0)
        fmap = {name: float(val) for name, val in zip(L0_FEATURE_NAMES, vals)}

        return DeconfoundedL0Result(
            features=vals,
            feature_map=fmap,
            estimated_iq_kappa=est_kappa,
            iq_deconfounded=iq_deconfounded,
            intrinsic_improper_detected=intrinsic_improper,
            estimated_snr_db=est_snr_db,
            occupied_bw_fraction=occ_bw_frac,
            estimated_cfo_rad=est_cfo_rad,
            estimated_cyclic_rate_norm=cyc_rate_norm,
            clean_iq=x_bb.astype(np.complex64),
            unmixed_iq=x_iq.astype(np.complex64),
        )

    def analyze(
        self,
        iq: np.ndarray,
        *,
        sample_rate_hz: float | None = None,
    ) -> DeconfoundedL0Result:
        """Alias of `extract(...)` for cross-pillar interoperability."""
        return self.extract(iq, sample_rate_hz=sample_rate_hz)


def extract_raw_fft_baseline(iq: np.ndarray, nfft: int = 64) -> np.ndarray:
    y = np.asarray(iq, dtype=np.complex128).reshape(-1)
    y = y - np.mean(y)
    p = float(np.mean(y.real ** 2 + y.imag ** 2))
    if p > 1e-30:
        y = y / math.sqrt(p)
    _, psd, _ = _compute_welch_frames(y, nfft=nfft, hop=max(1, nfft // 2))
    s = float(np.sum(psd)) + 1e-12
    return (psd / s).astype(np.float64)


def extract_naive_cumulants_baseline(iq: np.ndarray) -> np.ndarray:
    y = np.asarray(iq, dtype=np.complex128).reshape(-1)
    cum = _compute_complex_cumulants(y)
    c21 = max(float(cum["c21"]), 1e-12)
    return np.array(
        [
            abs(complex(cum["c20"])) / c21,
            float(complex(cum["c20"]).real) / c21,
            float(complex(cum["c20"]).imag) / c21,
            abs(complex(cum["c40"])) / (c21 ** 2),
            abs(complex(cum["c41"])) / (c21 ** 2),
            float(cum["c42"]) / (c21 ** 2),
            float(cum["c63"]) / (c21 ** 3),
        ],
        dtype=np.float64,
    )


def _rrc_taps(sps: int, beta: float = 0.35, span: int = 8) -> np.ndarray:
    n_taps = span * sps + 1
    t = (np.arange(n_taps, dtype=np.float64) - 0.5 * (n_taps - 1)) / float(sps)
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = 1.0 - beta + 4.0 * beta / math.pi
        elif abs(abs(4.0 * beta * ti) - 1.0) < 1e-8:
            h[i] = (beta / math.sqrt(2.0)) * (
                (1.0 + 2.0 / math.pi) * math.sin(math.pi / (4.0 * beta))
                + (1.0 - 2.0 / math.pi) * math.cos(math.pi / (4.0 * beta))
            )
        else:
            num = math.sin(math.pi * ti * (1.0 - beta)) + 4.0 * beta * ti * math.cos(
                math.pi * ti * (1.0 + beta)
            )
            den = math.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
            h[i] = num / den
    h = h / math.sqrt(float(np.sum(h * h)))
    return h


def synthesize_rf_protocol(
    protocol: str,
    n_samples: int = 4096,
    *,
    sps: int = 4,
    snr_db: float | None = None,
    cfo_norm: float = 0.0,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize unit-power complex baseband RF waveforms for 8 standard protocols."""
    if rng is None:
        rng = np.random.default_rng(2026 if seed is None else int(seed))
    proto = protocol.strip()
    n = int(n_samples)

    if proto in ("BPSK", "QPSK", "8PSK", "16QAM"):
        n_syms = (n // sps) + 16
        if proto == "BPSK":
            syms = rng.choice(np.array([-1.0 + 0.0j, 1.0 + 0.0j]), size=n_syms)
        elif proto == "QPSK":
            ang = (math.pi / 4.0) + (math.pi / 2.0) * rng.integers(0, 4, size=n_syms)
            syms = np.exp(1j * ang)
        elif proto == "8PSK":
            ang = (math.pi / 4.0) * rng.integers(0, 8, size=n_syms)
            syms = np.exp(1j * ang)
        else:
            levels = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64) / math.sqrt(10.0)
            syms = rng.choice(levels, size=n_syms) + 1j * rng.choice(levels, size=n_syms)

        up = np.zeros(n_syms * sps, dtype=np.complex128)
        up[::sps] = syms
        h = _rrc_taps(sps, beta=0.35, span=6)
        shaped = np.convolve(up, h, mode="same")
        start = (shaped.size - n) // 2
        sig = shaped[start : start + n]

    elif proto == "OFDM":
        n_fft = 64
        n_cp = 16
        sym_len = n_fft + n_cp
        n_ofdm = math.ceil(n / sym_len) + 1
        blocks: list[np.ndarray] = []
        active_bins = np.r_[1:25, n_fft - 24 : n_fft]
        for _ in range(n_ofdm):
            X = np.zeros(n_fft, dtype=np.complex128)
            bits = rng.integers(0, 4, size=active_bins.size)
            X[active_bins] = np.exp(1j * (math.pi / 4.0 + 0.5 * math.pi * bits))
            td = np.fft.ifft(X) * math.sqrt(n_fft)
            blocks.append(np.concatenate([td[-n_cp:], td]))
        sig = np.concatenate(blocks)[:n]

    elif proto == "LoRa-CSS":
        sf = 7
        m_chips = 1 << sf
        bw_norm = 0.28
        sym_samples = m_chips * 2
        n_chirps = math.ceil(n / sym_samples) + 1
        blocks = []
        t_sym = np.arange(sym_samples, dtype=np.float64)
        for _ in range(n_chirps):
            s_val = int(rng.integers(0, m_chips))
            frac = ((t_sym / float(sym_samples)) + (s_val / float(m_chips))) % 1.0
            inst_f = bw_norm * (frac - 0.5)
            phase = 2.0 * math.pi * np.cumsum(inst_f)
            blocks.append(np.exp(1j * phase))
        sig = np.concatenate(blocks)[:n]

    elif proto == "GFSK":
        sps_gfsk = max(6, sps * 2)
        n_bits = math.ceil(n / sps_gfsk) + 8
        bits = rng.choice(np.array([-1.0, 1.0]), size=n_bits)
        nrz = np.repeat(bits, sps_gfsk)
        bt = 0.5
        t_g = np.arange(-2 * sps_gfsk, 2 * sps_gfsk + 1, dtype=np.float64) / float(sps_gfsk)
        alpha_g = math.sqrt(math.log(2.0) / 2.0) / bt
        g_taps = np.exp(-(math.pi * t_g / alpha_g) ** 2)
        g_taps /= np.sum(g_taps)
        freq_seq = np.convolve(nrz, g_taps, mode="same")[:n]
        mod_idx = 0.5
        dphi = math.pi * mod_idx * freq_seq / float(sps_gfsk)
        sig = np.exp(1j * np.cumsum(dphi))

    elif proto == "FM":
        t = np.arange(n, dtype=np.float64)
        f1 = float(rng.uniform(0.0012, 0.0030))
        f2 = float(rng.uniform(0.0035, 0.0075))
        f3 = float(rng.uniform(0.0080, 0.0130))
        p1, p2, p3 = rng.uniform(0.0, 2.0 * math.pi, size=3)
        msg = (
            0.55 * np.sin(2.0 * math.pi * f1 * t + p1)
            + 0.30 * np.sin(2.0 * math.pi * f2 * t + p2)
            + 0.15 * np.cos(2.0 * math.pi * f3 * t + p3)
        )
        msg /= max(float(np.std(msg)), 1e-6)
        kf = 0.18
        sig = np.exp(1j * np.cumsum(kf * msg))

    else:
        raise ValueError(f"Unknown protocol {protocol!r}; expected one of {KNOWN_PROTOCOLS}")

    sig = sig - np.mean(sig)
    p = float(np.mean(sig.real ** 2 + sig.imag ** 2))
    sig = sig / math.sqrt(max(p, 1e-30))
    if cfo_norm != 0.0:
        t_cfo = np.arange(n, dtype=np.float64)
        sig = sig * np.exp(1j * 2.0 * math.pi * float(cfo_norm) * t_cfo)
    if snr_db is not None and math.isfinite(float(snr_db)) and float(snr_db) < 80.0:
        noise_std = math.sqrt((10.0 ** (-float(snr_db) / 10.0)) / 2.0)
        sig = sig + noise_std * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        p2 = float(np.mean(sig.real ** 2 + sig.imag ** 2))
        sig = sig / math.sqrt(max(p2, 1e-30))
    return sig.astype(np.complex128)


# ===========================================================================
# 5. UMT-3 Differentiable O(N log N) Co-Channel Subspace Separator
# ===========================================================================

SeparationStatus = Literal["SEPARATED", "OVERLAP_UNRESOLVED"]


@dataclass(frozen=True)
class CochannelSeparatorConfig:
    """Configuration for the O(N log N) Differentiable Complex Subspace Separator."""

    smooth_bins: int = 15
    power_iters: int = 10
    stft_nfft: int = 128
    stft_hop: int = 64
    tf_nmf_iters: int = 14
    conj_null_sigma: float = 3.2
    nc_null_sigma: float = 4.0
    mp_excess_threshold: float = 2.05
    min_energy_balance: float = 0.06
    eps: float = 1e-8


@dataclass(frozen=True)
class CochannelSeparationResult:
    """Structured output from `CochannelSubspaceSeparator.separate(...)`."""

    stream_1: np.ndarray
    stream_2: np.ndarray
    status: SeparationStatus
    identifiability_confidence: float
    mechanism: str
    diagnostics: dict[str, float]
    elapsed_sec: float


def _fft_gaussian_smooth_1d(arr: np.ndarray, sigma_bins: float) -> np.ndarray:
    n = int(arr.shape[0])
    if n < 4 or sigma_bins <= 0.25:
        return arr.copy()
    freqs = np.fft.fftfreq(n)
    kernel_dual = np.exp(-2.0 * (math.pi * float(sigma_bins) * freqs) ** 2)
    if np.iscomplexobj(arr):
        return np.fft.ifft(np.fft.fft(arr) * kernel_dual)
    return np.fft.ifft(np.fft.fft(arr) * kernel_dual).real


def differentiable_power_iteration_2x2(
    r00: np.ndarray,
    r01: np.ndarray,
    r11: np.ndarray,
    *,
    n_iters: int = 10,
    eps: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = int(r00.shape[0])
    v0 = np.full(n, 0.78 + 0.0j, dtype=np.complex128)
    v1 = np.full(n, 0.44 + 0.44j, dtype=np.complex128)
    r10 = np.conj(r01)

    for _ in range(int(n_iters)):
        nv0 = r00 * v0 + r01 * v1
        nv1 = r10 * v0 + r11 * v1
        norm = np.sqrt(nv0.real ** 2 + nv0.imag ** 2 + nv1.real ** 2 + nv1.imag ** 2 + eps)
        v0 = nv0 / norm
        v1 = nv1 / norm

    rv0 = r00 * v0 + r01 * v1
    rv1 = r10 * v0 + r11 * v1
    lam1 = (np.conj(v0) * rv0 + np.conj(v1) * rv1).real

    u0 = -np.conj(v1)
    u1 = np.conj(v0)
    ru0 = r00 * u0 + r01 * u1
    ru1 = r10 * u0 + r11 * u1
    lam2 = (np.conj(u0) * ru0 + np.conj(u1) * ru1).real
    return lam1, lam2, v0, v1, u0, u1


def differentiable_power_iteration_3x3(
    R: np.ndarray,
    *,
    n_iters: int = 12,
    eps: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(R.shape[0])
    v = np.broadcast_to(
        np.array([0.70 + 0.0j, 0.45 + 0.30j, 0.30 - 0.36j], dtype=np.complex128),
        (n, 3),
    ).copy()
    v = v / np.sqrt(np.sum(v.real ** 2 + v.imag ** 2, axis=-1, keepdims=True) + eps)
    for _ in range(int(n_iters)):
        nv = (R @ v[:, :, None])[:, :, 0]
        norm = np.sqrt(np.sum(nv.real ** 2 + nv.imag ** 2, axis=-1, keepdims=True) + eps)
        v = nv / norm
    rv = (R @ v[:, :, None])[:, :, 0]
    lam1 = np.sum(np.conj(v) * rv, axis=-1).real

    R2 = R - lam1[:, None, None] * (v[:, :, None] * np.conj(v[:, None, :]))
    v2 = np.broadcast_to(
        np.array([0.30 - 0.30j, 0.72 + 0.0j, -0.35 + 0.42j], dtype=np.complex128),
        (n, 3),
    ).copy()
    proj = np.sum(np.conj(v) * v2, axis=-1, keepdims=True)
    v2 = v2 - proj * v
    v2 = v2 / np.sqrt(np.sum(v2.real ** 2 + v2.imag ** 2, axis=-1, keepdims=True) + eps)
    for _ in range(max(4, int(n_iters) // 2)):
        nv2 = (R2 @ v2[:, :, None])[:, :, 0]
        proj2 = np.sum(np.conj(v) * nv2, axis=-1, keepdims=True)
        nv2 = nv2 - proj2 * v
        norm2 = np.sqrt(np.sum(nv2.real ** 2 + nv2.imag ** 2, axis=-1, keepdims=True) + eps)
        v2 = nv2 / norm2
    rv2 = (R @ v2[:, :, None])[:, :, 0]
    lam2 = np.sum(np.conj(v2) * rv2, axis=-1).real
    return lam1, lam2, v


class _FreshConjugateOutput(tuple):
    """3-tuple `(stream_1, stream_2, diagnostics)` supporting both unpacking and attribute lookup."""

    @property
    def stream_1(self) -> np.ndarray:
        return self[0]

    @property
    def stream_2(self) -> np.ndarray:
        return self[1]

    @property
    def diagnostics(self) -> dict[str, float]:
        return self[2]


def differentiable_fresh_conjugate_forward(
    y: np.ndarray,
    *,
    shift_freq_norm: float = 0.0,
    smooth_bins: int = 15,
    power_iters: int = 10,
    eps: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Purely differentiable O(N log N) 2x2 Widely-Linear Conjugate FRESH subspace separator."""
    sig = np.asarray(y, dtype=np.complex128).reshape(-1)
    n = int(sig.shape[0])
    t = np.arange(n, dtype=np.float64)
    f_c = 0.5 * float(shift_freq_norm)
    demod = np.exp(-1j * 2.0 * math.pi * f_c * t)
    remod = np.conj(demod)
    y_al = sig * demod

    Y = np.fft.fft(y_al)
    idx_neg = (-np.arange(n)) % n
    Y_conj_mirror = np.conj(Y[idx_neg])

    sigma = max(1.0, float(smooth_bins) / 2.5)
    p00 = np.maximum(_fft_gaussian_smooth_1d(Y.real ** 2 + Y.imag ** 2, sigma), 0.0)
    p11 = np.maximum(
        _fft_gaussian_smooth_1d(Y_conj_mirror.real ** 2 + Y_conj_mirror.imag ** 2, sigma),
        0.0,
    )
    p01 = _fft_gaussian_smooth_1d(Y * np.conj(Y_conj_mirror), sigma)

    lam1, lam2, v1_0, v1_1, _, _ = differentiable_power_iteration_2x2(
        p00 + eps, p01, p11 + eps, n_iters=power_iters, eps=eps
    )

    proj1 = np.conj(v1_0) * Y + np.conj(v1_1) * Y_conj_mirror
    S1 = v1_0 * proj1

    coh_sq = (p01.real ** 2 + p01.imag ** 2) / (p00 * p11 + eps)
    gate_s1 = 1.0 / (1.0 + np.exp(-np.clip((coh_sq - 0.06) / 0.012, -30.0, 30.0)))
    S1_gated = gate_s1 * S1
    S2_gated = Y - S1_gated

    s1 = np.fft.ifft(S1_gated) * remod
    s2 = np.fft.ifft(S2_gated) * remod

    e1 = float(np.sum(s1.real ** 2 + s1.imag ** 2))
    e2 = float(np.sum(s2.real ** 2 + s2.imag ** 2))
    etot = max(e1 + e2, 1e-30)
    eig_gap = float(np.sum(np.maximum(lam1 - lam2, 0.0)) / max(float(np.sum(lam1 + lam2)), 1e-30))
    lam2_ratio = float(np.sum(np.maximum(lam2, 0.0)) / max(float(np.sum(lam1)), 1e-30))
    return _FreshConjugateOutput(
        (
            s1,
            s2,
            {
                "eig_gap": eig_gap,
                "lam2_over_lam1": lam2_ratio,
                "energy_balance": min(e1, e2) / etot,
                "mean_conj_coh_sq": float(np.mean(coh_sq)),
            },
        )
    )


def _stft_complex(y: np.ndarray, nfft: int = 128, hop: int = 64) -> tuple[np.ndarray, np.ndarray]:
    n = int(y.shape[0])
    win = np.hanning(nfft).astype(np.float64)
    pad_left = nfft // 2
    n_frames = max(1, math.ceil(n / float(hop)) + 1)
    total_len = (n_frames - 1) * hop + nfft
    pad_right = max(0, total_len - n - pad_left)
    y_pad = np.pad(y, (pad_left, pad_right), mode="constant")
    frames = np.stack([y_pad[i * hop : i * hop + nfft] * win for i in range(n_frames)], axis=0)
    Z = np.fft.fft(frames, axis=1)
    return Z, win


def _istft_complex(Z: np.ndarray, win: np.ndarray, n_orig: int, hop: int = 64) -> np.ndarray:
    n_frames, nfft = Z.shape
    td = np.fft.ifft(Z, axis=1)
    out_len = (n_frames - 1) * hop + nfft
    out = np.zeros(out_len, dtype=np.complex128)
    w_sum = np.zeros(out_len, dtype=np.float64)
    w2 = win * win
    for i in range(n_frames):
        st = i * hop
        out[st : st + nfft] += td[i] * win
        w_sum[st : st + nfft] += w2
    pad_left = nfft // 2
    out = out / np.maximum(w_sum, 1e-12)
    return out[pad_left : pad_left + n_orig]


def _differentiable_tf_subspace_forward(
    y: np.ndarray,
    *,
    nfft: int = 128,
    hop: int = 64,
    n_iters: int = 14,
    eps: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    sig = np.asarray(y, dtype=np.complex128).reshape(-1)
    n = int(sig.shape[0])
    nfft_eff = min(nfft, max(32, 1 << (n.bit_length() - 2)))
    hop_eff = max(1, nfft_eff // 2)

    Z, win = _stft_complex(sig, nfft=nfft_eff, hop=hop_eff)
    T_fr, F_bins = Z.shape
    P = Z.real ** 2 + Z.imag ** 2
    A = np.sqrt(P + eps)

    bin_mean_p = np.mean(P, axis=0)
    act_mask = bin_mean_p > 0.08 * float(np.max(bin_mean_p) + eps)
    n_act = int(np.sum(act_mask))
    if n_act < 4 or T_fr < 8:
        return sig.copy(), np.zeros_like(sig), {
            "mp_excess_ratio": 0.0,
            "frame_peak_over_med": 1.0,
            "energy_balance": 0.0,
            "subspace_decorr": 0.0,
        }

    A_act = A[:, act_mask]
    mu_a = np.mean(A_act, axis=0, keepdims=True)
    sd_a = np.std(A_act, axis=0, keepdims=True) + 1e-6
    A_std = (A_act - mu_a) / sd_a

    C_tf = (A_std.T @ A_std) / float(T_fr)
    v_mp = np.ones(n_act, dtype=np.float64) / math.sqrt(float(n_act))
    for _ in range(12):
        nv = C_tf @ v_mp
        v_mp = nv / (float(np.linalg.norm(nv)) + eps)
    lam_max_tf = float(v_mp @ (C_tf @ v_mp))

    C_tf2 = C_tf - lam_max_tf * np.outer(v_mp, v_mp)
    idx_alt = np.linspace(-1.0, 1.0, n_act)
    v_mp2 = idx_alt - float(np.dot(idx_alt, v_mp)) * v_mp
    v_mp2 = v_mp2 / (float(np.linalg.norm(v_mp2)) + eps)
    for _ in range(10):
        nv2 = C_tf2 @ v_mp2
        nv2 = nv2 - float(np.dot(nv2, v_mp)) * v_mp
        v_mp2 = nv2 / (float(np.linalg.norm(nv2)) + eps)

    t_eff = max(4.0, float(T_fr) / 1.5)
    mp_edge = (1.0 + math.sqrt(float(n_act) / t_eff)) ** 2
    mp_excess_ratio = lam_max_tf / max(mp_edge, 1e-6)

    P_act = P[:, act_mask]
    frame_med = np.median(P_act, axis=1) + eps
    frame_max = np.max(P_act, axis=1)
    frame_peak_over_med = float(np.median(frame_max / frame_med))
    peak_bins = np.argmax(P_act, axis=1).astype(np.float64)
    peak_bin_std = float(np.std(peak_bins))
    is_chirp_ridge = (frame_peak_over_med > 10.5) and (peak_bin_std > 0.15 * float(n_act))

    if not is_chirp_ridge:
        h1_act = np.maximum(np.abs(v_mp) + v_mp2, 0.03)
        h2_act = np.maximum(np.abs(v_mp) - v_mp2, 0.03)
        pos_e = float(np.sum(np.maximum(v_mp, 0.0) ** 2))
        neg_e = float(np.sum(np.maximum(-v_mp, 0.0) ** 2))
        if min(pos_e, neg_e) > 0.20:
            h1_act = np.maximum(v_mp, 0.03)
            h2_act = np.maximum(-v_mp, 0.03)
        h1 = np.full(F_bins, 1e-3, dtype=np.float64)
        h2 = np.full(F_bins, 1e-3, dtype=np.float64)
        h1[act_mask] = h1_act
        h2[act_mask] = h2_act
        H_basis = np.stack([h1, h2], axis=0)
        H_basis = H_basis / (np.sum(H_basis, axis=1, keepdims=True) + eps)
        W_act = np.maximum(A @ H_basis.T, 1e-4)
        for _ in range(int(n_iters) + 6):
            WH = W_act @ H_basis + eps
            W_act = W_act * ((A @ H_basis.T) / (WH @ H_basis.T + eps))
            WH = W_act @ H_basis + eps
            H_basis = H_basis * ((W_act.T @ A) / (W_act.T @ WH + eps))
            h_norm = np.sum(H_basis, axis=1, keepdims=True) + eps
            H_basis = H_basis / h_norm
            W_act = W_act * h_norm.T

        V1 = np.power(W_act[:, 0:1] * H_basis[0:1, :] + eps, 2.5)
        V2 = np.power(W_act[:, 1:2] * H_basis[1:2, :] + eps, 2.5)
    else:
        bg = np.mean(P, axis=0, keepdims=True) * 0.40
        for _ in range(10):
            w_bg = 1.0 / (1.0 + (P / (bg + eps)) ** 2)
            bg = np.sum(w_bg * P, axis=0, keepdims=True) / (np.sum(w_bg, axis=0, keepdims=True) + eps)
        thresh = 1.5 * bg
        diff_p = P - thresh
        scale_b = np.maximum(0.30 * bg, eps)
        excess = scale_b * np.log1p(np.exp(np.clip(diff_p / scale_b, -30.0, 30.0)))
        V1 = excess ** 2
        V2 = thresh ** 2

    M1 = V1 / (V1 + V2 + eps)
    M2 = 1.0 - M1

    s1 = _istft_complex(Z * M1, win, n_orig=n, hop=hop_eff)
    s2 = _istft_complex(Z * M2, win, n_orig=n, hop=hop_eff)

    e1 = float(np.sum(s1.real ** 2 + s1.imag ** 2))
    e2 = float(np.sum(s2.real ** 2 + s2.imag ** 2))
    etot = max(e1 + e2, 1e-30)
    inner = abs(complex(np.vdot(s1, s2))) / (math.sqrt(max(e1 * e2, 1e-30)))
    return s1, s2, {
        "mp_excess_ratio": float(mp_excess_ratio),
        "frame_peak_over_med": float(frame_peak_over_med),
        "energy_balance": float(min(e1, e2) / etot),
        "subspace_decorr": float(1.0 - min(inner, 1.0)),
        "is_chirp_ridge": 1.0 if is_chirp_ridge else 0.0,
    }


def _differentiable_cyclic_shift_forward(
    y: np.ndarray,
    *,
    shift_bins: int,
    smooth_bins: int = 15,
    power_iters: int = 10,
    eps: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    sig = np.asarray(y, dtype=np.complex128).reshape(-1)
    n = int(sig.shape[0])
    Y = np.fft.fft(sig)
    Y_p = np.roll(Y, int(shift_bins))
    Y_m = np.roll(Y, -int(shift_bins))
    U = np.stack([Y, Y_p, Y_m], axis=1)

    sigma = max(1.0, float(smooth_bins) / 2.5)
    R = np.empty((n, 3, 3), dtype=np.complex128)
    for i in range(3):
        for j in range(i, 3):
            prod = U[:, i] * np.conj(U[:, j])
            sm = _fft_gaussian_smooth_1d(prod, sigma)
            R[:, i, j] = sm
            if i == j:
                R[:, i, i] = np.maximum(sm.real, 0.0) + eps
            else:
                R[:, j, i] = np.conj(sm)

    lam1, lam2, v1 = differentiable_power_iteration_3x3(R, n_iters=power_iters, eps=eps)
    proj1 = np.sum(np.conj(v1) * U, axis=1)
    S1 = v1[:, 0] * proj1
    c_p = np.abs(R[:, 0, 1]) ** 2 / (R[:, 0, 0].real * R[:, 1, 1].real + eps)
    c_m = np.abs(R[:, 0, 2]) ** 2 / (R[:, 0, 0].real * R[:, 2, 2].real + eps)
    cyc_coh = np.maximum(c_p, c_m)
    gate = cyc_coh / (cyc_coh + 0.12)
    S1_g = gate * S1
    S2_g = Y - S1_g

    s1 = np.fft.ifft(S1_g)
    s2 = np.fft.ifft(S2_g)
    e1 = float(np.sum(s1.real ** 2 + s1.imag ** 2))
    e2 = float(np.sum(s2.real ** 2 + s2.imag ** 2))
    etot = max(e1 + e2, 1e-30)
    eig_gap = float(np.sum(np.maximum(lam1 - lam2, 0.0)) / max(float(np.sum(lam1 + lam2)), 1e-30))
    return s1, s2, {
        "eig_gap": eig_gap,
        "energy_balance": float(min(e1, e2) / etot),
        "mean_cyc_coh": float(np.mean(cyc_coh)),
    }


def compute_separation_sir_db(
    est_1: np.ndarray,
    est_2: np.ndarray,
    ref_1: np.ndarray,
    ref_2: np.ndarray,
) -> dict[str, float]:
    """Permutation-invariant BSS-Eval SIR (and SDR) evaluation in dB."""
    r1 = np.asarray(ref_1, dtype=np.complex128).reshape(-1)
    r2 = np.asarray(ref_2, dtype=np.complex128).reshape(-1)
    e1 = np.asarray(est_1, dtype=np.complex128).reshape(-1)
    e2 = np.asarray(est_2, dtype=np.complex128).reshape(-1)

    def _pair_metrics(est: np.ndarray, target: np.ndarray, interf: np.ndarray) -> tuple[float, float]:
        A = np.stack([target, interf], axis=1)
        coef, _, _, _ = np.linalg.lstsq(A, est, rcond=None)
        s_tgt = coef[0] * target
        s_int = coef[1] * interf
        e_tot = est - s_tgt
        p_tgt = float(np.sum(s_tgt.real ** 2 + s_tgt.imag ** 2))
        p_int = float(np.sum(s_int.real ** 2 + s_int.imag ** 2))
        p_tot = float(np.sum(e_tot.real ** 2 + e_tot.imag ** 2))
        sir = float(10.0 * math.log10(max(p_tgt, 1e-30) / max(p_int, 1e-30)))
        sdr = float(10.0 * math.log10(max(p_tgt, 1e-30) / max(p_tot, 1e-30)))
        return min(sir, 60.0), min(sdr, 60.0)

    sir_d1, sdr_d1 = _pair_metrics(e1, r1, r2)
    sir_d2, sdr_d2 = _pair_metrics(e2, r2, r1)
    sir_s1, sdr_s1 = _pair_metrics(e1, r2, r1)
    sir_s2, sdr_s2 = _pair_metrics(e2, r1, r2)

    if 0.5 * (sir_d1 + sir_d2) >= 0.5 * (sir_s1 + sir_s2):
        sir_1, sir_2 = sir_d1, sir_d2
        sdr_1, sdr_2 = sdr_d1, sdr_d2
        perm = 0
    else:
        sir_1, sir_2 = sir_s1, sir_s2
        sdr_1, sdr_2 = sdr_s1, sdr_s2
        perm = 1

    mix = r1 + r2
    in_sir_1, in_sdr_1 = _pair_metrics(mix, r1, r2)
    in_sir_2, in_sdr_2 = _pair_metrics(mix, r2, r1)
    in_sir_mean = 0.5 * (in_sir_1 + in_sir_2)
    in_sdr_mean = 0.5 * (in_sdr_1 + in_sdr_2)
    out_sir_mean = 0.5 * (sir_1 + sir_2)
    out_sdr_mean = 0.5 * (sdr_1 + sdr_2)
    return {
        "input_sir_mean_db": float(in_sir_mean),
        "output_sir_1_db": float(sir_1),
        "output_sir_2_db": float(sir_2),
        "output_sir_mean_db": float(out_sir_mean),
        "sir_gain_mean_db": float(out_sir_mean - in_sir_mean),
        "input_sdr_mean_db": float(in_sdr_mean),
        "output_sdr_1_db": float(sdr_1),
        "output_sdr_2_db": float(sdr_2),
        "output_sdr_mean_db": float(out_sdr_mean),
        "sdr_gain_mean_db": float(out_sdr_mean - in_sdr_mean),
        "best_permutation": float(perm),
    }


def compute_spectral_iou(s1: np.ndarray, s2: np.ndarray, nfft: int = 256) -> float:
    a = np.asarray(s1, dtype=np.complex128).reshape(-1)
    b = np.asarray(s2, dtype=np.complex128).reshape(-1)
    nfft_eff = min(nfft, max(32, 1 << (min(a.size, b.size).bit_length() - 1)))

    def _mask(x: np.ndarray) -> np.ndarray:
        step = max(1, nfft_eff // 2)
        win = np.hanning(nfft_eff)
        if x.size < nfft_eff:
            p = np.abs(np.fft.fft(x, n=nfft_eff)) ** 2
        else:
            st = range(0, x.size - nfft_eff + 1, step)
            fr = np.stack([x[i : i + nfft_eff] * win for i in st], axis=0)
            p = np.mean(np.abs(np.fft.fft(fr, axis=1)) ** 2, axis=0)
        return p >= 0.06 * float(np.max(p) + 1e-30)

    m1 = _mask(a)
    m2 = _mask(b)
    inter = int(np.sum(m1 & m2))
    union = int(np.sum(m1 | m2))
    return float(inter) / float(max(union, 1))


def _refine_fft_peak_freq(mag: np.ndarray, nfft: int, k_peak: int, *, signed: bool = True) -> float:
    """Parabolic sub-bin interpolation around an FFT magnitude peak."""
    km = (k_peak - 1) % nfft
    kp = (k_peak + 1) % nfft
    denom = float(mag[km] - 2.0 * mag[k_peak] + mag[kp])
    delta = (
        float(np.clip(0.5 * (mag[km] - mag[kp]) / denom, -0.5, 0.5))
        if abs(denom) > 1e-12
        else 0.0
    )
    k_val = (k_peak if (not signed or k_peak < nfft // 2) else k_peak - nfft)
    return (float(k_val) + delta) / float(nfft)


def _detect_fundamental_cyclic_rates(y: np.ndarray, n: int) -> list[tuple[float, float]]:
    """Detect distinct non-harmonic fundamental baud cyclic rates in O(N log N).

    Combines `|y|^2` (RRC/shaped envelopes) and `|dy|^2 = |y[n]-y[n-1]|^2`
    (constant-modulus PSK symbol-transition edges) via 2x zero-padded rfft,
    collapses integer harmonics onto their fundamental, and returns sorted
    `(freq_norm, snr_local)` pairs.
    """
    dy = np.diff(y, prepend=y[0])
    sources = (
        (y.real ** 2 + y.imag ** 2, float(np.sum(y.real ** 2 + y.imag ** 2))),
        (dy.real ** 2 + dy.imag ** 2, float(np.sum(dy.real ** 2 + dy.imag ** 2))),
    )
    nfft_dy = 1 << (2 * n - 1).bit_length()
    k_lo = max(16, int(round(nfft_dy / 20.0)))
    k_hi = min(nfft_dy // 2 - 2, int(round(nfft_dy * 0.44)))
    if k_hi <= k_lo + 32:
        return []

    raw_cands: list[tuple[float, float]] = []
    tol_bins = max(16, nfft_dy // 96)
    for arr, etot in sources:
        if etot <= 1e-30:
            continue
        spec = np.abs(np.fft.rfft(arr - np.mean(arr), n=nfft_dy))
        band = spec[k_lo:k_hi].copy()
        bg_rad = max(16, min(64, band.size // 16))
        kern = np.ones(2 * bg_rad + 1, dtype=np.float64) / float(2 * bg_rad + 1)
        local_bg = np.convolve(np.pad(band, bg_rad, mode="edge"), kern, mode="valid") + 1e-12
        norm_band = band / local_bg
        nb = norm_band.copy()
        for _ in range(6):
            rel = int(np.argmax(nb))
            snr_loc = float(nb[rel])
            raw_mag = float(band[rel]) / max(etot, 1e-30)
            k_abs = k_lo + rel
            if snr_loc > 6.5 and raw_mag >= 0.03:
                k_fund = k_abs
                snr_fund = snr_loc
                for mult in (4, 3, 2):
                    k_sub = int(round(float(k_abs) / float(mult)))
                    if k_lo <= k_sub < k_hi:
                        rel_sub = k_sub - k_lo
                        lo_s = max(0, rel_sub - 6)
                        hi_s = min(norm_band.size, rel_sub + 7)
                        sub_slice = norm_band[lo_s:hi_s]
                        sub_snr = float(np.max(sub_slice))
                        if sub_snr > 5.0:
                            k_fund = k_lo + lo_s + int(np.argmax(sub_slice))
                            snr_fund = sub_snr
                            break
                f_fund = _refine_fft_peak_freq(spec, nfft_dy, k_fund, signed=False)
                raw_cands.append((f_fund, snr_fund))
            lo_m = max(0, rel - tol_bins)
            hi_m = min(nb.size, rel + tol_bins)
            nb[lo_m:hi_m] = 0.0

    raw_cands.sort(key=lambda item: item[1], reverse=True)
    funds: list[tuple[float, float]] = []
    f_tol = float(tol_bins) / float(nfft_dy)
    for f_cur, snr_cur in raw_cands:
        is_new = True
        for f_prev, _ in funds:
            if abs(f_cur - f_prev) < f_tol:
                is_new = False
                break
            ratio = max(f_cur, f_prev) / max(min(f_cur, f_prev), 1e-9)
            if abs(ratio - round(ratio)) < 0.05 and round(ratio) <= 6:
                is_new = False
                break
        if is_new:
            funds.append((f_cur, snr_cur))
    return funds


def _solve_dual_bpsk_cg(
    y: np.ndarray,
    u1: np.ndarray,
    u2: np.ndarray,
    *,
    lam: float = 0.15,
    n_cg: int = 40,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Pure-NumPy O(N) CG solver for widely-linear dual-carrier BPSK separation."""
    n = int(y.shape[0])
    re1 = (y * np.conj(u1)).real
    re2 = (y * np.conj(u2)).real
    cd = u1.real * u2.real + u1.imag * u2.imag

    def _matvec(vec: np.ndarray) -> np.ndarray:
        a1 = vec[:n]
        a2 = vec[n:]
        d1 = np.diff(a1)
        l1 = np.zeros_like(a1)
        l1[:-1] -= d1
        l1[1:] += d1
        d2 = np.diff(a2)
        l2 = np.zeros_like(a2)
        l2[:-1] -= d2
        l2[1:] += d2
        return np.concatenate([a1 + lam * l1 + cd * a2, cd * a1 + a2 + lam * l2])

    b = np.concatenate([re1, re2])
    x = np.zeros_like(b)
    r = b - _matvec(x)
    p = r.copy()
    rsold = float(np.dot(r, r))
    for _ in range(int(n_cg)):
        ap = _matvec(p)
        alpha = rsold / max(float(np.dot(p, ap)), 1e-30)
        x = x + alpha * p
        r = r - alpha * ap
        rsnew = float(np.dot(r, r))
        if rsnew < 1e-12 * rsold:
            break
        p = r + (rsnew / max(rsold, 1e-30)) * p
        rsold = rsnew

    s1 = x[:n] * u1
    s2 = y - s1
    e1 = float(np.sum(s1.real ** 2 + s1.imag ** 2))
    e2 = float(np.sum(s2.real ** 2 + s2.imag ** 2))
    etot = max(e1 + e2, 1e-30)
    return s1, s2, {"energy_balance": float(min(e1, e2) / etot)}


def _multi_shift_cyclic_fresh_cont(
    y: np.ndarray,
    alpha_freq: float,
    *,
    n_harm: int = 3,
    sigma: float = 28.0,
    eps: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Continuous-shift multi-harmonic O(N log N) Cyclic FRESH LMMSE separator."""
    sig = np.asarray(y, dtype=np.complex128).reshape(-1)
    n = int(sig.shape[0])
    t = np.arange(n, dtype=np.float64)
    Y = np.fft.fft(sig)
    shifts = [0.0]
    for m in range(1, int(n_harm) + 1):
        shifts.extend([float(m) * float(alpha_freq), -float(m) * float(alpha_freq)])
    m_dim = len(shifts)
    u_mat = np.stack(
        [Y if s == 0.0 else np.fft.fft(sig * np.exp(1j * 2.0 * math.pi * s * t)) for s in shifts],
        axis=1,
    )
    r_mat = np.empty((n, m_dim, m_dim), dtype=np.complex128)
    for i in range(m_dim):
        for j in range(i, m_dim):
            sm = _fft_gaussian_smooth_1d(u_mat[:, i] * np.conj(u_mat[:, j]), sigma)
            if i == j:
                r_mat[:, i, i] = np.maximum(sm.real, 0.0) + eps
            else:
                r_mat[:, i, j] = sm
                r_mat[:, j, i] = np.conj(sm)

    num = np.zeros(n, dtype=np.float64)
    den = np.zeros(n, dtype=np.float64) + 1e-12
    for i in range(1, m_dim):
        for j in range(i + 1, m_dim):
            w_ij = np.abs(r_mat[:, i, j]) ** 2
            num += np.maximum((r_mat[:, 0, i] * r_mat[:, i, j] * np.conj(r_mat[:, 0, j])).real, 0.0)
            den += w_ij
    p1_est = np.minimum(num / den, r_mat[:, 0, 0].real)
    r_vec = np.conj(r_mat[:, 0, :]).copy()
    r_vec[:, 0] = p1_est
    w = np.linalg.solve(r_mat, r_vec[:, :, None])[:, :, 0]
    s1_spec = np.sum(np.conj(w) * u_mat, axis=1)
    s2_spec = Y - s1_spec

    s1 = np.fft.ifft(s1_spec)
    s2 = np.fft.ifft(s2_spec)
    e1 = float(np.sum(s1.real ** 2 + s1.imag ** 2))
    e2 = float(np.sum(s2.real ** 2 + s2.imag ** 2))
    etot = max(e1 + e2, 1e-30)
    c_p = np.abs(r_mat[:, 0, 1]) ** 2 / (r_mat[:, 0, 0].real * r_mat[:, 1, 1].real + eps)
    c_m = np.abs(r_mat[:, 0, 2]) ** 2 / (r_mat[:, 0, 0].real * r_mat[:, 2, 2].real + eps)
    mean_cyc_coh = float(np.mean(np.maximum(c_p, c_m)))
    return s1, s2, {
        "energy_balance": float(min(e1, e2) / etot),
        "mean_cyc_coh": mean_cyc_coh,
    }


def _wl_dual_cyclic_fresh(
    y: np.ndarray,
    f_c1: float,
    th1: float,
    alpha_list: Sequence[float],
    *,
    sigma: float = 32.0,
    eps: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Continuous-shift Joint Widely-Linear + Dual-Cyclic FRESH LMMSE separator."""
    sig = np.asarray(y, dtype=np.complex128).reshape(-1)
    n = int(sig.shape[0])
    t = np.arange(n, dtype=np.float64)
    u1 = np.exp(1j * (2.0 * math.pi * float(f_c1) * t + float(th1)))
    y1 = sig * np.conj(u1)
    Y1 = np.fft.fft(y1)
    idx_neg = (-np.arange(n)) % n
    Y1_m = np.conj(Y1[idx_neg])

    # Identify which cyclic rate belongs to the conjugate-symmetric (BPSK) component
    scored: list[tuple[float, float]] = []
    for a in alpha_list:
        ys = np.fft.fft(y1 * np.exp(1j * 2.0 * math.pi * float(a) * t))
        c_conj = _fft_gaussian_smooth_1d(Y1_m * np.conj(ys), sigma)
        sc = float(np.sum(c_conj.real ** 2 + c_conj.imag ** 2))
        scored.append((sc, float(a)))
    scored.sort(key=lambda item: item[0], reverse=True)
    a_primary = scored[0][1]
    other_alphas = [a for _, a in scored[1:]]

    cols = [Y1, Y1_m]
    for m in (1, -1, 2, -2):
        ys1 = np.fft.fft(y1 * np.exp(1j * 2.0 * math.pi * (float(m) * a_primary) * t))
        cols.append(ys1)
        cols.append(np.conj(ys1[idx_neg]))
    n_primary_cols = len(cols)
    for a_extra in other_alphas[:1]:
        for m in (1, -1, 2, -2):
            cols.append(np.fft.fft(y1 * np.exp(1j * 2.0 * math.pi * (float(m) * a_extra) * t)))

    u_mat = np.stack(cols, axis=1)
    m_dim = u_mat.shape[1]
    r_mat = np.empty((n, m_dim, m_dim), dtype=np.complex128)
    for i in range(m_dim):
        for j in range(i, m_dim):
            sm = _fft_gaussian_smooth_1d(u_mat[:, i] * np.conj(u_mat[:, j]), sigma)
            if i == j:
                r_mat[:, i, i] = np.maximum(sm.real, 0.0) + eps
            else:
                r_mat[:, i, j] = sm
                r_mat[:, j, i] = np.conj(sm)

    p1_0 = np.maximum(r_mat[:, 0, 1].real, 0.0)
    r_vec = np.conj(r_mat[:, 0, :]).copy()
    r_vec[:, 0] = p1_0
    r_vec[:, 1] = np.conj(r_mat[:, 0, 1])
    if m_dim > n_primary_cols:
        r_vec[:, n_primary_cols:] = 0.0
    w = np.linalg.solve(r_mat, r_vec[:, :, None])[:, :, 0]
    s1_hat_spec = np.sum(np.conj(w) * u_mat, axis=1)
    s1 = np.fft.ifft(s1_hat_spec) * u1
    s2 = sig - s1
    e1 = float(np.sum(s1.real ** 2 + s1.imag ** 2))
    e2 = float(np.sum(s2.real ** 2 + s2.imag ** 2))
    etot = max(e1 + e2, 1e-30)
    return s1, s2, {"energy_balance": float(min(e1, e2) / etot)}


class CochannelSubspaceSeparator:
    """O(N log N) Differentiable Complex Subspace Co-Channel Separator with Honest Abstention."""

    def __init__(self, config: CochannelSeparatorConfig | None = None) -> None:
        self.config = config if config is not None else CochannelSeparatorConfig()

    def separate(self, iq_mixture: np.ndarray) -> CochannelSeparationResult:
        t0 = time.perf_counter()
        cfg = self.config
        arr = np.asarray(iq_mixture)
        if np.iscomplexobj(arr):
            y = arr.astype(np.complex128, copy=False).reshape(-1)
        elif arr.ndim >= 1 and arr.shape[-1] == 2:
            y = (arr[..., 0].astype(np.float64) + 1j * arr[..., 1].astype(np.float64)).reshape(-1)
        else:
            raise ValueError(f"Unsupported IQ input shape={arr.shape}, dtype={arr.dtype}")

        n = int(y.shape[0])
        y_orig = y
        y_dc = np.mean(y_orig) if n > 0 else 0.0 + 0.0j
        y = y_orig - y_dc
        total_energy = float(np.sum(y.real ** 2 + y.imag ** 2))
        if n < 64 or total_energy <= 1e-24:
            return CochannelSeparationResult(
                stream_1=y_orig.copy(),
                stream_2=np.zeros_like(y_orig),
                status="OVERLAP_UNRESOLVED",
                identifiability_confidence=0.0,
                mechanism="UNRESOLVED_NO_SIGNAL",
                diagnostics={"total_energy": total_energy},
                elapsed_sec=time.perf_counter() - t0,
            )

        # Step 1: Conjugate cyclic peak detection (sub-bin refined 2x zero-padded FFT)
        nfft_2 = 1 << (2 * n - 1).bit_length()
        t_idx = np.arange(n, dtype=np.float64)
        y_sq = y * y
        z_conj = np.abs(np.fft.fft(y_sq, n=nfft_2)) / total_energy
        k_conj_peak = int(np.argmax(z_conj))
        conj_peak_val = float(z_conj[k_conj_peak])
        conj_freq_norm = _refine_fft_peak_freq(z_conj, nfft_2, k_conj_peak, signed=True)
        null_conj_scale = math.sqrt(math.log(max(n, 16)) / float(n))
        conj_z_score = conj_peak_val / max(null_conj_scale, 1e-12)

        # Check for a second distinct conjugate cyclic peak (e.g., dual-CFO BPSK+BPSK)
        z_conj_masked = z_conj.copy()
        rad_mask = max(16, nfft_2 // 48)
        for dk in range(-rad_mask, rad_mask + 1):
            z_conj_masked[(k_conj_peak + dk) % nfft_2] = 0.0
        k_conj_peak2 = int(np.argmax(z_conj_masked))
        conj_peak_val2 = float(z_conj_masked[k_conj_peak2])
        conj_freq_norm2 = _refine_fft_peak_freq(z_conj, nfft_2, k_conj_peak2, signed=True)
        conj_z_score2 = conj_peak_val2 / max(null_conj_scale, 1e-12)

        # Step 2: Non-conjugate fundamental baud cyclic rate detection (|y|^2 & |dy|^2)
        nc_peaks = _detect_fundamental_cyclic_rates(y, n)
        has_single_shared_cyclic = len(nc_peaks) == 1
        has_two_distinct_cyclic = len(nc_peaks) >= 2

        # Step 3: Pathway A — Widely-Linear Conjugate FRESH
        single_noncircular_rank1 = False
        if conj_z_score > cfg.conj_null_sigma:
            s1_wl, s2_wl, diag_wl = differentiable_fresh_conjugate_forward(
                y,
                shift_freq_norm=conj_freq_norm,
                smooth_bins=cfg.smooth_bins,
                power_iters=cfg.power_iters,
                eps=cfg.eps,
            )
            if (
                conj_peak_val >= 0.20
                and diag_wl["mean_conj_coh_sq"] >= 0.14
                and diag_wl["energy_balance"] >= cfg.min_energy_balance
                and diag_wl["lam2_over_lam1"] >= 0.06
                and diag_wl["eig_gap"] >= 0.12
            ):
                f_c1 = 0.5 * conj_freq_norm
                th1 = 0.5 * float(np.angle(np.sum(y_sq * np.exp(-1j * 4.0 * math.pi * f_c1 * t_idx))))
                if conj_z_score2 > cfg.conj_null_sigma and conj_peak_val2 >= 0.12:
                    f_c2 = 0.5 * conj_freq_norm2
                    th2 = 0.5 * float(np.angle(np.sum(y_sq * np.exp(-1j * 4.0 * math.pi * f_c2 * t_idx))))
                    u1 = np.exp(1j * (2.0 * math.pi * f_c1 * t_idx + th1))
                    u2 = np.exp(1j * (2.0 * math.pi * f_c2 * t_idx + th2))
                    s1_2b, s2_2b, diag_2b = _solve_dual_bpsk_cg(y, u1, u2)
                    if diag_2b["energy_balance"] >= cfg.min_energy_balance:
                        s1_wl, s2_wl = s1_2b, s2_2b
                        diag_wl["energy_balance"] = diag_2b["energy_balance"]
                elif nc_peaks:
                    alphas = [f_a for f_a, _ in nc_peaks]
                    s1_dc, s2_dc, diag_dc = _wl_dual_cyclic_fresh(y, f_c1, th1, alphas)
                    if diag_dc["energy_balance"] >= cfg.min_energy_balance:
                        s1_wl, s2_wl = s1_dc, s2_dc
                        diag_wl["energy_balance"] = diag_dc["energy_balance"]

                conf = float(
                    np.clip(
                        0.55
                        + 0.25 * min(1.0, (conj_z_score - cfg.conj_null_sigma) / 5.0)
                        + 0.20 * min(1.0, diag_wl["eig_gap"] / 0.45),
                        0.55,
                        0.99,
                    )
                )
                diag_wl.update(
                    {
                        "conj_peak_val": conj_peak_val,
                        "conj_z_score": conj_z_score,
                        "n_distinct_nc_peaks": float(len(nc_peaks)),
                    }
                )
                return CochannelSeparationResult(
                    stream_1=s1_wl + y_dc,
                    stream_2=s2_wl,
                    status="SEPARATED",
                    identifiability_confidence=conf,
                    mechanism="WIDELY_LINEAR_CONJUGATE_FRESH",
                    diagnostics=diag_wl,
                    elapsed_sec=time.perf_counter() - t0,
                )
            if conj_peak_val >= 0.35 and diag_wl["lam2_over_lam1"] < 0.06:
                single_noncircular_rank1 = True

        # Pathway B — Non-Conjugate Distinct Cyclic-Rate FRESH Subspace
        if (not single_noncircular_rank1) and has_two_distinct_cyclic:
            alpha1 = nc_peaks[0][0]
            s1_nc, s2_nc, diag_nc = _multi_shift_cyclic_fresh_cont(
                y,
                alpha_freq=alpha1,
                n_harm=3,
                sigma=28.0,
            )
            if (
                diag_nc["energy_balance"] >= cfg.min_energy_balance
                and diag_nc["mean_cyc_coh"] >= 0.04
            ):
                conf = float(
                    np.clip(
                        0.55 + 0.35 * min(1.0, diag_nc["mean_cyc_coh"] / 0.25),
                        0.55,
                        0.96,
                    )
                )
                diag_nc.update(
                    {
                        "conj_z_score": conj_z_score,
                        "n_distinct_nc_peaks": float(len(nc_peaks)),
                        "nc_peak1_snr": nc_peaks[0][1],
                        "nc_peak2_snr": nc_peaks[1][1],
                    }
                )
                return CochannelSeparationResult(
                    stream_1=s1_nc + y_dc,
                    stream_2=s2_nc,
                    status="SEPARATED",
                    identifiability_confidence=conf,
                    mechanism="CYCLIC_SHIFT_SUBSPACE",
                    diagnostics=diag_nc,
                    elapsed_sec=time.perf_counter() - t0,
                )

        # Pathway C — STFT Time-Frequency Subspace + Marchenko-Pastur Gate
        s1_tf, s2_tf, diag_tf = _differentiable_tf_subspace_forward(
            y,
            nfft=cfg.stft_nfft,
            hop=cfg.stft_hop,
            n_iters=cfg.tf_nmf_iters,
            eps=cfg.eps,
        )
        diag_tf.update(
            {
                "conj_peak_val": conj_peak_val,
                "conj_z_score": conj_z_score,
                "n_distinct_nc_peaks": float(len(nc_peaks)),
            }
        )

        if (
            (not single_noncircular_rank1)
            and diag_tf["mp_excess_ratio"] >= cfg.mp_excess_threshold
            and diag_tf["energy_balance"] >= cfg.min_energy_balance
            and diag_tf["subspace_decorr"] >= 0.25
        ):
            if has_single_shared_cyclic:
                alpha1 = nc_peaks[0][0]
                _, s1_res, _ = _multi_shift_cyclic_fresh_cont(
                    y,
                    alpha_freq=alpha1,
                    n_harm=3,
                    sigma=32.0,
                )
                z_stft, win_stft = _stft_complex(s1_res, nfft=64, hop=16)
                p_stft = z_stft.real ** 2 + z_stft.imag ** 2
                bg = np.mean(p_stft, axis=0, keepdims=True) * 0.40
                for _ in range(10):
                    w_bg = 1.0 / (1.0 + (p_stft / (bg + 1e-10)) ** 2)
                    bg = np.sum(w_bg * p_stft, axis=0, keepdims=True) / (
                        np.sum(w_bg, axis=0, keepdims=True) + 1e-10
                    )
                m1 = np.maximum(p_stft - 0.8 * bg, 0.0) / (p_stft + 1e-10)
                s1_clean = _istft_complex(z_stft * m1, win_stft, n_orig=n, hop=16)
                s2_clean = y - s1_clean
                e1_c = float(np.sum(s1_clean.real ** 2 + s1_clean.imag ** 2))
                e2_c = float(np.sum(s2_clean.real ** 2 + s2_clean.imag ** 2))
                eb_c = min(e1_c, e2_c) / max(e1_c + e2_c, 1e-30)
                if eb_c >= cfg.min_energy_balance:
                    s1_tf, s2_tf = s1_clean, s2_clean
                    diag_tf["energy_balance"] = eb_c

            conf = float(
                np.clip(
                    0.52
                    + 0.30 * min(1.0, (diag_tf["mp_excess_ratio"] - cfg.mp_excess_threshold) / 3.0)
                    + 0.15 * min(1.0, diag_tf["subspace_decorr"]),
                    0.52,
                    0.98,
                )
            )
            return CochannelSeparationResult(
                stream_1=s1_tf + y_dc,
                stream_2=s2_tf,
                status="SEPARATED",
                identifiability_confidence=conf,
                mechanism="TIME_FREQ_SUBSPACE",
                diagnostics=diag_tf,
                elapsed_sec=time.perf_counter() - t0,
            )

        # Step 4: Honest Abstention
        p_mean = total_energy / float(n)
        c42_abs = abs(float(np.mean((y.real ** 2 + y.imag ** 2) ** 2)) - 2.0 * (p_mean ** 2)) / (
            p_mean ** 2 + 1e-30
        )
        diag_tf["kurtosis_c42_abs"] = float(c42_abs)

        if has_single_shared_cyclic and not single_noncircular_rank1:
            reason = "UNRESOLVED_COINCIDENT_CYCLIC_SUPPORT"
        elif c42_abs < 0.18 and conj_z_score <= cfg.conj_null_sigma:
            reason = "UNRESOLVED_IDENTICAL_GAUSSIAN"
        else:
            reason = "UNRESOLVED_LOW_IDENTIFIABILITY"

        conf_low = float(
            np.clip(
                0.35 * min(1.0, diag_tf["mp_excess_ratio"] / max(cfg.mp_excess_threshold, 1e-6)),
                0.0,
                0.42,
            )
        )
        return CochannelSeparationResult(
            stream_1=y_orig.copy(),
            stream_2=np.zeros_like(y_orig),
            status="OVERLAP_UNRESOLVED",
            identifiability_confidence=conf_low,
            mechanism=reason,
            diagnostics=diag_tf,
            elapsed_sec=time.perf_counter() - t0,
        )


# ===========================================================================
# 6. R304-L2 Adaptive Active Re-Read Controller
# ===========================================================================

@dataclass(frozen=True)
class RereadConfig:
    """R304-L2 slack-gated adaptive active re-read parameters."""

    slack_epsilon: float = 0.18
    max_reread_windows: int = 3
    reread_window_samples: int = 4096
    max_reread_fraction: float = 0.35
    mp_band_margin: float = 0.45
    conformal_p_margin: float = 0.06
    conformal_alpha: float = 0.05
    mp_excess_threshold: float = 2.05
    budget_scale_c: float = 0.18

    def __post_init__(self) -> None:
        if not (0.0 < self.slack_epsilon < 1.0):
            raise ValueError(f"slack_epsilon must be in (0, 1), got {self.slack_epsilon}")
        if self.max_reread_windows < 1:
            raise ValueError(f"max_reread_windows must be >= 1, got {self.max_reread_windows}")
        if self.reread_window_samples < 64:
            raise ValueError(f"reread_window_samples must be >= 64, got {self.reread_window_samples}")
        if not (0.0 < self.max_reread_fraction <= 1.0):
            raise ValueError(f"max_reread_fraction must be in (0, 1], got {self.max_reread_fraction}")


@dataclass(frozen=True)
class RereadDecision:
    """Structured telemetry and fused refinement output from `AdaptiveRereadController`."""

    reread_triggered: bool
    trigger_reason: str
    slack_epsilon: float
    observed_uncertainty: float
    reread_budget_k: int
    selected_windows: tuple[tuple[int, int], ...]
    reread_passes: int
    reread_samples_ratio: float
    refined_features: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "reread_triggered": bool(self.reread_triggered),
            "trigger_reason": str(self.trigger_reason),
            "slack_epsilon": float(self.slack_epsilon),
            "observed_uncertainty": float(self.observed_uncertainty),
            "reread_budget_k": int(self.reread_budget_k),
            "selected_windows": [list(w) for w in self.selected_windows],
            "reread_passes": int(self.reread_passes),
            "reread_samples_ratio": float(self.reread_samples_ratio),
            "has_refined_features": self.refined_features is not None,
        }


class AdaptiveRereadController:
    """R304-L2 prompt-blind slack-gated adaptive active re-read controller."""

    def __init__(self, config: RereadConfig | None = None) -> None:
        self.config = config if config is not None else RereadConfig()

    @staticmethod
    def _to_complex_1d(iq: np.ndarray) -> np.ndarray:
        arr = np.asarray(iq)
        if np.iscomplexobj(arr):
            return arr.astype(np.complex128, copy=False).reshape(-1)
        if arr.ndim >= 1 and arr.shape[-1] == 2:
            return (arr[..., 0].astype(np.float64) + 1j * arr[..., 1].astype(np.float64)).reshape(-1)
        return arr.astype(np.complex128, copy=False).reshape(-1)

    def _compute_burst_profile(self, x: np.ndarray, frame_len: int = 256) -> dict[str, Any]:
        n = int(x.shape[0])
        fl = min(frame_len, max(32, n // 16))
        n_frames = max(1, n // fl)
        trimmed = x[: n_frames * fl].reshape(n_frames, fl)
        frame_pwr = np.mean(trimmed.real ** 2 + trimmed.imag ** 2, axis=1)
        if n_frames * fl < n:
            tail = x[n_frames * fl :]
            tail_pwr = float(np.mean(tail.real ** 2 + tail.imag ** 2))
            frame_pwr = np.append(frame_pwr, tail_pwr)
        mean_p = float(np.mean(frame_pwr))
        med_p = float(np.median(frame_pwr))
        max_p = float(np.max(frame_pwr))
        std_p = float(np.std(frame_pwr))
        cv = std_p / max(mean_p, 1e-30)
        half = max(1, frame_pwr.size // 2)
        total_fp = float(np.sum(frame_pwr)) + 1e-30
        late_frac = float(np.sum(frame_pwr[half:]) / total_fp)
        early_frac = float(np.sum(frame_pwr[:half]) / total_fp)
        active_thresh = max(3.5 * med_p, 0.20 * max_p)
        duty_frac = float(np.mean(frame_pwr >= active_thresh)) if max_p > 1e-30 else 0.0
        peak_to_med = max_p / max(med_p, 1e-30) if mean_p > 1e-24 else 1.0
        return {
            "frame_len": fl,
            "frame_pwr": frame_pwr,
            "mean_p": mean_p,
            "med_p": med_p,
            "max_p": max_p,
            "cv": cv,
            "late_frac": late_frac,
            "early_frac": early_frac,
            "duty_frac": duty_frac,
            "peak_to_med": peak_to_med,
        }

    def assess_and_reread(
        self,
        iq_work: np.ndarray,
        *,
        sample_rate_hz: float,
        single_pass_summary: np.ndarray,
        l0_result: DeconfoundedL0Result,
        conformal_pvalues: Mapping[str, float] | None = None,
        sep_diagnostics: Mapping[str, Any] | None = None,
        l0_frontend: DeconfoundedL0Frontend | None = None,
        gdn_op: MultiScaleComplexStreamingGDN | None = None,
        separator: CochannelSubspaceSeparator | None = None,
    ) -> RereadDecision:
        """Prompt-blind information-slack assessment and bounded sub-window refinement."""
        cfg = self.config
        x = self._to_complex_1d(iq_work)
        n = int(x.shape[0])
        eps = float(cfg.slack_epsilon)

        # Zero-energy / silent captures trigger immediate abstention elsewhere (zero re-read)
        total_pow = float(np.mean(x.real ** 2 + x.imag ** 2)) if n > 0 else 0.0
        if n < 256 or total_pow <= 1e-24:
            return RereadDecision(
                reread_triggered=False,
                trigger_reason="SINGLE_PASS_CONFIDENT",
                slack_epsilon=eps,
                observed_uncertainty=0.0,
                reread_budget_k=0,
                selected_windows=(),
                reread_passes=0,
                reread_samples_ratio=0.0,
                refined_features=None,
            )

        # 1. Conformal boundary ambiguity (u_conf)
        u_conf = 0.0
        if conformal_pvalues:
            pvals = [
                float(v)
                for v in conformal_pvalues.values()
                if isinstance(v, (int, float)) and math.isfinite(float(v))
            ]
            if pvals:
                p_sorted = sorted(pvals, reverse=True)
                p_top = p_sorted[0]
                alpha = float(cfg.conformal_alpha)
                margin = max(float(cfg.conformal_p_margin), 1e-6)
                # Only evaluate boundary ambiguity on top hypothesis or near-threshold candidates
                # (deeply rejected classes like p=0.005 alongside p_top=0.72 are NOT ambiguous)
                near_candidates = [p for p in pvals if p >= 0.35 * alpha]
                if near_candidates:
                    dist_alpha = min(abs(p - alpha) for p in near_candidates)
                    if dist_alpha < margin:
                        u_conf = max(u_conf, float(1.0 - (dist_alpha / margin)))
                elif abs(p_top - alpha) < margin:
                    u_conf = max(u_conf, float(1.0 - (abs(p_top - alpha) / margin)))
                if len(p_sorted) >= 2 and p_top >= alpha:
                    p_second = p_sorted[1]
                    if p_second >= alpha * 0.85 and (p_top - p_second) < 0.08:
                        comp_u = 1.0 - ((p_top - p_second) / 0.08)
                        u_conf = max(u_conf, float(np.clip(0.65 * comp_u + 0.35, 0.0, 1.0)))

        # 2. Co-channel critical-band ambiguity (u_coch)
        u_coch = 0.0
        if sep_diagnostics:
            mp_val = sep_diagnostics.get("mp_excess_ratio")
            if isinstance(mp_val, (int, float)) and math.isfinite(float(mp_val)) and float(mp_val) > 0.0:
                mp_thresh = float(
                    sep_diagnostics.get(
                        "mp_thresh",
                        sep_diagnostics.get("mp_excess_threshold", cfg.mp_excess_threshold),
                    )
                )
                dist_mp = abs(float(mp_val) - mp_thresh)
                if dist_mp < cfg.mp_band_margin:
                    u_coch = max(u_coch, float(1.0 - (dist_mp / max(cfg.mp_band_margin, 1e-6))))
            id_conf = sep_diagnostics.get("identifiability_confidence")
            if isinstance(id_conf, (int, float)) and math.isfinite(float(id_conf)):
                c_val = float(id_conf)
                if 0.35 <= c_val <= 0.65:
                    band_u = 1.0 - (abs(c_val - 0.50) / 0.16)
                    u_coch = max(u_coch, float(np.clip(band_u, 0.0, 1.0)))

        # 3. Transient burst dilution in long/silent streams (u_burst_dilution)
        prof = self._compute_burst_profile(x)
        u_burst = 0.0
        summary_norm = float(np.linalg.norm(np.asarray(single_pass_summary, dtype=np.float64)))
        if prof["mean_p"] > 1e-24 and summary_norm >= 0.0:
            is_sparse_burst = (
                prof["cv"] > 0.85
                and prof["duty_frac"] < 0.55
                and prof["peak_to_med"] > 4.0
            )
            is_asymmetric_burst = (
                (prof["late_frac"] > 0.68 or prof["early_frac"] > 0.68)
                and prof["peak_to_med"] > 2.5
            )
            weak_global_snr = float(l0_result.estimated_snr_db) < 6.0
            if is_sparse_burst or (is_asymmetric_burst and (weak_global_snr or prof["cv"] > 0.65)):
                cv_score = np.clip((prof["cv"] - 0.55) / 1.2, 0.0, 1.0)
                duty_score = np.clip((0.60 - prof["duty_frac"]) / 0.45, 0.0, 1.0)
                asym_score = np.clip((max(prof["late_frac"], prof["early_frac"]) - 0.60) / 0.30, 0.0, 1.0)
                u_burst = float(np.clip(max(0.55 * cv_score + 0.45 * duty_score, asym_score), 0.0, 1.0))

        u_obs = float(np.clip(max(u_conf, u_coch, u_burst), 0.0, 1.0))
        if u_obs <= eps:
            return RereadDecision(
                reread_triggered=False,
                trigger_reason="SINGLE_PASS_CONFIDENT",
                slack_epsilon=eps,
                observed_uncertainty=u_obs,
                reread_budget_k=0,
                selected_windows=(),
                reread_passes=0,
                reread_samples_ratio=0.0,
                refined_features=None,
            )

        # If stream <= reread_window_samples, single pass already observed 100% of samples
        # at full resolution; never truncate into a shorter sub-window.
        if n <= cfg.reread_window_samples:
            return RereadDecision(
                reread_triggered=False,
                trigger_reason="SINGLE_PASS_CONFIDENT",
                slack_epsilon=eps,
                observed_uncertainty=u_obs,
                reread_budget_k=0,
                selected_windows=(),
                reread_passes=0,
                reread_samples_ratio=0.0,
                refined_features=None,
            )

        if u_conf >= u_coch and u_conf >= u_burst:
            reason = "CONFORMAL_BOUNDARY_SLACK"
        elif u_coch >= u_burst:
            reason = "COCHANNEL_AMBIGUITY_SLACK"
        else:
            reason = "TRANSIENT_BURST_CONCENTRATION"

        # R304-L2 O(eps^-1 ln(1/eps)) adaptive query budget capped at max_reread_windows
        r304_scale = (1.0 / eps) * math.log(math.e / eps)
        raw_budget = math.ceil(cfg.budget_scale_c * min(u_obs / eps, r304_scale))
        budget_k = int(min(cfg.max_reread_windows, max(1, raw_budget)))

        # Compute bounded sub-window length honoring max_reread_fraction while preserving
        # full reread_window_samples resolution whenever budget allows.
        max_total_samples = max(256, int(math.floor(cfg.max_reread_fraction * n)))
        if max_total_samples >= cfg.reread_window_samples:
            budget_k = min(budget_k, max(1, max_total_samples // cfg.reread_window_samples))
        win_len = min(cfg.reread_window_samples, max_total_samples // budget_k)
        if win_len < 256:
            budget_k = max(1, min(budget_k, max_total_samples // 256))
            win_len = min(cfg.reread_window_samples, max_total_samples // budget_k)
        if win_len < 128 or n < 512:
            return RereadDecision(
                reread_triggered=False,
                trigger_reason="SINGLE_PASS_CONFIDENT",
                slack_epsilon=eps,
                observed_uncertainty=u_obs,
                reread_budget_k=0,
                selected_windows=(),
                reread_passes=0,
                reread_samples_ratio=0.0,
                refined_features=None,
            )

        # O(N) window scoring using prefix sums over frame power + local spectral/envelope variation
        fl = int(prof["frame_len"])
        fp = prof["frame_pwr"]
        n_f = int(fp.size)
        win_frames = max(1, min(n_f, win_len // fl))
        if n_f <= win_frames:
            cand_scores = [(0, float(np.mean(fp)))]
        else:
            csum = np.concatenate([[0.0], np.cumsum(fp)])
            fp_diff = np.abs(np.diff(fp, prepend=fp[0]))
            cdiff = np.concatenate([[0.0], np.cumsum(fp_diff)])
            med_f = max(float(prof["med_p"]), 1e-30)
            cand_scores = []
            step_f = max(1, win_frames // 4)
            for fs in range(0, n_f - win_frames + 1, step_f):
                fe = fs + win_frames
                mean_e = float(csum[fe] - csum[fs]) / float(win_frames)
                var_e = float(cdiff[fe] - cdiff[fs]) / float(win_frames)
                score = (mean_e / med_f) + 0.35 * (var_e / med_f)
                cand_scores.append((fs * fl, score))
            cand_scores.sort(key=lambda item: item[1], reverse=True)

        selected: list[tuple[int, int]] = []
        for s_idx, _ in cand_scores:
            s_clamped = max(0, min(s_idx, n - win_len))
            e_clamped = s_clamped + win_len
            overlaps = any(not (e_clamped <= a or s_clamped >= b) for a, b in selected)
            if not overlaps:
                selected.append((s_clamped, e_clamped))
                if len(selected) >= budget_k:
                    break

        if not selected:
            return RereadDecision(
                reread_triggered=False,
                trigger_reason="SINGLE_PASS_CONFIDENT",
                slack_epsilon=eps,
                observed_uncertainty=u_obs,
                reread_budget_k=0,
                selected_windows=(),
                reread_passes=0,
                reread_samples_ratio=0.0,
                refined_features=None,
            )

        selected.sort(key=lambda w: w[0])

        l0_op = l0_frontend if l0_frontend is not None else DeconfoundedL0Frontend()
        l0_feats_list: list[np.ndarray] = []
        gdn_sum_list: list[np.ndarray] = []
        snr_list: list[float] = []
        weights: list[float] = []
        best_sep_diag: dict[str, Any] | None = None
        best_sep_score = -1.0

        for s_idx, e_idx in selected:
            seg = x[s_idx:e_idx]
            seg_pow = float(np.mean(seg.real ** 2 + seg.imag ** 2))
            weights.append(max(seg_pow, 1e-12))

            l0_sub = l0_op.extract(seg, sample_rate_hz=sample_rate_hz)
            l0_feats_list.append(l0_sub.features)
            snr_list.append(float(l0_sub.estimated_snr_db))

            if gdn_op is not None:
                gdn_sub = gdn_op.forward_stream(
                    [seg], sample_rate_hz=sample_rate_hz, return_sequences=False
                )
                gdn_sum_list.append(np.asarray(gdn_sub["summary"], dtype=np.float64))

            if separator is not None and seg.size >= 128:
                sep_sub = separator.separate(seg)
                sc = float(sep_sub.identifiability_confidence)
                if sc > best_sep_score:
                    best_sep_score = sc
                    best_sep_diag = {
                        "status": sep_sub.status,
                        "identifiability_confidence": float(sep_sub.identifiability_confidence),
                        "mechanism": sep_sub.mechanism,
                        **{k: float(v) for k, v in sep_sub.diagnostics.items()},
                    }

        w_arr = np.asarray(weights, dtype=np.float64)
        w_arr = w_arr / max(float(np.sum(w_arr)), 1e-30)

        l0_fused = np.sum(np.stack(l0_feats_list, axis=0) * w_arr[:, None], axis=0)
        gdn_fused = (
            np.sum(np.stack(gdn_sum_list, axis=0) * w_arr[:, None], axis=0)
            if gdn_sum_list
            else np.asarray(single_pass_summary, dtype=np.float64).copy()
        )
        refined_snr = float(np.sum(np.asarray(snr_list, dtype=np.float64) * w_arr))

        total_reread_samples = sum(e - s for s, e in selected)
        ratio = float(total_reread_samples) / float(max(n, 1))

        return RereadDecision(
            reread_triggered=True,
            trigger_reason=reason,
            slack_epsilon=eps,
            observed_uncertainty=u_obs,
            reread_budget_k=int(budget_k),
            selected_windows=tuple(selected),
            reread_passes=len(selected),
            reread_samples_ratio=ratio,
            refined_features={
                "l0_features": l0_fused,
                "gdn_summary": gdn_fused,
                "refined_snr_db": refined_snr,
                "refined_sep_diag": best_sep_diag,
            },
        )


# ===========================================================================
# 7. Lazy-Loaded PyTorch Classes & Builders (Zero `import torch` at Module Load)
# ===========================================================================

_TORCH_EXPORTS: dict[str, Any] = {}


def _init_torch_exports() -> dict[str, Any]:
    if _TORCH_EXPORTS:
        return _TORCH_EXPORTS

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def complex_stiefel_tangent(U: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
        t = U.mH @ G
        return G - U @ ((t + t.mH) * 0.5)

    @torch.no_grad()
    def complex_stiefel_step_(
        U: torch.Tensor,
        G: torch.Tensor,
        eta: float,
        method: Literal["cayley", "qr"] = "cayley",
    ) -> None:
        assert U.is_complex() and U.ndim == 2 and U.shape[0] >= U.shape[1]
        assert U.dtype in (torch.complex64, torch.complex128)
        with torch.autocast(device_type=U.device.type, enabled=False):
            H = -complex_stiefel_tangent(U, G.to(U.dtype))
            r = int(U.shape[1])
            eye_r = torch.eye(r, dtype=U.dtype, device=U.device)
            if method == "qr":
                Q, R = torch.linalg.qr(U + float(eta) * H, mode="reduced")
                diag = R.diagonal()
                if not bool(torch.all(diag.abs() > 0).item()):
                    raise ArithmeticError("Rank loss during complex Stiefel QR retraction")
                Y = Q * (diag / diag.abs())[None, :]
            elif method == "cayley":
                t = U.mH @ H
                K = (t - t.mH) * 0.5
                zeros_r = torch.zeros_like(eye_r)
                J = torch.cat(
                    (torch.cat((zeros_r, eye_r), dim=1), torch.cat((-eye_r, -K), dim=1)),
                    dim=0,
                )
                B = torch.cat((H, U), dim=1)
                eye_2r = torch.eye(2 * r, dtype=U.dtype, device=U.device)
                F_mat = eye_2r - (0.5 * float(eta)) * (J @ (B.mH @ B))
                Y = U + float(eta) * (B @ torch.linalg.solve(F_mat, J @ (B.mH @ U)))
            else:
                raise ValueError(f"Unsupported retraction method: {method}")
            if not bool(torch.isfinite(Y).all().item()):
                raise ArithmeticError("Non-finite complex Stiefel retraction output")
            U.copy_(Y)

    class NestedComplexStiefelPair(nn.Module):
        """Guaranteed composite complex isometry `(WE)^H (WE) = (a*b)^2 I_r`."""

        def __init__(
            self,
            d_complex: int = 1280,
            q_complex: int = 64,
            r_complex: int = 32,
            *,
            gain_e: float = 0.25,
            gain_w: float | None = None,
            mode: Literal["frozen", "cayley"] = "frozen",
            fix_coordinates_r: bool = True,
            seed: int = 24201,
        ) -> None:
            super().__init__()
            assert r_complex <= q_complex <= d_complex
            self.d_complex = int(d_complex)
            self.q_complex = int(q_complex)
            self.r_complex = int(r_complex)
            self.gain_e = float(gain_e)
            self.gain_w = float(gain_w if gain_w is not None else math.sqrt(float(d_complex) / float(q_complex)))
            self.mode = str(mode)
            self.fix_coordinates_r = bool(fix_coordinates_r)

            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            z_v = torch.complex(
                torch.randn((d_complex, q_complex), generator=gen, dtype=torch.float64),
                torch.randn((d_complex, q_complex), generator=gen, dtype=torch.float64),
            )
            V0, Rv = torch.linalg.qr(z_v, mode="reduced")
            dv = Rv.diagonal()
            V0 = (V0 * (dv / dv.abs())[None, :]).to(torch.complex64).contiguous()

            R0 = torch.zeros((q_complex, r_complex), dtype=torch.complex64)
            R0[:r_complex, :r_complex] = torch.eye(r_complex, dtype=torch.complex64)

            if self.mode == "frozen":
                self.register_buffer("V_re", V0.real.clone())
                self.register_buffer("V_im", V0.imag.clone())
                self.register_buffer("R_re", R0.real.clone())
                self.register_buffer("R_im", R0.imag.clone())
            else:
                self.V_re = nn.Parameter(V0.real.clone())
                self.V_im = nn.Parameter(V0.imag.clone())
                if self.fix_coordinates_r:
                    self.register_buffer("R_re", R0.real.clone())
                    self.register_buffer("R_im", R0.imag.clone())
                else:
                    self.R_re = nn.Parameter(R0.real.clone())
                    self.R_im = nn.Parameter(R0.imag.clone())

        def complex_factors(self) -> tuple[torch.Tensor, torch.Tensor]:
            V = torch.complex(self.V_re.to(torch.float32), self.V_im.to(torch.float32))
            R = torch.complex(self.R_re.to(torch.float32), self.R_im.to(torch.float32))
            return V, R

        def composite_gram_error(self) -> float:
            with torch.no_grad():
                V, R = self.complex_factors()
                E = self.gain_e * (V @ R)
                W = self.gain_w * V.mH
                M = W @ E
                G = (M.mH @ M) / ((self.gain_e * self.gain_w) ** 2)
                eye = torch.eye(self.r_complex, dtype=G.dtype, device=G.device)
                return float(torch.linalg.norm(G - eye, ord=2).item())

        def encode_and_project(self, iq_complex: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if not iq_complex.is_complex():
                raise TypeError("Expected complex64/complex128 IQ waveform")
            bsz, n_samp = iq_complex.shape
            p_len = self.r_complex
            n_patches = max(1, n_samp // p_len)
            if n_samp < p_len:
                iq_complex = F.pad(iq_complex, (0, p_len - n_samp))
            x = iq_complex[:, : n_patches * p_len].to(torch.complex64).reshape(bsz, n_patches, p_len)

            raw_rms = torch.sqrt((x.real.pow(2) + x.imag.pow(2)).mean(dim=(1, 2)).clamp_min(0.0))
            inv_rms = torch.where(raw_rms > 1e-9, 1.0 / raw_rms.clamp_min(1e-9), torch.zeros_like(raw_rms))
            x_norm = x * inv_rms.view(bsz, 1, 1)

            V, R = self.complex_factors()
            E = self.gain_e * (V @ R)
            emb = torch.matmul(x_norm, E.transpose(0, 1))
            seq_ms = (emb.real.pow(2) + emb.imag.pow(2)).mean(dim=(1, 2), keepdim=True) * 0.5
            scale = torch.where(seq_ms > 1e-18, torch.rsqrt(seq_ms.clamp_min(1e-18)), torch.zeros_like(seq_ms))
            emb_s = emb * scale

            W = self.gain_w * V.mH
            c = torch.matmul(emb_s, W.transpose(0, 1))
            return c.real.contiguous(), c.imag.contiguous(), raw_rms

        @torch.no_grad()
        def manifold_step_(self, eta: float, method: Literal["cayley", "qr"] = "cayley") -> None:
            if self.mode == "frozen":
                return
            if isinstance(self.V_re, nn.Parameter) and self.V_re.grad is not None and self.V_im.grad is not None:
                V = torch.complex(self.V_re.data, self.V_im.data)
                Gv = torch.complex(self.V_re.grad.data, self.V_im.grad.data)
                complex_stiefel_step_(V, Gv, eta=eta, method=method)
                self.V_re.data.copy_(V.real)
                self.V_im.data.copy_(V.imag)
                self.V_re.grad = None
                self.V_im.grad = None
            if isinstance(self.R_re, nn.Parameter) and self.R_re.grad is not None and self.R_im.grad is not None:
                R = torch.complex(self.R_re.data, self.R_im.data)
                Gr = torch.complex(self.R_re.grad.data, self.R_im.grad.data)
                complex_stiefel_step_(R, Gr, eta=eta, method=method)
                self.R_re.data.copy_(R.real)
                self.R_im.data.copy_(R.imag)
                self.R_re.grad = None
                self.R_im.grad = None

    class _TypedSlotHead(nn.Module):
        """Per-field independently normalized orthogonal-basis slot encoder with odd-parity sign isolation."""

        def __init__(
            self,
            in_dim: int,
            hidden_size: int,
            *,
            odd_mask: Sequence[bool] | None = None,
            a_min: float = 0.08,
            a_max: float = 1.5,
            init_gain: float = 0.25,
            seed: int = 26101,
        ) -> None:
            super().__init__()
            self.in_dim = int(in_dim)
            self.hidden_size = int(hidden_size)
            self.a_min = float(a_min)
            self.a_max = float(a_max)

            self.register_buffer("field_mu", torch.zeros((in_dim,), dtype=torch.float32))
            self.register_buffer("field_sigma", torch.ones((in_dim,), dtype=torch.float32))
            if odd_mask is None:
                om = torch.zeros((in_dim,), dtype=torch.bool)
            else:
                assert len(odd_mask) == in_dim
                om = torch.tensor([bool(v) for v in odd_mask], dtype=torch.bool)
            self.register_buffer("odd_mask", om)

            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            if hidden_size >= in_dim:
                raw = torch.randn((hidden_size, in_dim), generator=gen, dtype=torch.float64)
                q_mat, _ = torch.linalg.qr(raw, mode="reduced")
                basis = q_mat.t().to(torch.float32).contiguous()
            else:
                raw = torch.randn((in_dim, hidden_size), generator=gen, dtype=torch.float64)
                q_mat, _ = torch.linalg.qr(raw, mode="reduced")
                basis = q_mat.to(torch.float32).contiguous()
            self.register_buffer("basis_u", basis)

            p0 = max(1e-3, min(1.0 - 1e-3, (init_gain - a_min) / max(1e-6, a_max - a_min)))
            raw_a0 = math.log(p0 / (1.0 - p0))
            self.raw_gain = nn.Parameter(torch.full((in_dim,), raw_a0, dtype=torch.float32))
            self.even_idx = [i for i in range(in_dim) if not bool(om[i].item())]
            self.odd_idx = [i for i in range(in_dim) if bool(om[i].item())]
            if self.even_idx:
                h_ev = min(128, max(32, 2 * len(self.even_idx)))
                self.refine_even = nn.Sequential(
                    nn.Linear(len(self.even_idx), h_ev, dtype=torch.float32),
                    nn.SiLU(),
                    nn.Linear(h_ev, hidden_size, dtype=torch.float32),
                )
                with torch.no_grad():
                    self.refine_even[2].weight.mul_(0.05)
                    nn.init.zeros_(self.refine_even[2].bias)
            else:
                self.refine_even = None
            if self.odd_idx:
                h_od = min(128, max(32, 2 * len(self.odd_idx)))
                self.refine_odd = nn.Sequential(
                    nn.Linear(len(self.odd_idx), h_od, bias=False, dtype=torch.float32),
                    nn.Tanh(),
                    nn.Linear(h_od, hidden_size, bias=False, dtype=torch.float32),
                )
                with torch.no_grad():
                    self.refine_odd[2].weight.mul_(0.05)
            else:
                self.refine_odd = None

        def current_gains(self) -> torch.Tensor:
            return self.a_min + (self.a_max - self.a_min) * torch.sigmoid(self.raw_gain)

        def forward(self, x_fields: torch.Tensor, role_vec: torch.Tensor) -> torch.Tensor:
            mu = torch.where(self.odd_mask, torch.zeros_like(self.field_mu), self.field_mu)
            z = (x_fields.to(torch.float32) - mu) / self.field_sigma.clamp_min(0.1)
            z = z.clamp(-8.0, 8.0)
            a = self.current_gains()
            lin_orth = torch.matmul(z * a, self.basis_u)
            ref = torch.zeros_like(lin_orth)
            if self.refine_even is not None:
                ref = ref + self.refine_even(z[..., self.even_idx])
            if self.refine_odd is not None:
                ref = ref + self.refine_odd(z[..., self.odd_idx])
            return role_vec + lin_orth + ref

    class TorchZeroPerturbationTextGate(nn.Module):
        """Strict Zero Plain-Text Perturbation Gate (PyTorch nn.Module)."""

        def __init__(
            self,
            text_dim: int,
            iq_dim: int,
            *,
            gate_init: float = 0.0,
            seed: int = 20261229,
        ) -> None:
            super().__init__()
            self.text_dim = int(text_dim)
            self.iq_dim = int(iq_dim)
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            scale = 1.0 / math.sqrt(float(max(1, iq_dim)))
            self.proj = nn.Linear(self.iq_dim, self.text_dim, bias=False, dtype=torch.float32)
            with torch.no_grad():
                w = torch.randn((self.text_dim, self.iq_dim), generator=gen, dtype=torch.float32) * scale
                self.proj.weight.copy_(w)
            self.gate_scalar = nn.Parameter(torch.tensor(float(gate_init), dtype=torch.float32))

        def forward(
            self,
            hidden_states: torch.Tensor,
            iq_features: torch.Tensor | None = None,
            *,
            iq_present: bool = False,
            sig_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if (not iq_present) or (iq_features is None) or (float(self.gate_scalar.detach().item()) == 0.0):
                return hidden_states

            feats = iq_features.to(device=hidden_states.device, dtype=torch.float32)
            delta = self.proj(feats) * self.gate_scalar
            while delta.ndim < hidden_states.ndim:
                delta = delta.unsqueeze(0)
            delta = delta.to(dtype=hidden_states.dtype)
            if sig_mask is not None:
                mask = sig_mask.to(device=hidden_states.device, dtype=torch.bool)
                out = hidden_states.clone()
                out[mask] = out[mask] + delta.expand_as(out)[mask]
                return out
            return hidden_states + delta

    class TorchMultiScaleComplexStreamingGDN(nn.Module):
        """Differentiable GPU-ready PyTorch `nn.Module` mirror of `MultiScaleComplexStreamingGDN`."""

        arch_tag: str = ARCH_TAG

        def __init__(self, c: StreamingGDNConfig | None = None) -> None:
            super().__init__()
            cfg = c if c is not None else StreamingGDNConfig()
            self.config = cfg
            self.in_inv_dim = cfg.input_channels * (1 + 2 * cfg.max_lag)
            self.layer_inv_dim = self.in_inv_dim + 3 * cfg.hidden_dim
            self.out_inv_dim = 3 * cfg.hidden_dim

            np_ref = MultiScaleComplexStreamingGDN(cfg)

            self.W_in_re = nn.Parameter(torch.from_numpy(np_ref.W_in.real.astype(np.float32)))
            self.W_in_im = nn.Parameter(torch.from_numpy(np_ref.W_in.imag.astype(np.float32)))

            self.layers = nn.ModuleList()
            for lp in np_ref.layers:
                blk = nn.ModuleDict(
                    {
                        "alpha": nn.Linear(self.layer_inv_dim, cfg.num_heads, bias=True, dtype=torch.float32),
                        "beta": nn.Linear(self.layer_inv_dim, cfg.num_heads, bias=True, dtype=torch.float32),
                        "k_re": nn.Linear(self.layer_inv_dim, cfg.hidden_dim, bias=False, dtype=torch.float32),
                        "k_im": nn.Linear(self.layer_inv_dim, cfg.hidden_dim, bias=False, dtype=torch.float32),
                        "q_re": nn.Linear(self.layer_inv_dim, cfg.hidden_dim, bias=False, dtype=torch.float32),
                        "q_im": nn.Linear(self.layer_inv_dim, cfg.hidden_dim, bias=False, dtype=torch.float32),
                        "v_re": nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False, dtype=torch.float32),
                        "v_im": nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False, dtype=torch.float32),
                        "gate": nn.Linear(self.layer_inv_dim, cfg.hidden_dim, bias=False, dtype=torch.float32),
                        "W_o_re": nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False, dtype=torch.float32),
                        "W_o_im": nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False, dtype=torch.float32),
                        "W_mlp1_re": nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False, dtype=torch.float32),
                        "W_mlp1_im": nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False, dtype=torch.float32),
                        "W_mlp_g": nn.Linear(self.layer_inv_dim, cfg.hidden_dim, bias=False, dtype=torch.float32),
                        "W_mlp2_re": nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False, dtype=torch.float32),
                        "W_mlp2_im": nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False, dtype=torch.float32),
                    }
                )
                self.layers.append(blk)

            self.sync_from_numpy(np_ref)

        @torch.no_grad()
        def sync_from_numpy(self, np_op: MultiScaleComplexStreamingGDN) -> None:
            """Synchronize all parameters 1:1 from a `MultiScaleComplexStreamingGDN` NumPy operator."""
            if np_op.config.num_layers != self.config.num_layers or np_op.config.hidden_dim != self.config.hidden_dim:
                raise ValueError("Config mismatch in sync_from_numpy")
            dev = self.W_in_re.device
            self.W_in_re.copy_(torch.from_numpy(np_op.W_in.real.astype(np.float32)).to(dev))
            self.W_in_im.copy_(torch.from_numpy(np_op.W_in.imag.astype(np.float32)).to(dev))

            h_cnt = self.config.num_heads
            d_k = self.config.head_dim
            f_dim = self.layer_inv_dim
            d_hid = self.config.hidden_dim

            for blk, lp in zip(self.layers, np_op.layers):
                blk["alpha"].weight.copy_(torch.from_numpy(lp.w_alpha.astype(np.float32)).to(dev))
                blk["alpha"].bias.copy_(torch.from_numpy(lp.b_alpha.astype(np.float32)).to(dev))
                blk["beta"].weight.copy_(torch.from_numpy(lp.w_beta.astype(np.float32)).to(dev))
                blk["beta"].bias.copy_(torch.from_numpy(lp.b_beta.astype(np.float32)).to(dev))

                wk_r = lp.W_k.real.reshape(h_cnt * d_k, f_dim).astype(np.float32)
                wk_i = lp.W_k.imag.reshape(h_cnt * d_k, f_dim).astype(np.float32)
                wq_r = lp.W_q.real.reshape(h_cnt * d_k, f_dim).astype(np.float32)
                wq_i = lp.W_q.imag.reshape(h_cnt * d_k, f_dim).astype(np.float32)
                blk["k_re"].weight.copy_(torch.from_numpy(wk_r).to(dev))
                blk["k_im"].weight.copy_(torch.from_numpy(wk_i).to(dev))
                blk["q_re"].weight.copy_(torch.from_numpy(wq_r).to(dev))
                blk["q_im"].weight.copy_(torch.from_numpy(wq_i).to(dev))

                wv_r = lp.W_v.real.reshape(h_cnt * d_k, d_hid).astype(np.float32)
                wv_i = lp.W_v.imag.reshape(h_cnt * d_k, d_hid).astype(np.float32)
                blk["v_re"].weight.copy_(torch.from_numpy(wv_r).to(dev))
                blk["v_im"].weight.copy_(torch.from_numpy(wv_i).to(dev))

                wg = lp.W_g.reshape(h_cnt * d_k, f_dim).astype(np.float32)
                blk["gate"].weight.copy_(torch.from_numpy(wg).to(dev))

                blk["W_o_re"].weight.copy_(torch.from_numpy(lp.W_o.real.astype(np.float32)).to(dev))
                blk["W_o_im"].weight.copy_(torch.from_numpy(lp.W_o.imag.astype(np.float32)).to(dev))

                blk["W_mlp1_re"].weight.copy_(torch.from_numpy(lp.W_mlp1.real.astype(np.float32)).to(dev))
                blk["W_mlp1_im"].weight.copy_(torch.from_numpy(lp.W_mlp1.imag.astype(np.float32)).to(dev))
                blk["W_mlp_g"].weight.copy_(torch.from_numpy(lp.W_mlp_g.astype(np.float32)).to(dev))
                blk["W_mlp2_re"].weight.copy_(torch.from_numpy(lp.W_mlp2.real.astype(np.float32)).to(dev))
                blk["W_mlp2_im"].weight.copy_(torch.from_numpy(lp.W_mlp2.imag.astype(np.float32)).to(dev))

        def _normalize_torch_input(self, x: torch.Tensor) -> torch.Tensor:
            c_in = self.config.input_channels
            if x.is_complex():
                xc = x.to(torch.complex64)
                if xc.ndim == 1:
                    xc = xc.unsqueeze(0).unsqueeze(-1)
                elif xc.ndim == 2:
                    xc = xc.unsqueeze(-1)
                elif xc.ndim != 3:
                    raise ValueError(f"Expected 1D/2D/3D complex tensor, got shape={tuple(x.shape)}")
            else:
                if x.ndim >= 2 and x.shape[-1] == 2:
                    xc = torch.complex(x[..., 0].float(), x[..., 1].float())
                    if xc.ndim == 1:
                        xc = xc.unsqueeze(0).unsqueeze(-1)
                    elif xc.ndim == 2:
                        xc = xc.unsqueeze(-1)
                    elif xc.ndim != 3:
                        raise ValueError(f"Expected [B, N, 2] or [B, N, C, 2], got shape={tuple(x.shape)}")
                else:
                    raise ValueError(f"Expected complex tensor or (..., 2) real/imag tensor, got shape={tuple(x.shape)}")
            if xc.shape[-1] != c_in:
                raise ValueError(f"Expected input_channels={c_in}, got {xc.shape[-1]}")
            return xc

        def forward(
            self,
            x: torch.Tensor,
            *,
            iq_present: bool = True,
            text_hidden: torch.Tensor | None = None,
            sample_rate_hz: float | None = None,
        ) -> Any:
            if (not iq_present) and (text_hidden is not None):
                return text_hidden

            dev = self.W_in_re.device
            c = self.config
            if not iq_present:
                bsz = int(x.shape[0]) if x.ndim >= 2 else 1
                n_len = int(x.shape[1]) if x.ndim >= 2 else int(x.shape[0])
                return {
                    "z_equiv": torch.zeros((bsz, n_len, c.hidden_dim), dtype=torch.complex64, device=dev),
                    "y_inv": torch.zeros((bsz, n_len, self.out_inv_dim), dtype=torch.float32, device=dev),
                    "summary": torch.zeros((bsz, 2 * self.out_inv_dim), dtype=torch.float32, device=dev),
                    "u_hat": torch.zeros((bsz, n_len), dtype=torch.complex64, device=dev),
                }

            with torch.autocast(device_type=dev.type, enabled=False):
                xc = self._normalize_torch_input(x).to(device=dev)
                bsz, n_len, _ = xc.shape
                if n_len == 0:
                    return {
                        "z_equiv": torch.zeros((bsz, 0, c.hidden_dim), dtype=torch.complex64, device=dev),
                        "y_inv": torch.zeros((bsz, 0, self.out_inv_dim), dtype=torch.float32, device=dev),
                        "summary": torch.zeros((bsz, 2 * self.out_inv_dim), dtype=torch.float32, device=dev),
                        "u_hat": torch.zeros((bsz, 0), dtype=torch.complex64, device=dev),
                    }

                rate_scale = (
                    float(sample_rate_hz) / float(c.ref_sample_rate_hz)
                    if sample_rate_hz is not None and sample_rate_hz > 0.0
                    else 1.0
                )
                lam_agc = math.exp(-1.0 / max(c.agc_tau * rate_scale, 1e-6))
                lam_cfo = math.exp(-1.0 / max(c.cfo_tau * rate_scale, 1e-6))

                # 1. Causal running power AGC (FP32, vectorized exact IIR via Toeplitz/FFT)
                inst_pow = (xc.real.pow(2) + xc.imag.pow(2)).sum(dim=-1, keepdim=False).float()  # [B, N]

                def _causal_ema_real(sig: torch.Tensor, lam: float) -> torch.Tensor:
                    n_s = int(sig.shape[1])
                    if n_s <= 1024:
                        idx = torch.arange(n_s, device=dev, dtype=torch.float64)
                        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # [N, N], >=0 on lower tri
                        mask = diff >= 0
                        k_mat = torch.where(
                            mask,
                            (1.0 - float(lam)) * torch.pow(float(lam), diff.clamp_min(0.0)),
                            torch.zeros_like(diff),
                        ).to(dtype=torch.float32)
                        return torch.matmul(sig, k_mat.transpose(0, 1))
                    # O(N log N) exact causal linear convolution via rfft
                    n_fft = 1 << (2 * n_s - 1).bit_length()
                    k_idx = torch.arange(n_s, device=dev, dtype=torch.float64)
                    h = ((1.0 - float(lam)) * torch.pow(float(lam), k_idx)).to(dtype=torch.float32)
                    y = torch.fft.irfft(
                        torch.fft.rfft(sig, n=n_fft, dim=1) * torch.fft.rfft(h, n=n_fft).unsqueeze(0),
                        n=n_fft,
                        dim=1,
                    )
                    return y[:, :n_s]

                pow_acc = _causal_ema_real(inst_pow, lam_agc)  # [B, N]
                t_steps = torch.arange(1, n_len + 1, device=dev, dtype=torch.float64)
                w_acc = (1.0 - torch.pow(float(lam_agc), t_steps)).to(dtype=torch.float32).unsqueeze(0)  # [1, N]
                p_u = pow_acc / w_acc.clamp(min=1e-30)
                inv_r = torch.where(p_u > 1e-36, torch.rsqrt(p_u.clamp(min=1e-36)), torch.zeros_like(p_u))
                x_norm = xc * inv_r.unsqueeze(-1)  # [B, N, C] complex64
                # Phase-preserving radial soft-limiter (matches NumPy; strictly U(1) x R_+ x HW equivariant)
                x_pow_n = (x_norm.real.pow(2) + x_norm.imag.pow(2)).sum(dim=-1, keepdim=True)
                x_norm = x_norm * torch.rsqrt(1.0 + x_pow_n / 36.0)

                # 2. Causal gauge connection u_hat[n] (complex64, vectorized exact IIR)
                if n_len > 1:
                    prod_tail = (x_norm[:, 1:] * x_norm[:, :-1].conj()).sum(dim=-1)
                    prod_all = torch.cat(
                        [torch.zeros((bsz, 1), dtype=torch.complex64, device=dev), prod_tail], dim=1
                    )
                else:
                    prod_all = torch.zeros((bsz, n_len), dtype=torch.complex64, device=dev)
                r1_re = _causal_ema_real(prod_all.real, lam_cfo)
                r1_im = _causal_ema_real(prod_all.imag, lam_cfo)
                r1_seq = torch.complex(r1_re, r1_im)
                mag = torch.abs(r1_seq)
                u_hat = torch.where(mag > 1e-24, r1_seq / mag.clamp(min=1e-24), torch.ones_like(r1_seq))
                u_conj = u_hat.conj()

                # 3. Local differential invariants f_in [B, N, in_inv_dim] (asinh-compressed, matches NumPy)
                f_parts = [torch.abs(x_norm)]
                u_pow = torch.ones_like(u_conj)
                for lag in range(1, c.max_lag + 1):
                    u_pow = u_pow * u_conj
                    if lag < n_len:
                        pad = torch.zeros((bsz, lag, c.input_channels), dtype=x_norm.dtype, device=dev)
                        x_prev = torch.cat([pad, x_norm[:, :-lag]], dim=1)
                    else:
                        x_prev = torch.zeros_like(x_norm)
                    gk = (x_norm * x_prev.conj()) * u_pow.unsqueeze(-1)
                    f_parts.extend([gk.real, gk.imag])
                f_in = torch.asinh(torch.cat(f_parts, dim=-1))

                # 4. Bias-free complex lift
                W_in = torch.complex(self.W_in_re, self.W_in_im)
                z = torch.einsum("bnc,dc->bnd", x_norm, W_in)

                base_taus = (torch.tensor(c.scales, dtype=torch.float32, device=dev) * rate_scale).view(
                    1, 1, c.num_heads
                )
                eta = float(c.residual_scale)
                last_head_mags: torch.Tensor | None = None

                def _bounded_silu_t(u: torch.Tensor) -> torch.Tensor:
                    return F.silu(4.0 * torch.tanh(u * 0.25))

                for layer_idx, blk in enumerate(self.layers):
                    z_prev = torch.cat([torch.zeros_like(z[:, :1]), z[:, :-1]], dim=1)
                    z_rms = torch.sqrt((z.real.pow(2) + z.imag.pow(2)).mean(dim=-1, keepdim=True) + 1e-12)
                    z_prev_rms = torch.sqrt(
                        (z_prev.real.pow(2) + z_prev.imag.pow(2)).mean(dim=-1, keepdim=True) + 1e-12
                    )
                    dz_hat = ((z * z_prev.conj()) * u_conj.unsqueeze(-1)) / (z_rms * z_prev_rms + 1e-12)
                    f_l = torch.cat([f_in, torch.asinh(torch.abs(z)), dz_hat.real, dz_hat.imag], dim=-1)

                    alpha = torch.exp(-1.0 / (base_taus * (F.softplus(blk["alpha"](f_l)) + 0.5)).clamp_min(1e-6))
                    beta_raw = torch.sigmoid(blk["beta"](f_l))
                    if rate_scale != 1.0:
                        log_1mb = torch.log((1.0 - beta_raw).clamp(1e-7, 1.0))
                        beta = 1.0 - torch.exp((log_1mb / max(rate_scale, 1e-9)).clamp(-50.0, 0.0))
                    else:
                        beta = beta_raw

                    k = torch.complex(blk["k_re"](f_l), blk["k_im"](f_l)).view(
                        bsz, n_len, c.num_heads, c.head_dim
                    )
                    q = torch.complex(blk["q_re"](f_l), blk["q_im"](f_l)).view(
                        bsz, n_len, c.num_heads, c.head_dim
                    )
                    k = k / torch.sqrt((k.real.pow(2) + k.imag.pow(2)).sum(dim=-1, keepdim=True) + 1e-12)
                    q = q / torch.sqrt((q.real.pow(2) + q.imag.pow(2)).sum(dim=-1, keepdim=True) + 1e-12)

                    v = torch.complex(
                        blk["v_re"](z.real) - blk["v_im"](z.imag),
                        blk["v_re"](z.imag) + blk["v_im"](z.real),
                    ).view(bsz, n_len, c.num_heads, c.head_dim)
                    gate = _bounded_silu_t(blk["gate"](f_l)).view(bsz, n_len, c.num_heads, c.head_dim)

                    k_conj = k.conj()
                    q_conj = q.conj()
                    S = torch.zeros(
                        (bsz, c.num_heads, c.head_dim, c.head_dim), dtype=torch.complex64, device=dev
                    )
                    # Exact Chunk-Parallel Complex Gated DeltaNet (algebraically identical to step-by-step recurrence)
                    chunk_sz = 32
                    o_chunks: list[torch.Tensor] = []
                    u_h_exp = u_hat.unsqueeze(-1).expand(bsz, n_len, c.num_heads)
                    # Pre-transpose once to [B, H, N, ...] for contiguous chunk slicing
                    alpha_bh = alpha.permute(0, 2, 1)  # [B, H, N] float32
                    beta_bh = beta.permute(0, 2, 1)    # [B, H, N] float32
                    u_bh = u_h_exp.permute(0, 2, 1)    # [B, H, N] complex64
                    k_bh = k.permute(0, 2, 1, 3)       # [B, H, N, D]
                    kc_bh = k_conj.permute(0, 2, 1, 3)
                    q_bh = q_conj.permute(0, 2, 1, 3)
                    v_bh = v.permute(0, 2, 1, 3)
                    for start in range(0, n_len, chunk_sz):
                        end = min(n_len, start + chunk_sz)
                        cl = end - start
                        a_c = alpha_bh[:, :, start:end]        # [B, H, C]
                        b_c = beta_bh[:, :, start:end]         # [B, H, C]
                        u_c = u_bh[:, :, start:end]            # [B, H, C] unit-modulus
                        k_c = k_bh[:, :, start:end, :]         # [B, H, C, D]
                        kc_c = kc_bh[:, :, start:end, :]       # [B, H, C, D]
                        qc_c = q_bh[:, :, start:end, :]        # [B, H, C, D]
                        v_c = v_bh[:, :, start:end, :]         # [B, H, C, D]

                        log_a = torch.log(a_c.clamp_min(1e-6))
                        cum_log = torch.cumsum(log_a, dim=-1)  # [B, H, C]
                        # Unit-modulus cumulative phase via angle cumsum (avoid complex cumprod instability)
                        u_ang = torch.atan2(u_c.imag, u_c.real)
                        cum_ang = torch.cumsum(u_ang, dim=-1)
                        cum_u = torch.complex(torch.cos(cum_ang), torch.sin(cum_ang))  # [B, H, C]

                        # Pairwise decay P_t / P_j for j <= t (never overflows since cum_log_t - cum_log_j <= 0)
                        tril_mask = torch.ones((cl, cl), dtype=torch.bool, device=dev).tril()
                        strict_tril = torch.ones((cl, cl), dtype=torch.bool, device=dev).tril(diagonal=-1)
                        dlog = cum_log.unsqueeze(-1) - cum_log.unsqueeze(-2)  # [B, H, C, C]
                        dmag = torch.where(
                            tril_mask,
                            torch.exp(torch.where(tril_mask, dlog, torch.zeros_like(dlog))),
                            torch.zeros_like(dlog),
                        )
                        du = cum_u.unsqueeze(-1) * cum_u.conj().unsqueeze(-2)  # [B, H, C, C]
                        decay_all = dmag * du                                  # [B, H, C, C]
                        decay_strict = torch.where(strict_tril, decay_all, torch.zeros_like(decay_all))

                        p_start = torch.exp(cum_log) * cum_u                   # [B, H, C]
                        # G_kk[t, j] = sum_r k_c[j, r] * kc_c[t, r]
                        g_kk = torch.matmul(kc_c, k_c.transpose(-1, -2))       # [B, H, C, C]
                        eye_c = torch.eye(cl, dtype=torch.complex64, device=dev)
                        mat_a = eye_c + (b_c.unsqueeze(-1) * decay_strict) * g_kk

                        # RHS[t] = beta_t * (v_t - P_t * (S^T k_t^*))
                        s_pred = torch.matmul(kc_c, S) * p_start.unsqueeze(-1)  # [B, H, C, D]
                        rhs = b_c.unsqueeze(-1) * (v_c - s_pred)                # [B, H, C, D]
                        dv_c = torch.linalg.solve_triangular(mat_a, rhs, upper=False, unitriangular=True)

                        # Chunk outputs: o_t = P_t (S^T q_t^*) + sum_{j<=t} decay_all[t,j] (k_j . q_t^*) dv_j
                        g_qk = torch.matmul(qc_c, k_c.transpose(-1, -2))       # [B, H, C, C]
                        o_state = torch.matmul(qc_c, S) * p_start.unsqueeze(-1)
                        o_intra = torch.matmul(decay_all * g_qk, dv_c)
                        o_chunks.append((o_state + o_intra).permute(0, 2, 1, 3))  # [B, C, H, D]

                        # Update recurrent state S to end of chunk
                        p_last = p_start[:, :, -1].unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
                        p_to_end = decay_all[:, :, -1, :]                       # [B, H, C]
                        k_scaled = k_c * p_to_end.unsqueeze(-1)                 # [B, H, C, D]
                        S = S * p_last + torch.matmul(k_scaled.transpose(-1, -2), dv_c)
                    o_seq = torch.cat(o_chunks, dim=1)

                    o_rms = torch.sqrt(
                        (o_seq.real.pow(2) + o_seq.imag.pow(2)).mean(dim=-1, keepdim=True) + 1e-12
                    )
                    o_norm = o_seq / o_rms
                    if layer_idx == c.num_layers - 1:
                        last_head_mags = torch.sqrt(
                            (o_seq.real.pow(2) + o_seq.imag.pow(2)).mean(dim=-1) + 1e-24
                        )

                    o_flat = (gate * o_norm).reshape(bsz, n_len, c.hidden_dim)
                    z_delta = torch.complex(
                        blk["W_o_re"](o_flat.real) - blk["W_o_im"](o_flat.imag),
                        blk["W_o_re"](o_flat.imag) + blk["W_o_im"](o_flat.real),
                    )
                    z = z + eta * z_delta

                    # Complex equivariant Mod-SwiGLU MLP (phase-preserving RMS norm matches NumPy)
                    z_mlp_rms = torch.sqrt(
                        (z.real.pow(2) + z.imag.pow(2)).mean(dim=-1, keepdim=True) + 1e-12
                    )
                    z_mlp_in = z / z_mlp_rms
                    mlp_gate = _bounded_silu_t(blk["W_mlp_g"](f_l))
                    z_m1 = torch.complex(
                        blk["W_mlp1_re"](z_mlp_in.real) - blk["W_mlp1_im"](z_mlp_in.imag),
                        blk["W_mlp1_re"](z_mlp_in.imag) + blk["W_mlp1_im"](z_mlp_in.real),
                    )
                    z_mg = z_m1 * mlp_gate
                    z_m2 = torch.complex(
                        blk["W_mlp2_re"](z_mg.real) - blk["W_mlp2_im"](z_mg.imag),
                        blk["W_mlp2_re"](z_mg.imag) + blk["W_mlp2_im"](z_mg.real),
                    )
                    z = z + eta * z_m2

                z_roll = torch.roll(z, shifts=-1, dims=-1)
                hp = z * z_roll.conj()
                assert last_head_mags is not None
                oct_mean = last_head_mags.mean(dim=-1, keepdim=True)
                oct_max = last_head_mags.amax(dim=-1, keepdim=True)
                oct_min = last_head_mags.amin(dim=-1, keepdim=True)
                oct_var = (last_head_mags - oct_mean).pow(2).mean(dim=-1, keepdim=True)
                oct_std = torch.sqrt(oct_var.clamp_min(1e-24))
                octave_stats = torch.cat([oct_mean, oct_max, oct_min, oct_std], dim=-1)

                y_inv = torch.cat(
                    [torch.abs(z), hp.real, hp.imag],
                    dim=-1,
                )

                mean_s = y_inv.mean(dim=1)
                var_s = (y_inv.pow(2).mean(dim=1) - mean_s.pow(2)).clamp_min(1e-24)
                std_s = torch.sqrt(var_s)
                summary = torch.cat([mean_s, std_s], dim=-1)

                return {
                    "z_equiv": z,
                    "y_inv": y_inv,
                    "summary": summary,
                    "u_hat": u_hat,
                    "octave_stats": octave_stats,
                }

    class TorchDifferentiableFreshSeparator(nn.Module):
        """Differentiable GPU-ready PyTorch `nn.Module` mirror of `differentiable_fresh_conjugate_forward`."""

        def __init__(self, c: CochannelSeparatorConfig | None = None) -> None:
            super().__init__()
            cfg = c if c is not None else CochannelSeparatorConfig()
            self.config = cfg
            self.log_smooth_sigma = nn.Parameter(
                torch.tensor(math.log(max(1.0, cfg.smooth_bins / 2.5)), dtype=torch.float32)
            )
            self.log_gate_temp = nn.Parameter(
                torch.tensor(math.log(0.08), dtype=torch.float32)
            )

        def forward_with_diagnostics(
            self,
            y: torch.Tensor,
            *,
            shift_freq_norm: float = 0.0,
            use_exact_sigmoid_gate: bool = True,
        ) -> dict[str, torch.Tensor]:
            if y.ndim == 1:
                y_in = y.unsqueeze(0)
            elif y.ndim == 2 and not y.is_complex() and y.shape[-1] == 2:
                y_in = torch.complex(y[..., 0].float(), y[..., 1].float()).unsqueeze(0)
            elif y.ndim == 3 and not y.is_complex() and y.shape[-1] == 2:
                y_in = torch.complex(y[..., 0].float(), y[..., 1].float())
            else:
                y_in = y

            dev = y_in.device
            with torch.autocast(device_type=dev.type, enabled=False):
                if not y_in.is_complex():
                    y_c = torch.complex(y_in.float(), torch.zeros_like(y_in.float()))
                else:
                    y_c = y_in.to(torch.complex64)
                bsz, n = y_c.shape

                t = torch.arange(n, device=dev, dtype=torch.float32)
                f_c = 0.5 * float(shift_freq_norm)
                phase = -2.0 * math.pi * f_c * t
                demod = torch.complex(torch.cos(phase), torch.sin(phase)).unsqueeze(0)
                remod = demod.conj()
                y_al = y_c * demod

                Y = torch.fft.fft(y_al, dim=-1)
                idx_neg = (-torch.arange(n, device=dev)) % n
                Y_m = Y[:, idx_neg].conj()

                freqs = torch.fft.fftfreq(n, device=dev, dtype=torch.float32)
                sigma = torch.exp(self.log_smooth_sigma).clamp(min=0.5, max=32.0)
                kern = torch.exp(-2.0 * (math.pi * sigma * freqs).pow(2)).unsqueeze(0)

                def _sm(z: torch.Tensor) -> torch.Tensor:
                    return torch.fft.ifft(torch.fft.fft(z, dim=-1) * kern, dim=-1)

                eps = float(self.config.eps)
                p00 = _sm((Y.real.pow(2) + Y.imag.pow(2)).to(Y.dtype)).real.clamp(min=0.0) + eps
                p11 = _sm((Y_m.real.pow(2) + Y_m.imag.pow(2)).to(Y.dtype)).real.clamp(min=0.0) + eps
                p01 = _sm(Y * Y_m.conj())
                p10 = p01.conj()

                v0 = torch.full((bsz, n), 0.78 + 0.0j, device=dev, dtype=Y.dtype)
                v1 = torch.full((bsz, n), 0.44 + 0.44j, device=dev, dtype=Y.dtype)
                for _ in range(self.config.power_iters):
                    nv0 = p00 * v0 + p01 * v1
                    nv1 = p10 * v0 + p11 * v1
                    nrm = torch.sqrt(nv0.real.pow(2) + nv0.imag.pow(2) + nv1.real.pow(2) + nv1.imag.pow(2) + eps)
                    v0 = nv0 / nrm
                    v1 = nv1 / nrm

                proj1 = v0.conj() * Y + v1.conj() * Y_m
                S1 = v0 * proj1
                coh_sq = (p01.real.pow(2) + p01.imag.pow(2)) / (p00 * p11 + eps)
                if use_exact_sigmoid_gate:
                    # Centered at 0.012 when log_gate_temp == log(0.08) so parity matches NumPy < 1e-4
                    # while keeping finite non-zero autograd gradients on log_gate_temp.
                    temp_sig = 0.012 * torch.exp(self.log_gate_temp - math.log(0.08)).clamp(min=1e-4, max=10.0)
                    gate = torch.sigmoid(((coh_sq - 0.06) / temp_sig).clamp(-30.0, 30.0))
                else:
                    temp = torch.exp(self.log_gate_temp).clamp(min=1e-4, max=2.0)
                    gate = coh_sq / (coh_sq + temp)

                S1_g = gate * S1
                S2_g = Y - S1_g
                s1 = torch.fft.ifft(S1_g, dim=-1) * remod
                s2 = torch.fft.ifft(S2_g, dim=-1) * remod
                return {
                    "stream_1": s1,
                    "stream_2": s2,
                    "coh_sq": coh_sq,
                    "gate": gate,
                }

        def forward(
            self,
            y: torch.Tensor,
            *,
            shift_freq_norm: float = 0.0,
            use_exact_sigmoid_gate: bool = True,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out = self.forward_with_diagnostics(
                y,
                shift_freq_norm=shift_freq_norm,
                use_exact_sigmoid_gate=use_exact_sigmoid_gate,
            )
            return out["stream_1"], out["stream_2"]

    def build_torch_streaming_gdn(config: StreamingGDNConfig | None = None) -> TorchMultiScaleComplexStreamingGDN:
        return TorchMultiScaleComplexStreamingGDN(config)

    def build_torch_cochannel_separator(config: CochannelSeparatorConfig | None = None) -> TorchDifferentiableFreshSeparator:
        return TorchDifferentiableFreshSeparator(config)

    _TORCH_EXPORTS.update(
        {
            "complex_stiefel_tangent": complex_stiefel_tangent,
            "complex_stiefel_step_": complex_stiefel_step_,
            "NestedComplexStiefelPair": NestedComplexStiefelPair,
            "_TypedSlotHead": _TypedSlotHead,
            "TorchZeroPerturbationTextGate": TorchZeroPerturbationTextGate,
            "TorchMultiScaleComplexStreamingGDN": TorchMultiScaleComplexStreamingGDN,
            "TorchDifferentiableFreshSeparator": TorchDifferentiableFreshSeparator,
            "build_torch_streaming_gdn": build_torch_streaming_gdn,
            "build_torch_cochannel_separator": build_torch_cochannel_separator,
        }
    )
    return _TORCH_EXPORTS


def __getattr__(name: str) -> Any:
    if name in {
        "complex_stiefel_tangent",
        "complex_stiefel_step_",
        "NestedComplexStiefelPair",
        "_TypedSlotHead",
        "TorchZeroPerturbationTextGate",
        "TorchMultiScaleComplexStreamingGDN",
        "TorchDifferentiableFreshSeparator",
        "build_torch_streaming_gdn",
        "build_torch_cochannel_separator",
    }:
        exports = _init_torch_exports()
        globals()[name] = exports[name]
        return exports[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))


__all__ = [
    "ARCH_TAG",
    "AdaptiveRereadController",
    "CochannelSeparationResult",
    "CochannelSeparatorConfig",
    "CochannelSubspaceSeparator",
    "DIRECTED_EDGES_12",
    "DeconfoundedL0Frontend",
    "DeconfoundedL0Result",
    "HardAbstainGuard",
    "HardwareImpairmentSpec",
    "KNOWN_PROTOCOLS",
    "L0_FEATURE_NAMES",
    "MultiScaleComplexStreamingGDN",
    "NestedComplexStiefelPair",
    "OPERATOR_NAME",
    "ROI_SLOT_NAMES",
    "RereadConfig",
    "RereadDecision",
    "STIRLING_T2",
    "STIRLING_T4",
    "STIRLING_T6",
    "SeparationStatus",
    "StreamingGDNConfig",
    "StreamingGDNState",
    "TorchDifferentiableFreshSeparator",
    "TorchMultiScaleComplexStreamingGDN",
    "TorchZeroPerturbationTextGate",
    "UNIVERSAL_GLOBAL_SLOT_NAMES",
    "V22_KEY_ANCHORED_IQ_TEMPLATE",
    "V22_NUM_SLOTS",
    "V22_SLOT_NAMES",
    "V22_SLOT_SENTINELS",
    "V30_EXTRA_SENTINELS",
    "V30_KEY_ANCHORED_IQ_TEMPLATE",
    "V30_NUM_SLOTS",
    "V30_SLOT_NAMES",
    "V30_SLOT_SENTINELS",
    "V40_EXTRA_SENTINELS",
    "V40_EXTRA_SLOT_NAMES",
    "V40_KEY_ANCHORED_IQ_TEMPLATE",
    "V40_NUM_SLOTS",
    "V40_SLOT_NAMES",
    "V40_SLOT_SENTINELS",
    "V50_EXTRA_SENTINELS",
    "V50_EXTRA_SLOT_NAMES",
    "V50_KEY_ANCHORED_IQ_TEMPLATE",
    "V50_NUM_SLOTS",
    "V50_SLOT_NAMES",
    "V50_SLOT_SENTINELS",
    "ValidGate",
    "ValidGateDecision",
    "ZeroPerturbationTextGate",
    "_TypedSlotHead",
    "apply_hardware_impairments",
    "apply_odd_parity_sign",
    "build_torch_cochannel_separator",
    "build_torch_streaming_gdn",
    "certify_quantization_cumulant_bounds",
    "complex_stiefel_step_",
    "complex_stiefel_tangent",
    "compute_separation_sir_db",
    "compute_spectral_iou",
    "differentiable_fresh_conjugate_forward",
    "differentiable_power_iteration_2x2",
    "differentiable_power_iteration_3x3",
    "estimate_effective_quantization_proxy",
    "extract_naive_cumulants_baseline",
    "extract_raw_fft_baseline",
    "odd_mask_from_names",
    "synthesize_rf_protocol",
    "verify_bit_exact_identity",
]
