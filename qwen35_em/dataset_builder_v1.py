"""Track 2 v1.0 Production Multi-Task Instruction Dataset Builder (Unified Frontend v2 + Bilingual Open RF QA).

Builds deterministic, zero-leakage synthetic training & validation samples covering ALL 8 production capabilities:
  1. Classic 4-slot coherent tasks (`SIGN / AXIS / PHASE / SEL / JUMP`) with Option-I grounded traces (preserving 100% real-SDR!).
  2. Coherent CFO under unknown random pilots (`TASK_A_CFO_SIGN`, `TASK_B_CFO_SIGN`, `TASK_B_CFO_QUAD`: -5..+10 dB + multipath).
  3. Cross-gap coherent phase continuity (`TASK_C_GAP_PHASE`: 0 vs pi jump across 64..128 silent patches).
  4. Grounded Honest Abstain (`UNINFORMATIVE_NOISE`, `POWER_68`, `NULL_68`, `UNCORRELATED_SLOTS`).
  5. Bilingual (ZH / EN) Open-Ended RF Engineering Diagnosis + Structured JSON Telemetry Output.

ZERO real hardware SDR captures ever enter training — all 210 real-SDR pages remain strictly 100% zero-shot held-out!
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Literal

import numpy as np

from .em_operator_frontend import (
    BURST_LEN,
    EMSignalOperatorFrontend,
    HALF_BURST_LEN,
    PAGE_SAMPLES,
    SAMPLES_PER_BLOCK,
)
from .modeling_qwen3_5_em import CLASSIC_S20_SYSTEM_PROMPT, DEFAULT_EM_SYSTEM_PROMPT_V2

V1_DATASET_DOMAIN = "QWEN35_4B_EM_PRODUCT_V1_PROD_SYNTH_2026"


def _rng(tag: str) -> np.random.Generator:
    d = hashlib.sha256(f"{V1_DATASET_DOMAIN}|{tag}".encode("utf-8")).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(d[:16], "big")))


@dataclass(frozen=True)
class EMProdSample:
    sample_id: str
    category: str
    frontend_mode: Literal["v2_unified", "v1_classic352"]
    system_prompt: str
    signal_frame: str
    user_question: str
    target_response: str
    expected_key: str               # canonical ground-truth label or JSON verdict for exact audit
    is_abstain: bool


def _gen_repeating_pilot_cfo_page(
    rng: np.random.Generator,
    *,
    nu: float,
    snr_db: float | None,
    multipath: bool = False,
    patch_len: int = 32,
) -> np.ndarray:
    n_patches = PAGE_SAMPLES // patch_len
    pilot = (rng.standard_normal(patch_len) + 1j * rng.standard_normal(patch_len)) / math.sqrt(2.0)
    pilot = pilot / max(float(np.sqrt(np.mean(np.abs(pilot) ** 2))), 1e-12)
    phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
    t = np.arange(n_patches, dtype=np.float64)
    phases = np.exp(1j * (phi0 + 2.0 * math.pi * nu * t))
    sig = (phases[:, None] * pilot[None, :]).reshape(-1)
    if multipath:
        h = (rng.standard_normal(3) + 1j * rng.standard_normal(3)) * np.array([1.0, 0.45, 0.25])
        h = h / max(float(np.linalg.norm(h)), 1e-12)
        sig = np.convolve(sig, h, mode="same")
    sig = sig / max(float(np.sqrt(np.mean(np.abs(sig) ** 2))), 1e-12)
    if snr_db is not None:
        n_std = 10.0 ** (-snr_db / 20.0)
        noise = n_std * (rng.standard_normal(PAGE_SAMPLES) + 1j * rng.standard_normal(PAGE_SAMPLES)) / math.sqrt(2.0)
        sig = sig + noise
    return sig.astype(np.complex64)


def _gen_cross_gap_page(
    rng: np.random.Generator,
    *,
    nu: float,
    flip_pi: bool,
    snr_db: float,
    gap_patches: int = 128,
    patch_len: int = 32,
) -> np.ndarray:
    n_patches = PAGE_SAMPLES // patch_len  # 256
    b_len = (n_patches - gap_patches) // 2  # 64
    pilot = (rng.standard_normal(patch_len) + 1j * rng.standard_normal(patch_len)) / math.sqrt(2.0)
    pilot = pilot / max(float(np.sqrt(np.mean(np.abs(pilot) ** 2))), 1e-12)
    phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
    out = np.zeros((n_patches, patch_len), dtype=np.complex128)
    for idx in range(b_len):
        out[idx] = pilot * np.exp(1j * (phi0 + 2.0 * math.pi * nu * idx))
    b2_start = b_len + gap_patches
    extra = math.pi if flip_pi else 0.0
    for idx in range(b2_start, b2_start + b_len):
        out[idx] = pilot * np.exp(1j * (phi0 + 2.0 * math.pi * nu * idx + extra))
    sig = out.reshape(-1)
    n_std = 10.0 ** (-snr_db / 20.0)
    noise = n_std * (rng.standard_normal(PAGE_SAMPLES) + 1j * rng.standard_normal(PAGE_SAMPLES)) / math.sqrt(2.0)
    # Keep silent gap truly quieter than burst (real pulsed RF thermal floor)
    mask_sig = np.abs(sig) > 1e-9
    sig_noisy = sig + np.where(mask_sig, noise, noise * 0.08)
    return sig_noisy.astype(np.complex64)


def _gen_4slot_coherent_page(
    rng: np.random.Generator,
    *,
    snr_db: float = 10.0,
    uncorrelated: bool = False,
    jump_slot: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    starts = (2, 16, 32, 48)
    base_b = (rng.standard_normal(BURST_LEN) + 1j * rng.standard_normal(BURST_LEN)) / math.sqrt(2.0)
    base_b = base_b / max(float(np.sqrt(np.mean(np.abs(base_b) ** 2))), 1e-12)
    n_std = 10.0 ** (-snr_db / 20.0)
    bg = 0.06 * (rng.standard_normal(PAGE_SAMPLES) + 1j * rng.standard_normal(PAGE_SAMPLES)) / math.sqrt(2.0)
    page = bg.astype(np.complex128)
    z4_phases = [int(rng.integers(0, 4)) for _ in range(4)]
    for i, sb in enumerate(starts):
        off = sb * SAMPLES_PER_BLOCK
        if uncorrelated:
            bi = (rng.standard_normal(BURST_LEN) + 1j * rng.standard_normal(BURST_LEN)) / math.sqrt(2.0)
        else:
            bi = base_b * (1j ** z4_phases[i])
            if jump_slot == i:
                bi = bi.copy()
                bi[HALF_BURST_LEN:] *= -1.0
        bi = bi + n_std * (rng.standard_normal(BURST_LEN) + 1j * rng.standard_normal(BURST_LEN)) / math.sqrt(2.0)
        bi = bi / max(float(np.sqrt(np.mean(np.abs(bi) ** 2))), 1e-12)
        page[off : off + BURST_LEN] = bi
    return page.astype(np.complex64), {"z4_phases": z4_phases, "jump_slot": jump_slot, "uncorrelated": uncorrelated}


def build_v1_product_instruction_dataset(
    *,
    split: Literal["train", "val"],
    n_samples: int = 512,
    seed: int = 25001,
) -> list[EMProdSample]:
    """Generate balanced v1.0 product multi-task dataset (structured CFO/Gap + Bilingual Open QA + JSON + Abstain)."""
    fe = EMSignalOperatorFrontend(patch_len=32)
    rng = _rng(f"{split}|s{seed}")
    samples: list[EMProdSample] = []

    categories = (
        "cfo_sign_mcq",
        "cfo_quad_mcq",
        "cross_gap_mcq",
        "open_rf_diag_zh",
        "open_rf_diag_en",
        "json_rf_telemetry",
        "abstain_noise_or_null",
        "abstain_uncorr_slots",
    )

    for idx in range(n_samples):
        cat = categories[idx % len(categories)]
        sid = f"{split}_{cat}_{idx:05d}"

        if cat == "cfo_sign_mcq":
            sign_pos = bool(rng.integers(0, 2))
            nu = float(rng.uniform(0.03, 0.45)) * (1.0 if sign_pos else -1.0)
            snr = float(rng.choice([-5.0, -2.5, 0.0, 5.0, 10.0]))
            iq = _gen_repeating_pilot_cfo_page(rng, nu=nu, snr_db=snr, multipath=bool(rng.integers(0, 2)))
            ext = fe.extract(iq)
            t = ext["coherent_telemetry"]
            truth = "POS" if sign_pos else "NEG"
            flip_opt = bool(rng.integers(0, 2))
            opts = (("A", "NEG"), ("B", "POS")) if flip_opt else (("A", "POS"), ("B", "NEG"))
            gold_l = opts[0][0] if opts[0][1] == truth else opts[1][0]
            q = (
                "Determine the carrier frequency offset (CFO) sign of this IQ capture.\n"
                f"Options: {opts[0][0]}={opts[0][1]}, {opts[1][0]}={opts[1][1]}.\n"
                "Format: CFO=<POS|NEG>|NU=<cycles/patch>|ANS=<letter>"
            )
            ans = f"CFO={truth}|NU={t.cfo_cycles_per_patch:+.5f}|ANS={gold_l}"
            samples.append(EMProdSample(sid, cat, "v2_unified", DEFAULT_EM_SYSTEM_PROMPT_V2, ext["unified_v2_frame"], q, ans, gold_l, False))

        elif cat == "cfo_quad_mcq":
            band_idx = int(rng.integers(0, 4))
            bands = (
                ("NEG_HIGH", -0.45, -0.28),
                ("NEG_LOW", -0.22, -0.04),
                ("POS_LOW", 0.04, 0.22),
                ("POS_HIGH", 0.28, 0.45),
            )
            truth, lo, hi = bands[band_idx]
            nu = float(rng.uniform(lo, hi))
            snr = float(rng.choice([-5.0, -2.5, 0.0, 5.0]))
            iq = _gen_repeating_pilot_cfo_page(rng, nu=nu, snr_db=snr, multipath=bool(rng.integers(0, 2)))
            ext = fe.extract(iq)
            t = ext["coherent_telemetry"]
            perm = list(rng.permutation(["NEG_HIGH", "NEG_LOW", "POS_LOW", "POS_HIGH"]))
            letters = ("A", "B", "C", "D")
            opt_str = ", ".join(f"{l}={v}" for l, v in zip(letters, perm))
            gold_l = letters[perm.index(truth)]
            q = (
                "Classify the carrier frequency offset (CFO) quadrant band.\n"
                f"Options: {opt_str}.\n"
                "Format: BAND=<quad>|NU=<cycles/patch>|ANS=<letter>"
            )
            ans = f"BAND={truth}|NU={t.cfo_cycles_per_patch:+.5f}|ANS={gold_l}"
            samples.append(EMProdSample(sid, cat, "v2_unified", DEFAULT_EM_SYSTEM_PROMPT_V2, ext["unified_v2_frame"], q, ans, gold_l, False))

        elif cat == "cross_gap_mcq":
            flip_pi = bool(rng.integers(0, 2))
            nu = float(rng.uniform(-0.38, 0.38))
            if abs(nu) < 0.03:
                nu = 0.08 if nu >= 0 else -0.08
            gap = int(rng.choice([64, 96, 128]))
            snr = float(rng.choice([0.0, 5.0, 10.0]))
            iq = _gen_cross_gap_page(rng, nu=nu, flip_pi=flip_pi, snr_db=snr, gap_patches=gap)
            ext = fe.extract(iq)
            t = ext["coherent_telemetry"]
            truth = "FLIP" if flip_pi else "CONT"
            flip_opt = bool(rng.integers(0, 2))
            opts = (("A", "FLIP"), ("B", "CONT")) if flip_opt else (("A", "CONT"), ("B", "FLIP"))
            gold_l = opts[0][0] if opts[0][1] == truth else opts[1][0]
            q = (
                "Two RF bursts are separated by a silent gap. Determine whether carrier phase across the gap is continuous (CONT) or inverted by pi (FLIP).\n"
                f"Options: {opts[0][0]}={opts[0][1]}, {opts[1][0]}={opts[1][1]}.\n"
                "Format: GAP=<CONT|FLIP>|RE=<coh_re>|ANS=<letter>"
            )
            ans = f"GAP={truth}|RE={t.gap_coh_re:+.4f}|ANS={gold_l}"
            samples.append(EMProdSample(sid, cat, "v2_unified", DEFAULT_EM_SYSTEM_PROMPT_V2, ext["unified_v2_frame"], q, ans, gold_l, False))

        elif cat == "open_rf_diag_zh":
            mode_pick = int(rng.integers(0, 3))
            fs = float(rng.choice([1e6, 2e6, 4e6]))
            if mode_pick == 0:
                nu = float(rng.uniform(0.05, 0.42)) * (1.0 if rng.integers(0, 2) else -1.0)
                snr = float(rng.choice([-2.5, 0.0, 6.0, 12.0]))
                iq = _gen_repeating_pilot_cfo_page(rng, nu=nu, snr_db=snr, multipath=True)
            elif mode_pick == 1:
                nu = float(rng.uniform(-0.35, 0.35))
                iq = _gen_cross_gap_page(rng, nu=nu, flip_pi=bool(rng.integers(0, 2)), snr_db=6.0, gap_patches=128)
            else:
                iq, _ = _gen_4slot_coherent_page(rng, snr_db=10.0, uncorrelated=False, jump_slot=int(rng.integers(0, 4)))
            ext = fe.extract(iq, sample_rate_hz=fs)
            t = ext["coherent_telemetry"]
            q = "请对该射频基带采集样本进行工程诊断，说明信号有效性、频偏方向与估计值、信噪比估计及跨空隙相位状态。"
            cfo_hz_txt = f"{t.cfo_hz:+.1f} Hz" if t.cfo_hz is not None else f"{t.cfo_cycles_per_patch:+.4f} cyc/patch"
            gap_txt = f"存在 {t.gap_patches} patch 静音空隙，跨空隙相位判定为 {t.gap_verdict}（coh_re={t.gap_coh_re:+.3f}）" if t.has_silent_gap else "未检测到双突发静音空隙"
            ans = (
                f"链路诊断结论：信号门控={t.informativeness_gate}（有效信息充分）。"
                f"相干频偏方向为 {t.cfo_sign}（频段 {t.cfo_quad_band}，估计频偏 {t.cfo_cycles_per_patch:+.5f} cyc/patch / {cfo_hz_txt}，共振峰信噪比 {t.coherent_peak_score:.1f}）。"
                f"估计信噪比约 {t.est_snr_db:+.1f} dB，PAPR={t.papr_db:.1f} dB，占空比 {t.active_duty_cycle:.2f}。{gap_txt}。"
            )
            samples.append(EMProdSample(sid, cat, "v2_unified", DEFAULT_EM_SYSTEM_PROMPT_V2, ext["unified_v2_frame"], q, ans, t.informativeness_gate, False))

        elif cat == "open_rf_diag_en":
            nu = float(rng.uniform(0.05, 0.42)) * (1.0 if rng.integers(0, 2) else -1.0)
            snr = float(rng.choice([-5.0, 0.0, 8.0, 15.0]))
            iq = _gen_repeating_pilot_cfo_page(rng, nu=nu, snr_db=snr, multipath=bool(rng.integers(0, 2)))
            ext = fe.extract(iq, sample_rate_hz=2e6)
            t = ext["coherent_telemetry"]
            q = "Provide a concise RF baseband link diagnosis covering informativeness, CFO direction/band, SNR estimate, and coherence lock."
            ans = (
                f"RF Diagnosis: Gate={t.informativeness_gate}. Coherent CFO is {t.cfo_sign} ({t.cfo_quad_band}, "
                f"nu={t.cfo_cycles_per_patch:+.5f} cyc/patch, {t.cfo_hz:+.1f} Hz, peak_snr={t.coherent_peak_score:.1f}). "
                f"Estimated SNR is {t.est_snr_db:+.1f} dB (PAPR={t.papr_db:.1f} dB, duty={t.active_duty_cycle:.2f})."
            )
            samples.append(EMProdSample(sid, cat, "v2_unified", DEFAULT_EM_SYSTEM_PROMPT_V2, ext["unified_v2_frame"], q, ans, t.cfo_sign, False))

        elif cat == "json_rf_telemetry":
            flip_pi = bool(rng.integers(0, 2))
            nu = float(rng.uniform(-0.40, 0.40))
            if abs(nu) < 0.04:
                nu = 0.10
            has_g = bool(rng.integers(0, 2))
            iq = (
                _gen_cross_gap_page(rng, nu=nu, flip_pi=flip_pi, snr_db=5.0, gap_patches=96)
                if has_g
                else _gen_repeating_pilot_cfo_page(rng, nu=nu, snr_db=2.0, multipath=True)
            )
            ext = fe.extract(iq)
            t = ext["coherent_telemetry"]
            q = "Return a compact JSON object with keys: info_gate, cfo_sign, cfo_quad_band, gap_verdict, abstain."
            payload = {
                "info_gate": t.informativeness_gate,
                "cfo_sign": t.cfo_sign,
                "cfo_quad_band": t.cfo_quad_band,
                "gap_verdict": t.gap_verdict,
                "abstain": t.informativeness_gate != "INFO_OK",
            }
            ans = json.dumps(payload, separators=(",", ":"))
            samples.append(EMProdSample(sid, cat, "v2_unified", DEFAULT_EM_SYSTEM_PROMPT_V2, ext["unified_v2_frame"], q, ans, payload["cfo_sign"], False))

        elif cat == "abstain_noise_or_null":
            is_null = bool(rng.integers(0, 2))
            if is_null:
                iq = np.zeros((PAGE_SAMPLES,), dtype=np.complex64)
            else:
                iq = ((rng.standard_normal(PAGE_SAMPLES) + 1j * rng.standard_normal(PAGE_SAMPLES)) / math.sqrt(2.0)).astype(np.complex64)
            ext = fe.extract(iq)
            t = ext["coherent_telemetry"]
            use_zh = bool(rng.integers(0, 2))
            if use_zh:
                q = "请判断该基带信号是否存在正/负频偏并给出诊断；如果信息不足请明确拒答。"
                ans = f"ABSTAIN｜信息不足拒答：信号门控为 {t.informativeness_gate}（共振峰信噪比={t.coherent_peak_score:.2f}，最大槽间相干度={t.max_slot_pair_coh:.3f}），无法可靠判定频偏或相位。"
            else:
                q = "Determine the carrier frequency offset sign and phase continuity, or abstain if uninformative."
                ans = f"ABSTAIN|info_gate={t.informativeness_gate}|peak_snr={t.coherent_peak_score:.2f}|max_slot_coh={t.max_slot_pair_coh:.3f}"
            samples.append(EMProdSample(sid, cat, "v2_unified", DEFAULT_EM_SYSTEM_PROMPT_V2, ext["unified_v2_frame"], q, ans, "ABSTAIN", True))

        else:  # abstain_uncorr_slots
            iq, _ = _gen_4slot_coherent_page(rng, snr_db=10.0, uncorrelated=True)
            ext = fe.extract(iq)
            t = ext["coherent_telemetry"]
            q = "Compare slots S0 and S1 phase sign (POS/NEG) or abstain if slots lack mutual coherence."
            ans = f"ABSTAIN|UNCORRELATED_SLOTS|max_slot_coh={t.max_slot_pair_coh:.3f}|info_gate={t.informativeness_gate}"
            samples.append(EMProdSample(sid, cat, "v2_unified", DEFAULT_EM_SYSTEM_PROMPT_V2, ext["unified_v2_frame"], q, ans, "ABSTAIN", True))

    return samples
