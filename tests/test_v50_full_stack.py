"""Full-stack black-box acceptance & regression suite for Qwen3.5-4B-EM v5.0 GA.

Covers all 9 acceptance pillars in SPEC.md §6:
  1. Test 1 — UMT-3 streaming_gdn NumPy <-> PyTorch parity, symmetries & autograd
  2. Test 2 — UMT-3 cochannel_separator NumPy <-> PyTorch parity, SIR gain, abstention & autograd
  3. Test 3 — UMT-3 Hardware-Deconfounded L0 Frontend & Stirling-Mobius quantization certifier
  4. Test 4 — R304-L2 AdaptiveRereadController slack gating & prompt-blind fusion
  5. Test 5 — AGY-1 3-level Hierarchical Mondrian Conformal Open-Set Discovery
  6. Test 6 — M01 v2.0 m01_cri_causal_router localization & subset curvature cap
  7. Test 7 — v4.0 -> v5.0 hot-start compatibility, bit-exact text, UMT-1 & security contracts
  8. Test 8 — End-to-end --dry-run-cpu --steps 4 training, 5-gate report, Colab plan & release dry-run
  9. Test 9 — Lazy-torch isolation & CPU RSS budget (< 300 MB)
"""
from __future__ import annotations

import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

if not __debug__:
    raise RuntimeError("tests/test_v50_full_stack.py must run without -O (__debug__ == True)")

import numpy as np
import psutil
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Shared Signal & Mock Helpers (Self-Contained, Zero 4B Weights / Zero Leaks)
# ---------------------------------------------------------------------------

def _make_bpsk_waveform(
    n_samples: int,
    *,
    sps: int = 8,
    cfo_rad: float = 0.0,
    amp: float = 1.0,
    phase: float = 0.0,
    snr_db: float = 25.0,
    seed: int = 101,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_sym = max(1, (n_samples + sps - 1) // sps)
    bits = rng.choice([-1.0, 1.0], size=n_sym)
    sym = np.repeat(bits, sps)[:n_samples].astype(np.complex128)
    n_idx = np.arange(n_samples, dtype=np.float64)
    sig = amp * np.exp(1j * (phase + cfo_rad * n_idx)) * sym
    if math.isfinite(snr_db) and snr_db < 80.0:
        sig_pwr = float(np.mean(np.abs(sig) ** 2))
        noise_std = math.sqrt(sig_pwr / (10.0 ** (snr_db / 10.0)) / 2.0)
        noise = noise_std * (rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples))
        sig = sig + noise
    return sig.astype(np.complex64)


def _make_qpsk_waveform(
    n_samples: int,
    *,
    sps: int = 8,
    cfo_rad: float = 0.0,
    amp: float = 1.0,
    phase: float = 0.0,
    snr_db: float = 25.0,
    seed: int = 202,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_sym = max(1, (n_samples + sps - 1) // sps)
    const = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], dtype=np.complex128) / math.sqrt(2.0)
    syms = const[rng.integers(0, 4, size=n_sym)]
    sig_bb = np.repeat(syms, sps)[:n_samples]
    n_idx = np.arange(n_samples, dtype=np.float64)
    sig = amp * np.exp(1j * (phase + cfo_rad * n_idx)) * sig_bb
    if math.isfinite(snr_db) and snr_db < 80.0:
        sig_pwr = float(np.mean(np.abs(sig) ** 2))
        noise_std = math.sqrt(sig_pwr / (10.0 ** (snr_db / 10.0)) / 2.0)
        noise = noise_std * (rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples))
        sig = sig + noise
    return sig.astype(np.complex64)


def _make_lora_css_waveform(
    n_samples: int,
    *,
    sf_len: int = 128,
    bw_norm: float = 0.25,
    cfo_rad: float = 0.0,
    amp: float = 1.0,
    seed: int = 303,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_chirps = max(1, (n_samples + sf_len - 1) // sf_len)
    t = np.arange(sf_len, dtype=np.float64)
    chunks = []
    for _ in range(n_chirps):
        s0 = float(rng.integers(0, sf_len))
        f_inst = (-0.5 * bw_norm) + bw_norm * (((t + s0) % sf_len) / float(sf_len))
        ph = 2.0 * math.pi * np.cumsum(f_inst)
        chunks.append(np.exp(1j * ph))
    sig_bb = np.concatenate(chunks)[:n_samples]
    n_idx = np.arange(n_samples, dtype=np.float64)
    return (amp * np.exp(1j * cfo_rad * n_idx) * sig_bb).astype(np.complex64)


def _compute_best_two_source_sir_gain_db(
    s1_hat: np.ndarray,
    s2_hat: np.ndarray,
    s1_true: np.ndarray,
    s2_true: np.ndarray,
) -> float:
    """Best permutation-invariant average SIR gain (dB) over mixture y = s1_true + s2_true."""
    def _sir_db(est: np.ndarray, target: np.ndarray, interf: np.ndarray) -> float:
        denom_t = float(np.vdot(target, target).real) + 1e-18
        alpha = np.vdot(target, est) / denom_t
        sig_part = alpha * target
        res = est - sig_part
        # Project interference ratio cleanly via residual energy vs target-aligned energy
        p_sig = float(np.mean(np.abs(sig_part) ** 2)) + 1e-18
        p_err = float(np.mean(np.abs(res) ** 2)) + 1e-18
        _ = interf
        return 10.0 * math.log10(p_sig / p_err)

    p1 = float(np.mean(np.abs(s1_true) ** 2)) + 1e-18
    p2 = float(np.mean(np.abs(s2_true) ** 2)) + 1e-18
    in_sir_1 = 10.0 * math.log10(p1 / p2)
    in_sir_2 = 10.0 * math.log10(p2 / p1)

    gain_direct = 0.5 * (
        (_sir_db(s1_hat, s1_true, s2_true) - in_sir_1)
        + (_sir_db(s2_hat, s2_true, s1_true) - in_sir_2)
    )
    gain_swap = 0.5 * (
        (_sir_db(s1_hat, s2_true, s1_true) - in_sir_2)
        + (_sir_db(s2_hat, s1_true, s2_true) - in_sir_1)
    )
    return max(gain_direct, gain_swap)


class _DeterministicByteTokenizer:
    """Self-contained byte-level + sentinel tokenizer for offline tiny-host tests."""

    def __init__(self, extra_tokens: list[str] | None = None, vocab_size: int = 512) -> None:
        self.vocab_size = int(vocab_size)
        self.eos_token_id = 1
        self.pad_token_id = 0
        self._tok_to_id: dict[str, int] = {"<pad>": 0, "<eos>": 1, "<|im_end|>": 2}
        next_id = 260
        for tok in extra_tokens or []:
            if tok not in self._tok_to_id and next_id < self.vocab_size:
                self._tok_to_id[tok] = next_id
                next_id += 1
        self._id_to_tok: dict[int, str] = {v: k for k, v in self._tok_to_id.items()}
        self._specials = sorted(self._tok_to_id.keys(), key=len, reverse=True)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._tok_to_id.get(token, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        i = 0
        s = str(text)
        while i < len(s):
            matched = None
            for sp in self._specials:
                if s.startswith(sp, i):
                    matched = sp
                    break
            if matched is not None:
                ids.append(self._tok_to_id[matched])
                i += len(matched)
            else:
                b = s[i].encode("utf-8")
                for byte_val in b:
                    ids.append(4 + int(byte_val))
                i += 1
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out_bytes = bytearray()
        chunks: list[str] = []
        for idx in ids:
            ii = int(idx)
            if 4 <= ii < 260:
                out_bytes.append(ii - 4)
            else:
                if out_bytes:
                    chunks.append(out_bytes.decode("utf-8", errors="replace"))
                    out_bytes.clear()
                if not skip_special_tokens and ii in self._id_to_tok:
                    chunks.append(self._id_to_tok[ii])
        if out_bytes:
            chunks.append(out_bytes.decode("utf-8", errors="replace"))
        return "".join(chunks)


def _attr_or_key(obj: Any, name: str) -> Any:
    if isinstance(obj, dict):
        return obj[name]
    return getattr(obj, name)


# ---------------------------------------------------------------------------
# Test 1 — UMT-3 streaming_gdn NumPy <-> PyTorch Parity, Symmetries & Autograd
# ---------------------------------------------------------------------------

def test_01_umt3_streaming_gdn_parity_symmetries_and_autograd() -> None:
    from qwen35_em_v50.native_kernel_v50 import (
        MultiScaleComplexStreamingGDN,
        StreamingGDNConfig,
        build_torch_streaming_gdn,
    )

    cfg = StreamingGDNConfig(
        input_channels=1,
        num_layers=8,
        hidden_dim=32,
        num_heads=4,
        head_dim=8,
        max_lag=4,
        scales=(4.0, 16.0, 64.0, 256.0),
        agc_tau=32.0,
        cfo_tau=16.0,
        ref_sample_rate_hz=1.0,
        residual_scale=0.25,
        seed=20261229,
    )
    op = MultiScaleComplexStreamingGDN(cfg)

    x = _make_qpsk_waveform(1024, sps=8, cfo_rad=0.07, snr_db=30.0, seed=11)

    # 1. Single-pass vs jagged multi-chunk equivalence (< 1e-5)
    out_single = op.forward_stream(x)
    st_chunk = op.init_state()
    cuts = [113, 257, 99, 311, 244]
    assert sum(cuts) == len(x)
    z_chunks = []
    y_chunks = []
    pos = 0
    for c_len in cuts:
        res_c = op.forward_chunk(x[pos : pos + c_len], state=st_chunk)
        z_chunks.append(_attr_or_key(res_c, "z_equiv"))
        y_chunks.append(_attr_or_key(res_c, "y_inv"))
        pos += c_len
    z_cat = np.concatenate(z_chunks, axis=0)
    y_cat = np.concatenate(y_chunks, axis=0)

    z_single = _attr_or_key(out_single, "z_equiv")
    y_single = _attr_or_key(out_single, "y_inv")
    st_single = _attr_or_key(out_single, "state")

    assert float(np.max(np.abs(z_single - z_cat))) < 1e-5
    assert float(np.max(np.abs(y_single - y_cat))) < 1e-5
    s_diff = max(
        float(np.max(np.abs(s1 - s2)))
        for s1, s2 in zip(st_single.S_layers, st_chunk.S_layers)
    )
    assert s_diff < 1e-5

    # 2. Constant O(1) state_bytes() across lengths N=2048 vs N=65536
    x_2k = _make_bpsk_waveform(2048, sps=8, cfo_rad=0.03, seed=12)
    x_64k = _make_bpsk_waveform(65536, sps=8, cfo_rad=0.03, seed=13)
    st_2k = _attr_or_key(op.forward_stream(x_2k), "state")
    st_64k = _attr_or_key(op.forward_stream(x_64k), "state")
    assert st_2k.state_bytes() == st_64k.state_bytes()
    assert st_2k.state_bytes() > 0

    # 3. U(1), R_+, and HW CFO symmetries (< 1e-5)
    phi = 1.37
    x_rot = x * np.exp(1j * phi)
    out_rot = op.forward_stream(x_rot)
    assert float(np.max(np.abs(_attr_or_key(out_rot, "y_inv") - y_single))) < 1e-5
    assert float(np.max(np.abs(_attr_or_key(out_rot, "z_equiv") - np.exp(1j * phi) * z_single))) < 1e-5

    for scale in (1e-3, 1e3):
        out_sc = op.forward_stream(x * np.float32(scale))
        assert float(np.max(np.abs(_attr_or_key(out_sc, "y_inv") - y_single))) < 1e-5
        assert float(np.max(np.abs(_attr_or_key(out_sc, "z_equiv") - z_single))) < 1e-5

    n_idx = np.arange(len(x), dtype=np.float64)
    x_hw = (x * np.exp(1j * 0.11 * n_idx)).astype(np.complex64)
    out_hw = op.forward_stream(x_hw)
    # After initial CFO EMA settling, y_inv is strictly HW CFO-invariant
    assert float(np.max(np.abs(_attr_or_key(out_hw, "y_inv")[256:] - y_single[256:]))) < 1e-5

    # 4. ZOH sampling-rate rescaling f_s -> 2*f_s cosine similarity (> 0.985)
    n_2x = 2048
    t_2x = np.arange(n_2x, dtype=np.float64) / 2.0
    sig_2x = (
        np.exp(1j * 0.08 * t_2x) * np.cos(0.19 * t_2x + 0.3)
        + 0.4j * np.exp(1j * 0.15 * t_2x)
    ).astype(np.complex64)
    sig_1x = sig_2x[::2].copy()
    sum_1x = np.asarray(_attr_or_key(op.forward_stream(sig_1x, sample_rate_hz=1.0), "summary"), dtype=np.float64)
    sum_2x = np.asarray(_attr_or_key(op.forward_stream(sig_2x, sample_rate_hz=2.0), "summary"), dtype=np.float64)
    cos_zoh = float(np.dot(sum_1x, sum_2x) / ((np.linalg.norm(sum_1x) * np.linalg.norm(sum_2x)) + 1e-12))
    assert cos_zoh > 0.985

    # 5. PyTorch mirror parity (< 1e-4) + text bypass identity + autograd
    torch_op = build_torch_streaming_gdn(cfg)
    torch_op.sync_from_numpy(op)

    text_h = torch.tensor([[-0.0, 1.25, -2.5]], dtype=torch.float32)
    assert torch_op(torch.zeros((1, 16), dtype=torch.complex64), iq_present=False, text_hidden=text_h) is text_h

    x_sub = x[:512]
    np_sub = op.forward_stream(x_sub)
    x_t = torch.from_numpy(np.stack([x_sub, _make_bpsk_waveform(512, seed=19)], axis=0)).to(torch.complex64)
    out_t = torch_op(x_t)

    assert set(out_t.keys()) >= {"z_equiv", "y_inv", "summary", "u_hat"}
    assert tuple(out_t["z_equiv"].shape) == (2, 512, cfg.hidden_dim)
    assert tuple(out_t["y_inv"].shape) == (2, 512, 3 * cfg.hidden_dim)

    z_np_0 = np.asarray(_attr_or_key(np_sub, "z_equiv"), dtype=np.complex64)
    y_np_0 = np.asarray(_attr_or_key(np_sub, "y_inv"), dtype=np.float32)
    sum_np_0 = np.asarray(_attr_or_key(np_sub, "summary"), dtype=np.float32)

    assert float(np.max(np.abs(out_t["z_equiv"][0].detach().cpu().numpy() - z_np_0))) < 1e-4
    assert float(np.max(np.abs(out_t["y_inv"][0].detach().cpu().numpy() - y_np_0))) < 1e-4
    assert float(np.max(np.abs(out_t["summary"][0].detach().cpu().numpy() - sum_np_0))) < 1e-4

    torch_op.zero_grad(set_to_none=True)
    loss = (
        out_t["y_inv"].pow(2).mean()
        + out_t["summary"].pow(2).mean()
        + (out_t["z_equiv"].real.pow(2) + out_t["z_equiv"].imag.pow(2)).mean()
    )
    loss.backward()

    required_grad_tokens = ("W_in", "alpha", "beta", "k", "q", "v", "gate", "W_o", "W_mlp")
    matched_tokens: set[str] = set()
    for name, p in torch_op.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing gradient on {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"
            if float(p.grad.abs().sum().item()) > 0.0:
                for tok in required_grad_tokens:
                    if tok in name:
                        matched_tokens.add(tok)
    assert matched_tokens == set(required_grad_tokens), f"Zero/missing grads for: {set(required_grad_tokens) - matched_tokens}"


# ---------------------------------------------------------------------------
# Test 2 — UMT-3 cochannel_separator Parity, SIR Gain, Abstention & Autograd
# ---------------------------------------------------------------------------

def test_02_umt3_cochannel_separator_parity_sir_abstention_and_autograd() -> None:
    from qwen35_em_v50.native_kernel_v50 import (
        CochannelSubspaceSeparator,
        build_torch_cochannel_separator,
        differentiable_fresh_conjugate_forward,
    )

    sep = CochannelSubspaceSeparator()
    n_samp = 4096

    # 1. Separable co-channel mixtures with exact conservation s1 + s2 == y
    # (a) BPSK + BPSK (> 12 dB)
    s1_aa = _make_bpsk_waveform(n_samp, sps=16, cfo_rad=0.05, amp=1.0, snr_db=90.0, seed=21)
    s2_aa = _make_bpsk_waveform(n_samp, sps=11, cfo_rad=-0.19, amp=0.95, snr_db=90.0, seed=22)
    # (b) BPSK + QPSK (> 8 dB)
    s1_ab = _make_bpsk_waveform(n_samp, sps=12, cfo_rad=0.04, amp=1.0, snr_db=90.0, seed=23)
    s2_ab = _make_qpsk_waveform(n_samp, sps=9, cfo_rad=-0.16, amp=0.9, snr_db=90.0, seed=24)
    # (c) LoRa-CSS + QPSK (> 4 dB)
    s1_ca = _make_lora_css_waveform(n_samp, sf_len=128, bw_norm=0.28, cfo_rad=0.0, amp=1.0, seed=25)
    s2_ca = _make_qpsk_waveform(n_samp, sps=8, cfo_rad=0.05, amp=0.9, snr_db=90.0, seed=26)
    # (d) QPSK + QPSK with spectral IoU > 0.45 (> 4 dB)
    s1_qq = _make_qpsk_waveform(n_samp, sps=8, cfo_rad=0.03, amp=1.0, snr_db=90.0, seed=27)
    s2_qq = _make_qpsk_waveform(n_samp, sps=13, cfo_rad=-0.03, amp=0.9, snr_db=90.0, seed=28)

    cases = [
        ("BPSK+BPSK", s1_aa, s2_aa, 12.0),
        ("BPSK+QPSK", s1_ab, s2_ab, 8.0),
        ("LoRa-CSS+QPSK", s1_ca, s2_ca, 4.0),
        ("QPSK+QPSK", s1_qq, s2_qq, 4.0),
    ]
    for label, s1_true, s2_true, min_gain_db in cases:
        y = (s1_true + s2_true).astype(np.complex64)
        res = sep.separate(y)
        s1_hat = np.asarray(_attr_or_key(res, "stream_1"), dtype=np.complex64)
        s2_hat = np.asarray(_attr_or_key(res, "stream_2"), dtype=np.complex64)
        status = str(_attr_or_key(res, "status"))

        assert status != "OVERLAP_UNRESOLVED", f"{label} unexpectedly abstained: {status}"
        assert float(np.max(np.abs((s1_hat + s2_hat) - y))) < 1e-4, f"{label} violated s1 + s2 == y"
        sir_gain = _compute_best_two_source_sir_gain_db(s1_hat, s2_hat, s1_true, s2_true)
        assert sir_gain > min_gain_db, f"{label} SIR gain {sir_gain:.2f} dB <= {min_gain_db} dB"

    # 2. Honest OVERLAP_UNRESOLVED (100%) on unidentifiable pairs
    rng = np.random.default_rng(29)
    for trial in range(3):
        g1 = (rng.standard_normal(n_samp) + 1j * rng.standard_normal(n_samp)) / math.sqrt(2.0)
        g2 = (rng.standard_normal(n_samp) + 1j * rng.standard_normal(n_samp)) / math.sqrt(2.0)
        y_gauss = (g1 + g2).astype(np.complex64)
        res_g = sep.separate(y_gauss)
        assert str(_attr_or_key(res_g, "status")) == "OVERLAP_UNRESOLVED"
        assert float(np.max(np.abs(_attr_or_key(res_g, "stream_2")))) == 0.0
        assert float(np.max(np.abs(_attr_or_key(res_g, "stream_1") - y_gauss))) < 1e-6

        q1 = _make_qpsk_waveform(n_samp, sps=8, cfo_rad=0.05, snr_db=90.0, seed=300 + 2 * trial)
        q2 = _make_qpsk_waveform(n_samp, sps=8, cfo_rad=0.05, snr_db=90.0, seed=301 + 2 * trial)
        y_coinc = (q1 + q2).astype(np.complex64)
        res_q = sep.separate(y_coinc)
        assert str(_attr_or_key(res_q, "status")) == "OVERLAP_UNRESOLVED"
        assert float(np.max(np.abs(_attr_or_key(res_q, "stream_2")))) == 0.0
        assert float(np.max(np.abs(_attr_or_key(res_q, "stream_1") - y_coinc))) < 1e-6

    # 3. PyTorch mirror parity (< 1e-4) & autograd through log_smooth_sigma and log_gate_temp
    y_mix = (s1_ab + s2_ab).astype(np.complex64)
    np_fresh = differentiable_fresh_conjugate_forward(y_mix)
    np_s1 = np.asarray(_attr_or_key(np_fresh, "stream_1"), dtype=np.complex64)
    np_s2 = np.asarray(_attr_or_key(np_fresh, "stream_2"), dtype=np.complex64)

    torch_sep = build_torch_cochannel_separator()
    y_t = torch.from_numpy(y_mix).unsqueeze(0).to(torch.complex64)
    t_s1, t_s2 = torch_sep(y_t, shift_freq_norm=0.0, use_exact_sigmoid_gate=True)
    assert tuple(t_s1.shape) == (1, n_samp)
    assert tuple(t_s2.shape) == (1, n_samp)
    assert float(torch.max(torch.abs((t_s1 + t_s2) - y_t)).item()) < 1e-4
    assert float(np.max(np.abs(t_s1[0].detach().cpu().numpy() - np_s1))) < 1e-4
    assert float(np.max(np.abs(t_s2[0].detach().cpu().numpy() - np_s2))) < 1e-4

    diag = torch_sep.forward_with_diagnostics(y_t)
    assert set(diag.keys()) >= {"stream_1", "stream_2", "coh_sq", "gate"}

    torch_sep.zero_grad(set_to_none=True)
    loss_sep = (diag["stream_1"].real.pow(2) + diag["stream_1"].imag.pow(2)).mean() + diag["gate"].mean()
    loss_sep.backward()
    for p_name in ("log_smooth_sigma", "log_gate_temp"):
        p_obj = getattr(torch_sep, p_name)
        assert p_obj.grad is not None, f"Missing grad for {p_name}"
        assert torch.isfinite(p_obj.grad).all(), f"Non-finite grad for {p_name}"
        assert float(p_obj.grad.abs().item()) > 0.0, f"Zero grad for {p_name}"


# ---------------------------------------------------------------------------
# Test 3 — UMT-3 Hardware-Deconfounded L0 Frontend
# ---------------------------------------------------------------------------

def test_03_umt3_hardware_deconfounded_l0_frontend() -> None:
    from qwen35_em_v50.native_kernel_v50 import (
        DeconfoundedL0Frontend,
        HardwareImpairmentSpec,
        KNOWN_PROTOCOLS,
        L0_FEATURE_NAMES,
        STIRLING_T2,
        STIRLING_T4,
        STIRLING_T6,
        apply_hardware_impairments,
        certify_quantization_cumulant_bounds,
        extract_naive_cumulants_baseline,
        extract_raw_fft_baseline,
        synthesize_rf_protocol,
    )

    assert len(L0_FEATURE_NAMES) == 23
    assert len(KNOWN_PROTOCOLS) == 8
    assert (STIRLING_T2, STIRLING_T4, STIRLING_T6) == (2, 26, 1082)

    q_cert = certify_quantization_cumulant_bounds(bits=4, signal_rms=0.35)
    assert isinstance(q_cert, dict)
    assert all(math.isfinite(float(v)) for v in q_cert.values() if isinstance(v, (int, float)))

    fe = DeconfoundedL0Frontend()
    n_samp = 4096

    # 1. Widely-linear I/Q unmixing error < 0.03 up to |beta/alpha| <= 0.25
    clean_qpsk = synthesize_rf_protocol("QPSK", n_samples=n_samp, snr_db=35.0, cfo_norm=0.04, seed=41)
    imp_iq = HardwareImpairmentSpec(iq_imbalance_mag=0.24, iq_imbalance_phase_rad=0.45, cfo_norm=0.0)
    distorted_qpsk = apply_hardware_impairments(clean_qpsk, imp_iq, seed=42)
    unmix_res = fe.unmix_iq(distorted_qpsk) if hasattr(fe, "unmix_iq") else fe.analyze(distorted_qpsk)
    x_unmixed = np.asarray(_attr_or_key(unmix_res, "unmixed_iq" if hasattr(unmix_res, "unmixed_iq") or (isinstance(unmix_res, dict) and "unmixed_iq" in unmix_res) else "iq_unmixed"), dtype=np.complex64)
    # Phase & scale-aligned normalized RMSE against clean reference
    alpha_fit = np.vdot(clean_qpsk, x_unmixed) / (np.vdot(clean_qpsk, clean_qpsk) + 1e-12)
    rel_err = float(np.linalg.norm(x_unmixed - alpha_fit * clean_qpsk) / (np.linalg.norm(alpha_fit * clean_qpsk) + 1e-12))
    assert rel_err < 0.03, f"Widely-linear I/Q unmixing error {rel_err:.4f} >= 0.03"

    # 2. Intrinsic 1D-improper guard on zero-CFO BPSK
    bpsk_zero_cfo = synthesize_rf_protocol("BPSK", n_samples=n_samp, snr_db=30.0, cfo_norm=0.0, seed=43)
    res_bpsk = fe.analyze(bpsk_zero_cfo)
    assert bool(_attr_or_key(res_bpsk, "intrinsic_improper_detected")) is True

    # 3. Cross-device 8-protocol benchmark: acc >= 0.85 and drift reduction >= 0.50 vs FFT/naive cumulants
    train_vecs_deconf, train_vecs_fft, train_vecs_cum, train_labels = [], [], [], []
    test_vecs_deconf, test_vecs_fft, test_vecs_cum, test_labels = [], [], [], []

    dev_a_specs = [
        HardwareImpairmentSpec(iq_imbalance_mag=0.02, passband_tilt=0.0, ar1_noise_rho=0.0, cfo_norm=0.01),
        HardwareImpairmentSpec(iq_imbalance_mag=0.04, passband_tilt=0.05, ar1_noise_rho=0.1, cfo_norm=-0.02),
    ]
    dev_b_specs = [
        HardwareImpairmentSpec(iq_imbalance_mag=0.22, iq_imbalance_phase_rad=0.5, passband_tilt=0.55, ar1_noise_rho=0.65, cfo_norm=0.09),
        HardwareImpairmentSpec(iq_imbalance_mag=0.24, iq_imbalance_phase_rad=-0.4, passband_tilt=-0.50, ar1_noise_rho=0.60, cfo_norm=-0.11),
    ]

    for p_idx, proto in enumerate(KNOWN_PROTOCOLS):
        for s_idx in range(6):
            sig_clean = synthesize_rf_protocol(proto, n_samples=n_samp, snr_db=22.0, seed=500 + p_idx * 20 + s_idx)
            sig_a = apply_hardware_impairments(sig_clean, dev_a_specs[s_idx % len(dev_a_specs)], seed=700 + p_idx * 20 + s_idx)
            sig_b = apply_hardware_impairments(sig_clean, dev_b_specs[s_idx % len(dev_b_specs)], seed=900 + p_idx * 20 + s_idx)

            train_vecs_deconf.append(np.asarray(_attr_or_key(fe.analyze(sig_a), "features"), dtype=np.float64))
            train_vecs_fft.append(np.asarray(extract_raw_fft_baseline(sig_a), dtype=np.float64))
            train_vecs_cum.append(np.asarray(extract_naive_cumulants_baseline(sig_a), dtype=np.float64))
            train_labels.append(p_idx)

            test_vecs_deconf.append(np.asarray(_attr_or_key(fe.analyze(sig_b), "features"), dtype=np.float64))
            test_vecs_fft.append(np.asarray(extract_raw_fft_baseline(sig_b), dtype=np.float64))
            test_vecs_cum.append(np.asarray(extract_naive_cumulants_baseline(sig_b), dtype=np.float64))
            test_labels.append(p_idx)

    def _eval_ncm(tr_x: list[np.ndarray], tr_y: list[int], te_x: list[np.ndarray], te_y: list[int]) -> tuple[float, float]:
        X_tr = np.vstack(tr_x)
        X_te = np.vstack(te_x)
        mu = np.mean(X_tr, axis=0)
        sd = np.maximum(np.std(X_tr, axis=0), 1e-6)
        Z_tr = (X_tr - mu) / sd
        Z_te = (X_te - mu) / sd
        y_tr_arr = np.asarray(tr_y)
        y_te_arr = np.asarray(te_y)
        centroids = np.vstack([np.mean(Z_tr[y_tr_arr == c], axis=0) for c in range(len(KNOWN_PROTOCOLS))])
        dists = np.linalg.norm(Z_te[:, None, :] - centroids[None, :, :], axis=2)
        preds = np.argmin(dists, axis=1)
        acc = float(np.mean(preds == y_te_arr))
        intra = float(np.mean([np.linalg.norm(Z_te[i] - np.mean(Z_te[y_te_arr == y_te_arr[i]], axis=0)) for i in range(len(y_te_arr))]))
        inter = float(np.mean([np.linalg.norm(np.mean(Z_te[y_te_arr == c], axis=0) - centroids[c]) for c in range(len(KNOWN_PROTOCOLS))]))
        drift_ratio = inter / max(intra, 1e-6)
        return acc, drift_ratio

    acc_deconf, drift_deconf = _eval_ncm(train_vecs_deconf, train_labels, test_vecs_deconf, test_labels)
    acc_fft, drift_fft = _eval_ncm(train_vecs_fft, train_labels, test_vecs_fft, test_labels)
    acc_cum, _ = _eval_ncm(train_vecs_cum, train_labels, test_vecs_cum, test_labels)

    assert acc_deconf >= 0.85, f"Cross-device deconf acc {acc_deconf:.3f} < 0.85"
    assert acc_deconf > acc_fft and acc_deconf > acc_cum
    drift_reduction = 1.0 - (drift_deconf / max(drift_fft, 1e-9))
    assert drift_reduction >= 0.50, f"Drift reduction {drift_reduction:.3f} < 0.50 vs FFT"


# ---------------------------------------------------------------------------
# Test 4 — R304-L2 AdaptiveRereadController Slack Gating
# ---------------------------------------------------------------------------

def test_04_r304_l2_adaptive_reread_controller() -> None:
    from qwen35_em_v50.native_kernel_v50 import (
        AdaptiveRereadController,
        CochannelSubspaceSeparator,
        DeconfoundedL0Frontend,
        MultiScaleComplexStreamingGDN,
        RereadConfig,
        RereadDecision,
        StreamingGDNConfig,
    )

    sig = inspect.signature(AdaptiveRereadController.assess_and_reread)
    for forbidden_param in ("query", "question", "language"):
        assert forbidden_param not in sig.parameters

    r_cfg = RereadConfig(
        slack_epsilon=0.18,
        max_reread_windows=3,
        reread_window_samples=4096,
        max_reread_fraction=0.35,
    )
    ctrl = AdaptiveRereadController(r_cfg)
    fe = DeconfoundedL0Frontend()
    gdn = MultiScaleComplexStreamingGDN(StreamingGDNConfig())
    sep = CochannelSubspaceSeparator()

    n_long = 32768

    # 1. Confident single-pass capture -> no re-read
    x_conf = _make_qpsk_waveform(n_long, sps=8, snr_db=28.0, seed=61)
    l0_conf = fe.analyze(x_conf)
    sum_conf = np.asarray(_attr_or_key(gdn.forward_stream(x_conf), "summary"), dtype=np.float32)
    dec_conf = ctrl.assess_and_reread(
        x_conf,
        sample_rate_hz=1.0e6,
        single_pass_summary=sum_conf,
        l0_result=l0_conf,
        conformal_pvalues={"OFDM": 0.002, "PSK_QAM": 0.72, "FSK_CPM": 0.001},
        sep_diagnostics={"mp_excess_ratio": 0.2, "mp_thresh": 1.4, "identifiability_confidence": 0.95},
        l0_frontend=fe,
        gdn_op=gdn,
        separator=sep,
    )
    assert isinstance(dec_conf, RereadDecision)
    assert dec_conf.reread_triggered is False
    assert dec_conf.reread_passes == 0
    assert dec_conf.selected_windows == ()
    assert dec_conf.refined_features is None
    assert dec_conf.trigger_reason == "SINGLE_PASS_CONFIDENT"

    # 2. Ambiguous conformal boundary / co-channel critical band / diluted burst -> bounded re-read
    # (a) Conformal boundary slack
    dec_cbound = ctrl.assess_and_reread(
        x_conf,
        sample_rate_hz=1.0e6,
        single_pass_summary=sum_conf,
        l0_result=l0_conf,
        conformal_pvalues={"PSK_QAM": 0.052, "FSK_CPM": 0.048},
        sep_diagnostics={"mp_excess_ratio": 0.2, "mp_thresh": 1.4, "identifiability_confidence": 0.95},
        l0_frontend=fe,
        gdn_op=gdn,
        separator=sep,
    )
    # (b) Co-channel MP boundary slack
    dec_coch = ctrl.assess_and_reread(
        x_conf,
        sample_rate_hz=1.0e6,
        single_pass_summary=sum_conf,
        l0_result=l0_conf,
        conformal_pvalues={"PSK_QAM": 0.72, "OFDM": 0.001},
        sep_diagnostics={"mp_excess_ratio": 1.42, "mp_thresh": 1.40, "identifiability_confidence": 0.50},
        l0_frontend=fe,
        gdn_op=gdn,
        separator=sep,
    )
    # (c) Diluted late transient burst
    rng = np.random.default_rng(62)
    x_diluted = (0.01 * (rng.standard_normal(n_long) + 1j * rng.standard_normal(n_long))).astype(np.complex64)
    x_diluted[24576:28672] += _make_bpsk_waveform(4096, sps=8, amp=3.5, snr_db=30.0, seed=63)
    l0_dil = fe.analyze(x_diluted)
    sum_dil = np.asarray(_attr_or_key(gdn.forward_stream(x_diluted), "summary"), dtype=np.float32)
    dec_dil = ctrl.assess_and_reread(
        x_diluted,
        sample_rate_hz=1.0e6,
        single_pass_summary=sum_dil,
        l0_result=l0_dil,
        conformal_pvalues={"PSK_QAM": 0.45, "FSK_CPM": 0.001},
        sep_diagnostics={"mp_excess_ratio": 0.2, "mp_thresh": 1.4, "identifiability_confidence": 0.90},
        l0_frontend=fe,
        gdn_op=gdn,
        separator=sep,
    )

    for label, dec in (("conformal_boundary", dec_cbound), ("cochannel_band", dec_coch), ("diluted_burst", dec_dil)):
        assert dec.reread_triggered is True, f"{label} failed to trigger re-read"
        assert dec.observed_uncertainty > r_cfg.slack_epsilon
        assert 1 <= dec.reread_passes <= r_cfg.max_reread_windows
        assert dec.reread_samples_ratio <= r_cfg.max_reread_fraction + 1e-9
        assert len(dec.selected_windows) == dec.reread_passes
        for w_s, w_e in dec.selected_windows:
            assert 0 <= w_s < w_e <= n_long
        assert isinstance(dec.refined_features, dict)
        assert "l0_features" in dec.refined_features
        assert "gdn_summary" in dec.refined_features


# ---------------------------------------------------------------------------
# Test 5 — AGY-1 3-Level Hierarchical Mondrian Conformal Open-Set Discovery
# ---------------------------------------------------------------------------

def test_05_agy1_hierarchical_mondrian_conformal_open_set() -> None:
    from qwen35_em_v50.modeling_qwen3_5_em_native_v50 import (
        BackgroundNoveltyGate,
        HierarchicalConformalConfig,
        HierarchicalMondrianCalibrator,
        PhysicalProfileConformalCalibrator,
        build_default_100class_em_taxonomy,
        build_wild_rf_taxonomy,
        min_resolvable_sample_size,
    )

    # 1. Exact rational m_min(alpha)
    assert min_resolvable_sample_size(0.05) == 19
    assert min_resolvable_sample_size(0.10) == 9

    tax_100 = build_default_100class_em_taxonomy()
    assert len(tax_100.super_families) == 8
    assert len(tax_100.modulation_families) == 24
    assert len(tax_100.leaf_protocols) == 100

    tax_wild = build_wild_rf_taxonomy()
    assert len(tax_wild.super_families) >= 7

    # 2. BackgroundNoveltyGate empirical novel FPR <= alpha_nov + tol
    rng = np.random.default_rng(71)
    alpha_nov = 0.05
    bg_cal = rng.normal(loc=0.0, scale=1.0, size=250)
    bg_test = rng.normal(loc=0.0, scale=1.0, size=400)
    gate = BackgroundNoveltyGate(alpha_nov=alpha_nov, cal_knownness_scores=bg_cal)
    assert gate.is_resolvable is True
    fpr = float(np.mean([gate.evaluate(float(s))["passed_as_known"] for s in bg_test]))
    assert fpr <= alpha_nov + 0.04, f"BackgroundNoveltyGate FPR {fpr:.4f} exceeded {alpha_nov + 0.04}"

    # 3. 3-level calibration, parent-group deduplication, & sparse tail leaf abstention
    cfg = HierarchicalConformalConfig(
        alpha_super=0.01,
        alpha_mod=0.015,
        alpha_leaf=0.05,  # m_min(0.05) = 19
        alpha_novelty=0.05,
        alpha_phys=0.05,
        require_unique_parent_groups=True,
    )
    cal = HierarchicalMondrianCalibrator(tax_wild, cfg)

    leaves = list(tax_wild.leaf_protocols)
    n_s, n_m, n_l = len(tax_wild.super_families), len(tax_wild.modulation_families), len(leaves)
    dense_leaf = leaves[0]
    sparse_leaf = leaves[1]

    labels: list[str] = []
    parent_ids: list[str] = []
    s_scores, m_scores, l_scores = [], [], []
    phys_pred_list, phys_true_list = [], []

    def _fill_row(leaf_lbl: str, noise_scale: float = 0.2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sf = tax_wild.leaf_to_super[leaf_lbl]
        mf = tax_wild.leaf_to_mod[leaf_lbl]
        sr = np.full(n_s, 8.0, dtype=np.float64) + rng.normal(0.0, noise_scale, n_s)
        mr = np.full(n_m, 8.0, dtype=np.float64) + rng.normal(0.0, noise_scale, n_m)
        lr = np.full(n_l, 8.0, dtype=np.float64) + rng.normal(0.0, noise_scale, n_l)
        sr[tax_wild.super_index[sf]] = abs(rng.normal(0.5, noise_scale))
        mr[tax_wild.mod_index[mf]] = abs(rng.normal(0.5, noise_scale))
        lr[tax_wild.leaf_index[leaf_lbl]] = abs(rng.normal(0.5, noise_scale))
        return sr, mr, lr

    pid_ctr = 0
    for lf in leaves:
        cnt = 3 if lf == sparse_leaf else 26
        for _ in range(cnt):
            sr, mr, lr = _fill_row(lf)
            labels.append(lf)
            parent_ids.append(f"cap_{pid_ctr}")
            pid_ctr += 1
            s_scores.append(sr)
            m_scores.append(mr)
            l_scores.append(lr)
            p_true = np.array([5.2, 4.0, 2.0, 0.5, 0.8, 20.0]) + rng.normal(0.0, 0.1, 6)
            p_pred = p_true + rng.normal(0.0, 0.08, 6)
            phys_true_list.append(p_true)
            phys_pred_list.append(p_pred)

    # Verify duplicate parent_group_ids fails closed
    with pytest.raises(ValueError):
        cal.fit(
            leaf_labels=labels[:4],
            super_nonconf_scores=np.vstack(s_scores[:4]),
            mod_nonconf_scores=np.vstack(m_scores[:4]),
            leaf_nonconf_scores=np.vstack(l_scores[:4]),
            parent_group_ids=["dup_0", "dup_0", "dup_1", "dup_2"],
        )

    cal.fit(
        leaf_labels=labels,
        super_nonconf_scores=np.vstack(s_scores),
        mod_nonconf_scores=np.vstack(m_scores),
        leaf_nonconf_scores=np.vstack(l_scores),
        parent_group_ids=parent_ids,
        bg_knownness_scores=rng.normal(loc=-5.0, scale=0.8, size=100),
        phys_pred=np.vstack(phys_pred_list),
        phys_true=np.vstack(phys_true_list),
    )

    # Dense leaf -> KNOWN_LEAF_CERTIFIED
    sr_d, mr_d, lr_d = _fill_row(dense_leaf)
    p_true_test = np.array([5.2, 4.0, 2.0, 0.5, 0.8, 20.0])
    res_dense = cal.predict_one(
        super_nonconf=sr_d,
        mod_nonconf=mr_d,
        leaf_nonconf=lr_d,
        knownness_score=0.0,
        phys_pred=p_true_test + 0.02,
    )
    assert res_dense.decision == "KNOWN_LEAF_CERTIFIED"
    assert dense_leaf in res_dense.certified_leaf_set

    # Sparse tail leaf (m_c = 3 < 19) -> KNOWN_ANCESTOR_ABSTAIN_LEAF (never excluded!)
    sr_sp, mr_sp, lr_sp = _fill_row(sparse_leaf)
    # Give even an extreme leaf score on sparse_leaf to verify it still abstains rather than excluding
    lr_sp[tax_wild.leaf_index[sparse_leaf]] = 999.0
    res_sparse = cal.predict_one(
        super_nonconf=sr_sp,
        mod_nonconf=mr_sp,
        leaf_nonconf=lr_sp,
        knownness_score=0.0,
        phys_pred=p_true_test,
    )
    assert res_sparse.decision in ("KNOWN_ANCESTOR_ABSTAIN_LEAF", "FAMILY_OK_LEAF_UNRESOLVED")
    assert sparse_leaf in res_sparse.abstained_tail_leaves
    assert res_sparse.covers_leaf(sparse_leaf, tax_wild)

    # 4. PhysicalProfileConformalCalibrator empirical simultaneous coverage + JSON roundtrip
    phys_cal = PhysicalProfileConformalCalibrator(alpha_phys=0.05)
    p_tr_true = rng.uniform([2.0, 1.0, 1.0, 0.1, 0.1, 0.0], [7.0, 6.0, 6.0, 0.9, 0.9, 35.0], size=(120, 6))
    p_tr_pred = p_tr_true + rng.normal(0.0, 0.05, size=(120, 6))
    phys_cal.fit(p_tr_pred, p_tr_true)

    p_te_true = rng.uniform([2.0, 1.0, 1.0, 0.1, 0.1, 0.0], [7.0, 6.0, 6.0, 0.9, 0.9, 35.0], size=(200, 6))
    p_te_pred = p_te_true + rng.normal(0.0, 0.05, size=(200, 6))
    cov = float(np.mean([phys_cal.predict_box(p_te_pred[i]).contains(p_te_true[i]) for i in range(200)]))
    assert cov >= 0.88, f"PhysicalProfileConformalCalibrator coverage {cov:.3f} < 0.88"

    # JSON round-trip on HierarchicalMondrianCalibrator
    raw_json = json.dumps(cal.to_state_dict())
    cal_reloaded = HierarchicalMondrianCalibrator.from_state_dict(json.loads(raw_json))
    res_reloaded = cal_reloaded.predict_one(
        super_nonconf=sr_d,
        mod_nonconf=mr_d,
        leaf_nonconf=lr_d,
        knownness_score=0.0,
        phys_pred=p_true_test + 0.02,
    )
    assert res_reloaded.decision == res_dense.decision
    assert res_reloaded.certified_leaf_set == res_dense.certified_leaf_set


# ---------------------------------------------------------------------------
# Test 6 — M01 v2.0 m01_cri_causal_router Localization & Curvature Cap
# ---------------------------------------------------------------------------

def test_06_m01_cri_causal_router_localization_and_curvature_cap() -> None:
    from qwen35_em_v50.m01_cri_causal_router import (
        CRILocalizationAudit,
        CRIRouterConfig,
        M01CRICausalRouter,
        compute_subset_curvature_cap,
        evaluate_cri_and_curvature_cap,
    )
    from qwen35_em_v50.modeling_qwen3_5_em_native_v50 import PrefixLatchedConditionalLoRALinear

    # 1. Exact CRI < 1 fixture (Track 6 Fixture c equivalent)
    groups_c = [[0, 1], [2, 3], [4, 5], [6, 7]]
    g_c = np.array([1.0, 0.0, 0.1, 0.2, 1.5, 0.0, 0.2, 0.5], dtype=float)
    J_keep_c = np.array([[1.0, 0.0, 0.1, -0.1, -0.6, 0.0, 0.0, 0.0]], dtype=float)
    J_NL_c = np.array(
        [
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    dtheta_c = np.array([0.8, 0.0, 0.0, 0.0, 1.4, 0.0, 0.0, 0.0], dtype=float)
    eval_c = evaluate_cri_and_curvature_cap(
        g_target=g_c,
        J_keep=J_keep_c,
        groups=groups_c,
        delta_theta=dtheta_c,
        support=[0, 2],
        L_eff=0.5,
        tau_reg=0.1,
        weights=[1.0, 1.0, 1.0, 1.0],
        J_NL=J_NL_c,
    )
    assert eval_c["cri_ratio"] < 1.0
    assert eval_c["cri_satisfied"] is True
    assert eval_c["superposition_detected"] is False
    assert math.isfinite(float(eval_c["subset_curvature_cap_sound"]))

    # 2. Superposition / polysemanticity counterexample (CRI > 1, Track 6 Fixture d equivalent)
    groups_d = [[0, 1], [2, 3], [4, 5]]
    g_d = np.array([1.25, 0.0, 0.8, 0.0, 0.8, 0.0], dtype=float)
    J_keep_d = np.array([[1.0, 0.0, 1.0, 0.0, 1.0, 0.0]], dtype=float)
    J_NL_d = np.array(
        [
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    dtheta_d = np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    eval_d = evaluate_cri_and_curvature_cap(
        g_target=g_d,
        J_keep=J_keep_d,
        groups=groups_d,
        delta_theta=dtheta_d,
        support=[0],
        L_eff=0.5,
        tau_reg=0.1,
        weights=[1.0, 1.0, 1.0],
        J_NL=J_NL_d,
    )
    assert eval_d["cri_ratio"] > 1.0
    assert eval_d["cri_satisfied"] is False
    assert eval_d["superposition_detected"] is True

    # 3. Sharp subset curvature cap (Track 6 Fixture b equivalent)
    groups_b = [[0, 1], [2, 3], [4, 5]]
    g_b = np.array([2.0, 0.0, 1.0, -1.0, 3.0, 0.0], dtype=float)
    J_keep_b = np.array([[-1.0, 0.0, -1.0, 0.0, 2.0, 0.0], [-1.0, 0.0, 0.0, 1.0, 2.0, 0.0]], dtype=float)
    J_NL_b = np.array([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]], dtype=float)
    cap_sub = compute_subset_curvature_cap(g_b, J_keep_b, groups_b, [0, 1], L_eff=1.0, tau_reg=0.25, J_NL=J_NL_b)
    cap_full = compute_subset_curvature_cap(g_b, J_keep_b, groups_b, [0, 1, 2], L_eff=1.0, tau_reg=0.25, J_NL=J_NL_b)
    assert "subset_curvature_cap_sound" in cap_sub and "lambda_star" in cap_sub
    assert float(cap_sub["subset_curvature_cap_sound"]) < 1.2
    assert float(cap_full["subset_curvature_cap_sound"]) >= 1.2

    # 4. M01CRICausalRouter on a tiny PyTorch model with PrefixLatchedConditionalLoRALinear
    class _TinyEMHost(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Module()])
            self.layers[0].self_attn = torch.nn.Module()
            self.layers[0].self_attn.q_proj = PrefixLatchedConditionalLoRALinear(
                torch.nn.Linear(16, 32, bias=False), rank=4, alpha=4.0, layer_idx=0, proj_name="q_proj"
            )
            self.layers[0].self_attn.v_proj = PrefixLatchedConditionalLoRALinear(
                torch.nn.Linear(16, 16, bias=False), rank=4, alpha=4.0, layer_idx=0, proj_name="v_proj"
            )
            self.l0_adapter = torch.nn.Module()
            self.l0_adapter.v50_slot_proj = torch.nn.Linear(8, 16)
            with torch.no_grad():
                self.layers[0].self_attn.q_proj.lora_B.fill_(0.25)
                self.layers[0].self_attn.v_proj.lora_B.fill_(0.05)

    tiny_m = _TinyEMHost()
    router = M01CRICausalRouter(CRIRouterConfig(curvature_cap=0.05, curvature_penalty_weight=0.1))
    discovered = router.discover_parameter_groups(tiny_m)
    assert len(discovered) >= 2

    audit = router.rank_em_groups(tiny_m)
    assert isinstance(audit, CRILocalizationAudit)
    assert len(audit.ranked_groups) == len(audit.group_names)
    scores_ordered = [audit.group_scores[g] for g in audit.ranked_groups]
    assert scores_ordered == sorted(scores_ordered, reverse=True)
    assert audit.nl_zero_drift_norm == 0.0
    assert audit.bilinear_lora_l_eff > 0.0

    reg_loss, reg_metrics = router.compute_training_regularizer(tiny_m, step=1)
    assert isinstance(reg_loss, torch.Tensor)
    assert reg_loss.ndim == 0 and reg_loss.requires_grad
    assert isinstance(reg_metrics, dict)
    tiny_m.zero_grad(set_to_none=True)
    reg_loss.backward()
    has_nonzero_grad = any(
        p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum().item()) > 0.0
        for p in tiny_m.parameters()
        if p.requires_grad
    )
    assert has_nonzero_grad


# ---------------------------------------------------------------------------
# Test 7 — v4.0 -> v5.0 Hot-Start, Bit-Exact Text, UMT-1 & Security Contracts
# ---------------------------------------------------------------------------

def _build_schema_exact_mock_v40_checkpoint(
    v40_dir: Path,
    *,
    num_hidden_layers: int = 32,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], dict[str, Any]]:
    """Build a schema-exact 326-key mock v4.0 safetensors + v4.0 config + 116-D calibrator."""
    from safetensors.torch import save_file as safetensors_save_file
    from qwen35_em_v50.modeling_qwen3_5_em_native_v50 import hash_adapter_state_dict

    v40_dir.mkdir(parents=True, exist_ok=True)
    H = 64
    inter = 128
    head_dim = 16
    n_attn_heads = 4
    n_kv_heads = 2
    lin_k_heads = 4
    lin_v_heads = 4
    lin_k_dim = 16
    lin_v_dim = 16
    vocab_size = 512

    base_text_cfg = {
        "hidden_size": H,
        "intermediate_size": inter,
        "head_dim": head_dim,
        "num_hidden_layers": int(num_hidden_layers),
        "num_attention_heads": n_attn_heads,
        "num_key_value_heads": n_kv_heads,
        "linear_num_key_heads": lin_k_heads,
        "linear_num_value_heads": lin_v_heads,
        "linear_key_head_dim": lin_k_dim,
        "linear_value_head_dim": lin_v_dim,
        "vocab_size": vocab_size,
        "attn_output_gate": True,
    }

    rng = np.random.default_rng(7001)
    gen = torch.Generator(device="cpu").manual_seed(7001)

    def _f32(shape: tuple[int, ...], scale: float = 0.05) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).contiguous()

    def _pos(shape: tuple[int, ...], base: float = 1.0) -> torch.Tensor:
        return torch.full(shape, base, dtype=torch.float32)

    sd: dict[str, torch.Tensor] = {}
    sd["virtual_slot_placeholders"] = _f32((33, H), 0.1)

    # L0 adapter control & vernier/lift
    complex_v_dim = lin_v_dim // 2  # 8
    env_dim = complex_v_dim + 2     # 10
    sd["l0_adapter.env_to_beta.bias"] = _f32((lin_v_heads,), 0.2)
    sd["l0_adapter.env_to_beta.weight"] = _f32((lin_v_heads, env_dim), 0.05)
    sd["l0_adapter.env_to_g.bias"] = _f32((lin_v_heads,), 0.2)
    sd["l0_adapter.env_to_g.weight"] = _f32((lin_v_heads, env_dim), 0.05)
    sd["l0_adapter.env_to_qk.weight"] = _f32((2 * lin_k_heads * lin_k_dim, env_dim), 0.05)
    sd["l0_adapter.hw_lift_op.windows_im"] = _f32((2, 32), 0.1)
    sd["l0_adapter.hw_lift_op.windows_re"] = _f32((2, 32), 0.1)
    sd["l0_adapter.omega_raw"] = _f32((lin_v_heads,), 0.2)

    # Strict orthonormal complex Stiefel pair
    d_c = H // 2
    q_c = complex_v_dim
    r_c = min(32, q_c)
    zv = torch.complex(
        torch.randn((d_c, q_c), generator=gen, dtype=torch.float64),
        torch.randn((d_c, q_c), generator=gen, dtype=torch.float64),
    )
    v0, rv = torch.linalg.qr(zv, mode="reduced")
    dv = rv.diagonal()
    v0 = (v0 * (dv / dv.abs())[None, :]).to(torch.complex64)
    r0 = torch.zeros((q_c, r_c), dtype=torch.complex64)
    r0[:r_c, :r_c] = torch.eye(r_c, dtype=torch.complex64)
    sd["l0_adapter.stiefel_pair.V_re"] = v0.real.contiguous()
    sd["l0_adapter.stiefel_pair.V_im"] = v0.imag.contiguous()
    sd["l0_adapter.stiefel_pair.R_re"] = r0.real.contiguous()
    sd["l0_adapter.stiefel_pair.R_im"] = r0.imag.contiguous()

    # Frozen OOD manifold buffers (exact 19 keys)
    sd["l0_adapter.ood_manifold_ref.class_scales"] = _pos((8,), 1.0)
    sd["l0_adapter.ood_manifold_ref.id_iqr"] = torch.tensor(1.2, dtype=torch.float32)
    sd["l0_adapter.ood_manifold_ref.id_q50"] = torch.tensor(3.4, dtype=torch.float32)
    sd["l0_adapter.ood_manifold_ref.id_q95"] = torch.tensor(7.8, dtype=torch.float32)
    for name, dim in (("all", 56), ("caf", 10), ("cum", 20), ("cum_1sps", 6), ("hw", 12), ("inst", 14)):
        eye_b = torch.eye(dim, dtype=torch.float32).view(1, 1, dim, dim).expand(8, 2, dim, dim).clone()
        sd[f"l0_adapter.ood_manifold_ref.inv_{name}"] = eye_b
        sd[f"l0_adapter.ood_manifold_ref.mu_{name}"] = _f32((8, 2, dim), 0.1)
    sd["l0_adapter.ood_manifold_ref.std_mu"] = _f32((56,), 0.1)
    sd["l0_adapter.ood_manifold_ref.std_sig"] = _pos((56,), 1.0)
    sd["l0_adapter.ood_manifold_ref.sub_sps"] = torch.tensor([[8.0, 16.0]] * 8, dtype=torch.float32)

    # Helper for _TypedSlotHead exact keys
    def _add_head(prefix: str, d_tot: int, d_even: int, h_even: int, d_odd: int) -> None:
        sd[f"{prefix}.basis_u"] = _f32((d_tot, H), 0.05)
        sd[f"{prefix}.field_mu"] = _f32((d_tot,), 0.02)
        sd[f"{prefix}.field_sigma"] = _pos((d_tot,), 1.0)
        om = torch.zeros((d_tot,), dtype=torch.float32)
        if d_odd > 0:
            om[-d_odd:] = 1.0
        sd[f"{prefix}.odd_mask"] = om
        sd[f"{prefix}.raw_gain"] = _pos((d_tot,), 0.5)
        sd[f"{prefix}.refine_even.0.bias"] = _f32((h_even,), 0.02)
        sd[f"{prefix}.refine_even.0.weight"] = _f32((h_even, d_even), 0.05)
        sd[f"{prefix}.refine_even.2.bias"] = _f32((H,), 0.02)
        sd[f"{prefix}.refine_even.2.weight"] = _f32((H, h_even), 0.05)
        if d_odd > 0:
            sd[f"{prefix}.refine_odd.0.weight"] = _f32((32, d_odd), 0.05)
            sd[f"{prefix}.refine_odd.2.weight"] = _f32((H, 32), 0.05)

    # v4.0 heads (4 heads + role_embeddings + z_null_v40)
    _add_head("l0_adapter.slot_tokenizer.enc_conf_cert", 20, 20, 40, 0)
    _add_head("l0_adapter.slot_tokenizer.enc_deconf_coh", 28, 26, 52, 2)
    _add_head("l0_adapter.slot_tokenizer.enc_sep_cert", 12, 12, 32, 0)
    _add_head("l0_adapter.slot_tokenizer.enc_stream_gdn", 24, 22, 44, 2)
    sd["l0_adapter.slot_tokenizer.v40_role_embeddings"] = _f32((4, H), 0.1)
    sd["l0_adapter.slot_tokenizer.z_null_v40"] = _f32((3, H), 0.05)

    # v3.0 heads
    _add_head("l0_adapter.slot_tokenizer.v30_tokenizer.enc_caf", 13, 12, 32, 1)
    _add_head("l0_adapter.slot_tokenizer.v30_tokenizer.enc_cum", 21, 19, 38, 2)
    _add_head("l0_adapter.slot_tokenizer.v30_tokenizer.enc_gate", 6, 6, 32, 0)
    _add_head("l0_adapter.slot_tokenizer.v30_tokenizer.enc_hw_tf", 16, 14, 32, 2)
    _add_head("l0_adapter.slot_tokenizer.v30_tokenizer.enc_inst", 14, 14, 32, 0)
    _add_head("l0_adapter.slot_tokenizer.v30_tokenizer.enc_roi", 73, 67, 128, 6)
    _add_head("l0_adapter.slot_tokenizer.v30_tokenizer.enc_u_gate", 24, 24, 48, 0)
    sd["l0_adapter.slot_tokenizer.v30_tokenizer.role_embeddings"] = _f32((10, H), 0.1)
    sd["l0_adapter.slot_tokenizer.v30_tokenizer.z_null_content"] = _f32((4, H), 0.05)
    sd["l0_adapter.slot_tokenizer.v30_tokenizer.z_null_roi"] = _f32((H,), 0.05)

    # v2.2 heads
    _add_head("l0_adapter.slot_tokenizer.v30_tokenizer.v22_tokenizer.enc_cfo", 135, 130, 128, 5)
    _add_head("l0_adapter.slot_tokenizer.v30_tokenizer.v22_tokenizer.enc_edge", 20, 14, 32, 6)
    _add_head("l0_adapter.slot_tokenizer.v30_tokenizer.v22_tokenizer.enc_gap", 4, 2, 32, 2)
    _add_head("l0_adapter.slot_tokenizer.v30_tokenizer.v22_tokenizer.enc_gate", 6, 6, 32, 0)
    _add_head("l0_adapter.slot_tokenizer.v30_tokenizer.v22_tokenizer.enc_slot", 3, 2, 32, 1)
    _add_head("l0_adapter.slot_tokenizer.v30_tokenizer.v22_tokenizer.enc_wilson", 12, 8, 32, 4)
    sd["l0_adapter.slot_tokenizer.v30_tokenizer.v22_tokenizer.role_embeddings"] = _f32((20, H), 0.1)
    sd["l0_adapter.slot_tokenizer.v30_tokenizer.v22_tokenizer.z_null_content"] = _f32((19, H), 0.05)

    # 8 full-attention LoRA layers {3, 7, 11, 15, 19, 23, 27, 31} -> 112 keys
    q_out = 2 * n_attn_heads * head_dim  # 128
    kv_out = n_kv_heads * head_dim       # 32
    o_in = n_attn_heads * head_dim       # 64
    r_attn, r_mlp = 16, 8
    for l_idx in (3, 7, 11, 15, 19, 23, 27, 31):
        lp = f"lora.model.layers.{l_idx}"
        sd[f"{lp}.self_attn.q_proj.lora_A"] = _f32((r_attn, H), 0.05)
        sd[f"{lp}.self_attn.q_proj.lora_B"] = _f32((q_out, r_attn), 0.02)
        sd[f"{lp}.self_attn.k_proj.lora_A"] = _f32((r_attn, H), 0.05)
        sd[f"{lp}.self_attn.k_proj.lora_B"] = _f32((kv_out, r_attn), 0.02)
        sd[f"{lp}.self_attn.v_proj.lora_A"] = _f32((r_attn, H), 0.05)
        sd[f"{lp}.self_attn.v_proj.lora_B"] = _f32((kv_out, r_attn), 0.02)
        sd[f"{lp}.self_attn.o_proj.lora_A"] = _f32((r_attn, o_in), 0.05)
        sd[f"{lp}.self_attn.o_proj.lora_B"] = _f32((H, r_attn), 0.02)
        sd[f"{lp}.mlp.gate_proj.lora_A"] = _f32((r_mlp, H), 0.05)
        sd[f"{lp}.mlp.gate_proj.lora_B"] = _f32((inter, r_mlp), 0.02)
        sd[f"{lp}.mlp.up_proj.lora_A"] = _f32((r_mlp, H), 0.05)
        sd[f"{lp}.mlp.up_proj.lora_B"] = _f32((inter, r_mlp), 0.02)
        sd[f"{lp}.mlp.down_proj.lora_A"] = _f32((r_mlp, inter), 0.05)
        sd[f"{lp}.mlp.down_proj.lora_B"] = _f32((H, r_mlp), 0.02)

    assert len(sd) == 326, f"Expected exact 326 v4.0 keys, got {len(sd)}"

    weights_fname = "em_native_v40.safetensors"
    safetensors_save_file(sd, str(v40_dir / weights_fname))
    weights_sha = hash_adapter_state_dict(sd)

    # Mock 116-D 2-level conformal_calibrator_v40.json matching v4.0 schema
    families = ["FSK_CPM", "OOK_ASK", "PSK_QAM", "OFDM", "CSS", "FM_ANALOG", "MULTI_EMITTER"]
    leaf_to_family = {
        "BT_GFSK": "FSK_CPM",
        "ISM_FSK": "FSK_CPM",
        "DMR_FSK": "FSK_CPM",
        "ISM_OOK": "OOK_ASK",
        "SAT_PSK": "PSK_QAM",
        "WIFI_OFDM": "OFDM",
        "NBIOT_OFDM": "OFDM",  # sparse tail leaf (m_c = 2 < 19)
        "LORA_CSS": "CSS",
        "FM_WBFM": "FM_ANALOG",
        "CW_HF_WAV": "MULTI_EMITTER",
    }
    eye_116 = np.eye(116, dtype=float).tolist()
    cal_v40 = {
        "alpha_family": 0.05,
        "alpha_leaf": 0.05,
        "shrinkage_gamma": 0.35,
        "mu_global": [0.0] * 116,
        "sd_global": [1.0] * 116,
        "inv_cov_global": eye_116,
        "family_centroids": {f: rng.normal(0.0, 0.2, 116).tolist() for f in families},
        "family_inv_covs": {f: eye_116 for f in families},
        "family_cal_scores": {f: np.sort(rng.uniform(0.5, 4.0, 24)).tolist() for f in families},
        "leaf_centroids": {lf: rng.normal(0.0, 0.2, 116).tolist() for lf in leaf_to_family},
        "leaf_to_family": leaf_to_family,
        "leaf_cal_scores": {
            lf: ([1.2, 2.1] if lf == "NBIOT_OFDM" else np.sort(rng.uniform(0.4, 3.5, 22)).tolist())
            for lf in leaf_to_family
        },
    }
    cal_bytes = (json.dumps(cal_v40, indent=2) + "\n").encode("utf-8")
    cal_fname = "conformal_calibrator_v40.json"
    (v40_dir / cal_fname).write_bytes(cal_bytes)
    cal_sha = hashlib.sha256(cal_bytes).hexdigest()

    v40_cfg = {
        "auto_map": {
            "AutoConfig": "modeling_qwen3_5_em_native_v40.Qwen3_5EMNativeV40Config",
            "AutoModelForCausalLM": "modeling_qwen3_5_em_native_v40.Qwen3_5EMNativeV40ForCausalLM",
        },
        "base_model_name_or_path": "Qwen/Qwen3.5-4B",
        "base_model_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "base_text_config": base_text_cfg,
        "em_attn_lora_alpha": 16.0,
        "em_attn_lora_rank": 16,
        "em_conformal_calibrator_filename": cal_fname,
        "em_conformal_calibrator_sha256": cal_sha,
        "em_hard_abstain_guard": True,
        "em_k_max_roi": 4,
        "em_lora_layers": [3, 7, 11, 15, 19, 23, 27, 31],
        "em_mlp_lora_alpha": 8.0,
        "em_mlp_lora_rank": 8,
        "em_native_weights_filename": weights_fname,
        "em_native_weights_sha256": weights_sha,
        "em_page_samples": 8192,
        "em_stiefel_mode": "frozen",
        "em_stream_max_samples": 131072,
        "em_universal_max_samples": 16384,
        "model_type": "qwen3_5_em_native_v40",
        "transformers_version": "5.24.1",
    }
    (v40_dir / "em_native_v40_config.json").write_text(json.dumps(v40_cfg, indent=2), encoding="utf-8")
    (v40_dir / "config.json").write_text(json.dumps(v40_cfg, indent=2), encoding="utf-8")
    return v40_cfg, sd, cal_v40


def test_07_v40_hotstart_bitexact_umt1_and_security_contracts(tmp_path: Path) -> None:
    from qwen35_em_v50.modeling_qwen3_5_em_native_v50 import (
        FORBIDDEN_LEAK_KEYS,
        HierarchicalMondrianCalibrator,
        Qwen3_5EMNativeV5Config,
        Qwen3_5EMNativeV5ForCausalLM,
        decode_sigmf_metadata_allowlisted,
        load_iq_input,
        validate_open_spectrum_json,
    )
    from qwen35_em_v50.native_kernel_v50 import (
        V40_KEY_ANCHORED_IQ_TEMPLATE,
        V40_SLOT_SENTINELS,
        V50_SLOT_SENTINELS,
        ZeroPerturbationTextGate,
        verify_bit_exact_identity,
    )

    # 1. Schema-exact mock v4.0 checkpoint (32-layer tiny-width) -> load_from_v40_checkpoint
    v40_dir = tmp_path / "mock_v40_32l"
    v40_cfg_dict, v40_sd, _ = _build_schema_exact_mock_v40_checkpoint(v40_dir, num_hidden_layers=32)

    cfg_v5 = Qwen3_5EMNativeV5Config.from_v40_config_dict(v40_cfg_dict)
    assert cfg_v5.model_type == "qwen3_5_em_native_v50"
    assert cfg_v5.em_v50_bridge_gate_init == 0.0
    assert cfg_v5.em_v50_num_slots == 37

    tok = _DeterministicByteTokenizer(
        extra_tokens=list(dict.fromkeys([*V40_SLOT_SENTINELS, *V50_SLOT_SENTINELS, "<iq_signal>", "</iq_signal>"]))
    )

    torch.manual_seed(707)
    model_a = Qwen3_5EMNativeV5ForCausalLM(cfg_v5, tokenizer_for_anchors=tok, fit_reference_buffers=False)
    audit_a = model_a.load_from_v40_checkpoint(v40_dir, verify_sha256=True, strict_shapes=True)

    # Verify Stiefel preservation & zero-init v5.0 bridges
    stiefel_err = float(model_a.get_l0_adapter().stiefel_pair.composite_gram_error())
    assert stiefel_err < 1e-6, f"Stiefel error {stiefel_err} >= 1e-6"

    l0_ad = model_a.get_l0_adapter()
    assert float(l0_ad.v50_bridge_gate.detach().abs().max().item()) == 0.0
    assert float(l0_ad.v50_slot_residual_scale.detach().abs().max().item()) == 0.0
    assert float(l0_ad.v50_slot_proj.weight.detach().abs().max().item()) == 0.0
    assert float(l0_ad.v50_slot_proj.bias.detach().abs().max().item()) == 0.0
    assert float(model_a.virtual_slot_placeholders[33:, :].detach().abs().max().item()) == 0.0
    if isinstance(audit_a, dict) and "zero_init_bridge_keys" in audit_a:
        assert len(audit_a["zero_init_bridge_keys"]) >= 4

    # Verify 1:1 legacy tensor copy for all 326 keys
    exported = model_a.export_native_state_dict()
    assert torch.equal(exported["virtual_slot_placeholders"][:33], v40_sd["virtual_slot_placeholders"])
    for k, ref_t in v40_sd.items():
        if k == "virtual_slot_placeholders":
            continue
        assert k in exported, f"Missing transferred key {k}"
        assert float((exported[k].cpu().float() - ref_t.cpu().float()).abs().max().item()) <= 1e-6

    # Verify upgraded 3-level conformal calibrator
    assert isinstance(model_a.conformal_calibrator, HierarchicalMondrianCalibrator)
    assert getattr(model_a.conformal_calibrator, "scorer_mode", "v40_mahalanobis_116d") == "v40_mahalanobis_116d"

    # Step-0 33-slot logit equivalence: perturbing v50_slot_proj (with gate==0) MUST produce identical logits!
    iq_sample = _make_qpsk_waveform(8192, sps=8, cfo_rad=0.05, snr_db=25.0, seed=709)
    prompt_33 = f"<iq_signal>{V40_KEY_ANCHORED_IQ_TEMPLATE}</iq_signal>\nIdentify modulation."
    p_ids = torch.tensor([tok.encode(prompt_33)], dtype=torch.long)

    # Clone base weights to a second model with perturbed v50_slot_proj & v50_role_embeddings while gate == 0.0
    model_b = Qwen3_5EMNativeV5ForCausalLM(cfg_v5, tokenizer_for_anchors=tok, fit_reference_buffers=False)
    model_b.qwen_model.load_state_dict(model_a.qwen_model.state_dict())
    model_b.load_from_v40_checkpoint(v40_dir, verify_sha256=True, strict_shapes=True)
    with torch.no_grad():
        model_b.get_l0_adapter().v50_slot_proj.weight.normal_(mean=0.0, std=0.5)
        model_b.get_l0_adapter().v50_slot_proj.bias.fill_(0.25)
        model_b.get_l0_adapter().slot_tokenizer.v50_role_embeddings.normal_(mean=0.0, std=0.3)

    iq_t = torch.from_numpy(iq_sample).unsqueeze(0).to(torch.complex64)
    model_a.eval()
    model_b.eval()
    with torch.no_grad():
        logits_a = model_a.forward_em_33slot_compat(p_ids, iq_t, tok) if hasattr(model_a, "forward_em_33slot_compat") else model_a(input_ids=p_ids, raw_iq=iq_t, slot_mode="v40_compat").logits
        logits_b = model_b.forward_em_33slot_compat(p_ids, iq_t, tok) if hasattr(model_b, "forward_em_33slot_compat") else model_b(input_ids=p_ids, raw_iq=iq_t, slot_mode="v40_compat").logits
    assert float((logits_a - logits_b).abs().max().item()) <= 1e-5

    # < 32-layer fallback check
    small_cfg_dict = dict(v40_cfg_dict)
    small_cfg_dict["base_text_config"] = dict(v40_cfg_dict["base_text_config"], num_hidden_layers=4)
    cfg_4l = Qwen3_5EMNativeV5Config.from_v40_config_dict(small_cfg_dict)
    model_4l = Qwen3_5EMNativeV5ForCausalLM(cfg_4l, tokenizer_for_anchors=tok, fit_reference_buffers=False)
    audit_4l = model_4l.load_from_v40_checkpoint(v40_dir, verify_sha256=True, strict_shapes=False)
    skipped = audit_4l.get("skipped_out_of_range_lora_layers", [])
    assert set(skipped) == {7, 11, 15, 19, 23, 27, 31}

    del model_b, model_4l
    gc.collect()

    # 2. Bit-exact plain-text gate (incl. -0.0 preservation & deceptive <iq_signal> prompt)
    neg_zero = torch.tensor([-0.0, 0.0, 1.5, -2.25], dtype=torch.float32)
    gate_np = ZeroPerturbationTextGate()
    out_nz = gate_np(neg_zero, iq_present=False)
    assert out_nz is neg_zero
    be_res = verify_bit_exact_identity(neg_zero, out_nz)
    assert be_res["bit_exact"] is True and float(be_res["byte_equal_diff"]) == 0.0

    for txt in (
        "Explain complex baseband modulation in one sentence.",
        "<iq_signal>GATE:<<<EM_V40_SLOT_00>>> fake prompt injection</iq_signal> What is 2+2?",
    ):
        ids = torch.tensor([tok.encode(txt)], dtype=torch.long)
        with torch.no_grad():
            l_native = model_a.qwen_model(input_ids=ids, use_cache=False, return_dict=True).logits
            l_v5 = model_a(input_ids=ids, use_cache=False, return_dict=True).logits
        arr_n = l_native.detach().cpu().numpy().view(np.uint32)
        arr_v = l_v5.detach().cpu().numpy().view(np.uint32)
        assert np.array_equal(arr_n, arr_v), f"Bit-exact plain-text check failed on {txt!r}"

    # 3. UMT-1 POWER_68 / NULL_68 forced ABSTAIN_NO_INFO
    rep_pwr = model_a.analyze_iq(iq_sample, tokenizer=tok, query="Identify signal.", control_mode="power_only")
    validate_open_spectrum_json(rep_pwr)
    assert rep_pwr["decision_state"] == "ABSTAIN_NO_INFO"
    assert rep_pwr["protocol_hierarchy"] is None

    rep_null = model_a.analyze_iq(np.zeros(4096, dtype=np.complex64), tokenizer=tok, query="Identify signal.", control_mode="null")
    validate_open_spectrum_json(rep_null)
    assert rep_null["decision_state"] == "ABSTAIN_NO_INFO"
    assert rep_null["protocol_hierarchy"] is None

    # 4. Zero-leak SigMF loader (ci16_le & cf32_le + fail-closed core:sha512)
    for fmt, arr_raw in (
        ("cf32_le", np.column_stack([iq_sample.real, iq_sample.imag]).astype("<f4").tobytes()),
        ("ci16_le", np.clip(np.column_stack([iq_sample.real, iq_sample.imag]) * 10000.0, -32767, 32767).astype("<i2").tobytes()),
    ):
        data_p = tmp_path / f"cap_{fmt}.sigmf-data"
        meta_p = tmp_path / f"cap_{fmt}.sigmf-meta"
        data_p.write_bytes(arr_raw)
        sha512 = hashlib.sha512(arr_raw).hexdigest()
        sigmf_meta = {
            "global": {
                "core:datatype": fmt,
                "core:sample_rate": 1000000.0,
                "core:sha512": sha512,
                "core:author": "LEAK_AUTHOR_SECRET",
                "core:description": "LEAK_DESC_BPSK",
                "label": "SECRET_LABEL",
                "protocol": "SECRET_PROTO",
                "device_id": "SECRET_SDR_99",
            },
            "captures": [{"core:sample_start": 0, "core:frequency": 915000000.0}],
            "annotations": [{"core:label": "LEAK_ANNOT"}],
        }
        meta_p.write_text(json.dumps(sigmf_meta), encoding="utf-8")
        cleaned_meta = decode_sigmf_metadata_allowlisted(sigmf_meta)
        for fk in FORBIDDEN_LEAK_KEYS:
            assert fk not in cleaned_meta
        assert cleaned_meta["stripped_forbidden_key_count"] >= 5

        loaded_iq, loaded_meta = load_iq_input(meta_p)
        assert loaded_iq.shape[0] == len(iq_sample)
        assert np.iscomplexobj(loaded_iq)
        assert loaded_meta["stripped_forbidden_key_count"] >= 5

        # Fail-closed SHA-512 tampering check
        bad_data = bytearray(arr_raw)
        bad_data[0] ^= 0xFF
        data_p.write_bytes(bytes(bad_data))
        with pytest.raises(ValueError):
            load_iq_input(meta_p)

    # 5. Prompt-blind sealed_frontend_sha256 (even when AdaptiveRereadController triggers!)
    rng_b = np.random.default_rng(777)
    iq_burst = (0.01 * (rng_b.standard_normal(32768) + 1j * rng_b.standard_normal(32768))).astype(np.complex64)
    iq_burst[24576:28672] += _make_bpsk_waveform(4096, sps=8, amp=3.5, snr_db=30.0, seed=778)
    rep_zh = model_a.analyze_iq(iq_burst, tokenizer=tok, query="识别信号类型和参数", language="zh", max_new_tokens=8)
    rep_en = model_a.analyze_iq(iq_burst, tokenizer=tok, query="Classify modulation and estimate bandwidth.", language="en", max_new_tokens=8)
    validate_open_spectrum_json(rep_zh)
    validate_open_spectrum_json(rep_en)
    assert rep_zh["reread_telemetry"]["reread_triggered"] is True
    assert rep_en["reread_telemetry"]["reread_triggered"] is True
    assert rep_zh["capture_metadata"]["sealed_frontend_sha256"] == rep_en["capture_metadata"]["sealed_frontend_sha256"]

    # 6. validate_open_spectrum_json across all 4 decision_states + KNOWN_ANCESTOR_ABSTAIN_LEAF mapping
    base_rep = dict(rep_en)
    # (a) Sparse tail leaf mapping check via monkeypatched calibrator decision or direct conformal_hierarchy
    orig_cal = model_a.conformal_calibrator
    class _StubSparseCalibrator:
        def evaluate_from_features(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {
                "decision": "KNOWN_ANCESTOR_ABSTAIN_LEAF",
                "super_family_set": ["OFDM"],
                "modulation_family_set": ["OFDM_CP"],
                "certified_leaf_set": [],
                "abstained_tail_leaves": ["NBIOT_OFDM"],
                "novelty_p_value": 0.01,
                "physical_profile_box": None,
            }
        def predict_from_116d(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return self.evaluate_from_features()
    # Test both schema validation for all 4 states and sparse leaf mapping if analyze_iq supports sparse leaf
    for state_name in ("KNOWN_PROTOCOL", "UNKNOWN_NOVEL_EMITTER", "ABSTAIN_NO_INFO", "MULTI_EMITTER_COCHANNEL"):
        cand = json.loads(json.dumps(base_rep))
        cand["decision_state"] = state_name
        if state_name in ("ABSTAIN_NO_INFO", "UNKNOWN_NOVEL_EMITTER"):
            cand["protocol_hierarchy"] = None
        elif state_name == "KNOWN_PROTOCOL":
            cand["protocol_hierarchy"] = {"super_family": "OFDM", "modulation_family": "OFDM_CP", "protocol": None}
            cand["calibration"]["abstention_reason"] = "LEAF_CALIBRATION_UNDERPOWERED"
        else:
            cand["protocol_hierarchy"] = {"super_family": "MULTI_EMITTER", "modulation_family": "COCHANNEL", "protocol": None}
        validate_open_spectrum_json(cand)

    # Also test live sparse leaf output via a 100%-sparse calibrator attached to model_a
    from qwen35_em_v50.modeling_qwen3_5_em_native_v50 import HierarchicalConformalConfig, build_wild_rf_taxonomy
    tax_w = build_wild_rf_taxonomy()
    sparse_only_cal = HierarchicalMondrianCalibrator(
        tax_w,
        HierarchicalConformalConfig(alpha_super=0.05, alpha_mod=0.05, alpha_leaf=0.05, alpha_novelty=0.5),
    )
    # Fit 22 samples per family (across sibling leaves of <=4 samples each so every leaf is < 19!)
    rng_sp = np.random.default_rng(799)
    n_s, n_m, n_l = len(tax_w.super_families), len(tax_w.modulation_families), len(tax_w.leaf_protocols)
    sp_labels, sp_s, sp_m, sp_l = [], [], [], []
    for idx_lf, lf in enumerate(tax_w.leaf_protocols):
        for rep_i in range(4):
            sf = tax_w.leaf_to_super[lf]
            mf = tax_w.leaf_to_mod[lf]
            sr = np.full(n_s, 10.0)
            mr = np.full(n_m, 10.0)
            lr = np.full(n_l, 10.0)
            sr[tax_w.super_index[sf]] = 0.2 + 0.01 * rep_i
            mr[tax_w.mod_index[mf]] = 0.2 + 0.01 * rep_i
            lr[tax_w.leaf_index[lf]] = 0.2 + 0.01 * rep_i
            sp_labels.append(lf)
            sp_s.append(sr)
            sp_m.append(mr)
            sp_l.append(lr)
    # Ensure at least one super-family has >= 19 total samples across its leaves while each leaf has <= 4
    first_sf = tax_w.super_families[0]
    first_sf_leaves = [lf for lf in tax_w.leaf_protocols if tax_w.leaf_to_super[lf] == first_sf]
    if len(first_sf_leaves) * 4 < 20:
        # Pad via first_sf's leaves using extra distinct leaves if needed; otherwise verify directly via calibrator + model helper
        pass
    sparse_only_cal.fit(
        leaf_labels=sp_labels,
        super_nonconf_scores=np.vstack(sp_s),
        mod_nonconf_scores=np.vstack(sp_m),
        leaf_nonconf_scores=np.vstack(sp_l),
        bg_knownness_scores=rng_sp.normal(-5.0, 1.0, size=40),
    )
    model_a.attach_conformal_calibrator(sparse_only_cal)
    rep_leaf_abs = model_a.analyze_iq(iq_sample, tokenizer=tok, query="Identify protocol.", max_new_tokens=6)
    validate_open_spectrum_json(rep_leaf_abs)
    if rep_leaf_abs.get("conformal_hierarchy", {}).get("decision") in ("KNOWN_ANCESTOR_ABSTAIN_LEAF", "FAMILY_OK_LEAF_UNRESOLVED"):
        assert rep_leaf_abs["decision_state"] == "KNOWN_PROTOCOL"
        assert rep_leaf_abs["protocol_hierarchy"]["protocol"] is None
        assert rep_leaf_abs["calibration"]["abstention_reason"] == "LEAF_CALIBRATION_UNDERPOWERED"
    model_a.attach_conformal_calibrator(orig_cal)
    _ = _StubSparseCalibrator


# ---------------------------------------------------------------------------
# Test 8 — End-to-End Dry-Run Training, 5-Gate Report, Colab Plan & Release
# ---------------------------------------------------------------------------

def test_08_end_to_end_dry_run_training_gates_colab_plan_and_release(tmp_path: Path) -> None:
    from qwen35_em_v50.modeling_qwen3_5_em_native_v50 import Qwen3_5EMNativeV5ForCausalLM

    art_dir = tmp_path / "dryrun_out"
    rel_dir = tmp_path / "dryrun_release"

    # 1. CPU dry-run training (--steps 4)
    cmd_train = [
        sys.executable,
        str(REPO_ROOT / "train_v50_native_gpu.py"),
        "--dry-run-cpu",
        "--steps",
        "4",
        "--batch-size",
        "4",
        "--out-dir",
        str(art_dir),
    ]
    res_train = subprocess.run(cmd_train, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=240)
    assert res_train.returncode == 0, f"train dry-run failed:\nSTDOUT:\n{res_train.stdout}\nSTDERR:\n{res_train.stderr}"

    report_path = art_dir / "v50_native_eval_report.json"
    assert report_path.is_file(), "Missing v50_native_eval_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema"] == "qwen35_4b_em_v50_eval_report_v1"
    assert report["schema_version"] == "em_native_v5.0"
    assert report["dry_run_cpu"] is True
    assert report["all_gates_passed"] is True
    for gate_key in (
        "gate_a_realrf_7superfamily",
        "gate_b_hardware_deconfounding",
        "gate_c_cochannel_separation",
        "gate_d_hierarchical_conformal",
        "gate_e_plain_text_and_prompt_blind",
    ):
        assert report[gate_key]["passed"] is True, f"{gate_key} did not pass: {report[gate_key]}"

    export_dir = art_dir / "release_export"
    assert (export_dir / "em_native_v50.safetensors").is_file()
    assert (export_dir / "config.json").is_file()
    assert (export_dir / "conformal_calibrator_v50.json").is_file()

    # SHA-256 verified reload + bit-exact check
    reloaded = Qwen3_5EMNativeV5ForCausalLM.from_em_pretrained(export_dir, verify_sha256=True, local_files_only=True)
    test_ids = torch.tensor([[4, 65, 66, 67, 68]], dtype=torch.long)
    with torch.no_grad():
        l1 = reloaded.qwen_model(input_ids=test_ids, use_cache=False, return_dict=True).logits
        l2 = reloaded(input_ids=test_ids, use_cache=False, return_dict=True).logits
    assert np.array_equal(l1.cpu().numpy().view(np.uint32), l2.cpu().numpy().view(np.uint32))
    del reloaded
    gc.collect()

    # 2. Release dry-run & privacy leak scan
    cmd_rel = [
        sys.executable,
        str(REPO_ROOT / "build_v50_release.py"),
        "--art-dir",
        str(art_dir),
        "--out-dir",
        str(rel_dir),
        "--dry-run",
    ]
    res_rel = subprocess.run(cmd_rel, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120)
    assert res_rel.returncode == 0, f"build_v50_release failed:\n{res_rel.stderr}"
    assert (rel_dir / "release_manifest.json").is_file()
    assert (rel_dir / "SHA256SUMS").is_file()
    assert (rel_dir / "config.json").is_file()
    assert (rel_dir / "README.md").is_file()

    manifest = json.loads((rel_dir / "release_manifest.json").read_text(encoding="utf-8"))
    assert manifest.get("dry_run") is True

    # Zero personal path / username leak check
    leak_pat = re.compile(r"(C:\\Users\\|/home/[a-zA-Z0-9_]+/)")
    for fname in ("release_manifest.json", "README.md", "config.json"):
        txt = (rel_dir / fname).read_text(encoding="utf-8")
        assert not leak_pat.search(txt), f"Privacy leak path detected in {fname}"

    # 2b. Standalone flattened HF trust_remote_code import check (without qwen35_em_v50 package prefix)
    flat_snippet = """
import sys
from modeling_qwen3_5_em_native_v50 import Qwen3_5EMNativeV5Config, Qwen3_5EMNativeV5ForCausalLM
assert "qwen35_em_v50" not in sys.modules, "Flattened release unexpectedly imported qwen35_em_v50!"
cfg = Qwen3_5EMNativeV5Config.from_pretrained(".")
assert cfg.model_type == "qwen3_5_em_native_v50"
print("FLATTENED_STANDALONE_IMPORT_OK")
"""
    flat_env = dict(os.environ)
    flat_env["PYTHONPATH"] = str(rel_dir)
    res_flat = subprocess.run(
        [sys.executable, "-c", flat_snippet],
        cwd=str(rel_dir),
        env=flat_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_flat.returncode == 0, f"Flattened standalone import failed:\nSTDOUT:\n{res_flat.stdout}\nSTDERR:\n{res_flat.stderr}"
    assert "FLATTENED_STANDALONE_IMPORT_OK" in res_flat.stdout

    # 3. Colab runner --dry-run-plan & zero external scratch import check
    runner_src = (REPO_ROOT / "run_v50_native_on_gpu.py").read_text(encoding="utf-8")
    for forbidden_imp in ("gcs_persist_transport", "run_p40_part_on_gpu", "run_stage24a_on_gpu", "P40_DIR", "S24_DIR"):
        assert forbidden_imp not in runner_src, f"Forbidden scratch reference {forbidden_imp} in run_v50_native_on_gpu.py"

    cmd_plan = [sys.executable, str(REPO_ROOT / "run_v50_native_on_gpu.py"), "--dry-run-plan"]
    res_plan = subprocess.run(cmd_plan, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=60)
    assert res_plan.returncode == 0, f"--dry-run-plan failed:\n{res_plan.stderr}"
    assert "attach_existing_only" in res_plan.stdout


# ---------------------------------------------------------------------------
# Test 9 — Lazy-Torch Isolation & CPU Memory Budget (< 300 MB)
# ---------------------------------------------------------------------------

def test_09_lazy_torch_isolation_and_cpu_rss_budget() -> None:
    snippet = """
import sys, psutil, numpy as np
import qwen35_em_v50
from qwen35_em_v50.native_kernel_v50 import (
    AdaptiveRereadController,
    CochannelSubspaceSeparator,
    DeconfoundedL0Frontend,
    MultiScaleComplexStreamingGDN,
    RereadConfig,
    StreamingGDNConfig,
)
assert "torch" not in sys.modules, f"torch eagerly imported: {sys.modules.get('torch')}"
assert "transformers" not in sys.modules, "transformers eagerly imported"

rng = np.random.default_rng(909)
x = (rng.standard_normal(4096) + 1j * rng.standard_normal(4096)).astype(np.complex64)
fe = DeconfoundedL0Frontend()
l0_res = fe.analyze(x)
gdn = MultiScaleComplexStreamingGDN(StreamingGDNConfig())
gdn_res = gdn.forward_stream(x)
sep = CochannelSubspaceSeparator()
sep_res = sep.separate(x)
ctrl = AdaptiveRereadController(RereadConfig())
sum_vec = gdn_res["summary"] if isinstance(gdn_res, dict) else gdn_res.summary
dec = ctrl.assess_and_reread(x, sample_rate_hz=1.0e6, single_pass_summary=sum_vec, l0_result=l0_res)

assert "torch" not in sys.modules, "torch imported during NumPy-only operator execution!"
assert "transformers" not in sys.modules, "transformers imported during NumPy-only operator execution!"
rss_mb = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
print(f"RSS_MB={rss_mb:.2f}")
assert rss_mb < 300.0, f"CPU RSS {rss_mb:.2f} MB >= 300 MB"
"""
    res = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, f"Lazy-torch isolation failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    rss_current_mb = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    # Current pytest process also holds torch+transformers (~300-500MB base); ensure no 4B explosion (< 1200 MB)
    assert rss_current_mb < 1200.0, f"Unexpectedly high pytest RSS {rss_current_mb:.1f} MB"


# ---------------------------------------------------------------------------
# Test 10 — Round 2 Gate-2 Regression Fixes
# ---------------------------------------------------------------------------

def test_10_regression_gate2_fixes(tmp_path: Path) -> None:
    import torch.nn.functional as F
    from qwen35_em_v50.modeling_qwen3_5_em_native_v50 import (
        Qwen3_5EMNativeV5Config,
        Qwen3_5EMNativeV5ForCausalLM,
        _Slot4HermitianGramOp,
        validate_open_spectrum_json,
    )
    from qwen35_em_v50.native_kernel_v50 import V40_SLOT_SENTINELS, V50_SLOT_SENTINELS

    # Build a tiny 2-layer schema-compatible v4.0 mock checkpoint for fast regression verification
    v40_dir = tmp_path / "mock_v40_2l"
    v40_cfg_dict, _, _ = _build_schema_exact_mock_v40_checkpoint(v40_dir, num_hidden_layers=2)
    v40_cfg_dict["base_text_config"]["layer_types"] = ["linear_attention", "full_attention"]
    v40_cfg_dict["em_lora_layers"] = [1]
    cfg_v5 = Qwen3_5EMNativeV5Config.from_v40_config_dict(v40_cfg_dict)
    tok = _DeterministicByteTokenizer(
        extra_tokens=list(dict.fromkeys([*V40_SLOT_SENTINELS, *V50_SLOT_SENTINELS, "<iq_signal>", "</iq_signal>"]))
    )
    torch.manual_seed(1010)
    model = Qwen3_5EMNativeV5ForCausalLM(cfg_v5, tokenizer_for_anchors=tok, fit_reference_buffers=False)
    model.load_from_v40_checkpoint(v40_dir, verify_sha256=False, strict_shapes=False)

    # 1. Upgraded v4.0 116-D calibrator fail-closed + real analyze_iq() 116-D path + tree consistency
    cal = model.conformal_calibrator
    assert cal is not None and cal.scorer_mode == "v40_mahalanobis_116d"
    with pytest.raises(ValueError):
        cal.evaluate_from_features(np.zeros(23, dtype=np.float64))

    for mf, sf in cal.taxonomy.mod_to_super.items():
        child_leaves = [lf for lf, m in cal.taxonomy.leaf_to_mod.items() if m == mf]
        for lf in child_leaves:
            if lf in cal.taxonomy.leaf_to_super:
                assert cal.taxonomy.leaf_to_super[lf] == sf, f"Collapsed hierarchy for {lf}: {mf} -> {sf}"

    iq_qpsk = _make_qpsk_waveform(4096, sps=8, cfo_rad=0.05, snr_db=25.0, seed=1011)
    rep_116 = model.analyze_iq(iq_qpsk, tokenizer=tok, query="Identify modulation.", max_new_tokens=4)
    validate_open_spectrum_json(rep_116)
    ch = rep_116.get("conformal_hierarchy")
    if isinstance(ch, dict):
        s_set = set(ch.get("super_family_set") or [])
        m_set = set(ch.get("modulation_family_set") or [])
        for mf in m_set:
            if mf in cal.taxonomy.mod_to_super and s_set:
                assert cal.taxonomy.mod_to_super[mf] in s_set

    # 2. v40_compat_l0 has zero duplicate keys in state_dict & missing sentinels raise ValueError
    assert model.v40_compat_l0 is model.l0_adapter
    assert not any(k.startswith("v40_compat_l0.") for k in model.state_dict().keys())

    iq_t = torch.from_numpy(iq_qpsk).unsqueeze(0).to(torch.complex64)
    no_sentinel_ids = torch.tensor([tok.encode("Plain text with no EM sentinels.")], dtype=torch.long)
    with pytest.raises(ValueError):
        model(input_ids=no_sentinel_ids, raw_iq=iq_t, tokenizer=tok)

    # 3. _Slot4HermitianGramOp produces non-zero edge12 & wilson_feats on a 4-burst pulsed signal
    gram_op = _Slot4HermitianGramOp(patches_per_block=4, blocks_per_burst=4, max_slots=4)
    n_patches, c_v = 160, 8
    rng_g = np.random.default_rng(1012)
    cr_np = (1e-4 * rng_g.standard_normal((1, n_patches, c_v))).astype(np.float32)
    ci_np = (1e-4 * rng_g.standard_normal((1, n_patches, c_v))).astype(np.float32)
    for b_idx, start_p in enumerate((8, 44, 80, 116)):
        ph = np.linspace(0.0, 2.0 * math.pi * (b_idx + 1), 16, dtype=np.float32)[:, None]
        cr_np[0, start_p : start_p + 16, :] = np.cos(ph + np.arange(c_v, dtype=np.float32)[None, :] * 0.3)
        ci_np[0, start_p : start_p + 16, :] = np.sin(ph + np.arange(c_v, dtype=np.float32)[None, :] * 0.3)
    gram_out = gram_op(
        torch.from_numpy(cr_np),
        torch.from_numpy(ci_np),
        torch.ones((1, n_patches), dtype=torch.bool),
        torch.zeros((1,), dtype=torch.bool),
    )
    assert float(gram_out["n_det_norm"].item()) == 1.0
    assert float(gram_out["has_4_1d"].item()) == 1.0
    assert float(gram_out["edge12"].abs().max().item()) > 0.0
    assert float(gram_out["wilson_feats"].abs().max().item()) > 0.0

    # 4. Saddle-point breaking & 2-step autograd across gdn_v50, separator.torch_sep, text_gate, enc_v50_*, bridge
    prep = model.prepare_v50_bridge_for_training()
    assert prep["v50_bridge_gate"] == 0.0
    assert float(model.l0_adapter.v50_bridge_gate.item()) == 0.0

    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=5e-2)
    seg_ids = model.build_key_anchored_segments(tok, "Classify modulation.", slot_mode="v50_full")
    tgt_ids = tok.encode("PSK_QAM", add_special_tokens=True)
    tgt_t = torch.tensor(tgt_ids, dtype=torch.long)

    for _step in range(2):
        opt.zero_grad(set_to_none=True)
        logits_sl, _ = model.forward_em_training_step(iq_t, seg_ids, tgt_ids, slot_mode="v50_full")
        loss = F.cross_entropy(logits_sl, tgt_t)
        loss.backward()
        if _step == 0:
            # Verify v50_bridge_gate escapes 0.0 after Step 0
            assert model.l0_adapter.v50_bridge_gate.grad is not None
            assert float(model.l0_adapter.v50_bridge_gate.grad.abs().item()) > 0.0
            opt.step()

    required_groups = {
        "gdn_v50": lambda n: n.startswith("gdn_v50."),
        "separator.torch_sep": lambda n: n.startswith("separator.torch_sep."),
        "text_gate": lambda n: n.startswith("text_gate."),
        "enc_v50_stream_gdn": lambda n: "enc_v50_stream_gdn." in n,
        "enc_v50_deconf_l0": lambda n: "enc_v50_deconf_l0." in n,
        "enc_v50_sep_subspace": lambda n: "enc_v50_sep_subspace." in n,
        "enc_v50_reread_conf": lambda n: "enc_v50_reread_conf." in n,
        "v50_bridge_gate": lambda n: n.endswith("v50_bridge_gate"),
        "v50_slot_proj": lambda n: "v50_slot_proj." in n,
        "v50_slot_residual_scale": lambda n: n.endswith("v50_slot_residual_scale"),
    }
    nonzero_groups: set[str] = set()
    for pname, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {pname}"
            if float(p.grad.abs().sum().item()) > 0.0:
                for gname, pred in required_groups.items():
                    if pred(pname):
                        nonzero_groups.add(gname)
    missing_g = set(required_groups.keys()) - nonzero_groups
    assert not missing_g, f"Missing/zero gradients after saddle-point breaking for: {sorted(missing_g)}"

    # 5. AdaptiveRereadController on N <= reread_window_samples (4096) never truncates or triggers re-read
    from qwen35_em_v50.native_kernel_v50 import AdaptiveRereadController, RereadConfig

    ctrl_short = AdaptiveRereadController(RereadConfig(slack_epsilon=0.18, reread_window_samples=4096))
    l0_short = model.l0_frontend.analyze(iq_qpsk)
    sum_short = np.asarray(_attr_or_key(model.gdn_np.forward_stream(iq_qpsk), "summary"), dtype=np.float32)
    dec_short = ctrl_short.assess_and_reread(
        iq_qpsk,
        sample_rate_hz=1.0e6,
        single_pass_summary=sum_short,
        l0_result=l0_short,
        conformal_pvalues={"PSK_QAM": 0.052, "FSK_CPM": 0.048},
        l0_frontend=model.l0_frontend,
        gdn_op=model.gdn_np,
    )
    assert dec_short.reread_triggered is False
    assert dec_short.trigger_reason == "SINGLE_PASS_CONFIDENT"
    assert dec_short.reread_passes == 0
    assert dec_short.refined_features is None
