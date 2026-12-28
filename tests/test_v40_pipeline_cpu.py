"""End-to-End CPU Pipeline Verification Suite for `Qwen3.5-4B-EM v4.0 GA`.

Black-box verification of M2 & `SPEC.md` contracts on CPU before any GPU allocation:
  1. `build_v40_conformal_feature_vector()` `[B, 116]` & exact `cum_feats * quant_w_cum4` gating
     match between `native_kernel_v40.py` and `train_v40_native_gpu.py`.
  2. `classify_v40_prompt_mode()` priority (`v40_overlap` > `v30` > `v22` > `generic`) and
     `analyze_iq()` `v40_overlap` guard exemption (non-null probes do not short-circuit via `univ_hard`).
  3. `HierarchicalMondrianConformalCalibrator.fit_capture_level(cal_fraction=0.0)` fold-excluded
     LOO `(mu_loo_g, sd_loo_g)` vs full-`N_cap` inference stats & exact Mondrian leaf status rules.
  4. `dataset_builder_v40_native.py`: stratified 32-sample schedule (`8 v2.2 + 14 v3.0 + 10 v4.0`),
     zero Gate-2 / unseen OOD leakage, zero ASCII tables, and deterministic Suites C1–C4.
  5. `train_v40_native_gpu.py` & `modeling_qwen3_5_em_native_v40.py`: 1:1 warm-start + SHA-256 check,
     pre-step-1 `wild_train_pool` conformal pre-fit, 1-batch forward/backward grads/freeze & token
     loss weighting, fail-closed `from_em_pretrained(verify_sha256=True)` on weights & conformal
     JSON, and bit-exact `0.0` pure-text bypass.
  6. `build_v40_release.py`: 18-module flattened release layout check in isolated subprocess
     (without `qwen35_em` parent package on `sys.path`) + privacy/artifact hygiene scan.
  7. `wild_disjoint_bundle_v40.npz` invariant check (cleanly skipped if M1 export not yet present).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from build_v40_release import FLAT_MODULES, export_v40_release  # noqa: E402
from qwen35_em.dataset_builder_v40_native import (  # noqa: E402
    build_v40_c1_to_c4_eval_suites,
    build_v40_consolidation_dataset,
    build_v40_native_dataset,
)
from qwen35_em.hardware_deconfounder_v40 import HardwareDeconfoundedSpectralCoherenceOp  # noqa: E402
from qwen35_em.hierarchical_conformal_v40 import (  # noqa: E402
    CANONICAL_SUPERFAMILIES,
    HierarchicalMondrianConformalCalibrator,
    min_samples_for_exclusion,
)
from qwen35_em.overlap_separator_v40 import OverlapTwoSourceSeparatorV40  # noqa: E402
from qwen35_em.modeling_qwen3_5_em_native_v30 import (  # noqa: E402
    Qwen3_5EMNativeV30Config,
    Qwen3_5EMNativeV30ForCausalLM,
)
from qwen35_em.modeling_qwen3_5_em_native_v40 import (  # noqa: E402
    Qwen3_5EMNativeV40Config,
    Qwen3_5EMNativeV40ForCausalLM,
    classify_v40_prompt_mode,
    load_v30_warm_start_into_v40,
)
from qwen35_em.native_kernel_v40 import (  # noqa: E402
    UnifiedL0V40SlotAdapter,
    V40_KEY_ANCHORED_IQ_TEMPLATE,
    build_v40_conformal_feature_vector,
)
from qwen35_em.streaming_complex_gdn_v40 import (  # noqa: E402
    MultiScaleStreamingComplexGDN,
    STREAM_V4_FEATURE_NAMES,
    STREAM_V4_ODD_MASK,
)
from qwen35_em.train_v40_native_gpu import (  # noqa: E402
    _train_sample_backward_v40,
    build_v40_balanced_stream,
    extract_116d_features_with_adapter,
    fit_v40_conformal_calibrator_from_wild_pool,
)
from qwen35_em.universal_em_invariants import D_CAF, D_CUM, D_HW  # noqa: E402
from qwen35_em.universal_slot_bank import V30_NUM_SLOTS  # noqa: E402
from qwen35_em.wild_rf_benchmark import UNSEEN_OOD_PROTOCOLS, _generate_base_waveform  # noqa: E402
from qwen35_em.wild_rf_datasets import (  # noqa: E402
    WILD_UNSEEN_OOD_PROTOCOLS,
    load_wild_iq_file,
    load_wild_split_bundle_npz,
)


class _ByteTinyTokenizer:
    """Minimal byte-level tokenizer supporting Qwen chat templates and `|` / `{` boundaries."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = int(vocab_size)
        self.eos_token_id = 1

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        chunks = [f"<|{m['role']}|>\n{m['content']}<|im_end|>\n" for m in messages]
        if add_generation_prompt:
            chunks.append("<|assistant|>\n")
        return "".join(chunks)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        raw = text.encode("utf-8")
        return [4 + (b % (self.vocab_size - 4)) for b in raw]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(65 + (i % 26)) for i in ids if (not skip_special_tokens or i >= 4))

    def convert_tokens_to_ids(self, tok: str) -> int:
        return 2 if tok == "<|im_end|>" else -1


def _tiny_qwen_cfg_dict() -> dict:
    return dict(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=128,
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


def _make_tiny_host(
    *,
    seed: int = 41001,
    calibrator: HierarchicalMondrianConformalCalibrator | None = None,
):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    torch.manual_seed(seed)
    tok = _ByteTinyTokenizer(vocab_size=256)
    cfg_dict = _tiny_qwen_cfg_dict()
    base_clean = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**cfg_dict)).eval()
    v40_cfg = Qwen3_5EMNativeV40Config(
        base_text_config=cfg_dict,
        em_lora_layers=(3,),
        em_attn_lora_rank=4,
        em_mlp_lora_rank=4,
        em_stream_max_samples=65536,
    )
    model = Qwen3_5EMNativeV40ForCausalLM(
        v40_cfg,
        base_model=copy.deepcopy(base_clean),
        tokenizer_for_anchors=tok,
        fit_reference_buffers=False,
    )
    if calibrator is not None:
        model.attach_conformal_calibrator(calibrator)
    return model, base_clean, tok, cfg_dict, v40_cfg


def _make_synthetic_calibrator(seed: int = 41002) -> HierarchicalMondrianConformalCalibrator:
    rng = np.random.default_rng(seed)
    X_rows, cids, fams, lvs = [], [], [], []
    spec = [
        ("FSK_CPM", "ISM_FSK", 22, 0.0),
        ("OOK_ASK", "ISM_OOK", 22, 3.0),
        ("OFDM", "WIFI_OFDM", 22, -3.0),
        ("CSS", "LORA_CSS", 22, 5.5),
    ]
    for fam, leaf, n_caps, offset in spec:
        for i in range(n_caps):
            X_rows.append(rng.normal(loc=offset, scale=0.30, size=(116,)))
            cids.append(f"{leaf}_cap_{i:02d}")
            fams.append(fam)
            lvs.append(leaf)
    cal = HierarchicalMondrianConformalCalibrator(alpha_family=0.05, alpha_leaf=0.05, shrinkage_gamma=0.35)
    cal.fit_capture_level(np.asarray(X_rows, dtype=np.float64), cids, fams, lvs, cal_fraction=0.0)
    return cal


def _make_mock_wild_pool(seed: int = 41003) -> list[dict]:
    rng = np.random.default_rng(seed)
    pool = []
    specs = [
        ("cap_wifi_0", "WIFI_OFDM", "OFDM", "OFDM"),
        ("cap_wifi_1", "WIFI_OFDM", "OFDM", "OFDM"),
        ("cap_lora_0", "LORA_CSS", "CSS", "LORA_CSS"),
        ("cap_fsk_0", "ISM_FSK", "FSK", "GFSK"),
        ("cap_ook_0", "ISM_OOK", "OOK", "OOK_ADSB"),
        ("cap_psk_0", "SAT_PSK", "PSK", "QPSK"),
    ]
    for cid, proto, fam, gen_proto in specs:
        for wi in range(2):
            iq = _generate_base_waveform(gen_proto, 16384, rng)[:16384].astype(np.complex64)
            pool.append(
                {
                    "capture_id": cid,
                    "protocol": proto,
                    "modulation_family": fam,
                    "window_idx": wi,
                    "iq": iq,
                    "sample_rate_hz": 1_000_000.0,
                    "hardware": "mock_sdr",
                }
            )
    return pool


def test_116d_conformal_vector_cum_gated_alignment() -> None:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    tiny_cfg = Qwen3_5TextConfig(**_tiny_qwen_cfg_dict())
    gdn0 = Qwen3_5ForCausalLM(tiny_cfg).model.layers[0].linear_attn
    ad = UnifiedL0V40SlotAdapter(gdn0, stiefel_mode="frozen", fit_reference_buffers=False, seed=24201).eval()

    rng = np.random.default_rng(41101)
    n = 16384
    iq_f32 = _generate_base_waveform("OFDM", n, rng)[:n].astype(np.complex64)
    # Quantize OFDM to 8-bit .cu8-like steps so w_cum4 drops cleanly below FP32
    z_q = iq_f32.astype(np.complex128)
    z_q = z_q - np.mean(z_q)
    q_max = max(float(np.max(np.abs(z_q.real))), float(np.max(np.abs(z_q.imag))), 1e-12)
    zn = 0.92 * z_q / q_max
    re_q = np.round((np.clip(zn.real, -1.0, 1.0) + 1.0) * 127.5) / 127.5 - 1.0
    im_q = np.round((np.clip(zn.imag, -1.0, 1.0) + 1.0) * 127.5) / 127.5 - 1.0
    iq_cu8 = (re_q + 1j * im_q).astype(np.complex64)

    iq_batch = torch.stack([torch.from_numpy(iq_f32), torch.from_numpy(iq_cu8)], dim=0)
    with torch.no_grad():
        slots_out = ad.extract_33_slots_from_raw_iq(iq_batch)
        vec_kernel = build_v40_conformal_feature_vector(
            hw_tf_feats=slots_out["hw_tf_feats"],
            caf_feats=slots_out["caf_feats"],
            cum_feats=slots_out["cum_feats"],
            inst_feats=slots_out["inst_feats"],
            stream_gdn_feats=slots_out["stream_gdn_feats"],
            deconf_coh_feats=slots_out["deconf_coh_feats"],
            quant_w_cum4=slots_out["quant_w_cum4"],
        )
    vec_train = extract_116d_features_with_adapter(ad, [iq_f32, iq_cu8], batch_size=2)

    assert vec_kernel.shape == (2, 116)
    assert vec_train.shape == (2, 116)
    assert np.allclose(vec_train, vec_kernel.numpy().astype(np.float64), atol=1e-6)

    # Verify cum_feats slice [D_HW + D_CAF : D_HW + D_CAF + D_CUM] is strictly gated by quant_w_cum4
    c_start = D_HW + D_CAF
    c_end = c_start + D_CUM
    expected_cum_gated = slots_out["cum_feats"] * slots_out["quant_w_cum4"].unsqueeze(-1)
    assert torch.allclose(vec_kernel[:, c_start:c_end], expected_cum_gated, atol=1e-6)
    assert float(slots_out["quant_w_cum4"][0]) > 0.90
    assert float(slots_out["quant_w_cum4"][1]) < 0.25
    assert float((vec_kernel[1, c_start:c_end] - slots_out["cum_feats"][1]).abs().max()) > 1e-2


def test_prompt_mode_routing_and_v40_overlap_guard_exemption() -> None:
    # 1. Exact priority: v40_overlap > v30 > v22 > generic
    assert classify_v40_prompt_mode("Bindings: A0=S0\nTask: SIGN A0>A1") == "v22"
    assert classify_v40_prompt_mode("Return JSON with keys: info_gate, mode, cfo_sign, cfo_quad_band, gap_verdict, abstain.") == "v22"
    assert classify_v40_prompt_mode("请判断频偏方向与静音跨空隙。") == "v22"
    assert classify_v40_prompt_mode("Compute CFO sign and GAP phase.") == "v22"
    assert classify_v40_prompt_mode("Task: SIGN A0>A1 using SEP_CERT") == "v40_overlap"
    assert classify_v40_prompt_mode("Diagnose SEP_CERT overlap_status with CFO and BAND notes.") == "v40_overlap"
    assert classify_v40_prompt_mode("Report STREAM_GDN duty_band BAND and late_burst GAP with CFO summary.") == "v30"
    assert classify_v40_prompt_mode("Classify protocol with BAND and CFO context.") == "v30"

    assert classify_v40_prompt_mode("Diagnose two_source overlap_status using SEP_CERT.") == "v40_overlap"
    assert classify_v40_prompt_mode("Format: SEP_STATUS=<RESOLVED_2SRC|OVERLAP_UNIDENTIFIABLE|SINGLE_OR_MISMATCH>|IDENTIFIABLE=<true|false>") == "v40_overlap"

    assert classify_v40_prompt_mode("Report duty_band and late_burst from STREAM_GDN.") == "v30"
    assert classify_v40_prompt_mode("Report quant_c4_ok and wl_verdict from DECONF_COH.") == "v30"
    assert classify_v40_prompt_mode("Report conf_status, best_family, best_leaf from CONF_CERT.") == "v30"
    assert classify_v40_prompt_mode("Identify the RF protocol.") == "v30"
    assert classify_v40_prompt_mode("Summarize the waveform.") == "generic"

    # 2. analyze_iq() v40_overlap guard exemption: non-null Gaussian/collision must NOT short-circuit via univ_hard
    model, _, tok, _, _ = _make_tiny_host(seed=41102)
    model.eval()
    rng = np.random.default_rng(41103)
    N = 8192
    t_ax = np.arange(N, dtype=np.float64) - 0.5 * (N - 1)
    k_tap = np.arange(-31, 32, dtype=np.float64)
    lp = np.sinc(0.05 * k_tap) * np.hanning(63)
    lp /= np.linalg.norm(lp)
    g1 = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / math.sqrt(2.0)
    g2 = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / math.sqrt(2.0)
    mix_col_g = (
        np.convolve(g1, lp, mode="same") * np.exp(1j * 2.0 * math.pi * 0.05 * t_ax)
        + 0.9 * np.convolve(g2, lp, mode="same") * np.exp(1j * 2.0 * math.pi * 0.075 * t_ax)
    ).astype(np.complex64)
    mix_white_g = ((rng.standard_normal(N) + 1j * rng.standard_normal(N)) * math.sqrt(0.5)).astype(np.complex64)

    q_c3 = "Diagnose two_source overlap_status and identifiability from raw IQ using SEP_CERT."
    res_white_c3 = model.analyze_iq(tok, mix_white_g, q_c3, max_new_tokens=4)
    assert res_white_c3["prompt_mode"] == "v40_overlap"
    assert res_white_c3["telemetry"]["hard_abstain_universal"] is True
    assert res_white_c3["hard_guarded"] is False

    res_col_c3 = model.analyze_iq(tok, mix_col_g, q_c3, max_new_tokens=4)
    assert res_col_c3["prompt_mode"] == "v40_overlap"
    assert res_col_c3["hard_guarded"] is False
    assert res_col_c3["telemetry"]["v40_sep"]["sep_status"] == "OVERLAP_UNIDENTIFIABLE"

    # Same white Gaussian under v30 prompt MUST still trigger univ_hard abstain guard
    res_white_v30 = model.analyze_iq(tok, mix_white_g, "Classify the RF protocol in JSON.", max_new_tokens=4)
    assert res_white_v30["prompt_mode"] == "v30"
    assert res_white_v30["hard_guarded"] is True
    assert json.loads(res_white_v30["answer"])["abstain"] is True

    # True zero-energy ABSTAIN_NULL still guards v40_overlap cleanly
    zero_iq = np.zeros((N,), dtype=np.complex64)
    res_null_line = model.analyze_iq(tok, zero_iq, q_c3, max_new_tokens=4)
    assert res_null_line["hard_guarded"] is True and res_null_line["abstained"] is True
    assert res_null_line["answer"] == "SEP_STATUS=SINGLE_OR_MISMATCH|IDENTIFIABLE=false"
    res_null_json = model.analyze_iq(tok, zero_iq, q_c3 + " Return JSON.", max_new_tokens=4)
    assert res_null_json["hard_guarded"] is True and json.loads(res_null_json["answer"])["abstain"] is True


def test_conformal_fold_excluded_loo_and_leaf_status_semantics() -> None:
    rng = np.random.default_rng(41201)
    X_rows, cids, fams, lvs = [], [], [], []
    # Multi-leaf family FSK_CPM: one calibrated leaf (m=20) and one sparse leaf (m=4)
    for i in range(20):
        base = rng.normal(loc=0.0, scale=0.25, size=(16,))
        if i == 0:
            # Strong capture-level shift to distinguish fold-excluded LOO (mu_loo_g, sd_loo_g) vs full-N_cap
            base = base + 8.0
        for _ in range(2):
            X_rows.append(base + 0.01 * rng.normal(size=(16,)))
            cids.append(f"fsk_a_{i:02d}")
            fams.append("FSK_CPM")
            lvs.append("ISM_FSK")
    for i in range(4):
        base = rng.normal(loc=0.4, scale=0.25, size=(16,))
        X_rows.append(base)
        cids.append(f"fsk_b_{i:02d}")
        fams.append("FSK_CPM")
        lvs.append("DMR_FSK")
    # Single-leaf calibrated super-family CSS (m=21 >= 19, well separated from FSK_CPM)
    for i in range(21):
        base = rng.normal(loc=20.0, scale=0.25, size=(16,))
        X_rows.append(base)
        cids.append(f"css_{i:02d}")
        fams.append("CSS")
        lvs.append("LORA_CSS")

    X_arr = np.asarray(X_rows, dtype=np.float64)
    cal = HierarchicalMondrianConformalCalibrator(alpha_family=0.05, alpha_leaf=0.05, shrinkage_gamma=0.35)
    info = cal.fit_capture_level(X_arr, cids, fams, lvs, cal_fraction=0.0)
    assert info["mode"] == "capture_loo"
    assert info["num_captures"] == 45

    X_cap, _, fams_u, _ = cal.aggregate_capture_features(X_arr, cids, fams, lvs)
    # 1. Full-N_cap inference stats retained on cal.mu_global_, cal.sd_global_
    assert np.allclose(cal.mu_global_, np.mean(X_cap, axis=0), atol=1e-12)
    assert np.allclose(cal.sd_global_, np.maximum(np.std(X_cap, axis=0), 1e-4), atol=1e-12)

    # 2. Verify fold-excluded (mu_loo_g, sd_loo_g) exact match for CSS family LOO scores
    css_idxs = [idx for idx, f in enumerate(fams_u) if f == "CSS"]
    expected_css_loo = []
    naive_css_scores = []
    Z_full = np.clip((X_cap - cal.mu_global_) / cal.sd_global_, -25.0, 25.0)
    for i in css_idxs:
        others_g = [k for k in range(len(X_cap)) if k != i]
        X_pool_loo = X_cap[others_g]
        mu_loo_g = np.mean(X_pool_loo, axis=0)
        sd_loo_g = np.maximum(np.std(X_pool_loo, axis=0), 1e-4)
        Z_pool_loo = np.clip((X_pool_loo - mu_loo_g) / sd_loo_g, -25.0, 25.0)
        others_f = [j for j in css_idxs if j != i]
        Z_fam_loo = np.clip((X_cap[others_f] - mu_loo_g) / sd_loo_g, -25.0, 25.0)
        z_i_loo = np.clip((X_cap[i] - mu_loo_g) / sd_loo_g, -25.0, 25.0)
        inv_loo = cal._fit_shrinkage_prec(Z_fam_loo, Z_pool_loo)
        expected_css_loo.append(cal._mahal_sq(z_i_loo, np.mean(Z_fam_loo, axis=0), inv_loo))

        Z_fam_naive = Z_full[others_f]
        inv_naive = cal._fit_shrinkage_prec(Z_fam_naive, Z_full)
        naive_css_scores.append(cal._mahal_sq(Z_full[i], np.mean(Z_fam_naive, axis=0), inv_naive))

    assert np.allclose(cal.family_cal_scores_["CSS"], np.sort(np.asarray(expected_css_loo)), atol=1e-12)
    assert np.max(np.abs(cal.family_cal_scores_["CSS"] - np.sort(np.asarray(naive_css_scores)))) > 1e-6

    # Also check FSK_CPM (contains outlier capture i=0) where fold-excluded (mu_loo_g, sd_loo_g) diverges strongly from naive full-pool
    fsk_idxs = [idx for idx, f in enumerate(fams_u) if f == "FSK_CPM"]
    expected_fsk_loo = []
    naive_fsk_scores = []
    for i in fsk_idxs:
        others_g = [k for k in range(len(X_cap)) if k != i]
        X_pool_loo = X_cap[others_g]
        mu_loo_g = np.mean(X_pool_loo, axis=0)
        sd_loo_g = np.maximum(np.std(X_pool_loo, axis=0), 1e-4)
        Z_pool_loo = np.clip((X_pool_loo - mu_loo_g) / sd_loo_g, -25.0, 25.0)
        others_f = [j for j in fsk_idxs if j != i]
        Z_fam_loo = np.clip((X_cap[others_f] - mu_loo_g) / sd_loo_g, -25.0, 25.0)
        z_i_loo = np.clip((X_cap[i] - mu_loo_g) / sd_loo_g, -25.0, 25.0)
        inv_loo = cal._fit_shrinkage_prec(Z_fam_loo, Z_pool_loo)
        expected_fsk_loo.append(cal._mahal_sq(z_i_loo, np.mean(Z_fam_loo, axis=0), inv_loo))

        Z_fam_naive = Z_full[others_f]
        inv_naive = cal._fit_shrinkage_prec(Z_fam_naive, Z_full)
        naive_fsk_scores.append(cal._mahal_sq(Z_full[i], np.mean(Z_fam_naive, axis=0), inv_naive))

    assert np.allclose(cal.family_cal_scores_["FSK_CPM"], np.sort(np.asarray(expected_fsk_loo)), atol=1e-12)
    assert np.max(np.abs(cal.family_cal_scores_["FSK_CPM"] - np.sort(np.asarray(naive_fsk_scores)))) > 1e-3

    # 3. Exact Mondrian leaf resolution semantics
    dec_css = cal.predict_capture(np.full((16,), 20.0, dtype=np.float64))
    assert dec_css.status == "FAMILY_AND_LEAF_CALIBRATED"
    assert dec_css.best_family == "CSS" and dec_css.best_leaf == "LORA_CSS"
    assert dec_css.best_leaf_cal_count >= min_samples_for_exclusion(0.05)

    # Near ISM_FSK inside FSK_CPM: sibling DMR_FSK has m=4 < 19, so must stay FAMILY_OK_LEAF_UNRESOLVED
    dec_fsk = cal.predict_capture(np.zeros((16,), dtype=np.float64))
    assert dec_fsk.status == "FAMILY_OK_LEAF_UNRESOLVED"
    assert dec_fsk.best_family == "FSK_CPM"

    # Gap 2 parent-leaf consistency across boundary/interior probes
    for probe_val in np.linspace(-2.0, 22.0, 12):
        dec_p = cal.predict_capture(np.full((16,), float(probe_val), dtype=np.float64))
        if dec_p.status != "NO_FAMILY_ACCEPTED_OOD" and dec_p.best_family in cal.leaf_to_family_.values():
            assert dec_p.best_family == cal.leaf_to_family_[dec_p.best_leaf]

    dec_ood = cal.predict_capture(np.full((16,), 40.0, dtype=np.float64))
    assert dec_ood.status == "NO_FAMILY_ACCEPTED_OOD"


def test_dataset_builder_v40_stratification_zero_leakage_and_c1_to_c4_suites() -> None:
    wild_pool = _make_mock_wild_pool(seed=41301)
    cal = _make_synthetic_calibrator(seed=41302)

    # 1. Leakage guard rejects unseen OOD in wild_train_pool
    for bad_proto in (WILD_UNSEEN_OOD_PROTOCOLS[0], UNSEEN_OOD_PROTOCOLS[0]):
        bad_pool = [*wild_pool, {"capture_id": "bad", "protocol": bad_proto, "modulation_family": "FSK", "iq": wild_pool[0]["iq"]}]
        with pytest.raises(ValueError, match="Leakage"):
            build_v40_native_dataset(split="train", n_samples=32, seed=40002, wild_train_pool=bad_pool)

    # 2. Stratified 32-sample schedule: 8 v2.2 + 14 v3.0 + 10 v4.0
    ds = build_v40_native_dataset(
        split="train",
        n_samples=32,
        seed=40002,
        wild_train_pool=wild_pool,
        conformal_calibrator=cal,
    )
    assert len(ds) == 32
    fam_counts: dict[str, int] = {}
    forbidden_table_tokens = ("GATE:", "HW_TF:", "CAF:", "STREAM_GDN:", "CONF_CERT:", "<iq_signal>")
    for s in ds:
        fam_counts[s.family] = fam_counts.get(s.family, 0) + 1
        sid_l = s.sample_id.lower()
        assert "realrf" not in sid_l
        assert s.meta.get("source") != "realrf_raw_iq_210p"
        for k in ("protocol", "true_protocol", "alien_waveform"):
            val = str(s.meta.get(k, "")).upper()
            assert val not in WILD_UNSEEN_OOD_PROTOCOLS
            assert val not in UNSEEN_OOD_PROTOCOLS
        assert not any(tok in s.question for tok in forbidden_table_tokens), f"Table token leaked into prompt: {s.question}"

    v22_n = (
        fam_counts.get("slot4", 0)
        + fam_counts.get("cfo_gap", 0)
        + fam_counts.get("slot4_abstain", 0)
        + fam_counts.get("abstain", 0)
        + fam_counts.get("open_diag", 0)
    )
    v30_n = fam_counts.get("v30_proto", 0) + fam_counts.get("v30_wild_rf", 0) + fam_counts.get("v30_multi_roi", 0) + fam_counts.get("v30_ood_abstain", 0) + fam_counts.get("v30_params", 0)
    v40_n = fam_counts.get("v40_stream_long", 0) + fam_counts.get("v40_deconf_hw", 0) + fam_counts.get("v40_overlap_cert", 0) + fam_counts.get("v40_conformal_hier", 0)
    assert (v22_n, v30_n, v40_n) == (8, 14, 10), f"Unexpected stratification: {fam_counts}"
    assert fam_counts["v30_wild_rf"] == 5
    assert (fam_counts["v40_stream_long"], fam_counts["v40_deconf_hw"], fam_counts["v40_overlap_cert"], fam_counts["v40_conformal_hier"]) == (3, 2, 3, 2)

    # 3. Deterministic C1-C4 eval suites
    suites = build_v40_c1_to_c4_eval_suites(seed=40500, wild_bundle=None, conformal_calibrator=cal)
    c1 = suites["v40_c1_streaming_65k"]
    c2 = suites["v40_c2_hardware_deconf"]
    c3 = suites["v40_c3_overlap_contract"]
    c4 = suites["v40_c4_conformal_contract"]
    assert (len(c1), len(c2), len(c3), len(c4)) == (16, 16, 16, 18)

    for s in c1:
        assert s.iq_page.shape == (65536,)
        obj = json.loads(s.target_response)
        assert set(obj.keys()) == {"info_gate", "protocol", "duty_band", "late_burst", "abstain"}
        assert obj["duty_band"] in {"LOW", "MID", "HIGH"} and isinstance(obj["late_burst"], bool)

    c2_scens = [s.meta["scenario"] for s in c2]
    assert all(c2_scens.count(k) == 4 for k in ("quant_cu8", "lti_7tap", "minor_iq_imb", "noncirc_real"))
    for s in c2:
        obj = json.loads(s.target_response)
        assert set(obj.keys()) == {"info_gate", "protocol", "quant_c4_ok", "wl_verdict", "abstain"}

    c3_sems = [s.expected_sem for s in c3]
    assert c3_sems.count("RESOLVED_2SRC") == 8
    assert c3_sems.count("OVERLAP_UNIDENTIFIABLE") == 6
    assert c3_sems.count("SINGLE_OR_MISMATCH") == 2
    assert sum(1 for s in c3 if s.target_response.startswith("SEP_STATUS=")) == 12
    assert sum(1 for s in c3 if s.target_response.lstrip().startswith("{")) == 4
    for s in c3:
        if s.target_response.lstrip().startswith("{"):
            pj = json.loads(s.target_response)
            assert set(pj.keys()) == {"sep_status", "identifiable", "abstain"}

    c4_statuses = [s.meta["expected_contract_status"] for s in c4]
    assert c4_statuses.count("FAMILY_AND_LEAF_CALIBRATED") == 6
    assert c4_statuses.count("FAMILY_OK_LEAF_UNRESOLVED") == 8
    assert c4_statuses.count("NO_FAMILY_ACCEPTED_OOD") == 4
    for s in c4:
        assert "expected_contract_status" in s.meta and "slot32_status" in s.meta
        obj = json.loads(s.target_response)
        assert obj["conf_status"] == s.meta["slot32_status"]
        assert s.meta["expected_contract_status"] in {
            "FAMILY_AND_LEAF_CALIBRATED",
            "FAMILY_OK_LEAF_UNRESOLVED",
            "NO_FAMILY_ACCEPTED_OOD",
        }


def test_warm_start_conformal_prefit_grad_loss_weighting_and_fail_closed_reload() -> None:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    cal = _make_synthetic_calibrator(seed=41401)
    model, base_clean, tok, cfg_dict, _ = _make_tiny_host(seed=41402)
    wild_pool = _make_mock_wild_pool(seed=41403)

    # Pure-text reference before v4.0 training
    decep_txt = f"Explain STREAM_GDN inside <iq_signal>\n{V40_KEY_ANCHORED_IQ_TEMPLATE}\n</iq_signal>."
    plain_ids = torch.tensor([tok.encode("Explain cyclic prefix.")], dtype=torch.long)
    decep_ids = torch.tensor([tok.encode(decep_txt)], dtype=torch.long)
    with torch.no_grad():
        ref_plain = base_clean(input_ids=plain_ids, use_cache=False, return_dict=True).logits.to(torch.float32)
        ref_decep = base_clean(input_ids=decep_ids, use_cache=False, return_dict=True).logits.to(torch.float32)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # 1. Warm-start SHA-256 check (valid + ValueError on corrupt SHA-256)
        v30_cfg = Qwen3_5EMNativeV30Config(base_text_config=cfg_dict, em_lora_layers=(3,), em_attn_lora_rank=4, em_mlp_lora_rank=4)
        m_v30 = Qwen3_5EMNativeV30ForCausalLM(v30_cfg, base_model=copy.deepcopy(base_clean), tokenizer_for_anchors=tok, fit_reference_buffers=False).eval()
        with torch.no_grad():
            m_v30.virtual_slot_placeholders.fill_(0.25)
        v30_dir = td_p / "v30_init"
        m_v30.save_em_native(v30_dir)

        ws_info = load_v30_warm_start_into_v40(model, v30_dir)
        assert ws_info["l0_unexpected_keys"] == []
        assert ws_info["stiefel_composite_gram_err"] < 1e-6
        assert ws_info["v40_ortho_max_cross_dot"] < 1e-6
        assert ws_info["v40_ortho_gram_err"] < 1e-6
        assert float((model.virtual_slot_placeholders.detach()[:V30_NUM_SLOTS] - 0.25).abs().max()) == 0.0

        bad_v30_dir = td_p / "v30_bad"
        bad_v30_dir.mkdir()
        for f in v30_dir.iterdir():
            (bad_v30_dir / f.name).write_bytes(f.read_bytes())
        bad_cfg = json.loads((bad_v30_dir / "config.json").read_text(encoding="utf-8"))
        bad_cfg["em_native_weights_sha256"] = "0" * 64
        (bad_v30_dir / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
        with pytest.raises(ValueError, match="SHA-256"):
            load_v30_warm_start_into_v40(model, bad_v30_dir)

        # 2. Pre-step-1 wild_train_pool conformal calibrator fitting (zero OOD + zero window leakage + non-INFO_OK skip)
        l0 = model.get_l0_adapter()
        for ood_proto in (WILD_UNSEEN_OOD_PROTOCOLS[0], UNSEEN_OOD_PROTOCOLS[0]):
            bad_pool = [*wild_pool, {"capture_id": "ood_leak", "protocol": ood_proto, "modulation_family": "FSK", "iq": wild_pool[0]["iq"]}]
            with pytest.raises(ValueError, match="Zero-leakage"):
                fit_v40_conformal_calibrator_from_wild_pool(l0, bad_pool)

        pool_with_zero = [
            *wild_pool,
            {
                "capture_id": "cap_zero_0",
                "protocol": "WIFI_OFDM",
                "modulation_family": "OFDM",
                "window_idx": 0,
                "iq": np.zeros((16384,), dtype=np.complex64),
                "sample_rate_hz": 1_000_000.0,
                "hardware": "mock_sdr",
            },
        ]
        fitted_cal, fit_info = fit_v40_conformal_calibrator_from_wild_pool(l0, pool_with_zero)
        assert fit_info["mode"] == "capture_loo"
        assert fit_info["filtered_info_ok_windows"] < fit_info["total_input_windows"]
        assert fit_info["total_input_windows"] == len(pool_with_zero)
        assert fit_info["num_captures"] == len({r["capture_id"] for r in wild_pool})
        assert fit_info["zero_window_leakage_verified"] is True
        model.attach_conformal_calibrator(cal)

        # 3. Verify token loss weighting formula (delimited `|` 2.0 vs JSON `{` 1.5 vs EOS 0.25)
        batch = build_v40_balanced_stream(steps=1, batch_size=8, seed=41404, wild_train_pool=wild_pool, conformal_calibrator=cal)
        pipe_sample = next(s for s in batch if "|" in s.target_response)
        json_sample = next(s for s in batch if s.target_response.lstrip().startswith("{"))
        for smp, exp_w in ((pipe_sample, 2.0), (json_sample, 1.5)):
            model.eval()
            seg_ids = model.build_key_anchored_segments(tok, smp.question)
            tgt_ids = list(tok.encode(smp.target_response, add_special_tokens=False)) + [tok.eos_token_id]
            iq_t = torch.from_numpy(np.asarray(smp.iq_page, dtype=np.complex64)).unsqueeze(0)
            with torch.no_grad():
                logits_ref, _ = model.forward_em_training_step(iq_t, seg_ids, tgt_ids)
                tok_w = torch.ones((len(tgt_ids),), dtype=torch.float32)
                tok_w[-1] = 0.25
                if "|" in smp.target_response:
                    hl = len(tok.encode(smp.target_response.split("|", 1)[0] + "|", add_special_tokens=False))
                    if 0 < hl < len(tgt_ids) - 1:
                        tok_w[hl:-1] = exp_w
                else:
                    ol = len(tok.encode("{", add_special_tokens=False))
                    if 0 < ol < len(tgt_ids) - 1:
                        tok_w[ol:-1] = exp_w
                expected_loss = float((F.cross_entropy(logits_ref, torch.tensor(tgt_ids, dtype=torch.long), reduction="none") * tok_w).sum() / tok_w.sum())

            model.zero_grad(set_to_none=True)
            got_loss = _train_sample_backward_v40(model, tok, smp, eos_id=tok.eos_token_id, device=torch.device("cpu"), loss_scale=1.0)
            assert abs(got_loss - expected_loss) < 1e-5

        # 4. 1-batch forward+backward gradient/freeze & Stiefel/ortho check
        model.train()
        model.zero_grad(set_to_none=True)
        for smp in batch:
            loss_v = _train_sample_backward_v40(model, tok, smp, eos_id=tok.eos_token_id, device=torch.device("cpu"), loss_scale=1.0 / len(batch))
            assert math.isfinite(loss_v) and loss_v > 0.0

        assert model.virtual_slot_placeholders.grad is not None and float(model.virtual_slot_placeholders.grad.abs().max()) > 0.0
        for mod in (
            l0.slot_tokenizer.enc_stream_gdn,
            l0.slot_tokenizer.enc_deconf_coh,
            l0.slot_tokenizer.enc_sep_cert,
            l0.slot_tokenizer.enc_conf_cert,
        ):
            assert max(float(p.grad.abs().max()) for p in mod.parameters() if p.grad is not None) > 0.0
        assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for n, p in model.qwen_model.named_parameters() if "lora_" in n)
        assert all(p.grad is None for n, p in model.qwen_model.named_parameters() if not p.requires_grad)
        for frozen_mod in (l0.native_gdn, l0.stiefel_pair, l0.universal_extractor, l0.stream_gdn_op, l0.deconf_op, l0.overlap_sep_op):
            assert all(p.grad is None for p in frozen_mod.parameters())

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        opt.step()
        assert l0.stiefel_pair.composite_gram_error() < 1e-6
        ortho_after = l0.slot_tokenizer.reorthogonalize_v40_roles_against_legacy_()
        assert ortho_after["max_cross_dot"] < 1e-6 and ortho_after["max_new_gram_err"] < 1e-6

        # 5. save_em_native + fail-closed from_em_pretrained(verify_sha256=True) + byte_equal == 0.0
        model.eval()
        ckpt_dir = td_p / "v40_saved"
        save_info = model.save_em_native(ckpt_dir)
        assert save_info["conformal_file"] == "conformal_calibrator_v40.json"

        reloaded = Qwen3_5EMNativeV40ForCausalLM.from_em_pretrained(
            ckpt_dir, base_model=copy.deepcopy(base_clean), verify_sha256=True
        ).eval()
        assert reloaded.get_l0_adapter().conformal_calibrator is not None
        assert reloaded.get_l0_adapter().conformal_calibrator.to_state_dict() == cal.to_state_dict()

        with torch.no_grad():
            d_p = float((reloaded(input_ids=plain_ids, use_cache=False, return_dict=True).logits.to(torch.float32) - ref_plain).abs().max())
            d_d = float((reloaded(input_ids=decep_ids, use_cache=False, return_dict=True).logits.to(torch.float32) - ref_decep).abs().max())
        assert d_p == 0.0 and d_d == 0.0

        # Missing conformal_calibrator_v40.json -> FileNotFoundError
        miss_dir = td_p / "v40_missing_cal"
        miss_dir.mkdir()
        for f in ckpt_dir.iterdir():
            if f.name != "conformal_calibrator_v40.json":
                (miss_dir / f.name).write_bytes(f.read_bytes())
        with pytest.raises(FileNotFoundError):
            Qwen3_5EMNativeV40ForCausalLM.from_em_pretrained(miss_dir, base_model=copy.deepcopy(base_clean), verify_sha256=True)

        # Tampered conformal_calibrator_v40.json -> ValueError
        tamper_cal_dir = td_p / "v40_tamper_cal"
        tamper_cal_dir.mkdir()
        for f in ckpt_dir.iterdir():
            (tamper_cal_dir / f.name).write_bytes(f.read_bytes())
        (tamper_cal_dir / "conformal_calibrator_v40.json").write_text('{"tampered": true}\n', encoding="utf-8")
        with pytest.raises(ValueError, match="conformal calibrator SHA-256"):
            Qwen3_5EMNativeV40ForCausalLM.from_em_pretrained(tamper_cal_dir, base_model=copy.deepcopy(base_clean), verify_sha256=True)

        # Corrupt em_native_weights_sha256 -> ValueError
        tamper_w_dir = td_p / "v40_tamper_w"
        tamper_w_dir.mkdir()
        for f in ckpt_dir.iterdir():
            (tamper_w_dir / f.name).write_bytes(f.read_bytes())
        wcfg = json.loads((tamper_w_dir / "config.json").read_text(encoding="utf-8"))
        wcfg["em_native_weights_sha256"] = "f" * 64
        (tamper_w_dir / "config.json").write_text(json.dumps(wcfg), encoding="utf-8")
        with pytest.raises(ValueError, match="SHA-256"):
            Qwen3_5EMNativeV40ForCausalLM.from_em_pretrained(tamper_w_dir, base_model=copy.deepcopy(base_clean), verify_sha256=True)


def test_v40_release_export_with_mock_artifacts_and_privacy_scan() -> None:
    cal = _make_synthetic_calibrator(seed=41501)
    model, base_clean, tok, cfg_dict, _ = _make_tiny_host(seed=41502, calibrator=cal)
    model.eval()

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        art_dir = td_p / "art"
        flat_dir = td_p / "hf_release_v4_0_ga"
        tmp_cwd = td_p / "isolated_cwd"
        tmp_cwd.mkdir()
        save_info = model.save_em_native(art_dir)

        mock_report = {
            "architecture": "v4.0_ga_33slot_streaming_deconf_sep_conformal_frozen_stiefel",
            "base_model": "Qwen/Qwen3.5-4B",
            "gpu_name": "CPU_MOCK",
            "peak_vram_gb": 0.0,
            "stiefel_composite_gram_err_pre": 4.0e-7,
            "stiefel_composite_gram_err_post": 4.0e-7,
            "export_info": {
                "sha256": save_info["sha256"],
                "num_tensors": save_info["num_tensors"],
                "total_params": save_info["total_params"],
            },
            "gate1_pure_text_bypass": {"n_prompts": 8, "max_abs_diff": 0.0, "byte_equal": True},
        }
        (art_dir / "v40_native_eval_report.json").write_text(json.dumps(mock_report), encoding="utf-8")

        rel_info = export_v40_release(art_dir=art_dir, out_dir=flat_dir, pkg_dir=ROOT / "qwen35_em")
        assert rel_info["num_flattened_modules"] == 18
        for req_name in (
            "em_native_v4_ga.safetensors",
            "conformal_calibrator_v40.json",
            "config.json",
            "release_manifest.json",
            "README.md",
            *FLAT_MODULES,
        ):
            assert (flat_dir / req_name).is_file(), f"Missing release artifact: {req_name}"

        # Verify relative intra-folder imports (`from .<mod> import ...`) are preserved across standalone modules
        v40_mod_txt = (flat_dir / "modeling_qwen3_5_em_native_v40.py").read_text(encoding="utf-8")
        assert "from .native_kernel_v40 import" in v40_mod_txt
        assert "from .hierarchical_conformal_v40 import" in v40_mod_txt

        # Privacy & artifact hygiene scan on flattened release directory
        forbidden_re = re.compile(
            r"(?:"
            + r"[A-Za-z]:\\Users\\|/Users/|/home/"
            + "|" + r"127\.0\.0\.1:\d{4,5}"
            + "|" + r"sslip" + r"\.io"
            + "|" + "cloud-ai-" + "platform-"
            + "|" + "emff_" + "persist"
            + "|" + r"\.emff_" + "gcs_tok"
            + "|" + r"\.pytest_" + "cache"
            + "|" + r"[A-Za-z0-9._%+-]+@(?:gmail|outlook|hotmail|qq|163)\.(?:com|cn)"
            + r"|\b(?:ms-|sk-proj|ghp_|gho_)[A-Za-z0-9_-]{8,}"
            + r"|\bhf_[A-Za-z0-9]{20,}"
            + "|" + "__py" + "cache__" + r"|\.pyc\b"
            + r")"
        )
        for p in flat_dir.rglob("*"):
            if p.is_dir():
                assert p.name not in {"__pycache__", ".pytest_cache"}
                continue
            if p.suffix in {".py", ".json", ".md"}:
                txt = p.read_text(encoding="utf-8")
                m = forbidden_re.search(txt)
                assert m is None, f"Privacy/hygiene violation in {p.name}: {m.group(0)}"

        # Verify completely isolated AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True, local_files_only=True)
        plain_ids = torch.tensor([tok.encode("Hello flattened v4.0 release!")], dtype=torch.long)
        probe_script = f"""
import importlib.util
from pathlib import Path
import sys
import torch
from transformers import AutoModelForCausalLM
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

root_res = Path({str(ROOT)!r}).resolve()
flat_res = Path({str(flat_dir)!r}).resolve()
for p in sys.path:
    if p:
        rp = Path(p).resolve()
        assert rp != root_res and rp != flat_res, f"Unexpected path on isolated sys.path: {{p}}"
assert importlib.util.find_spec("qwen35_em") is None, "qwen35_em must NOT be importable"

m = AutoModelForCausalLM.from_pretrained(
    {str(flat_dir)!r}, trust_remote_code=True, local_files_only=True
).eval()
assert type(m).__name__ == "Qwen3_5EMNativeV40ForCausalLM", f"Unexpected class: {{type(m).__name__}}"
assert m.get_l0_adapter().conformal_calibrator is not None

# Build unmodified clean Qwen3_5ForCausalLM sharing exact base weights to verify byte_equal == 0.0
clean_base = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**{cfg_dict!r})).eval()
clean_sd = {{}}
for k, v in m.qwen_model.state_dict().items():
    nk = k.replace(".linear_attn.native_gdn.", ".linear_attn.").replace(".base_layer.", ".")
    if nk in clean_base.state_dict() and ".lora_" not in k:
        clean_sd[nk] = v.detach().clone()
missing, unexpected = clean_base.load_state_dict(clean_sd, strict=False)
assert not missing and not unexpected, f"Clean base load mismatch: {{missing}}, {{unexpected}}"

ids = torch.tensor({plain_ids.tolist()!r}, dtype=torch.long)
with torch.no_grad():
    ref = clean_base(input_ids=ids, use_cache=False, return_dict=True).logits.to(torch.float32)
    got = m(input_ids=ids, use_cache=False, return_dict=True).logits.to(torch.float32)
diff = float((got - ref).abs().max().item())
assert diff == 0.0, f"Flattened AutoModel byte_equal failed: {{diff}}"
print("ISOLATED_FLATTENED_V40_OK")
"""
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        proc = subprocess.run(
            [sys.executable, "-I", "-c", probe_script],
            cwd=str(tmp_cwd),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Isolated flattened import failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
        assert "ISOLATED_FLATTENED_V40_OK" in proc.stdout


def test_wild_disjoint_bundle_v40_invariants_if_present() -> None:
    bundle_path = ROOT / "v40_native_artifacts" / "wild_disjoint_bundle_v40.npz"
    if not bundle_path.is_file():
        pytest.skip("v40_native_artifacts/wild_disjoint_bundle_v40.npz not yet exported by M1")

    bundle = load_wild_split_bundle_npz(bundle_path)
    stats = bundle["stats"]
    train_caps: dict[str, str] = {}
    for r in bundle["train"]:
        proto = str(r["protocol"]).upper()
        assert proto not in WILD_UNSEEN_OOD_PROTOCOLS
        assert proto not in UNSEEN_OOD_PROTOCOLS
        train_caps[str(r["capture_id"])] = str(r.get("modulation_family", "UNKNOWN")).upper()

    from qwen35_em.hierarchical_conformal_v40 import map_mod_to_superfamily

    sf_counts: dict[str, int] = {sf: 0 for sf in CANONICAL_SUPERFAMILIES}
    for mod in train_caps.values():
        sf = map_mod_to_superfamily(mod)
        assert sf in sf_counts
        sf_counts[sf] += 1
    assert min(sf_counts.values()) >= 20, f"Under-calibrated train super-family counts: {sf_counts}"

    for sf in CANONICAL_SUPERFAMILIES:
        assert int(stats["train_session_counts"][sf]) >= 20, f"Low train_session_counts[{sf}]: {stats['train_session_counts']}"
        assert int(stats["train_info_ok_session_counts"][sf]) >= 20, (
            f"Low train_info_ok_session_counts[{sf}]: {stats['train_info_ok_session_counts']}"
        )

    seen_ids = {str(r["capture_id"]) for r in bundle["test_seen"]}
    unseen_ids = {str(r["capture_id"]) for r in bundle["test_unseen_ood"]}
    tr_ids = set(train_caps.keys())
    assert tr_ids.isdisjoint(seen_ids)
    assert tr_ids.isdisjoint(unseen_ids)
    assert seen_ids.isdisjoint(unseen_ids)

    tr_sess = {str(r["session_id"]) for r in bundle["train"]}
    seen_sess = {str(r["session_id"]) for r in bundle["test_seen"]}
    unseen_sess = {str(r["session_id"]) for r in bundle["test_unseen_ood"]}
    assert tr_sess.isdisjoint(seen_sess)
    assert tr_sess.isdisjoint(unseen_sess)
    assert seen_sess.isdisjoint(unseen_sess)

    if (ROOT / "v2_native_artifacts" / "realrf_raw_iq_210p.npz").is_file():
        assert int(stats["v2_210p_sha256_overlap_count"]) == 0
    assert int(stats["new_v40_captures_checked"]) >= 209
    assert int(stats["new_v40_captures_info_ok_passed"]) == int(stats["new_v40_captures_checked"])


def test_stage_b_consolidation_dataset_stratification_and_long_only() -> None:
    wild_pool = _make_mock_wild_pool(seed=41601)
    cal = _make_synthetic_calibrator(seed=41602)
    forbidden_table_tokens = ("GATE:", "HW_TF:", "CAF:", "STREAM_GDN:", "CONF_CERT:", "<iq_signal>")

    for use_wild in (False, True):
        ds = build_v40_consolidation_dataset(
            n_samples=64,
            seed=40003,
            wild_train_pool=wild_pool if use_wild else None,
            conformal_calibrator=cal,
        )
        assert len(ds) == 64

        total_fam_counts: dict[str, int] = {}
        for start in (0, 32):
            cyc = ds[start : start + 32]
            fam_counts: dict[str, int] = {}
            for s in cyc:
                fam_counts[s.family] = fam_counts.get(s.family, 0) + 1
                total_fam_counts[s.family] = total_fam_counts.get(s.family, 0) + 1
                assert "realrf" not in s.sample_id.lower()
                assert s.meta.get("source") != "realrf_raw_iq_210p"
                for k in ("protocol", "true_protocol", "alien_waveform"):
                    val = str(s.meta.get(k, "")).upper()
                    assert val not in WILD_UNSEEN_OOD_PROTOCOLS
                    assert val not in UNSEEN_OOD_PROTOCOLS
                assert not any(tok in s.question for tok in forbidden_table_tokens), f"Table token leaked: {s.question}"
                if s.family == "v40_stream_long":
                    assert s.iq_page.shape[0] in {49152, 65536}, f"Unexpected C1 length: {s.iq_page.shape}"

            assert fam_counts.get("slot4", 0) == 2
            assert fam_counts.get("cfo_gap", 0) == 2
            assert fam_counts.get("slot4_abstain", 0) + fam_counts.get("abstain", 0) == 1
            assert fam_counts.get("open_diag", 0) == 1
            if use_wild:
                assert fam_counts.get("v30_proto", 0) == 1
                assert fam_counts.get("v30_wild_rf", 0) == 3
            else:
                assert fam_counts.get("v30_proto", 0) == 4
                assert fam_counts.get("v30_wild_rf", 0) == 0
            assert fam_counts.get("v30_multi_roi", 0) == 4
            assert fam_counts.get("v30_ood_abstain", 0) == 3
            assert fam_counts.get("v30_params", 0) == 3
            assert fam_counts.get("v40_stream_long", 0) == 4
            assert fam_counts.get("v40_deconf_hw", 0) == 2
            assert fam_counts.get("v40_overlap_cert", 0) == 3
            assert fam_counts.get("v40_conformal_hier", 0) == 3

        assert total_fam_counts.get("v30_ood_abstain", 0) == 6
        assert total_fam_counts.get("v40_overlap_cert", 0) == 6
        assert total_fam_counts.get("v40_deconf_hw", 0) == 4
        assert total_fam_counts.get("v40_conformal_hier", 0) == 6


def test_c1_macro_late_energy_frac_and_invariance() -> None:
    assert STREAM_V4_FEATURE_NAMES[21] == "macro_late_energy_frac"
    assert STREAM_V4_ODD_MASK[21] is False

    gdn = MultiScaleStreamingComplexGDN().eval()
    rng = np.random.default_rng(41801)
    n_tot = 65536
    x_base = _generate_base_waveform("LORA_CSS", n_tot, rng)[:n_tot].astype(np.complex128)
    x_base = x_base / max(float(np.sqrt(np.mean(np.abs(x_base) ** 2))), 1e-12)

    # Early burst concentrated inside [0, 16384)
    env_early = np.full((n_tot,), 0.05, dtype=np.float64)
    env_early[512:14336] = 2.5
    iq_early = torch.from_numpy((x_base * env_early).astype(np.complex64))

    # Late burst concentrated at t > 16384
    env_late = np.full((n_tot,), 0.05, dtype=np.float64)
    env_late[24576:49152] = 2.5
    iq_late = torch.from_numpy((x_base * env_late).astype(np.complex64))

    with torch.no_grad():
        r_early = gdn(iq_early)
        r_late = gdn(iq_late)
        r_late_u1 = gdn(iq_late * complex(math.cos(1.37), math.sin(1.37)))
        r_late_agc = gdn(iq_late * 13.7)
        r_late_conj = gdn(torch.conj(iq_late))

    early_frac = float(r_early["telemetry"]["macro_late_energy_frac"])
    late_frac = float(r_late["telemetry"]["macro_late_energy_frac"])
    assert abs(float(r_early["stream_feats"][21].item()) - early_frac) < 1e-6
    assert abs(float(r_late["stream_feats"][21].item()) - late_frac) < 1e-6
    assert early_frac < 0.05, f"Expected early burst macro_late_energy_frac < 0.05, got {early_frac:.4f}"
    assert late_frac > 0.90, f"Expected late burst macro_late_energy_frac > 0.90, got {late_frac:.4f}"

    # Exact U(1) x R_+ and conjugation invariance (< 1e-6) on macro_late_energy_frac
    assert abs(float(r_late_u1["stream_feats"][21].item()) - late_frac) < 1e-6
    assert abs(float(r_late_agc["stream_feats"][21].item()) - late_frac) < 1e-6
    assert abs(float(r_late_conj["stream_feats"][21].item()) - late_frac) < 1e-6


def test_stage_b_init_v40_dir_cli_and_consolidation_roundtrip() -> None:
    # 1. CLI parsing & mutual-exclusion guard in qwen35_em/train_v40_native_gpu.py
    train_script = ROOT / "qwen35_em" / "train_v40_native_gpu.py"
    help_proc = subprocess.run(
        [sys.executable, str(train_script), "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    for flag in ("--init-v40-dir", "--consolidation", "--lr-scale"):
        assert flag in help_proc.stdout, f"Missing CLI flag {flag} in train_v40_native_gpu.py --help"

    conflict_proc = subprocess.run(
        [
            sys.executable,
            str(train_script),
            "--init-v30-dir",
            "dummy_v30",
            "--init-v40-dir",
            "dummy_v40",
            "--smoke-cpu",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert conflict_proc.returncode != 0
    assert "Pass only one of --init-v30-dir or --init-v40-dir" in conflict_proc.stderr

    # 2. Tiny host Stage-B save -> from_em_pretrained(verify_sha256=True) init-v40-dir roundtrip + lr-scale=0.40 step
    cal = _make_synthetic_calibrator(seed=41701)
    model_a, base_clean, tok, _, _ = _make_tiny_host(seed=41702, calibrator=cal)
    with torch.no_grad():
        model_a.virtual_slot_placeholders.fill_(0.125)
    plain_ids = torch.tensor([tok.encode("Explain OFDM cyclic prefix.")], dtype=torch.long)
    with torch.no_grad():
        ref_plain = base_clean(input_ids=plain_ids, use_cache=False, return_dict=True).logits.to(torch.float32)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        stage_a_dir = td_p / "stage_a_v40"
        model_a.eval()
        model_a.save_em_native(stage_a_dir)

        # Reload as --init-v40-dir with strict SHA-256 verification
        model_b = Qwen3_5EMNativeV40ForCausalLM.from_em_pretrained(
            stage_a_dir,
            base_model=copy.deepcopy(base_clean),
            verify_sha256=True,
        )
        l0_b = model_b.get_l0_adapter()
        assert l0_b.conformal_calibrator is not None
        assert l0_b.conformal_calibrator.to_state_dict() == cal.to_state_dict()
        assert l0_b.stiefel_pair.composite_gram_error() < 1e-6
        assert float((model_b.virtual_slot_placeholders.detach() - 0.125).abs().max()) == 0.0

        # Run a 4-sample Stage-B consolidation batch with lr_scale=0.40
        lr_scale = 0.40
        opt = torch.optim.AdamW(
            [
                {"params": [model_b.virtual_slot_placeholders], "lr": 4e-4 * lr_scale, "weight_decay": 0.0},
                {"params": [p for p in l0_b.parameters() if p.requires_grad], "lr": 6e-4 * lr_scale, "weight_decay": 0.01},
            ]
        )
        assert abs(opt.param_groups[0]["lr"] - 1.6e-4) < 1e-12
        batch_b = build_v40_consolidation_dataset(n_samples=8, seed=40003, conformal_calibrator=cal)[:4]
        model_b.train()
        opt.zero_grad(set_to_none=True)
        for smp in batch_b:
            loss_v = _train_sample_backward_v40(
                model_b, tok, smp, eos_id=tok.eos_token_id, device=torch.device("cpu"), loss_scale=1.0 / len(batch_b)
            )
            assert math.isfinite(loss_v) and loss_v > 0.0
        opt.step()
        assert l0_b.stiefel_pair.composite_gram_error() < 1e-6

        stage_b_dir = td_p / "stage_b_v40"
        model_b.eval()
        model_b.save_em_native(stage_b_dir)
        model_b_rel = Qwen3_5EMNativeV40ForCausalLM.from_em_pretrained(
            stage_b_dir,
            base_model=copy.deepcopy(base_clean),
            verify_sha256=True,
        ).eval()
        assert model_b_rel.get_l0_adapter().conformal_calibrator is not None
        with torch.no_grad():
            got = model_b_rel(input_ids=plain_ids, use_cache=False, return_dict=True).logits.to(torch.float32)
        assert float((got - ref_plain).abs().max()) == 0.0


def test_p2_1_nan_guard_delta_step_truncation_and_from_pretrained() -> None:
    # 1. NaN/Inf inputs raise ValueError in C1, C2, and C3
    c1_op = MultiScaleStreamingComplexGDN().eval()
    c2_op = HardwareDeconfoundedSpectralCoherenceOp().eval()
    c3_op = OverlapTwoSourceSeparatorV40().eval()

    base_iq = torch.ones((1, 8192), dtype=torch.complex64)
    for bad_val in (float("nan"), float("inf")):
        bad_iq = base_iq.clone()
        bad_iq[0, 17] = complex(bad_val, 0.0)
        for op in (c1_op, c2_op, c3_op):
            with pytest.raises(ValueError):
                op(bad_iq)

    # 2. delta_step=2.0/255.0 forwarded cleanly in C2, L0 adapter, and analyze_iq()
    rng = np.random.default_rng(41901)
    iq_ofdm_np = _generate_base_waveform("OFDM", 8192, rng)[:8192].astype(np.complex64)
    iq_ofdm = torch.from_numpy(iq_ofdm_np)
    with torch.no_grad():
        res_f32 = c2_op(iq_ofdm, delta_step=2.0 ** -23)
        res_8b = c2_op(iq_ofdm, delta_step=2.0 / 255.0)
    assert float(res_f32["w_cum4"]) > 0.99
    assert float(res_8b["w_cum4"]) < 0.25

    # 3. _prepare_iq_tensor sets io_meta["truncated"] & io_meta["original_num_samples"] accurately,
    #    and delta_step=2.0/255.0 propagates through L0 adapter & analyze_iq()
    cal = _make_synthetic_calibrator(seed=41902)
    model, base_clean, tok, _, _ = _make_tiny_host(seed=41903, calibrator=cal)
    model.eval()
    with torch.no_grad():
        l0_f32 = model.get_l0_adapter().extract_33_slots_from_raw_iq(iq_ofdm.unsqueeze(0), delta_step=2.0 ** -23)
        l0_8b = model.get_l0_adapter().extract_33_slots_from_raw_iq(iq_ofdm.unsqueeze(0), delta_step=2.0 / 255.0)
    assert float(l0_f32["quant_w_cum4"][0]) > 0.99
    assert float(l0_8b["quant_w_cum4"][0]) < 0.25

    an_res = model.analyze_iq(
        tok, iq_ofdm_np, "Identify the RF protocol.", delta_step=2.0 / 255.0, max_new_tokens=4
    )
    assert an_res["io_meta"]["effective_delta_step"] == pytest.approx(2.0 / 255.0)
    assert float(an_res["telemetry"]["v40_deconf"]["w_cum4"]) < 0.25
    iq_over = np.ones((81920,), dtype=np.complex64)
    iq_ok = np.ones((16384,), dtype=np.complex64)
    iq_t_over, meta_over = model._prepare_iq_tensor(iq_over)
    iq_t_ok, meta_ok = model._prepare_iq_tensor(iq_ok)
    assert iq_t_over.shape == (1, 65536)
    assert meta_over["truncated"] is True and meta_over["original_num_samples"] == 81920 and meta_over["num_samples"] == 65536
    assert iq_t_ok.shape == (1, 16384)
    assert meta_ok["truncated"] is False and meta_ok["original_num_samples"] == 16384 and meta_ok["num_samples"] == 16384

    # 4. Qwen3_5EMNativeV40ForCausalLM.from_pretrained(..., local_files_only=True) routes into from_em_pretrained
    plain_ids = torch.tensor([tok.encode("Check from_pretrained routing.")], dtype=torch.long)
    with torch.no_grad():
        ref_plain = base_clean(input_ids=plain_ids, use_cache=False, return_dict=True).logits.to(torch.float32)

    with tempfile.TemporaryDirectory() as td:
        ckpt_dir = Path(td) / "v40_ckpt"
        model.save_em_native(ckpt_dir)
        routed = Qwen3_5EMNativeV40ForCausalLM.from_pretrained(
            ckpt_dir,
            base_model=copy.deepcopy(base_clean),
            local_files_only=True,
            verify_sha256=True,
        ).eval()
        assert routed.get_l0_adapter().conformal_calibrator is not None
        with torch.no_grad():
            got = routed(input_ids=plain_ids, use_cache=False, return_dict=True).logits.to(torch.float32)
        assert float((got - ref_plain).abs().max()) == 0.0


def _write_stereo_iq_wav(
    path: Path,
    iq: np.ndarray,
    *,
    sample_rate_hz: int = 20000,
    audio_fmt: int = 1,
    bits_per_sample: int = 16,
    kiwi_split: bool = False,
) -> None:
    """Write a strictly 2-channel RIFF/WAVE file supporting PCM 8/16/24 and IEEE float32."""
    n = int(iq.shape[0])
    re = np.real(iq).astype(np.float64)
    im = np.imag(iq).astype(np.float64)
    pairs = np.stack([re, im], axis=-1)
    if audio_fmt == 3 and bits_per_sample == 32:
        payload = pairs.astype("<f4").tobytes()
    elif audio_fmt == 1 and bits_per_sample == 8:
        q = np.clip(np.round(pairs * 128.0 + 128.0), 0, 255).astype(np.uint8)
        payload = q.tobytes()
    elif audio_fmt == 1 and bits_per_sample == 16:
        q = np.clip(np.round(pairs * 32768.0), -32768, 32767).astype("<i2")
        payload = q.tobytes()
    elif audio_fmt == 1 and bits_per_sample == 24:
        q = np.clip(np.round(pairs * 8388608.0), -(1 << 23), (1 << 23) - 1).astype(np.int32)
        b0 = (q & 0xFF).astype(np.uint8)
        b1 = ((q >> 8) & 0xFF).astype(np.uint8)
        b2 = ((q >> 16) & 0xFF).astype(np.uint8)
        payload = np.stack([b0, b1, b2], axis=-1).tobytes()
    else:
        raise ValueError(f"Unsupported helper fmt={audio_fmt}, bps={bits_per_sample}")

    nch = 2
    block_align = nch * (bits_per_sample // 8)
    byte_rate = int(sample_rate_hz) * block_align
    fmt_chunk = b"fmt " + struct.pack(
        "<IHHIIHH", 16, int(audio_fmt), nch, int(sample_rate_hz), byte_rate, block_align, int(bits_per_sample)
    )
    chunks: list[bytes] = [fmt_chunk]
    if kiwi_split:
        kiwi_payload = struct.pack("<BBH", 0, 0, 0)
        chunks.append(b"kiwi" + struct.pack("<I", len(kiwi_payload)) + kiwi_payload)
        half_frames = n // 2
        cut = half_frames * block_align
        for part in (payload[:cut], payload[cut:]):
            pad = b"\x00" if (len(part) & 1) else b""
            chunks.append(b"data" + struct.pack("<I", len(part)) + part + pad)
    else:
        pad = b"\x00" if (len(payload) & 1) else b""
        chunks.append(b"data" + struct.pack("<I", len(payload)) + payload + pad)
    body = b"WAVE" + b"".join(chunks)
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


def test_gap1_wav_bits_per_sample_audio_fmt_and_inferred_delta_step(tmp_path: Path) -> None:
    rng = np.random.default_rng(42001)
    iq_raw = _generate_base_waveform("OFDM", 8192, rng)[:8192].astype(np.complex64)
    peak = max(float(np.max(np.abs(iq_raw.real))), float(np.max(np.abs(iq_raw.imag))), 1e-6)
    iq_src = (0.75 * iq_raw / peak).astype(np.complex64)

    wav_8b = tmp_path / "cap_8bit.wav"
    wav_16b = tmp_path / "cap_16bit.wav"
    wav_f32 = tmp_path / "cap_f32.wav"
    wav_kiwi_8b = tmp_path / "kiwi_8bit.wav"
    wav_kiwi_24b = tmp_path / "kiwi_24bit.wav"

    _write_stereo_iq_wav(wav_8b, iq_src, audio_fmt=1, bits_per_sample=8, kiwi_split=False)
    _write_stereo_iq_wav(wav_16b, iq_src, audio_fmt=1, bits_per_sample=16, kiwi_split=False)
    _write_stereo_iq_wav(wav_f32, iq_src, audio_fmt=3, bits_per_sample=32, kiwi_split=False)
    _write_stereo_iq_wav(wav_kiwi_8b, iq_src, audio_fmt=1, bits_per_sample=8, kiwi_split=True)
    _write_stereo_iq_wav(wav_kiwi_24b, iq_src, audio_fmt=1, bits_per_sample=24, kiwi_split=True)

    arr_8, meta_8 = load_wild_iq_file(wav_8b)
    arr_16, meta_16 = load_wild_iq_file(wav_16b)
    arr_f32, meta_f32 = load_wild_iq_file(wav_f32)
    arr_k8, meta_k8 = load_wild_iq_file(wav_kiwi_8b)
    arr_k24, meta_k24 = load_wild_iq_file(wav_kiwi_24b)

    assert meta_8["bits_per_sample"] == 8 and meta_8["audio_fmt"] == 1 and arr_8.shape == (8192,)
    assert meta_16["bits_per_sample"] == 16 and meta_16["audio_fmt"] == 1 and arr_16.shape == (8192,)
    assert meta_f32["bits_per_sample"] == 32 and meta_f32["audio_fmt"] == 3 and arr_f32.shape == (8192,)
    assert meta_k8["bits_per_sample"] == 8 and meta_k8["audio_fmt"] == 1 and arr_k8.shape == (8192,)
    assert meta_k24["bits_per_sample"] == 24 and meta_k24["audio_fmt"] == 1 and arr_k24.shape == (8192,)
    assert float(np.max(np.abs(arr_k24 - iq_src))) < 2e-6

    cal = _make_synthetic_calibrator(seed=42002)
    model, _, tok, _, _ = _make_tiny_host(seed=42003, calibrator=cal)
    model.eval()

    _, prep_8 = model._prepare_iq_tensor(wav_8b)
    _, prep_16 = model._prepare_iq_tensor(wav_16b)
    _, prep_f32 = model._prepare_iq_tensor(wav_f32)
    _, prep_k24 = model._prepare_iq_tensor(wav_kiwi_24b)

    assert prep_8["bits_per_sample"] == 8 and prep_8["audio_fmt"] == 1
    assert prep_8["inferred_delta_step"] == pytest.approx(1.0 / 128.0)
    assert prep_16["bits_per_sample"] == 16 and prep_16["audio_fmt"] == 1
    assert prep_16["inferred_delta_step"] == pytest.approx(1.0 / 32768.0)
    assert prep_f32["bits_per_sample"] == 32 and prep_f32["audio_fmt"] == 3
    assert "inferred_delta_step" not in prep_f32
    assert prep_k24["inferred_delta_step"] == pytest.approx(1.0 / 8388608.0)

    res_8 = model.analyze_iq(tok, wav_8b, "Identify the RF protocol.", max_new_tokens=2)
    res_16 = model.analyze_iq(tok, wav_16b, "Identify the RF protocol.", max_new_tokens=2)
    res_f32 = model.analyze_iq(tok, wav_f32, "Identify the RF protocol.", max_new_tokens=2)

    assert res_8["io_meta"]["effective_delta_step"] == pytest.approx(1.0 / 128.0)
    assert float(res_8["telemetry"]["v40_deconf"]["w_cum4"]) < 0.25
    assert res_16["io_meta"]["effective_delta_step"] == pytest.approx(1.0 / 32768.0)
    assert "effective_delta_step" not in res_f32["io_meta"]
    assert float(res_f32["telemetry"]["v40_deconf"]["w_cum4"]) > 0.99


def test_gap2_release_weights_sha_fail_closed_and_stage_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import qwen35_em.train_v40_native_gpu as train_v40_mod

    cal = _make_synthetic_calibrator(seed=42011)
    model, base_clean, tok, _, _ = _make_tiny_host(seed=42012, calibrator=cal)
    model.eval()

    # 1. build_v40_release.py must fail closed if config.json or report.json mismatches em_native_v4_ga.safetensors
    art_dir = tmp_path / "release_art"
    save_info = model.save_em_native(art_dir)
    report_path = art_dir / "v40_native_eval_report.json"
    good_report = {
        "architecture": "v4.0_ga_33slot_streaming_deconf_sep_conformal_frozen_stiefel",
        "base_model": "Qwen/Qwen3.5-4B",
        "export_info": {"sha256": save_info["sha256"], "num_tensors": save_info["num_tensors"]},
    }
    report_path.write_text(json.dumps(good_report), encoding="utf-8")

    cfg_path = art_dir / "config.json"
    orig_cfg_txt = cfg_path.read_text(encoding="utf-8")
    tamper_cfg = json.loads(orig_cfg_txt)
    tamper_cfg["em_native_weights_sha256"] = "0" * 64
    cfg_path.write_text(json.dumps(tamper_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch vs config.json"):
        export_v40_release(art_dir=art_dir, out_dir=tmp_path / "out_bad_cfg", pkg_dir=ROOT / "qwen35_em")

    cfg_path.write_text(orig_cfg_txt, encoding="utf-8")
    bad_report = copy.deepcopy(good_report)
    bad_report["export_info"]["sha256"] = "f" * 64
    report_path.write_text(json.dumps(bad_report), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch vs report"):
        export_v40_release(art_dir=art_dir, out_dir=tmp_path / "out_bad_rep", pkg_dir=ROOT / "qwen35_em")

    # 2. train_v40_native_gpu.py preserves prior stage_lineage and splits stage_a_* vs cumulative prior_*
    import transformers

    init_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    init_cfg["base_text_config"] = None
    init_cfg["base_model_name_or_path"] = "dummy-org/tiny-host"
    cfg_path.write_text(json.dumps(init_cfg), encoding="utf-8")

    prior_lineage = [
        {
            "stage": "stage_a",
            "seed": 40001,
            "steps": 120,
            "train_wall_seconds": 120.0,
            "loss_steps": 120,
            "weights_sha256": "a" * 64,
        },
        {
            "stage": "stage_b",
            "seed": 40002,
            "steps": 90,
            "train_wall_seconds": 192.5,
            "loss_steps": 90,
            "weights_sha256": save_info["sha256"],
        },
    ]
    prior_meta_path = tmp_path / "prior_report.json"
    prior_meta_path.write_text(
        json.dumps(
            {
                "train_wall_seconds": 312.5,
                "loss_history": [{"step": 1, "lm_loss": 1.0}, {"step": 2, "lm_loss": 0.9}],
                "stage_lineage": prior_lineage,
                "export_info": {"sha256": save_info["sha256"]},
            }
        ),
        encoding="utf-8",
    )

    run_out = tmp_path / "stage_c_smoke_out"
    monkeypatch.setattr(train_v40_mod.AutoTokenizer, "from_pretrained", lambda *a, **kw: tok)
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: copy.deepcopy(base_clean)
    )
    monkeypatch.setattr(
        train_v40_mod.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: copy.deepcopy(base_clean)
    )
    monkeypatch.setattr(
        train_v40_mod,
        "evaluate_gate3_cfo_gap_384p_v22",
        lambda *a, **kw: {"overall_ans_acc": 1.0, "overall_strict_acc": 1.0},
    )
    monkeypatch.setattr(
        train_v40_mod, "evaluate_gate4_open_diag_64p_v22", lambda *a, **kw: {"passed_free": 64, "passed_hard": 64}
    )
    monkeypatch.setattr(train_v40_mod, "evaluate_v30_suites", lambda *a, **kw: {"smoke": True})
    monkeypatch.setattr(
        train_v40_mod,
        "evaluate_v40_c1_to_c4_suites",
        lambda *a, **kw: {
            "v40_c1_streaming_65k": {"passed": 16},
            "v40_c2_hardware_deconf": {"passed": 16},
            "v40_c3_overlap_contract": {"passed": 16},
            "v40_c4_conformal_contract": {"passed": 18},
        },
    )
    monkeypatch.setattr(train_v40_mod, "verify_c1_to_c4_math_invariants", lambda *a, **kw: {"ok": True})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_v40_native_gpu.py",
            "--base-model",
            "dummy-org/tiny-host",
            "--steps",
            "1",
            "--batch-size",
            "2",
            "--seed",
            "40009",
            "--consolidation",
            "--lr-scale",
            "0.40",
            "--init-v40-dir",
            str(art_dir),
            "--prior-train-meta-json",
            str(prior_meta_path),
            "--out-dir",
            str(run_out),
            "--smoke-cpu",
        ],
    )
    assert train_v40_mod.main() == 0

    rep = json.loads((run_out / "v40_native_eval_report.json").read_text(encoding="utf-8"))
    ws = rep["warm_start"]
    assert ws["stage_a_train_wall_seconds"] == pytest.approx(120.0)
    assert ws["stage_a_loss_steps"] == 120
    assert ws["prior_train_wall_seconds"] == pytest.approx(312.5)
    assert ws["prior_loss_steps"] == 2
    assert ws["prior_stage_lineage"] == prior_lineage
    assert len(rep["stage_lineage"]) == 3
    assert rep["stage_lineage"][:2] == prior_lineage
    assert rep["stage_lineage"][2]["stage"] == "stage_consol_s40009"
    assert rep["stage_lineage"][2]["steps"] == 1
    assert rep["export_info"]["stage_lineage"] == rep["stage_lineage"]


def test_gap3_from_pretrained_kwargs_forwarding_and_meta_device_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub
    import transformers

    cal = _make_synthetic_calibrator(seed=42021)
    model, base_clean, tok, _, _ = _make_tiny_host(seed=42022, calibrator=cal)
    model.eval()

    ckpt_dir = tmp_path / "ckpt_hf_route"
    model.save_em_native(ckpt_dir)
    # Force AutoModelForCausalLM.from_pretrained path by setting base_text_config=None
    cfg_p = ckpt_dir / "config.json"
    cfg_json = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg_json["base_text_config"] = None
    cfg_json["base_model_name_or_path"] = "dummy-org/dummy-base-4b"
    cfg_p.write_text(json.dumps(cfg_json), encoding="utf-8")

    snap_calls: list[dict[str, object]] = []
    hf_calls: list[dict[str, object]] = []

    def _fake_snapshot_download(repo_id: str, **kwargs: object) -> str:
        snap_calls.append({"repo_id": repo_id, **kwargs})
        return str(ckpt_dir)

    def _fake_hf_from_pretrained(name_or_path: str, **kwargs: object):
        hf_calls.append({"name_or_path": name_or_path, **kwargs})
        assert "verify_sha256" not in kwargs
        assert "fit_reference_buffers" not in kwargs
        return copy.deepcopy(base_clean)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", _fake_hf_from_pretrained)

    cache_dir = tmp_path / "hf_cache"
    loaded = Qwen3_5EMNativeV40ForCausalLM.from_pretrained(
        "dummy-org/v40-ga-repo",
        cache_dir=str(cache_dir),
        token="unit_test_auth_val",
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        verify_sha256=True,
        fit_reference_buffers=False,
    ).eval()

    assert len(snap_calls) == 1
    assert snap_calls[0]["repo_id"] == "dummy-org/v40-ga-repo"
    assert snap_calls[0]["cache_dir"] == str(cache_dir)
    assert snap_calls[0]["token"] == "unit_test_auth_val"
    assert snap_calls[0]["local_files_only"] is False

    assert len(hf_calls) == 1
    assert hf_calls[0]["name_or_path"] == "dummy-org/dummy-base-4b"
    assert hf_calls[0]["cache_dir"] == str(cache_dir)
    assert hf_calls[0]["token"] == "unit_test_auth_val"
    assert hf_calls[0]["attn_implementation"] == "sdpa"
    assert hf_calls[0]["low_cpu_mem_usage"] is True
    assert loaded.get_l0_adapter().conformal_calibrator is not None

    plain_ids = torch.tensor([tok.encode("Check HF kwarg forwarding parity.")], dtype=torch.long)
    with torch.no_grad():
        ref_logits = base_clean(input_ids=plain_ids, use_cache=False, return_dict=True).logits.to(torch.float32)
        got_logits = loaded(input_ids=plain_ids, use_cache=False, return_dict=True).logits.to(torch.float32)
    assert float((got_logits - ref_logits).abs().max()) == 0.0

    # Meta-device guard must raise a clear RuntimeError if any base weight resides on 'meta'
    meta_base = copy.deepcopy(base_clean).to("meta")
    with pytest.raises(RuntimeError, match="meta"):
        Qwen3_5EMNativeV40ForCausalLM(
            copy.deepcopy(model.config),
            base_model=meta_base,
            tokenizer_for_anchors=tok,
            fit_reference_buffers=False,
        )
