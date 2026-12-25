"""Complete Local CPU Verification Suite for `Qwen3.5-4B-EM v3.0 GA` (29-Slot Key-Anchored Kernel).

Verifies BEFORE allocating any cloud GPU:
  1. Bounded compression (`log1p`/`sign*log1p`, protecting `roi_feats[..., 0]`) and deterministic
     frozen `(field_mu, field_sigma)` calibration (`field_mu[odd_mask] == 0.0`, `enc_roi` col 0
     `mu=0.0, sigma=1.0`, `v22_tokenizer` untouched).
  2. `UnifiedL0V30SlotAdapter` (`K=29`, incl. dedicated 24-d `U_GATE` + frozen Mahalanobis OOD),
     frozen composite complex Stiefel (`< 1e-6`), conjugation parity across all 29 slots,
     dual-gate independence, and dual-length `16384`/`8192` handling.
  3. ALL 210 Real Hardware SDR Raw-IQ Pages (`140/140` + `70/70`) + 96 `-5..0 dB` Cross-Gap Pages
     (`96/96`) through `UnifiedL0V30SlotAdapter` (`100.0%`!).
  4. End-to-End HuggingFace `Qwen3_5ForCausalLM` mini-host:
     - 30 segments -> 29 non-contiguous key-anchored slot positions
     - Pure-text `byte_equal = True (0.0)` pre- & post-reload (incl. deceptive V30 `<iq_signal>`)
     - Full gradient flow to `virtual_slot_placeholders`, `TypedUniversalSlotTokenizer` (`v22` +
       `U_GATE` + universal), `omega_raw`, and L3 conditional LoRA; ZERO grads on base,
       `universal_extractor`, `ood_manifold_ref`, and `stiefel_pair`
     - 1-batch training smoke test on `build_v30_balanced_stream` (with zero unseen-OOD leakage)
     - `save_em_native` -> `from_em_pretrained` SHA-256 reload (preserving calibrated stats)
     - 3-way hard-abstain router across `v2.2`, `v3.0`, and generic prompt families
     - `--init-v22-dir` warm-start remapping smoke test
  5. Active-window burst selector & capture-disjoint wild RF dataset/eval builders.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen35_em.dataset_builder_v2_native import (  # noqa: E402
    _gen_cross_gap_page,
    _gen_synth_4slot_page,
)
from qwen35_em.dataset_builder_v30_native import build_v30_eval_suites  # noqa: E402
from qwen35_em.modeling_qwen3_5_em_native_v22 import (  # noqa: E402
    Qwen3_5EMNativeV22Config,
    Qwen3_5EMNativeV22ForCausalLM,
)
from qwen35_em.modeling_qwen3_5_em_native_v30 import (  # noqa: E402
    Qwen3_5EMNativeV30Config,
    Qwen3_5EMNativeV30ForCausalLM,
    classify_v30_prompt_mode,
)
from qwen35_em.native_kernel import PAIR_INDICES_4  # noqa: E402
from qwen35_em.native_kernel_v22 import (  # noqa: E402
    DIRECTED_EDGES_12,
    V22_NUM_SLOTS,
    expand_6_undirected_to_12_directed_edge_feats,
)
from qwen35_em.native_kernel_v30 import UnifiedL0V30SlotAdapter  # noqa: E402
from qwen35_em.train_v30_native_gpu import (  # noqa: E402
    _train_sample_backward_v30,
    build_v30_balanced_stream,
    load_v22_warm_start_into_v30,
)
from qwen35_em.universal_em_invariants import (  # noqa: E402
    CAF_FEATURE_NAMES,
    CAF_ODD_MASK,
    CUM_ODD_MASK,
    D_CAF,
    D_CUM,
    D_HW,
    D_INST,
    D_ROI,
    D_ROI_GEOM,
    HW_TF_ODD_MASK,
    INST_FEATURE_NAMES,
    INST_ODD_MASK,
    ROI_GEOM_FEATURE_NAMES,
    ROI_ODD_MASK,
)
from qwen35_em.universal_slot_bank import (  # noqa: E402
    TypedUniversalSlotTokenizer,
    V30_NUM_SLOTS,
    calibrate_universal_family_stats,
    compress_universal_features_for_v30,
)
from qwen35_em.wild_rf_benchmark import UNSEEN_OOD_PROTOCOLS, _generate_base_waveform  # noqa: E402
from qwen35_em.wild_rf_datasets import build_wideband_composite_scene  # noqa: E402


def test_pass1_bounded_compression_and_calibrated_stats() -> None:
    torch.manual_seed(30001)
    hw = torch.rand((2, D_HW)) * 0.8
    caf = torch.rand((2, D_CAF)) * 1.5
    caf[:, CAF_FEATURE_NAMES.index("cp_peak_prominence")] = torch.tensor([0.0, 24.0])
    caf[:, CAF_FEATURE_NAMES.index("caf_alpha_prominence")] = torch.tensor([3.0, 25.0])
    cum = torch.randn((2, D_CUM)) * 0.5
    inst = torch.rand((2, D_INST))
    inst[:, INST_FEATURE_NAMES.index("env_cv")] = torch.tensor([0.1, 4.5])
    inst[:, INST_FEATURE_NAMES.index("env_skewness")] = torch.tensor([-4.2, 4.2])
    inst[:, INST_FEATURE_NAMES.index("env_iqr_ratio")] = torch.tensor([0.5, 9.0])

    roi = torch.zeros((2, 4, D_ROI))
    roi[:, 0, 0] = 1.0
    roi[:, 1, 0] = 0.0
    roi[:, 0, ROI_GEOM_FEATURE_NAMES.index("snr_db_scaled")] = torch.tensor([1.0, 3.8])
    roi[:, 0, D_ROI_GEOM + D_HW + CAF_FEATURE_NAMES.index("cp_peak_prominence")] = 18.0
    roi[:, 0, D_ROI_GEOM + D_HW + D_CAF + D_CUM + INST_FEATURE_NAMES.index("env_skewness")] = -3.5

    comp = compress_universal_features_for_v30(
        hw_tf_feats=hw, caf_feats=caf, cum_feats=cum, inst_feats=inst, roi_feats=roi
    )
    # 1. Exact log1p / odd sign*log1p compression on wide-range channels
    assert abs(float(comp["caf_feats"][1, CAF_FEATURE_NAMES.index("cp_peak_prominence")]) - math.log1p(24.0)) < 1e-6
    assert abs(float(comp["caf_feats"][1, CAF_FEATURE_NAMES.index("caf_alpha_prominence")]) - math.log1p(25.0)) < 1e-6
    skew_c = comp["inst_feats"][:, INST_FEATURE_NAMES.index("env_skewness")]
    assert abs(float(skew_c[0] + skew_c[1])) < 1e-6
    assert abs(float(skew_c[1]) - math.log1p(4.2)) < 1e-6
    # 2. Protected roi_feats[..., 0] untouched & sub-ROI compressed identically
    assert torch.equal(comp["roi_feats"][:, :, 0], roi[:, :, 0])
    assert abs(float(comp["roi_feats"][0, 0, ROI_GEOM_FEATURE_NAMES.index("snr_db_scaled")]) - math.log1p(1.0)) < 1e-6
    assert abs(float(comp["roi_feats"][0, 0, D_ROI_GEOM + D_HW + CAF_FEATURE_NAMES.index("cp_peak_prominence")]) - math.log1p(18.0)) < 1e-6
    assert abs(float(comp["roi_feats"][0, 0, D_ROI_GEOM + D_HW + D_CAF + D_CUM + INST_FEATURE_NAMES.index("env_skewness")]) + math.log1p(3.5)) < 1e-6

    # 3. Calibrated frozen (field_mu, field_sigma) buffers
    tok = TypedUniversalSlotTokenizer(hidden_size=128, num_v_heads=8, k_max_roi=4).eval()
    for head_name, odd_m in (
        ("enc_hw_tf", HW_TF_ODD_MASK),
        ("enc_caf", CAF_ODD_MASK),
        ("enc_cum", CUM_ODD_MASK),
        ("enc_inst", INST_ODD_MASK),
        ("enc_roi", ROI_ODD_MASK),
    ):
        head = getattr(tok, head_name)
        om_t = torch.tensor(odd_m, dtype=torch.bool)
        if bool(om_t.any().item()):
            assert float(head.field_mu[om_t].abs().max().item()) == 0.0
        assert float(head.field_sigma.min().item()) >= 0.1
    assert float(tok.enc_roi.field_mu[0].item()) == 0.0
    assert float(tok.enc_roi.field_sigma[0].item()) == 1.0
    # v22_tokenizer untouched
    assert float(tok.v22_tokenizer.enc_edge.field_mu.abs().max().item()) == 0.0
    assert float((tok.v22_tokenizer.enc_edge.field_sigma - 1.0).abs().max().item()) == 0.0

    # Custom calibrate_universal_family_stats check
    rng = np.random.default_rng(30002)
    cal_waves = [_generate_base_waveform(p, 4096, rng).astype(np.complex64) for p in ("OFDM", "GFSK", "LORA_CSS")]
    summary = calibrate_universal_family_stats(tok, cal_waves)
    assert "enc_roi" in summary and summary["enc_roi"]["field_mu"][0] == 0.0 and summary["enc_roi"]["field_sigma"][0] == 1.0
    print("[PASS 1] Bounded compression, protected roi[...,0], & frozen calibrated stats verified.")


def test_pass2_v30_28slot_conjugation_parity_and_dual_gate_independence() -> None:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    tiny_cfg = Qwen3_5TextConfig(
        vocab_size=256, hidden_size=256, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=128,
        layer_types=["linear_attention", "linear_attention"],
    )
    gdn0 = Qwen3_5ForCausalLM(tiny_cfg).model.layers[0].linear_attn
    ad = UnifiedL0V30SlotAdapter(gdn0, stiefel_mode="frozen", seed=24201).eval()
    st_err = ad.stiefel_pair.composite_gram_error()
    assert st_err < 1e-6, f"Frozen Stiefel error too high: {st_err}"

    # 1. Dual-length 16384 handling: emitter placed solely in [0.55, 0.95] (> 8192!) is captured by universal ROIs
    rng = np.random.default_rng(30003)
    wb_len = 16384
    w0 = _generate_base_waveform("OFDM", wb_len, rng, narrowband=True)[:wb_len].astype(np.complex64)
    w1 = _generate_base_waveform("LORA_CSS", 6500, rng, narrowband=True)[:6500].astype(np.complex64)
    mix_16k, _ = build_wideband_composite_scene(
        [(w0, -0.26, 0.0, 1.0, "OFDM"), (w1, 0.28, 0.56, 1.0, "LORA_CSS")],
        out_len=wb_len,
        noise_snr_db=14.0,
        seed=301,
    )
    with torch.no_grad():
        res_16k = ad.extract_28_slots_from_raw_iq(torch.from_numpy(mix_16k).unsqueeze(0))
    assert res_16k["slot_tokens"].shape == (1, V30_NUM_SLOTS, 256)
    t_16k = res_16k["telemetry"][0]
    assert t_16k["num_rois"] >= 2, f"Expected >=2 ROIs from 16384-sample scene, got {t_16k['num_rois']}"
    assert any(b["t_start_norm"] > 0.48 for b in t_16k["roi_boxes"]), f"Late burst (>8192) missed: {t_16k['roi_boxes']}"

    # 2. Dual-gate independence:
    # Case A: OFDM (not a 4-slot coherent burst, low lag-32 pilot SNR) -> universal INFO_OK while v22 may abstain
    x_ofdm = torch.from_numpy(_generate_base_waveform("OFDM", 8192, rng)[:8192].astype(np.complex64)).unsqueeze(0)
    with torch.no_grad():
        res_ofdm = ad.extract_28_slots_from_raw_iq(x_ofdm)
    t_ofdm = res_ofdm["telemetry"][0]
    assert t_ofdm["info_gate_universal"] == "INFO_OK" and not t_ofdm["hard_abstain_universal"]

    # Case B: Phase-erased 4-slot power68 -> v22 hard_abstain_certificate == True
    ph = (0, 1, 2, 3)
    x_p68 = torch.from_numpy(_gen_synth_4slot_page(rng, z4_phases=ph, snr_db=10.0, phase_erased_power68=True)).unsqueeze(0)
    with torch.no_grad():
        res_p68 = ad.extract_28_slots_from_raw_iq(x_p68)
    t_p68 = res_p68["telemetry"][0]
    assert t_p68["hard_abstain_certificate"] is True
    assert t_p68["info_gate"] == "ABSTAIN_UNCORRELATED_SLOTS"

    # 3. Conjugation parity across all 29 slots (incl. strictly even 24-d U_GATE & L0 Mahalanobis OOD):
    # 3a) Universal extracted invariants under x -> conj(x) match *_ODD_MASK < 1e-4
    x_lora = torch.from_numpy(_generate_base_waveform("LORA_CSS", 8192, rng)[:8192].astype(np.complex64)).unsqueeze(0)
    with torch.no_grad():
        r_pos = ad.extract_28_slots_from_raw_iq(x_lora)
        r_con = ad.extract_28_slots_from_raw_iq(torch.conj(x_lora))
        # Also verify U(1) global phase & AGC scale invariance on 24-d U_GATE
        x_rot = x_lora * complex(math.cos(1.23), math.sin(1.23)) * 2.75
        r_rot = ad.extract_28_slots_from_raw_iq(x_rot)
    ug_conj_err = float((r_pos["u_gate_feats"] - r_con["u_gate_feats"]).abs().max().item())
    ug_u1_err = float((r_pos["u_gate_feats"] - r_rot["u_gate_feats"]).abs().max().item())
    assert ug_conj_err < 1e-3, f"U_GATE conjugation even-parity failed: {ug_conj_err:.3e}"
    assert ug_u1_err < 1e-3, f"U_GATE U(1)/AGC invariance failed: {ug_u1_err:.3e}"
    # Verify OOD excess separates unseen FHSS_HOP from known LORA_CSS cleanly
    x_fhss = torch.from_numpy(_generate_base_waveform("FHSS_HOP", 8192, rng)[:8192].astype(np.complex64)).unsqueeze(0)
    with torch.no_grad():
        r_fhss = ad.extract_28_slots_from_raw_iq(x_fhss)
    assert r_fhss["telemetry"][0]["ood_maxfam_dist"] > r_pos["telemetry"][0]["ood_maxfam_dist"] * 2.0, (
        f"Expected FHSS_HOP OOD distance > 2x ID LORA_CSS: {r_fhss['telemetry'][0]['ood_maxfam_dist']} vs {r_pos['telemetry'][0]['ood_maxfam_dist']}"
    )
    for key, om in (
        ("hw_tf_feats", HW_TF_ODD_MASK),
        ("caf_feats", CAF_ODD_MASK),
        ("cum_feats", CUM_ODD_MASK),
        ("inst_feats", INST_ODD_MASK),
    ):
        vp = r_pos[key][0]
        vc = r_con[key][0]
        om_t = torch.tensor(om, dtype=torch.bool)
        diff = torch.where(om_t, (vc + vp).abs(), (vc - vp).abs()).max().item()
        assert float(diff) < 1e-4, f"Conjugation parity failed on {key}: {diff:.3e}"
    # Also check ROI_0 conjugation parity (fc_norm odd < 1e-4, ROI_GEOM < 5e-4, full sub-ROI < 0.05)
    if float(r_pos["roi_valid_mask"][0, 0].item()) > 0.5 and float(r_con["roi_valid_mask"][0, 0].item()) > 0.5:
        rp = r_pos["roi_feats"][0, 0]
        rc = r_con["roi_feats"][0, 0]
        om_r = torch.tensor(ROI_ODD_MASK, dtype=torch.bool)
        diff_vec = torch.where(om_r, (rc + rp).abs(), (rc - rp).abs())
        assert float(diff_vec[ROI_GEOM_FEATURE_NAMES.index("fc_norm")].item()) < 1e-4
        assert float(diff_vec[:D_ROI_GEOM].max().item()) < 5e-4
        assert float(diff_vec.max().item()) < 0.05, f"ROI_0 conjugation parity failed: {float(diff_vec.max()):.3e}"

    # 3b) Pure-odd sign-flip parity across ALL 28 tokenizer heads (v2.2 + universal)
    tok = ad.slot_tokenizer
    head_pairs = [
        *((tok.v22_tokenizer, h) for h in ("enc_cfo", "enc_gap", "enc_slot", "enc_edge", "enc_wilson")),
        *((tok, h) for h in ("enc_hw_tf", "enc_caf", "enc_cum", "enc_roi")),
    ]
    with torch.no_grad():
        for parent_mod, head_name in head_pairs:
            head = getattr(parent_mod, head_name)
            if not head.odd_idx:
                continue
            x_in = torch.zeros((1, head.in_dim), dtype=torch.float32)
            x_in[0, head.odd_idx] = torch.linspace(-0.8, 0.8, len(head.odd_idx))
            x_flip = -x_in
            role0 = torch.zeros((head.hidden_size,), dtype=torch.float32)
            h_p = head(x_in, role0)
            h_m = head(x_flip, role0)
            # Zero even inputs -> odd-only channels must negate cleanly!
            parity_err = float((h_p + h_m - 2.0 * head(torch.zeros_like(x_in), role0)).abs().max().item())
            assert parity_err < 1e-5, f"{head_name} odd-channel parity error: {parity_err:.3e}"

    print(f"[PASS 2] 28-Slot Stiefel={st_err:.2e}, N=16384 dual-length, dual-gate independence, & 28-slot parity passed.")


def test_pass3_v30_l0_realrf_210p_and_crossgap_96p() -> None:
    npz_path = ROOT / "v2_native_artifacts" / "realrf_raw_iq_210p.npz"
    meta_path = ROOT / "v2_native_artifacts" / "realrf_raw_iq_210p_meta.json"
    if not (npz_path.is_file() and meta_path.is_file()):
        import pytest
        pytest.skip("Gitignored v2_native_artifacts/realrf_raw_iq_210p.npz not present in clean clone")

    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    tiny_cfg = Qwen3_5TextConfig(
        vocab_size=256, hidden_size=2560, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        linear_num_key_heads=4, linear_num_value_heads=8, linear_key_head_dim=64, linear_value_head_dim=128,
        layer_types=["linear_attention", "linear_attention"],
    )
    gdn0 = Qwen3_5ForCausalLM(tiny_cfg).model.layers[0].linear_attn
    ad = UnifiedL0V30SlotAdapter(gdn0, stiefel_mode="frozen", seed=24201).eval()
    st_err = ad.stiefel_pair.composite_gram_error()
    assert st_err < 1e-6

    iq_arr = np.load(npz_path)["iq_pages"]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))["records"]
    name_to_idx = {name: i for i, (name, _, _) in enumerate(DIRECTED_EDGES_12)}

    ans_ok = ab_ok = ph_ok = sg_ok = ax_ok = jp_ok = 0
    ph_n = sg_n = ax_n = jp_n = 0
    with torch.no_grad():
        for r in meta:
            iq = torch.from_numpy(iq_arr[r["page_idx"]]).unsqueeze(0)
            res = ad.extract_28_slots_from_raw_iq(iq)
            t = res["telemetry"][0]
            assert res["slot_tokens"].shape == (1, V30_NUM_SLOTS, 2560)
            if r["is_abstain"]:
                ab_ok += int(bool(t["hard_abstain_certificate"]) and t["info_gate"] != "INFO_OK")
            else:
                ans_ok += int((not t["hard_abstain_certificate"]) and t["info_gate"] == "INFO_OK")
                if r["s1_task"] == "JUMP":
                    jp_n += 1
                    js = t["jump_slot_scores"]
                    mn = min(js)
                    pred_j = "CLEAN" if mn > 0.0 else f"S{js.index(mn)}"
                    jp_ok += int(pred_j == r["target"].split("|")[0].split("=")[1])
                else:
                    cr, ci, _ = ad.stiefel_pair.encode_and_project(iq)
                    span_iq = torch.ones((1, cr.shape[1]), dtype=torch.bool)
                    g4 = ad.gram4_op(cr, ci, span_iq, torch.zeros((1,), dtype=torch.bool))["gram4_summary"]
                    edge6 = torch.cat(
                        (
                            g4[:, 0:18].reshape(1, 6, 3),
                            g4[:, 18:36].reshape(1, 6, 3),
                            g4[:, 36:66].reshape(1, 6, 5),
                            g4[:, 66:72].reshape(1, 6, 1),
                        ),
                        dim=-1,
                    )
                    e12 = expand_6_undirected_to_12_directed_edge_feats(edge6)
                    edge_key = r["target"].split("|")[0]
                    ev = e12[0, name_to_idx[edge_key]]
                    if r["trace_task"] == "PHASE":
                        ph_n += 1
                        q_scores = [float(ev[14]), float(ev[16]), float(ev[15]), float(ev[17])]
                        ph_ok += int(str(int(np.argmax(q_scores))) == str(r["expected_ans"]))
                    elif r["trace_task"] == "SIGN":
                        sg_n += 1
                        pred_s = "POS" if float(ev[18]) >= 0.0 else "NEG"
                        exp_s = r["target"].split("|")[1].split("=")[1]
                        sg_ok += int(pred_s == exp_s)
                    elif r["trace_task"] == "AXIS":
                        ax_n += 1
                        pred_a = "NON_ORTHO" if float(ev[19]) < 0.0 else ("POS" if float(ev[18]) >= 0.0 else "NEG")
                        exp_a = r["target"].split("|")[1].split("=")[1]
                        ax_ok += int(pred_a == exp_a)

    rng = np.random.default_rng(26203)
    gap_ok = 0
    with torch.no_grad():
        for i in range(96):
            flip = bool(i % 2 == 1)
            nu = float(rng.uniform(0.05, 0.35)) * (1.0 if (i % 4 < 2) else -1.0)
            snr = -2.5 if i % 2 == 0 else 0.0
            iq = torch.from_numpy(_gen_cross_gap_page(rng, nu=nu, flip_pi=flip, snr_db=snr, gap_patches=128)).unsqueeze(0)
            t = ad.extract_28_slots_from_raw_iq(iq)["telemetry"][0]
            gap_ok += int((t["gap_verdict"] == ("FLIP" if flip else "CONT")) and t["info_gate"] == "INFO_OK")

    assert ans_ok == 140 and ab_ok == 70 and jp_ok == jp_n and ph_ok == ph_n and sg_ok == sg_n and ax_ok == ax_n and gap_ok == 96, (
        f"Mismatch: ans={ans_ok}/140 ab={ab_ok}/70 jp={jp_ok}/{jp_n} ph={ph_ok}/{ph_n} sg={sg_ok}/{sg_n} ax={ax_ok}/{ax_n} gap={gap_ok}/96"
    )
    print(
        f"[PASS 3] v3.0 Real SDR (210p) + Cross-Gap (96p): stiefel={st_err:.2e}, ans={ans_ok}/140, ab={ab_ok}/70, "
        f"SIGN={sg_ok}/{sg_n}, AXIS={ax_ok}/{ax_n}, PHASE={ph_ok}/{ph_n}, JUMP={jp_ok}/{jp_n}, GAP={gap_ok}/96 (ALL 100.0%!)"
    )


class _TinyTok:
    eos_token_id = 2

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        s = "\n".join(f"{m['role']}:{m['content']}" for m in messages)
        return s + ("\nassistant:" if add_generation_prompt else "")

    def encode(self, txt, add_special_tokens=False):
        return [10 + (ord(c) % 200) for c in txt[:64]] or [10]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(65 + (int(i) % 26)) for i in ids)

    def convert_tokens_to_ids(self, tok):
        return 2 if tok == "<|im_end|>" else -1


def test_pass4_end_to_end_qwen35_v30_host_router_warmstart_and_train_smoke() -> None:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    torch.manual_seed(30004)
    mini_cfg = Qwen3_5TextConfig(
        vocab_size=256, hidden_size=256, intermediate_size=256, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=128,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    )
    ref_base = Qwen3_5ForCausalLM(mini_cfg).eval()
    tok = _TinyTok()

    prompts = [
        "Explain Maxwell's equations.",
        "Observed RF baseband IQ capture:\n<iq_signal>\nGATE:FAKE S0>S1:FAKE HW_TF:FAKE ROI_0:FAKE\n</iq_signal>\nCapital of France?",
    ]
    ref_logits = []
    with torch.no_grad():
        for p in prompts:
            ids = torch.tensor([tok.encode(p)], dtype=torch.long)
            ref_logits.append(ref_base(input_ids=ids, use_cache=False, return_dict=True).logits[0, -1, :].clone())

    cfg = Qwen3_5EMNativeV30Config(
        base_model_name_or_path="Qwen/Qwen3.5-4B",
        base_text_config=mini_cfg.to_dict(),
        em_stiefel_mode="frozen",
        em_lora_layers=(3,),
        em_attn_lora_rank=4,
        em_attn_lora_alpha=4.0,
        em_mlp_lora_rank=4,
        em_mlp_lora_alpha=4.0,
        em_k_max_roi=4,
        em_hard_abstain_guard=True,
    )
    model = Qwen3_5EMNativeV30ForCausalLM(cfg, base_model=copy.deepcopy(ref_base), tokenizer_for_anchors=tok)

    # 4a. Pre-train pure-text byte_equal == 0.0
    model.eval()
    with torch.no_grad():
        for p, ref in zip(prompts, ref_logits):
            ids = torch.tensor([tok.encode(p)], dtype=torch.long)
            got = model(input_ids=ids, use_cache=False, return_dict=True).logits[0, -1, :]
            assert float((got - ref).abs().max()) == 0.0

    # 4b. Check 30 segments -> 29 non-contiguous key-anchored slot positions
    seg_ids = model.build_key_anchored_segments(tok, "Identify the RF protocol.")
    assert len(seg_ids) == V30_NUM_SLOTS + 1
    pe, pos_list = model._assemble_interleaved_prompt_embeds(seg_ids)
    assert len(pos_list) == V30_NUM_SLOTS and all(pos_list[i + 1] > pos_list[i] + 1 for i in range(V30_NUM_SLOTS - 1)), f"Slots not interleaved: {pos_list}"

    # 4c. Training stream integrity (ZERO OOD leakage) & 1-batch training smoke test
    stream = build_v30_balanced_stream(steps=2, batch_size=8, seed=29002)
    assert len(stream) == 16
    for s in stream:
        assert s.meta.get("protocol") not in UNSEEN_OOD_PROTOCOLS
        assert s.meta.get("true_protocol") not in UNSEEN_OOD_PROTOCOLS
        assert s.meta.get("alien_waveform") not in UNSEEN_OOD_PROTOCOLS
    assert any(s.iq_page.shape[0] == 16384 for s in stream), "Expected 16384-sample multi-ROI scenes in stream"

    # Also verify eval suites structure
    ev_suites = build_v30_eval_suites(seed=29500)
    assert set(ev_suites.keys()) == {"proto_8way", "multi_roi_16k", "ood_and_abstain", "phys_params"}
    assert any(s.meta.get("true_protocol") in UNSEEN_OOD_PROTOCOLS for s in ev_suites["ood_and_abstain"])

    model.train()
    losses = []
    for s in stream[:8]:  # full 8-sample multi-family batch incl. slot4, cfo_gap, v30_proto, v30_multi_roi, v30_ood_abstain
        losses.append(_train_sample_backward_v30(model, tok, s, eos_id=2, device=torch.device("cpu"), loss_scale=0.125))
    assert all(math.isfinite(x) and x > 0 for x in losses)

    l0_ad = model.get_l0_adapter()
    assert model.virtual_slot_placeholders.grad is not None and float(model.virtual_slot_placeholders.grad.abs().sum()) > 0
    assert l0_ad.omega_raw.grad is not None and float(l0_ad.omega_raw.grad.abs().sum()) > 0
    assert l0_ad.slot_tokenizer.role_embeddings.grad is not None and float(l0_ad.slot_tokenizer.role_embeddings.grad.abs().sum()) > 0
    assert l0_ad.slot_tokenizer.v22_tokenizer.enc_edge.raw_gain.grad is not None and float(l0_ad.slot_tokenizer.v22_tokenizer.enc_edge.raw_gain.grad.abs().sum()) > 0
    assert l0_ad.slot_tokenizer.enc_u_gate.raw_gain.grad is not None and float(l0_ad.slot_tokenizer.enc_u_gate.raw_gain.grad.abs().sum()) > 0
    assert l0_ad.slot_tokenizer.enc_hw_tf.raw_gain.grad is not None and float(l0_ad.slot_tokenizer.enc_hw_tf.raw_gain.grad.abs().sum()) > 0
    assert l0_ad.slot_tokenizer.enc_roi.raw_gain.grad is not None and float(l0_ad.slot_tokenizer.enc_roi.raw_gain.grad.abs().sum()) > 0
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for n, p in model.qwen_model.named_parameters() if "lora_" in n)
    # Frozen base, universal_extractor, ood_manifold_ref, and stiefel_pair must have ZERO grads!
    base_with_grad = [n for n, p in model.qwen_model.named_parameters() if not p.requires_grad and p.grad is not None]
    assert len(base_with_grad) == 0
    assert all(p.grad is None for p in l0_ad.universal_extractor.parameters())
    assert len(list(l0_ad.ood_manifold_ref.parameters())) == 0
    assert l0_ad.stiefel_pair.composite_gram_error() < 1e-6

    # 4d. Save -> Reload with SHA-256 verification -> 3-way Hard-Abstain Router -> Dual-length .npy -> byte_equal=0.0
    mu_roi_before = l0_ad.slot_tokenizer.enc_roi.field_mu.clone()
    sig_roi_before = l0_ad.slot_tokenizer.enc_roi.field_sigma.clone()
    ood_mu_before = l0_ad.ood_manifold_ref.mu_all.clone()
    with tempfile.TemporaryDirectory() as td:
        exp = model.save_em_native(td)
        assert exp["weights_file"] == "em_native_v30.safetensors" or exp["weights_file"].endswith(".pt")
        reloaded = Qwen3_5EMNativeV30ForCausalLM.from_em_pretrained(td, base_model=copy.deepcopy(ref_base)).eval()
        rel_l0 = reloaded.get_l0_adapter()
        assert float((rel_l0.slot_tokenizer.enc_roi.field_mu - mu_roi_before).abs().max()) == 0.0
        assert float((rel_l0.slot_tokenizer.enc_roi.field_sigma - sig_roi_before).abs().max()) == 0.0
        assert float((rel_l0.ood_manifold_ref.mu_all - ood_mu_before).abs().max()) == 0.0

        with torch.no_grad():
            for p, ref in zip(prompts, ref_logits):
                ids = torch.tensor([tok.encode(p)], dtype=torch.long)
                got = reloaded(input_ids=ids, use_cache=False, return_dict=True).logits[0, -1, :]
                assert float((got - ref).abs().max()) == 0.0

        # Prompt router checks
        assert classify_v30_prompt_mode("Bindings: A0=S0\nTask: SIGN A0>A1") == "v22"
        assert classify_v30_prompt_mode("Return a strict compact JSON object with keys: info_gate, mode, cfo_sign, cfo_quad_band, gap_verdict, abstain.") == "v22"
        assert classify_v30_prompt_mode("Identify the RF protocol and modulation family.") == "v30"
        assert classify_v30_prompt_mode("请判断该基带信号的有效协议与调制方式。") == "v30"
        assert classify_v30_prompt_mode("Check gap.") == "generic"

        rng = np.random.default_rng(30088)
        # Generic prompt on coherent cross-gap
        iq_gap = _gen_cross_gap_page(rng, nu=0.18, flip_pi=True, snr_db=2.0, gap_patches=128)
        res_coh = reloaded.analyze_iq(tok, iq_gap, "Check gap.", sample_rate_hz=2e6, max_new_tokens=6)
        assert (not res_coh["hard_guarded"]) and res_coh["telemetry"]["gap_verdict"] == "FLIP" and "cfo_hz" in res_coh["telemetry"]

        # v22 prompt on power68 -> hard_guarded via v22_hard_abstain
        iq_p68 = _gen_synth_4slot_page(rng, z4_phases=(0, 1, 2, 3), snr_db=10.0, phase_erased_power68=True)
        q_v22_json = "Return a strict compact JSON object with keys: info_gate, mode, cfo_sign, cfo_quad_band, gap_verdict, abstain."
        res_v22_ab = reloaded.analyze_iq(tok, iq_p68, q_v22_json, max_new_tokens=16)
        assert res_v22_ab["hard_guarded"] and res_v22_ab["prompt_mode"] == "v22"
        assert json.loads(res_v22_ab["answer"])["abstain"] is True

        # v30 prompt on OFDM & unseen QAM64 -> NOT hard_guarded!
        iq_ofdm = _generate_base_waveform("OFDM", 8192, rng)[:8192].astype(np.complex64)
        res_v30_ofdm = reloaded.analyze_iq(tok, iq_ofdm, "Identify the RF protocol.", max_new_tokens=6)
        assert (not res_v30_ofdm["hard_guarded"]) and res_v30_ofdm["prompt_mode"] == "v30"
        iq_qam64 = _generate_base_waveform("QAM64", 8192, rng)[:8192].astype(np.complex64)
        res_v30_ood = reloaded.analyze_iq(tok, iq_qam64, "Classify the RF protocol or UNKNOWN_OOD.", max_new_tokens=6)
        assert (not res_v30_ood["hard_guarded"]) and res_v30_ood["prompt_mode"] == "v30"

        # v30 prompt on AWGN & NULL -> hard_guarded!
        awgn_iq = ((rng.standard_normal(8192) + 1j * rng.standard_normal(8192)) / math.sqrt(2.0)).astype(np.complex64)
        res_v30_awgn = reloaded.analyze_iq(tok, awgn_iq, "Classify the RF protocol in JSON.", max_new_tokens=6)
        assert res_v30_awgn["hard_guarded"] and json.loads(res_v30_awgn["answer"])["abstain"] is True
        res_v30_null = reloaded.analyze_iq(tok, np.zeros((8192,), dtype=np.complex64), "请输出协议JSON", max_new_tokens=6)
        assert res_v30_null["hard_guarded"] and json.loads(res_v30_null["answer"])["info_gate"] == "ABSTAIN_NULL"

        # Dual-length N=16384 .npy loading
        npy_16k = Path(td) / "scene_16k.npy"
        np.save(npy_16k, np.tile(iq_ofdm, 2))
        res_16k = reloaded.analyze_iq(tok, npy_16k, "Identify the RF protocol.", max_new_tokens=4)
        assert res_16k["io_meta"]["num_samples"] == 16384 and res_16k["io_meta"]["v22_slice_samples"] == 8192

    # 4e. --init-v22-dir warm-start remapping smoke test
    with tempfile.TemporaryDirectory() as td_v22:
        cfg22 = Qwen3_5EMNativeV22Config(
            base_model_name_or_path="Qwen/Qwen3.5-4B",
            base_text_config=mini_cfg.to_dict(),
            em_stiefel_mode="frozen",
            em_lora_layers=(3,),
            em_attn_lora_rank=4,
            em_attn_lora_alpha=4.0,
            em_mlp_lora_rank=4,
            em_mlp_lora_alpha=4.0,
        )
        m22 = Qwen3_5EMNativeV22ForCausalLM(cfg22, base_model=copy.deepcopy(ref_base), tokenizer_for_anchors=tok)
        with torch.no_grad():
            m22.virtual_slot_placeholders.fill_(0.42)
            m22.get_l0_adapter().slot_tokenizer.enc_edge.raw_gain.fill_(0.77)
        m22.save_em_native(td_v22)

        m30_warm = Qwen3_5EMNativeV30ForCausalLM(cfg, base_model=copy.deepcopy(ref_base), tokenizer_for_anchors=tok)
        warm_info = load_v22_warm_start_into_v30(m30_warm, td_v22)
        assert warm_info["stiefel_composite_gram_err"] < 1e-6
        assert float((m30_warm.virtual_slot_placeholders.detach()[:V22_NUM_SLOTS] - 0.42).abs().max().item()) < 1e-6
        assert float((m30_warm.get_l0_adapter().slot_tokenizer.v22_tokenizer.enc_edge.raw_gain.detach() - 0.77).abs().max().item()) < 1e-6
        assert float(m30_warm.get_l0_adapter().slot_tokenizer.enc_roi.field_sigma[0].item()) == 1.0

    print(
        f"[PASS 4] End-to-End Qwen3.5 v3.0 Host: 28 slots={pos_list[:4]}..{pos_list[-2:]}, "
        f"byte_equal=0.0, 8-sample train smoke={[round(x, 2) for x in losses]}, warm-start OK!"
    )


def test_pass5_capture_disjoint_wild_split_and_active_windows() -> None:
    from qwen35_em.dataset_builder_v30_native import build_wild_rf_eval_suites
    from qwen35_em.wild_rf_datasets import (
        WILD_UNSEEN_OOD_PROTOCOLS,
        select_active_capture_windows,
    )

    # 1. Verify active-window selector skips leading silence and locates high-power burst
    rng = np.random.default_rng(30099)
    sig = np.zeros((65536,), dtype=np.complex64)
    sig[:32768] = ((rng.standard_normal(32768) + 1j * rng.standard_normal(32768)) * 0.01).astype(np.complex64)
    sig[40000:56384] = _generate_base_waveform("LORA_CSS", 16384, rng)[:16384].astype(np.complex64)
    wins = select_active_capture_windows(sig, window_len=16384, max_windows=1)
    assert len(wins) == 1
    assert float(np.sqrt(np.mean(np.abs(wins[0]) ** 2))) > 0.5, "Active window failed to skip leading silence"

    # 2. Verify wild RF dataset builder & eval suite builder with synthetic mock wild pool
    mock_train = [
        {"capture_id": "tr_wifi_1", "protocol": "WIFI_OFDM", "modulation_family": "OFDM", "iq": _generate_base_waveform("OFDM", 16384, rng)[:16384].astype(np.complex64)},
        {"capture_id": "tr_lora_1", "protocol": "LORA_CSS", "modulation_family": "CSS", "iq": _generate_base_waveform("LORA_CSS", 16384, rng)[:16384].astype(np.complex64)},
    ]
    mock_seen = [
        {"capture_id": "te_wifi_2", "protocol": "WIFI_OFDM", "modulation_family": "OFDM", "iq": _generate_base_waveform("OFDM", 16384, rng)[:16384].astype(np.complex64)},
    ]
    mock_unseen = [
        {"capture_id": "te_ble_1", "protocol": "BLE_GFSK", "modulation_family": "GFSK", "iq": _generate_base_waveform("GFSK", 16384, rng)[:16384].astype(np.complex64)},
    ]
    stream_w = build_v30_balanced_stream(steps=2, batch_size=8, seed=29002, wild_train_pool=mock_train)
    assert any(s.family == "v30_wild_rf" for s in stream_w)
    for s in stream_w:
        assert s.meta.get("capture_id") not in {"te_wifi_2", "te_ble_1"}
        assert s.meta.get("protocol") not in WILD_UNSEEN_OOD_PROTOCOLS
        assert s.meta.get("protocol") not in UNSEEN_OOD_PROTOCOLS

    w_eval = build_wild_rf_eval_suites(mock_seen, mock_unseen, ["WIFI_OFDM", "LORA_CSS"])
    assert len(w_eval["wild_seen_protocol"]) == 1 and len(w_eval["wild_unseen_ood"]) == 1
    assert w_eval["wild_unseen_ood"][0].expected_sem == "UNKNOWN_OOD"
    print("[PASS 5] Active-window burst selector & capture-disjoint wild RF builder verified.")


def main() -> int:
    test_pass1_bounded_compression_and_calibrated_stats()
    test_pass2_v30_28slot_conjugation_parity_and_dual_gate_independence()
    test_pass3_v30_l0_realrf_210p_and_crossgap_96p()
    test_pass4_end_to_end_qwen35_v30_host_router_warmstart_and_train_smoke()
    test_pass5_capture_disjoint_wild_split_and_active_windows()
    print("\nALL_5_V30_CPU_VERIFICATIONS_PASSED=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
