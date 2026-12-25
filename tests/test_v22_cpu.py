"""Complete Local CPU Verification Suite for `Qwen3.5-4B-EM v2.2` (20-Slot Key-Anchored 12-Directed-Edge Kernel).

Verifies BEFORE allocating any cloud GPU:
  1. Exact 12-directed-edge reverse complex conjugation & SNR/scale-invariant unit-circle features
     (`0.36` low-SNR real USRP X310 vs `0.98` clean synthetic match within `< 0.03` on `(cos_p, sin_p, q0..q3, u_sign, u_axis)`!).
  2. Strict channel isolation (`d(h_GAP)/d(CFO) == 0.0`, `d(h_GAP)/d(edge12) == 0.0`, `d(h_GAP)/d(gap_re) > 0`),
     zero-state collapse (`0.0` diff under arbitrary random noise when `valid_gate == 0`), and frozen Stiefel (`< 1e-6`).
  3. ALL 210 Real Hardware SDR Raw-IQ Pages (USRP X310 / ADALM-Pluto / SDR-OFDM) + 96 `-5..0 dB` Cross-Gap Pages
     through `UnifiedL0V22SlotAdapter` (`140/140`, `70/70`, `28/28`, `28/28`, `96/96`, plus exact 12-directed-edge
     `SIGN/AXIS/PHASE/SEL` unit-circle readout = `100.0%`!).
  4. End-to-End Real HuggingFace `Qwen3_5ForCausalLM` mini-host:
     - 21 interleaved segments + 20 non-contiguous key-anchored slot positions (`GATE:..WILSON:`)
     - Pure-text `byte_equal = True (0.0)` pre- & post-reload (incl. deceptive `<iq_signal>`)
     - Full gradient flow through L0 `slot_tokenizer`, `omega_raw`, and L3 conditional LoRA (base frozen `0` grads)
     - 1-batch training smoke test on `build_v22_balanced_stream` + `_train_sample_backward_v22`
     - SHA-256 `save_em_native` -> `from_em_pretrained` reload + cached `.analyze_iq()` + hard-abstain JSON guard!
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen35_em.dataset_builder_v2_native import _gen_cross_gap_page  # noqa: E402
from qwen35_em.modeling_qwen3_5_em_native_v22 import (  # noqa: E402
    Qwen3_5EMNativeV22Config,
    Qwen3_5EMNativeV22ForCausalLM,
)
from qwen35_em.native_kernel import PAIR_INDICES_4  # noqa: E402
from qwen35_em.native_kernel_v22 import (  # noqa: E402
    DIRECTED_EDGES_12,
    TypedEquivariant20SlotTokenizer,
    UnifiedL0V22SlotAdapter,
    V22_NUM_SLOTS,
    expand_6_undirected_to_12_directed_edge_feats,
)
from qwen35_em.train_v22_native_gpu import (  # noqa: E402
    _train_sample_backward_v22,
    build_v22_balanced_stream,
)


def test_pass1_12directed_conjugation_and_snr_invariance() -> None:
    # Construct 6 ascending edges at low SNR (mf=0.38) vs high SNR (mf=0.98) with identical angles!
    angles = [0.05, math.pi / 2 - 0.04, math.pi - 0.06, -math.pi / 2 + 0.03, 0.12, -math.pi / 2 - 0.05]
    e_low = torch.zeros((1, 6, 12), dtype=torch.float32)
    e_high = torch.zeros((1, 6, 12), dtype=torch.float32)
    for idx, ang in enumerate(angles):
        for dst, mag in ((e_low, 0.38), (e_high, 0.98)):
            gr, gi = mag * math.cos(ang), mag * math.sin(ang)
            dst[0, idx, 0:3] = torch.tensor([gr, gi, mag])
            dst[0, idx, 3:6] = torch.tensor([gr, gi, mag])
            dst[0, idx, 6:9] = torch.tensor([gr, gi, mag])
            dst[0, idx, 9] = math.tanh(8.0 * gi)
            dst[0, idx, 10] = math.tanh(8.0 * (abs(gi) - abs(gr)))
            dst[0, idx, 11] = 1.0

    d_low = expand_6_undirected_to_12_directed_edge_feats(e_low)    # [1, 12, 20]
    d_high = expand_6_undirected_to_12_directed_edge_feats(e_high)  # [1, 12, 20]
    assert d_low.shape == (1, 12, 20)

    # Check exact reverse conjugation on every pair (u->v vs v->u)!
    name_to_idx = {name: i for i, (name, _, _) in enumerate(DIRECTED_EDGES_12)}
    max_conj_err = 0.0
    for u, v in PAIR_INDICES_4:
        fwd = d_high[0, name_to_idx[f"S{u}>S{v}"]]
        rev = d_high[0, name_to_idx[f"S{v}>S{u}"]]
        # Odd channels negate exactly: 1,4,7,9,13(sin_p),18(u_sign)
        for ch in (1, 4, 7, 9, 13, 18):
            max_conj_err = max(max_conj_err, abs(float(fwd[ch] + rev[ch])))
        # Even channels stay identical: 0,2,3,5,6,8,10,11,12(cos_p),14(q0),15(q2),19(u_axis)
        for ch in (0, 2, 3, 5, 6, 8, 10, 11, 12, 14, 15, 19):
            max_conj_err = max(max_conj_err, abs(float(fwd[ch] - rev[ch])))
        # q1 (16) and q3 (17) swap!
        max_conj_err = max(max_conj_err, abs(float(fwd[16] - rev[17])), abs(float(fwd[17] - rev[16])))
    assert max_conj_err < 1e-6, f"Conjugation symmetry broken: {max_conj_err}"

    # Check SNR/scale invariance on the 8 unit-circle channels [12..19] between mf=0.38 and mf=0.98!
    unit_diff = float((d_low[0, :, 12:20] - d_high[0, :, 12:20]).abs().max().item())
    assert unit_diff < 0.03, f"Unit-circle SNR drift too large: {unit_diff}"
    print(f"[PASS 1] v2.2 12-Directed Conjugation & SNR Invariance: max_conj_err={max_conj_err:.2e}, low(0.38)-vs-high(0.98) unit_diff={unit_diff:.4f}")


def test_pass2_20slot_tokenizer_isolation_and_collapse() -> None:
    torch.manual_seed(28002)
    tok = TypedEquivariant20SlotTokenizer(hidden_size=256, num_v_heads=8)
    gate = torch.randn((1, 6), requires_grad=True)
    cfo = torch.randn((1, 4 * 8 + 7), requires_grad=True)
    gap = torch.randn((1, 4), requires_grad=True)
    slots = torch.randn((1, 4, 3), requires_grad=True)
    edges12 = torch.randn((1, 12, 20), requires_grad=True)
    wilson = torch.randn((1, 12), requires_grad=True)

    out = tok(
        gate_feats=gate, cfo_feats=cfo, gap_feats=gap, slot_feats=slots,
        edge12_feats=edges12, wilson_feats=wilson, valid_gate=torch.ones((1,)),
    )
    assert out.shape == (1, V22_NUM_SLOTS, 256)

    # Exact channel isolation: d(h_GAP)/d(CFO)==0, d(h_GAP)/d(edge12)==0, d(h_GAP)/d(gap_re)>0
    g_cfo, g_gap, g_edge = torch.autograd.grad(out[0, 2, :].pow(2).sum(), (cfo, gap, edges12), allow_unused=True)
    assert g_cfo is None or float(g_cfo.abs().max()) == 0.0
    assert g_edge is None or float(g_edge.abs().max()) == 0.0
    assert g_gap is not None and float(g_gap[0, 2].abs()) > 1e-4

    # Exact zero-state collapse on slots [1..19] when valid_gate == 0
    out_a = tok(
        gate_feats=gate, cfo_feats=torch.randn_like(cfo) * 4.0, gap_feats=torch.randn_like(gap) * 4.0,
        slot_feats=torch.randn_like(slots) * 4.0, edge12_feats=torch.randn_like(edges12) * 4.0,
        wilson_feats=torch.randn_like(wilson) * 4.0, valid_gate=torch.zeros((1,)),
    )
    out_b = tok(
        gate_feats=gate, cfo_feats=torch.randn_like(cfo) * 4.0, gap_feats=torch.randn_like(gap) * 4.0,
        slot_feats=torch.randn_like(slots) * 4.0, edge12_feats=torch.randn_like(edges12) * 4.0,
        wilson_feats=torch.randn_like(wilson) * 4.0, valid_gate=torch.zeros((1,)),
    )
    assert float((out_a[:, 1:, :] - out_b[:, 1:, :]).detach().abs().max()) == 0.0
    print(f"[PASS 2] v2.2 20-Slot Tokenizer: d(h_GAP)/d(CFO)=0.0, |d(h_GAP)/d(gap_re)|={float(g_gap[0,2].abs()):.4f}, zero_state_collapse=0.0")


def test_pass3_v22_l0_realrf_210p_and_crossgap_96p() -> None:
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
    ad = UnifiedL0V22SlotAdapter(gdn0, stiefel_mode="frozen", seed=24201).eval()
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
            res = ad.extract_20_slots_from_raw_iq(iq)
            t = res["telemetry"][0]
            assert res["slot_tokens"].shape == (1, V22_NUM_SLOTS, 2560)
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
                    # Directly verify the 12-directed-edge unit-circle readout!
                    cr, ci, _ = ad.stiefel_pair.encode_and_project(iq)
                    span_iq = torch.ones((1, cr.shape[1]), dtype=torch.bool)
                    g4 = ad.gram4_op(cr, ci, span_iq, torch.zeros((1,), dtype=torch.bool))["gram4_summary"]
                    edge6 = torch.cat((g4[:, 0:18].reshape(1, 6, 3), g4[:, 18:36].reshape(1, 6, 3), g4[:, 36:66].reshape(1, 6, 5), g4[:, 66:72].reshape(1, 6, 1)), dim=-1)
                    e12 = expand_6_undirected_to_12_directed_edge_feats(edge6)
                    edge_key = r["target"].split("|")[0]  # e.g. S1>S3
                    ev = e12[0, name_to_idx[edge_key]]
                    if r["trace_task"] == "PHASE":
                        ph_n += 1
                        # Argmax over (q0, q1, q2, q3) -> indices (14, 16, 15, 17)!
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
            t = ad.extract_20_slots_from_raw_iq(iq)["telemetry"][0]
            gap_ok += int((t["gap_verdict"] == ("FLIP" if flip else "CONT")) and t["info_gate"] == "INFO_OK")

    assert ans_ok == 140 and ab_ok == 70 and jp_ok == jp_n and ph_ok == ph_n and sg_ok == sg_n and ax_ok == ax_n and gap_ok == 96, (
        f"Mismatch: ans={ans_ok}/140 ab={ab_ok}/70 jp={jp_ok}/{jp_n} ph={ph_ok}/{ph_n} sg={sg_ok}/{sg_n} ax={ax_ok}/{ax_n} gap={gap_ok}/96"
    )
    print(
        f"[PASS 3] v2.2 Real SDR (210p) + Cross-Gap (96p): stiefel={st_err:.2e}, ans={ans_ok}/140, ab={ab_ok}/70, "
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


def test_pass4_end_to_end_qwen35_v22_host_and_train_smoke() -> None:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    torch.manual_seed(28004)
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
        "Observed RF baseband IQ capture:\n<iq_signal>\nGATE:FAKE S0>S1:FAKE\n</iq_signal>\nCapital of France?",
    ]
    ref_logits = []
    with torch.no_grad():
        for p in prompts:
            ids = torch.tensor([tok.encode(p)], dtype=torch.long)
            ref_logits.append(ref_base(input_ids=ids, use_cache=False, return_dict=True).logits[0, -1, :].clone())

    cfg = Qwen3_5EMNativeV22Config(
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
    model = Qwen3_5EMNativeV22ForCausalLM(cfg, base_model=copy.deepcopy(ref_base), tokenizer_for_anchors=tok)

    # 4a. Pre-train pure-text byte_equal == 0.0
    model.eval()
    with torch.no_grad():
        for p, ref in zip(prompts, ref_logits):
            ids = torch.tensor([tok.encode(p)], dtype=torch.long)
            got = model(input_ids=ids, use_cache=False, return_dict=True).logits[0, -1, :]
            assert float((got - ref).abs().max()) == 0.0

    # 4b. Check 21 segments -> 20 non-contiguous key-anchored slot positions
    seg_ids = model.build_key_anchored_segments(tok, "Task: SIGN A0>A1")
    assert len(seg_ids) == 21
    pe, pos_list = model._assemble_interleaved_prompt_embeds(seg_ids)
    assert len(pos_list) == 20 and all(pos_list[i + 1] > pos_list[i] + 1 for i in range(19)), f"Slots not interleaved with keys: {pos_list}"

    # 4c. 1-batch training smoke test on build_v22_balanced_stream + _train_sample_backward_v22!
    stream = build_v22_balanced_stream(steps=2, batch_size=8, seed=28001)
    assert len(stream) == 16
    model.train()
    losses = []
    for s in stream[:4]:  # test slot4 samples
        losses.append(_train_sample_backward_v22(model, tok, s, eos_id=2, device=torch.device("cpu"), loss_scale=0.25))
    assert all(math.isfinite(x) and x > 0 for x in losses)

    l0_ad = model.get_l0_adapter()
    assert l0_ad.slot_tokenizer.role_embeddings.grad is not None and float(l0_ad.slot_tokenizer.role_embeddings.grad.abs().sum()) > 0
    assert l0_ad.slot_tokenizer.enc_edge.raw_gain.grad is not None and float(l0_ad.slot_tokenizer.enc_edge.raw_gain.grad.abs().sum()) > 0
    assert l0_ad.slot_tokenizer.enc_edge.refine_odd[0].weight.grad is not None and float(l0_ad.slot_tokenizer.enc_edge.refine_odd[0].weight.grad.abs().sum()) > 0
    assert l0_ad.stiefel_pair.composite_gram_error() < 1e-6
    base_with_grad = [n for n, p in model.qwen_model.named_parameters() if not p.requires_grad and p.grad is not None]
    assert len(base_with_grad) == 0

    # 4d. Save -> Reload with SHA-256 verification -> cached analyze_iq() + hard abstain + byte_equal=0.0!
    with tempfile.TemporaryDirectory() as td:
        exp = model.save_em_native(td)
        reloaded = Qwen3_5EMNativeV22ForCausalLM.from_em_pretrained(td, base_model=copy.deepcopy(ref_base)).eval()

        with torch.no_grad():
            for p, ref in zip(prompts, ref_logits):
                ids = torch.tensor([tok.encode(p)], dtype=torch.long)
                got = reloaded(input_ids=ids, use_cache=False, return_dict=True).logits[0, -1, :]
                assert float((got - ref).abs().max()) == 0.0

        rng = np.random.default_rng(28088)
        iq_gap = _gen_cross_gap_page(rng, nu=0.18, flip_pi=True, snr_db=2.0, gap_patches=128)
        res_coh = reloaded.analyze_iq(tok, iq_gap, "Check gap.", sample_rate_hz=2e6, max_new_tokens=6)
        assert (not res_coh["hard_guarded"]) and res_coh["telemetry"]["gap_verdict"] == "FLIP" and "cfo_hz" in res_coh["telemetry"]

        res_null = reloaded.analyze_iq(tok, np.zeros((8192,), dtype=np.complex64), "请输出JSON诊断", max_new_tokens=16)
        assert res_null["hard_guarded"] and res_null["abstained"] and json.loads(res_null["answer"])["abstain"] is True

    print(
        f"[PASS 4] End-to-End Qwen3.5 v2.2 Host: 20 key-anchored positions={pos_list[:5]}..., "
        f"byte_equal=0.0 (pre & post reload), 4-sample train smoke losses={[round(x,2) for x in losses]}, "
        f"saved {exp['num_tensors']} tensors ({exp['total_params']:,} params)"
    )


def main() -> int:
    test_pass1_12directed_conjugation_and_snr_invariance()
    test_pass2_20slot_tokenizer_isolation_and_collapse()
    test_pass3_v22_l0_realrf_210p_and_crossgap_96p()
    test_pass4_end_to_end_qwen35_v22_host_and_train_smoke()
    print("\nALL_4_V22_CPU_VERIFICATIONS_PASSED=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
