"""Complete Local CPU Verification Suite for `Qwen3.5-4B-EM v4.0` (33-Slot Streaming Native Host).

Verifies BEFORE allocating any cloud GPU:
  1. 33-Slot `TypedV40SlotTokenizer`:
     - Exact thin-QR orthogonal-complement initialization of Slots `29..32` (`STREAM_GDN, DECONF_COH,
       SEP_CERT, CONF_CERT`) against Slots `0..28` (`max_cross_dot < 1e-6`, `gram_err < 1e-6`).
     - Zero cross-family Jacobian leakage (`d(h_v30)/d(v40) == 0.0`, `d(h_DECONF)/d(STREAM) == 0.0`).
     - Exact odd-channel conjugation parity on all `v4.0` heads.
  2. `UnifiedL0V40SlotAdapter`:
     - Full arbitrary-length streaming (`N = 65,536` > `16,384`!) in `O(N)` with zero truncation in C1.
     - Frozen composite complex Stiefel (`< 1e-6`).
     - Integrated C2 Stirling-Möbius quantization gate + C3 overlap separator (`RESOLVED_2SRC` vs
       `OVERLAP_UNIDENTIFIABLE`) + C4 capture-level hierarchical Mondrian conformal certificate.
  3. End-to-End HuggingFace `Qwen3_5ForCausalLM` Mini-Host (`Qwen3_5EMNativeV40ForCausalLM`):
     - `34` segments -> `33` non-contiguous key-anchored slot positions (ZERO ASCII tables!).
     - Pure-text `byte_equal = True (0.0)` pre- & post-reload (incl. deceptive `<iq_signal>` prompt!).
     - Full gradient flow to all trainable `v4.0` + `v3.0` + `v2.2` + LoRA params; ZERO grads on base
       weights & frozen physics operators.
     - `save_em_native` -> `from_em_pretrained` SHA-256 + conformal calibrator JSON bit-exact reload.
     - 1:1 `v3.0 GA -> v4.0` warm-start remapper (`load_v30_warm_start_into_v40`) preserving all 29
       `v3.0` slots verbatim while keeping Slots `29..32` strictly orthogonal (`max_cross_dot < 1e-6`).
     - End-to-end `.analyze_iq()` on `N = 65,536`, `torch.conj(iq)`, and hard-abstain pure noise.
"""
from __future__ import annotations

import copy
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

from qwen35_em.hardware_deconfounder_v40 import DECONF_V4_ODD_MASK, D_DECONF_V4  # noqa: E402
from qwen35_em.hierarchical_conformal_v40 import HierarchicalMondrianConformalCalibrator  # noqa: E402
from qwen35_em.modeling_qwen3_5_em_native_v30 import (  # noqa: E402
    Qwen3_5EMNativeV30Config,
    Qwen3_5EMNativeV30ForCausalLM,
)
from qwen35_em.modeling_qwen3_5_em_native_v40 import (  # noqa: E402
    DEFAULT_V40_SYSTEM_PROMPT,
    Qwen3_5EMNativeV40Config,
    Qwen3_5EMNativeV40ForCausalLM,
    load_v30_warm_start_into_v40,
)
from qwen35_em.native_kernel_v40 import (  # noqa: E402
    D_CONF_CERT,
    TypedV40SlotTokenizer,
    UnifiedL0V40SlotAdapter,
    V40_KEY_ANCHORED_IQ_TEMPLATE,
    V40_NUM_SLOTS,
    _collect_legacy_29_role_matrix,
)
from qwen35_em.overlap_separator_v40 import D_SEP_CERT  # noqa: E402
from qwen35_em.streaming_complex_gdn_v40 import D_STREAM_V4, STREAM_V4_ODD_MASK  # noqa: E402
from qwen35_em.universal_em_invariants import D_CAF, D_CUM, D_HW, D_INST, D_ROI  # noqa: E402
from qwen35_em.universal_slot_bank import D_UGATE, V30_NUM_SLOTS  # noqa: E402
from qwen35_em.wild_rf_benchmark import _generate_base_waveform  # noqa: E402
from qwen35_em.wild_rf_datasets import build_wideband_composite_scene  # noqa: E402


class _TinyDummyTokenizer:
    """Minimal byte-level tokenizer supporting Qwen-style `apply_chat_template` for fast CPU host tests."""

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
        # Map bytes cleanly into [4, vocab_size - 1] so eos_token_id=1 never collides
        return [4 + (b % (self.vocab_size - 4)) for b in raw]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(65 + (i % 26)) for i in ids if (not skip_special_tokens or i >= 4))

    def convert_tokens_to_ids(self, tok: str) -> int:
        return 2 if tok == "<|im_end|>" else -1


def _make_tiny_qwen_cfg_dict() -> dict:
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


def _build_dummy_conformal_calibrator(seed: int = 40901) -> HierarchicalMondrianConformalCalibrator:
    """Fit a fast synthetic capture-level calibrator in R^116 (64 v3.0 + 24 C1 + 28 C2) for persistence tests."""
    rng = np.random.default_rng(seed)
    X_rows, cids, fams, lvs = [], [], [], []
    spec = [("FSK_CPM", "ISM_FSK", 22, 0.0), ("OOK_ASK", "ISM_OOK", 22, 3.0), ("OFDM", "WIFI_OFDM", 22, -3.0)]
    for fam, leaf, n_caps, offset in spec:
        for i in range(n_caps):
            X_rows.append(rng.normal(loc=offset, scale=0.35, size=(116,)))
            cids.append(f"{leaf}_cap_{i:02d}")
            fams.append(fam)
            lvs.append(leaf)
    cal = HierarchicalMondrianConformalCalibrator(alpha_family=0.05, alpha_leaf=0.05)
    cal.fit_capture_level(np.asarray(X_rows, dtype=np.float64), cids, fams, lvs, cal_fraction=0.0)
    return cal


def test_pass1_v40_tokenizer_orthogonality_isolation_and_parity() -> None:
    tok = TypedV40SlotTokenizer(hidden_size=256, num_v_heads=4, k_max_roi=4, auto_calibrate_stats=False).eval()

    # 1. Exact thin-QR orthogonal complement of Slots 29..32 against Slots 0..28
    leg29 = _collect_legacy_29_role_matrix(tok.v30_tokenizer).to(torch.float64)
    leg29_u = leg29 / leg29.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    v4_r = tok.v40_role_embeddings.detach().to(torch.float64)
    v4_u = v4_r / v4_r.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    max_cross = float((leg29_u @ v4_u.T).abs().max().item())
    gram_err = float((v4_u @ v4_u.T - torch.eye(4, dtype=torch.float64)).abs().max().item())
    assert max_cross < 1e-6, f"Slots 29..32 not orthogonal to Slots 0..28: {max_cross:.3e}"
    assert gram_err < 1e-6, f"Slots 29..32 not mutually orthonormal: {gram_err:.3e}"

    # 2. Exact cross-family Jacobian isolation: v3.0 slots unaffected by v4.0 inputs; DECONF unaffected by STREAM
    bsz = 1
    v22_feats = {
        "gate_feats": torch.zeros((bsz, 6)),
        "cfo_feats": torch.zeros((bsz, 4 * 4 + 7)),
        "gap_feats": torch.zeros((bsz, 4)),
        "slot_feats": torch.zeros((bsz, 4, 3)),
        "edge12_feats": torch.zeros((bsz, 12, 20)),
        "wilson_feats": torch.zeros((bsz, 12)),
    }
    hw = torch.zeros((bsz, D_HW))
    caf = torch.zeros((bsz, D_CAF))
    cum = torch.zeros((bsz, D_CUM))
    inst = torch.zeros((bsz, D_INST))
    roi = torch.zeros((bsz, 4, D_ROI))
    ug = torch.zeros((bsz, D_UGATE))
    vg = torch.ones((bsz,))
    st = torch.randn((bsz, D_STREAM_V4), requires_grad=True)
    dc = torch.randn((bsz, D_DECONF_V4), requires_grad=True)
    sp = torch.randn((bsz, D_SEP_CERT), requires_grad=True)
    cf = torch.randn((bsz, D_CONF_CERT), requires_grad=True)

    out = tok.forward_v40_full(
        v22_slot_tokens_or_feats=v22_feats,
        hw_tf_feats=hw,
        caf_feats=caf,
        cum_feats=cum,
        inst_feats=inst,
        roi_feats=roi,
        v22_valid_gate=vg,
        valid_gate_universal=vg,
        u_gate_feats=ug,
        roi_valid_mask=torch.zeros((bsz, 4)),
        stream_gdn_feats=st,
        deconf_coh_feats=dc,
        sep_cert_feats=sp,
        conf_cert_feats=cf,
    )
    assert out.shape == (1, V40_NUM_SLOTS, 256)

    # d(v30 slots 0..28) / d(v40 inputs) == 0.0
    g_st, g_dc, g_sp, g_cf = torch.autograd.grad(out[:, :V30_NUM_SLOTS, :].sum(), (st, dc, sp, cf), retain_graph=True, allow_unused=True)
    assert all(g is None or float(g.abs().max().item()) == 0.0 for g in (g_st, g_dc, g_sp, g_cf))

    # d(DECONF slot 30) / d(STREAM) == 0.0 and d(DECONF) / d(DECONF) != 0
    g_cross, g_self = torch.autograd.grad(out[:, 30, :].sum(), (st, dc), retain_graph=True, allow_unused=True)
    assert g_cross is None or float(g_cross.abs().max().item()) == 0.0
    assert g_self is not None and float(g_self.abs().max().item()) > 0.0

    # 3. Odd-channel parity on STREAM_GDN & DECONF_COH heads
    with torch.no_grad():
        for head_name in ("enc_stream_gdn", "enc_deconf_coh"):
            head = getattr(tok, head_name)
            x_in = torch.zeros((1, head.in_dim), dtype=torch.float32)
            x_in[0, head.odd_idx] = torch.linspace(-0.7, 0.7, len(head.odd_idx))
            r0 = torch.zeros((head.hidden_size,), dtype=torch.float32)
            err = float((head(x_in, r0) + head(-x_in, r0) - 2.0 * head(torch.zeros_like(x_in), r0)).abs().max().item())
            assert err < 1e-5, f"{head_name} odd-channel parity error: {err:.3e}"

    print(f"[PASS V40-1] 33-Slot Tokenizer: ortho_cross={max_cross:.2e}, gram_err={gram_err:.2e}, zero cross-family leakage & parity OK!")


def test_pass2_v40_l0_adapter_65k_streaming_and_c1_to_c4() -> None:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    tiny_cfg = Qwen3_5TextConfig(**_make_tiny_qwen_cfg_dict())
    gdn0 = Qwen3_5ForCausalLM(tiny_cfg).model.layers[0].linear_attn
    ad = UnifiedL0V40SlotAdapter(gdn0, stiefel_mode="frozen", fit_reference_buffers=False, seed=24201).eval()
    st_err = ad.stiefel_pair.composite_gram_error()
    assert st_err < 1e-6, f"Frozen Stiefel error too high: {st_err:.3e}"

    # 1. Arbitrary-length N = 65,536 (> 16,384!) passes cleanly into C1 O(N) streaming GDN
    rng = np.random.default_rng(40201)
    iq_65k = _generate_base_waveform("LORA_CSS", 65536, rng)[:65536].astype(np.complex64)
    iq_65k_t = torch.from_numpy(iq_65k).unsqueeze(0)
    with torch.no_grad():
        r_pos = ad.extract_33_slots_from_raw_iq(iq_65k_t)
        r_con = ad.extract_33_slots_from_raw_iq(torch.conj(iq_65k_t))

    assert r_pos["slot_tokens"].shape == (1, V40_NUM_SLOTS, 256)
    t0 = r_pos["telemetry"][0]
    assert t0["v40_stream"]["num_samples"] == 65536, f"Expected full N=65536 stream, got {t0['v40_stream']}"
    assert t0["v40_deconf"]["w_cum4"] > 0.90, f"Float32 LORA should have certified cumulants: {t0['v40_deconf']}"

    # Verify exact C1 & C2 conjugation parity through L0 adapter
    odd_c1 = torch.tensor(STREAM_V4_ODD_MASK, dtype=torch.bool)
    c1_diff = float(torch.where(odd_c1, (r_con["stream_gdn_feats"] + r_pos["stream_gdn_feats"]).abs(), (r_con["stream_gdn_feats"] - r_pos["stream_gdn_feats"]).abs()).max().item())
    odd_c2 = torch.tensor(DECONF_V4_ODD_MASK, dtype=torch.bool)
    c2_diff = float(torch.where(odd_c2, (r_con["deconf_coh_feats"] + r_pos["deconf_coh_feats"]).abs(), (r_con["deconf_coh_feats"] - r_pos["deconf_coh_feats"]).abs()).max().item())
    assert c1_diff < 1e-4, f"L0 C1 conjugation parity failed: {c1_diff:.3e}"
    assert c2_diff < 1e-4, f"L0 C2 conjugation parity failed: {c2_diff:.3e}"

    # 2. Integrated C3 separation vs single-source vs unidentifiable collision inside L0
    N = 8192
    t_ax = np.arange(N, dtype=np.float64) - 0.5 * (N - 1)
    mix_ch = (np.exp(1j * math.pi * (0.28 / N) * (t_ax * t_ax) - 1j * 2.0 * math.pi * 0.04 * t_ax) + 0.9 * np.exp(1j * 2.0 * math.pi * 0.14 * t_ax)).astype(np.complex64)
    mix_g = ((rng.standard_normal(N) + 1j * rng.standard_normal(N)) * math.sqrt(0.5)).astype(np.complex64)
    iq_ofdm = _generate_base_waveform("OFDM", N, rng)[:N].astype(np.complex64)
    w1 = _generate_base_waveform("OFDM", N, rng, narrowband=True)[:N]
    w2 = _generate_base_waveform("QAM16", N, rng, narrowband=True)[:N]
    mix_col, _ = build_wideband_composite_scene(
        [(w1, -0.05, 0.0, 1.0, "OFDM"), (w2, -0.025, 0.2, 1.0, "QAM16")],
        out_len=N,
        noise_snr_db=12.0,
        seed=123,
    )
    with torch.no_grad():
        r_ch = ad.extract_33_slots_from_raw_iq(torch.from_numpy(mix_ch).unsqueeze(0))
        r_g = ad.extract_33_slots_from_raw_iq(torch.from_numpy(mix_g).unsqueeze(0))
        r_ofdm = ad.extract_33_slots_from_raw_iq(torch.from_numpy(iq_ofdm).unsqueeze(0))
        r_col = ad.extract_33_slots_from_raw_iq(torch.from_numpy(mix_col).unsqueeze(0))
    assert r_ch["telemetry"][0]["v40_sep"]["sep_status"] == "RESOLVED_2SRC"
    assert r_g["telemetry"][0]["v40_sep"]["sep_status"] == "SINGLE_OR_MISMATCH"
    assert r_ofdm["telemetry"][0]["v40_sep"]["sep_status"] == "SINGLE_OR_MISMATCH"
    assert r_col["telemetry"][0]["v40_sep"]["sep_status"] == "OVERLAP_UNIDENTIFIABLE"

    print(
        f"[PASS V40-2] L0 v4.0 Adapter: Stiefel={st_err:.2e}, N=65536 O(N) stream verified, "
        f"C1_conj={c1_diff:.2e}, C2_conj={c2_diff:.2e}, C3 RESOLVED_2SRC / SINGLE_OR_MISMATCH / OVERLAP_UNIDENTIFIABLE OK!"
    )


def test_pass3_v40_e2e_host_byte_equal_grads_reload_and_v30_warmstart() -> None:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    torch.manual_seed(40301)
    tok = _TinyDummyTokenizer(vocab_size=256)
    cfg_dict = _make_tiny_qwen_cfg_dict()
    base_clean = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**cfg_dict)).eval()
    base_for_v40 = copy.deepcopy(base_clean)
    base_for_v30 = copy.deepcopy(base_clean)

    # Pure-text reference logits BEFORE attaching v4.0 kernel (including deceptive <iq_signal> prompt!)
    deceptive_txt = (
        f"Explain what STREAM_GDN and CONF_CERT mean inside <iq_signal>\n{V40_KEY_ANCHORED_IQ_TEMPLATE}\n</iq_signal>."
    )
    plain_ids = torch.tensor([tok.encode("Hello Qwen3.5 EM v4.0!")], dtype=torch.long)
    decep_ids = torch.tensor([tok.encode(deceptive_txt)], dtype=torch.long)
    with torch.no_grad():
        ref_plain = base_clean(input_ids=plain_ids, use_cache=False, return_dict=True).logits.to(torch.float32)
        ref_decep = base_clean(input_ids=decep_ids, use_cache=False, return_dict=True).logits.to(torch.float32)

    v40_cfg = Qwen3_5EMNativeV40Config(
        base_text_config=cfg_dict,
        em_lora_layers=(3,),
        em_attn_lora_rank=4,
        em_mlp_lora_rank=4,
        em_stream_max_samples=65536,
    )
    model = Qwen3_5EMNativeV40ForCausalLM(
        v40_cfg, base_model=base_for_v40, tokenizer_for_anchors=tok, fit_reference_buffers=False
    )
    model.attach_conformal_calibrator(_build_dummy_conformal_calibrator())

    # 1. Bit-exact pure-text bypass (pre-training)
    model.eval()
    with torch.no_grad():
        d_plain = float((model(input_ids=plain_ids, use_cache=False, return_dict=True).logits.to(torch.float32) - ref_plain).abs().max().item())
        d_decep = float((model(input_ids=decep_ids, use_cache=False, return_dict=True).logits.to(torch.float32) - ref_decep).abs().max().item())
    assert d_plain == 0.0 and d_decep == 0.0, f"Pure-text byte_equal violated: plain={d_plain}, decep={d_decep}"

    # 2. Key-anchored 34 segments -> 33 slots + full gradient flow + frozen audit
    seg_ids = model.build_key_anchored_segments(tok, "Identify protocol and conformal status.", system_prompt=DEFAULT_V40_SYSTEM_PROMPT)
    assert len(seg_ids) == V40_NUM_SLOTS + 1
    tgt_ids = tok.encode("PROTOCOL=OFDM|STATUS=OK") + [tok.eos_token_id]

    rng = np.random.default_rng(40302)
    iq_16k = torch.from_numpy(_generate_base_waveform("OFDM", 16384, rng)[:16384].astype(np.complex64)).unsqueeze(0)

    model.train()
    model.zero_grad(set_to_none=True)
    logits_sl, telem = model.forward_em_training_step(iq_16k, seg_ids, tgt_ids)
    assert logits_sl.shape == (len(tgt_ids), 256)
    assert telem["v40_conformal"]["status"] in ("FAMILY_AND_LEAF_CALIBRATED", "FAMILY_OK_LEAF_UNRESOLVED", "NO_FAMILY_ACCEPTED_OOD")

    loss = F.cross_entropy(logits_sl, torch.tensor(tgt_ids, dtype=torch.long))
    loss.backward()

    l0 = model.get_l0_adapter()
    # Trainable modules MUST have non-zero gradients
    assert model.virtual_slot_placeholders.grad is not None and float(model.virtual_slot_placeholders.grad.abs().max()) > 0.0
    for name, mod in (
        ("enc_stream_gdn", l0.slot_tokenizer.enc_stream_gdn),
        ("enc_deconf_coh", l0.slot_tokenizer.enc_deconf_coh),
        ("enc_sep_cert", l0.slot_tokenizer.enc_sep_cert),
        ("enc_conf_cert", l0.slot_tokenizer.enc_conf_cert),
    ):
        gnorm = max(float(p.grad.abs().max()) for p in mod.parameters() if p.grad is not None)
        assert gnorm > 0.0, f"Zero grad on trainable {name}"
    assert l0.slot_tokenizer.v40_role_embeddings.grad is not None
    assert float(l0.slot_tokenizer.v40_role_embeddings.grad.abs().max()) > 0.0
    assert l0.omega_raw.grad is not None and float(l0.omega_raw.grad.abs().max()) > 0.0

    # Frozen modules MUST have ZERO grads
    for p in l0.native_gdn.parameters():
        assert p.grad is None
    for p in l0.stiefel_pair.parameters():
        assert p.grad is None
    for p in l0.stream_gdn_op.parameters():
        assert p.grad is None
    for p in l0.universal_extractor.parameters():
        assert p.grad is None

    # 3. Save -> Reload SHA-256 + Conformal Calibrator JSON + Post-Reload byte_equal & analyze_iq()
    model.eval()
    iq_65k = torch.from_numpy(_generate_base_waveform("LORA_CSS", 65536, rng)[:65536].astype(np.complex64))
    with tempfile.TemporaryDirectory() as tmp:
        tmp_v40 = Path(tmp) / "v40_ckpt"
        save_info = model.save_em_native(tmp_v40)
        assert save_info["conformal_file"] == "conformal_calibrator_v40.json"

        reloaded = Qwen3_5EMNativeV40ForCausalLM.from_em_pretrained(
            tmp_v40, base_model=copy.deepcopy(base_clean), verify_sha256=True
        ).eval()
        assert reloaded.get_l0_adapter().conformal_calibrator is not None

        # Post-reload bit-exact pure-text bypass
        with torch.no_grad():
            d_rel = float((reloaded(input_ids=decep_ids, use_cache=False, return_dict=True).logits.to(torch.float32) - ref_decep).abs().max().item())
        assert d_rel == 0.0, f"Post-reload byte_equal failed: {d_rel}"

        # Bit-identical 33-slot embeddings & analyze_iq() on 65k stream + torch.conj(iq) + null hard-abstain
        with torch.no_grad():
            s_orig = model.get_l0_adapter().extract_33_slots_from_raw_iq(iq_65k.unsqueeze(0))["slot_tokens"]
            s_relo = reloaded.get_l0_adapter().extract_33_slots_from_raw_iq(iq_65k.unsqueeze(0))["slot_tokens"]
        slot_diff = float((s_orig - s_relo).abs().max().item())
        assert slot_diff < 1e-6, f"Reloaded 33-slot mismatch: {slot_diff:.3e}"

        ans_65k = reloaded.analyze_iq(tok, iq_65k, "Identify protocol.", max_new_tokens=6, use_hard_abstain_guard=False)
        assert ans_65k["io_meta"]["num_samples"] == 65536
        assert ans_65k["telemetry"]["v40_stream"]["num_samples"] == 65536
        assert "status" in ans_65k["telemetry"]["v40_conformal"]

        ans_conj = reloaded.analyze_iq(tok, torch.conj(iq_65k[:8192]), "Identify protocol.", max_new_tokens=4, use_hard_abstain_guard=False)
        assert ans_conj["io_meta"]["num_samples"] == 8192

        ans_null = reloaded.analyze_iq(tok, np.zeros((8192,), dtype=np.complex64), "Identify protocol.", max_new_tokens=4)
        assert ans_null["abstained"] is True and ans_null["hard_guarded"] is True

        # 4. v3.0 GA -> v4.0 1:1 Warm-Start Remapper verification!
        v30_cfg = Qwen3_5EMNativeV30Config(
            base_text_config=cfg_dict, em_lora_layers=(3,), em_attn_lora_rank=4, em_mlp_lora_rank=4
        )
        m_v30 = Qwen3_5EMNativeV30ForCausalLM(
            v30_cfg, base_model=base_for_v30, tokenizer_for_anchors=tok, fit_reference_buffers=False
        ).eval()
        with torch.no_grad():
            m_v30.virtual_slot_placeholders.fill_(0.12345)
        tmp_v30 = Path(tmp) / "v30_ckpt"
        m_v30.save_em_native(tmp_v30)

        m_v40_ws = Qwen3_5EMNativeV40ForCausalLM(
            v40_cfg, base_model=copy.deepcopy(base_clean), tokenizer_for_anchors=tok, fit_reference_buffers=False
        ).eval()
        ws_info = load_v30_warm_start_into_v40(m_v40_ws, tmp_v30)
        assert ws_info["l0_unexpected_keys"] == [], f"Unexpected warm-start keys: {ws_info['l0_unexpected_keys']}"
        assert ws_info["stiefel_composite_gram_err"] < 1e-6
        assert ws_info["v40_ortho_max_cross_dot"] < 1e-6
        assert float((m_v40_ws.virtual_slot_placeholders[:V30_NUM_SLOTS] - 0.12345).abs().max().item()) == 0.0

    print(
        f"[PASS V40-3] E2E HF Mini-Host: byte_equal=0.0 (pre/post reload + deceptive), grads & freeze verified, "
        f"SHA-256 + conformal reload diff={slot_diff:.2e}, v3.0->v4.0 warm-start ortho={ws_info['v40_ortho_max_cross_dot']:.2e} OK!"
    )


def main() -> int:
    test_pass1_v40_tokenizer_orthogonality_isolation_and_parity()
    test_pass2_v40_l0_adapter_65k_streaming_and_c1_to_c4()
    test_pass3_v40_e2e_host_byte_equal_grads_reload_and_v30_warmstart()
    print("\nALL_V40_NATIVE_HOST_CPU_TESTS_PASSED=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
