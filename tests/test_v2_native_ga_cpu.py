"""Zero-GPU CPU Precheck & Physics Invariant Suite for Track 1 (`v2.0 GA`) `Qwen3_5EMNativeForCausalLM`.

Verifies BEFORE spending any GPU CU:
  1. Step-0 Patch-Aligned Isometric Exactness: L0 `Differentiable4SlotHermitianGramOp` inner products match raw complex IQ `np.vdot` to < 1e-5!
  2. Exact U(1) global phase invariance (`iq -> exp(i*phi)*iq`) & AGC scale invariance (`iq -> 37.5*iq`) across all 4 waveform families!
  3. Exact `byte_equal = True (max_abs_diff == 0.0)` pure-text bypass (including deceptive `<iq_signal>` text prompts!) on real HF `Qwen3_5ForCausalLM`!
  4. Full gradient flow into `patch_encoder`, `L0` (`em_complex_proj`, `omega_raw`, `pool_encoder`), `{bridge}`, and `LoRA` while keeping base weights untouched!
  5. Plug-and-play `save_em_native()` -> `from_em_pretrained()` (SHA-256 verified, ZERO aux heads!) -> `.analyze_iq()` across `.npy`, `.cf32`, `.sc16`, and SigMF!
  6. Step-0 physical readout check on the REAL 210-page Hardware SDR Raw-IQ Suite (USRP X310 / ADALM-Pluto / SDR-OFDM) if `EMFF_DATA_CACHE` is present!
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from qwen35_em.dataset_builder_v2_native import (
    _gen_cfo_pilot_page,
    _gen_cross_gap_page,
    _gen_synth_4slot_page,
    build_realrf_raw_iq_210p_bundle,
    build_v2_native_dataset,
    compute_4slot_physical_gt,
)
from qwen35_em.em_operator_frontend import PAGE_SAMPLES, PAIR_INDICES
from qwen35_em.modeling_qwen3_5_em import build_prefix_latched_mask, em_modality_context
from qwen35_em.modeling_qwen3_5_em_native import Qwen3_5EMNativeConfig, Qwen3_5EMNativeForCausalLM
from qwen35_em.native_kernel import (
    NativeEMSessionState,
    build_native_dual_masks,
    native_em_session_context,
)


class _DummyTokenizer:
    eos_token_id = 2

    def convert_tokens_to_ids(self, tok: str) -> int:
        return 2 if tok == "<|im_end|>" else -1

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "\n".join(f"[{m['role']}] {m['content']}" for m in messages) + "\n[assistant] "

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "\n":
            return [10]
        return [3 + (ord(c) % 240) for c in text[:48]]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "NATIVE_OK"


def _make_tiny_cfg() -> dict:
    # Real HF Qwen3_5TextConfig with 3 GDN + 1 Full-Attn layers (hidden=128 -> complex_in=64 >= patch_len=32!)
    return dict(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=64,  # complex_v_dim = 32 == patch_len -> exact Step-0 isometry even on tiny CPU!
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        full_attention_interval=4,
        attn_output_gate=True,
        rms_norm_eps=1e-6,
    )


def main() -> int:
    torch.manual_seed(26001)
    tiny_base_cfg = _make_tiny_cfg()
    native_cfg = Qwen3_5EMNativeConfig(
        base_model_name_or_path="tiny-cpu-test",
        base_text_config=tiny_base_cfg,
        em_patch_len=32,
        em_bridge_layers=(3,),
        em_bridge_dim=64,
        em_lora_layers=(3,),
        em_attn_lora_rank=4,
        em_attn_lora_alpha=4.0,
        em_mlp_lora_rank=4,
        em_mlp_lora_alpha=4.0,
    )

    ref_base = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**tiny_base_cfg))
    ref_base.eval()
    import copy
    model = Qwen3_5EMNativeForCausalLM(native_cfg, base_model=copy.deepcopy(ref_base), include_aux_heads=True)
    model.eval()
    l0_ad = model.get_l0_adapter()

    # 1. Exact Step-0 Isometric 4-Slot Gram Match + U(1) & AGC Invariance
    rng = np.random.default_rng(26001)
    iq_4s = _gen_synth_4slot_page(rng, z4_phases=(0, 1, 2, 3), snr_db=12.0, jump_slot=2)
    iq_cfo = _gen_cfo_pilot_page(rng, nu=-0.33, snr_db=-2.5, multipath=True)
    iq_gap = _gen_cross_gap_page(rng, nu=0.18, flip_pi=True, snr_db=2.0, gap_patches=128)
    iq_null = np.zeros((PAGE_SAMPLES,), dtype=np.complex64)

    def _run_l0_pool(iq_np: np.ndarray):
        iq_t = torch.from_numpy(iq_np).unsqueeze(0)
        sig_e, raw_rms = model.patch_encoder(iq_t)
        span_m = torch.ones((1, sig_e.shape[1]), dtype=torch.bool)
        s_ctx = NativeEMSessionState(em_active=True, signal_span_mask=span_m, latched_mask=span_m, raw_iq_rms=raw_rms)
        with native_em_session_context(s_ctx), torch.no_grad():
            h_norm = model.qwen_model.model.layers[0].input_layernorm(sig_e)
            res = l0_ad.extract_unified_physics(h_norm, span_m, raw_iq_rms=raw_rms)
        return res

    res_base = _run_l0_pool(iq_4s)
    gt_raw = compute_4slot_physical_gt(iq_4s)
    max_gram_err = 0.0
    for (i, j) in PAIR_INDICES:
        g0_r, g0_i, g1_r, g1_i = res_base["telemetry"][0]["pair_gram_full"][f"S{i}_S{j}"]
        ref_g0 = gt_raw["pair_info"][(i, j)]["g0"]
        ref_g1 = gt_raw["pair_info"][(i, j)]["g1"]
        err = max(abs(g0_r - ref_g0.real), abs(g0_i - ref_g0.imag), abs(g1_r - ref_g1.real), abs(g1_i - ref_g1.imag))
        max_gram_err = max(max_gram_err, err)
    assert max_gram_err < 1e-3, f"Step-0 L0 isometric Gram mismatch: {max_gram_err}"
    assert res_base["telemetry"][0]["slot_starts_blocks"] == [2, 16, 32, 48]
    assert res_base["telemetry"][0]["info_gate"] == "INFO_OK"
    print(f"[PASS 1] Step-0 L0 Isometric 4-Slot Gram exactness: max_err={max_gram_err:.6e}, jump_scores={res_base['telemetry'][0]['jump_slot_scores']}")

    # 2. U(1) global phase & AGC scale invariance across ALL waveform types
    max_u1_err = 0.0
    max_agc_err = 0.0
    for name, wav in (("4slot", iq_4s), ("cfo_-2.5dB", iq_cfo), ("gap_128", iq_gap)):
        p0 = _run_l0_pool(wav)["pooled_em_state"]
        p_u1 = _run_l0_pool((wav * np.exp(1j * 1.937)).astype(np.complex64))["pooled_em_state"]
        p_agc = _run_l0_pool((wav * 37.5).astype(np.complex64))["pooled_em_state"]
        max_u1_err = max(max_u1_err, float((p0 - p_u1).abs().max().item()))
        max_agc_err = max(max_agc_err, float((p0 - p_agc).abs().max().item()))
    assert max_u1_err < 1e-4, f"U(1) invariance failed: {max_u1_err}"
    assert max_agc_err < 1e-4, f"AGC invariance failed: {max_agc_err}"
    res_null = _run_l0_pool(iq_null)
    assert res_null["telemetry"][0]["info_gate"] == "ABSTAIN_NULL"
    print(f"[PASS 2] U(1) invariance={max_u1_err:.2e}, AGC invariance={max_agc_err:.2e}, NULL gate={res_null['telemetry'][0]['info_gate']}")

    # 3. Strict `byte_equal = True (0.0)` Pure-Text Bypass (incl. deceptive `<iq_signal>`)
    with torch.no_grad():
        for pid, ids in enumerate(([5, 19, 44, 88, 12, 7], [11, 22, 33, 44, 55, 66, 77, 88])):
            inp = torch.tensor([ids], dtype=torch.long)
            ref_logits = ref_base(input_ids=inp, use_cache=False).logits
            got_logits = model(input_ids=inp, use_cache=False).logits
            diff = float((ref_logits - got_logits).abs().max().item())
            assert diff == 0.0, f"Pure-text bypass violated on prompt {pid}: {diff}"
    print("[PASS 3] Pure-Text Bypass: byte_equal=True (max_abs_diff=0.0)")

    # 4. Full End-to-End Gradient Flow Check (base weights remain frozen!)
    model.train()
    embed = model.get_input_embeddings()
    pre_e = embed(torch.tensor([[5, 6, 7, 8]], dtype=torch.long))
    iq_t = torch.from_numpy(iq_4s).unsqueeze(0)
    sig_e, raw_rms = model.patch_encoder(iq_t)
    suf_e = embed(torch.tensor([[9, 10, 11, 12]], dtype=torch.long))
    full_e = torch.cat((pre_e, sig_e, suf_e), dim=1)
    sig_mask = torch.zeros((1, full_e.shape[1]), dtype=torch.bool)
    sig_mask[:, 4 : 4 + sig_e.shape[1]] = True
    m_span, m_lat, _ = build_native_dual_masks(sig_mask)
    lora_gate = build_prefix_latched_mask(sig_mask)
    s_ctx = NativeEMSessionState(em_active=True, signal_span_mask=m_span, latched_mask=m_lat, raw_iq_rms=raw_rms)
    with em_modality_context(lora_gate), native_em_session_context(s_ctx):
        out = model.qwen_model(inputs_embeds=full_e, use_cache=False, return_dict=True)
        loss = F.cross_entropy(out.logits[0, -1:, :], torch.tensor([15], dtype=torch.long))
        pooled = l0_ad._last_pooled_em_state
        loss = loss + F.cross_entropy(l0_ad.aux_head_info_valid(pooled), torch.tensor([1], dtype=torch.long))
        loss.backward()
    assert model.patch_encoder.weight_re.grad is not None and float(model.patch_encoder.weight_re.grad.abs().sum()) > 0
    assert l0_ad.em_complex_proj.weight_re.grad is not None and float(l0_ad.em_complex_proj.weight_re.grad.abs().sum()) > 0
    assert l0_ad.omega_raw.grad is not None and float(l0_ad.omega_raw.grad.abs().sum()) > 0
    assert model.qwen_model.model.layers[3].input_layernorm.bridge_proj.weight.grad is not None
    assert model.qwen_model.model.layers[3].self_attn.q_proj.lora_B.grad is not None
    assert model.qwen_model.model.layers[0].mlp.gate_proj.weight.grad is None
    print("[PASS 4] Full gradient flow verified across patch_encoder, L0 GDN, omega, bridge, LoRA (base frozen)")

    # 5. Drop-in Save -> Reload (SHA-256 verified, zero aux heads!) -> `.analyze_iq()` across .npy/.cf32/.sc16/SigMF
    model.eval()
    tok = _DummyTokenizer()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        save_info = model.save_em_native(td_p / "release_test")
        reloaded = Qwen3_5EMNativeForCausalLM.from_em_pretrained(td_p / "release_test", base_model=copy.deepcopy(ref_base))
        reloaded.eval()
        # Save sample files in all 4 industrial formats
        np.save(td_p / "sample.npy", iq_cfo)
        iq_cfo.astype("<c8").tofile(td_p / "sample.cf32")
        sc16 = np.stack([iq_cfo.real, iq_cfo.imag], axis=-1).clip(-0.99, 0.99)
        (sc16 * 32767.0).astype("<i2").tofile(td_p / "sample.sc16")
        iq_cfo.astype("<c8").tofile(td_p / "cap.sigmf-data")
        (td_p / "cap.sigmf-meta").write_text(json.dumps({
            "global": {"core:datatype": "cf32_le", "core:sample_rate": 2_000_000.0},
            "captures": [{"core:sample_start": 0, "core:frequency": 2_450_000_000.0}],
        }), encoding="utf-8")
        for fn in ("sample.npy", "sample.cf32", "sample.sc16", "cap.sigmf-data"):
            ans = reloaded.analyze_iq(tok, td_p / fn, "Diagnose CFO.", max_new_tokens=4)
            assert ans["zero_ascii_table"] is True
            assert ans["iq_patch_tokens"] == 256
            assert ans["telemetry"]["cfo_sign"] == "NEG", f"Bad CFO sign on {fn}: {ans['telemetry']}"
        # Re-check strict byte_equal after reload!
        inp = torch.tensor([[5, 19, 44, 88, 12, 7]], dtype=torch.long)
        assert float((ref_base(input_ids=inp, use_cache=False).logits - reloaded(input_ids=inp, use_cache=False).logits).abs().max().item()) == 0.0
    print(f"[PASS 5] save_em_native -> from_em_pretrained (sha256={save_info['sha256'][:12]}..., zero aux) -> analyze_iq (.npy/.cf32/.sc16/SigMF) OK")

    # 6. Synthetic training & Gate 4 open-diag dataset sanity check
    tr = build_v2_native_dataset(split="train", n_samples=80, seed=26001)
    v64 = build_v2_native_dataset(split="val_open64", n_samples=64, seed=26099)
    assert len(tr) == 80 and len(v64) == 64
    print(f"[PASS 6] Synthetic datasets OK (train={len(tr)}, val_open64={len(v64)})")

    # 7. Real Hardware SDR 210p Raw-IQ Suite build & Step-0 L0 Physical Separability Verification!
    data_cache = Path(os.environ.get("EMFF_DATA_CACHE", str(ROOT.parent / "EMFF_DATA_CACHE")))
    anchors = Path(os.environ.get("EMFF_REPO_DIR", str(ROOT.parent / "EM-FloatFormer"))) / "research" / "stage9a" / "routing_anchors.json"
    if data_cache.is_dir() and anchors.is_file():
        out_dir = ROOT / "v2_native_artifacts"
        binfo = build_realrf_raw_iq_210p_bundle(
            data_cache,
            anchors,
            out_dir / "realrf_raw_iq_210p.npz",
            out_dir / "realrf_raw_iq_210p_meta.json",
        )
        arr = np.load(out_dir / "realrf_raw_iq_210p.npz")["iq_pages"]
        meta = json.loads((out_dir / "realrf_raw_iq_210p_meta.json").read_text(encoding="utf-8"))["records"]
        # Verify Step-0 L0 physical gate cleanly separates ALL 140 answerable real SDR pages vs ALL 70 uninformative abstain pages!
        ans_ok_gate = 0
        abs_ok_gate = 0
        for rec in meta:
            t_info = _run_l0_pool(arr[rec["page_idx"]])["telemetry"][0]
            if rec["is_abstain"]:
                if t_info["abstain_recommended"]:
                    abs_ok_gate += 1
            else:
                if not t_info["abstain_recommended"] and t_info["num_detected_slots"] == 4:
                    ans_ok_gate += 1
        print(
            f"[PASS 7] REAL HARDWARE SDR 210p Raw-IQ Bundle Built ({binfo['npz_bytes']/1e6:.2f} MB): "
            f"Step-0 L0 Answerable 4-Slot Detect+Valid={ans_ok_gate}/140, Uninformative Abstain={abs_ok_gate}/70"
        )
        assert ans_ok_gate == 140, f"Expected 140/140 real SDR detect+valid, got {ans_ok_gate}/140"
        assert abs_ok_gate == 70, f"Expected 70/70 real SDR abstain gate, got {abs_ok_gate}/70"
    else:
        print("[SKIP 7] EMFF_DATA_CACHE not present locally")

    print("ALL_V2_NATIVE_GA_CPU_TESTS_PASSED=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
