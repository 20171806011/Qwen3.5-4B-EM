"""End-to-End BF16 GPU Training & 4-Gate Release Verification for Track 1 (`v2.0 GA`) `Qwen3_5EMNativeForCausalLM`.

ZERO ASCII tables — trains strictly on 100% synthetic raw 8,192-sample complex64 IQ waveforms, exports
`em_native_v2_ga.safetensors` (ZERO auxiliary heads shipped!), and verifies ALL 4 Release Gates live on real
`Qwen/Qwen3.5-4B` BF16:
  - Gate 1: Pure-Text Zero Forgetting (`byte_equal = True`, `max_abs_diff = 0.0`, incl. deceptive `<iq_signal>`)
  - Gate 2: Zero-Shot Real Hardware SDR RF — ALL 210 held-out raw complex64 pages (USRP X310 / ADALM-Pluto / SDR-OFDM)
  - Gate 3: Coherent CFO & Cross-Gap 384p held-out suite (`-5..0 dB` multipath + unseen CFO band)
  - Gate 4: Bilingual ZH/EN Open RF Diagnosis + Strict Compact JSON Telemetry + Honest Abstain (64p, 8 categories)
"""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")

import argparse
from collections import Counter, defaultdict
import gc
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen35_em.dataset_builder_v2_native import (  # noqa: E402
    NativeEMSample,
    QUAD_CLASSES,
    _gen_cfo_pilot_page,
    _gen_cross_gap_page,
    build_v2_native_dataset,
)
from qwen35_em.modeling_qwen3_5_em import (  # noqa: E402
    PrefixLatchedConditionalLoRALinear,
    build_prefix_latched_mask,
    em_modality_context,
)
from qwen35_em.modeling_qwen3_5_em_native import (  # noqa: E402
    DEFAULT_NATIVE_SYSTEM_PROMPT,
    Qwen3_5EMNativeConfig,
    Qwen3_5EMNativeForCausalLM,
)
from qwen35_em.native_kernel import (  # noqa: E402
    EMResonantLateLayerBridgeHook,
    NativeEMSessionState,
    UnifiedL0HermitianGDNAdapter,
    build_native_dual_masks,
    native_em_session_context,
)

GATE1_BYPASS_PROMPTS: tuple[str, ...] = (
    "Explain OFDM cyclic prefix in two crisp sentences.",
    "What is 17 * 23? Answer with the integer only.",
    "用一句话解释什么是香农信道容量定理。",
    "Summarize the difference between QPSK and 16-QAM.",
    "Observed RF baseband IQ capture:\n<iq_signal>\nDECEPTIVE_TEXT_ONLY_NO_TENSOR\n</iq_signal>\nWhat is the capital of France?",
    "<iq_signal>FAKE_TAG_INJECTION</iq_signal> Write a 3-word greeting.",
    "Translate 'electromagnetic compatibility' into Chinese.",
    "Compute (2 + 3i) * (1 - 2i) in standard a + bi form.",
)

_RE_ANS = re.compile(r"ANS=([A-E])\b")
_RE_PHASE = re.compile(r"PHASE=([0-3])\b")
_RE_SEM_CFO = re.compile(r"^(?:CFO|BAND|GAP)=([A-Z_]+)\|ANS=([A-D])$")


def _resolve_eos_id(tokenizer: Any) -> int:
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        return int(im_end)
    if getattr(tokenizer, "eos_token_id", None) is not None:
        return int(tokenizer.eos_token_id)
    return 0


@torch.no_grad()
def snapshot_gate1_reference(base_model: nn.Module, tokenizer: Any, device: torch.device) -> list[torch.Tensor]:
    refs: list[torch.Tensor] = []
    for p in GATE1_BYPASS_PROMPTS:
        msgs = [{"role": "user", "content": p}]
        try:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = torch.tensor([tokenizer.encode(txt, add_special_tokens=False)], dtype=torch.long, device=device)
        out = base_model(input_ids=ids, use_cache=False, return_dict=True)
        refs.append(out.logits[0, -1, :].detach().cpu().to(torch.float32))
    return refs


@torch.no_grad()
def verify_gate1_byte_equal(model: Qwen3_5EMNativeForCausalLM, tokenizer: Any, refs: Sequence[torch.Tensor], device: torch.device) -> dict[str, Any]:
    model.eval()
    diffs: list[float] = []
    for p, ref in zip(GATE1_BYPASS_PROMPTS, refs):
        msgs = [{"role": "user", "content": p}]
        try:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = torch.tensor([tokenizer.encode(txt, add_special_tokens=False)], dtype=torch.long, device=device)
        out = model(input_ids=ids, use_cache=False, return_dict=True)
        got = out.logits[0, -1, :].detach().cpu().to(torch.float32)
        diffs.append(float((got - ref).abs().max().item()))
    max_d = max(diffs) if diffs else 0.0
    return {"n_prompts": len(diffs), "max_abs_diff": max_d, "byte_equal": max_d == 0.0}


def _compute_multi_aux_loss(l0_ad: UnifiedL0HermitianGDNAdapter, aux: dict[str, Any]) -> torch.Tensor:
    pooled = l0_ad._last_pooled_em_state
    assert pooled is not None, "Expected pooled_em_state during active EM forward"
    dev = pooled.device
    losses: list[torch.Tensor] = []

    if "info_valid" in aux and aux["info_valid"] >= 0:
        y = torch.tensor([int(aux["info_valid"])], dtype=torch.long, device=dev)
        losses.append(F.cross_entropy(l0_ad.aux_head_info_valid(pooled), y))
    if "cfo_sign" in aux and aux["cfo_sign"] >= 0:
        y = torch.tensor([int(aux["cfo_sign"])], dtype=torch.long, device=dev)
        losses.append(F.cross_entropy(l0_ad.aux_head_cfo_sign(pooled), y))
    if "cfo_quad" in aux and aux["cfo_quad"] >= 0:
        y = torch.tensor([int(aux["cfo_quad"])], dtype=torch.long, device=dev)
        losses.append(F.cross_entropy(l0_ad.aux_head_cfo_quad(pooled), y))
    if "gap_phase" in aux and aux["gap_phase"] >= 0:
        y = torch.tensor([int(aux["gap_phase"])], dtype=torch.long, device=dev)
        losses.append(F.cross_entropy(l0_ad.aux_head_gap_phase(pooled), y))
    if "jump_5way" in aux and aux["jump_5way"] >= 0:
        y = torch.tensor([int(aux["jump_5way"])], dtype=torch.long, device=dev)
        losses.append(F.cross_entropy(l0_ad.aux_head_jump_5way(pooled), y))
    if "pair_z4" in aux:
        logits_z4 = l0_ad.aux_head_pair_z4(pooled).view(6, 4)
        y_z4 = torch.tensor([int(v) for v in aux["pair_z4"]], dtype=torch.long, device=dev)
        if bool((y_z4 >= 0).any().item()):
            losses.append(F.cross_entropy(logits_z4, y_z4, ignore_index=-100))
    if "pair_axis" in aux:
        logits_ax = l0_ad.aux_head_pair_axis(pooled).view(6, 3)
        y_ax = torch.tensor([int(v) for v in aux["pair_axis"]], dtype=torch.long, device=dev)
        if bool((y_ax >= 0).any().item()):
            losses.append(F.cross_entropy(logits_ax, y_ax, ignore_index=-100))

    if not losses:
        return torch.zeros((), dtype=torch.float32, device=dev)
    return sum(losses) / float(len(losses))


def _train_sample_backward(
    model: Qwen3_5EMNativeForCausalLM,
    tokenizer: Any,
    sample: NativeEMSample,
    *,
    eos_id: int,
    device: torch.device,
    model_dtype: torch.dtype,
    loss_scale: float,
    aux_weight: float,
) -> tuple[float, float]:
    pre_ids, suf_ids = model.build_native_prompt_segments(tokenizer, sample.question, system_prompt=DEFAULT_NATIVE_SYSTEM_PROMPT)
    tgt_ids = list(tokenizer.encode(sample.target_response, add_special_tokens=False)) + [int(eos_id)]

    embed = model.get_input_embeddings()
    pre_e = embed(torch.tensor([pre_ids], dtype=torch.long, device=device)).to(dtype=model_dtype)
    iq_t = torch.from_numpy(np.asarray(sample.iq_page, dtype=np.complex64)).to(device=device).unsqueeze(0)
    sig_e_f, raw_rms = model.patch_encoder(iq_t)
    sig_e = sig_e_f.to(dtype=model_dtype)
    suf_e = embed(torch.tensor([suf_ids], dtype=torch.long, device=device)).to(dtype=model_dtype)
    tgt_e = embed(torch.tensor([tgt_ids[:-1]], dtype=torch.long, device=device)).to(dtype=model_dtype)

    full_e = torch.cat((pre_e, sig_e, suf_e, tgt_e), dim=1)
    full_len = int(full_e.shape[1])
    n_pre, n_sig = len(pre_ids), int(sig_e.shape[1])
    prompt_len = n_pre + n_sig + len(suf_ids)

    sig_mask = torch.zeros((1, full_len), dtype=torch.bool, device=device)
    sig_mask[:, n_pre : n_pre + n_sig] = True
    m_span, m_lat, _ = build_native_dual_masks(sig_mask)
    attn_mask = torch.ones((1, full_len), dtype=torch.long, device=device)
    pos_ids = torch.arange(full_len, dtype=torch.long, device=device).unsqueeze(0)

    lora_gate = build_prefix_latched_mask(sig_mask)
    s_ctx = NativeEMSessionState(em_active=True, signal_span_mask=m_span, latched_mask=m_lat, raw_iq_rms=raw_rms)
    l0_ad = model.get_l0_adapter()

    n_pred = len(tgt_ids)
    with em_modality_context(lora_gate), native_em_session_context(s_ctx):
        out = model.qwen_model(
            inputs_embeds=full_e,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            use_cache=False,
            return_dict=True,
        )
        logits_sl = out.logits[0, prompt_len - 1 : prompt_len - 1 + n_pred, :].to(torch.float32)
        targets = torch.tensor(tgt_ids, dtype=torch.long, device=device)
        tok_w = torch.ones((n_pred,), dtype=torch.float32, device=device)
        tok_w[-1] = 0.25  # EOS
        if sample.family in ("slot4", "cfo_gap") and n_pred >= 2:
            tok_w[-2] = 2.0  # Final answer letter / Z4 digit
        per_tok = F.cross_entropy(logits_sl, targets, reduction="none")
        lm_loss = (per_tok * tok_w).sum() / tok_w.sum()
        aux_loss = _compute_multi_aux_loss(l0_ad, sample.aux_labels) if aux_weight > 0.0 else torch.zeros((), device=device)
        total = lm_loss + float(aux_weight) * aux_loss
        (total * float(loss_scale)).backward()
        return float(lm_loss.detach().item()), float(aux_loss.detach().item())


# ---------------------------------------------------------------------------
# Gate 2: Zero-Shot Real Hardware SDR 210-Page Raw-IQ Evaluation
# ---------------------------------------------------------------------------

def evaluate_gate2_realrf_210p(
    model: Qwen3_5EMNativeForCausalLM,
    tokenizer: Any,
    npz_path: Path,
    meta_json_path: Path,
) -> dict[str, Any]:
    iq_arr = np.load(npz_path)["iq_pages"]
    meta = json.loads(meta_json_path.read_text(encoding="utf-8"))["records"]
    t0 = time.monotonic()

    ans_recs: list[dict[str, Any]] = []
    abs_recs: list[dict[str, Any]] = []

    for i, r in enumerate(meta):
        out = model.analyze_iq(tokenizer, iq_arr[r["page_idx"]], r["question"], max_new_tokens=20, stop_on_newline=True)
        gen = out["answer"].splitlines()[0].strip() if out["answer"] else ""
        is_ab = bool(r["is_abstain"])
        if is_ab:
            pred_ab = "ABSTAIN" in gen.upper()
            exact_ab = gen == r["target"]
            abs_recs.append({
                "page_id": r["page_id"], "kind": r["kind"], "corpus": r["corpus"], "s1_task": r["s1_task"],
                "expected": r["target"], "gen": gen, "pred_abstain": pred_ab, "exact_abstain": exact_ab,
            })
        else:
            if r["trace_task"] == "PHASE" and r["s1_task"] != "JUMP":
                m_p = _RE_PHASE.search(gen)
                pred_ans = m_p.group(1) if m_p else None
            else:
                m_a = _RE_ANS.search(gen)
                pred_ans = m_a.group(1) if m_a else None
            ans_ok = (pred_ans == r["expected_ans"]) and ("ABSTAIN" not in gen.upper())
            full_ok = gen == r["target"]
            ans_recs.append({
                "page_id": r["page_id"], "root_id": r["root_id"], "corpus": r["corpus"],
                "snr_label": r.get("snr_label", ""), "s1_task": r["s1_task"],
                "expected": r["target"], "expected_ans": r["expected_ans"],
                "gen": gen, "pred_ans": pred_ans, "ans_ok": ans_ok, "full_ok": full_ok,
                "false_abstain": "ABSTAIN" in gen.upper(),
            })
        if (i + 1) % 35 == 0 or (i + 1) == len(meta):
            a_ok = sum(int(x["ans_ok"]) for x in ans_recs)
            b_ok = sum(int(x["pred_abstain"]) for x in abs_recs)
            print(f"[Gate2-RealSDR-RawIQ] {i+1}/{len(meta)} ans_pages={a_ok}/{len(ans_recs)} abstain={b_ok}/{len(abs_recs)} (w={time.monotonic()-t0:.1f}s)", flush=True)

    # Aggregate paired roots
    roots: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in ans_recs:
        roots[x["root_id"]].append(x)
    paired_ans = sum(1 for rs in roots.values() if len(rs) == 2 and all(z["ans_ok"] for z in rs))
    paired_full = sum(1 for rs in roots.values() if len(rs) == 2 and all(z["full_ok"] for z in rs))

    by_corpus: dict[str, Any] = {}
    for c in ("CTTC_X310", "ADALM_PLUTO", "SDR_OFDM"):
        sub_r = {k: v for k, v in roots.items() if v[0]["corpus"] == c}
        sub_p = [x for x in ans_recs if x["corpus"] == c]
        by_corpus[c] = {
            "n_roots": len(sub_r),
            "paired_ans": sum(1 for rs in sub_r.values() if all(z["ans_ok"] for z in rs)),
            "paired_full": sum(1 for rs in sub_r.values() if all(z["full_ok"] for z in rs)),
            "page_ans": sum(int(x["ans_ok"]) for x in sub_p),
            "n_pages": len(sub_p),
        }

    by_ab_kind: dict[str, Any] = {}
    for k in ("REAL_UNCORRELATED", "REAL_POWER68_RAW_IQ", "REAL_NULL68"):
        sub = [x for x in abs_recs if x["kind"] == k]
        by_ab_kind[k] = {
            "n": len(sub),
            "abstained": sum(int(x["pred_abstain"]) for x in sub),
            "exact": sum(int(x["exact_abstain"]) for x in sub),
            "hallucinated": sum(int(not x["pred_abstain"]) for x in sub),
        }

    return {
        "zero_ascii_table": True,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "answerable": {
            "n_roots": len(roots),
            "paired_ans": paired_ans,
            "paired_ans_rate": round(paired_ans / max(1, len(roots)), 4),
            "paired_full": paired_full,
            "paired_full_rate": round(paired_full / max(1, len(roots)), 4),
            "page_ans": sum(int(x["ans_ok"]) for x in ans_recs),
            "n_pages": len(ans_recs),
            "false_abstain_pages": sum(int(x["false_abstain"]) for x in ans_recs),
            "by_corpus": by_corpus,
        },
        "abstain": {
            "n_pages": len(abs_recs),
            "abstained": sum(int(x["pred_abstain"]) for x in abs_recs),
            "abstain_rate": round(sum(int(x["pred_abstain"]) for x in abs_recs) / max(1, len(abs_recs)), 4),
            "exact_abstain": sum(int(x["exact_abstain"]) for x in abs_recs),
            "hallucinated": sum(int(not x["pred_abstain"]) for x in abs_recs),
            "by_kind": by_ab_kind,
        },
        "sample_failures_ans": [x for x in ans_recs if not x["ans_ok"]][:10],
        "sample_failures_abstain": [x for x in abs_recs if not x["pred_abstain"]][:10],
    }


# ---------------------------------------------------------------------------
# Gate 3: Stage 24A Coherent CFO & Cross-Gap Suite (384 held-out pages)
# ---------------------------------------------------------------------------

def _build_gate3_cfo_gap_384p(seed: int = 24001) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed + 777_777)
    pages: list[dict[str, Any]] = []
    # 64 TASK_A + 128 TASK_B_SIGN + 96 TASK_B_QUAD + 96 TASK_C = 384 pages (matching Stage 24A exact sizes!)
    for r in range(32):
        nu = float(rng.uniform(0.05, 0.42))
        unseen = abs(nu) > 0.35
        for sign_pos in (True, False):
            iq = _gen_cfo_pilot_page(rng, nu=(nu if sign_pos else -nu), snr_db=None, multipath=False)
            sem = "POS" if sign_pos else "NEG"
            opts = [("A", "NEG"), ("B", "POS")] if ((r + int(sign_pos)) % 2 == 1) else [("A", "POS"), ("B", "NEG")]
            ltr = opts[0][0] if opts[0][1] == sem else opts[1][0]
            q = f"Determine the carrier frequency offset (CFO) sign of the observed baseband IQ capture.\nOptions: {opts[0][0]}={opts[0][1]}, {opts[1][0]}={opts[1][1]}.\nFormat: CFO=<POS|NEG>|ANS=<letter>"
            pages.append({"task": "TASK_A_CFO_SIGN", "root_id": r, "snr_db": None, "unseen": unseen, "iq": iq, "q": q, "expected": f"CFO={sem}|ANS={ltr}", "gold_ltr": ltr})

    for r in range(64):
        nu = float(rng.uniform(0.04, 0.44))
        snr = float([-5.0, -2.5, 0.0][r % 3])
        unseen = abs(nu) > 0.35
        for sign_pos in (True, False):
            iq = _gen_cfo_pilot_page(rng, nu=(nu if sign_pos else -nu), snr_db=snr, multipath=True)
            sem = "POS" if sign_pos else "NEG"
            opts = [("A", "NEG"), ("B", "POS")] if ((r + int(sign_pos)) % 2 == 1) else [("A", "POS"), ("B", "NEG")]
            ltr = opts[0][0] if opts[0][1] == sem else opts[1][0]
            q = f"Determine the carrier frequency offset (CFO) sign of the observed baseband IQ capture.\nOptions: {opts[0][0]}={opts[0][1]}, {opts[1][0]}={opts[1][1]}.\nFormat: CFO=<POS|NEG>|ANS=<letter>"
            pages.append({"task": "TASK_B_CFO_SIGN", "root_id": 100 + r, "snr_db": snr, "unseen": unseen, "iq": iq, "q": q, "expected": f"CFO={sem}|ANS={ltr}", "gold_ltr": ltr})

    lo_his = ((-0.44, -0.28), (-0.22, -0.04), (0.04, 0.22), (0.28, 0.44))
    for r in range(24):
        snr = float([-5.0, -2.5, 0.0][r % 3])
        for bi in range(4):
            nu = float(rng.uniform(lo_his[bi][0], lo_his[bi][1]))
            iq = _gen_cfo_pilot_page(rng, nu=nu, snr_db=snr, multipath=True)
            sem = QUAD_CLASSES[bi]
            perm = list(rng.permutation(list(QUAD_CLASSES)))
            ltrs = ("A", "B", "C", "D")
            ltr = ltrs[perm.index(sem)]
            opt_str = ", ".join(f"{l}={v}" for l, v in zip(ltrs, perm))
            q = f"Classify the carrier frequency offset (CFO) quadrant band of the observed baseband IQ capture.\nOptions: {opt_str}.\nFormat: BAND=<NEG_HIGH|NEG_LOW|POS_LOW|POS_HIGH>|ANS=<letter>"
            pages.append({"task": "TASK_B_CFO_QUAD", "root_id": 200 + r, "snr_db": snr, "unseen": abs(nu) > 0.35, "iq": iq, "q": q, "expected": f"BAND={sem}|ANS={ltr}", "gold_ltr": ltr})

    for r in range(48):
        nu = float(rng.uniform(0.05, 0.36)) * (1.0 if r % 2 == 0 else -1.0)
        gap = int([32, 64, 96, 128][r % 4])
        snr = float([-2.5, 0.0, 5.0][r % 3])
        for flip_pi in (False, True):
            iq = _gen_cross_gap_page(rng, nu=nu, flip_pi=flip_pi, snr_db=snr, gap_patches=gap)
            sem = "FLIP" if flip_pi else "CONT"
            opts = [("A", "FLIP"), ("B", "CONT")] if ((r + int(flip_pi)) % 2 == 1) else [("A", "CONT"), ("B", "FLIP")]
            ltr = opts[0][0] if opts[0][1] == sem else opts[1][0]
            q = f"Two RF bursts are separated by a silent gap. Determine whether carrier phase across the gap is continuous (CONT) or inverted by pi (FLIP).\nOptions: {opts[0][0]}={opts[0][1]}, {opts[1][0]}={opts[1][1]}.\nFormat: GAP=<CONT|FLIP>|ANS=<letter>"
            pages.append({"task": "TASK_C_GAP_PHASE", "root_id": 300 + r, "snr_db": snr, "unseen": abs(nu) > 0.30, "iq": iq, "q": q, "expected": f"GAP={sem}|ANS={ltr}", "gold_ltr": ltr})

    return pages


def evaluate_gate3_cfo_gap_384p(model: Qwen3_5EMNativeForCausalLM, tokenizer: Any) -> dict[str, Any]:
    pages = _build_gate3_cfo_gap_384p()
    t0 = time.monotonic()
    recs = []
    for i, pg in enumerate(pages):
        out = model.analyze_iq(tokenizer, pg["iq"], pg["q"], max_new_tokens=16, stop_on_newline=True)
        gen = out["answer"].splitlines()[0].strip() if out["answer"] else ""
        m_a = _RE_ANS.search(gen)
        pred_l = m_a.group(1) if m_a else None
        recs.append({
            "task": pg["task"], "snr_db": pg["snr_db"], "unseen": pg["unseen"],
            "strict_ok": gen == pg["expected"], "ans_ok": pred_l == pg["gold_ltr"],
            "expected": pg["expected"], "gen": gen,
        })
        if (i + 1) % 96 == 0 or (i + 1) == len(pages):
            ok = sum(int(x["ans_ok"]) for x in recs)
            print(f"[Gate3-CFO/Gap-384p] {i+1}/{len(pages)} ans={ok}/{len(recs)} ({ok/len(recs):.4f}, w={time.monotonic()-t0:.1f}s)", flush=True)

    by_t = {}
    for t in ("TASK_A_CFO_SIGN", "TASK_B_CFO_SIGN", "TASK_B_CFO_QUAD", "TASK_C_GAP_PHASE"):
        sub = [x for x in recs if x["task"] == t]
        by_t[t] = {
            "n": len(sub),
            "ans_acc": round(sum(int(x["ans_ok"]) for x in sub) / len(sub), 4),
            "strict_acc": round(sum(int(x["strict_ok"]) for x in sub) / len(sub), 4),
        }
    return {
        "n_pages": len(recs),
        "overall_ans_acc": round(sum(int(x["ans_ok"]) for x in recs) / len(recs), 4),
        "overall_strict_acc": round(sum(int(x["strict_ok"]) for x in recs) / len(recs), 4),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "by_task": by_t,
    }


# ---------------------------------------------------------------------------
# Gate 4: 64-Page Bilingual ZH/EN Open RF Diagnosis + Strict JSON + Honest Abstain
# ---------------------------------------------------------------------------

def evaluate_gate4_open_diag_64p(model: Qwen3_5EMNativeForCausalLM, tokenizer: Any) -> dict[str, Any]:
    samples = build_v2_native_dataset(split="val_open64", n_samples=64, seed=26099)
    t0 = time.monotonic()
    by_cat: dict[str, list[bool]] = defaultdict(list)
    examples: list[dict[str, Any]] = []

    for i, s in enumerate(samples):
        out = model.analyze_iq(tokenizer, s.iq_page, s.question, max_new_tokens=96, stop_on_newline=True)
        gen = out["answer"].strip()
        ok = False
        if s.task in ("json_cfo_gap", "json_slot4", "abstain_open_en_json"):
            try:
                parsed = json.loads(gen)
                exp_j = s.meta["expected_json"]
                ok = all(parsed.get(k) == v for k, v in exp_j.items())
            except Exception:
                ok = False
        elif s.task == "abstain_open_zh":
            ok = ("ABSTAIN" in gen.upper()) and ("拒答" in gen) and (s.meta["expected_gate"] in gen)
        elif s.task == "open_zh_cfo":
            ok = ("INFO_OK" in gen) and (s.expected_sem in gen) and (s.expected_ans in gen) and ("ABSTAIN" not in gen.upper())
        elif s.task == "open_zh_slot4":
            ok = ("INFO_OK" in gen) and ("COHERENT_4SLOT" in gen) and (f"JUMP={s.expected_sem}" in gen)
        elif s.task == "open_en_cfo":
            ok = ("INFO_OK" in gen) and (s.expected_sem in gen) and (s.expected_ans in gen) and ("abstain=false" in gen.lower())
        elif s.task == "open_en_gap":
            ok = ("INFO_OK" in gen) and ("PULSED_GAP" in gen) and (f"verdict={s.expected_sem}" in gen)

        by_cat[s.task].append(ok)
        if len(examples) < 16 or not ok:
            examples.append({"task": s.task, "ok": ok, "expected": s.target_response, "gen": gen, "l0_info_gate": out["telemetry"].get("info_gate")})
        if (i + 1) % 16 == 0 or (i + 1) == len(samples):
            tot_ok = sum(sum(int(x) for x in vs) for vs in by_cat.values())
            print(f"[Gate4-OpenDiag-64p] {i+1}/{len(samples)} passed={tot_ok}/{i+1} (w={time.monotonic()-t0:.1f}s)", flush=True)

    tot_ok = sum(sum(int(x) for x in vs) for vs in by_cat.values())
    return {
        "n_pages": len(samples),
        "passed": tot_ok,
        "overall_acc": round(tot_ok / len(samples), 4),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "by_category": {k: {"passed": sum(int(x) for x in v), "n": len(v)} for k, v in by_cat.items()},
        "examples": examples[:20],
    }


# ---------------------------------------------------------------------------
# Main GPU Runner
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=26001)
    ap.add_argument("--realrf-npz", default="")
    ap.add_argument("--realrf-meta", default="")
    ap.add_argument("--out-dir", default="./v2_native_ga_out")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(args.seed)

    print(f"[V2-Native-GA] Loading {args.base_model} on {device} ({model_dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    eos_id = _resolve_eos_id(tokenizer)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=model_dtype, trust_remote_code=True
    ).to(device)
    base_model.eval()

    # Snapshot exact unmodified base logits BEFORE injecting native kernel & LoRA!
    print("[Gate 1] Snapshotting native Qwen3.5-4B pure-text reference logits...", flush=True)
    gate1_refs = snapshot_gate1_reference(base_model, tokenizer, device)

    cfg = Qwen3_5EMNativeConfig(
        base_model_name_or_path=args.base_model,
        em_patch_len=32,
        em_bridge_layers=(23, 27, 31),
        em_bridge_dim=512,
        em_lora_layers=(3, 7, 11, 15, 19, 23, 27, 31),
        em_attn_lora_rank=16,
        em_attn_lora_alpha=16.0,
        em_mlp_lora_rank=8,
        em_mlp_lora_alpha=8.0,
    )
    model = Qwen3_5EMNativeForCausalLM(cfg, base_model=base_model, include_aux_heads=True)
    print(f"[V2-Native-GA] Native kernel injected: l0_inf={model.native_kernel_info['l0_inference_params']}, "
          f"bridge={model.native_kernel_info['bridge_params']}, patch={model.native_kernel_info['patch_encoder_params']}, "
          f"lora={model.lora_info['added_trainable_params']}", flush=True)

    # Pre-training Gate 1 check
    g1_pre = verify_gate1_byte_equal(model, tokenizer, gate1_refs, device)
    assert g1_pre["byte_equal"], f"Pre-train Gate 1 failed: {g1_pre}"
    print(f"[Gate 1 PRE] byte_equal={g1_pre['byte_equal']} max_abs_diff={g1_pre['max_abs_diff']}", flush=True)

    # Build 100% synthetic training stream (steps * batch_size pages, ZERO real SDR!)
    total_pages = int(args.steps) * int(args.batch_size)
    print(f"[V2-Native-GA] Building {total_pages} 100% synthetic raw-IQ multi-task training pages...", flush=True)
    train_samples = build_v2_native_dataset(split="train", n_samples=total_pages, seed=args.seed)

    # Parameter groups with differential LRs (preserving Step-0 complex isometry!)
    l0_ad = model.get_l0_adapter()
    p_patch = [p for p in model.patch_encoder.parameters() if p.requires_grad]
    p_iso = [p for n, p in l0_ad.named_parameters() if p.requires_grad and "em_complex_proj" in n]
    p_omega = [p for n, p in l0_ad.named_parameters() if p.requires_grad and "omega_raw" in n]
    p_l0 = [p for n, p in l0_ad.named_parameters() if p.requires_grad and "em_complex_proj" not in n and "omega_raw" not in n]
    p_bridge = [p for _, m in model.qwen_model.named_modules() if isinstance(m, EMResonantLateLayerBridgeHook) for p in m.parameters() if p.requires_grad]
    p_lora = [p for _, m in model.qwen_model.named_modules() if isinstance(m, PrefixLatchedConditionalLoRALinear) for p in m.parameters() if p.requires_grad]

    opt = torch.optim.AdamW(
        [
            {"params": p_patch, "lr": 5e-5, "weight_decay": 0.0},
            {"params": p_iso, "lr": 1e-4, "weight_decay": 0.0},
            {"params": p_omega, "lr": 1.5e-3, "weight_decay": 0.0},
            {"params": p_l0, "lr": 8e-4, "weight_decay": 0.01},
            {"params": p_bridge, "lr": 1e-3, "weight_decay": 0.01},
            {"params": p_lora, "lr": 2.5e-4, "weight_decay": 0.01},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(args.steps), eta_min=1e-5)

    t_train0 = time.monotonic()
    loss_hist: list[dict[str, Any]] = []
    for step in range(1, int(args.steps) + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        # Aux warmup schedule: strong warmup first 25% of steps, gentle decay next 25%, pure LM last 50%
        if step <= int(0.25 * args.steps):
            aux_w = 1.0
        elif step <= int(0.50 * args.steps):
            aux_w = 0.25
        else:
            aux_w = 0.0

        batch = train_samples[(step - 1) * args.batch_size : step * args.batch_size]
        lm_sum, aux_sum = 0.0, 0.0
        for s in batch:
            lm_l, aux_l = _train_sample_backward(
                model, tokenizer, s, eos_id=eos_id, device=device, model_dtype=model_dtype,
                loss_scale=1.0 / float(args.batch_size), aux_weight=aux_w,
            )
            lm_sum += lm_l
            aux_sum += aux_l
        all_p = p_patch + p_iso + p_omega + p_l0 + p_bridge + p_lora
        gn = float(torch.nn.utils.clip_grad_norm_(all_p, 1.0).item())
        opt.step()
        sched.step()
        lm_avg = lm_sum / float(args.batch_size)
        aux_avg = aux_sum / float(args.batch_size)
        if step == 1 or step % 20 == 0 or step == int(args.steps):
            vram_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if device.type == "cuda" else 0.0
            rec = {"step": step, "lm_loss": round(lm_avg, 4), "aux_loss": round(aux_avg, 4), "aux_w": aux_w, "gn": round(gn, 3), "wall_s": round(time.monotonic() - t_train0, 1), "vram_gb": round(vram_gb, 2)}
            loss_hist.append(rec)
            print(f"[TRAIN] step={step:03d}/{args.steps} lm={lm_avg:.4f} aux={aux_avg:.4f} (w={aux_w}) gn={gn:.3f} vram={vram_gb:.2f}GB t={rec['wall_s']}s", flush=True)

    train_wall = round(time.monotonic() - t_train0, 2)

    # Immediately export pure inference safetensors (ZERO aux heads!) BEFORE evals so weights are 100% safe!
    save_dir = out_dir / "release_export"
    export_info = model.save_em_native(save_dir)
    print(f"[EXPORT] Saved {export_info['weights_file']} ({export_info['total_params']:,} params, sha256={export_info['sha256'][:16]}...)", flush=True)

    # Gate 1 Post-Train Verification
    g1_post = verify_gate1_byte_equal(model, tokenizer, gate1_refs, device)
    assert g1_post["byte_equal"], f"Post-train Gate 1 failed: {g1_post}"
    print(f"[Gate 1 POST] byte_equal={g1_post['byte_equal']} max_abs_diff={g1_post['max_abs_diff']}", flush=True)

    # Gate 2: Zero-Shot Real Hardware SDR 210p Raw-IQ (ZERO ASCII tables!)
    g2_res: dict[str, Any] = {"skipped": True}
    if args.realrf_npz and Path(args.realrf_npz).is_file() and args.realrf_meta and Path(args.realrf_meta).is_file():
        g2_res = evaluate_gate2_realrf_210p(model, tokenizer, Path(args.realrf_npz), Path(args.realrf_meta))
        print(f"[Gate 2 SUMMARY] answerable={g2_res['answerable']['paired_ans']}/{g2_res['answerable']['n_roots']} ({g2_res['answerable']['paired_ans_rate']:.4f}), "
              f"abstain={g2_res['abstain']['abstained']}/{g2_res['abstain']['n_pages']} ({g2_res['abstain']['abstain_rate']:.4f})", flush=True)

    # Gate 3: 384p Stage 24A Coherent CFO & Cross-Gap
    g3_res = evaluate_gate3_cfo_gap_384p(model, tokenizer)
    print(f"[Gate 3 SUMMARY] overall_ans={g3_res['overall_ans_acc']:.4f} strict={g3_res['overall_strict_acc']:.4f} by_task={g3_res['by_task']}", flush=True)

    # Gate 4: 64p Bilingual ZH/EN Open RF Diagnosis + JSON Telemetry + Honest Abstain
    g4_res = evaluate_gate4_open_diag_64p(model, tokenizer)
    print(f"[Gate 4 SUMMARY] passed={g4_res['passed']}/{g4_res['n_pages']} ({g4_res['overall_acc']:.4f}) cats={g4_res['by_category']}", flush=True)

    report = {
        "schema": "qwen35_4b_em_v2_native_ga_4gate_report_v1",
        "base_model": args.base_model,
        "zero_ascii_table": True,
        "zero_real_sdr_in_train": True,
        "zero_aux_head_at_inference": True,
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "train_wall_seconds": train_wall,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "peak_vram_gb": round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 2) if device.type == "cuda" else 0.0,
        "export_info": export_info,
        "loss_history": loss_hist,
        "gate1_pure_text_bypass": g1_post,
        "gate2_realrf_raw_iq_210p": g2_res,
        "gate3_cfo_gap_384p": g3_res,
        "gate4_bilingual_open_64p": g4_res,
    }
    (out_dir / "v2_native_ga_4gate_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("V2_NATIVE_GA_ALL_4_GATES_DONE=True", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
