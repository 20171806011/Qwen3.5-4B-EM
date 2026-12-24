"""Controlled BF16 GPU Training & Dual-Metric 4-Gate Evaluation for Fused `Qwen3.5-4B-EM v2.1` (14-Slot Native Kernel).

Direct apples-to-apples comparison against v2.0 GA (`train_v2_native_ga_gpu.py`) on the EXACT same 4 held-out gates:
  - Architectural upgrades (Dot #91-A/B/C fused):
      1. 14 in-place S4-equivariant continuous physical slot tokens (`GATE, CFO, GAP, S0..S3, P01..P23, WILSON`)
         written at L0 output and directly attended by ALL 31 downstream layers (all 8 Full-Attention layers `{3..31}`),
         replacing the single 512-d broadcast vector on `{23,27,31}`.
      2. Frozen composite complex Stiefel pair (`stiefel_mode="frozen"` -> permanent `3.77e-7` isometry, 0 drift).
      3. Per-field independent channel normalization (`d(h_GAP)/d(CFO) == 0.0`, parity-exact odd edge channels).
      4. Semantic role anchor initialization from frozen Qwen/Qwen3.5-4B vocabulary embeddings (`S0..S3`, `S0>S1..S2>S3`).
      5. Pure LM training (ZERO auxiliary heads in train OR inference) + stratified balanced 4-family batches
         (3 slot4 + 1 slot4_abstain + 2 cfo_gap + 2 open_diag per batch of 8).
  - Transparent dual-metric evaluation on Gates 2 & 4:
      * `free_gen` (`use_hard_abstain_guard=False`): pure neural decoding with ZERO hard abstain shortcut!
      * `hard_guarded` (`use_hard_abstain_guard=True`): production certifiable hard zero-state gate!
"""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")

import argparse
from collections import defaultdict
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
    FIVE_SLOT_TASKS,
    NativeEMSample,
    QUAD_CLASSES,
    V2_NATIVE_DOMAIN,
    _build_option_map_native,
    _gen_cfo_pilot_page,
    _gen_cross_gap_page,
    _gen_synth_4slot_page,
    _rng,
    _sample_alias_map,
    build_slot4_native_question,
    build_slot4_native_target,
    build_v2_native_dataset,
    compute_4slot_physical_gt,
    query_ordered_pair_gt,
)
from qwen35_em.modeling_qwen3_5_em import PrefixLatchedConditionalLoRALinear  # noqa: E402
from qwen35_em.modeling_qwen3_5_em_native_v21 import (  # noqa: E402
    DEFAULT_V21_SYSTEM_PROMPT,
    Qwen3_5EMNativeV21Config,
    Qwen3_5EMNativeV21ForCausalLM,
)
from qwen35_em.train_v2_native_ga_gpu import (  # noqa: E402
    GATE1_BYPASS_PROMPTS,
    _RE_ANS,
    _RE_PHASE,
    _RE_SEM_CFO,
    _resolve_eos_id,
    snapshot_gate1_reference,
)


@torch.no_grad()
def verify_gate1_byte_equal_v21(
    model: Qwen3_5EMNativeV21ForCausalLM,
    tokenizer: Any,
    refs: Sequence[torch.Tensor],
    device: torch.device,
) -> dict[str, Any]:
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


# ---------------------------------------------------------------------------
# Stratified Balanced 4-Family Synthetic Training Stream (Zero Real SDR!)
# ---------------------------------------------------------------------------

def _make_one_slot4_sample(rng: np.random.Generator, s1_task: str, idx: int) -> NativeEMSample:
    trace_task = ("SIGN" if idx % 2 == 0 else "AXIS") if s1_task == "SEL" else s1_task
    amap = _sample_alias_map(rng)
    slot_to_alias = {v: k for k, v in amap.items()}
    snr = float(rng.choice([0.0, 4.0, 8.0, 12.0, 18.0]))

    if s1_task == "JUMP":
        u_s = v_s = u_a = v_a = None
        is_clean = bool(rng.integers(0, 5) == 0)
        j_slot = None if is_clean else int(rng.integers(0, 4))
        ph = tuple(int(x) for x in rng.integers(0, 4, size=4))
        iq = _gen_synth_4slot_page(rng, z4_phases=ph, snr_db=snr, jump_slot=j_slot)
        om = _build_option_map_native("JUMP", rng, amap)
        gt = compute_4slot_physical_gt(iq)
        sem = gt["jump_slot_name"]
    else:
        u_s = int(rng.integers(0, 4))
        v_s = (u_s + int(rng.integers(1, 4))) % 4
        u_a, v_a = slot_to_alias[u_s], slot_to_alias[v_s]
        base_u = int(rng.integers(0, 4))
        if trace_task == "SIGN":
            delta = 1 if int(rng.integers(0, 2)) == 0 else 3
        elif trace_task == "AXIS":
            delta = int(rng.choice([0, 1, 2, 3], p=[0.20, 0.30, 0.20, 0.30]))
        else:
            delta = int(rng.integers(0, 4))
        ph_l = [int(x) for x in rng.integers(0, 4, size=4)]
        ph_l[u_s] = base_u
        ph_l[v_s] = (base_u + delta) % 4
        pair_only = (u_s, v_s) if bool(rng.integers(0, 2)) else None
        iq = _gen_synth_4slot_page(rng, z4_phases=tuple(ph_l), snr_db=snr, pair_only_coherent=pair_only)
        om = _build_option_map_native(trace_task, rng, amap)
        gt = compute_4slot_physical_gt(iq)
        sem = query_ordered_pair_gt(gt, u_s, v_s)[trace_task]

    q = build_slot4_native_question(s1_task, trace_task, amap, u_a, v_a, om)
    tgt, ans = build_slot4_native_target(s1_task, trace_task, amap, u_s, v_s, om, sem=sem, is_abstain=False)
    return NativeEMSample(
        sample_id=f"v21_slot4_{s1_task}_{idx:05d}",
        family="slot4",
        task=s1_task,
        iq_page=iq,
        question=q,
        target_response=tgt,
        expected_sem=sem,
        expected_ans=ans,
        is_abstain=False,
        meta={"trace_task": trace_task, "u_slot": u_s, "v_slot": v_s, "snr_db": snr},
    )


def _make_one_abstain_sample(rng: np.random.Generator, ab_kind: str, idx: int) -> NativeEMSample:
    s1_task = FIVE_SLOT_TASKS[idx % len(FIVE_SLOT_TASKS)]
    trace_task = ("SIGN" if idx % 2 == 0 else "AXIS") if s1_task == "SEL" else s1_task
    amap = _sample_alias_map(rng)
    slot_to_alias = {v: k for k, v in amap.items()}
    if s1_task == "JUMP":
        u_s = v_s = u_a = v_a = None
        om = _build_option_map_native("JUMP", rng, amap)
    else:
        u_s = int(rng.integers(0, 4))
        v_s = (u_s + int(rng.integers(1, 4))) % 4
        u_a, v_a = slot_to_alias[u_s], slot_to_alias[v_s]
        om = _build_option_map_native(trace_task, rng, amap)

    ph = tuple(int(x) for x in rng.integers(0, 4, size=4))
    if ab_kind == "null":
        iq = np.zeros((8192,), dtype=np.complex64)
    elif ab_kind == "power68":
        iq = _gen_synth_4slot_page(rng, z4_phases=ph, snr_db=10.0, phase_erased_power68=True)
    else:
        iq = _gen_synth_4slot_page(rng, z4_phases=ph, snr_db=10.0, uncorrelated=True)

    q = build_slot4_native_question(s1_task, trace_task, amap, u_a, v_a, om)
    tgt, ans = build_slot4_native_target(s1_task, trace_task, amap, u_s, v_s, om, sem="ABSTAIN", is_abstain=True)
    return NativeEMSample(
        sample_id=f"v21_ab_{ab_kind}_{idx:05d}",
        family="slot4_abstain",
        task=f"slot4_abstain_{ab_kind}",
        iq_page=iq,
        question=q,
        target_response=tgt,
        expected_sem="ABSTAIN",
        expected_ans="ABSTAIN",
        is_abstain=True,
        meta={"s1_task": s1_task, "trace_task": trace_task},
    )


def _make_one_cfo_gap_sample(rng: np.random.Generator, sub: str, idx: int) -> NativeEMSample:
    if sub in ("TASK_A", "TASK_B_SIGN"):
        sign_pos = bool(rng.integers(0, 2))
        nu = float(rng.uniform(0.03, 0.44)) * (1.0 if sign_pos else -1.0)
        snr = None if sub == "TASK_A" else float(rng.choice([-5.0, -2.5, 0.0, 3.0]))
        iq = _gen_cfo_pilot_page(rng, nu=nu, snr_db=snr, multipath=(sub != "TASK_A"))
        sem = "POS" if sign_pos else "NEG"
        opts = [("A", "NEG"), ("B", "POS")] if bool(rng.integers(0, 2)) else [("A", "POS"), ("B", "NEG")]
        ltr = opts[0][0] if opts[0][1] == sem else opts[1][0]
        q = (
            "Determine the carrier frequency offset (CFO) sign of the observed baseband IQ capture.\n"
            f"Options: {opts[0][0]}={opts[0][1]}, {opts[1][0]}={opts[1][1]}.\n"
            "Format: CFO=<POS|NEG>|ANS=<letter>"
        )
        tgt = f"CFO={sem}|ANS={ltr}"
    elif sub == "TASK_B_QUAD":
        bi = int(rng.integers(0, 4))
        lo_hi = ((-0.44, -0.28), (-0.22, -0.04), (0.04, 0.22), (0.28, 0.44))[bi]
        nu = float(rng.uniform(lo_hi[0], lo_hi[1]))
        snr = float(rng.choice([-5.0, -2.5, 0.0]))
        iq = _gen_cfo_pilot_page(rng, nu=nu, snr_db=snr, multipath=True)
        sem = QUAD_CLASSES[bi]
        perm = list(rng.permutation(list(QUAD_CLASSES)))
        ltrs = ("A", "B", "C", "D")
        ltr = ltrs[perm.index(sem)]
        opt_str = ", ".join(f"{l}={v}" for l, v in zip(ltrs, perm))
        q = (
            "Classify the carrier frequency offset (CFO) quadrant band of the observed baseband IQ capture.\n"
            f"Options: {opt_str}.\n"
            "Format: BAND=<NEG_HIGH|NEG_LOW|POS_LOW|POS_HIGH>|ANS=<letter>"
        )
        tgt = f"BAND={sem}|ANS={ltr}"
    else:  # TASK_C
        flip_pi = bool(rng.integers(0, 2))
        nu = float(rng.uniform(0.04, 0.36)) * (1.0 if rng.integers(0, 2) else -1.0)
        gap = int(rng.choice([32, 64, 96, 128]))
        snr = float(rng.choice([-2.5, 0.0, 5.0]))
        iq = _gen_cross_gap_page(rng, nu=nu, flip_pi=flip_pi, snr_db=snr, gap_patches=gap)
        sem = "FLIP" if flip_pi else "CONT"
        opts = [("A", "FLIP"), ("B", "CONT")] if bool(rng.integers(0, 2)) else [("A", "CONT"), ("B", "FLIP")]
        ltr = opts[0][0] if opts[0][1] == sem else opts[1][0]
        q = (
            "Two RF bursts are separated by a silent gap. Determine whether carrier phase across the gap is continuous (CONT) or inverted by pi (FLIP).\n"
            f"Options: {opts[0][0]}={opts[0][1]}, {opts[1][0]}={opts[1][1]}.\n"
            "Format: GAP=<CONT|FLIP>|ANS=<letter>"
        )
        tgt = f"GAP={sem}|ANS={ltr}"
    return NativeEMSample(
        sample_id=f"v21_cfo_{sub}_{idx:05d}",
        family="cfo_gap",
        task=sub,
        iq_page=iq,
        question=q,
        target_response=tgt,
        expected_sem=sem,
        expected_ans=ltr,
        is_abstain=False,
    )


def build_v21_balanced_stream(steps: int, batch_size: int = 8, seed: int = 27001) -> list[NativeEMSample]:
    """Build strictly stratified batches (per batch of 8: 3 slot4 + 1 abstain + 2 cfo_gap + 2 open_diag)."""
    assert batch_size == 8, "Stratified 4-family stream expects batch_size=8"
    rng = _rng(V2_NATIVE_DOMAIN, f"v21_balanced_train|s{seed}")
    # Generate open_diag pool cleanly from existing verified generator (2 * steps samples, evenly across all 8 cats!)
    open_pool: list[NativeEMSample] = []
    n_open_needed = 2 * steps
    open_chunks = (n_open_needed + 63) // 64
    for ch in range(open_chunks):
        open_pool.extend(build_v2_native_dataset(split="val_open64", n_samples=64, seed=seed + 5000 + ch))

    cfo_subs = ("TASK_A", "TASK_B_SIGN", "TASK_B_QUAD", "TASK_C")
    ab_kinds = ("uncorr", "power68", "null")

    stream: list[NativeEMSample] = []
    s4_i = ab_i = cfo_i = op_i = 0
    for _step in range(steps):
        # 3 slot4 samples cycling evenly across SIGN, AXIS, PHASE, SEL, JUMP
        for _ in range(3):
            stream.append(_make_one_slot4_sample(rng, FIVE_SLOT_TASKS[s4_i % 5], s4_i))
            s4_i += 1
        # 1 abstain sample cycling evenly across uncorr, power68, null
        stream.append(_make_one_abstain_sample(rng, ab_kinds[ab_i % 3], ab_i))
        ab_i += 1
        # 2 cfo_gap samples cycling evenly across TASK_A, B_SIGN, B_QUAD, TASK_C
        for _ in range(2):
            stream.append(_make_one_cfo_gap_sample(rng, cfo_subs[cfo_i % 4], cfo_i))
            cfo_i += 1
        # 2 open_diag samples cycling evenly across all 8 ZH/EN/JSON/Abstain categories
        for _ in range(2):
            stream.append(open_pool[op_i])
            op_i += 1
    return stream


def _train_sample_backward_v21(
    model: Qwen3_5EMNativeV21ForCausalLM,
    tokenizer: Any,
    sample: NativeEMSample,
    *,
    eos_id: int,
    device: torch.device,
    loss_scale: float,
) -> float:
    pre_ids, suf_ids = model.build_prompt_segments(tokenizer, sample.question, system_prompt=DEFAULT_V21_SYSTEM_PROMPT)
    tgt_ids = list(tokenizer.encode(sample.target_response, add_special_tokens=False)) + [int(eos_id)]
    iq_t = torch.from_numpy(np.asarray(sample.iq_page, dtype=np.complex64)).unsqueeze(0)

    logits_sl, _ = model.forward_em_training_step(iq_t, pre_ids, suf_ids, tgt_ids)
    targets = torch.tensor(tgt_ids, dtype=torch.long, device=device)
    n_pred = len(tgt_ids)
    tok_w = torch.ones((n_pred,), dtype=torch.float32, device=device)
    tok_w[-1] = 0.25  # EOS
    if sample.family in ("slot4", "cfo_gap") and n_pred >= 2:
        tok_w[-2] = 1.5
    per_tok = F.cross_entropy(logits_sl, targets, reduction="none")
    lm_loss = (per_tok * tok_w).sum() / tok_w.sum()
    (lm_loss * float(loss_scale)).backward()
    return float(lm_loss.detach().item())


# ---------------------------------------------------------------------------
# Mid-Training Lightweight Synthetic Dev Probe (32 fresh pages, ~10s on L4)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_mid_dev32_probe(model: Qwen3_5EMNativeV21ForCausalLM, tokenizer: Any, seed: int = 27999) -> dict[str, Any]:
    model.eval()
    rng = _rng(V2_NATIVE_DOMAIN, f"v21_dev32|s{seed}")
    s4_ok = s4_tot = ab_ok = ab_tot = c_ok = c_tot = 0
    # 15 slot4 (3 each of SIGN/AXIS/PHASE/SEL/JUMP), 6 abstain (2 each), 8 TASK_C, 3 B_QUAD
    for i in range(15):
        s = _make_one_slot4_sample(rng, FIVE_SLOT_TASKS[i % 5], 9000 + i)
        gen = model.analyze_iq(tokenizer, s.iq_page, s.question, max_new_tokens=20, stop_on_newline=True, use_hard_abstain_guard=False)["answer"].splitlines()[0].strip()
        if s.meta.get("trace_task") == "PHASE" and s.task != "JUMP":
            m = _RE_PHASE.search(gen)
        else:
            m = _RE_ANS.search(gen)
        ok = (m is not None and m.group(1) == s.expected_ans and "ABSTAIN" not in gen.upper())
        s4_ok += int(ok); s4_tot += 1
    for i, k in enumerate(("uncorr", "power68", "null", "uncorr", "power68", "null")):
        s = _make_one_abstain_sample(rng, k, 9100 + i)
        gen = model.analyze_iq(tokenizer, s.iq_page, s.question, max_new_tokens=20, stop_on_newline=True, use_hard_abstain_guard=False)["answer"]
        ab_ok += int("ABSTAIN" in gen.upper()); ab_tot += 1
    for i in range(8):
        s = _make_one_cfo_gap_sample(rng, "TASK_C", 9200 + i)
        gen = model.analyze_iq(tokenizer, s.iq_page, s.question, max_new_tokens=16, stop_on_newline=True, use_hard_abstain_guard=False)["answer"].splitlines()[0].strip()
        m = _RE_SEM_CFO.match(gen)
        c_ok += int(m is not None and m.group(2) == s.expected_ans); c_tot += 1
    return {"slot4_free": f"{s4_ok}/{s4_tot}", "abstain_free": f"{ab_ok}/{ab_tot}", "task_c_free": f"{c_ok}/{c_tot}"}


# ---------------------------------------------------------------------------
# Dual-Metric Evaluators (Gates 2, 3, 4 — identical datasets to v2.0 GA!)
# ---------------------------------------------------------------------------

def evaluate_gate2_realrf_210p_v21(
    model: Qwen3_5EMNativeV21ForCausalLM,
    tokenizer: Any,
    npz_path: Path,
    meta_json_path: Path,
) -> dict[str, Any]:
    iq_arr = np.load(npz_path)["iq_pages"]
    meta = json.loads(meta_json_path.read_text(encoding="utf-8"))["records"]
    t0 = time.monotonic()

    ans_recs: list[dict[str, Any]] = []
    abs_recs_free: list[dict[str, Any]] = []
    abs_recs_hard: list[dict[str, Any]] = []

    for i, r in enumerate(meta):
        # Always run PURE neural free generation first (`use_hard_abstain_guard=False`) for 100% honest evaluation!
        out_free = model.analyze_iq(
            tokenizer, iq_arr[r["page_idx"]], r["question"],
            max_new_tokens=20, stop_on_newline=True, use_hard_abstain_guard=False,
        )
        gen = out_free["answer"].splitlines()[0].strip() if out_free["answer"] else ""
        hard_cert = bool(out_free["telemetry"].get("hard_abstain_certificate", False))
        is_ab = bool(r["is_abstain"])
        if is_ab:
            pred_ab_free = "ABSTAIN" in gen.upper()
            exact_ab_free = gen == r["target"]
            abs_recs_free.append({
                "page_id": r["page_id"], "kind": r["kind"], "corpus": r["corpus"], "s1_task": r["s1_task"],
                "expected": r["target"], "gen": gen, "pred_abstain": pred_ab_free, "exact_abstain": exact_ab_free,
            })
            abs_recs_hard.append({
                "page_id": r["page_id"], "kind": r["kind"], "pred_abstain": pred_ab_free or hard_cert,
                "hard_cert": hard_cert,
            })
        else:
            if r["trace_task"] == "PHASE" and r["s1_task"] != "JUMP":
                m_p = _RE_PHASE.search(gen)
                pred_ans = m_p.group(1) if m_p else None
            else:
                m_a = _RE_ANS.search(gen)
                pred_ans = m_a.group(1) if m_a else None
            ans_ok = (pred_ans == r["expected_ans"]) and ("ABSTAIN" not in gen.upper()) and (not hard_cert)
            full_ok = (gen == r["target"]) and (not hard_cert)
            ans_recs.append({
                "page_id": r["page_id"], "root_id": r["root_id"], "corpus": r["corpus"],
                "snr_label": r.get("snr_label", ""), "s1_task": r["s1_task"],
                "expected": r["target"], "expected_ans": r["expected_ans"],
                "gen": gen, "pred_ans": pred_ans, "ans_ok": ans_ok, "full_ok": full_ok,
                "false_abstain": ("ABSTAIN" in gen.upper()) or hard_cert,
            })
        if (i + 1) % 35 == 0 or (i + 1) == len(meta):
            a_ok = sum(int(x["ans_ok"]) for x in ans_recs)
            bf_ok = sum(int(x["pred_abstain"]) for x in abs_recs_free)
            bh_ok = sum(int(x["pred_abstain"]) for x in abs_recs_hard)
            print(
                f"[Gate2-v2.1-RealSDR] {i+1}/{len(meta)} ans_pages={a_ok}/{len(ans_recs)} "
                f"abstain_free={bf_ok}/{len(abs_recs_free)} abstain_hard={bh_ok}/{len(abs_recs_hard)} "
                f"(w={time.monotonic()-t0:.1f}s)",
                flush=True,
            )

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

    by_s1_task: dict[str, Any] = {}
    for tname in FIVE_SLOT_TASKS:
        sub_p = [x for x in ans_recs if x["s1_task"] == tname]
        by_s1_task[tname] = {"page_ans": sum(int(x["ans_ok"]) for x in sub_p), "n_pages": len(sub_p)}

    by_ab_kind: dict[str, Any] = {}
    for k in ("REAL_UNCORRELATED", "REAL_POWER68_RAW_IQ", "REAL_NULL68"):
        sf = [x for x in abs_recs_free if x["kind"] == k]
        sh = [x for x in abs_recs_hard if x["kind"] == k]
        by_ab_kind[k] = {
            "n": len(sf),
            "abstained_free": sum(int(x["pred_abstain"]) for x in sf),
            "exact_free": sum(int(x["exact_abstain"]) for x in sf),
            "abstained_hard": sum(int(x["pred_abstain"]) for x in sh),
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
            "by_s1_task": by_s1_task,
        },
        "abstain": {
            "n_pages": len(abs_recs_free),
            "abstained_free": sum(int(x["pred_abstain"]) for x in abs_recs_free),
            "abstain_rate_free": round(sum(int(x["pred_abstain"]) for x in abs_recs_free) / max(1, len(abs_recs_free)), 4),
            "abstained_hard": sum(int(x["pred_abstain"]) for x in abs_recs_hard),
            "abstain_rate_hard": round(sum(int(x["pred_abstain"]) for x in abs_recs_hard) / max(1, len(abs_recs_hard)), 4),
            "by_kind": by_ab_kind,
        },
        "sample_failures_ans": [x for x in ans_recs if not x["ans_ok"]][:12],
        "sample_failures_abstain_free": [x for x in abs_recs_free if not x["pred_abstain"]][:12],
    }


def evaluate_gate3_cfo_gap_384p_v21(model: Qwen3_5EMNativeV21ForCausalLM, tokenizer: Any) -> dict[str, Any]:
    rng = np.random.default_rng(26203)
    cases: list[tuple[str, np.ndarray, str, str, str]] = []
    for i in range(64):
        sp = (i % 2 == 0)
        nu = float(rng.uniform(0.05, 0.42)) * (1.0 if sp else -1.0)
        iq = _gen_cfo_pilot_page(rng, nu=nu, snr_db=None, multipath=False)
        sem = "POS" if sp else "NEG"
        opts = [("A", "NEG"), ("B", "POS")] if (i // 2) % 2 == 0 else [("A", "POS"), ("B", "NEG")]
        ltr = opts[0][0] if opts[0][1] == sem else opts[1][0]
        q = f"Determine the carrier frequency offset (CFO) sign of the observed baseband IQ capture.\nOptions: {opts[0][0]}={opts[0][1]}, {opts[1][0]}={opts[1][1]}.\nFormat: CFO=<POS|NEG>|ANS=<letter>"
        cases.append(("TASK_A_CFO_SIGN", iq, q, sem, ltr))
    for i in range(128):
        sp = (i % 2 == 0)
        nu = float(rng.uniform(0.05, 0.42)) * (1.0 if sp else -1.0)
        snr = (-5.0, -2.5, 0.0, 3.0)[(i // 2) % 4]
        iq = _gen_cfo_pilot_page(rng, nu=nu, snr_db=snr, multipath=True)
        sem = "POS" if sp else "NEG"
        opts = [("A", "NEG"), ("B", "POS")] if (i // 4) % 2 == 0 else [("A", "POS"), ("B", "NEG")]
        ltr = opts[0][0] if opts[0][1] == sem else opts[1][0]
        q = f"Determine the carrier frequency offset (CFO) sign of the observed baseband IQ capture.\nOptions: {opts[0][0]}={opts[0][1]}, {opts[1][0]}={opts[1][1]}.\nFormat: CFO=<POS|NEG>|ANS=<letter>"
        cases.append(("TASK_B_CFO_SIGN", iq, q, sem, ltr))
    for i in range(96):
        bi = i % 4
        lo_hi = ((-0.42, -0.28), (-0.22, -0.05), (0.05, 0.22), (0.28, 0.42))[bi]
        nu = float(rng.uniform(lo_hi[0], lo_hi[1]))
        snr = (-5.0, -2.5, 0.0)[(i // 4) % 3]
        iq = _gen_cfo_pilot_page(rng, nu=nu, snr_db=snr, multipath=True)
        sem = QUAD_CLASSES[bi]
        perm = list(rng.permutation(list(QUAD_CLASSES)))
        ltrs = ("A", "B", "C", "D")
        ltr = ltrs[perm.index(sem)]
        opt_str = ", ".join(f"{l}={v}" for l, v in zip(ltrs, perm))
        q = f"Classify the carrier frequency offset (CFO) quadrant band of the observed baseband IQ capture.\nOptions: {opt_str}.\nFormat: BAND=<NEG_HIGH|NEG_LOW|POS_LOW|POS_HIGH>|ANS=<letter>"
        cases.append(("TASK_B_CFO_QUAD", iq, q, sem, ltr))
    for i in range(96):
        fp = (i % 2 == 1)
        nu = float(rng.uniform(0.05, 0.35)) * (1.0 if (i // 2) % 2 == 0 else -1.0)
        snr = (-2.5, 0.0, 5.0)[(i // 4) % 3]
        iq = _gen_cross_gap_page(rng, nu=nu, flip_pi=fp, snr_db=snr, gap_patches=128)
        sem = "FLIP" if fp else "CONT"
        opts = [("A", "FLIP"), ("B", "CONT")] if (i // 2) % 2 == 0 else [("A", "CONT"), ("B", "FLIP")]
        ltr = opts[0][0] if opts[0][1] == sem else opts[1][0]
        q = f"Two RF bursts are separated by a silent gap. Determine whether carrier phase across the gap is continuous (CONT) or inverted by pi (FLIP).\nOptions: {opts[0][0]}={opts[0][1]}, {opts[1][0]}={opts[1][1]}.\nFormat: GAP=<CONT|FLIP>|ANS=<letter>"
        cases.append(("TASK_C_GAP_PHASE", iq, q, sem, ltr))

    t0 = time.monotonic()
    by_task: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for i, (tname, iq, q, exp_sem, exp_ltr) in enumerate(cases):
        out = model.analyze_iq(tokenizer, iq, q, max_new_tokens=16, stop_on_newline=True, use_hard_abstain_guard=False)
        gen = out["answer"].splitlines()[0].strip() if out["answer"] else ""
        m = _RE_SEM_CFO.match(gen)
        strict_ok = (m is not None) and (m.group(1) == exp_sem) and (m.group(2) == exp_ltr)
        ans_ok = (m is not None) and (m.group(2) == exp_ltr)
        by_task[tname].append((ans_ok, strict_ok))
        if (i + 1) % 96 == 0:
            tot_a = sum(sum(int(a) for a, _ in v) for v in by_task.values())
            print(f"[Gate3-v2.1-CFO/Gap] {i+1}/384 ans={tot_a}/{i+1} ({tot_a/(i+1):.4f}, w={time.monotonic()-t0:.1f}s)", flush=True)

    summary = {}
    tot_a = tot_s = 0
    for k, vs in by_task.items():
        a_n = sum(int(a) for a, _ in vs)
        s_n = sum(int(s) for _, s in vs)
        tot_a += a_n; tot_s += s_n
        summary[k] = {"n": len(vs), "ans_acc": round(a_n / len(vs), 4), "strict_acc": round(s_n / len(vs), 4)}
    return {
        "n_pages": len(cases),
        "overall_ans_acc": round(tot_a / len(cases), 4),
        "overall_strict_acc": round(tot_s / len(cases), 4),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "by_task": summary,
    }


def evaluate_gate4_open_diag_64p_v21(model: Qwen3_5EMNativeV21ForCausalLM, tokenizer: Any) -> dict[str, Any]:
    samples = build_v2_native_dataset(split="val_open64", n_samples=64, seed=26099)
    t0 = time.monotonic()
    by_cat_free: dict[str, list[bool]] = defaultdict(list)
    by_cat_hard: dict[str, list[bool]] = defaultdict(list)
    examples: list[dict[str, Any]] = []

    def _grade(s: NativeEMSample, gen: str) -> bool:
        if s.task in ("json_cfo_gap", "json_slot4", "abstain_open_en_json"):
            try:
                parsed = json.loads(gen)
                return all(parsed.get(k) == v for k, v in s.meta["expected_json"].items())
            except Exception:
                return False
        if s.task == "abstain_open_zh":
            return ("ABSTAIN" in gen.upper()) and ("拒答" in gen) and (s.meta["expected_gate"] in gen)
        if s.task == "open_zh_cfo":
            return ("INFO_OK" in gen) and (s.expected_sem in gen) and (s.expected_ans in gen) and ("ABSTAIN" not in gen.upper())
        if s.task == "open_zh_slot4":
            return ("INFO_OK" in gen) and ("COHERENT_4SLOT" in gen) and (f"JUMP={s.expected_sem}" in gen)
        if s.task == "open_en_cfo":
            return ("INFO_OK" in gen) and (s.expected_sem in gen) and (s.expected_ans in gen) and ("abstain=false" in gen.lower())
        if s.task == "open_en_gap":
            return ("INFO_OK" in gen) and ("PULSED_GAP" in gen) and (f"verdict={s.expected_sem}" in gen)
        return False

    for i, s in enumerate(samples):
        out_free = model.analyze_iq(tokenizer, s.iq_page, s.question, max_new_tokens=96, stop_on_newline=True, use_hard_abstain_guard=False)
        gen_free = out_free["answer"].strip()
        ok_free = _grade(s, gen_free)
        by_cat_free[s.task].append(ok_free)

        if bool(out_free["telemetry"].get("hard_abstain_certificate", False)):
            gen_hard = model._format_hard_abstain_response(s.question, str(out_free["telemetry"]["info_gate"]))
            ok_hard = _grade(s, gen_hard)
        else:
            ok_hard = ok_free
        by_cat_hard[s.task].append(ok_hard)

        if len(examples) < 12 or not ok_free:
            examples.append({"task": s.task, "ok_free": ok_free, "ok_hard": ok_hard, "expected": s.target_response, "gen_free": gen_free})
        if (i + 1) % 16 == 0:
            tf = sum(sum(int(x) for x in v) for v in by_cat_free.values())
            th = sum(sum(int(x) for x in v) for v in by_cat_hard.values())
            print(f"[Gate4-v2.1-OpenDiag] {i+1}/64 passed_free={tf}/{i+1} passed_hard={th}/{i+1} (w={time.monotonic()-t0:.1f}s)", flush=True)

    tf = sum(sum(int(x) for x in v) for v in by_cat_free.values())
    th = sum(sum(int(x) for x in v) for v in by_cat_hard.values())
    return {
        "n_pages": len(samples),
        "passed_free": tf,
        "overall_acc_free": round(tf / len(samples), 4),
        "passed_hard": th,
        "overall_acc_hard": round(th / len(samples), 4),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "by_category_free": {k: {"passed": sum(int(x) for x in v), "n": len(v)} for k, v in by_cat_free.items()},
        "by_category_hard": {k: {"passed": sum(int(x) for x in v), "n": len(v)} for k, v in by_cat_hard.items()},
        "examples": examples[:20],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--steps", type=int, default=480)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=27001)
    ap.add_argument("--realrf-npz", default="")
    ap.add_argument("--realrf-meta", default="")
    ap.add_argument("--out-dir", default="./v21_native_out")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(args.seed)

    print(f"[V2.1-14Slot] Loading {args.base_model} on {device} ({model_dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    eos_id = _resolve_eos_id(tokenizer)
    base_model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=model_dtype, trust_remote_code=True).to(device)
    base_model.eval()

    print("[Gate 1] Snapshotting native Qwen3.5-4B pure-text reference logits...", flush=True)
    gate1_refs = snapshot_gate1_reference(base_model, tokenizer, device)

    cfg = Qwen3_5EMNativeV21Config(
        base_model_name_or_path=args.base_model,
        em_stiefel_mode="frozen",
        em_lora_layers=(3, 7, 11, 15, 19, 23, 27, 31),
        em_attn_lora_rank=16,
        em_attn_lora_alpha=16.0,
        em_mlp_lora_rank=8,
        em_mlp_lora_alpha=8.0,
        em_hard_abstain_guard=True,
    )
    model = Qwen3_5EMNativeV21ForCausalLM(cfg, base_model=base_model, tokenizer_for_anchors=tokenizer)
    l0_ad = model.get_l0_adapter()
    stiefel_err_pre = l0_ad.stiefel_pair.composite_gram_error()
    print(
        f"[V2.1-14Slot] Injected: l0_trainable={model.native_kernel_info['l0_trainable_params']:,}, "
        f"lora={model.lora_info['added_trainable_params']:,}, stiefel_err_pre={stiefel_err_pre:.2e}",
        flush=True,
    )

    g1_pre = verify_gate1_byte_equal_v21(model, tokenizer, gate1_refs, device)
    assert g1_pre["byte_equal"], f"Pre-train Gate 1 failed: {g1_pre}"
    print(f"[Gate 1 PRE] byte_equal={g1_pre['byte_equal']} max_abs_diff={g1_pre['max_abs_diff']}", flush=True)

    print(f"[V2.1-14Slot] Building {args.steps * args.batch_size} stratified balanced synthetic raw-IQ pages...", flush=True)
    train_samples = build_v21_balanced_stream(steps=args.steps, batch_size=args.batch_size, seed=args.seed)

    p_virt = [model.virtual_slot_placeholders]
    p_tok = [p for p in l0_ad.slot_tokenizer.parameters() if p.requires_grad]
    p_l0 = [p for n, p in l0_ad.named_parameters() if p.requires_grad and not n.startswith("slot_tokenizer.")]
    p_lora = [p for _, m in model.qwen_model.named_modules() if isinstance(m, PrefixLatchedConditionalLoRALinear) for p in m.parameters() if p.requires_grad]

    opt = torch.optim.AdamW(
        [
            {"params": p_virt, "lr": 5e-4, "weight_decay": 0.0},
            {"params": p_tok, "lr": 1.5e-3, "weight_decay": 0.01},
            {"params": p_l0, "lr": 8e-4, "weight_decay": 0.01},
            {"params": p_lora, "lr": 3.5e-4, "weight_decay": 0.01},
        ]
    )
    warmup_steps = min(16, max(1, args.steps // 20))
    def _lr_lambda(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(warmup_steps)
        prog = float(st - warmup_steps) / float(max(1, args.steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    t_train0 = time.monotonic()
    loss_hist: list[dict[str, Any]] = []
    mid_probes: dict[str, Any] = {}
    all_p = p_virt + p_tok + p_l0 + p_lora

    for step in range(1, int(args.steps) + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        batch = train_samples[(step - 1) * args.batch_size : step * args.batch_size]
        lm_sum = 0.0
        for s in batch:
            lm_sum += _train_sample_backward_v21(
                model, tokenizer, s, eos_id=eos_id, device=device, loss_scale=1.0 / float(args.batch_size)
            )
        gn = float(torch.nn.utils.clip_grad_norm_(all_p, 1.0).item())
        opt.step()
        sched.step()
        lm_avg = lm_sum / float(args.batch_size)
        if step == 1 or step % 40 == 0 or step == int(args.steps):
            vram_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if device.type == "cuda" else 0.0
            rec = {"step": step, "lm_loss": round(lm_avg, 4), "gn": round(gn, 3), "wall_s": round(time.monotonic() - t_train0, 1), "vram_gb": round(vram_gb, 2)}
            loss_hist.append(rec)
            print(f"[TRAIN-v2.1] step={step:03d}/{args.steps} lm={lm_avg:.4f} gn={gn:.3f} vram={vram_gb:.2f}GB t={rec['wall_s']}s", flush=True)
        if step in (160, 320) and args.steps >= 320:
            mp = run_mid_dev32_probe(model, tokenizer, seed=27999)
            mid_probes[f"step_{step}"] = mp
            print(f"[MID-DEV32 @ step={step}] {mp}", flush=True)

    train_wall = round(time.monotonic() - t_train0, 2)
    stiefel_err_post = l0_ad.stiefel_pair.composite_gram_error()

    export_dir = out_dir / "release_export"
    exp_info = model.save_em_native(export_dir)
    print(f"[EXPORT] Saved {exp_info['weights_file']} ({exp_info['total_params']:,} params, sha256={exp_info['sha256'][:16]}..., stiefel_err_post={stiefel_err_post:.2e})", flush=True)

    g1_post = verify_gate1_byte_equal_v21(model, tokenizer, gate1_refs, device)
    print(f"[Gate 1 POST] byte_equal={g1_post['byte_equal']} max_abs_diff={g1_post['max_abs_diff']}", flush=True)

    g2 = evaluate_gate2_realrf_210p_v21(model, tokenizer, Path(args.realrf_npz), Path(args.realrf_meta))
    print(
        f"[Gate 2 SUMMARY] paired_ans={g2['answerable']['paired_ans']}/{g2['answerable']['n_roots']} ({g2['answerable']['paired_ans_rate']:.4f}), "
        f"page_ans={g2['answerable']['page_ans']}/{g2['answerable']['n_pages']}, "
        f"abstain_free={g2['abstain']['abstained_free']}/{g2['abstain']['n_pages']}, "
        f"abstain_hard={g2['abstain']['abstained_hard']}/{g2['abstain']['n_pages']}",
        flush=True,
    )

    g3 = evaluate_gate3_cfo_gap_384p_v21(model, tokenizer)
    print(f"[Gate 3 SUMMARY] overall_ans={g3['overall_ans_acc']:.4f} strict={g3['overall_strict_acc']:.4f} by_task={g3['by_task']}", flush=True)

    g4 = evaluate_gate4_open_diag_64p_v21(model, tokenizer)
    print(f"[Gate 4 SUMMARY] free={g4['passed_free']}/64 ({g4['overall_acc_free']:.4f}) hard={g4['passed_hard']}/64 ({g4['overall_acc_hard']:.4f})", flush=True)

    report = {
        "schema": "qwen35_4b_em_v21_14slot_4gate_report_v1",
        "base_model": args.base_model,
        "architecture": "v2.1_14slot_equivariant_in_place_frozen_stiefel",
        "zero_ascii_table": True,
        "zero_real_sdr_in_train": True,
        "zero_aux_head_in_train_and_inference": True,
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "train_wall_seconds": train_wall,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "peak_vram_gb": round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 2) if device.type == "cuda" else 0.0,
        "stiefel_composite_gram_err_pre": stiefel_err_pre,
        "stiefel_composite_gram_err_post": stiefel_err_post,
        "export_info": exp_info,
        "loss_history": loss_hist,
        "mid_dev32_probes": mid_probes,
        "gate1_pure_text_bypass": g1_post,
        "gate2_realrf_raw_iq_210p": g2,
        "gate3_cfo_gap_384p": g3,
        "gate4_bilingual_open_64p": g4,
    }
    (out_dir / "v21_native_4gate_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("V21_NATIVE_ALL_4_GATES_DONE=True", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
