"""Stage 24B (Track 1): Native Continuous-IQ Bridge Pilot (Semantic-First Grounded Trace + Zero-Frozen-Layer Bridge).

Evaluates whether repairing the Stage 24A-v2 L0->L31 disconnect + OptionOrder XOR saddle point
enables real `Qwen/Qwen3.5-4B` (BF16) to solve ALL 4 Stage 24A tasks (`TASK_A, B_SIGN, B_QUAD, C`)
from raw continuous 256-patch complex IQ with **ZERO ASCII tables** and strict `byte_equal = True`!
"""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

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

PKG_PARENT = Path(__file__).resolve().parents[1]
REPO_DIR = Path(os.environ.get("EMFF_REPO_DIR", str(PKG_PARENT / "EM-FloatFormer")))
for p in (PKG_PARENT, REPO_DIR, Path("/content")):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from research.stage20_rcg_rnd.lora_cache_s20 import (  # noqa: E402
    ModalityGateState,
    load_s20_host_bundle,
    modality_gate_context,
    resolve_primary_eos_id,
)
from research.stage22_host_1a_v2.option_i_mlp_lora_s22a_v2 import (  # noqa: E402
    collect_p33_split_lora_params,
)

from stage24_em_native_gdn.benchmarks.low_snr_coherent_cfo import (  # noqa: E402
    S24APageSpec,
    build_stage24a_train_and_eval_sets,
    evaluate_dsp_baselines_on_suite,
)
from stage24_em_native_gdn.operators.complex_patch_encoder import ComplexIQPatchEncoder  # noqa: E402
from stage24_em_native_gdn.operators.gauge_rotary_gdn import (  # noqa: E402
    Stage24SessionState,
    build_dual_gate_masks,
    stage24_session_context,
)
from stage24_em_native_gdn.operators.hermitian_l24_bridge import (  # noqa: E402
    Stage24BL0HermitianAdapter,
    collect_stage24b_params,
    inject_stage24b_hermitian_bridge,
)
from stage24_em_native_gdn.stage24a_five_arm_pilot import (  # noqa: E402
    GATE3_BYPASS_PROMPTS,
    _inject_host_lora_for_model,
    snapshot_gate3_bypass_reference,
    verify_gate3_byte_equal_bypass,
)

S24B_SYSTEM_PROMPT: str = (
    "You are an electromagnetic baseband signal decoder. Read the continuous IQ patches inside <iq_signal>...</iq_signal> "
    "before the query. First output the physical semantic state, then map it to the matching option letter:\n"
    "- CFO sign: CFO=<POS|NEG>|ANS=<A|B>\n"
    "- CFO quadrant: BAND=<NEG_HIGH|NEG_LOW|POS_LOW|POS_HIGH>|ANS=<A|B|C|D>\n"
    "- Cross-gap phase: GAP=<CONT|FLIP>|ANS=<A|B>\n"
    "Output only that single line."
)
S24B_SIGNAL_SENTINEL: str = "<<<S24B_IQ_CONTINUOUS_SPAN>>>"

QUAD_CLASSES = ("NEG_HIGH", "NEG_LOW", "POS_LOW", "POS_HIGH")
_RE_ANS = re.compile(r"ANS=([ABCD])\b")
_RE_SEM = re.compile(r"^(?:CFO|BAND|GAP)=([A-Z_]+)\|ANS=([ABCD])$")


def make_semantic_first_target(page: S24APageSpec) -> str:
    if page.task in ("TASK_A_CFO_SIGN", "TASK_B_CFO_SIGN"):
        return f"CFO={page.semantic_label}|ANS={page.gold_letter}"
    if page.task == "TASK_B_CFO_QUAD":
        return f"BAND={page.semantic_label}|ANS={page.gold_letter}"
    if page.task == "TASK_C_GAP_PHASE":
        return f"GAP={page.semantic_label}|ANS={page.gold_letter}"
    raise ValueError(page.task)


def render_s24b_segments(tokenizer: Any, user_suffix: str) -> tuple[list[int], list[int]]:
    user_msg = f"Observed RF baseband IQ capture:\n<iq_signal>\n{S24B_SIGNAL_SENTINEL}\n</iq_signal>\n{user_suffix}"
    msgs = [
        {"role": "system", "content": S24B_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    try:
        rendered = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pre_txt, suf_txt = rendered.split(S24B_SIGNAL_SENTINEL, 1)
    return (
        list(tokenizer.encode(pre_txt, add_special_tokens=False)),
        list(tokenizer.encode(suf_txt, add_special_tokens=False)),
    )


def _find_l0_adapter(model: nn.Module) -> Stage24BL0HermitianAdapter:
    for _, mod in model.named_modules():
        if isinstance(mod, Stage24BL0HermitianAdapter):
            return mod
    raise RuntimeError("Stage24BL0HermitianAdapter not found on model")


def _compute_aux_physical_loss(l0_ad: Stage24BL0HermitianAdapter, page: S24APageSpec) -> torch.Tensor:
    pooled = l0_ad._last_pooled_em_state
    assert pooled is not None, "Expected L0 pooled_em_state inside active EM forward"
    dev = pooled.device
    if page.task in ("TASK_A_CFO_SIGN", "TASK_B_CFO_SIGN"):
        y = torch.tensor([1 if page.semantic_label == "POS" else 0], dtype=torch.long, device=dev)
        return F.cross_entropy(l0_ad.aux_head_cfo_sign(pooled), y)
    if page.task == "TASK_B_CFO_QUAD":
        y = torch.tensor([QUAD_CLASSES.index(page.semantic_label)], dtype=torch.long, device=dev)
        return F.cross_entropy(l0_ad.aux_head_cfo_quad(pooled), y)
    if page.task == "TASK_C_GAP_PHASE":
        y = torch.tensor([1 if page.semantic_label == "FLIP" else 0], dtype=torch.long, device=dev)
        return F.cross_entropy(l0_ad.aux_head_gap_phase(pooled), y)
    return torch.zeros((), device=dev, dtype=torch.float32)


def _train_page_backward_s24b(
    model: nn.Module,
    l0_ad: Stage24BL0HermitianAdapter,
    tokenizer: Any,
    page: S24APageSpec,
    *,
    patch_encoder: ComplexIQPatchEncoder,
    eos_id: int,
    device: torch.device,
    model_dtype: torch.dtype,
    loss_scale: float,
    aux_weight: float,
) -> tuple[float, float]:
    pre_ids, suf_ids = render_s24b_segments(tokenizer, page.query_suffix)
    target_str = make_semantic_first_target(page)
    tgt_ids = list(tokenizer.encode(target_str, add_special_tokens=False)) + [int(eos_id)]

    embed_layer = model.get_input_embeddings()
    pre_e = embed_layer(torch.tensor([pre_ids], dtype=torch.long, device=device)).to(dtype=model_dtype)
    iq_t = torch.from_numpy(np.asarray(page.iq_page, dtype=np.complex64)).to(device=device).unsqueeze(0)
    sig_e = patch_encoder(iq_t).to(dtype=model_dtype)
    suf_e = embed_layer(torch.tensor([suf_ids], dtype=torch.long, device=device)).to(dtype=model_dtype)
    # Teacher forcing: append tgt[:-1] to predict tgt[:] starting from last prompt token
    tgt_in_ids = tgt_ids[:-1]
    tgt_e = embed_layer(torch.tensor([tgt_in_ids], dtype=torch.long, device=device)).to(dtype=model_dtype)

    full_emb = torch.cat((pre_e, sig_e, suf_e, tgt_e), dim=1)
    full_len = int(full_emb.shape[1])
    n_pre, n_sig = len(pre_ids), int(sig_e.shape[1])
    prompt_len = n_pre + n_sig + len(suf_ids)

    sig_mask = torch.zeros((1, full_len), dtype=torch.bool, device=device)
    sig_mask[:, n_pre : n_pre + n_sig] = True
    m_span, m_lat, _ = build_dual_gate_masks(sig_mask)
    attn_mask = torch.ones((1, full_len), dtype=torch.long, device=device)
    pos_ids = torch.arange(full_len, dtype=torch.long, device=device).unsqueeze(0)

    lora_gate = ModalityGateState(mode="prefix_latched", gate_mask=m_lat, clean_bypass=False)
    s24_ctx = Stage24SessionState(em_active=True, signal_span_mask=m_span, latched_mask=m_lat)

    n_pred = len(tgt_ids)
    with modality_gate_context(lora_gate), stage24_session_context(s24_ctx):
        out = model(
            inputs_embeds=full_emb,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            use_cache=False,
            return_dict=True,
        )
        logits_slice = out.logits[0, prompt_len - 1 : prompt_len - 1 + n_pred, :].to(torch.float32)
        targets = torch.tensor(tgt_ids, dtype=torch.long, device=device)
        # Upweight the final answer letter token (tgt_ids[-2]) and semantic tokens equally!
        tok_w = torch.ones((n_pred,), dtype=torch.float32, device=device)
        tok_w[-1] = 0.25  # EOS
        if n_pred >= 2:
            tok_w[-2] = 2.0  # Final option letter
        per_tok = F.cross_entropy(logits_slice, targets, reduction="none")
        lm_loss = (per_tok * tok_w).sum() / tok_w.sum()
        aux_loss = _compute_aux_physical_loss(l0_ad, page) if aux_weight > 0.0 else torch.zeros((), device=device)
        total_loss = lm_loss + float(aux_weight) * aux_loss
        (total_loss * float(loss_scale)).backward()
        return float(lm_loss.detach().item()), float(aux_loss.detach().item())


@torch.no_grad()
def evaluate_s24b_free_generate(
    model: nn.Module,
    tokenizer: Any,
    eval_pages: Sequence[S24APageSpec],
    *,
    patch_encoder: ComplexIQPatchEncoder,
    eos_id: int,
    device: torch.device,
    model_dtype: torch.dtype,
    max_new_tokens: int = 16,
    label: str = "H_V2B",
) -> dict[str, Any]:
    """Strict native autoregressive greedy decode (ZERO auxiliary head used at inference!)."""
    model.eval()
    patch_encoder.eval()
    embed_layer = model.get_input_embeddings()
    stop_ids = {int(eos_id)}
    if getattr(tokenizer, "eos_token_id", None) is not None:
        stop_ids.add(int(tokenizer.eos_token_id))
    nl_ids = tokenizer.encode("\n", add_special_tokens=False)
    if len(nl_ids) == 1:
        stop_ids.add(int(nl_ids[0]))

    records: list[dict[str, Any]] = []
    t0 = time.monotonic()
    for idx, page in enumerate(eval_pages):
        pre_ids, suf_ids = render_s24b_segments(tokenizer, page.query_suffix)
        pre_e = embed_layer(torch.tensor([pre_ids], dtype=torch.long, device=device)).to(dtype=model_dtype)
        iq_t = torch.from_numpy(np.asarray(page.iq_page, dtype=np.complex64)).to(device=device).unsqueeze(0)
        sig_e = patch_encoder(iq_t).to(dtype=model_dtype)
        suf_e = embed_layer(torch.tensor([suf_ids], dtype=torch.long, device=device)).to(dtype=model_dtype)

        cur_emb = torch.cat((pre_e, sig_e, suf_e), dim=1)
        n_pre, n_sig = len(pre_ids), int(sig_e.shape[1])
        gen_ids: list[int] = []

        # Simple KV-free exact greedy loop (short 10-token trace -> ~0.35s/page on L4, 100% cache-bug-proof!)
        for _ in range(max_new_tokens):
            seq_len = int(cur_emb.shape[1])
            sig_mask = torch.zeros((1, seq_len), dtype=torch.bool, device=device)
            sig_mask[:, n_pre : n_pre + n_sig] = True
            m_span, m_lat, _ = build_dual_gate_masks(sig_mask)
            attn_mask = torch.ones((1, seq_len), dtype=torch.long, device=device)
            pos_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
            lg = ModalityGateState(mode="prefix_latched", gate_mask=m_lat, clean_bypass=False)
            sc = Stage24SessionState(em_active=True, signal_span_mask=m_span, latched_mask=m_lat)
            with modality_gate_context(lg), stage24_session_context(sc):
                out = model(
                    inputs_embeds=cur_emb, attention_mask=attn_mask, position_ids=pos_ids,
                    use_cache=False, return_dict=True,
                )
            nxt = int(torch.argmax(out.logits[0, -1, :]).item())
            if nxt in stop_ids:
                break
            gen_ids.append(nxt)
            nxt_e = embed_layer(torch.tensor([[nxt]], dtype=torch.long, device=device)).to(dtype=model_dtype)
            cur_emb = torch.cat((cur_emb, nxt_e), dim=1)

        raw_txt = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        first_line = raw_txt.splitlines()[0].strip() if raw_txt else ""
        expected_line = make_semantic_first_target(page)
        m_full = _RE_SEM.match(first_line)
        m_ans = _RE_ANS.search(first_line)
        pred_sem = m_full.group(1) if m_full else None
        pred_ltr = m_full.group(2) if m_full else (m_ans.group(1) if m_ans else None)

        strict_ok = (first_line == expected_line)
        ans_ok = (pred_ltr == page.gold_letter)
        sem_ok = (pred_sem == page.semantic_label)
        records.append(
            {
                "page_id": page.page_id,
                "root_id": page.root_id,
                "task": page.task,
                "snr_db": page.snr_db,
                "unseen_cfo_band": page.unseen_cfo_band,
                "semantic_label": page.semantic_label,
                "gold_letter": page.gold_letter,
                "expected_line": expected_line,
                "gen_line": first_line,
                "pred_sem": pred_sem,
                "pred_letter": pred_ltr,
                "strict_ok": strict_ok,
                "ans_ok": ans_ok,
                "sem_ok": sem_ok,
            }
        )
        if (idx + 1) % 64 == 0 or (idx + 1) == len(eval_pages):
            cur_a = sum(int(r["ans_ok"]) for r in records) / float(len(records))
            cur_s = sum(int(r["strict_ok"]) for r in records) / float(len(records))
            print(f"[S24B-EVAL:{label}] {idx+1}/{len(eval_pages)} strict={cur_s:.4f} ans={cur_a:.4f} (w={time.monotonic()-t0:.1f}s)", flush=True)

    by_task: dict[str, dict[str, Any]] = {}
    for task in ("TASK_A_CFO_SIGN", "TASK_B_CFO_SIGN", "TASK_B_CFO_QUAD", "TASK_C_GAP_PHASE"):
        sub = [r for r in records if r["task"] == task]
        if not sub:
            continue
        roots: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in sub:
            roots[int(r["root_id"])].append(r)
        by_task[task] = {
            "n_pages": len(sub),
            "n_roots": len(roots),
            "strict_acc": round(sum(int(r["strict_ok"]) for r in sub) / float(len(sub)), 4),
            "ans_acc": round(sum(int(r["ans_ok"]) for r in sub) / float(len(sub)), 4),
            "sem_acc": round(sum(int(r["sem_ok"]) for r in sub) / float(len(sub)), 4),
            "paired_strict_exact": round(sum(1 for rs in roots.values() if all(x["strict_ok"] for x in rs)) / float(max(1, len(roots))), 4),
            "pred_letters": dict(Counter(r["pred_letter"] for r in sub)),
        }
    return {
        "label": label,
        "n_pages": len(records),
        "overall_strict_acc": round(sum(int(r["strict_ok"]) for r in records) / float(len(records)), 4),
        "overall_ans_acc": round(sum(int(r["ans_ok"]) for r in records) / float(len(records)), 4),
        "overall_sem_acc": round(sum(int(r["sem_ok"]) for r in records) / float(len(records)), 4),
        "by_task": by_task,
        "eval_wall_seconds": round(time.monotonic() - t0, 2),
        "records": records,
    }


def run_stage24b_gpu(
    *,
    out_json: Path,
    ckpt_out: Path | None,
    seed: int = 24001,
    steps: int = 128,
    grad_accum: int = 8,
    phase1_steps: int = 24,
    lr_peak: float = 2.5e-4,
    lr_end: float = 2.5e-5,
) -> dict[str, Any]:
    t0 = time.monotonic()
    use_cuda = torch.cuda.is_available()
    dev_str = "cuda" if use_cuda else "cpu"
    dtype_str = "bfloat16" if use_cuda else "float32"

    train_pages, eval_pages = build_stage24a_train_and_eval_sets(train_pages_total=steps * grad_accum, seed=seed)
    dsp_baselines = evaluate_dsp_baselines_on_suite(eval_pages)

    bundle = load_s20_host_bundle(device=dev_str, dtype_str=dtype_str, mock=False)
    model, tokenizer, device, model_dtype = bundle.model, bundle.tokenizer, bundle.device, bundle.dtype
    eos_id = resolve_primary_eos_id(model, tokenizer)
    for p in model.parameters():
        p.requires_grad_(False)

    ref_snaps = snapshot_gate3_bypass_reference(model, tokenizer, device, prompts=GATE3_BYPASS_PROMPTS)
    _inject_host_lora_for_model(model, init_seed=seed, is_real_4b=True)
    bridge_info = inject_stage24b_hermitian_bridge(model, use_resonant_bank=True, seed=seed)
    l0_ad = _find_l0_adapter(model)
    patch_enc = ComplexIQPatchEncoder(patch_len=32, hidden_size=2560, seed=seed).to(device)

    bypass_pre = verify_gate3_byte_equal_bypass(model, tokenizer, device, ref_snaps)
    if not bypass_pre["passed"]:
        raise RuntimeError(f"Pre-training Gate 3 byte_equal FAILED: {bypass_pre}")

    lora_params = [p for _, p in collect_p33_split_lora_params(model)["all"]]
    v2b_groups = collect_stage24b_params(model)
    enc_params = [p for p in patch_enc.parameters() if p.requires_grad]

    param_groups = [
        {"name": "lora", "params": lora_params, "lr_mult": 1.0, "lr": lr_peak},
        {"name": "l0", "params": [p for _, p in v2b_groups["l0"]], "lr_mult": 1.5, "lr": lr_peak * 1.5},
        {"name": "omega", "params": [p for _, p in v2b_groups["omega"]], "lr_mult": 1.5, "lr": lr_peak * 1.5},
        {"name": "bridge", "params": [p for _, p in v2b_groups["bridge"]], "lr_mult": 2.5, "lr": lr_peak * 2.5},
        {"name": "aux", "params": [p for _, p in v2b_groups["aux"]], "lr_mult": 2.5, "lr": lr_peak * 2.5},
        {"name": "patch_enc", "params": enc_params, "lr_mult": 0.5, "lr": lr_peak * 0.5},
    ]
    total_trainable = sum(int(p.numel()) for pg in param_groups for p in pg["params"])
    optimizer = torch.optim.AdamW(param_groups, lr=lr_peak, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    patch_enc.train()

    probe_pages: list[S24APageSpec] = []
    for tname in ("TASK_A_CFO_SIGN", "TASK_B_CFO_SIGN", "TASK_B_CFO_QUAD", "TASK_C_GAP_PHASE"):
        probe_pages.extend([p for p in eval_pages if p.task == tname][:8])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    warmup = 6
    step_logs: list[dict[str, Any]] = []
    print(
        f"[S24B-H_V2B] START seed={seed} steps={steps}x{grad_accum} phase1={phase1_steps} "
        f"trainable={total_trainable:,} bridge_layers={bridge_info['bridge_layers']}",
        flush=True,
    )

    for st in range(1, steps + 1):
        if st <= warmup:
            lr_cur = lr_peak * (float(st) / float(warmup))
        else:
            prog = float(st - warmup) / float(max(1, steps - warmup))
            lr_cur = lr_end + 0.5 * (lr_peak - lr_end) * (1.0 + math.cos(math.pi * prog))

        # Two-phase anti-collapse schedule:
        #   Phase 1 (st <= phase1_steps): strong aux alignment (0.50) + gentle LoRA (0.35x) so Bridge & L0 align FIRST!
        #   Phase 2 (st > phase1_steps): full E2E LoRA + Bridge + L0 with light aux regularizer (0.10)!
        aux_w = 0.50 if st <= phase1_steps else 0.10
        lora_phase_mult = 0.35 if st <= phase1_steps else 1.0
        for pg in optimizer.param_groups:
            mult = float(pg["lr_mult"]) * (lora_phase_mult if pg["name"] == "lora" else 1.0)
            pg["lr"] = lr_cur * mult

        optimizer.zero_grad(set_to_none=True)
        batch = train_pages[(st - 1) * grad_accum : st * grad_accum]
        lm_sum, aux_sum = 0.0, 0.0
        for page in batch:
            lm_v, ax_v = _train_page_backward_s24b(
                model, l0_ad, tokenizer, page,
                patch_encoder=patch_enc, eos_id=eos_id,
                device=device, model_dtype=model_dtype,
                loss_scale=1.0 / float(grad_accum), aux_weight=aux_w,
            )
            lm_sum += lm_v
            aux_sum += ax_v

        gn_map: dict[str, float] = {}
        for pg in optimizer.param_groups:
            gn_map[str(pg["name"])] = round(float(torch.nn.utils.clip_grad_norm_(pg["params"], 1.0).item()), 3)
        optimizer.step()

        if st in (1, 8, 16, 24, 32, 48, 64, 80, 96, 112, steps):
            rec = {
                "step": st,
                "lr": round(lr_cur, 7),
                "lm_loss": round(lm_sum / float(grad_accum), 4),
                "aux_loss": round(aux_sum / float(grad_accum), 4),
                "aux_w": aux_w,
                "gn": gn_map,
                "wall_s": round(time.monotonic() - t0, 1),
            }
            step_logs.append(rec)
            print(
                f"[S24B-H_V2B] st={st:03d}/{steps} lm={rec['lm_loss']:.4f} aux={rec['aux_loss']:.4f} "
                f"gn={json.dumps(gn_map)} (w={rec['wall_s']}s)",
                flush=True,
            )

        if st in (32, 64, 96) and st < steps:
            model.gradient_checkpointing_disable()
            pr = evaluate_s24b_free_generate(
                model, tokenizer, probe_pages, patch_encoder=patch_enc,
                eos_id=eos_id, device=device, model_dtype=model_dtype, label=f"H_V2B_st{st}",
            )
            print(
                f"[S24B-PROBE] st={st:03d} strict={pr['overall_strict_acc']:.4f} ans={pr['overall_ans_acc']:.4f} "
                f"by_task={json.dumps({k: v['ans_acc'] for k, v in pr['by_task'].items()})}",
                flush=True,
            )
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.train()
            patch_enc.train()

    train_wall = time.monotonic() - t0
    peak_res_gib = float(torch.cuda.max_memory_reserved(device)) / (1024**3) if device.type == "cuda" else 0.0
    model.gradient_checkpointing_disable()

    eval_res = evaluate_s24b_free_generate(
        model, tokenizer, eval_pages, patch_encoder=patch_enc,
        eos_id=eos_id, device=device, model_dtype=model_dtype, label="H_V2B_384P",
    )
    bypass_post = verify_gate3_byte_equal_bypass(model, tokenizer, device, ref_snaps)

    if ckpt_out is not None:
        ckpt_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "spec_id": "EMFF-STAGE24B-HERMITIAN-BRIDGE-V1",
                "seed": seed,
                "bridge_info": bridge_info,
                "l0_and_bridge_params": {
                    k: v.detach().cpu()
                    for g in ("l0", "omega", "bridge")
                    for k, v in v2b_groups[g]
                },
                "patch_encoder": {k: v.detach().cpu() for k, v in patch_enc.state_dict().items()},
                "lora_params": {k: v.detach().cpu() for k, v in collect_p33_split_lora_params(model)["all"]},
            },
            ckpt_out,
        )

    summary = {
        "spec_id": "EMFF-STAGE24B-HERMITIAN-BRIDGE-V1",
        "seed": seed,
        "steps": steps,
        "grad_accum": grad_accum,
        "phase1_steps": phase1_steps,
        "trainable_params": total_trainable,
        "bridge_info": bridge_info,
        "train_wall_seconds": round(train_wall, 2),
        "peak_vram_reserved_gib": round(peak_res_gib, 3),
        "step_logs": step_logs,
        "dsp_eval_baselines": dsp_baselines,
        "gate3_bypass_pre": bypass_pre,
        "gate3_bypass_post": bypass_post,
        "eval_summary": {k: v for k, v in eval_res.items() if k != "records"},
        "eval_records": eval_res["records"],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[S24B-H_V2B] DONE strict={eval_res['overall_strict_acc']:.4f} ans={eval_res['overall_ans_acc']:.4f} "
        f"sem={eval_res['overall_sem_acc']:.4f} byte_eq={bypass_post['passed']} vram={peak_res_gib:.2f}GiB",
        flush=True,
    )
    del model, optimizer, patch_enc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=24001)
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--phase1-steps", type=int, default=24)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt-out", type=Path, default=None)
    args = ap.parse_args()
    run_stage24b_gpu(
        out_json=args.out,
        ckpt_out=args.ckpt_out,
        seed=args.seed,
        steps=args.steps,
        grad_accum=args.grad_accum,
        phase1_steps=args.phase1_steps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
