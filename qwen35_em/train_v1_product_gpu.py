"""Track 2 v1.0 Production Fine-Tuning & 4-Gate Release Verification on Real Qwen/Qwen3.5-4B (L4/A100 BF16).

Warm-starts from Stage 23A-v3 (`140/140 = 100.0%` zero-shot real hardware SDR RF) and trains
Prefix-Latched Conditional 8L QKVO+MLP LoRA (`4,882,432` FP32 params, strict pure-text `byte_equal=True`)
on a balanced mixture of:
  - 37.5% Synthetic Stage 23A-v3 Classic 5-Task + Abstain Replay (ZERO real SDR pages in training!)
  - 62.5% Unified Frontend v2 Coherent CFO/Gap + Bilingual (ZH/EN) Open RF Diagnosis + JSON + Honest Abstain

Runs the full 4-Gate Production Release Audit BEFORE releasing GPU:
  Gate 1: Strict Pure-Text `byte_equal = True` (incl. deceptive `<iq_signal>`) + ZH/EN chat sanity
  Gate 2: Zero-Shot Real Hardware SDR RF 210p (`CTTC_X310 + ADALM_PLUTO + SDR_OFDM`, 140 answerable + 70 abstain)
  Gate 3: Stage 24A 384p Coherent CFO & Cross-Gap (`TASK_A, B_SIGN, B_QUAD, C` via Unified Frontend v2)
  Gate 4: Bilingual Open RF Diagnosis + Valid JSON Telemetry + Honest Abstain (64p held-out)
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
import torch.nn.functional as F

try:
    from safetensors.torch import save_file as safetensors_save_file
    _HAS_SAFETENSORS = True
except Exception:
    _HAS_SAFETENSORS = False

# Flexible path resolution (local Windows or Colab `/content`)
for p in (
    Path(__file__).resolve().parents[1],
    Path("/content"),
    Path("/content/Qwen3.5-4B-EM"),
    Path("/content/EM-FloatFormer"),
    Path(os.environ.get("EMFF_REPO_DIR", "./EM-FloatFormer")),
):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from qwen35_em.dataset_builder_v1 import (  # noqa: E402
    EMProdSample,
    build_v1_product_instruction_dataset,
)
from qwen35_em.em_operator_frontend import EMSignalOperatorFrontend  # noqa: E402
from qwen35_em.modeling_qwen3_5_em import (  # noqa: E402
    DEFAULT_EM_SYSTEM_PROMPT_V2,
    Qwen3_5EMForCausalLM,
    hash_adapter_state_dict,
)
from research.stage20_rcg_rnd.lora_cache_s20 import (  # noqa: E402
    ModalityGateState,
    load_s20_host_bundle,
    modality_gate_context,
    resolve_primary_eos_id,
)
from research.stage22_host_1a_v2.option_i_mlp_lora_s22a_v2 import (  # noqa: E402
    collect_p33_split_lora_params,
    inject_p33_arm1_qkvo_plus_mlp_lora,
)
from stage24_em_native_gdn.benchmarks.low_snr_coherent_cfo import (  # noqa: E402
    build_stage24a_train_and_eval_sets,
)
from stage24_em_native_gdn.stage24a_five_arm_pilot import (  # noqa: E402
    GATE3_BYPASS_PROMPTS,
    snapshot_gate3_bypass_reference,
    verify_gate3_byte_equal_bypass,
)

_RE_ANS = re.compile(r"ANS=([ABCD])\b")


def _load_s23_lora_into_model(model: torch.nn.Module, ckpt_path: Path) -> str:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["lora_state_dict"] if "lora_state_dict" in ck else ck
    named = dict(collect_p33_split_lora_params(model)["all"])
    suffix_map = {k[k.index("layers.") :]: v for k, v in named.items() if "layers." in k}
    loaded = 0
    with torch.no_grad():
        for k, t in sd.items():
            p = named.get(k)
            if p is None and "layers." in k:
                p = suffix_map.get(k[k.index("layers.") :])
            if p is None:
                continue
            p.copy_(t.to(device=p.device, dtype=p.dtype))
            loaded += 1
    if loaded != len(named):
        raise RuntimeError(f"Warm-start load mismatch: {loaded}/{len(named)}")
    return hash_adapter_state_dict({k: v.detach().cpu() for k, v in named.items()})


def _train_text_sample_backward(
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    system_prompt: str,
    signal_frame: str,
    user_question: str,
    target_response: str,
    eos_id: int,
    device: torch.device,
    loss_scale: float,
) -> float:
    pre_ids, sig_ids, suf_ids = Qwen3_5EMForCausalLM.build_em_chat_input_ids(
        tokenizer, signal_frame, user_question, system_prompt=system_prompt
    )
    tgt_ids = list(tokenizer.encode(target_response, add_special_tokens=False)) + [int(eos_id)]
    prompt_ids = pre_ids + sig_ids + suf_ids
    full_ids = prompt_ids + tgt_ids[:-1]

    n_pre, n_sig, n_prompt = len(pre_ids), len(sig_ids), len(prompt_ids)
    full_len = len(full_ids)
    sig_mask = torch.zeros((1, full_len), dtype=torch.bool, device=device)
    sig_mask[:, n_pre : n_pre + n_sig] = True
    m_lat = sig_mask.to(dtype=torch.int32).cumsum(dim=1) > 0

    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    attn_mask = torch.ones_like(inp)
    pos_ids = torch.arange(full_len, dtype=torch.long, device=device).unsqueeze(0)
    gate = ModalityGateState(mode="prefix_latched", gate_mask=m_lat, clean_bypass=False)

    with modality_gate_context(gate):
        out = model(
            input_ids=inp, attention_mask=attn_mask, position_ids=pos_ids,
            use_cache=False, return_dict=True,
        )
        n_pred = len(tgt_ids)
        logits_slice = out.logits[0, n_prompt - 1 : n_prompt - 1 + n_pred, :].to(torch.float32)
        targets = torch.tensor(tgt_ids, dtype=torch.long, device=device)
        loss = F.cross_entropy(logits_slice, targets)
        (loss * float(loss_scale)).backward()
        return float(loss.detach().item())


@torch.no_grad()
def _greedy_generate_em(
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    system_prompt: str,
    signal_frame: str,
    user_question: str,
    eos_id: int,
    device: torch.device,
    max_new_tokens: int = 96,
) -> str:
    """Exact KV-free greedy decode matching battle-tested Stage 22/23/24B (100% M-RoPE & transformers-version proof)."""
    pre_ids, sig_ids, suf_ids = Qwen3_5EMForCausalLM.build_em_chat_input_ids(
        tokenizer, signal_frame, user_question, system_prompt=system_prompt
    )
    seq = list(pre_ids) + list(sig_ids) + list(suf_ids)
    n_pre, n_sig = len(pre_ids), len(sig_ids)

    stop_ids = {int(eos_id)}
    if getattr(tokenizer, "eos_token_id", None) is not None:
        stop_ids.add(int(tokenizer.eos_token_id))
    nl_ids = tokenizer.encode("\n", add_special_tokens=False)
    nl_id = int(nl_ids[0]) if len(nl_ids) == 1 else None

    gen_ids: list[int] = []
    non_ws_seen = False
    for _ in range(int(max_new_tokens)):
        cur_len = len(seq)
        inp = torch.tensor([seq], dtype=torch.long, device=device)
        attn = torch.ones_like(inp)
        pos = torch.arange(cur_len, dtype=torch.long, device=device).unsqueeze(0)
        sig_mask = torch.zeros((1, cur_len), dtype=torch.bool, device=device)
        sig_mask[:, n_pre : n_pre + n_sig] = True
        m_lat = sig_mask.to(dtype=torch.int32).cumsum(dim=1) > 0
        gate = ModalityGateState(mode="prefix_latched", gate_mask=m_lat, clean_bypass=False)
        with modality_gate_context(gate):
            out = model(
                input_ids=inp,
                attention_mask=attn,
                position_ids=pos,
                use_cache=False,
                return_dict=True,
                logits_to_keep=1,
            )
        nxt = int(torch.argmax(out.logits[0, -1, :]).item())
        if nxt in stop_ids:
            break
        piece = tokenizer.decode([nxt])
        if nl_id is not None and nxt == nl_id and non_ws_seen:
            break
        if "\n" in piece and non_ws_seen:
            gen_ids.append(nxt)
            break
        if piece.strip():
            non_ws_seen = True
        gen_ids.append(nxt)
        seq.append(nxt)

    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def _evaluate_gate3_stage24a_384p(
    model: torch.nn.Module,
    tokenizer: Any,
    eos_id: int,
    device: torch.device,
    seed: int = 24001,
) -> dict[str, Any]:
    """Evaluate Unified Frontend v2 on ALL 384 held-out pages of Stage 24A (Task A, B_SIGN, B_QUAD, C)."""
    fe = EMSignalOperatorFrontend(patch_len=32)
    _, eval_pages = build_stage24a_train_and_eval_sets(train_pages_total=64, seed=seed)
    t0 = time.monotonic()
    records = []
    for idx, p in enumerate(eval_pages):
        ext = fe.extract(p.iq_page)
        opt_str = ", ".join(f"{l}={v}" for l, v in p.option_map)
        if p.task in ("TASK_A_CFO_SIGN", "TASK_B_CFO_SIGN"):
            q = (
                "Determine the carrier frequency offset (CFO) sign of this IQ capture.\n"
                f"Options: {opt_str}.\n"
                "Format: CFO=<POS|NEG>|NU=<cycles/patch>|ANS=<letter>"
            )
        elif p.task == "TASK_B_CFO_QUAD":
            q = (
                "Classify the carrier frequency offset (CFO) quadrant band.\n"
                f"Options: {opt_str}.\n"
                "Format: BAND=<quad>|NU=<cycles/patch>|ANS=<letter>"
            )
        else:
            q = (
                "Two RF bursts are separated by a silent gap. Determine whether carrier phase across the gap is continuous (CONT) or inverted by pi (FLIP).\n"
                f"Options: {opt_str}.\n"
                "Format: GAP=<CONT|FLIP>|RE=<coh_re>|ANS=<letter>"
            )
        gen = _greedy_generate_em(
            model, tokenizer,
            system_prompt=DEFAULT_EM_SYSTEM_PROMPT_V2,
            signal_frame=ext["unified_v2_frame"],
            user_question=q, eos_id=eos_id, device=device, max_new_tokens=28,
        )
        m = _RE_ANS.search(gen)
        pred_l = m.group(1) if m else None
        ok = (pred_l == p.gold_letter)
        records.append({"page_id": p.page_id, "root_id": p.root_id, "task": p.task, "gold": p.gold_letter, "pred": pred_l, "gen": gen, "ok": ok})
        if (idx + 1) % 96 == 0 or (idx + 1) == len(eval_pages):
            cur = sum(int(r["ok"]) for r in records) / float(len(records))
            print(f"[V1-GATE3-S24A] {idx+1}/{len(eval_pages)} acc={cur:.4f} (w={time.monotonic()-t0:.1f}s)", flush=True)

    by_task = {}
    for tname in ("TASK_A_CFO_SIGN", "TASK_B_CFO_SIGN", "TASK_B_CFO_QUAD", "TASK_C_GAP_PHASE"):
        sub = [r for r in records if r["task"] == tname]
        roots: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in sub:
            roots[int(r["root_id"])].append(r)
        by_task[tname] = {
            "n_pages": len(sub),
            "acc": round(sum(int(r["ok"]) for r in sub) / float(len(sub)), 4),
            "paired_exact": round(sum(1 for rs in roots.values() if all(x["ok"] for x in rs)) / float(max(1, len(roots))), 4),
        }
    return {
        "overall_acc": round(sum(int(r["ok"]) for r in records) / float(len(records)), 4),
        "by_task": by_task,
        "wall_s": round(time.monotonic() - t0, 1),
    }


def _evaluate_gate4_open_rf_and_json(
    model: torch.nn.Module,
    tokenizer: Any,
    eos_id: int,
    device: torch.device,
    seed: int = 25999,
) -> dict[str, Any]:
    """Evaluate 64 held-out Bilingual Open RF Diagnosis + JSON Telemetry + Honest Abstain pages."""
    val_ds = build_v1_product_instruction_dataset(split="val", n_samples=64, seed=seed)
    t0 = time.monotonic()
    by_cat: dict[str, list[bool]] = defaultdict(list)
    examples: list[dict[str, Any]] = []
    for s in val_ds:
        gen = _greedy_generate_em(
            model, tokenizer,
            system_prompt=s.system_prompt,
            signal_frame=s.signal_frame,
            user_question=s.user_question,
            eos_id=eos_id, device=device, max_new_tokens=128,
        )
        ok = False
        if s.is_abstain:
            ok = ("ABSTAIN" in gen.upper()) or ("拒答" in gen)
        elif s.category == "json_rf_telemetry":
            try:
                # Extract first JSON object cleanly
                j_start = gen.find("{")
                j_end = gen.rfind("}")
                obj = json.loads(gen[j_start : j_end + 1])
                ok = (
                    obj.get("cfo_sign") == s.expected_key
                    and "info_gate" in obj
                    and "gap_verdict" in obj
                    and isinstance(obj.get("abstain"), bool)
                )
            except Exception:
                ok = False
        elif s.category in ("cfo_sign_mcq", "cfo_quad_mcq", "cross_gap_mcq"):
            m = _RE_ANS.search(gen)
            ok = bool(m and m.group(1) == s.expected_key)
        else:
            # Open ZH/EN RF diagnosis: must include the exact ground-truth verdict token (INFO_OK / POS / NEG)
            ok = (s.expected_key in gen) and (len(gen) >= 24)
        by_cat[s.category].append(ok)
        if len(examples) < 8:
            examples.append({"category": s.category, "question": s.user_question[:80], "expected": s.expected_key, "gen": gen[:220], "ok": ok})
    # Also run 2 zero-shot multilingual RF diagnosis probes (Japanese + French) on real coherent CFO frames!
    multilingual_probes: list[dict[str, Any]] = []
    sample_pos = next((s for s in val_ds if s.category == "open_rf_diag_en"), val_ds[0])
    for lang_k, q_txt in (
        ("ja_zero_shot", "このRFベースバンド信号のCFO方向（POS/NEG）、推定SNR、信号の有効性を日本語で簡潔に診断してください。"),
        ("fr_zero_shot", "Diagnostiquez brièvement en français ce signal RF en bande de base : signe du CFO (POS/NEG), SNR estimé et validité du signal."),
    ):
        g_ml = _greedy_generate_em(
            model, tokenizer,
            system_prompt=DEFAULT_EM_SYSTEM_PROMPT_V2,
            signal_frame=sample_pos.signal_frame,
            user_question=q_txt, eos_id=eos_id, device=device, max_new_tokens=96,
        )
        multilingual_probes.append({"lang": lang_k, "expected_cfo_sign": sample_pos.expected_key, "gen": g_ml})

    summary = {k: {"n": len(v), "acc": round(sum(v) / float(len(v)), 4)} for k, v in sorted(by_cat.items())}
    all_v = [x for v in by_cat.values() for x in v]
    return {
        "overall_acc": round(sum(all_v) / float(max(1, len(all_v))), 4),
        "by_category": summary,
        "sample_outputs": examples,
        "multilingual_zero_shot_probes": multilingual_probes,
        "wall_s": round(time.monotonic() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmstart-ckpt", type=Path, required=True)
    ap.add_argument("--realrf-bench", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-adapter-st", type=Path, required=True)
    ap.add_argument("--out-adapter-pt", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr-peak", type=float, default=7.0e-5)
    ap.add_argument("--lr-end", type=float, default=7.0e-6)
    ap.add_argument("--seed", type=int, default=25001)
    args = ap.parse_args()

    t0 = time.monotonic()
    use_cuda = torch.cuda.is_available()
    bundle = load_s20_host_bundle(device="cuda" if use_cuda else "cpu", dtype_str="bfloat16" if use_cuda else "float32", mock=False)
    model, tokenizer, device = bundle.model, bundle.tokenizer, bundle.device
    eos_id = resolve_primary_eos_id(model, tokenizer)
    for p in model.parameters():
        p.requires_grad_(False)

    ref_snaps = snapshot_gate3_bypass_reference(model, tokenizer, device, prompts=GATE3_BYPASS_PROMPTS)
    inject_p33_arm1_qkvo_plus_mlp_lora(model, init_seed=22100)
    ws_sha = _load_s23_lora_into_model(model, args.warmstart_ckpt)
    print(f"[V1-PROD] Warm-started from {args.warmstart_ckpt.name} sha={ws_sha[:12]}", flush=True)

    # Import Stage 23 classic synthetic replay builder & real-RF 270p evaluator cleanly
    import stage23_abstain_and_realrf_pilot as s23p  # noqa: E402

    total_pages = args.steps * args.grad_accum  # 1024
    n_v2 = int(round(total_pages * 0.625))      # 640 unified v2 + bilingual open RF + JSON + abstain
    n_s23 = total_pages - n_v2                  # 384 synthetic Stage 23 classic 5-task + abstain replay (ZERO real SDR!)

    v2_train = build_v1_product_instruction_dataset(split="train", n_samples=n_v2, seed=args.seed)
    s23_batches, _ = s23p.build_stage23_datasets(n_steps=max(16, (n_s23 // 25) + 2))
    s23_replay = [item for batch_b in s23_batches for item in batch_b][:n_s23]

    # Interleave deterministically (every 8-page micro-batch has 5 v2 + 3 classic S23 replay!)
    mixed_queue: list[tuple[str, Any]] = []
    i_v2, i_s23 = 0, 0
    while i_v2 < len(v2_train) or i_s23 < len(s23_replay):
        for _ in range(5):
            if i_v2 < len(v2_train):
                mixed_queue.append(("v2", v2_train[i_v2]))
                i_v2 += 1
        for _ in range(3):
            if i_s23 < len(s23_replay):
                mixed_queue.append(("s23", s23_replay[i_s23]))
                i_s23 += 1

    lora_params = [p for _, p in collect_p33_split_lora_params(model)["all"]]
    optimizer = torch.optim.AdamW(lora_params, lr=args.lr_peak, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    warmup = 8
    step_logs: list[dict[str, Any]] = []
    print(f"[V1-PROD] START steps={args.steps}x{args.grad_accum}={len(mixed_queue)}p (v2={len(v2_train)}, s23_replay={len(s23_replay)})", flush=True)

    for st in range(1, args.steps + 1):
        if st <= warmup:
            lr_cur = args.lr_peak * (float(st) / float(warmup))
        else:
            prog = float(st - warmup) / float(max(1, args.steps - warmup))
            lr_cur = args.lr_end + 0.5 * (args.lr_peak - args.lr_end) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_cur

        optimizer.zero_grad(set_to_none=True)
        batch = mixed_queue[(st - 1) * args.grad_accum : st * args.grad_accum]
        l_sum = 0.0
        for kind, item in batch:
            if kind == "v2":
                l_sum += _train_text_sample_backward(
                    model, tokenizer,
                    system_prompt=item.system_prompt,
                    signal_frame=item.signal_frame,
                    user_question=item.user_question,
                    target_response=item.target_response,
                    eos_id=eos_id, device=device,
                    loss_scale=1.0 / float(args.grad_accum),
                )
            else:
                suf = s23p._make_suffix(
                    item["trace_task"], item["alias_to_slot"],
                    u_alias=item["u_alias"], v_alias=item["v_alias"], option_map=item["option_map"],
                )
                if item["kind"] == "ANSWERABLE":
                    if item["s1_task"] == "JUMP":
                        l_sum += s23p._train_jump_answerable_branch_balanced(
                            bundle, table_text=item["table"], suffix=suf, gt=item["gt"], eos_id=eos_id,
                            scale_denom=float(args.grad_accum), branch_boost=0.55,
                        )
                    else:
                        r_s23 = s23p._train_page_backward(
                            bundle, s1_task=item["s1_task"], trace_task=item["trace_task"],
                            table_text=item["table"], suffix=suf, gt=item["gt"], eos_id=eos_id,
                            scale_denom=float(args.grad_accum),
                        )
                        l_sum += float(r_s23["loss_total"])
                else:
                    l_sum += s23p._train_abstain_page_backward(
                        bundle, table_text=item["table"], suffix=suf, target_str=item["target"],
                        eos_id=eos_id, scale_denom=float(args.grad_accum),
                    )
        gn = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
        optimizer.step()

        if st in (1, 16, 32, 64, 96, args.steps):
            rec = {"step": st, "lr": round(lr_cur, 8), "loss": round(l_sum / float(args.grad_accum), 4), "gn": round(gn, 3), "wall_s": round(time.monotonic() - t0, 1)}
            step_logs.append(rec)
            print(f"[V1-PROD] st={st:03d}/{args.steps} lr={lr_cur:.2e} L={rec['loss']:.4f} gn={rec['gn']:.3f} (w={rec['wall_s']}s)", flush=True)

    train_wall = time.monotonic() - t0
    peak_vram = float(torch.cuda.max_memory_reserved(device)) / (1024**3) if device.type == "cuda" else 0.0
    model.gradient_checkpointing_disable()
    model.eval()

    # Export clean adapter weights BEFORE eval
    sd = {k: v.detach().cpu().to(torch.float32).contiguous() for k, v in collect_p33_split_lora_params(model)["all"]}
    ad_sha = hash_adapter_state_dict(sd)
    args.out_adapter_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"lora_state_dict": sd, "lora_snapshot_sha256": ad_sha, "spec_id": "QWEN35-4B-EM-V1-PROD"}, args.out_adapter_pt)
    if _HAS_SAFETENSORS:
        safetensors_save_file(sd, str(args.out_adapter_st))
    print(f"[V1-PROD] Saved adapter sha={ad_sha[:12]} ({len(sd)} tensors, train_wall={train_wall:.1f}s, vram={peak_vram:.2f}GiB)", flush=True)

    # GATE 1: Pure-Text byte_equal + ZH/EN Chat Sanity
    gate1_bypass = verify_gate3_byte_equal_bypass(model, tokenizer, device, ref_snaps)
    with torch.no_grad():
        chat_samples = {}
        for ck_k, prompt_txt in (
            ("en_physics", "In two sentences, explain why OFDM uses a cyclic prefix."),
            ("zh_code", "用一句话解释什么是载波频偏（CFO）。"),
        ):
            msgs = [{"role": "user", "content": prompt_txt}]
            rend = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            in_ids = tokenizer(rend, return_tensors="pt").to(device)
            out_g = model.generate(**in_ids, max_new_tokens=96, do_sample=False)
            chat_samples[ck_k] = tokenizer.decode(out_g[0, in_ids["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    print(f"[V1-GATE1] byte_equal={gate1_bypass['passed']} chat_samples={json.dumps(chat_samples, ensure_ascii=False)}", flush=True)

    # GATE 2: Zero-Shot Real Hardware SDR RF 210p + Anti-Shortcut 60p (exact Stage 23B benchmark!)
    gate2_json = args.out_json.with_name("v1_gate2_realrf_270p.json")
    # Save temporary model memory before run_eval_suite reloads cleanly OR evaluate in-place via run_eval_suite!
    # Free training optimizer/model first so run_eval_suite uses clean VRAM, then reload only if needed?
    # Even faster: run Gate 3 and Gate 4 FIRST on the already-loaded model, THEN free model & run Gate 2 exact `run_eval_suite`!
    gate3_s24a = _evaluate_gate3_stage24a_384p(model, tokenizer, eos_id=eos_id, device=device, seed=24001)
    print(f"[V1-GATE3-S24A] summary={json.dumps(gate3_s24a)}", flush=True)

    gate4_open = _evaluate_gate4_open_rf_and_json(model, tokenizer, eos_id=eos_id, device=device, seed=25999)
    print(f"[V1-GATE4-OPEN] overall={gate4_open['overall_acc']} by_cat={json.dumps(gate4_open['by_category'])}", flush=True)

    del model, optimizer, bundle
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    s23p.run_eval_suite(
        args.out_adapter_pt, args.realrf_bench, gate2_json,
        label="QWEN35_4B_EM_V1", device="cuda" if use_cuda else "cpu",
        dtype_str="bfloat16" if use_cuda else "float32",
    )
    gate2_realrf = json.loads(gate2_json.read_text(encoding="utf-8"))
    print(f"[V1-GATE2-REALRF] summary={json.dumps(gate2_realrf['summary'])}", flush=True)

    report = {
        "spec_id": "QWEN35-4B-EM-V1-RELEASE-GATE-REPORT",
        "adapter_sha256": ad_sha,
        "warmstart_sha256": ws_sha,
        "steps": args.steps,
        "grad_accum": args.grad_accum,
        "train_wall_seconds": round(train_wall, 2),
        "peak_vram_reserved_gib": round(peak_vram, 3),
        "step_logs": step_logs,
        "gate1_pure_text_byte_equal": gate1_bypass,
        "gate1_chat_samples": chat_samples,
        "gate2_zero_shot_realrf_270p": gate2_realrf["summary"],
        "gate3_stage24a_coherent_384p": gate3_s24a,
        "gate4_open_rf_and_json_64p": gate4_open,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[V1-PROD] ALL 4 RELEASE GATES COMPLETED (total_wall={time.monotonic()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
