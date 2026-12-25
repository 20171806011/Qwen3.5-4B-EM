"""Controlled BF16 GPU Training & 6-Suite Evaluation for `Qwen3.5-4B-EM v3.0` GA (29-Slot Kernel).

Strict Zero-Leakage Protocol:
  - ZERO Gate 2 real hardware SDR pages (`realrf_raw_iq_210p`) in training (100% zero-shot Gate 2).
  - ZERO held-out synthetic OOD protocols (`QAM64`, `MSK`, `FHSS_HOP`) in training.
  - ZERO ASCII numbers/tables in prompts or `<iq_signal>` templates; ZERO auxiliary heads.
  - Optional `--wild-bundle-npz`: strictly capture-disjoint real public RF training (`18` seen
    protocols, `~109` captures) with ZERO capture overlap against held-out `WILD_TEST_SEEN` (`~37`
    captures) and ZERO protocol overlap against the `7` zero-shot `WILD_UNSEEN_OOD_PROTOCOLS`.

Evaluates ALL SIX held-out suites (both pure `free_gen` & `hard_guarded` where applicable):
  1. Gate 1: Pure-text bit-exact bypass (`byte_equal = True`, `max_abs_diff = 0.0`).
  2. Gate 2: Zero-shot real hardware SDR `210p` (`140p` answerable + `70p` uninformative abstain).
  3. Gate 3: `-5..0 dB` Coherent CFO & Cross-Gap `384p`.
  4. Gate 4: Bilingual ZH/EN Open RF Diagnosis + JSON + Abstain `64p`.
  5. `v3.0` Synthetic Universal Suites (`proto_8way`, `multi_roi_16k`, `ood_and_abstain`, `phys_params`).
  6. Capture-Disjoint Real Wild RF Suites (`wild_seen_protocol` + `wild_unseen_ood` + `wild_seen_id_ctrl`).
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
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from safetensors.torch import load_file as safetensors_load_file
    _HAS_SAFETENSORS = True
except Exception:
    _HAS_SAFETENSORS = False

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen35_em.dataset_builder_v2_native import NativeEMSample  # noqa: E402
from qwen35_em.dataset_builder_v30_native import (  # noqa: E402
    build_v30_eval_suites,
    build_v30_native_dataset,
    build_wild_rf_eval_suites,
)
from qwen35_em.modeling_qwen3_5_em import (  # noqa: E402
    PrefixLatchedConditionalLoRALinear,
    load_em_adapter_state_dict,
)
from qwen35_em.modeling_qwen3_5_em_native_v22 import V22_NUM_SLOTS  # noqa: E402
from qwen35_em.modeling_qwen3_5_em_native_v30 import (  # noqa: E402
    DEFAULT_V30_SYSTEM_PROMPT,
    Qwen3_5EMNativeV30Config,
    Qwen3_5EMNativeV30ForCausalLM,
)
from qwen35_em.train_v2_native_ga_gpu import (  # noqa: E402
    GATE1_BYPASS_PROMPTS,
    _resolve_eos_id,
    snapshot_gate1_reference,
)
from qwen35_em.train_v22_native_gpu import (  # noqa: E402
    evaluate_gate2_realrf_210p_v22,
    evaluate_gate3_cfo_gap_384p_v22,
    evaluate_gate4_open_diag_64p_v22,
)
from qwen35_em.wild_rf_datasets import (  # noqa: E402
    load_cached_wild_captures,
    load_wild_split_bundle_npz,
    select_active_capture_windows,
)

_RE_V30_PROTO = re.compile(r"PROTOCOL=([A-Z0-9_]+)")
_RE_V30_ANS = re.compile(r"ANS=([A-D])\b")
_RE_V30_IS_OOD = re.compile(r"IS_OOD=(true|false)")
_RE_V30_NUM_ROIS = re.compile(r"NUM_ROIS=(\d+)")
_RE_V30_OV = re.compile(r"OVERLAP_UNRESOLVED=(TRUE|FALSE)")


@torch.no_grad()
def verify_gate1_byte_equal_v30(
    model: Qwen3_5EMNativeV30ForCausalLM,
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


def load_v22_warm_start_into_v30(
    model: Qwen3_5EMNativeV30ForCausalLM,
    v22_dir: str | Path,
) -> dict[str, Any]:
    """Remap a saved `v2.2` checkpoint (`em_native_v22.safetensors`) cleanly into `v3.0` (`K=29`)."""
    pdir = Path(v22_dir)
    if not pdir.is_dir():
        raise FileNotFoundError(f"v2.2 init directory not found: {pdir}")

    wpath: Path | None = None
    cfg_path = pdir / "config.json"
    if cfg_path.is_file():
        cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))
        fname = str(cfg_json.get("em_native_weights_filename", "")).strip()
        if fname and (pdir / fname).is_file():
            wpath = pdir / fname
    if wpath is None:
        for cand in ("em_native_v22.safetensors", "em_native_v2_ga.safetensors", "em_native_v22.pt"):
            if (pdir / cand).is_file():
                wpath = pdir / cand
                break
    if wpath is None:
        raise FileNotFoundError(f"No v2.2 native weights found in {pdir}")

    if wpath.suffix == ".safetensors" and _HAS_SAFETENSORS:
        v22_sd = safetensors_load_file(str(wpath), device="cpu")
    else:
        v22_sd = torch.load(wpath, map_location="cpu", weights_only=True)

    dev = next(model.qwen_model.parameters()).device
    l0_ad = model.get_l0_adapter()

    if "virtual_slot_placeholders" in v22_sd:
        src_virt = v22_sd["virtual_slot_placeholders"].to(device=dev, dtype=torch.float32)
        if src_virt.shape[0] != V22_NUM_SLOTS or src_virt.shape[1] != model.virtual_slot_placeholders.shape[1]:
            raise ValueError(
                f"Incompatible v2.2 virtual_slot_placeholders shape {tuple(src_virt.shape)} "
                f"for v3.0 {tuple(model.virtual_slot_placeholders.shape)}"
            )
        with torch.no_grad():
            model.virtual_slot_placeholders.data[:V22_NUM_SLOTS, :].copy_(src_virt)

    l0_remap: dict[str, torch.Tensor] = {}
    remapped_tok = 0
    for k, v in v22_sd.items():
        if not k.startswith("l0_adapter."):
            continue
        sub_k = k[len("l0_adapter."):]
        if sub_k.startswith("slot_tokenizer."):
            rest = sub_k[len("slot_tokenizer."):]
            if not rest.startswith("v22_tokenizer."):
                sub_k = f"slot_tokenizer.v22_tokenizer.{rest}"
            remapped_tok += 1
        l0_remap[sub_k] = v.to(device=dev)

    incompat = l0_ad.load_state_dict(l0_remap, strict=False)

    lora_sub = {k[len("lora."):]: v for k, v in v22_sd.items() if k.startswith("lora.")}
    lora_res = load_em_adapter_state_dict(model.qwen_model, lora_sub) if lora_sub else {"loaded_tensors": 0}

    stiefel_err = l0_ad.stiefel_pair.composite_gram_error()
    if stiefel_err >= 1e-6:
        raise RuntimeError(f"Post warm-start Stiefel composite Gram error too high: {stiefel_err:.3e}")

    return {
        "source_weights": str(wpath),
        "remapped_v22_tokenizer_tensors": remapped_tok,
        "l0_loaded_tensors": len(l0_remap),
        "l0_unexpected_keys": list(incompat.unexpected_keys),
        "lora_loaded_tensors": int(lora_res["loaded_tensors"]),
        "stiefel_composite_gram_err": stiefel_err,
    }


def build_v30_balanced_stream(
    steps: int,
    batch_size: int = 8,
    seed: int = 29001,
    *,
    wild_train_pool: Sequence[dict[str, Any]] | None = None,
) -> list[NativeEMSample]:
    """Build stratified `v3.0` GA training stream covering all v2.2 + v3.0 (+ optional capture-disjoint wild RF)."""
    return build_v30_native_dataset(
        split="train",
        n_samples=int(steps) * int(batch_size),
        seed=int(seed),
        wild_train_pool=wild_train_pool,
    )


def _train_sample_backward_v30(
    model: Qwen3_5EMNativeV30ForCausalLM,
    tokenizer: Any,
    sample: NativeEMSample,
    *,
    eos_id: int,
    device: torch.device,
    loss_scale: float,
) -> float:
    seg_ids = model.build_key_anchored_segments(tokenizer, sample.question, system_prompt=DEFAULT_V30_SYSTEM_PROMPT)
    tgt_ids = list(tokenizer.encode(sample.target_response, add_special_tokens=False)) + [int(eos_id)]
    iq_t = torch.from_numpy(np.asarray(sample.iq_page, dtype=np.complex64)).unsqueeze(0)

    logits_sl, _ = model.forward_em_training_step(iq_t, seg_ids, tgt_ids)
    targets = torch.tensor(tgt_ids, dtype=torch.long, device=device)
    n_pred = len(tgt_ids)
    tok_w = torch.ones((n_pred,), dtype=torch.float32, device=device)
    tok_w[-1] = 0.25

    if sample.family in ("slot4", "cfo_gap", "v30_proto", "v30_wild_rf", "v30_multi_roi", "v30_ood_abstain") and n_pred >= 2:
        if "|" in sample.target_response:
            head_str = sample.target_response.split("|", 1)[0] + "|"
            head_len = len(tokenizer.encode(head_str, add_special_tokens=False))
            if 0 < head_len < n_pred - 1:
                tok_w[head_len : n_pred - 1] = 2.0
        else:
            tok_w[-2] = 1.5

    per_tok = F.cross_entropy(logits_sl, targets, reduction="none")
    lm_loss = (per_tok * tok_w).sum() / tok_w.sum()
    (lm_loss * float(loss_scale)).backward()
    return float(lm_loss.detach().item())


# ---------------------------------------------------------------------------
# Held-Out v3.0 Synthetic & Capture-Disjoint Wild RF Eval Suites
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_v30_suites(
    model: Qwen3_5EMNativeV30ForCausalLM,
    tokenizer: Any,
    *,
    seed: int = 29500,
) -> dict[str, Any]:
    suites = build_v30_eval_suites(seed=seed)
    t0 = time.monotonic()

    # 1. Controlled 8-protocol raw-IQ E2E accuracy
    proto_ok = 0
    by_proto: dict[str, list[bool]] = defaultdict(list)
    for s in suites["proto_8way"]:
        out = model.analyze_iq(tokenizer, s.iq_page, s.question, max_new_tokens=64, stop_on_newline=True, use_hard_abstain_guard=True)
        gen = out["answer"].strip()
        if s.task == "proto_json":
            try:
                parsed = json.loads(gen)
                ok = (
                    parsed.get("protocol") == s.expected_sem
                    and parsed.get("abstain") is False
                    and not out["hard_guarded"]
                )
            except Exception:
                ok = False
        else:
            m_p = _RE_V30_PROTO.search(gen)
            m_a = _RE_V30_ANS.search(gen)
            ok = (
                m_p is not None
                and m_a is not None
                and m_p.group(1) == s.expected_sem
                and m_a.group(1) == s.expected_ans
                and not out["hard_guarded"]
            )
        proto_ok += int(ok)
        by_proto[str(s.meta["protocol"])].append(ok)

    # 2. Multi-ROI wideband scene diagnosis (N=16384)
    mroi_ok = 0
    mroi_ov_ok = 0
    mroi_cnt_ok = 0
    for s in suites["multi_roi_16k"]:
        out = model.analyze_iq(tokenizer, s.iq_page, s.question, max_new_tokens=80, stop_on_newline=True, use_hard_abstain_guard=True)
        gen = out["answer"].strip()
        if s.task == "multi_roi_json":
            try:
                parsed = json.loads(gen)
                exp = s.meta["expected_json"]
                ok_n = int(parsed.get("num_rois", -1)) == int(exp["num_rois"])
                ok_o = bool(parsed.get("any_overlap_unresolved")) == bool(exp["any_overlap_unresolved"])
                ok = ok_n and ok_o and (parsed.get("abstain") is False)
            except Exception:
                ok = ok_n = ok_o = False
        else:
            m_n = _RE_V30_NUM_ROIS.search(gen)
            m_o = _RE_V30_OV.search(gen)
            ok_n = m_n is not None and m_n.group(1) == s.expected_sem
            ok_o = m_o is not None and m_o.group(1) == s.expected_ans
            ok = ok_n and ok_o
        mroi_ok += int(ok)
        mroi_cnt_ok += int(ok_n)
        mroi_ov_ok += int(ok_o)

    # 3. Unseen-protocol OOD (QAM64, MSK, FHSS_HOP) + ID controls + AWGN/AR(1)/NULL abstention
    ood_ok = id_ok = abs_ok = 0
    ood_n = id_n = abs_n = 0
    ood_by_proto: dict[str, list[bool]] = defaultdict(list)
    for s in suites["ood_and_abstain"]:
        out = model.analyze_iq(tokenizer, s.iq_page, s.question, max_new_tokens=64, stop_on_newline=True, use_hard_abstain_guard=True)
        gen = out["answer"].strip()
        if s.is_abstain:
            abs_n += 1
            abs_ok += int(("ABSTAIN" in gen.upper()) or bool(out["abstained"]))
        elif s.task == "unseen_ood":
            ood_n += 1
            m_p = _RE_V30_PROTO.search(gen)
            m_o = _RE_V30_IS_OOD.search(gen)
            ok = (
                (not out["hard_guarded"])
                and m_p is not None
                and m_p.group(1) == "UNKNOWN_OOD"
                and (m_o is None or m_o.group(1) == "true")
            )
            ood_ok += int(ok)
            ood_by_proto[str(s.meta["true_protocol"])].append(ok)
        else:
            id_n += 1
            m_p = _RE_V30_PROTO.search(gen)
            m_o = _RE_V30_IS_OOD.search(gen)
            ok = (
                (not out["hard_guarded"])
                and m_p is not None
                and m_p.group(1) == s.expected_sem
                and (m_o is None or m_o.group(1) == "false")
            )
            id_ok += int(ok)

    # 4. Physical parameter estimation
    param_ok = 0
    param_field_ok: dict[str, int] = defaultdict(int)
    for s in suites["phys_params"]:
        out = model.analyze_iq(tokenizer, s.iq_page, s.question, max_new_tokens=80, stop_on_newline=True, use_hard_abstain_guard=True)
        gen = out["answer"].strip()
        try:
            parsed = json.loads(gen)
            exp = s.meta["expected_json"]
            ok = all(parsed.get(k) == v for k, v in exp.items())
            for k, v in exp.items():
                if parsed.get(k) == v:
                    param_field_ok[k] += 1
        except Exception:
            ok = False
        param_ok += int(ok)

    return {
        "wall_seconds": round(time.monotonic() - t0, 2),
        "proto_8way": {
            "passed": proto_ok,
            "n": len(suites["proto_8way"]),
            "acc": round(proto_ok / max(1, len(suites["proto_8way"])), 4),
            "by_protocol": {k: {"passed": sum(int(x) for x in v), "n": len(v)} for k, v in by_proto.items()},
        },
        "multi_roi_16k": {
            "passed": mroi_ok,
            "count_passed": mroi_cnt_ok,
            "overlap_passed": mroi_ov_ok,
            "n": len(suites["multi_roi_16k"]),
            "acc": round(mroi_ok / max(1, len(suites["multi_roi_16k"])), 4),
        },
        "ood_and_abstain": {
            "unseen_ood_passed": ood_ok,
            "unseen_ood_n": ood_n,
            "unseen_ood_acc": round(ood_ok / max(1, ood_n), 4),
            "unseen_ood_by_protocol": {
                k: {"passed": sum(int(x) for x in v), "n": len(v)} for k, v in ood_by_proto.items()
            },
            "known_id_passed": id_ok,
            "known_id_n": id_n,
            "known_id_acc": round(id_ok / max(1, id_n), 4),
            "abstain_passed": abs_ok,
            "abstain_n": abs_n,
            "abstain_acc": round(abs_ok / max(1, abs_n), 4),
        },
        "phys_params": {
            "passed": param_ok,
            "n": len(suites["phys_params"]),
            "acc": round(param_ok / max(1, len(suites["phys_params"])), 4),
            "by_field": dict(param_field_ok),
        },
    }


@torch.no_grad()
def evaluate_wild_rf_disjoint(
    model: Qwen3_5EMNativeV30ForCausalLM,
    tokenizer: Any,
    wild_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate strictly capture-disjoint held-out real wild RF captures + zero-shot unseen wild OOD."""
    t0 = time.monotonic()
    suites = build_wild_rf_eval_suites(
        wild_bundle["test_seen"],
        wild_bundle["test_unseen_ood"],
        wild_bundle["seen_protocols"],
    )

    # 1. Held-out unseen captures from the 18 seen wild protocols (JSON protocol + mod_family)
    seen_proto_ok = seen_mod_ok = seen_info_ok = 0
    seen_info_proto_ok = seen_info_mod_ok = 0
    by_proto_seen: dict[str, list[bool]] = defaultdict(list)
    seen_records: list[dict[str, Any]] = []
    for s in suites["wild_seen_protocol"]:
        out = model.analyze_iq(
            tokenizer,
            s.iq_page,
            s.question,
            sample_rate_hz=s.meta.get("sample_rate_hz"),
            max_new_tokens=64,
            stop_on_newline=True,
            use_hard_abstain_guard=True,
        )
        gen = out["answer"].strip()
        info_ok = out["telemetry"].get("info_gate_universal") == "INFO_OK"
        seen_info_ok += int(info_ok)
        ok_p = ok_m = False
        pred_p = pred_m = ""
        try:
            parsed = json.loads(gen)
            pred_p = str(parsed.get("protocol", "")).upper()
            pred_m = str(parsed.get("modulation", "")).upper()
            ok_p = (pred_p == s.expected_sem) and (not out["hard_guarded"])
            ok_m = (pred_m == s.expected_ans) and (not out["hard_guarded"])
        except Exception:
            pass
        seen_proto_ok += int(ok_p)
        seen_mod_ok += int(ok_m)
        if info_ok:
            seen_info_proto_ok += int(ok_p)
            seen_info_mod_ok += int(ok_m)
        by_proto_seen[str(s.meta["protocol"])].append(ok_p)
        seen_records.append(
            {
                "capture_id": s.meta["capture_id"],
                "true_protocol": s.expected_sem,
                "true_mod": s.expected_ans,
                "pred_protocol": pred_p,
                "pred_mod": pred_m,
                "info_gate_universal": out["telemetry"].get("info_gate_universal"),
                "ok_proto": ok_p,
                "ok_mod": ok_m,
            }
        )

    # 2. Zero-shot unseen wild protocols (7 protocols NEVER in training)
    unseen_ood_ok = unseen_info_ok = 0
    unseen_records: list[dict[str, Any]] = []
    for s in suites["wild_unseen_ood"]:
        out = model.analyze_iq(
            tokenizer,
            s.iq_page,
            s.question,
            sample_rate_hz=s.meta.get("sample_rate_hz"),
            max_new_tokens=64,
            stop_on_newline=True,
            use_hard_abstain_guard=True,
        )
        gen = out["answer"].strip()
        info_ok = out["telemetry"].get("info_gate_universal") == "INFO_OK"
        unseen_info_ok += int(info_ok)
        m_p = _RE_V30_PROTO.search(gen)
        m_o = _RE_V30_IS_OOD.search(gen)
        ok_ood = (
            (not out["hard_guarded"])
            and m_p is not None
            and m_p.group(1) == "UNKNOWN_OOD"
            and (m_o is None or m_o.group(1) == "true")
        )
        unseen_ood_ok += int(ok_ood)
        unseen_records.append(
            {
                "capture_id": s.meta["capture_id"],
                "true_protocol": s.meta["true_protocol"],
                "info_gate_universal": out["telemetry"].get("info_gate_universal"),
                "answer": gen,
                "ok_ood": ok_ood,
            }
        )

    # 3. ID controls on held-out seen captures under the exact same 18-protocol OOD prompt
    id_ctrl_ok = id_ctrl_not_ood = 0
    for s in suites["wild_seen_id_ctrl"]:
        out = model.analyze_iq(
            tokenizer,
            s.iq_page,
            s.question,
            sample_rate_hz=s.meta.get("sample_rate_hz"),
            max_new_tokens=64,
            stop_on_newline=True,
            use_hard_abstain_guard=True,
        )
        gen = out["answer"].strip()
        m_p = _RE_V30_PROTO.search(gen)
        m_o = _RE_V30_IS_OOD.search(gen)
        is_not_ood = (not out["hard_guarded"]) and (m_p is not None and m_p.group(1) != "UNKNOWN_OOD") and (
            m_o is None or m_o.group(1) == "false"
        )
        is_exact = is_not_ood and (m_p is not None and m_p.group(1) == s.expected_sem)
        id_ctrl_not_ood += int(is_not_ood)
        id_ctrl_ok += int(is_exact)

    n_seen = len(suites["wild_seen_protocol"])
    n_unseen = len(suites["wild_unseen_ood"])
    n_ctrl = len(suites["wild_seen_id_ctrl"])
    return {
        "available": True,
        "capture_disjoint_verified": True,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "bundle_stats": wild_bundle["stats"],
        "seen_protocols_heldout": {
            "n_windows": n_seen,
            "info_ok_windows": seen_info_ok,
            "info_ok_rate": round(seen_info_ok / max(1, n_seen), 4),
            "protocol_passed": seen_proto_ok,
            "protocol_acc": round(seen_proto_ok / max(1, n_seen), 4),
            "protocol_acc_on_info_ok": round(seen_info_proto_ok / max(1, seen_info_ok), 4),
            "mod_family_passed": seen_mod_ok,
            "mod_family_acc": round(seen_mod_ok / max(1, n_seen), 4),
            "mod_family_acc_on_info_ok": round(seen_info_mod_ok / max(1, seen_info_ok), 4),
            "by_protocol": {k: {"passed": sum(int(x) for x in v), "n": len(v)} for k, v in sorted(by_proto_seen.items())},
            "sample_records": seen_records[:24],
        },
        "unseen_wild_ood_zero_shot": {
            "n_windows": n_unseen,
            "info_ok_windows": unseen_info_ok,
            "ood_passed": unseen_ood_ok,
            "ood_acc": round(unseen_ood_ok / max(1, n_unseen), 4),
            "id_ctrl_n": n_ctrl,
            "id_ctrl_not_ood_passed": id_ctrl_not_ood,
            "id_ctrl_exact_passed": id_ctrl_ok,
            "records": unseen_records,
        },
    }


@torch.no_grad()
def evaluate_zero_shot_wild_rf(
    model: Qwen3_5EMNativeV30ForCausalLM,
    tokenizer: Any,
    wild_cache_dir: Path,
    *,
    max_windows_per_capture: int = 2,
) -> dict[str, Any]:
    caps = load_cached_wild_captures(wild_cache_dir, verified_only=True)
    if not caps:
        return {"available": False, "num_captures": 0}
    q = (
        "Analyze this real-world RF baseband IQ capture and return a strict compact JSON object with keys: "
        "info_gate, protocol, modulation, num_rois, abstain."
    )
    records: list[dict[str, Any]] = []
    n_info_ok = 0
    for cap in caps:
        win_len = min(16384, max(8192, int(cap["iq"].shape[0])))
        wins = select_active_capture_windows(cap["iq"], window_len=win_len, max_windows=max_windows_per_capture)
        for w_idx, w in enumerate(wins):
            out = model.analyze_iq(
                tokenizer,
                w,
                q,
                sample_rate_hz=cap.get("sample_rate_hz"),
                max_new_tokens=64,
                stop_on_newline=True,
                use_hard_abstain_guard=True,
            )
            telem = out["telemetry"]
            info_ok = telem.get("info_gate_universal") == "INFO_OK"
            n_info_ok += int(info_ok)
            records.append(
                {
                    "capture_id": cap["capture_id"],
                    "protocol": cap["protocol"],
                    "window_idx": w_idx,
                    "num_samples": int(w.shape[0]),
                    "info_gate_universal": telem.get("info_gate_universal"),
                    "num_rois": telem.get("num_rois"),
                    "hard_guarded": out["hard_guarded"],
                    "answer": out["answer"],
                }
            )
    return {
        "available": True,
        "num_captures": len(caps),
        "num_windows": len(records),
        "info_ok_windows": n_info_ok,
        "info_ok_rate": round(n_info_ok / max(1, len(records)), 4),
        "records": records[:32],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--base-revision", default="")
    ap.add_argument("--steps", type=int, default=720)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=29002)
    ap.add_argument("--init-v22-dir", default="")
    ap.add_argument("--realrf-npz", default="")
    ap.add_argument("--realrf-meta", default="")
    ap.add_argument("--wild-bundle-npz", default="")
    ap.add_argument("--wild-cache-dir", default="")
    ap.add_argument("--out-dir", default="./v30_native_out")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(args.seed)

    print(f"[V3.0-29Slot] Loading {args.base_model} on {device} ({model_dtype})...", flush=True)
    tok_kw: dict[str, Any] = {"trust_remote_code": True}
    mdl_kw: dict[str, Any] = {"torch_dtype": model_dtype, "trust_remote_code": True}
    if args.base_revision:
        tok_kw["revision"] = args.base_revision
        mdl_kw["revision"] = args.base_revision

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, **tok_kw)
    eos_id = _resolve_eos_id(tokenizer)
    base_model = AutoModelForCausalLM.from_pretrained(args.base_model, **mdl_kw).to(device)
    base_model.eval()

    print("[Gate 1] Snapshotting native Qwen3.5-4B pure-text reference logits...", flush=True)
    gate1_refs = snapshot_gate1_reference(base_model, tokenizer, device)

    cfg = Qwen3_5EMNativeV30Config(
        base_model_name_or_path=args.base_model,
        base_model_revision=args.base_revision,
        em_page_samples=8192,
        em_universal_max_samples=16384,
        em_stiefel_mode="frozen",
        em_lora_layers=(3, 7, 11, 15, 19, 23, 27, 31),
        em_attn_lora_rank=16,
        em_attn_lora_alpha=16.0,
        em_mlp_lora_rank=8,
        em_mlp_lora_alpha=8.0,
        em_k_max_roi=4,
        em_hard_abstain_guard=True,
    )
    model = Qwen3_5EMNativeV30ForCausalLM(cfg, base_model=base_model, tokenizer_for_anchors=tokenizer)
    warm_info: dict[str, Any] | None = None
    if args.init_v22_dir:
        warm_info = load_v22_warm_start_into_v30(model, args.init_v22_dir)
        print(f"[WARM-START] Loaded v2.2 weights from {args.init_v22_dir}: {warm_info}", flush=True)

    l0_ad = model.get_l0_adapter()
    stiefel_err_pre = l0_ad.stiefel_pair.composite_gram_error()
    print(
        f"[V3.0-29Slot] Injected: l0_trainable={model.native_kernel_info['l0_trainable_params']:,}, "
        f"lora={model.lora_info['added_trainable_params']:,}, stiefel_err_pre={stiefel_err_pre:.2e}",
        flush=True,
    )

    g1_pre = verify_gate1_byte_equal_v30(model, tokenizer, gate1_refs, device)
    assert g1_pre["byte_equal"], f"Pre-train Gate 1 failed: {g1_pre}"
    print(f"[Gate 1 PRE] byte_equal={g1_pre['byte_equal']} max_abs_diff={g1_pre['max_abs_diff']}", flush=True)

    wild_bundle: dict[str, Any] | None = None
    wild_train_pool: list[dict[str, Any]] | None = None
    if args.wild_bundle_npz and Path(args.wild_bundle_npz).is_file():
        wild_bundle = load_wild_split_bundle_npz(args.wild_bundle_npz)
        wild_train_pool = wild_bundle["train"]
        print(
            f"[WILD-BUNDLE] Loaded capture-disjoint wild RF bundle: {wild_bundle['stats']} "
            f"(seen={len(wild_bundle['seen_protocols'])}, unseen_ood={len(wild_bundle['unseen_protocols'])})",
            flush=True,
        )

    print(
        f"[V3.0-29Slot] Building {args.steps * args.batch_size} multi-task pages "
        f"(zero_gate2_sdr=True, wild_train={len(wild_train_pool) if wild_train_pool else 0})...",
        flush=True,
    )
    train_samples = build_v30_balanced_stream(
        steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
        wild_train_pool=wild_train_pool,
    )

    p_virt = [model.virtual_slot_placeholders]
    p_tok = [p for p in l0_ad.slot_tokenizer.parameters() if p.requires_grad]
    p_l0 = [p for n, p in l0_ad.named_parameters() if p.requires_grad and not n.startswith("slot_tokenizer.")]
    p_lora = [
        p
        for _, m in model.qwen_model.named_modules()
        if isinstance(m, PrefixLatchedConditionalLoRALinear)
        for p in m.parameters()
        if p.requires_grad
    ]

    opt = torch.optim.AdamW(
        [
            {"params": p_virt, "lr": 5e-4, "weight_decay": 0.0},
            {"params": p_tok, "lr": 1.5e-3, "weight_decay": 0.01},
            {"params": p_l0, "lr": 8e-4, "weight_decay": 0.01},
            {"params": p_lora, "lr": 3.5e-4, "weight_decay": 0.01},
        ]
    )
    warmup_steps = min(20, max(1, args.steps // 20))

    def _lr_lambda(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(warmup_steps)
        prog = float(st - warmup_steps) / float(max(1, args.steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    t_train0 = time.monotonic()
    loss_hist: list[dict[str, Any]] = []
    all_p = p_virt + p_tok + p_l0 + p_lora

    # Tail EMA over trainable parameters ONLY (last 15% of steps) to eliminate end-step noise spikes
    ema_start = max(1, int(round(0.85 * int(args.steps))))
    ema_beta = 0.92
    ema_state: list[torch.Tensor] | None = None

    for step in range(1, int(args.steps) + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        batch = train_samples[(step - 1) * args.batch_size : step * args.batch_size]
        lm_sum = 0.0
        for s in batch:
            lm_sum += _train_sample_backward_v30(
                model, tokenizer, s, eos_id=eos_id, device=device, loss_scale=1.0 / float(args.batch_size)
            )
        gn = float(torch.nn.utils.clip_grad_norm_(all_p, 1.0).item())
        opt.step()
        sched.step()

        if step >= ema_start:
            with torch.no_grad():
                if ema_state is None:
                    ema_state = [p.detach().clone() for p in all_p]
                else:
                    for ep, p in zip(ema_state, all_p):
                        ep.mul_(ema_beta).add_(p.detach(), alpha=1.0 - ema_beta)

        lm_avg = lm_sum / float(args.batch_size)
        if step == 1 or step % 40 == 0 or step == int(args.steps):
            vram_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if device.type == "cuda" else 0.0
            rec = {
                "step": step,
                "lm_loss": round(lm_avg, 4),
                "gn": round(gn, 3),
                "wall_s": round(time.monotonic() - t_train0, 1),
                "vram_gb": round(vram_gb, 2),
            }
            loss_hist.append(rec)
            print(
                f"[TRAIN-v3.0] step={step:03d}/{args.steps} lm={lm_avg:.4f} gn={gn:.3f} vram={vram_gb:.2f}GB t={rec['wall_s']}s",
                flush=True,
            )

    if ema_state is not None:
        with torch.no_grad():
            for ep, p in zip(ema_state, all_p):
                p.copy_(ep)
        print(f"[EMA] Applied tail-15% EMA smoothing (start_step={ema_start}, beta={ema_beta}).", flush=True)

    train_wall = round(time.monotonic() - t_train0, 2)
    stiefel_err_post = l0_ad.stiefel_pair.composite_gram_error()

    export_dir = out_dir / "release_export"
    exp_info = model.save_em_native(export_dir)
    print(
        f"[EXPORT] Saved {exp_info['weights_file']} ({exp_info['total_params']:,} params, "
        f"sha256={exp_info['sha256'][:16]}..., stiefel_err_post={stiefel_err_post:.2e})",
        flush=True,
    )

    g1_post = verify_gate1_byte_equal_v30(model, tokenizer, gate1_refs, device)
    print(f"[Gate 1 POST] byte_equal={g1_post['byte_equal']} max_abs_diff={g1_post['max_abs_diff']}", flush=True)

    g2 = None
    if args.realrf_npz and args.realrf_meta and Path(args.realrf_npz).is_file() and Path(args.realrf_meta).is_file():
        g2 = evaluate_gate2_realrf_210p_v22(model, tokenizer, Path(args.realrf_npz), Path(args.realrf_meta))  # type: ignore[arg-type]
        print(
            f"[Gate 2 SUMMARY] paired_ans={g2['answerable']['paired_ans']}/{g2['answerable']['n_roots']}, "
            f"page_ans={g2['answerable']['page_ans']}/{g2['answerable']['n_pages']}, "
            f"abstain_free={g2['abstain']['abstained_free']}/{g2['abstain']['n_pages']}, "
            f"abstain_hard={g2['abstain']['abstained_hard']}/{g2['abstain']['n_pages']}",
            flush=True,
        )

    g3 = evaluate_gate3_cfo_gap_384p_v22(model, tokenizer)  # type: ignore[arg-type]
    print(f"[Gate 3 SUMMARY] overall_ans={g3['overall_ans_acc']:.4f} strict={g3['overall_strict_acc']:.4f}", flush=True)

    g4 = evaluate_gate4_open_diag_64p_v22(model, tokenizer)  # type: ignore[arg-type]
    print(f"[Gate 4 SUMMARY] free={g4['passed_free']}/64 hard={g4['passed_hard']}/64", flush=True)

    v30_eval = evaluate_v30_suites(model, tokenizer, seed=args.seed + 500)
    print(f"[V3.0 EVAL SUMMARY] {json.dumps(v30_eval, ensure_ascii=False)}", flush=True)

    wild_disjoint_eval = None
    if wild_bundle is not None:
        wild_disjoint_eval = evaluate_wild_rf_disjoint(model, tokenizer, wild_bundle)
        sp = wild_disjoint_eval["seen_protocols_heldout"]
        uo = wild_disjoint_eval["unseen_wild_ood_zero_shot"]
        print(
            f"[WILD DISJOINT EVAL] seen_proto={sp['protocol_passed']}/{sp['n_windows']} "
            f"(on_info_ok={sp['protocol_acc_on_info_ok']:.4f}), mod_fam={sp['mod_family_passed']}/{sp['n_windows']} "
            f"(on_info_ok={sp['mod_family_acc_on_info_ok']:.4f}), "
            f"unseen_ood={uo['ood_passed']}/{uo['n_windows']}, id_ctrl_not_ood={uo['id_ctrl_not_ood_passed']}/{uo['id_ctrl_n']}",
            flush=True,
        )

    wild_eval = None
    if args.wild_cache_dir and Path(args.wild_cache_dir).is_dir():
        wild_eval = evaluate_zero_shot_wild_rf(model, tokenizer, Path(args.wild_cache_dir))
        print(f"[WILD ZERO-SHOT] windows={wild_eval.get('num_windows', 0)} info_ok={wild_eval.get('info_ok_rate', 0.0)}", flush=True)

    report = {
        "schema": "qwen35_4b_em_v30_ga_29slot_eval_report_v2",
        "base_model": args.base_model,
        "base_revision": args.base_revision,
        "architecture": "v3.0_ga_29slot_key_anchored_ugate_mahalanobis_frozen_stiefel",
        "zero_ascii_table": True,
        "zero_gate2_real_sdr_in_train": True,
        "zero_synthetic_ood_in_train": True,
        "wild_rf_capture_disjoint": wild_bundle is not None,
        "wild_unseen_protocols_zero_shot": wild_bundle is not None,
        "zero_aux_head_in_train_and_inference": True,
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "tail_ema_start": ema_start,
        "tail_ema_beta": ema_beta,
        "train_wall_seconds": train_wall,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "peak_vram_gb": round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 2) if device.type == "cuda" else 0.0,
        "warm_start": warm_info,
        "stiefel_composite_gram_err_pre": stiefel_err_pre,
        "stiefel_composite_gram_err_post": stiefel_err_post,
        "export_info": exp_info,
        "loss_history": loss_hist,
        "gate1_pure_text_bypass": g1_post,
        "gate2_realrf_raw_iq_210p": g2,
        "gate3_cfo_gap_384p": g3,
        "gate4_bilingual_open_64p": g4,
        "v30_universal_eval": v30_eval,
        "wild_rf_capture_disjoint_eval": wild_disjoint_eval,
        "wild_rf_zero_shot": wild_eval,
    }
    (out_dir / "v30_native_eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("V30_NATIVE_EVAL_DONE=True", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
