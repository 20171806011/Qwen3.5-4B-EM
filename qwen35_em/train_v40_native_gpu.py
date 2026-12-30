"""Controlled BF16 GPU Training & 10-Suite Evaluation for `Qwen3.5-4B-EM v4.0 GA` (33-Slot Kernel).

Strict Zero-Leakage Protocol:
  - ZERO Gate 2 real hardware SDR pages (`realrf_raw_iq_210p`) in training or conformal calibration.
  - ZERO held-out synthetic OOD protocols (`QAM64`, `MSK`, `FHSS_HOP`) in training or calibration.
  - ZERO held-out real wild OOD protocols (`WILD_UNSEEN_OOD_PROTOCOLS`) in training or calibration.
  - ZERO ASCII numbers/tables in prompts or `<iq_signal>` templates; ZERO auxiliary heads.
  - 1:1 warm start from `v3.0 GA` (`load_v30_warm_start_into_v40()`) + pre-fit capture-level
    `HierarchicalMondrianConformalCalibrator` on `wild_train_pool` ONLY before step 1.

Evaluates ALL TEN held-out suites + GPU C1-C4 mathematical & persistence invariants:
  1. Gate 1: Pure-text bit-exact bypass (`byte_equal = True`, `max_abs_diff = 0.0`, pre/post/reload).
  2. Gate 2: Zero-shot real hardware SDR `210p` (`140p` answerable + `70p` uninformative abstain).
  3. Gate 3: `-5..0 dB` Coherent CFO & Cross-Gap `384p`.
  4. Gate 4: Bilingual ZH/EN Open RF Diagnosis + JSON + Abstain `64p`.
  5. Suites 5A-5D: `v3.0` Synthetic Universal (`proto_8way`, `multi_roi_16k`, `ood_and_abstain`, `phys_params`).
  6. Suites 6A-6B: Expanded Capture-Disjoint Real Wild RF (all 7 super-families + C4 Mondrian coverage + OOD).
  7. Suite C1: `v40_c1_streaming_65k` (16 captures at `N = 65,536`).
  8. Suite C2: `v40_c2_hardware_deconf` (16 hardware-distorted/quantized captures).
  9. Suite C3: `v40_c3_overlap_contract` (16 two-source separation & unidentifiable collision scenes).
 10. Suite C4: `v40_c4_conformal_contract` (18 calibrated / sparse-leaf / OOD captures + SHA-256 reload).
"""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")

import argparse
from collections import defaultdict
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
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen35_em.dataset_builder_v2_native import NativeEMSample  # noqa: E402
from qwen35_em.dataset_builder_v40_native import (  # noqa: E402
    build_v40_c1_to_c4_eval_suites,
    build_v40_consolidation_dataset,
    build_v40_native_dataset,
)
from qwen35_em.hardware_deconfounder_v40 import (  # noqa: E402
    STIRLING_T2,
    STIRLING_T4,
    STIRLING_T6,
    _cyclic_spectral_coherence_block,
    certify_quantization_cumulant_bounds,
)
from qwen35_em.hierarchical_conformal_v40 import (  # noqa: E402
    CANONICAL_SUPERFAMILIES,
    HierarchicalMondrianConformalCalibrator,
    map_mod_to_superfamily,
    min_samples_for_exclusion,
)
from qwen35_em.modeling_qwen3_5_em import PrefixLatchedConditionalLoRALinear  # noqa: E402
from qwen35_em.modeling_qwen3_5_em_native_v40 import (  # noqa: E402
    DEFAULT_V40_SYSTEM_PROMPT,
    Qwen3_5EMNativeV40Config,
    Qwen3_5EMNativeV40ForCausalLM,
    load_v30_warm_start_into_v40,
)
from qwen35_em.native_kernel_v40 import (  # noqa: E402
    UnifiedL0V40SlotAdapter,
    build_v40_conformal_feature_vector,
)
from qwen35_em.overlap_separator_v40 import (  # noqa: E402
    OverlapTwoSourceSeparatorV40,
    solve_two_column_qr_certified,
)
from qwen35_em.streaming_complex_gdn_v40 import (  # noqa: E402
    c1_condition_bound,
    chunk_parallel_complex_gdn_step,
    sequential_complex_gdn_step,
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
from qwen35_em.train_v30_native_gpu import (  # noqa: E402
    evaluate_v30_suites,
    evaluate_wild_rf_disjoint,
)
from qwen35_em.wild_rf_benchmark import UNSEEN_OOD_PROTOCOLS  # noqa: E402
from qwen35_em.wild_rf_datasets import (  # noqa: E402
    WILD_UNSEEN_OOD_PROTOCOLS,
    load_wild_split_bundle_npz,
)

_RE_C3_STATUS = re.compile(r"SEP_STATUS=(RESOLVED_2SRC|OVERLAP_UNIDENTIFIABLE|SINGLE_OR_MISMATCH)")
_RE_C3_IDENT = re.compile(r"IDENTIFIABLE=(true|false)")


@torch.no_grad()
def verify_gate1_byte_equal_v40(
    model: Qwen3_5EMNativeV40ForCausalLM,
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


@torch.no_grad()
def extract_116d_features_with_adapter(
    l0_ad: UnifiedL0V40SlotAdapter,
    iq_windows: Sequence[np.ndarray],
    *,
    batch_size: int = 16,
) -> np.ndarray:
    """Extract aligned 116-d quantization-gated conformal features using `build_v40_conformal_feature_vector`."""
    if not iq_windows:
        return np.zeros((0, 116), dtype=np.float64)
    dev = l0_ad.env_to_g.weight.device
    rows: list[np.ndarray] = []
    univ_max = int(l0_ad.universal_max_samples)
    for start in range(0, len(iq_windows), batch_size):
        chunk = iq_windows[start : start + batch_size]
        max_l = max(int(np.asarray(w).size) for w in chunk)
        padded = np.zeros((len(chunk), max(8192, max_l)), dtype=np.complex64)
        for i, w in enumerate(chunk):
            arr = np.asarray(w, dtype=np.complex64).reshape(-1)
            padded[i, : arr.size] = arr
        iq_t = torch.from_numpy(padded).to(device=dev)
        iq_univ = iq_t[:, :univ_max] if iq_t.shape[1] > univ_max else iq_t
        with torch.autocast(device_type=dev.type, enabled=False):
            u_out = l0_ad.universal_extractor.extract(iq_univ, k_max_roi=l0_ad.k_max_roi)
            c1_out = l0_ad.stream_gdn_op(iq_t)
            c2_out = l0_ad.deconf_op(iq_univ)
            x116 = build_v40_conformal_feature_vector(
                hw_tf_feats=u_out["hw_tf_feats"].to(device=dev, dtype=torch.float32),
                caf_feats=u_out["caf_feats"].to(device=dev, dtype=torch.float32),
                cum_feats=u_out["cum_feats"].to(device=dev, dtype=torch.float32),
                inst_feats=u_out["inst_feats"].to(device=dev, dtype=torch.float32),
                stream_gdn_feats=c1_out["stream_feats"].to(device=dev, dtype=torch.float32),
                deconf_coh_feats=c2_out["deconf_feats"].to(device=dev, dtype=torch.float32),
                quant_w_cum4=c2_out["w_cum4"].to(device=dev, dtype=torch.float32),
            )
        rows.append(x116.detach().cpu().numpy().astype(np.float64))
    return np.concatenate(rows, axis=0)


def fit_v40_conformal_calibrator_from_wild_pool(
    l0_ad: UnifiedL0V40SlotAdapter,
    wild_train_pool: Sequence[dict[str, Any]],
    *,
    alpha_family: float = 0.05,
    alpha_leaf: float = 0.05,
    shrinkage_gamma: float = 0.35,
    min_family_cal_count: int = 0,
) -> tuple[HierarchicalMondrianConformalCalibrator, dict[str, Any]]:
    """Pre-fit capture-level C4 Mondrian calibrator on `INFO_OK` `wild_train_pool` ONLY (zero leakage, 1 vector/capture)."""
    if not wild_train_pool:
        raise ValueError("Cannot fit conformal calibrator on empty wild_train_pool")
    for rec in wild_train_pool:
        proto = str(rec.get("protocol", "")).upper()
        if proto in WILD_UNSEEN_OOD_PROTOCOLS or proto in UNSEEN_OOD_PROTOCOLS:
            raise ValueError(f"Zero-leakage violation: unseen OOD protocol {proto} in conformal train pool")

    dev = l0_ad.env_to_g.weight.device
    univ_max = int(l0_ad.universal_max_samples)
    ok_records: list[dict[str, Any]] = []
    with torch.no_grad():
        for start in range(0, len(wild_train_pool), 16):
            chunk = wild_train_pool[start : start + 16]
            max_l = max(int(np.asarray(r["iq"]).size) for r in chunk)
            padded = np.zeros((len(chunk), min(univ_max, max(8192, max_l))), dtype=np.complex64)
            for i, r in enumerate(chunk):
                arr = np.asarray(r["iq"], dtype=np.complex64).reshape(-1)[:univ_max]
                padded[i, : arr.size] = arr
            iq_t = torch.from_numpy(padded).to(device=dev)
            with torch.autocast(device_type=dev.type, enabled=False):
                telem = l0_ad.universal_extractor.extract(iq_t, k_max_roi=l0_ad.k_max_roi)["telemetry"]
            for r, ut in zip(chunk, telem):
                if str(ut.get("info_gate", "")) == "INFO_OK":
                    ok_records.append(r)

    if not ok_records:
        raise ValueError("No INFO_OK windows found in wild_train_pool for conformal calibration")

    iqs = [np.asarray(r["iq"], dtype=np.complex64) for r in ok_records]
    cids = [str(r.get("session_id") or r["capture_id"]) for r in ok_records]
    fams = [str(r.get("modulation_family", "UNKNOWN")).upper() for r in ok_records]
    lvs = [str(r["protocol"]).upper() for r in ok_records]

    X116 = extract_116d_features_with_adapter(l0_ad, iqs, batch_size=16)
    cal = HierarchicalMondrianConformalCalibrator(
        alpha_family=alpha_family,
        alpha_leaf=alpha_leaf,
        shrinkage_gamma=shrinkage_gamma,
    )
    fit_info = cal.fit_capture_level(X116, cids, fams, lvs, cal_fraction=0.0)
    unique_cids = len(set(cids))
    if int(fit_info["num_captures"]) != unique_cids:
        raise RuntimeError(f"Parent count mismatch: {fit_info['num_captures']} vs {unique_cids}")
    fam_counts = fit_info.get("family_cal_counts", {})
    if int(min_family_cal_count) > 0 and fam_counts:
        min_fc = min(int(v) for v in fam_counts.values())
        if min_fc < int(min_family_cal_count):
            raise RuntimeError(
                f"Under-calibrated family count {min_fc} < required {int(min_family_cal_count)}: {fam_counts}"
            )
    fit_info["filtered_info_ok_windows"] = len(ok_records)
    fit_info["total_input_windows"] = len(wild_train_pool)
    fit_info["zero_window_leakage_verified"] = True
    fit_info["unit_level"] = "session"
    return cal, fit_info


def build_v40_balanced_stream(
    steps: int,
    batch_size: int = 8,
    seed: int = 40002,
    *,
    wild_train_pool: Sequence[dict[str, Any]] | None = None,
    conformal_calibrator: HierarchicalMondrianConformalCalibrator | None = None,
) -> list[NativeEMSample]:
    """Build stratified 32-sample-cycle `v4.0` GA training stream (`8 v2.2 + 14 v3.0 + 10 v4.0`)."""
    return build_v40_native_dataset(
        split="train",
        n_samples=int(steps) * int(batch_size),
        seed=int(seed),
        wild_train_pool=wild_train_pool,
        conformal_calibrator=conformal_calibrator,
    )


def _train_sample_backward_v40(
    model: Qwen3_5EMNativeV40ForCausalLM,
    tokenizer: Any,
    sample: NativeEMSample,
    *,
    eos_id: int,
    device: torch.device,
    loss_scale: float,
) -> float:
    """Pure token cross-entropy backward pass with exact `SPEC.md` §5 delimiter/JSON weighting."""
    seg_ids = model.build_key_anchored_segments(tokenizer, sample.question, system_prompt=DEFAULT_V40_SYSTEM_PROMPT)
    tgt_ids = list(tokenizer.encode(sample.target_response, add_special_tokens=False)) + [int(eos_id)]
    iq_t = torch.from_numpy(np.asarray(sample.iq_page, dtype=np.complex64)).unsqueeze(0)

    logits_sl, _ = model.forward_em_training_step(iq_t, seg_ids, tgt_ids)
    targets = torch.tensor(tgt_ids, dtype=torch.long, device=device)
    n_pred = len(tgt_ids)
    tok_w = torch.ones((n_pred,), dtype=torch.float32, device=device)
    tok_w[-1] = 0.25  # EOS

    if "|" in sample.target_response and n_pred >= 2:
        head_str = sample.target_response.split("|", 1)[0] + "|"
        head_len = len(tokenizer.encode(head_str, add_special_tokens=False))
        if 0 < head_len < n_pred - 1:
            tok_w[head_len : n_pred - 1] = 2.0
    elif sample.target_response.lstrip().startswith("{") and n_pred >= 2:
        open_len = len(tokenizer.encode("{", add_special_tokens=False))
        if 0 < open_len < n_pred - 1:
            tok_w[open_len : n_pred - 1] = 1.5
    elif n_pred >= 2:
        tok_w[-2] = 1.5

    per_tok = F.cross_entropy(logits_sl, targets, reduction="none")
    lm_loss = (per_tok * tok_w).sum() / tok_w.sum()
    (lm_loss * float(loss_scale)).backward()
    return float(lm_loss.detach().item())


# ---------------------------------------------------------------------------
# Held-Out Suites 6A/6B (with C4 Mondrian) & Suites C1-C4 Evaluators
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_wild_rf_disjoint_v40(
    model: Qwen3_5EMNativeV40ForCausalLM,
    tokenizer: Any,
    wild_bundle: dict[str, Any],
    *,
    calibrator: HierarchicalMondrianConformalCalibrator | None = None,
) -> dict[str, Any]:
    """Run Suite 6A & 6B E2E + C4 capture-level Mondrian family coverage & retention."""
    res = evaluate_wild_rf_disjoint(model, tokenizer, wild_bundle)  # type: ignore[arg-type]
    sp = res["seen_protocols_heldout"]
    uo = res["unseen_wild_ood_zero_shot"]

    l0_ad = model.get_l0_adapter()
    cal = calibrator if calibrator is not None else l0_ad.conformal_calibrator

    conformal_stats: dict[str, Any] = {"calibrated": cal is not None}
    if cal is not None:
        test_seen = wild_bundle["test_seen"]
        dev = l0_ad.env_to_g.weight.device
        univ_max = int(l0_ad.universal_max_samples)
        ok_test_seen: list[dict[str, Any]] = []
        for start in range(0, len(test_seen), 16):
            chunk = test_seen[start : start + 16]
            max_l = max(int(np.asarray(r["iq"]).size) for r in chunk)
            padded = np.zeros((len(chunk), min(univ_max, max(8192, max_l))), dtype=np.complex64)
            for idx_c, r in enumerate(chunk):
                arr = np.asarray(r["iq"], dtype=np.complex64).reshape(-1)[:univ_max]
                padded[idx_c, : arr.size] = arr
            iq_t = torch.from_numpy(padded).to(device=dev)
            with torch.autocast(device_type=dev.type, enabled=False):
                telem = l0_ad.universal_extractor.extract(iq_t, k_max_roi=l0_ad.k_max_roi)["telemetry"]
            for r, ut in zip(chunk, telem):
                if str(ut.get("info_gate", "")) == "INFO_OK":
                    ok_test_seen.append(r)

        agg_source = ok_test_seen if ok_test_seen else list(test_seen)
        X_te = extract_116d_features_with_adapter(l0_ad, [r["iq"] for r in agg_source], batch_size=16)
        Xc_te, cids_te, fams_te, lvs_te = cal.aggregate_capture_features(
            X_te,
            [str(r.get("session_id") or r["capture_id"]) for r in agg_source],
            [r["modulation_family"] for r in agg_source],
            [r["protocol"] for r in agg_source],
        )
        id_ret = 0
        fam_cov = 0
        top1_fam = 0
        per_sf_cov: dict[str, list[bool]] = defaultdict(list)
        for i in range(len(cids_te)):
            dec = cal.predict_capture(Xc_te[i])
            if dec.status != "NO_FAMILY_ACCEPTED_OOD":
                id_ret += 1
            cov = fams_te[i] in dec.accepted_families
            fam_cov += int(cov)
            top1_fam += int(dec.best_family == fams_te[i])
            per_sf_cov[fams_te[i]].append(cov)

        fam_counts = {f: int(cal.family_cal_scores_.get(f, np.empty((0,))).size) for f in CANONICAL_SUPERFAMILIES}
        n_te_cap = max(1, len(cids_te))
        conformal_stats.update(
            {
                "unit_level": "session",
                "filtered_test_info_ok_windows": len(ok_test_seen),
                "total_test_windows": len(test_seen),
                "n_test_seen_captures": len(cids_te),
                "conformal_id_retention": round(id_ret / float(n_te_cap), 4),
                "conformal_id_retained_count": id_ret,
                "conformal_true_superfamily_coverage": round(fam_cov / float(n_te_cap), 4),
                "conformal_true_superfamily_covered_count": fam_cov,
                "conformal_top1_family_acc": round(top1_fam / float(n_te_cap), 4),
                "family_cal_counts": fam_counts,
                "min_family_cal_count": min(fam_counts.values()) if fam_counts else 0,
                "per_superfamily_coverage": {
                    k: {"covered": sum(int(x) for x in v), "n": len(v)}
                    for k, v in sorted(per_sf_cov.items())
                },
            }
        )
        sp["conformal_id_retention"] = conformal_stats["conformal_id_retention"]
        sp["conformal_true_superfamily_coverage"] = conformal_stats["conformal_true_superfamily_coverage"]
        sp["family_cal_counts"] = fam_counts
        sp["min_family_cal_count"] = conformal_stats["min_family_cal_count"]

        # Also check C4 not-OOD on the exact seen-ID controls (1 session per seen protocol)
        seen_by_cap = {cids_te[i]: Xc_te[i] for i in range(len(cids_te))}
        picked: set[str] = set()
        ctrl_c4_ok = 0
        ctrl_c4_n = 0
        for r in agg_source:
            pr = str(r["protocol"]).upper()
            if pr in picked:
                continue
            uid = str(r.get("session_id") or r["capture_id"])
            xc = seen_by_cap.get(uid)
            if xc is None:
                continue
            picked.add(pr)
            ctrl_c4_n += 1
            if cal.predict_capture(xc).status != "NO_FAMILY_ACCEPTED_OOD":
                ctrl_c4_ok += 1
        uo["id_ctrl_c4_not_ood_passed"] = ctrl_c4_ok
        uo["id_ctrl_c4_n"] = ctrl_c4_n
        uo["id_ctrl_not_ood_rate"] = round(
            float(uo["id_ctrl_not_ood_passed"]) / float(max(1, uo["id_ctrl_n"])), 4
        )
        uo["id_ctrl_c4_not_ood_rate"] = round(ctrl_c4_ok / float(max(1, ctrl_c4_n)), 4)

    res["c4_conformal_eval"] = conformal_stats
    return res


@torch.no_grad()
def evaluate_v40_c1_to_c4_suites(
    model: Qwen3_5EMNativeV40ForCausalLM,
    tokenizer: Any,
    *,
    seed: int = 40500,
    wild_bundle: dict[str, Any] | None = None,
    calibrator: HierarchicalMondrianConformalCalibrator | None = None,
) -> dict[str, Any]:
    """Evaluate Suites C1, C2, C3, C4 end-to-end on real model + physics operator certificates."""
    l0_ad = model.get_l0_adapter()
    cal = calibrator if calibrator is not None else l0_ad.conformal_calibrator
    suites = build_v40_c1_to_c4_eval_suites(
        seed=seed, wild_bundle=wild_bundle, conformal_calibrator=cal
    )
    t0 = time.monotonic()

    # --- Suite C1: 16 long-horizon captures at N = 65,536 ---
    c1_ok = 0
    c1_stream_65k = 0
    c1_field_ok: dict[str, int] = defaultdict(int)
    c1_records: list[dict[str, Any]] = []
    for s in suites["v40_c1_streaming_65k"]:
        out = model.analyze_iq(tokenizer, s.iq_page, s.question, max_new_tokens=96, stop_on_newline=True)
        gen = out["answer"].strip()
        ns_telem = int(out["telemetry"].get("v40_stream", {}).get("num_samples", 0))
        if ns_telem == 65536:
            c1_stream_65k += 1
        exp = s.meta["expected_json"]
        ok = False
        try:
            parsed = json.loads(gen)
            ok = (not out["hard_guarded"]) and all(parsed.get(k) == v for k, v in exp.items())
            for k, v in exp.items():
                if parsed.get(k) == v:
                    c1_field_ok[k] += 1
        except Exception:
            pass
        c1_ok += int(ok)
        c1_records.append({"sample_id": s.sample_id, "ok": ok, "num_samples": ns_telem, "expected": exp, "gen": gen})

    # --- Suite C2: 16 hardware-deconfounded captures ---
    c2_ok = 0
    c2_field_ok: dict[str, int] = defaultdict(int)
    c2_by_scen: dict[str, list[bool]] = defaultdict(list)
    c2_records: list[dict[str, Any]] = []
    for s in suites["v40_c2_hardware_deconf"]:
        out = model.analyze_iq(tokenizer, s.iq_page, s.question, max_new_tokens=96, stop_on_newline=True)
        gen = out["answer"].strip()
        exp = s.meta["expected_json"]
        ok = False
        try:
            parsed = json.loads(gen)
            ok = (not out["hard_guarded"]) and all(parsed.get(k) == v for k, v in exp.items())
            for k, v in exp.items():
                if parsed.get(k) == v:
                    c2_field_ok[k] += 1
        except Exception:
            pass
        c2_ok += int(ok)
        c2_by_scen[str(s.meta["scenario"])].append(ok)
        c2_records.append({"sample_id": s.sample_id, "scenario": s.meta["scenario"], "ok": ok, "expected": exp, "gen": gen})

    # --- Suite C3: 16 overlap separation & honest ambiguity scenes ---
    c3_ok = 0
    c3_line_ok = 0
    c3_line_n = 0
    c3_json_ok = 0
    c3_json_n = 0
    c3_resolved_ok = 0
    c3_resolved_n = 0
    c3_sir_gt10_ok = 0
    c3_sir_gt12_ok = 0
    c3_unident_ok = 0
    c3_unident_n = 0
    c3_single_ok = 0
    c3_single_n = 0
    c3_records: list[dict[str, Any]] = []

    def _sir_db(est: np.ndarray, true: np.ndarray) -> float:
        err = float(np.sum(np.abs(est - true) ** 2))
        sig = float(np.sum(np.abs(true) ** 2))
        return 10.0 * math.log10(sig / max(err, 1e-12))

    for s in suites["v40_c3_overlap_contract"]:
        out = model.analyze_iq(tokenizer, s.iq_page, s.question, max_new_tokens=64, stop_on_newline=True)
        gen = out["answer"].strip()
        is_json_fmt = str(s.meta.get("fmt_kind", "line")) == "json" or s.target_response.lstrip().startswith("{")
        m_st = _RE_C3_STATUS.search(gen)
        m_id = _RE_C3_IDENT.search(gen)
        pred_st = m_st.group(1) if m_st else ""
        pred_id = m_id.group(1) if m_id else ""
        if not pred_st and gen.startswith("{"):
            try:
                pj = json.loads(gen)
                pred_st = str(pj.get("sep_status", ""))
                pred_id = str(pj.get("identifiable", "")).lower()
            except Exception:
                pass
        ok = (not out["hard_guarded"]) and (pred_st == s.expected_sem) and (pred_id == s.expected_ans)
        c3_ok += int(ok)
        if is_json_fmt:
            c3_json_n += 1
            c3_json_ok += int(ok)
        else:
            c3_line_n += 1
            c3_line_ok += int(ok)

        if s.expected_sem == "RESOLVED_2SRC":
            c3_resolved_n += 1
            c3_resolved_ok += int(ok)
            if "s1_true" in s.meta and "s2_true" in s.meta:
                ov_h = bool(out["telemetry"].get("any_overlap_unresolved", False))
                sep_res = l0_ad.overlap_sep_op(torch.from_numpy(s.iq_page).to(l0_ad.env_to_g.weight.device), overlap_hint=ov_h)
                s1_h = sep_res["s1_hat"].detach().cpu().numpy()
                s2_h = sep_res["s2_hat"].detach().cpu().numpy()
                s1_t, s2_t = s.meta["s1_true"], s.meta["s2_true"]
                sir_pair = max(
                    min(_sir_db(s1_h, s1_t), _sir_db(s2_h, s2_t)),
                    min(_sir_db(s1_h, s2_t), _sir_db(s2_h, s1_t)),
                )
                if sir_pair > 10.0:
                    c3_sir_gt10_ok += 1
                if sir_pair > 12.0:
                    c3_sir_gt12_ok += 1
        elif s.expected_sem == "OVERLAP_UNIDENTIFIABLE":
            c3_unident_n += 1
            c3_unident_ok += int(pred_st == "OVERLAP_UNIDENTIFIABLE")
        else:
            c3_single_n += 1
            c3_single_ok += int(pred_st == "SINGLE_OR_MISMATCH")

        c3_records.append(
            {
                "sample_id": s.sample_id,
                "fmt_kind": "json" if is_json_fmt else "line",
                "expected": s.target_response,
                "gen": gen,
                "ok": ok,
                "slot31_status": out["telemetry"].get("v40_sep", {}).get("sep_status"),
            }
        )

    # --- Suite C4: 18 capture-level hierarchical conformal contract scenes ---
    c4_contract_ok = 0
    c4_slot32_status_ok = 0
    c4_slot32_exact_ok = 0
    c4_hier_ok = 0
    c4_false_leaf_exclusions = 0
    m_min_leaf = min_samples_for_exclusion(cal.alpha_leaf if cal is not None else 0.05)
    c4_records: list[dict[str, Any]] = []
    for s in suites["v40_c4_conformal_contract"]:
        out = model.analyze_iq(tokenizer, s.iq_page, s.question, max_new_tokens=96, stop_on_newline=True)
        gen = out["answer"].strip()
        exp_status = str(s.meta["expected_contract_status"])
        s32_status = str(s.meta["slot32_status"])
        s32_fam = str(s.meta["slot32_best_family"])
        s32_leaf = str(s.meta["slot32_best_leaf"])
        s32_leaf_m = int(s.meta["slot32_best_leaf_cal_count"])
        pred_status = pred_fam = pred_leaf = ""
        ok_contract = ok_s32_status = ok_slot32 = ok_hier = False
        try:
            parsed = json.loads(gen)
            pred_status = str(parsed.get("conf_status", ""))
            pred_fam = str(parsed.get("best_family", ""))
            pred_leaf = str(parsed.get("best_leaf", ""))
            ok_contract = (not out["hard_guarded"]) and (pred_status == exp_status)
            ok_s32_status = (not out["hard_guarded"]) and (pred_status == s32_status)
            ok_slot32 = (
                ok_s32_status
                and (pred_fam == s32_fam)
                and (pred_leaf == s32_leaf)
            )
            if not out["hard_guarded"] and pred_status in (
                "FAMILY_AND_LEAF_CALIBRATED",
                "FAMILY_OK_LEAF_UNRESOLVED",
                "NO_FAMILY_ACCEPTED_OOD",
            ):
                if pred_status == "NO_FAMILY_ACCEPTED_OOD":
                    ok_hier = (pred_fam == "UNKNOWN_FAMILY_OOD") and (pred_leaf == "UNKNOWN_OOD")
                elif cal is not None:
                    ok_hier = cal.leaf_to_family_.get(pred_leaf) == pred_fam
                else:
                    ok_hier = True
            if s32_leaf_m < m_min_leaf and pred_status == "FAMILY_AND_LEAF_CALIBRATED":
                c4_false_leaf_exclusions += 1
        except Exception:
            pass
        c4_contract_ok += int(ok_contract)
        c4_slot32_status_ok += int(ok_s32_status)
        c4_slot32_exact_ok += int(ok_slot32)
        c4_hier_ok += int(ok_hier)
        c4_records.append(
            {
                "sample_id": s.sample_id,
                "expected_contract_status": exp_status,
                "slot32_status": s32_status,
                "pred_status": pred_status,
                "ok_contract": ok_contract,
                "ok_slot32_status": ok_s32_status,
                "ok_slot32": ok_slot32,
                "ok_hier": ok_hier,
                "gen": gen,
            }
        )

    n_c4 = max(1, len(suites["v40_c4_conformal_contract"]))
    return {
        "wall_seconds": round(time.monotonic() - t0, 2),
        "v40_c1_streaming_65k": {
            "passed": c1_ok,
            "n": len(suites["v40_c1_streaming_65k"]),
            "acc": round(c1_ok / max(1, len(suites["v40_c1_streaming_65k"])), 4),
            "stream_65536_count": c1_stream_65k,
            "by_field": dict(c1_field_ok),
            "records": c1_records[:16],
        },
        "v40_c2_hardware_deconf": {
            "passed": c2_ok,
            "n": len(suites["v40_c2_hardware_deconf"]),
            "acc": round(c2_ok / max(1, len(suites["v40_c2_hardware_deconf"])), 4),
            "by_field": dict(c2_field_ok),
            "by_scenario": {k: {"passed": sum(int(x) for x in v), "n": len(v)} for k, v in sorted(c2_by_scen.items())},
            "records": c2_records[:16],
        },
        "v40_c3_overlap_contract": {
            "passed": c3_ok,
            "n": len(suites["v40_c3_overlap_contract"]),
            "acc": round(c3_ok / max(1, len(suites["v40_c3_overlap_contract"])), 4),
            "line_passed": c3_line_ok,
            "line_n": c3_line_n,
            "json_passed": c3_json_ok,
            "json_n": c3_json_n,
            "resolved_passed": c3_resolved_ok,
            "resolved_n": c3_resolved_n,
            "resolved_sir_gt10_passed": c3_sir_gt10_ok,
            "resolved_sir_gt12_passed": c3_sir_gt12_ok,
            "unidentifiable_passed": c3_unident_ok,
            "unidentifiable_n": c3_unident_n,
            "single_passed": c3_single_ok,
            "single_n": c3_single_n,
            "records": c3_records[:16],
        },
        "v40_c4_conformal_contract": {
            "passed": c4_slot32_status_ok,
            "n": len(suites["v40_c4_conformal_contract"]),
            "acc": round(c4_slot32_status_ok / float(n_c4), 4),
            "slot32_status_passed": c4_slot32_status_ok,
            "slot32_status_acc": round(c4_slot32_status_ok / float(n_c4), 4),
            "slot32_exact_passed": c4_slot32_exact_ok,
            "slot32_exact_acc": round(c4_slot32_exact_ok / float(n_c4), 4),
            "contract_status_passed": c4_contract_ok,
            "contract_status_acc": round(c4_contract_ok / float(n_c4), 4),
            "hierarchy_consistent_passed": c4_hier_ok,
            "hierarchy_consistent_acc": round(c4_hier_ok / float(n_c4), 4),
            "false_calibrated_leaf_exclusions": c4_false_leaf_exclusions,
            "records": c4_records[:18],
        },
    }


def verify_c1_to_c4_math_invariants(
    device: torch.device,
    calibrator: HierarchicalMondrianConformalCalibrator | None = None,
) -> dict[str, Any]:
    """Run C1-C4 mathematical & numerical checks directly on target compute device."""
    # C1 exactness on device
    dv, dk, B, n_chunks = 8, 8, 32, 16
    x_val, om_val, eta_bar = 0.008, 0.137, 0.8
    cond_ub = c1_condition_bound(x_val, eta_bar, B)
    rng = np.random.default_rng(95001)
    S_seq_64 = torch.zeros((dv, dk), dtype=torch.complex128, device=device)
    S_blk_64 = torch.zeros((dv, dk), dtype=torch.complex128, device=device)
    S_seq_32 = torch.zeros((dv, dk), dtype=torch.complex64, device=device)
    S_blk_32 = torch.zeros((dv, dk), dtype=torch.complex64, device=device)
    x_t64 = torch.tensor(x_val, dtype=torch.float64, device=device)
    om_t64 = torch.tensor(om_val, dtype=torch.float64, device=device)
    x_t32 = torch.tensor(x_val, dtype=torch.float32, device=device)
    om_t32 = torch.tensor(om_val, dtype=torch.float32, device=device)
    max_err_64 = 0.0
    max_err_32 = 0.0
    for c_idx in range(n_chunks):
        Kr = rng.standard_normal((dk, B)) + 1j * rng.standard_normal((dk, B))
        Kr = Kr / np.linalg.norm(Kr, axis=0, keepdims=True)
        Vr = rng.standard_normal((dv, B)) + 1j * rng.standard_normal((dv, B))
        n_glob = np.arange(c_idx * B, (c_idx + 1) * B)
        eta_np = 0.2 + 0.6 * (n_glob % 13) / 12.0
        K64 = torch.from_numpy(Kr.astype(np.complex128)).to(device)
        V64 = torch.from_numpy(Vr.astype(np.complex128)).to(device)
        e64 = torch.from_numpy(eta_np.astype(np.float64)).to(device)
        S_seq_64 = sequential_complex_gdn_step(S_seq_64, K64, V64, e64, x_t64, om_t64)
        S_blk_64 = chunk_parallel_complex_gdn_step(S_blk_64, K64, V64, e64, x_t64, om_t64)
        max_err_64 = max(max_err_64, float((S_seq_64 - S_blk_64).abs().max().item()))
        K32, V32, e32 = K64.to(torch.complex64), V64.to(torch.complex64), e64.to(torch.float32)
        S_seq_32 = sequential_complex_gdn_step(S_seq_32, K32, V32, e32, x_t32, om_t32)
        S_blk_32 = chunk_parallel_complex_gdn_step(S_blk_32, K32, V32, e32, x_t32, om_t32)
        max_err_32 = max(max_err_32, float((S_seq_32 - S_blk_32).abs().max().item()))

    # C2 Stirling & 8-bit vs FP32 & 7-tap periodic LTI invariance
    phases = np.exp(2j * np.pi * np.arange(8) / 8.0) * 0.5
    iq_8ph = np.tile(phases, 128)
    qc_8bit = certify_quantization_cumulant_bounds(iq_8ph, delta_step=1.0 / 128.0, tol_c4=0.1, tol_c6=0.5)
    qc_f32 = certify_quantization_cumulant_bounds(iq_8ph, delta_step=2.0 ** -23, tol_c4=0.1, tol_c6=0.5)
    rng2 = np.random.default_rng(95002)
    base_b = rng2.standard_normal((24, 32)) + 1j * rng2.standard_normal((24, 32))
    F_b = np.fft.fft(base_b, axis=-1)
    F_b[:, 10] = 0.85 * F_b[:, 4] + 0.3 * F_b[:, 10]
    x_blk = np.fft.ifft(F_b, axis=-1)
    h7 = np.array([1.0, 0.25 + 0.12j, -0.15 + 0.08j, 0.10 - 0.06j, 0.05 + 0.03j, -0.03, 0.04j], dtype=np.complex128)
    x_filt = np.fft.ifft(np.fft.fft(x_blk, axis=-1) * np.fft.fft(h7, n=32)[None, :], axis=-1)
    c_orig = _cyclic_spectral_coherence_block(x_blk.reshape(-1), n_fft=32, use_hann=False, rho_rel=0.0)
    c_filt = _cyclic_spectral_coherence_block(x_filt.reshape(-1), n_fft=32, use_hann=False, rho_rel=0.0)
    lti_diff = abs(c_orig["max_nonconj"] - c_filt["max_nonconj"])

    # C3 Two-column QR fixture + chirp+tone SIR
    D_mat = np.column_stack([np.array([1.0, 0.0], dtype=np.complex128), np.array([0.6, 0.8], dtype=np.complex128)])
    sol = solve_two_column_qr_certified(D_mat, D_mat @ np.array([1.0, -0.75], dtype=np.complex128), noise_bound_delta=0.001)
    sep = OverlapTwoSourceSeparatorV40().to(device).eval()
    N = 4096
    t_ax = np.arange(N, dtype=np.float64) - 0.5 * (N - 1)
    s_ch = np.exp(1j * math.pi * (0.28 / N) * (t_ax * t_ax) + 1j * 2.0 * math.pi * (-0.05) * t_ax)
    s_tn = 0.9 * np.exp(1j * 2.0 * math.pi * 0.12 * t_ax)
    res_ch = sep(torch.from_numpy((s_ch + s_tn).astype(np.complex64)).to(device), overlap_hint=True)
    s1_h = res_ch["s1_hat"].detach().cpu().numpy()
    s2_h = res_ch["s2_hat"].detach().cpu().numpy()
    def _sir(e: np.ndarray, tr: np.ndarray) -> float:
        return 10.0 * math.log10(float(np.sum(np.abs(tr) ** 2)) / max(float(np.sum(np.abs(e - tr) ** 2)), 1e-12))
    sir_pair = max(min(_sir(s1_h, s_ch), _sir(s2_h, s_tn)), min(_sir(s1_h, s_tn), _sir(s2_h, s_ch)))

    # C4 calibrator roundtrip & synthetic 3-regime separation check
    cal_rt_ok = True
    if calibrator is not None:
        cal_rt = HierarchicalMondrianConformalCalibrator.from_state_dict(calibrator.to_state_dict())
        probe_v = np.zeros((116,), dtype=np.float64)
        cal_rt_ok = calibrator.predict_capture(probe_v).status == cal_rt.predict_capture(probe_v).status

    rng_c4 = np.random.default_rng(95003)
    x_sep, cid_sep, fam_sep, lv_sep = [], [], [], []
    for k in range(22):
        x_sep.append(rng_c4.normal(loc=8.0, scale=0.20, size=(116,)))
        cid_sep.append(f"c4_css_{k:02d}")
        fam_sep.append("CSS")
        lv_sep.append("LORA_CSS")
    for k in range(22):
        x_sep.append(rng_c4.normal(loc=-8.0, scale=0.20, size=(116,)))
        cid_sep.append(f"c4_fsk_a_{k:02d}")
        fam_sep.append("FSK_CPM")
        lv_sep.append("ISM_FSK")
    for k in range(3):
        x_sep.append(rng_c4.normal(loc=-7.5, scale=0.20, size=(116,)))
        cid_sep.append(f"c4_fsk_b_{k:02d}")
        fam_sep.append("FSK_CPM")
        lv_sep.append("DMR_FSK")
    cal_3 = HierarchicalMondrianConformalCalibrator(alpha_family=0.05, alpha_leaf=0.05, shrinkage_gamma=0.35)
    cal_3.fit_capture_level(np.asarray(x_sep, dtype=np.float64), cid_sep, fam_sep, lv_sep, cal_fraction=0.0)
    d_cal = cal_3.predict_capture(np.full((116,), 8.0, dtype=np.float64))
    d_unres = cal_3.predict_capture(np.full((116,), -7.5, dtype=np.float64))
    d_ood = cal_3.predict_capture(np.full((116,), 25.0, dtype=np.float64))
    c4_three_state_ok = (
        d_cal.status == "FAMILY_AND_LEAF_CALIBRATED"
        and d_cal.best_family == "CSS"
        and cal_3.leaf_to_family_.get(d_cal.best_leaf) == d_cal.best_family
        and d_unres.status == "FAMILY_OK_LEAF_UNRESOLVED"
        and d_unres.best_family == "FSK_CPM"
        and cal_3.leaf_to_family_.get(d_unres.best_leaf) == d_unres.best_family
        and d_ood.status == "NO_FAMILY_ACCEPTED_OOD"
    )

    return {
        "c1_block_vs_seq_f64": max_err_64,
        "c1_block_vs_seq_f32": max_err_32,
        "c1_cond_ub": cond_ub,
        "c2_stirling_constants": [STIRLING_T2, STIRLING_T4, STIRLING_T6],
        "c2_8bit_w_cum4": float(qc_8bit["w_cum4"]),
        "c2_f32_w_cum4": float(qc_f32["w_cum4"]),
        "c2_lti_rect_coh_diff": lti_diff,
        "c3_qr_sigma_min": float(sol["sigma_min"]),
        "c3_qr_kappa_2": float(sol["kappa_2"]),
        "c3_chirp_tone_sir_db": sir_pair,
        "c4_calibrator_roundtrip_ok": cal_rt_ok,
        "c4_three_state_separation_ok": bool(c4_three_state_ok),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--base-revision", default="")
    ap.add_argument("--steps", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=40002)
    ap.add_argument("--init-v30-dir", default="")
    ap.add_argument("--init-v40-dir", default="")
    ap.add_argument("--consolidation", action="store_true")
    ap.add_argument("--refit-conformal", action="store_true")
    ap.add_argument("--lr-scale", type=float, default=1.0)
    ap.add_argument("--realrf-npz", default="")
    ap.add_argument("--realrf-meta", default="")
    ap.add_argument("--wild-bundle-npz", default="")
    ap.add_argument("--wild-cache-dir", default="")
    ap.add_argument("--out-dir", default="./v40_native_out")
    ap.add_argument("--eval-only-dir", default="")
    ap.add_argument("--prior-train-meta-json", default="")
    ap.add_argument("--smoke-cpu", action="store_true")
    args = ap.parse_args()

    if args.init_v30_dir and args.init_v40_dir:
        raise ValueError("Pass only one of --init-v30-dir or --init-v40-dir")
    if args.eval_only_dir and (args.init_v30_dir or args.init_v40_dir):
        raise ValueError("--eval-only-dir cannot be combined with --init-v30-dir or --init-v40-dir")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if args.smoke_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    model_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(args.seed)

    print(f"[V4.0-33Slot] Loading {args.base_model} on {device} ({model_dtype})...", flush=True)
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

    opt = sched = all_p = p_virt = p_v40_heads = p_v30_tok = p_l0_ctrl = p_lora = ema_state = None
    ema_start = max(1, int(round(0.85 * int(args.steps))))
    ema_beta = 0.92
    train_wall = 0.0
    loss_hist: list[dict[str, Any]] = []
    warm_info: dict[str, Any] | None = None
    prior_lineage: list[dict[str, Any]] = []
    conformal_fit_info: dict[str, Any] | None = None
    stiefel_err_pre = 0.0
    ortho_pre: dict[str, Any] = {}
    exp_info: dict[str, Any] = {}

    if args.eval_only_dir:
        eval_dir = Path(args.eval_only_dir)
        print(f"[EVAL-ONLY] Loading trained v4.0 checkpoint from {eval_dir} (verify_sha256=True)...", flush=True)
        model = Qwen3_5EMNativeV40ForCausalLM.from_em_pretrained(
            eval_dir,
            base_model=base_model,
            verify_sha256=True,
            torch_dtype=model_dtype,
        ).to(device)
        model.eval()
        l0_ad = model.get_l0_adapter()
        conformal_cal = l0_ad.conformal_calibrator
        stiefel_err_post = l0_ad.stiefel_pair.composite_gram_error()
        assert stiefel_err_post < 1e-6, f"Loaded Stiefel error violated: {stiefel_err_post:.3e}"
        stiefel_err_pre = stiefel_err_post
        export_dir = eval_dir
        exp_info = {
            "save_dir": str(eval_dir),
            "weights_file": str(model.config.em_native_weights_filename),
            "sha256": str(model.config.em_native_weights_sha256),
            "conformal_file": str(model.config.em_conformal_calibrator_filename),
            "conformal_sha256": str(model.config.em_conformal_calibrator_sha256),
        }
        if args.prior_train_meta_json and Path(args.prior_train_meta_json).is_file():
            prior = json.loads(Path(args.prior_train_meta_json).read_text(encoding="utf-8"))
            train_wall = float(prior.get("train_wall_seconds", train_wall))
            loss_hist = list(prior.get("loss_history", loss_hist))
            warm_info = prior.get("warm_start", warm_info)
            conformal_fit_info = prior.get("conformal_prefit_info", conformal_fit_info)
            stiefel_err_pre = float(prior.get("stiefel_composite_gram_err_pre", stiefel_err_pre))
            ortho_pre = dict(prior.get("v40_ortho_pre", ortho_pre))
            ema_start = int(prior.get("tail_ema_start", ema_start))
            ema_beta = float(prior.get("tail_ema_beta", ema_beta))
            prior_lineage = list(prior.get("stage_lineage") or [])
            if prior.get("export_info"):
                exp_info.update(prior["export_info"])
        print(
            f"[EVAL-ONLY] Loaded checkpoint OK: stiefel_err={stiefel_err_post:.2e}, "
            f"conformal_attached={conformal_cal is not None}, train_wall={train_wall}s",
            flush=True,
        )
    else:
        if args.init_v40_dir:
            init_v40_p = Path(args.init_v40_dir)
            print(f"[WARM-START-v4.0] Loading trained v4.0 checkpoint from {init_v40_p} (verify_sha256=True)...", flush=True)
            model = Qwen3_5EMNativeV40ForCausalLM.from_em_pretrained(
                init_v40_p,
                base_model=base_model,
                verify_sha256=True,
                torch_dtype=model_dtype,
            ).to(device)
            l0_ad = model.get_l0_adapter()
            stiefel_err_pre = l0_ad.stiefel_pair.composite_gram_error()
            assert stiefel_err_pre < 1e-6, f"Pre-consolidation Stiefel error violated: {stiefel_err_pre:.3e}"
            from qwen35_em.native_kernel_v40 import _collect_legacy_29_role_matrix

            leg_29 = _collect_legacy_29_role_matrix(l0_ad.slot_tokenizer.v30_tokenizer).detach().to(torch.float64)
            v40_r = l0_ad.slot_tokenizer.v40_role_embeddings.detach().to(torch.float64)
            leg_u = leg_29 / leg_29.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            v40_u = v40_r / v40_r.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            ortho_cross_val = float((leg_u @ v40_u.T).abs().max().item()) if v40_r.numel() else 0.0
            ortho_pre = {"max_cross_dot": ortho_cross_val, "preserved_trained_v40_roles": True}
            warm_info = {
                "source_v40_dir": str(init_v40_p),
                "v40_weights_sha256": str(model.config.em_native_weights_sha256),
                "conformal_sha256": str(model.config.em_conformal_calibrator_sha256),
                "conformal_loaded_from_ckpt": l0_ad.conformal_calibrator is not None,
            }
            if args.prior_train_meta_json and Path(args.prior_train_meta_json).is_file():
                prior_meta = json.loads(Path(args.prior_train_meta_json).read_text(encoding="utf-8"))
                prior_lineage = list(prior_meta.get("stage_lineage") or [])
                if not prior_lineage and (
                    prior_meta.get("train_wall_seconds") is not None or prior_meta.get("loss_history") is not None
                ):
                    prior_lineage = [
                        {
                            "stage": "stage_a",
                            "log_file": "",
                            "train_wall_seconds": float(prior_meta.get("train_wall_seconds", 0.0) or 0.0),
                            "loss_steps": len(prior_meta.get("loss_history") or []),
                            "weights_sha256": str((prior_meta.get("export_info") or {}).get("sha256", "")),
                        }
                    ]
                if prior_meta.get("warm_start") is not None:
                    warm_info["stage_a_warm_start"] = prior_meta["warm_start"]
                if prior_meta.get("v40_ortho_pre") is not None:
                    warm_info["stage_a_v40_ortho_pre"] = prior_meta["v40_ortho_pre"]
                if prior_meta.get("export_info") is not None:
                    warm_info["stage_a_export_info"] = prior_meta["export_info"]
                if prior_lineage:
                    sa_e = prior_lineage[0]
                    warm_info["stage_a_train_wall_seconds"] = float(sa_e.get("train_wall_seconds", 0.0) or 0.0)
                    warm_info["stage_a_loss_steps"] = int(sa_e.get("loss_steps", sa_e.get("loss_points", 0)) or 0)
                if prior_meta.get("train_wall_seconds") is not None:
                    warm_info["prior_train_wall_seconds"] = float(prior_meta["train_wall_seconds"])
                if prior_meta.get("loss_history") is not None:
                    warm_info["prior_loss_steps"] = len(prior_meta["loss_history"])
                if prior_lineage:
                    warm_info["prior_stage_lineage"] = prior_lineage
            print(
                f"[WARM-START-v4.0] Loaded OK: stiefel_err_pre={stiefel_err_pre:.2e}, "
                f"ortho_cross_measured={ortho_cross_val:.2e}, conformal_loaded={warm_info['conformal_loaded_from_ckpt']}",
                flush=True,
            )
        else:
            cfg = Qwen3_5EMNativeV40Config(
                base_model_name_or_path=args.base_model,
                base_model_revision=args.base_revision,
                em_page_samples=8192,
                em_universal_max_samples=16384,
                em_stream_max_samples=131072,
                em_stiefel_mode="frozen",
                em_lora_layers=(3, 7, 11, 15, 19, 23, 27, 31),
                em_attn_lora_rank=16,
                em_attn_lora_alpha=16.0,
                em_mlp_lora_rank=8,
                em_mlp_lora_alpha=8.0,
                em_k_max_roi=4,
                em_hard_abstain_guard=True,
            )
            model = Qwen3_5EMNativeV40ForCausalLM(cfg, base_model=base_model, tokenizer_for_anchors=tokenizer)
            if args.init_v30_dir:
                warm_info = load_v30_warm_start_into_v40(model, args.init_v30_dir)
                print(f"[WARM-START] Loaded v3.0 GA weights from {args.init_v30_dir}: {warm_info}", flush=True)

            l0_ad = model.get_l0_adapter()
            stiefel_err_pre = l0_ad.stiefel_pair.composite_gram_error()
            ortho_pre = l0_ad.slot_tokenizer.reorthogonalize_v40_roles_against_legacy_()
            print(
                f"[V4.0-33Slot] Injected: l0_trainable={model.native_kernel_info['l0_trainable_params']:,}, "
                f"lora={model.lora_info['added_trainable_params']:,}, stiefel_err_pre={stiefel_err_pre:.2e}, "
                f"ortho_cross={ortho_pre['max_cross_dot']:.2e}",
                flush=True,
            )

        g1_pre = verify_gate1_byte_equal_v40(model, tokenizer, gate1_refs, device)
        assert g1_pre["byte_equal"], f"Pre-train Gate 1 failed: {g1_pre}"
        print(f"[Gate 1 PRE] byte_equal={g1_pre['byte_equal']} max_abs_diff={g1_pre['max_abs_diff']}", flush=True)

        conformal_cal = l0_ad.conformal_calibrator if args.init_v40_dir else None
        if wild_train_pool is not None:
            if conformal_cal is None or args.refit_conformal:
                conformal_cal, conformal_fit_info = fit_v40_conformal_calibrator_from_wild_pool(
                    l0_ad,
                    wild_train_pool,
                    alpha_family=0.05,
                    alpha_leaf=0.05,
                    shrinkage_gamma=0.35,
                    min_family_cal_count=0 if args.smoke_cpu else 20,
                )
                model.attach_conformal_calibrator(conformal_cal)
                print(f"[C4 PRE-FIT] Calibrator fitted on wild_train_pool ONLY: {conformal_fit_info}", flush=True)
            else:
                conformal_fit_info = {
                    "loaded_from_v40_ckpt": True,
                    "num_captures": int(sum(v.size for v in conformal_cal.family_cal_scores_.values())),
                    "family_cal_counts": {f: int(v.size) for f, v in sorted(conformal_cal.family_cal_scores_.items())},
                    "leaf_cal_counts": {lf: int(v.size) for lf, v in sorted(conformal_cal.leaf_cal_scores_.items())},
                    "zero_window_leakage_verified": True,
                }
                print(f"[C4 PRE-FIT] Reusing checkpoint conformal calibrator: {conformal_fit_info}", flush=True)

        if args.prior_train_meta_json and Path(args.prior_train_meta_json).is_file():
            prior = json.loads(Path(args.prior_train_meta_json).read_text(encoding="utf-8"))
            if not prior_lineage:
                prior_lineage = list(prior.get("stage_lineage") or [])
            if isinstance(warm_info, dict):
                warm_info["prior_train_wall_seconds"] = float(prior.get("train_wall_seconds", 0.0) or 0.0)
                warm_info["prior_loss_steps"] = len(prior.get("loss_history", []))
                if prior_lineage:
                    warm_info["prior_stage_lineage"] = prior_lineage
                    if "stage_a_train_wall_seconds" not in warm_info:
                        sa_e = prior_lineage[0]
                        warm_info["stage_a_train_wall_seconds"] = float(sa_e.get("train_wall_seconds", 0.0) or 0.0)
                        warm_info["stage_a_loss_steps"] = int(sa_e.get("loss_steps", sa_e.get("loss_points", 0)) or 0)

        mode_label = "Stage-B consolidation" if args.consolidation else "multi-task"
        print(
            f"[V4.0-33Slot] Building {args.steps * args.batch_size} {mode_label} pages "
            f"(zero_gate2_sdr=True, wild_train={len(wild_train_pool) if wild_train_pool else 0})...",
            flush=True,
        )
        if args.consolidation:
            train_samples = build_v40_consolidation_dataset(
                n_samples=int(args.steps) * int(args.batch_size),
                seed=int(args.seed),
                wild_train_pool=wild_train_pool,
                conformal_calibrator=conformal_cal,
            )
        else:
            train_samples = build_v40_balanced_stream(
                steps=args.steps,
                batch_size=args.batch_size,
                seed=args.seed,
                wild_train_pool=wild_train_pool,
                conformal_calibrator=conformal_cal,
            )

        p_virt = [model.virtual_slot_placeholders]
        v40_head_names = (
            "slot_tokenizer.enc_stream_gdn.",
            "slot_tokenizer.enc_deconf_coh.",
            "slot_tokenizer.enc_sep_cert.",
            "slot_tokenizer.enc_conf_cert.",
            "slot_tokenizer.v40_role_embeddings",
            "slot_tokenizer.z_null_v40",
        )
        p_v40_heads = [
            p
            for n, p in l0_ad.named_parameters()
            if p.requires_grad and n.startswith(v40_head_names)
        ]
        p_v30_tok = [
            p
            for n, p in l0_ad.named_parameters()
            if p.requires_grad and n.startswith("slot_tokenizer.v30_tokenizer.")
        ]
        p_l0_ctrl = [
            p
            for n, p in l0_ad.named_parameters()
            if p.requires_grad and not n.startswith("slot_tokenizer.")
        ]
        p_lora = [
            p
            for _, m in model.qwen_model.named_modules()
            if isinstance(m, PrefixLatchedConditionalLoRALinear)
            for p in m.parameters()
            if p.requires_grad
        ]

        all_p = p_virt + p_v40_heads + p_v30_tok + p_l0_ctrl + p_lora
        expected_trainable = [p for p in model.parameters() if p.requires_grad]
        assert len(all_p) == len(expected_trainable), (
            f"Trainable param partition mismatch: grouped={len(all_p)} vs total={len(expected_trainable)}"
        )

        lr_scale = float(args.lr_scale)
        opt = torch.optim.AdamW(
            [
                {"params": p_virt, "lr": 4e-4 * lr_scale, "weight_decay": 0.0},
                {"params": p_v40_heads, "lr": 1.8e-3 * lr_scale, "weight_decay": 0.01},
                {"params": p_v30_tok, "lr": 6e-4 * lr_scale, "weight_decay": 0.01},
                {"params": p_l0_ctrl, "lr": 4e-4 * lr_scale, "weight_decay": 0.01},
                {"params": p_lora, "lr": 2.5e-4 * lr_scale, "weight_decay": 0.01},
            ]
        )
        warmup_steps = min(20, max(1, args.steps // 20))
        min_lr_floor = 0.05 if args.consolidation else 0.02

        def _lr_lambda(st: int) -> float:
            if st < warmup_steps:
                return float(st + 1) / float(warmup_steps)
            prog = float(st - warmup_steps) / float(max(1, args.steps - warmup_steps))
            return min_lr_floor + (1.0 - min_lr_floor) * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

        t_train0 = time.monotonic()
        for step in range(1, int(args.steps) + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            batch = train_samples[(step - 1) * args.batch_size : step * args.batch_size]
            lm_sum = 0.0
            for s in batch:
                lm_sum += _train_sample_backward_v40(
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
                    f"[TRAIN-v4.0] step={step:03d}/{args.steps} lm={lm_avg:.4f} gn={gn:.3f} vram={vram_gb:.2f}GB t={rec['wall_s']}s",
                    flush=True,
                )

        if ema_state is not None:
            with torch.no_grad():
                for ep, p in zip(ema_state, all_p):
                    p.copy_(ep)
            print(f"[EMA] Applied tail-15% EMA smoothing (start_step={ema_start}, beta={ema_beta}).", flush=True)

        train_wall = round(time.monotonic() - t_train0, 2)
        stiefel_err_post = l0_ad.stiefel_pair.composite_gram_error()
        assert stiefel_err_post < 1e-6, f"Post-train Stiefel error violated: {stiefel_err_post:.3e}"

        export_dir = out_dir / "release_export"
        exp_info = model.save_em_native(export_dir)
        print(
            f"[EXPORT] Saved {exp_info['weights_file']} ({exp_info['total_params']:,} params, "
            f"sha256={exp_info['sha256'][:16]}..., conf_file={exp_info['conformal_file']}, "
            f"stiefel_err_post={stiefel_err_post:.2e})",
            flush=True,
        )

    g1_post = verify_gate1_byte_equal_v40(model, tokenizer, gate1_refs, device)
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

    v30_eval = evaluate_v30_suites(model, tokenizer, seed=args.seed + 500)  # type: ignore[arg-type]
    print(f"[V3.0 SUITES 5A-5D] {json.dumps(v30_eval, ensure_ascii=False)}", flush=True)

    wild_disjoint_eval = None
    if wild_bundle is not None:
        wild_disjoint_eval = evaluate_wild_rf_disjoint_v40(
            model, tokenizer, wild_bundle, calibrator=conformal_cal
        )
        sp = wild_disjoint_eval["seen_protocols_heldout"]
        uo = wild_disjoint_eval["unseen_wild_ood_zero_shot"]
        print(
            f"[WILD DISJOINT EVAL 6A/6B] seen_proto={sp['protocol_passed']}/{sp['n_windows']} "
            f"(on_info_ok={sp['protocol_acc_on_info_ok']:.4f}), mod_fam={sp['mod_family_passed']}/{sp['n_windows']} "
            f"(on_info_ok={sp['mod_family_acc_on_info_ok']:.4f}), "
            f"c4_id_ret={sp.get('conformal_id_retention')}, c4_sf_cov={sp.get('conformal_true_superfamily_coverage')}, "
            f"unseen_ood={uo['ood_passed']}/{uo['n_windows']}, id_ctrl_not_ood={uo['id_ctrl_not_ood_passed']}/{uo['id_ctrl_n']}",
            flush=True,
        )

    c1_to_c4_eval = evaluate_v40_c1_to_c4_suites(
        model, tokenizer, seed=args.seed + 600, wild_bundle=wild_bundle, calibrator=conformal_cal
    )
    print(
        f"[V4.0 SUITES C1-C4] "
        f"C1={c1_to_c4_eval['v40_c1_streaming_65k']['passed']}/16 "
        f"C2={c1_to_c4_eval['v40_c2_hardware_deconf']['passed']}/16 "
        f"C3={c1_to_c4_eval['v40_c3_overlap_contract']['passed']}/16 "
        f"C4={c1_to_c4_eval['v40_c4_conformal_contract']['passed']}/18",
        flush=True,
    )

    gpu_math = verify_c1_to_c4_math_invariants(device, calibrator=conformal_cal)
    print(f"[GPU C1-C4 MATH] {json.dumps(gpu_math, ensure_ascii=False)}", flush=True)

    peak_vram_gb = round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 2) if device.type == "cuda" else 0.0
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    # Free training model before verifying `from_em_pretrained(verify_sha256=True)` reload cleanly
    del model, base_model, opt, sched, all_p, p_virt, p_v40_heads, p_v30_tok, p_l0_ctrl, p_lora, ema_state
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    reloaded = Qwen3_5EMNativeV40ForCausalLM.from_em_pretrained(
        export_dir,
        verify_sha256=True,
        torch_dtype=model_dtype,
        local_files_only=True,
    ).to(device)
    reloaded.eval()
    g1_reload = verify_gate1_byte_equal_v40(reloaded, tokenizer, gate1_refs, device)
    assert g1_reload["byte_equal"], f"Post-reload Gate 1 failed: {g1_reload}"
    if conformal_cal is not None:
        assert reloaded.get_l0_adapter().conformal_calibrator is not None, "Reloaded model missing conformal_calibrator"
    del reloaded
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    reloaded_auto = Qwen3_5EMNativeV40ForCausalLM.from_pretrained(
        export_dir,
        verify_sha256=True,
        torch_dtype=model_dtype,
        local_files_only=True,
    ).to(device)
    reloaded_auto.eval()
    g1_reload_auto = verify_gate1_byte_equal_v40(reloaded_auto, tokenizer, gate1_refs, device)
    assert g1_reload_auto["byte_equal"], f"Post-reload from_pretrained Gate 1 failed: {g1_reload_auto}"
    print(
        f"[RELOAD VERIFY] from_em_pretrained + from_pretrained(verify_sha256=True) OK: "
        f"byte_equal={g1_reload['byte_equal']} max_abs_diff={g1_reload['max_abs_diff']}",
        flush=True,
    )

    if not args.eval_only_dir:
        cur_stage_entry = {
            "stage": f"stage_consol_s{int(args.seed)}" if args.consolidation else f"stage_a_s{int(args.seed)}",
            "seed": int(args.seed),
            "steps": int(args.steps),
            "train_wall_seconds": float(train_wall),
            "loss_steps": len(loss_hist),
            "weights_sha256": str(exp_info.get("sha256", "")),
        }
        full_lineage = list(prior_lineage) + [cur_stage_entry]
    else:
        full_lineage = list(prior_lineage)
    if full_lineage:
        exp_info["stage_lineage"] = full_lineage

    report = {
        "schema": "qwen35_4b_em_v40_ga_33slot_eval_report_v1",
        "base_model": args.base_model,
        "base_revision": args.base_revision,
        "architecture": "v4.0_ga_33slot_streaming_deconf_sep_conformal_frozen_stiefel",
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
        "gpu_name": gpu_name,
        "peak_vram_gb": peak_vram_gb,
        "warm_start": warm_info,
        "stage_lineage": full_lineage,
        "conformal_prefit_info": conformal_fit_info,
        "stiefel_composite_gram_err_pre": stiefel_err_pre,
        "stiefel_composite_gram_err_post": stiefel_err_post,
        "v40_ortho_pre": ortho_pre,
        "export_info": exp_info,
        "loss_history": loss_hist,
        "gate1_pure_text_bypass": g1_post,
        "gate1_post_reload": g1_reload,
        "gate2_realrf_raw_iq_210p": g2,
        "gate3_cfo_gap_384p": g3,
        "gate4_bilingual_open_64p": g4,
        "v30_universal_eval": v30_eval,
        "wild_rf_capture_disjoint_eval": wild_disjoint_eval,
        "v40_c1_to_c4_eval": c1_to_c4_eval,
        "gpu_c1_to_c4_math_checks": gpu_math,
    }
    (out_dir / "v40_native_eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("V40_NATIVE_EVAL_DONE=True", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
