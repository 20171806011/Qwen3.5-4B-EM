"""Qwen3.5-4B-EM v3.0-alpha Unified Native Continuous-IQ Kernel (28-Slot Key-Anchored Architecture).

Fuses:
  1. Unmodified `v2.2` L0 20-slot Hermitian-Resonant + Vernier + 4-Slot Gram + 12-Directed-Edge +
     Frozen Composite Complex Stiefel (`~4.00e-7`) pipeline on the `8192`-sample slice.
  2. Frozen Cut 1 `UniversalEMInvariantExtractor` on the **full input IQ tensor** (up to `16384` samples)
     yielding 4 global families (`HW_TF`, `CAF`, `CUM`, `INST`) + `K_max=4` multi-ROI slots (`ROI_0..ROI_3`).
  3. `TypedUniversalSlotTokenizer.forward_v30_full` with bounded compression (protecting `roi_feats[..., 0]`),
     calibrated frozen `(field_mu, field_sigma)`, strict cross-family isolation, and independent dual gating
     (`v22_valid_gate` vs `valid_gate_universal` + `roi_valid_mask`) -> `[B, 28, D]` FP32.
  4. Bit-exact pure-text bypass (`self.native_gdn(...)` verbatim with zero arithmetic changes).
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
from typing import Any, Iterator, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .native_kernel import (
    Differentiable4SlotHermitianGramOp,
    DifferentiableCrossGapVernierOp,
    locate_qwen35_layers,
    resolve_hf_gdn_chunk_fn,
    rotate_half_split,
)
from .native_kernel_v21 import GeneralizedHWComplexLiftOp, NestedComplexStiefelPair
from .native_kernel_v22 import expand_6_undirected_to_12_directed_edge_feats
from .universal_em_invariants import (
    CAF_FEATURE_NAMES,
    CUM_FEATURE_NAMES,
    HW_TF_FEATURE_NAMES,
    INST_FEATURE_NAMES,
    UniversalEMInvariantExtractor,
)
from .universal_slot_bank import (
    KNOWN8_PROTOCOLS,
    Known8MahalanobisReference,
    TypedUniversalSlotTokenizer,
    V30_NUM_SLOTS,
    V30_SLOT_NAMES,
    build_v30_u_gate_feats,
)


# ---------------------------------------------------------------------------
# 1. Context-Var Session Bus (28 Key-Anchored Slot Positions)
# ---------------------------------------------------------------------------

@dataclass
class NativeEMV30Session:
    em_active: bool = False
    raw_iq: torch.Tensor | None = None                   # [B, N] complex64 (8192..16384)
    precomputed_slot_tokens: torch.Tensor | None = None  # [B, 28, D] cached across decode steps
    slot_span_mask: torch.Tensor | None = None           # [B, L] bool (28 True positions per sample)
    latched_mask: torch.Tensor | None = None             # [B, L] bool (from first slot/key onward)
    training_mode: bool = False


_V30_SESSION_VAR: ContextVar[NativeEMV30Session | None] = ContextVar("qwen35_em_v30_session", default=None)


def get_v30_session() -> NativeEMV30Session | None:
    return _V30_SESSION_VAR.get()


@contextmanager
def v30_em_session_context(session: NativeEMV30Session | None) -> Iterator[None]:
    tok = _V30_SESSION_VAR.set(session)
    try:
        yield
    finally:
        _V30_SESSION_VAR.reset(tok)


# ---------------------------------------------------------------------------
# 2. Unified L0 v3.0-alpha Adapter (28-Slot Key-Anchored Side-Path)
# ---------------------------------------------------------------------------

class UnifiedL0V30SlotAdapter(nn.Module):
    """Wraps `layers[0].linear_attn` on `Qwen/Qwen3.5-4B` (`v3.0` 29-Slot Key-Anchored Universal Kernel)."""

    def __init__(
        self,
        native_gdn: nn.Module,
        *,
        stiefel_mode: Literal["frozen", "cayley"] = "frozen",
        v22_page_samples: int = 8192,
        k_max_roi: int = 4,
        semantic_role_anchors: dict[str, torch.Tensor] | None = None,
        fit_reference_buffers: bool = True,
        seed: int = 24201,
    ) -> None:
        super().__init__()
        self.native_gdn = native_gdn
        for p in self.native_gdn.parameters():
            p.requires_grad_(False)

        self.layer_idx = int(native_gdn.layer_idx)
        self.hidden_size = int(native_gdn.hidden_size)
        self.num_k_heads = int(native_gdn.num_k_heads)
        self.num_v_heads = int(native_gdn.num_v_heads)
        self.head_k_dim = int(native_gdn.head_k_dim)
        self.head_v_dim = int(native_gdn.head_v_dim)
        self.complex_v_dim = self.head_v_dim // 2
        self.complex_in_dim = self.hidden_size // 2
        self.v22_page_samples = int(v22_page_samples)
        self.k_max_roi = int(k_max_roi)
        self._hf_helpers = resolve_hf_gdn_chunk_fn(native_gdn)

        dev = native_gdn.in_proj_a.weight.device

        # Unmodified v2.2 Stiefel + Resonant GDN + Vernier + 4-Slot Gram
        self.stiefel_pair = NestedComplexStiefelPair(
            d_complex=self.complex_in_dim,
            q_complex=self.complex_v_dim,
            r_complex=32,
            mode=stiefel_mode,
            seed=seed,
        ).to(dev)

        self.env_dim = self.complex_v_dim + 2
        self.env_to_g = nn.Linear(self.env_dim, self.num_v_heads, bias=True, dtype=torch.float32, device=dev)
        self.env_to_beta = nn.Linear(self.env_dim, self.num_v_heads, bias=True, dtype=torch.float32, device=dev)
        self.env_to_qk = nn.Linear(
            self.env_dim, 2 * self.num_k_heads * self.head_k_dim, bias=False, dtype=torch.float32, device=dev
        )
        nn.init.zeros_(self.env_to_g.weight)
        nn.init.zeros_(self.env_to_beta.weight)
        nn.init.zeros_(self.env_to_qk.weight)
        with torch.no_grad():
            self.env_to_g.bias.fill_(-2.8)
            self.env_to_beta.bias.fill_(-2.0)

        grid_nu = torch.linspace(-0.46, 0.46, self.num_v_heads, dtype=torch.float32, device=dev)
        self.omega_raw = nn.Parameter(torch.atanh((grid_nu / 0.49).clamp(-0.99, 0.99)))

        self.vernier_op = DifferentiableCrossGapVernierOp(n_coarse_bins=256)
        self.gram4_op = Differentiable4SlotHermitianGramOp()
        self.hw_lift_op = GeneralizedHWComplexLiftOp(win_len=32, n_windows=2, n_freqs=32).to(dev)

        # Frozen Cut 1 Universal EM Invariant Extractor (runs on full IQ up to 16384 samples)
        self.universal_extractor = UniversalEMInvariantExtractor().to(dev)
        self.universal_extractor.eval()
        for p in self.universal_extractor.parameters():
            p.requires_grad_(False)

        # Frozen zero-leakage 8-protocol conjugation-symmetric Shrinkage Mahalanobis L0 OOD reference
        self.ood_manifold_ref = Known8MahalanobisReference(
            auto_fit=bool(fit_reference_buffers), seed=26399
        ).to(dev)
        self.ood_manifold_ref.eval()

        # 29-Slot Tokenizer with bounded compression, U_GATE, & calibrated frozen (field_mu, field_sigma)
        self.slot_tokenizer = TypedUniversalSlotTokenizer(
            hidden_size=self.hidden_size,
            num_v_heads=self.num_v_heads,
            k_max_roi=self.k_max_roi,
            semantic_role_anchors=semantic_role_anchors,
            compress_universal=True,
            auto_calibrate_stats=bool(fit_reference_buffers),
            seed=seed + 2000,
        ).to(dev)

        self._last_slot_tokens: torch.Tensor | None = None
        self._last_telemetry: list[dict[str, Any]] | None = None

    def current_omega_rad_per_patch(self) -> torch.Tensor:
        return (2.0 * math.pi * 0.49) * torch.tanh(self.omega_raw)

    def _slice_or_pad_v22(self, raw_iq: torch.Tensor) -> torch.Tensor:
        n_samp = int(raw_iq.shape[1])
        target = self.v22_page_samples
        if n_samp == target:
            return raw_iq
        if n_samp > target:
            return raw_iq[:, :target]
        return F.pad(raw_iq, (0, target - n_samp))

    def extract_28_slots_from_raw_iq(self, raw_iq: torch.Tensor) -> dict[str, Any]:
        """Run exact FP32/complex64 L0 operators on `raw_iq [B, N]` -> `[B, 28, D]` + dual telemetry."""
        dev = self.env_to_g.weight.device
        with torch.autocast(device_type=dev.type, enabled=False):
            iq_full = raw_iq.to(device=dev)
            if iq_full.ndim == 1:
                iq_full = iq_full.unsqueeze(0)
            iq_v22 = self._slice_or_pad_v22(iq_full)

            # --- 1. Exact unmodified v2.2 L0 pipeline on 8192-sample slice ---
            cr, ci, raw_rms = self.stiefel_pair.encode_and_project(iq_v22)
            bsz, n_p, _ = cr.shape
            span_iq = torch.ones((bsz, n_p), dtype=torch.bool, device=dev)
            m_f = span_iq.to(torch.float32)

            pow_c = cr.pow(2) + ci.pow(2)
            span_e = (pow_c.mean(dim=-1) * m_f).sum(dim=1)
            is_null = (raw_rms <= 1e-9) | (span_e <= 1e-14)

            mag_c = torch.sqrt(pow_c + 1e-8)
            mean_pow = pow_c.mean(dim=-1, keepdim=True)
            log_pow = torch.log(mean_pow + 1e-6)
            seq_mean_pow = mean_pow.mean(dim=1, keepdim=True)
            rel_pow = mean_pow / (seq_mean_pow + 1e-6)
            env = torch.cat((mag_c, log_pow, rel_pow), dim=-1)

            g = -F.softplus(self.env_to_g(env))
            beta = torch.sigmoid(self.env_to_beta(env))
            qk_delta = self.env_to_qk(env).reshape(bsz, n_p, 2, self.num_k_heads, self.head_k_dim)
            anchor = torch.zeros((1, 1, self.num_k_heads, self.head_k_dim), dtype=torch.float32, device=dev)
            anchor[..., 0] = 1.0
            q = anchor + 0.1 * torch.tanh(qk_delta[:, :, 0])
            k = anchor + 0.1 * torch.tanh(qk_delta[:, :, 1])

            v_single = torch.cat((cr, ci), dim=-1)
            v = v_single.unsqueeze(2).expand(bsz, n_p, self.num_v_heads, self.head_v_dim).contiguous()

            omega = self.current_omega_rad_per_patch()
            step_idx = torch.arange(1, n_p + 1, dtype=torch.float32, device=dev).view(1, n_p, 1)
            theta_seq = (step_idx * omega.view(1, 1, self.num_v_heads)).unsqueeze(-1)

            v_gauge = rotate_half_split(v, -theta_seq)
            chunk_kw: dict[str, Any] = {"g": g, "beta": beta, "initial_state": None, "output_final_state": False}
            if self._hf_helpers["chunk_accepts_qk_norm"]:
                chunk_kw["use_qk_l2norm_in_kernel"] = True
            y_gauge, _ = self._hf_helpers["chunk_fn"](q, k, v_gauge, **chunk_kw)
            y_phys = rotate_half_split(y_gauge.to(torch.float32), theta_seq)

            y_prev = F.pad(y_phys[:, :-1], (0, 0, 0, 0, 1, 0))
            y_pred = rotate_half_split(y_prev, omega.view(1, 1, self.num_v_heads, 1))

            yp_r = y_pred[..., : self.complex_v_dim]
            yp_i = y_pred[..., self.complex_v_dim :]
            zr, zi = cr.unsqueeze(2), ci.unsqueeze(2)
            inv_sqrt_c = 1.0 / math.sqrt(float(self.complex_v_dim))
            s_re = (zr * yp_r + zi * yp_i).sum(dim=-1) * inv_sqrt_c
            s_im = (zr * yp_i - zi * yp_r).sum(dim=-1) * inv_sqrt_c
            s_mag = torch.sqrt(s_re.pow(2) + s_im.pow(2) + 1e-8)

            s_re_c = torch.sign(s_re) * torch.log1p(s_re.abs())
            s_im_c = torch.sign(s_im) * torch.log1p(s_im.abs())
            s_mag_c = torch.log1p(s_mag)

            res_cfo = torch.cat(
                (s_re_c.mean(dim=1), s_re_c.amax(dim=1), s_im_c.mean(dim=1), s_mag_c.mean(dim=1)),
                dim=-1,
            )

            v_out = self.vernier_op(cr, ci, span_iq, is_null)
            g4_out = self.gram4_op(cr, ci, span_iq, is_null)
            g4_vec = g4_out["gram4_summary"]

            g0_6 = g4_vec[:, 0:18].reshape(bsz, 6, 3)
            g1_6 = g4_vec[:, 18:36].reshape(bsz, 6, 3)
            gf_6 = g4_vec[:, 36:66].reshape(bsz, 6, 5)
            jd_6 = g4_vec[:, 66:72].reshape(bsz, 6, 1)
            edge6 = torch.cat((g0_6, g1_6, gf_6, jd_6), dim=-1)
            edge12 = expand_6_undirected_to_12_directed_edge_feats(edge6)

            slot_feats = g4_vec[:, 72:84].reshape(bsz, 4, 3)
            wilson_raw = g4_vec[:, 84:92].reshape(bsz, 4, 2)
            has_4 = g4_vec[:, 93:94].unsqueeze(-1).expand(bsz, 4, 1)
            wilson_feats = torch.cat((wilson_raw, has_4), dim=-1).reshape(bsz, 12)

            n_det_norm = g4_vec[:, 92]
            has_4_1d = g4_vec[:, 93]
            max_coh = g4_vec[:, 94]
            coh_flag = g4_vec[:, 96]
            is_null_f = is_null.to(torch.float32)

            nu = v_out["nu_hat"]
            psnr = v_out["peak_snr"]
            cq = v_out["center_quiet"]
            gap_re = v_out["gap_re"]
            gap_im = v_out["gap_im"]

            cfo_vernier = torch.stack(
                (
                    nu,
                    torch.cos(2.0 * math.pi * nu),
                    torch.sin(2.0 * math.pi * nu),
                    (psnr / 25.0).clamp(0.0, 4.0),
                    torch.tanh(12.0 * nu),
                    torch.tanh(12.0 * (nu.abs() - 0.25)),
                    torch.tanh(10.0 * (psnr - 6.0)),
                ),
                dim=-1,
            )
            cfo_feats = torch.cat((res_cfo, cfo_vernier), dim=-1)

            has_gap_f = torch.sigmoid(20.0 * (cq - 0.45)) * (1.0 - has_4_1d) * (1.0 - is_null_f)
            gap_feats = torch.stack((cq, has_gap_f, gap_re, gap_im), dim=-1)

            cfo_valid = torch.sigmoid(2.0 * (psnr - 5.5))
            v22_valid_gate = (1.0 - is_null_f) * (has_4_1d * coh_flag + (1.0 - has_4_1d) * cfo_valid)

            gate_feats = torch.stack(
                (is_null_f, n_det_norm, has_4_1d, max_coh, v22_valid_gate, (psnr / 25.0).clamp(0.0, 4.0)),
                dim=-1,
            )

            # --- 2. Frozen Cut 1 Universal EM Extractor on FULL input IQ (up to 16384 samples) ---
            with torch.no_grad():
                univ_out = self.universal_extractor.extract(iq_full, k_max_roi=self.k_max_roi)

            hw_tf_feats = univ_out["hw_tf_feats"].to(device=dev, dtype=torch.float32)
            caf_feats = univ_out["caf_feats"].to(device=dev, dtype=torch.float32)
            cum_feats = univ_out["cum_feats"].to(device=dev, dtype=torch.float32)
            inst_feats = univ_out["inst_feats"].to(device=dev, dtype=torch.float32)
            roi_feats = univ_out["roi_feats"].to(device=dev, dtype=torch.float32)
            roi_valid_mask = univ_out["roi_valid_mask"].to(device=dev, dtype=torch.float32)
            valid_gate_universal = univ_out["valid_gate"].to(device=dev, dtype=torch.float32)

            # Frozen zero-leakage Shrinkage Mahalanobis L0 OOD manifold scoring + 24-d U_GATE summary
            with torch.no_grad():
                ood_scores = self.ood_manifold_ref.score(
                    hw_tf_feats=hw_tf_feats,
                    caf_feats=caf_feats,
                    cum_feats=cum_feats,
                    inst_feats=inst_feats,
                )
                univ_telem = univ_out["telemetry"]
                is_null_u = torch.tensor(
                    [1.0 if bool(ut["is_null"]) else 0.0 for ut in univ_telem], dtype=torch.float32, device=dev
                )
                cfar_snr_t = torch.tensor(
                    [float(ut["cfar_peak_snr_db"]) for ut in univ_telem], dtype=torch.float32, device=dev
                )
                cfar_occ_t = torch.tensor(
                    [float(ut["cfar_occ_frac"]) for ut in univ_telem], dtype=torch.float32, device=dev
                )
                u_gate_feats = build_v30_u_gate_feats(
                    is_null_u=is_null_u,
                    valid_gate_universal=valid_gate_universal,
                    roi_valid_mask=roi_valid_mask,
                    roi_feats=roi_feats,
                    cfar_peak_snr_db=cfar_snr_t,
                    cfar_occ_frac=cfar_occ_t,
                    hw_tf_feats=hw_tf_feats,
                    ood_scores=ood_scores,
                )

            # --- 3. Encode full 29-slot bank with U_GATE, bounded compression & independent dual gating ---
            slot_tokens = self.slot_tokenizer.forward_v30_full(
                v22_slot_tokens_or_feats={
                    "gate_feats": gate_feats,
                    "cfo_feats": cfo_feats,
                    "gap_feats": gap_feats,
                    "slot_feats": slot_feats,
                    "edge12_feats": edge12,
                    "wilson_feats": wilson_feats,
                },
                hw_tf_feats=hw_tf_feats,
                caf_feats=caf_feats,
                cum_feats=cum_feats,
                inst_feats=inst_feats,
                roi_feats=roi_feats,
                v22_valid_gate=v22_valid_gate,
                valid_gate_universal=valid_gate_universal,
                u_gate_feats=u_gate_feats,
                roi_valid_mask=roi_valid_mask,
            )  # [B, 29, D]

            # --- 4. Strictly separated dual telemetry ---
            telem_out: list[dict[str, Any]] = []
            for b in range(bsz):
                st_b = g4_out["slot_telemetry"][b]
                ut_b = univ_telem[b]
                nu_b = float(nu[b].detach().item())
                gap_re_b = float(gap_re[b].detach().item())
                cq_b = float(cq[b].detach().item())
                psnr_b = float(psnr[b].detach().item())
                null_b = bool(is_null[b].item()) or bool(st_b["is_null"])
                n_det_b = int(st_b["num_detected_slots"])
                max_coh_b = float(st_b["max_slot_pair_coh"])

                if null_b:
                    info_gate = "ABSTAIN_NULL"
                    hard_cert = True
                elif n_det_b == 4 and max_coh_b <= 0.22:
                    info_gate = "ABSTAIN_UNCORRELATED_SLOTS"
                    hard_cert = True
                elif n_det_b == 4 and max_coh_b >= 0.24:
                    info_gate = "INFO_OK"
                    hard_cert = False
                elif psnr_b >= 6.0:
                    info_gate = "INFO_OK"
                    hard_cert = False
                else:
                    info_gate = "ABSTAIN_LOW_COHERENCE_NOISE"
                    hard_cert = True

                cfo_sign = "POS" if nu_b >= 0.0 else "NEG"
                cfo_quad = (
                    "NEG_HIGH" if nu_b < -0.25 else ("NEG_LOW" if nu_b < 0.0 else ("POS_LOW" if nu_b < 0.25 else "POS_HIGH"))
                )
                has_gap_b = (cq_b >= 0.45) and (n_det_b != 4) and (not null_b)
                gap_verdict = ("CONT" if gap_re_b >= 0.0 else "FLIP") if has_gap_b else "NONE"

                hw_dict = {n: round(float(hw_tf_feats[b, i].item()), 5) for i, n in enumerate(HW_TF_FEATURE_NAMES)}
                caf_dict = {n: round(float(caf_feats[b, i].item()), 5) for i, n in enumerate(CAF_FEATURE_NAMES)}
                cum_dict = {n: round(float(cum_feats[b, i].item()), 5) for i, n in enumerate(CUM_FEATURE_NAMES)}
                inst_dict = {n: round(float(inst_feats[b, i].item()), 5) for i, n in enumerate(INST_FEATURE_NAMES)}

                telem_out.append({
                    # Exact v2.2 telemetry (NEVER overwritten by universal!)
                    "info_gate": info_gate,
                    "hard_abstain_certificate": hard_cert,
                    "abstain_recommended": info_gate != "INFO_OK",
                    "valid_gate_prob": round(float(v22_valid_gate[b].detach().item()), 4),
                    "cfo_sign": cfo_sign,
                    "cfo_quad_band": cfo_quad,
                    "cfo_cycles_per_patch": round(nu_b, 5),
                    "coherent_peak_snr": round(psnr_b, 2),
                    "has_silent_gap": has_gap_b,
                    "gap_verdict": gap_verdict,
                    "gap_coh_re": round(gap_re_b, 4),
                    **st_b,
                    # Strictly separated Cut 1 universal telemetry
                    "info_gate_universal": str(ut_b["info_gate"]),
                    "hard_abstain_universal": bool(ut_b["hard_abstain"]),
                    "valid_gate_universal": round(float(valid_gate_universal[b].detach().item()), 5),
                    "is_null_universal": bool(ut_b["is_null"]),
                    "num_rois": int(ut_b["num_rois"]),
                    "any_overlap_unresolved": bool(ut_b["any_overlap_unresolved"]),
                    "cfar_peak_snr_db": float(ut_b["cfar_peak_snr_db"]),
                    "cfar_occ_frac": float(ut_b["cfar_occ_frac"]),
                    "ood_maxfam_dist": round(float(ood_scores["ood_maxfam"][b].item()), 4),
                    "ood_excess": round(float(ood_scores["ood_excess"][b].item()), 4),
                    "ood_nearest_known8": str(KNOWN8_PROTOCOLS[int(ood_scores["nearest_idx"][b].item())]),
                    "roi_boxes": ut_b["roi_boxes"],
                    "hw_tf": hw_dict,
                    "caf": caf_dict,
                    "cum": cum_dict,
                    "inst": inst_dict,
                })

            return {
                "slot_tokens": slot_tokens,  # [B, 29, D] FP32
                "telemetry": telem_out,
                "v22_valid_gate": v22_valid_gate,
                "valid_gate_universal": valid_gate_universal,
                "u_gate_feats": u_gate_feats,
                "roi_valid_mask": roi_valid_mask,
                "hw_tf_feats": hw_tf_feats,
                "caf_feats": caf_feats,
                "cum_feats": cum_feats,
                "inst_feats": inst_feats,
                "roi_feats": roi_feats,
            }

    extract_29_slots_from_raw_iq = extract_28_slots_from_raw_iq

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        session = get_v30_session()
        if session is None or (not session.em_active) or (session.raw_iq is None and session.precomputed_slot_tokens is None):
            self._last_slot_tokens = None
            self._last_telemetry = None
            return self.native_gdn(hidden_states, *args, **kwargs)

        y_native = self.native_gdn(hidden_states, *args, **kwargs)
        if session.precomputed_slot_tokens is not None:
            slot_tokens = session.precomputed_slot_tokens.to(device=y_native.device, dtype=y_native.dtype)
            self._last_slot_tokens = session.precomputed_slot_tokens
        else:
            assert session.raw_iq is not None
            res = self.extract_28_slots_from_raw_iq(session.raw_iq)
            slot_tokens = res["slot_tokens"].to(device=y_native.device, dtype=y_native.dtype)
            self._last_slot_tokens = res["slot_tokens"]
            self._last_telemetry = res["telemetry"]

        slot_mask = session.slot_span_mask
        if slot_mask is None:
            return y_native
        slot_mask = slot_mask.to(device=y_native.device, dtype=torch.bool)
        bsz = int(y_native.shape[0])
        out = y_native.clone()
        for b in range(bsz):
            pos = torch.nonzero(slot_mask[b], as_tuple=False).squeeze(-1)
            if pos.numel() == V30_NUM_SLOTS:
                out[b, pos, :] = slot_tokens[b]
        return out


def inject_v30_native_slot_kernel(
    base_model: nn.Module,
    *,
    stiefel_mode: Literal["frozen", "cayley"] = "frozen",
    v22_page_samples: int = 8192,
    k_max_roi: int = 4,
    semantic_role_anchors: dict[str, torch.Tensor] | None = None,
    fit_reference_buffers: bool = True,
    seed: int = 24201,
) -> dict[str, Any]:
    """Attach `v3.0` In-Place 29-Slot Key-Anchored Native Kernel onto Qwen3.5 Layer 0."""
    prefix, layers = locate_qwen35_layers(base_model)
    l0 = layers[0]
    if not hasattr(l0, "linear_attn"):
        raise ValueError(f"{prefix}.0 must be a linear_attn GatedDeltaNet layer")

    l0_adapter = UnifiedL0V30SlotAdapter(
        l0.linear_attn,
        stiefel_mode=stiefel_mode,
        v22_page_samples=v22_page_samples,
        k_max_roi=k_max_roi,
        semantic_role_anchors=semantic_role_anchors,
        fit_reference_buffers=fit_reference_buffers,
        seed=seed,
    )
    l0.linear_attn = l0_adapter

    l0_params = sum(int(p.numel()) for p in l0_adapter.parameters() if p.requires_grad)
    return {
        "l0_layer": f"{prefix}.0",
        "num_slots": V30_NUM_SLOTS,
        "k_max_roi": int(k_max_roi),
        "stiefel_mode": stiefel_mode,
        "l0_trainable_params": l0_params,
        "l0_adapter": l0_adapter,
        "slot_names": V30_SLOT_NAMES,
    }


__all__ = [
    "NativeEMV30Session",
    "UnifiedL0V30SlotAdapter",
    "V30_NUM_SLOTS",
    "V30_SLOT_NAMES",
    "get_v30_session",
    "inject_v30_native_slot_kernel",
    "v30_em_session_context",
]
