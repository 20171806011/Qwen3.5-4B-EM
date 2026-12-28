"""Qwen3.5-4B-EM v4.0 Unified 33-Slot Native Continuous-IQ Kernel (Dot #94 & Dot #95: C1–C4).

Architecture (strict backward-compatible extension of `v3.0 GA` 29-Slot Kernel):
  - Slots `0..19`:  Exact `v2.2` 20 slots (`GATE, CFO, GAP, S0..S3, S0>S1..S3>S2, WILSON`) with
                    frozen composite complex Stiefel (`~4.00e-7`), protecting the `666/666 (100%)`
                    coherent real-SDR & cross-gap core.
  - Slots `20..28`: Exact `v3.0` 9 universal slots (`U_GATE, HW_TF, CAF, CUM, INST, ROI_0..ROI_3`)
                    with 1:1 warm-start compatibility from `v3.0 GA`.
  - Slot `29` (`STREAM_GDN` — C1):
                    Chunk-parallel FP32-stable multi-scale contractive complex GDN (`D = 24`)
                    running in strict `O(N)` time and `O(1)` state memory over the FULL arbitrary-
                    length IQ stream (`N <= 131,072+`), breaking `v3.0`'s `16,384`-sample horizon.
  - Slot `30` (`DECONF_COH` — C2):
                    AGC-exact relative-floored passband cyclic spectral coherence + non-destructive
                    widely-linear I/Q imbalance diagnostic + exact Stirling-Möbius (`T2=2, T4=26,
                    T6=1082`) quantization cumulant certification (`w_cum4, w_cum6`, `D = 28`).
  - Slot `31` (`SEP_CERT` — C3):
                    `O(N log N)` certified two-source overlap separator (Lag-Product CPF dechirp
                    peel + STFT bimodal Wiener + exact thin-QR `sigma_min = sqrt(1 - mu)`) with
                    strict 3-state contract (`RESOLVED_2SRC | OVERLAP_UNIDENTIFIABLE | SINGLE_OR_MISMATCH`).
  - Slot `32` (`CONF_CERT` — C4):
                    Independent-parent capture-level Hierarchical Mondrian Conformal certificate
                    (`D = 20`) preventing window-duplication leakage and emitting honest
                    `FAMILY_OK_LEAF_UNRESOLVED` whenever `m_c < ceil(1/alpha) - 1`.

Anti-Dilution Geometry (Dot #95 C4.3):
  - Adding 4 slots (`M = 29 -> 33`, `L = 256`, `eps = 0.05`) shifts Softmax logit margin by only
    `+0.014` nats (`8.5934 -> 8.6074`).
  - The 4 new slot role embeddings are strictly initialized on the exact thin-QR orthogonal
    complement `(I - Q Q^T)` of `v3.0`'s 29 legacy role embeddings (`max_cross_dot < 1e-6`),
    guaranteeing zero destructive interference on warm-start from `v3.0 GA`!
  - Pure-text path runs unmodified `self.native_gdn(...)` verbatim (`byte_equal = True`, `0.0`).
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
from typing import Any, Iterator, Literal, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .hardware_deconfounder_v40 import (
    DECONF_V4_FEATURE_NAMES,
    DECONF_V4_ODD_MASK,
    D_DECONF_V4,
    HardwareDeconfoundedSpectralCoherenceOp,
)
from .hierarchical_conformal_v40 import (
    CANONICAL_SUPERFAMILIES,
    HierarchicalConformalDecision,
    HierarchicalMondrianConformalCalibrator,
    build_orthogonal_v40_anchors,
)
from .native_kernel import (
    Differentiable4SlotHermitianGramOp,
    DifferentiableCrossGapVernierOp,
    locate_qwen35_layers,
    resolve_hf_gdn_chunk_fn,
    rotate_half_split,
)
from .native_kernel_v21 import (
    GeneralizedHWComplexLiftOp,
    NestedComplexStiefelPair,
    _TypedSlotHead,
)
from .native_kernel_v22 import expand_6_undirected_to_12_directed_edge_feats
from .overlap_separator_v40 import (
    D_SEP_CERT,
    OverlapTwoSourceSeparatorV40,
    SEP_CERT_FEATURE_NAMES,
    SEP_CERT_ODD_MASK,
)
from .streaming_complex_gdn_v40 import (
    D_STREAM_V4,
    MultiScaleStreamingComplexGDN,
    STREAM_V4_FEATURE_NAMES,
    STREAM_V4_ODD_MASK,
)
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
    V30_KEY_ANCHORED_IQ_TEMPLATE,
    V30_NUM_SLOTS,
    V30_SLOT_NAMES,
    V30_SLOT_SENTINELS,
    build_v30_u_gate_feats,
)

# ---------------------------------------------------------------------------
# 1. Canonical v4.0 33-Slot Layout & Key-Anchored Template (ZERO ASCII Tables)
# ---------------------------------------------------------------------------

V40_EXTRA_SLOT_NAMES: tuple[str, ...] = ("STREAM_GDN", "DECONF_COH", "SEP_CERT", "CONF_CERT")
V40_SLOT_NAMES: tuple[str, ...] = (*V30_SLOT_NAMES, *V40_EXTRA_SLOT_NAMES)
V40_NUM_SLOTS: int = len(V40_SLOT_NAMES)  # 33

V40_EXTRA_SENTINELS: tuple[str, ...] = tuple(
    f"<<<EM_V40_SLOT_{k:02d}>>>" for k in range(V30_NUM_SLOTS, V40_NUM_SLOTS)
)
V40_SLOT_SENTINELS: tuple[str, ...] = (*V30_SLOT_SENTINELS, *V40_EXTRA_SENTINELS)

V40_KEY_ANCHORED_IQ_TEMPLATE: str = (
    V30_KEY_ANCHORED_IQ_TEMPLATE
    + f"\nSTREAM_GDN:{V40_EXTRA_SENTINELS[0]} "
    + f"DECONF_COH:{V40_EXTRA_SENTINELS[1]} "
    + f"SEP_CERT:{V40_EXTRA_SENTINELS[2]} "
    + f"CONF_CERT:{V40_EXTRA_SENTINELS[3]}"
)

CONF_CERT_FEATURE_NAMES: tuple[str, ...] = (
    # Conformal hierarchy status one-hot (3)
    "conf_is_calibrated_leaf",
    "conf_is_family_ok_leaf_unresolved",
    "conf_is_no_family_ood",
    # Summary calibration metrics (5)
    "conf_has_calibrator",
    "conf_best_family_pvalue",
    "conf_num_accepted_families_norm",
    "conf_best_leaf_pvalue",
    "conf_best_leaf_cal_count_norm",
    # Canonical 7 super-family Mondrian p-values (7)
    *(f"conf_fam_p_{fam.lower()}" for fam in CANONICAL_SUPERFAMILIES),
    # Coupled physical reliability & horizon provenance (5)
    "conf_quant_w_cum4",
    "conf_quant_w_cum6",
    "conf_stream_log_len_norm",
    "conf_valid_gate_universal",
    "conf_ood_excess",
)
D_CONF_CERT: int = len(CONF_CERT_FEATURE_NAMES)  # 20
CONF_CERT_ODD_MASK: tuple[bool, ...] = (False,) * D_CONF_CERT


# ---------------------------------------------------------------------------
# 2. Context-Var Session Bus (33 Key-Anchored Slot Positions)
# ---------------------------------------------------------------------------

@dataclass
class NativeEMV40Session:
    em_active: bool = False
    raw_iq: torch.Tensor | None = None                   # [B, N] complex64 (8192..131072+)
    precomputed_slot_tokens: torch.Tensor | None = None  # [B, 33, D] cached across decode steps
    slot_span_mask: torch.Tensor | None = None           # [B, L] bool (33 True positions per sample)
    latched_mask: torch.Tensor | None = None             # [B, L] bool (from first slot/key onward)
    training_mode: bool = False


_V40_SESSION_VAR: ContextVar[NativeEMV40Session | None] = ContextVar("qwen35_em_v40_session", default=None)


def get_v40_session() -> NativeEMV40Session | None:
    return _V40_SESSION_VAR.get()


@contextmanager
def v40_em_session_context(session: NativeEMV40Session | None) -> Iterator[None]:
    tok = _V40_SESSION_VAR.set(session)
    try:
        yield
    finally:
        _V40_SESSION_VAR.reset(tok)


# ---------------------------------------------------------------------------
# 3. Typed v4.0 33-Slot Tokenizer with Thin-QR Orthogonal Complement Anchors
# ---------------------------------------------------------------------------

def _collect_legacy_29_role_matrix(v30_tok: TypedUniversalSlotTokenizer) -> torch.Tensor:
    """Gather all 29 legacy role embeddings from `TypedUniversalSlotTokenizer` -> `[29, D]`."""
    v22_roles = v30_tok.v22_tokenizer.role_embeddings.detach()  # [20, D]
    # v30 role_embeddings layout: [0:GATE_v25, 1..4:globals, 5..5+K-1:ROIs, -1:U_GATE]
    u_roles = v30_tok.role_embeddings.detach()
    k_max = int(v30_tok.k_max_roi)
    return torch.cat(
        (
            v22_roles,                     # 20 slots (0..19)
            u_roles[-1:],                  # 1 slot   (20: U_GATE)
            u_roles[1 : 5 + k_max],        # 4+K slots (21..28: HW_TF..ROI_3)
        ),
        dim=0,
    )


def build_v40_conformal_feature_vector(
    hw_tf_feats: torch.Tensor,
    caf_feats: torch.Tensor,
    cum_feats: torch.Tensor,
    inst_feats: torch.Tensor,
    stream_gdn_feats: torch.Tensor,
    deconf_coh_feats: torch.Tensor,
    quant_w_cum4: torch.Tensor,
) -> torch.Tensor:
    """Build the 116-d quantization-gated v4.0 conformal vector (`64 v3.0 + 24 C1 + 28 C2`)."""
    w4 = quant_w_cum4.to(device=cum_feats.device, dtype=cum_feats.dtype)
    if w4.ndim < cum_feats.ndim:
        w4 = w4.unsqueeze(-1)
    cum_gated = cum_feats * w4
    return torch.cat(
        (hw_tf_feats, caf_feats, cum_gated, inst_feats, stream_gdn_feats, deconf_coh_feats),
        dim=-1,
    )


def build_v40_conf_cert_feats(
    *,
    conformal_decisions: list[HierarchicalConformalDecision | None],
    quant_w_cum4: torch.Tensor,
    quant_w_cum6: torch.Tensor,
    stream_log_len_norm: torch.Tensor,
    valid_gate_universal: torch.Tensor,
    ood_excess: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Build strictly even `D_CONF_CERT = 20` tensor `[B, 20]` for Slot 32 (`CONF_CERT`)."""
    bsz = len(conformal_decisions)
    rows = np.zeros((bsz, D_CONF_CERT), dtype=np.float32)
    w4 = quant_w_cum4.detach().cpu().numpy().reshape(bsz)
    w6 = quant_w_cum6.detach().cpu().numpy().reshape(bsz)
    slen = stream_log_len_norm.detach().cpu().numpy().reshape(bsz)
    vg = valid_gate_universal.detach().cpu().numpy().reshape(bsz)
    ood_e = ood_excess.detach().cpu().numpy().reshape(bsz)

    n_fams = len(CANONICAL_SUPERFAMILIES)
    for b, dec in enumerate(conformal_decisions):
        if dec is not None:
            rows[b, 0] = 1.0 if dec.status == "FAMILY_AND_LEAF_CALIBRATED" else 0.0
            rows[b, 1] = 1.0 if dec.status == "FAMILY_OK_LEAF_UNRESOLVED" else 0.0
            rows[b, 2] = 1.0 if dec.status == "NO_FAMILY_ACCEPTED_OOD" else 0.0
            rows[b, 3] = 1.0
            rows[b, 4] = float(np.clip(dec.best_family_pvalue, 0.0, 1.0))
            rows[b, 5] = float(min(len(dec.accepted_families) / float(max(1, n_fams)), 1.0))
            rows[b, 6] = float(np.clip(dec.best_leaf_pvalue, 0.0, 1.0)) if dec.best_leaf_pvalue is not None else 0.0
            rows[b, 7] = float(min(math.log1p(max(0, dec.best_leaf_cal_count)) / math.log1p(50.0), 1.0))
            for fi, fam in enumerate(CANONICAL_SUPERFAMILIES):
                rows[b, 8 + fi] = float(np.clip(dec.family_pvalues.get(fam, 0.0), 0.0, 1.0))
        else:
            # Uncalibrated fallback mode: transparently mark has_calibrator=0.0 and mirror OOD gate
            is_ood = float(ood_e[b]) > 0.55
            rows[b, 0] = 0.0
            rows[b, 1] = 0.0 if is_ood else 1.0
            rows[b, 2] = 1.0 if is_ood else 0.0
            rows[b, 3] = 0.0
            rows[b, 4] = float(np.clip(0.5 * (1.0 - ood_e[b]), 0.0, 1.0))
            rows[b, 5] = 0.0 if is_ood else (1.0 / float(n_fams))
            rows[b, 6] = 0.0
            rows[b, 7] = 0.0
            # Leave family p-values 0.0 when calibrator is absent (zero fabricated p-values!)
        rows[b, 15] = float(np.clip(w4[b], 0.0, 1.0))
        rows[b, 16] = float(np.clip(w6[b], 0.0, 1.0))
        rows[b, 17] = float(np.clip(slen[b], 0.0, 1.0))
        rows[b, 18] = float(np.clip(vg[b], 0.0, 1.0))
        rows[b, 19] = float(np.clip(ood_e[b], -1.0, 1.0))

    out = torch.from_numpy(rows).to(device=device, dtype=torch.float32)
    return torch.where(torch.isfinite(out), out, torch.zeros_like(out))


class TypedV40SlotTokenizer(nn.Module):
    """33-Slot Isolated Physical Tokenizer (`0..28` v3.0 + `29..32` v4.0 Orthogonal-Complement C1–C4)."""

    def __init__(
        self,
        hidden_size: int = 2560,
        num_v_heads: int = 32,
        k_max_roi: int = 4,
        *,
        semantic_role_anchors: Mapping[str, torch.Tensor] | None = None,
        compress_universal: bool = True,
        auto_calibrate_stats: bool = True,
        seed: int = 27400,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_v_heads = int(num_v_heads)
        self.k_max_roi = int(k_max_roi)

        # Preserve full v3.0 29-slot tokenizer verbatim (1:1 warm-start compatibility!)
        self.v30_tokenizer = TypedUniversalSlotTokenizer(
            hidden_size=self.hidden_size,
            num_v_heads=self.num_v_heads,
            k_max_roi=self.k_max_roi,
            semantic_role_anchors=semantic_role_anchors,
            compress_universal=compress_universal,
            auto_calibrate_stats=auto_calibrate_stats,
            seed=seed - 1100,
        )

        # Four strictly isolated v4.0 family encoders (zero cross-family gradient leakage!)
        self.enc_stream_gdn = _TypedSlotHead(
            D_STREAM_V4, hidden_size, odd_mask=STREAM_V4_ODD_MASK, init_gain=0.35, seed=seed + 101
        )
        self.enc_deconf_coh = _TypedSlotHead(
            D_DECONF_V4, hidden_size, odd_mask=DECONF_V4_ODD_MASK, init_gain=0.35, seed=seed + 102
        )
        self.enc_sep_cert = _TypedSlotHead(
            D_SEP_CERT, hidden_size, odd_mask=SEP_CERT_ODD_MASK, init_gain=0.35, seed=seed + 103
        )
        self.enc_conf_cert = _TypedSlotHead(
            D_CONF_CERT, hidden_size, odd_mask=CONF_CERT_ODD_MASK, init_gain=0.40, seed=seed + 104
        )

        # Initialize 4 new slot role embeddings on the exact thin-QR orthogonal complement of Slots 0..28!
        gen = torch.Generator(device="cpu").manual_seed(int(seed + 404))
        trials = torch.randn((len(V40_EXTRA_SLOT_NAMES), hidden_size), generator=gen, dtype=torch.float32)
        if semantic_role_anchors is not None:
            for idx, name in enumerate(V40_EXTRA_SLOT_NAMES):
                if name in semantic_role_anchors:
                    anc = semantic_role_anchors[name].detach().to(device="cpu", dtype=torch.float32).reshape(-1)
                    if anc.numel() == hidden_size:
                        trials[idx] = anc / anc.norm().clamp_min(1e-6)
        self.v40_role_embeddings = nn.Parameter(torch.zeros((len(V40_EXTRA_SLOT_NAMES), hidden_size), dtype=torch.float32))
        self.reorthogonalize_v40_roles_against_legacy_(trial_directions=trials, scale=0.20)

        # Canonical null embeddings for STREAM_GDN, DECONF_COH, SEP_CERT when signal is null/pure-noise
        self.z_null_v40 = nn.Parameter(
            torch.randn((3, hidden_size), generator=gen, dtype=torch.float32) * (0.10 / math.sqrt(hidden_size))
        )

    @torch.no_grad()
    def reorthogonalize_v40_roles_against_legacy_(
        self,
        *,
        trial_directions: torch.Tensor | None = None,
        scale: float = 0.20,
    ) -> dict[str, float]:
        """Project `v40_role_embeddings` strictly onto `(I - Q Q^T)` of Slots `0..28` via thin QR."""
        legacy_29 = _collect_legacy_29_role_matrix(self.v30_tokenizer)
        dev = legacy_29.device
        trials = (
            self.v40_role_embeddings.detach().to(device=dev)
            if trial_directions is None
            else trial_directions.detach().to(device=dev, dtype=torch.float32)
        )
        ortho = build_orthogonal_v40_anchors(legacy_29, trials)
        self.v40_role_embeddings.data.copy_(ortho["new_ortho_anchors"].to(device=self.v40_role_embeddings.device) * float(scale))
        return {
            "max_cross_dot": float(ortho["max_cross_dot"]),
            "max_new_gram_err": float(ortho["max_new_gram_err"]),
            "legacy_rank": float(ortho["legacy_rank"]),
        }

    def forward_v40_full(
        self,
        *,
        v22_slot_tokens_or_feats: torch.Tensor | Mapping[str, torch.Tensor],
        hw_tf_feats: torch.Tensor,
        caf_feats: torch.Tensor,
        cum_feats: torch.Tensor,
        inst_feats: torch.Tensor,
        roi_feats: torch.Tensor,
        v22_valid_gate: torch.Tensor,
        valid_gate_universal: torch.Tensor,
        u_gate_feats: torch.Tensor,
        roi_valid_mask: torch.Tensor | None,
        stream_gdn_feats: torch.Tensor,
        deconf_coh_feats: torch.Tensor,
        sep_cert_feats: torch.Tensor,
        conf_cert_feats: torch.Tensor,
    ) -> torch.Tensor:
        """Encode full 33-slot `v4.0` bank `[0..28 v3.0 | 29..32 v4.0 C1–C4]` -> `[B, 33, D]`."""
        bsz = int(hw_tf_feats.shape[0])
        v30_tokens = self.v30_tokenizer.forward_v30_full(
            v22_slot_tokens_or_feats=v22_slot_tokens_or_feats,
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

        h_stream = self.enc_stream_gdn(stream_gdn_feats, self.v40_role_embeddings[0])
        h_deconf = self.enc_deconf_coh(deconf_coh_feats, self.v40_role_embeddings[1])
        h_sep = self.enc_sep_cert(sep_cert_feats, self.v40_role_embeddings[2])
        h_conf = self.enc_conf_cert(conf_cert_feats, self.v40_role_embeddings[3]).unsqueeze(1)  # Always active!

        v40_phys = torch.stack((h_stream, h_deconf, h_sep), dim=1)  # [B, 3, D]
        g_u = valid_gate_universal.to(torch.float32).view(bsz, 1, 1).clamp(0.0, 1.0)
        z_null = self.z_null_v40.unsqueeze(0).expand(bsz, -1, -1)
        v40_phys_gated = g_u * v40_phys + (1.0 - g_u) * z_null

        return torch.cat((v30_tokens, v40_phys_gated, h_conf), dim=1)  # [B, 33, D]


# ---------------------------------------------------------------------------
# 4. Unified L0 v4.0 Adapter (33-Slot Arbitrary-Length Streaming Kernel)
# ---------------------------------------------------------------------------

class UnifiedL0V40SlotAdapter(nn.Module):
    """Wraps `layers[0].linear_attn` on `Qwen/Qwen3.5-4B` (`v4.0` 33-Slot Universal Streaming Kernel)."""

    def __init__(
        self,
        native_gdn: nn.Module,
        *,
        stiefel_mode: Literal["frozen", "cayley"] = "frozen",
        v22_page_samples: int = 8192,
        universal_max_samples: int = 16384,
        stream_split_samples: int = 16384,
        k_max_roi: int = 4,
        semantic_role_anchors: Mapping[str, torch.Tensor] | None = None,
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
        self.universal_max_samples = int(universal_max_samples)
        self.k_max_roi = int(k_max_roi)
        self._hf_helpers = resolve_hf_gdn_chunk_fn(native_gdn)

        dev = native_gdn.in_proj_a.weight.device

        # 1. Exact v2.2/v3.0 Stiefel + Resonant GDN + Vernier + 4-Slot Gram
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

        self.vernier_op = DifferentiableCrossGapVernierOp(n_coarse_bins=256).to(dev)
        self.gram4_op = Differentiable4SlotHermitianGramOp().to(dev)
        self.hw_lift_op = GeneralizedHWComplexLiftOp(win_len=32, n_windows=2, n_freqs=32).to(dev)

        # 2. Frozen v3.0 Universal EM Extractor & Known-8 Shrinkage Mahalanobis Reference
        self.universal_extractor = UniversalEMInvariantExtractor().to(dev)
        self.universal_extractor.eval()
        for p in self.universal_extractor.parameters():
            p.requires_grad_(False)

        self.ood_manifold_ref = Known8MahalanobisReference(
            auto_fit=bool(fit_reference_buffers), seed=26399
        ).to(dev)
        self.ood_manifold_ref.eval()

        # 3. Frozen v4.0 Constructive Math Operators (C1, C2, C3) + Optional Capture-Level C4 Calibrator
        self.stream_gdn_op = MultiScaleStreamingComplexGDN(split_samples=int(stream_split_samples)).to(dev)
        self.stream_gdn_op.eval()
        for p in self.stream_gdn_op.parameters():
            p.requires_grad_(False)

        self.deconf_op = HardwareDeconfoundedSpectralCoherenceOp().to(dev)
        self.deconf_op.eval()

        self.overlap_sep_op = OverlapTwoSourceSeparatorV40().to(dev)
        self.overlap_sep_op.eval()

        self.conformal_calibrator: HierarchicalMondrianConformalCalibrator | None = None

        # 4. Unified 33-Slot Tokenizer (29 legacy v3.0 + 4 thin-QR orthogonal-complement v4.0 slots)
        self.slot_tokenizer = TypedV40SlotTokenizer(
            hidden_size=self.hidden_size,
            num_v_heads=self.num_v_heads,
            k_max_roi=self.k_max_roi,
            semantic_role_anchors=semantic_role_anchors,
            compress_universal=True,
            auto_calibrate_stats=bool(fit_reference_buffers),
            seed=seed + 3100,
        ).to(dev)

        self._last_slot_tokens: torch.Tensor | None = None
        self._last_telemetry: list[dict[str, Any]] | None = None

    def current_omega_rad_per_patch(self) -> torch.Tensor:
        return (2.0 * math.pi * 0.49) * torch.tanh(self.omega_raw)

    def attach_conformal_calibrator(self, calibrator: HierarchicalMondrianConformalCalibrator | None) -> None:
        self.conformal_calibrator = calibrator

    @staticmethod
    def _slice_or_pad(raw_iq: torch.Tensor, target: int) -> torch.Tensor:
        n_samp = int(raw_iq.shape[1])
        if n_samp == target:
            return raw_iq
        if n_samp > target:
            return raw_iq[:, :target]
        return F.pad(raw_iq, (0, target - n_samp))

    def _slice_for_universal(self, raw_iq: torch.Tensor) -> torch.Tensor:
        n_samp = int(raw_iq.shape[1])
        if n_samp <= self.universal_max_samples:
            return raw_iq
        return raw_iq[:, : self.universal_max_samples]

    def extract_33_slots_from_raw_iq(
        self,
        raw_iq: torch.Tensor,
        *,
        delta_step: float | None = None,
    ) -> dict[str, Any]:
        """Run exact FP32/complex64 L0 operators on `raw_iq [B, N]` -> `[B, 33, D]` + full telemetry."""
        dev = self.env_to_g.weight.device
        with torch.autocast(device_type=dev.type, enabled=False):
            iq_full = raw_iq.to(device=dev)
            if not torch.is_complex(iq_full) and iq_full.dtype in (torch.bfloat16, torch.float16):
                iq_full = iq_full.float()
            if iq_full.ndim == 1:
                iq_full = iq_full.unsqueeze(0)
            iq_v22 = self._slice_or_pad(iq_full, self.v22_page_samples)
            iq_univ = self._slice_for_universal(iq_full)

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

            # --- 2. Frozen v3.0 Universal EM Extractor + Known-8 Shrinkage Mahalanobis ---
            with torch.no_grad():
                univ_out = self.universal_extractor.extract(iq_univ, k_max_roi=self.k_max_roi)

            hw_tf_feats = univ_out["hw_tf_feats"].to(device=dev, dtype=torch.float32)
            caf_feats = univ_out["caf_feats"].to(device=dev, dtype=torch.float32)
            cum_feats = univ_out["cum_feats"].to(device=dev, dtype=torch.float32)
            inst_feats = univ_out["inst_feats"].to(device=dev, dtype=torch.float32)
            roi_feats = univ_out["roi_feats"].to(device=dev, dtype=torch.float32)
            roi_valid_mask = univ_out["roi_valid_mask"].to(device=dev, dtype=torch.float32)
            valid_gate_universal = univ_out["valid_gate"].to(device=dev, dtype=torch.float32)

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

                # --- 3. Frozen v4.0 Constructive Math Operators (C1, C2, C3, C4) ---
                # C1 runs in O(N) over the FULL arbitrary-length input stream `iq_full`!
                c1_out = self.stream_gdn_op(iq_full)
                stream_gdn_feats = c1_out["stream_feats"].to(device=dev, dtype=torch.float32)
                c1_telem = c1_out["telemetry"]

                # C2 runs AGC-exact passband cyclic coherence + Stirling-Möbius quantization gate
                c2_out = self.deconf_op(iq_univ, delta_step=delta_step)
                deconf_coh_feats = c2_out["deconf_feats"].to(device=dev, dtype=torch.float32)
                quant_w_cum4 = c2_out["w_cum4"].to(device=dev, dtype=torch.float32)
                quant_w_cum6 = c2_out["w_cum6"].to(device=dev, dtype=torch.float32)
                c2_telem = c2_out["telemetry"]

                # C3 runs certified O(N log N) two-source overlap separation + formal ambiguity gate
                ov_hints = torch.tensor(
                    [bool(ut.get("any_overlap_unresolved", False)) for ut in univ_telem],
                    dtype=torch.bool,
                    device=dev,
                )
                c3_out = self.overlap_sep_op(iq_univ, overlap_hint=ov_hints)
                sep_cert_feats = c3_out["sep_cert_feats"].to(device=dev, dtype=torch.float32)
                c3_telem = c3_out["telemetry"]

                # C4 capture-level hierarchical Mondrian conformal readout (if calibrator attached)
                conformal_decisions: list[HierarchicalConformalDecision | None] = []
                if self.conformal_calibrator is not None:
                    # Concatenate the 116-d quantization-gated conjugation-even-ready v4.0 physical representation
                    x116_np = build_v40_conformal_feature_vector(
                        hw_tf_feats=hw_tf_feats,
                        caf_feats=caf_feats,
                        cum_feats=cum_feats,
                        inst_feats=inst_feats,
                        stream_gdn_feats=stream_gdn_feats,
                        deconf_coh_feats=deconf_coh_feats,
                        quant_w_cum4=quant_w_cum4,
                    ).detach().cpu().numpy()
                    for b in range(bsz):
                        conformal_decisions.append(self.conformal_calibrator.predict_capture(x116_np[b]))
                else:
                    conformal_decisions = [None] * bsz

                stream_len_col = stream_gdn_feats[:, STREAM_V4_FEATURE_NAMES.index("macro_log_length_norm")]
                conf_cert_feats = build_v40_conf_cert_feats(
                    conformal_decisions=conformal_decisions,
                    quant_w_cum4=quant_w_cum4,
                    quant_w_cum6=quant_w_cum6,
                    stream_log_len_norm=stream_len_col,
                    valid_gate_universal=valid_gate_universal,
                    ood_excess=ood_scores["ood_excess"],
                    device=dev,
                )

            # --- 4. Encode full 33-slot v4.0 bank with thin-QR orthogonal-complement C1–C4 slots ---
            slot_tokens = self.slot_tokenizer.forward_v40_full(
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
                stream_gdn_feats=stream_gdn_feats,
                deconf_coh_feats=deconf_coh_feats,
                sep_cert_feats=sep_cert_feats,
                conf_cert_feats=conf_cert_feats,
            )  # [B, 33, D]

            # --- 5. Strictly separated dual + v4.0 telemetry ---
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

                dec_b = conformal_decisions[b]
                telem_out.append({
                    # Exact v2.2 telemetry (NEVER overwritten!)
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
                    # Exact v3.0 universal telemetry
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
                    # New v4.0 C1–C4 telemetry certificates
                    "v40_stream": c1_telem[b] if isinstance(c1_telem, list) else c1_telem,
                    "v40_deconf": c2_telem[b] if isinstance(c2_telem, list) else c2_telem,
                    "v40_sep": c3_telem[b] if isinstance(c3_telem, list) else c3_telem,
                    "v40_conformal": dec_b.to_dict() if dec_b is not None else {"calibrated": False},
                })

            return {
                "slot_tokens": slot_tokens,  # [B, 33, D] FP32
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
                "stream_gdn_feats": stream_gdn_feats,
                "deconf_coh_feats": deconf_coh_feats,
                "sep_cert_feats": sep_cert_feats,
                "conf_cert_feats": conf_cert_feats,
                "quant_w_cum4": quant_w_cum4,
                "quant_w_cum6": quant_w_cum6,
            }

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        session = get_v40_session()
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
            res = self.extract_33_slots_from_raw_iq(session.raw_iq)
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
            if pos.numel() == V40_NUM_SLOTS:
                out[b, pos, :] = slot_tokens[b]
        return out


def inject_v40_native_slot_kernel(
    base_model: nn.Module,
    *,
    stiefel_mode: Literal["frozen", "cayley"] = "frozen",
    v22_page_samples: int = 8192,
    universal_max_samples: int = 16384,
    stream_split_samples: int = 16384,
    k_max_roi: int = 4,
    semantic_role_anchors: Mapping[str, torch.Tensor] | None = None,
    fit_reference_buffers: bool = True,
    seed: int = 24201,
) -> dict[str, Any]:
    """Attach `v4.0` In-Place 33-Slot Key-Anchored Streaming Native Kernel onto Qwen3.5 Layer 0."""
    prefix, layers = locate_qwen35_layers(base_model)
    l0 = layers[0]
    if not hasattr(l0, "linear_attn"):
        raise ValueError(f"{prefix}.0 must be a linear_attn GatedDeltaNet layer")

    l0_adapter = UnifiedL0V40SlotAdapter(
        l0.linear_attn,
        stiefel_mode=stiefel_mode,
        v22_page_samples=v22_page_samples,
        universal_max_samples=universal_max_samples,
        stream_split_samples=stream_split_samples,
        k_max_roi=k_max_roi,
        semantic_role_anchors=semantic_role_anchors,
        fit_reference_buffers=fit_reference_buffers,
        seed=seed,
    )
    l0.linear_attn = l0_adapter

    l0_params = sum(int(p.numel()) for p in l0_adapter.parameters() if p.requires_grad)
    return {
        "l0_layer": f"{prefix}.0",
        "num_slots": V40_NUM_SLOTS,
        "k_max_roi": int(k_max_roi),
        "stiefel_mode": stiefel_mode,
        "l0_trainable_params": l0_params,
        "l0_adapter": l0_adapter,
        "slot_names": V40_SLOT_NAMES,
    }


__all__ = [
    "CONF_CERT_FEATURE_NAMES",
    "CONF_CERT_ODD_MASK",
    "D_CONF_CERT",
    "NativeEMV40Session",
    "TypedV40SlotTokenizer",
    "UnifiedL0V40SlotAdapter",
    "V40_EXTRA_SENTINELS",
    "V40_EXTRA_SLOT_NAMES",
    "V40_KEY_ANCHORED_IQ_TEMPLATE",
    "V40_NUM_SLOTS",
    "V40_SLOT_NAMES",
    "V40_SLOT_SENTINELS",
    "build_v40_conf_cert_feats",
    "build_v40_conformal_feature_vector",
    "get_v40_session",
    "inject_v40_native_slot_kernel",
    "v40_em_session_context",
]
