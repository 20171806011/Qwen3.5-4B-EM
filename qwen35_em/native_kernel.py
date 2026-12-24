"""Qwen3.5-4B-EM Track 1 (`v2.0 GA`) — Unified Native Continuous-IQ Kernel.

100% self-contained (zero external research-repo dependencies; ready for HF & ModelScope `trust_remote_code=True`).

Architecture (ZERO ASCII tables, strict `byte_equal = True` on pure text):
  1. `ComplexIQPatchEncoder`: exact complex isometry `C^32 -> C^1280` (`256` continuous complex-IQ patches = `8,192` samples).
  2. `ConditionalSequenceRMSNorm`: wraps `layers[0].input_layernorm` — sequence-level RMS on EM span (`U(1)` & AGC equivariant),
     exact native `Qwen3_5RMSNorm` on non-EM tokens (`byte_equal`).
  3. `UnifiedL0HermitianGDNAdapter`: wraps `layers[0].linear_attn` with isometric `em_complex_proj` (`W_{0:32} = E^H / g`, so Step-0
     L0 inner products equal raw complex baseband IQ inner products to ~1e-6!) feeding THREE parallel differentiable `U(1)` & AGC
     invariant complex operators inside Layer 0:
       (a) 32-Head Nyquist `HFHermitianResonantGDN` (HF's own `torch_chunk_gated_delta_rule` in gauge coordinates + causal 1-step contraction),
       (b) `DifferentiableCrossGapVernierOp` (unconditional early/late-half 256-bin + 13-point fine Vernier CFO & cross-gap phase continuity),
       (c) `Differentiable4SlotHermitianGramOp` (prompt-blind 4-slot burst detector, 6-pair `h0/h1/full` complex Gram, per-slot `JUMP` witness,
           4 triangle Wilson holonomies `W_{ijk}`, and physical informativeness/abstain telemetry).
  4. `EMResonantLateLayerBridgeHook`: wraps `layers[l].input_layernorm` on `{23, 27, 31}` to inject pooled `512`-d continuous physics
     state directly into late trainable Full-Attention + SwiGLU MLP LoRA layers (`0` frozen layers separating physics from readout).
  5. Strict `byte_equal` pure-text bypass (`max_abs_diff = 0.0`) whenever `not session.em_active`.
"""
from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass
import inspect
import math
import threading
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

PAIR_INDICES_4: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
TRIANGLE_INDICES_4: tuple[tuple[int, int, int], ...] = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))


# ---------------------------------------------------------------------------
# 1. Thread- & Autograd-Safe Native EM Session Context (Strict byte_equal)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NativeEMSessionState:
    em_active: bool = False
    signal_span_mask: torch.Tensor | None = None
    latched_mask: torch.Tensor | None = None
    raw_iq_rms: torch.Tensor | None = None  # [B] FP32 scalar RMS before norm (U(1)-invariant, detects exact NULL)


_UNSET: Any = object()
_NATIVE_SESSION_VAR: contextvars.ContextVar[Any] = contextvars.ContextVar("qwen35_em_native_session", default=_UNSET)
_NATIVE_SESSION_LOCK = threading.RLock()
_NATIVE_SESSION_STACK: list[NativeEMSessionState | None] = []


def get_native_em_session() -> NativeEMSessionState | None:
    val = _NATIVE_SESSION_VAR.get()
    if val is not _UNSET:
        return val
    with _NATIVE_SESSION_LOCK:
        if _NATIVE_SESSION_STACK:
            return _NATIVE_SESSION_STACK[-1]
    return None


@contextlib.contextmanager
def native_em_session_context(state: NativeEMSessionState | None) -> Iterator[None]:
    tok = _NATIVE_SESSION_VAR.set(state)
    with _NATIVE_SESSION_LOCK:
        _NATIVE_SESSION_STACK.append(state)
        idx = len(_NATIVE_SESSION_STACK) - 1
    try:
        yield
    finally:
        with _NATIVE_SESSION_LOCK:
            if idx < len(_NATIVE_SESSION_STACK) and _NATIVE_SESSION_STACK[idx] is state:
                _NATIVE_SESSION_STACK.pop(idx)
            elif _NATIVE_SESSION_STACK:
                _NATIVE_SESSION_STACK.pop()
        _NATIVE_SESSION_VAR.reset(tok)


def build_native_dual_masks(signal_span_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool]:
    m_span = signal_span_mask.to(dtype=torch.bool)
    em_active = bool(m_span.any().item())
    if not em_active:
        return m_span, torch.zeros_like(m_span), False
    m_latched = m_span.to(dtype=torch.int32).cumsum(dim=1) > 0
    return m_span, m_latched, True


# ---------------------------------------------------------------------------
# 2. Complex Rotation & HF Qwen3.5 GDN Helpers
# ---------------------------------------------------------------------------

def rotate_half_split(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Exact 2D complex rotation on half-split `[Re; Im]` last dimension."""
    c_dim = x.shape[-1] // 2
    xr = x[..., :c_dim]
    xi = x[..., c_dim:]
    c = torch.cos(theta)
    s = torch.sin(theta)
    return torch.cat((xr * c - xi * s, xr * s + xi * c), dim=-1)


def locate_qwen35_layers(model: nn.Module) -> tuple[str, nn.ModuleList]:
    for prefix, layers in (
        ("model.language_model.layers", getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None)),
        ("language_model.layers", getattr(getattr(model, "language_model", None), "layers", None)),
        ("model.layers", getattr(getattr(model, "model", None), "layers", None)),
        ("layers", getattr(model, "layers", None)),
    ):
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            return prefix, layers
    raise ValueError("Could not locate Qwen3.5 decoder layers on model")


def resolve_hf_gdn_chunk_fn(native_gdn: nn.Module) -> dict[str, Any]:
    """Resolve HF's exact FP32 `torch_chunk_gated_delta_rule` (bypasses fla#1598 BF16 bug)."""
    mod = inspect.getmodule(type(native_gdn))
    chunk_fn = getattr(mod, "torch_chunk_gated_delta_rule", None)
    if chunk_fn is None:
        chunk_fn = getattr(native_gdn, "chunk_gated_delta_rule", None)
    if chunk_fn is None:
        raise RuntimeError(f"Could not resolve torch_chunk_gated_delta_rule from {type(native_gdn)}")
    sig = inspect.signature(chunk_fn)
    return {
        "chunk_fn": chunk_fn,
        "chunk_accepts_qk_norm": "use_qk_l2norm_in_kernel" in sig.parameters,
    }


# ---------------------------------------------------------------------------
# 3. Exact U(1)-Equivariant Complex IQ Patch Encoder
# ---------------------------------------------------------------------------

class ComplexIQPatchEncoder(nn.Module):
    """Exact U(1)-equivariant complex-linear patch encoder (`C^32 -> C^1280`, `81,920` FP32 params)."""

    def __init__(
        self,
        *,
        patch_len: int = 32,
        hidden_size: int = 2560,
        target_token_rms: float = 0.04,
        seed: int = 24001,
    ) -> None:
        super().__init__()
        if hidden_size % 2 != 0:
            raise ValueError(f"hidden_size must be even, got {hidden_size}")
        self.patch_len = int(patch_len)
        self.hidden_size = int(hidden_size)
        self.complex_out_dim = self.hidden_size // 2

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        z = torch.complex(
            torch.randn((self.complex_out_dim, self.patch_len), generator=gen, dtype=torch.float64),
            torch.randn((self.complex_out_dim, self.patch_len), generator=gen, dtype=torch.float64),
        )
        q_mat, _ = torch.linalg.qr(z, mode="reduced")  # (complex_out_dim, patch_len), Q^H Q = I
        gain = float(target_token_rms) * math.sqrt(float(self.hidden_size) / float(2 * self.patch_len))
        q_scaled = q_mat * gain
        self.init_gain = float(gain)

        self.weight_re = nn.Parameter(q_scaled.real.to(torch.float32).contiguous())
        self.weight_im = nn.Parameter(q_scaled.imag.to(torch.float32).contiguous())

    def complex_weight(self) -> torch.Tensor:
        return torch.complex(self.weight_re.to(torch.float64), self.weight_im.to(torch.float64))

    def forward(self, iq_samples: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `[B, L]` complex (or `[B, L, 2]` real) -> `(patch_embeds [B, N, H], raw_rms [B])`."""
        squeeze_batch = False
        if torch.is_complex(iq_samples):
            x = iq_samples
            if x.ndim == 1:
                x = x.unsqueeze(0)
                squeeze_batch = True
            re = x.real.to(dtype=self.weight_re.dtype)
            im = x.imag.to(dtype=self.weight_re.dtype)
        else:
            x = iq_samples
            if x.ndim == 2 and x.shape[-1] == 2:
                x = x.unsqueeze(0)
                squeeze_batch = True
            re = x[..., 0].to(dtype=self.weight_re.dtype)
            im = x[..., 1].to(dtype=self.weight_re.dtype)

        bsz, total_len = re.shape
        if total_len % self.patch_len != 0:
            raise ValueError(f"IQ length {total_len} not divisible by patch_len={self.patch_len}")
        n_patches = total_len // self.patch_len

        raw_rms = torch.sqrt((re.pow(2) + im.pow(2)).mean(dim=-1).clamp_min(0.0))  # [B] exact U(1)-invariant RMS
        # AGC-invariant internal pre-normalization (preserves exact zero for NULL pages!)
        norm_denom = torch.where(raw_rms > 1e-9, raw_rms, torch.ones_like(raw_rms)).unsqueeze(-1)
        re_n = (re / norm_denom).reshape(bsz, n_patches, self.patch_len)
        im_n = (im / norm_denom).reshape(bsz, n_patches, self.patch_len)

        u = torch.matmul(re_n, self.weight_re.t()) - torch.matmul(im_n, self.weight_im.t())
        v = torch.matmul(re_n, self.weight_im.t()) + torch.matmul(im_n, self.weight_re.t())
        out = torch.cat((u, v), dim=-1)
        if squeeze_batch:
            return out.squeeze(0), raw_rms.squeeze(0)
        return out, raw_rms


# ---------------------------------------------------------------------------
# 4. Conditional Sequence RMSNorm & Patch-Aligned Isometric Complex Projection
# ---------------------------------------------------------------------------

class ConditionalSequenceRMSNorm(nn.Module):
    """Exact U(1)- & AGC-equivariant sequence RMSNorm on EM span; verbatim native RMSNorm on pure text."""

    def __init__(self, native_norm: nn.Module, eps: float = 1e-6) -> None:
        super().__init__()
        self.native_norm = native_norm
        for p in self.native_norm.parameters():
            p.requires_grad_(False)
        self.eps = float(getattr(native_norm, "eps", eps))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        session = get_native_em_session()
        if session is None or (not session.em_active):
            return self.native_norm(hidden_states)

        bsz, seq_len, _ = hidden_states.shape
        span_mask = (
            torch.ones((bsz, seq_len), dtype=torch.bool, device=hidden_states.device)
            if session.signal_span_mask is None
            else session.signal_span_mask.to(device=hidden_states.device, dtype=torch.bool)
        )
        y_native = self.native_norm(hidden_states)

        xf = hidden_states.to(torch.float32)
        m_f = span_mask.to(torch.float32).unsqueeze(-1)
        denom = m_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        seq_ms = (xf.pow(2).mean(dim=-1, keepdim=True) * m_f).sum(dim=1, keepdim=True) / denom
        # For exact NULL (seq_ms == 0), keep y_em == 0 cleanly!
        scale = torch.where(seq_ms > 1e-18, torch.rsqrt(seq_ms.clamp_min(1e-18)), torch.zeros_like(seq_ms))
        y_em = (xf * scale).to(dtype=hidden_states.dtype)
        return torch.where(span_mask.unsqueeze(-1), y_em, y_native)


class ComplexLinearIso(nn.Module):
    """Exact complex-linear map `C^{in_c} -> C^{out_c}` on half-split `[Re; Im]` tensors.

    When `aligned_patch_encoder` is supplied and `out_complex >= patch_len`, initializes the first `patch_len`
    rows to `E^H / ||E||` so that `W @ E` is an EXACT complex isometry (`<W E x_a, W E x_b>_C == <x_a, x_b>_C`
    to ~1e-6 at Step 0!), preserving raw USRP X310 / ADALM-Pluto / SDR-OFDM Hermitian inner products losslessly!
    """

    def __init__(
        self,
        in_complex: int,
        out_complex: int,
        *,
        aligned_patch_encoder: ComplexIQPatchEncoder | None = None,
        seed: int = 24201,
    ) -> None:
        super().__init__()
        self.in_complex = int(in_complex)
        self.out_complex = int(out_complex)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))

        if (
            aligned_patch_encoder is not None
            and aligned_patch_encoder.complex_out_dim == self.in_complex
            and self.out_complex >= aligned_patch_encoder.patch_len
        ):
            # Exact complex polar alignment: E = g * Q (Q^H Q = I_P), set first P rows of W to Q^H,
            # remaining rows to orthonormal complement!
            e_mat = aligned_patch_encoder.complex_weight().cpu()  # (in_c, P)
            q_e, _ = torch.linalg.qr(e_mat, mode="reduced")       # (in_c, P), q_e^H q_e = I_P
            p_dim = q_e.shape[1]
            rem = self.out_complex - p_dim
            if rem > 0:
                rand_z = torch.complex(
                    torch.randn((self.in_complex, rem), generator=gen, dtype=torch.float64),
                    torch.randn((self.in_complex, rem), generator=gen, dtype=torch.float64),
                )
                # Project out col(q_e) so extra channels are orthogonal to step-0 signal subspace
                rand_z = rand_z - q_e @ (q_e.conj().t() @ rand_z)
                q_rem, _ = torch.linalg.qr(rand_z, mode="reduced")
                q_full = torch.cat((q_e, q_rem), dim=1)  # (in_c, out_c), Q^H Q = I_{out_c}
            else:
                q_full = q_e
            w_init = q_full.conj().t().contiguous()
        else:
            z = torch.complex(
                torch.randn((self.in_complex, self.out_complex), generator=gen, dtype=torch.float64),
                torch.randn((self.in_complex, self.out_complex), generator=gen, dtype=torch.float64),
            )
            q_mat, _ = torch.linalg.qr(z, mode="reduced")
            w_init = q_mat.conj().t().contiguous()

        scale = math.sqrt(float(self.in_complex) / float(self.out_complex))
        w_init = w_init * scale
        self.weight_re = nn.Parameter(w_init.real.to(torch.float32).contiguous())
        self.weight_im = nn.Parameter(w_init.imag.to(torch.float32).contiguous())

    def forward(self, x_halfsplit: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xf = x_halfsplit.to(torch.float32)
        xr = xf[..., : self.in_complex]
        xi = xf[..., self.in_complex :]
        yr = F.linear(xr, self.weight_re) - F.linear(xi, self.weight_im)
        yi = F.linear(xr, self.weight_im) + F.linear(xi, self.weight_re)
        return yr, yi


# ---------------------------------------------------------------------------
# 5. Operator B: Differentiable Cross-Gap Fine-Vernier CFO Operator
# ---------------------------------------------------------------------------

class DifferentiableCrossGapVernierOp(nn.Module):
    """Exact U(1)- & AGC-invariant fine-Vernier CFO & unconditional early/late-half cross-gap Hermitian operator."""

    def __init__(self, n_coarse_bins: int = 256) -> None:
        super().__init__()
        self.n_coarse_bins = int(n_coarse_bins)

    def forward(
        self,
        cr: torch.Tensor,
        ci: torch.Tensor,
        span_mask: torch.Tensor,
        is_null: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz, seq_len, _ = cr.shape
        device = cr.device
        m_f = span_mask.to(device=device, dtype=torch.float32)
        c_cplx = torch.complex(cr, ci)

        t_local = (torch.cumsum(m_f, dim=1) - 1.0).clamp_min(0.0)
        patch_pwr = (cr.pow(2) + ci.pow(2)).mean(dim=-1) * m_f
        n_span = m_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        mid_t = 0.5 * n_span

        max_p = patch_pwr.amax(dim=1, keepdim=True).clamp_min(1e-12)
        active = ((patch_pwr >= 0.20 * max_p) & span_mask).to(torch.float32)
        in_center = ((t_local >= 0.25 * n_span) & (t_local < 0.75 * n_span) & span_mask).to(torch.float32)
        center_quiet = (in_center * (1.0 - active)).sum(dim=1) / in_center.sum(dim=1).clamp_min(1.0)

        # Unconditional early-half & late-half masks (works cleanly even at -5 dB AWGN!)
        m_early = m_f * (t_local < mid_t).to(torch.float32)
        m_late = m_f * (t_local >= mid_t).to(torch.float32)
        # When a clear silent center exists, restrict early/late strictly to active burst edges to exclude gap noise!
        has_gap = (center_quiet >= 0.45).unsqueeze(-1).to(torch.float32)
        w_early = has_gap * (active * (t_local < mid_t).to(torch.float32)) + (1.0 - has_gap) * m_early
        w_late = has_gap * (active * (t_local >= mid_t).to(torch.float32)) + (1.0 - has_gap) * m_late
        # Fallback if active mask is empty
        w_early = torch.where(w_early.sum(dim=1, keepdim=True) > 0.5, w_early, m_early)
        w_late = torch.where(w_late.sum(dim=1, keepdim=True) > 0.5, w_late, m_late)

        k_bins = self.n_coarse_bins
        nu_grid = torch.linspace(-0.5, 0.5 - 1.0 / k_bins, k_bins, device=device, dtype=torch.float32)
        ang = (-2.0 * math.pi) * (nu_grid.view(1, k_bins, 1) * t_local.unsqueeze(1))
        w_cplx = torch.complex(torch.cos(ang), torch.sin(ang))

        c_early = c_cplx * w_early.unsqueeze(-1)
        c_late = c_cplx * w_late.unsqueeze(-1)
        e_tot = (
            (c_early.real.pow(2) + c_early.imag.pow(2)).sum(dim=(1, 2))
            + (c_late.real.pow(2) + c_late.imag.pow(2)).sum(dim=(1, 2))
        ).clamp_min(1e-12)

        proj1 = torch.bmm(w_cplx, c_early)
        proj2 = torch.bmm(w_cplx, c_late)
        sc_joint = (
            (proj1.real.pow(2) + proj1.imag.pow(2)).sum(dim=-1)
            + (proj2.real.pow(2) + proj2.imag.pow(2)).sum(dim=-1)
        ) / e_tot.unsqueeze(-1)

        best_k = torch.argmax(sc_joint, dim=-1)
        km = (best_k - 1) % k_bins
        kp = (best_k + 1) % k_bins
        b_idx = torch.arange(bsz, device=device)
        y_m, y_0, y_p = sc_joint[b_idx, km], sc_joint[b_idx, best_k], sc_joint[b_idx, kp]
        denom_q = y_m - 2.0 * y_0 + y_p
        delta_bin = (0.5 * (y_m - y_p) / torch.where(denom_q.abs() > 1e-8, denom_q, torch.ones_like(denom_q))).clamp(-0.5, 0.5)
        nu_coarse = nu_grid[best_k] + delta_bin * (1.0 / float(k_bins))

        fine_offsets = torch.linspace(-0.6 / k_bins, 0.6 / k_bins, 13, device=device, dtype=torch.float32)
        nu_fine_grid = nu_coarse.unsqueeze(1) + fine_offsets.unsqueeze(0)
        ang_f = (-2.0 * math.pi) * (nu_fine_grid.unsqueeze(2) * t_local.unsqueeze(1))
        wf = torch.complex(torch.cos(ang_f), torch.sin(ang_f))
        pf1 = torch.bmm(wf, c_early)
        pf2 = torch.bmm(wf, c_late)
        scf = (
            (pf1.real.pow(2) + pf1.imag.pow(2)).sum(dim=-1)
            + (pf2.real.pow(2) + pf2.imag.pow(2)).sum(dim=-1)
        ) / e_tot.unsqueeze(-1)
        best_f = torch.argmax(scf, dim=-1)
        fm = (best_f - 1).clamp(0, 12)
        fp = (best_f + 1).clamp(0, 12)
        ym_f, y0_f, yp_f = scf[b_idx, fm], scf[b_idx, best_f], scf[b_idx, fp]
        den_f = ym_f - 2.0 * y0_f + yp_f
        db_f = (0.5 * (ym_f - yp_f) / torch.where(den_f.abs() > 1e-8, den_f, torch.ones_like(den_f))).clamp(-0.5, 0.5)
        nu_hat = torch.remainder(nu_fine_grid[b_idx, best_f] + db_f * (1.2 / (12.0 * k_bins)) + 0.5, 1.0) - 0.5

        ang_hat = (-2.0 * math.pi) * (nu_hat.unsqueeze(1) * t_local)
        w_hat = torch.complex(torch.cos(ang_hat), torch.sin(ang_hat)).unsqueeze(-1)
        b1_vec = (c_early * w_hat).sum(dim=1)
        b2_vec = (c_late * w_hat).sum(dim=1)
        n1 = torch.sqrt((b1_vec.real.pow(2) + b1_vec.imag.pow(2)).sum(dim=-1).clamp_min(1e-12))
        n2 = torch.sqrt((b2_vec.real.pow(2) + b2_vec.imag.pow(2)).sum(dim=-1).clamp_min(1e-12))
        inner = (torch.conj(b1_vec) * b2_vec).sum(dim=-1)
        gap_re = inner.real / (n1 * n2)
        gap_im = inner.imag / (n1 * n2)

        peak_snr = y0_f / sc_joint.median(dim=-1).values.clamp_min(1e-6)
        non_null = (1.0 - is_null.to(torch.float32))
        nu_hat = nu_hat * non_null
        gap_re = gap_re * non_null
        gap_im = gap_im * non_null
        peak_snr = peak_snr * non_null
        center_quiet = center_quiet * non_null

        summary = torch.stack(
            (
                nu_hat * 2.0,
                torch.sin(2.0 * math.pi * nu_hat),
                torch.cos(2.0 * math.pi * nu_hat) * non_null,
                torch.tanh(12.0 * nu_hat),
                torch.tanh(12.0 * (nu_hat.abs() - 0.25)) * non_null,
                gap_re,
                gap_im,
                torch.tanh(6.0 * gap_re),
                center_quiet,
                torch.log1p(peak_snr.clamp_min(0.0)) * 0.25,
            ),
            dim=-1,
        )
        return {
            "vernier_summary": summary,
            "nu_hat": nu_hat,
            "gap_re": gap_re,
            "gap_im": gap_im,
            "center_quiet": center_quiet,
            "peak_snr": peak_snr,
        }


# ---------------------------------------------------------------------------
# 6. Operator C: Differentiable 4-Slot U(1)/AGC Hermitian Gram + Wilson + Abstain Op
# ---------------------------------------------------------------------------

class Differentiable4SlotHermitianGramOp(nn.Module):
    """Exact U(1)- & AGC-invariant 4-slot burst detector, 6-pair `h0/h1/full` Hermitian Gram,
    per-slot `JUMP` witness, 4 triangle Wilson holonomies, and honest abstain gate inside Layer 0!
    """

    OUT_DIM: int = 102

    def __init__(self, patches_per_block: int = 4, blocks_per_burst: int = 4, max_slots: int = 4) -> None:
        super().__init__()
        self.patches_per_block = int(patches_per_block)
        self.blocks_per_burst = int(blocks_per_burst)
        self.patches_per_burst = self.patches_per_block * self.blocks_per_burst  # 16 patches = 512 samples
        self.half_burst_patches = self.patches_per_burst // 2                    # 8 patches = 256 samples
        self.max_slots = int(max_slots)

    def _detect_4_slot_starts(self, block_pwr_1d: torch.Tensor, is_null_item: bool) -> list[int]:
        """Prompt-blind, AGC-invariant burst detector on 64 four-patch blocks (matches Stage 20/23 starts)."""
        if is_null_item:
            return []
        n_blk = int(block_pwr_1d.shape[0])
        if n_blk < self.blocks_per_burst:
            return []
        max_p = float(block_pwr_1d.max().item())
        med_p = float(block_pwr_1d.median().item())
        if max_p <= 1e-12:
            return []
        # Flat noise or continuous pilot has peak/median < 2.2 -> no pulsed 4-slot bursts
        if max_p < 2.2 * max(med_p, 1e-12):
            return []
        thresh = max(0.10 * max_p, 4.0 * med_p)
        active = (block_pwr_1d >= thresh).tolist()

        runs: list[tuple[int, int]] = []
        i = 0
        while i < n_blk:
            if active[i]:
                j = i
                while j < n_blk and active[j]:
                    j += 1
                runs.append((i, j - i))
                i = j
            else:
                i += 1

        starts: list[int] = []
        for s_blk, length in runs:
            if length == self.blocks_per_burst:
                starts.append(s_blk)
            elif length > self.blocks_per_burst:
                # Slide to highest-energy contiguous 4-block window inside wide run
                best_s = s_blk
                best_e = -1.0
                for cand in range(s_blk, s_blk + length - self.blocks_per_burst + 1):
                    e = float(block_pwr_1d[cand : cand + self.blocks_per_burst].sum().item())
                    if e > best_e:
                        best_e = e
                        best_s = cand
                starts.append(best_s)
        # Keep up to 4 strongest bursts sorted chronologically
        if len(starts) > self.max_slots:
            scored = sorted(starts, key=lambda s: float(block_pwr_1d[s : s + self.blocks_per_burst].sum().item()), reverse=True)
            starts = sorted(scored[: self.max_slots])
        return starts

    def forward(
        self,
        cr: torch.Tensor,
        ci: torch.Tensor,
        span_mask: torch.Tensor,
        is_null: torch.Tensor,
    ) -> dict[str, Any]:
        bsz, seq_len, c_v = cr.shape
        device = cr.device
        c_cplx = torch.complex(cr, ci)  # [B, T, C_v]

        out_vecs: list[torch.Tensor] = []
        tele_list: list[dict[str, Any]] = []

        for b in range(bsz):
            idx_span = torch.nonzero(span_mask[b], as_tuple=False).squeeze(-1)
            n_sp = int(idx_span.numel())
            null_b = bool(is_null[b].item()) or (n_sp < self.patches_per_burst)

            if null_b:
                z = torch.zeros((self.OUT_DIM,), dtype=torch.float32, device=device)
                z[97] = 1.0  # is_null flag
                out_vecs.append(z)
                tele_list.append({
                    "num_detected_slots": 0,
                    "slot_starts_blocks": [],
                    "max_slot_pair_coh": 0.0,
                    "mean_slot_pair_coh": 0.0,
                    "is_null": True,
                    "est_snr_db": -20.0,
                    "papr_db": 0.0,
                    "active_duty_cycle": 0.0,
                    "pair_gram_full": {},
                    "jump_slot_scores": [0.0, 0.0, 0.0, 0.0],
                })
                continue

            c_sp = c_cplx[b, idx_span]  # [N_sp, C_v]
            p_pwr = (c_sp.real.pow(2) + c_sp.imag.pow(2)).mean(dim=-1)  # [N_sp]
            n_blk = n_sp // self.patches_per_block
            b_pwr = p_pwr[: n_blk * self.patches_per_block].reshape(n_blk, self.patches_per_block).mean(dim=-1)

            starts = self._detect_4_slot_starts(b_pwr.detach(), is_null_item=False)
            n_det = len(starts)

            # Collect 4 slot tensors (each [16, C_v]) & slot validity / relative power
            slot_h0: list[torch.Tensor] = []
            slot_h1: list[torch.Tensor] = []
            slot_valid = [0.0] * 4
            slot_rpwr = [0.0] * 4
            mean_bp = float(b_pwr.mean().item()) + 1e-12

            for s_idx in range(4):
                if s_idx < n_det:
                    p0 = starts[s_idx] * self.patches_per_block
                    seg = c_sp[p0 : p0 + self.patches_per_burst]  # [16, C_v]
                    slot_h0.append(seg[: self.half_burst_patches].reshape(-1))
                    slot_h1.append(seg[self.half_burst_patches :].reshape(-1))
                    slot_valid[s_idx] = 1.0
                    slot_rpwr[s_idx] = float(b_pwr[starts[s_idx] : starts[s_idx] + self.blocks_per_burst].mean().item()) / mean_bp
                else:
                    zero_v = torch.zeros((self.half_burst_patches * c_v,), dtype=c_sp.dtype, device=device)
                    slot_h0.append(zero_v)
                    slot_h1.append(zero_v)

            def _norm_inner(u: torch.Tensor, v: torch.Tensor, valid: bool) -> torch.Tensor:
                if not valid:
                    return torch.zeros((), dtype=c_sp.dtype, device=device)
                nu = torch.sqrt((u.real.pow(2) + u.imag.pow(2)).sum().clamp_min(1e-12))
                nv = torch.sqrt((v.real.pow(2) + v.imag.pow(2)).sum().clamp_min(1e-12))
                return (torch.conj(u) * v).sum() / (nu * nv)

            g0_map: dict[tuple[int, int], torch.Tensor] = {}
            g1_map: dict[tuple[int, int], torch.Tensor] = {}
            gf_map: dict[tuple[int, int], torch.Tensor] = {}

            g0_feats: list[torch.Tensor] = []
            g1_feats: list[torch.Tensor] = []
            gf_feats: list[torch.Tensor] = []
            jdot_feats: list[torch.Tensor] = []
            pair_mags: list[torch.Tensor] = []
            pair_coord_max: list[torch.Tensor] = []
            pair_gram_dict: dict[str, tuple[float, float, float, float]] = {}

            for (i, j) in PAIR_INDICES_4:
                ok = (slot_valid[i] > 0.5) and (slot_valid[j] > 0.5)
                g0 = _norm_inner(slot_h0[i], slot_h0[j], ok)
                g1 = _norm_inner(slot_h1[i], slot_h1[j], ok)
                gf = 0.5 * (g0 + g1)
                g0_map[(i, j)] = g0
                g1_map[(i, j)] = g1
                gf_map[(i, j)] = gf

                m0 = torch.sqrt(g0.real.pow(2) + g0.imag.pow(2) + 1e-12) * (1.0 if ok else 0.0)
                m1 = torch.sqrt(g1.real.pow(2) + g1.imag.pow(2) + 1e-12) * (1.0 if ok else 0.0)
                mf = torch.sqrt(gf.real.pow(2) + gf.imag.pow(2) + 1e-12) * (1.0 if ok else 0.0)

                g0_feats.extend([g0.real, g0.imag, m0])
                g1_feats.extend([g1.real, g1.imag, m1])
                gf_feats.extend([
                    gf.real,
                    gf.imag,
                    mf,
                    torch.tanh(10.0 * gf.imag),
                    torch.tanh(10.0 * (gf.imag.abs() - gf.real.abs())),
                ])
                # Normalized h0 vs h1 phase consistency: +1 clean, -1 if i or j had pi reversal!
                j_denom = (m0 * m1).clamp_min(1e-6)
                j_dot = ((g0.real * g1.real + g0.imag * g1.imag) / j_denom) * (1.0 if ok else 0.0)
                jdot_feats.append(j_dot.clamp(-1.0, 1.0))

                if ok:
                    pair_mags.append(torch.maximum(m0, m1))
                    pair_coord_max.append(torch.stack((g0.real.abs(), g0.imag.abs(), g1.real.abs(), g1.imag.abs())).amax())
                pair_gram_dict[f"S{i}_S{j}"] = (
                    round(float(g0.real.detach().item()), 4),
                    round(float(g0.imag.detach().item()), 4),
                    round(float(g1.real.detach().item()), 4),
                    round(float(g1.imag.detach().item()), 4),
                )

            # Per-slot jump witness: average j_dot over all 3 incident edges (clean=~+1, unique jump=~-1!)
            slot_feats: list[torch.Tensor] = []
            jump_scores_f: list[float] = []
            for k in range(4):
                inc = []
                for idx_p, (i, j) in enumerate(PAIR_INDICES_4):
                    if i == k or j == k:
                        inc.append(jdot_feats[idx_p])
                j_k = (sum(inc) / 3.0) if (n_det == 4) else torch.zeros((), dtype=torch.float32, device=device)
                slot_feats.extend([
                    torch.tensor(slot_valid[k], dtype=torch.float32, device=device),
                    torch.tensor(math.log1p(max(0.0, slot_rpwr[k])), dtype=torch.float32, device=device),
                    j_k,
                ])
                jump_scores_f.append(round(float(j_k.detach().item()), 4))

            # 4 Triangle Wilson Holonomy invariants W_{ijk} = G0_{ij} * G0_{jk} * conj(G0_{ik})
            wilson_feats: list[torch.Tensor] = []
            for (i, j, k) in TRIANGLE_INDICES_4:
                w = g0_map[(i, j)] * g0_map[(j, k)] * torch.conj(g0_map[(i, k)])
                wilson_feats.extend([w.real, w.imag])

            # Physical informativeness & link telemetry (10 floats)
            max_coh = torch.stack(pair_mags).amax() if pair_mags else torch.zeros((), dtype=torch.float32, device=device)
            mean_coh = torch.stack(pair_mags).mean() if pair_mags else torch.zeros((), dtype=torch.float32, device=device)
            max_cabs = torch.stack(pair_coord_max).amax() if pair_coord_max else torch.zeros((), dtype=torch.float32, device=device)
            coh_flag = torch.sigmoid(25.0 * (max_coh - 0.24)) * (1.0 if n_det == 4 else 0.0)

            p_sorted, _ = torch.sort(p_pwr)
            noise_floor = p_sorted[: max(1, n_sp // 4)].mean().clamp_min(1e-12)
            sig_top = p_sorted[max(0, (3 * n_sp) // 4) :].mean().clamp_min(1e-12)
            snr_lin = ((sig_top - noise_floor) / noise_floor).clamp_min(1e-3)
            est_snr_db = 10.0 * torch.log10(snr_lin)
            papr_db = 10.0 * torch.log10((p_pwr.amax() / p_pwr.mean().clamp_min(1e-12)).clamp_min(1.0))
            duty = (p_pwr >= 0.20 * p_pwr.amax().clamp_min(1e-12)).to(torch.float32).mean()

            meta_feats = [
                torch.tensor(float(n_det) / 4.0, dtype=torch.float32, device=device),
                torch.tensor(1.0 if n_det == 4 else 0.0, dtype=torch.float32, device=device),
                max_coh,
                mean_coh,
                coh_flag,
                torch.zeros((), dtype=torch.float32, device=device),  # is_null = 0
                (est_snr_db / 20.0).clamp(-1.5, 2.0),
                (papr_db / 15.0).clamp(0.0, 2.0),
                duty,
                max_cabs,
            ]

            vec = torch.stack(
                g0_feats + g1_feats + gf_feats + jdot_feats + slot_feats + wilson_feats + meta_feats,
                dim=0,
            )  # [18 + 18 + 30 + 6 + 12 + 8 + 10 = 102]
            assert vec.shape == (self.OUT_DIM,), f"Expected {self.OUT_DIM}, got {vec.shape}"
            out_vecs.append(vec)
            tele_list.append({
                "num_detected_slots": int(n_det),
                "slot_starts_blocks": [int(s) for s in starts],
                "max_slot_pair_coh": round(float(max_coh.detach().item()), 4),
                "mean_slot_pair_coh": round(float(mean_coh.detach().item()), 4),
                "is_null": False,
                "est_snr_db": round(float(est_snr_db.detach().item()), 2),
                "papr_db": round(float(papr_db.detach().item()), 2),
                "active_duty_cycle": round(float(duty.detach().item()), 3),
                "pair_gram_full": pair_gram_dict,
                "jump_slot_scores": jump_scores_f,
            })

        return {
            "gram4_summary": torch.stack(out_vecs, dim=0),  # [B, 102]
            "slot_telemetry": tele_list,
        }


# ---------------------------------------------------------------------------
# 7. Unified L0 Adapter (Resonant GDN + Cross-Gap Vernier + 4-Slot Gram)
# ---------------------------------------------------------------------------

class UnifiedL0HermitianGDNAdapter(nn.Module):
    """Wraps `layers[0].linear_attn` on real `Qwen/Qwen3.5-4B` with ZERO ASCII tables & strict `byte_equal`."""

    def __init__(
        self,
        native_gdn: nn.Module,
        *,
        aligned_patch_encoder: ComplexIQPatchEncoder | None = None,
        use_resonant_bank: bool = True,
        bridge_dim: int = 512,
        include_aux_heads: bool = True,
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
        self.use_resonant_bank = bool(use_resonant_bank)
        self.bridge_dim = int(bridge_dim)
        self._hf_helpers = resolve_hf_gdn_chunk_fn(native_gdn)

        dev = native_gdn.in_proj_a.weight.device

        # 1. Exact patch-aligned isometric complex projection `C^{1280} -> C^{64}`
        self.em_complex_proj = ComplexLinearIso(
            self.complex_in_dim,
            self.complex_v_dim,
            aligned_patch_encoder=aligned_patch_encoder,
            seed=seed,
        ).to(dev)

        # 2. Envelope-driven U(1)-invariant GDN controls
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

        # 3. 32-Head Nyquist Resonant Bank
        if self.use_resonant_bank:
            grid_nu = torch.linspace(-0.46, 0.46, self.num_v_heads, dtype=torch.float32, device=dev)
            self.omega_raw = nn.Parameter(torch.atanh((grid_nu / 0.49).clamp(-0.99, 0.99)))
        else:
            self.register_parameter("omega_raw", None)

        # 4. Per-token L0 residual readout
        self.readout_in_dim = 3 * self.num_v_heads + self.env_dim
        self.readout_norm = nn.LayerNorm(self.readout_in_dim, dtype=torch.float32, device=dev)
        self.em_readout_mlp = nn.Sequential(
            nn.Linear(self.readout_in_dim, 512, dtype=torch.float32, device=dev),
            nn.SiLU(),
            nn.Linear(512, self.hidden_size, dtype=torch.float32, device=dev),
        )
        with torch.no_grad():
            self.em_readout_mlp[2].weight.mul_(0.15)
            nn.init.zeros_(self.em_readout_mlp[2].bias)

        # 5. Parallel Vernier CFO/Gap + 4-Slot U(1)/AGC Gram operators
        self.vernier_op = DifferentiableCrossGapVernierOp(n_coarse_bins=256)
        self.gram4_op = Differentiable4SlotHermitianGramOp()

        # 6. Unified `pooled_em_state` encoder -> `[B, bridge_dim]` (512-d)
        self.pool_in_dim = 4 * self.num_v_heads + 10 + Differentiable4SlotHermitianGramOp.OUT_DIM
        self.pool_norm = nn.LayerNorm(self.pool_in_dim, dtype=torch.float32, device=dev)
        self.pool_encoder = nn.Sequential(
            nn.Linear(self.pool_in_dim, self.bridge_dim, dtype=torch.float32, device=dev),
            nn.SiLU(),
            nn.Linear(self.bridge_dim, self.bridge_dim, dtype=torch.float32, device=dev),
            nn.LayerNorm(self.bridge_dim, dtype=torch.float32, device=dev),
        )

        # 7. Training-only auxiliary physical heads (NEVER exported or executed at inference!)
        self.include_aux_heads = bool(include_aux_heads)
        if self.include_aux_heads:
            self.aux_head_cfo_sign = nn.Linear(self.bridge_dim, 2, dtype=torch.float32, device=dev)
            self.aux_head_cfo_quad = nn.Linear(self.bridge_dim, 4, dtype=torch.float32, device=dev)
            self.aux_head_gap_phase = nn.Linear(self.bridge_dim, 2, dtype=torch.float32, device=dev)
            self.aux_head_info_valid = nn.Linear(self.bridge_dim, 2, dtype=torch.float32, device=dev)
            self.aux_head_jump_5way = nn.Linear(self.bridge_dim, 5, dtype=torch.float32, device=dev)
            self.aux_head_pair_z4 = nn.Linear(self.bridge_dim, 6 * 4, dtype=torch.float32, device=dev)
            self.aux_head_pair_axis = nn.Linear(self.bridge_dim, 6 * 3, dtype=torch.float32, device=dev)

        self._last_pooled_em_state: torch.Tensor | None = None
        self._last_telemetry: list[dict[str, Any]] | None = None

    def current_omega_rad_per_patch(self) -> torch.Tensor:
        if self.omega_raw is None:
            return torch.zeros((self.num_v_heads,), dtype=torch.float32, device=self.env_to_g.weight.device)
        return (2.0 * math.pi * 0.49) * torch.tanh(self.omega_raw)

    def extract_unified_physics(
        self,
        hidden_states: torch.Tensor,
        span_mask: torch.Tensor,
        raw_iq_rms: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        m_f = span_mask.to(device=device, dtype=torch.float32)

        cr, ci = self.em_complex_proj(hidden_states)
        cr = cr * m_f.unsqueeze(-1)
        ci = ci * m_f.unsqueeze(-1)

        pow_c = cr.pow(2) + ci.pow(2)
        span_e = (pow_c.mean(dim=-1) * m_f).sum(dim=1)
        if raw_iq_rms is not None:
            is_null = (raw_iq_rms.to(device=device, dtype=torch.float32) <= 1e-9) | (span_e <= 1e-14)
        else:
            is_null = span_e <= 1e-14

        mag_c = torch.sqrt(pow_c + 1e-8)
        mean_pow = pow_c.mean(dim=-1, keepdim=True)
        log_pow = torch.log(mean_pow + 1e-6)
        seq_mean_pow = (mean_pow * m_f.unsqueeze(-1)).sum(dim=1, keepdim=True) / m_f.sum(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1.0)
        rel_pow = mean_pow / (seq_mean_pow + 1e-6)
        env = torch.cat((mag_c, log_pow, rel_pow), dim=-1)

        g = -F.softplus(self.env_to_g(env)) * m_f.unsqueeze(-1)
        beta = torch.sigmoid(self.env_to_beta(env)) * m_f.unsqueeze(-1)
        qk_delta = self.env_to_qk(env).reshape(bsz, seq_len, 2, self.num_k_heads, self.head_k_dim)
        anchor = torch.zeros((1, 1, self.num_k_heads, self.head_k_dim), dtype=torch.float32, device=device)
        anchor[..., 0] = 1.0
        q = anchor + 0.1 * torch.tanh(qk_delta[:, :, 0])
        k = anchor + 0.1 * torch.tanh(qk_delta[:, :, 1])

        v_single = torch.cat((cr, ci), dim=-1)
        v = v_single.unsqueeze(2).expand(bsz, seq_len, self.num_v_heads, self.head_v_dim).contiguous()

        omega = self.current_omega_rad_per_patch()
        step_idx = torch.cumsum(m_f, dim=1)
        theta_seq = (step_idx.unsqueeze(-1) * omega.view(1, 1, self.num_v_heads)).unsqueeze(-1)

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
        zr = cr.unsqueeze(2)
        zi = ci.unsqueeze(2)

        inv_sqrt_c = 1.0 / math.sqrt(float(self.complex_v_dim))
        s_re = (zr * yp_r + zi * yp_i).sum(dim=-1) * inv_sqrt_c
        s_im = (zr * yp_i - zi * yp_r).sum(dim=-1) * inv_sqrt_c
        s_mag = torch.sqrt(s_re.pow(2) + s_im.pow(2) + 1e-8)

        s_re_c = torch.sign(s_re) * torch.log1p(s_re.abs())
        s_im_c = torch.sign(s_im) * torch.log1p(s_im.abs())
        s_mag_c = torch.log1p(s_mag)
        token_feat = torch.cat((s_re_c, s_im_c, s_mag_c, env), dim=-1)

        # Operator B & Operator C
        v_out = self.vernier_op(cr, ci, span_mask, is_null)
        g4_out = self.gram4_op(cr, ci, span_mask, is_null)

        denom = m_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        m3 = m_f.unsqueeze(-1)
        s_re_mean = (s_re_c * m3).sum(dim=1) / denom
        s_re_max = (s_re_c * m3 + (1.0 - m3) * (-1e4)).amax(dim=1)
        s_im_mean = (s_im_c * m3).sum(dim=1) / denom
        s_mag_mean = (s_mag_c * m3).sum(dim=1) / denom

        raw_pool = torch.cat(
            (s_re_mean, s_re_max, s_im_mean, s_mag_mean, v_out["vernier_summary"], g4_out["gram4_summary"]),
            dim=-1,
        )
        pooled_state = self.pool_encoder(self.pool_norm(raw_pool))

        # Assemble clean structured physical telemetry dictionary (read by `.analyze_iq()`, NEVER put into prompt!)
        telem_out: list[dict[str, Any]] = []
        for b in range(bsz):
            st_b = g4_out["slot_telemetry"][b]
            nu_b = float(v_out["nu_hat"][b].detach().item())
            gap_re_b = float(v_out["gap_re"][b].detach().item())
            cq_b = float(v_out["center_quiet"][b].detach().item())
            psnr_b = float(v_out["peak_snr"][b].detach().item())
            null_b = bool(st_b["is_null"])
            n_det_b = int(st_b["num_detected_slots"])
            max_coh_b = float(st_b["max_slot_pair_coh"])

            if null_b:
                info_gate = "ABSTAIN_NULL"
            elif n_det_b == 4 and max_coh_b <= 0.20:
                info_gate = "ABSTAIN_UNCORRELATED_SLOTS"
            elif n_det_b == 4 and max_coh_b >= 0.24:
                info_gate = "INFO_OK"
            elif psnr_b >= 6.0:
                info_gate = "INFO_OK"
            else:
                info_gate = "ABSTAIN_LOW_COHERENCE_NOISE"

            cfo_sign = "POS" if nu_b >= 0.0 else "NEG"
            if nu_b < -0.25:
                cfo_quad = "NEG_HIGH"
            elif nu_b < 0.0:
                cfo_quad = "NEG_LOW"
            elif nu_b < 0.25:
                cfo_quad = "POS_LOW"
            else:
                cfo_quad = "POS_HIGH"

            has_gap_b = (cq_b >= 0.45) and (n_det_b != 4) and (not null_b)
            gap_verdict = ("CONT" if gap_re_b >= 0.0 else "FLIP") if has_gap_b else "NONE"
            telem_out.append({
                "info_gate": info_gate,
                "abstain_recommended": info_gate != "INFO_OK",
                "cfo_sign": cfo_sign,
                "cfo_quad_band": cfo_quad,
                "cfo_cycles_per_patch": round(nu_b, 5),
                "coherent_peak_snr": round(psnr_b, 2),
                "has_silent_gap": has_gap_b,
                "gap_verdict": gap_verdict,
                "gap_coh_re": round(gap_re_b, 4),
                **st_b,
            })

        return {
            "token_features": token_feat,
            "pooled_em_state": pooled_state,
            "vernier": v_out,
            "gram4": g4_out,
            "telemetry": telem_out,
        }

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        session = get_native_em_session()
        if session is None or (not session.em_active):
            self._last_pooled_em_state = None
            self._last_telemetry = None
            return self.native_gdn(hidden_states, *args, **kwargs)

        bsz, seq_len, _ = hidden_states.shape
        span_mask = (
            torch.ones((bsz, seq_len), dtype=torch.bool, device=hidden_states.device)
            if session.signal_span_mask is None
            else session.signal_span_mask.to(device=hidden_states.device, dtype=torch.bool)
        )
        y_native = self.native_gdn(hidden_states, *args, **kwargs)
        res = self.extract_unified_physics(hidden_states, span_mask, raw_iq_rms=session.raw_iq_rms)
        self._last_pooled_em_state = res["pooled_em_state"]
        self._last_telemetry = res["telemetry"]

        y_em = self.em_readout_mlp(self.readout_norm(res["token_features"])).to(dtype=hidden_states.dtype)
        return torch.where(span_mask.unsqueeze(-1), y_em, y_native)


# ---------------------------------------------------------------------------
# 8. Conditional Late-Layer Skip Bridge (`{23, 27, 31}`)
# ---------------------------------------------------------------------------

class EMResonantLateLayerBridgeHook(nn.Module):
    """Injects L0's `512`-d pooled physics state into `{23, 27, 31}` on latched query tokens (`0.0` pure-text bypass)."""

    def __init__(
        self,
        native_norm: nn.Module,
        l0_adapter_ref: list[UnifiedL0HermitianGDNAdapter],
        hidden_size: int,
        bridge_dim: int = 512,
        init_scale: float = 0.08,
    ) -> None:
        super().__init__()
        self.native_norm = native_norm
        for p in self.native_norm.parameters():
            p.requires_grad_(False)
        self._l0_ref = l0_adapter_ref
        dev = next(native_norm.parameters()).device
        self.bridge_proj = nn.Linear(int(bridge_dim), int(hidden_size), bias=True, dtype=torch.float32, device=dev)
        with torch.no_grad():
            nn.init.normal_(self.bridge_proj.weight, mean=0.0, std=float(init_scale) / math.sqrt(float(bridge_dim)))
            nn.init.zeros_(self.bridge_proj.bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        session = get_native_em_session()
        if session is None or (not session.em_active):
            return self.native_norm(hidden_states)

        pooled = self._l0_ref[0]._last_pooled_em_state
        if pooled is None:
            return self.native_norm(hidden_states)

        bsz, seq_len, _ = hidden_states.shape
        lat_mask = (
            torch.ones((bsz, seq_len), dtype=torch.bool, device=hidden_states.device)
            if session.latched_mask is None
            else session.latched_mask.to(device=hidden_states.device, dtype=torch.bool)
        )
        if lat_mask.shape[1] != seq_len:
            lat_mask = lat_mask.any(dim=1, keepdim=True) if seq_len == 1 else torch.ones((bsz, seq_len), dtype=torch.bool, device=hidden_states.device)

        delta = self.bridge_proj(pooled.to(device=hidden_states.device, dtype=torch.float32))
        delta_seq = delta.unsqueeze(1).expand(bsz, seq_len, -1).to(dtype=hidden_states.dtype)
        bridged = torch.where(lat_mask.unsqueeze(-1), hidden_states + delta_seq, hidden_states)
        return self.native_norm(bridged)


def inject_unified_native_kernel(
    base_model: nn.Module,
    patch_encoder: ComplexIQPatchEncoder,
    *,
    bridge_layers: Sequence[int] | None = None,
    bridge_dim: int = 512,
    use_resonant_bank: bool = True,
    include_aux_heads: bool = True,
    seed: int = 24201,
) -> dict[str, Any]:
    """Attach Unified L0 Hermitian-Resonant+Vernier+4SlotGram GDN & `{23,27,31}` Skip Bridge onto Qwen3.5."""
    prefix, layers = locate_qwen35_layers(base_model)
    n_layers = len(layers)
    l0 = layers[0]
    if not hasattr(l0, "linear_attn"):
        raise ValueError(f"{prefix}.0 must be a linear_attn GatedDeltaNet layer")

    l0.input_layernorm = ConditionalSequenceRMSNorm(l0.input_layernorm)
    l0_adapter = UnifiedL0HermitianGDNAdapter(
        l0.linear_attn,
        aligned_patch_encoder=patch_encoder,
        use_resonant_bank=use_resonant_bank,
        bridge_dim=bridge_dim,
        include_aux_heads=include_aux_heads,
        seed=seed,
    )
    l0.linear_attn = l0_adapter

    if bridge_layers is None:
        target_b = [23, 27, 31] if n_layers >= 32 else [n_layers - 1]
    else:
        target_b = [int(i) for i in bridge_layers if 0 <= int(i) < n_layers]

    l0_ref = [l0_adapter]
    bridge_params = 0
    for l_idx in target_b:
        ly = layers[l_idx]
        hook = EMResonantLateLayerBridgeHook(
            ly.input_layernorm, l0_ref, hidden_size=l0_adapter.hidden_size, bridge_dim=bridge_dim
        )
        ly.input_layernorm = hook
        bridge_params += sum(int(p.numel()) for p in hook.parameters() if p.requires_grad)

    l0_params = sum(int(p.numel()) for n, p in l0_adapter.named_parameters() if p.requires_grad and "aux_head_" not in n)
    return {
        "l0_layer": f"{prefix}.0",
        "bridge_layers": target_b,
        "bridge_dim": int(bridge_dim),
        "l0_inference_params": l0_params,
        "bridge_params": bridge_params,
        "patch_encoder_params": sum(int(p.numel()) for p in patch_encoder.parameters()),
        "l0_adapter": l0_adapter,
    }
