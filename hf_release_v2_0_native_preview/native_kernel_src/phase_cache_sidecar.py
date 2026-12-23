"""Stage 24A Phase Cache Sidecar & Fail-Closed Immutability / Frame Audit.

Directly implements Astra Section 2.8 cache safety requirements:
  - Tracks per-layer FP32 cumulative phase `theta` AND explicit coordinate frame
    (`"physical"` vs `"gauge"`) alongside native cache tensors (`keys`, `values`,
    `conv_states`, `recurrent_states`).
  - Supports `clone()`, `fork()`, `reorder_batch()`, `reset()`, `rollback()`, and
    full raw-byte SHA-256 verification across BOTH native cache AND phase sidecar.
  - Supports Strategy 2: one-shot `restore_physical_frame_inplace()` at EM signal-span end
    (`M_t = M_tilde_t R(-Theta_t)`, resetting `theta -> 0` and `coord_frame -> "physical"`)
    so subsequent autoregressive natural-language decoding runs purely on native cache.
  - Fail-closed assertions catch phase misalignment, dropped sidecar, parent-cache mutation
    after fork, and un-restored gauge state entering native text decode.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any, Literal, Sequence

import torch

CoordFrame = Literal["physical", "gauge"]


class PhaseCacheAuditError(RuntimeError):
    """Fail-closed exception raised on any phase-sidecar or cache-immutability violation."""


def rotate_pairs_torch(
    x: torch.Tensor,
    theta: torch.Tensor,
    *,
    layout: Literal["half_split", "adjacent"] = "half_split",
) -> torch.Tensor:
    """Apply exact block-diagonal SO(2) rotation R(theta) on the last dimension in FP32, preserving dtype."""
    orig_dtype = x.dtype
    xf = x.to(torch.float32)
    th = theta.to(device=x.device, dtype=torch.float32)
    d = xf.shape[-1]
    if d % 2 != 0:
        raise ValueError(f"Last dim must be even, got {d}")
    half = d // 2
    if th.ndim < xf.ndim:
        th = th.unsqueeze(-1)
    if th.shape[-1] == 1:
        th = th.expand(*xf.shape[:-1], half)
    elif th.shape[-1] != half:
        raise ValueError(f"theta last dim must be 1 or {half}, got {th.shape[-1]}")

    c = torch.cos(th)
    s = torch.sin(th)
    if layout == "half_split":
        u = xf[..., :half]
        v = xf[..., half:]
        out = torch.cat((u * c - v * s, u * s + v * c), dim=-1)
    elif layout == "adjacent":
        u = xf[..., 0::2]
        v = xf[..., 1::2]
        out = torch.stack((u * c - v * s, u * s + v * c), dim=-1).reshape_as(xf)
    else:
        raise ValueError(f"Unknown layout={layout!r}")
    return out.to(orig_dtype)


def rotate_state_right_torch(
    m_state: torch.Tensor,
    theta: torch.Tensor,
    *,
    layout: Literal["half_split", "adjacent"] = "half_split",
) -> torch.Tensor:
    """Compute M @ R(theta) where M is `[B, H_v, d_k, d_v]` and R acts on `d_v`."""
    th = theta.to(device=m_state.device, dtype=torch.float32)
    if th.ndim == 2:
        th = th.unsqueeze(-1)  # [B, H_v, 1]
    if th.ndim == 3:
        th = th.unsqueeze(-2)  # [B, H_v, 1, 1 or d_v/2]
    return rotate_pairs_torch(m_state, -th, layout=layout)


def _tensor_raw_bytes_sha256(t: torch.Tensor | None) -> str:
    if t is None:
        return "NONE"
    arr = t.detach().contiguous().cpu()
    # View as uint8 to hash exact bit pattern (works for bf16/fp16/fp32/fp64/int)
    raw = arr.view(torch.uint8).numpy().tobytes()
    h = hashlib.sha256()
    h.update(f"{tuple(arr.shape)}|{arr.dtype}|".encode("ascii"))
    h.update(raw)
    return h.hexdigest()


@dataclass
class HybridNativeCacheMock:
    """Minimal faithful stand-in for HuggingFace Qwen3_5 hybrid DynamicCache."""

    keys: dict[int, torch.Tensor] = field(default_factory=dict)
    values: dict[int, torch.Tensor] = field(default_factory=dict)
    conv_states: dict[int, torch.Tensor] = field(default_factory=dict)
    recurrent_states: dict[int, torch.Tensor] = field(default_factory=dict)
    cumulative_length_linear: int = 0

    def clone(self) -> "HybridNativeCacheMock":
        return HybridNativeCacheMock(
            keys={k: v.clone() for k, v in self.keys.items()},
            values={k: v.clone() for k, v in self.values.items()},
            conv_states={k: v.clone() for k, v in self.conv_states.items()},
            recurrent_states={k: v.clone() for k, v in self.recurrent_states.items()},
            cumulative_length_linear=int(self.cumulative_length_linear),
        )

    def reorder_batch(self, beam_idx: torch.Tensor) -> None:
        idx = beam_idx.to(dtype=torch.long)
        for store in (self.keys, self.values, self.conv_states, self.recurrent_states):
            for k in list(store.keys()):
                store[k] = store[k].index_select(0, idx.to(store[k].device)).contiguous()


@dataclass
class Stage24PhaseCacheSidecar:
    """Sidecar tracking per-GDN-layer FP32 phase state and coordinate frame."""

    phase_theta: dict[int, torch.Tensor] = field(default_factory=dict)       # layer_idx -> [B, H_v, 1 or d_v/2] FP32
    coord_frame: dict[int, CoordFrame] = field(default_factory=dict)         # layer_idx -> "physical" | "gauge"
    latched_batch: torch.Tensor | None = None                                # [B] bool
    version_tag: str = "s24a_phase_sidecar_v1"

    def ensure_layer(
        self,
        layer_idx: int,
        *,
        batch_size: int,
        num_v_heads: int,
        phase_dim: int = 1,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        if layer_idx not in self.phase_theta:
            self.phase_theta[layer_idx] = torch.zeros(
                (batch_size, num_v_heads, phase_dim), dtype=torch.float32, device=device
            )
            self.coord_frame[layer_idx] = "physical"
        return self.phase_theta[layer_idx]

    def clone(self) -> "Stage24PhaseCacheSidecar":
        return Stage24PhaseCacheSidecar(
            phase_theta={k: v.clone() for k, v in self.phase_theta.items()},
            coord_frame=dict(self.coord_frame),
            latched_batch=None if self.latched_batch is None else self.latched_batch.clone(),
            version_tag=self.version_tag,
        )

    def reorder_batch(self, beam_idx: torch.Tensor) -> None:
        idx = beam_idx.to(dtype=torch.long)
        for k in list(self.phase_theta.keys()):
            self.phase_theta[k] = self.phase_theta[k].index_select(0, idx.to(self.phase_theta[k].device)).contiguous()
        if self.latched_batch is not None:
            self.latched_batch = self.latched_batch.index_select(0, idx.to(self.latched_batch.device)).contiguous()

    def reset(self) -> None:
        self.phase_theta.clear()
        self.coord_frame.clear()
        self.latched_batch = None

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(self.version_tag.encode("ascii"))
        h.update(_tensor_raw_bytes_sha256(self.latched_batch).encode("ascii"))
        for k in sorted(set(self.phase_theta.keys()) | set(self.coord_frame.keys())):
            frame = self.coord_frame.get(k, "MISSING")
            th_hash = _tensor_raw_bytes_sha256(self.phase_theta.get(k))
            h.update(f"|L{k}:{frame}:{th_hash}".encode("ascii"))
        return h.hexdigest()


@dataclass
class Stage24CacheBundle:
    """Unified atomic container for native Qwen3.5 cache + Stage 24A phase sidecar."""

    native: Any
    sidecar: Stage24PhaseCacheSidecar = field(default_factory=Stage24PhaseCacheSidecar)

    def clone(self) -> "Stage24CacheBundle":
        return Stage24CacheBundle(native=self.native.clone(), sidecar=self.sidecar.clone())

    def fork(self) -> "Stage24CacheBundle":
        """Create an isolated child branch; parent must remain bit-exact immutable."""
        return self.clone()

    def reorder_batch(self, beam_idx: torch.Tensor) -> None:
        self.native.reorder_batch(beam_idx)
        self.sidecar.reorder_batch(beam_idx)

    def reset(self) -> None:
        for store_name in ("keys", "values", "conv_states", "recurrent_states"):
            store = getattr(self.native, store_name, None)
            if isinstance(store, dict):
                store.clear()
        if hasattr(self.native, "cumulative_length_linear"):
            self.native.cumulative_length_linear = 0
        self.sidecar.reset()

    def snapshot(self) -> "Stage24CacheBundle":
        return self.clone()

    def rollback(self, snap: "Stage24CacheBundle") -> None:
        restored = snap.clone()
        self.native = restored.native
        self.sidecar = restored.sidecar

    def restore_physical_frame_inplace(
        self,
        layer_indices: Sequence[int] | None = None,
        *,
        layout: Literal["half_split", "adjacent"] = "half_split",
    ) -> None:
        """One-shot conversion M_t = M_tilde_t R(-Theta_t) at EM span end, zeroing Theta_t."""
        rec_store = getattr(self.native, "recurrent_states")
        targets = sorted(self.sidecar.phase_theta.keys()) if layer_indices is None else list(layer_indices)
        for l_idx in targets:
            frame = self.sidecar.coord_frame.get(l_idx, "physical")
            if frame == "physical":
                continue
            if l_idx not in rec_store:
                raise PhaseCacheAuditError(f"Layer {l_idx} marked gauge frame but missing recurrent_state")
            if l_idx not in self.sidecar.phase_theta:
                raise PhaseCacheAuditError(f"Layer {l_idx} marked gauge frame but missing phase_theta sidecar")
            th = self.sidecar.phase_theta[l_idx]
            m_tilde = rec_store[l_idx]
            rec_store[l_idx] = rotate_state_right_torch(m_tilde, -th, layout=layout).contiguous()
            self.sidecar.phase_theta[l_idx] = torch.zeros_like(th)
            self.sidecar.coord_frame[l_idx] = "physical"

    def audit_integrity(
        self,
        *,
        require_physical_frame: bool = False,
        expected_layers: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Fail-closed audit checking native cache + phase sidecar consistency."""
        rec_store = getattr(self.native, "recurrent_states", {})
        if expected_layers is not None:
            for l_idx in expected_layers:
                if l_idx not in self.sidecar.phase_theta:
                    raise PhaseCacheAuditError(f"Missing phase_theta sidecar for expected layer {l_idx}")
                if l_idx not in self.sidecar.coord_frame:
                    raise PhaseCacheAuditError(f"Missing coord_frame metadata for expected layer {l_idx}")

        for l_idx, th in self.sidecar.phase_theta.items():
            if th.dtype != torch.float32:
                raise PhaseCacheAuditError(f"Layer {l_idx} phase_theta must be FP32, got {th.dtype}")
            if not bool(torch.isfinite(th).all().item()):
                raise PhaseCacheAuditError(f"Layer {l_idx} phase_theta contains non-finite values")
            frame = self.sidecar.coord_frame.get(l_idx)
            if frame not in ("physical", "gauge"):
                raise PhaseCacheAuditError(f"Layer {l_idx} invalid coord_frame={frame!r}")
            if l_idx in rec_store:
                rec = rec_store[l_idx]
                if rec.shape[0] != th.shape[0] or rec.shape[1] != th.shape[1]:
                    raise PhaseCacheAuditError(
                        f"Layer {l_idx} batch/head mismatch: recurrent={tuple(rec.shape)} vs phase={tuple(th.shape)}"
                    )
            if frame == "physical" and float(th.abs().max().item()) > 0.0:
                raise PhaseCacheAuditError(
                    f"Layer {l_idx} claims physical frame but phase_theta is nonzero (max={float(th.abs().max().item()):.3e})"
                )
            if require_physical_frame and frame != "physical":
                raise PhaseCacheAuditError(
                    f"Layer {l_idx} still in gauge frame when physical frame is required for native text decode"
                )

        return {
            "ok": True,
            "full_sha256": self.full_fingerprint(),
            "sidecar_sha256": self.sidecar.fingerprint(),
            "frames": dict(self.sidecar.coord_frame),
        }

    def full_fingerprint(self) -> str:
        """Exact raw-byte SHA-256 across ALL native cache stores AND phase sidecar."""
        h = hashlib.sha256()
        h.update(f"cum_lin={getattr(self.native, 'cumulative_length_linear', -1)}".encode("ascii"))
        for store_name in ("keys", "values", "conv_states", "recurrent_states"):
            store = getattr(self.native, store_name, {})
            h.update(f"|{store_name}:".encode("ascii"))
            for k in sorted(store.keys()):
                h.update(f"{k}={_tensor_raw_bytes_sha256(store[k])};".encode("ascii"))
        h.update(f"|sidecar={self.sidecar.fingerprint()}".encode("ascii"))
        return h.hexdigest()
