"""Stage 24A Complex-Linear U(1)-Equivariant IQ Patch Encoder.

Maps raw 8,192 complex baseband samples -> 256 continuous patches of 32 complex samples ->
256 tokens in R^{2560} via a complex linear matrix E = A + i B in C^{1280 x 32} (81,920 params):

    [u_t; v_t] = [[A, -B], [B, A]] @ [I_t; Q_t],   E(e^{i phi} x_t) == e^{i phi} E(x_t).

Initialized as a frozen-scale complex isometry (E^H E = scale^2 * I_{32}) so zero raw patch
information is lost at step 0, and preserves absolute power / silence without per-patch RMS erasure.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class ComplexIQPatchEncoder(nn.Module):
    """Exact U(1)-equivariant complex linear patch encoder (`81,920` FP32 params for 32->1280)."""

    def __init__(
        self,
        *,
        patch_len: int = 32,
        hidden_size: int = 2560,
        global_rms_scale: float = 1.0,
        target_token_rms: float = 0.04,
        seed: int = 24001,
    ) -> None:
        super().__init__()
        if hidden_size % 2 != 0:
            raise ValueError(f"hidden_size must be even, got {hidden_size}")
        if patch_len <= 0:
            raise ValueError(f"patch_len must be > 0, got {patch_len}")
        if global_rms_scale <= 0.0:
            raise ValueError(f"global_rms_scale must be > 0, got {global_rms_scale}")

        self.patch_len = int(patch_len)
        self.hidden_size = int(hidden_size)
        self.complex_out_dim = self.hidden_size // 2
        self.register_buffer("global_rms_scale", torch.tensor(float(global_rms_scale), dtype=torch.float32))

        # Initialize E = A + iB as an exact complex isometry (E^H E = target_gain^2 * I_{patch_len})
        # so step-0 patch embedding is lossless (full column rank) and matches Qwen embedding RMS scale.
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        raw_re = torch.randn((self.complex_out_dim, self.patch_len), generator=gen, dtype=torch.float64)
        raw_im = torch.randn((self.complex_out_dim, self.patch_len), generator=gen, dtype=torch.float64)
        z = torch.complex(raw_re, raw_im)
        q_mat, _ = torch.linalg.qr(z, mode="reduced")  # (1280, 32), Q^H Q = I_32
        # If input patch has RMS ~ 1 per real/imag component => ||x||_2^2 ~ 2 * patch_len;
        # output RMS^2 = ||E x||_2^2 / hidden_size = gain^2 * (2 * patch_len) / hidden_size.
        gain = float(target_token_rms) * math.sqrt(float(self.hidden_size) / float(2 * self.patch_len))
        q_scaled = q_mat * gain

        self.weight_re = nn.Parameter(q_scaled.real.to(torch.float32).contiguous())
        self.weight_im = nn.Parameter(q_scaled.imag.to(torch.float32).contiguous())

    def num_parameters(self) -> int:
        return int(self.weight_re.numel() + self.weight_im.numel())

    def forward(self, iq_samples: torch.Tensor) -> torch.Tensor:
        """Encode raw complex IQ into `[B, N_patches, hidden_size]` half-split `[Re; Im]` embeddings.

        Accepts:
          - complex tensor `[B, L]` or `[L]` (complex64 / complex128)
          - real tensor `[B, L, 2]` or `[L, 2]` (last axis = (I, Q))
        """
        squeeze_batch = False
        if torch.is_complex(iq_samples):
            x = iq_samples
            if x.ndim == 1:
                x = x.unsqueeze(0)
                squeeze_batch = True
            if x.ndim != 2:
                raise ValueError(f"Expected 1D/2D complex tensor, got {tuple(x.shape)}")
            re = x.real.to(dtype=self.weight_re.dtype)
            im = x.imag.to(dtype=self.weight_re.dtype)
        else:
            x = iq_samples
            if x.ndim == 2 and x.shape[-1] == 2:
                x = x.unsqueeze(0)
                squeeze_batch = True
            if x.ndim != 3 or x.shape[-1] != 2:
                raise ValueError(f"Expected [B, L, 2] real IQ tensor, got {tuple(x.shape)}")
            re = x[..., 0].to(dtype=self.weight_re.dtype)
            im = x[..., 1].to(dtype=self.weight_re.dtype)

        bsz, total_len = re.shape
        if total_len % self.patch_len != 0:
            raise ValueError(f"Sequence length {total_len} not divisible by patch_len={self.patch_len}")
        n_patches = total_len // self.patch_len

        inv_scale = 1.0 / self.global_rms_scale.to(device=re.device, dtype=re.dtype)
        re_p = re.reshape(bsz, n_patches, self.patch_len) * inv_scale
        im_p = im.reshape(bsz, n_patches, self.patch_len) * inv_scale

        # u = A I - B Q, v = B I + A Q
        u = torch.matmul(re_p, self.weight_re.t()) - torch.matmul(im_p, self.weight_im.t())
        v = torch.matmul(re_p, self.weight_im.t()) + torch.matmul(im_p, self.weight_re.t())
        out = torch.cat((u, v), dim=-1)
        return out.squeeze(0) if squeeze_batch else out
