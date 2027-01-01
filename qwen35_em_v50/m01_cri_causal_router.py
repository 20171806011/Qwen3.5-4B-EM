"""M01 v2.0 Depth-2 CRI Causal Localization & Subset Curvature Router.

Self-contained implementation of M01 v2.0 Track 4 (Theorem 4B bilinear LoRA
curvature bound) and Track 6 (Theorems 6A-6C subset curvature cap and
Cone-Restricted Irrepresentability (CRI) certificates) for Qwen3.5-4B-EM v5.0.

PyTorch is imported lazily only inside methods that inspect or differentiate
``torch.nn.Module`` instances so NumPy/SciPy-only callers never load ``torch``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
import sys
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

import numpy as np
from scipy import optimize

if TYPE_CHECKING:
    import torch
    import torch.nn as nn


_SOLVER_TOL = 1e-10
_DRIFT_SNAP_TOL = 1e-11

_LORA_PARAM_RE = re.compile(
    r"^(?P<prefix>.*?)(?:\.)?(?P<proj>[A-Za-z0-9_]+)\.lora_(?P<factor>A|B)(?:\..*)?$"
)
_L0_SLOT_ENC_RE = re.compile(r"^l0_adapter\.slot_tokenizer\.(?P<enc>enc_[A-Za-z0-9_]+)\.")
_L0_V30_ENC_RE = re.compile(
    r"^l0_adapter\.slot_tokenizer\.v30_tokenizer\.(?P<enc>enc_[A-Za-z0-9_]+)\."
)
_L0_V22_ENC_RE = re.compile(
    r"^l0_adapter\.slot_tokenizer\.v30_tokenizer\.v22_tokenizer\.(?P<enc>enc_[A-Za-z0-9_]+)\."
)


@dataclass
class CRIRouterConfig:
    """Configuration for M01 v2.0 CRI causal routing and curvature regularization."""

    curvature_cap: float = 0.5
    cri_threshold: float = 1.0
    l_eff_gw: float = 1.0
    l_eff_lw: float = 0.5
    tau_reg: float = 0.05
    group_sparsity_weight: float = 1e-3
    curvature_penalty_weight: float = 1e-2
    top_k_active_groups: int | None = None

    def __post_init__(self) -> None:
        if self.curvature_cap < 0.0:
            raise ValueError(f"curvature_cap must be non-negative, got {self.curvature_cap}")
        if self.cri_threshold <= 0.0:
            raise ValueError(f"cri_threshold must be strictly positive, got {self.cri_threshold}")
        if self.l_eff_gw < 0.0 or self.l_eff_lw < 0.0:
            raise ValueError("l_eff_gw and l_eff_lw must be non-negative")
        if self.tau_reg < 0.0:
            raise ValueError(f"tau_reg must be non-negative, got {self.tau_reg}")
        if self.group_sparsity_weight < 0.0 or self.curvature_penalty_weight < 0.0:
            raise ValueError("regularizer weights must be non-negative")
        if self.top_k_active_groups is not None and self.top_k_active_groups <= 0:
            raise ValueError("top_k_active_groups must be positive when specified")


@dataclass
class CRILocalizationAudit:
    """Serializable audit summary of EM group causal ranking and CRI certificates."""

    group_names: tuple[str, ...]
    group_scores: dict[str, float]
    ranked_groups: list[str]
    selected_support: list[int]
    cri_ratio: float
    cri_satisfied: bool
    superposition_detected: bool
    subset_curvature_cap_sound: float
    bilinear_lora_l_eff: float
    nl_zero_drift_norm: float

    def to_dict(self) -> dict[str, Any]:
        """Return a strictly JSON-serializable dictionary representation."""
        return {
            "group_names": list(self.group_names),
            "group_scores": {str(k): float(v) for k, v in self.group_scores.items()},
            "ranked_groups": [str(g) for g in self.ranked_groups],
            "selected_support": [int(idx) for idx in self.selected_support],
            "cri_ratio": float(self.cri_ratio),
            "cri_satisfied": bool(self.cri_satisfied),
            "superposition_detected": bool(self.superposition_detected),
            "subset_curvature_cap_sound": float(self.subset_curvature_cap_sound),
            "bilinear_lora_l_eff": float(self.bilinear_lora_l_eff),
            "nl_zero_drift_norm": float(self.nl_zero_drift_norm),
        }


def _to_numpy_float(arr: Any) -> np.ndarray:
    """Convert NumPy-like or already-loaded Tensor inputs to float64 NumPy array without importing torch."""
    if isinstance(arr, np.ndarray):
        return np.asarray(arr, dtype=np.float64)
    if "torch" in sys.modules:
        torch_mod = sys.modules["torch"]
        if isinstance(arr, torch_mod.Tensor):
            return arr.detach().to(dtype=torch_mod.float64).cpu().numpy()
    if hasattr(arr, "detach") and hasattr(arr, "cpu") and hasattr(arr, "numpy"):
        return np.asarray(arr.detach().cpu().numpy(), dtype=np.float64)
    return np.asarray(arr, dtype=np.float64)


def _orthonormal_nullspace_basis(
    J_NL: np.ndarray | None,
    dim: int,
    tol: float = _SOLVER_TOL,
) -> np.ndarray:
    """Compute an orthonormal basis V for ker(J_NL) in R^{dim} via SVD."""
    if dim < 0:
        raise ValueError(f"dim must be non-negative, got {dim}")
    if J_NL is None:
        return np.eye(dim, dtype=np.float64)

    J_arr = np.asarray(J_NL, dtype=np.float64)
    if J_arr.size == 0:
        return np.eye(dim, dtype=np.float64)
    if J_arr.ndim == 1:
        J_arr = J_arr.reshape(1, -1)
    if J_arr.ndim != 2 or J_arr.shape[1] != dim:
        raise ValueError(f"J_NL must have {dim} columns, got shape {J_arr.shape}")
    if dim == 0:
        return np.zeros((0, 0), dtype=np.float64)

    _, singular_values, vt = np.linalg.svd(J_arr, full_matrices=True)
    s_max = float(singular_values[0]) if singular_values.size > 0 else 0.0
    cutoff = tol * max(1.0, s_max)
    rank = int(np.sum(singular_values > cutoff))
    return vt[rank:, :].T.copy()


def _validate_and_normalize_groups(
    groups: Sequence[Sequence[int]],
    p_tot: int,
) -> list[np.ndarray]:
    """Validate that `groups` forms a partition of {0, ..., p_tot - 1}."""
    if not isinstance(groups, (list, tuple)) or len(groups) == 0:
        raise ValueError("groups must be a non-empty sequence of index arrays/lists")
    seen = np.zeros(p_tot, dtype=bool)
    parsed: list[np.ndarray] = []
    total_count = 0
    for g_idx, grp in enumerate(groups):
        arr = np.asarray(list(grp), dtype=int).reshape(-1)
        if arr.size == 0:
            raise ValueError(f"Group {g_idx} is empty")
        if np.any(arr < 0) or np.any(arr >= p_tot):
            raise ValueError(f"Group {g_idx} contains out-of-range index for p_tot={p_tot}")
        if np.any(seen[arr]):
            raise ValueError(f"Group {g_idx} overlaps with an earlier group")
        if np.unique(arr).size != arr.size:
            raise ValueError(f"Group {g_idx} contains duplicate indices")
        seen[arr] = True
        total_count += int(arr.size)
        parsed.append(arr)
    if total_count != p_tot or not bool(np.all(seen)):
        raise ValueError("groups must partition all indices {0, ..., p_tot - 1}")
    return parsed


def _parse_matrices(
    g_target: Any,
    J_keep: Any,
    J_NL: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse and validate g_target (p_tot,), J_keep (m_prot, p_tot), J_NL (m_NL, p_tot)."""
    g_arr = _to_numpy_float(g_target).reshape(-1)
    p_tot = int(g_arr.shape[0])
    if p_tot == 0:
        raise ValueError("g_target must be non-empty")
    if not np.all(np.isfinite(g_arr)):
        raise ValueError("g_target contains non-finite values")

    if J_keep is None:
        A_arr = np.zeros((0, p_tot), dtype=np.float64)
    else:
        A_arr = _to_numpy_float(J_keep)
        if A_arr.size == 0:
            A_arr = np.zeros((0, p_tot), dtype=np.float64)
        elif A_arr.ndim == 1:
            if A_arr.shape[0] != p_tot:
                raise ValueError(f"1D J_keep length {A_arr.shape[0]} != p_tot={p_tot}")
            A_arr = A_arr.reshape(1, p_tot)
        elif A_arr.ndim != 2 or A_arr.shape[1] != p_tot:
            raise ValueError(f"J_keep must have {p_tot} columns, got shape {A_arr.shape}")
    if not np.all(np.isfinite(A_arr)):
        raise ValueError("J_keep contains non-finite values")

    if J_NL is None:
        N_arr = np.zeros((0, p_tot), dtype=np.float64)
    else:
        N_arr = _to_numpy_float(J_NL)
        if N_arr.size == 0:
            N_arr = np.zeros((0, p_tot), dtype=np.float64)
        elif N_arr.ndim == 1:
            if N_arr.shape[0] != p_tot:
                raise ValueError(f"1D J_NL length {N_arr.shape[0]} != p_tot={p_tot}")
            N_arr = N_arr.reshape(1, p_tot)
        elif N_arr.ndim != 2 or N_arr.shape[1] != p_tot:
            raise ValueError(f"J_NL must have {p_tot} columns, got shape {N_arr.shape}")
    if not np.all(np.isfinite(N_arr)):
        raise ValueError("J_NL contains non-finite values")

    return g_arr, A_arr, N_arr


def _extract_subset_system(
    g_arr: np.ndarray,
    A_arr: np.ndarray,
    N_arr: np.ndarray,
    parsed_groups: list[np.ndarray],
    candidate_subset: Iterable[int],
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Restrict (g_target, J_keep, J_NL) to E_S and compute orthonormal basis Q_S of V_S."""
    G_grp = len(parsed_groups)
    subset_ids = sorted({int(j) for j in candidate_subset})
    for j in subset_ids:
        if j < 0 or j >= G_grp:
            raise ValueError(f"Group index {j} out of bounds [0, {G_grp - 1}]")

    if len(subset_ids) == 0:
        idx_S = np.zeros(0, dtype=int)
    else:
        idx_S = np.concatenate([parsed_groups[j] for j in subset_ids])

    d_S = int(idx_S.size)
    g_S = g_arr[idx_S]
    A_S = A_arr[:, idx_S]
    N_S = N_arr[:, idx_S]

    if d_S == 0:
        Q_S = np.zeros((0, 0), dtype=np.float64)
    elif N_S.shape[0] == 0:
        Q_S = np.eye(d_S, dtype=np.float64)
    else:
        Q_S = _orthonormal_nullspace_basis(N_S, d_S)
    return subset_ids, idx_S, g_S, A_S, N_S, Q_S


def _solve_linear_farkas_lp(
    g_S: np.ndarray,
    A_S: np.ndarray,
    N_S: np.ndarray,
    Q_S: np.ndarray,
) -> tuple[bool, np.ndarray, np.ndarray, float]:
    """Solve Q_S^T g_S + (A_S Q_S)^T lam = 0, lam >= 0 via HiGHS LP (and NNLS fallback)."""
    d_S = int(g_S.shape[0])
    m_prot = int(A_S.shape[0])
    m_NL = int(N_S.shape[0])
    r_S = int(Q_S.shape[1])

    if d_S == 0 or r_S == 0:
        lam = np.zeros(m_prot, dtype=np.float64)
        if d_S > 0 and m_NL > 0:
            nu, _, _, _ = np.linalg.lstsq(N_S.T, -g_S, rcond=None)
        else:
            nu = np.zeros(m_NL, dtype=np.float64)
        res = g_S + (N_S.T @ nu if m_NL > 0 else 0.0)
        return True, lam, nu, float(np.linalg.norm(res))

    b0 = Q_S.T @ g_S
    if m_prot == 0:
        norm_b0 = float(np.linalg.norm(b0))
        lam = np.zeros(0, dtype=np.float64)
        if m_NL > 0:
            nu, _, _, _ = np.linalg.lstsq(N_S.T, -g_S, rcond=None)
        else:
            nu = np.zeros(0, dtype=np.float64)
        res = g_S + (N_S.T @ nu if m_NL > 0 else 0.0)
        return bool(norm_b0 <= 1e-11), lam, nu, float(np.linalg.norm(res))

    M_eq = (A_S @ Q_S).T
    c_obj = np.ones(m_prot, dtype=np.float64)
    lp_res = optimize.linprog(
        c=c_obj,
        A_eq=M_eq,
        b_eq=-b0,
        bounds=[(0.0, None)] * m_prot,
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )

    if lp_res.success and lp_res.x is not None:
        lam_lp = np.maximum(0.0, np.asarray(lp_res.x, dtype=np.float64))
        res_sub = b0 + M_eq @ lam_lp
        if float(np.linalg.norm(res_sub)) <= 1e-8 * max(1.0, float(np.linalg.norm(b0))):
            if m_NL > 0:
                nu_ls, _, _, _ = np.linalg.lstsq(N_S.T, -(g_S + A_S.T @ lam_lp), rcond=None)
            else:
                nu_ls = np.zeros(0, dtype=np.float64)
            full_res = g_S + A_S.T @ lam_lp + (N_S.T @ nu_ls if m_NL > 0 else 0.0)
            return True, lam_lp, nu_ls, float(np.linalg.norm(full_res))

    lam_nnls, _ = optimize.nnls(M_eq, -b0)
    if m_NL > 0:
        nu_ls, _, _, _ = np.linalg.lstsq(N_S.T, -(g_S + A_S.T @ lam_nnls), rcond=None)
    else:
        nu_ls = np.zeros(0, dtype=np.float64)
    full_res = g_S + A_S.T @ lam_nnls + (N_S.T @ nu_ls if m_NL > 0 else 0.0)
    return False, lam_nnls, nu_ls, float(np.linalg.norm(full_res))


def _minimize_curvature_dual(
    g_S: np.ndarray,
    A_S: np.ndarray,
    Q_S: np.ndarray,
    L_eff: float,
    tau_reg: float,
    lam_lin: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Minimize convex perspective dual:
    phi(lam) = ||Q_S^T(g_S + A_S^T lam)||_2^2 / (2 * L_eff * (1 + 1^T lam)) + tau_reg * (1^T lam).
    """
    m_prot = int(A_S.shape[0])
    r_S = int(Q_S.shape[1])

    if r_S == 0:
        return 0.0, np.zeros(m_prot, dtype=np.float64)

    b0 = Q_S.T @ g_S
    if m_prot == 0:
        cap = float(np.dot(b0, b0) / (2.0 * L_eff))
        return cap, np.zeros(0, dtype=np.float64)

    M = A_S @ Q_S  # (m_prot, r_S)

    def val_and_grad(lam: np.ndarray) -> tuple[float, np.ndarray]:
        v = b0 + M.T @ lam
        v_norm2 = float(np.dot(v, v))
        s = 1.0 + float(np.sum(lam))
        denom = 2.0 * L_eff * s
        phi = v_norm2 / denom + tau_reg * float(np.sum(lam))
        grad = (M @ v) / (L_eff * s) - (v_norm2 / (2.0 * L_eff * s * s)) + tau_reg
        return float(phi), grad

    starts = [np.zeros(m_prot, dtype=np.float64)]
    if lam_lin is not None and lam_lin.size == m_prot:
        starts.append(np.maximum(0.0, lam_lin.copy()))
        starts.append(0.5 * np.maximum(0.0, lam_lin.copy()))

    best_val = float("inf")
    best_lam = starts[0].copy()
    bounds = [(0.0, None)] * m_prot

    for x0 in starts:
        v0, _ = val_and_grad(x0)
        if v0 < best_val:
            best_val = v0
            best_lam = x0.copy()
        res = optimize.minimize(
            val_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 2500, "maxcor": 20},
        )
        x_sol = np.maximum(0.0, np.asarray(res.x, dtype=np.float64))
        val_sol, _ = val_and_grad(x_sol)
        if val_sol < best_val:
            best_val = val_sol
            best_lam = x_sol

    return float(max(0.0, best_val)), best_lam


def compute_bilinear_lora_l_eff(
    lora_A: Any,
    lora_B: Any,
    dA: Any = None,
    dB: Any = None,
    g_w: float = 1.0,
    l_w: float = 0.5,
) -> float:
    """Compute Theorem 4B exact bilinear LoRA effective curvature bound L_eff^{joint}(r).

    Implements the exact bilinear bound 2 ||dB dA||_F <= ||du||_F^2 where
    ||du||_F^2 = ||dA||_F^2 + ||dB||_F^2, linear operator norm
    ||L_0||_{F->F} = sqrt(||B0||_2^2 + ||A0||_2^2), and
    L_eff^{joint}(r) = G_W + L_W * (||L_0||_{F->F} + r / 2)^2.
    """
    A0 = _to_numpy_float(lora_A)
    B0 = _to_numpy_float(lora_B)
    if A0.ndim != 2 or B0.ndim != 2:
        raise ValueError(f"lora_A and lora_B must be 2D matrices, got {A0.shape}, {B0.shape}")
    if A0.shape[0] != B0.shape[1]:
        raise ValueError(
            f"Rank mismatch: lora_A has shape {A0.shape}, lora_B has shape {B0.shape}"
        )
    gw_f = float(g_w)
    lw_f = float(l_w)
    if gw_f < 0.0 or lw_f < 0.0:
        raise ValueError(f"g_w and l_w must be non-negative, got g_w={gw_f}, l_w={lw_f}")

    A0_op = float(np.linalg.svd(A0, compute_uv=False)[0]) if A0.size > 0 else 0.0
    B0_op = float(np.linalg.svd(B0, compute_uv=False)[0]) if B0.size > 0 else 0.0
    l0_op = math.hypot(B0_op, A0_op)

    dA_arr = np.zeros_like(A0) if dA is None else _to_numpy_float(dA)
    dB_arr = np.zeros_like(B0) if dB is None else _to_numpy_float(dB)
    if dA_arr.shape != A0.shape or dB_arr.shape != B0.shape:
        raise ValueError(
            f"Perturbation shapes {dA_arr.shape}, {dB_arr.shape} must match "
            f"base shapes {A0.shape}, {B0.shape}"
        )

    du_sq = float(np.sum(dA_arr * dA_arr) + np.sum(dB_arr * dB_arr))
    r_joint = math.sqrt(max(0.0, du_sq))

    # Theorem 4B invariant: 2 ||dB dA||_F <= 2 ||dB||_F ||dA||_F <= ||dA||_F^2 + ||dB||_F^2
    if du_sq > 0.0:
        bilinear_lhs = 2.0 * float(np.linalg.norm(dB_arr @ dA_arr, ord="fro"))
        if bilinear_lhs > du_sq + 1e-10 * max(1.0, du_sq):
            raise AssertionError(
                f"Theorem 4B bilinear bound violated: 2||dB dA||_F={bilinear_lhs} > ||du||_F^2={du_sq}"
            )

    l_eff_joint = gw_f + lw_f * ((l0_op + 0.5 * r_joint) ** 2)
    return float(l_eff_joint)


def compute_subset_curvature_cap(
    g_target: Any,
    J_keep: Any,
    groups: Sequence[Sequence[int]],
    support: Iterable[int],
    L_eff: float,
    tau_reg: float,
    J_NL: Any = None,
) -> dict[str, Any]:
    """Compute Theorem 6B sharp subset curvature improvement cap Delta_max_sound(S).

    Minimizes the convex perspective dual:
        min_{lambda >= 0} ||Q_S^T (g_S + A_S^T lambda)||_2^2 / (2 L_eff (1 + 1^T lambda))
                          + tau_reg * (1^T lambda)
    using pure NumPy/SciPy L-BFGS-B initialized from a HiGHS linear Farkas LP.
    """
    L_eff_f = float(L_eff)
    tau_reg_f = float(tau_reg)
    if L_eff_f < 0.0:
        raise ValueError(f"L_eff must be non-negative, got {L_eff_f}")
    if tau_reg_f < 0.0:
        raise ValueError(f"tau_reg must be non-negative, got {tau_reg_f}")

    g_arr, A_arr, N_arr = _parse_matrices(g_target, J_keep, J_NL)
    parsed_groups = _validate_and_normalize_groups(groups, int(g_arr.shape[0]))
    subset_ids, _, g_S, A_S, N_S, Q_S = _extract_subset_system(
        g_arr, A_arr, N_arr, parsed_groups, support
    )

    is_forb_lin, lam_lin, nu_lin, dual_res_norm = _solve_linear_farkas_lp(g_S, A_S, N_S, Q_S)

    if L_eff_f > 0.0:
        cap_sound, lam_star = _minimize_curvature_dual(
            g_S,
            A_S,
            Q_S,
            L_eff_f,
            tau_reg_f,
            lam_lin=lam_lin if is_forb_lin else None,
        )
    else:
        if is_forb_lin:
            cap_sound = float(tau_reg_f * float(np.sum(lam_lin)))
            lam_star = lam_lin
        else:
            cap_sound = float("inf")
            lam_star = lam_lin

    return {
        "subset_curvature_cap_sound": float(cap_sound),
        "delta_max_sound": float(cap_sound),
        "lambda_star": lam_star,
        "nu_lin": nu_lin,
        "is_forbidden_linear": bool(is_forb_lin),
        "dual_residual_norm": float(dual_res_norm),
        "support": subset_ids,
        "nullspace_dim": int(Q_S.shape[1]),
    }


def evaluate_cri_and_curvature_cap(
    g_target: Any,
    J_keep: Any,
    groups: Sequence[Sequence[int]],
    delta_theta: Any,
    support: Iterable[int],
    L_eff: float,
    tau_reg: float,
    weights: Sequence[float] | None = None,
    J_NL: Any = None,
    act_tol: float = 1e-6,
) -> dict[str, Any]:
    """Compute Theorem 6B subset curvature cap and Theorem 6C KKT/CRI certificate."""
    cap_info = compute_subset_curvature_cap(
        g_target=g_target,
        J_keep=J_keep,
        groups=groups,
        support=support,
        L_eff=L_eff,
        tau_reg=tau_reg,
        J_NL=J_NL,
    )

    g_arr, A_arr, N_arr = _parse_matrices(g_target, J_keep, J_NL)
    p_tot = int(g_arr.shape[0])
    parsed_groups = _validate_and_normalize_groups(groups, p_tot)
    G_grp = len(parsed_groups)

    if weights is None:
        w_arr = np.ones(G_grp, dtype=np.float64)
    else:
        w_arr = _to_numpy_float(weights).reshape(-1)
        if w_arr.shape[0] != G_grp:
            raise ValueError(f"weights length {w_arr.shape[0]} != G_grp={G_grp}")
        if np.any(w_arr <= 0.0):
            raise ValueError("All group weights must be strictly positive")

    dtheta = _to_numpy_float(delta_theta).reshape(p_tot)
    if not np.all(np.isfinite(dtheta)):
        raise ValueError("delta_theta contains non-finite values")
    sup_list = sorted({int(j) for j in support})
    for j in sup_list:
        if j < 0 or j >= G_grp:
            raise ValueError(f"Support group index {j} out of bounds [0, {G_grp - 1}]")
    sup_set = set(sup_list)
    off_list = [j for j in range(G_grp) if j not in sup_set]

    L_eff_f = float(L_eff)
    tau_reg_f = float(tau_reg)

    if len(sup_list) == 0:
        return {
            **cap_info,
            "kkt_aligned": True,
            "alignment_residual": 0.0,
            "alpha_star": 1.0,
            "cri_lambda_star": np.zeros(A_arr.shape[0], dtype=np.float64),
            "nu_star": np.zeros(N_arr.shape[0], dtype=np.float64),
            "off_support_ratios": {j: 0.0 for j in off_list},
            "cri_ratio": 0.0,
            "cri_satisfied": True,
            "superposition_detected": False,
        }

    norm2 = float(np.dot(dtheta, dtheta))
    g_tilde = g_arr - L_eff_f * dtheta

    m_prot = int(A_arr.shape[0])
    m_NL = int(N_arr.shape[0])
    if m_prot > 0:
        keep_margins = (A_arr @ dtheta) - 0.5 * L_eff_f * norm2 + tau_reg_f
        J_keep_tilde = A_arr - L_eff_f * dtheta[None, :]
        active_prot = [i for i in range(m_prot) if keep_margins[i] <= act_tol]
    else:
        J_keep_tilde = np.zeros((0, p_tot), dtype=np.float64)
        active_prot = []

    on_idx = np.concatenate([parsed_groups[j] for j in sup_list])
    s_on_parts = []
    for j in sup_list:
        gj = dtheta[parsed_groups[j]]
        nj = float(np.linalg.norm(gj))
        if nj <= 1e-12:
            raise ValueError(f"Support group {j} has near-zero norm {nj:.3e}")
        s_on_parts.append(w_arr[j] * (gj / nj))
    s_on = np.concatenate(s_on_parts)

    n_act = len(active_prot)
    n_vars = 1 + n_act + m_NL
    cols = [g_tilde[on_idx]]
    for i in active_prot:
        cols.append(J_keep_tilde[i, on_idx])
    for i in range(m_NL):
        cols.append(N_arr[i, on_idx])
    E_on = np.column_stack(cols)

    full_cols = [g_tilde]
    for i in active_prot:
        full_cols.append(J_keep_tilde[i, :])
    for i in range(m_NL):
        full_cols.append(N_arr[i, :])
    M_full = np.column_stack(full_cols)

    bounds_x: list[tuple[float | None, float | None]] = (
        [(1e-10, None)] + [(0.0, None)] * n_act + [(None, None)] * m_NL
    )
    x_ls, _, _, _ = np.linalg.lstsq(E_on, s_on, rcond=None)
    x_init = x_ls.copy()
    x_init[0] = max(1e-6, float(x_init[0]))
    if n_act > 0:
        x_init[1 : 1 + n_act] = np.maximum(0.0, x_init[1 : 1 + n_act])

    def align_obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        r = E_on @ x - s_on
        return 0.5 * float(np.dot(r, r)), E_on.T @ r

    res_align = optimize.minimize(
        align_obj,
        x_init,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds_x,
        options={"ftol": 1e-15, "gtol": 1e-13, "maxiter": 2000},
    )
    x_feas = np.asarray(res_align.x, dtype=np.float64)
    align_res_norm = float(np.linalg.norm(E_on @ x_feas - s_on))
    kkt_aligned = bool(align_res_norm <= 1e-5 * max(1.0, float(np.linalg.norm(s_on))))

    if len(off_list) == 0:
        lam_full = np.zeros(m_prot, dtype=np.float64)
        for pos, i in enumerate(active_prot):
            lam_full[i] = max(0.0, float(x_feas[1 + pos]))
        nu_star = x_feas[1 + n_act :] if m_NL > 0 else np.zeros(0, dtype=np.float64)
        cri_sat = bool(kkt_aligned and x_feas[0] > 1e-9)
        return {
            **cap_info,
            "kkt_aligned": kkt_aligned,
            "alignment_residual": align_res_norm,
            "alpha_star": float(x_feas[0]),
            "cri_lambda_star": lam_full,
            "nu_star": nu_star,
            "off_support_ratios": {},
            "cri_ratio": 0.0,
            "cri_satisfied": cri_sat,
            "superposition_detected": not cri_sat,
        }

    if kkt_aligned:
        Z_null = _orthonormal_nullspace_basis(E_on, n_vars)
        r_null = int(Z_null.shape[1])
        if r_null > 0:
            q_init = M_full @ x_feas
            t_init = max(
                float(np.linalg.norm(q_init[parsed_groups[j]]) / w_arr[j]) for j in off_list
            )
            y0 = np.concatenate([np.zeros(r_null, dtype=np.float64), [t_init + 1e-4]])
            eps_s = 1e-18
            M_null = M_full @ Z_null

            def obj_min_t(y: np.ndarray) -> tuple[float, np.ndarray]:
                grad = np.zeros(r_null + 1, dtype=np.float64)
                grad[-1] = 1.0
                return float(y[-1]), grad

            cons: list[dict[str, Any]] = []
            n_nonneg = 1 + n_act
            Z_nonneg = Z_null[:n_nonneg, :]
            lb_nonneg = np.array([1e-10] + [0.0] * n_act, dtype=np.float64)
            x_nonneg0 = x_feas[:n_nonneg]
            cons.append(
                {
                    "type": "ineq",
                    "fun": lambda y, Z=Z_nonneg, x0=x_nonneg0, lb=lb_nonneg: (
                        x0 + Z @ y[:r_null] - lb
                    ),
                    "jac": lambda y, Z=Z_nonneg: np.hstack([Z, np.zeros((Z.shape[0], 1))]),
                }
            )
            for j in off_list:
                idx_j = parsed_groups[j]
                q0_j = q_init[idx_j]
                Mn_j = M_null[idx_j, :]
                wj = float(w_arr[j])

                def c_fun(
                    y: np.ndarray,
                    q0: np.ndarray = q0_j,
                    Mn: np.ndarray = Mn_j,
                    w: float = wj,
                ) -> float:
                    qj = q0 + Mn @ y[:r_null]
                    return float(y[-1] - np.sqrt(np.dot(qj, qj) + eps_s) / w)

                def c_jac(
                    y: np.ndarray,
                    q0: np.ndarray = q0_j,
                    Mn: np.ndarray = Mn_j,
                    w: float = wj,
                ) -> np.ndarray:
                    qj = q0 + Mn @ y[:r_null]
                    nq = float(np.sqrt(np.dot(qj, qj) + eps_s))
                    g_xi = -(Mn.T @ qj) / (w * nq)
                    return np.concatenate([g_xi, [1.0]])

                cons.append({"type": "ineq", "fun": c_fun, "jac": c_jac})

            bounds_y = [(None, None)] * r_null + [(0.0, None)]
            res_cri = optimize.minimize(
                obj_min_t,
                y0,
                method="SLSQP",
                jac=True,
                bounds=bounds_y,
                constraints=cons,
                options={"ftol": 1e-14, "maxiter": 1000},
            )
            xi_opt = np.asarray(res_cri.x[:r_null], dtype=np.float64)
            x_opt = x_feas + Z_null @ xi_opt
            if (
                float(np.linalg.norm(E_on @ x_opt - s_on))
                <= 1e-5 * max(1.0, float(np.linalg.norm(s_on)))
                and x_opt[0] >= 1e-11
                and (n_act == 0 or float(np.min(x_opt[1 : 1 + n_act])) >= -1e-9)
            ):
                x_best = x_opt
            else:
                x_best = x_feas
        else:
            x_best = x_feas
    else:
        x_best = x_feas

    x_best[0] = max(0.0, float(x_best[0]))
    if n_act > 0:
        x_best[1 : 1 + n_act] = np.maximum(0.0, x_best[1 : 1 + n_act])

    q_best = M_full @ x_best
    off_support_ratios = {
        int(j): float(np.linalg.norm(q_best[parsed_groups[j]]) / w_arr[j]) for j in off_list
    }
    cri_ratio = max(off_support_ratios.values()) if off_support_ratios else 0.0
    align_res_best = float(np.linalg.norm(E_on @ x_best - s_on))
    kkt_aligned_best = bool(align_res_best <= 1e-5 * max(1.0, float(np.linalg.norm(s_on))))

    lam_full = np.zeros(m_prot, dtype=np.float64)
    for pos, i in enumerate(active_prot):
        lam_full[i] = max(0.0, float(x_best[1 + pos]))
    nu_star = x_best[1 + n_act :] if m_NL > 0 else np.zeros(0, dtype=np.float64)

    on_support_unique = True
    if L_eff_f == 0.0 and len(sup_list) >= 2:
        k_sup = len(sup_list)
        B_cols = []
        cost_row = []
        for j in sup_list:
            gj = np.zeros(p_tot, dtype=np.float64)
            gj[parsed_groups[j]] = dtheta[parsed_groups[j]]
            B_cols.append(gj)
            cost_row.append(float(w_arr[j] * np.linalg.norm(gj)))
        B_mat = np.column_stack(B_cols)
        eq_rows = [g_arr @ B_mat, np.asarray(cost_row, dtype=np.float64)]
        if m_NL > 0:
            eq_rows.append(N_arr @ B_mat)
        M_eq_ray = np.vstack(eq_rows)
        Z_ray = _orthonormal_nullspace_basis(M_eq_ray, k_sup)
        if Z_ray.shape[1] > 0:
            if len(active_prot) == 0:
                on_support_unique = False
            else:
                J_act_B = J_keep_tilde[active_prot, :] @ B_mat @ Z_ray
                r_ray = int(Z_ray.shape[1])
                for k_idx in range(r_ray):
                    for sgn in (1.0, -1.0):
                        a_eq_k = np.zeros((1, r_ray), dtype=np.float64)
                        a_eq_k[0, k_idx] = 1.0
                        res_ray = optimize.linprog(
                            c=np.zeros(r_ray, dtype=np.float64),
                            A_ub=-J_act_B,
                            b_ub=np.zeros(len(active_prot), dtype=np.float64),
                            A_eq=a_eq_k,
                            b_eq=np.array([sgn]),
                            bounds=[(-10.0, 10.0)] * r_ray,
                            method="highs",
                        )
                        if res_ray.success:
                            on_support_unique = False
                            break
                    if not on_support_unique:
                        break

    cri_satisfied = bool(
        kkt_aligned_best
        and float(x_best[0]) > 1e-9
        and cri_ratio < 1.0 - 1e-7
        and on_support_unique
    )

    return {
        **cap_info,
        "kkt_aligned": kkt_aligned_best,
        "alignment_residual": align_res_best,
        "alpha_star": float(x_best[0]),
        "cri_lambda_star": lam_full,
        "nu_star": nu_star,
        "off_support_ratios": off_support_ratios,
        "cri_ratio": float(cri_ratio),
        "cri_satisfied": cri_satisfied,
        "superposition_detected": not cri_satisfied,
    }


def _classify_parameter_group(param_name: str) -> str:
    """Assign a deterministic semantic group name to an EM adapter parameter."""
    lora_match = _LORA_PARAM_RE.match(param_name)
    if lora_match:
        prefix = lora_match.group("prefix")
        proj = lora_match.group("proj")
        if "layers." in prefix:
            suffix = prefix[prefix.index("layers.") :]
        elif prefix:
            suffix = prefix
        else:
            suffix = "root"
        return f"lora.{suffix}.{proj}"

    v22_match = _L0_V22_ENC_RE.match(param_name)
    if v22_match:
        return f"l0.v22.{v22_match.group('enc')}"

    v30_match = _L0_V30_ENC_RE.match(param_name)
    if v30_match:
        return f"l0.v30.{v30_match.group('enc')}"

    slot_match = _L0_SLOT_ENC_RE.match(param_name)
    if slot_match:
        return f"l0.slot.{slot_match.group('enc')}"

    if param_name.startswith("l0_adapter.slot_tokenizer."):
        return "l0.slot.embeddings"

    if param_name.startswith("l0_adapter."):
        rest = param_name[len("l0_adapter.") :]
        head = rest.split(".", 1)[0]
        return f"l0.core.{head}"

    if param_name.startswith("virtual_slot_placeholders"):
        return "l0.virtual_slots"

    if param_name.startswith("gdn_v50."):
        parts = param_name.split(".")
        if len(parts) >= 3 and parts[1] == "layers":
            return f"gdn_v50.layers.{parts[2]}"
        return f"gdn_v50.{parts[1]}" if len(parts) >= 2 else "gdn_v50"

    if param_name.startswith("separator."):
        parts = param_name.split(".")
        return f"separator.{parts[1]}" if len(parts) >= 2 else "separator"

    parts = param_name.split(".")
    if len(parts) >= 2:
        return f"{parts[0]}.{parts[1]}"
    return param_name


def _is_em_adapter_name(param_name: str) -> bool:
    """Return True if parameter belongs to EM adapter/LoRA/GDN/separator scope."""
    lower = param_name.lower()
    return (
        "lora_" in lower
        or lower.startswith("l0_adapter.")
        or lower.startswith("v40_compat_l0.")
        or lower.startswith("virtual_slot_placeholders")
        or lower.startswith("gdn_v50.")
        or lower.startswith("separator.")
        or lower.startswith("text_gate.")
        or "v50_bridge" in lower
        or "v50_slot_" in lower
    )


class M01CRICausalRouter:
    """M01 v2.0 Depth-2 CRI Causal Group Router & Curvature Regularizer."""

    def __init__(self, config: CRIRouterConfig | None = None) -> None:
        self.config = config if config is not None else CRIRouterConfig()
        self._ref_params: dict[int, Any] = {}

    def anchor_reference(
        self,
        model: nn.Module,
        *,
        param_filter: Any | None = None,
    ) -> int:
        """Anchor M01 trust-region regularizer at warm-start reference parameters theta_0.

        By M01 v2.0 theory, curvature & group-sparsity budgets bound the incremental edit
        Delta_theta = theta - theta_0 rather than shrinking pretrained weights toward zero.
        """
        self._ref_params.clear()
        count = 0
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if param_filter is not None and not bool(param_filter(name, p)):
                continue
            self._ref_params[id(p)] = p.detach().float().clone()
            count += 1
        return count

    def discover_parameter_groups(self, model: nn.Module) -> list[tuple[str, list[nn.Parameter]]]:
        """Partition EM adapter parameters into interpretable groups.

        Pairs LoRA (A, B) matrices by `(layer_path, proj_name)` and groups L0
        slot tokenizers by slot family, GDN blocks by layer, and remaining
        trainable parameters deterministically in traversal order.
        """
        grouped: dict[str, list[nn.Parameter]] = {}
        trainable_params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]

        if not trainable_params:
            trainable_params = [
                (name, p) for name, p in model.named_parameters() if _is_em_adapter_name(name)
            ]

        for name, param in trainable_params:
            gname = _classify_parameter_group(name)
            grouped.setdefault(gname, []).append(param)

        return list(grouped.items())

    def _extract_lora_pair_from_params(
        self,
        group_name: str,
        params: Sequence[nn.Parameter],
    ) -> tuple[Any, Any] | None:
        if not group_name.startswith("lora.") or len(params) != 2:
            return None
        p0, p1 = params[0], params[1]
        if p0.ndim != 2 or p1.ndim != 2:
            return None
        # Standard LoRA shapes: A is (r, d_in), B is (d_out, r) => A.shape[0] == B.shape[1]
        if p0.shape[0] == p1.shape[1]:
            return p0, p1
        if p1.shape[0] == p0.shape[1]:
            return p1, p0
        return None

    def rank_em_groups(
        self,
        model: nn.Module,
        g_target_by_group: Mapping[str, Any] | None = None,
        j_keep_by_group: Mapping[str, Any] | None = None,
    ) -> CRILocalizationAudit:
        """Rank EM parameter groups by Depth-2 causal responsiveness vs. protected drift."""
        import torch  # Lazy import on Torch model inspection

        discovered = self.discover_parameter_groups(model)
        if not discovered:
            return CRILocalizationAudit(
                group_names=(),
                group_scores={},
                ranked_groups=[],
                selected_support=[],
                cri_ratio=0.0,
                cri_satisfied=True,
                superposition_detected=False,
                subset_curvature_cap_sound=0.0,
                bilinear_lora_l_eff=float(self.config.l_eff_gw),
                nl_zero_drift_norm=0.0,
            )

        group_names = tuple(name for name, _ in discovered)
        raw_scores: dict[str, float] = {}
        l_eff_by_group: list[float] = []

        # Build a reduced 2-D-per-group canonical coordinate system for exact CRI & cap evaluation.
        # Coordinate 0 of group j captures target-aligned direction; coordinate 1 captures protected coupling.
        g_blocks: list[np.ndarray] = []
        j_keep_cols: list[np.ndarray] = []
        dtheta_blocks: list[np.ndarray] = []
        group_indices: list[list[int]] = []
        offset = 0

        for gname, params in discovered:
            pair = self._extract_lora_pair_from_params(gname, params)
            if pair is not None:
                lora_A, lora_B = pair
                dA = lora_A.grad if lora_A.grad is not None else None
                dB = lora_B.grad if lora_B.grad is not None else None
                l_eff_g = compute_bilinear_lora_l_eff(
                    lora_A,
                    lora_B,
                    dA=dA,
                    dB=dB,
                    g_w=self.config.l_eff_gw,
                    l_w=self.config.l_eff_lw,
                )
            else:
                # Non-LoRA linear/adapter block: base L_eff = G_W + L_W * ||theta||_F^2
                sq_norm = sum(float((p.detach().float() ** 2).sum().item()) for p in params)
                l_eff_g = float(self.config.l_eff_gw + self.config.l_eff_lw * sq_norm)
            l_eff_by_group.append(l_eff_g)

            if g_target_by_group is not None and gname in g_target_by_group:
                g_vec = _to_numpy_float(g_target_by_group[gname]).reshape(-1)
                g_norm = float(np.linalg.norm(g_vec))
            else:
                grad_sq = 0.0
                param_sq = 0.0
                has_grad = False
                for p in params:
                    param_sq += float((p.detach().float() ** 2).sum().item())
                    if p.grad is not None:
                        has_grad = True
                        grad_sq += float((p.grad.detach().float() ** 2).sum().item())
                g_norm = math.sqrt(grad_sq) if has_grad else math.sqrt(param_sq + 1e-8)

            if j_keep_by_group is not None and gname in j_keep_by_group:
                k_vec = _to_numpy_float(j_keep_by_group[gname]).reshape(-1)
                k_norm = float(np.linalg.norm(k_vec))
            else:
                # Structural ZeroPerturbationTextGate keeps protected text drift decoupled;
                # small residual coupling proxy scales inversely with group depth/norm.
                k_norm = 0.05 * g_norm

            causal_score = (g_norm * g_norm) / (2.0 * max(1e-8, l_eff_g) * (1.0 + k_norm))
            raw_scores[gname] = float(causal_score)

            g_blocks.append(np.array([max(g_norm, 1e-8), 0.0], dtype=np.float64))
            j_keep_cols.append(np.array([-k_norm, 0.0], dtype=np.float64))
            # Candidate step aligned with target gradient within group j
            step_mag = max(g_norm / max(1e-4, l_eff_g), 1e-4)
            dtheta_blocks.append(np.array([step_mag, 0.0], dtype=np.float64))
            group_indices.append([offset, offset + 1])
            offset += 2

        ranked_pairs = sorted(raw_scores.items(), key=lambda kv: (-kv[1], kv[0]))
        ranked_groups = [k for k, _ in ranked_pairs]
        group_scores = {k: float(v) for k, v in ranked_pairs}

        name_to_idx = {name: i for i, name in enumerate(group_names)}
        G_grp = len(group_names)
        if self.config.top_k_active_groups is not None:
            k_sel = min(G_grp, int(self.config.top_k_active_groups))
        else:
            k_sel = max(1, (G_grp + 1) // 2) if G_grp > 1 else 1
        selected_support = sorted(name_to_idx[name] for name in ranked_groups[:k_sel])

        g_full = np.concatenate(g_blocks)
        J_keep_full = np.concatenate(j_keep_cols)[None, :]
        dtheta_full = np.zeros_like(g_full)
        for j in selected_support:
            idx_j = group_indices[j]
            dtheta_full[idx_j] = dtheta_blocks[j]

        # Ensure dtheta satisfies keep constraint by scaling along selected support if needed
        L_eff_mean = float(np.mean(l_eff_by_group))
        norm2_sel = float(np.dot(dtheta_full, dtheta_full))
        if norm2_sel > 0.0 and L_eff_mean > 0.0:
            margin = float((J_keep_full @ dtheta_full)[0] - 0.5 * L_eff_mean * norm2_sel + self.config.tau_reg)
            if margin < 0.0:
                scale = min(0.5, math.sqrt(max(1e-8, self.config.tau_reg / (0.5 * L_eff_mean * norm2_sel + 1e-12))))
                dtheta_full *= scale

        cri_res = evaluate_cri_and_curvature_cap(
            g_target=g_full,
            J_keep=J_keep_full,
            groups=group_indices,
            delta_theta=dtheta_full,
            support=selected_support,
            L_eff=L_eff_mean,
            tau_reg=float(self.config.tau_reg),
            J_NL=None,
        )

        # Structural NL zero-drift verification: trainable EM parameters must not include
        # unprotected host-LM text projection weights.
        nl_drift_sq = 0.0
        for name, p in model.named_parameters():
            if p.requires_grad and not _is_em_adapter_name(name):
                # Non-EM trainable host parameters contribute to NL subspace residual
                g_val = p.grad.detach().float() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32)
                nl_drift_sq += float((g_val * g_val).sum().item())

        return CRILocalizationAudit(
            group_names=group_names,
            group_scores=group_scores,
            ranked_groups=ranked_groups,
            selected_support=selected_support,
            cri_ratio=float(cri_res["cri_ratio"]),
            cri_satisfied=bool(cri_res["cri_satisfied"]),
            superposition_detected=bool(cri_res["superposition_detected"]),
            subset_curvature_cap_sound=float(cri_res["subset_curvature_cap_sound"]),
            bilinear_lora_l_eff=L_eff_mean,
            nl_zero_drift_norm=math.sqrt(nl_drift_sq),
        )

    def compute_training_regularizer(
        self,
        model: nn.Module,
        *,
        step: int = 0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute differentiable group-sparsity + curvature-cap hinge regularizer.

        Combines:
          1. Group-L2 sparsity penalty across discovered EM adapter parameter groups.
          2. Frobenius curvature-cap hinge: max(0, curvature_proxy - curvature_cap)^2.
        Also reports ``nl_zero_drift_norm`` structurally across trainable parameters.
        """
        import torch

        discovered = self.discover_parameter_groups(model)
        first_param = next(model.parameters(), None)
        device = first_param.device if first_param is not None else torch.device("cpu")

        if not discovered:
            zero = torch.zeros((), dtype=torch.float32, device=device)
            return zero, {
                "step": float(step),
                "group_sparsity_penalty": 0.0,
                "curvature_hinge_penalty": 0.0,
                "curvature_proxy": 0.0,
                "curvature_cap": float(self.config.curvature_cap),
                "total_regularizer": 0.0,
                "num_groups": 0.0,
                "nl_zero_drift_norm": 0.0,
            }

        eps = 1e-12
        group_l2_sum = torch.zeros((), dtype=torch.float32, device=device)
        curv_proxy_terms: list[torch.Tensor] = []

        for gname, params in discovered:
            sq_sum = torch.zeros((), dtype=torch.float32, device=device)
            for p in params:
                p_fp32 = p.float()
                ref = self._ref_params.get(id(p))
                if ref is not None:
                    diff = p_fp32 - ref.to(device=p_fp32.device, dtype=torch.float32)
                else:
                    diff = p_fp32
                sq_sum = sq_sum + torch.sum(diff * diff)
            group_l2 = torch.sqrt(sq_sum + eps)
            group_l2_sum = group_l2_sum + group_l2

            pair = self._extract_lora_pair_from_params(gname, params)
            if pair is not None:
                lora_A, lora_B = pair
                a_f = lora_A.float()
                b_f = lora_B.float()
                ref_a = self._ref_params.get(id(lora_A))
                ref_b = self._ref_params.get(id(lora_B))
                if ref_a is not None or ref_b is not None:
                    a0 = (
                        ref_a.to(device=a_f.device, dtype=torch.float32)
                        if ref_a is not None
                        else torch.zeros_like(a_f)
                    )
                    b0 = (
                        ref_b.to(device=b_f.device, dtype=torch.float32)
                        if ref_b is not None
                        else torch.zeros_like(b_f)
                    )
                    da = a_f - a0
                    db = b_f - b0
                    d_prod = (b_f @ a_f) - (b0 @ a0)
                    prod_fro = torch.sqrt(torch.sum(d_prod * d_prod) + eps)
                    joint_sq = torch.sum(da * da) + torch.sum(db * db)
                else:
                    # Exact bilinear Frobenius envelope: ||B A||_F + 0.5 * l_w * (||A||_F^2 + ||B||_F^2)
                    prod_fro = torch.sqrt(torch.sum((b_f @ a_f) ** 2) + eps)
                    joint_sq = torch.sum(a_f * a_f) + torch.sum(b_f * b_f)
                curv_proxy_terms.append(prod_fro + float(self.config.l_eff_lw) * 0.5 * joint_sq)
            else:
                curv_proxy_terms.append(float(self.config.l_eff_lw) * 0.5 * sq_sum)

        curvature_proxy = torch.stack(curv_proxy_terms).mean()
        cap_tensor = torch.as_tensor(
            float(self.config.curvature_cap), dtype=torch.float32, device=device
        )
        curvature_excess = torch.clamp(curvature_proxy - cap_tensor, min=0.0)
        curvature_hinge = curvature_excess * curvature_excess

        sparsity_term = float(self.config.group_sparsity_weight) * group_l2_sum
        curvature_term = float(self.config.curvature_penalty_weight) * curvature_hinge
        total_penalty = sparsity_term + curvature_term

        nl_drift_sq = 0.0
        for name, p in model.named_parameters():
            if p.requires_grad and not _is_em_adapter_name(name):
                if p.grad is not None:
                    g_val = p.grad.detach().float()
                    nl_drift_sq += float(torch.sum(g_val * g_val).item())

        metrics = {
            "step": float(step),
            "group_sparsity_penalty": float(sparsity_term.detach().item()),
            "curvature_hinge_penalty": float(curvature_term.detach().item()),
            "curvature_proxy": float(curvature_proxy.detach().item()),
            "curvature_cap": float(self.config.curvature_cap),
            "total_regularizer": float(total_penalty.detach().item()),
            "num_groups": float(len(discovered)),
            "anchored_param_count": float(len(self._ref_params)),
            "nl_zero_drift_norm": math.sqrt(nl_drift_sq),
        }
        return total_penalty, metrics


__all__ = [
    "CRIRouterConfig",
    "CRILocalizationAudit",
    "compute_bilinear_lora_l_eff",
    "compute_subset_curvature_cap",
    "evaluate_cri_and_curvature_cap",
    "M01CRICausalRouter",
]
