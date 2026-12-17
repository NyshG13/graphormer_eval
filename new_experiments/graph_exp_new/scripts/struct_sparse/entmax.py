"""alpha-entmax by bisection, implemented in plain torch (no new packages).

Reference
---------
Peters, Niculae & Martins, "Sparse Sequence-to-Sequence Models" (ACL 2019) and
Correia, Niculae & Martins, "Adaptively Sparse Transformers" (EMNLP 2019).
The forward bisection and the closed-form backward below follow the algorithm
described in those papers (the same one the `entmax` package implements); the
code here is written from the algorithm, so the repo keeps no new dependency.

Definition
----------
For alpha > 1,

    entmax_a(z) = [ (a - 1) z - tau ]_+ ^ (1 / (a - 1))

where tau is the unique threshold making the entries sum to 1.  alpha = 1 is
softmax (by limit) and alpha = 2 is sparsemax.  For alpha > 1 the map is
*gradually sparse*: entries far enough below the threshold are exactly 0.

Masking convention used by this repo's attention
------------------------------------------------
Disallowed (masked) positions arrive as ``-inf`` scores.  ``-inf`` cannot go
through the bisection arithmetic (inf - inf = nan), so callers pass a boolean
``allowed`` mask and the masked entries are replaced by a finite sentinel that
is guaranteed to fall below tau, hence receives *exactly* 0 probability.  Query
rows with no allowed key at all return an all-zero row, matching the baseline's
``softmax -> nan_to_num(0)`` behaviour.
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn.functional as F


# Masked logits are replaced by this before the bisection.  It must be far
# below any real logit so that clamp(X - tau, min=0) is exactly 0, and finite
# so that no inf/nan arithmetic enters the loop.
_MASK_SENTINEL = -1e9

# Below this, alpha is treated as exactly 1 and softmax is used instead:
# 1 / (alpha - 1) is unbounded as alpha -> 1, so the bisection is replaced by
# its limit (softmax) rather than evaluated near the singularity, where the
# bracket [max-1, max-(1/d)^(alpha-1)] collapses and p^(1/(alpha-1)) underflows.
ALPHA_EPS = 1e-2


class _EntmaxBisect(torch.autograd.Function):
    """entmax_alpha(X) along ``dim``, with gradients w.r.t. X and alpha.

    ``alpha`` is a tensor broadcastable to X's shape with ``dim`` of size 1,
    so a per-(layer, head) alpha is supported directly.
    """

    @staticmethod
    def forward(ctx, X: torch.Tensor, alpha: torch.Tensor, dim: int,
                n_iter: int) -> torch.Tensor:
        d = X.shape[dim]
        am1 = alpha - 1.0                      # broadcast over ``dim``
        Xa = X * am1

        max_val = Xa.max(dim=dim, keepdim=True).values
        # p_max <= 1 gives the lower bracket, p_max >= 1/d the upper one.
        tau_lo = max_val - 1.0
        tau_hi = max_val - torch.pow(
            torch.full_like(am1, 1.0 / d), am1)

        inv = 1.0 / am1
        f_lo = (torch.clamp(Xa - tau_lo, min=0.0) ** inv).sum(dim=dim,
                                                              keepdim=True) - 1
        dm = tau_hi - tau_lo
        p_m = torch.clamp(Xa - tau_lo, min=0.0) ** inv
        for _ in range(n_iter):
            dm = dm / 2.0
            tau_m = tau_lo + dm
            p_m = torch.clamp(Xa - tau_m, min=0.0) ** inv
            f_m = p_m.sum(dim=dim, keepdim=True) - 1
            # Keep the half-interval that still brackets the root.
            tau_lo = torch.where(f_m * f_lo >= 0, tau_m, tau_lo)

        # Clean up the O(2^-n_iter) residual so rows sum to 1 exactly.
        p_m = p_m / p_m.sum(dim=dim, keepdim=True).clamp_min(1e-12)

        ctx.save_for_backward(p_m, alpha)
        ctx.dim = dim
        ctx.alpha_needs_grad = alpha.requires_grad
        return p_m

    @staticmethod
    def backward(ctx, dY: torch.Tensor):
        Y, alpha = ctx.saved_tensors
        dim = ctx.dim
        zero = Y.new_zeros(())

        # Jacobian-vector product: on the support, dp/dz = diag(s) - s s^T / sum(s)
        # with s = Y^(2 - alpha).
        gppr = torch.where(Y > 0, Y ** (2.0 - alpha), zero)
        dX = dY * gppr
        q = dX.sum(dim=dim, keepdim=True) / gppr.sum(dim=dim,
                                                     keepdim=True).clamp_min(1e-12)
        dX = dX - q * gppr

        d_alpha = None
        if ctx.alpha_needs_grad:
            S = torch.where(Y > 0, Y * torch.log(Y.clamp_min(1e-30)), zero)
            ent = S.sum(dim=dim, keepdim=True)
            Y_skewed = gppr / gppr.sum(dim=dim, keepdim=True).clamp_min(1e-12)
            am1 = (alpha - 1.0)
            d_alpha = dY * (Y - Y_skewed) / (am1 ** 2)
            d_alpha = d_alpha - dY * (S - Y_skewed * ent) / am1
            d_alpha = d_alpha.sum(dim=dim, keepdim=True)

        return dX, d_alpha, None, None


def entmax_bisect(X: torch.Tensor,
                  alpha: Union[float, torch.Tensor] = 1.5,
                  dim: int = -1,
                  n_iter: int = 15) -> torch.Tensor:
    """alpha-entmax of ``X`` along ``dim`` (no masking logic; see ``masked_entmax``).

    ``alpha`` is a float, a 0-dim tensor, or a tensor broadcastable to X's shape
    with ``dim`` of size 1 — e.g. ``(1, H, 1, 1)`` for a per-head alpha on
    ``(B, H, N, N)`` scores.  The expand below is an autograd-tracked view, so a
    per-head ``nn.Parameter`` receives the correctly reduced gradient.
    """
    if not torch.is_tensor(alpha):
        alpha = X.new_tensor(float(alpha))
    shape = list(X.shape)
    shape[dim] = 1
    alpha = alpha.expand(shape)
    return _EntmaxBisect.apply(X, alpha, dim, n_iter)


def masked_entmax(
    scores: torch.Tensor,
    allowed: torch.Tensor,
    alpha: Union[float, torch.Tensor] = 1.5,
    dim: int = -1,
    n_iter: int = 15,
) -> torch.Tensor:
    """Row-normalise ``scores`` with alpha-entmax, honouring ``allowed``.

    Args:
        scores:  (..., N) real logits; masked entries may be ``-inf``.
        allowed: bool tensor broadcastable to ``scores``; True where a key may
                 be attended.  Masked entries get exactly 0 probability, and a
                 row with no allowed key gets an all-zero row.
        alpha:   scalar, or a tensor broadcastable to ``scores`` with ``dim``
                 of size 1 (e.g. per head).  alpha <= 1 + ALPHA_EPS uses
                 softmax, which is the alpha -> 1 limit.
        n_iter:  bisection steps (the bracket halves each step). Measured on
                 (4, 16, 150, 150) logits at alpha=1.5 against a 80-step
                 reference: 15 steps already recover the exact support
                 (max error 3e-5), 20 steps give max error 1.2e-6. The
                 default is 15, chosen to keep the B1/B3 runs affordable;
                 the entmax package ships 50, which costs over 3x as much
                 for no visible difference here.

    Returns:
        Probabilities with the same shape as ``scores``.
    """
    if dim != -1:
        raise ValueError("masked_entmax only supports dim=-1")

    allowed = allowed.expand_as(scores) if allowed.shape != scores.shape else allowed

    if torch.is_tensor(alpha):
        use_softmax = bool((alpha <= 1.0 + ALPHA_EPS).all())
    else:
        use_softmax = float(alpha) <= 1.0 + ALPHA_EPS

    if use_softmax:
        # alpha -> 1 limit.  Identical to the baseline path, including the
        # all-masked row convention.
        p = F.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1)
        return torch.nan_to_num(p, nan=0.0)

    safe = torch.where(allowed, scores, scores.new_full((), _MASK_SENTINEL))
    # A row with no allowed key would otherwise spread mass over the sentinels.
    row_ok = allowed.any(dim=-1, keepdim=True)
    safe = torch.where(row_ok, safe, safe.new_zeros(()))

    p = entmax_bisect(safe, alpha=alpha, dim=-1, n_iter=n_iter)

    # Exact zeros where disallowed; empty rows stay empty.
    p = torch.where(allowed, p, p.new_zeros(()))
    p = torch.where(row_ok, p, p.new_zeros(()))
    return p
