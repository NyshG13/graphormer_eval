"""Sparse-attention add-ons for the hop-masked transformer (EXP 1, struct).

Two independent variants, both switched off by default so that the baseline
path stays byte-identical:

B1 ``--attn_activation entmax``
    alpha-entmax instead of softmax over each query row, with a fixed or a
    learnable per-(layer, head) alpha = 1 + sigmoid(a) in (1, 2), annealed from
    1.0 (pure softmax) over the first ``entmax_warmup_frac`` of training.

B2 ``--attn_ib on``
    GSAT-style stochastic attention with an information-bottleneck penalty, a
    "cost per neighbour": a cheap gate turns each pair's Q.K logit into a
    keep-probability p_ij = sigmoid(s_h * logit_ij + b_h); training samples a
    binary-concrete mask m_ij and adds log(m_ij + eps) to the logits, eval adds
    log(p_ij); the loss gets beta * KL(Bern(p) || Bern(r)) averaged over allowed
    pairs, with r annealed 0.9 -> ``ib_r_final`` over the first half of training.

B3 is both at once: the gate's log-mask is added to the logits, then entmax.

The self / hop-0 entry (the diagonal) is never gated, so every row keeps at
least one valid, ungated key.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .entmax import ALPHA_EPS, masked_entmax

# Initial keep-probability of the IB gate, == the initial r of the schedule, so
# the penalty starts at ~0 and the gate starts as "keep almost everything".
_IB_P_INIT = 0.9
_IB_EPS = 1e-6


@dataclass
class SparseAttnConfig:
    """Flags for B1 / B2 / B3.  The defaults are exactly PART A (softmax)."""

    attn_activation: str = "softmax"        # softmax | entmax
    entmax_alpha_mode: str = "fixed"        # fixed | learnable
    entmax_alpha: float = 1.5               # target alpha when mode=fixed
    entmax_warmup_frac: float = 0.2         # anneal alpha 1 -> target over this
    entmax_n_iter: int = 15                 # bisection steps (see entmax.py)

    attn_ib: str = "off"                    # off | on
    ib_temp: float = 1.0                    # concrete relaxation temperature
    ib_beta: float = 1.0                    # KL penalty weight
    ib_r: float = 0.9                       # prior keep-rate at step 0
    ib_r_final: float = 0.7                 # prior keep-rate after half training
    # 0: r anneals over the first half of ``progress`` (the original EXP 1
    # behaviour). >0: r anneals over this many EPOCHS, then stays fixed, however
    # long the run is; the trainer calls ``set_ib_epoch`` once per epoch.
    ib_r_epochs: int = 0

    def __post_init__(self):
        if self.attn_activation not in ("softmax", "entmax"):
            raise ValueError(f"attn_activation must be softmax|entmax, got "
                             f"{self.attn_activation!r}")
        if self.entmax_alpha_mode not in ("fixed", "learnable"):
            raise ValueError(f"entmax_alpha_mode must be fixed|learnable, got "
                             f"{self.entmax_alpha_mode!r}")
        if self.attn_ib not in ("off", "on"):
            raise ValueError(f"attn_ib must be off|on, got {self.attn_ib!r}")
        if not 1.0 <= self.entmax_alpha <= 2.0:
            raise ValueError("entmax_alpha must lie in [1, 2]")
        if not 0.0 <= self.entmax_warmup_frac <= 1.0:
            raise ValueError("entmax_warmup_frac must lie in [0, 1]")
        if self.ib_r_epochs < 0:
            raise ValueError("ib_r_epochs must be >= 0")

    @property
    def use_entmax(self) -> bool:
        return self.attn_activation == "entmax"

    @property
    def use_ib(self) -> bool:
        return self.attn_ib == "on"

    @property
    def enabled(self) -> bool:
        """False means: behave exactly like the baseline."""
        return self.use_entmax or self.use_ib

    def to_dict(self) -> dict:
        return asdict(self)


def rate_at_epoch(cfg: SparseAttnConfig, epoch: int) -> float:
    """Target keep-rate r for a 0-based epoch under the epoch-based schedule.

    Linear from ``ib_r`` at epoch 0 to ``ib_r_final`` at epoch ``ib_r_epochs``,
    constant from then on.
    """
    if cfg.ib_r_epochs <= 0:
        raise ValueError("rate_at_epoch needs ib_r_epochs > 0")
    w = min(1.0, max(0.0, epoch / float(cfg.ib_r_epochs)))
    return cfg.ib_r + w * (cfg.ib_r_final - cfg.ib_r)


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


class SparseAttn(nn.Module):
    """Per-attention-module state: alpha, the IB gate, progress and diagnostics.

    One instance is attached to each ``HopMaskedMHA`` as ``self.sparse``; the
    MHA calls :meth:`probs` in place of ``softmax(scores)``.

    ``progress`` in [0, 1] is the fraction of training completed; the trainer
    sets it once per step via :func:`set_progress`.  It is a buffer so that it
    survives checkpoint/resume and so eval uses the value training left behind.
    """

    def __init__(self, cfg: SparseAttnConfig, num_heads: int):
        super().__init__()
        self.cfg = cfg
        self.num_heads = num_heads
        self.register_buffer("progress", torch.zeros(()), persistent=True)

        if cfg.use_entmax and cfg.entmax_alpha_mode == "learnable":
            # alpha = 1 + sigmoid(a): init at the fixed target so "learnable"
            # starts where "fixed" sits.
            target = min(max(cfg.entmax_alpha, 1.0 + 1e-4), 2.0 - 1e-4)
            a0 = _logit(target - 1.0)
            self.alpha_raw = nn.Parameter(torch.full((num_heads,), a0))
        else:
            self.alpha_raw = None

        if cfg.use_ib:
            # g_ij = scale_h * logit_ij + bias_h.  scale starts at 0 and bias at
            # logit(0.9), so p = 0.9 everywhere at init (log p = -0.105, a near
            # no-op on the scores) and the gate learns its input dependence.
            self.ib_scale = nn.Parameter(torch.zeros(num_heads))
            self.ib_bias = nn.Parameter(torch.full((num_heads,),
                                                   _logit(_IB_P_INIT)))
        else:
            self.ib_scale = None
            self.ib_bias = None

        # Current epoch for the epoch-based r schedule. A plain attribute, not a
        # buffer, so EXP 1 checkpoints keep loading with strict=True.
        self.ib_epoch = 0

        # Last forward's IB penalty (scalar tensor), read by the layer/model.
        self.ib_penalty: Optional[torch.Tensor] = None
        # Diagnostics are off during training and switched on for eval passes.
        self.collect_diagnostics = False
        self._stats: Dict[str, torch.Tensor] = {}

    # ---------------- alpha ----------------
    def target_alpha(self) -> Optional[torch.Tensor]:
        """(H,) target alpha before warmup annealing, or None when not entmax."""
        if not self.cfg.use_entmax:
            return None
        if self.alpha_raw is not None:
            return 1.0 + torch.sigmoid(self.alpha_raw)
        return self.progress.new_full((self.num_heads,), self.cfg.entmax_alpha)

    def current_alpha(self) -> Optional[torch.Tensor]:
        """(H,) alpha actually used now: 1 + w * (target - 1), w from warmup."""
        target = self.target_alpha()
        if target is None:
            return None
        frac = self.cfg.entmax_warmup_frac
        if frac <= 0.0:
            return target
        w = float(min(1.0, max(0.0, self.progress.item() / frac)))
        return 1.0 + w * (target - 1.0)

    # ---------------- IB prior ----------------
    def current_r(self) -> float:
        """Prior keep-rate: ib_r -> ib_r_final, linearly over the first
        ``ib_r_epochs`` epochs if that is set, else over the first half."""
        if self.cfg.ib_r_epochs > 0:
            return rate_at_epoch(self.cfg, self.ib_epoch)
        p = float(min(1.0, max(0.0, self.progress.item())))
        w = min(1.0, p / 0.5) if p < 0.5 else 1.0
        return self.cfg.ib_r + w * (self.cfg.ib_r_final - self.cfg.ib_r)

    def gate_logits(self, scores: torch.Tensor,
                    allowed: torch.Tensor) -> torch.Tensor:
        """g_ij, with keep-probability p_ij = sigmoid(g_ij).

        Hop-masked pairs arrive as -inf; zero them before the gate so no
        inf/nan arithmetic (0 * -inf = nan) leaks into p or the penalty.
        """
        H = scores.shape[1]
        gate_in = torch.where(allowed, scores, torch.zeros_like(scores))
        return (self.ib_scale.view(1, H, 1, 1) * gate_in
                + self.ib_bias.view(1, H, 1, 1))

    def gate_scores(self, scores: torch.Tensor, allowed: torch.Tensor,
                    u: Optional[torch.Tensor] = None):
        """Add the gate's log-mask to ``scores``; returns (scores, p_keep).

        Training samples a relaxed mask, eval uses p itself. ``u`` is the uniform
        noise; pass it to reuse one sample over several views of the same pairs.
        The diagonal (self) is never gated, disallowed pairs are left untouched.
        """
        logit_p = self.gate_logits(scores, allowed)
        p_keep = torch.sigmoid(logit_p)
        if self.training:
            # Binary concrete / relaxed Bernoulli sample.
            u = torch.rand_like(logit_p) if u is None else u
            u = u.clamp(_IB_EPS, 1.0 - _IB_EPS)
            noise = torch.log(u) - torch.log1p(-u)
            m = torch.sigmoid((logit_p + noise) / self.cfg.ib_temp)
        else:
            m = p_keep
        N = scores.shape[-1]
        diag = torch.eye(N, dtype=torch.bool, device=scores.device).view(1, 1, N, N)
        log_m = torch.log(m + _IB_EPS)
        # Ungate the diagonal, and keep masked pairs out of the arithmetic.
        return (scores + torch.where(allowed & ~diag, log_m, torch.zeros_like(log_m)),
                p_keep)

    # ---------------- main entry ----------------
    def probs(self, scores: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        """Row-normalise ``scores`` (B, H, N, N) over allowed keys.

        Applies the IB log-mask to the logits first (when on), then softmax or
        entmax.  Sets ``self.ib_penalty`` and, when diagnostics are on,
        accumulates per-head sparsity statistics.
        """
        self.ib_penalty = None
        B, H, N, _ = scores.shape

        # Diagonal (self / hop 0) is never gated and is always a valid key for
        # a real node, so no row can be emptied by the gate.
        diag = torch.eye(N, dtype=torch.bool, device=scores.device)
        diag = diag.view(1, 1, N, N)

        if self.cfg.use_ib:
            scores, p_keep = self.gate_scores(scores, allowed)
            self.ib_penalty = self._kl_penalty(p_keep, allowed & ~diag)
        else:
            p_keep = None

        if self.cfg.use_entmax:
            alpha = self.current_alpha()
            if alpha is not None:
                alpha = alpha.view(1, H, 1, 1)
            probs = masked_entmax(scores, allowed, alpha=alpha,
                                  n_iter=self.cfg.entmax_n_iter)
        else:
            probs = F.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0)

        if self.collect_diagnostics:
            with torch.no_grad():
                self._accumulate(probs, allowed, diag, p_keep)
        return probs

    def _kl_penalty(self, p: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """mean_{allowed, off-diagonal} KL( Bern(p) || Bern(r) )."""
        r = self.current_r()
        pc = p.clamp(_IB_EPS, 1.0 - _IB_EPS)
        kl = (pc * (torch.log(pc) - math.log(r))
              + (1.0 - pc) * (torch.log1p(-pc) - math.log1p(-r)))
        denom = mask.sum().clamp_min(1)
        return torch.where(mask, kl, torch.zeros_like(kl)).sum() / denom

    # ---------------- diagnostics ----------------
    def _add(self, key: str, value: torch.Tensor) -> None:
        prev = self._stats.get(key)
        self._stats[key] = value if prev is None else prev + value

    def _accumulate(self, probs, allowed, diag, p_keep) -> None:
        """Per-head running sums; ``stats()`` turns them into means."""
        pair = allowed                                   # (B, H, N, N) bool
        n_pair = pair.sum(dim=(0, 2, 3)).float()         # (H,)
        self._add("_n_pair", n_pair)
        self._add("_n_batch", torch.ones((), device=probs.device))

        # Exact zeros among allowed entries, and attention entropy per row.
        # Collected for every variant (PART A included) so the tables compare.
        zeros = ((probs == 0) & pair).sum(dim=(0, 2, 3)).float()
        self._add("zero_sum", zeros)
        ent = -(probs.clamp_min(1e-30).log() * probs)
        ent = (ent * pair).sum(dim=-1)                   # (B, H, N)
        row_ok = pair.any(dim=-1)                        # (B, H, N)
        self._add("ent_sum", (ent * row_ok).sum(dim=(0, 2)))
        self._add("_n_row", row_ok.sum(dim=(0, 2)).float())

        alpha = self.current_alpha()
        if alpha is not None:
            self._add("alpha_sum", alpha.detach().float())

        if p_keep is not None:
            gated = pair & ~diag
            n_gated = gated.sum(dim=(0, 2, 3)).float()
            self._add("_n_gated", n_gated)
            zero = torch.zeros_like(p_keep)
            self._add("p_sum", torch.where(gated, p_keep, zero).sum(dim=(0, 2, 3)))
            self._add("p_low_sum", ((p_keep < 0.1) & gated)
                      .sum(dim=(0, 2, 3)).float())
            if self.ib_penalty is not None:
                self._add("pen_sum", self.ib_penalty.detach())

    def reset_diagnostics(self) -> None:
        self._stats = {}

    def stats(self) -> Dict[str, list]:
        """Per-head means collected since the last reset (lists of floats)."""
        s = self._stats
        if not s:
            return {}
        n_pair = s["_n_pair"].clamp_min(1)
        n_row = s["_n_row"].clamp_min(1)
        n_batch = s["_n_batch"].clamp_min(1)
        out = {
            "zero_frac": (s["zero_sum"] / n_pair).tolist(),
            "entropy": (s["ent_sum"] / n_row).tolist(),
        }
        if "alpha_sum" in s:
            out["alpha"] = (s["alpha_sum"] / n_batch).tolist()
        if "p_sum" in s:
            n_gated = s["_n_gated"].clamp_min(1)
            out["p_mean"] = (s["p_sum"] / n_gated).tolist()
            out["p_low_frac"] = (s["p_low_sum"] / n_gated).tolist()
            out["ib_penalty"] = float(s["pen_sum"] / n_batch)
        return out


# ---------------------------------------------------------------------------
# Model-level helpers (the trainer talks to the model through these).
# ---------------------------------------------------------------------------
def _sparse_modules(model: nn.Module):
    for m in model.modules():
        s = getattr(m, "sparse", None)
        if isinstance(s, SparseAttn):
            yield s


def set_progress(model: nn.Module, progress: float) -> None:
    """Tell every sparse-attention module how far training has got (0..1)."""
    p = float(min(1.0, max(0.0, progress)))
    for s in _sparse_modules(model):
        s.progress.fill_(p)


def set_ib_epoch(model: nn.Module, epoch: int) -> None:
    """Tell every gate which (0-based) epoch it is, for ``ib_r_epochs``."""
    for s in _sparse_modules(model):
        s.ib_epoch = int(epoch)


def ib_penalty(model: nn.Module) -> Optional[torch.Tensor]:
    """Mean IB penalty over the layers that produced one in this forward."""
    terms = [s.ib_penalty for s in _sparse_modules(model)
             if s.ib_penalty is not None]
    if not terms:
        return None
    return torch.stack(terms).mean()


def set_diagnostics(model: nn.Module, on: bool) -> None:
    for s in _sparse_modules(model):
        s.collect_diagnostics = on
        if on:
            s.reset_diagnostics()


def collect_stats(model: nn.Module) -> list:
    """Per-layer diagnostics, in layer order: [{...}, ...] (empty if none)."""
    return [s.stats() for s in _sparse_modules(model)]
