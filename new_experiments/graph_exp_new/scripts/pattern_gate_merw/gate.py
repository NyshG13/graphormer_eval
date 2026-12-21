"""Attach the IB gate to EXP 3's model without editing its source.

EXP 3's attention classes (``HopMaskedMHA``, ``MultiHopMaskedMHA``) turn scores
into weights with ``F.softmax`` (or ``_grouped_hop_softmax``). ``attach`` replaces
the module-level name ``F`` with a pass-through that hands those calls, and only
those made by an attention module's own forward, to a :class:`Tap`. The tap adds
the gate's log-mask to the scores and calls the real softmax. MERW's path
attention and the cross-hop mixer are left alone.

Pairs a head may not attend to arrive as -inf, so the tap knows the allowed pairs
exactly. The self pair (hop 0) is never gated. The gate itself is
``scripts/struct_sparse/sparse_attn.py``, unchanged from the pattern-gate branch.

With ``cfg=None`` nothing is gated and the output is bitwise unchanged; the tap
only records the attention, which is how the softmax control is measured.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import torch  # noqa: E402

from scripts.struct_sparse.sparse_attn import SparseAttn  # noqa: E402

_ACTIVE = []                   # innermost attention forward; None = hands off


class _Functional:
    """torch.nn.functional, except that softmax goes through the active tap."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def softmax(self, input, dim=None, **kw):
        tap = _ACTIVE[-1] if _ACTIVE else None
        if tap is None:
            return self._real.softmax(input, dim=dim, **kw)
        if dim not in (-1, input.dim() - 1):
            raise RuntimeError("unexpected softmax inside an attention module")
        return tap.softmax(input, self._real)


class Tap:
    def __init__(self, sparse, record: bool):
        self.sparse, self.record = sparse, record
        self.last = None                     # ({"gate", "attention"}, allowed)

    def begin(self):
        self.u = self.gate = self.allowed = self.attn = None

    def _gate(self, scores, allowed):
        """Gate one view; several views of a pair share one sampled mask."""
        s = self.sparse
        if s is None:
            self.allowed = allowed if self.allowed is None else self.allowed | allowed
            return scores
        scores = scores.float()
        if s.training and self.u is None:
            self.u = torch.rand_like(scores)
        g = s.gate_logits(scores, allowed)
        self.gate = g if self.gate is None else torch.where(allowed, g, self.gate)
        self.allowed = allowed if self.allowed is None else self.allowed | allowed
        return s.gate_scores(scores, allowed, self.u)[0]

    def _keep(self, attn):
        if self.record or (self.sparse is not None and self.sparse.collect_diagnostics):
            a = torch.nan_to_num(attn.detach(), nan=0.0)
            self.attn = a if self.attn is None else self.attn + a
        return attn

    def softmax(self, scores, F):
        allowed = scores != float("-inf")
        return self._keep(F.softmax(self._gate(scores, allowed), dim=-1))

    def grouped(self, original, scores, hop_index, K):
        allowed = (hop_index < K).unsqueeze(1).expand_as(scores)
        return self._keep(original(self._gate(scores, allowed), hop_index, K))

    def end(self):
        s = self.sparse
        if s is not None:
            N = self.allowed.shape[-1]
            diag = torch.eye(N, dtype=torch.bool, device=self.allowed.device)
            diag = diag.view(1, 1, N, N)
            p = torch.sigmoid(self.gate)
            s.ib_penalty = s._kl_penalty(p, self.allowed & ~diag)
            if s.collect_diagnostics:
                with torch.no_grad():
                    s._accumulate(self.attn, self.allowed, diag, p)
        if self.record:
            rec = {"attention": self.attn}
            if s is not None:
                rec["gate"] = self.gate
            self.last = (rec, self.allowed)
        self.u = self.gate = self.attn = None


def _route(module, tap):
    """While ``module.forward`` runs, its softmax calls go to ``tap``."""
    original = module.forward

    def forward(*args, **kw):
        if tap is not None:
            tap.begin()
        _ACTIVE.append(tap)
        try:
            out = original(*args, **kw)
        finally:
            _ACTIVE.pop()
        if tap is not None:
            tap.end()
        return out
    module.forward = forward


def attach(model, module, cfg=None, record=False) -> list:
    """Add a gate (``cfg``) and/or a recorder to every attention layer.

    ``module`` is the Python module the model's classes come from. The gate's
    parameters live in ``attn.sparse``, so they are trained, saved and loaded with
    the model. Creating them draws no random numbers: the rest of the model keeps
    EXP 3's initialisation. Returns the taps, in layer order.
    """
    if not isinstance(module.F, _Functional):
        module.F = _Functional(module.F)
    taps = []
    for layer in model.layers:
        attn = layer.attn
        sparse = None
        if cfg is not None and cfg.enabled:
            sparse = SparseAttn(cfg, attn.num_heads).to(attn.q_proj.weight.device)
            attn.sparse = sparse
        tap = Tap(sparse, record)
        _route(attn, tap)
        if hasattr(attn, "_grouped_hop_softmax"):
            original = attn._grouped_hop_softmax
            attn._grouped_hop_softmax = (
                lambda s, h, K, o=original, t=tap: t.grouped(o, s, h, K))
        if getattr(attn, "head_mixer", None) is not None:
            _route(attn.head_mixer, None)
        taps.append(tap)
    return taps
