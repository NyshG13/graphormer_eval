"""Switch single channels of a trained hop-masked model off at test time.

Works on the four model files used by the reported checkpoints without editing any
of them: it wraps modules, and replaces the model file's ``F`` by a proxy whose
softmax shows the engine the attention weights. With nothing off, every number is
bitwise the model's own.

Channels (``off`` maps a channel to 'zero' or 'mean'):
  head:<h>        head h's output, before the head mixer / out_proj, in every layer
  msg:<bin>       what restricted heads receive from nodes in that hop bin (the
                  weights are removed after the softmax, not re-normalised)
  msg:global      everything the global head(s) receive
  path            the whole path term (same as gate = 0)
  path_content    the per-edge sum in the path embedding; the distance term stays
  edge            the bond encoder's output inside the path embedding
  edge_bias       the bond bias on the attention scores
  node            the node encoder's output (structural encodings are added later)
  rwse, rrwp      the RWSE node projection; the RRWP attention bias
  gcn             Cora: the fixed 2-hop smoothing branch next to the transformer
'mean' puts in the channel's average over the test set (collect() measures it).
"""

from __future__ import annotations

import contextlib
import sys

import torch
import torch.nn.functional as F

BINS = ("self", "1", "2", "3-5", "6-10", "11+")
MSG = BINS + ("global",)


def bin_of(k: int) -> int:
    return 0 if k == 0 else 1 if k == 1 else 2 if k == 2 else 3 if k <= 5 else (
        4 if k <= 10 else 5)


def head_group(hops) -> str:
    """Bin of a head: the one holding most of its hops (self ignored). A head with a
    tie has no bin and gets its own name, e.g. {0,1,2,3} -> 'hops 1-3'."""
    if hops is None:
        return "global"
    hs = [k for k in hops if k > 0]
    if not hs:
        return "self"
    n = [sum(bin_of(k) == b for k in hs) for b in range(len(BINS))]
    top = [b for b, c in enumerate(n) if c == max(n)]
    return BINS[top[0]] if len(top) == 1 else f"hops {min(hs)}-{max(hs)}"


class _FProxy:
    def __init__(self, engine):
        self._e = engine

    def __getattr__(self, name):
        return getattr(F, name)

    def softmax(self, x, dim=None, **kw):
        return self._e._softmax(F.softmax(x, dim=dim, **kw))


class _Mean:
    def __init__(self):
        self.s, self.n = 0.0, 0.0

    def add(self, total, n):
        self.s, self.n = self.s + total.detach().double().cpu(), self.n + float(n)

    def value(self):
        return self.s / max(self.n, 1.0)


class Engine:
    def __init__(self, model):
        self.model, self.mod = model, sys.modules[type(model).__module__]
        if getattr(model, "mask_type", "shortest_path") != "shortest_path":
            raise NotImplementedError("only shortest_path hop masks")
        for a in ("multihop_attn", "use_moe_gating", "use_virtual_node", "use_merw",
                  "blend_adj_power", "use_edge_features", "use_rrwp", "degree_scaler",
                  "use_alternating"):
            if getattr(model, a, False):
                raise NotImplementedError(f"the checkpoint uses {a}: add a channel for it")
        if getattr(model, "post_gat", None) is not None:
            raise NotImplementedError("post-GAT layers: add a channel for them")
        self.attn = [l.attn for l in model.layers]
        self.L, self.H = len(self.attn), model.num_heads
        self.hop_sets = [None if s is None else list(s) for s in model.head_hop_sets]
        self.is_global = torch.tensor([s is None for s in self.hop_sets])
        self.off, self.means, self.acc = {}, {}, None
        self.cur = self.only = self.captured = None
        self.pair_bin = self.node_mask = None
        self.present = set()
        self._undo = []
        self._install()

    # ------------------------------------------------------------ installing
    def _set(self, obj, name, value):
        d = obj.__dict__
        had, old = name in d, d.get(name)
        object.__setattr__(obj, name, value) if not isinstance(obj, type(sys)) else \
            setattr(obj, name, value)
        self._undo.append((obj, name, had, old))

    def _hook(self, module, fn):
        self._undo.append((module.register_forward_hook(fn), None, None, None))

    def close(self):
        for obj, name, had, old in reversed(self._undo):
            if name is None:
                obj.remove()
            elif had:
                obj.__dict__[name] = old
            else:
                del obj.__dict__[name]
        self._undo = []

    def _install(self):
        m, mod = self.model, self.mod
        self._set(mod, "F", _FProxy(self))
        self._undo.append((m.register_forward_pre_hook(self._pre), None, None, None))
        for i, a in enumerate(self.attn):
            self._set(a, "forward", self._attn_forward(i, a.forward))
        if hasattr(mod, "_mix_heads"):
            orig = mod._mix_heads
            self._set(mod, "_mix_heads",
                      lambda md, out, *x, **k: orig(md, self._edit(out), *x, **k))
        else:
            for a in self.attn:
                self._undo.append((a.out_proj.register_forward_pre_hook(self._flat),
                                   None, None, None))
        self._hook(m.encoder, self._vector("node"))
        if getattr(m, "rwse_proj", None) is not None:
            self._hook(m.rwse_proj, self._vector("rwse"))
        for i, a in enumerate(self.attn):
            if getattr(a, "rrwp_bias", None) is not None:
                self._hook(a.rrwp_bias, self._pairs(f"rrwp:{i}", "rrwp"))
        if getattr(m, "use_path_embeddings", False):
            embedders = [m.path_embedder] + list(getattr(m, "path_embedders_extra", None) or [])
            for j, e in enumerate(embedders):
                self._hook(e, self._pairs(f"path:{j}", "path"))
                self._set(e, "_edge_pos_terms", self._edge_terms(j, e._edge_pos_terms))
                if "edge" in e.terms:
                    self._hook(e.edge_enc, self._vector("edge", f"edge:{j}"))
        if getattr(m, "use_edge_bias", False):
            orig_b = m._build_edge_bias

            def biased(*a, **k):
                out = orig_b(*a, **k)
                if out is not None:
                    self.present.add("edge_bias")
                    if "edge_bias" in self.off:
                        out = out * 0
                return out
            self._set(m, "_build_edge_bias", biased)
        if getattr(m, "sgc_alpha", 0.0) > 0:
            orig_s = m._sgc_propagate

            def sgc(x0, dist_masks, nm):
                out = orig_s(x0, dist_masks, nm)
                self._size("size:gcn", out, nm)
                return self._replace("gcn", "gcn", out, nm)
            self._set(m, "_sgc_propagate", sgc)
            self._hook(m.layers[-1], lambda md, a, out: self._size(
                "size:trunk", out, self.node_mask))

    # ------------------------------------------------------------ replacing
    def _replace(self, channel, key, out, mask=None):
        """out (..., D); mask: which rows are real (None = all)."""
        self.present.add(channel)
        if self.acc is not None:
            o = out.float()
            o = o.reshape(-1, o.shape[-1]) if mask is None else o[mask]
            self.acc.setdefault(key, _Mean()).add(o.sum(0), o.shape[0])
        how = self.off.get(channel)
        if how is None:
            return out
        if how == "zero":
            return out * 0
        new = self.means[key].to(out.device, out.dtype).expand_as(out)
        return new.clone() if mask is None else new * mask.unsqueeze(-1).to(out.dtype)

    def _size(self, key, x, mask):
        if self.acc is not None:
            v = x[mask].float()
            self.acc.setdefault(key, _Mean()).add((v ** 2).sum(), v.numel())

    def _vector(self, channel, key=None):
        return lambda module, args, out: self._replace(channel, key or channel, out)

    def _pairs(self, key, channel):
        def f(module, args, out):
            nm = self.node_mask
            return self._replace(channel, key, out, nm[:, :, None] & nm[:, None, :])
        return f

    def _edge_terms(self, j, orig):
        def f(Ein, Pin, k):
            T = orig(Ein, Pin, k)                  # (E + 1, d); the last row is 'no edge'
            self.present.add("path_content")
            key = f"path_content:{j}:{k}"
            if self.acc is not None:
                self.acc.setdefault(key, _Mean()).add(T[:-1].sum(0), T.shape[0] - 1)
            how = self.off.get("path_content")
            if how == "zero":
                return T * 0
            if how == "mean":
                T = self.means[key].to(T.device, T.dtype).expand_as(T).clone()
                T[-1] = 0
            return T
        return f

    # ------------------------------------------------------------ attention
    def _pre(self, module, args):
        d = args[1]
        K = d.shape[1]
        idx = d.argmax(1)
        idx[~d.bool().any(1)] = K                  # beyond the last hop / unreachable
        table = torch.tensor([bin_of(k) for k in range(K + 1)], device=d.device)
        self.pair_bin, self.node_mask = table[idx], args[2]

    def _attn_forward(self, i, orig):
        def f(*args, **kw):
            self.cur, self.seen = i, False
            out = orig(*args, **kw)
            if self.acc is not None:
                self._promoted(i, args[1], args[2])
                acc = self.acc
                for g in MSG:                       # each bin's share of the head outputs
                    self.only, self.seen, self.acc = g, False, None
                    orig(*args, **kw)
                    self.acc = acc
                    self._add_heads(f"msg:{g}:{i}", self.captured)
                self.only = None
            self.cur = None
            return out
        return f

    def _promoted(self, i, mask, nm):
        """Share of graphs in which a restricted head may attend everywhere."""
        pad = ~(nm[:, None, :, None] & nm[:, None, None, :])
        full = (mask | pad).flatten(2).all(-1)      # (B, H)
        self.acc.setdefault(f"promoted:{i}", _Mean()).add(full.double().sum(0), full.shape[0])

    def _keep(self, drop, dev):
        """(B, H, N, N) bool: attention weights that stay when bins ``drop`` go."""
        glob = self.is_global.to(dev).view(1, -1, 1, 1)
        hit = torch.zeros_like(self.pair_bin, dtype=torch.bool)
        for g in drop:
            if g != "global":
                hit |= self.pair_bin == BINS.index(g)
        return torch.where(glob, torch.tensor("global" not in drop, device=dev),
                           ~hit[:, None])

    def _softmax(self, attn):
        if (self.cur is None or self.seen or attn.dim() != 4 or attn.shape[1] != self.H
                or attn.shape[2] != attn.shape[3]):
            return attn
        self.seen = True
        if self.acc is not None and self.only is None:
            a = torch.nan_to_num(attn.float(), nan=0.0)
            for b, name in enumerate(BINS):
                self.acc.setdefault(f"mass:{name}:{self.cur}", _Mean()).add(
                    (a * (self.pair_bin == b)[:, None]).sum((0, 2, 3)), self.node_mask.sum())
        drop = ([g for g in MSG if g != self.only] if self.only is not None else
                [c[4:] for c in self.off if c.startswith("msg:")])
        if drop:
            attn = torch.nan_to_num(attn, nan=0.0) * self._keep(drop, attn.device).to(attn.dtype)
        return attn

    def _add_heads(self, key, out):
        o = out.float() * self.node_mask[:, None, :, None]
        self.acc.setdefault(key, _Mean()).add(o.sum((0, 2)), self.node_mask.sum())

    def _flat(self, module, args):
        x = args[0]
        B, N, D = x.shape
        out = self._edit(x.view(B, N, self.H, D // self.H).transpose(1, 2))
        return (out.transpose(1, 2).reshape(B, N, D),) + tuple(args[1:])

    def _edit(self, out):
        """out (B, H, N, D): the per-head outputs."""
        if self.only is not None:
            self.captured = out
            return out
        i = self.cur
        if self.acc is not None:
            self._add_heads(f"head:{i}", out)
        nm = self.node_mask[:, None, :, None].to(out.dtype)
        for c, how in self.off.items():
            if c.startswith("msg:") and how == "mean":
                out = out + self.means[f"{c}:{i}"].to(out.device, out.dtype)[None, :, None] * nm
        heads = [(int(c[5:]), how) for c, how in self.off.items() if c.startswith("head:")]
        if heads:
            out = out.clone()
            for h, how in heads:
                out[:, h] = 0 if how == "zero" else (
                    self.means[f"head:{i}"][h].to(out.device, out.dtype) * nm[:, 0])
        return out

    # ------------------------------------------------------------ public
    @contextlib.contextmanager
    def switched_off(self, off: dict):
        self.off = dict(off)
        try:
            yield
        finally:
            self.off = {}

    @contextlib.contextmanager
    def collect(self):
        """Forward passes inside measure every channel's mean over real nodes/pairs."""
        self.acc = {}
        try:
            yield
        finally:
            acc, self.acc = self.acc, None
        self.means = {k: v.value() for k, v in acc.items()}

    def head_groups(self) -> dict:
        out = {}
        for h, s in enumerate(self.hop_sets):
            out.setdefault(head_group(s), []).append(h)
        return out

    def summary(self) -> dict:
        """Learned gates, attention mass per bin and promotion, from the last collect()."""
        sd = self.model.state_dict()
        mass = {b: torch.stack([self.means[f"mass:{b}:{i}"] for i in range(self.L)])
                for b in BINS}                      # (layers, heads)
        restricted = ~self.is_global
        return {
            "hop_sets": self.hop_sets, "head_groups": self.head_groups(),
            "path_gates": [float(v) for k, v in sd.items() if k.endswith("path_gate_scale")],
            "gcn_share": float(getattr(self.model, "sgc_alpha", 0.0)),
            "gcn_size": (float((self.means["size:gcn"] / self.means["size:trunk"]) ** .5)
                         if "size:gcn" in self.means else None),
            "attention_mass": {b: v.mean(0).tolist() for b, v in mass.items()},
            "attention_mass_restricted": {b: float(v[:, restricted].mean())
                                          for b, v in mass.items()} if restricted.any() else {},
            "promoted": torch.stack([self.means[f"promoted:{i}"] for i in range(self.L)])
            .mean(0).tolist(),
        }
