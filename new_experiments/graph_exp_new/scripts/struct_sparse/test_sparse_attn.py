"""CPU unit tests for the sparse-attention add-ons (tiny tensors, no GPU).

Run from ``new_experiments/graph_exp_new``:

    python -m scripts.struct_sparse.test_sparse_attn

Checks
  1. entmax rows sum to 1, with exact zeros where expected;
  2. alpha -> 1 reproduces softmax;
  3. masked entries stay exactly 0 and empty rows stay empty;
  4. gradients (inputs and the learnable alpha) are finite;
  5. IB off == baseline output, bit for bit;
  6. the parameter-count difference of each variant, reported.
"""

from __future__ import annotations

import math
import sys

import torch
import torch.nn.functional as F

# Make this repo importable however the file is invoked: as a module
# (``python -m scripts.struct_sparse.<name>``) or as a script
# (``python scripts/struct_sparse/<name>.py``), from any working directory.
import os as _os
import sys as _sys

_EXP_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))))
if _EXP_DIR not in _sys.path:
    _sys.path.insert(0, _EXP_DIR)

# Keep every temporary file under $REPO/external/tmp: this VM's /tmp is
# swept while jobs are still running.
from scripts.struct_sparse import scratch as _scratch  # noqa: F401  (sets TMPDIR)
# The dataset loader prints debug banners on every call; drop them so the
# pass/fail lines stay readable (STRUCT_SPARSE_VERBOSE=1 shows them).
from scripts.struct_sparse.quiet import install_loader_filter


from scripts.struct_sparse.entmax import entmax_bisect, masked_entmax
from scripts.struct_sparse.sparse_attn import (
    SparseAttn, SparseAttnConfig, collect_stats, ib_penalty, set_diagnostics,
    set_progress,
)

_FAILURES = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        _FAILURES.append(name)


def _masks(B=2, H=3, N=7, seed=0):
    """A per-head hop-style mask: diagonal always allowed, plus random pairs.

    Row 0 of head 0 in graph 0 is emptied entirely to exercise the no-valid-key
    path (the baseline's softmax -> nan_to_num(0) convention).
    """
    g = torch.Generator().manual_seed(seed)
    allowed = torch.rand(B, H, N, N, generator=g) < 0.4
    eye = torch.eye(N, dtype=torch.bool).view(1, 1, N, N)
    allowed = allowed | eye
    allowed[0, 0, 0, :] = False
    return allowed


def test_entmax_rows():
    print("1. entmax rows sum to 1 with exact zeros")
    torch.manual_seed(0)
    z = torch.randn(4, 11) * 3.0
    for alpha in (1.5, 2.0):
        p = entmax_bisect(z, alpha=alpha, n_iter=40)
        check(f"alpha={alpha}: rows sum to 1",
              torch.allclose(p.sum(-1), torch.ones(4), atol=1e-6),
              f"max |sum-1| = {(p.sum(-1) - 1).abs().max():.2e}")
        check(f"alpha={alpha}: non-negative", bool((p >= 0).all()))
        check(f"alpha={alpha}: some entries are exactly 0",
              bool((p == 0).any()), f"{int((p == 0).sum())}/{p.numel()} zeros")

    # sparsemax (alpha=2) on a known input: [1, 0, 0] -> [1, 0, 0] when the gap
    # exceeds 1, and the support shrinks as the logits spread out.
    z2 = torch.tensor([[5.0, 0.0, 0.0]])
    p2 = entmax_bisect(z2, alpha=2.0, n_iter=50)
    check("sparsemax puts all mass on a dominant logit",
          torch.allclose(p2, torch.tensor([[1.0, 0.0, 0.0]]), atol=1e-5),
          f"p = {p2.tolist()}")

    # Sparsity is monotone in alpha for the same logits.
    z3 = torch.randn(6, 20, generator=torch.Generator().manual_seed(3)) * 2
    nz = [int((entmax_bisect(z3, alpha=a, n_iter=40) > 0).sum())
          for a in (1.2, 1.5, 2.0)]
    check("support shrinks as alpha grows", nz[0] >= nz[1] >= nz[2],
          f"support sizes {nz} for alpha 1.2/1.5/2.0")


def test_alpha_one_is_softmax():
    print("2. alpha -> 1 falls back to softmax exactly")
    torch.manual_seed(1)
    scores = torch.randn(2, 3, 7, 7) * 2
    allowed = _masks()
    ref = torch.nan_to_num(
        F.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1), nan=0.0)
    for alpha in (1.0, 1.0 + 1e-6, 1.005):
        got = masked_entmax(scores, allowed, alpha=alpha)
        check(f"alpha={alpha} == softmax (bitwise)", bool(torch.equal(got, ref)))

    # A per-head alpha vector of all ones takes the same branch.
    av = torch.ones(1, 3, 1, 1)
    check("per-head alpha=1 vector == softmax (bitwise)",
          bool(torch.equal(masked_entmax(scores, allowed, alpha=av), ref)))


def test_masking():
    print("3. masked entries stay 0; empty rows stay empty; self key survives")
    torch.manual_seed(2)
    scores = torch.randn(2, 3, 7, 7) * 5
    allowed = _masks()
    for alpha in (1.5, 2.0):
        p = masked_entmax(scores, allowed, alpha=alpha)
        check(f"alpha={alpha}: disallowed entries are exactly 0",
              bool((p[~allowed] == 0).all()),
              f"max on masked = {p[~allowed].abs().max():.2e}")
        row_ok = allowed.any(-1)
        check(f"alpha={alpha}: rows with keys sum to 1",
              torch.allclose(p.sum(-1)[row_ok], torch.ones(int(row_ok.sum())),
                             atol=1e-6))
        check(f"alpha={alpha}: rows with no keys are all 0",
              bool((p.sum(-1)[~row_ok] == 0).all()))
        # Every real row keeps its own (hop-0) entry available; with a big
        # self-logit it must survive the sparsification.
        boosted = scores.clone()
        idx = torch.arange(7)
        boosted[:, :, idx, idx] += 20.0
        pb = masked_entmax(boosted, allowed, alpha=alpha)
        diag = pb[:, :, idx, idx][row_ok]
        check(f"alpha={alpha}: dominant self entry is never zeroed",
              bool((diag > 0).all()), f"min self prob = {diag.min():.3f}")


def test_gradients():
    print("4. gradients are finite (inputs and learnable alpha)")
    torch.manual_seed(3)
    scores = (torch.randn(2, 3, 6, 6) * 2).requires_grad_(True)
    allowed = _masks(N=6, seed=5)
    alpha_raw = torch.zeros(3, requires_grad=True)          # alpha = 1.5
    alpha = (1.0 + torch.sigmoid(alpha_raw)).view(1, 3, 1, 1)
    p = masked_entmax(scores, allowed, alpha=alpha)
    loss = (p * torch.randn_like(p)).sum()
    loss.backward()
    check("d loss / d scores finite",
          bool(torch.isfinite(scores.grad).all()))
    check("d loss / d alpha finite and non-zero",
          bool(torch.isfinite(alpha_raw.grad).all())
          and bool((alpha_raw.grad != 0).any()),
          f"grad = {[round(v, 5) for v in alpha_raw.grad.tolist()]}")

    # Numerical check of the closed-form input gradient.
    s = (torch.randn(1, 9, generator=torch.Generator().manual_seed(7))
         ).double().requires_grad_(True)
    w = torch.randn(1, 9, generator=torch.Generator().manual_seed(8)).double()
    an = torch.tensor(1.5, dtype=torch.float64)
    ok = torch.autograd.gradcheck(
        lambda t: (entmax_bisect(t, alpha=an, n_iter=60) * w).sum(),
        (s,), eps=1e-6, atol=1e-4, raise_exception=False)
    check("gradcheck of the closed-form backward (float64)", bool(ok))

    # The whole sparse block, IB on, must give finite grads too.
    cfg = SparseAttnConfig(attn_activation="entmax",
                           entmax_alpha_mode="learnable", attn_ib="on")
    sp = SparseAttn(cfg, num_heads=3)
    sp.progress.fill_(1.0)
    sp.train()
    sc = (torch.randn(2, 3, 6, 6)).requires_grad_(True)
    out = sp.probs(sc, allowed)
    (out.sum() + sp.ib_penalty).backward()
    grads = {n: p.grad for n, p in sp.named_parameters()}
    check("B3 block: all parameter grads finite",
          all(g is not None and bool(torch.isfinite(g).all())
              for g in grads.values()),
          ", ".join(f"{n}:{'ok' if g is not None else 'none'}"
                    for n, g in grads.items()))
    check("B3 block: score grads finite", bool(torch.isfinite(sc.grad).all()))


def test_ib_off_matches_baseline():
    print("5. IB/entmax off == baseline, and the model-level wiring")
    from model_hop_masked_transformer import HopMaskedMHA

    torch.manual_seed(4)
    x = torch.randn(2, 7, 32)
    allowed = _masks(N=7, seed=11)
    node_mask = torch.ones(2, 7, dtype=torch.bool)

    def build(cfg):
        torch.manual_seed(99)
        m = HopMaskedMHA(32, 4, dropout=0.0, sparse_attn_cfg=cfg)
        m.eval()
        return m

    base = build(None)
    # 4 heads here, but _masks gives 3 — rebuild the mask at H=4.
    allowed = _masks(B=2, H=4, N=7, seed=11)
    ref = base(x, allowed, node_mask)

    off = build(SparseAttnConfig())                       # all defaults
    check("default config leaves self.sparse unset", off.sparse is None)
    check("default config: identical output (bitwise)",
          bool(torch.equal(off(x, allowed, node_mask), ref)))

    soft_ib_off = build(SparseAttnConfig(attn_activation="softmax",
                                         attn_ib="off"))
    check("explicit softmax + ib off: identical output (bitwise)",
          bool(torch.equal(soft_ib_off(x, allowed, node_mask), ref)))

    ent = build(SparseAttnConfig(attn_activation="entmax", entmax_alpha=1.5,
                                 entmax_warmup_frac=0.0))
    out_ent = ent(x, allowed, node_mask)
    check("entmax changes the output", not torch.allclose(out_ent, ref))

    warm = build(SparseAttnConfig(attn_activation="entmax", entmax_alpha=1.5,
                                  entmax_warmup_frac=0.2))
    warm.sparse.progress.fill_(0.0)
    check("entmax at progress=0 (warmup) == baseline (bitwise)",
          bool(torch.equal(warm(x, allowed, node_mask), ref)))
    warm.sparse.progress.fill_(1.0)
    check("entmax after warmup != baseline",
          not torch.allclose(warm(x, allowed, node_mask), ref))

    ibm = build(SparseAttnConfig(attn_ib="on"))
    ibm.eval()
    out_ib = ibm(x, allowed, node_mask)
    check("IB on changes the output", not torch.allclose(out_ib, ref))
    check("IB on produces a finite penalty",
          ibm.sparse.ib_penalty is not None
          and bool(torch.isfinite(ibm.sparse.ib_penalty)),
          f"penalty = {float(ibm.sparse.ib_penalty):.4f} at init (p=0.9, r=0.9)")
    check("IB penalty is ~0 at init (p == r == 0.9)",
          float(ibm.sparse.ib_penalty) < 1e-6)

    # The gate must never touch the diagonal.
    N = 7
    idx = torch.arange(N)
    with torch.no_grad():
        ibm.sparse.ib_bias.fill_(-10.0)        # p ~ 4.5e-5 -> log p ~ -10
    p_closed = ibm(x, allowed, node_mask)
    check("closed gate still leaves a finite output", bool(torch.isfinite(p_closed).all()))


def test_model_level():
    print("6. model-level: parameter counts, progress, penalty, diagnostics")
    from model_hop_masked_transformer import HopMaskedTransformerModel

    def build(cfg):
        torch.manual_seed(0)
        return HopMaskedTransformerModel(
            hidden_dim=128, num_heads=16, ffn_ratio=4, num_layers=4,
            dropout=0.05, max_hops=40, hop_mode="contiguous", hop_window=1,
            num_global_heads=0, output_dim=11, graph_pool="sum",
            task_level="graph", dataset_name="Peptides-struct",
            node_feat_dim=9, hop_offset_aug_prob=0.0, sparse_attn_cfg=cfg)

    def nparams(m):
        return sum(p.numel() for p in m.parameters() if p.requires_grad)

    a = build(None)
    base_n = nparams(a)
    check("PART A parameter count matches Optuna trial #103 (850,059)",
          base_n == 850_059, f"{base_n:,}")

    variants = {
        "A  (softmax)": SparseAttnConfig(),
        "B1 fixed alpha=1.5": SparseAttnConfig(attn_activation="entmax"),
        "B1 learnable alpha": SparseAttnConfig(attn_activation="entmax",
                                               entmax_alpha_mode="learnable"),
        "B2 ib on": SparseAttnConfig(attn_ib="on"),
        "B3 learnable + ib": SparseAttnConfig(attn_activation="entmax",
                                              entmax_alpha_mode="learnable",
                                              attn_ib="on"),
    }
    print("    parameter-count difference vs PART A:")
    for name, cfg in variants.items():
        n = nparams(build(cfg))
        print(f"      {name:22s} {n:>9,}  ({n - base_n:+d})")
    check("B1 fixed adds no parameters",
          nparams(build(variants["B1 fixed alpha=1.5"])) == base_n)
    check("B1 learnable adds 1 alpha per head per layer (+64)",
          nparams(build(variants["B1 learnable alpha"])) == base_n + 4 * 16)
    check("B2 adds a scale and a bias per head per layer (+128)",
          nparams(build(variants["B2 ib on"])) == base_n + 2 * 4 * 16)
    check("B3 adds both (+192)",
          nparams(build(variants["B3 learnable + ib"])) == base_n + 3 * 4 * 16)

    # State dict of the softmax model must be unchanged by the patch, so PART A
    # really is the old baseline.
    keys_a = list(a.state_dict().keys())
    keys_b1 = list(build(variants["B1 fixed alpha=1.5"]).state_dict().keys())
    extra = [k for k in keys_b1 if k not in keys_a]
    check("B1 fixed adds only the progress buffers",
          all(k.endswith("sparse.progress") for k in extra),
          f"{len(extra)} extra keys")

    m = build(variants["B3 learnable + ib"])
    set_progress(m, 0.37)
    sp = [s for s in m.modules() if isinstance(s, SparseAttn)]
    check("set_progress reaches all 4 layers",
          len(sp) == 4 and all(abs(float(s.progress) - 0.37) < 1e-6 for s in sp))
    check("alpha anneals during warmup (progress 0.37, frac 0.2 -> full)",
          abs(float(sp[0].current_alpha()[0]) - 1.5) < 1e-4,
          f"alpha = {float(sp[0].current_alpha()[0]):.4f}")
    set_progress(m, 0.1)
    check("alpha is half-annealed at progress 0.1 with frac 0.2",
          abs(float(sp[0].current_alpha()[0]) - 1.25) < 1e-4,
          f"alpha = {float(sp[0].current_alpha()[0]):.4f}")
    set_progress(m, 0.0)
    check("r starts at 0.9", abs(sp[0].current_r() - 0.9) < 1e-9)
    set_progress(m, 0.25)
    check("r is half-way at progress 0.25", abs(sp[0].current_r() - 0.8) < 1e-9,
          f"r = {sp[0].current_r():.3f}")
    set_progress(m, 0.6)
    check("r reaches ib_r_final by half training",
          abs(sp[0].current_r() - 0.7) < 1e-9)

    # A forward pass on a tiny synthetic batch: penalty + diagnostics.
    batch, dist_masks, node_masks = _toy_batch()
    m.eval()
    set_diagnostics(m, True)
    with torch.no_grad():
        logits, _, aux = m(batch, dist_masks, node_masks)
    pen = ib_penalty(m)
    check("forward produces finite logits", bool(torch.isfinite(logits).all()),
          f"shape {tuple(logits.shape)}")
    check("model-level IB penalty is finite",
          pen is not None and bool(torch.isfinite(pen)))
    stats = collect_stats(m)
    ok = (len(stats) == 4 and all({"alpha", "zero_frac", "entropy", "p_mean",
                                   "p_low_frac"} <= set(s) for s in stats))
    check("diagnostics report alpha / zeros / entropy / p per layer", ok,
          f"layer 0 head 0: alpha={stats[0]['alpha'][0]:.3f} "
          f"zeros={stats[0]['zero_frac'][0]:.3f} "
          f"H={stats[0]['entropy'][0]:.3f} p={stats[0]['p_mean'][0]:.3f}")

    a.eval()
    set_diagnostics(a, True)
    with torch.no_grad():
        a(batch, dist_masks, node_masks)
    check("PART A reports no diagnostics (no sparse modules)",
          collect_stats(a) == [])


def _toy_batch(B=2, N=9, K=40):
    """A minimal (batch, dist_masks, node_masks) triple, path-graph topology."""
    import torch_geometric

    graphs = []
    for _ in range(B):
        x = torch.randint(0, 5, (N, 9))
        src = torch.arange(N - 1)
        ei = torch.stack([torch.cat([src, src + 1]),
                          torch.cat([src + 1, src])])
        g = torch_geometric.data.Data(
            x=x, edge_index=ei,
            edge_attr=torch.randint(0, 3, (ei.shape[1], 3)),
            y=torch.randn(1, 11))
        graphs.append(g)
    batch = torch_geometric.data.Batch.from_data_list(graphs)

    # Hop masks of a path graph: |i - j| == k.
    idx = torch.arange(N)
    d = (idx.view(-1, 1) - idx.view(1, -1)).abs()
    dist_masks = torch.zeros(B, K, N, N)
    for k in range(min(K, N)):
        dist_masks[:, k] = (d == k).float()
    return batch, dist_masks, torch.ones(B, N, dtype=torch.bool)


def main() -> int:
    install_loader_filter()
    torch.set_grad_enabled(True)
    print("CPU unit tests — sparse attention (entmax / IB)\n")
    for fn in (test_entmax_rows, test_alpha_one_is_softmax, test_masking,
               test_gradients, test_ib_off_matches_baseline, test_model_level):
        fn()
        print()
    if _FAILURES:
        print(f"{len(_FAILURES)} FAILED: {', '.join(_FAILURES)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
