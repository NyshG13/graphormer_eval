"""torch-version compatibility and baseline-equivalence checks (CPU, seconds).

The training VM runs torch 1.13.1 / python 3.10.12 / CUDA 11.7, which rejects a
tuple ``dim`` for ``.any()`` / ``.all()``:

    TypeError: any() received an invalid combination of arguments - got (dim=tuple)

``model_hop_masked_transformer._build_per_head_mask`` hit that.  Note on
provenance: **this branch did not write that line** — it arrived with commit
32c09a9 ("bugfixes and experiment configs", 2026-07-07), long before the
branch point at e1f01e8, and ``git diff e1f01e8...struct-sparse-attn`` does not
touch ``_build_per_head_mask``.  The same line is fixed the same way on branch
``path_experiments`` (commit cf8903a).  It is a pre-existing incompatibility
that blocks PART A as much as PART B, so it is fixed here too, via
``torch_compat.any_dims``.

Because ``_build_per_head_mask`` is core code shared with PART A, this file
proves the change is inert:

    1. ``any_dims`` / ``all_dims`` agree with a reference reduction, and with
       native tuple-dim ``any`` / ``all`` wherever torch supports it.
    2. The OLD ``_build_per_head_mask`` body (copied in verbatim below) and the
       current one produce identical masks on random graphs.
    3. A full forward pass with default flags is **bitwise** identical to the
       pre-branch commit's model file, weights included.

    python -m scripts.struct_sparse.test_torch_compat
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys

import torch

# Make this repo importable however the file is invoked: as a module
# (``python -m scripts.struct_sparse.<name>``) or as a script
# (``python scripts/struct_sparse/<name>.py``), from any working directory.
import os as _os
import sys as _sys

_EXP_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))))
if _EXP_DIR not in _sys.path:
    _sys.path.insert(0, _EXP_DIR)


from scripts.struct_sparse.scratch import scratch_dir
# The dataset loader prints debug banners on every call; drop them so the
# pass/fail lines stay readable (STRUCT_SPARSE_VERBOSE=1 shows them).
from scripts.struct_sparse.quiet import install_loader_filter
from torch_compat import all_dims, any_dims, version_banner

MODEL_REL = "new_experiments/graph_exp_new/model_hop_masked_transformer.py"
# The commit this branch forked from: the "pre-branch behaviour" PART A must
# still reproduce bitwise.
BASE_COMMIT = "e1f01e8"

_FAILURES = []
_SKIPS = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        _FAILURES.append(name)


def skip(name: str, why: str) -> None:
    print(f"  [SKIP] {name} — {why}")
    _SKIPS.append(name)


def _supports_tuple_dim() -> bool:
    try:
        torch.zeros(2, 2, 2, dtype=torch.bool).any(dim=(1, 2))
        return True
    except TypeError:
        return False


# ==========================================================================
# 1. The helper itself.
# ==========================================================================
def test_helper():
    print("1. any_dims / all_dims")
    native = _supports_tuple_dim()
    print(f"  (this torch {'accepts' if native else 'rejects'} a tuple dim "
          f"natively: torch {torch.__version__})")

    g = torch.Generator().manual_seed(0)
    cases = [((4, 5), (0,)), ((3, 4, 5), (-2, -1)), ((3, 4, 5), (1, 2)),
             ((2, 3, 4, 5), (-2, -1)), ((2, 3, 4, 5), (0, 2)),
             ((2, 3, 4, 5), (0, 1, 2, 3)), ((6, 1, 7), (0, 2))]
    ok_ref = ok_native = True
    for shape, dims in cases:
        # Three sparsity levels, so both all-False and all-True rows appear.
        for p in (0.0, 0.05, 0.5, 1.0):
            x = torch.rand(shape, generator=g) < p
            # Reference: reduce with a plain python loop over the dims, which
            # uses nothing newer than torch 0.4.
            ref_any, ref_all = x.clone(), x.clone()
            for d in sorted(d % x.dim() for d in dims)[::-1]:
                ref_any = ref_any.any(dim=d)
                ref_all = ref_all.all(dim=d)
            if not torch.equal(any_dims(x, dims), ref_any):
                ok_ref = False
            if not torch.equal(all_dims(x, dims), ref_all):
                ok_ref = False
            # keepdim must line up with the native semantics too.
            kd = any_dims(x, dims, keepdim=True)
            want = [1 if (i in {d % x.dim() for d in dims}) else s
                    for i, s in enumerate(shape)]
            if list(kd.shape) != want:
                ok_ref = False
            if native:
                if not torch.equal(any_dims(x, dims), x.any(dim=dims)):
                    ok_native = False
                if not torch.equal(all_dims(x, dims), x.all(dim=dims)):
                    ok_native = False

    check("any_dims / all_dims match a single-dim reference on every shape",
          ok_ref, f"{len(cases)} shapes x 4 densities")
    if native:
        check("and match native x.any(dim=tuple) / x.all(dim=tuple) exactly",
              ok_native)
    else:
        skip("comparison against native x.any(dim=tuple)",
             f"torch {torch.__version__} rejects it — that is the bug being fixed")

    # An int dim must behave like plain .any(dim=int).
    x = torch.rand(3, 4, 5, generator=g) < 0.3
    check("an int dim behaves like plain .any(dim=int)",
          torch.equal(any_dims(x, 1), x.any(dim=1))
          and torch.equal(all_dims(x, -1), x.all(dim=-1)))

    dup_ok = False
    try:
        any_dims(x, (1, -2))
    except ValueError:
        dup_ok = True
    check("a duplicated dimension is rejected rather than reduced twice", dup_ok)

    check("version_banner names python, torch and cuda",
          all(w in version_banner() for w in ("python", "torch", "cuda")),
          version_banner())


# ==========================================================================
# 2. OLD vs NEW _build_per_head_mask.
# ==========================================================================
# Verbatim copy of the pre-fix body (e1f01e8), tuple dim and all. Only the
# marked line differs from the current implementation.
def old_build_per_head_mask(self, dist_masks, hop_sets=None):
    B, K_runtime, N, _ = dist_masks.shape
    H = self.num_heads
    if hop_sets is None:
        hop_sets = self.head_hop_sets
    out = dist_masks.new_zeros(B, H, N, N, dtype=torch.bool)
    eye = torch.eye(N, device=dist_masks.device, dtype=torch.bool)
    for h, hop_set in enumerate(hop_sets):
        if hop_set is None:
            out[:, h] = True
            continue
        idx = [k for k in hop_set if k < K_runtime]
        if not idx:
            continue
        stacked = dist_masks[:, idx].bool().any(dim=1)
        has_off_diag = (stacked & ~eye.unsqueeze(0)).any(dim=(-2, -1))  # <-- the line
        out[:, h] = stacked
        small_diam = ~has_off_diag
        if small_diam.any():
            out[small_diam, h] = True
    return out


def loop_build_per_head_mask(self, dist_masks, hop_sets=None):
    """Same thing again, with no multi-dim reduction at all: per-sample python.

    Deliberately naive — it is the independent reference for environments where
    the OLD body cannot even be executed.
    """
    B, K_runtime, N, _ = dist_masks.shape
    H = self.num_heads
    if hop_sets is None:
        hop_sets = self.head_hop_sets
    out = torch.zeros(B, H, N, N, dtype=torch.bool)
    eye = torch.eye(N, dtype=torch.bool)
    for h, hop_set in enumerate(hop_sets):
        if hop_set is None:
            out[:, h] = True
            continue
        idx = [k for k in hop_set if k < K_runtime]
        if not idx:
            continue
        for b in range(B):
            band = torch.zeros(N, N, dtype=torch.bool)
            for k in idx:
                band |= dist_masks[b, k].bool()
            off = bool((band & ~eye).sum().item() > 0)
            out[b, h] = torch.ones(N, N, dtype=torch.bool) if not off else band
    return out


def _random_graph_masks(B, N, K, seed, density):
    """Random symmetric hop masks: one hop label per node pair, 0 on the diagonal.

    ``density`` caps the labels in use, so small-diameter graphs (the case that
    triggers global-head promotion) actually occur.
    """
    g = torch.Generator().manual_seed(seed)
    lab = torch.randint(0, density, (B, N, N), generator=g)
    lab = torch.minimum(lab, lab.transpose(1, 2))           # symmetric
    eye = torch.eye(N, dtype=torch.bool)
    lab[:, eye] = 0
    masks = torch.zeros(B, K, N, N)
    for k in range(K):
        masks[:, k] = (lab == k).float()
    return masks


def test_per_head_mask():
    print("2. _build_per_head_mask: old implementation vs the version-safe one")
    from model_hop_masked_transformer import HopMaskedTransformerModel

    with_native = _supports_tuple_dim()
    torch.manual_seed(0)
    model = HopMaskedTransformerModel(
        hidden_dim=128, num_heads=16, ffn_ratio=4, num_layers=4, dropout=0.05,
        max_hops=40, hop_mode="contiguous", hop_window=1, num_global_heads=0,
        output_dim=11, graph_pool="sum", task_level="graph",
        dataset_name="Peptides-struct", node_feat_dim=9,
        hop_offset_aug_prob=0.0)
    layer = model.layers[0].attn if hasattr(model.layers[0], "attn") else model
    # The method lives on whichever object owns head_hop_sets.
    owner = next(o for o in (model, *model.layers, layer)
                 if hasattr(o, "_build_per_head_mask"))

    n_cases = 0
    same_old = same_loop = True
    promoted = 0
    for seed in range(6):
        for N, K, density in ((9, 40, 4), (12, 40, 40), (7, 40, 2), (15, 40, 8)):
            dm = _random_graph_masks(B=3, N=N, K=K, seed=seed * 17 + N,
                                     density=density)
            new = owner._build_per_head_mask(dm)
            ref = loop_build_per_head_mask(owner, dm)
            if not torch.equal(new, ref):
                same_loop = False
            if with_native:
                if not torch.equal(new, old_build_per_head_mask(owner, dm)):
                    same_old = False
            # Count heads promoted to global (the branch the fixed line drives).
            promoted += int((new.flatten(2).all(dim=2)).sum().item())
            n_cases += 1

    check("the version-safe mask matches a loop reference on random graphs",
          same_loop, f"{n_cases} graph batches, 3 samples each")
    if with_native:
        check("the version-safe mask matches the OLD tuple-dim body bitwise",
              same_old, "same masks, same dtype")
    else:
        skip("direct comparison against the OLD tuple-dim body",
             f"torch {torch.__version__} cannot execute it (TypeError) — "
             f"that is exactly the VM failure; the loop reference covers it")
    check("the test actually exercised global-head promotion",
          promoted > 0, f"{promoted} (sample, head) pairs promoted to global")

    # And the fix is actually in place.
    src = open(os.path.join(_EXP_DIR, "model_hop_masked_transformer.py"),
               encoding="utf-8").read()
    check("no tuple-dim any()/all() is left in the model file",
          ".any(dim=(" not in src and ".all(dim=(" not in src)


# ==========================================================================
# 3. Bitwise equality with the pre-branch commit.
# ==========================================================================
def _load_prebranch_model_module(workdir):
    """Import the model file as of BASE_COMMIT under its own module name.

    Returns ``(module, patched)``.  On a torch that rejects tuple dims the file
    cannot run at all, so the single offending line is patched — and that is
    reported, because it is the whole point: everything *else* must be equal.
    """
    # Capture bytes, not text: the file holds UTF-8 em dashes that a Windows
    # cp1252 default would refuse to decode.
    src = subprocess.run(["git", "show", f"{BASE_COMMIT}:{MODEL_REL}"],
                         cwd=_os.path.dirname(_os.path.dirname(_EXP_DIR)),
                         capture_output=True)
    if src.returncode != 0:
        return None, src.stderr.decode("utf-8", "replace").strip()[:200]
    text = src.stdout.decode("utf-8")
    patched = False
    if not _supports_tuple_dim():
        before = text
        text = text.replace(
            "(stacked & ~eye.unsqueeze(0)).any(dim=(-2, -1))",
            "(stacked & ~eye.unsqueeze(0)).flatten(1).any(dim=1)")
        patched = text != before
    path = os.path.join(workdir, "prebranch_model.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    spec = importlib.util.spec_from_file_location("prebranch_model", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["prebranch_model"] = mod
    spec.loader.exec_module(mod)
    return mod, patched


def test_bitwise_vs_prebranch(workdir):
    print(f"3. default-flag forward pass vs the pre-branch commit ({BASE_COMMIT})")
    old_mod, info = _load_prebranch_model_module(workdir)
    if old_mod is None:
        check(f"the pre-branch model file could be read from git", False, str(info))
        return
    if info:
        print(f"  (the one tuple-dim line was patched so the old file can run "
              f"at all on torch {torch.__version__}; nothing else was touched)")

    from model_hop_masked_transformer import HopMaskedTransformerModel as NewM
    OldM = old_mod.HopMaskedTransformerModel

    kw = dict(hidden_dim=128, num_heads=16, ffn_ratio=4, num_layers=4,
              dropout=0.05, max_hops=40, hop_mode="contiguous", hop_window=1,
              num_global_heads=0, output_dim=11, graph_pool="sum",
              task_level="graph", dataset_name="Peptides-struct",
              node_feat_dim=9, hop_offset_aug_prob=0.0)

    torch.manual_seed(0)
    old = OldM(**kw)
    torch.manual_seed(0)
    new = NewM(**kw)                        # default flags: sparse_attn_cfg=None

    so, sn = old.state_dict(), new.state_dict()
    check("same parameter and buffer names",
          list(so.keys()) == list(sn.keys()),
          f"{len(sn)} entries")
    check("identical initial weights, bitwise",
          all(torch.equal(so[k], sn[k]) for k in so))
    check("identical trainable parameter count",
          sum(p.numel() for p in old.parameters() if p.requires_grad)
          == sum(p.numel() for p in new.parameters() if p.requires_grad),
          f"{sum(p.numel() for p in new.parameters() if p.requires_grad):,}")

    batch, dist_masks, node_masks = _toy_batch()

    old.eval(); new.eval()
    with torch.no_grad():
        lo = old(batch, dist_masks, node_masks)
        ln = new(batch, dist_masks, node_masks)
    lo = lo[0] if isinstance(lo, tuple) else lo
    ln = ln[0] if isinstance(ln, tuple) else ln
    check("eval-mode forward output is bitwise identical",
          torch.equal(lo, ln),
          f"max |diff| = {(lo - ln).abs().max().item():.3e}")

    # Train mode too: dropout must consume the RNG in the same order.
    old.train(); new.train()
    torch.manual_seed(1234)
    to = old(batch, dist_masks, node_masks)
    torch.manual_seed(1234)
    tn = new(batch, dist_masks, node_masks)
    to = to[0] if isinstance(to, tuple) else to
    tn = tn[0] if isinstance(tn, tuple) else tn
    check("train-mode forward output is bitwise identical (same RNG draw)",
          torch.equal(to, tn),
          f"max |diff| = {(to - tn).abs().max().item():.3e}")

    # And the masks themselves, straight from both implementations.
    owner_o = next(o for o in (old, *old.layers) if hasattr(o, "_build_per_head_mask"))
    owner_n = next(o for o in (new, *new.layers) if hasattr(o, "_build_per_head_mask"))
    dm = _random_graph_masks(B=3, N=11, K=40, seed=99, density=5)
    check("per-head masks from both files are identical on random graphs",
          torch.equal(owner_o._build_per_head_mask(dm),
                      owner_n._build_per_head_mask(dm)))


def _toy_batch(B=2, N=9, K=40):
    """A minimal (batch, dist_masks, node_masks) triple, path-graph topology."""
    import torch_geometric

    torch.manual_seed(7)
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
    idx = torch.arange(N)
    d = (idx.view(-1, 1) - idx.view(1, -1)).abs()
    dist_masks = torch.zeros(B, K, N, N)
    for k in range(min(K, N)):
        dist_masks[:, k] = (d == k).float()
    return batch, dist_masks, torch.ones(B, N, dtype=torch.bool)


# ==========================================================================
# 4. No torch-2.x-only API anywhere on the branch.
# ==========================================================================
class _CodeLine:
    """One source line with its comments and string literals blanked out."""

    def __init__(self, lineno: int, text: str):
        self.lineno = lineno
        self.text = text


def _code_lines(path: str):
    """Yield the file's lines with comments and string literals removed.

    Uses ``tokenize`` rather than a regex so that docstrings mentioning an API
    by name (as several files here do, deliberately) are not mistaken for calls
    to it.
    """
    import tokenize

    with open(path, "rb") as f:
        lines = f.read().decode("utf-8").splitlines()
    blanked = list(lines)
    with open(path, "rb") as f:
        try:
            for tok in tokenize.tokenize(f.readline):
                if tok.type not in (tokenize.STRING, tokenize.COMMENT):
                    continue
                (r0, c0), (r1, c1) = tok.start, tok.end
                for r in range(r0, r1 + 1):
                    i = r - 1
                    if i >= len(blanked):
                        continue
                    lo = c0 if r == r0 else 0
                    hi = c1 if r == r1 else len(blanked[i])
                    blanked[i] = (blanked[i][:lo]
                                  + " " * (hi - lo)
                                  + blanked[i][hi:])
        except (tokenize.TokenError, IndentationError):
            pass        # truncated file: fall back to whatever was blanked
    return [_CodeLine(i + 1, t) for i, t in enumerate(blanked)]


def test_no_new_apis():
    print("4. no torch-2.x-only API in the code this branch touches")
    banned = {
        ".any(dim=(": "tuple dim for any() (torch >= 2.0)",
        ".all(dim=(": "tuple dim for all() (torch >= 2.0)",
        "torch.compile": "torch.compile (torch >= 2.0)",
        "scaled_dot_product_attention": "F.scaled_dot_product_attention (torch >= 2.0)",
        "torch.func": "torch.func (torch >= 2.0)",
        ".mT": "Tensor.mT (torch >= 1.11, but avoided for clarity)",
        "torch.vmap": "torch.vmap (torch >= 2.0)",
        "set_default_device": "torch.set_default_device (torch >= 2.0)",
        "scatter_reduce": "Tensor.scatter_reduce (torch >= 1.12/2.0 signature churn)",
        "torch.accelerator": "torch.accelerator (torch >= 2.6)",
    }
    files = [os.path.join(_EXP_DIR, "model_hop_masked_transformer.py"),
             os.path.join(_EXP_DIR, "torch_compat.py")]
    d = os.path.join(_EXP_DIR, "scripts", "struct_sparse")
    files += [os.path.join(d, f) for f in sorted(os.listdir(d))
              if f.endswith(".py") and f != "test_torch_compat.py"]

    hits = []
    for path in files:
        # Scan executable code only. Comments and strings in these files
        # *describe* the banned APIs on purpose, so a plain substring search
        # over the raw text flags its own documentation.
        for line in _code_lines(path):
            for token, why in banned.items():
                if token in line.text:
                    hits.append(f"{os.path.basename(path)}:{line.lineno} {why}")
    check("no banned API in the branch's own code", not hits,
          "; ".join(hits) if hits else f"{len(files)} files scanned")

    # weights_only must be passed defensively, not assumed.
    train_src = open(os.path.join(d, "train_struct_sparse.py"),
                     encoding="utf-8").read()
    calls = [l for l in _code_lines(os.path.join(d, "train_struct_sparse.py"))
             if "weights_only" in l.text]
    check("torch.load's weights_only keyword is guarded for torch 1.13",
          "except TypeError" in train_src and len(calls) == 1
          and "_torch_load(" in train_src,
          f"{len(calls)} call site(s), wrapped in _torch_load")


def main() -> int:
    install_loader_filter()
    print(f"torch-compat tests | {version_banner()}")
    print(f"python executable: {sys.executable}")
    print(f"platform: {platform.platform()}\n")
    workdir = scratch_dir("struct_sparse_compat_")
    try:
        test_helper()
        print()
        test_per_head_mask()
        print()
        test_bitwise_vs_prebranch(workdir)
        print()
        test_no_new_apis()
        print()
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    if _SKIPS:
        print(f"{len(_SKIPS)} skipped: {', '.join(_SKIPS)}")
    if _FAILURES:
        print(f"{len(_FAILURES)} FAILED: {', '.join(_FAILURES)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
