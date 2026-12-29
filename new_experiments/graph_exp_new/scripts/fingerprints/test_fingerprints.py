"""CPU tests: random weights on small random graphs, on each model's own code revision.

Every switch is compared with an independent way of doing the same thing (zeroing the
weights the channel goes through), so an error in the engine does not hide itself.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = {"pattern": "a04d062", "zinc": "57d0d00", "struct": "6909918", "func": "a04d062",
         "cora": "0208592"}


def case(kind):
    sys.path[:] = [os.environ["FP_CODE"], HERE] + sys.path
    import copy

    import numpy as np
    import torch
    from torch_geometric.data import Data

    import data as D
    from fp_engine import BINS, MSG, Engine, head_group

    assert [head_group(s) for s in (None, [0], [0, 1], [0, 1, 2, 3], [0, 4, 5, 6],
                                    [0, 10, 11, 12], [2])] == [
        "global", "self", "1", "hops 1-3", "3-5", "11+", "2"]
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    K = {"pattern": 3, "zinc": 10, "struct": 40, "func": 16, "cora": 4}[kind]
    paths = kind in ("pattern", "zinc")
    items = []
    for n in ([40] if kind == "cora" else [22, 9, 15]):
        par = [rng.randint(max(0, i - 3), i) for i in range(1, n)]
        e = {(i + 1, p) for i, p in enumerate(par)} | {
            tuple(sorted(rng.choice(n, 2, replace=False), reverse=True)) for _ in range(3)}
        e = np.array(sorted(e))
        ei = torch.from_numpy(np.concatenate([e, e[:, ::-1]]).T.copy()).long()
        if kind in ("struct", "func"):
            x, ea = torch.randint(0, 2, (n, 9)), torch.randint(0, 2, (ei.shape[1], 3))
        elif kind == "zinc":
            x, ea = torch.randint(0, 20, (n, 1)), torch.randint(1, 4, (ei.shape[1],))
        else:
            x, ea = torch.randn(n, 7), None
        g = Data(x=x, edge_index=ei, edge_attr=ea, y=torch.zeros(1), num_nodes=n)
        A = np.full((n, n), 1000)
        A[ei[0], ei[1]] = 1
        np.fill_diagonal(A, 0)
        for k in range(n):
            A = np.minimum(A, A[:, k:k + 1] + A[k:k + 1])
        it = (g, np.minimum(A, 255).astype(np.uint8))
        if paths:
            pred = np.full((n, n), -1, dtype=np.int16)
            for s in range(n):
                for t in range(n):
                    if s != t:
                        c = [p for p in range(n) if A[s, p] == A[s, t] - 1 and A[p, t] == 1]
                        pred[s, t] = c[0]
            it += (pred,)
        if kind == "pattern":
            it += (tuple(np.asarray(v) for v in D.random_walk_features(
                n, ei.numpy(), rwse_steps=16, rrwp_steps=8)[:2]),)
        items.append(it)
    kw = {"use_rw": True} if kind == "pattern" else {}
    b = D.collate_with_dist_masks(items, max_hops=K, use_path_embeddings=paths, **kw)
    if paths:
        b[0].path_data = b[3]
    batch, masks, nm = b[:3]

    if kind == "cora":
        from model_cora_exp23 import HopMaskedTransformerModel as M
        import json
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                         dir=os.environ["TMPDIR"]) as f:
            json.dump({"1": [0], "2": [0, 1], "3": [0, 2], "4": [0, 3]}, f)
        m = M(hidden_dim=16, num_heads=4, num_layers=2, max_hops=K, hop_mode="file",
              hop_file=f.name, output_dim=7, task_level="node", dataset_name="Cora",
              node_feat_dim=7, sgc_alpha=.5, init_residual_alpha=.15, linear_head=True,
              missing_shell="self", no_random_global=True)
        os.remove(f.name)
    elif kind == "struct":
        from model_hop_masked_transformer import HopMaskedTransformerModel as M
        m = M(hidden_dim=32, num_heads=16, num_layers=2, max_hops=K, output_dim=11,
              dataset_name="Peptides-struct", hop_offset_aug_prob=0.0)
    elif kind == "func":
        from model_hop_masked_transformer_final import HopMaskedTransformerModel as M
        m = M(hidden_dim=32, num_heads=16, num_layers=2, max_hops=K, hop_mode="single",
              hop_window=0, num_global_heads=1, output_dim=10, dataset_name="Peptides-func")
    else:
        from model_hop_masked_light import HopMaskedTransformerModel as M
        extra = (dict(rwse_steps=16, rrwp_steps=8, dataset_name="PATTERN", node_feat_dim=7,
                      task_level="node", output_dim=2) if kind == "pattern" else
                 dict(linear_head=True, one_linear_path=True, dynamic_cross_hop=True,
                      path_norm="none", dataset_name="ZINC12k", output_dim=1))
        m = M(hidden_dim=16, num_heads=4, num_layers=2, max_hops=K, num_global_heads=1,
              use_path_embeddings=True, **extra)
        for l in m.layers:
            torch.nn.init.constant_(l.attn.path_gate_scale, .7)
    m.eval()

    def run(model=m):
        with torch.no_grad():
            return model(copy.copy(batch), masks, nm)[0]

    def zeroed(*params):
        """The model's output with these parameters (or slices of them) set to zero."""
        saved = [p.detach().clone() for p in params]
        with torch.no_grad():
            [p.zero_() for p in params]
            out = run()
            [p.copy_(s) for p, s in zip(params, saved)]
        return out

    plain = run()
    e = Engine(m)

    def off(*ch, how="zero"):
        with e.switched_off({c: how for c in ch}):
            return run()

    def same(a, b, what, tol=1e-5):
        d = float((a - b).abs().max())
        assert d <= tol * max(1.0, float(b.abs().max())), f"{what}: differs by {d}"

    def moved(a, what):
        assert float((a - plain).abs().max()) > 1e-6, f"{what} changes nothing"

    assert torch.equal(run(), plain), "the engine changes the model with nothing off"
    with e.collect():
        assert torch.equal(run(), plain), "collect() changes the model"
    H, Dh = e.H, m.layers[0].attn.head_dim
    vals = [w for a in e.attn for w in (a.v_proj.weight.data, a.v_proj.bias.data)]
    for h in range(H):
        ref_off = ["path"] if paths else []
        v = [w[h * Dh:(h + 1) * Dh] for w in vals]
        with e.switched_off({c: "zero" for c in ref_off}):
            want = zeroed(*v)
        same(off(f"head:{h}", *ref_off), want, f"head {h}")
        moved(off(f"head:{h}"), f"head {h}")
    every = off(*[f"head:{h}" for h in range(H)])
    same(off(*[f"msg:{g}" for g in MSG]), every, "all messages off = all heads off")
    # A head whose hops lie in one bin: dropping the bin drops exactly its non-self input.
    for i in range(e.L):                            # the bins add up to the whole output
        same(sum(e.means[f"msg:{g}:{i}"] for g in MSG), e.means[f"head:{i}"], "message means")
        mass = sum(e.means[f"mass:{b}:{i}"] for b in BINS)
        assert (mass <= 1 + 1e-6).all() and mass.max() > .99, f"attention mass {mass}"
    # Independent check of a message bin: cut the pairs out of a hand-made attention.
    a0 = e.attn[0]
    seen = {}
    hook = a0.register_forward_hook(lambda mod, x, y: seen.update(x=x, y=y))
    with e.switched_off({"msg:2": "zero", **({"path": "zero", "rrwp": "zero"} if paths else {})}):
        run()
    hook.remove()
    x, mask, nm0 = seen["x"][:3]
    B, N, _ = x.shape
    with torch.no_grad():
        q, k, v = (p(x).view(B, N, H, Dh).transpose(1, 2) for p in (a0.q_proj, a0.k_proj, a0.v_proj))
        s = q @ k.transpose(-1, -2) / Dh ** .5
        s = s.masked_fill(~(mask & nm0[:, None, None] & nm0[:, None, :, None]), float("-inf"))
        w = torch.nan_to_num(s.softmax(-1), nan=0.0)
        two = masks.float()[:, 2] if masks.dim() == 4 else None
        for h in range(H):
            if m.head_hop_sets[h] is not None:
                w[:, h] = w[:, h] * (1 - two)
        o = (w @ v)
        if not hasattr(a0, "head_mixer"):
            same(seen["y"], a0.out_proj(o.transpose(1, 2).reshape(B, N, -1)), "messages, hop 2")
    if paths:
        gates = [a.path_gate_scale for a in e.attn]
        same(off("path"), zeroed(*gates), "path = gate 0")
        moved(off("path"), "path")
        moved(off("path_content"), "path content")
        pe = m.path_embedder
        if pe.edge_pos_out is not None:
            same(off("path_content"), zeroed(*pe.edge_pos_out.parameters()), "path content")
        if kind == "zinc":
            same(off("edge"), zeroed(*pe.edge_enc.parameters()), "edge features")
            moved(off("edge"), "edge features")
    if kind == "pattern":
        same(off("rwse"), zeroed(*m.rwse_proj.parameters()), "RWSE")
        rr = [p for a in e.attn for p in a.rrwp_bias.parameters()]
        same(off("rrwp"), zeroed(*rr), "RRWP")
        moved(off("rwse"), "RWSE")
        moved(off("rrwp"), "RRWP")
        same(off("rrwp", how="mean"), off("rrwp"), "a constant RRWP bias cancels", 1e-4)
        assert "edge" not in e.present
    if kind == "cora":
        assert e.summary()["gcn_size"] > 0
        # Uniform attention and no messages: a node sees its own features only. (With
        # learned attention, neighbours still change the weight a node gives itself.)
        keys = [p for a in e.attn for p in a.k_proj.parameters()]
        kept = [p.detach().clone() for p in keys]
        [p.data.zero_() for p in keys]
        alone = {f"msg:{g}": "zero" for g in MSG if g != "self"}
        with e.switched_off(dict(alone, gcn="zero")):
            before = run()
            row = batch.x[0].clone()
            batch.x[0] += 1
            after = run()
            batch.x[0] = row
        same(after[1:], before[1:], "all messages off")
        assert float((after[0] - before[0]).abs().max()) > 1e-6
        [p.data.copy_(k) for p, k in zip(keys, kept)]
        moved(off("gcn"), "GCN branch")
        assert "gcn" in e.present
    want = {"pattern": {"node", "path", "path_content", "rwse", "rrwp"},
            "zinc": {"node", "path", "path_content", "edge"}, "struct": {"node"},
            "func": {"node"}, "cora": {"node", "gcn"}}[kind]
    assert e.present == want, (e.present, want)
    for c in list(want) + ["head:0", "msg:1"]:
        out = off(c, how="mean")
        assert torch.isfinite(out).all(), c
    e.summary()
    assert torch.equal(run(), plain), "a switch stays on"
    e.close()
    assert torch.equal(run(), plain) and "forward" not in e.attn[0].__dict__
    print(f"ok  {kind} (torch {torch.__version__})", flush=True)


def report_test():
    import json
    import tempfile
    sys.path.insert(0, HERE)
    import fp_report as R
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as t:
        os.makedirs(os.path.join(t, "runs"))
        for s in (0, 1):
            sc = {"everything off|zero": .6, "everything off|mean": .55}
            for row, z in {"heads: hops 1-3": .5, "messages: 11+": .40, "messages: 1": .26,
                           "node features": .3, "head 0": .3, "head 1": .26}.items():
                sc[row + "|zero"] = sc[row + "|mean"] = z + .01 * s
            sc["node features|shuffle"] = .35
            with open(os.path.join(t, "runs", f"struct_s{s}.json"), "w") as f:
                json.dump({"dataset": "struct", "ckpt": "c", "rev": "r", "seed": s,
                           "metric": "MAE", "higher": False, "base": .25, "recorded": .25,
                           "trivial": .45, "scores": sc, "device": "cpu", "seconds": 60,
                           "summary": {"hop_sets": [[0, 1, 2, 3], None], "path_gates": [],
                                       "gcn_share": 0, "promoted": [.2, 1],
                                       "attention_mass_restricted": {"self": .4, "1": .6}}}, f)
        sc = {"everything off|zero": 2.0, "everything off|mean": 1.5}
        for row, z in {"path term, whole": .9, "edge features (in the path term)": .8,
                       "adjacency-power blend": .3, "heads: hops 1-2": .6, "heads: hops 5": .12,
                       "node features": 1.0, "head 0": .6, "head 1": .3, "head 2": .12,
                       "head 3": .4}.items():
            sc[row + "|zero"] = sc[row + "|mean"] = z
        sc["node features|shuffle"] = 1.0
        with open(os.path.join(t, "runs", "zinc_s0.json"), "w") as f:
            json.dump({"dataset": "zinc", "ckpt": "c", "rev": "r", "seed": 0, "metric": "MAE",
                       "higher": False, "base": .1, "recorded": .1, "trivial": 1.6,
                       "scores": sc, "device": "cuda", "seconds": 48, "machine": "m",
                       "tool": "fingerprint_v2.py",
                       "summary": {"hop_sets": [[0, 1, 2], [0, 3, 4], [0, 5], None],
                                   "path_gates": [-.9, .9], "gcn_share": 0,
                                   "promoted": [0, 0, 0, 0], "attention_mass_restricted": {},
                                   "path_over_key_by_layer": [4.1, 1.5],
                                   "path_share_by_layer": [.94, .86],
                                   "path_by_head": {
                                       "hops": ["[0, 1, 2]", "[0, 3, 4]", "[0, 5]",
                                                "GLOBAL"],
                                       "ratio": [.4, .3, .2, 1.1],
                                       "share": [.3, .4, .5, .8],
                                       "out_share": [.25, .25, .25, .25]}}}, f)
        R.build(t, False)
        with open(os.path.join(t, "REPORT.md"), encoding="utf-8") as f:
            text = f.read()
        # (0.25 - 0.405) / (0.25 - 0.45) = 77.5 %
        assert "messages: hop 11+ | 77.5 ± 3.5" in text and "**Agrees.** Known as long" in text
        assert "Not covered: PATTERN" in text
        # ZINC: one seed, its own rows, and the extra paragraph
        assert "**Status:** done - peptides-struct (2 seeds), ZINC (1 seed)." in text
        assert "| ZINC (1 seed) |" in text
        assert "| heads: hop 5 | n/a | 1.3 |" in text          # single hop: not called mixed
        assert "| adjacency-power blend | n/a | 13.3 |" in text
        assert "### ZINC" in text and "fingerprint_v2.py" in text
        # a head row is named after the distances it removes, not "mixed"
        assert "| heads: hops 1-2 | n/a | 33.3 |" in text
        # with no message rows, the head rows count as distance channels
        assert "node features (60%), path term, whole (53%)" in text
        assert "heads: hops 1-2 (33%). **Agrees.**" in text
        # the per-head path numbers, when the run recorded them
        assert ("Share of a head's attention output carried by the path term: "
                "0.30-0.50 for the hop heads, 0.80 for the global head "
                "(|gP|/|k| 0.20-0.40 against 1.10).") in text
        assert "layers 0-0 are the ones where the path term dominates" in text
    print("ok  report", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo")
    p.add_argument("--case")
    a = p.parse_args()
    if a.case == "report":
        report_test()
    elif a.case:
        case(a.case)
    else:
        sys.path.insert(0, HERE)
        from fp_run import export_code
        root = os.path.join(a.repo, "external", "fp_code")
        procs = []
        for c, rev in list(CASES.items()) + [("report", None)]:
            env = dict(os.environ)
            env.pop("PYTHONPATH", None)
            if rev:
                env["FP_CODE"] = export_code(a.repo, rev, root)
            procs.append((c, subprocess.Popen([sys.executable, os.path.abspath(__file__),
                                               "--case", c], env=env)))
        bad = [c for c, q in procs if q.wait() != 0]
        if bad:
            raise SystemExit(f"FAILED: {bad}")
