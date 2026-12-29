#!/usr/bin/env python
"""CPU tests for fingerprint_v2.py: a tiny random model on random molecules.

    python test_fingerprint_v2.py --code_dir ~/fingerprint_zinc_v2/code_f34ed95

Nothing is trained and no dataset is needed: the graphs, the distance matrices
and the path data are built here.
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fingerprint_v2 as fp


def tiny_batch(ns, n_graphs=3, max_hops=4, seed=0):
    """A batch of random connected molecules, collated as the trainer does."""
    import numpy as np
    import torch
    import torch_geometric

    data = ns["data"]
    rng = np.random.default_rng(seed)
    graphs, dists, preds = [], [], []
    for _ in range(n_graphs):
        n = int(rng.integers(5, 9))
        # A path plus a chord: short cycles, as in a molecule.
        edges = [(i, i + 1) for i in range(n - 1)] + [(0, n // 2)]
        ei = np.array([[u for u, v in edges] + [v for u, v in edges],
                       [v for u, v in edges] + [u for u, v in edges]])
        g = torch_geometric.data.Data(
            x=torch.as_tensor(rng.integers(0, 20, size=(n, 1)), dtype=torch.long),
            edge_index=torch.as_tensor(ei, dtype=torch.long),
            edge_attr=torch.as_tensor(rng.integers(1, 4, size=ei.shape[1]),
                                      dtype=torch.long),
            y=torch.as_tensor(rng.normal(size=(1,)), dtype=torch.float))
        graphs.append(g)
        dists.append(data._compute_dist_matrix_single((n, ei), max_hops=max_hops))
        preds.append(data._compute_pred_matrix_single((n, ei)))
    batch = list(zip(graphs, dists, preds))
    return data.collate_with_dist_masks(batch, max_hops=max_hops,
                                        use_path_embeddings=True,
                                        dist_as_index=True, path_ties="uniform")


def tiny_model(ns, max_hops=4, seed=0):
    import torch
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    M = ns["model_hop_masked_light_v2"].HopMaskedTransformerModel
    model = M(hidden_dim=8, num_heads=2, ffn_ratio=1.0, num_layers=2, dropout=0.0,
             max_hops=max_hops, hop_mode="contiguous", hop_window=1,
             num_global_heads=1, output_dim=1, graph_pool="sum", task_level="graph",
             dataset_name="ZINC12k", mask_type="adj_power", blend_adj_power=True,
             use_path_embeddings=True, one_linear_path=True, linear_head=True,
             final_norm=True, head_norm="layer", head_dropout=0.0, path_norm="sum",
             path_ties="uniform", path_pool="sum", path_attn_heads=2,
             random_global_prob=0.1).eval()
    # A fresh model starts with its path gates and blend weights at zero, so the
    # path term and the adjacency blend would have no effect at all. Give them
    # non-zero values, as a trained model has.
    with torch.no_grad():
        for layer in model.layers:
            layer.attn.path_gate_scale.fill_(0.7)
            layer.attn.adj_blend_gamma.normal_(0.0, 0.5, generator=gen)
    return model


def forward(ns, model, batch, before=None):
    import torch
    tr = ns["train_hop_v2"]
    pyg, dm, nm, pdata = tr._move_batch_to_device(batch, "cpu", model.max_hops)
    if pdata is not None:
        pyg.path_data = pdata
    if before is not None:
        before(pyg)
    fp.STATE["nm"] = nm
    with torch.no_grad():
        out = model(pyg, dm, nm)[0]
    fp.STATE["nm"] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code_dir", required=True)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch

    ns = fp.load_snapshot(a.code_dir)
    model = tiny_model(ns)
    batch = tiny_batch(ns)
    base = forward(ns, model, batch)
    checks = 0

    def check(name, cond):
        nonlocal checks
        if not cond:
            raise AssertionError("FAILED: " + name)
        checks += 1
        print("  ok: " + name, flush=True)

    print("model: %d params, hop sets %s"
          % (sum(p.numel() for p in model.parameters()), model.head_hop_sets),
          flush=True)
    check("eval mode, so the train-time global promotion is inactive",
          not model.training and model.random_global_prob > 0)
    check("a second forward pass gives the same output (no randomness left)",
          torch.allclose(base, forward(ns, model, batch), atol=0, rtol=0))

    # --- heads
    for h in range(model.num_heads):
        with fp.heads_off(model, h, "zero"):
            off = forward(ns, model, batch)
        check("head %d off changes the output" % h, not torch.allclose(off, base))
    with fp.heads_off(model, 0, "zero", layers=[0]):
        one = forward(ns, model, batch)
    check("head 0 off in one layer differs from off in all layers",
          not torch.allclose(one, base) and not torch.allclose(one, off))

    # Zeroing a head really zeroes that slice of out_proj's input.
    seen = {}
    with fp.heads_off(model, 1, "zero", layers=[0]):
        # registered last, so it sees what the ablation hook passed on
        h0 = model.layers[0].attn.out_proj.register_forward_pre_hook(
            lambda m, i: seen.update(x=i[0].detach().clone()))
        try:
            forward(ns, model, batch)
        finally:
            h0.remove()
    Dh = model.layers[0].attn.head_dim
    check("the switched-off head's slice is exactly zero",
          bool(seen["x"][..., Dh:2 * Dh].abs().max() == 0))

    # --- path term
    with fp.path_off(model, "whole", "zero"):
        p_zero = forward(ns, model, batch)
    gates = [l.attn.path_gate_scale.detach().clone() for l in model.layers]
    try:
        for l in model.layers:
            torch.nn.init.zeros_(l.attn.path_gate_scale)
        gate_zero = forward(ns, model, batch)
    finally:
        for l, g in zip(model.layers, gates):
            with torch.no_grad():
                l.attn.path_gate_scale.copy_(g)
    check("zeroing the path term equals setting every path gate to zero",
          torch.allclose(p_zero, gate_zero, atol=1e-6))
    check("the path gates are back to their trained values",
          all(torch.equal(l.attn.path_gate_scale, g)
              for l, g in zip(model.layers, gates)))

    with fp.path_off(model, "content", "zero"):
        content = forward(ns, model, batch)
    check("content off differs from the whole path term off",
          not torch.allclose(content, p_zero))
    with fp.path_off(model, "bond", "zero"):
        bond = forward(ns, model, batch)
    check("bond content off changes the output", not torch.allclose(bond, base))
    check("the path embedder is restored after each switch-off",
          torch.allclose(forward(ns, model, batch), base, atol=0, rtol=0))

    # --- adjacency blend: a per-head constant cancels in the softmax
    with fp.adj_blend_off(model, "zero"):
        adj_zero = forward(ns, model, batch)
    with fp.adj_blend_off(model, "mean"):
        adj_mean = forward(ns, model, batch)
    check("the adjacency blend matters for this random model",
          not torch.allclose(adj_zero, base))
    check("mean and zero agree for a score bias", torch.allclose(adj_zero, adj_mean,
                                                                atol=1e-5))

    # --- atoms
    with fp.node_features_off(model, "zero"):
        nz = forward(ns, model, batch)
    with fp.node_features_off(model, "mean"):
        nmn = forward(ns, model, batch)
    check("zeroing the atom embeddings changes the output", not torch.allclose(nz, base))
    check("replacing them by their mean differs from zeroing",
          not torch.allclose(nz, nmn))
    atoms = torch.cat([g.x for g in batch[0].to_data_list()])
    setup, apply = fp.shuffle_atoms(0)
    setup(atoms)
    sh = forward(ns, model, tiny_batch(ns), before=apply)
    check("shuffling atom types changes the output", not torch.allclose(sh, base))
    check("the shuffle only rewrites the batch it is given, not the model",
          torch.allclose(forward(ns, model, tiny_batch(ns)), base, atol=0, rtol=0))
    setup, apply = fp.shuffle_atoms(0)
    setup(atoms)
    first = forward(ns, model, tiny_batch(ns), before=apply)
    check("the same shuffle seed gives the same result",
          torch.allclose(first, sh, atol=0, rtol=0))

    # --- arithmetic of the reported number
    check("no loss reads as 0%", abs(fp.normalised(0.10, 0.10, 0.60) - 0.0) < 1e-9)
    check("as bad as trivial reads as 100%",
          abs(fp.normalised(0.60, 0.10, 0.60) - 100.0) < 1e-9)
    check("half the gap reads as 50%", abs(fp.normalised(0.35, 0.10, 0.60) - 50.) < 1e-9)
    check("a zero gap gives no number", fp.normalised(0.1, 0.1, 0.1) is None)

    print("\nALL TESTS PASSED (%d checks)" % checks, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
