"""CPU checks: does the official config reach the model and behave as intended?
Run: python synthetic_bench/test_my_model.py
"""
import inspect
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch_geometric.data import Data

from synthetic_bench import my_model as M

torch.set_num_threads(2)


def tree(n, seed):
    """Path 0-1-..-(n-6) with 5 side leaves; target 0."""
    g = torch.Generator().manual_seed(seed)
    m = n - 5
    e = [(i, i + 1) for i in range(m - 1)] + [(3 * j, m + j) for j in range(5)]
    ei = torch.tensor(e).t()
    f = torch.randn(len(e), 8, generator=g)
    return Data(x=torch.randn(n, 10, generator=g), edge_index=torch.cat([ei, ei.flip(0)], 1),
                edge_attr=torch.cat([f, f]), target_idx=torch.tensor([0]),
                y=torch.zeros(n), num_nodes=n)


def path_embedding(model, graph, args):
    batch = next(iter(M.make_loader([graph], args)))
    got = []
    h = model.path_embedder.register_forward_hook(lambda m, i, o: got.append(o))
    with torch.no_grad():
        out = M.forward(model, batch)[0]
    h.remove()
    return got[0][0], out


def main():
    args = M.make_args()
    graphs = [tree(30, 0), tree(34, 1)]
    seen = {}
    real = M.T.HopMaskedTransformerModel
    M.T.HopMaskedTransformerModel = lambda **kw: (seen.update(kw), real(**kw))[1]
    torch.manual_seed(0)
    loader, model = M.build(args, graphs)
    M.T.HopMaskedTransformerModel = real

    # 1. Every constructor argument that has a flag arrives with the flag's value.
    params = set(inspect.signature(real.__init__).parameters) - {"self"}
    same = [k for k in seen if hasattr(args, k)]
    assert all(seen[k] == getattr(args, k) for k in same)
    print("flags checked:", len(same), "| constructor args the script never passes:",
          sorted(params - set(seen)))
    assert not any("merw" in k for k in [*params, *vars(args)])

    # 2. Hop layout: one head per distance (+ self), one global head.
    assert model.head_hop_sets == [[0, k] for k in range(1, M.MAX_HOPS)] + [None]
    assert model.random_global_prob == 0.0 and model.missing_shell == "self"

    # 3. Strict masks in TRAIN mode, as seen by every layer.
    masks = []
    hooks = [l.attn.register_forward_pre_hook(lambda m, i: masks.append(i[1]))
             for l in model.layers]
    model.train()
    logits, pyg, dm, nm = M.forward(model, next(iter(loader)))
    for h in hooks:
        h.remove()
    eye = torch.eye(dm.shape[-1], dtype=torch.bool)[None]
    pair = nm[:, :, None] & nm[:, None, :]
    assert len(masks) == args.num_layers
    for pm in masks:
        for k in range(1, M.MAX_HOPS):
            assert torch.equal(pm[:, k - 1] & pair, ((dm[:, k] > 0) | eye) & pair)
        assert (pm[:, -1] & pair).equal(pair)

    # 4. Target-node readout: one logit per node, read at the target.
    idx = M.target_index(pyg)
    assert logits.shape == (64, 1) and idx.tolist() == [0, 30]
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits[idx, 0], torch.tensor([0., 1.]))
    loss.backward()
    assert all(l.attn.path_gate_scale.grad.abs().item() > 0 for l in model.layers)

    # 5. 6e95f62 behaviour: P equals the explicit per-edge MLP sum, and swapping
    #    two edges on the path changes it (the old code was blind to this).
    model.eval()
    with torch.no_grad():
        for l in model.layers:
            l.attn.path_gate_scale.fill_(0.5)
        g, pe = graphs[0], model.path_embedder
        P, out = path_embedding(model, g, args)
        x = model.encode_dense(next(iter(M.make_loader([g], args)))[0])[0][0]
        eid = {(int(a), int(b)): i for i, (a, b) in enumerate(g.edge_index.t())}
        for k in (1, 2, 5, 20):
            S = sum(pe.edge_pos_out(torch.nn.functional.gelu(
                pe.W_s(x[r - 1]) + pe.W_t(x[r])
                + pe.edge_pos_in_e(pe.edge_act(pe.edge_enc(g.edge_attr[eid[r - 1, r]][None])))[0]
                + pe.edge_pos_in_p(pe.pos_emb.weight[r - 1]))) for r in range(1, k + 1))
            want = pe.norm(S / k ** 0.5 + pe.hop_emb.weight[k])
            assert torch.allclose(P[0, k], want, atol=1e-4), k
        swapped = g.clone()
        E = g.num_edges // 2
        for off in (0, E):
            swapped.edge_attr[[off + 1, off + 3]] = g.edge_attr[[off + 3, off + 1]]
        P2, out2 = path_embedding(model, swapped, args)
        print("swap of two path edges: |dP| = %.4f, |dlogit| = %.6f"
              % ((P - P2)[0, 5].abs().max(), (out - out2)[0].abs()))
        assert (P - P2)[0, 5].abs().max() > 1e-3

        # 6. max_hops must be at least k + 1: distance 20 has a path, 21 does not.
        assert P[0, 20].sub(pe.norm(pe.hop_emb.weight[20])).abs().max() > 1e-3
        assert P[0, 21].sub(pe.norm(pe.hop_emb.weight[M.MAX_HOPS])).abs().max() < 1e-5

    # 7. The 10862c5 readouts refuse node-level tasks.
    try:
        M.build(M.make_args(["--path_readout", "endpoint"]), graphs)
        raise SystemExit("path_readout unexpectedly accepted")
    except ValueError as e:
        print("path_readout on a node task:", e)
    n = sum(p.numel() for p in model.parameters())
    print(f"torch {torch.__version__} | parameters {n:,} | ALL PASSED")


if __name__ == "__main__":
    main()
