"""Attribution, ablations and the phase 5 job list (CPU). python -m synthetic_bench.test_attribution"""
import json
import os
import tempfile

import numpy as np
import torch
from torch_geometric.data import Batch

from synthetic_bench import adapters, attribution as A, jobs as J, tasks as S
from synthetic_bench.configs import DEFAULT, MODELS, SEARCH, ablate
from synthetic_bench.test_models import edit, graphs_of, logits


class Oracle:
    """A 'model' that computes the true score, or only a shortcut of it."""
    def __init__(self, task, wrong=False):
        self.task, self.wrong, (self.a, self.b, self.w) = task, wrong, map(
            lambda v: torch.tensor(v, dtype=torch.float32), S.hidden_vectors(task))

    collate = staticmethod(Batch.from_data_list)

    def to(self, batch, device):
        return batch

    def eval(self):
        pass

    def __call__(self, batch):
        out = []
        for g in batch.to_data_list():
            s, t = int(g.src_idx[g.planted_src][0]), int(g.target_idx)
            if self.task == "T1":
                pick = g.src_idx[~g.planted_src] if self.wrong else torch.tensor([s])
                out.append((g.x[pick, :S.DIM] @ self.a).sum())
            elif self.task == "C2":
                out.append(g.x[t, :S.DIM] @ self.b + (0 if self.wrong else g.x[s, :S.DIM] @ self.a))
            else:
                E = torch.arange(g.edge_index.size(1) // 2)
                pick = E[~torch.isin(E, g.path_edge_idx)] if self.wrong else g.path_edge_idx
                out.append((g.edge_attr[pick] @ self.w).mean())
        return torch.stack(out)


def test_scores():
    planted = np.array([True, False, False, True])
    assert A.score(np.array([4., 1, 2, 3]), planted, None)[:2] == (1.0, 1.0)
    assert A.score(np.array([0., 5, 6, 0]), planted, None)[:2] == (0.0, 0.0)
    assert A.score(np.ones(4), planted, None)[1] == 0.5                    # ties
    near = np.array([False, True, False, False])
    assert A.score(np.array([4., 5, 0, 3]), planted, near) == (0.5, 0.5, 0.0)


def test_oracle():
    for level in ("T1_k4", "T3_k5", "C1", "C2"):
        task, gs = S.LEVELS[level][0], graphs_of(level, 6, "test")
        before = [g.x.clone() for g in gs], [g.edge_attr.clone() for g in gs]
        right = A.item_changes(Oracle(task), Oracle(task), gs, gs, task, "cpu", 16, 0)
        assert right["hit_rate"] == 1 and right["auroc"] == 1, (level, right)
        assert right["near_auroc"] == (None if task == "T1" else 1)
        o = Oracle(task, wrong=True)
        wrong = A.item_changes(o, o, gs, gs, task, "cpu", 16, 0)
        assert wrong["hit_rate"] == (0.5 if task == "C2" else 0), (level, wrong)
        assert wrong["auroc"] < 0.8
        assert all(torch.equal(g.x, x) and torch.equal(g.edge_attr, e)
                   for g, x, e in zip(gs, *before)), "a graph was modified"


def ours(cfg):
    torch.manual_seed(0)
    ad = adapters.make("ours", cfg, S.DIM + 2, S.DIM)
    net = ad.build()
    for layer in net.model.layers:                            # the path gate starts at 0
        if hasattr(layer.attn, "path_gate_scale"):
            torch.nn.init.constant_(layer.attn.path_gate_scale, 0.3)
    return ad, net


def test_switch_offs():
    gs = graphs_of("T3_k5", 3)
    for cfg in (SEARCH["ours"][0], SEARCH["ours"][5]):
        ad, net = ours(cfg)
        base, m = logits(ad, net, gs), net.model
        offs = {A.head_label(s): A.head_off(m, h) for h, s in enumerate(m.head_hop_sets)}
        assert len(offs) == m.num_heads
        offs.update(whole=A.path_off(m, "whole"), content=A.path_off(m, "content"),
                    all=A.nodes_off(m, "all"), values=A.nodes_off(m, "values"))
        out = {}
        for name, off in offs.items():
            with off:
                out[name] = logits(ad, net, gs)
            assert not torch.allclose(out[name], base, atol=1e-7), name
            assert torch.equal(logits(ad, net, gs), base), f"{name} was not undone"
        assert not torch.allclose(out["whole"], out["content"])


def test_ablations():
    gs = graphs_of("T3_k5", 3)
    cfg = SEARCH["ours"][5]
    kept = json.dumps(cfg)
    flip = [edit(g, edge=int(g.path_edge_idx[0])) for g in gs]
    masks = {}
    for what in (None, "nopath", "nomask"):
        ad, net = ours(ablate(cfg, what) if what else cfg)
        store = []
        h = net.model.layers[0].attn.register_forward_pre_hook(lambda m, i: store.append(i[1]))
        same = torch.equal(logits(ad, net, gs), logits(ad, net, flip))
        h.remove()
        assert same == (what == "nopath"), what              # its only access to edges
        masks[what] = store[0]
        n = sum(p.numel() for p in net.parameters())
        print(f"ours, {what or 'full'}: {n:,} parameters, "
              f"{store[0].float().mean():.3f} of node pairs per head")
        net.train()
        net(ad.to(ad.collate(ad.prepare(gs)), "cpu")).sum().backward()
    assert masks["nomask"].all() and torch.equal(masks[None], masks["nopath"])
    assert not masks[None].all() and json.dumps(cfg) == kept


def test_jobs():
    saved = J.FINAL_CONFIGS
    with tempfile.TemporaryDirectory() as d:
        J.FINAL_CONFIGS = os.path.join(d, "f.json")
        with open(J.FINAL_CONFIGS, "w") as f:
            json.dump(dict(configs={lv: {m: 3 for m in MODELS} for lv in J.FINAL_LEVELS},
                           no_early_stopping=[["grit", "T1_k2"]]), f)
        js = J.jobs("final")
    J.FINAL_CONFIGS = saved
    seen = {J.parse(n) for n, _, _ in js}
    #  5 models x 3 seeds x (11 levels + 2 sizes), path off at 5 levels, masks off at 8
    assert len(js) == len(seen) == 5 * 3 * 13 + 3 * 5 + 3 * 8, len(js)
    assert {s[4] for s in seen} == {1, 2, 3}
    for name, _, args in js:
        m, ab, lv, n, s = J.parse(name)
        a = dict(zip(args[::2], args[1::2]))
        assert (a["--model"], a["--level"], a["--seed"], a["--config"]) == (m, lv, str(s), "3")
        assert a.get("--ablate") == ab and a.get("--n_train") == (str(n) if n else None)
        full = (m, lv) == ("grit", "T1_k2") or (m != "ours" and n != 8000 and lv in (
            "T3_k5", "T3_k10", "T3_k20", "T1_k6", "T1_k8"))
        assert ("--patience" in a) == full, name
    fix = J.jobs("fix")
    assert len(fix) == len({j[0] for j in fix}) == 58
    assert DEFAULT["ours"] == SEARCH["ours"][0]


if __name__ == "__main__":
    torch.set_num_threads(2)
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("PASS", name, flush=True)
