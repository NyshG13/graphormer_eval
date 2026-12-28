"""CPU tests on tiny graphs (no download, no GPU). Run them on the VM too: there the
torch version is the one the runs use (1.13.1).

    python scripts/pattern_improve/test_pattern_improve.py          all groups, 2 at a time
    python scripts/pattern_improve/test_pattern_improve.py flags    one group
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"      # before torch: these are CPU tests
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from scripts.pattern_gate import common as C  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import data as D  # noqa: E402
import metrics as MET  # noqa: E402
import model_hop_masked_light as M  # noqa: E402
import train_hop_masked_light as TL  # noqa: E402
from scripts.pattern_eval.test_pattern_eval import write_learnable  # noqa: E402
from scripts.pattern_gate_merw import exp3 as X, train as T  # noqa: E402
from scripts.pattern_improve import config as PC, report as PR  # noqa: E402
from scripts.pattern_pemb import config as CF  # noqa: E402
from scripts.struct_sparse.quiet import install_loader_filter  # noqa: E402
from scripts.struct_sparse.scratch import scratch_dir  # noqa: E402
from torch_compat import version_banner  # noqa: E402

FAILED = []
BEFORE = "46d265f"          # pattern-pemb's code, before the new flags
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1", PI_DIST_WORKERS="1")
TINY = dict(dataset="PATTERN", hidden_dim=16, num_heads=8, num_layers=2, max_hops=8,
            batch_size=8, max_epochs=3, num_workers=0, dist_mask_workers=1,
            use_path_embeddings=True, lr=0.01, patience=30, num_global_heads=1,
            lr_scheduler="cosine", cosine_epochs=3)


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""),
          flush=True)
    if not ok:
        FAILED.append(name)


def tiny_data(tmp):
    if not os.path.exists(os.path.join(tmp, "data", "PATTERN", "raw", "PATTERN_v2.pt")):
        write_learnable(tmp)
    os.chdir(tmp)                                   # ./data is the tiny dataset


def tiny_base(tmp) -> str:
    path = os.path.join(tmp, "base.json")
    C.write_json(path, {"EXP1": dict(CF.defaults(), **TINY)})
    return path


def py(script, *args, cwd, env=None):
    p = subprocess.run([sys.executable, os.path.join(HERE, script), *args], cwd=cwd,
                       env=dict(env or ENV, PYTHONPATH=C.EXP_DIR), stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    return p.returncode, p.stdout.decode("utf-8", "replace")


def same(a, b, path="") -> list:
    """Paths where two nested batch structures differ (tensors compared exactly)."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        ok = (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
              and a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b))
        return [] if ok else [path]
    if isinstance(a, dict):
        if set(a) != set(b):
            return [f"{path} keys"]
        return [p for k in a for p in same(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, (tuple, list)):
        if len(a) != len(b):
            return [f"{path} len"]
        return [p for i, (x, y) in enumerate(zip(a, b)) for p in same(x, y, f"{path}[{i}]")]
    if hasattr(a, "to_dict"):                       # PyG batch
        return same(dict(a.to_dict()), dict(b.to_dict()), path)
    return [] if a == b else [path]


def load_old_data():
    src = subprocess.run(["git", "show", f"{BEFORE}:./data.py"], cwd=C.EXP_DIR,
                         stdout=subprocess.PIPE, check=True).stdout
    d = os.path.join(scratch_dir("pi_old_"), "old")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"data_{BEFORE}.py")
    with open(path, "wb") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(f"data_{BEFORE}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def outputs(model, batches, train, seed=7):
    model.train(train)
    out = []
    with torch.no_grad():
        for i, b in enumerate(batches):
            torch.manual_seed(seed + i)
            out.append(T.forward(model, b, "cpu", False)[1])
    return out


# ------------------------------------------------------------------------ groups
def test_flags(tmp):
    print("flags: new flags off = the code before them, bitwise")
    tiny_data(tmp)
    d = vars(TL.build_parser().parse_args([]))
    check("the three options exist and are off by default",
          (d["rwse_steps"], d["rrwp_steps"], d["degree_scaler"]) == (0, 0, False))
    known = set(d)
    old_log = {k: v for k, v in d.items() if k not in PC.NEW_OPTIONS}
    check("a log written before them still maps to the current code, and EXP 3's "
          "(9a663b3) to its own",
          X.revision_for(known - set(old_log)) == "current"
          and X.revision_for(set(PC.NEW_OPTIONS) | X._D) == "9a663b3"
          and X.revision_for(X._D) == "9a663b3" and X.revision_for(set()) == "current"
          and X.revision_for(X._A - {"random_mask"}) is None)
    a = dict(CF.defaults(), **TINY)
    for name, extra in (("EXP 1", {}), ("R2's K=3 layout", {
            "hop_mode": "file", "hop_file": PC.hop_file_path(PC.HOP_FILE), "max_hops": 3,
            "use_pos_weight": True})):
        aa = dict(a, **extra)
        _, (tr, va, te), _, new = CF.build_current(aa, 0, "cpu", 0)
        old_mod = X.model_module(BEFORE)
        _, (otr, ova, ote), _, old, _ = X.build(
            {"args": aa, "revision": BEFORE, "n_params": None, "seed": 0}, 0, "cpu", 0,
            mod=old_mod)
        so, sn = old.state_dict(), new.state_dict()
        check(f"{name}: same weights at init (same keys, equal tensors)",
              list(so) == list(sn) and all(torch.equal(so[k], sn[k]) for k in so))
        items = [va.dataset[i] for i in range(min(6, len(va.dataset)))]
        old_data = load_old_data()
        kw = dict(max_hops=aa["max_hops"], use_path_embeddings=True, dist_as_index=True,
                  use_merw=False, path_ties="single")
        diff = same(va.collate_fn(items), old_data.collate_with_dist_masks(items, **kw))
        check(f"{name}: the data pipeline gives the same batch as before", not diff, diff[:5])
        batches = [b for _, b in zip(range(2), va)]
        for train in (False, True):
            o, n = outputs(old, batches, train), outputs(new, batches, train)
            dmax = max(float((x - y).abs().max()) for x, y in zip(o, n))
            check(f"{name}: identical logits in {'train' if train else 'eval'} mode",
                  dmax == 0.0, f"{dmax:.2e}")
        b = next(iter(tr))
        grads = []
        for m in (old, new):
            m.train()
            m.zero_grad()
            torch.manual_seed(3)
            bb, logits, _ = T.forward(m, b, "cpu", False)
            F.cross_entropy(logits, bb.y.view(-1)).backward()
            grads.append({k: p.grad for k, p in m.named_parameters() if p.grad is not None})
        check(f"{name}: identical gradients", list(grads[0]) == list(grads[1]) and all(
            torch.equal(grads[0][k], grads[1][k]) for k in grads[0]))


def test_rw(tmp):
    print("rw: RWSE / RRWP on hand-checked graphs, cache, collate")
    path3 = np.array([[0, 1, 1, 2], [1, 0, 2, 1]])          # 0 - 1 - 2
    rwse, rrwp = D.random_walk_features(3, path3, rwse_steps=4, rrwp_steps=3)
    want_rwse = np.array([[0, .5, 0, .5], [0, 1, 0, 1], [0, .5, 0, .5]])
    Mx = np.array([[0, 1, 0], [.5, 0, .5], [0, 1, 0]])
    check("path 0-1-2: return probabilities (M^k)_ii for k = 1..4",
          np.allclose(rwse, want_rwse), rwse.tolist())
    check("path 0-1-2: RRWP = [I, M, M^2], M = D^-1 A",
          np.allclose(rrwp[0], np.eye(3)) and np.allclose(rrwp[1], Mx)
          and np.allclose(rrwp[2], Mx @ Mx), rrwp.tolist())
    tri = np.array([[0, 1, 1, 2, 2, 0], [1, 0, 2, 1, 0, 2]])  # triangle + node 3 alone
    rwse, rrwp = D.random_walk_features(4, tri, rwse_steps=3, rrwp_steps=3)
    check("triangle: (M^2)_ii = 1/2, (M^2)_ij = 1/4, (M^3)_ii = 1/4; a node without "
          "edges has zeros (and 1 on RRWP's identity slice)",
          np.allclose(rwse[:3], [[0, .5, .25]] * 3) and np.allclose(rwse[3], 0)
          and np.allclose(rrwp[2][:3, :3], np.where(np.eye(3) > 0, .5, .25))
          and rrwp[0][3, 3] == 1 and np.allclose(rrwp[1][3], 0))
    dup = np.concatenate([path3, path3], 1)
    check("an edge listed twice counts once",
          np.allclose(D.random_walk_features(3, dup, rwse_steps=4)[0], want_rwse))

    class G:
        def __init__(self, n, ei):
            self.num_nodes, self.edge_index = n, torch.as_tensor(ei)
    ds = [G(3, path3), G(4, tri)]
    cache = os.path.join(tmp, "cache")
    for kind, steps in (("rwse", 4), ("rrwp", 3)):
        st = D.precompute_rw_features(ds, cache, "train", kind, steps, num_workers=1)
        ref = [D.random_walk_features(g.num_nodes, g.edge_index.numpy(),
                                      **{f"{kind}_steps": steps})[kind == "rrwp"]
               for g in ds]
        tol = 1e-6 if kind == "rwse" else 1e-3                   # float16 for RRWP
        check(f"{kind} cache: stored values equal the computation",
              all(np.allclose(np.asarray(st[i], np.float64), ref[i], atol=tol)
                  for i in range(2)))
        st2 = D.precompute_rw_features(ds, cache, "train", kind, steps, num_workers=1)
        check(f"{kind} cache is reused", st2.dat_path == st.dat_path
              and np.array_equal(np.asarray(st2[1]), np.asarray(st[1])))
    tiny_data(tmp)
    a = dict(CF.defaults(), **TINY, rwse_steps=4, rrwp_steps=3)
    _, (tr, va, te), _, _ = CF.build_current(a, 0, "cpu", 0)
    b = next(iter(va))
    g = b[0]
    n_b = torch.bincount(g.batch)
    N = int(n_b.max())
    check("the batch carries rwse (nodes, 4) and rrwp (B, 3, N, N), in the dense layout",
          tuple(g.rwse.shape) == (g.num_nodes, 4) and tuple(g.rrwp.shape)
          == (int(n_b.numel()), 3, N, N) and g.rrwp.dtype == torch.float16)
    first = va.dataset.pyg_dataset[0]
    r0, p0 = D.random_walk_features(first.num_nodes, first.edge_index.numpy(), 4, 3)
    n0 = int(n_b[0])
    check("its values are the first graph's, padding zero",
          np.allclose(g.rwse[:n0].numpy(), r0, atol=1e-6)
          and np.allclose(g.rrwp[0, :, :n0, :n0].float().numpy(), p0, atol=1e-3)
          and (n0 == N or float(g.rrwp[0, :, n0:].abs().sum()) == 0))
    check("the rest of the batch tuple is unchanged (same length as without)",
          len(b) == 4 and isinstance(b[3], dict))


def tiny_model(**kw):
    info = D.get_dataset_info("PATTERN")
    base = dict(hidden_dim=16, num_heads=8, num_layers=2, max_hops=3, hop_mode="file",
                hop_file=PC.hop_file_path(PC.HOP_FILE), output_dim=2, task_level="node",
                dataset_name="PATTERN", node_feat_dim=info.get("node_feat_dim"),
                edge_feat_dim=info.get("edge_feat_dim"), use_path_embeddings=True,
                dropout=0.0)
    return M.HopMaskedTransformerModel(**dict(base, **kw))


def test_model(tmp):
    print("model: hop layout, RRWP bias and masks, degree scaler, RWSE, parameters")
    hs = M.build_head_hop_sets(3, 8, mode="file", include_self=True,
                               hop_file=PC.hop_file_path(PC.HOP_FILE))
    check("hops_pattern_k3_8heads.json: 4 x {1}, 3 x {2} (with self), 1 global",
          hs == [[0, 1]] * 4 + [[0, 2]] * 3 + [None], hs)
    m = tiny_model()
    # path 0-1-2-3: d(0, 3) = 3 >= K
    dist = torch.full((1, 4, 4), -1, dtype=torch.long)
    full = torch.tensor([[0, 1, 2, 3], [1, 0, 1, 2], [2, 1, 0, 1], [3, 2, 1, 0]])
    dist[0] = torch.where(full < 3, full, torch.full_like(full, -1))
    dm = (dist.unsqueeze(1) == torch.arange(3).view(1, -1, 1, 1)).float()
    mask = m._build_per_head_mask(dm, m.head_hop_sets)[0]
    far = full >= 3
    check("K=3: a distance-3 pair is seen by the global head only",
          bool(mask[7][far].all()) and not bool(mask[:7][:, far].any()))
    check("K=3: heads 0-3 see distances 0 and 1, heads 4-6 distances 0 and 2",
          all(torch.equal(mask[h], (full == 0) | (full == 1)) for h in range(4))
          and all(torch.equal(mask[h], (full == 0) | (full == 2)) for h in range(4, 7)))

    att = M.HopMaskedMHA(16, 8, 0.0, rrwp_steps=3)
    with torch.no_grad():
        att.rrwp_bias.weight.fill_(1e4)
        att.rrwp_bias.bias.zero_()
    x = torch.randn(1, 4, 16)
    nm = torch.ones(1, 4, dtype=torch.bool)
    per_head = mask.unsqueeze(0)
    rr = torch.rand(1, 4, 4, 3)
    seen = []
    real = M.F.softmax

    def spy(t, dim=-1, **k):
        out = real(t, dim=dim, **k)
        seen.append(out.detach())
        return out
    M.F.softmax = spy
    try:
        att(x, per_head, nm, rrwp=rr)
        att.rrwp_bias = None
        att(x, per_head, nm)
    finally:
        M.F.softmax = real
    with_b, without = seen
    check("RRWP bias: pairs a head may not see keep attention exactly 0, even with a "
          "huge bias", float(with_b[0][~per_head[0]].abs().max()) == 0.0)
    check("RRWP bias: it does change the attention on the pairs a head sees",
          float((with_b - without).abs().max()) > 1e-3)

    torch.manual_seed(0)
    plain = tiny_model()
    torch.manual_seed(0)
    scaled = tiny_model(degree_scaler=True)
    sp, ss = plain.state_dict(), scaled.state_dict()
    extra = sorted(set(ss) - set(sp))
    check("degree scaler: only theta1/theta2 per layer are new, and the shared weights "
          "are initialised identically",
          extra == [f"layers.{i}.deg_scale_{j}" for i in range(2) for j in (1, 2)]
          and all(torch.equal(sp[k], ss[k]) for k in sp))
    tiny_data(tmp)
    a = dict(CF.defaults(), **dict(TINY, max_hops=3, hop_mode="file",
                                   hop_file=PC.hop_file_path(PC.HOP_FILE)))
    _, (_, va, _), _, _ = CF.build_current(a, 0, "cpu", 0)
    batches = [b for _, b in zip(range(2), va)]
    o_p, o_s = outputs(plain, batches, False), outputs(scaled, batches, False)
    check("degree scaler: identity at init (theta1 = 1, theta2 = 0)",
          all(torch.equal(x, y) for x, y in zip(o_p, o_s)))
    with torch.no_grad():
        scaled.layers[0].deg_scale_2.fill_(0.5)
    check("degree scaler: theta2 != 0 changes the output",
          max(float((x - y).abs().max()) for x, y in zip(o_p, outputs(scaled, batches,
                                                                     False))) > 1e-4)
    g = batches[0][0]
    ld = M.HopMaskedTransformerModel._dense_log_degree(g, int(g.batch.max()) + 1,
                                                       int(torch.bincount(g.batch).max()))
    deg0 = torch.bincount(torch.unique(g.edge_index, dim=1)[0], minlength=g.num_nodes)
    n0 = int(torch.bincount(g.batch)[0])
    check("log(1 + degree) per node, in the dense layout",
          torch.allclose(ld[0, :n0, 0], torch.log1p(deg0[:n0].float())))
    rw = tiny_model(rwse_steps=4)
    try:
        T.forward(rw, batches[0], "cpu", False)
        raised = False
    except ValueError as e:
        raised = "RWSE" in str(e)
    check("RWSE on, but no RWSE in the batch: a clear error", raised)
    try:
        tiny_model(rrwp_steps=8, multihop_attn=True)
        raised = False
    except ValueError:
        raised = True
    check("RRWP with multihop_attn is refused", raised)

    info = D.get_dataset_info("PATTERN")
    full_kw = dict(hidden_dim=64, num_heads=8, num_layers=4, output_dim=2,
                   task_level="node", dataset_name="PATTERN",
                   node_feat_dim=info.get("node_feat_dim"),
                   edge_feat_dim=info.get("edge_feat_dim"), use_path_embeddings=True)
    counts = {}
    k3 = dict(max_hops=3, hop_mode="file", hop_file=PC.hop_file_path(PC.HOP_FILE))
    for r, kw in (("EXP1/R1", dict(max_hops=8, num_global_heads=1)), ("R2", k3),
                  ("R3", dict(k3, rwse_steps=16)),
                  ("R4", dict(k3, rwse_steps=16, rrwp_steps=8)),
                  ("R5", dict(k3, rwse_steps=16, rrwp_steps=8, degree_scaler=True))):
        counts[r] = PC.n_params(M.HopMaskedTransformerModel(**full_kw, **kw))
    check("parameters: EXP 1 / R1 = 226,630, as pattern_pemb's EXP 1",
          counts["EXP1/R1"] == 226630, counts)
    check("parameters: RWSE +16*64+64, RRWP +4*(8*8+8), degree scaler +4*2*64, all "
          "within 500k", counts["R3"] - counts["R2"] == 1088
          and counts["R4"] - counts["R3"] == 288 and counts["R5"] - counts["R4"] == 512
          and max(counts.values()) <= PC.PARAM_BUDGET, counts)


def test_loss(tmp):
    print("loss: --use_pos_weight gives inverse-frequency class weights")
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.176).astype(np.int64)
    w = MET.compute_class_weights(y, 2)
    n = np.bincount(y)
    inv = n.sum() / (2 * n)
    check("compute_class_weights = N / (2 n_c), scaled to mean 1",
          np.allclose(w, inv / inv.mean()) and abs(w.mean() - 1) < 1e-12, str(w))
    check("so the pattern / non-pattern ratio is n_non-pattern / n_pattern",
          abs(w[1] / w[0] - n[0] / n[1]) < 1e-9)
    logits = torch.randn(5000, 2)
    yt = torch.as_tensor(y)
    ce = F.cross_entropy(logits, yt, reduction="none")
    wt = torch.as_tensor(w, dtype=torch.float32)
    loss = torch.nn.CrossEntropyLoss(weight=wt, ignore_index=-1)(logits, yt)
    check("the loss is sum_i w[y_i] CE_i / sum_i w[y_i]",
          torch.allclose(loss, (wt[yt] * ce).sum() / wt[yt].sum()))
    bg = torch.as_tensor((n.sum() - n) / n.sum(), dtype=torch.float32)  # benchmarking-gnns
    check("benchmarking-gnns' (V - n_c) / V weights give the same loss",
          torch.allclose(loss, F.cross_entropy(logits, yt, weight=bg), atol=1e-6))
    tiny_data(tmp)
    a = dict(CF.defaults(), **TINY, use_pos_weight=True)
    _, (tr, _, _), task, _ = CF.build_current(a, 0, "cpu", 0)
    cw = PC.class_weights(task, tr)
    check("on the data: the task's weights are compute_class_weights of the training "
          "labels", cw["same_as_compute_class_weights"]
          and np.allclose(cw["weights"], cw["inverse_frequency_mean_1"], atol=1e-6), cw)
    _, _, task0, _ = CF.build_current(dict(a, use_pos_weight=False), 0, "cpu", 0)
    check("without the flag the loss is unweighted", task0.loss_fn.weight is None)


def make_config(tmp) -> str:
    cfg = os.path.join(tmp, "cfg.json")
    rc, text = py("config.py", "--base", tiny_base(tmp), "--out", cfg, cwd=tmp)
    if rc:
        raise RuntimeError(text[-3000:])
    return cfg


def test_config(tmp):
    print("config: R1..R5, one change each, and the checks")
    tiny_data(tmp)
    cfg = C.read_json(make_config(tmp))
    runs = cfg["runs"]
    base = dict(CF.defaults(), **TINY)
    diffs = []
    prev = dict(base, max_epochs=100, cosine_epochs=100)
    for r in PC.RUNS:
        diffs.append(sorted(k for k in runs[r]["args"] if runs[r]["args"][k] != prev[k]))
        prev = runs[r]["args"]
    check("each run adds exactly its change",
          diffs == [["use_pos_weight"], ["hop_file", "hop_mode", "max_hops"],
                    ["rwse_steps"], ["rrwp_steps"], ["degree_scaler"]], diffs)
    check("training: 100 epochs (cosine 100), early stopping from epoch 60, patience as "
          "EXP 1, selection on weighted accuracy from R1 on",
          all(runs[r]["args"]["max_epochs"] == 100 == runs[r]["args"]["cosine_epochs"]
              and runs[r]["train"] == {"select_metric": "weighted_acc", "min_epochs": 60}
              and runs[r]["args"]["patience"] == TINY["patience"] for r in PC.RUNS))
    check("R2: K=3, the hop file", runs["R2"]["args"]["max_hops"] == 3
          and runs["R2"]["args"]["hop_file"] == PC.HOP_FILE)
    ch = cfg["checks"]
    check("checks: parameters of every run, within the budget, growing with each feature",
          set(ch["params"]) == set(PC.RUNS) and max(ch["params"].values()) <= 500000
          and ch["params"]["R3"] > ch["params"]["R2"], ch["params"])
    check("checks: class weights recorded", ch["class_weight"]["weights"][1]
          > ch["class_weight"]["weights"][0] and ch["class_weight"][
              "same_as_compute_class_weights"])
    check("checks: the K=3 layout check ran", ch["hops"]["only_global_heads_see_them"]
          and ch["hops"]["near_pairs_follow_the_layout"] and ch["hops"]["path_levels"] == 2,
          ch["hops"])
    check("the options table lists every option that differs from EXP 1",
          {o["option"] for o in cfg["options"]} >= {"use_pos_weight", "hop_mode",
                                                    "max_hops", "rwse_steps", "rrwp_steps",
                                                    "degree_scaler", "select_metric",
                                                    "min_epochs", "max_epochs"})


def test_train(tmp):
    print("train: selection on weighted accuracy, min_epochs, resume, R5 end to end")
    tiny_data(tmp)
    cfg_path = make_config(tmp)
    cfg = C.read_json(cfg_path)
    cfg["runs"]["R1"]["args"].update(max_epochs=5, patience=1)
    cfg["runs"]["R1"]["train"]["min_epochs"] = 4
    C.write_json(cfg_path, cfg)

    def train(r, tag="", extra=()):
        return py("train.py", "--config", cfg_path, "--run", r, "--seed", "0",
                  "--out", f"{tmp}/o/{r}{tag}.json", "--ckpt", f"{tmp}/ck/{r}{tag}.pt",
                  "--pred", f"{tmp}/p/{r}{tag}", "--num_workers", "0", *extra, cwd=tmp)
    rc, text = train("R1")
    r1 = C.read_json(f"{tmp}/o/R1.json") if rc == 0 else None
    check("R1 trains", rc == 0, text[-2000:])
    if r1 is None:
        return
    h = r1["history"]
    best = max(range(len(h)), key=lambda i: (h[i]["val_weighted_acc"], -i))
    check("the best epoch is the highest val weighted accuracy (first of ties)",
          r1["best_epoch"] == best and r1["select_metric"] == "weighted_acc"
          and abs(r1["val"]["weighted_acc"] - r1["best_val_logged"]) < 1e-9)
    # patience 1: without min_epochs the run would stop after its first epoch without
    # a new best; with min_epochs 4 it runs at least 4 epochs.
    first_miss = next((i for i in range(1, len(h)) if h[i]["val_weighted_acc"]
                       <= max(x["val_weighted_acc"] for x in h[:i])), None)
    check("early stopping does not end the run before min_epochs",
          r1["epochs_run"] >= 4 and (r1["epochs_run"] == 5
                                     or r1["stopped_by"] == "early_stopping"),
          f"{r1['epochs_run']} epochs, {r1['stopped_by']}, first epoch without a new "
          f"best: {first_miss}")
    check("class weights, diagnostics and predictions are recorded",
          r1["class_weight"] and r1["diag"].get("auroc_test") is not None
          and os.path.exists(f"{tmp}/p/R1_test.npz"))
    rc, _ = train("R1", "_r", ("--stop_after_epochs", "2"))
    rc2, text = train("R1", "_r")
    rr = C.read_json(f"{tmp}/o/R1_r.json") if rc == rc2 == 0 else None
    strip = lambda hh: [{k: x[k] for k in x if not k.endswith("_s")} for x in hh]  # noqa
    check("a run stopped after epoch 2 and resumed ends where an uninterrupted one does",
          rr is not None and strip(rr["history"]) == strip(h) and rr["test"] == r1["test"],
          text[-1500:] if rr is None else "")
    rc, text = train("R5", extra=("--max_epochs", "2"))
    r5 = C.read_json(f"{tmp}/o/R5.json") if rc == 0 else None
    check("R5 (every change) trains 2 epochs", rc == 0 and r5["epochs_run"] == 2,
          text[-2000:])
    if r5:
        s = r5["structure"]
        check("R5 records the degree scaler, RRWP and RWSE weights per layer",
              len(s["deg_theta2_abs"]) == 2 and len(s["rrwp_weight_norm"]) == 2
              and s["rwse_weight_norm"] > 0, s)
        check("R5 has K=3 and more parameters than R1",
              r5["config"]["args"]["max_hops"] == 3 and r5["n_params"] > r1["n_params"])
    rc, text = train("R5", extra=("--max_epochs", "2"))
    check("a finished run is skipped", rc == 0 and "[skip]" in text)


def test_pipeline(tmp):
    print("pipeline: run.sh --quick end to end, two workers on one queue")
    tiny_data(tmp)
    env = dict(ENV, GPUS="0 1", PI_WORKDIR=tmp, PI_ROOT=tmp + "/o", PI_WORKERS="0",
               PI_BASE=tiny_base(tmp), PI_PYTHON=sys.executable.replace(os.sep, "/"))
    t0 = time.time()
    p = subprocess.run(["bash", "scripts/pattern_improve/run.sh", "--quick"],
                       cwd=C.EXP_DIR, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    text = p.stdout.decode("utf-8", "replace")
    base = tmp + "/o/results/pattern_improve_quick"
    check("run.sh --quick finishes and writes both reports and the CSVs",
          p.returncode == 0 and all(os.path.exists(f"{base}/{f}") for f in (
              "REPORT.md", "REPORT_stageA.md", "results.csv", "results_stageA.csv",
              "config.json")), text[-3000:] if p.returncode else f"{time.time() - t0:.0f} s")
    starts = re.findall(r"start (R\d) seed (\d)", text)
    check("every job ran exactly once, though two workers shared the queue",
          len(starts) == len(set(starts)), starts)
    best = re.search(r"Stage C repeats (R\d)", text)
    want = {("R1", "0"), ("R1", "1"), ("R2", "0"), ("R3", "0"), ("R4", "0"), ("R5", "0")}
    if best:
        want |= {(best.group(1), s) for s in "0123"}
    check("Stage A, B, C in order; C repeats the best run on seeds 0-3, reusing done ones",
          best is not None and set(starts) == want
          and text.index("== stage A") < text.index("== stage B") < text.index("== stage C"),
          sorted(starts))
    rows = sorted(os.listdir(f"{base}/train")) if os.path.isdir(f"{base}/train") else []
    check("2 epochs per run", rows and all(C.read_json(f"{base}/train/{r}")["epochs_run"]
                                            == 2 for r in rows))
    md = open(f"{base}/REPORT.md", encoding="utf-8").read() if p.returncode == 0 else ""
    check("the report: quick banner, stages A-C, changes, final vs published, checks",
          all(s in md for s in ("QUICK RUN", "## Stage A", "## Stage B", "## Stage C",
                                "## What each change added", "## Final", "GRIT",
                                "GatedGCN", "### Checks", "Class weights", "K=3 hop layout")))
    check("nothing was pushed", "quick run done (not pushed)" in text
          and "pushed to" not in text.replace("not pushed", ""))
    p = subprocess.run(["bash", "scripts/pattern_improve/run.sh", "--quick"],
                       cwd=C.EXP_DIR, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    text = p.stdout.decode("utf-8", "replace")
    check("rerunning resumes: nothing is trained again",
          p.returncode == 0 and "start R" not in text and "[skip]" in text, text[-1500:])


def test_hygiene(tmp):
    print("hygiene: repository rules")
    src = {f: open(os.path.join(HERE, f), encoding="utf-8").read()
           for f in os.listdir(HERE) if f.endswith((".py", ".sh"))
           and f != os.path.basename(__file__)}
    shared = {f: open(os.path.join(C.EXP_DIR, f), encoding="utf-8").read()
              for f in ("data.py", "model_hop_masked_light.py", "train_hop_masked_light.py")}
    bad = [f"{f}: {l.strip()}" for f, s in src.items() for l in s.splitlines()
           if re.search(r"(?<!external)/tmp\b", l) and "never" not in l]
    check("no script uses /tmp, and TMPDIR is external/tmp",
          not bad and 'export TMPDIR="$REPO/external/tmp"' in src["run.sh"], "; ".join(bad))
    api = re.compile(r"\.(any|all)\(\s*(dim\s*=\s*)?\(|torch\.(compile|func|vmap)\b|"
                     r"scaled_dot_product|\.mT\b|cuda:[1-9]")
    new_code = "\n".join(src.values())
    for f, s in shared.items():
        new_code += s
    check("no torch-2-only call and no hard-coded device (new scripts and the shared "
          "files)", not api.search(new_code))
    sh = src["run.sh"]
    check("one worker per GPU, from GPUS (default 1 3), CUDA_VISIBLE_DEVICES per worker",
          'read -r -a GPU_LIST <<< "${GPUS:-1 3}"' in sh
          and 'CUDA_VISIBLE_DEVICES="$gpu"' in sh and "CUDA_DEVICE_ORDER=PCI_BUS_ID" in sh)
    check("14 GPU-hours: 1.5 h per run, at most 9 runs",
          'MAX_HOURS="${PI_MAX_HOURS:-1.5}"' in sh and 1.5 * 9 <= 14)
    check("Stage A is pushed before Stage B starts; the quick run never pushes",
          "BRANCH=pattern-improve" in sh and sh.index('push "PATTERN improve: Stage A')
          < sh.index("stage B R2:0") and '[ -z "$QUICK" ] || return 0' in sh)
    check("no token is written anywhere", not re.search(r"ghp_|github_pat_|token=", new_code))


def test_followup(tmp):
    print("followup: R6 = R4 with 8 layers and dropout 0.1, the decision rule, followup.sh")
    from scripts.pattern_improve import followup as FU
    os.environ.setdefault("PI_DIST_WORKERS", "1")
    tiny_data(tmp)
    main = os.path.join(tmp, "main")
    os.makedirs(os.path.join(main, "train"))
    shutil.copy(make_config(tmp), os.path.join(main, "config.json"))
    mcfg = C.read_json(os.path.join(main, "config.json"))
    fcfg = os.path.join(tmp, "fcfg.json")
    rc, text = py("followup.py", "config", "--main", os.path.join(main, "config.json"),
                  "--out", fcfg, cwd=tmp)
    check("followup config runs", rc == 0, text[-2000:])
    if rc:
        return
    f = C.read_json(fcfg)
    r4, r6 = mcfg["runs"]["R4"], f["runs"]["R6"]
    diff = sorted(k for k in set(r4["args"]) | set(r6["args"])
                  if r4["args"].get(k) != r6["args"].get(k))
    check("R6 is R4 with only num_layers 8 and dropout 0.1; same training options",
          diff == ["dropout", "num_layers"] and r6["args"]["num_layers"] == 8
          and r6["args"]["dropout"] == 0.1 and r6["train"] == r4["train"]
          and r6["args"]["attn_dropout"] is None and r6["args"]["head_dropout"] is None,
          diff)
    check("the check builds 8 layers with dropout 0.1, within the budget",
          f["checks"]["num_layers"] == 8 and f["checks"]["dropout"] == 0.1
          and f["checks"]["params"]["R6"] > mcfg["checks"]["params"]["R4"]
          and f["checks"]["params"]["R6"] <= PC.PARAM_BUDGET, f["checks"])

    # the real sizes: R4's recorded config of the full run, built here on tiny graphs
    real = os.path.join(C.EXP_DIR, "results", "pattern_improve", "config.json")
    if os.path.exists(real):
        rc_ = C.read_json(real)
        n = {}
        for name, args in (("R4", rc_["runs"]["R4"]["args"]),
                           ("R6", FU.build(rc_)["R6"]["args"])):
            _, _, _, model = CF.build_current(PC.resolved(args), 0, "cpu", 0)
            n[name] = PC.n_params(model)
            if name == "R6":
                attn = [m for m in model.modules() if hasattr(m, "rrwp_bias")]
                drops = sorted({round(m.p, 3) for m in model.modules()
                                if isinstance(m, torch.nn.Dropout)})
            del model
        check("real sizes: R4 as recorded, R6 within 500k", n["R4"] ==
              rc_["checks"]["params"]["R4"] and n["R6"] <= PC.PARAM_BUDGET, n)
        check("R6 has 8 attention layers, each with the RRWP bias, and every dropout "
              "at 0.1 (attention and head follow --dropout)",
              len(attn) == 8 and all(m.rrwp_bias is not None for m in attn)
              and set(drops) <= {0.0, 0.1} and 0.1 in drops, (len(attn), drops))
        print(f"  R4 {n['R4']:,} parameters, R6 {n['R6']:,}", flush=True)
    else:
        check("results/pattern_improve/config.json is in the repository", False)

    def fake(seed, tw):
        return {"test": {"weighted_acc": tw}, "seed": seed, "stopped_by": "max_epochs"}
    cases = [({0: 0.873, 1: 0.8725}, "more"), ({0: 0.873, 1: 0.8720}, "stop"),
             ({0: 0.871, 1: 0.880}, "stop"), ({0: 0.880}, "missing")]
    got = [FU.decision({("R6", s): fake(s, v) for s, v in c.items()})[0] for c, _ in cases]
    check("decision: more only if both seeds beat 0.8720 (strictly); a missing seed "
          "decides nothing", got == [w for _, w in cases], got)

    # R4 on two seeds (2 epochs) so the report has something to compare with
    for s in (0, 1):
        rc, text = py("train.py", "--config", os.path.join(main, "config.json"), "--run",
                      "R4", "--seed", str(s), "--out", f"{main}/train/R4_s{s}.json",
                      "--ckpt", f"{tmp}/ck/R4_s{s}.pt", "--pred", f"{main}/pred/R4_s{s}",
                      "--num_workers", "0", "--max_epochs", "2", cwd=tmp)
        if rc:
            check("tiny R4 trains", False, text[-1500:])
            return
    for thr, want in (("0", ["0", "1", "2", "3"]), ("1", ["0", "1"])):
        root = f"{tmp}/o{thr}"
        env = dict(ENV, GPUS="0 1", PI_WORKDIR=tmp, PI_ROOT=root, PI_WORKERS="0",
                   PI_MAIN=main, PI_THRESHOLD=thr,
                   PI_PYTHON=sys.executable.replace(os.sep, "/"))
        p = subprocess.run(["bash", "scripts/pattern_improve/followup.sh", "--quick"],
                           cwd=C.EXP_DIR, env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT)
        text = p.stdout.decode("utf-8", "replace")
        base = f"{root}/results/pattern_improve_quick/followup"
        starts = re.findall(r"start R6 seed (\d)", text)
        check(f"followup.sh --quick, threshold {thr}: seeds {want}, each once, "
              f"one worker per GPU", p.returncode == 0 and sorted(starts) == want
              and text.count("[GPU 0] start") + text.count("[GPU 1] start") == len(want)
              and os.path.exists(f"{base}/REPORT.md") and os.path.exists(f"{base}/results.csv"),
              text[-2500:])
        if thr == "0":
            check("seeds 2 and 3 start only after seeds 0 and 1 have ended",
                  p.returncode == 0 and "start R6 seed 2" in text
                  and text.index("== stage F1 finished") < text.index("start R6 seed 2"))
        md = open(f"{base}/REPORT.md", encoding="utf-8").read() if p.returncode == 0 else ""
        need = ("QUICK RUN", "## R6 vs R4", "**Decision rule:**",
                "**Outcome:**", "### Underfitting check",
                "## Our configuration vs the published", "GRIT",
                "GPS", "10 (GritTransformer", "6 (GatedGCN",
                "**Parameters:** R6", "R4 (Stage C), seed 0",
                "Same seeds, R6 minus R4")
        miss = [x for x in need if x not in md]
        outcome = re.search(r"\*\*Outcome:\*\*.*", md)
        check(f"report (threshold {thr}): R6 vs R4, decision, underfitting check, "
              "published configs, parameters",
              not miss and outcome is not None and outcome.group(0).startswith(
                  "**Outcome:** seeds 2 and 3 run" if thr == "0"
                  else "**Outcome:** stop at 2 seeds"),
              f"missing {miss}; {outcome.group(0) if outcome else 'no outcome'}")
        check(f"nothing was pushed (threshold {thr})", "pushed to" not in
              text.replace("not pushed", "") and "quick run done (not pushed)" in text)
    p = subprocess.run(["bash", "scripts/pattern_improve/followup.sh", "--quick"],
                       cwd=C.EXP_DIR, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    text = p.stdout.decode("utf-8", "replace")
    check("rerunning resumes: nothing is trained again",
          p.returncode == 0 and "start R6" not in text and "[skip]" in text, text[-1500:])
    sh = open(os.path.join(HERE, "followup.sh"), encoding="utf-8").read()
    check("followup.sh: GPUs from GPUS (default 1 3), TMPDIR external/tmp, pushes to "
          "pattern-improve, 0.8720",
          'read -r -a GPU_LIST <<< "${GPUS:-1 3}"' in sh and 'CUDA_VISIBLE_DEVICES="$gpu"'
          in sh and 'export TMPDIR="$REPO/external/tmp"' in sh
          and "BRANCH=pattern-improve" in sh and 'PI_THRESHOLD:-0.8720' in sh
          and FU.THRESHOLD == 0.8720)


def test_final(tmp):
    print("final: R7 = R6 with GRIT's optimisation, the val rule, final.sh, FINAL_REPORT")
    from scripts.pattern_improve import final as FI
    os.environ.setdefault("PI_DIST_WORKERS", "1")
    tiny_data(tmp)
    main = os.path.join(tmp, "main")
    fu = os.path.join(tmp, "fu")
    os.makedirs(main)
    os.makedirs(fu)
    shutil.copy(make_config(tmp), os.path.join(main, "config.json"))
    rc, text = py("followup.py", "config", "--main", f"{main}/config.json",
                  "--out", f"{fu}/config.json", cwd=tmp)
    if rc:
        check("tiny R6 config", False, text[-1500:])
        return
    out = os.path.join(tmp, "fu_out.json")
    rc, text = py("final.py", "config", "--main", f"{main}/config.json", "--src",
                  f"{fu}/config.json", "--out", out, cwd=tmp)
    check("final config runs", rc == 0, text[-2000:])
    if rc:
        return
    f = C.read_json(out)
    r6, r7 = f["runs"]["R6"], f["runs"]["R7"]
    diff = sorted(k for k in set(r6["args"]) | set(r7["args"])
                  if r6["args"].get(k) != r7["args"].get(k))
    a7 = r7["args"]
    check("R7 is R6 with only dropout 0, attention dropout 0.2, weight decay 1e-5, "
          "lr 5e-4 and 5 warmup epochs; R6 unchanged; same training options",
          diff == ["attn_dropout", "dropout", "lr", "warmup_ratio", "weight_decay"]
          and a7["dropout"] == 0.0 and a7["attn_dropout"] == 0.2
          and a7["weight_decay"] == 1e-5 and a7["lr"] == 5e-4
          and abs(a7["warmup_ratio"] * a7["cosine_epochs"] - 5) < 1e-9
          and r7["train"] == r6["train"] and r6 == C.read_json(f"{fu}/config.json")["runs"]["R6"],
          diff)
    check("R7 has R6's size", f["checks"]["params"]["R7"] == f["checks"]["params"]["R6"]
          and f["checks"]["r7"]["warmup_epochs"] == 5.0, f["checks"])
    rc, text = py("final.py", "config", "--main", f"{main}/config.json", "--src",
                  f"{fu}/config.json", "--out", out, "--no_check", cwd=tmp)
    check("rerunning config keeps R7 and changes nothing", rc == 0 and "[skip]" in text
          and C.read_json(out) == f, text[-500:])
    bad = C.read_json(f"{fu}/config.json")
    bad["runs"]["R6"]["args"]["lr"] = 0.1
    C.write_json(f"{tmp}/bad.json", bad)
    rc, text = py("final.py", "config", "--main", f"{main}/config.json", "--src",
                  f"{tmp}/bad.json", "--out", f"{tmp}/bad_out.json", "--no_check", cwd=tmp)
    check("an R6 that is not R4 + 8 layers + dropout 0.1 is refused",
          rc == 3 and "refusing" in text and not os.path.exists(f"{tmp}/bad_out.json"))

    # the real R6 config: R7's real size, the dropout modules and the warmup
    real = os.path.join(C.EXP_DIR, "results", "pattern_improve", "followup", "config.json")
    if os.path.exists(real):
        r7real = FI.r7_from(C.read_json(real)["runs"]["R6"])
        ns, (tr, _, _), task, model = CF.build_current(PC.resolved(r7real["args"]), 0,
                                                       "cpu", 0)
        n = PC.n_params(model)
        drops = sorted({round(m.p, 3) for m in model.modules()
                        if isinstance(m, torch.nn.Dropout)})
        attn_p = sorted({round(m.attn_dropout.p if hasattr(m.attn_dropout, "p")
                               else m.attn_dropout, 3) for m in model.modules()
                         if hasattr(m, "rrwp_bias") and hasattr(m, "attn_dropout")})
        opt, sched, _ = TL.build_optimizer_and_schedulers(model, ns, 10, True)
        lrs = []
        for _ in range(60):
            lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
        wds = sorted({g["weight_decay"] for g in opt.param_groups})
        check("real size: R7 427,594 parameters like R6", n == 427594, n)
        check("R7: residual and head dropout 0, attention dropout 0.2", drops and
              set(drops) <= {0.0, 0.2} and (attn_p == [0.2] or 0.2 in drops),
              (drops, attn_p))
        check("R7: weight decay 1e-5 (and 0 for the no-decay group), lr peaks at 5e-4 "
              "after 5 warmup epochs (10 steps per epoch here)",
              max(wds) == 1e-5 and abs(max(lrs) - 5e-4) < 1e-9
              and lrs.index(max(lrs)) in (49, 50) and lrs[10] < lrs[40] < lrs[49],
              (wds, [round(x, 7) for x in lrs[::10]]))
        del model
    else:
        check("results/pattern_improve/followup/config.json is in the repository", False)

    def fake(v):
        return {"val": {"weighted_acc": v}}
    res = lambda v6, v7: {("R6", 0): fake(v6[0]), ("R6", 1): fake(v6[1]),  # noqa: E731
                          ("R7", 0): fake(v7[0]), ("R7", 1): fake(v7[1])}
    got = [FI.decision(res((0.86, 0.87), (0.87, 0.865)))[0],
           FI.decision(res((0.86, 0.87), (0.86, 0.87)))[0],
           FI.decision(res((0.86, 0.87), (0.85, 0.87)))[0],
           FI.decision({("R6", 0): fake(0.9)})[0]]
    check("decision: R7 must have the higher mean val weighted accuracy over seeds 0-1 "
          "(a tie keeps R6); a missing run decides nothing",
          got == ["more", "stop", "stop", "missing"], got)

    shutil.copy(out, f"{fu}/config.json")      # final.sh's config step then has R7 already
    real_main = os.path.join(C.EXP_DIR, "results", "pattern_improve")
    for sub in ("train", "pred"):               # the real R1-R5 results: the full table
        if os.path.isdir(os.path.join(real_main, sub)):
            shutil.copytree(os.path.join(real_main, sub), os.path.join(main, sub))
    for margin, final, want in (("-1", "R7", {("R6", s) for s in "0123"}
                                 | {("R7", s) for s in "0123"}),
                                ("1", "R6", {("R6", s) for s in "0123"}
                                 | {("R7", "0"), ("R7", "1")})):
        root = f"{tmp}/o{margin}"
        env = dict(ENV, GPUS="0 1", PI_WORKDIR=tmp, PI_ROOT=root, PI_WORKERS="0",
                   PI_MAIN=main, PI_FOLLOWUP=fu, PI_MARGIN=margin,
                   PI_PYTHON=sys.executable.replace(os.sep, "/"))
        p = subprocess.run(["bash", "scripts/pattern_improve/final.sh", "--quick"],
                           cwd=C.EXP_DIR, env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT)
        text = p.stdout.decode("utf-8", "replace")
        starts = set(re.findall(r"start (R\d) seed (\d)", text))
        dest = f"{root}/results/pattern_improve_quick"
        check(f"final.sh --quick, margin {margin}: the right runs, each once",
              p.returncode == 0 and starts == want
              and len(re.findall(r"start R\d seed \d", text)) == len(want),
              text[-2500:] if p.returncode else sorted(starts))
        if margin == "-1":
            check("R7 seeds 2-3 start only after stage G1 has ended",
                  "start R7 seed 2" in text
                  and text.index("== stage G1 finished") < text.index("start R7 seed 2"))
        md = (open(f"{dest}/FINAL_REPORT.md", encoding="utf-8").read()
              if os.path.exists(f"{dest}/FINAL_REPORT.md") else "")
        need = ["QUICK RUN", "## Ablation: one change at a time", "| **EXP1** |",
                "| **R1** |", "| **R5** |", "| **R6** |", "| **R7** |",
                f"## Final model: {final}, 4 seeds", "**Outcome:** " + final,
                "## Test weighted accuracy vs published", "| GRIT |", "| GPS (GraphGPS) |",
                "| GatedGCN |", f"**{final} (this work, 4 seeds)**",
                "## How many configurations were tried", "**8 configurations**",
                "## Configuration vs GRIT and GPS", "+0.0", "vs R4"]
        miss = [x for x in need if x not in md]
        check(f"FINAL_REPORT (margin {margin}): ablation EXP 1 -> R7, {final} with 4 "
              "seeds, published, configurations tried", not miss, miss)
        check(f"final CSV and ablation JSON (margin {margin})",
              os.path.exists(f"{dest}/final_results.csv")
              and set(C.read_json(f"{dest}/final_ablation.json")) >= {"R6", "R7"})
        check(f"nothing was pushed (margin {margin})", "pushed to" not in
              text.replace("not pushed", "") and "quick run done (not pushed)" in text)
    p = subprocess.run(["bash", "scripts/pattern_improve/final.sh", "--quick"],
                       cwd=C.EXP_DIR, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    text = p.stdout.decode("utf-8", "replace")
    check("rerunning resumes: nothing is trained again",
          p.returncode == 0 and "start R" not in text and "[skip]" in text, text[-1500:])
    sh = open(os.path.join(HERE, "final.sh"), encoding="utf-8").read()
    check("final.sh: GPUs from GPUS (default 1 3), TMPDIR external/tmp, pushes to "
          "pattern-improve, real R6 seeds 0-1 reused",
          'read -r -a GPU_LIST <<< "${GPUS:-1 3}"' in sh and 'CUDA_VISIBLE_DEVICES="$gpu"'
          in sh and 'export TMPDIR="$REPO/external/tmp"' in sh
          and "BRANCH=pattern-improve" in sh and 'PI_MARGIN:-0' in sh
          and "stage G1 R7:0 R7:1 R6:2 R6:3 R6:0 R6:1" in sh)


def test_adjblend(tmp):
    print("adjblend: R8 = R7 + blend_adj_power, R9 = R8 + path_scale k, adjblend.sh")
    from scripts.pattern_improve import adjblend as AB
    from scripts.pattern_improve import final as FI
    os.environ.setdefault("PI_DIST_WORKERS", "1")
    # the divisor itself
    pe_k = tiny_model(path_scale="k").path_embedder
    pe_s = tiny_model().path_embedder
    check("path_scale: k divides a k-edge path by k, the default by sqrt(k)",
          [pe_k._divisor(k) for k in (1, 2, 4)] == [1.0, 2.0, 4.0]
          and [pe_s._divisor(k) for k in (1, 2, 4)] == [1.0, 2 ** 0.5, 2.0]
          and pe_s.path_scale == "sqrt_k" and TL.build_parser().parse_args([]).path_scale
          == "sqrt_k")
    try:
        tiny_model(path_scale="mean")
        check("an unknown path_scale is refused", False)
    except ValueError:
        check("an unknown path_scale is refused", True)

    # tiny configs: R6 (followup.py) -> R7 (final.py) -> R8, R9 (adjblend.py)
    tiny_data(tmp)
    main, fu = os.path.join(tmp, "main"), os.path.join(tmp, "fu")
    os.makedirs(main)
    os.makedirs(fu)
    shutil.copy(make_config(tmp), os.path.join(main, "config.json"))
    rc, text = py("followup.py", "config", "--main", f"{main}/config.json",
                  "--out", f"{fu}/config.json", cwd=tmp)
    rc2, text2 = py("final.py", "config", "--main", f"{main}/config.json", "--src",
                    f"{fu}/config.json", "--out", f"{fu}/config.json", cwd=tmp)
    if rc or rc2:
        check("tiny R6/R7 config", False, (text + text2)[-1500:])
        return
    out = os.path.join(tmp, "ab", "config.json")
    rc, text = py("adjblend.py", "config", "--src", f"{fu}/config.json", "--out", out,
                  cwd=tmp)
    check("adjblend config runs", rc == 0, text[-2000:])
    if rc:
        return
    f = C.read_json(out)
    r7 = C.read_json(f"{fu}/config.json")["runs"]["R7"]
    r8, r9 = f["runs"]["R8"], f["runs"]["R9"]

    def diff(x, y):
        return sorted(k for k in set(x["args"]) | set(y["args"])
                      if x["args"].get(k) != y["args"].get(k))
    check("R8 is R7 with only blend_adj_power on (masks stay shortest_path); R9 is R8 "
          "with only path_scale k; same training options",
          diff(r7, r8) == ["blend_adj_power"] and r8["args"]["blend_adj_power"] is True
          and r8["args"]["mask_type"] == "shortest_path" and diff(r8, r9) == ["path_scale"]
          and r9["args"]["path_scale"] == "k" and r7["train"] == r8["train"] == r9["train"],
          (diff(r7, r8), diff(r8, r9)))
    p, mc = f["checks"]["params"], f["checks"]["model"]
    L, H = r8["args"]["num_layers"], r8["args"]["num_heads"]
    check("R8 = R7 + one gamma per head and layer; R9 the same size; the built models "
          "blend in every layer and divide by k (R9) or sqrt(k) (R8)",
          p["R8"] == p["R7"] + L * H and p["R9"] == p["R8"]
          and mc["R8"]["blend_layers"] == L and mc["R8"]["gamma_params"] == L * H
          and mc["R8"]["path_scale"] == "sqrt_k" and mc["R9"]["path_scale"] == "k"
          and mc["R9"]["divisor_k2"] == 2.0, (p, mc))
    rc, text = py("adjblend.py", "config", "--src", f"{fu}/config.json", "--out", out,
                  "--no_check", cwd=tmp)
    check("rerunning config changes nothing", rc == 0 and "[skip]" in text
          and C.read_json(out) == f, text[-500:])
    bad = C.read_json(f"{fu}/config.json")
    bad["runs"]["R7"]["args"]["lr"] = 0.1
    C.write_json(f"{tmp}/bad.json", bad)
    rc, text = py("adjblend.py", "config", "--src", f"{tmp}/bad.json", "--out",
                  f"{tmp}/bad_out.json", "--no_check", cwd=tmp)
    check("a source whose R7 is not R6 + GRIT's optimisation is refused",
          rc == 3 and "refusing" in text and not os.path.exists(f"{tmp}/bad_out.json"))

    # same seed: R8 starts as R7 exactly; R9's path embeddings differ only at distance 2
    def built(run):
        ns, (tr, _, _), _, m = CF.build_current(PC.resolved(run["args"]), 0, "cpu", 0)
        return m, [b for _, b in zip(range(2), tr)]
    m7, batches = built(r7)
    m8, _ = built(r8)
    m9, _ = built(r9)
    s7, s8 = m7.state_dict(), m8.state_dict()
    extra = sorted(set(s8) - set(s7))
    same_w = set(s7) <= set(s8) and all(torch.equal(s7[k], s8[k]) for k in s7)
    o7, o8 = CF._outputs(m7, batches, False), CF._outputs(m8, batches, False)
    check("R8 at initialisation: R7's weights plus zero gammas, the same outputs",
          same_w and len(extra) == L and all(k.endswith("adj_blend_gamma") and
                                             not s8[k].any() for k in extra)
          and all(torch.equal(a, b) for a, b in zip(o7, o8)), extra)
    caught = {}

    def hook(name):
        def f(mod, inp, outp):
            caught.setdefault(name, (inp[3].detach().clone(), outp.detach().clone()))
        return f
    for name, m in (("R8", m8), ("R9", m9)):
        m.path_embedder.register_forward_hook(hook(name))
        CF._outputs(m, batches[:1], False)
    (dm, p8), (_, p9) = caught["R8"], caught["R9"]
    d2 = dm[:, 2] > 0
    other = ~d2
    check("R9 vs R8 (same weights): path embeddings equal except at distance-2 pairs, "
          "which all differ",
          bool(d2.any()) and torch.allclose(p8[other], p9[other], atol=0, rtol=0)
          and bool((p8[d2] - p9[d2]).abs().amax(-1).gt(1e-6).all()),
          (int(d2.sum()), float((p8[other] - p9[other]).abs().max())))
    del m7, m8, m9

    # the real R7: R8's size
    real = os.path.join(C.EXP_DIR, "results", "pattern_improve", "followup", "config.json")
    if os.path.exists(real):
        rr = AB.build(C.read_json(real))
        _, _, _, model = CF.build_current(PC.resolved(rr["R8"]["args"]), 0, "cpu", 0)
        n, mcr = PC.n_params(model), AB.model_checks(model)
        del model
        check("real size: R8 = R7's 427,594 + 64 gammas = 427,658, under 500k; the blend "
              "in all 8 layers", n == 427658 and n <= PC.PARAM_BUDGET
              and mcr["blend_layers"] == 8 and mcr["gamma_params"] == 64, (n, mcr))
    else:
        check("results/pattern_improve/followup/config.json is in the repository", False)

    # adjblend.sh --quick, with the real R7 results as the reference
    real_fu = os.path.join(C.EXP_DIR, "results", "pattern_improve", "followup")
    for sub in ("train", "pred"):
        d = os.path.join(real_fu, sub)
        if os.path.isdir(d):
            os.makedirs(os.path.join(fu, sub), exist_ok=True)
            for x in os.listdir(d):
                if x.startswith("R7_"):
                    shutil.copy(os.path.join(d, x), os.path.join(fu, sub, x))
    root = f"{tmp}/o"
    env = dict(ENV, GPUS="0 1", PI_WORKDIR=tmp, PI_ROOT=root, PI_WORKERS="0",
               PI_FOLLOWUP=fu, PI_PYTHON=sys.executable.replace(os.sep, "/"))
    p = subprocess.run(["bash", "scripts/pattern_improve/adjblend.sh", "--quick"],
                       cwd=C.EXP_DIR, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    text = p.stdout.decode("utf-8", "replace")
    starts = set(re.findall(r"start (R\d) seed (\d)", text))
    want = {(r, s) for r in ("R8", "R9") for s in "0123"}
    check("adjblend.sh --quick: R8 and R9, seeds 0-3, each once",
          p.returncode == 0 and starts == want
          and len(re.findall(r"start R\d seed \d", text)) == len(want),
          text[-2500:] if p.returncode else sorted(starts))
    check("seeds 2-3 start only after stage H1 has ended",
          "start R8 seed 2" in text
          and text.index("== stage H1 finished") < text.index("start R8 seed 2"))
    dest = f"{root}/results/pattern_improve_quick/adjblend"
    md = (open(f"{dest}/REPORT.md", encoding="utf-8").read()
          if os.path.exists(f"{dest}/REPORT.md") else "")
    need = ["QUICK RUN", "## Results", "| **R7** |", "| **R8** |", "| **R9** |",
            "vs R7", "vs R8", "## Per seed", "R7, mean", "R8, mean", "R9, mean",
            "## Learned blend weights", "hop 1 (4 heads)", "hop 2 (3 heads)",
            "global (1 heads)", "## Size and stopping", "For scale"]
    miss = [x for x in need if x not in md]
    check("REPORT: R7 (4 real seeds), R8 and R9, steps, per seed, gammas, size", not miss,
          miss)
    res = PR.load_runs(dest)
    g = [r["structure"]["adj_blend_gamma"] for (n, _), r in res.items() if n == "R8"]
    check("R8's results record gamma per layer and head; R9's path scale is k",
          len(g) == 4 and all(len(x) == L and len(x[0]) == H for x in g)
          and all(r["config"]["args"]["path_scale"] == "k"
                  for (n, _), r in res.items() if n == "R9"), g[:1])
    check("CSV and summary written; nothing was pushed",
          os.path.exists(f"{dest}/results.csv")
          and set(C.read_json(f"{dest}/summary.json")) == {"R7", "R8", "R9"}
          and "pushed to" not in text.replace("not pushed", "")
          and "quick run done (not pushed)" in text)
    p = subprocess.run(["bash", "scripts/pattern_improve/adjblend.sh", "--quick"],
                       cwd=C.EXP_DIR, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    text = p.stdout.decode("utf-8", "replace")
    check("rerunning resumes: nothing is trained again",
          p.returncode == 0 and "start R" not in text and "[skip]" in text, text[-1500:])
    sh = open(os.path.join(HERE, "adjblend.sh"), encoding="utf-8").read()
    check("adjblend.sh: GPUs from GPUS (default 1 3), TMPDIR external/tmp, pushes to "
          "pattern-improve after each stage",
          'read -r -a GPU_LIST <<< "${GPUS:-1 3}"' in sh and 'CUDA_VISIBLE_DEVICES="$gpu"'
          in sh and 'export TMPDIR="$REPO/external/tmp"' in sh
          and "BRANCH=pattern-improve" in sh and sh.count('push "PATTERN R8') == 2)


GROUPS = {"flags": test_flags, "rw": test_rw, "model": test_model, "loss": test_loss,
          "config": test_config, "train": test_train, "pipeline": test_pipeline,
          "hygiene": test_hygiene, "followup": test_followup, "final": test_final,
          "adjblend": test_adjblend}
LANES = [["flags", "rw", "model", "loss", "hygiene", "followup", "adjblend"],
         ["config", "train", "pipeline", "final"]]


def main() -> int:
    names = sys.argv[1:]
    if not names:
        print(f"pattern_improve tests | {version_banner()}\n", flush=True)
        t0 = time.time()
        ps = [subprocess.Popen([sys.executable, os.path.abspath(__file__), *lane], env=ENV,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
              for lane in LANES]
        bad = passed = 0
        for lane, p in zip(LANES, ps):
            text = p.communicate()[0].decode("utf-8", "replace")
            passed += text.count("[PASS]")
            if p.returncode:
                bad += 1
                print("\n".join(text.splitlines()[-80:]))
            else:
                print("\n".join(l for l in text.splitlines()
                                if l.split(":")[0] in GROUPS or l.startswith("  [PASS]")))
        print(f"\n{passed} passed, {bad} lane(s) failed, {time.time() - t0:.0f} s")
        return 1 if bad else 0
    install_loader_filter()
    torch.set_num_threads(1)
    for n in names:
        tmp = scratch_dir(f"pi_{n}_").replace(os.sep, "/")
        try:
            GROUPS[n](tmp)
        except Exception as e:          # report, then go on with the next group
            import traceback
            traceback.print_exc()
            check(f"{n} ran to the end", False, f"{type(e).__name__}: {e}")
        finally:
            os.chdir(C.EXP_DIR)
            shutil.rmtree(tmp, ignore_errors=True)
    if FAILED:
        print("FAILED: " + "; ".join(FAILED))
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
