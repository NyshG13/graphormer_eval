"""Rebuild each reported model exactly as it was trained, on its own code revision.

Every adapter returns a Setup: model with the checkpoint's weights, the test loader,
the training labels (for the trivial baseline) and the dataset's own metric.
"""

from __future__ import annotations

import dataclasses
import json
import os
from typing import Callable, Optional

import numpy as np
import torch


@dataclasses.dataclass
class Setup:
    model: torch.nn.Module
    loader: object
    move: Callable                    # (cached batch) -> (graph, hop masks, node mask, paths)
    score: Callable                   # (logits, labels as numpy) -> float
    trivial: Callable                 # (test labels) -> float
    recorded: Optional[float]
    amp: bool = False
    text_parts: dict = dataclasses.field(default_factory=dict)   # name -> column slice
    note: str = ""


# The code each model is evaluated on; later entries are tried when the first one
# does not load the weights or does not give the recorded score.
DATASETS = {
    "pattern": {"title": "PATTERN", "model": "R7", "metric": "weighted accuracy",
                "higher": True, "revs": ["a04d062"], "tol": 5e-4},
    "func": {"title": "peptides-func", "model": "train_hop_v2, 1 layer, 30 hop heads",
             "metric": "macro AP", "higher": True,
             "revs": ["a04d062", "9f94fd5", "bca9cf1", "32c09a9"], "tol": 2e-3},
    "struct": {"title": "peptides-struct", "model": "Optuna #103 (PART A)", "metric": "MAE",
               "higher": False, "revs": ["6909918"], "tol": 5e-4},
    "zinc": {"title": "ZINC", "model": "train_hop_v2, adj_power + path", "metric": "MAE",
             "higher": False, "revs": ["57d0d00", "7bf259f", "f34ed95"], "tol": 5e-4},
    "cora_pub": {"title": "Cora (Planetoid)", "model": "v1, title/abstract + explanation e5",
                 "metric": "accuracy", "higher": True, "revs": ["0208592"], "tol": 1.5e-3},
    "cora_602020": {"title": "Cora (60/20/20)", "model": "v1, title/abstract e5",
                    "metric": "accuracy", "higher": True, "revs": ["0208592"], "tol": 3e-3},
}


def load_blob(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:                                    # old torch: no such option
        return torch.load(path, map_location="cpu")


def _weighted_acc(logits, y):
    pred, y = logits.argmax(-1), y.reshape(-1)
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


def _accuracy(logits, y):
    y = y.reshape(-1)
    keep = y >= 0
    return float((logits.argmax(-1)[keep] == y[keep]).mean())


def _majority(y):
    """The best a constant answer can do on these labels."""
    y = y.reshape(-1)
    return float(np.bincount(y[y >= 0].astype(int)).max() / (y >= 0).sum())


def _task_score(task):
    def f(logits, y):
        t = torch.from_numpy(logits)
        return float(task.compute_metric(task.predict(t), y))
    return f


def _train_labels(loader):
    ds = loader.dataset
    base = getattr(ds, "pyg_dataset", ds)
    return np.concatenate([np.asarray(base[i].y).reshape(1, -1) for i in range(len(base))])


def _constant_trivial(task, loader):
    """Regression: always the training median. Multi-label: the same score for all."""
    def f(y):
        if task.task_type == "regression":
            med = np.median(_train_labels(loader), axis=0)
            p = np.broadcast_to(med.astype(np.float32), y.reshape(len(y), -1).shape).copy()
            return float(task.compute_metric(p.reshape(y.shape), y))
        return float(task.compute_metric(np.full(y.shape, 0.5, dtype=np.float32), y))
    return f


def _args(blob, parser, **over):
    ns = parser.parse_args([])
    for k, v in dict(blob["args"], **over).items():
        setattr(ns, k, v)
    return ns


def _onehot(max_hops):
    """Loaders that give one-hot (B, K, N, N) masks: kept as a small index in memory."""
    def move(batch, device):
        g, dist, nm = batch[:3]
        hops = torch.arange(max_hops, device=device).view(1, -1, 1, 1)
        return (g.to(device), (dist.to(device)[:, None] == hops).float(), nm.to(device), None)
    return move


def _light(TL, max_hops):
    def move(batch, device):
        return TL._move_batch_to_device(batch, device, max_hops)[:4]
    return move


def _result_json(rel):
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    code = os.environ.get("FP_CODE", here)
    with open(os.path.join(code, rel)) as f:
        return json.load(f)


def pattern(ckpt, device, workers):
    from scripts.pattern_improve import config as PC
    from scripts.pattern_pemb import config as CF
    import train_hop_masked_light as TL
    blob = load_blob(ckpt)
    cfg = blob["config"]
    a, (_, _, te), _, model = CF.build_current(PC.resolved(cfg["args"]), cfg["seed"],
                                               device, workers)
    model.load_state_dict(blob["model"])
    rec = _result_json("results/pattern_improve/followup/train/"
                       f"{cfg['run']}_s{cfg['seed']}.json")["test"]["weighted_acc"]
    return Setup(model, te, _light(TL, a.max_hops), _weighted_acc, lambda y: 0.5, rec, a.amp)


def struct(ckpt, device, workers):
    from data import get_loaders
    from metrics import build_task
    from scripts.struct_sparse import train_struct_sparse as S
    blob = load_blob(ckpt)
    S.seed_everything(blob["seed"])
    tr, _, te, _, _, _, info = get_loaders(
        batch_size=S.CONFIG_103["batch_size"], num_workers=workers, use_dist_masks=True,
        max_hops=S.CONFIG_103["max_hops"], dist_mask_workers=workers or 1,
        dataset_name=S.DATASET, return_info=True)
    task = build_task(S.DATASET, dataset_info=info)
    model = S.build_model(S.SparseAttnConfig(), task, device)
    model.load_state_dict(blob["model"])
    rec = _result_json(f"results/struct_sparse/partA/A_s{blob['seed']}.json")["test_mae"]
    return Setup(model, te, _onehot(S.CONFIG_103["max_hops"]), _task_score(task),
                 _constant_trivial(task, tr), rec)


def zinc(ckpt, device, workers):
    import train_hop_masked_light as TL
    blob = load_blob(ckpt)
    a = _args(blob, TL.build_parser(), device=device, num_workers=workers)
    tr, _, te, _, task, model = TL.build_data_task_model(a)
    model.load_state_dict(blob["model"])
    return Setup(model, te, _light(TL, a.max_hops), _task_score(task),
                 _constant_trivial(task, tr), blob.get("best_test"), a.amp)


def func(ckpt, device, workers):
    import inspect

    import train_hop_masked_transformer_final as T
    from data import get_loaders
    from metrics import build_task
    blob = load_blob(ckpt)
    a = dict(blob["args"])
    seed = {"seed": a["seed"]} if "seed" in inspect.signature(get_loaders).parameters else {}
    tr, _, te, _, _, _, info = get_loaders(
        batch_size=a["batch_size"], num_workers=workers, use_dist_masks=True,
        max_hops=a["max_hops"], dist_mask_workers=workers or 1, dataset_name=a["dataset"],
        return_info=True, **seed)
    task = build_task(info["name"], dataset_info=info)
    M = T.HopMaskedTransformerModel
    known = inspect.signature(M.__init__).parameters
    kw = {k: v for k, v in a.items() if k in known}
    kw.update(output_dim=task.output_dim, task_level=task.level, dataset_name=info["name"],
              node_feat_dim=info.get("node_feat_dim"))
    kw["lap_pe_dim"] = a.get("lap_pe_dim", 0) if a.get("use_lap_pe") else 0
    if "edge_feat_dim" in known:
        kw["edge_feat_dim"] = info.get("edge_feat_dim")
    if float(kw.get("ffn_ratio", .5)).is_integer():
        kw["ffn_ratio"] = int(kw["ffn_ratio"])        # an int option in the older code
    if a.get("use_lap_pe"):
        raise NotImplementedError("the checkpoint uses LapPE: add a channel for it")
    model = M(**kw).to(device)
    model.load_state_dict(blob["model"])
    return Setup(model, te, _onehot(a["max_hops"]), _task_score(task),
                 _constant_trivial(task, tr), blob.get("best_test"))


def cora(ckpt, device, workers):
    import train_cora_tape as TC
    blob = load_blob(ckpt)
    hop = blob["args"].get("hop_file")
    if hop and not os.path.isabs(hop):
        hop = os.path.join(os.environ["FP_CODE"], hop)
    a = _args(blob, TC.build_parser(), device=device, num_workers=0, hop_file=hop)
    _, _, te, _, _, model = TC.build_data_task_model(a)
    model.load_state_dict(blob["model"])
    parts = {"text: title + abstract": slice(0, 1024)} if a.cora_feat.startswith("ta") else {}
    if a.cora_feat == "ta_e_e5":
        parts["text: LLM explanation"] = slice(1024, 2048)
    return Setup(model, te, _light(TC, a.max_hops), _accuracy, _majority,
                 blob.get("best_test"), a.amp, parts)


BUILD = {"pattern": pattern, "struct": struct, "zinc": zinc, "func": func,
         "cora_pub": cora, "cora_602020": cora}
