"""Data access and training loops shared by every stage of LLMNodeBed EXP1.

LLMNodeBed's own dataloader, GNNEncoder, set_seed and metric files are loaded from the pinned
checkout; only the train loop is restated here (their version lives inside a __main__ script).
test_llmnb_exp1.py checks that the loop reproduces their scripts exactly.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.llmnb_exp1.hopmasked_gnn import HopMaskedGNN
from train_cora_tape import build_optimizer_and_schedulers

CFG_PATH = os.path.join(ROOT, "configs", "llmnb_exp1", "experiment.json")
with open(CFG_PATH, encoding="utf-8") as _f:
    CFG = json.load(_f)

SETTINGS = ("semi", "sup")
PIPELINES = ("gnn_llmemb", "tape")
STREAMS = {"gnn_llmemb": ("LLM",), "tape": ("TA", "E")}
TUNINGS = ("published", "equal_budget")
LLM_NAME = "Mistral-7B"
LM_NAME = "roberta"


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_nb_module(nb_root: str, rel: str):
    """Import one LLMNodeBed file without running common/__init__ (which needs torch_sparse etc.)."""
    path = os.path.join(nb_root, rel)
    name = "llmnb_" + rel.replace("/", "_").removesuffix(".py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tape_emb_path(nb_root: str, setting: str, stream: str, seed: int, dataset: str = "cora") -> str:
    """Same path rule as LLMReasoner/TAPE/lm_trainer.py and gnn_trainer.py."""
    prefix = "_s_" if setting == "sup" else ""
    llm = LLM_NAME if stream == "E" else ""
    return os.path.join(nb_root, "results", "TAPE", f"{dataset}{prefix}{llm}", f"{LM_NAME}-seed{seed}.emb")


def accuracy(pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
    """Percent, rounded to 2 decimals like common/metrics.py."""
    correct, total = int((pred[mask] == y[mask]).sum()), int(mask.sum())
    return round(correct / total * 100.0, 2)


class Bench:
    def __init__(self, nb_root: str, device: str | None = None, dataset: str = "cora",
                 max_epochs: int | None = None):
        self.nb_root = os.path.abspath(nb_root)
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.dataset = dataset
        self.max_epochs = max_epochs
        self.loader = load_nb_module(self.nb_root, "common/dataloader.py")
        self.GNNEncoder = load_nb_module(self.nb_root, "common/gnn.py").GNNEncoder
        self.metric = load_nb_module(self.nb_root, "common/metrics.py").compute_acc_and_f1
        self.set_seed = load_nb_module(self.nb_root, "common/utils.py").set_seed
        self._data: dict = {}
        self._feat: dict = {}

    def data(self, setting: str, seed: int):
        """Graph and masks via their loader, after their set_seed(seed)."""
        key = (setting, seed if setting == "sup" else 0)
        if key not in self._data:
            self.set_seed(seed)
            g = self.loader.load_graph_dataset(
                self.dataset, self.device, re_split=setting == "sup", path_prefix=self.nb_root)
            masks = [g[m].bool() for m in ("train_mask", "val_mask", "test_mask")]
            if (masks[0] & masks[1]).any() or (masks[0] & masks[2]).any() or (masks[1] & masks[2]).any():
                raise RuntimeError(f"Overlapping split masks for {key}")
            digest = hashlib.sha256()
            for m in masks:
                digest.update(np.packbits(m.cpu().numpy()).tobytes())
            self._data[key] = SimpleNamespace(
                edge_index=g.edge_index, y=g.y.view(-1).long(), masks=masks,
                num_nodes=int(g.num_nodes), num_classes=len(g.label_name),
                split_hash=digest.hexdigest()[:16])
        return self._data[key]

    def features(self, setting: str, stream: str, seed: int, num_nodes: int) -> torch.Tensor:
        if stream == "LLM":
            path = os.path.join(self.nb_root, "datasets", LLM_NAME, f"{self.dataset}.pt")
        else:
            path = tape_emb_path(self.nb_root, setting, stream, seed, self.dataset)
        if path not in self._feat:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing {stream} features: {path}")
            if stream == "LLM":
                x = torch.load(path, map_location="cpu", weights_only=True).float()
            else:
                if not os.path.exists(path + ".meta.json"):
                    raise FileNotFoundError(f"{path} has no .meta.json: LM fine-tuning did not finish")
                raw = np.fromfile(path, dtype=np.float16)
                x = torch.from_numpy(raw.reshape(num_nodes, -1).astype(np.float32))
            if x.size(0) != num_nodes or not torch.isfinite(x).all() or float(x.abs().sum()) == 0.0:
                raise RuntimeError(f"Bad feature tensor {tuple(x.shape)} in {path}")
            self._feat[path] = x.to(self.device)
        return self._feat[path]

    def _budget(self, pipeline: str) -> tuple[int, int]:
        p = CFG["protocol"][pipeline]
        return (min(p["epochs"], self.max_epochs) if self.max_epochs else p["epochs"]), p["patience"]

    def train_one(self, model_name: str, x: torch.Tensor, d, hp: dict, seed: int,
                  epochs: int, patience: int) -> dict:
        """Train on one feature set; keep the logits of the best-validation epoch.

        Reads only the train and validation masks.
        """
        tr, va = d.masks[0], d.masks[1]
        self.set_seed(seed)
        is_hop = model_name == "HopMasked"
        if is_hop:
            model = HopMaskedGNN(x.size(1), d.num_classes, hp).to(self.device)
            opt, sched, _ = build_optimizer_and_schedulers(model.net, SimpleNamespace(
                dataset="cora", lr=float(hp["lr"]), lr_min=1e-4, weight_decay=float(hp["weight_decay"]),
                in_weight_decay=float(hp["in_weight_decay"]), warmup_ratio=0.01, lr_scheduler="cosine",
                cosine_epochs=None, max_epochs=epochs, reduce_lr_patience=30), 1, True)
        else:
            model = self.GNNEncoder(
                input_dim=x.size(1), hidden_dim=hp["hidden_dim"], output_dim=d.num_classes,
                n_layers=hp["n_layers"], gnn_type=model_name, dropout=hp["dropout"],
                batch_norm=hp["batch_norm"], residual_conn=hp["residual_conn"]).to(self.device)
            opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
            sched = None

        best_val, best_epoch, best_logits, counter, epoch = 0.0, 0, None, 0, 0
        t0 = time.time()
        for epoch in range(1, epochs + 1):
            model.train()
            opt.zero_grad()
            if is_hop:
                loss = self._hopmasked_loss(model, x, d, tr, hp)
            else:
                loss = F.cross_entropy(model(x, d.edge_index)[tr], d.y[tr])
            loss.backward()
            if is_hop:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            if sched is not None:
                sched.step()

            model.eval()
            with torch.no_grad():
                logits = model(x, d.edge_index)
            val = accuracy(logits.argmax(dim=1), d.y, va)
            if val > best_val:
                best_val, best_epoch, best_logits, counter = val, epoch, logits.clone(), 0
            else:
                counter += 1
            if counter >= patience:
                break
        if best_logits is None:
            raise RuntimeError("Validation accuracy never rose above 0")
        return {"val_acc": best_val, "best_epoch": best_epoch, "epochs_run": epoch,
                "logits": best_logits, "train_time": time.time() - t0,
                "n_params": sum(p.numel() for p in model.parameters() if p.requires_grad)}

    @staticmethod
    def _hopmasked_loss(model, x, d, tr, hp) -> torch.Tensor:
        """Cross-entropy plus GRAND-style consistency, as in cora-llm-v2."""
        w, temp = float(hp["consistency_weight"]), float(hp["consistency_temp"])
        z1 = model(x, d.edge_index)
        if w <= 0:
            return F.cross_entropy(z1[tr], d.y[tr])
        z2 = model(x, d.edge_index)
        ce = 0.5 * (F.cross_entropy(z1[tr], d.y[tr]) + F.cross_entropy(z2[tr], d.y[tr]))
        p = 0.5 * (F.softmax(z1, dim=-1).detach() + F.softmax(z2, dim=-1).detach())
        p = p.pow(1.0 / max(temp, 1e-3))
        p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        kl = 0.5 * (F.kl_div(F.log_softmax(z1, dim=-1), p, reduction="batchmean")
                    + F.kl_div(F.log_softmax(z2, dim=-1), p, reduction="batchmean"))
        return ce + w * kl

    def run(self, setting: str, pipeline: str, model_name: str, hp: dict, seed: int,
            evaluate_test: bool) -> dict:
        """One seed of a pipeline. hp is one config, or {"per_stream": {stream: config}}.

        With evaluate_test=False nothing derived from the test mask is computed or returned.
        """
        d = self.data(setting, seed)
        epochs, patience = self._budget(pipeline)
        parts = {}
        for stream in STREAMS[pipeline]:
            x = self.features(setting, stream, seed, d.num_nodes)
            shp = hp["per_stream"][stream] if "per_stream" in hp else hp
            parts[stream] = self.train_one(model_name, x, d, shp, seed, epochs, patience)
        # TAPE averages the raw best-epoch logits (gnn_trainer.EnsembleTrainer.train).
        logits = sum(p["logits"] for p in parts.values()) / len(parts)
        pred = logits.argmax(dim=1)
        out = {
            "setting": setting, "pipeline": pipeline, "model": model_name, "seed": int(seed),
            "val_acc": accuracy(pred, d.y, d.masks[1]),
            "best_epoch": {s: p["best_epoch"] for s, p in parts.items()},
            "epochs_run": {s: p["epochs_run"] for s, p in parts.items()},
            "max_epochs": epochs,
            "stream_val_acc": {s: p["val_acc"] for s, p in parts.items()},
            "n_params": sum(p["n_params"] for p in parts.values()),
            "train_time": round(sum(p["train_time"] for p in parts.values()), 3),
            "split_hash": d.split_hash, "config": hp,
        }
        if evaluate_test:
            va, te = d.masks[1], d.masks[2]
            out["test_acc"], out["test_macro_f1"], _ = self.metric(
                pred[te].cpu().numpy(), d.y[te].cpu().numpy())
            out["stream_test_acc"] = {
                s: accuracy(p["logits"].argmax(dim=1), d.y, te) for s, p in parts.items()}
            probs = F.softmax(logits, dim=-1)
            out["_arrays"] = {
                "val_idx": va.nonzero().view(-1), "test_idx": te.nonzero().view(-1),
                "val_softmax": probs[va], "test_softmax": probs[te],
                "val_y": d.y[va], "test_y": d.y[te]}
        return out


def save_run(path: str, out: dict) -> None:
    """Result JSON plus <same name>.npz holding the val/test softmax (float16)."""
    out = dict(out)
    arrays = {k: v.cpu().numpy() for k, v in out.pop("_arrays").items()}
    arrays = {k: v.astype(np.float16 if "softmax" in k else np.int16) for k, v in arrays.items()}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    npz = path.removesuffix(".json") + ".npz"
    np.savez_compressed(npz, **arrays)
    out["softmax_file"] = os.path.basename(npz)
    write_json(path, out)
