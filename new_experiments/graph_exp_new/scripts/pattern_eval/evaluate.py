"""True PATTERN numbers of the best runs, from their own checkpoints. No training.

For EXP 3 (MERW node features, job 1442282) and EXP 4 (MERW edge features, job
1591899) this finds the log, the checkpoint that log saved, and the code, then
evaluates train/val/test with plain accuracy and the benchmarking-gnns SBM metric
(mean of per-class accuracy). It also measures the PATTERN dataset: class balance
and the largest shortest-path distance in each graph.

    python scripts/pattern_eval/evaluate.py --out results/pattern_eval

Where the files are, if the automatic search does not find them:
    EXP3_LOG, EXP3_CKPT, EXP4_LOG, EXP4_CKPT
"""

from __future__ import annotations

import argparse
import ast
import collections
import csv
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from scripts.pattern_gate import common as C  # noqa: E402  (sys.path, TMPDIR)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import train_hop_masked_light as TL  # noqa: E402
from scripts.pattern_gate_merw import exp3 as X, train as T  # noqa: E402
from torch_compat import version_banner  # noqa: E402

RUNS = [
    {"name": "EXP 3", "env": "EXP3", "job": "1442282", "feature": "node",
     "log": "log_pattern_merw_node.log"},
    {"name": "EXP 4", "env": "EXP4", "job": "1591899", "feature": "edge",
     "log": "log_pattern_merw_edge.log"},
]
PATTERN = 1                       # label of pattern nodes (the minority class)
SPLITS = ("train", "val", "test")
CODE_FILES = ("train_hop_masked_light.py", "model_hop_masked_light.py", "data.py",
              "metrics.py")
MATCH_EXACT, MATCH_CLOSE = 6e-5, 2e-3     # evaluated vs logged accuracy

# Published PATTERN test results, as printed in the papers (percent, mean ± s.d.).
PUBLISHED = [
    ("GRIT", 87.196, 0.076, "Ma et al., ICML 2023, Table 1 (arXiv 2305.17589)"),
    ("GPS (GraphGPS)", 86.685, 0.059,
     "Rampášek et al., NeurIPS 2022, Table 3 (arXiv 2205.12454)"),
    ("GatedGCN", 85.568, 0.088, "Dwivedi et al., Benchmarking GNNs; same value in both "
                                "tables above"),
    ("GAT", 78.271, 0.186, "same"),
    ("GCN", 71.892, 0.334, "same"),
]


class RunMissing(RuntimeError):
    pass


# --------------------------------------------------------------------- metrics
def sbm_metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    """Plain accuracy and the benchmarking-gnns SBM metric over a whole split.

    accuracy_SBM = mean over classes of (correct in class / size of class); this
    is GraphGPS's version (whole split). benchmarking-gnns averages it per batch.
    """
    pred, y = np.asarray(pred).reshape(-1), np.asarray(y).reshape(-1)
    per = {c: float((pred[y == c] == c).mean()) for c in (0, 1) if (y == c).any()}
    return {"nodes": int(y.size), "acc": float((pred == y).mean()),
            "weighted_acc": float(np.mean(list(per.values()))),
            "acc_non_pattern": per.get(0), "acc_pattern": per.get(PATTERN),
            "pred_pattern_share": float((pred == PATTERN).mean()),
            "true_pattern_share": float((y == PATTERN).mean())}


# ------------------------------------------------------------------ the files
def strip(args: dict) -> dict:
    return {k: v for k, v in args.items() if k not in X.RUNTIME}


def log_facts(path: str) -> dict:
    """What a training log says beyond its argument line."""
    out = {"class_weight": None, "pos_weight": None, "metric": None,
           "random_global": None}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s.startswith("class_weight:"):
                out["class_weight"] = s.split(":", 1)[1].strip()
            elif s.startswith("pos_weight:"):
                out["pos_weight"] = s.split(":", 1)[1].strip()
            elif out["metric"] is None and re.match(r"\[\S+\] task=", s):
                m = re.search(r"metric=(\S+)", s)
                out["metric"] = m and m.group(1)
            elif s.startswith("Random global head augmentation"):
                out["random_global"] = s.split(":", 1)[1].strip()
    return out


def spec_matches(spec: dict, a: dict) -> bool:
    """Is a log's argument dict the kind of run ``spec`` asks for?
    kind "merw" (default): MERW with spec["feature"]; kind "pemb": path embeddings
    and no MERW."""
    if spec.get("kind") == "pemb":
        return bool(a.get("use_path_embeddings")) and not a.get("use_merw")
    return bool(a.get("use_merw")) and a.get("merw_feature_type") == spec["feature"]


def spec_text(spec: dict) -> str:
    return ("use_path_embeddings and no use_merw" if spec.get("kind") == "pemb"
            else f"merw_feature_type={spec['feature']}")


def pick_log(spec: dict, roots) -> str:
    env = os.environ.get(f"{spec['env']}_LOG")
    paths = [os.path.abspath(os.path.expanduser(env))] if env else X._search(
        spec["log"], roots)
    if env and not os.path.exists(paths[0]):
        raise RunMissing(f"{spec['env']}_LOG does not exist: {paths[0]}")
    good, seen = [], set()
    for p in paths:
        try:
            x = X.parse_log(p)
        except (ValueError, SyntaxError, AttributeError, OSError):
            continue
        a = x["args"]
        if (x["best"] is None or str(a.get("dataset", "")).upper() != "PATTERN"
                or not spec_matches(spec, a)):
            continue
        key = (repr(sorted(strip(a).items())), x["best"])
        if key not in seen:
            seen.add(key)
            good.append(p)
    if not good:
        raise RunMissing(f"{spec['name']}: no finished PATTERN log called {spec['log']} "
                         f"with {spec_text(spec)} under "
                         f"{', '.join(roots)}. Set {spec['env']}_LOG=/path/to/it")
    if len(good) > 1:
        raise RunMissing(f"{spec['name']}: {len(good)} different logs called "
                         f"{spec['log']}: {good}. Set {spec['env']}_LOG to the right one")
    return good[0]


def ckpt_match(path: str, log: dict):
    """(matches, reason, blob) for a checkpoint and a parsed log."""
    try:
        blob = X._torch_load(path, "cpu")
    except Exception as e:                      # truncated or foreign file
        return False, f"unreadable ({type(e).__name__})", None
    if not isinstance(blob, dict) or "model" not in blob:
        return False, "no model state in it", None
    best = (blob.get("best_epoch"), blob.get("best_val"), blob.get("best_test"))
    want = log["best"]
    a, b = strip(blob.get("args") or {}), strip(log["args"])
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    if diff:
        return False, f"other arguments ({', '.join(diff[:6])})", blob
    if (best[0] != want[0] or best[1] is None or best[2] is None
            or abs(best[1] - want[1]) > MATCH_EXACT or abs(best[2] - want[2]) > MATCH_EXACT):
        return False, f"best epoch/val/test {best} instead of {want}", blob
    return True, "arguments and best epoch, val and test all match the log", blob


def pick_ckpt(spec: dict, log_path: str, log: dict, roots):
    env = os.environ.get(f"{spec['env']}_CKPT")
    if env:
        path = os.path.abspath(os.path.expanduser(env))
        if not os.path.exists(path):
            raise RunMissing(f"{spec['env']}_CKPT does not exist: {path}")
        ok, why, blob = ckpt_match(path, log)
        if not ok:
            raise RunMissing(f"{spec['env']}_CKPT is not this run's checkpoint: {why}")
        return path, why, blob, []
    # Search near the log first, so a copy elsewhere never wins over the original.
    near = os.path.dirname(log_path)
    paths = X._search("best_PATTERN.pt", [near] + [r for r in roots if r != near])
    rejected = []
    for p in paths:
        ok, why, blob = ckpt_match(p, log)
        if ok:
            return p, why, blob, rejected
        rejected.append(f"{p}: {why}")
    raise RunMissing(f"{spec['name']}: no best_PATTERN.pt matches {log_path} (best "
                     f"{log['best']}). Checked:\n  " + "\n  ".join(rejected or ["none"]))


# ------------------------------------------------------------------ provenance
def _git(*a, cwd=None, data=None):
    try:
        p = subprocess.run(["git", *a], cwd=cwd or C.EXP_DIR, input=data,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return p.stdout.decode("utf-8", "replace").strip() if p.returncode == 0 else None


def provenance(run_dir: str, log_path: str) -> dict:
    """The code next to the log: its commit, and whether this repository knows it."""
    top = _git("rev-parse", "--show-toplevel", cwd=run_dir)
    out = {"run_dir": run_dir, "git_toplevel": top,
           "head": top and _git("log", "-1", "--format=%h %ci %s", cwd=run_dir),
           "branch": top and _git("rev-parse", "--abbrev-ref", "HEAD", cwd=run_dir),
           "files": {}}
    t_log = os.path.getmtime(log_path)
    for f in CODE_FILES:
        p = os.path.join(run_dir, f)
        if not os.path.exists(p):
            out["files"][f] = None
            continue
        with open(p, "rb") as fh:            # the blob git stores (LF line ends)
            sha = _git("hash-object", "--no-filters", "--stdin",
                       data=fh.read().replace(b"\r\n", b"\n"))
        found = sha and _git("log", "--all", "-m", "--format=%h %cs",
                                f"--find-object={sha}")      # -m: merges too
        out["files"][f] = {
            "blob": sha,
            "in_this_repo": found.splitlines()[-1] if found else None,
            "uncommitted_changes": bool(top and _git("status", "--porcelain", "--", f,
                                                     cwd=run_dir)),
            "changed_after_log": os.path.getmtime(p) > t_log + 1}
    return out


def k_default(run_dir: str, revision: str):
    """The --max_hops default of the training script the run used, if readable."""
    p = os.path.join(run_dir, "train_hop_masked_light.py")
    src = (open(p, encoding="utf-8", errors="replace").read() if os.path.exists(p)
           else _git("show", f"{revision}:./train_hop_masked_light.py")
           if revision != "current" else open(os.path.join(
               C.EXP_DIR, "train_hop_masked_light.py"), encoding="utf-8").read())
    m = src and re.search(r'"--max_hops",\s*type=int,\s*default=(\d+)', src)
    return int(m.group(1)) if m else None


SCRIPT_EXT = (".sh", ".sbatch", ".slurm", ".job", ".bash")


def commands(spec: dict, roots) -> list:
    """Lines in job scripts, Slurm outputs and shell history that launched this run."""
    hist = [os.path.expanduser(h) for h in ("~/.bash_history", "~/.zsh_history")]
    files = [h for h in hist if os.path.exists(h)]
    for root in roots:
        base = root.rstrip(os.sep).count(os.sep)
        for d, dirs, names in os.walk(root):
            for n in names:
                if n.endswith(SCRIPT_EXT) or spec["job"] in n:
                    files.append(os.path.join(d, n))
            dirs[:] = [] if d.count(os.sep) - base >= 6 else sorted(
                x for x in dirs if x not in X.SKIP and not x.startswith("."))
    out, seen = [], set()
    pat = re.compile(rf"{re.escape(spec['log'])}|{spec['job']}|"
                     rf"train_hop_masked_light.*merw_feature_type[ =]{spec['feature']}")
    for f in dict.fromkeys(files):
        try:
            if os.path.getsize(f) > 5_000_000:
                continue
            with open(f, encoding="utf-8", errors="replace") as fh:
                lines = [l.strip() for l in fh if pat.search(l) and "PATTERN" in l.upper()
                         or spec["log"] in l]
        except OSError:
            continue
        for l in lines:
            if (f, l) not in seen and len(out) < 20:
                seen.add((f, l))
                out.append({"file": f, "line": l[:400]})
    return out


# ------------------------------------------------------------------ evaluation
def load_path(path: str, tag: str):
    import importlib.util
    name = f"pattern_eval_model_{tag}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Revisions before 9a663b3 (no MERW yet) whose model or training script changed;
# newest first. A run from then is matched by its training script's options.
OLD_REVISIONS = ("b3e26d0", "2b03f36", "47c00b4", "7431735", "18959ba", "56e95ae",
                 "6ed649d")


def revisions_by_args(args: dict) -> list:
    """Old revisions whose training script has exactly the options in ``args``
    (the log prints vars(args), so its keys are the parser's options), one per
    distinct model file, newest first."""
    out, seen = [], set()
    for rev in OLD_REVISIONS:
        src = _git("show", f"{rev}:./train_hop_masked_light.py")
        if not src:
            continue
        names = set(re.findall(r'add_argument\(\s*"--([A-Za-z0-9_]+)"', src))
        model = _git("rev-parse", f"{rev}:./model_hop_masked_light.py")
        if names == set(args) and model and model not in seen:
            seen.add(model)
            out.append(rev)
    return out


def model_kwargs_for(rev: str, dataset: str) -> dict:
    """Model arguments the training script took from data.py's dataset table, as
    revision ``rev``'s table had them (only for OLD_REVISIONS). Before 9a663b3
    PATTERN had no edge_feat_dim, so the edge encoder was built hidden_dim wide."""
    if rev not in OLD_REVISIONS:
        return {}
    src = _git("show", f"{rev}:./data.py")
    tree = ast.parse(src) if src else None
    for node in (tree.body if tree else []):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and getattr(node.targets[0], "id", None) == "GRAPH_DATASETS"):
            table = ast.literal_eval(node.value)
            info = table.get(dataset) or table.get(str(dataset).upper()) or {}
            return {"edge_feat_dim": info.get("edge_feat_dim")}
    raise RunMissing(f"cannot read GRAPH_DATASETS from {rev}:data.py")


def model_candidates(run_dir: str, args: dict, tag: str):
    """[(label, revision, loader)] in order of preference.

    First the revision the checkpoint's argument list identifies: that is the code
    the run was trained with. The run folder's file comes after it, because it can
    have been updated after training (git pull), and a later file can load the same
    weights strictly yet compute something else (e.g. 418556e stopped turning
    self-only heads, hop set [0], into global heads). Every candidate is then
    checked against the logged accuracy, so the order only decides ties."""
    known = set(vars(TL.build_parser().parse_args([])))
    rev = X.REVISIONS.get(frozenset(known - set(args)))
    out = []
    if rev is None:                     # older than every entry of X.REVISIONS
        for r in revisions_by_args(args):
            out.append((f"revision {r} (its training script has exactly the "
                        f"checkpoint's options)", r, lambda r=r: X.model_module(r)))
    if rev:
        out.append((f"revision {rev} (identified by the checkpoint's argument list)"
                    if rev != "current" else
                    "this branch's model_hop_masked_light.py (identified by the "
                    "checkpoint's argument list)", rev,
                    lambda: X.model_module(rev)))
    p = os.path.join(run_dir, "model_hop_masked_light.py")
    if os.path.exists(p):
        out.append(("the run folder's model_hop_masked_light.py", "run folder",
                    lambda: load_path(p, tag)))
    if rev != "current":
        out.append(("this branch's model_hop_masked_light.py", "current",
                    lambda: X.model_module("current")))
    return out


def ordered(loader):
    """The same loader without shuffling (train is shuffled)."""
    return DataLoader(loader.dataset, batch_size=loader.batch_size, shuffle=False,
                      num_workers=loader.num_workers, collate_fn=loader.collate_fn)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, ys = [], []
    for batch in loader:
        b, logits, _ = T.forward(model, batch, device, False)
        preds.append(logits.argmax(-1).cpu().numpy())
        ys.append(b.y.view(-1).cpu().numpy())
    return np.concatenate(preds), np.concatenate(ys)


def hop_sets(model) -> list:
    """Per layer, per head: the hops it attends to (None = global; 0 = itself)."""
    out = []
    for hs in model.per_layer_hop_sets:
        row = []
        for h in hs:
            row.append(None if h is None else sorted(int(x) for x in h))
        out.append(row)
    return out


def source_of(mod) -> str:
    try:
        with open(mod.__file__, "rb") as f:
            return f.read().replace(b"\r\n", b"\n").decode("utf-8", "replace")
    except (OSError, AttributeError, TypeError):
        return ""


def choose_model(candidates, exp: dict, blob: dict, logged_val: float, device: str,
                 num_workers: int, name: str):
    """Build every candidate that loads the checkpoint strictly and keep the first
    whose val accuracy reproduces the log (else the closest one).
    Returns (chosen, tried): chosen = (label, rev, args, loaders, task, model, val
    metrics); tried = one line per other candidate."""
    tried, best, seen = [], None, set()
    for label, rev, load in candidates:
        try:
            mod = load()
            src = source_of(mod)
            if src and src in seen:
                continue                      # the same file as an earlier candidate
            seen.add(src)
            kw = model_kwargs_for(rev, exp["args"].get("dataset"))
            a, loaders, task, model, _ = X.build(dict(exp, revision=rev, model_kwargs=kw),
                                                 exp["seed"], device, num_workers, mod=mod)
            model.load_state_dict(blob["model"], strict=True)
        except Exception as e:  # a candidate that does not fit is reported, not fatal
            tried.append(f"{label}: does not load the checkpoint "
                         f"({type(e).__name__}: {str(e).splitlines()[0][:200]})")
            continue
        model.to(device)
        val = sbm_metrics(*predict(model, loaders[1], device))
        d = val["acc"] - logged_val
        print(f"  {name} model code: {label}: val acc {val['acc']:.4f} "
              f"(log {logged_val:.4f})", flush=True)
        cand = (label, rev, a, loaders, task, model, val)
        if best is None or abs(d) < abs(best[-1]["acc"] - logged_val):
            if best is not None:
                tried.append(_tried_line(best, logged_val))
            best = cand
        else:
            tried.append(_tried_line(cand, logged_val))
        if abs(d) <= MATCH_CLOSE:
            break
    return best, tried


def _tried_line(c, logged_val) -> str:
    return (f"{c[0]}: loads the checkpoint, but val accuracy {c[-1]['acc']:.4f} vs "
            f"{logged_val:.4f} in the log")


def evaluate_run(spec: dict, roots, device: str, num_workers: int) -> dict:
    t0 = time.time()
    log_path = pick_log(spec, roots)
    log = X.parse_log(log_path)
    ckpt, why, blob, rejected = pick_ckpt(spec, log_path, log, roots)
    run_dir = os.path.dirname(log_path)
    args = strip(log["args"])
    exp = {"args": args, "seed": log["args"].get("seed", 0), "revision": "current",
           "n_params": log["n_params"]}
    built, tried = choose_model(
        model_candidates(run_dir, log["args"], spec["env"].lower()), exp, blob,
        log["best"][1], device, num_workers, spec["name"])
    if built is None:
        raise RunMissing(f"{spec['name']}: no model code loads {ckpt} strictly:\n  "
                         + "\n  ".join(tried))
    label, rev, a, (tr, va, te), task, model, val = built
    res = {}
    for split, loader in zip(SPLITS, (ordered(tr), None, te)):
        res[split] = val if split == "val" else sbm_metrics(*predict(model, loader, device))
        print(f"  {spec['name']} {split:5s} acc {res[split]['acc']:.4f} weighted "
              f"{res[split]['weighted_acc']:.4f}", flush=True)
    facts = log_facts(log_path)
    d_test, d_val = res["test"]["acc"] - log["best"][2], res["val"]["acc"] - log["best"][1]
    worst = max(abs(d_test), abs(d_val))
    return {
        "name": spec["name"], "job": spec["job"], "feature": spec["feature"],
        "log": log_path, "checkpoint": ckpt, "checkpoint_check": why,
        "checkpoints_rejected": rejected, "best_logged": list(log["best"]),
        "n_params": log["n_params"], "epochs_logged": log["epochs"],
        "args": args, "log_facts": facts, "model_code": label, "model_revision": rev,
        "model_kwargs": model_kwargs_for(rev, args.get("dataset")),
        "model_code_tried": tried, "provenance": provenance(run_dir, log_path),
        "max_hops_default": k_default(run_dir, rev if rev not in ("run folder",) else
                                      "current"),
        "commands": commands(spec, roots), "hop_sets": hop_sets(model),
        "eval": res, "delta_test": d_test, "delta_val": d_val,
        "reproduces": ("exactly" if worst <= MATCH_EXACT else "closely"
                       if worst <= MATCH_CLOSE else "no"),
        "seconds": time.time() - t0}


# ------------------------------------------------------------------ the dataset
def dataset_stats(root: str) -> dict:
    """Class balance and the largest shortest-path distance of every graph."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path
    from torch_geometric.datasets import GNNBenchmarkDataset

    out = {}
    for split in SPLITS:
        ds = GNNBenchmarkDataset(root=root, name="PATTERN", split=split)
        maxd, pat, nodes, per_graph, disconnected = [], 0, 0, [], 0
        xs, es = set(), set()
        for i, g in enumerate(ds):
            if i < 500:                   # what the inputs carry
                xs.update(map(tuple, g.x.view(g.num_nodes, -1).tolist()))
                if getattr(g, "edge_attr", None) is not None:
                    es.update(map(tuple, g.edge_attr.view(g.edge_attr.shape[0], -1)
                                  .tolist()))
            n = int(g.num_nodes)
            ei = g.edge_index.numpy()
            A = csr_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n))
            D = shortest_path(A, directed=False, unweighted=True)
            fin = np.isfinite(D)
            disconnected += int(not fin.all())
            maxd.append(int(D[fin].max()))
            y = g.y.view(-1).numpy()
            pat += int((y == PATTERN).sum())
            nodes += n
            per_graph.append(float((y == PATTERN).mean()))
        out[split] = {"graphs": len(ds), "nodes": nodes, "pattern_share": pat / nodes,
                      "pattern_share_per_graph_mean": float(np.mean(per_graph)),
                      "nodes_per_graph_mean": nodes / len(ds),
                      "max_distance": dict(sorted(collections.Counter(maxd).items())),
                      "disconnected_graphs": disconnected,
                      "node_feature_dim": int(ds[0].x.view(ds[0].num_nodes, -1).shape[1]),
                      "distinct_node_features": len(xs),
                      "edge_attr": (None if getattr(ds[0], "edge_attr", None) is None
                                    else int(ds[0].edge_attr.view(
                                        ds[0].edge_attr.shape[0], -1).shape[1])),
                      "distinct_edge_attr": len(es)}
    return out


# ------------------------------------------------------------------ the report
def f4(x):
    return "n/a" if x is None else f"{x:.4f}"


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def table(head, rows) -> str:
    return "\n".join(["| " + " | ".join(head) + " |",
                      "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def loss_text(r) -> str:
    a, f = r["args"], r["log_facts"]
    if a.get("use_pos_weight"):
        w = f["class_weight"] or f["pos_weight"]
        return f"class-weighted CE (weights {w})" if w else "class-weighted CE"
    return "plain CE"


def selection_text(r) -> str:
    m = r["log_facts"]["metric"] or "accuracy"
    return "plain accuracy" if m == "accuracy" else m


def k_text(r) -> str:
    k, dflt = r["args"]["max_hops"], r["max_hops_default"]
    cmd = [c["line"] for c in r["commands"] if "train_hop_masked_light" in c["line"]]
    if any("--max_hops" in c for c in cmd):
        return f"{k}, set explicitly in the command"
    if cmd:
        return f"{k}, not in the command, so the default ({dflt})"
    if dflt is not None and k != dflt:
        return f"{k}, set explicitly (the default is {dflt})"
    return f"{k}, equal to the default; the command was not found, so not known"


def heads_text(r, maxd: int) -> str:
    """How many heads per layer can see a real neighbour at all."""
    rows = []
    for l, hs in enumerate(r["hop_sets"]):
        dead = [h for h, s in enumerate(hs) if s is not None
                and (not [x for x in s if x] or min(x for x in s if x) > maxd)]
        rows.append(len(dead))
    H = len(r["hop_sets"][0])
    if len(set(rows)) == 1:
        return f"{rows[0]} of {H} heads in every layer"
    return ", ".join(f"layer {l}: {n} of {H}" for l, n in enumerate(rows))


def build_report(runs: list, stats: dict, env: str) -> str:
    test_p = stats["test"]["pattern_share"]
    maxd = max(max(int(k) for k in s["max_distance"]) for s in stats.values())
    md = ["# PATTERN: the true numbers of the best runs", "",
          "Evaluation only: every number below comes from each run's own checkpoint, "
          "evaluated again on train, val and test. Nothing was trained.", "",
          "**Weighted accuracy** is the benchmarking-gnns SBM metric: the accuracy on "
          "pattern nodes and the accuracy on non-pattern nodes, averaged with equal "
          "weight. Published PATTERN results use it. **Plain accuracy** is the share of "
          "all nodes that are right; it is what the logs report.", "",
          "## Results", ""]
    rows = []
    for r in runs:
        e = r["eval"]
        rows.append([r["name"], r["args"]["max_hops"], loss_text(r), selection_text(r),
                     f"{f4(e['val']['acc'])} / {f4(e['test']['acc'])}",
                     f"**{f4(e['val']['weighted_acc'])} / {f4(e['test']['weighted_acc'])}**",
                     f"{f4(e['test']['acc_pattern'])} / {f4(e['test']['acc_non_pattern'])}"])
    md += [table(["run", "K", "loss", "selection metric", "plain acc (val / test)",
                  "weighted acc (val / test)",
                  "per-class acc, test (pattern / non-pattern)"], rows), ""]
    rows = []
    for r in runs:
        for s in SPLITS:
            e = r["eval"][s]
            rows.append([r["name"], s, f"{e['nodes']:,}", f4(e["acc"]),
                         f4(e["weighted_acc"]), f4(e["acc_pattern"]),
                         f4(e["acc_non_pattern"]), pct(e["pred_pattern_share"]),
                         pct(e["true_pattern_share"])])
    md += ["### All splits", "",
           table(["run", "split", "nodes", "plain acc", "weighted acc", "pattern acc",
                  "non-pattern acc", "predicted pattern", "true pattern"], rows), ""]
    rows = [[r["name"], f4(r["best_logged"][1]), f4(r["eval"]["val"]["acc"]),
             f4(r["best_logged"][2]), f4(r["eval"]["test"]["acc"]),
             f"{r['delta_test']:+.4f}", r["reproduces"]] for r in runs]
    md += ["### Does the checkpoint reproduce the log?", "",
           table(["run", "logged val", "evaluated val", "logged test", "evaluated test",
                  "difference (test)", "reproduces"], rows), "",
           f"\"exactly\" means within {MATCH_EXACT:g} (the logs print 4 decimals); "
           f"\"closely\" within {MATCH_CLOSE:g}. MERW walks are sampled once per graph and "
           f"cached, so a cache sampled again gives slightly different inputs. Each "
           f"checkpoint is run with every version of the model code that loads it, and "
           f"the version whose val accuracy matches the log is kept (see *Where each "
           f"number comes from*).", ""]

    md += ["## Why plain and weighted accuracy differ", "",
           f"{pct(test_p)} of the test nodes are pattern nodes. Plain accuracy weighs each "
           f"class by its size, so it is {pct(1 - test_p)} the non-pattern accuracy and "
           f"{pct(test_p)} the pattern accuracy. Weighted accuracy gives each class half.",
           "",
           f"A model that answers \"non-pattern\" for every node scores "
           f"{1 - test_p:.4f} plain and 0.5000 weighted. So plain accuracy starts at "
           f"{1 - test_p:.2f}, and a model can score high on it while missing many pattern "
           f"nodes.", ""]
    for r in runs:
        e = r["eval"]["test"]
        md.append(f"- **{r['name']}** gets {pct(e['acc_non_pattern'])} of the non-pattern "
                  f"nodes and {pct(e['acc_pattern'])} of the pattern nodes right. It "
                  f"predicts {pct(e['pred_pattern_share'])} of the nodes as pattern; "
                  f"{pct(e['true_pattern_share'])} are.")
    md += [""]

    md += ["## Against published results", "",
           "Published values (test, weighted accuracy in percent, mean ± s.d. over seeds), "
           "checked in the papers:", "",
           table(["model", "PATTERN", "source"],
                 [[n, f"{v:.3f} ± {s:.3f}", src] for n, v, s, src in PUBLISHED]), ""]
    gps, grit = PUBLISHED[1][1], PUBLISHED[0][1]

    def gap(ref, w):
        return f"{abs(ref - w):.1f} points {'below' if ref > w else 'above'}"
    for r in runs:
        w = 100 * r["eval"]["test"]["weighted_acc"]
        md.append(f"- **{r['name']}**: {w:.2f} weighted accuracy on test, "
                  f"{gap(gps, w)} GPS ({gps:.3f}) and {gap(grit, w)} GRIT ({grit:.3f}).")
    md += ["",
           "The published level is indeed about 86–87%: GPS 86.685, GRIT 87.196.", "",
           "How the comparison is not exact:",
           "- These runs used one seed each; the papers average 10 (GPS) or 4 (GRIT).",
           "- benchmarking-gnns and GraphGPS train with a class-weighted cross-entropy "
           "(weight of a class = share of the other class in the batch) and pick the best "
           "epoch by weighted accuracy. The runs here pick it by plain accuracy, which "
           "favours the majority class.",
           "- GraphGPS computes the metric over the whole split, as here; benchmarking-gnns "
           "averages it over batches, which can differ slightly.",
           "- GPS uses Laplacian positional encodings on PATTERN; these runs have no "
           "positional or degree encoding.", ""]

    tr = stats["train"]
    nf = tr["node_feature_dim"]
    md += ["## Configuration of each run", ""]
    rows = []
    for r in runs:
        a = r["args"]
        rows += [[r["name"], "max hops K", k_text(r)],
                 [r["name"], "hop_mode", a.get("hop_mode")],
                 [r["name"], "layers / heads / hidden dim",
                  f"{a.get('num_layers')} / {a.get('num_heads')} / {a.get('hidden_dim')}"],
                 [r["name"], "heads that never see a real neighbour",
                  f"{heads_text(r, maxd)} (their hops all exceed the largest distance, "
                  f"{maxd}, in PATTERN, or they attend only to the node itself)"
                  + ("; the code it was trained with turns such heads into global "
                     "heads, which attend to every node" if r["model_revision"] == "9a663b3"
                     else "")],
                 [r["name"], "loss", loss_text(r)],
                 [r["name"], "selection metric", f"{selection_text(r)} on val (the log's "
                  f"metric is `{r['log_facts']['metric'] or 'not printed'}`)"],
                 [r["name"], "node input", f"the {nf} PATTERN node features (linear "
                  f"encoder)"],
                 [r["name"], "edge input",
                  ("edge features in attention" if a.get("use_edge_features")
                   else "no edge features in attention")
                  + (", edge bias" if a.get("use_edge_bias") else "")
                  + ("; edge features along the MERW walks" if a.get("merw_feature_type")
                     in ("edge", "both") else "")],
                 [r["name"], "structural input",
                  f"shortest-path hop masks (K={a['max_hops']}), MERW walks "
                  f"({a.get('merw_feature_type')} features, {a.get('merw_num_paths')} walks "
                  f"of length {a.get('merw_path_len')}, {a.get('merw_merge')})"
                  + (", path embeddings" if a.get("use_path_embeddings") else "")
                  + "; no degree, centrality or Laplacian encoding"],
                 [r["name"], "training", f"dropout {a.get('dropout')}, lr {a.get('lr')}, "
                  f"batch {a.get('batch_size')}, {r['epochs_logged']} of "
                  f"{a.get('max_epochs')} epochs, best epoch {r['best_logged'][0]}, "
                  f"{r['n_params']} parameters"]]
    md += [table(["run", "", "value"], rows), "",
           "The model code was checked for degree, centrality and Laplacian encodings: "
           "`use_lap_pe` is fixed to False in the training script, and the model has no "
           "degree embedding.", ""]

    md += ["## Where each number comes from", ""]
    for r in runs:
        p = r["provenance"]
        md += [f"### {r['name']} (job {r['job']})", "",
               f"- Log: `{r['log']}`",
               f"- Checkpoint: `{r['checkpoint']}` ({r['checkpoint_check']})",
               f"- Run folder: git {p['head'] or 'not a git checkout'}"
               + (f", branch `{p['branch']}`" if p["branch"] else ""),
               f"- Model code used: {r['model_code']}"]
        for t in r["model_code_tried"]:
            md.append(f"  - also tried: {t}")
        for f, i in p["files"].items():
            if i is None:
                md.append(f"- `{f}`: not in the run folder")
                continue
            md.append(f"- `{f}`: "
                      + (f"same file as in commit {i['in_this_repo']} of this repository"
                         if i["in_this_repo"] else "not found in this repository's history")
                      + ("; has uncommitted changes" if i["uncommitted_changes"] else "")
                      + ("; **changed after the log was written**"
                         if i["changed_after_log"] else ""))
        if r["commands"]:
            md.append("- Commands found:")
            md += [f"  - `{c['file']}`: `{c['line']}`" for c in r["commands"][:8]]
        else:
            md.append("- No job script or shell-history line that launched it was found.")
        md.append("")

    md += ["## The PATTERN dataset", ""]
    rows = [[s, f"{v['graphs']:,}", f"{v['nodes']:,}", f"{v['nodes_per_graph_mean']:.1f}",
             pct(v["pattern_share"]), v["disconnected_graphs"]] for s, v in stats.items()]
    md += [table(["split", "graphs", "nodes", "nodes per graph", "pattern nodes",
                  "disconnected graphs"], rows), ""]
    ds = sorted({int(k) for v in stats.values() for k in v["max_distance"]})
    rows = [[d] + [f"{stats[s]['max_distance'].get(d, stats[s]['max_distance'].get(str(d), 0)):,}"
                   for s in SPLITS] for d in ds]
    md += ["Largest shortest-path distance in each graph (number of graphs):", "",
           table(["max distance", *SPLITS], rows), "",
           f"So hops above {maxd} never occur: a head that attends only to hops above "
           f"{maxd} has no neighbour to look at.", "",
           f"Inputs: node features have {tr['node_feature_dim']} dimensions and take "
           f"{tr['distinct_node_features']} distinct values (first 500 training graphs). "
           + ("There are no edge features." if tr["edge_attr"] is None else
              f"Edge features have {tr['edge_attr']} dimension(s) and take "
              f"{tr['distinct_edge_attr']} distinct value(s)"
              + ("; a constant says nothing, so a MERW walk with edge features carries "
                 "only where each step is and how far it is from the start node, and no "
                 "node features (this also holds when edge_attr is missing: the model "
                 "then uses ones)." if
                 tr["distinct_edge_attr"] <= 1 else ".")), "",
           f"Environment: {env}.", ""]
    return "\n".join(md)


def write_csv(path: str, runs: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "split", "metric", "value"])
        for r in runs:
            for s in SPLITS:
                for k, v in r["eval"][s].items():
                    w.writerow([r["name"], s, k, v])


# ------------------------------------------------------------------ main
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--roots", nargs="*", default=None,
                   help="Where to search for logs and checkpoints (default: this "
                        "repository and the home folder).")
    p.add_argument("--num_workers", type=int, default=4)
    a = p.parse_args()
    roots = a.roots or [C.EXP_DIR, os.path.expanduser("~")]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = version_banner()
    print(f"[env] {env} | physical GPU {C.physical_gpu()}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    runs, failed = [], []
    for spec in RUNS:
        print(f"[run] {spec['name']}", flush=True)
        try:
            runs.append(evaluate_run(spec, roots, device, a.num_workers))
        except RunMissing as e:
            print(f"[missing] {e}", flush=True)
            failed.append(spec["name"])
    print("[data] PATTERN statistics", flush=True)
    stats = dataset_stats(os.path.join(os.getcwd(), "data"))
    C.write_json(os.path.join(a.out, "results.json"),
                 {"runs": runs, "dataset": stats, "missing": failed, "env": env})
    if runs:
        with open(os.path.join(a.out, "REPORT.md"), "w", encoding="utf-8") as f:
            f.write(build_report(runs, stats, env))
        write_csv(os.path.join(a.out, "results.csv"), runs)
    for r in runs:
        e = r["eval"]["test"]
        print(f"[done] {r['name']}: test plain {e['acc']:.4f} (log {r['best_logged'][2]:.4f}, "
              f"reproduces {r['reproduces']}) | weighted {e['weighted_acc']:.4f}", flush=True)
    if failed:
        print(f"[missing] not evaluated: {', '.join(failed)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
