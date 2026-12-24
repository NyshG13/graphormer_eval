"""Save val/test pattern probabilities of the two earlier runs, on CPU. No training.

vanilla_pemb (old_run.py) and EXP 3 (pattern_eval) were evaluated from their
checkpoints, but only their predicted classes were kept. This rebuilds each one
exactly as that evaluation did (the revision and model arguments it recorded),
loads the checkpoint strictly, and writes

    {out}/pred/vanilla_pemb_{val,test}.npz,  {out}/pred/EXP3_{val,test}.npz

in the format of EXP 1 / EXP 2's prediction files, so the report can compute
AUROC and the cutoff-tuned weighted accuracy for every run. The plain and weighted
accuracy recomputed here must equal the recorded ones (else exit 4).

    CUDA_VISIBLE_DEVICES=-1 python scripts/pattern_pemb/reeval.py \
        --out results/pattern_pemb --exp3 results/pattern_eval/results.json
Run it from the folder that holds ./data (the caches are reused).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from scripts.pattern_gate import common as C  # noqa: E402  (sys.path, TMPDIR)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from scripts.pattern_eval import evaluate as E  # noqa: E402
from scripts.pattern_gate_merw import exp3 as X, train as T  # noqa: E402
from torch_compat import version_banner  # noqa: E402

TOL = E.MATCH_EXACT          # recomputed vs recorded accuracy


@torch.no_grad()
def predict(model, loader, device="cpu"):
    """(pattern probability, predicted class, labels, graph sizes), in order."""
    model.eval()
    probs, preds, ys, sizes = [], [], [], []
    for batch in loader:
        b, logits, _ = T.forward(model, batch, device, False)
        probs.append(torch.softmax(logits.float(), -1)[:, E.PATTERN].cpu().numpy())
        preds.append(logits.argmax(-1).cpu().numpy())
        ys.append(b.y.view(-1).cpu().numpy())
        sizes.append(torch.bincount(b.batch).cpu().numpy())
    return (np.concatenate(probs), np.concatenate(preds), np.concatenate(ys),
            np.concatenate(sizes))


def targets(out: str, exp3_path: str) -> list:
    """[(tag, recorded run)] for vanilla_pemb and EXP 3."""
    van = C.read_json(os.path.join(out, "vanilla_pemb.json"))
    e3 = {r["name"]: r for r in C.read_json(exp3_path)["runs"]}.get("EXP 3")
    if e3 is None:
        raise E.RunMissing(f"{exp3_path} has no EXP 3")
    return [("vanilla_pemb", van), ("EXP3", e3)]


def rebuild(r: dict, num_workers: int):
    """(loaders, model) as the recorded evaluation built them, checkpoint loaded."""
    rev = r["model_revision"]
    kw = r.get("model_kwargs")
    if kw is None:
        kw = E.model_kwargs_for(rev, r["args"].get("dataset"))
    exp = {"args": dict(r["args"]), "seed": r.get("seed", 0), "revision": rev,
           "n_params": r["n_params"], "model_kwargs": kw}
    _, loaders, _, model, _ = X.build(exp, exp["seed"], "cpu", num_workers)
    blob = X._torch_load(r["checkpoint"], "cpu")
    model.load_state_dict(blob["model"], strict=True)
    return loaders, model


def reeval(tag: str, r: dict, pred_dir: str, num_workers: int) -> dict:
    t0 = time.time()
    (_, va, te), model = rebuild(r, num_workers)
    out = {"run": tag, "checkpoint": r["checkpoint"], "model_revision": r["model_revision"],
           "splits": {}}
    for split, loader in (("val", va), ("test", te)):
        prob, pred, y, sizes = predict(model, loader)
        m = E.sbm_metrics(pred, y)
        rec = r["eval"][split]
        d = {k: m[k] - rec[k] for k in ("acc", "weighted_acc")}
        out["splits"][split] = {"nodes": m["nodes"], "acc": m["acc"],
                                "weighted_acc": m["weighted_acc"], "diff": d}
        np.savez_compressed(os.path.join(pred_dir, f"{tag}_{split}.npz"),
                            prob_pattern=prob.astype(np.float16),
                            label=y.astype(np.uint8), graph_sizes=sizes.astype(np.int16))
        print(f"  {tag} {split:4s} acc {m['acc']:.4f} weighted {m['weighted_acc']:.4f} "
              f"(recorded {rec['acc']:.4f} / {rec['weighted_acc']:.4f})", flush=True)
    worst = max(abs(v) for s in out["splits"].values() for v in s["diff"].values())
    out["matches_recorded"] = bool(worst <= TOL)
    out["largest_diff"] = worst
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="results/pattern_pemb")
    p.add_argument("--exp3", required=True, help="pattern_eval results.json")
    p.add_argument("--num_workers", type=int, default=2)
    a = p.parse_args()
    if torch.cuda.is_available():
        print("a GPU is visible; run with CUDA_VISIBLE_DEVICES=-1 (CPU only)", flush=True)
        return 2
    pred_dir = os.path.join(a.out, "pred")
    os.makedirs(pred_dir, exist_ok=True)
    dest = os.path.join(pred_dir, "reeval.json")
    done = C.read_json(dest) if os.path.exists(dest) else {}
    print(f"[env] {version_banner()} | CPU", flush=True)
    bad = []
    for tag, r in targets(a.out, a.exp3):
        files = [os.path.join(pred_dir, f"{tag}_{s}.npz") for s in ("val", "test")]
        if tag in done and all(os.path.exists(f) for f in files):
            print(f"[skip] {tag}: probabilities already saved", flush=True)
        else:
            try:
                done[tag] = reeval(tag, r, pred_dir, a.num_workers)
            except (E.RunMissing, X.Exp3Missing, OSError) as e:
                print(f"{tag}: CANNOT RE-EVALUATE ({type(e).__name__}: {e})", flush=True)
                bad.append(tag)
                continue
            C.write_json(dest, done)
        if not done[tag]["matches_recorded"]:
            print(f"{tag}: recomputed accuracy differs from the recorded one by "
                  f"{done[tag]['largest_diff']:.2e}", flush=True)
            bad.append(tag)
    return 4 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
