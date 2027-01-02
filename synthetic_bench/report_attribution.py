"""The tables of the Attribution section in REPORT.md, from the stored attribution runs.
Fills the block between its two markers; the text above it is written by hand. No model is
run. The row "best shortcut" is the best rule of tasks.shortcut_scores, scored like a model.
Usage: python -m synthetic_bench.report_attribution"""
import os
from statistics import median

import numpy as np

from synthetic_bench import attribution as A, jobs as J, tasks as T
from synthetic_bench.configs import MODELS
from synthetic_bench.report_final import Results, table
from synthetic_bench.report_pilot import NAMES

BEGIN, END = "<!-- attribution:begin (written by report_attribution.py) -->", "<!-- attribution:end -->"
T1, T3 = [[(lv, None) for lv in J.FINAL_LEVELS if lv.startswith(t)] for t in ("T1", "T3")]
SIZES = [("T3_k10", 500), ("T3_k10", None), ("T3_k10", 8000)]


def plain(d):
    """A loaded graph in the form that the shortcut rules use."""
    E = d.edge_index.size(1) // 2
    return dict(x=d.x.numpy(), edges=d.edge_index[:, :E].numpy().T, edge_attr=d.edge_attr[:E].numpy(),
                target=int(d.target_idx), src=d.src_idx.numpy(), planted_src=d.planted_src.numpy(),
                y=int(d.y))


def shortcut(level):
    """(hit rate, AUROC, near AUROC) of the best shortcut on the same 200 test graphs. All
    rules are linear in the item values, so a sign flip changes the score by 2 |weight * value|."""
    task, k, _ = T.LEVELS[level]
    a, b, w = T.hidden_vectors(task)
    root = J.data_dir("final")
    info = T.meta(root, level)
    rule = max(info["rules"], key=info["rules"].get)
    test = T.load(root, level, "test")
    if rule.startswith("edges weighted"):
        from sklearn.linear_model import LogisticRegression
        feats = lambda gs: np.stack([T._shells(g, g["edge_attr"] @ w, k) for g in gs])
        train = [plain(d) for d in T.load(root, level, "train", 2000)]
        lr = LogisticRegression(C=0.1, max_iter=2000).fit(feats(train), [g["y"] for g in train])
        every = [plain(d) for d in test]
        assert abs(lr.score(feats(every), [g["y"] for g in every]) - info["trivial"]) < 1e-6
    rows = []
    for d in test[:A.N_GRAPHS]:
        g = plain(d)
        _, items, planted, near = A.candidates(task, d)
        if rule == "mean of all 8 sources":
            change = g["x"][items][:, :T.DIM] @ a
        elif rule == "target node only":
            change = (items == g["target"]) * (g["x"][:, :T.DIM] @ b)
        elif rule == "mean of the edges at t":
            change = (g["edge_attr"] @ w) * (g["edges"] == g["target"]).any(1)
        elif rule.startswith("edges weighted"):
            weight = np.zeros(len(items))
            for j, end in enumerate((g["target"], int(g["src"][0]))):
                shell = T.bfs(g["edges"], len(g["x"]), end)[0][g["edges"]].min(1)
                weight += np.where(shell < k, lr.coef_[0][j * k + np.minimum(shell, k - 1)], 0)
            change = weight * (g["edge_attr"] @ w)
        else:
            raise ValueError(rule)
        rows.append(A.score(np.abs(change), planted, near))
    hit, auc, near = np.array(rows, dtype=float).T
    return hit.mean(), auc.mean(), None if np.isnan(near).all() else np.nanmean(near)


def runs(R, m, lv, n):
    return [r for r in R.attr.get((m, None, lv, n), []) if r]


def mids(rs):
    return [None if rs[0][k] is None else median(r[k] for r in rs)
            for k in ("hit_rate", "auroc", "near_auroc")]


def show(v):
    return " / ".join(f"{x:.3f}" for x in v if x is not None)


def per_task(R, short, head, cols):
    """Rows: models. Cells: hit rate / AUROC (/ near AUROC), or why there is none."""
    chance = lambda lv, n: next(r["chance_hit"] for m in MODELS for r in runs(R, m, lv, n) or []) \
        if any(runs(R, m, lv, n) for m in MODELS) else None
    rows = [["*random order*"] + [f"*{c:.3f} / 0.500" + ("" if short[lv][2] is None else " / 0.500") + "*"
                                  if (c := chance(lv, n) or chance(lv, None)) else "" for lv, n in cols],
            ["*best shortcut*"] + [f"*{show(short[lv])}*" for lv, _ in cols]]
    for m in MODELS:
        row = [NAMES[m]]
        for lv, n in cols:
            rs, acc = runs(R, m, lv, n), R.med(m, lv, n)
            assert bool(rs) == R.learned(m, lv, n) and len(rs) in (0, 3), (m, lv, n)
            row.append(f"pass ({acc:.3f}): **{show(mids(rs))}**" if rs else f"skipped, failed ({acc:.3f})")
        rows.append(row)
    return table(["model"] + head, rows)


def channels(R, cols):
    rows = []
    for lv, n in cols:
        rs, k = runs(R, "ours", lv, n), T.LEVELS[lv][1]
        drop = {c: median(r["switch_off"][c] - r["switch_off"]["none"] for r in rs)
                for c in rs[0]["switch_off"] if c != "none"}
        span = lambda c: [int(x) for x in c.split()[-1].split("-")]
        own = [c for c in drop if c.startswith("head") and span(c)[0] <= k <= span(c)[-1]]
        assert len(own) == 1
        other = min((c for c in drop if "head" in c and c not in own), key=drop.get)
        again = []
        for ab in ("nopath", "nomask"):
            v = R.med("ours", lv, n, ab)
            again.append("not run" if v is None else f"{v - R.med('ours', lv, n):+.3f}")
        rows.append([lv + (f", {n:,} graphs" if n else ""), f"{R.med('ours', lv, n):.3f}",
                     f"{drop[own[0]]:+.3f} ({own[0].split()[-1]})", f"{drop[other]:+.3f}",
                     *(f"{drop[c]:+.3f}" for c in ("path term", "path content only",
                                                   "node features and flags", "node features only")),
                     *again])
    return table(["level", "accuracy", "head that covers distance k", "worst other head", "path term",
                  "path content only", "node features and flags", "node features only",
                  "retrained: path embeddings off", "retrained: hop masks off"], rows)


def block(R):
    short = {lv: shortcut(lv) for lv in J.FINAL_LEVELS}
    ks = lambda cols: [f"k = {lv.split('_k')[1]}" for lv, _ in cols]
    L = ["#### T1: source at exactly distance k (hit rate / AUROC)", "",
         *per_task(R, short, ks(T1), T1),
         "#### T3: average edge value on the path (hit rate / AUROC / near AUROC)", "",
         *per_task(R, short, ks(T3), T3),
         "#### T3 at k = 10, by number of training graphs (hit rate / AUROC / near AUROC)", "",
         *per_task(R, short, ["500", "2,000", "8,000"], SIZES),
         "#### C1 and C2 (hit rate / AUROC / near AUROC)", "",
         *per_task(R, short, ["C1, edge at the target", "C2_k1, node at distance 1",
                              "C2, node at distance 5"], [("C1", None), ("C2_k1", None), ("C2", None)]),
         "#### Our model: which channel carries each task", "",
         "Change in test accuracy. The first six columns switch a channel off in the trained model "
         "(replaced by its mean in all layers). The last two retrain the model without that part.", "",
         *channels(R, T1 + T3 + [("T3_k10", 8000), ("C1", None), ("C2_k1", None), ("C2", None)])]
    return "\n".join(L).rstrip()


def main():
    path = os.path.join(J.RESULTS, "REPORT.md")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    assert text.count(BEGIN) == text.count(END) == 1, "attribution markers missing in REPORT.md"
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        f.write(text.split(BEGIN)[0] + BEGIN + "\n\n" + block(Results()) + "\n\n" + END
                + text.split(END)[1])
    print("Attribution tables written")


if __name__ == "__main__":
    main()
