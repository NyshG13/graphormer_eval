"""Write REPORT.md and results.csv from the finished runs. Reads JSON only."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from scripts.pattern_gate.jobs import BETAS, Queue, _read  # noqa: E402

# Thresholds, fixed before any result existed.
ACC_MARGIN = 0.005      # B2 is "worse" if it loses more than this
LEARNED = 0.55          # below this A did not learn the task (chance is 0.50)
YES, PARTLY = 0.80, 0.60
SIDE_MIN = 0.60         # "yes" also needs this for each kind of query
BETTER = 0.02           # AUROC gain over plain attention that counts as better

RULES = f"""- **Identifies noise: yes** if the gate's overall AUROC is at least {YES:.2f} and it is at least {SIDE_MIN:.2f} for pattern and for non-pattern queries separately. **Partly** if the overall AUROC is at least {PARTLY:.2f}. **No** otherwise.
- **Better than plain attention** if the gate's AUROC beats A's attention by at least {BETTER:.2f}, both overall and within-query, in every seed.
- **Accuracy kept** if B2's mean test accuracy is at most {100 * ACC_MARGIN:.1f} points below A's.
- If A's mean test accuracy is below {LEARNED:.2f} (chance is 0.50), the model did not learn the task and the detection numbers are **not interpretable**."""


def mean(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def f3(x):
    return "n/a" if x is None or math.isnan(x) else f"{x:.3f}"


def pct(x):
    return "n/a" if x is None or math.isnan(x) else f"{100 * x:.1f}%"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def verdict(runs, det):
    """Plain-English conclusion, from RULES."""
    A = [runs[n] for n in ("A_s0", "A_s1") if n in runs]
    B = [runs[n] for n in ("B2_s0", "B2_s1") if n in runs]
    dA = {d["seed"]: d for d in (det.get("A_s0"), det.get("A_s1")) if d}
    dB = {d["seed"]: d for d in (det.get("B2_s0"), det.get("B2_s1")) if d}
    if not (A and B and dB):
        return ["**No verdict:** the A or B2 runs needed for it did not finish."]
    out = []
    accA, accB = mean([r["test_acc"] for r in A]), mean([r["test_acc"] for r in B])
    if accA < LEARNED:
        out.append(f"**Not interpretable.** A reaches {accA:.4f} weighted accuracy and "
                   f"chance is 0.50, so the model did not learn the task. Neither its "
                   f"attention nor the gate had a reason to separate the labels. The "
                   f"numbers below are reported, but they say nothing about the gate.")
        if A[0]["config"]["model"]["max_hops"] > 9:
            out.append("The cause is K: PATTERN's largest distance is 2, so at "
                       f"K={A[0]['config']['model']['max_hops']} every head sees every "
                       "node and the model receives no edge information. "
                       "Run with `MAX_HOPS=3`.")
        return out
    g = {k: mean([d["auroc"]["gate"][k] for d in dB.values()])
         for k in ("all", "pattern", "non_pattern")}
    word = ("yes" if g["all"] >= YES and min(g["pattern"], g["non_pattern"]) >= SIDE_MIN
            else "partly" if g["all"] >= PARTLY else "no")
    out.append(f"**The gate identifies noise: {word}.** Overall AUROC {g['all']:.3f} "
               f"({g['pattern']:.3f} for pattern queries, {g['non_pattern']:.3f} for "
               f"non-pattern queries; 0.5 is chance).")
    seeds = sorted(set(dA) & set(dB))
    if seeds:
        gain = {m: [dB[s][m]["gate"]["all"] - dA[s][m]["attention"]["all"]
                    for s in seeds] for m in ("auroc", "within_query")}
        ok = {m: min(v) >= BETTER for m, v in gain.items()}
        nums = (f"AUROC difference {mean(gain['auroc']):+.3f} overall, "
                f"{mean(gain['within_query']):+.3f} within-query, {len(seeds)} seed(s)")
        if all(ok.values()):
            out.append(f"**It does better than plain attention** ({nums}).")
        elif ok["auroc"]:
            out.append(f"**It does not clearly do better than plain attention** "
                       f"({nums}). It wins only when pairs from different queries are "
                       f"pooled. Ranking the neighbours of one node it is no better, so "
                       f"the gain comes from p not being normalised per row.")
        else:
            out.append(f"**It does not do better than plain attention** ({nums}).")
    p = {k: mean([d["p"]["all"][k] for d in dB.values()])
         for k in ("mean_p_same", "mean_p_cross", "frac_low_cross", "frac_low_same")}
    out.append(f"It switches off {pct(p['frac_low_cross'])} of cross-label pairs "
               f"(p < 0.1), and {pct(p['frac_low_same'])} of same-label pairs. Mean p is "
               f"{p['mean_p_cross']:.3f} for cross-label and {p['mean_p_same']:.3f} for "
               f"same-label pairs.")
    d = accB - accA
    out.append(f"**Accuracy {'is kept' if d >= -ACC_MARGIN else 'drops'}:** B2 "
               f"{accB:.4f} against A {accA:.4f} ({100 * d:+.2f} points).")
    out.append("Two seeds show a direction. They are too few for a claim about small "
               "differences.")
    return out


def build(results, logs):
    runs, det = {}, {}
    for sub, d in (("train", runs), ("detect", det)):
        folder = os.path.join(results, sub)
        for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            if f.endswith(".json"):
                d[f[:-5]] = _read(os.path.join(folder, f))
    if not runs:
        raise SystemExit(f"no finished runs under {results}/train")
    q = Queue(results, logs)
    any_run = next(iter(runs.values()))
    cfg = any_run["config"]
    K = cfg["model"]["max_hops"]
    md = ["# PATTERN: does the attention gate find the noise?", ""]
    if cfg["train_fraction"] < 1:
        md += ["> **Smoke test** on a small part of the data. The numbers mean nothing.", ""]
    md += ["**A** is the hop-masked transformer with softmax attention. **B2** is the same "
           "model with the IB gate, a keep-probability p for every query-key pair. Noise "
           "means a *cross-label* pair: one node in the planted pattern, the other not. "
           "Labels are used for this analysis only, never to train the gate.", "",
           "## Verdict", ""]
    md += [x + "\n" for x in verdict(runs, det)]

    # ---------------------------------------------------------------- accuracy
    md += ["## Accuracy (weighted accuracy, chance = 0.50)", ""]
    rows = []
    for v in ("A", "B2"):
        rs = [runs[n] for n in (f"{v}_s0", f"{v}_s1") if n in runs]
        if not rs:
            rows.append([v, "not run", "", "", ""])
            continue
        rows.append([v + ("" if v == "A" else f" (β={rs[0]['config']['ib']['ib_beta']:g})"),
                     f"{mean([r['test_acc'] for r in rs]):.4f}",
                     ", ".join(f"s{r['seed']}: {r['test_acc']:.4f}" for r in rs),
                     f"{mean([r['best_val_acc'] for r in rs]):.4f}",
                     f"{rs[0]['n_params']:,}"])
    md += [table(["model", "test, mean", "test per seed", "val, mean", "params"], rows), "",
           "B2's β was chosen on validation, seed 0. Test was not read for the choice:", "",
           table(["β", "val accuracy", "best epoch", "epochs run"],
                 [[b, f"{r['best_val_acc']:.4f}", r["best_epoch"], r["epochs_run"]]
                  if r else [b, "not run", "", ""]
                  for b in BETAS for r in [runs.get(f"B2_tune_b{b}_s0")]]), ""]

    # ---------------------------------------------------------------- detection
    md += ["## Noise detection on the test graphs", "",
           "AUROC for ranking same-label above cross-label pairs: 1 is perfect, 0.5 is "
           "chance, below 0.5 is the wrong way round. All allowed pairs of all heads "
           "count, except a node with itself. Means over seeds.", ""]
    sources = [("A attention", "A", "attention"), ("A logit (before softmax)", "A", "logit"),
               ("**B2 gate p**", "B2", "gate"), ("B2 attention", "B2", "attention")]

    def dets(v):
        return [det[n] for n in (f"{v}_s0", f"{v}_s1") if n in det]

    rows = []
    for label, v, k in sources:
        ds = dets(v)
        g = lambda m, s: f3(mean([d[m][k][s] for d in ds]))  # noqa: E731
        rows.append([label, g("auroc", "all"),
                     ", ".join(f3(d["auroc"][k]["all"]) for d in ds) or "n/a",
                     g("auroc", "pattern"), g("auroc", "non_pattern"),
                     g("within_query", "all"), g("within_query", "pattern"),
                     g("within_query", "non_pattern")])
    md += [table(["score", "overall", "per seed", "pattern queries", "non-pattern queries",
                  "within-query", "within-query, pattern", "within-query, non-pattern"],
                 rows), "",
           "*Within-query* ranks only the neighbours of one node, then averages over nodes. "
           "It is the fairer comparison: the gate is a monotone function of the same Q·K "
           "logit the attention uses, so part of any pooled gain is only that p is not "
           "divided by its row's sum.", ""]
    dB = dets("B2")
    if dB:
        rows = []
        for s, label in (("all", "all"), ("pattern", "pattern"),
                         ("non_pattern", "non-pattern")):
            m = lambda k: mean([d["p"][s][k] for d in dB])  # noqa: E731,B023
            rows.append([label, f3(m("mean_p_same")), f3(m("mean_p_cross")),
                         pct(m("frac_low_cross")), pct(m("frac_low_same"))])
        md += ["### Gate keep-probability p", "",
               table(["queries", "mean p, same-label", "mean p, cross-label",
                      "cross-label with p < 0.1", "same-label with p < 0.1"], rows), "",
               f"{pct(dB[0]['cross_share'])} of all pairs are cross-label. The target rate "
               f"ended at r = {cfg_r(runs):g}.", ""]

    # ---------------------------------------------------------------- per head
    ref = (dets("A") or dB or [None])[0]
    if ref:
        md += ["### Per layer and head", "",
               "\"sees\" is the share of node pairs the head may attend to. 100% means the "
               "head is effectively global, whatever its nominal hop range.", ""]
        rows = []
        for i, c in enumerate(ref["cells"]):
            def cell(v, k, s="all", m="auroc"):
                return f3(mean([d["cells"][i][m][k][s] for d in dets(v)]))
            pv = lambda k: mean([d["cells"][i]["p"]["all"][k] for d in dB])  # noqa: E731,B023
            sees = ref["heads"][c["head"]]["share_of_pairs_seen"]
            rows.append([c["layer"], c["head"],
                         "none (global)" if c["hops"] == "self" else c["hops"],
                         f"{100 * sees:.0f}%",
                         cell("A", "attention"), cell("B2", "gate"),
                         cell("B2", "gate", "pattern"), cell("B2", "gate", "non_pattern"),
                         cell("B2", "attention"), cell("A", "attention", m="within_query"),
                         cell("B2", "gate", m="within_query"),
                         f3(pv("mean_p_same")), f3(pv("mean_p_cross")),
                         pct(pv("frac_low_cross"))])
        md += [table(["layer", "head", "hops", "sees", "A attention", "B2 gate",
                      "B2 gate, pattern queries", "B2 gate, non-pattern queries",
                      "B2 attention", "A attention, within-query", "B2 gate, within-query",
                      "p same", "p cross", "cross with p < 0.1"], rows), "",
               "Picking the best of these heads afterwards would be choosing on test data; "
               "the verdict uses the overall numbers only.", ""]

    # ---------------------------------------------------------------- cost
    md += ["## Cost", "", f"**{q.gpu_hours():.2f} GPU-hours** over both GPUs, including "
           "interrupted attempts and detect.py.", "",
           table(["run", "physical GPU", "s/epoch", "epochs", "hours", "checkpoint epoch"],
                 [[n, r["physical_gpu"], f"{r['sec_per_epoch']:.1f}", r["epochs_run"],
                   f"{r['train_time_s'] / 3600:.2f}", r["best_epoch"]]
                  if not r["reused_from"] else
                  [n, "", "", "", f"reuses {r['reused_from']}", r["best_epoch"]]
                  for n, r in runs.items()]), ""]
    want = ["A_s0", "A_s1", "B2_s0", "B2_s1"] + [f"B2_tune_b{b}_s0" for b in BETAS]
    missing = [n for n in want if n not in runs]
    if missing and cfg["train_fraction"] >= 1:
        md += ["**Not finished:** " + ", ".join(
            f"{n} ({ {'budget': 'GPU budget used up', 'failed': 'failed, see its log'}.get(q.status(n), 'not run')})"
            for n in missing), ""]

    # ---------------------------------------------------------------- method
    m = cfg["model"]
    md += ["## How it was run", "",
           "- No earlier PATTERN result exists in this repository, so the model is the "
           f"default of `train_hop_masked_transformer.py`: K={K}, {m['hop_mode']} hops, "
           f"d={m['hidden_dim']}, H={m['num_heads']}, L={m['num_layers']}, dropout "
           f"{m['dropout']}, lr {m['lr']}, batch {m['batch_size']}, at most "
           f"{m['max_epochs']} epochs. Loss: class-weighted cross-entropy.",
           f"- B2's target rate r falls from 0.9 to {cfg_r(runs):g} over the first "
           f"{cfg['ib_r_epochs']} epochs, then stays there.",
           f"- For A and B2 alike, early stopping (patience {m['patience']}) cannot end a "
           f"run before epoch {cfg['min_epochs']}, and the checkpoint is the best "
           f"validation epoch from epoch {cfg['select_from']} on, so every B2 checkpoint "
           "has a finished schedule.",
           f"- Environment: {any_run['env']}.", "",
           "Decision rules, fixed before the results:", "", RULES, ""]

    with open(os.path.join(results, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    write_csv(os.path.join(results, "results.csv"), runs, det)
    print(f"wrote {results}/REPORT.md and results.csv")


def cfg_r(runs):
    for r in runs.values():
        if r["variant"] == "B2":
            return r["config"]["ib"]["ib_r_final"]
    return float("nan")


def write_csv(path, runs, det):
    """Long format: one number per row."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "variant", "seed", "layer", "head", "hops", "score",
                    "queries", "metric", "value"])
        for n, r in runs.items():
            for k in ("test_acc", "best_val_acc", "best_epoch", "epochs_run",
                      "sec_per_epoch", "train_time_s"):
                w.writerow([n, r["variant"], r["seed"], "", "", "", "", "", k,
                            "" if r[k] is None else r[k]])
        for n, d in det.items():
            for c in [dict(d, layer="all", head="all", hops="all")] + d["cells"]:
                base = [n, d["variant"], d["seed"], c["layer"], c["head"], c["hops"]]
                for m, name in (("auroc", "auroc"), ("within_query", "auroc_within_query")):
                    for k, v in c[m].items():
                        for s, x in v.items():
                            w.writerow(base + [k, s, name, x])
                for s, v in c.get("p", {}).items():
                    for k, x in v.items():
                        w.writerow(base + ["gate", s, k, x])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", required=True)
    p.add_argument("--logs", required=True)
    a = p.parse_args()
    build(a.results, a.logs)
