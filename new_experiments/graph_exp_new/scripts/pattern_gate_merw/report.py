"""Write REPORT.md and results.csv from the finished runs. Reads JSON only."""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from scripts.pattern_gate.common import read_json  # noqa: E402
from scripts.pattern_gate.report import f3, mean, pct, table  # noqa: E402

LOGGED = 0.9020                     # EXP 3's test accuracy (plain), epoch 58
YES, PARTIAL = 0.70, 0.55           # within-query AUROC
ABOVE = 0.05                        # "clearly above" the softmax control
MAX_DROP = 0.01                     # accuracy
LEARNED = 0.55                      # weighted accuracy; 0.50 is chance

RULE = f"""Written before any result existed.

- **The gate identifies noise: yes** if the within-query AUROC of its keep-probability p is at least {YES:.2f} on both seeds *and* clearly above the softmax control. "Clearly" means at least {ABOVE:.2f} higher on both seeds.
- **Partial** if the lower seed is between {PARTIAL:.2f} and {YES:.2f}, or if both reach {YES:.2f} but the softmax control is about as good.
- **No** if the lower seed is below {PARTIAL:.2f}.
- **Accuracy is kept** if B2's mean test accuracy is at most {100 * MAX_DROP:.0f} point below EXP 3's logged {LOGGED:.4f}. That log reports *plain* accuracy, so plain accuracy is compared with it. Weighted accuracy is listed next to it.
- A seed with weighted accuracy below {LEARNED:.2f} (chance is 0.50) did not learn the task. The verdict then says so first, because its AUROC does not answer the question.

The within-query AUROC ranks the keys of one query, then averages over all queries of all heads, so neighbour counts cannot inflate it."""


def verdict(runs, det, control) -> list:
    if not runs or not det:
        return ["**No verdict:** no B2 run finished with its detection step."]
    out = []
    w = {d["seed"]: d["within_query"]["gate"]["all"] for d in det}
    low = min(w.values())
    txt = ", ".join(f"seed {s}: {v:.3f}" for s, v in sorted(w.items()))
    usable = control is not None and control["reproduces_log"]
    c = control["within_query"]["attention"]["all"] if usable else None
    if low < PARTIAL:
        out.append(f"**The gate identifies noise: no.** Its within-query AUROC is {txt}, "
                   f"and 0.5 is chance. Within a query's neighbours, p says almost "
                   f"nothing about which ones have the other label.")
    elif low < YES:
        out.append(f"**The gate identifies noise: partially.** Its within-query AUROC is "
                   f"{txt}. It leans towards same-label neighbours but does not reach "
                   f"{YES:.2f}.")
    elif usable and low < c + ABOVE:
        out.append(f"**The gate identifies noise: partially.** Its within-query AUROC is "
                   f"{txt}, but EXP 3's plain softmax attention already reaches {c:.3f}, "
                   f"so the gate adds little.")
    else:
        out.append(f"**The gate identifies noise: yes.** Its within-query AUROC is {txt}.")
    if usable:
        n = sum(v >= c + ABOVE for v in w.values())
        out.append(f"The softmax control reaches {c:.3f}. The gate is clearly above it on "
                   f"{n} of {len(w)} seeds.")
    elif control is not None:
        out.append(f"The EXP 3 checkpoint scores {control['test']['acc']:.4f} here instead "
                   f"of {LOGGED:.4f}, so it is not used as a control in the verdict.")
    else:
        out.append("The EXP 3 checkpoint was not available, so there is no softmax "
                   "control: this verdict cannot say whether plain attention does as well.")
    if len(w) < 2:
        out.append(f"**Only {len(w)} seed finished**, and the rule asks for two, so this "
                   f"is provisional.")
    lo = mean([d["p"]["all"]["mean_p_cross"] for d in det])
    hi = mean([d["p"]["all"]["mean_p_same"] for d in det])
    out.append(f"On average the gate keeps same-label pairs with p = {hi:.3f} and "
               f"cross-label pairs with p = {lo:.3f}.")
    acc = mean([r["test"]["acc"] for r in runs])
    low_acc = [str(r["seed"]) for r in runs if r["test"]["weighted_acc"] < LEARNED]
    if low_acc:
        out.insert(0, f"**Read this first:** seed {' and '.join(low_acc)} did not learn "
                      f"the task (weighted accuracy below {LEARNED:.2f}, chance is 0.50). "
                      f"The AUROC of such a model says nothing about whether a gate can "
                      f"find the noise.")
    d = LOGGED - acc
    out.append(f"**Accuracy {'is kept' if d <= MAX_DROP else 'drops'}:** B2 reaches "
               f"{acc:.4f} on test against EXP 3's logged {LOGGED:.4f} "
               f"({-100 * d:+.2f} points, plain accuracy).")
    return out


def detection_rows(det, control):
    rows = []
    src = [("B2 gate p", det, "gate"), ("B2 attention", det, "attention")]
    if control:
        src.append(("EXP 3 softmax attention", [control], "attention"))
    for name, ds, k in src:
        for m, label in (("within_query", "within-query"), ("auroc", "pooled")):
            if not ds:
                continue
            g = lambda q: mean([d[m][k][q] for d in ds])  # noqa: E731,B023
            rows.append([name, label, f3(g("all")),
                         ", ".join(f3(d[m][k]["all"]) for d in ds),
                         f3(g("pattern")), f3(g("non_pattern"))])
    return rows


def build(results: str) -> str:
    runs = [read_json(p) for p in sorted(glob.glob(f"{results}/train/B2_s*.json"))]
    det = [read_json(p) for p in sorted(glob.glob(f"{results}/detect/B2_s*.json"))]
    cp = f"{results}/detect/EXP3_softmax.json"
    control = read_json(cp) if os.path.exists(cp) else None
    exp3 = read_json(f"{results}/exp3.json")
    a = exp3["args"]
    source = (exp3["source"] if exp3["source"].startswith("EXP3_ARGS")
              else f"`{os.path.basename(exp3['source'])}`")
    quick = any(r["config"]["train_fraction"] < 1 for r in runs)

    md = ["# EXP 3 (MERW node features) with a cost-per-neighbour gate on PATTERN", ""]
    if quick:
        md += ["> **Quick run:** 2 epochs on a small subset. These numbers only show that "
               "the pipeline works.", ""]
    md += ["The question: does the gate give a low keep-probability p to pairs of one "
           "pattern and one non-pattern node (\"cross\" pairs, the noise)? The model never "
           "sees labels for this; they are used only in the analysis below.", "",
           "## Decision rule", "", RULE, "", "## Verdict", ""]
    for line in verdict(runs, det, control):
        md += [line, ""]
    for r in runs:
        if not r["schedule_finished"]:
            md += [f"**Warning:** {r['name']} ran out of budget before its schedule "
                   f"finished.", ""]

    md += ["## Accuracy", ""]
    rows = [["EXP 3 (from its log, not rerun)", "0.9006", f"{LOGGED:.4f}", "not logged",
             "58", ""]]
    if control:
        t = control["test"]
        rows.append(["EXP 3 checkpoint, evaluated here", "", f"{t['acc']:.4f}",
                     f"{t['weighted_acc']:.4f}", "58", ""])
    for r in runs:
        rows.append([f"B2, seed {r['seed']}", f"{r['val']['acc']:.4f}",
                     f"{r['test']['acc']:.4f}", f"{r['test']['weighted_acc']:.4f}",
                     r["best_epoch"], f"{r['epochs_run']} ({r['stopped_by']})"])
    if len(runs) > 1:
        rows.append(["**B2, mean**", f"{mean([r['val']['acc'] for r in runs]):.4f}",
                     f"**{mean([r['test']['acc'] for r in runs]):.4f}**",
                     f"{mean([r['test']['weighted_acc'] for r in runs]):.4f}", "", ""])
    md += [table(["model", "val acc", "test acc", "test weighted acc", "checkpoint epoch",
                  "epochs run"], rows), "",
           "Plain accuracy looks high on PATTERN because about 82% of the nodes are "
           "non-pattern: always answering \"non-pattern\" scores about 0.82 (weighted 0.50). "
           "For scale, a small tree model that sees only how many neighbours a node has "
           "scores 0.900 (weighted 0.79) on 1,000 test graphs.", ""]

    if det or control:
        md += ["## Noise detection on the test graphs", "",
               "AUROC: 1 means every same pair scores above every cross pair, 0.5 is "
               "chance. All pairs a head may attend to count, self excluded.", "",
               table(["score", "AUROC", "all queries", "per seed", "pattern queries",
                      "non-pattern queries"], detection_rows(det, control)), "",
               "Read the within-query rows first. The gate and the attention come from the "
               "same query-key score, so inside one query they usually rank the neighbours "
               "identically; the pooled rows also reflect how many neighbours each query "
               "has.", ""]
    if det:
        rows = []
        for q in ("all", "pattern", "non_pattern"):
            g = lambda k: mean([d["p"][q][k] for d in det])  # noqa: E731,B023
            rows.append([q.replace("_", "-"), f3(g("mean_p_same")), f3(g("mean_p_cross")),
                         pct(g("frac_low_cross")), pct(g("frac_low_same"))])
        md += ["### Keep-probability p", "",
               table(["queries", "mean p, same", "mean p, cross", "cross pairs with p < 0.1",
                      "same pairs with p < 0.1"], rows), "",
               f"{pct(det[0]['cross_share'])} of all pairs are cross pairs. The target rate "
               f"ended at r = {runs[0]['config']['gate']['ib_r_final']:g}: a gate that "
               f"learned nothing would sit near that value for every pair.", "",
               "### Per layer and head (mean over seeds)", ""]
        rows = []
        for i, c in enumerate(det[0]["cells"]):
            g = lambda m, k, q="all": f3(mean(  # noqa: E731
                [d["cells"][i][m][k][q] for d in det]))  # noqa: B023
            p = lambda k: mean([d["cells"][i]["p"]["all"][k] for d in det])  # noqa: E731,B023
            rows.append([c["layer"], c["head"], c["hops"],
                         f"{100 * c['share_of_pairs_seen']:.0f}%",
                         g("within_query", "gate"), g("within_query", "gate", "pattern"),
                         g("within_query", "gate", "non_pattern"), g("auroc", "gate"),
                         g("auroc", "attention"),
                         f3(control["cells"][i]["within_query"]["attention"]["all"])
                         if control else "n/a",
                         *([f3(p("mean_p_same")), f3(p("mean_p_cross")),
                            pct(p("frac_low_cross"))]
                           if c["share_of_pairs_seen"] else ["n/a"] * 3)])
        md += [table(["layer", "head", "hops", "sees", "p, within-query",
                      "p, within-query, pattern queries",
                      "p, within-query, non-pattern queries", "p, pooled",
                      "B2 attention, pooled", "EXP 3 softmax, within-query", "p same",
                      "p cross", "cross with p < 0.1"], rows), "",
               "\"Sees\" is the share of node pairs the head may attend to; 100% means it is "
               "effectively global, whatever its hop range. The verdict uses the average "
               "over all heads: picking the best head afterwards would be choosing on test "
               "data.", ""]

    train_h = sum(r["train_time_s"] for r in runs) / 3600
    det_h = sum(d["seconds"] for d in det + ([control] if control else [])) / 3600
    md += ["## Cost", "", f"**{train_h + det_h:.2f} GPU-hours**: {train_h:.2f} training, "
           f"{det_h:.2f} detection.", "",
           table(["run", "physical GPU", "s/epoch", "epochs", "training hours"],
                 [[r["name"], r["physical_gpu"], f"{r['sec_per_epoch']:.1f}",
                   r["epochs_run"], f"{r['train_time_s'] / 3600:.2f}"] for r in runs]), "",
           "## How it was run", "",
           f"- Configuration read from: {source}. "
           f"Model code: {'the current file' if exp3['revision'] == 'current' else 'revision ' + exp3['revision']}.",
           f"- Model: K={a['max_hops']}, d={a['hidden_dim']}, H={a['num_heads']}, "
           f"L={a['num_layers']}, {a['hop_mode']} hops, dropout {a['dropout']}, MERW "
           f"{a['merw_num_paths']} walks of length {a['merw_path_len']} "
           f"({a['merw_merge']}).",
           "- Added to EXP 3: the gate, with β = 1 and a target rate r that falls from 0.9 to "
           "0.3 over the first 30 epochs. The self pair is never gated.",
           "- Changed from EXP 3: no early stopping before epoch 40, and the checkpoint is "
           "the best validation epoch from epoch 30 on, so its schedule is finished.",
           "- MERW walks bring features of nearby nodes into the input, before attention. "
           "The gate does not act on them, so closing it does not remove all information "
           "from cross-label nodes."]
    if runs:
        md += [f"- Environment: {runs[0]['env']}."]
    return "\n".join(md) + "\n"


def write_csv(results: str) -> None:
    with open(f"{results}/results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "layer", "head", "hops", "queries", "score", "metric", "value"])
        for p in sorted(glob.glob(f"{results}/train/*.json")):
            r = read_json(p)
            for split in ("val", "test"):
                for k, v in r[split].items():
                    w.writerow([r["name"], "", "", "", "", split, k, v])
        for p in sorted(glob.glob(f"{results}/detect/*.json")):
            d = read_json(p)
            for c in [dict(d, layer="all", head="all", hops="all")] + d["cells"]:
                base = [d["name"], c["layer"], c["head"], c["hops"]]
                for m in ("within_query", "auroc"):
                    for k, by in c[m].items():
                        for q, v in by.items():
                            w.writerow(base + [q, k, m, v])
                for q, by in c.get("p", {}).items():
                    for k, v in by.items():
                        w.writerow(base + [q, "gate", k, v])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", required=True)
    a = p.parse_args()
    md = build(a.results)
    with open(f"{a.results}/REPORT.md", "w", encoding="utf-8") as f:
        f.write(md)
    write_csv(a.results)
    print(md.split("## Verdict")[1].split("## Accuracy")[0].strip(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
