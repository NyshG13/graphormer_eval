"""Synthetic rerun: REPORT.md and results.csv from runs/*.json.

The pass rules are printed before any result. The first version of the report was
committed with the scripts, before the first run.
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics as st

import common as C
from jobs import Queue, old_rows

CLEAR = 0.03          # a difference between versions smaller than this is not read


def load(results):
    d, rows = os.path.join(results, "runs"), {}
    for name, ds, v, s in C.jobs():
        p = os.path.join(d, name + ".json")
        if os.path.exists(p):
            r = C.read_json(p)
            b = r["runs"][0]
            rows[ds, v, s] = dict(test=b["test"], train=b["train"], val=b["val"],
                                  best_epoch=b["epoch"], epochs=b["epochs_run"],
                                  gates=[abs(g) for g in b["path_gates"]],
                                  seconds=r["seconds"], peak=b.get("peak_mem_gb"),
                                  sec_epoch=st.median(b["epoch_seconds"]),
                                  commit=r.get("commit", ""))
    return rows


def med(rows, ds, v, key="test"):
    x = [rows[ds, v, s][key] for s in C.SEEDS if (ds, v, s) in rows]
    return (st.median(x) if x else None), len(x)


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def verdict(rows, dss, v):
    """fixed: every k passes. partly: some k passes or is weak. not fixed: all fail."""
    g = [C.grade(ds, med(rows, ds, v)[0]) for ds in dss]
    if "no result" in g:
        return "incomplete"
    if all(x == "PASS" for x in g):
        return "fixed"
    return "not fixed" if all(x == "FAIL" for x in g) else "partly fixed"


def compare(rows, dss, other):
    """Mean over k of median(other) - median(plain), and the per-k differences."""
    d = []
    for ds in dss:
        a, b = med(rows, ds, "plain")[0], med(rows, ds, other)[0]
        if a is not None and b is not None:
            d.append(b - a)
    return (sum(d) / len(d) if d else None), d


def option_helps(rows, dss, other):
    """True / False / None (no data). Helps = better by CLEAR on average and at no k
    worse by CLEAR."""
    mean, d = compare(rows, dss, other)
    if mean is None or len(d) < len(dss):
        return None
    return mean >= CLEAR and min(d) > -CLEAR


def weakness_text(rows, key):
    title, dss, (_, other) = C.WEAKNESS[key]
    opt = C.VERSIONS[other][1]
    flag = "`" + " ".join(opt) + "`"
    vp, vo = verdict(rows, dss, "plain"), verdict(rows, dss, other)
    out = [f"### {title}", "", f"- Plain path embeddings: **{vp}**.",
           f"- With {flag}: **{vo}**."]
    mean, d = compare(rows, dss, other)
    if mean is None:
        out.append("- Best version: cannot be said, results are missing.")
    else:
        part = "" if len(d) == len(dss) else f" (only {len(d)} of {len(dss)} k values)"
        if abs(mean) < CLEAR:
            out.append(f"- Best version: no clear difference ({mean:+.3f} for {flag}, "
                       f"averaged over k){part}.")
        else:
            best = flag if mean > 0 else "plain"
            out.append(f"- Best version: **{best}** ({flag} changes the median by "
                       f"{mean:+.3f}, averaged over k){part}.")
    memo = [f"{ds.split('_')[1]} {v}" for ds in dss for v in ("plain", other)
            if med(rows, ds, v)[1] and med(rows, ds, v)[0] < C.pass_line(ds)
            and med(rows, ds, v, "train")[0] - med(rows, ds, v)[0] >= 0.15]
    if memo:
        out.append("- Memorising (did not pass, and train accuracy at least 0.15 above "
                   "test): " + ", ".join(memo) + ".")
    return out + [""]


def recommendation(rows):
    order = option_helps(rows, C.WEAKNESS["4b"][1], "attn")
    look = option_helps(rows, C.WEAKNESS["5"][1], "attn")
    hurts = any((compare(rows, C.WEAKNESS[k][1], "attn")[0] or 0) <= -CLEAR for k in ("4b", "5"))
    ties = option_helps(rows, C.WEAKNESS["7inv"][1], "ties")
    if None in (order, look, ties):
        return ["No recommendation yet: some runs are missing."]
    attn = (order or look) and not hurts
    pick = [f for f, on in (("--path_pool attn", attn), ("--path_ties uniform", ties)) if on]
    out = ["**Official version: " + ("plain path embeddings"
           + "".join(f" + `{f}`" for f in pick)) + ".**", ""]
    out.append(f"- `--path_pool attn`: {'clearly helps' if attn else 'no clear gain'} "
               f"(order: {'helps' if order else 'no'}, lookup: {'helps' if look else 'no'}"
               + (", and it hurts one of them" if hurts else "") + ").")
    out.append(f"- `--path_ties uniform`: {'clearly helps' if ties else 'no clear gain'} on "
               "tied paths. On trees it changes nothing, because every path is unique.")
    if len(pick) == 2:
        out.append("- The two options were never trained together here, so confirm the "
                   "combination with a few runs before fixing it.")
    out.append(f"- Rule: an option is recommended if it raises the median by at least {CLEAR} "
               "on average over k and lowers it by that much at no k.")
    return out


def build(results, logs, budget):
    rows, old = load(results), old_rows()
    p = os.path.join(results, "datasets.json")
    info = C.read_json(p) if os.path.exists(p) else {}
    p = os.path.join(results, "older_binding_results.json")
    older = C.read_json(p) if os.path.exists(p) else None
    L = ["# Synthetic rerun: did the current path-embedding code fix the three weaknesses?", "",
         "The old results used code from 21–24 October, before `6e95f62`. This rerun uses the "
         "current code on the same datasets, with 3 seeds per setting.", "",
         "## Pass rules (fixed before the runs)", "",
         "Score: test accuracy, median over seeds 0, 1 and 2. Chance is 0.50.", "",
         "- **PASS**: at least trivial + 0.10, and at least 0.75.",
         "- **WEAK**: at least trivial + 0.03.", "- **FAIL**: anything lower.", "",
         "The trivial score is what a simple shortcut reaches, for example reading one end "
         "edge of the path. A weakness is *fixed* if every k passes, *not fixed* if every k "
         "fails, and *partly fixed* otherwise.", "",
         "| task | k | trivial | WEAK from | PASS from |", "|---|---|---|---|---|"]
    for key, (title, dss, _) in C.WEAKNESS.items():
        for ds in dss:
            L.append(f"| {title} | {C.DATASETS[ds]['k']} | {C.DATASETS[ds]['trivial']:.2f} | "
                     f"{C.weak_line(ds):.2f} | {C.pass_line(ds):.2f} |")
    L += [""]
    if not rows:
        L += ["## Results", "", "None yet.", ""]
    else:
        n = len(rows)
        if n < len(C.jobs()):
            L += [f"**Incomplete: {n} of {len(C.jobs())} runs finished.** Medians over fewer "
                  "than 3 seeds are marked.", ""]
        L += ["## Verdicts", ""]
        for key in C.WEAKNESS:
            L += weakness_text(rows, key)
        L += ["## Recommended official version", ""] + recommendation(rows) + [""]
        L += ["## Results", "",
              "Old = the `path_only` run on the same dataset: one seed, code before `6e95f62`, "
              "random global heads on.", "",
              "| task | k | version | seed 0 | seed 1 | seed 2 | **median** | result | "
              "median train | path gates, layers 1–4 | old test | old train |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for key, (title, dss, vs) in C.WEAKNESS.items():
            for ds in dss:
                o = old.get(C.data_name(ds))
                for v in vs:
                    m, k = med(rows, ds, v)
                    have = [rows[ds, v, s] for s in C.SEEDS if (ds, v, s) in rows]
                    gates = " / ".join(f"{st.median(g):.3f}" for g in
                                       zip(*(h["gates"] for h in have))) or "–"
                    L.append(f"| {key.replace('7inv', '7 invariant')} | {C.DATASETS[ds]['k']} | "
                             f"{C.VERSIONS[v][0]} | " + " | ".join(
                                 f3(rows[ds, v, s]["test"]) if (ds, v, s) in rows else "–"
                                 for s in C.SEEDS)
                             + f" | **{f3(m)}**{f' ({k} of 3)' if 0 < k < 3 else ''} | "
                             f"{C.grade(ds, m)} | {f3(med(rows, ds, v, 'train')[0])} | {gates} | "
                             + (f"{o['test_mean']:.3f} | {o['train_mean']:.3f} |" if o
                                else "– | – |"))
        L += ["", "Path gates are absolute values, median over seeds. They start at 0, and a "
              "value near 0 means the path term is unused. Train accuracy is measured with "
              "dropout on, at the epoch with the best validation accuracy.", "",
              "## Time", "",
              f"{Queue(results, logs).gpu_hours():.2f} GPU-hours used, failed and stopped "
              f"attempts included (cap {budget:g}). Runs shared GPUs with other jobs, so times "
              "are rough.", "", "| task and k | version | min per run | sec per epoch | "
              "epochs run | peak GPU memory |", "|---|---|---|---|---|---|"]
        for ds in C.DATASETS:
            for v in C.versions_of(ds):
                have = [rows[ds, v, s] for s in C.SEEDS if (ds, v, s) in rows]
                if have:
                    pk = [h["peak"] for h in have if h["peak"]]
                    L.append(f"| {ds} | {v} | {st.mean(h['seconds'] for h in have) / 60:.1f} | "
                             f"{st.mean(h['sec_epoch'] for h in have):.1f} | "
                             + ", ".join(str(h["epochs"]) for h in have)
                             + f" | {f'{max(pk):.1f} GB' if pk else '–'} |")
        L += [""]
    L += ["## Settings", "",
          "As in the old `path_only` runs: "
          + ", ".join(f"{k} {v}" for k, v in C.BASE_ARGS.items() if k != "random_global_prob")
          + ", mixed precision on; max_hops "
          + ", ".join(f"{C.DATASETS[d]['max_hops']} ({d})" for d in C.DATASETS) + ".", "",
          "What differs from the old runs: the code version, the listed option, 3 seeds instead "
          "of 1, and random global heads off (old probability 0.05).", ""]
    if info:
        L += ["**Data.** \"Same graphs\" means the regenerated dataset has the old one's label "
              "threshold and graph statistics. Even with random global heads off, the model lets "
              "a head attend everywhere in a graph that has no pair at that head's distances; "
              "the old code did the same.", "",
              "| dataset | same graphs as before | training graphs with such a head |",
              "|---|---|---|"]
        for ds, i in info.items():
            same = {True: "yes", False: "**no**", None: "unknown"}[i["same_as_old"]]
            L.append(f"| {i['name']} | {same} | {i['global_fallback']:.0%} |")
        L += [""]
    if older is not None:
        L += ["## Older binding-test results on this machine", ""]
        for r in older["found"]:
            L.append("- `" + r["path"] + "`: " + (f"{r['rows']} rows" if "rows" in r else
                     f"{r['logs']} logs, {r['finished']} with a result"))
        if not older["found"]:
            L.append("None found under the home folder"
                     + ("." if older["complete"] else "; the search hit its time limit."))
        L += [""]
    with open(os.path.join(results, "REPORT.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L).rstrip() + "\n")
    if rows:
        with open(os.path.join(results, "results.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["dataset", "version", "seed", "test_acc", "train_acc", "val_acc",
                        "best_epoch", "epochs_run", "gate1", "gate2", "gate3", "gate4",
                        "seconds", "sec_per_epoch", "peak_mem_gb", "commit"])
            for (ds, v, s), r in rows.items():
                g = (r["gates"] + [""] * 4)[:4]
                w.writerow([C.data_name(ds), v, s, r["test"], r["train"], r["val"],
                            r["best_epoch"], r["epochs"], *g, r["seconds"], r["sec_epoch"],
                            r["peak"], r["commit"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--logs", required=True)
    p.add_argument("--budget_h", type=float, default=C.BUDGET_H)
    a = p.parse_args()
    os.makedirs(a.results, exist_ok=True)
    build(a.results, a.logs, a.budget_h)
    print(f"wrote {os.path.join(a.results, 'REPORT.md')}")
