"""REPORT.md / REPORT_stageA.md and results.csv for pattern_improve; Stage C's choice.

    python scripts/pattern_improve/report.py --out results/pattern_improve [--stage A] [--quick]
    python scripts/pattern_improve/report.py --out results/pattern_improve --choose
        prints the run Stage C repeats: the best of R1-R5 by seed 0's val weighted accuracy
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from scripts.pattern_gate import common as C  # noqa: E402

import numpy as np  # noqa: E402

from scripts.pattern_eval.evaluate import PUBLISHED, table  # noqa: E402
from scripts.pattern_improve.config import CHANGES, RUNS  # noqa: E402
from scripts.pattern_pemb.diag import diagnostics  # noqa: E402

STAGE_A_SEEDS = (0, 1)
STAGE_C_SEEDS = (0, 1, 2, 3)
MIN_NOISE = 0.002
BUDGET_H = 14
PEMB = os.path.join(C.EXP_DIR, "results", "pattern_pemb")
COMPARE = ("GRIT", "GPS (GraphGPS)", "GatedGCN", "GAT")


def f4(x):
    return "n/a" if x is None else f"{x:.4f}"


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


# ---------------------------------------------------------------------- loading
def load_runs(out: str) -> dict:
    """{(run, seed): result} for every finished run."""
    res, d = {}, os.path.join(out, "train")
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.endswith(".json") and "_s" in f:
            r = C.read_json(os.path.join(d, f))
            res[r["name"], r["seed"]] = r
    return res


def exp1_reference() -> list:
    """EXP 1's two seeds (pattern_pemb), with their diagnostics."""
    out = []
    for s in (0, 1):
        p = os.path.join(PEMB, "train", f"EXP1_s{s}.json")
        if os.path.exists(p):
            r = C.read_json(p)
            r["diag"] = diagnostics(os.path.join(PEMB, "pred", f"EXP1_s{s}"))
            r["name"] = "EXP1"
            out.append(r)
    return out


def choose(results: dict):
    """Stage C's run: the highest val weighted accuracy of seed 0 among R1-R5 (the one
    seed every run has); a tie goes to the earlier, simpler run."""
    cands = [(results[r, 0]["val"]["weighted_acc"], -i, r) for i, r in enumerate(RUNS)
             if (r, 0) in results]
    return max(cands)[2] if cands else None


# ------------------------------------------------------------------------- rows
KEYS = ("test_weighted_acc", "val_weighted_acc", "test_acc", "val_acc", "auroc_val",
        "auroc_test", "tuned_val_weighted_acc", "tuned_test_weighted_acc",
        "pattern_recall", "non_pattern_recall", "pred_pattern_share")


def row(label, r) -> dict:
    d = r.get("diag") or {}
    g = r["gates"]["path"]
    return {"run": label, "seeds": str(r["seed"]),
            "test_weighted_acc": r["test"]["weighted_acc"],
            "val_weighted_acc": r["val"]["weighted_acc"], "test_acc": r["test"]["acc"],
            "val_acc": r["val"]["acc"], "auroc_val": d.get("auroc_val"),
            "auroc_test": d.get("auroc_test"),
            "tuned_val_weighted_acc": d.get("tuned_val_weighted_acc"),
            "tuned_test_weighted_acc": d.get("tuned_test_weighted_acc"),
            "cutoff": d.get("cutoff"),
            "pattern_recall": r["test"]["acc_pattern"],
            "non_pattern_recall": r["test"]["acc_non_pattern"],
            "pred_pattern_share": r["test"]["pred_pattern_share"],
            "gates_abs": [abs(x) for x in g] if g else None,
            "params": r["n_params"], "sec_per_epoch": r["sec_per_epoch"],
            "epochs": f"{r['best_epoch']} / {r['epochs_run']}" if "epochs_run" in r
            else "n/a", "sd": None}


def mean_row(label, rows) -> dict:
    out = {"run": label, "seeds": ",".join(r["seeds"] for r in rows), "sd": {}}
    for k in KEYS:
        v = [r[k] for r in rows]
        if any(x is None for x in v):
            out[k], out["sd"][k] = None, None
            continue
        out[k] = float(np.mean(v))
        out["sd"][k] = float(np.std(v, ddof=1)) if len(v) > 1 else None
    g = [r["gates_abs"] for r in rows if r["gates_abs"]]
    out["gates_abs"] = [float(x) for x in np.mean(g, 0)] if g else None
    out["cutoff"] = None
    out["params"] = rows[0]["params"]
    out["sec_per_epoch"] = float(np.mean([r["sec_per_epoch"] for r in rows]))
    out["epochs"] = "; ".join(r["epochs"] for r in rows)
    out["range"] = max(r["test_weighted_acc"] for r in rows) - min(
        r["test_weighted_acc"] for r in rows)
    return out


def cell(r, k):
    sd = (r.get("sd") or {}).get(k)
    return f4(r[k]) + (f" ± {sd:.4f}" if sd is not None else "")


HEAD = ["run", "seed(s)", "**test weighted acc**", "val weighted acc",
        "plain acc (val / test)", "AUROC (val / test)",
        "cutoff-tuned weighted acc, diagnostic (val / test)", "pattern recall",
        "non-pattern recall", "predicted pattern", "\\|path gates\\| (layer 1…4)",
        "params", "sec/epoch", "best epoch / epochs"]


def md_row(r):
    b = "**" if r.get("sd") is not None else ""
    tuned = f"{cell(r, 'tuned_val_weighted_acc')} / {cell(r, 'tuned_test_weighted_acc')}"
    if r.get("cutoff") is not None:
        tuned += f" (cutoff {r['cutoff']:.3f})"
    g = r["gates_abs"]
    return [f"{b}{r['run']}{b}", r["seeds"], f"**{cell(r, 'test_weighted_acc')}**",
            cell(r, "val_weighted_acc"), f"{cell(r, 'val_acc')} / {cell(r, 'test_acc')}",
            f"{cell(r, 'auroc_val')} / {cell(r, 'auroc_test')}", tuned,
            cell(r, "pattern_recall"), cell(r, "non_pattern_recall"),
            pct(r["pred_pattern_share"]),
            "n/a" if g is None else " / ".join(f"{x:.3f}" for x in g),
            f"{r['params']:,}" if isinstance(r["params"], int) else str(r["params"]),
            "n/a" if r["sec_per_epoch"] is None else f"{r['sec_per_epoch']:.1f}",
            r["epochs"]]


def label(run, seed=None):
    name = {"EXP1": "EXP 1 (base, pattern_pemb)"}.get(run, run)
    return name if seed is None else f"{name}, seed {seed}"


# ---------------------------------------------------------------------- sections
def intro(quick) -> list:
    md = ["# PATTERN improve: class weights, K=3 heads, RWSE, RRWP, degree scaler", ""]
    if quick:
        md += ["**QUICK RUN (2 epochs per run): checks that everything runs. The numbers "
               "mean nothing.**", ""]
    md += ["**Reported metric: test weighted accuracy** (the benchmarking-gnns SBM metric: "
           "the mean of pattern and non-pattern recall over the whole split), from the "
           "model's own predictions (argmax). The best epoch of R1-R5 is chosen by **val "
           "weighted accuracy only**; test is evaluated once, on that epoch. (EXP 1, the "
           "base, chose by plain val accuracy, as vanilla_pemb did.)", "",
           "**Diagnostics**, for every run: AUROC (how well the pattern probability ranks "
           "pattern nodes above the others; it does not depend on any cutoff), the "
           "cutoff-tuned weighted accuracy (diagnostic: the cutoff with the best val "
           "weighted accuracy, applied unchanged to test; not a result to compare with "
           "papers), the predicted-pattern share, pattern / non-pattern recall (test) and "
           "the learned path gates (absolute values; their sign is arbitrary).", ""]
    return md


def config_section(cfg) -> list:
    md = ["## Runs", "", table(["run", "change", "adds"], [
        [r, f"({CHANGES[r][0]})", cfg["runs"][r]["change"]] for r in RUNS]), "",
        "Each run is the one before it plus its change. Training for all of them: up to "
        f"{cfg['runs']['R1']['args']['max_epochs']} epochs (cosine over "
        f"{cfg['runs']['R1']['args']['cosine_epochs']}), early stopping (patience "
        f"{cfg['runs']['R1']['args']['patience']}) not before epoch "
        f"{cfg['runs']['R1']['train']['min_epochs']}; everything else as EXP 1.", "",
        "Every option that differs from EXP 1:", "",
        table(["option", "EXP 1", *RUNS],
              [[f"`{o['option']}`", repr(o["EXP1"]), *[repr(o[r]) for r in RUNS]]
               for o in cfg["options"]]), ""]
    ch = cfg.get("checks")
    if not ch:
        return md + ["(Configuration checks skipped.)", ""]
    cw = ch["class_weight"]
    md += ["### Checks (CPU, before training)", "",
           f"- **Parameters** (budget {ch['param_budget']:,}): "
           + ", ".join(f"{r} {ch['params'][r]:,}" for r in RUNS) + ".",
           f"- **Class weights** from `--use_pos_weight` (metrics.compute_class_weights): "
           f"non-pattern **{cw['weights'][0]:.4f}**, pattern **{cw['weights'][1]:.4f}**. "
           f"They are inverse class frequencies over the training nodes "
           f"({cw['train_counts'][0]:,} non-pattern, {cw['train_counts'][1]:,} pattern; "
           f"pattern share {cw['train_pattern_share']:.4f}), w_c = N / (2 n_c), scaled to "
           f"mean 1 (expected {cw['inverse_frequency_mean_1'][0]:.4f} / "
           f"{cw['inverse_frequency_mean_1'][1]:.4f}). The loss is "
           f"{cw['reduction']}, so only their ratio matters "
           f"({cw['weights'][1] / cw['weights'][0]:.3f} = n_non-pattern / n_pattern). "
           f"benchmarking-gnns weights class c by (V - n_c) / V in each batch; with two "
           f"classes that is the same ratio, from each batch instead of the whole "
           f"training set.",
           ]
    h = ch["hops"]
    far = ", ".join(f"{s}: {len(v)} graph(s) {v}" for s, v in h["graphs"].items())
    md += [f"- **K=3 hop layout**: heads {h['hop_sets']} (0 = the node itself, None = "
           f"global). Graphs with pairs at distance 3 or more: {far}; {h['pairs']} such "
           f"ordered pairs. Only the global head(s) {h['global_heads']} see them: "
           f"**{h['only_global_heads_see_them']}**; every other pair is seen by exactly "
           f"the heads whose hop set holds its distance: "
           f"**{h['near_pairs_follow_the_layout']}**. Path embeddings cover "
           f"{h['path_levels']} levels (paths of up to {h['path_levels']} edges). "
           f"(In training, the random global-head augmentation of EXP 1 still turns a "
           f"head global now and then, as before.)", ""]
    return md


def stage_a(results, ref) -> tuple:
    rows = [row(label("EXP1", r["seed"]), r) for r in ref]
    if len(rows) > 1:
        rows.append(mean_row(label("EXP1") + ", mean", rows))
    r1 = [row(label("R1", s), results["R1", s]) for s in STAGE_A_SEEDS
          if ("R1", s) in results]
    rows += r1
    if len(r1) > 1:
        rows.append(mean_row("R1, mean", r1))
    md = ["## Stage A: R1 = EXP 1 + class-weighted loss + selection on weighted accuracy",
          "", table(HEAD, [md_row(r) for r in rows]), ""]
    return md, rows


def stage_b(results) -> tuple:
    rows = [row(label(r, 0), results[r, 0]) for r in RUNS if (r, 0) in results]
    md = ["## Stage B: one change at a time (seed 0)", "",
          table(HEAD, [md_row(r) for r in rows]), ""]
    return md, rows


def stage_c(results, best) -> tuple:
    if best is None:
        return [], []
    rows = [row(label(best, s), results[best, s]) for s in STAGE_C_SEEDS
            if (best, s) in results]
    if len(rows) > 1:
        rows.append(mean_row(f"{best}, mean", rows))
    md = [f"## Stage C: {best}, seeds {', '.join(map(str, STAGE_C_SEEDS))}", "",
          f"{best} has the highest val weighted accuracy of seed 0 among R1-R5 (test "
          f"played no part in the choice).", "", table(HEAD, [md_row(r) for r in rows]), ""]
    return md, rows


def noise_of(results) -> float:
    """Seed-to-seed yardstick: the largest test weighted-accuracy range among runs with
    two or more seeds (at least MIN_NOISE)."""
    spans = []
    for r in RUNS:
        v = [results[r, s]["test"]["weighted_acc"] for s in STAGE_C_SEEDS
             if (r, s) in results]
        if len(v) > 1:
            spans.append(max(v) - min(v))
    return max(spans + [MIN_NOISE])


def changes_text(results, ref) -> list:
    md = ["## What each change added", ""]
    noise = noise_of(results)
    md += [f"Differences are compared with the seed-to-seed spread: the largest range of "
           f"test weighted accuracy between seeds of the same run, {noise:.4f} (at least "
           f"{MIN_NOISE}). Stage B has one seed per run, so a single step smaller than this "
           f"is not a clear change.", ""]

    def d(x, y, k):
        a, b = x.get(k), y.get(k)
        return None if a is None or b is None else a - b

    prev_name = "EXP 1"
    prev = None
    if ref:
        prev = {"test": {"weighted_acc": float(np.mean([r["test"]["weighted_acc"]
                                                        for r in ref]))},
                "diag": {k: float(np.mean([r["diag"][k] for r in ref]))
                         for k in ("auroc_test", "tuned_test_weighted_acc")
                         if all(r["diag"].get(k) is not None for r in ref)},
                "pred": float(np.mean([r["test"]["pred_pattern_share"] for r in ref]))}
        prev_name = "EXP 1 (mean of 2 seeds)"
    for r in RUNS:
        if (r, 0) not in results:
            md += [f"- **{r}** ({CHANGES[r][0]}): no result.", ""]
            continue
        x = results[r, 0]
        cur = {"test": x["test"], "diag": x.get("diag") or {},
               "pred": x["test"]["pred_pattern_share"]}
        if prev is None:
            prev, prev_name = cur, f"{r} seed 0"
            continue
        dw = cur["test"]["weighted_acc"] - prev["test"]["weighted_acc"]
        da = d(cur["diag"], prev["diag"], "auroc_test")
        dt = d(cur["diag"], prev["diag"], "tuned_test_weighted_acc")
        verdict = ("a clear gain" if dw > noise else "a clear loss" if dw < -noise
                   else "no clear change")
        md += [f"- **{r}** ({CHANGES[r][0]}, {CHANGES[r][1]}) vs {prev_name}: test weighted "
               f"accuracy {cur['test']['weighted_acc']:.4f} ({dw:+.4f}, {verdict}); AUROC "
               + ("n/a" if da is None else f"{cur['diag']['auroc_test']:.4f} ({da:+.4f})")
               + "; cutoff-tuned weighted accuracy (diagnostic) "
               + ("n/a" if dt is None else
                  f"{cur['diag']['tuned_test_weighted_acc']:.4f} ({dt:+.4f})")
               + f"; predicted pattern share {pct(prev['pred'])} -> {pct(cur['pred'])}."
               + (" A gain in weighted accuracy with no gain in AUROC moves the cutoff, "
                  "not the ranking." if da is not None and dw > noise and da <= 0.0005
                  else ""), ""]
        prev, prev_name = cur, f"{r} seed 0"
    return md


def final_text(c_rows, best) -> list:
    if not c_rows:
        return []
    m = c_rows[-1] if c_rows[-1].get("sd") is not None else c_rows[0]
    sd = (m.get("sd") or {}).get("test_weighted_acc")
    n = len([r for r in c_rows if r.get("sd") is None])
    pub = {p[0]: p for p in PUBLISHED}
    rows = [[f"**{best} (this work, {n} seed{'s' if n > 1 else ''})**",
             f"**{100 * m['test_weighted_acc']:.2f}" + (f" ± {100 * sd:.2f}**" if sd
                                                      else "**"), "this report"]]
    rows += [[k, f"{pub[k][1]:.2f} ± {pub[k][2]:.2f}", pub[k][3]] for k in COMPARE
             if k in pub]
    return ["## Final: test weighted accuracy vs published results (%)", "",
            table(["model", "PATTERN test weighted accuracy", "source"], rows), "",
            "Published numbers are as printed in the papers (mean ± s.d. over their "
            "seeds); ours is the mean ± s.d. over Stage C's seeds, from the model's own "
            "predictions, best epoch by val weighted accuracy.", ""]


def build(out: str, stage: str, quick: bool) -> tuple:
    cfg = C.read_json(os.path.join(out, "config.json"))
    results = load_runs(out)
    ref = exp1_reference()
    md = intro(quick)
    a_md, a_rows = stage_a(results, ref)
    md += a_md
    rows = list(a_rows)
    if stage == "A":
        r1 = [results["R1", s] for s in STAGE_A_SEEDS if ("R1", s) in results]
        if r1 and ref:
            m1 = np.mean([r["test"]["weighted_acc"] for r in r1])
            m0 = np.mean([r["test"]["weighted_acc"] for r in ref])
            md += [f"R1 vs EXP 1, test weighted accuracy (mean of 2 seeds): {m1:.4f} vs "
                   f"{m0:.4f} ({m1 - m0:+.4f}). Stages B and C are still running.", ""]
    else:
        b_md, b_rows = stage_b(results)
        best = choose(results)
        c_md, c_rows = stage_c(results, best)
        md += b_md + c_md + changes_text(results, ref) + final_text(c_rows, best)
        rows += b_rows + c_rows
    hours = sum(r["train_time_s"] for r in results.values()) / 3600
    md += [f"GPU time used: {hours:.2f} GPU-hours (budget {BUDGET_H}). Stopping: "
           + "; ".join(f"{k[0]} s{k[1]}: {v['epochs_run']} epochs, best {v['best_epoch']}, "
                       f"{v['stopped_by'].replace('_', ' ')}"
                       for k, v in sorted(results.items())) + ".", "",
           "sec/epoch: one pass over train and val plus one test evaluation; the runs "
           "shared GPUs with other jobs, so compare it only roughly.", ""]
    md += config_section(cfg)
    return "\n".join(md), rows


def write_csv(path, rows):
    cols = ["run", "seeds", *KEYS, "cutoff", "path_gates_abs", "params", "sec_per_epoch",
            "best_epoch_of_epochs"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols + [f"{k}_sd" for k in KEYS])
        for r in rows:
            sd = r.get("sd") or {}
            w.writerow([r["run"], r["seeds"], *["" if r[k] is None else r[k] for k in KEYS],
                        "" if r.get("cutoff") is None else f"{r['cutoff']:.4f}",
                        " ".join(f"{x:.4f}" for x in r["gates_abs"] or []), r["params"],
                        f"{r['sec_per_epoch']:.2f}", r["epochs"]]
                       + ["" if sd.get(k) is None else sd[k] for k in KEYS])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--stage", choices=["A", "all"], default="all")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--choose", action="store_true")
    a = p.parse_args()
    if a.choose:
        best = choose(load_runs(a.out))
        if best is None:
            print("no Stage B results", file=sys.stderr)
            return 1
        print(best)
        return 0
    md, rows = build(a.out, a.stage, a.quick)
    name = "REPORT_stageA.md" if a.stage == "A" else "REPORT.md"
    with open(os.path.join(a.out, name), "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    write_csv(os.path.join(a.out, "results_stageA.csv" if a.stage == "A"
                           else "results.csv"), rows)
    print(f"report: {os.path.join(a.out, name)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
