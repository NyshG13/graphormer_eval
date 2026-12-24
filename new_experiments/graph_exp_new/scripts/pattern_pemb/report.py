"""REPORT.md and results.csv for pattern_pemb.

    python scripts/pattern_pemb/report.py --out results/pattern_pemb \
        --exp3 results/pattern_eval/results.json [--quick]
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
from scripts.pattern_pemb.config import EXPS  # noqa: E402
from scripts.pattern_pemb.diag import abs_gates, diagnostics  # noqa: E402

SEEDS = (0, 1)
NAMES = {"EXP1": "EXP 1: corrected path embeddings",
         "EXP2": "EXP 2: corrected path embeddings + MERW"}
MIN_NOISE = 0.002     # differences smaller than this are never called a change


def f4(x):
    return "n/a" if x is None else f"{x:.4f}"


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def gate_text(g):
    if g is None:
        return "n/a"
    return " / ".join(f"{x:+.3f}" for x in g) if isinstance(g, list) else f"{g:+.3f}"


DIAG = ("auroc_val", "auroc_test", "tuned_val_weighted_acc", "tuned_test_weighted_acc")


def row(name, seeds, val, test, path_gates, merw_gate, params, sec, diag=None):
    diag = diag or {}
    out = {"run": name, "seeds": seeds, "val_acc": val["acc"],
           "test_acc": test["acc"], "val_weighted_acc": val["weighted_acc"],
           "test_weighted_acc": test["weighted_acc"],
           "pattern_recall": test["acc_pattern"],
           "non_pattern_recall": test["acc_non_pattern"],
           "pred_pattern_share": test["pred_pattern_share"],
           "path_gates": path_gates, "path_gates_abs": abs_gates(path_gates),
           "merw_gate": merw_gate, "params": params, "sec_per_epoch": sec,
           "cutoff": diag.get("cutoff")}
    out.update({k: diag.get(k) for k in DIAG})
    return out


KEYS = ("val_acc", "test_acc", "val_weighted_acc", "test_weighted_acc",
        "pattern_recall", "non_pattern_recall", "pred_pattern_share") + DIAG


def mean_row(name, runs):
    out = {"run": name, "seeds": ",".join(str(r["seeds"]) for r in runs), "sd": {}}
    for k in KEYS:
        v = [r[k] for r in runs]
        if any(x is None for x in v):
            out[k], out["sd"][k] = None, None
            continue
        out[k] = float(np.mean(v))
        out["sd"][k] = float(np.std(v, ddof=1)) if len(v) > 1 else None
        out.setdefault("range", {})[k] = float(max(v) - min(v))
    # A gate's sign is arbitrary (the weights it scales can flip with it): the mean
    # over seeds is a mean of absolute values, not of signed gates.
    pg = [r["path_gates_abs"] for r in runs if r["path_gates_abs"]]
    out["path_gates"] = None
    out["path_gates_abs"] = [float(x) for x in np.mean(pg, 0)] if pg else None
    out["cutoff"] = None
    mg = [r["merw_gate"] for r in runs if r["merw_gate"] is not None]
    out["merw_gate"] = float(np.mean(mg)) if mg else None
    out["params"] = runs[0]["params"]
    out["sec_per_epoch"] = float(np.mean([r["sec_per_epoch"] for r in runs]))
    return out


def cell(r, k):
    sd = (r.get("sd") or {}).get(k)
    return f4(r[k]) + (f" ± {sd:.4f}" if sd is not None else "")


def gates_cell(r):
    if r.get("sd") is not None:                      # mean row: mean |gate|
        g = r.get("path_gates_abs")
        return "n/a" if g is None else "\\|g\\| " + " / ".join(f"{x:.3f}" for x in g)
    return gate_text(r["path_gates"])


def tuned_cell(r):
    t = f"{cell(r, 'tuned_val_weighted_acc')} / {cell(r, 'tuned_test_weighted_acc')}"
    return t + (f" (cutoff {r['cutoff']:.3f})" if r.get("cutoff") is not None else "")


def md_row(r, bold=False):
    b = "**" if bold else ""
    return [f"{b}{r['run']}{b}", r["seeds"],
            f"{cell(r, 'val_acc')} / {cell(r, 'test_acc')}",
            f"{b}{cell(r, 'val_weighted_acc')} / {cell(r, 'test_weighted_acc')}{b}",
            f"{cell(r, 'auroc_val')} / {cell(r, 'auroc_test')}", tuned_cell(r),
            cell(r, "pattern_recall"), cell(r, "non_pattern_recall"),
            pct(r["pred_pattern_share"]), gates_cell(r),
            gate_text(r["merw_gate"]),
            r["params"] if isinstance(r["params"], str) else f"{r['params'] / 1e6:.3f}M",
            "n/a" if r["sec_per_epoch"] is None else f"{r['sec_per_epoch']:.1f}"]


def diag_text(x, y, xn, yn) -> str:
    """One sentence comparing the two runs' diagnostics (empty if one lacks them)."""
    if x.get("auroc_test") is None or y.get("auroc_test") is None:
        return ""
    return (f" Diagnostics (test): AUROC {xn} {x['auroc_test']:.4f} vs {yn} "
            f"{y['auroc_test']:.4f} ({x['auroc_test'] - y['auroc_test']:+.4f}); "
            f"cutoff-tuned weighted accuracy {x['tuned_test_weighted_acc']:.4f} vs "
            f"{y['tuned_test_weighted_acc']:.4f} "
            f"({x['tuned_test_weighted_acc'] - y['tuned_test_weighted_acc']:+.4f}).")


def compare(x, y, noise, metric="test_weighted_acc"):
    d = x[metric] - y[metric]
    if abs(d) <= noise:
        return d, "no clear difference"
    return d, "higher" if d > 0 else "lower"


def load(out):
    runs = {e: [] for e in EXPS}
    for e in EXPS:
        for s in SEEDS:
            p = os.path.join(out, "train", f"{e}_s{s}.json")
            if os.path.exists(p):
                runs[e].append(C.read_json(p))
    return runs


def build(out: str, exp3_path: str, quick: bool) -> tuple:
    van = C.read_json(os.path.join(out, "vanilla_pemb.json"))
    cfg = C.read_json(os.path.join(out, "config.json"))
    e3 = {r["name"]: r for r in C.read_json(exp3_path)["runs"]}["EXP 3"]
    facts3 = van.get("exp3") or {}
    runs = load(out)
    pred = os.path.join(out, "pred")

    rows = [row("EXP 3 (MERW only, pattern_eval)", e3["args"].get("seed", 0),
                e3["eval"]["val"], e3["eval"]["test"], None,
                (facts3.get("gates") or {}).get("merw"), e3["n_params"],
                facts3.get("sec_per_epoch"), diagnostics(os.path.join(pred, "EXP3"))),
            row("vanilla_pemb (old path embeddings)", van["seed"], van["eval"]["val"],
                van["eval"]["test"], van["gates"]["path"], van["gates"]["merw"],
                van["n_params"], van["sec_per_epoch"],
                diagnostics(os.path.join(pred, "vanilla_pemb")))]
    groups = {}
    for e in EXPS:
        per = [row(f"{NAMES[e]}, seed {r['seed']}", r["seed"], r["val"], r["test"],
                   r["gates"]["path"], r["gates"]["merw"], r["n_params"],
                   r["sec_per_epoch"], diagnostics(os.path.join(pred, f"{e}_s{r['seed']}")))
               for r in runs[e]]
        rows += per
        if per:
            groups[e] = mean_row(f"{NAMES[e]}, mean", per)
            if len(per) > 1:
                rows.append(groups[e])
    by = {"EXP3": rows[0], "vanilla": rows[1], **groups}

    md = ["# PATTERN: corrected path embeddings, with and without MERW", ""]
    if quick:
        md += ["**QUICK RUN (2 epochs, seed 0): checks that everything runs. The "
               "numbers mean nothing.**", ""]
    md += ["**Weighted accuracy** is the benchmarking-gnns SBM metric: the mean of the "
           "pattern and non-pattern recall, over the whole split, from the model's own "
           "predictions (argmax, i.e. pattern probability above 0.5). It is the reported "
           "metric. **Plain accuracy** is the share of all nodes that are right (what the "
           "logs report and what the best epoch is selected on). Recall and "
           "predicted-pattern share are on test.", "",
           "Two **diagnostics** that do not depend on the 0.5 cutoff: **AUROC**, how "
           "well the pattern probability ranks pattern nodes above the others (1 = "
           "perfectly, 0.5 = chance); and the **cutoff-tuned weighted accuracy "
           "(diagnostic)**: the cutoff on the pattern probability with the highest "
           "weighted accuracy on val, applied unchanged to test. It is not a result "
           "to compare with published numbers; it shows how much of a weighted-accuracy "
           "difference is only where the cutoff falls.", "", "## Results", ""]
    head = ["run", "seed(s)", "plain acc (val / test)", "weighted acc (val / test)",
            "AUROC (val / test)", "cutoff-tuned weighted acc, diagnostic (val / test)",
            "pattern recall", "non-pattern recall", "predicted pattern",
            "path gates (layer 1…4)", "MERW gate", "params", "sec/epoch"]
    md += [table(head, [md_row(r, bold=r.get("sd") is not None) for r in rows]), ""]
    true_share = van["eval"]["test"]["true_pattern_share"]
    md += [f"{pct(true_share)} of test nodes are pattern nodes. Mean rows: mean ± "
           f"standard deviation over the seeds; their path gates are the mean of the "
           f"absolute values (\\|g\\|), because a gate's sign is arbitrary: the weights "
           f"it scales can flip sign with it, so signed gates of two seeds can cancel. "
           f"EXP 1 and EXP 2 use the best val epoch "
           f"(plain accuracy) and evaluate test once on it. EXP 3 and vanilla_pemb are "
           f"single earlier runs, evaluated again from their checkpoints"
           + ("" if any(r["auroc_test"] is not None for r in rows[:2]) else
              " (their probabilities were not saved, so they have no diagnostics)")
           + ".", "",
           "**sec/epoch** is one pass over train, val and test. Compare it only between "
           "EXP 1 and EXP 2, which ran with the same code at the same time. EXP 3's and "
           "vanilla_pemb's come from their old logs: older code, run at another time on "
           "a GPU shared with other jobs. A smaller number for EXP 1 than for "
           "vanilla_pemb does not show that the current code is faster.", ""]
    hours = sum(r["train_time_s"] for e in EXPS for r in runs[e]) / 3600
    md += [f"GPU time used by EXP 1 and EXP 2: {hours:.2f} GPU-hours (budget 8).", ""]
    stopped = [f"{r['name']} s{r['seed']}: {r['epochs_run']} epochs, best "
               f"{r['best_epoch']}, stopped by {r['stopped_by'].replace('_', ' ')}"
               for e in EXPS for r in runs[e]]
    if stopped:
        md += ["Epochs: " + "; ".join(stopped) + ".", ""]
    missing = [f"{e} seed {s}" for e in EXPS for s in SEEDS
               if not any(r["seed"] == s for r in runs[e])]
    if missing and not quick:
        md += [f"**Missing runs: {', '.join(missing)}.**", ""]

    md += conclusions(by, runs, quick)
    md += free_check(van)
    md += configuration(cfg)
    md += ["## Published PATTERN results (test, weighted accuracy, %)", "",
           table(["model", "PATTERN", "source"],
                 [[n, f"{v:.3f} ± {s:.3f}", src] for n, v, s, src in PUBLISHED]), ""]
    return "\n".join(md), rows


def conclusions(by, runs, quick) -> list:
    md = ["## Conclusions", ""]
    if "EXP1" not in by:
        return md + ["EXP 1 has no result yet.", ""]
    spread = [g["range"]["test_weighted_acc"] for k, g in by.items()
              if k in EXPS and "range" in g and len(runs[k]) > 1]
    noise = max(spread + [MIN_NOISE])
    md += [f"A difference counts only if it is larger than the seed-to-seed spread: "
           f"the largest gap between two seeds of the same experiment, "
           f"{noise:.4f} weighted accuracy (at least {MIN_NOISE}). With two seeds this "
           f"is a rough yardstick.", ""]
    if quick:
        md += ["(Quick run: the sentences below are generated, but mean nothing.)", ""]
    e1, van, e3 = by["EXP1"], by["vanilla"], by["EXP3"]

    def num(x, k="test_weighted_acc"):
        return f"{x[k]:.4f}"
    d, w = compare(e1, van, noise)
    dp, wp = compare(e1, van, noise, "test_acc")
    md += [f"**(a) Did the path-embedding fix change the results?** "
           + ({"no clear difference": "No clear change.",
               "higher": "Yes, it improved them.",
               "lower": "Yes, it made them worse."}[w])
           + f" EXP 1 (corrected) has test weighted accuracy {num(e1)}; vanilla_pemb "
           f"(old code, one run) has {num(van)} ({d:+.4f}). Plain test accuracy: "
           f"{num(e1, 'test_acc')} vs {num(van, 'test_acc')} ({dp:+.4f}, {wp}). The two "
           f"differ in the path-embedding code and in no other part of the model (see "
           f"*Is EXP 1 vanilla_pemb's configuration?*), but vanilla_pemb is a single "
           f"seed, so a difference this size can also be the seed."
           + diag_text(e1, van, "EXP 1", "vanilla_pemb"), ""]
    d, w = compare(e1, e3, noise)
    md += [f"**(b) Do corrected path embeddings beat EXP 3 on weighted accuracy?** "
           + {"higher": "Yes.", "lower": "No, they are worse.",
              "no clear difference": "No clear difference."}[w]
           + f" EXP 1 {num(e1)} vs EXP 3 {num(e3)} on test ({d:+.4f}); val "
           f"{num(e1, 'val_weighted_acc')} vs {num(e3, 'val_weighted_acc')}. Pattern "
           f"recall {e1['pattern_recall']:.3f} vs {e3['pattern_recall']:.3f}."
           + diag_text(e1, e3, "EXP 1", "EXP 3"), ""]
    if "EXP2" in by:
        e2 = by["EXP2"]
        d, w = compare(e2, e1, noise)
        g = e2["merw_gate"]
        md += [f"**(c) Does MERW add anything on top of path embeddings?** "
               + {"higher": "Yes.", "lower": "No; with MERW it is worse.",
                  "no clear difference": "No clear gain."}[w]
               + f" EXP 2 {num(e2)} vs EXP 1 {num(e1)} on test ({d:+.4f}); val "
               f"{num(e2, 'val_weighted_acc')} vs {num(e1, 'val_weighted_acc')}. The "
               f"MERW gate ended at {gate_text(g)} (EXP 3's: "
               f"{gate_text(e3['merw_gate'])}); a gate far from 0 means MERW reaches "
               f"the model, not that it helps." + diag_text(e2, e1, "EXP 2", "EXP 1"), ""]
    md += base_choice(by, noise)
    return md


def base_choice(by, noise) -> list:
    """The base by val weighted accuracy (test is not used to choose)."""
    cands = [k for k in ("EXP1", "EXP2", "EXP3") if k in by]
    best = max(cands, key=lambda k: by[k]["val_weighted_acc"])
    pick, why = best, "it has the highest val weighted accuracy"
    if best == "EXP2" and by["EXP2"]["val_weighted_acc"] - by["EXP1"][
            "val_weighted_acc"] <= noise:
        pick, why = "EXP1", ("EXP 2 is ahead on val by no more than the seed spread, "
                             "so the simpler model without MERW")
    label = {"EXP1": "EXP 1 (corrected path embeddings, no MERW)",
             "EXP2": "EXP 2 (corrected path embeddings + MERW)",
             "EXP3": "EXP 3 (MERW only)"}
    vals = ", ".join(f"{label[k].split(' (')[0]} {by[k]['val_weighted_acc']:.4f}"
                     for k in cands)
    return [f"**(d) Which run should be the base for the next experiment?** "
            f"{label[pick]}: {why} (val weighted accuracy: {vals}). The choice uses "
            f"val only; test played no part. All of them select epochs on plain "
            f"accuracy with an unweighted loss, which is what keeps pattern recall low.",
            ""]


def free_check(van) -> list:
    md = ["## The free check: vanilla_pemb's own checkpoint", "",
          f"- Log: `{van['log']}`", f"- Checkpoint: `{van['checkpoint']}` "
          f"({van['checkpoint_check']})",
          f"- Model code: {van['model_code']}"]
    md += [f"  - also tried: {t}" for t in van.get("model_code_tried", [])]
    md += [f"- Reproduces the log: **{van['reproduces']}** (logged val / test "
           f"{van['best_logged'][1]:.4f} / {van['best_logged'][2]:.4f}, evaluated "
           f"{van['eval']['val']['acc']:.4f} / {van['eval']['test']['acc']:.4f}; best "
           f"epoch {van['best_logged'][0]} of {van['epochs_logged']})",
           f"- Learned path gates (layer 1…4): {gate_text(van['gates']['path'])}", ""]
    rows = []
    for s in ("train", "val", "test"):
        e = van["eval"][s]
        rows.append([s, f"{e['nodes']:,}", f4(e["acc"]), f4(e["weighted_acc"]),
                     f4(e["acc_pattern"]), f4(e["acc_non_pattern"]),
                     pct(e["pred_pattern_share"]), pct(e["true_pattern_share"])])
    md += [table(["split", "nodes", "plain acc", "weighted acc", "pattern recall",
                  "non-pattern recall", "predicted pattern", "true pattern"], rows), ""]
    return md


def configuration(cfg) -> list:
    md = ["## Is EXP 1 vanilla_pemb's configuration?", ""]
    ch = cfg.get("check")
    if ch:
        md += [f"The run script built vanilla_pemb's own model (its revision) and EXP 1's "
               f"model (current code), copied the {ch['shared_tensors']} weight tensors "
               f"they share, and compared their outputs on {ch['batches']} val batches. "
               f"The path gates start at 0, so the path embedder, the only part that "
               f"differs, does not reach the output yet. Largest logit difference: "
               f"{ch['max_logit_diff']['eval']:.1e} in eval mode, "
               f"{ch['max_logit_diff']['train']:.1e} in train mode (dropout and random "
               f"global heads drawn from the same seed). So every other part of the "
               f"model is the same, including the heads.", "",
               f"- Path embedder, only in the old code: "
               f"{', '.join(f'`{k}`' for k in ch['path_embedder_old_only']) or 'none'}",
               f"- Path embedder, only in the corrected code: "
               f"{', '.join(f'`{k}`' for k in ch['path_embedder_new_only']) or 'none'}",
               f"- Parameters: vanilla_pemb {ch['params']['vanilla_pemb']:,}, EXP 1 "
               f"{ch['params']['EXP1']:,}"
               + ("; the path embedder's edge encoder is now 1 input wide (PATTERN's "
                  "edge_feat_dim since 9a663b3) instead of hidden_dim wide. PATTERN has "
                  "no edge features, so neither version uses it."
                  if "path_embedder.edge_enc.proj.weight" in ch["path_embedder_old_only"]
                  else ""),
               "- Weight decay no longer applied (6e95f62 added `_emb.` to the no-decay "
               "names): " + (", ".join(f"`{k}`" for k in ch["weight_decay_changed"])
                             or "none"), ""]
    hv, he = cfg["heads"]["vanilla_pemb"], cfg["heads"]["EXP1"]
    md += [f"Heads (hop sets; None = global): vanilla_pemb's code {hv}; EXP 1 {he}.", "",
           "What still differs from vanilla_pemb, apart from the path embedder:",
           "- The old script also ran a ReduceLROnPlateau scheduler. The per-step cosine "
           "overwrote its learning rate at the next step, so a cut lasted one batch. "
           "That is left out.",
           "- Test is evaluated once at the end, not every epoch. Test never influenced "
           "the old run either (selection is on val).",
           "- Initial weights differ even with the same seed, because the corrected path "
           "embedder has other parameters.", "",
           "Every option (EXP 2 differs only in the MERW rows):", ""]
    rows = [[f"`{r['option']}`", repr(r["EXP1"]), repr(r["EXP2"]),
             repr(r["vanilla_pemb"]), r["source"]] for r in cfg["options"]]
    md += [table(["option", "EXP 1", "EXP 2", "vanilla_pemb", "why"], rows), ""]
    return md


def write_csv(path, rows):
    """path_gates: signed, per run (empty on mean rows); path_gates_abs: |gate| per
    run, mean of |gate| on mean rows. cutoff: the val-chosen cutoff (diagnostic)."""
    cols = ["run", "seeds", *KEYS, "cutoff", "path_gates", "path_gates_abs",
            "merw_gate", "params", "sec_per_epoch"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols + [f"{k}_sd" for k in KEYS])
        for r in rows:
            sd = r.get("sd") or {}
            w.writerow([r["run"], r["seeds"],
                        *["" if r[k] is None else r[k] for k in KEYS],
                        "" if r.get("cutoff") is None else f"{r['cutoff']:.4f}",
                        " ".join(f"{x:.4f}" for x in r["path_gates"] or []),
                        " ".join(f"{x:.4f}" for x in r["path_gates_abs"] or []),
                        "" if r["merw_gate"] is None else f"{r['merw_gate']:.4f}",
                        r["params"], "" if r["sec_per_epoch"] is None else
                        f"{r['sec_per_epoch']:.2f}"] + [sd.get(k, "") for k in KEYS])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--exp3", required=True)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    md, rows = build(a.out, a.exp3, a.quick)
    with open(os.path.join(a.out, "REPORT.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    write_csv(os.path.join(a.out, "results.csv"), rows)
    print(f"report: {os.path.join(a.out, 'REPORT.md')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
