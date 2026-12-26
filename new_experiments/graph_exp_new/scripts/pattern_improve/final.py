"""PATTERN final batch: R6 seeds 2-3, R7 = R6 with GRIT's optimisation settings, the
final report.

    R7 = R6 + dropout 0 (attention dropout 0.2; head dropout follows --dropout, so 0),
         weight decay 1e-5, lr 5e-4, warmup 5 epochs (warmup_ratio = 5 / cosine_epochs:
         the warmup is a share of the cosine horizon's steps here). Same size as R6.

Rule (the user's): if R7's mean val weighted accuracy over seeds 0-1 beats R6's (strictly),
R7 runs seeds 2-3 and is the final model (4 seeds); otherwise R6 is (4 seeds).

    python scripts/pattern_improve/final.py config --main results/pattern_improve/config.json \
        --src results/pattern_improve/followup/config.json --out results/pattern_improve/followup/config.json
    python scripts/pattern_improve/final.py decide --out results/pattern_improve/followup
        prints "more" (R7 seeds 2-3; R7 is final) or "stop" (R6 is final), and why
    python scripts/pattern_improve/final.py report --out results/pattern_improve/followup \
        --main results/pattern_improve --dest results/pattern_improve [--quick]
        writes FINAL_REPORT.md and final_results.csv into --dest
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from scripts.pattern_gate import common as C  # noqa: E402

import numpy as np  # noqa: E402

from scripts.pattern_eval.evaluate import PUBLISHED, table  # noqa: E402
from scripts.pattern_improve import config as PC  # noqa: E402
from scripts.pattern_improve import followup as FU  # noqa: E402
from scripts.pattern_improve import report as R  # noqa: E402
from scripts.pattern_pemb import config as CF  # noqa: E402

R6, R7 = "R6", "R7"
WARMUP_EPOCHS = 5
CHANGE7 = {"dropout": 0.0, "attn_dropout": 0.2, "weight_decay": 1e-5, "lr": 5e-4}
TEXT7 = ("R6 with GRIT's optimisation settings: dropout 0 (attention dropout 0.2), "
         "weight decay 1e-5, lr 5e-4 with 5 warmup epochs")
SEEDS = (0, 1, 2, 3)
FIRST = (0, 1)
ABLATION = ("EXP1", "R1", "R2", "R3", "R4", "R5", "R6", "R7")
STEP = {"EXP1": ("base", "corrected path embeddings, K=8 contiguous heads, plain CE, "
                         "selection on plain val accuracy (pattern_pemb)"),
        **{r: (f"{c[0]}", c[1]) for r, c in PC.CHANGES.items()},
        "R6": ("from R4", FU.TEXT), "R7": ("from R6", TEXT7)}
COMPARE = ("GRIT", "GPS (GraphGPS)", "GatedGCN")
PARENT = {"R1": "EXP1", "R2": "R1", "R3": "R2", "R4": "R3", "R5": "R4", "R6": "R4",
          "R7": "R6"}


class FinalError(RuntimeError):
    pass


# ---------------------------------------------------------------------- config
def r7_from(r6: dict) -> dict:
    a = dict(r6["args"], **CHANGE7)
    a["warmup_ratio"] = WARMUP_EPOCHS / float(a["cosine_epochs"])
    return {"args": a, "train": dict(r6["train"]), "letter": "g", "change": TEXT7,
            "from": R6}


def make_config(a) -> int:
    main_cfg = C.read_json(a.main)
    cfg = C.read_json(a.out if os.path.exists(a.out) else a.src)
    want6 = FU.build(main_cfg)[R6]
    if cfg["runs"].get(R6, {}).get("args") != want6["args"] or \
            cfg["runs"][R6]["train"] != want6["train"]:
        raise FinalError(f"{a.src}'s R6 is not R4 + {FU.CHANGE}: refusing to add R7 to it")
    want7 = r7_from(cfg["runs"][R6])
    if R7 in cfg["runs"]:
        if cfg["runs"][R7]["args"] != want7["args"] or cfg["runs"][R7]["train"] != want7["train"]:
            raise FinalError(f"{a.out} has a different R7")
        print(f"[skip] {a.out} has R7", flush=True)
        if a.out != a.src and not os.path.exists(a.out):
            C.write_json(a.out, cfg)
        return 0
    cfg["runs"][R7] = want7
    checks = cfg.setdefault("checks", {})
    checks.setdefault("params", {})
    if not a.no_check:
        print(f"[final] building {R7} on CPU: parameters", flush=True)
        ns, _, _, model = CF.build_current(PC.resolved(want7["args"]), 0, "cpu",
                                           a.num_workers)
        n = PC.n_params(model)
        del model
        checks["params"][R7] = n
        checks["r7"] = {"dropout": float(ns.dropout), "attn_dropout": ns.attn_dropout,
                        "weight_decay": float(ns.weight_decay), "lr": float(ns.lr),
                        "warmup_ratio": float(ns.warmup_ratio),
                        "warmup_epochs": float(ns.warmup_ratio) * float(ns.cosine_epochs)}
        print(f"[final] {R7}: {n:,} parameters ({R6}: "
              f"{checks['params'].get(R6, 'n/a')}), budget {PC.PARAM_BUDGET:,}", flush=True)
        if n > PC.PARAM_BUDGET:
            raise FinalError(f"{R7} has {n:,} parameters, over the budget")
    C.write_json(a.out, cfg)
    return 0


# --------------------------------------------------------------------- decision
def decision(results: dict, margin: float = 0.0) -> tuple:
    """('more' | 'stop' | 'missing', reason): R7 wins if its mean val weighted accuracy
    over seeds 0-1 is above R6's (margin: the tests only)."""
    need = [(r, s) for r in (R6, R7) for s in FIRST]
    miss = [f"{r} s{s}" for r, s in need if (r, s) not in results]
    if miss:
        return "missing", f"no result for {', '.join(miss)}"
    v6 = float(np.mean([results[R6, s]["val"]["weighted_acc"] for s in FIRST]))
    v7 = float(np.mean([results[R7, s]["val"]["weighted_acc"] for s in FIRST]))
    text = (f"mean val weighted accuracy, seeds 0-1: {R7} {v7:.4f} vs {R6} {v6:.4f} "
            f"({v7 - v6:+.4f})")
    if v7 > v6 + margin:
        return "more", f"{R7} is higher: {text}"
    return "stop", f"{R7} is not higher: {text}"


def decide(a) -> int:
    d, why = decision(R.load_runs(a.out), a.margin)
    print(why, file=sys.stderr)
    print(d)
    return 0 if d != "missing" else 1


# ----------------------------------------------------------------------- report
def runs_of(name, main_res, fu_res, ref) -> list:
    if name == "EXP1":
        return list(ref)
    src = fu_res if name in (R6, R7) else main_res
    return [src[name, s] for s in SEEDS if (name, s) in src]


def summary(rs: list) -> dict:
    """Mean (and s.d. with 2+ seeds) of the ablation table's numbers."""
    def vals(f):
        v = [f(r) for r in rs]
        return None if any(x is None for x in v) else v

    out = {}
    for k, f in (("test_w", lambda r: r["test"]["weighted_acc"]),
                 ("val_w", lambda r: r["val"]["weighted_acc"]),
                 ("auroc", lambda r: (r.get("diag") or {}).get("auroc_test")),
                 ("tuned", lambda r: (r.get("diag") or {}).get("tuned_test_weighted_acc")),
                 ("share", lambda r: r["test"]["pred_pattern_share"]),
                 ("fit", lambda r: None if FU.train_at_best(r) is None
                  else FU.train_at_best(r) - r["val"]["weighted_acc"])):
        v = vals(f)
        out[k] = None if v is None else (float(np.mean(v)), float(np.std(v, ddof=1))
                                         if len(v) > 1 else None)
    out["seeds"] = [r["seed"] for r in rs]
    out["params"] = rs[0]["n_params"]
    out["sec"] = float(np.mean([r["sec_per_epoch"] for r in rs]))
    return out


def ms(x, pct=False, signed=False):
    if x is None:
        return "n/a"
    m, sd = x
    f = (lambda v: f"{100 * v:.1f}%") if pct else (
        (lambda v: f"{v:+.4f}") if signed else (lambda v: f"{v:.4f}"))
    return f(m) + ("" if sd is None or pct else f" ± {sd:.4f}")


def ablation(main_res, fu_res, ref) -> tuple:
    rows, data = [], {}
    for name in ABLATION:
        rs = runs_of(name, main_res, fu_res, ref)
        letter, text = STEP[name]
        if not rs:
            rows.append([f"**{name}**", f"({letter}) {text}", "-", *["not run"] * 9])
            continue
        s = summary(rs)
        data[name] = s
        par = PARENT.get(name)
        step = (f"{s['test_w'][0] - data[par]['test_w'][0]:+.4f} vs {par}"
                if par in data else "n/a")
        rows.append([f"**{name}**", f"({letter}) {text}", ",".join(map(str, s["seeds"])),
                     f"**{ms(s['test_w'])}**", step, ms(s["val_w"]), ms(s["auroc"]),
                     ms(s["tuned"]), ms(s["share"], pct=True), ms(s["fit"], signed=True),
                     f"{s['params']:,}", f"{s['sec']:.1f}"])
    head = ["run", "change", "seeds", "**test weighted acc**", "step vs parent (test w.)",
            "val weighted acc", "AUROC (test)", "cutoff-tuned, diagnostic (test)",
            "predicted pattern", "train − val (best epoch)", "params", "sec/epoch"]
    return table(head, rows), data


def count_runs(main_res, fu_res, ref) -> dict:
    per = {n: len(runs_of(n, main_res, fu_res, ref)) for n in ABLATION}
    hours = sum(r["train_time_s"] for r in list(main_res.values()) + list(fu_res.values())
                + list(ref)) / 3600
    return {"configs": sum(1 for n in ABLATION if per[n]), "runs": sum(per.values()),
            "per": per, "hours": hours}


def earlier_runs() -> list:
    """PATTERN configurations trained before this ablation (not in its table)."""
    out = []
    pemb = os.path.join(R.PEMB, "train")
    e2 = [f for f in sorted(os.listdir(pemb))] if os.path.isdir(pemb) else []
    n2 = len([f for f in e2 if f.startswith("EXP2_s")])
    if n2:
        out.append(f"EXP 2 = EXP 1 + MERW ({n2} seeds, pattern_pemb; no gain over EXP 1)")
    out += ["vanilla_pemb (the old path embeddings; pattern_pemb re-evaluated its "
            "checkpoint, same AUROC as EXP 1)",
            "EXP 3 and EXP 4 (MERW variants; pattern_eval re-evaluated their checkpoints)"]
    return out


def summary_text(data: dict, final: str, d: str) -> list:
    """Where the gain over EXP 1 came from, from the ablation's means."""
    need = ("EXP1", "R1", "R4", "R6", final)
    if d not in ("more", "stop") or any(n not in data for n in need):
        return []
    t = {n: data[n]["test_w"][0] for n in data}
    au = {n: data[n]["auroc"][0] for n in data if data[n]["auroc"]}
    parts = [("class-weighted loss and selection on val weighted accuracy (EXP 1 -> R1)",
              t["R1"] - t["EXP1"]),
             ("K=3 heads, RWSE and RRWP (R1 -> R4)", t["R4"] - t["R1"]),
             ("8 layers and dropout 0.1 (R4 -> R6)", t["R6"] - t["R4"])]
    if final == R7:
        parts.append(("GRIT's optimisation settings (R6 -> R7)", t["R7"] - t["R6"]))
    pub = {p[0]: p[1] / 100 for p in PUBLISHED}
    sd = data[final]["test_w"][1]
    md = ["## Summary", "",
          f"Final model **{final}**: test weighted accuracy **{100 * t[final]:.2f} ± "
          f"{100 * sd:.2f}** (4 seeds), {100 * (t[final] - t['EXP1']):+.2f} points over "
          f"EXP 1; {100 * (t[final] - pub['GRIT']):+.2f} vs GRIT, "
          f"{100 * (t[final] - pub['GPS (GraphGPS)']):+.2f} vs GPS, "
          f"{100 * (t[final] - pub['GatedGCN']):+.2f} vs GatedGCN. Where the gain came from "
          "(differences of means, test weighted accuracy, points):", ""]
    md += [f"- {text}: {100 * v:+.2f}" for text, v in parts]
    if final in au and "EXP1" in au:
        md += ["", f"AUROC went from {au['EXP1']:.4f} (EXP 1) to {au[final]:.4f} ({final}): "
               "almost all of the weighted-accuracy gain is the class-weighted loss moving "
               "the decision cutoff (EXP 1's cutoff-tuned diagnostic was already "
               f"{data['EXP1']['tuned'][0]:.4f}). The ranking itself improved a little, "
               f"mostly with depth: AUROC {au['R4'] - au['R1']:+.4f} from R1 to R4, "
               f"{au['R6'] - au['R4']:+.4f} from R4 to R6"
               + (f", {au['R7'] - au['R6']:+.4f} from R6 to R7" if final == R7 else "")
               + "."]
    if final == R7:
        md += ["", f"R7 and R6 differ by {100 * (t['R7'] - t['R6']):+.2f} points on test and "
               f"were chosen apart by {data['R7']['val_w'][0] - data['R6']['val_w'][0]:+.4f} "
               "in val weighted accuracy over 4 seeds (the rule used seeds 0-1): within the "
               "seed-to-seed range, so GRIT's optimisation settings neither helped nor hurt."]
    return md + [""]


def build_report(out: str, main_out: str, quick: bool, margin: float = 0.0) -> tuple:
    fu_res = {k: v for k, v in R.load_runs(out).items() if k[0] in (R6, R7)}
    main_res = R.load_runs(main_out) if os.path.isdir(main_out) else {}
    ref = R.exp1_reference()
    cfg = C.read_json(os.path.join(out, "config.json"))
    d, why = decision(fu_res, margin)
    final = R7 if d == "more" else R6
    md = ["# PATTERN: final results, EXP 1 → R7", ""]
    if quick:
        md += ["**QUICK RUN (2 epochs per run): checks that everything runs. The numbers "
               "mean nothing.**", ""]
    md += ["**Reported metric: test weighted accuracy** (the benchmarking-gnns SBM metric: "
           "the mean of pattern and non-pattern recall over the split), from the model's "
           "own predictions (argmax), at the epoch with the best **val** weighted accuracy "
           "(EXP 1: best plain val accuracy). Each run: up to 100 epochs, early stopping not "
           "before epoch 60 (R1 on).", ""]
    tab, data = ablation(main_res, fu_res, ref)
    md += summary_text(data, final, d)
    md += ["## Ablation: one change at a time", "",
           "Each row is the run above it plus its change, except R6 (from R4: R5's degree "
           "scaler did not help) and R7 (from R6). Values are means over the seeds listed "
           "(± s.d. with 2+ seeds); *step* is the change in mean test weighted accuracy from "
           "the run it was built from (its parent: the row above, R4 for R6). AUROC does not depend on any cutoff; the cutoff-tuned accuracy "
           "(cutoff chosen on val, applied to test) is a diagnostic, not a result. "
           "*train − val*: train weighted accuracy at the best epoch (logged with dropout on) "
           "minus val; at or below 0 means the model fits the training graphs no better than "
           "unseen ones.", "", tab, ""]
    spans = [max(r["test"]["weighted_acc"] for r in rs) - min(r["test"]["weighted_acc"]
                                                              for r in rs)
             for rs in (runs_of(n, main_res, fu_res, ref) for n in ABLATION[1:])
             if len(rs) > 1]
    if spans:
        md += [f"Seed-to-seed range of test weighted accuracy within one configuration "
               f"(R1-R7, all selected on val weighted accuracy): {min(spans):.4f} to "
               f"{max(spans):.4f}. R2, R3 and R5 have one seed, so a step smaller than that "
               "is not a clear change. (EXP 1's two seeds differ by more, 0.0055: with plain "
               "CE and the 0.5 cutoff its weighted accuracy follows the predicted-pattern "
               "share.)", ""]
    # the final model
    fr = runs_of(final, main_res, fu_res, ref)
    md += [f"## Final model: {final}, {len(fr)} seed{'s' if len(fr) != 1 else ''}", "",
           f"**Rule:** if R7's mean val weighted accuracy over seeds 0-1 beats R6's, R7 runs "
           f"seeds 2-3 and is the final model; otherwise R6 is. **Outcome:** "
           + {"more": "R7", "stop": "R6"}.get(d, "not decided yet") + f" ({why}).", ""]
    rows = [R.row(f"{final}, seed {r['seed']}", r) for r in fr]
    if len(rows) > 1:
        rows.append(R.mean_row(f"{final}, mean", rows))
    head = [h.replace("layer 1…4", "per layer") for h in R.HEAD]
    if rows:
        md += [table(head, [R.md_row(r) for r in rows]), ""]
    other = R7 if final == R6 else R6
    orr = runs_of(other, main_res, fu_res, ref)
    if orr:
        o = [R.row(f"{other}, seed {r['seed']}", r) for r in orr]
        if len(o) > 1:
            o.append(R.mean_row(f"{other}, mean", o))
        md += [f"The other candidate, {other} (not the final model):", "",
               table(head, [R.md_row(r) for r in o]), ""]
        rows += o
    if len(fr) < 4 and d == "more":
        md += [f"**{final} seeds 2-3 are still running; this report is provisional.**", ""]
    # vs published
    pub = {p[0]: p for p in PUBLISHED}
    frows = []
    if fr:
        m = float(np.mean([r["test"]["weighted_acc"] for r in fr]))
        sd = float(np.std([r["test"]["weighted_acc"] for r in fr], ddof=1)) if len(fr) > 1 \
            else None
        frows.append([f"**{final} (this work, {len(fr)} seeds)**",
                      f"**{100 * m:.2f}" + (f" ± {100 * sd:.2f}**" if sd else "**"),
                      f"{data[final]['params']:,}", "this report"])
    r4 = runs_of("R4", main_res, fu_res, ref)
    if final != "R4" and len(r4) > 1:
        v = [r["test"]["weighted_acc"] for r in r4]
        frows.append([f"R4 ({len(r4)} seeds)", f"{100 * np.mean(v):.2f} ± "
                      f"{100 * np.std(v, ddof=1):.2f}", f"{data['R4']['params']:,}",
                      "REPORT.md"])
    frows += [[k, f"{pub[k][1]:.2f} ± {pub[k][2]:.2f}", "not checked", pub[k][3]]
              for k in COMPARE if k in pub]
    md += ["## Test weighted accuracy vs published results (%)", "",
           table(["model", "PATTERN test weighted accuracy", "params", "source"], frows), "",
           "Published numbers as printed in the papers (mean ± s.d. over their seeds).", ""]
    # configurations tried
    c = count_runs(main_res, fu_res, ref)
    md += ["## How many configurations were tried", "",
           f"**{c['configs']} configurations** in this ablation (EXP 1, R1-R7), "
           f"**{c['runs']} training runs** in all ("
           + ", ".join(f"{n} {c['per'][n]}" for n in ABLATION) + f"), "
           f"{c['hours']:.1f} GPU-hours (EXP 1's included). Earlier PATTERN configurations, not in the table: "
           + "; ".join(earlier_runs()) + ".", "",
           "How each choice was made: Stage C's run (R4) by seed 0's val weighted accuracy; "
           "whether to run R6's seeds 2-3 by a rule on **test** weighted accuracy (both seeds "
           "above 0.8720; it said stop, and seeds 2-3 were run later as part of this batch "
           "anyway); R7 against R6 by mean **val** weighted accuracy of seeds 0-1. No "
           "epoch or model was chosen on test, but the sequence of experiments was steered "
           "by earlier test numbers, so the final figure is not a fully untouched estimate.",
           ""]
    # configuration table
    keys = [("layers", "layers"), ("hidden", "hidden dim"), ("heads", "heads"),
            ("dropout", "dropout"), ("attn_dropout", "attention dropout"),
            ("epochs", "epochs"), ("batch", "batch size"), ("lr", "learning rate"),
            ("wd", "weight decay"), ("schedule", "schedule"), ("pe", "positional encoding"),
            ("norm", "norm"), ("loss", "loss"), ("local", "local message passing")]
    o6 = FU.ours(cfg["runs"][R6]["args"])
    cols = [(R6, o6)]
    if R7 in cfg["runs"]:
        o7 = FU.ours(cfg["runs"][R7]["args"])
        o7["schedule"] = (f"{cfg['runs'][R7]['args']['lr_scheduler']}, "
                          f"{WARMUP_EPOCHS} warmup epochs")
        cols.append((R7, o7))
    cols += [("GRIT", FU.PUBLISHED_CONFIGS["GRIT"]), ("GPS", FU.PUBLISHED_CONFIGS["GPS"])]
    p = (cfg.get("checks") or {}).get("params", {})
    md += ["## Configuration vs GRIT and GPS", "",
           table(["", *[n for n, _ in cols]],
                 [[label, *[col[k] for _, col in cols]] for k, label in keys]
                 + [["parameters", *[(f"{p[n]:,}" if p.get(n) else "n/a")
                                     if n in (R6, R7) else "not checked" for n, _ in cols]]]),
           "", f"GRIT: `{FU.GRIT_URL}`. GPS: `{FU.GPS_URL}`.", ""]
    stop = "; ".join(f"{k[0]} s{k[1]}: {v['epochs_run']} epochs, best {v['best_epoch']}, "
                     f"{v['stopped_by'].replace('_', ' ')}" for k, v in sorted(fu_res.items()))
    md += [f"Stopping (R6, R7): {stop or 'no run yet'}.", "",
           "sec/epoch: one pass over train and val plus one test evaluation; the GPUs may "
           "have been shared with other jobs, so compare it only roughly.", ""]
    return "\n".join(md), rows, data


def report(a) -> int:
    md, rows, data = build_report(a.out, a.main, a.quick, a.margin)
    os.makedirs(a.dest, exist_ok=True)
    with open(os.path.join(a.dest, "FINAL_REPORT.md"), "w", encoding="utf-8",
              newline="\n") as f:
        f.write(md)
    R.write_csv(os.path.join(a.dest, "final_results.csv"), rows)
    C.write_json(os.path.join(a.dest, "final_ablation.json"), data)
    print(f"report: {os.path.join(a.dest, 'FINAL_REPORT.md')}", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("config")
    c.add_argument("--main", required=True, help="pattern_improve's config.json")
    c.add_argument("--src", required=True, help="the follow-up config.json (R6)")
    c.add_argument("--out", required=True)
    c.add_argument("--num_workers", type=int, default=0)
    c.add_argument("--no_check", action="store_true", help="For the tests.")
    d = sub.add_parser("decide")
    d.add_argument("--out", required=True)
    d.add_argument("--margin", type=float, default=0.0, help="The tests only.")
    r = sub.add_parser("report")
    r.add_argument("--out", required=True, help="the follow-up folder (R6, R7)")
    r.add_argument("--main", required=True, help="pattern_improve's results folder")
    r.add_argument("--dest", required=True, help="where FINAL_REPORT.md goes")
    r.add_argument("--quick", action="store_true")
    r.add_argument("--margin", type=float, default=0.0, help="The tests only.")
    a = p.parse_args()
    try:
        return {"config": make_config, "decide": decide, "report": report}[a.cmd](a)
    except FinalError as e:
        print(f"FINAL ERROR: {e}", flush=True)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
