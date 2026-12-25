"""PATTERN improve follow-up: R6 = R4 with 8 layers (hidden 64) and dropout 0.1.

R4 (Stage C's run) underfits: train and val weighted accuracy are equal (about
0.867). R6 tests more capacity and less regularisation; everything else is R4's.
--dropout 0.1 also sets attention and head dropout, which follow --dropout in R4 too.

Decision rule (the user's): if both seed 0 and seed 1 beat 0.8720 test weighted
accuracy, seeds 2 and 3 run as well; otherwise the follow-up stops at two seeds.

    python scripts/pattern_improve/followup.py config --main results/pattern_improve/config.json \
        --out results/pattern_improve/followup/config.json [--num_workers 0]
    python scripts/pattern_improve/followup.py decide --out results/pattern_improve/followup
        prints "more" (run seeds 2 and 3) or "stop", and why
    python scripts/pattern_improve/followup.py report --out results/pattern_improve/followup \
        --main results/pattern_improve [--quick]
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
from scripts.pattern_improve import config as PC  # noqa: E402
from scripts.pattern_improve import report as R  # noqa: E402
from scripts.pattern_pemb import config as CF  # noqa: E402

RUN, FROM = "R6", "R4"
CHANGE = {"num_layers": 8, "dropout": 0.1}
TEXT = "R4 with 8 layers instead of 4 (hidden 64) and dropout 0.1 instead of 0.2"
FIRST_SEEDS, MORE_SEEDS = (0, 1), (2, 3)
THRESHOLD = 0.8720

# The published PATTERN configurations, read from the official repositories' YAML files.
GRIT_URL = ("https://raw.githubusercontent.com/LiamMa/GRIT/main/configs/GRIT/"
            "pattern-GRIT-RRWP.yaml")
GPS_URL = ("https://raw.githubusercontent.com/rampasek/GraphGPS/main/configs/GPS/"
           "pattern-GPS.yaml")
PUBLISHED_CONFIGS = {
    "GRIT": {"layers": "10 (GritTransformer, full attention)", "hidden": "64",
             "heads": "8", "dropout": "0.0", "attn_dropout": "0.2", "epochs": "100",
             "batch": "32", "lr": "5e-4 (AdamW)", "wd": "1e-5",
             "schedule": "cosine, 5 warmup epochs", "pe": "RRWP, 21 steps (+ identity)",
             "norm": "BatchNorm", "loss": "weighted_cross_entropy",
             "local": "none (RRWP edge features in attention)", "source": GRIT_URL},
    "GPS": {"layers": "6 (GatedGCN + Transformer)", "hidden": "64", "heads": "4",
            "dropout": "0.0", "attn_dropout": "0.5", "epochs": "100", "batch": "32",
            "lr": "5e-4 (AdamW)", "wd": "1e-5", "schedule": "cosine, 5 warmup epochs",
            "pe": "LapPE, 16 eigenvectors, DeepSet, dim 16", "norm": "BatchNorm",
            "loss": "weighted_cross_entropy", "local": "GatedGCN", "source": GPS_URL},
}


class FollowupError(RuntimeError):
    pass


# ---------------------------------------------------------------------- config
def build(main_cfg: dict) -> dict:
    if FROM not in main_cfg["runs"]:
        raise FollowupError(f"{FROM} is not in the main config")
    src = main_cfg["runs"][FROM]
    a = dict(src["args"], **CHANGE)
    return {RUN: {"args": a, "train": dict(src["train"]), "letter": "f",
                  "change": TEXT, "from": FROM}}


def ours(args: dict) -> dict:
    """Our configuration in the published configs' terms."""
    d = args["dropout"]
    return {"layers": f"{args['num_layers']} (hop-masked attention, K={args['max_hops']})",
            "hidden": str(args["hidden_dim"]), "heads": str(args["num_heads"]),
            "dropout": f"{d}",
            "attn_dropout": f"{d if args.get('attn_dropout') is None else args['attn_dropout']}",
            "epochs": f"{args['max_epochs']} (early stopping from 60)",
            "batch": str(args["batch_size"]), "lr": f"{args['lr']:g} (AdamW)",
            "wd": f"{args['weight_decay']:g}",
            "schedule": f"{args['lr_scheduler']}, warmup {args['warmup_ratio']:g} of the steps",
            "pe": f"RWSE {args['rwse_steps']} + RRWP {args['rrwp_steps']} (logit bias) "
                  f"+ path embeddings", "norm": "LayerNorm" if args.get("norm_type") ==
            "layer" else str(args.get("norm_type")),
            "loss": "class-weighted CE" if args.get("use_pos_weight") else "CE",
            "local": "none (hop masks)"}


def make_config(a) -> int:
    if os.path.exists(a.out):
        print(f"[skip] {a.out} exists", flush=True)
        return 0
    main_cfg = C.read_json(a.main)
    runs = build(main_cfg)
    cfg = {"main": os.path.relpath(os.path.abspath(a.main), C.EXP_DIR).replace(os.sep, "/"),
           "runs": runs, "change": CHANGE, "threshold": THRESHOLD,
           "seeds": {"first": list(FIRST_SEEDS), "more": list(MORE_SEEDS)}}
    if not a.no_check:
        print(f"[followup] building {RUN} on CPU: parameters", flush=True)
        ns, _, _, model = CF.build_current(PC.resolved(runs[RUN]["args"]), 0, "cpu",
                                           a.num_workers)
        n = PC.n_params(model)
        n4 = (main_cfg.get("checks") or {}).get("params", {}).get(FROM)
        cfg["checks"] = {"params": {RUN: n, FROM: n4}, "param_budget": PC.PARAM_BUDGET,
                         "num_layers": int(ns.num_layers), "dropout": float(ns.dropout)}
        print(f"[followup] {RUN}: {n:,} parameters ({FROM}: "
              f"{'n/a' if n4 is None else f'{n4:,}'}), budget {PC.PARAM_BUDGET:,}", flush=True)
        if n > PC.PARAM_BUDGET:
            print(f"CONFIG ERROR: {RUN} has {n:,} parameters, over the budget", flush=True)
            return 3
    C.write_json(a.out, cfg)
    return 0


# --------------------------------------------------------------------- decision
def load(out: str) -> dict:
    return {k: v for k, v in R.load_runs(out).items() if k[0] == RUN}


def decision(results: dict, threshold: float = THRESHOLD) -> tuple:
    """('more' | 'stop' | 'missing', reason). Both first seeds must beat the threshold."""
    got = [results.get((RUN, s)) for s in FIRST_SEEDS]
    if any(g is None for g in got):
        miss = [s for s, g in zip(FIRST_SEEDS, got) if g is None]
        return "missing", f"no result for seed(s) {miss}"
    t = [g["test"]["weighted_acc"] for g in got]
    text = ", ".join(f"seed {s} {v:.4f}" for s, v in zip(FIRST_SEEDS, t))
    capped = [s for s, g in zip(FIRST_SEEDS, got) if g.get("stopped_by") == "max_hours"]
    note = f" (seed(s) {capped} stopped by the time cap)" if capped else ""
    if all(v > threshold for v in t):
        return "more", f"both beat {threshold:.4f}: {text}{note}"
    return "stop", f"not both above {threshold:.4f}: {text}{note}"


def decide(a) -> int:
    d, why = decision(load(a.out), a.threshold)
    print(why, file=sys.stderr)
    print(d)
    return 0 if d != "missing" else 1


# ----------------------------------------------------------------------- report
def train_at_best(r) -> "float | None":
    """Train weighted accuracy logged at the best epoch (train mode: dropout on)."""
    h = r.get("history") or []
    b = r.get("best_epoch")
    for e in h:
        if e.get("epoch") == b:
            return e.get("train_weighted_acc")
    return None


def fit_table(groups) -> list:
    rows = []
    for name, rs in groups:
        for r in rs:
            tw = train_at_best(r)
            rows.append([f"{name}, seed {r['seed']}", R.f4(tw),
                         R.f4(r["val"]["weighted_acc"]), R.f4(r["test"]["weighted_acc"]),
                         "n/a" if tw is None else f"{tw - r['val']['weighted_acc']:+.4f}"])
    return rows


def build_report(out: str, main_out: str, quick: bool,
                 threshold: float = THRESHOLD) -> tuple:
    cfg = C.read_json(os.path.join(out, "config.json"))
    mine = load(out)
    main_res = R.load_runs(main_out) if os.path.isdir(main_out) else {}
    r4 = [main_res[FROM, s] for s in R.STAGE_C_SEEDS if (FROM, s) in main_res]
    r6 = [mine[k] for k in sorted(mine)]
    d, why = decision(mine, threshold)
    md = [f"# PATTERN improve follow-up: {RUN} = R4 with 8 layers and dropout 0.1", ""]
    if quick:
        md += ["**QUICK RUN (2 epochs per run): checks that everything runs. The numbers "
               "mean nothing.**", ""]
    md += [f"**{RUN}** = {TEXT}; everything else as R4 (K=3 hop layout, RWSE 16, RRWP 8, "
           "class-weighted loss, selection on val weighted accuracy, up to 100 epochs, "
           "early stopping not before epoch 60). Dropout 0.1 applies to the residual, "
           "attention and head dropout alike (attention and head dropout follow "
           "--dropout, in R4 too).", "",
           "**Why:** R4 underfits: its train weighted accuracy equals val (about 0.867), "
           "and RWSE, RRWP, K=3 and the degree scaler moved AUROC by at most 0.0006. "
           "More capacity and less regularisation are the levers left.", "",
           f"**Decision rule:** if both seed 0 and seed 1 beat {threshold:.4f} test "
           "weighted accuracy, seeds 2 and 3 run as well; otherwise stop. (The rule "
           "looks at test accuracy; it decides only how many seeds to run, not which "
           "epoch or model is reported.)", "",
           f"**Outcome:** {'seeds 2 and 3 run' if d == 'more' else 'stop at 2 seeds' if d == 'stop' else 'not decided yet'}: {why}.", ""]
    # table
    rows, md_rows = [], []
    if r4:
        rr = [R.row(f"{FROM} (Stage C), seed {r['seed']}", r) for r in r4]
        rows += rr
        if len(rr) > 1:
            rows.append(R.mean_row(f"{FROM} (Stage C), mean", rr))
    if r6:
        rr = [R.row(f"{RUN}, seed {r['seed']}", r) for r in r6]
        rows += rr
        if len(rr) > 1:
            rows.append(R.mean_row(f"{RUN}, mean", rr))
    md += [f"## {RUN} vs {FROM}", "", table([h.replace("layer 1…4", "per layer") for h in R.HEAD],
                                         [R.md_row(r) for r in rows]), ""]
    # paired comparison
    paired = [(s, mine[RUN, s], main_res[FROM, s]) for s in sorted({k[1] for k in mine})
              if (FROM, s) in main_res]
    if paired:
        dw = [a["test"]["weighted_acc"] - b["test"]["weighted_acc"] for _, a, b in paired]
        da = [((a.get("diag") or {}).get("auroc_test") or np.nan)
              - ((b.get("diag") or {}).get("auroc_test") or np.nan) for _, a, b in paired]
        md += [f"Same seeds, {RUN} minus {FROM}: test weighted accuracy "
               + ", ".join(f"seed {s} {x:+.4f}" for (s, _, _), x in zip(paired, dw))
               + f" (mean {np.mean(dw):+.4f}); test AUROC "
               + ", ".join(f"{x:+.4f}" for x in da) + f" (mean {np.nanmean(da):+.4f}). "
               f"For scale: {FROM}'s 4 seeds span "
               + (f"{max(r['test']['weighted_acc'] for r in r4) - min(r['test']['weighted_acc'] for r in r4):.4f}"
                  if r4 else "n/a") + " in test weighted accuracy.", ""]
    md += ["### Underfitting check", "",
           "Train weighted accuracy at the best epoch (logged in train mode, so with "
           "dropout on) against val and test. Train at or below val means the model "
           "does not fit the training graphs better than unseen ones.", "",
           table(["run", "train weighted acc (best epoch)", "val weighted acc",
                  "test weighted acc", "train - val"],
                 fit_table([(FROM, r4), (RUN, r6)])), ""]
    # final
    if r6:
        m = rows[-1] if rows[-1].get("sd") is not None and rows[-1]["run"].startswith(RUN) \
            else R.row(RUN, r6[0])
        sd = (m.get("sd") or {}).get("test_weighted_acc")
        pub = {p[0]: p for p in PUBLISHED}
        frows = [[f"**{RUN} (this follow-up, {len(r6)} seed{'s' if len(r6) > 1 else ''})**",
                  f"**{100 * m['test_weighted_acc']:.2f}"
                  + (f" ± {100 * sd:.2f}**" if sd else "**"), "this report"]]
        if len(r4) > 1:
            m4 = [x for x in rows if x["run"] == f"{FROM} (Stage C), mean"][0]
            frows.append([f"{FROM} (Stage C, {len(r4)} seeds)",
                          f"{100 * m4['test_weighted_acc']:.2f} ± "
                          f"{100 * m4['sd']['test_weighted_acc']:.2f}", "REPORT.md"])
        frows += [[k, f"{pub[k][1]:.2f} ± {pub[k][2]:.2f}", pub[k][3]] for k in R.COMPARE
                  if k in pub]
        md += ["## Test weighted accuracy vs published results (%)", "",
               table(["model", "PATTERN test weighted accuracy", "source"], frows), ""]
    # configurations
    o4 = ours(C.read_json(os.path.join(main_out, "config.json"))["runs"][FROM]["args"]) \
        if os.path.exists(os.path.join(main_out, "config.json")) else None
    o6 = ours(cfg["runs"][RUN]["args"])
    keys = [("layers", "layers"), ("hidden", "hidden dim"), ("heads", "heads"),
            ("dropout", "dropout"), ("attn_dropout", "attention dropout"),
            ("epochs", "epochs"), ("batch", "batch size"), ("lr", "learning rate"),
            ("wd", "weight decay"), ("schedule", "schedule"), ("pe", "positional encoding"),
            ("norm", "norm"), ("loss", "loss"), ("local", "local message passing")]
    cols = [("R4", o4), (RUN, o6), ("GRIT", PUBLISHED_CONFIGS["GRIT"]),
            ("GPS", PUBLISHED_CONFIGS["GPS"])]
    cols = [(n, c) for n, c in cols if c]
    ch = cfg.get("checks") or {}
    p = ch.get("params", {})
    md += ["## Our configuration vs the published PATTERN configurations", "",
           table(["", *[n for n, _ in cols]],
                 [[label, *[c[k] for _, c in cols]] for k, label in keys]
                 + [["parameters", *[(f"{p[n]:,}" if p.get(n) else "n/a") if n in (FROM, RUN)
                                     else "not checked" for n, _ in cols]]]), "",
           f"GRIT: `{GRIT_URL}`. GPS: `{GPS_URL}`. Values as in those files; the "
           "papers' parameter counts were not checked.", ""]
    if p.get(RUN):
        md += [f"**Parameters:** {RUN} {p[RUN]:,} (budget {PC.PARAM_BUDGET:,}); "
               f"{FROM} {p[FROM]:,}." if p.get(FROM) else
               f"**Parameters:** {RUN} {p[RUN]:,} (budget {PC.PARAM_BUDGET:,}).", ""]
    hours = sum(r["train_time_s"] for r in r6) / 3600
    md += [f"GPU time of this follow-up: {hours:.2f} GPU-hours. Stopping: "
           + ("; ".join(f"{RUN} s{r['seed']}: {r['epochs_run']} epochs, best "
                        f"{r['best_epoch']}, {r['stopped_by'].replace('_', ' ')}"
                        for r in r6) or "no run yet") + ".", "",
           "sec/epoch: one pass over train and val plus one test evaluation; the GPUs "
           "may have been shared with other jobs, so compare it only roughly.", ""]
    return "\n".join(md), rows


def report(a) -> int:
    md, rows = build_report(a.out, a.main, a.quick, a.threshold)
    with open(os.path.join(a.out, "REPORT.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    R.write_csv(os.path.join(a.out, "results.csv"), rows)
    print(f"report: {os.path.join(a.out, 'REPORT.md')}", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("config")
    c.add_argument("--main", required=True, help="pattern_improve's config.json")
    c.add_argument("--out", required=True)
    c.add_argument("--num_workers", type=int, default=0)
    c.add_argument("--no_check", action="store_true", help="For the tests.")
    d = sub.add_parser("decide")
    d.add_argument("--out", required=True)
    d.add_argument("--threshold", type=float, default=THRESHOLD,
                   help="The tests only; the rule is 0.8720.")
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    r.add_argument("--main", required=True, help="pattern_improve's results folder")
    r.add_argument("--quick", action="store_true")
    r.add_argument("--threshold", type=float, default=THRESHOLD,
                   help="The tests only; the rule is 0.8720.")
    a = p.parse_args()
    try:
        return {"config": make_config, "decide": decide, "report": report}[a.cmd](a)
    except FollowupError as e:
        print(f"FOLLOWUP ERROR: {e}", flush=True)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
