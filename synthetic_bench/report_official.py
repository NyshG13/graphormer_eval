"""Experiment 1: the baselines with their authors' recipes.
  python -m synthetic_bench.report_official envcheck   the repeated run must match (exit 1 if not)
  python -m synthetic_bench.report_official pilot      OFFICIAL_PILOT.md, also while runs are missing
"""
import json
import os
import sys
from statistics import median

from synthetic_bench import jobs as J, tasks
from synthetic_bench.configs import LONG
from synthetic_bench.report_pilot import NAMES

TOLERANCE, FITS = 0.02, 0.95
SHORT = "8 layers < source distance"
SEEDS = 3


def load(stage, name):
    path = os.path.join(J.runs_dir(stage), name + ".json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def reach(model, level):
    """GatedGCN's official 8 layers cannot see a source further away than 8 edges."""
    return f" ({SHORT})" if model == "gatedgcn" and tasks.LEVELS[level][1] > 8 else ""


def envcheck():
    name = J.jobs("envcheck")[0][0]
    new, old = load("envcheck", name), load("final", name)
    if new is None:
        return False, f"{name}: the repeated run is missing."
    d = new["test_acc"] - old["test_acc"]
    ok = abs(d) <= TOLERANCE
    return ok, (f"{name}: test accuracy {new['test_acc']:.3f} here ({new['device']}, torch "
                f"{new['torch']}), {old['test_acc']:.3f} in phase 5 ({old['device']}, torch "
                f"{old['torch']}): difference {d:+.3f}, "
                + (f"within {TOLERANCE}." if ok else f"more than {TOLERANCE}. STOP."))


def first_fit(r):
    """Step at which the training accuracy of an epoch first reaches FITS."""
    per = r["steps"] // len(r["history"])
    for h in r["history"]:
        if h["train_acc"] >= FITS:
            return f"{(h['epoch'] + 1) * per:,} (epoch {h['epoch'] + 1})"
    return "never"


def hours(r, n=None):
    """GPU-hours of one run, from the time per epoch of a pilot run of the same task."""
    h = r["history"][1:] or r["history"]
    train = median(x["train_s"] for x in h)
    rest = median(x["epoch_s"] - x["train_s"] for x in h)
    return (train * (n or 2000) / 2000 + rest) * len(r["history"]) / 3600


def estimate(rows):
    """{model: GPU-hours} for the full stage without the pilot's own 16 runs."""
    like = lambda lv: "C2_k1" if lv.startswith("C2") else "C1" if lv == "C1" else \
        "T3_k10" if lv.startswith("T3") else "T1_k6"
    out = {}
    for m in J.OFFICIAL_MODELS:
        out[m] = sum(hours(rows[m, like(lv)], n) * (SEEDS - (n is None and lv in J.OFFICIAL_PILOT))
                     for lv, n in [(lv, None) for lv in J.FINAL_LEVELS]
                     + [("T3_k10", n) for n in J.FINAL_SIZES])
    return out


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + [
        "| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def pilot():
    rows = {(m, lv): load("official", f"{m}-official__{lv}__s1")
            for lv in J.OFFICIAL_PILOT for m in J.OFFICIAL_MODELS}
    gone = [f"{m} {lv}" for (m, lv), r in rows.items() if r is None]
    L = ["# Official recipes: pilot", "",
         "Seed 1. The baselines with their authors' settings (`BASELINES.md`, official recipes), next "
         "to the tuned runs of phase 5 with the same seed. No early stopping; the test set is read "
         "with the best validation weights.", "", "## Environment check", "", envcheck()[1], "",
         "## Accuracy", ""]
    if gone:
        L += ["**Missing runs:** " + ", ".join(gone), ""]
    out = []
    for (m, lv), r in rows.items():
        if r is None:
            continue
        t = load("final", f"{m}__{lv}__s1")
        out.append([lv, f"{tasks.meta(J.data_dir('final'), lv)['trivial']:.3f}", NAMES[m] + reach(m, lv),
                    f"{r['test_acc']:.3f}", f"{t['test_acc']:.3f}", f"{r['val_acc']:.3f}",
                    f"{t['val_acc']:.3f}", f"{max(h['train_acc'] for h in r['history']):.3f}",
                    first_fit(r), f"{r['best_epoch'] + 1} of {r['epochs']}", f"{r['steps']:,}",
                    f"{r['params']:,}", f"{r['sec_per_epoch']:.1f}"])
    L += table(["level", "best shortcut", "model", "test, official", "test, tuned", "val, official",
                "val, tuned", "highest train accuracy", f"step where train accuracy reaches {FITS}",
                "best epoch", "steps", "parameters", "sec/epoch"], out)
    L += ["Train accuracy is measured during each training epoch, with dropout on.", ""]

    L += ["## Graphormer with the official 400,000 steps (T3, k = 10)", ""]
    r = load("official_long", J.jobs("official_long")[0][0])
    if r is None:
        L += ["Not finished yet.", ""]
    else:
        per = r["steps"] // r["epochs"]
        fit = lambda e: max(h["train_acc"] for h in r["history"][:e + 1])
        L += table(["official step", "steps done", "epochs", "test accuracy", "best val accuracy so far",
                    "its epoch", "highest train accuracy so far"],
                   [[f"{x['milestone']:,}", f"{x['steps']:,}", f"{x['epoch'] + 1:,}",
                     f"{x['test_acc']:.3f}", f"{x['val_acc']:.3f}", f"{x['best_epoch'] + 1:,}",
                     f"{fit(x['epoch']):.3f}"] for x in r["milestones"]])
        warm = int(LONG["hp"]["warmup"] * LONG["hp"]["total_steps"])
        L += [f"- Train accuracy first reaches {FITS} at step: **{first_fit(r)}**.",
              f"- Each row uses the best validation weights up to that step. One epoch is {per} steps, so "
              "a row stops at the last whole epoch.",
              f"- The schedule spans all 400,000 steps and warms up for {warm:,}. Its row at 16,000 steps "
              "is therefore still warming up, and is not the 500-epoch run above.", ""]
    L += ["## Cost of the full runs", ""]
    if gone:
        L += ["Estimated when all pilot runs are there.", ""]
    else:
        e = estimate(rows)
        L += [f"140 more runs (156 minus the 16 above, which are reused): about **{sum(e.values()):.0f} "
              "GPU-hours**: " + ", ".join(f"{NAMES[m]} {h:.0f}" for m, h in e.items()) + ". From the time "
              "per epoch in the pilot, without preprocessing and attribution.", ""]
    path = os.path.join(J.RESULTS, "OFFICIAL_PILOT.md")
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        f.write("\n".join(L).rstrip() + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1:] == ["envcheck"]:
        ok, text = envcheck()
        print("ENVIRONMENT CHECK:", text, flush=True)
        sys.exit(not ok)
    assert sys.argv[1:] == ["pilot"], __doc__
    pilot()
