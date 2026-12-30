"""C2_CHECK.md + c2_check.csv: why GatedGCN, GPS and GRIT missed C2 in the pilot.
Usage: python -m synthetic_bench.report_c2"""
import csv
import json
import os

from synthetic_bench import jobs as J, tasks
from synthetic_bench.configs import MODELS
from synthetic_bench.report_pilot import NAMES, control_bar

GAIN = 0.05                     # both rules were fixed before these runs


def read(stage, name):
    path = os.path.join(J.runs_dir(stage), name + ".json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def main():
    triv = {lv: tasks.meta(J.data_dir("c2check"), lv)["trivial"] for lv in ("C2_k1", "C2")}
    bar = {lv: control_bar(t) for lv, t in triv.items()}
    near = {m: read("c2check", f"{m}__C2_k1__s0") for m in MODELS}
    old = {m: read("pilot", f"{m}__C2__s0") for m in MODELS}
    more = {m: read("c2check", f"{m}__C2_n8000__s0") for m in J.C2_MORE_DATA}
    num = lambda r, k="test_acc": f"{r[k]:.3f}" if r else "missing"
    L = ["# C2 check (added after the pilot)", "",
         "In the pilot, GatedGCN, GPS and GRIT missed control C2 (source at distance 5). These runs "
         "were added afterwards to find out why. One seed, default configurations.", "",
         "Rules, fixed before these runs:", "",
         "- Distance 1 is passed if a model closes at least half of the gap between the best "
         "shortcut and 1, as for the other controls.",
         f"- More data helps if test accuracy rises by at least {GAIN} from 2,000 to 8,000 training "
         "graphs. The same bar as above decides whether the task is learned.", "",
         "## Source at distance 1 (the new node control, C2_k1)", "",
         f"Best shortcut {triv['C2_k1']:.3f}, needs {bar['C2_k1']:.3f}.", "",
         "| model | test | train | result |", "|---|---|---|---|"]
    ok = {m: r and r["test_acc"] >= bar["C2_k1"] for m, r in near.items()}
    for m, r in near.items():
        L.append(f"| {NAMES[m]} | {num(r)} | {num(r, 'train_acc')} | "
                 f"{'missing' if not r else 'PASS' if ok[m] else 'FAIL'} |")
    L += ["", "## Source at distance 5 (the original C2, now a long-range test)", "",
          f"Best shortcut {triv['C2']:.3f}, needs {bar['C2']:.3f}. The 2,000-graph runs are the "
          "pilot's; validation and test graphs are the same.", "",
          "| model | test, 2,000 graphs | test, 8,000 graphs | train, 8,000 | reading |",
          "|---|---|---|---|---|"]
    for m in MODELS:
        if m not in more:
            L.append(f"| {NAMES[m]} | {num(old[m])} | not run | | |")
            continue
        r, text = more[m], "missing"
        if r and old[m]:
            text = ("learned with more data" if r["test_acc"] >= bar["C2"] else
                    "more data helps, not learned"
                    if r["test_acc"] - old[m]["test_acc"] >= GAIN else "more data does not help")
        L.append(f"| {NAMES[m]} | {num(old[m])} | {num(r)} | {num(r, 'train_acc')} | {text} |")
    if any(r is None for r in [*near.values(), *more.values()]):
        verdict = "Some runs are missing, so there is no verdict yet."
    elif all(ok.values()):
        verdict = ("All five models read the source next to the target, so their input and readout "
                   "work. What fails at distance 5 is the distance, not the setup.")
    else:
        verdict = ("**Not passed at distance 1: " + ", ".join(NAMES[m] for m in MODELS if not ok[m])
                   + ". Find the cause before tuning.**")
    L += ["", "## Verdict", "", verdict, "",
          f"GPU-hours, failed attempts included: {J.gpu_hours('c2check'):.2f}."]
    with open(os.path.join(J.RESULTS, "C2_CHECK.md"), "w", newline="\n", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    keys = ["model", "level", "n_train", "seed", "test_acc", "val_acc", "train_acc", "best_epoch",
            "epochs", "sec_per_epoch", "job_seconds", "commit"]
    with open(os.path.join(J.RESULTS, "c2_check.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(r for r in [*near.values(), *old.values(), *more.values()] if r)
    print("\n".join(L))


if __name__ == "__main__":
    main()
