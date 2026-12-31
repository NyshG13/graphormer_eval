"""TUNING_FIX.md + final_configs.json: the configurations phase 5 uses.
Usage: python -m synthetic_bench.report_fix

Rules, fixed before these runs:
 1. A model that failed at a task's middle level is tuned at an easier level (T1 k = 4,
    T3 k = 2) and uses that choice at every level of the task.
 2. GRIT's two full-length runs at T1 k = 6: if one beats the best shortcut by 0.05 on
    validation, early stopping was unfair to it. GRIT then uses that configuration on T1,
    without early stopping.
 3. GatedGCN with fewer than k layers cannot see the source. There it uses its best
    configuration with at least k layers.
"""
import json
import os

from synthetic_bench import jobs as J, tasks
from synthetic_bench.configs import MODELS, SEARCH
from synthetic_bench.report_pilot import NAMES
from synthetic_bench.report_tune import describe, load, order


def main():
    trivial = lambda lv: tasks.meta(J.data_dir("fix"), lv)["trivial"]
    missing, ranks = [], {}

    def ranked(m, lv, stage=None):
        if (m, lv) not in ranks:
            rows = [load(m, lv, i, stage) for i in range(len(SEARCH[m]))]
            missing.extend(f"{m} {lv} configuration {i}" for i, r in enumerate(rows) if not r)
            ranks[m, lv] = sorted(filter(None, rows), key=order)
        return ranks[m, lv]
    source = {("T1", m): ("T1_k4", "fix") if m in J.RETUNE["T1_k4"] else ("T1_k6", None)
              for m in MODELS}
    source.update({("T3", m): ("T3_k2", "fix") if m in J.RETUNE["T3_k2"] else ("T3_k10", None)
                   for m in MODELS})
    source.update({(t, m): (t, None) for t in ("C1", "C2") for m in MODELS})

    full = [(m, lv, c, load(m, lv, c, "fix", J.NO_STOP)) for m, lv, c in J.FULL_RUNS]
    missing += [f"{m} {lv} configuration {c}, full length" for m, lv, c, r in full if not r]
    late = sorted((r for _, lv, _, r in full if r and r["val_acc"] >= trivial(lv) + 0.05), key=order)

    configs, no_stop, notes = {}, [], []
    for lv in J.FINAL_LEVELS:
        task, k, _ = tasks.LEVELS[lv]
        configs[lv] = {}
        for m in MODELS:
            rows = ranked(m, *source[task, m])
            if m == "gatedgcn":
                deep = [r for r in rows if SEARCH[m][r["config"]]["set"]["gnn.layers_mp"] >= k]
                if rows and deep and deep[0] is not rows[0]:
                    notes.append(f"GatedGCN on {lv}: configuration {deep[0]['config']} instead of "
                                 f"{rows[0]['config']}, which has fewer than {k} layers.")
                rows = deep
            if m == "grit" and task == "T1" and late:
                rows = late
                no_stop.append([m, lv])
            if rows:
                configs[lv][m] = rows[0]["config"]
    L = ["# Tuning fixes before phase 5", "",
         "In phase 4 some baselines failed with all 8 configurations at the middle level, so their "
         "choice there was close to random. They were tuned again at an easier level. Validation "
         "accuracy only, one seed.", ""]
    for lv, models in J.RETUNE.items():
        bar = trivial(lv) + 0.05
        L += [f"## {lv}", "", f"Best shortcut {trivial(lv):.3f} (test). A model counts as learning "
              f"from {bar:.3f}.", "", "| model | chosen configuration | val | range over 8 | "
              "learns it |", "|---|---|---|---|---|"]
        for m in models:
            rows = ranked(m, lv, "fix")
            if rows:
                b = rows[0]
                L.append(f"| {NAMES[m]} | {b['config']}: {describe(m, b['config'])} | "
                         f"{b['val_acc']:.3f} | {rows[-1]['val_acc']:.3f}-{b['val_acc']:.3f} | "
                         f"{'yes' if b['val_acc'] >= bar else '**no**: choice close to random'} |")
        L.append("")
    L += ["## GRIT at T1 k = 6 without early stopping", "",
          "| configuration | val, stopped early | val, all epochs | best epoch | train |",
          "|---|---|---|---|---|"]
    for m, lv, c, r in full:
        old = load(m, lv, c)
        L.append(f"| {c}: {describe(m, c)} | {old['val_acc']:.3f} | " + (
            f"{r['val_acc']:.3f} | {r['best_epoch']} | {r['train_acc']:.3f} |" if r
            else "missing | | |"))
    L += ["", "Early stopping cut GRIT short: on T1 it now trains for all epochs with configuration "
          f"{late[0]['config']}." if late else
          "Training for all epochs does not help, so early stopping was fair and stays."
          if all(r for *_, r in full) else "Not decided: runs are missing."]
    L += ["", "## Configurations used in phase 5", "", "| level | " + " | ".join(
        NAMES[m] for m in MODELS) + " |", "|---" * (len(MODELS) + 1) + "|"]
    L += [f"| {lv} | " + " | ".join(str(configs[lv].get(m, "missing")) for m in MODELS) + " |"
          for lv in J.FINAL_LEVELS]
    L += ["", *notes, "", f"GPU-hours, failed attempts included: {J.gpu_hours('fix'):.2f}."]
    if missing:
        L += ["", "**Missing runs, so final_configs.json was not written:** " + ", ".join(missing)]
    with open(os.path.join(J.RESULTS, "TUNING_FIX.md"), "w", newline="\n", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    path = os.path.join(J.RESULTS, "final_configs.json")
    if not missing:
        with open(path, "w", newline="\n") as f:
            json.dump(dict(configs=configs, no_early_stopping=no_stop), f, indent=1)
    elif os.path.exists(path):
        os.remove(path)
    print("\n".join(L))


if __name__ == "__main__":
    main()
