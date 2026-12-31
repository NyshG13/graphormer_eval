"""TUNING.md + tuning.csv + chosen.json from the phase 4 runs. Choices use validation
only; test accuracy is not read here. Usage: python -m synthetic_bench.report_tune"""
import csv
import json
import os

from synthetic_bench import jobs as J
from synthetic_bench.configs import LAYOUTS, MODELS, SEARCH, TRAIN, layout
from synthetic_bench.report_pilot import NAMES


def load(model, level, i, stage=None, patience=TRAIN["patience"]):
    """Run of configuration i; in the tuning, number 0 is the pilot's run."""
    full = patience != TRAIN["patience"]
    name = J._train(model, level, i, full=full)[0] + ".json"
    path = os.path.join(J.runs_dir(stage or ("tune" if i else "pilot")), name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        r = json.load(f)
    same = json.loads(json.dumps([SEARCH[model][i], dict(TRAIN, patience=patience), 2000]))
    assert [r["cfg"], r["hp"], r["n_train"]] == same, f"{name}: other settings than configs.py"
    return dict(model=model, level=level, config=i, val_acc=r["val_acc"],
                val_loss=r["history"][r["best_epoch"]]["val_loss"], train_acc=r["train_acc"],
                best_epoch=r["best_epoch"], epochs=r["epochs"], params=r["params"],
                sec_per_epoch=r["sec_per_epoch"], job_seconds=r["job_seconds"])


def describe(model, i):
    c, d = SEARCH[model][i], SEARCH[model][0]
    if model == "ours":
        what = [layout(c), f"dropout {c['flags'].get('dropout', 0.1)}"]
    elif model == "graphormer":
        a = c["args"]
        what = [f"path edges up to {a['multi_hop_max_dist']}", f"dropout {a['dropout']}",
                f"{a.get('encoder_layers', 12)} layers"]
    else:
        s = c["set"]
        what = {"gatedgcn": lambda: [f"{s['gnn.layers_mp']} layers of {s['gnn.dim_inner']}"],
                "gps": lambda: [f"RWSE {c['rwse_steps']}", f"{s.get('gt.layers', 6)} layers",
                                f"attention dropout {s.get('gt.attn_dropout', 0.5)}"],
                "grit": lambda: [f"RRWP {s.get('posenc_RRWP.ksteps', 21)}",
                                 f"attention dropout {s.get('gt.attn_dropout', 0.2)}"]}[model]()
        what.append(f"dropout {s.get('gnn.dropout', 0.0)}")
    return ", ".join([*what, f"lr {c['lr']:g}", f"wd {c['wd']:g}"]) + (
        " (default)" if c == d else "")


order = lambda r: (-r["val_acc"], r["val_loss"], r["config"])        # best first


def main():
    rows = [r for lv in J.TUNE_LEVELS for m in MODELS for i in range(len(SEARCH[m]))
            if (r := load(m, lv, i))]
    total = len(J.TUNE_LEVELS) * sum(map(len, SEARCH.values()))
    best, chosen = {}, {}
    for r in sorted(rows, key=order, reverse=True):
        best[r["model"], r["level"]] = r
    L = ["# Tuning (phase 4)", "", "One level per task, one seed, 8 configurations per model, the "
         "same 8 on every task. Chosen by validation accuracy, ties by validation loss. Test "
         "accuracy was not used and is not shown. Configuration 0 is the pilot's run.", "",
         f"{len(rows)} of {total} runs finished."
         + ("" if len(rows) == total else " **Choices are provisional.**")]
    for lv in J.TUNE_LEVELS:
        chosen[lv] = {}
        L += ["", f"## {lv}", "", "| model | chosen configuration | val | default val | "
              "range over 8 | parameters |", "|---|---|---|---|---|---|"]
        for m in MODELS:
            rs = [r for r in rows if (r["model"], r["level"]) == (m, lv)]
            if not rs:
                L.append(f"| {NAMES[m]} | missing | | | | |")
                continue
            b, v = best[m, lv], [r["val_acc"] for r in rs]
            chosen[lv][m] = b["config"]
            dflt = [r["val_acc"] for r in rs if r["config"] == 0]
            L.append(f"| {NAMES[m]} | {b['config']}: {describe(m, b['config'])} | "
                     f"{b['val_acc']:.3f} | {f'{dflt[0]:.3f}' if dflt else 'missing'} | "
                     f"{min(v):.3f}-{max(v):.3f} | {b['params']:,} |")
    L += ["", "## Which head layout wins for our model", "", "Best validation accuracy per layout "
          "(3, 3 and 2 configurations). With 1,000 validation graphs, differences below about 0.02 "
          "are noise.", "", "| level | " + " | ".join(LAYOUTS.values()) + " | winner |",
          "|---" * (len(LAYOUTS) + 2) + "|"]
    for lv in J.TUNE_LEVELS:
        per = {n: sorted((r for r in rows if r["model"] == "ours" and r["level"] == lv
                          and layout(SEARCH["ours"][r["config"]]) == n), key=order)
               for n in LAYOUTS.values()}
        win = min((rs[0] for rs in per.values() if rs), key=order, default=None)
        L.append(f"| {lv} | " + " | ".join(f"{rs[0]['val_acc']:.3f}" if rs else "missing"
                                           for rs in per.values())
                 + f" | {layout(SEARCH['ours'][win['config']]) if win else ''} |")
    L += ["", f"GPU-hours, failed attempts included: {J.gpu_hours('tune'):.2f}."]
    with open(os.path.join(J.RESULTS, "TUNING.md"), "w", newline="\n", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(J.RESULTS, "chosen.json"), "w", newline="\n") as f:
        json.dump(chosen, f, indent=1)
    with open(os.path.join(J.RESULTS, "tuning.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, [*(rows[0] if rows else ["model"]), "settings"], lineterminator="\n")
        w.writeheader()
        w.writerows(dict(r, settings=describe(r["model"], r["config"])) for r in rows)
    print("\n".join(L))


if __name__ == "__main__":
    main()
