"""PILOT.md + pilot.csv from the finished pilot runs.
Usage: python -m synthetic_bench.report_pilot [--stage pilot]"""
import argparse
import csv
import json
import os

from synthetic_bench import jobs as J, tasks
from synthetic_bench.configs import MODELS

NAMES = {"ours": "Ours", "gatedgcn": "GatedGCN", "gps": "GPS + RWSE", "grit": "GRIT + RRWP",
         "graphormer": "Graphormer"}


def control_bar(trivial):
    """Fixed before the pilot: close at least half of the gap from trivial to 1."""
    return trivial + 0.5 * (1 - trivial)


def estimate(rows):
    """GPU-hours for phases 4 and 5 at each model's mean pilot run time (2,000 graphs).
    Phase 5 counts runs in units of a 2,000-graph run: 500 -> 0.25, 8,000 -> 4."""
    out = {}
    for m in MODELS:
        t = [r["job_seconds"] / 3600 for (mm, _), r in rows.items() if mm == m]
        if not t:
            continue
        h = sum(t) / len(t)
        tune = 4 * 8 * h                                       # T1, T3, C1, C2
        final = 3 * (4 + 4 + 2 + 0.25 + 4) * h                 # T1, T3, C1 + C2, T3-data
        t2 = (8 + 3 * 3) * h
        out[m] = (h, tune, final, t2)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="pilot")
    stage = p.parse_args().stage
    rows, official, missing = {}, None, []
    for name, module, _ in J.jobs(stage):
        path = os.path.join(J.runs_dir(stage), name + ".json")
        if not os.path.exists(path):
            missing.append(name)
            continue
        with open(path) as f:
            r = json.load(f)
        if module.endswith("official_gps"):
            official = r
        else:
            rows[r["model"], r["level"]] = r
    triv = {lv: tasks.meta(J.data_dir(stage), lv)["trivial"] for lv in J.PILOT_LEVELS}
    L = ["# Synthetic benchmark: pilot", "",
         "One seed, default configurations, 2,000 training graphs. Test accuracy at the epoch with "
         "the best validation accuracy. With 2,000 test graphs one accuracy has a standard error of "
         "about 0.01, and seeds are not repeated here, so this table checks the setup; it does not "
         "rank the models.", "", "## Test accuracy", "",
         "| model | " + " | ".join(J.PILOT_LEVELS) + " |", "|---" * (len(J.PILOT_LEVELS) + 1) + "|",
         "| *best shortcut* | " + " | ".join(f"*{triv[lv]:.3f}*" for lv in J.PILOT_LEVELS) + " |"]
    cell = lambda m, lv, key, fmt: fmt.format(rows[m, lv][key]) if (m, lv) in rows else "missing"
    for m in MODELS:
        L.append(f"| {NAMES[m]} | " + " | ".join(cell(m, lv, "test_acc", "{:.3f}")
                                                 for lv in J.PILOT_LEVELS) + " |")
    L += ["", "Training accuracy (evaluation mode, same weights); far above test = memorising.", "",
          "| model | " + " | ".join(J.PILOT_LEVELS) + " |", "|---" * (len(J.PILOT_LEVELS) + 1) + "|"]
    for m in MODELS:
        L.append(f"| {NAMES[m]} | " + " | ".join(cell(m, lv, "train_acc", "{:.3f}")
                                                 for lv in J.PILOT_LEVELS) + " |")
    L += ["", "The best shortcut knows the hidden weights but not the planted structure.", "",
          "## Controls", "", "Rule, fixed before the runs: a model passes if it closes at least half "
          "of the gap between the best shortcut and 1.", "", "| model | C1 | C2 |", "|---|---|---|"]
    verdict = []
    for m in MODELS:
        c = []
        for lv in ("C1", "C2"):
            if (m, lv) not in rows:
                c.append("missing")
                continue
            ok = rows[m, lv]["test_acc"] >= control_bar(triv[lv])
            c.append(f"{'PASS' if ok else 'FAIL'} ({rows[m, lv]['test_acc']:.3f}, "
                     f"needs {control_bar(triv[lv]):.3f})")
            verdict += [] if ok else [f"{NAMES[m]} on {lv}"]
        L.append(f"| {NAMES[m]} | {c[0]} | {c[1]} |")
    L += ["", "All finished controls pass." if not verdict else
          "**Not passed: " + ", ".join(verdict) + ". Check these before tuning.**", "",
          "## Shared loop against the official script", ""]
    ref = rows.get(("gps", "C2"))
    if official and ref:
        d = ref["test_acc"] - official["test_acc"]
        L.append(f"GPS on C2, same configuration and seed: official GraphGPS main.py "
                 f"{official['test_acc']:.3f} ({official['epochs']} epochs), shared loop "
                 f"{ref['test_acc']:.3f} ({ref['epochs']} epochs). Difference {d:+.3f}: "
                 + ("similar (within 0.03)." if abs(d) <= 0.03 else "**not similar (over 0.03).**"))
    else:
        L.append("Missing.")
    L += ["", "## Cost", "", "| model | parameters | sec/epoch (median, min-max over levels) | "
          "peak GPU memory | epochs run | min per run |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        rs = [r for (mm, _), r in rows.items() if mm == m]
        if rs:
            s = sorted(r["sec_per_epoch"] for r in rs)
            mem = [r["peak_mem_gb"] for r in rs if r["peak_mem_gb"]]
            L.append(f"| {NAMES[m]} | {rs[0]['params']:,} | {s[len(s) // 2]:.1f} "
                     f"({s[0]:.1f}-{s[-1]:.1f}) | {f'{max(mem):.1f} GB' if mem else '-'} | "
                     f"{min(r['epochs'] for r in rs)}-{max(r['epochs'] for r in rs)} | "
                     f"{sum(r['job_seconds'] for r in rs) / len(rs) / 60:.1f} |")
    est = estimate(rows)
    L += ["", f"GPU-hours used by the {stage} stage, failed attempts included: "
          f"{J.gpu_hours(stage):.2f}.", "", "## Estimated GPU-hours for phases 4 and 5", "",
          "From each model's mean pilot run time. Deeper or wider tuning configurations cost more, so "
          "the real total is probably higher. T2 is optional and listed apart.", "",
          "| model | hours per run | phase 4 (4 tasks x 8) | phase 5 (3 seeds) | T2, if wanted |",
          "|---|---|---|---|---|"]
    for m, (h, a, b, c) in est.items():
        L.append(f"| {NAMES[m]} | {h:.2f} | {a:.1f} | {b:.1f} | {c:.1f} |")
    tot = [sum(v[i] for v in est.values()) for i in (1, 2, 3)]
    L.append(f"| **total** | | **{tot[0]:.0f}** | **{tot[1]:.0f}** | **{tot[2]:.0f}** |")
    if missing:
        L += ["", "**Missing runs:** " + ", ".join(missing)]
    out = os.path.join(J.RESULTS, "PILOT.md" if stage == "pilot" else f"PILOT_{stage}.md")
    with open(out, "w", newline="\n", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    keys = ["model", "level", "seed", "test_acc", "val_acc", "train_acc", "best_epoch", "epochs",
            "params", "sec_per_epoch", "peak_mem_gb", "job_seconds", "gpu", "device", "commit"]
    with open(out.replace(".md", ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows([*rows.values(), *([official] if official else [])])
    print("\n".join(L))


if __name__ == "__main__":
    main()
