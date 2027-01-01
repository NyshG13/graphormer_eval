"""Phase 5 results: fills the block between the two markers in REPORT.md, and writes
final.csv, attribution.csv and figures/. The text around the block is written by hand.
Usage: python -m synthetic_bench.report_final"""
import csv
import json
import os
from statistics import median

from synthetic_bench import jobs as J, tasks
from synthetic_bench.configs import ABLATIONS, MODELS, SEARCH, SEEDS
from synthetic_bench.report_pilot import NAMES, control_bar
from synthetic_bench.report_tune import describe

BEGIN, END = "<!-- results:begin (written by report_final.py) -->", "<!-- results:end -->"
MARGIN = 0.05
BASELINES = [m for m in MODELS if m != "ours"]
SIZES = [500, None, 8000]                                     # None: the normal 2,000
TITLES = {"T1": "exact distance", "T3": "path average", "C2": "node at distance 5",
          "C1": "edge at the target", "C2_k1": "node at distance 1"}
# chart colours: fixed per model (validated categorical order, light surface)
COLOR = dict(zip(MODELS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


class Results:
    def __init__(self):
        self.rows, self.missing, self.attr = {}, [], {}
        for name, _, _ in J.jobs("final"):
            r = self._read("final", name)
            if r is None:
                self.missing.append(name)
            else:
                self.rows.setdefault(J.parse(name)[:4], {})[J.parse(name)[4]] = r
        for name, _, _ in J.jobs("attribution"):
            r = self._read("attribution", name)
            self.attr.setdefault(J.parse(name)[:4], []).append(r)
        self.trivial = {lv: tasks.meta(J.data_dir("final"), lv)["trivial"] for lv in J.FINAL_LEVELS}

    @staticmethod
    def _read(stage, name):
        path = os.path.join(J.runs_dir(stage), name + ".json")
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return json.load(f)

    def accs(self, m, lv, n=None, ab=None):
        """Test accuracies, only when all seeds are there."""
        r = self.rows.get((m, ab, lv, n), {})
        return [r[s]["test_acc"] for s in SEEDS] if len(r) == len(SEEDS) else None

    def med(self, *a, **k):
        v = self.accs(*a, **k)
        return median(v) if v else None

    def best_baseline(self, lv, n=None):
        meds = {m: self.med(m, lv, n) for m in BASELINES}
        if None in meds.values():
            return None
        m = max(meds, key=meds.get)
        return m, meds[m]

    def better(self, lv, n=None):
        """The rule fixed in advance. None: runs missing."""
        ours, best = self.accs("ours", lv, n), self.best_baseline(lv, n)
        if not ours or not best:
            return None
        return median(ours) - best[1] > MARGIN and min(ours) > best[1]

    def learned(self, m, lv, n=None, ab=None):
        v = self.med(m, lv, n, ab)
        return v is not None and v >= self.trivial[lv] + MARGIN


def cell(v, bold=False):
    if not v:
        return "missing"
    s = f"{median(v):.3f}"
    return (f"**{s}**" if bold else s) + f" ({min(v):.3f}-{max(v):.3f})"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|---" * len(head) + "|",
            *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def names(ms):
    ms = [NAMES[m] for m in ms]
    return ms[0] if len(ms) == 1 else ", ".join(ms[:-1]) + " and " + ms[-1] if ms else "none"


def accuracy(R, columns):
    """columns: [(title, level, n)]"""
    rows = [["*best shortcut*"] + [f"*{R.trivial[lv]:.3f}*" for _, lv, _ in columns]]
    for m in MODELS:
        rows.append([NAMES[m]] + [cell(R.accs(m, lv, n), R.med(m, lv, n) is not None and all(
            R.med(m, lv, n) >= (R.med(o, lv, n) or 0) for o in MODELS)) for _, lv, n in columns])
    word = {None: "missing", True: "**yes**", False: "no"}
    rows.append(["ours better?"] + [word[R.better(lv, n)] for _, lv, n in columns])
    return table(["model", *(t for t, _, _ in columns)], rows)


def verdict(R, cols, axis):
    """Rule 1, and who learns the signal at all."""
    if any(R.better(lv, n) is None for _, lv, n in cols):
        return "Runs are missing, so there is no verdict yet."
    def where(f):
        hit = [t for t, lv, n in cols if f(lv, n)]
        if len(cols) == 1:
            return "yes" if hit else "no"
        return f"at no {axis}" if not hit else f"at every {axis}" if len(hit) == len(cols) \
            else "at " + ", ".join(hit)
    return (f"**Ours better than every baseline: {where(R.better)}.** Signal learned: " + "; ".join(
        f"{NAMES[m]} {where(lambda lv, n: R.learned(m, lv, n))}" for m in MODELS) + ".")


# -------------------------------------------------------------------------- figures
def figures(R, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c2c2c2", "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    os.makedirs(folder, exist_ok=True)

    def panel(ax, title, xlabel, ticks, lines, trivial):
        """lines: [(label, colour, [accuracies or None per tick])]"""
        for j, (label, color, vs) in enumerate(lines):
            dodge = (j - (len(lines) - 1) / 2) * 0.07
            pts = [(i + dodge, median(v), min(v), max(v)) for i, v in enumerate(vs) if v]
            if pts:
                x, y, lo, hi = zip(*pts)
                ax.vlines(x, lo, hi, color=color, lw=1.5, zorder=2)
                ax.plot(x, y, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.2,
                        label=label, zorder=3, solid_capstyle="round")
        ax.plot(range(len(ticks)), trivial, color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1,
                label="best shortcut")
        ax.set_xticks(range(len(ticks)))
        ax.set_xticklabels(ticks)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel(xlabel)
        ax.set_ylim(0.45, 1.01)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)

    def save(fig, axes, name):
        axes[0].set_ylabel("test accuracy")
        handles = {}
        for ax in axes:
            for h, lab in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(lab, h)
        fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=len(handles),
                   frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.91))
        fig.savefig(os.path.join(folder, name), dpi=160, facecolor="white")
        plt.close(fig)

    def levels(t):
        lv = [x for x in J.FINAL_LEVELS if x.startswith(t + "_")]
        return lv, [x.split("_k")[1] for x in lv]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, t in zip(axes, ("T3", "T1")):
        lv, ticks = levels(t)
        panel(ax, f"{t}: {TITLES[t]}", "distance k", ticks, [
            (NAMES[m], COLOR[m], [R.accs(m, x) for x in lv]) for m in MODELS],
            [R.trivial[x] for x in lv])
    save(fig, axes, "accuracy_vs_distance.png")

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    panel(ax, "T3 at k = 10", "training graphs", ["500", "2,000", "8,000"], [
        (NAMES[m], COLOR[m], [R.accs(m, "T3_k10", n) for n in SIZES]) for m in MODELS],
        [R.trivial["T3_k10"]] * 3)
    ax.set_ylabel("test accuracy")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(os.path.join(folder, "accuracy_vs_data.png"), dpi=160, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    look = {None: ("Ours", COLOR["ours"]), "nopath": ("path embeddings off", "#6a4ce2"),
            "nomask": ("hop masks off", "#008a17")}
    for ax, t in zip(axes, ("T3", "T1")):
        lv, ticks = levels(t)
        panel(ax, f"{t}: {TITLES[t]}", "distance k", ticks, [
            (*look[ab], [R.accs("ours", x, ab=ab) for x in lv]) for ab in look
            if ab is None or lv[0] in J.ABLATED[ab]], [R.trivial[x] for x in lv])
    save(fig, axes, "ablations.png")


# --------------------------------------------------------------------------- report
def block(R):
    by = lambda t: [(f"k = {lv.split('_k')[1]}", lv, None) for lv in J.FINAL_LEVELS
                    if lv.startswith(t + "_")]
    L = ["Median test accuracy over 3 seeds (lowest-highest). Bold: highest median. "
         "\"Ours better?\" applies rule 1. A model \"learns\" a signal if its median beats the best "
         f"shortcut by at least {MARGIN}. In the charts, dots are medians and vertical lines run from "
         "the lowest to the highest seed.", ""]
    if R.missing:
        L += [f"**Missing runs ({len(R.missing)}):** " + ", ".join(R.missing[:12])
              + (" ..." if len(R.missing) > 12 else ""), ""]
    L += ["### T3: average edge value on the path (main result)", "", *accuracy(R, by("T3")),
          verdict(R, by("T3"), "distance"), "", "![Accuracy against distance]"
          "(figures/accuracy_vs_distance.png)", ""]
    size = [(f"{n or 2000:,} graphs", "T3_k10", n) for n in SIZES]
    L += ["### T3 at k = 10 with less and more training data", "", *accuracy(R, size),
          verdict(R, size, "size"), "", "![Accuracy against training size]"
          "(figures/accuracy_vs_data.png)", ""]
    if R.better("T3_k10", 8000) is not None:
        up = [m for m in BASELINES if R.learned(m, "T3_k10", 8000)]
        L += [(f"With 8,000 graphs {names(up)} also learn{'s' if len(up) == 1 else ''} T3, so the "
               "difference there is the amount of data needed, not what can be learned." if up else
               "No baseline learns T3 at k = 10 even with 8,000 graphs. More data or other settings "
               "might still change that."), ""]
    L += ["### T1: source at exactly distance k", "", *accuracy(R, by("T1")),
          verdict(R, by("T1"), "distance"), ""]
    c2 = [("C2, distance 5", "C2", None)]
    L += ["### C2: long-range node test", "", *accuracy(R, c2), verdict(R, c2, "level"), ""]
    L += ["### Controls", "", "Passed if a model closes at least half of the gap between the best "
          "shortcut and 1.", ""]
    rows = []
    for m in MODELS:
        row = [NAMES[m]]
        for lv in ("C1", "C2_k1"):
            v = R.accs(m, lv)
            row.append(cell(v) + ("" if not v else ", pass" if median(v) >= control_bar(R.trivial[lv])
                                  else ", **fail**"))
        rows.append(row)
    L += table(["model"] + [f"{lv} ({TITLES[lv]}), needs {control_bar(R.trivial[lv]):.3f}"
                            for lv in ("C1", "C2_k1")], rows)

    L += ["### Our model with one part removed", "", "Same configuration as the full model, trained "
          "again from scratch, not tuned again.", ""]
    rows = []
    for lv in J.FINAL_LEVELS:
        if any(lv in v for v in J.ABLATED.values()):
            full = R.med("ours", lv)
            row = [lv, f"{R.trivial[lv]:.3f}", cell(R.accs("ours", lv))]
            for ab in ABLATIONS:
                v = R.accs("ours", lv, ab=ab)
                row.append("not run" if lv not in J.ABLATED[ab] else cell(v) + (
                    f", {median(v) - full:+.3f}" if v and full is not None else ""))
            rows.append(row)
    L += table(["level", "best shortcut", "full model", *(ABLATIONS.values())], rows)
    masks = [(lv, R.med("ours", lv), R.med("ours", lv, ab="nomask")) for lv in J.ABLATED["nomask"]]
    if all(a is not None and b is not None for _, a, b in masks):
        hurt = [lv for lv, a, b in masks if a - b > MARGIN]
        L += ["- **Path embeddings off:** this removes all edge features from our model, so it cannot "
              "solve T3 or C1 by construction. It confirms that nothing else gives the label away. It "
              "does not show that path embeddings beat other ways to read edges.",
              "- **Hop masks off:** " + (
                  f"accuracy falls by more than {MARGIN} at {', '.join(hurt)}. " if hurt else
                  f"accuracy falls by more than {MARGIN} at no level, so the masks are not needed "
                  "for these tasks. ")
              + "The model still knows each distance, because the path embeddings include it.", ""]
    L += ["![Ablations](figures/ablations.png)", ""]

    L += ["### Does each model use the planted signal?", "", "Only where a model beats the best "
          f"shortcut by {MARGIN}. In 200 test graphs, one item's features change sign at a time. "
          "**Hit rate:** share of planted items among those with the largest effect. **AUROC:** how "
          "often a planted item has a larger effect than a distractor (0.5 = chance). **Near:** only "
          "distractors that touch a planted item. Medians over 3 seeds.", ""]
    rows = []
    for (m, _, lv, n), rs in R.attr.items():
        rs = [r for r in rs if r]
        if rs:
            mid = lambda key: "" if rs[0][key] is None else f"{median(r[key] for r in rs):.3f}"
            rows.append((J.FINAL_LEVELS.index(lv), n or 2000, MODELS.index(m), [
                lv + (f", {n:,} graphs" if n else ""), NAMES[m], mid("hit_rate"), mid("chance_hit"),
                mid("auroc"), mid("near_auroc")] + ([f"{len(rs)} seeds only"] if len(rs) < 3 else [""])))
    L += table(["level", "model", "hit rate", "hit rate by chance", "AUROC", "AUROC, near", ""],
               [r[-1] for r in sorted(rows, key=lambda r: r[:3])]) if rows else ["Not run yet.", ""]

    ours = {lv: [r for r in R.attr.get(("ours", None, lv, None), []) if r] for lv in J.FINAL_LEVELS}
    if any(ours.values()):
        L += ["### Which channel our model uses", "", "Change in test accuracy when one channel of "
              "the trained model is replaced by its mean, in all layers. Median over seeds. Of the "
              "heads, only the three with the largest losses are shown; all are in "
              "`attribution.csv`. Channels overlap, so the losses do not add up.", ""]
        off = ["path term", "path content only", "node features and flags", "node features only"]
        rows = []
        for lv, rs in ours.items():
            if rs:
                drop = {c: median(r["switch_off"][c] - r["switch_off"]["none"] for r in rs)
                        for c in rs[0]["switch_off"] if c != "none"}
                heads = sorted((c for c in drop if "head" in c), key=drop.get)[:3]
                rows.append([lv, *(f"{drop[c]:+.3f}" for c in off),
                             "; ".join(f"{c.replace('head, ', '')} {drop[c]:+.3f}" for c in heads)])
        L += table(["level", *off, "heads with the largest loss"], rows)

    L += ["### Configurations and cost", ""]
    with open(J.FINAL_CONFIGS) as f:
        cfg = json.load(f)
    groups = {}
    for lv in J.FINAL_LEVELS:
        for m in MODELS:
            text = f"{cfg['configs'][lv][m]}: {describe(m, cfg['configs'][lv][m])}" + (
                ", no early stopping" if J.full_length(cfg, m, lv) else "")
            groups.setdefault((lv.split("_k")[0], m, text), []).append(lv)
    rows = []
    for (_, m, text), lvs in groups.items():
        rs = [r for lv in lvs for r in R.rows.get((m, None, lv, None), {}).values()]
        rows.append([", ".join(lvs), NAMES[m], text] + ([
            f"{rs[0]['params']:,}", f"{median(r['sec_per_epoch'] for r in rs):.1f}",
            f"{min(r['train_acc'] for r in rs):.3f}-{max(r['train_acc'] for r in rs):.3f}"]
            if rs else [""] * 3))
    L += table(["levels", "model", "configuration", "parameters", "sec/epoch", "train accuracy"], rows)
    L += ["The runs with 500 graphs use the T3_k10 settings. Those with 8,000 do too, but always with "
          "early stopping.", ""]
    L += [f"Summed run time of the final stage (several runs share a GPU, so GPU-hours are lower): {J.gpu_hours('final'):.1f} hours for training, "
          f"{J.gpu_hours('attribution'):.1f} for attribution."]
    return L


def main():
    R = Results()
    figures(R, os.path.join(J.RESULTS, "figures"))
    path = os.path.join(J.RESULTS, "REPORT.md")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    assert text.count(BEGIN) == text.count(END) == 1, "markers missing in REPORT.md"
    before, after = text.split(BEGIN)[0], text.split(END)[1]
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        f.write(before + BEGIN + "\n\n" + "\n".join(block(R)) + "\n\n" + END + after)
    keys = ["model", "ablation", "level", "n_train", "seed", "config", "test_acc", "val_acc",
            "train_acc", "best_epoch", "epochs", "params", "sec_per_epoch", "peak_mem_gb",
            "job_seconds", "device", "commit"]
    with open(os.path.join(J.RESULTS, "final.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(r for by_seed in R.rows.values() for r in by_seed.values())
    with open(os.path.join(J.RESULTS, "attribution.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["run", "measure", "value"])
        for rs in R.attr.values():
            for r in filter(None, rs):
                for k in ("hit_rate", "chance_hit", "auroc", "near_auroc"):
                    w.writerow([r["run"], k, r[k]])
                for c, v in r.get("switch_off", {}).items():
                    w.writerow([r["run"], "test accuracy, off: " + c, v])
    print(f"REPORT.md: {sum(map(len, R.rows.values()))} runs, {len(R.missing)} missing")


if __name__ == "__main__":
    main()
