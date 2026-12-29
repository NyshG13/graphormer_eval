"""REPORT.md, fingerprint.csv and the figures from results/fingerprints/runs/*.json."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fp_adapters import DATASETS  # noqa: E402

RELIES = 10.0          # % of the gap to trivial, in BOTH versions of "off"
DISAGREE = 10.0        # points between the two versions that get a mark
FEATURE_ROWS = ("node features", "text: title + abstract", "text: LLM explanation")
ORDER = ["heads: self", "heads: 1", "heads: 2", "heads: 3-5", "heads: 6-10", "heads: 11+",
         "heads: global", "messages: self", "messages: 1", "messages: 2", "messages: 3-5",
         "messages: 6-10", "messages: 11+", "messages: global head(s)",
         "all messages between nodes",
         "path term, whole", "path term, content only", "edge features (in the path term)",
         "edge bias", "adjacency-power blend", "node features", "text: title + abstract", "text: LLM explanation",
         "RWSE", "RRWP", "2-hop GCN branch"]
NEVER = ["MERW", "LapPE", "degree scaler"]
INK, MUTED, SURFACE, GRID = "#191919", "#666666", "#ffffff", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def load(folder):
    runs = {}
    for p in sorted(glob.glob(os.path.join(folder, "runs", "*.json"))):
        with open(p) as f:
            r = json.load(f)
        runs.setdefault(r["dataset"], []).append(r)
    return {d: runs[d] for d in DATASETS if d in runs}


def norm(r, score):
    """Drop as % of the gap between the unchanged model and the trivial baseline."""
    return 100.0 * (r["base"] - score) / (r["base"] - r["trivial"])


def cell(runs, row, how):
    """(mean normalised drop, sd, mean raw drop, sd) over seeds, or None."""
    k = f"{row}|{how}"
    if any(k not in r["scores"] for r in runs):
        return None
    n = [norm(r, r["scores"][k]) for r in runs]
    d = [(r["base"] - r["scores"][k]) * (1 if r["higher"] else -1) for r in runs]
    sd = (lambda v: st.stdev(v) if len(v) > 1 else None)
    return st.mean(n), sd(n), st.mean(d), sd(d)


def main_how(row):
    return "shuffle" if row in FEATURE_ROWS else "zero"


def rows_of(data):
    seen = {k.split("|")[0] for rs in data.values() for r in rs for k in r["scores"]}
    mixed = sorted(r for r in seen if r.startswith("heads: hops"))
    order = ORDER[:3] + mixed + ORDER[3:]
    return [r for r in order if r in seen]


def fmt(c, digits=1):
    if c is None:
        return "n/a"
    return f"{c[0]:.{digits}f}" + (f" ± {c[1]:.{digits}f}" if c[1] is not None else "")


def label(row):
    if row.startswith("heads: hops"):
        hops = row[len("heads: hops"):].strip()
        return f"heads: hop {hops}" if "-" not in hops else f"heads: hops (mixed) {hops}"
    return (row.replace("heads: ", "heads: hop ").replace("messages: ", "messages: hop ")
            .replace("hop global", "global").replace("hop self", "self only"))


def column(d, runs):
    """The column header: a single-seed dataset says so, next to its name."""
    return DATASETS[d]["title"] + (" (1 seed)" if len(runs) == 1 else "")


def zinc_profile(runs, rows):
    """The extra paragraph for ZINC: it was run by the other tool, on one seed."""
    r = runs[0]
    has = [x for x in rows if cell(runs, x, main_how(x)) is not None]
    rank = ", ".join(f"{label(x)} ({v:.0f}%)" for v, x in
                     sorted(((robust(runs, x), x) for x in has), reverse=True))
    ratio, share = r["summary"]["path_over_key_by_layer"], r["summary"]["path_share_by_layer"]
    deep = [i for i, v in enumerate(ratio) if v < 2]
    return ["### ZINC", "",
            f"One seed, and run by the separate tool `{r['tool']}` on {r['machine']} "
            f"(code {r['rev']}, the `train_hop_v2` model, checkpoint `{r['ckpt']}`, "
            f"torch {r.get('torch', '?')} on {r['device']}). Its own full tables, including one head off "
            "in one layer at a time, are in [zinc/REPORT.md](zinc/REPORT.md).", "",
            f"Ranked by the smaller of the two versions of off: {rank}. Its own report gives "
            "the same numbers; they can differ by 0.1 point here, which is the rounding of the "
            "MAEs this table was rebuilt from.", "",
            "Bonds reach this model only through the path term, so the path rows carry both the "
            "bond types and the shape of the path. Removing the path content while keeping its "
            "distance costs more than removing the whole term, which says the distance part "
            "alone is a bias the rest of the model was fitted against, not a signal it can use. "
            "Depth is redundant: switching one head off in one layer only never costs more than "
            "4.5% of the gap, so the eight layers cover for each other.", "",
            "Every layer gates the path term on (|g| between 0.80 and 1.01) and the term carries "
            f"{min(share):.0%}-{max(share):.0%} of each head's attention output. What changes "
            "with depth is its weight against the keys: |gP|/|k| is "
            + " / ".join(f"{v:.1f}" for v in ratio)
            + f" from the first layer to the last, so layers 0-{max(0, min(deep) - 1)} are the "
            "ones where the path term dominates the content scores; from layer "
            f"{min(deep)} on the keys have grown and the two are comparable.", ""]


def robust(runs, row):
    """The smaller normalised drop of the versions of 'off' that were run."""
    c = [cell(runs, row, h) for h in ("zero", "mean", "shuffle")]
    c = [x[0] for x in c if x]
    return min(c) if c else 0.0


def relied(runs, rows):
    r = [(robust(runs, x), x) for x in rows]
    return sorted([x for x in r if x[0] >= RELIES], reverse=True)


def profile(d, runs, rows):
    msg = [r for r in rows if not r.startswith("heads:")]
    top = relied(runs, msg)
    if not top:
        return (f"No single channel costs {RELIES:.0f}% of the gap in every version of off: "
                "the information is spread out or redundant.")
    text = ", ".join(f"{label(x)} ({v:.0f}%)" for v, x in top[:4])
    return f"Relies mostly on {text}."


def known(d, runs):
    far = max(robust(runs, "messages: 6-10"), robust(runs, "messages: 11+"))
    near = max(robust(runs, "messages: 1"), robust(runs, "messages: 2"))
    gcn, node = robust(runs, "2-hop GCN branch"), robust(runs, "node features")
    g = robust(runs, "messages: global head(s)")
    def verdict(ok):
        return "**Agrees.**" if ok else "**Disagrees.**"
    if d in ("func", "struct"):
        return (f"{verdict(far >= RELIES)} Known as long-range (LRGB). Messages from 6 or more "
                f"hops away cost at most {far:.0f}% of the gap, from hops 1-2 {near:.0f}%, "
                f"global head(s) {g:.0f}%.")
    if d == "pattern":
        s = max(robust(runs, "RWSE"), robust(runs, "RRWP"))
        return (f"{verdict(max(near, s) >= RELIES)} Known to depend on local structure and "
                f"degree. Hops 1-2 cost {near:.0f}%, RWSE/RRWP {s:.0f}%, global head {g:.0f}%. "
                "Degree has no channel of its own in R7.")
    if d == "zinc":
        e = robust(runs, "edge features (in the path term)")
        n = max(near, robust(runs, "heads: hops 1-2"))
        return (f"{verdict(e >= RELIES)} Known to depend on bonds and rings. Bond types cost "
                f"{e:.0f}%, the near-hop head {n:.0f}%. Rings have no channel of their own, so "
                "this test says nothing about them.")
    ok = node >= RELIES and max(near, gcn) >= RELIES
    return (f"{verdict(ok)} Known to depend on text features and near neighbours. Features cost "
            f"{node:.0f}%, hop 1-2 attention {near:.0f}%, the 2-hop GCN branch {gcn:.0f}%.")


# -------------------------------------------------------------------- figures
def _axes(plt, w, h):
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
    fig, ax = plt.subplots(figsize=(w, h))
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    return fig, ax


def heatmap(plt, data, rows, path):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    fig, ax = _axes(plt, 2.9 + 1.25 * len(data), 1.3 + 0.3 * len(rows))
    for x, (d, runs) in enumerate(data.items()):
        for y, row in enumerate(rows):
            c = cell(runs, row, main_how(row))
            v = 0.0 if c is None else min(max(c[0] / 100, 0.0), 1.0)
            ax.add_patch(Rectangle((x + .015, y + .04), .97, .92, lw=0,
                                   facecolor="#f4f4f4" if c is None else cmap(v)))
            ax.text(x + .5, y + .5, "n/a" if c is None else f"{round(c[0]) + 0}", ha="center",
                    va="center", color="#9c9c9c" if c is None else
                    ("#ffffff" if v > .5 else INK), fontsize=8.5)
    ax.set_xlim(0, len(data))
    ax.set_ylim(len(rows), 0)
    ax.set_xticks([i + .5 for i in range(len(data))])
    ax.set_xticklabels([column(d, r).replace(" (", "\n(") for d, r in data.items()],
                       color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks([i + .5 for i in range(len(rows))])
    ax.set_yticklabels([label(r) for r in rows])
    fig.suptitle("Score lost when one channel is off\n(% of the gap between the model and a "
                 "trivial baseline)", fontsize=10, x=.02, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def head_bars(plt, d, runs, path):
    s = runs[0]["summary"]
    hops = s["hop_sets"]
    order = sorted(range(len(hops)), key=lambda h: (hops[h] is None, max(hops[h] or [0]), h))
    z = [cell(runs, f"head {h}", "zero") for h in order]
    m = [cell(runs, f"head {h}", "mean") for h in order]

    def name(h):
        if hops[h] is None:
            return "global"
        k = [x for x in hops[h] if x > 0]
        return "self" if not k else (str(k[0]) if len(k) == 1 else f"{min(k)}-{max(k)}")
    fig, ax = _axes(plt, max(4.6, 1.2 + .42 * len(order)), 3.1)
    x = range(len(order))
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.bar(x, [c[0] for c in z], width=.62, color=BLUE, label="set to zero",
           yerr=[c[1] or 0 for c in z], error_kw={"ecolor": MUTED, "elinewidth": 1})
    ax.plot(x, [c[0] for c in m], "o", ms=7, color=ORANGE, mec=SURFACE, mew=1.5,
            label="set to its mean")
    ax.axhline(0, color=MUTED, lw=.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels([name(h) for h in order], color=INK, rotation=90 if len(order) > 10 else 0)
    ax.set_xlabel("hops the head attends to (besides the node itself)")
    ax.set_ylabel("score lost (% of gap)")
    ax.set_title(f"{DATASETS[d]['title']}: one head off at a time", loc="left", fontsize=10,
                 color=INK, pad=22)
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8,
              borderaxespad=0.2, handletextpad=.5)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# -------------------------------------------------------------------- report
def build(folder, quick):
    data = load(folder)
    if not data:
        raise SystemExit("no finished runs")
    rows = rows_of(data)
    status = {}
    p = os.path.join(folder, "status.json")
    if os.path.exists(p):
        with open(p) as f:
            status = json.load(f)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None
    os.makedirs(os.path.join(folder, "figures"), exist_ok=True)
    if plt:
        heatmap(plt, data, rows, os.path.join(folder, "figures", "fingerprint.png"))
        for d, runs in data.items():
            head_bars(plt, d, runs, os.path.join(folder, "figures", f"heads_{d}.png"))

    with open(os.path.join(folder, "fingerprint.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "channel", "off_version", "seeds", "normalised_drop_pct",
                    "normalised_sd", "raw_drop", "raw_sd"])
        for d, runs in data.items():
            for k in runs[0]["scores"]:
                row, how = k.split("|")
                c = cell(runs, row, how)
                if c:
                    w.writerow([d, row, how, len(runs)] + [
                        "" if v is None else round(v, 5) for v in c])

    T = [column(d, runs) for d, runs in data.items()]
    done = ", ".join(f"{DATASETS[d]['title']} ({len(runs)} seed"
                     f"{'s' if len(runs) > 1 else ''})" for d, runs in data.items())
    gone = [DATASETS[d]["title"] for d in DATASETS if d not in data]
    out = ["# Signal fingerprints: which channels do the trained models rely on?", "",
           f"**Status:** done - {done}. Missing - "
           + (", ".join(gone) if gone else "nothing") + ".", ""]
    if quick:
        out += ["> **Quick check on 2 test batches. These numbers mean nothing.**", ""]
    out += ["Each row switches one channel of a trained model off at test time. Nothing was "
            "retrained. The numbers are the score lost, as a percentage of the gap between the "
            "unchanged model and a trivial baseline: 0 = no loss, 100 = as bad as trivial. "
            "Mean ± standard deviation over seeds.", ""]
    out += ["## Fingerprint", "", "| channel | " + " | ".join(T) + " |",
            "|---" * (len(T) + 1) + "|"]
    for r in rows:
        cs = []
        for runs in data.values():
            c = cell(runs, r, main_how(r))
            alt = cell(runs, r, "mean")
            mark = " †" if c and alt and abs(c[0] - alt[0]) > DISAGREE else ""
            cs.append(fmt(c) + mark)
        out.append(f"| {label(r)} | " + " | ".join(cs) + " |")
    for r in NEVER:
        out.append(f"| {r} | " + " | ".join(["n/a"] * len(T)) + " |")
    out += ["", "- Channels are set to zero; node and text features are shuffled over all test "
            "nodes (mean of 3 shuffles).",
            "- n/a: the model does not have this channel.",
            f"- †: replacing the channel by its test-set mean gives a result more than "
            f"{DISAGREE:.0f} points away, so read that cell with care (table below).",
            "- **Heads** rows switch whole heads off, grouped by the bin that holds most of the "
            "head's hops. A head that covers several bins equally is listed as mixed.",
            "- **Messages** rows remove what restricted heads receive from nodes at that exact "
            "distance, whichever head carries it. They are the cleaner view of distance.",
            "- **All messages between nodes** turns off every distance, the global heads (their "
            "self part too) and Cora's GCN branch together. Channels can cover for each other "
            "one at a time; this row shows whether the model needs its neighbours' content. "
            "Neighbours still affect how much weight a node gives itself. The row was added "
            "after the first Cora results.",
            "- Drops do not add up: channels overlap, and later layers can make up for a loss.",
            ""]
    if "zinc" in data:
        out[-1:] = ["- **ZINC** has channels the others do not. Bonds reach that model only "
                    "through the path term (`--use_edge_features` and `--use_edge_bias` are both "
                    "off), so its edge-features row is the whole bond signal. The "
                    "adjacency-power blend row removes the score bias only; the hop masks "
                    "themselves stay. A constant bias cancels inside the softmax, so that row's "
                    "mean version equals its zero version.", ""]
    if plt:
        out += ["![Fingerprint heatmap](figures/fingerprint.png)", ""]
    else:
        out += ["Figures were skipped: matplotlib is not installed.", ""]

    out += ["## Profiles", "", f"A model *relies* on a channel when every version of off costs "
            f"at least {RELIES:.0f}% of the gap. This rule was fixed before the runs.", ""]
    for d, runs in data.items():
        out += [f"- **{DATASETS[d]['title']}.** {profile(d, runs, rows)} {known(d, runs)}"]
    out += [""]
    if "zinc" in data:
        out += zinc_profile(data["zinc"], rows)
    out += ["## Sanity checks", "",
            "| dataset | model | seeds | recorded | unchanged, re-evaluated | trivial | "
            "everything off (zero) | everything off (mean) |", "|---" * 8 + "|"]
    for d, runs in data.items():
        def ms(v):
            return f"{st.mean(v):.4f}" + (f" ± {st.stdev(v):.4f}" if len(v) > 1 else "")
        out.append(f"| {DATASETS[d]['title']} | {DATASETS[d]['model']} | {len(runs)} | "
                   + " | ".join(ms(v) for v in (
                       [r["recorded"] if r["recorded"] is not None else float("nan")
                        for r in runs], [r["base"] for r in runs], [r["trivial"] for r in runs],
                       [r["scores"]["everything off|zero"] for r in runs],
                       [r["scores"]["everything off|mean"] for r in runs])) + " |")
    out += ["", "- Trivial: 0.5 for PATTERN; the most common test class for Cora; the same "
            "score for every graph (AP); the training median for peptides-struct and the "
            "training mean for ZINC (MAE).",
            "- With everything off, graph models still see the number of nodes through sum "
            "pooling, so they need not land exactly on trivial. MAE can also end up worse than "
            "trivial, because the output is then a constant the model never learned to use.",
            "- A checkpoint is used only if the unchanged model gives its recorded score.", ""]
    missing = [DATASETS[d]["title"] for d in DATASETS if d not in data]
    if missing:
        out += [f"**Not covered: {', '.join(missing)}** (no usable checkpoint).", ""]
    if status.get("failed"):
        out += [f"**Failed checkpoints:** {', '.join(status['failed'])}.", ""]
    if "cora_pub" in data or "cora_602020" in data:
        out += ["Cora uses the **v1** models. The reported v2 models were saved without weights; "
                "v1 has the same architecture and features with slightly different tuning.", ""]

    out += ["## Replaced by the mean instead of zero", "",
            "| channel | " + " | ".join(T) + " |", "|---" * (len(T) + 1) + "|"]
    for r in rows:
        out.append(f"| {label(r)} | " + " | ".join(fmt(cell(x, r, "mean"))
                                                    for x in data.values()) + " |")
    out += ["", "RRWP is a bias on the attention scores, and a constant bias cancels in the "
            "softmax, so its mean version equals zero.", "",
            "## Loss in each dataset's own metric", "",
            "Positive = worse than the unchanged model.", "",
            "| channel | " + " | ".join(f"{DATASETS[d]['title']} ({DATASETS[d]['metric']})"
                                         for d in data) + " |", "|---" * (len(T) + 1) + "|"]
    for r in rows:
        cs = []
        for x in data.values():
            c = cell(x, r, main_how(r))
            cs.append("n/a" if c is None else f"{c[2]:.4f}" + (
                f" ± {c[3]:.4f}" if c[3] is not None else ""))
        out.append(f"| {label(r)} | " + " | ".join(cs) + " |")

    out += ["", "## Learned gates and attention", "", "Averages over seeds.", ""]
    for d, runs in data.items():
        s = [r["summary"] for r in runs]
        g = [st.mean(abs(x["path_gates"][i]) for x in s) for i in range(len(s[0]["path_gates"]))]
        mass = {b: st.mean(x["attention_mass_restricted"].get(b, 0) for x in s)
                for b in s[0]["attention_mass_restricted"]}
        prom = [st.mean(x["promoted"][h] for x in s) for h in range(len(s[0]["promoted"]))]
        pr = [f"head {h} ({v:.0%})" for h, v in enumerate(prom)
              if s[0]["hop_sets"][h] is not None and v > .05]
        out += [f"- **{DATASETS[d]['title']}.** |path gate| per layer: "
                + (" / ".join(f"{v:.3f}" for v in g) if g else "n/a")
                + ". MERW gate and degree-scaler theta2: n/a."
                + (f" GCN branch: fixed weight {s[0]['gcn_share']:.2f}; its values are "
                   f"{st.mean(x.get('gcn_size') or 0 for x in s):.3f} times the size (RMS) of "
                   "the last transformer layer's output."
                   if s[0]["gcn_share"] else "")
                + " Attention mass of the restricted heads by distance: "
                + (", ".join(f"{k} {v:.0%}" for k, v in mass.items() if v >= .005)
                   if mass else "not measured") + "."
                + (" Share of each head's attention output carried by the path term, per layer: "
                   + " / ".join(f"{v:.2f}" for v in s[0]["path_share_by_layer"])
                   + "; |gP|/|k| per layer: "
                   + " / ".join(f"{v:.1f}" for v in s[0]["path_over_key_by_layer"]) + "."
                   if s[0].get("path_share_by_layer") else "")
                + (" Restricted heads that act as global heads, because a graph has no pair at "
                   f"their distances (share of graphs): {', '.join(pr)}." if pr else "")]
    out += ["", "## One head off at a time", ""]
    for d, runs in data.items():
        if plt:
            out += [f"![{DATASETS[d]['title']} heads](figures/heads_{d}.png)", ""]
        out += [f"**{DATASETS[d]['title']}**", "", "| head | hops | zero | mean |", "|---|---|---|---|"]
        for h, hs in enumerate(runs[0]["summary"]["hop_sets"]):
            out.append(f"| {h} | {'global' if hs is None else ', '.join(map(str, hs))} | "
                       f"{fmt(cell(runs, f'head {h}', 'zero'))} | "
                       f"{fmt(cell(runs, f'head {h}', 'mean'))} |")
        out.append("")
    out += ["## How it was run", ""]
    for d, runs in data.items():
        out.append(f"- {DATASETS[d]['title']}: code {', '.join(sorted({r['rev'] for r in runs}))},"
                   f" {', '.join(r['ckpt'] for r in runs)};"
                   f" {sum(r['seconds'] for r in runs) / 60:.0f} min in total on "
                   f"{runs[0]['device']}"
                   + (f" on {runs[0]['machine']}" if runs[0].get("machine") else "")
                   + (f", with {runs[0]['tool']}" if runs[0].get("tool") else "") + ".")
    with open(os.path.join(folder, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("wrote", os.path.join(folder, "REPORT.md"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", required=True)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    build(a.results, a.quick)
