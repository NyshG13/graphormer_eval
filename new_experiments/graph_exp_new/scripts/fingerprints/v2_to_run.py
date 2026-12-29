"""Turn a fingerprint_v2 result folder into one runs/*.json for the combined report.

ZINC and peptides-func were fingerprinted by a separate tool (scripts/fingerprint_v2)
that writes its own folder (results/fingerprints/zinc, results/fingerprints/peptides_func).
This reads such a folder and writes results/fingerprints/runs/<dataset>_s0.json in the
schema fp_report.py expects, so the one combined report covers them too. Channel names
are mapped onto the combined report's vocabulary; rows that only make sense inside the
dataset's own report (per layer, per head beyond the figure) stay there.

    python scripts/fingerprints/v2_to_run.py --results results/fingerprints --which all
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics as st

# fingerprint_v2 channel name -> combined report row name.
ZINC_MAP = {
    "heads: hops 1-2 head": "heads: hops 1-2",
    "heads: hops 3-4 head": "heads: hops 3-4",
    "heads: hop 5 head": "heads: hops 5",
    "heads: global head": "heads: global",
    "path term, whole": "path term, whole",
    "path term, content only (distance kept)": "path term, content only",
    "path term, bond content": "edge features (in the path term)",
    "adjacency-power blend": "adjacency-power blend",
    "node (atom) features": "node features",
    "everything off": "everything off",
}
# peptides-func has one head per hop, so its groups are what compares with the
# other datasets' hop bins; the single heads only feed the per-head figure.
FUNC_MAP = {
    "heads: hops 1-2 (2 heads)": "heads: hops 1-2",
    "heads: hops 3-5 (3 heads)": "heads: 3-5",
    "heads: hops 6-10 (5 heads)": "heads: 6-10",
    "heads: hops 11-20 (10 heads)": "heads: 11-20",
    "heads: hops 21-29 (9 heads)": "heads: 21-29",
    "heads: global head": "heads: global",
    "path term, whole": "path term, whole",
    "path term, content only (distance kept)": "path term, content only",
    "path term, bond content": "edge features (in the path term)",
    "node (atom) features": "node features",
    "everything off": "everything off",
}

CONFIG = {
    "zinc": dict(
        folder="zinc", dataset="zinc", map=ZINC_MAP,
        # the unchanged re-evaluated score = the recorded one (the gate passed)
        base=0.10413206643052399, trivial=1.5768, higher=False, metric="MAE",
        ckpt="checkpoints_zinc_v2_adj_on_path_on_softmax/best_ZINC12k.pt",
        rev="f34ed95", machine="vitallab1", seconds=48.0, torch="1.13.1",
        tool="fingerprint_v2.py (VERSION 1)",
        hop_sets=[[0, 1, 2], [0, 3, 4], [0, 5], None],
        heads={"heads: hops 1-2 head": 0, "heads: hops 3-4 head": 1,
               "heads: hop 5 head": 2, "heads: global head": 3},
    ),
    "func": dict(
        folder="peptides_func", dataset="func", map=FUNC_MAP,
        base=0.7378865342613383, trivial=0.16465036465036464, higher=True,
        metric="macro AP",
        ckpt="checkpoints_func_v2_on_softmax/best_Peptides-func.pt",
        rev="working tree (uncommitted)", machine="vitallab3", seconds=546.0,
        torch="2.11.0+cu130", tool="fingerprint_v2.py (VERSION 2)",
        hop_sets=[[0, h + 1] for h in range(29)] + [None],
        heads=dict([("heads: hop %d head" % (h + 1), h) for h in range(29)]
                   + [("heads: global head", 29)]),
    ),
}
TOOL_DIR = "scripts/fingerprint_v2/"


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def build(folder, key):
    cfg = CONFIG[key]
    src = os.path.join(folder, cfg["folder"])
    rows = read(os.path.join(src, "fingerprint.csv"))
    score_col = [c for c in rows[0] if c.startswith("test_") and not c.endswith("_std")][0]

    scores, shuffles = {}, []
    for r in rows:
        if r["group"] == "layer_heads" or r["channel"] == "nothing off":
            continue
        value = float(r[score_col])
        if r["channel"].endswith(", shuffled"):
            shuffles.append(value)
            continue
        if r["channel"] in cfg["heads"]:              # per head, for the figure
            scores["head %d|%s" % (cfg["heads"][r["channel"]], r["mode"])] = value
        row = cfg["map"].get(r["channel"])
        if row is None and r["channel"] not in cfg["heads"]:
            raise SystemExit("%s: unmapped channel %r" % (key, r["channel"]))
        if row is not None:
            scores["%s|%s" % (row, r["mode"])] = value
    if shuffles:
        scores["node features|shuffle"] = st.mean(shuffles)

    diag = read(os.path.join(src, "diagnostics.csv"))
    layers = sorted({int(r["layer"]) for r in diag})
    gates, ratio, share = [], [], []
    for lay in layers:
        rs = [r for r in diag if int(r["layer"]) == lay]
        gates.append(float(rs[0]["gate"]))
        ratio.append(st.mean(float(r["gp_over_k"]) for r in rs))
        share.append(st.mean(float(r["pv_over_out"]) for r in rs))
    first = [r for r in diag if int(r["layer"]) == layers[0]]
    by_head = dict(ratio=[float(r["gp_over_k"]) for r in first],
                   share=[float(r["pv_over_out"]) for r in first],
                   out_share=[float(r["out_share"]) for r in first],
                   hops=[r["hops"] for r in first])

    return {
        "version": 2, "dataset": cfg["dataset"], "ckpt": cfg["ckpt"], "rev": cfg["rev"],
        "seed": 0, "metric": cfg["metric"], "higher": cfg["higher"],
        "base": cfg["base"], "recorded": cfg["base"], "trivial": cfg["trivial"],
        "scores": scores,
        "summary": {
            "hop_sets": cfg["hop_sets"],
            "path_gates": gates, "gcn_share": 0.0, "gcn_size": None,
            "attention_mass": {}, "attention_mass_restricted": {},
            "promoted": [0.0] * len(cfg["hop_sets"]),
            "path_over_key_by_layer": [round(v, 3) for v in ratio],
            "path_share_by_layer": [round(v, 3) for v in share],
            "path_by_head": by_head,
        },
        "limit": 0, "device": "cuda", "torch": cfg["torch"], "seconds": cfg["seconds"],
        "machine": cfg["machine"], "tool": TOOL_DIR + cfg["tool"],
    }


def main(folder, which):
    keys = list(CONFIG) if which == "all" else [which]
    for key in keys:
        run = build(folder, key)
        out = os.path.join(folder, "runs", "%s_s0.json" % run["dataset"])
        with open(out, "w") as f:
            json.dump(run, f, indent=1)
        print("wrote", out, "-", len(run["scores"]), "scores")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", required=True)
    ap.add_argument("--which", default="all", choices=["all"] + list(CONFIG))
    a = ap.parse_args()
    main(a.results, a.which)
