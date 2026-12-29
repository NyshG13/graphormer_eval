"""Turn the fingerprint_v2 ZINC results into one runs/*.json for the combined report.

The ZINC fingerprint was produced by a separate tool (scripts/fingerprint_v2), which
writes its own folder (results/fingerprints/zinc). This reads that folder and writes
results/fingerprints/runs/zinc_s0.json in the schema fp_report.py expects, so the one
combined report covers ZINC too. Channel names are mapped onto the combined report's
vocabulary; the per-layer rows stay in the ZINC folder only.

    python scripts/fingerprints/zinc_v2_to_run.py --results results/fingerprints
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics as st

# ZINC channel name (fingerprint_v2) -> combined report row name.
MAP = {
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
HEAD_OF = {"heads: hops 1-2": 0, "heads: hops 3-4": 1, "heads: hops 5": 2, "heads: global": 3}

# From the checkpoint and the ZINC run (results/fingerprints/zinc/REPORT.md).
BASE = 0.10413206643052399          # unchanged, re-evaluated = the recorded test score
TRIVIAL = 1.5768                    # the training mean, every graph
CKPT = "checkpoints_zinc_v2_adj_on_path_on_softmax/best_ZINC12k.pt"
REV = "f34ed95"
MACHINE = "vitallab1"
TOOL = "scripts/fingerprint_v2/fingerprint_v2.py (VERSION 1)"
HOP_SETS = [[0, 1, 2], [0, 3, 4], [0, 5], None]
SECONDS = 48.0
DEVICE = "cuda"
TORCH = "1.13.1"


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main(folder):
    src = os.path.join(folder, "zinc")
    scores, shuffles = {}, []
    for r in read(os.path.join(src, "fingerprint.csv")):
        if r["group"] == "layer_heads" or r["channel"] == "nothing off":
            continue
        if r["channel"] == "node (atom) features, shuffled":
            shuffles.append(float(r["test_mae"]))
            continue
        row = MAP.get(r["channel"])
        if row is None:
            raise SystemExit(f"unmapped channel: {r['channel']}")
        scores[f"{row}|{r['mode']}"] = float(r["test_mae"])
    if shuffles:
        scores["node features|shuffle"] = st.mean(shuffles)
    for row, h in HEAD_OF.items():                       # the same numbers, per head
        for how in ("zero", "mean"):
            scores[f"head {h}|{how}"] = scores[f"{row}|{how}"]

    diag, gates, ratio, share = read(os.path.join(src, "diagnostics.csv")), [], [], []
    for lay in sorted({int(r["layer"]) for r in diag}):
        rs = [r for r in diag if int(r["layer"]) == lay]
        gates.append(float(rs[0]["gate"]))
        ratio.append(st.mean(float(r["gp_over_k"]) for r in rs))
        share.append(st.mean(float(r["pv_over_out"]) for r in rs))

    run = {
        "version": 2, "dataset": "zinc", "ckpt": CKPT, "rev": REV, "seed": 0,
        "metric": "MAE", "higher": False, "base": BASE, "recorded": BASE, "trivial": TRIVIAL,
        "scores": scores,
        "summary": {
            "hop_sets": HOP_SETS,
            "head_groups": {k.replace("heads: ", ""): [v] for k, v in HEAD_OF.items()},
            "path_gates": gates, "gcn_share": 0.0, "gcn_size": None,
            "attention_mass": {}, "attention_mass_restricted": {},
            "promoted": [0.0] * len(HOP_SETS),
            "path_over_key_by_layer": [round(v, 3) for v in ratio],
            "path_share_by_layer": [round(v, 3) for v in share],
        },
        "limit": 0, "device": DEVICE, "torch": TORCH, "seconds": SECONDS,
        "machine": MACHINE, "tool": TOOL,
    }
    out = os.path.join(folder, "runs", "zinc_s0.json")
    with open(out, "w") as f:
        json.dump(run, f, indent=1)
    print("wrote", out, "-", len(scores), "scores")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", required=True)
    main(ap.parse_args().results)
