"""Paired-by-seed statistics. Primary family: HopMasked vs GCN, equal_budget, 2 pipelines x 2 settings."""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.llmnb_exp1.core import CFG, PIPELINES, SETTINGS, TUNINGS, read_json, write_json
from scripts.llmnb_exp1.run_experiment import run_path

ALPHA = 0.05


def paired_stats(a, b) -> dict:
    """a - b, paired. p-values are 1.0 when every difference is 0 and None when undefined."""
    d = np.round(np.asarray(a, dtype=float) - np.asarray(b, dtype=float), 6)
    n = len(d)
    out = {"n": n, "mean_diff": float(d.mean()), "wins": int((d > 0).sum()), "ties": int((d == 0).sum()),
           "losses": int((d < 0).sum()), "ci_low": None, "ci_high": None, "p_t": None, "p_wilcoxon": None}
    if n < 2:
        return out
    sd = float(d.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1)) * sd / np.sqrt(n)
    out.update(ci_low=out["mean_diff"] - half, ci_high=out["mean_diff"] + half)
    if not d.any():
        out.update(p_t=1.0, p_wilcoxon=1.0)
        return out
    if sd > 0:  # a constant non-zero difference has no finite t statistic
        out["p_t"] = float(stats.ttest_1samp(d, 0.0).pvalue)
    out["p_wilcoxon"] = float(stats.wilcoxon(d).pvalue)
    return out


def holm(pvals: list[float | None]) -> list[float]:
    """Holm-adjusted p-values. A missing p counts as 1, so the family size never shrinks."""
    p = [1.0 if v is None else v for v in pvals]
    order = sorted(range(len(p)), key=p.__getitem__)
    adj, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def load_accs(out: str, setting: str, pipeline: str, model: str, tuning: str, seeds: list[int]) -> dict[int, dict]:
    paths = {s: run_path(out, setting, pipeline, model, tuning, s) for s in seeds}
    return {s: read_json(p) for s, p in paths.items() if os.path.exists(p)}


def compare(out: str, setting: str, pipeline: str, baseline: str, tuning: str, seeds: list[int]) -> dict:
    hop = load_accs(out, setting, pipeline, "HopMasked", tuning, seeds)
    base = load_accs(out, setting, pipeline, baseline, tuning, seeds)
    common = sorted(set(hop) & set(base))
    rec = {"setting": setting, "pipeline": pipeline, "tuning": tuning, "baseline": baseline,
           "seeds": common, "complete": common == sorted(seeds)}
    for s in common:
        if hop[s]["split_hash"] != base[s]["split_hash"]:
            raise RuntimeError(f"Seed {s} used different splits for HopMasked and {baseline}")
    if common:
        a, b = [hop[s]["test_acc"] for s in common], [base[s]["test_acc"] for s in common]
        rec.update(hop_mean=float(np.mean(a)), base_mean=float(np.mean(b)), **paired_stats(a, b))
    return rec


def verdict(rec: dict) -> str:
    if not rec["complete"]:
        return "incomplete"
    if rec["p_t_holm"] < ALPHA:
        return "better" if rec["mean_diff"] > 0 else "worse"
    return "tied"


def analyse(out: str, seeds: list[int]) -> dict:
    main_base = CFG["primary_baseline"]
    cells = [(p, s) for p in PIPELINES for s in SETTINGS]
    primary = [compare(out, s, p, main_base, "equal_budget", seeds) for p, s in cells]
    for key in ("p_t", "p_wilcoxon"):
        # An incomplete cell cannot support a claim, so it enters the family as p = 1.
        for rec, adj in zip(primary, holm([r.get(key) if r["complete"] else None for r in primary])):
            rec[key + "_holm"] = adj
    for rec in primary:
        rec["verdict"] = verdict(rec)
    secondary = [compare(out, s, p, b, t, seeds)
                 for t in TUNINGS for p, s in cells for b in CFG["models"][p]
                 if b != "HopMasked" and not (t == "equal_budget" and b == main_base)]
    return {"alpha": ALPHA, "seeds": seeds, "primary": primary, "secondary": secondary}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    args = p.parse_args()
    res = analyse(args.out, args.seeds)
    write_json(os.path.join(args.out, "significance.json"), res)
    for r in res["primary"]:
        print(f"[primary] {r['pipeline']}/{r['setting']}: {r['verdict']} diff={r.get('mean_diff')} "
              f"p_holm={r['p_t_holm']:.4f}", flush=True)


if __name__ == "__main__":
    main()
