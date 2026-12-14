"""Step 4: Paired statistical significance vs tuned HopMasked-bow and vs tuned GCN."""

from __future__ import annotations

import argparse
import glob
import json
import os
import numpy as np
from scipy import stats


def paired_stats(acc_a: list[float], acc_b: list[float]) -> dict:
    """Compute paired mean diff, 95% t-CI, win/tie/loss, paired t-test & Wilcoxon p-values."""
    a = np.asarray(acc_a, dtype=np.float64)
    b = np.asarray(acc_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError(f"Mismatched or empty paired arrays: {a.shape} vs {b.shape}")
    n = len(a)
    diff = a - b
    mean_diff = float(np.mean(diff))
    wins = int(np.sum(diff > 1e-12))
    ties = int(np.sum(np.abs(diff) <= 1e-12))
    losses = int(np.sum(diff < -1e-12))

    if n < 2 or float(np.std(diff, ddof=1)) <= 1e-15:
        ci_low, ci_high = mean_diff, mean_diff
        t_p = 1.0
        w_p = 1.0
    else:
        se = float(np.std(diff, ddof=1)) / np.sqrt(n)
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_low = mean_diff - t_crit * se
        ci_high = mean_diff + t_crit * se
        t_res = stats.ttest_rel(a, b)
        t_p = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0
        nz = diff[np.abs(diff) > 1e-12]
        if len(nz) == 0:
            w_p = 1.0
        else:
            try:
                w_res = stats.wilcoxon(diff, zero_method="wilcox")
                w_p = float(w_res.pvalue) if np.isfinite(w_res.pvalue) else 1.0
            except ValueError:
                w_p = 1.0

    return {
        "n": int(n),
        "mean_diff": mean_diff,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "t_pvalue": t_p,
        "wilcoxon_pvalue": w_p,
    }


def _load_seed_map(run_dir: str) -> dict[int, float]:
    out: dict[int, float] = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "s*.json"))):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("best_test") is not None:
            out[int(d["seed"])] = float(d["best_test"])
    return out


def compute_significance(results_dir: str, splits: list[str] | None = None) -> dict:
    splits = splits or ["planetoid", "random_602020"]
    runs_root = os.path.join(results_dir, "runs")
    ens_path = os.path.join(results_dir, "ensembles.json")
    ensembles = {}
    if os.path.exists(ens_path):
        with open(ens_path, encoding="utf-8") as f:
            ensembles = json.load(f)

    report: dict = {}
    for split in splits:
        methods: dict[str, dict[int, float]] = {}

        # HopMasked + GCN per-seed test accuracies
        for model_key in ("hopmasked", "gcn"):
            mdir = os.path.join(runs_root, model_key, split)
            if not os.path.isdir(mdir):
                continue
            for feat in sorted(os.listdir(mdir)):
                fdir = os.path.join(mdir, feat)
                if not os.path.isdir(fdir):
                    continue
                smap = _load_seed_map(fdir)
                if smap:
                    methods[f"{model_key}:{feat}"] = smap

        # Ensemble per-seed test accuracies (tuned simplex & equal)
        sp_ens = ensembles.get(split, {})
        for ens_name, edata in sp_ens.items():
            if edata.get("status") != "run":
                continue
            for mode_key in ("tuned", "equal"):
                smap = {int(r["seed"]): float(r["test_acc"]) for r in edata[mode_key]["per_seed"]}
                if smap:
                    suffix = "" if mode_key == "tuned" else "_equal"
                    methods[f"ensemble:{ens_name}{suffix}"] = smap

        bow_map = methods.get("hopmasked:bow", {})
        vs_bow = {}
        vs_gcn = {}

        for mname, smap in methods.items():
            if bow_map:
                common = sorted(set(smap) & set(bow_map))
                if common:
                    vs_bow[mname] = paired_stats(
                        [smap[s] for s in common],
                        [bow_map[s] for s in common],
                    )
            if mname.startswith("hopmasked:"):
                feat = mname.split(":", 1)[1]
                gcn_map = methods.get(f"gcn:{feat}")
                if gcn_map:
                    common = sorted(set(smap) & set(gcn_map))
                    if common:
                        vs_gcn[feat] = paired_stats(
                            [smap[s] for s in common],
                            [gcn_map[s] for s in common],
                        )

        report[split] = {"vs_tuned_bow": vs_bow, "vs_gcn": vs_gcn}
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results_dir", default="./results/cora_llm_v2")
    p.add_argument("--splits", nargs="+", default=["planetoid", "random_602020"])
    args = p.parse_args()

    out = compute_significance(args.results_dir, args.splits)
    out_path = os.path.join(args.results_dir, "significance.json")
    os.makedirs(args.results_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[significance] saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
