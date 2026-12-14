"""Step 5: Generate results/cora_llm_v2/FINAL.md and CSVs comparing v2 vs v1, bow, and GCN."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts.cora_llm_v2.runner_common import V2_HOPMASKED_VARIANTS

ENSEMBLE_ORDER = [
    ("ens_bow_ta_e", "ens {bow,ta_e5,e_e5}"),
    ("ens_bow_tae", "ens {bow,ta_e_e5}"),
    ("ens_ta_e", "ens {ta_e5,e_e5}"),
    ("ens_bow_fused", "ens {bow,best_fused}"),
]


def _load_v1_lookup(v1_csv_path: str) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    if not os.path.exists(v1_csv_path):
        return out
    with open(v1_csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[(r["split"], r["name"])] = r
    return out


def _v1_ref_test(v1: dict, split: str, model_key: str, feat: str) -> float | None:
    if model_key == "hopmasked":
        base = feat.split("__", 1)[0]
        row = v1.get((split, base))
        val = row.get("hop_test_mean") if row else None
        return float(val) if val not in (None, "", "None") else None
    if model_key == "gcn":
        base = feat.split("__", 1)[0]
        row = v1.get((split, base))
        val = row.get("gcn_test_mean") if row else None
        return float(val) if val not in (None, "", "None") else None
    if model_key == "ensemble":
        row = v1.get((split, "ens_e5"))
        val = row.get("hop_test_mean") if row else None
        return float(val) if val not in (None, "", "None") else None
    return None


def _load_run_jsons(run_dir: str) -> list[dict]:
    items = []
    for p in sorted(glob.glob(os.path.join(run_dir, "s*.json"))):
        with open(p, encoding="utf-8") as f:
            items.append(json.load(f))
    return items


def _fmt_acc(m: float | None, s: float | None) -> str:
    if m is None:
        return "—"
    return f"{m:.4f}" if s is None else f"{m:.4f} ± {s:.4f}"


def _fmt_delta(d: float | None) -> str:
    return "—" if d is None else f"{d:+.4f}"


def _fmt_ci(sig: dict | None) -> str:
    if not sig:
        return "—"
    return f"{sig['mean_diff']:+.4f} [{sig['ci_low']:+.4f}, {sig['ci_high']:+.4f}]"


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    return f"{p:.4f}"


def _build_split_rows(
    split: str,
    results_dir: str,
    configs_dir: str,
    v1: dict,
    ensembles: dict,
    significance: dict,
) -> tuple[list[dict], dict | None]:
    runs_root = os.path.join(results_dir, "runs")
    sp_sig = significance.get(split, {}).get("vs_tuned_bow", {})
    rows: list[dict] = []

    def _make_row(
        label: str,
        method_id: str,
        model_key: str,
        feat: str,
        test_accs: list[float],
        val_accs: list[float],
        input_dim: int | str,
        n_params: int | str,
    ) -> dict:
        t_m = float(np.mean(test_accs))
        t_s = float(np.std(test_accs))
        v_m = float(np.mean(val_accs))
        v_s = float(np.std(val_accs))
        v1_ref = _v1_ref_test(v1, split, model_key, feat)
        dv1 = (t_m - v1_ref) if v1_ref is not None else None
        sig = sp_sig.get(method_id)
        return {
            "split": split,
            "method": label,
            "method_id": method_id,
            "model_key": model_key,
            "feat": feat,
            "n_seeds": len(test_accs),
            "test_mean": t_m,
            "test_std": t_s,
            "val_mean": v_m,
            "val_std": v_s,
            "delta_v1": dv1,
            "delta_bow_mean": sig["mean_diff"] if sig else None,
            "delta_bow_ci_low": sig["ci_low"] if sig else None,
            "delta_bow_ci_high": sig["ci_high"] if sig else None,
            "wins": sig["wins"] if sig else None,
            "ties": sig["ties"] if sig else None,
            "losses": sig["losses"] if sig else None,
            "p_ttest": sig["t_pvalue"] if sig else None,
            "p_wilcoxon": sig["wilcoxon_pvalue"] if sig else None,
            "input_dim": input_dim,
            "params": n_params,
        }

    # 1. HopMasked methods
    for feat in V2_HOPMASKED_VARIANTS:
        items = _load_run_jsons(os.path.join(runs_root, "hopmasked", split, feat))
        if not items:
            continue
        rows.append(_make_row(
            f"HopMasked `{feat}`", f"hopmasked:{feat}", "hopmasked", feat,
            [d["best_test"] for d in items],
            [d["best_val"] for d in items],
            items[0]["feature_dim"], items[0]["n_params"],
        ))

    # 2. GCN methods (bow, ta_e5, best_fused)
    best_fused_path = os.path.join(configs_dir, f"best_fused_{split}.json")
    best_fused = None
    if os.path.exists(best_fused_path):
        with open(best_fused_path, encoding="utf-8") as f:
            best_fused = json.load(f)["best_fused"]
    gcn_feats = ["bow", "ta_e5"] + ([best_fused] if best_fused else [])
    for feat in gcn_feats:
        items = _load_run_jsons(os.path.join(runs_root, "gcn", split, feat))
        if not items:
            continue
        rows.append(_make_row(
            f"GCN `{feat}`", f"gcn:{feat}", "gcn", feat,
            [d["best_test"] for d in items],
            [d["best_val"] for d in items],
            items[0]["feature_dim"], items[0]["n_params"],
        ))

    # 3. Ensembles (simplex-tuned + equal-weight)
    sp_ens = ensembles.get(split, {})
    for ens_key, disp in ENSEMBLE_ORDER:
        ed = sp_ens.get(ens_key, {})
        if ed.get("status") != "run":
            continue
        comps = "+".join(ed["components"])
        for mode_key, tag, id_suf in [
            ("tuned", f"simplex {ed['tuned']['weights']}", ""),
            ("equal", "equal", "_equal"),
        ]:
            ps = ed[mode_key]["per_seed"]
            rows.append(_make_row(
                f"{disp} ({tag}; {comps})",
                f"ensemble:{ens_key}{id_suf}",
                "ensemble", ens_key,
                [r["test_acc"] for r in ps],
                [r["val_acc"] for r in ps],
                "ensemble", "ensemble",
            ))

    best_by_val = max(rows, key=lambda r: r["val_mean"]) if rows else None
    return rows, best_by_val


def _plain_summary_lines(split: str, rows: list[dict], sig_split: dict, best_by_val: dict | None) -> list[str]:
    by_id = {r["method_id"]: r for r in rows}
    hm_rows = [r for r in rows if r["model_key"] == "hopmasked"]
    gcn_rows = [r for r in rows if r["model_key"] == "gcn"]
    ens_rows = [r for r in rows if r["model_key"] == "ensemble" and not r["method_id"].endswith("_equal")]

    hm_best = max(hm_rows, key=lambda r: r["val_mean"]) if hm_rows else None
    gcn_best = max(gcn_rows, key=lambda r: r["val_mean"]) if gcn_rows else None
    bow_hm = by_id.get("hopmasked:bow")

    lines = []
    if best_by_val:
        lines.append(
            f"1. On `{split}`, **{best_by_val['method']}** ranks highest by validation accuracy "
            f"(val `{best_by_val['val_mean']:.4f}`, test `{best_by_val['test_mean']:.4f} ± {best_by_val['test_std']:.4f}`)."
        )
    if hm_best and bow_hm:
        d_vs_bow = hm_best["test_mean"] - bow_hm["test_mean"]
        p_t = hm_best["p_ttest"]
        lines.append(
            f"2. Among single HopMasked models, `{hm_best['feat']}` changes test accuracy by `{d_vs_bow:+.4f}` "
            f"vs tuned BoW (`{bow_hm['test_mean']:.4f}`, wins `{hm_best['wins']}/{hm_best['n_seeds']}`, paired t p=`{p_t:.4f}`)."
        )
    if hm_best and gcn_best:
        lines.append(
            f"3. Best HopMasked (`{hm_best['feat']}` test `{hm_best['test_mean']:.4f}`) vs best tuned GCN "
            f"(`{gcn_best['feat']}` test `{gcn_best['test_mean']:.4f}`): diff `{(hm_best['test_mean'] - gcn_best['test_mean']):+.4f}`"
            + (f"; best simplex ensemble `{max(ens_rows, key=lambda r: r['val_mean'])['test_mean']:.4f}`." if ens_rows else ".")
        )
    return lines[:3]


def summarize_v2(
    results_dir: str,
    configs_dir: str,
    v1_csv_path: str = "./results/cora_llm/FINAL.csv",
) -> str:
    v1 = _load_v1_lookup(v1_csv_path)
    ens_path = os.path.join(results_dir, "ensembles.json")
    sig_path = os.path.join(results_dir, "significance.json")
    ensembles, significance = {}, {}
    if os.path.exists(ens_path):
        with open(ens_path, encoding="utf-8") as f:
            ensembles = json.load(f)
    if os.path.exists(sig_path):
        with open(sig_path, encoding="utf-8") as f:
            significance = json.load(f)

    all_rows: list[dict] = []
    md = [
        "# Cora LLM v2 — Fair Tuning, Fusion & Ensembles Final Results",
        "",
        "Model backbone, hop masks (`cora_4hops_ego_biased_8heads.json`, `K=4`, `d=128`, `H=8`, `L=2`), "
        "and splits (`planetoid` 10 seeds, `random_602020` 10 fixed splits) unchanged from v1.",
        "",
    ]

    csv_fields = [
        "split", "method", "method_id", "model_key", "feat", "n_seeds",
        "test_mean", "test_std", "val_mean", "val_std", "delta_v1",
        "delta_bow_mean", "delta_bow_ci_low", "delta_bow_ci_high",
        "wins", "ties", "losses", "p_ttest", "p_wilcoxon", "input_dim", "params",
    ]

    def _write_csv(path: str, rows: list[dict]) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=csv_fields)
            w.writeheader()
            for r in rows:
                w.writerow(r)

    for idx, (split, title) in enumerate([
        ("planetoid", "Table 1: Planetoid Public Split (140 / 500 / 1000, 10 seeds)"),
        ("random_602020", "Table 2: Random 60/20/20 Split (10 fixed splits × paired seed)"),
    ], start=1):
        rows, best_by_val = _build_split_rows(split, results_dir, configs_dir, v1, ensembles, significance)
        all_rows.extend(rows)
        _write_csv(os.path.join(results_dir, f"{split}.csv"), rows)

        md.append(f"## {title}")
        md.append(
            "| Method | Test Acc | Val Acc | Δ vs v1 | Δ vs tuned bow [95% CI] | "
            "wins/10 | p (t-test) | p (Wilcoxon) | Input Dim | Params |"
        )
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            wins_str = f"{r['wins']}/{r['n_seeds']}" if r["wins"] is not None else "—"
            sig_obj = None
            if r["delta_bow_mean"] is not None:
                sig_obj = {
                    "mean_diff": r["delta_bow_mean"],
                    "ci_low": r["delta_bow_ci_low"],
                    "ci_high": r["delta_bow_ci_high"],
                }
            md.append(
                f"| {r['method']} | {_fmt_acc(r['test_mean'], r['test_std'])} | "
                f"{_fmt_acc(r['val_mean'], r['val_std'])} | {_fmt_delta(r['delta_v1'])} | "
                f"{_fmt_ci(sig_obj)} | {wins_str} | {_fmt_p(r['p_ttest'])} | "
                f"{_fmt_p(r['p_wilcoxon'])} | {r['input_dim']} | {r['params']} |"
            )
        md.append("")
        if best_by_val:
            md.append(
                f"**Best by validation ({split}):** {best_by_val['method']} — "
                f"val = {_fmt_acc(best_by_val['val_mean'], best_by_val['val_std'])}, "
                f"test = {_fmt_acc(best_by_val['test_mean'], best_by_val['test_std'])}"
            )
            md.append("")
        for ln in _plain_summary_lines(split, rows, significance.get(split, {}), best_by_val):
            md.append(ln)
        md.append("")

        # Paired HopMasked vs GCN (same features)
        vs_gcn = significance.get(split, {}).get("vs_gcn", {})
        if vs_gcn:
            md.append(f"### HopMasked vs. Tuned GCN (Same Features, {split})")
            md.append("| Feature | Δ (HopMasked − GCN) [95% CI] | W/T/L | p (t-test) | p (Wilcoxon) |")
            md.append("|---|---:|---:|---:|---:|")
            for feat, sg in vs_gcn.items():
                md.append(
                    f"| `{feat}` | {_fmt_ci(sg)} | {sg['wins']}/{sg['ties']}/{sg['losses']} | "
                    f"{_fmt_p(sg['t_pvalue'])} | {_fmt_p(sg['wilcoxon_pvalue'])} |"
                )
            md.append("")

    # Tuned Hyperparameters Section
    cfg_paths = sorted(glob.glob(os.path.join(configs_dir, "best_*.json")))
    cfg_paths = [p for p in cfg_paths if not os.path.basename(p).startswith("best_fused_")]
    if cfg_paths:
        md.append("## Tuned Hyperparameters (Optuna TPE, Validation Only)")
        md.append("| Model | Feature | Split | Tune Val Acc | Hyperparameters |")
        md.append("|---|---|---|---:|---|")
        for cp in cfg_paths:
            with open(cp, encoding="utf-8") as f:
                c = json.load(f)
            hp_str = ", ".join(f"{k}={v}" for k, v in sorted(c["hparams"].items()))
            md.append(f"| `{c['model']}` | `{c['feat_spec']}` | `{c['split']}` | {c['val_acc']:.4f} | `{hp_str}` |")
        md.append("")

    _write_csv(os.path.join(results_dir, "FINAL.csv"), all_rows)
    final_md = os.path.join(results_dir, "FINAL.md")
    with open(final_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    return final_md


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results_dir", default="./results/cora_llm_v2")
    p.add_argument("--configs_dir", default="./configs/cora_llm_v2")
    p.add_argument("--v1_csv", default="./results/cora_llm/FINAL.csv")
    args = p.parse_args()

    out = summarize_v2(args.results_dir, args.configs_dir, args.v1_csv)
    print(f"[summarize_v2] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
