"""Step 5: Summarize all Cora LLM experiments into FINAL.md, FINAL.csv,
planetoid.csv, and random_602020.csv under results/cora_llm/.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import numpy as np

FEATURE_ROWS = [
    "bow",
    "ta_minilm",
    "ta_e5",
    "e_e5",
    "ta_e_e5",
    "kea_e5",
    "p",
    "tape_lm_ta",
    "tape_lm_e",
]
ENSEMBLE_ROWS = ["ens_e5", "ens_tape_lm"]
GCN_FEATS = {"bow", "ta_e5", "ta_e_e5"}


def _load_seed_jsons(directory: str) -> list[dict]:
    paths = sorted(glob.glob(os.path.join(directory, "s*.json")))
    out = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            out.append(json.load(f))
    return out


def _fmt(mean: float | None, std: float | None) -> str:
    if mean is None:
        return "—"
    if std is None:
        return f"{mean:.4f}"
    return f"{mean:.4f} ± {std:.4f}"


def build_split_rows(
    split: str,
    runs_root: str,
    ensembles: dict,
) -> tuple[list[dict], dict | None]:
    """Collect table rows and best-by-validation entry for one split."""
    rows = []
    for feat in FEATURE_ROWS:
        hm_dir = os.path.join(runs_root, "hopmasked", split, feat)
        hm_items = _load_seed_jsons(hm_dir)
        gcn_items = _load_seed_jsons(os.path.join(runs_root, "gcn", split, feat)) if feat in GCN_FEATS else []

        hm_test = [d["best_test"] for d in hm_items] if hm_items else []
        hm_val = [d["best_val"] for d in hm_items] if hm_items else []
        gcn_test = [d["best_test"] for d in gcn_items] if gcn_items else []
        feat_dim = hm_items[0]["feature_dim"] if hm_items else (gcn_items[0]["feature_dim"] if gcn_items else None)

        rows.append({
            "split": split,
            "name": feat,
            "kind": "feature",
            "n_seeds": len(hm_items),
            "hop_test_mean": float(np.mean(hm_test)) if hm_test else None,
            "hop_test_std": float(np.std(hm_test)) if hm_test else None,
            "gcn_test_mean": float(np.mean(gcn_test)) if gcn_test else None,
            "gcn_test_std": float(np.std(gcn_test)) if gcn_test else None,
            "val_mean": float(np.mean(hm_val)) if hm_val else None,
            "val_std": float(np.std(hm_val)) if hm_val else None,
            "feature_dim": feat_dim,
        })

    sp_ens = ensembles.get(split, {})
    for ens_name in ENSEMBLE_ROWS:
        e = sp_ens.get(ens_name, {})
        if e.get("status") == "run" and e.get("n_seeds", 0) > 0:
            rows.append({
                "split": split,
                "name": ens_name,
                "kind": "ensemble",
                "n_seeds": int(e["n_seeds"]),
                "hop_test_mean": float(e["test_mean"]),
                "hop_test_std": float(e["test_std"]),
                "gcn_test_mean": None,
                "gcn_test_std": None,
                "val_mean": float(e["val_mean"]),
                "val_std": float(e["val_std"]),
                "feature_dim": "ensemble",
            })
        else:
            rows.append({
                "split": split,
                "name": ens_name,
                "kind": "ensemble",
                "n_seeds": 0,
                "hop_test_mean": None,
                "hop_test_std": None,
                "gcn_test_mean": None,
                "gcn_test_std": None,
                "val_mean": None,
                "val_std": None,
                "feature_dim": "ensemble",
            })

    valid = [r for r in rows if r["val_mean"] is not None]
    best_by_val = max(valid, key=lambda r: r["val_mean"]) if valid else None
    return rows, best_by_val


def _write_csv(path: str, rows: list[dict]) -> None:
    fields = [
        "split", "name", "kind", "n_seeds",
        "hop_test_mean", "hop_test_std",
        "gcn_test_mean", "gcn_test_std",
        "val_mean", "val_std", "feature_dim",
    ]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _render_md_table(rows: list[dict]) -> list[str]:
    lines = [
        "| Feature / Ensemble | HopMasked Test Acc | GCN Test Acc | Val Acc | Feature Dim |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        dim_str = str(r["feature_dim"]) if r["feature_dim"] is not None else "—"
        lines.append(
            f"| `{r['name']}` | {_fmt(r['hop_test_mean'], r['hop_test_std'])} | "
            f"{_fmt(r['gcn_test_mean'], r['gcn_test_std'])} | "
            f"{_fmt(r['val_mean'], r['val_std'])} | {dim_str} |"
        )
    return lines


def summarize(results_dir: str) -> str:
    """Build FINAL.md and CSVs under results_dir; return path to FINAL.md."""
    runs_root = os.path.join(results_dir, "runs")
    ens_path = os.path.join(results_dir, "ensembles.json")
    zs_path = os.path.join(results_dir, "llm_zeroshot.json")
    kea_path = os.path.join(results_dir, "kea_status.json")
    tuned_path = os.path.join(results_dir, "tuned_hparams.json")

    ensembles, zeroshot, kea, tuned = {}, {}, {"status": "unknown"}, {}
    if os.path.exists(ens_path):
        with open(ens_path, "r", encoding="utf-8") as f:
            ensembles = json.load(f)
    if os.path.exists(zs_path):
        with open(zs_path, "r", encoding="utf-8") as f:
            zeroshot = json.load(f)
    if os.path.exists(kea_path):
        with open(kea_path, "r", encoding="utf-8") as f:
            kea = json.load(f)
    if os.path.exists(tuned_path):
        with open(tuned_path, "r", encoding="utf-8") as f:
            tuned = json.load(f)

    pl_rows, pl_best = build_split_rows("planetoid", runs_root, ensembles)
    r60_rows, r60_best = build_split_rows("random_602020", runs_root, ensembles)

    _write_csv(os.path.join(results_dir, "planetoid.csv"), pl_rows)
    _write_csv(os.path.join(results_dir, "random_602020.csv"), r60_rows)
    _write_csv(os.path.join(results_dir, "FINAL.csv"), pl_rows + r60_rows)

    md = [
        "# Cora LLM Feature Integration — Final Results",
        "",
        "Model config: `HopMaskedTransformerModel` (`K=4`, `hop_mode=file`, "
        "`cora_4hops_ego_biased_8heads.json`, `d=128`, `H=8`, `L=2`, `ffn_ratio=2.0`), "
        "10 seeds per split.",
        "",
        "## LLM & KEA Metadata",
        f"- **LLM zero-shot accuracy (Planetoid test)**: "
        f"{zeroshot.get('planetoid_test_acc', 'N/A'):.4f}" if isinstance(zeroshot.get("planetoid_test_acc"), float)
        else f"- **LLM zero-shot accuracy (Planetoid test)**: {zeroshot.get('planetoid_test_acc', 'N/A')}",
        f"- **LLM zero-shot accuracy (60/20/20 test)**: "
        f"{_fmt(zeroshot.get('random_602020_test_acc_mean'), zeroshot.get('random_602020_test_acc_std'))}",
        f"- **LLM zero-shot accuracy (all {zeroshot.get('n_nodes', 2708)} nodes)**: "
        f"{_fmt(zeroshot.get('all_acc'), None)}",
        f"- **Prediction parse failures**: {zeroshot.get('n_parse_failures', 'N/A')} / {zeroshot.get('n_nodes', 2708)}",
        f"- **KEA status**: `{kea.get('status', 'unknown')}` "
        f"(backend=`{kea.get('backend', 'none')}`, model=`{kea.get('model')}`)",
        "",
        "## Table 1: Planetoid Public Split (140 / 500 / 1000, 10 seeds)",
        *_render_md_table(pl_rows),
        "",
        (
            f"**Best by validation (Planetoid):** `{pl_best['name']}` — "
            f"val = {_fmt(pl_best['val_mean'], pl_best['val_std'])}, "
            f"test = {_fmt(pl_best['hop_test_mean'], pl_best['hop_test_std'])}"
            if pl_best else "**Best by validation (Planetoid):** N/A"
        ),
        "",
        "## Table 2: Random 60/20/20 Split (10 fixed splits × paired seed)",
        *_render_md_table(r60_rows),
        "",
        (
            f"**Best by validation (60/20/20):** `{r60_best['name']}` — "
            f"val = {_fmt(r60_best['val_mean'], r60_best['val_std'])}, "
            f"test = {_fmt(r60_best['hop_test_mean'], r60_best['hop_test_std'])}"
            if r60_best else "**Best by validation (60/20/20):** N/A"
        ),
        "",
    ]

    if tuned:
        md.append("## Validation-Tuned Hyperparameters")
        md.append("| Split:Feature | lr | weight_decay | embed_dropout | tune val acc |")
        md.append("|---|---:|---:|---:|---:|")
        for key in sorted(tuned):
            hp = tuned[key]
            md.append(
                f"| `{key}` | {hp['lr']} | {hp['weight_decay']} | "
                f"{hp['embed_dropout']} | {hp['val_acc']:.4f} |"
            )
        md.append("")

    final_md = os.path.join(results_dir, "FINAL.md")
    os.makedirs(results_dir, exist_ok=True)
    with open(final_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    return final_md


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results_dir", default="./results/cora_llm")
    args = p.parse_args()
    out = summarize(args.results_dir)
    print(f"[summarize] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
