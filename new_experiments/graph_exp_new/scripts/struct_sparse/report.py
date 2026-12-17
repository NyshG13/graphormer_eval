"""Build REPORT.md + results.csv for EXP 1 (Peptides-struct, sparse attention).

    python -m scripts.struct_sparse.report --dir results/struct_sparse

Reads every result JSON the runner wrote and reports: the PART A vs trial #103
sanity check, the decision rule, the final table (test MAE mean+-std, val MAE,
wins/4, paired t-test, params, train time), the tuning table (validation only),
per-layer/head sparsity diagnostics, the extra-random-edge robustness table and
a plain-English verdict per variant.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from statistics import mean, stdev
from typing import Dict, List, Optional

# Make this repo importable however the file is invoked: as a module
# (``python -m scripts.struct_sparse.<name>``) or as a script
# (``python scripts/struct_sparse/<name>.py``), from any working directory.
import os as _os
import sys as _sys

_EXP_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))))
if _EXP_DIR not in _sys.path:
    _sys.path.insert(0, _EXP_DIR)

# Keep every temporary file under $REPO/external/tmp: this VM's /tmp is
# swept while jobs are still running.
from scripts.struct_sparse import scratch as _scratch  # noqa: F401  (sets TMPDIR)


REFERENCE_VAL_MAE = 0.244492
REFERENCE_PARAMS = 850_059
VARIANT_LABEL = {
    "A": "A — softmax (trial #103)",
    "B1": "B1 — entmax",
    "B2": "B2 — IB gate (cost per neighbour)",
    "B3": "B3 — entmax + IB",
}


# ---------------------------------------------------------------------------
def _load(pattern: str) -> List[dict]:
    out = []
    for p in sorted(glob.glob(pattern)):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        r["_path"] = p
        out.append(r)
    return out


def _std(xs: List[float]) -> float:
    return stdev(xs) if len(xs) > 1 else 0.0


def _fmt(x: Optional[float], nd: int = 4) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def hop_sets(max_hops: int = 40, num_heads: int = 16) -> List[List[int]]:
    """#103's head -> hop-set assignment (contiguous, no global heads)."""
    from model_hop_masked_transformer import build_head_hop_sets
    return build_head_hop_sets(max_hops=max_hops, num_heads=num_heads,
                               mode="contiguous", window=1, include_self=True,
                               num_global_heads=0)


def paired_ttest(a: List[float], b: List[float]):
    """Paired t-test on per-seed values (b - a). Returns (t, p) or (None, None)."""
    if len(a) != len(b) or len(a) < 2:
        return None, None
    try:
        from scipy import stats
        res = stats.ttest_rel(b, a)
        return float(res.statistic), float(res.pvalue)
    except Exception:
        return None, None


# ---------------------------------------------------------------------------
def collect(base: str) -> dict:
    data = {
        "A": _load(os.path.join(base, "partA", "A_s*.json")),
        "tune": {k: _load(os.path.join(base, "tune", f"{k}_*.json"))
                 for k in ("B1", "B2", "B3")},
        "final": {k: _load(os.path.join(base, "final", f"{k}_s*.json"))
                  for k in ("B1", "B2", "B3")},
        "robust": _load(os.path.join(base, "robust", "*.json")),
    }
    return data


def _per_seed(runs: List[dict], key: str) -> Dict[int, float]:
    return {r["seed"]: r[key] for r in runs if r.get(key) is not None}


# ---------------------------------------------------------------------------
def section_part_a(A: List[dict]) -> List[str]:
    L = ["## 1. PART A vs Optuna trial #103", ""]
    if not A:
        return L + ["_No PART A results found._", ""]
    vals = [r["best_val_mae"] for r in A]
    per_seed = ", ".join(f"{r['seed']}:{r['best_val_mae']:.4f}" for r in A)
    tests = [r["test_mae"] for r in A if r.get("test_mae") is not None]
    n_params = A[0]["n_params"]
    L += [
        f"- Recorded #103 validation MAE: **{REFERENCE_VAL_MAE:.4f}** "
        f"(best epoch 61, early stop 71, 850,059 params).",
        f"- PART A here, {len(A)} seed{'s' if len(A) != 1 else ''}: validation MAE "
        f"**{mean(vals):.4f} ± {_std(vals):.4f}** "
        f"(per seed: {per_seed}).",
        f"- Parameters: {n_params:,} "
        f"({n_params - REFERENCE_PARAMS:+d} vs #103).",
    ]
    if tests:
        L.append(f"- PART A test MAE: **{mean(tests):.4f} ± {_std(tests):.4f}** "
                 f"(#103 kept no test number — the search tracked validation only).")
    gap = mean(vals) - REFERENCE_VAL_MAE
    tol = max(0.005, _std(vals))
    verdict = ("matches #103 within seed noise" if abs(gap) <= tol
               else "**does NOT match #103** — investigate before reading PART B")
    L += [
        f"- Gap to #103: {gap:+.4f} MAE ({'better' if gap < 0 else 'worse'}); "
        f"{verdict}.",
        "",
        "Known differences from the May-2026 search code, both deliberate:",
        "- `hop_offset_aug_prob=0.0` — the train-time hop-shift augmentation was "
        "added after #103 ran and now defaults to 0.2; PART A switches it off.",
        "- `_build_per_head_mask` now promotes a head to global attention on "
        "graphs whose diameter falls below that head's hop band (those rows "
        "previously contributed zero). This cannot be switched off without "
        "forking the model file, so it applies to A and to every B alike.",
        "",
    ]
    return L


def section_rule() -> List[str]:
    return [
        "## 2. Decision rule (fixed before the results were read)", "",
        "A variant **helps** when both hold:",
        "",
        "1. its mean test MAE is lower than A's by **more than A's seed "
        "standard deviation**, and",
        "2. it is better than A on **at least 3 of the 4 seeds** "
        "(same seed, same data order, paired).",
        "",
        "The paired t-test p-value and wins/4 are also reported. With 4 seeds "
        "both are descriptive, not proof: a p-value from 4 paired runs has very "
        "low power, and no multiple-comparison correction is applied across the "
        "three variants. Validation MAE picked every hyperparameter; test was "
        "read once per final run, from the best-validation checkpoint.",
        "",
    ]


def _b_only_table(final: Dict[str, List[dict]]) -> List[str]:
    """PART B's numbers on their own, for the interim report pushed before A."""
    L = ["PART A (the softmax baseline) has not run yet, so there is nothing to "
         "compare against and the decision rule cannot be applied. PART B's own "
         "numbers so far:", "",
         "| variant | test MAE (mean ± std) | val MAE (mean ± std) | seeds | "
         "params | mean train time (h) |",
         "|---|---|---|---|---|---|"]
    any_rows = False
    for key in ("B1", "B2", "B3"):
        runs = final.get(key) or []
        if not runs:
            L.append(f"| {VARIANT_LABEL[key]} | _not run_ | | | | |")
            continue
        any_rows = True
        t = [r["test_mae"] for r in runs if r.get("test_mae") is not None]
        v = [r["best_val_mae"] for r in runs]
        hours = sum(r.get("train_time_s", 0) for r in runs) / 3600 / len(runs)
        L.append(f"| {VARIANT_LABEL[key]} | "
                 f"{_fmt(mean(t) if t else None)} ± {_std(t):.4f} | "
                 f"{_fmt(mean(v) if v else None)} ± {_std(v):.4f} | "
                 f"{', '.join(str(r['seed']) for r in sorted(runs, key=lambda r: r['seed']))} | "
                 f"{runs[0]['n_params']:,} | {hours:.2f} |")
    L += ["", f"Reference point until PART A lands: trial #103's recorded "
          f"validation MAE, **{REFERENCE_VAL_MAE:.4f}** — a validation number "
          f"from a single run, not a test number and not a seed mean, so treat "
          f"any comparison with it as indicative only.", ""]
    return L if any_rows else L[:2] + ["_No PART B final runs yet._", ""]


def section_final(A: List[dict], final: Dict[str, List[dict]]) -> List[str]:
    n_seeds = len({r["seed"] for r in A})
    L = [f"## 3. Final results ({n_seeds} seed{'s' if n_seeds != 1 else ''} each)", ""]
    a_test = _per_seed(A, "test_mae")
    if not a_test:
        return ["## 3. Final results — PART B only (baseline pending)", ""] \
            + _b_only_table(final)
    a_t = [a_test[s] for s in sorted(a_test)]
    a_std = _std(a_t)

    L += ["| variant | test MAE (mean ± std) | val MAE (mean ± std) | "
          f"wins/{n_seeds} vs A | paired t p | Δ test vs A | params | "
          "mean train time (h) |",
          "|---|---|---|---|---|---|---|---|"]

    rows = [("A", A)] + [(k, final[k]) for k in ("B1", "B2", "B3")]
    for name, runs in rows:
        if not runs:
            L.append(f"| {VARIANT_LABEL[name]} | _missing_ | | | | | | |")
            continue
        t = _per_seed(runs, "test_mae")
        v = _per_seed(runs, "best_val_mae")
        seeds = sorted(set(t) & set(a_test))
        tv = [t[s] for s in sorted(t)]
        vv = [v[s] for s in sorted(v)]
        wins = sum(1 for s in seeds if t[s] < a_test[s])
        _, p = paired_ttest([a_test[s] for s in seeds], [t[s] for s in seeds])
        dt = mean(tv) - mean(a_t) if tv else None
        hours = sum(r.get("train_time_s", 0) for r in runs) / 3600 / max(len(runs), 1)
        L.append(
            f"| {VARIANT_LABEL[name]} | {_fmt(mean(tv) if tv else None)} ± "
            f"{_std(tv):.4f} | {_fmt(mean(vv) if vv else None)} ± {_std(vv):.4f} | "
            f"{'—' if name == 'A' else f'{wins}/{len(seeds)}'} | "
            f"{'—' if name == 'A' else _fmt(p, 3)} | "
            f"{'—' if name == 'A' else f'{dt:+.4f}'} | "
            f"{runs[0]['n_params']:,} | {hours:.2f} |")
    L += ["", f"A's seed std (the threshold in rule 1): **{a_std:.4f}**.", ""]
    if n_seeds < 4:
        L += [f"> Only {n_seeds} seed(s) present, so the decision rule cannot be "
              "evaluated as written (it needs 4). Treat this table as a smoke "
              "test, not a result.", ""]
    L += [
          "Per-seed test MAE:", "",
          "| seed | " + " | ".join(n for n, _ in rows) + " |",
          "|---|" + "---|" * len(rows)]
    for s in sorted(a_test):
        cells = []
        for name, runs in rows:
            t = _per_seed(runs, "test_mae")
            cells.append(_fmt(t.get(s)))
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    L.append("")
    return L


def section_tuning(tune: Dict[str, List[dict]]) -> List[str]:
    L = ["## 4. Tuning (validation MAE only, seed 0, A's config fixed)", ""]
    for key in ("B1", "B2", "B3"):
        runs = tune.get(key) or []
        if not runs:
            L += [f"### {VARIANT_LABEL[key]}", "", "_No tuning runs found._", ""]
            continue
        best = min(runs, key=lambda r: r["best_val_mae"])
        L += [f"### {VARIANT_LABEL[key]}", "",
              "| config | val MAE | best epoch | epochs run |", "|---|---|---|---|"]
        for r in sorted(runs, key=lambda r: r["best_val_mae"]):
            a = r["attention"]
            if key == "B2":
                cfgs = f"β={a['ib_beta']}, r_final={a['ib_r_final']}"
            elif key == "B1":
                mode = a["entmax_alpha_mode"]
                cfgs = (f"α {mode}"
                        + (f"={a['entmax_alpha']}" if mode == "fixed" else "")
                        + f", warmup={a['entmax_warmup_frac']}")
            else:
                cfgs = (f"α {a['entmax_alpha_mode']}, warmup="
                        f"{a['entmax_warmup_frac']}, β={a['ib_beta']}, "
                        f"r_final={a['ib_r_final']}")
            star = " **(chosen)**" if r["_path"] == best["_path"] else ""
            L.append(f"| {cfgs}{star} | {r['best_val_mae']:.4f} | "
                     f"{r['best_epoch']} | {r['epochs_run']} |")
        L.append("")
    return L


def _diag_table(runs: List[dict], keys: List[str], titles: List[str]) -> List[str]:
    """Per-layer/head diagnostics, averaged over the runs that carry them."""
    sets = hop_sets()
    per_run = [r.get("test_diagnostics") or r.get("val_diagnostics_at_best")
               for r in runs]
    per_run = [d for d in per_run if d]
    if not per_run:
        return ["_No diagnostics recorded._", ""]
    n_layers = len(per_run[0])
    n_heads = len(per_run[0][0].get(keys[0], []))
    L = ["| layer | head | hops | " + " | ".join(titles) + " |",
         "|---|---|---|" + "---|" * len(titles)]
    for li in range(n_layers):
        for h in range(n_heads):
            cells = []
            for k in keys:
                vals = [d[li][k][h] for d in per_run if k in d[li]]
                cells.append(f"{mean(vals):.3f}" if vals else "—")
            hops = sets[h]
            span = f"{hops[1]}–{hops[-1]}" if len(hops) > 1 else "self"
            L.append(f"| {li} | {h} | 0,{span} | " + " | ".join(cells) + " |")
    L.append("")
    return L


def _diag_summary(runs: List[dict], keys: List[str], titles: List[str]) -> List[str]:
    """Per-layer means over all heads, and over the far-hop heads (12-15)."""
    per_run = [r.get("test_diagnostics") or r.get("val_diagnostics_at_best")
               for r in runs]
    per_run = [d for d in per_run if d]
    if not per_run:
        return []
    n_layers = len(per_run[0])
    L = ["| layer | " + " | ".join(f"{t} (all heads)" for t in titles)
         + " | " + " | ".join(f"{t} (far hops 12-15)" for t in titles) + " |",
         "|---|" + "---|" * (2 * len(titles))]
    for li in range(n_layers):
        cells_all, cells_far = [], []
        for k in keys:
            vals = [v for d in per_run if k in d[li] for v in d[li][k]]
            far = [v for d in per_run if k in d[li] for v in d[li][k][12:]]
            cells_all.append(f"{mean(vals):.3f}" if vals else "—")
            cells_far.append(f"{mean(far):.3f}" if far else "—")
        L.append(f"| {li} | " + " | ".join(cells_all + cells_far) + " |")
    return L + [""]


def section_diagnostics(A, final) -> List[str]:
    L = ["## 5. Sparsity diagnostics", "",
         "Averaged over the final runs' single test pass (best-validation "
         "checkpoint). `hops` is the head's hop set under #103's contiguous "
         "assignment, so the bottom rows are the far-hop heads.", ""]
    for key in ("B1", "B3"):
        if final.get(key):
            ks = ["alpha", "zero_frac", "entropy"]
            ts = ["α", "% exact zeros", "attention entropy"]
            L += [f"### {VARIANT_LABEL[key]} — learned α, exact zeros, entropy", "",
                  "Per layer (the far-hop heads are the last four of the 16):", ""]
            L += _diag_summary(final[key], ks, ts)
            L += ["<details><summary>Per head</summary>", ""]
            L += _diag_table(final[key], ks, ts)
            L += ["</details>", ""]
    for key in ("B2", "B3"):
        if final.get(key):
            ks = ["p_mean", "p_low_frac", "entropy"]
            ts = ["mean p", "frac p<0.1", "attention entropy"]
            L += [f"### {VARIANT_LABEL[key]} — gate keep-probability", "",
                  "Per layer (the far-hop heads are the last four of the 16):", ""]
            L += _diag_summary(final[key], ks, ts)
            L += ["<details><summary>Per head</summary>", ""]
            L += _diag_table(final[key], ks, ts)
            L += ["</details>", ""]
    if A:
        L += ["### A — reference entropy (softmax, no sparsification)", ""]
        L += _diag_table(A, ["entropy"], ["attention entropy"])
        if len(L) and L[-2].startswith("_No diagnostics"):
            L = L[:-3] + ["_PART A records no diagnostics: the baseline has no "
                          "sparse-attention module._", ""]
    return L


def section_robustness(robust: List[dict]) -> List[str]:
    L = ["## 6. Robustness — extra random edges on the test split", "",
         "Same checkpoints, no retraining; hop masks recomputed from the "
         "perturbed adjacency; one fixed edge seed shared by all variants.", ""]
    if not robust:
        return L + ["_Not run._", ""]
    fracs = sorted({f for r in robust for f in r["by_extra_edge_frac"]},
                   key=float)
    L += ["| variant | " + " | ".join(f"+{float(f):.0%} edges" for f in fracs)
          + " | Δ at +10% |",
          "|---|" + "---|" * (len(fracs) + 1)]
    for key in ("A", "B1", "B2", "B3"):
        runs = [r for r in robust if r["variant"] == key]
        if not runs:
            continue
        cells = []
        for f in fracs:
            vals = [r["by_extra_edge_frac"][f] for r in runs
                    if f in r["by_extra_edge_frac"]]
            cells.append(f"{mean(vals):.4f} ± {_std(vals):.4f}" if vals else "—")
        base = [r["by_extra_edge_frac"].get("0.0") for r in runs]
        hi = [r["by_extra_edge_frac"].get("0.1") for r in runs]
        delta = (mean([h - b for h, b in zip(hi, base) if h and b])
                 if all(hi) and all(base) else None)
        L.append(f"| {VARIANT_LABEL[key]} | " + " | ".join(cells)
                 + f" | {'—' if delta is None else f'{delta:+.4f}'} |")
    L.append("")
    return L


def section_verdict(A, final) -> List[str]:
    L = ["## 7. Verdict", ""]
    a_test = _per_seed(A, "test_mae")
    if not a_test:
        return L + [
            "PART A has not run yet. The decision rule compares each variant "
            "with A on the same seeds, so no verdict can be given — this report "
            "is the PART B half of the experiment.", ""]
    a_t = [a_test[s] for s in sorted(a_test)]
    a_std = _std(a_t)
    for key in ("B1", "B2", "B3"):
        runs = final.get(key) or []
        if not runs:
            L += [f"- **{VARIANT_LABEL[key]}**: not run.", ""]
            continue
        t = _per_seed(runs, "test_mae")
        seeds = sorted(set(t) & set(a_test))
        tv = [t[s] for s in sorted(t)]
        wins = sum(1 for s in seeds if t[s] < a_test[s])
        delta = mean(a_t) - mean(tv)                 # positive = better than A
        _, p = paired_ttest([a_test[s] for s in seeds], [t[s] for s in seeds])
        helps = delta > a_std and wins >= 3
        if helps:
            verdict = (f"**helps**: {delta:.4f} MAE better than A, which is more "
                       f"than A's seed std ({a_std:.4f}), and it wins on "
                       f"{wins}/{len(seeds)} seeds")
        elif delta > 0:
            why = []
            if delta <= a_std:
                why.append(f"the {delta:.4f} MAE gain is within A's seed noise "
                           f"({a_std:.4f})")
            if wins < 3:
                why.append(f"it only wins on {wins}/{len(seeds)} seeds")
            verdict = "**does not help**: " + ", and ".join(why)
        else:
            verdict = (f"**hurts**: {-delta:.4f} MAE worse than A "
                       f"(wins on {wins}/{len(seeds)} seeds)")
        L += [f"- **{VARIANT_LABEL[key]}** — {verdict}. "
              f"Paired t-test p = {_fmt(p, 3)}.", ""]
    L += ["With 4 seeds this is a direction, not a settled result: a variant "
          "that clears the rule is worth more seeds, not a claim.", ""]
    return L


def write_csv(path: str, A, final, tune, robust) -> None:
    rows = []
    for name, runs in [("A", A)] + [(k, final.get(k) or []) for k in ("B1", "B2", "B3")]:
        for r in runs:
            rows.append({
                "stage": "final", "variant": name, "seed": r["seed"],
                "val_mae": r["best_val_mae"], "test_mae": r.get("test_mae"),
                "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                "n_params": r["n_params"],
                "train_time_s": r.get("train_time_s"),
                **{f"attn_{k}": v for k, v in r["attention"].items()},
            })
    for key, runs in (tune or {}).items():
        for r in runs:
            rows.append({
                "stage": "tune", "variant": key, "seed": r["seed"],
                "val_mae": r["best_val_mae"], "test_mae": None,
                "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                "n_params": r["n_params"],
                "train_time_s": r.get("train_time_s"),
                **{f"attn_{k}": v for k, v in r["attention"].items()},
            })
    for r in robust or []:
        for frac, mae in r["by_extra_edge_frac"].items():
            rows.append({"stage": f"robust_extra_edges_{frac}",
                         "variant": r["variant"], "seed": r["seed"],
                         "test_mae": mae})
    if not rows:
        return
    keys = sorted({k for row in rows for k in row})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/struct_sparse")
    args = ap.parse_args()
    base = args.dir
    d = collect(base)

    lines = [
        "# EXP 1 — Peptides-struct: does sparser attention help the "
        "hop-masked transformer?", "",
        "PART A is Optuna trial #103 (`optuna_hop_mask_struct.log`) with the "
        "usual softmax attention. PART B keeps that configuration — seeds, "
        "epochs, optimizer, LR schedule, batch size, data, splits, evaluation "
        "and checkpoint rule — and changes only the attention:", "",
        "- **B1** α-entmax (gradually sparse; fixed or learnable α per head per "
        "layer, annealed from softmax).",
        "- **B2** GSAT-style stochastic attention with an information-bottleneck "
        "penalty — a cost per neighbour.",
        "- **B3** both.", "",
        f"Source: `{base}`. Regenerate with "
        "`python -m scripts.struct_sparse.report --dir " + base + "`.", "",
    ]
    lines += section_part_a(d["A"])
    lines += section_rule()
    lines += section_final(d["A"], d["final"])
    lines += section_tuning(d["tune"])
    lines += section_diagnostics(d["A"], d["final"])
    lines += section_robustness(d["robust"])
    lines += section_verdict(d["A"], d["final"])

    os.makedirs(base, exist_ok=True)
    out_md = os.path.join(base, "REPORT.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    out_csv = os.path.join(base, "results.csv")
    write_csv(out_csv, d["A"], d["final"], d["tune"], d["robust"])
    print(f"wrote {out_md} and {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
