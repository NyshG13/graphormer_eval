"""Write REPORT.md, summary.csv and trials.csv from whatever results exist."""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.llmnb_exp1.core import CFG, PIPELINES, SETTINGS, TUNINGS, read_json
from scripts.llmnb_exp1.run_experiment import grid_configs, grid_path, key_of, select_grid, tuned_path
from scripts.llmnb_exp1.significance import analyse, load_accs

NAMES = {"gnn_llmemb": "GNN_LLMEmb", "tape": "TAPE", "semi": "semi-supervised", "sup": "supervised"}
DEVIATIONS = os.path.join(ROOT, "docs", "LLMNB_EXP1_DEVIATIONS.md")


def ms(v, ddof: int = 1) -> str:
    v = np.asarray(list(v), dtype=float)
    return f"{v.mean():.2f} ± {(v.std(ddof=ddof) if len(v) > 1 else 0.0):.2f}"


def table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(str(c) for c in r) + " |" for r in rows), ""]


def fmt_p(p) -> str:
    return "n/a" if p is None else f"{p:.4f}"


def cell(p: str, s: str) -> str:
    return f"{NAMES[p]}, {NAMES[s]}"


def reproduction(out: str, seeds: list[int]) -> list[str]:
    rows = []
    for p in PIPELINES:
        # Their GNN script reports np.std (ddof=0), their TAPE script pandas .std() (ddof=1).
        ddof = 0 if p == "gnn_llmemb" else 1
        for s in SETTINGS:
            pub, std = CFG["published_numbers"][f"{s}/{p}"]
            path = grid_path(out, s, p, "GCN")
            try:
                chosen = select_grid(out, s, p, "GCN", seeds)
            except FileNotFoundError:
                rows.append([cell(p, s), f"{pub} ± {std}", "MISSING", "", "", "", ""])
                continue
            entries = [e for e in read_json(path).values() if all(str(x) in e["test"] for x in seeds)]
            acc = [chosen["test"][str(x)] for x in seeds]
            default = {**CFG["gnn_fixed"][p], **CFG["script_default"][f"{s}/{p}"]}
            dflt = next((e for e in entries if key_of(e["config"]) == key_of(default)), None)
            top = max(np.mean([e["test"][str(x)] for x in seeds]) for e in entries)
            diff = float(np.mean(acc)) - pub
            rows.append([cell(p, s), f"{pub} ± {std}", ms(acc, ddof), f"{diff:+.2f}",
                         "yes" if abs(diff) <= std else "**NO**",
                         ms((dflt["test"][str(x)] for x in seeds), ddof) if dflt else "n/a",
                         f"{top:.2f} ({len(entries)}/{len(grid_configs(s, p))})"])
    return ["## Step 0: reproduction check (GCN)", "",
            *table(["Pipeline, setting", "Published", "Ours (grid, chosen by val)", "Diff", "Within published std",
                    "Ours (their script's default config)", "Best grid config by test (configs run)"], rows),
            "The last column is a diagnostic only. Their grid-search CSV records test accuracy and no validation "
            "accuracy, so it shows how far choosing by test could move the number. Nothing else here uses it.", ""]


def results(out: str, seeds: list[int]) -> tuple[list[str], list[dict]]:
    lines, rows_csv = ["## Results", ""], []
    for p in PIPELINES:
        for s in SETTINGS:
            for t in TUNINGS:
                rows = []
                for m in CFG["models"][p]:
                    runs = list(load_accs(out, s, p, m, t, seeds).values())
                    if not runs:
                        rows.append([m, "MISSING", "", "", "", "", ""])
                        continue
                    ran = [(r["epochs_run"][k], r["max_epochs"]) for r in runs for k in r["epochs_run"]]
                    capped = sum(a >= b for a, b in ran)
                    best = [e for r in runs for e in r["best_epoch"].values()]
                    params = "/".join(str(x) for x in sorted({r["n_params"] for r in runs}))
                    rows.append([m, ms(r["test_acc"] for r in runs), ms(r["val_acc"] for r in runs), params,
                                 f"{np.mean([r['train_time'] for r in runs]):.1f}",
                                 f"{np.median(best):.0f}", f"{capped}/{len(ran)}"])
                    te, va = [r["test_acc"] for r in runs], [r["val_acc"] for r in runs]
                    f1 = [r["test_macro_f1"] for r in runs]
                    sd = (lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
                    rows_csv.append({
                        "pipeline": p, "setting": s, "tuning": t, "model": m, "n": len(runs),
                        "test_mean": round(float(np.mean(te)), 3), "test_std": round(sd(te), 3),
                        "val_mean": round(float(np.mean(va)), 3), "val_std": round(sd(va), 3),
                        "macro_f1_mean": round(float(np.mean(f1)), 3), "n_params": params,
                        "train_time_s": round(float(np.mean([r["train_time"] for r in runs])), 2)})
                note = " (primary)" if t == "equal_budget" else " (secondary)"
                lines += [f"### {cell(p, s)}: `{t}`{note}", "",
                          *table(["Model", "Test acc (%)", "Val acc (%)", "Params", "Train time (s)",
                                  "Median best epoch", "Trainings that hit the epoch cap"], rows)]
    lines += ["± is the sample standard deviation over seeds. TAPE params and time are summed over its two GNNs.", ""]
    return lines, rows_csv


def stat_rows(recs: list[dict], primary: bool) -> list[list]:
    rows = []
    for r in recs:
        where = cell(r["pipeline"], r["setting"])
        head = [where] if primary else [where, r["tuning"], r["baseline"]]
        if "mean_diff" not in r:
            rows.append([*head, "MISSING", "", "", "", "", *(["", "", r["verdict"]] if primary else [])])
            continue
        ci = "n/a" if r["ci_low"] is None else f"[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]"
        row = [*head, f"{r['mean_diff']:+.2f}", ci, f"{r['wins']}/{r['n']}" + (f" ({r['ties']} ties)" if r["ties"] else ""),
               fmt_p(r["p_t"]), fmt_p(r["p_wilcoxon"])]
        if primary:
            row += [fmt_p(r["p_t_holm"]), fmt_p(r["p_wilcoxon_holm"]), f"**{r['verdict']}**"]
        rows.append(row)
    return rows


def sentence(r: dict) -> str:
    where = cell(r["pipeline"], r["setting"])
    if "mean_diff" not in r:
        return f"- **{where}: no verdict.** Results are missing."
    if not r["complete"]:
        return f"- **{where}: no verdict.** Only {r['n']} paired seeds finished."
    nums = (f"HopMasked {r['hop_mean']:.2f}% vs {r['baseline']} {r['base_mean']:.2f}%, difference "
            f"{r['mean_diff']:+.2f} points, 95% CI [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}], "
            f"Holm p = {fmt_p(r['p_t_holm'])}")
    tail = {"better": "HopMasked is significantly more accurate.",
            "worse": "HopMasked is significantly less accurate.",
            "tied": "No significant difference was detected. This does not prove the models are equal: "
                    "the CI shows which differences remain possible."}[r["verdict"]]
    return f"- **{where}: HopMasked {r['verdict']}.** {nums}. {tail}"


def decision(primary: list[dict]) -> list[str]:
    v = [r["verdict"] for r in primary]
    n = {k: v.count(k) for k in ("better", "tied", "worse", "incomplete")}
    if n["incomplete"]:
        e2 = e4 = "**Hold.** Some primary comparisons are incomplete. Re-run `run.sh` (it resumes) before deciding."
    elif n["better"] and not n["worse"]:
        e2 = "**Supported.** HopMasked wins at least one primary comparison and loses none."
        e4 = "**Supported.** There is a gain to explain, so an ablation can show which component causes it."
    elif n["better"] and n["worse"]:
        e2 = "**Mixed.** Continue only in the pipelines and settings where HopMasked wins, and report the losses."
        e4 = "**Supported, as a diagnosis.** An ablation could show why the result changes between settings."
    elif n["worse"]:
        e2 = ("**Not supported.** HopMasked loses at least one primary comparison and wins none. "
              "Fix the model or its tuning first.")
        e4 = "**Only as a diagnosis** of what hurts. There is no gain to attribute to the hop masks."
    else:
        e2 = ("**Not supported as a claim of superiority.** Every primary comparison is tied. If the CIs still include "
              "differences you care about, add seeds first (`RUNS=10`). Continuing is reasonable only if your "
              "claim is parity, or if the full approach adds something beyond the GNN swap.")
        e4 = ("**Low priority.** With no detected gain there is nothing to attribute. An ablation could still test "
              "whether hop masks matter inside HopMasked, but it would need more seeds.")
    return ["## Decision guide", "",
            f"Primary comparisons: {n['better']} better, {n['tied']} tied, {n['worse']} worse, "
            f"{n['incomplete']} incomplete.", "",
            f"- **EXP2 (my full approach on LLMNodeBed's protocol):** {e2}",
            f"- **EXP4 (ablation):** {e4}", ""]


def export_trials(out: str) -> None:
    import optuna
    db = os.path.join(out, "optuna.db")
    if not os.path.exists(db):
        return
    storage = "sqlite:///" + os.path.abspath(db).replace("\\", "/")
    with open(os.path.join(out, "trials.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["study", "trial", "state", "val_acc", "params"])
        for name in sorted(optuna.get_all_study_names(storage)):
            for t in optuna.load_study(study_name=name, storage=storage).trials:
                w.writerow([name, t.number, t.state.name, t.value, key_of(t.params)])


def tuned_section(out: str, seeds: list[int]) -> list[str]:
    rows = []
    for p in PIPELINES:
        for s in SETTINGS:
            for m in CFG["models"][p]:
                path = tuned_path(out, s, p, m)
                if os.path.exists(path):
                    t = read_json(path)
                    rows.append([cell(p, s), m, "equal_budget", t["n_trials"], f"{t['val_acc']:.2f}", f"`{key_of(t['config'])}`"])
                if m != "HopMasked":
                    try:
                        g = select_grid(out, s, p, m, seeds)
                    except FileNotFoundError:
                        continue
                    val = np.mean([g["val"][str(x)] for x in seeds])
                    rows.append([cell(p, s), m, "published (grid)", len(read_json(grid_path(out, s, p, m))),
                                 f"{val:.2f}", f"`{key_of(g['config'])}`"])
    return ["## Selected hyperparameters", "",
            *table(["Pipeline, setting", "Model", "Mode", "Configs tried", "Val acc", "Config"], rows),
            "HopMasked `published` uses `configs/cora_llm_v2/`: `ta_e5` for the LLM and TA streams, `e_e5` for E, "
            "with Planetoid configs for semi-supervised and 60/20/20 configs for supervised.", ""]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    res = analyse(args.out, args.seeds)
    n = len(args.seeds)
    # Smallest two-sided exact Wilcoxon p for n pairs is 2 / 2^n.
    floor = 2 / 2 ** n
    lines = ["# LLMNodeBed EXP1: HopMasked as a drop-in GNN on Cora", ""]
    if args.quick:
        lines += ["> **SMOKE TEST.** Few epochs, trials and seeds. These numbers mean nothing.", ""]
    lines += [
        "## Primary comparisons, declared in advance", "",
        "HopMasked vs their GNN (GCN) in `equal_budget` mode, for each pipeline (GCN_LLMEmb, TAPE) and setting "
        "(semi-supervised, supervised): 4 comparisons. The verdict uses the paired t-test with Holm correction over "
        "these 4, at alpha = 0.05. Everything else is secondary and uncorrected.", "",
        f"Seeds: {args.seeds}. With {n} paired seeds, the two-sided Wilcoxon p-value cannot go below {floor:.3g}"
        + (", so that test cannot reach 0.05 here. It is shown for completeness, and only large or very "
           "consistent differences can reach significance." if floor >= 0.05 else "."), "",
        *table(["Pipeline, setting", "Diff (points)", "95% CI", "Wins", "p (t)", "p (Wilcoxon)", "p (t, Holm)",
                "p (Wilcoxon, Holm)", "HopMasked is"], stat_rows(res["primary"], True)),
        "## Verdicts", "", *(sentence(r) for r in res["primary"]), "",
        *decision(res["primary"]), *reproduction(args.out, args.seeds)]
    body, rows_csv = results(args.out, args.seeds)
    lines += body
    lines += ["## Secondary comparisons (HopMasked minus baseline, uncorrected)", "",
              *table(["Pipeline, setting", "Tuning", "Baseline", "Diff (points)", "95% CI", "Wins", "p (t)",
                      "p (Wilcoxon)"], stat_rows(res["secondary"], False)),
              *tuned_section(args.out, args.seeds)]
    with open(DEVIATIONS, encoding="utf-8") as f:
        lines += [ln.replace("# ", "## ", 1) if ln.startswith("#") else ln for ln in f.read().splitlines()]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    if rows_csv:
        with open(os.path.join(args.out, "summary.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
            w.writeheader()
            w.writerows(rows_csv)
    export_trials(args.out)
    print(f"[report] wrote {os.path.join(args.out, 'REPORT.md')}", flush=True)


if __name__ == "__main__":
    main()
