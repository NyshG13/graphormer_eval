"""PATTERN: two changes to the final model R7, each run with 4 seeds.

    R8 = R7 + --blend_adj_power (mask_type stays shortest_path). Each head adds
         gamma_h * B_h to its attention scores, where B_h[s, t] sums the adjacency-power
         walk masks of the head's hops (1 for a pair first reached by a walk of length
         k, 1/(walks so far) for a pair reached again, 0 otherwise). gamma starts at 0:
         one number per head and layer, 64 parameters in all.
    R9 = R8 + --path_scale k: a k-edge path's sum is divided by k instead of sqrt(k).
         With K=3 the paths have k = 1 or 2 edges, and for k = 1 both divisors are 1,
         so only distance-2 pairs change (S/2 instead of S/sqrt(2)). The LayerNorm
         after the sum ('path_norm sum') removes the overall scale; what changes is
         the sum's size against hop_emb[2], which is added before that LayerNorm.

No rule: both run seeds 0-3, and the report compares them with R7's 4 seeds.

    python scripts/pattern_improve/adjblend.py config \
        --src results/pattern_improve/followup/config.json \
        --out results/pattern_improve/adjblend/config.json
    python scripts/pattern_improve/adjblend.py report --out results/pattern_improve/adjblend \
        --ref results/pattern_improve/followup [--quick]
        writes REPORT.md, results.csv and summary.json into --out
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from scripts.pattern_gate import common as C  # noqa: E402

import numpy as np  # noqa: E402

from scripts.pattern_eval.evaluate import table  # noqa: E402
from scripts.pattern_improve import config as PC  # noqa: E402
from scripts.pattern_improve import final as FI  # noqa: E402
from scripts.pattern_improve import report as R  # noqa: E402
from scripts.pattern_pemb import config as CF  # noqa: E402

R7, R8, R9 = "R7", "R8", "R9"
SEEDS = (0, 1, 2, 3)
TEXT8 = "R7 + --blend_adj_power (adjacency-power walk term on the attention scores)"
TEXT9 = "R8 + --path_scale k (path sum divided by k, not sqrt(k))"
CHANGES = {R8: (R7, {"blend_adj_power": True}, TEXT8),
           R9: (R8, {"path_scale": "k"}, TEXT9)}


class AdjError(RuntimeError):
    pass


# ---------------------------------------------------------------------- config
def build(src: dict) -> dict:
    """{'R8': run, 'R9': run} from the follow-up config's R7 (checked to be R6 + GRIT's
    optimisation settings, with shortest-path masks and no blend)."""
    runs = src.get("runs", {})
    if R7 not in runs or "R6" not in runs:
        raise AdjError("the source config has no R6/R7: run final.sh first")
    r7 = runs[R7]
    want = FI.r7_from(runs["R6"])
    if r7["args"] != want["args"] or r7["train"] != want["train"]:
        raise AdjError("the source config's R7 is not R6 + GRIT's optimisation: refusing")
    a = r7["args"]
    if a.get("mask_type", "shortest_path") != "shortest_path" or a.get("blend_adj_power") \
            or a.get("path_scale", "sqrt_k") != "sqrt_k":
        raise AdjError("R7 must use shortest-path masks, no blend and the sqrt(k) path scale")
    out, base = {}, {R7: r7}
    for name, (parent, change, text) in CHANGES.items():
        p = base[parent]
        run = {"args": dict(p["args"], **change), "train": dict(p["train"]),
               "change": text, "from": parent}
        out[name] = base[name] = run
    return out


def model_checks(model) -> dict:
    """What the built model actually does: blend layers, path divisor, mask type."""
    blend = [m for m in model.modules() if getattr(m, "blend_adj_power", False)
             and hasattr(m, "adj_blend_gamma")]
    pe = getattr(model, "path_embedder", None)
    return {"blend_layers": len(blend),
            "gamma_params": int(sum(m.adj_blend_gamma.numel() for m in blend)),
            "path_scale": getattr(pe, "path_scale", None),
            "divisor_k2": None if pe is None else pe._divisor(2),
            "mask_type": getattr(model, "mask_type", None)}


def make_config(a) -> int:
    src = C.read_json(a.src)
    runs = build(src)
    if os.path.exists(a.out):
        old = C.read_json(a.out)
        same = all(old.get("runs", {}).get(n, {}).get(k) == runs[n][k]
                   for n in runs for k in ("args", "train"))
        if not same:
            raise AdjError(f"{a.out} has different R8/R9 runs: refusing to overwrite")
        print(f"[skip] {a.out} has R8 and R9", flush=True)
        return 0
    cfg = {"runs": runs, "source": os.path.relpath(a.src, os.path.dirname(a.out)),
           "checks": {"params": {R7: (src.get("checks") or {}).get("params", {}).get(R7)},
                      "model": {}}}
    if not a.no_check:
        for name in runs:
            print(f"[adjblend] building {name} on CPU: parameters", flush=True)
            _, _, _, model = CF.build_current(PC.resolved(runs[name]["args"]), 0, "cpu",
                                              a.num_workers)
            n = PC.n_params(model)
            mc = model_checks(model)
            del model
            cfg["checks"]["params"][name] = n
            cfg["checks"]["model"][name] = mc
            layers = runs[name]["args"]["num_layers"]
            print(f"[adjblend] {name}: {n:,} parameters (R7: "
                  f"{cfg['checks']['params'][R7] or 'n/a'}), budget {PC.PARAM_BUDGET:,} | "
                  f"blend in {mc['blend_layers']} of {layers} layers "
                  f"({mc['gamma_params']} gamma) | path scale {mc['path_scale']} "
                  f"(divisor for k=2: {mc['divisor_k2']:.4f}) | masks {mc['mask_type']}",
                  flush=True)
            if n > PC.PARAM_BUDGET:
                raise AdjError(f"{name} has {n:,} parameters, over the budget")
            if mc["blend_layers"] != layers or mc["mask_type"] != "shortest_path":
                raise AdjError(f"{name}: the blend is not on in every layer, or the masks "
                               f"are not shortest-path: {mc}")
            if mc["path_scale"] != runs[name]["args"].get("path_scale", "sqrt_k"):
                raise AdjError(f"{name}: the model's path scale is {mc['path_scale']}")
    C.write_json(a.out, cfg)
    return 0


# ----------------------------------------------------------------------- report
def gamma_rows(res: dict, hop_sets) -> list:
    """Mean |gamma| per layer, split by the heads' hops, over the seeds of each run."""
    groups = {}
    for h, hs in enumerate(hop_sets):
        key = "global" if hs is None else "hop " + "+".join(str(k) for k in hs if k)
        groups.setdefault(key, []).append(h)
    rows = []
    for name in (R8, R9):
        g = [r["structure"].get("adj_blend_gamma") for (n, _), r in sorted(res.items())
             if n == name and (r.get("structure") or {}).get("adj_blend_gamma")]
        if not g:
            continue
        arr = np.abs(np.array(g, dtype=float))          # (seeds, layers, heads)
        for key, hs in groups.items():
            per = arr[:, :, hs].mean(axis=(0, 2))
            rows.append([name, f"{key} ({len(hs)} heads)", " ".join(f"{v:.3f}" for v in per),
                         f"{arr[:, :, hs].max():.3f}"])
    return rows


def build_report(out: str, ref: str, quick: bool) -> tuple:
    cfg = C.read_json(os.path.join(out, "config.json"))
    res = {k: v for k, v in R.load_runs(out).items() if k[0] in (R8, R9)}
    ref_res = {k: v for k, v in R.load_runs(ref).items() if k[0] == R7} \
        if os.path.isdir(ref) else {}
    runs = {R7: [ref_res[R7, s] for s in SEEDS if (R7, s) in ref_res],
            R8: [res[R8, s] for s in SEEDS if (R8, s) in res],
            R9: [res[R9, s] for s in SEEDS if (R9, s) in res]}
    md = ["# PATTERN: R8 (adjacency-power blend) and R9 (path sum / k), against R7", ""]
    if quick:
        md += ["**QUICK RUN (2 epochs per run): checks that everything runs. The numbers "
               "mean nothing.**", ""]
    md += ["**Reported metric: test weighted accuracy** (mean of pattern and non-pattern "
           "recall), at the epoch with the best val weighted accuracy, as in FINAL_REPORT.md. "
           "Everything else is R7's configuration (8 layers, hidden 64, K=3 heads, RWSE 16, "
           "RRWP 8, class-weighted CE, dropout 0, attention dropout 0.2, lr 5e-4, weight "
           "decay 1e-5, 5 warmup epochs, up to 100 epochs).", "",
           f"- **R8** = {TEXT8}. `--mask_type` stays `shortest_path`. The blend weight "
           "gamma (one per head and layer) starts at 0, so R8 starts as R7.",
           f"- **R9** = {TEXT9}. With K=3 only 2-edge paths change (S/2 instead of "
           "S/sqrt(2)); the LayerNorm after the path sum removes the overall scale, so what "
           "changes is the path sum's size against the distance embedding hop_emb[2].", ""]
    rows, data = [], {}
    for name in (R7, R8, R9):
        rs = runs[name]
        text = {R7: "the final model (FINAL_REPORT.md)", R8: TEXT8, R9: TEXT9}[name]
        if not rs:
            rows.append([f"**{name}**", text, "-", *["not run"] * 9])
            continue
        s = FI.summary(rs)
        data[name] = s
        par = {R8: R7, R9: R8}.get(name)
        step = (f"{s['test_w'][0] - data[par]['test_w'][0]:+.4f} vs {par}"
                if par in data else "")
        rows.append([f"**{name}**", text, ",".join(map(str, s["seeds"])),
                     f"**{FI.ms(s['test_w'])}**", step or "-", FI.ms(s["val_w"]),
                     FI.ms(s["auroc"]), FI.ms(s["tuned"]), FI.ms(s["share"], pct=True),
                     FI.ms(s["fit"], signed=True), f"{s['params']:,}", f"{s['sec']:.1f}"])
    head = ["run", "change", "seeds", "**test weighted acc**", "step vs parent (test w.)",
            "val weighted acc", "AUROC (test)", "cutoff-tuned, diagnostic (test)",
            "predicted pattern", "train − val (best epoch)", "params", "sec/epoch"]
    md += ["## Results", "", table(head, rows), ""]
    if R7 in data and data[R7]["test_w"][1] is not None:
        sd = data[R7]["test_w"][1]
        v7 = [r["test"]["weighted_acc"] for r in runs[R7]]
        md += [f"For scale: R7's 4 seeds have s.d. {sd:.4f} and range "
               f"{max(v7) - min(v7):.4f} in test weighted accuracy; the standard error of a "
               f"difference of two 4-seed means is about {sd * np.sqrt(2 / 4):.4f}.", ""]
    if any(len(runs[n]) < len(SEEDS) for n in (R8, R9)) and not quick:
        md += ["**Some seeds are still running; this report is provisional.**", ""]
    # per seed
    per = []
    for name in (R7, R8, R9):
        rr = [R.row(f"{name}, seed {r['seed']}", r) for r in runs[name]]
        if len(rr) > 1:
            rr.append(R.mean_row(f"{name}, mean", rr))
        per += rr
    if per:
        hd = [h.replace("layer 1…4", "per layer") for h in R.HEAD]
        md += ["## Per seed", "", table(hd, [R.md_row(r) for r in per]), ""]
    # the learned blend weights
    a8 = cfg["runs"][R8]["args"]
    hs = CF.hop_sets(PC.resolved(a8))
    gr = gamma_rows(res, hs)
    if gr:
        md += ["## Learned blend weights |gamma| (R8, R9)", "",
               "Mean |gamma| per layer (layer 1 first) over the heads of each kind and the "
               "seeds; gamma starts at 0. The global head attends to every node and gets no "
               "blend term, so its gamma stays 0.", "",
               table(["run", "heads", "mean |gamma| per layer", "max |gamma|"], gr), ""]
    # size and stopping
    p = (cfg.get("checks") or {}).get("params", {})
    md += ["## Size and stopping", "",
           "Parameters: " + ", ".join(f"{n} {p[n]:,}" for n in (R7, R8, R9) if p.get(n))
           + f" (budget {PC.PARAM_BUDGET:,}).", ""]
    stop = "; ".join(f"{k[0]} s{k[1]}: {v['epochs_run']} epochs, best {v['best_epoch']}, "
                     f"{v['stopped_by'].replace('_', ' ')}" for k, v in sorted(res.items()))
    md += [f"Stopping: {stop or 'no run yet'}.", "",
           "sec/epoch: one pass over train and val plus one test evaluation; the GPUs may "
           "have been shared with other jobs, so compare it only roughly.", ""]
    return "\n".join(md), per, data


def report(a) -> int:
    md, rows, data = build_report(a.out, a.ref, a.quick)
    with open(os.path.join(a.out, "REPORT.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    R.write_csv(os.path.join(a.out, "results.csv"), rows)
    C.write_json(os.path.join(a.out, "summary.json"), data)
    print(f"report: {os.path.join(a.out, 'REPORT.md')}", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("config")
    c.add_argument("--src", required=True, help="the follow-up config.json (R6, R7)")
    c.add_argument("--out", required=True)
    c.add_argument("--num_workers", type=int, default=0)
    c.add_argument("--no_check", action="store_true", help="For the tests.")
    r = sub.add_parser("report")
    r.add_argument("--out", required=True, help="the adjblend folder (R8, R9)")
    r.add_argument("--ref", required=True, help="the follow-up folder (R7's results)")
    r.add_argument("--quick", action="store_true")
    a = p.parse_args()
    try:
        return {"config": make_config, "report": report}[a.cmd](a)
    except AdjError as e:
        print(f"ADJBLEND ERROR: {e}", flush=True)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
