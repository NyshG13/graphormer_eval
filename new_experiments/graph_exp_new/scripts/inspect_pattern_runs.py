"""List every PATTERN training run on this machine: config, code era, learned gates.

Read-only. For every *.log whose first lines hold a train_hop_masked_light.py
argument dict with dataset PATTERN (and every best_PATTERN.pt / *.pt under a
folder named like *pattern*), prints one table row:

  log | log written | folder git HEAD | use_path_embeddings | use_merw | merw mode |
  K | hop_mode | code has the 6e95f62 path-embedding fix? | data loaded
  (MERW walks / shortest-path predecessors) | learned gates in the checkpoint |
  best epoch | val / test plain acc (BEST line)

Weighted accuracy is not in these logs (they print plain accuracy only).

The "code" column dates the training script from its argument list: each flag
appeared in a known commit, so a log that lacks a flag ran on older code.

    bash scripts/inspect_pattern_runs.sh [ROOT ...]     (default ROOT: $HOME)
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import time

SKIP = {"data", "node_modules", "site-packages", "miniconda3", "anaconda3", "envs",
        ".git", ".cache", "__pycache__", "wandb", "dist_cache"}
# flag -> (commit that added it to train_hop_masked_light.py, date, line of history)
MARKERS = [
    ("use_path_embeddings", "6ed649d", "2026-10-01", "mentor"),
    ("use_merw", "9a663b3", "2026-10-20 23:57", "yours"),
    ("amp", "47c00b4", "2026-10-20 13:40", "mentor"),
    ("no_random_global", "9f94fd5", "2026-10-27", "yours"),
    ("embed_dropout", "7e0e614", "2026-10-28", "yours"),
    ("attn_dropout", "c9ac1ea", "2026-10-29", "yours"),
    ("path_node_terms", "934f3e6", "2026-11-02", "mentor, after 6e95f62"),
    ("one_linear", "486dc5d", "2026-11-11", "mentor"),
    ("path_norm", "9f4b5ae", "2026-11-12", "mentor"),
    ("path_ties", "1721705", "2026-11-18", "mentor"),
    ("path_pool", "0993655", "2026-11-22", "mentor"),
]
FIX = "6e95f62"        # 2026-10-25, sajan-gohil: "added edge pos correction"
FIX_DATE = "2026-10-25 16:33"


def walk(roots, want, depth=7):
    for root in roots:
        base = root.rstrip(os.sep).count(os.sep)
        for d, dirs, files in os.walk(root):
            for f in files:
                if want(d, f):
                    yield os.path.join(d, f)
            dirs[:] = [] if d.count(os.sep) - base >= depth else sorted(
                x for x in dirs if x not in SKIP and not x.startswith("."))


def first_args(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if i > 60:
                    return None
                if line.startswith("{'"):
                    try:
                        a = ast.literal_eval(line.strip())
                    except (ValueError, SyntaxError):
                        return None
                    return a if isinstance(a, dict) else None
    except OSError:
        return None
    return None


def scan_log(path):
    text = open(path, encoding="utf-8", errors="replace").read()
    best = re.findall(r"BEST: val \S+ ([\d.]+) \| test \S+ ([\d.]+) \(epoch (\d+)\)", text)
    params = re.findall(r"trainable params: ([\d.]+M)", text)
    gates = re.findall(r"layer (\d+) \| gate g = ([-+\d.e]+)", text)
    epochs = re.findall(r"^epoch (\d+) \|", text, re.M)
    return {"best": best[-1] if best else None, "params": params[-1] if params else None,
            "merw_loaded": "MERW paths" in text,
            "pred_loaded": ("predecessors" in text or "shortest paths" in text),
            "log_gates": gates[-8:], "epochs": len(epochs),
            "finished": bool(best)}


def code_era(args, written=None):
    have = [m for m in MARKERS if m[0] in args]
    lack = [m for m in MARKERS if m[0] not in args]
    newest = max(have, key=lambda m: m[2]) if have else None
    later = [m for m in lack if not newest or m[2] > newest[2]]
    oldest_missing = min(later, key=lambda m: m[2]) if later else None
    era = (f"after {newest[1]} ({newest[2]})" if newest else "before 2026-10-01")
    if oldest_missing:
        era += f", before {oldest_missing[1]} ({oldest_missing[2]})"
    if "path_node_terms" in args:
        fix = "yes"
    elif "use_merw" in args:
        fix = "no (your line before the 418556e merge)"
    elif written and written < FIX_DATE:
        fix = "no (log written before the fix was committed)"
    else:
        fix = "unknown (code before 2026-11-02)"
    return era, fix


def git_head(d):
    try:
        p = subprocess.run(["git", "-C", d, "log", "-1", "--date=short",
                            "--format=%h %ad"], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, timeout=20)
        return p.stdout.decode().strip() or "not git"
    except Exception:
        return "?"


def ckpt_info(path):
    try:
        import torch
    except ImportError:
        return None, "torch not importable"
    try:
        try:
            blob = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            blob = torch.load(path, map_location="cpu")
    except Exception as e:
        return None, f"cannot load ({type(e).__name__})"
    sd = blob.get("model", blob) if isinstance(blob, dict) else {}
    g = []
    if "merw_path_encoder.path_gate" in sd:
        g.append(f"MERW gate {float(sd['merw_path_encoder.path_gate']):+.3f}")
    pg = [float(v) for k, v in sorted(sd.items()) if k.endswith("attn.path_gate_scale")]
    if pg:
        g.append("path gates " + "/".join(f"{x:+.3f}" for x in pg))
    if any(k.startswith("path_embedder.") for k in sd):
        g.append("has PathEmbedder")
    return blob, (", ".join(g) or "no MERW / path parameters")


def row(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def main(argv) -> int:
    roots = argv or [os.path.expanduser("~")]
    print(f"[scan] roots: {', '.join(roots)}", file=sys.stderr)
    logs = []
    for p in walk(roots, lambda d, f: f.endswith(".log") or f.endswith(".out")):
        a = first_args(p)
        if a and str(a.get("dataset", "")).upper() == "PATTERN":
            logs.append((p, a))
    head = ["log", "log written", "folder HEAD now", "use_path_embeddings", "use_merw",
            "merw mode", "K", "hop_mode", "training code (from its flags)",
            "has 6e95f62 path fix", "loaded: MERW / SP preds",
            "checkpoint: learned gates", "best epoch", "val / test plain acc"]
    print(row(head))
    print("|" + "---|" * len(head))
    seen_ckpt = set()
    for p, a in sorted(logs, key=lambda x: os.path.getmtime(x[0])):
        s = scan_log(p)
        d = os.path.dirname(p)
        written = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(p)))
        era, fix = code_era(a, written)
        sd = a.get("save_dir") or ""
        ck = os.path.join(d, sd, f"best_{a.get('dataset', 'PATTERN')}.pt")
        if os.path.exists(ck):
            seen_ckpt.add(os.path.realpath(ck))
            _, gates = ckpt_info(ck)
            gates = f"{gates} ({os.path.relpath(ck, d)})"
        else:
            gates = "no checkpoint at save_dir"
        b = s["best"]
        print(row([os.path.relpath(p, roots[0]) if p.startswith(roots[0]) else p,
                   written, git_head(d), a.get("use_path_embeddings", "(no flag)"),
                   a.get("use_merw", "(no flag)"),
                   a.get("merw_feature_type", "–") if a.get("use_merw") else "–",
                   a.get("max_hops"), a.get("hop_mode"), era, fix,
                   f"{'yes' if s['merw_loaded'] else 'no'} / "
                   f"{'yes' if s['pred_loaded'] else 'no'}", gates,
                   b[2] if b else f"unfinished ({s['epochs']} epochs)",
                   f"{b[0]} / {b[1]}" if b else "–"]))
    # Checkpoints whose log was not found
    extra = []
    for p in walk(roots, lambda d, f: f.endswith(".pt") and "pattern" in d.lower()):
        if os.path.realpath(p) in seen_ckpt or p.endswith("_resume.pt"):
            continue
        blob, gates = ckpt_info(p)
        a = blob.get("args") if isinstance(blob, dict) else None
        if isinstance(a, dict) and str(a.get("dataset", "")).upper() != "PATTERN":
            continue
        a = a if isinstance(a, dict) else {}
        era, fix = code_era(a) if a else ("?", "?")
        extra.append(row([f"(no log) {p}",
                          time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(p))),
                          git_head(os.path.dirname(p)),
                          a.get("use_path_embeddings", "?"), a.get("use_merw", "?"),
                          a.get("merw_feature_type", "–") if a.get("use_merw") else "–",
                          a.get("max_hops", "?"), a.get("hop_mode", "?"), era, fix, "–",
                          gates, blob.get("best_epoch", "?") if isinstance(blob, dict) else "?",
                          (f"{blob.get('best_val', float('nan')):.4f} / "
                           f"{blob.get('best_test', float('nan')):.4f}")
                          if isinstance(blob, dict) and "best_val" in blob else "–"]))
    for line in extra:
        print(line)
    print(f"\n{len(logs)} PATTERN log(s), {len(extra)} checkpoint(s) without a log. "
          f"Path-embedding fix {FIX} = 2026-10-25; it reached your line with the merge "
          f"418556e (2026-11-30).", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
