"""Pick the best tuning config by validation MAE and print it as CLI flags.

Used by run.sh between the tuning stage and the final runs, so the choice is
made from the recorded JSONs only (validation MAE; test is never read):

    FLAGS=$(python -m scripts.struct_sparse.select_best --dir results/.../tune --prefix B1)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

# Make this repo importable however the file is invoked: as a module
# (``python -m scripts.struct_sparse.<name>``) or as a script
# (``python scripts/struct_sparse/<name>.py``), from any working directory.
import os as _os
import sys as _sys

_EXP_DIR = _os.path.dirname(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))))
if _EXP_DIR not in _sys.path:
    _sys.path.insert(0, _EXP_DIR)


# The flags that define each variant, in the order they are emitted.
_FLAG_KEYS = {
    "B1": ("attn_activation", "entmax_alpha_mode", "entmax_alpha",
           "entmax_warmup_frac"),
    "B2": ("attn_ib", "ib_beta", "ib_r_final"),
    "B3": ("attn_activation", "entmax_alpha_mode", "entmax_alpha",
           "entmax_warmup_frac", "attn_ib", "ib_beta", "ib_r_final"),
}


def best_result(directory: str, prefix: str) -> dict:
    """The tuning result with the lowest val MAE among ``<prefix>_*.json``."""
    paths = sorted(glob.glob(os.path.join(directory, f"{prefix}_*.json")))
    runs = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        if r.get("best_val_mae") is not None:
            r["_path"] = p
            runs.append(r)
    if not runs:
        raise SystemExit(f"no tuning results for {prefix} in {directory}")
    return min(runs, key=lambda r: r["best_val_mae"])


def flags_for(result: dict, keys) -> str:
    attn = result["attention"]
    return " ".join(f"--{k} {attn[k]}" for k in keys)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--prefix", required=True, choices=sorted(_FLAG_KEYS))
    ap.add_argument("--keys", default=None,
                    help="Override the emitted flag names (comma separated).")
    ap.add_argument("--show", action="store_true",
                    help="Also print the chosen file and its val MAE to stderr.")
    args = ap.parse_args()

    best = best_result(args.dir, args.prefix)
    keys = (tuple(args.keys.split(",")) if args.keys
            else _FLAG_KEYS[args.prefix])
    if args.show:
        print(f"{args.prefix}: {os.path.basename(best['_path'])} "
              f"val MAE {best['best_val_mae']:.4f}", file=sys.stderr)
    print(flags_for(best, keys))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
