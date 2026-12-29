#!/usr/bin/env bash
# READ-ONLY: print what is stored on this machine about the peptides-struct model
# (Optuna trial #103, PART A checkpoints) and about peptides-func G16a. CPU only, no training.
#
#   bash scripts/inspect_struct_config.sh
#
#   SRC     folder with checkpoints_struct_sparse/, results/ and data/
#           (default ~/graphormer_eval/new_experiments/graph_exp_new)
#   EXTRA   second folder to search for the Optuna database and G16a
#           (default: the mentor's folder named in the logs; skipped if not readable)
#   PYTHON  python to use (default python)
set -u -o pipefail
cd "$(dirname "$0")/.." || exit 1
REPO="$(git rev-parse --show-toplevel)" || exit 1
export TMPDIR="$REPO/external/tmp" CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR"
SRC="${SRC:-$HOME/graphormer_eval/new_experiments/graph_exp_new}"
EXTRA="${EXTRA:-/home1/sajan_rg/graphormer_eval/new_experiments/graph_exp_new}"
exec "${PYTHON:-python}" - "$SRC" "$EXTRA" <<'PY'
import glob, json, os, re, sqlite3, sys
import torch

roots = []
for r in sys.argv[1:]:
    ok = os.path.isdir(r) and os.access(r, os.R_OK | os.X_OK)
    print("folder %s: %s" % (r, "ok" if ok else "missing or not readable, skipped"))
    if ok and os.path.realpath(r) not in roots:
        roots.append(os.path.realpath(r))

def find(*patterns):
    out = []
    for r in roots:
        for p in patterns:
            out += glob.glob(os.path.join(r, p))
    return sorted(set(out))

def load(path, safe=True):
    try:
        return torch.load(path, map_location="cpu", weights_only=safe)
    except TypeError:                      # torch without weights_only
        return torch.load(path, map_location="cpu")

def section(t):
    print("\n==== " + t)

def show_ckpt(path):
    print("\n" + path)
    try:
        try:
            ck = load(path)
        except Exception:                  # torch 1.13's safe loader rejects plain floats
            ck = load(path, safe=False)
    except Exception as e:
        print("  could not read: %s" % str(e).splitlines()[0]); return
    if not isinstance(ck, dict):
        print("  holds a %s" % type(ck).__name__); return
    sd = next((ck[k] for k in ("model", "state_dict", "model_state", "model_state_dict")
               if isinstance(ck.get(k), dict)), ck)
    for k, v in ck.items():
        if v is not sd and not torch.is_tensor(v):
            s = repr(v)
            print("  %s = %s" % (k, s if len(s) < 700 else type(v).__name__ + " (long)"))
    t = {k: v for k, v in sd.items() if torch.is_tensor(v)}
    print("  tensors: %d, numbers in all (parameters + buffers): %s"
          % (len(t), format(sum(v.numel() for v in t.values()), ",")))

section("1. PART A checkpoints")
ck = find("checkpoints_struct_sparse/A_s*.pt")
for p in ck: show_ckpt(p)
if not ck: print("none found")

section("2. PART A result files (settings and scores)")
rs = find("results/struct_sparse/partA/A_s*.json")
for i, p in enumerate(rs):
    d = json.load(open(p))
    if i == 0:
        print("config_103:", json.dumps(d.get("config_103")))
        print("attention: ", json.dumps(d.get("attention")))
    print("seed %s | val %s | test %s | best epoch %s of %s run | params %s" % tuple(
        d.get(k) for k in ("seed", "best_val_mae", "test_mae", "best_epoch", "epochs_run", "n_params")))
if not rs: print("none found")

section("3. Optuna databases: trial 103")
dbs = find("*.db", "*.sqlite*", "optuna*/*.db")
for p in dbs:
    print("\n" + p)
    try:
        c = sqlite3.connect("file:%s?mode=ro" % p, uri=True)
        for sid, name in c.execute("select study_id, study_name from studies").fetchall():
            n = c.execute("select state, count(*) from trials where study_id=? group by state", (sid,)).fetchall()
            print("  study %s: %s" % (name, n))
            for tid, st, a, b in c.execute("select trial_id, state, datetime_start, datetime_complete "
                                           "from trials where study_id=? and number=103", (sid,)).fetchall():
                print("  #103:", st, a, b)
                print("   value: ", c.execute("select value from trial_values where trial_id=?", (tid,)).fetchall())
                print("   params:", c.execute("select param_name, param_value, distribution_json from trial_params where trial_id=?", (tid,)).fetchall())
                print("   attrs: ", c.execute("select key, value_json from trial_user_attributes where trial_id=?", (tid,)).fetchall())
        c.close()
    except sqlite3.Error as e:
        print("  could not read: %s" % e)
if not dbs: print("none found")
for p in find("optuna*best*.json", "optuna*/*best*.json"):
    print("\n%s\n%s" % (p, open(p, errors="replace").read()[:3000]))

section("4. peptides-struct data")
def processed(name):
    return [p for r in roots for p in glob.glob(os.path.join(r, "data", "*", "processed", name))
            if "peptides-struct" in p.lower()]
total = 0
for split in ("train", "val", "test"):
    for p in processed(split + ".pt")[:1]:
        try:
            o = load(p, safe=False)
            y = o[0]["y"] if isinstance(o[0], dict) else o[0].y
            y = y.view(-1, 11).double()
            total += len(y)
            print("%s: %d graphs | target means %.3f to %.3f | target stds %.3f to %.3f  (%s)" % (
                split, len(y), y.mean(0).min(), y.mean(0).max(), y.std(0).min(), y.std(0).max(), p))
        except Exception as e:
            print("%s: could not read %s: %s" % (split, p, str(e).splitlines()[0]))
print("graphs in all: %d (LRGB: 10873 + 2331 + 2331 = 15535)" % total if total else "none found")

section("5. peptides-func G16a")
for p in find("ablation_checkpoints/G16a*/*.pt", "*/G16a*/best_Peptides-func.pt"): show_ckpt(p)
logs = find("ablation_logs/G16a*", "G16a*.log")
for p in logs:
    print("\n" + p)
    for l in re.split(r"[\r\n]+", open(p, errors="replace").read()):
        if re.search(r"^BEST|trainable params|'dataset'|^early stopping", l): print("  " + l[:900])
if not logs: print("no G16a log found")
print("\nDONE (nothing was changed)")
PY
