"""Recover EXP 3 (job 1442282) exactly: its arguments, its code, its checkpoint.

EXP 3 ran ``train_hop_masked_light.py --use_merw --merw_feature_type node``. That
script prints every argument on the first line of its log and stores them in its
checkpoint, so the config is read from there and never guessed.

The set of arguments also identifies the code revision. The model file changed
later in two ways that matter: heads whose hop set is empty were global and now
see only themselves (since 792aa6c), and ``--dynamic_cross_hop`` was rewritten
(418556e). So the model source is taken from EXP 3's own revision with
``git show``, and the learning-rate schedule follows that revision too.

    EXP3_LOG=/path/log_pattern_merw_node.log   where the log is
    EXP3_CKPT=/path/best_PATTERN.pt            where the checkpoint is
    EXP3_ARGS="--dataset PATTERN ..."          the flags, if both are lost
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import os
import re
import shlex
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from scripts.pattern_gate import common as C  # noqa: E402  (sys.path, TMPDIR)

import torch  # noqa: E402

import train_hop_masked_light as TL  # noqa: E402
from scripts.struct_sparse.scratch import scratch_root  # noqa: E402
from scripts.struct_sparse.train_struct_sparse import _torch_load  # noqa: E402

LOG_NAME = "log_pattern_merw_node.log"
EPOCH, VAL, TEST = 58, 0.9006, 0.9020            # the logged BEST line (plain accuracy)

# Arguments added after each revision -> (revision to take the model code from).
_A = {"cosine_epochs", "final_norm", "head_dropout", "head_norm", "link_num_neg",
      "lr_scheduler", "mrr_mode", "one_linear", "one_linear_crosshop",
      "one_linear_path", "path_attn_heads", "path_node_terms", "path_norm",
      "path_pool", "path_rebuild", "path_ties", "random_mask"}
_B = _A | {"attn_dropout", "linear_head"}
_C = _B | {"embed_dropout", "normalize_features"}
_D = _C | {"no_random_global", "random_global_prob"}
# Added on pattern-improve; off by default, where the model computes exactly what it
# did before (unit-tested), so a log without them is still "current" code.
_NEW = {"degree_scaler", "rrwp_steps", "rwse_steps", "path_scale"}
REVISIONS = {frozenset(): "current", frozenset(_NEW): "current",
             frozenset(_A | _NEW): "c9ac1ea", frozenset(_B | _NEW): "792aa6c",
             frozenset(_C | _NEW): "9f94fd5", frozenset(_D | _NEW): "9a663b3"}


def revision_for(missing) -> "str | None":
    """The revision for a log whose arguments ``missing`` are absent. The pattern-improve
    flags may be absent or present (they are off by default), so they never decide."""
    return REVISIONS.get(frozenset(set(missing) | _NEW))
# Not part of the experiment's definition: paths, devices, loader processes.
RUNTIME = {"device", "save_dir", "checkpoint", "seed", "num_workers", "dist_mask_workers"}


class Exp3Missing(RuntimeError):
    pass


# --------------------------------------------------------------------- reading
def parse_log(path: str) -> dict:
    """{'args', 'best', 'n_params', 'epoch_s', 'epochs'} from a training log."""
    args = best = n_params = None
    secs = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if args is None and line.startswith("{'"):
                args = ast.literal_eval(line.strip())
            elif line.startswith("epoch "):
                m = re.match(r"epoch\s+\d+\s*\|\s*([\d.]+)s", line)
                if m:
                    secs.append(float(m.group(1)))
            elif line.startswith("trainable params:"):
                n_params = line.split(":")[1].strip()
            elif line.startswith("BEST:"):
                m = re.match(r"BEST:\s*val \S+ ([\d.]+) \| test \S+ ([\d.]+) "
                             r"\(epoch (\d+)\)", line)
                best = (int(m.group(3)), float(m.group(1)), float(m.group(2)))
    if args is None:
        raise ValueError(f"{path}: no argument line found")
    return {"args": args, "best": best, "n_params": n_params,
            "epoch_s": sorted(secs)[len(secs) // 2] if secs else None,
            "epochs": len(secs)}


def is_exp3(args: dict, best) -> bool:
    return (str(args.get("dataset", "")).upper() == "PATTERN" and bool(args.get("use_merw"))
            and args.get("merw_feature_type") == "node" and best is not None
            and best[0] == EPOCH and abs(best[1] - VAL) < 6e-5
            and abs(best[2] - TEST) < 6e-5)


def read_ckpt(path: str):
    """The checkpoint blob if it is EXP 3's, else None. PATTERN runs share the
    default file name, so the stored epoch and accuracies are checked."""
    try:
        blob = _torch_load(path, "cpu")
        best = (blob["best_epoch"], blob["best_val"], blob["best_test"])
        return blob if is_exp3(blob["args"], best) else None
    except Exception as e:                       # truncated or foreign file
        print(f"  not usable: {path} ({type(e).__name__})", flush=True)
        return None


SKIP = {"data", "node_modules", "site-packages", "miniconda3", "anaconda3", "envs",
        "pkgs", "wandb", "__pycache__"}


def _search(name, roots, depth=6):
    """Files called ``name`` under ``roots``; hidden and bulky folders are skipped."""
    out = []
    for root in roots:
        base = root.rstrip(os.sep).count(os.sep)
        for d, dirs, files in os.walk(root):
            if name in files:
                p = os.path.realpath(os.path.join(d, name))
                if p not in out:
                    out.append(p)
            dirs[:] = [] if d.count(os.sep) - base >= depth else sorted(
                x for x in dirs if x not in SKIP and not x.startswith("."))
    return out


def locate(roots=None) -> dict:
    """Find EXP 3's log and checkpoint. Values are None when not found."""
    roots = roots or [C.EXP_DIR, os.path.expanduser("~")]
    log = ckpt = None
    if os.environ.get("EXP3_LOG"):
        log = os.path.abspath(os.path.expanduser(os.environ["EXP3_LOG"]))
        if not os.path.exists(log):
            raise Exp3Missing(f"EXP3_LOG does not exist: {log}")
        p = parse_log(log)
        if not is_exp3(p["args"], p["best"]):
            raise Exp3Missing(f"{log} is not EXP 3's log (its BEST line is {p['best']}, "
                              f"expected epoch {EPOCH}, {VAL}, {TEST})")
    else:
        for p in _search(LOG_NAME, roots):
            try:
                x = parse_log(p)
            except (ValueError, SyntaxError, AttributeError):
                continue
            if is_exp3(x["args"], x["best"]):
                log = p
                break
    if os.environ.get("EXP3_CKPT"):
        ckpt = os.path.abspath(os.path.expanduser(os.environ["EXP3_CKPT"]))
        if not os.path.exists(ckpt) or read_ckpt(ckpt) is None:
            raise Exp3Missing(f"EXP3_CKPT is missing or not EXP 3's: {ckpt} (expected "
                              f"best epoch {EPOCH}, val {VAL}, test {TEST})")
    else:
        for p in _search("best_PATTERN.pt", roots):
            if read_ckpt(p) is not None:
                ckpt = p
                break
    return {"log": log, "ckpt": ckpt}


# -------------------------------------------------------------------- resolving
def resolve(found=None) -> dict:
    """The EXP 3 description every other script uses (JSON-serialisable)."""
    found = found or locate()
    log = parse_log(found["log"]) if found["log"] else None
    source = args = None
    if log:
        args, source = log["args"], found["log"]
    if found["ckpt"]:
        cargs = read_ckpt(found["ckpt"])["args"]
        if args is None:
            args, source = cargs, found["ckpt"]
        diff = {k for k in set(args) | set(cargs)
                if k not in RUNTIME and args.get(k) != cargs.get(k)}
        if diff:
            raise Exp3Missing(f"log and checkpoint disagree on {sorted(diff)}")
    if args is None and os.environ.get("EXP3_ARGS"):
        ns, unknown = TL.build_parser().parse_known_args(
            shlex.split(os.environ["EXP3_ARGS"]))
        if unknown:
            raise Exp3Missing(f"EXP3_ARGS has unknown flags: {unknown}")
        args, source = vars(ns), "EXP3_ARGS (typed by hand, not verified)"
    if args is None:
        raise Exp3Missing(
            f"EXP 3's log and checkpoint were not found under {C.EXP_DIR} or the home "
            f"folder.\nCopy {LOG_NAME} (and, for the softmax control, "
            f"checkpoints_hop_masked_light/best_PATTERN.pt) from the machine that ran "
            f"job 1442282, then set\n  EXP3_LOG=/path/to/{LOG_NAME} "
            f"EXP3_CKPT=/path/to/best_PATTERN.pt")

    known = set(vars(TL.build_parser().parse_args([])))
    extra = set(args) - known
    if extra:
        raise Exp3Missing(f"EXP 3 used arguments this repository does not have: "
                          f"{sorted(extra)}. Its code was never committed here.")
    missing = frozenset(known - set(args))
    rev = os.environ.get("EXP3_REV") or revision_for(missing)
    if rev is None:
        raise Exp3Missing(f"cannot tell which revision EXP 3 used (arguments absent from "
                          f"its log: {sorted(missing)}). Set EXP3_REV to a commit.")
    clean = {k: v for k, v in args.items() if k not in RUNTIME}
    if "lr_scheduler" in missing:
        # Before the flag existed the per-step cosine over max_epochs always won.
        clean.update(lr_scheduler="cosine", cosine_epochs=args["max_epochs"])
    return {"args": clean, "seed": args.get("seed", 0), "revision": rev,
            "source": source, "log": found["log"], "ckpt": found["ckpt"],
            "n_params": log and log["n_params"], "epoch_s": log and log["epoch_s"],
            "epochs": log and log["epochs"]}


def namespace(exp3: dict, seed: int, device: str, num_workers: int = 4):
    """EXP 3's arguments as train_hop_masked_light expects them."""
    ns = TL.build_parser().parse_args([])
    for k, v in exp3["args"].items():
        setattr(ns, k, v)
    ns.seed, ns.device, ns.num_workers = seed, device, num_workers
    return ns


# ------------------------------------------------------------------- model code
def model_module(rev: str):
    """model_hop_masked_light as it was at ``rev`` ('current' = the checked-out file)."""
    if rev == "current":
        path = os.path.join(C.EXP_DIR, "model_hop_masked_light.py")
    else:
        d = os.path.join(scratch_root(), "exp3_code")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"model_{rev}.py")
        p = subprocess.run(["git", "show", f"{rev}:./model_hop_masked_light.py"],
                           cwd=C.EXP_DIR, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if p.returncode:
            raise Exp3Missing(f"git cannot read revision {rev}: "
                              f"{p.stderr.decode(errors='replace').strip()}")
        tmp = f"{path}.{os.getpid()}"
        with open(tmp, "wb") as f:
            f.write(p.stdout)
        os.replace(tmp, path)
    name = f"exp3_model_{rev}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def build(exp3: dict, seed: int, device: str, num_workers: int = 4, mod=None):
    """(args, loaders, task, model, model module), all as EXP 3 built them.
    ``mod``: a model module to use instead of the one at EXP 3's revision."""
    args = namespace(exp3, seed, device, num_workers)
    mod = mod or model_module(exp3["revision"])
    params = inspect.signature(mod.HopMaskedTransformerModel.__init__).parameters
    dropped = {}

    extra = exp3.get("model_kwargs") or {}      # what the revision's own data.py gave

    def factory(**kw):
        kw = dict(kw, **extra)
        dropped.update({k: v for k, v in kw.items() if k not in params})
        return mod.HopMaskedTransformerModel(**{k: v for k, v in kw.items()
                                                if k in params})

    torch.manual_seed(args.seed)
    C.np.random.seed(args.seed)
    original, TL.HopMaskedTransformerModel = TL.HopMaskedTransformerModel, factory
    try:
        tr, va, te, _, task, model = TL.build_data_task_model(args)
    finally:
        TL.HopMaskedTransformerModel = original
    # An option the old class lacks must be at its default (it had no such option).
    defaults = vars(TL.build_parser().parse_args([]))
    alias = {"use_random_global": True}
    bad = {k: v for k, v in dropped.items() if v != alias.get(k, defaults.get(k, v))}
    if bad:
        raise Exp3Missing(f"revision {exp3['revision']} does not support {bad}")
    n = f"{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M"
    if exp3["n_params"] and n != exp3["n_params"]:
        raise Exp3Missing(f"rebuilt model has {n} parameters, EXP 3's log says "
                          f"{exp3['n_params']}: this is not the same model")
    return args, (tr, va, te), task, model, mod


def describe(e: dict) -> str:
    a = e["args"]
    out = [f"config from   {e['source']}", f"model code    {e['revision']}",
           f"checkpoint    {e['ckpt'] or 'not found (no softmax control)'}",
           "model         " + ", ".join(f"{k}={a[k]}" for k in (
               "max_hops", "hidden_dim", "num_heads", "num_layers", "hop_mode",
               "num_global_heads", "dropout", "multihop_attn", "dynamic_cross_hop")),
           "MERW          " + ", ".join(f"{k[5:]}={a[k]}" for k in (
               "merw_feature_type", "merw_num_paths", "merw_path_len", "merw_merge")),
           "training      " + ", ".join(f"{k}={a[k]}" for k in (
               "lr", "weight_decay", "batch_size", "max_epochs", "patience",
               "lr_scheduler", "cosine_epochs", "use_pos_weight", "amp"))]
    if e["epoch_s"]:
        out.append(f"EXP 3 took    {e['epochs']} epochs, {e['epoch_s']:.1f} s/epoch "
                   f"(train + val + test, on its own GPU)")
    if e["revision"] == "792aa6c":
        out.append("NOTE          7e0e614 has the same arguments; they differ only for "
                   "heads with no hops. EXP3_REV=9f94fd5 selects the older behaviour.")
    return "\n".join(out)


def main() -> int:
    """exp3.py OUT.json: resolve and save. Exit code 3 = EXP 3 not found."""
    try:
        e = resolve()
    except Exp3Missing as err:
        print(f"EXP 3 NOT RESOLVED: {err}", flush=True)
        return 3
    print(describe(e), flush=True)
    if len(sys.argv) > 1:
        C.write_json(sys.argv[1], e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
