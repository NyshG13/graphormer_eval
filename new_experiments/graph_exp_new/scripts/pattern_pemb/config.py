"""EXP 1 and EXP 2: vanilla_pemb's configuration on the current code.

EXP 1 = every option vanilla_pemb's log prints, on the current model code (which
has the 6e95f62 edge-position correction). Options added after vanilla_pemb get
the value that does what its code did; for the path sub-options that is the
default. Two settings are not defaults, because the code changed under them:

- the learning-rate schedule: the old script always ran a per-step cosine over
  max_epochs, so ``--lr_scheduler cosine --cosine_epochs <max_epochs>``;
- self-only heads: with K=8 and 8 contiguous heads the last head's hop set is
  [0] (the node itself). The old model turned it into a global head; the current
  one keeps it self-only. One more ``--num_global_heads`` gives the same heads.

EXP 2 = EXP 1 + ``--use_merw --merw_feature_type node`` with EXP 3's walk options.

``check`` builds vanilla_pemb's own model (its revision) and EXP 1's, copies the
shared weights, and requires identical outputs, in eval and in train mode. The
path gates start at 0, so the path embeddings, the only part that differs, do
not reach the output yet: any difference elsewhere would show.

    python scripts/pattern_pemb/config.py --vanilla V.json --exp3 R.json --out C.json
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from scripts.pattern_gate import common as C  # noqa: E402  (sys.path, TMPDIR)

import torch  # noqa: E402

import model_hop_masked_light as M  # noqa: E402
import optim_utils  # noqa: E402
import train_hop_masked_light as TL  # noqa: E402
from scripts.pattern_gate_merw import exp3 as X, train as T  # noqa: E402
from scripts.struct_sparse.train_struct_sparse import seed_everything  # noqa: E402

EXPS = ("EXP1", "EXP2")
# Path sub-options added after vanilla_pemb, and what their default does.
PATH_OPTIONS = {
    "path_ties": "one Floyd-Warshall shortest path per pair, as before",
    "path_pool": "the edges of a path summed with equal weight, as before",
    "path_norm": "LayerNorm after the path sum, as before",
    "path_rebuild": "P built once from the encoder output and shared by all layers, "
                    "as before",
    "one_linear_path": "the corrected per-edge term keeps its two-layer MLP (part of "
                       "6e95f62)",
    "one_linear": "two-layer per-edge MLP; cross-hop mixer output as set by "
                  "one_linear_crosshop",
    "path_node_terms": "all inputs (x_u, edge, x_v) in the per-edge term; the old "
                       "linear term also used all three",
    "path_attn_heads": "only used by path_pool attn",
}
MERW = ("use_merw", "merw_feature_type", "merw_num_paths", "merw_path_len", "merw_merge")
OLD_DECAY_KEYWORDS = ("embedding", "bias", "scale", "norm")     # before 6e95f62


class ConfigError(RuntimeError):
    pass


def defaults() -> dict:
    return {k: v for k, v in vars(TL.build_parser().parse_args([])).items()
            if k not in X.RUNTIME}


def hop_sets(a: dict):
    return M.build_head_hop_sets(a["max_hops"], a["num_heads"], mode=a["hop_mode"],
                                 window=a["hop_window"], include_self=True,
                                 num_global_heads=a["num_global_heads"],
                                 hop_file=a["hop_file"])


def old_hop_sets(a: dict):
    """The heads vanilla_pemb's code used: a self-only head attends to all nodes."""
    return [None if s == [0] else s for s in hop_sets(a)]


def exp_args(vanilla: dict, exp3_args: dict) -> dict:
    """{'EXP1': args, 'EXP2': args, 'options': [rows]} from vanilla_pemb's args."""
    va = {k: v for k, v in vanilla["args"].items() if k not in X.RUNTIME}
    if not va.get("use_path_embeddings") or va.get("use_merw"):
        raise ConfigError("vanilla_pemb's arguments do not have path embeddings on "
                          "and MERW off")
    base = defaults()
    unknown = sorted(set(va) - set(base))
    if unknown:
        raise ConfigError(f"vanilla_pemb has options this code lacks: {unknown}")
    a = dict(base, **va)
    why = {k: "vanilla_pemb's log" for k in va}
    for k in sorted(set(base) - set(va)):
        why[k] = ("default: " + PATH_OPTIONS[k] if k in PATH_OPTIONS else
                  "default (option added after vanilla_pemb; the default is what its "
                  "code did)")

    a.update(lr_scheduler="cosine", cosine_epochs=a["max_epochs"])
    why["lr_scheduler"] = why["cosine_epochs"] = (
        "set: vanilla_pemb's script always ran a per-step warmup + cosine over "
        "max_epochs")

    old = old_hop_sets(a)
    n0 = sum(s == [0] for s in hop_sets(a))
    if n0:
        b = dict(a, num_global_heads=a["num_global_heads"] + n0)
        if hop_sets(b) != old:
            raise ConfigError(f"cannot reproduce the old heads {old} with "
                              f"num_global_heads (hop_mode {a['hop_mode']})")
        a = b
        why["num_global_heads"] = (
            f"set to {a['num_global_heads']}: vanilla_pemb's code made its {n0} "
            f"self-only head(s) (hop set [0]) global; the current code does not")
    if a["dynamic_cross_hop"] and not a["one_linear_crosshop"]:
        a["one_linear_crosshop"] = True
        why["one_linear_crosshop"] = ("set: the old cross-hop mixer's output was one "
                                      "Linear")

    e2 = dict(a, use_merw=True, merw_feature_type="node")
    for k in MERW[2:]:
        e2[k] = exp3_args[k]
    rows = []
    for k in sorted(a):
        rows.append({"option": k, "EXP1": a[k], "EXP2": e2[k],
                     "source": ("EXP 2 only (MERW on)" if k == "use_merw" else
                                "as EXP 3 (used by EXP 2 only)" if k in MERW else why[k]),
                     "vanilla_pemb": va.get(k, "(no such option)")})
    return {"EXP1": a, "EXP2": e2, "options": rows,
            "heads": {"vanilla_pemb": old, "EXP1": hop_sets(a)}}


def namespace(a: dict, seed: int, device: str, num_workers: int):
    ns = TL.build_parser().parse_args([])
    for k, v in a.items():
        setattr(ns, k, v)
    ns.seed, ns.device, ns.num_workers = seed, device, num_workers
    return ns


def build_current(a: dict, seed: int, device: str, num_workers: int):
    """(args, (train, val, test), task, model) on the current code."""
    ns = namespace(a, seed, device, num_workers)
    seed_everything(seed)
    tr, va, te, _, task, model = TL.build_data_task_model(ns)
    return ns, (tr, va, te), task, model


def decay_groups(model, keywords) -> dict:
    out = {}
    for n, p in model.named_parameters():
        if p.requires_grad:
            out[n] = not any(k in n.lower() for k in keywords)
    return out


def _outputs(model, batches, train: bool, seed: int = 123):
    model.train(train)
    outs = []
    with torch.no_grad():
        for i, b in enumerate(batches):
            torch.manual_seed(seed + i)
            outs.append(T.forward(model, b, "cpu", False)[1])
    return outs


def check(vanilla: dict, a: dict, num_workers: int = 0, n_batches: int = 2) -> dict:
    """vanilla_pemb's model (its revision) vs EXP 1's (current code), same weights."""
    exp = {"args": {k: v for k, v in vanilla["args"].items() if k not in X.RUNTIME},
           "revision": vanilla["model_revision"], "n_params": vanilla["n_params"],
           "model_kwargs": vanilla.get("model_kwargs") or {}}
    old_mod = X.model_module(vanilla["model_revision"])
    _, loaders, _, old, _ = X.build(exp, 0, "cpu", num_workers, mod=old_mod)
    _, _, _, new = build_current(a, 0, "cpu", num_workers)
    so, sn = old.state_dict(), new.state_dict()
    path = "path_embedder."
    shared = [k for k in sn if k in so and so[k].shape == sn[k].shape]
    only_new = sorted(k for k in sn if k not in shared)
    only_old = sorted(k for k in so if k not in shared)
    bad = [k for k in only_new + only_old if not k.startswith(path)]
    if bad:
        raise ConfigError(f"EXP 1's model differs from vanilla_pemb's outside the path "
                          f"embedder: {bad[:8]}")
    new.load_state_dict({k: so[k] for k in shared}, strict=False)
    gates = [k for k in sn if k.endswith("path_gate_scale")]
    if any(float(so[k].abs().max()) != 0 for k in gates):
        raise ConfigError("the path gates do not start at 0")
    batches = []
    for b in loaders[1]:
        batches.append(b)
        if len(batches) == n_batches:
            break
    diff = {}
    for mode in (False, True):
        o, n = _outputs(old, batches, mode), _outputs(new, batches, mode)
        diff["train" if mode else "eval"] = max(float((x - y).abs().max())
                                                for x, y in zip(o, n))
    if max(diff.values()) > 1e-5:
        raise ConfigError(f"EXP 1's model does not compute what vanilla_pemb's did "
                          f"(largest logit difference {diff})")
    od, nd = decay_groups(new, OLD_DECAY_KEYWORDS), decay_groups(
        new, optim_utils.NO_DECAY_KEYWORDS)
    n_old = sum(p.numel() for p in old.parameters() if p.requires_grad)
    n_new = sum(p.numel() for p in new.parameters() if p.requires_grad)
    return {"max_logit_diff": diff, "batches": len(batches),
            "shared_tensors": len(shared), "path_embedder_old_only": only_old,
            "path_embedder_new_only": only_new,
            "params": {"vanilla_pemb": n_old, "EXP1": n_new},
            "weight_decay_changed": sorted(k for k in nd if od.get(k) != nd[k])}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vanilla", required=True, help="JSON written by old_run.py.")
    p.add_argument("--exp3", required=True, help="pattern_eval results.json (EXP 3).")
    p.add_argument("--out", required=True)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--no_check", action="store_true", help="For the tests.")
    a = p.parse_args()
    if os.path.exists(a.out):
        print(f"[skip] {a.out} exists", flush=True)
        return 0
    vanilla = C.read_json(a.vanilla)
    runs = {r["name"]: r for r in C.read_json(a.exp3)["runs"]}
    if "EXP 3" not in runs:
        raise ConfigError(f"{a.exp3} has no EXP 3")
    try:
        cfg = exp_args(vanilla, runs["EXP 3"]["args"])
        # Building EXP 2's data once also writes every cache (paths and MERW walks)
        # before the GPU workers start, so they never write one at the same time.
        print("[config] preparing the data caches (paths and MERW walks)", flush=True)
        build_current(cfg["EXP2"], 0, "cpu", a.num_workers)
        if not a.no_check:
            print(f"[config] checking EXP 1 against vanilla_pemb's own code "
                  f"({vanilla['model_revision']})", flush=True)
            cfg["check"] = check(vanilla, cfg["EXP1"], a.num_workers)
            print(f"[config] same outputs: {cfg['check']['max_logit_diff']}", flush=True)
    except ConfigError as e:
        print(f"CONFIG ERROR: {e}", flush=True)
        return 3
    for r in cfg["options"]:
        if r["source"] != "vanilla_pemb's log" or r["EXP1"] != r["EXP2"]:
            print(f"  {r['option']:22s} EXP1 {r['EXP1']!r:12} EXP2 {r['EXP2']!r:12} "
                  f"{r['source']}", flush=True)
    C.write_json(a.out, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
