"""GNN stages: grid (their published search, reproduction check), tune (Optuna), final (N seeds)."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.llmnb_exp1.core import (
    CFG, PIPELINES, SETTINGS, STREAMS, TUNINGS, Bench, read_json, save_run, write_json)


def mean(v) -> float:
    v = list(v)
    return sum(v) / len(v)


def grid_configs(setting: str, pipeline: str, quick: bool = False) -> list[dict]:
    grid = CFG["published_grid"][f"{setting}/{pipeline}"]
    configs = [{**CFG["gnn_fixed"][pipeline], **dict(zip(grid, vals))}
               for vals in itertools.product(*grid.values())]
    return configs[:2] if quick else configs


def key_of(hp: dict) -> str:
    return json.dumps(hp, sort_keys=True)


def grid_path(out: str, setting: str, pipeline: str, model: str) -> str:
    return os.path.join(out, "grid", setting, pipeline, f"{model}.json")


def tuned_path(out: str, setting: str, pipeline: str, model: str) -> str:
    return os.path.join(out, "tuned", setting, pipeline, f"{model}.json")


def run_path(out: str, setting: str, pipeline: str, model: str, tuning: str, seed: int) -> str:
    return os.path.join(out, "runs", setting, pipeline, model, tuning, f"s{seed}.json")


def stage_grid(bench: Bench, args, setting: str, pipeline: str, model: str) -> None:
    if model == "HopMasked":
        return  # its published config is the cora-llm-v2 one
    path = grid_path(args.out, setting, pipeline, model)
    store = read_json(path) if os.path.exists(path) else {}
    for hp in grid_configs(setting, pipeline, args.quick):
        entry = store.setdefault(key_of(hp), {"config": hp, "val": {}, "test": {}})
        for s in args.seeds:
            if str(s) in entry["val"]:
                continue
            r = bench.run(setting, pipeline, model, hp, s, evaluate_test=True)
            entry["val"][str(s)], entry["test"][str(s)] = r["val_acc"], r["test_acc"]
        write_json(path, store)
        print(f"[grid] {setting}/{pipeline}/{model} {hp} val={mean(entry['val'].values()):.2f}", flush=True)


def select_grid(out: str, setting: str, pipeline: str, model: str, seeds: list[int]) -> dict:
    """Grid entry with the best mean validation accuracy (first one wins ties)."""
    path = grid_path(out, setting, pipeline, model)
    done = [e for e in (read_json(path).values() if os.path.exists(path) else [])
            if all(str(s) in e["val"] for s in seeds)]
    if not done:
        raise FileNotFoundError(f"No finished grid configs in {path}")
    return max(done, key=lambda e: mean(e["val"][str(s)] for s in seeds))


def v2_config(setting: str, pipeline: str) -> dict:
    """My cora-llm-v2 tuned configs, one per feature stream."""
    m = CFG["hopmasked_v2_config"]
    per = {}
    for stream in STREAMS[pipeline]:
        name = f"best_hopmasked_{m['stream'][stream]}_{m['split'][setting]}.json"
        per[stream] = {**CFG["hopmasked_fixed"],
                       **read_json(os.path.join(ROOT, "configs", "cora_llm_v2", name))["hparams"]}
    return per[STREAMS[pipeline][0]] if len(per) == 1 else {"per_stream": per}


def suggest(trial, pipeline: str, model: str) -> dict:
    is_hop = model == "HopMasked"
    space = CFG["search_space"]["hopmasked" if is_hop else f"gnn/{pipeline}"]
    hp = {k: trial.suggest_categorical(k, v) for k, v in space.items()}
    return {**CFG["hopmasked_fixed"], **hp} if is_hop else hp


def stage_tune(bench: Bench, args, setting: str, pipeline: str, model: str) -> None:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    name = f"{setting}__{pipeline}__{model}"
    os.makedirs(args.out, exist_ok=True)
    storage = "sqlite:///" + os.path.abspath(os.path.join(args.out, "optuna.db")).replace("\\", "/")
    study = optuna.create_study(study_name=name, storage=storage, direction="maximize", load_if_exists=True)
    # Offset by finished trials: a resumed sampler would otherwise replay its first random draws.
    base = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little") & 0x3FFFFFFF
    study.sampler = optuna.samplers.TPESampler(seed=base + len(study.trials))

    def completed():
        return [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]

    def objective(trial) -> float:
        hp = suggest(trial, pipeline, model)
        return mean(bench.run(setting, pipeline, model, hp, s, evaluate_test=False)["val_acc"]
                    for s in args.tune_seeds)

    todo = args.trials - len(completed())
    if todo > 0:
        study.optimize(objective, n_trials=todo, n_jobs=1)
    best = study.best_trial
    hp = dict(best.params)
    if model == "HopMasked":
        hp = {**CFG["hopmasked_fixed"], **hp}
    write_json(tuned_path(args.out, setting, pipeline, model), {
        "config": hp, "val_acc": best.value, "n_trials": len(completed()), "tune_seeds": args.tune_seeds})
    print(f"[tune] {name}: {len(completed())} trials, best val={best.value:.2f} {hp}", flush=True)


def config_for(args, setting: str, pipeline: str, model: str, tuning: str) -> dict:
    if tuning == "equal_budget":
        return read_json(tuned_path(args.out, setting, pipeline, model))["config"]
    if model == "HopMasked":
        return v2_config(setting, pipeline)
    return select_grid(args.out, setting, pipeline, model, args.seeds)["config"]


def stage_final(bench: Bench, args, setting: str, pipeline: str, model: str) -> None:
    errors = []
    for tuning in TUNINGS:
        try:
            hp = config_for(args, setting, pipeline, model, tuning)
            for s in args.seeds:
                path = run_path(args.out, setting, pipeline, model, tuning, s)
                if os.path.exists(path) and read_json(path)["config"] == hp:
                    continue
                r = bench.run(setting, pipeline, model, hp, s, evaluate_test=True)
                r["tuning"] = tuning
                save_run(path, r)
                print(f"[final] {setting}/{pipeline}/{model}/{tuning} s{s} val={r['val_acc']:.2f} "
                      f"test={r['test_acc']:.2f} {r['train_time']:.0f}s", flush=True)
        except Exception as e:  # one tuning mode failing must not block the other
            traceback.print_exc()
            errors.append(f"{tuning}: {e}")
    if errors:
        raise RuntimeError("; ".join(errors))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["grid", "tune", "final"], required=True)
    p.add_argument("--nb_root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    p.add_argument("--tune_seeds", nargs="+", type=int, default=[0, 1])
    p.add_argument("--trials", type=int, default=30)
    p.add_argument("--max_epochs", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()

    bench = Bench(args.nb_root, device=args.device, max_epochs=args.max_epochs)
    fn = {"grid": stage_grid, "tune": stage_tune, "final": stage_final}[args.stage]
    failed = []
    for pipeline in PIPELINES:
        for setting in SETTINGS:
            for model in CFG["models"][pipeline]:
                try:
                    fn(bench, args, setting, pipeline, model)
                except Exception:
                    traceback.print_exc()
                    failed.append(f"{setting}/{pipeline}/{model}")
    if failed:
        print(f"[{args.stage}] FAILED: {failed}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
