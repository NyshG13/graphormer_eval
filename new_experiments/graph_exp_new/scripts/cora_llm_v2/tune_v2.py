"""Step 1: Fair Optuna (TPE) regularization search on VALIDATION ONLY (SQLite resumable)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import optuna
from optuna.trial import TrialState

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts.cora_llm_v2.runner_common import (
    CoraSession,
    FUSED_CANDIDATES,
    V2_HOPMASKED_VARIANTS,
)


def _study_seed(tag: str) -> int:
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def suggest_hopmasked_hparams(trial: optuna.Trial) -> dict:
    return {
        "in_dropout": float(trial.suggest_categorical("in_dropout", [0.2, 0.4, 0.6])),
        "in_weight_decay": float(trial.suggest_categorical("in_weight_decay", [0.0, 5e-4, 2e-3])),
        "dropout": float(trial.suggest_categorical("dropout", [0.2, 0.4])),
        "sgc_alpha": float(trial.suggest_categorical("sgc_alpha", [0.3, 0.5, 0.7])),
        "consistency_weight": float(trial.suggest_categorical("consistency_weight", [0.5, 1.0])),
        "lr": float(trial.suggest_categorical("lr", [1e-3, 5e-4])),
        "weight_decay": float(trial.suggest_categorical("weight_decay", [5e-4, 5e-5])),
        "embed_dropout": float(trial.suggest_categorical("embed_dropout", [0.2, 0.5])),
        "init_residual_alpha": 0.15,
        "drop_mask_prob": 0.2,
        "consistency_temp": 0.5,
    }


def suggest_gcn_hparams(trial: optuna.Trial) -> dict:
    return {
        "hidden_dim": int(trial.suggest_categorical("hidden_dim", [64, 128, 256])),
        "dropout": float(trial.suggest_categorical("dropout", [0.3, 0.5, 0.7])),
        "lr": float(trial.suggest_categorical("lr", [1e-2, 5e-3])),
        "weight_decay": float(trial.suggest_categorical("weight_decay", [5e-4, 5e-5])),
        "in_dropout": float(trial.suggest_categorical("in_dropout", [0.0, 0.2, 0.5])),
    }


def _complete_count(study: optuna.Study) -> int:
    return sum(1 for t in study.trials if t.state == TrialState.COMPLETE)


def _save_best_config(
    configs_dir: str,
    model_key: str,
    feat_spec: str,
    split: str,
    study: optuna.Study,
    extra: dict | None = None,
) -> dict:
    os.makedirs(configs_dir, exist_ok=True)
    best_t = study.best_trial
    params = dict(best_t.params)
    if model_key == "hopmasked":
        params.setdefault("init_residual_alpha", 0.15)
        params.setdefault("drop_mask_prob", 0.2)
        params.setdefault("consistency_temp", 0.5)
    payload = {
        "model": model_key,
        "feat_spec": feat_spec,
        "split": split,
        "val_acc": float(best_t.value),
        "n_trials_complete": _complete_count(study),
        "hparams": params,
    }
    if extra:
        payload.update(extra)
    out_path = os.path.join(configs_dir, f"best_{model_key}_{feat_spec}_{split}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def select_best_fused_by_val(configs_dir: str, split: str, candidates: list[str] | None = None) -> str:
    """Pick the Step 2 fused variant with highest validation accuracy for `split`."""
    candidates = candidates or FUSED_CANDIDATES
    best_feat = None
    best_val = -1.0
    for feat in candidates:
        p = os.path.join(configs_dir, f"best_hopmasked_{feat}_{split}.json")
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            cfg = json.load(f)
        val = float(cfg["val_acc"])
        if val > best_val:
            best_val = val
            best_feat = feat
    if best_feat is None:
        raise FileNotFoundError(f"No tuned fused HopMasked configs found in {configs_dir} for split={split}")
    out_path = os.path.join(configs_dir, f"best_fused_{split}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"split": split, "best_fused": best_feat, "val_acc": best_val}, f, indent=2)
    return best_feat


def available_hopmasked_variants(cora_llm_dir: str) -> list[str]:
    has_kea = os.path.exists(os.path.join(cora_llm_dir, "kea_desc_e5.pt"))
    out = []
    for v in V2_HOPMASKED_VARIANTS:
        if v.startswith("kea_e5") and not has_kea:
            print(f"[tune_v2] skip {v} (missing kea_desc_e5.pt)", flush=True)
            continue
        out.append(v)
    return out


def tune_study(
    session: CoraSession,
    storage_url: str,
    configs_dir: str,
    model_key: str,
    feat_spec: str,
    split: str,
    n_trials: int,
    tune_seeds: list[int],
    max_epochs: int,
    patience: int,
    gcn_epochs: int,
) -> dict:
    study_name = f"{model_key}__{feat_spec}__{split}"
    sampler = optuna.samplers.TPESampler(seed=_study_seed(study_name))
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        sampler=sampler,
        direction="maximize",
        load_if_exists=True,
    )
    done = _complete_count(study)
    rem = max(0, int(n_trials) - done)
    if rem == 0:
        print(f"[tune_v2 skip] {study_name}: {done}/{n_trials} trials complete", flush=True)
    else:
        print(f"[tune_v2 start] {study_name}: running {rem} remaining trials (done={done}/{n_trials})", flush=True)

        def _objective(trial: optuna.Trial) -> float:
            if model_key == "hopmasked":
                hp = suggest_hopmasked_hparams(trial)
                vals = [
                    session.run_hopmasked(
                        feat_spec, split, s, hp,
                        evaluate_test=False,
                        max_epochs=max_epochs,
                        patience=patience,
                    )["best_val"]
                    for s in tune_seeds
                ]
            else:
                hp = suggest_gcn_hparams(trial)
                vals = [
                    session.run_gcn(
                        feat_spec, split, s, hp,
                        evaluate_test=False,
                        epochs=gcn_epochs,
                        patience=patience,
                    )["best_val"]
                    for s in tune_seeds
                ]
            return float(sum(vals) / len(vals))

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study.optimize(_objective, n_trials=rem)

    payload = _save_best_config(configs_dir, model_key, feat_spec, split, study)
    print(
        f"[tune_v2 BEST by VAL] {study_name} -> val={payload['val_acc']:.4f} | hparams={payload['hparams']}",
        flush=True,
    )
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["all", "hopmasked", "gcn"], default="all")
    p.add_argument("--splits", nargs="+", default=["planetoid", "random_602020"])
    p.add_argument("--n_trials", type=int, default=60)
    p.add_argument("--tune_seeds", nargs="+", type=int, default=[0, 1])
    p.add_argument("--data_root", default="./data")
    p.add_argument("--cora_llm_dir", default="./features/cora_llm")
    p.add_argument("--splits_dir", default="./data/cora_llm/splits")
    p.add_argument("--hop_file", default="cora_4hops_ego_biased_8heads.json")
    p.add_argument("--configs_dir", default="./configs/cora_llm_v2")
    p.add_argument("--optuna_db", default="./results/cora_llm_v2/optuna.db")
    p.add_argument("--max_epochs", type=int, default=500)
    p.add_argument("--gcn_epochs", type=int, default=400)
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    os.makedirs(args.configs_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.optuna_db)), exist_ok=True)
    storage_url = f"sqlite:///{os.path.abspath(args.optuna_db)}"

    session = CoraSession(
        data_root=args.data_root,
        cora_llm_dir=args.cora_llm_dir,
        splits_dir=args.splits_dir,
        hop_file=args.hop_file,
        max_hops=4,
        device=args.device,
    )
    hm_variants = available_hopmasked_variants(args.cora_llm_dir)

    if args.mode in ("all", "hopmasked"):
        for split in args.splits:
            for feat in hm_variants:
                tune_study(
                    session, storage_url, args.configs_dir,
                    "hopmasked", feat, split,
                    args.n_trials, args.tune_seeds,
                    args.max_epochs, args.patience, args.gcn_epochs,
                )
            best_fused = select_best_fused_by_val(args.configs_dir, split)
            print(f"[tune_v2 best_fused] {split} -> {best_fused}", flush=True)

    if args.mode in ("all", "gcn"):
        for split in args.splits:
            best_fused = select_best_fused_by_val(args.configs_dir, split)
            for feat in ["bow", "ta_e5", best_fused]:
                tune_study(
                    session, storage_url, args.configs_dir,
                    "gcn", feat, split,
                    args.n_trials, args.tune_seeds,
                    args.max_epochs, args.patience, args.gcn_epochs,
                )


if __name__ == "__main__":
    main()
