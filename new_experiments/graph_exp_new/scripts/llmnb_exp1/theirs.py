"""Run LLMNodeBed code unmodified, from the directory it expects.

python theirs.py --nb_root DIR embedding
    LLMEncoder/GNN/embedding.py for Cora with Mistral-7B (mean pooling, last layer).
python theirs.py --nb_root DIR lm --settings semi sup --seeds 0 1 2 3 [--epochs N]
    LLMReasoner/TAPE LM fine-tuning, one subprocess per (setting, stream, seed).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import runpy
import subprocess
import sys
import types
from importlib.metadata import version

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LLM_NAME, LM_NAME = "Mistral-7B", "roberta"
OOM_EXIT = 77


def stub_torch_sparse() -> None:
    """common/__init__ imports H2GCN, which needs torch_sparse. Nothing here uses H2GCN."""
    try:
        import torch_sparse  # noqa: F401
    except Exception:
        sys.modules["torch_sparse"] = types.ModuleType("torch_sparse")


def hide_data_dir() -> None:
    """Keep their datasets/ folder from being imported as the HuggingFace `datasets` package.

    Call before their root is on sys.path. An installed `datasets` package is left alone.
    """
    if importlib.util.find_spec("datasets") is None:
        sys.modules["datasets"] = None


def run_embedding(nb_root: str) -> None:
    import torch
    hide_data_dir()
    out = os.path.join(nb_root, "datasets", LLM_NAME, "cora.pt")
    if not os.path.exists(out):
        # Their torch.load calls predate weights_only=True; cora.pt is checksum-verified in setup.
        os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        stub_torch_sparse()
        os.chdir(os.path.join(nb_root, "LLMEncoder", "GNN"))
        sys.argv = ["embedding.py", "--dataset=cora", f"--encoder_name={LLM_NAME}", "--use_cls=0",
                    "--device=" + ("cuda:0" if torch.cuda.is_available() else "cpu")]
        runpy.run_path("embedding.py", run_name="__main__")
    try:
        emb = torch.load(out, map_location="cpu", weights_only=True)
        if tuple(emb.shape) != (2708, 4096) or not torch.isfinite(emb).all():
            raise RuntimeError(f"Bad embedding {tuple(emb.shape)}")
    except Exception:  # e.g. an interrupted save; move it away so the next run regenerates it
        os.replace(out, out + ".bad")
        raise
    print(f"[embedding] ok {out} {tuple(emb.shape)} {emb.dtype}", flush=True)


def lm_one(nb_root: str, setting: str, stream: str, seed: int, epochs: int, accum: int) -> None:
    """LMTrainer(cfg).train() and .eval_and_save(), as in LLMReasoner/TAPE/trainLM.py."""
    os.environ.update(WANDB_DISABLED="true", TOKENIZERS_PARALLELISM="false")
    stub_torch_sparse()
    hide_data_dir()
    tape = os.path.join(nb_root, "LLMReasoner", "TAPE")
    os.chdir(tape)
    sys.path[:0] = [tape, nb_root]
    import torch
    import transformers
    from config import cfg, update_cfg
    import lm_trainer

    def training_args(**kw):
        # With eval_patience=50000 their eval/save step (1562) lies beyond the last training step,
        # so step evaluation, saving and load_best_model_at_end never act. Dropping them keeps the
        # result the same and works on every transformers version (evaluation_strategy was renamed).
        for k in ("evaluation_strategy", "eval_steps", "save_steps", "load_best_model_at_end", "save_total_limit"):
            kw.pop(k, None)
        # Loading in the main process gives the same batches and needs no worker start method.
        kw.update(save_strategy="no", report_to=[], dataloader_num_workers=0)
        if not torch.cuda.is_available():
            kw.pop("fp16", None)
            kw.pop("fp16_full_eval", None)
        if accum > 1 and kw.get("do_train"):  # same effective batch and warmup after an OOM
            kw["per_device_train_batch_size"] //= accum
            kw["gradient_accumulation_steps"] = accum
        if accum > 1:
            kw["per_device_eval_batch_size"] //= accum
        return transformers.TrainingArguments(**kw)

    lm_trainer.TrainingArguments = training_args
    # Newer transformers versions reject their wrapper classes unless SDPA support is declared. The
    # wrappers have no attention of their own, so this only passes the check.
    for cls in (lm_trainer.BertClassifier, lm_trainer.BertClaInfModel):
        cls._supports_sdpa = True
    # In their config, device > 0 means cuda:0 and 0 means CPU (only used by the unit test).
    opts = (f"dataset cora seed {seed} re_split {int(setting == 'sup')} device {int(torch.cuda.is_available())} "
            f"lm.train.epochs {epochs} lm.train.use_gpt {stream == 'E'} lm.train.llm_name {LLM_NAME}")
    trainer = lm_trainer.LMTrainer(update_cfg(cfg, opts))
    try:
        trainer.train()
        acc = trainer.eval_and_save()
    except torch.cuda.OutOfMemoryError as e:
        print(f"[lm] out of memory with accumulation {accum}: {e}", flush=True)
        sys.exit(OOM_EXIT)
    meta = {"setting": setting, "stream": stream, "seed": seed, "epochs": epochs, "accumulation": accum,
            "transformers": transformers.__version__, "torch": torch.__version__,
            **{k: float(acc[k]) for k in ("TrainAcc", "ValAcc", "TestAcc")}}
    with open(f"{trainer.ckpt_dir}.emb.meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def lm_all(nb_root: str, settings: list[str], seeds: list[int], epochs: int | None, summary: str) -> int:
    sys.path.insert(0, ROOT)
    from scripts.llmnb_exp1.core import CFG, tape_emb_path, write_json
    failed, metas = [], []
    accum_ok = 1
    for setting in settings:
        for seed in seeds:
            for stream in ("TA", "E"):
                n_ep = epochs or CFG["lm_epochs"][setting]
                meta_path = tape_emb_path(nb_root, setting, stream, seed) + ".meta.json"
                tag = f"{setting}/{stream}/seed{seed}"
                done = False
                if os.path.exists(meta_path):
                    with open(meta_path, encoding="utf-8") as f:
                        old = json.load(f)
                    done = old["epochs"] == n_ep and old["transformers"] == version("transformers")
                for accum in (a for a in (1, 2, 4, 8) if a >= accum_ok):
                    if done:
                        break
                    print(f"[lm] {tag} epochs={n_ep} accumulation={accum}", flush=True)
                    rc = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "--nb_root", nb_root,
                                         "lm_one", setting, stream, str(seed), str(n_ep), str(accum)]).returncode
                    done = rc == 0
                    if done:
                        accum_ok = accum
                    if rc != OOM_EXIT:
                        break
                if done:
                    with open(meta_path, encoding="utf-8") as f:
                        metas.append(json.load(f))
                else:
                    failed.append(tag)
    write_json(summary, metas)
    print(f"[lm] finished {len(metas)}, failed {failed}", flush=True)
    return 1 if failed else 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nb_root", required=True)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("embedding")
    a = sub.add_parser("lm")
    a.add_argument("--settings", nargs="+", default=["semi", "sup"])
    a.add_argument("--seeds", nargs="+", type=int, required=True)
    a.add_argument("--epochs", type=int, default=None)
    a.add_argument("--summary", required=True)
    o = sub.add_parser("lm_one")
    o.add_argument("setting")
    o.add_argument("stream")
    o.add_argument("seed", type=int)
    o.add_argument("epochs", type=int)
    o.add_argument("accum", type=int)
    args = p.parse_args()
    nb_root = os.path.abspath(args.nb_root)
    if args.cmd == "embedding":
        run_embedding(nb_root)
    elif args.cmd == "lm":
        sys.exit(lm_all(nb_root, args.settings, args.seeds, args.epochs, os.path.abspath(args.summary)))
    else:
        lm_one(nb_root, args.setting, args.stream, args.seed, args.epochs, args.accum)


if __name__ == "__main__":
    main()
