"""CPU tests on tiny synthetic graphs.

LLMNB_ROOT=/path/to/LLMNodeBed python -m pytest scripts/llmnb_exp1/test_llmnb_exp1.py
Tests that compare with LLMNodeBed's own scripts are skipped without a checkout; those that import
its full package also need transformers, yacs and pytz.
"""

import importlib.util
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from scripts.llmnb_exp1 import core, report, run_experiment, significance, theirs
from scripts.llmnb_exp1.hopmasked_gnn import HopMaskedGNN, build_dist_masks

SRC = os.environ.get("LLMNB_ROOT", os.path.join(ROOT, "external", "LLMNodeBed"))
needs_nb = pytest.mark.skipif(not os.path.isdir(os.path.join(SRC, "common")), reason="no LLMNodeBed checkout")
needs_hf = pytest.mark.skipif(any(importlib.util.find_spec(m) is None for m in ("transformers", "yacs", "pytz")),
                              reason="transformers/yacs/pytz missing")
HOP_HP = {"in_dropout": 0.2, "in_weight_decay": 5e-4, "dropout": 0.2, "sgc_alpha": 0.5, "consistency_weight": 1.0,
          "lr": 1e-3, "weight_decay": 5e-4, "embed_dropout": 0.2, **core.CFG["hopmasked_fixed"]}
N, C = 90, 3


def toy_graph(seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(N) % C
    same = y[:, None] == y[None, :]
    adj = torch.triu(torch.rand(N, N, generator=g) < torch.where(same, 0.10, 0.02), 1)
    ei = adj.nonzero().t()
    perm = torch.randperm(N, generator=g)
    masks = [torch.zeros(N, dtype=torch.bool) for _ in range(3)]
    for m, idx in zip(masks, (perm[:20], perm[20:50], perm[50:])):
        m[idx] = True
    x = F.one_hot(y, C).float() @ torch.randn(C, 12, generator=g) + 1.5 * torch.randn(N, 12, generator=g)
    return Data(x=x, edge_index=ei, y=y, train_mask=masks[0], val_mask=masks[1], test_mask=masks[2],
                raw_texts=[f"paper {i} about topic {int(c)}" for i, c in enumerate(y)], label_name=list("abc"),
                num_nodes=N)


@pytest.fixture(scope="module")
def nb(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("nb") / "LLMNodeBed")
    shutil.copytree(SRC, root, ignore=shutil.ignore_patterns(".git", "datasets", "results"))
    g = toy_graph()
    os.makedirs(os.path.join(root, "datasets", "Mistral-7B"))
    torch.save(g, os.path.join(root, "datasets", "cora.pt"))
    torch.save((g.x @ torch.randn(12, 16)).half(), os.path.join(root, "datasets", "Mistral-7B", "cora.pt"))
    os.makedirs(os.path.join(root, "results", "TAPE", "Mistral-7B"))
    with open(os.path.join(root, "results", "TAPE", "Mistral-7B", "cora.json"), "w") as f:
        for i in range(N):
            f.write(json.dumps({"idx": i, "answer": f"explanation {i}"}) + "\n")
    for setting in core.SETTINGS:
        for stream in ("TA", "E"):
            for s in (0, 1):
                p = core.tape_emb_path(root, setting, stream, s)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                w = torch.randn(12, 1024, generator=torch.Generator().manual_seed(s + 10 * len(stream)))
                (g.x @ w / 12).numpy().astype(np.float16).tofile(p)
                core.write_json(p + ".meta.json", {"epochs": 1})
    return root


def test_dist_masks_match_scipy():
    from scipy.sparse.csgraph import shortest_path
    ei = core.torch.cat([toy_graph().edge_index, toy_graph().edge_index.flip(0)], 1)
    a = np.zeros((N, N))
    a[ei[0], ei[1]] = 1
    d = shortest_path(a, unweighted=True)
    masks = build_dist_masks(ei, N)[0].numpy()
    for k in range(4):
        np.testing.assert_array_equal(masks[k] > 0, d == k)


def test_wrapper_interface():
    g = toy_graph()
    m = HopMaskedGNN(12, C, HOP_HP).eval()
    ei = torch.cat([g.edge_index, g.edge_index.flip(0)], 1)
    z = m(g.x, ei)
    assert z.shape == (N, C) and z.dtype == torch.float32
    torch.testing.assert_close(z, m(g.x, ei))


def test_hopmasked_training_matches_v2():
    """Same recipe as cora-llm-v2's CoraSession.run_hopmasked: same val trace result and test accuracy."""
    from metrics_hop_v2 import get_dataset_info
    from scripts.cora_llm_v2.runner_common import CoraSession
    g = toy_graph()
    ei = torch.cat([g.edge_index, g.edge_index.flip(0)], 1)
    y = g.y
    masks = (g.train_mask, g.val_mask, g.test_mask)

    v2 = CoraSession.__new__(CoraSession)
    v2.device, v2.max_hops, v2.y_full = "cpu", 4, y
    v2.hop_file = "cora_4hops_ego_biased_8heads.json"
    v2.dataset_info = dict(get_dataset_info("Cora"))
    v2.base_batch = SimpleNamespace(edge_index=ei, edge_attr=None, batch=torch.zeros(N, dtype=torch.long))
    v2.dist_masks, v2.node_masks = build_dist_masks(ei, N), torch.ones(1, N, dtype=torch.bool)
    v2.get_features = lambda spec: (g.x, None)
    v2.get_split_masks = lambda split, seed: masks

    bench = core.Bench.__new__(core.Bench)
    bench.device = torch.device("cpu")

    def set_seed(s):
        torch.manual_seed(s)
        np.random.seed(s)
    bench.set_seed = set_seed
    d = SimpleNamespace(edge_index=ei, y=y, masks=masks, num_classes=7, num_nodes=N)
    for w in (1.0, 0.0):
        hp = {**HOP_HP, "consistency_weight": w}
        a = v2.run_hopmasked("bow", "planetoid", 3, hp, max_epochs=25, patience=10)
        b = bench.train_one("HopMasked", g.x, d, hp, 3, 25, 10)
        assert b["n_params"] == a["n_params"]
        assert b["best_epoch"] - 1 == a["best_epoch"]
        assert b["val_acc"] == pytest.approx(100 * a["best_val"], abs=0.006)
        te = core.accuracy(b["logits"].argmax(1), y, masks[2])
        assert te == pytest.approx(100 * a["best_test"], abs=0.006)


def run_script(nb_root, subdir, script, argv):
    """Run an LLMNodeBed script in its own process; return stdout."""
    code = ("import sys, runpy; sys.path.insert(0, {h!r}); import theirs; theirs.stub_torch_sparse(); "
            "sys.path[:0] = ['.', {r!r}]; sys.argv = [{s!r}] + {a!r}; runpy.run_path({s!r}, run_name='__main__')"
            ).format(h=os.path.join(ROOT, "scripts", "llmnb_exp1"), r=nb_root, s=script, a=argv)
    r = subprocess.run([sys.executable, "-c", code], cwd=os.path.join(nb_root, subdir), capture_output=True,
                       text=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8",
                                                         "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"})
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


@needs_nb
@needs_hf
@pytest.mark.parametrize("setting", core.SETTINGS)
@pytest.mark.parametrize("gnn", ["GCN", "GAT", "SAGE"])
def test_gnn_loop_matches_their_script(nb, setting, gnn):
    bn = int(setting == "sup")
    out = run_script(nb, "LLMEncoder/GNN", "main.py", [
        "--dataset=cora", "--encoder_name=Mistral-7B", f"--gnn_type={gnn}", "--n_layers=3", "--hidden_dim=16",
        f"--batch_norm={bn}", f"--re_split={bn}", "--run_times=2", "--epochs=40", "--patience=15", "--device=cpu",
        "--write_result=0"])
    theirs_acc = [float(a) for a in re.findall(r"\[Times \d+\] Test Acc ([\d.]+)", out)]
    bench = core.Bench(nb, device="cpu")
    bench._budget = lambda pipeline: (40, 15)
    hp = {"n_layers": 3, "hidden_dim": 16, "dropout": 0.5, "batch_norm": bn, "residual_conn": 0,
          "lr": 0.01, "weight_decay": 5e-4}
    ours = [bench.run(setting, "gnn_llmemb", gnn, hp, s, evaluate_test=True)["test_acc"] for s in (0, 1)]
    assert len(theirs_acc) == 2 and ours == theirs_acc


@needs_nb
@needs_hf
@pytest.mark.parametrize("setting", core.SETTINGS)
def test_tape_matches_their_script(nb, setting):
    out = run_script(nb, "LLMReasoner/TAPE", "trainEnsemble.py", (
        f"dataset cora runs 2 device 0 re_split {int(setting == 'sup')} gnn.train.feature_type TA_E "
        "gnn.train.epochs 30 gnn.train.early_stop 10 gnn.model.hidden_dim 16").split())
    theirs_val = [float(a) for a in re.findall(r"\(TA_E\) ValAcc: ([\d.]+)", out)]
    theirs_acc = [float(a) for a in re.findall(r"\(TA_E\) ValAcc: [\d.]+, TestAcc: ([\d.]+)", out)]
    bench = core.Bench(nb, device="cpu")
    bench._budget = lambda pipeline: (30, 10)
    hp = {"n_layers": 2, "hidden_dim": 16, "dropout": 0.5, "batch_norm": 1, "residual_conn": 0,
          "lr": 0.01, "weight_decay": 0.0}
    runs = [bench.run(setting, "tape", "GCN", hp, s, evaluate_test=True) for s in (0, 1)]
    assert [r["test_acc"] for r in runs] == theirs_acc
    assert [r["val_acc"] for r in runs] == theirs_val


@needs_nb
def test_splits_shared_across_pipelines_and_seeded(nb):
    bench = core.Bench(nb, device="cpu")
    assert bench.data("semi", 0).split_hash == bench.data("semi", 1).split_hash
    assert bench.data("sup", 0).split_hash != bench.data("sup", 1).split_hash
    assert [int(m.sum()) for m in bench.data("sup", 0).masks] == [54, 18, 18]


@needs_nb
@pytest.mark.parametrize("model,hp", [("HopMasked", HOP_HP), ("GCN", {
    "n_layers": 2, "hidden_dim": 16, "dropout": 0.5, "batch_norm": 1, "residual_conn": 1, "lr": 0.01,
    "weight_decay": 0.0})])
def test_tuning_never_reads_test(nb, model, hp):
    """Scrambling test labels and deleting the test mask must not change the tuning objective."""
    bench = core.Bench(nb, device="cpu", max_epochs=6)
    a = bench.run("semi", "tape", model, hp, 0, evaluate_test=False)
    assert not any("test" in k for k in a)
    d = bench.data("semi", 0)
    d.y = torch.where(d.masks[2], (d.y + 1) % C, d.y)
    d.masks = [d.masks[0], d.masks[1], None]
    b = bench.run("semi", "tape", model, hp, 0, evaluate_test=False)
    a.pop("train_time"), b.pop("train_time")
    assert a == b


def test_statistics():
    assert significance.holm([0.01, 0.04, 0.03, None]) == pytest.approx([0.04, 0.09, 0.09, 1.0])
    s = significance.paired_stats([84.0, 85.0, 83.5, 84.5], [83.0, 83.5, 83.0, 84.5])
    from scipy import stats
    assert s["p_t"] == pytest.approx(stats.ttest_rel([84.0, 85.0, 83.5, 84.5], [83.0, 83.5, 83.0, 84.5]).pvalue)
    ci = stats.ttest_1samp([1.0, 1.5, 0.5, 0.0], 0).confidence_interval(0.95)
    assert (s["ci_low"], s["ci_high"]) == pytest.approx((ci.low, ci.high))
    assert (s["wins"], s["ties"], s["losses"]) == (3, 1, 0)
    same = significance.paired_stats([1, 2], [1, 2])
    assert same["p_t"] == same["p_wilcoxon"] == 1.0
    assert significance.paired_stats([2, 3], [1, 2])["p_t"] is None


@pytest.mark.parametrize("verdicts,e2", [
    (["better", "tied", "tied", "tied"], "Supported"), (["tied"] * 4, "Not supported"),
    (["worse", "tied", "tied", "tied"], "Not supported"), (["better", "worse", "tied", "tied"], "Mixed"),
    (["better", "incomplete", "tied", "tied"], "Hold")])
def test_decision_guide(verdicts, e2):
    text = "\n".join(report.decision([{"verdict": v} for v in verdicts]))
    assert f"**{e2}" in text.split("EXP2")[1].split("EXP4")[0]


def test_configs_resolve():
    for s in core.SETTINGS:
        assert set(HOP_HP) == set(run_experiment.v2_config(s, "gnn_llmemb"))
        assert set(run_experiment.v2_config(s, "tape")["per_stream"]) == {"TA", "E"}
        for p in core.PIPELINES:
            grid = run_experiment.grid_configs(s, p)
            default = {**core.CFG["gnn_fixed"][p], **core.CFG["script_default"][f"{s}/{p}"]}
            assert len(grid) == 12 and run_experiment.key_of(default) in map(run_experiment.key_of, grid)


@needs_nb
def test_all_stages_end_to_end(nb, tmp_path, monkeypatch):
    out = str(tmp_path / "res")

    def call(mod, *argv):
        monkeypatch.setattr(sys, "argv", ["x", "--out", out, "--seeds", "0", "1", *argv])
        mod.main()
    common = ["--nb_root", nb, "--device", "cpu", "--max_epochs", "3", "--quick"]
    call(run_experiment, "--stage", "grid", *common)
    call(run_experiment, "--stage", "tune", "--trials", "1", *common)
    call(run_experiment, "--stage", "tune", "--trials", "2", *common)  # resumes from sqlite
    call(run_experiment, "--stage", "final", *common)
    one = run_experiment.run_path(out, "sup", "tape", "HopMasked", "published", 1)
    rec, stamp = core.read_json(one), os.path.getmtime(one)
    assert {"val_acc", "test_acc", "n_params", "train_time", "config", "softmax_file"} <= set(rec)
    z = np.load(one.replace(".json", ".npz"))
    assert z["test_softmax"].shape == (18, C) and np.allclose(z["val_softmax"].sum(1), 1, atol=0.01)
    assert rec["test_acc"] == round(100 * float((z["test_softmax"].argmax(1) == z["test_y"]).mean()), 2)
    call(run_experiment, "--stage", "final", *common)
    assert os.path.getmtime(one) == stamp  # finished runs are skipped
    tuned = core.read_json(run_experiment.tuned_path(out, "semi", "tape", "HopMasked"))
    assert tuned["n_trials"] == 2

    os.remove(run_experiment.run_path(out, "semi", "tape", "GCN", "equal_budget", 1))
    call(significance)
    call(report)
    prim = core.read_json(os.path.join(out, "significance.json"))["primary"]
    assert len(prim) == 4
    assert [r["verdict"] for r in prim if (r["pipeline"], r["setting"]) == ("tape", "semi")] == ["incomplete"]
    text = open(os.path.join(out, "REPORT.md"), encoding="utf-8").read()
    for part in ("Primary comparisons", "Verdicts", "Decision guide", "Step 0", "Deviations"):
        assert part in text


def test_report_without_results(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path)])
    report.main()
    assert "MISSING" in open(tmp_path / "REPORT.md", encoding="utf-8").read()


def tiny_model(path, nb_root, hf_name, model_cls, config):
    """Save a small random model with a word-level tokenizer and point LLMNodeBed's model path at it."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {t: i for i, t in enumerate(["<s>", "<pad>", "</s>", "<unk>", "paper", "about", "topic", "explanation",
                                         *map(str, range(100))])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>", cls_token="<s>",
                            model_input_names=["input_ids", "attention_mask"]).save_pretrained(path)
    model_cls(config(vocab_size=len(vocab), num_attention_heads=4, intermediate_size=32,
                     max_position_embeddings=64)).save_pretrained(path)
    paths = os.path.join(nb_root, "common", "model_path.py")
    with open(paths, encoding="utf-8") as f:
        src = f.read()
    assert hf_name in src
    with open(paths, "w", encoding="utf-8") as f:
        f.write(src.replace(hf_name, path.replace("\\", "/")))


def launch(root, *argv):
    return subprocess.run([sys.executable, os.path.abspath(theirs.__file__), "--nb_root", root, *argv],
                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8"})


@needs_nb
@needs_hf
def test_lm_finetune_tiny_roberta(nb, tmp_path):
    """Their LMTrainer, through our launcher, with a tiny random RoBERTa of hidden size 1024."""
    if importlib.util.find_spec("accelerate") is None:
        pytest.skip("accelerate missing")
    from transformers import RobertaConfig, RobertaModel
    root = str(tmp_path / "nb")
    shutil.copytree(nb, root)
    tiny_model(str(tmp_path / "lm"), root, "sentence-transformers/all-roberta-large-v1", RobertaModel,
               lambda **kw: RobertaConfig(hidden_size=1024, num_hidden_layers=1, **kw))
    # 90 nodes at batch 32 would give a warmup of 1 step, which transformers rejects; Cora gives 51.
    cfg_path = os.path.join(root, "LLMReasoner", "TAPE", "config.py")
    with open(cfg_path, encoding="utf-8") as f:
        src = f.read()
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(src.replace("cfg.lm.train.batch_size = 32", "cfg.lm.train.batch_size = 8"))
    emb = core.tape_emb_path(root, "sup", "E", 0)
    before = np.fromfile(emb, dtype=np.float16)
    for accum in ("1", "2"):
        r = launch(root, "lm_one", "sup", "E", "0", "1", accum)
        assert r.returncode == 0, r.stderr[-3000:]
        after = np.fromfile(emb, dtype=np.float16)
        assert after.shape == (N * 1024,) and np.isfinite(after).all() and not np.array_equal(before, after)
        assert core.read_json(emb + ".meta.json")["accumulation"] == int(accum)


@needs_nb
@needs_hf
def test_embedding_script_tiny_mistral(nb, tmp_path):
    """Their embedding.py runs; the shape check then rejects the tiny output and moves it away."""
    from transformers import MistralConfig, MistralForCausalLM
    root = str(tmp_path / "nb")
    shutil.copytree(nb, root)
    tiny_model(str(tmp_path / "llm"), root, "mistralai/Mistral-7B-Instruct-v0.2", MistralForCausalLM,
               lambda **kw: MistralConfig(hidden_size=8, num_hidden_layers=1, num_key_value_heads=2, **kw))
    # torch 1.x has no half-precision matmul on CPU, so load the tiny model in full precision here.
    lm_py = os.path.join(root, "common", "lm.py")
    with open(lm_py, encoding="utf-8") as f:
        src = f.read()
    assert "torch_dtype=torch.float16" in src
    with open(lm_py, "w", encoding="utf-8") as f:
        f.write(src.replace("torch_dtype=torch.float16", "torch_dtype=torch.float32"))
    out = os.path.join(root, "datasets", "Mistral-7B", "cora.pt")
    os.remove(out)
    r = launch(root, "embedding")
    assert r.returncode != 0 and "Bad embedding (90, 8)" in r.stderr, r.stderr[-3000:]
    assert not os.path.exists(out) and torch.load(out + ".bad", weights_only=True).shape == (N, 8)
