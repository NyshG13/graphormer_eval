"""Fast CPU unit tests for scripts/cora_llm_v2 (fusion shapes/params, Optuna resume, ensembles, significance, report)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from types import SimpleNamespace

import optuna
import torch
from torch_geometric.data import Data

from model_cora_exp23 import HopMaskedTransformerModel
from scripts.cora_llm.feat_loader import fuse_feature_parts, resolve_feature_spec
from scripts.cora_llm.train_gcn import train_eval_gcn
from scripts.cora_llm_v2.ensemble_v2 import (
    _candidate_sets_for_split,
    select_simplex_weights_on_val,
    simplex_grid,
)
from scripts.cora_llm_v2.significance import paired_stats
from scripts.cora_llm_v2.summarize_v2 import summarize_v2
from scripts.cora_llm_v2.tune_v2 import _complete_count, _save_best_config, select_best_fused_by_val
from train_cora_tape import build_optimizer_and_schedulers


def _tiny_cora_batch(n: int, dim: int):
    x = torch.randn(n, dim)
    src = list(range(n)) + list(range(1, n)) + [0]
    dst = [((i + 1) % n) for i in range(n)] + list(range(n - 1)) + [n - 1]
    ei = torch.tensor([src, dst], dtype=torch.long)
    batch = Data(x=x, edge_index=ei, y=torch.arange(n) % 7)
    batch.batch = torch.zeros(n, dtype=torch.long)
    dist = torch.zeros(1, 4, n, n, dtype=torch.float32)
    eye = torch.eye(n, dtype=torch.bool)
    dist[0, 0] = eye.float()
    dist[0, 1] = (~eye).float()
    nm = torch.ones(1, n, dtype=torch.bool)
    return batch, dist, nm


class TestStep2FeatureFusion(unittest.TestCase):
    def test_fuse_parts_and_resolve_spec(self):
        self.assertEqual(resolve_feature_spec("bow"), ("bow", "concat"))
        self.assertEqual(resolve_feature_spec("ta_e_e5__proj_concat"), ("ta_e_e5", "proj_concat"))

        rng = torch.Generator().manual_seed(0)
        p1 = torch.randn(10, 1024, generator=rng) * 3.0
        p2 = torch.randn(10, 1024, generator=rng) * 0.5

        tc, dc = fuse_feature_parts([p1, p2], "concat")
        self.assertEqual(tuple(tc.shape), (10, 2048))
        self.assertEqual(dc, [1024, 1024])

        tp, dp = fuse_feature_parts([p1, p2], "proj_concat")
        self.assertEqual(tuple(tp.shape), (10, 2048))
        self.assertEqual(dp, [1024, 1024])

        tm, dm = fuse_feature_parts([p1, p2], "mean")
        self.assertEqual(tuple(tm.shape), (10, 1024))
        self.assertEqual(dm, [1024])
        exp_m = 0.5 * (torch.nn.functional.normalize(p1, p=2, dim=-1) + torch.nn.functional.normalize(p2, p=2, dim=-1))
        self.assertTrue(torch.allclose(tm, exp_m, atol=1e-6))

        ts, ds = fuse_feature_parts([p1, p2], "sum")
        self.assertEqual(tuple(ts.shape), (10, 1024))
        self.assertEqual(ds, [1024])
        self.assertTrue(torch.allclose(ts, 2.0 * exp_m, atol=1e-6))

    def test_hopmasked_and_gcn_fusion_shapes_and_param_counts(self):
        common = dict(
            hidden_dim=128, num_heads=8, ffn_ratio=2.0, num_layers=2,
            max_hops=4, hop_mode="file", hop_file="cora_4hops_ego_biased_8heads.json",
            linear_head=True, output_dim=7, task_level="node", dataset_name="Cora",
            no_random_global=True, missing_shell="self", sgc_alpha=0.5,
        )
        m_concat = HopMaskedTransformerModel(node_feat_dim=2048, feat_fusion="concat", **common)
        m_mean = HopMaskedTransformerModel(node_feat_dim=1024, feat_fusion="mean", **common)
        m_proj = HopMaskedTransformerModel(
            node_feat_dim=2048, feat_fusion="proj_concat", feat_part_dims=[1024, 1024], **common,
        )

        # Input projection param counts: concat=262,272; mean=131,200; proj_concat=2*(1024*64+64)=131,200
        enc_p = lambda m: sum(p.numel() for n, p in m.named_parameters() if n.startswith("encoder.proj."))
        self.assertEqual(enc_p(m_concat), 2048 * 128 + 128)
        self.assertEqual(enc_p(m_mean), 1024 * 128 + 128)
        self.assertEqual(enc_p(m_proj), 2 * (1024 * 64 + 64))
        self.assertEqual(enc_p(m_proj), enc_p(m_mean))

        # Both proj_concat branches receive in_weight_decay via build_optimizer_and_schedulers
        opt_args = SimpleNamespace(
            dataset="cora", lr=1e-3, lr_min=1e-4, weight_decay=5e-4,
            in_weight_decay=0.002, warmup_ratio=0.01, lr_scheduler="cosine",
            cosine_epochs=None, max_epochs=10, reduce_lr_patience=5,
        )
        opt, _, _ = build_optimizer_and_schedulers(m_proj, opt_args, 1, True)
        wd_groups = {g["weight_decay"]: len(g["params"]) for g in opt.param_groups}
        self.assertEqual(wd_groups.get(0.002), 2)

        # Forward pass shapes
        for model, dim in [(m_concat, 2048), (m_mean, 1024), (m_proj, 2048)]:
            b, dm, nm = _tiny_cora_batch(8, dim)
            logits, _, _, _ = model(b, dm, nm)
            self.assertEqual(tuple(logits.shape), (8, 7))

        # TwoLayerGCN proj_concat support + param parity with mean
        n = 12
        ei = torch.tensor([[i for i in range(n)], [(i + 1) % n for i in range(n)]], dtype=torch.long)
        y = torch.arange(n) % 7
        tr = torch.zeros(n, dtype=torch.bool); tr[:4] = True
        va = torch.zeros(n, dtype=torch.bool); va[4:8] = True
        te = torch.zeros(n, dtype=torch.bool); te[8:] = True
        g_concat = train_eval_gcn(torch.randn(n, 2048), ei, y, tr, va, te, hidden_dim=64, epochs=2, feat_fusion="concat")
        g_proj = train_eval_gcn(
            torch.randn(n, 2048), ei, y, tr, va, te, hidden_dim=64, epochs=2,
            feat_fusion="proj_concat", part_dims=[1024, 1024], in_dropout=0.2,
        )
        self.assertEqual(tuple(g_proj["logits"].shape), (n, 7))
        self.assertLess(g_proj["n_params"], g_concat["n_params"])


class TestOptunaEnsembleSignificanceReport(unittest.TestCase):
    def test_optuna_sqlite_resume_and_best_fused(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db = f"sqlite:///{os.path.join(tmp, 'optuna.db')}"
            cfg_dir = os.path.join(tmp, "configs")
            study = optuna.create_study(study_name="hopmasked__ta_e_e5__mean__planetoid", storage=db, direction="maximize", load_if_exists=True)
            study.optimize(lambda t: float(t.suggest_categorical("lr", [1e-3, 5e-4])), n_trials=2)
            self.assertEqual(_complete_count(study), 2)

            # Re-open same study & top up to 5 trials
            study2 = optuna.create_study(study_name="hopmasked__ta_e_e5__mean__planetoid", storage=db, direction="maximize", load_if_exists=True)
            study2.optimize(lambda t: float(t.suggest_categorical("lr", [1e-3, 5e-4])), n_trials=5 - _complete_count(study2))
            self.assertEqual(_complete_count(study2), 5)
            _save_best_config(cfg_dir, "hopmasked", "ta_e_e5__mean", "planetoid", study2)

            with open(os.path.join(cfg_dir, "best_hopmasked_kea_e5__mean_planetoid.json"), "w", encoding="utf-8") as f:
                json.dump({"model": "hopmasked", "feat_spec": "kea_e5__mean", "split": "planetoid", "val_acc": 0.91, "hparams": {}}, f)
            best_f = select_best_fused_by_val(cfg_dir, "planetoid")
            self.assertEqual(best_f, "kea_e5__mean")
            study._storage._backend.engine.dispose()
            study2._storage._backend.engine.dispose()

    def test_ensemble_v2_no_p_and_val_simplex(self):
        self.assertEqual(len(simplex_grid(2, 10)), 11)
        self.assertEqual(len(simplex_grid(3, 10)), 66)
        with tempfile.TemporaryDirectory() as tmp:
            csets = _candidate_sets_for_split(tmp, "planetoid")
            for members in csets.values():
                self.assertNotIn("p", members)

        # Member 0 uniquely achieves 100% VAL accuracy only at w=[1.0, 0.0]
        # (since 0.9*0.52 + 0.1*0.0 = 0.468 < 0.5), even though Member 1 wins TEST.
        y_va = torch.tensor([0, 1, -1])
        y_te = torch.tensor([-1, -1, 0])
        m0 = {
            "val_probs": torch.tensor([[0.52, 0.48], [0.1, 0.9], [0.5, 0.5]]),
            "test_probs": torch.tensor([[0.5, 0.5], [0.5, 0.5], [0.1, 0.9]]),
            "val_y": y_va, "test_y": y_te,
        }
        m1 = {
            "val_probs": torch.tensor([[0.0, 1.0], [0.8, 0.2], [0.5, 0.5]]),
            "test_probs": torch.tensor([[0.5, 0.5], [0.5, 0.5], [0.9, 0.1]]),
            "val_y": y_va, "test_y": y_te,
        }
        w, stats = select_simplex_weights_on_val([[m0, m1], [m0, m1]], steps=10)
        self.assertEqual(w, [1.0, 0.0])
        self.assertAlmostEqual(stats["tuned"]["val_mean"], 1.0)
        self.assertAlmostEqual(stats["equal"]["val_mean"], 0.5)

    def test_paired_significance_and_summarize_v2(self):
        a = [0.85, 0.86, 0.84, 0.88, 0.87, 0.86, 0.85, 0.89, 0.86, 0.87]
        b = [0.82, 0.83, 0.81, 0.84, 0.83, 0.83, 0.82, 0.85, 0.83, 0.84]
        s = paired_stats(a, b)
        self.assertEqual((s["wins"], s["ties"], s["losses"]), (10, 0, 0))
        self.assertGreater(s["mean_diff"], 0.02)
        self.assertLess(s["t_pvalue"], 1e-4)
        self.assertLess(s["wilcoxon_pvalue"], 0.01)

        s_same = paired_stats(a, a)
        self.assertEqual(s_same["t_pvalue"], 1.0)
        self.assertEqual(s_same["wilcoxon_pvalue"], 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            res_dir = os.path.join(tmp, "v2")
            cfg_dir = os.path.join(tmp, "cfg")
            os.makedirs(cfg_dir)
            v1_csv = os.path.join(tmp, "v1.csv")
            with open(v1_csv, "w", encoding="utf-8") as f:
                f.write("split,name,kind,n_seeds,hop_test_mean,hop_test_std,gcn_test_mean,gcn_test_std,val_mean,val_std,feature_dim\n")
                f.write("planetoid,bow,feature,10,0.82,0.005,0.82,0.005,0.81,0.005,1433\n")
                f.write("planetoid,ta_e_e5,feature,10,0.83,0.005,0.835,0.003,0.84,0.005,2048\n")
            for sp in ("planetoid", "random_602020"):
                with open(os.path.join(cfg_dir, f"best_fused_{sp}.json"), "w", encoding="utf-8") as f:
                    json.dump({"split": sp, "best_fused": "ta_e_e5__proj_concat", "val_acc": 0.86}, f)
                for mk, ft, t_vals, v_vals, dim, npa in [
                    ("hopmasked", "bow", b, b, 1433, 290000),
                    ("hopmasked", "ta_e_e5__proj_concat", a, a, 2048, 240000),
                    ("gcn", "bow", b, b, 1433, 92000),
                ]:
                    rdir = os.path.join(res_dir, "runs", mk, sp, ft)
                    os.makedirs(rdir, exist_ok=True)
                    with open(os.path.join(cfg_dir, f"best_{mk}_{ft}_{sp}.json"), "w", encoding="utf-8") as f:
                        json.dump({"model": mk, "feat_spec": ft, "split": sp, "val_acc": v_vals[0], "hparams": {"lr": 0.001}}, f)
                    for idx, (tv, vv) in enumerate(zip(t_vals, v_vals)):
                        with open(os.path.join(rdir, f"s{idx}.json"), "w", encoding="utf-8") as f:
                            json.dump({"seed": idx, "best_test": tv, "best_val": vv, "feature_dim": dim, "n_params": npa}, f)

            from scripts.cora_llm_v2.significance import compute_significance
            sig = compute_significance(res_dir)
            with open(os.path.join(res_dir, "significance.json"), "w", encoding="utf-8") as f:
                json.dump(sig, f)

            out_md = summarize_v2(res_dir, cfg_dir, v1_csv)
            with open(out_md, encoding="utf-8") as f:
                txt = f.read()
            self.assertIn("Best by validation (planetoid)", txt)
            self.assertIn("Δ vs v1", txt)
            self.assertIn("Δ vs tuned bow [95% CI]", txt)
            self.assertIn("p (Wilcoxon)", txt)
            self.assertIn("HopMasked vs. Tuned GCN", txt)
            self.assertTrue(os.path.exists(os.path.join(res_dir, "FINAL.csv")))


if __name__ == "__main__":
    unittest.main()
