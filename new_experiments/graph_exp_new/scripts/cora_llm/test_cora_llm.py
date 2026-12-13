"""Fast CPU unit tests for scripts/cora_llm pipeline (no GPU, no network, no heavy models)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from cora_splits import split_60_20_20
from scripts.cora_llm.align_cora import align_tape_to_pyg, parse_title_abstract
from scripts.cora_llm.download_tape import (
    _extract_drive_links,
    _find_gpt_dir,
    _gdown_and_unzip,
    _has_gpt_responses,
    _normalize_extracted_dirs,
)
from scripts.cora_llm.build_features import (
    DEFAULT_TAPE_TO_PYG_LABEL,
    build_prediction_tensor,
    extract_explanation,
    parse_ranked_predictions,
)
from scripts.cora_llm.ensemble import evaluate_softmax_ensemble
from scripts.cora_llm.feat_loader import load_cora_feat
from scripts.cora_llm.kea import build_kea_prompt, main as kea_main, parse_kea_descriptions
from scripts.cora_llm.summarize_results import summarize
from scripts.cora_llm.train_gcn import train_eval_gcn
from scripts.cora_llm.tune_hparams import pick_best_by_val


def _undirected_edge_index(edges):
    src, dst = [], []
    for u, v in edges:
        src.extend([u, v])
        dst.extend([v, u])
    return torch.tensor([src, dst], dtype=torch.long)


class TestCoraAlignment(unittest.TestCase):
    def test_duplicate_bow_resolved_by_neighborhood(self):
        # 8-node synthetic graph with distinct class counts [1, 3, 4] (matching how Cora's
        # 7 class counts are all distinct); nodes (1, 2) share exact BoW + label,
        # resolved uniquely via neighbor/edge consistency.
        n, d = 8, 6
        rng = np.random.RandomState(7)
        tx = rng.randint(0, 2, size=(n, d)).astype(np.float32)
        tx[2] = tx[1].copy()  # duplicate BoW
        ty = np.array([0, 1, 1, 1, 2, 2, 2, 2], dtype=np.int64)

        # Asymmetric edges so node 1 and node 2 have different neighbor sets / degrees:
        # 0-1, 1-4, 2-5, 2-6, 4-5, 5-6, 6-7, 3-7
        t_edges = [(0, 1), (1, 4), (2, 5), (2, 6), (4, 5), (5, 6), (6, 7), (3, 7)]

        # Arbitrary node permutation + label ID permutation + BoW column permutation
        true_perm = np.array([3, 2, 7, 1, 0, 5, 4, 6], dtype=np.int64)  # pyg[i] == tape[true_perm[i]]
        inv = np.argsort(true_perm)
        col_perm = rng.permutation(d)

        px = torch.from_numpy(tx[true_perm][:, col_perm].copy())
        py = torch.from_numpy((ty[true_perm] + 1) % 3)  # permuted label IDs with distinct counts
        p_edges = [(int(inv[u]), int(inv[v])) for u, v in t_edges]

        tape_data = SimpleNamespace(
            x=torch.from_numpy(tx),
            y=torch.from_numpy(ty),
            edge_index=_undirected_edge_index(t_edges),
        )
        pyg_data = SimpleNamespace(
            x=px,
            y=py,
            edge_index=_undirected_edge_index(p_edges),
        )

        perm, mapped_ty = align_tape_to_pyg(
            tape_data.x, tape_data.y, tape_data.edge_index,
            pyg_data.x, pyg_data.y, pyg_data.edge_index,
        )
        self.assertEqual(perm.tolist(), true_perm.tolist())
        self.assertTrue(np.array_equal(mapped_ty[perm], py.numpy()))

    def test_mismatched_edges_fail_loudly(self):
        tx = torch.eye(4, dtype=torch.float32)
        ty = torch.tensor([0, 1, 2, 3])
        tape_data = SimpleNamespace(x=tx, y=ty, edge_index=_undirected_edge_index([(0, 1), (1, 2), (2, 3)]))
        pyg_data = SimpleNamespace(x=tx.clone(), y=ty.clone(), edge_index=_undirected_edge_index([(0, 2), (1, 2), (2, 3)]))
        with self.assertRaises(RuntimeError):
            align_tape_to_pyg(
                tape_data.x, tape_data.y, tape_data.edge_index,
                pyg_data.x, pyg_data.y, pyg_data.edge_index,
            )

    def test_parse_title_abstract(self):
        t, a = parse_title_abstract("Title: Deep Graphs\nAbstract: Line one.\nLine two.")
        self.assertEqual(t, "Deep Graphs")
        self.assertEqual(a, "Line one. Line two.")

    def test_download_tape_fallback_without_gdown(self):
        import builtins
        import zipfile

        with tempfile.TemporaryDirectory() as tmp:
            readme = os.path.join(tmp, "README.md")
            with open(readme, "w", encoding="utf-8") as f:
                f.write("cora_orig: https://drive.google.com/file/d/ABC123/view\n")
                f.write("gpt_responses: https://drive.google.com/file/d/DEF456/view\n")
            links = _extract_drive_links(readme)
            self.assertEqual(links, {"cora_orig": "ABC123", "gpt_responses": "DEF456"})

            zip_path = os.path.join(tmp, "out.zip")
            dest_dir = os.path.join(tmp, "dest")
            real_import = builtins.__import__

            def _no_gdown(name, *args, **kwargs):
                if name == "gdown":
                    raise ModuleNotFoundError("No module named 'gdown'")
                return real_import(name, *args, **kwargs)

            def _fake_dl(fid, dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with zipfile.ZipFile(dst, "w") as zf:
                    zf.writestr("hello.txt", f"fid={fid}")
                return True

            with mock.patch("builtins.__import__", side_effect=_no_gdown):
                with mock.patch("scripts.cora_llm.download_tape._urllib_gdrive_download", side_effect=_fake_dl):
                    _gdown_and_unzip("ABC123", zip_path, dest_dir)
            with open(os.path.join(dest_dir, "hello.txt"), encoding="utf-8") as f:
                self.assertEqual(f.read(), "fid=ABC123")

            # Also verify _normalize_extracted_dirs locates nested / extensionless GPT responses
            tape_dir = os.path.join(tmp, "tape")
            nested_cora = os.path.join(tape_dir, "cora_gpt_dump", "cora")
            os.makedirs(nested_cora, exist_ok=True)
            with open(os.path.join(nested_cora, "0"), "w", encoding="utf-8") as f:
                f.write('{"choices": [{"message": {"content": "Theory"}}]}')
            self.assertFalse(_has_gpt_responses(tape_dir))
            _normalize_extracted_dirs(tape_dir)
            self.assertTrue(_has_gpt_responses(tape_dir))
            self.assertTrue(os.path.isfile(os.path.join(tape_dir, "gpt_responses", "Cora", "0.json")))

            # Verify TAPE README table with ogbn-arxiv listed BEFORE Cora selects Cora's link, not arxiv's
            readme_tbl = os.path.join(tmp, "README_tbl.md")
            with open(readme_tbl, "w", encoding="utf-8") as f:
                f.write("| Dataset | Orig | GPT Responses |\n")
                f.write("| ogbn-arxiv | [orig](https://drive.google.com/file/d/ARX_ORIG/view) | [gpt_responses](https://drive.google.com/file/d/ARX_GPT/view) |\n")
                f.write("| Cora | [cora_orig](https://drive.google.com/file/d/CORA_ORIG/view) | [gpt_responses](https://drive.google.com/file/d/CORA_GPT/view) |\n")
            tbl_links = _extract_drive_links(readme_tbl)
            self.assertEqual(tbl_links, {"cora_orig": "CORA_ORIG", "gpt_responses": "CORA_GPT"})

            # Verify ogbn-arxiv dir is never picked by _find_gpt_dir
            os.makedirs(os.path.join(tape_dir, "ogbn-arxiv"), exist_ok=True)
            with open(os.path.join(tape_dir, "ogbn-arxiv", "0.json"), "w", encoding="utf-8") as f:
                f.write("{}")
            self.assertNotIn("ogbn-arxiv", (_find_gpt_dir(tape_dir) or ""))


class TestCoraFeaturesAndParsing(unittest.TestCase):
    def test_prediction_parsing_cascade_and_failures(self):
        # 1. Exact
        r1, f1 = parse_ranked_predictions("Answer: 1. Neural Networks, 2. Theory, 3. Rule Learning\nExplanation: ...")
        self.assertFalse(f1)
        self.assertEqual(r1, [2, 6, 5])

        # 2. Edit distance typo (Nueral Netwrks, Probabilisitc Methodz)
        r2, f2 = parse_ranked_predictions("1. Nueral Netwrks\n2. Probabilisitc Methodz")
        self.assertFalse(f2)
        self.assertEqual(r2, [2, 3])

        # 3. Unparseable garbage
        r3, f3 = parse_ranked_predictions("I cannot classify this document.")
        self.assertTrue(f3)
        self.assertEqual(r3, [])

        # 4. Extract explanation strips prediction prefix
        expl = extract_explanation("Prediction: Theory\nExplanation: Uses PAC bounds and VC dimension.")
        self.assertEqual(expl, "Uses PAC bounds and VC dimension.")

        # 5. Build 21-d tensor + failure count + label_map
        p, n_fail, n_partial, top1 = build_prediction_tensor(
            ["Neural Networks\nTheory\nRule Learning", "garbage"],
            label_map=DEFAULT_TAPE_TO_PYG_LABEL,
        )
        self.assertEqual(tuple(p.shape), (2, 21))
        self.assertEqual(n_fail, 1)
        self.assertEqual(n_partial, 0)
        self.assertEqual(top1.tolist(), [DEFAULT_TAPE_TO_PYG_LABEL[2], -1])

    def test_kea_prompt_has_no_ground_truth_and_skip_works(self):
        prompt = build_kea_prompt("Graph Attention", "Attending over neighbors.")
        self.assertIn("Do not predict a category", prompt)
        self.assertIn("Case-Based Reasoning", prompt)
        self.assertNotIn("True label", prompt)

        entries = parse_kea_descriptions("- attention: weights neighbor messages\n- softmax: normalizes scores")
        self.assertEqual(len(entries), 2)

        with tempfile.TemporaryDirectory() as tmp:
            cora_dir = os.path.join(tmp, "data")
            out_dir = os.path.join(tmp, "feat")
            res_dir = os.path.join(tmp, "res")
            os.makedirs(cora_dir)
            with open(os.path.join(cora_dir, "cora_text.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps({"planetoid_idx": 0, "title": "A", "abstract": "B"}) + "\n")
            with mock.patch.dict(os.environ, {"LLM_BACKEND": "none"}, clear=False):
                with mock.patch("sys.argv", [
                    "kea.py", "--cora_dir", cora_dir, "--out_dir", out_dir, "--results_dir", res_dir
                ]):
                    kea_main()
            self.assertFalse(os.path.exists(os.path.join(out_dir, "kea_desc_e5.pt")))
            with open(os.path.join(res_dir, "kea_status.json"), encoding="utf-8") as f:
                st = json.load(f)
            self.assertEqual(st["status"], "skipped")


class TestSplitsLoaderAndModel(unittest.TestCase):
    def test_random_602020_splits_disjoint_and_independent(self):
        seen = []
        for s in range(10):
            torch.manual_seed(999 - s)
            m_tr, m_va, m_te = split_60_20_20(2708, s)
            self.assertEqual(int(m_tr.sum()), 1624)
            self.assertEqual(int(m_va.sum()), 541)
            self.assertEqual(int(m_te.sum()), 543)
            self.assertFalse((m_tr & m_va).any() or (m_tr & m_te).any() or (m_va & m_te).any())
            seen.append(tuple(m_te.nonzero(as_tuple=False).view(-1).tolist()))
        self.assertEqual(len(set(seen)), 10)

    def test_feat_loader_concat_and_apply_feature_view(self):
        from train_cora_tape import _apply_feature_view

        with tempfile.TemporaryDirectory() as tmp:
            n = 12
            torch.save(torch.ones(n, 1024), os.path.join(tmp, "ta_e5.pt"))
            torch.save(torch.full((n, 1024), 2.0), os.path.join(tmp, "e_e5.pt"))
            torch.save(torch.full((n, 1024), 3.0), os.path.join(tmp, "kea_desc_e5.pt"))
            torch.save(torch.ones(n, 384), os.path.join(tmp, "ta_minilm.pt"))
            torch.save(torch.ones(n, 21), os.path.join(tmp, "p.pt"))
            torch.save(torch.ones(n, 768), os.path.join(tmp, "tape_lm_ta_random_602020_s3.pt"))

            self.assertIsNone(load_cora_feat("bow", tmp, expected_nodes=n))
            self.assertEqual(tuple(load_cora_feat("ta_e5", tmp, expected_nodes=n).shape), (n, 1024))
            self.assertEqual(tuple(load_cora_feat("ta_minilm", tmp, expected_nodes=n).shape), (n, 384))
            self.assertEqual(tuple(load_cora_feat("p", tmp, expected_nodes=n).shape), (n, 21))
            ta_e = load_cora_feat("ta_e_e5", tmp, expected_nodes=n)
            self.assertEqual(tuple(ta_e.shape), (n, 2048))
            self.assertEqual(float(ta_e[0, 0]), 1.0)
            self.assertEqual(float(ta_e[0, 1024]), 2.0)
            kea = load_cora_feat("kea_e5", tmp, expected_nodes=n)
            self.assertEqual(tuple(kea.shape), (n, 2048))
            self.assertEqual(float(kea[0, 1024]), 3.0)
            lm = load_cora_feat("tape_lm_ta", tmp, split_name="random_602020", seed=3, expected_nodes=n)
            self.assertEqual(tuple(lm.shape), (n, 768))

            # Verify _apply_feature_view in train_cora_tape updates g.x & returns concatenated dim 2048
            mk = lambda: SimpleNamespace(graphs=[SimpleNamespace(x=torch.zeros(n, 1433), y=torch.zeros(n, dtype=torch.long), num_nodes=n)])
            tr_ds, va_ds, te_ds = mk(), mk(), mk()
            args = SimpleNamespace(
                cora_feat="ta_e_e5", cora_llm_dir=tmp, split_mode="planetoid",
                split_file=None, split_seed=-1, seed=0, feature_view="bow", feature_norm="none",
            )
            dim = _apply_feature_view(args, tr_ds, va_ds, te_ds, {})
            self.assertEqual(dim, 2048)
            self.assertEqual(tuple(tr_ds.graphs[0].x.shape), (n, 2048))

    def test_tune_picks_by_val_only(self):
        trials = [
            {"lr": 1e-3, "weight_decay": 5e-4, "embed_dropout": 0.2, "best_val": 0.85, "best_test": 0.70},
            {"lr": 5e-4, "weight_decay": 5e-5, "embed_dropout": 0.5, "best_val": 0.82, "best_test": 0.99},
        ]
        picked = pick_best_by_val(trials)
        self.assertEqual(picked["lr"], 1e-3)
        self.assertEqual(picked["val_acc"], 0.85)

    def test_softmax_ensemble_averaging(self):
        y_va = torch.tensor([0, 1, -1, 2])
        y_te = torch.tensor([-1, -1, 0, 1])
        d1 = {
            "val_logits": torch.tensor([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 5.0]]),
            "test_logits": torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0]]),
            "val_y": y_va, "test_y": y_te,
        }
        d2 = {
            "val_logits": d1["val_logits"].clone(),
            "test_logits": d1["test_logits"].clone(),
            "val_y": y_va, "test_y": y_te,
        }
        res = evaluate_softmax_ensemble([d1, d2])
        self.assertAlmostEqual(res["val_acc"], 1.0)
        self.assertAlmostEqual(res["test_acc"], 1.0)

        d_bad = dict(d2, test_y=torch.tensor([0, -1, 0, 1]))
        with self.assertRaises(AssertionError):
            evaluate_softmax_ensemble([d1, d_bad])

    def test_gcn_tiny_forward_eval(self):
        n = 18
        g = torch.Generator().manual_seed(0)
        x = torch.randn(n, 8, generator=g)
        y = torch.tensor([0, 1, 2] * 6)
        edges = [(i, (i + 1) % n) for i in range(n)]
        tr = torch.zeros(n, dtype=torch.bool); tr[:6] = True
        va = torch.zeros(n, dtype=torch.bool); va[6:12] = True
        te = torch.zeros(n, dtype=torch.bool); te[12:] = True
        out = train_eval_gcn(x, _undirected_edge_index(edges), y, tr, va, te, hidden_dim=8, epochs=5, seed=0)
        self.assertEqual(tuple(out["logits"].shape), (n, 3))
        self.assertEqual(out["feature_dim"], 8)

    def test_summarize_generates_tables_and_best_by_val(self):
        with tempfile.TemporaryDirectory() as tmp:
            for model, feat, va, te in [
                ("hopmasked", "bow", 0.80, 0.90),
                ("hopmasked", "ta_e5", 0.86, 0.88),
                ("gcn", "bow", 0.78, 0.79),
            ]:
                for split in ("planetoid", "random_602020"):
                    d = os.path.join(tmp, "runs", model, split, feat)
                    os.makedirs(d, exist_ok=True)
                    with open(os.path.join(d, "s0.json"), "w", encoding="utf-8") as f:
                        json.dump({"best_val": va, "best_test": te, "feature_dim": 1024 if feat == "ta_e5" else 1433}, f)
            with open(os.path.join(tmp, "kea_status.json"), "w", encoding="utf-8") as f:
                json.dump({"status": "skipped", "backend": "none", "model": None}, f)
            with open(os.path.join(tmp, "llm_zeroshot.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "n_nodes": 2708, "n_parse_failures": 5, "all_acc": 0.67,
                    "planetoid_test_acc": 0.677, "random_602020_test_acc_mean": 0.68, "random_602020_test_acc_std": 0.01,
                }, f)

            final_md = summarize(tmp)
            with open(final_md, encoding="utf-8") as f:
                text = f.read()
            self.assertIn("Table 1: Planetoid", text)
            self.assertIn("Table 2: Random 60/20/20", text)
            self.assertIn("**Best by validation (Planetoid):** `ta_e5`", text)
            self.assertIn("Parse failures", text.replace("Prediction parse failures", "Parse failures"))
            self.assertIn("0.6770", text)
            self.assertTrue(os.path.exists(os.path.join(tmp, "planetoid.csv")))
            self.assertTrue(os.path.exists(os.path.join(tmp, "random_602020.csv")))
            self.assertTrue(os.path.exists(os.path.join(tmp, "FINAL.csv")))


if __name__ == "__main__":
    unittest.main()
