# Pair prediction with train_hop_v2.py

Choose a task and give each decoder and seed a separate directory. The existing PCQM-Contact evaluation is unchanged.

```bash
ds=QM9-Contact  # or QM9-Distance, Cora-Link, ogbl-ddi, ogbl-collab
for decoder in dot dot_distance dot_path; do
  OMP_NUM_THREADS=1 python train_hop_v2.py --dataset "$ds" --device cuda:2 \
    --max_hops 10 --num_global_heads 1 --batch_size 32 --seed 0 \
    --use_path_embeddings --link_decoder "$decoder" \
    --save_dir "checkpoints/$ds/$decoder/seed0" || break
done
```

For SDF inputs, install RDKit and supply a sanitized 3D conformer file in ångströms. Example:

```bash
python train_hop_v2.py --dataset GEOM-Drugs --pair_sdf data/drugs.sdf \
  --use_path_embeddings --link_decoder dot_path --batch_size 8 --save_dir checkpoints/geom_drugs
```

| Dataset | Input and protocol | Metric |
|---|---|---|
| QM9-Distance (alias QM9) | PyG QM9, random 80/10/10 molecule split with fixed seed 42 | Pair MAE in Å |
| QM9-Contact | Same split and all unordered atom pairs, including hydrogens | Pooled AP |
| GEOM-QM9, GEOM-Drugs | Local SDF, every conformer in its molecule's split | Pair MAE in Å |
| PCQM4Mv2-Contact | Local PCQM4Mv2 training conformers in SDF | Pooled AP |
| Cora-Link | PyG Planetoid Cora, undirected 80/10/10 split, seed 42, one unique non-edge per edge | ROC-AUC |
| ogbl-ddi | Official OGB target split, local log degree features | Hits@20 |
| ogbl-collab | Official OGB time split, 128-dimensional author features | Hits@50 |

QM9, GEOM, PCQM4Mv2-Contact and Cora-Link are custom tasks. Do not compare AP to LRGB PCQM-Contact MRR. Each molecule supplies all unordered pairs. Contacts require at least five bonds along a finite shortest path and 3D distance below 3.5 Å. The hop cutoff never truncates target generation. Coordinates construct labels only. Regression uses softplus of the pair score and L1 loss. SDF splits hash canonical non-isomeric SMILES to buckets 0–7/8/9, approximately 80/10/10. The loader indexes the file once and reads conformers on demand. Convert native GEOM files to SDF first.

Network tasks use an induced one-hop subgraph around each query, alternating endpoint neighbors in node-ID order up to --pair_nodes (32 including endpoints). Only training edges supply context. The query is removed in both directions before degrees, paths and masks. This bounds dense attention memory but is expensive on millions of OGB pairs. Increase the cap to study truncation. OGB training uses one fixed random non-edge per positive from the complement of the train graph. Future edges are unknown during sampling. Validation and test use official positive and negative lists, with global strict Hits@K. Collaboration edges are treated as unweighted, with no validation edges added for testing.

OGB archives download to data/ogb/ddi.zip and data/ogb/collab.zip from Stanford (PyTorch 2.6+). QM9 and Cora download through PyG. New tasks use their own labels, so PCQM-specific --mrr_mode, --link_negatives, --link_num_neg and --audit_pcqm do not apply.
