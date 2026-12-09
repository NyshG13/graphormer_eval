"""Reproduce TAPE's exact Cora 60/20/20 splits and save them in PyG node order (Exp 14).

TAPE (core/data_utils/load_cora.py, get_cora_casestudy) orders nodes as the rows of
cora_orig/cora.content and splits with:
    np.random.seed(SEED); node_id = np.arange(N); np.random.shuffle(node_id)
    train = node_id[:int(0.6N)], val = node_id[int(0.6N):int(0.8N)], test = node_id[int(0.8N):]
for SEED in range(runs) (runs=4 by default). Our pipeline uses PyG Planetoid order,
so we map TAPE row ids -> PyG ids with prepare_cora_tape._align_to_pyg.

Saves --out_dir/split_s{seed}.pt = {idx_tr, idx_va, idx_te, num_nodes, scheme}.

Usage:
  python make_tape_splits.py --tape_repo_dir /tmp/TAPE --seeds 0 1 2 3
"""

from __future__ import annotations

import argparse
import os
import numpy as np
import torch
from torch_geometric.datasets import Planetoid

from prepare_cora_tape import _align_to_pyg, _load_tape_cora, _map_labels_by_count


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tape_repo_dir", required=True)
    p.add_argument("--out_dir", default="./data/Cora/splits_tape")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    pyg = Planetoid(root="./data", name="Cora")[0]
    n = int(pyg.num_nodes)
    tape = _load_tape_cora(args.tape_repo_dir)
    perm = _align_to_pyg(tape, pyg)  # tape_row[perm[j]] == pyg_node[j]
    if sorted(perm.tolist()) != list(range(n)):
        raise RuntimeError("TAPE->PyG alignment is not a bijection; cannot map splits.")
    pyg_of_tape = np.empty(n, dtype=np.int64)
    pyg_of_tape[perm] = np.arange(n)

    if getattr(tape, "y", None) is not None:
        ty = _map_labels_by_count(tape.y.view(-1).numpy(), pyg.y.view(-1).numpy())
        agree = float((ty[perm] == pyg.y.view(-1).numpy()).mean())
        print(f"[check] label agreement after alignment: {agree:.4f}", flush=True)
        if agree < 0.999:
            raise RuntimeError("Aligned labels disagree; refusing to write TAPE splits.")

    n_tr, n_va_end = int(n * 0.6), int(n * 0.8)
    for s in args.seeds:
        node_id = np.arange(n)
        np.random.RandomState(s).shuffle(node_id)  # == np.random.seed(s); np.random.shuffle(node_id)
        tr, va, te = (pyg_of_tape[np.sort(node_id[:n_tr])],
                      pyg_of_tape[np.sort(node_id[n_tr:n_va_end])],
                      pyg_of_tape[np.sort(node_id[n_va_end:])])
        out = os.path.join(args.out_dir, f"split_s{s}.pt")
        torch.save({"idx_tr": torch.from_numpy(np.sort(tr)), "idx_va": torch.from_numpy(np.sort(va)),
                    "idx_te": torch.from_numpy(np.sort(te)), "num_nodes": n, "scheme": "tape", "seed": s}, out)
        # overlap with our own RandomState split of the same seed, for information
        ours = np.random.RandomState(s).permutation(n)
        ov = len(set(te.tolist()) & set(ours[n_tr + int(0.2 * n):].tolist())) / len(te)
        print(f"[tape split s={s}] train={len(tr)} val={len(va)} test={len(te)} "
              f"| test overlap with PyG-order split: {ov:.2f} -> {out}", flush=True)


if __name__ == "__main__":
    main()
