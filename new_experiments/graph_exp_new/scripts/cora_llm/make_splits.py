"""Step 4: Generate and save 10 fixed random 60/20/20 splits (seeds 0..9) for Cora."""

from __future__ import annotations

import argparse
import os

import torch
from torch_geometric.datasets import Planetoid

from cora_splits import split_60_20_20


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", default="./data")
    p.add_argument("--out_dir", default="./data/cora_llm/splits")
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    pyg = Planetoid(root=args.data_root, name="Cora")[0]
    n = int(pyg.num_nodes)

    for s in args.seeds:
        out_path = os.path.join(args.out_dir, f"random_602020_s{s}.pt")
        if os.path.exists(out_path):
            continue
        m_tr, m_va, m_te = split_60_20_20(n, s)
        idx_tr = m_tr.nonzero(as_tuple=False).view(-1)
        idx_va = m_va.nonzero(as_tuple=False).view(-1)
        idx_te = m_te.nonzero(as_tuple=False).view(-1)
        torch.save({
            "idx_tr": idx_tr,
            "idx_va": idx_va,
            "idx_te": idx_te,
            "num_nodes": n,
            "scheme": "random_602020",
            "seed": s,
        }, out_path)
        print(f"[splits] saved {out_path} ({len(idx_tr)}/{len(idx_va)}/{len(idx_te)})", flush=True)


if __name__ == "__main__":
    main()
