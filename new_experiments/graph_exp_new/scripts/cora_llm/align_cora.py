"""Step 1: Align TAPE Cora node ordering to PyG Planetoid Cora order.

Matches nodes by exact 1433-d binary BoW vector and label, resolving duplicate
BoW+label signatures via neighborhood/edge consistency. Strictly asserts that
all 2708 nodes are matched bijectively, labels are identical, and the remapped
undirected edge set equals Planetoid's edge set.

Saves:
  data/cora_llm/perm.pt          {"perm": (2708,) long, "num_nodes": 2708, "label_map": ...}
  data/cora_llm/cora_text.jsonl  {"planetoid_idx", "title", "abstract", "gpt_response"}
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import to_undirected

from prepare_cora_tape import (
    _load_gpt_responses,
    _load_tape_cora,
    _map_labels_by_count,
    _wl_colors,
)


def _undirected_adj_and_edges(edge_index: torch.Tensor, n: int):
    nbrs = [set() for _ in range(n)]
    edges = set()
    if edge_index is not None and edge_index.numel() > 0:
        ei = to_undirected(edge_index, num_nodes=n).cpu().numpy()
        for u, v in zip(ei[0], ei[1]):
            u, v = int(u), int(v)
            if u != v:
                nbrs[u].add(v)
                nbrs[v].add(u)
                edges.add((min(u, v), max(u, v)))
    return nbrs, edges


def _recover_col_perm(tx: np.ndarray, ty: np.ndarray, tape_ei: torch.Tensor,
                      px: np.ndarray, py: np.ndarray, pyg_ei: torch.Tensor) -> np.ndarray:
    """Recover BoW column permutation if TAPE and PyG ordered vocabulary columns differently."""
    n, f = tx.shape
    t_nbrs, _ = _undirected_adj_and_edges(tape_ei, n)
    p_nbrs, _ = _undirected_adj_and_edges(pyg_ei, n)
    t_wl = _wl_colors(tape_ei, [(int(ty[i]), len(t_nbrs[i]), int(tx[i].sum())) for i in range(n)])
    p_wl = _wl_colors(pyg_ei, [(int(py[j]), len(p_nbrs[j]), int(px[j].sum())) for j in range(n)])

    from collections import Counter
    tc, pc = Counter(t_wl), Counter(p_wl)
    common = [c for c in tc if tc[c] == 1 and pc.get(c, 0) == 1]
    min_anchors = min(32, max(2, n // 2))
    if len(common) < min_anchors:
        raise RuntimeError(
            f"Too few 1-WL anchor nodes ({len(common)}/{n}) to recover BoW column permutation"
        )
    t_idx = {c: i for i, c in enumerate(t_wl) if tc[c] == 1}
    p_idx = {c: j for j, c in enumerate(p_wl) if pc[c] == 1}
    t_anc = np.array([t_idx[c] for c in common], dtype=np.int64)
    p_anc = np.array([p_idx[c] for c in common], dtype=np.int64)

    col_map = defaultdict(list)
    for col in range(f):
        col_map[tx[t_anc, col].tobytes()].append(col)
    col_perm = np.zeros(f, dtype=np.int64)
    for col in range(f):
        hits = col_map.get(px[p_anc, col].tobytes())
        if not hits:
            raise RuntimeError("Failed to recover BoW column permutation between TAPE and PyG")
        col_perm[col] = hits.pop(0)
    return tx[:, col_perm]


def align_tape_to_pyg(
    tape_x: torch.Tensor,
    tape_y: torch.Tensor,
    tape_edge_index: torch.Tensor,
    pyg_x: torch.Tensor,
    pyg_y: torch.Tensor,
    pyg_edge_index: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (perm, mapped_tape_y) with tape_node[perm[pyg_idx]] == pyg_node[pyg_idx].

    Matches by exact binary BoW vector + mapped label, resolving duplicate BoW
    vectors via iterative neighborhood/edge consistency, and strictly asserts
    bijection, label equality, and undirected edge-set equality.
    """
    n = int(pyg_x.size(0))
    if tape_x is None or tape_y is None or tape_edge_index is None:
        raise RuntimeError("TAPE Cora data must provide x, y, and edge_index for verified alignment")
    if tape_x.shape != pyg_x.shape:
        raise RuntimeError(f"Feature shape mismatch: TAPE {tuple(tape_x.shape)} vs PyG {tuple(pyg_x.shape)}")

    tx = (tape_x > 0).cpu().numpy().astype(np.uint8)
    px = (pyg_x > 0).cpu().numpy().astype(np.uint8)
    ty = _map_labels_by_count(tape_y.view(-1).cpu().numpy(), pyg_y.view(-1).cpu().numpy())
    py = pyg_y.view(-1).cpu().numpy()

    t_nbrs, t_edges = _undirected_adj_and_edges(tape_edge_index, n)
    p_nbrs, p_edges = _undirected_adj_and_edges(pyg_edge_index, n)

    if np.array_equal(tx, px) and np.array_equal(ty, py) and t_edges == p_edges:
        return np.arange(n, dtype=np.int64), ty

    def _bucket_keys(x_mat):
        tb = defaultdict(list)
        pb = defaultdict(list)
        for i in range(n):
            tb[(x_mat[i].tobytes(), int(ty[i]))].append(i)
        for j in range(n):
            pb[(px[j].tobytes(), int(py[j]))].append(j)
        return tb, pb

    t_buckets, p_buckets = _bucket_keys(tx)
    if set(t_buckets.keys()) != set(p_buckets.keys()):
        tx = _recover_col_perm(tx, ty, tape_edge_index, px, py, pyg_edge_index)
        t_buckets, p_buckets = _bucket_keys(tx)
        if set(t_buckets.keys()) != set(p_buckets.keys()):
            raise RuntimeError("BoW+label multisets do not match between TAPE and PyG even after column alignment")

    for k in t_buckets:
        if len(t_buckets[k]) != len(p_buckets[k]):
            raise RuntimeError(f"Bucket size mismatch for a BoW+label signature: {len(t_buckets[k])} vs {len(p_buckets[k])}")

    perm = np.full(n, -1, dtype=np.int64)
    inv = np.full(n, -1, dtype=np.int64)
    unresolved = []

    for k, ts in t_buckets.items():
        ps = p_buckets[k]
        if len(ts) == 1:
            t, p = ts[0], ps[0]
            perm[p] = t
            inv[t] = p
        else:
            unresolved.append((ts, ps))

    # Resolve duplicate BoW+label buckets iteratively by neighborhood consistency
    changed = True
    while unresolved and changed:
        changed = False
        next_unresolved = []
        for ts, ps in unresolved:
            t_sigs = defaultdict(list)
            p_sigs = defaultdict(list)
            for t in ts:
                anchor_nbrs = tuple(sorted(int(inv[u]) for u in t_nbrs[t] if inv[u] >= 0))
                nbr_lbls = tuple(sorted(int(ty[u]) for u in t_nbrs[t]))
                sig = (anchor_nbrs, len(t_nbrs[t]), nbr_lbls)
                t_sigs[sig].append(t)
            for p in ps:
                anchor_nbrs = tuple(sorted(int(v) for v in p_nbrs[p] if perm[v] >= 0))
                nbr_lbls = tuple(sorted(int(py[v]) for v in p_nbrs[p]))
                sig = (anchor_nbrs, len(p_nbrs[p]), nbr_lbls)
                p_sigs[sig].append(p)
            if set(t_sigs.keys()) != set(p_sigs.keys()):
                raise RuntimeError("Duplicate BoW nodes fail neighborhood consistency check")
            for sig, sub_ts in t_sigs.items():
                sub_ps = p_sigs[sig]
                if len(sub_ts) != len(sub_ps):
                    raise RuntimeError("Duplicate BoW neighborhood bucket cardinality mismatch")
                if len(sub_ts) == 1:
                    t, p = sub_ts[0], sub_ps[0]
                    perm[p] = t
                    inv[t] = p
                    changed = True
                else:
                    next_unresolved.append((sub_ts, sub_ps))
        unresolved = next_unresolved

    # Exact backtracking edge-consistency search for any remaining symmetric twin buckets
    if unresolved:
        rem_ps = [p for _, ps in unresolved for p in ps]
        cand_ts = {p: list(ts) for ts, ps in unresolved for p in ps}
        used_t = set(int(t) for t in perm if t >= 0)

        def _backtrack(idx: int) -> bool:
            if idx == len(rem_ps):
                return True
            p = rem_ps[idx]
            for t in cand_ts[p]:
                if t in used_t:
                    continue
                # Check edge consistency against all already-assigned neighbors
                ok = True
                for pn in p_nbrs[p]:
                    if perm[pn] >= 0 and perm[pn] not in t_nbrs[t]:
                        ok = False
                        break
                if not ok:
                    continue
                for tn in t_nbrs[t]:
                    if inv[tn] >= 0 and inv[tn] not in p_nbrs[p]:
                        ok = False
                        break
                if not ok:
                    continue
                perm[p] = t
                inv[t] = p
                used_t.add(t)
                if _backtrack(idx + 1):
                    return True
                perm[p] = -1
                inv[t] = -1
                used_t.remove(t)
            return False

        if not _backtrack(0):
            raise RuntimeError("Could not resolve duplicate BoW nodes with edge consistency")

    # Strict final assertions
    if (perm < 0).any() or sorted(perm.tolist()) != list(range(n)):
        raise RuntimeError(f"Alignment failed bijection check over {n} nodes")
    if not np.array_equal(ty[perm], py):
        mismatches = int((ty[perm] != py).sum())
        raise RuntimeError(f"Aligned labels differ at {mismatches}/{n} nodes")
    remapped_edges = {(min(int(inv[u]), int(inv[v])), max(int(inv[u]), int(inv[v]))) for u, v in t_edges}
    if remapped_edges != p_edges:
        raise RuntimeError(
            f"Remapped TAPE edges != Planetoid edges "
            f"(|extra|={len(remapped_edges - p_edges)}, |missing|={len(p_edges - remapped_edges)})"
        )
    return perm, ty


def parse_title_abstract(raw_text: str) -> tuple[str, str]:
    """Split TAPE raw text into clean (title, abstract) strings."""
    lines = [ln.strip() for ln in str(raw_text).splitlines() if ln.strip()]
    title, abs_parts = "", []
    in_abs = False
    for ln in lines:
        low = ln.lower()
        if low.startswith("title:"):
            title = ln.split(":", 1)[1].strip()
            in_abs = False
        elif low.startswith("abstract:"):
            abs_parts.append(ln.split(":", 1)[1].strip())
            in_abs = True
        elif in_abs:
            abs_parts.append(ln)
    if not title and lines:
        title = lines[0]
        if len(lines) > 1 and not abs_parts:
            abs_parts = lines[1:]
    return title, " ".join(abs_parts).strip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tape_repo_dir", default="./data/cora_llm/TAPE")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--out_dir", default="./data/cora_llm")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    pyg = Planetoid(root=args.data_root, name="Cora")[0]
    tape = _load_tape_cora(args.tape_repo_dir)
    n = int(pyg.num_nodes)

    perm, ty_mapped = align_tape_to_pyg(
        tape.x, tape.y, getattr(tape, "edge_index", None),
        pyg.x, pyg.y, pyg.edge_index,
    )
    if n != 2708:
        raise RuntimeError(f"Expected 2708 Cora nodes, got {n}")
    print(f"[align] ASSERT OK: {n} nodes matched bijectively, labels identical, undirected edges identical.",
          flush=True)

    expl_raw, _ = _load_gpt_responses(args.tape_repo_dir, n)
    if len(expl_raw) != n or sum(1 for t in expl_raw if t.strip()) == 0:
        raise RuntimeError(f"Missing or empty TAPE GPT responses under {args.tape_repo_dir}")

    perm_path = os.path.join(args.out_dir, "perm.pt")
    # Build canonical TAPE class id (0..6) -> PyG label id map
    t_raw = tape.y.view(-1).cpu().numpy()
    p_raw = pyg.y.view(-1).cpu().numpy()
    label_map = {}
    for ti, pi in zip(t_raw[perm], p_raw):
        label_map[int(ti)] = int(pi)
    if len(label_map) != 7 or set(label_map.values()) != set(range(7)):
        raise RuntimeError(f"Invalid Cora label_map inferred: {label_map}")

    torch.save({
        "perm": torch.from_numpy(perm).long(),
        "num_nodes": n,
        "tape_y_mapped": torch.from_numpy(ty_mapped).long(),
        "label_map": label_map,
    }, perm_path)

    jsonl_path = os.path.join(args.out_dir, "cora_text.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for pyg_idx in range(n):
            tape_idx = int(perm[pyg_idx])
            title, abstract = parse_title_abstract(tape.raw_texts[tape_idx])
            rec = {
                "planetoid_idx": pyg_idx,
                "tape_idx": tape_idx,
                "title": title,
                "abstract": abstract,
                "gpt_response": str(expl_raw[tape_idx]),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[align] saved {perm_path} and {jsonl_path} ({n} rows)", flush=True)


if __name__ == "__main__":
    main()
