"""Pair supervision. Only the input topology is used for masks and paths."""
from functools import partial
from pathlib import Path
import gzip
import io
import zipfile
from itertools import zip_longest
import hashlib
import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch_geometric.data import Data


def registry():
    tasks = {}
    for name, metric, width in [
        ("QM9-Distance", "mae", 11), ("QM9-Contact", "macro_ap", 11),
        ("GEOM-QM9", "mae", 2), ("GEOM-Drugs", "mae", 2),
        ("PCQM4Mv2-Contact", "macro_ap", 2),
        ("Cora-Link", "rocauc", 1433), ("ogbl-ddi", "hits20", 1),
        ("ogbl-collab", "hits50", 128),
    ]:
        tasks[name] = dict(source="pairs", level="link", output_dim=1,
                           node_encoder="linear", node_feat_dim=width,
                           edge_feat_dim=4 if name.startswith("QM9") else 1,
                           metric_name=metric,
                           task_type="regression" if metric == "mae" else "multi_label")
    return tasks


def molecule(g, contact):
    # Each unordered pair occurs once. Never expose coordinates or graph targets.
    i, j = torch.triu_indices(g.num_nodes, g.num_nodes, offset=1)
    y = (g.pos[i] - g.pos[j]).norm(dim=-1)
    if contact:
        from data import _compute_dist_matrix_single
        d = _compute_dist_matrix_single((g.num_nodes, g.edge_index.numpy()), g.num_nodes)
        y = ((torch.from_numpy(d)[i, j] >= 5) & (y < 3.5)).float()
    return Data(x=g.x.float(), edge_index=g.edge_index.long(), edge_attr=g.edge_attr.float(),
                edge_label_index=torch.stack((i, j)), edge_label=y)


class SDF:
    """Index conformers by byte offset, grouping by canonical molecular graph."""
    def __init__(self, path):
        from rdkit import Chem
        self.path = path
        self.splits = [[], [], []]
        with open(path, 'rb') as f:
            while True:
                offset = f.tell()
                block = self.read(f)
                if not block:
                    break
                mol = Chem.MolFromMolBlock(block, removeHs=False)
                if mol is None or mol.GetNumAtoms() < 2 or not mol.GetConformer().Is3D():
                    raise ValueError(f"Invalid 3D SDF record at byte {offset}")
                key = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=False)
                bucket = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], 'big') % 10
                self.splits[max(0, bucket - 7)].append(offset)

    @staticmethod
    def read(f):
        lines = []
        for line in f:
            if line.strip() == b'$$$$':
                break
            lines.append(line)
        return b''.join(lines).decode(errors='replace')

    def __getitem__(self, offset):
        from rdkit import Chem
        with open(self.path, 'rb') as f:
            f.seek(offset)
            mol = Chem.MolFromMolBlock(self.read(f), removeHs=False)
        x = [[a.GetAtomicNum(), a.GetFormalCharge()] for a in mol.GetAtoms()]
        edges, attr = [], []
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            edges.extend([(i, j), (j, i)])
            attr.extend([bond.GetBondTypeAsDouble()] * 2)
        return Data(x=torch.tensor(x), pos=torch.tensor(mol.GetConformer().GetPositions()).float(),
                    edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).t(),
                    edge_attr=torch.tensor(attr).reshape(-1, 1))


class Queries:
    """Bounded induced graph per query. Only training edges can enter context."""
    def __init__(self, adj, x, pos, neg, limit):
        self.adj, self.x, self.limit = adj, x, limit
        self.pos, self.neg = pos, neg

    def __len__(self):
        return len(self.pos) + len(self.neg)

    def __getitem__(self, index):
        positive = index < len(self.pos)
        u, v = map(int, self.pos[index] if positive else self.neg[index - len(self.pos)])
        # Exclude both endpoints from neighbor selection before taking the cap.
        def neighbors(i):
            a = self.adj
            ids = a.indices[a.indptr[i]:a.indptr[i + 1]]
            return ids[(ids != u) & (ids != v)]
        nodes = [u, v]
        seen = {u, v}
        for pair in zip_longest(neighbors(u), neighbors(v)):
            for w in pair:
                if w is not None and w not in seen and len(nodes) < self.limit:
                    nodes.append(int(w))
                    seen.add(w)
            if len(nodes) == self.limit:
                break
        sub = self.adj[nodes][:, nodes].tocoo()
        keep = (sub.row >= 2) | (sub.col >= 2)
        ei = torch.from_numpy(np.stack((sub.row[keep], sub.col[keep]))).long()
        x = (self.x[nodes] if self.x is not None else
             torch.bincount(ei[0], minlength=len(nodes)).float().log1p()[:, None])
        return Data(x=x, edge_index=ei, edge_attr=torch.ones(ei.size(1), 1),
                    edge_label_index=torch.tensor([[0], [1]]), edge_label=torch.tensor([float(positive)]))


def negative_pairs(edges, n, count, rng):
    # Sample unordered distinct non-edges without allocating an N x N matrix.
    blocked = np.unique(edges.min(1) * n + edges.max(1))
    if count > n * (n - 1) // 2 - len(blocked):
        raise ValueError("Too few non-edges")
    chosen = np.empty(0, dtype=np.int64)
    while len(chosen) < count:
        a, b = rng.integers(n, size=(2, 2 * (count - len(chosen))))
        ids = np.minimum(a, b) * n + np.maximum(a, b)
        chosen = np.union1d(chosen, np.setdiff1d(ids[a != b], blocked))
    ids = rng.choice(chosen, count, replace=False)
    return np.stack((ids // n, ids % n), axis=1)


def ogb_archive(name):
    """Read only the official split files and node features from OGB v1."""
    key = name.removeprefix("ogbl-")
    protocol = {"ddi": "target", "collab": "time"}[key]
    path = Path("data/ogb") / (key + ".zip")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://snap.stanford.edu/ogb/data/linkproppred/{key}.zip"
        torch.hub.download_url_to_file(url, str(path))
    with zipfile.ZipFile(path) as archive:
        n = int(gzip.decompress(archive.read(f"{key}/raw/num-node-list.csv.gz")))
        x = None
        if key == "collab":
            with archive.open("collab/raw/node-feat.csv.gz") as stream:
                x = torch.from_numpy(np.loadtxt(gzip.GzipFile(fileobj=stream),
                                               delimiter=",", dtype=np.float32))
        # The original OGB split dictionaries contain NumPy arrays.
        allowed = [np.ndarray, np.dtype, (np.core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
                   type(np.dtype("float32")), type(np.dtype("int64")), type(np.dtype("int32"))]
        with torch.serialization.safe_globals(allowed):
            splits = {part: torch.load(io.BytesIO(archive.read(
                f"{key}/split/{protocol}/{part}.pt")), weights_only=True)
                for part in ("train", "valid", "test")}
    return n, x, splits


def network_splits(name, limit):
    rng = np.random.default_rng(42)
    if name == "Cora-Link":
        from torch_geometric.datasets import Planetoid
        g = Planetoid("data/Planetoid", "Cora")[0]
        x, n = g.x, g.num_nodes
        edges = g.edge_index.numpy().T
        edges = rng.permutation(edges[edges[:, 0] < edges[:, 1]])
        cut = [int(len(edges)*.8), int(len(edges)*.9)]
        pos = np.split(edges, cut)
        neg = np.split(negative_pairs(edges, n, len(edges), rng), cut)
    else:
        n, x, split = ogb_archive(name)
        pos = [np.asarray(split[k]["edge"], dtype=np.int64) for k in ("train", "valid", "test")]
        neg = [negative_pairs(pos[0], n, len(pos[0]), rng)]
        neg.extend(np.asarray(split[k]["edge_neg"]) for k in ("valid", "test"))
    i, j = pos[0].T
    adj = csr_matrix((np.ones(len(i), dtype=bool), (i, j)), shape=(n, n))
    adj = adj.maximum(adj.T)
    adj.sort_indices()
    return [Queries(adj, x, p, q, limit) for p, q in zip(pos, neg)]


class PairDataset:
    def __init__(self, source, indices, contact, hops, paths):
        self.source, self.indices, self.contact = source, indices, contact
        self.hops, self.paths = hops, paths

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        from data import _compute_dist_matrix_single, _compute_pred_matrix_single
        g = self.source[int(self.indices[index])]
        if self.contact is not None:
            g = molecule(g, self.contact)
        args = g.num_nodes, g.edge_index.numpy()
        result = g, _compute_dist_matrix_single(args, self.hops)
        return result + (_compute_pred_matrix_single(args),) if self.paths else result


def loaders(info, batch_size, workers, hops, paths, indexed, ties, limit, sdf):
    from data import collate_with_dist_masks
    name = info["name"]
    if name.startswith("QM9-"):
        from torch_geometric.datasets import QM9
        source = QM9("data/QM9")
        n = len(source)
        splits = np.split(np.random.default_rng(42).permutation(n), [int(.8*n), int(.9*n)])
    elif name.startswith(("GEOM-", "PCQM4Mv2-")):
        source = SDF(sdf or Path("data") / (name + ".sdf"))
        splits = source.splits
    else:
        if limit < 3:
            raise ValueError("--pair_nodes must be at least 3")
        source = None
        splits = network_splits(name, limit)
    datasets = []
    for split in splits:
        if not len(split):
            raise ValueError(f"Empty {name} split")
        datasets.append(PairDataset(source, split, name.endswith("-Contact"), hops, paths)
                        if source is not None else PairDataset(split, range(len(split)), None, hops, paths))
    collate = partial(collate_with_dist_masks, max_hops=hops, use_path_embeddings=paths,
                      dist_as_index=indexed, path_ties=ties)
    batches = [torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=i == 0,
               num_workers=workers, collate_fn=collate) for i, ds in enumerate(datasets)]
    return (*batches, *datasets)


def pair_metric(metric, predictions, labels):
    from sklearn.metrics import average_precision_score, roc_auc_score
    if metric == "mae":
        return (predictions - labels).abs().mean().item()
    if metric == "macro_ap":
        return average_precision_score(labels.numpy(), predictions.numpy())
    if metric == "rocauc":
        return roc_auc_score(labels.numpy(), predictions.numpy())
    k = int(metric.removeprefix("hits"))
    neg = predictions[labels == 0]
    if len(neg) < k:
        return 1.0
    threshold = neg.topk(k).values[-1]
    return (predictions[labels == 1] > threshold).float().mean().item()
