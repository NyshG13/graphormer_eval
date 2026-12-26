import unittest
import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch_geometric.data import Data
from pair_tasks import molecule, negative_pairs, Queries, PairDataset, pair_metric


class PairTests(unittest.TestCase):
    def test_only_targets_change(self):
        i = torch.arange(5)
        edges = torch.stack((i, i + 1))
        g = Data(x=torch.ones(6, 11), edge_index=torch.cat((edges, edges.flip(0)), 1),
                 edge_attr=torch.ones(10, 4), pos=torch.zeros(6, 3), y=torch.ones(1))
        a = molecule(g, True)
        self.assertEqual(a.edge_label.sum(), 1)
        self.assertEqual(a.edge_label.numel(), 15)
        g.pos[-1, 0] = 3.5
        b = molecule(g, True)
        self.assertEqual(b.edge_label.sum(), 0)
        self.assertEqual(molecule(g, False).edge_label.max(), 3.5)
        self.assertEqual(set(b.keys()), {'x', 'edge_index', 'edge_attr',
                                         'edge_label_index', 'edge_label'})
        for key in ('x', 'edge_index', 'edge_attr', 'edge_label_index'):
            torch.testing.assert_close(a[key], b[key])

    def test_remove_query_before_paths(self):
        adj = csr_matrix(np.ones((3, 3)) - np.eye(3))
        queries = Queries(adj, None, [[0, 1]], [], 3)
        g, dist, pred = PairDataset(queries, [0], None, 6, True)[0]
        self.assertEqual(dist[0, 1], 2)
        self.assertEqual(dist[1, 0], 2)
        self.assertEqual(pred[0, 1], 2)
        self.assertEqual(g.edge_index.size(1), 4)

    def test_query_does_not_change_truncation(self):
        edges = np.zeros((6, 6))
        edges[0, [2, 4]] = edges[1, [3, 5]] = 1
        edges += edges.T.copy()
        x = torch.arange(6)[:, None]
        before = Queries(csr_matrix(edges), x, [], [[0, 1]], 3)[0]
        edges[0, 1] = edges[1, 0] = 1
        after = Queries(csr_matrix(edges), x, [[0, 1]], [], 3)[0]
        torch.testing.assert_close(before.x, after.x)
        torch.testing.assert_close(before.edge_index, after.edge_index)

    def test_negatives(self):
        edges = np.array([[1, 0], [2, 1]])
        neg = negative_pairs(edges, 4, 4, np.random.default_rng(42))
        self.assertEqual(set(map(tuple, neg)), {(0, 2), (0, 3), (1, 3), (2, 3)})

    def test_global_hits_strict_ties(self):
        for k in (20, 50):
            y = torch.tensor([1, 1] + [0] * (k + 1))
            scores = torch.tensor([2, 1] + list(range(k + 1)))
            self.assertEqual(pair_metric(f'hits{k}', scores, y), .5)
