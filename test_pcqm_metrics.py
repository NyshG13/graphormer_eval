import unittest
from types import SimpleNamespace
import torch
from metrics_hop_v2 import pcqm_graph_metrics, build_reference_link_targets


class PCQMTests(unittest.TestCase):
    def setUp(self):
        self.batch = SimpleNamespace(
            batch=torch.tensor([0, 0, 0, 0, 1, 1]), ptr=torch.tensor([0, 4, 6]),
            edge_label_index=torch.tensor([[0, 0, 0, 4], [1, 2, 3, 5]]),
            edge_label=torch.tensor([1, 1, 0, 1]))
        self.h = torch.zeros(6, 2)

    def test_rank_and_graph_weighting(self):
        bias = torch.zeros(2, 4, 4)
        bias[0, 0] = torch.tensor([4, 3, 2, 1])
        bias[1, 0, 1] = 1
        result = pcqm_graph_metrics(self.h, self.batch, bias)
        for key, expected in [('raw', 5/12), ('filtered', .5), ('ext_filtered', 1.)]:
            torch.testing.assert_close(result[key], torch.tensor([expected, 1.]))
            self.assertEqual(result[key + '_tie_rate'].sum(), 0)
        self.batch.edge_label_index[1, 2] = 0
        for k, v in pcqm_graph_metrics(self.h, self.batch, bias).items():
            torch.testing.assert_close(result[k], v)

    def test_ties(self):
        result = pcqm_graph_metrics(self.h, self.batch)
        self.assertAlmostEqual(result['raw_neutral'][0].item(), 25/48)
        self.assertAlmostEqual(result['filtered_neutral'][0].item(), 11/18)
        self.assertAlmostEqual(result['ext_filtered_neutral'][0].item(), .75)
        self.assertEqual(result['ext_filtered_tie_rate'][1], 0)

    def test_sampling(self):
        torch.manual_seed(0)
        edges, labels = build_reference_link_targets(self.batch)
        neg = edges[:, labels == 0].T.tolist()
        self.assertEqual(sorted(neg), [[0, 0], [0, 3], [4, 4]])
