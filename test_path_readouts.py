import unittest
import torch
from model_hop_masked_light_v2 import GraphPathReadout


class PathReadouts(unittest.TestCase):
    def test_invariance_and_empty_shells(self):
        torch.manual_seed(1)
        nodes = torch.randn(2, 4, 8)
        mask = torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0]], dtype=torch.bool)
        paths = torch.randn(2, 4, 4, 8, requires_grad=True)
        dm = torch.zeros(2, 4, 4, 4)
        dm[:, 1, 0, 1] = dm[:, 1, 1, 0] = 1
        dm[:, 2, 1, 2] = dm[:, 2, 2, 1] = 1
        pooled = (nodes * mask[..., None]).sum(1)
        p = [2, 3, 1, 0]
        for mode in ("endpoint", "hop_pool", "gated", "residual"):
            for pool in ("sum", "mean"):
                layer = GraphPathReadout(mode, 8, 5, 4, 2, pool)
                def evaluate(nodes, paths, dm, mask):
                    out, delta = layer(pooled, nodes, paths, dm, mask)
                    return out if delta is None else delta
                if mode == "residual":
                    self.assertEqual(evaluate(nodes, paths, dm, mask).abs().sum(), 0)
                    layer.scale.data.fill_(1)
                original = evaluate(nodes, paths, dm, mask)
                actual = evaluate(nodes[:, p], paths[:, p][:, :, p],
                                  dm[:, :, p][:, :, :, p], mask[:, p])
                torch.testing.assert_close(original, actual)
                grad, = torch.autograd.grad(original.sum(), paths)
                self.assertEqual(grad[1].abs().sum(), 0)
                self.assertEqual(grad[0, 0, 2].abs().sum(), 0)
                self.assertGreater(grad[0, 0, 1].abs().sum(), 0)
