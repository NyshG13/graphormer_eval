import unittest
import torch
from model_hop_masked_light_v2 import _Entmax15, HopMaskedMHA


class AttentionTests(unittest.TestCase):
    def test_entmax(self):
        scores = torch.tensor([[0., 0., -3.], [0., -torch.inf, -torch.inf],
                               [-torch.inf] * 3], requires_grad=True)
        p = _Entmax15.apply(scores)
        torch.testing.assert_close(p, torch.tensor([[.5, .5, 0.], [1., 0., 0.], [0.] * 3]))
        p.sum().backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        torch.autograd.gradcheck(_Entmax15.apply,
                                 torch.tensor([[.2, .1, -.5]], dtype=torch.double, requires_grad=True))

    def test_masks_and_gradients(self):
        for mode in ('softmax', 'entmax', 'gated', 'null'):
            layer = HopMaskedMHA(8, 2)
            layer.attention_mode = mode
            for name in ('gate_weight', 'null_key'):
                setattr(layer, name, torch.nn.Parameter(torch.zeros(1, 2, 1, 4)))
            for name in ('gate_bias', 'null_bias'):
                setattr(layer, name, torch.nn.Parameter(torch.zeros(1, 2, 1, 1)))
            x = torch.randn(1, 3, 8, requires_grad=True)
            mask = torch.ones(1, 2, 3, 3, dtype=torch.bool)
            mask[:, 0, 0] = False
            nodes = torch.tensor([[True, True, False]])
            seen = []
            layer.routing_observer = lambda a, b, valid, nm: seen.append(a)
            y = layer(x, mask, nodes)
            a = seen[0]
            self.assertEqual(a[:, :, :, 2].sum(), 0)
            self.assertEqual(a[:, :, 2].sum(), 0)
            self.assertEqual(a[:, 0, 0].sum(), 0)
            if mode == 'gated':
                self.assertAlmostEqual(layer.gate_mean.item(), .5)
                self.assertAlmostEqual(a[0, 1, 0].sum().item(), .5, places=5)
            if mode == 'null':
                self.assertLess(a[0, 1, 0].sum().item(), 1.)
            y.square().sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            if mode in ('gated', 'null'):
                bias = layer.gate_bias if mode == 'gated' else layer.null_bias
                self.assertGreater(bias.grad.abs().sum().item(), 0)
