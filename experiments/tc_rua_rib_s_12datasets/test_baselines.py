"""CPU-only smoke and invariance tests, no optimizer steps or datasets needed."""

import unittest

import torch
import torch.nn.functional as F

from baselines import Baseline, MODES


class BaselineTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.dims = [5, 8, 11]
        self.x = [torch.randn(6, d) for d in self.dims]
        self.m = torch.tensor(
            [[1, 1, 1], [1, 0, 0], [1, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1]],
            dtype=torch.float32,
        )

    def test_loss_and_gradients(self):
        for mode in MODES:
            net = Baseline(self.dims, 6, mode)
            for epoch in (1, 35):
                with self.subTest(mode=mode, epoch=epoch):
                    net.zero_grad(set_to_none=True)
                    p, loss, _ = net(self.x, self.m, torch.arange(6), epoch)
                    torch.testing.assert_close(p.sum(-1), torch.ones(6))
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    for param in net.parameters():
                        self.assertIsNotNone(param.grad)
                        self.assertTrue(torch.isfinite(param.grad).all())

    @torch.inference_mode()
    def test_missing_views_and_single_view_limit(self):
        changed = [
            v + 100 * (1 - self.m[:, i, None]) for i, v in enumerate(self.x)
        ]
        for mode in MODES:
            with self.subTest(mode=mode):
                net = Baseline(self.dims, 6, mode).eval()
                p, loss, _ = net(self.x, self.m)
                self.assertIsNone(loss)
                torch.testing.assert_close(p, net(changed, self.m)[0])
                hidden = net.enc(net.adapters[0](self.x[0]) + net.emb[0])
                z = net.cls(hidden)[1]
                alpha = 1 + F.softplus(z)
                expected = alpha / alpha.sum() if mode == "tmc" else z.softmax(-1)
                torch.testing.assert_close(p[1], expected)

    @torch.no_grad()
    def test_many_classes_and_views(self):
        dims = self.dims * 2
        for mode in MODES:
            with self.subTest(mode=mode):
                net = Baseline(dims, 101, mode).eval()
                p, _, _ = net(self.x * 2, self.m.repeat(1, 2))
                self.assertEqual(p.shape, (6, 101))
                torch.testing.assert_close(p.sum(-1), torch.ones(6))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
