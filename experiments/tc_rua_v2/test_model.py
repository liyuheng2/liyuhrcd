"""Run with python -m unittest -v."""

import unittest
import torch as t
from model import Model, utility, dual, norm, corim_gradient, log
from run import MODES


class FormulaTests(unittest.TestCase):
    def setUp(self):
        t.manual_seed(123)
        self.x = [t.randn(4, d) for d in (5, 7, 9)]
        self.y = t.tensor([0, 1, 2, 0])
        self.mask = t.tensor(
            [[1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0]]
        )
        self.net = Model([5, 7, 9], 3, "full")

    def test_leave_one_out(self):
        _, l, p, *_ = self.net.encode(self.x)
        m = self.mask
        exact = utility(p, l, m, self.y)
        for b in [0, 1, 3]:
            valid = m[b].bool()

            def true(mask):
                return (p[b, mask].mean(0) + l[b, mask].mean(0).softmax(0))[
                    self.y[b]
                ] / 2

            gains = []
            for i in t.where(valid)[0]:
                new = valid.clone()
                new[i] = False
                gains.append(true(valid).log() - true(new).log())
            t.testing.assert_close(exact[b, valid], t.stack(gains).tanh().softmax(0))

    def test_mask_and_inference(self):
        changed = [v + (1 - self.mask[:, j, None]) * 100 for j, v in enumerate(self.x)]
        for mode in MODES:
            net = Model([5, 7, 9], 3, mode).eval()
            p, _, _ = net(self.x, self.mask)
            t.testing.assert_close(p.sum(1), t.ones(4))
            t.testing.assert_close(p, net(changed, self.mask)[0], msg=mode)
        self.net.eval()
        p, _, a = self.net(self.x, self.mask)
        t.testing.assert_close(a["w"], norm(self.mask))
        t.testing.assert_close(p[2], self.net.encode(self.x)[2][2, 1])
        t.testing.assert_close(
            p, self.net(self.x, self.mask, self.y, self.x, self.mask)[0]
        )

    def test_gradients(self):
        net = self.net
        t.nn.init.normal_(net.readout.weight)
        _, loss, a = net(self.x, self.mask, self.y, self.x, self.mask * 0.2)

        def check(value, param, expected=True):
            g = t.autograd.grad(value, param, allow_unused=True, retain_graph=True)[0]
            self.assertEqual(g is not None and g.abs().sum().item() > 0, expected)

        check(a["rua"], net.q[0].weight)
        check(a["rua"], net.head[-1].weight, False)
        check(a["risk"], net.adapters[0][0].weight)
        check(a["risk"], net.enc[0].weight)
        check(a["risk"], net.cls.weight, False)
        check(loss - a["rua"] - a["risk"], net.q[0].weight)
        check(a["dh"].sum(), a["ro"], False)
        _, warm, _ = net(self.x, self.mask, self.y, self.x, self.mask * 0.2, 2)
        check(warm, net.adapters[0][0].weight, False)
        check(warm, net.enc[0].weight, False)
        check(warm, net.obs.weight)

    def test_single_view_batch(self):
        mask = t.zeros_like(self.mask)
        mask[:, 0] = 1
        p, loss, a = self.net(self.x, mask, self.y, self.x, mask * 0.2)
        self.assertEqual(float(a["rua"].detach()), 0)
        loss.backward()
        self.assertTrue(t.isfinite(loss))
        self.assertTrue(
            all(
                t.isfinite(v.grad).all()
                for v in self.net.parameters()
                if v.grad is not None
            )
        )

    def test_corim_gradient(self):
        p = t.randn(4, 3, 5, dtype=t.float64).softmax(2)
        w = norm(self.mask.double()).requires_grad_()
        mix = (w[..., None] * p).sum(1, True)
        entropy = lambda x: -(x * log(x)).sum(-1)
        js = entropy((p + mix) / 2) - (entropy(p) + entropy(mix)) / 2
        risk = (
            entropy(mix).sum()
            + (entropy(p) * w).sum()
            + (js * norm(self.mask.double())).sum()
        )
        t.testing.assert_close(
            corim_gradient(p, self.mask.double(), w), t.autograd.grad(risk, w)[0]
        )


if __name__ == "__main__":
    unittest.main()
