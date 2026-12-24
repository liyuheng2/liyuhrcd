"""Independent CPU checks for the ablations, prior and selective prediction."""
import math
import unittest
from unittest.mock import patch

import torch as t
from torch.distributions import Categorical, Normal, kl_divergence

import experiment
from model import Model, MODES


def same(a, b):
    t.testing.assert_close(a, b, rtol=1e-9, atol=1e-11)


class Controls(unittest.TestCase):
    def setUp(self):
        self.mask = t.tensor([[1, 1, 1], [1, 0, 1], [0, 1, 0], [1, 1, 0]],
                             dtype=t.float64)
        self.labels = t.tensor([2, 0, 1, 2])
        self.dims = [3, 5, 4]
        g = t.Generator().manual_seed(125)
        self.x = [t.randn(4, k, dtype=t.float64, generator=g) for k in self.dims]
        self.ref = [t.randn(4, k, dtype=t.float64, generator=g, requires_grad=True)
                    for k in self.dims]

    def model(self, mode="repair"):
        # Nonzero simulated trained head: distinguish no_damage from zero_target.
        with t.random.fork_rng(devices=[]), t.no_grad():
            t.random.default_generator.manual_seed(328)
            net = Model(self.dims, 3, mode).double()
            net.read.weight.normal_(std=0.035)
            net.read.bias.copy_(t.tensor([0.25, 0.05], dtype=t.float64))
            net.entropy_weight.fill_(0.13)
        return net

    def run_one(self, net):
        with t.random.fork_rng(devices=[]):
            t.random.default_generator.manual_seed(879)
            return net(self.x, self.mask, y=self.labels, clean=self.ref, stage=3)

    @t.no_grad()
    def oracle(self, net):
        # Loop over observed modalities only. Reconstruct each repaired or
        # removed distribution directly from the remaining per-view logits.
        a, z, l, p, _ = net.encode(self.x)
        _, _, l0, p0, _ = net.encode(self.ref)
        h = Categorical(probs=p).entropy() / math.log(3)
        h0 = Categorical(probs=p0).entropy() / math.log(3)
        js, b, g = (t.zeros_like(h) for _ in range(3))
        for n, mask in enumerate(self.mask):
            indices = mask.nonzero().flatten().tolist()
            if len(indices) < 2:
                continue
            def log_truth(views):
                logits = t.stack(views)
                prob = (logits.softmax(-1).mean(0) + logits.mean(0).softmax(0)) / 2
                return prob[self.labels[n]].log()
            present = log_truth([l[n, i] for i in indices])
            for i in indices:
                left = [l[n, j] for j in indices if i != j]
                removed = log_truth(left)
                g[n, i] = (present - removed).tanh()
                b[n, i] = (log_truth(left + [l0[n, i]]) - removed).tanh()
                other = t.stack(left).softmax(-1).mean(0)
                mid = Categorical(probs=(p[n, i] + other) / 2)
                js[n, i] = (mid.entropy() - (Categorical(probs=p[n, i]).entropy()
                            + Categorical(probs=other).entropy()) / 2) / math.log(2)
        return a, z, h, h0, js, b, g

    def test_control_matrix(self):
        net0 = self.model()
        a, z, h, h0, js, b, g = self.oracle(net0)
        v = t.cat([a, z, h[..., None], js[..., None]], -1)
        mu, lv = net0.posterior(v).chunk(2, -1)
        with t.random.fork_rng(devices=[]):
            t.random.default_generator.manual_seed(879)
            u = mu + lv.mul(0.5).exp() * t.randn_like(mu)
        residual = u - u.mean(-1, True)
        eligible = self.mask.bool() & (self.mask.sum(1, True) > 1)
        self.assertGreater((b - g).abs().max().item(), 0.001)
        self.assertEqual(len(MODES), 8)
        for mode in MODES:
            with self.subTest(mode=mode):
                net = self.model(mode)
                for p1, p2 in zip(net.parameters(), net0.parameters()):
                    self.assertTrue(t.equal(p1, p2))
                seen = []
                net.read.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0]))
                _, loss, aux = self.run_one(net)
                same(aux["entropy"], h)
                same(aux["js"], js)
                read_in = u if mode == "no_orth" else residual
                same(seen[0], read_in)
                if mode != "no_orth":
                    same((seen[0] * u.mean(-1, True)).sum(-1), t.zeros_like(h))
                center = {"g_prior": g, "current": g, "fixed": t.zeros_like(b)}.get(mode, b)
                kl = kl_divergence(Normal(mu, lv.mul(.5).exp()),
                                   Normal(center[..., None], 1.)).mean(-1)
                same(aux["kl"], kl[self.mask.bool()].mean())
                d, o = net0.read(read_in).unbind(-1)
                ambiguity = (h - d.tanh()).clamp(0, 1)
                obs = (o + net0.entropy_weight * ambiguity).clamp(-2, 2)
                target = b - g
                if mode in ("current", "zero_target", "no_damage"):
                    target = t.zeros_like(b)
                if mode == "no_damage":
                    obs = t.zeros_like(b)
                same(aux["A"], ambiguity * self.mask)
                same(aux["O"], obs * eligible)
                same(aux["err_o"], (obs - target)[eligible].square().mean())
                same(aux["err_a"], (d.tanh() - h + h0)[self.mask.bool()].square().mean() / 4)
                gate = (u.mean(-1).clamp(-1, 1) - obs).clamp(-1, 1)
                gate = gate.masked_fill(~self.mask.bool(), -t.inf).softmax(1)
                same(aux["q"], gate)
                rua = t.stack([kl_divergence(Categorical(logits=g[i, sel]),
                                              Categorical(probs=gate[i, sel]))
                               for i, sel in enumerate(eligible) if sel.any()]).mean()
                self.assertGreater(rua.item(), 0)
                same(aux["rua"], rua if mode != "no_rua" else t.zeros_like(rua))
                same(loss, aux["cls"] + aux["kl"] + aux["err_o"] + aux["err_a"] + aux["rua"])

    def test_gradient_barriers(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                net = self.model(mode)
                _, loss, aux = self.run_one(net)
                self.assertFalse(aux["entropy"].requires_grad or aux["js"].requires_grad)
                def grads(obj, *xs):
                    return t.autograd.grad(obj, xs, allow_unused=True, retain_graph=True)
                self.assertTrue(all(v is None for v in grads(loss, *self.ref)))
                self.assertIsNone(grads(aux["risk"], net.cls.weight)[0])
                self.assertIsNone(grads(aux["q"].square().sum(), net.cls.weight)[0])
                for key in ("cls", "rua"):
                    if key == "rua" and mode == "no_rua":
                        self.assertFalse(aux["rua"].requires_grad)
                        continue
                    dw, db, de, dq = grads(aux[key], net.read.weight, net.read.bias,
                                          net.entropy_weight, net.posterior[0].weight)
                    self.assertIsNone(dw)
                    self.assertIsNone(db)
                    self.assertIsNone(de)
                    self.assertGreater(dq.norm().item(), 0)
                if mode == "no_damage":
                    self.assertFalse(aux["err_o"].requires_grad)
                    wr, eta = grads(loss, net.read.weight, net.entropy_weight)
                    same(wr[1], t.zeros_like(wr[1]))
                    self.assertIsNone(eta)
                else:
                    wr, eta = grads(aux["err_o"], net.read.weight, net.entropy_weight)
                    same(wr[0], t.zeros_like(wr[0]))
                    self.assertGreater(wr[1].norm().item(), 0)
                    self.assertGreater(abs(eta.item()), 0)

    def test_stable_aurc(self):
        # More than 16 tied entries so an unstable sort can change the area.
        p = t.tensor([[.7, .3]] * 20 + [[.9, .1], [.4, .6]], dtype=t.float32)
        y = t.tensor([1] * 10 + [0] * 11 + [1])
        with patch.object(experiment, "DEV", "cpu"):
            for order in (list(range(22)), list(reversed(range(22)))):
                ordered = sorted(order, key=lambda i: -p[i].max().item())
                risks, mistakes = [], 0
                for i, n in enumerate(ordered, 1):
                    mistakes += int(p[n].argmax() != y[n])
                    risks.append(mistakes / i)
                self.assertAlmostEqual(experiment.scores(p[order], y[order])["aurc"],
                                       sum(risks) / len(risks), places=13)


if __name__ == "__main__":
    t.set_num_threads(1)
    unittest.main(verbosity=2)
