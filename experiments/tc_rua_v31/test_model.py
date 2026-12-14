"""Formula and gradient checks for TC-RUA-RIB v3.1, using only synthetic inputs."""

import math
import unittest

import torch as t
from torch.distributions import Normal, kl_divergence

from ib_audit import bounds
from model import D, LEVELS, MODES, Model, evidence_weight, norm, utility


class TestBottleneck(unittest.TestCase):
    def setUp(self):
        t.manual_seed(2026)
        self.dims = [6, 8, 11]
        self.x = [t.randn(7, d) for d in self.dims]
        self.m = t.tensor(
            [
                [1, 1, 1],
                [1, 0, 1],
                [1, 1, 0],
                [1, 0, 0],
                [0, 1, 1],
                [1, 1, 1],
                [1, 1, 1.0],
            ]
        )
        self.y = t.arange(7) % 4
        self.noise = t.tensor(LEVELS)[t.arange(21).view(7, 3) % 4] * self.m
        self.xx = [
            v + self.noise[:, j, None] * t.randn_like(v) for j, v in enumerate(self.x)
        ]
        self.net = Model(self.dims, 4)
        self.net.fit_stats(self.x, self.m)

    def train_pass(self, net=None, stage=3):
        net = self.net if net is None else net
        return net(self.xx, self.m, self.y, self.x, self.noise, stage=stage)

    @staticmethod
    def activate(net):
        # Emulate nonzero updates to the zero-initialized final projections.
        for layer in (net.local, net.gate, net.ib.net[-1]):
            t.nn.init.normal_(layer.weight, std=0.03)

    def gradient(self, loss, param, *, live=True):
        g = t.autograd.grad(loss, param, retain_graph=True, allow_unused=True)[0]
        if g is not None:
            self.assertTrue(t.isfinite(g).all())
        self.assertEqual(g is not None and g.abs().sum().item() > 0, live)

    def test_evidence_normalization_and_shift(self):
        # Valid entries are non-contiguous. Include a singleton, an empty
        # column, and one where all observed evidence is zero.
        mask = t.tensor(
            [[1., 0, 0, 1, 1], [0., 1, 0, 1, 0], [1., 0, 0, 0, 1], [1., 0, 0, 1, 0]]
        )
        delta = t.tensor(
            [[.1, 99, 99, 0, .3], [99, .2, 99, 0, 99],
             [.9, 99, 99, 99, .8], [.3, 99, 99, 0, 99]],
            requires_grad=True,
        )
        plain = evidence_weight(delta, mask, "rib")
        shuffled = evidence_weight(delta, mask, "shuffle")
        t.testing.assert_close(evidence_weight(delta, mask, "fixed"), mask)
        for weights in (plain, shuffled):
            self.assertFalse(weights.requires_grad)
            self.assertTrue(t.isfinite(weights).all())
            self.assertTrue((weights[mask == 0] == 0).all())
            t.testing.assert_close(weights.sum(0), mask.sum(0))
        for j in range(mask.size(1)):
            ids = t.where(mask[:, j] > 0)[0]
            if len(ids):
                x = delta.detach()[ids, j]
                raw = 1 / (1 + x / x.mean().clamp_min(1e-8))
                expected = raw / raw.mean()
                t.testing.assert_close(plain[ids, j], expected)
                t.testing.assert_close(shuffled[ids, j], expected.roll(1))
        self.assertFalse(t.allclose(plain, shuffled))

    def test_evidence_inputs_and_rate(self):
        _, _, a = self.train_pass()
        h0, d0 = self.net.encode(self.x)[-2:]
        i, j = self.net.pairs
        pm = self.m[:, i] * self.m[:, j]
        delta_c = (1 - h0[:, i]) * (1 - h0[:, j]) * (a["d"] - d0).relu()
        terms = []
        for k, delta, mask in [
            ("o", self.noise, self.m),
            ("a", (a["h"] - h0).abs(), self.m),
            ("c", delta_c, pm),
        ]:
            omega = evidence_weight(delta, mask, "rib")
            t.testing.assert_close(a["omega_" + k], omega)
            mu, sd = a["mu_" + k], a["sd_" + k]
            kl = kl_divergence(
                Normal(mu, sd), Normal(t.zeros_like(mu), t.ones_like(mu))
            ).mean(-1)
            t.testing.assert_close(a["kl_" + k], kl)
            terms.append((omega * kl).sum() / mask.sum())
        t.testing.assert_close(a["rate"], sum(terms) / 3)

    def test_mask_and_inference(self):
        missing = [
            t.where(self.m[:, j, None].bool(), v, t.nan) for j, v in enumerate(self.x)
        ]
        for mode in MODES:
            with self.subTest(mode=mode):
                net = Model(self.dims, 4, mode).eval()
                net.fit_stats(missing, self.m)
                self.activate(net)
                p, loss, a = net(self.x, self.m)
                self.assertIsNone(loss)
                changed, _, b = net(missing, self.m, self.y.flip(0), self.xx, self.noise)
                t.testing.assert_close(p, changed)
                for key in ("gate", "qu", "w", "bonus"):
                    t.testing.assert_close(a[key], b[key])
                for key in ("qu", "w"):
                    self.assertTrue((a[key][self.m == 0] == 0).all())
                    t.testing.assert_close(a[key].sum(1), t.ones(7))
                t.testing.assert_close(p.sum(1), t.ones(7))
                t.testing.assert_close(p[3], net.encode(self.x)[2][3, 0])
                with self.assertRaises(ValueError):
                    net(self.x, self.m * 0)

    def test_directional_message_and_two_view_symmetry(self):
        net = Model([2, 2], 2).eval()
        m = t.tensor([[1., 1], [1., 1], [1., 1], [1., 0]])
        ua = t.zeros(4, 2, D)
        ua[:, 0, 2] = t.tensor([.75, -.75, 0., .75])
        uc = t.zeros(4, 1, D)
        uc[..., 1] = math.sqrt(D)
        uc[..., 2] = .5
        aux = dict(z_o=t.zeros_like(ua), z_a=ua, z_c=uc, h=t.zeros_like(m))
        # Select only the third coordinate of the directional message.
        with t.no_grad():
            net.local.weight[0, 2 * D + 2] = 1
        a = net.decide(aux, m, "z_")
        # A risks equal 1/2, normal=0, normalized disagreement=1, so rc=1/4.
        expected = ua[:, 0, 2].tanh() * .5 * 1.25 * m[:, 1]
        t.testing.assert_close(a["bonus"][:, 0, 2], expected)
        t.testing.assert_close(a["bonus"][:, 1, 2], -expected)
        self.assertGreater(a["qu"][0, 0].item(), .5)
        t.testing.assert_close(a["qu"][1], a["qu"][0].flip(0))
        t.testing.assert_close(a["qu"][2:], norm(m)[2:])
        net.mode = "no_pair"
        b = net.decide(aux, m, "z_")
        self.assertEqual(b["bonus"].abs().sum().item(), 0.)
        t.testing.assert_close(b["qu"], norm(m))

    def test_residual_gate(self):
        net = self.net.eval()
        p0, _, a0 = net(self.xx, self.m)
        base = norm(self.m)
        multiple = (self.m.sum(1, True) > 1).float()
        t.testing.assert_close(a0["gate"], multiple / 2)
        t.testing.assert_close(a0["qu"], base)
        t.testing.assert_close(p0, a0["uniform"])
        self.activate(net)
        _, _, a = net(self.xx, self.m)
        self.assertFalse(t.allclose(a["qu"], base))
        self.assertFalse(t.allclose(a["gate"], multiple / 2))
        t.testing.assert_close(a["w"], base + a["gate"] * (a["qu"] - base))
        self.assertTrue(((a["gate"] >= 0) & (a["gate"] <= 1)).all())
        self.gradient(a["gate"].sum(), a["qu"], live=False)
        self.gradient(a["gate"].sum(), a["mu_o"], live=False)
        net.mode = "fixed_half"
        _, _, b = net(self.xx, self.m)
        t.testing.assert_close(b["gate"], multiple / 2)
        t.testing.assert_close(b["w"], (base + a["qu"]) / 2)

    def test_loss_and_gradient_paths(self):
        net = self.net
        self.activate(net)
        _, loss, a = self.train_pass()
        t.testing.assert_close(loss, a["fit"] + a["rate"] + a["cls"] + a["rua"])
        for k in "oac":
            for key in ("fit", "rate", "cls", "rua"):
                self.gradient(a[key], a["mu_" + k])
            self.gradient(a["fit"], a["sd_" + k])
        self.gradient(a["mu_a"].sum(), a["mu_o"], live=False)
        for key in ("mu_o", "mu_a"):
            self.gradient(a["mu_c"].sum(), a[key], live=False)
        self.gradient(a["risk"], net.cls.weight, live=False)
        self.gradient(a["risk"], net.enc[0].weight)
        self.gradient(a["risk"], net.adapters[0][0].weight)
        self.gradient(a["rua"], net.cls.weight, live=False)
        self.gradient(a["rua"], net.gate.weight, live=False)
        self.gradient(a["rua"], net.local.weight)
        self.gradient(a["cls"], net.gate.weight)
        for key in ("ro", "ra", "rc"):
            self.gradient(a["qu"].square().sum(), a[key], live=False)
        t.testing.assert_close(a["bonus"].sum(1), t.zeros(7, D), atol=1e-6, rtol=0)
        loss.backward()
        self.assertTrue(
            all(t.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None)
        )

    def test_stage_and_ablation_losses(self):
        _, warm, info = self.train_pass(stage=1)
        self.assertEqual(info, {})
        self.gradient(warm, self.net.ib.net[-1].weight, live=False)
        self.gradient(warm, self.net.cls.weight)
        _, loss, a = self.train_pass(stage=2)
        t.testing.assert_close(loss, a["risk"])
        self.gradient(loss, self.net.local.weight, live=False)
        self.gradient(loss, self.net.gate.weight, live=False)
        n = Model(self.dims, 4, "no_rua")
        _, loss, a = self.train_pass(n)
        t.testing.assert_close(loss, a["risk"] + a["cls"])

    def test_no_bypass(self):
        net = self.net.eval()
        self.activate(net)
        _, _, a = net(self.x, self.m)

        def freeze(task, mu, mask):
            return a["z_" + task]

        _, _, b = net([v * 10 + 2 for v in self.x], self.m, intervention=freeze)
        for key in ("ro", "ra", "normal", "rc", "dis", "qu", "gate", "bonus", "w"):
            t.testing.assert_close(a[key], b[key])
        self.assertFalse(t.allclose(a["energy"], b["energy"]))
        net.train()
        with self.assertRaises(ValueError):
            net(self.xx, self.m, self.y, self.x, self.noise, intervention=freeze)

    def test_single_valid(self):
        m = t.zeros_like(self.m)
        m[:, 1] = 1
        p, loss, a = self.net(self.x, m, self.y, self.x, m * .5)
        t.testing.assert_close(p, self.net.encode(self.x)[2][:, 1])
        t.testing.assert_close(a["w"], m)
        t.testing.assert_close(a["qu"], m)
        t.testing.assert_close(a["rate"], sum(a["kl_" + k][:, 1].mean() for k in "oa") / 2)
        for field in ("omega_c", "gate", "bonus", "rua"):
            self.assertEqual(a[field].abs().sum().item(), 0.)
        self.assertTrue(t.isfinite(loss))
        loss.backward()
        self.assertTrue(
            all(t.isfinite(v.grad).all() for v in self.net.parameters() if v.grad is not None)
        )

    def test_utility_against_explicit_leave_one_out(self):
        _, l, p, *_ = self.net.encode(self.x)
        u = utility(p, l, self.m, self.y)
        self.assertFalse(u.requires_grad)
        self.assertTrue((u[self.m == 0] == 0).all())
        for b, y in enumerate(self.y):
            ids = t.where(self.m[b] > 0)[0]
            if len(ids) == 1:
                self.assertEqual(u[b, ids].item(), 1.)
                continue

            def truth(subset):
                return (p[b, subset].mean(0) + l[b, subset].mean(0).softmax(0))[y] / 2

            gains = [truth(ids).log() - truth(ids[ids != j]).log() for j in ids]
            t.testing.assert_close(t.stack(gains).tanh().softmax(0), u[b, ids])

    def test_signal_and_bound(self):
        for i, stat in enumerate(self.net.stats):
            values = self.x[i][self.m[:, i].bool()]
            t.testing.assert_close(stat.proj.norm(), t.tensor(1.))
            t.testing.assert_close(stat.base, (values @ stat.proj).square().sum(1).mean())
        mu = t.zeros(11, D)
        self.assertAlmostEqual(bounds(mu, t.ones_like(mu))[0], 0.)
        mu[:, 0] = t.arange(11.)
        self.assertGreater(bounds(mu, t.ones_like(mu))[0], 0.)

    def test_mean_and_sample_paths(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                net = Model(self.dims, 4, mode)
                _, _, a = self.train_pass(net)
                expected = a["fit"] if mode in ("no_kl", "det") else a["fit"] + a["rate"]
                t.testing.assert_close(a["risk"], expected)
                net.eval()
                _, _, ev = net(self.xx, self.m)
                for k in "oac":
                    t.testing.assert_close(a["z_" + k], a["mu_" + k])
                    self.assertEqual(t.equal(a["draw_" + k], a["mu_" + k]), mode == "det")
                    t.testing.assert_close(ev["draw_" + k], ev["mu_" + k])


if __name__ == "__main__":
    unittest.main()
