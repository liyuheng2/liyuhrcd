"""CPU checks for the single-output TC-RUA-RIB model, independent of real data."""
import io
import math
import unittest
from unittest.mock import patch

import torch
from torch.distributions import Categorical, Normal, kl_divergence

from model import Model, disagreement, fit, load_no_delta, predict, targets


def same(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-9)


class SingleHeadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def setUp(self):
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(123)
        self.dims = [3, 5, 4]
        self.net = Model(self.dims, 3).double()
        self.m = torch.tensor([[1, 1, 1], [1, 0, 1], [0, 1, 0], [1, 1, 0]],
                              dtype=torch.double)
        self.y = torch.tensor([2, 0, 1, 0])
        self.ref = [torch.randn(4, d, dtype=torch.double) for d in self.dims]
        self.x = [v + torch.randn_like(v) * 0.9 for v in self.ref]

    def nonzero_head(self):
        with torch.no_grad():
            self.net.read.weight.normal_(0, 0.04)
            self.net.read.bias.fill_(0.02)
            self.net.entropy_weight.fill_(0.12)

    def test_counterfactuals_against_direct_replacement(self):
        _, _, logits, p = self.net.encode(self.x)
        _, _, logits0, p0 = self.net.encode(self.ref)
        b, g, damage = targets(p, logits, p0, logits0, self.m, self.y)
        js = disagreement(p, self.m)
        self.assertFalse(any(v.requires_grad for v in (b, g, damage, js)))
        expected = [torch.zeros_like(b) for _ in range(3)]
        for i, mask in enumerate(self.m.bool()):
            valid = mask.nonzero().flatten().tolist()
            if len(valid) < 2:
                continue

            def truth(x, subset):
                _, _, scores, probs = self.net.encode(x)
                pred = (probs[i, subset].mean(0) +
                        scores[i, subset].mean(0).softmax(0)) / 2
                return pred[self.y[i]].clamp_min(1e-8).log()

            current = truth(self.x, valid)
            for j in valid:
                subset = [k for k in valid if k != j]
                replaced = self.x.copy()
                replaced[j] = self.ref[j]
                leave = truth(self.x, subset)
                expected[0][i, j] = (truth(replaced, valid) - leave).tanh()
                expected[1][i, j] = (current - leave).tanh()
                other = p[i, subset].mean(0)
                mix = Categorical((p[i, j] + other) / 2)
                expected[2][i, j] = sum(
                    kl_divergence(Categorical(v), mix) for v in (p[i, j], other)
                ) / (2 * math.log(2))
        for actual, wanted in zip((b, g, js), expected):
            same(actual, wanted)
        same(damage, b - g)

    def test_projected_readout_fusion_and_losses(self):
        net, m, y = self.net, self.m, self.y
        self.assertEqual(net.read.weight.shape, (1, 16))
        for p in (*net.read.parameters(), net.entropy_weight):
            self.assertEqual(p.count_nonzero(), 0)
        self.nonzero_head()
        raw, z, logits, p = net.encode(self.x)
        _, _, logits0, p0 = net.encode(self.ref)
        b, g, damage = targets(p, logits, p0, logits0, m, y)
        h = Categorical(p).entropy() / math.log(3)
        v = torch.cat([raw, z, h.unsqueeze(-1), disagreement(p, m).unsqueeze(-1)], -1)
        mu, lv = net.posterior(v).chunk(2, -1)
        eps = torch.randn_like(mu)
        seen = []
        hook = net.read.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
        self.addCleanup(hook.remove)
        with patch("torch.randn_like", return_value=eps):
            out, loss, a = net(self.x, m, y, self.ref)
        self.assertFalse({"C", "delta", "err_a"}.intersection(a))
        u = mu + (lv / 2).exp() * eps
        center = u.mean(-1)
        residual = u - center.unsqueeze(-1)
        same(seen[0], residual)
        same(seen[0].sum(-1), torch.zeros_like(m))
        same(a["H"], h * m)
        valid = m.bool()
        multi = m.sum(1) > 1
        eligible = valid & multi[:, None]
        obs = ((residual @ net.read.weight[0]) + net.read.bias[0]
               + net.entropy_weight * h).clamp(-2, 2)
        score = (center.clamp(-1, 1) - obs).clamp(-1, 1)
        same(a["O"], obs * eligible)
        same(a["score"], score * eligible)
        q = torch.zeros_like(m)
        rua, uni = [], []
        for i, mask in enumerate(valid):
            q[i, mask] = score[i, mask].softmax(0)
            uni.append(-p[i, mask, y[i]].log().mean())
            if multi[i]:
                rua.append(kl_divergence(Categorical(logits=g[i, mask]),
                                         Categorical(q[i, mask])))
        w = (q + m / m.sum(1, True)) / 2
        same(a["q"], q)
        same(a["w"], w)
        same(out, (torch.einsum("bm,bmk->bk", w, p) +
                   torch.einsum("bm,bmk->bk", w, logits).softmax(1)) / 2)
        same(a["confidence"], out.max(1).values)
        cls = -out[torch.arange(len(y)), y].log().mean() + torch.stack(uni).mean()
        prior = Normal(b[..., None], 1.)
        kl = kl_divergence(Normal(mu, (lv / 2).exp()), prior)[valid].mean()
        err = (obs - damage)[eligible].square().mean()
        align = torch.stack(rua).mean()
        for key, expected in dict(cls=cls, kl=kl, damage=err, ib=kl + err, rua=align).items():
            same(a[key], expected)
        same(loss, cls + kl + err + align)

    def test_stage_boundaries_and_stopped_gradients(self):
        net = self.net
        self.nonzero_head()
        for ref in self.ref:
            ref.requires_grad_()
        for stage in (1, 2, 3):
            net.zero_grad(set_to_none=True)
            net.set_stage(stage)
            _, loss, a = net(self.x, self.m, self.y, self.ref, stage)
            if stage == 1:
                same(loss, a["cls"])
                same(a["w"], self.m / self.m.sum(1, True))
            if stage == 2:
                same(loss, a["ib"])
            if stage == 3:
                self.assertFalse(a["H"].requires_grad or a["J"].requires_grad)
                head = (*net.read.parameters(), net.entropy_weight)
                for key in ("cls", "rua"):
                    grads = torch.autograd.grad(a[key], head, retain_graph=True,
                                                allow_unused=True)
                    self.assertTrue(all(v is None for v in grads))
                grads = torch.autograd.grad(a["damage"], head, retain_graph=True)
                self.assertTrue(all(v.abs().sum() > 0 for v in grads))
            loss.backward()
            self.assertTrue(all(v.grad is None for v in self.ref))
            for name, par in net.named_parameters():
                backbone = name.startswith(("adapters.", "enc.", "cls.", "emb"))
                self.assertEqual(par.grad is not None, stage != (2 if backbone else 1), name)

    def test_missing_modalities(self):
        net = self.net
        mask = torch.eye(3, dtype=torch.double)[self.y]
        out, _, a = net(self.x, mask, self.y, self.ref)
        same(out, net.encode(self.x)[-1][mask.bool()])
        same(a["w"], mask)
        same(a["ib"], a["kl"])
        for key in ("J", "damage", "rua", "O"):
            self.assertEqual(a[key].count_nonzero(), 0)
        net.eval()
        x = [v + 10 * (1 - self.m[:, i, None]) for i, v in enumerate(self.x)]
        same(net(x, self.m)[0], net(self.x, self.m)[0])
        for invalid in (0, 0.5, -1):
            m = self.m.clone()
            m[0] = invalid
            with self.assertRaises(ValueError):
                net(self.x, m)

    def test_joint_deployment(self):
        self.nonzero_head()
        net = self.net.eval()
        deployed = net.for_inference()
        count = lambda module: sum(v.numel() for v in module.parameters())
        self.assertEqual(count(net) - count(deployed), 1040)
        self.assertEqual(deployed.posterior[-1].out_features, 16)
        self.assertEqual(net.posterior[-1].out_features, 32)
        self.assertFalse(any(v.requires_grad for v in deployed.parameters()))
        same(deployed.read.weight.sum(1), torch.zeros(1, dtype=torch.double))
        out, _, a = net(self.x, self.m)
        for model in (deployed, deployed.for_inference()):
            pred, loss, b = model(self.x, self.m)
            self.assertIsNone(loss)
            same(pred, out)
            for key in a:
                same(a[key], b[key])
        with self.assertRaises(ValueError):
            deployed.set_stage(3)

    def test_legacy_conversion_rejects_nonzero_delta(self):
        self.nonzero_head()
        net = self.net.float().eval()
        stats = [(torch.zeros(d), torch.ones(d)) for d in self.dims]
        x = [v.float() for v in self.x]
        state = net.state_dict()

        def checkpoint(mode="no_delta"):
            f = io.BytesIO()
            torch.save(dict(mode=mode, dims=self.dims, classes=3, beta=1., gamma=1.,
                            state=state, stats=stats), f)
            f.seek(0)
            return f

        expected = net(x, self.m)[0]
        for legacy in (False, True):
            if legacy:
                for k in ("read.weight", "read.bias"):
                    state[k] = torch.cat([torch.zeros_like(state[k]), state[k]])
            model, saved = load_no_delta(checkpoint())
            torch.testing.assert_close(predict(model, saved, x, self.m)[0], expected)
        with self.assertRaises(ValueError):
            load_no_delta(checkpoint("repair"))
        for k in ("read.weight", "read.bias"):
            state[k][0] = 0.1
            with self.assertRaises(ValueError):
                load_no_delta(checkpoint())
            state[k][0] = 0.

    def test_fit_uses_only_observed_training_values(self):
        x = [v.float() for v in self.x]
        x[1][1] = 10000.
        net, stats = fit(x, self.m, self.y)
        self.assertFalse(net.training)
        for i, (mu, sd) in enumerate(stats):
            valid = x[i][self.m[:, i].bool()]
            torch.testing.assert_close(mu, valid.mean(0))
            torch.testing.assert_close(sd, valid.std(0))
        p, _ = predict(net.for_inference(), stats, x, self.m)
        torch.testing.assert_close(p.sum(1), torch.ones(len(x[0])))


if __name__ == "__main__":
    unittest.main()
