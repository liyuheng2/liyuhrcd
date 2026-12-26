"""TC-RUA-RIB-S formula checks on synthetic CPU inputs. No training or data files."""
import math
import unittest
from unittest.mock import patch

import torch
from torch.distributions import Categorical, Normal, kl_divergence

from model import Model


def same(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-9)


class DualContributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.manual_seed(123)
        self.dims = [3, 5, 4]
        self.net = Model(self.dims, 3).double()
        with torch.no_grad():
            self.net.emb.normal_(0, 0.2)
        self.m = torch.tensor([[1, 1, 1], [1, 0, 1], [0, 1, 0], [1, 1, 0]],
                              dtype=torch.double)
        self.y = torch.tensor([2, 0, 1, 0])
        self.ref = [torch.randn(4, d, dtype=torch.double) for d in self.dims]
        self.x = [v + 0.9 * torch.randn_like(v) for v in self.ref]

    @torch.no_grad()
    def reference(self):
        """Recompute each intervention explicitly, classifying weighted features."""
        net, m = self.net, self.m

        def encode(x):
            hidden = torch.stack([a(v) for a, v in zip(net.adapters, x)], 1)
            z = net.enc(hidden + net.emb)
            return z, net.cls(z).softmax(-1)

        z, p = encode(self.x)
        h = Categorical(p).entropy() / math.log(p.size(-1))
        b, g, js = [torch.zeros_like(m) for _ in range(3)]
        for i, mask in enumerate(m.bool()):
            valid = mask.nonzero().flatten().tolist()
            if len(valid) < 2:
                continue

            def truth(x, selected):
                features, probs = encode(x)
                joint = net.cls(features[i, selected].mean(0)).softmax(0)
                pred = (joint + probs[i, selected].mean(0)) / 2
                return pred[self.y[i]].clamp_min(1e-8).log()

            now = truth(self.x, valid)
            for j in valid:
                subset = [k for k in valid if k != j]
                minus = truth(self.x, subset)
                restored = self.x.copy()
                restored[j] = self.ref[j]
                b[i, j] = (truth(restored, valid) - minus).tanh()
                g[i, j] = (now - minus).tanh()
                other = p[i, subset].mean(0)
                mix = Categorical((p[i, j] + other) / 2)
                js[i, j] = sum(kl_divergence(Categorical(v), mix)
                               for v in (p[i, j], other)) / (2 * math.log(2))
        raw = torch.stack([a[0](x) for a, x in zip(net.adapters, self.x)], 1)
        v = torch.cat((raw, z, h[..., None], js[..., None]), -1)
        self.assertEqual(v.shape[-1], 130)
        mu, lv = net.posterior(v).chunk(2, -1)
        self.assertEqual(mu.shape[-1], 16)
        return b, g, h, js, z, p, Normal(mu, (lv / 2).exp())

    def test_interventions_posterior_fusion_and_fixed_losses(self):
        m, y = self.m, self.y
        b, g, h, js, z, p, dist = self.reference()
        eps = torch.randn_like(dist.mean)
        eps[0, 0], eps[0, 1] = 3., -3.  # force both clipping boundaries
        with patch("torch.randn_like", return_value=eps):
            out, loss, a = self.net(self.x, m, y, self.ref)
        for key, value in dict(B=b, G=g, H=h * m, J=js).items():
            same(a[key], value)
            self.assertFalse(a[key].requires_grad)
        score = (dist.mean + dist.stddev * eps).mean(-1).clamp(-1, 1)
        q = torch.zeros_like(m)
        rua, uni = [], []
        for i, valid in enumerate(m.bool()):
            q[i, valid] = score[i, valid].softmax(0)
            uni.append(-p[i, valid, y[i]].log().mean())
            if valid.sum() > 1:
                rua.append(kl_divergence(Categorical(logits=g[i, valid]),
                                         Categorical(q[i, valid])))
        w = (m / m.sum(1, True) + q) / 2
        same(a["q"], q)
        same(a["w"], w)
        prob = torch.einsum("bm,bmk->bk", w, p)
        joint = self.net.cls(torch.einsum("bm,bmd->bd", w, z)).softmax(-1)
        same(out, (prob + joint) / 2)
        same(a["confidence"], out.max(1).values)
        cls = -out[torch.arange(len(y)), y].log().mean() + torch.stack(uni).mean()
        ib = kl_divergence(dist, Normal(b[..., None], 1.))[m.bool()].mean()
        align = torch.stack(rua).mean()
        same(a["cls"], cls)
        same(a["ib"], ib)
        same(a["rua"], align)
        same(loss, cls + ib + align)

    def test_stage_boundaries_and_gradient_paths(self):
        net = self.net
        for v in self.ref:
            v.requires_grad_()
        for stage in (1, 2, 3):
            net.zero_grad(set_to_none=True)
            net.set_stage(stage)
            _, loss, a = net(self.x, self.m, self.y, self.ref, stage)
            if stage == 1:
                same(a["w"], self.m / self.m.sum(1, True))
                same(loss, a["cls"])
            elif stage == 2:
                same(loss, a["ib"])
            else:
                for key in ("cls", "ib", "rua"):
                    params = (net.adapters[0][0].weight, net.enc[0].weight,
                              net.posterior[0].weight, net.cls.weight)
                    grads = torch.autograd.grad(a[key], params, allow_unused=True,
                                                retain_graph=True)
                    self.assertTrue(all(v is not None and v.abs().sum() > 0
                                        for v in grads[:3]), key)
                    self.assertEqual(grads[3] is not None, key == "cls", key)
            loss.backward()
            self.assertTrue(all(v.grad is None for v in self.ref))
            for name, param in net.named_parameters():
                inactive = 1 if name.startswith("posterior.") else 2
                self.assertEqual(param.grad is not None, stage != inactive, name)

    def test_single_observation_and_missing_modalities(self):
        m = torch.eye(3, dtype=torch.double)[self.y]
        out, loss, a = self.net(self.x, m, self.y, self.ref)
        same(out, self.net.encode(self.x)[-1][m.bool()])
        for key in ("B", "G", "J"):
            same(a[key], torch.zeros_like(m))
        same(a["w"], m)
        same(a["q"], m)
        same(a["rua"], loss.new_zeros(()))
        same(loss, a["cls"] + a["ib"])
        self.net.eval()
        changed = [v.masked_fill(self.m[:, j, None] == 0, 123.)
                   for j, v in enumerate(self.x)]
        same(self.net(self.x, self.m)[0], self.net(changed, self.m)[0])

    def test_inference_without_labels_reference_or_sampling(self):
        dist = self.reference()[-1]
        score = dist.mean.mean(-1).clamp(-1, 1)
        q = score.masked_fill(self.m == 0, -torch.inf).softmax(1)
        self.net.eval()
        with patch("torch.randn_like", side_effect=AssertionError("sampled in eval")):
            out, loss, a = self.net(self.x, self.m)
            self.assertIsNone(loss)
            same(a["q"], q)
            same(out.sum(1), torch.ones_like(out[:, 0]))
            self.assertFalse({"B", "G", "ib", "rua"}.intersection(a))
            folded = self.net.for_inference()
            out2, _, a2 = folded(self.x, self.m)
            same(out2, out)
            same(a2["q"], q)
            self.assertEqual(folded.posterior[-1].out_features, 1)
            self.assertEqual(self.net.posterior[-1].out_features, 32)

    def variant(self, mode):
        net = Model(self.dims, 3, mode=mode).double()
        net.load_state_dict(self.net.state_dict())
        return net

    def test_ablate_prior_target_and_loss_terms(self):
        m = self.m
        b, g, _, _, _, _, dist = self.reference()
        eps = torch.randn_like(dist.mean)
        for mode in ("g_prior", "zero_prior", "b_target", "no_ib", "no_rua"):
            net = self.variant(mode)
            with self.subTest(mode=mode), patch("torch.randn_like", return_value=eps):
                _, loss, a = net(self.x, m, self.y, self.ref)
                same(a["B"], b)
                same(a["G"], g)
                prior = {"g_prior": g, "zero_prior": torch.zeros_like(b)}.get(mode, b)
                target = b if mode == "b_target" else g
                ib = kl_divergence(dist, Normal(prior[..., None], 1.))[m.bool()].mean()
                rua = torch.stack([
                    kl_divergence(Categorical(logits=target[i, valid]),
                                  Categorical(a["q"][i, valid]))
                    for i, valid in enumerate(m.bool()) if valid.sum() > 1
                ]).mean()
                same(a["ib"], ib)
                same(a["rua"], rua)
                same(loss, a["cls"] + (0 if mode == "no_ib" else ib)
                     + (0 if mode == "no_rua" else rua))
        self.assertIsNone(self.variant("no_ib")(self.x, m, self.y, self.ref, 2)[1])

    def test_ablate_statistics_fusion_and_weighting(self):
        m = self.m
        _, _, h, js, z, p, _ = self.reference()
        raw = self.net.encode(self.x)[0]
        eq = m / m.sum(1, True)
        for mode in ("no_h", "no_j", "no_res", "prob_only", "logits_only", "uniform"):
            with self.subTest(mode=mode):
                net = self.variant(mode).eval()
                pred, _, a = net(self.x, m)
                if mode == "uniform":
                    w = eq
                    _, loss, aux = net.train()(self.x, m, self.y, self.ref)
                    same(loss, aux["cls"])
                else:
                    h_in = torch.zeros_like(h) if mode == "no_h" else h
                    j_in = torch.zeros_like(js) if mode == "no_j" else js
                    v = torch.cat((raw, z, h_in[..., None], j_in[..., None]), -1)
                    score = self.net.posterior(v)[..., :16].mean(-1).clamp(-1, 1)
                    q = score.masked_fill(m == 0, -torch.inf).softmax(1)
                    same(a["q"], q)
                    w = q if mode == "no_res" else (q + eq) / 2
                same(a["w"], w)
                prob = torch.einsum("bm,bmk->bk", w, p)
                joint = net.cls(torch.einsum("bm,bmd->bd", w, z)).softmax(-1)
                expected = {"prob_only": prob, "logits_only": joint}.get(mode, (prob + joint) / 2)
                same(pred, expected)

    def test_invalid_masks(self):
        for value in (0., 0.5):
            mask = self.m.clone()
            mask[1] = value
            with self.assertRaises(ValueError):
                self.net.eval()(self.x, mask)


if __name__ == "__main__":
    unittest.main()
