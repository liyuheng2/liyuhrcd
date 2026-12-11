"""Risk-guided variational encoder, symmetric conflict and counterfactual fusion."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def head(inputs, outputs=1):
    return nn.Sequential(nn.Linear(inputs, 64), nn.GELU(), nn.Linear(64, outputs))


def normalize(weights):
    return weights / weights.sum(1, keepdim=True).clamp_min(1e-8)


def true_prob(prob, labels):
    return prob.gather(-1, labels.unsqueeze(-1)).squeeze(-1)


def masked_mean(value, mask):
    return (value * mask).sum() / mask.sum().clamp_min(1)


def other_mean(value, mask):
    weighted = value * mask.unsqueeze(-1)
    return (weighted.sum(1, keepdim=True) - weighted) / (
        mask.sum(1, keepdim=True) - mask).clamp_min(1).unsqueeze(-1)


class RGIB(nn.Module):
    def __init__(self, dims, classes, mode):
        super().__init__()
        self.mode = mode
        self.adapters = nn.ModuleList(nn.Linear(d, 64) for d in dims)
        self.semantic = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 64), nn.GELU())
        self.obs = nn.Linear(64, 16)
        self.o_head = head(80)
        self.a_head = head(81)
        self.posterior = head(66, 32)
        self.cls = nn.Linear(16, classes)
        self.c_head = head(21)
        self.u_head = head(36 + classes * 2)
        self.register_buffer("pairs", torch.triu_indices(len(dims), len(dims), 1))

    def stop(self, value):
        return value if self.mode == "no_stop" else value.detach()

    def encode(self, x, fixed=False):
        b = torch.stack([F.gelu(layer(v)) for layer, v in zip(self.adapters, x)], 1)
        h = self.semantic(b)
        features = torch.cat([self.stop(h), self.obs(self.stop(b))], -1)
        o = self.o_head(features).sigmoid()
        a = self.a_head(torch.cat([features, self.stop(o)], -1)).sigmoid()
        risks = torch.cat([o, a], -1)
        condition = self.stop(risks)
        if self.mode == "shuffle" and self.training and not fixed:
            condition = condition.roll(1, 0)
        if fixed or self.mode in ("fixed", "fixed_cond", "no_condition", "prior", "no_ib"):
            condition = torch.zeros_like(condition)
        mu, lv = self.posterior(torch.cat([h, condition], -1)).chunk(2, -1)
        return mu, lv.clamp(-12, 12), risks

    def forward(self, x, mask, stage=3):
        mu, lv, risks = self.encode(x, stage < 3)
        z = mu
        if self.training and self.mode != "no_ib":
            z = mu + torch.randn_like(mu) * (lv / 2).exp()
        logits = self.cls(z)
        p = logits.softmax(-1)
        i, j = self.pairs
        left, right = p[:, i], p[:, j]
        midpoint = ((left + right) / 2).clamp_min(1e-8).log()
        js = (left * (left.clamp_min(1e-8).log() - midpoint)
              + right * (right.clamp_min(1e-8).log() - midpoint)).sum(-1, True) / (2 * math.log(2))
        pair_features = torch.cat([js, (z[:, i]-z[:, j]).abs(),
                                   risks[:, i]+risks[:, j], (risks[:, i]-risks[:, j]).abs()], -1)
        pair = self.c_head(self.stop(pair_features)).squeeze(-1).sigmoid()
        valid_pair = mask[:, i] * mask[:, j]
        edge = pair * valid_pair
        conflict = torch.zeros_like(mask).index_add(1, i, edge).index_add(1, j, edge)
        conflict = conflict / (mask.sum(1, True)-1).clamp_min(1)
        if self.mode == "no_c":
            conflict = torch.zeros_like(conflict)
        count = mask.mean(1, True).expand_as(mask)
        context = torch.cat([risks, conflict.unsqueeze(-1), z, p, other_mean(z, mask),
                             other_mean(p, mask), count.unsqueeze(-1)], -1)
        utility = self.u_head(self.stop(context)).squeeze(-1).sigmoid()
        weights = normalize(mask * self.stop(utility)) if stage == 3 and self.mode not in ("uniform", "no_rua") else normalize(mask)
        pred = ((p * weights.unsqueeze(-1)).sum(1)
                + self.cls((z * weights.unsqueeze(-1)).sum(1)).softmax(-1)) / 2
        return pred, dict(mu=mu, lv=lv, risks=risks, p=p, logits=logits, pair=pair,
                          valid_pair=valid_pair, utility=utility, weights=weights, conflict=conflict)

    def objective(self, x, clean, mask, y, source, teacher, stage):
        pred, s = self(x, mask, stage)
        base = (s['mu'].square() + s['lv'].exp() - s['lv'] - 1).sum(-1) / 2
        semantic = -true_prob(s['p'], source).clamp_min(1e-8).log()
        fusion = F.nll_loss(pred.clamp_min(1e-8).log(), y)
        if stage == 1:
            return fusion + ((semantic + base) * normalize(mask)).sum(1).mean(), {}
        with torch.no_grad():
            current = teacher.encode(x, True)[0]
            reference = teacher.encode(clean, True)[0]
            pc = true_prob(teacher.cls(current).softmax(-1), source)
            pr = true_prob(teacher.cls(reference).softmax(-1), source)
            ot, at = (1 - pc / pr.clamp_min(1e-8)).clamp(0, 1), 1 - pr
            i, j = self.pairs
            ct = (source[:, i] != source[:, j]).float()
            p, logits = s['p'], s['logits']
            if self.mode == "teacher_u":
                logits = teacher.cls(current)
                p = logits.softmax(-1)
            w = normalize(mask).unsqueeze(-1)
            all_p = ((p*w).sum(1) + (logits*w).sum(1).softmax(-1))/2
            minus_p = (other_mean(p, mask) + other_mean(logits, mask).softmax(-1))/2
            all_true = true_prob(all_p, y)[:, None]
            ut = all_true / (all_true + true_prob(minus_p, y[:, None].expand_as(mask))).clamp_min(1e-8)
        o, a = s['risks'].unbind(-1)
        def bce(value, target, valid):
            return masked_mean(F.binary_cross_entropy(value, target, reduction='none'), valid)
        valid_u = mask * (mask.sum(1, True)>1)
        risk_loss = (bce(o, ot, mask) + bce(a, at, mask) +
                     bce(s['pair'], ct, s['valid_pair']) * (self.mode != "no_c")) / 6
        if self.mode != 'no_rua':
            risk_loss += bce(s['utility'], ut, valid_u) / 2
        diag = dict(o=o, ot=ot, a=a, at=at, u=s['utility'], ut=ut, c=s['pair'], ct=ct,
                    pairs=s['valid_pair'], valid_u=valid_u, base=base)
        if stage == 2:
            return risk_loss, diag
        with torch.no_grad():
            ref_mu, ref_lv, _ = self.encode(clean)
        conditional = (ref_lv - s['lv'] + (s['lv']-ref_lv).exp()
                       + (s['mu']-ref_mu).square()*(-ref_lv).exp() - 1).sum(-1)/2
        w = self.stop(o * (1-a))
        if self.mode == "shuffle":
            w = w.roll(1, 0)
        if self.mode == "only_o":
            w = self.stop(o)
        if self.mode == "fixed_cond":
            w = torch.ones_like(w)
        penalty = base + w * conditional
        if self.mode == "fixed":
            penalty = base
        if self.mode == "prior":
            penalty = (1+w) * base
        if self.mode == "no_ib":
            penalty = torch.zeros_like(base)
        return fusion + ((semantic + penalty) * normalize(mask)).sum(1).mean() + risk_loss, diag



