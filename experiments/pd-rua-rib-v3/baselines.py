"""Matched feature-level baselines, with source-aware unimodal supervision."""
import torch
from torch import nn
from torch.nn import functional as F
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



from model import edl


class Baseline(nn.Module):
    def __init__(self, dims, k, mode):
        super().__init__()
        self.mode = mode
        self.adapters = nn.ModuleList(nn.Linear(d, 64) for d in dims)
        self.encoder = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 64), nn.GELU())
        self.cls = nn.Linear(64, k)
        self.conf = nn.Linear(64, 1)
        if mode == 'early':
            self.concat = nn.Sequential(nn.Linear(sum(dims),64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,k))

    def forward(self, x, mask, y=None, src=None):
        if self.mode == 'early':
            logits = self.concat(torch.cat([v * mask[:,i,None] for i,v in enumerate(x)], -1))
            return logits.softmax(-1), None if y is None else F.cross_entropy(logits,y)
        h = self.encoder(torch.stack([F.gelu(layer(v)) for layer,v in zip(self.adapters,x)],1))
        logits = self.cls(h)
        p = logits.softmax(-1)
        w = normalize(mask)
        if self.mode in ('tmc', 'filtered_tmc'):
            evidence = F.softplus(logits) * mask.unsqueeze(-1)
            k = p.size(-1)
            if self.mode == "filtered_tmc" and not self.training:
                uncertainty = k / (evidence.sum(-1) + k)
                factor = torch.where(uncertainty > self.cutoff, .05, 1.)
                evidence = evidence * factor.unsqueeze(-1)
            alpha = 1 + k * ((1+evidence/k).prod(1)-1)
            pred = alpha / alpha.sum(-1,True)
            loss = None if y is None else (edl(alpha,F.one_hot(y,k)).mean()
                    + (w*edl(1+evidence,F.one_hot(src,k))).sum(1).mean())
            return pred, loss
        confidence = self.conf(h).squeeze(-1).sigmoid()
        cost = -confidence.clamp_min(1e-8).log() * mask
        holo = 1-cost/cost.sum(1,True).clamp_min(1e-8)
        du = (p - 1/p.size(-1)).abs().mean(-1)
        others = other_mean(du.unsqueeze(-1),mask).squeeze(-1)
        rc = (du/others.clamp_min(1e-8)).clamp_max(1)
        belief = ((confidence+holo)*rc).masked_fill(mask==0,-torch.inf)
        weights = belief.softmax(1).detach()
        pred = (weights.unsqueeze(-1)*logits).sum(1).softmax(-1)
        loss = None
        if y is not None:
            pt = true_prob(p,src)
            loss = F.nll_loss(pred.clamp_min(1e-8).log(),y) + (
                w * (-pt.clamp_min(1e-8).log()+(pt.detach()-confidence).square())).sum(1).mean()
        return pred, loss



