"""Counterfactual repair IB. One shared posterior and two residual coordinates.

repair: restored utility prior and a signed damage target.
current: replace restored by actual utility, fixing the target damage to zero.
fixed: keep all labels, but replace the restored prior by N(0,I).
g_prior: change only the prior center to G, preserving O*=B-G.
zero_target: keep B as prior, train damage against zero.
no_damage: omit O regression and subtraction, retain B and entropy correction.
no_rua: omit only the gate KL during joint training.
no_orth: regress entropy change and damage from all coordinates.
"""

import math
import torch as t
from torch import nn
import torch.nn.functional as F

MODES = (
    "repair",
    "g_prior",
    "fixed",
    "current",
    "zero_target",
    "no_damage",
    "no_rua",
    "no_orth",
)
EPS = 1e-8


def log(x):
    return x.clamp_min(EPS).log()


def norm(m):
    return m / m.sum(1, keepdim=True).clamp_min(1)


def avg(x, mask):
    return (x * mask).sum() / mask.sum().clamp_min(1)


def dual(p, l, w):
    return ((p * w[..., None]).sum(1) + (l * w[..., None]).sum(1).softmax(-1)) / 2


def pooled(p, l):
    return (p + l.softmax(-1)) / 2


def other_mean(v, m):
    x = v * m.unsqueeze(-1)
    return (x.sum(1, keepdim=True) - x) / (
        m.sum(1, keepdim=True).unsqueeze(-1) - 1
    ).clamp_min(1)


@t.no_grad()
def disagreement(p, m):
    """Divergence from the other available views. No pairwise tensor."""
    b = other_mean(p, m).clamp_min(0.0)
    mix = (p + b) / 2
    js = (p * (log(p) - log(mix)) + b * (log(b) - log(mix))).sum(-1) / (2 * math.log(2))
    return js.clamp(0, 1) * m * (m.sum(1, True) > 1)


@t.no_grad()
def targets(p, l, p0, l0, m, y):
    """Keep the context, repair only i, or remove only i. Outputs have shape B x M."""
    n = m.sum(1, keepdim=True)
    eligible = m * (n > 1)
    idx = y[:, None, None].expand(-1, m.size(1), 1)

    def truth(prob):
        return log(prob.gather(2, idx).squeeze(-1))

    def replace(v, reference):
        total = (v * m.unsqueeze(-1)).sum(1, keepdim=True)
        return (total + (reference - v) * m.unsqueeze(-1)) / n.unsqueeze(-1)

    present = log(dual(p, l, norm(m)).gather(1, y[:, None]))
    leave = truth(pooled(other_mean(p, m), other_mean(l, m)))
    repair = truth(pooled(replace(p, p0), replace(l, l0)))
    g = (present - leave).tanh() * eligible
    b = (repair - leave).tanh() * eligible
    return dict(g=g, b=b, O=b - g, C=(-b).relu(), eligible=eligible)


class Model(nn.Module):
    def __init__(self, dims, k, mode="repair", beta=1.0, gamma=1.0):
        super().__init__()
        if mode not in MODES or not dims or k < 2:
            raise ValueError("Invalid model configuration")
        self.mode = mode
        if beta < 0 or gamma < 0:
            raise ValueError("Loss multipliers must be nonnegative")
        self.beta, self.gamma = beta, gamma
        w = 64
        # Same order of initialization as the H33 classification backbone.
        self.adapters = nn.ModuleList(
            nn.Sequential(nn.Linear(d, w), nn.LayerNorm(w), nn.GELU()) for d in dims
        )
        self.emb = nn.Parameter(t.zeros(len(dims), w))
        self.enc = nn.Sequential(nn.Linear(w, w), nn.GELU(), nn.Linear(w, w))
        self.cls = nn.Linear(w, k)
        self.posterior = nn.Sequential(
            nn.Linear(2 * w + 2, w), nn.GELU(), nn.Linear(w, 32)
        )
        self.read = nn.Linear(16, 2)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)
        self.entropy_weight = nn.Parameter(t.zeros(()))

    def set_stage(self, stage):
        if stage not in (1, 2, 3):
            raise ValueError("stage must be 1, 2 or 3")
        for part in (self.adapters, self.enc, self.cls):
            part.requires_grad_(stage != 2)
        self.emb.requires_grad_(stage != 2)

    def encode(self, x):
        raw = [a[0](v) for a, v in zip(self.adapters, x)]
        hidden = [a[2](a[1](b)) for a, b in zip(self.adapters, raw)]
        z = self.enc(t.stack(hidden, 1) + self.emb)
        l = self.cls(z)
        p = l.softmax(-1)
        h = -(p * log(p)).sum(-1) / math.log(p.size(-1))
        return t.stack(raw, 1), z, l, p, h

    def forward(self, x, m, y=None, clean=None, noise=None, stage=3):
        if len(x) != len(self.adapters) or m.ndim != 2 or m.size(1) != len(x):
            raise ValueError("One feature array and mask column per modality required")
        m = m.to(dtype=x[0].dtype)
        if not self.training and (
            not ((m == 0) | (m == 1)).all() or (m.sum(1) < 1).any()
        ):
            raise ValueError(
                "Require at least one observed modality per item and binary masks"
            )
        if self.training and (y is None or (stage != 1 and clean is None)):
            raise ValueError(
                "Training requires labels and a reference input for stages 2 and 3"
            )
        raw, z, l, p, H = self.encode(x)
        h = H.detach()
        unif = norm(m)
        w = q = unif
        aux = {}
        if stage != 1:
            js = disagreement(p, m)
            v = t.cat([raw, z, h[..., None], js[..., None]], -1)
            if stage == 2:
                v = v.detach()
            mu, lv = self.posterior(v).chunk(2, -1)
            if self.training:
                u = mu + (lv / 2).exp() * t.randn_like(mu)
            else:
                u = mu
            # Orthogonal split. The mean is the restored contribution; only
            # the zero-sum subspace is used to estimate the two corrections.
            center_u = u.mean(-1)
            base = center_u.clamp(-1, 1)
            delta, obs = self.read(
                u if self.mode == "no_orth" else u - center_u[..., None]
            ).unbind(-1)
            delta = delta.tanh()
            ambiguity = (h - delta).clamp(0, 1)
            obs = (obs + self.entropy_weight * ambiguity.detach()).clamp(-2, 2)
            if self.mode == "no_damage":
                obs = t.zeros_like(obs)
            # Do not let classification or RUA redefine the measured damage.
            score = (base - obs.detach()).clamp(-1, 1)
            q = score.masked_fill(m == 0, -t.inf).softmax(1)
            w = (unif + q) / 2
            eligible = m * (m.sum(1, True) > 1)
            aux.update(
                A=ambiguity * m,
                O=obs * eligible,
                C=(-base).relu() * eligible,
                base=base * eligible,
                score=score * eligible,
                entropy=h,
                js=js,
            )
            if self.training:
                with t.no_grad():
                    _, _, l0, p0, h0 = self.encode(clean)
                    tg = targets(p, l, p0, l0, m, y)
                    b = tg["g"] if self.mode in ("current", "g_prior") else tg["b"]
                    center = t.zeros_like(b) if self.mode == "fixed" else b
                    damage = (
                        t.zeros_like(b)
                        if self.mode in ("current", "zero_target")
                        else tg["O"]
                    )
                    target = tg["g"].masked_fill(m == 0, -t.inf).softmax(1)
                kl = ((mu - center[..., None]).square() + lv.exp() - 1 - lv).mean(
                    -1
                ) / 2
                err_a = avg(((delta - (h - h0)) / 2).square(), m)
                err_o = avg((obs - damage).square(), eligible)
                if self.mode == "no_damage":
                    err_o = t.zeros_like(err_o)
                risk = avg(kl, m) + err_a + err_o
                rua = avg((target * (log(target) - log(q))).sum(1), m.sum(1) > 1)
                if self.mode == "no_rua":
                    rua = t.zeros_like(rua)
                aux.update(risk=risk, kl=avg(kl, m), rua=rua, err_a=err_a, err_o=err_o)
        out = dual(p, l, w)
        aux.update(q=q, w=w, confidence=out.max(1).values)
        loss = None
        if self.training:
            if stage == 2:
                loss = aux["risk"]
            else:
                idx = y[:, None, None].expand(-1, m.size(1), 1)
                uni = -(log(p).gather(2, idx).squeeze(-1) * unif).sum(1).mean()
                loss = F.nll_loss(log(out), y) + uni
                aux["cls"] = loss
                if stage == 3:
                    loss = loss + self.beta * aux["risk"] + self.gamma * aux["rua"]
        return out, loss, aux
