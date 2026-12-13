"""Shared classifier, hierarchical risk bottleneck and fusion."""

import math
import torch as t
from torch import nn
import torch.nn.functional as F

EPS = 1e-8


def log(x):
    return x.clamp_min(EPS).log()


def norm(x):
    return x / x.sum(1, keepdim=True).clamp_min(EPS)


def avg(x, mask):
    return (x * mask).sum() / mask.sum().clamp_min(1)


def dual(p, l, w):
    return ((p * w[..., None]).sum(1) + (l * w[..., None]).sum(1).softmax(-1)) / 2


def utility(p, l, m, y):
    n = m.sum(1, True).unsqueeze(-1)

    def leave(x):
        return ((x * m[..., None]).sum(1, True) - x * m[..., None]) / (n - 1).clamp_min(
            1
        )

    minus = (leave(p) + leave(l).softmax(-1)) / 2
    ref = dual(p, l, norm(m))
    gain = log(ref.gather(1, y[:, None])) - log(
        minus.gather(2, y[:, None, None].expand(-1, m.size(1), 1)).squeeze(-1)
    )
    return norm(gain.tanh().exp() * m)


def edl(a, y):
    # Expected cross entropy plus KL to uniform after removing true evidence.
    k = a.shape[-1]
    b = 1 + (a - 1) * (1 - y)
    s = b.sum(-1)
    kl = s.lgamma() - b.lgamma().sum(-1) - math.lgamma(k)
    kl += ((b - 1) * (b.digamma() - s.digamma()[..., None])).sum(-1)
    return a.sum(-1).digamma() - (a.digamma() * y).sum(-1) + kl


@t.no_grad()
def corim_gradient(p, mask, w):
    # CVPR 2026 CoRiM, Eqs. 13-15. Equal coefficients on all three terms.
    pw = (w[..., None] * p).sum(1, True)
    lpw = log(pw)
    js = (norm(mask)[..., None] * (lpw - log((p + pw) / 2))).sum(1, True) / 2
    return (p * (js - 1 - lpw - log(p))).sum(-1)


@t.no_grad()
def corim(p, mask):
    w = norm(mask)
    # Classical FW schedule. Stop on a stationary vertex or at the numeric cap.
    for step in range(32):
        grad = corim_gradient(p, mask, w).masked_fill(mask == 0, t.inf)
        vertex = t.zeros_like(mask).scatter_(1, grad.argmin(1, True), 1)
        if t.equal(w, vertex):
            break
        w = w.lerp(vertex, 2 / (step + 2))
    return (p * w[..., None]).sum(1)


class Model(nn.Module):
    def __init__(self, dims, k, mode):
        super().__init__()
        h = 64
        self.mode = mode
        self.adapters = nn.ModuleList(
            nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h), nn.GELU()) for d in dims
        )
        self.emb = nn.Parameter(t.zeros(len(dims), h))
        self.enc = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, h))
        self.cls = nn.Linear(h, k)
        self.obs = nn.Linear(h, h)
        self.q = nn.Sequential(nn.Linear(2 * h + 6, h), nn.GELU(), nn.Linear(h, 32))
        self.head = nn.Sequential(nn.Linear(19, h), nn.GELU(), nn.Linear(h, 1))
        self.register_buffer("tasks", t.eye(3))
        self.register_buffer("pairs", t.triu_indices(len(dims), len(dims), 1))
        if mode == "early":
            self.early = nn.Sequential(
                nn.Linear(sum(dims), h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, k)
            )

        if mode in ("gate", "pdf"):
            self.gate = nn.Linear(h, 1)
        self.readout = nn.Linear(50, 1, bias=False)
        nn.init.zeros_(self.readout.weight)

    def encode(self, x):
        z = self.enc(t.stack([a(v) for a, v in zip(self.adapters, x)], 1) + self.emb)
        l = self.cls(z)
        p = l.softmax(-1)
        H = -(p * log(p)).sum(-1) / math.log(p.size(-1))
        i, j = self.pairs
        a, b = p[:, i], p[:, j]
        D = (
            (a * log(a) + b * log(b) - (a + b) * log((a + b) / 2)).sum(-1)
            / (2 * math.log(2))
        ).clamp(0, 1)
        return z, l, p, H, D

    def ib(self, task, z, e, *scalars):
        tag = self.tasks[task].expand(*z.shape[:2], -1)
        v = t.cat([z, e, tag, t.stack(scalars, -1)], -1)
        mu, lv = self.q(v).chunk(2, -1)
        u = mu
        kl = (mu.square() + lv.exp() - lv - 1).mean(-1) / 2
        if self.mode == "no_ib":
            kl = kl * 0
        elif self.training:
            u = mu + t.randn_like(mu) * (lv / 2).exp()
        r = self.head(t.cat([u, tag], -1)).squeeze(-1)
        return (r.tanh() if task == 1 else r.sigmoid()), kl, u

    def forward(self, x, m, y=None, clean=None, noise=None, stage=3):
        mode = self.mode
        if mode == "early":
            l = self.early(t.cat([v * m[:, i, None] for i, v in enumerate(x)], 1))
            return l.softmax(-1), F.cross_entropy(l, y) if self.training else None, {}
        z, l, p, H, D = self.encode(x)
        if mode == "corim" and not self.training:
            return corim(p, m), None, {}
        if mode in ("tmc", "gbaf", "dbf"):
            k = l.size(-1)
            evidence = F.softplus(l) * m[..., None]
            joint = k * ((1 + evidence / k).prod(1) - 1) + 1
            if mode in ("gbaf", "dbf"):
                ev = evidence
                if mode == "dbf":
                    # DBF equations 11-13, followed by generalized averaging (7).
                    strength = k + ev.sum(-1, True)
                    projected = (ev + 1) / strength
                    cert = 1 - k / strength
                    pd = (projected[:, :, None] - projected[:, None]).abs().sum(-1) / 2
                    eta = (1 - pd * cert * cert.transpose(1, 2)).prod(2, True)
                    ev = k * eta * (ev / strength) / (1 - eta * cert).clamp_min(EPS)
                joint = 1 + ev.sum(1) / m.sum(1, True)
            loss = None
            if self.training:
                target = F.one_hot(y, k).float()
                loss = edl(joint, target).mean() + avg(
                    edl(evidence + 1, target[:, None]), m
                )
            return joint / joint.sum(-1, True), loss, {}
        w = norm(m)
        aux = {}
        if mode in ("gate", "pdf"):
            score = self.gate(z).squeeze(-1)
            if mode == "gate":
                out = dual(p, l, score.masked_fill(m == 0, -t.inf).softmax(1))
            else:
                confidence = score.sigmoid()
                cost = -log(confidence) * m
                holo = 1 - cost / cost.sum(1, True).clamp_min(EPS)
                du = (p - 1 / p.size(-1)).abs().mean(-1) * m
                other = (du.sum(1, True) - du) / (m.sum(1, True) - m).clamp_min(1)
                belief = (confidence + holo) * (du / other.clamp_min(EPS)).clamp_max(1)
                weights = belief.masked_fill(m == 0, -t.inf).softmax(1).detach()
                out = (weights[..., None] * l).sum(1).softmax(-1)
        elif stage == 1 or mode in ("uniform", "prob", "logit", "entropy", "corim"):
            if mode == "entropy":
                w = norm(m * ((1 - H.detach()).clamp_min(0) + EPS))
            if mode in ("prob", "corim"):
                out = (p * w[..., None]).sum(1)
            elif mode == "logit":
                out = (l * w[..., None]).sum(1).softmax(-1)
            else:
                out = dual(p, l, w)
        else:
            h, d = H.detach(), D.detach()
            e = self.emb.detach().expand_as(z)
            isolate = stage == 2 or mode in ("isolated", "cls_only")
            b = t.stack([a[0](v) for a, v in zip(self.adapters, x)], 1)
            if mode == "semantic":
                b = z
            o = self.obs(b.detach() if isolate else b)
            zero = t.zeros_like(h)
            ro, ko, uo = self.ib(0, o, e, h, zero, zero)
            dh, ka, ua = self.ib(
                1, o, e, h, ro.detach() if mode != "flat" else zero, zero
            )
            ra = (h - dh).clamp(0, 1)
            i, j = self.pairs
            pair = lambda v: (v[:, i] + v[:, j]) / 2
            pm = m[:, i] * m[:, j]
            ds = (z[:, i] - z[:, j]).abs()
            normal, kc, uc = self.ib(
                2,
                ds.detach() if isolate else ds,
                pair(e),
                d,
                pair(ro).detach() if mode != "flat" else d * 0,
                pair(ra).detach() if mode != "flat" else d * 0,
            )
            rc = ((1 - ra[:, i]) * (1 - ra[:, j]) * d - normal).relu()
            edge = uc * ((1 + rc.detach()) * pm)[..., None]
            ctx = t.zeros_like(ua).index_add(1, i, edge).index_add(1, j, edge)
            ctx = ctx / (m.sum(1, True) - 1).clamp_min(1)[..., None]
            cross = ua * ctx
            if mode == "no_c":
                cross = cross * 0
            features = t.cat(
                [uo, ua, cross, ro.detach()[..., None], ra.detach()[..., None]], -1
            )
            if mode == "explicit":
                features = t.cat(
                    [t.zeros_like(features[..., :48]), features[..., 48:]], -1
                )
            if mode == "latent":
                # Remove direct scalar features and the explicit conflict multiplier.
                raw = uc * pm[..., None]
                edges = t.zeros_like(ua).index_add(1, i, raw).index_add(1, j, raw)
                features = t.cat(
                    [
                        uo,
                        ua,
                        ua * edges / (m.sum(1, True) - 1).clamp_min(1)[..., None],
                        t.zeros_like(features[..., 48:]),
                    ],
                    -1,
                )
            q = (
                self.readout(features)
                .squeeze(-1)
                .masked_fill(m == 0, -t.inf)
                .softmax(1)
            )
            w = q if mode == "no_residual" else (norm(m) + q) / 2
            if mode == "fixed_uniform":
                w = norm(m)
            out = dual(p, l, w.detach() if mode in ("isolated", "risk_only") else w)
            aux = dict(
                ro=ro,
                ra=ra,
                dh=dh,
                normal=normal,
                w=w,
                rc=rc,
                qu=q,
                confidence=out.max(1).values,
            )
            aux.update(uniform=dual(p, l, norm(m)), h=h, d=d)
            if clean is not None:
                with t.no_grad():
                    h0, d0 = self.encode(clean)[-2:]
                    conf = (1 - h0[:, i]) * (1 - h0[:, j])
                    target = utility(p, l, m, y)
                    delta = H - h0
                    dc = conf * (D - d0).relu()

                def term(kl, err, ev, mask):
                    if mode == "fixed":
                        ev = ev * 0
                    if mode == "shuffle_e":
                        # Shift among valid entries only, preserving the evidence histogram.
                        valid = mask.flatten().bool()
                        idx = valid.long().cumsum(0) - 1
                        ordered = valid.long().argsort(descending=True, stable=True)
                        prev = (idx - 1) % valid.sum().clamp_min(1)
                        ev = ev.flatten()[ordered[prev]].view_as(ev)
                    omega = 1 / (1 + ev)
                    return avg(
                        kl * omega / avg(omega, mask).clamp_min(EPS) + err.square(),
                        mask,
                    )

                ea = (dh - delta) / 2
                ec = normal - conf * d0
                risk = (
                    term(ko, ro - noise, noise, m)
                    + term(ka, ea, delta.abs(), m)
                    + term(kc, ec, dc, pm)
                ) / (2 + (pm.sum() > 0).float())
                if mode == "no_c":
                    risk = (
                        term(ko, ro - noise, noise, m) + term(ka, ea, delta.abs(), m)
                    ) / 2
                rua = avg((target * (log(target) - log(q))).sum(1), m.sum(1) > 1)
                aux.update(
                    risk=risk,
                    rua=rua,
                    mae_o=avg((ro - noise).abs(), m),
                    mae_dh=avg((dh - delta).abs(), m),
                    mae_c=avg(ec.abs(), pm),
                    top=avg((target.argmax(1) == q.argmax(1)).float(), m.sum(1) > 1),
                )
        loss = None
        if self.training:
            uni = (
                -(
                    log(p)
                    .gather(-1, y[:, None, None].expand(-1, m.size(1), 1))
                    .squeeze(-1)
                    * norm(m)
                )
                .sum(1)
                .mean()
            )
            loss = F.nll_loss(log(out), y) + uni
            if mode == "pdf":
                tcp = (
                    p.detach()
                    .gather(-1, y[:, None, None].expand(-1, m.size(1), 1))
                    .squeeze(-1)
                )
                loss = loss + ((confidence - tcp).square() * norm(m)).sum(1).mean()
            if "risk" in aux:
                loss = (
                    aux["risk"]
                    if stage == 2
                    else loss + aux["risk"] + (0 if mode == "no_rua" else aux["rua"])
                )
        return out, loss, aux
