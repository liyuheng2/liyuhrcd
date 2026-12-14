"""TC-RUA-RIB v3.1. Matched posterior-mean and sampled paths, mean inference."""

import math
import torch as t
import torch.nn.functional as F
from torch import nn

LEVELS = (0.0, 0.2, 0.5, 0.9)
MODES = ("rib", "fixed", "shuffle", "fixed_half", "no_pair", "no_rua", "no_kl", "det")
D = 16


def log(x):
    return x.clamp_min(1e-8).log()


def avg(x, mask):
    return (x * mask).sum() / mask.sum().clamp_min(1)


def norm(m):
    return m / m.sum(1, True).clamp_min(1)


def dual(p, l, w):
    w = w.unsqueeze(-1)
    return ((p * w).sum(1) + (l * w).sum(1).softmax(-1)) / 2


@t.no_grad()
def utility(p, l, m, y):
    n = m.sum(1, True)

    def leave(v):
        masked = v * m[..., None]
        return (masked.sum(1, True) - masked) / (n - 1).clamp_min(1)[..., None]

    ref = dual(p, l, norm(m))
    minus = (leave(p) + leave(l).softmax(-1)) / 2
    gain = log(ref.gather(1, y[:, None])) - log(
        minus.gather(-1, y[:, None, None].expand(-1, m.size(1), 1)).squeeze(-1)
    )
    signed = t.where((n > 1) & m.bool(), gain.tanh(), 0.0)
    return (signed.exp() * m) / (signed.exp() * m).sum(1, True)


def zero_linear(d, k=1):
    layer = nn.Linear(d, k)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class NoiseStatistic(nn.Module):
    """Squared projected norm. Estimate every transform on clean training rows only."""

    def __init__(self, d):
        super().__init__()
        self.register_buffer("proj", t.eye(d) / math.sqrt(d))
        self.register_buffer("base", t.zeros(()))

    @t.no_grad()
    def fit(self, values, raw=False):
        x = values.double().cpu()
        gram = x.T @ x / len(x)
        eye = t.eye(gram.size(0), dtype=x.dtype)
        nu = sum(a * a for a in LEVELS) / len(LEVELS)
        w = eye if raw else t.linalg.solve(gram + nu * eye, eye)
        w = w / w.norm()
        self.proj.copy_(w)
        self.base.copy_((x @ w).square().sum(1).mean())

    def forward(self, x):
        return (
            ((x @ self.proj).square().sum(-1) - self.base)
            .clamp(0, LEVELS[-1] ** 2)
            .sqrt()
        )


@t.no_grad()
def evidence_weight(delta, mask, mode):
    """Normalize within each task and view (or unordered pair), on valid rows."""
    if mode == "fixed":
        return mask
    if mode == "shuffle":
        # Rotate across rows without moving probability to missing entries.
        order = mask.argsort(dim=0, descending=True, stable=True)
        rank = mask.long().cumsum(0) - 1
        previous = (rank - 1) % mask.long().sum(0).clamp_min(1)
        delta = delta.gather(0, order.gather(0, previous))

    def colmean(x):
        return (x * mask).sum(0) / mask.sum(0).clamp_min(1)

    scale = colmean(delta)
    raw = 1 / (1 + delta / scale.clamp_min(1e-8))
    return mask * raw / colmean(raw).clamp_min(1e-8)


class SharedIB(nn.Module):
    """Shared task-conditional residual Gaussian. Anchors are part of the posterior."""

    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(D + 7 + n + 3, 64), nn.GELU(), zero_linear(64, 2 * D)
        )
        self.register_buffer("tags", t.eye(3))
        # Trainable per-task offsets to a shared network's log-scale output.
        sigma = t.ones(3, D)
        sigma[:, 0] = 1 / math.sqrt(D)
        sigma[2, 1] = 1 / math.sqrt(D)
        self.offset = nn.Parameter(t.log(t.expm1(sigma)))
        self.register_buffer("center", t.tensor([0.5, 0.5, 0.0]))

    def forward(self, task, z, stats, sid):
        tags = self.tags[task].expand(*sid.shape[:2], -1)
        x = t.cat([z, stats, sid, tags], -1)
        residual, rho = self.net(x).chunk(2, -1)
        q = 2 if task == 2 else 1
        # No deterministic shortcut into the risk decoders or utility readout.
        anchors = (stats[..., :q] - self.center[task]) * math.sqrt(D)
        mu = F.pad(anchors, (0, D - q)) + residual
        sd = F.softplus(rho + self.offset[task]) + 1e-6
        kl = (mu.square() + sd.square() - 1 - 2 * sd.log()).mean(-1) / 2
        return mu, sd, kl


class Model(nn.Module):
    def __init__(self, dims, k, mode="rib"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        h = 64
        n = len(dims)
        # Identical initialization order and classifier architecture to v2.
        self.adapters = nn.ModuleList(
            nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h), nn.GELU()) for d in dims
        )
        self.emb = nn.Parameter(t.zeros(n, h))
        self.enc = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, h))
        self.cls = nn.Linear(h, k)
        self.register_buffer("pairs", t.triu_indices(n, n, 1))
        self.register_buffer("identity", t.eye(n))
        self.register_buffer("levels", t.tensor(LEVELS))
        self.stats = nn.ModuleList(NoiseStatistic(d) for d in dims)

        self.obs = nn.Linear(h, D)
        self.diff = nn.Linear(h, D)
        self.ib = SharedIB(n)
        self.local = zero_linear(3 * D + 2)
        self.gate = zero_linear(4)

    def fit_stats(self, x, m):
        for i, (v, stat) in enumerate(zip(x, self.stats)):
            stat.fit(v[m[:, i].bool()])

    def encode(self, x):
        z = self.enc(t.stack([a(v) for a, v in zip(self.adapters, x)], 1) + self.emb)
        l = self.cls(z)
        p = l.softmax(-1)
        h = (-(p * log(p)).sum(-1) / math.log(p.size(-1))).clamp(0, 1)
        i, j = self.pairs
        a, b = p[:, i], p[:, j]
        d = (
            (a * log(a) + b * log(b) - (a + b) * log((a + b) / 2)).sum(-1)
            / (2 * math.log(2))
        ).clamp(0, 1)
        return z, l, p, h, d

    def risks(self, x, z, p, h, d, m, intervention=None):
        i, j = self.pairs
        pm = m[:, i] * m[:, j]
        ident = self.identity.expand(len(m), -1, -1)
        energy = t.stack([s(v) for s, v in zip(self.stats, x)], 1)
        mag = t.stack([t.log1p(v.square()).mean(1) for v in x], 1)
        b = t.stack([a[0](v) for a, v in zip(self.adapters, x)], 1)
        obs = self.obs(t.asinh(b)).tanh()
        diff = self.diff(t.asinh((z[:, i] - z[:, j]).abs())).tanh()
        top = p.topk(2, -1).values
        margin = top[..., 0] - top[..., 1]
        current = (1 - h[:, i]) * (1 - h[:, j]) * d
        aux = dict(energy=energy, current=current, h=h, d=d)

        def channel(task, name, feat, stats, sid, mask):
            mu, sd, kl = self.ib(task, feat, stats, sid)
            val = mu
            if intervention is not None:
                if self.training:
                    raise ValueError("Intervention is evaluation-only")
                val = intervention(name, mu, mask)
            aux["mu_" + name] = mu
            aux["sd_" + name] = sd
            aux["kl_" + name] = kl
            aux["z_" + name] = val
            aux["draw_" + name] = (
                mu + sd * t.randn_like(mu)
                if self.training and self.mode != "det"
                else val
            )
            return val

        def pair(v):
            return (v[:, i] + v[:, j]) / 2

        cap = LEVELS[-1]
        zero = t.zeros_like(h)
        so = t.stack([energy / cap, mag, h, margin, zero, zero, zero], -1)
        zo = channel(0, "o", obs, so, ident, m)
        # Use mean-path conditions in training and evaluation. No inter-head gradients.
        o = (zo[..., 0] / math.sqrt(D) + 0.5).detach().clamp(0, 1)
        sa = t.stack([h, margin, o, energy / cap, mag, zero, zero], -1)
        za = channel(1, "a", obs, sa, ident, m)
        a = (za[..., 0] / math.sqrt(D) + 0.5).detach().clamp(0, 1)
        sc = t.stack(
            [
                current,
                d,
                pair(h),
                pair(o),
                pair(a),
                (h[:, i] - h[:, j]).abs(),
                (o[:, i] - o[:, j]).abs(),
            ],
            -1,
        )
        channel(2, "c", diff, sc, pair(ident), pm)
        return aux

    def decide(self, aux, m, prefix):
        i, j = self.pairs
        pm = m[:, i] * m[:, j]
        uo, ua, uc = [aux[prefix + k] for k in "oac"]
        raw_o = uo[..., 0] / math.sqrt(D) + 0.5
        raw_a = ua[..., 0] / math.sqrt(D) + 0.5
        raw_b, raw_d = (uc[..., :2] / math.sqrt(D)).unbind(-1)
        ro = LEVELS[-1] * raw_o.clamp(0, 1)
        ra = raw_a.clamp(0, 1)
        normal, dis = raw_b.clamp(0, 1), raw_d.clamp(0, 1)
        rc = ((1 - ra[:, i]) * (1 - ra[:, j]) * dis - normal).relu()
        n = m.sum(1, True)
        base = norm(m)
        edge = (ua[:, i] - ua[:, j]).tanh() * uc * ((1 + rc.detach()) * pm)[..., None]
        msg = t.zeros_like(ua).index_add(1, i, edge).index_add(1, j, -edge)
        msg = msg / (n - 1).clamp_min(1)[..., None]
        if self.mode == "no_pair":
            msg = msg * 0
        f = t.cat([uo, ua, msg, t.stack([ro, ra], -1).detach()], -1)
        score = self.local(f).squeeze(-1)
        q = score.masked_fill(m == 0, -t.inf).softmax(1)

        def span(r):
            return (r * m).amax(1) - r.masked_fill(m == 0, 1).amin(1)

        g_in = t.stack(
            [
                (q - base).abs().sum(1) / 2,
                span(ro) / LEVELS[-1],
                span(ra),
                (rc * pm).sum(1) / pm.sum(1).clamp_min(1),
            ],
            -1,
        )
        g = self.gate(g_in.detach()).sigmoid()
        if self.mode == "fixed_half":
            g = t.full_like(g, 0.5)
        g = g * (n > 1)
        w = base + g * (q - base)
        return dict(
            w=w,
            qu=q,
            gate=g,
            bonus=msg,
            ro=ro,
            ra=ra,
            normal=normal,
            dis=dis,
            rc=rc,
            dh=aux["h"] - ra,
            raw=(raw_o, raw_a, raw_b, raw_d),
        )

    def forward(self, x, m, y=None, clean=None, noise=None, stage=3, intervention=None):
        m = m.float()
        if not self.training and (m.sum(1) < 1).any():
            raise ValueError("Each row must have at least one valid modality")
        x = [t.where(m[:, k, None].bool(), v, 0.0) for k, v in enumerate(x)]
        z, l, p, h, d = self.encode(x)
        base = norm(m)
        uniform = dual(p, l, base)

        def nll(post):
            return F.nll_loss(log(post), y)

        if self.training:
            uni = (
                -(
                    log(p)
                    .gather(-1, y[:, None, None].expand(-1, m.size(1), 1))
                    .squeeze(-1)
                    * base
                )
                .sum(1)
                .mean()
            )
        if stage == 1:
            return uniform, nll(uniform) + uni if self.training else None, {}
        a = self.risks(x, z, p.detach(), h.detach(), d.detach(), m, intervention)
        a.update(self.decide(a, m, "z_"), uniform=uniform)
        out = dual(p, l, a["w"])
        if not self.training:
            return out, None, a
        draw = self.decide(a, m, "draw_")
        i, j = self.pairs
        pm = m[:, i] * m[:, j]
        nt = 2 + (pm.sum() > 0).float()
        with t.no_grad():
            clean = [t.where(m[:, k, None].bool(), v, 0.0) for k, v in enumerate(clean)]
            noise = t.where(m.bool(), noise, 0.0)
            h0, d0 = self.encode(clean)[-2:]
            cf = (1 - h0[:, i]) * (1 - h0[:, j])
            b0 = cf * d0
            target = utility(p, l, m, y)
            evidence = [noise, (h - h0).abs(), cf * (d - d0).relu()]
        terms = []
        for k, ev, mask in zip("oac", evidence, [m, m, pm]):
            omega = evidence_weight(ev, mask, self.mode)
            a["omega_" + k] = omega
            terms.append(avg(omega * a["kl_" + k], mask))
        rate = sum(terms) / nt

        def fit(a):
            o, r, b, dd = a["raw"]
            return (
                avg((o - noise / LEVELS[-1]).abs(), m)
                + avg((r - h0).abs(), m)
                + avg((b - b0).abs() + (dd - d.detach()).abs(), pm)
            ) / nt

        def rua(q):
            return avg((target * (log(target) - log(q))).sum(1), m.sum(1) > 1)

        estimate = (fit(a) + fit(draw)) / 2
        risk = estimate if self.mode in ("no_kl", "det") else estimate + rate
        utility_loss = (rua(a["qu"]) + rua(draw["qu"])) / 2
        cls = uni + (nll(out) + nll(dual(p, l, draw["w"]))) / 2
        a.update(fit=estimate, rate=rate, risk=risk, rua=utility_loss, cls=cls)
        loss = (
            risk
            if stage == 2
            else cls + risk + (0 if self.mode == "no_rua" else utility_loss)
        )
        return out, loss, a
