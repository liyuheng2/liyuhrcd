"""Channel diagnostics. No model parameters or decision thresholds are fit here."""

import csv, json, math
import torch as t
from run import ROOT, SETS, SEEDS, DEV, load, scores
from model import Model, avg


def restore(name, seed):
    ck = t.load(
        ROOT / "weights" / f"{name}-{seed}.pt", map_location="cpu", weights_only=True
    )
    net = Model(ck["dims"], ck["classes"], "rib")
    net.load_state_dict(ck["state"])
    return net.to(DEV).eval()


def entropy(p):
    return -(
        p * t.log(p.clamp_min(1e-300)) + (1 - p) * t.log((1 - p).clamp_min(1e-300))
    )


def bounds(mu, sd):
    # Uniform distribution over rows in ONE valid slot. Compare a bit to the full rate.
    mu, sd = mu.double(), sd.double()
    prob = t.special.ndtr((mu[:, 0] - mu[:, 0].mean()) / sd[:, 0])
    lower = entropy(prob.mean()) - entropy(prob).mean()
    upper = (mu.square() + sd.square() - 1 - 2 * sd.log()).sum(1).mean() / 2
    assert -1e-9 <= lower <= upper + 1e-7
    return lower.item(), upper.item(), mu.var(0, unbiased=False).mean().item()


def perturb_one(x, m, seed):
    t.manual_seed(seed + 10000)
    eps = [t.randn_like(v) for v in x]
    idx = t.multinomial(m, 1)
    flag = t.zeros_like(m).scatter_(1, idx, 1) * (m.sum(1, True) > 1)
    noise = flag * 0.9
    return [
        (v + e * noise[:, i, None]) * m[:, i, None]
        for i, (v, e) in enumerate(zip(x, eps))
    ], noise


def rotate(channel):
    def intervention(name, z, mask):
        if name != channel:
            return z
        out = z.clone()
        for j in range(mask.size(1)):
            idx = t.where(mask[:, j].bool())[0]
            out[idx, j] = z[idx.roll(1), j]
        return out

    return intervention


@t.no_grad()
def audit(net, test, d, seed):
    x, m, y = test
    xx, noise = perturb_one(x, m, seed)
    h0, d0 = net.encode(x)[-2:]
    i, j = net.pairs
    pm = m[:, i] * m[:, j]
    ct = (1 - h0[:, i]) * (1 - h0[:, j]) * d0
    out, a0, aux = net(xx, m)
    expected = json.loads((ROOT / "results" / f"{d}-rib-{seed}.json").read_text())[
        "noise90"
    ]
    assert abs(scores(out, y)["acc"] - expected["acc"]) < 1e-6
    for task, mask, truth, field in [
        ("o", m, noise, "ro"),
        ("a", m, h0, "ra"),
        ("c", pm, ct, "normal"),
    ]:
        vals = []
        for k in range(mask.size(1)):
            ok = mask[:, k].bool()
            if ok.any():
                vals.append(
                    (
                        int(ok.sum()),
                        *bounds(aux["mu_" + task][ok, k], aux["sd_" + task][ok, k]),
                    )
                )
        low, high, var = (
            sum(v[0] * v[q] for v in vals) / sum(v[0] for v in vals) for q in (1, 2, 3)
        )
        p, _, a = net(xx, m, intervention=rotate(task))
        base = avg((aux[field] - truth).abs(), mask).item()
        assert abs(base - expected["mae_" + task]) < 2e-6
        yield dict(
            dataset=d,
            seed=seed,
            task=task,
            bit_lower_nats=low,
            kl_upper_nats=high,
            within_mu_var=var,
            mae=base,
            rotated_mae=avg((a[field] - truth).abs(), mask).item(),
            acc=expected["acc"],
            rotated_acc=scores(p, y)["acc"],
            weight_l1=(a["w"] - aux["w"]).abs().sum(1).mean().item(),
        )


def main():
    rows = []
    for d in SETS:
        _, test = load(d)
        for seed in SEEDS:
            rows.extend(audit(restore(d, seed), test, d, seed))
    with (ROOT / "ib_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for task in "oac":
        subset = [r for r in rows if r["task"] == task]
        print(
            task,
            {
                k: round(sum(r[k] for r in subset) / len(subset), 6)
                for k in list(rows[0])[3:]
            },
        )


if __name__ == "__main__":
    main()
