"""Replay full training to compare risk heads against input-independent references."""

import csv
import json
from statistics import mean
import torch as t
import run


@t.no_grad()
def probe(net, test, seed):
    net.eval()
    x, m, y = test
    t.manual_seed(seed + 10000)
    eps = [t.randn_like(v) for v in x]
    idx = t.multinomial(m, 1)
    one = t.zeros_like(m).scatter_(1, idx, 1) * (m.sum(1, True) > 1)
    noise = one * 0.9
    xx = [
        (v + e * noise[:, i, None]) * m[:, i, None]
        for i, (v, e) in enumerate(zip(x, eps))
    ]
    kl = []

    def capture(module, args, output):
        mu, lv = output.chunk(2, -1)
        kl.append((mu.square() + lv.exp() - lv - 1).mean(-1) / 2)

    hook = net.q.register_forward_hook(capture)
    p, _, a = net(xx, m)
    hook.remove()
    h0, d0 = net.encode(x)[-2:]
    i, j = net.pairs
    pm = m[:, i] * m[:, j]
    target = (1 - h0[:, i]) * (1 - h0[:, j]) * d0
    row = dict(acc=run.scores(p, y)["acc"])
    for idx, (name, est, truth, base, mask) in enumerate(
        [
            ("o", a["ro"], noise, 0.4, m),
            ("a", a["dh"], a["h"] - h0, 0, m),
            ("c", a["normal"], target, 0, pm),
        ]
    ):
        valid = mask.bool()
        row["mae_" + name] = (est - truth)[valid].abs().mean().item()
        row["constant_" + name] = (truth - base)[valid].abs().mean().item()
        row["kl_" + name] = kl[idx][valid].mean().item()
    row["o_clean_views"] = a["ro"][(m - one).bool()].mean().item()
    row["o_noisy_views"] = a["ro"][one.bool()].mean().item()
    return row


if __name__ == "__main__":
    rows = []
    for d in run.SETS:
        parts = run.load(d)
        for s in run.SEEDS:
            z = run.run(d, parts, "full", s, evaluator=probe)
            ref = json.loads((run.ROOT / "results" / f"{d}-full-{s}.json").read_text())[
                "noise90"
            ]
            rows.append(
                dict(dataset=d, seed=s, **z, replay_acc_delta=z["acc"] - ref["acc"])
            )
    rows.append(
        dict(
            dataset="mean",
            seed="all",
            **{
                k: mean(r[k] for r in rows)
                for k in rows[0]
                if k not in ("dataset", "seed")
            },
        )
    )
    with (run.ROOT / "diagnostics.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    print(rows[-1])
