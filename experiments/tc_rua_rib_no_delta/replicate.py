"""Repeat the five one-output controls with seeds 48-50, separately from the main trials."""
import json
import runpy
import torch

import protocol as p
from ablate import MODES, OUT, Scorer, fit_control
from evaluate import save
from model import Model
from train import ROOT, SEEDS, path_for, read_checked, sources


def main():
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    runpy.run_path(str(ROOT / "audit.py"))
    info = json.loads((ROOT / "training.json").read_text(encoding="utf8"))
    signature = sources()
    assert info["source"] == signature
    hashes = {(r["dataset"], r["seed"]): r["sha256"] for r in info["runs"]}
    version = {**signature, **{f: p.digest(ROOT / f) for f in
                               ("ablate.py", "evaluate.py", "replicate.py")}}
    extra = [s for s in SEEDS if s not in p.SEEDS]
    assert extra == [48, 49, 50]
    results, checks = [], {}
    OUT.mkdir(exist_ok=True)
    for d in p.SETS:
        train, valid, _ = p.load(d)
        test = p.load(d, "test")[1]
        for seed in extra:
            key = hashes[d, seed]
            assert p.digest(path_for(d, seed)) == key
            ck = read_checked(d, seed, signature)
            net = Model(ck["dims"], ck["classes"]).to(p.DEV).eval()
            net.load_state_dict(ck["state"])
            if seed == extra[0]:
                repeated = fit_control(train, "reference", seed)
                difference = max((ck["state"][k] - v.cpu()).abs().max().item()
                                 for k,v in repeated.state_dict().items())
                assert difference < 1e-5
                checks[d] = difference
                print("Reference", d, seed, difference, flush=True)
            for mode in MODES:
                path = OUT / f"{d}-{seed}-{mode}.pt"
                if not path.exists():
                    trial = fit_control(train, mode, seed)
                    rows = []
                    for split, part in (("val", valid), ("test", test)):
                        meta = dict(dataset=d, seed=seed, mode=mode, split=split,
                                    params=sum(v.numel() for v in trial.parameters()))
                        p.evaluate(Scorer(trial, net, part, meta, rows), part, seed)
                    tmp = path.with_suffix(".tmp")
                    torch.save(dict(source=version, reference=key, rows=rows,
                                    state=trial.state_dict()), tmp)
                    tmp.replace(path)
                item = torch.load(path, weights_only=True, map_location="cpu")
                assert item["source"] == version and item["reference"] == key
                assert len(item["rows"]) == 16
                assert all((r["dataset"], r["seed"], r["mode"]) == (d, seed, mode)
                           for r in item["rows"])
                results.extend(item["rows"])
                print(len(results)//16, d, seed, mode, flush=True)
    assert len(results) == len(p.SETS)*len(extra)*len(MODES)*2*len(p.CONDITIONS)
    save("replication.csv", results)
    (ROOT / "replication_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
