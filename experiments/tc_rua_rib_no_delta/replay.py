"""Read-only replay of the two-output delta ablation and its single-head export."""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
from statistics import fmean
import sys

import numpy as np
import torch

if __name__ != "__main__":
    raise ImportError("Run replay.py as a separate process to isolate the two model modules.")
if not __debug__:
    raise RuntimeError("Enable Python assertions")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--history", type=Path, required=True, help="Trusted recovery-IB source and checkpoints")
parser.add_argument("--legacy", type=Path, required=True, help="Archived zero-row scores and checkpoints")
args = parser.parse_args()
NEW = Path(__file__).resolve().parent
OLD = args.history.resolve()
LEGACY = args.legacy.resolve()
os.environ.setdefault("RUA_DATA", str(NEW / "data/features"))
os.environ.setdefault("MINT_DATA", os.environ["RUA_DATA"])
sys.path.insert(0, str(OLD))
import experiment as ex
from measure import flat, independent

assert Path(ex.__file__).resolve().parent == OLD
spec = importlib.util.spec_from_file_location('physical', NEW / 'model.py')
physical = importlib.util.module_from_spec(spec)
spec.loader.exec_module(physical)


def read_csv(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check_features():
    # Compare the file digests and paths, not Windows/Unix newline conventions.
    m = (OLD / 'features.sha256').read_text().splitlines()
    assert (NEW / 'features.sha256').read_text().splitlines() == m and len(m) == 18
    for d in ex.SETS:
        parent = Path(os.environ['MINT_DATA' if d == 'mintrec' else 'RUA_DATA'])
        ids = set()
        for split in ['train', 'val', 'test']:
            name = f'{d}/{split}.npz'
            assert ex.digest(parent / name) + '  ' + name in m
            with np.load(parent / name, allow_pickle=False) as data:
                current = set(data['ids'].tolist())
                assert not ids.intersection(current) and len(current) == len(data['y'])
                ids.update(current)


def count_params(net):
    return sum(x.numel() for x in net.parameters())


def summarize(rows):
    return dict(predictions=sum(x[0] for x in rows),
                prediction_changes=sum(x[1] for x in rows),
                probability_vector_changes=sum(x[2] for x in rows),
                max_abs_probability_difference=max(x[3] for x in rows),
                max_abs_weight_difference=max(x[4] for x in rows))


def difference(p, q, w, v):
    assert q.isfinite().all() and v.isfinite().all()
    assert (q.sum(1)-1).abs().max() < 1e-5
    return (len(p), int((p.argmax(1) != q.argmax(1)).sum()),
            int((p != q).any(1).sum()), (p-q).abs().max().item(),
            (w-v).abs().max().item())


class Replay:
    def __init__(self, nets, labels, d, seed, rows, expected, errors):
        self.nets = nets
        self.labels = labels
        self.d, self.seed = d, seed
        self.rows, self.expected, self.errors = rows, expected, errors
        self.index = 0

    def eval(self):
        return self

    def __call__(self, x, m):
        c = ex.CONDITIONS[self.index]
        self.index += 1
        p, _, a = self.nets['legacy'](x, m)
        assert torch.equal(a['A'], a['entropy'].clamp(0, 1) * m)
        metrics = flat(independent(p, self.labels), len(p))
        r = self.expected[self.d, self.seed, c]
        assert len(p) == int(r['n'])
        self.errors.append(max(abs(float(r['no_delta_' + k]) - v) for k, v in metrics.items()))
        for key, net in self.nets.items():
            if key == 'legacy':
                continue
            q, _, b = net(x, m)
            v = b['w']
            assert not v[m == 0].count_nonzero() and (v.sum(1)-1).abs().max() < 1e-5
            self.rows[key][self.d, self.seed, c] = difference(p, q, a['w'], v)
        return p, None, a


def main():
    check_features()
    torch.set_num_threads(2)
    expected = {(r['dataset'], int(r['seed']), r['condition']):r
                for r in read_csv(LEGACY / 'scores.csv') if r['split']=='test'}
    assert len(expected) == 288
    old_sources = ex.sources()
    # The archived script kept the full readout shape in mode repair and
    # explicitly zeroed delta. With the zero first row, tanh(0) is identical.
    original = ex.Model
    def factory(dims, k, mode, beta, gamma):
        return original(dims, k, 'repair' if mode == 'no_delta' else mode, beta, gamma)
    ex.Model = factory
    reference = {(r['dataset'], int(r['seed'])):r['sha256']
                 for r in read_csv(OLD/'manifest.csv') if r['mode']=='repair'}
    checks = {'deployed': {}, 'single_head_before_deploy': {}, 'full_repair': {}}
    if (NEW / 'training.json').is_file():
        trained = json.loads((NEW/'training.json').read_text())
        assert all(ex.digest(NEW/p)==h for p,h in trained['source'].items())
        current = {(r['dataset'],r['seed']):r['sha256'] for r in trained['runs']}
        checks['single_head_retrained'] = {}
    errors, params = [], []
    for d in ex.SETS:
        _, test, stats = ex.load(d, 'test')
        for seed in ex.SEEDS:
            path = LEGACY / 'weights' / f'{d}-no_delta-{seed}.pt'
            old, obj = ex.restore(path)
            assert (obj['mode'],obj['dataset'],obj['seed']) == ('no_delta',d,seed)
            assert (obj['epochs'],obj['classifier_epochs'],obj['beta'],obj['gamma'])==(40,35,1.,1.)
            assert obj['source'].get('study')
            assert all(obj['source'][k]==v for k,v in old_sources.items())
            assert old.read.weight.shape == (2,16)
            assert not old.read.weight[0].count_nonzero() and old.read.bias[0].item() == 0.0
            deploy, saved = physical.load_no_delta(path, ex.DEV, deploy=True)
            single, _ = physical.load_no_delta(path, ex.DEV, deploy=False)
            assert len(stats)==len(saved)
            assert all(torch.equal(a, b) for s,v in zip(stats,saved) for a,b in zip(s,v))
            assert deploy.deployed and deploy.read.weight.shape==(1,16)
            assert deploy.posterior[-1].out_features==16
            assert torch.equal(deploy.read.weight, old.read.weight[1:] - old.read.weight[1:].mean(1,True))
            params.append([count_params(z) for z in (old,single,deploy)])
            assert params[-1][0]-params[-1][1]==17 and params[-1][1]-params[-1][2]==1040
            full = OLD / 'weights' / f'{d}-repair-{seed}.pt'
            assert ex.digest(full) == reference[d,seed]
            nets = dict(legacy=old, deployed=deploy, single_head_before_deploy=single,
                        full_repair=ex.restore(full)[0])
            if 'single_head_retrained' in checks:
                new = NEW / 'weights' / path.name
                assert ex.digest(new) == current[d,seed]
                nets['single_head_retrained'] = physical.load_no_delta(new, ex.DEV, deploy=False)[0]
            ex.evaluate(Replay(nets, test[2], d, seed, checks, expected, errors), test, seed)
        print('Checked', d, len(errors),flush=True)
    assert len(errors)==288 and max(errors)<1e-4
    report = dict(reference='legacy no_delta, two outputs with first row zero',
                  datasets=ex.SETS, seeds=ex.SEEDS, conditions=ex.CONDITIONS,
                  split='test', torch=str(torch.__version__), gpu=torch.cuda.get_device_name() if ex.DEV=="cuda" else None,
                  fingerprints_verified=18, models_verified=len(params),
                  max_delta_historical_scores=max(errors),
                  parameter_means=dict(zip(['legacy','single_head','deployed'],map(fmean,zip(*params)))))
    for key, data in checks.items():
        assert data.keys()==expected.keys()
        report[key] = summarize(data.values())
        print(key, report[key], flush=True)
        report[key]['by_dataset']={d:summarize([v for k,v in data.items() if k[0]==d]) for d in ex.SETS}
        report[key]['by_condition']={c:summarize([v for k,v in data.items() if k[2]==c]) for c in ex.CONDITIONS}
    assert report["deployed"]["predictions"] == sum(int(r["n"]) for r in expected.values())
    assert report["deployed"]["max_abs_probability_difference"] < 1e-5
    (NEW/'legacy_replay.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')


if __name__ == '__main__':
    main()
