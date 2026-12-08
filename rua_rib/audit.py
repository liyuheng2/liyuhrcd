"""Validate the published aggregate JSON files without PyTorch or feature access."""
import json
import math
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
datasets = ['cmu_mosi', 'ch_sims', 'meld_small', 'iemocap']
methods = ('full uniform early prob logit entropy tmc gate qmf fixed shuffle_e '
           'no_rua shuffle_u direct no_ib coupled').split()
conditions = 'clean noise20 noise50 noise90 missing all90'.split()
seeds = [42, 43, 44]
expected = {f'{m}-{s}' for m in methods for s in seeds}
rows = {}
for ds in datasets:
    records = json.loads((root / f'{ds}.json').read_text(encoding='utf-8-sig'))
    assert set(records) == expected, ds
    for name, tests in records.items():
        assert set(tests) == set(conditions)
        single = root / 'results' / f'{ds}-{name}.json'
        if single.exists():
            assert json.loads(single.read_text()) == tests
        for condition, scores in tests.items():
            assert all(math.isfinite(x) for x in scores.values())
            assert all(0 <= scores[k] <= 1 for k in ('acc', 'f1', 'ece'))
            assert scores['nll'] >= 0
            if name.startswith('full-'):
                assert {'mae_o', 'mae_c', 'mae_dh', 'top', 'rua'} <= scores.keys()
            rows[ds, name, condition] = scores
assert len(rows) == 1152
print('Verified 192 runs and 1152 evaluations')
for m in methods:
    print(m, *[round(100 * mean(rows[d, f'{m}-{s}', c]['acc']
                                 for d in datasets for s in seeds), 3)
               for c in conditions])
