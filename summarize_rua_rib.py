"""Export per-seed, grouped and paired fixed-protocol result tables."""
from csv import DictWriter
from itertools import product

import numpy as np
from scipy.stats import t


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as output:
        writer = DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def paired(key, differences):
    values = np.asarray(differences, dtype=float)
    mean, n = float(values.mean()), len(values)
    half = float(t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n)) if n > 1 else None
    null = np.array(list(product((-1, 1), repeat=n))) @ values / n
    return key | {'n': n, 'difference': mean, 'ci95_low': mean - half if half is not None else None,
                  'ci95_high': mean + half if half is not None else None,
                  'p_signflip': float((np.abs(null) >= abs(mean) - 1e-12).mean())}


def export(reports, out, primary, metrics):
    rows, training, long = [], [], {}
    for report in reports:
        dataset, method, seed = (report[k] for k in ('dataset', 'method', 'seed'))
        identity = dict(dataset=dataset, method=method, seed=seed)
        training.append(identity | {k: report[k] for k in ('params', 'train_seconds', 'forward_ms_per_sample')}
                        | {'last_kl': report['train'][-1]['kl'], 'last_rua': report['train'][-1]['rua']})
        for case, values in report['test'].items():
            rows.append(identity | {'case': case} | values)
            for metric, value in values.items():
                if value is not None:
                    long.setdefault((dataset, method, case, metric), {})[seed] = value
    write_csv(out / 'per_seed.csv', rows)
    write_csv(out / 'training.csv', training)
    summary, pairs, pooled = [], [], {}
    for (dataset, method, case, metric), values in long.items():
        result = dict(dataset=dataset, method=method, case=case, metric=metric)
        data = list(values.values())
        summary.append(result | {'n_seeds': len(data), 'mean': np.mean(data),
                                 'sd': np.std(data, ddof=1) if len(data) > 1 else None})
        if method == 'rua_rib' or case not in primary or metric not in metrics:
            continue
        full = long.get((dataset, 'rua_rib', case, metric), {})
        overlap = sorted(full.keys() & values.keys())
        if overlap:
            difference = [full[seed] - values[seed] for seed in overlap]
            pairs.append(paired(result, difference))
            pooled.setdefault((method, case, metric), []).append((dataset, float(np.mean(difference))))
    cross_dataset = []
    for (method, case, metric), values in pooled.items():
        key = dict(method=method, case=case, metric=metric)
        cross_dataset.append(paired(key, [value for _, value in values]) |
                             {'datasets': ' '.join(name for name, _ in values)})
    write_csv(out / 'summary.csv', summary)
    write_csv(out / 'paired_by_dataset.csv', pairs)
    write_csv(out / 'paired_across_datasets.csv', cross_dataset)
