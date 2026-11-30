"""Run paired, fixed-protocol RUA-RIB experiments on six cached datasets."""
from argparse import ArgumentParser
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter
import json

from main import Settings, atomic_json, digest_cache, evaluation_plan, synchronize, torch

from filelock import FileLock
import numpy as np
from scipy.stats import t
from baselines import Baseline
from data import BENCHMARKS, condition, load_data
from metrics import detection, regression, summarize
from model import EPS, HCRDRIB, classification_loss, jsd
from rua_rib import ABLATIONS, RUARIB, alignment_kl

ROOT = Path(__file__).resolve().parent
DATASETS = ('cmu_mosi', 'ch_sims', 'meld_small', 'iemocap', 'pad_ufes20', 'uci_har')
BASELINES = ('late', 'concat', 'gate', 'tmc', 'etmc', 'qmf', 'mmdynamics')
METHODS = (*ABLATIONS, 'ec_rib_v2', *BASELINES)
SEEDS = (11, 22, 33)
PRIMARY = ('clean', 'gaussian_0.9', 'unseen_dropout_0.5', 'random_missing_0.8', 'conflict')
METRICS = ('accuracy', 'macro_f1', 'weighted_f1', 'nll', 'brier', 'ece15', 'maxprob_aurc',
           'error_auroc', 'conflict_auroc', 'O_mae', 'A_mae', 'C_mae',
           'utility_order', 'utility_spearman', 'utility_kl', 'useful_underweighted')
PROTOCOL = 'rua-rib-unit-v1'


def training_view(clean, observed, rng):
    device = observed.device
    levels = observed.new_tensor([0, 0.2, 0.5, 0.9], dtype=torch.float32)
    keep = observed & (torch.rand(observed.shape, device=device, generator=rng) >= 0.15)
    pick = torch.rand(observed.shape, device=device, generator=rng).masked_fill(~observed, -1).argmax(1)
    keep = keep | ((~keep.any(1, keepdim=True)) &
                   (torch.arange(keep.shape[1], device=device) == pick[:, None]))
    severity = levels[torch.randint(len(levels), keep.shape, device=device, generator=rng)] * keep
    noisy = [v + severity[:, i, None] * torch.randn(v.shape, device=device, generator=rng)
             for i, v in enumerate(clean)]
    return noisy, keep, severity


def v2_loss(out, targets, evidence):
    errors, rates, active = [], [], []
    for task, (value, target, delta, kl, mask) in enumerate(zip(
            out['pred_risk'], targets, evidence, out['kl'], out['masks'])):
        count = mask.sum().clamp_min(1)
        error = ((value - target) / (2 if task == 1 else 1)).square()
        errors.append((error * (1 + delta) * mask).sum() / count)
        rates.append((kl / (1 + delta) * mask).sum() / count)
        active.append(mask.any())
    valid = torch.stack(active)
    n = valid.sum().clamp_min(1)
    risk = torch.stack(errors).masked_fill(~valid, -torch.inf).logsumexp(0) - n.log()
    return risk + Settings().beta * torch.stack(rates).sum() / n, torch.stack(rates).sum() / n


def fit(model, train, method, settings, seed, device, use_graph):
    clean, original, labels = train
    clean = [x.to(device) for x in clean]
    original, labels = original.to(device), labels.to(device)
    perturbed = [torch.empty_like(x) for x in clean]
    available = torch.empty_like(original)
    severity = torch.empty_like(original, dtype=torch.float32)
    baseline = method in BASELINES
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay,
                                  fused=device.type == 'cuda', capturable=use_graph)
    augment = torch.Generator(device=device)
    permutation = torch.Generator(device=device)
    shuffle = torch.Generator(device=device).manual_seed(seed + 831)
    phases = [('clean', settings.clean_epochs), ('risk', settings.risk_epochs), ('joint', settings.joint_epochs)]
    logs = []
    class_epoch = torch.zeros((), device=device)
    for phase, epochs in phases:
        if baseline and phase == 'risk':
            continue
        if not baseline:
            for part in (model.adapters, model.identity, model.shared, model.semantic, model.classifier):
                part.requires_grad_(phase != 'risk')
        offset = {'clean': 351, 'risk': 512, 'joint': 1351}[phase]
        permutation.manual_seed(seed + offset)
        augment.manual_seed(seed + offset + 361)
        rows_buffer = torch.zeros(settings.batch, dtype=torch.long, device=device)
        totals = torch.zeros(5, device=device)

        def step(rows):
            x = [v.index_select(0, rows) for v in (clean if phase == 'clean' else perturbed)]
            mask = (original if phase == 'clean' else available).index_select(0, rows)
            y = labels.index_select(0, rows)
            zero = totals.new_zeros(())
            ib, rate, rua = zero, zero, zero
            if baseline:
                out = model(x, mask)
                task = model.loss(out, y, mask, rows, class_epoch)
            else:
                out = model(x, mask, uniform=phase == 'clean')
                task = zero if phase == 'risk' else classification_loss(out, y, mask)
                if phase != 'clean':
                    targets, evidence = model.references([v.index_select(0, rows) for v in clean], out,
                                                         severity.index_select(0, rows))
                    if method == 'ec_rib_v2':
                        ib, rate = v2_loss(out, targets, evidence)
                    else:
                        ib, rate = model.ib_loss(out, targets, evidence, shuffle)
                        if phase == 'joint' and method not in {'fixed_ib_uniform', 'ec_rib_csf'}:
                            rua = model.alignment_loss(out, mask, y, shuffle)
            loss = task + ib + rua
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals.add_(torch.stack((loss, task, ib, rate, rua)).detach() * len(rows))

        graph = None
        warm_steps = 0
        for epoch in range(epochs):
            model.train()
            if phase != 'clean':
                x, mask, strength = training_view(clean, original, augment)
                for dst, src in zip(perturbed, x):
                    dst.copy_(src)
                available.copy_(mask)
                severity.copy_(strength)
            totals.zero_()
            ordering = torch.randperm(len(labels), device=device, generator=permutation)
            for rows in ordering.split(settings.batch):
                if not use_graph or len(rows) != settings.batch or warm_steps < 3:
                    step(rows)
                    warm_steps += 1
                    continue
                rows_buffer.copy_(rows)
                if graph is None:
                    graph = torch.cuda.CUDAGraph()
                    if method in {'shuffled_evidence_rua', 'shuffled_utility_rua'}:
                        graph.register_generator_state(shuffle)
                    with torch.cuda.graph(graph):
                        step(rows_buffer)
                graph.replay()
            losses = (totals / len(labels)).tolist()
            if not np.isfinite(losses).all():
                raise FloatingPointError(f'{method} {phase} epoch {epoch + 1}: {losses}')
            if phase != 'risk':
                class_epoch.add_(1)
            logs.append(dict(zip(('total', 'classification', 'ib', 'kl', 'rua'), losses),
                             phase=phase, epoch=epoch + 1))
        del graph
    return logs


def prepared_cases(dataset, split, smoke):
    return [(tag, kind, condition(split, kind, argument))
            for tag, kind, argument in evaluation_plan(BENCHMARKS[dataset], quick=smoke)]


def arrays(batches):
    return torch.cat(batches).numpy()


@torch.inference_mode()
def evaluate(model, test, cases, device, reference, timings):
    clean, _, labels = test
    results = {}
    for tag, kind, (inputs, mask, strength, swaps, cross) in cases:
        rows_valid = mask.any(1).nonzero().flatten()
        if not len(rows_valid):
            continue
        measures = {}
        p, score, weights, conflict = [], [], [], []
        risk_pred, risk_ref, risk_mask = [[], [], []], [[], [], []], [[], [], []]
        utility, utility_target = [], []
        for rows in rows_valid.split(1024):
            x = [v[rows].to(device) for v in inputs]
            m, y = mask[rows].to(device), labels[rows].to(device)
            out = model(x, m)
            p.append(out['p'].cpu())
            score.append(out['score'].cpu())
            weights.append(out['alpha'].cpu())
            if kind == 'conflict':
                left, right = torch.triu_indices(m.shape[1], m.shape[1], offset=1, device=device)
                conflict.append(out.get('r_c', jsd(out['single'][:, left], out['single'][:, right])).cpu())
            if isinstance(model, HCRDRIB) and kind != 'conflict':
                targets, _ = model.references([v[rows].to(device) for v in clean], out, strength[rows].to(device))
                for task in range(3):
                    risk_pred[task].append(out['pred_risk'][task].cpu())
                    risk_ref[task].append(targets[task].cpu())
                    risk_mask[task].append(out['masks'][task].cpu())
            if reference is not None:
                ref_out = reference(x, m, uniform=True)
                signed, target = reference.utility(ref_out, m, y)
                utility.append(signed.cpu())
                utility_target.append(target.cpu())
        y = labels[rows_valid].numpy()
        alpha = arrays(weights)
        probabilities = arrays(p)
        valid_mask = mask[rows_valid].numpy()
        measures.update(summarize(y, probabilities, arrays(score))[0])
        measures['sample_fraction'] = len(y) / len(labels)
        if isinstance(model, HCRDRIB) and kind != 'conflict':
            for task, name in enumerate('OAC'):
                valid = arrays(risk_mask[task])
                target, pred = arrays(risk_ref[task])[valid], arrays(risk_pred[task])[valid]
                measures.update({f'{name}_{k}': v for k, v in regression(target, pred).items()})
                measures[f'{name}_rmse'] = float(np.sqrt(np.mean((target - pred) ** 2))) if valid.any() else None
        if kind == 'conflict':
            swapped, shifted = swaps[rows_valid].numpy(), cross[rows_valid].numpy()
            left, right = np.triu_indices(valid_mask.shape[1], 1)
            involved = valid_mask[:, left] & valid_mask[:, right] & (swapped[:, left] | swapped[:, right])
            tags = np.broadcast_to(shifted[:, None], involved.shape)[involved]
            measures.update({f'conflict_{key}': value for key, value in
                             detection(tags, arrays(conflict)[involved]).items()})
            for key, select in [('same', ~shifted), ('cross', shifted)]:
                eligible = select & swapped.any(1)
                measures[f'swap_{key}_accuracy'] = float((probabilities.argmax(1)[eligible] == y[eligible]).mean()) if eligible.any() else None
        if reference is not None:
            signed, target = arrays(utility), arrays(utility_target)
            multi = valid_mask.sum(1) >= 2
            left, right = np.triu_indices(alpha.shape[1], 1)
            pair = valid_mask[:, left] & valid_mask[:, right]
            actual, predicted = (signed[:, left] - signed[:, right]), (alpha[:, left] - alpha[:, right])
            eligible = pair & (np.abs(actual) > EPS)
            order = np.sign(actual[eligible]) * np.sign(predicted[eligible])
            useful = multi[:, None] & valid_mask & (signed > EPS)
            measures['utility_order'] = float((0.5 + 0.5 * order).mean()) if len(order) else None
            measures['utility_spearman'] = regression(signed[multi[:, None] & valid_mask],
                                                      alpha[multi[:, None] & valid_mask])['spearman']
            measures['utility_kl'] = float(alignment_kl(torch.from_numpy(target[multi]),
                                                        torch.from_numpy(alpha[multi])).mean()) if multi.any() else None
            uniform = 1 / valid_mask.sum(1, keepdims=True)
            measures['useful_underweighted'] = float((alpha[useful] < np.broadcast_to(uniform, alpha.shape)[useful] - EPS).mean()) if useful.any() else None
        results[tag] = measures
    sample_x = [x[:128].to(device) for x in clean]
    sample_m = test[1][:128].to(device)
    for _ in range(3):
        model(sample_x, sample_m)
    synchronize(device)
    start = perf_counter()
    for _ in range(20):
        model(sample_x, sample_m)
    synchronize(device)
    timings['forward_ms_per_sample'] = 1000 * (perf_counter() - start) / (20 * len(sample_m))
    return results


def common_reference(data, dims, classes, settings, seed, device, graph):
    torch.manual_seed(seed)
    model = RUARIB(dims, classes, 'rua_rib', settings.width, settings.latent).to(device)
    fit(model, data['train'], 'rua_rib', replace(settings, risk_epochs=0, joint_epochs=0), seed, device, graph)
    return model.eval()


def run_cell(dataset, data, classes, method, seed, settings, device, graph, cases, reference, context, path):
    torch.manual_seed(seed)
    dims = [x.shape[1] for x in data['train'][0]]
    if method in BASELINES:
        model = Baseline(dims, classes, method, len(data['train'][2]), settings.width)
    elif method == 'ec_rib_v2':
        model = HCRDRIB(dims, classes, 'full', settings.width, settings.latent)
    else:
        model = RUARIB(dims, classes, method, settings.width, settings.latent)
    model = model.to(device)
    synchronize(device)
    started = perf_counter()
    logs = fit(model, data['train'], method, settings, seed, device, graph)
    synchronize(device)
    timing = {'train_seconds': perf_counter() - started}
    scores = evaluate(model.eval(), data['test'], cases, device, reference, timing)
    result = dict(context=context, dataset=dataset, method=method, seed=seed, test=scores, train=logs,
                  params=sum(p.numel() for p in model.parameters()), **timing)
    atomic_json(path, result)
    return result


def parse_args(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/features')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--eager', action='store_true', help='Disable CUDA Graph execution.')
    parser.add_argument('--smoke', action='store_true', help='Quick verification, using a separate result directory.')
    parser.add_argument('--summarize', action='store_true', help='Only regenerate tables from completed results.')
    return parser.parse_args(argv)


def main(argv=None):
    from summarize_rua_rib import export
    args = parse_args(argv)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    graph = device.type == 'cuda' and not args.eager
    torch.set_num_threads(2)
    datasets = DATASETS[:1] if args.smoke else DATASETS
    seeds = SEEDS[:1] if args.smoke else SEEDS
    settings = Settings(beta=1, gamma=1)
    if args.smoke:
        settings = replace(settings, clean_epochs=1, risk_epochs=1, joint_epochs=1)
    out = args.out or ROOT / 'runs' / ('rua_rib_smoke' if args.smoke else 'rua_rib')
    out.mkdir(parents=True, exist_ok=True)
    fingerprints = {name: digest_cache(args.data, name) for name in datasets}
    names = ('validate_rua_rib.py', 'rua_rib.py', 'model.py', 'data.py', 'metrics.py', 'baselines.py')
    implementation = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    context = dict(protocol=PROTOCOL, datasets=fingerprints, settings=asdict(settings), code=implementation,
                   hardware=torch.cuda.get_device_name(device) if graph or device.type == 'cuda' else 'cpu',
                   torch=str(torch.__version__), graph=graph)
    total = len(datasets) * len(seeds) * len(METHODS)
    reports = []
    with FileLock(out / '.lock', timeout=0):
        print(f'{PROTOCOL} | {device} | graph={graph} | {total} model fits | {out}', flush=True)
        for dataset in datasets:
            data = classes = cases = reference = None
            for seed in seeds:
                reference = None
                for method in METHODS:
                    path = out / dataset / method / f'{seed}.json'
                    if path.is_file():
                        report = json.loads(path.read_text(encoding='utf-8'))
                        if report['context'] != context:
                            raise ValueError(f'Run settings, feature digests or implementation changed for {path}. Use a new --out.')
                    elif args.summarize:
                        continue
                    else:
                        if data is None:
                            data, classes = load_data(args.data, dataset)
                            cases = prepared_cases(dataset, data['test'], args.smoke)
                        if reference is None:
                            reference = common_reference(data, [x.shape[1] for x in data['train'][0]],
                                                         classes, settings, seed, device, graph)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        report = run_cell(dataset, data, classes, method, seed, settings, device, graph,
                                          cases, reference, context, path)
                    reports.append(report)
                    print(f'[{len(reports)}/{total}] {dataset} / {method} / {seed}: '
                          f'clean ACC={report["test"]["clean"]["accuracy"]:.4f}, '
                          f'train {report["train_seconds"]:.1f}s', flush=True)
        export(reports, out, PRIMARY, METRICS)
        if len(reports) == total:
            atomic_json(out / 'COMPLETE.json', dict(models=total, protocol=PROTOCOL, datasets=list(datasets),
                                                   seeds=list(seeds), methods=list(METHODS)))


if __name__ == '__main__':
    main()
