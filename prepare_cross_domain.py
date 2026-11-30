"""Create frozen-feature caches for BHM, PAD-UFES-20, and UCI HAR."""
from argparse import ArgumentParser
from contextlib import contextmanager, nullcontext
from csv import DictReader
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, is_zipfile
import hashlib
import unicodedata

import main
import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dct
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder

from data import load_data
from prepare import VisionEncoder, atomic_cache


ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data/raw'
FEATURES = ROOT / 'data/features'
SPLIT_SEED = 20261125
HAR_LABELS = ['walking', 'walking_upstairs', 'walking_downstairs', 'sitting', 'standing', 'laying']
PAD_LABELS = ['ACK', 'BCC', 'MEL', 'NEV', 'SCC', 'SEK']


def save(name, splits, labels, description):
    out = FEATURES / name
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split, (views, y, ids, groups, mask) in splits.items():
        atomic_cache(out / f'{split}.npz', views, mask, y, ids, groups)
        counts[split] = dict(n=len(y), groups=len(set(groups)),
                             class_counts=np.bincount(y, minlength=len(labels)).tolist(),
                             observed=mask.sum(0).tolist())
    load_data(FEATURES, name)
    main.atomic_json(out / 'provenance.json', dict(labels=labels, splits=counts,
                                                 protocol=description, split_seed=SPLIT_SEED))
    print(name, counts, flush=True)


@contextmanager
def har_archive(path):
    with ZipFile(path) as outer:
        nested = [n for n in outer.namelist() if n.lower().endswith('uci har dataset.zip')]
        if nested:
            with ZipFile(BytesIO(outer.read(nested[0]))) as inner:
                yield inner
        else:
            yield outer


def har_features(signal):
    """Fixed low-frequency coefficients plus whole-window and difference statistics."""
    spectrum = np.abs(np.fft.rfft(signal, axis=1))[:, 1:17]
    coefficients = dct(signal, axis=1, norm='ortho')[:, :32]
    mean = signal.mean(1)
    spread = signal.std(1)
    change = np.diff(signal, axis=1).std(1)
    stats = np.concatenate((mean, spread, change, signal.min(1), signal.max(1)), axis=1)
    return np.concatenate((coefficients.reshape(len(signal), -1),
                           spectrum.reshape(len(signal), -1), stats), axis=1).astype(np.float32)


def har():
    name = 'uci_har'
    raw = RAW / name
    source = raw / 'uci-raw.zip'
    if not is_zipfile(source):
        raise FileNotFoundError('A complete UCI HAR archive with Inertial Signals is required.')
    arrays = {}
    with har_archive(source) as archive:
        mirrored = any(n.startswith('datasciencecoursera-master/') for n in archive.namelist())
        def array(suffix, dtype=np.float32):
            candidates = [n for n in archive.namelist() if n.endswith('/' + suffix) or n == suffix]
            if len(candidates) != 1:
                raise ValueError(f'Expected one archive entry for {suffix}; found {len(candidates)}.')
            member = candidates[0]
            with archive.open(member) as stream:
                return np.loadtxt(stream, dtype=dtype)

        for split in ('train', 'test'):
            y = array(f'{split}/y_{split}.txt', np.int64) - 1
            groups = array(f'{split}/subject_{split}.txt', np.int64)
            views = []
            for sensors in (('total_acc', 'body_acc'), ('body_gyro',)):
                axes = [array(f'{split}/Inertial Signals/{sensor}_{axis}_{split}.txt')
                        for sensor in sensors for axis in 'xyz']
                views.append(har_features(np.stack(axes, axis=-1)))
            ids = np.array([f'{split}:{i}' for i in range(len(y))])
            arrays[split] = (views, y, ids, groups)
    views, y, ids, groups = arrays['train']
    if len(y) != 7352 or len(arrays['test'][1]) != 2947 or len(set(groups) | set(arrays['test'][3])) != 30:
        raise ValueError('UCI HAR archive does not match the official windows and participants.')
    grouped = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
    ti, vi = next(grouped.split(y, y, groups))
    selections = {'train': (arrays['train'], ti), 'val': (arrays['train'], vi),
                  'test': (arrays['test'], slice(None))}
    splits = {split: ([x[index] for x in xviews], target[index], row_ids[index], people[index],
                      np.ones((len(target[index]), 2), dtype=bool))
              for split, ((xviews, target, row_ids, people), index) in selections.items()}
    save(name, splits, HAR_LABELS, dict(source=source.name,
        url='https://doi.org/10.24432/C54S4K',
        mirror='https://github.com/LuyiTian/datasciencecoursera' if mirrored else None,
        inputs='total and body accelerometer vs gyroscope; 128-point windows, fixed DCT, FFT and statistics',
        split='official test subjects; first fixed stratified group fold for validation from official training'))


def vision_features(images, count, device):
    encoder = VisionEncoder(device, checkpoint=RAW / 'encoder/resnet18-f37072fd.pth')
    chunks = []
    batch = []
    for raw_image in images:
        with Image.open(BytesIO(raw_image)) as picture:
            image = ImageOps.exif_transpose(picture).convert('RGB')
        batch.append([image])
        if len(batch) == 32:
            chunks.append(encoder.encode(batch)[0])
            batch.clear()
            done = sum(len(x) for x in chunks)
            if done % 512 == 0:
                print(f'Image embeddings {done}/{count}', flush=True)
    if batch:
        chunks.append(encoder.encode(batch)[0])
    result = np.concatenate(chunks)
    if len(result) != count:
        raise ValueError(f'Expected {count} images, got {len(result)}')
    return result


def bhm(device):
    raw = RAW / 'bhm'
    records = []
    for split in ('train', 'valid', 'test'):
        with (raw / f'{split}-task1.csv').open(encoding='utf-8-sig', newline='') as handle:
            for row in DictReader(handle):
                records.append((split, row['image_name'].strip(),
                                unicodedata.normalize('NFC', row['Captions'] or '').strip(),
                                {'non-hate': 0, 'hate': 1}[row['Labels'].strip().lower()]))
    source_split, ids, strings, labels = map(np.array, zip(*records))
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate BHM image_name in the published Task 1 CSVs.')
    groups, vision = bhm_vision(raw, ids, device)
    seen = set()
    retained = {}
    for key in ('test', 'valid', 'train'):
        membership = source_split == key
        keep = membership & ~np.isin(groups, tuple(seen))
        retained[key] = keep
        seen.update(groups[keep])
    train = retained['train']
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), min_df=2,
                                 max_features=40000, sublinear_tf=True)
    matrix = vectorizer.fit_transform(strings[train])
    reducer = TruncatedSVD(256, random_state=11).fit(matrix)
    text = reducer.transform(vectorizer.transform(strings)).astype(np.float32)
    splits = {}
    for k, source in [('train', 'train'), ('val', 'valid'), ('test', 'test')]:
        i = retained[source]
        splits[k] = ([vision[i], text[i]], labels[i], ids[i], groups[i],
                     np.column_stack((np.ones(i.sum(), dtype=bool), strings[i] != '')))
    save('bhm', splits, ['non-hate', 'hate'], dict(
        url='https://huggingface.co/datasets/Eftekhar/BHM-Bengali-Hateful-Memes',
        task='published Task 1 binary classification',
        inputs='ImageNet ResNet-18 and train-fitted Unicode character TF-IDF/SVD',
        split='published Task 1 memberships; exact content duplicates retained in test before validation before train',
        excluded_duplicates={key: int((source_split == key).sum() - keep.sum()) for key, keep in retained.items()}))


def bhm_vision(raw, ids, device):
    path = raw / 'bhm-author.zip'
    manager = ZipFile(path) if is_zipfile(path) else nullcontext()
    with manager as archive:
        archived = {}
        if archive:
            for member in archive.namelist():
                name = PurePosixPath(member).name
                if not member.startswith('__MACOSX/') and not name.startswith('._'):
                    archived.setdefault(name, member)
        hashes = []

        def images():
            for image_id in ids:
                filename = PurePosixPath(image_id).name
                downloaded = raw / 'Memes' / filename
                if downloaded.is_file():
                    contents = downloaded.read_bytes()
                elif filename in archived:
                    contents = archive.read(archived[filename])
                else:
                    raise FileNotFoundError(f'No BHM image for {filename}')
                hashes.append(hashlib.sha256(contents).hexdigest())
                yield contents

        vision = vision_features(images(), len(ids), device)
    return np.asarray(hashes), vision


def clinical_features(records, train):
    # Use only fields available before diagnosis. Keep biopsy status, IDs and labels out.
    categorical = ('region', 'gender', 'fitspatrick')
    numeric = ('age', 'diameter_1', 'diameter_2')
    categories = np.array([[str(r.get(key) or 'missing').strip().lower() for key in categorical]
                           for r in records])
    encoding = OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32).fit(categories[train])
    def number(value):
        try:
            return float(str(value).replace(',', '.'))
        except ValueError:
            return np.nan
    raw = np.array([[number(row.get(key)) for key in numeric] for row in records], dtype=np.float32)
    absent = ~np.isfinite(raw)
    medians = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0
                        for col in raw[train].T], dtype=np.float32)
    return np.column_stack((np.where(absent, medians, raw), absent, encoding.transform(categories)))


def pad(device):
    import sys
    dependency_path = ROOT / '.cache/cross_domain_dependencies'
    if dependency_path.is_dir():
        sys.path.append(str(dependency_path))
    from pyarrow.parquet import ParquetFile

    raw = RAW / 'pad_ufes20'
    sources = sorted(raw.glob('train-*-of-00008.parquet'))
    if len(sources) != 8:
        raise FileNotFoundError('Eight complete PAD-UFES-20 parquet shards are required.')
    metadata = ['image_id', 'patient_id', 'diagnostic', 'age', 'region', 'gender',
                'fitspatrick', 'diameter_1', 'diameter_2']
    files = [ParquetFile(source) for source in sources]
    rows = [r for source in files for r in source.read(columns=metadata).to_pylist()]
    ids = np.array([r['image_id'] for r in rows])
    people = np.array([r['patient_id'] for r in rows])
    y = np.array([PAD_LABELS.index(r['diagnostic']) for r in rows])
    if len(rows) != 2298 or len(set(people)) != 1373 or len(set(ids)) != len(ids) or not all(people):
        raise ValueError('Unexpected PAD-UFES-20 image or patient counts.')
    grouped = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
    folds = [hold for _, hold in grouped.split(y, y, people)]
    selections = dict(train=np.sort(np.concatenate(folds[:3])), val=folds[3], test=folds[4])
    def images():
        for source in files:
            for batch in source.iter_batches(batch_size=12, columns=['image']):
                for record in batch.to_pylist():
                    yield record['image']['bytes']
    vision = vision_features(images(), len(ids), device)
    clinical = clinical_features(rows, selections['train'])
    splits = {split: ([vision[i], clinical[i]], y[i], ids[i], people[i],
                      np.ones((len(i), 2), dtype=bool)) for split, i in selections.items()}
    save('pad_ufes20', splits, PAD_LABELS, dict(
        url='https://data.mendeley.com/datasets/zr7vgbcyr2/1',
        inputs='ImageNet ResNet-18; age, region, gender, Fitzpatrick skin type and lesion diameters',
        split='fixed stratified five folds grouped by patient ID; three train, one validation, one test'))


def cli():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=('bhm', 'pad_ufes20', 'uci_har'))
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    main.torch.set_num_threads(min(4, main.torch.get_num_threads()))
    if args.dataset == 'uci_har':
        har()
    else:
        (bhm if args.dataset == 'bhm' else pad)(args.device)


if __name__ == '__main__':
    cli()
