"""Download public cross-domain data into the local project."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from csv import DictReader
from hashlib import file_digest, sha256
from pathlib import Path
from time import sleep
from urllib.parse import quote
from zipfile import is_zipfile

import requests


ROOT = Path(__file__).resolve().parent / 'data/raw'
BHM = 'datasets/Eftekhar/BHM-Bengali-Hateful-Memes'
PAD = 'datasets/chehablab/PAD-UFES-20'
HF = 'https://huggingface.co'
PAD_SIZES = (447454237, 639796581, 443614392, 385844439,
             500684366, 441286172, 366399010, 381948070)
PAD_HASHES = (
    '770091eb9f235ddaf8025a3f865dce7c34fc10e137b2ce4fb5a2fb799cefbc4d',
    '1a780d96fb16f6003c2acc8f971ca8c94fd62418c959f57f08c98df78fc3ee51',
    'e542fc91081a0b0e2400aad29b9e502be1fabcdd64a67acd98cb1c485fe7415c',
    '7bd85cae233077dd6459336d292b44ec94530c08e704c20a4c1859bd4e01fdd7',
    '20c7bec084979b86792f1faeccaca8ac76a27815c6b2995eaff9c84caba448a3',
    'cb49557a8a1b7fdb77e1c1add86250c017c2628d51efb4b37a6511b12ff21f49',
    '2298acc843ba326d8f115509a55321c46978a4e52731fbe2f9af44f71f039b52',
    '4a4d02cc7ec80bc51d297b4a1b1f258a7d0df643606258cce6378d8b9a87ae6e',
)


def fetch(url, path, *, size=None, sha_prefix=None, zipped=False):
    def valid(candidate):
        if not candidate.is_file() or not candidate.stat().st_size:
            return False
        if size is not None and candidate.stat().st_size != size:
            return False
        if zipped and not is_zipfile(candidate):
            return False
        if sha_prefix:
            with candidate.open('rb') as handle:
                return file_digest(handle, 'sha256').hexdigest().startswith(sha_prefix)
        return True

    if valid(path):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    for attempt in range(5):
        try:
            offset = part.stat().st_size if part.is_file() else 0
            headers = {'Range': f'bytes={offset}-'} if offset and size is not None and offset < size else {}
            with requests.get(url, headers=headers, stream=True, timeout=(15, 45)) as response:
                response.raise_for_status()
                mode = 'wb'
                if response.status_code == 206:
                    if not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                        raise ValueError('Unexpected content range')
                    mode = 'ab'
                part_bytes = response.headers.get('Content-Length')
                with part.open(mode) as handle:
                    for block in response.iter_content(256 * 1024):
                        handle.write(block)
                if part_bytes and part.stat().st_size != int(part_bytes) + (offset if mode == 'ab' else 0):
                    raise ValueError('Incomplete HTTP body')
            if not valid(part):
                raise ValueError('Downloaded file failed size, hash or archive verification')
            part.replace(path)
            return
        except (OSError, ValueError) as error:
            status = error.response.status_code if isinstance(error, requests.HTTPError) else None
            if attempt in (0, 4):
                print(f'{path.name}: {type(error).__name__} {status or ""}', flush=True)
            if attempt == 4 or status in (401, 403, 404):
                raise
            sleep(min(12, 2 ** attempt))


def download_bhm(base, workers, metadata_only):
    directory = ROOT / 'bhm'
    images = set()
    for split in ('train', 'valid', 'test'):
        filename = f'{split}-task1.csv'
        path = directory / filename
        fetch(f'{base}/{BHM}/resolve/main/data/{filename}', path)
        with path.open(encoding='utf-8-sig', newline='') as handle:
            reader = DictReader(handle)
            if not {'image_name', 'Captions', 'Labels'}.issubset(reader.fieldnames or ()):
                raise ValueError('BHM CSV has an unexpected schema.')
            images.update(row['image_name'].strip() for row in reader)
    print(f'BHM: {len(images)} distinct Task 1 images', flush=True)
    if metadata_only:
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = []
        for name in sorted(images):
            if Path(name).name != name or name in ('.', '..'):
                raise ValueError(f'Invalid image filename: {name}')
            futures.append(pool.submit(fetch, f'{base}/{BHM}/resolve/main/Memes/{quote(name)}',
                                       directory / 'Memes' / name))
        for done, future in enumerate(as_completed(futures), 1):
            future.result()
            if done % 250 == 0 or done == len(futures):
                print(f'BHM images {done}/{len(futures)}', flush=True)


def download_pad(base):
    directory = ROOT / 'pad_ufes20'
    with ThreadPoolExecutor(max_workers=len(PAD_SIZES)) as pool:
        futures = []
        for i, (size, sha) in enumerate(zip(PAD_SIZES, PAD_HASHES)):
            name = f'train-{i:05d}-of-00008.parquet'
            futures.append(pool.submit(download_ranges, f'{base}/{PAD}/resolve/main/data/{name}?download=true',
                                       directory / name, size, 4, sha=sha))
        for i, future in enumerate(as_completed(futures), 1):
            future.result()
            print(f'PAD-UFES-20 shards {i}/8', flush=True)


def download_bhm_archive(workers):
    url = ('https://drive.usercontent.google.com/download'
           '?id=1uftdZXcf00X2MQVb8UUcRMaIor7Pfd1w&export=download&confirm=t')
    download_ranges(url, ROOT / 'bhm/bhm-author.zip', 1014324004, workers, zipped=True)


def download_ranges(url, target, size, workers, *, sha=None, zipped=False):
    def verified(path):
        if not path.is_file() or path.stat().st_size != size:
            return False
        if sha is not None:
            with path.open('rb') as handle:
                return file_digest(handle, 'sha256').hexdigest() == sha
        return not zipped or is_zipfile(path)

    if verified(target):
        return
    prefix_path = target.with_name(target.name + '.part')
    offset = prefix_path.stat().st_size if prefix_path.exists() else 0
    if offset >= size:
        if verified(prefix_path):
            prefix_path.replace(target)
            return
        offset = 0
    step = 32 * 1024**2
    count = (size - offset + step - 1) // step
    directory = (target.parent / 'archive_parts' if zipped else target.with_suffix('.parts'))
    directory.mkdir(parents=True, exist_ok=True)

    def part(number):
        first = offset + number * step
        stop = min(first + step, size)
        path = directory / f'{first:012d}' if offset or not zipped else directory / f'{number:03d}'
        for attempt in range(6):
            done = path.stat().st_size if path.exists() else 0
            if done == stop - first:
                return path
            start = first + done
            try:
                request = {'Range': f'bytes={start}-{stop - 1}'}
                with requests.get(url, headers=request, stream=True, timeout=(15, 45)) as response:
                    response.raise_for_status()
                    expected = f'bytes {start}-{stop - 1}/{size}'
                    if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                        raise ValueError(f'Unexpected HTTP range for part {number}')
                    with path.open('ab') as handle:
                        for chunk in response.iter_content(512 * 1024):
                            handle.write(chunk)
                if path.stat().st_size != stop - first:
                    raise ValueError(f'Incomplete archive part {number}')
                return path
            except (OSError, ValueError):
                if attempt == 5:
                    raise
                sleep(2 + attempt)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(part, i) for i in range(count)]
        for progress, future in enumerate(as_completed(futures), 1):
            future.result()
            print(f'{target.name} parts {progress}/{count}', flush=True)
    combined = target.with_suffix('.assembling')
    digest = sha256()
    with combined.open('wb') as stream:
        paths = ([prefix_path] if offset else []) + [future.result() for future in futures]
        for path in paths:
            with path.open('rb') as chunk:
                while data := chunk.read(1024 * 1024):
                    stream.write(data)
                    digest.update(data)
    if combined.stat().st_size != size or (zipped and not is_zipfile(combined)):
        raise ValueError(f'{target.name} failed validation.')
    if sha is not None and digest.hexdigest() != sha:
        raise ValueError(f'{target.name} failed the published SHA-256 check.')
    combined.replace(target)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=('bhm', 'bhm-archive', 'pad_ufes20', 'uci_har', 'encoder'))
    parser.add_argument('--hf-base', default=HF)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--url', help='Override the archive or weights URL.')
    parser.add_argument('--metadata-only', action='store_true', help='Fetch just the BHM Task 1 CSV files.')
    args = parser.parse_args()
    if args.dataset == 'bhm':
        download_bhm(args.hf_base, args.workers, args.metadata_only)
    elif args.dataset == 'bhm-archive':
        download_bhm_archive(args.workers)
    elif args.dataset == 'pad_ufes20':
        download_pad(args.hf_base)
    elif args.dataset == 'uci_har':
        fetch(args.url or 'https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip',
              ROOT / 'uci_har/uci-raw.zip', zipped=True)
    else:
        fetch(args.url or 'https://download.pytorch.org/models/resnet18-f37072fd.pth',
              ROOT / 'encoder/resnet18-f37072fd.pth', size=46830571, sha_prefix='f37072fd')


if __name__ == '__main__':
    main()
