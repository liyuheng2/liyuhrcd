"""Resumable downloads, checked against Hugging Face LFS SHA-256."""
import concurrent.futures
import hashlib
import json
import ssl
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen
import certifi

ROOT = Path('data/raw')
CONTEXT = ssl.create_default_context(cafile=certifi.where())
FILES = {'upmc_food101': 'UPMC-Food-101.zip', 'n24news': 'N24News.zip',
         'meld': 'MELD.Raw.tar.gz', 'cmu_mosei': 'unaligned_50.pkl'}

def download(name, source):
    info = next(x for x in source['files'] if x['path'] == FILES[name])
    target = ROOT / name / info['path']
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + '.part')
    if target.exists():
        candidate = target
    else:
        for attempt in range(8):
            offset = part.stat().st_size if part.exists() else 0
            if offset == info['size']:
                break
            url = f"https://huggingface.co/datasets/{source['repo']}/resolve/main/{quote(info['path'])}?download=true"
            request = Request(url, headers={'Range': f'bytes={offset}-', 'User-Agent': 'ResearchDatasetDownloader/1.0'})
            try:
                with urlopen(request, context=CONTEXT, timeout=90) as response:
                    if offset and response.status != 206:
                        raise ValueError('Server did not honor resume range')
                    last = time.monotonic()
                    with part.open('ab') as f:
                        while block := response.read(1024*1024):
                            f.write(block); offset += len(block)
                            if time.monotonic() - last >= 30:
                                print(f'{name}: {offset / 1e9:.3f}/{info["size"] / 1e9:.3f} GB', flush=True)
                                last = time.monotonic()
                if part.stat().st_size != info['size']:
                    raise ValueError('Incomplete download')
                break
            except Exception as error:
                print(f'{name} attempt {attempt+1}: {error}', flush=True)
                if attempt == 7:
                    raise
                time.sleep(2)
        candidate = part
    with candidate.open('rb') as f:
        actual = hashlib.file_digest(f, 'sha256').hexdigest()
    if actual != info['lfs']['oid']:
        raise ValueError(f'SHA256 mismatch for {candidate}')
    if candidate == part:
        part.replace(target)
    target.with_suffix(target.suffix+'.verified.json').write_text(json.dumps(
        {'source': source['repo'], 'size': info['size'], 'sha256': actual}, indent=2), encoding='utf-8')
    print(f'VERIFIED {name}: {target}', flush=True)

if __name__ == '__main__':
    inventory = json.loads((ROOT/'inventory.json').read_text(encoding='utf-8'))
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        futures = {pool.submit(download, n, inventory[n]): n for n in FILES}
        failed = []
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as error:
                failed.append(futures[future]); print('FAILED', futures[future], repr(error), flush=True)
        if failed:
            raise SystemExit('Failed: '+', '.join(failed))
