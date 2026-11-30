"""Range download with per-chunk resume and full LFS hash verification."""
import concurrent.futures
import hashlib
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import quote
from download_data import ROOT, CONTEXT, FILES

CHUNK = 32*1024*1024

def process(name, source):
    info = next(x for x in source['files'] if x['path'] == FILES[name])
    target = ROOT/name/info['path']
    chunks = target.parent/(info['path']+'.chunks')
    chunks.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{source['repo']}/resolve/main/{quote(info['path'])}?download=true"
    if target.exists() and target.with_suffix(target.suffix+'.verified.json').exists():
        print('Already verified',name,flush=True); return
    def piece(index):
        start, end = index*CHUNK, min((index+1)*CHUNK, info['size'])-1
        path = chunks/f'{index:05d}'
        for retry in range(6):
            done = path.stat().st_size if path.exists() else 0
            if done == end-start+1:
                return
            request = Request(url, headers={'Range': f'bytes={start+done}-{end}'})
            try:
                with urlopen(request, context=CONTEXT, timeout=90) as response:
                    if response.status != 206 or not response.headers.get('Content-Range','').startswith(f'bytes {start+done}-'):
                        raise ValueError('Invalid HTTP range response')
                    with path.open('ab') as f:
                        while block := response.read(1024*1024):
                            f.write(block)
                if path.stat().st_size != end-start+1:
                    raise ValueError('Incomplete chunk')
                return
            except Exception as error:
                if retry == 5: raise
                print(name, index, 'retry',str(error),flush=True)
                time.sleep(2)
    count = (info['size']+CHUNK-1)//CHUNK
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        futures = [pool.submit(piece,i) for i in range(count)]
        complete, last = 0, time.monotonic()
        for future in concurrent.futures.as_completed(futures):
            future.result(); complete += 1
            if time.monotonic()-last > 30 or complete == count:
                print(name, f'{complete}/{count} chunks',flush=True);last=time.monotonic()
    partial = target.with_suffix(target.suffix+'.assembling')
    h = hashlib.sha256()
    with partial.open('wb') as out:
        for i in range(count):
            with (chunks/f'{i:05d}').open('rb') as f:
                while block := f.read(4*1024*1024):
                    h.update(block);out.write(block)
    if h.hexdigest() != info['lfs']['oid']:
        raise ValueError(f'Checksum mismatch: {name}')
    partial.replace(target)
    target.with_suffix(target.suffix+'.verified.json').write_text(json.dumps({'sha256':h.hexdigest(),'source':source['repo'],'size':info['size']}),encoding='utf-8')
    print('VERIFIED',name,flush=True)

if __name__ == '__main__':
    inventory = json.loads((ROOT/'inventory.json').read_text(encoding='utf-8'))
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(process,n,inventory[n]) for n in FILES]
        for future in concurrent.futures.as_completed(futures):
            future.result()
