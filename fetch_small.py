import json, concurrent.futures
from urllib.request import urlopen
from pathlib import Path
from download_data import CONTEXT
import download_parallel as dp

SOURCES={'cmu_mosi':('tamb2203579/CMU-MOSI','Processed/aligned_50.pkl'),
         'ch_sims':('tamb2203579/CH-SIMS','Processed/unaligned_39.pkl')}
def github(name,path):
    url='https://raw.githubusercontent.com/declare-lab/conv-emotion/master/'+path
    target=Path('data/raw')/name/Path(path).name
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        with urlopen(url,context=CONTEXT,timeout=120) as r, target.with_suffix('.part').open('wb') as f:
            while b:=r.read(1024*1024):f.write(b)
        target.with_suffix('.part').replace(target)
    print('DOWNLOADED',target,target.stat().st_size,flush=True)
def hf(name,spec):
    repo,path=spec
    with urlopen(f'https://huggingface.co/api/datasets/{repo}/tree/main/Processed',context=CONTEXT,timeout=60) as r:
        files=json.load(r)
    dp.FILES[name]=path
    dp.process(name,{'repo':repo,'files':files})
if __name__=='__main__':
    dp.CHUNK=4*1024*1024
    with concurrent.futures.ThreadPoolExecutor(4) as p:
        fs=[p.submit(hf,n,s) for n,s in SOURCES.items()]
        fs+=[p.submit(github,'meld_small','bc-LSTM-pytorch/MELD_features/MELD_features_raw.pkl'),
             p.submit(github,'iemocap','DialogueGCN/IEMOCAP_features/IEMOCAP_features.pkl')]
        for f in concurrent.futures.as_completed(fs): f.result()
