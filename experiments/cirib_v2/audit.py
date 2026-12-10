from pathlib import Path
import hashlib,os,numpy as np
lines=[]
for name in 'ch_sims cmu_mosi mintrec meld_small iemocap'.split():
    sets=[]
    for split in ('train','val','test'):
        path=Path(os.environ.get('MINT_DATA' if name=='mintrec' else 'RUA_DATA',os.environ.get('RUA_DATA','data/features')))/name/(split+'.npz')
        with np.load(path) as d:
            ids=set(d['ids'].tolist())
            assert len(ids)==len(d['y']) and not any(ids & a for a in sets)
            sets.append(ids)
            print(name,split,len(ids),len(set(d['y'].tolist())),d['mask'].shape[1])
        lines.append(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+name+'/'+path.name)
Path('features.sha256').write_text('\n'.join(lines))


