from run import *
from prior_model import Model as Old
import run as engine

class Bridge(Old):
    def ib(self,task,z,e,*scalars):
        r,_,u=super().ib(task,z,e,*scalars)
        tag=self.tasks[task].expand(*z.shape[:2],-1)
        def encode(a):
            return self.q(t.cat([a,e,tag,t.stack(scalars,-1)],-1)).chunk(2,-1)
        mu,lv=encode(z)
        mp,lp=encode(t.zeros_like(z))
        if self.mode=='E3': mp,lp=mp.roll(1,0),lp.roll(1,0)
        kl=(lp-lv+(lv-lp).exp()+(mu-mp).square()*(-lp).exp()-1).mean(-1)/2
        if task==1 and self.mode=='E6':
            r=self.head(t.cat([u,tag],-1)).squeeze(-1).sigmoid()
        return r,kl,u

if __name__=='__main__':
    dest=ROOT/'results'
    dest.mkdir(exist_ok=True)
    for name in SETS:
        parts=load(name)
        for seed in [42,43,44]:
            for mode in ['no_kl','E2','E3','E4','E5','E6','E7','prior_full','prior_fixed']:
                path=dest/f'{name}-{mode}-{seed}.json'
                if path.exists(): continue
                engine.Model=Model if mode in ('E7','no_kl') else Old if mode.startswith('prior') else Bridge
                result=run(name,parts,mode.removeprefix('prior_'),seed)
                path.write_text(json.dumps(result,allow_nan=False))

