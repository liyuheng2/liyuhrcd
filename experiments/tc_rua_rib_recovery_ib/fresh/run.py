"""Independent seeds 48 to 50. All new outputs remain under fresh/."""
import sys
sys.dont_write_bytecode = True
import csv,json,time,runpy
from pathlib import Path
import h33

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0,str(PARENT))
import experiment as ex

seeds=(48,49,50)
modes=("repair","g_prior","fixed","H33")
original=ex.Model
def factory(dims,k,mode,beta,gamma):
    assert (beta,gamma)==(1.,1.)
    if mode=="H33":
        return h33.Model(dims,k,mode)
    return original(dims,k,mode,beta,gamma)


def main():
    runpy.run_path(str(PARENT/"audit.py"))
    source=ex.sources()
    source["fresh/h33.py"]=ex.digest(HERE/"h33.py")
    source["fresh/run.py"]=ex.digest(HERE/"run.py")
    ex.Model=factory
    ex.ROOT=HERE
    for name in ["weights","results"]:
        (HERE/name).mkdir(exist_ok=True)
    rows=[]
    for d in ex.SETS:
        tr,val,stats=ex.load(d,"val")
        _,test,_=ex.load(d,"test")
        for s in seeds:
            for m in modes:
                start=time.perf_counter()
                stem=f"{d}-{m}-{s}"
                path=HERE/"weights"/(stem+".pt")
                result=HERE/"results"/(stem+".json")
                if not path.exists():
                    ex.train(d,tr,s,stats,source,m,1.,1.)
                net,obj=ex.restore(path)
                assert obj["source"]==source
                assert (obj["dataset"],obj["seed"],obj["mode"])==(d,s,m)
                assert (obj["epochs"],obj["classifier_epochs"])==(40,35)
                nparam=sum(p.numel() for p in net.parameters())
                r=dict(dataset=d,seed=s,mode=m,checkpoint=ex.digest(path),source=source,params=nparam)
                for split,part in (("val",val),("test",test)):
                    n=len(part[2])
                    scores=ex.evaluate(net,part,s)
                    r[split]=scores
                    for c,v in scores.items():
                        rows.append(dict(dataset=d,seed=s,mode=m,condition=c,n=n,split=split,
                            acc=100*round(v["acc"]*n)/n,f1=v["f1"]*100,ece=v["ece"]*100,
                            nll=v["nll"],brier=v["brier"],aurc=v["aurc"]*100,params=nparam))
                if result.exists():
                    saved=json.loads(result.read_text())
                    assert saved["checkpoint"]==r["checkpoint"]
                    assert max(abs(saved[p][c][k]-v) for p in ("val","test") for c,a in r[p].items() for k,v in a.items())<1e-5
                else:
                    result.write_text(json.dumps(r,indent=2,allow_nan=False))
                print(stem,len(rows)//16,round(time.perf_counter()-start,2),flush=True)
    assert len(rows)==1152
    with (HERE/"scores.tmp").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (HERE/"scores.tmp").replace(HERE/"scores.csv")

if __name__=="__main__":
    main()
