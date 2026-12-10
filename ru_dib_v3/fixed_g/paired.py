import csv, statistics as st
from pathlib import Path
def read(p):
    rows=list(csv.DictReader(open(p,encoding="utf8")))
    d={(r["dataset"],r["method"],r["seed"],r["condition"]):[float(r[k]) for k in ("acc","f1","ece","nll")] for r in rows}
    assert len(d)==len(rows)
    return d
r=read("runs.csv")
assert len(r)==990
old=read("../runs.csv") if Path("../runs.csv").exists() else {}
if old:
    dif=[abs(x-y) for k in r if k[1] in ("uniform","fixed") for x,y in zip(r[k],old[k])]
    print("baseline values, max difference",len(dif),max(dif))
sets=list(dict.fromkeys(k[0] for k in r))
modes=list(dict.fromkeys(k[1] for k in r))
conds=list(dict.fromkeys(k[3] for k in r))
assert len(sets)==5 and len(conds)==6 and len(modes)==11
with open("paired.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["condition","dataset","id","method"]+[k+s for k in ["acc_pct","f1_pct","ece_pct","nll"] for s in ["","_sd","_G1_minus_variant","_paired_sd"]])
    for c in conds:
        for n in sets+["mean"]:
            ns=sets if n=="mean" else [n]
            for i,m in enumerate(modes):
                row=[c,n,"G"+str(i),m]
                for j in range(4):
                    def values(a):
                        return [st.mean(r[t,a,str(s),c][j] for t in ns)*(100 if j<3 else 1) for s in (42,43,44)]
                    v=values(m)
                    delta=[x-y for x,y in zip(values("fixed"),v)]
                    row.extend(round(x,6) for x in (st.mean(v),st.stdev(v),st.mean(delta),st.stdev(delta)))
                w.writerow(row)
                if c=="clean" and n=="mean": print(row[2],*[round(row[k],3) for k in (4,6,7,8,12,16)])

