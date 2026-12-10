from run import *
import csv,itertools
modes=MODES+['prior_full','prior_fixed']+['E'+str(i) for i in range(2,8)]
metrics=['acc','f1','ece','nll']
data={}
for n,a,s in itertools.product(SETS,modes,[42,43,44]):
    path=ROOT/'results'/f'{n}-{a}-{s}.json'
    if path.exists(): data[n,a,s]=json.loads(path.read_text())
print(len(data),'/',len(SETS)*len(modes)*3)
def write(file,head,rows):
    with open(ROOT/file,'w',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerow(head)
        writer.writerows(rows)
write('runs.csv',['dataset','method','seed','condition']+metrics,([*key,c,*[d[k] for k in metrics]] for key,v in data.items() for c,d in v.items()))
if len(data)!=len(SETS)*len(modes)*3: sys.exit(1)
rows=[]
for c in next(iter(data.values())):
    for a in modes:
        x=np.array([[[data[n,a,s][c][k] for k in metrics] for s in [42,43,44]] for n in SETS])
        for n,v in zip(SETS+['mean'],[*x,x.mean(0)]):
            rows.append([c,n,a,*v.mean(0),*v.std(0,ddof=1)])
            if n=='mean' and c=='clean': print(a,v.mean(0).round(5))
write('summary.csv',['condition','dataset','method']+metrics+['sd_'+k for k in metrics],rows)

