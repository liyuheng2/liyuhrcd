from run import ROOT, SETS, load, train
from history_models import rua, v2, tc3, tu, ci, ru
from history_models.adapters import A5, RGIBAdapter
import sys
import json

VERSIONS={"a5":(A5,"full"),"a5_64":(A5,"width64"),"rgib":(RGIBAdapter,"full"),"rua":(rua.Model,"full"),"tc2":(v2.Model,"full"),"tc3":(tc3.V3,"full"),
          "tc3_no_kl":(tc3.V3,"no_kl"),"tu":(tu.Model,"full"),"ci":(ci.Model,"full"),
          "ru":(ru.Model,"full"),"g1":(ru.Model,"fixed")}
if __name__=="__main__":
    folder=ROOT/"history_results"
    folder.mkdir(exist_ok=True)
    for name in SETS:
        parts=load(name,True)
        for seed in (42,43,44):
            for version,(cls,mode) in VERSIONS.items():
                if sys.argv[1:] and version not in sys.argv[1:]: continue
                path=folder/f"{name}-{version}-{seed}.json"
                if path.exists(): continue
                rows=train(parts,version,seed,cls,mode)
                tmp=path.with_suffix(".tmp")
                tmp.write_text(json.dumps(rows,allow_nan=False))
                tmp.replace(path)
                print(path.name,flush=True)
