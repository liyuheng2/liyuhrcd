"""TC-RUA-RIB v3.1 training and ablations.

Set RUA_DATA to the directory containing the six feature folders in run.SETS.
MINT_DATA optionally overrides that root for mintrec. Each folder must have
train.npz, val.npz and test.npz with unique ids, integer y, binary mask [N,M]
and x0 ... x(M-1) feature matrices [N,D_i]. Use the same order across splits.

Run python -m unittest -v, then python experiment.py from this directory.
The first run saves local feature fingerprints. Subsequent runs reuse complete
logs. Start with empty weights and results directories for a new experiment.
Run python validation.py separately for a frozen-checkpoint comparison against
v2 and uniform fusion on the validation split. See infer.predict for inference.
"""

import runpy
from run import ROOT, main, MODES
import ib_audit, report
import infer

if __name__ == "__main__":
    runpy.run_path(str(ROOT / "audit.py"), run_name="__main__")
    main(MODES)
    infer.prepare_stats()
    infer.verify()
    ib_audit.main()
    report.compare()
