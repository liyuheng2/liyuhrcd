"""Numerical sensitivity check for the two explicit +epsilon formulas in the note."""

from pathlib import Path
import subprocess
import sys, os

ROOT = Path(__file__).resolve().parent
DST = ROOT / "literal"


def prepare():
    DST.mkdir(exist_ok=True)
    changes = {
        "model.py": [
            (
                "return log(prob.gather(2, idx).squeeze(-1))",
                "return (prob.gather(2, idx).squeeze(-1) + EPS).log()",
            ),
            (
                "present = log(dual(p, l, norm(m)).gather(1, y[:, None]))",
                "present = (dual(p, l, norm(m)).gather(1, y[:, None]) + EPS).log()",
            ),
        ],
        "experiment.py": [("sd = sd.clamp_min(1e-6)", "sd = sd + 1e-6")],
    }
    for name in (
        "audit.py",
        "features.sha256",
        "model.py",
        "experiment.py",
        "predict.py",
    ):
        b = (ROOT / name).read_bytes()
        for old, new in changes.get(name, []):
            assert b.count(old.encode()) == 1
            b = b.replace(old.encode(), new.encode())
        target = DST / name
        if target.exists():
            assert target.read_bytes() == b
        else:
            target.write_bytes(b)


if __name__ == "__main__":
    prepare()
    env = os.environ.copy()
    env["RUA_DATA"] = os.path.abspath(env.get("RUA_DATA", ROOT / "data/features"))
    env["MINT_DATA"] = os.path.abspath(env.get("MINT_DATA", env["RUA_DATA"]))
    subprocess.run(
        [sys.executable, "-X", "utf8", "-u", "experiment.py", "--modes", "repair"],
        cwd=DST,
        env=env,
        check=True,
    )
