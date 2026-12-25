"""PyCharm entry point. Run tests, train, evaluate and optionally compare existing trials."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Synthetic tests only")
    parser.add_argument("--skip-controls", action="store_true", help="Skip the five single-output ablations")
    for name in ("history", "slim", "legacy"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable Python assertions for experiment checks.")
    env = os.environ.copy()
    for key in ("RUA_DATA", "MINT_DATA"):
        if key in env:
            env[key] = str(Path(env[key]).resolve())
    steps = [["-m", "unittest", "-v", "test_model"]]
    if not args.check:
        compare = ["compare.py"]
        for key in ("history", "slim", "legacy"):
            path = getattr(args, key)
            if path:
                compare.extend(["--" + key, str(path.resolve())])
        steps.extend([["train.py"], ["evaluate.py"]])
        if not args.skip_controls:
            steps.extend([["ablate.py"], ["replicate.py"]])
            compare.extend(["--controls", "--replication"])
        steps.append(compare)
    for step in steps:
        print("Running", *step, flush=True)
        subprocess.run([sys.executable, "-B", "-X", "utf8", "-u", *step],
                       cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
