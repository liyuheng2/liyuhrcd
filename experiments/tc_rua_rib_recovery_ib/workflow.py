"""Run from PyCharm or the command line. Keep all generated files local."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Run tests without datasets")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Checks require Python assertions. Remove -O or PYTHONOPTIMIZE.")
    env = os.environ.copy()
    for key in ("RUA_DATA", "MINT_DATA"):
        if key in env:
            env[key] = str(Path(env[key]).expanduser().resolve())
    steps = [
        ["test_model.py"],
        ["-m", "unittest", "-v", "test_controls", "test_baselines"],
    ]
    if not args.check:
        steps += [
            ["experiment.py"],
            ["measure.py"],
            ["literal_run.py"],
            ["measure.py", "--literal"],
            ["fresh/run.py"],
            ["fresh/verify_fresh.py"],
            ["baselines.py"],
            ["aggregate.py"],
            ["verify.py"],
        ]
    for cmd in steps:
        print("Running", *cmd, flush=True)
        subprocess.run([sys.executable, "-X", "utf8", "-u", *cmd],
                       env=env, cwd=ROOT, check=True)
    print("Checks passed." if args.check else "Verified tables in " + str(ROOT))


if __name__ == "__main__":
    main()
