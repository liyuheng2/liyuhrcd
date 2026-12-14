"""Secondary evaluation. Never tune, select or save models on the validation split."""

import runpy
from run import ROOT, SETS, SEEDS, load, evaluate, run
from ib_audit import restore
from report import save


def main():
    runpy.run_path(str(ROOT / "audit.py"), run_name="__main__")
    rows = []
    for dataset in SETS:
        train, val = load(dataset, evaluation="val")
        for seed in SEEDS:
            predictions = {"v3.1": evaluate(restore(dataset, seed), val, seed)}
            for mode in ("uniform", "full"):
                previous = run(dataset, (train, val), mode, seed, legacy=True)
                predictions["v2" if mode == "full" else mode] = previous
            for method, results in predictions.items():
                for condition, metrics in results.items():
                    rows.append(
                        dict(
                            dataset=dataset,
                            seed=seed,
                            method=method,
                            condition=condition,
                            n=len(val[2]),
                            **metrics
                        )
                    )
    save("validation_runs.csv", rows)


if __name__ == "__main__":
    main()
    from validation_report import summarize

    summarize()
