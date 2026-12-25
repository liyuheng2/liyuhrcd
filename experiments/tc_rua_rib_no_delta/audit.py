from pathlib import Path
import hashlib, os, numpy as np

ROOT = Path(__file__).resolve().parent
lines = []
for name in "ch_sims cmu_mosi mintrec meld_small iemocap uci_har".split():
    sets = []
    for split in ("train", "val", "test"):
        path = (
            Path(
                os.environ.get(
                    "MINT_DATA" if name == "mintrec" else "RUA_DATA",
                    os.environ.get("RUA_DATA", ROOT / "data/features"),
                )
            )
            / name
            / (split + ".npz")
        )
        with np.load(path) as d:
            ids = set(d["ids"].tolist())
            assert len(ids) == len(d["y"]) and not any(ids & a for a in sets)
            sets.append(ids)
            print(
                name,
                split,
                len(ids),
                len(set(d["y"].tolist())),
                d["mask"].shape[1],
                d["mask"].sum(1).min(),
                [d[f"x{i}"].shape[1] for i in range(d["mask"].shape[1])],
            )
        lines.append(
            hashlib.sha256(path.read_bytes()).hexdigest()
            + "  "
            + name
            + "/"
            + path.name
        )
expected = Path(__file__).with_name("features.sha256")
if expected.exists() and expected.read_text().splitlines() != lines:
    raise ValueError(
        "Feature fingerprints differ. Use a new output folder for changed data."
    )
if not expected.exists():
    expected.write_text("\n".join(lines) + "\n")
print("Verified 18 files and split IDs.")
