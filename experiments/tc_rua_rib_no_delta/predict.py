"""Export and run a mean-only posterior with the orthogonal projection folded in."""
import argparse
from pathlib import Path

import numpy as np
import torch

from model import Model, predict

FORMAT = "no-delta-folded-1"


def export(net, info, dest):
    compact = net.for_inference()
    meta = {key:info[key] for key in ("dims", "classes", "stats", "dataset", "seed")}
    meta.update(format=FORMAT, state={k:v.cpu() for k,v in compact.state_dict().items()})
    tmp = dest.with_suffix(".tmp")
    torch.save(meta, tmp)
    tmp.replace(dest)


def load_deployed(path, device="cpu"):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj.get("format") != FORMAT:
        raise ValueError("Expected the compact checkpoint created by evaluate.py")
    # Create a shape-compatible shell. The saved readout is already folded.
    model = Model(obj["dims"], obj["classes"]).for_inference()
    model.load_state_dict(obj["state"], strict=True)
    return model.to(device).eval(), obj["stats"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("input_npz", type=Path)
    parser.add_argument("output_npz", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--conflict", action="store_true",
                        help="Also return the diagnostic negative part of estimated utility")
    args = parser.parse_args()
    net, stats = load_deployed(args.checkpoint, args.device)
    with np.load(args.input_npz, allow_pickle=False) as f:
        mask = torch.as_tensor(f["mask"], dtype=torch.float32, device=args.device)
        x = [torch.as_tensor(f[f"x{i}"], dtype=torch.float32, device=args.device)
             for i in range(mask.shape[1])]
    p, aux = predict(net, stats, x, mask)
    if not p.isfinite().all():
        raise ValueError("Non-finite model output. Check observed input features.")
    if args.conflict:
        aux["C"] = (-aux["base"]).relu()
    arrays = dict(prob=p, label=p.argmax(1), **aux)
    with args.output_npz.open("xb") as f:
        np.savez_compressed(f, **{k:v.cpu().numpy() for k,v in arrays.items()})


if __name__ == "__main__":
    main()
