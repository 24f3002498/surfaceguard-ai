#!/usr/bin/env python
"""Tune per-class threshold / classifier gate / min-area on the validation split -> models/thresholds.json."""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from surfaceguard.config import default_data_dir, get_device  # noqa: E402
from surfaceguard.data import make_loaders  # noqa: E402
from surfaceguard.inference import load_ensemble, predict_probs, select_ensemble, tune_thresholds  # noqa: E402
from surfaceguard.train import load_registry  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=default_data_dir())
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--ensemble-size", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    device = get_device()
    registry = load_registry(args.out_dir)
    names = select_ensemble(registry, args.ensemble_size)
    print("ensemble:", names)
    models = load_ensemble(registry, names, device)
    _, val_loader, _ = make_loaders(args.data_dir, args.batch_size, args.num_workers)

    probs, clss, gts = [], [], []
    with torch.no_grad():
        for x, y in val_loader:
            s, c = predict_probs(models, x.to(device), device)
            probs.append(s.cpu().numpy().astype(np.float16))
            clss.append(c.cpu().numpy())
            gts.append(y.numpy().astype(np.uint8))
    tuned = tune_thresholds(np.concatenate(probs), np.concatenate(clss), np.concatenate(gts))

    out = f"{args.out_dir}/models/thresholds.json"
    with open(out, "w") as f:
        json.dump(tuned, f, indent=2)
    print(json.dumps(tuned, indent=2))
    print("TOTAL tuned validation proxy score:", round(sum(v["score"] for v in tuned.values()), 4))
    print("saved", out)


if __name__ == "__main__":
    main()
