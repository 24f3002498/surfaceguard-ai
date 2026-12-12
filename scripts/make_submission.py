#!/usr/bin/env python
"""Predict the test set with the tuned ensemble and write submission.csv (RLE masks)."""
import argparse
import os
import sys

import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from surfaceguard.config import DEFECTS, default_data_dir, get_device  # noqa: E402
from surfaceguard.data import DefectDataset  # noqa: E402
from surfaceguard.inference import (load_ensemble, load_thresholds, postprocess, predict_probs,  # noqa: E402
                                    select_ensemble)
from surfaceguard.rle import rle_encode  # noqa: E402
from surfaceguard.train import load_registry  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=default_data_dir())
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--thresholds", default=None, help="default: <out-dir>/models/thresholds.json")
    ap.add_argument("--output", default="submission.csv")
    ap.add_argument("--ensemble-size", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    device = get_device()
    registry = load_registry(args.out_dir)
    names = select_ensemble(registry, args.ensemble_size)
    print("ensemble:", names)
    models = load_ensemble(registry, names, device)
    tuned = load_thresholds(args.thresholds or f"{args.out_dir}/models/thresholds.json")

    sample = pd.read_csv(f"{args.data_dir}/sample_submission.csv")
    test_ids = sample["image_id"].unique().tolist()
    ds = DefectDataset(args.data_dir, pd.DataFrame({"image_id": test_ids}), "test")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    preds, cursor = {}, 0
    with torch.no_grad():
        for x in loader:
            ps, pc = predict_probs(models, x.to(device), device)
            ps, pc = ps.cpu().numpy(), pc.cpu().numpy()
            for b in range(ps.shape[0]):
                image_id = test_ids[cursor + b]
                for c, name in enumerate(DEFECTS):
                    preds[(image_id, name)] = rle_encode(postprocess(ps[b, c], pc[b, c], name, tuned))
            cursor += ps.shape[0]

    submission = sample.copy()
    submission["mask_rle"] = [preds[(i, d)] for i, d in zip(submission["image_id"], submission["defect_type"])]
    submission.to_csv(args.output, index=False)
    print(submission.shape, "columns match sample:", list(submission.columns) == list(sample.columns))
    print("empty share:", (submission["mask_rle"].str.strip() == "").mean())
    print("saved", args.output)


if __name__ == "__main__":
    main()
