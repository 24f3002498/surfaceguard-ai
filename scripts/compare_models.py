#!/usr/bin/env python
"""Validation metrics for every trained run -> reports/model_comparison.csv."""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from surfaceguard.config import default_data_dir, get_device  # noqa: E402
from surfaceguard.data import make_loaders  # noqa: E402
from surfaceguard.metrics import full_metrics  # noqa: E402
from surfaceguard.train import load_registry  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=default_data_dir())
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--report", default="reports/model_comparison.csv")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    device = get_device()
    registry = load_registry(args.out_dir)
    _, val_loader, _ = make_loaders(args.data_dir, args.batch_size, args.num_workers)
    rows = []
    for name, v in registry.items():
        r = full_metrics(v["encoder"], v["path"], val_loader, device)
        r.update({"Model": name, "Encoder": v["encoder"], "LR": v["lr"], "best_epoch_score": v["score"]})
        rows.append(r)
    cols = ["Model", "Encoder", "LR", "best_epoch_score", "proxy_score", "fg_dice", "macro_F1",
            "pixel_acc", "detection_acc", "detection_macro_F1", "params_M"]
    df = pd.DataFrame(rows)[cols].sort_values("proxy_score", ascending=False).reset_index(drop=True)
    print(df.round(4).to_string(index=False))
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    df.to_csv(args.report, index=False)
    print("saved", args.report)


if __name__ == "__main__":
    main()
