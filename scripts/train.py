#!/usr/bin/env python
"""Train one or more configurations and write models/<name>.pt + models/registry.json."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from surfaceguard.config import DEFAULT_CONFIGS, SEED, default_data_dir, get_device, seed_everything  # noqa: E402
from surfaceguard.data import make_loaders  # noqa: E402
from surfaceguard.train import save_registry, train_run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=default_data_dir())
    ap.add_argument("--out-dir", default=".", help="weights go to <out-dir>/models/")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--runs", nargs="*", help="names of configs to train (default: all)")
    ap.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    ap.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT"))
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    device = get_device()
    seed_everything(args.seed)
    os.makedirs(f"{args.out_dir}/models", exist_ok=True)
    train_loader, val_loader, _ = make_loaders(args.data_dir, args.batch_size, args.num_workers, args.seed)
    wandb_cfg = None if args.no_wandb else {"entity": args.wandb_entity, "project": args.wandb_project}

    configs = [c for c in DEFAULT_CONFIGS if not args.runs or c["name"] in args.runs]
    reg_path = f"{args.out_dir}/models/registry.json"
    registry = json.load(open(reg_path)) if os.path.exists(reg_path) else {}
    for cfg in configs:
        if cfg["name"] in registry:
            print("skip (already trained):", cfg["name"])
            continue
        score, path = train_run(cfg["encoder"], cfg["lr"], args.epochs, cfg["name"], train_loader, val_loader,
                                args.out_dir, device, args.batch_size, args.seed, wandb_cfg)
        registry[cfg["name"]] = {"encoder": cfg["encoder"], "lr": cfg["lr"], "score": score, "path": path}
        save_registry(registry, args.out_dir)
        print(cfg["name"], "best val proxy score:", round(score, 4))


if __name__ == "__main__":
    main()
