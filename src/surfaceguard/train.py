"""Training loop: AdamW + OneCycle, AMP, EMA weights, optional Weights & Biases logging."""
import json
import os

import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from .config import SEED, seed_everything
from .losses import SegLoss
from .metrics import proxy_batch_stats, proxy_score
from .models import build_model


def run_epoch(model, optimizer, scheduler, scaler, loader, train_mode, criterion, device, ema=None):
    use_cuda = device == "cuda"
    model.train(train_mode)
    total, steps = 0.0, 0
    stats = {"dice_sum": 0.0, "dice_n": 0, "empty_hits": 0, "empty_n": 0}
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train_mode):
            with torch.autocast(device_type="cuda", enabled=use_cuda):
                logits, cls_logits = model(x)
            loss = criterion(logits.float(), cls_logits.float(), y)
        if train_mode:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if ema is not None:
                ema.update_parameters(model)
        total += loss.item()
        steps += 1
        if not train_mode:
            s = proxy_batch_stats(torch.sigmoid(logits.float()), torch.sigmoid(cls_logits.float()), y)
            for k in stats:
                stats[k] += s[k]
    return total / steps, stats


def train_run(encoder, lr, epochs, name, train_loader, val_loader, out_dir, device,
              batch_size=16, seed=SEED, wandb_cfg=None):
    """Train one configuration; saves the best EMA weights to <out_dir>/models/<name>.pt.

    wandb_cfg: None to disable logging, or a dict with 'entity' and 'project'.
    Returns (best_val_proxy_score, weights_path).
    """
    use_cuda = device == "cuda"
    seed_everything(seed)
    model = build_model(encoder, device)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.998), use_buffers=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=epochs * len(train_loader), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    criterion = SegLoss()

    run = None
    if wandb_cfg:
        import wandb
        run = wandb.init(
            entity=wandb_cfg.get("entity"), project=wandb_cfg.get("project"), name=name,
            config={"encoder": encoder, "lr": lr, "epochs": epochs, "batch_size": batch_size, "seed": seed,
                    "loss": "bce+dice+cls", "ema": 0.998, "schedule": "onecycle"},
        )

    os.makedirs(f"{out_dir}/models", exist_ok=True)
    path = f"{out_dir}/models/{name}.pt"
    best = -1.0
    for epoch in range(epochs):
        train_loss, _ = run_epoch(model, optimizer, scheduler, scaler, train_loader, True, criterion, device, ema)
        val_loss, stats = run_epoch(ema.module, None, None, scaler, val_loader, False, criterion, device)  # EMA weights
        score, fg, empty = proxy_score(stats)
        if run is not None:
            import wandb
            wandb.log({
                "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                "val_proxy_score": score, "val_fg_dice": fg, "val_empty_acc": empty,
                "lr": optimizer.param_groups[0]["lr"],
            })
        print(f"{name} epoch {epoch} train {train_loss:.4f} val {val_loss:.4f} "
              f"score {score:.4f} dice {fg:.4f} empty {empty:.4f}", flush=True)
        if score > best:
            best = score
            torch.save(ema.module.state_dict(), path)
    if run is not None:
        run.finish()
    del model, ema, optimizer
    if use_cuda:
        torch.cuda.empty_cache()
    return best, path


def save_registry(registry, out_dir):
    with open(f"{out_dir}/models/registry.json", "w") as f:
        json.dump(registry, f, indent=2)


def load_registry(out_dir):
    with open(f"{out_dir}/models/registry.json") as f:
        return json.load(f)
