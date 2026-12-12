"""Validation proxy metric (0.7 * foreground Dice + 0.3 * empty-mask accuracy) and full comparison metrics."""
import torch

from .config import get_device
from .models import build_model


@torch.no_grad()
def proxy_batch_stats(probs, cls_p, target, thr=0.5, min_area=100):
    pred = probs > thr
    area_p = pred.sum((2, 3)).float()
    keep = (cls_p > 0.5) & (area_p >= min_area)  # classifier gate + min area
    pred = pred & keep[:, :, None, None]
    gt = target > 0.5
    area_p = pred.sum((2, 3)).float()
    area_g = gt.sum((2, 3)).float()
    inter = (pred & gt).sum((2, 3)).float()
    has_gt = area_g > 0
    dice = 2.0 * inter / (area_p + area_g).clamp(min=1.0)
    return {
        "dice_sum": dice[has_gt].sum().item(),
        "dice_n": int(has_gt.sum().item()),
        "empty_hits": int(((area_p == 0) & ~has_gt).sum().item()),
        "empty_n": int((~has_gt).sum().item()),
    }


def proxy_score(s):
    fg = s["dice_sum"] / max(s["dice_n"], 1)
    empty = s["empty_hits"] / max(s["empty_n"], 1)
    return 0.7 * fg + 0.3 * empty, fg, empty


@torch.no_grad()
def full_metrics(encoder, weights_path, val_loader, device=None):
    """Pixel- and detection-level metrics for one trained run on the validation loader."""
    device = device or get_device()
    use_cuda = device == "cuda"
    m = build_model(encoder, device, pretrained=False)
    m.load_state_dict(torch.load(weights_path, map_location=device))
    m.eval()
    pix = torch.zeros(4, 4, device=device, dtype=torch.float64)
    det = torch.zeros(4, 4, device=device, dtype=torch.float64)
    stats = {"dice_sum": 0.0, "dice_n": 0, "empty_hits": 0, "empty_n": 0}
    for x, y in val_loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type="cuda", enabled=use_cuda):
            s, c = m(x)
        p, cp = torch.sigmoid(s.float()), torch.sigmoid(c.float())
        pred, gt = p > 0.5, y > 0.5
        tp = (pred & gt).sum((2, 3)).double()
        fp = (pred & ~gt).sum((2, 3)).double()
        fn = (~pred & gt).sum((2, 3)).double()
        tn = (~pred & ~gt).sum((2, 3)).double()
        pix += torch.stack([tp.sum(0), fp.sum(0), fn.sum(0), tn.sum(0)], dim=1)
        has_p, has_g = pred.flatten(2).any(2), gt.flatten(2).any(2)
        det += torch.stack([
            (has_p & has_g).sum(0), (has_p & ~has_g).sum(0),
            (~has_p & has_g).sum(0), (~has_p & ~has_g).sum(0),
        ], dim=1).double()
        sb = proxy_batch_stats(p, cp, y)
        for k in stats:
            stats[k] += sb[k]
    tp, fp, fn, tn = pix[:, 0], pix[:, 1], pix[:, 2], pix[:, 3]
    d_tp, d_fp, d_fn, d_tn = det[:, 0], det[:, 1], det[:, 2], det[:, 3]
    total, fg, empty = proxy_score(stats)
    params = sum(q.numel() for q in m.parameters()) / 1e6
    del m
    if use_cuda:
        torch.cuda.empty_cache()
    return {
        "proxy_score": total, "fg_dice": fg,
        "macro_F1": (2 * tp / (2 * tp + fp + fn).clamp(min=1.0)).mean().item(),
        "pixel_acc": ((tp + tn).sum() / pix.sum()).item(),
        "detection_acc": ((d_tp + d_tn).sum() / det.sum()).item(),
        "detection_macro_F1": (2 * d_tp / (2 * d_tp + d_fp + d_fn).clamp(min=1.0)).mean().item(),
        "params_M": params,
    }
