"""Ensemble + flip-TTA prediction, threshold tuning and post-processing."""
import json

import numpy as np
import torch

from .config import DEFECTS
from .models import build_model


def select_ensemble(registry, k=3):
    """Top-k runs by validation score, excluding the scratch grayscale model."""
    ranked = sorted(registry, key=lambda n: registry[n]["score"], reverse=True)
    return [n for n in ranked if registry[n]["encoder"] != "scratch"][:k]


def load_ensemble(registry, names, device):
    models = []
    for n in names:
        m = build_model(registry[n]["encoder"], device, pretrained=False)
        m.load_state_dict(torch.load(registry[n]["path"], map_location=device))
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def predict_probs(models, x, device, tta=True):
    use_cuda = device == "cuda"
    flips = [[], [-1], [-2], [-1, -2]] if tta else [[]]
    seg, cls, n = 0.0, 0.0, 0
    for m in models:
        for f in flips:
            xi = x.flip(f) if f else x
            with torch.autocast(device_type="cuda", enabled=use_cuda):
                s, c = m(xi)
            s, c = torch.sigmoid(s.float()), torch.sigmoid(c.float())
            if f:
                s = s.flip(f)
            seg, cls, n = seg + s, cls + c, n + 1
    return seg / n, cls / n


def tune_thresholds(probs, cls, gts):
    """Per class, grid-search probability threshold, classifier gate and minimum area."""
    thr_grid = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    area_grid = [0, 100, 200, 400, 800, 1200, 1600, 2400, 3200]
    cls_grid = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    present = gts.reshape(len(gts), 4, -1).any(2)
    n_pos = int(present.sum())
    n_neg = int(present.size - n_pos)
    out = {}
    for c, name in enumerate(DEFECTS):
        gt = gts[:, c] > 0
        area_g = gt.sum((1, 2)).astype(np.float64)
        has_gt = area_g > 0
        best = {"score": -1.0}
        for thr in thr_grid:
            pred = probs[:, c] > thr
            area_p = pred.sum((1, 2)).astype(np.float64)
            inter = (pred & gt).sum((1, 2)).astype(np.float64)
            for cthr in cls_grid:
                for min_area in area_grid:
                    keep = ((area_p >= max(min_area, 1)) & (cls[:, c] >= cthr)).astype(np.float64)
                    dice = 2.0 * inter * keep / np.maximum(area_p * keep + area_g, 1.0)
                    score = 0.7 * dice[has_gt].sum() / n_pos + 0.3 * (keep[~has_gt] == 0).sum() / n_neg
                    if score > best["score"]:
                        best = {"score": float(score), "thr": thr, "min_area": min_area, "cls_thr": cthr}
        out[name] = best
    return out


def postprocess(prob, cls_p, name, tuned):
    t = tuned[name]
    mask = (prob > t["thr"]).astype(np.uint8)
    if cls_p < t["cls_thr"] or mask.sum() < max(t["min_area"], 1):
        return np.zeros_like(mask)
    return mask


def load_thresholds(path):
    with open(path) as f:
        return json.load(f)
