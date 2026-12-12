import torch
import torch.nn as nn
import torch.nn.functional as F


class SegLoss(nn.Module):
    """BCE + batch-level Dice per class + image-level classification BCE."""

    def __init__(self, eps=1.0, cls_w=0.5):
        super().__init__()
        self.eps, self.cls_w = eps, cls_w

    def forward(self, logits, cls_logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target)
        p = torch.sigmoid(logits)
        inter = (p * target).sum((0, 2, 3))
        denom = p.sum((0, 2, 3)) + target.sum((0, 2, 3))
        dice = 1.0 - (2.0 * inter + self.eps) / (denom + self.eps)
        cls_t = (target.flatten(2).amax(2) > 0).float()
        cls = F.binary_cross_entropy_with_logits(cls_logits, cls_t)
        return bce + dice.mean() + self.cls_w * cls
