"""Class-weighted binary focal loss. alpha = class weights from the training fold;
gamma = 0 gives class-weighted BCE."""
import torch, torch.nn as nn, torch.nn.functional as F


def class_weights(labels):
    """Inverse-frequency weights, normalised so the mean weight per sample is 1."""
    labels = torch.as_tensor(labels).float()
    p = labels.mean().clamp(1e-3, 1 - 1e-3)
    return float(0.5 / p), float(0.5 / (1 - p))      # (w_pos, w_neg)


class FocalLoss(nn.Module):
    def __init__(self, w_pos=1.0, w_neg=1.0, gamma=2.0):
        super().__init__()
        self.w_pos, self.w_neg, self.gamma = w_pos, w_neg, gamma

    def forward(self, logits, y, reduction="mean"):
        logits = logits.view(-1).float(); y = y.view(-1).float()
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        if self.gamma > 0:
            p = torch.sigmoid(logits)
            pt = torch.where(y > 0.5, p, 1 - p)
            bce = bce * (1 - pt).pow(self.gamma)
        w = torch.where(y > 0.5, torch.full_like(y, self.w_pos), torch.full_like(y, self.w_neg))
        l = w * bce
        return l.mean() if reduction == "mean" else l
