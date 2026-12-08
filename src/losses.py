import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceCELoss(nn.Module):
    """0.5 * multi-class soft Dice (per class over the whole batch, averaged over classes) + 0.5 * cross-entropy."""

    def __init__(self, n_classes=3, w_dice=0.5, w_ce=0.5, eps=1.0):
        super().__init__()
        self.n, self.wd, self.wc, self.eps = n_classes, w_dice, w_ce, eps

    def dice_loss(self, logits, target):
        p = logits.float().softmax(1)
        oh = F.one_hot(target, self.n).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (p * oh).sum(dims)
        denom = p.sum(dims) + oh.sum(dims)
        dice = (2 * inter + self.eps) / (denom + self.eps)
        return 1 - dice.mean()

    def forward(self, logits, target):
        return self.wd * self.dice_loss(logits, target) + self.wc * F.cross_entropy(logits.float(), target)
