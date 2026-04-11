import torch
import torch.nn as nn
import torch.nn.functional as F

def iou_loss_fn(pred, target, n_cls=3):
    smooth = 1e-6
    probs = F.softmax(pred, dim=1)
    target_oh = F.one_hot(target, n_cls).permute(0, 3, 1, 2).float()
    iou = 0.
    for i in range(n_cls):
        p, t = probs[:, i, ...], target_oh[:, i, ...]
        inter = (p * t).sum()
        union = p.sum() + t.sum() - inter
        iou += (inter + smooth) / (union + smooth)
    return 1 - (iou / n_cls)

# Wrapper class to satisfy "from losses.iou_loss import IoULoss"
class IoULoss(nn.Module):
    def __init__(self, n_cls=3):
        super().__init__()
        self.n_cls = n_cls
    def forward(self, pred, target):
        return iou_loss_fn(pred, target, self.n_cls)

# Define it as a function too just in case
iou_loss = iou_loss_fn
