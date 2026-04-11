import torch
import torch.nn.functional as F
def iou_loss(pred, target, n_cls=3):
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
