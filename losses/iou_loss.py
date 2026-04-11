import torch
import torch.nn as nn
import torch.nn.functional as F

class IoULoss(nn.Module):
    def __init__(self, n_cls=3, reduction='mean'):
        super().__init__()
        self.n_cls = n_cls
        self.reduction = reduction

    def forward(self, pred, target):
        smooth = 1e-6
        # Apply softmax to get probabilities across classes
        probs = F.softmax(pred, dim=1)
        
        # Convert target to one-hot: (B, H, W) -> (B, H, W, C) -> (B, C, H, W)
        target_oh = F.one_hot(target, self.n_cls).permute(0, 3, 1, 2).float()
        
        ious = []
        for i in range(self.n_cls):
            p = probs[:, i, ...]
            t = target_oh[:, i, ...]
            intersection = (p * t).sum()
            union = p.sum() + t.sum() - intersection
            iou = (intersection + smooth) / (union + smooth)
            ious.append(iou)
        
        # Mean IoU across classes
        mean_iou = torch.stack(ious).mean()
        return 1 - mean_iou

# Function alias for your training script
def iou_loss(pred, target, n_cls=3):
    return IoULoss(n_cls=n_cls)(pred, target)
