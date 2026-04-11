import torch
import torch.nn as nn
import torch.nn.functional as F

class IoULoss(nn.Module):
    def __init__(self, n_cls=3, reduction='mean'):
        super().__init__()
        self.n_cls = n_cls
        self.reduction = reduction

    def forward(self, pred, target):
        # CASE 1: Bounding Box IoU (pred has 2 dimensions, e.g., [Batch, 4])
        if pred.dim() == 2:
            p_x1, p_y1 = pred[:, 0] - pred[:, 2]/2, pred[:, 1] - pred[:, 3]/2
            p_x2, p_y2 = pred[:, 0] + pred[:, 2]/2, pred[:, 1] + pred[:, 3]/2
            t_x1, t_y1 = target[:, 0] - target[:, 2]/2, target[:, 1] - target[:, 3]/2
            t_x2, t_y2 = target[:, 0] + target[:, 2]/2, target[:, 1] + target[:, 3]/2

            ix1, iy1 = torch.max(p_x1, t_x1), torch.max(p_y1, t_y1)
            ix2, iy2 = torch.min(p_x2, t_x2), torch.min(p_y2, t_y2)
            
            inter = torch.clamp(ix2 - ix1, min=0) * torch.clamp(iy2 - iy1, min=0)
            union = (pred[:, 2] * pred[:, 3]) + (target[:, 2] * target[:, 3]) - inter + 1e-7
            
            loss = 1 - (inter / union)
            return loss.mean() if self.reduction == 'mean' else loss.sum() if self.reduction == 'sum' else loss

        # CASE 2: Segmentation IoU (pred has 4 dimensions, e.g., [Batch, 3, H, W])
        elif pred.dim() == 4:
            smooth = 1e-6
            probs = F.softmax(pred, dim=1)
            target_oh = F.one_hot(target, self.n_cls).permute(0, 3, 1, 2).float()
            
            iou = 0.
            for i in range(self.n_cls):
                p, t = probs[:, i, ...], target_oh[:, i, ...]
                inter = (p * t).sum()
                union = p.sum() + t.sum() - inter
                iou += (inter + smooth) / (union + smooth)
            
            return 1 - (iou / self.n_cls)
            
        return torch.tensor(0.0)

def iou_loss(p, t, n_cls=3):
    return IoULoss(n_cls=n_cls)(p, t)
