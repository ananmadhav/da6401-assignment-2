import torch
import torch.nn as nn
import torch.nn.functional as F

class IoULoss(nn.Module):
    def __init__(self, n_cls=3, reduction='mean'):
        super().__init__()
        self.n_cls = n_cls
        self.reduction = reduction

    def forward(self, pred, target):
        # Localization Task (pred.shape is [Batch, 4])
        if pred.dim() == 2:
            # Convert [cx, cy, w, h] to [x1, y1, x2, y2] for calculation
            p_x1, p_y1 = pred[:, 0] - pred[:, 2]/2, pred[:, 1] - pred[:, 3]/2
            p_x2, p_y2 = pred[:, 0] + pred[:, 2]/2, pred[:, 1] + pred[:, 3]/2
            
            t_x1, t_y1 = target[:, 0] - target[:, 2]/2, target[:, 1] - target[:, 3]/2
            t_x2, t_y2 = target[:, 0] + target[:, 2]/2, target[:, 1] + target[:, 3]/2

            # Intersection
            ix1, iy1 = torch.max(p_x1, t_x1), torch.max(p_y1, t_y1)
            ix2, iy2 = torch.min(p_x2, t_x2), torch.min(p_y2, t_y2)
            inter = torch.clamp(ix2 - ix1, min=0) * torch.clamp(iy2 - iy1, min=0)
            
            # Union
            p_area = pred[:, 2] * pred[:, 3]
            t_area = target[:, 2] * target[:, 3]
            union = p_area + t_area - inter + 1e-7
            
            iou = inter / union
            return 1 - iou.mean() if self.reduction == 'mean' else 1 - iou.sum()

        # Segmentation Task (pred.shape is [Batch, 3, 224, 224])
        elif pred.dim() == 4:
            smooth = 1e-6
            probs = F.softmax(pred, dim=1)
            target_oh = F.one_hot(target, self.n_cls).permute(0, 3, 1, 2).float()
            
            iou_sum = 0.
            for i in range(self.n_cls):
                p, t = probs[:, i, ...], target_oh[:, i, ...]
                inter = (p * t).sum()
                union = p.sum() + t.sum() - inter
                iou_sum += (inter + smooth) / (union + smooth)
            
            return 1 - (iou_sum / self.n_cls)
            
        return torch.tensor(0.0)

def iou_loss(p, t, n_cls=3):
    return IoULoss(n_cls=n_cls)(p, t)