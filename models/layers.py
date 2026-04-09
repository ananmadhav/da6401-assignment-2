import torch
import torch.nn as nn

class CustomDropout(nn.Module):
    def __init__(self, p: float = 0.5):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        
        mask = (torch.rand_like(x) > self.p).float()
        
        scale = 1.0 / (1.0 - self.p)
        
        return x * mask * scale