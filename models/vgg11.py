import torch
import torch.nn as nn
from typing import Dict, Tuple, Union

class VGG11Encoder(nn.Module):
    def __init__(self, in_channels: int = 3):
        super().__init__()
     
        self.enc1 = self._make_block(in_channels, 64)
        self.enc2 = self._make_block(64, 128)
        self.enc3 = self._make_block(128, 256, num_convs=2)
        self.enc4 = self._make_block(256, 512, num_convs=2)
        self.enc5 = self._make_block(512, 512, num_convs=2)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def _make_block(self, in_c, out_c, num_convs=1):
        layers = []
        for i in range(num_convs):
            layers.append(nn.Conv2d(in_c if i == 0 else out_c, out_c, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x, return_features=False):
   
        f1 = self.enc1(x)
        p1 = self.pool(f1)
        
        f2 = self.enc2(p1)
        p2 = self.pool(f2)
        
        f3 = self.enc3(p2)
        p3 = self.pool(f3)
        
        f4 = self.enc4(p3)
        p4 = self.pool(f4)
        
        f5 = self.enc5(p4)
        bottleneck = self.pool(f5)

        if return_features:
            return bottleneck, {"skip1": f1, "skip2": f2, "skip3": f3, "skip4": f4, "skip5": f5}
        return bottleneck