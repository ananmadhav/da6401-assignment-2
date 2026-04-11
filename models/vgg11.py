from typing import Dict, Tuple, Union
import torch
import torch.nn as nn

class VGG11(nn.Module):
    def __init__(self, in_channels: int = 3, use_batchnorm: bool = True):
        super(VGG11, self).__init__()
        self.use_batchnorm = use_batchnorm
        
        self.block1 = self._make_block(in_channels, 64, 1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.block2 = self._make_block(64, 128, 1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.block3 = self._make_block(128, 256, 2)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.block4 = self._make_block(256, 512, 2)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.block5 = self._make_block(512, 512, 2)
        self.pool5 = nn.MaxPool2d(kernel_size=2, stride=2)

    def _make_block(self, in_c, out_c, num_convs):
        layers = []
        for i in range(num_convs):
            layers.append(nn.Conv2d(in_c if i == 0 else out_c, out_c, kernel_size=3, padding=1))
            if self.use_batchnorm:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        f1 = self.block1(x)
        p1 = self.pool1(f1)
        
        f2 = self.block2(p1)
        p2 = self.pool2(f2)
        
        f3 = self.block3(p2)
        p3 = self.pool3(f3)
        
        f4 = self.block4(p3)
        p4 = self.pool4(f4)
        
        f5 = self.block5(p4)
        bottleneck = self.pool5(f5)

        if return_features:
            features = {
                "skip1": f1,
                "skip2": f2,
                "skip3": f3,
                "skip4": f4,
                "skip5": f5 
            }
            return bottleneck, features
        
        return bottleneck