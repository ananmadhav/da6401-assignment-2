import torch
import torch.nn as nn
from typing import Dict, Tuple, Union

VGG_CFG = [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M']

def make_vgg_layers(cfg, batch_norm=True):
    layers = []
    in_c = 3
    for v in cfg:
        if v == 'M': layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            conv2d = nn.Conv2d(in_c, v, kernel_size=3, padding=1)
            layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
            in_c = v
    return nn.Sequential(*layers)

class VGG11Encoder(nn.Module):
    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.features = make_vgg_layers(VGG_CFG)
        if in_channels != 3:
            self.features[0] = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)

    def forward(self, x, return_features=False):
        if not return_features: return self.features(x)
        skips = {}
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i == 2:  skips["skip1"] = x
            if i == 6:  skips["skip2"] = x
            if i == 13: skips["skip3"] = x
            if i == 20: skips["skip4"] = x
            if i == 27: skips["skip5"] = x
        return x, skips