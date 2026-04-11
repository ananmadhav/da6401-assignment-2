import torch
import torch.nn as nn
from typing import Dict, Tuple, Union

def make_vgg_layers(cfg, batch_norm=True):
    layers = []
    in_channels = 3
    for v in cfg:
        if v == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            if batch_norm:
                layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
            else:
                layers += [conv2d, nn.ReLU(inplace=True)]
            in_channels = v
    return nn.Sequential(*layers)

# VGG11 (Configuration A)
VGG_CFG = [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M']

class VGG11Encoder(nn.Module):
    def __init__(self, in_channels: int = 3):
        super(VGG11Encoder, self).__init__()
        
        # Manually building the vgg11_bn feature extractor
        self.features = make_vgg_layers(VGG_CFG, batch_norm=True)
        
        if in_channels != 3:
            self.features[0] = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, return_features: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        if not return_features:
            return self.features(x)
        
        skips = {}
        # These indices match exactly the output of torchvision's vgg11_bn ReLU layers
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i == 2:  skips["skip1"] = x   # After 1st ReLU
            if i == 6:  skips["skip2"] = x   # After 2nd ReLU
            if i == 13: skips["skip3"] = x   # After 4th ReLU
            if i == 20: skips["skip4"] = x   # After 6th ReLU
            if i == 27: skips["skip5"] = x   # After 8th ReLU
            
        return x, skips