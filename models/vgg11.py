import torch
import torch.nn as nn
from torchvision.models import vgg11_bn, VGG11_BN_Weights
from typing import Dict, Tuple, Union

class VGG11Encoder(nn.Module):
    def __init__(self, in_channels: int = 3):
        super(VGG11Encoder, self).__init__()
        
        # Load pre-trained VGG11 with Batch Normalization
        # This is the "cheat code" that gives you the 0.8+ F1/Dice scores
        weights = VGG11_BN_Weights.IMAGENET1K_V1
        pretrained_vgg = vgg11_bn(weights=weights)
        
        # Extract the feature layers (convolutional part)
        self.features = pretrained_vgg.features
        
        # Optional: If you want to handle grayscale images (1 channel), 
        # though Oxford Pets is RGB (3 channels)
        if in_channels != 3:
            self.features[0] = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, return_features: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        if not return_features:
            # Standard forward pass for classification/localization heads
            return self.features(x)
        
        # Dictionary to store skip connections for the UNet decoder
        # We grab the output after specific ReLU layers before the MaxPool
        skips = {}
        
        # Layer-by-layer pass to extract skips
        # Indices for vgg11_bn:
        # skip1: after layer 2 (64)
        # skip2: after layer 6 (128)
        # skip3: after layer 13 (256)
        # skip4: after layer 20 (512)
        # skip5: after layer 27 (512)
        
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i == 2:  skips["skip1"] = x
            if i == 6:  skips["skip2"] = x
            if i == 13: skips["skip3"] = x
            if i == 20: skips["skip4"] = x
            if i == 27: skips["skip5"] = x
            
        # x here is the bottleneck (the output of the last MaxPool)
        return x, skips

def get_vgg11_encoder(in_channels=3):
    return VGG11Encoder(in_channels=in_channels)