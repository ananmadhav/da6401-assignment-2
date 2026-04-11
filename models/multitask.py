import torch
import torch.nn as nn
import os
from models.vgg11 import VGG11Encoder
from models.classification import VGG11Classifier
from models.localization import VGG11Localizer
from models.segmentation import VGG11UNet

class MultiTaskPerceptionModel(nn.Module):
    def __init__(self, num_breeds: int = 37, seg_classes: int = 3, in_channels: int = 3, 
                 classifier_path: str = "checkpoints/classifier.pth", 
                 localizer_path: str = "checkpoints/localizer.pth", 
                 unet_path: str = "checkpoints/seg_finetune.pth"):
        super().__init__()
        
        # Initialize full models
        full_cls = VGG11Classifier(num_classes=num_breeds, in_channels=in_channels)
        full_loc = VGG11Localizer(in_channels=in_channels)
        full_seg = VGG11UNet(num_classes=seg_classes, in_channels=in_channels)

        # Load weights (assuming files exist in checkpoints/ folder)
        if os.path.exists(classifier_path):
            full_cls.load_state_dict(torch.load(classifier_path, map_location='cpu'))
        if os.path.exists(localizer_path):
            full_loc.load_state_dict(torch.load(localizer_path, map_location='cpu'))
        if os.path.exists(unet_path):
            full_seg.load_state_dict(torch.load(unet_path, map_location='cpu'))

        # Share the backbone
        self.backbone = full_cls.encoder
        self.classification_head = full_cls.classifier
        self.localization_head = full_loc.head
        self.segmentation_decoder = full_seg

    def forward(self, x: torch.Tensor):
        bottleneck, skips = self.backbone(x, return_features=True)
        return {
            'classification': self.classification_head(torch.flatten(bottleneck, 1)),
            'localization': self.localization_head(bottleneck),
            'segmentation': self.segmentation_decoder.forward_with_features(bottleneck, skips)
        }