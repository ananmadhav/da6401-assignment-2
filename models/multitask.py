import torch
import torch.nn as nn
import os
import gdown
from models.vgg11 import VGG11Encoder
from models.classification import VGG11Classifier
from models.localization import VGG11Localizer
from models.segmentation import VGG11UNet

class MultiTaskPerceptionModel(nn.Module):
    def __init__(self, num_breeds: int = 37, seg_classes: int = 3, in_channels: int = 3):
        super().__init__()
        
        os.makedirs("checkpoints", exist_ok=True)
        classifier_path = "checkpoints/classifier.pth"
        localizer_path = "checkpoints/localizer.pth"
        unet_path = "checkpoints/unet.pth"

        # Using your actual Drive IDs from the logs
        try:
            if not os.path.exists(classifier_path):
                gdown.download(id="1USwj99UBcMDHsnc0ekGPxOxcoH_AN3Io", output=classifier_path, quiet=False)
            if not os.path.exists(localizer_path):
                gdown.download(id="1cM3dWpAUpoK3LGRKw4X4bsV40TJTX8Gj", output=localizer_path, quiet=False)
            if not os.path.exists(unet_path):
                gdown.download(id="15w7wccNj-pjY7umfXrAm7yOywbjIjuj6", output=unet_path, quiet=False)
        except Exception as e:
            print(f"Download warning: {e}")

        # Initialise and Load
        self.full_cls = VGG11Classifier(num_classes=num_breeds, in_channels=in_channels)
        self.full_cls.load_state_dict(torch.load(classifier_path, map_location='cpu'))
        
        self.full_loc = VGG11Localizer(in_channels=in_channels)
        self.full_loc.load_state_dict(torch.load(localizer_path, map_location='cpu'))
        
        self.full_seg = VGG11UNet(num_classes=seg_classes, in_channels=in_channels)
        self.full_seg.load_state_dict(torch.load(unet_path, map_location='cpu'))

        # Share the backbone
        self.backbone = self.full_cls.encoder
        self.classification_head = self.full_cls.classifier
        self.localization_head = self.full_loc.head
        self.segmentation_decoder = self.full_seg

    def forward(self, x):
        bottleneck, skips = self.backbone(x, return_features=True)
        return {
            'classification': self.classification_head(torch.flatten(bottleneck, 1)),
            'localization': self.localization_head(bottleneck),
            'segmentation': self.segmentation_decoder.forward_with_features(bottleneck, skips)
        }