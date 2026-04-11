import torch
import torch.nn as nn
import gdown
import os
from models.vgg11 import VGG11
from models.classification import VGG11Classifier
from models.localization import VGG11Localizer
from models.segmentation import VGG11UNet

class MultiTaskPerceptionModel(nn.Module):
    def __init__(self, num_breeds: int = 37, seg_classes: int = 3, in_channels: int = 3, 
                 classifier_path: str = "checkpoints/classifier.pth", 
                 localizer_path: str = "checkpoints/localizer.pth", 
                 unet_path: str = "checkpoints/unet.pth"):
        super().__init__()
        
        if not os.path.exists(classifier_path):
            gdown.download(id="<classifier.pth drive id>", output=classifier_path, quiet=False)
        if not os.path.exists(localizer_path):
            gdown.download(id="<localizer.pth drive id>", output=localizer_path, quiet=False)
        if not os.path.exists(unet_path):
            gdown.download(id="<unet.pth drive id>", output=unet_path, quiet=False)

        full_classifier = VGG11Classifier(num_classes=num_breeds, in_channels=in_channels)
        full_localizer = VGG11Localizer(in_channels=in_channels)
        full_unet = VGG11UNet(num_classes=seg_classes, in_channels=in_channels)

        cls_ckpt = torch.load(classifier_path, map_location='cpu')
        loc_ckpt = torch.load(localizer_path, map_location='cpu')
        seg_ckpt = torch.load(unet_path, map_location='cpu')

        full_classifier.load_state_dict(cls_ckpt.get('state_dict', cls_ckpt))
        full_localizer.load_state_dict(loc_ckpt.get('state_dict', loc_ckpt))
        full_unet.load_state_dict(seg_ckpt.get('state_dict', seg_ckpt))

        self.backbone = full_classifier.encoder
        self.classification_head = full_classifier.classifier
        self.localization_head = full_localizer.head
        self.segmentation_decoder = full_unet
        
    def forward(self, x: torch.Tensor):
        bottleneck, skips = self.backbone(x, return_features=True)
        class_out = self.classification_head(torch.flatten(bottleneck, 1))
        loc_out = self.localization_head(bottleneck)
        seg_out = self.segmentation_decoder.forward_with_features(bottleneck, skips)

        return {
            'classification': class_out,
            'localization': loc_out,
            'segmentation': seg_out
        }