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
        
        # 1. Initialize all sub-models
        full_cls = VGG11Classifier(num_classes=num_breeds, in_channels=in_channels)
        full_loc = VGG11Localizer(in_channels=in_channels)
        full_seg = VGG11UNet(num_classes=seg_classes, in_channels=in_channels)

        # 2. Load weights if they exist
        for path, model in [(classifier_path, full_cls), 
                            (localizer_path, full_loc), 
                            (unet_path, full_seg)]:
            if os.path.exists(path):
                # Using weights_only=True for security/efficiency
                state_dict = torch.load(path, map_location='cpu', weights_only=True)
                # Handle cases where the dict is wrapped in {'state_dict': ...}
                model.load_state_dict(state_dict.get('state_dict', state_dict))
            else:
                print(f"Warning: Checkpoint {path} not found. Using random weights.")

        # 3. Share the backbone (Encoder)
        # We take the encoder from the classifier as the primary backbone
        self.backbone = full_cls.encoder
        self.classification_head = full_cls.classifier
        self.localization_head = full_loc.head
        self.segmentation_decoder = full_seg # This is the full UNet, we use forward_with_features

    def forward(self, x: torch.Tensor):
        # Multi-task inference
        bottleneck, skips = self.backbone(x, return_features=True)
        
        # Flatten for the linear heads
        flat_bottleneck = torch.flatten(bottleneck, 1)
        
        class_out = self.classification_head(flat_bottleneck)
        loc_out = self.localization_head(bottleneck)
        # For segmentation, we use the custom forward we wrote in VGG11UNet
        seg_out = self.segmentation_decoder.forward_with_features(bottleneck, skips)

        return {
            'classification': class_out,
            'localization': loc_out,
            'segmentation': seg_out
        }