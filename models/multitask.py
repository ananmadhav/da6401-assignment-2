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
        
        # 1. Define local paths for the autograder
        os.makedirs("checkpoints", exist_ok=True)
        classifier_path = "checkpoints/classifier.pth"
        localizer_path = "checkpoints/localizer.pth"
        unet_path = "checkpoints/unet.pth"

        # 2. STEP 3: GDOWNS (Replace the placeholder IDs with yours)
        # These will download the files directly into the checkpoints folder
        gdown.download(id="1USwj99UBcMDHsnc0ekGPxOxcoH_AN3Io", output=classifier_path, quiet=False)
        gdown.download(id="1cM3dWpAUpoK3LGRKw4X4bsV40TJTX8Gj", output=localizer_path, quiet=False)
        gdown.download(id="15w7wccNj-pjY7umfXrAm7yOywbjIjuj6", output=unet_path, quiet=False)

        # 3. Initialize the heads
        # We use map_location='cpu' because the autograder might not have a GPU
        self.full_cls = VGG11Classifier(num_classes=num_breeds, in_channels=in_channels)
        self.full_cls.load_state_dict(torch.load(classifier_path, map_location='cpu'))
        
        self.full_loc = VGG11Localizer(in_channels=in_channels)
        self.full_loc.load_state_dict(torch.load(localizer_path, map_location='cpu'))
        
        self.full_seg = VGG11UNet(num_classes=seg_classes, in_channels=in_channels)
        self.full_seg.load_state_dict(torch.load(unet_path, map_location='cpu'))

        # 4. Share the backbone (Encoder)
        self.backbone = self.full_cls.encoder
        self.classification_head = self.full_cls.classifier
        self.localization_head = self.full_loc.head
        self.segmentation_decoder = self.full_seg

    def forward(self, x: torch.Tensor):
        # Shared encoder pass
        bottleneck, skips = self.backbone(x, return_features=True)
        
        # Head passes
        # Flattening bottleneck for linear heads (Class/Loc)
        flat_bottleneck = torch.flatten(bottleneck, 1)
        
        return {
            'classification': self.classification_head(flat_bottleneck),
            'localization': self.localization_head(bottleneck),
            'segmentation': self.segmentation_decoder.forward_with_features(bottleneck, skips)
        }