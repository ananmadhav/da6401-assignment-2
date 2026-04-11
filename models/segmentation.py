import torch
import torch.nn as nn
from models.vgg11 import VGG11Encoder

class VGG11UNet(nn.Module):
    def __init__(self, num_classes: int = 3, in_channels: int = 3):
        super(VGG11UNet, self).__init__()
        
        # Load the pre-trained encoder we just fixed
        self.encoder = VGG11Encoder(in_channels=in_channels)
        
        # Upsampling / Decoder Blocks
        # Each block: Up-conv -> Concatenate with skip -> Conv block
        
        # Block 5: 512 (bottleneck) -> 512. After concat with skip5 (512), input is 1024.
        self.up5 = nn.ConvTranspose2d(512, 512, kernel_size=2, stride=2)
        self.dec5 = self._make_dec_block(1024, 512)
        
        # Block 4: 512 -> 512. After concat with skip4 (512), input is 1024.
        self.up4 = nn.ConvTranspose2d(512, 512, kernel_size=2, stride=2)
        self.dec4 = self._make_dec_block(1024, 512)
        
        # Block 3: 512 -> 256. After concat with skip3 (256), input is 512.
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = self._make_dec_block(512, 256)
        
        # Block 2: 256 -> 128. After concat with skip2 (128), input is 256.
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = self._make_dec_block(256, 128)
        
        # Block 1: 128 -> 64. After concat with skip1 (64), input is 128.
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = self._make_dec_block(128, 64)
        
        # Final prediction layer (1x1 convolution)
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def _make_dec_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )

    def forward_with_features(self, bottleneck, skips):
        """
        This method is required for the MultiTaskPerceptionModel to work 
        without re-running the encoder.
        """
        # Decoding path with skip connections
        d5 = self.up5(bottleneck)
        x = self.dec5(torch.cat([d5, skips["skip5"]], dim=1))
        
        d4 = self.up4(x)
        x = self.dec4(torch.cat([d4, skips["skip4"]], dim=1))
        
        d3 = self.up3(x)
        x = self.dec3(torch.cat([d3, skips["skip3"]], dim=1))
        
        d2 = self.up2(x)
        x = self.dec2(torch.cat([d2, skips["skip2"]], dim=1))
        
        d1 = self.up1(x)
        x = self.dec1(torch.cat([d1, skips["skip1"]], dim=1))
        
        return self.final_conv(x)

    def forward(self, x):
        # Full pass for standalone segmentation training
        bottleneck, skips = self.encoder(x, return_features=True)
        return self.forward_with_features(bottleneck, skips)