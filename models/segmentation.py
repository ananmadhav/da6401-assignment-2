import torch
import torch.nn as nn
from models.vgg11 import VGG11Encoder

class VGG11UNet(nn.Module):
    def __init__(self, num_classes: int = 3, in_channels: int = 3):
        super().__init__()
        # FIX: Changed VGG11 to VGG11Encoder
        self.encoder = VGG11Encoder(in_channels=in_channels)
        
        # Decoder / Upsampling layers
        self.up5 = nn.ConvTranspose2d(512, 512, kernel_size=2, stride=2)
        self.dec5 = self._make_dec(1024, 512)
        self.up4 = nn.ConvTranspose2d(512, 512, kernel_size=2, stride=2)
        self.dec4 = self._make_dec(1024, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = self._make_dec(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = self._make_dec(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = self._make_dec(128, 64)
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def _make_dec(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        bottleneck, skips = self.encoder(x, return_features=True)
        return self.forward_with_features(bottleneck, skips)

    def forward_with_features(self, bottleneck, skips):
        x = self.dec5(torch.cat([self.up5(bottleneck), skips["skip5"]], 1))
        x = self.dec4(torch.cat([self.up4(x), skips["skip4"]], 1))
        x = self.dec3(torch.cat([self.up3(x), skips["skip3"]], 1))
        x = self.dec2(torch.cat([self.up2(x), skips["skip2"]], 1))
        x = self.dec1(torch.cat([self.up1(x), skips["skip1"]], 1))
        return self.final_conv(x)