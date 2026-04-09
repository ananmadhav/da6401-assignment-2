import torch
import torch.nn as nn
from models.vgg11 import VGG11Encoder

class VGG11UNet(nn.Module):
    def __init__(self, num_classes: int = 3, in_channels: int = 3):
        super().__init__()
        self.encoder = VGG11Encoder(in_channels=in_channels)
        
        self.up5 = nn.ConvTranspose2d(512, 512, kernel_size=2, stride=2)
        self.dec5 = self._make_dec_block(1024, 512) # 512 (up) + 512 (skip)

        self.up4 = nn.ConvTranspose2d(512, 512, kernel_size=2, stride=2)
        self.dec4 = self._make_dec_block(1024, 512) # 512 (up) + 512 (skip)

        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = self._make_dec_block(512, 256) # 256 (up) + 256 (skip)

        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = self._make_dec_block(256, 128) # 128 (up) + 128 (skip)

        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = self._make_dec_block(128, 64) # 64 (up) + 64 (skip)

        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def _make_dec_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bottleneck, skips = self.encoder(x, return_features=True)

        x = self.up5(bottleneck)
        x = torch.cat([x, skips["skip5"]], dim=1)
        x = self.dec5(x)

        x = self.up4(x)
        x = torch.cat([x, skips["skip4"]], dim=1)
        x = self.dec4(x)

        x = self.up3(x)
        x = torch.cat([x, skips["skip3"]], dim=1)
        x = self.dec3(x)

        x = self.up2(x)
        x = torch.cat([x, skips["skip2"]], dim=1)
        x = self.dec2(x)

        x = self.up1(x)
        x = torch.cat([x, skips["skip1"]], dim=1)
        x = self.dec1(x)

        return self.final_conv(x)