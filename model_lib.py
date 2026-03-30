import torch
import torch.nn as nn

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        def block(in_c, out_c): return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, 1, 1), nn.BatchNorm2d(out_c), nn.ReLU(),
            nn.Conv2d(out_c, out_c, 3, 1, 1), nn.BatchNorm2d(out_c), nn.ReLU()
        )
        self.enc1 = block(1, 64) 
        self.enc2 = block(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = block(128, 256)
        self.up1 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.dec1 = block(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec2 = block(128, 64)
        self.final = nn.Conv2d(64, 3, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        b = self.bottleneck(self.pool(e2))
        d1 = torch.cat([self.up1(b), e2], dim=1)
        d1 = self.dec1(d1)
        d2 = torch.cat([self.up2(d1), e1], dim=1)
        d2 = self.dec2(d2)
        return torch.sigmoid(self.final(d2))