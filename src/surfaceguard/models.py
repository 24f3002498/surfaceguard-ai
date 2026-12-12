"""Model definitions: pretrained U-Net / U-Net++ (segmentation-models-pytorch) and a scratch U-Net."""
import os

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ScratchUNet(nn.Module):
    """Plain grayscale U-Net with an auxiliary image-level classification head."""

    def __init__(self, in_ch=1, n_classes=4, base=32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc1 = DoubleConv(in_ch, c[0])
        self.enc2 = DoubleConv(c[0], c[1])
        self.enc3 = DoubleConv(c[1], c[2])
        self.enc4 = DoubleConv(c[2], c[3])
        self.bottleneck = DoubleConv(c[3], c[4])
        self.pool = nn.MaxPool2d(2)
        self.up4 = nn.ConvTranspose2d(c[4], c[3], 2, stride=2)
        self.dec4 = DoubleConv(c[4], c[3])
        self.up3 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2)
        self.dec3 = DoubleConv(c[3], c[2])
        self.up2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2)
        self.dec2 = DoubleConv(c[2], c[1])
        self.up1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2)
        self.dec1 = DoubleConv(c[1], c[0])
        self.head = nn.Conv2d(c[0], n_classes, 1)
        self.cls_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(c[4], n_classes))

    def forward(self, x):
        x = x[:, :1]
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1), self.cls_head(b)


def build_model(encoder, device="cpu", pretrained=True):
    """encoder: 'scratch', 'unetpp-<encoder>' or a plain smp encoder name such as 'resnet34'."""
    # SURFACEGUARD_NO_PRETRAINED=1 skips the ImageNet download (offline runs, CI smoke tests).
    if os.environ.get("SURFACEGUARD_NO_PRETRAINED"):
        pretrained = False
    weights = "imagenet" if pretrained else None
    aux = dict(pooling="avg", dropout=0.2, classes=4)
    if encoder == "scratch":
        return ScratchUNet(1, 4, 32).to(device)
    if encoder.startswith("unetpp-"):
        return smp.UnetPlusPlus(
            encoder_name=encoder[len("unetpp-"):], encoder_weights=weights,
            in_channels=3, classes=4, aux_params=aux,
        ).to(device)
    return smp.Unet(
        encoder_name=encoder, encoder_weights=weights,
        in_channels=3, classes=4, aux_params=aux,
    ).to(device)
