"""U-Net, Attention U-Net (Oktay et al., 2018) and a ResNet34-encoder U-Net (segmentation_models_pytorch)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class AttentionGate(nn.Module):
    """Additive attention gate: alpha = sigmoid(psi(relu(W_x x + W_g g))); returns x * alpha.
    g is the gating signal from the coarser decoder level (upsampled to x's size)."""

    def __init__(self, c_x, c_g, c_int):
        super().__init__()
        self.wx = nn.Sequential(nn.Conv2d(c_x, c_int, 1, bias=False), nn.BatchNorm2d(c_int))
        self.wg = nn.Sequential(nn.Conv2d(c_g, c_int, 1, bias=True), nn.BatchNorm2d(c_int))
        self.psi = nn.Sequential(nn.Conv2d(c_int, 1, 1, bias=True), nn.BatchNorm2d(1), nn.Sigmoid())
        self.last_alpha = None

    def forward(self, x, g):
        g = F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=False)
        a = self.psi(F.relu(self.wx(x) + self.wg(g), inplace=True))
        self.last_alpha = a.detach()
        return x * a


class UNet(nn.Module):
    """4 down-sampling levels (5 resolutions). widths = base * (1,2,4,8,16). attention=True adds a gate on every skip."""

    def __init__(self, n_classes=3, base=32, attention=False):
        super().__init__()
        w = [base * m for m in (1, 2, 4, 8, 16)]
        self.attention = attention
        self.enc = nn.ModuleList([ConvBlock(3, w[0])] + [ConvBlock(w[i], w[i + 1]) for i in range(4)])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([nn.ConvTranspose2d(w[i + 1], w[i], 2, stride=2) for i in reversed(range(4))])
        self.dec = nn.ModuleList([ConvBlock(2 * w[i], w[i]) for i in reversed(range(4))])
        if attention:
            # gate for skip level i uses the decoder feature one level coarser (w[i+1] channels)
            self.gates = nn.ModuleList([AttentionGate(w[i], w[i + 1], max(w[i] // 2, 8)) for i in reversed(range(4))])
        self.head = nn.Conv2d(w[0], n_classes, 1)

    def forward(self, x):
        skips = []
        for i, blk in enumerate(self.enc):
            x = blk(x if i == 0 else self.pool(x))
            skips.append(x)
        x = skips.pop()
        for j in range(4):
            s = skips.pop()
            if self.attention:
                s = self.gates[j](s, x)
            x = self.dec[j](torch.cat([self.up[j](x), s], 1))
        return self.head(x)


def build_model(name: str, n_classes=3, base=32, pretrained=True):
    if name == "unet":
        return UNet(n_classes, base, attention=False)
    if name == "attunet":
        return UNet(n_classes, base, attention=True)
    if name == "resunet34":
        import segmentation_models_pytorch as smp
        return smp.Unet("resnet34", encoder_weights="imagenet" if pretrained else None, classes=n_classes)
    raise ValueError(name)


def count_params(m):
    return sum(p.numel() for p in m.parameters())
