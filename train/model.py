"""A small network that gives every pixel of a photo one of 6 classes.

Encoder: MobileNetV3, already trained on ImageNet (1.3 million everyday photos). It turns the photo
into ever smaller maps that know more and more: edges, then textures, then "this is a window".
Decoder: goes back up to a quarter of the size, and the rest is interpolated. At each step it is given the encoder's map of that size (a skip
connection, the idea of U-Net), because the small maps know what is there but not exactly where.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from data import CLASSES

# Encoder layer -> its channels, at 1/4, 1/8, 1/16 and 1/32 of the photo's size. Also using the 1/2 size
# map made a step 5 times slower (1.59 s instead of 0.31 s) because it no longer fitted into 4 GB.
TAPS = {3: 24, 6: 40, 12: 112, 16: 960}


def block(into, out):
    """Depthwise separable convolution: one filter per channel, then a 1x1 mix. About 8 times fewer
    weights than a normal 3x3 convolution, which keeps the model small enough for a web demo."""
    return nn.Sequential(
        nn.Conv2d(into, into, 3, padding=1, groups=into, bias=False), nn.BatchNorm2d(into), nn.Hardswish(),
        nn.Conv2d(into, out, 1, bias=False), nn.BatchNorm2d(out), nn.Hardswish())


class FacadeNet(nn.Module):
    def __init__(self, pretrained=True, width=96):
        super().__init__()
        self.encoder = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None).features
        channels = list(TAPS.values())
        self.narrow = nn.ModuleList(nn.Sequential(nn.Conv2d(c, width, 1, bias=False), nn.BatchNorm2d(width)) for c in channels)
        # Deciding "door or window" needs more than a close-up: this adds a summary of the whole photo.
        self.context = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, width, 1), nn.Hardswish())
        self.merge = nn.ModuleList(block(width, width) for _ in channels[:-1])
        self.drop = nn.Dropout2d(0.2)
        self.head = nn.Conv2d(width, len(CLASSES), 1)

    def forward(self, x):
        size, maps = x.shape[-2:], []
        for i, layer in enumerate(self.encoder):
            x = layer(x)
            if i in TAPS:
                maps.append(x)
        maps = [n(m) for n, m in zip(self.narrow, maps)]
        x = maps[-1] + self.context(maps[-1])
        for m, merge in zip(maps[-2::-1], list(self.merge)[::-1]):        # from the smallest map up
            x = merge(F.interpolate(x, size=m.shape[-2:], mode="bilinear", align_corners=False) + m)
        return F.interpolate(self.head(self.drop(x)), size=size, mode="bilinear", align_corners=False)


if __name__ == "__main__":
    net = FacadeNet(pretrained=False)
    print(net(torch.zeros(2, 3, 512, 512)).shape, f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f} million weights")
