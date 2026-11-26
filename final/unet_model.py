"""U-Net used by the supervised model (identical to the class in train_supervised.py)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.LeakyReLU(0.1, True),
                         nn.Conv2d(o, o, 3, padding=1), nn.LeakyReLU(0.1, True))


class UNet(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.e1, self.e2 = block(3, c), block(c, 2 * c)
        self.e3, self.e4 = block(2 * c, 4 * c), block(4 * c, 8 * c)
        self.d3, self.d2, self.d1 = block(12 * c, 4 * c), block(6 * c, 2 * c), block(3 * c, c)
        self.out = nn.Conv2d(c, 3, 1)

    def forward(self, x):
        H, W = x.shape[-2:]
        xp = F.pad(x, (0, (-W) % 8, 0, (-H) % 8), mode="reflect")
        up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)
        e1 = self.e1(xp)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([up(e4), e3], 1))
        d2 = self.d2(torch.cat([up(d3), e2], 1))
        d1 = self.d1(torch.cat([up(d2), e1], 1))
        return torch.sigmoid(self.out(d1))[..., :H, :W]
