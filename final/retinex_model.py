"""Model 2: Retinex-style frequency-split CNN with a half-resolution illumination path.

Each block splits features into a Gaussian low-pass part (illumination) and the residual high-pass
part (reflectance/detail), processes them separately, fuses them and applies channel attention.
Blocks run at half resolution (large receptive field, cheap); a full-resolution skip path keeps detail.
The low-pass is a separable Gaussian blur (the spatial equivalent of a Gaussian filter in the frequency
domain), which is fast and independent of image size.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianLowPass(nn.Module):
    def __init__(self, ch, ksize=15, sigma=3.0):
        super().__init__()
        ax = torch.arange(ksize, dtype=torch.float32) - ksize // 2
        g = torch.exp(-ax ** 2 / (2 * sigma ** 2))
        g = g / g.sum()
        self.register_buffer("kx", g.view(1, 1, 1, ksize).expand(ch, 1, 1, ksize).contiguous())
        self.register_buffer("ky", g.view(1, 1, ksize, 1).expand(ch, 1, ksize, 1).contiguous())
        self.pad, self.ch = ksize // 2, ch

    def forward(self, x):
        x = F.pad(x, (self.pad,) * 4, mode="reflect")
        x = F.conv2d(x, self.kx, groups=self.ch)
        return F.conv2d(x, self.ky, groups=self.ch)


class ChannelAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(c, max(c // 4, 4), 1, bias=False), nn.ReLU(inplace=True),
                                nn.Conv2d(max(c // 4, 4), c, 1, bias=False), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(self.gap(x))


class RetinexBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.lpf = GaussianLowPass(c)
        self.ill = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), nn.ReLU(inplace=True))
        self.ref = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), nn.LeakyReLU(0.2, inplace=True))
        self.attn = ChannelAttention(c)
        self.proj = nn.Conv2d(2 * c, c, 3, 1, 1)

    def forward(self, x):
        low = self.lpf(x)
        fused = self.proj(torch.cat([self.ill(low), self.ref(x - low)], 1))
        return x + self.attn(fused)


class FrequencyRetinexNet(nn.Module):
    def __init__(self, C=32, n_blocks=4):
        super().__init__()
        self.stem = nn.Conv2d(3, C, 3, 1, 1)
        self.down = nn.Sequential(nn.Conv2d(C, 2 * C, 3, 2, 1), nn.LeakyReLU(0.1, inplace=True))
        self.blocks = nn.Sequential(*[RetinexBlock(2 * C) for _ in range(n_blocks)])
        self.up_proj = nn.Conv2d(2 * C, C, 3, 1, 1)
        self.fuse = nn.Sequential(nn.Conv2d(2 * C, C, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True))
        self.to_rgb = nn.Conv2d(C, 3, 3, 1, 1)

    def forward(self, x):
        H, W = x.shape[-2:]
        xp = F.pad(x, (0, W % 2, 0, H % 2), mode="reflect")          # even size for the stride-2 path
        f = self.stem(xp)
        g = self.blocks(self.down(f))
        g = F.interpolate(g, size=f.shape[-2:], mode="bilinear", align_corners=False)
        g = self.up_proj(g)
        out = (xp + self.to_rgb(self.fuse(torch.cat([f, g], 1))))[..., :H, :W]
        # no clamp while training (a clamp would zero the gradient of dark pixels)
        return out if self.training else out.clamp(0.0, 1.0)


def load_retinex(path, device):
    """Rebuilds the network size (channels, blocks) from the weight file itself."""
    state = torch.load(path, map_location=device, weights_only=True)
    C = state["stem.weight"].shape[0]
    n_blocks = len({k.split(".")[1] for k in state if k.startswith("blocks.")})
    model = FrequencyRetinexNet(C, n_blocks).to(device)
    model.load_state_dict(state)
    return model.eval()
