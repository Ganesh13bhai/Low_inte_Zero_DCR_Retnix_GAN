"""Shared Zero-DCE module: model, losses, loading and inference helpers.

Every script (train / evaluate / app) imports from here, so the architecture and the
inference path are defined exactly once. State-dict keys (conv1..conv7) are identical
to your old DCENet, so zero_dce_baseline.pth and zero_dce_fivek_perfected.pth still load.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF

EST_SIZE = 256  # resolution at which curve parameters are estimated (= training resolution)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ------------------------------------------------------------------ model
class DCENet(nn.Module):
    """7-layer DCE-Net. Predicts 24 curve maps (8 iterations x RGB) and applies
    LE(x) = x + a * x * (1 - x) iteratively.

    The network always sees an EST_SIZE x EST_SIZE input. For other sizes the image is
    resized for estimation only, and the curve maps are upsampled to full resolution
    one iteration at a time (low memory), so enhancement happens at native resolution.
    """

    def __init__(self, n_iter=8, est_size=EST_SIZE):
        super().__init__()
        self.n_iter = n_iter
        self.est_size = est_size
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(3, 32, 3, 1, 1)
        self.conv2 = nn.Conv2d(32, 32, 3, 1, 1)
        self.conv3 = nn.Conv2d(32, 32, 3, 1, 1)
        self.conv4 = nn.Conv2d(32, 32, 3, 1, 1)
        self.conv5 = nn.Conv2d(64, 32, 3, 1, 1)
        self.conv6 = nn.Conv2d(64, 32, 3, 1, 1)
        self.conv7 = nn.Conv2d(64, 3 * n_iter, 3, 1, 1)
        for m in self.modules():  # same init as the official implementation
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)

    def _estimation_input(self, x):
        H, W = x.shape[-2:]
        s = self.est_size
        if (H, W) == (s, s):
            return x
        # 'area' behaves like an anti-aliased downscale (closer to PIL's Resize used when caching)
        if H * W <= s * s:
            return F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False)
        # Area downscale. MPS only supports it when H and W are divisible by s, so run
        # it on the CPU otherwise (cheap: it is a single resize per image).
        if x.device.type == "mps" and (H % s or W % s):
            return F.interpolate(x.cpu(), size=(s, s), mode="area").to(x.device)
        return F.interpolate(x, size=(s, s), mode="area")

    def forward(self, x):
        H, W = x.shape[-2:]
        xi = self._estimation_input(x)
        x1 = self.relu(self.conv1(xi))
        x2 = self.relu(self.conv2(x1))
        x3 = self.relu(self.conv3(x2))
        x4 = self.relu(self.conv4(x3))
        x5 = self.relu(self.conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.conv6(torch.cat([x2, x5], 1)))
        curves = torch.tanh(self.conv7(torch.cat([x1, x6], 1)))  # (B, 24, est, est)

        out = x
        for i in range(self.n_iter):
            a = curves[:, 3 * i:3 * i + 3]
            if a.shape[-2:] != (H, W):
                a = F.interpolate(a, size=(H, W), mode="bilinear", align_corners=False)
            out = out + a * out * (1.0 - out)
        if not self.training:
            out = out.clamp(0.0, 1.0)
        return out, curves


# ------------------------------------------------------------------ losses (official formulations)
class SpatialConsistencyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        k = {
            "left": [[0, 0, 0], [-1, 1, 0], [0, 0, 0]],
            "right": [[0, 0, 0], [0, 1, -1], [0, 0, 0]],
            "up": [[0, -1, 0], [0, 1, 0], [0, 0, 0]],
            "down": [[0, 0, 0], [0, 1, 0], [0, -1, 0]],
        }
        for name, v in k.items():
            self.register_buffer(name, torch.tensor(v, dtype=torch.float32).view(1, 1, 3, 3))
        self.pool = nn.AvgPool2d(4)

    def forward(self, org, enh):
        o = self.pool(org.mean(1, keepdim=True))
        e = self.pool(enh.mean(1, keepdim=True))
        total = 0.0
        for name in ("left", "right", "up", "down"):
            k = getattr(self, name)
            total = total + (F.conv2d(o, k, padding=1) - F.conv2d(e, k, padding=1)).pow(2)
        return total.mean()


class ExposureControlLoss(nn.Module):
    def __init__(self, patch=16, target=0.6):
        super().__init__()
        self.pool = nn.AvgPool2d(patch)
        self.target = target

    def forward(self, enh):
        return (self.pool(enh.mean(1, keepdim=True)) - self.target).pow(2).mean()


class ColorConstancyLoss(nn.Module):
    def forward(self, enh):
        r, g, b = enh.mean((2, 3)).unbind(1)
        d = (r - g).pow(2).pow(2) + (r - b).pow(2).pow(2) + (g - b).pow(2).pow(2)
        return (d + 1e-8).sqrt().mean()  # eps avoids an infinite sqrt gradient at 0


class IlluminationSmoothnessLoss(nn.Module):
    def forward(self, a):
        B, _, H, W = a.shape
        h_tv = (a[:, :, 1:, :] - a[:, :, :-1, :]).pow(2).sum()
        w_tv = (a[:, :, :, 1:] - a[:, :, :, :-1]).pow(2).sum()
        c_h = a.shape[1] * (H - 1) * W
        c_w = a.shape[1] * H * (W - 1)
        return 2 * (h_tv / c_h + w_tv / c_w) / B


# ------------------------------------------------------------------ helpers
def load_model(weights_path, device):
    model = DCENet().to(device)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def enhance_pil(model, pil_img, device):
    """Returns (enhanced PIL image at native resolution, curve maps tensor (1,24,256,256))."""
    x = TF.to_tensor(pil_img.convert("RGB")).unsqueeze(0).to(device)
    out, curves = model(x)
    return TF.to_pil_image(out.squeeze(0).cpu()), curves.cpu()