"""Load and run either a Zero-DCE weight file or the supervised U-Net (file name starting with 'unet')."""
import os

import torch
import torchvision.transforms.functional as TF

from zero_dce import get_device, load_model as _load_dce, enhance_pil as _enhance_dce
from unet_model import UNet


def load_any(path, device):
    if os.path.basename(path).startswith("unet"):
        model = UNet().to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return model.eval()
    return _load_dce(path, device)


@torch.no_grad()
def enhance_any(model, pil_img, device):
    """Returns (enhanced PIL image, curve maps or None for the U-Net)."""
    if isinstance(model, UNet):
        x = TF.to_tensor(pil_img.convert("RGB")).unsqueeze(0).to(device)
        return TF.to_pil_image(model(x).clamp(0, 1).squeeze(0).cpu()), None
    return _enhance_dce(model, pil_img, device)
