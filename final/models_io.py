"""Load and run Zero-DCE weights, the supervised U-Net ('unet*.pth') or Model 2 ('retinex*.pth')."""
import os

import torch
import torchvision.transforms.functional as TF

from zero_dce import get_device, load_model as _load_dce, enhance_pil as _enhance_dce
from unet_model import UNet
from retinex_model import FrequencyRetinexNet, load_retinex


def load_any(path, device):
    name = os.path.basename(path)
    if name.startswith("unet"):
        model = UNet().to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return model.eval()
    if name.startswith("retinex"):
        return load_retinex(path, device)
    return _load_dce(path, device)


@torch.no_grad()
def enhance_any(model, pil_img, device):
    """Returns (enhanced PIL image, curve maps or None for the supervised models)."""
    if isinstance(model, (UNet, FrequencyRetinexNet)):
        x = TF.to_tensor(pil_img.convert("RGB")).unsqueeze(0).to(device)
        return TF.to_pil_image(model(x).clamp(0, 1).squeeze(0).cpu()), None
    return _enhance_dce(model, pil_img, device)
