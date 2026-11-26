"""Gradio demo with a weights dropdown, so old/new models can be compared without editing code."""
import os
import glob

import numpy as np
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import gradio as gr

from models_io import get_device, load_any as load_model, enhance_any as enhance_pil

SERVER_PORT = 7860

# Every .pth file next to this script (v3, v3_check, v2, perfected, baseline, ...) appears in the dropdown.
PREFERRED = "zero_dce_fivek_perfected.pth"   # default selection
available = sorted(glob.glob("*.pth"))
if PREFERRED in available:
    available.remove(PREFERRED)
    available.insert(0, PREFERRED)
if not available:
    raise SystemExit("No weights file found next to app.py.")

device = get_device()
_models = {}


def get_model(name):
    if name not in _models:
        _models[name] = load_model(name, device)
    return _models[name]


get_model(available[0])
print(f"Available weights: {available} | device: {device}")


def run(img, weights):
    if img is None:
        return None, None, "Please upload an image."
    img = img.convert("RGB")
    w, h = img.size
    enh, curves = enhance_pil(get_model(weights), img, device)

    if curves is None:          # the supervised U-Net has no curve maps
        curve_vis = None
    else:
        mean_curve = curves.abs().mean(1, keepdim=True)
        mean_curve = (mean_curve - mean_curve.min()) / (mean_curve.max() - mean_curve.min() + 1e-8)
        mean_curve = F.interpolate(mean_curve, size=(h, w), mode="bilinear", align_corners=False)
        curve_vis = TF.to_pil_image(mean_curve.squeeze(0))

    os.makedirs("custom_uploads_output", exist_ok=True)
    stem = os.path.splitext(weights)[0]
    enh.save(f"custom_uploads_output/latest_{stem}.png")
    b0 = np.asarray(img, np.float32).mean() / 255 * 100
    b1 = np.asarray(enh, np.float32).mean() / 255 * 100
    stats = (f"Weights: {weights}\nResolution: {w} x {h}px (native)\n"
             f"Mean brightness: {b0:.1f}% -> {b1:.1f}%")
    return enh, curve_vis, stats


with gr.Blocks(title="Zero-DCE Low-Light Enhancer") as demo:
    gr.Markdown("## Zero-DCE Low-Light Enhancement")
    weights_dd = gr.Dropdown(available, value=available[0], label="Model weights")
    with gr.Row():
        inp = gr.Image(type="pil", label="Low-light photo")
        out = gr.Image(type="pil", label="Enhanced")
    with gr.Row():
        cur = gr.Image(type="pil", label="Mean curve-magnitude map")
        txt = gr.Textbox(label="Diagnostics", lines=4)
    gr.Button("Enhance", variant="primary").click(run, [inp, weights_dd], [out, cur, txt])

if __name__ == "__main__":
    demo.launch(server_port=SERVER_PORT)
