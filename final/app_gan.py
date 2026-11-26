"""Gradio app for enhancing low-light photos with the trained Retinex-GAN generator.

Run from the ULLSE project root with:
    python final/app_gan.py
"""
import os
import uuid
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from models_io import enhance_any, get_device, load_any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = PROJECT_ROOT / "retinex_gan_best.pth"
OUTPUT_DIR = PROJECT_ROOT / "custom_uploads_output"
SERVER_PORT = 7861

if not WEIGHTS.is_file():
    raise SystemExit(
        f"GAN weights not found: {WEIGHTS}\n"
        "Train the model first with: python final/gan_pipeline.py train"
    )

device = get_device()
model = load_any(str(WEIGHTS), device)
print(f"Loaded {WEIGHTS.name} on {device}")


def enhance_photo(image):
    if image is None:
        return None, None, "Please upload a low-light photo."

    image = image.convert("RGB")
    enhanced, _ = enhance_any(model, image, device)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"gan_{uuid.uuid4().hex}.png"
    enhanced.save(output_path)

    input_brightness = float(np.asarray(image, dtype=np.float32).mean() / 255 * 100)
    output_brightness = float(np.asarray(enhanced, dtype=np.float32).mean() / 255 * 100)
    status = (
        f"Model: {WEIGHTS.name}\n"
        f"Device: {device}\n"
        f"Resolution: {image.width} x {image.height}px\n"
        f"Mean brightness: {input_brightness:.1f}% -> {output_brightness:.1f}%"
    )
    return enhanced, str(output_path), status


with gr.Blocks(title="Retinex-GAN Low-Light Enhancer") as demo:
    gr.Markdown("## Retinex-GAN Low-Light Enhancement\nUpload a dark photo to enhance it with the trained GAN generator.")
    with gr.Row():
        input_image = gr.Image(type="pil", label="Low-light photo")
        output_image = gr.Image(type="pil", label="Enhanced photo")
    with gr.Row():
        enhance_button = gr.Button("Enhance", variant="primary")
        download_file = gr.File(label="Download enhanced image")
    diagnostics = gr.Textbox(label="Details", lines=4)
    enhance_button.click(
        enhance_photo,
        inputs=input_image,
        outputs=[output_image, download_file, diagnostics],
    )


if __name__ == "__main__":
    demo.launch(server_port=SERVER_PORT)
