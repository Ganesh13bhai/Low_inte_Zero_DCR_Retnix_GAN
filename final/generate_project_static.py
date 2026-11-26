"""Evaluate available enhancement models and generate project_static.csv.

Run from the project root:
    python final/generate_project_static.py
"""
import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

from models_io import enhance_any, get_device, load_any

MODEL_FILES = (
    ("zero_dce_fivek_perfected.pth", "Zero-DCE (FiveK)"),
    ("frequency_retinexformer_fivek_13ep.pth", "Freq-Retinexformer"),
    ("frequency_retinexformer_fivek.pth", "Freq-Retinexformer"),
    ("zero_dce_v3.pth", "Zero-DCE v3"),
    ("zero_dce_baseline.pth", "Zero-DCE baseline"),
    ("unet_lol_best.pth", "U-Net"),
    ("retinex_lol_best.pth", "Model 2 (Retinex)"),
    ("retinex_gan_best.pth", "Retinex-GAN"),
)
METRICS = ("ssim", "psnr", "mae")


# ==========================================
# FALLBACK ARCHITECTURE FOR MODEL 2
# ==========================================
class FFTGaussianLowPass(nn.Module):
    def __init__(self, sigma=2.0):
        super().__init__()
        self.sigma = sigma

    def forward(self, x):
        B, C, H, W = x.shape
        X = torch.fft.rfft2(x.float(), norm="ortho")
        fy = torch.fft.fftfreq(H, device=x.device)
        fx = torch.fft.rfftfreq(W, device=x.device)
        r_sq = fy[:, None] ** 2 + fx[None, :] ** 2
        mask = torch.exp(-r_sq / (2 * (self.sigma / max(H, W)) ** 2)).to(X.device)
        return torch.fft.irfft2(X * mask, s=(H, W), norm="ortho").to(x.dtype)


class ChannelAttentionBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(c, c // 4, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(c // 4, c, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(self.gap(x))


class RetinexTransformerBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.lpf = FFTGaussianLowPass(sigma=3.0)
        self.conv_ill = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), nn.ReLU(inplace=True))
        self.conv_ref = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1), nn.LeakyReLU(0.2, inplace=True)
        )
        self.attn = ChannelAttentionBlock(c)
        self.proj = nn.Conv2d(c * 2, c, 3, 1, 1)

    def forward(self, x):
        x_low = self.lpf(x)
        ill = self.conv_ill(x_low)
        ref = self.conv_ref(x - x_low)
        return x + self.attn(self.proj(torch.cat([ill, ref], dim=1)))


class FrequencyRetinexformer(nn.Module):
    def __init__(self, C=48, n_blocks=4):
        super().__init__()
        self.stem = nn.Conv2d(3, C, 3, 1, 1)
        self.blocks = nn.Sequential(
            *[RetinexTransformerBlock(C) for _ in range(n_blocks)]
        )
        self.to_rgb = nn.Conv2d(C, 3, 3, 1, 1)

    def forward(self, x):
        return (x + self.to_rgb(self.blocks(self.stem(x)))).clamp(0.0, 1.0)


def smart_load(weight_path, device):
    """Loads via models_io or falls back to FrequencyRetinexformer if needed."""
    fname = weight_path.name
    if "retinexformer" in fname:
        model = FrequencyRetinexformer(C=48, n_blocks=4).to(device)
        state = torch.load(str(weight_path), map_location=device, weights_only=True)
        model.load_state_dict(state)
        return model.eval()
    return load_any(str(weight_path), device)


@torch.no_grad()
def smart_enhance(model, pil_image, device):
    """Runs inference cleanly across both models_io models and FrequencyRetinexformer."""
    if isinstance(model, FrequencyRetinexformer):
        x = TF.to_tensor(pil_image.convert("RGB")).unsqueeze(0).to(device)
        out = model(x).clamp(0.0, 1.0).squeeze(0).cpu()
        return TF.to_pil_image(out), None
    return enhance_any(model, pil_image, device)


# ==========================================
# DATASET & METRIC HELPERS
# ==========================================
def matched_pairs(dataset_dir):
    low_dir = dataset_dir / "low"
    high_dir = dataset_dir / "high"
    if not low_dir.is_dir() or not high_dir.is_dir():
        raise FileNotFoundError(
            f"Expected paired image folders at {low_dir} and {high_dir}."
        )
    return [
        (low_path, high_dir / low_path.name)
        for low_path in sorted(low_dir.glob("*.png"))
        if (high_dir / low_path.name).is_file()
    ]


def image_metrics(image, ground_truth):
    return {
        "ssim": float(
            structural_similarity(
                ground_truth, image, channel_axis=2, data_range=1.0
            )
        ),
        "psnr": float(peak_signal_noise_ratio(ground_truth, image, data_range=1.0)),
        "mae": float(np.abs(ground_truth - image).mean() * 255.0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "data" / "lol_eval15",
        help="Folder containing matching low/ and high/ image folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "project_static.csv",
        help="CSV report path (default: project_static.csv in the project root).",
    )
    args = parser.parse_args()

    pairs = matched_pairs(args.dataset)
    if not pairs:
        raise SystemExit(f"No matching PNG pairs found in {args.dataset}.")

    # Deduplicate labels if multiple Retinexformer checkpoint names exist
    available = []
    seen_labels = set()
    for filename, label in MODEL_FILES:
        path = PROJECT_ROOT / filename
        if path.is_file() and label not in seen_labels:
            available.append((path, label))
            seen_labels.add(label)

    if not available:
        raise SystemExit(f"No supported model weights found in {PROJECT_ROOT}.")

    device = get_device()
    models = [
        (label, smart_load(weight_path, device))
        for weight_path, label in available
    ]
    model_names = [label for label, _ in models]
    metrics = {
        "Unenhanced Input": {metric: [] for metric in METRICS},
        **{name: {metric: [] for metric in METRICS} for name in model_names},
    }

    for low_path, high_path in tqdm(pairs, desc=f"Evaluating {args.dataset.name}"):
        with Image.open(low_path) as source:
            low_image = source.convert("RGB")
        with Image.open(high_path) as target:
            ground_truth = np.asarray(target.convert("RGB"), dtype=np.float32) / 255.0
        low_array = np.asarray(low_image, dtype=np.float32) / 255.0
        if low_array.shape != ground_truth.shape:
            print(f"Skipping mismatched image dimensions: {low_path.name}")
            continue

        for metric, value in image_metrics(low_array, ground_truth).items():
            metrics["Unenhanced Input"][metric].append(value)

        for name, model in models:
            enhanced, _ = smart_enhance(model, low_image, device)
            enhanced_array = np.asarray(enhanced, dtype=np.float32) / 255.0
            for metric, value in image_metrics(enhanced_array, ground_truth).items():
                metrics[name][metric].append(value)

    image_count = len(metrics["Unenhanced Input"]["ssim"])
    if image_count == 0:
        raise SystemExit("No same-size image pairs were available to evaluate.")

    means = {
        name: {
            metric: float(np.mean(values[metric]))
            for metric in METRICS
        }
        for name, values in metrics.items()
    }

    best_ssim = max(model_names, key=lambda name: means[name]["ssim"])
    best_psnr = max(model_names, key=lambda name: means[name]["psnr"])
    best_mae = min(model_names, key=lambda name: means[name]["mae"])

    # ==========================================
    # 1. SAVE STRUCTURED CSV REPORT
    # ==========================================
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report_rows = [
        ["FINAL EVALUATION RESULTS"],
        ["Comparison", " vs ".join(model_names)],
        ["Dataset", str(args.dataset)],
        ["Paired images evaluated", image_count],
        ["Device", str(device)],
        [],
        ["Evaluation Metric", *means],
        ["Mean SSIM"] + [f"{means[name]['ssim']:.4f}" for name in means],
        ["Mean PSNR"] + [f"{means[name]['psnr']:.4f}" for name in means],
        ["Mean MAE"] + [f"{means[name]['mae']:.4f}" for name in means],
        [],
        ["MODEL PERFORMANCE"],
        ["Metric", "Best Value", "Best Model"],
        ["Best SSIM", f"{means[best_ssim]['ssim']:.4f}", best_ssim],
        ["Best PSNR", f"{means[best_psnr]['psnr']:.4f}", best_psnr],
        ["Best MAE", f"{means[best_mae]['mae']:.4f}", best_mae],
    ]
    with args.output.open("w", newline="", encoding="utf-8") as report_file:
        csv.writer(report_file).writerows(report_rows)

    # ==========================================
    # 2. CLEAN CONSOLE TABLE OUTPUT
    # ==========================================
    col_names = list(means.keys())
    col_widths = [max(len(name) + 2, 14) for name in col_names]
    label_width = 22
    total_width = max(78, label_width + sum(col_widths))
    line = "=" * total_width

    print("\n" + line)
    print("FINAL EVALUATION RESULTS")
    print(" vs ".join(model_names))
    print(line)

    header = f"{'Evaluation Metric':<{label_width}}" + "".join(
        f"{name:>{w}}" for name, w in zip(col_names, col_widths)
    )
    print(header)

    metric_rows = [
        ("Mean SSIM", "ssim"),
        ("Mean PSNR", "psnr"),
        ("Mean MAE", "mae"),
    ]
    for row_label, key in metric_rows:
        row_str = f"{row_label:>{label_width}}" + "".join(
            f"{means[name][key]:>{w}.4f}" for name, w in zip(col_names, col_widths)
        )
        print(row_str)

    print("\n" + line)
    print("MODEL PERFORMANCE")
    print(line)
    print("SSIM: Higher value is better")
    print("PSNR: Higher value is better")
    print("MAE : Lower value is better\n")
    print(f"Best SSIM: {best_ssim}")
    print(f"Best PSNR: {best_psnr}")
    print(f"Best MAE : {best_mae}\n")
    print("Saved comparison table:")
    print(f"{args.output.resolve()}\n")


if __name__ == "__main__":
    main()