"""Evaluate on the held-out FiveK images (last 500, sorted) with the SAME inference path as the app.

Reports mean brightness before/after, and clipping statistics.
If paired LOL ground truth exists (data/lol/high), also reports PSNR / SSIM on the last 250 pairs.

Usage:
    python evaluate.py --weights zero_dce_v2.pth
    python evaluate.py --weights zero_dce_fivek_perfected.pth --out predictions/old
"""
import argparse
import glob
import os

import numpy as np
from PIL import Image
from tqdm import tqdm

from zero_dce import get_device, load_model, enhance_pil


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(1.0 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="zero_dce_v2.pth")
    ap.add_argument("--out", default="predictions/zero_dce_v2")
    ap.add_argument("--fivek", default="data/fivek/input/*.png")
    ap.add_argument("--lol-low", default="data/lol/low/*.png")
    ap.add_argument("--lol-high", default="data/lol/high/*.png")
    args = ap.parse_args()

    device = get_device()
    model = load_model(args.weights, device)
    os.makedirs(args.out, exist_ok=True)
    print(f"Weights: {args.weights} | device: {device}")

    # ---- FiveK held-out set (non-reference statistics)
    test_paths = sorted(glob.glob(args.fivek))[-500:]
    b_in, b_out, clip_hi = [], [], []
    for p in tqdm(test_paths, desc="FiveK held-out"):
        img = Image.open(p).convert("RGB")
        enh, _ = enhance_pil(model, img, device)
        enh.save(os.path.join(args.out, f"enhanced_{os.path.basename(p)}"))
        a, e = np.asarray(img, np.float32) / 255, np.asarray(enh, np.float32) / 255
        b_in.append(a.mean()); b_out.append(e.mean()); clip_hi.append((e > 0.98).mean())
    if test_paths:
        print(f"\nFiveK held-out ({len(test_paths)} images)")
        print(f"  mean brightness  : {np.mean(b_in) * 100:.1f}% -> {np.mean(b_out) * 100:.1f}%")
        print(f"  saturated pixels : {np.mean(clip_hi) * 100:.2f}% (>0.98)")

    # ---- LOL paired evaluation (optional)
    lows, highs = sorted(glob.glob(args.lol_low)), sorted(glob.glob(args.lol_high))
    if lows and len(lows) == len(highs):
        try:
            from skimage.metrics import structural_similarity as ssim
        except ImportError:
            ssim = None
            print("\n(install scikit-image for SSIM: pip install scikit-image)")
        ps, ss = [], []
        for lp, hp in tqdm(list(zip(lows, highs))[-250:], desc="LOL paired"):
            enh, _ = enhance_pil(model, Image.open(lp).convert("RGB"), device)
            e = np.asarray(enh, np.float32) / 255
            g = np.asarray(Image.open(hp).convert("RGB"), np.float32) / 255
            if e.shape != g.shape:
                continue
            ps.append(psnr(e, g))
            if ssim:
                ss.append(ssim(e, g, channel_axis=2, data_range=1.0))
        if ps:
            print(f"\nLOL held-out ({len(ps)} pairs)  PSNR {np.mean(ps):.2f} dB"
                  + (f"  SSIM {np.mean(ss):.4f}" if ss else ""))
    else:
        print("\nLOL ground-truth folder not found/matched; skipped PSNR/SSIM.")


if __name__ == "__main__":
    main()
