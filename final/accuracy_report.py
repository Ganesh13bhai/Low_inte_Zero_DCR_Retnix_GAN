"""Percentage-style accuracy report for Zero-DCE models on paired LOL data.

Image enhancement has no classification "accuracy", so this reports the standard equivalents:
  * SSIM as a percentage (structural similarity to the ground-truth image, 0-100%)
  * PSNR (dB)
  * improvement over the UNENHANCED input (relative SSIM gain %, PSNR gain in dB)
  * win rate: % of images where the enhanced result is closer to the ground truth than the input
All with 95% confidence intervals (bootstrap for means/gains, Wilson for percentages).

Usage
    python accuracy_report.py
    python accuracy_report.py --weights zero_dce_fivek_perfected.pth zero_dce_v3.pth
Datasets (both used if present):
    eval15 : data/lol_eval15/low + high      (standard 15-pair test set)
    lol250 : last 250 sorted of data/lol/low + high (baseline may have seen some of these)
Requires: numpy scipy pillow tqdm scikit-image
"""
import argparse
import csv
import glob
import os

import numpy as np
from PIL import Image
from scipy import stats
from tqdm import tqdm
from skimage.metrics import structural_similarity, peak_signal_noise_ratio


def pair_metrics(img, gt):
    return (peak_signal_noise_ratio(gt, img, data_range=1.0),
            structural_similarity(gt, img, channel_axis=2, data_range=1.0))


def boot_ci(fn, n, n_boot=10000, seed=0):
    """fn maps a (k, n) index array to k statistic values."""
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for s in range(0, n_boot, 1000):
        k = min(1000, n_boot - s)
        vals[s:s + k] = fn(rng.integers(0, n, (k, n)))
    return np.percentile(vals, [2.5, 97.5])


def wilson(k, n):
    ci = stats.binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="wilson")
    return ci.low * 100, ci.high * 100


def collect(low_paths, high_paths, models, device, enhance_pil, name):
    inp_psnr, inp_ssim = [], []
    res = {m: ([], []) for m in models}
    for lp, hp in tqdm(list(zip(low_paths, high_paths)), desc=name):
        low = Image.open(lp).convert("RGB")
        gt = np.asarray(Image.open(hp).convert("RGB"), np.float32) / 255
        x = np.asarray(low, np.float32) / 255
        if x.shape != gt.shape:
            continue
        p, s = pair_metrics(x, gt)
        inp_psnr.append(p); inp_ssim.append(s)
        for m, model in models.items():
            enh, _ = enhance_pil(model, low, device)
            p, s = pair_metrics(np.asarray(enh, np.float32) / 255, gt)
            res[m][0].append(p); res[m][1].append(s)
    return np.array(inp_psnr), np.array(inp_ssim), {m: (np.array(a), np.array(b)) for m, (a, b) in res.items()}


def report(name, inp_psnr, inp_ssim, res, writer, n_boot):
    n = len(inp_ssim)
    print(f"\n{'=' * 84}\n{name}: {n} image pairs\n{'=' * 84}")
    print(f"Unenhanced input:  SSIM {inp_ssim.mean() * 100:5.1f}%   PSNR {inp_psnr.mean():5.2f} dB\n")
    for m, (psnr, ssim) in res.items():
        ssim_ci = boot_ci(lambda i: ssim[i].mean(1) * 100, n, n_boot)
        psnr_ci = boot_ci(lambda i: psnr[i].mean(1), n, n_boot)
        gain_ci = boot_ci(lambda i: (ssim[i].mean(1) - inp_ssim[i].mean(1)) / inp_ssim[i].mean(1) * 100, n, n_boot)
        pgain_ci = boot_ci(lambda i: psnr[i].mean(1) - inp_psnr[i].mean(1), n, n_boot)
        gain = (ssim.mean() - inp_ssim.mean()) / inp_ssim.mean() * 100
        pgain = psnr.mean() - inp_psnr.mean()
        win_s, win_p = (ssim > inp_ssim).sum(), (psnr > inp_psnr).sum()
        ws_ci, wp_ci = wilson(win_s, n), wilson(win_p, n)
        print(f"{m}")
        print(f"  SSIM (structural similarity) : {ssim.mean() * 100:5.1f}%   95% CI [{ssim_ci[0]:5.1f}, {ssim_ci[1]:5.1f}]")
        print(f"  PSNR                         : {psnr.mean():5.2f} dB  95% CI [{psnr_ci[0]:5.2f}, {psnr_ci[1]:5.2f}]")
        print(f"  SSIM gain over input         : {gain:+6.1f}%   95% CI [{gain_ci[0]:+6.1f}, {gain_ci[1]:+6.1f}]")
        print(f"  PSNR gain over input         : {pgain:+6.2f} dB  95% CI [{pgain_ci[0]:+6.2f}, {pgain_ci[1]:+6.2f}]")
        print(f"  Win rate (SSIM > input)      : {win_s / n * 100:5.1f}%   95% CI [{ws_ci[0]:5.1f}, {ws_ci[1]:5.1f}]")
        print(f"  Win rate (PSNR > input)      : {win_p / n * 100:5.1f}%   95% CI [{wp_ci[0]:5.1f}, {wp_ci[1]:5.1f}]\n")
        writer.writerow([name, m, n, f"{ssim.mean() * 100:.2f}", f"{ssim_ci[0]:.2f}", f"{ssim_ci[1]:.2f}",
                         f"{psnr.mean():.3f}", f"{psnr_ci[0]:.3f}", f"{psnr_ci[1]:.3f}",
                         f"{gain:.2f}", f"{gain_ci[0]:.2f}", f"{gain_ci[1]:.2f}",
                         f"{win_s / n * 100:.1f}", f"{ws_ci[0]:.1f}", f"{ws_ci[1]:.1f}",
                         f"{win_p / n * 100:.1f}", f"{wp_ci[0]:.1f}", f"{wp_ci[1]:.1f}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="*", default=None)
    ap.add_argument("--eval15", default="data/lol_eval15")
    ap.add_argument("--lol", default="data/lol")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()

    if not args.weights:
        args.weights = [w for w in ("zero_dce_fivek_perfected.pth", "zero_dce_v3.pth",
                                    "zero_dce_baseline.pth", "unet_lol_best.pth", "retinex_lol_best.pth") if os.path.exists(w)]
    from models_io import get_device, load_any as load_model, enhance_any as enhance_pil
    device = get_device()
    models = {os.path.basename(w): load_model(w, device) for w in args.weights}
    print(f"Models: {list(models)} | device: {device}")

    f = open("accuracy_report.csv", "w", newline="")
    w = csv.writer(f)
    w.writerow(["set", "model", "n", "ssim_pct", "ssim_lo", "ssim_hi", "psnr", "psnr_lo", "psnr_hi",
                "ssim_gain_pct", "gain_lo", "gain_hi", "win_ssim_pct", "win_ssim_lo", "win_ssim_hi",
                "win_psnr_pct", "win_psnr_lo", "win_psnr_hi"])

    for name, folder, tail in (("LOL eval15 (standard test set)", args.eval15, None),
                               ("LOL last-50 (U-Net validation split; baseline not clean)", args.lol, 50)):
        lows = sorted(glob.glob(os.path.join(folder, "low", "*.png")))
        highs = sorted(glob.glob(os.path.join(folder, "high", "*.png")))
        pairs = [(a, b) for a, b in zip(lows, highs) if os.path.basename(a) == os.path.basename(b)]
        if tail:
            pairs = pairs[-tail:]
        if not pairs:
            print(f"\nSkipping {name}: no matching low/high pairs in {folder}")
            continue
        ip, is_, res = collect([p[0] for p in pairs], [p[1] for p in pairs], models, device, enhance_pil, name)
        report(name, ip, is_, res, w, args.boot)

    f.close()
    print("Saved accuracy_report.csv")


if __name__ == "__main__":
    main()
