"""Statistical comparison of several Zero-DCE weight files on the SAME held-out images.

For every image and every model it computes per-image metrics, then reports
  * mean and 95% bootstrap confidence interval per model,
  * paired comparison of each model against a reference model:
      mean difference, 95% bootstrap CI of the difference, paired t-test,
      Wilcoxon signed-rank test (Holm-corrected), Cohen's d_z effect size.

Datasets
  fivek : last 500 sorted FiveK images (never used for training)  -> no ground truth,
          so non-reference metrics (brightness, entropy, noise, colour cast, clipping)
  lol   : last 250 sorted LOL low/high pairs (if data/lol/high exists) -> PSNR and SSIM too

Usage
    python stats_compare.py        # compares perfected, v3, baseline (reference = perfected)
    python stats_compare.py --weights zero_dce_fivek_perfected.pth zero_dce_v3.pth zero_dce_baseline.pth
    python stats_compare.py --weights a.pth b.pth --reference a.pth --boot 10000
Requires: numpy scipy pillow tqdm scikit-image  (pip install scipy scikit-image)
"""
import argparse
import csv
import glob
import os

import numpy as np
from PIL import Image
from scipy import stats
from tqdm import tqdm

# direction of "better" for each metric (None = depends on the goal, no direction implied)
BETTER = {"psnr": "higher", "ssim": "higher", "entropy": "higher", "noise": "lower",
          "color_cast": "lower", "clipped": "lower", "brightness": None}


# ------------------------------------------------------------------ per-image metrics
def _gray(a):
    return a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def noise_sigma(g):
    """Immerkaer's fast noise-level estimate (std of noise, on a 0..1 intensity scale)."""
    c = (g[:-2, :-2] - 2 * g[:-2, 1:-1] + g[:-2, 2:]
         - 2 * g[1:-1, :-2] + 4 * g[1:-1, 1:-1] - 2 * g[1:-1, 2:]
         + g[2:, :-2] - 2 * g[2:, 1:-1] + g[2:, 2:])
    return float(np.sqrt(np.pi / 2) / 6 * np.abs(c).mean())


def entropy(g):
    hist = np.bincount(np.clip((g * 255).round().astype(int), 0, 255).ravel(), minlength=256)
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum())


def image_metrics(enh, gt=None):
    """enh, gt: float32 arrays HxWx3 in [0,1]."""
    g = _gray(enh)
    ch = enh.mean((0, 1))
    m = {
        "brightness": float(enh.mean()),
        "entropy": entropy(g),
        "noise": noise_sigma(g),
        "color_cast": float(ch.std()),          # gray-world: channel means should be equal
        "clipped": float((enh > 0.98).mean()),
    }
    if gt is not None and gt.shape == enh.shape:
        from skimage.metrics import structural_similarity, peak_signal_noise_ratio
        m["psnr"] = float(peak_signal_noise_ratio(gt, enh, data_range=1.0))
        m["ssim"] = float(structural_similarity(gt, enh, channel_axis=2, data_range=1.0))
    return m


# ------------------------------------------------------------------ statistics
def bootstrap_ci(x, n_boot=10000, seed=0, alpha=0.05):
    """Percentile bootstrap CI of the mean."""
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    chunk = 1000
    for s in range(0, n_boot, chunk):
        k = min(chunk, n_boot - s)
        means[s:s + k] = x[rng.integers(0, len(x), (k, len(x)))].mean(1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_compare(a, b, n_boot, seed):
    """Compare model a against reference b on the same images."""
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    lo, hi = bootstrap_ci(d, n_boot, seed)
    sd = d.std(ddof=1)
    t_p = stats.ttest_rel(a, b).pvalue if sd > 0 else 1.0
    try:
        w_p = stats.wilcoxon(d).pvalue
    except ValueError:  # all differences are zero
        w_p = 1.0
    return {"mean_diff": float(d.mean()), "ci_lo": lo, "ci_hi": hi,
            "t_p": float(t_p), "wilcoxon_p": float(w_p),
            "cohen_dz": float(d.mean() / sd) if sd > 0 else 0.0}


# ------------------------------------------------------------------ evaluation
def run_set(name, low_paths, gt_paths, models, device, enhance_pil):
    per = {mn: [] for mn in models}
    for i, lp in enumerate(tqdm(low_paths, desc=name)):
        img = Image.open(lp).convert("RGB")
        gt = None
        if gt_paths is not None:
            gt = np.asarray(Image.open(gt_paths[i]).convert("RGB"), np.float32) / 255
        for mn, model in models.items():
            enh, _ = enhance_pil(model, img, device)
            per[mn].append(image_metrics(np.asarray(enh, np.float32) / 255, gt))
    return per


def report(name, per, reference, n_boot, seed, writer_img, writer_sum):
    model_names = list(per)
    metrics = sorted({k for r in per[model_names[0]] for k in r})
    n = len(per[model_names[0]])
    print(f"\n{'=' * 78}\n{name}: {n} images, 95% bootstrap CI ({n_boot} resamples)\n{'=' * 78}")

    arr = {mn: {m: np.array([r[m] for r in per[mn] if m in r]) for m in metrics} for mn in model_names}
    for mn in model_names:                                   # per-image CSV
        for i, r in enumerate(per[mn]):
            writer_img.writerow([name, mn, i] + [f"{r.get(m, ''):.6f}" if m in r else "" for m in metrics])

    print("\nPer-model mean [95% CI]")
    for m in metrics:
        print(f"  {m}" + (f"  (better = {BETTER[m]})" if BETTER.get(m) else ""))
        for mn in model_names:
            lo, hi = bootstrap_ci(arr[mn][m], n_boot, seed)
            print(f"    {mn:36s} {arr[mn][m].mean():8.4f}  [{lo:8.4f}, {hi:8.4f}]")
            writer_sum.writerow([name, "model", m, mn, "", f"{arr[mn][m].mean():.6f}",
                                 f"{lo:.6f}", f"{hi:.6f}", "", "", "", ""])

    others = [mn for mn in model_names if mn != reference]
    if not others:
        return
    rows = []
    for m in metrics:
        for mn in others:
            rows.append((m, mn, paired_compare(arr[mn][m], arr[reference][m], n_boot, seed)))
    adj = holm([r[2]["wilcoxon_p"] for r in rows])
    print(f"\nPaired comparison vs reference = {reference}  (difference = model - reference)")
    print(f"  {'metric':11s} {'model':32s} {'mean diff':>10s} {'95% CI':>22s} {'t p':>9s} {'Wilcoxon p (Holm)':>18s} {'d_z':>7s}")
    for (m, mn, r), p_adj in zip(rows, adj):
        sig = "*" if p_adj < 0.05 else " "
        print(f"  {m:11s} {mn:32s} {r['mean_diff']:10.4f} [{r['ci_lo']:9.4f},{r['ci_hi']:9.4f}] "
              f"{r['t_p']:9.2e} {p_adj:17.2e}{sig} {r['cohen_dz']:7.2f}")
        writer_sum.writerow([name, "paired", m, mn, reference, f"{r['mean_diff']:.6f}",
                             f"{r['ci_lo']:.6f}", f"{r['ci_hi']:.6f}", f"{r['t_p']:.3e}",
                             f"{p_adj:.3e}", f"{r['cohen_dz']:.4f}", int(p_adj < 0.05)])
    print("  * = significant at 0.05 after Holm correction. A CI that excludes 0 agrees with this.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="*", default=None,
                    help="weight files to compare (default: perfected, v3, baseline if present)")
    ap.add_argument("--reference", default=None, help="model to compare the others against (default: first)")
    ap.add_argument("--fivek", default="data/fivek/input/*.png")
    ap.add_argument("--lol-low", default="data/lol/low/*.png")
    ap.add_argument("--lol-high", default="data/lol/high/*.png")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lol-tail", type=int, default=50,
                    help="use the last N sorted LOL pairs (default 50 = U-Net validation split; the U-Net trained on the rest)")
    ap.add_argument("--max-images", type=int, default=0, help="debug: limit images per set")
    args = ap.parse_args()

    if not args.weights:
        args.weights = [w for w in ("zero_dce_fivek_perfected.pth", "zero_dce_v3.pth",
                                    "zero_dce_baseline.pth", "unet_lol_best.pth", "retinex_lol_best.pth") if os.path.exists(w)]
    if len(args.weights) < 2:
        raise SystemExit("Need at least two weight files to compare.")
    if args.reference is None and "zero_dce_fivek_perfected.pth" in args.weights:
        args.reference = "zero_dce_fivek_perfected.pth"

    from models_io import get_device, load_any as load_model, enhance_any as enhance_pil   # imported here so stats code needs no torch
    device = get_device()
    models = {os.path.basename(w): load_model(w, device) for w in args.weights}
    reference = os.path.basename(args.reference) if args.reference else list(models)[0]
    print(f"Models: {list(models)} | reference: {reference} | device: {device}")

    f_img = open("stats_per_image.csv", "w", newline="")
    f_sum = open("stats_summary.csv", "w", newline="")
    w_img, w_sum = csv.writer(f_img), csv.writer(f_sum)
    w_sum.writerow(["set", "kind", "metric", "model", "reference", "mean_or_diff",
                    "ci_lo", "ci_hi", "t_p", "wilcoxon_p_holm", "cohen_dz", "significant"])

    fivek = sorted(glob.glob(args.fivek))[-500:]
    if args.max_images:
        fivek = fivek[:args.max_images]
    if fivek:
        per = run_set("FiveK held-out", fivek, None, models, device, enhance_pil)
        w_img.writerow(["set", "model", "idx"] + sorted(per[reference][0]))
        report("FiveK held-out", per, reference, args.boot, args.seed, w_img, w_sum)

    lows, highs = sorted(glob.glob(args.lol_low)), sorted(glob.glob(args.lol_high))
    pairs = [(l, h) for l, h in zip(lows, highs) if os.path.basename(l) == os.path.basename(h)][-args.lol_tail:]
    if args.max_images:
        pairs = pairs[:args.max_images]
    if pairs:
        per = run_set("LOL held-out (paired)", [p[0] for p in pairs], [p[1] for p in pairs],
                      models, device, enhance_pil)
        w_img.writerow(["set", "model", "idx"] + sorted(per[reference][0]))
        report("LOL held-out (paired)", per, reference, args.boot, args.seed, w_img, w_sum)
    else:
        print("\nNo matching LOL low/high pairs found (names must match); skipped PSNR/SSIM.")

    f_img.close(); f_sum.close()
    print("\nSaved stats_per_image.csv and stats_summary.csv")


if __name__ == "__main__":
    main()
