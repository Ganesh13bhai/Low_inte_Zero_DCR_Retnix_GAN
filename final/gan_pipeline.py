"""Retinex-GAN (conditional GAN, pix2pix style) for low-light enhancement: ONE file for everything.

  train     : adversarial fine-tuning of the Model 2 generator against a PatchGAN discriminator
              (generator starts from retinex_lol_best.pth if it exists = reuse of earlier training)
  evaluate  : runs EVERY available model (Zero-DCE, U-Net, Model 2, GAN) on the held-out LOL images,
              saves all generated images into one folder, and computes PSNR / SSIM / MAE with
              95% bootstrap CIs and paired significance tests (t-test, Wilcoxon + Holm, Cohen's d_z)
  all       : train, then evaluate

Put this file in the ULLSE/final folder (next to models_io.py, retinex_model.py, zero_dce.py, unet_model.py)
and run it from the ULLSE folder:

    python final/gan_pipeline.py train --epochs 2         quick smoke test (a few minutes)
    python final/gan_pipeline.py all                      full run: train 40 epochs, then evaluate everything
    python final/gan_pipeline.py evaluate                 only generate images + statistics
    python final/gan_pipeline.py train --resume           continue after an interruption
    python final/gan_pipeline.py train --no-sn            if spectral norm is not supported on your device

Data splits (identical to the U-Net and Model 2, so the comparison is fair)
    train      : first 435 pairs of data/lol/low + high
    validation : last 50 pairs (used only to choose the best GAN checkpoint)
    test       : data/lol_eval15 (15 pairs, never used for training or checkpoint selection)

Outputs
    retinex_gan_best.pth                      generator weights (loads in app.py and the other scripts)
    generated_images/<model>/<set>/*.png      enhanced images of every model
    generated_images/input|ground_truth/<set>/*.png
    generated_images/comparison_panels/<set>/*.png   input | every model | ground truth
    generated_images/results/summary.csv, per_image.csv

Note: adversarial training usually makes images look sharper/more realistic, but it does not
necessarily raise SSIM/PSNR (those reward pixel-exact fidelity). Report whatever is measured.
Requires: numpy scipy pillow tqdm scikit-image torch
"""
import argparse
import csv
import glob
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy import stats
from tqdm import tqdm
from skimage.metrics import structural_similarity, peak_signal_noise_ratio

from models_io import get_device, load_any, enhance_any
from retinex_model import FrequencyRetinexNet, load_retinex

DEFAULT_WEIGHTS = ["zero_dce_fivek_perfected.pth", "zero_dce_v3.pth", "zero_dce_baseline.pth",
                   "unet_lol_best.pth", "retinex_lol_best.pth", "retinex_gan_best.pth"]
METRICS = ["psnr", "ssim_pct", "mae"]
BETTER = {"psnr": "higher", "ssim_pct": "higher", "mae": "lower"}


# ------------------------------------------------------------------ discriminator
class PatchDiscriminator(nn.Module):
    """Conditional PatchGAN: sees (dark input, candidate) stacked on the channel axis and outputs a
    grid of real/fake scores, one per image patch."""

    def __init__(self, in_ch=6, base=48, use_sn=True):
        super().__init__()
        sn = nn.utils.spectral_norm if use_sn else (lambda m: m)
        layers, ch = [], in_ch
        for out in (base, base * 2, base * 4):
            layers += [sn(nn.Conv2d(ch, out, 4, 2, 1)), nn.LeakyReLU(0.2, True)]
            ch = out
        layers += [sn(nn.Conv2d(ch, base * 8, 4, 1, 1)), nn.LeakyReLU(0.2, True),
                   sn(nn.Conv2d(base * 8, 1, 4, 1, 1))]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ------------------------------------------------------------------ SSIM loss
def gaussian_window(size=11, sigma=1.5, ch=3):
    g = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-g ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(ch, 1, size, size).contiguous()


def ssim_torch(x, y, win):
    p = win.shape[-1] // 2
    f = lambda t: F.conv2d(t, win, padding=p, groups=3)
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))).mean()


# ------------------------------------------------------------------ data
def pair_paths(low_dir, high_dir):
    out = []
    for lp in sorted(glob.glob(os.path.join(low_dir, "*.png"))):
        hp = os.path.join(high_dir, os.path.basename(lp))
        if os.path.exists(hp):
            out.append((lp, hp))
    return out


def load_arrays(pairs):
    out = []
    for lp, hp in pairs:
        lo = np.asarray(Image.open(lp).convert("RGB"))
        hi = np.asarray(Image.open(hp).convert("RGB"))
        if lo.shape == hi.shape:
            out.append((lo, hi))
    return out


def make_batch(arrays, bs, crop, device):
    xs, ys = [], []
    for _ in range(bs):
        lo, hi = random.choice(arrays)
        H, W, _ = lo.shape
        if H < crop or W < crop:
            raise ValueError(f"Training image ({W}x{H}) is smaller than the crop size ({crop}).")
        t, l = random.randint(0, H - crop), random.randint(0, W - crop)
        a, b = lo[t:t + crop, l:l + crop], hi[t:t + crop, l:l + crop]
        if random.random() < 0.5:
            a, b = a[:, ::-1], b[:, ::-1]
        if random.random() < 0.5:
            a, b = a[::-1], b[::-1]
        xs.append(a.copy()); ys.append(b.copy())
    to_t = lambda arr: torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).float().div(255).to(device)
    return to_t(xs), to_t(ys)


@torch.no_grad()
def evaluate_arrays(model, arrays, device):
    model.eval()
    ps, ss = [], []
    for lo, hi in arrays:
        x = torch.from_numpy(lo.copy()).permute(2, 0, 1).float().div(255)[None].to(device)
        out = model(x).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        gt = hi.astype(np.float32) / 255
        ps.append(peak_signal_noise_ratio(gt, out, data_range=1.0))
        ss.append(structural_similarity(gt, out, channel_axis=2, data_range=1.0))
    return np.array(ps), np.array(ss)


# ------------------------------------------------------------------ statistics helpers
def bootstrap_ci(x, n_boot=10000, seed=0, alpha=0.05):
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for s in range(0, n_boot, 1000):
        k = min(1000, n_boot - s)
        means[s:s + k] = x[rng.integers(0, len(x), (k, len(x)))].mean(1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def holm(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_compare(a, b, n_boot, seed):
    """Model a vs reference b on the same images (difference = a - b)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = a - b
    lo, hi = bootstrap_ci(d, n_boot, seed)
    sd = d.std(ddof=1)
    t_p = stats.ttest_rel(a, b).pvalue if sd > 0 else 1.0
    try:
        w_p = stats.wilcoxon(d).pvalue
    except ValueError:
        w_p = 1.0
    return {"mean_diff": float(d.mean()), "ci_lo": lo, "ci_hi": hi, "t_p": float(t_p),
            "wilcoxon_p": float(w_p), "cohen_dz": float(d.mean() / sd) if sd > 0 else 0.0}


def record_metrics(store, enhanced, gt):
    """enhanced, gt: float32 HxWx3 in [0,1]."""
    store["psnr"].append(float(peak_signal_noise_ratio(gt, enhanced, data_range=1.0)))
    store["ssim_pct"].append(float(structural_similarity(gt, enhanced, channel_axis=2, data_range=1.0)) * 100)
    store["mae"].append(float(np.abs(gt - enhanced).mean() * 255))


def make_panel(images, labels, scale=0.5):
    ims = [im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale)))) for im in images]
    canvas = Image.new("RGB", (sum(i.width for i in ims), ims[0].height + 16), (0, 0, 0))
    draw, x = ImageDraw.Draw(canvas), 0
    for im, lab in zip(ims, labels):
        canvas.paste(im, (x, 16))
        draw.text((x + 3, 2), lab[:30], fill=(255, 255, 255))
        x += im.width
    return canvas


# ------------------------------------------------------------------ TRAIN
def train(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    all_pairs = pair_paths("data/lol/low", "data/lol/high")
    if len(all_pairs) <= args.val:
        raise SystemExit(
            f"Need more than {args.val} matching training pairs in data/lol/low and data/lol/high; "
            f"found {len(all_pairs)}."
        )
    tr = load_arrays(all_pairs[:-args.val])
    va = load_arrays(all_pairs[-args.val:])
    if not tr or not va:
        raise SystemExit("No usable training or validation pairs were found.")
    print(f"{len(tr)} training pairs, {len(va)} validation pairs")

    if args.init and os.path.exists(args.init):
        G = load_retinex(args.init, device)
        print(f"Generator initialised from {args.init}")
    else:
        G = FrequencyRetinexNet(args.channels, args.blocks).to(device)
        print("Generator trained from scratch (no --init weights found)")
    G.train()
    D = PatchDiscriminator(use_sn=not args.no_sn).to(device)
    print(f"Generator {sum(p.numel() for p in G.parameters()) / 1e6:.2f} M params | "
          f"Discriminator {sum(p.numel() for p in D.parameters()) / 1e6:.2f} M params")

    opt_g = torch.optim.Adam(G.parameters(), lr=args.lr_g, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=args.lr_d, betas=(0.5, 0.999))
    sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.epochs, eta_min=1e-6)
    sch_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.epochs, eta_min=1e-6)
    win = gaussian_window().to(device)
    steps = max(1, len(tr) * 4 // args.batch_size)

    os.makedirs("checkpoints", exist_ok=True)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    last = "checkpoints/gan_last.pt"
    start, best = 0, -1.0
    best_state = None
    if args.resume:
        if not os.path.exists(last):
            raise SystemExit(f"Cannot resume: checkpoint not found at {last}.")
        ck = torch.load(last, map_location=device, weights_only=True)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
        sch_g.load_state_dict(ck["sch_g"]); sch_d.load_state_dict(ck["sch_d"])
        start, best = ck["epoch"], ck["best"]
        if ck.get("best_G") is not None:
            best_state = ck["best_G"]
        elif os.path.exists(args.out):
            best_state = torch.load(args.out, map_location=device, weights_only=True)
        else:
            best = -1.0
        print(f"Resumed from epoch {start} (best val SSIM {best:.4f})")

    for epoch in range(start, args.epochs):
        G.train(); D.train()
        t0, sums = time.perf_counter(), np.zeros(3)
        for _ in tqdm(range(steps), desc=f"Epoch [{epoch + 1}/{args.epochs}]", leave=False):
            x, y = make_batch(tr, args.batch_size, args.crop, device)
            fake = G(x)
            fake_c = fake.clamp(0, 1)

            # --- discriminator step (least-squares GAN)
            d_real = D(torch.cat([x, y], 1))
            d_fake = D(torch.cat([x, fake_c.detach()], 1))
            loss_d = 0.5 * (F.mse_loss(d_real, torch.ones_like(d_real)) +
                            F.mse_loss(d_fake, torch.zeros_like(d_fake)))
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()
            opt_d.zero_grad(set_to_none=True)

            # --- generator step: reconstruction (Charbonnier + SSIM) + small adversarial term
            for parameter in D.parameters():
                parameter.requires_grad_(False)
            try:
                d_out = D(torch.cat([x, fake_c], 1))
                adv = F.mse_loss(d_out, torch.ones_like(d_out))
                rec = torch.sqrt((fake - y) ** 2 + 1e-6).mean() + args.w_ssim * (1 - ssim_torch(fake, y, win))
                loss_g = rec + args.lambda_adv * adv
                opt_g.zero_grad(set_to_none=True)
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
                opt_g.step()
            finally:
                for parameter in D.parameters():
                    parameter.requires_grad_(True)
            sums += np.array([rec.item(), adv.item(), loss_d.item()])
        sch_g.step(); sch_d.step()
        a = sums / steps
        msg = (f"Epoch {epoch + 1:3d} | rec {a[0]:.4f} adv {a[1]:.4f} D {a[2]:.4f} | "
               f"{time.perf_counter() - t0:.0f}s")

        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            ps, ss = evaluate_arrays(G, va, device)
            msg += f" | val SSIM {ss.mean() * 100:.1f}%  PSNR {ps.mean():.2f} dB"
            if ss.mean() > best:
                best = ss.mean()
                torch.save(G.state_dict(), args.out)
                best_state = {k: v.detach().cpu().clone() for k, v in G.state_dict().items()}
                msg += "  (best, saved)"
        torch.save({"G": G.state_dict(), "D": D.state_dict(), "opt_g": opt_g.state_dict(),
                    "opt_d": opt_d.state_dict(), "sch_g": sch_g.state_dict(),
                    "sch_d": sch_d.state_dict(), "epoch": epoch + 1, "best": best,
                    "best_G": best_state}, last)
        print(msg)

    if best_state is None:
        raise SystemExit("No checkpoint was saved (no validation step ran).")
    torch.save(best_state, args.out)
    G = load_retinex(args.out, device)
    test = load_arrays(pair_paths("data/lol_eval15/low", "data/lol_eval15/high"))
    if test:
        ps, ss = evaluate_arrays(G, test, device)
        s_lo, s_hi = bootstrap_ci(ss * 100)
        p_lo, p_hi = bootstrap_ci(ps)
        print(f"\nFINAL TEST (LOL eval15, n={len(test)}) with {args.out}")
        print(f"  SSIM {ss.mean() * 100:.1f}%   95% CI [{s_lo:.1f}, {s_hi:.1f}]")
        print(f"  PSNR {ps.mean():.2f} dB  95% CI [{p_lo:.2f}, {p_hi:.2f}]")


# ------------------------------------------------------------------ EVALUATE (all models)
def evaluate(args):
    device = get_device()
    names = args.weights or [w for w in DEFAULT_WEIGHTS if os.path.exists(w)]
    if not names:
        raise SystemExit("No model weight files found. Pass model files with --weights.")
    models = {os.path.basename(w): load_any(w, device) for w in names}
    reference = os.path.basename(args.reference) if args.reference else (
        "retinex_lol_best.pth" if "retinex_lol_best.pth" in models else list(models)[0])
    if reference not in models:
        raise SystemExit(f"Reference model {reference!r} is not among the loaded models: {list(models)}.")
    print(f"Models: {list(models)} | reference: {reference} | device: {device}")

    out_root = args.eval_out
    os.makedirs(os.path.join(out_root, "results"), exist_ok=True)
    all_pairs = pair_paths("data/lol/low", "data/lol/high")
    sets = [("eval15", pair_paths("data/lol_eval15/low", "data/lol_eval15/high")),
            ("val50", all_pairs[-args.val:])]
    f_img = open(os.path.join(out_root, "results", "per_image.csv"), "w", newline="")
    f_sum = open(os.path.join(out_root, "results", "summary.csv"), "w", newline="")
    w_img, w_sum = csv.writer(f_img), csv.writer(f_sum)
    w_img.writerow(["set", "image", "model"] + METRICS)
    w_sum.writerow(["set", "kind", "metric", "model", "reference", "mean_or_diff", "ci_lo", "ci_hi",
                    "t_p", "wilcoxon_p_holm", "cohen_dz", "significant"])

    for set_name, pairs in sets:
        if args.max_images:
            pairs = pairs[:args.max_images]
        if not pairs:
            print(f"\nSkipping {set_name}: no pairs found")
            continue
        per = {m: {k: [] for k in METRICS} for m in models}
        inp = {k: [] for k in METRICS}
        for sub in ["input", "ground_truth", "comparison_panels"] + [os.path.splitext(m)[0] for m in models]:
            os.makedirs(os.path.join(out_root, sub, set_name), exist_ok=True)

        for lp, hp in tqdm(pairs, desc=set_name):
            low, gt_img = Image.open(lp).convert("RGB"), Image.open(hp).convert("RGB")
            x, gt = np.asarray(low, np.float32) / 255, np.asarray(gt_img, np.float32) / 255
            if x.shape != gt.shape:
                continue
            name = os.path.basename(lp)
            record_metrics(inp, x, gt)
            low.save(os.path.join(out_root, "input", set_name, name))
            gt_img.save(os.path.join(out_root, "ground_truth", set_name, name))
            outs = []
            for m, model in models.items():
                enh, _ = enhance_any(model, low, device)
                enh.save(os.path.join(out_root, os.path.splitext(m)[0], set_name, name))
                record_metrics(per[m], np.asarray(enh, np.float32) / 255, gt)
                outs.append(enh)
                w_img.writerow([set_name, name, m] + [f"{per[m][k][-1]:.6f}" for k in METRICS])
            if not args.no_panels:
                labels = ["input"] + [os.path.splitext(m)[0] for m in models] + ["ground truth"]
                make_panel([low] + outs + [gt_img], labels).save(
                    os.path.join(out_root, "comparison_panels", set_name, name))

        n = len(inp["psnr"])
        label = {"eval15": "LOL eval15 (clean test set)", "val50": "LOL last-50 (validation split)"}[set_name]
        print(f"\n{'=' * 84}\n{label}: {n} image pairs, 95% bootstrap CI ({args.boot} resamples)\n{'=' * 84}")
        print(f"{'model':34s} {'SSIM %':>20s} {'PSNR dB':>22s} {'MAE (0-255)':>20s}")
        rows = [("unenhanced input", inp)] + list(per.items())
        for m, d in rows:
            cells = []
            for k in METRICS:
                lo, hi = bootstrap_ci(d[k], args.boot, args.seed)
                cells.append(f"{np.mean(d[k]):7.2f} [{lo:6.2f},{hi:6.2f}]")
                w_sum.writerow([set_name, "model", k, m, "", f"{np.mean(d[k]):.6f}", f"{lo:.6f}", f"{hi:.6f}",
                                "", "", "", ""])
            print(f"{m:34s} {cells[1]:>20s} {cells[0]:>22s} {cells[2]:>20s}")

        others = [m for m in models if m != reference]
        tests = [(k, m, paired_compare(per[m][k], per[reference][k], args.boot, args.seed))
                 for k in METRICS for m in others]
        adj = holm([t[2]["wilcoxon_p"] for t in tests])
        print(f"\nPaired comparison vs reference = {reference}  (difference = model - reference)")
        print(f"  {'metric':9s} {'model':30s} {'mean diff':>10s} {'95% CI':>20s} {'t p':>9s} {'Wilcoxon p (Holm)':>18s} {'d_z':>6s}")
        for (k, m, r), p_adj in zip(tests, adj):
            print(f"  {k:9s} {m:30s} {r['mean_diff']:10.3f} [{r['ci_lo']:8.3f},{r['ci_hi']:8.3f}] "
                  f"{r['t_p']:9.2e} {p_adj:17.2e}{'*' if p_adj < 0.05 else ' '} {r['cohen_dz']:6.2f}")
            w_sum.writerow([set_name, "paired", k, m, reference, f"{r['mean_diff']:.6f}", f"{r['ci_lo']:.6f}",
                            f"{r['ci_hi']:.6f}", f"{r['t_p']:.3e}", f"{p_adj:.3e}", f"{r['cohen_dz']:.4f}",
                            int(p_adj < 0.05)])
        print("  * = significant at 0.05 after Holm correction. (higher is better for PSNR and SSIM, lower for MAE)")

    f_img.close(); f_sum.close()
    with open(os.path.join(out_root, "README.txt"), "w") as f:
        f.write("input/, ground_truth/        original dark images and their well-lit ground truth\n"
                "<model>/<set>/               enhanced images of each model (eval15 = clean test, val50 = validation)\n"
                "comparison_panels/<set>/     input | every model | ground truth\n"
                "results/summary.csv          means, 95% CIs and paired tests\n"
                "results/per_image.csv        per-image PSNR / SSIM% / MAE\n")
    print(f"\nAll generated images and results are in '{out_root}/'")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["train", "evaluate", "all"])
    # training
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr-g", type=float, default=1e-4)
    ap.add_argument("--lr-d", type=float, default=2e-4)
    ap.add_argument("--lambda-adv", type=float, default=0.05, help="weight of the adversarial loss")
    ap.add_argument("--w-ssim", type=float, default=0.5)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--init", default="retinex_lol_best.pth", help="generator weights to start from")
    ap.add_argument("--val", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--no-sn", action="store_true", help="disable spectral normalisation in the discriminator")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="retinex_gan_best.pth")
    ap.add_argument("--seed", type=int, default=42)
    # evaluation
    ap.add_argument("--weights", nargs="*", default=None, help="weight files to compare (default: all found)")
    ap.add_argument("--reference", default=None, help="reference model for paired tests (default: Model 2)")
    ap.add_argument("--eval-out", default="generated_images")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--no-panels", action="store_true")
    ap.add_argument("--max-images", type=int, default=0, help="debug: limit images per set")
    args = ap.parse_args()

    if args.epochs <= 0:
        ap.error("--epochs must be positive.")
    if args.batch_size <= 0:
        ap.error("--batch-size must be positive.")
    if args.crop <= 0:
        ap.error("--crop must be positive.")
    if args.channels <= 0 or args.blocks <= 0:
        ap.error("--channels and --blocks must be positive.")
    if args.val <= 0:
        ap.error("--val must be positive.")
    if args.eval_every <= 0:
        ap.error("--eval-every must be positive.")
    if args.boot <= 0:
        ap.error("--boot must be positive.")
    if args.max_images < 0:
        ap.error("--max-images cannot be negative.")
    if args.lambda_adv < 0 or args.w_ssim < 0:
        ap.error("--lambda-adv and --w-ssim cannot be negative.")
    if args.lr_g <= 0 or args.lr_d <= 0:
        ap.error("--lr-g and --lr-d must be positive.")

    if args.mode in ("train", "all"):
        train(args)
    if args.mode in ("evaluate", "all"):
        evaluate(args)


if __name__ == "__main__":
    main()
