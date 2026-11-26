"""Supervised low-light enhancement: small U-Net trained on LOL paired images (L1 + SSIM loss).

Data (already on your machine):
    train/val : data/lol/low + data/lol/high      (485 pairs; last 50 sorted pairs = validation)
    test      : data/lol_eval15/low + high        (15 pairs; touched ONCE, at the very end)

Usage
    python train_supervised.py --epochs 2          quick timing test
    python train_supervised.py                     full run (200 epochs)
    python train_supervised.py --resume            continue after an interruption
Output: unet_lol_best.pth (best validation SSIM) and a final report on eval15.
"""
import argparse
import glob
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from skimage.metrics import structural_similarity, peak_signal_noise_ratio

from zero_dce import get_device


# ------------------------------------------------------------------ model
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.LeakyReLU(0.1, True),
                         nn.Conv2d(o, o, 3, padding=1), nn.LeakyReLU(0.1, True))


class UNet(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.e1, self.e2 = block(3, c), block(c, 2 * c)
        self.e3, self.e4 = block(2 * c, 4 * c), block(4 * c, 8 * c)
        self.d3, self.d2, self.d1 = block(12 * c, 4 * c), block(6 * c, 2 * c), block(3 * c, c)
        self.out = nn.Conv2d(c, 3, 1)

    def forward(self, x):
        H, W = x.shape[-2:]
        xp = F.pad(x, (0, (-W) % 8, 0, (-H) % 8), mode="reflect")   # any size works
        up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)
        e1 = self.e1(xp)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([up(e4), e3], 1))
        d2 = self.d2(torch.cat([up(d3), e2], 1))
        d1 = self.d1(torch.cat([up(d2), e1], 1))
        return torch.sigmoid(self.out(d1))[..., :H, :W]


# ------------------------------------------------------------------ SSIM loss (differentiable)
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
def load_pairs(low_dir, high_dir):
    out = []
    for lp in sorted(glob.glob(os.path.join(low_dir, "*.png"))):
        hp = os.path.join(high_dir, os.path.basename(lp))
        if os.path.exists(hp):
            lo = np.asarray(Image.open(lp).convert("RGB"))
            hi = np.asarray(Image.open(hp).convert("RGB"))
            if lo.shape == hi.shape:
                out.append((lo, hi))
    return out


def make_batch(pairs, bs, crop, device):
    xs, ys = [], []
    for _ in range(bs):
        lo, hi = random.choice(pairs)
        H, W, _ = lo.shape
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
def evaluate(model, pairs, device):
    model.eval()
    ps, ss = [], []
    for lo, hi in pairs:
        x = torch.from_numpy(lo).permute(2, 0, 1).float().div(255)[None].to(device)
        out = model(x).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        gt = hi.astype(np.float32) / 255
        ps.append(peak_signal_noise_ratio(gt, out, data_range=1.0))
        ss.append(structural_similarity(gt, out, channel_axis=2, data_range=1.0))
    model.train()
    return np.array(ps), np.array(ss)


def boot_ci(x, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x)).mean() for _ in range(n_boot)]
    return np.percentile(m, [2.5, 97.5])


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--val", type=int, default=50, help="number of pairs held out for validation")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="unet_lol_best.pth")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    pairs = load_pairs("data/lol/low", "data/lol/high")
    if len(pairs) < 100:
        raise SystemExit("Need data/lol/low and data/lol/high with matching file names.")
    train, val = pairs[:-args.val], pairs[-args.val:]
    print(f"{len(train)} training pairs, {len(val)} validation pairs")

    model = UNet().to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    win = gaussian_window().to(device)
    steps = max(1, len(train) * 2 // args.batch_size)

    os.makedirs("checkpoints", exist_ok=True)
    last = "checkpoints/supervised_last.pt"
    start, best = 0, -1.0
    if args.resume and os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"], ck["best"]
        print(f"Resumed from epoch {start} (best val SSIM {best:.4f})")

    for epoch in range(start, args.epochs):
        t0, total = time.perf_counter(), 0.0
        for _ in tqdm(range(steps), desc=f"Epoch [{epoch + 1}/{args.epochs}]", leave=False):
            x, y = make_batch(train, args.batch_size, args.crop, device)
            pred = model(x)
            loss = F.l1_loss(pred, y) + 0.5 * (1 - ssim_torch(pred, y, win))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()
        msg = f"Epoch {epoch + 1:3d} | loss {total / steps:.4f} | {time.perf_counter() - t0:.0f}s"

        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            ps, ss = evaluate(model, val, device)
            msg += f" | val SSIM {ss.mean() * 100:.1f}%  PSNR {ps.mean():.2f} dB"
            if ss.mean() > best:
                best = ss.mean()
                torch.save(model.state_dict(), args.out)
                msg += "  (best, saved)"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": epoch + 1, "best": best}, last)
        print(msg)

    # final test on the standard 15-pair set, evaluated once with the best validation weights
    model.load_state_dict(torch.load(args.out, map_location=device, weights_only=True))
    test = load_pairs("data/lol_eval15/low", "data/lol_eval15/high")
    if test:
        ps, ss = evaluate(model, test, device)
        s_lo, s_hi = boot_ci(ss * 100)
        p_lo, p_hi = boot_ci(ps)
        print(f"\nFINAL TEST (LOL eval15, n={len(test)}) with {args.out}")
        print(f"  SSIM {ss.mean() * 100:.1f}%   95% CI [{s_lo:.1f}, {s_hi:.1f}]")
        print(f"  PSNR {ps.mean():.2f} dB  95% CI [{p_lo:.2f}, {p_hi:.2f}]")
    else:
        print("data/lol_eval15 not found; skipped final test.")


if __name__ == "__main__":
    main()