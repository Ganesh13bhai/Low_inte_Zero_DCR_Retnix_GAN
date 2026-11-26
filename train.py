"""Train Zero-DCE with the official loss weights on the cached FiveK tensor.

Usage:
    python cache_data.py
    python train.py                 # 100 epochs -> zero_dce_v2.pth
    python train.py --resume        # continue after an interruption (checkpoints/last.pt)
"""
import argparse
import csv
import os
import random

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from zero_dce import (DCENet, SpatialConsistencyLoss, ExposureControlLoss,
                      ColorConstancyLoss, IlluminationSmoothnessLoss, get_device)

# Defaults are a gentler setting than the official weights (1 / 10 / 5 / 200), which over-brighten
# and amplify noise on very dark photos. Override on the command line.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/fivek/fivek_256_packed.pt")
    ap.add_argument("--out", default="zero_dce_v2.pth")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--w-spa", type=float, default=1.0)
    ap.add_argument("--w-exp", type=float, default=2.0)
    ap.add_argument("--w-col", type=float, default=2.0)
    ap.add_argument("--w-tv", type=float, default=50.0)
    ap.add_argument("--target", type=float, default=0.5, help="exposure target level")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = get_device()
    print(f"Training on {device}")

    if not os.path.exists(args.data):
        raise SystemExit("Packed tensor not found. Run cache_data.py first.")
    data = torch.load(args.data, weights_only=True)  # uint8 (N,3,256,256)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)
    print(f"{len(data)} training images, {len(loader)} steps/epoch")

    model = DCENet().to(device)
    opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    l_spa, l_exp = SpatialConsistencyLoss().to(device), ExposureControlLoss(target=args.target).to(device)
    l_col, l_tv = ColorConstancyLoss().to(device), IlluminationSmoothnessLoss().to(device)

    os.makedirs("checkpoints", exist_ok=True)
    ckpt_path, log_path = "checkpoints/last.pt", "training_log.csv"
    start = 0
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); start = ck["epoch"]
        print(f"Resumed from epoch {start}")
    elif os.path.exists(log_path):
        os.remove(log_path)
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "total", "spa", "exp", "col", "tv"])

    for epoch in range(start, args.epochs):
        model.train()
        sums = np.zeros(5)
        for batch in tqdm(loader, desc=f"Epoch [{epoch + 1}/{args.epochs}]"):
            x = batch.to(device).float().div_(255.0)
            flip = torch.rand(x.size(0), device=device) < 0.5          # random horizontal flip
            x = torch.where(flip[:, None, None, None], x.flip(3), x)

            enh, curves = model(x)
            a = args.w_spa * l_spa(x, enh)
            e = args.w_exp * l_exp(enh)
            c = args.w_col * l_col(enh)
            t = args.w_tv * l_tv(curves)
            total = a + e + c + t

            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)    # official gradient clipping
            opt.step()
            sums += np.array([total.item(), a.item(), e.item(), c.item(), t.item()])

        avg = sums / len(loader)
        print(f"Epoch {epoch + 1} | total {avg[0]:.4f} spa {avg[1]:.4f} exp {avg[2]:.4f} "
              f"col {avg[3]:.4f} tv {avg[4]:.4f}")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1, *[f"{v:.6f}" for v in avg]])
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1}, ckpt_path)

    torch.save(model.state_dict(), args.out)
    print(f"Done. Weights saved to {args.out}")


if __name__ == "__main__":
    main()