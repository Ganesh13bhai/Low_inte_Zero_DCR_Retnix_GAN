"""SSIM % with a 95% bootstrap confidence interval for one model on the LOL eval15 test pairs.

Run from the ULLSE folder:
    python ssim_ci.py
Change WEIGHTS to test a different model.
"""
import glob

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim

from zero_dce import get_device, load_model, enhance_pil

WEIGHTS = "zero_dce_fivek_perfected.pth"
LOW = "data/lol_eval15/low/*.png"
HIGH = "data/lol_eval15/high/*.png"

device = get_device()
model = load_model(WEIGHTS, device)

scores = []
for low_path, high_path in zip(sorted(glob.glob(LOW)), sorted(glob.glob(HIGH))):
    low = Image.open(low_path).convert("RGB")
    gt = np.asarray(Image.open(high_path).convert("RGB"), np.float32) / 255
    enhanced_pil, _ = enhance_pil(model, low, device)
    enhanced = np.asarray(enhanced_pil, np.float32) / 255
    scores.append(ssim(gt, enhanced, channel_axis=2, data_range=1.0) * 100)  # one SSIM % per image

scores = np.array(scores)
rng = np.random.default_rng(0)
boot = [rng.choice(scores, len(scores)).mean() for _ in range(10000)]
lo, hi = np.percentile(boot, [2.5, 97.5])

print(f"Model: {WEIGHTS}")
print(f"Images: {len(scores)}")
print(f"SSIM: {scores.mean():.1f}%   95% CI [{lo:.1f}, {hi:.1f}]")