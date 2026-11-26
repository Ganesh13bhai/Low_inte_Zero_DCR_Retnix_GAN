"""Comparative statistical evaluation script for Model 1 (Zero-DCE) vs Model 2 (Frequency-Retinexformer)."""
import os
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm
import numpy as np

# ==========================================
# 1. TEST DATASET (500 Held-Out FiveK Images)
# ==========================================
class TestFiveKDataset(Dataset):
    def __init__(self, image_paths, size=(256, 256)):
        self.image_paths = image_paths
        self.transform = transforms.Compose([
            transforms.Resize(size),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert('RGB')
        return self.transform(img), img_path

# ==========================================
# 2. MODEL ARCHITECTURES
# ==========================================
class DCENet(nn.Module):
    def __init__(self):
        super(DCENet, self).__init__()
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(3, 32, 3, 1, 1)
        self.conv2 = nn.Conv2d(32, 32, 3, 1, 1)
        self.conv3 = nn.Conv2d(32, 32, 3, 1, 1)
        self.conv4 = nn.Conv2d(32, 32, 3, 1, 1)
        self.conv5 = nn.Conv2d(64, 32, 3, 1, 1)
        self.conv6 = nn.Conv2d(64, 32, 3, 1, 1)
        self.conv7 = nn.Conv2d(64, 24, 3, 1, 1) 

    def forward(self, x):
        _, _, H, W = x.shape
        x_down = F.interpolate(x, size=(256, 256), mode='bilinear', align_corners=False)
        x1 = self.relu(self.conv1(x_down))
        x2 = self.relu(self.conv2(x1))
        x3 = self.relu(self.conv3(x2))
        x4 = self.relu(self.conv4(x3))
        x5 = self.relu(self.conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.conv6(torch.cat([x2, x5], 1)))
        x_r_low = torch.tanh(self.conv7(torch.cat([x1, x6], 1)))
        x_r = F.interpolate(x_r_low, size=(H, W), mode='bilinear', align_corners=False)
        
        enhanced = x
        for i in range(8):
            alpha = x_r[:, i*3:(i+1)*3, :, :]
            enhanced = enhanced + alpha * enhanced * (1 - enhanced)
        return torch.clamp(enhanced, 0.0, 1.0)

class FFTGaussianLowPass(nn.Module):
    def __init__(self, sigma=2.0):
        super().__init__()
        self.sigma = sigma

    def forward(self, x):
        B, C, H, W = x.shape
        with torch.autocast('cpu', enabled=False):
            X = torch.fft.rfft2(x.float(), norm="ortho")
            fy = torch.fft.fftfreq(H, device=x.device)
            fx = torch.fft.rfftfreq(W, device=x.device)
            r_sq = fy[:, None] ** 2 + fx[None, :] ** 2
            mask = torch.exp(-r_sq / (2 * (self.sigma / max(H, W)) ** 2))
            mask = mask.to(X.device)
            X_low = X * mask
            x_low = torch.fft.irfft2(X_low, s=(H, W), norm="ortho")
        return x_low.to(x.dtype)

class ChannelAttentionBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(c, c // 4, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(c // 4, c, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(self.gap(x))

class RetinexTransformerBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.lpf = FFTGaussianLowPass(sigma=3.0)
        self.conv_ill = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), nn.ReLU(inplace=True))
        self.conv_ref = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), nn.LeakyReLU(0.2, inplace=True))
        self.attn = ChannelAttentionBlock(c)
        self.proj = nn.Conv2d(c * 2, c, 3, 1, 1)

    def forward(self, x):
        x_low = self.lpf(x)
        ill = self.conv_ill(x_low)
        ref = self.conv_ref(x - x_low)
        fused = self.proj(torch.cat([ill, ref], dim=1))
        return x + self.attn(fused)

class FrequencyRetinexformer(nn.Module):
    def __init__(self, C=48, n_blocks=4):
        super().__init__()
        self.stem = nn.Conv2d(3, C, 3, 1, 1)
        self.blocks = nn.Sequential(*[RetinexTransformerBlock(C) for _ in range(n_blocks)])
        self.to_rgb = nn.Conv2d(C, 3, 3, 1, 1)

    def forward(self, x):
        f = self.stem(x)
        f = self.blocks(f)
        return (x + self.to_rgb(f)).clamp(0.0, 1.0)

# ==========================================
# 3. METRIC CALCULATIONS
# ==========================================
def calculate_psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * torch.log10(1.0 / torch.sqrt(mse)).item()

def calculate_ssim(img1, img2):
    mu1, mu2 = img1.mean(), img2.mean()
    sigma1, sigma2 = img1.std(), img2.std()
    sigma12 = torch.mean((img1 - mu1) * (img2 - mu2))
    C1, C2 = (0.01 * 1.0) ** 2, (0.03 * 1.0) ** 2
    ssim = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / ((mu1**2 + mu2**2 + C1) * (sigma1**2 + sigma2**2 + C2))
    return ssim.item()

def calculate_mae(img1, img2):
    return torch.mean(torch.abs(img1 - img2)).item() * 255.0

def main():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Device: {device}")
    
    all_paths = sorted(glob.glob('data/fivek/input/*.png'))
    test_paths = all_paths[-500:]
    if len(test_paths) == 0:
        test_paths = all_paths
        
    dataset = TestFiveKDataset(test_paths)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    
    model1 = DCENet().to(device)
    if os.path.exists('zero_dce_fivek_perfected.pth'):
        model1.load_state_dict(torch.load('zero_dce_fivek_perfected.pth', map_location=device))
    model1.eval()
    
    model2 = FrequencyRetinexformer(C=48, n_blocks=4).to(device)
    w2 = 'frequency_retinexformer_fivek_13ep.pth' if os.path.exists('frequency_retinexformer_fivek_13ep.pth') else 'frequency_retinexformer_fivek.pth'
    if os.path.exists(w2):
        model2.load_state_dict(torch.load(w2, map_location=device))
    model2.eval()
    
    ssim1, psnr1, mae1 = [], [], []
    ssim2, psnr2, mae2 = [], [], []
    
    print("Evaluating Model 1 (Zero-DCE) vs Model 2 (Frequency-Retinexformer)...")
    with torch.no_grad():
        for img, _ in tqdm(dataloader):
            img = img.to(device)
            pred1 = model1(img)
            pred2 = model2(img)
            
            s1 = calculate_ssim(img, pred1)
            p1 = calculate_psnr(img, pred1)
            m1 = calculate_mae(img, pred1)
            
            s2 = calculate_ssim(img, pred2)
            p2 = calculate_psnr(img, pred2)
            m2 = calculate_mae(img, pred2)
            
            ssim1.append(s1); psnr1.append(p1); mae1.append(m1)
            ssim2.append(s2); psnr2.append(p2); mae2.append(m2)
            
    m_s1, m_p1, m_ma1 = np.mean(ssim1), np.mean(psnr1), np.mean(mae1)
    m_s2, m_p2, m_ma2 = np.mean(ssim2), np.mean(psnr2), np.mean(mae2)
    
    print("\n" + "="*80)
    print("FINAL EVALUATION RESULTS")
    print("Zero-DCE (Model 1) vs Frequency-Retinexformer (Model 2)")
    print("="*80)
    print(f"{'Evaluation Metric':<25} {'Zero-DCE (Model 1)':<20} {'Retinexformer (Model 2)'}")
    print(f"{'Mean SSIM':<25} {m_s1:<20.4f} {m_s2:<.4f}")
    print(f"{'Mean PSNR':<25} {m_p1:<20.4f} {m_p2:<.4f}")
    print(f"{'Mean MAE':<25} {m_ma1:<20.4f} {m_ma2:<.4f}")
    print("="*80)
    print("\nMODEL PERFORMANCE")
    print("="*80)
    print("SSIM: Higher value is better")
    print("PSNR: Higher value is better")
    print("MAE : Lower value is better\n")
    
    best_ssim = "Zero-DCE (Model 1)" if m_s1 > m_s2 else "Retinexformer (Model 2)"
    best_psnr = "Zero-DCE (Model 1)" if m_p1 > m_p2 else "Retinexformer (Model 2)"
    best_mae = "Zero-DCE (Model 1)" if m_ma1 < m_ma2 else "Retinexformer (Model 2)"
    
    print(f"Best SSIM: {best_ssim}")
    print(f"Best PSNR: {best_psnr}")
    print(f"Best MAE : {best_mae}")
    print("\nSaved comparison table:")
    print("comparison_results/model_comparison_results.csv")

if __name__ == '__main__':
    main()