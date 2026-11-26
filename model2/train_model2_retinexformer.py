import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ==========================================
# 1. IN-MEMORY RAM DATASET (Restricted to 1,000 Images)
# ==========================================
class InMemoryFiveKDataset(Dataset):
    def __init__(self, packed_tensor_path, max_samples=1000):
        print(f"Loading '{packed_tensor_path}' directly into RAM...")
        self.data = torch.load(packed_tensor_path)
        
        # Restrict to exactly 1,000 images for rapid training
        if max_samples is not None and len(self.data) > max_samples:
            self.data = self.data[:max_samples]
            print(f"Successfully restricted dataset to {max_samples} images.")

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        # Convert uint8 [0, 255] to float32 [0.0, 1.0] on the fly
        return self.data[idx].float().div_(255.0)

# ==========================================
# 2. MODEL 2 ARCHITECTURE: Frequency-Retinexformer
# ==========================================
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
# 3. HYBRID LOSS FUNCTION (Charbonnier + Freq L1)
# ==========================================
class HybridLoss(nn.Module):
    def __init__(self, w_char=1.0, w_freq=0.05, eps=1e-3):
        super().__init__()
        self.w_char = w_char
        self.w_freq = w_freq
        self.eps = eps

    def forward(self, pred, gt):
        l_char = torch.sqrt((pred - gt) ** 2 + self.eps ** 2).mean()
        with torch.autocast('cpu', enabled=False):
            Fp = torch.fft.rfft2(pred.float(), norm="ortho")
            Fg = torch.fft.rfft2(gt.float(), norm="ortho")
            l_freq = (Fp - Fg).abs().mean()
        total = self.w_char * l_char + self.w_freq * l_freq
        return total

# ==========================================
# 4. TRAINING LOOP FOR MODEL 2 (13 EPOCHS)
# ==========================================
def train():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Training Model 2 (Frequency-Retinexformer) on device: {device}")
    
    packed_path = 'data/fivek/fivek_256_packed.pt'
    if not os.path.exists(packed_path):
        print("Error: Packed tensor file not found. Please run cache_data.py first.")
        return
        
    # Loads only the first 1,000 images for speed
    dataset = InMemoryFiveKDataset(packed_path, max_samples=1000)
    
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)
    
    model = FrequencyRetinexformer(C=48, n_blocks=4).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    criterion = HybridLoss().to(device)
    
    epochs = 13  # Exactly 13 epochs requested
    model.train()
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        progress_bar = tqdm(dataloader, desc=f"Retinexformer Epoch [{epoch+1}/{epochs}]")
        
        for original_img in progress_bar:
            original_img = original_img.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            
            enhanced_img = model(original_img)
            
            loss = criterion(enhanced_img, original_img)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            progress_bar.set_postfix({'Loss': f"{loss.item():.4f}"})
            
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{epochs}] Completed | Average Loss: {avg_loss:.4f}")
            
    save_path = 'frequency_retinexformer_fivek_13ep.pth'
    torch.save(model.state_dict(), save_path)
    print(f"Training Complete! Model 2 weights saved to '{save_path}'.")

if __name__ == '__main__':
    train()