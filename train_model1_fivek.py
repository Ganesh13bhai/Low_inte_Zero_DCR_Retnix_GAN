import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm

# ==========================================
# 1. DATA LOADER 
# ==========================================
class LowLightDataset(Dataset):
    def __init__(self, image_paths, size=(512, 512)):
        self.image_paths = image_paths
        self.transform = transforms.Compose([
            transforms.Resize(size),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        return self.transform(img)

# ==========================================
# 2. MODEL ARCHITECTURE (Zero-DCE)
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
        x1 = self.relu(self.conv1(x))
        x2 = self.relu(self.conv2(x1))
        x3 = self.relu(self.conv3(x2))
        x4 = self.relu(self.conv4(x3))
        
        x5 = self.relu(self.conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.conv6(torch.cat([x2, x5], 1)))
        
        x_r = torch.tanh(self.conv7(torch.cat([x1, x6], 1)))
        
        enhanced = x
        for i in range(8):
            alpha = x_r[:, i*3:(i+1)*3, :, :]
            enhanced = enhanced + alpha * enhanced * (1 - enhanced)
            
        return enhanced, x_r

# ==========================================
# 3. NON-REFERENCE LOSS FUNCTIONS
# ==========================================
class SpatialConsistencyLoss(nn.Module):
    def __init__(self):
        super(SpatialConsistencyLoss, self).__init__()
        self.pool = nn.AvgPool2d(4, stride=4)
        
    def forward(self, original, enhanced):
        orig_mean = self.pool(original)
        enh_mean = self.pool(enhanced)
        
        orig_left = orig_mean[:, :, :, :-1] - orig_mean[:, :, :, 1:]
        orig_top = orig_mean[:, :, :-1, :] - orig_mean[:, :, 1:, :]
        enh_left = enh_mean[:, :, :, :-1] - enh_mean[:, :, :, 1:]
        enh_top = enh_mean[:, :, :-1, :] - enh_mean[:, :, 1:, :]
        
        loss_left = torch.mean((orig_left - enh_left) ** 2)
        loss_top = torch.mean((orig_top - enh_top) ** 2)
        return loss_left + loss_top

class ExposureControlLoss(nn.Module):
    def __init__(self, target_level=0.6):
        super(ExposureControlLoss, self).__init__()
        self.pool = nn.AvgPool2d(16, stride=16)
        self.target = target_level
        
    def forward(self, enhanced):
        enh_mean = torch.mean(enhanced, dim=1, keepdim=True)
        enh_pool = self.pool(enh_mean)
        return torch.mean(torch.abs(enh_pool - self.target))

class ColorConstancyLoss(nn.Module):
    def __init__(self):
        super(ColorConstancyLoss, self).__init__()
        
    def forward(self, enhanced):
        mean_rgb = torch.mean(enhanced, dim=(2, 3))
        r, g, b = mean_rgb[:, 0], mean_rgb[:, 1], mean_rgb[:, 2]
        return torch.mean((r - g)**2 + (r - b)**2 + (g - b)**2)

class IlluminationSmoothnessLoss(nn.Module):
    def __init__(self):
        super(IlluminationSmoothnessLoss, self).__init__()
        
    def forward(self, parameter_maps):
        dx = parameter_maps[:, :, :, :-1] - parameter_maps[:, :, :, 1:]
        dy = parameter_maps[:, :, :-1, :] - parameter_maps[:, :, 1:, :]
        return torch.mean(torch.abs(dx)) + torch.mean(torch.abs(dy))

# ==========================================
# 4. TRAINING LOOP ON FIVEK DATASET
# ==========================================
def train():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Training on device: {device}")
    
    all_fivek_paths = sorted(glob.glob('data/fivek/input/*.png'))
    
    if len(all_fivek_paths) == 0:
        print("Error: No FiveK images found. Please verify your data/fivek/input folder.")
        return
        
    train_paths = all_fivek_paths[:-500]
    print(f"Found {len(all_fivek_paths)} total images. Training on {len(train_paths)} images.")
    
    dataset = LowLightDataset(train_paths)
    
    # Utilizing multi-processing for faster data loading without altering model math
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=4, pin_memory=True)
    
    model = DCENet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    L_spa = SpatialConsistencyLoss().to(device)
    L_exp = ExposureControlLoss(target_level=0.6).to(device)
    L_col = ColorConstancyLoss().to(device)
    L_tv = IlluminationSmoothnessLoss().to(device)
    
    W_col = 0.5
    W_tv = 20.0
    
    # Restored to 100 epochs for maximum accuracy convergence
    epochs = 100 
    model.train()
    
    for epoch in range(epochs):
        epoch_loss = 0
        
        # Live progress bar initialized for the current epoch
        progress_bar = tqdm(dataloader, desc=f"Epoch [{epoch+1}/{epochs}]")
        
        for original_img in progress_bar:
            original_img = original_img.to(device)
            
            optimizer.zero_grad()
            
            enhanced_img, parameter_maps = model(original_img)
            
            loss_spa = L_spa(original_img, enhanced_img)
            loss_exp = L_exp(enhanced_img)
            loss_col = L_col(enhanced_img)
            loss_tv = L_tv(parameter_maps)
            
            total_loss = loss_spa + loss_exp + (W_col * loss_col) + (W_tv * loss_tv)
            
            total_loss.backward()
            optimizer.step()
            
            epoch_loss += total_loss.item()
            
            # Update the progress bar output dynamically
            progress_bar.set_postfix({'Loss': f"{total_loss.item():.4f}"})
            
        print(f"Epoch [{epoch+1}/{epochs}] Completed | Average Loss: {epoch_loss/len(dataloader):.4f}")
        
    save_path = 'zero_dce_fivek_perfected.pth'
    torch.save(model.state_dict(), save_path)
    print(f"Training Complete. Perfected model weights saved to '{save_path}'.")

if __name__ == '__main__':
    train()