import os
import glob
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.utils as vutils
from PIL import Image
from tqdm import tqdm

# ==========================================
# 1. MODEL ARCHITECTURE (Official Zero-DCE)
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
# 2. TEST DATA LOADER (Full 512x512 Resolution)
# ==========================================
class TestDataset(Dataset):
    def __init__(self, image_paths, size=(512, 512)):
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
# 3. INFERENCE ON HELD-OUT TEST SET
# ==========================================
def test_perfected_model():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Executing inference on: {device}")
    
    output_dir = 'predictions/model1_zerodce_perfected'
    os.makedirs(output_dir, exist_ok=True)
    
    model = DCENet().to(device)
    model.load_state_dict(torch.load('zero_dce_fivek_perfected.pth', map_location=device))
    model.eval()
    print("Successfully loaded 'zero_dce_fivek_perfected.pth'.")
    
    # Strictly use the last 500 held-out FiveK images (unseen during training)
    all_fivek_paths = sorted(glob.glob('data/fivek/input/*.png'))
    test_paths = all_fivek_paths[-500:]
    
    dataset = TestDataset(test_paths)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    
    print(f"Generating enhanced predictions for {len(test_paths)} test images...")
    
    with torch.no_grad():
        for img, img_path in tqdm(dataloader, desc="Testing Model 1"):
            img = img.to(device)
            enhanced_img, _ = model(img)
            
            filename = os.path.basename(img_path[0])
            save_path = os.path.join(output_dir, f"enhanced_{filename}")
            vutils.save_image(enhanced_img, save_path)
            
    print(f"\nModel 1 Complete! All 500 test predictions saved to '{output_dir}'.")

if __name__ == '__main__':
    test_perfected_model()