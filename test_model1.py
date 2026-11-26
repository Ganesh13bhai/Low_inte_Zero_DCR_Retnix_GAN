import os
import glob
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.utils as vutils
from PIL import Image

# ==========================================
# 1. MODEL ARCHITECTURE (Must exactly match the training script)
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
# 2. TEST DATA LOADER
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
# 3. INFERENCE EXECUTION
# ==========================================
def test_model():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Executing inference on: {device}")
    
    # Create the output directory for your paper's visual results
    output_dir = 'predictions/model1_zerodce'
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize model and load the .pth weights you just trained
    model = DCENet().to(device)
    model.load_state_dict(torch.load('zero_dce_baseline.pth', map_location=device))
    model.eval() # Set model to evaluation mode
    print("Successfully loaded 'zero_dce_baseline.pth'.")
    
    # Grab the held-out test images (the last 250 LOL images + some FiveK images)
    test_paths = glob.glob('data/lol/low/*.png')[-250:] + glob.glob('data/fivek/input/*.png')[:50]
    
    if not test_paths:
        print("No test images found. Please check your data folders.")
        return
        
    dataset = TestDataset(test_paths)
    # Batch size 1 is standard for saving individual images cleanly
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False) 
    
    print(f"Starting prediction on {len(test_paths)} images...")
    
    with torch.no_grad(): # Disable gradient calculation for faster inference
        for i, (img, img_path) in enumerate(dataloader):
            img = img.to(device)
            
            # Predict the enhanced image
            enhanced_img, _ = model(img)
            
            # Save the predicted tensor as a standard PNG image
            filename = os.path.basename(img_path[0])
            save_path = os.path.join(output_dir, f"enhanced_{filename}")
            vutils.save_image(enhanced_img, save_path)
            
            if (i + 1) % 50 == 0:
                print(f"Processed {i + 1}/{len(test_paths)} images...")
                
    print(f"\nSuccess! All enhanced images have been saved to the '{output_dir}' folder.")

if __name__ == '__main__':
    test_model()