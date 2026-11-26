import os
import glob
import rawpy
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class LowLightDataset(Dataset):
    def __init__(self, image_paths, is_raw=False, size=(512, 512)):
        self.image_paths = image_paths
        self.is_raw = is_raw
        self.transform = transforms.Compose([
            transforms.Resize(size),
            transforms.ToTensor() # Converts to [0, 1]
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        if self.is_raw:
            # Process RAW file (.ARW)
            with rawpy.imread(img_path) as raw:
                # postprocess converts to 8-bit RGB numpy array
                rgb_array = raw.postprocess(use_camera_wb=True, half_size=True, no_auto_bright=True)
            image = Image.fromarray(rgb_array)
        else:
            # Process standard RGB file (.png, .jpg)
            image = Image.open(img_path).convert('RGB')
            
        image = self.transform(image)
        return image, img_path

# Grab 2 images from both datasets
lol_paths = glob.glob('data/lol/low/*.png')[:2]
sid_paths = glob.glob('data/sid/short/*.ARW')[:2]

print("--- Data Pipeline Verification ---")

if not lol_paths or not sid_paths:
    print("Error: Missing images. Please check if your files are correctly placed in:")
    print("- data/lol/low/")
    print("- data/sid/short/")
else:
    test_rgb_dataset = LowLightDataset(lol_paths, is_raw=False)
    test_raw_dataset = LowLightDataset(sid_paths, is_raw=True)
    
    try:
        rgb_img, rgb_path = test_rgb_dataset[0]
        print(f"RGB (LOL) Success! Shape: {rgb_img.shape}, Max Val: {rgb_img.max():.2f}")
        
        raw_img, raw_path = test_raw_dataset[0]
        print(f"RAW (SID) Success! Shape: {raw_img.shape}, Max Val: {raw_img.max():.2f}")
        
        if rgb_img.shape == raw_img.shape == torch.Size([3, 512, 512]):
            print("\nVERIFIED: All tensors are correctly sized at [3, 512, 512].")
            print("Your PyTorch data pipeline is working perfectly!")
    except Exception as e:
        print(f"\nPipeline Error: {e}")