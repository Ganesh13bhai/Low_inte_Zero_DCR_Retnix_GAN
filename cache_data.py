import os
import glob
import torch
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm

def build_packed_cache():
    all_fivek_paths = sorted(glob.glob('data/fivek/input/*.png'))
    train_paths = all_fivek_paths[:-500]
    
    # Official Zero-DCE GitHub training resolution: 256x256
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.PILToTensor() # Keeps as uint8 (1 byte per pixel instead of 4)
    ])
    
    print(f"Packing {len(train_paths)} images into a single contiguous tensor...")
    # Pre-allocate a single tensor in RAM (~884 MB total)
    packed_tensors = torch.empty((len(train_paths), 3, 256, 256), dtype=torch.uint8)
    
    for i, path in enumerate(tqdm(train_paths)):
        img = Image.open(path).convert('RGB')
        packed_tensors[i] = transform(img)
        
    save_path = 'data/fivek/fivek_256_packed.pt'
    torch.save(packed_tensors, save_path)
    print(f"Done! Saved all {len(train_paths)} images to '{save_path}' (Size: ~884 MB)")

if __name__ == '__main__':
    build_packed_cache()