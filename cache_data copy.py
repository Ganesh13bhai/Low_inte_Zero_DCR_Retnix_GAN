"""Pack the 4,500 FiveK training images (all but the last 500, sorted) into one uint8 tensor."""
import glob
import torch
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm

N_HOLDOUT = 500


def build_packed_cache(src="data/fivek/input/*.png", out="data/fivek/fivek_256_packed.pt"):
    paths = sorted(glob.glob(src))
    assert len(paths) > N_HOLDOUT, f"No/too few images found for pattern {src}"
    train_paths = paths[:-N_HOLDOUT]
    tf = T.Compose([T.Resize((256, 256)), T.PILToTensor()])  # uint8
    packed = torch.empty((len(train_paths), 3, 256, 256), dtype=torch.uint8)
    for i, p in enumerate(tqdm(train_paths, desc="Packing")):
        packed[i] = tf(Image.open(p).convert("RGB"))
    torch.save(packed, out)
    print(f"Saved {len(train_paths)} images to {out}")


if __name__ == "__main__":
    build_packed_cache()
