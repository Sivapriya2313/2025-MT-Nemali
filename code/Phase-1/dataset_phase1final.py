import os
import random
import pandas as pd
from PIL import Image, ImageDraw
import numpy as np
from skimage import feature, morphology
from torch.utils.data import Dataset
import torchvision.transforms as T

# -----------------------------
# Transforms
# -----------------------------
def get_transforms(img_size=224):
    t_sketch = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize([0.5], [0.5])
    ])
    t_photo = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    return t_sketch, t_photo

# -----------------------------
# Helpers
# -----------------------------
def pil_to_gray_array(img):
    if img.mode != 'L':
        img = img.convert('L')
    return np.array(img)

def add_noise_strokes_raster(pil_img, min_lines=1, max_lines=4, thickness_range=(1,2)):
    img = pil_img.convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for _ in range(random.randint(min_lines, max_lines)):
        pts = [(random.randint(0,w-1), random.randint(0,h-1))
               for _ in range(random.randint(2,5))]
        draw.line(pts, fill=(0,0,0), width=random.randint(*thickness_range))
    return img.convert("L")

def generate_partial_sketch_raster(pil_img, keep_frac=0.3):
    arr = pil_to_gray_array(pil_img)
    edges = feature.canny(arr / 255.0).astype(np.uint8)
    if edges.sum() == 0:
        return pil_img
    skeleton = morphology.skeletonize(edges > 0).astype(np.uint8)
    coords = np.column_stack(np.where(skeleton > 0))
    if len(coords) == 0:
        return pil_img
    keep_n = max(1, int(len(coords) * keep_frac))
    idx = np.random.choice(len(coords), keep_n, replace=False)
    mask = np.zeros_like(skeleton)
    chosen = coords[idx]
    mask[chosen[:,0], chosen[:,1]] = 1
    mask = morphology.dilation(mask, morphology.disk(1)).astype(np.uint8) * 255
    return Image.fromarray(mask).convert("L")

# -----------------------------
# Dataset
# -----------------------------
class Phase1Dataset(Dataset):
    def __init__(self, root, pairs_csv, sketch_dir="trainA", photo_dir="trainB",
                 img_ext_sketch='png', img_ext_photo='png',
                 partial_stages=None, noise_prob=0.4, img_size=224):
        self.root = root
        self.df = pd.read_csv(pairs_csv)
        self.sketch_dir = os.path.join(root, sketch_dir)
        self.photo_dir = os.path.join(root, photo_dir)
        self.partial_stages = partial_stages or [1.0]
        self.noise_prob = noise_prob
        self.t_sketch, self.t_photo = get_transforms(img_size)
        self.photo_ids = self.df['image_id'].unique().tolist()

    def __len__(self):
        return len(self.df)

    def load_sketch(self, sid):
        for ext in ["png","jpg","jpeg"]:
            p = os.path.join(self.sketch_dir, f"{sid}.{ext}")
            if os.path.exists(p):
                return Image.open(p).convert("L")
        raise FileNotFoundError(sid)

    def load_photo(self, pid):
        for ext in ["png","jpg","jpeg"]:
            p = os.path.join(self.photo_dir, f"{pid}.{ext}")
            if os.path.exists(p):
                return Image.open(p).convert("RGB")
        raise FileNotFoundError(pid)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sk_id = row["sketch_id"]
        pos_id = row["image_id"]

        sketch_full = self.load_sketch(sk_id)
        pos_img = self.load_photo(pos_id)
        neg_id = random.choice([p for p in self.photo_ids if p != pos_id])
        neg_img = self.load_photo(neg_id)

        partial_frac = random.choice(self.partial_stages)

        # FULL
        sketch_full_tensor = self.t_sketch(sketch_full)

        # PARTIAL
        sketch_partial = generate_partial_sketch_raster(sketch_full, keep_frac=partial_frac)
        sketch_partial_tensor = self.t_sketch(sketch_partial)

        # NOISY PARTIAL
        if random.random() < self.noise_prob:
            sketch_noisy = add_noise_strokes_raster(sketch_partial)
        else:
            sketch_noisy = sketch_partial.copy()
        sketch_noisy_tensor = self.t_sketch(sketch_noisy)

        pos_tensor = self.t_photo(pos_img)
        neg_tensor = self.t_photo(neg_img)

        return (
            sketch_full_tensor,
            sketch_partial_tensor,
            sketch_noisy_tensor,
            pos_tensor,
            neg_tensor,
            float(partial_frac)
        )
