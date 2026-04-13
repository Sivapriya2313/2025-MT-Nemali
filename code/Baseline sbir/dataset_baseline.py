import os
import random
from PIL import Image
import pandas as pd
from torch.utils.data import Dataset


class BaselineSBIRDataset(Dataset):
    """
    Minimal FG-SBIR dataset loader for baseline training.
    """
    def __init__(self, root, pairs_csv, transform_sketch=None, transform_photo=None,
                 sketch_dir="sketches", photo_dir="photos",
                 img_ext_sketch="png", img_ext_photo="jpg"):
        
        self.root = root
        self.df = pd.read_csv(pairs_csv)

        self.sketch_dir = os.path.join(root, sketch_dir)
        self.photo_dir = os.path.join(root, photo_dir)

        self.transform_sketch = transform_sketch
        self.transform_photo = transform_photo

        self.img_ext_sketch = img_ext_sketch
        self.img_ext_photo = img_ext_photo

        # For negatives
        self.photo_ids = self.df["image_id"].unique().tolist()

    def __len__(self):
        return len(self.df)

    def load_sketch(self, sid):
        path = os.path.join(self.sketch_dir, f"{sid}.{self.img_ext_sketch}")
        return Image.open(path).convert("L")

    def load_photo(self, pid):
        path = os.path.join(self.photo_dir, f"{pid}.{self.img_ext_photo}")
        return Image.open(path).convert("RGB")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sk_id = row["sketch_id"]
        pos_id = row["image_id"]

        sketch = self.load_sketch(sk_id)
        pos_img = self.load_photo(pos_id)

        # Sample negative
        neg_id = random.choice([i for i in self.photo_ids if i != pos_id])
        neg_img = self.load_photo(neg_id)

        if self.transform_sketch:
            sketch = self.transform_sketch(sketch)
        if self.transform_photo:
            pos_img = self.transform_photo(pos_img)
            neg_img = self.transform_photo(neg_img)

        return sketch, pos_img, neg_img
