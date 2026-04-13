import sys
import os

# Add phase1_sbir/src to Python path
sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../phase1_sbir/src")
    )
)
import argparse
import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image, ImageDraw
from tqdm import tqdm

from model_phase2 import Phase2ResNet50
from utils import set_seed

# ===============================
# Noise augmentation (RASTER)
# ===============================
def add_noise_strokes_raster(img, num_strokes=5):
    img = img.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size

    for _ in range(num_strokes):
        x1, y1 = np.random.randint(0, w), np.random.randint(0, h)
        x2, y2 = np.random.randint(0, w), np.random.randint(0, h)
        draw.line((x1, y1, x2, y2), fill=255, width=1)

    return img


# ===============================
# Dataset
# ===============================
class SketchEvalNoiseDataset(Dataset):
    def __init__(self, df, root, transform, num_strokes):
        self.df = df
        self.root = root
        self.transform = transform
        self.num_strokes = num_strokes

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        sk_id = str(self.df.iloc[idx]["sketch_id"])
        img_path = os.path.join(self.root, "testA", sk_id + ".png")

        img = Image.open(img_path).convert("L")
        img = add_noise_strokes_raster(img, num_strokes=self.num_strokes)
        img = self.transform(img)

        return img, sk_id


# ===============================
# Embedding extraction
# ===============================
def extract_embeddings(model, loader, device):
    model.eval()
    embs, ids = [], []
    with torch.no_grad():
        for imgs, img_ids in tqdm(loader):
            imgs = imgs.to(device)
            e, _ = model(imgs)
            embs.append(e.cpu().numpy())
            ids.extend(img_ids)
    return np.vstack(embs), ids


def extract_photo_embeddings(model, photo_ids, root, transform, device):
    model.eval()
    embs, ids = [], []
    photo_dir = os.path.join(root, "testB")

    with torch.no_grad():
        for pid in tqdm(photo_ids):
            pid = str(pid)
            img_path = os.path.join(photo_dir, pid + ".png")
            img = Image.open(img_path).convert("RGB")
            img = transform(img).unsqueeze(0).to(device)
            e, _ = model(img)
            embs.append(e.cpu().numpy())
            ids.append(pid)

    return np.vstack(embs), ids


# ===============================
# Retrieval metrics
# ===============================
def average_precision(ranked_indices, gt_idx):
    hits = 0
    score = 0.0
    for i, idx in enumerate(ranked_indices):
        if idx == gt_idx:
            hits += 1
            score += hits / (i + 1)
    return score / hits if hits > 0 else 0.0


# ===============================
# Main
# ===============================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--pairs_csv", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--num_strokes", type=int, default=5)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(42)

    df = pd.read_csv(args.pairs_csv)
    gt_map = dict(zip(df["sketch_id"].astype(str), df["image_id"].astype(str)))

    sketch_ids = df["sketch_id"].astype(str).tolist()
    photo_ids = df["image_id"].astype(str).unique().tolist()

    t_sketch = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    t_photo = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    sketch_ds = SketchEvalNoiseDataset(df, args.data_root, t_sketch, num_strokes=args.num_strokes)
    sketch_loader = DataLoader(sketch_ds, batch_size=64, shuffle=False, num_workers=4)

    model = Phase2ResNet50(emb_dim=512, pretrained=False).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    print("Extracting noisy sketch embeddings...")
    sk_embs, sk_ids = extract_embeddings(model, sketch_loader, device)

    print("Extracting photo embeddings...")
    ph_embs, ph_ids = extract_photo_embeddings(model, photo_ids, args.data_root, t_photo, device)

    sim = sk_embs @ ph_embs.T
    ranks = np.argsort(-sim, axis=1)

    id2idx = {pid: i for i, pid in enumerate(ph_ids)}
    top1 = top5 = top10 = 0
    ap_scores = []

    for i, sk_id in enumerate(sk_ids):
        gt = gt_map[sk_id]
        gt_idx = id2idx[gt]

        if gt_idx == ranks[i, 0]:
            top1 += 1
        if gt_idx in ranks[i, :5]:
            top5 += 1
        if gt_idx in ranks[i, :10]:
            top10 += 1

        ap_scores.append(average_precision(ranks[i], gt_idx))

    N = len(sk_ids)
    print(f"Acc@1 = {top1/N:.4f}")
    print(f"Acc@5 = {top5/N:.4f}")
    print(f"Acc@10 = {top10/N:.4f}")
    print(f"mAP = {np.mean(ap_scores):.4f}")


if __name__ == "__main__":
    main()
