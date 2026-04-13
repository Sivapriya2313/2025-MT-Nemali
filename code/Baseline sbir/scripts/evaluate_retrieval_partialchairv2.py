import os
import sys

# =====================
# Add project root
# =====================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import csv
import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

# =====================
# Dataset paths
# =====================
DATA_ROOT = "/data/42-julia-hpc-ai-patternrec/s445541/datasets/ChairV2"
PAIRS_CSV = os.path.join(DATA_ROOT, "pairs_test.csv")
SKETCH_DIR = os.path.join(DATA_ROOT, "testA")
PHOTO_DIR  = os.path.join(DATA_ROOT, "testB")

OUT_VIS = "visualizations_chair/partial/0.1"
os.makedirs(OUT_VIS, exist_ok=True)
PARTIAL_FRAC = 0.5
print("\nEvaluating BASELINE on PARTIAL sketches")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =====================
# Model
# =====================
from baseline_sbir.src.model_baseline import BaselineResNet50

model = BaselineResNet50(pretrained=False).to(DEVICE)
checkpoint_path = "baseline_sbir/outputs/chair/epoch_200.pth"
model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
model.eval()

def generate_partial(img, keep_frac):
    img_np = np.array(img.convert("L"))
    ys, xs = np.where(img_np > 10)
    num_keep = int(len(xs) * keep_frac)

    if num_keep < 10:
        return img

    idx = np.random.choice(len(xs), num_keep, replace=False)
    mask = np.zeros_like(img_np)
    mask[ys[idx], xs[idx]] = 255

    return Image.fromarray(mask).convert("RGB")
# =====================
# Transforms
# =====================

transform_photo = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

def extract_feature(img_path, transform):
    img = Image.open(img_path).convert("RGB")
    img_t = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feat = model(img_t)
    feat = feat / feat.norm(dim=1, keepdim=True)
    return feat.cpu().numpy()[0], img

# =====================
# Load test pairs
# =====================
pairs = []
with open(PAIRS_CSV) as f:
    reader = csv.DictReader(f)
    for row in reader:
        pairs.append((row["sketch_id"], row["image_id"]))

print(f"Loaded {len(pairs)} test pairs")

# =====================
# Photo features
# =====================
photo_feats = {}
photo_imgs = {}

for fname in tqdm(os.listdir(PHOTO_DIR), desc="Photos"):
    pid = os.path.splitext(fname)[0]
    feat, img = extract_feature(
        os.path.join(PHOTO_DIR, fname),
        transform_photo
    )
    photo_feats[pid] = feat
    photo_imgs[pid] = img

# =====================
# Visualization helper
# =====================
def save_visualization(sketch_img, ranked_ids, gt_id, save_path):
    plt.figure(figsize=(15, 3))

    plt.subplot(1, 11, 1)
    plt.imshow(sketch_img)
    plt.title("Partial Sketch")
    plt.axis("off")

    for i, pid in enumerate(ranked_ids[:10]):
        plt.subplot(1, 11, i + 2)
        plt.imshow(photo_imgs[pid])
        title = f"{i+1}"
        if pid == gt_id:
            title += " ✓"
        plt.title(title)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# =====================
# Retrieval
# =====================
top1 = top5 = top10 = 0
ap_sum = 0.0
for idx, (sketch_id, gt_id) in enumerate(tqdm(pairs, desc="Sketches")):
    sketch_path = os.path.join(SKETCH_DIR, sketch_id + ".png")

    # Load original sketch
    img = Image.open(sketch_path).convert("RGB")

    # Apply controlled partial masking
    img = generate_partial(img, PARTIAL_FRAC)

    # Extract feature
    img_t = transform_photo(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        feat = model(img_t)

    feat = feat / feat.norm(dim=1, keepdim=True)
    sketch_feat = feat.cpu().numpy()[0]
    sketch_img = img

    sims = [(pid, np.dot(sketch_feat, feat))
            for pid, feat in photo_feats.items()]
    sims.sort(key=lambda x: x[1], reverse=True)
    ranked = [x[0] for x in sims]

    if gt_id == ranked[0]: top1 += 1
    if gt_id in ranked[:5]: top5 += 1
    if gt_id in ranked[:10]: top10 += 1
    # ---- mAP (single GT) ----
    rank = ranked.index(gt_id) + 1   # 1-based rank
    ap_sum += 1.0 / rank

    if idx < 50:
        folder = "correct" if gt_id == ranked[0] else "incorrect"
        save_path = os.path.join(
            OUT_VIS, folder, f"{sketch_id}.png"
        )
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        save_visualization(sketch_img, ranked, gt_id, save_path)

n = len(pairs)
print("\nRESULTS (Partial):")
print(f"Top-1  : {top1/n:.4f}")
print(f"Top-5  : {top5/n:.4f}")
print(f"Top-10 : {top10/n:.4f}")
print(f"mAP    : {ap_sum/n:.4f}")
