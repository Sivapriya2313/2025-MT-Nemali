import os
import argparse
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm

from model_phase1 import Phase1ResNet50
from dataset_phase1 import (
    add_noise_strokes_raster,
    generate_partial_sketch_raster,
)
from utils import set_seed

def find_image_with_any_ext(folder, base_name):
    base_name = str(base_name)   # 🔥 THIS LINE FIXES EVERYTHING
    for ext in [".jpg", ".png", ".jpeg", ".JPG", ".PNG"]:
        path = os.path.join(folder, base_name + ext)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"No image found for {base_name} in {folder}")


# -----------------------
# Image loading helpers
# -----------------------
def load_image(path, gray=False, size=224):
    img = Image.open(path)
    if gray:
        img = img.convert("L")
    else:
        img = img.convert("RGB")
    img = img.resize((size, size))
    return img

def get_transform(gray):
    if gray:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ])

# -----------------------
# Main
# -----------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--pairs_csv", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out_dir", default="vis_results")
    parser.add_argument("--mode", choices=["clean", "noise", "partial"], required=True)
    parser.add_argument("--partial_frac", type=float, default=0.3)
    parser.add_argument("--num_sketches", type=int, default=10)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    set_seed(42)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.out_dir, exist_ok=True)

    # -----------------------
    # Load model
    # -----------------------
    model = Phase1ResNet50(emb_dim=512, pretrained=False).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # -----------------------
    # Load pairs
    # -----------------------
    import pandas as pd
    df = pd.read_csv(args.pairs_csv)

    sketch_ids = df["sketch_id"].astype(str).tolist()
    photo_ids = sorted(df["image_id"].astype(str).unique().tolist())

    sketch_dir = os.path.join(args.data_root, "testA")
    photo_dir = os.path.join(args.data_root, "testB")

    tf_sketch = get_transform(gray=True)
    tf_photo = get_transform(gray=False)

    # -----------------------
    # Precompute photo embeddings
    # -----------------------
    print("Extracting photo embeddings...")
    photo_embs = []
    for pid in tqdm(photo_ids):
        photo_path = find_image_with_any_ext(photo_dir, pid)
        img = load_image(photo_path, gray=False)

        img = tf_photo(img).unsqueeze(0).to(device)
        with torch.no_grad():
            emb, _ = model(img)
        photo_embs.append(emb.cpu().numpy())
    photo_embs = np.vstack(photo_embs)

    # -----------------------
    # Visualize sketches
    # -----------------------
    print(f"Visualizing {args.mode} sketches...")
    for idx in range(args.num_sketches):
        sk_id = sketch_ids[idx]
        sk_path = find_image_with_any_ext(sketch_dir, sk_id)
        sk_img = load_image(sk_path, gray=True)

        # ---- Apply mode ----
        if args.mode == "noise":
            sk_img = add_noise_strokes_raster(sk_img)
        elif args.mode == "partial":
            sk_img = generate_partial_sketch_raster(
                sk_img, keep_frac=args.partial_frac
            )

        sk_tensor = tf_sketch(sk_img).unsqueeze(0).to(device)

        with torch.no_grad():
            sk_emb, _ = model(sk_tensor)

        sim = sk_emb.cpu().numpy() @ photo_embs.T
        topk = np.argsort(-sim[0])[:10]

        # ---- Plot ----
        fig, axes = plt.subplots(1, 11, figsize=(22, 3))
        axes[0].imshow(sk_img, cmap="gray")
        axes[0].set_title("Sketch")
        axes[0].axis("off")

        for i, rank in enumerate(topk):
            pid = photo_ids[rank]
            photo_path = find_image_with_any_ext(photo_dir, pid)
            img = load_image(photo_path)

            axes[i + 1].imshow(img)
            axes[i + 1].set_title(f"Top-{i+1}")
            axes[i + 1].axis("off")

        save_path = os.path.join(
            args.out_dir, f"{args.mode}_{sk_id}.png"
        )
        plt.tight_layout()
        plt.savefig(save_path, dpi=200)
        plt.close()

        print(f"Saved {save_path}")

if __name__ == "__main__":
    main()
