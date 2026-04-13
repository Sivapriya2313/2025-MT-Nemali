import os
import sys
import random
import torch
import numpy as np
from PIL import Image, ImageDraw
from torchvision import transforms

# -------------------------------------------------
# Fix Python path
# -------------------------------------------------
sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../phase1_sbir/src")
    )
)

from model_phase2 import Phase2ResNet50
from utils import set_seed


# -------------------------------------------------
# Noise function (same logic as eval)
# -------------------------------------------------
def add_noise(img, num_strokes=5):
    img = img.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for _ in range(num_strokes):
        x1, y1 = random.randint(0, w-1), random.randint(0, h-1)
        x2, y2 = random.randint(0, w-1), random.randint(0, h-1)
        draw.line((x1, y1, x2, y2), fill=255, width=1)
    return img


def load_image(path, gray=False):
    img = Image.open(path)
    return img.convert("L") if gray else img.convert("RGB")


def save_grid(query, retrieved, out_path):
    imgs = [query.convert("RGB")] + [img.convert("RGB") for img in retrieved]
    w, h = imgs[0].size
    canvas = Image.new("RGB", (w * len(imgs), h))
    for i, img in enumerate(imgs):
        canvas.paste(img, (i * w, 0))
    canvas.save(out_path)
    print("Saved:", out_path)


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    DATA_ROOT = "/data/42-julia-hpc-ai-patternrec/s445541/datasets/ChairV2"
    CKPT = "phase2_sbir/outputs_chair/ckpt_epoch_40.pth"
    OUT_DIR = "visualizations/phase2/chair_noisy"

    sketch_dir = os.path.join(DATA_ROOT, "testA")
    photo_dir = os.path.join(DATA_ROOT, "testB")
    os.makedirs(OUT_DIR, exist_ok=True)

    t_sketch = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    t_photo = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    model = Phase2ResNet50(pretrained=False).to(device)
    ckpt = torch.load(CKPT, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    sketch_files = sorted(
        [f for f in os.listdir(sketch_dir) if f.endswith(".png")]
    )[:5]

    photo_files = sorted(
        [f for f in os.listdir(photo_dir) if f.endswith(".png")]
    )

    with torch.no_grad():
        for sk in sketch_files:
            sk_img = load_image(os.path.join(sketch_dir, sk), gray=True)
            sk_img = add_noise(sk_img)

            sk_tensor = t_sketch(sk_img).unsqueeze(0).to(device)
            sk_emb, _ = model(sk_tensor)

            sims, photos = [], []
            for pid in photo_files:
                img = load_image(os.path.join(photo_dir, pid))
                img_t = t_photo(img).unsqueeze(0).to(device)
                emb, _ = model(img_t)
                sims.append(torch.cosine_similarity(sk_emb, emb).item())
                photos.append(img)

            topk = np.argsort(sims)[::-1][:5]
            retrieved = [photos[i] for i in topk]

            save_grid(
                sk_img,
                retrieved,
                os.path.join(OUT_DIR, sk.replace(".png", "_top5.png"))
            )


if __name__ == "__main__":
    main()
