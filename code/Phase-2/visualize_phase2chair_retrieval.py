import os
import sys
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

# -------------------------------------------------
# Fix Python path so utils + phase1 code are found
# -------------------------------------------------
import os
import sys
sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../phase1_sbir/src")
    )
)

from model_phase2 import Phase2ResNet50
from utils import set_seed


# -------------------------------------------------
# Helper functions
# -------------------------------------------------
def load_image(path, gray=False):
    img = Image.open(path)
    return img.convert("L") if gray else img.convert("RGB")


def save_grid(query_img, retrieved_imgs, out_path):
    """
    Saves: [Query | Top-1 | Top-2 | Top-3 | Top-4 | Top-5]
    """
    imgs = [query_img.convert("RGB")] + [img.convert("RGB") for img in retrieved_imgs]
    w, h = imgs[0].size

    canvas = Image.new("RGB", (w * len(imgs), h))
    for i, img in enumerate(imgs):
        canvas.paste(img, (i * w, 0))

    canvas.save(out_path)
    print("Saved:", out_path)


# -------------------------------------------------
# Main
# -------------------------------------------------
def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------------------------
    # PATHS (EDIT IF NEEDED)
    # -------------------------
    DATA_ROOT = "/data/42-julia-hpc-ai-patternrec/s445541/datasets/ChairV2"
    CKPT = "phase2_sbir/outputs_chair/ckpt_epoch_40.pth"
    OUT_DIR = "visualizations/phase2/chair"

    sketch_dir = os.path.join(DATA_ROOT, "testA")
    photo_dir = os.path.join(DATA_ROOT, "testB")

    print("Sketch dir:", sketch_dir)
    print("Photo dir :", photo_dir)

    os.makedirs(OUT_DIR, exist_ok=True)

    # -------------------------
    # Transforms
    # -------------------------
    t_sketch = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    t_photo = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    # -------------------------
    # Load model
    # -------------------------
    model = Phase2ResNet50(pretrained=False).to(device)
    ckpt = torch.load(CKPT, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # -------------------------
    # IMPORTANT FIX: explicitly list PNG sketches
    # -------------------------
    sketch_files = sorted(
        [f for f in os.listdir(sketch_dir) if f.endswith(".png")]
    )[:5]   # visualize only 5 examples

    print("Found sketches:", sketch_files)

    photo_files = sorted(
        [f for f in os.listdir(photo_dir) if f.endswith(".png")]
    )

    # -------------------------
    # Visualization loop
    # -------------------------
    with torch.no_grad():
        for sk in sketch_files:
            # Load sketch
            sk_img = load_image(os.path.join(sketch_dir, sk), gray=True)
            sk_tensor = t_sketch(sk_img).unsqueeze(0).to(device)
            sk_emb, _ = model(sk_tensor)

            sims = []
            photos = []

            for pid in photo_files:
                img = load_image(os.path.join(photo_dir, pid))
                img_t = t_photo(img).unsqueeze(0).to(device)
                emb, _ = model(img_t)
                sims.append(torch.cosine_similarity(sk_emb, emb).item())
                photos.append(img)

            topk = np.argsort(sims)[::-1][:5]
            retrieved = [photos[i] for i in topk]

            out_path = os.path.join(
                OUT_DIR, sk.replace(".png", "_top5.png")
            )

            save_grid(sk_img, retrieved, out_path)


if __name__ == "__main__":
    main()
