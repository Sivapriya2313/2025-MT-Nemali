import csv
import os
import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from model_baseline import BaselineResNet50
from dataset_baseline import BaselineSBIRDataset
from utils import set_seed


# --------------------------------------------------
# TRUE Batch-Hard Triplet Loss
# --------------------------------------------------
def batch_hard_triplet_loss(sk_emb, ph_emb, margin=0.3, debug=False):
    """
    sk_emb: [B, D] sketch embeddings
    ph_emb: [B, D] photo embeddings
    """

    # Pairwise distance matrix
    dist = torch.cdist(sk_emb, ph_emb, p=2)  # [B, B]

    # Positive distances (matched pairs)
    pos_dist = dist.diagonal()

    # Mask diagonal to select negatives
    neg_dist = dist + torch.eye(dist.size(0), device=dist.device) * 1e6
    hardest_neg, _ = neg_dist.min(dim=1)

    # 🔍 DEBUG PRINT (use only for first batch)
    if debug:
        print("DEBUG | pos mean:", pos_dist.mean().item(),
              "neg mean:", hardest_neg.mean().item())

    loss = torch.relu(pos_dist - hardest_neg + margin)
    return loss.mean()


# --------------------------------------------------
# Transforms
# --------------------------------------------------
def get_transforms(img_size=224):
    t_sketch = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    t_photo = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])
    return t_sketch, t_photo


# --------------------------------------------------
# Main Training Script
# --------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--pairs_csv", required=True)
    parser.add_argument("--out_dir", default="./baseline_outputs")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--debug", action="store_true",
                        help="Print pos/neg distances for first batch only")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    t_sketch, t_photo = get_transforms(args.img_size)

    dataset = BaselineSBIRDataset(
        root=args.data_root,
        pairs_csv=args.pairs_csv,
        sketch_dir="trainA",
        photo_dir="trainB",
        img_ext_photo="png",
        transform_sketch=t_sketch,
        transform_photo=t_photo
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        drop_last=True
    )

    model = BaselineResNet50().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=120, gamma=0.1
    )

    os.makedirs(args.out_dir, exist_ok=True)

    # --------------------------------------------------
    # Training Loop
    # --------------------------------------------------
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for i, (sketch, pos, _) in enumerate(
                tqdm(loader, desc=f"Epoch {epoch+1}/{args.epochs}")):

            sketch = sketch.to(device)
            pos = pos.to(device)

            optimizer.zero_grad()

            sk_emb = model(sketch)
            ph_emb = model(pos)

            # Debug only on first batch of first epoch
            debug_flag = args.debug and epoch == 0 and i == 0

            loss = batch_hard_triplet_loss(
                sk_emb, ph_emb, debug=debug_flag
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        scheduler.step()

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch+1}: Avg Loss = {avg_loss:.4f}")

        # --------------------------------------------------
        # Save every 10 epochs
        # --------------------------------------------------
        if (epoch + 1) % 10 == 0:
            torch.save(
                model.state_dict(),
                os.path.join(args.out_dir, f"epoch_{epoch+1}.pth")
            )

        # --------------------------------------------------
        # Always save final model
        # --------------------------------------------------
        if (epoch + 1) == args.epochs:
            torch.save(
                model.state_dict(),
                os.path.join(args.out_dir, "final_model.pth")
            )



if __name__ == "__main__":
    main()
