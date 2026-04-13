import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)
sys.path.append(PROJECT_ROOT)

from phase1_sbir.src.dataset_phase1final import Phase1Dataset

import argparse
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model_phase2 import Phase2ResNet50
from phase1_sbir.src.utils import set_seed, makedirs


# --------------------------------------------------
# Batch-hard loss (reuse)
# --------------------------------------------------
def batch_hard_triplet_loss(sk_emb, ph_emb, margin=0.3):
    dist = torch.cdist(sk_emb, ph_emb, p=2)
    pos = dist.diagonal()
    neg = dist + torch.eye(dist.size(0), device=dist.device) * 1e6
    hardest_neg, _ = neg.min(dim=1)
    return torch.relu(pos - hardest_neg + margin).mean()


# --------------------------------------------------
# Args
# --------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--pairs_csv", required=True)
    p.add_argument("--phase1_ckpt", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gpu", default="0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lambda_abs", type=float, default=0.2)
    return p.parse_args()


# --------------------------------------------------
# Main
# --------------------------------------------------
def main():
    args = parse_args()
    set_seed(args.seed)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    makedirs(args.out_dir)

    print("Loading dataset...")
    dataset = Phase1Dataset(
        root=args.data_root,
        pairs_csv=args.pairs_csv,
        sketch_dir="trainA",
        photo_dir="trainB"
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        drop_last=True
    )

    print("Building model...")
    model = Phase2ResNet50(pretrained=True).to(device)

    print("Loading Phase-1 checkpoint:", args.phase1_ckpt)
    ckpt = torch.load(args.phase1_ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state"], strict=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=30, gamma=0.1
    )

    print("Starting Phase-2 training...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        for batch in tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}"):
            sketch_full, sketch_partial, _, pos_img, _, _ = batch

            sketch_full = sketch_full.to(device)
            sketch_partial = sketch_partial.to(device)
            pos_img = pos_img.to(device)

            optimizer.zero_grad()

            emb_full, abs_full = model(sketch_full)
            emb_part, abs_part = model(sketch_partial)
            emb_pos, _ = model(pos_img)

            loss_rank = batch_hard_triplet_loss(emb_part, emb_pos)
            loss_abs = (1.0 - F.cosine_similarity(emb_part, emb_full)).mean()

            loss = loss_rank + args.lambda_abs * loss_abs
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(loader)

        print(f"Epoch {epoch} avg loss: {avg_loss:.4f}")

        torch.save(
            {"epoch": epoch, "model_state": model.state_dict()},
            os.path.join(args.out_dir, f"ckpt_epoch_{epoch}.pth")
        )


if __name__ == "__main__":
    main()
