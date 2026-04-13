import os
import argparse
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset_phase1final import Phase1Dataset
from model_phase1 import Phase1ResNet50
from losses_phase1 import MultiGranularityLoss, AttentionConsistencyLoss
from utils import set_seed, makedirs


# --------------------------------------------------
# TRUE Batch-Hard Triplet Loss
# --------------------------------------------------
def batch_hard_triplet_loss(sk_emb, ph_emb, margin=0.3):
    """
    sk_emb: [B, D] sketch embeddings
    ph_emb: [B, D] photo embeddings
    """
    dist = torch.cdist(sk_emb, ph_emb, p=2)  # [B, B]

    pos = dist.diagonal()
    neg = dist + torch.eye(dist.size(0), device=dist.device) * 1e6
    hardest_neg, _ = neg.min(dim=1)

    loss = torch.relu(pos - hardest_neg + margin)
    return loss.mean()


# --------------------------------------------------
# Collate
# --------------------------------------------------
def collate_fn(batch):
    sketch_full = torch.stack([x[0] for x in batch])
    sketch_partial = torch.stack([x[1] for x in batch])
    sketch_noisy = torch.stack([x[2] for x in batch])
    pos = torch.stack([x[3] for x in batch])
    neg = torch.stack([x[4] for x in batch])
    fracs = torch.tensor([x[5] for x in batch], dtype=torch.float32)
    return sketch_full, sketch_partial, sketch_noisy, pos, neg, fracs


# --------------------------------------------------
# Args
# --------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--pairs_csv", required=True)
    p.add_argument("--out_dir", default="./outputs_phase1")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--gpu", default="0")
    p.add_argument("--noise_prob", type=float, default=0.4)
    p.add_argument("--partial_stages", nargs="+", type=float,
                   default=[0.5,0.7,1.0])
    p.add_argument("--seed", type=int, default=42)

    # loss weights
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.2)
    p.add_argument("--gamma", type=float, default=0.1)
    p.add_argument("--lambda_align", type=float, default=0.1)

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

    dataset = Phase1Dataset(
        root=args.data_root,
        pairs_csv=args.pairs_csv,
        sketch_dir="trainA",
        photo_dir="trainB",
        partial_stages=args.partial_stages,
        noise_prob=args.noise_prob
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=True
    )

    model = Phase1ResNet50(emb_dim=512, pretrained=True).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=1e-6
    )

    # ✅ LR DECAY (Phase-1 was missing this)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=100, gamma=0.1
    )

    mg_loss_fn = MultiGranularityLoss()
    att_loss_fn = AttentionConsistencyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for batch in tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}"):
            sketch_full, sketch_partial, sketch_noisy, pos_img, neg_img, fracs = batch

            sketch_full = sketch_full.to(device)
            sketch_partial = sketch_partial.to(device)
            sketch_noisy = sketch_noisy.to(device)
            pos_img = pos_img.to(device)
            neg_img = neg_img.to(device)
            fracs = fracs.to(device)

            optimizer.zero_grad()

            emb_full, att_full = model(sketch_full)
            emb_partial, att_partial = model(sketch_partial)
            emb_noisy, att_noisy = model(sketch_noisy)
            emb_pos, _ = model(pos_img)
            emb_neg, _ = model(neg_img)

            # --------------------------------------------------
            # 1️⃣ Clean + Partial Retrieval Anchors (FIX)
            # --------------------------------------------------
            loss_rank_partial = batch_hard_triplet_loss(
                emb_partial, emb_pos
            )
            loss_rank_clean = batch_hard_triplet_loss(
                emb_full, emb_pos
            )

            loss_rank = 0.5 * loss_rank_partial + 0.5 * loss_rank_clean

            # --------------------------------------------------
            # 2️⃣ Multi-granularity loss
            # --------------------------------------------------
            loss_mg = mg_loss_fn(emb_partial, emb_pos, fracs)

            # --------------------------------------------------
            # 3️⃣ Attention consistency
            # --------------------------------------------------
            loss_att = att_loss_fn(att_partial, att_noisy)

            # --------------------------------------------------
            # 4️⃣ Strengthened Partial-to-Full Alignment (FIX)
            # --------------------------------------------------
            align = 1.0 - F.cosine_similarity(emb_partial, emb_full)
            loss_align = align.mean()

            # --------------------------------------------------
            # TOTAL LOSS
            # --------------------------------------------------
            loss = (
                args.alpha * loss_rank
                + args.beta * loss_mg
                + args.gamma * loss_att
                + args.lambda_align * loss_align
            )

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        scheduler.step()

        avg_loss = running_loss / len(loader)
        print(f"Epoch {epoch} avg loss: {avg_loss:.4f}")

        torch.save(
            {"epoch": epoch, "model_state": model.state_dict()},
            os.path.join(args.out_dir, f"ckpt_epoch_{epoch}.pth")
        )


if __name__ == "__main__":
    main()
