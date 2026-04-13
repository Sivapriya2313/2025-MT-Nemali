# losses_phase1.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiGranularityLoss(nn.Module):
    """
    Encourage partial sketch embedding to be close to positive image embedding.
    We'll weight by (1 - fraction) so more partial => stronger push.
    """
    def __init__(self):
        super().__init__()

    def forward(self, emb_partial, emb_pos, frac):
        # emb_partial, emb_pos: [B, D], frac: [B] in (0,1]
        diff = (emb_partial - emb_pos).pow(2).sum(dim=1)  # [B]
        weight = (1.0 - frac).to(emb_partial.device)     # partial => larger weight
        loss = (diff * weight).mean()
        return loss

class AttentionConsistencyLoss(nn.Module):
    """
    L1 between attention maps of clean vs noisy sketches.
    att maps have shape [B,1,H,W]
    """
    def __init__(self):
        super().__init__()

    def forward(self, att_a, att_b):
        return torch.mean(torch.abs(att_a - att_b))
