import torch
import torch.nn as nn
import torch.nn.functional as F
from .encoder import Encoder

class Siamese(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.encoder = Encoder(channels)
        self.relation = nn.Linear(channels, 1)

    def pair_logits(self, support, query):
        s, q = self.encoder(support), self.encoder(query)
        return self.relation((q[:, None] - s[None]).abs()).squeeze(-1)

    def logits(self, support, labels, query):
        pair = self.pair_logits(support, query)
        return torch.stack([pair[:, labels == c].sigmoid().mean(1) for c in range(5)], 1)

    def loss(self, support, labels, query, targets):
        pair = self.pair_logits(support, query)
        same = targets[:, None] == labels[None]
        pos, neg = pair[same], pair[~same]
        # support/query 已隔离，正对不是图像自身；负对等量采样避免 1:4 不平衡。
        neg = neg[torch.randperm(neg.numel(), device=neg.device)[:pos.numel()]]
        scores = torch.cat([pos, neg])
        truth = torch.cat([torch.ones_like(pos), torch.zeros_like(neg)])
        return F.binary_cross_entropy_with_logits(scores, truth)
