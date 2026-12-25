import torch
import torch.nn as nn
import torch.nn.functional as F
from .encoder import Encoder

class ProtoNet(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.encoder = Encoder(channels)

    def logits(self, support, labels, query):
        features = self.encoder(support)
        prototypes = torch.stack([features[labels == c].mean(0) for c in range(5)])
        q = self.encoder(query)
        # 明确平方欧氏距离与温度 1，避免隐式尺度变化。
        return -(q[:, None] - prototypes[None]).square().sum(-1)

    def loss(self, support, labels, query, targets):
        return F.cross_entropy(self.logits(support, labels, query), targets)
