"""保持原型均值不变，仅替换距离：logits = 10 * cosine(query, prototype)。"""
import torch
import torch.nn.functional as F
from .protonet import ProtoNet

class CosineProtoNet(ProtoNet):
    def logits(self, support, labels, query):
        features=self.encoder(support)
        prototypes=torch.stack([features[labels==c].mean(0) for c in range(5)])
        q=self.encoder(query)
        return 10.0*F.normalize(q,dim=-1)@F.normalize(prototypes,dim=-1).T
