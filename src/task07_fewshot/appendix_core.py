"""报告附录的独立核心示例；中文解释置于 LaTeX 正文，代码不触发文件读取。"""
import random
import torch
import torch.nn.functional as F
from torch.func import functional_call


def split_alphabets(alphabets, seed=2026):
    names = sorted(set(alphabets))
    assert len(names) == 30
    random.Random(seed).shuffle(names)
    train, val = set(names[:24]), set(names[24:])
    assert len(train) == 24 and len(val) == 6
    assert not train.intersection(val)
    return train, val


def paired_episode(classes, rng):
    episode = []
    for class_id in rng.sample(sorted(classes), 5):
        # Input lists already deduplicate image bytes by SHA-256.
        records = rng.sample(classes[class_id], 18)
        assert len({r["sha256"] for r in records}) == 18
        support3, query = records[:3], records[3:]
        episode.append({"class_id": class_id,
                        "support1": support3[:1],
                        "support3": support3,
                        "query": query})
    return episode


def maml_adapt(model, support, labels, steps=5, lr=0.4,
               first_order=False):
    params = dict(model.named_parameters())
    buffers = {k: v.clone() for k, v in model.named_buffers()}
    for _ in range(steps):
        logits = functional_call(model, (params, buffers), (support,))
        loss = F.cross_entropy(logits, labels)
        grads = torch.autograd.grad(loss, tuple(params.values()),
                                    create_graph=not first_order)
        params = {k: p - lr * g
                  for (k, p), g in zip(params.items(), grads)}
    # No query labels and no in-place mutation of model parameters.
    return params, buffers


def proto_logits(encoder, support, labels, query):
    support_features = encoder(support)
    prototypes = torch.stack([
        support_features[labels == c].mean(0) for c in range(5)])
    query_features = encoder(query)
    return -(query_features[:, None] - prototypes[None]).square().sum(-1)
