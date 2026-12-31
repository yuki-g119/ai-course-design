"""任务七核心函数：字母表划分、配对 episode 采样、MAML 内循环与原型距离。"""
import random
import torch
import torch.nn.functional as F
from torch.func import functional_call


def split_alphabets(alphabets, seed=2026):
    # 按字母表隔离划分 24 个训练字母表与 6 个验证字母表
    names = sorted(set(alphabets))
    assert len(names) == 30
    random.Random(seed).shuffle(names)
    train, val = set(names[:24]), set(names[24:])
    assert len(train) == 24 and len(val) == 6 and not train.intersection(val)
    return train, val


def paired_episode(classes, rng):
    # 同一 episode 共享 15 张查询图，1-shot 支持集直接取 3-shot 的首张
    episode = []
    for class_id in rng.sample(sorted(classes), 5):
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
    # 在支持集上做 5 步快速适应，不原地改动原网络参数
    params = dict(model.named_parameters())
    buffers = {k: v.clone() for k, v in model.named_buffers()}
    for _ in range(steps):
        logits = functional_call(model, (params, buffers), (support,))
        loss = F.cross_entropy(logits, labels)
        grads = torch.autograd.grad(loss, tuple(params.values()),
                                    create_graph=not first_order)
        params = {k: p - lr * g
                  for (k, p), g in zip(params.items(), grads)}
    return params, buffers


def proto_logits(encoder, support, labels, query):
    # 计算 5 类支持集均值原型，并用负平方欧氏距离作为分类得分
    support_features = encoder(support)
    prototypes = torch.stack([support_features[labels == c].mean(0) for c in range(5)])
    query_features = encoder(query)
    return -(query_features[:, None] - prototypes[None]).square().sum(-1)
