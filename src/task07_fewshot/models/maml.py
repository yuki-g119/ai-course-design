"""函数式二阶 MAML。支持标签进入内循环，查询标签仅用于外循环。"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call
from .encoder import Encoder

class MAML(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.encoder = Encoder(channels)
        self.head = nn.Linear(channels, 5)

    def forward(self, x):
        return self.head(self.encoder(x))

    def adapt(self, support, labels, steps=1, inner_lr=0.1, first_order=False):
        # 不做任何原地赋值；每任务独立 fast 参数字典及 buffer 副本。
        params = dict(self.named_parameters())
        buffers = {k: v.clone() for k, v in self.named_buffers()}
        for _ in range(steps):
            loss = F.cross_entropy(functional_call(self, (params, buffers), (support,)), labels)
            grads = torch.autograd.grad(loss, tuple(params.values()), create_graph=not first_order)
            params = {k: p - inner_lr * g for (k, p), g in zip(params.items(), grads)}
        return params, buffers

    def logits(self, support, labels, query, steps=1, first_order=False, inner_lr=0.1):
        params, buffers = self.adapt(support, labels, steps=steps, first_order=first_order, inner_lr=inner_lr)
        return functional_call(self, (params, buffers), (query,))

    def loss(self, support, labels, query, targets, steps=1, first_order=False, inner_lr=0.1):
        return F.cross_entropy(self.logits(support, labels, query, steps, first_order, inner_lr), targets)

def sequential_meta_backward(model, tasks, steps=1):
    """顺序释放各任务计算图；梯度累积到共享初始化，不执行正式优化。"""
    model.zero_grad(set_to_none=True)
    losses = []
    for task in tasks:
        loss = model.loss(*task, steps=steps) / len(tasks)
        loss.backward()
        losses.append(float(loss.detach()))
    return sum(losses)
