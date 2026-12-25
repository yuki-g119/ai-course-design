"""mode=1 先转 L 再归一化，避免布尔值除以 255。"""
import numpy as np
import torch
from PIL import Image
from .common import data_roots

def load_image(row):
    path = data_roots()[row['source']] / row['relative']
    with Image.open(path) as im:
        im = im.convert('L').resize((28, 28), Image.Resampling.BILINEAR)
        image = np.asarray(im, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(image).unsqueeze(0)

def load_episode(episode, shot=1, device='cpu'):
    assert shot in [1, 3], '核心协议仅允许 1-shot / 3-shot'
    supports, labels, queries, targets = [], [], [], []
    for c, item in enumerate(episode['classes']):
        supports.extend(load_image(r) for r in item['support3'][:shot])
        labels.extend([c] * shot)
        queries.extend(load_image(r) for r in item['query'])
        targets.extend([c] * len(item['query']))
    return tuple(x.to(device) for x in [torch.stack(supports), torch.tensor(labels),
                                       torch.stack(queries), torch.tensor(targets)])
