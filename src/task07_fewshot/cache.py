"""仅加载冻结的内部 train/val，验证原图哈希后缓存 28×28 张量。

不打开 meta-test 清单、原始 evaluation 目录或全量 audit/index.json。
"""
import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import yaml
from PIL import Image
from .common import CONFIG, ROOT, RESULTS, read

class DevelopmentCache:
    def __init__(self, device='cuda'):
        self.train = read(CONFIG / 'splits/meta-train.json')
        self.val = read(CONFIG / 'splits/meta-val.json')
        assert len(self.train) == 14999 and len(self.val) == 4280
        assert len({r['class_id'] for r in self.train}) == 750
        assert len({r['class_id'] for r in self.val}) == 214
        assert len({r['alphabet'] for r in self.train}) == 24
        assert len({r['alphabet'] for r in self.val}) == 6
        for key in ['alphabet', 'class_id', 'id', 'sha256']:
            assert not {r[key] for r in self.train} & {r[key] for r in self.val}
        self.rows = self.train + self.val
        assert all(r['source'] == 'background' and r['selected'] for r in self.rows)
        assert not any(r['relative'] == 'Braille/character01/0192_19.png' for r in self.rows)
        local = yaml.safe_load((CONFIG.parent / 'paths.local.yaml').read_text(encoding='utf-8'))
        background = (ROOT / local['task07_fewshot']['background']).resolve()
        def load(row):
            raw = (background / row['relative']).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == row['sha256'], row['id']
            with Image.open(io.BytesIO(raw)) as im:
                im = im.convert('L').resize((28, 28), Image.Resampling.BILINEAR)
                array = np.asarray(im, dtype=np.float32).copy() / 255.0
            return torch.from_numpy(array).unsqueeze(0)
        with ThreadPoolExecutor(max_workers=8) as pool:
            tensors = list(pool.map(load, self.rows))
        if str(device).startswith('cuda'):
            from .safety import gpu_idle, GPUBusy
            idle, occupancy = gpu_idle()
            if not idle:
                raise GPUBusy(occupancy)
        self.images = torch.stack(tensors).to(device)
        assert self.images.dtype == torch.float32
        assert 0 <= self.images.min() and self.images.max() <= 1
        self.positions = {r['id']: i for i, r in enumerate(self.rows)}
        self.device = torch.device(device)
        self.val_episodes = read(RESULTS / 'episodes/meta-val_paired.json')
        assert len(self.val_episodes) == 200
        val_ids = {r['id']: r for r in self.val}
        for e in self.val_episodes:
            assert len(e['classes']) == 5
            assert len({c['class_id'] for c in e['classes']}) == 5
            for c in e['classes']:
                assert len(c['support3']) == 3 and len(c['query']) == 15
                rs = c['support3'] + c['query']
                assert len({r['sha256'] for r in rs}) == 18
                assert all(r['id'] in val_ids and r['sha256'] == val_ids[r['id']]['sha256']
                           and r['class_id'] == c['class_id'] for r in rs)
        self.prepared_val = {shot: [self.prepare(e, shot) for e in self.val_episodes] for shot in [1, 3]}

    def prepare(self, episode, shot):
        assert shot in [1, 3]
        s = [self.positions[r['id']] for c in episode['classes'] for r in c['support3'][:shot]]
        q = [self.positions[r['id']] for c in episode['classes'] for r in c['query']]
        return (torch.tensor(s, device=self.device),
                torch.arange(5, device=self.device).repeat_interleave(shot),
                torch.tensor(q, device=self.device),
                torch.arange(5, device=self.device).repeat_interleave(15))

    def materialize(self, prepared):
        s, labels, q, targets = prepared
        return self.images[s], labels, self.images[q], targets
