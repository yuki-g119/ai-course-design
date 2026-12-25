"""最终冻结闸门之后，才打开官方 evaluation 索引/图像并生成配对 episode。"""
import hashlib
import io
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from PIL import Image
from .common import ROOT,CONFIG,RESULTS,read,write,sha,data_roots
from .freeze import verify,PATH

MANIFEST=RESULTS/'episodes/meta-test_paired.json'

def generate():
    frozen=verify()  # 必须早于任何 meta-test 索引读取。
    rows=read(CONFIG/'splits/meta-test.json')
    assert len(rows)==13180 and len({r['class_id'] for r in rows})==659
    assert len({r['alphabet'] for r in rows})==20 and all(r['source']=='evaluation' for r in rows)
    dev=read(CONFIG/'splits/meta-train.json')+read(CONFIG/'splits/meta-val.json')
    for key in ['alphabet','class_id','id','sha256']:
        assert not {r[key] for r in rows}&{r[key] for r in dev}
    classes=defaultdict(list)
    for r in rows:classes[r['class_id']].append(r)
    assert all(len({r['sha256'] for r in rs})>=18 for rs in classes.values())
    rng=random.Random(2026);episodes=[]
    for i in range(1000):
        e=dict(episode_id=f'episode_{i:04d}',classes=[])
        for c in rng.sample(sorted(classes),5):
            rs=rng.sample(classes[c],18)
            assert len({r['sha256'] for r in rs})==18
            compact=[{k:r[k] for k in ['id','source','relative','class_id','sha256']} for r in rs]
            e['classes'].append(dict(class_id=c,support3=compact[:3],query=compact[3:]))
        episodes.append(e)
    write(MANIFEST,episodes,frozen=True)
    write(RESULTS/'freeze/test_protocol_evidence.json',dict(freeze_sha256=sha(PATH),
        test_index_sha256=sha(CONFIG/'splits/meta-test.json'),episode_manifest_sha256=sha(MANIFEST),
        episodes=1000,query_images_per_episode=75),frozen=True)
    return episodes,rows

class TestCache:
    def __init__(self,device='cuda'):
        self.episodes,rows=generate()
        root=data_roots()['evaluation']
        def load(row):
            raw=(root/row['relative']).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==row['sha256']
            with Image.open(io.BytesIO(raw)) as im:
                image=im.convert('L').resize((28,28),Image.Resampling.BILINEAR)
                return torch.from_numpy(np.asarray(image,dtype=np.float32).copy()/255).unsqueeze(0)
        with ThreadPoolExecutor(max_workers=8) as pool:images=list(pool.map(load,rows))
        self.images=torch.stack(images).to(device)
        self.positions={r['id']:i for i,r in enumerate(rows)}
        self.device=torch.device(device)
        self.prepared={s:[self.prepare(e,s) for e in self.episodes] for s in [1,3]}
    def prepare(self,e,shot):
        s=[self.positions[r['id']] for c in e['classes'] for r in c['support3'][:shot]]
        q=[self.positions[r['id']] for c in e['classes'] for r in c['query']]
        return (torch.tensor(s,device=self.device),torch.arange(5,device=self.device).repeat_interleave(shot),
                torch.tensor(q,device=self.device),torch.arange(5,device=self.device).repeat_interleave(15))
    def task(self,shot,index):
        s,y,q,t=self.prepared[shot][index]
        return self.images[s],y,self.images[q],t
