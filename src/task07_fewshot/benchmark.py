"""冻结模型 FP32 算法延迟：GPU 驻留输入，含 Python 调度及 CUDA 同步。"""
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call
from .common import RESULTS
from .freeze import verify
from .evaluate import load_model,predict
from .test_protocol import TestCache
from .train import atomic_json

def support_state(model,item,support,labels):
    if item['config']['algorithm']=='maml':
        with torch.enable_grad():return model.adapt(support,labels,steps=5,inner_lr=0.4,first_order=True)
    with torch.no_grad():
        features=model.encoder(support)
        if item['config']['algorithm']=='protonet':
            return torch.stack([features[labels==c].mean(0) for c in range(5)])
        return features

def query_logits(model,item,state,labels,query):
    with torch.no_grad():
        algorithm=item['config']['algorithm']
        if algorithm=='maml':return functional_call(model,state,(query,))
        q=model.encoder(query)
        if algorithm=='protonet':
            if item['family']=='protonet_cosine':return 10*F.normalize(q,dim=-1)@F.normalize(state,dim=-1).T
            return -(q[:,None]-state[None]).square().sum(-1)
        pairs=model.relation((q[:,None]-state[None]).abs()).squeeze(-1)
        return torch.stack([pairs[:,labels==c].sigmoid().mean(1) for c in range(5)],1)

def run(cache=None):
    models=verify()['models'];cache=cache or TestCache();rows=[]
    for item in models:
        model=load_model(item)
        task=cache.task(item['shot'],0)
        state=support_state(model,item,*task[:2])
        split=query_logits(model,item,state,task[1],task[2])
        assert torch.allclose(split,predict(model,item,*task[:3]),atol=1e-5,rtol=1e-4)
        for i in range(10):
            s,y,q,_=cache.task(item['shot'],i)
            query_logits(model,item,support_state(model,item,s,y),y,q)
        torch.cuda.synchronize();measurements=[]
        for i in range(100):
            s,y,q,_=cache.task(item['shot'],i)
            torch.cuda.synchronize();start=time.perf_counter()
            state=support_state(model,item,s,y)
            torch.cuda.synchronize();middle=time.perf_counter()
            logits=query_logits(model,item,state,y,q)
            torch.cuda.synchronize();end=time.perf_counter()
            measurements.append([(middle-start)*1000,(end-middle)*1000,(end-start)*1000])
        x=np.asarray(measurements)
        rows.append(dict(name=item['name'],precision='fp32',shot=item['shot'],query_images=75,
            warmup=10,repeats=100,support_mean_ms=float(x[:,0].mean()),query_mean_ms=float(x[:,1].mean()),
            complete_mean_ms=float(x[:,2].mean()),complete_median_ms=float(np.median(x[:,2])),
            complete_p95_ms=float(np.percentile(x[:,2],95)),raw_ms=x.tolist(),
            boundary='GPU 驻留输入；包含 Python 调度、CUDA 同步与 support 编码/5步适应、query分类；不含读图、预处理、H2D',
            checkpoint_sha256=item['checkpoint_sha256']))
        atomic_json(RESULTS/'final/benchmark.json',rows)
        del model;torch.cuda.empty_cache()
    return rows

if __name__=='__main__':run()
