"""一次性盲测固定 1000 个 episode；只加载已冻结权重，不做参数选择。"""
import itertools
import numpy as np
import torch
from torch.func import functional_call
from .common import ROOT,RESULTS,read,sha
from .freeze import verify,PATH
from .test_protocol import TestCache,MANIFEST
from .train import CLASSES,atomic_json

def bootstrap(values):
    x=np.asarray(values,dtype=np.float64)
    rng=np.random.default_rng(2026);means=[]
    for _ in range(50):
        idx=rng.integers(0,len(x),size=(200,len(x)))
        means.extend(x[idx].mean(1).tolist())
    return np.percentile(means,[2.5,97.5]).tolist()

def load_model(item,device='cuda'):
    assert sha(ROOT/item['checkpoint'])==item['checkpoint_sha256']
    checkpoint=torch.load(ROOT/item['checkpoint'],map_location=device,weights_only=False)
    model=CLASSES[item['family']](channels=32).to(device)
    model.load_state_dict(checkpoint['model']);model.eval()
    return model

def predict(model,item,support,labels,query):
    if item['config']['algorithm']=='maml':
        with torch.enable_grad():
            params,buffers=model.adapt(support,labels,steps=5,inner_lr=0.4,first_order=True)
        with torch.no_grad():return functional_call(model,(params,buffers),(query,))
    with torch.no_grad():return model.logits(support,labels,query)

def run(cache=None):
    frozen=verify()
    cache=cache or TestCache()
    results=[]
    for item in frozen['models']:
        path=RESULTS/'final'/f'{item["name"]}.json'
        if path.exists():
            result=read(path)
            assert result['checkpoint_sha256']==item['checkpoint_sha256'] and result['episode_manifest_sha256']==sha(MANIFEST)
            results.append(result);continue
        model=load_model(item);predictions=[];correct=[]
        for i in range(1000):
            support,labels,query,targets=cache.task(item['shot'],i)
            logits=predict(model,item,support,labels,query)
            assert torch.isfinite(logits).all()
            pred=logits.argmax(1)
            predictions.append(pred.cpu().tolist());correct.append(int((pred==targets).sum()))
        values=np.asarray(correct,dtype=np.float64)/75
        result=dict(**item,episode_manifest_sha256=sha(MANIFEST),freeze_sha256=sha(PATH),
            mean_accuracy=float(values.mean()),episode_sd=float(values.std(ddof=1)),
            bootstrap95=bootstrap(values),bootstrap_resamples=10000,episode_correct=correct,
            episode_accuracies=values.tolist(),predictions=predictions)
        atomic_json(path,result);results.append(result)
        print('FINAL',item['name'],result['mean_accuracy'],flush=True)
        del model;torch.cuda.empty_cache()
    comparisons=[]
    by={(r['family'],r['shot']):r for r in results}
    pairs=[]
    for f in ['protonet','siamese','maml','fomaml','protonet_cosine','protonet_repeat']:
        pairs.append((by[f,3],by[f,1],'3shot_minus_1shot'))
    for s in [1,3]:
        for a,b in itertools.combinations(['protonet','siamese','maml'],2):pairs.append((by[a,s],by[b,s],'core_algorithm_difference'))
        for a,b in [('fomaml','maml'),('protonet_cosine','protonet'),('protonet_repeat','protonet')]:
            pairs.append((by[a,s],by[b,s],'ablation_or_seed_difference'))
    for a,b,kind in pairs:
        difference=np.asarray(a['episode_accuracies'])-np.asarray(b['episode_accuracies'])
        comparisons.append(dict(a=a['name'],b=b['name'],kind=kind,mean_difference=float(difference.mean()),
                                bootstrap95=bootstrap(difference),bootstrap_resamples=10000))
    atomic_json(RESULTS/'final/summary.json',dict(models=[{k:v for k,v in r.items() if k not in ['predictions','episode_correct','episode_accuracies']} for r in results],
        paired_comparisons=comparisons,limitations=['同一图像可跨 episode 复用；episode CI 不等于训练种子不确定性',
        '多项配对 CI 未做多重比较校正；仅作预先指定的探索性比较','只有 ProtoNet 有两个训练种子，不足以稳定估计跨种子分布']))
    return results

if __name__=='__main__':run()
