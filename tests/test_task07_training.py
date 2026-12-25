"""正式入口关键配置回归，使用 CPU 小模型，不进行优化或读取测试集。"""
import torch
import torch.nn.functional as F
from torch.func import functional_call
from src.task07_fewshot.train import load_config, loss_for_task
from src.task07_fewshot.models.maml import MAML

def test_development_only_fingerprints_and_splits():
    from src.task07_fewshot.common import CONFIG,read
    train=read(CONFIG/'splits/meta-train.json')
    val=read(CONFIG/'splits/meta-val.json')
    assert len(train)==14999 and len(val)==4280
    for key in ['alphabet','class_id','id','sha256']:
        assert not {r[key] for r in train}&{r[key] for r in val}
    assert all(r['source']=='background' for r in train+val)
    assert not any(r['relative']=='Braille/character01/0192_19.png' for r in train+val)

def test_six_frozen_configs_and_pair_accounting():
    for a in ['protonet','siamese','maml']:
        for s in [1,3]:
            cfg=load_config(a,s)
            assert cfg['updates']*cfg['meta_batch']==12000
            assert cfg['lr']==0.001 and not cfg['amp']
            assert not any('meta-test' in key for key in cfg['data_fingerprints'])
            if a=='siamese':
                assert cfg[f'pair_batch_size_{s}shot']==cfg['meta_batch']*2*75*s
                assert cfg[f'pair_exposures_{s}shot']==3000*cfg[f'pair_batch_size_{s}shot']

def test_inner_lr_is_not_ignored_by_training_entry():
    torch.set_num_threads(2);torch.manual_seed(2026)
    m=MAML(channels=8)
    support=torch.rand(5,1,28,28);labels=torch.arange(5)
    query=torch.rand(5,1,28,28);targets=torch.arange(5)
    cfg={'algorithm':'maml','inner_steps':5,'inner_lr':0.4}
    actual=loss_for_task(m,(support,labels,query,targets),cfg)
    fast,buffers=m.adapt(support,labels,steps=5,inner_lr=0.4,first_order=False)
    expected=F.cross_entropy(functional_call(m,(fast,buffers),(query,)),targets)
    assert torch.allclose(actual,expected)
    grads=torch.autograd.grad(actual,tuple(m.parameters()))
    assert all(torch.isfinite(g).all() for g in grads)
