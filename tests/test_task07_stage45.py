import numpy as np
import pytest
import torch
import torch.nn.functional as F
from src.task07_fewshot.models.protonet_cosine import CosineProtoNet
from src.task07_fewshot.train import load_config,loss_for_task
from src.task07_fewshot.evaluate import bootstrap

def test_frozen_ablation_configs():
    for shot in [1,3]:
        first=load_config('fomaml',shot);second=load_config('maml',shot)
        for key in ['inner_steps','inner_lr','meta_batch','updates','gradient_clip_norm','seed','lr']:
            assert first[key]==second[key]
        assert first['first_order'] and not first['create_graph']
        assert load_config('protonet_cosine',shot)['logit_scale']==10
        repeat=load_config('protonet_repeat',shot)
        assert repeat['seed']==repeat['train_episode_seed']==2027

def test_cosine_scale_and_gradient():
    torch.set_num_threads(2);torch.manual_seed(2026)
    m=CosineProtoNet(channels=8);s=torch.rand(5,1,28,28);y=torch.arange(5);q=torch.rand(5,1,28,28)
    p=m.encoder(s);expected=10*F.normalize(m.encoder(q),dim=-1)@F.normalize(p,dim=-1).T
    assert torch.allclose(m.logits(s,y,q),expected)
    m.loss(s,y,q,y).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())

def test_fomaml_flag_reaches_model():
    class Recorder:
        def loss(self,*args,**kwargs):return kwargs
    cfg=load_config('fomaml',1)
    assert loss_for_task(Recorder(),(),cfg)=={'steps':5,'inner_lr':0.4,'first_order':True}

def test_bootstrap_constant():
    assert np.allclose(bootstrap(np.full(1000,0.5)),[0.5,0.5])
    assert np.allclose(bootstrap(np.zeros(1000)),[0,0])

def test_freeze_gate_precedes_test_index_read(monkeypatch):
    import src.task07_fewshot.test_protocol as module
    def blocked():raise RuntimeError('not frozen')
    def forbidden(path):raise AssertionError('must not read test data')
    monkeypatch.setattr(module,'verify',blocked)
    monkeypatch.setattr(module,'read',forbidden)
    with pytest.raises(RuntimeError,match='not frozen'):module.generate()

@pytest.mark.parametrize('family,algorithm',[
    ('protonet','protonet'),('protonet_cosine','protonet'),('siamese','siamese'),
    ('maml','maml'),('fomaml','maml')])
def test_benchmark_split_matches_prediction(family,algorithm):
    from src.task07_fewshot.train import CLASSES
    from src.task07_fewshot.benchmark import support_state,query_logits
    from src.task07_fewshot.evaluate import predict
    torch.set_num_threads(2);torch.manual_seed(2026)
    model=CLASSES[family](channels=8)
    item={'family':family,'config':{'algorithm':algorithm}}
    s=torch.rand(5,1,28,28);y=torch.arange(5);q=torch.rand(5,1,28,28)
    state=support_state(model,item,s,y)
    assert torch.allclose(query_logits(model,item,state,y,q),predict(model,item,s,y,q),atol=1e-5,rtol=1e-4)
