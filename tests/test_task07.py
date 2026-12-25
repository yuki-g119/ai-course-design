"""真实数据边界与二阶梯度链；仅 CPU 执行。"""
import io
import torch
import pytest
from torch.func import functional_call
from src.task07_fewshot.common import RESULTS, CONFIG, read
from src.task07_fewshot.episodes import EpisodeSampler
from src.task07_fewshot.data import load_episode
from src.task07_fewshot.models.protonet import ProtoNet
from src.task07_fewshot.models.siamese import Siamese
from src.task07_fewshot.models.maml import MAML, sequential_meta_backward

torch.set_num_threads(2)

def task():
    return load_episode(EpisodeSampler(seed=2026).sample(), 1)

def test_duplicate_selection():
    rows = read(RESULTS / 'audit/index.json')
    pair = [r for r in rows if r['relative'] in ['Braille/character01/0192_03.png', 'Braille/character01/0192_19.png']]
    assert len(pair) == 2 and pair[0]['sha256'] == pair[1]['sha256']
    assert [r['relative'] for r in pair if r['selected']] == ['Braille/character01/0192_03.png']

def test_split_isolation():
    rows = {s: read(CONFIG / f'splits/{s}.json') for s in ['meta-train', 'meta-val', 'meta-test']}
    for a,b in [('meta-train','meta-val'),('meta-train','meta-test'),('meta-val','meta-test')]:
        for k in ['alphabet','class_id','sha256','id']:
            assert not {r[k] for r in rows[a]} & {r[k] for r in rows[b]}

def test_paired_sampling_and_pixels():
    e = EpisodeSampler(seed=2026).sample()
    one, three = load_episode(e, 1), load_episode(e, 3)
    assert torch.equal(one[2], three[2]) and torch.equal(one[3], three[3])
    assert torch.equal(one[0], three[0].reshape(5,3,1,28,28)[:,0])
    assert one[0].shape == (5,1,28,28) and one[2].shape == (75,1,28,28)
    assert set(one[1].tolist()) == set(range(5))
    assert torch.equal(torch.bincount(one[3]), torch.full((5,),15))
    for c in e['classes']:
        hashes=[r['sha256'] for r in c['support3']+c['query']]
        assert len(set(hashes)) == 18
    assert one[0].dtype == torch.float32
    assert 0 <= one[0].min() < 0.5 and 0.99 < one[0].max() <= 1
    assert one[0].mean() > 0.5
    assert one[0][:,:,0,:].mean() > 0.8

def test_sampler_reproducible_and_no_test_access():
    assert EpisodeSampler(seed=2026).sample() == EpisodeSampler(seed=2026).sample()
    with pytest.raises(AssertionError):EpisodeSampler('meta-test')

@pytest.mark.parametrize('cls',[Siamese,ProtoNet,MAML])
def test_gradient_and_roundtrip(cls):
    torch.manual_seed(2026)
    model=cls(channels=8);t=task();before={k:v.clone() for k,v in model.state_dict().items()}
    loss=model.loss(*t);assert torch.isfinite(loss);loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert sum(p.grad.abs().sum().item() for p in model.parameters())>0
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
    buffer=io.BytesIO();torch.save(model.state_dict(),buffer);buffer.seek(0)
    other=cls(channels=8);other.load_state_dict(torch.load(buffer,weights_only=True))
    assert torch.allclose(model.logits(*t[:3]),other.logits(*t[:3]),atol=1e-6)

def test_maml_second_order_isolation_and_label_boundary():
    torch.manual_seed(2026);m=MAML(channels=8);t=task()
    initial={k:v.clone() for k,v in m.state_dict().items()}
    full=m.loss(*t);g2=torch.autograd.grad(full,tuple(m.parameters()))
    first=m.loss(*t,first_order=True);g1=torch.autograd.grad(first,tuple(m.parameters()))
    # 二阶与一阶外梯度确有差异，且都指向共享初始化。
    assert sum((a-b).abs().sum().item() for a,b in zip(g2,g1))>1e-6
    p1,b1=m.adapt(*t[:2]);p2,b2=m.adapt(*t[:2])
    assert all(p1[k].data_ptr()!=p2[k].data_ptr() for k in p1)
    assert all(torch.equal(initial[k],v) for k,v in m.state_dict().items())
    q=functional_call(m,(p1,b1),(t[2],));q2=m.logits(*t[:3])
    assert torch.allclose(q,q2)
    # 内循环 API 根本不接受 query 标签。
    import inspect
    assert 'targets' not in inspect.signature(m.adapt).parameters
    sequential_meta_backward(m,[t,t])
    expected=torch.autograd.grad(m.loss(*t),tuple(m.parameters()))
    for p,g in zip(m.parameters(),expected):assert torch.allclose(p.grad,g,atol=2e-5,rtol=1e-4)
