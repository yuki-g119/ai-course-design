"""可由 CPU 冒烟独立调用的 MAML 边界校验，不依赖 pytest。"""
import torch
from .episodes import EpisodeSampler
from .data import load_episode
from .models.maml import MAML, sequential_meta_backward

def check_second_order():
    torch.manual_seed(2026)
    m=MAML(channels=8)
    t=load_episode(EpisodeSampler(seed=2026).sample(),1)
    full=torch.autograd.grad(m.loss(*t),tuple(m.parameters()))
    first=torch.autograd.grad(m.loss(*t,first_order=True),tuple(m.parameters()))
    difference=sum((a-b).abs().sum().item() for a,b in zip(full,first))
    assert difference>1e-6
    snapshot={k:v.clone() for k,v in m.state_dict().items()}
    fast1,_=m.adapt(*t[:2]);fast2,_=m.adapt(*t[:2])
    assert all(fast1[k].data_ptr()!=fast2[k].data_ptr() for k in fast1)
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in snapshot.items())
    sequential_meta_backward(m,[t,t])
    expected=torch.autograd.grad(m.loss(*t),tuple(m.parameters()))
    error=max((p.grad-g).abs().max().item() for p,g in zip(m.parameters(),expected))
    for p,g in zip(m.parameters(),expected):
        assert torch.isfinite(p.grad).all() and torch.allclose(p.grad,g,atol=2e-5,rtol=1e-4)
    return {'second_vs_first_order_gradient_l1_difference':difference,
            'sequential_meta_gradient_max_error':error}
