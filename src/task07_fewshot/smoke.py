"""CPU 极小工程校验；未优化模型，不产生正式实验指标。"""
import io
import torch
from .common import RESULTS, write
from .episodes import EpisodeSampler
from .data import load_episode
from .models.siamese import Siamese
from .models.protonet import ProtoNet
from .models.maml import MAML

def main():
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    e=EpisodeSampler(seed=2026).sample()
    result={'device':'cpu','engineering_only':True,'optimizer_steps':0,'models':[]}
    for shot in [1,3]:
        t=load_episode(e,shot)
        assert t[0].dtype==torch.float32 and 0<=t[0].min() and t[0].max()<=1
        assert t[0].mean()>0.5
        for cls in [Siamese,ProtoNet,MAML]:
            m=cls(channels=8)
            before={k:v.clone() for k,v in m.state_dict().items()}
            loss=m.loss(*t);assert torch.isfinite(loss);loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            norm=sum(p.grad.abs().sum().item() for p in m.parameters());assert norm>0
            assert all(torch.equal(v,m.state_dict()[k]) for k,v in before.items())
            # 实际保存/重载小检查点（内存），不产生磁盘权重。
            buf=io.BytesIO();torch.save(m.state_dict(),buf);buf.seek(0)
            restored=cls(channels=8);restored.load_state_dict(torch.load(buf,weights_only=True))
            assert torch.allclose(m.logits(*t[:3]),restored.logits(*t[:3]),atol=1e-6)
            result['models'].append(dict(model=cls.__name__,shot=shot,loss=float(loss.detach()),
                gradient_l1=norm,checkpoint_roundtrip=True,initial_parameters_unchanged=True))
        result[f'pixels_shot{shot}']={'min':float(t[0].min()),'max':float(t[0].max()),
                                    'mean':float(t[0].mean()),'border_mean':float(t[0][:,:,0,:].mean())}
    from .checks import check_second_order
    result['maml_checks']=check_second_order()
    result['second_order_vs_first_order_difference_verified']=True
    result['sequential_meta_gradient_equivalence_verified']=True
    write(RESULTS/'smoke/result.json',result)
    print(result)

if __name__=='__main__':main()
