"""阶段③结束后，对固定前 20 个 meta-val support 做 MAML 适应诊断。

CPU、FP32、无外循环更新；数值为重放诊断，不冒充正式训练内环日志。
不读取 query 标签，不使用测试图像或测试清单。
"""
import torch
import torch.nn.functional as F
from torch.func import functional_call
from .common import RESULTS, ROOT, read
from .data import load_image
from .models.maml import MAML

def main():
    from .train import atomic_json
    torch.set_num_threads(2)
    episodes=read(RESULTS/'episodes/meta-val_paired.json')[:20]
    assert len(episodes)==20
    records=[]
    for shot in [1,3]:
        checkpoint=torch.load(ROOT/f'runs/task07/maml_{shot}shot_seed2026/best.pt',
                              map_location='cpu',weights_only=False)
        for setting in ['initialization','best_checkpoint']:
            torch.manual_seed(2026)
            model=MAML(channels=32)
            if setting=='best_checkpoint':model.load_state_dict(checkpoint['model'])
            for episode in episodes:
                support=torch.stack([load_image(r) for c in episode['classes'] for r in c['support3'][:shot]])
                labels=torch.arange(5).repeat_interleave(shot)
                params=dict(model.named_parameters())
                buffers={k:v.clone() for k,v in model.named_buffers()}
                losses=[]
                for step in range(6):
                    loss=F.cross_entropy(functional_call(model,(params,buffers),(support,)),labels)
                    assert torch.isfinite(loss)
                    losses.append(float(loss.detach()))
                    if step<5:
                        grads=torch.autograd.grad(loss,tuple(params.values()),create_graph=False)
                        params={k:p-0.4*g for (k,p),g in zip(params.items(),grads)}
                records.append(dict(shot=shot,setting=setting,episode_id=episode['episode_id'],support_ce=losses))
    summary=[]
    for shot in [1,3]:
        for setting in ['initialization','best_checkpoint']:
            subset=[r for r in records if r['shot']==shot and r['setting']==setting]
            summary.append(dict(shot=shot,setting=setting,
                mean_support_ce=[sum(r['support_ce'][i] for r in subset)/20 for i in range(6)],
                episodes_with_any_ce_increase=sum(any(b>a for a,b in zip(r['support_ce'],r['support_ce'][1:])) for r in subset)))
    report=dict(boundary='CPU FP32, fixed first 20 internal meta-val support sets; descriptive replay, not training trace or model selection',
                inner_lr=0.4,inner_steps=5,records=records,summary=summary)
    atomic_json(RESULTS/'metrics/MAML_INNER_DIAGNOSTICS.json',report)
    print(summary)

if __name__=='__main__':main()
