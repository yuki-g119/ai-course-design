"""汇总六组已完成训练的真实记录；不加载任何图像或 meta-test 清单。"""
import json
import math
from pathlib import Path
import numpy as np
import torch
from .common import RESULTS, ROOT, read, sha

ORDER=[(a,s) for a in ['protonet','siamese','maml'] for s in [1,3]]

def committed_rows(state, directory):
    result=[]
    segments=state['segments']
    for i,segment in enumerate(segments):
        stop=segments[i+1]['resume_from_step'] if i+1<len(segments) else state['updates_completed']
        path=directory/f"train_{segment['attempt']}.jsonl"
        for line in path.read_text(encoding='utf-8').splitlines():
            row=json.loads(line)
            if segment['resume_from_step']<row['step']<=stop:result.append(row)
    assert [r['step'] for r in result]==list(range(1,3001))
    assert all(math.isfinite(r['loss']) and math.isfinite(r['preclip_grad_norm']) for r in result)
    return result

def main():
    records=[]
    for algorithm,shot in ORDER:
        folder=RESULTS/'metrics'/f'{algorithm}_{shot}shot_seed2026'
        state=read(folder/'summary.json')
        assert state['status']=='completed' and state['updates_completed']==3000
        assert state['train_episodes_seen']==12000 and not state['test_accessed']
        assert len(state['val_history'])==12
        assert state['best_accuracy']==max(v['query_accuracy'] for v in state['val_history'])
        checkpoint=torch.load(ROOT/state['model_checkpoint'],map_location='cpu',weights_only=False)
        assert checkpoint['step']==state['best_step'] and checkpoint['config_digest']==state['config_digest']
        assert checkpoint['meta_val']['query_accuracy']==state['best_accuracy']
        assert all(torch.isfinite(t).all() for t in checkpoint['model'].values())
        trace=committed_rows(state,folder)
        row={k:state[k] for k in ['run','best_accuracy','best_step','wall_seconds','training_seconds',
            'validation_seconds','peak_allocated_mib','peak_reserved_mib','gradient_clipped_updates',
            'max_preclip_grad_norm','train_episodes_seen','train_query_images_seen',
            'train_support_images_seen','training_pairs_seen','pair_batch_size','config_digest']}
        row.update(algorithm=algorithm,shot=shot,
            first50_loss_mean=float(np.mean([r['loss'] for r in trace[:50]])),
            last50_loss_mean=float(np.mean([r['loss'] for r in trace[-50:]])),
            first50_max_grad_norm=max(r['preclip_grad_norm'] for r in trace[:50]),
            first50_clipped=sum(r['gradient_clipped'] for r in trace[:50]),
            nonfinite_loss_or_grad_rows=0,
            best_checkpoint_sha256=sha(ROOT/state['model_checkpoint']))
        records.append(row)
    gains={a:100*(next(r['best_accuracy'] for r in records if r['algorithm']==a and r['shot']==3)-
                   next(r['best_accuracy'] for r in records if r['algorithm']==a and r['shot']==1)) for a in ['protonet','siamese','maml']}
    report=dict(status='completed',seed=2026,records=records,
                three_vs_one_shot_gain_percentage_points=gains,
                meta_test_model_evaluation_performed=False,meta_test_images_read=False,
                preflight_boundary_disclosure='阶段③启动前复用了阶段②的 test_split_isolation，读取过 meta-test 类别清单；未读测试图像、未生成测试 episode、未评估或用于训练调参。之后阶段③仅运行 test_task07_training.py。',
                limitation='单随机种子、固定 200 个内部验证 episode 上选模；不是最终测试指标。',
                state=read(RESULTS/'metrics/stage03_status.json'))
    from .train import atomic_json
    atomic_json(RESULTS/'metrics/STAGE03_RESULTS.json',report)
    # 静态科研图，只读取本阶段内部日志，颜色在各图保持一致。
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures=RESULTS/'figures/stage03'
    figures.mkdir(parents=True,exist_ok=True)
    colors={'protonet':'#276FBF','siamese':'#D97706','maml':'#23815A'}
    for kind in ['validation','loss']:
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        for shot,ax in zip([1,3],axes):
            for algorithm in colors:
                folder=RESULTS/'metrics'/f'{algorithm}_{shot}shot_seed2026'
                state=read(folder/'summary.json')
                if kind=='validation':
                    ax.plot([v['step'] for v in state['val_history']],
                            [100*v['query_accuracy'] for v in state['val_history']],
                            label=algorithm,color=colors[algorithm],marker='o',markersize=3)
                    ax.set_ylabel('Internal meta-val query accuracy (%)')
                else:
                    values=np.asarray([r['loss'] for r in committed_rows(state,folder)])
                    # 50 步均值；Siamese 的 BCE 与另两算法 CE 目标不同，不以高低排名。
                    ax.plot(np.arange(50,3001,50),values.reshape(-1,50).mean(1),
                            label=algorithm,color=colors[algorithm])
                    ax.set_ylabel('Training objective (50-step mean; BCE/CE differ)')
            ax.set_title(f'5-way {shot}-shot');ax.set_xlabel('Outer update')
            ax.grid(alpha=.2);ax.legend(frameon=False)
        fig.savefig(figures/f'{kind}.png',dpi=180)
        plt.close(fig)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
