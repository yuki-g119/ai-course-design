"""冻结后的真实结果汇总；不读取原图，不依据测试分数调整任何方案。"""
import numpy as np
from .common import ROOT,RESULTS,read,sha
from .freeze import verify,ADDITIONAL
from .train import atomic_json

def run():
    frozen=verify();final=read(RESULTS/'final/summary.json')
    benchmarks={r['name']:r for r in read(RESULTS/'final/benchmark.json')}
    figures=read(RESULTS/'figures/manifest.json')
    for artifact in figures['artifacts']:
        p=ROOT/artifact['path'];assert p.exists() and p.stat().st_size>0
    additions=[]
    for family,shot,seed in ADDITIONAL:
        state=read(RESULTS/'metrics'/f'{family}_{shot}shot_seed{seed}'/'summary.json')
        assert state['status']=='completed' and state['updates_completed']==3000
        additions.append({k:state[k] for k in ['run','best_accuracy','best_step','wall_seconds',
            'training_seconds','peak_allocated_mib','peak_reserved_mib','train_episodes_seen',
            'max_preclip_grad_norm','gradient_clipped_updates']})
    rows=[]
    for result in final['models']:
        b=benchmarks[result['name']]
        rows.append(dict(name=result['name'],family=result['family'],seed=result['seed'],shot=result['shot'],
            accuracy=result['mean_accuracy'],bootstrap95=result['bootstrap95'],episode_sd=result['episode_sd'],
            train_wall_seconds=result['training_wall_seconds'],peak_allocated_mib=result['peak_allocated_mib'],
            peak_reserved_mib=result['peak_reserved_mib'],support_ms=b['support_mean_ms'],
            query_ms=b['query_mean_ms'],complete_ms=b['complete_mean_ms'],
            complete_p95_ms=b['complete_p95_ms'],checkpoint_sha256=result['checkpoint_sha256']))
    seed_reference=[]
    for shot in [1,3]:
        values=[r['accuracy'] for r in rows if r['family'] in ['protonet','protonet_repeat'] and r['shot']==shot]
        seed_reference.append(dict(shot=shot,seeds=[2026,2027],accuracy_mean=float(np.mean(values)),
                                  across_seed_sd=float(np.std(values,ddof=1)),n_seeds=2,
                                  limitation='两个种子仅作变异参考，不构建可靠的跨种子置信区间'))
    limitations=final['limitations']+[
        '未对二阶 MAML 重复多种子；不得把 episode bootstrap CI 当作训练随机性 CI',
        '统计区间条件于当前固定字母表划分与检查点，不覆盖划分不确定性',
        '随机跨字母表 5-way episode 不等同于官方原始固定同字母表挑战，不直接混比文献成绩',
        '推理基准使用 GPU 驻留输入，不包含读图、预处理和 H2D',
        'PCA 只作描述，二维重叠不证明高维不可分；适应曲线不进行因果归因',
        '阶段③初次预检曾读取 meta-test 类别清单，未读取图像或做测试评价；已有边界披露记录']
    report=dict(stage04=additions,stage05=rows,paired_comparisons=final['paired_comparisons'],
        seed_reference=seed_reference,figures=figures,limitations=limitations,
        all_12_checkpoint_hashes_unchanged=True,bootstrap_resamples=10000,
        frozen_before_test=True,final_model_count=len(rows))
    assert len(rows)==12 and len(benchmarks)==12
    atomic_json(RESULTS/'FINAL_RESULTS.json',report)
    lines=['Task07 阶段④/⑤结果（仅真实记录）','',
           '阶段④：run | meta-val Acc (%) | best step | wall s | allocated/reserved MiB']
    for r in additions:
        lines.append(f"{r['run']} | {r['best_accuracy']*100:.4f} | {r['best_step']} | {r['wall_seconds']:.2f} | {r['peak_allocated_mib']:.2f}/{r['peak_reserved_mib']:.2f}")
    lines+=['','阶段⑤：run | test Acc (%) | bootstrap 95% CI (%) | Episode SD (pp) | train wall s | allocated/reserved MiB | support/query/full ms']
    for r in rows:
        lo,hi=r['bootstrap95']
        lines.append(f"{r['name']} | {r['accuracy']*100:.4f} | [{lo*100:.4f}, {hi*100:.4f}] | {r['episode_sd']*100:.4f} | {r['train_wall_seconds']:.2f} | {r['peak_allocated_mib']:.2f}/{r['peak_reserved_mib']:.2f} | {r['support_ms']:.3f}/{r['query_ms']:.3f}/{r['complete_ms']:.3f}")
    lines+=['','配对差异：A - B | mean (pp) | bootstrap 95% CI (pp)']
    for r in final['paired_comparisons']:
        lo,hi=r['bootstrap95']
        lines.append(f"{r['a']} - {r['b']} | {r['mean_difference']*100:+.4f} | [{lo*100:+.4f}, {hi*100:+.4f}]")
    lines+=['','局限：']+limitations+['',f"已核验图表数量：{figures['count']}"]
    (RESULTS/'FINAL_RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('FINAL_RESULTS_WRITTEN',len(rows),'models',figures['count'],'figures',flush=True)
    return report

if __name__=='__main__':run()
