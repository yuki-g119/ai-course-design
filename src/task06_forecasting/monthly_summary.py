"""Structured summaries and figures, separated by forecasting protocol."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT,RESULTS,save
from .monthly import settings,development

def baseline_review():
    cfg=settings();rows=[];statistical=[]
    from .evaluate import seasonal_naive
    for dataset in cfg['datasets']:
        frame,split,_=development(dataset);end=len(frame)-12;history=frame.y.to_numpy()[:end];truth=frame.y.to_numpy()[end:]
        for name,pred in [('Naive',np.repeat(history[-1],12)),('SeasonalNaive',seasonal_naive(history,12))]:
            statistical.append({'dataset':dataset,'class':name,'validation_mae':float(np.mean(np.abs(truth-pred))),'test_used':False})
        for name in cfg['models']:
            path=ROOT/f'runs/task06_forecasting/monthly/baseline/{dataset}/{name}/result.json'
            if not path.exists():continue
            r=json.loads(path.read_text());assert np.isfinite(r['validation_mae']) and r['completed_steps']==cfg['max_steps']
            rows.append({k:r[k] for k in ['dataset','class','course_name','validation_mae','best_step','seconds','peak_allocated_mib','peak_reserved_mib']})
    save(RESULTS/'monthly/baseline_review.json',{'completed':len(rows),'expected':18,'records':rows,'statistical_validation':statistical,
            'all_finite':all(np.isfinite(r['validation_mae']) for r in rows),'test_evaluated':False,
            'best_at_budget_count':sum(r['best_step']==cfg['max_steps'] for r in rows)})
    return rows

def main():
    cfg=settings();baseline_review();report=ROOT/'report/task06_forecasting';directory=RESULTS/'monthly'
    summary=json.loads((directory/'evaluation_summary.json').read_text())
    lines=['# 子任务6.1：固定基线与小预算调参结果','',
        '所有选择仅用内部验证。基线18组全部完成后才启动调参；全部超参数和重训权重冻结后，统一评价最终测试。',
        '采用实际NeuralForecast类的forward接口及自定义PyTorch训练器，并非NeuralForecast.fit默认配方。',
        '每数据集开发末12个月为内部验证，300步预算、每25步记录；单验证起点及单种子2026限制了结论稳定性。','']
    lines+=['| 数据 | 开发/测试 | 内部训练/验证 | 基线回看 | h | 基线训练窗口 | 最大步数 |','|---|---|---|---:|---:|---:|---:|']
    for dataset in cfg['datasets']:
        s=json.loads((RESULTS/f'splits/{dataset}.json').read_text())
        lines.append(f"| {dataset} | {s['development_n']}/{s['test_n']} | {s['internal_train_n']}/{s['internal_validation_n']} | 24 | 12 | {s['available_training_windows']} | 300 |")
    lines+=['','课程到实际类映射：NEATS→NBEATS，NHiTS→NHITS，Dlinear→DLinear，AutoFormer→Autoformer；LSTM、Informer保持原名。','']
    for protocol,title in [('rolling','滚动起点：h=12，逐月起点，仅完整12步窗口'),('fixed','固定起点：12步分块递推覆盖全部尾段')]:
        lines+=['## '+title,'',
            '滚动指标按origin-target配对汇总，重叠时间戳会重复计数；不能与固定起点的逐时间戳指标混排。' if protocol=='rolling' else '后续输入只回填预测值，不使用测试期真实值；不是直接29/65/250输出头。','']
        for dataset in cfg['datasets']:
            lines+=['### '+dataset,'','| 类名 | 版本 | MAE | RMSE | sMAPE % | MASE | 起点数 | 配对数 | 推理秒 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
            for r in summary:
                if r['dataset']!=dataset:continue
                v=r[protocol];mase=f"{v['mase']:.4f}" if v['mase'] is not None else 'NA'
                lines.append(f"| {r['class']} | {r['variant']} | {v['mae']:.4f} | {v['rmse']:.4f} | {v['smape_percent']:.3f} | {mase} | {v['origins']} | {v['pairs']} | {v['seconds']:.3f} |")
    lines+=['','## 搜索预算与状态','',
        '每study最多5个trial，trial 0显式复用已有基线，不重复声称新训练。其余最多4次新训练；学习率对数范围[1e-4,3e-3]、窗口12/24、非DLinear隐藏维32/64。study上限180秒、trial上限60秒，每25步检查，可能存在至下一个检查点的短暂超限。',
        '剪枝使用MedianPruner（前2个trial不剪，100步warmup）。超时映射为PRUNED，并另记wallclock_timeout；不虚构Optuna原生TIMEOUT状态。','',
        'trial 0纳入了已测基线，因此最佳验证分数不劣于基线部分来自候选集合设计，不能当作泛化提升的证据。最终测试上的调优收益可以为负；不因测试变差重新选择参数。每study最多5点不足以稳定估计参数重要性。','',
        '| 数据 | 实际类 | 基线验证MAE | 最佳验证MAE | 最佳trial | trial状态 |','|---|---|---:|---:|---:|---|']
    for dataset in cfg['datasets']:
        for name in cfg['models']:
            b=json.loads((ROOT/f'runs/task06_forecasting/monthly/baseline/{dataset}/{name}/result.json').read_text())
            r=json.loads((RESULTS/f'tuning/monthly/{dataset}/{name}/result.json').read_text())
            states=', '.join(f"{t['number']}:{t['state']}" for t in r['trials'])
            lines.append(f"| {dataset} | {name} | {b['validation_mae']:.4f} | {r['validation_mae']:.4f} | {r['best_trial']} | {states} |")
    lines+=['','### 冻结的最佳超参数','',
            '| 数据 | 实际类 | 回看 | 学习率 | 隐藏维 | 选定步数 |','|---|---|---:|---:|---:|---:|']
    for dataset in cfg['datasets']:
        for name in cfg['models']:
            r=json.loads((RESULTS/f'tuning/monthly/{dataset}/{name}/result.json').read_text())
            selected=json.loads((ROOT/r['selected_run']).read_text());p=r['best_params']
            lines.append(f"| {dataset} | {name} | {p['input_size']} | {p['learning_rate']:.8f} | {p['hidden_size'] if name!='DLinear' else '不适用'} | {selected['best_step']} |")
    lines+=['','## 计时与复现边界','',
        '选择训练、全部开发数据重训、最终推理分别记录。训练分钟不可直接当成纯模型算力排名；训练器保存恢复状态的I/O包含在记录耗时内。',
        'MASE分母为相应完整开发前缀的12月季节性绝对差均值，两种协议使用相同分母。所有指标反归一化后计算，sMAPE分母下限1e-8。',
        '所有失败、剪枝与中断记录保留。未运行多种子或更大搜索；300步内最优不等于充分收敛。最终测试结果不用于重选参数或检查点。']
    lines += ['', '## 实测训练资源（分阶段计时）', '',
              '以下为基线选择训练及冻结后全开发集重训；单位分别为秒、MiB。allocated/reserved 是各次运行记录的峰值，不代表设备总显存。重训步数按内部验证最佳轮次冻结。', '',
              '| 数据 | 类名 | 版本 | 选择最佳步 | 选择训练秒 | 选择 allocated/reserved MiB | 重训步数 | 重训秒 | 重训 allocated/reserved MiB |',
              '|---|---|---|---:|---:|---:|---:|---:|---:|']
    manifest=json.loads((directory/'frozen_manifest.json').read_text())
    for entry in manifest['entries']:
        selected=json.loads((ROOT/entry['selected_from']).read_text())
        lines.append(f"| {entry['dataset']} | {entry['class']} | {entry['variant']} | {selected['best_step']} | {selected['seconds']:.3f} | {selected['peak_allocated_mib']:.2f}/{selected['peak_reserved_mib']:.2f} | {entry['refit_steps']} | {entry['refit_seconds']:.3f} | {entry['refit_peak_allocated_mib']:.2f}/{entry['refit_peak_reserved_mib']:.2f} |")
    lines += ['', '## 结果分析与解释边界', '',
              '以下最小值仅用于描述完整冻结矩阵的测试结果，不据此重新选模、改参数或重新训练。', '']
    for protocol in ['rolling','fixed']:
        improved=equal=worse=0
        for dataset in cfg['datasets']:
            subset=[r for r in summary if r['dataset']==dataset]
            winner=min(subset,key=lambda r:r[protocol]['mae'])
            lines.append(f"- {protocol} / {dataset}：矩阵最低 MAE 为 {winner['class']} ({winner['variant']})，{winner[protocol]['mae']:.4f}。")
            for name in cfg['models']:
                a=next(r for r in subset if r['class']==name and r['variant']=='baseline')[protocol]['mae']
                b=next(r for r in subset if r['class']==name and r['variant']=='tuned')[protocol]['mae']
                if np.isclose(a,b,rtol=0,atol=1e-10):equal+=1
                elif b<a:improved+=1
                else:worse+=1
        lines.append(f"\n{protocol} 协议下，调参后测试 MAE 改善 {improved}/18、相同 {equal}/18、变差 {worse}/18。\n")
    lines += ['内部验证改进不保证测试改进。例如 AirPassengers 的 Autoformer 滚动 MAE 由 27.2006 变为 39.6788；保留该负结果，不能根据测试分数回退或重调。单一末年验证窗口及小预算搜索可能对特定时期适配过度。', '',
              '工业指数的 Naive 滚动 RMSE 为 3.3388，优于基线 NHITS 的 3.5547；较低 MAE 并不等于所有指标占优，朴素基线具有实际比较价值。', '',
              '工业指数基线 NBEATS 的滚动 MAE 为 2.1288，固定起点 MAE 为 23.7658，固定起点图显示长期趋势漂移。该现象与无真实值反馈的递推风险一致，但两种协议的预测跨度与配对权重不同，不能把全部差值都归因为误差累积。', '',
              '4/18 个固定基线的最佳检查点位于 300 步预算末端；当前结果是固定预算基准，不能声称所有模型已充分收敛。未做多随机种子显著性检验。']
    (report/'MONTHLY_STAGE02_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    figures=RESULTS/'figures/monthly';figures.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    for dataset in cfg['datasets']:
        fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
        for ax,name in zip(axes.flat,cfg['models']):
            for variant,color in [('baseline','#2878B5'),('tuned','#E88636')]:
                p=pd.read_csv(directory/f'evaluation/{dataset}/{name}_{variant}/fixed.csv')
                ax.plot(pd.to_datetime(p.ds),p.prediction,label=variant,color=color)
            ax.plot(pd.to_datetime(p.ds),p.truth,label='truth',color='black',lw=1);ax.set_title(name);ax.tick_params(axis='x',rotation=30);ax.legend(fontsize=8)
        fig.suptitle(dataset+': fixed origin, no test-truth feedback');fig.savefig(figures/f'{dataset}_fixed.png',dpi=220);plt.close(fig)
        fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
        for ax,name in zip(axes.flat,cfg['models']):
            b=json.loads((ROOT/f'runs/task06_forecasting/monthly/baseline/{dataset}/{name}/result.json').read_text());h=b['history']
            ax.plot([r['step'] for r in h],[r['validation_mae'] for r in h],c='#E88636',label='validation MAE (original scale)');ax.set_title(name);ax.set_xlabel('optimizer step');ax.legend(fontsize=7)
            twin=ax.twinx();twin.plot([r['step'] for r in h],[r['train_window_batch_mae_scaled'] for r in h],c='#2878B5',alpha=.5);twin.set_ylabel('sampled train-batch MAE (scaled)',fontsize=7)
        fig.suptitle(dataset+': separate train/validation scales');fig.savefig(figures/f'{dataset}_learning.png',dpi=220);plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
        for name in cfg['models']:
            r=json.loads((RESULTS/f'tuning/monthly/{dataset}/{name}/result.json').read_text());trials=r['trials'];best=float('inf');xs=[];ys=[]
            for t in trials:
                if t['state']=='COMPLETE':best=min(best,t['value'])
                xs.append(t['number']);ys.append(best)
            ax.plot(xs,ys,marker='o',label=name)
        ax.set(xlabel='trial (0 reuses measured baseline)',ylabel='best completed internal-validation MAE',title=dataset);ax.legend();fig.savefig(figures/f'{dataset}_optuna.png',dpi=220);plt.close(fig)
    print('Monthly summary and 9 evidence figures generated.')
if __name__=='__main__':main()
