"""Stage 6.2 figures, explicitly separated into pre-blind and post-blind evidence."""
import argparse,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT,RESULTS,save,sha
from .electricity import OUT,historical,require_sealed

FIG=RESULTS/'figures/electricity'
COLORS=['#7A7A7A','#4C9F70','#2171B5','#EF8A23','#9C5AA1']

def finish(fig,name):
    fig.savefig(FIG/f'{name}.png',dpi=220);plt.close(fig)

def series(name,protocol):
    f=pd.read_csv(OUT/f'historical/{name}/{protocol}.csv',parse_dates=['ds']);return f

def history_plots():
    frame,split,_=historical();selection=json.loads((OUT/'selection.json').read_text(encoding='utf8'))
    names=[r['class'] for r in selection['results']];rep=selection['representative'];cut=split['development_n']
    fig,ax=plt.subplots(figsize=(12,4),layout='constrained')
    daily=frame.set_index('ds').y.resample('D').mean();ax.plot(daily.index,daily,color='#2171B5',lw=.7,label='daily mean (history)')
    gaps=json.loads((RESULTS/'audit/time_gaps.json').read_text())
    for gap in gaps:
        if gap['dataset']=='electricity':ax.axvline(pd.Timestamp(gap['timestamp']),c='#C44E52',alpha=.35,lw=.7)
    ax.axvspan(frame.ds.iloc[cut],frame.ds.iloc[-1],color='#EF8A23',alpha=.12,label='historical selection backtest')
    ax.axvspan(pd.Timestamp('2010-05-01'),pd.Timestamp('2010-11-01'),color='#4C9F70',alpha=.12,label='future (no truth read)')
    ax.set(title='Historical coverage: 13 gaps including excluded leading hour',ylabel='CSV units (unspecified)');ax.legend(fontsize=8);finish(fig,'historical_overview')
    fig,axes=plt.subplots(2,1,figsize=(12,7),layout='constrained')
    for name,color in zip(names,COLORS):
        a=series(name,'rolling').iloc[:168];axes[0].plot(a.ds,a.prediction,label=name,c=color,lw=.9)
        b=series(name,'fixed').set_index('ds').prediction.resample('D').mean();axes[1].plot(b.index,b,c=color,label=name,lw=.8)
    a=series(rep,'rolling').iloc[:168];axes[0].plot(a.ds,a.truth,c='black',lw=1.2,label='observed truth')
    b=series(rep,'fixed').set_index('ds').truth.resample('D').mean();axes[1].plot(b.index,b,c='black',lw=1,label='truth daily mean')
    axes[0].set_title('Historical rolling: first week, 24-hour origins');axes[1].set_title('Historical fixed origin: daily means, predictions only feedback')
    for ax in axes:ax.legend(ncol=3,fontsize=8);ax.set_ylabel('CSV units');ax.tick_params(axis='x',rotation=15)
    finish(fig,'historical_predictions')
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for name,color in zip(names,COLORS):
        for protocol,ax in zip(['rolling','fixed'],axes):
            f=series(name,protocol);f=f[f.observed];f['absolute_error']=abs(f.prediction-f.truth)
            if protocol=='rolling':g=f.groupby('lead').absolute_error.mean();ax.plot(g.index,g,c=color,label=name)
            else:
                f['week']=(f.lead-1)//168;g=f.groupby('week').absolute_error.mean();ax.plot(g.index,g,c=color,label=name,lw=.8)
    axes[0].set(title='Historical rolling MAE by lead',xlabel='lead hour',ylabel='MAE');axes[1].set(title='Historical fixed MAE by elapsed week',xlabel='week after origin',ylabel='MAE')
    for ax in axes:ax.legend(fontsize=8)
    finish(fig,'historical_error_horizon')
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,protocol in zip(axes,['rolling','fixed']):
        f=series(rep,protocol);f=f[f.observed].copy();f['hour']=f.ds.dt.hour;f['weekday']=f.ds.dt.dayofweek;f['ae']=abs(f.prediction-f.truth)
        heat=f.pivot_table(index='hour',columns='weekday',values='ae',aggfunc='mean').reindex(index=range(24),columns=range(7))
        im=ax.imshow(heat,aspect='auto',origin='lower',cmap='YlOrRd');fig.colorbar(im,ax=ax,label='MAE (CSV units)');ax.set(title=f'Historical {protocol}: {rep}',xlabel='weekday (Mon=0)',ylabel='hour')
    finish(fig,'historical_hour_weekday_errors')
    from statsmodels.tsa.stattools import acf
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for row,protocol in enumerate(['rolling','fixed']):
        f=series(rep,protocol);residual=(f.prediction-f.truth).to_numpy();valid=f.observed.to_numpy(bool)
        axes[row,0].hist(residual[valid],bins=55,color='#2171B5',alpha=.8);axes[row,0].set(title=f'Historical {protocol} residuals: {rep}',xlabel='prediction - truth',ylabel='count')
        # Keep the hourly grid intact; imputed truth points become missing rather than closing time gaps.
        residual[~valid]=np.nan;correlation=acf(residual,nlags=168,fft=False,missing='conservative')
        axes[row,1].plot(range(169),correlation,color='#2171B5');axes[row,1].axhline(0,c='gray',lw=.6);axes[row,1].set(title='Descriptive residual ACF (missing retained)',xlabel='lag hours',ylabel='ACF')
    finish(fig,'historical_residual_acf')
    prefix=frame.iloc[:cut].set_index('ds').y;fig,axes=plt.subplots(2,1,figsize=(12,6),layout='constrained')
    tail=prefix.iloc[-24*42:];axes[0].plot(tail.index,tail,c='#2171B5',lw=.6,label='hourly');trend=prefix.rolling(168,min_periods=168).mean().loc[tail.index];axes[0].plot(trend.index,trend,c='#EF8A23',label='causal trailing 168-hour mean');axes[0].set_title('Development prefix only: descriptive trend');axes[0].legend()
    profile=prefix.groupby([prefix.index.dayofweek,prefix.index.hour]).mean();axes[1].plot(range(168),profile.values,c='#4C9F70');axes[1].set(title='Development-only mean weekly profile (not causal attribution)',xlabel='hour within week (Mon 00:00 = 0)',ylabel='CSV units')
    finish(fig,'historical_period_trend')
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,name in zip(axes,selection['config']['models']):
        h=selection['training'][name]['history'];ax.plot([r['step'] for r in h],[r['rolling_mae'] for r in h],label='internal rolling MAE');ax.plot([r['step'] for r in h],[r['fixed_mae'] for r in h],label='internal fixed MAE');ax.set(title=name,xlabel='optimizer step',ylabel='MAE (original units)');ax.legend(fontsize=8)
    finish(fig,'historical_validation_curves')
    files=[{'path':p.relative_to(ROOT).as_posix(),'sha256':sha(p)} for p in sorted(FIG.glob('historical_*.png'))]
    save(OUT/'historical_figures_seal.json',{'scope':'historical_only_created_before_blind','files':files,'answer_read':False})
    print('Sealed',len(files),'historical figures',flush=True)

def post_blind():
    manifest=require_sealed();result=json.loads((OUT/'blind_results.json').read_text(encoding='utf8'))
    truth_path=OUT/'blind_truth_snapshot.csv';assert sha(truth_path)==result['truth_snapshot_sha256'];truth=pd.read_csv(truth_path,parse_dates=['ds']);rep=manifest['representative']
    fig,axes=plt.subplots(2,1,figsize=(12,7),layout='constrained')
    for row,color in zip(manifest['entries'],COLORS):
        f=pd.read_csv(ROOT/row['prediction'],parse_dates=['ds']);daily=f.set_index('ds').prediction.resample('D').mean();axes[0].plot(daily.index,daily,label=row['class'],color=color,lw=.8)
        if row['class']==rep:representative=f
    daily=truth.set_index('ds').truth.resample('D').mean();axes[0].plot(daily.index,daily,c='black',label='blind truth',lw=1.2);axes[0].set_title('POST-BLIND: future daily means (all forecasts frozen before read)');axes[0].legend(ncol=3,fontsize=8)
    axes[1].plot(truth.ds.iloc[:168],truth.truth.iloc[:168],c='black',label='blind truth');axes[1].plot(representative.ds.iloc[:168],representative.prediction.iloc[:168],c='#2171B5',label=rep);axes[1].set_title('POST-BLIND: representative first week');axes[1].legend();finish(fig,'blind_predictions')
    residual=representative.prediction.to_numpy()-truth.truth.to_numpy();f=truth.copy();f['ae']=abs(residual);f['hour']=f.ds.dt.hour;f['weekday']=f.ds.dt.dayofweek
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained');heat=f.pivot_table(index='hour',columns='weekday',values='ae',aggfunc='mean');im=axes[0].imshow(heat,aspect='auto',origin='lower',cmap='YlOrRd');fig.colorbar(im,ax=axes[0],label='MAE');axes[0].set(title='POST-BLIND hour/weekday error',xlabel='weekday (Mon=0)',ylabel='hour')
    monthly=f.groupby(f.ds.dt.to_period('M')).ae.mean();axes[1].bar(monthly.index.astype(str),monthly.values,color='#2171B5');axes[1].set(title=f'POST-BLIND monthly MAE: {rep}',ylabel='MAE');axes[1].tick_params(axis='x',rotation=30);finish(fig,'blind_errors')

def report():
    s=json.loads((OUT/'selection.json').read_text(encoding='utf8'));m=require_sealed();b=json.loads((OUT/'blind_results.json').read_text(encoding='utf8'));lines=['# 子任务6.2：小时用电量回测与独立盲测','',
        '先历史回测选模，再完整历史重训、封存全部预测与检查点，最后单次读取独立答案。未来真值未参与任何配置、训练或选择。','',
        '## 数据与协议','',
        'TimesNet原生FFT周期选择依赖批内频谱均值，因此滚动推理严格逐起点执行，避免跨时间起点的信息传播。一次早期合批滚动结果已标记invalid并隔离，不纳入选择、表格或结论；正式结果全部按修正口径重算。训练仍使用训练前缀内随机窗口大批量。','',
        '原始52571条，起始缺口2004-05-01 00:00排除；从01:00开始正则化后52583小时，内部12个缺口仅前向填充，保留observed标记。开发42065小时、历史选模回测10518小时，内部训练41897、验证168。训练/计分排除填补标签。时间无时区，原CSV未注明物理单位。','',
        '回看168小时、输出24小时；滚动每24小时一个起点，仅完整窗口，最后不足24小时不纳入滚动；固定起点逐24小时递推，最后裁剪，覆盖整个尾段。两协议分别计分，不混排。MASE使用相应训练前缀168小时季节差绝对值均值，仅使用两端均为原始观测的配对。','',
        'Informer与TimesNet调用NeuralForecast真实类及已知日历sin/cos特征，DLinear为真实类单变量版本。TimeNet按课程命名对应本实现TimesNet，不声明两者严格同义。自定义PyTorch训练器、FP32/TF32 high；缺口mask虽传入原生窗口字典，但这三个原生forward不消费insample_mask，因此不声称模型显式利用缺口指示器。','',
        '## 实际配置与资源','',
        '| 模型 | micro batch | 选择步数/最佳步 | 选择训练秒 | allocated/reserved MiB | 全历史重训秒 | 全历史 allocated/reserved MiB |','|---|---:|---:|---:|---:|---:|---:|']
    for name,r in s['training'].items():
        final=json.loads((RUN_PATH(name)/'result.json').read_text())
        lines.append(f"| {name} | {r['micro_batch']} | {r['steps']}/{r['best_step']} | {r['seconds']:.3f} | {r['peak_allocated_mib']:.2f}/{r['peak_reserved_mib']:.2f} | {final['seconds']:.3f} | {final['peak_allocated_mib']:.2f}/{final['peak_reserved_mib']:.2f} |")
    lines+=['','耗时包含训练、验证与恢复检查点I/O及GPU采样；不包含模型初始化与张量准备。不同阶段单列。批量按前反向实测吞吐选择，不保证GPU瞬时100%。','']
    for protocol in ['rolling','fixed']:
        lines+=['## 历史 '+protocol,'','| 模型 | MAE | RMSE | sMAPE % | MASE | 有效/总配对 |','|---|---:|---:|---:|---:|---:|']
        for r in s['results']:
            v=r[protocol];lines.append(f"| {r['class']} | {v['mae']:.4f} | {v['rmse']:.4f} | {v['smape_percent']:.3f} | {v['mase']:.4f} | {v['scored_rows']}/{v['rows']} |")
    lines+=['','## 冻结与盲测','',f"代表方案：**{s['representative']}**；预先约定规则为历史两种协议MAE等权平均最低。历史留出段属于选模回测，不冒称无偏独立测试。",'',
        f"未来CSV共{len(m['entries'])}份，各4416行；封存manifest SHA-256：`{sha(OUT/'future_manifest.json')}`。",'',
        '| 模型 | 代表 | MAE | RMSE | sMAPE % | MASE |','|---|---|---:|---:|---:|---:|']
    for r in b['results']:lines.append(f"| {r['class']} | {r['representative']} | {r['mae']:.4f} | {r['rmse']:.4f} | {r['smape_percent']:.3f} | {r['mase']:.4f} |")
    history=next(r for r in s['results'] if r['class']==s['representative'])
    blind=next(r for r in b['results'] if r['representative'])
    lines+=['','## 误差分析与局限','',f"冻结代表模型历史固定起点MAE为{history['fixed']['mae']:.4f}，未来盲测MAE为{blind['mae']:.4f}。两者起点、季节覆盖和跨度不同（10518与4416小时），且MASE训练侧分母随可用历史变化，不能将差异直接解释为模型进步或退化。",'',
        '日/周重复与短期滚动能够利用近期真实负荷，而固定起点仅反馈预测；长周期偏移可能反映误差传播与季节变化。已有日历特征能表示周期位置，不能提供实际温度、天气、节假日或外部经济冲击。本数据没有这些实测协变量，因此温度驱动变化只能作为待验证假设，不能作因果结论。','',
        '单随机种子、固定1000步预算、单周内部验证限制结论稳定性；历史回测选模存在选择偏差。不得在看到盲测结果后改变窗口、参数、检查点或代表方案。未做额外事后调参。极值检查只标记、不裁剪；未来预测不具备概率覆盖保证。','',
        '## 图表索引','',
        'historical_前缀的7张图在盲测前生成并哈希封存；blind_前缀的2张图只使用一次读取后保存的真值快照，明确标注POST-BLIND。历史图涵盖缺口/边界、双协议预测、步长误差、小时×星期热图、残差/ACF、训练前缀周期趋势与内部验证曲线。']
    path=ROOT/'report/task06_forecasting/ELECTRICITY_STAGE03_RESULTS.md';path.write_text('\n'.join(lines)+'\n',encoding='utf8');print(path)

def RUN_PATH(name):return ROOT/f'runs/task06_forecasting/electricity/final_refit/{name}'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--post-blind',action='store_true');args=parser.parse_args();FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
    if args.post_blind:post_blind();report()
    else:history_plots()

if __name__=='__main__':main()
