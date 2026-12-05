"""只读取正式训练日志，汇总验证结果；从不载入测试集。"""
import json
from .common import ROOT,settings,save

def main():
    _,paths=settings();root=paths['results_root']/'stage03';rows=[]
    lines=['# 任务四阶段③：监督核心实验实测结果','',
           '仅内部验证集；143张测试图未评测。指标来自原图尺寸累计混淆矩阵。','',
           '| 组别 | 轮数 | 最佳轮 | mIoU | Pixel Acc | Mean Pixel Acc | Macro Dice | 墙钟/秒 | allocated/reserved MiB |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in ['U1','D1','U2','D2']:
        file=root/f'{name}.json'
        if not file.exists():
            lines.append(f'| {name} | 未完成 | — | — | — | — | — | — | — |');continue
        r=json.loads(file.read_text(encoding='utf8'));v=r['best_validation']
        if r['test_evaluated']:raise ValueError('阶段边界异常：记录包含测试评测')
        rows.append(r)
        lines.append(f"| {name} | {r['actual_epochs']} | {r['best_epoch']} | {v['miou']:.6f} | {v['pixel_accuracy']:.6f} | {v['mean_pixel_accuracy']:.6f} | {v['macro_dice']:.6f} | {r['seconds']:.2f} | {r['peak_allocated_mib']:.2f} / {r['peak_reserved_mib']:.2f} |")
    lines+=['','## 最佳检查点','']
    for r in rows:lines.append(f"- {r['experiment']}: `{r['best_checkpoint']}`")
    lines+=['','## 逐类验证IoU','',
            '| 组别 | sky | tree | road | grass | water | building | mountain | foreground object |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        values=['—' if x is None else f'{x:.6f}' for x in r['best_validation']['per_class_iou']]
        lines.append('| '+r['experiment']+' | '+' | '.join(values)+' |')
    if len(rows)==4:
        metrics={r['experiment']:r['best_validation']['miou'] for r in rows}
        lines+=['','## 配对对照（验证mIoU差值，百分点）','',
                f"- U2 − U1（U-Net加Dice）: {(metrics['U2']-metrics['U1'])*100:+.3f}。",
                f"- D2 − D1（DeepLabv3+加Dice）: {(metrics['D2']-metrics['D1'])*100:+.3f}。",
                f"- D1 − U1（CE下架构差异）: {(metrics['D1']-metrics['U1'])*100:+.3f}。",
                f"- D2 − U2（CE+Dice下架构差异）: {(metrics['D2']-metrics['U2'])*100:+.3f}。",
                '','这些是同一验证集单种子最佳轮次对照，不是统计显著性检验。']
    lines+=['','计时含训练、验证与检查点I/O，排除缓存数据和初始化加载。显存为PyTorch进程峰值MiB。',
            '配置及指标定义见STAGE03.md；SAM与完整分割预训练参考模型不在本轮矩阵内。','']
    destination=ROOT/'report/task04_segmentation/STAGE03_RESULTS.md';destination.write_text('\n'.join(lines),encoding='utf8')
    save(root/'summary.json',{'completed':len(rows),'test_evaluated':False,'experiments':rows})
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        for r in rows:
            h=r['history'];x=[a['epoch'] for a in h];name=r['experiment']
            axes[0].plot(x,[a['train_loss'] for a in h],label=name,linewidth=1.5)
            axes[1].plot(x,[a['validation']['miou'] for a in h],label=name,linewidth=1.5)
        for ax,title,ylabel in zip(axes,['Training objective (different loss scales)','Internal validation (original image size)'],['Loss','mIoU']):
            ax.set(xlabel='Epoch',ylabel=ylabel,title=title);ax.grid(alpha=.2);ax.legend(ncols=2)
        fig.savefig(root/'learning_curves.png',dpi=220);plt.close(fig)
    print(f'Completed experiments: {len(rows)}/4; {destination}')

if __name__=='__main__':main()
