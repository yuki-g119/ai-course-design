"""只从既有数值/日志绘制 A4 阅读版；不修改原始37张图或运行模型。"""
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from .common import RESULTS,ROOT,read,sha
from .stage03_summary import committed_rows
from .summarize import REPORT,IDS

COLORS={'protonet':'#276FBF','siamese':'#D97706','maml':'#23815A','fomaml':'#8B5CB2',
        'protonet_cosine':'#C9485B','protonet_repeat':'#64748B'}
LABELS={'protonet':'P','siamese':'S','maml':'M','fomaml':'F','protonet_cosine':'C','protonet_repeat':'R'}

def main():
    final=read(RESULTS/'FINAL_RESULTS.json')
    out=REPORT/'figures';out.mkdir(exist_ok=True)
    for p in (RESULTS/'figures').glob('*.png'):shutil.copyfile(p,out/p.name)
    plt.rcParams.update({'font.size':11,'axes.titlesize':12,'axes.labelsize':11,
                         'xtick.labelsize':10,'ytick.labelsize':10,'legend.fontsize':10,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.2))
    fig.subplots_adjust(left=.09,right=.98,top=.89,bottom=.25,wspace=.34)
    for shot,ax in zip([1,3],axes):
        for family,color in COLORS.items():
            name=next(r['name'] for r in final['stage05'] if r['family']==family and r['shot']==shot)
            history=read(RESULTS/'metrics'/name/'summary.json')['val_history']
            ax.plot([v['step'] for v in history],[100*v['query_accuracy'] for v in history],
                    color=color,label=LABELS[family],lw=1.5)
        ax.set(title=f'5-way {shot}-shot',xlabel='Outer update',ylabel='Meta-val accuracy (%)')
        ax.xaxis.set_major_locator(MaxNLocator(4));ax.grid(alpha=.18)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=6,loc='lower center',bbox_to_anchor=(.5,.01),frameon=False,handlelength=1.4,columnspacing=1.2)
    fig.savefig(out/'validation_publication.png',dpi=220);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(7.2,4.5),layout='constrained')
    for (family,color),ax in zip(COLORS.items(),axes.flat):
        for shot,style in [(1,'--'),(3,'-')]:
            name=next(r['name'] for r in final['stage05'] if r['family']==family and r['shot']==shot)
            folder=RESULTS/'metrics'/name
            trace=committed_rows(read(folder/'summary.json'),folder)
            y=np.asarray([r['loss'] for r in trace]).reshape(-1,50).mean(1)
            ax.plot(np.arange(50,3001,50),y,ls=style,color=color,label=f'{shot}-shot')
        ax.set(title=LABELS[family],xlabel='Update',ylabel='BCE' if family=='siamese' else 'CE')
        ax.xaxis.set_major_locator(MaxNLocator(3));ax.grid(alpha=.18);ax.legend(fontsize=8,frameon=False)
    fig.savefig(out/'loss_publication.png',dpi=220);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(7.2,4.8),layout='constrained')
    for (family,color),ax in zip(COLORS.items(),axes.flat):
        names=[next(r['name'] for r in final['stage05'] if r['family']==family and r['shot']==s) for s in [1,3]]
        one,three=[np.asarray(read(RESULTS/'final'/f'{n}.json')['episode_accuracies']) for n in names]
        diff=100*(three-one)
        ax.hist(diff,bins=20,color=color,alpha=.85);ax.axvline(0,color='black',lw=.8,ls='--')
        ax.set(title=f'{LABELS[family]}: {diff.mean():+.2f} pp',xlabel='Gain (pp)',ylabel='Count')
        ax.xaxis.set_major_locator(MaxNLocator(3));ax.yaxis.set_major_locator(MaxNLocator(3))
    fig.savefig(out/'gains_publication.png',dpi=220);plt.close(fig)
    data=read(RESULTS/'final/adaptation_diagnostics.json')
    for field,filename in [('accuracies','accuracy'),('losses','loss')]:
        fig,axes=plt.subplots(1,2,figsize=(7.2,3.2),layout='constrained')
        for shot,ax in zip([1,3],axes):
            for family in ['maml','fomaml']:
                a=np.asarray([r[field] for r in data if r['family']==family and r['shot']==shot])
                if field=='accuracies':a*=100
                mean=a.mean(0);sd=a.std(0,ddof=1)
                ax.plot(range(6),mean,color=COLORS[family],marker='o',markersize=3,label=LABELS[family])
                ax.fill_between(range(6),mean-sd,mean+sd,color=COLORS[family],alpha=.13)
            ax.set(title=f'{shot}-shot / first 20 episodes',xlabel='Adaptation step',ylabel='Query accuracy (%)' if field=='accuracies' else 'Query CE')
            if field=='accuracies':ax.set_ylim(0,100)
            ax.grid(alpha=.18);ax.legend(frameon=False)
        fig.savefig(out/f'adaptation_{filename}_publication.png',dpi=220);plt.close(fig)
    # 源图逐字节复制，新增图严格来自既有数组；记录来源以备审校。
    import json
    (REPORT/'figure_sources.json').write_text(json.dumps(dict(original_images={p.name:sha(p) for p in (RESULTS/'figures').glob('*.png')},
        publication_inputs=['metrics/*/train_*.jsonl','metrics/*/summary.json','final/*episode_accuracies','final/adaptation_diagnostics.json'],
        new_images=[p.name for p in out.glob('*publication.png')],original_results_modified=False),indent=2)+'\n',encoding='utf-8')
    print('Copied original images and generated five publication plots from existing records.')

if __name__=='__main__':main()
