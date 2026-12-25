"""冻结后描述性可视化；固定 episode 和错例顺序，不进行参数选择。"""
import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT,RESULTS,read
from .freeze import verify
from .evaluate import load_model
from .test_protocol import TestCache
from .stage03_summary import committed_rows
from .train import atomic_json

COLORS={'protonet':'#276FBF','siamese':'#D97706','maml':'#23815A',
        'fomaml':'#8B5CB2','protonet_cosine':'#C9485B','protonet_repeat':'#64748B'}
OUT=RESULTS/'figures'

def run(cache=None):
    frozen=verify();cache=cache or TestCache();OUT.mkdir(parents=True,exist_ok=True)
    artifacts=[]
    def save(fig,name,**metadata):
        path=OUT/f'{name}.png'
        fig.savefig(path,dpi=170,bbox_inches='tight');plt.close(fig)
        assert path.exists() and path.stat().st_size>0
        artifacts.append(dict(path=path.relative_to(ROOT).as_posix(),**metadata))
    for kind in ['validation','loss']:
        fig,axes=plt.subplots(1,2,figsize=(13,4.5),layout='constrained')
        for shot,ax in zip([1,3],axes):
            for item in frozen['models']:
                if item['shot']!=shot:continue
                folder=RESULTS/'metrics'/item['name'];state=read(folder/'summary.json')
                if kind=='validation':
                    x=[v['step'] for v in state['val_history']];y=[v['query_accuracy']*100 for v in state['val_history']]
                else:
                    values=np.asarray([r['loss'] for r in committed_rows(state,folder)])
                    x=np.arange(50,3001,50);y=values.reshape(-1,50).mean(1)
                ax.plot(x,y,label=item['family'],color=COLORS[item['family']],lw=1.5)
            ax.set(xlabel='Outer update',ylabel='Internal meta-val accuracy (%)' if kind=='validation' else 'Training objective (BCE / CE differ)',title=f'5-way {shot}-shot')
            ax.grid(alpha=.2);ax.legend(fontsize=8,frameon=False)
        save(fig,f'all_{kind}_curves',boundary='Internal train/val only; loss magnitudes across BCE/CE are not rankings')
    results={item['name']:read(RESULTS/'final'/f'{item["name"]}.json') for item in frozen['models']}
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for (family,color),ax in zip(COLORS.items(),axes.flat):
        a=next(r for r in results.values() if r['family']==family and r['shot']==1)
        b=next(r for r in results.values() if r['family']==family and r['shot']==3)
        gains=100*(np.asarray(b['episode_accuracies'])-np.asarray(a['episode_accuracies']))
        ax.hist(gains,bins=25,color=color,alpha=.8);ax.axvline(0,color='black',ls='--',lw=1)
        ax.set(title=f'{family}: mean {gains.mean():+.2f} pp',xlabel='Paired 3-shot minus 1-shot (pp)',ylabel='Episode count')
    save(fig,'paired_shot_gains',episodes=1000)
    for item in frozen['models']:
        result=results[item['name']]
        first_errors=[i for i,n in enumerate(result['episode_correct']) if n<75][:2]
        for index in sorted(set([0]+first_errors)):
            s,y,q,t=cache.task(item['shot'],index)
            s=s.cpu().numpy();q=q.cpu().numpy();pred=np.asarray(result['predictions'][index])
            columns=item['shot']+3
            fig,axes=plt.subplots(5,columns,figsize=(columns*1.25,6.4))
            for c in range(5):
                for j in range(item['shot']):
                    ax=axes[c,j];ax.imshow(s[c*item['shot']+j,0],cmap='gray',vmin=0,vmax=1)
                    ax.set_title(f'Support C{c}',fontsize=8);ax.set_xticks([]);ax.set_yticks([])
                indices=list(range(c*15,(c+1)*15))
                # 错例图优先显示该类中编号最小的错误；episode_0000 固定显示前三张。
                if index!=0:indices=[i for i in indices if pred[i]!=c]+[i for i in indices if pred[i]==c]
                for j,i in enumerate(indices[:3]):
                    ax=axes[c,item['shot']+j];ax.imshow(q[i,0],cmap='gray',vmin=0,vmax=1)
                    ax.set_title(f'Q{i}: T{c}/P{pred[i]}',fontsize=8)
                    ax.set_xticks([]);ax.set_yticks([])
                    for spine in ax.spines.values():spine.set_color('#23815A' if pred[i]==c else '#C9485B');spine.set_linewidth(2)
            fig.suptitle(f'{item["name"]} | episode_{index:04d} | {result["episode_correct"][index]}/75 correct',fontsize=10)
            fig.tight_layout(rect=(0,0,1,.96))
            save(fig,f'{item["name"]}_episode_{index:04d}',episode=index,
                 selection='episode 0 plus first two error episodes by ascending ID; within error panels show first errors then fill in ascending order')
    for shot in [1,3]:
        item=next(x for x in frozen['models'] if x['family']=='protonet' and x['shot']==shot)
        model=load_model(item);s,y,q,t=cache.task(shot,0)
        with torch.no_grad():
            sf=model.encoder(s);qf=model.encoder(q)
            prototypes=torch.stack([sf[y==c].mean(0) for c in range(5)])
            distance=(qf[:,None]-prototypes[None]).square().sum(-1).cpu().numpy()
        features=torch.cat([sf,qf]).cpu().numpy();center=features.mean(0)
        _,singular,vh=np.linalg.svd(features-center,full_matrices=False)
        ratio=singular**2/max(float((singular**2).sum()),1e-20)
        projected=(features-center)@vh[:2].T;proto=(prototypes.cpu().numpy()-center)@vh[:2].T
        fig,ax=plt.subplots(figsize=(7,5),layout='constrained');palette=plt.cm.tab10.colors
        for c in range(5):
            ax.scatter(projected[len(sf)+c*15:len(sf)+(c+1)*15,0],projected[len(sf)+c*15:len(sf)+(c+1)*15,1],s=25,color=palette[c],alpha=.7,label=f'C{c} query')
            ax.scatter(projected[c*shot:(c+1)*shot,0],projected[c*shot:(c+1)*shot,1],s=80,marker='x',color=palette[c])
            ax.scatter(proto[c,0],proto[c,1],s=100,marker='D',facecolors='none',edgecolors=[palette[c]],lw=2)
        ax.set(xlabel=f'PC1 ({ratio[0]*100:.2f}%)',ylabel=f'PC2 ({ratio[1]*100:.2f}%)',
               title=f'ProtoNet {shot}-shot / episode_0000\nx=support, diamond=prototype; descriptive projection')
        ax.legend(fontsize=8);save(fig,f'protonet_{shot}shot_pca',episode=0,explained_variance=ratio[:2].tolist(),boundary='2D projection does not prove high-dimensional separability')
        fig,ax=plt.subplots(figsize=(5,7),layout='constrained');im=ax.imshow(distance,aspect='auto',cmap='viridis')
        ax.set(xticks=range(5),xticklabels=[f'C{i}' for i in range(5)],yticks=[7+15*i for i in range(5)],yticklabels=[f'True C{i}' for i in range(5)],xlabel='Support prototype',ylabel='Query groups (15/class)',title=f'Squared Euclidean distance / {shot}-shot')
        for edge in [14.5,29.5,44.5,59.5]:ax.axhline(edge,color='white',lw=.7)
        fig.colorbar(im,ax=ax,label='Squared distance');save(fig,f'protonet_{shot}shot_distance',episode=0)
        del model
        item=next(x for x in frozen['models'] if x['family']=='siamese' and x['shot']==shot)
        model=load_model(item)
        with torch.no_grad():scores=model.pair_logits(s,q).sigmoid().cpu().numpy()
        match=t.cpu().numpy()[:,None]==y.cpu().numpy()[None]
        fig,ax=plt.subplots(figsize=(6,4),layout='constrained')
        for mask,label,color in [(match,'Same class','#23815A'),(~match,'Different class','#C9485B')]:
            ax.hist(scores[mask],bins=np.linspace(0,1,26),density=True,alpha=.55,label=label,color=color)
        ax.set(xlabel='Predicted pair similarity',ylabel='Density',title=f'Siamese {shot}-shot / episode_0000');ax.legend()
        save(fig,f'siamese_{shot}shot_pair_scores',episode=0,boundary='Single fixed episode, not population-wide calibration')
        del model
    adaptation=[]
    for family in ['maml','fomaml']:
        for shot in [1,3]:
            item=next(x for x in frozen['models'] if x['family']==family and x['shot']==shot)
            model=load_model(item)
            for i in range(20):
                s,y,q,t=cache.task(shot,i);params=dict(model.named_parameters());buffers={k:v.clone() for k,v in model.named_buffers()}
                accuracies=[];losses=[]
                for step in range(6):
                    with torch.no_grad():
                        logits=functional_call(model,(params,buffers),(q,))
                        accuracies.append(float((logits.argmax(1)==t).float().mean()))
                        losses.append(float(F.cross_entropy(logits,t)))
                    if step<5:
                        loss=F.cross_entropy(functional_call(model,(params,buffers),(s,)),y)
                        grads=torch.autograd.grad(loss,tuple(params.values()),create_graph=False)
                        params={k:p-.4*g for (k,p),g in zip(params.items(),grads)}
                adaptation.append(dict(family=family,shot=shot,episode=i,accuracies=accuracies,losses=losses))
            del model
    atomic_json(RESULTS/'final/adaptation_diagnostics.json',adaptation)
    for metric in ['accuracies','losses']:
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        for shot,ax in zip([1,3],axes):
            for family in ['maml','fomaml']:
                x=np.asarray([r[metric] for r in adaptation if r['family']==family and r['shot']==shot])
                if metric=='accuracies':x=x*100
                mean=x.mean(0);sd=x.std(0,ddof=1)
                ax.plot(range(6),mean,marker='o',label=family,color=COLORS[family]);ax.fill_between(range(6),mean-sd,mean+sd,color=COLORS[family],alpha=.12)
            ax.set(xlabel='Support adaptation step',ylabel='Query accuracy (%)' if metric=='accuracies' else 'Query cross-entropy',title=f'{shot}-shot / first 20 fixed episodes');ax.legend();ax.grid(alpha=.2)
        save(fig,f'maml_adaptation_{metric}',episodes=list(range(20)),boundary='Mean +/- episode SD; query labels only score, never enter adaptation; no causal attribution')
    atomic_json(OUT/'manifest.json',dict(artifacts=artifacts,count=len(artifacts),
        notes=['PCA is descriptive','Fixed error selection is not favorable-example selection','Adaptation curves do not select new checkpoints or hyperparameters']))
    return artifacts

if __name__=='__main__':run()
