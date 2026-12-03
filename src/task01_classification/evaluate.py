"""训练方案固定后的测试评价与图表生成，不据测试结果重新调参。"""
import csv,json,time
from pathlib import Path
import numpy as np
import torch,yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,classification_report
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader
from .data import collect,PartsDataset,transform
from .models import build
from .train import ROOT,save

def main():
    torch.set_num_threads(4)
    paths=yaml.safe_load((ROOT/'configs/paths.local.yaml').read_text(encoding='utf-8'))
    source=Path(paths['legacy_parts_root']); samples,test=collect(source)
    with (source/'参考/答案.csv').open(encoding='utf-8-sig') as f: answers={int(r['number']):int(r['label']) for r in csv.DictReader(f)}
    labels=[answers[int(p.stem)] for p in test]
    loader=DataLoader(PartsDataset([(str(p),y) for p,y in zip(test,labels)]),batch_size=16)
    result=ROOT/'results/task01_classification'; figs=result/'figures'; metrics=result/'metrics'
    report=ROOT/'report/task01_classification'; rows=[]; allpred={}; histories={}
    fig,axs=plt.subplots(2,7,figsize=(12,4))
    for label,ax in enumerate(axs.flat):
        p=next(p for p,y in samples if y==label)
        ax.imshow(Image.open(p)); ax.set_title(f'Class {label}'); ax.axis('off')
    fig.tight_layout(); fig.savefig(figs/'samples.png',dpi=160); plt.close(fig)
    cfg=yaml.safe_load((ROOT/'configs/task01_classification/experiment.yaml').read_text(encoding='utf-8'))
    for extra in ['ablation.yaml','transformer.yaml','padding.yaml']:
        cfg['experiments'].extend(yaml.safe_load((ROOT/'configs/task01_classification'/extra).read_text(encoding='utf-8'))['experiments'])
    # 选择依据仅为验证集；测试指标不会改变选择。
    summaries={e['id']:json.loads((ROOT/'runs/task01'/e['id']/'summary.json').read_text()) for e in cfg['experiments']}
    chosen=max(summaries,key=lambda k:summaries[k]['validation_macro_f1'])
    save(metrics/'selection.json',{'selected_by_validation':chosen,'criterion':'validation_macro_f1','test_used_for_selection':False})
    for exp in cfg['experiments']:
        name=exp['id']; run=ROOT/'runs/task01'/name
        loader=DataLoader(PartsDataset([(str(p),y) for p,y in zip(test,labels)],padding=exp.get('padding',False)),batch_size=16)
        model=build(exp['model'],False).cuda(); model.load_state_dict(torch.load(run/'best.pth',map_location='cuda',weights_only=True)); model.eval()
        pred=[]; features=[]
        # 分类头输入作为高维特征，用于PCA可视化。
        layer=model.fc if exp['model']=='resnet18' else model.classifier[-1] if exp['model']=='convnext_tiny' else model.head if exp['model']=='swin_t' else model.heads.head
        hook=layer.register_forward_pre_hook(lambda m,a:features.append(a[0].detach().cpu().flatten(1)))
        torch.cuda.synchronize(); start=time.perf_counter()
        with torch.no_grad():
            for x,_,_ in loader: pred.extend(model(x.cuda()).argmax(1).cpu().tolist())
        torch.cuda.synchronize(); elapsed=time.perf_counter()-start; hook.remove()
        row={'experiment':name,**summaries[name],'test_accuracy':accuracy_score(labels,pred),'test_macro_f1':f1_score(labels,pred,average='macro'),'inference_ms_per_image':elapsed*1000/len(test)}
        run_config=json.loads((run/'config.json').read_text(encoding='utf-8'))
        row.update(model=exp['model'],epochs=run_config['cfg']['epochs'],augment=exp['augment'],weighted=exp['weighted'],padding=exp.get('padding',False),batch_size=run_config['cfg']['batch_size'],training_precision='AMP-fp16')
        row['peak_allocated_mib']=row.pop('peak_memory_mb')
        rows.append(row); allpred[name]=pred
        save(metrics/(name+'_classification.json'),classification_report(labels,pred,output_dict=True,zero_division=0))
        with (metrics/(name+'_predictions.csv')).open('w',newline='',encoding='utf-8') as f:
            writer=csv.writer(f); writer.writerow(['number','label','true_label']); writer.writerows((p.stem,y,t) for p,y,t in zip(test,pred,labels))
        histories[name]=json.loads((run/'history.json').read_text())
        cm=confusion_matrix(labels,pred,labels=range(14)); fig,ax=plt.subplots(figsize=(8,7)); im=ax.imshow(cm,cmap='Blues',vmin=0,vmax=max(np.bincount(labels)))
        ax.set(xticks=range(14),yticks=range(14),xlabel='Predicted class',ylabel='True class',title=name)
        for i in range(14):
            for j in range(14):
                if cm[i,j]: ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=8,color='white' if cm[i,j]>cm.max()/2 else 'black')
        fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(figs/(name+'_confusion.png'),dpi=180); plt.close(fig)
        if name==chosen:
            pca=PCA(n_components=2); f=pca.fit_transform(torch.cat(features).numpy()); fig,ax=plt.subplots(figsize=(9,5)); palette=plt.get_cmap('tab20')
            for c in range(14):
                mask=np.array(labels)==c; ax.scatter(f[mask,0],f[mask,1],color=palette(c),s=19,label=str(c),alpha=.8)
            ax.set(title=f'{name}: test feature PCA',xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})'); ax.legend(title='Class',bbox_to_anchor=(1.01,1),loc='upper left',ncol=2); fig.tight_layout(); fig.savefig(figs/'features_pca.png',dpi=200); plt.close(fig)
            save(metrics/'pca.json',{'model':chosen,'explained_variance_ratio':pca.explained_variance_ratio_.tolist(),'projection_fit':'test features, visualization only'})
            errors=[i for i,(a,b) in enumerate(zip(labels,pred)) if a!=b][:12]
            fig,axs=plt.subplots(3,4,figsize=(11,8))
            for ax,i in zip(axs.flat,errors):
                ax.imshow(Image.open(test[i])); ax.set_title(f'ID {test[i].stem}: true {labels[i]}, pred {pred[i]}',fontsize=9)
            for ax in axs.flat: ax.axis('off')
            fig.tight_layout(); fig.savefig(figs/'errors.png',dpi=160); plt.close(fig)
            gradcam(model,exp['model'],test,labels,pred,figs,exp.get('padding',False))
        del model; torch.cuda.empty_cache()
    save(metrics/'comparison.json',rows)
    import pandas as pd
    pd.DataFrame(rows).to_csv(metrics/'comparison.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    for name,h in histories.items():
        axs[0].plot([r['epoch'] for r in h],[r['train_loss'] for r in h],label=name)
        axs[1].plot([r['epoch'] for r in h],[r['macro_f1'] for r in h],label=name)
        epoch=summaries[name]['best_epoch']; axs[1].scatter([epoch],[h[epoch-1]['macro_f1']],s=30,zorder=5)
    axs[0].set(xlabel='Epoch',ylabel='Training objective (not comparable across weights)'); axs[1].set(xlabel='Epoch',ylabel='Validation Macro-F1'); handles,names=axs[1].get_legend_handles_labels(); fig.legend(handles,names,loc='lower center',ncol=3,fontsize=8); fig.tight_layout(rect=(0,.18,1,1)); fig.savefig(figs/'learning_curves.png',dpi=200); plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,5)); x=np.arange(len(rows)); bars1=ax.bar(x-.18,[r['test_accuracy'] for r in rows],.36,label='Accuracy',color='#2878B5'); bars2=ax.bar(x+.18,[r['test_macro_f1'] for r in rows],.36,label='Macro-F1',color='#F08A36'); ax.bar_label(bars1,fmt='%.3f',fontsize=8,padding=2); ax.bar_label(bars2,fmt='%.3f',fontsize=8,padding=2); ax.set(xticks=x,xticklabels=[r['experiment'].replace('_','\n') for r in rows],ylim=(0,1.08),ylabel='Score'); ax.legend(loc='upper center',ncol=2,bbox_to_anchor=(.5,1.12)); fig.tight_layout(); fig.savefig(figs/'comparison.png',dpi=200); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3)); ax.bar(range(14),np.bincount([y for _,y in samples])); ax.set(xlabel='Class',ylabel='Training images',xticks=range(14)); fig.tight_layout(); fig.savefig(figs/'class_distribution.png',dpi=180); plt.close(fig)
    # 提交格式仅保留赛题要求的number,label两列。
    with (metrics/'test.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['number','label']); w.writerows((p.stem,y) for p,y in zip(test,allpred[chosen]))
    print(json.dumps({'selected':chosen,'results':rows},indent=2),flush=True)

def gradcam(model,name,paths,labels,pred,out,padding=False):
    """用目标类别梯度加权最后卷积特征；热图只作定性解释。"""
    layer=model.layer4[-1] if name=='resnet18' else model.features[-1]
    acts=[]
    def capture(m,a,y): acts.append(y); y.retain_grad()
    h=layer.register_forward_hook(capture)
    ids=[i for i,(a,b) in enumerate(zip(labels,pred)) if a==b][:3]+[i for i,(a,b) in enumerate(zip(labels,pred)) if a!=b][:3]
    fig,axs=plt.subplots(2,len(ids),figsize=(3*len(ids),6),squeeze=False)
    for col,i in enumerate(ids):
        from .data import Letterbox
        raw=Image.open(paths[i]).convert('RGB'); im=Letterbox()(raw) if padding else raw.resize((224,224)); x=transform(padding=padding)(raw).unsqueeze(0).cuda(); acts.clear(); model.zero_grad(set_to_none=True)
        logits=model(x); logits[0,pred[i]].backward(); a=acts[-1]; g=a.grad
        if name=='swin_t': a=a.permute(0,3,1,2); g=g.permute(0,3,1,2)
        cam=(g.mean((2,3),keepdim=True)*a).sum(1).relu(); cam=torch.nn.functional.interpolate(cam.unsqueeze(1),(224,224),mode='bilinear',align_corners=False)[0,0].detach().cpu().numpy(); cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8)
        axs[0,col].imshow(im); axs[0,col].set_title(f'ID {paths[i].stem}: {"correct" if labels[i]==pred[i] else "error"}\nTrue {labels[i]}, pred {pred[i]}',fontsize=10); axs[1,col].imshow(im); axs[1,col].imshow(cam,cmap='jet',alpha=.45,vmin=0,vmax=1)
    for ax in axs.flat: ax.axis('off')
    h.remove(); fig.suptitle('Grad-CAM for predicted class; each image independently normalized [0,1]',fontsize=12); fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(out/'gradcam.png',dpi=180); plt.close(fig)
if __name__=='__main__': main()
