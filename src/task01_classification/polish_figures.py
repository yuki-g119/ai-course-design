"""只从既有指标、历史和代表模型生成图，不训练或修改指标。"""
import csv,json
import numpy as np
import torch,yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageOps
from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.decomposition import PCA
from .train import ROOT
from .models import build
from .data import PartsDataset,transform,collect
from .presentation import ORDER,IDS,COLORS

def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.titlesize':14,'axes.labelsize':14,'legend.fontsize':13,'savefig.facecolor':'white'})
    out=ROOT/'results/task01_classification'; figs=out/'figures'; metrics=out/'metrics'
    rows={r['experiment']:r for r in json.loads((metrics/'comparison.json').read_text())}
    for key in ORDER:
        with (metrics/f'{key}_predictions.csv').open() as stream: records=list(csv.DictReader(stream))
        truth=[int(r['true_label']) for r in records]; predictions=[int(r['label']) for r in records]
        cm=np.zeros((14,14),dtype=int); np.add.at(cm,(truth,predictions),1)
        fig,ax=plt.subplots(figsize=(8,7),layout='constrained'); image=ax.imshow(cm,cmap='Blues',vmin=0,vmax=max(np.bincount(truth)))
        ax.set(xticks=range(14),yticks=range(14),xlabel='Predicted class',ylabel='True class',title=f'{IDS[key]}: test confusion matrix')
        ax.tick_params(labelsize=16); ax.xaxis.label.set_size(17); ax.yaxis.label.set_size(17); ax.title.set_size(18)
        ax.tick_params(top=False,right=False,labeltop=False,labelright=False)
        for i in range(14):
            for j in range(14):
                if cm[i,j]: ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=16,color='white' if cm[i,j]>17 else 'black')
        fig.colorbar(image,ax=ax,label='Images'); fig.savefig(figs/f'{key}_confusion.png',dpi=240); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.4),layout='constrained'); x=np.arange(7)*1.25
    for offset,key,color,label in [(-.27,'test_accuracy','#2878B5','Accuracy'),(.27,'test_macro_f1','#E88636','Macro-F1')]:
        bars=ax.bar(x+offset,[rows[k][key] for k in ORDER],.32,color=color,label=label)
        ax.bar_label(bars,fmt='%.3f',padding=5,fontsize=10)
    ax.set(xticks=x,xticklabels=[IDS[k] for k in ORDER],ylim=(0,1.02),ylabel='Test score',xlabel='Experiment ID (see Table 1)')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.17),ncol=2,frameon=False); ax.spines[['top','right']].set_visible(False)
    fig.savefig(figs/'comparison.png',dpi=240); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.6)); handles=[]
    for k in ORDER:
        history=json.loads((ROOT/'runs/task01'/k/'history.json').read_text())
        epochs=[r['epoch'] for r in history]
        line,=axs[0].plot(epochs,[r['train_loss'] for r in history],color=COLORS[k],label=IDS[k]); handles.append(line)
        axs[1].plot(epochs,[r['macro_f1'] for r in history],color=COLORS[k])
        e=rows[k]['best_epoch']; axs[1].scatter(e,history[e-1]['macro_f1'],s=38,color=COLORS[k],edgecolor='black',linewidth=.5,zorder=4)
    axs[0].set(xlabel='Epoch',ylabel='Training objective',title='Training objectives have different definitions')
    axs[1].set(xlabel='Epoch',ylabel='Validation Macro-F1',title='Dots indicate selected checkpoints',ylim=(0,1))
    for ax in axs: ax.grid(alpha=.2); ax.spines[['top','right']].set_visible(False)
    fig.legend(handles,[IDS[k] for k in ORDER],loc='lower center',ncol=7,frameon=False)
    fig.tight_layout(rect=(0,.1,1,1)); fig.savefig(figs/'learning_curves.png',dpi=240); plt.close(fig)
    classes=[3,6,11]; fig,ax=plt.subplots(figsize=(10,4.7)); width=.105
    for i,k in enumerate(ORDER):
        d=json.loads((metrics/f'{k}_classification.json').read_text())
        ax.bar(np.arange(3)+(i-3)*width,[d[str(c)]['recall'] for c in classes],width,color=COLORS[k],label=IDS[k])
    ax.set(xticks=range(3),xticklabels=['Class 3','Class 6','Class 11'],ylabel='Test recall',ylim=(0,1.03)); ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.1),ncol=7,frameon=False); fig.tight_layout(); fig.savefig(figs/'weak_classes.png',dpi=240); plt.close(fig)
    selected=json.loads((metrics/'selection.json').read_text())['selected_by_validation']
    with (metrics/f'{selected}_predictions.csv').open() as f: predrows=list(csv.DictReader(f))
    labels=[int(r['true_label']) for r in predrows]; preds=[int(r['label']) for r in predrows]
    paths=yaml.safe_load((ROOT/'configs/paths.local.yaml').read_text(encoding='utf-8')); source=Path(paths['legacy_parts_root'])
    samples,test=collect(source)
    counts=np.bincount([label for _,label in samples],minlength=14)
    fig,ax=plt.subplots(figsize=(7,3.1),layout='constrained'); bars=ax.bar(range(14),counts,color='#4477AA'); ax.bar_label(bars,padding=3,fontsize=12); ax.set(xticks=range(14),xlabel='Class',ylabel='Training images',ylim=(0,35)); ax.spines[['top','right']].set_visible(False); fig.savefig(figs/'class_distribution.png',dpi=240); plt.close(fig)
    errors=[i for i,(a,b) in enumerate(zip(labels,preds)) if a!=b][:12]
    fig,axs=plt.subplots(3,4,figsize=(12,9))
    for ax,i in zip(axs.flat,errors):
        with Image.open(test[i]) as im: ax.imshow(ImageOps.exif_transpose(im).convert('RGB'))
        ax.set_title(f'ID {test[i].stem}\nT{labels[i]} / P{preds[i]}',fontsize=18,pad=9,fontfamily='DejaVu Sans Mono')
    for ax in axs.flat: ax.axis('off')
    fig.subplots_adjust(hspace=.35,wspace=.15,top=.94,bottom=.02); fig.savefig(figs/'errors.png',dpi=220); plt.close(fig)
    torch.set_num_threads(4); config=json.loads((ROOT/'runs/task01'/selected/'config.json').read_text(encoding='utf-8'))
    model=build(config['experiment']['model'],False).cuda().eval(); model.load_state_dict(torch.load(ROOT/'runs/task01'/selected/'best.pth',map_location='cuda',weights_only=True))
    features=[]; h=model.classifier[-1].register_forward_pre_hook(lambda m,a:features.append(a[0].detach().cpu().flatten(1)))
    with torch.inference_mode():
        for x,_,_ in DataLoader(PartsDataset([(str(p),y) for p,y in zip(test,labels)]),batch_size=16): model(x.cuda())
    h.remove(); pca=PCA(n_components=2,svd_solver='full'); points=pca.fit_transform(torch.cat(features).numpy())
    fig,ax=plt.subplots(figsize=(9,5.8)); colors=plt.get_cmap('tab20'); markers=['o','s','^','D','v','P','X']
    for c in range(14):
        mask=np.array(labels)==c; ax.scatter(points[mask,0],points[mask,1],color=colors(c),marker=markers[c%7],s=24,label=str(c),alpha=.85,linewidth=.3,edgecolor='white')
    ax.set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})',title=f'{IDS[selected]}: test features (visualization only)'); ax.legend(title='True class',loc='upper left',bbox_to_anchor=(1.01,1),ncol=2,frameon=False); fig.tight_layout(); fig.savefig(figs/'features_pca.png',dpi=240); plt.close(fig)
    ids=[i for i,(a,b) in enumerate(zip(labels,preds)) if a==b][:3]+[i for i,(a,b) in enumerate(zip(labels,preds)) if a!=b][:3]
    acts=[]
    def capture(m,a,y): acts.append(y); y.retain_grad()
    h=model.features[-1].register_forward_hook(capture)
    fig,axs=plt.subplots(3,4,figsize=(12,9))
    for i,index in enumerate(ids):
        with Image.open(test[index]) as raw: im=ImageOps.exif_transpose(raw).convert('RGB').resize((224,224))
        acts.clear(); model.zero_grad(set_to_none=True); logits=model(transform()(im).unsqueeze(0).cuda()); logits[0,preds[index]].backward()
        a=acts[-1]; cam=(a.grad.mean((2,3),keepdim=True)*a).sum(1).relu(); cam=torch.nn.functional.interpolate(cam[:,None],(224,224),mode='bilinear',align_corners=False)[0,0].detach().cpu().numpy(); cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8)
        left,right=axs[i//2,2*(i%2)],axs[i//2,2*(i%2)+1]
        left.imshow(im); left.set_title(f'ID {test[index].stem}: T{labels[index]} / P{preds[index]}',fontsize=17,fontfamily='DejaVu Sans Mono')
        right.imshow(im); right.imshow(cam,cmap='jet',alpha=.45,vmin=0,vmax=1); right.set_title('CAM: '+('correct' if labels[index]==preds[index] else 'error'),fontsize=17)
    for ax in axs.flat: ax.axis('off')
    h.remove(); fig.subplots_adjust(wspace=.08,hspace=.24,top=.94,bottom=.04); fig.text(.5,.01,'Predicted-class Grad-CAM; each heatmap independently normalized to [0, 1]',ha='center',fontsize=15); fig.savefig(figs/'gradcam.png',dpi=220); plt.close(fig)
    metadata={'representative':selected,'pca_solver':'full','pca_explained_variance_ratio':pca.explained_variance_ratio_.tolist(),'gradcam_ids':[test[i].stem for i in ids],'class_palette':'tab20 with distinct marker shapes','metric_files_modified':False}
    (figs/'figure_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print('Report figures polished from existing records; stored metrics unchanged.')

if __name__=='__main__': main()
