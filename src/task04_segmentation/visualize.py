"""仅分析已固定的最终预测；错例按公开规则选择，不改变方案。"""
import gc,json
import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.decomposition import PCA
from .common import save,read_mask,map_labels
from .dataset import protocol,preprocess
from .models import build

@torch.inference_mode()
def main():
    paths,split,records=protocol();out=paths['results_root']/'final';figures=out/'figures';figures.mkdir(exist_ok=True)
    summary=json.loads((out/'summary.json').read_text(encoding='utf8'));frozen=json.loads((paths['results_root']/'audit/classes_frozen.json').read_text(encoding='utf8'))
    colors=np.array(frozen['colors'],dtype=np.uint8);names=frozen['classes'];models={r['model']:r for r in summary['models']}
    ids=sorted(k for k,v in split['assignments'].items() if v['split']=='test')
    # 固定首2图 + U2的mountain/foreground IoU最低有效图，按ID平分；这是事后描述性错例规则。
    examples=ids[:2];failures=[]
    for c in [6,7]:
        candidates=[r for r in models['U2']['per_image'] if r['per_class_iou'][c] is not None]
        ranked=sorted(candidates,key=lambda r:(r['per_class_iou'][c],r['id']))
        examples.append(ranked[0]['id']);failures.append({'class_id':c,'selection':'U2 lowest per-image class IoU, ties by id','examples':[{'id':r['id'],'iou':r['per_class_iou'][c]} for r in ranked[:10]]})
    examples=list(dict.fromkeys(examples));save(out/'error_cases.json',{'selection':'first two test ids plus U2 lowest mountain/foreground IoU; descriptive after frozen evaluation','class_cases':failures,'figure_ids':examples,
                                                                  'annotation_risk':'6000117/6000324 exact duplicated test RGB with differing labels retained by frozen protocol'})
    def color(mask):
        rgb=np.full((*mask.shape,3),[255,0,255],dtype=np.uint8);valid=mask!=255;rgb[valid]=colors[mask[valid]];return rgb
    for key in examples:
        image=np.asarray(Image.open(paths['dataset_root']/records[key]['image']).convert('RGB'));gt=map_labels(read_mask(paths['dataset_root']/records[key]['mask']))
        u=np.asarray(Image.open(out/f'predictions/U2/{key}.png'));d=np.asarray(Image.open(out/f'predictions/D1/{key}.png'))
        box=np.asarray(Image.open(out/f'sam/{key}/box.png'));point=np.asarray(Image.open(out/f'sam/{key}/point.png'))
        error=np.zeros((*gt.shape,3),dtype=np.uint8);error[(gt!=255)&(u==gt)]=[40,150,70];error[(gt!=255)&(u!=gt)]=[220,50,50];error[gt==255]=[255,0,255]
        panels=[image,color(gt),color(u),color(d),color(box),color(point),error]
        titles=['Image','GT','U2 U-Net','D1 DeepLabv3+','SAM GT box','SAM GT point','U2 error: red=wrong']
        fig,axes=plt.subplots(1,7,figsize=(22,4));fig.subplots_adjust(left=.005,right=.995,bottom=.2,top=.88,wspace=.04)
        for ax,panel,title in zip(axes,panels,titles):ax.imshow(panel);ax.set_title(title,fontsize=10);ax.axis('off')
        fig.legend(handles=[Patch(facecolor=c/255,label=n) for c,n in zip(colors,names)]+[Patch(facecolor='magenta',label='GT ignore / prediction reject')],loc='lower center',ncols=5,fontsize=9,frameon=False)
        fig.savefig(figures/f'comparison_{key}.png',dpi=180);plt.close(fig)
        with np.load(out/f'sam/{key}/automatic.npz') as archive:
            masks=archive['masks'];canvas=image.copy();rng=np.random.default_rng(2026)
            for mask in masks:canvas[mask]=rng.integers(0,256,3)
        fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained');axes[0].imshow(image);axes[1].imshow(canvas)
        axes[0].set_title('Image');axes[1].set_title(f'Class-agnostic SAM: {len(masks)} masks')
        for ax in axes:ax.axis('off')
        fig.savefig(figures/f'automatic_{key}.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,4.5),layout='constrained');x=np.arange(8);width=.12
    for i,(name,r) in enumerate(models.items()):ax.bar(x+(i-2.5)*width,r['per_class_iou'],width,label=name)
    ax.set_xticks(x,names,rotation=15,ha='right');ax.set_ylabel('Test IoU');ax.set_ylim(0,1.13);ax.legend(ncols=3,fontsize=9);ax.grid(axis='y',alpha=.2)
    ax.set_title('RGB-only supervised vs GT-prompt SAM: different information conditions')
    fig.savefig(figures/'per_class_iou.png',dpi=200);plt.close(fig)
    for name,r in models.items():
        cm=np.array(r.get('confusion_matrix',r.get('confusion_with_reject')));normalized=cm/cm.sum(1,keepdims=True)
        fig,ax=plt.subplots(figsize=(8,6),layout='constrained');im=ax.imshow(normalized,vmin=0,vmax=1,cmap='Blues')
        ax.set_yticks(range(8),names);labels=names+(['reject'] if cm.shape[1]==9 else []);ax.set_xticks(range(cm.shape[1]),labels,rotation=50,ha='right');ax.set(xlabel='Prediction',ylabel='GT',title=name+' row-normalized test confusion');fig.colorbar(im,ax=ax)
        fig.savefig(figures/f'confusion_{name}.png',dpi=180);plt.close(fig)
    # 首张固定测试图的编码器空间特征PCA：仅描述空间相似性，不是解释或可分性证明。
    key=ids[0];image=Image.open(paths['dataset_root']/records[key]['image']).convert('RGB');gt=read_mask(paths['dataset_root']/records[key]['mask']);x,_,_=preprocess(image,gt,(512,384),'letterbox')
    for name in ['U2','D1']:
        state=torch.load(paths['runs_root']/f'core/{name}/best.pt',map_location='cpu',weights_only=False);model=build(state['config']['experiment']['architecture'],False).cuda().eval();model.load_state_dict(state['model']);del state
        feature=model.encoder(x[None].cuda())[-1][0].float().cpu().numpy();c,h,w=feature.shape;projector=PCA(n_components=3,svd_solver='full');rgb=projector.fit_transform(feature.reshape(c,-1).T).reshape(h,w,3)
        lo=rgb.min((0,1));hi=rgb.max((0,1));rgb=(rgb-lo)/(hi-lo+1e-8)
        fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained');axes[0].imshow(image);axes[1].imshow(rgb);axes[0].set_title('Image '+key);axes[1].set_title(name+' encoder spatial PCA (descriptive)')
        for ax in axes:ax.axis('off')
        fig.savefig(figures/f'encoder_pca_{name}.png',dpi=180);plt.close(fig)
        save(out/f'encoder_pca_{name}.json',{'sample_id':key,'feature_shape':list(feature.shape),'explained_variance_ratio':projector.explained_variance_ratio_.tolist(),'scope':'spatial encoder features; separate PCA per model; colors not comparable across models; not causal attribution'})
        del model;gc.collect();torch.cuda.empty_cache()
    print('COMPLETE visualization',flush=True)

if __name__=='__main__':main()
