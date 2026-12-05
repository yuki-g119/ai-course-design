"""Report-only redraws from saved values; original stage-5 figures unchanged."""
import json,gc
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from .audit import ROOT
from .freeze import FINAL,load_manifest

def redraw():
    dest=ROOT/'report/task02_sentiment/figures'
    names=['sst2_bert','sst2_gpt2','imdb_bert_512','imdb_gpt2_512']
    aliases={'sst2_bert':'S-B128','sst2_gpt2':'S-G128','imdb_bert_512':'I-B512','imdb_gpt2_512':'I-G512',
             'imdb_bert':'I-B256','imdb_gpt2':'I-G256','imdb_bert_headtail256':'I-BHT','imdb_gpt2_headtail256':'I-GHT'}
    plt.close('all')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'axes.titlesize':15,'axes.labelsize':14,'legend.fontsize':12,
                         'savefig.facecolor':'white','savefig.transparent':False,'axes.formatter.useoffset':False})
    for name in names:
        r=json.loads((FINAL/name/'metrics.json').read_text());cm=np.array(r['confusion_matrix'])
        fig,ax=plt.subplots(figsize=(4.4,4),layout='constrained');ax.imshow(cm,cmap='Blues')
        for i in range(2):
            for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=17,color='white' if cm[i,j]>cm.max()/2 else 'black')
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['0 (neg)','1 (pos)'],yticklabels=['0 (neg)','1 (pos)'],xlabel='Predicted',ylabel='True',title=aliases[name]);fig.savefig(dest/f'{name}_confusion.png',dpi=240);plt.close(fig)
        data=np.load(FINAL/name/'features.npz');x,y=data['features'],data['labels'];indices=np.random.default_rng(2026).choice(len(y),min(2000,len(y)),replace=False)
        pca=PCA(2,svd_solver='randomized',random_state=2026);z=pca.fit_transform(x[indices])
        fig,ax=plt.subplots(figsize=(5.4,4.2),layout='constrained')
        for label,color in [(0,'#2878B5'),(1,'#E88636')]:ax.scatter(z[y[indices]==label,0],z[y[indices]==label,1],s=8,alpha=.45,c=color,label=['Neg','Pos'][label])
        ax.set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})',title=aliases[name])
        ax.xaxis.labelpad=8;ax.yaxis.labelpad=10;ax.tick_params(labelsize=12,pad=4)
        reference=json.loads((FINAL/name/'pca_metadata.json').read_text())['explained_variance_ratio']
        np.testing.assert_allclose(pca.explained_variance_ratio_,reference,rtol=1e-5,atol=1e-7)
        ax.legend(fontsize=11,markerscale=2);fig.savefig(dest/f'{name}_pca.png',dpi=240);plt.close(fig)
    strata=json.loads((FINAL/'imdb_length_strata.json').read_text());labels=['0-128','129-256','257-512','513+'];fig,ax=plt.subplots(figsize=(9,4.6),layout='constrained')
    for name in strata:ax.plot(labels,[strata[name][k]['accuracy'] for k in labels],marker='o',label=aliases[name])
    ax.set(xlabel='Tokenizer length (with special tokens)',ylabel='Final accuracy',ylim=(.8,.97));ax.legend(ncol=3,loc='lower left',fontsize=11);fig.savefig(dest/'imdb_length_accuracy.png',dpi=240);plt.close(fig)
    r=json.loads((FINAL/'sst2_bert/explanations.json').read_text())[1]
    fig,ax=plt.subplots(figsize=(9,3.5),layout='constrained');v=r['positive_probability_drop'];ax.barh(range(len(v)),v,color=['#E88636' if n>0 else '#2878B5' for n in v]);ax.set(yticks=range(len(v)),yticklabels=r['words'],xlabel='P(positive) - P(positive after word removal)',title='S-B128: dev 112, true 1 / predicted 0');ax.invert_yaxis();ax.axvline(0,c='black',lw=.6);fig.savefig(dest/'sst2_bert_occlusion_1.png',dpi=240);plt.close(fig)
    # Re-extract only attention for the already fixed example; no score selection.
    cache=ROOT/'runs/task02_report_review/attention_gpt2_dev102.npz';cache.parent.mkdir(exist_ok=True)
    if cache.exists():a=np.load(cache);attention=a['attention'];tokens=a['tokens'].tolist()
    else:
        import torch
        from .data import tokenizer_for
        from .models import build
        from .evaluate import records
        manifest=load_manifest();e=next(e for e in manifest['entries'] if e['id']=='sst2_gpt2')
        row=next(r for r in records(manifest,'sst2','final') if r['id']=='sst2:dev.tsv:102');tok=tokenizer_for('gpt2')
        model=build('gpt2',tok,offline=True,checkpoint=ROOT/e['checkpoint'],attention='eager').cuda().eval();batch=tok(row['text'],max_length=128,truncation=True,return_tensors='pt')
        with torch.inference_mode():out=model.transformer(input_ids=batch['input_ids'].cuda(),attention_mask=batch['attention_mask'].cuda(),output_attentions=True,use_cache=False,return_dict=True)
        attention=out.attentions[-1][0].float().mean(0).cpu().numpy();tokens=tok.convert_ids_to_tokens(batch['input_ids'][0].tolist());np.savez_compressed(cache,attention=attention,tokens=np.array(tokens));del model,out;gc.collect();torch.cuda.empty_cache()
    labels=[str(t).replace('Ġ','_') for t in tokens]
    fig,ax=plt.subplots(figsize=(8,6.6),layout='constrained');im=ax.imshow(attention,cmap='viridis',vmin=0,vmax=1)
    ax.set(xticks=range(len(labels)),yticks=range(len(labels)),xticklabels=labels,yticklabels=labels,xlabel='Key token',ylabel='Query token',title='S-G128: dev 102, last-layer mean-head attention')
    ax.tick_params(axis='x',rotation=90,labelsize=11);ax.tick_params(axis='y',labelsize=11);fig.colorbar(im,ax=ax,shrink=.85);fig.savefig(dest/'sst2_gpt2_attention_1.png',dpi=240);plt.close(fig)
