"""Final cached predictions: confusion matrices, strata, paired errors and PCA."""
import csv,json,re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from .freeze import FINAL,load_manifest
from .evaluate import records
from .audit import ROOT,save

def main():
    manifest=load_manifest();figures=ROOT/'results/task02_sentiment/figures/final';figures.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
    all_predictions={};strata={};lines=['# Frozen final evaluation','',
        'Models were frozen before final evaluation. No post-test selection or tuning.','',
        '| Model | N | Accuracy | Macro-F1 |','|---|---:|---:|---:|']
    for e in manifest['entries']:
        name=e['id'];folder=FINAL/name;r=json.loads((folder/'metrics.json').read_text())
        lines.append(f"| {name} | {r['n']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} |")
        with (folder/'predictions.csv').open(encoding='utf8') as f:pred=list(csv.DictReader(f))
        all_predictions[name]=pred
        cm=np.array(r['confusion_matrix']);fig,ax=plt.subplots(figsize=(4.5,4),layout='constrained');ax.imshow(cm,cmap='Blues')
        for i in range(2):
            for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Negative','Positive'],yticklabels=['Negative','Positive'],xlabel='Predicted',ylabel='True',title=name)
        fig.savefig(figures/f'{name}_confusion.png',dpi=220);plt.close(fig)
        if e['dataset']=='imdb' and e['model']!='tfidf_lr':
            bins={}
            for title,lo,hi in [('0-128',0,128),('129-256',128,256),('257-512',256,512),('513+',512,float('inf'))]:
                subset=[p for p in pred if lo<int(p['length'])<=hi]
                bins[title]={'n':len(subset),'accuracy':float(np.mean([p['true_label']==p['pred_label'] for p in subset])) if subset else None}
            for threshold in [256,512]:
                for flag in [False,True]:
                    subset=[p for p in pred if (int(p['length'])>threshold)==flag]
                    bins[f'threshold{threshold}_truncated{flag}']={'n':len(subset),'accuracy':float(np.mean([p['true_label']==p['pred_label'] for p in subset])) if subset else None}
            strata[name]=bins
        if e['representative']:
            data=np.load(folder/'features.npz');x=data['features'];y=data['labels']
            indices=np.random.default_rng(2026).choice(len(y),min(2000,len(y)),replace=False)
            pca=PCA(2,svd_solver='randomized',random_state=2026);z=pca.fit_transform(x[indices])
            fig,ax=plt.subplots(figsize=(6,4.5),layout='constrained')
            for label,color in [(0,'#2878B5'),(1,'#E88636')]:ax.scatter(z[y[indices]==label,0],z[y[indices]==label,1],s=8,alpha=.45,c=color,label=['Negative','Positive'][label])
            ax.set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})',title=name+' (descriptive only)');ax.legend()
            fig.savefig(figures/f'{name}_pca.png',dpi=220);plt.close(fig)
            save(folder/'pca_metadata.json',{'sampling':'seed 2026, at most 2000 final examples','explained_variance_ratio':pca.explained_variance_ratio_.tolist(),'note':'descriptive projection; no proof of high-dimensional separability'})
    save(FINAL/'imdb_length_strata.json',strata)
    for dataset,names in [('sst2',['sst2_bert','sst2_gpt2']),('imdb',['imdb_bert_512','imdb_gpt2_512'])]:
        corpus={r['id']:r for r in records(manifest,dataset,'final')};maps=[{p['id']:p for p in all_predictions[n]} for n in names];errors=[]
        for rid in sorted(corpus):
            a,b=(m[rid] for m in maps)
            if a['true_label']!=a['pred_label'] or b['true_label']!=b['pred_label']:
                text=corpus[rid]['text']
                errors.append({'id':rid,'label':corpus[rid]['label'],'text':text,'models':dict(zip(names,[a,b])),
                    'lexical_flags':{'negation':bool(re.search(r"\b(not|never|no|n't)\b",text,re.I)),
                                     'contrast':bool(re.search(r'\b(but|however|although|yet)\b',text,re.I))},
                    'interpretation':'lexical flags are screening cues; irony/mixed sentiment requires human judgement'})
        save(FINAL/f'{dataset}_paired_errors.json',{'selection':'all error-union IDs sorted lexicographically; first 12 for display','total_errors':len(errors),'examples':errors[:12]})
    (ROOT/'report/task02_sentiment/STAGE05_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    if strata:
        names=list(strata);labels=['0-128','129-256','257-512','513+'];fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
        for name in names:ax.plot(labels,[strata[name][k]['accuracy'] for k in labels],marker='o',label=name)
        ax.set(xlabel='Tokenizer length (including special tokens)',ylabel='Final accuracy',ylim=(.5,1));ax.legend(fontsize=8)
        fig.savefig(figures/'imdb_length_accuracy.png',dpi=220);plt.close(fig)
if __name__=='__main__':main()
