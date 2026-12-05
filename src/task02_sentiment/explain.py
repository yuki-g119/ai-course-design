"""Post-freeze descriptive explanations; no model changes or reselection."""
import csv,gc,re
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .freeze import FINAL,load_manifest
from .evaluate import records
from .audit import ROOT,save
from .data import tokenizer_for
from .models import build

def main():
    torch.set_num_threads(4);manifest=load_manifest();figures=ROOT/'results/task02_sentiment/figures/final';figures.mkdir(parents=True,exist_ok=True)
    for e in manifest['entries']:
        if not e['representative']:continue
        with (FINAL/e['id']/'predictions.csv').open(encoding='utf8') as f:pred=sorted(csv.DictReader(f),key=lambda r:r['id'])
        chosen=[]
        for correct in [True,False]:
            chosen.extend([p for p in pred if (p['true_label']==p['pred_label'])==correct][:1])
        corpus={r['id']:r for r in records(manifest,e['dataset'],'final')};tok=tokenizer_for(e['model'])
        model=build(e['model'],tok,offline=True,checkpoint=ROOT/e['checkpoint'],pooling=e['pooling'],attention='eager').cuda().eval()
        explanations=[]
        def score(texts):
            b=tok(texts,padding=True,truncation=True,max_length=e['length'],return_tensors='pt')
            with torch.inference_mode():return model(**{k:v.cuda() for k,v in b.items()}).logits.softmax(-1)[:,1].cpu().numpy()
        for index,p in enumerate(chosen):
            text=corpus[p['id']]['text'];baseline=float(score([text])[0])
            encoded=tok(text,truncation=True,max_length=e['length'],return_offsets_mapping=True)
            visible_end=max(end for start,end in encoded['offset_mapping'])
            words=[m for m in re.finditer(r'\S+',text) if m.start()<visible_end]
            selected=np.unique(np.linspace(0,len(words)-1,min(24,len(words)),dtype=int))
            variants=[text[:words[i].start()]+' '+text[words[i].end():] for i in selected]
            perturbed=[]
            for start in range(0,len(variants),4):perturbed.extend(score(variants[start:start+4]).tolist())
            contributions=[baseline-p for p in perturbed];labels=[words[i].group() for i in selected]
            fig,ax=plt.subplots(figsize=(8,max(4,len(labels)*.22)),layout='constrained');ax.barh(range(len(labels)),contributions,color=['#E88636' if v>0 else '#2878B5' for v in contributions]);ax.set(yticks=range(len(labels)),yticklabels=labels,xlabel='P(positive) - P(positive after word removal)',title=e['id']+': '+p['id']);ax.invert_yaxis();ax.axvline(0,c='black',lw=.5)
            fig.savefig(figures/f"{e['id']}_occlusion_{index}.png",dpi=200);plt.close(fig)
            batch=tok(text,truncation=True,max_length=e['length'],return_tensors='pt');b={k:v.cuda() for k,v in batch.items()}
            with torch.inference_mode():
                if e['model']=='bert':out=model.bert(**b,output_attentions=True,return_dict=True)
                else:out=model.transformer(input_ids=b['input_ids'],attention_mask=b['attention_mask'],output_attentions=True,return_dict=True,use_cache=False)
            attention=out.attentions[-1][0].float().mean(0).cpu().numpy();n=len(batch['input_ids'][0]);positions=np.unique(np.linspace(0,n-1,min(24,n),dtype=int))
            tokens=tok.convert_ids_to_tokens(batch['input_ids'][0].tolist());selected_tokens=[tokens[i] for i in positions]
            fig,ax=plt.subplots(figsize=(9,8),layout='constrained');im=ax.imshow(attention[np.ix_(positions,positions)],cmap='viridis');ax.set(xticks=range(len(positions)),yticks=range(len(positions)),xticklabels=selected_tokens,yticklabels=selected_tokens,xlabel='Key token',ylabel='Query token',title=e['id']+': last-layer mean-head attention');ax.tick_params(axis='x',rotation=90,labelsize=7);ax.tick_params(axis='y',labelsize=7);fig.colorbar(im,ax=ax)
            fig.savefig(figures/f"{e['id']}_attention_{index}.png",dpi=200);plt.close(fig)
            explanations.append({'id':p['id'],'truth':int(p['true_label']),'prediction':int(p['pred_label']),'positive_probability':baseline,
                'words':labels,'positive_probability_drop':contributions,'attention_positions':positions.tolist(),
                'selection':'first correct and first error in lexicographic ID order',
                'occlusion_scope':'up to 24 evenly spaced whitespace-word spans in visible input; remove whole word then retokenize',
                'limitations':'word removal shifts positions and truncation boundaries and creates distribution shift; attention is not causal explanation; selected attention submatrix is not renormalized'})
        save(FINAL/e['id']/'explanations.json',explanations)
        del model;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
