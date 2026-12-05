"""One final scoring pass per frozen model, cached outputs, no model selection."""
import csv,gc,json,pickle
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix
from .freeze import FINAL,load_manifest,sha
from .audit import ROOT,save
from .data import tokenizer_for
from .models import build
from .train import encode,PadBatch

def records(manifest,dataset,role):
    path=ROOT/manifest['processed_root']/f'{dataset}.jsonl'
    if sha(path)!=manifest['processed_hashes'][dataset]:raise ValueError('Corpus changed after freezing')
    with path.open(encoding='utf8') as f:return [r for line in f if (r:=json.loads(line))['role']==role]

def main():
    torch.set_num_threads(4);manifest=load_manifest()
    for entry in manifest['entries']:
        name=entry['id'];output=FINAL/name;output.mkdir(exist_ok=True)
        if (output/'complete.json').exists():
            done=json.loads((output/'complete.json').read_text())
            assert sha(output/'predictions.csv')==done['prediction_sha256'];continue
        rows=records(manifest,entry['dataset'],'final');assert len(rows)==(872 if entry['dataset']=='sst2' else 25000)
        ids=[r['id'] for r in rows];truth=[r['label'] for r in rows];features=[];probs=[]
        if entry['model']=='tfidf_lr':
            with (ROOT/entry['checkpoint']).open('rb') as f:model=pickle.load(f)
            probs=model.predict_proba([r['text'] for r in rows])[:,1].tolist();lengths=[len(r['text'].split()) for r in rows]
        else:
            tok=tokenizer_for(entry['model']);lengths=[]
            for start in range(0,len(rows),512):
                lengths.extend(map(len,tok([r['text'] for r in rows[start:start+512]],add_special_tokens=True,truncation=False,padding=False)['input_ids']))
            encoded=encode(rows,tok,entry['length'],entry['strategy'])
            model=build(entry['model'],tok,offline=True,checkpoint=ROOT/entry['checkpoint'],pooling=entry['pooling'],attention='sdpa').cuda().eval()
            handle=None
            if entry['representative']:
                head=model.classifier if entry['model']=='bert' else model.score
                handle=head.register_forward_pre_hook(lambda module,args:features.append(args[0].detach().cpu().numpy()))
            loader=DataLoader(encoded,batch_size=4,collate_fn=PadBatch(tok))
            with torch.inference_mode():
                for i,batch in enumerate(loader):
                    batch.pop('labels');logits=model(**{k:v.cuda() for k,v in batch.items()}).logits
                    if not torch.isfinite(logits).all():raise ValueError('Nonfinite final logits')
                    probs.extend(logits.softmax(-1)[:,1].cpu().tolist())
                    if i%500==0:print(name,'final batches',i,'/',len(loader),flush=True)
            if handle:handle.remove()
            if features:np.savez_compressed(output/'features.npz',features=np.concatenate(features),labels=np.array(truth))
        prediction=[int(p>=.5) for p in probs]
        with (output/'predictions.csv').open('w',encoding='utf8',newline='') as f:
            writer=csv.writer(f);writer.writerow(['id','true_label','pred_label','positive_probability','length','truncated'])
            for rid,y,p,prob,n in zip(ids,truth,prediction,probs,lengths):writer.writerow([rid,y,p,prob,n,int(n>entry['length']) if 'length' in entry else ''])
        metrics={'accuracy':accuracy_score(truth,prediction),'macro_f1':f1_score(truth,prediction,labels=[0,1],average='macro'),
                 'per_class':classification_report(truth,prediction,labels=[0,1],output_dict=True,zero_division=0),
                 'confusion_matrix':confusion_matrix(truth,prediction,labels=[0,1]).tolist(),'n':len(rows),'scope':'frozen_final_evaluation'}
        save(output/'metrics.json',metrics)
        if entry['dataset']=='sst2' and entry['representative']:
            unlabelled=records(manifest,'sst2','prediction');assert len(unlabelled)==1821 and all(r['label'] is None for r in unlabelled)
            loader=DataLoader(encode([{**r,'label':0} for r in unlabelled],tok,entry['length'],entry['strategy']),batch_size=4,collate_fn=PadBatch(tok))
            labels=[]
            with torch.inference_mode():
                for batch in loader:
                    batch.pop('labels');labels.extend(model(**{k:v.cuda() for k,v in batch.items()}).logits.argmax(-1).cpu().tolist())
            with (output/'SST-2.tsv').open('w',encoding='utf8',newline='') as f:
                w=csv.writer(f,delimiter='\t');w.writerow(['index','prediction']);w.writerows(enumerate(labels))
        save(output/'complete.json',{'prediction_sha256':sha(output/'predictions.csv'),'manifest_sha256':sha(FINAL/'frozen_manifest.json')})
        print('FINAL COMPLETE',name,metrics['accuracy'],metrics['macro_f1'],flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
