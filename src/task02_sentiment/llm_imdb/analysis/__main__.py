"""Run from project root: python -m src.task02_sentiment.llm_imdb.analysis"""
import json
import re
import sqlite3
import numpy as np
import pandas as pd
from ..formal import BASE, DB, Q, SEAL, inputs
from ..data import OUT, PRIVATE, ROOT, sha
from ..evaluate import score
from .statistics import compare

import sys
recover='--recovered' in sys.argv
DST=OUT/('recovery/analysis' if recover else 'stage05')
LOCAL=PRIVATE/('recovery/analysis' if recover else 'stage05')
for d in (DST,LOCAL):
    d.mkdir(exist_ok=True,parents=True)


def read(path):
    return json.loads(path.read_bytes())


def save(name, obj, folder=DST):
    (folder/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')


def table(name,df,folder=DST):
    df.to_csv(folder/(name+'.csv'),index=False,encoding='utf-8-sig')


policy,texts,_,_=inputs()
complete=read(BASE/'complete.json')
if policy!=read(SEAL)['protocol'] or complete['seal']!=sha(SEAL.read_bytes()):
    raise ValueError('Protocol drift')
sample=pd.DataFrame(read(PRIVATE/'private_manifests/evaluation.json')).set_index('id',verify_integrity=True)
truth=sample.label.to_dict()
ids=sample.index
pred=pd.DataFrame(index=ids)
length=pd.Series([len(texts[k].split()) for k in ids],index=ids)
sources={}
trunc={}
old=ROOT/'results/task02_sentiment/final'
for i,name in enumerate(['imdb_tfidf_lr','imdb_bert_512','imdb_gpt2_512']):
    d=old/name
    p=d/'predictions.csv'
    done=read(d/'complete.json')
    sources[name]=sha(p.read_bytes())
    if done['prediction_sha256']!=sources[name] or done['manifest_sha256']!=sha((old/'frozen_manifest.json').read_bytes()):
        raise ValueError('Baseline hash mismatch')
    full=pd.read_csv(p).set_index('id',verify_integrity=True)
    frame=full.loc[ids]
    if len(full)!=25000 or not frame.true_label.equals(sample.label):
        raise ValueError('Baseline alignment')
    pred[f'B{i}']=frame.pred_label
    if i:
        trunc[f'B{i}']=frame.truncated.eq(1)

api=[]
for q in Q:
    p=BASE/(q+'.json')
    if sha(p.read_bytes())!=complete['files'][q]:
        raise ValueError(q)
    frame=pd.DataFrame(read(p)).set_index('id',verify_integrity=True)
    if set(frame.index)!=set(ids) or not frame.prompt.eq(q).all():
        raise ValueError(q+' IDs')
    pred[q]=frame.label.fillna(-1).astype(int)
    api.append(frame)
api=pd.concat(api)
if recover:
    from .recover_results import reconcile
    attempts,changes=reconcile(pred,api,ids,truth)
    api=pd.concat([api,attempts])
    save('changes.json',changes)
    table('retry_attempts',attempts.drop(columns=['usage']).reset_index(),LOCAL)
if not pred.isin([-1,0,1]).all().all():
    raise ValueError('Labels')
ok=pred.eq(sample.label,axis=0)
ci,pairs=compare(ok,sample.label.to_numpy(),sample.clean_hash.to_numpy())
table('pairs',pairs)
metrics={}
summary=[]
for i,m in enumerate(pred):
    obj=score(truth,pred[m][pred[m]>=0].to_dict())
    metrics[m]=obj
    summary.append(dict(model=m,correct=int(ok[m].sum()),valid=obj['valid'],
                        accuracy=obj['end_to_end_accuracy'],lo=ci[0,i],hi=ci[1,i],
                        valid_acc=obj['valid_report']['accuracy'],
                        valid_macro_f1=obj['valid_report']['macro avg']['f1-score']))
summary=pd.DataFrame(summary)
print(summary.to_string(index=False))
print(pairs.to_string(index=False))
table('summary',summary)
save('class_metrics.json',metrics)
table('aligned',pred.assign(truth=sample.label,words=length).reset_index(),LOCAL)
bins=pd.cut(length,[0,100,200,300,512,np.inf],labels=['1-100','101-200','201-300','301-512','513+'])
groups=[]
for key,mask in [(str(b),bins.eq(b)) for b in bins.cat.categories]+[(k+' truncated',v) for k,v in trunc.items()]+[(k+' intact',~v) for k,v in trunc.items()]:
    groups.append(dict(group=key,n=int(mask.sum()),**ok[mask].mean().to_dict()))
groups=pd.DataFrame(groups)
print(groups.to_string(index=False))
table('length',groups)
agreement=[]
for a in pred:
    for b in pred:
        mask=(pred[a]>=0)&(pred[b]>=0)
        agreement.append(dict(A=a,B=b,n=int(mask.sum()),rate=(pred.loc[mask,a]==pred.loc[mask,b]).mean()))
agreement=pd.DataFrame(agreement)
table('agreement',agreement)
perf=[]
for q,s in api.groupby('prompt'):
    t=s.loc[s.status.eq(200),'elapsed']
    usage=[x for x in s.usage if isinstance(x,dict)]
    perf.append(dict(prompt=q,http200=len(t),invalid=int(s.state.eq('invalid').sum()),
                     missing=len(s)-len(usage),mean_ms=t.mean()*1000,p50_ms=t.median()*1000,
                     p95_ms=t.quantile(.95)*1000,all_mean_ms=s.elapsed.mean()*1000,
                     input=sum(x['prompt_tokens'] for x in usage),output=sum(x['completion_tokens'] for x in usage)))
perf=pd.DataFrame(perf)
print(perf.to_string(index=False))
table('performance',perf)
# Fixed order: first two applicable errors by frozen sample index, plus all failed outputs.
rules={'negation':r"\b(?:not|never|no|neither)\b|n't\b",'contrast':r'\b(?:but|however|although|yet)\b',
       'irony_hint':r'\b(?:sarcasm|sarcastic|ironic|ironically|yeah right)\b',
       'mixed_hint':r'^(?=.*\b(?:good|great|excellent|love)\b)(?=.*\b(?:bad|poor|awful|terrible|hate)\b)',
       'late_contrast':r'\b(?:but|however|yet|ultimately|in the end)\b'}
wrong=(~ok)&pred.ge(0)
flags={}
for tag,pat in rules.items():
    flags[tag]=[k for k in ids if wrong.loc[k].any() and re.search(pat,
        ' '.join(texts[k].split()[-60:]) if tag=='late_contrast' else texts[k],re.I|re.S)
        and (tag!='late_contrast' or length[k]>300)]
flags['disagreement']=[k for k in ids if pred.loc[k].min()==0 and pred.loc[k].max()==1]
flags['all_wrong']=[k for k in ids if wrong.loc[k].all()]
for m in pred:
    flags[m+'_only']=list(ids[wrong[m]&wrong.sum(axis=1).eq(1)&pred.min(axis=1).ge(0)])
cases={}
for tag,keys in flags.items():
    cases[tag]=[dict(index=int(ids.get_loc(k))+1,id=k,text=texts[k],truth=truth[k],pred=pred.loc[k].to_dict()) for k in keys[:2]]
save('cases.json',cases,LOCAL)
save('error_counts.json',{k:len(v) for k,v in flags.items()})
db=sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True)
fail=[]
for meta,state,raw in db.execute("SELECT meta,state,body FROM attempts JOIN responses USING(key,n) WHERE state!='valid'"):
    m=json.loads(meta)
    fail.append(dict(index=int(ids.get_loc(m['id']))+1,prompt=m['prompt'],state=state,
                     content=json.loads(raw)['choices'][0]['message']['content'] if raw else None))
db.close()
save('first_attempt_failures.json' if recover else 'failures.json',fail,LOCAL)
save('sources.json',dict(baselines=sources,collection=complete,bootstrap=10000,seed=2026,rules=rules))
if __name__=='__main__':
    from .plots import render
    render(DST,summary,metrics,pairs,groups,agreement,api,perf)
    if recover:
        from .recover_results import plot
        plot(DST,summary)

