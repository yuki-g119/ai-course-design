"""Real loopback HTTP, original Task 02 reference pipeline and fixed validation data."""
import json
import time
from threading import Thread
import numpy as np
import requests
import torch
import uvicorn
import fastapi
from .service import verified
from ...data import tokenizer_for
from ...train import encode,PadBatch
from ..data import OUT,ROOT,sha
from ..sampling import select

URL='http://127.0.0.1:8765'


def require(cond,msg):
    if not cond:
        raise RuntimeError(msg)


def sample():
    path=ROOT/'数据/processed/task02_sentiment/imdb.jsonl'
    audit=json.loads((OUT/'manifests/stage02.json').read_bytes())
    require(sha(path.read_bytes())==audit['corpus_sha256'],'Corpus changed')
    with path.open(encoding='utf8') as f:
        rows=[r for line in f if (r:=json.loads(line))['role']=='validation']
    return select(rows,2026,32,'local-api-check')


@torch.inference_mode()
def reference(net,name,rows):
    tok=tokenizer_for(name,offline=True)
    enc=encode(rows,tok,512,'head')
    values=[]
    for i in range(0,len(rows),4):
        batch=PadBatch(tok)(enc[i:i+4])
        batch.pop('labels')
        logits=net(**{k:v.cuda() for k,v in batch.items()}).logits
        values.extend(logits.softmax(-1)[:,1].cpu().tolist())
    return np.array(values)


def checks(engine,http):
    rows=sample()
    texts=[r['text'] for r in rows]
    stats={'health':http.get(URL+'/health',timeout=5).json(),
           'settings':http.get(URL+'/models',timeout=5).json(),
           'torch':torch.__version__,'fastapi':fastapi.__version__,'uvicorn':uvicorn.__version__,
           'ids_sha256':sha(json.dumps([r['id'] for r in rows]).encode()),
           'n':len(rows),'warmup':5,'atol':1e-4,'checks':{},'bench':[]}
    bad=[('blank','predict/bert',{'text':'  '}),('empty','predict/gpt2',{'text':''}),
         ('type','predict/gpt2',{'text':3}),('extra','predict/bert',{'text':'ok','label':1}),
         ('unknown','predict/other',{'text':'ok'}),('oversize','predict/bert',{'text':'x'*50001}),
         ('zero_batch','batch/gpt2',{'texts':[]}),('big_batch','batch/bert',{'texts':['x']*17}),
         ('broken_json','predict/gpt2',None)]
    for tag,path,obj in bad:
        r=http.post(URL+'/'+path,json=obj,data=None if obj else b'{',
                    headers={'Content-Type':'application/json'},timeout=5)
        require(r.status_code==422,tag)
        stats['checks'][tag]=r.status_code

    for name,(tok,net) in engine.models.items():
        ref=reference(net,name,rows)
        def call(xs):
            single=len(xs)==1
            path='/predict/' if single else '/batch/'
            payload={'text':xs[0]} if single else {'texts':xs}
            r=http.post(URL+path+name,json=payload,timeout=30)
            r.raise_for_status()
            return [r.json()] if single else r.json()

        for size in [1,4,16]:
            batches=[texts[i:i+size] for i in range(0,len(texts),size)]
            replies=[v for xs in batches for v in call(xs)]
            probs=np.array([v['positive_probability'] for v in replies])
            delta=float(abs(probs-ref).max())
            require(len(replies)==64 and all(v['model']==name for v in replies),'order')
            require(np.array_equal(ref>=.5,[v['label'] for v in replies]) and delta<=1e-4,'prediction')
            lengths=np.array([len(x) for x in tok(texts,truncation=True,max_length=512)['input_ids']])
            slots=int(lengths.reshape(-1,size).max(axis=1).sum()*size)
            rec=dict(model=name,batch=size,matched=len(replies),max_abs_error=delta,
                     repeats=max(32,len(batches)),padding_fraction=1-float(lengths.sum())/slots,
                     padded_slots=slots,actual_tokens=int(lengths.sum()))
            for key,fn in [('direct',lambda xs:engine.predict(name,xs)),('http',call)]:
                for i in range(5):
                    fn(batches[i%len(batches)])
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                times=[]
                for i in range(rec['repeats']):
                    xs=batches[i%len(batches)]
                    t=time.perf_counter()
                    fn(xs)  # output conversion to CPU synchronizes the prediction
                    times.append(1000*(time.perf_counter()-t))
                rec[key]=dict(p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                              reviews_s=size*1000/float(np.mean(times)),times_ms=times,
                              peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                              peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            stats['bench'].append(rec)
            print(name,size,delta,rec['http']['reviews_s'],flush=True)
    return stats


def verify(engine,server):
    thread=Thread(target=server.run,daemon=True)
    thread.start()
    try:
        for _ in range(200):
            if server.started or not thread.is_alive():
                break
            time.sleep(.05)
        require(server.started,'Local server failed to start')
        with requests.Session() as http:
            http.trust_env=False
            stats=checks(engine,http)
    finally:
        server.should_exit=True
        thread.join(timeout=10)
    require(not thread.is_alive(),'Server did not exit')
    verified()
    path=OUT/'stage06'
    path.mkdir(exist_ok=True,parents=True)
    (path/'benchmark.json').write_text(json.dumps(stats,indent=2,allow_nan=False),encoding='utf8')
