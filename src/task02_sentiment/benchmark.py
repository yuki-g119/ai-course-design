"""Frozen models: CUDA-event forward and synchronized tokenization-to-CPU latency."""
import gc,time,pickle
import numpy as np
import torch
from .audit import ROOT,save
from .freeze import FINAL,load_manifest
from .data import tokenizer_for,train_sample
from .models import build
from .train import encode

def main():
    torch.set_num_threads(4);manifest=load_manifest();results=[]
    for entry in manifest['entries']:
        if entry['model']=='tfidf_lr':
            rows=train_sample(ROOT/manifest['processed_root']/f"{entry['dataset']}.jsonl",16)
            with (ROOT/entry['checkpoint']).open('rb') as f:model=pickle.load(f)
            for batch_size in [1,16]:
                texts=[r['text'] for r in rows[:batch_size]]
                for _ in range(3):model.predict_proba(texts)
                times=[]
                for _ in range(20):
                    start=time.perf_counter();model.predict_proba(texts);times.append((time.perf_counter()-start)*1000)
                results.append({'id':entry['id'],'device':'cpu','batch':batch_size,'precision':'sklearn default',
                    'e2e_median_ms':float(np.median(times)),'samples_per_second':float(batch_size*1000/np.mean(times)),
                    'warmup':3,'e2e_repeats':20,'boundary':'TF-IDF transform and logistic probability; excludes disk'})
            save(FINAL/'benchmark.json',results);del model
            continue
        tok=tokenizer_for(entry['model']);length=entry['length']
        rows=train_sample(ROOT/manifest['processed_root']/f"{entry['dataset']}.jsonl",16)
        model=build(entry['model'],tok,offline=True,checkpoint=ROOT/entry['checkpoint'],pooling=entry['pooling'],attention='sdpa').cuda().eval()
        for precision in ['fp32','bf16']:
            for batch_size in [1,16]:
                subset=rows[:batch_size]
                def cpu_batch():
                    encoded=encode(subset,tok,length,entry['strategy'])
                    return tok.pad([{k:v for k,v in r.items() if k!='labels'} for r in encoded],padding='max_length',max_length=length,return_tensors='pt')
                batch={k:v.cuda() for k,v in cpu_batch().items()}
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=precision=='bf16'):
                    for _ in range(10):model(**batch)
                    torch.cuda.synchronize();timings=[]
                    for _ in range(30):
                        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        start.record();model(**batch);end.record();end.synchronize();timings.append(start.elapsed_time(end))
                    end_to_end=[]
                    for _ in range(10):
                        torch.cuda.synchronize();start=time.perf_counter()
                        b={k:v.cuda() for k,v in cpu_batch().items()};model(**b).logits.softmax(-1).cpu();torch.cuda.synchronize()
                        end_to_end.append((time.perf_counter()-start)*1000)
                r={'id':entry['id'],'length':length,'batch':batch_size,'precision':precision,'warmup':10,'gpu_repeats':30,'e2e_repeats':10,
                   'gpu_median_ms':float(np.median(timings)),'gpu_p95_ms':float(np.percentile(timings,95)),
                   'gpu_samples_per_second':float(batch_size*1000/np.mean(timings)),
                   'e2e_median_ms':float(np.median(end_to_end)),
                   'boundary':'GPU inputs resident; forward only. E2E includes encode/truncate/pad, H2D, forward, softmax and D2H; excludes disk I/O',
                   'padding':'static to stated length','attention':'sdpa','gpu':torch.cuda.get_device_name(0)}
                results.append(r);save(FINAL/'benchmark.json',results);print('BENCHMARK',entry['id'],precision,batch_size,flush=True)
        del model,batch;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
