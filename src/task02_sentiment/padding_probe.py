"""Real train-text engineering throughput; no validation or final examples."""
import gc,time,torch,yaml
from .audit import ROOT,save
from .data import tokenizer_for,train_sample
from .models import build

def main():
    torch.set_num_threads(4);paths=yaml.safe_load((ROOT/'configs/paths.local.yaml').read_text(encoding='utf8'));results=[]
    for kind in ['gpt2','bert']:
        tok=tokenizer_for(kind);model=build(kind,tok,offline=True,attention='sdpa').cuda().train();model.config.use_cache=False
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5,fused=True)
        for dataset in (['sst2','imdb'] if kind=='gpt2' else ['imdb']):
            length=128 if dataset=='sst2' else 256
            rows=train_sample(ROOT/paths['task02']['processed_root']/f'{dataset}.jsonl',256)
            for alignment in [None,8]:
                batches=[]
                for start in range(0,256,16):
                    rs=rows[start:start+16]
                    b=tok([r['text'] for r in rs],padding=True,truncation=True,max_length=length,pad_to_multiple_of=alignment,return_tensors='pt')
                    batches.append({**{k:v.cuda() for k,v in b.items()},'labels':torch.tensor([r['label'] for r in rs],device='cuda')})
                def step(b):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.bfloat16):loss=model(**b).loss
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
                for b in batches[:2]:step(b)
                torch.cuda.synchronize();start=time.perf_counter()
                for b in batches:step(b)
                torch.cuda.synchronize();seconds=time.perf_counter()-start
                r={'model':kind,'dataset':dataset,'pad_to_multiple_of':alignment,'seconds':seconds,'samples_per_second':256/seconds,
                   'scope':'single short train-only trial; no quality conclusion; batches preloaded on GPU'}
                results.append(r);print(r,flush=True);save(ROOT/'results/task02_sentiment/smoke/padding_probe.json',results)
                del batches,b;gc.collect();torch.cuda.empty_cache()
        del model,optimizer;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
