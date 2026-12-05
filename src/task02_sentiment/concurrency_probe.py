"""Compare identical synthetic work sequentially vs two CUDA streams.

Engineering-only; no held-out data, no experiment-quality scores.
"""
import time,concurrent.futures
import torch
from .data import tokenizer_for
from .models import build
from .audit import ROOT,save

def main():
    torch.set_num_threads(2);jobs=[]
    for kind,length in [('gpt2',128),('bert',256)]:
        model=build(kind,tokenizer_for(kind),offline=True,attention='sdpa').cuda().train()
        model.config.use_cache=False
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5,fused=True)
        batch={'input_ids':torch.full((16,length),100,device='cuda',dtype=torch.long),
               'attention_mask':torch.ones(16,length,device='cuda',dtype=torch.long),
               'labels':torch.arange(16,device='cuda')%2}
        jobs.append((model,optimizer,batch,torch.cuda.Stream()))
    def work(job,steps):
        model,optimizer,batch,stream=job
        with torch.cuda.stream(stream):
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):loss=model(**batch).loss
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
        stream.synchronize()
    try:
        for job in jobs:work(job,2)
        torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        for job in jobs:work(job,12)
        sequential=time.perf_counter()-start
        start=time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(2) as executor:
            list(executor.map(lambda job:work(job,12),jobs))
        parallel=time.perf_counter()-start
        result={'sequential_seconds':sequential,'parallel_seconds':parallel,'speedup':sequential/parallel,
                'allocated_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_mib':torch.cuda.max_memory_reserved()/2**20,
                'scope':'same process, two streams; synthetic full-length batch16; process-level gains not guaranteed'}
    except torch.cuda.OutOfMemoryError:result={'status':'oom','decision':'do not use concurrent formal jobs'}
    save(ROOT/'results/task02_sentiment/smoke/concurrency_probe.json',result);print(result,flush=True)
if __name__=='__main__':main()
