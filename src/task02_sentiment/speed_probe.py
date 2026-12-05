"""Hardware throughput probe only, original weights, synthetic inputs."""
import gc,time
import torch
from .models import build
from .data import tokenizer_for
from .audit import ROOT,save

def main():
    torch.set_num_threads(4);results=[]
    for kind in ['bert','gpt2']:
        tok=tokenizer_for(kind)
        model=build(kind,tok,offline=True,attention='sdpa').cuda().train()
        model.config.use_cache=False
        for length in [128,256,512]:
            for micro in [16,8]:
                gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5,fused=True)
                record={'model':kind,'length':length,'micro':micro,'attention':'sdpa','checkpointing':False}
                try:
                    batch={'input_ids':torch.full((micro,length),100,device='cuda',dtype=torch.long),
                           'attention_mask':torch.ones(micro,length,device='cuda',dtype=torch.long),
                           'labels':torch.arange(micro,device='cuda')%2}
                    torch.cuda.synchronize();start=time.perf_counter()
                    for step in range(4):
                        optimizer.zero_grad(set_to_none=True)
                        with torch.autocast('cuda',dtype=torch.bfloat16):loss=model(**batch).loss
                        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
                        if step==0:torch.cuda.synchronize();start=time.perf_counter()
                    torch.cuda.synchronize()
                    record.update(status='passed',samples_per_second=3*micro/(time.perf_counter()-start),
                                  allocated_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                except torch.cuda.OutOfMemoryError:record['status']='oom'
                finally:
                    optimizer.zero_grad(set_to_none=True);del optimizer
                    if 'batch' in locals():del batch
                    if 'loss' in locals():del loss
                    gc.collect();torch.cuda.empty_cache()
                results.append(record);print(record,flush=True);save(ROOT/'results/task02_sentiment/smoke/speed_probe.json',results)
                if record['status']=='passed':break
        del model;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
