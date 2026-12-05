"""Engineering probes only. No accuracy, no final/validation evaluation."""
import gc,json,time,traceback
import torch,yaml
from .audit import ROOT,save
from .data import tokenizer_for,train_sample,DynamicCollator
from .models import build,last_positions

def to_device(batch): return {k:v.cuda() for k,v in batch.items()}
def main():
    config=yaml.safe_load((ROOT/'configs/task02_sentiment/smoke.yaml').read_text())
    if config['precision']!='bf16' or not torch.cuda.is_bf16_supported():
        raise ValueError('This validated probe requires native BF16 support')
    paths=yaml.safe_load((ROOT/'configs/paths.local.yaml').read_text(encoding='utf-8'))
    out=ROOT/'results/task02_sentiment/smoke';out.mkdir(parents=True,exist_ok=True)
    report={'purpose':config['purpose'],'gpu':torch.cuda.get_device_name(0),
            'total_memory_mib':torch.cuda.get_device_properties(0).total_memory/2**20,
            'config':config,'models':{}}
    for kind in ['bert','gpt2']:
        torch.manual_seed(config['seed'])
        info={'checks':{},'probes':[]};report['models'][kind]=info
        try:
            tok=tokenizer_for(kind)
            print('Loading pretrained',kind,flush=True)
            model=build(kind,tok).cuda()
            samples={d:train_sample(ROOT/paths['task02']['processed_root']/f'{d}.jsonl',32) for d in ['sst2','imdb']}
            # Numerical equivalence uses FP32 eval and a defined tolerance.
            model.eval();texts=[samples['sst2'][0]['text'],samples['imdb'][0]['text']]
            def infer(ts,length=None):
                b=tok(ts,padding='max_length' if length else True,max_length=length or 256,
                      truncation=True,return_tensors='pt')
                with torch.inference_mode(): return model(**to_device(dict(b))).logits.cpu()
            for mode in (['last','mean'] if kind=='gpt2' else ['pooled']):
                if kind=='gpt2':model.config.sentiment_pooling=mode
                single=infer(texts[:1]);batch=infer(texts)[:1];padded=infer(texts[:1],128)
                delta=max((single-batch).abs().max().item(),(single-padded).abs().max().item())
                torch.testing.assert_close(single,batch,atol=2e-4,rtol=2e-4)
                torch.testing.assert_close(single,padded,atol=2e-4,rtol=2e-4)
                info['checks'][mode+'_padding_max_abs_delta']=delta
            if kind=='gpt2':model.config.sentiment_pooling='last'
            directory=ROOT/'runs/task02_sentiment/smoke'/kind
            model.save_pretrained(directory);tok.save_pretrained(directory)
            before=infer(texts[:1]);del model;gc.collect();torch.cuda.empty_cache()
            model=build(kind,tok,offline=True,checkpoint=directory).cuda().eval()
            after=infer(texts[:1]);torch.testing.assert_close(before,after,atol=1e-6,rtol=1e-6)
            info['checks']['save_reload']=True
            model.gradient_checkpointing_enable()
            model.config.use_cache=False
            for length in config['lengths']:
                dataset='sst2' if length==128 else 'imdb'
                # Repeat TRAIN text to fill the entire budget: upper-bound length stress,
                # not additional labelled examples and not a model-quality experiment.
                stress=[dict(r,text=(r['text']+' ')*(length+1)) for r in samples[dataset]]
                for micro in config['micro_batches']:
                    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5)
                    scaler=torch.amp.GradScaler('cuda',enabled=False);model.train()
                    record={'dataset':dataset,'length':length,'micro_batch':micro,
                            'precision':'bf16','checkpointing':True,'stress_full_length':True}
                    try:
                        batch=to_device(DynamicCollator(tok,length)(stress[:micro]))
                        assert batch['input_ids'].shape==(micro,length)
                        torch.cuda.synchronize();start=time.perf_counter()
                        for step in range(config['steps_per_probe']):
                            optimizer.zero_grad(set_to_none=True)
                            with torch.autocast('cuda',dtype=torch.bfloat16):loss=model(**batch).loss
                            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                            scaler.scale(loss).backward();scaler.unscale_(optimizer)
                            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('Nonfinite gradients')
                            scaler.step(optimizer);scaler.update()
                        torch.cuda.synchronize()
                        record.update(status='passed',seconds=time.perf_counter()-start,
                                      allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                                      reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                    except torch.cuda.OutOfMemoryError:
                        record['status']='oom'
                    finally:
                        optimizer.zero_grad(set_to_none=True)
                        del optimizer
                        if 'batch' in locals():del batch
                        if 'loss' in locals():del loss
                        gc.collect();torch.cuda.empty_cache()
                    info['probes'].append(record);save(out/'results.json',report)
                    print(kind,record,flush=True)
            # One accumulated update on unmodified train texts per dataset.
            info['real_text_updates']=[]
            for dataset in ['sst2','imdb']:
                length=128 if dataset=='sst2' else 512
                optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5)
                optimizer.zero_grad(set_to_none=True)
                for offset in range(0,16,4):
                    batch=to_device(DynamicCollator(tok,length)(samples[dataset][offset:offset+4]))
                    with torch.autocast('cuda',dtype=torch.bfloat16):loss=model(**batch).loss/4
                    assert torch.isfinite(loss)
                    loss.backward()
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
                optimizer.step();optimizer.zero_grad(set_to_none=True)
                info['real_text_updates'].append({'dataset':dataset,'micro_batch':4,'accumulation':4,
                    'effective_batch':16,'status':'passed','sample_ids':[r['id'] for r in samples[dataset][:16]]})
                del optimizer,batch,loss;gc.collect();torch.cuda.empty_cache()
            del model;gc.collect();torch.cuda.empty_cache()
        except Exception:
            info['error']=traceback.format_exc();print(info['error'],flush=True)
        save(out/'results.json',report)
if __name__=='__main__':main()
