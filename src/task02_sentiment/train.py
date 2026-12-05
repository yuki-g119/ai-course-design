"""Stage 3: original pretrained initialization; internal validation only."""
import argparse,gc,hashlib,json,math,random,time,traceback
from pathlib import Path
import numpy as np
import torch,yaml
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score,f1_score,classification_report
from .audit import ROOT,save
from .data import tokenizer_for
from .models import build

def load_development(path):
    groups={'train':[],'validation':[]}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['role'] in groups:groups[row['role']].append(row)
    assert not ({r['clean_hash'] for r in groups['train']} & {r['clean_hash'] for r in groups['validation']})
    assert all(r['label'] in (0,1) and 'unsup' not in r['source'] for rows in groups.values() for r in rows)
    return groups

def encode(rows,tokenizer,length,strategy='head'):
    if strategy=='head_tail':
        result=[]
        for row in rows:
            encoded=tokenizer(row['text'],add_special_tokens=True,truncation=False)
            if len(encoded['input_ids'])>length:
                encoded={key:values[:(length+1)//2]+values[-(length//2):] for key,values in encoded.items()}
            result.append({**encoded,'labels':row['label']})
        return result
    if strategy!='head':raise ValueError(strategy)
    result=[]
    for start in range(0,len(rows),512):
        subset=rows[start:start+512]
        batch=tokenizer([r['text'] for r in subset],truncation=True,max_length=length,padding=False)
        for i,row in enumerate(subset):result.append({**{k:v[i] for k,v in batch.items()},'labels':row['label']})
    return result

class PadBatch:
    def __init__(self,tokenizer):self.tokenizer=tokenizer
    def __call__(self,rows):
        batch=self.tokenizer.pad([{k:v for k,v in r.items() if k!='labels'} for r in rows],padding=True,return_tensors='pt')
        return {**batch,'labels':torch.tensor([r['labels'] for r in rows])}

def evaluate(model,loader):
    model.eval();truth=[];prediction=[]
    with torch.inference_mode():
        for batch in loader:
            labels=batch.pop('labels')
            logits=model(**{k:v.cuda(non_blocking=True) for k,v in batch.items()}).logits
            if not torch.isfinite(logits).all():raise ValueError('Nonfinite validation logits')
            truth.extend(labels.tolist());prediction.extend(logits.argmax(1).cpu().tolist())
    return {'accuracy':accuracy_score(truth,prediction),
            'macro_f1':f1_score(truth,prediction,labels=[0,1],average='macro',zero_division=0),
            'per_class':classification_report(truth,prediction,labels=[0,1],output_dict=True,zero_division=0)}

def run(exp,cfg,paths,fast=False):
    name=exp['id'];dest=ROOT/'runs/task02_sentiment'/cfg.get('stage','core')/name;dest.mkdir(parents=True,exist_ok=True)
    metrics=ROOT/'results/task02_sentiment/metrics';metrics.mkdir(parents=True,exist_ok=True)
    snapshot={**cfg,**exp,'initialization':'original_pretrained_not_smoke','selection':'internal_validation_macro_f1',
              'lr_rationale':'prespecified conservative starting point; no search performed'}
    if (metrics/f'{name}.json').exists():
        print(name,'already complete',flush=True);return
    if (dest/'config.json').exists() and json.loads((dest/'config.json').read_text())!=snapshot:raise ValueError('Config mismatch')
    save(dest/'config.json',snapshot)
    runtime={'micro_batch':16 if fast else cfg['micro_batch'],
             'accumulation':1 if fast else cfg['accumulation'],
             'attention':'sdpa' if fast else 'eager','checkpointing':not fast,'fused_adamw':fast}
    runtime.update(exp.get('runtime',{}))
    overrides_path=ROOT/'configs/task02_sentiment/runtime_overrides.yaml'
    if overrides_path.exists():
        runtime.update((yaml.safe_load(overrides_path.read_text()) or {}).get(name,{}))
    if fast:
        cfg={**cfg,**{k:runtime[k] for k in ['micro_batch','accumulation']}}
    save(dest/'runtime_config.json',runtime)
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cudnn.benchmark=False
    tokenizer=tokenizer_for(exp['model'])
    groups=load_development(ROOT/paths['task02']['processed_root']/f"{exp['dataset']}.jsonl")
    save(dest/'partition.json',{k:{'n':len(v),'id_sha256':hashlib.sha256('\n'.join(r['id'] for r in v).encode()).hexdigest()} for k,v in groups.items()})
    encoded={k:encode(v,tokenizer,exp['max_length'],exp.get('strategy','head')) for k,v in groups.items()}
    model=build(exp['model'],tokenizer,offline=True,attention=runtime['attention'],pooling=exp.get('pooling','last')).cuda()
    model.config.use_cache=False
    if runtime['checkpointing']:model.gradient_checkpointing_enable()
    decay=[];no_decay=[]
    for key,param in model.named_parameters():
        (no_decay if param.ndim<2 else decay).append(param)
    optimizer=torch.optim.AdamW([{'params':decay,'weight_decay':cfg['weight_decay']},{'params':no_decay,'weight_decay':0.}],lr=exp['learning_rate'],fused=fast)
    generator=torch.Generator().manual_seed(cfg['seed'])
    loader=DataLoader(encoded['train'],batch_size=cfg['micro_batch'],shuffle=True,generator=generator,collate_fn=PadBatch(tokenizer),num_workers=0,pin_memory=True)
    validation=DataLoader(encoded['validation'],batch_size=runtime.get('validation_micro_batch',cfg['micro_batch']),collate_fn=PadBatch(tokenizer),num_workers=0,pin_memory=True)
    steps=math.ceil(len(loader)/cfg['accumulation'])*cfg['epochs']
    scheduler=get_linear_schedule_with_warmup(optimizer,math.ceil(steps*cfg['warmup_ratio']),steps)
    history=[];best=-1.;best_epoch=0;start_epoch=0;elapsed=0.;previous_peak=0.;previous_reserved=0.
    resume=dest/'resume.pt'
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        history=state['history'];best=state['best'];best_epoch=state['best_epoch'];start_epoch=state['epoch'];elapsed=state['elapsed']
        generator.set_state(state['generator']);torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
        previous_peak=state['allocated_mib'];previous_reserved=state['reserved_mib'];del state
        if fast:
            for group in optimizer.param_groups:group['fused']=True;group['foreach']=False
            for parameter,state_values in optimizer.state.items():
                if torch.is_tensor(state_values.get('step')):
                    state_values['step']=state_values['step'].to(parameter.device)
    save(dest/f'execution_epoch_{start_epoch+1}.json',{'runtime':runtime,'resume_epoch':start_epoch,
         'notice':'microbatch/attention change may change numerical trajectory; effective batch remains 16',
         'interrupted_progress':json.loads((dest/'interrupted_for_speed.json').read_text()) if (dest/'interrupted_for_speed.json').exists() else None})
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
    for epoch in range(start_epoch,cfg['epochs']):
        model.train();optimizer.zero_grad(set_to_none=True);total_loss=torch.zeros((),device='cuda');seen=0;window_samples=0
        for index,batch in enumerate(loader):
            batch={k:v.cuda(non_blocking=True) for k,v in batch.items()};n=len(batch['labels'])
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=model(**batch).loss
            group_start=(index//cfg['accumulation'])*cfg['accumulation']*cfg['micro_batch']
            group_size=min(cfg['micro_batch']*cfg['accumulation'],len(encoded['train'])-group_start)
            (loss*(n/group_size)).backward();window_samples+=n;total_loss+=loss.detach()*n;seen+=n
            if (index+1)%cfg['accumulation']==0 or index+1==len(loader):
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['max_grad_norm'],error_if_nonfinite=True)
                optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True);window_samples=0
            if (index+1)%500==0:
                progress={'experiment':name,'epoch':epoch+1,'batch':index+1,'batches':len(loader),'loss_mean':total_loss.item()/seen,'elapsed_seconds':elapsed+time.perf_counter()-started}
                progress.update(allocated_mib=torch.cuda.memory_allocated()/2**20,reserved_mib=torch.cuda.memory_reserved()/2**20)
                save(dest/'progress.json',progress);print(json.dumps(progress),flush=True)
        torch.cuda.empty_cache()
        scores=evaluate(model,validation)
        torch.cuda.empty_cache()
        if not torch.isfinite(total_loss):raise ValueError('Nonfinite epoch loss')
        record={'epoch':epoch+1,'train_loss':total_loss.item()/seen,'validation':scores,'runtime':runtime}
        history.append(record)
        if scores['macro_f1']>best:
            best=scores['macro_f1'];best_epoch=epoch+1;model.save_pretrained(dest/'best');tokenizer.save_pretrained(dest/'best')
        torch.cuda.synchronize();allocated=max(previous_peak,torch.cuda.max_memory_allocated()/2**20);reserved=max(previous_reserved,torch.cuda.max_memory_reserved()/2**20)
        save(dest/'history.json',history);print(name,json.dumps(record),flush=True)
        state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'epoch':epoch+1,
               'history':history,'best':best,'best_epoch':best_epoch,'elapsed':elapsed+time.perf_counter()-started,
               'generator':generator.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
               'allocated_mib':allocated,'reserved_mib':reserved}
        torch.save(state,dest/'resume.tmp');(dest/'resume.tmp').replace(resume);del state
    best_record=history[best_epoch-1]
    summary={'experiment':name,'config':snapshot,'runtime':runtime,'history':history,'best_epoch':best_epoch,'best_validation':best_record['validation'],
             'seconds':elapsed+time.perf_counter()-started,'peak_allocated_mib':allocated,'peak_reserved_mib':reserved,
             'timing_scope':'training, validation and checkpoint I/O; excludes tokenization and initial model load',
             'final_evaluation_performed':False}
    save(metrics/f'{name}.json',summary);print('COMPLETE',name,json.dumps(summary),flush=True)
    del model,optimizer,scheduler;gc.collect();torch.cuda.empty_cache()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--only');parser.add_argument('--fast',action='store_true');parser.add_argument('--config',default='configs/task02_sentiment/core.yaml');args=parser.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 required')
    cfg=yaml.safe_load((ROOT/args.config).read_text())
    paths=yaml.safe_load((ROOT/'configs/paths.local.yaml').read_text(encoding='utf-8'))
    for exp in cfg['experiments']:
        if args.only and args.only!=exp['id']:continue
        try:run(exp,cfg,paths,fast=args.fast)
        except Exception:
            save(ROOT/f"runs/task02_sentiment/{cfg.get('stage','core')}/{exp['id']}/failure.json",{'traceback':traceback.format_exc(),'time':time.time()})
            raise
if __name__=='__main__':main()
