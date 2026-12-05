"""Stage 6.2 historical training, selection, full-history refit and sealed forecasts.

No independent-answer file is opened or enumerated by this module.
"""
import argparse, gc, json, time, subprocess, traceback
from dataclasses import asdict
import numpy as np
import pandas as pd
import torch
from .common import ROOT,save,sha
from .monthly import seed
from .data import PrefixScaler
from .electricity import (OUT,RUN,settings,historical,build,forward,tensors,gather,infer,recursive,
                          seasonal,seasonal_scale,require_sealed,rolling_batch_size)
from .evaluate import metrics

def gpu_sample():
    try:
        p=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,power.draw,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
        return p.stdout.strip()
    except Exception as e:return str(e)

def validation(model,frame,end,scaler,cfg):
    h=cfg['horizon'];stop=len(frame);errors=[];model.eval()
    for origin in range(end,stop-h+1,h):
        stamps=frame.ds.iloc[origin-cfg['input_size']:origin+h]
        p=infer(model,frame.y.iloc[:origin],stamps,scaler,cfg,frame.observed.iloc[:origin])
        valid=frame.observed.iloc[origin:origin+h].to_numpy(bool)
        errors.extend(np.abs(frame.y.iloc[origin:origin+h].to_numpy()[valid]-p[valid]).tolist())
    fixed=recursive(model,frame.y.iloc[:end],frame.ds.iloc[end],stop-end,scaler,cfg,frame.observed.iloc[:end])
    valid=frame.observed.iloc[end:].to_numpy(bool)
    fixed_mae=float(np.abs(frame.y.iloc[end:].to_numpy()[valid]-fixed[valid]).mean())
    return {'rolling_mae':float(np.mean(errors)),'fixed_mae':fixed_mae,'objective':float((np.mean(errors)+fixed_mae)/2)}

def fit(name,frame,end,cfg,tag,steps,validate=True,batch=None):
    directory=RUN/tag/name;directory.mkdir(parents=True,exist_ok=True);result_path=directory/'result.json'
    if result_path.exists():
        r=json.loads(result_path.read_text());assert sha(ROOT/r['checkpoint'])==r['checkpoint_sha256'];return r
    seed(cfg['seed']);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    scaler=PrefixScaler.fit(frame.y.iloc[:end]);model,kwargs=build(name,cfg)
    values,features,observed=tensors(frame,scaler);batch=batch or cfg['batch_by_model'][name]
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'],fused=True)
    start_step=0;history=[];best=float('inf');best_step=steps;best_state=None;elapsed=0.
    resume=directory/'resume.pt'
    if resume.exists():
        old=torch.load(resume,map_location='cpu',weights_only=False)
        assert old['config']==cfg and old['end']==end
        model.load_state_dict(old['model']);opt.load_state_dict(old['optimizer'])
        for state in opt.state.values():
            for key,value in state.items():
                if isinstance(value,torch.Tensor) and key!='step':state[key]=value.cuda()
        start_step=old['step'];history=old['history'];best=old['best'];best_step=old['best_step'];best_state=old['best_state'];elapsed=old['seconds']
        torch.set_rng_state(old['cpu_rng']);torch.cuda.set_rng_state(old['cuda_rng'])
    torch.cuda.synchronize();clock=time.perf_counter();allocated=reserved=0.
    for step in range(start_step+1,steps+1):
        model.train();origins=torch.randint(cfg['input_size'],end-cfg['horizon']+1,(batch,),device='cuda')
        x,y,e,o,mask=gather(values,features,observed,origins,cfg)
        opt.zero_grad(set_to_none=True);pred=forward(model,x,e,o)
        loss=(torch.abs(pred-y)*mask).sum()/mask.sum()
        if not torch.isfinite(loss):raise FloatingPointError(f'{tag}/{name} nonfinite step {step}')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True);opt.step()
        if step%cfg['validation_every']==0 or step==steps:
            val=validation(model,frame,end,scaler,cfg) if validate else {}
            objective=val.get('objective',float(loss.detach()))
            if not validate or objective<best:
                best=objective;best_step=step;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            torch.cuda.synchronize();seconds=elapsed+time.perf_counter()-clock
            allocated=max(allocated,torch.cuda.max_memory_allocated()/2**20);reserved=max(reserved,torch.cuda.max_memory_reserved()/2**20)
            history.append({'step':step,'sampled_train_mae_scaled':float(loss.detach()),'gradient_norm':float(norm),**val,'seconds':seconds,'gpu_sample':gpu_sample()})
            torch.save({'config':cfg,'end':end,'step':step,'model':model.state_dict(),'optimizer':opt.state_dict(),
                        'history':history,'best':best,'best_step':best_step,'best_state':best_state,'seconds':seconds,
                        'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()},resume)
            save(directory/'progress.json',{'name':name,'tag':tag,'step':step,'total_steps':steps,'latest':history[-1]})
            print(tag,name,step,history[-1],flush=True)
    torch.cuda.synchronize();seconds=elapsed+time.perf_counter()-clock
    checkpoint=directory/'model.pt';torch.save({'state_dict':best_state,'scaler':asdict(scaler),'config':cfg,'name':name},checkpoint)
    # Saved model is reloaded and compared on the same historical batch.
    model.load_state_dict(best_state);model.eval()
    probe_stamps=pd.date_range(frame.ds.iloc[end-1]-pd.Timedelta(hours=cfg['input_size']-1),periods=cfg['input_size']+cfg['horizon'],freq='h')
    before=infer(model,frame.y.iloc[:end],probe_stamps,scaler,cfg)
    state=torch.load(checkpoint,map_location='cpu',weights_only=True);model.load_state_dict(state['state_dict'])
    after=infer(model,frame.y.iloc[:end],probe_stamps,scaler,cfg);np.testing.assert_allclose(before,after,atol=1e-5)
    result={'class':name,'course_name':'TimeNet (implemented as TimesNet)' if name=='TimesNet' else name,
            'config':cfg,'constructor':kwargs,'training_rows':end,'scaler':asdict(scaler),'steps':steps,'best_step':best_step,
            'best_validation_objective':best if validate else None,'history':history,'seconds':seconds,
            'peak_allocated_mib':allocated,'peak_reserved_mib':reserved,'micro_batch':batch,'save_reload_equal':True,
            'checkpoint':checkpoint.relative_to(ROOT).as_posix(),'checkpoint_sha256':sha(checkpoint),
            'timing':'train/validation/checkpoint I/O incl sampled nvidia-smi; excludes initialization and tensor preparation',
            'missing_policy':'causal forward fill; observed mask retained; imputed targets excluded from loss/metrics; native forwards do not consume insample_mask',
            'source_sha256':sha(historical()[2])}
    save(result_path,result);del model,opt,values,features,observed;gc.collect();torch.cuda.empty_cache();return result

def probe(cfg,frame,end):
    path=OUT/'batch_probe.json'
    if path.exists():return json.loads(path.read_text())
    rows=[];choices={}
    scaler=PrefixScaler.fit(frame.y.iloc[:end])
    for name in cfg['models']:
        candidates=[]
        for batch in cfg['batch_candidates']:
            seed(cfg['seed']);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();model=None;opt=None
            try:
                model,_=build(name,cfg);values,features,observed=tensors(frame.iloc[:end],scaler)
                opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],fused=True)
                torch.cuda.synchronize();clock=time.perf_counter()
                for step in range(20):
                    origins=torch.randint(cfg['input_size'],end-cfg['horizon']+1,(batch,),device='cuda')
                    x,y,e,o,m=gather(values,features,observed,origins,cfg);opt.zero_grad(set_to_none=True)
                    loss=(torch.abs(forward(model,x,e,o)-y)*m).sum()/m.sum();loss.backward();opt.step()
                torch.cuda.synchronize();seconds=time.perf_counter()-clock
                row={'class':name,'batch':batch,'status':'passed','steps':20,'seconds':seconds,'windows_per_second':20*batch/seconds,
                     'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20,'gpu_sample':gpu_sample()}
                candidates.append(row)
            except torch.cuda.OutOfMemoryError:
                row={'class':name,'batch':batch,'status':'oom','traceback':traceback.format_exc()}
            rows.append(row);save(OUT/'batch_probe_progress.json',rows);print('PROBE',row,flush=True)
            del model,opt;gc.collect();torch.cuda.empty_cache()
        if not candidates:raise RuntimeError('No feasible batch '+name)
        choices[name]=max(candidates,key=lambda r:r['windows_per_second'])['batch']
    result={'purpose':'engineering_only_no_validation_or_answer_used','rows':rows,'batch_by_model':choices};save(path,result);return result

def load_model(record,cfg):
    assert sha(ROOT/record['checkpoint'])==record['checkpoint_sha256']
    state=torch.load(ROOT/record['checkpoint'],map_location='cpu',weights_only=True);model,_=build(record['class'],cfg);model.load_state_dict(state['state_dict']);model.eval()
    return model,PrefixScaler(**state['scaler'])

def backtest(name,frame,cutoff,cfg,record=None):
    folder=OUT/'historical'/name;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'metrics.json').exists():return json.loads((folder/'metrics.json').read_text())
    h=cfg['horizon'];scale=seasonal_scale(frame.y.iloc[:cutoff],frame.observed.iloc[:cutoff]);model=None
    if record:model,scaler=load_model(record,cfg)
    period=24 if name=='SeasonalNaive24' else 168
    rows=[];clock=time.perf_counter()
    # Batched rolling forward keeps the GPU busy; target tensors never enter forward.
    origins=list(range(cutoff,len(frame)-h+1,cfg['rolling_stride']))
    if model:
        values,features,observed=tensors(frame,scaler);predictions=[]
        # TimesNet selects FFT frequencies using a batch-mean spectrum. Combining
        # different chronological origins would let later-origin inputs influence
        # an earlier origin's selected frequencies. Enforce one origin per batch.
        batch=rolling_batch_size(name,cfg)
        for offset in range(0,len(origins),batch):
            ix=torch.tensor(origins[offset:offset+batch],device='cuda');x,_,e,o,_=gather(values,features,observed,ix,cfg)
            with torch.inference_mode(),torch.random.fork_rng(devices=[0]):
                torch.manual_seed(cfg['seed']);torch.cuda.manual_seed(cfg['seed']);p=forward(model,x,e,o).cpu().numpy()
            predictions.extend(scaler.inverse(p))
    else:predictions=[seasonal(frame.y.iloc[:origin],h,period) for origin in origins]
    for origin,p in zip(origins,predictions):
        for lead,value in enumerate(p,1):
            i=origin+lead-1;rows.append({'origin':str(frame.ds.iloc[origin]),'ds':str(frame.ds.iloc[i]),'lead':lead,'truth':float(frame.y.iloc[i]),'prediction':float(value),'observed':bool(frame.observed.iloc[i])})
    rolling=pd.DataFrame(rows);rolling.to_csv(folder/'rolling.csv',index=False)
    if model:torch.cuda.synchronize()
    rolling_seconds=time.perf_counter()-clock;clock=time.perf_counter()
    fixed=recursive(model,frame.y.iloc[:cutoff],frame.ds.iloc[cutoff],len(frame)-cutoff,scaler,cfg,frame.observed.iloc[:cutoff]) if model else seasonal(frame.y.iloc[:cutoff],len(frame)-cutoff,period)
    fixed_frame=pd.DataFrame({'origin':str(frame.ds.iloc[cutoff]),'ds':frame.ds.iloc[cutoff:].astype(str).to_numpy(),'lead':np.arange(1,len(fixed)+1),'truth':frame.y.iloc[cutoff:].to_numpy(),'prediction':fixed,'observed':frame.observed.iloc[cutoff:].to_numpy()})
    fixed_frame.to_csv(folder/'fixed.csv',index=False)
    if model:torch.cuda.synchronize()
    result={'class':name,'mase_period':168,'mase_scale':scale,'selection_backtest_not_independent_test':True,
            'timesnet_rolling_origin_batch':1 if name=='TimesNet' else None}
    for protocol,f,seconds in [('rolling',rolling,rolling_seconds),('fixed',fixed_frame,time.perf_counter()-clock)]:
        valid=f.observed.to_numpy(bool)
        result[protocol]={**metrics(f.truth.to_numpy()[valid],f.prediction.to_numpy()[valid],scale),'rows':len(f),'scored_rows':int(valid.sum()),'seconds':seconds,'sha256':sha(folder/f'{protocol}.csv')}
    result['selection_score']=(result['rolling']['mae']+result['fixed']['mae'])/2
    save(folder/'metrics.json',result);print('BACKTEST',result,flush=True)
    del model;gc.collect();torch.cuda.empty_cache();return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--step',choices=['probe','history','future','all'],default='history');args=parser.parse_args()
    if (OUT/'blind_read_started.json').exists():
        require_sealed();print('Blind read has started: training and selection are permanently disabled for this run.');return
    torch.set_num_threads(4);torch.set_float32_matmul_precision('high');torch.backends.cudnn.allow_tf32=True
    frame,split,source=historical();cfg=settings();probe_result=probe(cfg,frame,split['internal_train_n']);cfg['batch_by_model']=probe_result['batch_by_model']
    if args.step=='probe':return
    selection_path=OUT/'selection.json'
    if args.step in ['history','all'] and not selection_path.exists():
        records={}
        for name in cfg['models']:
            records[name]=fit(name,frame.iloc[:split['development_n']],split['internal_train_n'],cfg,'selection',cfg['max_steps'])
        # Best checkpoint selected internally, then refit on entire development prefix.
        refits={name:fit(name,frame.iloc[:split['development_n']],split['development_n'],cfg,'historical_refit',records[name]['best_step'],False) for name in cfg['models']}
        results=[backtest(name,frame,split['development_n'],cfg,refits.get(name)) for name in ['SeasonalNaive24','SeasonalNaive168']+cfg['models']]
        representative=min(results,key=lambda r:(r['selection_score'],r['class']))['class']
        selection={'config':cfg,'rule':'min equal-weight rolling/fixed original-scale MAE; deterministic name tie-break','representative':representative,
                   'results':results,'training':records,'historical_refits':refits,'source_sha256':sha(source),'answer_read':False}
        save(selection_path,selection);save(OUT/'selection_seal.json',{'selection_sha256':sha(selection_path)})
    if args.step=='history':return
    selection=json.loads(selection_path.read_text());assert sha(selection_path)==json.loads((OUT/'selection_seal.json').read_text())['selection_sha256']
    if (OUT/'future_manifest.json').exists():require_sealed();return
    entries=[];timestamps=pd.date_range(cfg['future_start'],cfg['future_end'],freq='h');assert len(timestamps)==4416
    for name in ['SeasonalNaive24','SeasonalNaive168']+cfg['models']:
        record=None
        if name in cfg['models']:
            record=fit(name,frame,len(frame),cfg,'final_refit',selection['training'][name]['best_step'],False)
            model,scaler=load_model(record,cfg);pred=recursive(model,frame.y,timestamps[0],4416,scaler,cfg,frame.observed);del model;gc.collect();torch.cuda.empty_cache()
        else:pred=seasonal(frame.y,4416,24 if name.endswith('24') else 168)
        assert np.isfinite(pred).all()
        path=ROOT/f'results/task06_forecasting/predictions/electricity_future_{name}.csv';path.parent.mkdir(parents=True,exist_ok=True)
        pd.DataFrame({'ds':timestamps,'prediction':pred}).to_csv(path,index=False)
        median=float(np.median(frame.y));bounds=[0.,float(frame.y.max()*5)]
        entry={'class':name,'representative':name==selection['representative'],'prediction':path.relative_to(ROOT).as_posix(),'prediction_sha256':sha(path),
               'rows':len(pred),'minimum':float(pred.min()),'maximum':float(pred.max()),'mean':float(pred.mean()),'std':float(pred.std()),
               'finite':True,'timestamp_exact':True,'timezone':None,'extreme_rule':'outside [0, 5 * historical maximum], flags only; no clipping',
               'extreme_count':int(((pred<bounds[0])|(pred>bounds[1])).sum()),'checkpoint':record['checkpoint'] if record else None,
               'checkpoint_sha256':record['checkpoint_sha256'] if record else None}
        entries.append(entry)
    manifest={'status':'predictions_sealed','config':cfg,'representative':selection['representative'],'selection_sha256':sha(selection_path),
              'source_sha256':sha(source),'entries':entries,'mase_scale':seasonal_scale(frame.y,frame.observed),'mase_period':168,'answer_read':False}
    save(OUT/'future_manifest.json',manifest);(OUT/'future_manifest.sha256').write_text(sha(OUT/'future_manifest.json'))
    require_sealed();print('FUTURE SEALED',selection['representative'],flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        save(OUT/'failure.json',{'traceback':traceback.format_exc()});raise
