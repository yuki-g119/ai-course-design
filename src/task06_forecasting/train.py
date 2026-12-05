"""Formal monthly training: actual library models, explicit resumable Torch loop.

We call verified NeuralForecast class forward methods through its window dict
contract. This is a custom trainer, not a claim to use NF.fit defaults.
"""
import argparse,gc,json,time,traceback
import numpy as np
import torch
from .common import ROOT,RESULTS,save,sha
from .monthly import settings,development,seed,model_for,forward,predict
from .data import PrefixScaler,windows

def fit(dataset,name,params,tag,trial=None,deadline=None):
    cfg=settings();directory=ROOT/f'runs/task06_forecasting/monthly/{tag}/{dataset}/{name}';directory.mkdir(parents=True,exist_ok=True)
    result_path=directory/'result.json'
    if result_path.exists():return json.loads(result_path.read_text())
    seed(cfg['seed']);frame,split,source=development(dataset);end=len(frame)-cfg['validation_length']
    scaler=PrefixScaler.fit(frame.y.iloc[:end].to_numpy());length=params['input_size']
    x,y,bounds=windows(scaler.transform(frame.y.to_numpy()),length,12,length,end)
    assert max(b for a,b in bounds)==end
    x=torch.tensor(x,device='cuda');y=torch.tensor(y,device='cuda')
    vx=torch.tensor(scaler.transform(frame.y.iloc[end-length:end].to_numpy()),dtype=torch.float32,device='cuda')[None]
    truth=frame.y.iloc[end:end+12].to_numpy()
    model,kwargs=model_for(name,params);optimizer=torch.optim.AdamW(model.parameters(),lr=params['learning_rate'],weight_decay=cfg['weight_decay'],fused=True)
    snapshot={'dataset':dataset,'class':name,'course_name':cfg['course_names'][name],'parameters':params,'constructor':kwargs,
              'source_sha256':sha(source),'train_n':end,'validation_n':12,'available_windows':len(x),'config':cfg,
              'trainer':'custom Torch loop over actual NeuralForecast.forward; no NF.fit defaults','test_read_for_selection':False}
    if (directory/'config.json').exists():assert json.loads((directory/'config.json').read_text())==snapshot
    save(directory/'config.json',snapshot)
    best=float('inf');best_step=0;best_state=None;history=[];start_step=0;elapsed=0.;peaks=[0.,0.]
    resume=directory/'resume.pt'
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False);model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        for parameter,values in optimizer.state.items():
            if torch.is_tensor(values.get('step')):values['step']=values['step'].to(parameter.device)
        best,best_step,best_state=state['best'],state['best_step'],state['best_state'];history=state['history'];start_step=state['step'];elapsed=state['elapsed'];peaks=state['peaks']
        torch.set_rng_state(state['rng']);torch.cuda.set_rng_state_all(state['cuda_rng']);del state
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();started=time.perf_counter()
    for step in range(start_step,cfg['max_steps']):
        model.train();ids=torch.randint(len(x),(cfg['windows_batch_size'],),device='cuda')
        optimizer.zero_grad(set_to_none=True);loss=torch.nn.functional.l1_loss(forward(model,x[ids]),y[ids])
        if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True);optimizer.step()
        if (step+1)%cfg['validation_every']==0 or step+1==cfg['max_steps']:
            p=scaler.inverse(predict(model,vx).cpu().numpy()[0]);mae=float(np.abs(p-truth).mean())
            if not np.isfinite(mae):raise ValueError('Nonfinite validation MAE')
            if mae<best:
                best=mae;best_step=step+1;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            history.append({'step':step+1,'train_window_batch_mae_scaled':loss.item(),'validation_mae':mae})
            torch.cuda.synchronize();current_elapsed=elapsed+time.perf_counter()-started
            peaks=[max(peaks[0],torch.cuda.max_memory_allocated()/2**20),max(peaks[1],torch.cuda.max_memory_reserved()/2**20)]
            state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'best':best,'best_step':best_step,'best_state':best_state,
                   'history':history,'step':step+1,'elapsed':current_elapsed,'peaks':peaks,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
            torch.save(state,directory/'resume.tmp');(directory/'resume.tmp').replace(resume);del state
            save(directory/'progress.json',{'step':step+1,'max_steps':cfg['max_steps'],'best_validation_mae':best,'elapsed_seconds':current_elapsed})
            if trial is not None:
                trial.report(mae,step+1)
                if deadline is not None and time.monotonic()>deadline:
                    import optuna
                    trial.set_user_attr('stop_reason','wallclock_timeout');raise optuna.TrialPruned('Trial/study wallclock limit')
                if trial.should_prune():
                    import optuna
                    trial.set_user_attr('stop_reason','median_pruner');raise optuna.TrialPruned()
    torch.save({'model':best_state,'kwargs':kwargs,'scaler':scaler.__dict__,'params':params,'best_step':best_step},directory/'best.pt')
    result={**snapshot,'history':history,'validation_mae':best,'best_step':best_step,'completed_steps':cfg['max_steps'],
            'seconds':elapsed+time.perf_counter()-started,'peak_allocated_mib':peaks[0],'peak_reserved_mib':peaks[1],
            'timing_scope':'train, validation and checkpoint I/O; excludes initial loading/window preparation',
            'checkpoint':str((directory/'best.pt').relative_to(ROOT))}
    save(result_path,result);print('TRAIN COMPLETE',tag,dataset,name,best,result['seconds'],flush=True)
    del model,optimizer,x,y,vx;gc.collect();torch.cuda.empty_cache();return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset');parser.add_argument('--model');args=parser.parse_args()
    torch.set_num_threads(4);cfg=settings()
    for dataset in cfg['datasets']:
        if args.dataset and dataset!=args.dataset:continue
        for name in cfg['models']:
            if args.model and name!=args.model:continue
            try:fit(dataset,name,{'input_size':24,'learning_rate':.001,'hidden_size':64},'baseline')
            except Exception:
                save(ROOT/f'runs/task06_forecasting/monthly/baseline/{dataset}/{name}/failure.json',{'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()
