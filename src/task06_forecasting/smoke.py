"""Five-step smoke checks; no test-set or answer-workbook scoring."""
import csv,gc,time,json
import numpy as np
import pandas as pd
import torch
from .common import ROOT,RESULTS,paths,config,save,sha
from .audit import read_series
from .data import causal_hourly,PrefixScaler,windows,forecast_block,calendar_features
from .models import DLinearSmoke,Naive

def scores(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float);diff=y-p
    return {'mae':float(np.abs(diff).mean()),'rmse':float(np.sqrt((diff**2).mean())),
            'mape_percent':float(np.mean(np.abs(diff)/np.maximum(np.abs(y),1e-8))*100),
            'smape_percent':float(np.mean(2*np.abs(diff)/np.maximum(np.abs(y)+np.abs(p),1e-8))*100)}

def main():
    torch.set_num_threads(4);cfg=config('smoke');torch.manual_seed(cfg['seed']);rng=np.random.default_rng(cfg['seed'])
    summary={};processed=ROOT/paths()['processed_root'];processed.mkdir(parents=True,exist_ok=True)
    for key in paths()['datasets']:
        raw,path=read_series(key);before=sha(path);hourly=key=='electricity';frame=causal_hourly(raw) if hourly else raw.assign(observed=True)
        split=json.loads((RESULTS/f'splits/{key}.json').read_text());end=split['train_end_exclusive'];origin=end
        length=split['input_size'];horizon=split['horizon'];values=frame.y.to_numpy(float)
        # Model fitting is intentionally bounded to a recent tail for hourly smoke only.
        label_start=max(length,end-cfg['electricity_train_tail']) if hourly else length
        scaler=PrefixScaler.fit(values[:end]);scaled=scaler.transform(values)
        x,y,bounds=windows(scaled,length,horizon,label_start,end)
        assert all(a>=label_start and b<=end for a,b in bounds)
        assert frame.ds.iloc[end-1]<frame.ds.iloc[origin]
        calendar=calendar_features(frame.ds)
        assert np.isfinite(calendar).all()
        frame.to_csv(processed/f'{key}_causal.csv',index=False)
        model=DLinearSmoke(length,horizon).cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'])
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter();losses=[]
        model.train()
        for step in range(cfg['steps']):
            ids=rng.choice(len(x),min(cfg['batch_size'],len(x)),replace=False)
            xb=torch.tensor(x[ids],device='cuda');yb=torch.tensor(y[ids],device='cuda')
            optimizer.zero_grad(set_to_none=True);loss=torch.nn.functional.mse_loss(model(xb),yb)
            if not torch.isfinite(loss):raise ValueError('Nonfinite smoke loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step();losses.append(loss.item())
        torch.cuda.synchronize();train_seconds=time.perf_counter()-start
        peak={'allocated_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_mib':torch.cuda.max_memory_reserved()/2**20}
        model.eval();start=time.perf_counter();pred=forecast_block(values[:origin],model,length,horizon,scaler);torch.cuda.synchronize();inference_seconds=time.perf_counter()-start
        saved=ROOT/f'runs/task06_forecasting/smoke/{key}.pt';saved.parent.mkdir(parents=True,exist_ok=True)
        torch.save({'model':model.state_dict(),'input_size':length,'horizon':horizon,'scaler':scaler.__dict__},saved)
        restored=DLinearSmoke(length,horizon).cuda();restored.load_state_dict(torch.load(saved,weights_only=True)['model']);restored.eval()
        again=forecast_block(values[:origin],restored,length,horizon,scaler);np.testing.assert_allclose(pred,again,rtol=1e-6,atol=1e-6)
        truth=values[origin:origin+horizon];observed=frame.observed.iloc[origin:origin+horizon].to_numpy(bool)
        output=RESULTS/f'predictions/smoke_{key}.csv';output.parent.mkdir(parents=True,exist_ok=True)
        pd.DataFrame({'ds':frame.ds.iloc[origin:origin+horizon].astype(str).to_numpy(),'truth':truth,
            'observed':observed,'naive':Naive().predict(values[:origin],horizon),'dlinear_smoke':pred}).to_csv(output,index=False)
        reread=pd.read_csv(output);assert pd.to_datetime(reread.ds).tolist()==frame.ds.iloc[origin:origin+horizon].tolist()
        metrics={name:scores(reread.loc[observed,'truth'],reread.loc[observed,name]) for name in ['naive','dlinear_smoke']}
        assert sha(path)==before
        summary[key]={'purpose':cfg['purpose'],'input_size':length,'horizon':horizon,'training_steps':cfg['steps'],
            'scaler':scaler.__dict__,'training_label_bounds_exclusive':[label_start,end],'training_windows':len(x),
            'smoke_train_tail_only':hourly,'forecast_origin':str(frame.ds.iloc[origin]),'last_train_time':str(frame.ds.iloc[end-1]),
            'observed_scored_points':int(observed.sum()),'imputed_truth_not_scored':int((~observed).sum()),
            'train_seconds':train_seconds,'inference_seconds':inference_seconds,'peak_memory':peak,'losses':losses,
            'metrics_recomputed_from_saved_predictions':metrics,'save_reload_equal':True,'original_hash_unchanged':True,
            'calendar_features_built':6,'calendar_features_used_by_univariate_smoke_model':False,'test_scored':False}
        save(RESULTS/'metrics/smoke.json',summary);print(key,summary[key],flush=True)
        del model,restored,optimizer,xb,yb,loss;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
