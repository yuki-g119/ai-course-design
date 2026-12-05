"""Frozen monthly evaluation with rigorously separate rolling/fixed protocols."""
import gc,json,time
import numpy as np
import pandas as pd
import torch
from .common import ROOT,RESULTS,save,sha
from .audit import read_series
from .monthly import model_for,predict
from .data import PrefixScaler

def seasonal_naive(history,horizon,period=12):
    if len(history)<period:raise ValueError('Insufficient seasonal history')
    return np.resize(np.asarray(history[-period:],float),horizon)
def metrics(truth,prediction,scale):
    y=np.asarray(truth,float);p=np.asarray(prediction,float)
    if not len(y) or not np.isfinite(p).all():raise ValueError('Invalid predictions')
    e=np.abs(y-p)
    return {'mae':float(e.mean()),'rmse':float(np.sqrt(np.mean((y-p)**2))),
            'smape_percent':float(np.mean(2*e/np.maximum(np.abs(y)+np.abs(p),1e-8))*100),
            'mase':float(e.mean()/scale) if scale>0 else None}
def recursive_blocks(history,total,horizon,forecast):
    buffer=list(map(float,history));out=[]
    while len(out)<total:
        block=np.asarray(forecast(np.asarray(buffer),horizon),float)
        if len(block)!=horizon:raise ValueError('Forecast horizon mismatch')
        use=block[:min(horizon,total-len(out))];out.extend(use.tolist());buffer.extend(use.tolist())
    return np.array(out)

def main():
    torch.set_num_threads(4);folder=RESULTS/'monthly';manifest_path=folder/'frozen_manifest.json'
    assert sha(manifest_path)==(folder/'manifest.sha256').read_text().strip()
    manifest=json.loads(manifest_path.read_text());entries=list(manifest['entries'])
    for dataset in sorted({e['dataset'] for e in entries}):
        for name in ['Naive','SeasonalNaive']:entries.append({'dataset':dataset,'class':name,'variant':'statistical'})
    summaries=[]
    for entry in entries:
        dataset,name,variant=entry['dataset'],entry['class'],entry['variant'];out=folder/f'evaluation/{dataset}/{name}_{variant}';out.mkdir(parents=True,exist_ok=True)
        if (out/'metrics.json').exists():
            record=json.loads((out/'metrics.json').read_text());assert all(sha(out/f'{p}.csv')==record[p]['prediction_sha256'] for p in ['rolling','fixed']);summaries.append(record);continue
        frame,source=read_series(dataset);split=json.loads((RESULTS/f'splits/{dataset}.json').read_text());cutoff=split['development_n'];values=frame.y.to_numpy(float)
        scale=float(np.abs(values[12:cutoff]-values[:cutoff-12]).mean())
        neural=variant!='statistical';model=None
        if neural:
            assert sha(source)==entry['source_sha256'] and sha(ROOT/entry['checkpoint'])==entry['checkpoint_sha256']
            state=torch.load(ROOT/entry['checkpoint'],map_location='cpu',weights_only=True)
            model,_=model_for(name,entry['params']);model.load_state_dict(state['state_dict']);model.eval();scaler=PrefixScaler(**state['scaler']);length=entry['params']['input_size']
            del state
            assert scaler.fitted_rows==cutoff
            def forecast(history,h):
                x=torch.tensor(scaler.transform(history[-length:]),dtype=torch.float32,device='cuda')[None]
                return scaler.inverse(predict(model,x).cpu().numpy()[0])
        else:
            forecast=(lambda history,h:np.repeat(history[-1],h)) if name=='Naive' else seasonal_naive
        start=time.perf_counter();rows=[];origins=list(range(cutoff,len(frame)-12+1))
        for origin in origins:
            prediction=forecast(values[:origin],12)
            for lead,value in enumerate(prediction,1):rows.append({'origin':str(frame.ds.iloc[origin]),'ds':str(frame.ds.iloc[origin+lead-1]),'lead':lead,'truth':values[origin+lead-1],'prediction':value})
        if neural:torch.cuda.synchronize()
        rolling_seconds=time.perf_counter()-start
        rolling=pd.DataFrame(rows);rolling.to_csv(out/'rolling.csv',index=False)
        start=time.perf_counter();fixed=recursive_blocks(values[:cutoff],len(frame)-cutoff,12,forecast)
        if neural:torch.cuda.synchronize()
        fixed_seconds=time.perf_counter()-start
        fixed_frame=pd.DataFrame({'origin':str(frame.ds.iloc[cutoff]),'ds':frame.ds.iloc[cutoff:].astype(str).to_numpy(),
                                  'lead':np.arange(1,len(fixed)+1),'truth':values[cutoff:],'prediction':fixed})
        fixed_frame.to_csv(out/'fixed.csv',index=False)
        record={'dataset':dataset,'class':name,'course_name':entry.get('course_name',name),'variant':variant,'mase_scale':scale,'source_sha256':sha(source),'frozen_manifest_sha256':sha(manifest_path)}
        for protocol,table,seconds in [('rolling',rolling,rolling_seconds),('fixed',fixed_frame,fixed_seconds)]:
            # Re-read the saved file, independent of live prediction arrays.
            saved=pd.read_csv(out/f'{protocol}.csv');scores=metrics(saved.truth,saved.prediction,scale)
            assert saved.ds.notna().all() and pd.to_datetime(saved.ds).min()>=frame.ds.iloc[cutoff]
            if protocol=='fixed':assert len(saved)==len(frame)-cutoff and saved.ds.is_unique
            else:assert len(saved)==len(origins)*12 and saved.groupby('origin').size().eq(12).all()
            record[protocol]={**scores,'pairs':len(saved),'origins':saved.origin.nunique(),'seconds':seconds,'prediction_sha256':sha(out/f'{protocol}.csv'),
                'by_lead':{str(int(h)):metrics(g.truth,g.prediction,scale) for h,g in saved.groupby('lead')}}
        save(out/'metrics.json',record);summaries.append(record);print('EVALUATED',dataset,name,variant,flush=True)
        if model is not None:del model
        gc.collect();torch.cuda.empty_cache()
    save(folder/'evaluation_summary.json',summaries)
if __name__=='__main__':
    import sys
    if '--electricity-blind' in sys.argv:
        from .blind_electricity import main as blind_main
        blind_main()
    else:main()
