"""Actual NeuralForecast interface checks, two optimizer steps per model."""
import gc,inspect,time,traceback
import numpy as np
import pandas as pd
import torch
from neuralforecast import NeuralForecast
from .common import ROOT,RESULTS,config,save
from .audit import read_series
from .data import PrefixScaler,causal_hourly,calendar_features
from .models import third_party_class

SMALL={
    'LSTM':{'encoder_n_layers':1,'encoder_hidden_size':16,'decoder_hidden_size':16,'decoder_layers':1},
    'NBEATS':{'stack_types':['identity'],'n_blocks':[1],'mlp_units':[[32,32]]},
    'NHITS':{'stack_types':['identity'],'n_blocks':[1],'mlp_units':[[32,32]],'n_pool_kernel_size':[2],'n_freq_downsample':[1]},
    'DLinear':{'moving_avg_window':7},
    'Autoformer':{'hidden_size':16,'n_head':2,'conv_hidden_size':32,'encoder_layers':1,'decoder_layers':1,'MovingAvg_window':7,'factor':1},
    'Informer':{'hidden_size':16,'n_head':2,'conv_hidden_size':32,'encoder_layers':1,'decoder_layers':1,'distil':False,'factor':1},
    'TimesNet':{'hidden_size':16,'conv_hidden_size':16,'top_k':2,'num_kernels':2,'encoder_layers':1}}

def main():
    torch.set_num_threads(4);settings=config('smoke');results={}
    cases=[('air_passengers',n) for n in SMALL]+[('electricity','Informer'),('electricity','TimesNet')]
    for dataset,name in cases:
        key=dataset+'_'+name;frame,_=read_series(dataset)
        hourly=dataset=='electricity'
        if hourly:frame=causal_hourly(frame)
        split=__import__('json').loads((RESULTS/f'splits/{dataset}.json').read_text());end=split['train_end_exclusive']
        horizon=24 if hourly else settings['interface_horizon'];length=168 if hourly else settings['interface_input']
        tail=720 if hourly else 96
        training=frame.iloc[max(0,end-tail):end].copy();scaler=PrefixScaler.fit(training.y.to_numpy());training['y']=scaler.transform(training.y)
        training['unique_id']=dataset
        kwargs={'h':horizon,'input_size':length,'max_steps':settings['interface_steps'],'val_check_steps':1,
                'batch_size':1,'windows_batch_size':8,'inference_windows_batch_size':8,'scaler_type':'identity',
                'random_seed':settings['seed'],'learning_rate':.001,'accelerator':'gpu','devices':1,'precision':'32-true',
                'logger':False,'enable_checkpointing':False,'enable_model_summary':False,'enable_progress_bar':False,**SMALL[name]}
        future=None
        if hourly:
            columns=['hour_sin','hour_cos','weekday_sin','weekday_cos','month_sin','month_cos']
            for i,c in enumerate(columns):training[c]=calendar_features(training.ds)[:,i]
            future=pd.DataFrame({'unique_id':dataset,'ds':frame.ds.iloc[end:end+horizon].to_numpy()})
            features=calendar_features(future.ds)
            for i,c in enumerate(columns):future[c]=features[:,i]
            kwargs['futr_exog_list']=columns
        cls=third_party_class(name);signature=inspect.signature(cls)
        trainer_keys={'accelerator','devices','precision','logger','enable_checkpointing','enable_model_summary','enable_progress_bar'}
        assert all(k in signature.parameters or k in trainer_keys for k in kwargs)
        result={'purpose':'interface_only_not_formal_results','class':name,'dataset':dataset,'parameters':kwargs,
                'train_rows':len(training),'last_train_time':str(training.ds.max()),'target_values_from_validation_or_test_used':False}
        try:
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
            nf=NeuralForecast(models=[cls(**kwargs)],freq='h' if hourly else 'MS');nf.fit(df=training,val_size=0)
            torch.cuda.synchronize();result['fit_seconds']=time.perf_counter()-start
            start=time.perf_counter();prediction=nf.predict(futr_df=future);torch.cuda.synchronize();result['predict_seconds']=time.perf_counter()-start
            assert len(prediction)==horizon and prediction.ds.tolist()==frame.ds.iloc[end:end+horizon].tolist()
            assert np.isfinite(prediction[name].to_numpy()).all()
            directory=ROOT/f'runs/task06_forecasting/interface/{key}'
            nf.save(path=str(directory),overwrite=True,save_dataset=True)
            restored=NeuralForecast.load(path=str(directory));again=restored.predict(futr_df=future)
            np.testing.assert_allclose(prediction[name].to_numpy(),again[name].to_numpy(),rtol=1e-5,atol=1e-5)
            result.update(status='passed',save_reload_equal=True,prediction_rows=len(prediction),
                          allocated_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            prediction[name]=scaler.inverse(prediction[name].to_numpy());out=RESULTS/f'predictions/interface_{key}.csv';out.parent.mkdir(parents=True,exist_ok=True);prediction.to_csv(out,index=False)
            del restored,nf;gc.collect();torch.cuda.empty_cache()
        except Exception:
            result.update(status='failed',traceback=traceback.format_exc());print(result['traceback'],flush=True)
            gc.collect();torch.cuda.empty_cache()
        results[key]=result;save(RESULTS/'metrics/interface_smoke.json',results);print('INTERFACE',key,result['status'],flush=True)
    if any(r['status']!='passed' for r in results.values()):raise RuntimeError('Some interface probes failed; see saved tracebacks')
if __name__=='__main__':main()
