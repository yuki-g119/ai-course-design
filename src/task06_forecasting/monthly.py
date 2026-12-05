"""Shared monthly configuration and actual NeuralForecast forward adapters."""
import json,random
import numpy as np
import torch
import yaml
from .common import ROOT,RESULTS
from .audit import read_series
from .models import third_party_class

def settings():return yaml.safe_load((ROOT/'configs/task06_forecasting/monthly/formal.yaml').read_text())
def development(dataset):
    frame,path=read_series(dataset)
    split=json.loads((RESULTS/f'splits/{dataset}.json').read_text())
    return frame.iloc[:split['development_n']].copy(),split,path
def seed(value):
    random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed_all(value)
def constructor(name,params):
    hidden=params.get('hidden_size',64)
    specifics={
      'LSTM':{'encoder_n_layers':1,'encoder_hidden_size':hidden,'decoder_hidden_size':hidden,'decoder_layers':1,'recurrent':False},
      'NBEATS':{'stack_types':['identity','trend','seasonality'],'n_blocks':[1,1,1],'mlp_units':[[hidden,hidden]]*3},
      'NHITS':{'stack_types':['identity']*3,'n_blocks':[1]*3,'mlp_units':[[hidden,hidden]]*3,'n_pool_kernel_size':[2,2,1],'n_freq_downsample':[4,2,1]},
      'DLinear':{'moving_avg_window':7},
      'Autoformer':{'hidden_size':hidden,'n_head':4,'conv_hidden_size':hidden,'encoder_layers':1,'decoder_layers':1,'MovingAvg_window':7,'factor':3},
      'Informer':{'hidden_size':hidden,'n_head':4,'conv_hidden_size':hidden,'encoder_layers':1,'decoder_layers':1,'distil':False,'factor':3}}
    kwargs={'h':12,'input_size':params['input_size'],'scaler_type':'identity','random_seed':2026,**specifics[name]}
    return kwargs
def model_for(name,params):
    kwargs=constructor(name,params)
    return third_party_class(name)(**kwargs).cuda(),kwargs
def window_batch(x):
    if x.ndim==2:x=x.unsqueeze(-1)
    return {'insample_y':x,'insample_mask':torch.ones_like(x),'futr_exog':None,'hist_exog':None,'stat_exog':None}
def forward(model,x):
    out=model(window_batch(x))
    if out.ndim!=3 or out.shape[1:]!=(12,1):raise ValueError(f'Unexpected library output {out.shape}')
    return out[:,:,0]
def predict(model,x,seed_value=2026):
    model.eval()
    # Informer may sample sparse-attention keys even during eval.
    with torch.random.fork_rng(devices=[0]),torch.inference_mode():
        torch.manual_seed(seed_value);torch.cuda.manual_seed(seed_value)
        return forward(model,x)
