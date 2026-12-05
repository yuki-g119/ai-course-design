"""Hourly adapters. This module never locates or opens independent answers."""
import json
import numpy as np
import pandas as pd
import torch
import yaml
from .common import ROOT, RESULTS, sha
from .audit import read_series
from .data import causal_hourly, calendar_features, PrefixScaler
from .models import third_party_class

OUT=RESULTS/'electricity'
RUN=ROOT/'runs/task06_forecasting/electricity'
CAL=['hour_sin','hour_cos','weekday_sin','weekday_cos','month_sin','month_cos']

def settings():
    return yaml.safe_load((ROOT/'configs/task06_forecasting/electricity/formal.yaml').read_text(encoding='utf8'))

def historical():
    raw,path=read_series('electricity')
    expected=json.loads((RESULTS/'audit/original_hashes.json').read_text(encoding='utf8'))
    # Audit layout is checked without opening any answer workbook.
    audited=json.loads((RESULTS/'audit/data_audit.json').read_text(encoding='utf8'))['electricity']['sha256']
    if sha(path)!=audited:raise ValueError('Historical source changed')
    frame=causal_hourly(raw)
    split=json.loads((RESULTS/'splits/electricity.json').read_text())
    assert len(frame)==split['n'] and str(frame.ds.iloc[split['development_n']])==split['test_first']
    assert frame.ds.iloc[0]==pd.Timestamp('2004-05-01 01:00')
    return frame,split,path

def build(name,cfg):
    kw={'h':cfg['horizon'],'input_size':cfg['input_size'],'scaler_type':'identity','random_seed':cfg['seed']}
    if name=='DLinear':kw['moving_avg_window']=25
    elif name=='Informer':kw.update(hidden_size=cfg['hidden_size'],n_head=4,conv_hidden_size=64,encoder_layers=1,decoder_layers=1,distil=False,factor=3,futr_exog_list=CAL)
    elif name=='TimesNet':kw.update(hidden_size=cfg['hidden_size'],conv_hidden_size=32,encoder_layers=1,top_k=3,num_kernels=3,futr_exog_list=CAL)
    else:raise ValueError(name)
    return third_party_class(name)(**kw).cuda(),kw

def forward(model,x,exog,observed):
    b={'insample_y':x.unsqueeze(-1),'insample_mask':observed.unsqueeze(-1),
       'futr_exog':exog if model.futr_exog_size else None,'hist_exog':None,'stat_exog':None}
    return model(b)[:,:,0]

def tensors(frame,scaler):
    return (torch.tensor(scaler.transform(frame.y),dtype=torch.float32,device='cuda'),
            torch.tensor(calendar_features(frame.ds),device='cuda'),
            torch.tensor(frame.observed.to_numpy(float),dtype=torch.float32,device='cuda'))

def gather(values,features,observed,origins,cfg):
    length,h=cfg['input_size'],cfg['horizon']
    ix=origins[:,None]+torch.arange(-length,0,device='cuda')
    iy=origins[:,None]+torch.arange(h,device='cuda')
    ie=origins[:,None]+torch.arange(-length,h,device='cuda')
    return values[ix],values[iy],features[ie],observed[ix],observed[iy]

def infer(model,history,stamps,scaler,cfg,observed=None):
    length=cfg['input_size']
    x=torch.tensor(scaler.transform(np.asarray(history)[-length:]),dtype=torch.float32,device='cuda')[None]
    e=torch.tensor(calendar_features(stamps),device='cuda')[None]
    o=torch.ones_like(x) if observed is None else torch.tensor(np.asarray(observed)[-length:],dtype=torch.float32,device='cuda')[None]
    model.eval()
    with torch.inference_mode(),torch.random.fork_rng(devices=[0]):
        torch.manual_seed(cfg['seed']);torch.cuda.manual_seed(cfg['seed'])
        p=forward(model,x,e,o).cpu().numpy()[0]
    return scaler.inverse(p)

def recursive(model,history,start,total,scaler,cfg,observed=None):
    """Only forecasts are appended after the initial origin; no future targets accepted."""
    buffer=list(map(float,history));flags=list(np.ones(len(buffer)) if observed is None else observed);out=[]
    while len(out)<total:
        origin=pd.Timestamp(start)+pd.Timedelta(hours=len(out))
        stamps=pd.date_range(origin-pd.Timedelta(hours=cfg['input_size']),periods=cfg['input_size']+cfg['horizon'],freq='h')
        p=infer(model,buffer,stamps,scaler,cfg,flags)[:min(cfg['horizon'],total-len(out))]
        out.extend(p.tolist());buffer.extend(p.tolist());flags.extend([0]*len(p))
    return np.array(out)

def seasonal(history,total,period):return np.resize(np.asarray(history[-period:],float),total)

def rolling_batch_size(name,cfg):
    """TimesNet's batch-dependent FFT period selection must not mix origins."""
    return 1 if name=='TimesNet' else cfg['batch_by_model'][name]

def seasonal_scale(values,observed,period=168):
    y=np.asarray(values);o=np.asarray(observed,bool);valid=o[period:]&o[:-period]
    return float(np.abs(y[period:]-y[:-period])[valid].mean())

def require_sealed(manifest_path=None):
    """All prerequisites verified before the blind reader is even imported."""
    path=manifest_path or OUT/'future_manifest.json'
    m=json.loads(path.read_text(encoding='utf8'))
    if sha(path)!=(path.parent/'future_manifest.sha256').read_text().strip():raise ValueError('Manifest changed')
    if m.get('status')!='predictions_sealed':raise ValueError('Forecasts not sealed')
    if sha(path.parent/'selection.json')!=m['selection_sha256']:raise ValueError('Selection changed after freeze')
    cfg=m['config'];expected=pd.date_range(cfg['future_start'],cfg['future_end'],freq='h')
    assert len(expected)==4416
    for r in m['entries']:
        file=ROOT/r['prediction'];assert sha(file)==r['prediction_sha256']
        f=pd.read_csv(file);idx=pd.DatetimeIndex(pd.to_datetime(f.ds))
        assert idx.equals(expected) and idx.tz is None and np.isfinite(f.prediction).all()
        if r.get('checkpoint'):assert sha(ROOT/r['checkpoint'])==r['checkpoint_sha256']
    return m
