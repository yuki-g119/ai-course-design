"""Causal preparation, prefix-only scaling and explicit label-window bounds."""
from dataclasses import dataclass
import numpy as np
import pandas as pd

def causal_hourly(frame):
    index=pd.date_range(frame.ds.min(),frame.ds.max(),freq='h')
    values=frame.set_index('ds').reindex(index);values.index.name='ds'
    values['observed']=values.y.notna()
    values['y']=values.y.ffill()  # never backfill or interpolate from a future point
    if values.y.isna().any():raise ValueError('Leading NaN must be excluded, not backfilled')
    return values.reset_index()

def calendar_features(timestamps):
    t=pd.DatetimeIndex(timestamps)
    return np.column_stack([np.sin(2*np.pi*t.hour/24),np.cos(2*np.pi*t.hour/24),
                            np.sin(2*np.pi*t.dayofweek/7),np.cos(2*np.pi*t.dayofweek/7),
                            np.sin(2*np.pi*(t.month-1)/12),np.cos(2*np.pi*(t.month-1)/12)]).astype('float32')

@dataclass
class PrefixScaler:
    mean: float
    std: float
    fitted_rows: int
    @classmethod
    def fit(cls,values):
        values=np.asarray(values,dtype=float)
        if not len(values) or not np.isfinite(values).all():raise ValueError('Invalid scaler prefix')
        return cls(float(values.mean()),float(values.std()) or 1.,len(values))
    def transform(self,x):return (np.asarray(x)-self.mean)/self.std
    def inverse(self,x):return np.asarray(x)*self.std+self.mean

def windows(values,input_size,horizon,label_start,label_end):
    """End is exclusive; every training label must lie in [start,end)."""
    values=np.asarray(values,dtype=np.float32)
    if not 0<=label_start<label_end<=len(values):raise ValueError('Invalid label bounds')
    origins=range(max(input_size,label_start),label_end-horizon+1)
    x=[];y=[];bounds=[]
    for origin in origins:
        x.append(values[origin-input_size:origin]);y.append(values[origin:origin+horizon]);bounds.append((origin,origin+horizon))
    if not x:raise ValueError('Insufficient history for requested window')
    return np.array(x),np.array(y),bounds

def forecast_block(history,model,input_size,horizon,scaler):
    import torch
    if len(history)<input_size:raise ValueError('Too little forecast history')
    device=next(model.parameters()).device
    x=torch.tensor(scaler.transform(history[-input_size:]),dtype=torch.float32,device=device)[None]
    with torch.inference_mode():pred=model(x).cpu().numpy()[0]
    return scaler.inverse(pred)
