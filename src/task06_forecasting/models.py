"""Explicit custom DLinear implementation; third-party names remain separate."""
import numpy as np
import torch
from torch import nn

class Naive:
    def predict(self,history,horizon):return np.repeat(float(history[-1]),horizon)

class DLinearSmoke(nn.Module):
    """Univariate moving-average decomposition + two linear forecast heads.

    This is our minimal DLinear-style smoke model, not a claim of exact
    equivalence with NeuralForecast DLinear or a reproduction of paper results.
    """
    def __init__(self,input_size,horizon,kernel_size=7):
        super().__init__()
        if kernel_size%2!=1:raise ValueError('Odd moving-average kernel required')
        self.kernel_size=kernel_size
        self.seasonal=nn.Linear(input_size,horizon);self.trend=nn.Linear(input_size,horizon)
    def forward(self,x):
        pad=self.kernel_size//2
        extended=torch.nn.functional.pad(x[:,None],(pad,pad),mode='replicate')
        trend=torch.nn.functional.avg_pool1d(extended,self.kernel_size,stride=1)[:,0]
        return self.seasonal(x-trend)+self.trend(trend)

def third_party_class(name):
    from neuralforecast import models
    if name not in ['LSTM','NBEATS','NHITS','DLinear','Autoformer','Informer','TimesNet']:raise ValueError(name)
    return getattr(models,name)
