"""Chronological development/test split and smoke-only validation origins."""
import math
import pandas as pd
from .common import ROOT,RESULTS,paths,config,save
from .audit import read_series
from .data import causal_hourly

def boundary(n):return math.floor(.8*n)
def count_windows(n,input_size,horizon):return max(0,n-input_size-horizon+1)
def main():
    smoke=config('smoke');result={}
    for key in paths()['datasets']:
        frame,_=read_series(key);original_frame=frame;hourly=key=='electricity'
        if hourly:frame=causal_hourly(frame)
        cutoff=boundary(len(frame));val=smoke['electricity_validation'] if hourly else smoke['monthly_validation'];train_end=cutoff-val
        if hourly:
            # Preserve the original-row 80/20 time boundary after regularizing gaps.
            cutoff=int(frame.ds.searchsorted(original_frame.ds.iloc[boundary(len(original_frame))]))
            train_end=cutoff-val
        length=smoke['electricity_input'] if hourly else smoke['monthly_input'];horizon=smoke['electricity_horizon'] if hourly else smoke['monthly_horizon']
        result[key]={'basis':'original-row floor(0.8*N) timestamp preserved on causally regularized grid; leading missing hour excluded' if hourly else 'original monthly rows',
            'n':len(frame),'development_n':cutoff,'test_n':len(frame)-cutoff,'internal_train_n':train_end,'internal_validation_n':val,
            'train_end_exclusive':train_end,'development_end_exclusive':cutoff,
            'internal_train_last':str(frame.ds.iloc[train_end-1]),'validation_first':str(frame.ds.iloc[train_end]),
            'development_last':str(frame.ds.iloc[cutoff-1]),'test_first':str(frame.ds.iloc[cutoff]),'test_last':str(frame.ds.iloc[-1]),
            'input_size':length,'horizon':horizon,'available_training_windows':count_windows(train_end,length,horizon),
            'available_validation_windows':max(0,val-horizon+1),
            'original_row_80pct':boundary(len(read_series(key)[0])),
            'original_row_test_count':len(original_frame)-boundary(len(original_frame)),
            'smoke_protocol':'single fixed-origin first validation block; no test evaluation'}
        save(RESULTS/f'splits/{key}.json',result[key])
    audit=config('audit');target=pd.date_range(audit['forecast_start'],audit['forecast_end'],freq='h')
    save(RESULTS/'splits/forecast_target.json',{'start':str(target.min()),'end':str(target.max()),'hours':len(target),
        'history_available_until':audit['electricity_expected_end'],'timezone':None,'target_values_used':False,
        'long_backtest_candidate':{'forecast_start':'2009-05-01 00:00:00','forecast_end':'2009-10-31 23:00:00',
                                   'training_rule':'strict prefix before backtest start','status':'design only, not run'}})
    print(result)
if __name__=='__main__':main()
